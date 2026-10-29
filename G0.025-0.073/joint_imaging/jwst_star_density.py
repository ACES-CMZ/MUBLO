#!/usr/bin/env python3
"""
Star-density maps around the MUBLO, split by extinction.

Surface density at each map pixel is 1 / d_n, where d_n is the distance from
that pixel to the n-th nearest catalogued star.  The estimator adapts its own
smoothing to the local density, so it keeps resolution where stars are dense
without needing a kernel width chosen in advance.  n = 1 is the sharpest and
the noisiest; larger n trades resolution for stability, which is why several
are shown.  (The conventional normalisation is n / (pi d_n^2); 1/d_n is plotted
here, and the two differ only by a monotonic transform, so the structure is
identical.)

Four columns: every star, the foreground (low extinction), the background (high
extinction), and the F212N dropouts on their own.  If the MUBLO is a dust
screen, background stars should thin out over it while foreground stars do not.

DROPOUTS.  A source detected at F480M with no F212N counterpart has no
measurable colour, and it is exactly the object a thick screen produces: red
enough to vanish at 2.12 um.  Leaving those out of the background sample would
remove the most extinguished objects from the population meant to trace
extinction, so they are counted as background.  "No counterpart" is tested
against the *unfiltered* F212N catalogue -- a source rejected on qfit is still a
detection, and treating it as absent would manufacture dropouts.

Sources must appear in at least NMATCH_MIN exposures (``nmatch_good``).  The
single- and double-frame detections that dominate the faint end of these
catalogues are the ones most likely to be noise, and a spurious dropout counts
directly as a background star.

EXTINCTION SCALE.  The catalogues are instrumental, so the colour zero point is
unknown and an absolute A_K cannot be measured from them.  The scale here is
anchored instead: the mode of the F212N - F480M distribution over the
surrounding field is declared to sit at A_K = A_K_GC (2.4 mag, ~A_V 22, the
usual value toward the inner Galactic centre), and every star is placed
relative to it with

    A_K = A_K_GC + (colour - mode) / (1 - 1/ratio),   ratio = (4.80/2.12)^2.1

That fixes the *differences* in A_K correctly and makes the zero point a stated
assumption rather than a measurement.  Change A_K_GC and every number moves
together; the maps do not change at all, since the split is a cut in colour.

Stars are drawn from a radius of FIT_RADIUS so that the nearest-neighbour
distances near the edge of the displayed field are not biased by the cut.

Outputs in png_figures/:
    MUBLO_JWST_star_density.{png,pdf}          the maps
    MUBLO_JWST_star_density_profile.{png,pdf}  counts vs radius, the test itself

The maps show where stars are; the profile figure is what carries the test.  A
dust screen removes background stars from behind it and leaves foreground stars
alone, so the quantity to look at is the background surface density inside a
couple of arcsec against its own field value, with the foreground as a control.

Read that figure with the split in mind: the populations are divided BY COLOUR,
so a screen too thin to remove anything still reddens stars across the A_K cut
and moves them from the foreground panel into the background one.  A deficit in
the total counts is the signature of an opaque screen; an anticorrelated
foreground deficit and background excess at constant total is the signature of
a thin one.
"""
import functools
import os
import sys

import numpy as np
from astropy import units as u
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import jwst_cmd_onoff as cmd  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

FIGDIR = os.path.join(config.ROOT, "png_figures")
PEAK = cmd.PEAK

FIELD = 8.0           # arcsec, half-size of the displayed map
FIT_RADIUS = 20.0     # arcsec, radius of stars fed to the tree (edge guard)
NEIGHBOURS = (3, 4, 5)
A_K_GC = 2.4          # mag, the fiducial pinned to the field colour mode
A_K_SPLIT = 2.4       # mag, foreground below / background above
MODE_RADIUS = 60.0    # arcsec, field used to locate the colour mode
NMATCH_MIN = 4        # exposures a source must appear in to be counted
PIXEL_N = 0.05        # arcsec per map pixel


def colour_mode(colour, bin_width=0.05):
    """Mode of the colour distribution, from the peak of a fine histogram."""
    edges = np.arange(np.nanmin(colour), np.nanmax(colour) + bin_width,
                      bin_width)
    h, e = np.histogram(colour, bins=edges)
    i = int(np.argmax(h))
    return float(0.5 * (e[i] + e[i + 1]))


def extinction(colour, mode):
    ratio = (4.80 / 2.12) ** cmd.ALPHA
    return A_K_GC + (colour - mode) / (1.0 - 1.0 / ratio)


def offsets(sc):
    """Tangent-plane offsets from the mm peak, in arcsec, E to the left."""
    dra = ((sc.ra.deg - PEAK.ra.deg) * 3600.0 * np.cos(PEAK.dec.rad))
    ddec = (sc.dec.deg - PEAK.dec.deg) * 3600.0
    return -dra, ddec


def density(x, y, n, grid):
    """1 / (distance from each grid point to its n-th nearest star)."""
    if len(x) <= n:
        return None
    tree = cKDTree(np.column_stack([x, y]))
    d, _ = tree.query(grid, k=n)
    d = d[:, -1] if n > 1 else d
    return 1.0 / np.maximum(d, 1e-6)


def profile(x, y, cols, edges=np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0])):
    """Surface density in radial annuli, per population, normalised to the field.

    Poisson errors on the counts.  The normalisation is each population's own
    density over the outer annuli, so the foreground acts as a control for
    anything that suppresses detections irrespective of extinction (crowding
    near a bright star, a chip feature).
    """
    r = np.hypot(x, y)
    cen = 0.5 * (edges[:-1] + edges[1:])
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    out = {}
    print("\nsurface density by annulus (stars arcsec^-2), normalised to "
          "r > %.0f\":" % edges[-3])
    for label, m in cols:
        n = np.array([np.sum(m & (r >= a) & (r < b))
                      for a, b in zip(edges[:-1], edges[1:])], dtype=float)
        sig = n / area
        err = np.sqrt(n) / area
        far = (edges[:-1] >= edges[-3])
        ref = float(np.sum(n[far]) / np.sum(area[far]))
        out[label] = (cen, sig / ref, err / ref, n)
        print("  %-28s field %.3f  |  %s" % (
            label.replace("$", ""), ref,
            "  ".join("%.0f-%.0f\": %5.2f+/-%.2f (N=%d)"
                      % (a, b, v, e, k) for a, b, v, e, k
                      in zip(edges[:-1], edges[1:], sig / ref, err / ref, n))))
    return out


def profile_figure(prof):
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    style = {"all stars": ("0.35", "o"),
             "foreground": ("#1f77b4", "s"), "background": ("#d62728", "^"),
             "dropout": ("#9467bd", "v")}
    for label, (cen, v, e, n) in prof.items():
        key = ("all stars" if "all" in label
               else "foreground" if "fore" in label
               else "dropout" if "dropout" in label and "back" not in label
               else "background")
        c, mk = style[key]
        ax.errorbar(cen, v, yerr=e, marker=mk, color=c, lw=1.3, capsize=3,
                    label=label)
    ax.axhline(1.0, color="0.6", lw=1.0, ls="--")
    ax.axvspan(0, 2.0, color="#d62728", alpha=0.10)
    ax.set_xlabel("radius from the mm peak (arcsec)")
    ax.set_ylabel("surface density / field value")
    ax.legend(fontsize=8)
    ax.set_title("Star counts around the MUBLO, split by extinction\n"
                 "an opaque screen removes background stars; a thin one only "
                 "moves them across the $A_K$ cut", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR,
                                 "MUBLO_JWST_star_density_profile.%s" % e),
                    dpi=200)
    plt.close(fig)


def populations():
    """Matched stars with colours, plus the F212N dropouts.

    Returns SkyCoord, colour (NaN for dropouts) and a dropout mask.
    """
    load = functools.partial(cmd.load_basic, nmatch_min=NMATCH_MIN)
    sc212, m212 = load("f212n")
    sc480, m480 = load("f480m")
    print("\nnmatch_good >= %d: %d F212N, %d F480M"
          % (NMATCH_MIN, len(sc212), len(sc480)))
    sc480 = cmd.align(sc480, sc212)
    idx, sep, _ = sc480.match_to_catalog_sky(sc212)
    hit = sep.arcsec < cmd.MATCH

    # dropout test against every F212N row of the UN-vetted catalogue: quality
    # cuts and the extended-emission gate both removed real detections
    sc212_all, _ = cmd.load_basic("f212n", quality=False, vetted=False)
    _, sep_all, _ = sc480[~hit].match_to_catalog_sky(sc212_all)
    drop_idx = np.where(~hit)[0][sep_all.arcsec > cmd.MATCH]
    print("matched %d, dropouts %d (of %d F480M; %d unmatched sources do have "
          "a rejected F212N counterpart)"
          % (hit.sum(), len(drop_idx), len(sc480),
             (~hit).sum() - len(drop_idx)))

    keep = np.zeros(len(sc480), dtype=bool)
    keep[hit] = True
    keep[drop_idx] = True
    colour = np.full(len(sc480), np.nan)
    colour[hit] = m212[idx[hit]] - m480[hit]
    dropout = np.zeros(len(sc480), dtype=bool)
    dropout[drop_idx] = True
    return sc480[keep], colour[keep], dropout[keep]


def main():
    sc, colour, dropout = populations()
    r = sc.separation(PEAK).arcsec
    has_c = np.isfinite(colour)
    mode = colour_mode(colour[has_c & (r < MODE_RADIUS)])
    a_k = extinction(colour, mode)
    print("\ncolour mode over r < %.0f\": %+.3f (instrumental) -> A_K = %.1f"
          % (MODE_RADIUS, mode, A_K_GC))
    print("A_K percentiles [5,25,50,75,95]: %s"
          % np.percentile(a_k[has_c & (r < MODE_RADIUS)],
                          [5, 25, 50, 75, 95]).round(2))

    keep = r < FIT_RADIUS
    x, y = offsets(sc)
    x, y, a_k, dropout = x[keep], y[keep], a_k[keep], dropout[keep]
    fore = (a_k < A_K_SPLIT) & ~dropout
    back = ((a_k >= A_K_SPLIT) & ~dropout) | dropout

    cols = [("all stars", np.ones(len(x), dtype=bool)),
            ("foreground, $A_K <$ %.1f" % A_K_SPLIT, fore),
            ("background, $A_K >$ %.1f + dropouts" % A_K_SPLIT, back),
            ("F212N dropouts only", dropout)]
    print("\nstars within %.0f\" of the peak fed to the tree:" % FIT_RADIUS)
    for label, m in cols:
        inner = m & (np.hypot(x, y) < FIELD)
        print("  %-28s %5d total, %4d inside the %.0f\" field"
              % (label.replace("$", ""), m.sum(), inner.sum(), FIELD))

    profile_figure(profile(x, y, cols))

    ax_ = np.arange(-FIELD, FIELD + PIXEL_N, PIXEL_N)
    gx, gy = np.meshgrid(ax_, ax_)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    # extent must follow the GRID (which runs -FIELD -> +FIELD); the E-left
    # display flip belongs to set_xlim alone.  Reversing both mirrors the map
    # against the stars plotted on it.
    ext = (-FIELD, FIELD, -FIELD, FIELD)

    fig, axes = plt.subplots(len(NEIGHBOURS), len(cols),
                             figsize=(4.6 * len(cols), 4.3 * len(NEIGHBOURS)))
    for i, n in enumerate(NEIGHBOURS):
        maps = []
        for label, m in cols:
            maps.append(density(x[m], y[m], n, grid))
        finite = [v for v in maps if v is not None]
        lo = np.percentile(np.concatenate(finite), 2)
        hi = np.percentile(np.concatenate(finite), 99.5)
        for j, ((label, m), v) in enumerate(zip(cols, maps)):
            ax = axes[i, j]
            if v is None:
                ax.text(0.5, 0.5, "too few stars", ha="center",
                        transform=ax.transAxes)
                continue
            im = ax.imshow(v.reshape(gx.shape), origin="lower", extent=ext,
                           cmap="magma", norm=LogNorm(vmin=lo, vmax=hi))
            inside = m & (np.hypot(x, y) < FIELD * 1.05)
            ax.scatter(x[inside], y[inside], s=3.0, c="#39d0ff", lw=0,
                       alpha=0.8)
            ax.plot(0, 0, marker="+", color="#00ff66", ms=13, mew=1.6)
            ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="#00ff66",
                                    lw=0.9))
            ax.set_xlim(FIELD, -FIELD)
            ax.set_ylim(-FIELD, FIELD)
            ax.set_aspect("equal")
            ax.set_title("%s, $n$ = %d (N = %d)" % (label, n, inside.sum()),
                         fontsize=9)
            if j == 0:
                ax.set_ylabel("$\\Delta$Dec (arcsec)")
            if i == len(NEIGHBOURS) - 1:
                ax.set_xlabel("$\\Delta$RA (arcsec, E left)")
            fig.colorbar(im, ax=ax, label="1 / $d_{%d}$ (arcsec$^{-1}$)" % n)

    fig.suptitle("Star density around the MUBLO: 1 / (distance to the $n$-th "
                 "nearest star), JWST o069, sources in $\\geq$ %d exposures\n"
                 % NMATCH_MIN +
                 "green cross and circle = mm continuum peak and 1$^{\\prime"
                 "\\prime}$; cyan points = the stars themselves.  "
                 "Extinction is anchored to the field colour mode at "
                 "$A_K$ = %.1f, so $A_K$ differences are measured and the zero "
                 "point is assumed." % A_K_GC, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_JWST_star_density.%s" % e),
                    dpi=150)
    plt.close(fig)
    print("\nwrote %s/MUBLO_JWST_star_density{,_profile}.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    main()

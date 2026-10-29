#!/usr/bin/env python3
"""
Where the NIRSpec G395H detector gap falls across the MUBLO.

G395H disperses onto two detectors: NRS1 carries the short half of the band and
NRS2 the long half, with a physical gap between them.  Nothing is recorded
between the longest wavelength NRS1 sees and the shortest NRS2 sees, and
because each IFU spaxel lands at a different place along the dispersion, those
two edges move across the field.  A line at 4.05 um is therefore observed for
some spaxels and lost for others, depending on where the IFU is pointed.

This computes the two edges from the real instrument model rather than from the
nominal numbers: an NRS_IFU exposure is built for each detector, ``assign_wcs``
attaches the CRDS distortion/disperser/IFU reference files, and for every one of
the 30 slices the wavelength is evaluated along the slice at the detector edge
column.  That gives, at each point on the sky,

    panel 1   the last wavelength NRS1 records   (the blue edge of the gap)
    panel 2   the first wavelength NRS2 records  (the red edge of the gap)

Both are drawn as a colour overlay on the ALMA Band 7 continuum, with the same
crosshair and scale bar as the other figures, so the gap can be read against the
source structure.  The pointing is the same one used by
``make_ifu_footprint_figure.py``: the IFU centred on the MUBLO at the nominal
V3PA of the spring visibility window.

Caveats

*   The edges are where the wavelength solution ends, not where sensitivity
    ends; the last few columns of each detector are noisier than the rest.
*   Changing V3PA rotates the slice pattern on the sky, so the maps rotate with
    it.  Changing the pointing centre shifts which spaxel sees which edge.
*   The per-slice wavelength solution is sampled on a finite grid, so the maps
    are interpolated between slices; structure finer than the 0.1" slice width
    is not real.

Outputs
    png_figures/MUBLO_g395h_gap.{png,pdf}
    work/g395h_gap/edges_v3pa<PA>.npz   (cached, the WCS build takes minutes)

Usage:
    python make_g395h_gap_figure.py
    python make_g395h_gap_figure.py --v3pa 88.8      # autumn window
    python make_g395h_gap_figure.py --size 2.5 --force
"""
import argparse
import os
import sys

os.environ.setdefault("CRDS_PATH", "/orange/adamginsburg/jwst/crds")
os.environ.setdefault("CRDS_SERVER_URL", "https://jwst-crds.stsci.edu")

import numpy as np
import radio_beam
from astropy import units as u
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
from make_multiwavelength_panels import (  # noqa: E402
    COORD, FIGDIR, FS_LABEL, FS_TICK, FS_AXIS, cutout, extent_of, crosshair,
    beam_patch, scalebar)
from make_ifu_footprint_figure import (  # noqa: E402
    NIRSPEC_APERTURE, V3PA_WINDOWS, DEFAULT_V3PA, aperture_polygon,
    NIRSPEC_POINTINGS, BRACKETT_ALPHA)

#: NIRSpec IFU: 30 slices, each 0.1" wide, covering 3" x 3".
N_SLICES = 30
#: Grating/filter pairing that splits across the two detectors.
GRATING, FILTER = "G395H", "F290LP"
#: Grating wheel position for G395H.  These are the nominal tilts; the
#: correction they apply moves the wavelength solution by a few nm, far less
#: than the width of the gap.
GWA_TILT, GWA_XTILT, GWA_YTILT = 37.0610, 0.3576, 0.1332
#: pixels to stay clear of each detector edge when sampling (see edge_wavelengths)
EDGE_MARGIN = 8.0

#: Continuum the overlay sits on.
CONT_BAND, CONT_LABEL = "B7", "850 $\\mu$m"
#: Half-size of each panel.  Wider than the other figures: the IFU is 3" across
#: and the point of this one is where the gap sits over the whole field.
SIZE = 1.6 * u.arcsec
#: Line the proposal cares about, marked on the colour bars.
TARGET_UM = 4.05


def build_model(detector, v3pa, centre=None):
    """An NRS_IFU exposure with a WCS, pointed at ``centre`` (default MUBLO)."""
    from stdatamodels.jwst import datamodels
    from jwst.assign_wcs import AssignWcsStep
    import pysiaf

    centre = COORD if centre is None else centre
    ap = pysiaf.Siaf("NIRSpec")[NIRSPEC_APERTURE]
    m = datamodels.ImageModel((2048, 2048))
    m.meta.instrument.name = "NIRSPEC"
    m.meta.instrument.detector = detector
    m.meta.instrument.filter = FILTER
    m.meta.instrument.grating = GRATING
    m.meta.instrument.gwa_tilt = GWA_TILT
    m.meta.instrument.gwa_xtilt = GWA_XTILT
    m.meta.instrument.gwa_ytilt = GWA_YTILT
    m.meta.instrument.msa_metadata_id = 1
    m.meta.exposure.type = "NRS_IFU"
    m.meta.observation.date, m.meta.observation.time = "2026-04-01", "00:00:00"
    m.meta.subarray.name = "FULL"
    m.meta.subarray.xstart, m.meta.subarray.ystart = 1, 1
    m.meta.subarray.xsize, m.meta.subarray.ysize = 2048, 2048
    m.meta.wcsinfo.v2_ref, m.meta.wcsinfo.v3_ref = ap.V2Ref, ap.V3Ref
    m.meta.wcsinfo.ra_ref = centre.ra.deg
    m.meta.wcsinfo.dec_ref = centre.dec.deg
    m.meta.wcsinfo.roll_ref = v3pa
    m.meta.wcsinfo.v3yangle = ap.V3IdlYAngle
    m.meta.wcsinfo.vparity = ap.VIdlParity
    return AssignWcsStep.call(m)


def edge_wavelengths(detector, v3pa, centre=None, nx=64, ny=32,
                     margin=EDGE_MARGIN):
    """(dx, dy, lam) at the detector edge, sampled along every IFU slice.

    For NRS1 the edge is the longest wavelength the detector records, for NRS2
    the shortest.  Each of the 30 slices carries its own WCS
    (``nrs_wcs_set_input``); the full IFU WCS cannot be evaluated per pixel,
    since every detector pixel has to be attributed to a slice first.

    The slice label map indexes an integer pixel array and raises rather than
    returning NaN when a sample lands off the end of it, and how far in that
    limit sits depends on the slice, so the sampling box is shrunk by
    ``margin`` pixels at a time until the evaluation succeeds.  At the G395H
    dispersion of ~5e-4 um/pixel each shrink step costs ~4e-3 um, small against
    the ~0.1 um gap.
    """
    from jwst.assign_wcs import nirspec as nrs
    from gwcs.selector import LabelMapperArrayIndexingError

    model = build_model(detector, v3pa, centre)
    take_max = detector == "NRS1"
    out, trimmed = [], 0
    for islice in range(N_SLICES):
        wcs = nrs.nrs_wcs_set_input(model, islice)
        (x0, x1), (y0, y1) = wcs.bounding_box
        for step in range(12):
            pad = step * margin
            xa, xb = max(x0 + pad, 0.0), min(x1 - pad, 2047.0)
            ya, yb = max(y0 + pad, 0.0), min(y1 - pad, 2047.0)
            if xb <= xa or yb <= ya:
                break
            xx, yy = np.meshgrid(np.linspace(xa, xb, nx),
                                 np.linspace(ya, yb, ny))
            try:
                ra, dec, lam = wcs(xx, yy)
            except LabelMapperArrayIndexingError:
                continue
            trimmed = max(trimmed, step)
            break
        else:
            continue
        for j in range(yy.shape[0]):
            good = np.isfinite(lam[j])
            if not good.any():
                continue
            k = np.argmax(lam[j][good]) if take_max else np.argmin(lam[j][good])
            out.append((ra[j][good][k], dec[j][good][k], lam[j][good][k]))
    if not out:
        raise RuntimeError("%s: no slice could be evaluated" % detector)
    print("      %s: %d edge samples, worst-case %d px trimmed from the array "
          "edge" % (detector, len(out), int(trimmed * margin)))
    ra, dec, lam = np.array(out).T
    dx = (ra - COORD.ra.deg) * np.cos(np.radians(COORD.dec.deg)) * 3600.
    dy = (dec - COORD.dec.deg) * 3600.
    return dx, dy, lam


def gap_edges(v3pa, centre=None, tag="p1", force=False):
    """Cached (dx, dy, lam) for both detectors; the WCS build takes minutes."""
    cache = os.path.join(config.WORKROOT, "g395h_gap",
                         "edges_%s_v3pa%.1f.npz" % (tag, v3pa))
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        return ({k: z["nrs1_%s" % k] for k in ("dx", "dy", "lam")},
                {k: z["nrs2_%s" % k] for k in ("dx", "dy", "lam")})
    got = {}
    for det in ("NRS1", "NRS2"):
        dx, dy, lam = edge_wavelengths(det, v3pa, centre)
        got[det] = dict(dx=dx, dy=dy, lam=lam)
        print("   %s edge wavelength: %.4f - %.4f um over %d samples"
              % (det, lam.min(), lam.max(), lam.size))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, **{"nrs1_%s" % k: v for k, v in got["NRS1"].items()},
             **{"nrs2_%s" % k: v for k, v in got["NRS2"].items()})
    return got["NRS1"], got["NRS2"]


#: samples further than this from the median edge wavelength are dropped.  A
#: slice that runs off the corner of the detector reports its edge from
#: wherever the wavelength solution stops, which is nowhere near the gap.
OUTLIER_UM = 0.12


def clean(edge):
    """Drop the corner slices whose edge is not the detector gap."""
    lam = edge["lam"]
    keep = np.abs(lam - np.median(lam)) < OUTLIER_UM
    return {k: v[keep] for k, v in edge.items()}, int((~keep).sum())


def grid_edge(edge, size, n=320):
    """Interpolate the per-slice samples onto a regular sky grid."""
    s = size.to(u.arcsec).value
    gx, gy = np.meshgrid(np.linspace(-s, s, n), np.linspace(-s, s, n))
    lam = griddata((edge["dx"], edge["dy"]), edge["lam"], (gx, gy),
                   method="linear")
    return gx, gy, lam


def panel(ax, data, wcs, beam, edge, size, title, cmap, vmin, vmax, v3pa):
    """Continuum in grey, the edge wavelength in colour on top."""
    ext = extent_of(wcs, data)
    lo, hi = np.nanpercentile(data[np.isfinite(data)], [1.0, 99.8])
    ax.imshow(data, origin="lower", extent=ext, cmap="gray",
              vmin=lo, vmax=hi)
    gx, gy, lam = grid_edge(edge, size)
    im = ax.pcolormesh(gx, gy, lam, cmap=cmap, vmin=vmin, vmax=vmax,
                       alpha=0.72, shading="auto", zorder=3)
    ax.contour(gx, gy, lam, levels=[TARGET_UM], colors="k", linewidths=1.6,
               zorder=5)
    fx, fy = aperture_polygon(__import__("pysiaf").Siaf("NIRSpec"),
                              NIRSPEC_APERTURE, v3pa, NIRSPEC_APERTURE)
    ax.plot(fx, fy, color="w", lw=1.6, zorder=6,
            path_effects=[withStroke(linewidth=3.0, foreground="k")])
    s = size.to(u.arcsec).value
    ax.set_xlim(s, -s)
    ax.set_ylim(-s, s)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.text(0.04, 0.965, title, transform=ax.transAxes, ha="left", va="top",
            color="w", fontsize=FS_LABEL, weight="bold", zorder=7,
            path_effects=[withStroke(linewidth=3.0, foreground="k")])
    if beam is not None:
        beam_patch(ax, beam)
    crosshair(ax)
    return im


def covered(nrs1, nrs2, size, line_um=BRACKETT_ALPHA, n=320):
    """Where ``line_um`` is recorded: short of the NRS1 cutoff, or past the
    NRS2 start.  Returns (gx, gy, boolean map) with NaN outside the IFU."""
    gx, gy, lam1 = grid_edge(nrs1, size, n)
    _, _, lam2 = grid_edge(nrs2, size, n)
    ok = np.where(np.isfinite(lam1) & np.isfinite(lam2),
                  (lam1 >= line_um) | (lam2 <= line_um), np.nan)
    return gx, gy, ok


def coverage_figure(v3pa, size, force, line_um=BRACKETT_ALPHA):
    """Three panels: each NIRSpec pointing alone, then the two combined."""
    edges = []
    for i, (label, centre) in enumerate(NIRSPEC_POINTINGS):
        print("   pointing %d: %s at %s" % (i + 1, label,
                                            centre.to_string("hmsdms")))
        edges.append(gap_edges(v3pa, centre, tag="p%d" % (i + 1), force=force))

    maps = []
    for (n1, n2) in edges:
        n1, _ = clean(n1)
        n2, _ = clean(n2)
        maps.append(covered(n1, n2, size, line_um))
    gx, gy = maps[0][0], maps[0][1]
    both = np.fmax(np.nan_to_num(maps[0][2], nan=0.0),
                   np.nan_to_num(maps[1][2], nan=0.0))
    inside = np.isfinite(maps[0][2]) | np.isfinite(maps[1][2])
    both = np.where(inside, both, np.nan)

    path = mmc.CONTINUUM[CONT_BAND]["path"]
    data, wcs = cutout(path, size)
    data = np.squeeze(data) * 1e3
    beam = radio_beam.Beam.from_fits_header(fits.getheader(path))
    lo, hi = np.nanpercentile(data[np.isfinite(data)], [1.0, 99.8])

    titles = ["pointing 1 (G235H+G395H)", "pointing 2 (G395H, 1.5\" NW)",
              "both pointings"]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.9), sharex=True,
                             sharey=True, gridspec_kw=dict(wspace=0.04))
    fracs = []
    for ax, title, cov in zip(axes, titles,
                              [maps[0][2], maps[1][2], both]):
        ax.imshow(data, origin="lower", extent=extent_of(wcs, data),
                  cmap="gray", vmin=lo, vmax=hi)
        ax.pcolormesh(gx, gy, np.ma.masked_invalid(cov), cmap="RdYlGn",
                      vmin=0, vmax=1, alpha=0.6, shading="auto", zorder=3)
        s = size.to(u.arcsec).value
        ax.set_xlim(s, -s)
        ax.set_ylim(-s, s)
        ax.set_aspect("equal")
        ax.grid(False)
        good = np.isfinite(cov)
        frac = float(np.nanmean(cov[good])) if good.any() else float("nan")
        fracs.append(frac)
        ax.text(0.04, 0.965, "%s\n%.0f%% of the field keeps %.3f $\\mu$m"
                % (title, 100 * frac, line_um), transform=ax.transAxes,
                ha="left", va="top", color="w", fontsize=FS_LABEL - 2,
                weight="bold", zorder=7,
                path_effects=[withStroke(linewidth=3.0, foreground="k")])
        for i, (label, centre) in enumerate(NIRSPEC_POINTINGS):
            fx, fy = aperture_polygon(__import__("pysiaf").Siaf("NIRSpec"),
                                      NIRSPEC_APERTURE, v3pa,
                                      NIRSPEC_APERTURE, centre=centre)
            ax.plot(fx, fy, color="w", lw=1.4, zorder=6,
                    linestyle="-" if i == 0 else (0, (5, 3)),
                    path_effects=[withStroke(linewidth=2.8, foreground="k")])
        beam_patch(ax, beam)
        crosshair(ax)
        ax.tick_params(labelsize=FS_TICK, direction="out", length=4)
        ax.set_xlabel(r"$\Delta\alpha$ ['']", fontsize=FS_AXIS)
    axes[0].set_ylabel(r"$\Delta\delta$ ['']", fontsize=FS_AXIS)
    scalebar(axes[0])
    out = os.path.join(FIGDIR, "MUBLO_g395h_bralpha_coverage")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=200, bbox_inches="tight")
    print("   coverage of %.3f um: pointing 1 %.0f%%, pointing 2 %.0f%%, "
          "combined %.0f%%" % (line_um, 100 * fracs[0], 100 * fracs[1],
                               100 * fracs[2]))
    print("=== wrote %s.{png,pdf}" % out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3pa", type=float, default=DEFAULT_V3PA,
                    help="V3 position angle, deg; the spring-window nominal "
                         "by default (%.1f)" % DEFAULT_V3PA)
    ap.add_argument("--size", type=float, default=SIZE.to(u.arcsec).value,
                    help="half-size of each panel, arcsec")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the WCS even if a cache exists")
    ap.add_argument("--skip-coverage", action="store_true",
                    help="skip the Brackett alpha two-pointing coverage figure")
    args = ap.parse_args()
    size = args.size * u.arcsec

    print("=== G395H detector gap at V3PA = %.1f deg" % args.v3pa)
    nrs1, nrs2 = gap_edges(args.v3pa, force=args.force)
    nrs1, drop1 = clean(nrs1)
    nrs2, drop2 = clean(nrs2)
    for name, e, drop in (("NRS1 (blue edge)", nrs1, drop1),
                          ("NRS2 (red edge)", nrs2, drop2)):
        print("   %-18s %.4f - %.4f um across the field (median %.4f), "
              "%d corner samples dropped"
              % (name, e["lam"].min(), e["lam"].max(), np.median(e["lam"]),
                 drop))
    width = np.median(nrs2["lam"]) - np.median(nrs1["lam"])
    print("   median gap width %.4f um" % width)
    lost = ((nrs1["lam"] < TARGET_UM) & (nrs2["lam"][:nrs1["lam"].size]
                                         > TARGET_UM)).mean() \
        if nrs1["lam"].size == nrs2["lam"].size else \
        (nrs1["lam"] < TARGET_UM).mean()
    print("   %.0f%% of the field has its NRS1 cutoff below %.2f um, so %.2f um "
          "falls in the gap there" % (100 * lost, TARGET_UM, TARGET_UM))

    path = mmc.CONTINUUM[CONT_BAND]["path"]
    data, wcs = cutout(path, size)
    data = np.squeeze(data) * 1e3
    beam = radio_beam.Beam.from_fits_header(fits.getheader(path))

    os.makedirs(FIGDIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.9), sharex=True,
                             sharey=True, gridspec_kw=dict(wspace=0.04))
    ims = []
    for ax, (edge, title, cmap) in zip(
            axes, ((nrs1, "NRS1 cutoff: last $\\lambda$ recorded", "viridis"),
                   (nrs2, "NRS2 start: first $\\lambda$ recorded", "plasma"))):
        lo, hi = np.nanpercentile(edge["lam"], [1.0, 99.0])
        ims.append(panel(ax, data, wcs, beam, edge, size, title, cmap,
                         lo, hi, args.v3pa))
        ax.tick_params(labelsize=FS_TICK, direction="out", length=4)
    scalebar(axes[0])
    axes[0].set_ylabel(r"$\Delta\delta$ ['']", fontsize=FS_AXIS)
    for ax in axes:
        ax.set_xlabel(r"$\Delta\alpha$ ['']", fontsize=FS_AXIS)
    for ax, im in zip(axes, ims):
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                          orientation="horizontal", location="top")
        cb.set_label(r"wavelength [$\mu$m]", fontsize=FS_LABEL - 4)
        cb.ax.tick_params(labelsize=FS_TICK - 2)
        if im.get_clim()[0] < TARGET_UM < im.get_clim()[1]:
            cb.ax.axvline(TARGET_UM, color="k", lw=1.6)
    out = os.path.join(FIGDIR, "MUBLO_g395h_gap")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=200, bbox_inches="tight")
    print("\n=== wrote %s.{png,pdf}" % out)

    if not args.skip_coverage:
        print("\n=== Brackett alpha coverage, both NIRSpec pointings")
        coverage_figure(args.v3pa, size, args.force)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Where the proposed JWST spectroscopy lands on the MUBLO.

One panel: the F480M mosaic in plain greyscale, with the NIRSpec IFU and the
four MIRI MRS channel fields of view drawn over it, plus the +/-1.5" box the
close-up panels of ``make_multiwavelength_panels.py`` cover.

The apertures come from their SIAF definitions through pysiaf rather than from
written-down widths and heights, so two things are right that a pair of
concentric boxes gets wrong: the two instruments sit at different angles on the
focal plane (NIRSpec's IFU Y axis is 139 deg from V3, MIRI's is 5 deg), and the
four MRS channels are not concentric -- Ch4 sits about 0.8" from Ch1 on the sky.

The roll is set by when the Galactic Centre can be observed.  jwst_gtvt gives
this target two visibility windows a year, each about 51 days: mid March to
early May, where the nominal V3PA runs 271-277 deg, and early August to late
September, where it runs 86-92 deg.  The observatory can roll a few degrees
either side of nominal.  The two windows differ by very nearly 180 deg, so the
apertures land on the sky in the same orientation in both.

Usage:
    python make_ifu_footprint_figure.py
    python make_ifu_footprint_figure.py --v3pa 88.8      # the autumn window
"""
import argparse
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.visualization import simple_norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
from make_multiwavelength_panels import (  # noqa: E402
    COORD, FIGDIR, MOSAICS, JWST, SIZE, ASINH_A, JWST_VMIN, JWST_VMAX,
    FS_LABEL, FS_TICK, FS_AXIS, CROSS_COLOUR, cutout, extent_of, crosshair,
    moment0)

#: SIAF apertures of the proposed follow-up.  The MRS "A" sub-bands define the
#: channel fields; B and C differ by less than a spaxel.
NIRSPEC_APERTURE = "NRS_FULL_IFU"
MRS_APERTURES = [("Ch1", "MIRIFU_CHANNEL1A"), ("Ch2", "MIRIFU_CHANNEL2A"),
                 ("Ch3", "MIRIFU_CHANNEL3A"), ("Ch4", "MIRIFU_CHANNEL4A")]

#: NIRSpec pointings of the proposed programme.  Pointing 1 carries G235H and
#: G395H and sits on the APT target; pointing 2 is G395H only, offset 1.5" to
#: the north west so that the MUBLO lands on different slices and the Brackett
#: alpha line at 4.052 um, which falls in the G395H detector gap for about half
#: the slices at pointing 1, is recovered where pointing 1 loses it.  The
#: offset is 0.85" rather than the 1.5" first tried: at 1.5" only 60% of the
#: SO 5 sigma contour stayed inside the 3" aperture, while 0.85" keeps all of
#: it and still records Brackett alpha over the whole source.
NIRSPEC_POINTINGS = [
    ("NIRSpec G235H+G395H", SkyCoord("17:45:57.7600", "-28:57:10.60",
                                     unit=(u.hourangle, u.deg), frame="icrs")),
    ("NIRSpec G395H pointing 2", SkyCoord("17:45:57.6939", "-28:57:10.17",
                                          unit=(u.hourangle, u.deg),
                                          frame="icrs")),
]
#: line the second pointing exists to recover, um
BRACKETT_ALPHA = 4.052

#: (min, max, nominal) V3 position angle in each Galactic Centre visibility
#: window, from jwst_gtvt.
V3PA_WINDOWS = {"spring": (266.2, 283.8, 273.9),
                "autumn": (78.6, 96.6, 88.8)}
DEFAULT_V3PA = V3PA_WINDOWS["spring"][2]

#: Margin, arcsec, left around the widest aperture.  The window is sized from
#: the footprints themselves: MRS Ch4 is 9" across and sits about 0.8" off the
#: source, so a symmetric window centred on the MUBLO clips it at most rolls.
FP_MARGIN = 0.6

#: Colours for the two instruments.
NIRSPEC_COLOUR, MRS_COLOUR = "#ff1f1f", "#1f5bff"

#: The source itself, as a single contour of the SO 3(2)-2(1) moment 0 from the
#: matched cubes: the line traces the MUBLO out to its faint outskirts, where
#: the continuum is compact enough to say nothing about how much of the field
#: the source needs.  One level, so the figure stays a footprint figure.
SO_LINE = "SO32"
SO_SIGMA = 5.0
SO_COLOUR = "#00d000"

#: Plain greyscale, not the grey-to-heat map the close-up panels use: here the
#: image is a star field behind the apertures, and the orange half of that map
#: competes with the coloured outlines drawn on top of it.
FP_CMAP = "gray"

FIGSIZE = (5.4, 5.6)

#: This panel is small enough that it is printed at close to its own width, so
#: it needs its own, smaller, tick and axis sizes rather than the ones the wide
#: multi-panel figures use.
FS_TICK_FP, FS_AXIS_FP = 17, 22


def aperture_polygon(siaf, name, v3pa, ref_name, centre=None):
    """Arcsec offsets from the MUBLO of one SIAF aperture's four corners.

    ``ref_name`` is the aperture placed on ``centre``: the attitude matrix is
    built from its V2/V3 reference point, so every other aperture reached
    through the same matrix keeps its true offset from it.  ``centre`` defaults
    to the MUBLO; the offsets returned are always measured from the MUBLO, so
    a pointing placed elsewhere shows up displaced in the figure.  Offsets come
    back east-positive, which is the convention ``extent_of`` uses.
    """
    from pysiaf.utils import rotations
    centre = COORD if centre is None else centre
    ap = siaf[name]
    ref = siaf[ref_name]
    ap.set_attitude_matrix(rotations.attitude(
        ref.V2Ref, ref.V3Ref, centre.ra.deg, centre.dec.deg, v3pa))
    xi = np.array([ap.XIdlVert1, ap.XIdlVert2, ap.XIdlVert3, ap.XIdlVert4])
    yi = np.array([ap.YIdlVert1, ap.YIdlVert2, ap.YIdlVert3, ap.YIdlVert4])
    ra, dec = ap.idl_to_sky(xi, yi)
    dx = (ra - COORD.ra.deg) * np.cos(np.radians(COORD.dec.deg)) * 3600.
    dy = (dec - COORD.dec.deg) * 3600.
    return np.append(dx, dx[0]), np.append(dy, dy[0])


def ifu_polygons(v3pa=DEFAULT_V3PA):
    """[(label, dx, dy)] for the NIRSpec IFU and the four MRS channels.

    Each instrument gets its own pointing, since the two cannot observe at
    once: the NIRSpec IFU and MRS Ch1 are each centred on the source, and the
    remaining MRS channels follow from Ch1 through the same attitude.
    """
    import pysiaf
    nrs, miri = pysiaf.Siaf("NIRSpec"), pysiaf.Siaf("MIRI")
    out = [(label,
            *aperture_polygon(nrs, NIRSPEC_APERTURE, v3pa, NIRSPEC_APERTURE,
                              centre=centre))
           for label, centre in NIRSPEC_POINTINGS]
    for name, aper in MRS_APERTURES:
        out.append(("MRS %s" % name,
                    *aperture_polygon(miri, aper, v3pa, MRS_APERTURES[0][1])))
    return out


def so_contour(ax, nsigma=SO_SIGMA):
    """One contour of the SO 3(2)-2(1) moment 0, in arcsec offsets.

    Returns the contour set and the level, or (None, nan) if the matched cube
    is not on disk.  The offsets are east-positive, matching
    ``aperture_polygon``, and the x axis is inverted by the caller.
    """
    path = os.path.join(mmc.OUTDIR, "%s_matched.fits" % SO_LINE)
    if not os.path.exists(path):
        print("   %s not found; drawing no SO contour" % path)
        return None, float("nan")
    m0, wcs, rms, _ = moment0(SO_LINE)
    ny, nx = m0.shape
    yy, xx = np.mgrid[:ny, :nx]
    ra, dec = wcs.wcs_pix2world(xx, yy, 0)
    dx = (ra - COORD.ra.deg) * np.cos(np.radians(COORD.dec.deg)) * 3600.
    dy = (dec - COORD.dec.deg) * 3600.
    level = nsigma * rms
    cs = ax.contour(dx, dy, m0, levels=[level], colors=[SO_COLOUR],
                    linewidths=1.6, zorder=7)
    print("   SO %s moment 0: rms %.3g K km/s, %g sigma = %.3g K km/s"
          % (SO_LINE, rms, nsigma, level))
    return cs, level


def contour_vertices(cs):
    """Every vertex of a contour set, as an (N, 2) array of arcsec offsets."""
    segs = []
    for path in cs.get_paths():
        v = path.vertices
        if len(v):
            segs.append(v)
    return np.vstack(segs) if segs else np.empty((0, 2))


def report_containment(cs, polys):
    """Print how much of the SO contour each aperture contains."""
    from matplotlib.path import Path
    pts = contour_vertices(cs)
    if not len(pts):
        return
    r = np.hypot(pts[:, 0], pts[:, 1])
    print("   SO contour: %d vertices, %.2f-%.2f\" from the MUBLO, "
          "extent %.2f x %.2f\""
          % (len(pts), r.min(), r.max(),
             np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    for label, dx, dy in polys:
        inside = Path(np.column_stack([dx, dy])).contains_points(pts)
        print("   %-26s contains %5.1f%% of the SO contour"
              % (label, 100. * inside.mean()))


def draw_footprints(ax, polys):
    """Outlines only: the slices, drawn individually, hide the source."""
    look = dict((lab, (dx, dy)) for lab, dx, dy in polys)
    # the two NIRSpec pointings: the first solid, the second dashed, so the
    # 1.5" offset between them reads without a second colour
    for i, (label, _) in enumerate(NIRSPEC_POINTINGS):
        ax.plot(*look[label], color=NIRSPEC_COLOUR, lw=2.0, zorder=8,
                linestyle="-" if i == 0 else (0, (5, 3)))
    # Ch1 and Ch4 bracket the wavelength-dependent MRS field; the two middle
    # channels are drawn faint so the growth with wavelength is visible
    # without four equally loud boxes.
    for name, _ in MRS_APERTURES:
        edge = name in ("Ch1", "Ch4")
        ax.plot(*look["MRS %s" % name], color=MRS_COLOUR, zorder=8,
                lw=2.0 if edge else 1.0, alpha=1.0 if edge else 0.45,
                linestyle="-" if edge else (0, (4, 3)))
    # a legend in the corner: at this scale a label hung off an aperture either
    # overlaps a neighbour or runs past the frame
    # the colour key alone; which grating each NIRSpec pointing carries,
    # and why there are two of them, belongs in the caption rather than on
    # a 9" field already carrying nine outlines
    for i, (text, colour) in enumerate([("MIRI MRS", MRS_COLOUR),
                                        ("NIRSpec IFU", NIRSPEC_COLOUR)]):
        ax.text(0.04, 0.965 - 0.075 * i, text, transform=ax.transAxes,
                color=colour, ha="left", va="top", fontsize=FS_LABEL + 3,
                weight="bold", zorder=9,
                bbox=dict(facecolor="white", alpha=0.5, edgecolor="none",
                          boxstyle="square,pad=0.15"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3pa", type=float, default=DEFAULT_V3PA,
                    help="JWST V3 position angle, degrees east of north; the "
                         "Galactic Centre allows 266-284 in the spring window "
                         "and 79-97 in the autumn one")
    ap.add_argument("--size", type=float, default=SIZE.to(u.arcsec).value,
                    help="half-size of the close-up box drawn for scale")
    ap.add_argument("--so-sigma", type=float, default=SO_SIGMA,
                    help="level, in sigma, of the single SO 3(2)-2(1) "
                         "moment 0 contour drawn for the source")
    args = ap.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)
    polys = ifu_polygons(args.v3pa)
    allx = np.concatenate([dx for _, dx, _ in polys])
    ally = np.concatenate([dy for _, dy, _ in polys])
    half = 0.5 * max(allx.max() - allx.min(), ally.max() - ally.min()) \
        + FP_MARGIN
    xc = 0.5 * (allx.max() + allx.min())
    yc = 0.5 * (ally.max() + ally.min())

    fig, ax = plt.subplots(figsize=FIGSIZE)

    data, wcs = cutout(os.path.join(MOSAICS, JWST[1][1]),
                       (half + 1.0) * u.arcsec)
    finite = np.isfinite(data) & (data != 0)
    if finite.sum() > 0.05 * data.size:
        ax.imshow(data, origin="lower", cmap=FP_CMAP,
                  extent=extent_of(wcs, data),
                  norm=simple_norm(data[np.isfinite(data)], stretch="asinh",
                                   asinh_a=ASINH_A, vmin=JWST_VMIN,
                                   vmax=JWST_VMAX))
    else:
        print("   F480M mosaic has %d of %d usable pixels here; drawing the "
              "footprints on an empty field" % (finite.sum(), data.size))
        ax.set_facecolor("0.15")

    ax.set_xlim(xc + half, xc - half)
    ax.set_ylim(yc - half, yc + half)
    ax.set_aspect("equal")
    ax.grid(False)

    # the field the close-up panels of the companion figure cover, for scale
    ax.add_patch(Rectangle((-args.size, -args.size), 2 * args.size,
                           2 * args.size, facecolor="none",
                           edgecolor=CROSS_COLOUR, lw=1.2, linestyle=":",
                           zorder=8))
    so_cs, so_level = so_contour(ax, args.so_sigma)
    draw_footprints(ax, polys)
    crosshair(ax)

    ax.tick_params(direction="out", labelsize=FS_TICK_FP, length=4,
                   top=False, right=False)
    ax.set_xlabel(r"$\Delta\alpha$ ['']", fontsize=FS_AXIS_FP)
    ax.set_ylabel(r"$\Delta\delta$ ['']", fontsize=FS_AXIS_FP)
    fig.tight_layout()

    print("=== proposed IFU footprints (V3PA = %.1f deg)" % args.v3pa)
    for label, dx, dy in polys:
        print("   %-12s %.2f\" x %.2f\" span, centre offset %+.2f, %+.2f\""
              % (label, dx.max() - dx.min(), dy.max() - dy.min(),
                 dx[:-1].mean(), dy[:-1].mean()))
    if so_cs is not None:
        report_containment(so_cs, polys)
    for season, (lo, hi, nom) in sorted(V3PA_WINDOWS.items()):
        print("   %s window: V3PA %.0f-%.0f, nominal %.0f" % (season, lo, hi, nom))

    out = os.path.join(FIGDIR, "MUBLO_ifu_footprints")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=200, bbox_inches="tight")
    print("\n=== wrote %s.{png,pdf}" % out)


if __name__ == "__main__":
    main()

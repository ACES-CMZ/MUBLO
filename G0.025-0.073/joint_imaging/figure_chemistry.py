#!/usr/bin/env python3
"""
The chemical dichotomy figure: which species share the MUBLO's broad wings.

Left column: spectra toward the source and in a surrounding annulus, for one
species of each chemical family.  The shaded bands are the wing windows:
velocities at which none of the five lines shows ambient emission within 30
arcsec of the source, while the broad component is still bright.

Right column: the same cubes integrated over the wing windows, in units of the
map noise, with the MUBLO marked by ticks that leave the beam-sized centre
clear.  The sulfur species show a compact source at the MUBLO; SiO and the
nitrogen-bearing species show noise.

The windows come from the data.  CS 2-1, the brightest and most extended line
here, has ambient emission from about -55 to +110 km/s, a second cloud at -145
to -80 km/s and a weak feature at +155 to +180 km/s; the windows sit in the
gaps.  An earlier version shaded |v - v_sys| = 100-240 km/s, which holds ~13%
of the broad-line flux spread over twice the channels, and mapped
|v - v_sys| < 200 km/s, which is dominated by the ambient cloud.

SiO is shown because it is the standard shock tracer and its absence is part of
the result.  An earlier version of this figure was titled as though SiO did
share the wings.
"""
import os
import sys
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

ACES = os.path.join(config.WORKROOT, "aces")
# parent mosaics, read only for the beam position angle the cutouts lack
MOSAICS = "/orange/adamginsburg/ACES/mosaics/cubes"
FIGDIR = os.path.join(config.ROOT, "png_figures")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

VSYS = 45.0
# wing windows, km/s.  In the HC3N cube, SO 4(5)-4(4) falls at +140 km/s
# relative to v_sys; it is not detected toward the MUBLO, so it does not
# contaminate the red window.
WINDOWS = [(-75.0, -55.0), (115.0, 155.0)]
BASE = 200.0         # |v - VSYS| > BASE is line-free: per-pixel baseline
FIELD = 20.0         # half-width of the maps, arcsec
SNR_LIM = (-3.0, 10.0)
CONTOUR = 5.0        # sigma
MARK = "#39d0ff"

PANELS = [
    ("CS21",  "CS 2-1",       "S",   "sulfur-bearing: broad wings"),
    ("SO32",  "SO 3$_2$-2$_1$", "S", "sulfur-bearing: broad wings"),
    ("SiO21", "SiO 2-1",      "Si",  "shock tracer: no wings"),
    ("H13CN", "H$^{13}$CN 1-0", "H,N", "hydrogen + nitrogen: no wings"),
    ("HC3N",  "HC$_3$N 11-10", "H,N", "hydrogen + nitrogen: no wings"),
]


def beam_pa(key, hdr):
    """Beam position angle; the cutout headers dropped BPA."""
    if "BPA" in hdr:
        return hdr["BPA"]
    path = os.path.join(MOSAICS, "%s_CubeMosaic.fits" % key)
    if not os.path.exists(path):
        return None
    with warnings.catch_warnings():
        # some mosaics are a few bytes short of their nominal size; the
        # header is intact
        warnings.simplefilter("ignore", AstropyUserWarning)
        return fits.getheader(path).get("BPA")


def get(key):
    cpath = os.path.join(ACES, "%s_cube.fits" % key)
    if not os.path.exists(cpath):
        return None
    with fits.open(cpath) as h:
        cube, hdr = h[0].data.astype("float64"), h[0].header
    v = (hdr["CRVAL3"]
         + (np.arange(hdr["NAXIS3"]) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"])
    dv = abs(hdr["CDELT3"])
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(t) for t in wcs.world_to_pixel(COORD)]
    yy, xx = np.mgrid[:cube.shape[1], :cube.shape[2]]
    rad = np.hypot(xx - x, yy - y) * pix
    on = np.nanmean(cube[:, rad < 2.0], axis=1)
    ring = np.nanmean(cube[:, (rad > 6.0) & (rad < 15.0)], axis=1)

    base = np.nanmedian(cube[np.abs(v - VSYS) > BASE], axis=0)
    sel = np.zeros(v.size, bool)
    for lo, hi in WINDOWS:
        sel |= (v >= lo) & (v <= hi)
    wing = np.nansum(cube[sel] - base, axis=0) * dv
    # noise from the scatter of the map away from the source; it is ~2.5x
    # the radiometer value rms * dv * sqrt(N) because adjacent channels are
    # correlated and the baselines ripple
    far = wing[rad > 8.0]
    sigma = 1.4826 * np.nanmedian(np.abs(far - np.nanmedian(far)))
    return dict(v=v, on=on, ring=ring, wing=wing, sigma=sigma, pix=pix,
                x=x, y=y, bmaj=hdr["BMAJ"] * 3600.0,
                bmin=hdr["BMIN"] * 3600.0, bpa=beam_pa(key, hdr))


def draw_map(ax, d, norm, first):
    pix = d["pix"]
    half = int(round(FIELD / pix))
    xc, yc = int(round(d["x"])), int(round(d["y"]))
    ny, nx = d["wing"].shape
    x0, y0 = max(0, xc - half), max(0, yc - half)
    x1, y1 = min(nx, xc + half + 1), min(ny, yc + half + 1)
    snr = d["wing"][y0:y1, x0:x1] / d["sigma"]
    im = ax.imshow(snr, origin="lower", cmap="magma", norm=norm,
                   interpolation="nearest")
    ax.contour(snr, levels=[CONTOUR], colors="w", linewidths=0.7)
    ax.set_xlim(-0.5, snr.shape[1] - 0.5)
    ax.set_ylim(-0.5, snr.shape[0] - 0.5)

    # two ticks pointing at the source; a cross on it would hide a
    # beam-sized detection
    sx, sy = d["x"] - x0, d["y"] - y0
    r0, r1 = 3.5 / pix, 7.5 / pix
    ax.plot([sx - r1, sx - r0], [sy, sy], color=MARK, lw=1.6,
            solid_capstyle="butt", zorder=5)
    ax.plot([sx, sx], [sy + r0, sy + r1], color=MARK, lw=1.6,
            solid_capstyle="butt", zorder=5)

    at_source = d["wing"][yc, xc] / d["sigma"]
    fs.label_panel(ax, "%.1f$\\sigma$ at source" % at_source,
                   loc="upper right", fontsize=7.5)
    if d["bpa"] is not None:
        fs.beam_marker(ax, d["bmaj"], d["bmin"], d["bpa"], pix)
    if first:
        fs.scalebar(ax, pix, length_arcsec=10.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return im, at_source


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    n = len(PANELS)
    fig = plt.figure(figsize=(9.6, 2.3 * n))
    gs = fig.add_gridspec(n, 2, width_ratios=[2.9, 1.0], hspace=0.42,
                          wspace=0.06, top=0.91)
    norm = Normalize(*SNR_LIM)
    maps = []

    print("wing windows %s km/s" % WINDOWS)
    for i, (key, label, chem, family) in enumerate(PANELS):
        d = get(key)
        colour = fs.COLOR[chem]

        ax = fig.add_subplot(gs[i, 0])
        if d is None:
            ax.text(0.5, 0.5, "%s: no data" % label, ha="center",
                    transform=ax.transAxes)
        else:
            for lo, hi in WINDOWS:
                ax.axvspan(lo, hi, color=colour, alpha=0.14, lw=0)
            ax.plot(d["v"], d["ring"] * 1e3, color="0.6", lw=1.0,
                    label="ambient (6-15$^{\\prime\\prime}$ ring)")
            ax.plot(d["v"], d["on"] * 1e3, color=colour, lw=1.4,
                    label="on source ($r<2^{\\prime\\prime}$)")
            ax.axvline(VSYS, color="k", lw=0.6, ls=":", alpha=0.6)
            ax.axhline(0, color="k", lw=0.5, alpha=0.4)
            ax.set_xlim(VSYS - 260, VSYS + 260)
            ax.legend(loc="upper right", fontsize=7.5)
        ax.set_ylabel("mJy beam$^{-1}$")
        # as a title rather than inside the axes: the label is long enough to
        # run into the legend when both sit at the top of the panel
        ax.set_title("%s  --  %s" % (label, family), fontsize=9.5,
                     color=colour, loc="left", pad=3)
        if i == n - 1:
            ax.set_xlabel("$v_{\\rm LSR}$ [km s$^{-1}$]")
        else:
            ax.set_xticklabels([])

        ax2 = fig.add_subplot(gs[i, 1])
        if d is None:
            ax2.set_axis_off()
            continue
        im, at_source = draw_map(ax2, d, norm, first=(i == 0))
        maps.append(ax2)
        print("%-6s sigma = %.4f Jy/beam km/s; %.1f sigma at source"
              % (key, d["sigma"], at_source))

    # one shared colour bar: every map is on the same S/N scale
    for ax2 in maps:
        ax2.apply_aspect()
    top, bot = maps[0].get_position(), maps[-1].get_position()
    # inset so the extend triangles stay within the column of maps
    height = top.y1 - bot.y0
    cax = fig.add_axes([top.x1 + 0.012, bot.y0 + 0.045 * height, 0.012,
                        0.91 * height])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("wing-integrated intensity / $\\sigma$", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.suptitle("Only the sulfur-bearing lines show the MUBLO's broad wings\n"
                 "ACES 12m+7m+TP; shaded: velocities free of ambient emission"
                 " within 30$^{\\prime\\prime}$.\nMaps: those velocities"
                 " integrated, in units of the map noise; contour at"
                 " %.0f$\\sigma$" % CONTOUR,
                 fontsize=11, y=0.998)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_chemistry.%s" % ext))
    print("wrote %s/MUBLO_chemistry.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    main()

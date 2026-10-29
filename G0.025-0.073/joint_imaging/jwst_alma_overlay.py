#!/usr/bin/env python3
"""
ALMA contours on JWST GC Treasury F480M at the MUBLO.

Ginsburg et al. (2024) reported no infrared counterpart from far shallower data.
The full-survey mosaics (f212n/f480m/f770w_mosaic.fits) are blank at this
position, but the per-exposure products are not: F480M covers the MUBLO in six
NRCBLONG exposures of o061 and four NRCALONG exposures of o069, and F212N covers
it in the matching NRCB2 and NRCA1 short-wavelength chips.  F770W does not reach
it.  See find_jwst_pointing.py, and jwst_rgb_overlay.py for the colour version.

Outputs in png_figures/:
    MUBLO_JWST_F480M.{png,pdf}
plus an aperture test for a point source at the ALMA position.
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.visualization import (AsinhStretch, ImageNormalize,
                                   PercentileInterval)
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

F480 = "/orange/adamginsburg/jwst/gc-treasury/F480M/pipeline"
OBS = [("jw10678-o061_t001_nircam_clear-f480m-merged_i2d.fits", "o061"),
       ("jw10678-o069_t001_nircam_clear-f480m-merged_i2d.fits", "o069")]
FIGDIR = os.path.join(config.ROOT, "png_figures")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

ALMA = [("B7", "ALMA 337 GHz", "#39d0ff"),
        ("B9", "ALMA 641 GHz", "#ff5e5e"),
        ("SO32", "SO 3$_2$-2$_1$", "#7CFC00")]

_cache = {}


def cutout(fname, size):
    with fits.open(os.path.join(F480, fname), memmap=True) as h:
        sci = h["SCI"] if "SCI" in h else h[1]
        w = WCS(sci.header).celestial
        cut = Cutout2D(sci.data, COORD, size, wcs=w, copy=True)
    return np.asarray(cut.data, dtype="float64"), cut.wcs


def alma_layer(key):
    if key in _cache:
        return _cache[key]
    label, colour = next((l, c) for k, l, c in ALMA if k == key)
    if key in mmc.CONTINUUM:
        path = mmc.CONTINUUM[key]["path"]
        d = np.squeeze(fits.getdata(path)).astype("float64")
        while d.ndim > 2:
            d = d[0]
        w = WCS(fits.getheader(path)).celestial
        fin = np.isfinite(d)
        # a plain std over the first rows of the array is dominated by whatever
        # happens to lie there; clip instead, or the 5 sigma level lands at
        # ~0.8 x peak and only the brightest knot is drawn
        _, _, rms = sigma_clipped_stats(d[fin])
        lev = float(rms) * np.array([5.0, 10, 20, 40, 80])
        lev = lev[lev < np.nanmax(d[fin])]
    else:
        path = os.path.join(config.WORKROOT, "cs_analysis", "%s_W.fits" % key)
        d = fits.getdata(path).astype("float64")
        w = WCS(fits.getheader(path)).celestial
        fin = np.isfinite(d)
        lev = np.nanmax(d[fin]) * np.array([0.3, 0.5, 0.7, 0.9])
    _cache[key] = (d, w, np.atleast_1d(lev), label, colour)
    return _cache[key]


def draw(ax, shape):
    """Contour the ALMA layers, keeping the axes on the JWST cutout.

    A contour drawn through a WCS transform carries its own data limits, and
    the ALMA images are far larger than these cutouts, so matplotlib autoscales
    out to the full ALMA field and the JWST data become an invisible speck.
    Pin the limits back afterwards.
    """
    ny, nx = shape
    handles = []
    for key, _, _ in ALMA:
        d, w, lev, label, colour = alma_layer(key)
        if len(lev) == 0:
            continue
        ax.contour(d, levels=np.sort(lev), transform=ax.get_transform(w),
                   colors=colour, linewidths=0.8)
        handles.append(plt.Line2D([], [], color=colour, lw=1.3, label=label))
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_autoscale_on(False)
    return handles


def photometry(size=6.0 * u.arcsec):
    print("JWST F480M at the MUBLO: aperture against the local background.\n")
    print("%-6s %8s %13s %13s %9s %12s"
          % ("obs", "pix\"", "on (MJy/sr)", "bkg (MJy/sr)", "excess",
             "3sig limit"))
    print("-" * 68)
    for fname, tag in OBS:
        d, w = cutout(fname, size)
        pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
        ny, nx = d.shape
        yy, xx = np.mgrid[:ny, :nx]
        x0, y0 = [float(t) for t in w.world_to_pixel(COORD)]
        r = np.hypot(xx - x0, yy - y0) * pix
        on = (r < 0.16) & np.isfinite(d)
        bg = (r > 0.8) & (r < 2.0) & np.isfinite(d)
        if on.sum() < 3 or bg.sum() < 50:
            print("%-6s insufficient pixels" % tag)
            continue
        mean_on = float(np.nanmean(d[on]))
        _, med_bg, std_bg = sigma_clipped_stats(d[bg])
        excess = (mean_on - med_bg) / std_bg if std_bg > 0 else np.nan
        sr_per_pix = (pix * u.arcsec).to(u.rad).value ** 2
        lim_mjy = 3 * std_bg * np.sqrt(on.sum()) * sr_per_pix * 1e9
        print("%-6s %8.4f %13.2f %13.2f %8.1f s %9.3f mJy"
              % (tag, pix, mean_on, med_bg, excess, lim_mjy))
    print("\n(The field is crowded, so the scatter used here is set by "
          "neighbouring\n stars as much as by noise: treat the limit as "
          "indicative.)")


# The zoom panels use fixed limits rather than a percentile interval: over a
# 1.5 arcsec box the percentiles are set by whichever star happens to fall in
# the frame, so the stretch changed between the two observations and the
# diffuse emission could not be compared by eye.
ZOOM_VLIM = (-0.5, 100.0)


def make_figure(sizes=(6.0, 1.5)):
    fig = plt.figure(figsize=(11.0, 9.0))
    n = 0
    for fname, tag in OBS:
        for sz in sizes:
            n += 1
            d, w = cutout(fname, sz * u.arcsec)
            ax = fig.add_subplot(2, 2, n, projection=w)
            fin = np.isfinite(d)
            if sz == min(sizes):
                norm = ImageNormalize(vmin=ZOOM_VLIM[0], vmax=ZOOM_VLIM[1],
                                      stretch=AsinhStretch(0.05))
            else:
                norm = ImageNormalize(d[fin], interval=PercentileInterval(99.3),
                                      stretch=AsinhStretch(0.05))
            ax.imshow(d, origin="lower", cmap="gray_r", norm=norm)
            h = draw(ax, d.shape)
            ax.plot(COORD.ra.deg, COORD.dec.deg, marker="+", color="#ff00ff",
                    ms=13, mew=1.5, transform=ax.get_transform("world"),
                    zorder=6)
            # address the axes by what they are, not by index: the NIRCam WCS
            # is rotated ~90 deg here, so coords[0] is Dec, not RA
            ra, dec = ax.coords["ra"], ax.coords["dec"]
            ra.set_major_formatter("hh:mm:ss.ss")
            dec.set_major_formatter("dd:mm:ss.s")
            for c_, lab in ((ra, "RA (J2000)"), (dec, "Dec (J2000)")):
                c_.set_ticklabel(fontsize=6.5, exclude_overlapping=True)
                c_.set_axislabel(lab, fontsize=8)
            ax.grid(False)
            ax.set_title("F480M %s, %.1f$^{\\prime\\prime}$ field" % (tag, sz),
                         fontsize=10)
            if n == 1 and h:
                ax.legend(handles=h, fontsize=7.5, loc="lower left",
                          framealpha=0.65)
    fig.suptitle("ALMA contours on JWST GC Treasury F480M (4.8 $\\mu$m) at the "
                 "MUBLO\n"
                 "cyan 337 GHz, red 641 GHz (5, 10, 20, 40, 80$\\sigma$); green "
                 "SO $3_2$-$2_1$ (0.3-0.9 of peak); magenta cross = ALMA "
                 "position.\n"
                 "F770W does not cover this position.", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_JWST_F480M.%s" % ext), dpi=200)
    plt.close(fig)
    print("\nwrote %s/MUBLO_JWST_F480M.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    photometry()
    make_figure()

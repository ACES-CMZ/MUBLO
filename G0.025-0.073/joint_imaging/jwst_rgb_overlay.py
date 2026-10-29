#!/usr/bin/env python3
"""
ALMA contours on the JWST GC Treasury RGB mosaics at the MUBLO.

The RGB images (R = F480M, G = mean, B = F212N) carry AVM WCS in the PNG
headers, so they can be used directly as a background.  All three channels have
real data at the MUBLO: the survey-level mosaics (f212n/f480m_mosaic.fits) are
blank here, but the per-exposure products are not -- F212N covers the position
in six NRCB2 exposures of o061 and four NRCA1 exposures of o069, and F480M in
the matching long-wavelength chips.  The composite is therefore a true two-band
colour map, which is what makes the extinction of the diffuse emission visible
by eye.

Astrometry of the AVM headers is approximate (the Treasury reduction is still
being refined), so contour-to-image registration here is indicative at the
~0.1 arcsec level, not a measurement.

Outputs in png_figures/:
    MUBLO_JWST_RGB.{png,pdf}          two observations x three zooms
    MUBLO_JWST_RGB_variants.{png,pdf} the three stretches side by side
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import proj_plane_pixel_scales
from PIL import Image
from pyavm import AVM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
from jwst_alma_overlay import alma_layer  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

_decoded = {}

PNGDIR = "/orange/adamginsburg/jwst/gc-treasury/pngs"
TEMPLATE = "GCTreasury_%s_RGB_480-mean-212%s.png"
OBS = ["o061", "o069"]
# "_vminmax" is the fixed-cut build: asinh between -0.5 and 100 MJy/sr, the
# same limits for every field, so one surface brightness is one colour
# everywhere.  The unsuffixed and "_log" builds stretch each field on its own
# percentiles, which makes equal sky look different from pointing to pointing.
# See jwst_gc_pipeline/monitoring/skyview.py.
VARIANTS = [("", "percentile"), ("_log", "log"),
            ("_vminmax", "fixed cuts, -0.5 to 100 MJy/sr")]
FIGDIR = os.path.join(config.ROOT, "png_figures")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

# contour colours chosen to survive on a red/orange background
ALMA_RGB = {"B7": ("ALMA 337 GHz", "#00e5ff"),
            "B9": ("ALMA 641 GHz", "#ffffff"),
            "SO32": ("SO 3$_2$-2$_1$", "#ff00ff")}


def rgb_cutout(tag, variant, size_arcsec):
    """Crop the AVM-tagged RGB PNG around the MUBLO without loading a mosaic.

    PIL rows run from the top of the image; the AVM/FITS WCS counts y from the
    bottom, so the crop box is built in PIL coordinates and the array flipped
    back to origin='lower' afterwards.
    """
    path = os.path.join(PNGDIR, TEMPLATE % (tag, variant))
    if _decoded.get("path") != path:
        _decoded.clear()
        _decoded["path"] = path
        _decoded["wcs"] = AVM.from_image(path).to_wcs()
        # these are 80-100 MB PNGs; decoding one takes ~30 s, so keep the last
        # one around rather than re-reading it for every zoom level
        _decoded["im"] = Image.open(path).convert("RGB")
    w = _decoded["wcs"].deepcopy()
    im = _decoded["im"]
    nx, ny = im.size
    w.pixel_shape = (nx, ny)
    scale = float(proj_plane_pixel_scales(w)[0] * 3600.0)
    x, y = [float(t) for t in w.world_to_pixel(COORD)]
    half = int(round(0.5 * size_arcsec / scale))
    x0, x1 = int(round(x)) - half, int(round(x)) + half + 1
    y0, y1 = int(round(y)) - half, int(round(y)) + half + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, nx), min(y1, ny)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("%s%s does not cover the MUBLO" % (tag, variant))
    arr = np.asarray(im.crop((x0, ny - y1, x1, ny - y0)),
                     dtype="float64")[::-1] / 255.0
    wc = w.deepcopy()
    wc.wcs.crpix[0] -= x0
    wc.wcs.crpix[1] -= y0
    wc.pixel_shape = (x1 - x0, y1 - y0)
    return arr, wc, scale


def contours(ax, shape, keys=("B7", "B9", "SO32")):
    ny, nx = shape[:2]
    handles = []
    for key in keys:
        d, w, lev, _, _ = alma_layer(key)
        if len(lev) == 0:
            continue
        label, colour = ALMA_RGB[key]
        ax.contour(d, levels=np.sort(lev), transform=ax.get_transform(w),
                   colors=colour, linewidths=0.7)
        handles.append(plt.Line2D([], [], color=colour, lw=1.3, label=label))
    # a contour carries the data limits of its own (much larger) image through
    # the WCS transform, so pin the axes back onto the cutout
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_autoscale_on(False)
    return handles


def dress(ax, sz, scale, title):
    ax.plot(COORD.ra.deg, COORD.dec.deg, marker="+", color="#39ff14", ms=12,
            mew=1.4, transform=ax.get_transform("world"), zorder=6)
    ra, dec = ax.coords["ra"], ax.coords["dec"]
    ra.set_major_formatter("hh:mm:ss.ss")
    dec.set_major_formatter("dd:mm:ss.s")
    for c_, lab in ((ra, "RA (J2000)"), (dec, "Dec (J2000)")):
        c_.set_ticklabel(fontsize=6.5, exclude_overlapping=True)
        c_.set_axislabel(lab, fontsize=8)
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    bar = 1.0 if sz > 4 else 0.2
    fs.scalebar(ax, scale, length_arcsec=bar)


def main_figure(variant="_vminmax", sizes=(30.0, 8.0, 2.0)):
    fig = plt.figure(figsize=(12.0, 8.2))
    n = 0
    for tag in OBS:
        for sz in sizes:
            n += 1
            arr, w, scale = rgb_cutout(tag, variant, sz)
            ax = fig.add_subplot(len(OBS), len(sizes), n, projection=w)
            ax.imshow(arr, origin="lower")
            h = contours(ax, arr.shape) if sz <= 10 else []
            dress(ax, sz, scale,
                  "%s, %.0f$^{\\prime\\prime}$" % (tag, sz) if sz >= 1
                  else "%s, %.1f$^{\\prime\\prime}$" % (tag, sz))
            if n == 2 and h:
                ax.legend(handles=h, fontsize=7, loc="lower left",
                          framealpha=0.6)
    fig.suptitle("ALMA contours on the JWST GC Treasury RGB "
                 "(R = F480M, G = mean, B = F212N) at the MUBLO\n"
                 "green cross = ALMA position; contours at 5, 10, 20, "
                 "40, 80$\\sigma$ (continuum) and 0.3-0.9 of peak (SO).\n"
                 "Background: fixed asinh cuts, $-$0.5 to 100 MJy/sr.",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_JWST_RGB.%s" % ext), dpi=200)
    plt.close(fig)
    print("wrote %s/MUBLO_JWST_RGB.{png,pdf}" % FIGDIR)


def variant_figure(size=8.0):
    fig = plt.figure(figsize=(12.0, 8.0))
    n = 0
    for tag in OBS:
        for suffix, name in VARIANTS:
            n += 1
            arr, w, scale = rgb_cutout(tag, suffix, size)
            ax = fig.add_subplot(len(OBS), len(VARIANTS), n, projection=w)
            ax.imshow(arr, origin="lower")
            contours(ax, arr.shape, keys=("B7",))
            dress(ax, size, scale, "%s, %s stretch" % (tag, name))
    fig.suptitle("Stretch comparison for the RGB background, "
                 "%.0f$^{\\prime\\prime}$ field" % size, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_JWST_RGB_variants.%s" % ext),
                    dpi=200)
    plt.close(fig)
    print("wrote %s/MUBLO_JWST_RGB_variants.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    var = sys.argv[1] if len(sys.argv) > 1 else "_vminmax"
    main_figure(variant=var)
    variant_figure()

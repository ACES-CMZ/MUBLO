#!/usr/bin/env python3
"""
The MUBLO with ALMA, JWST and Roman side by side, at print size (AASTeX figure*, 7.1 in).

Top row, ALMA emission: the Band 3, 7 and 9 continuum (native joint resolution, images before the JvM correction,
in units of their own off-source scatter, as in make_morphology_figure.publication_figure) and the SO 3(2)-2(1)
matched-filter integrated intensity (0.25" beam, in units of its off-source scatter; matched_filter_mom0.py).
Bottom row, infrared absorption: JWST NIRCam F480M and F212N (program 10678 survey mosaics, as read by
roman_extinction.load) and Roman WFI
F213 and F146 (program 1054, romancal 1.2.0 coadds), each divided by its local background (40th percentile of the
1.2-4" annulus) and shown with the absorption stretch of roman_behind_stars.absorption_stretch (local background
mid-grey, half of it black, asinh above it).  The infrared images are reprojected (bilinear) onto one north-up
0.03" grid; the Roman frames are rotated on the sky, so their pixel axes cannot be used directly.

Every panel spans the same +-1.5" about the nominal position (RA 266.4905821, Dec -28.9529931).  The legend lives
in the LaTeX caption (mublo_paper2/claude_jwst.tex): + = adopted compact source (adopted_centre.CENTRE), cyan
contours on the infrared panels = Band 7 continuum at the 0.25" matched beam, 5 and 20 sigma, filled circle = beam or PSF FWHM.

Output: png_figures/MUBLO_alma_jwst_roman.{png,pdf}; numbers used in the caption go to stdout.

Usage:
    python make_multifacility_figure.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy import units as u  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.wcs import WCS  # noqa: E402
from matplotlib.colors import FuncNorm  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402
from reproject import reproject_interp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adopted_centre as ac  # noqa: E402
import config  # noqa: E402
import hdr_colormap as hdr  # noqa: E402
import make_line_morphology_figure as lmf  # noqa: E402
import make_morphology_figure as mmf  # noqa: E402
from roman_extinction import load as load_ir, measure_fwhm  # noqa: E402

HALF = 1.5                        # panel half width, arcsec
GRID_PIX = 0.03                   # common infrared grid, arcsec
GRID_HALF = 4.5                   # half width of the reprojected infrared grid (covers the 1.2-4" background ring)
DEPTH, TOP = 0.5, 30.0            # absorption stretch: I/I_bg = DEPTH is black, 1 is mid-grey, TOP is white
B7_LEVELS = [5, 20]
CYAN = "#00e5ff"
ALMA = [("ALMA 92.7 GHz", "B3"), ("ALMA 337 GHz", "B7"), ("ALMA 641 GHz", "B9")]
IR = [("JWST F480M", "JWST F480M", 4.83), ("JWST F212N", "JWST F212N", 2.12),
      ("Roman F213", "F213", 2.13), ("Roman F146", "F146", 1.46)]
FIGDIR = os.path.join(config.ROOT, "png_figures")
HALO = [pe.withStroke(linewidth=1.5, foreground="k")]

# the continuum and line helpers read these module globals for their cutout size and axis limits
mmf.HALF = HALF
mmf.SIZE = (2 * HALF + 0.2) * u.arcsec
lmf.HALF = HALF


def stretch_forward(x):
    x = np.asarray(x, dtype=float)
    lo = 0.5 * (x - DEPTH) / (1.0 - DEPTH)
    hi = 0.5 + 0.5 * np.arcsinh(np.clip(x - 1.0, 0, None) / 0.5) / np.arcsinh((TOP - 1.0) / 0.5)
    return np.where(x < 1.0, lo, hi)


def stretch_inverse(y):
    y = np.asarray(y, dtype=float)
    lo = DEPTH + 2.0 * y * (1.0 - DEPTH)
    hi = 1.0 + 0.5 * np.sinh((y - 0.5) * 2.0 * np.arcsinh((TOP - 1.0) / 0.5))
    return np.where(y < 0.5, lo, hi)


def ir_grid():
    """North-up TAN grid about the nominal position, and its offsets (arcsec) from that position."""
    n = int(round(2 * GRID_HALF / GRID_PIX)) | 1
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [mmf.COORD.ra.deg, mmf.COORD.dec.deg]
    w.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    w.wcs.cdelt = [-GRID_PIX / 3600.0, GRID_PIX / 3600.0]
    c = (n - 1) / 2.0
    ext = [(c + 0.5) * GRID_PIX, (c - n + 0.5) * GRID_PIX, (-0.5 - c) * GRID_PIX, (n - 0.5 - c) * GRID_PIX]
    off = (np.arange(n) - c) * GRID_PIX
    e, nn = np.meshgrid(-off, off)
    return w, (n, n), ext, np.hypot(e, nn)


def ir_panel(ax, label, band, lam, grid, b7):
    w_out, shape, ext, r = grid
    d, w = load_ir(band)
    pix = abs(np.linalg.det(w.pixel_scale_matrix)) ** 0.5 * 3600.0
    fwhm, _ = measure_fwhm(d, pix)
    img, _ = reproject_interp((d, w), w_out, shape_out=shape, order="bilinear")
    ring = img[(r > 1.2) & (r < 4.0) & np.isfinite(img)]
    bg = np.percentile(ring, 40)
    x = img / bg
    norm = FuncNorm((stretch_forward, stretch_inverse), vmin=DEPTH, vmax=TOP, clip=True)
    im = ax.imshow(x, origin="lower", cmap="gray", norm=norm, extent=ext, interpolation="nearest")
    snr7, ext7 = b7
    ax.contour(snr7, levels=B7_LEVELS, colors=CYAN, linewidths=0.6, origin="lower", extent=ext7, alpha=0.9)
    ax.text(0.04, 0.96, "%s\n%.2f $\\mu$m" % (label, lam), transform=ax.transAxes, ha="left", va="top", color="w",
            fontsize=lmf.FS_NAME, linespacing=1.1, path_effects=HALO, zorder=8)
    ax.add_patch(Circle((HALF - 0.2, -HALF + 0.2), fwhm / 2.0, fc="w", ec="k", lw=0.5, zorder=6))
    return im, dict(fwhm=float(fwhm), bg=float(bg), pix=float(pix))


def line_panel(ax, key, info):
    data, ext, _ = lmf.load(key)
    sig = info[key]["sigma_off"]
    im = ax.imshow(data / sig, origin="lower", cmap="gray", extent=ext, interpolation="nearest")   # HDR set in main
    ax.text(0.04, 0.96, "ALMA SO $3_2$$-$$2_1$", transform=ax.transAxes, ha="left", va="top", color="w",
            fontsize=lmf.FS_NAME, path_effects=HALO, zorder=8)
    ax.add_patch(Circle((HALF - 0.2, -HALF + 0.2), 0.125, fc="w", ec="k", lw=0.5, zorder=6))
    return im, float(np.nanmax(data / sig))


def alma_panel(ax, label, band, scalebar=False):
    snr, ext, sig, beam = mmf.continuum_snr(band)
    im = ax.imshow(snr, origin="lower", cmap="gray", extent=ext, interpolation="nearest")   # HDR set in main
    ax.text(0.04, 0.96, label, transform=ax.transAxes, ha="left", va="top", color="w", fontsize=lmf.FS_NAME,
            path_effects=HALO, zorder=8)
    ax.add_patch(Ellipse((HALF - 0.2, -HALF + 0.2), beam.minor.to_value(u.arcsec), beam.major.to_value(u.arcsec),
                         angle=beam.pa.to_value(u.deg), fc="w", ec="k", lw=0.5, zorder=6))
    if scalebar:
        x1, y = -HALF + 0.30, -HALF + 0.22
        ax.plot([x1 + 0.5, x1], [y, y], color="w", lw=1.6, solid_capstyle="butt", zorder=7,
                path_effects=[pe.withStroke(linewidth=2.6, foreground="k")])
        ax.text(x1 + 0.25, y + 0.05, "%d au" % (0.5 * mmf.AU_PER_ARCSEC), ha="center", va="bottom", color="w",
                fontsize=lmf.FS_INFO, path_effects=HALO, zorder=8)
    return im, (snr, ext), dict(sigma_uJy=float(sig * 1e6), peak=float(np.nanmax(snr)),
                                beam=[beam.major.to_value(u.arcsec), beam.minor.to_value(u.arcsec)])


def b7_matched():
    """Band 7 continuum at the 0.25" matched beam (make_matched_cubes.py) in units of its off-source scatter
    (1.4826 MAD over r > 1.4" of the 4" map); the native map is too speckled at 5 sigma for a clean contour."""
    path = os.path.join(config.WORKROOT, "matched", "cont_B7_matched.fits")
    d = np.squeeze(fits.getdata(path)).astype(float)
    while d.ndim > 2:
        d = d[0]
    hdr = fits.getheader(path)
    pix = abs(hdr["CDELT1"]) * 3600.0
    cx, cy = (float(t) for t in WCS(hdr).celestial.world_to_pixel(mmf.COORD))
    ny, nx = d.shape
    yy, xx = np.indices(d.shape)
    r = np.hypot(xx - cx, yy - cy) * pix
    off = d[(r > 1.4) & np.isfinite(d)]
    sig = 1.4826 * np.median(np.abs(off - np.median(off)))
    ext = [(cx + 0.5) * pix, (cx - nx + 0.5) * pix, (-0.5 - cy) * pix, (ny - 0.5 - cy) * pix]
    return d / sig, ext, float(sig)


def style(ax, first_col, bottom_row):
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([1, 0, -1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=lmf.FS_TICK, direction="in", color="k", length=3, top=True, right=True,
                   labelleft=first_col, labelbottom=bottom_row)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    ax.grid(False)
    ce, cn = adopted_offset()
    ax.plot(ce, cn, "+", color="w", ms=6, mew=0.9, zorder=9,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="k")])


def adopted_offset():
    c, n0 = ac.CENTRE, mmf.COORD
    return ((c.ra.deg - n0.ra.deg) * np.cos(n0.dec.rad) * 3600.0, (c.dec.deg - n0.dec.deg) * 3600.0)


def main():
    info = json.load(open(os.path.join(config.WORKROOT, "matched_filter_mom0", "mf_mom0.json")))
    left, right_pad, bottom, top_pad, cbw = 0.42, 0.74, 0.40, 0.05, 0.11       # inches
    ncol, nrow = 4, 2
    W = lmf.WIDTH_IN
    pw = (W - left - right_pad) / ncol
    height = bottom + nrow * pw + top_pad
    fig = plt.figure(figsize=(W, height))

    def axes(row, col):
        return fig.add_axes([(left + col * pw) / W, (bottom + (nrow - 1 - row) * pw) / height, pw / W, pw / height])

    summary = {}
    ims_a = []
    for col, (label, band) in enumerate(ALMA):
        ax = axes(0, col)
        im_a, _, summary[band] = alma_panel(ax, label, band, scalebar=(col == 0))
        style(ax, col == 0, False)
        ims_a.append(im_a)
    snr7, ext7, sig7 = b7_matched()
    b7 = (snr7, ext7)
    summary["B7_matched"] = dict(sigma_mJy=sig7 * 1e3, peak=float(np.nanmax(snr7)))
    ax = axes(0, 3)
    im_a2, summary["SO32_peak"] = line_panel(ax, "SO32", info)
    style(ax, False, False)
    ims_a.append(im_a2)
    norm_a = hdr.apply(ims_a)
    summary["alma_range"] = [norm_a.vmin, norm_a.vmax]

    grid = ir_grid()
    for col, (label, band, lam) in enumerate(IR):
        ax = axes(1, col)
        im_i, summary[band] = ir_panel(ax, label, band, lam, grid, b7)
        style(ax, col == 0, True)

    fig.text((left + ncol * pw / 2) / W, 0.05 / height, "$\\Delta\\alpha$ (arcsec)", ha="center", va="bottom",
             fontsize=lmf.FS_AXIS)
    fig.text(0.02 / W, (bottom + nrow * pw / 2) / height, "$\\Delta\\delta$ (arcsec)", ha="left", va="center",
             rotation=90, fontsize=lmf.FS_AXIS)
    x0 = (left + ncol * pw + 0.07) / W
    for row, im, ticks, lab, fmt in ((0, im_a, None, "$I_\\nu/\\sigma$, $W/\\sigma$", "%d"),
                                     (1, im_i, [0.5, 0.75, 1, 2, 5, 30], "$I/I_{\\rm bg}$", "%g")):
        y0 = bottom + (nrow - 1 - row) * pw
        cax = fig.add_axes([x0, (y0 + 0.06 * pw) / height, cbw / W, 0.88 * pw / height])
        cb = fig.colorbar(im, cax=cax)
        if ticks is None:
            hdr.set_ticks(cb, norm_a)
        else:
            cb.set_ticks(ticks)
            cb.set_ticklabels([(fmt % t).replace("-", "−") for t in ticks])
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=lmf.FS_TICK)
        cb.set_label(lab, fontsize=lmf.FS_AXIS)
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_alma_jwst_roman.%s" % ext), dpi=300, bbox_inches=None)
    plt.close(fig)
    summary["adopted_offset_arcsec"] = list(adopted_offset())
    print("wrote %s/MUBLO_alma_jwst_roman.{png,pdf}" % FIGDIR)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Morphology figure: the continuum at native joint resolution, and the lines.

The joint TM1+TM2 continuum images reach 0.072" (Band 7) and 0.087" (Band 9),
five to eight times finer than the Band 3 data that defined the source in
Ginsburg et al. (2024).  At that resolution the MUBLO is resolved, which is
what this figure is for.  The bottom row shows the line emission at the common
0.25" beam of the excitation analysis, for the lowest and highest upper-level
energy detected.

    python make_morphology_figure.py                  # MUBLO_morphology: per-pixel Gaussian-fit W, 5 sigma mask
    python make_morphology_figure.py --matched-filter # MUBLO_morphology_mf: print-size version (see below)
    --half H   half-width of every panel in arcsec (default 1.0, i.e. a 2" field for continuum and lines alike)

The --matched-filter version reads the maps of matched_filter_mom0.py (run that first) and is drawn for the
paper: AASTeX figure* width, a gap-free 2x3 grid sharing both axes, in-panel labels only (title, legend and
beam sizes are in the caption, mublo_paper2/claude_figures.tex).  Both rows are in units of the off-source
scatter and nothing is masked, so the background level is visible next to the source.  The continuum
panels are the images *before* the JvM correction, without primary-beam correction, divided by the noise
of obs_summary.py (r = 1.5-6"): the continuum is fully cleaned, so JvM scales the noise by epsilon ~0.4
but not the source, and a JvM-based sigma would overstate the significance by ~1/epsilon.  (The line
cubes are barely cleaned, so there the source and noise scale together.)  Lines: r > 1.4".  The line panels are drawn by make_line_morphology_figure.panel, so
they match the line-morphology figure.
"""
import json
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.visualization import simple_norm
from astropy.wcs import WCS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import AsinhNorm  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import hdr_colormap as hdr  # noqa: E402
import make_line_morphology_figure as lmf  # noqa: E402
import obs_summary as osm  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
FIGDIR = os.path.join(config.ROOT, "png_figures")
HALF = float(sys.argv[sys.argv.index("--half") + 1]) if "--half" in sys.argv else 1.0
SIZE = (2 * HALF + 0.2) * u.arcsec          # continuum cutout; panels show +-HALF

CONT = [
    ("Band 3, 92.7 GHz", mmc.CONTINUUM["B3"]["path"]),
    ("Band 7, 337 GHz (joint)", mmc.CONTINUUM["B7"]["path"]),
    ("Band 9, 641 GHz (joint)", mmc.CONTINUUM["B9"]["path"]),
]
LINEPANELS = [("SO32", "SO 3(2)-2(1), $E_u$=9 K"),
              ("SO2_431", "SO$_2$ 4(3,1)-3(2,2), $E_u$=31 K"),
              ("SO8877", "SO 8(8)-7(7), $E_u$=87 K")]


def beam_patch(ax, beam, colour="w"):
    """Beam ellipse for an axis whose units are arcsec offsets."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x = xlim[0] + 0.12 * (xlim[1] - xlim[0])
    y = ylim[0] + 0.12 * (ylim[1] - ylim[0])
    ax.add_patch(Ellipse((x, y), beam.minor.to(u.arcsec).value,
                         beam.major.to(u.arcsec).value,
                         angle=beam.pa.to(u.deg).value,
                         facecolor=colour, edgecolor="k", lw=0.6, zorder=6))


def offset_extent(shape, pix, centre=None):
    """imshow extent in arcsec offsets, RA increasing to the left."""
    ny, nx = shape
    x0, y0 = ((nx - 1) / 2.0, (ny - 1) / 2.0) if centre is None else centre
    return ((x0 + 0.5) * pix, -(nx - 1 - x0 + 0.5) * pix,
            -(y0 + 0.5) * pix, (ny - 1 - y0 + 0.5) * pix)


def continuum_row(fig, axs):
    """Top row: the continuum at native joint resolution."""
    for col, (label, path) in enumerate(CONT):
        hdul = fits.open(path)
        data = np.squeeze(hdul[0].data)
        while data.ndim > 2:
            data = data[0]
        hdr = hdul[0].header
        beam = radio_beam.Beam.from_fits_header(hdr)
        wcs = WCS(hdr).celestial
        hdul.close()
        cut = Cutout2D(data, COORD, SIZE, wcs=wcs)
        pix = abs(hdr["CDELT1"]) * 3600.0

        ax = axs[col]
        cx, cy = cut.input_position_cutout
        extent = offset_extent(cut.data.shape, pix, centre=(cx, cy))
        im = ax.imshow(cut.data * 1e3, origin="lower", cmap="inferno",
                       extent=extent,
                       norm=simple_norm(cut.data * 1e3, stretch="asinh",
                                        percent=99.7))
        ax.set_title("%s\nbeam %.3f x %.3f\"" % (label,
                                                 beam.major.to(u.arcsec).value,
                                                 beam.minor.to(u.arcsec).value),
                     fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("mJy beam$^{-1}$", fontsize=8)
        ax.set_xlim(HALF, -HALF)
        ax.set_ylim(-HALF, HALF)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.grid(False)
        beam_patch(ax, beam)
        if col == 0:
            # fs.scalebar assumes x increases to the right; RA offsets increase to the left here
            xb = -HALF + 0.08 * 2 * HALF
            yb = -HALF + 0.10 * 2 * HALF
            ax.plot([xb + 0.5, xb], [yb, yb], color="w", lw=2.2, solid_capstyle="butt", zorder=6)
            ax.text(xb + 0.25, yb + 0.03, '0.5" = %d au' % round(0.5 * 8200), color="w", fontsize=8,
                    ha="center", va="bottom", zorder=6)
            ax.set_ylabel('$\\Delta\\delta$ ["]')
        ax.tick_params(labelsize=8)


def matched_filter_row(fig, axs):
    """Bottom row: velocity matched-filter W, unmasked, with contours in units of the off-source scatter."""
    mfdir = os.path.join(config.WORKROOT, "matched_filter_mom0")
    info = json.load(open(os.path.join(mfdir, "mf_mom0.json")))
    for col, (key, label) in enumerate(LINEPANELS):
        ax = axs[col]
        data = fits.getdata(os.path.join(mfdir, "%s_mfW.fits" % key))
        hdr = fits.getheader(os.path.join(mfdir, "%s_mfW.fits" % key))
        sig = info[key]["sigma_off"]
        lpix = abs(hdr["CDELT1"]) * 3600.0
        lwcs = WCS(hdr).celestial
        lcx, lcy = [float(t) for t in lwcs.world_to_pixel(COORD)]
        lext = offset_extent(data.shape, lpix, centre=(lcx, lcy))
        norm = AsinhNorm(linear_width=4 * sig, vmin=-4 * sig, vmax=np.nanmax(data))
        im = ax.imshow(data, origin="lower", cmap="viridis", extent=lext, norm=norm)
        ax.contour(data / sig, levels=[-3], colors="w", linewidths=0.7, linestyles="--", origin="lower", extent=lext)
        pos = [lv for lv in (3, 5, 10, 20) if lv < np.nanmax(data) / sig]
        ax.contour(data / sig, levels=pos, colors="w", linewidths=0.6, origin="lower", extent=lext)
        ax.set_title("%s\nmatched filter, $\\sigma$ = %.0f K km s$^{-1}$ (r > %.1f\"), peak %.0f$\\sigma$"
                     % (label, sig, info[key]["r_off"], np.nanmax(data) / sig), fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("K km s$^{-1}$ (ticks in units of $\\sigma$)", fontsize=8)
        ticks = [t * sig for t in (-3, 0, 3, 10, 30) if t * sig <= np.nanmax(data)]
        cb.set_ticks(ticks)
        cb.set_ticklabels(["%d$\\sigma$" % round(t / sig) for t in ticks])
        ax.set_xlim(HALF, -HALF)
        ax.set_ylim(-HALF, HALF)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.grid(False)
        beam_patch(ax, mmc.TARGET_BEAM)
        ax.set_xlabel('$\\Delta\\alpha$ ["]')
        if col == 0:
            ax.set_ylabel('$\\Delta\\delta$ ["]')
        ax.tick_params(labelsize=8)


# ---------------------------------------------------------------- print version (--matched-filter)
PUB_CONT = [("Band 3, 92.7 GHz", "B3"), ("Band 7, 337 GHz", "B7"), ("Band 9, 641 GHz", "B9")]
PUB_LINES = ["SO32", "SO2_431", "SO8877"]
AU_PER_ARCSEC = 8200            # 8.2 kpc


def continuum_snr(band):
    """Continuum cutout in units of its off-source scatter, extent in arcsec offsets, sigma and beam.
    Images before the JvM correction and without primary-beam correction (Band 3: delivered pbcor x pb)."""
    if band == "B3":
        path = mmc.CONTINUUM["B3"]["path"]
    else:
        path = os.path.join(config.IMAGEDIR, band, "G0.025-0.073_%s_joint_cont.image.tt0.fits" % band)
    with fits.open(path) as hdul:
        data = np.squeeze(hdul[0].data).astype(float)
        while data.ndim > 2:
            data = data[0]
        hdr = hdul[0].header
    if band == "B3":
        data = data * np.squeeze(fits.getdata(osm.B3_PB)).astype(float)
    beam = radio_beam.Beam.from_fits_header(hdr)
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    cx, cy = (float(t) for t in wcs.world_to_pixel(COORD))
    yy, xx = np.indices(data.shape)
    r = np.hypot(xx - cx, yy - cy) * pix
    sig = osm.robust_rms(data[(r > osm.R_IN) & (r < osm.R_OUT)])
    cut = Cutout2D(data, COORD, SIZE, wcs=wcs)
    ext = offset_extent(cut.data.shape, pix, centre=cut.input_position_cutout)
    return cut.data / sig, ext, sig, beam


def style_axes(ax):
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([0.5, 0.0, -0.5])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.tick_params(labelsize=lmf.FS_TICK, direction="in", color="k", length=3, top=True, right=True)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    ax.grid(False)


def continuum_panel(ax, label, band, scalebar=False):
    snr, ext, sig, beam = continuum_snr(band)
    # placeholder scale; publication_figure gives the row one HDR scale (hdr_colormap.apply)
    im = ax.imshow(snr, origin="lower", cmap="gray", extent=ext, interpolation="nearest")
    style_axes(ax)
    halo = [pe.withStroke(linewidth=1.5, foreground="k")]
    ax.text(0.04, 0.96, label, transform=ax.transAxes, ha="left", va="top", color="w", fontsize=lmf.FS_NAME,
            path_effects=halo, zorder=8)
    sig_uj = sig * 1e6
    ax.text(0.96, 0.04, "$\\sigma$ = %s $\\mu$Jy beam$^{-1}$" % (("%.1f" if sig_uj < 10 else "%.0f") % sig_uj),
            transform=ax.transAxes, ha="right", va="bottom", color="w", fontsize=lmf.FS_INFO, path_effects=halo,
            zorder=8)
    ax.add_patch(Ellipse((HALF - 0.2, -HALF + 0.2), beam.minor.to_value(u.arcsec), beam.major.to_value(u.arcsec),
                         angle=beam.pa.to_value(u.deg), fc="w", ec="k", lw=0.5, zorder=6))
    if scalebar:
        # top-right corner; RA offsets increase to the left
        x1, y = -HALF + 0.1, HALF - 0.3
        ax.plot([x1 + 0.5, x1], [y, y], color="w", lw=1.6, solid_capstyle="butt", zorder=7,
                path_effects=[pe.withStroke(linewidth=2.6, foreground="k")])
        ax.text(x1 + 0.25, y - 0.04, "%d au" % (0.5 * AU_PER_ARCSEC), ha="center", va="top", color="w",
                fontsize=lmf.FS_INFO, path_effects=halo, zorder=8)
    return im, sig, beam


def publication_figure():
    info = json.load(open(os.path.join(config.WORKROOT, "matched_filter_mom0", "mf_mom0.json")))
    left, right_pad, bottom, top_pad, cbw = 0.48, 0.72, 0.42, 0.06, 0.12      # inches
    ncol, nrow = 3, 2
    W = lmf.WIDTH_IN
    pw = (W - left - right_pad) / ncol
    height = bottom + nrow * pw + top_pad
    fig = plt.figure(figsize=(W, height))

    def axes(row, col):
        return fig.add_axes([(left + col * pw) / W, (bottom + (nrow - 1 - row) * pw) / height, pw / W, pw / height])

    summary = {}
    ims_c, ims_l = [], []
    for col, (label, band) in enumerate(PUB_CONT):
        ax = axes(0, col)
        im_c, sig, beam = continuum_panel(ax, label, band, scalebar=(col == 0))
        ims_c.append(im_c)
        ax.tick_params(labelleft=(col == 0), labelbottom=False)
        summary[band] = dict(sigma_uJy=sig * 1e6, beam=(beam.major.to_value(u.arcsec), beam.minor.to_value(u.arcsec)))
    for col, key in enumerate(PUB_LINES):
        ax = axes(1, col)
        ims_l.append(lmf.panel(ax, key, info))
        ax.tick_params(labelleft=(col == 0), labelbottom=True)

    fig.text((left + ncol * pw / 2) / W, 0.06 / height, "$\\Delta\\alpha$ (arcsec)", ha="center", va="bottom",
             fontsize=lmf.FS_AXIS)
    fig.text(0.04 / W, (bottom + nrow * pw / 2) / height, "$\\Delta\\delta$ (arcsec)", ha="left", va="center",
             rotation=90, fontsize=lmf.FS_AXIS)
    x0 = (left + ncol * pw + 0.07) / W
    for row, ims, lab in ((0, ims_c, "$I_\\nu / \\sigma$"), (1, ims_l, "$W / \\sigma$")):
        norm = hdr.apply(ims)
        summary["row%d_range" % row] = [norm.vmin, norm.vmax]
        y0 = bottom + (nrow - 1 - row) * pw
        cax = fig.add_axes([x0, (y0 + 0.06 * pw) / height, cbw / W, 0.88 * pw / height])
        cb = fig.colorbar(ims[-1], cax=cax)
        hdr.set_ticks(cb, norm, fontsize=lmf.FS_TICK)
        cb.set_label(lab, fontsize=lmf.FS_AXIS)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_morphology_mf.%s" % ext), dpi=300, bbox_inches=None)
    plt.close(fig)
    print("wrote %s/MUBLO_morphology_mf.{png,pdf}" % FIGDIR)
    print(json.dumps(summary, indent=1))


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    if "--matched-filter" in sys.argv[1:]:
        publication_figure()
        return
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 8.6))
    continuum_row(fig, axs[0])
    for col, (key, label) in enumerate(LINEPANELS):
        path = os.path.join(config.WORKROOT, "cs_analysis", "%s_W.fits" % key)
        if not os.path.exists(path):
            axs[1, col].set_visible(False)
            continue
        data = fits.getdata(path)
        hdr = fits.getheader(path)
        ax = axs[1, col]
        finite = np.isfinite(data)
        if finite.sum() == 0:
            ax.set_visible(False)
            continue
        lpix = abs(hdr["CDELT1"]) * 3600.0
        lwcs = WCS(hdr).celestial
        lcx, lcy = [float(t) for t in lwcs.world_to_pixel(COORD)]
        lext = offset_extent(data.shape, lpix, centre=(lcx, lcy))
        im = ax.imshow(data, origin="lower", cmap="viridis", extent=lext)
        ax.set_title("%s\n%d pixels above 5$\\sigma$" % (label, finite.sum()),
                     fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("K km s$^{-1}$", fontsize=8)
        ax.set_xlim(HALF, -HALF)
        ax.set_ylim(-HALF, HALF)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.grid(False)
        beam_patch(ax, mmc.TARGET_BEAM)
        ax.set_xlabel('$\\Delta\\alpha$ ["]')
        if col == 0:
            ax.set_ylabel('$\\Delta\\delta$ ["]')
        ax.tick_params(labelsize=8)

    fig.suptitle("MUBLO morphology: continuum at native joint resolution (top) "
                 "and lines at the common 0.25\" beam (bottom)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_morphology.%s" % ext))
    print("wrote %s/MUBLO_morphology.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    main()

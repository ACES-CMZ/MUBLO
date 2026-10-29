#!/usr/bin/env python3
"""
Morphology figure: the continuum at native joint resolution, and the lines.

The joint TM1+TM2 continuum images reach 0.072" (Band 7) and 0.087" (Band 9),
five to eight times finer than the Band 3 data that defined the source in
Ginsburg et al. (2024).  At that resolution the MUBLO is resolved, which is
what this figure is for.  The bottom row shows the line emission at the common
0.25" beam of the excitation analysis, for the lowest and highest upper-level
energy detected.
"""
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
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
FIGDIR = os.path.join(config.ROOT, "png_figures")
SIZE = 1.6 * u.arcsec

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


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 8.6))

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

        ax = axs[0, col]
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
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.grid(False)
        beam_patch(ax, beam)
        if col == 0:
            fs.scalebar(ax, 1.0, length_arcsec=0.5)
            ax.set_ylabel('$\\Delta\\delta$ ["]')
        ax.tick_params(labelsize=8)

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
        ax.set_xlim(lext[0], lext[1])
        ax.set_ylim(lext[2], lext[3])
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

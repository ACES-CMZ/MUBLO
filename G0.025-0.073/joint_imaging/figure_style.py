"""
Shared plotting style for the MUBLO figures.

Publication figures in this project were previously made with matplotlib
defaults, which produce heavy spines, small type and inconsistent colour use.
This module sets a consistent style and provides a few helpers so the figures
look like they belong to one paper.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy import units as u  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

# A consistent assignment of colour to chemistry, used across every figure:
# sulphur-bearing species are the MUBLO, nitrogen-bearing are the ambient cloud.
COLOR = {
    "S": "#1f6fb4",        # sulphur-bearing: blue
    "Si": "#c1440e",       # silicon: rust
    "H,N": "#b1663d",      # hydrogen + nitrogen: warm brown
    "H": "#7b5aa6",        # hydrogen, no nitrogen: purple
    "ion": "#6b6b6b",      # ionised gas
    "dust": "#333333",
}
CHEM_LABEL = {
    "S": "S-bearing", "Si": "Si-bearing", "H,N": "H+N-bearing",
    "H": "H-bearing (no N)", "ion": "ionised",
}


def apply_style():
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "axes.linewidth": 0.8,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def beam_marker(ax, bmaj_arcsec, bmin_arcsec, pa_deg, pixscale_arcsec,
                corner="lower left", color="w", edge="k"):
    """Draw a filled beam ellipse in a corner of an image axis."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    fx, fy = (0.13, 0.13) if "left" in corner else (0.87, 0.13)
    x = x0 + fx * (x1 - x0)
    y = y0 + fy * (y1 - y0)
    ax.add_patch(Ellipse((x, y), bmin_arcsec / pixscale_arcsec,
                         bmaj_arcsec / pixscale_arcsec, angle=pa_deg,
                         facecolor=color, edgecolor=edge, lw=0.7, zorder=6))


def scalebar(ax, pixscale_arcsec, length_arcsec=1.0, distance_kpc=8.2,
             color="w", label=None):
    """Angular scale bar with a physical size annotation."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    npix = length_arcsec / pixscale_arcsec
    x = x1 - 0.22 * (x1 - x0) - npix
    y = y0 + 0.10 * (y1 - y0)
    ax.plot([x, x + npix], [y, y], color=color, lw=2.2, solid_capstyle="butt",
            zorder=6)
    if label is None:
        au = length_arcsec * distance_kpc * 1000.0
        # au past ~10^4 runs to scientific notation and overflows the panel;
        # switch to pc, which is what anyone reads at those scales anyway
        label = ('%g"  =  %.0f au' % (length_arcsec, au) if au < 1e4
                 else '%g"  =  %.2g pc' % (length_arcsec, au / 206265.0))
    ax.text(x + npix / 2, y + 0.025 * (y1 - y0), label, color=color,
            ha="center", va="bottom", fontsize=8, zorder=6)


def label_panel(ax, text, loc="upper left", color="w", fontsize=9):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    fx = 0.04 if "left" in loc else 0.96
    fy = 0.96 if "upper" in loc else 0.06
    ax.text(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), text, color=color,
            ha="left" if "left" in loc else "right",
            va="top" if "upper" in loc else "bottom",
            fontsize=fontsize, zorder=6,
            bbox=dict(facecolor="k", alpha=0.35, edgecolor="none",
                      boxstyle="round,pad=0.25"))


def sqrt_norm(data, percent=99.5):
    from astropy.visualization import ImageNormalize, AsinhStretch, PercentileInterval
    return ImageNormalize(data, interval=PercentileInterval(percent),
                          stretch=AsinhStretch(0.1))

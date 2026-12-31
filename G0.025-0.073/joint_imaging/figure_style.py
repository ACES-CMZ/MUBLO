"""
Shared plotting style for the MUBLO figures.

Publication figures in this project were previously made with matplotlib
defaults, which produce heavy spines, small type and inconsistent colour use.
This module sets a consistent style and provides a few helpers so the figures
look like they belong to one paper.
"""
import re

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


def bold_math(text):
    """Make the $...$ parts of a label bold too (fontweight does not reach mathtext); Latin symbols stay italic."""
    return re.sub(r"\$([^$]+)\$", lambda m: "$\\%s{%s}$" % ("mathbfit" if m.group(1)[0].isalpha() else "mathbf", m.group(1)), text)


def panel_text(ax, x, y, text, size, **kw):
    """Text drawn on a grey-scale map: large, bold, one solid colour, no outline.

    Outlined (white with a black stroke) text at the size of the body text is hard to pick out against varying greys,
    so labels on maps are solid bold black.  Call finish_panel_text(fig) before saving: it shrinks labels wider than
    their panel and turns the few that lie on dark pixels white.  x, y are axes fractions unless transform is given."""
    kw.setdefault("transform", ax.transAxes)
    kw.setdefault("zorder", 8)
    kw.setdefault("linespacing", 1.1)
    t = ax.text(x, y, bold_math(text), color="k", fontsize=size, fontweight="bold", **kw)
    t.set_gid("panel_text")
    return t


def panel_scalebar(ax, x1, y, length, text, size, below=False, gap=0.05):
    """Solid scale bar from x1 to x1 + length (data units) with its label; the bar takes the colour of the label."""
    bar, = ax.plot([x1 + length, x1], [y, y], color="k", lw=2.5, solid_capstyle="butt", zorder=7)
    t = panel_text(ax, x1 + length / 2, y - gap if below else y + gap, text, size, ha="center", va="top" if below else "bottom",
                   transform=ax.transData)
    t.scalebar = bar


def finish_panel_text(fig, min_contrast=2.0, max_width=0.95):
    """Fit the panel_text labels to their panels and choose black or white from the pixels beneath each.

    Black is used unless the 15th percentile of its luminance contrast ratio over the label area is below min_contrast
    and white does better there (mid-grey, S/N = 0, gives 5 for black and 4 for white)."""
    texts = [t for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_text"]
    fig.canvas.draw()
    for t in texts:
        width = t.get_window_extent().width / t.axes.get_window_extent().width
        if width > max_width:
            t.set_fontsize(t.get_fontsize() * max_width / width)
    for t in texts:
        t.set_visible(False)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    for t in texts:
        t.set_visible(True)
        b = t.get_window_extent()
        under = lum[max(int(lum.shape[0] - b.y1), 0):int(lum.shape[0] - b.y0) + 1, max(int(b.x0), 0):int(b.x1) + 1]
        black, white = (np.percentile(c, 15) for c in ((under + 0.05) / 0.05, 1.05 / (under + 0.05)))
        t.set_color("w" if black < min_contrast and white > black else "k")
        if hasattr(t, "scalebar"):
            t.scalebar.set_color(t.get_color())

#!/usr/bin/env python3
"""
High-dynamic-range colour scale for signal-to-noise maps in the publication figures.

One continuous colour map in three parts, meeting without a jump:

    vmin .. -T   Blues, logarithmic in |S/N|: dark blue at vmin to near-white at -T
    -T .. +T     grey, linear: white at -T to black at +T
    +T .. vmax   matplotlib "hot", logarithmic: black at +T through red and yellow to white at vmax

T is the threshold (5 sigma by default).  The Blues end (#f7fbff) meets the white end of the grey, and the grey meets
"hot" at black, so +T is the darkest colour and outlines the significant emission, while strong negatives (for
example resolved-out ambient emission) keep their dynamic range in blue instead of saturating.  The length of each
part of the colour bar is proportional to its range: ln(|vmin|/T) and ln(vmax/T) for the two logarithmic parts, and
GREY_WEIGHT (in the same e-fold units) for the linear grey part.  A part whose range is empty (vmin >= -T or
vmax <= T) is left out.

Usage:
    import hdr_colormap as hdr
    im = ax.imshow(snr, ...)            # any cmap/norm
    ...                                 # set axis limits
    norm = hdr.apply([im, ...])         # range from the visible pixels of all images; sets cmap and norm
    cb = fig.colorbar(im, cax=cax); hdr.set_ticks(cb, norm)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, ListedColormap

THRESH = 5.0
GREY_WEIGHT = 1.85      # linear part of the colour bar, in e-folds of the log parts (1.85: about 40% for 5-65 sigma)
NCOLOURS = 1024


def fractions(vmin, vmax, thresh=THRESH, grey_weight=GREY_WEIGHT):
    """Colour-bar fractions of the blue, grey and heat parts."""
    wb = np.log(-vmin / thresh) if vmin < -thresh else 0.0
    wr = np.log(vmax / thresh) if vmax > thresh else 0.0
    tot = wb + grey_weight + wr
    return wb / tot, grey_weight / tot, wr / tot


def scale(vmin, vmax, thresh=THRESH):
    """(cmap, norm) for data between vmin and vmax; vmin is raised to at most -thresh and vmax to at least +thresh."""
    vmin, vmax = min(float(vmin), -thresh), max(float(vmax), thresh)
    fb, fg, fr = fractions(vmin, vmax, thresh)
    nb, ng = int(round(fb * NCOLOURS)), int(round(fg * NCOLOURS))
    nr = NCOLOURS - nb - ng
    parts = []
    if nb:
        parts.append(plt.get_cmap("Blues")(np.linspace(1.0, 0.0, nb))[:, :3])
    parts.append(np.repeat(np.linspace(1.0, 0.0, ng)[:, None], 3, axis=1))
    if nr:
        parts.append(plt.get_cmap("hot")(np.linspace(0.0, 1.0, nr))[:, :3])
    cmap = ListedColormap(np.vstack(parts), name="blues_greyr_hot")
    cmap.set_bad("0.5")
    lb = np.log(-vmin / thresh) if fb > 0 else 1.0
    lr = np.log(vmax / thresh) if fr > 0 else 1.0
    fbs, frs = max(fb, 1e-12), max(fr, 1e-12)

    def fwd(x):
        x = np.asarray(x, dtype=float)
        b = fb * (1.0 - np.log(np.clip(-x, thresh, -vmin) / thresh) / lb)
        g = fb + fg * (np.clip(x, -thresh, thresh) + thresh) / (2.0 * thresh)
        r = fb + fg + fr * np.log(np.clip(x, thresh, vmax) / thresh) / lr
        return np.where(x < -thresh, b, np.where(x <= thresh, g, r))

    def inv(y):
        y = np.asarray(y, dtype=float)
        b = -thresh * np.exp((1.0 - np.clip(y, 0.0, fbs) / fbs) * lb)
        g = (np.clip(y, fb, fb + fg) - fb) / fg * 2.0 * thresh - thresh
        r = thresh * np.exp((np.clip(y, fb + fg, 1.0) - fb - fg) / frs * lr)
        return np.where(y < fb, b, np.where(y <= fb + fg, g, r))

    norm = FuncNorm((fwd, inv), vmin=vmin, vmax=vmax, clip=True)
    norm.thresh = thresh
    return cmap, norm


def visible_values(im):
    """Finite pixel values of an AxesImage that fall inside its axes' current x and y limits."""
    a = np.ma.filled(np.ma.asarray(im.get_array()).astype(float), np.nan)
    x0, x1, y0, y1 = im.get_extent()
    ny, nx = a.shape
    x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    y = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    if im.origin == "upper":
        y = y[::-1]
    xl, yl = sorted(im.axes.get_xlim()), sorted(im.axes.get_ylim())
    sel = a[np.ix_((y >= yl[0]) & (y <= yl[1]), (x >= xl[0]) & (x <= xl[1]))]
    return sel[np.isfinite(sel)]


def apply(images, vmin=None, vmax=None, thresh=THRESH):
    """Give all images one HDR scale.  Missing limits come from the visible pixels of all the images."""
    if vmin is None or vmax is None:
        vals = np.concatenate([visible_values(im) for im in images])
        vmin = float(vals.min()) if vmin is None else vmin
        vmax = float(vals.max()) if vmax is None else vmax
    cmap, norm = scale(vmin, vmax, thresh)
    for im in images:
        im.set_cmap(cmap)
        im.set_norm(norm)
    return norm


def ticks(norm):
    """Colour-bar ticks: -T, 0, +T, powers-of-two multiples of 10 inside the range, and the extremes."""
    t, lo, hi = norm.thresh, norm.vmin, norm.vmax
    out = [-t, 0.0, t]
    out += [v for v in (10, 20, 40, 80, 160, 320) if v < 0.8 * hi]
    out += [-v for v in (10, 20, 40, 80, 160, 320) if v < 0.8 * -lo]
    if hi > 1.5 * t:
        out.append(float(int(hi)))
    if lo < -1.5 * t:
        out.append(float(-int(-lo)))
    return sorted(set(out))


def set_ticks(cb, norm, fontsize=None):
    tk = ticks(norm)
    cb.set_ticks(tk)
    cb.set_ticklabels([("%d" % v).replace("-", "−") for v in tk])
    cb.ax.minorticks_off()
    if fontsize is not None:
        cb.ax.tick_params(labelsize=fontsize)

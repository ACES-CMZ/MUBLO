#!/usr/bin/env python3
"""
12CO 3-2 at native resolution in the velocity ranges that have distinct morphologies, for print (AASTeX figure*,
7.1 in), on one high-dynamic-range colour scale.

Cube: the multiscale + broad-mask re-clean `_w12msbm` (10.16 km/s channels, beam 0.076" x 0.051"; job 52155988),
the plain image (CLEAN model restored with the CLEAN beam plus the residual, no JvM rescaling, no primary-beam
correction).  The plain image is used because the JvM rescaling multiplies the residual by epsilon = 0.44 but not the
restored model, which raises the contrast of masked islands (CO report section 12).  The continuum is the per-pixel
median of the line-free channels at v - VSYS = +220 to +700 km/s and is subtracted (co_emission_common.load).

Each panel is the mean over the channels whose centres lie inside the range, convolved to a circular SMOOTH = 0.12"
beam (about 1.9 times the native S/N for extended emission; --native keeps the native beam), in units of its own
noise.  The noise is measured, not propagated: the same channel mean and convolution applied to blocks of N adjacent
line-free channels, 1.4826 MAD over the field, median over blocks (the channel-to-channel correlation in the
line-free channels is rho = -0.001).  The ranges were chosen from the channel maps; the
channels at v - VSYS = -98 and -47 km/s, where the source is absent (V1 and V3 of the observational paper), are left
out.  The last panel is the 337 GHz continuum (image before the JvM correction, make_morphology_figure.continuum_snr)
on the same scale, convolved to the same beam, its noise from the 1.5-6" annulus (osm.robust_rms).

Colour scale: hdr_colormap.py, one continuous high-contrast map shared by all panels.  Blues (logarithmic) from the
most negative value in any panel (dark blue) to -5 sigma (near-white), grey from -5 sigma (white) to +5 sigma
(black), linear, then matplotlib "hot" (black, red, yellow, white), logarithmic from 5 sigma to the largest value
in any panel.  The parts meet without a jump; the 5 sigma level is the darkest colour and outlines the significant
emission, and the negative bowls (resolved-out ambient emission) keep their depth in blue.  Legend in the LaTeX caption: + = adopted compact source; filled ellipse = beam.

Output: png_figures/MUBLO_CO_velocity_ranges.{png,pdf} (MUBLO_CO_velocity_ranges_native.* with --native); numbers
for the caption go to stdout.

Usage:
    python make_co_velocity_figure.py [--native] [--dirty]

--dirty uses the original 1.69 km/s cube (plain image; 922 of 951 channels have no CLEAN component, so it is in effect
the dirty cube) binned over the same ranges, as a check that the morphology does not come from CLEAN.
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
import radio_beam  # noqa: E402
from astropy.convolution import convolve_fft  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.nddata import Cutout2D  # noqa: E402
from astropy.wcs import WCS  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adopted_centre as ac  # noqa: E402
import co_emission_common as cec  # noqa: E402
import config  # noqa: E402
import make_line_morphology_figure as lmf  # noqa: E402
import figure_style as fs  # noqa: E402
import make_morphology_figure as mmf  # noqa: E402
import obs_summary as osm  # noqa: E402
import hdr_colormap as hdr  # noqa: E402

CUBE = os.path.join(config.IMAGEDIR, "B7", "G0.025-0.073_B7_joint_spw31_w12msbm.image.fits")
HALF = 1.2                      # panel half width, arcsec
LOAD_HALF = 1.9                 # loaded field (wider than the panel, so the convolution has no edge inside it)
NATIVE = "--native" in sys.argv
DIRTY = "--dirty" in sys.argv   # comparison: the original 1.69 km/s cube, CLEANed in only 29 of 951 channels
if DIRTY:
    CUBE = os.path.join(config.IMAGEDIR, "B7", "G0.025-0.073_B7_joint_spw31.image.fits")
SMOOTH = None if NATIVE else 0.12   # arcsec, circular FWHM of the displayed beam
# channels whose centres lie inside (lo, hi), v - VSYS in km/s; the panels are labelled with the outer channel edges
RANGES = [(-150, -100), (-92, -52), (-42, -1), (-1, 50), (50, 100), (100, 161), (161, 212)]
FIGDIR = os.path.join(config.ROOT, "png_figures")

mmf.HALF = HALF
mmf.SIZE = (2 * HALF + 0.2) * u.arcsec


def adopted_offset():
    c, n0 = ac.CENTRE, mmf.COORD
    return ((c.ra.deg - n0.ra.deg) * np.cos(n0.dec.rad) * 3600.0, (c.dec.deg - n0.dec.deg) * 3600.0)


def mad_std(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def smoother(beam, pix):
    """Function convolving a map from `beam` to the circular SMOOTH beam (identity for --native), and that beam."""
    if SMOOTH is None:
        return (lambda a: a), beam
    target = radio_beam.Beam(SMOOTH * u.arcsec)
    kern = target.deconvolve(beam).as_kernel(pix * u.arcsec)
    return (lambda a: convolve_fft(a, kern, boundary="fill", fill_value=0.0, normalize_kernel=True,
                                   preserve_nan=True)), target


def range_maps():
    c = cec.load(CUBE, half=LOAD_HALF)
    native = radio_beam.Beam(major=c.beam[0] * u.arcsec, minor=c.beam[1] * u.arcsec, pa=c.beam[2] * u.deg)
    smooth, beam = smoother(native, c.pix)
    base = c.c[c.base_ch]
    nb = base.shape[0]
    pix = c.pix
    ext = [(c.x0 + 0.5) * pix, (c.x0 - c.c.shape[2] + 0.5) * pix, (-0.5 - c.y0) * pix,
           (c.c.shape[1] - 0.5 - c.y0) * pix]
    inner = (np.abs(c.E) < HALF + 0.05) & (np.abs(c.N) < HALF + 0.05)
    sig_cache = {}
    out = []
    for lo, hi in RANGES:
        ch = np.where((c.v > lo) & (c.v < hi))[0]
        k = len(ch)
        if k not in sig_cache:
            blocks = [smooth(np.nanmean(base[i:i + k], axis=0)) for i in range(0, nb - k + 1, k)]
            sig_cache[k] = float(np.median([mad_std(b[inner]) for b in blocks]))
        sig = sig_cache[k]
        m = smooth(np.nanmean(c.c[ch], axis=0))
        edges = [float(c.v[ch[0]] - c.dv / 2), float(c.v[ch[-1]] + c.dv / 2)]
        out.append(dict(lo=lo, hi=hi, snr=m / sig, sigma_K=sig, n=int(k), edges=edges,
                        v=[float(c.v[ch[0]]), float(c.v[ch[-1]])]))
    sig_chan = mad_std(base)
    return out, ext, c, beam, sig_chan


def continuum():
    """337 GHz continuum before the JvM correction, at the displayed beam, in units of its 1.5-6" scatter."""
    path = os.path.join(config.IMAGEDIR, "B7", "G0.025-0.073_B7_joint_cont.image.tt0.fits")
    with fits.open(path) as hdul:
        data = np.squeeze(hdul[0].data).astype(float)
        while data.ndim > 2:
            data = data[0]
        hdr = hdul[0].header
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    big = Cutout2D(data, mmf.COORD, 2 * (osm.R_OUT + 1.0) * u.arcsec, wcs=wcs)
    smooth, beam = smoother(radio_beam.Beam.from_fits_header(hdr), pix)
    d = smooth(big.data)
    cx, cy = big.input_position_cutout
    yy, xx = np.indices(d.shape)
    r = np.hypot(xx - cx, yy - cy) * pix
    sig = osm.robust_rms(d[(r > osm.R_IN) & (r < osm.R_OUT)])
    ny, nx = d.shape
    ext = [(cx + 0.5) * pix, (cx - nx + 0.5) * pix, (-0.5 - cy) * pix, (ny - 0.5 - cy) * pix]
    return d / sig, ext, float(sig), beam


def in_panel(a, e):
    ny, nx = a.shape
    x = e[0] + (np.arange(nx) + 0.5) * (e[1] - e[0]) / nx
    y = e[2] + (np.arange(ny) + 0.5) * (e[3] - e[2]) / ny
    return a[np.ix_(np.abs(y) < HALF, np.abs(x) < HALF)]


def style(ax, first_col, bottom_row):
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([1, 0.5, 0, -0.5, -1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["1", "", "0", "", "−1"])
    ax.set_yticklabels(["−1", "", "0", "", "1"])
    ax.tick_params(labelsize=lmf.FS_TICK, direction="in", color="k", length=3, top=True, right=True,
                   labelleft=first_col, labelbottom=bottom_row)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    ax.grid(False)
    ce, cn = adopted_offset()
    ax.plot(ce, cn, "+", color="c", ms=6, mew=0.9, zorder=9, path_effects=[pe.withStroke(linewidth=1.8, foreground="k")])


def in_corner(shape, e, w=0.25, h=0.25):
    """Pixels of the top-left (north-east) corner of a panel, w x h arcsec."""
    ny, nx = shape
    x = e[0] + (np.arange(nx) + 0.5) * (e[1] - e[0]) / nx
    y = e[2] + (np.arange(ny) + 0.5) * (e[3] - e[2]) / ny
    return np.ix_((y < HALF) & (y > HALF - h), (x < HALF) & (x > HALF - w))


def beam_patch(ax, bmaj, bmin, bpa):
    ax.add_patch(Ellipse((HALF - 0.15, -HALF + 0.15), bmin, bmaj, angle=bpa, fc="w", ec="k", lw=0.5, zorder=6))


def fmt_v(x):
    return ("%+d" % x).replace("-", "−")


def main():
    maps, ext, cube, beam, sig_chan = range_maps()
    csnr, cext, csig, cbeam = continuum()
    vmax = max(max(float(np.nanmax(in_panel(m["snr"], ext))) for m in maps), float(np.nanmax(in_panel(csnr, cext))))
    vmax = float(np.ceil(vmax / 5.0) * 5.0)
    vmin = min(min(float(np.nanmin(in_panel(m["snr"], ext))) for m in maps), float(np.nanmin(in_panel(csnr, cext))))
    vmin = float(np.floor(vmin / 5.0) * 5.0)
    cmap, norm = hdr.scale(vmin, vmax)

    ncol, nrow = 4, 2
    W = lmf.WIDTH_IN
    left, right_pad, bottom, top_pad, cbw = 0.42, 0.70, 0.40, 0.05, 0.11
    pw = (W - left - right_pad) / ncol
    height = bottom + nrow * pw + top_pad
    fig = plt.figure(figsize=(W, height))
    panels = [("map", m) for m in maps] + [("cont", None)]
    for k, (kind, m) in enumerate(panels):
        row, col = divmod(k, ncol)
        ax = fig.add_axes([(left + col * pw) / W, (bottom + (nrow - 1 - row) * pw) / height, pw / W, pw / height])
        if kind == "map":
            im = ax.imshow(m["snr"], origin="lower", cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
            lab = "%s to %s km s$^{-1}$" % tuple(fmt_v(int(round(e))) for e in m["edges"])
            beam_patch(ax, beam.major.to_value(u.arcsec), beam.minor.to_value(u.arcsec), beam.pa.to_value(u.deg))
        else:
            ax.imshow(csnr, origin="lower", cmap=cmap, norm=norm, extent=cext, interpolation="nearest")
            lab = "337 GHz continuum"
            beam_patch(ax, cbeam.major.to_value(u.arcsec), cbeam.minor.to_value(u.arcsec), cbeam.pa.to_value(u.deg))
        right = kind == "map" and m["snr"][in_corner(m["snr"].shape, ext)].max() > 5      # emission under the left corner
        fs.panel_text(ax, 0.97 if right else 0.04, 0.97, lab, lmf.FS_INFO, ha="right" if right else "left", va="top")
        if k == 0:
            x1, y = -HALF + 0.30, -HALF + 0.12
            fs.panel_scalebar(ax, x1, y, 0.5, "%d au" % (0.5 * mmf.AU_PER_ARCSEC), lmf.FS_INFO)
        style(ax, col == 0, row == nrow - 1)

    fig.text((left + ncol * pw / 2) / W, 0.05 / height, "$\\Delta\\alpha$ (arcsec)", ha="center", va="bottom",
             fontsize=lmf.FS_AXIS)
    fig.text(0.02 / W, (bottom + nrow * pw / 2) / height, "$\\Delta\\delta$ (arcsec)", ha="left", va="center",
             rotation=90, fontsize=lmf.FS_AXIS)
    cax = fig.add_axes([(left + ncol * pw + 0.07) / W, (bottom + 0.04 * pw) / height, cbw / W,
                        (nrow * pw - 0.08 * pw) / height])
    cb = fig.colorbar(im, cax=cax)
    hdr.set_ticks(cb, norm, fontsize=lmf.FS_TICK)
    cb.set_label("S/N", fontsize=lmf.FS_AXIS)
    os.makedirs(FIGDIR, exist_ok=True)
    stem = "MUBLO_CO_velocity_ranges" + ("_native" if NATIVE else "") + ("_dirty" if DIRTY else "")
    fs.finish_panel_text(fig)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "%s.%s" % (stem, e)), dpi=300)
    plt.close(fig)

    summary = dict(cube=os.path.basename(CUBE), sigma_chan_K=sig_chan, rho=cube.rho, native_beam=list(cube.beam),
                   beam=[beam.major.to_value(u.arcsec), beam.minor.to_value(u.arcsec)], vmin=vmin, vmax=vmax,
                   cont_sigma_uJy=float(csig * 1e6), cont_peak=float(np.nanmax(csnr)),
                   ranges=[{k: v for k, v in m.items() if k != "snr"} | dict(max=float(np.nanmax(in_panel(m["snr"], ext))),
                                                                           min=float(np.nanmin(in_panel(m["snr"], ext))))
                           for m in maps])
    print("wrote %s/%s.png, .pdf" % (FIGDIR, stem))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

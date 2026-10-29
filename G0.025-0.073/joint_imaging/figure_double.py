#!/usr/bin/env python3
"""
Figure: the two continuum maxima, and the cut that separates them.

Top row: the three continuum bands at native resolution, zoomed to the source,
with the two maxima marked and the cut between them drawn.  Bottom: the
brightness profile along that cut in each band, normalised to its own peak, so
that the minimum between the two components can be compared across bands that
differ by a factor of seven in frequency and by a factor of three in beam area.

The point of the figure is that the minimum appears in all three, at the same
separation and position angle, in data taken with different receivers and (for
Band 3) a different array configuration.
"""
import os
import sys

import numpy as np
from astropy import units as u
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import continuum_morphology as cmor  # noqa: E402
import figure_style as fs  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

FIGDIR = os.path.join(config.ROOT, "png_figures")
BANDS = ["B3", "B7", "B9"]
LABEL = {"B3": "Band 3, 92.7 GHz", "B7": "Band 7, 337 GHz",
         "B9": "Band 9, 641 GHz"}
HALF = 0.65      # arcsec half-width of the zoom


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    fig = plt.figure(figsize=(11.0, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.32,
                          wspace=0.22)
    axp = fig.add_subplot(gs[1, :])

    for col, band in enumerate(BANDS):
        d = cmor.load(band)
        res = cmor.two_component(band)
        if d is None or res is None:
            continue
        ny, nx = d["data"].shape
        yy, xx = np.mgrid[:ny, :nx]
        r0 = np.hypot(xx - d["cx"], yy - d["cy"]) * d["pix"]
        flat = np.where((r0 < 0.6) & np.isfinite(d["data"]), d["data"], -np.inf)
        py, px = np.unravel_index(np.argmax(flat), flat.shape)
        bkg = (r0 > 1.4) & np.isfinite(d["data"])
        rms = float(np.nanstd(d["data"][bkg]))
        base = float(np.nanmedian(d["data"][bkg]))
        img = (np.nan_to_num(d["data"]) - base) / rms

        # offsets in arcsec from the catalogue position, east to the left
        ext = ((0 - d["cx"] - 0.5) * -d["pix"], (nx - 1 - d["cx"] + 0.5) * -d["pix"],
               (0 - d["cy"] - 0.5) * d["pix"], (ny - 1 - d["cy"] + 0.5) * d["pix"])

        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, origin="lower", cmap="inferno", extent=ext,
                       vmin=0, vmax=np.nanpercentile(img[r0 < 0.6], 99.5))
        ax.set_xlim(HALF, -HALF)
        ax.set_ylim(-HALF, HALF)
        ax.grid(False)

        p_e = -(px - d["cx"]) * d["pix"]
        p_n = (py - d["cy"]) * d["pix"]
        th = np.radians(res["pa"])
        s_e = p_e + res["sep"] * np.sin(th)
        s_n = p_n + res["sep"] * np.cos(th)
        ax.plot([p_e, s_e], [p_n, s_n], "-", color="#39d0ff", lw=1.0, alpha=0.9)
        ax.plot(p_e, p_n, "+", color="#39d0ff", ms=10, mew=1.6)
        ax.plot(s_e, s_n, "x", color="#39d0ff", ms=8, mew=1.6)
        ax.plot(0, 0, marker=".", color="w", ms=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("image rms", fontsize=7.5)
        ax.set_title("%s\nbeam %.3f\\arcsec, separation %.3f\\arcsec, PA %.0f$^\\circ$"
                     .replace("\\arcsec", "″")
                     % (LABEL[band], res["beam"], res["sep"], res["pa"]),
                     fontsize=9)
        ax.set_xlabel('$\\Delta\\alpha$ ["]', fontsize=8.5)
        if col == 0:
            ax.set_ylabel('$\\Delta\\delta$ ["]', fontsize=8.5)

        # the profile along the cut, extended a little past both maxima
        steps = np.arange(-0.12, res["sep"] + 0.2, d["pix"] / 3.0)
        xs = px - steps * np.sin(th) / d["pix"]
        ys = py + steps * np.cos(th) / d["pix"]
        prof = map_coordinates(img, [ys, xs], order=1, mode="nearest")
        colr = {"B3": "#1f6fb4", "B7": "#c1440e", "B9": "#7b5aa6"}[band]
        axp.plot(steps, prof / prof.max(), "-", color=colr, lw=1.4,
                 label="%s  (min %.1f rms below the fainter peak)"
                       % (LABEL[band], res["dip"]))

    axp.axhline(0, color="k", lw=0.5, alpha=0.4)
    axp.axvline(0, color="0.5", lw=0.7, ls=":")
    axp.set_xlabel("offset along the cut from the brighter maximum [″]")
    axp.set_ylabel("brightness / peak")
    axp.legend(fontsize=8, loc="upper right")
    axp.set_title("Profile along the cut joining the two maxima, each band "
                  "normalized to its own peak", fontsize=9.5)

    fig.suptitle("The MUBLO continuum has two maxima, in three independent "
                 "datasets", fontsize=12, y=0.995)
    for ext_ in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_double.%s" % ext_))
    print("wrote %s/MUBLO_double.{png,pdf}" % FIGDIR)


if __name__ == "__main__":
    main()

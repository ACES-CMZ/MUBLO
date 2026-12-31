#!/usr/bin/env python3
"""
Matched-filter integrated-intensity maps of every line with a matched cube, detected or not, in units of each map's
noise.

    python matched_filter_mom0.py               # first: the W maps and their noise
    python make_line_morphology_figure.py

Writes
    png_figures/MUBLO_line_morphology_mf.{png,pdf}        the detected lines, then the undetected lines whose ratio to
                                                          CS has been measured in the ambient cloud (ambient_ratios.py)
    png_figures/MUBLO_line_morphology_mf_other.{png,pdf}  the other undetected lines
    work/matched_filter_mom0/expected_ambient.json        the ambient-ratio predictions quoted in the panels

Every panel shows W / sigma_off over +-1" on the high-dynamic-range scale of hdr_colormap.py (Blues below -5 sigma,
grey from -5 sigma, white, to +5 sigma, black, then "hot"), one scale for both figures spanning the extremes of all
their panels, with contours at +3 sigma (white, solid) and -3 sigma (black, dashed).  The figures are drawn at print size for an AASTeX figure* (7.1 in wide) on a gap-free
grid; each panel carries only the line, E_u and sigma (K km/s).  Everything else (contour levels, templates, the
r = 0.5" circle, the cyan prediction) is described in the caption, mublo_paper2/claude_figures.tex.  sigma_off is the scatter at r > 1.4", outside the panel (matched_filter_mom0.py).  The
"peak" quoted is the maximum within r < 0.5" of the catalogue position, so for an undetected line it is the largest
noise excursion there (about 2-3 sigma is typical for the 300-odd correlated pixels in that circle).

What an undetected line would look like with the ambient abundance.  For a line X with a measured ambient ratio
R = N(X)/N(CS) (ACES annulus 10-50", thin LTE at 11.6 K), the prediction is

    W_X,exp = R W_CS21 [(N/W)_CS21 / (N/W)_X] f(tau_X) / f(tau_CS),   f(tau) = (1 - e^-tau) / tau,

where W_CS21 is the CS 2-1 matched-filter map (same template as X), N/W is the thin-LTE column per unit integrated
intensity (molecules.column_from_w_thin), and the optical depths are the LTE line-centre values at the
rotation-diagram solution (work/cs_analysis/results.json: N(CS), T_ex, sigma_v), tau_X for a column R N(CS).  f(tau_CS)
undoes the CS 2-1 saturation, f(tau_X) applies that of X.  That integrated solution gives tau(CS 2-1) = 0.88, above
the per-pixel median of 0.66 quoted in the paper; with 0.66 (and tau_X scaled to match) the HCN prediction rises from
22 to about 26 sigma, so the value used is the lower one.  The dotted cyan contour marks W_X,exp = 3 sigma_X.
"""
import json
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import hdr_colormap as hdr  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import molecules as mol  # noqa: E402

MFDIR = os.path.join(config.WORKROOT, "matched_filter_mom0")
FIGDIR = os.path.join(config.ROOT, "png_figures")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg, frame="icrs")
HALF = 1.0
R_PEAK = 0.5
CS_RESULTS = os.path.join(config.WORKROOT, "cs_analysis", "results.json")
AMBIENT = os.path.join(config.WORKROOT, "aces", "ambient_ratios.json")
CYAN = "#00e5ff"
WIDTH_IN = 7.1                  # AASTeX two-column text width
FS_NAME, FS_INFO, FS_TICK, FS_AXIS = 9.5, 9.0, 7.5, 9.0       # name and info: bold labels on the maps

LABEL = {
    "SO2211": "SO 2$_2$–1$_1$",
    "SO32": "SO 2$_3$–1$_2$",
    "S34O32": "$^{34}$SO 2$_3$–1$_2$",
    "SO8877": "SO 8$_8$–7$_7$",
    "SO2_431": "SO$_2$ 4(3,1)–3(2,2)",
    "SO2_13212": "SO$_2$ 13(2,12)–12(1,11)",
    "CS21": "CS 2–1",
    "CS76": "CS 7–6",
    "CO32_w10": "$^{12}$CO 3–2 red wing",
    "13CO32": "$^{13}$CO 3–2",
    "HCN10": "HCN 1–0",
    "H13COp10": "H$^{13}$CO$^+$ 1–0",
    "HN13C10": "HN$^{13}$C 1–0",
    "SiO21": "SiO 2–1",
    "HNCO404": "HNCO 4(0,4)–3(0,3)",
    "HC3N1110": "HC$_3$N 11–10",
    "CCH10": "CCH 1–0 (3/2–1/2)",
    "HCSp21": "HCS$^+$ 2–1",
    "HOCOp404": "HOCO$^+$ 4(0,4)–3(0,3)",
    "CH3OH211": "CH$_3$OH 2(1,1)–1(1,0) A",
    "OCS87": "OCS 8–7",
    "H2CS10010": "H$_2$CS 10(0,10)–9(0,9)",
    "H2CO919": "H$_2$CO 9(1,9)–8(1,8)",
    "CS1312": "CS 13–12",
}
EU_EXTRA = {"CO32_w10": 33.2, "13CO32": 31.7}           # K; the CO lines are not in molecules.LINES
TEMPLATE_NAME = {"CS21": "CS 2-1", "CS76": "CS 7-6", "SO2_431": "SO$_2$ 4-3"}

DETECTED = ["SO2211", "SO32", "S34O32", "SO8877", "SO2_431", "SO2_13212", "CS21", "CS76", "CO32_w10", "13CO32"]
# undetected, with an ambient ratio: the key in ambient_ratios.json for each
EXPECTED = {"HCN10": "HCN", "H13COp10": "H13CO+", "HN13C10": "HN13C", "SiO21": "SiO", "HNCO404": "HNCO",
            "HC3N1110": "HC3N"}
OTHER = ["CCH10", "HCSp21", "HOCOp404", "CH3OH211", "OCS87", "H2CS10010", "H2CO919", "CS1312"]


def load(key):
    path = os.path.join(MFDIR, "%s_mfW.fits" % key)
    data = fits.getdata(path).astype(float)
    hdr = fits.getheader(path)
    pix = abs(hdr["CDELT1"]) * 3600.0
    cx, cy = (float(t) for t in WCS(hdr).celestial.world_to_pixel(COORD))
    ny, nx = data.shape
    ext = [(cx + 0.5) * pix, (cx - nx + 0.5) * pix, (-0.5 - cy) * pix, (ny - 0.5 - cy) * pix]
    yy, xx = np.indices(data.shape)
    r = np.hypot(xx - cx, yy - cy) * pix
    return data, ext, r


def eu_of(key):
    return EU_EXTRA[key] if key in EU_EXTRA else mmc.LINES[key]["eupper"]


def expected_maps(info):
    """W_X,exp for every line in EXPECTED (see the module docstring)."""
    cs = json.load(open(CS_RESULTS))
    amb = json.load(open(AMBIENT))["ratio_CS"]
    tex, sv, ncs = cs["tex"], cs["sigma_v"], cs["N_CS"]
    wcs21, _, _ = load("CS21")

    def f(t):
        return -np.expm1(-t) / t

    lcs = mmc.LINES["CS21"]
    tau_cs = float(mol.peak_tau(lcs, ncs, tex, sv))
    out = {}
    for key, sp in EXPECTED.items():
        lx = mmc.LINES[key]
        R = amb[sp]
        conv = mol.column_from_w_thin(lcs, 1.0, tex) / mol.column_from_w_thin(lx, 1.0, tex)
        tau_x = float(mol.peak_tau(lx, R * ncs, tex, sv))
        thin = R * wcs21 * conv / f(tau_cs)
        wexp = thin * f(tau_x)
        sig = info[key]["sigma_off"]
        out[key] = dict(map=wexp, ratio=R, tau_x=tau_x, tau_cs=tau_cs,
                        peak_thin_snr=float(np.nanmax(thin) / sig), peak_snr=float(np.nanmax(wexp) / sig))
    return out


def panel(ax, key, info, expected=None):
    data, ext, r = load(key)
    d = info[key]
    sig = d["sigma_off"]
    snr = data / sig
    # placeholder scale; the caller gives all panels one HDR scale (hdr_colormap.apply)
    im = ax.imshow(snr, origin="lower", cmap="gray", extent=ext, interpolation="nearest")
    ax.contour(snr, levels=[-3], colors="k", linewidths=0.6, linestyles="--", origin="lower", extent=ext)
    if np.nanmax(snr) > 3:
        ax.contour(snr, levels=[3], colors="w", linewidths=0.6, origin="lower", extent=ext)
    if expected is not None:
        ax.contour(expected[key]["map"] / sig, levels=[3], colors=CYAN, linewidths=1.2, linestyles=":",
                   origin="lower", extent=ext)
    ax.add_patch(Circle((0, 0), R_PEAK, fill=False, ec="k", lw=0.5, ls=(0, (1, 2))))
    fs.panel_text(ax, 0.04, 0.97, LABEL[key], FS_NAME, ha="left", va="top")
    fs.panel_text(ax, 0.97, 0.03, "$\\sigma$ = %s K km s$^{-1}$" % (("%.1f" if sig < 10 else "%.0f") % sig), FS_INFO, ha="right", va="bottom")
    # one line above, whatever the panel size
    fs.panel_text(ax, 0.97, 0.03, "$E_u$ = %.0f K" % eu_of(key), FS_INFO, ha="right", va="bottom",
                  transform=ax.transAxes + ScaledTranslation(0, 1.12 * FS_INFO / 72, ax.figure.dpi_scale_trans))
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([0.5, 0.0, -0.5])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.tick_params(labelsize=FS_TICK, direction="in", color="k", length=3, top=True, right=True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.grid(False)
    beam = mmc.TARGET_BEAM.major.to_value(u.arcsec)
    ax.add_patch(Circle((HALF - 0.2, -HALF + 0.2), beam / 2, fc="w", ec="k", lw=0.5, zorder=6))
    return im


def snr_range(keys, info):
    """Smallest and largest W / sigma_off inside the +-HALF panels of the given lines."""
    lo, hi = np.inf, -np.inf
    for key in keys:
        data, ext, _ = load(key)
        ny, nx = data.shape
        x = ext[0] + (np.arange(nx) + 0.5) * (ext[1] - ext[0]) / nx
        y = ext[2] + (np.arange(ny) + 0.5) * (ext[3] - ext[2]) / ny
        snr = data[np.ix_(np.abs(y) < HALF, np.abs(x) < HALF)] / info[key]["sigma_off"]
        lo, hi = min(lo, float(np.nanmin(snr))), max(hi, float(np.nanmax(snr)))
    return lo, hi


def grid_figure(keys, stem, info, expected, vrange, ncol=4):
    """Panels at print size (AASTeX figure*, 7.1 in wide) on a gap-free grid sharing both axes."""
    nrow = int(np.ceil(len(keys) / ncol))
    left, right_pad, bottom, top_pad, cbw = 0.48, 0.62, 0.42, 0.06, 0.12      # inches
    pw = (WIDTH_IN - left - right_pad) / ncol
    height = bottom + nrow * pw + top_pad
    fig = plt.figure(figsize=(WIDTH_IN, height))
    ims = []
    for i, key in enumerate(keys):
        row, col = divmod(i, ncol)
        ax = fig.add_axes([(left + col * pw) / WIDTH_IN, (bottom + (nrow - 1 - row) * pw) / height,
                           pw / WIDTH_IN, pw / height])
        ims.append(panel(ax, key, info, expected if key in expected else None))
        last_in_col = i + ncol >= len(keys)
        ax.tick_params(labelleft=(col == 0), labelbottom=last_in_col)
    fig.text((left + ncol * pw / 2) / WIDTH_IN, 0.06 / height, '$\\Delta\\alpha$ (arcsec)', ha="center",
             va="bottom", fontsize=FS_AXIS)
    fig.text(0.04 / WIDTH_IN, (bottom + nrow * pw / 2) / height, '$\\Delta\\delta$ (arcsec)', ha="left",
             va="center", rotation=90, fontsize=FS_AXIS)
    x0 = (left + ncol * pw + 0.07) / WIDTH_IN
    cax = fig.add_axes([x0, (bottom + 0.1 * nrow * pw) / height, cbw / WIDTH_IN, 0.8 * nrow * pw / height])
    norm = hdr.apply(ims, *vrange)
    cb = fig.colorbar(ims[-1], cax=cax)
    hdr.set_ticks(cb, norm, fontsize=FS_TICK)
    cb.set_label("$W / \\sigma$", fontsize=FS_AXIS)
    fs.finish_panel_text(fig)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "%s.%s" % (stem, ext)), dpi=300, bbox_inches=None)
    plt.close(fig)
    print("wrote %s.{png,pdf}" % os.path.join(FIGDIR, stem))


def main():
    fs.apply_style()
    info = json.load(open(os.path.join(MFDIR, "mf_mom0.json")))
    expected = expected_maps(info)
    with open(os.path.join(MFDIR, "expected_ambient.json"), "w") as fh:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "map"} for k, v in expected.items()}, fh, indent=1)
    for k, e in expected.items():
        print("%-9s ambient X/CS %.3g  tau_X %.2f (tau_CS %.2f)  expected peak %.1f sigma (thin %.1f); observed r<%.1f\" "
              "peak %.1f sigma" % (k, e["ratio"], e["tau_x"], e["tau_cs"], e["peak_snr"], e["peak_thin_snr"], R_PEAK,
                                   info[k]["peak_centre_snr"]))
    for k in DETECTED + list(EXPECTED) + OTHER:
        print("%-9s sigma %6.3g K km/s  peak r<%.1f\" %5.1f sigma  template %s" % (
            k, info[k]["sigma_off"], R_PEAK, info[k]["peak_centre_snr"], info[k].get("template")))
    vrange = snr_range(DETECTED + list(EXPECTED) + OTHER, info)
    vrange = (float(np.floor(vrange[0] / 5.0) * 5.0), float(np.ceil(vrange[1] / 5.0) * 5.0))
    print("HDR scale %.0f to %.0f sigma (both figures)" % vrange)
    grid_figure(DETECTED + list(EXPECTED), "MUBLO_line_morphology_mf", info, expected, vrange)
    grid_figure(OTHER, "MUBLO_line_morphology_mf_other", info, expected, vrange)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Figures and table for the density-structure model grid (run_density_models.py).

    python plot_density_models.py [--tag T30]

Writes png_figures/density_models_<tag>_{dust,lines,spectra}.{png,pdf} and
work/density_models/summary_<tag>.txt.
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import run_density_models as rdm  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

FIGDIR = rdm.FIGDIR
COL = {"uniform": "#7f7f7f", "shell2000": "#d62728", "shell2500": "#ff7f0e", "p1": "#1f77b4",
       "p1.5": "#17becf", "p2": "#2ca02c", "p3": "#9467bd"}
LS = {"const": "-", "wind0.5": "--", "wind1": ":"}
NAMES = {"uniform": "uniform sphere", "shell2000": "shell 2000-3000 au", "shell2500": "shell 2500-3000 au",
         "p1": r"$n\propto r^{-1}$", "p1.5": r"$n\propto r^{-1.5}$", "p2": r"$n\propto r^{-2}$",
         "p3": r"$n\propto r^{-3}$"}


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, stem + "." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="T30")
    a = ap.parse_args()
    d = pickle.load(open(os.path.join(rdm.OUTDIR, "grid_%s.pkl" % a.tag), "rb"))
    runs, obs = d["runs"], d["obs"]
    rc = rdm.RC
    # ---- dust profiles (velocity-independent: use the const runs)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    for ax, b in zip(axs, rdm.BANDS):
        o = obs["cont_" + b]
        ax.plot(rc, o / o[0], "ko", label="observed")
        for r in runs:
            if r["vel"] != "const":
                continue
            ax.plot(rc, r["cont_" + b] / r["cont_" + b][0], color=COL[r["dens"]], label=NAMES[r["dens"]])
        ax.set_yscale("log")
        ax.set_ylim(0.01, 1.5)
        ax.set_xlabel("radius (arcsec)")
        ax.set_title(b)
    axs[0].set_ylabel("flux / central flux")
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    save(fig, "density_models_%s_dust" % a.tag)
    # ---- line moment-0 profiles
    keys = [("SO32", "SO 3(2)-2(1)"), ("SO8877", "SO 8(8)-7(7)"), ("CO32", "12CO 3-2"), ("13CO32", "13CO 3-2")]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (k, t) in zip(axs.ravel(), keys):
        if "mom0_" + k in obs:
            ax.plot(rc, obs["mom0_" + k], "ko", label="observed (|v-45|<220)")
        for r in runs:
            ax.plot(rc, r["mom0_" + k], color=COL[r["dens"]], ls=LS[r["vel"]], lw=1.0)
        ax.set_yscale("log")
        ax.set_title(t)
        ax.set_ylabel("moment 0 (K km/s)")
    for ax in axs[1]:
        ax.set_xlabel("radius (arcsec)")
    h1 = [plt.Line2D([], [], color=COL[k], label=NAMES[k]) for k in COL]
    h2 = [plt.Line2D([], [], color="k", ls=LS[k], label=k) for k in LS]
    axs[0, 0].legend(handles=h1 + h2, fontsize=6)
    fig.tight_layout()
    save(fig, "density_models_%s_lines" % a.tag)
    # ---- central spectra
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, dn in zip(axs.ravel(), ["uniform", "shell2000", "p1", "p2", "p3", "shell2500"]):
        o = obs["spec_SO8877"]
        ax.plot(o[0], o[1], color="0.5", lw=0.8, label="obs SO 8-7")
        for r in runs:
            if r["dens"] != dn:
                continue
            v, s = r["spec_SO8877"]
            ax.plot(v, s, ls=LS[r["vel"]], color="C0", label=r["vel"])
        ax.set_title(NAMES[dn])
        ax.set_xlim(-250, 250)
    axs[0, 0].legend(fontsize=6)
    for ax in axs[1]:
        ax.set_xlabel("v - 45 (km/s)")
    fig.tight_layout()
    save(fig, "density_models_%s_spectra" % a.tag)
    # ---- table
    lines = ["T0 = %g K, q = %g" % (d["t0"], d["tq"]),
             "%-22s %7s %6s %6s %6s %6s %7s %7s | mom0(centre, K km/s) SO32 SO8877 CO32 13CO32" %
             ("model", "M_gas", "f<1000", "f<2000", "f<2500", "npk", "B3/obs", "B9/obs")]
    for r in runs:
        line = "%-22s %7.2f %6.3f %6.3f %6.3f %6.1e %7.2f %7.2f |" % (
            r["name"], r["mass"], r["frac_inside"][1000], r["frac_inside"][2000], r["frac_inside"][2500],
            r["n_peak"], r["cont_B3"][0] / obs["cont_B3"][0], r["cont_B9"][0] / obs["cont_B9"][0])
        line += " " + " ".join("%8.1f" % r["mom0_" + k][0] for k, _ in keys)
        lines.append(line)
    lines.append("observed centre: " + " ".join("%s %.1f" % (k, obs["mom0_" + k][0]) for k in ("SO32", "SO8877")))
    open(os.path.join(rdm.OUTDIR, "summary_%s.txt" % a.tag), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

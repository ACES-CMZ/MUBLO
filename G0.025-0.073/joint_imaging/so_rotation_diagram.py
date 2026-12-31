#!/usr/bin/env python3
"""
SO rotation diagram of the MUBLO from 2025.1.00021.S.

The counterpart of the SO rotation diagram of Ginsburg et al. (2024), which
combined SO 2(3)-1(2) and 2(2)-1(1) from ACES with 7(8)-6(7) from the SMA,
found T_rot = 31 +- 3 K, and carried 4(5)-4(4) as an upper limit.  Here every
point comes from one 0.5" radius aperture on the MUBLO, measured exactly as in
stacked_spectra.py: mean brightness temperature, baselined, binned to 10 km/s,
and matched-filtered with the MUBLO profile (v = 45, sigma = 67 km/s).  The
filter amplitude A becomes W = A sigma sqrt(2 pi).  Errors and 3 sigma limits
use the scatter of the same filter at off-source apertures, which for the
detected lines also absorbs real extended SO emission in the rings and is
therefore conservative.  Flux-scale uncertainties (5, 10 and 20% in Bands 3, 7
and 9) are added in quadrature for the fits.

Transitions.  Every SO v=0 transition in CDMS that falls in a spectral window
at the MUBLO velocity:
  detected   2(3)-1(2)  9.2 K, 2(2)-1(1) 19.3 K (Band 3); 8(8)-7(7) 87.5 K (B7)
  limits     4(5)-4(4) 38.6 K (B3, 140 km/s from HC3N 11-10, itself
             undetected); 11(11)-11(10) 149.4 K (B9, covered above -156 km/s)
  not used   17(18)-17(17), 630.71 GHz, E_u = 359 K: at the spw57 edge, where
             the off-source scatter is 20 times the channel noise
             2(3)-2(1), 345.70 GHz: 80 km/s from CO 3-2
             13(14)-14(13), 636.81 GHz: log A = -6.8
The strong high-J pair 15(15)-14(14) and 16(15)-15(14) (645.25 and 645.88
GHz) falls just below spw47 and is not covered.

34SO 2(3)-1(2) gives an opacity check that is independent of the excitation
model: it is the same transition as SO 2(3)-1(2), so scaling its N_u by
32S/34S estimates the SO 2(3)-1(2) N_u without saturation.  The scaled point
uses the Galactic Centre range 32S/34S = 17-24 adopted in the paper.  34SO
7(8)-6(7), 14(15)-13(14) and 15(15)-14(14) are also covered; the script lists
them, and scaled by 32S/34S their limits lie more than a dex above the SO
ladder, so they are not plotted.

Two fits to the three SO detections:
1.  Optically thin: log10(N_u/g_u) = log10(N/Q(T)) - E_u / (T ln 10), by
    weighted least squares.
2.  LTE with optical depth and continuum: N(SO) and T_ex fitted to the three
    integrated intensities.  Each model spectrum is
        T(v) = [J(T_ex) - J(T_bg) - T_c] (1 - exp(-tau(v)))
    with a Gaussian tau(v) of sigma = 67 km/s and unit filling of the
    aperture, and passes through the same matched filter as the data.  T_c is
    the continuum brightness averaged over the aperture, from the matched
    continuum maps of make_matched_cubes.py, interpolated in log(nu).
    The filled points are the open points times the ratio of the model N_u to
    the thin N_u of the model W, i.e. the correction this model implies.

Usage:
    python so_rotation_diagram.py
"""
import json
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import cs_rotation_diagram as crd  # noqa: E402
import line_inventory as inv  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import molecules as mol  # noqa: E402
import stacked_spectra as ss  # noqa: E402

FIGDIR = os.path.join(config.ROOT, "png_figures")
OUTJSON = os.path.join(config.WORKROOT, "cs_analysis", "so_rotation.json")
TBG = 2.7255
FLUXCAL = {"B3": 0.05, "B7": 0.10, "B9": 0.20}
S32_S34 = (17.0, 24.0)       # Galactic Centre range adopted in the paper
SO_COLOR = "#c1440e"         # species colours of the population diagram
S34_COLOR = "#7b5aa6"
VGRID = np.arange(-400.0, 500.0, ss.BIN_KMS)


def line(key, species, freq, eupper, loga, gu, transition):
    return dict(key=key, species=species, freq=freq, eupper=eupper, loga=loga,
                gu=gu, transition=transition)


# (stacked_spectra key, role, line, plot label).  The detected lines take their
# constants from molecules.py; the rest are CDMS values through Splatalogue.
LINES = [
    ("SO32", "fit", mol.LINE_BY_KEY["SO32"], "$2_3$-$1_2$"),
    ("SO2211", "fit", mol.LINE_BY_KEY["SO2211"], "$2_2$-$1_1$"),
    ("SO8877", "fit", mol.LINE_BY_KEY["SO8877"], "$8_8$-$7_7$"),
    ("SO4544", "limit",
     line("SO4544", "SO", 100.029640, 38.58, -5.966, 9, "5(4)-4(4)"),
     "$5_4$-$4_4$"),
    ("SO1111", "limit",
     line("SO1111", "SO", 651.493460, 149.44, -4.676, 23, "11(11)-10(11)"),
     "$11_{11}$-$10_{11}$"),
    ("34SO32", "isotope", mol.LINE_BY_KEY["S34O32"], "$^{34}$SO $2_3$-$1_2$"),
    ("34SO7867", "context",
     line("34SO7867", "34SO", 333.902130, 79.86, -3.329, 15, "8(7)-7(6)"),
     "$^{34}$SO $8_7$-$7_6$"),
    ("34SO1415", "context",
     line("34SO1415", "34SO", 631.742131, 249.36, -2.478, 29, "15(14)-14(13)"),
     "$^{34}$SO $15_{14}$-$14_{13}$"),
    ("34SO1515", "context",
     line("34SO1515", "34SO", 632.647840, 256.13, -2.476, 31, "15(15)-14(14)"),
     "$^{34}$SO $15_{15}$-$14_{14}$"),
]


def aperture_continuum():
    """Continuum T_B averaged over the aperture, per band frequency (GHz)."""
    out = {}
    for band in ("B3", "B7", "B9"):
        path = os.path.join(mmc.OUTDIR, "cont_%s_matched.fits" % band)
        if not os.path.exists(path):
            continue
        hdr = fits.getheader(path)
        freq = hdr["RESTFRQ"] / 1e9
        tb = crd.continuum_tb_maps()[freq]
        x, y = WCS(hdr).celestial.world_to_pixel(inv.COORD)
        yy, xx = np.indices(tb.shape)
        pix = abs(hdr["CDELT1"]) * 3600.0
        out[freq] = float(np.nanmean(tb[np.hypot(xx - x, yy - y) * pix
                                        < ss.RADIUS]))
    return out


def continuum_at(cont, freq_ghz):
    freqs = np.array(sorted(cont))
    vals = np.array([cont[f] for f in freqs])
    return float(np.interp(np.log(freq_ghz), np.log(freqs), vals))


def measure():
    """W, its field-scaled error and 3 sigma limit for every line, K km/s."""
    norm = inv.SIGMA * np.sqrt(2 * np.pi)
    rows = []
    for key, role, meta, label in LINES:
        s = ss.spectrum(key, meta["species"] + " " + meta["transition"],
                        meta["freq"])
        if s is None:
            print("%-9s not covered" % key)
            continue
        band = s["cube"].split()[0]
        w = s["amp"] * norm
        ew = s["eamp"] * s["scale"] * norm
        nu = mol.nupper_from_w_thin(meta, w) / meta["gu"]
        nlim = mol.nupper_from_w_thin(meta, s["lim3"] * norm) / meta["gu"]
        rows.append(dict(key=key, role=role, meta=meta, label=label,
                         band=band, cube=s["cube"], W=w, eW=ew,
                         eWtot=np.hypot(ew, FLUXCAL[band] * max(w, 0.0)),
                         Wlim=s["lim3"] * norm, snr=s["snr_field"],
                         scale=s["scale"], nu=nu, nlim=nlim,
                         vcover=s["vcover"]))
    return rows


def fit_thin(rows):
    """Weighted least squares on log10(N_u/g_u) against E_u."""
    x = np.array([r["meta"]["eupper"] for r in rows])
    y = np.log10([r["nu"] for r in rows])
    ey = np.array([r["eWtot"] / r["W"] for r in rows]) / np.log(10)
    a = np.vstack([np.ones_like(x), -x / np.log(10)]).T
    wts = 1.0 / ey ** 2
    cov = np.linalg.inv(a.T @ (a * wts[:, None]))
    p = cov @ a.T @ (wts * y)
    tex = 1.0 / p[1]
    etex = np.sqrt(cov[1, 1]) / p[1] ** 2
    chi2 = float(np.sum(wts * (y - a @ p) ** 2))
    logq = np.log10(mol.partition_function("SO", tex))
    dlogq = (np.log10(mol.partition_function("SO", tex * 1.01)) - logq) \
        / (0.01 * tex)
    # d log10 N = d(intercept) + dlogQ/dT dT, with dT = -dslope / slope^2
    jac = np.array([1.0, -dlogq / p[1] ** 2])
    elogn = float(np.sqrt(jac @ cov @ jac))
    return dict(tex=tex, etex=etex, logn=p[0] + logq, elogn=elogn,
                intercept=p[0], chi2=chi2, dof=len(x) - 2)


def model_w(meta, logn, tex, tcont, sigma=inv.SIGMA):
    """W through the matched filter, and peak tau, for an LTE slab."""
    freq = meta["freq"] * 1e9
    tau0 = mol.peak_tau(meta, 10.0 ** logn, tex, sigma)
    contrast = (mol.rayleigh_jeans(tex, freq) - mol.rayleigh_jeans(TBG, freq)
                - tcont)
    prof = np.exp(-0.5 * ((VGRID - inv.VSYS) / sigma) ** 2)
    tb = contrast * (1.0 - np.exp(-tau0 * prof))
    amp = np.sum(prof * tb) / np.sum(prof ** 2)
    return float(amp * sigma * np.sqrt(2 * np.pi)), float(tau0)


def nupper_model(meta, logn, tex):
    q = mol.partition_function(meta["species"], tex)
    return 10.0 ** logn / q * np.exp(-meta["eupper"] / tex)


def correction(meta, logn, tex, tcont):
    """True N_u/g_u over the thin N_u/g_u of the model W."""
    w, _ = model_w(meta, logn, tex, tcont)
    thin = mol.nupper_from_w_thin(meta, w) / meta["gu"]
    return nupper_model(meta, logn, tex) / thin


def fit_lte(rows, tcont, start):
    def resid(p):
        return [(model_w(r["meta"], p[0], p[1], tcont[r["key"]])[0] - r["W"])
                / r["eWtot"] for r in rows]

    sol = least_squares(resid, start, bounds=([12.0, 3.0], [20.0, 300.0]),
                        x_scale=[1.0, 5.0])
    jac = sol.jac
    cov = np.linalg.inv(jac.T @ jac)
    chi2 = float(np.sum(sol.fun ** 2))
    taus = {r["key"]: model_w(r["meta"], sol.x[0], sol.x[1],
                              tcont[r["key"]])[1] for r in rows}
    return dict(logn=float(sol.x[0]), elogn=float(np.sqrt(cov[0, 0])),
                tex=float(sol.x[1]), etex=float(np.sqrt(cov[1, 1])),
                chi2=chi2, dof=len(rows) - 2, tau=taus)


def report(rows, tcont, thin, lte):
    print("0.5\" aperture; W from the matched filter (sigma = %g km/s); "
          "errors and 3 sigma limits scaled to the off-source scatter"
          % inv.SIGMA)
    print("%-9s %-24s %-9s %6s %5s %8s %7s %7s %5s %7s %8s %8s"
          % ("key", "line", "cube", "E_u", "S/N_f", "W", "eW", "3sig", "T_c",
             "logNu/g", "lim", "LTE"))
    for r in rows:
        m = r["meta"]
        pred = ""
        if m["species"] == "SO":
            wp, tau = model_w(m, lte["logn"], lte["tex"], tcont[r["key"]])
            pred = "%.1f (tau %.2f)" % (wp, tau)
        print("%-9s %-24s %-9s %6.1f %5.1f %8.1f %7.1f %7.1f %5.2f %7.2f "
              "%8.2f %s"
              % (r["key"], m["species"] + " " + m["transition"], r["cube"],
                 m["eupper"], r["snr"], r["W"], r["eW"], r["Wlim"],
                 tcont[r["key"]], np.log10(r["nu"]) if r["nu"] > 0 else np.nan,
                 np.log10(r["nlim"]), pred))
    print()
    print("optically thin fit:  T_rot = %.1f +- %.1f K, log10 N(SO) = %.2f "
          "+- %.2f, chi2 = %.1f for %d dof"
          % (thin["tex"], thin["etex"], thin["logn"], thin["elogn"],
             thin["chi2"], thin["dof"]))
    print("LTE, tau + continuum: T_ex = %.1f +- %.1f K, log10 N(SO) = %.2f "
          "+- %.2f, chi2 = %.1f for %d dof"
          % (lte["tex"], lte["etex"], lte["logn"], lte["elogn"], lte["chi2"],
             lte["dof"]))
    print("   peak tau: "
          + ", ".join("%s %.2f" % kv for kv in lte["tau"].items()))


def saturation_check(rows, tcont, lte):
    """Peak of SO 2(3)-1(2) against the LTE ceiling J(T_ex) - J(T_bg) - T_c.

    A thick line cannot exceed this in LTE with unit filling, so a profile
    that flattens at the ceiling supports the fitted T_ex and optical depth.
    """
    r = next(r for r in rows if r["key"] == "SO32")
    meta = r["meta"]
    s = ss.spectrum(r["key"], meta["species"] + " " + meta["transition"],
                    meta["freq"])
    core = np.abs(s["vel"] - inv.VSYS) < 100
    freq = meta["freq"] * 1e9
    ceiling = (mol.rayleigh_jeans(lte["tex"], freq)
               - mol.rayleigh_jeans(TBG, freq) - tcont[r["key"]])
    _, tau0 = model_w(meta, lte["logn"], lte["tex"], tcont[r["key"]])
    print("SO 2(3)-1(2): median T_B over |v - %g| < 100 km/s = %.2f K, "
          "maximum bin %.2f K; LTE ceiling %.2f K, model peak %.2f K"
          % (inv.VSYS, np.nanmedian(s["tb"][core]), np.nanmax(s["tb"][core]),
             ceiling, ceiling * (1 - np.exp(-tau0))))
    return dict(core_median=float(np.nanmedian(s["tb"][core])),
                core_max=float(np.nanmax(s["tb"][core])),
                ceiling=float(ceiling))


def isotope_check(rows, tcont, lte):
    """W(SO)/W(34SO) for 2(3)-1(2): observed, and the LTE model's."""
    so = next(r for r in rows if r["key"] == "SO32")
    s34 = next(r for r in rows if r["key"] == "34SO32")
    obs = so["W"] / s34["W"]
    eobs = obs * np.hypot(so["eW"] / so["W"], s34["eW"] / s34["W"])
    print("W(SO 2(3)-1(2)) / W(34SO 2(3)-1(2)) = %.2f +- %.2f observed"
          % (obs, eobs))
    out = dict(observed=obs, eobserved=eobs)
    for ratio in S32_S34:
        w_so, _ = model_w(so["meta"], lte["logn"], lte["tex"],
                          tcont[so["key"]])
        w34, tau34 = model_w(s34["meta"], lte["logn"] - np.log10(ratio),
                             lte["tex"], tcont[s34["key"]])
        print("   LTE model with 32S/34S = %g: %.1f (tau(34SO) = %.2f)"
              % (ratio, w_so / w34, tau34))
        out["model_%g" % ratio] = w_so / w34
    # the SO 2(3)-1(2) optical depth that reproduces the observed ratio
    for ratio in S32_S34:
        grid = np.linspace(0.01, 20, 4000)
        pred = (1 - np.exp(-grid)) / (1 - np.exp(-grid / ratio))
        tau = float(np.interp(obs, pred[::-1], grid[::-1]))
        print("   tau(SO 2(3)-1(2)) implied by the observed ratio for "
              "32S/34S = %g: %.1f" % (ratio, tau))
        out["tau_implied_%g" % ratio] = tau
    return out


def figure(rows, tcont, thin, lte):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = [r for r in rows if r["role"] == "fit"]
    lim = [r for r in rows if r["role"] == "limit"]
    s34 = next(r for r in rows if r["role"] == "isotope")
    fig, ax = plt.subplots(figsize=(8.2, 5.8))

    emax = max(r["meta"]["eupper"] for r in fit + lim)
    egrid = np.linspace(0, emax * 1.08, 200)
    ax.plot(egrid, thin["intercept"] - egrid / (thin["tex"] * np.log(10)),
            "--", color=SO_COLOR, lw=1.0, alpha=0.7, zorder=2,
            label="optically thin: $T_{\\rm rot}$ = %.1f $\\pm$ %.1f K, "
                  "$N$ = 10$^{%.1f}$ cm$^{-2}$"
                  % (thin["tex"], thin["etex"], thin["logn"]))
    q = mol.partition_function("SO", lte["tex"])
    ax.plot(egrid, lte["logn"] - np.log10(q)
            - egrid / (lte["tex"] * np.log(10)), "-", color=SO_COLOR, lw=1.2,
            alpha=0.8, zorder=2,
            label="LTE with $\\tau$ and continuum: $T_{\\rm ex}$ = %.1f "
                  "$\\pm$ %.1f K, $N$ = 10$^{%.1f}$ cm$^{-2}$"
                  % (lte["tex"], lte["etex"], lte["logn"]))

    for r in fit:
        eu = r["meta"]["eupper"]
        y = np.log10(r["nu"])
        ey = r["eWtot"] / r["W"] / np.log(10)
        ax.errorbar(eu, y, yerr=ey, fmt="o", color=SO_COLOR, ms=7, mfc="none",
                    mew=1.4, capsize=2, zorder=4)
        corr = correction(r["meta"], lte["logn"], lte["tex"], tcont[r["key"]])
        yc = y + np.log10(corr)
        if abs(np.log10(corr)) > 0.02:
            ax.annotate("", xy=(eu, yc), xytext=(eu, y),
                        arrowprops=dict(arrowstyle="->", color=SO_COLOR,
                                        lw=1.0, alpha=0.8), zorder=3)
        ax.plot(eu, yc, "o", color=SO_COLOR, ms=7, zorder=5)
        # 2(3)-1(2) and 2(2)-1(1) are 10 K apart: label them on opposite sides
        dx, ha = (-8, "right") if r["key"] == "SO32" else (8, "left")
        ax.annotate("%s (%s)" % (r["label"], r["band"]), xy=(eu, min(y, yc)),
                    xytext=(dx, -14), textcoords="offset points", fontsize=8.5,
                    color=SO_COLOR, ha=ha)

    for r in lim:
        eu = r["meta"]["eupper"]
        y = np.log10(r["nlim"])
        ax.plot(eu, y, "v", color=SO_COLOR, ms=8, mfc="none", mew=1.4,
                zorder=4)
        ax.annotate("%s (%s)" % (r["label"], r["band"]), xy=(eu, y),
                    xytext=(8, -3), textcoords="offset points", fontsize=8.5,
                    color=SO_COLOR, va="center")

    # 34SO 2(3)-1(2) times 32S/34S: open is thin, filled is corrected like the
    # SO points; the bar spans the 32S/34S range and the measurement error.
    eu = s34["meta"]["eupper"]
    lo, hi = S32_S34
    mid = np.sqrt(lo * hi)
    corr = correction(s34["meta"], lte["logn"] - np.log10(mid), lte["tex"],
                      tcont[s34["key"]])
    y = np.log10(s34["nu"] * mid)
    yc = y + np.log10(corr)
    erel = s34["eWtot"] / s34["W"] / np.log(10)
    ebar = [[np.log10(mid / lo) + erel], [np.log10(hi / mid) + erel]]
    xoff = -2.2
    ax.errorbar(eu + xoff, y, yerr=ebar, fmt="D", color=S34_COLOR, ms=6,
                mfc="none", mew=1.3, capsize=2, zorder=4)
    if abs(np.log10(corr)) > 0.02:
        ax.annotate("", xy=(eu + xoff, yc), xytext=(eu + xoff, y),
                    arrowprops=dict(arrowstyle="->", color=S34_COLOR, lw=1.0,
                                    alpha=0.8), zorder=3)
    ax.plot(eu + xoff, yc, "D", color=S34_COLOR, ms=6, zorder=5)
    ax.annotate("%s (%s) $\\times$ $^{32}$S/$^{34}$S = %g-%g"
                % (s34["label"], s34["band"], lo, hi),
                xy=(eu + xoff, max(y, yc)), xytext=(-4, 12),
                textcoords="offset points", fontsize=8.5, color=S34_COLOR,
                ha="left", va="bottom")

    ax.set_xlim(-8, emax * 1.25)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.35)
    ax.set_xlabel("$E_u/k$ [K]")
    ax.set_ylabel("log$_{10}$($N_u/g_u$ [cm$^{-2}$])")
    ax.set_title("SO rotation diagram, 0.5\" aperture on the MUBLO\n"
                 "open: optically thin; filled: corrected for $\\tau$ and "
                 "continuum by the LTE fit; triangles: 3$\\sigma$ limits",
                 fontsize=9.5)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_SO_rotation_diagram.%s" % ext),
                    dpi=150)
    plt.close(fig)
    print("wrote %s" % os.path.join(FIGDIR, "MUBLO_SO_rotation_diagram.png"))


def main():
    rows = measure()
    cont = aperture_continuum()
    tcont = {r["key"]: continuum_at(cont, r["meta"]["freq"]) for r in rows}
    fit = [r for r in rows if r["role"] == "fit"]
    thin = fit_thin(fit)
    lte = fit_lte(fit, tcont, start=(thin["logn"], thin["tex"]))
    report(rows, tcont, thin, lte)
    sat = saturation_check(rows, tcont, lte)
    iso = isotope_check(rows, tcont, lte)
    figure(rows, tcont, thin, lte)
    with open(OUTJSON, "w") as fh:
        json.dump(dict(thin=thin, lte=lte, isotope=iso, saturation=sat,
                       continuum=tcont,
                       lines={r["key"]: dict(W=r["W"], eW=r["eW"],
                                             Wlim=r["Wlim"], snr=r["snr"])
                              for r in rows}), fh, indent=1)
    print("wrote %s" % OUTJSON)


if __name__ == "__main__":
    main()

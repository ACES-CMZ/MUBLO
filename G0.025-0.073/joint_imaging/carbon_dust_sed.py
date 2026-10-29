#!/usr/bin/env python3
"""
Dust mass and temperature of the MUBLO for carbon-only, silicate-only and
mixed dust.

The other dust scripts (``dust_surface_density.py``, ``central_source_sed.py``)
take their opacity from Ossenkopf & Henning (1994), whose grains are a fixed
silicate + amorphous carbon mixture.  This one asks two questions:

    1.  What dust mass and temperature does the continuum imply if the dust
        contains no silicate at all?
    2.  How do mass and temperature depend on the carbon mass fraction f_C,
        and does the continuum shape prefer any f_C?

Opacities (``dust_opacity.py``; cm^2 per gram of dust)

    Small grains are an MRN population, n(a) ~ a^-3.5 over 0.005-0.25 um, in
    the small-particle limit (valid longward of ~10 um, which covers every
    band used here).  Three shapes bracket the effect of grain shape: spheres,
    a distribution of hollow spheres (DHS, f_max = 0.8, the DIANA standard)
    and a continuous distribution of ellipsoids (CDE).  DHS is the baseline.
    "Grown" grains are Mie spheres over 0.005 um - 1 mm.

        carbon     amorphous C, Zubko+96 (the DIANA carbon)  DHS / sphere / CDE
                   amorphous C, Preibisch+93                  DHS
                   graphite, Draine 03, 1/3-2/3 rule          DHS
                   amorphous C, Zubko+96                      grown
        silicate   astrosilicate, Draine 03                   DHS / sphere / CDE
                   pyroxene Mg0.7Fe0.3SiO3, Dorschner+95      DHS
                   astrosilicate                              grown
        published  OH94 mrn6 (the default elsewhere in this paper; silicate +
                   amorphous carbon, coagulated at 1e6 cm^-3), and Draine
                   (2003) Milky Way R_V = 3.1 (silicate + graphite/PAH)
        mixtures   external mixtures by mass,
                   kappa = f_C kappa_C + (1 - f_C) kappa_Sil, f_C = 0 ... 1,
                   for matched pairs (same size distribution and shape).
                   f_C = 0.13 is the DIANA standard composition.

What it fits

1.  The integrated SED: the compact-configuration photometry in
    ``MUBLO_continuum_SED.ecsv`` (1" radius aperture, 92.7 / 337.8 / 641.9
    GHz).  Errors are the statistical error and the absolute flux-scale error
    (5 / 10 / 20 %) in quadrature.  Model:

        S_nu = M kappa(nu) [B_nu(T) - B_nu(T_CMB)] / d^2

    optically thin, on a (log M, T) grid with T = 3-300 K.  The Spitzer and
    Herschel values at the position (``SED.ecsv``, 24-500 um) are the
    background in each beam and are used as hard ceilings: a model exceeding
    any of them is rejected.  Ranges are profile-likelihood intervals,
    Delta chi^2 < 1 (68 %) and < 4 (95 %).  Three points and two parameters
    leave one degree of freedom.
2.  The long-baseline core SED (0.7" aperture), the same way.
3.  A resolved fit: Sigma_dust and T_d per 0.05" pixel on the 0.25" matched
    images, with the optical depth carried
    (``dust_surface_density.fit_sigma_t``),
    summed over r < 1".  This shows how much the optically thin integrated
    fit misses where tau approaches 1.
4.  A temperature floor that does not depend on the opacity: the peak
    brightness temperature in the native long-baseline Band 9 beam.  Any
    single-temperature model of that spot needs T_d >= T_B.

Caveats

*   A mixture is fitted with one temperature.  Carbon and silicate grains in
    the same radiation field do not share a temperature (carbon absorbs more
    starlight per unit mass and runs warmer), so for a mixture T_d is an
    emission-weighted average.
*   All masses are dust masses at 8.2 kpc.  No gas-to-dust ratio is applied.
*   The Spitzer/Herschel ceilings only bind for T_d >~ 50 K.  The temperature
    comes almost entirely from the curvature between 337 and 642 GHz, and
    Band 9 carries a 20 % flux-scale uncertainty.
*   Any non-dust emission at 92.7 GHz (free-free) would steepen the true dust
    spectrum and move the fit toward higher beta; the 6 cm value in SED.ecsv
    allows a few per cent of the Band 3 flux if it is optically thin.

Outputs
    work/dust_sed/carbon/opacities.ecsv           kappa(lambda) of every model
    work/dust_sed/carbon/carbon_dust_fits.ecsv    one row per opacity per SED
    work/dust_sed/carbon/carbon_fraction_scan.ecsv  M, T vs f_C per pair
    work/dust_sed/carbon/resolved_fits.ecsv       per-pixel fit summaries
    png_figures/MUBLO_dust_carbon_vs_silicate.{png,pdf}

Usage
    python carbon_dust_sed.py
"""
import argparse
import os
import sys

import numpy as np
from astropy import units as u
from astropy import constants as const
from astropy.table import QTable, Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import dust_beta_map as dbm  # noqa: E402
import dust_opacity as dop  # noqa: E402
import dust_surface_density as dsd  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "dust_sed", "carbon")
FIGDIR = os.path.join(config.ROOT, "png_figures")
SED_FILE = os.path.join(config.ROOT, "MUBLO_continuum_SED.ecsv")
LIMIT_FILE = os.path.join(config.ROOT, "SED.ecsv")
NATIVE_FILE = os.path.join(config.ROOT, "alma_continuum_fluxes.ecsv")
D03_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "opacity_tables", "draine",
                        "kext_albedo_WD_MW_3.1_60_D03.all")

DISTANCE = 8.2 * u.kpc
CALERR = {"B3": 0.05, "B7": 0.10, "B9": 0.20}
T_CMB = dbm.T_CMB

#: Wavelength grid for the opacities, um.  The small-particle limit used for
#: the MRN models holds longward of ~10 um.
LAM = np.geomspace(20.0, 5000.0, 240)
#: Shortest wavelength among SED.ecsv rows used as ceilings.
LIMIT_MIN_UM = 20.0
LIMIT_MAX_UM = 600.0

T_GRID = np.geomspace(3.0, 300.0, 700)
NM = 1400

#: Carbon mass fractions for the mixture scan.  0.13 is DIANA.
F_C = np.round(np.concatenate([np.linspace(0.0, 1.0, 21), [0.13]]), 3)
F_DIANA = 0.13

#: Matched carbon/silicate pairs for the scan: (label, carbon, silicate).
PAIRS = [
    ("aC(Z96)+astrosil, DHS", "aC-Z96 DHS", "astrosil DHS"),
    ("aC(Z96)+astrosil, spheres", "aC-Z96 sphere", "astrosil sphere"),
    ("aC(Z96)+astrosil, CDE", "aC-Z96 CDE", "astrosil CDE"),
    ("graphite+astrosil, DHS", "graphite DHS", "astrosil DHS"),
    ("aC(P93)+pyroxene, DHS", "aC-P93 DHS", "pyr-mg70 DHS"),
    ("aC(Z96)+astrosil, grown", "aC-Z96 grown", "astrosil grown"),
]
BASE_PAIR = PAIRS[0][0]
COMPLETE = 0.85     # minimum B7 flux fraction in fitted pixels to plot a fit

#: Carbon fractions for the (slower) resolved scan.
F_C_RES = np.round(np.concatenate([np.linspace(0.0, 1.0, 11), [0.13]]), 3)

#: Figure colours: one hue per dust family, validated with the dataviz
#: palette checker against white.
C_CARBON = "#eb6834"
C_SIL = "#2a78d6"
C_GRAPH = "#1baf7a"
C_PUB = "#6250d6"
C_DATA = "#222222"


# --------------------------------------------------------------------------
# opacities
# --------------------------------------------------------------------------
def build_opacities():
    """kappa_abs(LAM) for every model, cm^2 per gram of dust."""
    small = [("aC-Z96", "c-z"), ("aC-P93", "c-p"), ("graphite", "graphite"),
             ("astrosil", "astrosil"), ("pyr-mg70", "pyr-mg70")]
    family = {"aC-Z96": "carbon", "aC-P93": "carbon", "graphite": "carbon",
              "astrosil": "silicate", "pyr-mg70": "silicate"}
    kap, fam = {}, {}
    for name, key in small:
        for shape, tag in (("dhs", "DHS"), ("sphere", "sphere"),
                           ("cde", "CDE")):
            if tag != "DHS" and name not in ("aC-Z96", "astrosil"):
                continue
            kap["%s %s" % (name, tag)] = dop.kappa_small(key, LAM, shape)
            fam["%s %s" % (name, tag)] = family[name]
    for name, key in (("aC-Z96", "c-z"), ("astrosil", "astrosil")):
        kap["%s grown" % name] = dop.kappa_mie(key, LAM, amax=1000.0)
        fam["%s grown" % name] = family[name]
    k6 = dsd.kappa_of("mrn6")
    kap["OH94 mrn6"] = k6((LAM * u.um).to(u.Hz, u.spectral()).value)
    fam["OH94 mrn6"] = "published"
    d = np.genfromtxt(D03_FILE, skip_header=80, usecols=(0, 4),
                      invalid_raise=False)
    d = d[np.all(np.isfinite(d), axis=1)]
    d = d[np.argsort(d[:, 0])]
    kap["D03 MW 3.1"] = np.exp(np.interp(np.log(LAM), np.log(d[:, 0]),
                                         np.log(d[:, 1])))
    fam["D03 MW 3.1"] = "published"
    kap["f_C=0.13 (DHS)"] = (F_DIANA * kap["aC-Z96 DHS"]
                             + (1 - F_DIANA) * kap["astrosil DHS"])
    fam["f_C=0.13 (DHS)"] = "mixture"
    return kap, fam


def kappa_function(kap_lam):
    """kappa(nu) from a kappa(LAM) table, log-log interpolation."""
    nu_grid = (LAM * u.um).to(u.Hz, u.spectral()).value[::-1]
    lk = np.log(kap_lam[::-1])

    def kappa(nu):
        nu = np.atleast_1d(np.asarray(nu, dtype="float64"))
        return np.exp(np.interp(np.log(nu), np.log(nu_grid), lk))
    return kappa


def beta_between(kap_lam, lam1, lam2):
    """Opacity index between two wavelengths, kappa ~ nu^beta."""
    k1, k2 = np.exp(np.interp(np.log([lam1, lam2]), np.log(LAM),
                              np.log(kap_lam)))
    return float(np.log(k1 / k2) / np.log(lam2 / lam1))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_sed(config_name):
    """freqs (Hz), flux and error (Jy) for one set of matched photometry."""
    t = QTable.read(SED_FILE)
    t = t[t["Config"] == config_name]
    freqs = t["Frequency"].to(u.Hz).value
    flux = t["Flux"].to(u.Jy).value
    stat = t["Flux_staterr"].to(u.Jy).value
    cal = np.array([CALERR[b] for b in t["Band"]]) * flux
    return freqs, flux, np.hypot(stat, cal), list(t["Band"])


def load_limits():
    """Spitzer/Herschel values at the position, used as ceilings (Jy)."""
    t = QTable.read(LIMIT_FILE)
    lam = t["Wavelength"].to(u.um).value
    keep = (lam >= LIMIT_MIN_UM) & (lam <= LIMIT_MAX_UM)
    return (lam[keep] * u.um).to(u.Hz, u.spectral()).value, \
        t["Flux"].to(u.Jy).value[keep], lam[keep]


def peak_brightness():
    """Planck brightness temperature of the native long-baseline peaks."""
    t = Table.read(NATIVE_FILE)
    out = {}
    for name in ("B7 TM1", "B9 TM1"):
        row = t[t["Name"] == name][0]
        nu = float(row["Frequency"]) * 1e9
        omega = (np.pi / (4 * np.log(2)) * row["BeamMajor"] * row["BeamMinor"]
                 * u.arcsec ** 2).to(u.sr).value
        inten = float(row["Peak"]) * 1e-23 / omega
        tb = []
        for frac in (1.0, 1.0 - CALERR[name[:2]], 1.0 + CALERR[name[:2]]):
            b = inten * frac + dbm.planck(nu, T_CMB)
            x = 2 * dbm.H * nu ** 3 / (dbm.C ** 2 * b)
            tb.append(dbm.H * nu / (dbm.K * np.log1p(x)))
        out[name] = dict(nu=nu, tb=tb[0], lo=tb[1], hi=tb[2],
                         beam=(float(row["BeamMajor"]),
                               float(row["BeamMinor"])))
    return out


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def fit_thin(freqs, flux, eflux, kappa, lim_nu=None, lim_flux=None,
             tmin=None):
    """Optically thin (M, T) grid fit.  Returns best values and profiles."""
    d2 = DISTANCE.to(u.cm).value ** 2
    msun = const.M_sun.cgs.value
    temps = T_GRID if tmin is None else T_GRID[T_GRID >= tmin]
    # Jy per Msun of dust, for each T and band
    unit = (kappa(freqs)[None, :] * dbm.delta_planck(freqs[None, :],
                                                     temps[:, None])
            * msun / d2 * 1e23)
    w = 1.0 / eflux ** 2
    mbest = (unit * flux * w).sum(1) / (unit ** 2 * w).sum(1)
    good = mbest > 0
    lo = np.log10(mbest[good].min()) - 1.0
    hi = np.log10(mbest[good].max()) + 1.0
    logm = np.linspace(lo, hi, NM)
    mod = 10 ** logm[None, :, None] * unit[:, None, :]       # (T, M, band)
    chi2 = (((mod - flux) / eflux) ** 2).sum(-1)
    if lim_nu is not None:
        ul = (kappa(lim_nu)[None, :] * dbm.delta_planck(lim_nu[None, :],
                                                        temps[:, None])
              * msun / d2 * 1e23)
        over = (10 ** logm[None, :, None] * ul[:, None, :]
                > lim_flux[None, None, :]).any(-1)
        chi2 = np.where(over, np.inf, chi2)
    i, j = np.unravel_index(np.argmin(chi2), chi2.shape)
    cmin = chi2[i, j]
    prof_t = chi2.min(1)
    prof_m = chi2.min(0)

    def interval(grid, prof, level):
        ok = prof - cmin <= level
        if not ok.any():
            return np.nan, np.nan, False, False
        return (grid[ok].min(), grid[ok].max(), bool(ok[0]), bool(ok[-1]))

    t68 = interval(temps, prof_t, 1.0)
    t95 = interval(temps, prof_t, 4.0)
    m68 = interval(10 ** logm, prof_m, 1.0)
    m95 = interval(10 ** logm, prof_m, 4.0)
    best_mod = 10 ** logm[j] * unit[i]
    return dict(T=temps[i], M=10 ** logm[j], chi2=cmin,
                T68=t68, T95=t95, M68=m68, M95=m95, model=best_mod,
                prof_t=(temps, prof_t - cmin))


def resolved_fit(kappa, bands):
    """Per-pixel Sigma, T_d with tau carried; mass summed over r < 1".

    Pixels enter if they are above 5 sigma in all three bands and the fit
    temperature stays off the 3 K / 500 K bounds of ``fit_sigma_t``.
    """
    freqs, cube, rms = bands
    detected = np.all(cube > 5.0 * rms[:, None, None], axis=0)
    res = dsd.fit_sigma_t(freqs, cube, rms, detected, kappa)
    mask = dsd.aperture_mask(cube.shape[1:])
    ok = np.isfinite(res["sigma"]) & mask
    b7 = np.where(mask & (cube[1] > 0), cube[1], 0.0)
    frac = float(b7[ok].sum() / b7.sum())
    jp, ip = np.unravel_index(np.nanargmax(np.where(ok, cube[1], np.nan)),
                              cube[1].shape)
    tmap = res["tdust"][ok]
    # Jy/beam -> Jy per pixel, for summing data and model into an SED
    pix_per_beam = float(mmc.TARGET_BEAM.sr.value) / (
        (dbm.CELL_ARCSEC * u.arcsec).to(u.rad).value ** 2)
    return dict(M=dsd.aperture_mass(res["sigma"], ok), npix=int(ok.sum()),
                b7frac=frac, Tmed=float(np.median(tmap)),
                T16=float(np.percentile(tmap, 16)),
                T84=float(np.percentile(tmap, 84)),
                Tpeak=float(res["tdust"][jp, ip]),
                tau641_peak=float(res["tau"][2][jp, ip]),
                chi2_med=float(np.nanmedian(res["chi2"][ok])),
                sigma=res["sigma"][ok], tdust=tmap,
                data_sed=cube[:, ok].sum(1) / pix_per_beam)


def resolved_sed(r, kappa, nu):
    """Flux density of the summed per-pixel models at frequencies ``nu``."""
    pix_sr = (dbm.CELL_ARCSEC * u.arcsec).to(u.rad).value ** 2
    nu = np.atleast_1d(nu)
    kap = kappa(nu)
    out = np.zeros(nu.size)
    for sig, t in zip(r["sigma"], r["tdust"]):
        out += dbm.delta_planck(nu, t) * -np.expm1(-kap * sig)
    return out * pix_sr * 1e23


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def fmt_range(r, unit="", log=False):
    lo, hi, at_lo, at_hi = r
    if not np.isfinite(lo):
        return "--"
    f = "%.3g" if log else "%.1f"
    if at_lo and at_hi:
        return "unconstrained"
    if at_lo:
        return ("< " + f) % hi + unit
    if at_hi:
        return ("> " + f) % lo + unit
    return (f + "-" + f) % (lo, hi) + unit


def figure(kap, res, rscan, fits, scan, sed_total, limits, tb):
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.6))
    (ax_k, ax_s, ax_c), (ax_m, ax_t, ax_d) = axes
    freqs, flux, eflux, _ = sed_total
    lam_b = (freqs * u.Hz).to(u.um, u.spectral()).value

    # (a) opacities: DHS lines, sphere-CDE band per family, grown dash-dot
    for name, c in (("aC-Z96", C_CARBON), ("astrosil", C_SIL)):
        ax_k.fill_between(LAM, kap["%s sphere" % name], kap["%s CDE" % name],
                          color=c, alpha=0.13, lw=0)
        ax_k.plot(LAM, kap["%s DHS" % name], color=c, lw=2)
        ax_k.plot(LAM, kap["%s grown" % name], color=c, lw=1.4, ls="-.")
    ax_k.plot(LAM, kap["aC-P93 DHS"], color=C_CARBON, lw=1.2, ls=":")
    ax_k.plot(LAM, kap["graphite DHS"], color=C_GRAPH, lw=1.6)
    ax_k.plot(LAM, kap["pyr-mg70 DHS"], color=C_SIL, lw=1.2, ls=":")
    ax_k.plot(LAM, kap["OH94 mrn6"], color=C_PUB, lw=1.4, ls="--")
    ax_k.plot(LAM, kap["D03 MW 3.1"], color=C_PUB, lw=1.4, ls=(0, (1, 1)))
    for lb in lam_b:
        ax_k.axvline(lb, color="0.7", lw=0.6, zorder=0)
    ax_k.set_xscale("log")
    ax_k.set_yscale("log")
    ax_k.set_xlim(20, 5000)
    ax_k.set_ylim(3e-3, 3e3)
    ax_k.set_xlabel(r"wavelength ($\mu$m)")
    ax_k.set_ylabel(r"$\kappa_{\rm abs}$ (cm$^2$ g$^{-1}$ of dust)")
    ax_k.set_title("(a) absorption opacity; grey lines: ALMA bands")
    handles = [
        plt.Line2D([], [], color=C_CARBON, lw=2, label="amorphous C (Z96)"),
        plt.Line2D([], [], color=C_CARBON, lw=1.2, ls=":",
                   label="amorphous C (P93)"),
        plt.Line2D([], [], color=C_GRAPH, lw=1.6, label="graphite"),
        plt.Line2D([], [], color=C_SIL, lw=2, label="astrosilicate"),
        plt.Line2D([], [], color=C_SIL, lw=1.2, ls=":",
                   label="pyroxene Mg70"),
        plt.Line2D([], [], color="0.3", lw=1.4, ls="-.",
                   label=r"grown, $a_{\max}$ = 1 mm"),
        plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.25, lw=0,
                      label="sphere to CDE"),
        plt.Line2D([], [], color=C_PUB, lw=1.4, ls="--", label="OH94 mrn6"),
        plt.Line2D([], [], color=C_PUB, lw=1.4, ls=(0, (1, 1)),
                   label="Draine 03 MW"),
    ]
    ax_k.legend(handles=handles, fontsize=7, loc="lower left", ncol=2,
                title="small grains DHS unless noted", title_fontsize=7)

    # (b) SED: summed per-pixel models with tau carried
    lam_m = np.geomspace(20, 5000, 300)
    nu_m = (lam_m * u.um).to(u.Hz, u.spectral()).value
    for name, c, ls in (("aC-Z96 DHS", C_CARBON, "-"),
                        ("aC-Z96 CDE", C_CARBON, ":"),
                        ("astrosil DHS", C_SIL, "-"),
                        ("OH94 mrn6", C_PUB, "--")):
        r = res[name]
        ax_s.plot(lam_m, resolved_sed(r, kappa_function(kap[name]), nu_m),
                  color=c, ls=ls, lw=1.6,
                  label=r"%s: %.2g M$_\odot$" % (name, r["M"]))
    dsed = res["astrosil DHS"]["data_sed"]
    ax_s.plot(lam_b, flux, "o", mfc="none", mec=C_DATA, ms=8,
              label="ALMA total, 1\" aperture")
    ax_s.errorbar(lam_b, dsed, yerr=dsed * dbm.CALFRAC, fmt="o",
                  color=C_DATA, ms=5, zorder=5, label="ALMA, fitted pixels")
    lnu, lflux, llam = limits
    ax_s.errorbar(llam, lflux, yerr=0.4 * lflux, uplims=True, fmt="v",
                  color="0.45", ms=6, label="Spitzer/Herschel ceiling")
    ax_s.set_xscale("log")
    ax_s.set_yscale("log")
    ax_s.set_xlim(20, 5000)
    ax_s.set_ylim(1e-4, 500)
    ax_s.set_xlabel(r"wavelength ($\mu$m)")
    ax_s.set_ylabel(r"$S_\nu$ (Jy)")
    ax_s.set_title(r"(b) SED: sum of per-pixel fits, $\tau$ carried")
    ax_s.legend(fontsize=7, loc="upper right")

    styles = {PAIRS[0][0]: dict(color=C_CARBON, lw=2.2, ls="-"),
              PAIRS[1][0]: dict(color=C_CARBON, lw=1.2, ls="--"),
              PAIRS[2][0]: dict(color=C_CARBON, lw=1.2, ls=":"),
              PAIRS[3][0]: dict(color=C_GRAPH, lw=1.6, ls="-"),
              PAIRS[4][0]: dict(color=C_SIL, lw=1.4, ls="-"),
              PAIRS[5][0]: dict(color="0.35", lw=1.4, ls="-.")}

    # (c) goodness of fit against carbon fraction
    def good_rows(label):
        # drop mixtures whose per-pixel fits fail over >12% of the B7 flux
        rows = rscan[rscan["pair"] == label]
        rows = rows[np.argsort(rows["f_C"])]
        return rows[rows["b7frac"] >= COMPLETE]

    for label, _, _ in PAIRS:
        rows = good_rows(label)
        ax_c.plot(rows["f_C"], rows["chi2_med"], label=label, **styles[label])
    ax_c.axhline(1.0, color="0.6", lw=0.8, zorder=0)
    ax_c.set_yscale("log")
    ax_c.set_ylabel(r"median per-pixel $\chi^2$ (1 dof)")
    ax_c.set_title("(c) fit quality vs carbon fraction")
    ax_c.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.14, 1.0),
                title="line styles also apply to (d), (e)",
                title_fontsize=7)

    # (d), (e): mass and temperature against carbon fraction
    for label, _, _ in PAIRS:
        rows = good_rows(label)
        st = styles[label]
        if label == BASE_PAIR:
            ax_t.fill_between(rows["f_C"], rows["T16"], rows["T84"],
                              color=st["color"], alpha=0.18, lw=0)
            ax_t.plot(rows["f_C"], rows["Tpeak"], color=st["color"], lw=1.0,
                      ls=(0, (4, 2)))
            ax_t.text(0.98, rows["Tpeak"][-1], "peak pixel ",
                      color="0.3", fontsize=7, ha="right", va="bottom")
            thin = scan[(scan["pair"] == label) & (scan["sed"] == "total")]
            thin = thin[np.argsort(thin["f_C"])]
            ax_m.plot(thin["f_C"], thin["M"], color="0.5", lw=1.0,
                      ls=(0, (1, 1.5)),
                      label="DHS pair, optically thin integrated fit")
        ax_m.plot(rows["f_C"], rows["M"], **st)
        ax_t.plot(rows["f_C"], rows["Tmed"], **st)
        if rows["f_C"].max() < 1:
            for ax, key in ((ax_m, "M"), (ax_t, "Tmed")):
                ax.text(rows["f_C"][-1], rows[key][-1],
                        "  fits fail beyond", fontsize=7, color="0.3",
                        va="center")
    for ax, yt, va in ((ax_c, 0.02, "bottom"), (ax_m, 0.98, "top"),
                       (ax_t, 0.98, "top")):
        ax.axvline(F_DIANA, color="0.6", lw=0.8, ls="--", zorder=0)
        ax.text(F_DIANA, yt, " DIANA", transform=ax.get_xaxis_transform(),
                fontsize=7, color="0.4", va=va)
        ax.set_xlim(0, 1)
        ax.set_xlabel(r"carbon mass fraction $f_{\rm C}$")
    ax_m.set_yscale("log")
    ax_m.set_ylabel(r"dust mass, $r<1''$ (M$_\odot$ at 8.2 kpc)")
    ax_m.set_title(r"(d) dust mass vs carbon fraction, $\tau$ carried")
    ax_m.legend(fontsize=7, loc="upper right")
    t9 = tb["B9 TM1"]
    ax_t.axhspan(t9["lo"], t9["hi"], color="0.5", alpha=0.15, lw=0)
    ax_t.axhline(t9["tb"], color="0.4", lw=0.9)
    ax_t.text(0.02, t9["hi"], r"peak $T_B$ at 642 GHz, %.2f$''$ beam"
              % np.sqrt(t9["beam"][0] * t9["beam"][1]),
              transform=ax_t.get_yaxis_transform(), ha="left", va="bottom",
              fontsize=7, color="0.3")
    ax_t.set_yscale("log")
    ax_t.set_ylabel(r"$T_d$, median pixel (K)")
    ax_t.set_title("(e) dust temperature vs carbon fraction")

    # (f) every single-composition model: resolved and thin masses
    order = [n for n in kap if not n.startswith("f_C")]
    yy = np.arange(len(order))[::-1]
    for y, name in zip(yy, order):
        c = {"carbon": C_CARBON, "silicate": C_SIL}.get(FAMILY[name], C_PUB)
        if name.startswith("graphite"):
            c = C_GRAPH
        r = res[name]
        f = fits[("total", name)]
        ax_d.plot([f["M68"][0], f["M68"][1]], [y, y], color=c, lw=1.0)
        ax_d.plot(f["M"], y, "o", mfc="white", mec=c, ms=7)
        ax_d.plot(r["M"], y, "o", color=c, ms=7)
        if r["b7frac"] < COMPLETE:
            ax_d.text(r["M"], y - 0.32, "fits %d%% of B7 flux"
                      % round(100 * r["b7frac"]), fontsize=6.5,
                      color="0.3", ha="center", va="top")
        ax_d.text(1.03, y, "%.0f K" % r["Tmed"],
                  transform=ax_d.get_yaxis_transform(), fontsize=7,
                  va="center", color="0.3")
    ax_d.set_yticks(yy)
    ax_d.set_yticklabels(order, fontsize=7.5)
    ax_d.set_xscale("log")
    ax_d.set_xlabel(r"dust mass, $r<1''$ (M$_\odot$ at 8.2 kpc)")
    ax_d.set_title("(f) single compositions; right: median $T_d$", fontsize=9)
    marks = [plt.Line2D([], [], ls="none", marker="o", color="0.3", ms=7,
                        label=r"per-pixel, $\tau$ carried"),
             plt.Line2D([], [], ls="none", marker="o", mfc="white",
                        mec="0.3", ms=7, label="thin integrated (68%)")]
    ax_d.legend(handles=marks, fontsize=7, loc="upper right")
    ax_d.grid(axis="y", alpha=0)

    fig.suptitle("MUBLO dust mass and temperature: amorphous carbon, graphite, "
                 "silicate and mixtures (external mixtures by mass, one $T_d$)."
                 "  Masses are dust only.", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR,
                                 "MUBLO_dust_carbon_vs_silicate.%s" % ext))
    plt.close(fig)
    print("   wrote %s/MUBLO_dust_carbon_vs_silicate.{png,pdf}" % FIGDIR)


FAMILY = {}


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    print("=== opacities (cm^2 per g of dust)")
    kap, fam = build_opacities()
    FAMILY.update(fam)
    otab = Table({"lambda_um": LAM})
    for name, k in kap.items():
        otab[name] = k
    otab.write(os.path.join(OUTDIR, "opacities.ecsv"), overwrite=True)
    print("   %-17s %9s %9s %9s %9s %6s %6s"
          % ("model", "k(3233)", "k(888)", "k(467)", "k(1300)", "b3-7",
             "b7-9"))
    for name, k in kap.items():
        kf = kappa_function(k)
        kk = kf((np.array([3233., 888., 467., 1300.]) * u.um)
                .to(u.Hz, u.spectral()).value)
        print("   %-17s %9.3g %9.3g %9.3g %9.3g %6.2f %6.2f"
              % (name, kk[0], kk[1], kk[2], kk[3],
                 beta_between(k, 888., 3233.), beta_between(k, 467., 888.)))

    tb = peak_brightness()
    print("\n=== peak brightness temperature, native long-baseline beams")
    for name, r in tb.items():
        print("   %s %.1f GHz  %.3f x %.3f\"  T_B = %.1f K (%.1f-%.1f for the "
              "flux-scale error)" % (name, r["nu"] / 1e9, r["beam"][0],
                                     r["beam"][1], r["tb"], r["lo"], r["hi"]))

    lim_nu, lim_flux, lim_lam = load_limits()
    seds = {"total": load_sed("compact"), "core": load_sed("long")}

    print("\n=== resolved fits: Sigma, T_d per 0.05\" pixel on the 0.25\" "
          "matched images, tau carried, summed over r < 1\"")
    freqs_m, cube, rms, _ = dbm.load_bands()
    bands = (freqs_m, cube, rms)
    res, rrows = {}, []
    print("   %-17s %9s %6s %6s %18s %7s %8s %7s"
          % ("model", "M_dust", "npix", "B7frac", "T med (16-84)", "T peak",
             "tau641pk", "chi2med"))
    for name in kap:
        r = resolved_fit(kappa_function(kap[name]), bands)
        res[name] = r
        print("   %-17s %9.3g %6d %6.2f %6.1f (%4.1f-%5.1f) %7.1f %8.2f %7.2f"
              % (name, r["M"], r["npix"], r["b7frac"], r["Tmed"], r["T16"],
                 r["T84"], r["Tpeak"], r["tau641_peak"], r["chi2_med"]))
        rrows.append({k: v for k, v in r.items()
                      if k not in ("sigma", "tdust", "data_sed")}
                     | dict(model=name, family=fam[name]))
    Table(rrows).write(os.path.join(OUTDIR, "resolved_fits.ecsv"),
                       overwrite=True)
    print("   fitted pixels carry the B7frac share of the r < 1\" Band 7 "
          "flux; the rest is below 5 sigma in some band or has T_d on a "
          "fit bound")

    rows, fits = [], {}
    print("\n=== optically thin integrated fits; ranges are profile "
          "Delta chi2 < 1")
    for sname, (freqs, flux, eflux, bnames) in seds.items():
        alpha = np.polyfit(np.log(freqs), np.log(flux), 1)[0]
        print("\n   %s SED: %s mJy, alpha = %.2f"
              % (sname, ", ".join("%.2f" % v for v in flux * 1e3), alpha))
        print("   %-17s %7s %16s %10s %18s %6s %8s %10s %7s"
              % ("model", "T_d", "T 68%", "M_dust", "M 68%", "chi2",
                 "T>=T_B", "M(T>=T_B)", "chi2"))
        for name in kap:
            kf = kappa_function(kap[name])
            f = fit_thin(freqs, flux, eflux, kf, lim_nu, lim_flux)
            g = fit_thin(freqs, flux, eflux, kf, lim_nu, lim_flux,
                         tmin=tb["B9 TM1"]["tb"])
            fits[(sname, name)] = f
            print("   %-17s %7.1f %16s %10.3g %18s %6.2f %8.1f %10.3g %7.2f"
                  % (name, f["T"], fmt_range(f["T68"], " K"), f["M"],
                     fmt_range(f["M68"], "", log=True), f["chi2"],
                     g["T"], g["M"], g["chi2"]))
            rows.append(dict(sed=sname, model=name, family=fam[name],
                             kappa_888=float(kf((888 * u.um).to(
                                 u.Hz, u.spectral()).value)[0]),
                             beta_888_3233=beta_between(kap[name], 888.,
                                                        3233.),
                             T=f["T"], T68_lo=f["T68"][0], T68_hi=f["T68"][1],
                             T95_lo=f["T95"][0], T95_hi=f["T95"][1],
                             M=f["M"], M68_lo=f["M68"][0], M68_hi=f["M68"][1],
                             M95_lo=f["M95"][0], M95_hi=f["M95"][1],
                             chi2=f["chi2"], T_floor=g["T"], M_floor=g["M"],
                             chi2_floor=g["chi2"]))
    Table(rows).write(os.path.join(OUTDIR, "carbon_dust_fits.ecsv"),
                      overwrite=True)

    print("\n=== carbon-fraction scan, optically thin integrated (total SED)")
    srows = []
    for sname, (freqs, flux, eflux, bnames) in seds.items():
        for label, kc, ks in PAIRS:
            for fc in F_C:
                kmix = fc * kap[kc] + (1.0 - fc) * kap[ks]
                f = fit_thin(freqs, flux, eflux, kappa_function(kmix),
                             lim_nu, lim_flux)
                srows.append(dict(sed=sname, pair=label, f_C=fc, T=f["T"],
                                  T68_lo=f["T68"][0], T68_hi=f["T68"][1],
                                  M=f["M"], M68_lo=f["M68"][0],
                                  M68_hi=f["M68"][1], chi2=f["chi2"]))
    scan = Table(srows)
    scan.write(os.path.join(OUTDIR, "carbon_fraction_scan.ecsv"),
               overwrite=True)
    for label, _, _ in PAIRS:
        r = scan[(scan["pair"] == label) & (scan["sed"] == "total")]
        r = r[np.argsort(r["f_C"])]
        best = r[np.argmin(r["chi2"])]
        sel = r["chi2"] - best["chi2"] <= 1.0
        print("   %-26s f_C=0: %5.1f K %7.3g Msun chi2 %5.2f | f_C=1: %5.1f K "
              "%7.3g Msun chi2 %5.2f | min chi2 at f_C = %.2f, dchi2<1: "
              "%.2f-%.2f" % (label, r["T"][0], r["M"][0], r["chi2"][0],
                             r["T"][-1], r["M"][-1], r["chi2"][-1],
                             best["f_C"], r["f_C"][sel].min(),
                             r["f_C"][sel].max()))

    print("\n=== carbon-fraction scan, resolved with tau carried")
    rs = []
    for label, kc, ks in PAIRS:
        for fc in F_C_RES:
            kmix = fc * kap[kc] + (1.0 - fc) * kap[ks]
            r = resolved_fit(kappa_function(kmix), bands)
            rs.append(dict(pair=label, f_C=fc, M=r["M"], Tmed=r["Tmed"],
                           T16=r["T16"], T84=r["T84"], Tpeak=r["Tpeak"],
                           tau641_peak=r["tau641_peak"],
                           chi2_med=r["chi2_med"], b7frac=r["b7frac"]))
    rscan = Table(rs)
    rscan.write(os.path.join(OUTDIR, "carbon_fraction_scan_resolved.ecsv"),
                overwrite=True)
    print("   %-26s %5s %9s %6s %6s %6s %7s %6s"
          % ("pair", "f_C", "M_dust", "T med", "T pk", "tau9pk", "chi2md",
             "B7frc"))
    for row in rscan[np.lexsort((rscan["f_C"], rscan["pair"]))]:
        if row["f_C"] in (0.0, 0.13, 0.3, 0.5, 0.7, 1.0):
            print("   %-26s %5.2f %9.3g %6.1f %6.1f %6.2f %7.2f %6.2f"
                  % (row["pair"], row["f_C"], row["M"], row["Tmed"],
                     row["Tpeak"], row["tau641_peak"], row["chi2_med"],
                     row["b7frac"]))

    print("\n=== figure")
    figure(kap, res, rscan, fits, scan, seds["total"],
           (lim_nu, lim_flux, lim_lam), tb)


if __name__ == "__main__":
    main()

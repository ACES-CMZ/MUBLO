#!/usr/bin/env python3
"""
Dust mass surface density maps for the MUBLO from an ice-free opacity table.

Run ``make_matched_cubes.py`` first.  This reads the same three matched
continuum images that ``dust_beta_map.py`` uses (0.25" common beam, 0.05"
pixels, 92.7 / 337 / 641 GHz).

Opacities

    Ossenkopf & Henning (1994), the MRN tables WITHOUT ice mantles, fetched
    from https://hera.ph1.uni-koeln.de/~ossk/Jena/tables.html and cached in
    ./opacity_tables/.  The five tables are one grain population coagulated at
    five densities:

        mrn0   not coagulated          kappa(1.3mm) = 0.31 cm^2/g   beta 1.89
        mrn5   coagulated at 1e5 cm^-3 kappa(1.3mm) = 0.90          beta 1.53
        mrn6   coagulated at 1e6 cm^-3 kappa(1.3mm) = 1.99          beta 1.32
        mrn7   coagulated at 1e7 cm^-3 kappa(1.3mm) = 4.25          beta 1.16
        mrn8   coagulated at 1e8 cm^-3 kappa(1.3mm) = 5.86          beta 1.10

    These are cm^2 per gram of *dust* ("refractive material in the dust", in
    Ossenkopf's wording), so everything here is a dust surface density with no
    gas-to-dust ratio applied anywhere.  The more familiar OH94 thin-ice
    column, kappa(1.3mm) = 0.90 cm^2/g, is the ``thin6`` table; the ice-free
    tables run an order of magnitude across the coagulation sequence, and that
    spread is larger than any measurement error here.

    mrn6 is the default because its sub-millimetre slope, beta = 1.32, is the
    closest of the five to the beta = 1.2 that dust_beta_map.py fits, so the
    table reproduces the observed colours rather than fighting them.

What it measures

1.  A two-parameter fit per pixel, Sigma_dust and T_d, to all three bands:

        S_nu = Omega_beam [B_nu(T_d) - B_nu(T_CMB)] [1 - exp(-kappa_nu Sigma)]

    Three points and two parameters leaves one degree of freedom, so unlike
    the free (beta, T_d) solve in dust_beta_map.py this one can be tested by
    its residuals.  The opacity table supplies the frequency dependence that
    beta stood in for.
2.  Single-band surface densities at fixed T_d, in the optically thin limit
    and with the optical depth carried, so the fit can be compared with the
    usual one-band, one-temperature estimate.
3.  Dust mass in a 1" aperture at 8.2 kpc.

Caveats

*   The tables stop at 1300 um.  Band 7 (890 um) and Band 9 (468 um) are
    inside them; Band 3 (3234 um) is not, and its kappa comes from extending
    the table as a power law with the slope of its own last decade.
*   Sigma and T_d are correlated: raising T_d lowers Sigma at fixed flux.  The
    printed range over the temperature grid is the useful uncertainty, not the
    formal error from the fit.
*   The choice of table moves Sigma by a factor of ~19 from mrn0 to mrn8.
    That systematic dominates.

Usage:
    python dust_surface_density.py
    python dust_surface_density.py --table mrn5 --snr 3
"""
import argparse
import os
import sys

import numpy as np
from astropy import units as u
from astropy.io import fits
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import dust_beta_map as dbm  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

TABLEDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "opacity_tables")
TABLE_URL = "https://hera.ph1.uni-koeln.de/~ossk/Jena/tables/%s"
ICE_FREE = ("mrn0", "mrn5", "mrn6", "mrn7", "mrn8")
DEFAULT_TABLE = "mrn6"
# for reference only: the thin-ice table everyone quotes, so the printout can
# say how much the ice-free choice moves the answer
REFERENCE_TABLE = "thin6"

OUTDIR = os.path.join(config.WORKROOT, "dust_sed")
FIGDIR = os.path.join(config.ROOT, "png_figures")
DISTANCE = 8.2 * u.kpc
TD_GRID = (10.0, 20.0, 50.0, 100.0)
CELL_ARCSEC = dbm.CELL_ARCSEC
APERTURE_ARCSEC = dbm.APERTURE_ARCSEC


def fetch_table(name):
    """Cache one Ossenkopf table locally; return (lambda_um, kappa_cm2_g)."""
    path = os.path.join(TABLEDIR, name)
    if not os.path.exists(path):
        import requests
        os.makedirs(TABLEDIR, exist_ok=True)
        r = requests.get(TABLE_URL % name, timeout=60)
        r.raise_for_status()
        with open(path, "w") as fh:
            fh.write(r.text)
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1]


def kappa_of(name):
    """kappa(nu) in cm^2 per gram of dust, from the table.

    Log-log interpolation inside the tabulated range.  Band 3 sits beyond the
    1300 um end, so outside the range the table is continued as a power law
    with the slope fitted to its own last six points; over the 1300 -> 3234 um
    extension that is a factor of ~2.5 in frequency, short enough for the
    tabulated slope to hold and long enough to be worth stating.
    """
    lam, kap = fetch_table(name)
    nu = (lam * u.um).to(u.Hz, u.spectral()).value
    order = np.argsort(nu)
    nu, kap = nu[order], kap[order]
    tail = np.polyfit(np.log(nu[:6]), np.log(kap[:6]), 1)

    def kappa(freq):
        freq = np.atleast_1d(np.asarray(freq, dtype="float64"))
        out = np.exp(np.interp(np.log(freq), np.log(nu), np.log(kap)))
        low = freq < nu[0]
        out[low] = np.exp(np.polyval(tail, np.log(freq[low])))
        return out if out.size > 1 else float(out[0])

    kappa.beta_tail = float(tail[0])
    kappa.name = name
    return kappa


def fit_sigma_t(freqs, cube, rms, detected, kappa_nu):
    """Sigma_dust and T_d per pixel from all three bands, 1 dof.

    The model carries the optical depth, so it does not break down where
    tau approaches unity -- which dust_beta_map.py showed it does at the peak.
    """
    beam_sr = float(mmc.TARGET_BEAM.sr.value)
    kap = kappa_nu(freqs)
    ny, nx = cube.shape[1:]
    sigma = np.full((ny, nx), np.nan)
    esigma = np.full((ny, nx), np.nan)
    tdust = np.full((ny, nx), np.nan)
    etdust = np.full((ny, nx), np.nan)
    chi2 = np.full((ny, nx), np.nan)
    tau = np.full((len(freqs), ny, nx), np.nan)

    def model(p):
        s, t = np.exp(p[0]), np.exp(p[1])
        return (dbm.delta_planck(freqs, t) * -np.expm1(-kap * s)
                * beam_sr * 1e23)

    js, iss = np.where(detected)
    for j, i in zip(js, iss):
        s = cube[:, j, i]
        es = np.hypot(rms, dbm.CALFRAC * s)
        out = least_squares(lambda p: (model(p) - s) / es,
                            [np.log(0.05), np.log(20.0)], max_nfev=4000,
                            bounds=([np.log(1e-6), np.log(3.0)],
                                    [np.log(1e3), np.log(500.0)]))
        t = float(np.exp(out.x[1]))
        if not (3.05 < t < 495.0):
            continue
        sigma[j, i] = float(np.exp(out.x[0]))
        tdust[j, i] = t
        chi2[j, i] = float(2.0 * out.cost)
        tau[:, j, i] = kap * sigma[j, i]
        # covariance from the Jacobian at the solution; these are the formal
        # errors at fixed opacity table and say nothing about the table choice
        jac = out.jac
        cov = np.linalg.pinv(jac.T @ jac)
        esigma[j, i] = sigma[j, i] * np.sqrt(abs(cov[0, 0]))
        etdust[j, i] = t * np.sqrt(abs(cov[1, 1]))
    return dict(sigma=sigma, esigma=esigma, tdust=tdust, etdust=etdust,
                chi2=chi2, tau=tau, kappa=kap)


def sigma_single_band(freqs, cube, kappa_nu, tdust, band=1):
    """Sigma from one band at an assumed T_d, thin and with tau carried."""
    beam_sr = float(mmc.TARGET_BEAM.sr.value)
    kap = float(np.atleast_1d(kappa_nu(freqs[band]))[0])
    inten = cube[band] / (beam_sr * 1e23)            # cgs surface brightness
    db = dbm.delta_planck(freqs[band], tdust)
    thin = inten / (db * kap)
    frac = np.clip(inten / db, 0.0, 0.999)
    thick = np.where(inten / db < 0.999, -np.log1p(-frac) / kap, np.inf)
    return thin, thick, kap


def aperture_mass(sigma, mask):
    """Dust mass in solar masses over ``mask``, from a surface density map."""
    pix_cm = (CELL_ARCSEC * u.arcsec).to(u.rad).value * DISTANCE.to(u.cm).value
    grams = np.nansum(sigma[mask]) * pix_cm ** 2
    return float((grams * u.g).to(u.Msun).value)


def aperture_mask(shape):
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    rad = np.hypot(xx - nx / 2 + 0.5, yy - ny / 2 + 0.5) * CELL_ARCSEC
    return rad < APERTURE_ARCSEC


def figure(cube, fitres, single, kappas, freqs, table, tfid=20.0):
    fig = plt.figure(figsize=(15.5, 7.2))
    b7 = np.where(np.isfinite(cube[1]), cube[1], np.nan) * 1e3
    lev = np.nanmax(b7) * np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    con = (lev, b7)
    sig = fitres["sigma"]
    vmax = float(np.nanpercentile(sig, 99.5))

    dbm.panel(fig, 241, b7, "337 GHz continuum", "inferno",
              label="mJy beam$^{-1}$", contour=con)
    dbm.panel(fig, 242, sig, "$\\Sigma_{\\rm dust}$, 3-band fit (%s)" % table,
              "viridis", 0, vmax, label="g cm$^{-2}$", contour=con)
    dbm.panel(fig, 243, fitres["esigma"] / sig,
              "$\\sigma_\\Sigma / \\Sigma$, formal", "magma", 0, 0.6)
    dbm.panel(fig, 244, fitres["tdust"], "$T_d$, 3-band fit", "inferno", 5, 40,
              label="K", contour=con)

    dbm.panel(fig, 245, fitres["chi2"], "$\\chi^2$, 1 dof", "magma", 0, 8)
    dbm.panel(fig, 246, fitres["tau"][2], "$\\tau_{641}$ from the fit",
              "cividis", 0, 1.0, contour=con)
    dbm.panel(fig, 247, single["thick"],
              "$\\Sigma$, 337 GHz alone, $T_d$ = %.0f K" % tfid, "viridis",
              0, vmax, label="g cm$^{-2}$", contour=con)

    ax = fig.add_subplot(248)
    lam = np.logspace(np.log10(300.0), np.log10(4000.0), 200)
    nu = (lam * u.um).to(u.Hz, u.spectral()).value
    for name, kap in kappas.items():
        ls = "-" if name == table else ("-." if name == REFERENCE_TABLE else ":")
        ax.plot(lam, kap(nu), ls, lw=1.4 if name == table else 0.9,
                label="%s%s" % (name, " (ice)" if name == REFERENCE_TABLE
                                else ""))
    for f, b in zip(freqs, dbm.BANDS):
        ax.axvline((f * u.Hz).to(u.um, u.spectral()).value, color="0.6",
                   lw=0.6)
        ax.text((f * u.Hz).to(u.um, u.spectral()).value, 0.97, b, fontsize=7,
                rotation=90, va="top", ha="right", color="0.4",
                transform=ax.get_xaxis_transform())
    ax.axvline(1300.0, color="k", lw=0.8, ls="--")
    ax.text(1300.0, 0.97, " table ends", fontsize=7, color="k", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("wavelength ($\\mu$m)")
    ax.set_ylabel("$\\kappa$ (cm$^2$ g$^{-1}$ of dust)")
    ax.set_title("Ossenkopf & Henning 1994, ice-free", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2)

    fig.suptitle("MUBLO dust mass surface density, ice-free Ossenkopf & "
                 "Henning (1994) opacities (%s), 0.25\" beam\n"
                 "$\\Sigma$ is per gram of dust: no gas-to-dust ratio is "
                 "applied.  The fit carries the optical depth, so it stays "
                 "valid where $\\tau \\sim 1$.\n"
                 "Choosing a different coagulation density moves $\\Sigma$ by "
                 "an order of magnitude; that is the dominant uncertainty."
                 % table, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_dust_surface_density.%s" % ext))
    plt.close(fig)
    print("   wrote %s/MUBLO_dust_surface_density.{png,pdf}" % FIGDIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--table", default=DEFAULT_TABLE, choices=ICE_FREE)
    ap.add_argument("--tdust", type=float, default=20.0,
                    help="assumed T_d for the single-band maps")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)

    freqs, cube, rms, hdr = dbm.load_bands()
    detected = np.all(cube > args.snr * rms[:, None, None], axis=0)
    jp, ip = np.unravel_index(np.nanargmax(np.where(detected, cube[1], np.nan)),
                              cube[1].shape)
    mask = aperture_mask(cube.shape[1:])
    print("=== %d pixels above %.0f sigma in all three bands"
          % (detected.sum(), args.snr))

    print("\n=== ice-free opacities, cm^2 per gram of dust")
    kappas = {n: kappa_of(n) for n in ICE_FREE}
    kappas[REFERENCE_TABLE] = kappa_of(REFERENCE_TABLE)
    print("   %-8s %9s %9s %9s %9s %8s"
          % ("table", "92.7 GHz", "337 GHz", "641 GHz", "1.3 mm", "beta"))
    for n, kap in kappas.items():
        k = kap(freqs)
        print("   %-8s %9.4f %9.3f %9.3f %9.3f %8.2f%s"
              % (n, k[0], k[1], k[2],
                 float(np.atleast_1d(kap(2.3e11))[0]), kap.beta_tail,
                 "   <- thin ice, for reference"
                 if n == REFERENCE_TABLE else ""))
    print("   92.7 GHz (3234 um) is past the 1300 um end of every table and "
          "is extrapolated\n   on the tabulated slope; 337 and 641 GHz are "
          "interpolated inside it.")

    print("\n=== three-band fit for Sigma_dust and T_d (%s), 1 dof"
          % args.table)
    res = fit_sigma_t(freqs, cube, rms, detected, kappas[args.table])
    ok = np.isfinite(res["sigma"])
    print("   %d pixels fitted" % ok.sum())
    print("   Sigma  peak %.4f  median %.4f  16-84%% %.4f to %.4f g cm^-2"
          % (res["sigma"][jp, ip], np.nanmedian(res["sigma"]),
             np.nanpercentile(res["sigma"][ok], 16),
             np.nanpercentile(res["sigma"][ok], 84)))
    print("   T_d    peak %.1f   median %.1f   16-84%% %.1f to %.1f K"
          % (res["tdust"][jp, ip], np.nanmedian(res["tdust"]),
             np.nanpercentile(res["tdust"][ok], 16),
             np.nanpercentile(res["tdust"][ok], 84)))
    print("   tau    641 GHz peak %.2f, median %.2f;  337 GHz peak %.2f"
          % (res["tau"][2][jp, ip], np.nanmedian(res["tau"][2]),
             res["tau"][1][jp, ip]))
    print("   chi2   median %.2f (1 dof)" % np.nanmedian(res["chi2"][ok]))
    print("   dust mass in r < %.1f\" at %.1f kpc: %.3g Msun"
          % (APERTURE_ARCSEC, DISTANCE.to(u.kpc).value,
             aperture_mass(res["sigma"], mask & ok)))

    print("\n=== how much the table choice matters")
    print("   %-8s %12s %12s %10s %9s"
          % ("table", "Sigma peak", "Sigma med", "M_dust", "med T_d"))
    for n in ICE_FREE:
        r = fit_sigma_t(freqs, cube, rms, detected, kappas[n])
        o = np.isfinite(r["sigma"])
        print("   %-8s %12.4f %12.4f %10.3g %9.1f"
              % (n, r["sigma"][jp, ip], np.nanmedian(r["sigma"]),
                 aperture_mass(r["sigma"], mask & o), np.nanmedian(r["tdust"])))
        if n == args.table:
            res = r
    r_ice = fit_sigma_t(freqs, cube, rms, detected, kappas[REFERENCE_TABLE])
    print("   %-8s %12.4f %12.4f %10.3g %9.1f   <- thin ice, for reference"
          % (REFERENCE_TABLE, r_ice["sigma"][jp, ip],
             np.nanmedian(r_ice["sigma"]),
             aperture_mass(r_ice["sigma"], mask & np.isfinite(r_ice["sigma"])),
             np.nanmedian(r_ice["tdust"])))

    print("\n=== 337 GHz alone, at an assumed T_d (%s)" % args.table)
    print("   %6s %13s %13s %9s %10s"
          % ("T_d", "Sigma thin", "Sigma w/ tau", "tau_337", "M_dust"))
    singles = {}
    for t in sorted(set(TD_GRID) | {args.tdust}):
        thin, thick, kap337 = sigma_single_band(freqs, np.where(detected, cube,
                                                               np.nan),
                                                kappas[args.table], t)
        singles[t] = dict(thin=thin, thick=thick)
        print("   %6.0f %13.4f %13.4f %9.2f %10.3g"
              % (t, thin[jp, ip], thick[jp, ip], thick[jp, ip] * kap337,
                 aperture_mass(thick, mask & np.isfinite(thick))))
    print("   Sigma scales roughly as 1/T_d, so the temperature assumed is "
          "worth as much\n   as a factor of a few; the opacity table is worth "
          "an order of magnitude.")

    print("\n=== writing maps to %s" % OUTDIR)
    products = [("sigma_dust_%s.fits" % args.table, res["sigma"], "g cm-2",
                 "3-band fit, OH94 ice-free %s, dust only" % args.table),
                ("sigma_dust_%s_error.fits" % args.table, res["esigma"],
                 "g cm-2", "formal, at fixed opacity table"),
                ("sigma_dust_%s_Tdust.fits" % args.table, res["tdust"], "K",
                 "3-band fit"),
                ("sigma_dust_%s_Tdust_error.fits" % args.table, res["etdust"],
                 "K", ""),
                ("sigma_dust_%s_chi2.fits" % args.table, res["chi2"], "",
                 "1 dof"),
                ("sigma_dust_%s_tau641.fits" % args.table, res["tau"][2], "",
                 ""),
                ("sigma_dust_%s_tau337.fits" % args.table, res["tau"][1], "",
                 "")]
    for t in sorted(singles):
        products += [("sigma_dust_%s_337GHz_T%03.0fK.fits" % (args.table, t),
                      singles[t]["thick"], "g cm-2",
                      "337 GHz alone, tau carried, T_d=%.0f K" % t),
                     ("sigma_dust_%s_337GHz_T%03.0fK_thin.fits"
                      % (args.table, t), singles[t]["thin"], "g cm-2",
                      "337 GHz alone, optically thin, T_d=%.0f K" % t)]
    for name, data, bunit, comment in products:
        dbm.write_map(name, data, hdr, bunit, comment)
    print("   %d maps" % len(products))

    print("\n=== figure")
    figure(cube, res, singles[args.tdust], kappas, freqs, args.table,
           args.tdust)


if __name__ == "__main__":
    main()

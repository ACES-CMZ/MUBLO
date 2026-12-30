#!/usr/bin/env python3
"""
Pixel-by-pixel CS rotation diagrams, and the dust SED at the same resolution.

Run ``make_matched_cubes.py`` first; this reads its output, so every line and
continuum band here shares one 0.25" circular beam and one pixel grid.

What it does

1.  Fits a Gaussian plus a constant baseline to the CS 2-1 and CS 7-6 spectrum
    of every pixel.  The constant absorbs the continuum, which the joint cubes
    retain (the Band 3 pipeline cube is already continuum subtracted, so its
    baseline just comes out near zero).
2.  Turns each fit into an integrated intensity W = A sigma sqrt(2 pi) in K km/s
    and then into an upper-level column N_u/g_u.
3.  Places a matched-filter upper limit on CS 13-12 using the line profile the
    CS 7-6 fit found in that same pixel.
4.  Solves the two-point rotation diagram for T_ex and N(CS) per pixel, then
    asks whether the CS 13-12 limit is consistent with that solution.
5.  Fits the three continuum points per pixel, as a power law and as a modified
    blackbody with beta fixed, and compares T_dust with T_ex and N(H2) with
    N(CS).

Caveats worth carrying into any interpretation

*   Two detections and two unknowns means the rotation diagram is an exact
    solution, not a fit: there are no residuals to test it with.  The CS 13-12
    limit is the only check available, and that is what step 4 uses it for.
*   The rotation diagram assumes optically thin emission and a single
    excitation temperature.  CS 2-1 is the line most likely to be thick; the
    script reports the peak CS 2-1 brightness temperature next to T_ex so the
    two can be compared, since T_B approaching T_ex is the signature of high
    optical depth.
*   CS 2-1 comes from a single array configuration while CS 7-6 and CS 13-12 are
    joint images.  The uv coverage therefore differs between the numerator and
    denominator of every line ratio.  At the ~1" size of this source that should
    be minor, since the largest recoverable scale exceeds 4" in every band, but
    it is not nothing.

Usage:
    python cs_rotation_diagram.py
    python cs_rotation_diagram.py --snr 4      # looser detection threshold
"""
import argparse
import os
import sys

import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import molecules as mol  # noqa: E402

MATCHED = mmc.OUTDIR
OUTDIR = os.path.join(config.WORKROOT, "cs_analysis")
FIGDIR = os.path.join(config.ROOT, "png_figures")

# CS ground-state constants.  A_ul is computed from the dipole moment rather
# than tabulated, so the three lines are guaranteed to be on one system.
CS_DIPOLE = 1.958e-18          # esu cm (Winnewisser & Cook 1968)
CS_B0 = 24.495576e9            # Hz

BIN_KMS = 10.0                 # spectra are binned to this before fitting
LINEFREE_KMS = 450.0           # |v - v_sys| beyond this is treated as baseline
VSYS = 45.0
SIGMA_GUESS = 67.0            # sigma, NOT FWHM.  The table note in
                               # spectral_fits.tex claims its width column is the
                               # Gaussian sigma; it is the FWHM (paper 1's abstract
                               # quotes FWHM ~ 160 km/s, and per-pixel fits here
                               # return sigma = 55-68 km/s).  Using 160 as sigma
                               # made every matched-filter template 2.4x too wide.
SIG_MIN = 5.0                  # lower bound on the fitted sigma (km/s), half a 10 km/s channel;
                               # --sigma-min.  It was 20 km/s, on which 40 of the 68 SO 8-7 pixels sat.
LTE_SIG_MIN = 21.0             # per-pixel fits narrower than this are left out of the LTE fit
                               # (--lte-sigma-min).  21 km/s reproduces the LTE results of the
                               # 20 km/s bound; lowering it admits the narrow SO 8-7 and CS 7-6
                               # fits at r < 0.3" (T_ex 11.6 -> 11.4 K, N(CS) -7% for 5 km/s).
SIG_MAX = 500.0

# Dust opacity: Ossenkopf & Henning (1994) thin ice mantles, already divided by
# a gas-to-dust ratio of 100, so it multiplies the total gas column.
KAPPA_230 = 0.0114             # cm^2 per gram of gas at 230.6 GHz
KAPPA_NU0 = 230.6e9
BETA_FIXED = 1.75
MU_H2 = 2.8                    # mean molecular weight per H2
CELL_ARCSEC = 0.05             # matched-grid pixel size


def einstein_a(jupper, freq_hz):
    """A_ul for a linear-rotor J -> J-1 transition, in s^-1."""
    mu2 = CS_DIPOLE ** 2 * jupper / (2.0 * jupper + 1.0)
    h = const.h.cgs.value
    c = const.c.cgs.value
    return 64.0 * np.pi ** 4 * freq_hz ** 3 / (3.0 * h * c ** 3) * mu2


def partition_function(tex):
    """Linear-rotor rotational partition function, high-T expansion."""
    return const.k_B.cgs.value * tex / (const.h.cgs.value * CS_B0) + 1.0 / 3.0


def column_upper(w_k_kms, freq_hz, aul):
    """N_u [cm^-2] from an integrated intensity in K km/s."""
    k = const.k_B.cgs.value
    h = const.h.cgs.value
    c = const.c.cgs.value
    w = w_k_kms * 1e5          # K cm/s
    return 8.0 * np.pi * k * freq_hz ** 2 * w / (h * c ** 3 * aul)


def load_cube(name):
    path = os.path.join(MATCHED, "%s_matched.fits" % name)
    with fits.open(path) as hdul:
        data = hdul[0].data.astype("float64")
        hdr = hdul[0].header
    vel = hdr["CRVAL3"] + (np.arange(hdr["NAXIS3"]) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"]
    order = np.argsort(vel)
    return data[order], vel[order], hdr


def rebin(vel, cube, target=BIN_KMS):
    dv = abs(np.median(np.diff(vel)))
    nb = max(1, int(round(target / dv)))
    n = vel.size // nb
    vb = vel[:n * nb].reshape(n, nb).mean(1)
    cb = cube[:n * nb].reshape(n, nb, cube.shape[1], cube.shape[2]).mean(1)
    return vb, cb, nb * dv


def gaussian_plus_baseline(v, amp, v0, sigma, base):
    return amp * np.exp(-0.5 * ((v - v0) / sigma) ** 2) + base


def matched_filter(vel, spec, v0, sigma, rms):
    """(W, sigma_W) in K km/s for a fixed Gaussian template of unit peak."""
    w = np.exp(-0.5 * ((vel - v0) / sigma) ** 2)
    sw2 = np.sum(w ** 2)
    if sw2 <= 0:
        return np.nan, np.nan
    amp = np.sum(w * spec) / sw2
    norm = sigma * np.sqrt(2.0 * np.pi)
    return amp * norm, rms / np.sqrt(sw2) * norm


def fit_line_cube(name, snr_threshold):
    """Per-pixel Gaussian fits.  Returns maps of the fit and its uncertainties."""
    cube, vel, hdr = load_cube(name)
    vel, cube, dv = rebin(vel, cube)
    ny, nx = cube.shape[1:]
    print("== %s: %d channels of %.1f km/s, %.0f to %.0f km/s"
          % (name, vel.size, dv, vel.min(), vel.max()))

    linefree = np.abs(vel - VSYS) > LINEFREE_KMS
    if linefree.sum() < 5:
        linefree = np.abs(vel - VSYS) > 350.0
        print("   only %d line-free channels; relaxed the window" % linefree.sum())
    rms = np.nanstd(cube[linefree], axis=0)

    maps = {k: np.full((ny, nx), np.nan) for k in
            ("amp", "v0", "sigma", "base", "eamp", "ev0", "esigma",
             "W", "eW", "snr", "peak")}

    for j in range(ny):
        for i in range(nx):
            spec = cube[:, j, i]
            if not np.isfinite(spec).all() or not np.isfinite(rms[j, i]) or rms[j, i] <= 0:
                continue
            base0 = np.median(spec[linefree])
            w, ew = matched_filter(vel, spec - base0, VSYS, SIGMA_GUESS, rms[j, i])
            maps["snr"][j, i] = w / ew if ew > 0 else np.nan
            if not np.isfinite(maps["snr"][j, i]) or maps["snr"][j, i] < snr_threshold:
                continue

            amp0 = max(w / (SIGMA_GUESS * np.sqrt(2 * np.pi)), 3 * rms[j, i])
            p0 = [amp0, VSYS, SIGMA_GUESS, base0]
            bounds = ([0.0, -250.0, SIG_MIN, base0 - 10 * rms[j, i]],
                      [np.inf, 350.0, SIG_MAX, base0 + 10 * rms[j, i]])
            try:
                popt, pcov = curve_fit(gaussian_plus_baseline, vel, spec, p0=p0,
                                       sigma=np.full(vel.size, rms[j, i]),
                                       bounds=bounds, maxfev=20000)
            except RuntimeError:
                continue
            perr = np.sqrt(np.diag(pcov))
            amp, v0, sigma, base = popt
            maps["amp"][j, i], maps["v0"][j, i] = amp, v0
            maps["sigma"][j, i], maps["base"][j, i] = sigma, base
            maps["eamp"][j, i], maps["ev0"][j, i] = perr[0], perr[1]
            maps["esigma"][j, i] = perr[2]
            norm = sigma * np.sqrt(2.0 * np.pi)
            maps["W"][j, i] = amp * norm
            # propagate amplitude and width, which dominate
            maps["eW"][j, i] = norm * np.hypot(perr[0], amp * perr[2] / sigma)
            maps["peak"][j, i] = amp

    ndet = np.isfinite(maps["W"]).sum()
    print("   %d of %d pixels fitted above %.1f sigma" % (ndet, ny * nx, snr_threshold))
    return maps, rms, hdr, (vel, cube)


def limit_cube(name, v0_map, sigma_map, nsigma=3.0):
    """Matched-filter W and its 1-sigma error per pixel, for a non-detection."""
    cube, vel, hdr = load_cube(name)
    vel, cube, dv = rebin(vel, cube)
    ny, nx = cube.shape[1:]
    print("== %s: %d channels of %.1f km/s, %.0f to %.0f km/s"
          % (name, vel.size, dv, vel.min(), vel.max()))

    linefree = np.abs(vel - VSYS) > LINEFREE_KMS
    if linefree.sum() < 5:
        linefree = np.abs(vel - VSYS) > 300.0
        print("   only %d line-free channels; relaxed the window to |v-vsys|>300"
              % linefree.sum())
    rms = np.nanstd(cube[linefree], axis=0)

    W = np.full((ny, nx), np.nan)
    eW = np.full((ny, nx), np.nan)
    for j in range(ny):
        for i in range(nx):
            v0 = v0_map[j, i] if np.isfinite(v0_map[j, i]) else VSYS
            sig = sigma_map[j, i] if np.isfinite(sigma_map[j, i]) else SIGMA_GUESS
            spec = cube[:, j, i]
            if not np.isfinite(spec).all() or not np.isfinite(rms[j, i]) or rms[j, i] <= 0:
                continue
            spec = spec - np.median(spec[linefree])
            W[j, i], eW[j, i] = matched_filter(vel, spec, v0, sig, rms[j, i])

    frac = np.nanmedian(np.abs(W / eW))
    print("   median |W|/sigma_W = %.2f -> treating as a non-detection" % frac)
    print("   band spans %.0f to %.0f km/s; the red half of a sigma=%.0f km/s line "
          "at v=%.0f is truncated" % (vel.min(), vel.max(), SIGMA_GUESS, VSYS))
    return W, eW, nsigma * eW


def rotation_diagram(lines, wmaps, ewmaps):
    """Exact two-point solution for T_ex and N(CS) per pixel."""
    (n1, m1), (n2, m2) = lines
    e1, e2 = m1["eupper"], m2["eupper"]
    g1, g2 = m1["gu"], m2["gu"]
    a1 = mol.einstein_a(m1["loga"])
    a2 = mol.einstein_a(m2["loga"])
    print("   A(%s) = %.4e s^-1,  A(%s) = %.4e s^-1" % (n1, a1, n2, a2))

    nu1 = column_upper(wmaps[n1], m1["restfreq"].to(u.Hz).value, a1) / g1
    nu2 = column_upper(wmaps[n2], m2["restfreq"].to(u.Hz).value, a2) / g2

    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = nu1 / nu2
        tex = (e2 - e1) / np.log(ratio)
        tex[~np.isfinite(tex)] = np.nan
        tex[tex <= 0] = np.nan
        ntot = nu1 * mol.partition_function(m1["species"], tex) * np.exp(e1 / tex)

        # uncertainty from the two integrated intensities
        rel1 = ewmaps[n1] / wmaps[n1]
        rel2 = ewmaps[n2] / wmaps[n2]
        rel_ratio = np.hypot(rel1, rel2)
        etex = tex ** 2 / (e2 - e1) * rel_ratio
        entot = ntot * np.hypot(rel1, (e1 / tex) * etex / tex)

    return dict(tex=tex, etex=etex, ntot=ntot, entot=entot,
                nu1=nu1, nu2=nu2, aul={n1: a1, n2: a2})


def predict_w(name, meta, tex, ntot):
    """W in K km/s predicted for a line by an LTE column and temperature."""
    aul = einstein_a(meta["jupper"], meta["restfreq"].to(u.Hz).value)
    gu = 2 * meta["jupper"] + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        nu = ntot * gu / partition_function(tex) * np.exp(-meta["eupper"] / tex)
        k = const.k_B.cgs.value
        h = const.h.cgs.value
        c = const.c.cgs.value
        freq = meta["restfreq"].to(u.Hz).value
        w = nu * h * c ** 3 * aul / (8.0 * np.pi * k * freq ** 2)
    return w / 1e5             # cm/s -> km/s


def fit_dust(snr_threshold=5.0):
    """Power-law index and modified-blackbody fit to the three continuum bands."""
    bands, freqs, maps, rmss = [], [], [], []
    for band in ("B3", "B7", "B9"):
        path = os.path.join(MATCHED, "cont_%s_matched.fits" % band)
        with fits.open(path) as hdul:
            data = hdul[0].data.astype("float64")
            hdr = hdul[0].header
        bands.append(band)
        freqs.append(hdr["RESTFRQ"])
        maps.append(data)
        # noise from an annulus outside the source rather than the frame
        # corners, which the reprojection can leave empty
        ny, nx = data.shape
        yy, xx = np.mgrid[:ny, :nx]
        rad = np.hypot(xx - nx / 2 + 0.5, yy - ny / 2 + 0.5) * CELL_ARCSEC
        ring = data[(rad > 1.4) & np.isfinite(data)]
        rmss.append(np.median(np.abs(ring - np.median(ring))) * 1.4826)
        print("   %s  %.1f GHz  rms %.4f mJy/beam  peak %.3f mJy/beam"
              % (band, freqs[-1] / 1e9, rmss[-1] * 1e3, np.nanmax(data) * 1e3))

    freqs = np.array(freqs)
    cube = np.array(maps)
    rms = np.array(rmss)
    # ALMA absolute flux calibration: 5% in Band 3, 10% in Band 7, 20% in
    # Band 9.  These dominate the error budget on a bright source and must be
    # in the fit, or the chi2 is meaningless.
    CALFRAC = np.array([0.05, 0.10, 0.20])
    ny, nx = cube.shape[1:]

    detected = np.all(cube > snr_threshold * rms[:, None, None], axis=0)
    print("   %d of %d pixels above %.0f sigma in all three bands"
          % (detected.sum(), ny * nx, snr_threshold))

    alpha = np.full((ny, nx), np.nan)
    alpha_lo = np.full((ny, nx), np.nan)      # 92.7 -> 337 GHz
    alpha_hi = np.full((ny, nx), np.nan)      # 337 -> 641 GHz
    ealpha = np.full((ny, nx), np.nan)
    tdust = np.full((ny, nx), np.nan)
    ncol = np.full((ny, nx), np.nan)
    chi2 = np.full((ny, nx), np.nan)

    logf = np.log(freqs)
    # must be the beam the matched maps actually have; hard-coding 0.20"
    # after the target beam was raised to 0.25" inflated N(H2) by ~56%
    beam_sr = float(mmc.TARGET_BEAM.sr.value)

    def modified_blackbody(nu, tdust_k, logn):
        h = const.h.cgs.value
        k = const.k_B.cgs.value
        c = const.c.cgs.value
        bnu = 2 * h * nu ** 3 / c ** 2 / (np.exp(h * nu / (k * tdust_k)) - 1.0)
        kappa = KAPPA_230 * (nu / KAPPA_NU0) ** BETA_FIXED
        tau = kappa * 10.0 ** logn * MU_H2 * const.m_p.cgs.value
        return bnu * (1.0 - np.exp(-tau)) * beam_sr * 1e23     # Jy/beam

    for j in range(ny):
        for i in range(nx):
            if not detected[j, i]:
                continue
            s = cube[:, j, i]
            es = np.hypot(rms, CALFRAC * s)
            w = np.polyfit(logf, np.log(s), 1, w=s / es)
            alpha[j, i] = w[0]
            alpha_lo[j, i] = np.log(s[1] / s[0]) / (logf[1] - logf[0])
            alpha_hi[j, i] = np.log(s[2] / s[1]) / (logf[2] - logf[1])
            resid = np.log(s) - np.polyval(w, logf)
            ealpha[j, i] = np.sqrt(np.sum((resid * s / es) ** 2) / max(1, len(s) - 2)) \
                / np.sqrt(np.sum((logf - logf.mean()) ** 2))
            try:
                popt, _ = curve_fit(modified_blackbody, freqs, s, p0=[50.0, 23.0],
                                    sigma=es, bounds=([2.7, 18.0], [500.0, 27.0]),
                                    maxfev=20000)
                tdust[j, i], ncol[j, i] = popt[0], 10.0 ** popt[1]
                chi2[j, i] = np.sum(((s - modified_blackbody(freqs, *popt)) / es) ** 2)
            except RuntimeError:
                continue

    return dict(bands=bands, freqs=freqs, cube=cube, rms=rms, detected=detected,
                alpha=alpha, ealpha=ealpha, alpha_lo=alpha_lo, alpha_hi=alpha_hi,
                tdust=tdust, ncol=ncol, chi2=chi2)



def physical_from_rj(j_rj, freq_hz):
    """Invert J(T) to a physical temperature.

    astropy's brightness_temperature equivalency returns the Rayleigh-Jeans
    equivalent J(T) = (h nu / k) / (exp(h nu / k T) - 1), not T.  At 641 GHz
    h nu / k = 30.8 K, so the two differ by a factor of three and treating one
    as the other understates the dust temperature floor badly.
    """
    x = const.h.cgs.value * freq_hz / const.k_B.cgs.value
    return x / np.log1p(x / j_rj)


def rayleigh_jeans(tex, freq_hz):
    """J(T) = (h nu / k) / (exp(h nu / k T) - 1), the RJ-equivalent temperature."""
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    x = h * freq_hz / (k * tex)
    return (h * freq_hz / k) / (np.expm1(x))


def peak_tau(ntot, tex, meta, sigma_kms):
    """Line-centre optical depth of a Gaussian in LTE."""
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    c = const.c.cgs.value
    freq = meta["restfreq"].to(u.Hz).value
    aul = einstein_a(meta["jupper"], freq)
    gu = 2 * meta["jupper"] + 1
    nu_col = ntot * gu / partition_function(tex) * np.exp(-meta["eupper"] / tex)
    tau_dv = (c ** 3 / (8 * np.pi * freq ** 3)) * aul * nu_col * np.expm1(h * freq / (k * tex))
    return tau_dv / (sigma_kms * 1e5 * np.sqrt(2 * np.pi))


def model_peak_tb(ntot, tex, meta, sigma_kms, tbg=2.7255):
    freq = meta["restfreq"].to(u.Hz).value
    tau = peak_tau(ntot, tex, meta, sigma_kms)
    return (rayleigh_jeans(tex, freq) - rayleigh_jeans(tbg, freq)) * (1.0 - np.exp(-tau)), tau


def column_from_tau(tau, tex, meta, sigma_kms):
    """Invert peak_tau, which is linear in the column."""
    return tau / peak_tau(1.0, tex, meta, sigma_kms)


def lte_with_opacity(fits21, fits76, rot):
    """Solve for T_ex and N(CS) from the two peak brightnesses, keeping tau.

    The optically thin rotation diagram is not valid here: CS 2-1 reaches a peak
    brightness close to the maximum its own excitation temperature allows, which
    is the signature of tau of order unity.  This solves the same two
    observations without the thin approximation, using each line's own fitted
    width, and returns the optical depths so the size of the effect is visible.

    Rather than a two-dimensional root find, which is badly conditioned here,
    this nests two one-dimensional ones.  For a trial T_ex the CS 2-1 brightness
    fixes tau(2-1), which fixes the column, since tau is linear in it; the CS 7-6
    brightness that column predicts is then compared with the observed one, and
    T_ex is bisected on that residual.  T_ex has a hard lower bound: below it the
    line cannot reach the observed brightness at any optical depth.
    """
    from scipy.optimize import brentq

    m21, m76 = mmc.LINES["CS21"], mmc.LINES["CS76"]
    f21 = m21["restfreq"].to(u.Hz).value
    shape = fits21["peak"].shape
    out = {k: np.full(shape, np.nan) for k in
           ("tex", "ntot", "tau21", "tau76", "tb76_lte_min", "subthermal")}

    def residual(tex, tb21, tb76, s21, s76):
        available = rayleigh_jeans(tex, f21) - rayleigh_jeans(2.7255, f21)
        if available <= tb21:
            return np.nan
        tau21 = -np.log1p(-tb21 / available)
        ntot = column_from_tau(tau21, tex, m21, s21)
        model76, _ = model_peak_tb(ntot, tex, m76, s76)
        return model76 - tb76

    solved = 0
    for j in range(shape[0]):
        for i in range(shape[1]):
            tb21, tb76 = fits21["peak"][j, i], fits76["peak"][j, i]
            s21, s76 = fits21["sigma"][j, i], fits76["sigma"][j, i]
            if not np.all(np.isfinite([tb21, tb76, s21, s76])) or tb21 <= 0 or tb76 <= 0:
                continue

            # smallest T_ex whose CS 2-1 brightness can reach the observation
            tmin = brentq(lambda t: (rayleigh_jeans(t, f21)
                                     - rayleigh_jeans(2.7255, f21) - tb21),
                          2.8, 5000.0) if (rayleigh_jeans(5000.0, f21)
                                           - rayleigh_jeans(2.7255, f21)) > tb21 else None
            if tmin is None:
                continue

            grid = np.geomspace(tmin * 1.0005, 1000.0, 200)
            vals = np.array([residual(t, tb21, tb76, s21, s76) for t in grid])
            ok = np.isfinite(vals)
            if ok.sum() < 2:
                continue
            g, v = grid[ok], vals[ok]

            # The weakest CS 7-6 an LTE slab can produce while still matching the
            # observed CS 2-1.  If the observation falls below it, no single
            # excitation temperature reproduces both lines at unit filling
            # factor, and the ratio says by how much.
            out["tb76_lte_min"][j, i] = (v + tb76).min()
            out["subthermal"][j, i] = tb76 / (v + tb76).min()

            sign_change = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
            if sign_change.size == 0:
                continue
            a, b = g[sign_change[0]], g[sign_change[0] + 1]
            try:
                tex = brentq(residual, a, b, args=(tb21, tb76, s21, s76))
            except (ValueError, RuntimeError):
                continue

            available = rayleigh_jeans(tex, f21) - rayleigh_jeans(2.7255, f21)
            tau21 = -np.log1p(-tb21 / available)
            ntot = column_from_tau(tau21, tex, m21, s21)
            out["tex"][j, i], out["ntot"][j, i] = tex, ntot
            out["tau21"][j, i] = tau21
            out["tau76"][j, i] = peak_tau(ntot, tex, m76, s76)
            solved += 1

    sub = out["subthermal"]
    have = np.isfinite(sub)
    print("   solved %d pixels including optical depth" % solved)
    if have.sum():
        below = (sub[have] < 1.0).sum()
        print("   observed CS 7-6 falls below the weakest LTE prediction consistent "
              "with CS 2-1 in %d of %d pixels" % (below, have.sum()))
        print("   median observed / minimum-LTE CS 7-6 brightness = %.2f"
              % np.nanmedian(sub[have]))
    return out


def region_table(fits21, fits76, rot, thick, lim1312, dust, snr_map, threshold):
    """Aggregate results over each connected region of adequate signal to noise."""
    from scipy import ndimage

    mask = np.isfinite(rot["tex"])
    labels, nlab = ndimage.label(mask)
    rows = []
    for lab in range(1, nlab + 1):
        sel = labels == lab
        if sel.sum() < 4:
            continue
        row = dict(region=lab, npix=int(sel.sum()),
                   area_arcsec2=float(sel.sum() * CELL_ARCSEC ** 2))
        for key, arr in [("W21", fits21["W"]), ("W76", fits76["W"]),
                         ("sigma21", fits21["sigma"]), ("sigma76", fits76["sigma"]),
                         ("v21", fits21["v0"]), ("v76", fits76["v0"]),
                         ("Tex_thin", rot["tex"]), ("N_thin", rot["ntot"]),
                         ("Tex_tau", thick["tex"]), ("N_tau", thick["ntot"]),
                         ("tau21", thick["tau21"]), ("tau76", thick["tau76"]),
                         ("W1312_lim", lim1312),
                         ("alpha", dust["alpha"]), ("Tdust", dust["tdust"]),
                         ("NH2", dust["ncol"])]:
            vals = arr[sel]
            vals = vals[np.isfinite(vals)]
            row[key] = float(np.median(vals)) if vals.size else np.nan
        rows.append(row)
    return rows



# ---------------------------------------------------------------------------
# multi-species LTE, pixel by pixel
# ---------------------------------------------------------------------------

def matched_path(key):
    return os.path.join(MATCHED, "%s_matched.fits" % key)


def fit_all_lines(snr_threshold):
    """Per-pixel Gaussian fits for every line that has a matched cube."""
    out = {}
    for key, meta in mmc.LINES.items():
        if not os.path.exists(matched_path(key)):
            print("   %s: no matched cube, skipping" % key)
            continue
        if meta["role"] != "fit":
            continue
        maps, rms, hdr, _ = fit_line_cube(key, snr_threshold)
        maps["meta"] = meta
        maps["rms"] = rms
        out[key] = maps
    return out


def reference_kinematics(fitmaps):
    """Velocity and width to use where a line is undetected.

    SO 3(2)-2(1) is the brightest line in the source by a wide margin, so its
    per-pixel centroid and width define the profile that every upper limit is
    integrated over.  Pixels it does not cover fall back to the global values.
    """
    for key in ("SO32", "CS21", "SO2211"):
        if key in fitmaps and np.isfinite(fitmaps[key]["v0"]).any():
            v0 = np.array(fitmaps[key]["v0"])
            sig = np.array(fitmaps[key]["sigma"])
            print("   kinematic reference: %s (%d pixels)"
                  % (key, np.isfinite(v0).sum()))
            v0[~np.isfinite(v0)] = VSYS
            sig[~np.isfinite(sig)] = SIGMA_GUESS
            return v0, sig
    raise RuntimeError("no line available to define the line profile")


def continuum_tb_maps():
    """Continuum brightness temperature at the matched beam, per band.

    The line radiative transfer needs the continuum the line is seen against.
    The three continuum images are interpolated in log(nu) to each line
    frequency; outside the measured range the nearest band is used.
    """
    from astropy import units as u
    bands = {}
    for band in ("B3", "B7", "B9"):
        path = os.path.join(MATCHED, "cont_%s_matched.fits" % band)
        if not os.path.exists(path):
            continue
        data = fits.getdata(path).astype("float64")
        hdr = fits.getheader(path)
        freq = hdr["RESTFRQ"] * u.Hz
        beam = radio_beam_from(hdr)
        tb = (data * u.Jy / u.beam).to(
            u.K, u.brightness_temperature(freq, beam)).value
        bands[float(freq.to(u.GHz).value)] = tb
    return bands


def radio_beam_from(hdr):
    import radio_beam
    return radio_beam.Beam.from_fits_header(hdr)


def continuum_at(bands, freq_ghz):
    """Continuum T_B map interpolated to one frequency."""
    if not bands:
        return None
    freqs = np.array(sorted(bands))
    stack = np.array([bands[f] for f in freqs])
    lf = np.log(freqs)
    x = np.log(freq_ghz)
    if x <= lf[0]:
        return stack[0]
    if x >= lf[-1]:
        return stack[-1]
    i = np.searchsorted(lf, x) - 1
    w = (x - lf[i]) / (lf[i + 1] - lf[i])
    return (1 - w) * stack[i] + w * stack[i + 1]


def multispecies_lte(fitmaps, species=("CS", "SO", "SO2", "34SO"), min_lines=3):
    """One excitation temperature and one column per species, per pixel.

    The single-species CS diagram had two measurements and two unknowns, so it
    could not be tested.  Fitting CS, SO and SO2 together against a shared
    excitation temperature gives up to nine constraints on four parameters, and
    the residuals then say whether one temperature describes the source.
    Optical depth is kept, since CS 2-1 is thick.
    """
    from scipy.optimize import least_squares

    keys = [k for k, m in fitmaps.items() if m["meta"]["species"] in species]
    if not keys:
        raise RuntimeError("no fittable lines present")
    shape = fitmaps[keys[0]]["amp"].shape
    print("   using %d lines: %s" % (len(keys), ", ".join(sorted(keys))))

    # Absolute flux calibration, by band.  These belong in the line error
    # budget for the same reason they belong in the dust fit: on a bright line
    # they dominate the formal fit error, and a chi2 built from the fit error
    # alone rejects models for reasons that are not physical.
    CALFRAC = {"B3": 0.05, "B7": 0.10, "B9": 0.20}

    # Empirical error calibration for the *detected* lines.  The formal
    # curve_fit errors use the per-channel rms and miss baseline structure from
    # resolved-out extended emission, exactly as they do for the upper limits,
    # and an earlier version of this analysis calibrated the limits and left the
    # detections on formal errors.  That inflates chi2 by the square of the
    # ratio.  The same off-source matched-filter scatter is used here.
    wscale = {}
    for k in sorted(keys):
        wscale[k] = empirical_limit_scale(k, None, None)
        print("      %-11s formal errors understate the scatter by %.2fx"
              % (k, wscale[k]))

    cont_bands = continuum_tb_maps()
    cont = {k: continuum_at(cont_bands, mmc.LINES[k]["freq"]) for k in keys}
    for k in sorted(keys):
        c = cont[k]
        # quote the peak, not the map median: the cutout is mostly blank sky, so
        # a median over it reads as zero even where the continuum is 2.5 K on
        # the source and matters to the radiative transfer
        print("      %-11s nu=%7.2f GHz  continuum T_B = %.2f K on source "
              "(map median %.2f K)"
              % (k, mmc.LINES[k]["freq"],
                 np.nanmax(c) if c is not None else np.nan,
                 np.nanmedian(c) if c is not None else np.nan))

    out = {k: np.full(shape, np.nan) for k in
           ("tex", "etex", "chi2", "nlines", "redchi2", "sigma")}
    out["wscale"] = wscale
    out["chi2_by_line"] = {k: 0.0 for k in keys}
    for sp in species:
        out["N_" + sp] = np.full(shape, np.nan)
        out["eN_" + sp] = np.full(shape, np.nan)
        out["tau_" + sp] = np.full(shape, np.nan)

    order = list(species)
    solved = 0
    for j in range(shape[0]):
        for i in range(shape[1]):
            obs = []
            for key in keys:
                m = fitmaps[key]
                w, ew, sig = m["W"][j, i], m["eW"][j, i], m["sigma"][j, i]
                if not np.all(np.isfinite([w, ew, sig])) or w <= 0 or ew <= 0:
                    continue
                # A width railed against a fit bound makes W = A sigma sqrt(2pi)
                # unreliable, not merely the width: with a 20 km/s lower bound
                # 57% of the SO 8-7 fits rail there.  Drop those pixels for that line,
                # and those narrower than LTE_SIG_MIN (see its definition).
                if sig <= max(SIG_MIN * 1.05, LTE_SIG_MIN) or sig >= SIG_MAX * 0.958:
                    continue
                c = cont[key]
                tc = float(c[j, i]) if c is not None and np.isfinite(c[j, i]) else 0.0
                cal = CALFRAC.get(mmc.LINES[key]["band"], 0.10)
                ew = float(np.hypot(ew * wscale.get(key, 1.0), cal * w))
                obs.append((mmc.LINES[key], w, ew, sig, tc))
            if len(obs) < min_lines:
                continue
            present = {o[0]["species"] for o in obs}
            if len(present) < 2:
                continue

            # One slab cannot give each line its own width, yet the per-line
            # fitted sigma ranges over 20-75 km/s, and tau goes as 1/sigma, so
            # letting each line keep its own width propagates straight into the
            # columns.  Use one width per pixel: the error-weighted mean over
            # the detected lines, excluding any that railed against a fit bound.
            widths = [sig for _, _, _, sig, _ in obs]
            sig_common = float(np.median(widths)) if widths else SIGMA_GUESS

            # Fit the integrated intensity, not the peak.  The model carries one
            # width per pixel; comparing it against amplitudes that each line's
            # own Gaussian fit returned at its own width is not self-consistent,
            # and it was masking misfit -- a line whose width railed low enters
            # with a peak several times too high for the model's width.  W is
            # the quantity the matched filter preserves and is width-independent.
            norm = sig_common * np.sqrt(2.0 * np.pi)

            def residual(p):
                tex = 10.0 ** p[0]
                cols = {sp: 10.0 ** p[1 + n] for n, sp in enumerate(order)}
                res = []
                for line, w, ew, sig, tc in obs:
                    peak, _ = mol.model_peak_tb(line, cols[line["species"]], tex,
                                                sig_common, tcont=tc)
                    res.append((peak * norm - w) / ew)
                return np.array(res)

            p0 = [np.log10(20.0)] + [np.log10(1e15)] * len(order)
            lo = [np.log10(2.8)] + [10.0] * len(order)
            hi = [np.log10(500.0)] + [20.0] * len(order)
            try:
                sol = least_squares(residual, p0, bounds=(lo, hi), max_nfev=4000)
            except ValueError:
                continue
            if not sol.success:
                continue

            ndof = len(obs) - 1 - len(present)
            if ndof < 1:
                # an exactly- or under-determined pixel has no residual to
                # interpret; record the solution but not a reduced chi2
                ndof = None
            out["tex"][j, i] = 10.0 ** sol.x[0]
            out["chi2"][j, i] = float(np.sum(sol.fun ** 2))
            out["redchi2"][j, i] = (out["chi2"][j, i] / ndof
                                    if ndof is not None else np.nan)
            out["nlines"][j, i] = len(obs)
            out["sigma"][j, i] = sig_common
            if ndof is not None:
                for (line, _, _, _, _), rr_ in zip(obs, sol.fun):
                    for k in keys:
                        if mmc.LINES[k] is line:
                            out["chi2_by_line"][k] += float(rr_ ** 2)
                            break
            # parameter errors from the Jacobian
            try:
                cov = np.linalg.inv(sol.jac.T @ sol.jac)
                perr = np.sqrt(np.clip(np.diag(cov), 0, None))
            except np.linalg.LinAlgError:
                perr = np.full(len(sol.x), np.nan)
            out["etex"][j, i] = out["tex"][j, i] * np.log(10) * perr[0]
            for n, sp in enumerate(order):
                if sp not in present:
                    continue
                col = 10.0 ** sol.x[1 + n]
                out["N_" + sp][j, i] = col
                out["eN_" + sp][j, i] = col * np.log(10) * perr[1 + n]
                same = [o for o in obs if o[0]["species"] == sp]
                line = min(same, key=lambda o: o[0]["eupper"])[0]
                out["tau_" + sp][j, i] = mol.peak_tau(line, col, out["tex"][j, i],
                                                      sig_common)
            solved += 1

    print("   solved %d pixels" % solved)
    return out


def empirical_limit_scale(key, v0_map, sigma_map, nsamp=24):
    """Ratio of the true matched-filter scatter to the formal error.

    The formal error uses the per-channel rms, which misses baseline structure
    from resolved-out extended emission.  Measuring the same matched filter at
    source-free positions gives the scatter that actually applies.  The returned
    factor multiplies the formal limits.
    """
    cube, vel, hdr = load_cube(key)
    vel, cube, _ = rebin(vel, cube)
    ny, nx = cube.shape[1:]
    linefree = np.abs(vel - VSYS) > LINEFREE_KMS
    if linefree.sum() < 5:
        linefree = np.abs(vel - VSYS) > 300.0
    rms = np.nanstd(cube[linefree], axis=0)

    cy, cx = ny / 2.0, nx / 2.0
    vals, formal = [], []
    for k in range(nsamp):
        ang = 2 * np.pi * k / nsamp
        for rr in (24.0, 30.0):
            j = int(cy + rr * np.sin(ang))
            i = int(cx + rr * np.cos(ang))
            if not (0 <= j < ny and 0 <= i < nx):
                continue
            spec = cube[:, j, i]
            if not np.isfinite(spec).all() or not np.isfinite(rms[j, i]) or rms[j, i] <= 0:
                continue
            spec = spec - np.median(spec[linefree])
            w, ew = matched_filter(vel, spec, VSYS, SIGMA_GUESS, rms[j, i])
            if np.isfinite(w) and np.isfinite(ew) and ew > 0:
                vals.append(w)
                formal.append(ew)
    if len(vals) < 8:
        return 1.0
    return float(max(1.0, np.std(vals) / np.median(formal)))


def hydrogen_limits(v0_map, sigma_map, tex_map, nsigma=3.0):
    """Column upper limits for the undetected species, at the fitted T_ex.

    Each limit is a matched filter over the line profile the detected lines
    show at that pixel, converted to a column in the optically thin limit,
    which is the right limit to use for a non-detection.
    """
    results = {}
    for key, meta in mmc.LINES.items():
        if meta["role"] != "limit" or not os.path.exists(matched_path(key)):
            continue
        print("== %s (%s %s)" % (key, meta["species"], meta["transition"]))
        W, eW, lim = limit_cube(key, v0_map, sigma_map, nsigma=nsigma)
        scale = empirical_limit_scale(key, v0_map, sigma_map)
        if scale > 1.01:
            print("   formal errors understate the scatter by %.2fx; limits scaled"
                  % scale)
        eW = eW * scale
        lim = lim * scale
        with np.errstate(invalid="ignore", divide="ignore"):
            ncol = mol.column_from_w_thin(meta, lim, tex_map)
        results[key] = dict(meta=meta, W=W, eW=eW, limit_W=lim, limit_N=ncol,
                            snr=W / eW)
    return results


def write_map(name, data, hdr, bunit, comment=""):
    out = os.path.join(OUTDIR, name)
    h = WCS(hdr).celestial.to_header()
    h["BUNIT"] = bunit
    h["BMAJ"] = hdr["BMAJ"]
    h["BMIN"] = hdr["BMIN"]
    h["BPA"] = 0.0
    if comment:
        h["COMMENT"] = comment
    fits.PrimaryHDU(np.asarray(data, dtype="float32"), h).writeto(out, overwrite=True)
    return out


def main():
    global SIG_MIN, LTE_SIG_MIN, OUTDIR, FIGDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=5.0,
                    help="matched-filter S/N required to fit a pixel")
    ap.add_argument("--sigma-min", type=float, default=SIG_MIN,
                    help="lower bound on the fitted Gaussian sigma, km/s (default %(default)s)")
    ap.add_argument("--lte-sigma-min", type=float, default=LTE_SIG_MIN,
                    help="per-pixel fits narrower than this (km/s) are left out of the LTE fit "
                         "(default %(default)s)")
    ap.add_argument("--outdir", default=None,
                    help="write maps, tables and figures here instead of work/cs_analysis "
                         "and png_figures (for comparison runs)")
    args = ap.parse_args()
    SIG_MIN = args.sigma_min
    LTE_SIG_MIN = args.lte_sigma_min
    if args.outdir:
        OUTDIR = FIGDIR = os.path.abspath(args.outdir)
    print("sigma bounds %.1f-%.0f km/s, LTE uses sigma > %.1f km/s; output to %s"
          % (SIG_MIN, SIG_MAX, LTE_SIG_MIN, OUTDIR))

    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)

    print("=== per-pixel Gaussian fits, all detected lines")
    fitmaps = fit_all_lines(args.snr)
    if not fitmaps:
        raise RuntimeError("no lines fitted; run make_matched_cubes.py first")
    hdr = fits.getheader(matched_path(sorted(fitmaps)[0]))

    print("\n=== line profile used for the upper limits")
    v0_map, sigma_map = reference_kinematics(fitmaps)

    print("\n=== multi-species LTE fit")
    lte = multispecies_lte(fitmaps)

    print("\n=== the CS-only two-point diagram, for comparison")
    rot = None
    if "CS21" in fitmaps and "CS76" in fitmaps:
        rot = rotation_diagram(
            [("CS21", mmc.LINES["CS21"]), ("CS76", mmc.LINES["CS76"])],
            {"CS21": fitmaps["CS21"]["W"], "CS76": fitmaps["CS76"]["W"]},
            {"CS21": fitmaps["CS21"]["eW"], "CS76": fitmaps["CS76"]["eW"]})

    print("\n=== upper limits on the undetected species")
    tex_for_limits = np.where(np.isfinite(lte["tex"]), lte["tex"],
                              np.nanmedian(lte["tex"]))
    limits = hydrogen_limits(v0_map, sigma_map, tex_for_limits)

    print("\n=== dust SED")
    dust = fit_dust()

    print("\n=== writing maps to %s" % OUTDIR)
    products = []
    for key, m in fitmaps.items():
        products += [("%s_W.fits" % key, m["W"], "K km/s", "integrated intensity"),
                     ("%s_eW.fits" % key, m["eW"], "K km/s", ""),
                     ("%s_peak.fits" % key, m["peak"], "K", "Gaussian peak"),
                     ("%s_vcen.fits" % key, m["v0"], "km/s", ""),
                     ("%s_sigma.fits" % key, m["sigma"], "km/s", "")]
    products += [("LTE_Tex.fits", lte["tex"], "K", "multi-species LTE"),
                 ("LTE_eTex.fits", lte["etex"], "K", ""),
                 ("LTE_redchi2.fits", lte["redchi2"], "", "reduced chi2"),
                 ("LTE_nlines.fits", lte["nlines"], "", "lines used per pixel")]
    for sp in ("CS", "SO", "SO2", "34SO"):
        products += [("LTE_N_%s.fits" % sp, lte["N_" + sp], "cm-2", ""),
                     ("LTE_eN_%s.fits" % sp, lte["eN_" + sp], "cm-2", ""),
                     ("LTE_tau_%s.fits" % sp, lte["tau_" + sp], "", "lowest line")]
    for key, r in limits.items():
        products += [("%s_limitW.fits" % key, r["limit_W"], "K km/s", "3 sigma"),
                     ("%s_limitN.fits" % key, r["limit_N"], "cm-2", "3 sigma")]
    products += [("dust_alpha.fits", dust["alpha"], "", "S ~ nu^alpha"),
                 ("dust_alpha_92_337.fits", dust["alpha_lo"], "", ""),
                 ("dust_alpha_337_641.fits", dust["alpha_hi"], "", ""),
                 ("dust_Tdust.fits", dust["tdust"], "K", "beta=%.2f" % BETA_FIXED),
                 ("dust_NH2.fits", dust["ncol"], "cm-2", ""),
                 ("dust_chi2.fits", dust["chi2"], "", "1 dof")]
    if rot is not None:
        products += [("CS_Tex_twopoint.fits", rot["tex"], "K", "CS only"),
                     ("CS_Ntot_twopoint.fits", rot["ntot"], "cm-2", "CS only, thin")]
    for name, data, bunit, comment in products:
        write_map(name, data, hdr, bunit, comment)
    print("   %d maps" % len(products))

    integrated = integrated_analysis(fitmaps, lte, limits, dust)
    summarise(fitmaps, lte, rot, limits, dust, integrated, hdr)
    make_figures(fitmaps, lte, rot, limits, dust, hdr)


def integrated_analysis(fitmaps, lte, limits, dust):
    """Median values over the pixels where the LTE fit converged.

    These are the numbers quoted in the write-up: per-pixel maps are noisy,
    and the median over the fitted region is the more stable statement.
    """
    good = np.isfinite(lte["tex"])
    if good.sum() == 0:
        return {}
    out = dict(npix=int(good.sum()),
               area=float(good.sum() * CELL_ARCSEC ** 2),
               tex=float(np.nanmedian(lte["tex"][good])),
               tex_lo=float(np.nanpercentile(lte["tex"][good], 16)),
               tex_hi=float(np.nanpercentile(lte["tex"][good], 84)),
               redchi2=float(np.nanmedian(lte["redchi2"][good])))
    for sp in ("CS", "SO", "SO2", "34SO"):
        vals = lte["N_" + sp][good]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out["N_" + sp] = float(np.median(vals))
            out["tau_" + sp] = float(np.nanmedian(lte["tau_" + sp][good]))
    nh2 = dust["ncol"][good & np.isfinite(dust["ncol"])]
    if nh2.size:
        out["NH2"] = float(np.median(nh2))
    for key, r in limits.items():
        vals = r["limit_N"][good]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out["lim_" + key] = float(np.median(vals))
    return out


def summarise(fitmaps, lte, rot, limits, dust, integrated, hdr):
    lines_out = []

    def emit(text):
        print(text)
        lines_out.append(text)

    emit("=== detected lines, over the pixels where each was fitted")
    emit("   %-11s %-6s %-19s %6s %8s %9s %8s %7s"
         % ("key", "sp", "transition", "E_u", "npix", "W", "peak T_B", "sigma"))
    for key in sorted(fitmaps, key=lambda k: mmc.LINES[k]["eupper"]):
        m = fitmaps[key]
        meta = m["meta"]
        ok = np.isfinite(m["W"])
        if ok.sum() == 0:
            continue
        emit("   %-11s %-6s %-19s %6.1f %8d %9.1f %8.2f %7.1f"
             % (key, meta["species"], meta["transition"], meta["eupper"],
                ok.sum(), np.nanmedian(m["W"][ok]), np.nanmedian(m["peak"][ok]),
                np.nanmedian(m["sigma"][ok])))

    good = np.isfinite(lte["tex"])
    emit("")
    emit("=== multi-species LTE over %d pixels (%.3f arcsec^2)"
         % (good.sum(), good.sum() * CELL_ARCSEC ** 2))
    if good.sum():
        emit("   T_ex           %.1f K  [16-84%%: %.1f to %.1f]"
             % (integrated["tex"], integrated["tex_lo"], integrated["tex_hi"]))
        emit("   reduced chi2   %.2f  (median over pixels; %.0f lines per pixel)"
             % (integrated["redchi2"], np.nanmedian(lte["nlines"][good])))
        for sp in ("CS", "SO", "SO2", "34SO"):
            if "N_" + sp in integrated:
                emit("   N(%-3s)         %.2e cm^-2   tau(lowest line) %.2f"
                     % (sp, integrated["N_" + sp], integrated["tau_" + sp]))
        wsc = lte.get("wscale") or {}
        if wsc:
            emit("   empirical error calibration and the threshold it implies:")
            for k in sorted(wsc):
                emit("      %-11s formal errors x%.2f  ->  a nominal 5 sigma "
                     "cut is really %.1f sigma" % (k, wsc[k], 5.0 / wsc[k]))
        cbl = lte.get("chi2_by_line") or {}
        tot = sum(cbl.values())
        if tot > 0:
            emit("   chi2 by line, over pixels with a defined reduced chi2:")
            byband = {}
            for k, v in sorted(cbl.items(), key=lambda t: -t[1]):
                if v > 0:
                    emit("      %-11s %5.1f%%" % (k, 100.0 * v / tot))
                b = mmc.LINES[k]["band"]
                byband[b] = byband.get(b, 0.0) + v
            emit("      by band: " + ", ".join(
                "%s %.0f%%" % (b, 100.0 * v / tot)
                for b, v in sorted(byband.items())))
        if integrated["redchi2"] > 3:
            emit("   the reduced chi2 says one excitation temperature does not "
                 "describe all three species at once")
        # In an optically thick pixel N and tau are degenerate: the model can
        # raise both without changing the emergent brightness much, so a few
        # pixels run away to tau >> 1.  Report how many, and whether the
        # medians depend on them.
        tau = lte.get("tau_SO")
        if tau is not None:
            runaway = good & np.isfinite(tau) & (tau > 5.0)
            emit("   tau(SO) > 5 in %d of %d fitted pixels (%.1f%%)"
                 % (runaway.sum(), good.sum(),
                    100.0 * runaway.sum() / max(1, good.sum())))
            keep = good & ~runaway
            if keep.sum() > 10:
                emit("   excluding them:  T_ex %.1f K, N(CS) %.2e, N(SO) %.2e"
                     % (np.nanmedian(lte["tex"][keep]),
                        np.nanmedian(lte["N_CS"][keep]),
                        np.nanmedian(lte["N_SO"][keep])))

    both = good.copy()
    for sp in ("CS", "SO", "SO2", "34SO"):
        if "N_" + sp in lte:
            both &= np.isfinite(lte["N_" + sp])
    if both.sum() > 10:
        emit("")
        emit("=== columns over the %d pixels where all four species are defined"
             % both.sum())
        emit("   (the values above are medians over each species' own mask, "
             "which are different pixel sets)")
        for sp in ("CS", "SO", "SO2", "34SO"):
            if "N_" + sp in lte:
                emit("   N(%-4s) %.2e cm^-2"
                     % (sp, np.nanmedian(lte["N_" + sp][both])))
        if "N_SO" in lte and "N_34SO" in lte:
            emit("   N(SO)/N(34SO) = %.1f on the matched footprint"
                 % (np.nanmedian(lte["N_SO"][both]) /
                    np.nanmedian(lte["N_34SO"][both])))

    emit("")
    emit("=== emitting area per line")
    for key in sorted(fitmaps, key=lambda k: mmc.LINES[k]["eupper"]):
        m = fitmaps[key]
        ok = np.isfinite(m["W"])
        if ok.sum() == 0:
            continue
        strict = ok & np.isfinite(m["eW"]) & (m["W"] > 5 * m["eW"])
        emit("   %-11s E_u %5.1f K   fit mask %.3f arcsec^2   W/eW>5 %.3f arcsec^2"
             % (key, mmc.LINES[key]["eupper"], ok.sum() * CELL_ARCSEC ** 2,
                strict.sum() * CELL_ARCSEC ** 2))

    if rot is not None:
        two = np.isfinite(rot["tex"])
        if two.sum():
            emit("")
            emit("=== CS-only two-point diagram, for comparison")
            emit("   T_rot %.1f K, N(CS) %.2e cm^-2 over %d pixels"
                 % (np.nanmedian(rot["tex"][two]), np.nanmedian(rot["ntot"][two]),
                    two.sum()))

    emit("")
    emit("=== upper limits on the undetected species (3 sigma, at the fitted T_ex)")
    emit("   %-11s %-7s %-19s %6s %8s %11s %11s %9s"
         % ("key", "species", "transition", "E_u", "S/N", "W limit", "N limit",
            "N/N(CS)"))
    ncs = integrated.get("N_CS", np.nan)
    for key in sorted(limits, key=lambda k: limits[k]["meta"]["species"]):
        r = limits[key]
        meta = r["meta"]
        nlim = integrated.get("lim_" + key, np.nan)
        snr = np.nanmedian(r["snr"][good]) if good.sum() else np.nan
        emit("   %-11s %-7s %-19s %6.1f %8.1f %11.1f %11.2e %9.3f%s"
             % (key, meta["species"], meta["transition"], meta["eupper"], snr,
                np.nanmedian(r["limit_W"][good]) if good.sum() else np.nan,
                nlim, nlim / ncs if np.isfinite(ncs) else np.nan,
                "   [H-bearing]" if meta["species"] in mol.HYDROGEN_BEARING else ""))

    emit("")
    emit("=== hydrogen census")
    hb = [k for k in limits if limits[k]["meta"]["species"] in mol.HYDROGEN_BEARING]
    hfree = [k for k in limits if limits[k]["meta"]["species"] not in mol.HYDROGEN_BEARING]
    emit("   detected species:   %s  (all hydrogen-free)"
         % ", ".join(sorted({mmc.LINES[k]["species"] for k in fitmaps})))
    emit("   H-bearing limits:   %s"
         % ", ".join(sorted({limits[k]["meta"]["species"] for k in hb})))
    emit("   H-free limits:      %s"
         % ", ".join(sorted({limits[k]["meta"]["species"] for k in hfree})))
    if "NH2" in integrated:
        emit("   N(H2) from dust:    %.2e cm^-2" % integrated["NH2"])
        for key in hb:
            nlim = integrated.get("lim_" + key, np.nan)
            if np.isfinite(nlim):
                sp = limits[key]["meta"]["species"]
                emit("      X(%-7s) < %.2e" % (sp, nlim / integrated["NH2"]))

    with open(os.path.join(OUTDIR, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines_out) + "\n")
    print("\n   wrote %s" % os.path.join(OUTDIR, "summary.txt"))

    from astropy.table import Table
    rows = []
    for key, m in fitmaps.items():
        meta = m["meta"]
        ok = np.isfinite(m["W"])
        rows.append(dict(key=key, species=meta["species"],
                         transition=meta["transition"], freq=meta["restfreq"].value,
                         eupper=meta["eupper"], loga=meta["loga"], gu=meta["gu"],
                         cube=meta["cube"], detected=True, npix=int(ok.sum()),
                         W=float(np.nanmedian(m["W"][ok])) if ok.sum() else np.nan,
                         eW=float(np.nanmedian(m["eW"][ok])) if ok.sum() else np.nan,
                         peak=float(np.nanmedian(m["peak"][ok])) if ok.sum() else np.nan,
                         sigma=float(np.nanmedian(m["sigma"][ok])) if ok.sum() else np.nan,
                         limitW=np.nan, limitN=np.nan))
    goodmask = np.isfinite(lte["tex"])
    for key, r in limits.items():
        meta = r["meta"]
        lw = (float(np.nanmedian(r["limit_W"][goodmask])) if goodmask.sum()
              else np.nan)
        rows.append(dict(key=key, species=meta["species"],
                         transition=meta["transition"], freq=meta["restfreq"].value,
                         eupper=meta["eupper"], loga=meta["loga"], gu=meta["gu"],
                         cube=meta["cube"], detected=False, npix=0,
                         W=np.nan, eW=np.nan, peak=np.nan, sigma=np.nan,
                         limitW=lw,
                         limitN=integrated.get("lim_" + key, np.nan)))
    Table(rows).write(os.path.join(OUTDIR, "line_results.ecsv"), overwrite=True)
    print("   wrote %s" % os.path.join(OUTDIR, "line_results.ecsv"))

    # Every scalar the manuscript quotes, in one machine-readable place.  The
    # manuscript reads these through make_tables.py rather than carrying typed
    # copies: three revisions in a row shipped numbers from a superseded run
    # because the tables were maintained by hand.
    import json
    scal = dict(integrated)
    scal["beam_arcsec"] = float(mmc.TARGET_BEAM.major.to(u.arcsec).value)
    scal["cell_arcsec"] = float(CELL_ARCSEC)
    scal["sigma_v"] = (float(np.nanmedian(lte["sigma"][goodmask]))
                       if goodmask.sum() else np.nan)
    for name in ("alpha", "alpha_lo", "alpha_hi", "tdust", "chi2"):
        arr = dust.get(name)
        if arr is None:
            continue
        vals = np.asarray(arr)[goodmask]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            scal["dust_" + name] = float(np.median(vals))
    with open(os.path.join(OUTDIR, "results.json"), "w") as fh:
        json.dump(scal, fh, indent=2, sort_keys=True)
    print("   wrote %s" % os.path.join(OUTDIR, "results.json"))


def _offset_extent(hdr, shape):
    """Axis extent in arcsec relative to the MUBLO, for a small cutout."""
    wcs = WCS(hdr).celestial
    coord = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                     frame="icrs")
    x0, y0 = [float(t) for t in wcs.world_to_pixel(coord)]
    pix = abs(hdr["CDELT1"]) * 3600.0
    ny, nx = shape
    # RA increases to the left
    return (-(0 - x0 - 0.5) * pix, -(nx - 1 - x0 + 0.5) * pix,
            (0 - y0 - 0.5) * pix, (ny - 1 - y0 + 0.5) * pix), pix


def _sky_panel(ax, arr, extent, cmap, vlim=None, contour=None, clev=None,
               crop=None):
    finite = np.isfinite(arr)
    if finite.sum() == 0:
        return None
    vmin, vmax = vlim if vlim else np.nanpercentile(arr[finite], [2, 98])
    im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=extent, interpolation="nearest")
    if contour is not None and clev is not None and len(clev):
        ax.contour(contour, levels=clev, extent=extent, colors="w",
                   linewidths=0.5, alpha=0.65)
    if crop is None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    else:
        ax.set_xlim(crop, -crop)
        ax.set_ylim(-crop, crop)
    ax.grid(False)
    ax.tick_params(labelsize=7.5)
    return im


def _data_extent(arrs, extent, pad=0.15, floor=0.4, pct=98.0):
    """Half-width in arcsec containing the bulk of the fitted pixels.

    A percentile rather than the maximum: a handful of isolated pixels pass the
    per-pixel threshold a couple of arcseconds from the source, and cropping to
    include them would leave every panel mostly blank.
    """
    half = floor
    for a in arrs:
        m = np.isfinite(np.asarray(a, dtype="float64"))
        if not m.any():
            continue
        ny, nx = m.shape
        ys, xs = np.where(m)
        xa = extent[0] + (xs + 0.5) / nx * (extent[1] - extent[0])
        ya = extent[2] + (ys + 0.5) / ny * (extent[3] - extent[2])
        half = max(half, np.percentile(np.maximum(np.abs(xa), np.abs(ya)), pct))
    return min(half + pad, max(abs(extent[0]), abs(extent[1])))


def make_figures(fitmaps, lte, rot, limits, dust, hdr):
    import figure_style as fs
    fs.apply_style()
    import matplotlib.pyplot as plt

    beam = mmc.TARGET_BEAM.major.to(u.arcsec).value
    beamlab = '%.2f"' % beam
    keys = sorted((k for k in fitmaps
                   if np.isfinite(fitmaps[k]["W"]).sum() > 0),
                  key=lambda k: (mmc.LINES[k]["species"],
                                 mmc.LINES[k]["eupper"]))
    if not keys:
        print("   no fitted lines; skipping figures")
        return
    shape = fitmaps[keys[0]]["W"].shape
    extent, pix = _offset_extent(hdr, shape)

    # The best-detected line doubles as the spatial reference contour on every
    # panel, so that co-spatiality can be judged by eye rather than asserted.
    ref_key = max(keys, key=lambda k: np.nansum(np.isfinite(fitmaps[k]["W"])))
    ref = fitmaps[ref_key]["W"]
    reffin = np.isfinite(ref)
    ref_lev = (np.nanpercentile(ref[reffin], [50, 80, 95])
               if reffin.sum() > 10 else [])
    ref_filled = np.where(reffin, ref, np.nan)
    crop = _data_extent([fitmaps[k]["W"] for k in keys], extent)

    # Explicit labels: a rule based on "digit after a letter is a subscript"
    # turns HN13C into HN$_1$3C, so the isotopologues are spelled out.
    TEXNAME = {
        "CS": "CS", "SO": "SO", "SO2": "SO$_2$", "34SO": "$^{34}$SO",
        "HCN": "HCN", "HN13C": "HN$^{13}$C", "H13CO+": "H$^{13}$CO$^+$",
        "HNCO": "HNCO", "CH3OH": "CH$_3$OH", "HC3N": "HC$_3$N",
        "H2CS": "H$_2$CS", "H2CO": "H$_2$CO", "CCH": "CCH",
        "HCS+": "HCS$^+$", "HOCO+": "HOCO$^+$", "OCS": "OCS", "SiO": "SiO",
    }

    def mol_label(sp):
        return TEXNAME.get(sp, sp)

    def chem_of(species):
        if species in mol.HYDROGEN_BEARING:
            return "H" if species in mol.NITROGEN_FREE else "H,N"
        if species.startswith("Si"):
            return "Si"
        return "S"

    # --- figure 1: integrated intensity of every detected line
    ncol = 4
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.85 * ncol, 3.05 * nrow),
                            squeeze=False)
    for n, (ax, key) in enumerate(zip(axs.ravel(), keys)):
        meta = mmc.LINES[key]
        im = _sky_panel(ax, fitmaps[key]["W"], extent, "inferno",
                        contour=ref_filled, clev=ref_lev, crop=crop)
        if im is None:
            ax.text(0.5, 0.5, "%s\n(no pixels)" % key, ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            continue
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6.5)
        cb.set_label("K km s$^{-1}$", fontsize=7)
        ax.set_title("%s %s\n$E_u$ = %.0f K,  %.1f GHz"
                     % (meta["species"], meta["transition"], meta["eupper"],
                        meta["freq"]), fontsize=8.5)
        if n == 0:
            fs.beam_marker(ax, beam, beam, 0.0, 1.0)
        if n % ncol == 0:
            ax.set_ylabel('$\\Delta\\delta$ ["]', fontsize=8.5)
        if n >= len(keys) - ncol:
            ax.set_xlabel('$\\Delta\\alpha$ ["]', fontsize=8.5)
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.suptitle("Integrated intensity of the detected lines, matched %s beam\n"
                 "contours: %s %s at the 50th, 80th and 95th percentile"
                 % (beamlab, mmc.LINES[ref_key]["species"],
                    mmc.LINES[ref_key]["transition"]), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_line_maps.%s" % ext))
    plt.close(fig)

    # --- figure 2: LTE results and dust
    panels = [
        ("$T_{\\rm ex}$", lte["tex"], "K", "magma", False),
        ("reduced $\\chi^2$", lte["redchi2"], "", "cividis", False),
        ("lines fitted", lte["nlines"], "", "viridis", False),
        ("$\\log N$(CS)", np.log10(lte["N_CS"]), "cm$^{-2}$", "magma", False),
        ("$\\log N$(SO)", np.log10(lte["N_SO"]), "cm$^{-2}$", "magma", False),
        ("$\\log N$(SO$_2$)", np.log10(lte["N_SO2"]), "cm$^{-2}$", "magma", False),
        ("$\\tau$(SO $3_2$-$2_1$)", np.clip(lte["tau_SO"], 0, 5), "", "viridis",
         False),
        ("$\\sigma_v$", lte["sigma"], "km s$^{-1}$", "viridis", False),
        ("dust $\\alpha$", dust["alpha"], "", "cividis", False),
        ("$T_{\\rm dust}$", dust["tdust"], "K", "magma", True),
        ("$\\log N$(H$_2$)", np.log10(dust["ncol"]), "cm$^{-2}$", "magma", True),
    ]
    panels = [p for p in panels if p[1] is not None]
    lte_crop = _data_extent([p[1] for p in panels], extent)
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.95 * ncol, 3.15 * nrow),
                            squeeze=False)
    for n, (ax, (title, data, unit, cmap, rejected)) in enumerate(
            zip(axs.ravel(), panels)):
        arr = np.array(data, dtype="float64")
        im = _sky_panel(ax, arr, extent, cmap, contour=ref_filled, clev=ref_lev,
                        crop=lte_crop)
        if im is None:
            ax.text(0.5, 0.5, "%s\n(empty)" % title, ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            continue
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6.5)
        cb.set_label(unit, fontsize=7)
        ax.set_title(title + ("  (MBB rejected)" if rejected else ""),
                     fontsize=9,
                     color="#a33" if rejected else "k")
        if n == 0:
            fs.beam_marker(ax, beam, beam, 0.0, 1.0)
        if n % ncol == 0:
            ax.set_ylabel('$\\Delta\\delta$ ["]', fontsize=8.5)
        if n >= len(panels) - ncol:
            ax.set_xlabel('$\\Delta\\alpha$ ["]', fontsize=8.5)
    for ax in axs.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Multi-species LTE and dust at the matched %s beam.  The dust "
                 "modified blackbody is shown for reference only:\nits fitted "
                 "$T_{\\rm dust}$ lies below the 14.7 K brightness-temperature "
                 "floor the same data impose, so the model is excluded."
                 % beamlab, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_LTE_maps.%s" % ext))
    plt.close(fig)

    # --- figure 3: population diagram
    #
    # Plotted as measured: N_u/g_u from the integrated intensity with no
    # temperature assumed.  The optically thin points are what a classical
    # rotation diagram would show; the corrected points add the two factors the
    # thin formula drops, tau/(1-exp(-tau)) for saturation and
    # J(T_ex)/(J(T_ex)-J(T_bg)-T_cont) for the continuum the line is seen
    # against.  The straight lines are the fitted solution, so the distance
    # between corrected points and lines is the residual the chi2 measures.
    good = np.isfinite(lte["tex"])
    if good.sum() == 0:
        print("   no LTE pixels; skipping population diagram")
        return
    tex = float(np.nanmedian(lte["tex"][good]))
    sig = float(np.nanmedian(lte["sigma"][good]))
    cont_bands = continuum_tb_maps()

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    spcol = {"CS": "#1f6fb4", "SO": "#c1440e", "SO2": "#2e8b57",
             "34SO": "#7b5aa6"}
    seen = set()
    emax = 10.0
    for key in keys:
        meta = mmc.LINES[key]
        sp = meta["species"]
        w = fitmaps[key]["W"][good]
        ew = fitmaps[key]["eW"][good]
        m = np.isfinite(w) & np.isfinite(ew) & (w > 0)
        if m.sum() < 3:
            continue
        wmed = float(np.median(w[m]))
        wsc = float(np.std(w[m]))
        nu_thin = mol.nupper_from_w_thin(meta, wmed) / meta["gu"]
        col = spcol.get(sp, "0.4")
        emax = max(emax, meta["eupper"])

        # the correction the thin formula omits, evaluated at the fit
        ntot = lte.get("N_" + sp)
        corr = np.nan
        if ntot is not None and np.isfinite(np.nanmedian(ntot[good])):
            nmed = float(np.nanmedian(ntot[good]))
            tau = mol.peak_tau(meta, nmed, tex, sig)
            cmap_ = continuum_at(cont_bands, meta["freq"])
            tc = (float(np.nanmedian(cmap_[good]))
                  if cmap_ is not None and np.isfinite(np.nanmedian(cmap_[good]))
                  else 0.0)
            jex = mol.rayleigh_jeans(tex, meta["freq"] * 1e9)
            jbg = mol.rayleigh_jeans(2.7255, meta["freq"] * 1e9)
            denom = jex - jbg - tc
            if denom > 0:
                corr = mol.thick_correction(tau) * (jex / denom)

        yerr = (wsc / wmed) if wmed > 0 else 0.0
        lab = sp if sp not in seen else None
        ax.errorbar(meta["eupper"], np.log(nu_thin), yerr=yerr, fmt="o",
                    color=col, ms=6, mfc="none", mew=1.3, capsize=2,
                    label=lab, zorder=4)
        seen.add(sp)
        if np.isfinite(corr) and corr > 1.02:
            ax.annotate("", xy=(meta["eupper"], np.log(nu_thin * corr)),
                        xytext=(meta["eupper"], np.log(nu_thin)),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.0,
                                        alpha=0.8), zorder=3)
            ax.plot(meta["eupper"], np.log(nu_thin * corr), "o", color=col,
                    ms=6, zorder=5)

    # Collect the limits first: they set the x range, and several fall at
    # the same E_u so their labels need laying out together.
    lim_pts = []
    for key, r in limits.items():
        meta = r["meta"]
        nlim = r["limit_N"][good]
        nlim = nlim[np.isfinite(nlim)]
        if nlim.size == 0:
            continue
        q = mol.partition_function(meta["species"], tex)
        nu = float(np.median(nlim)) / q * np.exp(-meta["eupper"] / tex)
        lim_pts.append((meta["eupper"], np.log(nu), meta["species"]))
    # CS 13-12 and H2CO 9-8 sit at E_u = 214 and 164 K, far beyond any detected
    # line, and their limits are four and three orders of magnitude above
    # N(CS): plotting them stretches the axis over a factor of ten in E_u to
    # show two points that constrain nothing.  Keep the plot on the range the
    # data occupy; both are still in Table 2.
    lim_pts = [t for t in lim_pts if t[0] <= 1.15 * emax]
    lim_pts.sort(key=lambda t: -t[1])

    # the fitted solution, one line per species
    emax = max([emax] + [p[0] for p in lim_pts])
    egrid = np.linspace(0, emax * 1.12, 100)
    for sp, col in spcol.items():
        ntot = lte.get("N_" + sp)
        if ntot is None or not np.isfinite(np.nanmedian(ntot[good])):
            continue
        nmed = float(np.nanmedian(ntot[good]))
        q = mol.partition_function(sp, tex)
        ax.plot(egrid, np.log(nmed / q) - egrid / tex, "-", color=col, lw=1.0,
                alpha=0.55, zorder=2)

    # upper limits, coloured by whether the species carries hydrogen
    for eu, y, sp in lim_pts:
        chem = chem_of(sp)
        col = "#b1663d" if chem in ("H", "H,N") else "0.5"
        ax.plot(eu, y, "v", color=col, ms=7, zorder=4)

    # Most limits fall between E_u = 4 and 11 K.  Label each beside its own
    # marker, nudging in y only as far as needed to stop labels overlapping,
    # so a label stays next to the point it belongs to.
    ylo, yhi = ax.get_ylim()
    span = yhi - ylo
    gap = 0.038 * span
    placed = []
    for eu, y, sp in lim_pts:
        ylab = y
        for prev in placed:
            if abs(ylab - prev) < gap:
                ylab = prev - gap
        placed.append(ylab)
        chem = chem_of(sp)
        col = "#b1663d" if chem in ("H", "H,N") else "0.5"
        lead = dict(arrowstyle="-", color=col, lw=0.5, alpha=0.4, shrinkA=0,
                    shrinkB=2) if abs(ylab - y) > 0.4 * gap else None
        ax.annotate(mol_label(sp), xy=(eu, y),
                    xytext=(eu + 0.035 * emax, ylab), fontsize=7, color=col,
                    va="center", ha="left", arrowprops=lead)
    ax.set_xlim(-emax * 0.05, emax * 1.22)

    ax.set_xlabel("$E_u/k$ [K]")
    ax.set_ylabel("$\\ln(N_u/g_u)$ [cm$^{-2}$]")
    ax.set_title("Population diagram at the median LTE pixel: "
                 "$T_{\\rm ex}$ = %.1f K, $\\sigma_v$ = %.0f km s$^{-1}$\n"
                 "open circles optically thin, filled corrected for $\\tau$ and "
                 "continuum,\nlines the fitted solution, triangles 3$\\sigma$ "
                 "limits" % (tex, sig), fontsize=9.5)
    ax.legend(fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_population_diagram.%s" % ext))
    plt.close(fig)
    print("   wrote figures to %s" % FIGDIR)

if __name__ == "__main__":
    main()

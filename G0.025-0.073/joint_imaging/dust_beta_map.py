#!/usr/bin/env python3
"""
Dust spectral index (alpha) and emissivity index (beta) maps for the MUBLO.

Run ``make_matched_cubes.py`` first.  This reads its three continuum products,
which share one 0.25" circular beam and one 0.05" pixel grid:

    cont_B3_matched.fits    92.7 GHz   single configuration (TM1 only)
    cont_B7_matched.fits   337.0 GHz   joint TM1+TM2, JvM corrected
    cont_B9_matched.fits   641.0 GHz   joint TM1+TM2, JvM corrected

What it measures

1.  alpha, from S_nu ~ nu^alpha.  Three-band weighted fit in log-log, plus the
    two two-band indices (92.7-337 and 337-641) and their difference, which is
    where the curvature of the SED shows up.
2.  beta, from S_nu ~ nu^beta [B_nu(T_d) - B_nu(T_CMB)] in the optically thin
    limit, at a grid of assumed dust temperatures.  beta and T_d trade off
    against each other, so the temperature is an input, not a result:

        beta(nu) = alpha - dlnB/dlnnu,   dlnB/dlnnu = 3 - x e^x / (e^x - 1)

    with x = h nu / k T_d.  Only in the Rayleigh-Jeans limit does this reduce
    to the familiar beta = alpha - 2, and Band 9 with cold dust is far from
    that limit: h nu / k = 30.8 K at 641 GHz.
3.  The (beta, T_d) pair that reproduces all three fluxes exactly.  Three
    points and three parameters leaves no degrees of freedom, so this is a
    solve rather than a fit; the chi2 grid on the aperture SED shows how
    elongated the degeneracy is.
4.  tau_641 required to produce the observed 337-641 index at a fixed beta,
    the optically thick alternative to a low beta.
5.  The CASA in-band alpha images (the joint continuum was made with
    nterms=2), exported to FITS and masked, as an independent check on the
    band-to-band indices.

Caveats

*   The SED is curved: alpha ~ 3.1 between B3 and B7 and ~ 2.1 between B7 and
    B9 at the peak.  A single power law across all three bands is therefore a
    poor model, and its alpha is an average over that curvature.
*   alpha ~ 2 has two readings: optically thin dust with beta ~ 0, or an
    optically thick source of any beta.  Products 2 and 4 are the two ends of
    that ambiguity; the data alone do not choose between them.
*   Band 3 comes from a single array configuration while Bands 7 and 9 are
    joint images, so the uv coverage entering the low-frequency end of every
    index differs from the high-frequency end.

Usage:
    python dust_beta_map.py
    python dust_beta_map.py --snr 3 --tdust 50
"""
import argparse
import os
import sys

import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import brentq, least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

MATCHED = mmc.OUTDIR
OUTDIR = os.path.join(config.WORKROOT, "dust_sed")
FIGDIR = os.path.join(config.ROOT, "png_figures")

BANDS = ("B3", "B7", "B9")
# ALMA absolute flux calibration, band by band.  On a source this bright these
# dominate the error budget, and leaving them out makes every chi2 meaningless.
CALFRAC = np.array([0.05, 0.10, 0.20])
CELL_ARCSEC = 0.05
APERTURE_ARCSEC = 1.0          # matches the aperture in alma_continuum.tex
T_CMB = 2.7255

# Assumed dust temperatures.  The 641 GHz peak brightness temperature is only
# ~12 K if the source fills the 0.25" beam and is optically thick, so that is
# the floor any filling-factor-unity interpretation has to respect; higher
# temperatures require the emission to be clumped below the beam.
TD_GRID = (10.0, 20.0, 50.0, 100.0)
TD_FIDUCIAL = 20.0
BETA_FIXED = 1.75              # same value cs_rotation_diagram.py assumes

CASA_ALPHA = {
    "B7": os.path.join(config.IMAGEDIR, "B7", "G0.025-0.073_B7_joint_cont"),
    "B9": os.path.join(config.IMAGEDIR, "B9", "G0.025-0.073_B9_joint_cont"),
}

H = const.h.cgs.value
K = const.k_B.cgs.value
C = const.c.cgs.value


def planck(nu, t):
    """B_nu in cgs.  nu in Hz, t in K; broadcasts over both."""
    nu = np.asarray(nu, dtype="float64")
    x = H * nu / (K * np.asarray(t, dtype="float64"))
    return 2.0 * H * nu ** 3 / C ** 2 / np.expm1(x)


def delta_planck(nu, t):
    """B_nu(T_d) - B_nu(T_CMB).

    An interferometer resolves out the uniform CMB, so what it measures is the
    source against that background.  At 10-20 K dust and 641 GHz the CMB term
    is a few percent; at Band 3 it is larger, and it steepens the inferred
    beta slightly.
    """
    return planck(nu, t) - planck(nu, T_CMB)


def dlnb_dlnnu(nu, t):
    """d ln B_nu / d ln nu = 3 - x e^x / (e^x - 1), x = h nu / k T.

    Tends to 2 in the Rayleigh-Jeans limit and falls below it as h nu
    approaches k T.
    """
    x = H * np.asarray(nu, dtype="float64") / (K * t)
    return 3.0 - x * np.exp(x) / np.expm1(x)


def load_bands():
    freqs, maps, rms = [], [], []
    hdr = None
    for band in BANDS:
        path = os.path.join(MATCHED, "cont_%s_matched.fits" % band)
        with fits.open(path) as hdul:
            data = hdul[0].data.astype("float64")
            h = hdul[0].header
        if hdr is None:
            hdr = h
        freqs.append(float(h["RESTFRQ"]))
        maps.append(data)
        # measure the noise in a ring outside the source: the frame corners can
        # be empty after reprojection, and a plain std over them is not noise
        ny, nx = data.shape
        yy, xx = np.mgrid[:ny, :nx]
        rad = np.hypot(xx - nx / 2 + 0.5, yy - ny / 2 + 0.5) * CELL_ARCSEC
        ring = data[(rad > 1.4) & np.isfinite(data)]
        rms.append(float(np.median(np.abs(ring - np.median(ring))) * 1.4826))
    return np.array(freqs), np.array(maps), np.array(rms), hdr


def wls_slope(x, y, sy):
    """Weighted least-squares slope of y(x), vectorised over trailing axes.

    x has shape (n,), y and sy have shape (n, ...).  Returns slope, its formal
    error, the intercept and chi2 with n-2 degrees of freedom.
    """
    w = 1.0 / sy ** 2
    xb = x.reshape((-1,) + (1,) * (y.ndim - 1))
    sw = w.sum(axis=0)
    sx = (w * xb).sum(axis=0)
    sy_ = (w * y).sum(axis=0)
    sxx = (w * xb ** 2).sum(axis=0)
    sxy = (w * xb * y).sum(axis=0)
    den = sw * sxx - sx ** 2
    slope = (sw * sxy - sx * sy_) / den
    inter = (sxx * sy_ - sx * sxy) / den
    eslope = np.sqrt(sw / den)
    chi2 = (w * (y - inter - slope * xb) ** 2).sum(axis=0)
    return slope, eslope, inter, chi2


def spectral_indices(freqs, cube, rms, detected):
    """alpha maps: three-band fit, both two-band pairs, and the curvature."""
    s = np.where(detected, cube, np.nan)
    es = np.hypot(rms[:, None, None], CALFRAC[:, None, None] * np.abs(s))
    y = np.log(s)
    sy = es / s                                  # error on ln S
    lnf = np.log(freqs)

    alpha, ealpha, _, chi2 = wls_slope(lnf, y, sy)

    d_lo = lnf[1] - lnf[0]
    d_hi = lnf[2] - lnf[1]
    alpha_lo = (y[1] - y[0]) / d_lo
    alpha_hi = (y[2] - y[1]) / d_hi
    ealpha_lo = np.hypot(sy[0], sy[1]) / d_lo
    ealpha_hi = np.hypot(sy[1], sy[2]) / d_hi
    # B7 enters both indices, so the curvature error is not the quadrature sum
    # of the two: the shared term has to be carried through explicitly
    curv = alpha_hi - alpha_lo
    ecurv = np.sqrt((sy[1] * (1.0 / d_hi + 1.0 / d_lo)) ** 2
                    + (sy[2] / d_hi) ** 2 + (sy[0] / d_lo) ** 2)
    return dict(alpha=alpha, ealpha=ealpha, chi2=chi2,
                alpha_lo=alpha_lo, ealpha_lo=ealpha_lo,
                alpha_hi=alpha_hi, ealpha_hi=ealpha_hi,
                curv=curv, ecurv=ecurv, lnS=y, elnS=sy)


def beta_fixed_t(freqs, lnS, elnS, tdust):
    """beta at an assumed T_d, optically thin.

    Divide out the Planck function and refit the slope: what is left of the
    frequency dependence is the emissivity.
    """
    lnb = np.log(delta_planck(freqs, tdust))
    y = lnS - lnb.reshape((-1, 1, 1))
    beta, ebeta, _, chi2 = wls_slope(np.log(freqs), y, elnS)
    d_lo = np.log(freqs[1] / freqs[0])
    d_hi = np.log(freqs[2] / freqs[1])
    beta_lo = (y[1] - y[0]) / d_lo
    beta_hi = (y[2] - y[1]) / d_hi
    return dict(beta=beta, ebeta=ebeta, chi2=chi2,
                beta_lo=beta_lo, beta_hi=beta_hi)


def beta_t_free(freqs, cube, rms, detected):
    """The (beta, T_d) that reproduces all three fluxes, pixel by pixel.

    Three measurements and three parameters (amplitude, beta, T_d): no degrees
    of freedom remain, so a converged solution is an exact reproduction of the
    data rather than evidence that the model is right.  Where the three points
    cannot be matched by any thin modified blackbody the solver stops at a
    bound, which is flagged by returning NaN.
    """
    ny, nx = cube.shape[1:]
    beta = np.full((ny, nx), np.nan)
    tdust = np.full((ny, nx), np.nan)
    lnf = np.log(freqs / freqs[1])

    def resid(p, lny, w):
        model = p[0] + p[1] * lnf + np.log(delta_planck(freqs, np.exp(p[2])))
        return (lny - model) * w

    js, iss = np.where(detected)
    for j, i in zip(js, iss):
        s = cube[:, j, i]
        es = np.hypot(rms, CALFRAC * s)
        lny = np.log(s)
        w = s / es
        p0 = [np.log(s[1] / delta_planck(freqs[1], 20.0)), 1.5, np.log(20.0)]
        out = least_squares(resid, p0, args=(lny, w), max_nfev=2000,
                            bounds=([-np.inf, -2.0, np.log(3.0)],
                                    [np.inf, 5.0, np.log(400.0)]))
        t = float(np.exp(out.x[2]))
        # a solution pinned against a bound is the solver giving up, not a
        # measurement; 3.0 K and 400 K are both unphysical here
        if 3.05 < t < 395.0 and -1.95 < out.x[1] < 4.95:
            beta[j, i] = out.x[1]
            tdust[j, i] = t
    return dict(beta=beta, tdust=tdust)


def tau_required(freqs, alpha_hi, tdust, beta):
    """tau at 641 GHz that reproduces the observed 337-641 index.

    The alternative reading of a shallow high-frequency index: instead of a
    small beta, a source that is becoming optically thick.  Solve

        alpha_hi = ln[ dB_3 (1-e^-tau_3) / dB_2 (1-e^-tau_2) ] / ln(nu_3/nu_2)

    for tau_3, with tau_2 = tau_3 (nu_2/nu_3)^beta and beta held at its
    fiducial value.
    """
    nu2, nu3 = freqs[1], freqs[2]
    dln = np.log(nu3 / nu2)
    b2 = delta_planck(nu2, tdust)
    b3 = delta_planck(nu3, tdust)
    ratio = (nu2 / nu3) ** beta

    def f(logtau, target):
        t3 = 10.0 ** logtau
        t2 = t3 * ratio
        return (np.log(b3 * -np.expm1(-t3) / (b2 * -np.expm1(-t2))) / dln
                - target)

    out = np.full(alpha_hi.shape, np.nan)
    js, iss = np.where(np.isfinite(alpha_hi))
    for j, i in zip(js, iss):
        target = alpha_hi[j, i]
        lo, hi = f(-4.0, target), f(2.0, target)
        # the index is monotonic in tau between the thin and thick limits; a
        # target outside that range cannot be produced at this beta and T
        if np.isfinite(lo) and np.isfinite(hi) and lo * hi < 0:
            out[j, i] = 10.0 ** brentq(f, -4.0, 2.0, args=(target,))
    return out


def filling_unity_tau(freqs, cube, tdust):
    """tau_641 implied if the emission fills the 0.25" beam at T_d.

    A check on the optically thin assumption that the beta maps rest on: the
    observed surface brightness cannot exceed what a blackbody at T_d puts out,
    and as it approaches that ceiling the required tau runs away.  Wherever
    this is of order unity the thin fit is describing a source that is not
    thin, and beta and tau are trading off against each other.
    """
    beam_sr = float(mmc.TARGET_BEAM.sr.value)
    ceiling = delta_planck(freqs[2], tdust) * beam_sr * 1e23     # Jy/beam
    frac = cube[2] / ceiling
    return np.where(frac < 0.999, -np.log1p(-np.clip(frac, 0, 0.999)), np.inf)


def aperture_sed(freqs, cube, rms, hdr):
    """Flux in a 1" radius aperture, in Jy, per band."""
    beam_pix = (np.pi / (4 * np.log(2)) * (hdr["BMAJ"] * 3600.0) ** 2
                / CELL_ARCSEC ** 2)
    ny, nx = cube.shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    rad = np.hypot(xx - nx / 2 + 0.5, yy - ny / 2 + 0.5) * CELL_ARCSEC
    sel = (rad < APERTURE_ARCSEC) & np.all(np.isfinite(cube), axis=0)
    npix = int(sel.sum())
    flux = np.array([np.nansum(c[sel]) / beam_pix for c in cube])
    # aperture noise scales with the number of independent beams, not pixels
    nbeam = npix / beam_pix
    enoise = rms * np.sqrt(nbeam)
    eflux = np.hypot(enoise, CALFRAC * flux)
    return flux, eflux, npix, beam_pix


def chi2_grid(freqs, flux, eflux, tgrid, bgrid):
    """chi2(T_d, beta) for the aperture SED, amplitude marginalised.

    The amplitude is linear in log space, so at each (T, beta) it can be solved
    for directly and only the two interesting parameters are gridded.
    """
    sy = eflux / flux
    lny = np.log(flux)
    w = 1.0 / sy ** 2
    out = np.zeros((len(tgrid), len(bgrid)))
    for a, t in enumerate(tgrid):
        shape = np.log(delta_planck(freqs, t))
        for b, beta in enumerate(bgrid):
            model = shape + beta * np.log(freqs)
            amp = np.sum(w * (lny - model)) / np.sum(w)
            out[a, b] = np.sum(w * (lny - model - amp) ** 2)
    return out


def export_casa_alpha(band, snr_min=20.0, err_max=0.5):
    """CASA's in-band alpha, cut to the matched field and masked.

    nterms=2 fits one slope per pixel across the ~4-8% fractional bandwidth of
    a single band, so the error scales as sigma/S divided by that small
    fraction: only the brightest pixels carry any information, and everything
    else is numerical noise running to hundreds.
    """
    from casa_formats_io import image_to_dask

    base = CASA_ALPHA[band]
    tt0_fits = base + ".image.tt0.fits"
    if not os.path.exists(tt0_fits):
        print("   %s: no tt0 FITS, skipping" % band)
        return None
    alpha = np.squeeze(np.asarray(image_to_dask(base + ".alpha")))
    eal = np.squeeze(np.asarray(image_to_dask(base + ".alpha.error")))
    with fits.open(tt0_fits) as hdul:
        tt0 = np.squeeze(hdul[0].data.astype("float64"))
        hdr = hdul[0].header
    w = WCS(hdr).celestial

    from astropy.coordinates import SkyCoord
    from astropy.nddata import Cutout2D
    coord = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                     frame="icrs")
    size = 4.0 * u.arcsec
    ca = Cutout2D(alpha, coord, size, wcs=w, copy=True)
    ce = Cutout2D(eal, coord, size, wcs=w, copy=True)
    ct = Cutout2D(tt0, coord, size, wcs=w, copy=True)

    fin = np.isfinite(tt0)
    from astropy.stats import sigma_clipped_stats
    _, _, rms = sigma_clipped_stats(tt0[fin])
    good = (ct.data > snr_min * rms) & (ce.data < err_max) & np.isfinite(ca.data)
    masked = np.where(good, ca.data, np.nan)

    h = ca.wcs.to_header()
    h["BUNIT"] = ""
    h["COMMENT"] = ("CASA nterms=2 in-band alpha, masked at tt0 > %.0f sigma "
                    "and alpha.error < %.2f" % (snr_min, err_max))
    out = os.path.join(OUTDIR, "casa_alpha_%s.fits" % band)
    fits.PrimaryHDU(masked.astype("float32"), h).writeto(out, overwrite=True)
    fits.PrimaryHDU(np.where(good, ce.data, np.nan).astype("float32"),
                    h).writeto(out.replace(".fits", "_error.fits"),
                               overwrite=True)
    n = int(np.isfinite(masked).sum())
    if n:
        print("   %s in-band alpha: %d pixels kept, median %.2f +/- %.2f "
              "(rms %.2e Jy/beam)"
              % (band, n, np.nanmedian(masked), np.nanmedian(ce.data[good]),
                 rms))
    else:
        print("   %s in-band alpha: no pixels pass the mask" % band)
    return masked, ce.data, good


def write_map(name, data, hdr, bunit, comment=""):
    h = WCS(hdr).celestial.to_header()
    h["BUNIT"] = bunit
    h["BMAJ"] = hdr["BMAJ"]
    h["BMIN"] = hdr["BMIN"]
    h["BPA"] = 0.0
    if comment:
        h["COMMENT"] = comment
    out = os.path.join(OUTDIR, name)
    fits.PrimaryHDU(np.asarray(data, dtype="float32"), h).writeto(
        out, overwrite=True)
    return out


def panel(fig, pos, data, title, cmap, vmin=None, vmax=None,
          label=None, contour=None, crop=1.2):
    """One map panel, cropped to +/- ``crop`` arcsec of the phase centre.

    The matched field is 4" across but the source is barely 1", so the full
    frame is mostly blank; every panel is trimmed to the part that carries
    signal.  RA increases to the left, which is done here by reversing the
    imshow extent and nowhere else -- reversing the axis limits as well would
    mirror the map back.
    """
    ax = fig.add_subplot(*pos) if isinstance(pos, tuple) else \
        fig.add_subplot(pos)
    half = data.shape[0] / 2.0 * CELL_ARCSEC
    ext = [half, -half, -half, half]
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=ext)
    if contour is not None:
        lev, c = contour
        ax.contour(np.linspace(ext[0], ext[1], data.shape[1]),
                   np.linspace(ext[2], ext[3], data.shape[0]),
                   c, levels=lev, colors="k", linewidths=0.5, alpha=0.6)
    ax.set_xlim(crop, -crop)
    ax.set_ylim(-crop, crop)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('$\\Delta$RA (")', fontsize=8)
    ax.set_ylabel('$\\Delta$Dec (")', fontsize=8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if label:
        cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return ax


def map_figure(cube, idx, betas, free, tau641, tfid):
    fig = plt.figure(figsize=(15.5, 10.5))
    b7 = np.where(np.isfinite(cube[1]), cube[1], np.nan) * 1e3
    lev = np.nanmax(b7) * np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    con = (lev, b7)
    tlo = min(betas)

    panel(fig, 341, b7, "337 GHz continuum", "inferno",
          label="mJy beam$^{-1}$", contour=con)
    panel(fig, 342, idx["alpha"], "$\\alpha$, three-band fit", "RdYlBu_r",
          1.9, 3.2, contour=con)
    panel(fig, 343, idx["ealpha"], "$\\sigma_\\alpha$", "viridis", 0, 0.3)
    panel(fig, 344, idx["chi2"], "$\\chi^2$ of the power law, 1 dof",
          "magma", 0, 8)

    panel(fig, 345, idx["alpha_lo"], "$\\alpha$(92.7$\\to$337 GHz)",
          "RdYlBu_r", 1.9, 3.2, contour=con)
    panel(fig, 346, idx["alpha_hi"], "$\\alpha$(337$\\to$641 GHz)",
          "RdYlBu_r", 1.9, 3.2, contour=con)
    panel(fig, 347, idx["curv"],
          "curvature $\\alpha_{337-641}-\\alpha_{92-337}$", "PuOr", -1.5, 1.5,
          contour=con)
    panel(fig, 348, np.log10(tau641),
          "$\\log_{10}\\tau_{641}$ if $\\beta$ = %.2f, $T_d$ = %.0f K"
          % (BETA_FIXED, tfid), "cividis", -0.5, 1.0)

    panel(fig, 349, betas[tlo]["beta"],
          "$\\beta$, thin, $T_d$ = %.0f K" % tlo, "RdYlBu_r", 0.0, 2.0,
          contour=con)
    panel(fig, (3, 4, 10), betas[tfid]["beta"],
          "$\\beta$, thin, $T_d$ = %.0f K" % tfid, "RdYlBu_r", 0.0, 2.0,
          contour=con)
    panel(fig, (3, 4, 11), free["beta"],
          "$\\beta$, $T_d$ free (no dof)", "RdYlBu_r", 0.0, 2.0, contour=con)
    panel(fig, (3, 4, 12), free["tdust"], "$T_d$, $\\beta$ free (no dof)",
          "inferno", 5, 30, label="K", contour=con)

    fig.suptitle("MUBLO dust SED maps at a 0.25\" common beam: spectral index "
                 "$\\alpha$ and emissivity index $\\beta$\n"
                 "$\\beta$ in the bottom row assumes optically thin emission; "
                 "the $\\tau_{641}$ panel is the optically thick alternative "
                 "to a low $\\beta$, at fixed $\\beta$ and $T_d$.\n"
                 "$\\alpha$ falls from ~3 to ~2 between the low and high "
                 "frequency pairs, so the single power law in the top row is an "
                 "average over a curved SED.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_dust_alpha_beta_maps.%s" % ext))
    plt.close(fig)
    print("   wrote %s/MUBLO_dust_alpha_beta_maps.{png,pdf}" % FIGDIR)


def sed_figure(freqs, flux, eflux, grid, tgrid, bgrid, beta_of_t, peak_beta_of_t):
    fig = plt.figure(figsize=(13.0, 4.2))

    ax = fig.add_subplot(131)
    ax.errorbar(freqs / 1e9, flux * 1e3, yerr=eflux * 1e3, fmt="o",
                color=fs.COLOR["dust"], ms=5, capsize=3, zorder=5)
    nu = np.logspace(np.log10(80e9), np.log10(750e9), 200)
    for t, style in zip(TD_GRID, ("-", "--", "-.", ":")):
        beta = beta_of_t[t]["aperture"]
        shape = delta_planck(nu, t) * nu ** beta
        norm = flux[1] / (delta_planck(freqs[1], t) * freqs[1] ** beta)
        ax.plot(nu / 1e9, shape * norm * 1e3, style, lw=1.2,
                label="$T_d$ = %.0f K, $\\beta$ = %.2f" % (t, beta))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("flux in 1\" aperture (mJy)")
    ax.set_title("aperture SED, thin modified blackbody", fontsize=9)
    ax.legend(fontsize=7)

    ax = fig.add_subplot(132)
    dchi = grid - grid.min()
    cs = ax.contourf(bgrid, tgrid, dchi, levels=[0, 2.3, 6.17, 11.8, 50],
                     cmap="Blues_r")
    ax.contour(bgrid, tgrid, dchi, levels=[2.3, 6.17, 11.8], colors="k",
               linewidths=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("$\\beta$")
    ax.set_ylabel("$T_d$ (K)")
    ax.set_title("$\\Delta\\chi^2$, aperture SED (1, 2, 3$\\sigma$)", fontsize=9)
    ax.grid(False)
    fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.02).set_label(
        "$\\Delta\\chi^2$", fontsize=8)

    ax = fig.add_subplot(133)
    ts = np.array(sorted(beta_of_t))
    ax.plot(ts, [beta_of_t[t]["aperture"] for t in ts], "o-",
            color=fs.COLOR["dust"], label="1\" aperture, three-band")
    ax.plot(ts, [beta_of_t[t]["ap_lo"] for t in ts], "s--",
            color=fs.COLOR["S"], label="92.7$\\to$337 GHz")
    ax.plot(ts, [beta_of_t[t]["ap_hi"] for t in ts], "^--",
            color=fs.COLOR["Si"], label="337$\\to$641 GHz")
    ax.plot(ts, peak_beta_of_t, "x:", color="#888888", label="peak pixel")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("assumed $T_d$ (K)")
    ax.set_ylabel("$\\beta$")
    ax.set_title("$\\beta$ depends on the temperature assumed", fontsize=9)
    ax.legend(fontsize=7)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_dust_beta_degeneracy.%s" % ext))
    plt.close(fig)
    print("   wrote %s/MUBLO_dust_beta_degeneracy.{png,pdf}" % FIGDIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=5.0,
                    help="per-band S/N a pixel needs in all three bands")
    ap.add_argument("--skip-casa", action="store_true",
                    help="skip re-reading the CASA in-band alpha images")
    ap.add_argument("--tdust", type=float, default=TD_FIDUCIAL,
                    help="fiducial dust temperature for the beta map")
    args = ap.parse_args()
    tfid = args.tdust

    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)

    print("=== matched continuum maps")
    freqs, cube, rms, hdr = load_bands()
    for b, f, r, m in zip(BANDS, freqs, rms, cube):
        print("   %s  %7.1f GHz   rms %8.4f mJy/beam   peak %8.3f mJy/beam"
              % (b, f / 1e9, r * 1e3, np.nanmax(m) * 1e3))
    detected = np.all(cube > args.snr * rms[:, None, None], axis=0)
    ny, nx = cube.shape[1:]
    print("   %d of %d pixels above %.0f sigma in all three bands"
          % (detected.sum(), ny * nx, args.snr))

    print("\n=== spectral index")
    idx = spectral_indices(freqs, cube, rms, detected)
    jp, ip = np.unravel_index(np.nanargmax(np.where(detected, cube[1], np.nan)),
                              cube[1].shape)
    for name, key, ekey in (("three-band", "alpha", "ealpha"),
                            ("92.7 -> 337", "alpha_lo", "ealpha_lo"),
                            ("337 -> 641", "alpha_hi", "ealpha_hi"),
                            ("curvature", "curv", "ecurv")):
        v = idx[key]
        print("   %-12s peak %+6.2f +/- %.2f   median %+6.2f   "
              "16-84%% %+.2f to %+.2f"
              % (name, v[jp, ip], idx[ekey][jp, ip], np.nanmedian(v),
                 np.nanpercentile(v[detected], 16),
                 np.nanpercentile(v[detected], 84)))
    print("   median chi2 (1 dof) of the single power law: %.2f"
          % np.nanmedian(idx["chi2"][detected]))

    print("\n=== beta at fixed T_d (optically thin)")
    print("   %6s %8s %8s %9s %9s %9s"
          % ("T_d", "dlnB/dlnnu", "at 641", "beta peak", "beta med",
             "beta 641/337"))
    betas = {}
    for t in sorted(set(TD_GRID) | {tfid}):
        b = beta_fixed_t(freqs, idx["lnS"], idx["elnS"], t)
        betas[t] = b
        print("   %6.0f %8.2f %8.2f %9.2f %9.2f %9.2f"
              % (t, dlnb_dlnnu(freqs[1], t), dlnb_dlnnu(freqs[2], t),
                 b["beta"][jp, ip], np.nanmedian(b["beta"]),
                 b["beta_hi"][jp, ip]))

    print("\n=== beta and T_d both free (3 points, 3 parameters: no dof)")
    free = beta_t_free(freqs, cube, rms, detected)
    n = int(np.isfinite(free["beta"]).sum())
    if n:
        print("   %d of %d detected pixels reach an interior solution"
              % (n, detected.sum()))
        print("   beta  median %.2f  16-84%% %.2f to %.2f"
              % (np.nanmedian(free["beta"]),
                 np.nanpercentile(free["beta"][np.isfinite(free["beta"])], 16),
                 np.nanpercentile(free["beta"][np.isfinite(free["beta"])], 84)))
        print("   T_d   median %.1f K  16-84%% %.1f to %.1f K"
              % (np.nanmedian(free["tdust"]),
                 np.nanpercentile(free["tdust"][np.isfinite(free["tdust"])], 16),
                 np.nanpercentile(free["tdust"][np.isfinite(free["tdust"])], 84)))
    else:
        print("   no pixel reaches an interior solution: the curvature is "
              "outside what a thin single-temperature modified blackbody can "
              "produce")

    print("\n=== is the thin assumption self-consistent?")
    tau_fill = filling_unity_tau(freqs, np.where(detected, cube, np.nan),
                                 free["tdust"])
    print("   tau_641 needed at the free-fit T_d if the source fills the "
          "0.25\" beam:")
    over = int(np.sum(~np.isfinite(tau_fill) & detected))
    beam_sr = float(mmc.TARGET_BEAM.sr.value)
    floor = brentq(lambda t: delta_planck(freqs[2], t) * beam_sr * 1e23
                   - cube[2][jp, ip], 2.8, 500.0)
    print("   median %.2f; %d of %d detected pixels exceed the blackbody "
          "ceiling entirely" % (np.nanmedian(tau_fill[np.isfinite(tau_fill)]),
                                over, int(detected.sum())))
    print("   the 641 GHz peak needs T_d > %.1f K just to be reachable by a "
          "beam-filling\n   blackbody, above the %.1f K the free fit returns "
          "there: at the peak the source\n   is either warmer and smaller than "
          "the beam, or not optically thin."
          % (floor, free["tdust"][jp, ip]))
    print("   tau of order unity means the optically thin beta above and the "
          "tau below\n   are two descriptions of the same degeneracy, not "
          "alternatives one can choose between on this data.")

    print("\n=== optically thick alternative")
    tau641 = tau_required(freqs, np.where(detected, idx["alpha_hi"], np.nan),
                          tfid, BETA_FIXED)
    nt = int(np.isfinite(tau641).sum())
    if nt:
        print("   at T_d = %.0f K and beta = %.2f, the 337->641 index needs "
              "tau_641 = %.2f at the peak, median %.2f over %d pixels"
              % (tfid, BETA_FIXED, tau641[jp, ip], np.nanmedian(tau641), nt))
    else:
        print("   no pixel can be matched by optical depth alone at "
              "T_d = %.0f K, beta = %.2f" % (tfid, BETA_FIXED))

    print("\n=== aperture SED, r < %.1f\"" % APERTURE_ARCSEC)
    flux, eflux, npix, beam_pix = aperture_sed(freqs, cube, rms, hdr)
    for b, f, s, e in zip(BANDS, freqs, flux, eflux):
        print("   %s  %7.1f GHz   %8.2f +/- %5.2f mJy"
              % (b, f / 1e9, s * 1e3, e * 1e3))
    lnf = np.log(freqs)
    sy = eflux / flux
    a_ap, ea_ap, _, chi_ap = wls_slope(lnf, np.log(flux)[:, None, None],
                                       sy[:, None, None])
    print("   alpha = %.2f +/- %.2f (chi2 %.2f, 1 dof);  "
          "92.7->337 %.2f, 337->641 %.2f"
          % (a_ap[0, 0], ea_ap[0, 0], chi_ap[0, 0],
             np.log(flux[1] / flux[0]) / (lnf[1] - lnf[0]),
             np.log(flux[2] / flux[1]) / (lnf[2] - lnf[1])))

    beta_of_t = {}
    for t in sorted(set(TD_GRID) | {tfid}):
        shape = np.log(delta_planck(freqs, t))
        y = np.log(flux) - shape
        s_, _, _, _ = wls_slope(lnf, y[:, None, None], sy[:, None, None])
        beta_of_t[t] = dict(
            aperture=float(s_[0, 0]),
            ap_lo=float((y[1] - y[0]) / (lnf[1] - lnf[0])),
            ap_hi=float((y[2] - y[1]) / (lnf[2] - lnf[1])))
    peak_beta = [betas[t]["beta"][jp, ip] for t in sorted(betas)]

    tgrid = np.logspace(np.log10(5.0), np.log10(300.0), 120)
    bgrid = np.linspace(-1.0, 3.5, 140)
    grid = chi2_grid(freqs, flux, eflux, tgrid, bgrid)
    a, b = np.unravel_index(np.argmin(grid), grid.shape)
    # Three fluxes and three parameters (amplitude, T_d, beta): no degrees of
    # freedom, so this chi2 is near zero by construction and tests nothing.
    # The 1 sigma contour below is what carries the information.
    print("   best (T_d, beta) on the aperture SED: %.1f K, %.2f "
          "(chi2 %.2f, 0 dof -- a solve, not a test)"
          % (tgrid[a], bgrid[b], grid[a, b]))
    ok = (grid - grid.min()) < 2.3
    print("   1 sigma range: T_d %.1f-%.1f K, beta %.2f-%.2f"
          % (tgrid[ok.any(axis=1)].min(), tgrid[ok.any(axis=1)].max(),
             bgrid[ok.any(axis=0)].min(), bgrid[ok.any(axis=0)].max()))

    print("\n=== CASA in-band alpha (nterms=2)")
    for band in [] if args.skip_casa else ("B7", "B9"):
        export_casa_alpha(band)
    print("   in-band alpha spans only the ~4-8% fractional bandwidth of one\n"
          "   band, so its error goes as (sigma/S)/(dnu/nu) and it is pulled\n"
          "   steep wherever the deconvolution leaves tt1 residuals.  Use it\n"
          "   as a consistency check on the band-to-band indices above, not\n"
          "   as a measurement in its own right.")

    print("\n=== writing maps to %s" % OUTDIR)
    products = [("alpha_3band.fits", idx["alpha"], "", "S ~ nu^alpha"),
                ("alpha_3band_error.fits", idx["ealpha"], "", ""),
                ("alpha_3band_chi2.fits", idx["chi2"], "", "1 dof"),
                ("alpha_92_337.fits", idx["alpha_lo"], "", ""),
                ("alpha_92_337_error.fits", idx["ealpha_lo"], "", ""),
                ("alpha_337_641.fits", idx["alpha_hi"], "", ""),
                ("alpha_337_641_error.fits", idx["ealpha_hi"], "", ""),
                ("alpha_curvature.fits", idx["curv"], "",
                 "alpha(337-641) - alpha(92-337)"),
                ("alpha_curvature_error.fits", idx["ecurv"], "", ""),
                ("beta_Tfree.fits", free["beta"], "", "3 points, 3 params"),
                ("Tdust_free.fits", free["tdust"], "K", "3 points, 3 params"),
                ("tau641_filling_unity.fits", tau_fill, "",
                 "tau_641 if the source fills the beam at the free-fit T_d"),
                ("tau641_required.fits", tau641, "",
                 "beta=%.2f, T_d=%.0f K" % (BETA_FIXED, tfid))]
    for t in sorted(betas):
        products += [("beta_T%03.0fK.fits" % t, betas[t]["beta"], "",
                      "thin, T_d=%.0f K" % t),
                     ("beta_T%03.0fK_error.fits" % t, betas[t]["ebeta"], "", ""),
                     ("beta_T%03.0fK_337_641.fits" % t, betas[t]["beta_hi"], "",
                      "thin, T_d=%.0f K, high pair" % t)]
    for name, data, bunit, comment in products:
        write_map(name, data, hdr, bunit, comment)
    print("   %d maps" % len(products))

    print("\n=== figures")
    map_figure(cube, idx, betas, free, tau641, tfid)
    sed_figure(freqs, flux, eflux, grid, tgrid, bgrid, beta_of_t, peak_beta)


if __name__ == "__main__":
    main()

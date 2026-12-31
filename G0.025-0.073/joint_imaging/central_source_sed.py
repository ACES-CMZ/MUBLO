#!/usr/bin/env python3
"""
SED of the compact central source, with the F480M detection attached to it.

This is deliberately separate from ``dust_beta_map.py`` and
``dust_surface_density.py``, which measure the MUBLO over a 1" aperture: the
whole arc plus its interior.  Here the aperture is one matched beam wide and
centred on the position where all three ALMA bands and the JWST F480M mosaic
show a compact source, and the working assumption -- set by the question this
script was written to answer -- is that the 4.8 um source and the millimetre
source are the same object.

What it does

1.  Photometers the compact 4.8 um source in the F480M mosaic: DAOStarFinder
    centroid, a 1 PSF FWHM aperture, a local annulus background, and an
    aperture correction measured from the curve of growth of isolated stars in
    the same field.  The MUBLO sits in a 4.8 um depression, so the annulus is
    fainter than the field, and the correction is measured rather than assumed.
2.  Photometers the same position in the three matched-beam ALMA continuum
    images (0.25" common beam, 0.05" pixels, 92.7 / 337 / 641 GHz).
3.  Fits a one-component dust model, Sigma_dust and T_d with the Ossenkopf &
    Henning (1994) mrn6 opacity supplying the frequency dependence, to the
    three ALMA points (1 degree of freedom), then asks what that model predicts
    at 4.8 um.
4.  Refits with the 4.8 um point included, so the chi2 of the single-component
    hypothesis is on the record rather than asserted.
5.  Computes tau at 4.8 um from the fitted dust surface density, which decides
    whether 4.8 um photons emitted inside the millimetre source could reach us.
6.  Treats the 4.8 um point as a second, hot component: for a grid of
    temperatures, the blackbody solid angle and radius that reproduce it, the
    implied luminosity, and what that component would contribute at 2.12, 8 and
    24 um against the Spitzer limits at this position.

Extinction

    The 4.8 um flux is corrected for foreground Galactic centre extinction
    using A_Ks and A_4.8/A_Ks as inputs (--ak, --a48).  Both are quoted from
    the literature rather than measured here, and the uncorrected flux is
    printed alongside so the effect of the choice is visible.

Caveats

*   A 0.25" aperture on the millimetre images is one beam across.  It contains
    the compact central source and whatever part of the surrounding arc is
    projected onto it; there is no local background subtraction, because the
    only available annulus is the arc itself.
*   The F480M source is 0.14" from the ALMA position, which is comparable to
    the F480M PSF FWHM (0.16").  ``jwst_counterpart_test.py`` gives the
    chance-alignment probability in this crowded field; nothing here tests
    whether the association is real.  It is the premise, not a result.
*   The Spitzer and Herschel values at this position are the local sky in a
    large beam, so they are upper limits on any point source, not detections.

Outputs
    png_figures/MUBLO_central_source_sed.{png,pdf}

Usage:
    python central_source_sed.py
    python central_source_sed.py --aperture 0.4 --ak 2.0
"""
import argparse
import os
import sys

import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.aperture import (CircularAnnulus, CircularAperture,
                                aperture_photometry)
from photutils.detection import DAOStarFinder
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import dust_beta_map as dbm  # noqa: E402
import dust_surface_density as dsd  # noqa: E402
import adopted_centre as ac  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
FIGDIR = os.path.join(config.ROOT, "png_figures")
MOSAICS = "/orange/adamginsburg/jwst/gc-treasury/mosaics"
DISTANCE = 8.2 * u.kpc

#: NIRCam pivot wavelengths and PSF FWHM.
FILTERS = {"F480M": dict(fname="f480m_mosaic.fits", pivot=4.828, fwhm=0.16),
           "F212N": dict(fname="f212n_mosaic.fits", pivot=2.121, fwhm=0.07)}

#: Aperture radius for the millimetre photometry, arcsec.  One matched beam.
APERTURE = 0.25

#: Foreground extinction toward the Galactic centre.  A_Ks from Schoedel et al.
#: (2010); the ratios follow the Fritz et al. (2011) Galactic centre law, which
#: is close to flat through the mid-infrared.  Both are inputs, not results.
AK = 2.42
A_OVER_AK = {"F480M": 0.43, "F212N": 1.00}

#: Local sky at the MUBLO position in the Spitzer and Herschel maps, in Jy,
#: measured in cell 31 of MUBLO_MultiwavelengthCutouts.ipynb as surface
#: brightness times beam area.  In a field this crowded these bound any point
#: source at the position; none of them is a detection of the MUBLO.
IR_LIMITS = {3.6: 0.0055, 4.5: 0.0067, 5.8: 0.0225, 8.0: 0.0525, 24.0: 1.250}

#: Temperatures at which the hot component is solved for.
T_HOT = (1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 10000.0)

SIGMA = const.sigma_sb.cgs.value


def jwst_photometry(key, ap_radius=None, r_in=0.5, r_out=0.9, box=20.0,
                    position=None):
    """Aperture photometry of the compact source at (or nearest) the ALMA position.

    With ``position`` the aperture is forced there.  Without it the nearest
    DAOStarFinder detection is used, which in this crowded field is a bright
    star ~1" away, not the faint compact source (about 5 sigma against the
    box-wide scatter, below the detection threshold).

    Returns the flux in Jy, its uncertainty, the centroid, and the curve of
    growth, all background-subtracted against a local annulus.
    """
    meta = FILTERS[key]
    ap_radius = meta["fwhm"] if ap_radius is None else ap_radius
    with fits.open(os.path.join(MOSAICS, meta["fname"]), memmap=True) as hl:
        w = WCS(hl[0].header).celestial
        cut = Cutout2D(np.squeeze(hl[0].data), COORD, box * u.arcsec, wcs=w,
                       copy=True)
    d = cut.data.astype("float64")
    w = cut.wcs
    pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
    sr_pix = ((pix * u.arcsec) ** 2).to(u.sr).value
    _, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)

    dao = DAOStarFinder(fwhm=meta["fwhm"] / pix, threshold=5.0 * std)
    tbl = dao(d - med)
    if tbl is None or len(tbl) == 0:
        return None
    sky = w.pixel_to_world(tbl["xcentroid"], tbl["ycentroid"])
    if position is None:
        sep = COORD.separation(sky).arcsec
        k = int(np.argmin(sep))
        xy = (float(tbl["xcentroid"][k]), float(tbl["ycentroid"][k]))
    else:
        xy = tuple(float(v) for v in w.world_to_pixel(position))
        sky = position.reshape(1) if position.isscalar else position
        sep = np.array([COORD.separation(position).arcsec])
        k = 0

    ann = CircularAnnulus(xy, r_in=r_in / pix, r_out=r_out / pix)
    mask = ann.to_mask(method="center").to_image(d.shape).astype(bool)
    _, bkg, bkg_std = sigma_clipped_stats(d[mask], sigma=3.0)

    def in_ap(r):
        ap = CircularAperture(xy, r=r / pix)
        tot = float(aperture_photometry(d, ap)["aperture_sum"][0])
        return (tot - bkg * ap.area) * sr_pix * 1e6, ap.area

    cog = {r: in_ap(r)[0] for r in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
           if r <= ap_radius * 12}
    flux, area = in_ap(ap_radius)
    # background scatter over the aperture plus the uncertainty on the annulus
    # median itself, which is what moves a faint source in a depressed field
    err = np.hypot(bkg_std * np.sqrt(area), bkg_std * area / np.sqrt(mask.sum()))
    err = err * sr_pix * 1e6
    apcor, napcor = star_aperture_correction(d, tbl, pix, meta["fwhm"],
                                             ap_radius)
    return dict(flux=flux, err=err, apcor=apcor, napcor=napcor, xy=xy, pix=pix,
                sep=float(sep[k]), sky=sky[k], bkg=bkg, bkg_std=bkg_std,
                field_med=med, cog=cog, ap_radius=ap_radius, data=d, wcs=w)


def forced_photometry(key, position, ap_radius=None, r_in=0.5, r_out=0.9,
                      box=20.0, isolation=0.6):
    """Aperture photometry at a fixed sky position, detection or not.

    Used for F212N, where the question is what the 4.8 um source contributes
    at 2.12 um rather than whether anything is detected there.
    """
    meta = FILTERS[key]
    ap_radius = meta["fwhm"] if ap_radius is None else ap_radius
    with fits.open(os.path.join(MOSAICS, meta["fname"]), memmap=True) as hl:
        w = WCS(hl[0].header).celestial
        cut = Cutout2D(np.squeeze(hl[0].data), COORD, box * u.arcsec, wcs=w,
                       copy=True)
    d = cut.data.astype("float64")
    w = cut.wcs
    pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
    sr_pix = ((pix * u.arcsec) ** 2).to(u.sr).value
    xy = tuple(float(v) for v in w.world_to_pixel(position))

    ann = CircularAnnulus(xy, r_in=r_in / pix, r_out=r_out / pix)
    mask = ann.to_mask(method="center").to_image(d.shape).astype(bool)
    _, bkg, bkg_std = sigma_clipped_stats(d[mask], sigma=3.0)
    apr = CircularAperture(xy, r=ap_radius / pix)
    tot = float(aperture_photometry(d, apr)["aperture_sum"][0])
    flux = (tot - bkg * apr.area) * sr_pix * 1e6
    err = np.hypot(bkg_std * np.sqrt(apr.area),
                   bkg_std * apr.area / np.sqrt(mask.sum())) * sr_pix * 1e6

    _, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    dao = DAOStarFinder(fwhm=meta["fwhm"] / pix, threshold=5.0 * std)
    tbl = dao(d - med)
    apcor, napcor = (1.0, 0)
    if tbl is not None and len(tbl):
        apcor, napcor = star_aperture_correction(d, tbl, pix, meta["fwhm"],
                                                 ap_radius,
                                                 isolation=isolation)
    return dict(flux=flux, err=err, apcor=apcor, napcor=napcor,
                ap_radius=ap_radius, bkg=bkg, field_med=med)


def star_aperture_correction(d, tbl, pix, fwhm, ap_radius, r_total=1.0,
                             isolation=1.2, nmax=15):
    """Curve-of-growth correction from isolated stars in the same cutout.

    Returns f(r_total) / f(ap_radius), so multiplying the small-aperture flux
    by it gives the flux inside r_total.  Only stars with no neighbour inside
    ``isolation`` arcsec are used, and the median over them is taken.
    """
    x = np.asarray(tbl["xcentroid"], dtype="float64")
    y = np.asarray(tbl["ycentroid"], dtype="float64")
    flux = np.asarray(tbl["flux"], dtype="float64")
    keep = []
    order = np.argsort(-flux)
    for i in order:
        dd = np.hypot(x - x[i], y - y[i]) * pix
        dd[i] = np.inf
        if dd.min() < isolation:
            continue
        # stay clear of the frame edge and of the MUBLO itself
        if not (r_total / pix + 2 < x[i] < d.shape[1] - r_total / pix - 2):
            continue
        if not (r_total / pix + 2 < y[i] < d.shape[0] - r_total / pix - 2):
            continue
        keep.append(i)
        if len(keep) >= nmax:
            break
    ratios = []
    for i in keep:
        ann = CircularAnnulus((x[i], y[i]), r_in=1.3 / pix, r_out=1.8 / pix)
        m = ann.to_mask(method="center").to_image(d.shape).astype(bool)
        _, bkg, _ = sigma_clipped_stats(d[m], sigma=3.0)
        vals = []
        for r in (ap_radius, r_total):
            ap = CircularAperture((x[i], y[i]), r=r / pix)
            tot = float(aperture_photometry(d, ap)["aperture_sum"][0])
            vals.append(tot - bkg * ap.area)
        if vals[0] > 0 and vals[1] > 0:
            ratios.append(vals[1] / vals[0])
    if not ratios:
        return 1.0, 0
    return float(np.median(ratios)), len(ratios)


def alma_photometry(freqs, cube, rms, hdr, centre_xy, aperture):
    """Flux in a circular aperture on the matched continuum images, in Jy."""
    cell = dbm.CELL_ARCSEC
    beam_pix = (np.pi / (4 * np.log(2)) * (hdr["BMAJ"] * 3600.0) ** 2
                / cell ** 2)
    ny, nx = cube.shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    rad = np.hypot(xx - centre_xy[0], yy - centre_xy[1]) * cell
    sel = (rad < aperture) & np.all(np.isfinite(cube), axis=0)
    flux = np.array([np.nansum(c[sel]) / beam_pix for c in cube])
    nbeam = sel.sum() / beam_pix
    eflux = np.hypot(rms * np.sqrt(nbeam), dbm.CALFRAC * flux)
    # fraction of an unresolved source inside the aperture, for a Gaussian beam
    frac = 1.0 - np.exp(-4.0 * np.log(2.0)
                        * (aperture / (hdr["BMAJ"] * 3600.0)) ** 2)
    return flux, eflux, int(sel.sum()), beam_pix, frac


def fit_dust(freqs, flux, eflux, kappa_nu, omega_sr):
    """Sigma_dust and T_d for a source of solid angle ``omega_sr``.

        S_nu = Omega [B_nu(T_d) - B_nu(T_CMB)] [1 - exp(-kappa_nu Sigma)]

    Two parameters against however many points are passed in.
    """
    kap = kappa_nu(freqs)

    def model(p):
        s, t = np.exp(p[0]), np.exp(p[1])
        return (dbm.delta_planck(freqs, t) * -np.expm1(-kap * s)
                * omega_sr * 1e23)

    out = least_squares(lambda p: (model(p) - flux) / eflux,
                        [np.log(0.05), np.log(20.0)], max_nfev=8000,
                        bounds=([np.log(1e-8), np.log(2.8)],
                                [np.log(1e4), np.log(2000.0)]))
    sigma, tdust = float(np.exp(out.x[0])), float(np.exp(out.x[1]))
    jac = out.jac
    cov = np.linalg.pinv(jac.T @ jac)
    return dict(sigma=sigma, tdust=tdust, chi2=float(2.0 * out.cost),
                dof=len(flux) - 2, model=model(out.x), tau=kap * sigma,
                esigma=sigma * float(np.sqrt(abs(cov[0, 0]))),
                etdust=tdust * float(np.sqrt(abs(cov[1, 1]))))


def dust_prediction(nu, sigma, tdust, kappa_nu, omega_sr):
    """What a fitted dust component produces at an arbitrary frequency, in Jy."""
    kap = np.atleast_1d(kappa_nu(np.atleast_1d(nu)))
    return (dbm.delta_planck(np.atleast_1d(nu), tdust) * -np.expm1(-kap * sigma)
            * omega_sr * 1e23)


def hot_component(nu48, s48, temperatures, distance):
    """Blackbody solid angle, radius and luminosity reproducing one flux."""
    rows = []
    d_cm = distance.to(u.cm).value
    for t in temperatures:
        omega = s48 / 1e23 / dbm.planck(nu48, t)          # sr
        radius = np.sqrt(omega / np.pi) * d_cm            # cm
        lum = 4 * np.pi * radius ** 2 * SIGMA * t ** 4
        rows.append(dict(t=t, omega=float(omega),
                         radius_rsun=float(radius / const.R_sun.cgs.value),
                         radius_au=float((radius * u.cm).to(u.au).value),
                         lum_lsun=float(lum / const.L_sun.cgs.value)))
    return rows


def extinction_factor(key, ak):
    """Linear correction factor for foreground extinction in one filter."""
    return 10.0 ** (0.4 * ak * A_OVER_AK[key])


def figure(wl, flux, eflux, labels, cold, kappa_nu, omega_sr, hot, s48,
           s48_dered, nu48, limits, out, lim212=None):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    lam = np.geomspace(1.0, 5000.0, 600)
    nus = (lam * u.um).to(u.Hz, u.spectral()).value

    for ax, right in zip(axes, (False, True)):
        cold_curve = dust_prediction(nus, cold["sigma"], cold["tdust"],
                                     kappa_nu, omega_sr)
        ax.plot(lam, cold_curve * 1e3, "-", color=fs.COLOR["dust"],
                label="dust: $T_d$=%.1f K, $\\Sigma$=%.3f g cm$^{-2}$"
                      % (cold["tdust"], cold["sigma"]))
        for row, ls in zip(hot, ("-", "--", "-.", ":", (0, (3, 1, 1, 1)),
                                 (0, (1, 1)))):
            bb = dbm.planck(nus, row["t"]) * row["omega"] * 1e23
            ax.plot(lam, bb * 1e3, linestyle=ls, lw=0.9, color="0.45",
                    zorder=-4,
                    label=("blackbody, %.0f K, %.1f $R_\\odot$"
                           % (row["t"], row["radius_rsun"])) if right else None)
        ax.errorbar(wl, np.array(flux) * 1e3, yerr=np.array(eflux) * 1e3,
                    fmt="s", color=fs.COLOR["S"], mec="k", ms=7, zorder=5,
                    label="ALMA, %.2f\" aperture" % APERTURE)
        ax.plot([(const.c.value / nu48) * 1e6], [s48 * 1e3], "o",
                color=fs.COLOR["Si"], mec="k", ms=8, zorder=6,
                label="F480M, observed")
        ax.plot([(const.c.value / nu48) * 1e6], [s48_dered * 1e3], "o",
                mfc="none", color=fs.COLOR["Si"], mec=fs.COLOR["Si"],
                ms=11, zorder=6, label="F480M, dereddened")
        ax.plot(list(limits), [v * 1e3 for v in limits.values()], "v",
                mfc="none", mec="k", ls="none", label="Spitzer sky (limits)")
        if lim212 is not None:
            ax.plot([FILTERS["F212N"]["pivot"]], [lim212 * 1e3], "v",
                    color=fs.COLOR["Si"], mfc="none", ms=8,
                    label="F212N, 3$\\sigma$ limit")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"wavelength ($\mu$m)")
        ax.grid(False)
    axes[0].set_ylabel("flux density (mJy)")
    axes[0].set_xlim(300, 5000)
    axes[0].set_ylim(1e-2, 1e3)
    axes[0].set_title("millimetre: one dust component, %d dof"
                      % cold["dof"], fontsize=10)
    axes[1].set_xlim(1.0, 4000)
    axes[1].set_ylim(1e-5, 1e4)
    axes[1].set_title("the 4.8 $\\mu$m point needs a second component",
                      fontsize=10)
    axes[1].legend(fontsize=7, loc="lower left", framealpha=0.9, ncol=2)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--aperture", type=float, default=APERTURE,
                    help="millimetre aperture radius, arcsec")
    ap.add_argument("--table", default=dsd.DEFAULT_TABLE, choices=dsd.ICE_FREE,
                    help="Ossenkopf & Henning opacity table")
    ap.add_argument("--ak", type=float, default=AK,
                    help="foreground A_Ks toward the Galactic centre, mag")
    ap.add_argument("--f212-aperture", type=float, default=0.20,
                    help="F212N aperture radius, arcsec.  Larger than the "
                         "0.07\" PSF because F212N and F480M are registered "
                         "independently and sit ~0.05-0.13\" apart")
    ap.add_argument("--nearest-detection", action="store_true",
                    help="use the nearest 5-sigma DAOStarFinder source instead "
                         "of forcing the F480M and millimetre apertures on the "
                         "adopted compact-source position (this picks a bright "
                         "star ~1\" away)")
    args = ap.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)

    print("=== F480M photometry")
    phot = jwst_photometry("F480M", position=None if args.nearest_detection
                           else ac.CENTRE)
    if phot is None:
        raise SystemExit("no F480M source found near the MUBLO")
    corr = phot["apcor"]
    s48_ap = phot["flux"]
    s48 = s48_ap * corr
    e48 = phot["err"] * corr
    fex = extinction_factor("F480M", args.ak)
    s48_dered = s48 * fex
    print("   source %.3f\" from the ALMA position, at %s"
          % (phot["sep"], phot["sky"].to_string("hmsdms", precision=3)))
    print("   field median %.1f MJy/sr, local annulus %.1f MJy/sr "
          "(the MUBLO sits in a 4.8 um depression)"
          % (phot["field_med"], phot["bkg"]))
    print("   r=%.2f\" aperture: %.4f +/- %.4f mJy"
          % (phot["ap_radius"], s48_ap * 1e3, phot["err"] * 1e3))
    print("   aperture correction to 1.0\": %.2f from %d isolated stars"
          % (corr, phot["napcor"]))
    print("   corrected:            %.4f +/- %.4f mJy" % (s48 * 1e3, e48 * 1e3))
    print("   dereddened (A_Ks=%.2f, A_4.8/A_Ks=%.2f -> A_4.8=%.2f mag): "
          "%.4f mJy" % (args.ak, A_OVER_AK["F480M"],
                        args.ak * A_OVER_AK["F480M"], s48_dered * 1e3))

    print("\n=== F212N at the same position")
    p212 = forced_photometry("F212N", phot["sky"],
                             ap_radius=args.f212_aperture)
    s212 = p212["flux"] * p212["apcor"]
    e212 = p212["err"] * p212["apcor"]
    print("   forced r=%.2f\" aperture: %+.4f +/- %.4f mJy "
          "(aperture correction %.2f from %d stars)"
          % (p212["ap_radius"], s212 * 1e3, e212 * 1e3, p212["apcor"],
             p212["napcor"]))
    print("   %s"
          % ("detected at %.1f sigma" % (s212 / e212) if s212 > 3 * e212
             else "no detection; 3 sigma limit %.4f mJy" % (3 * e212 * 1e3)))

    print("\n=== millimetre photometry, r=%.2f\" aperture" % args.aperture)
    freqs, cube, rms, hdr = dbm.load_bands()
    ny, nx = cube.shape[1:]
    centre = (nx / 2 - 0.5, ny / 2 - 0.5)
    if True:
        w = WCS(hdr).celestial
        centre = tuple(float(v) for v in w.world_to_pixel(phot["sky"]))
        print("   aperture centred on the F480M source (%.2f, %.2f px)"
              % centre)
    flux, eflux, npix, beam_pix, frac = alma_photometry(
        freqs, cube, rms, hdr, centre, args.aperture)
    for f, s, e in zip(freqs, flux, eflux):
        print("   %7.1f GHz  %9.3f +/- %6.3f mJy"
              % (f / 1e9, s * 1e3, e * 1e3))
    print("   %d pixels, %.1f beams; an unresolved source would put %.0f%% of "
          "its flux inside this aperture" % (npix, npix / beam_pix, 100 * frac))

    omega = (np.pi * (args.aperture * u.arcsec).to(u.rad).value ** 2)
    kappa_nu = dsd.kappa_of(args.table)

    print("\n=== one dust component, three ALMA bands (1 dof)")
    cold = fit_dust(freqs, flux, eflux, kappa_nu, omega)
    print("   T_d    = %6.2f +/- %.2f K" % (cold["tdust"], cold["etdust"]))
    print("   Sigma  = %6.4f +/- %.4f g cm^-2 (dust)"
          % (cold["sigma"], cold["esigma"]))
    print("   tau    = %s" % ", ".join("%.3f" % t for t in cold["tau"]))
    print("   chi2   = %.2f for %d dof" % (cold["chi2"], cold["dof"]))
    mass = (cold["sigma"] * u.g / u.cm ** 2 * omega * u.sr
            * DISTANCE ** 2).to(u.Msun, u.dimensionless_angles())
    print("   dust mass in the aperture: %.3f Msun" % mass.value)

    nu48 = (FILTERS["F480M"]["pivot"] * u.um).to(u.Hz, u.spectral()).value
    pred48 = float(dust_prediction(nu48, cold["sigma"], cold["tdust"],
                                   kappa_nu, omega)[0])
    print("\n=== what that dust predicts at 4.8 um")
    print("   predicted %.3e mJy against %.4f mJy observed"
          % (pred48 * 1e3, s48 * 1e3))
    print("   ratio observed/predicted: %.3e" % (s48 / pred48)
          if pred48 > 0 else "   predicted flux underflows to zero")
    tau48 = float(np.atleast_1d(kappa_nu(np.atleast_1d(nu48)))[0]
                  * cold["sigma"])
    print("   kappa(4.8 um) = %.0f cm^2/g -> tau = %.1f through the fitted "
          "column" % (float(np.atleast_1d(kappa_nu(np.atleast_1d(nu48)))[0]),
                      tau48))
    print("   a 4.8 um photon emitted at the centre of this column is "
          "attenuated by e^-tau = %.2e" % np.exp(-tau48))

    print("\n=== all four points, one dust component (2 dof)")
    f4 = np.append(freqs, nu48)
    s4 = np.append(flux, s48)
    e4 = np.append(eflux, e48)
    both = fit_dust(f4, s4, e4, kappa_nu, omega)
    print("   T_d = %.2f K, Sigma = %.4f g cm^-2, chi2 = %.3e for %d dof"
          % (both["tdust"], both["sigma"], both["chi2"], both["dof"]))
    print("   per-point residuals in sigma: %s"
          % ", ".join("%.1f" % r for r in (both["model"] - s4) / e4))

    print("\n=== the 4.8 um point as a separate hot component")
    print("   (blackbody reproducing %.4f mJy dereddened, at %.1f kpc)"
          % (s48_dered * 1e3, DISTANCE.to(u.kpc).value))
    hot = hot_component(nu48, s48_dered, T_HOT, DISTANCE)
    # the 2.12 um column is what the same blackbody would look like after the
    # foreground reddening already applied to the 4.8 um point, so it can be
    # compared directly with the measured F212N flux
    f212 = extinction_factor("F212N", args.ak)
    print("   %8s %11s %10s %12s %14s %s"
          % ("T (K)", "R (Rsun)", "R (AU)", "L (Lsun)",
             "F212N pred", "8/24 um (mJy)"))
    for row in hot:
        preds = []
        for lam in (8.0, 24.0):
            nu = (lam * u.um).to(u.Hz, u.spectral()).value
            preds.append(dbm.planck(nu, row["t"]) * row["omega"] * 1e23 * 1e3)
        nu212 = (FILTERS["F212N"]["pivot"] * u.um).to(u.Hz, u.spectral()).value
        p212pred = (dbm.planck(nu212, row["t"]) * row["omega"] * 1e23 * 1e3
                    / f212)
        print("   %8.0f %11.2f %10.4f %12.3g %12.4f   %s"
              % (row["t"], row["radius_rsun"], row["radius_au"],
                 row["lum_lsun"], p212pred,
                 ", ".join("%.3g" % p for p in preds)))
    print("   F212N pred is the reddened prediction, to compare with the "
          "%+.4f +/- %.4f mJy measured above" % (s212 * 1e3, e212 * 1e3))
    lim212 = max(3.0 * e212, s212 + 3.0 * e212)
    print("\n=== extra extinction the F212N non-detection requires")
    print("   a bare photosphere behind the foreground screen alone would be "
          "seen at 2.12 um; it is not, so the source carries local dust on "
          "top of A_Ks=%.2f" % args.ak)
    for row in hot:
        nu212 = (FILTERS["F212N"]["pivot"] * u.um).to(u.Hz, u.spectral()).value
        p212pred = (dbm.planck(nu212, row["t"]) * row["omega"] * 1e23
                    / extinction_factor("F212N", args.ak))
        extra = 2.5 * np.log10(p212pred / lim212)
        print("   %6.0f K: predicted %.4f mJy vs 3 sigma limit %.4f mJy "
              "-> A_2.12 > %.1f mag of local extinction"
              % (row["t"], p212pred * 1e3, lim212 * 1e3, extra))
    print("   Spitzer sky at this position, in mJy: %s"
          % ", ".join("%.1f um %.1f" % (k, v * 1e3)
                      for k, v in sorted(IR_LIMITS.items())))

    wl = [float((const.c.value / f) * 1e6) for f in freqs]
    out = os.path.join(FIGDIR, "MUBLO_central_source_sed")
    figure(wl, flux, eflux, ["B3", "B7", "B9"], cold, kappa_nu, omega, hot,
           s48, s48_dered, nu48, IR_LIMITS, out, lim212=lim212)
    print("\n=== wrote %s.{png,pdf}" % out)


if __name__ == "__main__":
    main()

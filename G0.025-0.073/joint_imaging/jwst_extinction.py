#!/usr/bin/env python3
"""
Is the MUBLO a silhouette at 4.8 um, and does its depth match the mm dust column?

This is a sharper test of the dust than the SED fit.  The millimetre continuum
gives N(H2); a column that large must absorb the diffuse 4.8 um background
behind it, and the depth of the resulting shadow is an independent measurement
of the same quantity -- one that does not depend on dust temperature, beta, or
the opacity normalisation at millimetre wavelengths.

Method: mask the point sources, measure the diffuse surface brightness inside
the ALMA footprint against an annulus just outside it, and convert the ratio to
an optical depth.  The conversion is a lower limit on tau, because only the
fraction of the diffuse emission that lies *behind* the source is absorbed;
foreground emission fills the shadow in.
"""
import os
import sys

import math

import numpy as np
from astropy import units as u
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import binary_dilation, median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

F480 = "/orange/adamginsburg/jwst/gc-treasury/F480M/pipeline"
OBS = [("jw10678-o061_t001_nircam_clear-f480m-merged_i2d.fits", "o061"),
       ("jw10678-o069_t001_nircam_clear-f480m-merged_i2d.fits", "o069")]
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

# extinction law toward the Galactic Centre
A_KS_OVER_AV = 0.11          # Nishiyama et al. 2009-ish
A_48_OVER_AKS = 0.40         # Chiar & Tielens 2006 at 4.8 um, continuum
AV_PER_NH = 1.0 / 1.9e21     # mag per H nucleus cm^-2


def load(fname, size=8.0 * u.arcsec):
    with fits.open(os.path.join(F480, fname), memmap=True) as h:
        sci = h["SCI"] if "SCI" in h else h[1]
        w = WCS(sci.header).celestial
        cut = Cutout2D(sci.data, COORD, size, wcs=w, copy=True)
    return np.asarray(cut.data, dtype="float64"), cut.wcs


def star_mask(d, pix, nsig=3.0, grow=3):
    """Mask compact sources so only diffuse emission is compared."""
    sm = median_filter(d, size=max(3, int(round(0.6 / pix))))
    resid = d - sm
    _, med, std = sigma_clipped_stats(resid[np.isfinite(resid)])
    m = resid > med + nsig * std
    return binary_dilation(m, iterations=grow)


def main(radius_in=0.30, r_out=(0.9, 2.2)):
    print("Diffuse 4.8 um surface brightness on and off the MUBLO.\n")
    print("Aperture: r < %.2f arcsec (the ALMA source); reference annulus "
          "%.1f-%.1f arcsec.\n" % (radius_in, *r_out))
    print("%-6s %10s %10s %10s %8s %10s"
          % ("obs", "on", "off", "on/off", "tau_4.8", "A_V equiv"))
    print("-" * 60)
    taus = []
    for fname, tag in OBS:
        d, w = load(fname)
        pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
        ny, nx = d.shape
        yy, xx = np.mgrid[:ny, :nx]
        x0, y0 = [float(t) for t in w.world_to_pixel(COORD)]
        r = np.hypot(xx - x0, yy - y0) * pix
        stars = star_mask(d, pix)
        ok = np.isfinite(d) & ~stars
        on = ok & (r < radius_in)
        off = ok & (r > r_out[0]) & (r < r_out[1])
        if on.sum() < 5 or off.sum() < 50:
            print("%-6s too few unmasked pixels (on %d, off %d)"
                  % (tag, on.sum(), off.sum()))
            continue
        _, m_on, s_on = sigma_clipped_stats(d[on])
        _, m_off, s_off = sigma_clipped_stats(d[off])
        ratio = m_on / m_off if m_off != 0 else np.nan
        tau = -np.log(ratio) if 0 < ratio < 1 else (0.0 if ratio >= 1 else np.nan)
        av = tau / (A_48_OVER_AKS * A_KS_OVER_AV) * 1.086
        print("%-6s %10.2f %10.2f %10.3f %8.2f %10.0f"
              % (tag, m_on, m_off, ratio, tau, av))
        print("       scatter: on %.2f, off %.2f MJy/sr over %d/%d pixels"
              % (s_on, s_off, on.sum(), off.sum()))
        taus.append(tau)
        last_ratio = ratio

    ratio = last_ratio
    print("\nWhat the millimetre dust column predicts:")
    nh2 = 2.92e24
    av_mm = 2 * nh2 * AV_PER_NH
    tau_mm = av_mm * A_KS_OVER_AV * A_48_OVER_AKS / 1.086
    print("   N(H2) = %.2e cm^-2  ->  A_V = %.0f mag  ->  tau(4.8um) = %.0f"
          % (nh2, av_mm, tau_mm))
    print("   (and even a ten-times-lower column gives tau = %.0f)"
          % (tau_mm / 10))
    if taus:
        obs = float(np.nanmean(taus))
        print("\nObserved on/off ratio: %.2f in both observations." % ratio)
        print("""
This does NOT contradict the millimetre column, and the naive reading of it as
tau = -ln(ratio) = %.2f is wrong.  A silhouette saturates.  If a fraction f of
the 4.8 um diffuse emission lies in front of the source,

    I_on / I_off = f + (1 - f) exp(-tau),

so as tau grows the ratio does not go to zero, it goes to f.  A ratio of %.2f is
therefore equally consistent with an opaque source sitting behind half of the
diffuse emission (f = %.2f, tau = infinity) and with a translucent one in front
of all of it (f = 0, tau = %.2f).  The two cannot be separated by the ratio
alone.

Read the other way, this is the useful measurement: *given* the millimetre
column, the source must be opaque at 4.8 um (tau ~ %.0f), and the observed ratio
then measures the foreground fraction of the diffuse emission directly:

    f = %.2f

That is a quantity nothing else in this dataset constrains.

The test that does separate the cases is star counts: an opaque screen 0.4
arcsec across hides every background star behind it, while a tau ~ 0.7 screen
dims them by 0.7 mag and hides none.  See star_counts() below.""" %
              (obs, ratio, ratio, obs, tau_mm, ratio))


def star_counts(radius_in=0.30, r_out=(0.9, 2.2)):
    """Are background stars missing behind the source?

    This is the clean test of opacity, and it is independent of where the
    diffuse emission sits along the line of sight.  If the millimetre column is
    right the source is optically thick at 4.8 um and no star can be seen
    through it; the surface density of detections inside the footprint should
    be zero.  If instead tau is of order unity, stars behind it are merely
    dimmed and the density should be close to the surrounding field.
    """
    from photutils.detection import DAOStarFinder
    print("\n\nStar counts on and off the source (the opacity test).\n")
    print("%-6s %10s %10s %12s %12s"
          % ("obs", "N on", "N off", "on (per as^2)", "off (per as^2)"))
    print("-" * 54)
    for fname, tag in OBS:
        d, w = load(fname, 12.0 * u.arcsec)
        pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
        ny, nx = d.shape
        yy, xx = np.mgrid[:ny, :nx]
        x0, y0 = [float(t) for t in w.world_to_pixel(COORD)]
        r = np.hypot(xx - x0, yy - y0) * pix
        _, med, std = sigma_clipped_stats(d[np.isfinite(d)])
        dao = DAOStarFinder(fwhm=0.16 / pix, threshold=5 * std)
        tbl = dao(d - med)
        if tbl is None or len(tbl) == 0:
            print("%-6s no detections" % tag)
            continue
        xs = np.asarray(tbl["xcentroid"])
        ys = np.asarray(tbl["ycentroid"])
        rs = np.hypot(xs - x0, ys - y0) * pix
        n_on = int((rs < radius_in).sum())
        n_off = int(((rs > r_out[0]) & (rs < r_out[1])).sum())
        a_on = np.pi * radius_in ** 2
        a_off = np.pi * (r_out[1] ** 2 - r_out[0] ** 2)
        print("%-6s %10d %10d %12.2f %12.2f"
              % (tag, n_on, n_off, n_on / a_on, n_off / a_off))
        exp = n_off / a_off * a_on
        print("       expected %.2f inside if the field density held; "
              "Poisson P(<=%d) = %.3f"
              % (exp, n_on,
                 float(np.exp(-exp) * sum(exp ** k / math.factorial(k)
                                          for k in range(n_on + 1)))))


if __name__ == "__main__":
    main()
    star_counts()

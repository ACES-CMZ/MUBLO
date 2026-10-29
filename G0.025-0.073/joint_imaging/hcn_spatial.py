#!/usr/bin/env python3
"""
Where is HCN 1-0, relative to the sulphur emission?

The excitation analysis places a matched-filter upper limit on HCN 1-0 at the
position of the MUBLO and finds nothing.  That is a statement about one line of
sight.  It does not say HCN is absent from the surrounding gas, and if HCN
avoids the MUBLO while surrounding it, the geometry matters more than the
limit does: a cavity in a hydrogen-bearing tracer around a source bright in
sulphur-bearing tracers is a different situation from a source sitting in gas
that has no HCN anywhere.

This makes moment-0 maps of HCN 1-0 and of the sulphur lines from the same
Band 3 cubes over the same velocity range, on the same grid, and compares them:

*   Is HCN detected anywhere in the field, and at what velocities?
*   Is the HCN emission spatially coincident with SO/CS, offset from it, or
    arranged around it?
*   How does the HCN brightness at the MUBLO compare with the HCN brightness a
    beam or two away?

Band 3 spw27 carries HCN 1-0; spw31 carries SO 3(2)-2(1) and spw29 CS 2-1, so
all three come from the same execution and share a uv coverage.
"""
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
VSYS = 45.0
NARROW = 60.0        # |v-VSYS| < NARROW: ambient cloud velocities
BROAD = (60.0, 220.0)  # the MUBLO's broad component only
HALF = 6.0           # arcsec half-width of the cutout
KEYS = ["HCN10", "SO32", "CS21", "SO2211"]


def cube_moment(key, vlo, vhi):
    """Moment 0 in K km/s over |v - VSYS| in [vlo, vhi], both signs."""
    meta = mmc.LINES[key]
    with fits.open(meta["path"]) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
    while data.ndim > 3:
        data = data[0]
    nu = (hdr["CRVAL3"] + (np.arange(hdr["NAXIS3"]) + 1 - hdr["CRPIX3"])
          * hdr["CDELT3"])
    rest = meta["restfreq"].to(u.Hz).value
    vel = (rest - nu) / rest * 299792.458
    beam = radio_beam.Beam.from_fits_header(hdr)
    jtok = beam.jtok(nu.mean() * u.Hz).value
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(t) for t in wcs.world_to_pixel(COORD)]
    h = int(HALF / pix)
    xs, xe = max(0, int(x) - h), min(data.shape[2], int(x) + h)
    ys, ye = max(0, int(y) - h), min(data.shape[1], int(y) + h)
    sub = data[:, ys:ye, xs:xe].astype("float64") * jtok

    dv = abs(np.median(np.diff(vel)))
    sel = (np.abs(vel - VSYS) >= vlo) & (np.abs(vel - VSYS) < vhi)
    linefree = np.abs(vel - VSYS) > 300.0
    if linefree.sum() < 10:
        linefree = np.abs(vel - VSYS) > 250.0
    base = np.nanmedian(sub[linefree], axis=0)
    mom = np.nansum(sub[sel] - base, axis=0) * dv
    rms_chan = np.nanstd(sub[linefree], axis=0)
    emom = rms_chan * dv * np.sqrt(sel.sum())
    return dict(mom=mom, emom=emom, x=x - xs, y=y - ys, pix=pix, beam=beam,
                nchan=int(sel.sum()), key=key)


def report(m, label):
    mom, emom = m["mom"], m["emom"]
    snr = mom / emom
    ny, nx = mom.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - m["x"], yy - m["y"]) * m["pix"]
    bm = m["beam"].major.to(u.arcsec).value
    on = r < max(bm, 0.3)
    near = (r > 0.6) & (r < 2.0)
    out = (r > 2.0) & (r < 5.0)
    print("  %-10s %-8s  on-source %6.1f K km/s (%5.1f sigma) | "
          "0.6-2\" %6.1f | 2-5\" %6.1f | field max %6.1f sigma"
          % (label, m["key"], np.nanmean(mom[on]), np.nanmean(snr[on]),
             np.nanmean(mom[near]), np.nanmean(mom[out]), np.nanmax(snr)))
    return dict(on=float(np.nanmean(mom[on])), near=float(np.nanmean(mom[near])),
                out=float(np.nanmean(mom[out])), snr_on=float(np.nanmean(snr[on])),
                snrmax=float(np.nanmax(snr)), mom=mom, snr=snr, r=r, m=m)


def main():
    print("HCN 1-0 versus the sulphur lines, Band 3, same execution and uv "
          "coverage.\n")
    store = {}
    for vlo, vhi, tag in [(0.0, NARROW, "ambient (|v-vsys| < %.0f)" % NARROW),
                          (BROAD[0], BROAD[1],
                           "broad only (%.0f-%.0f)" % BROAD)]:
        print("%s:" % tag)
        for key in KEYS:
            if key not in mmc.LINES:
                continue
            m = cube_moment(key, vlo, vhi)
            store[(key, tag)] = report(m, tag.split()[0])
        print()

    # the specific claim: HCN present around the source but not on it
    amb = [k for k in store if k[0] == "HCN10" and k[1].startswith("ambient")]
    if amb:
        s = store[amb[0]]
        print("HCN 1-0 at ambient velocities:")
        print("  on source        %8.1f K km/s (%.1f sigma)" % (s["on"], s["snr_on"]))
        print("  0.6-2\" annulus   %8.1f" % s["near"])
        print("  2-5\" annulus     %8.1f" % s["out"])
        if s["near"] != 0:
            print("  on/annulus ratio %8.2f" % (s["on"] / s["near"]))
        print("  -> %s" % ("HCN is suppressed toward the source relative to its "
                           "surroundings" if s["on"] < 0.7 * s["near"] else
                           "HCN toward the source is comparable to its "
                           "surroundings"))


if __name__ == "__main__":
    main()


def where(key, vlo=0.0, vhi=NARROW, smooth_arcsec=0.5):
    """Where in the field is the emission, and how far from the source?

    A single aperture at the source answers only whether the species is there.
    The claim to test is spatial: that HCN appears around the MUBLO but not on
    it.  This smooths the moment map to a common resolution, finds the peaks,
    and reports their offsets from the source.
    """
    from scipy.ndimage import gaussian_filter, maximum_filter
    m = cube_moment(key, vlo, vhi)
    mom, emom = m["mom"], m["emom"]
    sig = smooth_arcsec / m["pix"] / 2.355
    sm = gaussian_filter(np.nan_to_num(mom), sig)
    sme = gaussian_filter(np.nan_to_num(emom), sig) / np.sqrt(2 * np.pi * sig ** 2)
    snr = np.where(sme > 0, sm / np.maximum(sme, 1e-12), 0.0)
    ny, nx = snr.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - m["x"], yy - m["y"]) * m["pix"]

    peaks = (snr == maximum_filter(snr, size=int(1.0 / m["pix"]))) & (snr > 4)
    print("  %s over %s: %d peaks above 4 sigma after %.1f\" smoothing"
          % (key, "|v-vsys|<%.0f" % vhi if vlo == 0 else "%.0f-%.0f" % (vlo, vhi),
             peaks.sum(), smooth_arcsec))
    ys, xs = np.where(peaks)
    order = np.argsort(-snr[ys, xs])
    for k in order[:6]:
        dr = r[ys[k], xs[k]]
        de = -(xs[k] - m["x"]) * m["pix"]
        dn = (ys[k] - m["y"]) * m["pix"]
        print("     %5.1f sigma at (%+.2f, %+.2f)\" -> %.2f\" from the source"
              % (snr[ys[k], xs[k]], de, dn, dr))
    for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)]:
        sel = (r >= lo) & (r < hi)
        if sel.sum():
            print("     %.1f-%.1f\": mean %6.1f K km/s, max S/N %4.1f"
                  % (lo, hi, np.nanmean(mom[sel]), np.nanmax(snr[sel])))


def aperture_test(key, vlo, vhi, radii=((0.0, 0.5), (0.5, 1.0), (1.0, 2.0),
                                        (2.0, 4.0)), nsamp=48):
    """Aperture flux at the source against the scatter of identical apertures.

    Neither of the two significances computed above is trustworthy.  Averaging
    the per-pixel S/N over an aperture understates the detection, because
    averaging pixels does raise the signal-to-noise of the mean.  Smoothing and
    propagating the per-channel rms as though pixels were independent overstates
    it, because pixels inside one beam are correlated -- and the same mistake,
    made on an ACES SiO measurement earlier in this project, produced a
    detection that was not there.

    The measurement that does not require knowing the correlation length is to
    apply the identical aperture at many source-free positions in the same map
    and use the scatter of those values as the error.
    """
    m = cube_moment(key, vlo, vhi)
    mom = m["mom"]
    ny, nx = mom.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - m["x"], yy - m["y"]) * m["pix"]

    print("  %s, %s:" % (key, "|v-vsys| < %.0f" % vhi if vlo == 0
                         else "%.0f-%.0f km/s" % (vlo, vhi)))
    for lo, hi in radii:
        sel = (r >= lo) & (r < hi) & np.isfinite(mom)
        if sel.sum() < 4:
            continue
        val = float(np.nanmean(mom[sel]))
        # the same annulus, centred elsewhere in the map
        offs = []
        for k in range(nsamp):
            ang = 2 * np.pi * k / nsamp
            for rr in (4.0, 5.0):
                oy = m["y"] + rr * np.sin(ang) / m["pix"]
                ox = m["x"] + rr * np.cos(ang) / m["pix"]
                ro = np.hypot(xx - ox, yy - oy) * m["pix"]
                s2 = (ro >= lo) & (ro < hi) & np.isfinite(mom)
                if s2.sum() >= max(4, 0.5 * sel.sum()):
                    offs.append(float(np.nanmean(mom[s2])))
        if len(offs) < 8:
            print("     %.1f-%.1f\": %7.1f K km/s  (too few off-source apertures)"
                  % (lo, hi, val))
            continue
        sig = float(np.std(offs))
        med = float(np.median(offs))
        print("     %.1f-%.1f\": %7.1f K km/s | off-source %6.1f +/- %5.1f "
              "over %d apertures -> %5.1f sigma"
              % (lo, hi, val, med, sig, len(offs),
                 (val - med) / sig if sig > 0 else np.nan))

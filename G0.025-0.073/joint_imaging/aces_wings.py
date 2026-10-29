#!/usr/bin/env python3
"""
Do the hydrogen-bearing lines share the MUBLO's broad wings?

The spatial test is inconclusive on its own.  ACES resolves 2.8 arcsec while
the MUBLO is about 1 arcsec, so the source occupies roughly an eighth of a beam
and ambient cloud along the sight line dominates any spatially-integrated
measurement.  Finding H13CN at ordinary brightness toward the source therefore
does not show that H13CN exists *in* the MUBLO.

Velocity separates them.  Ambient CMZ clouds have line widths of order 10-20
km/s; the MUBLO has sigma ~ 67 km/s.  The wing windows, -75 to -55 and +115 to
+155 km/s, are the velocities at which none of CS, SO, SiO, H13CN or HC3N shows
ambient emission within 30 arcsec of the source.  CS 2-1 sets the edges: it
has ambient emission from about -55 to +110 km/s, a second cloud at -145 to -80
km/s and a weak feature at +155 to +180 km/s.  figure_chemistry.py maps the
same windows.  An earlier version used |v - v_sys| = 100-240 km/s, which
includes the -145 to -80 km/s cloud and spreads ~13% of the broad-line flux
over twice the channels.  This script extracts the spectrum toward the source
and in a surrounding annulus for every ACES line, and measures the flux in the
wings against the narrow core.

A species present in the broad-line material shows wing emission at the source
that is absent from the annulus.  A species belonging only to the ambient cloud
shows a narrow core in both and no wings in either.
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

ACES = os.path.join(config.WORKROOT, "aces")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

VSYS = 45.0
CORE = 40.0        # |v - VSYS| < CORE is the ambient cloud
# wing windows, km/s; the same as in figure_chemistry.py
WINDOWS = [(-75.0, -55.0), (115.0, 155.0)]
BASE = 200.0       # |v - VSYS| > BASE is line-free: baseline channels

ORDER = ["SO32", "SO21", "CS21", "SiO21", "HCOP", "HNCO", "H13CN", "HN13C",
         "HC3N", "H40a"]
LABEL = {"SO21": "SO 2(2)-1(1)", "SO32": "SO 3(2)-2(1)", "CS21": "CS 2-1",
         "SiO21": "SiO 2-1", "HCOP": "HCO+ 1-0", "HNCO": "HNCO 4-3",
         "H13CN": "H13CN 1-0", "HN13C": "HN13C 1-0", "HC3N": "HC3N 11-10",
         "H40a": "H40alpha"}
CHEM = {"SO21": "S", "SO32": "S", "CS21": "S", "SiO21": "Si", "HCOP": "H",
        "HNCO": "H,N", "H13CN": "H,N", "HN13C": "H,N", "HC3N": "H,N",
        "H40a": "ion"}


def wing_channels(v):
    sel = np.zeros(v.size, bool)
    for lo, hi in WINDOWS:
        sel |= (v >= lo) & (v <= hi)
    return sel


def far_channels(v):
    far = np.abs(v - VSYS) > BASE
    if far.sum() < 5:
        far = np.abs(v - VSYS) > (BASE - 30)
    return far


def spectra(key):
    path = os.path.join(ACES, "%s_cube.fits" % key)
    if not os.path.exists(path):
        return None
    with fits.open(path) as hdul:
        cube = hdul[0].data.astype("float64")
        hdr = hdul[0].header
    v = (hdr["CRVAL3"]
         + (np.arange(hdr["NAXIS3"]) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"])
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(t) for t in wcs.world_to_pixel(COORD)]
    yy, xx = np.mgrid[:cube.shape[1], :cube.shape[2]]
    rad = np.hypot(xx - x, yy - y) * pix

    on = np.nanmean(cube[:, rad < 2.0], axis=1)
    ring = np.nanmean(cube[:, (rad > 6.0) & (rad < 15.0)], axis=1)
    return v, on, ring, hdr, cube, rad, pix


def offset_scatter(cube, rad, pix, v, wing_mask, dv, nsamp=40):
    """Scatter of the wing flux over source-free apertures, same velocities.

    The noise on a wing measurement is not the per-channel rms over a few
    end-of-band channels: baseline structure and resolved-out cloud emission
    dominate, and both are velocity dependent.  Measuring the same quantity at
    source-free positions is the only fair estimate.  Using the end channels
    instead is what produced a spurious 10.8 sigma SiO "detection" in an
    earlier version of this analysis; the correct value is 1.1 sigma.
    """
    ny, nx = cube.shape[1], cube.shape[2]
    cy, cx = ny / 2.0, nx / 2.0
    vals = []
    for k in range(nsamp):
        ang = 2 * np.pi * k / nsamp
        for rr in (10.0, 16.0, 22.0):
            oy, ox = cy + rr * np.sin(ang) / pix, cx + rr * np.cos(ang) / pix
            if not (0 <= oy < ny and 0 <= ox < nx):
                continue
            m = np.hypot(np.arange(nx)[None, :] - ox,
                         np.arange(ny)[:, None] - oy) * pix < 2.0
            if m.sum() < 3:
                continue
            sp = np.nanmean(cube[:, m], axis=1)
            # identical processing to the on-source measurement, including the
            # same far-channel baseline subtraction: comparing a
            # baseline-subtracted signal against unsubtracted noise is what
            # inflated the SiO significance before
            sp = sp - np.nanmedian(sp[far_channels(v)])
            vals.append(np.nansum(sp[wing_mask]) * dv)
    return float(np.nanstd(vals)) if len(vals) > 8 else np.nan


def measure(v, spec):
    """(core flux, wing flux, wing noise) in K km/s-like units."""
    dv = abs(np.median(np.diff(v)))
    core = np.abs(v - VSYS) < CORE
    wing = wing_channels(v)
    far = far_channels(v)
    if far.sum() < 5 or wing.sum() < 5:
        return None
    base = np.nanmedian(spec[far])
    rms = np.nanstd(spec[far])
    return (np.nansum(spec[core] - base) * dv,
            np.nansum(spec[wing] - base) * dv,
            rms * dv * np.sqrt(wing.sum()))


def main():
    print("Broad-wing test, ACES 12m+7m+TP.")
    print("core = |v-%.0f| < %.0f km/s (ambient cloud); wings = %s km/s "
          "(broad component only)\n"
          % (VSYS, CORE, ", ".join("%.0f..%.0f" % w for w in WINDOWS)))
    print("%-8s %-9s %-16s %10s %10s %9s %10s"
          % ("key", "chem", "line", "core(on)", "wing(on)", "wing S/N",
             "wing(ring)"))
    print("-" * 80)

    for key in ORDER:
        got = spectra(key)
        if got is None:
            print("%-8s %-9s %-16s   (no cube)"
                  % (key, CHEM.get(key, ""), LABEL.get(key, key)))
            continue
        v, on, ring, hdr, cube, rad, pix = got
        mon = measure(v, on)
        mring = measure(v, ring)
        if mon is None:
            print("%-8s %-9s %-16s   (velocity coverage too narrow: "
                  "%.0f..%.0f)" % (key, CHEM.get(key, ""), LABEL.get(key, key),
                                   v.min(), v.max()))
            continue
        core_on, wing_on, _ = mon
        wing_ring = mring[1] if mring else np.nan
        dv = abs(np.median(np.diff(v)))
        ewing = offset_scatter(cube, rad, pix, v, wing_channels(v), dv)
        snr = wing_on / ewing if np.isfinite(ewing) and ewing > 0 else np.nan
        flag = ""
        if np.isfinite(snr):
            if snr > 5:
                flag = "  <-- broad component present"
            elif snr < 3:
                flag = "  (no broad component)"
        print("%-8s %-9s %-16s %10.2f %10.2f %9.1f %10.2f%s"
              % (key, CHEM.get(key, ""), LABEL.get(key, key), core_on, wing_on,
                 snr, wing_ring, flag))

    print("\nThe wings are the MUBLO. A hydrogen-bearing species that appears "
          "in the")
    print("core but not the wings belongs to the ambient cloud, not to the "
          "broad-line")
    print("material, and says nothing about the composition of the MUBLO "
          "itself.")


if __name__ == "__main__":
    main()

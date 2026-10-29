#!/usr/bin/env python3
"""
Is the sulphur chemistry spatially segregated from everything else?

The wide-field maps show CS and SO peaking on the MUBLO while HCN, HNCO, HC3N,
CCH and SiO peak several arcsec away.  A peak position alone is a weak statement,
so this quantifies the relationship: radial profiles centred on the source, the
flux in an on-source aperture against a surrounding annulus, and the correlation
between each map and the SO map.

The distinction matters for interpretation.  If HCN is simply absent everywhere,
the source could be hydrogen-poor.  If HCN is present in the surrounding cloud
but excluded from the volume where SO and CS emit, that is the signature of
shock-processed gas embedded in an ordinary cloud, and says nothing about
elemental abundance.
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

WIDE = os.path.join(config.WORKROOT, "widefield")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

KEYS = [("SO32", "SO 3(2)-2(1)"), ("CS21", "CS 2-1"), ("H13COp10", "H13CO+ 1-0"),
        ("HCN10", "HCN 1-0"), ("HNCO404", "HNCO 4(0,4)-3(0,3)"),
        ("HC3N1110", "HC3N 11-10"), ("CCH10", "CCH 1-0"), ("SiO21", "SiO 2-1")]

RINGS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0),
         (8.0, 12.0)]


def load(key):
    m = fits.getdata(os.path.join(WIDE, "%s_mom0.fits" % key))
    s = fits.getdata(os.path.join(WIDE, "%s_snr.fits" % key))
    hdr = fits.getheader(os.path.join(WIDE, "%s_mom0.fits" % key))
    wcs = WCS(hdr)
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(v) for v in wcs.world_to_pixel(COORD)]
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
    rad = np.hypot(xx - x, yy - y) * pix
    return m, s, rad, pix, hdr


def main():
    print("Radial profile of integrated intensity, in units of the map noise.")
    print("Each entry is the mean S/N of pixels in that annulus.\n")
    header = "%-20s" % "line" + "".join("%9s" % ("%.1f-%.1f\"" % r) for r in RINGS)
    print(header)
    print("-" * len(header))

    profiles = {}
    for key, label in KEYS:
        m, s, rad, pix, hdr = load(key)
        row = []
        for lo, hi in RINGS:
            sel = (rad >= lo) & (rad < hi) & np.isfinite(s)
            row.append(np.nanmean(s[sel]) if sel.sum() else np.nan)
        profiles[key] = np.array(row)
        print("%-20s" % label + "".join("%9.2f" % v for v in row))

    print("\nOn-source versus surroundings (mean S/N):")
    print("%-20s %10s %10s %10s" % ("line", "r<1\"", "2-8\"", "ratio"))
    print("-" * 54)
    for key, label in KEYS:
        m, s, rad, pix, hdr = load(key)
        inner = np.nanmean(s[(rad < 1.0) & np.isfinite(s)])
        outer = np.nanmean(s[(rad > 2.0) & (rad < 8.0) & np.isfinite(s)])
        ratio = inner / outer if outer and np.isfinite(outer) and outer != 0 else np.nan
        print("%-20s %10.2f %10.2f %10.2f" % (label, inner, outer, ratio))

    print("\nSpatial correlation with the SO map, over r < 8\":")
    mso, sso, radso, pix, hdr = load("SO32")
    ref = (radso < 8.0) & np.isfinite(mso)
    print("%-20s %12s" % ("line", "Pearson r"))
    print("-" * 34)
    for key, label in KEYS:
        m, s, rad, pix, hdr = load(key)
        sel = ref & np.isfinite(m)
        if sel.sum() < 50:
            continue
        a, b = mso[sel].ravel(), m[sel].ravel()
        r = np.corrcoef(a, b)[0, 1]
        print("%-20s %12.3f" % (label, r))

    print("\nIs there a hole in HCN at the source? "
          "(HCN S/N in rings, and where its own peak lies)")
    m, s, rad, pix, hdr = load("HCN10")
    for lo, hi in RINGS:
        sel = (rad >= lo) & (rad < hi) & np.isfinite(s)
        if sel.sum() == 0:
            continue
        print("   %5.1f-%-5.1f\"  mean %6.2f  max %6.2f  npix %7d"
              % (lo, hi, np.nanmean(s[sel]), np.nanmax(s[sel]), sel.sum()))


if __name__ == "__main__":
    main()

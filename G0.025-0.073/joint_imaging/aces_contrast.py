#!/usr/bin/env python3
"""
Is there a chemical cavity at the MUBLO, or does it just sit in a quiet spot?

Comparing on-source emission with a ring 5-20 arcsec away is not a fair test in a
cloud with structure on every scale: the source could sit at a local minimum by
chance.  Two sharper tests are used here.

1.  Local contrast.  Each map is compared with a median-filtered version of
    itself on a scale several times the beam.  The statistic is the deviation of
    the source pixel from its own local background, in units of the scatter of
    that deviation over the field.  A species that avoids the MUBLO specifically
    shows a significant negative excursion; a species that merely varies shows
    none.

2.  Rank of the source position.  Where does the MUBLO fall in the distribution
    of local contrast over the whole field?  If it is the deepest hole in HC3N
    but an ordinary pixel in CS, that is meaningful; if it is unremarkable in
    both, it is not.

Both are computed with the SO map as the reference for what "on source" means.
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

ACES = os.path.join(config.WORKROOT, "aces")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

ORDER = ["SO21", "SO32", "CS21", "SiO21", "HCOP", "HNCO", "H13CN", "HN13C",
         "HC3N", "H40a"]
LABEL = {"SO21": "SO 2(2)-1(1)", "SO32": "SO 3(2)-2(1)", "CS21": "CS 2-1",
         "SiO21": "SiO 2-1", "HCOP": "HCO+ 1-0", "HNCO": "HNCO 4-3",
         "H13CN": "H13CN 1-0", "HN13C": "HN13C 1-0", "HC3N": "HC3N 11-10",
         "H40a": "H40alpha"}
# Species carrying hydrogen, nitrogen, or neither
CHEM = {"SO21": "S", "SO32": "S", "CS21": "S", "SiO21": "Si", "HCOP": "H",
        "HNCO": "H,N", "H13CN": "H,N", "HN13C": "H,N", "HC3N": "H,N",
        "H40a": "ion"}

BACKGROUND_SCALE = 12.0     # arcsec; several times the 2.8-3.2" beam


def load(key):
    path = os.path.join(ACES, "%s_mom0.fits" % key)
    if not os.path.exists(path):
        return None
    m = fits.getdata(path).astype("float64")
    hdr = fits.getheader(path)
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(v) for v in wcs.world_to_pixel(COORD)]
    return m, hdr, pix, x, y


def main():
    print("Local contrast at the MUBLO, ACES 12m+7m+TP moment maps.")
    print("Contrast = (map - median filtered on %.0f\") at the source, in units of\n"
          "the standard deviation of that quantity over the field.\n"
          % BACKGROUND_SCALE)
    print("%-8s %-10s %-16s %10s %10s %10s %9s"
          % ("key", "chemistry", "line", "on-source", "local bkg", "contrast",
             "pctile"))
    print("-" * 82)

    rows = []
    for key in ORDER:
        got = load(key)
        if got is None:
            print("%-8s %-10s %-16s   (no map)" % (key, CHEM.get(key, ""),
                                                   LABEL.get(key, key)))
            continue
        m, hdr, pix, x, y = got
        size = int(round(BACKGROUND_SCALE / pix))
        size += (size + 1) % 2
        finite = np.isfinite(m)
        filled = np.where(finite, m, np.nanmedian(m[finite]))
        bkg = ndimage.median_filter(filled, size=size, mode="nearest")
        resid = filled - bkg
        scatter = np.nanstd(resid)
        if scatter == 0 or not np.isfinite(scatter):
            continue

        # average over one beam at the source
        bmaj = hdr.get("BMAJ", 3.0 / 3600.0) * 3600.0
        rbeam = max(1.0, bmaj / 2.0) / pix
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
        sel = np.hypot(xx - x, yy - y) <= rbeam
        on = np.nanmean(filled[sel])
        bg = np.nanmean(bkg[sel])
        contrast = (on - bg) / scatter
        pct = 100.0 * np.mean(resid < (on - bg))

        print("%-8s %-10s %-16s %10.3f %10.3f %+10.2f %8.1f%%"
              % (key, CHEM.get(key, ""), LABEL.get(key, key), on, bg,
                 contrast, pct))
        rows.append((key, CHEM.get(key, ""), contrast, pct))

    print("\nInterpretation:")
    print("  contrast >> 0 : the species is enhanced at the MUBLO")
    print("  contrast ~  0 : the MUBLO is unremarkable in this species")
    print("  contrast <  0 : the species is suppressed at the MUBLO")
    print("  pctile is where the source sits in the field-wide distribution.")

    s = [r for r in rows if r[1].startswith("S")]
    hn = [r for r in rows if "N" in r[1]]
    if s and hn:
        print("\n  sulphur-bearing  : mean contrast %+.2f (n=%d)"
              % (np.mean([r[2] for r in s]), len(s)))
        print("  nitrogen-bearing : mean contrast %+.2f (n=%d)"
              % (np.mean([r[2] for r in hn]), len(hn)))


if __name__ == "__main__":
    main()

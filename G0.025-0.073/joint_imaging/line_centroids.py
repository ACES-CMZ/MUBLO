#!/usr/bin/env python3
"""
Do the higher-excitation lines sit on the arc?

The continuum resolves into a compact source at the catalogued position and an
arc offset from it by 0.33" at PA ~60 deg.  In the matched-beam line maps the
two highest-excitation transitions, CS 7-6 and SO 8(8)-7(7), appear displaced
toward the arc while the low-excitation lines are centred on the compact source.
By eye that is suggestive; by eye is also how two earlier morphological claims
in this project went wrong, so it is measured here.

The obvious bias is severe and has to be controlled, not just noted.  A
brightness-weighted centroid is computed only over pixels where the line was
fitted, and a faint high-excitation line is fitted only where the source is
brightest -- which is toward the arc.  So a displacement appears with no
excitation gradient at all.

The control is to measure, over each line's own footprint, where the reference
low-excitation line centroids.  If SO 3(2)-2(1) moves to the same place inside
the CS 7-6 mask, the displacement belongs to the mask.  Only the difference
between the two is a statement about excitation, and that difference is what
this script reports.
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
import make_matched_cubes as mmc  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "cs_analysis")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
REFERENCE = "SO32"          # defines the common footprint
ARC_PA = 60.0               # degrees east of north, from continuum_morphology


def load(key):
    w = os.path.join(OUTDIR, "%s_W.fits" % key)
    e = os.path.join(OUTDIR, "%s_eW.fits" % key)
    if not (os.path.exists(w) and os.path.exists(e)):
        return None
    return fits.getdata(w).astype("float64"), fits.getdata(e).astype("float64"), \
        fits.getheader(w)


def main():
    ref = load(REFERENCE)
    if ref is None:
        raise SystemExit("no reference map %s" % REFERENCE)
    rw, _, hdr = ref
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x0, y0 = [float(t) for t in wcs.world_to_pixel(COORD)]
    ny, nx = rw.shape
    yy, xx = np.mgrid[:ny, :nx]
    de = -(xx - x0) * pix          # east positive
    dn = (yy - y0) * pix

    # common footprint: where the reference line is detected
    foot = np.isfinite(rw)
    print("Line centroids relative to the catalogued position, over the common")
    print("footprint set by %s (%d pixels).  East and north positive.\n"
          % (REFERENCE, foot.sum()))
    print("%-11s %-20s %6s %8s %8s %8s %8s %7s"
          % ("key", "transition", "E_u", "dE", "dN", "offset", "+/-", "PA"))
    print("-" * 84)

    rows = []
    for key in sorted(mmc.LINES, key=lambda k: mmc.LINES[k]["eupper"]):
        got = load(key)
        if got is None:
            continue
        w, ew, _ = got
        m = foot & np.isfinite(w) & np.isfinite(ew) & (w > 0) & (ew > 0)
        if m.sum() < 8:
            continue
        wt = w[m]
        tot = wt.sum()
        ce = float((de[m] * wt).sum() / tot)
        cn = float((dn[m] * wt).sum() / tot)
        # propagate the per-pixel error through the weighted mean
        dcde = (de[m] - ce) / tot
        dcdn = (dn[m] - cn) / tot
        ece = float(np.sqrt(((dcde * ew[m]) ** 2).sum()))
        ecn = float(np.sqrt(((dcdn * ew[m]) ** 2).sum()))
        off = float(np.hypot(ce, cn))
        eoff = float(np.hypot(ece, ecn))
        pa = float(np.degrees(np.arctan2(ce, cn)) % 360)
        meta = mmc.LINES[key]
        print("%-11s %-20s %6.1f %+8.3f %+8.3f %8.3f %8.3f %7.0f"
              % (key, meta["transition"], meta["eupper"], ce, cn, off, eoff, pa))
        rows.append((meta["eupper"], off, eoff, pa, key))

    print("\n  Control: the same centroid over each line's own footprint, with")
    print("  the reference line measured over the identical pixels.  The")
    print("  difference between the two columns is the only excitation signal.\n")
    print("  %-11s %6s %7s  %-22s %-22s %8s"
          % ("key", "E_u", "npix", "line", REFERENCE + " same pixels", "excess"))
    for key in sorted(mmc.LINES, key=lambda k: mmc.LINES[k]["eupper"]):
        got = load(key)
        if got is None:
            continue
        w, ew, _ = got
        m = np.isfinite(w) & (w > 0) & np.isfinite(rw)
        if m.sum() < 8:
            continue
        def centroid(arr):
            wt = arr[m]
            tot = wt.sum()
            return ((de[m] * wt).sum() / tot, (dn[m] * wt).sum() / tot)
        e1, n1 = centroid(w)
        e2, n2 = centroid(rw)
        o1, o2 = np.hypot(e1, n1), np.hypot(e2, n2)
        print("  %-11s %6.1f %7d  %+.3f,%+.3f  %.3f\"   %+.3f,%+.3f  %.3f\" %8.3f"
              % (key, mmc.LINES[key]["eupper"], m.sum(), e1, n1, o1, e2, n2, o2,
                 o1 - o2))
    print("\n  An excess small compared with the %.2f\" beam is not evidence of "
          "a gradient." % mmc.TARGET_BEAM.major.to(u.arcsec).value)

    if len(rows) > 2:
        eu = np.array([r[0] for r in rows])
        off = np.array([r[1] for r in rows])
        eoff = np.array([r[2] for r in rows])
        pa = np.array([r[3] for r in rows])
        w = 1.0 / np.maximum(eoff, 1e-6) ** 2
        A = np.vstack([eu, np.ones_like(eu)]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        slope, intercept = cov @ (A.T @ (w * off))
        eslope = np.sqrt(cov[0, 0])
        print("\n  offset vs E_u over each line's own footprint: slope = "
              "%+.5f +/- %.5f arcsec/K" % (slope, eslope))
        print("  (formal error only; it does not include the footprint bias "
              "above, which dominates, so this slope is not a measurement of "
              "an excitation gradient)")
        hi = [r for r in rows if r[0] > 50]
        lo = [r for r in rows if r[0] < 25]
        if hi and lo:
            print("  E_u < 25 K: offset %.3f\", PA %.0f (n=%d)"
                  % (np.mean([r[1] for r in lo]),
                     np.mean([r[3] for r in lo]), len(lo)))
            print("  E_u > 50 K: offset %.3f\", PA %.0f (n=%d)"
                  % (np.mean([r[1] for r in hi]),
                     np.mean([r[3] for r in hi]), len(hi)))
            print("  continuum arc lies at PA %.0f" % ARC_PA)


if __name__ == "__main__":
    main()

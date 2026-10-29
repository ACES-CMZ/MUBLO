#!/usr/bin/env python3
"""
Does the emitting area really shrink with upper-level energy, or does it only
look that way because the high-excitation lines are fainter?

A fainter line detected at a fixed signal-to-noise threshold always occupies a
smaller area, whatever its intrinsic morphology, so the observed contraction of
area with E_u cannot be read as an excitation gradient without a control.  The
control is explicit here: give every line the *same* spatial profile as the
best-detected line, rescale it to that line's own observed total flux, and
threshold it at that line's own noise.  Whatever area sequence that null model
produces is the sequence sensitivity alone predicts.

An earlier version of this analysis quoted such a comparison but no script in
this repository produced it, and its numbers could not be reproduced from the
delivered products.  This is that script.
"""
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import cs_rotation_diagram as csr  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "cs_analysis")
REFERENCE = "SO32"
CELL = csr.CELL_ARCSEC


def load(key, what):
    p = os.path.join(OUTDIR, "%s_%s.fits" % (key, what))
    return fits.getdata(p).astype("float64") if os.path.exists(p) else None


def main(nsigma=5.0):
    ref = load(REFERENCE, "W")
    if ref is None:
        raise SystemExit("no reference map")
    shape = ref.shape
    # the reference morphology, normalised to unit total
    prof = np.where(np.isfinite(ref) & (ref > 0), ref, 0.0)
    prof = prof / prof.sum()

    keys = [k for k in mmc.LINES
            if os.path.exists(os.path.join(OUTDIR, "%s_W.fits" % k))
            and mmc.LINES[k]["role"] == "fit"]
    keys.sort(key=lambda k: mmc.LINES[k]["eupper"])

    print("Emitting area: observed against the null model in which every line")
    print("shares the %s morphology and differs only in brightness.\n" % REFERENCE)
    print("%-11s %6s %10s %10s %10s %10s"
          % ("line", "E_u", "obs(fit)", "obs(>5sig)", "null", "obs/null"))
    print("-" * 62)
    rows = []
    for key in keys:
        W = load(key, "W")
        eW = load(key, "eW")
        if W is None or eW is None:
            continue
        ok = np.isfinite(W)
        if ok.sum() == 0:
            continue
        strict = ok & np.isfinite(eW) & (W > nsigma * eW)
        total = float(np.nansum(W[ok]))
        # the noise this line actually has, extended over the whole map: use the
        # median measured eW, which is the per-pixel matched-filter error
        enoise = float(np.nanmedian(eW[ok]))
        model = prof * total
        nullmask = model > nsigma * enoise
        a_obs = ok.sum() * CELL ** 2
        a_strict = strict.sum() * CELL ** 2
        a_null = nullmask.sum() * CELL ** 2
        print("%-11s %6.1f %10.3f %10.3f %10.3f %10s"
              % (key, mmc.LINES[key]["eupper"], a_obs, a_strict, a_null,
                 "%.2f" % (a_strict / a_null) if a_null > 0 else "--"))
        rows.append((mmc.LINES[key]["eupper"], a_strict, a_null))

    print("\nIf observed/null is near 1 the contraction is a sensitivity effect.")
    good = [r for r in rows if r[2] > 0]
    if len(good) > 2:
        rat = np.array([r[1] / r[2] for r in good])
        print("median observed/null = %.2f, spread %.2f-%.2f over %d lines"
              % (np.median(rat), rat.min(), rat.max(), len(rat)))

    # the diagnostic an earlier version quoted, measured
    print("\nPixels far from the source among the two highest-E_u lines:")
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    hdr = fits.getheader(os.path.join(OUTDIR, "%s_W.fits" % REFERENCE))
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    c = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
    x0, y0 = [float(t) for t in wcs.world_to_pixel(c)]
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(xx - x0, yy - y0) * pix
    tot = far = 0
    for key in ("CS76", "SO8877"):
        W = load(key, "W")
        if W is None:
            continue
        m = np.isfinite(W)
        tot += int(m.sum())
        far += int((m & (r > 0.8)).sum())
    print("   %d of %d beyond 0.8 arcsec (%.0f%%)"
          % (far, tot, 100.0 * far / tot if tot else np.nan))


if __name__ == "__main__":
    main()

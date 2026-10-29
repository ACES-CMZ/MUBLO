#!/usr/bin/env python3
"""Which JWST Treasury observation actually covers the MUBLO, with data?

The full-survey mosaics are mostly blank; the MUBLO falls in a gap in all three.
This scans the observation-level i2d products, which are small, and reports
every one whose WCS contains the position, with the fraction of non-zero pixels
in a small box around it.  Only files with real pixels are useful.
"""
import glob
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

ROOT = "/orange/adamginsburg/jwst/gc-treasury"
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
HALF = 32          # pixels each side of the position to test


def test(path):
    try:
        with fits.open(path, memmap=True) as h:
            hdu = None
            for x in h:
                if x.data is not None and x.header.get("NAXIS", 0) >= 2:
                    hdu = x
                    break
            if hdu is None:
                return None
            w = WCS(hdu.header).celestial
            ny, nx = hdu.data.shape[-2:]
            x0, y0 = [float(t) for t in w.world_to_pixel(COORD)]
            if not (HALF <= x0 < nx - HALF and HALF <= y0 < ny - HALF):
                return None
            i, j = int(round(x0)), int(round(y0))
            sub = np.asarray(hdu.data[..., j - HALF:j + HALF,
                                      i - HALF:i + HALF], dtype="float32")
    except Exception:
        return None
    sub = np.squeeze(sub)
    good = np.isfinite(sub) & (sub != 0)
    return dict(path=path, frac=float(good.mean()),
                median=float(np.median(sub[good])) if good.any() else np.nan)


def main():
    pats = [os.path.join(ROOT, f, "pipeline", "jw10678-o*_i2d.fits")
            for f in ("F212N", "F480M", "F770W")]
    files = []
    for p in pats:
        files += [f for f in glob.glob(p)
                  if not any(t in f for t in ("residual", "model", "smoothed"))]
    print("Testing %d observation-level products for real data at the MUBLO\n"
          % len(files))
    hits = []
    for f in sorted(files):
        r = test(f)
        if r is None:
            continue
        hits.append(r)
        flag = "DATA" if r["frac"] > 0.5 else ("PARTIAL" if r["frac"] > 0.01
                                               else "empty")
        if r["frac"] > 0.01:
            print("%-6s %5.1f%% non-zero  median %-11.4g %s"
                  % (flag, 100 * r["frac"], r["median"],
                     os.path.basename(f)))
    inside = len(hits)
    real = sum(1 for r in hits if r["frac"] > 0.5)
    print("\n%d products contain the position in their WCS; %d have data there."
          % (inside, real))
    if real == 0 and inside:
        print("Every one of them is blank at the source: the MUBLO falls in a "
              "gap between pointings.")


if __name__ == "__main__":
    main()

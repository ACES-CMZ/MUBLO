#!/usr/bin/env python3
"""Do the JWST Treasury mosaics have actual pixels at the MUBLO?

A WCS footprint containing the position is not the same as data being there:
the mosaics are largely blank outside the observed pointings.  This reads a
small cutout from each band -- only the requested slice is touched -- and
reports the fraction of finite, non-zero pixels.
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

JWST = "/orange/adamginsburg/jwst/gc-treasury/mosaics"
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
BANDS = ["f212n_mosaic.fits", "f480m_mosaic.fits", "f770w_mosaic.fits"]


def probe(fname, size=4.0 * u.arcsec):
    path = os.path.join(JWST, fname)
    with fits.open(path, memmap=True) as h:
        hdu = next(x for x in h if x.data is not None
                   and x.header.get("NAXIS", 0) >= 2)
        w = WCS(hdu.header).celestial
        try:
            cut = Cutout2D(hdu.data, COORD, size, wcs=w, copy=True)
        except Exception as exc:
            return dict(band=fname, err=str(exc))
        d = np.asarray(cut.data, dtype="float64")
    fin = np.isfinite(d)
    nz = fin & (d != 0)
    return dict(band=fname, shape=d.shape, finite=fin.mean(),
                nonzero=nz.mean(),
                median=float(np.nanmedian(d[nz])) if nz.any() else np.nan,
                pix=abs(w.pixel_scale_matrix[0, 0]) * 3600.0)


if __name__ == "__main__":
    size = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    print("MUBLO %.6f %.6f, %.1f arcsec cutout\n"
          % (COORD.ra.deg, COORD.dec.deg, size))
    for b in BANDS:
        r = probe(b, size * u.arcsec)
        if "err" in r:
            print("%-22s ERROR %s" % (r["band"], r["err"]))
            continue
        verdict = ("DATA" if r["nonzero"] > 0.5 else
                   "PARTIAL" if r["nonzero"] > 0.01 else "EMPTY")
        print("%-22s %sx%s pix=%.4f\"  finite %5.1f%%  nonzero %5.1f%%  "
              "median %-10.4g %s"
              % (r["band"], r["shape"][1], r["shape"][0], r["pix"],
                 100 * r["finite"], 100 * r["nonzero"], r["median"], verdict))

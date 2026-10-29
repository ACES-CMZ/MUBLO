#!/usr/bin/env python3
"""Where do the JWST Treasury mosaics actually have data, and is the MUBLO in it?

Reads each mosaic on a coarse stride (memmap, so only the strided rows are
touched) and maps the non-zero region.  Reports the sky bounding box of real
data and the separation from the MUBLO to the nearest populated pixel.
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

JWST = "/orange/adamginsburg/jwst/gc-treasury/mosaics"
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")


def survey(fname, stride):
    path = os.path.join(JWST, fname)
    with fits.open(path, memmap=True) as h:
        hdu = next(x for x in h if x.data is not None
                   and x.header.get("NAXIS", 0) >= 2)
        w = WCS(hdu.header).celestial
        sub = np.asarray(hdu.data[::stride, ::stride], dtype="float32")
    good = np.isfinite(sub) & (sub != 0)
    if not good.any():
        print("%-22s no non-zero pixels at stride %d" % (fname, stride))
        return
    ys, xs = np.where(good)
    X, Y = xs * stride, ys * stride
    sky = w.pixel_to_world(X, Y)
    sep = COORD.separation(sky)
    k = int(np.argmin(sep.arcsec))
    print("%-22s stride %3d: %d/%d sampled pixels have data (%.1f%%)"
          % (fname, stride, good.sum(), good.size, 100 * good.mean()))
    print("     RA  %.5f to %.5f     Dec %.5f to %.5f"
          % (sky.ra.deg.min(), sky.ra.deg.max(),
             sky.dec.deg.min(), sky.dec.deg.max()))
    print("     nearest data to the MUBLO: %.1f arcsec (%.3f deg) at "
          "%.5f %+.5f" % (sep.arcsec.min(), sep.deg.min(),
                          sky.ra.deg[k], sky.dec.deg[k]))
    print("     that sample is %d x %d strided pixels from the source\n"
          % (abs(X[k] - 0), abs(Y[k] - 0)))


if __name__ == "__main__":
    print("MUBLO at %.6f %+.6f\n" % (COORD.ra.deg, COORD.dec.deg))
    for fname, stride in (("f770w_mosaic.fits", 24),
                          ("f480m_mosaic.fits", 48),
                          ("f212n_mosaic.fits", 96)):
        try:
            survey(fname, stride)
        except Exception as exc:
            print("%-22s failed: %s\n" % (fname, exc))

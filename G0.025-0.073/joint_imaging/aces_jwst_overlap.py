#!/usr/bin/env python3
"""Where do the ACES ALMA continuum mosaic and the JWST Treasury both have data?

The MUBLO itself is not covered by the Treasury (see find_jwst_pointing.py), so
an overlay there is impossible.  This finds the regions where both surveys have
real pixels, so the overlay can be made somewhere it means something.
"""
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

ACES_CONT = ("/orange/adamginsburg/ACES/mosaics/continuum/"
             "12m_continuum_commonbeam_circular_reimaged_mosaic.fits")
JWST = "/orange/adamginsburg/jwst/gc-treasury/mosaics"


def grid(path, stride, label):
    with fits.open(path, memmap=True) as h:
        hdu = next(x for x in h if x.data is not None
                   and x.header.get("NAXIS", 0) >= 2)
        w = WCS(hdu.header).celestial
        sub = np.squeeze(np.asarray(hdu.data[..., ::stride, ::stride],
                                    dtype="float32"))
    good = np.isfinite(sub) & (sub != 0)
    ys, xs = np.where(good)
    # the ACES mosaics are on a Galactic grid, so force a common frame before
    # anything touches .ra / .dec
    sky = w.pixel_to_world(xs * stride, ys * stride).icrs
    print("%-10s %d sampled pixels with data; RA %.4f-%.4f Dec %.4f-%.4f"
          % (label, good.sum(), sky.ra.deg.min(), sky.ra.deg.max(),
             sky.dec.deg.min(), sky.dec.deg.max()))
    return sky


def main():
    aces = grid(ACES_CONT, 8, "ACES")
    jw = grid(os.path.join(JWST, "f770w_mosaic.fits"), 24, "JWST F770W")

    # coarse overlap: bin both onto a 0.005 deg grid and intersect
    def key(s):
        return set(zip(np.round(s.ra.deg / 0.005).astype(int),
                       np.round(s.dec.deg / 0.005).astype(int)))
    ka, kj = key(aces), key(jw)
    both = ka & kj
    print("\noverlap cells (0.005 deg = 18 arcsec): ACES %d, JWST %d, both %d"
          % (len(ka), len(kj), len(both)))
    if not both:
        print("no overlap")
        return
    arr = np.array(sorted(both)) * 0.005
    c = SkyCoord(arr[:, 0] * u.deg, arr[:, 1] * u.deg, frame="icrs")
    print("overlap RA %.4f-%.4f  Dec %.4f-%.4f"
          % (c.ra.deg.min(), c.ra.deg.max(), c.dec.deg.min(), c.dec.deg.max()))
    print("overlap area roughly %.1f square arcmin"
          % (len(both) * (0.005 * 60) ** 2))
    # a few well-separated example centres
    gal = c.galactic
    order = np.argsort(gal.l.wrap_at(180 * u.deg).deg)
    picks = order[:: max(1, len(order) // 6)][:6]
    print("\ncandidate overlay centres (ICRS deg, and Galactic):")
    for k in picks:
        print("   %.5f %+.5f    l=%+.4f b=%+.4f"
              % (c.ra.deg[k], c.dec.deg[k],
                 gal.l.wrap_at(180 * u.deg).deg[k], gal.b.deg[k]))


if __name__ == "__main__":
    main()

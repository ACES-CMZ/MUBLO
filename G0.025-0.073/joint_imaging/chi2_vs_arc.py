#!/usr/bin/env python3
"""
Is the LTE misfit concentrated on the arc?

The reduced chi2 map is visibly one-sided, high on the same side as the
continuum arc.  If the misfit is worse where the 0.25" beam blends the arc with
the interior source, that supports attributing part of it to the blend rather
than entirely to the single-slab radiative transfer -- and it is a statement
that can be checked instead of asserted.

Compares the median reduced chi2 in a beam-sized aperture on the interior source
with the same aperture on the arc, and reports the run of chi2 with position
angle to show whether the pattern follows the arc's azimuth.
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
ARC_PA = 62.0          # from continuum_morphology.two_component
ARC_R = 0.41           # arcsec from the catalogued position


def main():
    path = os.path.join(OUTDIR, "LTE_redchi2.fits")
    chi = fits.getdata(path).astype("float64")
    hdr = fits.getheader(path)
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x0, y0 = [float(t) for t in wcs.world_to_pixel(COORD)]
    ny, nx = chi.shape
    yy, xx = np.mgrid[:ny, :nx]
    de = -(xx - x0) * pix
    dn = (yy - y0) * pix
    r = np.hypot(de, dn)
    pa = np.degrees(np.arctan2(de, dn)) % 360.0

    beam = mmc.TARGET_BEAM.major.to(u.arcsec).value
    ae = ARC_R * np.sin(np.radians(ARC_PA))
    an = ARC_R * np.cos(np.radians(ARC_PA))
    d_arc = np.hypot(de - ae, dn - an)

    ok = np.isfinite(chi)
    on = ok & (r < beam / 2)
    arc = ok & (d_arc < beam / 2)
    print("Reduced chi2 of the LTE fit, by position.\n")
    print("  all fitted pixels          : median %6.1f  (n=%d)"
          % (np.median(chi[ok]), ok.sum()))
    print("  interior source (r<%.2f\") : median %6.1f  (n=%d)"
          % (beam / 2, np.median(chi[on]) if on.sum() else np.nan, on.sum()))
    print("  on the arc      (r<%.2f\") : median %6.1f  (n=%d)"
          % (beam / 2, np.median(chi[arc]) if arc.sum() else np.nan, arc.sum()))

    print("\n  by position angle, over 0.15-0.45\":")
    ring = ok & (r > 0.15) & (r < 0.45)
    for a0 in np.arange(0, 360, 45):
        m = ring & (pa >= a0) & (pa < a0 + 45)
        if m.sum() > 3:
            flag = "   <-- arc" if a0 <= ARC_PA < a0 + 45 else ""
            print("     PA %3.0f-%3.0f: median chi2 %6.1f  (n=%3d)%s"
                  % (a0, a0 + 45, np.median(chi[m]), m.sum(), flag))

    # split the ring into the arc half and the opposite half
    dpa = np.abs(((pa - ARC_PA + 180) % 360) - 180)
    near = ring & (dpa < 60)
    far = ring & (dpa > 120)
    if near.sum() > 5 and far.sum() > 5:
        print("\n  within 60 deg of the arc : median %6.1f (n=%d)"
              % (np.median(chi[near]), near.sum()))
        print("  more than 120 deg away   : median %6.1f (n=%d)"
              % (np.median(chi[far]), far.sum()))
        print("  ratio %.1f" % (np.median(chi[near]) / np.median(chi[far])))


if __name__ == "__main__":
    main()

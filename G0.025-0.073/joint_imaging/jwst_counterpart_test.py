#!/usr/bin/env python3
"""Is the F480M source near the MUBLO a counterpart, or a crowded-field coincidence?

Both o061 and o069 show a compact 4.8 um source within ~0.2 arcsec of the ALMA
position.  In a field this crowded that is not evidence by itself: the question
is how often a random position lands that close to a comparable source.  This
measures the offset, then measures the surface density of sources of at least
that brightness and converts it to a chance-alignment probability.

Also reports whether F212N (NIRCam short-wave) has data nearby.  A
colour-magnitude diagram needs two filters, and the short-wave detectors have
inter-chip gaps that the long-wave channel does not, so F480M coverage does not
imply F212N coverage at the same point.
"""
import glob
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.detection import DAOStarFinder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import adopted_centre as ac  # noqa: E402

ROOT = "/orange/adamginsburg/jwst/gc-treasury"
F480 = os.path.join(ROOT, "F480M/pipeline")
OBS = [("jw10678-o061_t001_nircam_clear-f480m-merged_i2d.fits", "o061"),
       ("jw10678-o069_t001_nircam_clear-f480m-merged_i2d.fits", "o069")]
#: Adopted ALMA compact-source position, not the nominal catalogue position.
COORD = ac.CENTRE


def detect(fname, size=20.0 * u.arcsec):
    with fits.open(os.path.join(F480, fname), memmap=True) as h:
        sci = h["SCI"] if "SCI" in h else h[1]
        w = WCS(sci.header).celestial
        cut = Cutout2D(sci.data, COORD, size, wcs=w, copy=True)
    d = np.asarray(cut.data, dtype="float64")
    w = cut.wcs
    pix = float(proj_plane_pixel_scales(w)[0] * 3600.0)
    mean, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    fwhm_pix = 0.16 / pix          # F480M PSF FWHM ~0.16"
    dao = DAOStarFinder(fwhm=fwhm_pix, threshold=5 * std)
    tbl = dao(d - med)
    if tbl is None or len(tbl) == 0:
        return None
    sky = w.pixel_to_world(tbl["xcentroid"], tbl["ycentroid"])
    sep = COORD.separation(sky).arcsec
    area = (d.shape[0] * pix) * (d.shape[1] * pix) / 3600.0  # arcsec^2 -> arcmin^2
    return dict(tbl=tbl, sky=sky, sep=sep, pix=pix, area=area, std=std, med=med)


def main():
    print("F480M source nearest the ALMA position, and how surprising it is.\n")
    for fname, tag in OBS:
        r = detect(fname)
        if r is None:
            print("%s: no detections" % tag)
            continue
        k = int(np.argmin(r["sep"]))
        flux = float(r["tbl"]["flux"][k])
        nearest = r["sep"][k]
        # sources at least as bright, per square arcmin
        brighter = (r["tbl"]["flux"] >= flux).sum()
        dens = brighter / r["area"]
        # Poisson probability of one within `nearest` of a random position
        p = 1.0 - np.exp(-dens * np.pi * (nearest / 60.0) ** 2)
        print("%s  nearest source %.3f arcsec from the ALMA position"
              % (tag, nearest))
        print("     %d sources at least as bright in %.2f arcmin^2 "
              "-> %.0f per arcmin^2" % (brighter, r["area"], dens))
        print("     chance of a random position falling this close: %.2g"
              % p)
        if brighter > 0.9 * len(r["tbl"]):
            print("     NB: this source is among the faintest in the list, so 'at least as bright' "
                  "counts almost every detection;\n     the list is incomplete at the faint end, so "
                  "the density, and p, are lower limits")
        print("     (%d sources detected above 5 sigma in the cutout)"
              % len(r["tbl"]))
        d5 = np.sort(r["sep"])[:5]
        print("     five nearest separations: %s arcsec\n"
              % ", ".join("%.2f" % s for s in d5))

    # F212N coverage: needed for any colour-magnitude diagram
    print("F212N (short-wave) coverage near the MUBLO:")
    best = None
    for f in sorted(glob.glob(os.path.join(ROOT, "F212N/pipeline",
                                           "jw10678-o06[19]*_i2d.fits"))):
        if any(t in f for t in ("residual", "model", "smoothed")):
            continue
        try:
            with fits.open(f, memmap=True) as h:
                sci = h["SCI"] if "SCI" in h else h[1]
                w = WCS(sci.header).celestial
                ny, nx = sci.data.shape[-2:]
                x0, y0 = [float(t) for t in w.world_to_pixel(COORD)]
                inside = (0 <= x0 < nx) and (0 <= y0 < ny)
                val = None
                if inside:
                    i, j = int(x0), int(y0)
                    val = float(np.asarray(sci.data[j, i]))
        except Exception:
            continue
        print("   %-58s in-array=%s%s"
              % (os.path.basename(f)[:58], inside,
                 "" if val is None else "  value=%.4g" % val))
    print("\nIf every F212N product is blank or out of array at this position,"
          "\nthe source sits in a short-wave inter-chip gap and no colour can be"
          "\nmeasured exactly on it -- only nearby.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Cut ACES 12m+7m+TP mosaics around the MUBLO and make moment maps.

The 2025.1.00021.S data used elsewhere in this repository are 12m-only.  At
88 GHz the shortest baseline gives a largest recoverable scale of about 25
arcsec, so emission from the ambient cloud -- which in the CMZ is extended over
arcminutes -- is spatially filtered out entirely.  Any statement of the form
"species X is not detected" made from those data therefore applies only to
compact emission, and says nothing about the surrounding cloud.

ACES (2021.1.00172.L) includes 7m and total-power data and recovers all spatial
scales, at a coarser 2.8 arcsec beam.  It is the right dataset for asking where
each species emits relative to the MUBLO.

Usage:
    python aces_cutouts.py                # all configured lines
    python aces_cutouts.py --line SO32    # one line
    python aces_cutouts.py --field 180    # field size in arcsec
"""
import argparse
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

ACES = "/orange/adamginsburg/ACES/mosaics/cubes"
OUTDIR = os.path.join(config.WORKROOT, "aces")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

FIELD = 120.0            # arcsec
VSYS = 45.0
VWIN = 200.0             # |v - VSYS| for the moment map; some ACES cubes
                         # (HCO+, HNCO) span only +-146 km/s, so --vwin narrows it

# Species available as ACES mosaics that bear on the MUBLO.  Note that HCN 1-0
# itself is not among them; ACES covers H13CN and HCO+ in this part of Band 3.
LINES = [
    ("SO32",   "SO 3(2)-2(1)",  "SO32_CubeMosaic.fits"),
    ("SO21",   "SO 2(2)-1(1)",  "SO21_CubeMosaic.fits"),
    ("CS21",   "CS 2-1",        "CS21_CubeMosaic.fits"),
    ("SiO21",  "SiO 2-1",       "SiO21_CubeMosaic.fits"),
    ("HCOP",   "HCO+ 1-0",      "HCOP_CubeMosaic.fits"),
    ("H13COp", "H13CO+ 1-0",    "H13COp_CubeMosaic.fits"),
    ("H13CN",  "H13CN 1-0",     "H13CN_CubeMosaic.fits"),
    ("HN13C",  "HN13C 1-0",     "HN13C_CubeMosaic.fits"),
    ("HC3N",   "HC3N 11-10",    "HC3N_CubeMosaic.fits"),
    ("HNCO",   "HNCO 4(0,4)-3(0,3)", "HNCO_7m12mTP_CubeMosaic.fits"),
    ("H40a",   "H40alpha",      "H40a_CubeMosaic.fits"),
]


def velocity_axis(hdr):
    n = hdr["NAXIS3"]
    v = hdr["CRVAL3"] + (np.arange(n) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"]
    unit = str(hdr.get("CUNIT3", "")).lower()
    if unit in ("m/s", "m s-1", "ms-1"):
        v = v / 1e3
    elif not unit:
        # ACES mosaics are written in km/s with CDELT3 of order 1
        if abs(hdr["CDELT3"]) > 50:
            v = v / 1e3
    return v


def cutout(key, label, filename, field=FIELD):
    path = os.path.join(ACES, filename)
    if not os.path.exists(path):
        print("   %s: %s not present" % (key, filename))
        return None

    with fits.open(path, memmap=True) as hdul:
        hdr = hdul[0].header
        wcs = WCS(hdr)
        cel = wcs.celestial
        x, y = [float(v) for v in cel.world_to_pixel(COORD)]
        pix = abs(hdr["CDELT1"]) * 3600.0
        half = int(np.ceil(field / 2 / pix))
        xs, xe = max(0, int(x) - half), min(hdr["NAXIS1"], int(x) + half + 1)
        ys, ye = max(0, int(y) - half), min(hdr["NAXIS2"], int(y) + half + 1)
        if xe <= xs or ye <= ys:
            print("   %s: source outside the mosaic" % key)
            return None

        v = velocity_axis(hdr)
        sub = np.asarray(hdul[0].data[:, ys:ye, xs:xe], dtype="float32")
        cut_wcs = cel[ys:ye, xs:xe]
        bmaj = hdr.get("BMAJ", np.nan) * 3600.0
        bmin = hdr.get("BMIN", np.nan) * 3600.0

    order = np.argsort(v)
    v, sub = v[order], sub[order]
    dv = abs(np.median(np.diff(v)))

    line = np.abs(v - VSYS) < VWIN
    base = np.abs(v - VSYS) > VWIN
    if base.sum() < 10 or line.sum() < 5:
        print("   %s: velocity coverage %.0f to %.0f km/s is inadequate"
              % (key, v.min(), v.max()))
        return None

    offset = np.nanmedian(sub[base], axis=0)
    mom0 = np.nansum(sub[line] - offset, axis=0) * dv
    rms = np.nanstd(sub[base], axis=0)
    emom0 = rms * dv * np.sqrt(line.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = mom0 / emom0

    os.makedirs(OUTDIR, exist_ok=True)
    out = cut_wcs.to_header()
    out["BUNIT"] = "Jy/beam km/s"
    out["BMAJ"] = bmaj / 3600.0
    out["BMIN"] = bmin / 3600.0
    out["LINE"] = label
    out["VWIN"] = VWIN
    fits.PrimaryHDU(mom0, out).writeto(
        os.path.join(OUTDIR, "%s_mom0.fits" % key), overwrite=True)
    out["BUNIT"] = "sigma"
    fits.PrimaryHDU(np.asarray(snr, "float32"), out).writeto(
        os.path.join(OUTDIR, "%s_snr.fits" % key), overwrite=True)

    # keep the cutout cube too, for position-velocity work
    ch = out.copy()
    ch["CTYPE3"] = "VRAD"
    ch["CUNIT3"] = "km/s"
    ch["CRPIX3"] = 1.0
    ch["CRVAL3"] = float(v[0])
    ch["CDELT3"] = float(np.median(np.diff(v)))
    ch["BUNIT"] = "Jy/beam"
    fits.PrimaryHDU(sub, ch).writeto(
        os.path.join(OUTDIR, "%s_cube.fits" % key), overwrite=True)

    cx, cy = x - xs, y - ys
    yy, xx = np.mgrid[:mom0.shape[0], :mom0.shape[1]]
    rad = np.hypot(xx - cx, yy - cy) * pix
    on = np.nanmean(snr[rad < 3.0])
    ring = np.nanmean(snr[(rad > 5.0) & (rad < 20.0)])
    print("   %-7s %-22s beam %.2f\"  v %.0f..%.0f  on-source %7.2f  "
          "5-20\" %7.2f  peak %6.1f"
          % (key, label, bmaj, v.min(), v.max(), on, ring, np.nanmax(snr)))
    return dict(key=key, on=on, ring=ring)


def main():
    global VWIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default=None)
    ap.add_argument("--field", type=float, default=FIELD)
    ap.add_argument("--vwin", type=float, default=VWIN,
                    help="half-width of the integration window, km/s")
    args = ap.parse_args()
    VWIN = args.vwin

    print("ACES 12m+7m+TP cutouts, %.0f arcsec field, |v-%.0f| < %.0f km/s"
          % (args.field, VSYS, VWIN))
    print("mean integrated-intensity S/N on source and in a surrounding ring:\n")
    for key, label, fn in LINES:
        if args.line and key != args.line:
            continue
        cutout(key, label, fn, field=args.field)
    print("\nwrote %s" % OUTDIR)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Wide-field moment maps: is HCN offset from the SO/CS emission?

The excitation analysis in this repository worked in a 4 arcsec box centred on
the MUBLO, which is the right field for the joint Band 7 and Band 9 cubes but
far too small to see anything in the surrounding cloud.  Every HCN measurement
made there was an aperture centred on the SO/CS peak.  If HCN traces a different
volume -- for instance ambient gas being shocked, rather than the shocked gas
itself -- that procedure would report a non-detection no matter how bright HCN
was a few arcsec away.

This script makes wide-field integrated-intensity maps of the Band 3 lines at
their native resolution and asks directly where each species emits.

Outputs go to work/widefield/.
"""
import argparse
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "widefield")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

FIELD = 24.0 * u.arcsec          # generous: the 88 GHz primary beam is ~65"
VSYS = 45.0
VWIN = 250.0                     # |v - VSYS| integrated over, km/s
VWIDE = 900.0                    # read this much for a baseline

B3_PRODUCT = os.path.join(
    config.MEMBERS["B7_TM1"]["path"].replace("X3833_X67e0", "X3833_X67e6")
    .replace("X3833_X67e1", "X3833_X67e7").replace("X3833_X67e2", "X3833_X67e8"),
    "product")
CUBE = os.path.join(B3_PRODUCT, "member.uid___A001_X3833_X67e8._G0.02467-0.0727_"
                                "_sci.spw%d.cube.I.pbcor.fits")

# Band 3 lines worth mapping wide.  HCN is the one in question; CS and SO are
# the reference; HNCO and HC3N are the other bright Galactic Centre tracers.
LINES = [
    ("HCN10",   "HCN 1-0",        88.631602, 27),
    ("CS21",    "CS 2-1",         97.980950, 29),
    ("SO32",    "SO 3(2)-2(1)",   99.299870, 31),
    ("HNCO404", "HNCO 4(0,4)-3(0,3)", 87.925237, 27),
    ("HC3N1110", "HC3N 11-10",   100.076392, 31),
    ("H13COp10", "H13CO+ 1-0",    86.754288, 25),
    ("SiO21",   "SiO 2-1",        86.846960, 25),
    ("CCH10",   "CCH 1-0",        87.316925, 27),
]


def moment_map(restfreq_ghz, spw, field=FIELD):
    """Integrated intensity over the line window, and the noise map."""
    path = CUBE % spw
    with fits.open(path, memmap=True) as hdul:
        hdr = hdul[0].header
        beam = radio_beam.Beam.from_fits_header(hdr)
        wcs = WCS(hdr).celestial
        pix = abs(hdr["CDELT1"]) * 3600.0
        x, y = [float(v) for v in wcs.world_to_pixel(COORD)]

        nchan = hdr["NAXIS3"]
        f0 = hdr["CRVAL3"] + (1 - hdr["CRPIX3"]) * hdr["CDELT3"]
        freqs = f0 + np.arange(nchan) * hdr["CDELT3"]
        vel = (restfreq_ghz * 1e9 - freqs) / (restfreq_ghz * 1e9) * 2.99792458e5

        keep = np.where(np.abs(vel - VSYS) < VWIDE)[0]
        if keep.size < 20:
            return None
        c0, c1 = int(keep.min()), int(keep.max()) + 1

        half = int(np.ceil((field / 2).to(u.arcsec).value / pix))
        xs, xe = max(0, int(x) - half), min(hdr["NAXIS1"], int(x) + half + 1)
        ys, ye = max(0, int(y) - half), min(hdr["NAXIS2"], int(y) + half + 1)

        # the Band 3 pipeline cubes carry a leading degenerate Stokes axis
        data = hdul[0].data
        sub = (data[c0:c1, ys:ye, xs:xe] if data.ndim == 3
               else data[0, c0:c1, ys:ye, xs:xe])
        sub = np.asarray(sub, dtype="float32")

    v = vel[c0:c1]
    order = np.argsort(v)
    v, sub = v[order], sub[order]
    dv = abs(np.median(np.diff(v)))

    line = np.abs(v - VSYS) < VWIN
    base = np.abs(v - VSYS) > 500.0
    if base.sum() < 10:
        base = np.abs(v - VSYS) > 400.0

    offset = np.nanmedian(sub[base], axis=0)
    mom0 = np.nansum(sub[line] - offset, axis=0) * dv          # Jy/beam km/s
    rms_chan = np.nanstd(sub[base], axis=0)
    emom0 = rms_chan * dv * np.sqrt(line.sum())

    cut_wcs = WCS(fits.getheader(path)).celestial[ys:ye, xs:xe]
    return dict(mom0=mom0, emom0=emom0, wcs=cut_wcs, beam=beam, pix=pix,
                nchan=int(line.sum()), dv=dv,
                centre=(float(x - xs), float(y - ys)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", type=float, default=FIELD.to(u.arcsec).value)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    print("field %.1f arcsec, integrating |v-%.0f| < %.0f km/s\n"
          % (args.field, VSYS, VWIN))
    print("%-11s %-22s %8s %10s %10s %9s"
          % ("key", "line", "rms", "peak", "peak S/N", "at r("))
    for key, label, freq, spw in LINES:
        got = moment_map(freq, spw, field=args.field * u.arcsec)
        if got is None:
            print("%-11s %-22s  not covered" % (key, label))
            continue
        m, e = got["mom0"], got["emom0"]
        good = np.isfinite(m) & np.isfinite(e) & (e > 0)
        snr = np.where(good, m / np.where(e > 0, e, np.nan), np.nan)
        j, i = np.unravel_index(np.nanargmax(snr), snr.shape)
        cx, cy = got["centre"]
        r = np.hypot(i - cx, j - cy) * got["pix"]
        print("%-11s %-22s %8.3f %10.3f %10.1f %9.2f\""
              % (key, label, np.nanmedian(e), m[j, i], snr[j, i], r))

        hdr = got["wcs"].to_header()
        hdr["BUNIT"] = "Jy/beam km/s"
        hdr["BMAJ"] = got["beam"].major.to(u.deg).value
        hdr["BMIN"] = got["beam"].minor.to(u.deg).value
        hdr["BPA"] = got["beam"].pa.to(u.deg).value
        hdr["LINE"] = label
        hdr["RESTFRQ"] = freq * 1e9
        fits.PrimaryHDU(m, hdr).writeto(
            os.path.join(OUTDIR, "%s_mom0.fits" % key), overwrite=True)
        hdr["BUNIT"] = "sigma"
        fits.PrimaryHDU(np.asarray(snr, dtype="float32"), hdr).writeto(
            os.path.join(OUTDIR, "%s_snr.fits" % key), overwrite=True)

    print("\nwrote maps to %s" % OUTDIR)


if __name__ == "__main__":
    main()

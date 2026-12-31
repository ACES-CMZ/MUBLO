#!/usr/bin/env python3
"""
What are the column ratios in the ambient cloud, measured the same way?

The upper limits in this paper are quoted relative to N(CS) at the source and
compared to literature values for Galactic Centre clouds.  That is a weak
control: the literature values come from different transitions, different
excitation assumptions and different beams.  The gas 10-50 arcsec away in the
same ACES mosaic is the right comparison, and it can be put through the identical
optically-thin LTE conversion at the identical excitation temperature.

HCN 1-0 is not in the ACES line set, so ambient HCN is derived from H13CN 1-0
scaled by the Galactic Centre 12C/13C ratio in molecules.py.  The same conversion
is applied to the source and to the annulus, so the comparison is internally
consistent even where the absolute calibration is not.
"""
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
import molecules as mol  # noqa: E402

ACES = os.path.join(config.WORKROOT, "aces")
COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
VSYS = 45.0
CORE = 60.0          # ambient cloud velocities
RIN, ROUT = 10.0, 50.0   # arcsec: the annulus, well outside the MUBLO

# key -> (species, transition label, rest freq GHz, E_u K, log10 A, g_u, factor)
# `factor` converts the measured species to the one we want to compare (25 for
# the 13C isotopologues).
LINES = {
    "CS21":   ("CS",    "2-1",     97.98095,  7.05, -4.772,  5, 1.0),
    "SO32":   ("SO",    "3(2)-2(1)", 99.29987, 9.23, -4.940, 7, 1.0),
    "H13CN":  ("HCN",   "1-0",      86.33992, 4.14, -4.677,  9, mol.C12_C13),
    "HN13C":  ("HN13C", "1-0",      87.09085, 4.18, -4.729,  3, 1.0),
    "HC3N":   ("HC3N",  "11-10",   100.07639, 28.8, -4.110, 23, 1.0),
    "SiO21":  ("SiO",   "2-1",      86.84696, 6.25, -4.532,  5, 1.0),
    "H13COp": ("H13CO+", "1-0",     86.754288, 4.16, -4.414,  3, 1.0),
    "HNCO":   ("HNCO",  "4(0,4)-3(0,3)", 87.925237, 10.55, -5.057, 9, 1.0),
}


def integrated(key):
    """Mean integrated intensity (K km/s) over the ambient annulus."""
    path = os.path.join(ACES, "%s_cube.fits" % key)
    if not os.path.exists(path):
        return None
    with fits.open(path) as h:
        cube, hdr = h[0].data.astype("float64"), h[0].header
    v = hdr["CRVAL3"] + (np.arange(hdr["NAXIS3"]) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"]
    beam = radio_beam.Beam.from_fits_header(hdr)
    nu = LINES[key][2] * u.GHz
    jtok = beam.jtok(nu).value
    wcs = WCS(hdr).celestial
    pix = abs(hdr["CDELT1"]) * 3600.0
    x, y = [float(t) for t in wcs.world_to_pixel(COORD)]
    yy, xx = np.mgrid[:cube.shape[1], :cube.shape[2]]
    r = np.hypot(xx - x, yy - y) * pix
    ann = (r > RIN) & (r < ROUT)
    sel = np.abs(v - VSYS) < CORE
    dv = abs(np.median(np.diff(v)))
    spec = np.nanmean(cube[:, ann], axis=1) * jtok
    far = np.abs(v - VSYS) > 250.0
    if far.sum() > 5:
        spec = spec - np.nanmedian(spec[far])
    return float(np.nansum(spec[sel]) * dv)


def main(tex=None):
    if tex is None:
        import json
        with open(os.path.join(config.WORKROOT, "cs_analysis",
                               "results.json")) as fh:
            tex = json.load(fh)["tex"]
    print("Ambient cloud column ratios from ACES, %g-%g arcsec annulus, "
          "|v-v_sys| < %g km/s," % (RIN, ROUT, CORE))
    print("converted optically thin at the source's fitted T_ex = %.1f K.\n" % tex)
    cols = {}
    for key, (sp, tr, freq, eu, loga, gu, fac) in LINES.items():
        W = integrated(key)
        if W is None or not np.isfinite(W):
            print("  %-8s no cube" % key)
            continue
        line = dict(species=sp if sp in mol.PARTITION else "HCN",
                    freq=freq, eupper=eu, loga=loga, gu=gu)
        if sp not in mol.PARTITION:
            print("  %-8s no partition function for %s; skipped" % (key, sp))
            continue
        line["species"] = sp
        N = mol.column_from_w_thin(line, W, tex) * fac
        cols[sp] = N
        print("  %-8s %-10s W = %8.1f K km/s   N = %.2e cm^-2%s"
              % (key, tr, W, N, "  (x%.0f for 12C/13C)" % fac if fac != 1 else ""))
    if "CS" in cols:
        print("\n  ratios to CS in the ambient cloud:")
        for sp, N in sorted(cols.items()):
            if sp != "CS":
                print("     N(%-6s)/N(CS) = %.3f" % (sp, N / cols["CS"]))
        import json
        with open(os.path.join(ACES, "ambient_ratios.json"), "w") as fh:
            json.dump(dict(tex=tex, rin=RIN, rout=ROUT, vhalf=CORE, columns=cols,
                           ratio_CS={sp: N / cols["CS"] for sp, N in cols.items()}), fh, indent=1)
    return cols


if __name__ == "__main__":
    main()

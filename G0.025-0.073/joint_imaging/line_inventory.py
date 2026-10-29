#!/usr/bin/env python3
"""
Which transitions in this program are strong enough to model.

The CS rotation diagram rests on two detections spanning E_u = 7 to 66 K, which
is a short lever arm, and CS 2-1 is optically thick.  This script asks what else
the three bands cover that could do better: it takes a candidate list, finds the
cube covering each line, extracts an aperture spectrum at the MUBLO, and reports
a matched-filter signal to noise using the line profile CS 2-1 shows.

It also lists any catalogued line of a common species within a velocity window
of each candidate, since a blend makes a nominal detection useless for a
rotation diagram.

Usage:
    python line_inventory.py                 # survey the candidate list
    python line_inventory.py --aperture 0.5  # aperture radius in arcsec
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

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

# The MUBLO line profile, from the published integrated CS 2-1 fit.
VSYS = 45.0
SIGMA = 67.0            # sigma, NOT FWHM.  The table note in
                               # spectral_fits.tex claims its width column is the
                               # Gaussian sigma; it is the FWHM (paper 1's abstract
                               # quotes FWHM ~ 160 km/s, and per-pixel fits here
                               # return sigma = 55-68 km/s).  Using 160 as sigma
                               # made every matched-filter template 2.4x too wide.
BIN_KMS = 20.0
LINEFREE_KMS = 450.0

B3_PRODUCT = os.path.join(
    config.MEMBERS["B7_TM1"]["path"].replace("X3833_X67e0", "X3833_X67e6")
    .replace("X3833_X67e1", "X3833_X67e7").replace("X3833_X67e2", "X3833_X67e8"),
    "product")
B3_CUBE = os.path.join(B3_PRODUCT, "member.uid___A001_X3833_X67e8._G0.02467-0.0727_"
                                   "_sci.spw%d.cube.I.pbcor.fits")


def cube_paths():
    """spw label -> cube, for every spectral window of the program."""
    paths = {}
    for spw in (25, 27, 29, 31):
        paths["B3 spw%d" % spw] = B3_CUBE % spw
    for band in ("B7", "B9"):
        for spw in config.BANDS[band]["spws"]:
            paths["%s spw%d" % (band, spw)] = os.path.join(
                config.IMAGEDIR, band,
                "G0.025-0.073_%s_joint_spw%d.JvM.image.pbcor.fits" % (band, spw))
    return paths


# Candidates worth testing: species with at least two covered transitions and a
# useful spread in upper-level energy.  Frequencies in GHz, E_u in K, log10(A).
CANDIDATES = [
    # (species, freq GHz, E_u K, log10 A, g_u, transition)
    ("CS",    97.980953,   7.1, -4.775,   5, "2-1"),
    ("CS",   342.882850,  65.8, -3.076,  15, "7-6"),
    ("CS",   636.532460, 213.9, -2.256,  27, "13-12"),

    ("SO",    86.093950,  19.3, -5.271,   5, "2(2)-1(1)"),
    ("SO",    99.299870,   9.2, -4.949,   7, "3(2)-2(1)"),
    ("SO",   100.029640,  38.6, -5.958,   9, "4(5)-4(4)"),
    ("SO",   344.310610,  87.5, -3.278,  17, "8(8)-7(7)"),
    ("SO",   651.493460, 149.4, -4.670,  23, "11(11)-11(10)"),
    ("SO",   630.708370, 359.3, -4.870,  35, "17(18)-17(17)"),

    ("34SO",  97.715317,   9.1, -4.961,   7, "3(2)-2(1)"),
    ("34SO", 333.901300,  79.9, -3.324,  15, "7(8)-6(7)"),
    ("34SO", 632.647840, 256.1, -2.475,  31, "15(15)-14(14)"),
    ("34SO", 633.293150, 247.8, -2.465,  33, "16(15)-15(14)"),

    ("OCS",   85.139100,  16.3, -5.770,  15, "7-6"),
    ("OCS",   97.301210,  21.0, -5.590,  17, "8-7"),
    ("OCS",  631.743010, 803.9, -3.130, 105, "52-51"),

    ("SO2",  100.878105,  12.6, -5.610,   5, "2(2,0)-3(1,3)"),
    ("SO2",   97.702330,  47.8, -5.740,  15, "7(3,5)-8(2,6)"),
    ("SO2",  331.580200, 149.0, -4.360,  23, "11(6,6)-12(5,7)"),
    ("SO2",  332.505240,  31.3, -3.480,   9, "4(3,1)-3(2,2)"),
    ("SO2",  345.338540,  93.0, -3.620,  27, "13(2,12)-12(1,11)"),
    ("SO2",  632.193370, 102.7, -2.690,  19, "9(5,5)-8(4,4)"),
    ("SO2",  651.299910, 111.9, -2.680,  21, "10(5,5)-9(4,6)"),
    ("SO2",  653.109720, 180.6, -3.120,  37, "18(3,15)-17(2,16)"),

    ("H2CS", 342.944370,  90.6, -3.220,  21, "10(0,10)-9(0,9)"),
    ("H2CS", 343.319640, 143.3, -3.230,  21, "10(2,9)-9(2,8)"),
    ("H2CS", 343.408120, 209.0, -3.260,  63, "10(3,8)-9(3,7)"),

    ("SiO",   86.846960,   6.3, -4.530,   5, "2-1"),
    ("SiO",  650.943590, 250.0, -1.830,  31, "15-14"),

    ("HC3N", 100.076390,  28.8, -4.110,  23, "11-10"),
    ("HC3N", 345.609010, 323.5, -2.480,  77, "38-37"),

    ("H2CO", 631.702810, 163.6, -2.130,  57, "9(1,9)-8(1,8)"),
    ("H2CO", 647.081740, 156.2, -2.090,  19, "9(0,9)-8(0,8)"),
]


def find_cube(freq_ghz, paths, headers):
    """Cube whose LSRK coverage contains the line at the systemic velocity."""
    fobs = freq_ghz * (1.0 - VSYS / 2.99792458e5)
    for label, hdr in headers.items():
        lo, hi = hdr["_flo"], hdr["_fhi"]
        if lo < fobs * 1e9 < hi:
            return label
    return None


def load_headers(paths):
    headers = {}
    for label, path in paths.items():
        if not os.path.exists(path):
            continue
        hdr = fits.getheader(path)
        f0 = hdr["CRVAL3"] + (1 - hdr["CRPIX3"]) * hdr["CDELT3"]
        f1 = f0 + (hdr["NAXIS3"] - 1) * hdr["CDELT3"]
        hdr["_flo"], hdr["_fhi"] = min(f0, f1), max(f0, f1)
        headers[label] = hdr
    return headers


def aperture_spectrum(path, restfreq_ghz, radius_arcsec):
    """(velocity, Jy) summed over an aperture, plus the per-channel noise."""
    with fits.open(path, memmap=True) as hdul:
        hdr = hdul[0].header
        beam = radio_beam.Beam.from_fits_header(hdr)
        ww = WCS(hdr).celestial
        pix = abs(hdr["CDELT1"]) * 3600.0
        ppb = float(beam.sr / ((pix * u.arcsec) ** 2).to(u.sr))
        x, y = [float(v) for v in ww.world_to_pixel(COORD)]

        nchan = hdr["NAXIS3"]
        f0 = hdr["CRVAL3"] + (1 - hdr["CRPIX3"]) * hdr["CDELT3"]
        freqs = f0 + np.arange(nchan) * hdr["CDELT3"]
        vel = (restfreq_ghz * 1e9 - freqs) / (restfreq_ghz * 1e9) * 2.99792458e5

        keep = np.where(np.abs(vel - VSYS) < 900)[0]
        if keep.size < 10:
            return None
        c0, c1 = int(keep.min()), int(keep.max()) + 1

        half = int(np.ceil((radius_arcsec + 0.3) / pix))
        xs, xe = max(0, int(x) - half), min(hdr["NAXIS1"], int(x) + half + 1)
        ys, ye = max(0, int(y) - half), min(hdr["NAXIS2"], int(y) + half + 1)

        data = hdul[0].data
        sub = data[c0:c1, ys:ye, xs:xe] if data.ndim == 3 \
            else data[0, c0:c1, ys:ye, xs:xe]
        sub = np.asarray(sub, dtype="float64")

    yy, xx = np.mgrid[:sub.shape[1], :sub.shape[2]]
    rad = np.hypot(xx - (x - xs), yy - (y - ys)) * pix
    mask = rad < radius_arcsec
    if mask.sum() == 0:
        return None
    spec = np.nansum(sub[:, mask], axis=1) / ppb          # Jy
    return vel[c0:c1], spec, beam


def robust_baseline(vb, sb, off):
    """Sigma-clipped baseline and noise.

    A plain median over a fixed velocity window fails wherever another bright
    line falls in that window.  12CO 3-2 is the worst offender: it is extended,
    the 12m-only joint data resolve it out, and the negative bowl it leaves sits
    inside the baseline window of every line within a few hundred km/s of
    345.796 GHz.  Clipping rejects it.
    """
    vals = sb[off]
    for _ in range(5):
        med = np.median(vals)
        sd = np.std(vals)
        if sd <= 0:
            break
        keep = np.abs(vals - med) < 3.0 * sd
        if keep.sum() < 4 or keep.all():
            break
        vals = vals[keep]
    return np.median(vals), np.std(vals)


def matched_filter_snr(vel, spec):
    """S/N of the MUBLO line profile in an aperture spectrum."""
    dv = abs(np.median(np.diff(vel)))
    nb = max(1, int(round(BIN_KMS / dv)))
    n = vel.size // nb
    if n < 8:
        return np.nan, np.nan, np.nan, 0.0
    vb = vel[:n * nb].reshape(n, nb).mean(1)
    sb = spec[:n * nb].reshape(n, nb).mean(1)

    off = np.abs(vb - VSYS) > LINEFREE_KMS
    if off.sum() < 5:
        off = np.abs(vb - VSYS) > 350.0
    if off.sum() < 4:
        return np.nan, np.nan, np.nan, 0.0
    base, rms = robust_baseline(vb, sb, off)

    w = np.exp(-0.5 * ((vb - VSYS) / SIGMA) ** 2)
    sw2 = np.sum(w ** 2)
    amp = np.sum(w * (sb - base)) / sw2
    eamp = rms / np.sqrt(sw2)
    # fraction of the profile the band actually covers
    full = np.exp(-0.5 * ((np.arange(-600, 600, dv) - VSYS + VSYS) / SIGMA) ** 2)
    coverage = sw2 / (np.sum(full ** 2) * dv / (nb * dv))
    return amp, eamp, amp / eamp if eamp > 0 else np.nan, min(1.0, coverage)


# Lines bright enough here to corrupt a neighbour's measurement.  12CO 3-2 and
# 13CO 3-2 are extended and largely resolved out by the 12m-only joint data, so
# they contribute a deep negative bowl rather than emission.
CONTAMINANTS = [
    ("12CO 3-2", 345.795990),
    ("13CO 3-2", 330.587965),
    ("CS 2-1", 97.980953),
    ("SO 3(2)-2(1)", 99.299870),
    ("HCN 1-0", 88.631602),
    ("HCO+ 1-0", 89.188525),
]


def blends(species, transition, freq_ghz, detected, window_kms=300.0):
    """Neighbours close enough in velocity to corrupt this line.

    Only lines that are known to be bright here count.  Flagging against every
    catalogued candidate excludes good measurements for no reason: SO2
    13(2,12) sits 235 km/s from the HC3N 38-37 rest frequency, but HC3N is not
    detected, so nothing is actually there to blend with.  ``detected`` carries
    the candidates that measured above 5 sigma on a first pass.
    """
    out = []
    for name, f in CONTAMINANTS + detected:
        if name == "%s %s" % (species, transition):
            continue
        dv = (freq_ghz - f) / freq_ghz * 2.99792458e5
        if abs(dv) < window_kms:
            out.append("%s %+.0f km/s" % (name, dv))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aperture", type=float, default=0.5,
                    help="aperture radius in arcsec")
    args = ap.parse_args()

    paths = cube_paths()
    headers = load_headers(paths)
    print("cubes available: %d of %d" % (len(headers), len(paths)))
    print("aperture r = %.2f\", template v=%.0f sigma=%.0f km/s, binned to %.0f km/s\n"
          % (args.aperture, VSYS, SIGMA, BIN_KMS))

    # first pass: measure everything, so the blend test can use what is real
    measured = {}
    for species, freq, eu, loga, gu, qn in CANDIDATES:
        label = find_cube(freq, paths, headers)
        if label is None:
            continue
        got = aperture_spectrum(paths[label], freq, args.aperture)
        if got is None:
            continue
        vel, spec, _ = got
        measured[(species, qn)] = matched_filter_snr(vel, spec) + (label,)
    detected = [("%s %s" % (sp, qn), f)
                for sp, f, eu, la, gu, qn in CANDIDATES
                if (sp, qn) in measured and np.isfinite(measured[(sp, qn)][2])
                and measured[(sp, qn)][2] >= 5.0]
    print("bright enough to blend with a neighbour: %s\n"
          % ", ".join(n for n, _ in detected))

    results = []
    print("%-6s %-18s %10s %7s %8s  %9s %8s  %s"
          % ("sp", "transition", "freq GHz", "E_u K", "logA", "flux mJy",
             "S/N", "cube"))
    print("-" * 104)
    for species, freq, eu, loga, gu, qn in CANDIDATES:
        if (species, qn) not in measured:
            print("%-6s %-18s %10.5f %7.1f %8.2f  %9s %8s  %s"
                  % (species, qn, freq, eu, loga, "-", "-", "not covered"))
            continue
        amp, eamp, snr, cover, label = measured[(species, qn)]
        contam = blends(species, qn, freq, detected)
        flag = ""
        if np.isfinite(snr):
            if snr >= 5:
                flag = "  DETECTED"
            elif snr >= 3:
                flag = "  marginal"
        if contam:
            flag += "  [blend: %s]" % "; ".join(contam[:2])
        print("%-6s %-18s %10.5f %7.1f %8.2f  %6.1f+-%.1f %7.1f  %s%s"
              % (species, qn, freq, eu, loga, amp * 1e3, eamp * 1e3, snr,
                 label, flag))
        results.append(dict(species=species, transition=qn, freq=freq, eupper=eu,
                            loga=loga, gu=gu, cube=label, amp=amp, eamp=eamp,
                            snr=snr, blended=bool(contam)))

    # A matched filter 160 km/s wide cannot tell apart lines a few tens of
    # km/s apart: the templates overlap almost completely, so a strong line
    # produces a spurious "detection" at its neighbour's frequency.  CS 7-6 and
    # H2CS 10(0,10) sit 54 km/s apart and are the case in point; fitting both
    # with a shared velocity and width gives CS 15.2+-1.7 mJy against H2CS
    # 1.2+-4.0 mJy, and chi2 improves by 0.2 for one extra parameter, so the
    # H2CS "6.9 sigma" is CS leaking into its template.  Flag any detection
    # that has a stronger neighbour within most of a template width.
    for r in results:
        r["template_overlap"] = ""
        if not np.isfinite(r["snr"]):
            continue
        for other in results:
            if other is r or not np.isfinite(other["snr"]):
                continue
            dv = abs((r["freq"] - other["freq"]) / r["freq"] * 2.99792458e5)
            if dv < 0.75 * SIGMA and other["snr"] > r["snr"]:
                r["template_overlap"] = "%s %s" % (other["species"], other["transition"])
                break

    flagged = [r for r in results if r["template_overlap"]]
    if flagged:
        print("\n=== detections that a stronger neighbour can account for")
        for r in flagged:
            print("   %-6s %-18s S/N %5.1f  within %.0f km/s of %s"
                  % (r["species"], r["transition"], r["snr"],
                     abs((r["freq"] - [o for o in results
                                       if "%s %s" % (o["species"], o["transition"])
                                       == r["template_overlap"]][0]["freq"])
                         / r["freq"] * 2.99792458e5),
                     r["template_overlap"]))
        print("   these need a joint fit with a shared velocity and width before "
              "being called detections")

    print("\n=== species with two or more clean detections at 5 sigma")
    by_species = {}
    for r in results:
        if (np.isfinite(r["snr"]) and r["snr"] >= 5 and not r["blended"]
                and not r["template_overlap"]):
            by_species.setdefault(r["species"], []).append(r)
    for sp, rs in sorted(by_species.items(), key=lambda kv: -len(kv[1])):
        if len(rs) < 2:
            continue
        eus = [r["eupper"] for r in rs]
        print("   %-6s %d detections, E_u %.1f to %.1f K (lever arm %.0f K): %s"
              % (sp, len(rs), min(eus), max(eus), max(eus) - min(eus),
                 ", ".join("%s@%.0fK" % (r["transition"], r["eupper"]) for r in rs)))

    from astropy.table import Table
    if results:
        outdir = os.path.join(config.WORKROOT, "cs_analysis")
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, "line_inventory.ecsv")
        Table(results).write(path, overwrite=True)
        print("\nwrote %s" % path)


if __name__ == "__main__":
    main()

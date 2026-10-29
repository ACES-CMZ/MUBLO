#!/usr/bin/env python3
"""
What do the MUBLO spectra say about 12C/13C and 16O/18O?

The three bands of 2025.1.00021.S cover ten 1.9 GHz windows.  Most of the
classical isotope-ratio pairs fall outside them: 13CS 2-1 (92.494 GHz), 13CS 7-6
(323.685 GHz), C18O 3-2 (329.331 GHz) and HCO+ 1-0 (89.189 GHz) are all missed,
so the pairs that survive are the ones listed in ``PAIRS`` below.  Each pair is
measured the same way the rest of this analysis measures lines: an aperture
spectrum at the source, a matched filter using the CS 2-1 line profile, and an
optically thin LTE conversion at the excitation temperature the CS rotation
diagram returns.

The ratio of two column densities of the same species is nearly independent of
T_ex when the two transitions have similar E_u, which is why the pairs are built
from matching transitions wherever the coverage allows it.

Usage:
    python isotopologue_ratios.py                 # default 0.5 arcsec aperture
    python isotopologue_ratios.py --aperture 0.4
    python isotopologue_ratios.py --tex 20        # override the fitted T_ex
"""
import argparse
import json
import os
import sys

import numpy as np
from astropy import units as u

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import line_inventory as inv  # noqa: E402

NSIGMA = 3.0
BASELINE_HALF = 300.0   # km/s masked around a contaminant when fitting baseline
BLEND_HALF = 250.0      # km/s within which a contaminant corrupts the measurement

# Every line bright enough anywhere in these bands to corrupt a neighbour, in
# GHz.  The list is deliberately long: at sigma = 67 km/s a line 800 km/s away
# still sits inside the line-free window that sets the noise, which is what
# depressed the 34SO 3(2)-2(1) signal to noise when the CS 2-1 line 815 km/s
# away was left in the baseline.
CONTAMINANTS = [
    ("12CO 3-2", 345.795990), ("13CO 3-2", 330.587965),
    ("CS 2-1", 97.980953), ("CS 7-6", 342.882850), ("CS 13-12", 636.532460),
    ("C34S 7-6", 337.396459),
    ("SO 2(2)-1(1)", 86.093950), ("SO 3(2)-2(1)", 99.299870),
    ("SO 4(5)-4(4)", 100.029640), ("SO 8(8)-7(7)", 344.310612),
    ("SO 11(11)-11(10)", 651.493460), ("SO 17(18)-17(17)", 630.708370),
    ("34SO 3(2)-2(1)", 97.715317), ("34SO 7(8)-6(7)", 333.901300),
    ("34SO 15(15)-14(14)", 632.647840), ("34SO 16(15)-15(14)", 633.293150),
    ("SO2 2(2,0)-3(1,3)", 100.878105),
    ("SO2 4(3,1)-3(2,2)", 332.505242), ("SO2 11(6,6)-12(5,7)", 331.580200),
    ("SO2 13(2,12)-12(1,11)", 345.338538), ("SO2 9(5,5)-8(4,4)", 632.193370),
    ("SO2 10(5,5)-9(4,6)", 651.299910), ("SO2 18(3,15)-17(2,16)", 653.109720),
    ("HCN 1-0", 88.631602), ("HCO+ 1-0", 89.188525),
    ("H13CN 1-0", 86.339920), ("H13CO+ 1-0", 86.754288),
    ("HNCO 4(0,4)-3(0,3)", 87.925237), ("CCH 1-0", 87.316925),
    ("SiO 2-1", 86.846960), ("SiO 15-14", 650.943590),
    ("HC3N 11-10", 100.076392), ("CH3OH 2(1,1)-1(1,0)", 97.582798),
    ("OCS 8-7", 97.301208), ("OCS 52-51", 631.743010),
    ("H2CS 10(0,10)-9(0,9)", 342.944369),
    ("H2CO 9(1,9)-8(1,8)", 631.702827), ("H2CO 9(0,9)-8(0,8)", 647.081740),
]

# CDMS log10 Q on the standard grid, in the same order as
# molecules.PARTITION_TEMPS.  These are the species molecules.py does not carry.
# 13CS, C33S, H13CN, 13CO and 33SO partition functions include the nuclear spin
# degeneracy of the rare isotope, so their g_u must include it too (g_u = 58 for
# 13CS 14-13, 108 for C33S 13-12, 9 for H13CN 1-0, 14 for 13CO 3-2).
PARTITION_TEMPS = np.array([2.725, 5.0, 9.375, 18.75, 37.5, 75.0, 150.0,
                            225.0, 300.0])
QTAB = {
    "CS":     [0.4286, 0.6630, 0.9200, 1.2119, 1.5084, 1.8072, 2.1071, 2.2831, 2.4088],
    # 13CS and C33S have no CDMS tabulation below 9.375 K; the two lowest points
    # are the linear-rotor value Q = kT/hB + 1/3 times the nuclear spin weight,
    # which reproduces the 9.375 K entry to better than 1%.
    "13CS":   [0.7467, 0.9863, 1.2450, 1.5374, 1.8342, 2.1331, 2.4331, 2.6091, 2.7350],
    "C33S":   [1.0475, 1.2871, 1.5255, 1.8174, 2.1140, 2.4128, 2.7128, 2.8887, 3.0145],
    "C34S":   [0.4331, 0.6690, 0.9267, 1.2187, 1.5153, 1.8141, 2.1141, 2.2901, 2.4158],
    "SO":     [0.6058, 0.8698, 1.2015, 1.5897, 1.9559, 2.2956, 2.6175, 2.8009, 2.9295],
    "34SO":   [0.6107, 0.8755, 1.2081, 1.5972, 1.9640, 2.3039, 2.6260, 2.8094, 2.9380],
    "33SO":   [1.2104, 1.4748, 1.8069, 2.1956, 2.5621, 2.9019, 3.2239, 3.4073, 3.5360],
    "S18O":   [0.6252, 0.8923, 1.2276, 1.6191, 1.9873, 2.3280, 2.6504, 2.8339, 2.9627],
    "SO2":    [0.7309, 1.1157, 1.5194, 1.9677, 2.4177, 2.8687, 3.3231, 3.5999, 3.8067],
    # SO18O carries no A/B symmetry, so its partition function is twice SO2's at
    # the same temperature; that factor is separate from the factor of two for
    # the two substitutable oxygens, which enters in PAIRS.
    "SO18O":  [1.0614, 1.4469, 1.8509, 2.2994, 2.7495, 3.2004, 3.6520, 3.9163, 4.1041],
    "HCN":    [0.7016, 0.9109, 1.1545, 1.4389, 1.7317, 2.0286, 2.3286, 2.5122, 2.6566],
    "H13CN":  [0.7098, 0.9207, 1.1650, 1.4498, 1.7428, 2.0399, 2.3400, 2.5239, 2.6688],
    "HCO+":   [0.2225, 0.4315, 0.6748, 0.9592, 1.2519, 1.5488, 1.8481, 2.0276, 2.1638],
    "H13CO+": [0.2312, 0.4418, 0.6859, 0.9707, 1.2637, 1.5607, 1.8598, 2.0353, 2.1599],
    "HC18O+": [0.2370, 0.4487, 0.6934, 0.9785, 1.2716, 1.5687, 1.8678, 2.0433, 2.1679],
    "CO":     [0.1478, 0.3389, 0.5733, 0.8526, 1.1429, 1.4386, 1.7370, 1.9123, 2.0369],
    "13CO":   [0.4611, 0.6558, 0.8919, 1.1722, 1.4630, 1.7589, 2.0575, 2.2328, 2.3574],
}

# key: (species, transition, rest freq GHz, E_u K, log10 A, g_u)
LINES = {
    "CS21":        ("CS",     "2-1",              97.980953,   7.05, -4.772,   5),
    "CS76":        ("CS",     "7-6",             342.882850,  65.83, -3.074,  15),
    "CS1312":      ("CS",     "13-12",           636.532460, 213.89, -2.255,  27),
    "13CS1413":    ("13CS",   "14-13",           647.076150, 233.02, -2.230,  58),
    "C33S21":      ("C33S",   "2-1",              97.172060,   7.00, -4.790,  20),
    "C33S1312":    ("C33S",   "13-12",           631.280350, 212.07, -2.340, 108),

    "SO2211":      ("SO",     "2(2)-1(1)",        86.093950,  19.31, -5.271,   5),
    "SO32":        ("SO",     "3(2)-2(1)",        99.299870,   9.23, -4.940,   7),
    "SO8877":      ("SO",     "8(8)-7(7)",       344.310612,  87.48, -3.277,  17),
    "S18O2211":    ("S18O",   "2(2)-1(1)",        99.803320,  20.53, -5.080,   5),
    "34SO32":      ("34SO",   "3(2)-2(1)",        97.715317,   9.09, -4.961,   7),
    "34SO7867":    ("34SO",   "7(8)-6(7)",       333.902130,  79.87, -3.324,  15),
    "33SO9887":    ("33SO",   "9(8)-8(7)",       343.088290,  78.01, -3.280,  22),

    "SO2_431":     ("SO2",    "4(3,1)-3(2,2)",   332.505242,  31.29, -3.483,   9),
    "SO2_13212":   ("SO2",    "13(2,12)-12(1,11)", 345.338538, 92.98, -3.623,  27),
    "SO18O_13212": ("SO18O",  "13(2,12)-12(1,11)", 332.589530, 92.62, -3.690,  27),
    "SO18O_14213": ("SO18O",  "14(2,13)-13(1,12)", 342.685300, 105.2, -3.640,  29),

    "HCN10":       ("HCN",    "1-0",              88.631602,   4.25, -4.617,   9),
    "H13CN10":     ("H13CN",  "1-0",              86.339920,   4.14, -4.650,   9),
    "H13CN43":     ("H13CN",  "4-3",             345.339770,  41.44, -2.690,  27),
    "H13COp10":    ("H13CO+", "1-0",              86.754288,   4.16, -4.414,   3),
    "HC18Op10":    ("HC18O+", "1-0",              85.162220,   4.09, -4.440,   3),

    "CO32":        ("CO",     "3-2",             345.795990,  33.19, -5.603,   7),
    "13CO32":      ("13CO",   "3-2",             330.587965,  31.73, -5.661,  14),
}

# (label, numerator key, denominator key, factor, note).  The reported ratio is
#     factor * N(numerator) / N(denominator)
# so `factor` carries the number of substitutable atoms: two oxygens in SO2, one
# everywhere else.
PAIRS = [
    ("16O/18O  SO 2(2)-1(1) / S18O 2(2)-1(1)",
     "SO2211", "S18O2211", 1.0,
     "same transition, E_u 19.3 vs 20.5 K, so nearly T_ex independent"),
    ("16O/18O  SO2 13(2,12)-12(1,11) / SO18O same",
     "SO2_13212", "SO18O_13212", 2.0,
     "SO18O line sits 76 km/s from SO2 4(3,1)-3(2,2); the two blend"),
    ("16O/18O  SO2 13(2,12)-12(1,11) / SO18O 14(2,13)-13(1,12)",
     "SO2_13212", "SO18O_14213", 2.0,
     "blend-free alternative, E_u 93 vs 105 K"),
    ("18O/13C  HC18O+ 1-0 / H13CO+ 1-0  (inverted below)",
     "HC18Op10", "H13COp10", 1.0,
     "double-isotope pair: HCO+ 1-0 at 89.189 GHz is not covered"),

    ("12C/13C  CS 13-12 / 13CS 14-13",
     "CS1312", "13CS1413", 1.0,
     "13CS 14-13 is 2.6 km/s from H2CO 9(0,9)-8(0,8); unresolvable blend"),
    ("12C/13C  CS 2-1 / C33S 2-1 x (33S/32S)",
     "CS21", "C33S21", 1.0,
     "this is 32S/33S, listed as a sanity check on the method"),
    ("12C/13C  HCN 1-0 / H13CN 1-0",
     "HCN10", "H13CN10", 1.0,
     "both undetected: the ratio of two limits carries no information"),
    ("12C/13C  CO 3-2 / 13CO 3-2",
     "CO32", "13CO32", 1.0,
     "both extended and resolved out by the 12m-only data"),

    ("32S/34S  SO 3(2)-2(1) / 34SO 3(2)-2(1)",
     "SO32", "34SO32", 1.0,
     "the one ratio both isotopologues are detected in"),
    ("32S/33S  SO 8(8)-7(7) / 33SO 9(8)-8(7)",
     "SO8877", "33SO9887", 1.0,
     "different J; E_u 87 vs 78 K"),
]


def partition(species, tex):
    logq = np.array(QTAB[species])
    return 10.0 ** np.interp(np.log10(tex), np.log10(PARTITION_TEMPS), logq)


def column_thin(key, w_k_kms, tex):
    """Total column density from an integrated intensity, optically thin LTE."""
    from astropy import constants as const
    species, _, freq, eu, loga, gu = LINES[key]
    h, k, c = const.h.cgs.value, const.k_B.cgs.value, const.c.cgs.value
    nu = freq * 1e9
    aul = 10.0 ** loga
    nupper = 8.0 * np.pi * k * nu ** 2 * (w_k_kms * 1e5) / (h * c ** 3 * aul)
    return nupper * partition(species, tex) / gu * np.exp(eu / tex)


CACHE = os.path.join(config.WORKROOT, "cs_analysis", "isotopologue_spectra")


def cached_spectrum(key, path, freq_ghz, radius):
    """inv.aperture_spectrum, cached on disk.

    Each call reads a strided sub-cube off /orange, which costs tens of seconds
    per line; the analysis is iterated far more often than the cubes change.
    """
    import radio_beam
    from astropy import units as uu
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, "%s_r%.2f.npz" % (key, radius))
    if os.path.exists(fn):
        d = np.load(fn)
        beam = radio_beam.Beam(d["bmaj"] * uu.deg, d["bmin"] * uu.deg,
                               d["bpa"] * uu.deg)
        return d["vel"], d["spec"], beam
    out = inv.aperture_spectrum(path, freq_ghz, radius)
    if out is None:
        return None
    vel, spec, beam = out
    np.savez(fn, vel=vel, spec=spec, bmaj=beam.major.to(uu.deg).value,
             bmin=beam.minor.to(uu.deg).value, bpa=beam.pa.to(uu.deg).value)
    return vel, spec, beam


def contaminant_velocities(target_ghz, exclude_ghz=()):
    """Apparent velocity, on the target's velocity axis, of every contaminant.

    A line of rest frequency f_c emits at f_c (1 - v_sys/c); expressed on an
    axis built from the target rest frequency f_t that lands at
    (f_t - f_c)/f_t * c + v_sys f_c/f_t.
    """
    ckms = 2.99792458e5
    out = []
    for name, fc in CONTAMINANTS:
        if any(abs(fc - fx) < 5e-3 for fx in exclude_ghz):
            continue
        v = (target_ghz - fc) / target_ghz * ckms + inv.VSYS * fc / target_ghz
        out.append((name, v))
    return out


def masked_matched_filter(vel, spec, target_ghz):
    """inv.matched_filter_snr with catalogued lines kept out of the baseline.

    Returns amplitude, its uncertainty, and the list of contaminants that fall
    close enough to the target velocity to corrupt the amplitude itself.
    """
    dv = abs(np.median(np.diff(vel)))
    nb = max(1, int(round(inv.BIN_KMS / dv)))
    n = vel.size // nb
    if n < 8:
        return np.nan, np.nan, []
    vb = vel[:n * nb].reshape(n, nb).mean(1)
    sb = spec[:n * nb].reshape(n, nb).mean(1)

    contam = contaminant_velocities(target_ghz, exclude_ghz=(target_ghz,))
    off = np.abs(vb - inv.VSYS) > inv.LINEFREE_KMS
    for name, vc in contam:
        off &= np.abs(vb - vc) > BASELINE_HALF
    if off.sum() < 5:
        off = np.abs(vb - inv.VSYS) > 350.0
        for name, vc in contam:
            off &= np.abs(vb - vc) > BASELINE_HALF
    if off.sum() < 4:
        return np.nan, np.nan, None
    base, rms = inv.robust_baseline(vb, sb, off)

    w = np.exp(-0.5 * ((vb - inv.VSYS) / inv.SIGMA) ** 2)
    sw2 = np.sum(w ** 2)
    amp = np.sum(w * (sb - base)) / sw2
    eamp = rms / np.sqrt(sw2)
    blends = ["%s (%+.0f km/s)" % (nm, vc - inv.VSYS) for nm, vc in contam
              if abs(vc - inv.VSYS) < BLEND_HALF]
    return amp, eamp, blends


def measure(key, paths, headers, radius):
    """Mean brightness temperature and integrated intensity for one transition.

    ``inv.aperture_spectrum`` returns the flux summed over the aperture, so the
    conversion to a mean brightness temperature over that aperture carries the
    beam-to-aperture solid angle ratio; multiplying the summed flux by the
    Jy/beam to K factor alone would overstate T_B by the number of beams in the
    aperture.
    """
    species, trans, freq, eu, loga, gu = LINES[key]
    label = inv.find_cube(freq, paths, headers)
    if label is None:
        return dict(key=key, covered=False)
    out = cached_spectrum(key, paths[label], freq, radius)
    if out is None:
        return dict(key=key, covered=False)
    vel, spec, beam = out
    amp, eamp, blends = masked_matched_filter(vel, spec, freq)
    if not np.isfinite(amp):
        return dict(key=key, covered=True, nobaseline=True, cube=label,
                    snr=np.nan, blends=blends or [], w=np.nan, ew=np.nan,
                    tb=np.nan, etb=np.nan, beam=beam)
    omega_ap = (np.pi * (radius * u.arcsec) ** 2).to(u.sr)
    jtok = beam.jtok(freq * u.GHz).value * float(beam.sr / omega_ap)
    norm = inv.SIGMA * np.sqrt(2.0 * np.pi)      # Gaussian integral / peak
    snr = amp / eamp if eamp > 0 else np.nan
    return dict(key=key, covered=True, nobaseline=False, cube=label,
                snr=snr, blends=blends,
                w=amp * jtok * norm, ew=eamp * jtok * norm,
                tb=amp * jtok, etb=eamp * jtok, beam=beam)


# Species whose total column and optical depth the CS/SO/SO2 fit already
# constrains; the main-isotopologue lines in the pairs above are thick enough
# that a ratio taken from integrated intensities alone is a lower bound.
THICK_KEY = {"CS": "N_CS", "SO": "N_SO", "SO2": "N_SO2", "34SO": "N_34SO"}


def tau_of(key, fit, tex):
    """Line-centre optical depth predicted by the fitted column, or 0."""
    import molecules as mol
    species = LINES[key][0]
    if species not in THICK_KEY or THICK_KEY[species] not in fit:
        return 0.0
    if species not in mol.PARTITION:
        return 0.0
    _, _, freq, eu, loga, gu = LINES[key]
    line = dict(species=species, freq=freq, eupper=eu, loga=loga, gu=gu)
    return float(mol.peak_tau(line, fit[THICK_KEY[species]], tex,
                              fit.get("sigma_v", inv.SIGMA)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aperture", type=float, default=0.5,
                    help="aperture radius, arcsec")
    ap.add_argument("--tex", type=float, default=None,
                    help="excitation temperature; default is the CS fit")
    args = ap.parse_args()

    with open(os.path.join(config.WORKROOT, "cs_analysis",
                           "results.json")) as fh:
        fit = json.load(fh)
    tex = args.tex if args.tex is not None else fit["tex"]

    import molecules as mol  # noqa: F401  (imported for thick_correction)

    paths = inv.cube_paths()
    headers = inv.load_headers(paths)

    print("Isotopologue ratios at the MUBLO, %.2f arcsec radius aperture,"
          % args.aperture)
    print("matched filter with v = %.0f km/s, sigma = %.0f km/s, "
          "T_ex = %.1f K.\n" % (inv.VSYS, inv.SIGMA, tex))

    res = {}
    print("%-13s %-20s %10s %7s %8s %10s %11s %6s" %
          ("line", "transition", "freq/GHz", "S/N", "T_B/K", "W/K km/s",
           "N/cm^-2", "tau"))
    for key in LINES:
        m = measure(key, paths, headers, args.aperture)
        res[key] = m
        species, trans, freq, eu, loga, gu = LINES[key]
        if not m["covered"]:
            print("%-13s %-20s %10.4f %7s   not covered" % (key, trans, freq, "-"))
            continue
        if m["nobaseline"]:
            print("%-13s %-20s %10.4f %7s   no line-free baseline left after "
                  "masking neighbours" % (key, trans, freq, "-"))
            continue
        m["tau"] = tau_of(key, fit, tex)
        n = column_thin(key, max(m["w"], NSIGMA * m["ew"]), tex)
        flag = "" if m["snr"] >= NSIGMA else "  (<%g sigma)" % NSIGMA
        if m["blends"]:
            flag += "  BLEND: " + ", ".join(m["blends"])
        print("%-13s %-20s %10.4f %7.1f %8.3f %10.1f %11.2e %6.2f%s" %
              (key, trans, freq, m["snr"], m["tb"], m["w"], n, m["tau"], flag))

    print("\nColumn ratios.  A ratio is quoted only where both lines are clean;")
    print("where the main line is optically thick the thin ratio is a lower")
    print("bound and the tau-corrected value is given next to it.")
    for label, num, den, factor, note in PAIRS:
        a, b = res[num], res[den]
        print("\n  %s" % label)
        if not (a["covered"] and b["covered"]):
            missing = num if not a["covered"] else den
            print("      not measurable: %s is outside the covered windows"
                  % missing)
            print("      %s" % note)
            continue
        if a.get("nobaseline") or b.get("nobaseline"):
            bad = num if a.get("nobaseline") else den
            print("      not measurable: no line-free baseline for %s" % bad)
            print("      %s" % note)
            continue
        print("      %-12s S/N %6.1f  tau %.2f%s" %
              (num, a["snr"], a["tau"],
               "  BLENDED" if a["blends"] else ""))
        print("      %-12s S/N %6.1f  tau %.2f%s" %
              (den, b["snr"], b["tau"],
               "  BLENDED" if b["blends"] else ""))
        if b["blends"]:
            print("      the rare isotopologue is blended; no useful ratio")
            print("      %s" % note)
            continue
        na = column_thin(num, a["w"], tex)
        nb = column_thin(den, b["w"], tex)
        na3 = column_thin(num, NSIGMA * a["ew"], tex)
        nb3 = column_thin(den, NSIGMA * b["ew"], tex)
        corr = float(mol.thick_correction(a["tau"])) if a["tau"] > 0 else 1.0
        tail = ("" if corr <= 1.01 else
                "   (x %.2f for tau = %.2f -> %s)" % (corr, a["tau"], "%s"))
        if a["snr"] >= NSIGMA and b["snr"] >= NSIGMA:
            r = factor * na / nb
            er = r * np.hypot(a["ew"] / a["w"], b["ew"] / b["w"])
            msg = "      ratio = %.1f +/- %.1f" % (r, er)
            if corr > 1.01:
                msg += "   -> %.1f after the tau correction" % (r * corr)
            print(msg)
        elif a["snr"] >= NSIGMA:
            r = factor * na / nb3
            msg = "      ratio > %.1f  (%s undetected)" % (r, den)
            if corr > 1.01:
                msg += "   -> > %.1f after the tau correction" % (r * corr)
            print(msg)
        elif b["snr"] >= NSIGMA:
            print("      ratio < %.1f  (%s undetected)" %
                  (factor * na3 / nb, num))
        else:
            print("      both undetected; ratio unconstrained "
                  "(the two limits alone give %.1f)" % (factor * na3 / nb3))
        print("      %s" % note)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""
The MUBLO's molecular inventory against red novae and evolved-star envelopes.

This is Fig. 13 of Kaminski et al. (2018, arXiv:1804.01610) -- source-averaged
numbers of molecules, N_col * Omega * d^2, in three Galactic red novae, VY CMa
and OH231.8 -- with the MUBLO and three more comparison objects added, and with
the normalisation changed.

Normalisation
-------------
Kaminski et al. normalise to CO.  The MUBLO's CO is poorly measured: 12CO 3-2
is cut by interferometric negative bowls at ambient velocities and is optically
thick in the wings, so CO here comes from 13CO 3-2 in the red wing and depends
on an assumed 12C/13C.  The primary normalisation is therefore CS, which is
measured with an opacity correction in the excitation analysis.  None of the
red novae has a CS measurement (Kaminski et al. 2018, 2021; Steinmetz et al.
2023, 2025 report none), so the CS panel holds only the objects that do, and two
further panels normalise to SO, measured in every object, and to CO, as in the
original figure.

Ratios are ratios of molecule numbers, N * Omega, which is what Kaminski et al.
plot.  For the MUBLO every species is measured over the same pixels, so the
number ratio equals the column ratio.

Comparison data
---------------
*   V838 Mon, V4332 Sgr, V1309 Sco, OH231.8 and VY CMa: the bars of
    Kaminski et al. (2018) Fig. 13, read from the vector PDFs in the arXiv
    source (scratch script extract_bars.py); the left (absolute) and right
    (normalised) panels agree to 0.01 dex.  Upper limits are the bars marked
    with an asterisk there.
*   VY CMa CS and 34SO: Kaminski et al. (2013, arXiv:1309.7360) population
    diagram table, central component, N * Omega_s.  Kaminski et al. (2018)
    place that table's AlO, AlOH and H2S 0.30 dex above N * Omega_s, so the same
    offset is applied here.  The CS of the full region (Omega_s = 6.88 arcsec^2)
    is 0.84 dex above the central value; VY CMa ratios to CS carry that
    systematic.
*   IK Tau: Velilla Prieto et al. (2017, arXiv:1609.01904) population-diagram
    table, N * pi/4 theta_s^2 * d^2 at d = 265 pc.  Values they mark '>' are
    lower limits; values marked with \gtrsim are treated as measurements.
*   CK Vul: Kaminski et al. (2020, arXiv:2006.10471) column densities in the
    central region, read from the vector PDF of their figure, times an assumed
    pi (2 arcsec)^2 and d = 3.2 kpc.  The absolute numbers for CK Vul are
    uncertain by those assumptions; its ratios are not.

MUBLO values come from work/cs_analysis/results.json (cs_rotation_diagram.py):
CS, SO, SO2, 34SO detections and the 3 sigma limits.  HCO+ and HNC are the
H13CO+ and HN13C limits times 12C/13C = 25 (molecules.C12_C13).  H2CO is left
out: its only line, 9(1,9)-8(1,8) at E_u = 164 K, gives N(H2CO)/N(CS) < 550 at
the fitted T_ex, which constrains nothing.  AlOH has no line in the observed
bands.  AlO N=9-8 (344.24-344.42 GHz, E_u = 83 K) is covered, but its hyperfine
complex overlaps SO 8(8)-7(7).  The only covered H2S line, 4(4,1)-4(3,2) at
650.374 GHz, has E_u = 282 K, which at T_ex = 11.6 K gives no useful limit.
"""
import json
import os
import sys

import numpy as np
from astropy import units as u
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import isotopologue_ratios as iso  # noqa: E402
import line_inventory as inv  # noqa: E402
import molecules as mol  # noqa: E402

FIGDIR = os.path.join(config.ROOT, "png_figures")
RESULTS = os.path.join(config.WORKROOT, "cs_analysis", "results.json")
OUTTAB = os.path.join(config.WORKROOT, "cs_analysis", "abundance_comparison.ecsv")

D_MUBLO_KPC = 8.2
# 13CO 3-2 / CS 2-1 window: red of the ambient cloud, inside the MUBLO profile.
# The ratio W(13CO)/W(CS) is 0.48 in 120-160 km/s and 0.50 in 160-200 km/s,
# so 13CO follows the MUBLO profile there; at 80-120 km/s it rises to 0.74,
# where ambient 13CO contributes.
CO_WINDOW = (120.0, 200.0)
# Lower end: the 3 sigma lower limit from 13CO/12CO at r = 1-1.5" (isotopologue_matched_filter.py), which
# excludes CNO-equilibrium values (CK Vul 3.8 +- 1.0); upper end: solar.  Inside ~1" 12CO is optically thick and
# the ratio is unconstrained, so the limit applies to the outer gas.
C12_C13_RANGE = (float(Table.read(os.path.join(config.WORKROOT, "isotopologues", "isotopologue_limits.ecsv")
                                  ).meta["12C/13C_lower_3sigma"]), 89.0)

# Flags: 'det' measurement, 'ul' upper limit, 'll' lower limit.
# Values are log10(N Omega d^2 / [cm^-2 arcsec^2 kpc^2]).
K18 = {
    "VY CMa": {"CO": 19.730, "SiO": 16.951, "SO": 16.807, "SO2": 17.236,
               "AlO": 15.577, "AlOH": 15.303, "H2S": 17.550},
    "V838 Mon": {"CO": 19.749, "SiO": 16.986, "SO": 17.105, "SO2": 17.708,
                 "AlO": (15.311, "ul"), "H2S": 17.605},
    "V4332 Sgr": {"CO": 18.782, "SiO": 16.082, "SO": 15.839, "SO2": 16.230,
                  "AlO": 14.530, "AlOH": (14.961, "ul")},
    # AlO from the normalised panel (log AlO/CO = -3.613); the absolute bar
    # falls outside the digitiser's object band.
    "V1309 Sco": {"CO": 17.993, "SiO": 15.161, "SO": 15.889, "SO2": 16.332,
                  "AlO": 17.993 - 3.613, "AlOH": (14.815, "ul")},
    "OH231.8": {"CO": 19.134, "SiO": 16.447, "SO": 18.005, "SO2": 18.218,
                "H2S": 17.111},
}

# Kaminski et al. (2013) central component, N [cm^-2] and Omega_s [arcsec^2].
# 34SO at T_ex = 590 K, the solution paired with the SO v<=1 column that
# Kaminski et al. (2018) adopt for SO.
VYCMA_K13_OFFSET = 0.30
VYCMA_K13 = {"CS": (1.4e15, 0.79), "34SO": (4.5e15, 0.56)}

# Velilla Prieto et al. (2017): N [cm^-2], theta_s [arcsec], flag.
IKTAU_D_KPC = 0.265
IKTAU = {
    "CO": (1.3e17, 18.0, "det"),
    "SO2": (1.1e16 + 3.1e15, 2.0, "ll"),   # cold + warm components
    "SiO": (9.1e15, 2.0, "ll"),
    "SO": (8.9e15, 2.0, "det"),
    "H2S": (1.4e15, 2.0, "det"),
    "CS": (9.2e14, 2.0, "det"),
    "34SO": (8.9e14, 2.0, "det"),
    "HCN": (7.6e14, 4.0, "ll"),
}

# Kaminski et al. (2020) central region, log10 N [cm^-2].
CKVUL_D_KPC = 3.2
CKVUL_OMEGA = np.pi * 2.0 ** 2
CKVUL = {"CO": 18.214, "CS": 14.781, "SO": 14.625, "SO2": 14.701,
         "SiO": 14.625, "HCN": 15.345, "HNC": 15.560, "HCO+": 14.257,
         "H2CS": 13.656, "HC3N": 14.657, "HNCO": 14.435, "CH3OH": 14.383,
         "CCH": 14.743}

OBJECTS = ["MUBLO", "V838 Mon", "V4332 Sgr", "V1309 Sco", "CK Vul",
           "VY CMa", "IK Tau", "OH231.8"]
COLORS = {"MUBLO": "#111111", "V838 Mon": "#d62728", "V4332 Sgr": "#ff7f0e",
          "V1309 Sco": "#e377c2", "CK Vul": "#9467bd", "VY CMa": "#1f77b4",
          "IK Tau": "#17becf", "OH231.8": "#2ca02c"}
KIND = {"MUBLO": "this work", "V838 Mon": "red nova", "V4332 Sgr": "red nova",
        "V1309 Sco": "red nova", "CK Vul": "merger remnant (1670)",
        "VY CMa": "red supergiant", "IK Tau": "O-rich AGB",
        "OH231.8": "post-AGB"}

# Species in plotting order; the second group carries hydrogen.
H_FREE = ["CO", "CS", "SO", "34SO", "SO2", "OCS", "SiO", "AlO", "AlOH"]
H_BEARING = ["H2S", "H2CS", "HCS+", "HCN", "HNC", "HC3N", "HNCO", "HCO+",
             "HOCO+", "CH3OH", "CCH"]
SPECIES = H_FREE + H_BEARING
LABEL = {"CO": "CO", "CS": "CS", "SO": "SO", "34SO": r"$^{34}$SO",
         "SO2": r"SO$_2$", "OCS": "OCS", "SiO": "SiO", "AlO": "AlO",
         "AlOH": "AlOH", "H2S": r"H$_2$S", "H2CS": r"H$_2$CS",
         "HCS+": r"HCS$^+$", "HCN": "HCN", "HNC": r"HNC$^\dagger$",
         "HC3N": r"HC$_3$N", "HNCO": "HNCO", "HCO+": r"HCO$^{+\dagger}$",
         "HOCO+": r"HOCO$^+$", "CH3OH": r"CH$_3$OH", "CCH": "CCH"}
NOT_MEASURED = ["H2S", "AlO", "AlOH"]

# MUBLO limit keys in results.json -> species, with any isotope scaling.
MUBLO_LIMITS = {
    "lim_OCS87": ("OCS", 1.0), "lim_SiO21": ("SiO", 1.0),
    "lim_H2CS10010": ("H2CS", 1.0), "lim_HCSp21": ("HCS+", 1.0),
    "lim_HCN10": ("HCN", 1.0), "lim_HN13C10": ("HNC", mol.C12_C13),
    "lim_HC3N1110": ("HC3N", 1.0), "lim_HNCO404": ("HNCO", 1.0),
    "lim_H13COp10": ("HCO+", mol.C12_C13), "lim_HOCOp404": ("HOCO+", 1.0),
    "lim_CH3OH211": ("CH3OH", 1.0), "lim_CCH10": ("CCH", 1.0),
}


def _entry(v):
    return v if isinstance(v, tuple) else (v, "det")


def window_intensity(key, window, radius=0.5):
    """Integrated T_B over a velocity window from the cached aperture spectrum.

    Uses the same aperture spectra, contaminant-masked baseline and Jy -> K
    conversion as isotopologue_ratios.measure, but integrates a fixed window
    instead of fitting the MUBLO template, which the ambient cloud would bias.
    """
    _, _, freq, _, _, _ = iso.LINES[key]
    paths = inv.cube_paths()
    headers = inv.load_headers(paths)
    label = inv.find_cube(freq, paths, headers)
    vel, spec, beam = iso.cached_spectrum(key, paths[label], freq, radius)
    omega = (np.pi * (radius * u.arcsec) ** 2).to(u.sr)
    tb = spec * beam.jtok(freq * u.GHz).value * float(beam.sr / omega)
    off = np.abs(vel - inv.VSYS) > inv.LINEFREE_KMS
    contam = iso.contaminant_velocities(freq, exclude_ghz=(freq,))
    for _, vc in contam:
        off &= np.abs(vel - vc) > iso.BASELINE_HALF
    if off.sum() < 20:
        # narrow spectral windows: relax both exclusions
        off = np.abs(vel - inv.VSYS) > 300.0
        for _, vc in contam:
            off &= np.abs(vel - vc) > 150.0
    tb = tb - np.nanmedian(tb[off])
    rms = np.nanstd(tb[off])
    dv = abs(np.median(np.diff(vel)))
    sel = (vel >= window[0]) & (vel < window[1])
    return float(np.nansum(tb[sel]) * dv), float(rms * dv * np.sqrt(sel.sum()))


def mublo_co(res):
    """N(CO)/N(CS) from 13CO 3-2 against CS 2-1 in the red wing.

    Both lines are converted optically thin at the fitted T_ex.  The CS
    opacity correction and the 13CO opacity implied by 12CO/13CO ~ 1.6-2.6 in
    the same window are both factors of about 1.3 and largely cancel, so the
    thin ratio is used.  12CO converted thin gives a hard lower bound.
    """
    tex = res["tex"]
    w13, e13 = window_intensity("13CO32", CO_WINDOW)
    wcs, ecs = window_intensity("CS21", CO_WINDOW)
    w12, e12 = window_intensity("CO32", CO_WINDOW)
    n13 = iso.column_thin("13CO32", w13, tex) / iso.column_thin("CS21", wcs, tex)
    n12 = iso.column_thin("CO32", w12, tex) / iso.column_thin("CS21", wcs, tex)
    print("MUBLO CO, %g-%g km/s, 0.5\" aperture, T_ex = %.1f K:"
          % (CO_WINDOW + (tex,)))
    print("   W(13CO 3-2) = %.1f +/- %.1f, W(12CO 3-2) = %.1f +/- %.1f, "
          "W(CS 2-1) = %.1f +/- %.1f K km/s" % (w13, e13, w12, e12, wcs, ecs))
    print("   N(13CO)/N(CS) = %.0f;  12CO thin lower bound N(CO)/N(CS) > %.0f"
          % (n13, n12))
    out = dict(ratio13=n13, ratio12_thin=n12)
    for name, x in [("fid", mol.C12_C13), ("lo", C12_C13_RANGE[0]),
                    ("hi", C12_C13_RANGE[1])]:
        out[name] = n13 * x
    print("   N(CO)/N(CS) = %.0f at 12C/13C = %g (%.0f-%.0f for %g-%g)"
          % (out["fid"], mol.C12_C13, out["lo"], out["hi"], *C12_C13_RANGE))
    print("   N(CO) = %.2e cm^-2;  N(CO)/N(H2, dust) = %.1e"
          % (out["fid"] * res["N_CS"], out["fid"] * res["N_CS"] / res["NH2"]))
    return out


def build(res, co):
    """log10(N Omega d^2) and flag for every object and species."""
    data = {}
    off = np.log10(res["area"] * D_MUBLO_KPC ** 2)
    m = {"CS": (np.log10(res["N_CS"]) + off, "det"),
         "SO": (np.log10(res["N_SO"]) + off, "det"),
         "SO2": (np.log10(res["N_SO2"]) + off, "det"),
         "34SO": (np.log10(res["N_34SO"]) + off, "det"),
         "CO": (np.log10(co["fid"] * res["N_CS"]) + off, "est")}
    for k, (sp, fac) in MUBLO_LIMITS.items():
        m[sp] = (np.log10(res[k] * fac) + off, "ul")
    data["MUBLO"] = m

    for obj, vals in K18.items():
        data[obj] = {sp: _entry(v) for sp, v in vals.items()}
    for sp, (n, om) in VYCMA_K13.items():
        data["VY CMa"][sp] = (np.log10(n * om) + VYCMA_K13_OFFSET, "det")
    data["IK Tau"] = {sp: (np.log10(n * np.pi / 4 * th ** 2 * IKTAU_D_KPC ** 2), fl)
                      for sp, (n, th, fl) in IKTAU.items()}
    ck = np.log10(CKVUL_OMEGA * CKVUL_D_KPC ** 2)
    data["CK Vul"] = {sp: (v + ck, "det") for sp, v in CKVUL.items()}
    return data


def ratio(data, obj, sp, ref):
    """log10 of the number ratio sp/ref, with the combined limit flag."""
    if sp not in data[obj] or ref not in data[obj]:
        return None
    (a, fa), (b, fb) = data[obj][sp], data[obj][ref]
    fa = "det" if fa == "est" else fa
    fb = "det" if fb == "est" else fb
    if fb == "det":
        flag = fa
    elif fb == "ll":
        flag = {"det": "ul", "ul": "ul", "ll": None}[fa]
    else:
        flag = {"det": "ll", "ll": "ll", "ul": None}[fa]
    if flag is None:
        return None
    return a - b, flag


def c13_power(sp):
    """Power of 12C/13C in a MUBLO column: 1 where it is a 13C isotopologue
    scaled up (CO from 13CO, HCO+ from H13CO+, HNC from HN13C), else 0."""
    return 1 if sp in ("CO", "HCO+", "HNC") else 0


def draw(ax, data, ref, ylim, objects, co=None):
    import matplotlib.patheffects as pe
    from matplotlib.transforms import offset_copy
    species = [s for s in SPECIES if s != ref]
    lo, hi = np.log10(ylim[0]), np.log10(ylim[1])
    ax.axvspan(len([s for s in H_FREE if s != ref]) - 0.5, len(species) - 0.5,
               color="0.93", zorder=0)
    slot = 0.84 / 4
    for i, sp in enumerate(species):
        # only the objects with a value get a slot; MUBLO keeps one for 'n/m'
        vals = []
        for obj in objects:
            if ref is None:
                v = data[obj].get(sp)
                v = None if v is None else (v[0], "det" if v[1] == "est" else v[1])
            else:
                v = ratio(data, obj, sp, ref)
            if v is not None or (obj == "MUBLO" and sp in NOT_MEASURED):
                vals.append((obj, v))
        if not vals:
            continue
        width = min(0.84 / len(vals), slot)
        for j, (obj, v) in enumerate(vals):
            x = i + width * (j + 0.5 - len(vals) / 2)
            if v is None:
                ax.text(x, 10 ** (lo + 0.03 * (hi - lo)), "n/m", rotation=90,
                        ha="center", va="bottom", fontsize=6.5, color="0.35")
                continue
            val, flag = v
            c = COLORS[obj]
            if flag == "det":
                ax.bar(x, 10 ** val - 10 ** lo, bottom=10 ** lo, width=width,
                       color=c, edgecolor="k", linewidth=0.4, zorder=3)
            else:
                ax.bar(x, 10 ** val - 10 ** lo, bottom=10 ** lo, width=width,
                       facecolor="none", edgecolor=c, hatch="/////",
                       linewidth=0.8, zorder=3)
                # put the triangle's flat side on the limit, pointing away
                # from it; centred on the value, its outer edge read ~0.07
                # dex beyond the limit
                ms, mew = 4.5, 1.0
                shift = (ms + mew) / 2.0 * (-1 if flag == "ul" else 1)
                trans = offset_copy(ax.transData, fig=ax.figure, y=shift,
                                    units="points")
                ax.plot(x, 10 ** val, marker="v" if flag == "ul" else "^",
                        color=c, ms=ms, mew=mew, transform=trans, zorder=4,
                        path_effects=[pe.withStroke(linewidth=1.5,
                                                    foreground="w")])
            if obj != "MUBLO" or co is None:
                continue
            # 12C/13C range (C12_C13_RANGE) where the MUBLO value depends on it
            power = c13_power(sp) - (c13_power(ref) if ref else 0)
            if power:
                f = (np.array(C12_C13_RANGE) / mol.C12_C13) ** power
                ax.plot([x, x], 10 ** val * f, color="0.5",
                        lw=1.6 if sp == "CO" else 1.0, zorder=5,
                        solid_capstyle="butt")
            if sp == "CO":
                # optically thin 12CO: a floor on N(CO)
                ax.plot(x, 10 ** val * co["ratio12_thin"] / co["fid"],
                        marker="_", color="0.5", ms=7, mew=1.6, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.6, len(species) - 0.4)
    ax.set_xticks(range(len(species)))
    ax.set_xticklabels([LABEL[s] for s in species], fontsize=10)
    ax.tick_params(axis="x", length=0)
    for i in range(len(species) - 1):
        ax.axvline(i + 0.5, color="0.85", lw=0.5, zorder=1)
    if ref is not None:
        ax.axhline(1.0, color="0.4", lw=0.6, ls=":", zorder=2)
    return species


def figure(data, co):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    panels = [
        (None, (1e13, 1e22), OBJECTS,
         r"$N_{\rm col}\,\Omega\,d^2$  [cm$^{-2}$ arcsec$^2$ kpc$^2$]",
         "Numbers of molecules"),
        ("CS", (2e-3, 1e5), [o for o in OBJECTS if "CS" in data[o]],
         r"$n_X\,/\,n_{\rm CS}$",
         "Relative to CS (red novae and OH231.8 have no CS measurement)"),
        ("SO", (3e-4, 1e4), OBJECTS, r"$n_X\,/\,n_{\rm SO}$", "Relative to SO"),
        ("CO", (2e-6, 1.0), [o for o in OBJECTS if "CO" in data[o]],
         r"$n_X\,/\,n_{\rm CO}$",
         "Relative to CO (MUBLO CO from $^{13}$CO, $^{12}$C/$^{13}$C = 25)"),
    ]
    os.makedirs(FIGDIR, exist_ok=True)

    def legend(ax, objects, ncol):
        h = [Patch(facecolor=COLORS[o], edgecolor="k", lw=0.4,
                   label="%s (%s)" % (o, KIND[o])) for o in objects]
        h.append(Patch(facecolor="none", edgecolor="0.3", hatch="/////",
                       label="upper / lower limit"))
        ax.legend(handles=h, ncol=ncol, fontsize=8.5, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), frameon=False)

    note = (r"$\dagger$ from H$^{13}$CO$^+$, HN$^{13}$C $\times$ $^{12}$C/$^{13}$C = 25.  "
            + r"Gray bars on MUBLO values: $^{12}$C/$^{13}$C = %.0f-%.0f; tick on CO: optically thin $^{12}$CO floor.  " % C12_C13_RANGE
            + "Shaded: hydrogen-bearing.\n"
            r"n/m, not measured: no AlOH line in the bands; AlO $N$=9-8 ($E_u$ = 83 K) "
            r"blends with SO 8$_8$-7$_7$; H$_2$S only at $E_u$ = 282 K.")

    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 4.2 * len(panels)))
    for ax, (ref, ylim, objs, ylab, title) in zip(axes, panels):
        draw(ax, data, ref, ylim, objs, co=co)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10.5, loc="left")
    legend(axes[0], OBJECTS, 4)
    axes[-1].text(0.0, -0.17, note, transform=axes[-1].transAxes, fontsize=8.5,
                  va="top")
    fig.tight_layout(h_pad=2.2)
    out = os.path.join(FIGDIR, "MUBLO_abundance_comparison")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s.{png,pdf}" % out)

    # one panel per file, for slides
    for ref, ylim, objs, ylab, title in panels:
        fig, ax = plt.subplots(figsize=(15, 4.8))
        draw(ax, data, ref, ylim, objs, co=co)
        ax.set_ylabel(ylab)
        legend(ax, objs, 4 if len(objs) > 4 else len(objs))
        ax.text(0.0, -0.11, note, transform=ax.transAxes, fontsize=8, va="top")
        tag = "abs" if ref is None else "%snorm" % ref
        fn = os.path.join(FIGDIR, "MUBLO_abundance_comparison_%s.png" % tag)
        fig.savefig(fn, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("wrote %s" % fn)


def write_table(data):
    rows = []
    for obj in OBJECTS:
        for sp in SPECIES:
            if sp not in data[obj]:
                continue
            val, flag = data[obj][sp]
            r = dict(object=obj, species=sp, log_NOmegad2=round(float(val), 3),
                     flag=flag)
            for ref in ("CS", "SO", "CO"):
                rr = ratio(data, obj, sp, ref) if sp != ref else None
                r["log_X_%s" % ref] = np.nan if rr is None else round(float(rr[0]), 3)
                r["flag_X_%s" % ref] = "" if rr is None else rr[1]
            rows.append(r)
    t = Table(rows=rows)
    t.meta["comment"] = ["log10 N Omega d^2 in cm^-2 arcsec^2 kpc^2; "
                         "ratios are molecule-number ratios; "
                         "see abundance_comparison.py for sources"]
    t.write(OUTTAB, overwrite=True)
    print("wrote %s" % OUTTAB)
    return t


def main():
    with open(RESULTS) as fh:
        res = json.load(fh)
    co = mublo_co(res)
    data = build(res, co)
    t = write_table(data)
    print("\nMUBLO, molecule-number ratios:")
    for r in t[t["object"] == "MUBLO"]:
        print("   %-6s  X/CS %s%-8.3g X/SO %s%-8.3g X/CO %s%.3g"
              % (r["species"],
                 "<" if r["flag_X_CS"] == "ul" else " ", 10 ** r["log_X_CS"],
                 "<" if r["flag_X_SO"] == "ul" else " ", 10 ** r["log_X_SO"],
                 "<" if r["flag_X_CO"] == "ul" else " ", 10 ** r["log_X_CO"]))
    figure(data, co)


if __name__ == "__main__":
    main()

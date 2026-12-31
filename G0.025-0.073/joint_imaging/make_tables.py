#!/usr/bin/env python3
"""
Generate the manuscript's tables and quoted numbers from the analysis output.

Three successive revisions of the write-up shipped numbers from a superseded
run, each time because the tables were maintained by hand and only spot-checked
after the code changed.  The fix is structural: every number the manuscript
quotes is written here from ``line_results.ecsv`` and ``results.json``, and the
manuscript inputs the result.  Editing a constant in the analysis and
re-running now propagates to the text automatically, and a stale table becomes
impossible rather than merely unlikely.

Outputs, all under mublo_paper2/:

  tab_lines.tex    the detected-line and upper-limit transition table
  tab_limits.tex   column limits normalised to N(CS): the per-pixel limits and,
                   beside them, the matched-filter limits of
                   species_matched_filter.py; for HCN the second column is
                   the red-wing measurement of swept_up_limits.py
  numbers.tex      \\newcommand macros for every scalar quoted in prose

Usage:
    python make_tables.py
"""
import json
import re
import os
import sys

import numpy as np
from astropy.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import molecules as mol  # noqa: E402
import species_matched_filter as smf  # noqa: E402
import so_labels  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "cs_analysis")
MFDIR = os.path.join(config.WORKROOT, "species_filter")
APFITS = os.path.join(config.WORKROOT, "cs_analysis", "line_aperture_fits.ecsv")
SWEPT = os.path.join(config.WORKROOT, "swept_up", "limits.json")
PAPER = os.path.join(config.ROOT, "mublo_paper2")

# LaTeX rendering of the species names, and of the transition labels which the
# analysis carries in a plain-text form.
TEX_SPECIES = {
    "CS": "CS", "SO": "SO", "SO2": "SO$_2$", "34SO": "$^{34}$SO",
    "HCN": "HCN", "HN13C": "HN$^{13}$C", "H13CO+": "H$^{13}$CO$^+$",
    "HNCO": "HNCO", "CH3OH": "CH$_3$OH", "HC3N": "HC$_3$N",
    "H2CS": "H$_2$CS", "H2CO": "H$_2$CO", "CCH": "CCH",
    "HCS+": "HCS$^+$", "HOCO+": "HOCO$^+$", "OCS": "OCS", "SiO": "SiO",
    "C3N": "C$_3$N", "SiN": "SiN", "N2O": "N$_2$O", "C4H": "C$_4$H",
    "CH3CCH": "CH$_3$CCH", "CCS": "CCS",
}
# Order-of-magnitude reference abundances relative to CS, for orientation only.
TYPICAL = {
    "HCN": "$1$--$10$", "HC3N": "$0.1$--$1$", "HNCO": "$0.5$--$2$",
    "HCS+": "$\\sim0.1$", "HOCO+": "$\\sim0.01$", "H2CS": "$\\sim0.3$",
    "CH3OH": "$\\sim1$", "CCH": "$5$--$10$", "H2CO": "$\\sim2$",
}
NITROGEN = {"HCN", "HN13C", "HNCO", "HC3N"}
# The matched-filter limits use CDMS line strengths throughout.  For these two
# lines molecules.py, and so the per-pixel limits, carries a larger Einstein A
# (it matches the JPL entry); log10 of the CDMS value is given here.
CDMS_LOGA = {"CCH": ("CCH10", -5.816), "HCS+": ("HCSp21", -4.955)}
# A per-pixel limit at least this many times the matched-filter one counts as
# improved by the matched filter.
MF_DEEPER = 1.5
# LaTeX control sequences cannot contain digits, so each species needs a
# letters-only tag for the generated \newcommand names.
TAG = {
    "CS": "CS", "SO": "SO", "SO2": "SOtwo", "34SO": "SOfour",
    "HCN": "HCN", "HN13C": "HNthirteenC", "H13CO+": "HthirteenCOp",
    "HNCO": "HNCO", "CH3OH": "CHthreeOH", "HC3N": "HCthreeN",
    "H2CS": "HtwoCS", "H2CO": "HtwoCO", "CCH": "CCH", "HCS+": "HCSp",
    "HOCO+": "HOCOp", "OCS": "OCS", "SiO": "SiO",
}


def tex_transition(t):
    """'4(3,1)-3(2,2)' -> '$4_{3,1}$--$3_{2,2}$'; '2-1' -> '$2$--$1$'."""
    parts = t.split("-")
    if len(parts) != 2:
        return t
    out = []
    for p in parts:
        if "(" in p:
            j, sub = p.split("(", 1)
            sub = sub.rstrip(")")
            out.append("$%s_{%s}$" % (j, sub))
        else:
            out.append("$%s$" % p)
    return "--".join(out)


def fmt(x, digits=2):
    """A number in LaTeX scientific notation, without math delimiters.

    The macros are used inside existing math -- an ``align*`` block and inline
    ``$...$`` -- so they must not carry their own ``$``.
    """
    if not np.isfinite(x):
        return "\\nodata"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    return "%.*f\\times10^{%d}" % (digits, m, e)


def ratio_txt(ratio):
    """A column ratio as the tables print it: two or three decimals."""
    return (("%.3f" % ratio) if ratio < 0.1 else
            ("%.2f" % ratio) if ratio < 10 else ("%.0f" % ratio))


def tex_list(items):
    """'a, b and c'."""
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def main():
    t = Table.read(os.path.join(OUTDIR, "line_results.ecsv"))
    # the labels come from molecules.py; the stored table keeps those of the run that wrote it
    t["transition"] = [mol.LINE_BY_KEY[k]["transition"] for k in t["key"]]
    with open(os.path.join(OUTDIR, "results.json")) as fh:
        R = json.load(fh)
    os.makedirs(PAPER, exist_ok=True)
    beam = R.get("beam_arcsec", 0.25)

    det = t[t["detected"] & np.isfinite(t["W"])]
    det.sort("eupper")
    # W, peak and sigma of the detected lines: Gaussian fits to the aperture-mean
    # spectra in one common 0.5" aperture (line_aperture_fits.py), not medians of
    # the per-pixel fits, whose pixel sets differ from line to line.
    ap = Table.read(APFITS)
    apk = dict((r["key"], r) for r in ap)
    missing = [k for k in det["key"] if k not in apk]
    if missing:
        raise ValueError("no aperture fit for %s; run line_aperture_fits.py" % missing)
    if any(apk[k]["railed"] for k in det["key"]):
        raise ValueError("an aperture fit sits on a width bound")
    lim = t[~t["detected"]]
    lim.sort(["eupper"])

    # ---- Table 1: transitions
    rows = []
    for r in det:
        a = apk[r["key"]]
        wd = 0 if a["W"] >= 100 else 1
        rows.append("%-14s & %-22s & %9.4f & %5.1f & $%.2f$ & %2d & $%.*f\\pm%.*f$ & "
                    "%.2f & $%.0f\\pm%.0f$ \\\\"
                    % (TEX_SPECIES.get(r["species"], r["species"]),
                       tex_transition(r["transition"]), r["freq"], r["eupper"],
                       r["loga"], r["gu"], wd, a["W"], wd, a["eW"], a["peak"],
                       a["sigma"], a["esigma"]))
    rings = ap.meta["perpixel_sigma_rings"]
    so87, cs76 = rings["SO8877"], rings["CS76"]
    lines_note = (
        "$W$, $T_B^{\\rm peak}$ and $\\sigma_v$ come from a Gaussian plus a constant fitted to the mean spectrum "
        "in a $%.1f\\arcsec$ radius aperture on the source (the aperture of the SO rotation diagram), binned to "
        "$10$~\\kms; $W$ is the integral of the Gaussian.\n"
        "Uncertainties are the formal fit errors multiplied by the scatter of the same aperture at source-free "
        "positions; flux-scale uncertainties ($5$, $10$ and $20$\\%% in Bands 3, 7 and 9) are not included.\n"
        "SO $8_8$--$7_7$ lies close to the edge of its spectral window, which truncates the profile at "
        "$+197$~\\kms; the fit uses the channels that are covered.\n"
        "In per-pixel fits at $%.2f\\arcsec$ resolution, SO $8_8$--$7_7$ is narrower within $%.1f\\arcsec$ of the "
        "center (median $\\sigma_v=%.0f$~\\kms) than at $%.1f$--$%.1f\\arcsec$ ($%.0f$~\\kms), and CS $7$--$6$ is "
        "narrower within $%.2f\\arcsec$ ($%.0f$~\\kms); the aperture fit averages over these regions.\n"
        % (float(ap["radius_arcsec"][0]), beam, so87[1]["r_hi"],
           np.median([g["sigma_med"] for g in so87[:2]]), so87[2]["r_lo"], so87[2]["r_hi"], so87[2]["sigma_med"],
           cs76[0]["r_hi"], cs76[0]["sigma_med"]))
    lrows = []
    blended = []
    detnames = set("%s %s" % (r["species"], r["transition"]) for r in det)
    for r in lim:
        if r["key"] not in apk:
            raise ValueError("no aperture limit for %s; run line_aperture_fits.py" % r["key"])
        a = apk[r["key"]]
        mark = ""
        # mark a blend only when the other line is one of the detected lines
        blend = "" if np.ma.is_masked(a["blend"]) else so_labels.relabel(str(a["blend"]))
        if blend and blend.split(" (")[0] in detnames:
            mark = "\\tablenotemark{a}"
            blended.append((r, a))
        lrows.append("%-14s & %-22s & %9.4f & %5.1f & $%.2f$ & %2d & $<%.0f$%s & "
                     "\\nodata & \\nodata \\\\"
                     % (TEX_SPECIES.get(r["species"], r["species"]),
                        tex_transition(r["transition"]), r["freq"], r["eupper"],
                        r["loga"], r["gu"], a["limitW"], mark))
    if len(blended) > 1:
        raise ValueError("the table note covers one blended line; %d are flagged" % len(blended))

    with open(os.path.join(PAPER, "tab_lines.tex"), "w") as fh:
        fh.write("%% generated by joint_imaging/make_tables.py -- do not edit\n")
        fh.write("\\begin{deluxetable*}{llrrrrrrr}\n")
        # caption and one-sentence-per-line notes follow the Overleaf edit of fcfb12c
        fh.write("\\tablecaption{Spectral Lines observed\\label{tab:lines}}\n")
        fh.write("\\tablehead{\\colhead{Species} & \\colhead{Transition} & "
                 "\\colhead{$\\nu$} &\n"
                 "\\colhead{$\\Eu$} & \\colhead{$\\log A$} & \\colhead{$g_u$} & "
                 "\\colhead{$W$} &\n"
                 "\\colhead{$T_B^{\\rm peak}$} & \\colhead{$\\sigma_v$} \\\\\n"
                 "& & \\colhead{(GHz)} & \\colhead{(K)} & & & "
                 "\\colhead{(K \\kms)} & \\colhead{(K)} &\n"
                 "\\colhead{(\\kms)}}\n")
        fh.write("\\startdata\n")
        fh.write("\\multicolumn{9}{c}{\\textit{Detected}}\\\\\n")
        fh.write("\n".join(rows) + "\n")
        fh.write("\\multicolumn{9}{c}{\\textit{Not detected ($3\\sigma$ upper "
                 "limits, Section~\\ref{sec:hydrogen})}}\\\\\n")
        fh.write("\n".join(lrows) + "\n")
        fh.write("\\enddata\n")
        blend_note = ""
        if blended:
            r, a = blended[0]
            name, dv = re.match(r"(.+) \(([+-]?[\d.]+) km/s\)", so_labels.relabel(str(a["blend"]))).groups()
            prow = [d for d in det if "%s %s" % (d["species"], d["transition"]) == name][0]
            blend_note = ("$^{\\rm a}$Blended with %s %s, $%.0f$~\\kms\\ away; the filter output ($%.0f$~K~\\kms) "
                          "is dominated by that line, so the entry bounds the sum.\n"
                          % (TEX_SPECIES.get(prow["species"], prow["species"]),
                             tex_transition(prow["transition"]), abs(float(dv)), a["W_mf"]))
        fh.write("\\tablecomments{\n" + lines_note +
                 "Line parameters are from the CDMS \\citep{Muller2001,Muller2005,Endres2016} and JPL "
                 "\\citep{Pickett1998} catalogs.\n"
                 "Upper limits use the same aperture: a matched filter with the source profile ($v=45$~\\kms, "
                 "$\\sigma_v=67$~\\kms), its error scaled to the scatter of the same aperture at source-free "
                 "positions, and the limit is the measured value, if positive, plus $3\\sigma$.\n" + blend_note +
                 "}\n")
        fh.write("\\end{deluxetable*}\n")

    # ---- Table 2: column limits normalised to N(CS)
    # The per-pixel limits, and beside them the 3 sigma limits of
    # species_matched_filter.py (CS 2-1 cube as template), divided by the CS
    # 2-1 opacity factor so that both columns refer to the same N(CS).
    ncs = R["N_CS"]
    mf = Table.read(os.path.join(MFDIR, "species_combined.ecsv"))
    mfl = dict((r["species"], float(r["ratio_CS_ul3_tau"])) for r in mf)
    tfac = float(mf["ratio_CS_ul3_thin"][0] / mf["ratio_CS_ul3_tau"][0])
    # HCN 1-0 is detected in the red line wing (swept_up_limits.py): the entry
    # is that measurement, with the same T_ex and CS opacity factor.
    sw = json.load(open(SWEPT))
    hw = sw["hcn_wing"]["windows"]["red"]
    if abs(sw["hcn_wing"]["tau_factor"] - tfac) > 1e-6:
        raise ValueError("swept_up_limits.py used a different CS opacity factor; rerun it")
    wing = hw["rings"]["0.0-0.7"]
    mf_entry = {"HCN": "$%s\\pm%s$" % (ratio_txt(wing["ratio"]), ratio_txt(wing["ratio_err"]))}
    hb, hf = [], []
    for r in lim:
        sp = r["species"]
        if sp == "CS":
            continue                      # CS 13-12 is not a hydrogen test
        ratio = r["limitN"] / ncs
        txt = ("%-14s & %-3s & %-3s & $<%s$ & %s & %s \\\\"
               % (TEX_SPECIES.get(sp, sp),
                  "yes" if sp in mol.HYDROGEN_BEARING else "no",
                  "yes" if sp in NITROGEN else "no",
                  ratio_txt(ratio),
                  mf_entry[sp] if sp in mf_entry
                  else ("$<%s$" % ratio_txt(mfl[sp])) if sp in mfl else "\\nodata",
                  TYPICAL.get(sp, "\\nodata")))
        (hb if sp in mol.HYDROGEN_BEARING else hf).append((sp, ratio, txt))
    hbn = [x for x in hb if x[0] in NITROGEN]
    hbo = [x for x in hb if x[0] not in NITROGEN]
    for grp in (hbn, hbo, hf):
        grp.sort(key=lambda x: x[1])
    # how the two sets of limits compare, for the table comments and the text
    gain = [(x[0], x[1] / mfl[x[0]]) for x in hbn + hbo + hf if x[0] in mfl]
    deeper = [g for g in gain if g[1] >= MF_DEEPER]
    similar = [g for g in gain if g[1] < MF_DEEPER]
    mf_only = [r for r in mf if r["species"] not in set(lim["species"])]
    cdms = dict((sp, 10 ** (mol.LINE_BY_KEY[key]["loga"] - loga))
                for sp, (key, loga) in CDMS_LOGA.items())
    ocs_snr = float(mf["snr"][mf["species"] == "OCS"][0])

    pas = [float(k) for k, x in hw["sectors"]["hcn"].items() if x["snr"] >= 3]
    inner, outer = hw["rings"]["0.0-0.3"], hw["rings"]["0.3-0.7"]
    hcn_note = ("The HCN entry in the 3D-filter column is a measurement. In "
                "the red line wing ($+%.0f$ to $+%.0f$~\\kms, outside the "
                "velocities of the surrounding cloud) HCN $1$--$0$ is detected "
                "at $%.1f\\sigma$ against the scatter of the same "
                "$%.1f\\arcsec$ aperture placed at off-source positions, and "
                "the entry is its ratio to CS $2$--$1$ in the same window and "
                "aperture. The HCN emission is brightest $0.3$--$0.7\\arcsec$ "
                "from the center, at position angles $%.0f$--$%.0f^\\circ$; "
                "the ratio is $%s\\pm%s$ within $0.3\\arcsec$ and $%s\\pm%s$ "
                "at $0.3$--$0.7\\arcsec$. Over the full line profile the "
                "filter gives $<%s$, because ambient HCN emission and "
                "resolved-out negative structure at $-40$ to $+75$~\\kms\\ "
                "cancel part of the line; the per-pixel limit is affected in "
                "the same way."
                % (sw["windows"]["red"][0], sw["windows"]["red"][1], wing["snr_hcn"],
                   sw["r_ap_arcsec"], min(pas), max(pas),
                   ratio_txt(inner["ratio"]), ratio_txt(inner["ratio_err"]),
                   ratio_txt(outer["ratio"]), ratio_txt(outer["ratio_err"]),
                   ratio_txt(mfl["HCN"])))
    with open(os.path.join(PAPER, "tab_limits.tex"), "w") as fh:
        fh.write("%% generated by joint_imaging/make_tables.py -- do not edit\n")
        fh.write("\\begin{deluxetable}{llcccr}\n")
        fh.write("\\tablecaption{Column limits, normalized to "
                 "CS\\label{tab:hydrogen}}\n")
        fh.write("\\tablehead{\\colhead{Species} & \\colhead{H} & "
                 "\\colhead{N} &\n"
                 "\\multicolumn{2}{c}{$N/N(\\mathrm{CS})$} & "
                 "\\colhead{Typical} \\\\\n"
                 "& & & \\colhead{per pixel} & "
                 "\\colhead{3D filter} &}\n\\startdata\n")
        fh.write("\n".join(x[2] for x in hbn) + "\n\\hline\n")
        fh.write("\n".join(x[2] for x in hbo) + "\n\\hline\n")
        fh.write("\n".join(x[2] for x in hf) + "\n")
        fh.write("\\enddata\n")
        h13 = dict((x[0], x[1]) for x in hb)
        fh.write("\\tablecomments{Columns H and N indicate whether the species "
                 "contains hydrogen and nitrogen. ``Typical'' is an "
                 "order-of-magnitude guide for Galactic Center and dense-cloud "
                 "gas, intended only to indicate which limits are constraining; "
                 "we have not attempted a matched literature compilation, and "
                 "these values should not be used quantitatively. Limits for "
                 "the $^{13}$C isotopologues refer to the isotopologue; "
                 "multiplying by a Galactic Center $^{12}$C/$^{13}$C "
                 "$\\approx%.0f$ gives $N(\\mathrm{HCO^+})/N(\\mathrm{CS}) < "
                 "%.2f$ and $N(\\mathrm{HNC})/N(\\mathrm{CS}) < %.2f$ from the "
                 "per-pixel limits. "
                 % (mol.C12_C13, h13.get("H13CO+", np.nan) * mol.C12_C13,
                    h13.get("HN13C", np.nan) * mol.C12_C13))
        fh.write("The per-pixel column applies a filter matched to the line "
                 "profile pixel by pixel. The 3D-filter column gives "
                 "$3\\sigma$ limits from a three-dimensional matched filter "
                 "that uses the CS $2$--$1$ cube as its template in position "
                 "and velocity, at "
                 "$T_{\\rm ex} = %.0f$~K. Each is the measured value, if "
                 "positive, plus three times the largest of three noise "
                 "estimates: an analytic one from the channel noise and its "
                 "correlation, the scatter of the filter on line-free channels, "
                 "and the scatter of the same filter at off-source positions "
                 "in the surrounding field. They are divided by the CS "
                 "$2$--$1$ opacity factor $\\tau/(1-e^{-\\tau}) = %.2f$, so "
                 "that both columns refer to the same $N(\\mathrm{CS})$. OCS "
                 "is measured at $%.1f\\sigma$ by this filter, so its entry "
                 "bounds a candidate detection. %s The 3D-filter limits use "
                 "CDMS line strengths; the per-pixel limits for CCH and "
                 "HCS$^+$ use Einstein $A$ values larger by factors %.2f and "
                 "%.2f and would be looser by those factors on the CDMS "
                 "scale. The 3D filter also covers %s, which have no "
                 "per-pixel limit; their limits on $N/N(\\mathrm{CS})$ are "
                 "%s, respectively.}\n"
                 % (smf.TEX, tfac, ocs_snr, hcn_note, cdms["CCH"], cdms["HCS+"],
                    tex_list(TEX_SPECIES.get(r["species"], r["species"])
                             for r in mf_only),
                    tex_list("$<%s$" % ratio_txt(float(r["ratio_CS_ul3_tau"]))
                             for r in mf_only)))
        fh.write("\\end{deluxetable}\n")

    # ---- numbers.tex
    # \providecommand, and names that cannot collide with the symbol macros the
    # manuscript defines for itself (\Tex is T_ex, not its value).
    def cmd(name, value):
        return "\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n" % (
            name, name, value)

    nh2 = R.get("NH2", np.nan)
    with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
        fh.write("%% generated by joint_imaging/make_tables.py -- do not edit\n")
        fh.write(cmd("Npix", "%d" % R["npix"]))
        fh.write(cmd("FitArea", "%.2f" % R["area"]))
        fh.write(cmd("TexVal", "%.1f" % R["tex"]))
        fh.write(cmd("TexLo", "%.1f" % R["tex_lo"]))
        fh.write(cmd("TexHi", "%.1f" % R["tex_hi"]))
        fh.write(cmd("RedChiSq", "%.1f" % R["redchi2"]))
        fh.write(cmd("SigmaV", "%.0f" % R.get("sigma_v", np.nan)))
        fh.write(cmd("MatchedBeam", "%.2f" % beam))
        for sp, tag in (("CS", "CS"), ("SO", "SO"), ("SO2", "SOtwo"),
                        ("34SO", "SOfour")):
            if "N_" + sp in R:
                fh.write(cmd("N%s" % tag, fmt(R["N_" + sp])))
                fh.write(cmd("Tau%s" % tag, "%.2f" % R["tau_" + sp]))
        if np.isfinite(nh2):
            fh.write(cmd("NHtwo", fmt(nh2)))
        for name, tag in (("dust_alpha_lo", "AlphaLo"),
                          ("dust_alpha_hi", "AlphaHi"),
                          ("dust_alpha", "Alpha"),
                          ("dust_tdust", "Tdust"),
                          ("dust_chi2", "DustChiSq")):
            if name in R:
                fh.write(cmd(tag, "%.2f" % R[name]))
        # ratios and abundances quoted in the text
        for r in lim:
            sp = r["species"]
            tag = TAG.get(sp, "".join(ch for ch in sp if ch.isalpha()))
            ratio = r["limitN"] / ncs
            fh.write(cmd("Lim%sCS" % tag, ratio_txt(ratio)))
            if np.isfinite(nh2):
                fh.write(cmd("Abun%s" % tag, fmt(r["limitN"] / nh2, 1)))
        # the matched-filter limits beside them
        for sp, _ in gain:
            fh.write(cmd("LimMF%sCS" % TAG[sp], ratio_txt(mfl[sp])))
        # HCN in the red wing, and the ambient density allowed by the swept-up
        # gas (swept_up_limits.py)
        fh.write(cmd("HCNwingCS", ratio_txt(wing["ratio"])))
        fh.write(cmd("HCNwingCSerr", ratio_txt(wing["ratio_err"])))
        fh.write(cmd("HCNwingSNR", "%.1f" % wing["snr_hcn"]))
        fh.write(cmd("HCNwingInnerCS", ratio_txt(inner["ratio"])))
        fh.write(cmd("HCNwingInnerCSerr", ratio_txt(inner["ratio_err"])))
        fh.write(cmd("HCNwingOuterCS", ratio_txt(outer["ratio"])))
        fh.write(cmd("HCNwingOuterCSerr", ratio_txt(outer["ratio_err"])))
        fh.write(cmd("HCNwingPAlo", "%.0f" % min(pas)))
        fh.write(cmd("HCNwingPAhi", "%.0f" % max(pas)))
        amb = sw["species"]
        fh.write(cmd("AmbNmaxHCN", fmt(amb["HCN10"]["by_tex"]["11.584"]["n_lim"], 1)))
        fh.write(cmd("AmbNmaxHCNwarm", fmt(amb["HCN10"]["by_tex"]["20.0"]["n_lim"], 1)))
        fh.write(cmd("AmbMswHCN", "%.1f" % amb["HCN10"]["by_tex"]["11.584"]["M_lim"]))
        fh.write(cmd("AmbNmaxHNCO", fmt(amb["HNCO404"]["by_tex"]["11.584"]["n_lim"], 1)))
        fh.write(cmd("MFdeeperN", "%d" % len(deeper)))
        fh.write(cmd("MFdeeperLo", "%.1f" % min(g[1] for g in deeper)))
        fh.write(cmd("MFdeeperHi", "%.1f" % max(g[1] for g in deeper)))
        fh.write(cmd("MFsimilarSpecies",
                     tex_list(TEX_SPECIES.get(g[0], g[0]) for g in similar)))
        if "N_SO" in R and "N_34SO" in R:
            fh.write(cmd("SOratio", "%.1f" % (R["N_SO"] / R["N_34SO"])))
        sulphur = sum(R.get("N_" + s, 0.0) for s in ("CS", "SO", "SO2", "34SO"))
        fh.write(cmd("NSulphur", fmt(sulphur)))

    for f in ("tab_lines.tex", "tab_limits.tex", "numbers.tex"):
        print("wrote %s" % os.path.join(PAPER, f))


if __name__ == "__main__":
    main()

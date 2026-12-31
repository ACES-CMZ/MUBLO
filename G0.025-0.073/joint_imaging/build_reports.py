#!/usr/bin/env python3
"""
Compile self-contained HTML reports (text + figures, images embedded as base64)
into reports/:

    density_structure.html   radial density structure of the MUBLO (dust + CO/SO)
    dip_search.html          JWST F480M compact-dip search for MUBLO analogs
    roman.html               Roman WFI images, the depth of the shadow from 0.6 to 4.8 um, and the stars projected on it
    historic_movie.html      historic imaging movie of the MUBLO field
    index.html

Inputs are the products of the analysis scripts; numbers in tables are read
from those products, not typed.  Run after plot_fit_models.py,
plot_line_models.py and centre_comparison.py.

Usage:  python build_reports.py
"""
import base64
import html
import json
import os
import pickle
import re
import sys

import markdown
import numpy as np
from astropy.table import Table
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import aces_blind_search  # noqa: E402
import adopted_centre as ac  # noqa: E402
import co_freezeout  # noqa: E402
import density_models as dm_  # noqa: E402
import fit_core_pl_shell as fcps  # noqa: E402
import so_labels  # noqa: E402

JI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(config.ROOT, "png_figures")
DM = os.path.join(config.WORKROOT, "density_models")
DIP = os.path.join(config.WORKROOT, "dip_search")
MOVIE = os.path.join(config.ROOT, "historic_movie", "v2")
OUT = os.path.join(JI, "reports")
AU_KM, AU_CM, YR_S, MSUN_G, MH_G = 1.496e8, 1.496e13, 3.156e7, 1.989e33, 1.674e-24

CSS = """
body{font-family:Georgia,serif;max-width:60rem;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#222}
h1,h2,h3{font-family:Helvetica,Arial,sans-serif}
table{border-collapse:collapse;margin:1rem 0;font-size:.85rem}
th,td{border:1px solid #bbb;padding:.2rem .5rem;text-align:right}
th:first-child,td:first-child{text-align:left}
figure{margin:1.5rem 0}figcaption{font-size:.85rem;color:#444}
img{max-width:100%}code{background:#f2f2f2;padding:0 .2rem}
td.fail{background:#fbe3e3}td.noinfo{background:#fbf5d6}td.pass{background:#e2f3e2}td.marg{background:#fce5cc}
.warn{border-left:4px solid #c60;background:#fff6ee;padding:.5rem 1rem}
h2,h3{scroll-margin-top:1rem}
nav.toc{position:fixed;top:0;left:0;width:16rem;height:100vh;overflow-y:auto;box-sizing:border-box;padding:1rem .75rem;
  border-right:1px solid #ddd;background:#fafafa;font:13px/1.35 Helvetica,Arial,sans-serif}
nav.toc .toc-title{font-weight:bold;margin-bottom:.5rem}
nav.toc a{display:block;color:#345;text-decoration:none;padding:.15rem .3rem;border-left:3px solid transparent}
nav.toc a.l3{padding-left:1.1rem;font-size:12px;color:#567}
nav.toc a:hover{background:#eef}
nav.toc a.active{border-left-color:#c60;background:#fff1e3;color:#000}
@media (min-width:72rem){body{margin-left:18rem}}
@media (max-width:72rem){nav.toc{position:static;width:auto;height:auto;max-height:40vh;border:1px solid #ddd;margin-bottom:1rem}}
"""

TOC_JS = """
(function(){
  var links = Array.prototype.slice.call(document.querySelectorAll('nav.toc a'));
  var heads = links.map(function(a){ return document.getElementById(a.getAttribute('href').slice(1)); });
  function update(){
    var cur = 0;
    for (var i = 0; i < heads.length; i++) { if (heads[i] && heads[i].getBoundingClientRect().top < 80) cur = i; }
    links.forEach(function(a, i){ a.classList.toggle('active', i === cur); });
    var act = links[cur], nav = document.querySelector('nav.toc');
    if (act && nav && (act.offsetTop < nav.scrollTop || act.offsetTop > nav.scrollTop + nav.clientHeight - 30)) nav.scrollTop = act.offsetTop - nav.clientHeight / 3;
  }
  window.addEventListener('scroll', update, {passive: true});
  update();
})();
"""


HEAD_RE = re.compile(r"<h([23])((?:\s[^>]*)?)>(.*?)</h\1>", re.S)
SECNUM_RE = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2})+)\.?|(\d{1,2}[a-h]?)\.)\s")      # "7a. ", "20. ", "20.2.1 "


def secnum(text):
    m = SECNUM_RE.match(text)
    return (m.group(1) or m.group(2)) if m else None


def heading_text(inner):
    return html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()


def add_toc(title, body):
    """Give every h2/h3 an id and return (nav html, body with ids): a running index for the left sidebar.
    A heading numbered "7a. ..." gets the id "s7a" when that number occurs once on the page (link_sections uses these)."""
    entries, used = [], set()
    nums = [n for n in (secnum(heading_text(h[2])) for h in HEAD_RE.findall(body)) if n]
    unique = {n for n in nums if nums.count(n) == 1}

    def tag(m):
        level, attrs, inner = m.group(1), m.group(2) or "", m.group(3)
        text = heading_text(inner)
        hid = re.search(r'id="([^"]+)"', attrs)
        num = secnum(text)
        if hid:
            hid = hid.group(1)
        elif num in unique:
            hid = "s" + num
            attrs = attrs + ' id="%s"' % hid
        else:
            base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "sec"
            hid, k = base, 2
            while hid in used:
                hid, k = "%s-%d" % (base, k), k + 1
            attrs = attrs + ' id="%s"' % hid
        used.add(hid)
        short = text if len(text) <= 90 else text[:87].rsplit(" ", 1)[0] + "&hellip;"
        entries.append('<a class="l%s" href="#%s" title="%s">%s</a>' % (level, hid, html.escape(text), short if "&hellip;" in short else html.escape(short)))
        return "<h%s%s>%s</h%s>" % (level, attrs, inner, level)
    body = HEAD_RE.sub(tag, body)
    nav = '<nav class="toc"><div class="toc-title">%s</div>%s</nav>' % (title, "".join(entries))
    return nav, body


LINK_SKIP = {"a", "h1", "h2", "h3", "code", "pre", "script", "style", "nav", "title"}
SECTOK = r"\d{1,2}(?:\.\d{1,2})*[a-h]?(?![\w+-]|\.\d)"
SECREF_RE = re.compile(r"(?P<word>\b[Ss]ections?\s+)(?P<list>%s(?:\s*(?:,|and|or|to|&ndash;|\u2013)\s*%s)*)"
                       r"|(?<![\w.#/-])(?P<bare>\d{1,2}[a-h])(?![\w+-])"
                       r"|(?<=\()(?P<dot>\d{1,2}(?:\.\d{1,2})+)(?=\))" % (SECTOK, SECTOK))


def link_sections(body):
    """Link "section 7a", "sections 6 and 10", "(Section 5)" and bare subsection labels such as "(11c)", "in 5c" or "(20.3)"
    to the headings that carry those numbers (ids s7a, s6, ... from add_toc), and the numbers in a table column headed
    "section".  Text inside links, headings, code and scripts is left alone, and labels with no matching heading on
    the page stay plain."""
    ids = set(re.findall(r'<h[23][^>]*\sid="s(\d{1,2}(?:\.\d{1,2})*[a-h]?)"', body))
    a = lambda tok: '<a href="#s%s">%s</a>' % (tok, tok) if tok in ids else tok

    def seccol(t):
        rows = re.findall(r"<tr>.*?</tr>", t.group(0), flags=re.S)
        heads = [heading_text(h).lower() for h in re.findall(r"<th[^>]*>(.*?)</th>", rows[0], flags=re.S)] if rows else []
        if "section" not in heads:
            return t.group(0)
        k = heads.index("section")
        out_ = t.group(0)
        for r in rows[1:]:
            cells = re.findall(r"(<td[^>]*>)(.*?)(</td>)", r, flags=re.S)
            if len(cells) > k and "<a" not in cells[k][1]:
                new = r.replace("".join(cells[k]), cells[k][0] + re.sub(SECTOK, lambda m: a(m.group(0)), cells[k][1]) + cells[k][2], 1)
                out_ = out_.replace(r, new, 1)
        return out_
    body = re.sub(r"<table[^>]*>.*?</table>", seccol, body, flags=re.S)

    def sub(m):
        if m.group("bare") or m.group("dot"):
            return a(m.group("bare") or m.group("dot"))
        return m.group("word") + re.sub(SECTOK, lambda t: a(t.group(0)), m.group("list"))
    out, depth = [], 0
    for part in re.split(r"(<[^>]+>)", body):
        if part.startswith("<"):
            t = re.match(r"</?\s*([a-zA-Z0-9]+)", part)
            if t and t.group(1).lower() in LINK_SKIP and not part.endswith("/>"):
                depth = max(depth + (-1 if part.startswith("</") else 1), 0)
        elif depth == 0 and part.strip():
            part = SECREF_RE.sub(sub, part)
        out.append(part)
    # mentions of the other reports in this directory
    body = re.sub(r"<code>((?:density_structure|co_analysis|dip_search|historic_movie|review)\.html)</code>", r'<a href="\1"><code>\1</code></a>', "".join(out))
    return body.replace("(density report)", '(<a href="density_structure.html">density report</a>)')


def b64(path, mime):
    with open(path, "rb") as fh:
        return "data:%s;base64,%s" % (mime, base64.b64encode(fh.read()).decode())


def code(text):
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def fig(path, caption):
    caption = code(caption)
    mime = "image/gif" if path.endswith(".gif") else "image/png"
    name = os.path.basename(path)
    return '<figure id="fig-%s"><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>' % (
        re.sub(r"[^A-Za-z0-9_-]", "-", os.path.splitext(name)[0]), b64(path, mime), html.escape(name), caption)


def table(header, rows):
    h = "".join("<th>%s</th>" % c for c in header)
    b = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r) for r in rows)
    return "<table><tr>%s</tr>%s</table>" % (h, b)


def page(title, body):
    body = so_labels.relabel(body)          # SO lines as N(J), also where stored tables carry J(N)
    nav, body = add_toc(title, body)
    body = link_sections(body)
    return ("<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<title>%s</title><style>%s</style></head><body>%s<h1>%s</h1>%s<script>%s</script></body></html>" % (title, CSS, nav, title, body, TOC_JS))


def md(text):
    return markdown.markdown(text, extensions=["tables"])


VERDICT_CLASS = {"F": "fail", "N": "noinfo", "P": "pass", "M": "marg"}


def verdict_cells(html_text):
    """Turn a leading [[F]] / [[N]] / [[P]] / [[M]] in a table cell into a light red / yellow / green / orange background."""
    return re.sub(r"<td([^>]*)>\s*\[\[([FNPM])\]\]\s*",
                  lambda m: '<td%s class="%s">' % (m.group(1), VERDICT_CLASS[m.group(2)]), html_text)


#: opacities of the integrated-SED fits, in the order of the 7a / 11a tables and of panels a-g of sed_model_fits.png
SED_MODELS = ("OH94 mrn6", "aC-Z96 DHS", "astrosil DHS", "f_C=0.13 (DHS)", "aC-Z96 CDE", "astrosil grown", "aC-Z96 grown")
P_3SIG = stats.chi2.sf(9, 1)
FIT_LEGEND = ("Cell colours: green p &ge; 0.05; orange 0.0027 &le; p &lt; 0.05 (2&ndash;3&sigma;); red p &lt; 0.0027 (&gt; 3&sigma;), "
              "for &chi;&sup2; with 1 degree of freedom (3 bands, 2 parameters).")


def co13_case_c():
    """13CO-calibrated CO wing numbers (co_emission_13co.py): totals and the per-ring, per-bin table."""
    c = json.load(open(os.path.join(config.WORKROOT, "co", "co13_opacity.json")))
    return c["totals"], Table.read(os.path.join(config.WORKROOT, "co", "co13_opacity_bins.ecsv"))


def co_isotope_grid():
    """Lower-CO line-model grid (co_isotope_line_models.py): the grid table, with the X(13CO) scan in its meta."""
    return Table.read(os.path.join(DM, "co_isotope_models.ecsv"))


def chi2_cell(chi2):
    """'chi2 (p = ...)' for a 1-dof chi2, with a verdict_cells prefix: pass p >= 0.05, marginal to 3 sigma, fail beyond."""
    p = stats.chi2.sf(chi2, 1)
    return "[[%s]]%.2g (p = %.2g)" % ("P" if p >= 0.05 else ("M" if p >= P_3SIG else "F"), chi2, p)


def write_co_fragment(name, body_html):
    """Save an HTML fragment for build_co_report.py (reports/co_fragments/<name>.html)."""
    d = os.path.join(OUT, "co_fragments")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".html"), "w") as fh:
        fh.write(body_html)


# ---------------------------------------------------------------- density report
def pm_section():
    import numpy as np
    from astropy.table import Table
    d = os.path.join(config.WORKROOT, "density_models")
    pos = Table.read(os.path.join(d, "proper_motion_positions.ecsv"))
    lim = Table.read(os.path.join(d, "proper_motion_limits.ecsv"))
    req = Table.read(os.path.join(d, "proper_motion_requirements.ecsv"))
    kms = 4.74047 * 8.2
    ep = {"2012": "2012", "ACES": "ACES 2022", "2025": "2025"}
    prow = [[r["tracer"].replace("_", " "), ep[r["epoch"]], "%.2f" % r["year"], "%.1f" % r["beam"], "%.1f" % r["snr"],
             "%+.2f &plusmn; %.2f" % (r["x"], r["sig_x"]), "%+.2f &plusmn; %.2f" % (r["y"], r["sig_y"]),
             "%.2f / %.2f / %.2f" % (np.hypot(r["stat_x"], r["stat_y"]) / np.sqrt(2), np.hypot(r["meth_x"], r["meth_y"]) / np.sqrt(2), r["sys"])] for r in pos]
    lrow = [[r["tracer"].replace("_", " "), r["pair"].replace("->", "&rarr;"), "%.2f" % r["baseline"],
             "%+.0f &plusmn; %.0f" % (r["mu_ra"], r["sig_ra"]), "%+.0f &plusmn; %.0f" % (r["mu_dec"], r["sig_dec"]),
             "%.1f" % r["signif_zero"], "%.0f (%.0f)" % (r["limit95_total"], r["limit95_total"] * kms)] for r in lim]
    rrow = [[r["config"], "%.1f" % r["stat_mas"], "%.0f" % r["floor_mas"], "%.0f" % r["T_yr"], "%.2f" % r["sigma_mu"],
             "%.1f" % r["mu3sigma"], "%.0f" % r["vt3sigma_kms"]] for r in req]
    c = lim[(lim["tracer"] == "cont") & (lim["pair"] == "fit all")][0]
    c2 = lim[(lim["tracer"] == "cont") & (lim["pair"] == "2012->2025")][0]
    cs = lim[(lim["tracer"] == "CS21_full") & (lim["pair"] == "fit all")][0]
    out = "<h3>1d. No proper motion is detectable in 13 years of data; only same-band B7/B9 repeats could reach ~100 km/s</h3>" + md(f"""
**Result: no detection. The data give upper limits that are an order of magnitude or more above the expected motion.**
`proper_motion.py` compares maps of the same tracer at three epochs (2013.41, 2022.71, 2025.75; baselines 9.3, 12.3 and 3.05 yr).
Because the centroid depends on wavelength, only maps at the same line or in nearly the same continuum band are paired:
the 3 mm continuum (91.9 GHz in 2012, ~99.5 GHz in ACES, 92.7 GHz in 2025), CS 2-1 (the 2012 moment-0 map, &minus;250 to +250 km/s, with ACES and 2025 integrated over the same window)
and SO 3(2)&minus;2(1) (ACES and 2025 only; it is outside the 2012 band).
Each map is convolved to a common circular beam (2.5&Prime; for the continuum, 3.1&Prime; for the lines), and the position is a Gaussian fit within 1.5 beams of the peak.

**Uncertainties.** Per epoch, in quadrature: Monte Carlo noise (white noise smoothed to the beam, scaled to the robust map rms, which includes real structure and so is conservative),
the scatter among estimators and fitting windows, and an **assumed** 0.05&Prime; absolute-astrometry floor. The floor is an assumption, not a measurement; it is small next to the statistical terms.
The 2012 maps contain imaging artefacts (the paper warns against trusting statistical errors alone), so its error bar is a lower bound.

**Expected motion.** An object at rest at the Galactic Centre moves in ICRS at the reflex of the Sun's motion, (&mu;&alpha;cos&delta;, &mu;&delta;) = (&minus;3.15, &minus;5.59) mas/yr, 6.4 mas/yr in total
(Sgr A* &mu;<sub>l</sub> = &minus;6.41, &mu;<sub>b</sub> = &minus;0.22 mas/yr), equal to {6.41 * kms:.0f} km/s at 8.2 kpc; 1 mas/yr is {kms:.1f} km/s.
That is 20 mas over the 2022&rarr;2025 baseline and 79 mas over 2012&rarr;2025.

**What the data say.**

* The most constraining result is the 3 mm continuum: 2012&rarr;2025 gives &mu; = ({c2["mu_ra"]:+.0f} &plusmn; {c2["sig_ra"]:.0f}, {c2["mu_dec"]:+.0f} &plusmn; {c2["sig_dec"]:.0f}) mas/yr
  ({c2["signif_zero"]:.1f}&sigma; from zero) and the three-epoch fit ({c["mu_ra"]:+.0f} &plusmn; {c["sig_ra"]:.0f}, {c["mu_dec"]:+.0f} &plusmn; {c["sig_dec"]:.0f}) mas/yr, a 95% limit of about {c["limit95_total"]:.0f} mas/yr ({c["limit95_total"] * kms:.0f} km/s).
  The reflex motion is consistent with these data (within {c["signif_reflex"]:.1f}&sigma;) and so is zero; the data cannot tell them apart.
* The 2.5&Prime; beam and map S/N of about 9&ndash;12 give a 0.12&ndash;0.22&Prime; error per epoch, far above the shifts to be measured. The ACES&rarr;2025 pair (3 yr) is worse, 0.2&Prime;/3 yr &asymp; 60 mas/yr per axis.
* CS 2-1 three-epoch fit gives &mu;<sub>&alpha;</sub> = {cs["mu_ra"]:+.0f} &plusmn; {cs["sig_ra"]:.0f} mas/yr ({cs["signif_zero"]:.1f}&sigma;). I do not count this as a detection:
  the ACES and 2025 CS maps have S/N of only 3&ndash;6, the 2012 map integrates the ambient cloud that the others partly resolve out, the ACES centroid estimate differs from the Gaussian fit by &gt;1&Prime;,
  and with eleven pair/fit rows in the table a 2.6&sigma; excursion has roughly a 30% chance of appearing at least once (the rows are correlated, so this is approximate). SO 3(2)&minus;2(1) shows no motion either (&lt;1&sigma;).

""")
    out += "<p><strong>Positions</strong> (arcsec east and north of the nominal position; the last column is the per-axis statistical / method / assumed-systematic error).</p>"
    out += table(["tracer", "epoch", "year", "beam (&Prime;)", "S/N", "&Delta;RA cos&delta; (&Prime;)", "&Delta;Dec (&Prime;)", "stat / method / sys (&Prime;)"], prow)
    out += "<p><strong>Proper motions</strong> (mas/yr). The last column is the approximate 95% upper limit on the total motion (|&mu;| + 2&sigma; per axis) in mas/yr, with km/s at 8.2 kpc in parentheses.</p>"
    out += table(["tracer", "pair", "baseline (yr)", "&mu;<sub>&alpha;</sub>cos&delta;", "&mu;<sub>&delta;</sub>", "|&mu;|/&sigma;", "95% limit (km/s)"], lrow)
    out += fig(os.path.join(FIG, "proper_motion.png"),
               "Top: positions per epoch for each tracer (thick bars: statistical error; thin bars: with method scatter and assumed 0.05&Prime; floor); the arrow is the Galactic-reflex shift over the full baseline. "
               "Bottom: proper motions for every epoch pair and the straight-line fit (symlog axis); triangles mark the reflex values.")
    k = 0.70
    out += md(f"""
**What observations would detect it.** For two epochs of equal quality separated by *T*, &sigma;<sub>&mu;</sub> = &radic;2 &sigma;<sub>pos</sub>/*T*, so a 3&sigma; detection of the 6.4 mas/yr reflex needs
&sigma;<sub>pos</sub> &le; 4.5 mas for T = 3 yr and 19 mas for T = 12 yr (left panel below); a 100 km/s intrinsic motion (2.6 mas/yr) needs 1.9 mas at 3 yr.
The statistical position error scales as &sigma;<sub>pos</sub> = k&theta;/(S/N); k = {k:.2f} is the median of my Monte Carlo errors on the 2.5&ndash;3&Prime; maps
and is only indicative for the resolved, ring-like source seen at 0.06&ndash;0.15&Prime;. The table applies it to a **repeat of the 2025 observations** (same bands, same configurations, same
calibrators, imaged identically) with peak S/Ns measured in the native images (B3 19, B7 55, B9 45) and **assumed** calibration floors of 3 and 10 mas per epoch, which I have not verified against the ALMA astrometric specifications.

* Re-imaging the existing 2.5&Prime; data (2012, ACES) cannot do it: &sigma;<sub>pos</sub> &asymp; 0.15&Prime;, about ten times too large for the reflex over 12 yr.
* The 2025 B3 map alone (0.15&Prime;, S/N 19) has a statistical error of about 6 mas per epoch; a 2030 repeat (T &asymp; 5 yr) could detect the reflex motion at 3&sigma; only if the calibration floor is below about 5 mas.
* B7 and B9 (0.06&ndash;0.07&Prime;, S/N 45&ndash;55) reach ~1 mas statistically. With a 3 mas floor a repeat after 5 yr gives &sigma;<sub>&mu;</sub> &asymp; 0.9 mas/yr, so velocities above ~100 km/s (3&sigma;) in the plane of the sky; with a 10 mas floor, ~330 km/s.
  Same-frequency B7 or B9 repeats are the only route to a detection of a ~100 km/s intrinsic motion on a decade baseline, and the reflex becomes detectable within a few years if the floor is a few mas.
* The reflex motion is shared by field sources at the Galactic Centre, so differential astrometry against compact sources in the same field would cancel it and any common phase-calibrator error, leaving the motion relative to the local cloud. Whether such sources exist in the B7/B9 fields has not been checked.
* Matching the beam, uv coverage, continuum windows and imaging in both epochs matters as much as S/N here, because the source is extended and its centroid depends on wavelength, resolution and uv coverage.
""")
    out += table(["configuration", "stat. (mas)", "floor (mas)", "T (yr)", "&sigma;<sub>&mu;</sub> (mas/yr)", "3&sigma; &mu; (mas/yr)", "3&sigma; v<sub>t</sub> (km/s)"], rrow)
    out += fig(os.path.join(FIG, "proper_motion_requirements.png"),
               "Left: position error per epoch needed for a 3&sigma; detection versus baseline for two equal epochs; the dashed line is what the 2012 3 mm continuum achieved. The shaded band is the assumed calibration floor. "
               "Right: statistical position error versus map S/N for several beams (k = 0.70); filled points are the measured 2.5&ndash;3&Prime; epochs, open diamonds the predicted native 2025 maps.")
    return out


def sed_section():
    SED = os.path.join(config.WORKROOT, "dust_sed")
    cf = Table.read(os.path.join(SED, "carbon", "carbon_dust_fits.ecsv"))
    rg = Table.read(os.path.join(SED, "regional_sed.ecsv"))
    hi = Table.read(os.path.join(SED, "regional_sed_b7b9.ecsv"))
    al = np.load(os.path.join(SED, "regional_sed_alpha.npz"))
    import carbon_dust_sed as cds
    kap_, _ = cds.build_opacities()
    tfl = cds.peak_brightness()["B9 TM1"]["tb"]
    bm9 = cds.peak_brightness()["B9 TM1"]["beam"]
    models = list(SED_MODELS)
    rows = []
    # a best fit on a hard edge: the 3 K grid floor, or the hottest T the Spitzer/Herschel ceilings allow
    edge = lambda r: "&dagger;" if r["T"] <= 3.05 else ("&Dagger;" if r["T"] > 20 and r["T95_hi"] - r["T"] < 0.02 * r["T"] else "")
    for sed, lab in (("total", "1&Prime; aperture, compact configuration"), ("core", "0.7&Prime; core, long baselines")):
        for k, m in enumerate(models):
            r = cf[(cf["sed"] == sed) & (cf["model"] == m)][0]
            pan = ' (<a href="#fig-sed_model_fits">%s</a>)' % "abcdefg"[k] if sed == "total" else ""
            rows.append([lab, m + pan, "%.2f" % r["beta_888_3233"], "%.2f" % cds.beta_between(kap_[m], 467., 888.),
                         "%.1f%s (%.1f&ndash;%.1f)" % (r["T"], edge(r), r["T68_lo"], r["T68_hi"]),
                         "%.3g (%.2g&ndash;%.2g)" % (r["M"], r["M68_lo"], r["M68_hi"]), chi2_cell(r["chi2"]), "%.1f" % r["T_floor"], chi2_cell(r["chi2_floor"])])
    ct = Table.read(os.path.join(DM, "compact_colour.ecsv"))
    crat = {}
    for fs in (False, True):
        r7, r9 = ct[(ct["band"] == "B7") & (ct["free_size"] == fs)], ct[(ct["band"] == "B9") & (ct["free_size"] == fs)]
        crat[fs] = np.asarray(r9["flux_mjy"] / r7["flux_mjy"])
        if not fs:
            c7, c9 = np.median(r7["flux_mjy"]), np.median(r9["flux_mjy"])
        else:
            csz = np.median(np.concatenate([r7["size_arcsec"], r9["size_arcsec"]]))

    def tcol(ratio, beta, n7=337e9, n9=641e9, h=6.626e-27, k=1.381e-16):
        f = lambda T: (n9 / n7) ** (3 + beta) * np.expm1(h * n7 / k / T) / np.expm1(h * n9 / k / T) - ratio
        return np.inf if f(1e5) < 0 else brentq(f, 2.0, 1e5)
    rc_ = np.median(crat[False])
    rr_ = json.load(open(os.path.join(DM, "luminosity_budget.json")))["obs"]["ring_ratio_010"]
    ccrows = [["peak at a common 0.10&Prime; beam (point model)", "%.2f / %.2f" % (c7, c9), "%.1f (%.1f&ndash;%.1f)" % (rc_, crat[False].min(), crat[False].max())]
              + ["%.0f" % tcol(rc_, b) for b in (2.0, 1.8, 1.5)],
              ["integrated, free-size Gaussian (FWHM %.2f&Prime;)" % csz, "&ndash;", "%.1f (%.1f&ndash;%.1f)" % (np.median(crat[True]), crat[True].min(), crat[True].max())]
              + ["%.0f" % tcol(np.median(crat[True]), b) for b in (2.0, 1.8, 1.5)],
              ["extended dust, same images (0.25&ndash;0.5&Prime; ring mean; luminosity_budget.py)", "&ndash;", "%.2f" % rr_]
              + ["%.1f" % tcol(rr_, b) for b in (2.0, 1.8, 1.5)],
              ["Rayleigh&ndash;Jeans limit (&nu;<sub>9</sub>/&nu;<sub>7</sub>)<sup>2+&beta;</sup>", "&ndash;", "%.1f / %.1f / %.1f" % tuple((641 / 337) ** (2 + b) for b in (2.0, 1.8, 1.5)), "&infin;", "&infin;", "&infin;"]]
    out = "<h2>7. Dust temperature: no warm centre at 2000 au resolution; at 800 au the compact source is warmer than the shell around it</h2>" + md("""
This section asks whether the dust is heated from the centre. The answer depends on the scale, and three measurements address three scales:

| scale | data | result | subsection |
|---|---|---|---|
| whole source (1&Prime;) | integrated SED, 3 ALMA bands | one optically thin temperature fits for most opacities, but below the Band 9 peak brightness temperature: the dust is not isothermal; a warm compact source on a cold bulk fits without changing the bulk temperature or mass (1 dof) | 7a |
| 2000 au rings (0.25&Prime; matched beam) | 3-band SED per ring | flat, about 13 K (OH94) out to 0.5&Prime;; any central excess is &lt; 1 K | 7b |
| compact source (0.10&Prime;, about 800 au) | B9/B7 colour of the compact source only | 16&ndash;20 K for &beta; = 2&ndash;1.8, against 8&ndash;9 K for the extended dust in the same images at the same &beta;: warmer in every fit variant | 7c |
| hot surface component | JWST F480M | a faint 4.8 &micro;m source at the compact source position, not emission from the cold column | 7d |

Absolute temperatures depend on the opacity law and are uncertain by several K; differences measured with one opacity and one set of images are better determined.
Nothing here measures the dust inside about 250 au of the centre; that needs longer baselines.
""")
    out += "<h3>7a. The integrated SED: one optically thin temperature does not describe the source</h3>" + md(f"""
One-component optically thin dust, S<sub>&nu;</sub> = M &kappa;(&nu;) [B<sub>&nu;</sub>(T) &minus; B<sub>&nu;</sub>(T<sub>CMB</sub>)] / d&sup2;
fitted to the three ALMA bands (3 points, 2 parameters, 1 dof) with the Spitzer/Herschel values as ceilings.
The last two columns are a test of the **isothermal** assumption, not of the opacity. The peak Band 9 brightness temperature ({tfl:.1f} K, Planck, in the {bm9[0]:.2f}&Prime; &times; {bm9[1]:.2f}&Prime; native beam)
is a lower limit on the temperature of the dust in that beam, whatever its optical depth or filling factor. It limits the single T fitted to the 1&Prime; aperture only if all of the dust has that one temperature;
with a temperature gradient the bulk of the mass can be colder. These columns repeat the fit with T &ge; {tfl:.1f} K (the fit lands on the next grid point).
Every total-SED fit is plotted with its residuals and its &chi;&sup2; against temperature in the [figure in section 11a](#fig-sed_model_fits) (panel letters in the table).
{FIT_LEGEND}
""")
    out += verdict_cells(table(["SED", "opacity (figure panel)", "&beta;(93&ndash;338)", "&beta;(338&ndash;642)", "T<sub>d</sub> (K), 68%", "M<sub>dust</sub> (M<sub>&odot;</sub>), 68%",
                                "&chi;&sup2; (1 dof)", "isothermal test, T &ge; %.1f K: T (K)" % tfl, "&chi;&sup2;"], rows)).replace("<table>", '<table id="tab-sed-fits">', 1)
    # grown carbon: chi2 against T with and without the Spitzer/Herschel ceilings (carbon_dust_sed.fit_thin)
    fq, fl, efl, _ = cds.load_sed("compact")
    kg = cds.kappa_function(kap_["aC-Z96 grown"])
    free = cds.fit_thin(fq, fl, efl, kg)
    tt, pp = free["prof_t"]
    c2 = lambda T: pp[np.argmin(abs(tt - T))] + free["chi2"]
    a37 = np.log(fl[1] / fl[0]) / np.log(fq[1] / fq[0])
    a79 = np.log(fl[2] / fl[1]) / np.log(fq[2] / fq[1])
    k3 = kg(fq)
    b37 = float(np.log(k3[1] / k3[0]) / np.log(fq[1] / fq[0]))
    gr = cf[(cf["sed"] == "total") & (cf["model"] == "aC-Z96 grown")][0]
    oth = cf[(cf["sed"] == "total") & np.isin(cf["model"], [m for m in models if m != "aC-Z96 grown"])]
    tot = {m: cf[(cf["sed"] == "total") & (cf["model"] == m)][0] for m in models}
    cor = {m: cf[(cf["sed"] == "core") & (cf["model"] == m)][0] for m in models}
    sig = lambda c: stats.norm.isf(stats.chi2.sf(c, 1) / 2)
    fqc, flc, eflc, _ = cds.load_sed("long")
    slope = lambda f, fl, e: (np.log(fl[1] / fl[0]) / np.log(f[1] / f[0]), np.hypot(e[1] / fl[1], e[0] / fl[0]) / np.log(f[1] / f[0]))
    ac37, eac37 = slope(fqc, flc, eflc)
    at37, eat37 = slope(fq, fl, efl)
    rfr = Table.read(os.path.join(SED, "carbon", "resolved_fit_radial.ecsv"))
    rin = rfr[rfr["r_in"] == 0.0]
    gin = rin[rin["model"] == "aC-Z96 grown"][0]
    # two-temperature fits (two_component_sed.py): warm component from the compact-source colour, cold one fitted
    tc_ = Table.read(os.path.join(SED, "carbon", "two_component_sed.ecsv"))
    tk = tc_[tc_["ok"]]
    tpt, tfs = tk[~tk["free_size"]], tk[tk["free_size"]]
    no_pt = [m for m in models if not np.any(tpt["model"] == m)]
    dT = np.abs(tk["T_c"] - tk["T_single"]).max()
    mr = (tk["M_tot"] / tk["M_single"])
    lr_pt, lr_fs = tpt["L_tot"] / tpt["L_single"], tfs["L_tot"] / tfs["L_single"]
    c2c = {m: np.median(tk["chi2_c"][tk["model"] == m]) for m in models if np.any(tk["model"] == m)}
    out += md(f"""
* The unconstrained fits want T<sub>d</sub> = 7&ndash;13 K for the total SED and 4&ndash;6 K for the core SED, below the {tfl:.1f} K peak Band 9 brightness temperature.
* **Isothermal test.** If all of the dust had one temperature it could not be below {tfl:.1f} K. With T &ge; {tfl:.1f} K only the CDE carbon shape still fits (&chi;&sup2; {tot['aC-Z96 CDE']['chi2_floor']:.1f}).
  Grown silicate goes to {tot['astrosil grown']['chi2_floor']:.1f} ({sig(tot['astrosil grown']['chi2_floor']):.1f}&sigma;) and OH94 to {tot['OH94 mrn6']['chi2_floor']:.0f} ({sig(tot['OH94 mrn6']['chi2_floor']):.1f}&sigma;);
  the small-grain DHS opacities go to {min(tot[m]['chi2_floor'] for m in models[1:4]):.0f}&ndash;{max(tot[m]['chi2_floor'] for m in models[1:4]):.0f} (&gt; 7&sigma;). Grown carbon is unchanged because its fit is already above {tfl:.1f} K.
  So an isothermal source is rejected at &gt; 3&sigma; for OH94 and the three DHS opacities and disfavoured ({sig(tot['astrosil grown']['chi2_floor']):.1f}&sigma;) for grown silicate. This is a result about the temperature structure, not a ranking of the opacities: 7c finds the compact source warmer than the extended dust in the same images,
  and with such a gradient a warm Band 9 peak and a cold bulk are compatible, so the free-T fits stand. Their T<sub>d</sub> is then an emission-weighted mean that absorbs beam filling, optical depth
  and the gradient, and the mass at fixed opacity carries a factor of several from the temperature alone.
* **Two-temperature fit, given minimal weight (`two_component_sed.py`; [figure](#fig-two_component_sed)).** A warm compact component plus a cold extended one. Three bands cannot fix four parameters,
  so the warm component is taken from the compact-source photometry of 7c (its B9/B7 ratio sets T<sub>w</sub>, its B7 flux sets M<sub>w</sub>; 6 point-model and 6 free-size fit variants), and only the cold component is fitted to the remainder (5 data, 4 parameters, 1 dof).
  A variant is dropped if no T<sub>w</sub> reproduces its ratio (above the Rayleigh&ndash;Jeans limit of the opacity), if T<sub>w</sub> &lt; {tfl:.1f} K, or if the warm component alone exceeds the Spitzer/Herschel ceilings: {len(tk)} of {len(tc_)} opacity&ndash;variant pairs remain{", none of the point-model ones for " + " or ".join(no_pt) if no_pt else ""}.
  * The compact source holds {100 * tpt['warm_frac_B9'].min():.1f}&ndash;{100 * tpt['warm_frac_B9'].max():.1f}% of the 1&Prime; Band 9 flux (point model; {100 * tfs['warm_frac_B9'].min():.0f}&ndash;{100 * tfs['warm_frac_B9'].max():.0f}% free-size), so the cold component carries nearly all of it:
    T<sub>c</sub> stays within {dT:.1f} K of the single-temperature value and the total mass within {100 * max(mr.max() - 1, 1 - mr.min()):.0f}%, and the cold-fit &chi;&sup2; is that of the free fit (OH94 {c2c['OH94 mrn6']:.1f}; DHS opacities {min(c2c[m] for m in models[1:4]):.1f}&ndash;{max(c2c[m] for m in models[1:4]):.1f}).
  * T<sub>w</sub> = {tk['T_w'].min():.0f}&ndash;{tk['T_w'].max():.0f} K (median {np.median(tk['T_w']):.0f} K). The warm component raises the luminosity by a factor {lr_pt.min():.1f}&ndash;{lr_pt.max():.1f} (point model) or up to {lr_fs.max():.0f} (free size), so luminosity is what this model leaves least constrained.
  * Result: a warm compact source on a cold bulk removes the conflict between the Band 9 peak and the cold free-T fits without changing the cold temperature or the mass. It does not improve the DHS fits and does not separate the opacities.
    With 1 dof, and a warm component that rests on one flux ratio whose fit variants differ by a factor of about 2 (and which treats the compact source as optically thin, whereas the Band 9 peak implies &tau; &asymp; 0.2&ndash;0.8 for T<sub>w</sub> = 40&ndash;20 K if the source fills the beam, more if it does not), this is a consistency check rather than a measurement.
* **The 0.7&Prime; core SED is flatter than the total. Grown carbon matches that photometry, but it does not fit the same position in the matched images, so the core SED is not evidence for grown carbon.**
  The core 93&ndash;338 GHz slope is {ac37:.2f} &plusmn; {eac37:.2f}, against {at37:.2f} &plusmn; {eat37:.2f} for the total.
  Fitted on its own, the core photometry is matched by grown carbon at {cor['aC-Z96 grown']['T']:.0f} K (p = {stats.chi2.sf(cor['aC-Z96 grown']['chi2'], 1):.2f}), and every other opacity fails (p &le; {max(stats.chi2.sf(cor[m]['chi2'], 1) for m in models if m != 'aC-Z96 grown'):.0e}) at {min(cor[m]['T'] for m in models if m != 'aC-Z96 grown'):.1f}&ndash;{max(cor[m]['T'] for m in models if m != 'aC-Z96 grown'):.1f} K.
  The matched 0.25&Prime; images do not show that flat spectrum at the centre. In the resolved fits grown carbon fits only {gin['nfit']} of the {gin['ndet']} pixels within 0.15&Prime; of the adopted centre, while every other opacity fits all of them (11a).
  Grown carbon also fails the integrated SED (p = {stats.chi2.sf(gr['chi2'], 1):.3f}; &Dagger; below).
  The flat core slope may instead come from flux recovery. The core photometry holds {100 * flc[0] / fl[0]:.0f}% / {100 * flc[1] / fl[1]:.0f}% / {100 * flc[2] / fl[2]:.0f}% of the total B3 / B7 / B9 flux. The aperture is smaller, but the spread between bands suggests that the long-baseline images recover a different share of the extended emission in each band,
  which would change the core slope (not tested). The core rows should be read with that caveat.
* The standing T<sub>d</sub> = 15 K prior used in sections 2&ndash;5 is close to the Band 9 peak brightness temperature and warmer than most free-T fits; it is an assumption, not a result of this fit.
""") + md(f"""
* **&Dagger; Grown carbon does not fit the integrated SED. Its &chi;&sup2; has no temperature minimum, and its {gr['T']:.1f} K is set by the 24 &micro;m ceiling, not by the ALMA data.** The temperature in these fits comes from how far the spectrum falls below the Rayleigh&ndash;Jeans slope 2 + &beta; of each opacity.
  The data have &alpha; = {a37:.2f} between 93 and 338 GHz and {a79:.2f} between 338 and 642 GHz. Grown carbon has &beta; = {b37:.2f} at 93&ndash;338 GHz, so even at infinite temperature its slope there is only {2 + b37:.2f}, flatter than the data.
  Its &chi;&sup2; therefore falls steadily as T rises ({c2(10):.0f} at 10 K, {c2(20):.0f} at 20 K, {c2(50):.1f} at 50 K, {c2(300):.1f} at the 300 K grid edge) and never reaches a good fit (&chi;&sup2; &ge; {free['chi2']:.1f} for 1 dof).
  The Spitzer/Herschel ceilings reject everything above about {gr['T95_hi']:.0f} K, so the best allowed value sits on that edge. The {gr['T']:.1f} K and the luminosity that goes with it (section 11a) are not measurements.
  The best grown-carbon fit to the integrated SED has p = {stats.chi2.sf(gr['chi2'], 1):.3f} ({sig(gr['chi2']):.1f}&sigma;), worse than every other opacity. The resolved per-pixel fits exclude it more firmly: in most of the bright pixels its slope cannot be matched at any temperature (11a).
  Every other opacity in the table has &beta;(93&ndash;338) = {oth['beta_888_3233'].min():.2f}&ndash;{oth['beta_888_3233'].max():.2f}, steep enough that the data need Wien curvature, and a clear &chi;&sup2; minimum at {oth['T'].min():.1f}&ndash;{oth['T'].max():.1f} K for the total SED. The fitted temperature is set mainly by the opacity's &beta;: with three bands, T and &beta; are not separately measured.
""")
    out += fig(os.path.join(FIG, "two_component_sed.png"),
               "two_component_sed.py: two-temperature fits of the 1&Prime; SED. Red dashed: warm component fixed by the compact-source B7/B9 photometry of 7c (open squares; the median-ratio point-model variant is shown); "
               "blue dotted: cold component fitted to the rest with the Spitzer/Herschel ceilings (triangles); green: sum. Last panel: warm (red) and cold (blue) temperatures over the accepted variants (circles point model, squares free size), "
               "single-temperature fit (black tick) and the Band 9 peak brightness temperature (dashed). 5 data, 4 parameters, 1 dof: minimal constraint.")
    out += fig(os.path.join(FIG, "MUBLO_dust_carbon_vs_silicate.png"),
               "Opacities and resolved fits for carbon, silicate and mixed dust (carbon_dust_sed.py). (a) opacities; (b) the SED of the per-pixel fits with optical depth carried, summed over r &lt; 1&Prime;, for four opacities "
               "(these are not the one-temperature fits of the table above, which are plotted in the <a href=\"#fig-sed_model_fits\">figure in 11a</a>); (c)&ndash;(e) per-pixel fit quality, mass and temperature against carbon fraction; "
               "(f) per-pixel and integrated masses for every single composition.")
    out += "<h3>7b. In 2000 au rings the dust is equally warm out to 0.5&Prime;; the apparent cooling beyond depends on Band 3</h3>" + md("""
Mean flux per 0.25&Prime; beam in a central aperture (r &lt; 0.25&Prime;, one beam across) and annuli, centred on the adopted compact source (%+.2f&Prime; E, %+.2f&Prime; N of the nominal position), on the matched 92.7 / 337 / 641 GHz maps. Each region gets a one-component dust fit with optical depth carried (1 dof) for three opacities.
Errors come from a Monte Carlo that draws the flux-scale error of each band once and applies it to every region, because the absolute calibration is common to all regions
and cancels in a comparison; noise is independent per region.
""" % (rg.meta["centre_dE_arcsec"], rg.meta["centre_dN_arcsec"]))
    srows = []
    for r in rg[rg["opacity"] == "OH94 mrn6"]:
        if r["r_out"] > 1.0:
            continue
        k = int(round(2 * r["r_in"] / 0.25 / 2 * 1))   # ring index 0..3
        k = [0.0, 0.25, 0.5, 0.75].index(round(float(r["r_in"]), 2))
        srows.append(["%.2f&ndash;%.2f" % (r["r_in"], r["r_out"]), "%.1f" % r["nbeam"], "%.3f / %.2f / %.1f" % (r["S92_mJy"], r["S337_mJy"], r["S641_mJy"]),
                      "%.2f &plusmn; %.2f" % (al["a_lo"][k][1], 0.5 * (al["a_lo"][k][2] - al["a_lo"][k][0])),
                      "%.2f &plusmn; %.2f" % (al["a_hi"][k][1], 0.5 * (al["a_hi"][k][2] - al["a_hi"][k][0]))]
                     + ["%.1f (%.1f&ndash;%.1f)" % (x["T"], x["T16"], x["T84"]) for x in [rg[(rg["opacity"] == o) & (rg["r_in"] == r["r_in"])][0] for o in OPACITIES_SED]]
                     + ["%+.1f (%+.1f&ndash;%+.1f)" % (r["dT_cen_minus_ring"], r["dT16"], r["dT84"]) if k > 0 else "&ndash;",
                        "%.1f (%.1f&ndash;%.1f)" % tuple(hi[(hi["opacity"] == "OH94 mrn6") & (hi["r_in"] == r["r_in"])][0][c] for c in ("T_B7B9", "T16", "T84"))])
    out += table(["r (&Prime;)", "beams", "S<sub>92</sub> / S<sub>337</sub> / S<sub>641</sub> (mJy per beam)", "&alpha;(92&ndash;337)", "&alpha;(337&ndash;641)",
                  "T<sub>d</sub> OH94", "T<sub>d</sub> aC DHS", "T<sub>d</sub> astrosil DHS", "T<sub>cen</sub>&minus;T<sub>ring</sub> (OH94)", "T from 337/641 colour only (OH94, thin)"], srows)
    out += fig(os.path.join(FIG, "MUBLO_sed_regions.png"),
               "Left: SED shape (normalised to 337 GHz) by radius. Middle: one-component T<sub>d</sub> by radius for three opacities. Right: spectral indices by radius. "
               "Rings beyond 1&Prime; are undetected in Band 9 and are not shown.")
    out += md("""
**What the table shows.** About the compact source, the three-band T<sub>d</sub> is 13.3 K (OH94; 10&ndash;10.3 K for carbon and silicate DHS) in the central beam, 12.8 K at 0.25&ndash;0.5&Prime; and 8.8 K at 0.5&ndash;0.75&Prime;.
Central minus ring: +0.5 K (0.0 to +1.0) for the first ring, +4.4 K (+3.7 to +5.5; carbon and silicate +3.3 and +3.2) for the second, and not constrained at 0.75&ndash;1&Prime; (&minus;2.8 to +7.3 K depending on the opacity).
The intervals cancel the common flux-scale error but not the opacity-law uncertainty. So the dust is as warm in the first ring as at the compact source, and cooler only further out:

* **The outer-ring gradient depends on Band 3.** &alpha;(337&ndash;641) is 2.16, 2.05, 1.89, 2.12 (&plusmn; 0.3&ndash;0.6) from centre outward, so the submillimetre colour changes little;
  temperatures from the 337/641 colour alone are 11.4, 10.7, 9.9 and 11 K (differences +0.8 and +1.6 K against the first two rings). &alpha;(92&ndash;337) is 2.92, 2.96, 2.71, 2.09:
  flat to 0.5&Prime;, then flatter in the outer rings. That is what makes them look colder in the three-band fit.
* **Band 3 could be elevated in the outer rings for non-thermal reasons.** A flat-spectrum component (free-free or synchrotron) or Band 3 recovering more extended flux than Bands 7 and 9
  would lower &alpha;(92&ndash;337) and make the outer dust look colder. The 3 mm images carry spider-like arms that are absent at Bands 7 and 9; if those are real emission, they sit
  in these rings. This has not been separated here, and there is no independent evidence for free-free emission.
* **The outer rings are not well described by one temperature.** &chi;&sup2; for 1 dof rises to 3&ndash;7 at r &gt; 0.5&Prime; for most opacities (&lt; 2 in the central beam and the next ring),
  which points to Band 3 or the filling factor rather than a clean temperature profile.
* **Filtering of extended emission.** The matched 0.25&Prime; images come from different array configurations, and the recovery of extended emission differs by band; that affects the
  outer rings more than the central beam, and would move the colours in the same direction as an excess at one band.

A direct test would be the Band 3 spectral index with the 3 mm arm emission removed, or a joint-configuration Band 3 image with the same uv coverage as Bands 7 and 9.
""")
    out += "<h3>7c. At 0.10&Prime; the compact source is warmer than the dust around it</h3>" + md("""
The 0.25&Prime; rings of 7b dilute anything smaller than about 2000 au. `compact_colour.py` instead convolves the native Band 7 (0.072&Prime; &times; 0.050&Prime;) and Band 9 (0.087&Prime; &times; 0.060&Prime;) images
to a common round 0.10&Prime; beam and fits only the compact source: a Gaussian at the adopted centre on a plane or quadratic background, in boxes of half-width 0.15&ndash;0.25&Prime;.
The ratio is quoted both for the peak at 0.10&Prime; and for the integrated flux of a free-size Gaussian.
""")
    out += table(["measurement", "B7 / B9 (mJy/beam)", "B9/B7 (variants)", "T<sub>col</sub> &beta;=2 (K)", "&beta;=1.8", "&beta;=1.5"], ccrows)
    out += md("""
* The compact source is resolved (FWHM 0.1&ndash;0.2&Prime;, r &asymp; 400&ndash;800 au), so this is a temperature averaged over a few hundred au, not of a central point.
* Its colour is well above that of the extended dust measured the same way: B9/B7 = 7.4 (fit variants 5.4&ndash;7.6) against 3.7 for the 0.25&ndash;0.5&Prime; ring, which is the same in the 0.25&Prime; matched maps.
  At a common &beta; that is 16 vs 8 K (&beta; = 2), 20 vs 9 K (&beta; = 1.8) or 32 vs 10.5 K (&beta; = 1.5). The calibration error is common to both regions and cancels in the difference, and the lowest fit variant (5.4) is still well above the ring, so the difference is not marginal.
  (An earlier version of this section compared the compact source with an assumed ring ratio of about 5, about 11 K, and called the excess 2&sigma;. The ring was not measured in these images then; it is now.)
* The ring temperatures here (8&ndash;10 K) are below the 13 K of 7b because 7b fits three bands with the OH94 opacity, whose effective &beta; between 337 and 641 GHz is about 1.46: at &beta; = 1.46 the ring ratio gives 10.7 K and the compact ratio 35 K. Absolute values depend on &beta;; the contrast does not.
* It is not hot: T &gt; 50 K needs &beta; &le; 1.5 and a ratio near the Rayleigh&ndash;Jeans limit.
* The comparison uses the same &beta; for both regions. If the compact source had smaller &beta; (larger grains), the same ratio would mean a higher temperature; if larger, lower.
* Consequence for heating: a radial colour gradient of this size is what a central source of a few L<sub>&odot;</sub> produces in the section 2 structure, but the 1D model reaches only B9/B7 &asymp; 6 at the luminosities the profiles allow; a radial change of &beta; would also produce it (section 11b).
""")
    out += "<h3>7d. The 4.8 &micro;m counterpart cannot be emission from the cold dust column</h3>" + md("""
`central_source_sed.py` forces a 0.25&Prime; aperture on the adopted compact-source position (the same position in F480M and in the three matched ALMA maps) and fits the three ALMA points with the OH94 opacity:
S(92.7 / 337 / 641 GHz) = 0.48 &plusmn; 0.03 / 20.9 &plusmn; 2.1 / 83 &plusmn; 17 mJy, so the 450 &micro;m (Band 9) point **is a detection** (5&sigma;), and
T<sub>d</sub> = 13.4 &plusmn; 1.6 K, &Sigma;<sub>dust</sub> = 0.065 g cm<sup>&minus;2</sup>, &tau;(641 GHz) = 0.54, 0.097 M<sub>&odot;</sub> (three points, two parameters: &chi;&sup2; &asymp; 0 for 1 dof, so this is a
determination of T<sub>d</sub> for one opacity, not a test of the model). This agrees with the 11&ndash;16 K from the central-beam fits above and with the 15.3 K Band 9 peak brightness temperature (a lower limit for the dust in the native B9 beam) within the error; the aperture includes whatever part of the arc falls in 0.25&Prime;.

The F480M local maximum at the compact-source position is faint: 0.048 &plusmn; 0.004 mJy after aperture correction (0.12 mJy dereddened for A<sub>Ks</sub> = 2.42), about 5&ndash;6&sigma; per pixel; its position coincides with the ALMA source to &lt; 0.02&Prime; because
the aperture is forced there, so the peak search finding a maximum within that distance is the evidence for a source, not a precise position. F212N at the same position is not detected (3&sigma; limit 0.007 mJy; the forced flux is slightly negative, because the annulus
is brighter than the aperture and the source sits in an extinction hole). The fitted column has &tau;(4.8 &micro;m) = 79, so the dust predicts no 4.8 &micro;m emission and the F480M flux cannot come from behind that column.
If it is associated, it must be a hot component at the surface (a blackbody of 1000&ndash;5000 K and 3.5&ndash;17 R<sub>&odot;</sub>, 0.25&ndash;7 L<sub>&odot;</sub>; 46 L<sub>&odot;</sub> at 10<sup>4</sup> K) seen through local extinction beyond the foreground screen, or scattered light, or an unrelated source.
Chance alignment (`jwst_counterpart_test.py`, after fixing an area-unit bug that had made it print 1.00): the nearest F480M source to the compact-source position is 0.04&Prime; away, and the density of sources at least that bright (294 detections in the 0.11 arcmin<sup>2</sup> cutout, 2600 per arcmin<sup>2</sup>) gives p &asymp; 0.004 of a random position landing that close. The counterpart is among the faintest detections, so the list is incomplete at its brightness and the true density, and p, are higher than this; p = 0.004 is therefore a lower limit, by an unmeasured factor (an injection-recovery completeness test would fix it). It is not a test that the two are the same physical object.
""")
    out += fig(os.path.join(FIG, "MUBLO_central_source_sed.png"),
               "SED of the compact source: ALMA points with the cold-dust fit, the F480M detection and F212N limit, and hot-component alternatives.")
    out += md("`carbon_dust_sed.py` &rarr; `central_source_sed.py` &rarr; `sed_regions.py` (Monte Carlo, `--nmc 300`).")
    return out


OPACITIES_SED = ["OH94 mrn6", "aC-Z96 DHS", "astrosil DHS"]


# ---------------------------------------------------------------- section 3: line models
# Parameter bounds of line_shell_models.py (first run, then the refit with v_ref, wind_a and sigma_turb widened)
LS_BOUNDS = dict(log_xso=(-9, -4), log_xcs=(-9, -4), log_mgas=(-0.6, 0.4), v_ref=(5, 150), wind_a=(0, 2.5), sigma_turb=(0.5, 30),
                 t0=(5, 60), t_q=(0, 2.5), x_rcut=(300, 4000), x_s=(0, 3), g_rin=(50, 1500), g_rout=(400, 4500), g_p=(0, 3))
LS_BOUNDS_V1 = dict(LS_BOUNDS, v_ref=(20, 150), wind_a=(0, 1.5), sigma_turb=(0.5, 15))
LS_FMT = [("t0", "T(2500 au) %.0f K"), ("t_q", "T&prop;r<sup>-%.2f</sup>"), ("x_s", "X&prop;r<sup>-%.2f</sup>"), ("x_rcut", "X=0 beyond %.0f au"),
          ("g_rin", "gas R<sub>in</sub> %.0f au"), ("g_rout", "R<sub>out</sub> %.0f au"), ("g_p", "n&prop;r<sup>-%.2f</sup>"),
          ("v_ref", "V(2500 au) %.0f km/s"), ("wind_a", "V&prop;r<sup>-%.2f</sup>"), ("sigma_turb", "&sigma;<sub>turb</sub> %.1f km/s")]


def load_line_shell():
    """Line-model variants: the refit once complete (else the first run), plus the homologous run if present."""
    main, v1, hom = (os.path.join(DM, "line_shell_models%s.pkl" % s) for s in ("", "_v1", "_hom"))
    d = pickle.load(open(v1, "rb"))
    run, bounds = "first run", LS_BOUNDS_V1
    if os.path.exists(main) and os.path.getmtime(main) - os.path.getmtime(v1) > 120:
        dm_ = pickle.load(open(main, "rb"))
        if len(dm_["fits"]) >= len(d["fits"]):
            d, run, bounds = dm_, "refit", LS_BOUNDS
    for f in d["fits"]:
        f["bounds"] = bounds
    if os.path.exists(hom):
        for f in pickle.load(open(hom, "rb"))["fits"]:
            f["bounds"] = dict(LS_BOUNDS, wind_a=(-1.5, 2.5))
            d["fits"].append(f)
    d["fits"] = sorted(d["fits"], key=lambda f: f["variant"])
    d["run"] = run
    return d


def line_shell_rows(d, mdust):
    rows, hits = [], {}
    for f in d["fits"]:
        th = dict(zip(f["names"], f["theta"]))
        if f["variant"].startswith("H"):
            th["wind_a"] = -1.0
        at = []
        for n, v in th.items():
            lo, hi = f["bounds"].get(n, (-np.inf, np.inf))
            if n in f["names"] and (v - lo < 0.01 * (hi - lo) or hi - v < 0.01 * (hi - lo)):
                at.append(n)
        hits[f["variant"]] = at
        par = ", ".join((fmt % th[n]) + ("&dagger;" if n in at else "") for n, fmt in LS_FMT if n in th)
        c = f["chi_parts"]
        rows.append([f["variant"], f["label"].replace("~", "&prop;"), "%d" % f["npar"], "%.0f / %d" % (f["chi2"], f["n"]),
                     "%.0f" % c["SO8877"][0], "%.0f" % c["CS76"][0], "%.0f" % c["SO8877"][1], "%.0f" % c["CS76"][1],
                     "%.1f (%.0f)" % (10 ** th["log_mgas"], 10 ** th["log_mgas"] / mdust), "%.1f / %.1f" % (th["log_xso"], th["log_xcs"]), par])
    return rows, hits


def line_section(lines, lrows, sh):
    obs = lines["obs"]
    ann = Table.read(os.path.join(DM, "line_annuli.ecsv"))
    A = {(r["line"], round(float(r["r_lo"]), 2)): r for r in ann}
    so0, so1, so2 = A[("SO8877", 0.0)], A[("SO8877", 0.25)], A[("SO8877", 0.8)]
    cs2 = A[("CS76", 0.5)]
    d = load_line_shell()
    F = {f["variant"]: f for f in d["fits"]}
    rows, hits = line_shell_rows(d, sh["mdust"])
    pc = lambda v, n="SO8877": F[v]["chi_parts"][n][0]
    nring = len(d["obs"]["SO8877"]["prof"])
    caseA = [r for r in lines["runs"] if r["family"] == "shell_env" and r["case"] == "A"]
    caseB = [r for r in lines["runs"] if r["family"] == "shell_env" and r["case"] == "B"]
    so_obs = obs["mom0_SO8877"][0]
    a_lo, a_hi = min(r["mom0_SO8877"][0] for r in caseA), max(r["mom0_SO8877"][0] for r in caseA)
    b_lo, b_hi = min(r["mom0_SO8877"][0] for r in caseB), max(r["mom0_SO8877"][0] for r in caseB)
    hom_txt = "The fit (variants H0&ndash;H2, W0) has not been run."
    if all(v in F for v in ("H0", "H1", "H2", "W0")):
        h1, w0 = (dict(zip(F[v]["names"], F[v]["theta"])) for v in ("H1", "W0"))
        vbest = min((f for f in d["fits"] if f["variant"].startswith("V")), key=lambda f: f["chi2"])
        vsame = min((f for f in d["fits"] if f["variant"].startswith("V") and f["npar"] == F["H1"]["npar"]), key=lambda f: f["chi2"])
        hom_txt = (f"Fitted (variants H0&ndash;H2 and W0 in the table), it does not work with the gas following the dust (H0, &chi;<sup>2</sup> {F['H0']['chi2']:.0f}), "
                   f"but it does with a temperature gradient: H1 has &chi;<sup>2</sup> {F['H1']['chi2']:.0f} for {F['H1']['npar']} parameters, "
                   f"against {vsame['chi2']:.0f} for the steep-fall variant with the same number ({vsame['variant']}) and {vbest['chi2']:.0f} for the best ({vbest['variant']}, {vbest['npar']} parameters). "
                   f"H1 has V = {h1['v_ref']:.0f} km/s at 2500 au, an age R/V of {2500 * 1.496e8 / h1['v_ref'] / 3.156e7:.0f} yr, and T &prop; r<sup>&minus;{h1['t_q']:.2f}</sup> from {h1['t0']:.0f} K. "
                   f"An abundance gradient in place of the temperature gradient is worse (H2, {F['H2']['chi2']:.0f}), and a free exponent allowed to be negative with the gas following the dust "
                   f"goes to its bound (W0, a = &minus;{abs(w0['wind_a']):.1f}, &chi;<sup>2</sup> {F['W0']['chi2']:.0f}). "
                   f"**The ring-resolved data therefore do not separate a steep fall from homologous expansion** (&Delta;&chi;<sup>2</sup> = {F['H1']['chi2'] - vbest['chi2']:.0f} between the best of each); "
                   "what they require is line emission concentrated toward the centre, which either law then turns into a narrow core with wings.")
    rc = 0.5 * (np.asarray(d["edges"])[1:] + np.asarray(d["edges"])[:-1])
    half = {n: np.interp(0.5 * d["obs"][n]["prof"][0], d["obs"][n]["prof"][::-1], rc[::-1]) for n in ("SO8877", "CS76")}
    good = [f for f in d["fits"] if f["chi_parts"]["SO8877"][0] < 15]
    mg = [10 ** dict(zip(f["names"], f["theta"]))["log_mgas"] for f in good]
    best = min(d["fits"], key=lambda f: f["chi2"])
    tb = dict(zip(best["names"], best["theta"]))
    vr = lambda r, t=tb: t["v_ref"] * (r / 2500.0) ** -t["wind_a"]
    pk = lambda v: np.nanmax(F[v]["pred"]["SO8877"]["spec"])
    so_pk = np.nanmax(np.where(d["obs"]["SO8877"]["ok"].astype(bool), d["obs"]["SO8877"]["spec"], np.nan))
    # 13CO/12CO in the red wing: line models (central beam, X(13CO) = X(CO)/25) against co_emission_13co.py (inner 0.25" ring)
    def model_x(r, lo, hi):
        v, s12 = map(np.asarray, r["spec_CO32"])
        s13 = np.asarray(r["spec_13CO32"][1])
        sel = (v >= lo) & (v < hi)
        return s13[sel].sum() / s12[sel].sum(), s12[sel].mean()
    wind = [r for r in lines["runs"] if r["vel"] != "const"]
    xw = [model_x(r, lo, hi)[0] for r in wind for lo, hi in ((70, 130), (130, 170))]
    xw_lo, xw_hi = min(xw), max(xw)
    tw = np.mean([model_x(r, 70, 130)[1] for r in wind if r["vel"] == "wind1"])
    _, cb = co13_case_c()
    inner = cb[cb["zone"] == "0.00-0.25"]
    b1, b2 = inner[(inner["v_lo"] >= 70) & (inner["v_hi"] <= 130)], inner[(inner["v_lo"] >= 130) & (inner["v_hi"] <= 170)]
    xo1, xo2, to = (b1["x"].min(), b1["x"].max()), (b2["x"].min(), b2["x"].max()), float(np.mean(b1["T12"]))
    gi = co_isotope_grid()
    gs = gi.meta["x13_scan"]
    g1 = gi[(gi["vel"] == "wind1") & (gi["R"] == 25.0)]
    t12_spread = (g1["T12_red70_130"][np.isin(g1["x_co"], [1e-4, 1e-2])].max() / g1["T12_red70_130"][np.isin(g1["x_co"], [1e-4, 1e-2])].min() - 1) * 100
    c2T = {vn: float(np.median(gi["chi2_T12"][(gi["vel"] == vn) & (gi["x_co"] >= 1e-4)])) for vn in ("wind0.5", "wind1")}
    fco = lambda vn, R: 10 * gs[vn]["x_co"]["%g" % R][1]
    caseA_x13 = 1e-2 / 25.0
    out = "<h2>5. The gas is not distributed like the dust, and no single radial flow reproduces both lines</h2>" + md(f"""
Model (`line_shell_models.py`): gas in a spherical distribution (by default the section 2 dust density), Sobolev LVG excitation (LAMDA), dust absorption, 0.25&Prime; beam,
fitted to the SO 8&ndash;7 and CS 7&ndash;6 moment-0 ring profiles ({nring} rings to 0.8&Prime;) and their spectra in a 1.5&Prime;-radius aperture (20 km/s bins); {F['V0']['n']} points in all.
The velocity field is radial, V = V(2500 au) (r/2500 au)<sup>&minus;a</sup>, plus local turbulence &sigma;<sub>turb</sub>. Each variant below adds one physical ingredient to that baseline.
""")
    out += "<h3>5a. SO 8&ndash;7 is compact and slow at the centre; CS 7&ndash;6 extends past the dust edge</h3>" + md(f"""
These are properties of the data, independent of any model:

* **SO 8&ndash;7 is more compact than the dust.** It falls to half its central value at {half['SO8877']:.2f}&Prime; ({half['SO8877']*8200:.0f} au) and is near zero beyond 0.5&Prime;, whereas the dust is flat to 0.4&Prime;.
  CS 7&ndash;6 is more extended (half its central value at {half['CS76']:.2f}&Prime;, {half['CS76']*8200:.0f} au; both include the 0.25&Prime; beam).
* **Most of the central SO 8&ndash;7 flux is slow.** Within 0.25&Prime;, |v&minus;45| &lt; 25 km/s carries {so0['core']:.1f} &plusmn; {so0['core_err']:.1f} K km/s against
  {so0['mid']:.1f} &plusmn; {so0['mid_err']:.1f} at 25&ndash;60 km/s and {so0['wing']:.1f} &plusmn; {so0['wing_err']:.1f} at 60&ndash;220 km/s (`line_annuli.py`); the spectrum peaks at {so0['peak_T']:.2f} K near the systemic velocity.
* **The slow gas belongs to the source, not to the ambient cloud.** The same window gives {so1['core']:.1f} &plusmn; {so1['core_err']:.1f} K km/s at 0.25&ndash;0.5&Prime; and {so2['core']:.1f} &plusmn; {so2['core_err']:.1f} beyond 0.8&Prime;:
  it falls off like the source, which extended cloud emission at 45 km/s would not. (The errors ignore channel correlation and are lower limits.)
* **CS 7&ndash;6 beyond the dust is mostly fast** (tentative): at 0.5&ndash;0.8&Prime; (4100&ndash;6600 au) most of its emission is at |v&minus;45| = 60&ndash;220 km/s ({cs2['wing']:.1f} &plusmn; {cs2['wing_err']:.1f} K km/s, formally {cs2['wing']/cs2['wing_err']:.0f}&sigma;).
""")
    out += "<h3>5b. Exciting SO 8&ndash;7 needs gas-to-dust of order 10</h3>" + md(f"""
Two fixed cases with the dust-fitted density: case A, gas-to-dust 10 and X(SO) = 10<sup>-6</sup>; case B, gas-to-dust 1 and X(SO) = 10<sup>-5</sup> (same SO column per unit dust mass).

* Case B is {a_lo/b_hi:.0f}&ndash;{a_hi/b_lo:.0f}&times; fainter at the centre ({b_lo:.1f}&ndash;{b_hi:.1f} against {a_lo:.0f}&ndash;{a_hi:.0f} K km/s; observed {so_obs:.0f}): with gas-to-dust 1 the H<sub>2</sub> density is too low to excite the line at 15 K.
  Gas-to-dust of order 10 (or warmer gas) is needed, as the fits in 5c also find.
* Case A has the right central brightness but the wrong shape: flat to about 0.3&Prime; and several times too bright at 0.25&ndash;0.5&Prime;.
* **CO and 13CO, case A.** The models use X(CO) = 10<sup>&minus;2</sup> and X(13CO) = X(CO)/25. In the wind fields they predict <sup>13</sup>CO 3&ndash;2 as bright as <sup>12</sup>CO in the red wing
  (13CO/12CO = {xw_lo:.2f}&ndash;{xw_hi:.2f} at +70..+170 km/s in the central beam: both lines saturated); the constant-speed field has no gas at those velocities.
  The observed ratio in the inner 0.25&Prime; is {xo1[0]:.2f}&ndash;{xo1[1]:.2f} at +70..+130 km/s and {xo2[0]:.2f}&ndash;{xo2[1]:.2f} at +130..+170 km/s (`co_emission_13co.py`), i.e. &tau;(13CO) of about 1 and less,
  while the steeper wind field gives about the observed 12CO brightness there ({tw:.1f} K against {to:.1f} K). Case A therefore carries too much 13CO in the wing (too much CO, or 12C/13C above 25); the next bullet measures how much.
  12CO is optically thick in the inner wing but 13CO is not saturated, so the two together measure the wing column up to 12C/13C (CO report, section 20.3b); the core (|v| &lt; 50 km/s) is not measured.
* **Lower CO abundance (`co_isotope_line_models.py`; [figure](#fig-co_isotope_models)).** The shell_env structure (T<sub>0</sub> = 15 K, gas-to-dust 10) was rerun with X(CO) = 10<sup>&minus;2</sup> to 3&times;10<sup>&minus;5</sup> and 12C/13C = 9, 25 and 89,
  and compared with 12CO and 13CO in the central r &le; 0.075&Prime; of the matched cubes, in 20 km/s bins at +70..+170 and &minus;125..&minus;100 km/s (bins with ambient 13CO or 12CO below 3&sigma; are not scored).
  * The model 12CO wing is saturated: its brightness at +70..+130 km/s changes by {t12_spread:.0f}% between X(CO) = 10<sup>&minus;4</sup> and 10<sup>&minus;2</sup>, so it is set by the velocity field and the temperature, not by the CO abundance.
    The wind1 field is within a factor of 1.7 of the observed 12CO in each scored bin (&chi;<sup>2</sup> &asymp; {c2T['wind1']:.0f} for 6 bins with a 10% calibration term; too faint at +70..+110 km/s, too bright at +110..+130 and in the blue bin); wind0.5 falls off too fast (&chi;<sup>2</sup> &asymp; {c2T['wind0.5']:.0f}).
  * The 13CO/12CO ratio therefore measures X(13CO) alone, whatever 12C/13C is: it needs X(13CO) = {gs['wind1']['best']:.1e} ({gs['wind1']['lo']:.1e}&ndash;{gs['wind1']['hi']:.1e}, &Delta;&chi;<sup>2</sup> = 1; &chi;<sup>2</sup><sub>min</sub> = {gs['wind1']['chi2_min']:.1f} for {gs['wind1']['dof']} dof) in wind1
    and {gs['wind0.5']['best']:.1e} ({gs['wind0.5']['lo']:.1e}&ndash;{gs['wind0.5']['hi']:.1e}) in wind0.5, {caseA_x13 / gs['wind1']['best']:.0f}&ndash;{caseA_x13 / gs['wind0.5']['best']:.0f} times less 13CO per unit dust mass than case A. The model x then falls with velocity as observed (0.7 at +80 to 0.3 at +160 km/s).
  * For 12C/13C = 9 / 25 / 89 this is X(CO) = {gs['wind1']['x_co']['9'][1]:.1e} / {gs['wind1']['x_co']['25'][1]:.1e} / {gs['wind1']['x_co']['89'][1]:.1e} (wind1), a CO mass fraction f<sub>CO</sub> = 10 X(CO) = {fco('wind1', 9):.1e} / {fco('wind1', 25):.1e} / {fco('wind1', 89):.1e}.
    These lie above the lower bounds that the 13CO-corrected wing alone sets on f<sub>CO</sub> at gas-to-dust 10 (CO summary, section 5), as they must; the bounds count only the wing gas inside the CO ellipse at T<sub>ex</sub> = 30 K, the model abundance applies to all its gas.
  * Limits of this test: one density structure, one temperature law and one gas-to-dust ratio; the 12CO shape mismatch is not fixed, and the X(13CO) intervals are statistical only. With gas-to-dust 1 the same x would need about 10 times higher X(13CO) per H<sub>2</sub>, but 5b already disfavours that case on SO excitation.
  SO 3(2)&ndash;2(1) is not usable for the profile because its moment 0 includes ambient-cloud emission ({obs['mom0_SO32'][0]:.0f} K km/s at the centre).
""")
    out += fig(os.path.join(FIG, "line_models_profiles.png"),
               "Fixed-abundance predictions (rows: cases A and B; colours: density family; line styles: velocity field) against the observed moment 0 (points). "
               "The CO and 13CO moment 0 are not compared: the observed core is dominated by absorption and resolved-out cloud. The wing 13CO/12CO ratio is compared in the text.")
    out += fig(os.path.join(FIG, "co_isotope_models.png"),
               "co_isotope_line_models.py: shell_env structure, gas-to-dust 10, T<sub>0</sub> = 15 K, LVG, central pixel of the 0.25&Prime; beam-convolved cube. "
               "Top: 12CO 3&ndash;2 for X(CO) = 10<sup>&minus;2</sup> to 3&times;10<sup>&minus;5</sup>. Bottom: 13CO/12CO against X(13CO) (colour; dashed: best fit; for const, the 12C/13C = 25 grid). "
               "Points: observed within r &le; 0.075&Prime; of the adopted centre (filled: scored bins). Grey band: |v &minus; v<sub>sys</sub>| &lt; 50 km/s, where absorption and resolved-out cloud dominate the data.")
    out += "<h3>5c. A flow whose speed falls steeply outward reproduces SO 8&ndash;7, but not the CS halo or the SO peak</h3>" + md(f"""
The cartoon below shows the three velocity fields and what each predicts for the central SO 8&ndash;7 spectrum, and the CS halo that every model misses.
""")
    out += fig(os.path.join(FIG, "geom_kinematics.png"),
               "Top: velocity fields (arrow length &prop; speed) through a spherical flow; the dotted line is the sight line through the centre. Bottom: SO 8&ndash;7 spectrum in the 1.5&Prime; aperture (black) "
               "against the fitted V3 (near-constant fast shell) and best (V6) models, and a homologous toy model (V &prop; r with emissivity &prop; r<sup>&minus;2.5</sup>; not a fit). Right: CS 7&ndash;6 and SO 8&ndash;7 profiles and the best model's CS prediction; dashed line: dust edge.")
    out += md(f"""
* **A constant-speed shell fails.** Fast gas lies in front of and behind the centre, so the central sight line sees the full expansion speed twice: a double-peaked spectrum (V3, SO spectrum &chi;<sup>2</sup> {F['V3']['chi_parts']['SO8877'][1]:.0f})
  where the data have one narrow peak at the systemic velocity.
* **Gas following the dust fails on the profile**: V0 gives SO profile &chi;<sup>2</sup> = {pc('V0'):.0f} for {nring} rings, flat where the data peak (about {F['V0']['pred']['SO8877']['prof'][0]:.0f} against {d['obs']['SO8877']['prof'][0]:.0f} K km/s inside 0.1&Prime;);
  a free uniform temperature (V1, {pc('V1'):.0f}) does not help. **Anything that concentrates SO emission inside about 2000 au fixes the profile**, and the profile alone cannot say which:
  temperature rising inward (V2, {pc('V2'):.0f}), abundance rising inward (V4, {pc('V4'):.0f}), abundance cut off beyond about {dict(zip(F['V3']['names'], F['V3']['theta']))['x_rcut']:.0f} au (V3, {pc('V3'):.0f}), or gas on its own power law inside the dust (V6, {pc('V6'):.0f}).
* **Speed falling steeply outward fits the SO line shape best.** The five variants with total &chi;<sup>2</sup> &le; 87 (V2, V4&ndash;V7) all drive the exponent to a &asymp; 2.4&ndash;2.5 (the upper bound is 2.5) with V(2500 au) &asymp; 5&ndash;7 km/s and
  &sigma;<sub>turb</sub> &asymp; 4&ndash;10 km/s. For the best variant ({best['variant']}, total &chi;<sup>2</sup> {best['chi2']:.0f} / {best['n']}) the speed is {vr(4000):.0f} km/s at 4000 au, {vr(1000):.0f} km/s at 1000 au and {vr(500):.0f} km/s at 500 au:
  slow gas fills the large outer volume and produces the narrow core, a little fast inner gas produces the wings. This reproduces the SO spectrum shape (&chi;<sup>2</sup> {best['chi_parts']['SO8877'][1]:.0f} for {int(d['obs']['SO8877']['ok'].sum())} bins)
  but not its peak ({pk(best['variant']):.2f} against {so_pk:.2f} K).
* **No variant reproduces CS 7&ndash;6 beyond 0.5&Prime;.** At {rc[-2]:.2f} and {rc[-1]:.2f}&Prime; CS is {d['obs']['CS76']['prof'][-2]:.0f} and {d['obs']['CS76']['prof'][-1]:.0f} K km/s; every variant gives
  &le; {max(f['pred']['CS76']['prof'][-2] for f in d['fits']):.0f}, because the model gas ends at or inside the dust edge. SO 8&ndash;7 (E<sub>u</sub> = 88 K) and CS 7&ndash;6 (E<sub>u</sub> = 66 K) have similar excitation,
  so a temperature gradient cannot separate them: either the CS abundance extends further out than SO, or there is a separate fast, low-column, CS-bright component outside the dust (5a). Neither is modelled.
* **Gas-to-dust of several to about 10.** Variants with SO profile &chi;<sup>2</sup> &lt; 15 have M<sub>gas</sub> = {min(mg):.1f}&ndash;{max(mg):.1f} M<sub>&odot;</sub> for M<sub>dust</sub> = {sh['mdust']:.2f} M<sub>&odot;</sub>
  (gas-to-dust {min(mg)/sh['mdust']:.0f}&ndash;{max(mg)/sh['mdust']:.0f}); this is degenerate with X(SO) and the excitation, so it is not independent of the dust mass.

**What the steep velocity law means physically, and what it does not establish**

* An exponent at its bound means the data want an even steeper fall, or a different form altogether. A smooth power law with a &asymp; 2.5 is most naturally read as **two components**: fast gas inside ~1000 au and a slow envelope
  (a few km/s) filling the dust volume. The inferred &gt;100 km/s at a few hundred au applies to very little mass; the fit does not resolve it.
* It is not a steady wind: mass conservation with V &prop; r<sup>&minus;2.5</sup> needs density rising outward as r<sup>0.5</sup>, opposite to the fitted gas profile (n &prop; r<sup>&minus;{tb.get('g_p', float('nan')):.1f}</sup> in V6).
  A decelerating ejection running into the slow envelope, or a slow envelope with a fast inner outflow, are both compatible.
* Optically thin line profiles are symmetric under V &rarr; &minus;V, so **infall with speed rising inward gives the same spectra**; these fits cannot tell inflow from outflow.
* Homologous expansion (V &prop; r, expected long after a single ejection) puts the slowest gas at the centre by construction. The toy model in the figure shows it can give a narrow core with wings if the SO emissivity
  is strongly centrally concentrated. {hom_txt}
* Temperature versus abundance gradient: indistinguishable (V2 total &chi;<sup>2</sup> {F['V2']['chi2']:.0f}, V4 {F['V4']['chi2']:.0f}).
""")
    out += fig(os.path.join(FIG, "line_velocity_profile.png"),
               "Best-fit velocity laws V(r) = V(2500 au) (r/2500 au)<sup>&minus;a</sup> of the 1D variants (`plot_velocity_profile.py`). Solid: the five variants with total &chi;<sup>2</sup> &le; 87, all with a &asymp; 2.4&ndash;2.5 (the bound is 2.5); "
               "thick: the best, with its turbulent width as a band. The flat part is the model's 400 km/s cap, an assumption, not a fit result. The speed falls from about 50 km/s at 1000 au to a few km/s at the dust edge.")
    out += table(["", "variant", "N<sub>par</sub>", "&chi;<sup>2</sup> / N", "SO prof", "CS prof", "SO spec", "CS spec",
                  "M<sub>gas</sub> M<sub>&odot;</sub> (gas/dust)", "log X(SO) / X(CS)", "other parameters"], rows)
    bound_note = ", ".join("%s (%s)" % (v, ", ".join(h)) for v, h in hits.items() if h)
    out += md(f"&dagger;: parameter at a fit bound ({bound_note or 'none'}). Columns 5&ndash;8: &chi;<sup>2</sup> of the SO and CS profiles ({nring} rings each) and spectra ({int(d['obs']['SO8877']['ok'].sum())} and {int(d['obs']['CS76']['ok'].sum())} bins).")
    out += fig(os.path.join(FIG, "line_shell_models.png"),
               "SO 8&ndash;7 and CS 7&ndash;6 ring profiles (top) and 1.5&Prime;-aperture spectra (bottom) against selected variants; the legend gives each variant's &chi;<sup>2</sup> for that panel.")
    return out


# ---------------------------------------------------------------- section 6: 3D fits
def fit3d_log(path):
    """Stage-1 (dust-only) and full-fit summaries from a fit3d log: best per geometry."""
    st1, full = {}, {}
    if not os.path.exists(path):
        return st1, full
    for ln in open(path):
        m = re.match(r"(\S+) stage 1 \(dust only\): chi2 (\S+)\s+(.*)", ln)
        if m:
            c = float(m.group(2))
            if m.group(1) not in st1 or c < st1[m.group(1)][0]:
                st1[m.group(1)] = (c, dict(re.findall(r"(\w+)=(\S+)", m.group(3))))
        m = re.match(r"(\S+) (\S+) chi2 dust (\S+)/(\d+) lines (\S+)/(\d+)\s+npar (\d+)\s+\S+\s+(.*)", ln)
        if m:
            full[(m.group(1), m.group(2))] = dict(chi2_dust=float(m.group(3)), n_dust=int(m.group(4)), chi2_lines=float(m.group(5)),
                                                  n_lines=int(m.group(6)), npar=int(m.group(7)), par=dict(re.findall(r"(\w+)=(\S+)", m.group(8))))
    return st1, full


GEO3 = {"S": "sphere (shell + envelope)", "G1": "sphere, one-sided density (1 + A cos&gamma;)", "G2": "G1 + displaced, moving source",
        "DP": "flattened disk, planar radial outflow", "DK": "flattened disk, rotation"}


def fit3d_section():
    """3D fits, split into the dust result (section 3) and the line result (section 5d)."""
    st1, full = fit3d_log(os.path.join(DM, "fit3d_v3.log"))
    st1h, fullh = fit3d_log(os.path.join(DM, "fit3d_wide.log"))
    n_d = next(iter(full.values()))["n_dust"] if full else 728
    dust = md("""
**3D dust fits** (`model3d.py`, `fit3d.py`; B3, B7 and B9 pixels about one per beam within 0.6&Prime;, T<sub>d</sub> = 15 K). The density is the thick shell plus envelope of section 2 in five geometries:
**S** spherical; **G1** density times 1 + A cos&gamma; about an axis at position angle &psi; (one-sided); **G2** G1 with the axis tilted out of the sky plane and the expansion centred on a displaced, drifting source
(a kinematic stand-in for a moving source, not a hydrodynamic bow shock); **DP** the sphere flattened by a Gaussian in height (h = f R, 0.15 &le; f &le; 0.8) with planar outflow; **DK** the same disk rotating.
""")
    if st1:
        rows = []
        for g in ("S", "G1", "G2", "DP"):
            if g in st1:
                c, p = st1[g]
                rows.append([g, GEO3[g] if g != "DP" else "flattened disk (DP and DK share the dust fit)", "%.0f / %d" % (c, n_d), "%+.0f" % (c - st1["S"][0]),
                             ", ".join("%s=%s" % kv for kv in p.items() if kv[0] not in ("log_md",))])
        dust += table(["", "geometry", "dust &chi;<sup>2</sup> / N", "&Delta;&chi;<sup>2</sup> vs S", "parameters (au, deg)"], rows)
        dp = st1.get("DP", (None, {}))[1]
        dust += md(f"""
* **One-sided, not spherical**: the cos&gamma; modulation lowers &chi;<sup>2</sup> by {st1['S'][0] - st1['G1'][0]:.0f} for two parameters (G1), with the bright side at PA &asymp; {float(st1['G1'][1].get('psi', 'nan')):.0f}&deg;.
  Tilting the axis (G2) gains another {st1['G1'][0] - st1['G2'][0]:.0f}, with A at its bound of 3, so the density on the faint side goes to zero: a partial shell, open to the WSW.
  G2's source offset and drift go to zero, so the gain comes from the tilt, not from a moving source.
* **Not a flattened disk**: the thickness runs to its upper bound (h = {dp.get('flat', '?')} R, nearly spherical) and &chi;<sup>2</sup> is {st1['DP'][0] - st1['S'][0]:+.0f} against the sphere.
* None is statistically acceptable (&chi;<sup>2</sup>/N = {st1['G2'][0]/n_d:.0f}&ndash;{st1['S'][0]/n_d:.0f}); the residuals are structured (bright arc, compact source), so the differences rank geometries but are not likelihood ratios.
""")
    if os.path.exists(os.path.join(FIG, "fit3d_dust.png")) and os.path.exists(os.path.join(DM, "fit3d_results_v3.pkl")) and \
            os.path.getmtime(os.path.join(FIG, "fit3d_dust.png")) > os.path.getmtime(os.path.join(DM, "fit3d_results_v3.pkl")):
        dust += fig(os.path.join(FIG, "fit3d_dust.png"), "Dust data and (model &minus; data)/error for each 3D geometry, about the adopted centre. East is to the left.")
    lines = ""
    if full:
        rows = []
        for (g, e), f in sorted(full.items()):
            p = f["par"]
            rows.append([g, e, "%.0f / %d" % (f["chi2_lines"], f["n_lines"]), "%d" % f["npar"],
                         ", ".join("%s=%s" % kv for kv in p.items() if kv[0] in ("v0", "v_rot", "wind_a", "sigma_turb", "t_gas", "log_gtd", "delta", "v_drift", "flat", "incl_d"))])
        L = {g: f for (g, e), f in full.items() if e == "lte_free"}
        V = {g: f for (g, e), f in full.items() if e == "lvg_free"}
        lines += md(f"""
With each 3D dust structure frozen, the gas-to-dust ratio, X(SO), X(CS), a radial velocity law (or rotation for DK), &sigma;<sub>turb</sub> and T<sub>gas</sub> are fitted to 20 km/s-binned SO 8&ndash;7, CS 7&ndash;6, SO 3&ndash;2 and CS 2&ndash;1
spectra in a central aperture and four sectors ({next(iter(full.values()))['n_lines']} points), in LTE and with LVG excitation.
LVG fits exist for {', '.join(sorted(V))}; those for {', '.join(g for g in ('S', 'G1', 'G2', 'DP', 'DK') if g not in V)} did not finish (the run stopped on a non-finite Jacobian).
""")
        lines += table(["", "excitation", "line &chi;<sup>2</sup> / N", "N<sub>par</sub>", "parameters"], rows)
        if len(L) == 5:
            lines += md(f"""
* **Rotation fits worst**: DK has line &chi;<sup>2</sup> {L['DK']['chi2_lines']:.0f} (LTE) and {V['DK']['chi2_lines']:.0f} (LVG), against {min(f['chi2_lines'] for g, f in L.items() if g != 'DK'):.0f}&ndash;{max(f['chi2_lines'] for g, f in L.items() if g != 'DK'):.0f} for the expanding geometries.
* **The lines do not separate the expanding geometries.** The sphere has the lowest line &chi;<sup>2</sup> ({L['S']['chi2_lines']:.0f}) and G2 the highest ({L['G2']['chi2_lines']:.0f}), because G2 inherits the A = 3 dust density; with the velocity law fixed to one radial power this is not evidence against the one-sided shell.
* **Every expanding fit of this first run sits on the same bounds**: constant speed (a &asymp; 0, about 90 km/s), &sigma;<sub>turb</sub> = 20 km/s (upper bound), T<sub>gas</sub> 7&ndash;15 K.
  The run allowed only speeds constant or falling outward (0 &le; a &le; 1.5) and turbulence &le; 20 km/s, so the velocity law was too restricted; the second run below widens both.
""")
    if fullh:
        fl = lambda v: float(v)
        sg = lambda x, fmt="%+.2f": (fmt % x).replace("-", "&minus;")
        rows = []
        for (g, e), f in sorted(fullh.items()):
            pp = f["par"]
            first = full.get((g, e))
            rows.append([g, e.replace("_free", "").upper(), "%.0f" % first["chi2_lines"] if first else "&ndash;", "%.0f" % f["chi2_lines"],
                         sg(f["chi2_lines"] - first["chi2_lines"], "%+.0f") if first else "&ndash;",
                         sg(-fl(pp["wind_a"])) + (" (bound)" if fl(pp["wind_a"]) in (-1.0, 3.0) else "") if g != "DK" else "rotation",
                         "%.0f" % fl(pp.get("v0", pp.get("v_rot", "nan"))),
                         ("%.0f" if fl(pp["sigma_turb"]) >= 2 else "%.1f") % fl(pp["sigma_turb"]) + (" (bound)" if fl(pp["sigma_turb"]) >= 39.5 else "")])
        Lw = {g: f for (g, e), f in fullh.items() if e == "lte_free"}
        Vw = {g: f for (g, e), f in fullh.items() if e == "lvg_free"}
        gain = [L[g]["chi2_lines"] - Lw[g]["chi2_lines"] for g in ("S", "G1", "G2") if g in L and g in Lw]
        lines += md(f"""
**Second 3D run with wider velocity bounds** (`fit3d.py --wind-a 2.0 -1 3 --sigma-max 40`, log `fit3d_wide.log`): V &prop; r<sup>&minus;a</sup> with &minus;1 &le; a &le; 3, so from homologous (a = &minus;1) to steeper than the 1D solution (a &asymp; 2.5),
and &sigma;<sub>turb</sub> &le; 40 km/s. The table gives the exponent of V &prop; r<sup>n</sup> (n = &minus;a), so n = +1 is homologous. The run stopped on a non-finite Jacobian before the LVG fits of {', '.join(g for g in ('S', 'G1', 'G2', 'DP', 'DK') if g not in Vw)}.
""")
        lines += table(["", "excitation", "line &chi;<sup>2</sup>, first run", "second run", "&Delta;", "n in V &prop; r<sup>n</sup>", "V at 2500 au or v<sub>rot</sub> (km/s)", "&sigma;<sub>turb</sub> (km/s)"], rows)
        lines += md(f"""
* **In LTE the expanding sphere and both one-sided geometries choose a speed that rises outward**: n = {sg(-fl(Lw['S']['par']['wind_a']))} (S), {sg(-fl(Lw['G1']['par']['wind_a']), '%+.0f')} (G1) and {sg(-fl(Lw['G2']['par']['wind_a']), '%+.0f')} (G2), the last two at the homologous bound,
  with line &chi;<sup>2</sup> lower by {min(gain):.0f}&ndash;{max(gain):.0f} than at constant speed. For S and G1 the turbulent width is inside both the old and new bounds ({fl(Lw['S']['par']['sigma_turb']):.0f} and {fl(Lw['G1']['par']['sigma_turb']):.1f} km/s), so that gain comes from the velocity law.
  None of the LTE fits moves toward the steep fall of 5c although it was allowed. PS, fitted separately with a &ge; &minus;2.5, also returns n = +1.0 inside its bounds (section 3a).
* **LVG does not determine the law**: S gives n = {sg(-fl(Vw['S']['par']['wind_a']))} with &sigma;<sub>turb</sub> at 40 km/s, G2 goes to the opposite bound (n = {sg(-fl(Vw['G2']['par']['wind_a']), '%+.0f')}, &sigma;<sub>turb</sub> at 40) with a higher &chi;<sup>2</sup> ({Vw['G2']['chi2_lines']:.0f}) than its LTE fit ({Lw['G2']['chi2_lines']:.0f});
  the exponent and the turbulent width trade off, as for PS.
* The planar-outflow disk stays near constant speed (n = {sg(-fl(Lw['DP']['par']['wind_a']))}) with &sigma;<sub>turb</sub> at its bound. Rotation (DK) improves most, but only because turbulence at the 40 km/s bound now supplies the line width; it remains the worst of the LTE fits ({Lw['DK']['chi2_lines']:.0f}).
* The ranking of the geometries by the lines is unchanged: the sphere still has the lowest line &chi;<sup>2</sup> ({Lw['S']['chi2_lines']:.0f}), and no fit is formally acceptable (&chi;<sup>2</sup>/N = {Lw['S']['chi2_lines'] / Lw['S']['n_lines']:.1f}&ndash;{Lw['DK']['chi2_lines'] / Lw['DK']['n_lines']:.1f}).
* **Velocity law, taking 5c and 5d together.** Homologous expansion is the one law that fits both data sets: within &Delta;&chi;<sup>2</sup> of a few of the best 1D fit when the emission is concentrated toward the centre (H1), and selected by the 3D LTE fits.
  The steep fall fits the 1D rings equally well but is not selected by any 3D LTE fit. A single ejection seen about 160 yr later (R/V at 2500 au, 71&ndash;75 km/s) is therefore the simplest kinematic description;
  it is not demonstrated, because the 1D difference is not significant, the LVG fits do not constrain the exponent, and no fit is statistically acceptable.
""")
    return dust, lines


def binary_section():
    """Section 9: an R Scl-like binary mass-loss model for the one-sided dust (binary_ejecta.py)."""
    be = pickle.load(open(os.path.join(DM, "binary_ejecta.pkl"), "rb"))
    M, sc = be["models"], be["scan"]
    rows = [[n, f"{d['chi2_2d']:.0f}", f"{d['chi2_prof']:.0f}", f"{d['m1']:.2f}", f"{d['m2']:.2f}", f"{d['scale']:.2f}"] for n, d in M.items()]
    best = [n for n in M if n.startswith("one-sided")][0]
    B = M[best]
    bp = B["p"]
    d1 = lambda key, target: sc[key][0][np.argmin(np.abs(sc[key][1][:, 0] - target))]
    out = "<h2>9. A binary can make the dust one-sided only if most of the mass left within about one orbit</h2>" + md(f"""
R Sculptoris is a carbon AGB star whose ALMA CO image shows a filled shell with a bright edge. The shell, radius 19.5&Prime; and expanding at 14.3 km/s, was made by a thermal pulse about 2000 years ago.
Inside it, a spiral is imprinted on the later wind by an orbiting companion; the pulse ejected about 3&times;10<sup>&minus;3</sup> M<sub>&odot;</sub>
([Maercker et al. 2012](https://www.nature.com/articles/nature11511); [2016](https://www.aanda.org/articles/aa/pdf/2016/02/aa27128-15.pdf)).
Its filled-shell-plus-edge structure resembles the MUBLO dust, but R Scl is nearly symmetric, so the question is what the binary would have to do to make the MUBLO one-sided.

`binary_ejecta.py` is a ballistic model.

* Mass leaves the binary either isotropically (an R Scl-like wind) or as an equatorial outflow through the outer Lagrange point L2. Its direction follows the orbital phase at launch, and it then coasts in a straight line.
* The rate is either constant, concentrated at periastron of an eccentric orbit, or rising to a sudden stop (a merger).
* Each model carries the same compact core (3%). It is rotated, mirrored and scaled in radius (factors 1.2&ndash;1.7, equivalent to a free age or speed) to its best match to the B7 image at 0.2&Prime;, then measured exactly as the data are (m=1 and m=2 asymmetry, ring profile). The best scales are interior to that range except for the steady wind.
* Gravity after launch, hydrodynamics and the surroundings are ignored.
""")
    out += fig(os.path.join(FIG, "binary_ejecta_models.png"),
               "Top: B7 at 0.2&Prime; and each model at its best orientation and size (same colour scale; cyan +: compact source / remnant; dotted circle: fitted region). "
               "Middle: residuals in units of the per-pixel uncertainty. Bottom: B7 ring profile and model.")
    out += table(["model", "&chi;&sup2; per 0.2&Prime; beam (image)", "&chi;&sup2; ring profile (20)", "m=1", "m=2", "fitted radial scale"], rows)
    out += md(f"""
Observed: m=1 = 0.61&ndash;0.65, m=2 = 0.27&ndash;0.28. The image &chi;&sup2; is per independent beam within 0.8&Prime; with a 10% calibration floor; it ranks models but is not an absolute goodness of fit.

* **A symmetric wind or a long-lived excretion disk cannot make the asymmetry.** Mass lost over many orbits from a circular binary averages over orbital phase: m=1 &lt; 0.02 for an isotropic wind and for 20 orbits of L2 outflow.
  The R Scl-like steady wind also gives the &rho; &prop; r<sup>&minus;2</sup> cusp that section 2 excludes (ring-profile &chi;&sup2; {M['R Scl-like: steady isotropic wind']['chi2_prof']:.0f}). A spiral that is resolved, as in R Scl, does not survive a 0.2&Prime; beam once the arm spacing v&middot;P is below ~1600 au.
* **The m=1 amplitude is easy to reach.** One L2 episode at a constant rate gives the observed m=1 if it lasts about {d1('duration', 0.63):.2f} of an orbit. A rate rising to a stop (a merger) gives it for an e-folding of about {d1('plunge', 0.63):.1f} orbit.
  Over many orbits, it requires an eccentric orbit with mass loss sharply concentrated at periastron (dM/dt &prop; r<sup>&minus;4</sup> at e &asymp; 0.4; a weaker r<sup>&minus;2</sup> dependence gives no asymmetry at any e).
  Shorter episodes or stronger periastron concentration overshoot (m=1 up to 1.7), and the burst model also matches m=2.
* **The shape is not reproduced by any single component.** Every one-sided L2 model puts the dust in an off-centre blob. The data show a crescent: an arc about 0.25&ndash;0.3&Prime; east of the compact source, and emission all round it to ~0.6&Prime;.
  The residuals of every one-component model are a ring of positive residual with a negative centre.
* **A one-sided shell inside a symmetric filled envelope does best**, the R Scl structure with the shell made one-sided.
  The best model ({bp['f_shell'] * 100:.0f}% of the mass in an L2 shell lasting {bp['dur']:.2f} orbit, reaching {bp['ratio']:.1f} of the fill radius (the grid edge), speed range {bp['vlo']:.1f}&ndash;1 of its maximum, vertical spread {bp['sig_h']:.0f}&deg;, plus a symmetric filled sphere) gives image &chi;&sup2; {B['chi2_2d']:.0f} against &ge; {min(d['chi2_2d'] for n, d in M.items() if n != best):.0f} for any single component.
  Its ring profile is &chi;&sup2; = {B['chi2_prof']:.0f} for 20 rings, better than the sphere + core of section 2.
  But its m=1 is {B['m1']:.2f}, short of 0.63 (grid neighbours give up to 0.55 at slightly worse image &chi;&sup2;): the arc in the data is brighter relative to the fill than this grid allows.
  The residual image still shows the arc, so the arc is more concentrated in azimuth or radius than a ballistic L2 shell makes it.
* **Recoil.** If 1 M<sub>&odot;</sub> leaves one-sidedly from a 3 M<sub>&odot;</sub> remnant, the remnant ends up 0.02&ndash;0.08&Prime; from the ejecta centre, on the faint side. That is the right sense, but smaller than the observed 0.1&ndash;0.3&Prime; offset of the dust centroid from the compact source.

**What it requires physically.** One-sided ejection needs most of the mass to leave within about one orbital period, P &lt; T<sub>ej</sub>.
With the dust at ~4000 au and v &asymp; 10&ndash;100 km/s, the ejection is 200&ndash;2000 yr old; the episode itself can be much shorter than its age.
For a compact-object binary (P = minutes to hours) this means a dynamical event: a merger or common-envelope plunge, not steady mass transfer.
For an evolved giant donor (P = years to centuries) a final orbit or an eccentric periastron episode would do. R Scl itself ejected only ~3&times;10<sup>&minus;3</sup> M<sub>&odot;</sub>, against &ge; 0.02 and more likely 0.3&ndash;3 M<sub>&odot;</sub> here.
Section 10 tests specific progenitors.
""")
    out += fig(os.path.join(FIG, "binary_ejecta_m1.png"),
               "m=1 (top) and m=2 (bottom) of the dust at 0.2&Prime; against: the duration of a single L2 episode or the e-folding of a rate rising to a stop (left); eccentricity with mass loss concentrated at periastron (middle); vertical spread of the outflow (right). Orange: observed.")
    return out


def progenitor_section(mdust):
    """Section 10: compact-binary origins against the luminosity, X-ray, composition and stellar-brightness tests,
    and the failed-supernova reading (10a)."""
    sb, au, Ls = 5.6704e-5, 1.496e13, 3.828e33
    lcap = lambda r, T: 16 * np.pi * sb * (r * au) ** 2 * T ** 4 / Ls      # optically thin blackbody grains: an upper limit
    rows = [[f"{r:.0f} au", f"{lcap(r, 10):.2g}", f"{lcap(r, 15):.2g}", f"{lcap(r, 20):.2g}"] for r in (100, 250, 500, 2450)]
    G, Ms, yr = 6.674e-8, 1.989e33, 3.156e7
    mdot = lambda L, M, R: L * R / (G * M * Ms) / Ms * yr
    acc = [[lab, f"{mdot(5.6e30, M, R):.0e}", f"{mdot(1.6e34, M, R):.0e}"]
           for lab, M, R in (("0.6 M<sub>&odot;</sub> WD", 0.6, 8.7e8), ("1.0 M<sub>&odot;</sub> WD", 1.0, 5.6e8), ("1.4 M<sub>&odot;</sub> NS", 1.4, 1.2e6))]
    ct = Table.read(os.path.join(DM, "compact_colour.ecsv"))
    r7, r9 = ct[(ct["band"] == "B7") & ~ct["free_size"]], ct[(ct["band"] == "B9") & ~ct["free_size"]]
    rat = np.asarray(r9["flux_mjy"] / r7["flux_mjy"])
    def tcol(ratio, beta, n7=337e9, n9=641e9, h=6.626e-27, k=1.381e-16):
        f = lambda T: (n9 / n7) ** (3 + beta) * np.expm1(h * n7 / k / T) / np.expm1(h * n9 / k / T) - ratio
        return np.inf if f(1e5) < 0 else brentq(f, 2.0, 1e5)
    cc = dict(cc_r=np.median(rat), cc_lo=rat.min(), cc_hi=rat.max(), cc_e=0.4,
              cc_t20=tcol(np.median(rat), 2.0), cc_t18=tcol(np.median(rat), 1.8), cc_t15=tcol(np.median(rat), 1.5))
    out = "<h2>10. Compact-binary origins: every case fails at least one test</h2>" + md(f"""
Four compact-binary origins (WD + WD as R CrB stars or mass-transferring pairs, WD + NS, WD + BH) are tested here against the four observational constraints. Literature values for the progenitor classes are approximate and marked as such; they are not refitted here.

**The tests.**

1. **Cold dust close to the centre (bolometric limit).** Whatever the central source emits is absorbed by its own dust (A<sub>K</sub> = 13&ndash;200 mag to the centre) and must flow out through every radius.
   Grains in radiative equilibrium at radius r and temperature T allow at most L = 16&pi;&sigma;r&sup2;T<sup>4</sup> (blackbody grains; small grains with &beta; &gt; 0 run hotter, so the true limit is lower).
   The smallest beam is Band 9 TM1, 0.087&Prime; &times; 0.060&Prime; (about 600 au FWHM, so r &asymp; 250&ndash;350 au).
   `compact_colour.py` fits the compact source in B7 and B9 after convolving both to a common 0.10&Prime; beam. The source is resolved (0.1&ndash;0.2&Prime; FWHM, r &asymp; 400&ndash;800 au).
   Its B9/B7 ratio is {cc['cc_r']:.1f} (fit variants {cc['cc_lo']:.1f}&ndash;{cc['cc_hi']:.1f}; statistical error &plusmn;{cc['cc_e']:.1f}). That gives a colour temperature of {cc['cc_t20']:.0f} K for &beta; = 2, {cc['cc_t18']:.0f} K for &beta; = 1.8 and {cc['cc_t15']:.0f} K for &beta; = 1.5.
   The extended dust in the same images has B9/B7 = 3.7 (8&ndash;10 K at the same &beta;), so the compact source is warmer than its surroundings in every fit variant (7c). It is not hot: T &gt; 50 K needs &beta; &le; 1.5.
   With T &asymp; 20 K at r &asymp; 250&ndash;500 au the blackbody limit is L &lt; 2&ndash;7 L<sub>&odot;</sub> (table). Whether the dust is cold at r &lt; 100 au is not measured; that needs longer baselines.
   The whole dust structure radiates about 10&ndash;20 L<sub>&odot;</sub>, and a forward model of the heating gives 3&ndash;8 L<sub>&odot;</sub> with &le; 10 as the bound (section 11).
2. **No X-rays.** Chandra (708 ks, 3&ndash;8 keV) gives F<sub>X</sub> &lt; 7&times;10<sup>&minus;16</sup> erg s<sup>&minus;1</sup> cm<sup>&minus;2</sup>, so L<sub>X</sub> &lt; 5.6&times;10<sup>30</sup> erg s<sup>&minus;1</sup> observed.
   Correcting for absorption by the source's own column gives L<sub>X</sub> &lt; 1.6&times;10<sup>34</sup> erg s<sup>&minus;1</sup> intrinsic, using the solar-mix column 2.9&times;10<sup>24</sup> cm<sup>&minus;2</sup> (gas-to-dust 100). In metal-rich, hydrogen-free gas the 6 keV absorption per gram is set by the metals, so for gas-to-dust 1&ndash;10 the optical depth stays of order several. The limit is not much weakened.
3. **Hydrogen- and silicon-poor composition.** Only H-free molecules are detected (CS, SO, SO<sub>2</sub>, <sup>34</sup>SO). HCN/CS &lt; 0.09 and HCN/SO &lt; 0.015.
   Every tight limit is on a molecule that also contains nitrogen. A deficit of elemental nitrogen alone is not a plausible cause (13d), so the alternative to hydrogen-poor gas is gas of normal hydrogen content whose nitrogen is in N<sub>2</sub> and that formed no HCN.
   Oxygen-rich stellar envelopes of normal composition do contain HCN, at HCN/CS about {rsig(hcn_cs_limit()['survey'])} times or more above the limit (approx.), which favours the hydrogen-poor reading without establishing it.
   The matched-filter search of section 13 does not decide: the nitrogen-free hydrogen-bearing species with usable lines are ions or carbon chains, which have other reasons to be weak here. SiO/SO &lt; 0.012 limits gas-phase Si only; Si locked in grains is not excluded by the lines.
4. **Faint star.** Spitzer and K-band limits give &nu;L<sub>&nu;</sub> &lt; 10 L<sub>&odot;</sub> at 3.6 &micro;m and m<sub>K</sub> &gt; 16. Behind 13&ndash;200 mag of A<sub>K</sub> these say little, and test 1 is the binding stellar limit.
""")
    out += "<p>Upper limit on the central luminosity (L<sub>&odot;</sub>) from dust at radius r and temperature T:</p>" + table(["radius", "T = 10 K", "15 K", "20 K"], rows)
    out += "<p>Upper limit on the accretion rate (M<sub>&odot;</sub>/yr) if the X-ray limit applies to accretion luminosity GM&#7744;/R (observed and absorption-corrected L<sub>X</sub>):</p>" + table(["accretor", "L<sub>X</sub> &lt; 5.6e30", "L<sub>X</sub> &lt; 1.6e34"], acc)
    out += verdict_cells(md("""
**Two further constraints apply to every compact-object case.**

* **Mass.** The dust alone is 0.01&ndash;0.6 M<sub>&odot;</sub> for carbon and OH94 opacities (more for silicates) ; 0.28 M<sub>&odot;</sub> for OH94 at 15 K. With gas-to-dust &ge; 1 the ejecta exceed ~0.02 M<sub>&odot;</sub>, and more likely 0.3&ndash;3 M<sub>&odot;</sub>.
* **Speed.** Material launched from a white dwarf or neutron star leaves at ~10<sup>3</sup>&ndash;10<sup>4</sup> km/s. The MUBLO gas moves at &lt; 200 km/s, with a slow core of a few km/s.
  Slowing 1000 km/s ejecta to ~100 km/s needs swept-up mass about nine times the ejecta mass (momentum conservation). The surrounding gas has a mean density of only @N0@&ndash;@N1@ cm<sup>&minus;3</sup> (section 14a), so the MUBLO has swept up @M0@&ndash;@M1@ M<sub>&odot;</sub>. That could slow at most @E1@ M<sub>&odot;</sub> of ejecta this much, and the total would then be below the 0.28 M<sub>&odot;</sub> of dust.
  Slowing the @J0@&ndash;@J1@ M<sub>&odot;</sub> of ejecta inferred for gas-to-dust 1&ndash;10 needs @R0@&ndash;@R1@ cm<sup>&minus;3</sup> over the whole swept volume, @O0@&ndash;@O1@ times the mean, so the MUBLO would have to lie inside a dense core. Swept-up Galactic Centre gas is also hydrogen-rich, which conflicts with test 3.
  A slow, massive outflow points instead to launch from an extended envelope: v<sub>esc</sub> = 100 km/s at ~40 R<sub>&odot;</sub> (0.2 au) for 1 M<sub>&odot;</sub>, 0.25 au for 1.4 M<sub>&odot;</sub> and 1.8 au for 10 M<sub>&odot;</sub>.
* **Energy.** The MUBLO's kinetic energy is only 3&times;10<sup>45</sup>&ndash;3&times;10<sup>47</sup> erg (0.3&ndash;3 M<sub>&odot;</sub> at 30&ndash;100 km/s).
  A WD + NS or WD + BH merger releases ~10<sup>49</sup>&ndash;10<sup>51</sup> erg (approx.). If even 1% of that went into the outflow, slowing it to 100 km/s would need 1&ndash;100 M<sub>&odot;</sub> of swept-up gas, that is n(H<sub>2</sub>) = @Q0@&ndash;@Q1@ cm<sup>&minus;3</sup>, @P0@&ndash;@P1@ times the mean density of the surrounding gas. That gas is hydrogen-rich, and over most of this range exceeds the 0.3&ndash;3 M<sub>&odot;</sub> observed.
  A 10<sup>50</sup> erg blast in 10<sup>4</sup>&ndash;10<sup>5</sup> cm<sup>&minus;3</sup> gas would by now be a 7&ndash;14&Prime; (60 000&ndash;120 000 au) remnant, not a 0.5&Prime; source.
  The energy could escape only if almost all of it left in a narrow jet or as radiation, with the slow material a separate, pre-existing envelope.

Cell shading: red = fails the test, yellow = marginal, conditional or not decided by present data, green = passes.

| origin | what it predicts | test 1: cold dust | test 2: X-ray | test 3: H-, Si-poor | mass, speed | verdict |
|---|---|---|---|---|---|---|
|  **R CrB star** (CO + He WD merger) | carbon-rich, H-deficient giant at ~10<sup>4</sup> L<sub>&odot;</sub>; amorphous-carbon dust | [[F]] **fails**: 10<sup>4</sup> L<sub>&odot;</sub> would heat the dust at 2450 au to ~50 K | [[P]] passes (no strong X-ray source expected) | [[P]] **passes**: H-poor, amorphous-carbon dust | [[F]] merger ejecta ~10<sup>&minus;3</sup>&ndash;10<sup>&minus;2</sup> M<sub>&odot;</sub> (approx.): **short by 10&ndash;100&times;**; speeds of 10<sup>3</sup> km/s | [[F]] excluded as an active R CrB star; a merger whose remnant has not yet become luminous survives only test 3  |
|  **WD + WD, still transferring mass** (AM CVn-like) | He-rich accretion; L<sub>acc</sub> = GM&#7744;/R | [[F]] **fails** for &#7744; &gt; 5&times;10<sup>&minus;9</sup> M<sub>&odot;</sub>/yr (L<sub>acc</sub> &gt; 7 L<sub>&odot;</sub> onto a 0.6 M<sub>&odot;</sub> WD) | [[F]] **fails** above &#7744; ~ 10<sup>&minus;9</sup> (absorbed) or 10<sup>&minus;12</sup> (observed) M<sub>&odot;</sub>/yr | [[P]] He-rich, H-free: passes on H; no dust-making in a stable AM CVn | [[F]] stable rates 10<sup>&minus;12</sup>&ndash;10<sup>&minus;8</sup> M<sub>&odot;</sub>/yr (approx.) give &lt; 10<sup>&minus;4</sup> M<sub>&odot;</sub> in 2000 yr: **fails by 10<sup>3</sup>** | [[F]] excluded  |
|  **WD + NS merger** | WD disrupted into a disk around the NS; disk winds eject much of the WD at ~10<sup>4</sup> km/s and burn part of it to Si, Ca and iron-peak elements (approx.); a hot or accreting NS remains | [[N]] **marginal**: a young NS cooling at T<sub>s</sub> = 1&ndash;2&times;10<sup>6</sup> K emits ~0.3&ndash;4 L<sub>&odot;</sub>, within the 2&ndash;7 L<sub>&odot;</sub> allowed by ~20 K dust at 250&ndash;500 au; it would fail only if cold dust were shown at r &lt; 100 au | [[F]] **fails** for any accretion above ~10<sup>&minus;12</sup> M<sub>&odot;</sub>/yr | [[N]] **fails on Si** if the burned ejecta survive in the gas phase (SiO/SO &lt; 0.012); Si in grains is not excluded | [[F]] ejecta mass can reach 0.1 M<sub>&odot;</sub> (approx.), but at 30&ndash;100&times; the observed speed | [[N]] disfavoured on the X-ray, composition and speed tests; not excluded if the NS is not accreting and the Si is in dust  |
|  **WD + NS mass transfer** (ultracompact X-ray binary) | L<sub>X</sub> ~ 10<sup>35</sup>&ndash;10<sup>37</sup> erg/s (approx.) | [[F]] fails | [[F]] **fails** by &ge; 10 times even after absorption | [[P]] C/O or He donor: passes on H | [[F]] low mass loss | [[F]] excluded  |
|  **WD + BH merger** (WD tidally disrupted by a ~3&ndash;30 M<sub>&odot;</sub> black hole) | a disk of WD material around the BH; super-Eddington accretion and winds release ~10<sup>50</sup>&ndash;10<sup>51</sup> erg (approx.) as a luminous transient; unbound tidal debris at ~5000&ndash;7000 km/s; disk winds burnt partly to Si, Ca and iron-peak elements (approx.); later fallback accretion declining as t<sup>&minus;5/3</sup> | [[N]] the BH itself is dark, but fallback 1000&ndash;2000 yr after a disruption gives &#7744; ~ 10<sup>&minus;10</sup>&ndash;10<sup>&minus;9</sup> M<sub>&odot;</sub>/yr (extrapolated over 8 decades in time; uncertain), so L ~ 2&ndash;30 L<sub>&odot;</sub> even at radiative efficiency 10<sup>&minus;3</sup>: **marginal to failing** | [[F]] **fails** for that fallback rate unless almost no X-rays escape (L<sub>X</sub> &lt; 1.6&times;10<sup>34</sup> erg/s absorbed) | [[N]] WD material: passes on H; **fails on Si** if the burnt ejecta stay in the gas | [[F]] **fails**: the energy is 10<sup>3</sup>&ndash;10<sup>5</sup> times the MUBLO's kinetic energy, the debris 50&ndash;100 times too fast, and the WD mass (&le; 1.4 M<sub>&odot;</sub>) only just covers the ejecta mass | [[F]] excluded as the source of the observed material  |
|  **WD + BH mass transfer** (BH ultracompact X-ray binary) | stable transfer from the WD onto the BH; L<sub>X</sub> ~ 10<sup>35</sup>&ndash;10<sup>38</sup> erg/s (approx.) | [[F]] fails | [[F]] **fails** by &ge; 10 times after absorption | [[P]] C/O or He: passes on H | [[F]] small mass loss, fast | [[F]] excluded  |

**What survives.** No compact-object binary passes all four tests together with the mass and speed.

* The tests that do the most work are the mass and the slow speed, then the low bolometric luminosity (test 1), which excludes any source above a few L<sub>&odot;</sub> but not a cooling neutron star or white dwarf.
* The H-free composition favours white-dwarf material (the R CrB and WD-merger families), but those eject 10&ndash;100 times too little mass, far too fast, and leave luminous remnants.
* **Neutron-star and black-hole mergers are excluded as the source of the observed material by speed and energy together**: their ejecta leave at thousands of km/s with 10<sup>3</sup>&ndash;10<sup>5</sup> times the MUBLO's kinetic energy, and slowing them needs a hydrogen-rich swept-up mass of 1&ndash;100 M<sub>&odot;</sub> from gas @P0@&ndash;@P1@ times denser than the mean of the surrounding cloud (section 14a).
  A dark BH remnant is not by itself excluded. The escape is a compact object that plunged into a pre-existing hydrogen-poor envelope (a stripped helium star, for example), with the slow material being that envelope and the merger energy leaving in a jet. That scenario is not modelled here.
* The slow, massive, one-sided ejecta and a faint remnant point toward ejection from an extended, hydrogen-poor envelope whose source has since faded.
  A candidate is a stripped or hydrogen-poor giant ejecting its envelope in a binary interaction (the L2 burst model of section 9). It is not demonstrated.
* Test 1 would tighten to &lt; 0.1&ndash;0.3 L<sub>&odot;</sub> if dust at 15&ndash;20 K were shown at r &lt; 100 au. That needs Band 7&ndash;9 at baselines a few times longer than the present data. The present compact-source colour (about 20 K) points the other way: if anything, the centre is mildly heated.
"""))
    A = mean_density()
    j0, j1 = A["need"]["gas-to-dust 1"]["mass"], A["need"]["gas-to-dust 10"]["mass"]
    for k, v in {"N0": sci(A["n"]), "N1": sci(A["aces"][1]), "M0": "%.3f" % A["msw"][0], "M1": "%.2f" % A["msw"][1],
                 "E1": "%.3f" % (A["msw"][1] / 9), "J0": "%.1f" % j0, "J1": "%.1f" % j1,
                 "R0": sci(9 * j0 / A["mpn"]), "R1": sci(9 * j1 / A["mpn"]),
                 "O0": sci0(9 * j0 / A["mpn"] / A["n"]), "O1": sci0(9 * j1 / A["mpn"] / A["n"]),
                 "Q0": sci(1 / A["mpn"]), "Q1": sci(100 / A["mpn"]),
                 "P0": sci0(1 / A["mpn"] / A["n"]), "P1": sci0(100 / A["mpn"] / A["n"])}.items():
        if "@%s@" % k not in out:
            raise ValueError("section 10 no longer uses @%s@" % k)
        out = out.replace("@%s@" % k, v)
    return out + failed_sn_section(mdust)

#: failed-supernova inputs of section 10a.  Literature values are approximate.
FSN_IN = dict(
    e_ej=(1e47, 1e48),            # erg; envelope unbound after the neutrino mass loss (Lovegrove & Woosley 2013; Fernandez et al. 2018)
    m_env=(5.0, 15.0),            # Msun; hydrogen envelope of a red supergiant
    f_failed=(0.16, 0.04, 0.39),  # failed fraction of core collapses and its 90% interval (Neustadt et al. 2021)
    r_cc=0.0163,                  # Galactic core-collapse rate per yr (Rozwadowska et al. 2021)
    r_shell=2700.0, age=160.0,    # au, yr: shell radius and the single-ejection age of 5c
    m_paper=(20.0, 55.0),         # Msun; the paper's gas mass for gas-to-dust 100
    lx=1.6e34,                    # erg/s; absorption-corrected X-ray limit of test 2
)


def failed_sn_numbers(mdust):
    """Arithmetic of section 10a (also used by the Conclusions and the review)."""
    F, R = FSN_IN, RATE_IN
    v = F["r_shell"] * AU_KM / (F["age"] * YR_S)
    ke = lambda m: 0.5 * m * MSUN_G * (v * 1e5) ** 2
    vof = lambda e, m: np.sqrt(2 * e / (m * MSUN_G)) / 1e5
    mgas = lambda z, f: mdust / (z * R["z_sun"] * f)
    f_sfr = R["sfr_cmz"] / R["sfr_mw"]
    rate = [F["r_cc"] * f for f in F["f_failed"]]
    return dict(v=v, ke=ke, vof=vof, mgas=mgas, f_sfr=f_sfr, rate=rate, mdust=mdust,
                v_env=(vof(F["e_ej"][0], F["m_env"][1]), vof(F["e_ej"][1], F["m_env"][0])),
                n_mid=tuple(rate[0] * f_sfr * t for t in R["t_vis"]),
                n_all=(rate[1] * f_sfr * R["t_vis"][0], rate[2] * f_sfr * R["t_vis"][1]),
                mdot_bh={eta: F["lx"] / (eta * 2.998e10 ** 2) / MSUN_G * YR_S for eta in (0.1, 1e-3)},
                mas=v / (4.74 * 8.2))


def failed_sn_section(mdust):
    """Section 10a: the failed supernova of a red supergiant, the hydrogen-rich single-star reading."""
    F, R = FSN_IN, RATE_IN
    N = failed_sn_numbers(mdust)
    v, ke, mgas, rate = N["v"], N["ke"], N["mgas"], N["rate"]
    r2 = lambda x: "%d" % float("%.2g" % x)
    return ("<h3>10a. A failed supernova of a red supergiant matches the speed, energy scale and dark remnant; the dust mass and the missing hydrogen-bearing molecules do not fit easily</h3>" + md(f"""
* **Why it is considered.** The table above covers compact binaries, and section 11 covers mergers and envelope ejections. Paper 1 raises a failed supernova qualitatively, with N6946-BH1 as the example, and no document tests it.
  It is the single-star origin that leaves a massive, slow, hydrogen-rich shell around a remnant that emits nothing, so it is where the gas-to-dust 100 masses quoted in the paper would belong.
* **What the models predict (approx.).** When the core of a red supergiant collapses to a black hole without an explosion, the neutrinos carry away a few tenths of a solar mass. The envelope responds to the weaker gravity with a weak shock that unbinds it.
  Models give several M<sub>&odot;</sub> of ejecta with 10<sup>47</sup>&ndash;10<sup>48</sup> erg at about 100 km/s, and a red transient of ~10<sup>6</sup> L<sub>&odot;</sub> lasting about a year (Lovegrove &amp; Woosley 2013; Fern&aacute;ndez et al. 2018).
  The ejecta are cool, dense and slow, so dust should form efficiently, although the predicted net dust mass is of order 0.01 M<sub>&odot;</sub> (Kochanek 2014). Blue supergiants and Wolf-Rayet stars eject far less (~0.1 and ~10<sup>&minus;3</sup> M<sub>&odot;</sub>).
* **Speed and energy.** The shell at {F['r_shell']:.0f} au and the {F['age']:.0f} yr single-ejection age of 5c give R/t = {v:.0f} km/s. An envelope of {F['m_env'][0]:.0f}&ndash;{F['m_env'][1]:.0f} M<sub>&odot;</sub> carrying 10<sup>47</sup>&ndash;10<sup>48</sup> erg moves at {N['v_env'][0]:.0f}&ndash;{N['v_env'][1]:.0f} km/s.
  The kinetic energy at {v:.0f} km/s is {sci(ke(0.3))}&ndash;{sci(ke(3.0))} erg for 0.3&ndash;3 M<sub>&odot;</sub> and {sci(ke(F['m_env'][0]))}&ndash;{sci(ke(F['m_env'][1]))} erg for {F['m_env'][0]:.0f}&ndash;{F['m_env'][1]:.0f} M<sub>&odot;</sub>.
  These are at or below the predicted energies. Of the origins considered in this report, this is the one whose predicted speed and energy scale are closest to the observed ones.
* **Remnant.** A black hole with no surviving star is consistent with the luminosity bound (&le; 10 L<sub>&odot;</sub>, section 11) and the stellar limits.
  The X-ray limit after absorption caps fallback accretion at {sci(N['mdot_bh'][0.1])} M<sub>&odot;</sub>/yr for a radiative efficiency of 0.1, and {sci(N['mdot_bh'][1e-3])} M<sub>&odot;</sub>/yr for 10<sup>&minus;3</sup>. Whether fallback has declined that far after {F['age']:.0f}&ndash;300 yr is not calculated here.
  N6946-BH1, the best-studied candidate, still had an infrared source at about a tenth of the progenitor luminosity 14 yr after the event (approx.; its nature is disputed). That is not a direct comparison at {F['age']:.0f} yr or more.
* **Dust mass.** The OH94 fit gives {mdust:.2f} M<sub>&odot;</sub> of dust at 15 K. Made from envelope gas with half of the metals condensed, that needs {mgas(1, 0.5):.0f} M<sub>&odot;</sub> of gas at solar metallicity and {mgas(2, 0.5):.0f} M<sub>&odot;</sub> at twice solar.
  With every metal atom condensed at twice solar it needs {mgas(2, 1.0):.0f} M<sub>&odot;</sub>. A red-supergiant envelope holds about {F['m_env'][0]:.0f}&ndash;{F['m_env'][1]:.0f} M<sub>&odot;</sub> (approx.).
  The reading therefore needs nearly complete condensation in a metal-rich envelope, or a dust mass toward the low end of the range allowed by the opacity (0.01&ndash;0.6 M<sub>&odot;</sub>; the lowest values are for carbon grains, which an oxygen-rich envelope should not make), or dust warmer than 15 K.
  The paper's {F['m_paper'][0]:.0f}&ndash;{F['m_paper'][1]:.0f} M<sub>&odot;</sub> (gas-to-dust 100 with its lower opacity) is more than such an envelope holds, and at {v:.0f} km/s it carries {sci(ke(F['m_paper'][0]))}&ndash;{sci(ke(F['m_paper'][1]))} erg, above the predicted energies.
* **Composition.** A red-supergiant envelope is hydrogen-rich, oxygen-rich and enhanced in nitrogen by CNO processing. The oxygen-rich sulphur chemistry of 13e fits that.
  With hydrogen and extra nitrogen both present, the missing HCN would have to be chemical: the nitrogen in N<sub>2</sub> and no HCN formed (13d).
  In the oxygen-rich supergiant envelopes of VY CMa and NML Cyg the SiO, HCN and H<sub>2</sub>O lines are among the strongest, with SO and SO<sub>2</sub> (approx.), and HCN/CS is {ORICH['hcn_cs_vycma'][0]:.0f}&ndash;{ORICH['hcn_cs_vycma'][1]:.0f} in VY CMa (Ziurys et al. 2009; approx.) against &lt; {hcn_cs_limit()['tau']:.3f} here. Silicon can be in grains at 15 K. For HCN no such sink is identified, since it sticks to grains at about the same rate as CS and SO, which are detected.
* **Geometry.** The shock is spherical in the models. The dust is one-sided (section 3) and the lines are not symmetric, which would need an asymmetric envelope or a companion. That is not modelled.
* **Rate.** A Galactic core-collapse rate of {100 * F['r_cc']:.1f} per century (approx.) and a failed fraction of {F['f_failed'][0]:.2f} ({F['f_failed'][1]:.2f}&ndash;{F['f_failed'][2]:.2f}, 90%; Neustadt et al. 2021) give one failed supernova per {r2(1 / rate[0])} yr ({r2(1 / rate[2])}&ndash;{r2(1 / rate[1])}).
  Scaled to the CMZ by star formation rate ({100 * N['f_sfr']:.0f}%), that is one per {r2(1 / (rate[0] * N['f_sfr']))} yr, or {N['n_mid'][0]:.2f}&ndash;{N['n_mid'][1]:.2f} objects in the ACES field for a visibility time of {R['t_vis'][0]:.0f}&ndash;{R['t_vis'][1]:.0f} yr
  ({N['n_all'][0]:.3f}&ndash;{N['n_all'][1]:.2f} over the interval on the failed fraction). The chance of at least one is {100 * (1 - np.exp(-N['n_mid'][0])):.0f}&ndash;{100 * (1 - np.exp(-N['n_mid'][1])):.0f}%. That is similar to the WD + WD entry of the 11g table and below the low-mass mergers.
* **No record is expected.** A red 10<sup>6</sup> L<sub>&odot;</sub> transient at the Galactic Centre in the 1860s or earlier, behind more than 30 mag of visual extinction, would not have been seen.
* **What would test it.** (1) Hydrogen: an envelope of this kind must contain it, so H<sub>2</sub>S, H<sub>2</sub>CO or water ice (13f) should be present. (2) Nitrogen: CN and NS should be present, as they are in VY CMa (approx.).
  (3) Expansion: {v:.0f} km/s is {N['mas']:.1f} mas/yr at 8.2 kpc, so the shell edge moves {5 * N['mas']:.0f} mas in 5 yr, about a seventh of the Band 9 beam; this tests the age for any ejection model. (4) The dust mass: a temperature or opacity measurement that lowers it below ~0.1 M<sub>&odot;</sub> would remove the main difficulty.
* **Summary.** The failed-supernova reading accounts for the speed, the energy scale and the dark remnant, and for the absence of X-rays if fallback accretion has stopped. It agrees with the oxygen-rich chemistry.
  It is strained by the dust mass, which needs at least {mgas(2, 1.0):.0f} M<sub>&odot;</sub> of metal-rich gas with complete condensation, and it leaves the missing HCN and the one-sided dust unexplained. The data in hand do not exclude it.
"""))


RT_BY = {"profile_hi": "dust maps", "excess_upper": "compact excess", "compact_ratio_upper": "compact ratio", "dT_upper": "&Delta;T",
         "so87_21_upper": "SO", "hiJ_upper": "high-J lines", "ir_upper": "IR SED"}


def rt_summary():
    """Ranges quoted in the section 11 overview from work/density_models/rt_central.json."""
    path = os.path.join(DM, "rt_central.json")
    if not os.path.exists(path):
        return dict(prof="&ndash;", lmax="&ndash;")
    rt = json.load(open(path))
    bd, seq, thr, c2min = rt["bounds"], rt["seq"], rt["thr"], rt["chi2_min"]
    good = [g for g in bd if min(r["chi2"] for r in seq[g]) - c2min <= thr]
    prof = [bd[g]["profile_hi"] for g in good if bd[g]["profile_hi"] is not None]
    lmax = [b["L_max"] for b in bd.values() if b["L_max"] is not None]
    return dict(prof="%.1f&ndash;%.1f" % (min(prof), max(prof)), lmax="%.1f&ndash;%.1f" % (min(lmax), max(lmax)))


def rt_section(lbj):
    """Section 11e: RADMC-3D central star inside the PSL2 structure (rt_central_source.py --collect)."""
    path = os.path.join(DM, "rt_central.json")
    if not os.path.exists(path):
        return ""
    import rt_central_source as rcs
    rt = json.load(open(path))
    bd, seq, thr, c2min, dof = rt["bounds"], rt["seq"], rt["thr"], rt["chi2_min"], rt["dof"]
    tg = rt["targets"]
    ob = lbj["obs"]
    bd1 = lbj["bounds"]
    geoms = [g for g in rcs.GEOMS if g in bd]
    lab = {g: rcs.GEOMS[g]["label"] for g in geoms}
    f = lambda v: "&ndash;" if v is None else ("%.2g" % v)
    rng = lambda vals, fmt="%.1f": (fmt + "&ndash;" + fmt) % (min(vals), max(vals))
    row_at = lambda g, L: next((r for r in seq[g] if r["L"] == L), None)
    gmin = {g: min(r["chi2"] for r in seq[g]) - c2min for g in geoms}
    gbest = {g: seq[g][int(np.argmin([r["chi2"] for r in seq[g]]))]["L"] for g in geoms}
    aks = {g: [r["AK_los"] for r in seq[g] if r["L"] > 0 and r["AK_los"] is not None] for g in geoms}
    open_ = [g for g in geoms if max(aks[g]) < 5]
    buried = [g for g in geoms if g not in open_]
    good = [g for g in geoms if gmin[g] <= thr]
    near = [g for g in geoms if thr < gmin[g] <= 4 * thr]
    poor = [g for g in geoms if gmin[g] > 4 * thr]
    red = c2min / dof
    scanL = sorted(set(rcs.L_SCAN) | set(rcs.L_EXTRA))
    missing = {g: [L for L in scanL if row_at(g, L) is None] for g in geoms}
    missing = {g: v for g, v in missing.items() if v}
    byL = {L: [g for g in geoms if L in missing.get(g, [])] for L in scanL}
    byL = {L: v for L, v in byL.items() if v}
    pend = "" if not missing else (" Still running: " + "; ".join("L = %g for %s" % (L, "every geometry" if len(v) == len(geoms) else ", ".join(v))
                                                                 for L, v in byL.items()) +
                                   ". Bounds marked * are interpolated over the wider gap and will change.")
    lmax = {g: bd[g]["L_max"] for g in geoms}
    pref = [seq[g][0]["chi2"] - c2min - gmin[g] for g in good]
    at30 = [row_at(g, 30.0) for g in geoms if row_at(g, 30.0) is not None]
    at30_d = [r["chi2"] - min(x["chi2"] for x in seq[g]) for g in good + near for r in [row_at(g, 30.0)] if r is not None]
    ir30 = max(r["ir_max_ratio"] or 0.0 for g in geoms for r in seq[g] if r["L"] <= 30)
    hij300 = max(r["hiJ"] for g in geoms for r in seq[g])
    dT0 = [seq[g][0]["dT"] for g in geoms]
    dT0_1d = lbj["scan"]["envelope"][0]["dT"]
    cm_open = [bd[g]["compact_ratio_match"] for g in open_ if bd[g]["compact_ratio_match"] is not None]
    cm_bur = [bd[g]["compact_ratio_match"] for g in buried if bd[g]["compact_ratio_match"] is not None]
    # where the F480M counterpart can be the star and the dust maps are within the threshold of the best model
    win = []
    for g in geoms:
        for ts in (2000, 3000, 4000):
            for o in bd[g]["nir"]["T%d" % ts]:
                r = row_at(g, o["L"])
                if o["consistent"] and r["chi2"] - c2min <= thr:
                    win.append(dict(g=g, L=o["L"], T=ts, AK=o["AK_screen"], F212=o["F212N_behind_screen"], d=r["chi2"] - c2min,
                                    dT=r["dT"], so=r["so87_21_scaled"], ratio=r["compact_ratio"], exc=r["excess"]))
    # why L = 1, 3000 K does not work in the open geometries
    l1 = [o for g in open_ for o in bd[g]["nir"]["T3000"] if o["L"] == 1.0 and not o["consistent"]]
    l1_bright = [o["F212N_behind_screen"] for o in l1 if o["AK_screen"] >= 0] + [o["F212N_behind_screen"] for o in l1 if o["AK_screen"] < 0 and o["F212N_behind_screen"] > lbj["f480m_inputs"]["F212N_LIM_MJY"]]
    l1_faint = [g for g in open_ for o in bd[g]["nir"]["T3000"] if o["L"] == 1.0 and o["AK_screen"] < 0 and o["F212N_behind_screen"] <= lbj["f480m_inputs"]["F212N_LIM_MJY"]]
    l3 = [o["AK_screen"] for g in open_ for o in bd[g]["nir"]["T3000"] if o["L"] == 3.0 and o["consistent"]]

    rows = []
    for g in geoms:
        star = "*" if g in missing else ""
        fl = bd[g]["F480M_star_L"]["T3000"]
        rows.append(["%s (%s)" % (g, lab[g]), rng(aks[g], "%.1f") if max(aks[g]) < 20 else rng(aks[g], "%.0f"),
                     "%+.0f (L = %g)" % (gmin[g], gbest[g]), f(bd[g]["profile_hi"]), f(bd[g]["compact_ratio_match"]),
                     f(bd[g]["dT_upper"]) + star, f(bd[g]["so87_21_upper"]) + star,
                     "<b>%s</b>%s (%s)" % (f(lmax[g]), star, ", ".join(RT_BY[k] for k in bd[g]["L_max_by"])),
                     ", ".join("%g" % L for L in fl) if fl else "none"])
    tab = table(["geometry", "A<sub>Ks</sub> star &rarr; observer, L = 1&ndash;300", "lowest &chi;&sup2; &minus; &chi;&sup2;<sub>min</sub> of all models (at L)",
                 "dust maps: &Delta;&chi;&sup2; = %.1f above this geometry's minimum at L" % thr, "compact B9/B7 = observed %.2f at L" % ob["compact_ratio"],
                 "&Delta;T = %.2f K at L" % tg["dT_hi"], "SO 8&ndash;7/2&ndash;1 = %.3f at L" % tg["so87_21_hi"], "L<sub>max</sub> (set by)",
                 "scanned L at which F480M can be the star (3000 K)"], rows)
    wrows = [["%s" % w["g"], "%d" % w["T"], "%g" % w["L"], "%+.1f" % w["d"], "%.1f" % max(w["AK"], 0.0), "%.4f" % w["F212"],
              "%+.2f" % w["dT"], "%.3f" % w["so"], "%.2f / %.2f" % (w["ratio"], w["exc"])] for w in win]
    wtab = table(["geometry", "T<sub>*</sub> (K)", "L (L<sub>&odot;</sub>)", "&chi;&sup2; &minus; &chi;&sup2;<sub>min</sub> (threshold %.1f)" % thr,
                  "extra screen A<sub>Ks</sub>", "F212N behind it (mJy; limit %.3f)" % lbj["f480m_inputs"]["F212N_LIM_MJY"],
                  "&Delta;T (K; 2&sigma; limit %.2f)" % tg["dT_hi"], "SO 8&ndash;7/2&ndash;1 (limit %.3f)" % tg["so87_21_hi"],
                  "compact B9/B7 / excess (obs %.2f / %.2f)" % (ob["compact_ratio"], tg["obs_excess"])], wrows) if wrows else ""

    out = "<h3>11e. Radiative transfer of a central star: a few L<sub>&odot;</sub> at most in every geometry; the F480M counterpart fits only down a cavity open toward us</h3>" + md(f"""
The 1D bounds of 11b&ndash;11d use a spherical structure and two analytic temperature laws that bracket the grain physics. Here a star is placed at the compact source inside the
fitted 3D structure (the PSL2 held-axis fit of section 2), the dust temperature is computed with RADMC-3D, and the dust maps are refitted. Ten geometries are tried, from fully buried to a wide cavity
opening toward us, at L = {", ".join("%g" % L for L in scanL)} L<sub>&odot;</sub> plus the L = 0 refit ({len(rt['rows'])} models; `rt_central_source.py`, outputs in `work/rt_central/` and `work/density_models/rt_central.json`).{pend}

**Model.**
* **Structure.** The PSL2 density (core + r<sup>&minus;p</sup> interior + shell + two limbs) is evaluated on a spherical RADMC-3D grid whose polar axis is the cavity or torus axis.
  A cavity is a cone (bipolar, or one-sided toward us) in which the density is multiplied by 10<sup>&minus;3</sup> from the sublimation radius out to 6000 au, or to 2800 au, leaving the shell intact.
  A torus is &rho; &prop; r<sup>&minus;1</sup> with H/R = 0.35 inside 300 au and a midplane &tau;<sub>V</sub> = 3000.
* **Heating.** The star is a 3000 K point blackbody. mctherm gives the temperature from the star alone. The uniform external heating (T<sub>ext</sub>, refitted; {rng([seq[g][0]['t_ext'] for g in geoms])} K at L = 0) is added in absorbed power,
  P(T) = P(T<sub>ext</sub>) + P(T<sub>RT</sub>), the radiative-transfer form of the T<sup>4+b</sup> sum of 11b.
* **Opacity.** OH94 mrn6 at &ge; 1 &micro;m (the opacity of the fits), continued into the UV with the Weingartner &amp; Draine (2001) shape; albedo and scattering asymmetry from WD01.
* **Refit.** At each L the five component masses, T<sub>ext</sub>, the core radius and the interior slope are refitted to the {dof + 8} B3/B7/B9 dust points of the PSL2 fit, with the other shape parameters held. The RT is then rerun on the refitted masses and the refit repeated.
* **Measurement.** Each model is measured as the data were (11b, 11c): compact B9/B7 at 0.10&Prime; and its excess over the ring, &Delta;T = T(&lt;0.25&Prime;) &minus; T(0.25&ndash;0.5&Prime;) from the 0.25&Prime; SED fits, and the thin-LTE SO and CS ratios with the gas heated as much as the dust.
  RADMC-3D also gives the 20&ndash;600 &micro;m SED toward us (dust only, against SED.ecsv) and the F480M and F212N images (thermal + scattered + attenuated star, Gaussian PSF), photometered as for the counterpart behind the foreground A<sub>Ks</sub> = {lbj['f480m_inputs']['AK_FG']:.2f}.
* **Threshold.** The best model has &chi;&sup2; = {c2min:.0f} for {dof} dof (reduced &chi;&sup2; {red:.1f}), so the 2&sigma; level &Delta;&chi;&sup2; = 4 is scaled by {red:.1f} to {thr:.1f}.
  The bounds below are where each measurement crosses its limit, interpolated in log L along the scan. The limits are the 2&sigma; values of 11b&ndash;11c, and the 3&sigma; limits for SO 11&ndash;11 and CS 13&ndash;12.
""") + tab + fig(os.path.join(FIG, "rt_central_source.png"),
                 "rt_central_source.py. Top: for each geometry (label: lowest &chi;&sup2; &minus; &chi;&sup2;<sub>min</sub> of all models and the L where it occurs), the L at which each measurement reaches its limit. "
                 "Hollow symbols at the right edge: no bound up to 300 L<sub>&odot;</sub>. Grey bar: L allowed by all seven. Black ticks: scanned L at which the F480M counterpart can be the star (3000 K; an extra screen A<sub>Ks</sub> &ge; 0 brings F480M to the observed flux and F212N behind it stays below its 3&sigma; limit). "
                 "Bottom, against L (L = 0 plotted at 0.3): &chi;&sup2; &minus; &chi;&sup2;<sub>min</sub> over all models (symlog; dotted, the threshold); &Delta;T centre &minus; ring; SO 8&ndash;7/2&ndash;1; F480M of the star with no extra screen (dotted, the observed counterpart). Hue marks the geometry family, line style the member.") + md(f"""
* **The dust maps prefer some central heating.** In the {len(good)} geometries that come within the threshold of the best model ({", ".join(good)}), L = 0 is worse than the best L of that geometry by &Delta;&chi;&sup2; = {rng(pref, "%.0f")},
  i.e. {rng([p / red for p in pref], "%.0f")} after scaling by the reduced &chi;&sup2;. The best L is {rng([gbest[g] for g in good], "%g")} L<sub>&odot;</sub>. As in 11b, a radial change of grain properties would also produce this preference.
* **Which geometries the maps allow.** {", ".join(near)} lie {rng([gmin[g] / thr for g in near])}&times; the threshold above the best model.
  {", ".join(poor)} are {rng([gmin[g] for g in poor], "%.0f")} worse at every L. All of them clear a cone of 30&deg; or more on both sides of the star out to 6000 au, along or near the line of sight; with the other shape parameters held, the refit does not recover the maps.
  The one-sided 45&deg; cavity, which clears only the near side, and the 10&deg; bipolar cavity both fit.
* **Upper bounds.** The maps alone reach the threshold above each geometry's own minimum at L = {rng([bd[g]['profile_hi'] for g in good + near])} L<sub>&odot;</sub> in the geometries that fit or nearly fit ({rng([bd[g]['profile_hi'] for g in poor if bd[g]['profile_hi'] is not None])} in the poorly fitting ones, whose own minima are not acceptable fits).
  &Delta;T reaches its 2&sigma; limit at {rng([bd[g]['dT_upper'] for g in geoms if bd[g]['dT_upper'] is not None])} L<sub>&odot;</sub> and SO 8&ndash;7/2&ndash;1 at {rng([bd[g]['so87_21_upper'] for g in geoms if bd[g]['so87_21_upper'] is not None])} L<sub>&odot;</sub>.
  The lowest of all bounds is L<sub>max</sub> = {rng([v for v in lmax.values() if v is not None])} L<sub>&odot;</sub>, set by &Delta;T or SO in every geometry. The three bounds agree on a few L<sub>&odot;</sub> to within a factor of 2&ndash;3. The maps and &Delta;T come from the same continuum data, so they are not independent; SO comes from line data.
* **What does not bind.** The 24&ndash;500 &micro;m SED: at L &le; 30 the model is at most {100 * ir30:.0f}% of any observed point (the external heating is not in the RT SED, so this test errs toward allowing more L). The SO 11&ndash;11 and CS 13&ndash;12 limits: the models reach at most {100 * hij300:.0f}% of them, at 300 L<sub>&odot;</sub>.
* **L &ge; 30 L<sub>&odot;</sub> is excluded in every geometry.** At 30 L<sub>&odot;</sub>, SO is {rng([r['so87_21_scaled'] / tg['so87_21_hi'] for r in at30])} times its limit and &Delta;T {rng([r['dT'] / tg['dT_hi'] for r in at30])} times in all ten,
  and in the six that fit or nearly fit the maps are {rng(at30_d, "%.0f")} above that geometry's minimum. This excludes the reading of 11d in which the counterpart is the central source seen through &ge; 13 mag of local extinction, which needs {lbj['f480m']['1000.0']['L_local13']:.0f}&ndash;{lbj['f480m']['3000.0']['L_local13']:.0f} L<sub>&odot;</sub> (1000&ndash;3000 K).
* **&Delta;T without a star.** At L = 0 the RT models give &Delta;T = {rng(dT0, "%+.2f")} K, against {dT0_1d:+.2f} K in the 1D models of 11b. This is not a numerical artefact: in the PSL2 structure the ring is slightly more optically thick than the centre at B9,
  and the same models with the opacity reduced 1000&times; give &Delta;T = 0.00 at T = T<sub>ext</sub>. Models and data go through the same fit, so the comparison holds, but the fit is sensitive: a 1% change of a band ratio between centre and ring moves &Delta;T by about 0.7 K.
  &Delta;T is therefore the least robust of the three bounds.
* **The compact colour favours an open sightline.** The compact B9/B7 reaches its observed {ob['compact_ratio']:.2f} at L = {", ".join("%.1f in %s (map bound %.1f)" % (bd[g]['compact_ratio_match'], g, bd[g]['profile_hi']) for g in good if g in open_)} L<sub>&odot;</sub> in the open geometries that fit the maps,
  close to the luminosities the maps allow, and only at {rng(cm_bur)} L<sub>&odot;</sub> in the buried ones, above their map bounds ({rng([bd[g]['profile_hi'] for g in buried])}). In the 1D models it could not be reached at an allowed L (11b).
  A plausible reason is that a cavity removes cold dust in front of the compact source, which otherwise dilutes its colour.
* **Comparison with 1D.** The RT bounds are about 10&times; below the 1D blackbody-grain bounds (&Delta;T &le; {f(bd1['blackbody']['dT_upper'])}, maps &le; {f(bd1['blackbody']['profile_hi'])} L<sub>&odot;</sub>) and close to the envelope-law bounds
  (&Delta;T &le; {f(bd1['envelope']['dT_upper'])}, maps &le; {f(bd1['envelope']['profile_hi'])} L<sub>&odot;</sub>), consistent with RT temperatures that lie between the two laws, nearer the envelope law. The RT SO bound ({rng([bd[g]['so87_21_upper'] for g in geoms if bd[g]['so87_21_upper'] is not None])} L<sub>&odot;</sub>) lies between the 1D envelope-law ({f(bd1['envelope']['so87_21_upper'])}) and blackbody ({f(bd1['blackbody']['so87_21_upper'])}) values.
""")
    if win:
        wbest = min(win, key=lambda w: abs(w["ratio"] - ob["compact_ratio"]) / ob["compact_ratio"] + abs(w["exc"] - tg["obs_excess"]) / tg["obs_excess"])
        inside = [w for w in win if w["dT"] <= tg["dT_hi"] * 1.005 and w["so"] <= tg["so87_21_hi"] * 1.005]
        over = [w for w in win if w not in inside]
        lab_w = lambda ws: ", ".join("%s %d K L = %g" % (w["g"], w["T"], w["L"]) for w in ws)
        win_text = (("* &Delta;T is %s times its 2&sigma; limit and SO %s times. Both are within their limits in %s; "
                     "%s %s at or slightly over them (up to %.2f times).\n"
                     "  The closest match to the compact source is %s at L = %g: compact B9/B7 %.2f (observed %.2f), excess %.2f (observed %.2f). "
                     "The cases inside the &Delta;T and SO limits give a lower compact B9/B7 (%s), so the compact colour asks for slightly more luminosity than &Delta;T and SO allow (about %g against at most %.1f L<sub>&odot;</sub> in these geometries).\n"
                     "  The case is consistent with the F480M detection and with the maps' preference for some heating.")
                    % (rng([w["dT"] / tg["dT_hi"] for w in win], "%.2f"), rng([w["so"] / tg["so87_21_hi"] for w in win], "%.2f"),
                       lab_w(inside) if inside else "none of them", lab_w(over) if over else "none", "is" if len(over) == 1 else "are",
                       max(max(w["dT"] / tg["dT_hi"], w["so"] / tg["so87_21_hi"]) for w in win),
                       wbest["g"], wbest["L"], wbest["ratio"], ob["compact_ratio"], wbest["exc"], tg["obs_excess"],
                       rng([w["ratio"] for w in inside], "%.1f") if inside else "&ndash;", wbest["L"], max(bd[w["g"]]["L_max"] for w in win)))
    else:
        win_text = "* No scanned case satisfies both."
    out += "<h4>Where the F480M counterpart can be the central star</h4>" + md(f"""
The counterpart is the star if the model's F480M (star + scattered + thermal, after the foreground) is at least the observed {lbj['f480m_inputs']['F480M_MJY']:.3f} mJy, so that an extra screen A<sub>Ks</sub> &ge; 0 can bring it down to the observed value,
and if F212N behind that same screen stays below {lbj['f480m_inputs']['F212N_LIM_MJY']:.3f} mJy. Stars of 2000 and 4000 K are approximated by rescaling the attenuated star; the scattered and thermal light are from the 3000 K run.

* **The sightline must be open.** In {", ".join(buried)} the star sits behind A<sub>Ks</sub> = {min(min(aks[g]) for g in buried):.0f}&ndash;{max(max(aks[g]) for g in buried):.0f} mag of the model's own dust, and F480M from the star is far below the counterpart below 100 L<sub>&odot;</sub>.
  In the open geometries ({", ".join(open_)}) the column toward us is A<sub>Ks</sub> &le; {max(max(aks[g]) for g in open_):.1f} mag.
* **L must be near 1&ndash;3 L<sub>&odot;</sub>.** At L = 1 and 3000 K the star is either too faint at 4.8 &micro;m{" (" + ", ".join(sorted(set(l1_faint))) + ")" if l1_faint else ""} or needs a screen too thin to hide it at 2.1 &micro;m (F212N {rng(l1_bright, "%.3f")} mJy).
  At L = 3 it works with an extra screen A<sub>Ks</sub> = {rng(l3)} mag ({", ".join("%.1f in %s" % (o['AK_screen'], g) for g in good if g in open_ for o in bd[g]['nir']['T3000'] if o['L'] == 3.0)}). A 2000 K star already works at 1 L<sub>&odot;</sub>. Above a few L<sub>&odot;</sub> the screen needed grows, but the maps, &Delta;T and SO exclude those L.
* **Only a narrow cavity or a one-sided cavity facing us also fits the maps.** The table lists every scanned case in which the counterpart can be the star and the maps are within the threshold of the best model:
""") + wtab + md(f"""
{win_text}
* The extra screen of up to a few mag of A<sub>Ks</sub> is local dust not in the model (a cavity factor of 10<sup>&minus;3</sup> leaves almost none); it fits the extinction hole in which the counterpart sits (7d).

**Caveats.**
* The shape is only partly free: the core radius and interior slope are refitted at each L, the other PSL2 shape parameters are held. A full 3D refit at each L could loosen the map bound. The &Delta;T and SO bounds depend more on the temperature field than on the shape and are expected to move less (not tested).
* The SO bound assumes LTE, the gas as warm as the dust and SO following the dust, the assumptions that make the 1D SO limit optimistic (11c).
* The geometries are a discrete set. A cavity between 10&deg; and 30&deg;, or a one-sided cavity narrower than 45&deg;, has not been run.
* The scattered light at 2&ndash;5 &micro;m uses WD01 diffuse-ISM albedos, not those of the coagulated OH94 grains, so the F480M and F212N predictions of the open geometries are indicative to tens of per cent.
""")
    return out


#: literature inputs of section 11g (approx.; the references are given in the text)
RATE_IN = dict(
    m_mw=6.1e10, sfr_mw=1.65,           # Milky Way stellar mass and SFR (Licquia & Newman 2015)
    # stellar mass inside the ACES 12 m footprint (0.335 deg^2, field-number map): the NSD of Sormani et al. 2022
    # (1.05e9 Msun; exponential approximation R_d = 89 pc, h_z = 28 pc) has 27% of its mass inside the footprint
    # (2.8e8), plus the NSC (2.5e7) and the bar seen through the footprint (~7e7, E2-like bar of 2e10 Msun)
    m_aces=4e8, m_aces_fac=2.0,
    sfr_cmz=0.1,                        # CMZ star formation rate (Henshaw et al. 2023)
    m_ckpc=(2e9, 4e9),                  # R < 0.5 kpc, from v_c = 170-200 km/s at 0.5 kpc (spherical)
    m_gc=3.78e7, n_gc=167,              # sum of the Baumgardt & Hilker catalogue masses
    f_gc_map=2.0 / 3.0,                 # hole-free mass fraction assumed before gc_hole_test.py measured it (kept for comparison)
    aces_snr=8.0, aces_beam=2.3,        # MUBLO in the ACES 12 m 3 mm continuum (DIP_SEARCH.md)
    t_vis=(300.0, 1000.0),              # adopted visibility time in ACES (yr)
    kappa_v=(5e3, 3e4),                 # V-band extinction per gram of dust: coagulated um grains to WD01 diffuse ISM
    v_ej=(60.0, 130.0), dA_I=0.1, AI_AV=0.59,
    gc_coll=(6.7e-5 / 3, 6.7e-5 * 3),   # GC system: core collisions from catalogue core densities with focusing (factor 3)
    gc_bss=(10, 100, 1e9),              # collisional blue stragglers in the highest-rate clusters, lifetime (Davies et al. 2004)
    gc_wd=(1.2e-6, 1.2e-5),             # dynamical WD+WD / WD+MS events (Kremer et al. 2021) per Milky Way equivalent
    fir_mass=4e6,                       # clusters searched for far-IR dust (Barmby et al. 2009; Boyer et al. 2006), ~10 clusters (assumed)
    fir_tres=(3e4, 1e5),                # time the ejecta stay inside a far-IR aperture of a few pc at 60-130 km/s
    z_gc=(1e-4, 3e-3), z_sun=0.014, dust_to_metal=0.5,
)

#: Galactic rates of the classes of 11f: label, rate range (1/yr), scaling ("mass" or "sfr"), source
RATE_CLASSES = [
    ("low-mass stellar merger (V1309 Sco class)", (0.13, 0.5), "mass",
     "Kochanek et al. 2014: 0.13/yr at or above the luminosity of V1309 Sco, 0.5/yr above M<sub>V</sub> = &minus;3"),
    ("merger involving a B-type star (V838 Mon class)", (0.03, 0.03), "sfr", "Kochanek et al. 2014: one per ~30 yr"),
    ("common-envelope ejection, all donors (low-mass subgiant donors are part of it)", (0.1, 0.1), "mass",
     "Howitt et al. 2020 (population synthesis), intrinsic rate"),
    ("WD + WD merger", (0.04, 0.1), "mass",
     "6.3 &times; 10<sup>&minus;13</sup> yr<sup>&minus;1</sup> M<sub>&odot;</sub><sup>&minus;1</sup> (compilation in arXiv:1910.09558) gives 0.04; 9.7 &times; 10<sup>&minus;12</sup> yr<sup>&minus;1</sup> per WD (Maoz et al. 2018) for ~10<sup>10</sup> WDs gives 0.1"),
    ("NS or BH + WD merger", (0.55e-4, 1.1e-4), "mass",
     "Toonen et al. 2018: (1&ndash;2) &times; 10<sup>&minus;4</sup>/yr for an SFR of 3 M<sub>&odot;</sub>/yr, rescaled to 1.65"),
    ("planet or brown-dwarf engulfment (subluminous red novae)", (0.1, 3.0), "mass", "De et al. 2023: 0.1 to several per year"),
]


def gc_holes():
    """Products of gc_hole_test.py: measured hole-free globular-cluster mass, far-infrared limits, M31 numbers."""
    with open(os.path.join(config.WORKROOT, "gc_holes", "results.json")) as fh:
        return json.load(fh)


_ACES_BLIND = {}


def aces_blind():
    """Products of aces_blind_search.py, the blind search of the ACES SO 3(2)-2(1) and CS 2-1 mosaics; read once."""
    B = _ACES_BLIND
    if B:
        return B
    d = os.path.join(config.WORKROOT, "aces_blind")
    for k, f in (("ref", "mublo_reference.json"), ("comp", "completeness.json"), ("e2e", "e2e_check.json")):
        with open(os.path.join(d, f)) as fh:
            B[k] = json.load(fh)
    for k, f in (("vet", "vetted.ecsv"), ("vlines", "vetted_lines.ecsv"), ("h50b", "vetted_h50b.ecsv"), ("forced", "forced_spectra.ecsv")):
        B[k] = Table.read(os.path.join(d, f))
    B["area"] = Table.read(os.path.join(d, "positions.ecsv")).meta["area_arcmin2"]
    T = B["comp"]["thresholds"]
    pk = Table.read(os.path.join(d, "peaks_measured.ecsv"))
    big = np.abs(pk["snr"]) >= T["SNR_MIN"]

    def cuts(t):
        """Number of peaks left after each cut in turn (width, wings, size, narrow residual, band)."""
        keep, n = np.ones(len(t), bool), [len(t)]
        for c in ("c_broad", "c_wings", "c_compact", "c_smooth", "c_band"):
            keep = keep & np.asarray(t[c], bool)
            n.append(int(keep.sum()))
        return n
    B["pos"], B["neg"] = pk[big & (pk["sign"] > 0)], pk[big & (pk["sign"] < 0)]
    B["cuts_pos"], B["cuts_neg"] = cuts(B["pos"]), cuts(B["neg"])
    # CS 2-1 alone: merged peaks (x, y, sign, S/N) above the S/N of the MUBLO in the CS template bank, and all above the threshold
    cs = np.asarray(aces_blind_search.merge_peaks(Table.read(os.path.join(d, "CS21_peaks_raw.ecsv"))))
    B["cs_rank"] = {sg: (int(((cs[:, 2] * sg > 0) & (cs[:, 3] > B["ref"]["cs_bank"])).sum()),
                         int(((cs[:, 2] * sg > 0) & (cs[:, 3] >= T["SNR_MIN"])).sum())) for sg in (1, -1)}
    # injections that meet all cuts and that a width cut of 25 km/s would remove
    inj = Table.read(os.path.join(d, "injections.ecsv"))
    ok = (inj["f_in"] > 0) & (np.abs(inj["v0_in"]) <= 150) & np.asarray(inj["sel"], bool)
    B["lost25"] = {w: float(np.mean(inj["sigma"][ok & (inj["sigma_in"] == w)] < 25.0)) for w in (30, 45, 65, 100)}
    return B


def blind_section(th0, fac, pois):
    """Section 11h: blind search of the ACES SO 3(2)-2(1) mosaic for compact broad-line sources (aces_blind_search.py).
    th0: present outer radius (arcsec); fac: growth in radius at which the continuum criterion of 11g loses the object;
    pois: Poisson range of the mean for one object."""
    B = aces_blind()
    ref, C, vet = B["ref"], B["comp"], B["vet"]
    T, S, funit = C["thresholds"], C["summary"], C["flux_unit_Jy_per_beam_kms"]
    W = (30, 45, 65, 100)
    g = lambda w, sub="v_le150", kind="selected": S["sigma%d/%s/%s" % (w, sub, kind)]
    mn = lambda t: t.replace("-", "&minus;")
    pos, neg, cp, cng, csr = B["pos"], B["neg"], B["cuts_pos"], B["cuts_neg"], B["cs_rank"]
    sel = np.asarray(pos["sel"], bool)
    n25, nsel25 = int((pos["sigma"] >= 25).sum()), int((sel & (pos["sigma"] >= 25)).sum())
    med, p95 = np.percentile(pos["sigma"], [50, 95])
    nxt = float(np.sort(np.asarray(pos["sigma"]))[-2])
    above = pos[pos["snr"] > ref["snr"]]
    assert all(str(r).startswith("Sgr B2") for r in above["region"]), "11h text places the peaks above the MUBLO in Sgr B2"
    # negative peaks that are broad, have wings and are compact: removed only by the last two cuts
    nm = neg[np.asarray(neg["c_broad"], bool) & np.asarray(neg["c_wings"], bool) & np.asarray(neg["c_compact"], bool)]
    assert len(nm) == 1 and "Sgr A" in str(nm["region"][0]), "11h text assumes one such negative peak, at Sgr A*"
    nm = nm[0]
    vl = {(int(r["vid"]), str(r["line"])): float(r["ratio_to_SO32"]) for r in B["vlines"]}
    h2 = {int(r["vid"]): r for r in B["h50b"]}[2]
    cloud4 = [vl[(4, ln)] for ln in ("SiO21", "HC3N", "HNCO_7m12mTP")]
    ident = {
        1: "the MUBLO",
        2: ("H50&beta; from the ionised gas of Sgr A West, which lies 225 km/s from SO 3(2)&ndash;2(1): H40&alpha; at this position is %.0f mJy/beam "
            "and the ratio of the two is %.2f, against about 0.28 in LTE (approx.)" % (h2["h40a_amp_mJy"], h2["ratio_socube_to_h40a"])),
        3: "cloud clump at G359.69&minus;0.07, resolved; CS, SiO, H<sup>13</sup>CN and HC<sub>3</sub>N have the same profile",
        4: ("Stone cloud (G0.068&minus;0.075): narrow components blended, size on the cut boundary; SiO, HC<sub>3</sub>N and HNCO at %.1f&ndash;%.1f times SO, "
            "as in cloud gas; a long-period variable candidate (SSTGC 592272) lies 1.5&Prime; away" % (min(cloud4), max(cloud4))),
        5: "OH/IR star OH 000.548&minus;00.059, 0.3&Prime; away: SiO 2&ndash;1 is %.0f times SO; HC<sub>3</sub>N and HNCO are absent" % vl[(5, "SiO21")],
        6: "cloud gas about 1&prime; from the centre of the Straw cloud (G0.145&minus;0.086), resolved",
        7: "cloud clump near V3, resolved",
        8: "last row of data at the mosaic edge",
        9: "same edge row; part of the fitted line lies outside the band",
    }
    assert sorted(ident) == sorted(int(v) for v in vet["vid"]), "identifications are typed per vetted peak"
    vrows = []
    for r in vet:
        v, cut = int(r["vid"]), str(r["cuts_not_met"])
        vrows.append(["V%d" % v, mn("%.4f, %.4f" % (r["glon"], r["glat"])), "%.1f" % r["snr"], "%.0f &plusmn; %.0f" % (r["sigma"], r["e_sigma"]),
                      mn("%.0f" % r["v0"]), "%.1f" % r["size"] if np.isfinite(r["size"]) else "&ndash;", "%.2f" % (r["flux"] / funit),
                      mn("%.1f" % r["cs_snr"]), "none" if cut == "none" else cut.replace(" ", ", "), ident[v]])
    crow = []
    for w in W:
        a, lo_hi = g(w), g(w)["c_at_mublo_flux_16_84"]
        crow.append(["%d" % w, "%.2f" % a["f50"], "%.2f" % a["f90"], "%.2f" % g(w, kind="selected_cs")["f90"],
                     "%.3f (%.3f&ndash;%.3f)" % (a["c_at_mublo_flux"], lo_hi[0], lo_hi[1]),
                     "%.2f" % g(w, "v_all")["c_at_mublo_flux"], "%.3f" % g(w, "v_cs")["c_at_mublo_flux"]])
    f90 = {w: g(w)["f90"] for w in W}
    c1 = {w: g(w)["c_at_mublo_flux"] for w in W}
    fl = f90[65] * funit
    pk_mjy = 1e3 * fl / (np.sqrt(2 * np.pi) * 65.0)
    tb = 1.222e3 * pk_mjy / (99.29987 ** 2 * 2.84 * 2.11)      # K, for the 2.84 x 2.11 arcsec beam at the SO 3(2)-2(1) frequency
    nz = [g(65, "noise_%s" % k)["f90"] for k in ("low", "mid", "high")]
    cz = {w: [g(w, "cs_%s" % k)["f90"] for k in ("low", "mid", "high")] for w in (65, 100)}
    det_edge = min(g(w, "v_all", "detected")["c_at_mublo_flux"] for w in W)
    loss_cs = C["band_edge_loss_at_mublo_flux"]["sigma65/v_cs"]
    e2e = B["e2e"]
    e_amp, e_snr = e2e["amp_ratio_full_over_shortcut"]["median"], e2e["snr_ratio_by_shortcut_snr"]["shortcut_snr_0_15"]["median"]
    lost = B["lost25"]
    # radius at which a source reaches the size cut, for the Gaussian with the same second moment (thin shell R^2/3, filled sphere R^2/5 per axis)
    grow = {k: T["SIZE_MAX"] / (2.3548 * np.sqrt(m2)) / th0 for k, m2 in (("shell", 1 / 3.0), ("sphere", 1 / 5.0))}
    F = {(str(r["name"]), str(r["line"])): r for r in B["forced"]}
    o64, o116 = F[("o064", "SO32")], F[("o116", "SO32")]
    lim = 5 * max(o64["noise65_rel"], o116["noise65_rel"])
    out = ("<h3>11h. A blind search of the ACES SO 3(2)&ndash;2(1) mosaic finds no second MUBLO down to about a third of its line flux</h3>" + md(f"""
**Question.** Section 11g counts one object in the ACES field. Is the MUBLO the only compact broad-line source in the ACES line data, and how much fainter could a second one be and still have been found?

* **Data and method.** `aces_blind_search.py` (notes in `ACES_BLIND_SEARCH.md`) searches the ACES mosaic of SO 3(2)&ndash;2(1), the MUBLO's brightest 3 mm line: {B['area'] / 3600:.3f} deg&sup2; (the continuum footprint of 11g is 0.335 deg&sup2;), beam 2.84 &times; 2.11&Prime;, &minus;258 to +260 km/s.
  Channels are binned to 5.9 km/s. Each has a copy of itself smoothed to 4&Prime; subtracted, which removes extended cloud emission, and is correlated with the beam. The spectra are then correlated with Gaussian templates of &sigma;<sub>v</sub> = 30, 65 and 100 km/s.
  The S/N is in units of the local scatter of the filter output (30&Prime; cells). That scatter includes residual cloud structure, so this is not a thermal S/N. Peaks of either sign are kept, and the negative ones serve as the null sample. CS 2&ndash;1 is measured at the positions of the SO peaks.
* **Cuts.** S/N &ge; {T['SNR_MIN']:.0f}; fitted &sigma;<sub>v</sub> &ge; {T['SIG_MIN']:.0f} km/s; S/N &ge; {T['WING_MIN']:.0f} in each line wing; intrinsic size &le; {T['SIZE_MAX']:.0f}&Prime; (FWHM); little narrow structure left after the Gaussian fit (narrow-template S/N of the residual &le; {T['RESID_MAX']} of the line S/N); at least {T['FBAND_MIN']:.0%} of the fitted line inside the band.
  The cuts were chosen knowing the MUBLO. The width cut was first set at 25 km/s and lowered to {T['SIG_MIN']:.0f} after the first candidate list had been seen, so results are given for both.
* **The MUBLO is recovered** at S/N {ref['snr65']:.1f} in the 65 km/s template ({ref['snr30']:.1f} and {ref['snr100']:.1f} at 30 and 100 km/s), with &sigma;<sub>v</sub> = {ref['sigma']:.0f} &plusmn; {ref['e_sigma']:.0f} km/s, v<sub>0</sub> = {ref['v0']:.0f} km/s, a peak of {1e3 * ref['amp']:.0f} mJy/beam and a line flux of {ref['flux']:.2f} Jy/beam km/s. It is unresolved. CS 2&ndash;1 at the same position has S/N {ref['cs_snr']:.1f}.
  Of the {cp[0]} positive peaks with S/N &ge; {T['SNR_MIN']:.0f} it ranks {ref['rank_snr']} in S/N; the {len(above)} above it are narrow lines (&sigma;<sub>v</sub> = {above['sigma'].min():.0f}&ndash;{above['sigma'].max():.0f} km/s) in Sgr B2.
* **The line width sets it apart.** The {cp[0]} peaks have a median &sigma;<sub>v</sub> of {med:.0f} km/s and a 95th percentile of {p95:.0f} km/s. The MUBLO is the only one above {nxt:.0f} km/s. Only {cp[1]} have &sigma;<sub>v</sub> &ge; {T['SIG_MIN']:.0f} km/s, and {n25} of those have &ge; 25 km/s:
""") + table(["peak", "l, b (deg)", "S/N", "&sigma;<sub>v</sub> (km/s)", "v<sub>0</sub> (km/s)", "size (&Prime;)", "flux / MUBLO", "CS 2&ndash;1 S/N", "cuts not met", "identification"], vrows) + md(f"""
* **{cp[5]} peaks meet all cuts at {T['SIG_MIN']:.0f} km/s, and {'the MUBLO alone' if nsel25 == 1 else nsel25} at 25 km/s.** The other two are V4 and V5. V4 is cloud gas with the usual mix of lines. V5 is an evolved star whose SiO 2&ndash;1 is {vl[(5, 'SiO21')]:.0f} times its SO, with {float(vet['flux'][vet['vid'] == 5][0]) / funit:.2f} of the MUBLO's SO flux; in the MUBLO, SiO is not seen in emission.
  Neither resembles the MUBLO. The distance of V5 was not checked.
* **Null sample.** Of {cng[0]} negative peaks with S/N &ge; {T['SNR_MIN']:.0f}, {cng[1]} have &sigma;<sub>v</sub> &ge; {T['SIG_MIN']:.0f} km/s and {'none' if cng[5] == 0 else cng[5]} meets all cuts. One, at Sgr A&#42; (S/N {nm['snr']:.0f}, &sigma;<sub>v</sub> = {nm['sigma']:.0f} km/s, size {nm['size']:.1f}&Prime;), is removed only by the narrow-residual cut ({nm['resid_narrow'] / nm['snr_fit']:.2f} against {T['RESID_MAX']}).
  Continuum-subtraction residuals can thus be compact and broad, in either sign, so a positive candidate next to a strong continuum source would need a check of that kind.
* **CS 2&ndash;1 alone does not select the MUBLO.** In the CS mosaic, {csr[1][0]} of {csr[1][1]} positive peaks with S/N &ge; {T['SNR_MIN']:.0f} exceed the MUBLO's {ref['cs_bank']:.1f}, and so do {csr[-1][0]} of {csr[-1][1]} negative ones. The search therefore rests on SO.
* **Completeness.** {C['n_injections']:,} point sources with single-Gaussian lines were injected at {C['n_sites']} sites and passed through the same measurement and cuts. Their flux F is in units of the MUBLO's SO flux, with CS in the MUBLO's ratio to SO. F<sub>50</sub> and F<sub>90</sub> are the fluxes recovered in 50% and 90% of the injections with |v<sub>0</sub>| &le; 150 km/s:
""") + table(["&sigma;<sub>v</sub> (km/s)", "F<sub>50</sub>", "F<sub>90</sub>", "F<sub>90</sub> if CS S/N &ge; %.0f is also required" % T["CS_JOINT"],
              "completeness at F = 0.8&ndash;1.25 (16&ndash;84%)", "same, v<sub>0</sub> uniform over &plusmn;250 km/s",
              "same, v<sub>0</sub> distributed as the CS emission"], crow) + md(f"""
* **A second MUBLO would have been found.** At the MUBLO's flux the completeness is {min(c1.values()):.3f}&ndash;{max(c1.values()):.3f} for the four widths. F<sub>90</sub> = {f90[65]:.2f} corresponds to {fl:.1f} Jy/beam km/s, a peak of {pk_mjy:.0f} mJy/beam ({tb:.2f} K) for &sigma;<sub>v</sub> = 65 km/s.
* **What changes the completeness.** *Local noise:* F<sub>90</sub> = {nz[0]:.2f}, {nz[1]:.2f} and {nz[2]:.2f} in thirds of the local filter noise (&sigma;<sub>v</sub> = 65 km/s).
  *Ambient cloud emission:* in thirds of the ambient CS brightness F<sub>90</sub> = {cz[65][0]:.2f}, {cz[65][1]:.2f} and {cz[65][2]:.2f} at 65 km/s, so no dependence; at 100 km/s the third with the faintest CS has {cz[100][0]:.2f} against {cz[100][1]:.2f} and {cz[100][2]:.2f}, which was not traced.
  *Velocity:* detection alone stays at {det_edge:.3f} or more out to &plusmn;250 km/s, but the wing, width and in-band cuts remove broad lines centred beyond &plusmn;150 km/s. For v<sub>0</sub> uniform over &plusmn;250 km/s the completeness at the MUBLO's flux falls to {g(65, 'v_all')['c_at_mublo_flux']:.2f} at 65 km/s; weighted by the velocity distribution of the CS emission the loss is {loss_cs:.1%}.
  *Width cut:* at 25 km/s instead of {T['SIG_MIN']:.0f}, {lost[30]:.1%} of the recovered &sigma;<sub>v</sub> = 30 km/s sources would be lost and {'none' if max(lost[45], lost[65], lost[100]) == 0 else '%.1f%% or fewer' % (100 * max(lost[45], lost[65], lost[100]))} of the broader ones.
  *Injection method:* {e2e['n_sources']} sources injected into the cube itself, in one 5&prime; region, give amplitudes {e_amp:.3f} and S/N {e_snr:.2f} times those of the faster injection used for the table, so F<sub>50</sub> and F<sub>90</sub> are about {1 - e_snr:.0%} too low.
* **Not tested.** Resolved sources, line profiles that are not Gaussian, &sigma;<sub>v</sub> between 20 and 30 km/s, |v<sub>0</sub>| &gt; 250 km/s and CS/SO ratios other than the MUBLO's. The {cp[0] - cp[1]} narrower peaks were not identified one by one.
* **Consequence for 11g.** The count of one stands, now from a search whose completeness at the MUBLO's line flux is measured, so the rates of 11g are unchanged. Their uncertainty remains the Poisson range of one object ({pois[0]:.2f}&ndash;{pois[1]:.1f}), M<sub>A</sub> and t<sub>vis</sub>.
  No source was found between F<sub>90</sub> and the MUBLO's flux, so the expected number of analogues with a third or more of its line flux, beyond the MUBLO itself, is below about 3 at 95% confidence.
  The size cut plays the part that beam dilution plays in the continuum. A shell like the MUBLO's would exceed {T['SIZE_MAX']:.0f}&Prime; once its radius had grown by a factor {grow['shell']:.1f} (thin shell) to {grow['sphere']:.1f} (filled sphere), from second moments (approx.; resolved sources were not injected). The continuum criterion of 11g loses it at {fac[5.0]:.1f}&ndash;{fac[4.0]:.1f}.
  A line search therefore keeps such an object about as long as t<sub>vis</sub> assumes, provided its SO flux does not fall by more than a factor of about {1 / f90[65]:.0f} in that time. How the SO flux evolves was not modelled.
* **JWST dip candidates.** Two of the three best candidates of the F480M search (o064 and o116) lie inside the mosaics, and neither shows a broad line. In the 65 km/s template the largest SO response at o064 is S/N {o64['snr65']:.1f} at {mn('%.0f' % o64['v0_65'])} km/s; {o64['frac_above65']:.1%} of the pixels 3&ndash;60&Prime; away are at least as high, and at the MUBLO's velocity the S/N is {o64['snr65_vmublo']:.1f}. At o116 it is {mn('%.1f' % o116['snr65'])}.
  A line with {lim:.2f} of the MUBLO's amplitude would stand at 5 times the local noise at either position. o086 lies outside both mosaics. (Figure and table in `dip_search.html`.)
"""))
    out += fig(os.path.join(FIG, "aces_blind_snrmap.png"),
               "Blind search of the ACES SO 3(2)&ndash;2(1) mosaic. Grey scale: largest S/N over velocity of the &sigma;<sub>v</sub> = 65 km/s compact-source filter, in 4&Prime; cells. "
               "Dots: the %d peaks with S/N &ge; %.0f. Circles: the %d that meet all cuts (V1 is the MUBLO). Squares: the three JWST dip candidates with forced spectra; "
               "o086 is just outside the mosaic." % (cp[0], T["SNR_MIN"], cp[5]))
    out += fig(os.path.join(FIG, "aces_blind_diagnostics.png"),
               "The %d positive and %d negative peaks with S/N &ge; %.0f. Left: fitted &sigma;<sub>v</sub> against S/N. Middle: fitted &sigma;<sub>v</sub> against fitted intrinsic size "
               "(grid values, jittered). Right: ratio of the S/N in the 65 and 30 km/s templates against the narrow-residual ratio. Dotted lines mark the cuts, circles the peaks "
               "that meet all of them, and the star the MUBLO." % (cp[0], cng[0], T["SNR_MIN"]))
    out += fig(os.path.join(FIG, "aces_blind_vetting.png"),
               "The %d peaks with S/N &ge; %.0f and &sigma;<sub>v</sub> &ge; %.0f km/s in eight ACES lines. Left column: SO integrated over v<sub>0</sub> &plusmn; &sigma;<sub>v</sub>. "
               "Spectra: on-source minus annulus (blue), annulus (grey) and the fitted SO profile scaled in amplitude (black), with its amplitude over its error at upper left. "
               "In the H40&alpha; column the dashed profile is at v<sub>0</sub> &minus; 225 km/s, where the gas would lie if the peak in the SO cube were H50&beta; "
               "(amplitude over error at upper right)." % (cp[1], T["SNR_MIN"], T["SIG_MIN"]))
    out += fig(os.path.join(FIG, "aces_blind_completeness.png"),
               "Completeness from injected point sources. Left: fraction meeting all cuts against injected SO flux for four line widths, |v<sub>0</sub>| &le; 150 km/s "
               "(dotted: S/N &ge; %.0f only). Middle: &sigma;<sub>v</sub> = 65 km/s in thirds of the ambient CS 2&ndash;1 peak brightness. Right: sources of 0.8&ndash;1.25 times "
               "the MUBLO's flux against systemic velocity; the loss beyond &plusmn;150 km/s comes from the wing, width and in-band cuts." % T["SNR_MIN"])
    info = dict(snr=ref["snr65"], sigma=ref["sigma"], npos=cp[0], nbroad=cp[1], n25=n25, nsel=cp[5], nsel25=nsel25, nneg=cng[0], nneg_sel=cng[5],
                med=med, nxt=nxt, area=B["area"] / 3600.0, f90=f90, c1=c1, c1_all=g(65, "v_all")["c_at_mublo_flux"], sio5=vl[(5, "SiO21")],
                lim=lim, lost25=lost[30], ninj=C["n_injections"])
    return out, info


def rate_section(mdust, r_out):
    """Section 11g: how often MUBLO-like events must occur for ACES to hold one, and what globular clusters add."""
    R = RATE_IN
    pois_lo, pois_hi = 0.5 * stats.chi2.ppf(0.05, 2), 0.5 * stats.chi2.ppf(0.95, 4)
    age = {v: r_out * AU_KM / v / YR_S for v in R["v_ej"]}
    # visibility in the ACES continuum: peak/beam ~ S_tot Omega_b / (Omega_b + pi R^2) for a disk of radius R,
    # constant mass, temperature and speed; the radius at which the 8 sigma peak drops to 5 (4) sigma
    th0 = r_out / 8200.0
    om = 1.133 * R["aces_beam"] ** 2
    fac = {s: np.sqrt((R["aces_snr"] / s * (om + np.pi * th0 ** 2) - om) / np.pi) / th0 for s in (5.0, 4.0)}
    tv_c = (fac[5.0] * age[130.0], fac[4.0] * age[60.0])
    tv_h = (2 * age[130.0], 2 * age[60.0])
    tv = R["t_vis"]
    r_aces = (1 / tv[1], 1 / tv[0])
    f_mass, f_sfr = R["m_aces"] / R["m_mw"], R["sfr_cmz"] / R["sfr_mw"]
    pm = (r_aces[0] / R["m_aces"], r_aces[1] / R["m_aces"])
    ng_old, ng_yng = 1 / f_mass, 1 / f_sfr
    rg_old, rg_yng = (ng_old / tv[1], ng_old / tv[0]), (ng_yng / tv[1], ng_yng / tv[0])
    nk = (R["m_ckpc"][0] / R["m_aces"], R["m_ckpc"][1] / R["m_aces"])
    rk = (nk[0] / tv[1], nk[1] / tv[0])
    def f2(x):
        """Two significant figures, as HTML powers of ten outside 10^-3 to 10^4."""
        if abs(x) < 1e-3 or abs(x) >= 1e4:
            return sci(x)
        e = int(np.floor(np.log10(abs(x))))
        v = round(x, 1 - e)
        return "%d" % v if v >= 10 else "%.2g" % v
    yr = lambda r: "%.0f" % (1 / r)
    crow = []
    nrange = {}
    for lab, (lo, hi), scl, ref in RATE_CLASSES:
        f = f_mass if scl == "mass" else f_sfr
        n_lo, n_hi = lo * f * tv[0], hi * f * tv[1]
        nrange[lab] = (n_lo, n_hi)
        p_lo, p_hi = 1 - np.exp(-n_lo), 1 - np.exp(-n_hi)
        rr = f2(lo) if lo == hi else ("%s&ndash;%s" % (f2(lo), f2(hi)))
        crow.append([lab, rr, ref, "stellar mass" if scl == "mass" else "star formation rate",
                     "%s&ndash;%s" % (f2(n_lo), f2(n_hi)), "%s&ndash;%s" % (f2(100 * p_lo), f2(100 * p_hi))])
    crow.append(["envelope ejection by a stripped helium star", "&ndash;", "not estimated here", "&ndash;", "&ndash;", "&ndash;"])
    # dust needed from envelope material, and the lifetime of a dust hole with MUBLO's dust mass
    mej_gc = (mdust / (R["dust_to_metal"] * R["z_gc"][1]), mdust / (R["dust_to_metal"] * R["z_gc"][0]))
    mej_sun = mdust / (R["dust_to_metal"] * R["z_sun"])
    pc_cm, kms_pcyr = 3.086e18, 1.0227e-6
    rad = lambda kap, tau: np.sqrt(kap * mdust * MSUN_G / (np.pi * tau)) / pc_cm
    tau1, taui = 1 / 1.086, R["dA_I"] / R["AI_AV"] / 1.086
    r1 = (rad(R["kappa_v"][0], tau1), rad(R["kappa_v"][1], tau1))
    ri = (rad(R["kappa_v"][0], taui), rad(R["kappa_v"][1], taui))
    t1 = (r1[0] / (R["v_ej"][1] * kms_pcyr), r1[1] / (R["v_ej"][0] * kms_pcyr))
    ti = (ri[0] / (R["v_ej"][1] * kms_pcyr), ri[1] / (R["v_ej"][0] * kms_pcyr))
    gmap = R["m_gc"] * R["f_gc_map"]
    q = gmap / R["m_aces"]
    n_gc = (q * ti[0] / tv[1], q * ti[1] / tv[0])
    n_gc_mid = q * np.sqrt(ti[0] * ti[1]) / np.sqrt(tv[0] * tv[1])
    gpm = (R["gc_coll"][0] / R["m_gc"], R["gc_coll"][1] / R["m_gc"])
    bss = (R["gc_bss"][0] / R["gc_bss"][2], R["gc_bss"][1] / R["gc_bss"][2])
    # measured with gc_hole_test.py: V0 = all stars behind the cloud; V2 = cloud among the stars, colour-selection losses
    G = gc_holes()
    V0, V2, GF, M31 = G["V0"], G["V2"], G["fir"], G["m31"]
    cn, cc = V2["combined_with_fir"], V2["combined_with_fir_conservative"]
    RF = "rate_factor_5pct"
    r2 = lambda x: "%d" % float("%.2g" % x)
    n2 = lambda x: "%.1f" % x if 0.95 <= x < 9.95 else "%.2g" % x     # two significant figures, no trailing-zero loss
    nr = lambda d, k="N": f"{n2(d[k + '_mid'])} ({n2(d[k][0])}&ndash;{n2(d[k][1])})"
    p0 = lambda d, k="N": 100 * np.exp(-d[k + "_mid"])
    m7 = lambda v: f"{min(v) / 1e7:.2f}&ndash;{max(v) / 1e7:.2f}"
    fgc = (min(V2["m_eff_frac_of_system"]), max(V0["m_eff_frac_of_system"]))
    n_wd = (R["gc_wd"][0] * fgc[0] * ti[0], R["gc_wd"][1] * fgc[1] * ti[1])
    inj, chug = G["injection_check"], G["candidates_compact_hugs"]
    fir_t = (GF["rmax_pc_range"][0] / (R["v_ej"][1] * kms_pcyr), GF["rmax_pc_range"][1] / (R["v_ej"][0] * kms_pcyr))
    s70 = GF["S70um_Jy_at_10kpc"]
    qf = R["fir_mass"] / R["m_aces"]
    n_fir = (qf * R["fir_tres"][0] / tv[1], qf * R["fir_tres"][1] / tv[0])
    ang = lambda r_pc, d_kpc: 2 * r_pc / (d_kpc * 1e3) * 206265.0
    lo3 = lambda n: -np.log(0.05) / n   # factor by which the rate must exceed the CMZ one for P(0) = 5%
    nm = {k: v for k, v in nrange.items()}
    out = "<h3>11g. Event rate: one MUBLO in the ACES field implies 0.02&ndash;0.5 such events per year in the Galaxy; globular clusters test this only at the factor-of-a-few level</h3>" + md(f"""
**Question.** How often must MUBLO-like events happen for the ACES field to hold one, which of the classes of 11f occur that often, and what do globular clusters (GCs), where an event that makes this much dust would leave a dark patch against the dense star field, add?
All inputs are order-of-magnitude (approx.).

| quantity | value | source / assumption |
|---|---|---|
| ACES 12 m footprint | 0.335 deg&sup2; (l = &minus;0.60 to +0.89&deg;, b = &minus;0.28 to +0.23&deg;) | field-number map of the ACES continuum mosaic |
| objects found | 1 (Poisson 90% range of the mean {pois_lo:.2f}&ndash;{pois_hi:.1f}) | the only such object found in ACES so far (Ginsburg et al. 2024); a blind search of the SO 3(2)&ndash;2(1) mosaic finds no second one, with a completeness of {aces_blind()['comp']['summary']['sigma65/v_le150/selected']['c_at_mublo_flux']:.2f} at the MUBLO's line flux (11h) |
| stellar mass in the footprint, M<sub>A</sub> | {sci(R['m_aces'], 0)} M<sub>&odot;</sub> (factor {R['m_aces_fac']:.0f}) | nuclear stellar disc of 1.05 &times; 10<sup>9</sup> M<sub>&odot;</sub> (Sormani et al. 2022), 27% inside the footprint in an exponential approximation (R<sub>d</sub> = 89 pc, h<sub>z</sub> = 28 pc); nuclear star cluster 2.5 &times; 10<sup>7</sup>; bar seen through the footprint ~7 &times; 10<sup>7</sup> |
| star formation rate in the footprint | {R['sfr_cmz']:.1f} M<sub>&odot;</sub>/yr | CMZ (Henshaw et al. 2023) |
| Milky Way | {sci(R['m_mw'])} M<sub>&odot;</sub>, {R['sfr_mw']:.2f} M<sub>&odot;</sub>/yr | Licquia &amp; Newman 2015 |
| central kiloparsec (R &lt; 0.5 kpc) | {sci(R['m_ckpc'][0], 0)}&ndash;{sci(R['m_ckpc'][1], 0)} M<sub>&odot;</sub>; star formation about that of the CMZ | v<sub>c</sub> &asymp; 170&ndash;200 km/s at 0.5 kpc, spherical |
| GC system | {R['n_gc']} clusters, {sci(R['m_gc'])} M<sub>&odot;</sub>; star-level reddening data searched here for {G['n_searched']} clusters with {G['mass_searched'] / R['m_gc']:.0%} of that mass | Baumgardt &amp; Hilker catalogue; HUGS photometry (Piotto et al. 2015; Nardiello et al. 2018) and the per-star values of Pancino et al. (2024); published maps exist for 66, 56 and 48 clusters (Bonatto et al. 2013; Legnardi et al. 2023; Pancino et al. 2024) |
| time a MUBLO stays recognisable in ACES, t<sub>vis</sub> | {tv[0]:.0f}&ndash;{tv[1]:.0f} yr | see below |

**Visibility time.** MUBLO is {R['aces_snr']:.0f}&sigma; in the ACES 12 m continuum ({R['aces_beam']}&Prime; beam). At constant dust mass, temperature and speed the peak per beam falls to 5&sigma; (4&sigma;) when the radius reaches {fac[5.0]:.1f} ({fac[4.0]:.1f}) times its present {r_out:.0f} au, i.e. after {tv_c[0]:.0f}&ndash;{tv_c[1]:.0f} yr for the ages of section 6 ({age[130.0]:.0f}&ndash;{age[60.0]:.0f} yr).
Independently, an object caught at a random time is on average halfway through its visible phase, which gives 2 &times; age = {tv_h[0]:.0f}&ndash;{tv_h[1]:.0f} yr. I adopt {tv[0]:.0f}&ndash;{tv[1]:.0f} yr; a falling dust temperature or line excitation would shorten it, and a shell that decelerates would lengthen it.

**What one object implies**

* **In the ACES field** the rate is 1/t<sub>vis</sub> = one event per {tv[0]:.0f}&ndash;{tv[1]:.0f} yr, or {sci(pm[0])}&ndash;{sci(pm[1])} yr<sup>&minus;1</sup> per M<sub>&odot;</sub> of stars (a further factor {R['m_aces_fac']:.0f} from M<sub>A</sub>, and {pois_lo:.2f}&ndash;{pois_hi:.1f} from counting one object).
* **In the Galaxy** the number present at any time is the ACES number times the ratio of the populations, independent of t<sub>vis</sub>.
  If the progenitors are old (the &le; 2 M<sub>&odot;</sub> systems whose remnants are faint enough, 11f), events scale with stellar mass: about {f2(ng_old)} MUBLOs exist now ({f2(ng_old * pois_lo)}&ndash;{f2(ng_old * pois_hi)} for the Poisson range), and the Galactic rate is {rg_old[0]:.2f}&ndash;{rg_old[1]:.1f} per year.
  If they are young (the 2&ndash;5 M<sub>&odot;</sub> system of the mass budget in 11f, main-sequence lifetimes 0.1&ndash;1 Gyr), events scale with star formation, and the CMZ is {f_sfr:.0%} of the Galaxy instead of {f_mass:.1%}: about {f2(ng_yng)} exist now ({f2(ng_yng * pois_lo)}&ndash;{f2(ng_yng * pois_hi)}), at {rg_yng[0]:.3f}&ndash;{rg_yng[1]:.2f} per year (one per {yr(rg_yng[1])}&ndash;{yr(rg_yng[0])} yr).
  Most of these would be in the disc, where a compact dust source of this flux density is unremarkable in single-dish surveys and the 160 km/s line width needs interferometric line data, which outside the CMZ exist only for targeted fields. Their absence from existing catalogues is therefore at most a weak constraint.
* **In the central kiloparsec** (R &lt; 0.5 kpc, {nk[0]:.0f}&ndash;{nk[1]:.0f} times M<sub>A</sub>): {nk[0]:.0f}&ndash;{nk[1]:.0f} at any time and one event per {yr(rk[1])}&ndash;{yr(rk[0])} yr for old progenitors; for young ones the CMZ holds most of the star formation inside 0.5 kpc, so about one at a time, as in the ACES field.
* **Against known mergers.** For old progenitors, {rg_old[0]:.2f}&ndash;{rg_old[1]:.1f} per year equals or exceeds the rate of all mergers at or above the luminosity of V1309 Sco (0.13/yr) and of all common-envelope events (0.1/yr; table below).
  MUBLO-like outcomes would then have to be most such events, or the ACES detection is an upward fluctuation (for an expectation of {pois_lo:.2f}, the chance of one or more is {100 * (1 - np.exp(-pois_lo)):.0f}%).
  For young progenitors the required {rg_yng[0]:.3f}&ndash;{rg_yng[1]:.2f} per year is about the rate of V838 Mon-like events (0.03/yr).
  Either way the dust is the difficulty: the Galactic red-nova remnants have 1.3 &times; 10<sup>&minus;6</sup>&ndash;1.2 &times; 10<sup>&minus;2</sup> M<sub>&odot;</sub> of dust (the most, CK Vul and OGLE-2002-BLG-360, about 10<sup>&minus;2</sup>; Table 1 of the red-nova review arXiv:2605.17005), {mdust / 1.2e-2:.0f}&ndash;{sci(mdust / 1.3e-6, 0)} times less than MUBLO's {mdust:.2f} M<sub>&odot;</sub>, so none of the known events resembles MUBLO in this respect.
  The known sample is optically selected and about 20% complete (Kochanek et al. 2014), and 30&ndash;50% of coalescences of solar-mass stars are predicted to be dusty and infrared-luminous, with extended low-mass giants fully obscured (MacLeod et al. 2022), so events that make much dust are the ones most likely to be missing from it.
  No new Galactic red nova has been found since 2008 (arXiv:2605.17005), so the optical rates themselves are uncertain by a factor of a few.

Expected number of MUBLOs in the ACES field at any time if every event of a class produced one (N = rate &times; CMZ share &times; t<sub>vis</sub>), and the probability of finding at least one:
""")
    out += table(["class (11f)", "Galactic rate (yr<sup>&minus;1</sup>)", "source (approx.)", "scaled to the ACES field by", "N in ACES", "P(&ge; 1) (%)"], crow)
    lm, ce = nm["low-mass stellar merger (V1309 Sco class)"], nm["common-envelope ejection, all donors (low-mass subgiant donors are part of it)"]
    wd, ns = nm["WD + WD merger"], nm["NS or BH + WD merger"]
    out += md(f"""
* **The rates separate the classes less than the luminosity and composition do.** Low-mass mergers (N = {f2(lm[0])}&ndash;{f2(lm[1])}) and planet engulfments are frequent enough, but the known events eject 10&ndash;100 times too little mass, and engulfments far less (11f).
  Common-envelope ejection, whose low-mass subgiant-donor branch is the best H-rich match in 11f, gives N = {f2(ce[0])}&ndash;{f2(ce[1])} if every event of all donor types made a MUBLO, so the subgiant branch alone would need the detection to be an upward fluctuation by a factor of a few or more.
  V838 Mon-class mergers are frequent enough for young progenitors, but 11f excludes their remnants on luminosity.
  WD + WD mergers ({f2(wd[0])}&ndash;{f2(wd[1])}) are about frequent enough if most of them did, but 11f excludes their remnants at this age on luminosity and finds their ejecta 10&ndash;100 times too small and too fast.
* **The rate adds a constraint against a neutron-star or black-hole remnant**: N = {sci(ns[0])}&ndash;{sci(ns[1])}, a {100 * ns[0]:.2f}&ndash;{100 * ns[1]:.2f}% chance, unless such mergers are much more frequent near Sgr A&#42; than in the Galaxy at large.
  MUBLO is 12 pc in projection from Sgr A&#42;, a few effective radii of the nuclear star cluster; the stellar density there is like that of GC half-mass regions, but the velocity dispersion of ~100 km/s is about ten times higher, which suppresses collisions (approx.).
* **The JWST F480M search** (dip_search report) found three weaker candidate holes, none with 3 mm continuum above 2.1&sigma;. Whether any is a MUBLO whose millimetre emission has faded is not established, so they are not counted here. The two that lie inside the ACES line mosaics have no broad SO line (11h).

<h4>Globular clusters: reddening data and far-infrared limits would show about one MUBLO-like cloud at the CMZ rate per unit mass (three with the nominal far-infrared assumptions); none is established</h4>

* **Only processed material can make this much dust.** With all metals condensed at a dust-to-metal ratio of {R['dust_to_metal']}, {mdust:.2f} M<sub>&odot;</sub> of dust needs {f2(mej_sun)} M<sub>&odot;</sub> of solar-composition ejecta, and {f2(mej_gc[0])}&ndash;{f2(mej_gc[1])} M<sub>&odot;</sub> at GC metallicities (Z = {sci(R['z_gc'][0], 0)}&ndash;{sci(R['z_gc'][1], 0)}).
  In any population the dust must therefore come from nuclear-processed matter (white-dwarf or stellar-core C, O, Si), as the gas-to-dust ratio of 1&ndash;10 already implies (sections 5 and 10). In a GC, where stars are &le; 0.85 M<sub>&odot;</sub>, only events involving a white dwarf or an evolved core can make it.
  That makes the GC comparison a test of the old, processed-material reading specifically, and it does not depend on cluster metallicity.
* **How long a hole lasts.** The mean optical depth over the projected cloud is &tau;<sub>V</sub> = &kappa;<sub>V</sub> M<sub>d</sub>/(&pi;R&sup2;), with &kappa;<sub>V</sub> = {sci(R['kappa_v'][0], 0)}&ndash;{sci(R['kappa_v'][1], 0)} cm&sup2; per gram of dust (coagulated micron-sized grains to diffuse-ISM grains).
  For MUBLO's dust mass at {R['v_ej'][0]:.0f}&ndash;{R['v_ej'][1]:.0f} km/s, A<sub>V</sub> &ge; 1 lasts until R = {r1[0]:.2f}&ndash;{r1[1]:.2f} pc, i.e. {sci(t1[0])}&ndash;{sci(t1[1])} yr.
  A patch of &delta;A<sub>F814W</sub> &ge; {R['dA_I']} mag (more than 3 times the largest cluster-wide differential-reddening dispersion of the HST maps, 0.003&ndash;0.03 mag; Legnardi et al. 2023) lasts until R = {ri[0]:.1f}&ndash;{ri[1]:.1f} pc, i.e. {sci(ti[0])}&ndash;{sci(ti[1])} yr.
  At 5&ndash;10 kpc that patch is {ang(ri[0], 10):.0f}&Prime;&ndash;{ang(ri[1], 5) / 60:.1f}&prime; across, inside the HST fields and comparable to a cluster core. Such a hole lasts {f2(ti[0] / tv[1])}&ndash;{f2(ti[1] / tv[0])} times longer than MUBLO stays visible in ACES.
* **A hole is excluded over {m7(V2['m_eff'] + V0['m_eff'])} &times; 10<sup>7</sup> M<sub>&odot;</sub> of cluster stars, a quarter to a half of the {sci(gmap)} M<sub>&odot;</sub> ({R['f_gc_map']:.0%} of the system) that the first version of this section assumed.**
  `gc_hole_test.py` (notes in `GC_HOLE_TEST.md`) searches the star-level reddening data of {G['n_searched']} clusters ({sci(G['mass_searched'])} M<sub>&odot;</sub>, {G['mass_searched'] / R['m_gc']:.0%} of the system mass) for a patch with a mean excess &delta;A<sub>F814W</sub> &ge; {R['dA_I']} mag in an aperture matched to the cloud radius (3&ndash;384&Prime;), measured against an annulus at 1.5&ndash;3 radii.
  The data are the HST photometry of the HUGS survey (main-sequence colour offsets from a ridge line) and the per-star values of Pancino et al. (2024). Injected patches are recovered at {inj['ratio_median']:.2f} (HUGS) and {inj['pancino_ratio_median']:.2f} (Pancino) of their amplitude in the median, {min(inj['ratio_min'], inj['pancino_ratio_min']):.2f}&ndash;{max(inj['ratio_max'], inj['pancino_ratio_max']):.2f} over the clusters, and that factor is applied.
  For {G['legnardi_validation']['n']} clusters the binned offsets correlate at {G['legnardi_validation']['corr12_median_hiDR']:.2f}&ndash;{G['legnardi_validation']['corr36_median_hiDR']:.2f} with the star-level values of Legnardi et al. (2023), with an amplitude about 25% larger here.
  The stellar mass at positions where such a patch is excluded at 2&sigma;, averaged over the life of the hole, is {m7(V0['m_eff'])} &times; 10<sup>7</sup> M<sub>&odot;</sub> if all stars in the aperture lie behind the cloud (case V0).
  It is {m7(V2['m_eff'])} &times; 10<sup>7</sup> M<sub>&odot;</sub> if the cloud is born among the stars, so that on average half of them are in front of it, and if stars reddened out of the colour selection are lost (case V2).
  Both are below the searched mass because the HST field covers only part of the nearby clusters, because in distant clusters and early in its life the cloud is smaller than an aperture that holds 20 stars, because late in its life it approaches the field size, and because cluster cores carry a crowding-dependent colour offset in this reduction (median +0.05 mag) that is left in.
* **Reddening data alone: N = {nr(V2)} to {nr(V0)}.** N = (M/M<sub>A</sub>) t<sub>hole</sub>/t<sub>vis</sub> is the number of holes expected at any time if MUBLO-like events had the same rate per unit stellar mass in GCs as in the ACES field. The first value is for case V2 and the second for V0; the ranges cover &kappa;<sub>V</sub>, the speed and t<sub>vis</sub>, with a further factor {R['m_aces_fac']:.0f} from M<sub>A</sub>.
  Finding no hole has a probability of {p0(V2):.0f}% and {p0(V0):.0f}% at the central inputs, so the reddening data would show nothing about half the time or more even at the CMZ rate. That probability reaches 5% for a GC rate per unit mass {nr(V2, RF)} and {nr(V0, RF)} times the CMZ one.
* **Patches that are not excluded.** {chug['n']} compact (3&ndash;8&Prime;) excesses of 0.10&ndash;0.15 mag in {chug['n_clusters']} HUGS clusters lie next to bright stars: in {chug['n_frac_le_0p25']} of them the brightest neighbour is brighter than at 75% of random positions, which points to contaminated photometry. The images were not inspected.
  The Pancino data show spatially coherent excesses of 0.10&ndash;0.17 mag at 12&ndash;48&Prime; (0.3&ndash;1.3 pc) in NGC 6712, NGC 6838, NGC 3201 and the outskirts of &omega; Cen; all four lie behind patchy foreground dust (E(B&minus;V) = 0.12&ndash;0.45).
  None of these requires intracluster dust and none is ruled out as such. Each removes its position from the hole-free mass above, so N does not depend on how they are read.
  Two old claims of intracluster dust of MUBLO-like mass, 0.1 M<sub>&odot;</sub> in NGC 362 (Mendez et al. 1989) and 0.45 M<sub>&odot;</sub> in NGC 6624 (Forte et al. 1992), are known to me only as quoted by Pancino et al. (2024), who call them crude estimates. NGC 362 has a 70 &mu;m limit of 6.3 &times; 10<sup>&minus;5</sup> M<sub>&odot;</sub> for 70 K dust (Barmby et al. 2009).
  In heavily reddened bulge clusters intracluster dust cannot be separated from foreground structure: Terzan 6 has reddening that is patchy on scales of a few arcseconds, with a strongly reddened blob in the south-east, over &delta;E(B&minus;V) = &minus;0.4 to +0.4 mag (arXiv:2502.12247), and nothing identifies such a patch as intracluster.
* **Far-infrared limits cover {GF['n_clusters']} clusters with {sci(GF['mass'])} M<sub>&odot;</sub> and carry most of the constraint.** Spitzer at 70 &mu;m (Barmby et al. 2009, 8 clusters) and AKARI at 90 &mu;m (Matsunaga et al. 2008, 12 clusters) give 3&sigma; dust-mass limits of {sci(GF['mlim_70K_range'][0])}&ndash;{sci(GF['mlim_70K_range'][1])} M<sub>&odot;</sub> for 70 K dust and {sci(GF['mlim_35K_range'][0])}&ndash;{sci(GF['mlim_35K_range'][1])} M<sub>&odot;</sub> for 35 K.
  MUBLO's dust mass is {r2(GF['ratio_35K_range'][0])}&ndash;{r2(GF['ratio_35K_range'][1])} times the 35 K limits and {f2(mdust / 9e-4)} times the 9 &times; 10<sup>&minus;4</sup> M<sub>&odot;</sub> detected in the core of M15 (Boyer et al. 2006). At 10 kpc it would give {s70['20K']:.2f}, {s70['35K']:.0f} and {s70['70K']:.0f} Jy at 70 &mu;m for 20, 35 and 70 K.
  Such a cloud stays above the limits while its dust is warmer than {GF['tmin_K_range'][0]:.0f}&ndash;{GF['tmin_K_range'][1]:.0f} K. Cluster starlight keeps optically thin dust at about {GF['T_at_rhl_range'][0]:.0f}&ndash;{GF['T_at_rhl_range'][1]:.0f} K at the half-light radius (an estimate from the cluster luminosities (approx.); the dust in M15 is at 70 K), so the cloud is lost when it leaves the mapped field, {sci(fir_t[0], 0)}&ndash;{sci(fir_t[1], 0)} yr after the event.
  Taken at face value the limits give N = {nr(GF)} at the CMZ rate (the nominal version). The conservative version requires ten times the limiting flux and uses half the field radius, to allow for the aperture-minus-annulus photometry and for filtering of extended emission; it gives N = {nr(GF, 'N_conservative')}.
  The conservative version is adopted in what follows and the nominal one is given beside it, because the assumptions behind the nominal one are untested:
  the dust temperature and the recovery of extended emission were not checked against the reductions in the papers, and dust survival over 10<sup>5</sup> yr is assumed. IRAS searches of larger cluster samples (Knapp et al. 1995 (approx.; not read)) were not used.
* **Combined: N = {nr(cc)} with the conservative far-infrared version, which is adopted, and {nr(cn)} with the nominal one.** Each cluster contributes the larger of its reddening term (case V2) and its far-infrared term, because the two phases overlap in time.
  Finding no cloud then has a probability of {p0(cc):.0f}% and {p0(cn):.0f}% at the central inputs, and the 95% upper limit on the GC rate per unit mass is {nr(cc, RF)} and {nr(cn, RF)} times the CMZ rate.
  The first version of this section gave N &asymp; {n_gc_mid:.1f} and a limit of {lo3(n_gc_mid):.1f} times from the assumed hole-free mass. The measured total is similar, with less mass from the reddening data and more from the far-infrared.
* **The events that can make the dust are rarer in GCs than the CMZ rate.** Core collisions of all kinds total about {sci(R['gc_coll'][0], 0)}&ndash;{sci(R['gc_coll'][1], 0)} per year for the whole system (my estimate from the catalogue core densities with gravitational focusing, uncertain by a factor of ~3).
  That is {sci(gpm[0])}&ndash;{sci(gpm[1])} yr<sup>&minus;1</sup> M<sub>&odot;</sub><sup>&minus;1</sup>, at or below the CMZ value ({sci(pm[0])}&ndash;{sci(pm[1])}), and almost all of these collisions involve main-sequence stars, which cannot make the dust.
  For comparison, the 10&ndash;100 collisional blue stragglers with ~1 Gyr lifetimes expected in the highest-rate clusters (Davies et al. 2004) correspond to {sci(bss[0], 0)}&ndash;{sci(bss[1], 0)} collisions per year in each.
  Dynamical WD + WD mergers and WD + main-sequence collisions in GCs, about 10 and 100 Gpc<sup>&minus;3</sup> yr<sup>&minus;1</sup> locally (Kremer et al. 2021), are {sci(R['gc_wd'][0])}&ndash;{sci(R['gc_wd'][1])} per year per Milky Way equivalent (approx.), which gives N = {f2(n_wd[0])}&ndash;{f2(n_wd[1])} even if every one made MUBLO's dust.
* **Result.** At 95%, GCs limit the rate per unit mass of MUBLO-like events to below {cc[RF + '_mid']:.1f} times the CMZ rate in the conservative case ({cc[RF][0]:.2f}&ndash;{cc[RF][1]:.1f} over the input ranges) and to below {cn[RF + '_mid']:.1f} times in the nominal one ({cn[RF][0]:.2f}&ndash;{cn[RF][1]:.1f}).
  The conservative limit leaves room for a GC rate per unit mass equal to the CMZ one, which the single ACES detection measures, and for one up to {cc[RF + '_mid']:.1f} times higher; the nominal limit sits at the CMZ rate.
  Most of the weight is on the far-infrared limits; the reddening data alone allow {V0[RF + '_mid']:.0f}&ndash;{V2[RF + '_mid']:.0f} times the CMZ rate. Nothing suggests an enhancement for white-dwarf-driven events.
  The limitation is the size of the system ({sci(R['m_gc'])} M<sub>&odot;</sub>, {R['m_gc'] / R['m_aces']:.2f} of M<sub>A</sub>) and, for the reddening data, the fraction of it in which a hole would be recognised.
* **M31 offers no comparable test with existing data.** At 780 kpc the cloud is {M31['diam_thr_arcsec'][0]:.1f}&ndash;{M31['diam_thr_arcsec'][1]:.1f}&Prime; across at the threshold and dims the integrated light of its cluster by at most 0.04 mag.
  It would have S(337 GHz) &asymp; {M31['S337_uJy']['15K']:.0f} &mu;Jy at 15 K ({M31['S337_uJy']['25K']:.0f}&ndash;{M31['S337_uJy']['50K']:.0f} &mu;Jy at 25&ndash;50 K) and {M31['S160um_mJy']['25K']:.1f}&ndash;{M31['S160um_mJy']['50K']:.0f} mJy at 160 &mu;m, one to three orders of magnitude below the Herschel and Spitzer maps of M31 (approx.).
  The M31 system (~10<sup>8</sup> M<sub>&odot;</sub> (approx.)) would hold {M31['N_av1'][0]:.1f}&ndash;{M31['N_av1'][1]:.0f} clouds with A<sub>V</sub> &ge; 1 at the CMZ rate. Only that optically thick phase, in blue HST images of the most massive clusters, reaches 4&ndash;10 times the stochastic fluctuations of the cluster light, and the expected yield of such a search is below about 1&ndash;2 objects.
""")
    out += fig(os.path.join(FIG, "gc_hole_exclusion.png"),
               "Globular-cluster test. Left: cumulative stellar mass of the searched clusters (grey) and the part of it in which a hole with "
               "&delta;A<sub>F814W</sub> &ge; 0.1 mag is excluded, averaged over the life of the hole, for three cases: V0 (all stars behind the cloud), "
               "V1 (as V0, with stars reddened out of the colour selection lost) and V2 (as V1, with the cloud among the stars); bands show the range of "
               "&kappa;<sub>V</sub>. Right: expected number of clouds if the GC rate per unit stellar mass equals the CMZ rate; bars show the range of the "
               "model inputs, dots the geometric mean of the ends, and the dashed line the N at which finding none has a probability of 5%.")
    info = dict(rg_old=rg_old, rg_yng=rg_yng, n_gc_mid=n_gc_mid, n_gc=n_gc, fac_mid=lo3(n_gc_mid), fac=(lo3(n_gc[1]), lo3(n_gc[0])),
                dust_x=(mdust / 1.2e-2, mdust / 1.3e-6),
                gc=dict(n=(cc['N_mid'], cn['N_mid']), nrange=(cc['N'][0], cn['N'][1]), p0=(p0(cc), p0(cn)), rf=(cn[RF + '_mid'], cc[RF + '_mid']),
                        rfrange=(cn[RF][0], cc[RF][1]), opt=(V2['N_mid'], V0['N_mid']), p0opt=(p0(V0), p0(V2)), meff=m7(V2['m_eff'] + V0['m_eff']),
                        n_searched=G['n_searched'], f_searched=G['mass_searched'] / R['m_gc'], fir_n=GF['n_clusters'], fir_mass=GF['mass'],
                        assumed=gmap, m31=(M31['N_av1'][0], M31['N_av1'][1])))
    bl_html, info["blind"] = blind_section(th0, fac, (pois_lo, pois_hi))
    return out + bl_html, info


def luminosity_section():
    """Section 11: luminosity budget (luminosity_budget.py) and the merger variants it allows."""
    lb = json.load(open(os.path.join(DM, "luminosity_budget.json")))
    ob, bd, sc = lb["obs"], lb["bounds"], lb["scan"]
    cf = Table.read(os.path.join(config.WORKROOT, "dust_sed", "carbon", "carbon_dust_fits.ecsv"))
    sedL = {(r["sed"], r["model"]): r for r in lb["sed"]}

    def heat(kind, lum):
        """Dust luminosity above the floor for a nominal L (log interpolation along the scan)."""
        if lum is None:
            return None
        rows = sc[kind]
        x = np.log(np.maximum([r["L"] for r in rows], 0.03))
        y = np.log(np.maximum([r["L_heat"] for r in rows], 1e-3))
        return float(np.exp(np.interp(np.log(max(lum, 0.03)), x, y)))
    f = lambda v: "&ndash;" if v is None else ("%.2g" % v)
    ok = {k: [r for r in sc[k] if r["dchi2"] <= bd[k]["profile_thr"]] for k in sc}
    heat_lo = min(min(r["L_heat"] for r in ok[k]) for k in ok)
    heat_hi = max(max(r["L_heat"] for r in ok[k]) for k in ok)
    cc_ok = [r["compact_ratio"] for k in ok for r in ok[k]]
    sl = {k: (heat(k, bd[k]["so87_21_upper"])) for k in sc}
    dl = {k: (heat(k, bd[k]["dT_upper"])) for k in sc}
    sedrows = []
    for k, m in enumerate(SED_MODELS):
        r, c = sedL[("total", m)], cf[(cf["sed"] == "total") & (cf["model"] == m)][0]
        flag = "&Dagger;" if m == "aC-Z96 grown" else ""
        sedrows.append(['%s (<a href="#fig-sed_model_fits">%s</a>)' % (m, "abcdefg"[k]), "%.2f" % c["beta_888_3233"], "%.1f%s" % (r["T"], flag), "%.2g" % r["M"], "%.2g" % r["L"], chi2_cell(c["chi2"]),
                        "%.1f" % r["T_floor"], chi2_cell(c["chi2_floor"]), "%.2g" % r["L_floor"]])
    tot = {m: cf[(cf["sed"] == "total") & (cf["model"] == m)][0] for m in SED_MODELS}
    totL = {m: sedL[("total", m)] for m in SED_MODELS}
    sig = lambda c: stats.norm.isf(stats.chi2.sf(c, 1) / 2)
    nogr = [m for m in SED_MODELS if m != "aC-Z96 grown"]
    rz = Table.read(os.path.join(config.WORKROOT, "dust_sed", "carbon", "resolved_fits.ecsv"))
    rz = {r["model"]: r for r in rz}
    rz_oth = [rz[m] for m in nogr]
    rfr = Table.read(os.path.join(config.WORKROOT, "dust_sed", "carbon", "resolved_fit_radial.ecsv"))
    grr = rfr[rfr["model"] == "aC-Z96 grown"]
    corg = cf[(cf["sed"] == "core") & (cf["model"] == "aC-Z96 grown")][0]
    smf = Table.read(os.path.join(config.WORKROOT, "dust_sed", "carbon", "sed_model_fits.ecsv"))
    gsm = smf[smf["model"] == "aC-Z96 grown"][0]
    import carbon_dust_sed as cds
    kap_, _ = cds.build_opacities()
    rj97 = {m: (641. / 337.) ** (2 + cds.beta_between(kap_[m], 467., 888.)) for m in SED_MODELS}
    ccol = Table.read(os.path.join(DM, "compact_colour.ecsv"))
    ccol = np.asarray(ccol[(ccol["band"] == "B9") & ~ccol["free_size"]]["flux_mjy"] / ccol[(ccol["band"] == "B7") & ~ccol["free_size"]]["flux_mjy"])
    pfree = {m: stats.chi2.sf(tot[m]["chi2"], 1) for m in SED_MODELS}
    stL = lb["structure_L"]
    t2 = Table.read(os.path.join(config.WORKROOT, "dust_sed", "carbon", "two_component_sed.ecsv"))
    t2 = t2[t2["ok"]]
    t2p, t2f = t2[~t2["free_size"]], t2[t2["free_size"]]
    t2hot = t2f[t2f["L_w"] > 50]
    refL = [r["L_dust"] for k in ok for r in ok[k]]
    scanrows = []
    for k in ("blackbody", "envelope"):
        for r in sc[k]:
            if r["L"] in (0.0, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0):
                scanrows.append([k if r["L"] > 0 else "no central source", "%g" % r["L"], "%.1f" % r["chi2"], "%.1f" % r["t_ext"], "%.1f" % r["T500"], "%.2g" % r["L_heat"],
                                 "%.2f" % r["compact_ratio"], "%.2f" % r["ring_ratio"], "%+.2f" % r["dT"], "%.3f" % (r["so87_21"] * lb["targets"]["so87_21_obs"] / sc[k][0]["so87_21"])])
    scanrows = [scanrows[0]] + [r for r in scanrows if r[0] != "no central source"]
    ph, wm = lb["photosphere"], lb["warm"]
    f48 = {float(k): v for k, v in lb["f480m"].items()}
    f48in = lb["f480m_inputs"]
    akfg = f48in["AK_FG"]
    G, Ms, Rs, Ls, yr = 6.674e-8, 1.989e33, 6.957e10, 3.828e33, 3.156e7
    mdot = lambda L, M, R: L * Ls * R / (G * M * Ms) / Ms * yr
    rtb = rt_summary()
    out = "<h2>11. Luminosity budget: the central source is fainter than about 10 L<sub>&odot;</sub>; central heating of a few L<sub>&odot;</sub> improves the dust fit</h2>" + md(f"""
This section collects every constraint on the luminosity: the power radiated by the whole dust structure, the heating of the dust from the centre (forward-modelled on the section 2 structure),
the excitation of the high-J lines, and the light that would escape directly. `luminosity_budget.py` computes all of it; outputs are in `work/density_models/luminosity_budget.json`.
The radiative transfer of a star inside the fitted 3D structure is in 11e. Literature values for progenitor classes in 11f, and for the event rates in 11g, are approximate and marked as such.

| route | what it measures | bound on the central L | depends on |
|---|---|---|---|
| total dust emission (11a) | everything the dust re-radiates | &le; 9&ndash;19 L<sub>&odot;</sub> (&le; 40 if the dust is isothermal at &ge; 15 K; more if the compact source is warmer than ~40 K, 7a two-temperature fits) | the central light being absorbed inside ~1&Prime; (A<sub>K</sub> = 13&ndash;200 mag to the centre); opacity |
| radial dust colours (11b) | how much warmer the centre is than the shell | preferred {heat_lo:.0f}&ndash;{heat_hi:.0f} L<sub>&odot;</sub>; &le; {heat_hi:.0f} L<sub>&odot;</sub> at 2&sigma; | 1D spherical structure, uniform OH94 opacity, the colour gradient being due to heating |
| 0.25&Prime; ring temperatures (11b) | T(centre) &minus; T(ring) | &le; {min(dl.values()):.0f}&ndash;{max(dl.values()):.0f} L<sub>&odot;</sub> (2&sigma;) | as above |
| SO 8<sub>8</sub>&ndash;7<sub>7</sub> / 2<sub>2</sub>&ndash;1<sub>1</sub> (11c) | gas excitation | &le; {min(sl.values()):.1f}&ndash;{max(sl.values()):.1f} L<sub>&odot;</sub> (2&sigma;), an optimistic limit | LTE, gas as warm as the dust, SO following the dust |
| SO 11&ndash;11, CS 13&ndash;12 limits (11c) | gas at E<sub>u</sub> = 150&ndash;210 K | none below 300 L<sub>&odot;</sub> | &ndash; |
| escaping starlight (11d) | F212N, through foreground extinction only | &lt; {ph['3000.0']:.1f} / {ph['5000.0']:.1f} / {ph['10000.0']:.0f} L<sub>&odot;</sub> for 3000 / 5000 / 10<sup>4</sup> K | a gap in the dust toward us |
| F480M counterpart (11d) | a photosphere that produces the 4.8 &micro;m source without an F212N detection | **lower bound** &ge; {f48[2000.0]['L_min']:.1f} / {f48[3000.0]['L_min']:.1f} / {f48[4000.0]['L_min']:.0f} L<sub>&odot;</sub> for 2000 / 3000 / 4000 K; &ge; {f48[5000.0]['L_min']:.0f} L<sub>&odot;</sub> (above the dust budget) at 5000 K | the counterpart being the central source, seen through A<sub>Ks</sub> &asymp; {f48[2000.0]['ak_min']:.0f}&ndash;{f48[2000.0]['ak_max_20']:.0f} mag |
| radiative transfer in 10 geometries (11e) | a star inside the fitted 3D structure: dust maps, &Delta;T, SO, compact colour, IR SED, F480M/F212N | dust maps &le; {rtb['prof']} L<sub>&odot;</sub> in the geometries that fit; lowest bound {rtb['lmax']} L<sub>&odot;</sub> (&Delta;T or SO) | PSL2 shape held except core radius and interior slope; 3000 K star; SO as in 11c |
| X-rays (section 10) | 3&ndash;8 keV | &lt; 1.6&times;10<sup>34</sup> erg/s = 4 L<sub>&odot;</sub>, absorption-corrected | a hard X-ray spectrum |

**Answer.** The firm ceiling is energetic: the central source cannot be brighter than the whole dust structure, about 10&ndash;20 L<sub>&odot;</sub>, unless most of its light escapes, and escaping light would have to be cooler than about 5000 K to stay below the F212N limit.
Within that, the radial dust colours prefer a central source of {heat_lo:.0f}&ndash;{heat_hi:.0f} L<sub>&odot;</sub> over none (&Delta;&chi;&sup2; &asymp; {bd['envelope']['profile_chi2_L0'] - bd['envelope']['profile_chi2_min']:.0f} for 54 dof), and the SO excitation, taken at face value, allows only &le; 1&ndash;1.5 L<sub>&odot;</sub>.
The two disagree by a factor of a few. Each rests on assumptions that would move it in the direction of the other (11c), so the 1D working range is about 1&ndash;8 L<sub>&odot;</sub>, with &le; 10 L<sub>&odot;</sub> as the bound.
Radiative transfer through the fitted 3D structure (11e) narrows this. In every geometry tried, the dust maps, &Delta;T and SO each limit the star to a few L<sub>&odot;</sub>: the maps to &le; {rtb['prof']} L<sub>&odot;</sub> where they fit, and the lowest of the bounds is {rtb['lmax']} L<sub>&odot;</sub>.
The maps prefer L of about 1&ndash;3 L<sub>&odot;</sub> over none.
A source of zero luminosity is not excluded if the colour gradient has another cause (11b).
If the F480M counterpart is the central source, it gives the only lower bound: &ge; {f48[2000.0]['L_min']:.1f} L<sub>&odot;</sub> for a 2000 K photosphere and &ge; {f48[3000.0]['L_min']:.1f} L<sub>&odot;</sub> at 3000 K,
which overlaps the range the dust colours prefer. It then has to be seen through A<sub>Ks</sub> &asymp; {f48[2000.0]['ak_min']:.0f}&ndash;{f48[2000.0]['ak_max_20']:.0f} mag in total, much less than the 13&ndash;200 mag through the dust to the centre (11d).
In the radiative transfer that requires a narrow cavity or a one-sided cavity open toward us and L &asymp; 1&ndash;3 L<sub>&odot;</sub>, at the edge of the &Delta;T and SO limits (11e).
""")
    out += "<h3>11a. The whole dust structure radiates about 10&ndash;20 L<sub>&odot;</sub></h3>" + md(f"""
L<sub>dust</sub> = 4&pi;M &int;&kappa;<sub>&nu;</sub>B<sub>&nu;</sub>(T) d&nu; (20 &micro;m&ndash;5 mm) for the one-component fits of the integrated SED in section 7a (T and M from the [SED-fit table](#tab-sed-fits); SEDs and models in the [7a figure](#fig-MUBLO_dust_carbon_vs_silicate)),
and the ray-by-ray emission of the section 2 structure with its optical depth carried. &Dagger;: best fit on the 24 &micro;m ceiling, not a measured temperature (7a).
Each row is one panel of the figure below; a luminosity is only as good as the fit it comes from. {FIT_LEGEND}
""") + verdict_cells(table(['<a href="#tab-sed-fits">opacity (total SED, 7a)</a> (panel)', "&beta;(93&ndash;338)", "T (K)", "M<sub>dust</sub> (M<sub>&odot;</sub>)", "L (L<sub>&odot;</sub>)",
                            "&chi;&sup2; (1 dof)", "isothermal test: T (K)", "&chi;&sup2;", "L, isothermal test"], sedrows)) + fig(
        os.path.join(FIG, "sed_model_fits.png"),
        "Every one-temperature fit of the integrated SED in the tables of 7a and 11a (plot_sed_model_fits.py). Panels (a)&ndash;(g), one per opacity: top, data (black), Spitzer/Herschel ceilings (grey triangles), "
        "best free-T fit (blue) and the isothermal test, the best fit with T at least the Band 9 peak brightness temperature (orange dashed), with &chi;&sup2;, p and L; middle, residuals (data &minus; model)/&sigma; for both fits, &plusmn;2&sigma; band shaded; "
        "bottom, the &chi;&sup2; profile against T (minimised over mass), with the 2&sigma; and 3&sigma; levels for 1 dof, the region below the Band 9 peak brightness temperature shaded (excluded only if the dust is isothermal), and the dotted curve the profile without the ceilings. "
        "Panel (h): the 93&ndash;338 GHz slope of each fit against the data (vertical band, 1&sigma; and 2&sigma;); the black tick is the steepest slope that opacity can give at any temperature (2 + &beta;). "
        "Grown carbon (g) is the only opacity whose tick lies left of the data band, which is why its &chi;&sup2; profile has no minimum.") + md(f"""
* Section 2 structure (pl+shell+core): {stL['12.0']['L']:.1f} L<sub>&odot;</sub> at 12 K ({stL['12.0']['M']:.2f} M<sub>&odot;</sub> of dust) and {stL['15.0']['L']:.1f} L<sub>&odot;</sub> at 15 K ({stL['15.0']['M']:.2f} M<sub>&odot;</sub>). The heated refits of 11b that fit the profiles radiate {min(refL):.1f}&ndash;{max(refL):.1f} L<sub>&odot;</sub>.
* **Which fits survive.** With T free, the six opacities other than grown carbon fit at p &ge; {min(pfree[m] for m in nogr):.2f} and give {min(totL[m]['L'] for m in nogr):.1f}&ndash;{max(totL[m]['L'] for m in nogr):.0f} L<sub>&odot;</sub>; the best two are CDE carbon (p = {stats.chi2.sf(tot['aC-Z96 CDE']['chi2'], 1):.2f}, {totL['aC-Z96 CDE']['L']:.0f} L<sub>&odot;</sub>) and OH94 (p = {stats.chi2.sf(tot['OH94 mrn6']['chi2'], 1):.2f}, {totL['OH94 mrn6']['L']:.0f} L<sub>&odot;</sub>).
  All of them put T below the {cds.peak_brightness()['B9 TM1']['tb']:.1f} K Band 9 peak brightness temperature, which bounds the fitted T only if the dust is isothermal (7a).
  In that isothermal test only CDE carbon still fits (&chi;&sup2; = {tot['aC-Z96 CDE']['chi2_floor']:.1f}, {totL['aC-Z96 CDE']['L_floor']:.0f} L<sub>&odot;</sub>);
  grown silicate ({totL['astrosil grown']['L_floor']:.0f} L<sub>&odot;</sub>) is {sig(tot['astrosil grown']['chi2_floor']):.1f}&sigma; off, OH94 ({totL['OH94 mrn6']['L_floor']:.0f} L<sub>&odot;</sub>) {sig(tot['OH94 mrn6']['chi2_floor']):.1f}&sigma;, and the three DHS opacities more than 7&sigma;.
  The dust is not isothermal (7c), so the free-T values are the relevant ones and the isothermal fits give the upper end: the one-temperature luminosity is {min(totL[m]['L'] for m in nogr):.0f}&ndash;{max(totL[m]['L'] for m in nogr):.0f} L<sub>&odot;</sub> with T free
  and up to {totL['aC-Z96 CDE']['L_floor']:.0f} L<sub>&odot;</sub> if isothermal. The radiative-transfer structure, which carries a temperature gradient and fits the resolved profiles, gives the lower end.
* **Two-temperature fits (7a; minimal weight).** A warm compact component on the cold bulk adds L<sub>w</sub> = {t2p['L_w'].min():.1f}&ndash;{t2p['L_w'].max():.0f} L<sub>&odot;</sub> in the point-model variants (total {t2p['L_tot'].min():.0f}&ndash;{t2p['L_tot'].max():.0f} L<sub>&odot;</sub>), within the one-temperature range.
  The free-size variants, which give the compact source more flux, allow L<sub>w</sub> = {t2f['L_w'].min():.0f}&ndash;{t2f['L_w'].max():.0f} L<sub>&odot;</sub> (median {np.median(t2f['L_w']):.0f}); the values above 50 L<sub>&odot;</sub> come from T<sub>w</sub> = {t2hot['T_w'].min():.0f}&ndash;{t2hot['T_w'].max():.0f} K,
  where the B9/B7 ratio is close to the Rayleigh&ndash;Jeans limit and T<sub>w</sub> is poorly defined. The far-IR ceilings do not exclude them. The dust-emission bound therefore assumes the compact source is not much warmer than about 40 K;
  the heating routes below (11b, 11c) do not depend on that assumption and bound the central source independently.
* **Grown carbon (panel g) does not fit the dust. The integrated SED disfavours it at about 2&ndash;3&sigma;, and the resolved data exclude it in the bright inner emission.**
  Its integrated fit has &chi;&sup2; = {tot['aC-Z96 grown']['chi2']:.1f} for 1 dof (p = {pfree['aC-Z96 grown']:.3f}, {sig(tot['aC-Z96 grown']['chi2']):.1f}&sigma;), worse than every other opacity with T free, but by itself only a 2&ndash;3&sigma; rejection.
  It ranks second in the isothermal-test column only because its fit already lies above the Band 9 peak brightness temperature, so the test costs it nothing while it raises the others' &chi;&sup2; by {min(tot[m]['chi2_floor'] - tot[m]['chi2'] for m in nogr):.1f}&ndash;{max(tot[m]['chi2_floor'] - tot[m]['chi2'] for m in nogr):.0f}.
  Its &chi;&sup2; is set by a boundary, not a minimum: the 93&ndash;338 GHz slope can be at most {gsm['rj_slope_93_338']:.2f} (&beta; = {tot['aC-Z96 grown']['beta_888_3233']:.2f}, T &rarr; &infin;), below the measured slope, so &chi;&sup2; falls as T rises
  until the 24 &micro;m ceiling stops it at {tot['aC-Z96 grown']['T']:.0f} K. The residual pattern ({gsm['free_res_B3']:+.1f}, {gsm['free_res_B7']:+.1f}, {gsm['free_res_B9']:+.1f}&sigma; at B3, B7, B9) is that slope deficit. Neither the {tot['aC-Z96 grown']['T']:.0f} K nor the {totL['aC-Z96 grown']['L']:.0f} L<sub>&odot;</sub> is a measurement.
  The resolved fits (7a figure; 0.25&Prime; matched images, optical depth carried per pixel) are the stronger test: with grown carbon only {rz['aC-Z96 grown']['npix']} pixels get a temperature inside the 3&ndash;500 K limits of the fit, holding {100 * rz['aC-Z96 grown']['b7frac']:.0f}% of the Band 7 flux,
  against {min(r['npix'] for r in rz_oth)} pixels and {100 * min(r['b7frac'] for r in rz_oth):.0f}% for every other opacity. The failures are concentrated at the centre: by ring about the adopted centre it fits
  {", ".join("%d of %d pixels at %.2f&ndash;%.2f&Prime;" % (r['nfit'], r['ndet'], r['r_in'], r['r_out']) for r in grr)} (`resolved_fit_radial.py`), with median temperatures falling from {grr[1]['Tmed']:.0f} to {grr[3]['Tmed']:.0f} K outward where it does fit.
  Every other opacity fits every pixel. In the bright inner emission the grown-carbon slope cannot be matched at any temperature, so it is not used for the luminosity.
  Its only acceptable fit is to the 0.7&Prime; long-baseline core photometry ({corg['T']:.0f} K, p = {stats.chi2.sf(corg['chi2'], 1):.2f}, where all other opacities fail). The matched images do not reproduce that flat slope at the same position, where grown carbon fits {grr[0]['nfit']} of {grr[0]['ndet']} pixels (7a), so the core fit does not count in its favour.
  A flatter-&beta; grain population confined to the core is not excluded by these data, but nothing here requires one.
  The compact source's B9/B7 colour adds little: at T &rarr; &infin; grown carbon reaches {rj97['aC-Z96 grown']:.1f}, against a measured {np.median(ccol):.1f} with a {ccol.min():.1f}&ndash;{ccol.max():.1f} range over the fit variants of 7c;
  CDE carbon ({rj97['aC-Z96 CDE']:.1f}) and grown silicate ({rj97['astrosil grown']:.1f}) also fall below the central value.
* How much of this is externally heated is not determined by the total alone. In the profile fits of 11b that are acceptable, the uniform floor (T<sub>ext</sub> = 9&ndash;11 K) supplies 2.4&ndash;6.5 L<sub>&odot;</sub>; with no central source (13 K) it supplies all 12 L<sub>&odot;</sub>.
  CMZ cloud dust is typically about 20 K (approx.). Dust at 10&ndash;13 K is therefore consistent with shielded dust in an external field, and the whole budget could in principle be external.
* **Bound.** If the central source's light is absorbed within ~1&Prime;, L<sub>*</sub> &le; L<sub>dust</sub> &asymp; 10&ndash;20 L<sub>&odot;</sub>. Absorption is likely toward most directions: A<sub>K</sub> to the centre is 13&ndash;200 mag (section 10).
  The one-sided shell (section 3) leaves the WSW side with less column. Light leaving through it is limited in 11d.
* **Mechanical comparison.** The mean mechanical luminosity needed to launch the ejecta over R/V (section 6) is 10<sup>36</sup>&ndash;10<sup>37</sup> erg/s &asymp; 260&ndash;2600 L<sub>&odot;</sub> (60 km/s), 25&ndash;250 times a 10 L<sub>&odot;</sub> ceiling.
  Whatever drove the outflow is not running now at its mean rate. This supports a past event, not a steady wind powered by the present source.
""")
    out += "<h3>11b. Central heating forward-modelled on the dust profiles</h3>" + md(f"""
The temperature is T(r)<sup>4+b</sup> = T<sub>ext</sub><sup>4+b</sup> + T<sub>c</sub>(r)<sup>4+b</sup>: a uniform floor plus a central source of luminosity L, in two normalisations that bracket the grain physics:

* **blackbody grains**, T<sub>c</sub><sup>4</sup> = L / (16&pi;&sigma;r&sup2;), b = 0. Real grains with &beta; &gt; 0 run hotter at a given L, so this needs the most L for a given temperature.
* **envelope scaling**, T<sub>c</sub> = 38 K (L/L<sub>&odot;</sub>)<sup>0.2</sup> (r/100 au)<sup>&minus;0.4</sup>, b = 1. This is the radiative-transfer result for dusty protostellar envelopes with &kappa; &prop; &nu;<sup>1</sup> (Terebey et al. 1993; Motte &amp; Andr&eacute; 2001; approx.). It includes back-warming and needs less L.

For each L the section 2 pl+shell+core structure is **refitted** to the native B3/B7/B9 ring profiles: interior, shell and core masses, interior slope p, core radius and T<sub>ext</sub> are free; the shell radii and taper are held at the 12 K solution.
The refit matters: a heated centre needs less column for the same brightness, and therefore has less optical depth at 641 GHz. With the densities held fixed, the centre has &tau;<sub>641</sub> &asymp; 0.9&ndash;1.3, which keeps the compact B9/B7 below the ring value at every L.
Each refitted model is then measured the way the data were: B9/B7 of a point source plus constant in a 0.2&Prime; box at a common 0.10&Prime; beam (compact_colour.py), the 0.25&Prime; regional SED temperatures with OH94 (sed_regions.py), and the line ratios of 11c.
Finally the refitted structure is re-run at uniform T<sub>ext</sub>, and the difference in total emission is L<sub>heat</sub>. This is the power the fitted temperature field radiates above the floor, so it is the central luminosity that field implies if all of the light is absorbed, whichever normalisation produced it.
""") + table(["temperature law", "nominal L (L<sub>&odot;</sub>)", "profile &chi;&sup2; (54 dof)", "T<sub>ext</sub> (K)", "T(500 au) (K)", "L<sub>heat</sub> (L<sub>&odot;</sub>)",
              "compact B9/B7 (obs {:.2f}; {:.1f}&ndash;{:.1f})".format(ob["compact_ratio"], ob["compact_lo"], ob["compact_hi"]), "ring B9/B7 (obs {:.2f})".format(ob["ring_ratio_010"]),
              "&Delta;T 0.25&Prime; (obs {:+.2f}, 2&sigma; &lt; {:.2f})".format(ob["dT"], lb["targets"]["dT_hi"]), "SO 8&ndash;7/2&ndash;1 (obs {:.3f}, 2&sigma; &lt; {:.3f})".format(lb["targets"]["so87_21_obs"], lb["targets"]["so87_21_hi"])], scanrows)
    out += fig(os.path.join(FIG, "luminosity_budget.png"),
               "luminosity_budget.py. Top: temperature profiles for 1, 10, 100 L_sun (T_ext refitted); profile Delta chi^2 against nominal L (filled) and against the dust emission above the floor (open), with the 2 sigma line; compact-source and ring B9/B7 at 0.10\" against the observed values (grey: spread over fit variants). "
               "Bottom: 0.25\" centre-minus-ring temperature (OH94) with the observed 16-84% range and 2 sigma upper; thin-LTE line ratios against the 2 sigma (SO 8-7/2-1) and 3 sigma (SO 11-11, CS 13-12) limits; total dust emission and emission above the floor against the injected L.")
    out += md(f"""
* **A central source improves the fit.** With no central source the best profile fit has &chi;&sup2; = {bd['envelope']['profile_chi2_L0']:.1f} (T<sub>ext</sub> = {sc['envelope'][0]['t_ext']:.1f} K). Adding one lowers it to {bd['envelope']['profile_chi2_min']:.1f} (envelope law, L = {bd['envelope']['profile_best']:g}) or {bd['blackbody']['profile_chi2_min']:.1f} (blackbody, L = {bd['blackbody']['profile_best']:g}).
  The 2&sigma; ranges (&Delta;&chi;&sup2; &le; 4) are L = {f(bd['envelope']['profile_lo'])}&ndash;{f(bd['envelope']['profile_hi'])} (envelope) and {f(bd['blackbody']['profile_lo'])}&ndash;{f(bd['blackbody']['profile_hi'])} L<sub>&odot;</sub> (blackbody).
* **The two laws agree once energy is counted.** The blackbody fields radiate about a third of the injected L, and the envelope fields about three times it; neither conserves energy for these grains.
  The power that the acceptable temperature fields actually radiate above the floor is L<sub>heat</sub> = {heat_lo:.1f}&ndash;{heat_hi:.1f} L<sub>&odot;</sub> for both laws. A self-consistent model lies between the two laws, so this is the central luminosity the profiles prefer.
* **Upper bound from the profiles.** At high L the envelope law heats the shell at 2000&ndash;4000 au above what its colours allow, and the refit pushes T<sub>ext</sub> to its 4 K bound (L &ge; 5 L<sub>&odot;</sub>). &chi;&sup2; then rises steeply.
  The blackbody law fails above ~30 L<sub>&odot;</sub> in the same way. Both cap the radiated power above the floor at about {heat_hi:.0f} L<sub>&odot;</sub>.
* **0.25&Prime; temperatures.** The acceptable models predict a centre 0.9&ndash;1.4 K warmer than the 0.25&ndash;0.5&Prime; ring, against the observed {ob['dT']:+.2f} K (16&ndash;84%: {ob['dT16']:+.2f} to {ob['dT84']:+.2f}), so they are about 1&ndash;2&sigma; high.
  The 2&sigma; limit gives nominal L &le; {f(bd['envelope']['dT_upper'])} (envelope) / {f(bd['blackbody']['dT_upper'])} (blackbody), i.e. L<sub>heat</sub> &le; {f(dl['envelope'])} / {f(dl['blackbody'])} L<sub>&odot;</sub>.
* **Compact colour.** The acceptable models give compact B9/B7 = {min(cc_ok):.1f}&ndash;{max(cc_ok):.1f}, inside the spread of fit variants ({ob['compact_lo']:.1f}&ndash;{ob['compact_hi']:.1f}) but below its median {ob['compact_ratio']:.2f}.
  Reaching the median needs nominal L &asymp; {bd['envelope']['compact_ratio_match']:.0f} (envelope) or {bd['blackbody']['compact_ratio_match']:.0f} L<sub>&odot;</sub> (blackbody), which the profiles exclude (&Delta;&chi;&sup2; &gt; 25).
  So central heating accounts for part of the compact colour, and the rest needs something the 1D model lacks: a higher &beta; in the compact source, a hot component smaller than ~100 au, or structure that the point + constant fit absorbs.
* **The ring colour.** The 0.25&ndash;0.5&Prime; ring in the 0.10&Prime; images has B9/B7 = {ob['ring_ratio_010']:.2f}, the same as in the 0.25&Prime; matched maps ({ob['ring_ratio_matched']:.2f}).
  This replaces the "about 5" used earlier for the extended dust in section 7c. At a common &beta; the compact source is 16 vs 8 K (&beta; = 2), 20 vs 9 K (&beta; = 1.8) or 32 vs 10.5 K (&beta; = 1.5) against the ring. The contrast holds in every fit variant (lowest compact ratio 5.4).
* **What else could make the centre bluer.** A radial change in grain properties would also do it: smaller grains or a higher &beta; at the centre, or carbon-rich dust inside a silicate shell. So would a temperature gradient that is set by shielding of the external field rather than by a central source.
  The 1D refit cannot distinguish these. The Δχ² therefore favours a radial colour gradient, not specifically a central source.
""")
    so_lim = lb["targets"]["so1111_lim_ratio"]
    out += "<h3>11c. Line excitation: SO 8&ndash;7 limits the gas heating more tightly, but only under LTE</h3>" + md(f"""
Thin LTE, with uniform abundance relative to the dust and T<sub>gas</sub> = 10.4 K (the SO rotation temperature, section 5) + [T<sub>dust</sub>(r) &minus; T<sub>ext</sub>], i.e. the gas is heated exactly as much as the dust.
Model ratios are normalised to the observed SO 8<sub>8</sub>&ndash;7<sub>7</sub>/2<sub>2</sub>&ndash;1<sub>1</sub> = {lb['targets']['so87_21_obs']:.4f} at L = 0, in the 0.5&Prime; aperture of so_rotation_diagram.py. The CS ratio uses region 3 of cs_regions.ecsv.

* **SO 8<sub>8</sub>&ndash;7<sub>7</sub> / 2<sub>2</sub>&ndash;1<sub>1</sub>** (E<sub>u</sub> 87 / 19 K; 8&ndash;7 detected at 4.6&sigma;). The 2&sigma; upper ratio {lb['targets']['so87_21_hi']:.4f} is reached at nominal L = {f(bd['envelope']['so87_21_upper'])} (envelope) / {f(bd['blackbody']['so87_21_upper'])} L<sub>&odot;</sub> (blackbody).
  That is L<sub>heat</sub> &asymp; {f(sl['envelope'])} / {f(sl['blackbody'])} L<sub>&odot;</sub>, below the {heat_lo:.0f}&ndash;{heat_hi:.0f} L<sub>&odot;</sub> preferred by the dust.
* **SO 11<sub>11</sub>&ndash;11<sub>10</sub>** (149 K) and **CS 13&ndash;12** (214 K, both Band 9) do not constrain anything. Their 3&sigma; limits (ratios {so_lim:.2f} and {lb['targets']['cs1312_lim_ratio']:.2f} to SO 8&ndash;7 and CS 7&ndash;6) are not reached even at 300 L<sub>&odot;</sub>; the predicted ratios are 10<sup>&minus;3</sup>&ndash;10<sup>&minus;1</sup>.
* **Why the SO limit is optimistic, not conservative.** Three of its assumptions push it low:
  - LTE overpopulates J = 8 at n(H<sub>2</sub>) ~ 10<sup>5</sup>&ndash;10<sup>6</sup> cm<sup>&minus;3</sup>, below the line's critical density (approx. 10<sup>6</sup>&ndash;10<sup>7</sup>). The real 8&ndash;7 line responds less to heating.
  - Gas at these densities couples only loosely to the dust, so it heats less than the dust does.
  - The SO is not distributed like the dust (section 5); if the warm inner few hundred au hold little SO, the ratio barely changes.
  A non-LTE (LVG) version of this test would move the limit up. The disagreement with the dust colours is a factor of a few, not a contradiction.
""")
    t48 = [2000.0, 3000.0, 4000.0, 5000.0]
    f48rows = [["%.0f" % t, "%.2f" % f48[t]["L_fg"], "%.1f" % f48[t]["ak_min"], "%.1f" % f48[t]["L_min"],
                "%.1f / %.1f" % (f48[t]["ak_max_10"], f48[t]["ak_max_20"]),
                ("%.1f&ndash;%.1f" % (f48[t]["ak_min"], f48[t]["ak_max_20"])) if f48[t]["ak_max_20"] > f48[t]["ak_min"] else "none",
                "%.0f" % f48[t]["L_local13"], "%.1f" % f48[t]["L_det_fg"], "%.1f / %.1f" % (f48[t]["ak_det_10"], f48[t]["ak_det_20"]),
                "%.1f" % f48[t]["ak_det100"]] for t in [1000.0] + t48]
    out += "<h3>11d. Light that escapes directly: if the F480M counterpart is the central star, it has 1.6&ndash;20 L<sub>&odot;</sub> and is seen through a gap</h3>" + md(f"""
* **Stellar photosphere seen through a gap.** If the source shines through the low-column WSW side with only the foreground A<sub>K</sub> = 2.42, the F212N 3&sigma; limit at the compact source (0.007 mJy, section 7d) allows L &lt; {ph['3000.0']:.1f} L<sub>&odot;</sub> (3000 K), {ph['5000.0']:.1f} (5000 K), {ph['10000.0']:.1f} (10<sup>4</sup> K) and {ph['30000.0']:.0f} L<sub>&odot;</sub> (3&times;10<sup>4</sup> K).
  A cool, unobscured photosphere is ruled out above about 1 L<sub>&odot;</sub>, and a hot one is not constrained, because its light falls in the UV.
  The F480M counterpart is treated separately below.
* **Warm dust outside the ALMA bands.** An optically thin OH94 component at 100&ndash;200 K is capped by the MIPS 24 &micro;m value at the position, which is confused local sky, at {wm['100.0']['L']:.0f}&ndash;{wm['200.0']['L']:.0f} L<sub>&odot;</sub>.
  This is weak and not corrected for foreground extinction at 24 &micro;m. Herschel values allow 10<sup>3</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> and do not constrain anything.
* **X-rays.** L<sub>X</sub>(3&ndash;8 keV) &lt; 5.6&times;10<sup>30</sup> erg/s observed and &lt; 1.6&times;10<sup>34</sup> erg/s (4 L<sub>&odot;</sub>) absorption-corrected (section 10). This restricts hard emitters (accretion onto compact objects, coronae, shocks), not thermal photospheres.
""")
    out += "<h4>The F480M counterpart as the central photosphere</h4>" + md(f"""
A blackbody photosphere at temperature T that produces the F480M counterpart ({f48in['F480M_MJY']:.3f} mJy, section 7d) behind a total extinction A<sub>Ks</sub> (foreground plus local dust) has
L = 4 d&sup2; S<sub>&nu;</sub> 10<sup>0.4 A<sub>4.8</sub></sup> &sigma;T<sup>4</sup> / B<sub>&nu;</sub>(T), with A<sub>4.8</sub> = {f48in['A_F480M']:.2f} A<sub>Ks</sub> and A<sub>2.12</sub> = {f48in['A_F212N']:.2f} A<sub>Ks</sub> (the extinction law of section 7d).
Extra extinction raises L by a factor 10<sup>0.17 &Delta;A<sub>Ks</sub></sup>. Two limits bracket A<sub>Ks</sub>: the F212N non-detection sets a minimum, because the source would otherwise be seen at 2.12 &micro;m,
and the dust budget sets a maximum, L &le; 10&ndash;20 L<sub>&odot;</sub> (11a). The last three columns give the same calculation for a star at the F480M detection limit of this field,
{f48in['F480M_DET_MJY']:.2f} mJy, the 5th percentile of the 279 F480M sources detected at 5&sigma; in the 20&Prime; cutout around the MUBLO, photometered the same way. The counterpart, at {f48in['F480M_MJY']:.3f} mJy, is fainter than 97% of them.
""")
    out += table(["T (K)", "L, foreground only (L<sub>&odot;</sub>)", "A<sub>Ks</sub> &ge; (F212N)", "L &ge; (L<sub>&odot;</sub>)", "A<sub>Ks</sub> for L &le; 10 / 20 L<sub>&odot;</sub>",
                  "allowed A<sub>Ks</sub> (L &le; 20)", "L behind 13 mag of local A<sub>Ks</sub> (L<sub>&odot;</sub>)", "detection limit, foreground only (L<sub>&odot;</sub>)",
                  "A<sub>Ks</sub> for a 10 / 20 L<sub>&odot;</sub> star to be detected", "A<sub>Ks</sub> at which detection needs 100 L<sub>&odot;</sub>"], f48rows)
    out += md(f"""
A<sub>Ks</sub> is the total, including the foreground {akfg:.2f} mag. At 1000 K the counterpart is warm dust near the sublimation temperature, not a photosphere, and the F212N limit adds nothing.

* **What F480M can detect here.** Behind the foreground screen alone a 3000&ndash;5000 K star at the detection limit has {f48[3000.0]['L_det_fg']:.1f}&ndash;{f48[5000.0]['L_det_fg']:.1f} L<sub>&odot;</sub>.
  A star needs about 100 L<sub>&odot;</sub> to be detected only behind A<sub>Ks</sub> &asymp; {f48[5000.0]['ak_det100']:.0f}&ndash;{f48[3000.0]['ak_det100']:.0f} mag in total (5000&ndash;3000 K), i.e. {f48[5000.0]['ak_det100'] - akfg:.0f}&ndash;{f48[3000.0]['ak_det100'] - akfg:.0f} mag of local extinction.
  A star within the dust budget (&le; 20 L<sub>&odot;</sub>) is detectable through at most A<sub>Ks</sub> &asymp; {f48[5000.0]['ak_det_20']:.1f}&ndash;{f48[3000.0]['ak_det_20']:.1f} mag in total. Behind the dust to the centre (&ge; 13 mag of local A<sub>K</sub>, section 10)
  even 1000 K emission needs {f48[1000.0]['L_local13']:.0f} L<sub>&odot;</sub> and a 3000&ndash;5000 K star {f48[3000.0]['L_local13']:.0f}&ndash;{f48[5000.0]['L_local13']:.0f} L<sub>&odot;</sub>.
* **The counterpart is not the central star seen through the dust column.** Behind &ge; 13 mag of local A<sub>K</sub> it would need {min(f48[t]['L_local13'] for t in [1000.0] + t48) / 20:.0f}&ndash;{max(f48[t]['L_local13'] for t in [1000.0] + t48) / 10:.0f} times the 10&ndash;20 L<sub>&odot;</sub> that the dust re-radiates (1000&ndash;5000 K). A star that bright could stay within the budget only if most of its light escaped without being absorbed,
  but the 0.25&Prime; temperatures already cap the central L at {f(bd['blackbody']['dT_upper'])} L<sub>&odot;</sub> for blackbody grains (11b), and that cap is set by the flux reaching the dust that is present, not by the fraction of the sky the dust covers.
* **If the counterpart is the central star, it is seen through a gap.** The F212N limit requires A<sub>Ks</sub> &ge; {f48[2000.0]['ak_min']:.1f} (2000 K) to {f48[4000.0]['ak_min']:.1f} mag (4000 K), and the budget allows at most {f48[2000.0]['ak_max_20']:.1f} to {f48[4000.0]['ak_max_20']:.1f} mag,
  so the local extinction toward it is about {f48[2000.0]['ak_min'] - akfg:.0f}&ndash;{f48[2000.0]['ak_max_20'] - akfg:.0f} mag, not 13&ndash;200. That fits the extinction hole in which the source sits (7d) and the lower-column WSW side (section 3).
  The photosphere must be cooler than about 4000&ndash;5000 K: at 5000 K the F212N limit already forces L &ge; {f48[5000.0]['L_min']:.0f} L<sub>&odot;</sub>.
  Its luminosity is then {f48[2000.0]['L_min']:.1f}&ndash;20 L<sub>&odot;</sub> at 2000 K and {f48[3000.0]['L_min']:.1f}&ndash;20 L<sub>&odot;</sub> at 3000 K. That overlaps the 3&ndash;8 L<sub>&odot;</sub> the dust colours prefer (11b).
  For T &ge; 2000 K it is above the SO-excitation limit of 11c (L<sub>heat</sub> &le; {min(sl.values()):.1f}&ndash;{max(sl.values()):.1f} L<sub>&odot;</sub>), another reason to read that limit as too tight.
  The radiative transfer of 11e narrows this to about 1&ndash;3 L<sub>&odot;</sub> and requires the gap to be a cavity open toward us.
* **Other readings.** The counterpart may instead be scattered light from the cavity, or an unrelated source (chance probability &ge; 0.004, section 7d). Neither gives a luminosity. A blackbody is a rough description of a cool photosphere at 4.8 &micro;m (molecular bands), which changes these numbers by tens of per cent, not by factors.
""")
    rows = [
        ["low-mass stellar merger (luminous red nova class, primary ~1&ndash;2 M<sub>&odot;</sub>: V1309 Sco, V4332 Sgr; approx.)",
         "once the remnant relaxes, about that of a main-sequence star of the merged mass: L &prop; M<sup>4</sup> gives 3 / 10 L<sub>&odot;</sub> at 1.3 / 1.8 M<sub>&odot;</sub>",
         "[[P]] if the remnant is &le; 1.3&ndash;1.8 M<sub>&odot;</sub> and has contracted within ~140&ndash;310 yr",
         "[[F]] H-rich envelope ejected; H-bearing molecules expected (but see the N<sub>2</sub> caveat below)",
         "[[F]] speed fits (10<sup>2</sup> km/s); ejecta of known low-mass events are of order 10<sup>&minus;2</sup> M<sub>&odot;</sub> or less (approx.), 10&ndash;100&times; too little"],
        ["CK Vul analogue (Nova Vul 1670, ~350 yr, obscured remnant, proposed merger)",
         "of order 1 L<sub>&odot;</sub> at d &asymp; 0.7 kpc, ~20 L<sub>&odot;</sub> at 3.2 kpc (approx.)",
         "[[P]] consistent; the closest analogue in age",
         "[[N]] CK Vul shows H-bearing and N-rich molecules (approx.); no direct test here",
         "[[N]] ejecta estimated at of order 0.1&ndash;1 M<sub>&odot;</sub>, depending on the gas-to-dust ratio (approx.)"],
        ["merger involving a B-type star (V838 Mon class, ~5&ndash;10 M<sub>&odot;</sub>; approx.)",
         "&ge; 10<sup>3</sup> L<sub>&odot;</sub> for the remnant (approx.)", "[[F]] excluded by 11a",
         "[[F]] H-rich", "[[P]] enough mass at low speed"],
        ["common-envelope ejection by a subgiant or base-of-RGB donor (~1&ndash;1.5 M<sub>&odot;</sub>), leaving a stripped He core + low-mass companion",
         "stripped core on the RGB core-mass relation L &asymp; 2.3&times;10<sup>5</sup> M<sub>c</sub><sup>6</sup> L<sub>&odot;</sub> (approx.): M<sub>c</sub> &le; {:.2f} / {:.2f} M<sub>&odot;</sub> for 3 / 10 L<sub>&odot;</sub>".format((3 / 2.3e5) ** (1 / 6), (10 / 2.3e5) ** (1 / 6)),
         "[[P]] for M<sub>c</sub> &le; 0.15&ndash;0.19 M<sub>&odot;</sub> and a companion &le; 1.3&ndash;1.8 M<sub>&odot;</sub>",
         "[[F]] the ejected envelope is H-rich",
         "[[P]] the whole envelope, ~1 M<sub>&odot;</sub>, can leave at about the orbital speed; the core stays faint"],
        ["common-envelope ejection by an upper-RGB or AGB donor / post-AGB remnant",
         "M<sub>c</sub> &ge; 0.3&ndash;0.5 M<sub>&odot;</sub> gives 10<sup>2</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> (approx.)", "[[F]] excluded by 11a",
         "[[F]] H-rich", "[[P]] enough mass at low speed"],
        ["envelope ejection by a stripped, H-poor (helium) star of ~1&ndash;2 M<sub>&odot;</sub>",
         "the He star itself: 10<sup>2</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> (approx.); after ejection a contracting CO/He core, bright for &ge; 10<sup>3</sup> yr (approx.)",
         "[[F]] too bright at ~200 yr, unless the core is &lt; ~0.3 M<sub>&odot;</sub> (not quantified here)",
         "[[P]] H-poor", "[[P]] slow, massive ejecta possible"],
        ["WD + WD merger in its giant / R CrB / hot-subdwarf phase",
         "10<sup>3</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> for 10<sup>4</sup>&ndash;10<sup>5</sup> yr (He-rich giant); ~10&ndash;100 L<sub>&odot;</sub> as a hot subdwarf (approx.)",
         "[[F]] excluded at this age; a subdwarf is marginal", "[[P]] H-poor", "[[F]] 10&ndash;100&times; too little, too fast (section 10)"],
        ["neutron star or black hole remnant (WD + NS, WD + BH)",
         "young NS surface at 1&ndash;2&times;10<sup>6</sup> K: 0.3&ndash;4 L<sub>&odot;</sub>; a non-accreting BH is dark",
         "[[P]] consistent; the X-ray limit caps accretion", "[[P]] H-poor", "[[F]] fails on speed and energy (section 10)"],
        ["planet or brown-dwarf engulfment (ZTF SLRN-2020 class)",
         "host star ~1 L<sub>&odot;</sub> (approx.)", "[[P]] consistent", "[[F]] H-rich",
         "[[F]] ejecta of order 10<sup>&minus;4</sup>&ndash;10<sup>&minus;3</sup> M<sub>&odot;</sub> (approx.), far below &ge; 0.02 M<sub>&odot;</sub>"],
    ]
    out += rt_section(lb)
    out += "<h3>11f. Which merger variants are consistent with &le; 10 L<sub>&odot;</sub></h3>" + md(f"""
The luminosity test applies to whatever survives the event, at an age of about R/V &asymp; 140&ndash;310 yr (section 6). The last two columns repeat, for the same variants, the composition test (section 10, test 3) and the ejecta mass (&ge; 0.02, more likely 0.3&ndash;3 M<sub>&odot;</sub>) and speed (&lt; 200 km/s) of sections 6 and 10.
Cells: green = consistent, red = excluded, yellow = not tested. Literature values are approximate.
""") + verdict_cells(table(["variant", "expected present luminosity", "luminosity &le; 10 L<sub>&odot;</sub>", "H-poor composition", "ejecta mass and speed"], rows)) + md(f"""
* **Accretion now is weak.** Accretion luminosity GM&#7744;/R &le; L gives &#7744; &le; {mdot(1, 1, Rs):.0e} (L/L<sub>&odot;</sub>)(R/R<sub>&odot;</sub>)(M/M<sub>&odot;</sub>)<sup>&minus;1</sup> M<sub>&odot;</sub>/yr.
  That is &le; {mdot(10, 1, Rs):.0e} M<sub>&odot;</sub>/yr onto a 1 M<sub>&odot;</sub> main-sequence star at 10 L<sub>&odot;</sub>, and &le; {mdot(10, 1.0, 5.6e8):.0e} onto a 1 M<sub>&odot;</sub> WD.
  The mean mass-loss rate that built the shell, 9&times;10<sup>&minus;4</sup>&ndash;9&times;10<sup>&minus;3</sup> M<sub>&odot;</sub>/yr (section 6), is 3&times;10<sup>3</sup>&ndash;3&times;10<sup>4</sup> times the first of these. Any mass transfer that fed the ejection has stopped or is radiatively hidden.
* **With the radiative-transfer bound.** The few L<sub>&odot;</sub> of 11e, if adopted, leave a main-sequence merger product of &le; about 1.3 M<sub>&odot;</sub> (3 L<sub>&odot;</sub>) and a stripped core of &le; 0.15 M<sub>&odot;</sub>; the verdicts in the table do not change.
* **What the luminosity alone allows.** A low-mass merger product (&le; 1.3&ndash;1.8 M<sub>&odot;</sub> on the main sequence), a very low-mass stripped core with a low-mass companion, or a compact remnant.
  It excludes massive-star mergers, AGB / post-AGB common-envelope products, stripped helium stars that are still bright, and the luminous phase of WD + WD mergers.
* **No variant passes all three columns.** The ones that are faint enough (low-mass mergers, common envelope from a low-mass subgiant, compact remnants) fail either the composition or the ejecta mass and speed.
  The ones with H-poor ejecta (WD mergers, stripped helium stars) leave remnants that should still be 10<sup>2</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> a few hundred years later.
  The luminosity bound therefore sharpens the tension of section 10 rather than resolving it.
* **Which constraint is weakest.** The H-poor reading rests on non-detections of HCN (HCN/CS &lt; 0.09, HCN/SO &lt; 0.015). Gas of normal hydrogen content whose nitrogen is in N<sub>2</sub> would give the same non-detections. Oxygen-rich envelopes of normal composition do contain HCN, which makes that the less likely reading, but section 13 finds no line in the present bands that tests hydrogen directly. The reading also uses gas-to-dust 1&ndash;10, which is a prior here, not a measurement.
  If the gas is in fact H-rich, the best match is **common-envelope ejection by a low-mass subgiant or base-of-RGB donor**: it can eject ~1 M<sub>&odot;</sub> slowly and leave a core of &le; 0.2 M<sub>&odot;</sub> that is faint enough.
  A full low-mass merger of the V1309 Sco kind is fainter still but ejects 10&ndash;100 times too little. CK Vul is the closest analogue in age and remnant luminosity, and its ejecta mass is uncertain enough to be comparable.
  The other hydrogen-rich reading with a dark remnant is a failed supernova of a red supergiant (10a), which is strained by the dust mass.
  If the gas is H-poor, the remaining option is a stripped or H-poor donor whose remnant core faded faster than the approximate tracks above allow; that needs a remnant-evolution calculation, not done here.
* **Mass budget.** 0.3&ndash;3 M<sub>&odot;</sub> of ejecta plus a remnant of &le; 1.8 M<sub>&odot;</sub> means a progenitor system of about 2&ndash;5 M<sub>&odot;</sub>. The lower ejecta masses (gas-to-dust near 1) fit a low-mass system more easily; a high gas-to-dust ratio and a faint remnant are in tension.
""")
    shf = {(f["family"], f["t0"]): f for f in pickle.load(open(os.path.join(DM, "fit_results.pkl"), "rb"))["fits"]}[("shell_env", 15.0)]
    out += rate_section(shf["mdust"], shf["r_out"])[0]
    return out


#: notes for the rows of the 12b table, by measurement key of isotopologue_matched_filter.py
ISO_NOTES = {
    "34SO_32": "detected; SO2 7(3,5)-8(2,6) blend fitted, consistent with zero",
    "33SO_32": "11 hyperfine components",
    "33SO_2211": "OCS 7-6 blend fitted",
    "S18O_22_SO2211": "S18O 2(2)-1(1) against SO 2(2)-1(1) (E<sub>u</sub> 20.5 vs 19.3 K): T<sub>ex</sub>-independent",
    "S18O_22_SO32": "same line against SO 3(2)-2(1); depends on T<sub>ex</sub>",
    "OS18O_313": "SO 4(5)-4(4) blend fitted; HC3N 11-10 nearby",
    "OS18O_707": "", "OS17O_212": "",
    "34SO2_735": "weak line: no useful limit",
    "33SO2_220": "weak line: no useful limit",
    "33SO2_826": "SO2 4(3,1)-3(2,2) fitted in its own cube; that amplitude carries template-noise bias, so x may be biased low",
    "OS17O_533": "analytic noise only (no line-free placements); 12CO 3-2 and SO2 13(2,12) blends fitted",
    "C33S_21": "OCS 8-7 blend fitted; red side beyond the spw edge",
    "13CO_32": "detected; 12CO optically thick in the inner wing (12d)",
    "34SO_78": "SO 8(8)-7(7) template noisy (bias term 61% of G); blue side beyond the spw edge",
    "S17O_98": "SO 8(8)-7(7) template noisy", "S17O_88": "SO 8(8)-7(7) template noisy",
    "36SO_88": "SO 8(8)-7(7) template noisy",
}


def isotope_section():
    """Section 12: isotopologue amplitudes and isotope ratios from isotopologue_matched_filter.py."""
    import isotopologue_matched_filter as imf
    c13, _ = co13_case_c()
    W = os.path.join(config.WORKROOT, "isotopologues")
    t = Table.read(os.path.join(W, "isotopologue_limits.ecsv"))
    p13 = Table.read(os.path.join(W, "co13_profile.ecsv"))
    by = {r["key"]: r for r in t}
    tf = t.meta["tau_factor_SO32"]
    s34 = by["34SO_32"]
    r34 = {k: s34["ratio_thin"] * v for k, v in tf.items()}
    rlo, rhi = min(r34.values()), max(r34.values())
    ctrl22, ctrl88 = by["SO2211_ctrl"], by["SO8877_ctrl"]
    # the T_ex at which the SO 8(8)-7(7) control gives the expected f(tau_32)/f(tau_88) (log x linear in 1/T)
    slope = np.log(ctrl88["x_T8"] / ctrl88["x"]) / (1 / 8.0 - 1 / t.meta["tex"])
    t88 = lambda xt: 1.0 / (1 / t.meta["tex"] + np.log(xt / ctrl88["x"]) / slope)
    t88_thin, t88_tau = t88(1.0), t88(tf["rotation_diagram"] / by["34SO_78"]["tau_factor"])
    ref = imf.REFERENCE

    def xcell(r):
        se = ("%.2g" % r["sig_empirical"]) if r["nindep"] >= 3 else "&ndash;"
        return "%.3g &plusmn; %.2g (%.2g / %s)" % (r["x"], r["sig_tot"], r["sig_analytic"], se)

    def ratio_cells(r):
        if r["kind"] == "control":
            return ["&ndash;", "&ndash;", "&ndash;"]
        if r["key"] == "13CO_32":
            return ["%.2f (thin)" % r["ratio_thin"], "12CO thick: &gt; %.1f from r &gt; 1&Prime; (12d)" % t.meta["12C/13C_lower_3sigma"],
                    " / ".join(ref[r["ratio_name"]])]
        if r["ratio_limit"] == "detection":
            return ["%.2f &plusmn; %.2f" % (r["ratio_thin"], r["ratio_thin_err"]), "%.0f&ndash;%.0f" % (rlo, rhi),
                    " / ".join(ref[r["ratio_name"]])]
        if r["ratio_thin"] < 1.5:
            return ["no constraint", "&ndash;", " / ".join(ref[r["ratio_name"]])]
        tau = "%.3g" % r["ratio_tau"] if abs(r["tau_factor"] - 1) > 0.05 else "(same)"
        return ["&gt; %.3g" % r["ratio_thin"], "&gt; " + tau if tau != "(same)" else tau, " / ".join(ref[r["ratio_name"]])]

    rows = []
    for r in t:
        tl = imf.TEMPLATES[r["template"]]["label"]
        name = ("<b>%s %s</b>" if r["key"] in ("34SO_32", "13CO_32") else "%s %s") % (r["rare"], r["transition"])
        if r["kind"] == "control":
            name = "control: " + name
        xr = sorted([r["x_T8"], r["x_T20"]])
        rows.append([name, "%.4f" % r["freq_GHz"], "%.0f" % r["Eu_K"], tl, xcell(r), "%.1f" % r["snr"],
                     "%.3g" % r["x_ul3"], "%.3g to %.3g" % tuple(xr), (r["ratio_name"] or "&ndash;")] + ratio_cells(r) +
                    [ISO_NOTES.get(r["key"], "")])
    tab12 = table(["rare line", "&nu; (GHz)", "E<sub>u</sub> (K)", "template (main line)",
                   "x &plusmn; &sigma; (analytic / empirical)", "S/N", "x, 3&sigma; upper", "x at 8&ndash;20 K", "ratio",
                   "ratio, thin", "ratio, main line &tau;-corrected", "solar / GC / CK Vul", "notes"], rows)

    vb = p13[p13["kind"] == "velocity"]
    rb = p13[p13["kind"] == "radius"]
    has_chk = "x_check" in p13.colnames
    prow = []
    for r in p13:
        rng = ("v &minus; v<sub>sys</sub> %+.0f..%+.0f km/s" % (r["v_lo"], r["v_hi"])) if r["kind"] == "velocity" else \
              ("r %.1f&ndash;%.1f&Prime;" % (r["r_lo"], r["r_hi"]))
        tau13 = -np.log1p(-r["x"]) if 0 < r["x"] < 1 else np.nan
        prow.append([rng, "%d / %d" % (r["nvox"], r["npix"]), "%.2f" % r["co12_mean"], "%.3f &plusmn; %.3f" % (r["x"], r["sig_tot"]),
                     ("%.3f &plusmn; %.3f" % (r["x_check"], r["sig_check"])) if has_chk else "&ndash;",
                     "%.1f" % r["ratio_lo3"], "%.2f" % tau13])
    ptab = table(["bin", "filter voxels / pixels", "mean 12CO T<sub>B</sub> in filter (K)", "x(13CO)",
                  "x against the uncleaned 12CO cube", "12C/13C, 3&sigma; lower limit", "&tau;(13CO) if 12CO thick"], prow)
    inner, outer = rb[0], rb[-1]
    out = "<h2>12. Isotope ratios from a 3D matched filter: 34SO and 13CO detected, limits on 33S, 36S, 17O and 18O</h2>" + md(f"""
**Question.** Which rare isotopologues of CO, CS, SO and SO2 are covered, and what do their detections or non-detections say about the isotope ratios of the ejecta?

**Method** (`isotopologue_matched_filter.py`). Each rare line is measured with a filter shaped like a detected line of the main isotopologue, so the rare species is assumed to share its distribution in position and velocity.
The main-line cube (0.25&Prime; common grid, smoothed to 15 km/s) is masked where a more heavily smoothed copy exceeds 3&sigma;, within r &lt; 1.5&Prime; of the adopted centre and |v &minus; v<sub>sys</sub>| &lt; 350 km/s.
It is moved to the rare line's frequency once per hyperfine component, weighted in LTE at T<sub>ex</sub> = {t.meta['tex']:.0f} K (section 5), and correlated with the rare-line cube.
The amplitude is x = N(rare)/N(main) if both lines are optically thin. Lines that blend with the rare one get their own template copy and are fitted together.
The uncertainty is the larger of an analytic estimate (per-pixel rms and a separable noise correlation from line-free channels) and an empirical one (the same filter slid onto line-free channels and rolled spatially),
the second used where it has &ge; 3 independent placements; the template's own S/N is added as a fractional error. The two noise estimates agree to ~20% where both exist.
The 12CO template uses only the red wing (+60..+160 km/s), because the 12CO core is absorbed and resolved out.

**Optical depth.** The thin x overestimates N(rare)/N(main) when the main line is optically thick, so the isotope ratio main/rare from a thin x is a lower limit.
The &tau;-corrected column multiplies it by &tau;/(1 &minus; e<sup>&minus;&tau;</sup>) of the main line at line centre from the CS/SO excitation analysis (`work/cs_analysis/results.json`): SO 3(2)&ndash;2(1) {tf['rotation_diagram']:.2f}, SO 2(2)&ndash;1(1) {by['S18O_22_SO2211']['tau_factor']:.2f}, CS 2&ndash;1 {by['C33S_21']['tau_factor']:.2f}; SO2 and SO 8(8)&ndash;7(7) are close to thin.
OS18O and OS17O have twice the main-line statistical weight per O atom pair, which is included (ratio factor 2).
""")
    out += "<h3>12a. Coverage</h3>" + md("""
Rest-frequency coverage at v<sub>sys</sub>: B3 85.07&ndash;86.94, 87.08&ndash;88.94, 97.16&ndash;99.03, 98.97&ndash;100.84 GHz; B7 330.28&ndash;332.12, 332.17&ndash;334.00, 342.24&ndash;344.09, 344.12&ndash;345.98 GHz; B9 630.17&ndash;653.93 GHz (8 spws).

* **Measured** (table 12b): 34SO, 33SO and 36SO; S18O and S17O; OS18O, OS17O, 34SO2 and 33SO2; C33S; 13CO.
* **Covered but not measured.**

| line | why not |
|---|---|
| C36S 7&ndash;6, 332.511 GHz | 5 km/s from SO2 4(3,1)&ndash;3(2,2), the template line; inseparable |
| 13CS 14&ndash;13, 647.08 GHz (B9) | E<sub>u</sub> = 233 K; CS 13&ndash;12 is not detected, so there is no B9 template |
| S18O 3(3)&ndash;3(2), 333.99 GHz | at the spw edge |
| S18O 4(5)&ndash;4(4), 87.88 GHz; 33SO 4(5)&ndash;4(4), 98.29&ndash;98.42 GHz | intrinsically weak lines |
| 33SO 9(8)&ndash;8(7), 343.09 GHz | blended with CS 7&ndash;6 |
| 34SO 2(3)&ndash;2(1), 343.85 GHz | negligible line strength |
| OS18O 13(2,12) and 14(2,13), 332.59 and 342.69 GHz | E<sub>u</sub> 93&ndash;105 K and blended (SO2 4(3,1); CS 7&ndash;6 at &minus;173 km/s). The older aperture search found a 5.9&sigma; feature at 342.685 GHz; it is most likely CS 7&ndash;6 |
| OS18O 9(1,8) and 10(1,9), 88.20 and 98.20 GHz | weaker than the OS18O lines used |
| OS17O at 345.90 GHz | on the 12CO line |
| 34SO2 K = 4&ndash;3 lines, 344.2&ndash;345.7 GHz | E<sub>u</sub> 47&ndash;148 K, negligible at 11 K; several on the 12CO wing or blended with SO 8(8)&ndash;7(7) and SO2 13(2,12) |
| 33SO2 at 345.13 GHz | E<sub>u</sub> = 137 K |
| other B9 rare lines | E<sub>u</sub> &gt; 50&ndash;230 K, and no B9 main line is detected at the MUBLO (CS 13&ndash;12, SO 11&ndash;11, SO2 9(5,5) all &lt; 1.5&sigma;) |

* **Not covered:** C18O, C17O, C34S, 13C34S, 13CS 2&ndash;1 and 7&ndash;6, HCO+ 1&ndash;0. HCN and H13CN 1&ndash;0 are covered and both undetected (section 10), so they give no 12C/13C.
""")
    out += "<h3>12b. Results</h3>" + md(f"""
x is the amplitude at T<sub>ex</sub> = {t.meta['tex']:.0f} K; &sigma; includes the template S/N; "x at 8&ndash;20 K" is the range over the T<sub>ex</sub> grid. Ratios are main/rare; limits are 3&sigma;.
Reference values (solar / Galactic Centre / CK Vul) are approximate; CK Vul is from Kami&#324;ski et al. (2017). Bold rows are detections.
""") + tab12 + fig(os.path.join(FIG, "isotopologue_matched_filter.png"),
                   "Each measurement as a pair of panels. Left: the filter-weighted spectrum of the rare-line cube (black), the joint fit (blue) and the rare-line model at x + 3&sigma; (red dashed), "
                   "against velocity in the rare line's frame. Right: the filter output in units of its noise as the filter is slid in velocity; the measurement is the value at zero shift (blue line); "
                   "dotted grey lines mark the fitted blends, and peaks away from zero are other lines. The last two pairs are the controls.") + md(f"""
**Controls.** SO 2(2)&ndash;1(1) and SO 8(8)&ndash;7(7) measured against SO 3(2)&ndash;2(1) should give x = f(&tau;<sub>3-2</sub>)/f(&tau;<sub>other</sub>), with f(&tau;) = &tau;/(1 &minus; e<sup>&minus;&tau;</sup>).

* SO 2(2)&ndash;1(1): x = {ctrl22['x']:.2f} &plusmn; {ctrl22['sig_tot']:.2f}; the excitation analysis predicts {tf['rotation_diagram'] / by['S18O_22_SO2211']['tau_factor']:.2f}. Solving for the SO 3(2)&ndash;2(1) factor gives f = {tf['control']:.2f}.
  The control is T<sub>ex</sub>-dependent (x = {ctrl22['x_T8']:.2f}, {ctrl22['x_T15']:.2f}, {ctrl22['x_T20']:.2f} at 8, 15, 20 K), so it fixes the product of T<sub>ex</sub> and &tau;, not each.
* SO 8(8)&ndash;7(7) (E<sub>u</sub> 87 K against 9 K): x = {ctrl88['x']:.2f} &plusmn; {ctrl88['sig_tot']:.2f} at 11 K, {ctrl88['x_T8']:.1f} at 8 K and {ctrl88['x_T15']:.2f} at 15 K. The expected value is reached at T<sub>ex</sub> = {t88_thin:.1f} K without an opacity correction and {t88_tau:.1f} K with it, in agreement with the rotation-diagram 10.4 K.
* Line-strength checks (catalogue g<sub>u</sub>A against the main line, scaled by partition function and &nu;<sup>3</sup>) give 0.96&ndash;1.01 for every pair, so the LTE weights carry no gross catalogue error.
""")
    out += "<h3>12c. Sulphur: 32S/34S from 34SO, limits on 33S and 36S</h3>" + md(f"""
* **34SO 3(2)&ndash;2(1) is detected at S/N {s34['snr']:.0f}** against SO 3(2)&ndash;2(1): x = {s34['x']:.3f} &plusmn; {s34['sig_tot']:.3f}, independent of T<sub>ex</sub> (x = {s34['x_T8']:.3f}&ndash;{s34['x_T20']:.3f} for 8&ndash;20 K) because the two lines share their upper level.
  The thin ratio, 32S/34S = {s34['ratio_thin']:.1f} &plusmn; {s34['ratio_thin_err']:.1f}, agrees with the aperture value of the excitation analysis (5.96 &plusmn; 0.75).
* **The opacity correction dominates.** SO 3(2)&ndash;2(1) is optically thick. Three estimates of f(&tau;) for it give 32S/34S = {r34['control']:.0f} (from the SO 2(2)&ndash;1(1) control, f = {tf['control']:.2f}),
  {r34['rotation_diagram']:.0f} (CS/SO excitation analysis, f = {tf['rotation_diagram']:.2f}) and {r34['so_lte_fit']:.0f} (SO-only LTE fit, f = {tf['so_lte_fit']:.2f}). The adopted range is **32S/34S &asymp; {rlo:.0f}&ndash;{rhi:.0f}**.
  This is below solar (22.6), at the low end of or below the Galactic Centre range (~16&ndash;22, approx.), and consistent with CK Vul (14 &plusmn; 3). It does not separate these.
  34SO 7(8)&ndash;6(7) against SO 8(8)&ndash;7(7), which is nearly thin, gives only 32S/34S &gt; {by['34SO_78']['ratio_thin']:.1f}.
* **33S.** 33SO against SO 3(2)&ndash;2(1) gives 32S/33S &gt; {by['33SO_32']['ratio_thin']:.0f} thin, &gt; {by['33SO_32']['ratio_tau']:.0f} &tau;-corrected; C33S against CS 2&ndash;1 gives &gt; {by['C33S_21']['ratio_thin']:.0f} thin, &gt; {by['C33S_21']['ratio_tau']:.0f} corrected.
  The ratio of the two SO amplitudes, which needs no opacity correction, gives {t.meta['pair_34S_33S'].split('(')[0].strip()} (solar 5.6). Solar, Galactic Centre (~70&ndash;100) and CK Vul (&gt; 34) are all above these limits.
* **36S.** 32S/36S &gt; {by['36SO_88']['ratio_thin']:.0f}, from a noisy template; solar is ~6600, so this is not a useful constraint.
""")
    o18 = max(by["S18O_22_SO2211"]["ratio_thin"], by["S18O_22_SO32"]["ratio_thin"])
    o18t = max(by["S18O_22_SO2211"]["ratio_tau"], by["S18O_22_SO32"]["ratio_tau"])
    o17 = max(by[k]["ratio_thin"] for k in ("S17O_98", "S17O_88", "OS17O_212", "OS17O_533"))
    out += "<h3>12d. Carbon: 13CO is detected, and 12CO is optically thick in the inner wing</h3>" + md(f"""
* **13CO 3&ndash;2 is detected** against the 12CO red-wing template at S/N {by['13CO_32']['snr']:.0f}: x = {by['13CO_32']['x']:.3f} &plusmn; {by['13CO_32']['sig_tot']:.3f}, almost independent of T<sub>ex</sub> (same J). This confirms the 12CO/13CO &asymp; 1.6&ndash;2.6 that `abundance_comparison.py` finds in the 0.5&Prime; aperture at v<sub>LSR</sub> 120&ndash;200 km/s.
  Taken as thin, x = {by['13CO_32']['x']:.2f} would mean 12C/13C = {by['13CO_32']['ratio_thin']:.1f}, below the CNO-cycle equilibrium value (~3.5); only hot-CNO burning, as in classical-nova ejecta, gives values that low.
  The radial trend below shows that the inner value is set by 12CO opacity instead: for a uniform 12C/13C, x cannot fall below 1/(12C/13C) at any radius, and it falls to &le; {outer['x'] + 3 * outer['sig_tot']:.2f} (3&sigma;) at the outer edge.
* **x falls outward in velocity and in radius** (figure and table below): from {vb[0]['x']:.2f} at +{vb[0]['v_lo']:.0f}..+{vb[0]['v_hi']:.0f} km/s to {vb[3]['x']:.2f} at +{vb[3]['v_lo']:.0f}..+{vb[3]['v_hi']:.0f} km/s, and from {inner['x']:.2f} at r &lt; {inner['r_hi']:.1f}&Prime; to {outer['x']:.3f} &plusmn; {outer['sig_tot']:.3f} at r = {outer['r_lo']:.1f}&ndash;{outer['r_hi']:.1f}&Prime;.
  With the same T<sub>ex</sub> for both lines, x = (1 &minus; e<sup>&minus;&tau;<sub>12</sub>/R</sup>)/(1 &minus; e<sup>&minus;&tau;<sub>12</sub></sup>) &ge; 1/R for every &tau;<sub>12</sub>, where R = 12C/13C. 12CO opacity and any ambient 13CO both raise x, so each bin gives a lower limit R &gt; 1/(x + 3&sigma;).
  The strongest is from the outer annulus: **12C/13C &gt; {t.meta['12C/13C_lower_3sigma']:.1f} (3&sigma;) at r = 1&ndash;1.5&Prime;** (8200&ndash;12300 au).
  Inside r &lt; 0.5&Prime;, x = {inner['x']:.2f} implies &tau;(13CO) &asymp; {-np.log1p(-inner['x']):.1f} and &tau;(12CO) &asymp; {-np.log1p(-inner['x']):.1f} R, i.e. &ge; {-np.log1p(-inner['x']) * t.meta['12C/13C_lower_3sigma']:.0f} if R is uniform.
  A mean 12CO T<sub>B</sub> of {inner['co12_mean']:.1f} K from optically thick gas at T<sub>ex</sub> &ge; 11 K (J<sub>&nu;</sub> &asymp; 4.7 K) needs a beam filling factor &le; ~0.4, or a lower T<sub>ex</sub> for CO.
* **Checks.** (1) The 13CO cube has no CLEAN components at these velocities (its JvM image is 0.449 &times; the dirty image), while the 12CO wing cube was re-cleaned. Against the original, almost uncleaned 12CO cube the amplitudes are nearly the same
  (r = 1&ndash;1.5&Prime;: x = {outer['x_check'] if has_chk else float('nan'):.3f} &plusmn; {outer['sig_check'] if has_chk else float('nan'):.3f}), so the CLEAN treatment does not set the limit.
  (2) Ambient 13CO contributes at v<sub>LSR</sub> &lt; 120 km/s (v &minus; v<sub>sys</sub> &lt; 75 km/s; `abundance_comparison.py`), which can only raise x in the first bin. No ambient gas is known at the higher wing velocities.
* **Caveats.** (a) In sub-thermal gas, radiative trapping keeps 12CO more excited than 13CO, which makes 13CO fainter than LTE predicts and the limit on R too high; this has not been modelled.
  (b) The limit applies to the gas at r = 1&ndash;1.5&Prime;, which could differ in composition from the inner ejecta. (c) The 12CO template at that radius is weak (template S/N {outer['template_snr']:.0f}).
* **Comparison.** If the outer annulus is representative, the CNO-equilibrium ratio reported for CK Vul (3.8 &plusmn; 1.0) is excluded at the outer radii (x would be &ge; 0.21 there; the measured 3&sigma; upper value is {outer['x'] + 3 * outer['sig_tot']:.2f}). The Galactic Centre range (20&ndash;25) and solar (89) are allowed.
  As a constraint this is weak: it excludes only CNO-processed carbon, any 12C/13C from about 9 to solar remains allowed, and it holds only for the outer gas.
  `abundance_comparison.py` now uses it as the lower end of its 12C/13C range ({t.meta['12C/13C_lower_3sigma']:.1f}&ndash;89, previously 4&ndash;89), which raises the lower end of the CO column (N(CO)/N(CS) from 13CO) by a factor of {t.meta['12C/13C_lower_3sigma'] / 4:.1f} and leaves the upper end unchanged.
* **Consequence for the CO analysis.** The CO report (`co_analysis.html`, section 20.3b; `co_emission_13co.py`) now uses the same 13CO/12CO ratio, per ring and 20 km/s bin inside the CO ellipse, to correct the 12CO wing column for opacity.
  At T<sub>ex</sub> = 30 K and X(CO) = 10<sup>&minus;4</sup> the red wing holds {c13['30|red']['R9']['M_gas'][1]:.2f} / {c13['30|red']['R25']['M_gas'][1]:.2f} / {c13['30|red']['R89']['M_gas'][1]:.1f} M<sub>&odot;</sub> of gas for 12C/13C = 9 / 25 / 89,
  {c13['30|red']['R9']['ratio_to_thin']:.0f}&ndash;{c13['30|red']['R89']['ratio_to_thin']:.0f} times the optically thin value ({c13['30|red']['M_gas_thin']:.3f} M<sub>&odot;</sub>). The remaining uncertainty is mainly 12C/13C in the thick inner gas, which this section bounds only from below at larger radii.
  The momentum of section 6 uses the dust-based mass and is not affected.
""") + fig(os.path.join(FIG, "isotopologue_13CO_wing.png"),
           "(a) Mean 12CO and 13CO (&times;5) spectra within r &lt; 1&Prime;; grey bands are the velocity bins of (b). The 12CO core is dominated by absorption and missing flux. "
           "(b, c) x(13CO) against the 12CO wing template, by velocity (all radii &lt; 1.5&Prime;) and by radius (+60..+160 km/s), with 3&sigma; bars. Dashed: the CNO-equilibrium floor x = 1/3.5; "
           "dotted: Galactic Centre and solar; purple band: CK Vul. For equal T<sub>ex</sub>, x &ge; 1/(12C/13C) whatever the 12CO opacity.") + ptab
    out += "<h3>12e. Oxygen: 18O and 17O limits</h3>" + md(f"""
* **18O.** S18O 2(2)&ndash;1(1) against SO 2(2)&ndash;1(1), which has almost the same upper-level energy, gives 16O/18O &gt; {by['S18O_22_SO2211']['ratio_thin']:.1f} thin, &gt; {by['S18O_22_SO2211']['ratio_tau']:.1f} &tau;-corrected, independent of T<sub>ex</sub>.
  Against SO 3(2)&ndash;2(1) the same line gives &gt; {by['S18O_22_SO32']['ratio_thin']:.1f} thin and &gt; {by['S18O_22_SO32']['ratio_tau']:.1f} corrected, with a T<sub>ex</sub> dependence. OS18O gives weaker limits.
  Solar (499), Galactic Centre (~250) and CK Vul (36 &plusmn; 14) are all allowed.
  The most 18O-rich objects known are the hydrogen-deficient carbon (HdC) and R CrB stars, thought to be WD merger products, with 16O/18O of about 0.3&ndash;20 (approx.; Clayton et al. 2007; Garc&iacute;a-Hern&aacute;ndez et al. 2010).
  The limit, 16O/18O &gt; {min(by['S18O_22_SO2211']['ratio_thin'], by['S18O_22_SO32']['ratio_tau']):.0f}&ndash;{o18t:.0f}, excludes the HdC-like values (&lt; 1) and the lower part of the R CrB range, but not its upper part.
* **17O.** S17O 9(8)&ndash;8(7) against SO 8(8)&ndash;7(7) gives 16O/17O &gt; {by['S17O_98']['ratio_thin']:.1f}, with the noisy SO 8(8)&ndash;7(7) template; OS17O gives weaker limits. Solar (2600), Galactic Centre (~900) and CK Vul (&gt; 110) are allowed.
""")
    out += "<h3>12f. Summary and caveats</h3>" + md(f"""
* Two rare isotopologues are detected: 34SO (32S/34S &asymp; {rlo:.0f}&ndash;{rhi:.0f}, set mainly by the SO opacity correction) and 13CO (12CO optically thick in the inner wing; 12C/13C &gt; {t.meta['12C/13C_lower_3sigma']:.0f} at r = 1&ndash;1.5&Prime;, with the caveats of 12d).
* The other limits exclude only strong enrichment in the rare isotopes: 32S/33S &gt; ~{by['33SO_32']['ratio_thin']:.0f}, 34S/33S &gt; ~3, 16O/18O &gt; ~{o18:.0f}, 16O/17O &gt; ~{o17:.0f}. They do not distinguish solar, Galactic Centre or CK Vul compositions.
* The method assumes the rare species has the same distribution in position and velocity as the main line, and LTE at one T<sub>ex</sub>. The ratios between a rare line and a main line with nearly the same upper-level energy
  (34SO/SO 3&ndash;2, S18O/SO 2&ndash;1, 13CO/12CO) are nearly free of the T<sub>ex</sub> assumption; the others are listed with their 8&ndash;20 K range.
* The SO 8(8)&ndash;7(7) template is noisy (template-noise bias correction ~60% of the filter norm), so the 34SO 7&ndash;6, S17O and 36SO limits are less reliable than the others.
""") + fig(os.path.join(FIG, "isotopologue_ratios_summary.png"),
           "Isotope ratios: MUBLO (blue: open = optically thin, filled = main line &tau;-corrected, with the band spanning the three &tau; corrections for 32S/34S; bars with arrows = 3&sigma; lower limits), "
           "solar (stars), Galactic Centre (grey, approx.) and CK Vul (purple, Kami&#324;ski et al. 2017). The 12C/13C limit is from 13CO at r = 1&ndash;1.5&Prime;; inside that radius 12CO is optically thick.")
    return out


#: Ratios in oxygen-rich gas of normal hydrogen and nitrogen content, for sections 10, 11 and 13.  All approximate
#: (different lines, radii and excitation treatments).
#: HCN/CS: IK Tau >= 3.3 (Velilla Prieto et al. 2017, N theta^2 of their population diagrams, HCN a lower limit) and
#: 5.5 (Decin et al. 2010, table 6); VY CMa 6.0, 12.5 and 16.7 in its three outflows (Ziurys et al. 2009, table 4);
#: survey medians HCN 1e-7 (Schoier et al. 2013, 25 M-type AGB stars) over CS 3e-8 to 1e-7 (Danilovich et al. 2018,
#: the M-type stars where CS is detected), which are different samples.
#: H2S/SO: OH231.8 0.13, V838 Mon 3.2, VY CMa 5.5 (Kaminski et al. 2018, fig. 13, as digitised in
#: abundance_comparison.py); IK Tau 0.16 (Velilla Prieto et al. 2017).
#: CK Vul (nitrogen-rich, C ~ O; not an oxygen-rich comparison): HCN/CS 3.7 in the central region (Kaminski et al. 2020,
#: columns as in abundance_comparison.py).
ORICH = dict(hcn_cs_iktau=(3.3, 5.5), hcn_cs_vycma=(6.0, 16.7), hcn_cs_survey=(1.0, 3.3), h2s_so=(0.13, 5.5), hcn_cs_ckvul=3.7)


def rsig(x, n=1):
    """x rounded to n significant figures, as an integer string (for approximate factors of 10 or more)."""
    return f"{float(f'{x:.{n}g}'):.0f}"


def hcn_cs_limit():
    """3 sigma matched-filter limits on N(HCN)/N(CS), opacity corrected ('tau') and thin, and how far the corrected
    one lies below the ORICH values: 'survey' is the low end of the survey medians, 'env' the lowest and highest
    of the two envelopes measured individually."""
    comb = Table.read(os.path.join(config.WORKROOT, "species_filter", "species_combined.ecsv"))
    r = comb[comb["species"] == "HCN"][0]
    tau, thin = float(r["ratio_CS_ul3_tau"]), float(r["ratio_CS_ul3_thin"])
    return dict(tau=tau, thin=thin, survey=ORICH["hcn_cs_survey"][0] / tau,
                env=(ORICH["hcn_cs_iktau"][0] / tau, ORICH["hcn_cs_vycma"][1] / tau))


#: tunings that would separate hydrogen-poor gas from hydrogen-rich gas with its nitrogen in N2 (section 13f).  Frequencies in GHz (CDMS / JPL, rounded);
#: the sideband arithmetic is ours and has not been checked in the ALMA Observing Tool.
HN_TUNINGS = [
    ("Band 3, upper sideband 112&ndash;116 GHz", "CN N=1&ndash;0 (113.12&ndash;113.19, 113.49&ndash;113.52); 12CO 1&ndash;0 (115.27) in the same sideband",
     "N without H", "strongest line of any N-bearing, H-free molecule at 11 K; NS J=5/2&ndash;3/2 (115.15, 115.56) is also there but within 300 km/s of CO 1&ndash;0"),
    ("Band 4, LO &asymp; 154.5 GHz", "NS J=7/2&ndash;5/2 (161.30, 161.70; E<sub>u</sub> &asymp; 17 K), SO 4(3)&ndash;3(2) (158.97) in the upper sideband; CS 3&ndash;2 (146.97) in the lower",
     "N without H", "NS/SO and NS/CS at fixed sulphur, which is known to be abundant"),
    ("Band 6, LO &asymp; 244.3 GHz", "PN 5&ndash;4 (234.94) in the lower sideband; NO J=5/2&ndash;3/2 (250.44, 250.80), SO 6(5)&ndash;5(4) (251.83), NS J=11/2&ndash;9/2 (253.57, 253.97) in the upper",
     "N without H", "three species in one setup; NO has a dipole of only 0.16 D, so its lines are weak"),
    ("Band 5", "H<sub>2</sub>S 1(1,0)&ndash;1(0,1) (168.76; E<sub>u</sub> = 28 K)",
     "H without N", "a neutral hydride that carries sulphur and is abundant in oxygen-rich envelopes: neither the ion nor the carbon-chain caveat of 13d applies"),
    ("Band 4 or 6", "H<sub>2</sub>CO 2(0,2)&ndash;1(0,1) (145.60) or 3(0,3)&ndash;2(0,2) (218.22)",
     "H without N", "the Band 9 H<sub>2</sub>CO line in hand has E<sub>u</sub> = 164 K and gives no useful limit"),
    ("Band 7", "HCO+ 4&ndash;3 (356.73)", "H without N", "an ion: the density caveat of 13d applies"),
]


def species_section():
    """Section 13: matched-filter limits on species that would separate hydrogen-poor gas from nitrogen held in N2
    (species_matched_filter.py), the oxygen-rich sulphur chemistry, and the lines that are missing."""
    import isotopologue_matched_filter as imf
    import molecules as mol
    import species_matched_filter as smf
    W = os.path.join(config.WORKROOT, "species_filter")
    t = Table.read(os.path.join(W, "species_limits.ecsv"))
    comb = Table.read(os.path.join(W, "species_combined.ecsv"))
    cov = Table.read(os.path.join(W, "coverage.ecsv"))
    old = json.load(open(os.path.join(W, "paper_limits.json")))
    res = json.load(open(imf.RESULTS_JSON))
    cs, so = t[t["template"] == "CS21"], t[t["template"] == "SO32"]
    by, bso, cb = {r["key"]: r for r in cs}, {r["key"]: r for r in so}, {r["species"]: r for r in comb}
    neg = lambda s: s.replace("-", "&minus;")
    def g2(x):
        """Two significant figures; powers of ten written out."""
        v = "%.2g" % x
        if "e" not in v:
            return neg(v)
        return "%d" % float(v) if 1 <= abs(float(v)) < 1e5 else sci(float(v))
    dash = lambda v: str(v).replace("-", "&ndash;")
    sg = lambda x: neg("%+.1f" % x)

    # --- coverage of the nitrogen-bearing, hydrogen-free molecules
    win = json.loads(cov.meta["windows_GHz"])
    b3 = sorted(v for k, v in win.items() if k.startswith("B3"))
    crow = []
    for r in cov:
        ok = np.isfinite(r["freq_GHz"])
        crow.append([r["species"], dash(r["transition"]) if ok else "&ndash;", "%.3f" % r["freq_GHz"] if ok else "&ndash;", "%.0f" % r["Eu_K"] if ok else "&ndash;",
                     r["cube"] if ok else "&ndash;", g2(r["strength_per_CS21"]) if ok else "&ndash;",
                     str(r["note"]).replace("E_u 115 K", "E<sub>u</sub> = 116 K").replace("3e-5", "3&times;10<sup>&minus;5</sup>").replace("-", "&ndash;")])
    ctab = table(["species", "transition", "&nu; (GHz)", "E<sub>u</sub> (K)", "window", "line strength / CS 2&ndash;1", "status"], crow)

    # --- per-line measurements with the CS 2-1 template
    mrow = []
    for r in cs:
        if r["cls"] == "control":
            continue
        mrow.append([r["species"], r["cls"], dash(r["transition"]), "%.3f" % r["freq_GHz"], "%.0f" % r["Eu_K"],
                     "%s &plusmn; %s" % (g2(r["x"]), g2(r["sig"])), g2(r["sig_analytic"]), g2(r["sig_empirical"]), g2(r["sig_field"]),
                     sg(r["snr"]), sg(r["snr_noise"]), "%.3f" % r["p_field"]])
    mtab = table(["species", "contains", "transition", "&nu; (GHz)", "E<sub>u</sub> (K)", "x = N(X)/N(CS), thin", "&sigma; analytic", "&sigma; shifted", "&sigma; field",
                  "x/&sigma;", "x/&sigma; thermal", "p<sub>field</sub>"], mrow)

    # --- limits per species
    ref_lab = (("tmc1", "TMC-1"), ("cstar", "IRC+10216"), ("orich", "O-rich envelopes"))
    lrow = []
    for c, _ in smf.CLASSES:
        for r in comb[comb["cls"] == c]:
            ref = smf.REFERENCE.get(r["species"], {})
            lrow.append([r["species"], c, "&lt; " + g2(r["ratio_CS_ul3_thin"]), "&lt; " + g2(r["ratio_CS_ul3_tau"]),
                         "%s&ndash;%s" % (g2(min(r["ul_T8"], r["ul_T20"])), g2(max(r["ul_T8"], r["ul_T20"]))),
                         "&lt; " + g2(r["ratio_CS_ul3_SOtemplate"]),
                         ("&lt; " + g2(old[r["species"]])) if r["species"] in old else "&ndash;",
                         "; ".join("%s %s" % (lab, g2(ref[k])) for k, lab in ref_lab if k in ref) or "&ndash;"])
    ltab = table(["species", "contains", "3&sigma; limit, thin", "CS opacity corrected", "thin limit at T<sub>ex</sub> = 20&ndash;8 K", "SO 3(2)&ndash;2(1) template",
                  "per-pixel limit (paper table)", "reference values (approx.)"], lrow)

    # --- numbers used in the text
    tfac, tau_cs = float(cs["tau_factor"][0]), float(cs["tau_template"][0])
    npix_filter = int(re.search(r"template CS21.*?(\d+) pixels", open(os.path.join(W, "run.log")).read()).group(1))
    nxmap = smf.WIDE_NPIX - fcps_npix(imf) + 1
    n_off = (nxmap ** 2 - (2 * smf.FAR_PIX - 1) ** 2) / npix_filter
    stouffer = lambda keys: sum(by[k]["snr"] for k in keys) / np.sqrt(len(keys))
    hkeys = [r["key"] for r in cs if r["cls"] in ("H, no N", "H and N")]
    okeys = [r["key"] for r in cs if r["cls"] in ("N, no H", "neither")]
    tighter = {sp: old[sp] / cb[sp]["ratio_CS_ul3_tau"] for sp in old}
    tsel = lambda lo, hi: ", ".join(sp for sp, f in tighter.items() if lo <= f < hi)
    deep = {sp: f for sp, f in tighter.items() if f >= 1.5}
    o87, o76 = by["OCS_87"], by["OCS_76"]
    ocs_diff = (o87["x"] - o76["x"]) / np.hypot(o87["sig"], o76["sig"])
    s87, s76 = bso["OCS_87"], bso["OCS_76"]
    sso = [r["sig"] * r["ratio_CS_ul3_tau"] / r["x_ul3"] for r in (s87, s76)]      # sigma of the SO-template rows in N(X)/N(CS)
    wso = [1 / s ** 2 for s in sso]
    ocs_so = (wso[0] * s87["ratio_CS"] + wso[1] * s76["ratio_CS"]) / sum(wso)
    ocs_so_sig = sum(wso) ** -0.5
    ctl, ctl_so = by["34SO_32_ctrl"], bso["34SO_32_ctrl"]
    isolim = Table.read(os.path.join(config.WORKROOT, "isotopologues", "isotopologue_limits.ecsv"))
    iso = {r["key"]: r for r in isolim}
    n_so, n_cs, n_so2 = res["N_SO"], res["N_CS"], res["N_SO2"]
    # mean density of 0.3-3 Msun inside the shell radius, for the ion argument
    r_sh = 2700.0
    nmean = [m * MSUN_G / (4 / 3 * np.pi * (r_sh * AU_CM) ** 3) / (2.8 * MH_G) for m in (0.3, 3.0)]
    ion = [np.sqrt(n / 1e4) for n in nmean]
    cds = {"CCH": 10 ** (mol.LINE_BY_KEY["CCH10"]["loga"] + 5.816), "HCS+": 10 ** (mol.LINE_BY_KEY["HCSp21"]["loga"] + 4.955)}   # JPL A / CDMS A
    amb_path = os.path.join(config.WORKROOT, "aces", "ambient_ratios.json")
    amb = json.load(open(amb_path))["ratio_CS"] if os.path.exists(amb_path) else {}
    arow = []
    for sp, key in (("HCN", "HCN"), ("HN13C", "HN13C"), ("HNCO", "HNCO"), ("HC3N", "HC3N"), ("H13CO+", "H13CO+"), ("SiO", "SiO"), ("SO", None)):
        if sp not in amb:
            continue
        if key is None:
            arow.append([sp, "%.2f" % amb[sp], "%.1f (detected)" % (n_so / n_cs), "%.0f times above" % (n_so / n_cs / amb[sp])])
        else:
            lim = cb[key]["ratio_CS_ul3_thin"]
            arow.append([sp, "%.2g" % amb[sp] if amb[sp] < 1 else "%.1f" % amb[sp], "&lt; " + g2(lim),
                         "&gt; %.2g times below" % (amb[sp] / lim) if amb[sp] > lim else "limit is %.1f times above the ambient ratio" % (lim / amb[sp])])
    if arow:
        atab = ("<p>Ambient-cloud column ratios to CS from the ACES mosaic (10&ndash;50&Prime; annulus, |v &minus; v<sub>sys</sub>| &lt; 60 km/s, optically thin LTE at the source T<sub>ex</sub>; "
                "<code>ambient_ratios.py</code>), against the thin matched-filter limits. HCN is from H13CN &times; 25. The ambient CS 2&ndash;1 line is probably optically thick, "
                "which raises every ambient ratio, so the factors are upper bounds on the true contrast:</p>"
                + table(["species", "ambient N(X)/N(CS)", "MUBLO", "MUBLO relative to ambient"], arow))
    else:
        atab = ""
    if "H13CO+" in amb:
        hco = (f"The ambient cloud has H13CO+/CS = {g2(amb['H13CO+'])} by the same conversion, so the MUBLO limit is "
               + (f"{amb['H13CO+'] / cb['H13CO+']['ratio_CS_ul3_thin']:.1f} times below ambient (thin against thin)."
                  if amb["H13CO+"] > cb["H13CO+"]["ratio_CS_ul3_thin"] else
                  f"{cb['H13CO+']['ratio_CS_ul3_thin'] / amb['H13CO+']:.1f} times above the ambient ratio: ambient-like H13CO+ would not have been detected."))
    else:
        hco = "The ambient H13CO+/CS ratio from the ACES mosaic is not yet measured (the cutout of the 218 GB mosaic had not finished when this was built)."

    if "HCN" in amb:
        near = [sp for sp in ("HN13C", "HNCO", "HC3N", "H13CO+", "SiO") if sp in amb and 0.5 < amb[sp] / cb[sp]["ratio_CS_ul3_thin"] < 2]
        hcn_amb = (f"HCN/CS is at least {amb['HCN'] / cb['HCN']['ratio_CS_ul3_thin']:.0f} times below the ratio in the surrounding cloud ({amb['HCN']:.1f}, from H13CN; the contrast is a few times smaller if the ambient CS 2&ndash;1 line is optically thick). "
                   + (f"The limits on {', '.join(near)} are within a factor 2 of the ambient ratios, so the deficit is established by HCN alone." if near else ""))
    else:
        hcn_amb = "HCN is much rarer relative to CS than in the surrounding cloud."
    HL = hcn_cs_limit()
    # the 16O/18O range quoted in 12e, and the 12C/13C limit of 12d
    o18 = (min(iso["S18O_22_SO2211"]["ratio_thin"], iso["S18O_22_SO32"]["ratio_tau"]), max(iso["S18O_22_SO2211"]["ratio_tau"], iso["S18O_22_SO32"]["ratio_tau"]))
    c13 = isolim.meta["12C/13C_lower_3sigma"]
    amb_n = f"The surrounding cloud has HCN/CS = {amb['HCN']:.1f}, so the local gas is not nitrogen-poor." if "HCN" in amb else ""
    out = f"<h2>13. Hydrogen-poor gas or nitrogen in N<sub>2</sub>: matched-filter limits on {len(lrow)} species do not decide between them</h2>" + md(f"""
**Question.** The hydrogen-poor reading used in sections 10 and 11 rests on non-detections of molecules that contain hydrogen.
The tightest of them (HCN, HN13C, HC3N, HNCO) also contain nitrogen.
A deficit of elemental nitrogen alone is not a plausible cause, because the only process that destroys nitrogen acts on gas that has already lost its hydrogen (13d).
The alternative is chemical: gas of normal hydrogen content whose nitrogen is in N<sub>2</sub>, which has no rotational lines, and that formed no HCN.
Two kinds of line would tell the two readings apart: a nitrogen-bearing molecule without hydrogen, or a hydrogen-bearing molecule without nitrogen that should be abundant in this gas.
Do the bands in hand contain either?

**Answer in brief.** No. The nitrogen-bearing, hydrogen-free molecules with usable lines (C3N, SiN, N<sub>2</sub>O) are not expected to be abundant in oxygen-rich gas, and the ones that would be (CN, NS, NO, PN) are either outside the bands or unusable.
The hydrogen-bearing, nitrogen-free molecules with usable lines are ions or carbon chains, and each class has a second reason to be weak here (13d).
What the limits do show is HCN/CS about {rsig(HL['survey'])} times or more below the values in oxygen-rich stellar envelopes of normal composition (approx.), which favours the hydrogen-poor reading by analogy.
The limits themselves are {min(deep.values()):.1f}&ndash;{max(deep.values()):.1f} times deeper than the per-pixel limits of the paper table for {len(deep)} species, and no new species is detected.
""")
    out += "<h3>13a. Coverage of nitrogen-bearing, hydrogen-free molecules</h3>" + md(f"""
The spectral windows (LSRK) are Band 3 {b3[0][0]:.2f}&ndash;{b3[1][1]:.2f} and {b3[2][0]:.2f}&ndash;{b3[3][1]:.2f} GHz, Band 7 {win['B7 spw25'][0]:.2f}&ndash;{win['B7 spw27'][1]:.2f} and {win['B7 spw29'][0]:.2f}&ndash;{win['B7 spw31'][1]:.2f} GHz,
and Band 9 {min(v[0] for k, v in win.items() if k.startswith('B9')):.2f}&ndash;{win['B9 spw45'][1]:.2f} and {win['B9 spw47'][0]:.2f}&ndash;{max(v[1] for k, v in win.items() if k.startswith('B9')):.2f} GHz.
The table lists the strongest covered line of each simple nitrogen-bearing molecule without hydrogen. The line strength is the integrated intensity relative to CS 2&ndash;1 for equal column density, in LTE at {t.meta['tex']:.0f} K.
""") + ctab + md("""
* **Usable:** C3N N=10&ndash;9 and SiN N=2&ndash;1 in Band 3. N<sub>2</sub>O 4&ndash;3 is covered but 200 times weaker than CS 2&ndash;1 per molecule (dipole 0.16 D), so it gives no useful limit.
* **Covered but unusable:** NS J=15/2&ndash;13/2 lies 24 km/s from 12CO 3&ndash;2, inside a line that is 300 km/s wide. NO J=13/2&ndash;11/2 in Band 9 has E<sub>u</sub> = 116 K, which holds 3&times;10<sup>&minus;5</sup> of the population at 11 K.
* **Not covered in any band:** CN and PN.
* The ACES mosaics add no nitrogen-bearing, hydrogen-free species apart from NS+ 2&ndash;1 (100.198 GHz, inside Band 3 spw31), which is not measured here; its expected abundance is low.
""")
    out += "<h3>13b. Method: the section 12 filter with CS 2&ndash;1 as template, and a third noise estimate from the surrounding field</h3>" + md(f"""
`species_matched_filter.py` uses the filter of section 12 with CS 2&ndash;1 as the template (B3 spw29; the filter covers {npix_filter} pixels, r &lt; 1.5&Prime;, |v &minus; v<sub>sys</sub>| &lt; 350 km/s).
The amplitude x is N(X)/N(CS) if both lines are optically thin, in LTE at T<sub>ex</sub> = {t.meta['tex']:.0f} K. Every hyperfine component has its own copy of the template, and known blends are fitted together
(34SO 3(2)&ndash;2(1) with CH<sub>3</sub>OH; SO 4(5)&ndash;4(4) with HC3N and CCS 8&ndash;7; SO 2(2)&ndash;1(1) with CCS 7&ndash;6). Line strengths and partition functions are from CDMS, or JPL where CDMS has no entry (N<sub>2</sub>O, HOCO+, HN13C).
The run is repeated with SO 3(2)&ndash;2(1) as template and converted with N(SO)/N(CS) = {t.meta['N_SO_over_N_CS']:.1f}.

* **Opacity.** CS 2&ndash;1 has &tau; = {tau_cs:.2f} at line centre, so the thin x overestimates N(X)/N(CS) by &tau;/(1 &minus; e<sup>&minus;&tau;</sup>) = {tfac:.2f}. Both values are tabulated.
* **Noise.** Three estimates are made, and the largest is adopted. (1) Analytic, from the per-pixel rms and the measured noise correlation. (2) The filter slid onto line-free channels of the same cube.
  (3) New here: the filter applied at the line's own channels at every position of an 18&Prime; field made from the native cubes, taking the rms of the outputs at positions more than {smf.FAR_PIX * imf.CELL:.1f}&Prime; from the MUBLO in either axis.
  Estimate (3) includes cloud emission and imaging residuals at the line's own velocity, which (1) and (2) cannot see. p<sub>field</sub> is the fraction of those off positions with an output above the one at the MUBLO.
  The off positions hold only about {n_off:.0f} independent filter footprints, so p<sub>field</sub> below about {1 / n_off:.3f} rests on a fraction of one footprint and is uncertain by a factor of a few.
* **Control.** 34SO 3(2)&ndash;2(1), detected in section 12 with the SO template, is recovered here at {ctl['snr']:.1f}&sigma; with the CS template and {ctl_so['snr']:.1f}&sigma; with the SO template
  (x = {ctl_so['x']:.3f} &plusmn; {ctl_so['sig']:.3f}; section 12 has {iso['34SO_32']['x']:.3f} &plusmn; {iso['34SO_32']['sig_tot']:.3f} for the same line).
""")
    out += "<h3>13c. Results: no secure new detection; HCN and SiO are 2&sigma; against the field scatter; OCS is a 3&ndash;4&sigma; candidate</h3>" + mtab + md(f"""
Columns: &sigma; analytic, shifted (line-free channels) and field are the three noise estimates of 13b; x/&sigma; uses the adopted (largest) one, and x/&sigma; thermal uses the analytic one.
""") + fig(os.path.join(FIG, "species_matched_filter_spectra.png"),
           "Spectra weighted by the CS 2&ndash;1 filter (grey) with the model at the 3&sigma; limit (colour: blue N without H, orange H without N, purple H and N, grey neither). "
           "The dotted line is the systemic velocity. The last panel is the 34SO control. Features away from the systemic velocity are other lines: 34SO next to CH3OH, SO 2(2)&ndash;1(1) next to CCS 7&ndash;6, "
           "and the narrow SiO 2&ndash;1 cloud line 320 km/s to the blue of H13CO+.") \
        + fig(os.path.join(FIG, "species_matched_filter_field.png"),
              "Filter output at each line's own channels as the filter is moved across the 18&Prime; field, in units of the thermal noise. The MUBLO is at the centre; positions inside the dotted box are not counted as off-source. "
              "The HCN, HNCO, HC3N and SiO channels show structure at several times the thermal noise over the whole field, which is cloud emission and imaging residuals; the 34SO control and OCS 8&ndash;7 peak at the centre.") \
        + md(f"""
* **HCN 1&ndash;0.** The output at the MUBLO is {by['HCN_10']['snr_noise']:.1f} times the thermal noise, but the field at the same channels scatters by {by['HCN_10']['sig_field'] / by['HCN_10']['sig_analytic']:.1f} times the thermal noise,
  so the excess is {by['HCN_10']['snr']:.1f}&sigma; against the field (p<sub>field</sub> = {by['HCN_10']['p_field']:.3f}). The weighted spectrum shows narrow positive and negative features within 50 km/s of the systemic velocity, not a 160 km/s line.
  This is ambient-cloud HCN, partly resolved out. The limit, HCN/CS &lt; {cb['HCN']['ratio_CS_ul3_tau']:.3f} corrected for the CS opacity, equals the paper's per-pixel limit ({old['HCN']:.3f}).
  Outside the cloud velocities, in the red line wing alone, HCN is detected ({hcn_wing()['snr']:.1f}&sigma; against the field, HCN/CS = {hcn_wing()['r']:.3f} &plusmn; {hcn_wing()['e']:.3f}), mostly at the edge of the CS emission (section 14b); that measurement replaces this limit in the paper table.
* **SiO 2&ndash;1.** {by['SiO_21']['snr_noise']:.1f} times the thermal noise and {by['SiO_21']['snr']:.1f}&sigma; against the field (p<sub>field</sub> = {by['SiO_21']['p_field']:.3f}). The spectrum is dominated by a narrow cloud line near 0 km/s. Not a detection.
* **OCS.** OCS 8&ndash;7 gives x = {o87['x']:.2f} &plusmn; {o87['sig']:.2f} ({o87['snr']:.1f}&sigma;), and the MUBLO is the highest position in the field. OCS 7&ndash;6, which should be equally strong, gives {o76['x']:.2f} &plusmn; {o76['sig']:.2f}; the two differ by {ocs_diff:.1f}&sigma;.
  Together they give {cb['OCS']['x']:.2f} &plusmn; {cb['OCS']['sig']:.2f} ({cb['OCS']['snr']:.1f}&sigma;). With the SO template the two lines agree better ({s87['ratio_CS']:.2f} and {s76['ratio_CS']:.2f} in N(OCS)/N(CS)) and give {ocs_so:.2f} &plusmn; {ocs_so_sig:.2f} ({ocs_so / ocs_so_sig:.1f}&sigma;).
  With {len(lrow)} species searched, Gaussian noise would give a combined excess this large in at least one of them with probability {min(1, len(lrow) * stats.norm.sf(cb['OCS']['snr'])):.3f} (CS template) or {sci(len(lrow) * stats.norm.sf(ocs_so / ocs_so_sig))} (SO template).
  The field null cannot verify a probability below about {1 / n_off:.3f}, and the two templates use the same data. OCS is therefore a candidate, not a secure detection. If real, N(OCS) &asymp; N(CS) and OCS/SO &asymp; {ocs_so / (n_so / n_cs):.2f}.
  The section 12 fit of C33S 2&ndash;1, which carries OCS 8&ndash;7 as a blended component, found the same excess ({iso['C33S_21']['nuisance'].replace('OCS 8-7 ', '').replace('+-', '&plusmn;')} of the CS 2&ndash;1 brightness, thermal noise only).
  OCS contains neither hydrogen nor nitrogen. A deeper Band 3 integration, or OCS 9&ndash;8 at 109.46 GHz, would test it.
* **The hydrogen-bearing lines as a group.** H13CO+, HCS+, HOCO+, HCN, HN13C and HC3N are each positive by 1&ndash;2&sigma;. The unweighted sum of x/&sigma; over the {len(hkeys)} hydrogen-bearing lines is {stouffer(hkeys):.1f}&sigma;, and over the {len(okeys)} hydrogen-free lines {stouffer(okeys):.1f}&sigma;
  (the second is carried by OCS 8&ndash;7). Neither is significant, and the lines near the systemic velocity share the ambient-cloud contamination seen in HCN.
""") + ltab + md(f"""
The thin limit is max(x, 0) + 3&sigma;. The T<sub>ex</sub> column gives the thin limit of the most constraining line at 20 and 8 K. Reference values are approximate ratios to CS in the dark cloud TMC-1, the carbon-rich envelope IRC+10216 and oxygen-rich envelopes;
they come from different transitions and beams and serve only as a scale.
""") + fig(os.path.join(FIG, "species_matched_filter_limits.png"),
           "3&sigma; limits on N(X)/N(CS) at T<sub>ex</sub> = 11 K (filled triangles, optically thin; bars span 8&ndash;20 K), the per-pixel limits of the paper table (open triangles), "
           "and approximate reference values (circles TMC-1, squares IRC+10216, diamonds oxygen-rich envelopes).") + md(f"""
* **Against the paper table.** After the CS opacity correction the matched-filter limits are deeper than the per-pixel limits by factors of {min(f for f in tighter.values() if f >= 1.5):.1f}&ndash;{max(tighter.values()):.1f} for {tsel(1.5, 99)},
  and within a factor 1.5 ({min(tighter.values()):.2f}&ndash;{max(f for f in tighter.values() if f < 1.5):.2f}) for {tsel(0, 1.5)}, where the field scatter sets the noise.
* **New species.** C3N, SiN, N<sub>2</sub>O, CH<sub>3</sub>CCH, C4H and CCS had no per-pixel limit in the paper table.
* **Now in the paper.** Since 22 November 2026 the paper table (`tab_limits.tex`) gives the matched-filter limits, after the CS opacity correction, in a column headed "3D filter" beside the per-pixel ones, and its note lists the six new species. The per-pixel column is unchanged.
""")
    out += "<h3>13d. What the limits allow: hydrogen-poor gas, or hydrogen-rich gas with its nitrogen in N<sub>2</sub></h3>" + md(f"""
* **Nitrogen without hydrogen.** C3N/CS &lt; {cb['C3N']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['C3N']['ratio_CS_ul3_thin']:.2f} ({g2(cb['C3N']['ul_T20'])}&ndash;{g2(cb['C3N']['ul_T8'])} over T<sub>ex</sub> = 20&ndash;8 K).
  That is {smf.REFERENCE['C3N']['cstar'] / cb['C3N']['ratio_CS_ul3_thin']:.0f}&ndash;{smf.REFERENCE['C3N']['cstar'] / cb['C3N']['ratio_CS_ul3_tau']:.0f} times below the carbon-rich envelope IRC+10216 (approx.) and above TMC-1.
  C3N is a carbon-chain radical made from acetylene and HCN-like precursors, so it is expected only in carbon-rich gas and is not a nitrogen test if the gas is oxygen-rich (13e).
  SiN/CS &lt; {cb['SiN']['ratio_CS_ul3_tau']:.3f}&ndash;{cb['SiN']['ratio_CS_ul3_thin']:.3f} has no useful reference, since SiO itself is undetected. N<sub>2</sub>O gives no constraint.
  **There is no nitrogen measurement that is independent of hydrogen.**
* **Hydrogen without nitrogen: ions.** H13CO+/CS &lt; {cb['H13CO+']['ratio_CS_ul3_tau']:.3f}&ndash;{cb['H13CO+']['ratio_CS_ul3_thin']:.3f}, HCS+/CS &lt; {cb['HCS+']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['HCS+']['ratio_CS_ul3_thin']:.2f}, HOCO+/CS &lt; {cb['HOCO+']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['HOCO+']['ratio_CS_ul3_thin']:.2f}.
  {hco}
  All three are molecular ions. Ion abundances fall roughly as n<sup>&minus;1/2</sup> at a fixed ionisation rate, and 0.3&ndash;3 M<sub>&odot;</sub> inside {r_sh:.0f} au is a mean density of {sci(nmean[0], 0)}&ndash;{sci(nmean[1], 0)} cm<sup>&minus;3</sup> (as H<sub>2</sub>),
  so the ions would be {ion[0]:.0f}&ndash;{ion[1]:.0f} times rarer than in 10<sup>4</sup> cm<sup>&minus;3</sup> cloud gas even with a normal hydrogen content (our scaling; the ion chemistry is not modelled).
  The HCS+ limit is in any case inside the range of cloud values, HCS+/CS ~ 0.01&ndash;0.1 (approx.).
* **Hydrogen without nitrogen: carbon chains.** CCH/CS &lt; {cb['CCH']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['CCH']['ratio_CS_ul3_thin']:.2f} and C4H/CS &lt; {cb['C4H']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['C4H']['ratio_CS_ul3_thin']:.2f} are
  {smf.REFERENCE['CCH']['tmc1'] / cb['CCH']['ratio_CS_ul3_thin']:.0f}&ndash;{smf.REFERENCE['CCH']['cstar'] / cb['CCH']['ratio_CS_ul3_tau']:.0f} and {smf.REFERENCE['C4H']['tmc1'] / cb['C4H']['ratio_CS_ul3_thin']:.0f}&ndash;{smf.REFERENCE['C4H']['cstar'] / cb['C4H']['ratio_CS_ul3_tau']:.0f} times below the TMC-1 and IRC+10216 values (approx.).
  CH<sub>3</sub>CCH (&lt; {cb['CH3CCH']['ratio_CS_ul3_tau']:.1f}&ndash;{cb['CH3CCH']['ratio_CS_ul3_thin']:.1f}) and CH<sub>3</sub>OH (&lt; {cb['CH3OH']['ratio_CS_ul3_tau']:.1f}&ndash;{cb['CH3OH']['ratio_CS_ul3_thin']:.1f}) are weak limits.
  Carbon chains need carbon left over after CO formation. The sulphur chemistry says the opposite (13e), so their absence follows from the C/O ratio whatever the hydrogen content.
* **Hydrogen and nitrogen.** HCN/CS &lt; {cb['HCN']['ratio_CS_ul3_tau']:.3f}, HN13C/CS &lt; {cb['HN13C']['ratio_CS_ul3_tau']:.3f}, HNCO/CS &lt; {cb['HNCO']['ratio_CS_ul3_tau']:.2f}, HC3N/CS &lt; {cb['HC3N']['ratio_CS_ul3_tau']:.2f} (opacity corrected). These remain the tightest limits against ambient gas, and each of them needs both elements.
* **A deficit of elemental nitrogen alone is not expected.** Hydrogen burning by the CNO cycle turns carbon and oxygen into <sup>14</sup>N, so processed gas is richer in nitrogen, not poorer.
  The only process that destroys nitrogen is helium burning, <sup>14</sup>N(&alpha;,&gamma;)<sup>18</sup>F(&beta;<sup>+</sup>)<sup>18</sup>O(&alpha;,&gamma;)<sup>22</sup>Ne, and it acts on gas whose hydrogen has already been burnt.
  Nitrogen-poor gas is therefore hydrogen-poor as well: it is a case of the hydrogen-poor reading, not an alternative to it.
  Outside nuclear burning nothing removes nitrogen selectively. Refractory grains do not take it, so condensing most of the metals (gas-to-dust 1&ndash;10) would raise nitrogen relative to the condensing elements in the gas.
  HCN sticks to cold grains at about the same rate as CS and SO, which are detected. {amb_n}
* **Helium-burnt gas would carry other marks.** Partial burning leaves the nitrogen as <sup>18</sup>O: the limit of 12e, 16O/18O &gt; {o18[0]:.0f}&ndash;{o18[1]:.0f}, excludes the values of the hydrogen-deficient carbon stars (&lt; 1) but not the upper part of the R CrB range.
  Helium burning also destroys <sup>13</sup>C, but 12C/13C &gt; {c13:.1f} (12d) is too weak a limit to show it. Complete burning leaves <sup>22</sup>Ne and no molecular trace.
  The known helium-burnt, hydrogen-deficient stars are carbon-rich, which the sulphur chemistry argues against; carbon-oxygen and oxygen-neon white-dwarf material is not excluded (13e).
* **The alternative that remains is chemical: nitrogen in N<sub>2</sub>.** In oxygen-rich gas at chemical equilibrium nearly all of the nitrogen is in N<sub>2</sub>, which has no rotational lines, and very little HCN forms. Gas of normal hydrogen and nitrogen content could then show no HCN.
  Observed oxygen-rich envelopes of normal composition nevertheless contain it. HCN/CS is {ORICH['hcn_cs_iktau'][0]:.1f}&ndash;{ORICH['hcn_cs_iktau'][1]:.1f} in IK Tau (Velilla Prieto et al. 2017; Decin et al. 2010) and {ORICH['hcn_cs_vycma'][0]:.0f}&ndash;{ORICH['hcn_cs_vycma'][1]:.0f} in the three outflows of VY CMa (Ziurys et al. 2009).
  The survey medians for M-type AGB stars, HCN 10<sup>&minus;7</sup> (Sch&ouml;ier et al. 2013) and CS 3 &times; 10<sup>&minus;8</sup>&ndash;10<sup>&minus;7</sup> where it is detected (Danilovich et al. 2018), give about {ORICH['hcn_cs_survey'][0]:.0f}&ndash;{ORICH['hcn_cs_survey'][1]:.0f} from different samples. All of these are approximate.
  The opacity-corrected limit here, HCN/CS &lt; {HL['tau']:.3f}, is about {rsig(HL['survey'])} times below the lowest of them and {rsig(HL['env'][0], 2)}&ndash;{rsig(HL['env'][1], 2)} times below the two envelopes measured individually (against the uncorrected limit, {HL['thin']:.2f}, the factors are {HL['thin'] / HL['tau']:.1f} times smaller).
  In those envelopes HCN is far above its equilibrium abundance and is attributed to shocks near the photosphere and to photochemistry (Sch&ouml;ier et al. 2013; Ziurys et al. 2009). Neither is modelled for this object, so a hydrogen-rich ejection that made no HCN is not excluded.
  The Galactic red novae, the nearest hydrogen-rich analogues, give no comparison: Kami&#324;ski et al. (2018) report no HCN, and their ALMA setups did not include its lines (approx.).
  CK Vul, the remnant of the 1670 eruption, has HCN/CS of about {ORICH['hcn_cs_ckvul']:.1f} in its central region (Kami&#324;ski et al. 2020; approx.), but its gas is enriched in nitrogen and has similar carbon and oxygen abundances, so it is not an oxygen-rich comparison.
* **Conclusion.** {hcn_amb} A deficit of elemental nitrogen alone is not a plausible cause. Two readings remain: hydrogen-poor gas, with or without its nitrogen; or gas of normal hydrogen content whose nitrogen is in N<sub>2</sub> and whose HCN/CS is lower than in oxygen-rich stellar envelopes by a factor of about {rsig(HL['survey'])} or more.
  The comparison favours the first, but it is an analogy with gas made in a different way, not a measurement of hydrogen.
  The nitrogen-free hydrogen-bearing limits do not settle it, because each has another explanation (density for the ions, oxygen-rich chemistry for the chains).
  The statements of sections 10 and 11 that depend on a hydrogen-poor composition should be read with that in mind. The test that is missing is a hydrogen carrier without nitrogen or carbon, and H<sub>2</sub>S is the best candidate (13f).
""") + atab
    out += "<h3>13e. The sulphur chemistry is that of oxygen-rich gas</h3>" + md(f"""
* **Measured.** N(SO)/N(CS) = {n_so / n_cs:.1f} and (N(SO) + N(SO<sub>2</sub>))/N(CS) = {(n_so + n_so2) / n_cs:.1f} (section 5; `work/cs_analysis/results.json`). SO<sub>2</sub> is detected.
  The carbon-bearing species other than CO and CS are all undetected: C3N, C4H, CCH, CH<sub>3</sub>CCH, HC3N and CCS (CCS/CS &lt; {cb['CCS']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['CCS']['ratio_CS_ul3_thin']:.2f}; TMC-1 0.6, approx.).
* **Reading.** SO and SO<sub>2</sub> dominate over CS where oxygen is left over after CO has formed, that is C/O &lt; 1 in the gas. In carbon-rich envelopes CS dominates and SO is rare. This is an inference from the usual circumstellar and cloud chemistry, not a chemical model of this object.
* **Consequence for the progenitor.** R CrB and hydrogen-deficient carbon stars have carbon-rich surfaces, so their ejecta should show carbon chemistry; the sulphur oxides argue against that family independently of the luminosity argument of section 10.
  Oxygen-rich compositions are expected from an oxygen-neon white dwarf and from an ordinary hydrogen-rich envelope. Carbon-oxygen white-dwarf material has C/O by number of about 0.6&ndash;1.3 for carbon mass fractions of 0.3&ndash;0.5 (our arithmetic), so it is not excluded.
* **Caveats.** SiO, the usual marker of oxygen-rich outflows, is absent (SiO/CS &lt; {cb['SiO']['ratio_CS_ul3_tau']:.3f}); silicon may be in grains. CO freeze-out (CO report, section 26) changes the gas-phase C/O if CO and the sulphur species deplete differently,
  although CS and SO stick at nearly the same rate as CO. The SO/CS ratio also rises with time and with cosmic-ray or shock processing in ordinary cloud chemistry, so it is suggestive of O-rich gas, not a measurement of C/O.
""")
    out += "<h3>13f. Observations that would separate the two</h3>" + table(["setup", "lines (GHz)", "tests", "note"], [list(r) for r in HN_TUNINGS]) + md(f"""
* The sideband arithmetic above is ours and should be checked in the ALMA Observing Tool. The Cycle 13 line proposal in the paper-1 project (`alma_c13_lines.tex`) does not include CN, NS, NO, PN or H<sub>2</sub>S.
* H<sub>2</sub>S is the most direct test, because it reads hydrogen without nitrogen, ions or carbon chains: it is a neutral hydride of an element known to be abundant here.
  H<sub>2</sub>S/SO is about {ORICH['h2s_so'][0]:.1f}&ndash;{ORICH['h2s_so'][1]:.0f} in oxygen-rich envelopes and in the red nova V838 Mon (IK Tau, OH231.8, V838 Mon and VY CMa; Velilla Prieto et al. 2017; Kami&#324;ski et al. 2018; approx.).
  A detection in that range would show hydrogen-rich gas, with its nitrogen then in N<sub>2</sub>. A limit well below it would be a second argument for hydrogen-poor gas, independent of the HCN chemistry.
  It would still be an argument by analogy: among oxygen-rich AGB stars H<sub>2</sub>S is detected only at mass-loss rates of 5 &times; 10<sup>&minus;6</sup> M<sub>&odot;</sub>/yr or more (5 of 20 stars surveyed; Danilovich et al. 2017; approx.), so its absence does not by itself mean missing hydrogen.
* CN 1&ndash;0, NS or PN would show whether any nitrogen is in molecules other than N<sub>2</sub>. All three are detected in the oxygen-rich supergiant VY CMa (approx.), so they are usable if the gas is oxygen-rich (13e).
  A detection would mean that nitrogen is available and that hydrogen is what the HCN lacks. A non-detection would leave both readings open, since N<sub>2</sub> and helium-burnt gas both give one.
* Water ice at 3.0 &micro;m in absorption against the background, in the NIRSpec spectra already proposed for JWST, would detect hydrogen directly if the grains carry mantles; a non-detection would not be decisive, since mantles need not form.
""")
    out += "<h3>13g. Two paper-table limits depend on the line catalogue (CCH and HCS+)</h3>" + md(f"""
`molecules.py`, from which the paper table (`tab_limits.tex`) is generated, uses Einstein A values for CCH 1&ndash;0 (F=2&ndash;1 component) and HCS+ 2&ndash;1 that match the JPL entries served by Splatalogue.
The CDMS entries for the same transitions are lower by 0.160 and 0.077 dex (factors {cds['CCH']:.2f} and {cds['HCS+']:.2f}); every JPL component of CCH 1&ndash;0 is offset from CDMS by the same 0.160 dex. Both codes use the same partition function for CCH (Q = 23.5 at 11.6 K).
A column-density limit scales as 1/A, so with the CDMS values the paper-table limits would loosen to CCH/CS &lt; {old['CCH'] * cds['CCH']:.1f} (now {old['CCH']:.2f}) and HCS+/CS &lt; {old['HCS+'] * cds['HCS+']:.2f} (now {old['HCS+']:.2f}).
The cause of the difference between the catalogues is not identified here, so which value is right is open; the matched-filter limits of this section use CDMS throughout.
A. Ginsburg judged the difference immaterial (22 November 2026), so the per-pixel values in the paper table are unchanged; the table note now states the two factors.
""")
    info = dict(nlines=len(mrow), nspecies=len(lrow), ocs_snr=float(cb["OCS"]["snr"]), ocs_snr_so=ocs_so / ocs_so_sig, so_cs=n_so / n_cs, ntight=len(deep),
                tight=(min(deep.values()), max(deep.values())), tighter=tighter, cds=cds, old=old, cb=cb, by=by, n_off=n_off,
                ocs_so=(ocs_so, ocs_so_sig), ctab=ctab, nmean=nmean, stouffer=(stouffer(hkeys), len(hkeys), stouffer(okeys), len(okeys)), amb=amb, hcn=HL)
    return out, info


def hcn_wing():
    """HCN 1-0 red-wing measurement and the HCN ambient-density limit (swept_up_limits.py)."""
    d = json.load(open(os.path.join(config.WORKROOT, "swept_up", "limits.json")))
    w = d["hcn_wing"]["windows"]["red"]["rings"]
    h = d["species"]["HCN10"]["by_tex"]
    return dict(r=w["0.0-0.7"]["ratio"], e=w["0.0-0.7"]["ratio_err"], snr=w["0.0-0.7"]["snr_hcn"],
                n12=h["11.584"]["n_lim"], n20=h["20.0"]["n_lim"], m12=h["11.584"]["M_lim"], m20=h["20.0"]["M_lim"])


def mean_density():
    """Mean density of the surrounding gas and the density needed to sweep up M_ej (ambient_mean_density.py)."""
    d = json.load(open(os.path.join(config.WORKROOT, "swept_up", "mean_density.json")))
    mpn = json.load(open(os.path.join(config.WORKROOT, "swept_up", "limits.json")))["swept_mass_per_n"]
    ref = d["reference_density"]
    aces = sorted(v for k, v in ref.items() if k.startswith("ACES"))
    n0, out = ref["Herschel, R_u"], dict(d=d, mpn=mpn)
    out.update(n=n0, ppmap=ref["PPMAP, R_u"], aces=aces, msw=[mpn * n0, mpn * aces[1]],
               need={k: d["required"]["%s|%.0f" % (k, d["r_out_au"])] for k in d["mej"]})
    out["hcn"] = d["hcn"]["cases"]["CS 2-1 profile (red wing)|20.0|%.1f" % d["hcn"]["tex_amb"]]
    out["hcn_red"] = d["hcn"]["cases"]["red wing only, nothing added|20.0|%.1f" % d["hcn"]["tex_amb"]]
    out["rkey"] = "%.0f" % d["r_out_au"]
    return out


def sci0(x):
    """x to two significant figures as an integer, e.g. 3300."""
    return "%d" % (float("%.2g" % x))


def ambient_section(sh):
    """Section 14: density of the surrounding gas from its column (ambient_mean_density.py) and from the swept-up-gas
    limits (swept_up_limits.py)."""
    d = json.load(open(os.path.join(config.WORKROOT, "swept_up", "limits.json")))
    sp, hw = d["species"], d["hcn_wing"]
    t12, t20 = "11.584", "20.0"
    names = {"HCN10": "HCN 1&ndash;0", "HNCO404": "HNCO 4<sub>0,4</sub>&ndash;3<sub>0,3</sub>", "SiO21": "SiO 2&ndash;1",
             "HC3N1110": "HC<sub>3</sub>N 11&ndash;10", "H13COp10": "H<sup>13</sup>CO<sup>+</sup> 1&ndash;0",
             "HN13C10": "HN<sup>13</sup>C 1&ndash;0", "CS21": "CS 2&ndash;1", "SO32": "SO 3<sub>2</sub>&ndash;2<sub>1</sub>"}
    rows = []
    for k in ("HCN10", "HNCO404", "SiO21", "HC3N1110", "H13COp10", "HN13C10"):
        s, w = sp[k], sp[k]["stats"]["win"]
        rows.append([names[k] + (" (red window to +101 km/s only)" if k == "HN13C10" else ""),
                     "%.0f &plusmn; %.0f" % (w["on"], w["sigma"]), "%.1f" % w["snr"], sci(s["x_amb"]),
                     " / ".join("%.3g" % s["by_tex"][t]["M_lim"] for t in ("8.0", t12, t20, "40.0")),
                     "%s / %s" % (sci(s["by_tex"][t12]["n_lim"]), sci(s["by_tex"][t20]["n_lim"]))])
    h, hn = sp["HCN10"], sp["HNCO404"]
    mpn = d["swept_mass_per_n"]
    m_cs, m_so = sp["CS21"]["by_tex"][t12]["M_meas"], sp["SO32"]["by_tex"][t12]["M_meas"]
    mlim12, mlim20 = h["by_tex"][t12]["M_lim"], h["by_tex"][t20]["M_lim"]
    md_sw = mlim20 / 100.0
    m_lo, m_hi = sh["mdust"], 10 * sh["mdust"]
    box = h["f_win_box"]
    red, w75 = hw["windows"]["red"], hw["windows"]["red_75_150"]
    rr = red["rings"]
    pas = [k for k, x in red["sectors"]["hcn"].items() if x["snr"] >= 3]
    cs_sec = [x["snr"] for x in red["sectors"]["cs"].values()]
    blue = sp["HCN10"]["stats"]["blue"]
    redw = sp["HCN10"]["stats"]["red"]
    fac = rr["0.0-0.7"]["W_hcn"] / rr["0.0-0.7"]["W_cs"]
    n_sio_sh = sp["SiO21"]["by_tex"][t12]["n_lim"] * sp["SiO21"]["x_amb"] / 1e-8
    A = mean_density()
    D, rk = A["d"], A["rkey"]
    asec_pc = 8200.0 / 206264.806
    clump = D["combined_linear"]["excess"]["mass"]
    crow = []
    for k, lab in (("battersby36", "Herschel, 36&Prime;, foreground removed (adopted)"), ("higal44", "Herschel (HiGAL), 44&Prime;, total"),
                   ("ppmap12", "PPMAP, 12&Prime;, total")):
        c = D["columns"][k]
        q = [x for x in c["profile"] if x["r"] == c["radii"]["all"]][0]
        crow.append([lab, sci(c["n0"]), "all pixels: %.0f&Prime; (%.1f pc)" % (q["r"], q["r"] * asec_pc), sci(q["n_mean"]), sci(q["density"])])
    for k, lab in (("combined_power", "ACES lines, 3.3&Prime;, power law"), ("combined_linear", "ACES lines, 3.3&Prime;, linear")):
        c = D[k]["uniformity"]
        q = [x for x in c["profile"] if x["r"] == c["radii"]["p95"]][0]
        crow.append([lab, sci(c["n0"]), "95%% of pixels: %.0f&Prime; (%.2f pc)" % (q["r"], q["r"] * asec_pc), sci(q["n_mean"]), sci(q["density"])])
    orow = []
    for k, q in A["need"].items():
        orow.append([k, "%.2g" % q["mass"], sci(q["n"]), "&times;" + sci0(q["n"] / A["n"]),
                     "&times;%s&ndash;%s" % (sci0(q["n"] / A["aces"][1]), sci0(q["n"] / A["aces"][0])),
                     "%.1f" % ((1 + clump / q["mass"]) ** (1 / 3))])
    lf = [D["lines"][k]["fits"]["battersby36"] for k in ("HNCO", "HC3N", "H13CN", "HN13C")]
    n3 = [D["required"]["%s|3000" % k]["n"] / D["required"]["%s|%s" % (k, rk)]["n"] for k in D["mej"]][0]
    r60 = D["columns"]["battersby36"]["radii"]["all"]
    g10 = A["need"]["gas-to-dust 10"]
    g1 = A["need"]["gas-to-dust 1"]
    m9 = [9 * g1["mass"], 9 * g10["mass"]]
    out = f"<h2>14. Surrounding gas: its mean density is {sci(A['n'])}&ndash;{sci(A['aces'][1])} cm<sup>&minus;3</sup>, and sweeping up the ejecta mass would need {sci0(g1['n'] / A['n'])}&ndash;{sci0(A['need']['gas-to-dust 100']['n'] / A['n'])} times the Herschel mean (gas-to-dust 1&ndash;100)</h2>" + md(f"""
A uniform medium of density n(H<sub>2</sub>) swept out to R<sub>out</sub> = {d['r_out_au']:.0f} au gives M<sub>sw</sub> = {sci(mpn, 2)} M<sub>&odot;</sub> &times; n(H<sub>2</sub>)/cm<sup>&minus;3</sup> (&mu; = 2.8).
Two measurements bear on n(H<sub>2</sub>): the column density of the surrounding cloud together with the size over which it is uniform (14a), and the ambient molecules that would appear at the MUBLO velocity if the gas had been swept up (14b, 14c).
""")
    out += "<h3>14a. The column density is uniform over 60&Prime;, which gives a mean density of a few 10<sup>3</sup> cm<sup>&minus;3</sup></h3>" + md(f"""
**Method.** A column density gives a density once a depth is chosen. Where the column stays within a factor of two of its value at the MUBLO out to a projected radius R<sub>u</sub>, the gas shows no concentration on smaller scales on the sky.
R<sub>u</sub> is therefore adopted as the smallest scale on which the mass is concentrated along the line of sight, and the mass in the aperture is divided by the volume of the sphere: n(H<sub>2</sub>) = 3 &lang;N&rang;/(4 R<sub>u</sub>).
""") + table(["column map", "N(H<sub>2</sub>) at the MUBLO (cm<sup>&minus;2</sup>)", "R<sub>u</sub> (column within &times;2)", "&lang;N&rang; inside R<sub>u</sub> (cm<sup>&minus;2</sup>)", "n(H<sub>2</sub>) (cm<sup>&minus;3</sup>)"], crow) + md(f"""
* **Herschel.** Every pixel within {r60:.0f}&Prime; ({r60 * asec_pc:.1f} pc) is within a factor of two of the MUBLO value; beyond that the two neighbouring clouds exceed it. The mean density is {sci(A['n'])} cm<sup>&minus;3</sup>, or {sci(A['ppmap'])} from PPMAP, which includes foreground and background gas.
* **ACES lines at 3.3&Prime;.** Integrated intensities of HNCO, HC<sub>3</sub>N, H<sup>13</sup>CN and HN<sup>13</sup>C (12m + 7m + TP) were smoothed to 36&Prime; and regressed against the Herschel column within 12&prime; of the MUBLO (r = {min(f['corr'] for f in lf):.2f}&ndash;{max(f['corr'] for f in lf):.2f}, scatter {min(f['scatter'] for f in lf):.2f}&ndash;{max(f['scatter'] for f in lf):.2f} dex).
  The relations are power laws with slopes of {min(f['b'] for f in lf):.1f}&ndash;{max(f['b'] for f in lf):.1f}, which compress small-scale contrast. A linear scaling fixed to the 36&Prime; column at the MUBLO conserves mass and keeps the contrast. The two bracket the result: {sci(A['aces'][0])}&ndash;{sci(A['aces'][1])} cm<sup>&minus;3</sup>.
  HCO<sup>+</sup> traces the column less well (r = {D['lines']['HCO+']['fits']['battersby36']['corr']:.2f}) and is left out. ACES covers H<sup>13</sup>CN but not HCN.
* **No compact excess.** At 3.3&Prime; the MUBLO lies in a local minimum of the four lines, so the smaller R<sub>u</sub> there reflects brighter gas around it and not gas concentrated on it.
  One beam on the MUBLO minus the surrounding annulus gives (&minus;{abs(D['combined_linear']['excess']['on']) / 1e22:.1f} &plusmn; {D['combined_linear']['excess']['sigma'] / 1e22:.1f}) &times; 10<sup>22</sup> cm<sup>&minus;2</sup> (linear scaling; the error is the scatter of the same statistic over the inner 60&Prime;). An unresolved clump at the cloud velocities is below {D['combined_power']['excess']['mass']:.0f}&ndash;{clump:.0f} M<sub>&odot;</sub> (3&sigma;).

**Density needed for the swept-up mass to equal the ejecta mass** (dust {D['mdust']:.2f} M<sub>&odot;</sub> times 1 + gas-to-dust, swept out to {d['r_out_au']:.0f} au):

""") + table(["gas-to-dust", "ejecta (M<sub>&odot;</sub>)", "n(H<sub>2</sub>) needed (cm<sup>&minus;3</sup>)", "over the Herschel mean", "over the ACES mean", "largest extent of gas this dense (R<sub>out</sub>)"],
                 [[r[0].replace("gas-to-dust ", "")] + r[1:] for r in orow]) + md(f"""
* **At the mean density the swept-up mass is {A['msw'][0]:.3f}&ndash;{A['msw'][1]:.2f} M<sub>&odot;</sub>**, {100 * A['msw'][0] / g10['mass']:.1f}&ndash;{100 * A['msw'][1] / g1['mass']:.0f}% of the ejecta for gas-to-dust 1&ndash;10. For that range equal masses need {sci0(g1['n'] / A['n'])}&ndash;{sci0(g10['n'] / A['n'])} times the Herschel mean density; a factor of 10<sup>3</sup> or more applies for gas-to-dust above about {1000 * A['n'] * mpn / D['mdust'] - 1:.0f}.
* **The MUBLO would have to have been inside a dense core.** The last column is the radius at which gas of the required density, less the part already swept up, would exceed the {clump:.0f} M<sub>&odot;</sub> clump limit. Such a core would have to end at {orow[1][5]} R<sub>out</sub> for gas-to-dust 10. The data do not exclude a core of about the present size of the MUBLO.
* **Deceleration.** Slowing the ejecta from 1000 to 100 km/s takes nine times the ejecta mass (momentum conserved): {m9[0]:.0f}&ndash;{m9[1]:.0f} M<sub>&odot;</sub> for gas-to-dust 1&ndash;10, from gas at {sci(m9[0] / mpn)}&ndash;{sci(m9[1] / mpn)} cm<sup>&minus;3</sup>, {sci0(m9[0] / mpn / A['n'])}&ndash;{sci0(m9[1] / mpn / A['n'])} times the Herschel mean. At the mean density the surrounding gas has slowed the MUBLO by at most {100 * A['msw'][1] / (A['msw'][1] + g1['mass']):.0f}%.
""") + fig(os.path.join(FIG, "ambient_mean_density.png"),
           "Column density and mean density around the MUBLO (`ambient_mean_density.py`). Left: Herschel N(H<sub>2</sub>). Middle: N(H<sub>2</sub>) from four ACES lines with the linear scaling. White and red contours are 0.5 and 2 times the value at the MUBLO (cross); the dashed circle is 60&Prime;. "
           "Right: mean density 3&lang;N&rang;/(4R) against radius. Red lines are the densities at which the swept-up mass equals the ejecta mass for three gas-to-dust ratios; the green band is the initial density if the HCN of the red wing is swept-up gas (14c; lower edge for a swept radius of 0.7&Prime;, upper edge for R<sub>out</sub>).")
    out += "<h3>14b. HCN 1&ndash;0 is detected in the red wing, mostly at 0.3&ndash;0.7&Prime; to the SE and S</h3>" + md(f"""
HCN is the one ambient tracer the windows detect: {redw['on']:.0f} &plusmn; {redw['sigma']:.0f} K km/s arcsec<sup>2</sup> in the red window ({redw['snr']:.1f}&sigma; against the field; no off-source aperture is higher), and {blue['on']:.0f} &plusmn; {blue['sigma']:.0f} in the blue window.
In the 0.7&Prime; aperture the red-wing spectrum follows CS 2&ndash;1 scaled by {fac:.2f} from +75 to about +180 km/s; inside &minus;40 to +75 km/s HCN is dominated by cloud features (figure, right).

* **Ratio.** N(HCN)/N(CS) = {rr['0.0-0.7']['ratio']:.3f} &plusmn; {rr['0.0-0.7']['ratio_err']:.3f} in the red window (T<sub>ex</sub> = {hw['tex']:.0f} K and CS opacity factor {hw['tau_factor']:.2f}, as in `tab_limits.tex`): {rr['0.0-0.3']['ratio']:.3f} &plusmn; {rr['0.0-0.3']['ratio_err']:.3f} within 0.3&Prime; and {rr['0.3-0.7']['ratio']:.3f} &plusmn; {rr['0.3-0.7']['ratio_err']:.3f} at 0.3&ndash;0.7&Prime;.
  The section 13 filter over the whole profile gives &lt; 0.094. The wing measurement replaces it in `tab_limits.tex`. Relative to the surrounding cloud (HCN/CS = 3.0) HCN is about {3.0 / rr['0.0-0.7']['ratio']:.0f} times weaker, so the deficit stands; it is now a measured ratio rather than a limit.
* **Distribution.** In +75 to +150 km/s the HCN radial profile peaks at about 0.35&Prime; with a central dip, while CS peaks at the centre. The flux-weighted mean radius within 1&Prime; is {w75['hcn']['mean_r']:.2f}&Prime;.
  If HCN were distributed like CS, the expected value would be {w75['null']['mean_r'][0]:.2f} &plusmn; {w75['null']['mean_r'][1]:.2f}&Prime;, and {100 * w75['hcn']['f03']:.0f}% of the flux would lie inside 0.3&Prime; against {100 * w75['null']['f03'][0]:.0f} &plusmn; {100 * w75['null']['f03'][1]:.0f}%.
  Those expected values come from the CS map scaled to the HCN flux plus noise patches cut from the HCN field. None of {w75['n_null']} overlapping patches is as extended, but only about {w75['n_indep']:.0f} of them are independent, so p &lesssim; {1 / w75['n_indep']:.2f}.
  Over the whole red window the numbers are {red['hcn']['mean_r']:.2f}&Prime; against {red['null']['mean_r'][0]:.2f} &plusmn; {red['null']['mean_r'][1]:.2f}&Prime; (p = {red['p']['mean_r']:.3f}) and {100 * red['hcn']['f03']:.0f}% against {100 * red['null']['f03'][0]:.0f} &plusmn; {100 * red['null']['f03'][1]:.0f}% (p = {red['p']['f03']:.3f}).
  In 45&deg; sectors of the 0.3&ndash;0.7&Prime; annulus, HCN reaches S/N &ge; 3 only at PA {' and '.join(pas)}&deg; (SE to S). CS is at {min(cs_sec):.0f}&ndash;{max(cs_sec):.0f}&sigma; in every sector. The dense side of the dust shell is at PA &asymp; 75&deg; (section 3), not where the HCN is.
* **Comparison with the earlier annulus test.** The paper section "Is HCN present around the source rather than on it?" found &le; 2.6&sigma; over the broad component.
  It used annuli of 0&ndash;0.5&Prime; and 0.5&ndash;1&Prime; with a window of 60&ndash;220 km/s, so the 0.3&ndash;0.7&Prime; arc is split between two annuli and part of the cloud velocities is included. The two measurements differ in aperture and window; this one is the more sensitive to an arc at the CS edge.
* **Two readings, not separated by the data in hand.** (1) The HCN is in the ejecta with an abundance that rises outward (HCN/CS &asymp; 0.1 at the edge, &lesssim; 0.06 inside).
  (2) It is surrounding gas swept up or entrained at the outer edge. With the ambient abundance, the measured HCN corresponds to {h['by_tex'][t12]['M_meas']:.1f}&ndash;{h['by_tex'][t20]['M_meas']:.1f} M<sub>&odot;</sub> for T<sub>ex</sub> = 11.6&ndash;20 K, from gas {sci0(h['by_tex'][t12]['n_meas'] / mean_density()['n'])}&ndash;{sci0(h['by_tex'][t20]['n_meas'] / mean_density()['n'])} times denser than the mean of 14a (14c), and its one-sided position (SE&ndash;S, receding side) would mark where that gas is densest.
  At the ambient composition the other tracers would lie at least {min(sp[k]['by_tex'][t12]['M_lim'] for k in ('HNCO404', 'SiO21', 'HC3N1110', 'H13COp10', 'HN13C10')) / h['by_tex'][t12]['M_meas']:.0f} times below their limits, so they cannot test reading (2).
""") + fig(os.path.join(FIG, "hcn_wing_morphology.png"),
           "HCN 1&ndash;0 against CS 2&ndash;1 in the red wing (`swept_up_limits.py`). Left two panels: integrated intensity over +75 to +150 km/s in units of the field scatter (0.25&Prime; beam), with contours at 3, 5, 8 and 16&sigma;. "
           "The green contour is half the CS peak, and the dotted circles are 0.3&Prime; and 0.7&Prime;. Third panel: azimuthal means normalised to their peaks. "
           "Right: 0.7&Prime; aperture spectra in 18 km/s bins, with CS scaled to the HCN red-window sum; grey bands are the windows used.")
    HC = D["hcn"]["cases"]
    ta = "%.1f" % D["hcn"]["tex_amb"]
    crows = []
    for nm, lab in (("red wing only, nothing added", "none: red wing only"), ("CS 2-1 profile (red wing)", "CS 2&ndash;1 profile (adopted)"),
                    ("SO 3-2 profile (red wing)", "SO 3<sub>2</sub>&ndash;2<sub>1</sub> profile"), ("box, V = 60 km/s (red wing)", "thin shell, box profile, V = 60 km/s"),
                    ("box, V = 130 km/s (red wing)", "thin shell, box profile, V = 130 km/s")):
        x = HC["%s|20.0|%s" % (nm, ta)]
        crows.append([lab, "%.0f &plusmn; %.0f" % (x["w"], x["w_err"]), "%.2f &plusmn; %.2f" % (x["mass"], x["mass_err"]),
                      sci(x["density"][rk]), sci(x["density"]["5740"]), "&times;" + sci0(x["density"][rk] / A["n"])])
    hc, hr = A["hcn"], A["hcn_red"]
    mt = [HC["CS 2-1 profile (red wing)|20.0|%s" % t]["mass"] for t in ("5.0", "20.0")]
    out += f"<h3>14c. Read as swept-up gas, the HCN is {hc['mass']:.1f} M<sub>&odot;</sub> from gas at {sci(hc['density'][rk])} cm<sup>&minus;3</sup></h3>" + md(f"""
If the swept gas keeps the composition of the surrounding cloud, it carries X<sub>amb</sub> M<sub>sw</sub>/(&mu; m<sub>H</sub>) molecules of each species at the MUBLO velocity. Emission in an ambient tracer then bounds M<sub>sw</sub> from above, and if the HCN of 14b is all swept-up gas it also gives M<sub>sw</sub> itself.

* **Ambient abundances.** The ACES columns of section 13 (annulus 10&ndash;50&Prime;, |v &minus; 45| &lt; 60 km/s, thin LTE at 11.6 K; HCN is H<sup>13</sup>CN &times; 25) divided by N(H<sub>2</sub>) = {sci(d['nh2_amb'], 2)} cm<sup>&minus;2</sup>, the median of the HiGAL source-only column map (36&Prime;) in the same annulus.
  Herschel counts gas at all velocities and ACES only near 45 km/s, so these abundances are probably too low; the density limits scale as 1/X<sub>amb</sub> and are conservative in this respect.
* **Measurement.** A 0.7&Prime; aperture, which contains the beam-convolved shell (R<sub>out</sub> = {d['r_out_au'] / 8200:.3f}&Prime;, beam 0.25&Prime;), on the 18&Prime; Band 3 cubes of section 13, summed over &minus;140 to &minus;40 and +75 to +230 km/s only.
  The surrounding cloud fills &minus;60 to +75 km/s with narrow emission and resolved-out negative bowls, which cancel broad emission in a sum over the whole line; that is why the section 13 HCN result is a limit.
  The noise is the scatter of the same aperture at about {sp['HCN10']['stats']['win']['n_off']} positions 2&ndash;8&Prime; away (1.2&ndash;1.9 times the thermal noise for HCN, SiO and CS).
* **Window fraction.** A shell moving with the ejecta puts into the windows the same fraction of its emission as CS 2&ndash;1 does, F = {h['f_win_cs']:.2f}. A thin shell with a box profile at V = 60 / 100 / 130 km/s gives {box['60.0']:.2f} / {box['100.0']:.2f} / {box['130.0']:.2f}; at 60 km/s the limits are {h['f_win_cs'] / box['60.0']:.1f} times looser.

**If the HCN is swept-up gas: its mass and the initial density.** Thin LTE at T<sub>ex</sub> = 20 K (about the temperature of the MUBLO gas, with the compressed gas taken as dense enough to thermalise HCN), the ambient HCN abundance above, and three ways to add the undetected low-velocity HCN:

""") + table(["low-velocity HCN from", "total (K km/s arcsec<sup>2</sup>)", "M<sub>sw</sub> (M<sub>&odot;</sub>)", "initial n(H<sub>2</sub>), R<sub>out</sub> (cm<sup>&minus;3</sup>)", "same, 0.7&Prime; radius", "R<sub>out</sub> value over the Herschel mean"], crows) + md(f"""
* **This is a lower limit on the density in that reading**: optical depth in HCN, or HCN lost in the shock or onto grains, would raise the mass. The red wing alone, with nothing added, gives {hr['mass']:.2f} M<sub>&odot;</sub> and {sci(hr['density'][rk])} cm<sup>&minus;3</sup>. If the HCN is in the ejecta instead (14b, reading 1) there is no lower limit.
* **Excitation of the calibration.** Converting the ambient H<sup>13</sup>CN at 5 or 20 K instead of {D['hcn']['tex_amb']:.1f} K gives {mt[0]:.1f} or {mt[1]:.2f} M<sub>&odot;</sub>.
* **Against 14a.** The adopted value is {sci0(hc['density'][rk] / A['n'])} times the Herschel mean density and {sci0(hc['density'][rk] / A['aces'][1])}&ndash;{sci0(hc['density'][rk] / A['aces'][0])} times the ACES one. Gas this dense could extend to {D['hcn']['max_radius_ratio']:.1f} R<sub>out</sub> before exceeding the clump limit of 14a.
* **Against the ejecta.** The swept-up mass would equal the ejecta mass only for gas-to-dust near {hc['mass'] / D['mdust'] - 1:.0f}. For gas-to-dust 10 it is {100 * hc['mass'] / g10['mass']:.0f}% of the ejecta.

**Upper limits from all ambient tracers.**

""") + table(["line", "window sum (K km/s arcsec<sup>2</sup>)", "S/N (field)", "X<sub>amb</sub>", "M<sub>sw</sub> limit (M<sub>&odot;</sub>), T<sub>ex</sub> 8 / 11.6 / 20 / 40 K", "n(H<sub>2</sub>) limit (cm<sup>&minus;3</sup>), 11.6 / 20 K"], rows) + md(f"""
Limits are the measured window sum (if positive) plus 3&sigma;, divided by F.

* **HCN sets the upper limit: n(H<sub>2</sub>) &lt; {sci(h['by_tex'][t12]['n_lim'])}&ndash;{sci(h['by_tex'][t20]['n_lim'])} cm<sup>&minus;3</sup>** for T<sub>ex</sub> = 11.6&ndash;20 K ({sci(h['by_tex']['8.0']['n_lim'])} at 8 K, {sci(h['by_tex']['40.0']['n_lim'])} at 40 K), that is at most {mlim12:.1f}&ndash;{mlim20:.1f} M<sub>&odot;</sub> of swept-up ambient gas.
  The HCN limit includes the HCN that is detected in the red window (14b).
* **HNCO allows {sci(hn['by_tex'][t12]['n_lim'])}&ndash;{sci(hn['by_tex'][t20]['n_lim'])} cm<sup>&minus;3</sup>.** Its ambient abundance is {h['x_amb'] / hn['x_amb']:.0f} times below that of HCN and its line is weaker per molecule, so a non-detection at similar noise allows about {hn['by_tex'][t12]['n_lim'] / h['by_tex'][t12]['n_lim']:.0f} times more gas. SiO, HC<sub>3</sub>N, H<sup>13</sup>CO<sup>+</sup> and HN<sup>13</sup>C allow 10<sup>7</sup> cm<sup>&minus;3</sup> or more.
* **CS and SO are not swept-up ambient gas.** The CS 2&ndash;1 window emission would need {m_cs:.0f} M<sub>&odot;</sub> of ambient-composition gas (n(H<sub>2</sub>) &asymp; {sci(m_cs / mpn)}), and SO {m_so:.0f} M<sub>&odot;</sub> ({sci(m_so / mpn)}), far above the HCN limit. The CS and SO are in the ejecta; this is independent of the mass argument of section 6.
* **Swept-up dust.** At the HCN limit (20 K) and an ambient gas-to-dust ratio of 100, swept-up dust is at most {md_sw:.3f} M<sub>&odot;</sub>, {100 * md_sw / sh['mdust']:.0f}% of the {sh['mdust']:.2f} M<sub>&odot;</sub> fitted in section 2. Sweeping up the whole dust mass would need n(H<sub>2</sub>) &asymp; {sci(100 * sh['mdust'] / mpn)} cm<sup>&minus;3</sup>.
* **Deceleration.** For {m_lo:.1f}&ndash;{m_hi:.1f} M<sub>&odot;</sub> of ejecta gas (gas-to-dust 1&ndash;10), {mlim12:.1f} M<sub>&odot;</sub> swept up would slow the shell to V/V<sub>0</sub> = {m_lo / (m_lo + mlim12):.2f}&ndash;{m_hi / (m_hi + mlim12):.2f} (momentum conserved). HCN therefore allows a slow-down by a factor of at most about {(m_lo + mlim12) / m_lo:.0f}, not by ten, if the swept gas kept its molecules.
""")
    out += "<h3>14d. What these numbers depend on</h3>" + md(f"""
* **Depth of the cloud (14a).** The depth is taken equal to R<sub>u</sub>. A sheet seen face-on would be thinner, and denser by R<sub>u</sub>/depth. In the other direction, the ambient lines show two groups of velocities (about &minus;30 to 0 and 35 to 80 km/s), so the column includes more than one cloud and each is less dense than quoted.
* **Molecules in the shocked gas.** At 60&ndash;130 km/s the shock into molecular gas is J-type and dissociates the molecules. They re-form behind the shock, H<sub>2</sub> on grains in roughly 10<sup>9</sup>/n(H<sub>2</sub>) yr (approx.).
  That is shorter than the 140&ndash;310 yr age once the cooled gas is compressed above about 10<sup>7</sup> cm<sup>&minus;3</sup>. HCN, SiO and HNCO are often enhanced, not depleted, in shocked Galactic Centre gas (approx.).
  The limit assumes ambient abundances in the swept gas and loosens by the factor by which HCN is depleted there. If SiO were enhanced as in shocked gas (X = 10<sup>&minus;8</sup> against {sci(sp['SiO21']['x_amb'])}), the SiO limit alone would be {sci(n_sio_sh)} cm<sup>&minus;3</sup>.
* **Radius.** For a fixed mass n &prop; R<sup>&minus;3</sup>, for the limits, the required densities and the HCN value alike. R<sub>out</sub> comes from the 15 K shell + envelope fit (section 2); 3000 au instead would raise them by {n3:.1f}, and 0.7&Prime; (5740 au), the outer edge of the HCN, would lower them by {(5740 / d['r_out_au']) ** 3:.1f}.
* **Excitation.** Thin LTE with T<sub>ex</sub> = 8&ndash;40 K. Subthermal HCN at 10<sup>5</sup>&ndash;10<sup>6</sup> cm<sup>&minus;3</sup> is covered by the low end.
* **Molecules or not.** The mean density and the required densities of 14a do not depend on the chemistry of the swept gas. The HCN numbers of 14c do.

**Reproduce:** `species_matched_filter.py` (wide cubes) &rarr; `swept_up_limits.py` &rarr; `work/swept_up/limits.json`, `png_figures/hcn_wing_morphology.png` &rarr; `ambient_mean_density.py` &rarr; `work/swept_up/mean_density.json`, `png_figures/ambient_mean_density.png`; `make_tables.py` writes the HCN entry of `tab_limits.tex` and the `\\HCNwing...` and `\\AmbNmax...` macros.
""")
    return out, d


def fcps_npix(imf):
    """Side of the matched cubes in pixels (the filter is slid over WIDE_NPIX - side + 1 positions per axis)."""
    from astropy.io import fits
    return fits.getheader(os.path.join(imf.MATCHED, "B3_spw29_full_matched.fits"))["NAXIS1"]


def sci(x, nd=1):
    """x as HTML scientific notation, e.g. 7.4 &times; 10<sup>5</sup>."""
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(m, nd) >= 10:
        m, e = m / 10, e + 1
    return "%.*f &times; 10<sup>%s</sup>" % (nd, m, str(e).replace("-", "&minus;"))


def lvg_text(st2, diag, lname):
    """Section 3a paragraph on the PS / PSL LVG fits and the density test (psl_lvg_diag.pkl)."""
    a, b = st2[("PSL", "lte_free")], st2[("PSL", "lvg_free")]
    pa, pb = a["par"], b["par"]
    ps = st2.get(("PS", "lvg_free"))
    t = (f"**LVG.** The PSL LVG fit (`fit3d_psl.log`, {b['seconds'] / 3600:.1f} h) fits the lines worse than LTE (line &chi;&sup2; {b['chi2_lines']:.0f} against {a['chi2_lines']:.0f}) "
         f"and puts gas-to-dust at the upper bound of its range, {10 ** pb['log_gtd']:.0f}"
         + (f", as the PS LVG fit also did (line &chi;&sup2; {ps['chi2_lines']:.0f}, gas-to-dust {10 ** ps['par']['log_gtd']:.0f})" if ps else "") + ". "
         f"For PSL the column products change little between the two treatments (gas-to-dust &times; X(SO) {sci(10 ** (pb['log_gtd'] + pb['log_x_so']))} against {sci(10 ** (pa['log_gtd'] + pa['log_x_so']))} in LTE; "
         f"CS {sci(10 ** (pb['log_gtd'] + pb['log_x_cs']))} against {sci(10 ** (pa['log_gtd'] + pa['log_x_cs']))}), and neither does the velocity law; "
         f"&sigma;<sub>turb</sub> rises from {pa['sigma_turb']:.1f} to {pb['sigma_turb']:.0f} km/s and the shell axis tilts from i = {('%.0f' % pa['incl']).replace('-', '&minus;')}&deg; to {('%.0f' % pb['incl']).replace('-', '&minus;')}&deg;. "
         "Every line fits worse in LVG")
    if diag is None:
        return t + "."
    lte, lv = diag[("line", "lte_free")], diag[("line", "lvg_free")]
    worst = max(lv, key=lambda n: lv[n] - lte[n])
    n50, n10, n90 = diag["n_pct"][50], diag["n_pct"][10], diag["n_pct"][90]
    nc = diag["ncrit"]
    hi = [nc[k] for k in ("SO8877", "CS76")]
    lo = [nc[k] for k in ("SO32", "CS21", "SO2211")]
    c10, c15, c20 = (diag[("shift", "lvg_free", d)] for d in (0.0, 0.5, 1.0))
    g0 = pb["log_gtd"]
    gbest = float("%.1g" % 10 ** (g0 + 0.5))
    t += (f", most of all {lname[worst]} ({lte[worst]:.0f} &rarr; {lv[worst]:.0f}). "
          f"At gas-to-dust {10 ** g0:.0f} the mass-weighted median n(H<sub>2</sub>) is {sci(n50)} cm<sup>&minus;3</sup> (10&ndash;90%: {sci(n10)}&ndash;{sci(n90)}), "
          f"below the optically thin critical densities of SO 8<sub>8</sub>&ndash;7<sub>7</sub> and CS 7&ndash;6 at T<sub>gas</sub> = {pb['t_gas']:.0f} K ({sci(min(hi))}&ndash;{sci(max(hi))}) "
          f"and above those of the 3 mm lines ({sci(min(lo))}&ndash;{sci(max(lo))}), so in LVG the 0.9 mm lines are subthermal in most of the mass. "
          f"Raising gas-to-dust past the bound with the products held fixed and every other parameter at the LVG solution (a one-dimensional cut, not a refit) lowers the line &chi;&sup2; "
          f"from {c10[0]:.0f} to {c15[0]:.0f} at {10 ** (g0 + 0.5):.0f} and {c20[0]:.0f} at {10 ** (g0 + 1):.0f} (CS 7&ndash;6: {c10[1]['CS76']:.0f}, {c15[1]['CS76']:.0f}, {c20[1]['CS76']:.0f}), "
          f"so in this model the lines prefer gas-to-dust of about {gbest:.0f}, above the 1&ndash;10 prior, and even there they fit worse than LTE. "
          "Taken with the prior, this indicates gas denser than the smooth dust-scaled model at gas-to-dust &le; 10, for example clumped gas with a small volume filling factor, "
          f"rather than a measured gas-to-dust ratio of {gbest:.0f}; these fits cannot distinguish the two (the clumped LVG fits in the follow-up below test the first). "
          f"LTE evaluated at the LVG solution gives {diag[('shift', 'lte_free', 0.0)][0]:.0f} (against {a['chi2_lines']:.0f} at the LTE solution), so the two solutions are not interchangeable even though their products are similar.")
    return t


def pstl_section():
    """Section 3a addendum: PS with a thin limb and / or a dust temperature gradient (fit3d_extra.py, plot_pstl_dust.py).

    Returns (html, info).
    """
    cmp = pickle.load(open(os.path.join(DM, "pstl_dust_compare.pkl"), "rb"))
    ps, pst, psl, pslt = (cmp[k] for k in ("PS", "PST", "PSL", "PSLT"))
    what = {"PS": "&ndash;", "PST": "T<sub>d</sub>(r)", "PSL": "thin limb", "PSLT": "limb + T<sub>d</sub>(r)"}
    rows = []
    for k in ("PS", "PST", "PSL", "PSLT"):
        s, rg = cmp[k], cmp[k]["region"]
        rows.append([k, what[k], "%d" % s["npar"], "%.0f" % s["chi2"], "&ndash;" if k == "PS" else ("%+.0f" % (s["chi2"] - ps["chi2"])).replace("-", "&minus;"),
                     "%.0f" % rg["arc"][0], "%.0f" % rg["centre"][0], "%.0f" % rg["rest"][0], "%.2f" % s["M_d"], "%.0f" % s["L"]])
    nreg = {r: ps["region"][r][1] for r in ("arc", "centre", "rest")}
    L, S, T = psl["sol"], ps["sol"], pst["sol"]
    cap = np.degrees(np.arccos(1 - 1 / L["kap_l"]))
    td = pst["T_d"]
    zs = psl["sector"]

    def pm(x):
        return ("%+.1f" % x).replace("-", "&minus;")
    out = md(f"""
**Thin limb and dust temperature gradient (PSL, PST, PSLT).** PS leaves two patterns in the figure above: the narrow ENE arc, too faint in the model in both bands,
and, over most of the rest, a model that is too faint in B7 and too bright in B9, as expected if the outer dust is colder than 15 K. Two additions to PS test them,
each fitted to the dust alone and started from the PS solution (`model3d_extra.py`, `fit3d_extra.py --dust-only`, `plot_pstl_dust.py`).
**PSL** adds a thin limb: a Gaussian shell exp(&minus;(r &minus; R<sub>l</sub>)&sup2;/2w<sub>l</sub>&sup2;) confined to a cap exp(&kappa;(cos &gamma;<sub>l</sub> &minus; 1)) about its own axis, holding a fraction f<sub>l</sub> of the mass (6 parameters).
**PST** replaces the uniform 15 K by T<sub>d</sub> = T<sub>0</sub> (r / 2500 au)<sup>&minus;q</sup>, with q between &minus;0.5 (external heating) and +0.5 (about the steepest an internally heated envelope gives),
integrated cell by cell along the line of sight (2 parameters; B9 reaches &tau; &asymp; 1 at the centre). **PSLT** has both.
Regions: arc = 0.15&ndash;0.45&Prime; at PA 30&ndash;120&deg;; compact source = r &lt; 0.15&Prime;. L<sub>dust</sub> is the power the model's T<sub>d</sub> field radiates, 4&pi; &Sigma; m &int;&kappa;B dv, with the same opacity.
""")
    out += table(["", "addition", "N<sub>par</sub> (dust)", "dust &chi;&sup2; (728)", "&Delta;&chi;&sup2; vs PS", "arc &chi;&sup2; (%d px)" % nreg["arc"],
                  "compact source &chi;&sup2; (%d px)" % nreg["centre"], "rest &chi;&sup2; (%d px)" % nreg["rest"], "M<sub>dust</sub> (M<sub>&odot;</sub>)", "L<sub>dust</sub> (L<sub>&odot;</sub>)"], rows)
    out += md(f"""
* **The limb accounts for most of the gain.** PSL lowers the dust &chi;&sup2; by {ps['chi2'] - psl['chi2']:.0f} for six parameters: the arc from {ps['region']['arc'][0]:.0f} to {psl['region']['arc'][0]:.0f}, the rest from {ps['region']['rest'][0]:.0f} to {psl['region']['rest'][0]:.0f}.
  The limb lies at R<sub>l</sub> = {L['r_l']:.0f} au ({L['r_l'] / 8200:.2f}&Prime;), axis PA {L['psi_l']:.0f}&deg; tilted {abs(L['incl_l']):.0f}&deg; {'away from' if L['incl_l'] < 0 else 'toward'} the observer, with a cap half-width of {cap:.0f}&deg; (density down by e)
  and f<sub>l</sub> = {L['f_l']:.2f} of the dust mass ({L['f_l'] * psl['M_d']:.3f} M<sub>&odot;</sub>). Its width runs to the {L['w_l']:.0f} au lower bound, below the 125 au cell; the follow-up tests below show that PSL does not constrain the width from below, and that with the emission north of the limb modelled the width is about 290 au.
  The main shell's inner edge moves out to the limb (R<sub>in</sub> = {L['r_in']:.0f} au, against {S['r_in']:.0f} au in PS) and its smooth modulation weakens (A = {S['amp_ps']:.2f} &rarr; {L['amp_ps']:.2f}), so the one-sidedness is now carried mostly by the limb.
* **The temperature gradient is not separated from the density.** PST gains {ps['chi2'] - pst['chi2']:.0f} for two parameters, none of it in the arc, with q at its upper bound ({T['q_d']:.2f}):
  T<sub>d</sub> = {td[500.0]:.0f} K at 500 au, {td[2500.0]:.0f} K at 2500 au and {td[4000.0]:.0f} K at 4000 au. It also moves mass out of the interior (f<sub>int</sub> {S['f_int']:.2f} &rarr; {T['f_int']:.2f}) and raises M<sub>dust</sub> by {100 * (pst['M_d'] / ps['M_d'] - 1):.0f}%,
  because in B3 and B7 (close to Rayleigh&ndash;Jeans at these temperatures) brightness scales roughly as T<sub>d</sub> times column; three bands with a fixed opacity slope do not separate the two.
  With q allowed up to 1.5 (`fit3d_pstl_dust_q15.log`) PST and PSLT both ran to q = 1.5, with T<sub>d</sub> &asymp; 90&ndash;100 K at 1000 au and 1.4&ndash;2.7 &times; 10<sup>4</sup> L<sub>&odot;</sub> radiated (PST also above the 24 &micro;m ceiling), so the unbounded gradient is unphysical.
  In PSLT the gradient adds &Delta;&chi;&sup2; = {psl['chi2'] - pslt['chi2']:.0f} to PSL, again at q = 0.5, and raises the radiated power to {pslt['L']:.0f} L<sub>&odot;</sub>, about twice the 10&ndash;25 L<sub>&odot;</sub> of 11a;
  PS, PST and PSL radiate {min(ps['L'], pst['L'], psl['L']):.0f}&ndash;{max(ps['L'], pst['L'], psl['L']):.0f} L<sub>&odot;</sub>, already at the top of that range. All four are far below the Spitzer/Herschel ceilings.
  The outer B7/B9 offset is consistent with colder outer dust (mean residual away from the arc and compact source: PS {pm(ps['rest_mean']['B7'])} in B7, {pm(ps['rest_mean']['B9'])} in B9; PST {pm(pst['rest_mean']['B7'])}, {pm(pst['rest_mean']['B9'])}),
  and the gradient removes most of it, but q runs to its bound and the same offset could come from a different opacity slope, which these fits hold fixed.
""")
    info = dict(psl=psl, pst=pst, pslt=pslt, ps=ps, cap=cap)
    st2, sect = {}, {}
    for k, fn in (("PS", "fit3d_results_ps_amin-2p5.pkl"), ("PSL", "fit3d_results_psl.pkl"), ("PSLT", "fit3d_results_pslt.pkl")):
        if os.path.exists(os.path.join(DM, fn)):
            res = pickle.load(open(os.path.join(DM, fn), "rb"))
            for f in res["fits"]:
                st2[(k, f["exc"])] = dict(f, par=dict(zip(f["names"], f["theta"])))
                # line chi2 per sector and per line, from the stored predictions
                for name, spec in res["obs"]["lines"].items():
                    for s, v in spec.items():
                        z = (v["val"] - np.asarray(f["pred"]["lines"][name][s])) / v["err"]
                        sect[(k, f["exc"], name, s)] = float((z ** 2).sum())
    if ("PSL", "lte_free") in st2 and ("PS", "lte_free") in st2:
        rows = []
        for (k, e), f in sorted(st2.items(), key=lambda kv: (("PS", "PSL", "PSLT").index(kv[0][0]), kv[0][1])):
            p = f["par"]
            lte = e.startswith("lte")
            rows.append([k, e.replace("_free", "").upper(), "%.0f" % f["chi2_dust"], "%.0f / %d" % (f["chi2_lines"], f["n_lines"]), "%.0f" % (f["chi2_dust"] + f["chi2_lines"]),
                         "&ndash;" if lte else "%.1f%s" % (10 ** p["log_gtd"], " (bound)" if p["log_gtd"] > 0.995 else ""), "%.1e" % 10 ** (p["log_gtd"] + p["log_x_so"]), "%.1e" % 10 ** (p["log_gtd"] + p["log_x_cs"]),
                         "V &prop; r<sup>%.2f</sup>, %.0f km/s at 2500 au" % (-p["wind_a"], p["v0"]), "%.1f" % p["sigma_turb"], "%.1f" % p["t_gas"]])
        a, b = st2[("PS", "lte_free")], st2[("PSL", "lte_free")]
        pa, pb = a["par"], b["par"]
        lvg = ("PSL", "lvg_free") in st2
        dfile = os.path.join(DM, "psl_lvg_diag.pkl")
        diag = pickle.load(open(dfile, "rb")) if lvg and os.path.exists(dfile) else None

        def by(key, kind):
            idx = {"sector": 3, "line": 2}[key]
            tot = {}
            for kk, v in sect.items():
                if kk[0] == kind and kk[1] == "lte_free":
                    tot[kk[idx]] = tot.get(kk[idx], 0.0) + v
            return tot
        ds = {s: by("sector", "PSL")[s] - by("sector", "PS")[s] for s in by("sector", "PS")}
        dl = {n: by("line", "PSL")[n] - by("line", "PS")[n] for n in by("line", "PS")}
        sbest = min(ds, key=ds.get)
        lname = {"SO32": "SO 3&ndash;2", "SO8877": "SO 8&ndash;7", "CS21": "CS 2&ndash;1", "CS76": "CS 7&ndash;6", "SO2211": "SO 2<sub>2</sub>&ndash;1<sub>1</sub>", "S34O32": "<sup>34</sup>SO 3&ndash;2"}
        lworst = max(by("line", "PSL"), key=by("line", "PSL").get)
        out += md(f"""
* **Lines (stage 2: dust structure, limb and T<sub>d</sub> frozen; shell axis, abundances, velocity law, &sigma;<sub>turb</sub> and T<sub>gas</sub> free; same {b['n_lines']} sector-spectrum bins as above).**
""")
        out += table(["", "excitation", "dust &chi;&sup2;", "line &chi;&sup2; / N", "total", "gas-to-dust", "X(SO) &times; g/d", "X(CS) &times; g/d", "velocity law", "&sigma;<sub>turb</sub> (km/s)", "T<sub>gas</sub> (K)"], rows)
        out += md(f"""
  In LTE the lines depend on the gas-to-dust ratio only through the products gas-to-dust &times; X, which set the SO and CS column per unit dust mass
  (raising gas-to-dust by 10<sup>0.5</sup> and lowering both X by the same factor changes the PSL SO 8&ndash;7 cube by 2 &times; 10<sup>&minus;16</sup> K), so the table gives the products and no gas-to-dust ratio for LTE.
  In LTE, PSL has the lowest dust + line total of the models inside the luminosity budget ({b['chi2_dust'] + b['chi2_lines']:.0f}, against {a['chi2_dust'] + a['chi2_lines']:.0f} for PS).
  PSLT is lower again ({st2[('PSLT', 'lte_free')]['chi2_dust'] + st2[('PSLT', 'lte_free')]['chi2_lines']:.0f}) but radiates about twice the budget; its lines move the shell axis from i = {pslt['sol']['incl']:.0f}&deg; to &minus;{abs(st2[('PSLT', 'lte_free')]['par']['incl']):.0f}&deg; at a cost of {st2[('PSLT', 'lte_free')]['chi2_dust'] - pslt['chi2']:.0f} in dust &chi;&sup2;.
  PSL's line &chi;&sup2; ({b['chi2_lines']:.0f}) is {a['chi2_lines'] - b['chi2_lines']:.0f} below PS but still above the sphere's 1618. {-ds[sbest]:.0f} of that gain is in the {sbest} sector, spread over all lines,
  and the largest single-line gain is {lname[min(dl, key=dl.get)]} ({-min(dl.values()):.0f}); the lines still do not separate the geometries.
  The velocity law stays near homologous (V &prop; r<sup>{-pb['wind_a']:.2f}</sup>, {pb['v0']:.0f} km/s at 2500 au), with &sigma;<sub>turb</sub> {pb['sigma_turb']:.1f} km/s against {pa['sigma_turb']:.1f} in PS.
  The SO column per unit dust changes by {100 * abs(10 ** (pb['log_gtd'] + pb['log_x_so'] - pa['log_gtd'] - pa['log_x_so']) - 1):.0f}% from PS to PSL.
  {lvg_text(st2, diag, lname) if lvg else 'The LVG fit of PSL, which can separate gas-to-dust from X through the density dependence of the excitation, is running (`fit3d_psl.log`).'}

* **What still fails.** PSL has dust &chi;&sup2;/N = {psl['chi2'] / 728:.1f} and line &chi;&sup2;/N = {b['chi2_lines'] / b['n_lines']:.1f}, so it is not statistically acceptable either.
  In mean residuals over 45&deg; &times; 0.1&Prime; sectors, the largest dust misfits are:
  north of the limb (PA 0&ndash;45&deg;) B7 is under-predicted at 0.3&ndash;0.4&Prime; (z = {pm(zs['B7'][(0.3, 0.4, 0)])}; B9 {pm(zs['B9'][(0.3, 0.4, 0)])}) and both bands at 0.4&ndash;0.5&Prime; (B7 {pm(zs['B7'][(0.4, 0.5, 0)])}, B9 {pm(zs['B9'][(0.4, 0.5, 0)])}), so column is missing there;
  east of the limb (PA 45&ndash;135&deg;, 0.4&ndash;0.5&Prime;) B7 is under-predicted ({pm(zs['B7'][(0.4, 0.5, 45)])}, {pm(zs['B7'][(0.4, 0.5, 90)])}) and B9 over-predicted ({pm(zs['B9'][(0.4, 0.5, 45)])}, {pm(zs['B9'][(0.4, 0.5, 90)])}), the colour of dust colder than the model;
  B9 is also over-predicted to the NE beyond 0.5&Prime; ({pm(zs['B9'][(0.5, 0.65, 0)])}, {pm(zs['B9'][(0.5, 0.65, 45)])}) and just inside the limb at PA 0&ndash;45&deg; ({pm(zs['B9'][(0.15, 0.3, 0)])});
  away from the arc and compact source the mean residual is {pm(psl['rest_mean']['B7'])} in B7 and {pm(psl['rest_mean']['B9'])} in B9 (PS: {pm(ps['rest_mean']['B7'])}, {pm(ps['rest_mean']['B9'])}), so the limb does not remove the B7/B9 colour offset.
  {lname[lworst]} carries the largest share of the line &chi;&sup2; ({by('line', 'PSL')[lworst]:.0f} of {b['chi2_lines']:.0f}).
""")
        info.update(st2=st2, lte=b, lte_ps_total=a['chi2_dust'] + a['chi2_lines'])
    out += fig(os.path.join(FIG, "pstl_dust_compare.png"),
               "B7 (top) and B9 (bottom) dust on the fitted pixels: data, then (data &minus; model)/error (&plusmn;5) for PS, PST (radial T<sub>d</sub>), PSL (thin limb) and PSLT (both), "
               "from their stage-1 dust-only fits, and ring means of data and models. East to the left; cross: adopted centre.")
    return out, info


def pslx_section(pstl):
    """Section 3a follow-up to PSL: second limb or clumps (PSL2, PSLK), free opacity slope (PSLB, PSLTB), limb width."""
    f = os.path.join(DM, "psl_more_dust_compare.pkl")
    if not os.path.exists(f):
        return "", {}
    S = pickle.load(open(f, "rb"))
    psl, pslt = pstl["psl"], pstl["pslt"]
    P2, PK, PB, PTB = (S[k]["sol"] for k in ("PSL2", "PSLK", "PSLB", "PSLTB"))
    wp = pickle.load(open(os.path.join(DM, "limb_width_profile.pkl"), "rb"))
    wp2 = pickle.load(open(os.path.join(DM, "limb_width_profile_PSL2.pkl"), "rb"))
    fine = pickle.load(open(os.path.join(DM, "fit3d_psl_fine_dust.pkl"), "rb"))["best"]["PSL"]
    gconv = pickle.load(open(os.path.join(DM, "grid_convergence.pkl"), "rb"))
    w1 = {float(k): v[1] for k, v in wp.items() if k != "grid"}
    w1[fine[0]["w_l"]] = fine[1]
    w2 = {float(k): v[1] for k, v in wp2.items() if k != "grid"}
    w2[P2["w_l"]] = S["PSL2"]["chi2"]

    def pm(x):
        return ("%+.1f" % x).replace("-", "&minus;")

    def deg(x):
        return str(int(round(x))).replace("-", "&minus;")

    def cap(k):
        return np.degrees(np.arccos(1 - 1 / k))
    nk = (0.4, 0.5, 0)
    desc = {"PSL": "thin limb (above)", "PSL2": "+ second limb cap", "PSLK": "+ two Gaussian clumps", "PSLB": "+ free opacity slope", "PSLTB": "+ free slope and T<sub>d</sub> gradient"}
    rows = []
    for k in ("PSL", "PSL2", "PSLK", "PSLB", "PSLTB"):
        x = S[k]
        rows.append([k, desc[k], "%d" % x["npar"], "%.0f" % x["chi2"], "0" if k == "PSL" else ("%.0f" % (x["chi2"] - psl["chi2"])).replace("-", "&minus;"),
                     "%.0f" % x["sol"]["w_l"], "%s / %s" % (pm(x["sector"]["B7"][nk]), pm(x["sector"]["B9"][nk])),
                     "%s / %s" % (pm(x["rest_mean"]["B7"]), pm(x["rest_mean"]["B9"])), "%.0f" % x["L"]])
    out = md("""
* **Follow-up tests of PSL (dust only, stage 1; one seed of three starts each, the first at the PSL or PSLT solution).**
""")
    out += table(["", "addition to PS", "N<sub>par</sub>", "dust &chi;&sup2; (728)", "&Delta;&chi;&sup2; vs PSL", "limb width w<sub>l</sub> (au)",
                  "z north of limb, B7 / B9 (PA 0&ndash;45&deg;, 0.4&ndash;0.5&Prime;)", "mean z away from arc, B7 / B9", "L (L<sub>&odot;</sub>)"], rows)
    out += md(f"""
  * **The emission north of the limb is matched by a second limb segment or by a clump; the two fit about equally well.**
    PSL2 adds a second cap at {P2['r_l2']:.0f} au toward PA {P2['psi_l2']:.0f}&deg; (i = {deg(P2['incl_l2'])}&deg;, half-width {cap(P2['kap_l2']):.0f}&deg;, {100 * P2['f_l2']:.0f}% of the dust)
    and lowers the dust &chi;&sup2; by {psl['chi2'] - S['PSL2']['chi2']:.0f} for six parameters; PSLK places one clump at {PK['r_k1']:.0f} au, PA {PK['pa_k1']:.0f}&deg; (Gaussian radius {PK['s_k1']:.0f} au, {100 * PK['f_k1']:.0f}%)
    and a second at {PK['r_k2']:.0f} au, PA {PK['pa_k2']:.0f}&deg; ({100 * PK['f_k2']:.0f}%), which overlaps the first limb and takes mass from it (f<sub>l</sub> {psl['sol']['f_l']:.2f} &rarr; {PK['f_l']:.2f}), for &Delta;&chi;&sup2; = {psl['chi2'] - S['PSLK']['chi2']:.0f} with ten parameters.
    Both remove most of the B7 excess north of the limb (table). The dust alone does not distinguish a second arc from a clump at that position.
    In PSL2 the main shell's axis also moves, from PA {psl['sol']['psi']:.0f}&deg; at i = {deg(psl['sol']['incl'])}&deg; to PA {P2['psi']:.0f}&deg; at i = {deg(P2['incl'])}&deg; with a stronger one-sided modulation (A = {psl['sol']['amp_ps']:.2f} &rarr; {P2['amp_ps']:.2f}),
    i.e. most of the shell mass on one side along the line of sight; the dust constrains the line-of-sight direction weakly, so this needs the lines (below).
    On 62.5 au cells the PSL2 and PSLK solutions give &chi;&sup2; {gconv['PSL2'][1]:.0f} and {gconv['PSLK'][1]:.0f}, within 2 of their 125 au values, so they are converged in grid resolution. With dust &chi;&sup2;/N = {S['PSL2']['chi2'] / 728:.1f}, PSL2 is still not statistically acceptable.
  * **Limb width.** PSL alone does not constrain the width from below. On 62.5 au cells (`MUBLO3D_N=192 MUBLO3D_DX=62.5`, floor 40 au) w<sub>l</sub> runs to the floor ({fine[1]:.0f}),
    and refits at fixed width give {', '.join('%.0f at %.0f au' % (w1[w], w) for w in sorted(w1) if w <= 160)}, rising to {w1[240.0]:.0f} at 240 au, {w1[320.0]:.0f} at 320 au and {w1[480.0]:.0f} at 480 au, so w<sub>l</sub> &lt; ~250 au (Gaussian &sigma;).
    Once the emission north of the limb is modelled the width is measured: PSL2 gives w<sub>l</sub> = {P2['w_l']:.0f} au ({S['PSL2']['chi2']:.0f}), with {', '.join('%.0f at %.0f au' % (w2[w], w) for w in sorted(w2) if w != P2['w_l'])}
    (refits of the other 22 parameters at each fixed width, 125 au cells), so about 160&ndash;450 au (&Delta;&chi;&sup2; &asymp; 30&ndash;50, about 3&sigma; after scaling by &chi;&sup2;/N), and PSLK gives {PK['w_l']:.0f} au.
    In PSL the limb apparently also absorbs part of the northern emission, which favours a narrow limb; with that emission modelled separately the preferred width is larger. A Gaussian &sigma; of {P2['w_l']:.0f} au is a FWHM of {2.355 * P2['w_l']:.0f} au ({2.355 * P2['w_l'] / 8200:.2f}&Prime;), comparable to the B7 and B9 beams (0.05&ndash;0.09&Prime;), so the limb is at most marginally resolved.
  * **The B7/B9 colour offset can be removed by a flatter opacity slope or by colder outer dust, and these fits do not tell which.**
    With a free slope (&kappa; = &kappa;<sub>OH94</sub> (&nu; / 337 GHz)<sup>&Delta;&beta;</sup>, so the B7 opacity and the mass scale are unchanged), PSLB finds &Delta;&beta; = {('%+.2f' % PB['dbeta']).replace('-', '&minus;')}
    and lowers &chi;&sup2; by {psl['chi2'] - S['PSLB']['chi2']:.0f} for one parameter; the mean residual away from the arc falls from {pm(S['PSL']['rest_mean']['B7'])} / {pm(S['PSL']['rest_mean']['B9'])} to {pm(S['PSLB']['rest_mean']['B7'])} / {pm(S['PSLB']['rest_mean']['B9'])} (B7 / B9) and in B3 from {pm(S['PSL']['rest_mean']['B3'])} to {pm(S['PSLB']['rest_mean']['B3'])},
    and the model radiates {S['PSLB']['L']:.0f} L<sub>&odot;</sub>, at the top of the 10&ndash;25 L<sub>&odot;</sub> budget (the tilt is applied at all frequencies in this estimate, which lowers the far-IR opacity).
    The radial T<sub>d</sub> gradient of PSLT gains more ({psl['chi2'] - pslt['chi2']:.0f} for two parameters) but radiates {pslt['L']:.0f} L<sub>&odot;</sub>.
    With both free (PSLTB) the slope stays close to OH94 (&Delta;&beta; = {('%+.2f' % PTB['dbeta']).replace('-', '&minus;')}, &Delta;&chi;&sup2; = {pslt['chi2'] - S['PSLTB']['chi2']:.0f} from PSLT), q stays at its bound ({PTB['q_d']:.2f}) and the luminosity at {S['PSLTB']['L']:.0f} L<sub>&odot;</sub>.
    The colour residual north-east of the limb (PA 0&ndash;90&deg;, 0.4&ndash;0.65&Prime;: B9 over-predicted by 2&ndash;4&sigma; in sector means, B7 fitted or under-predicted) remains in all five models.
""")
    lf = os.path.join(DM, "fit3d_results_psl_more.pkl")
    st2 = pstl.get("st2", {})
    if os.path.exists(lf) and ("PSL", "lte_free") in st2:
        L2 = {f["geo"]: dict(f, par=dict(zip(f["names"], f["theta"]))) for f in pickle.load(open(lf, "rb"))["fits"] if f["exc"] == "lte_free"}
        b = st2[("PSL", "lte_free")]
        a2, ak = L2["PSL2"], L2["PSLK"]
        p2, pk = a2["par"], ak["par"]
        tot = lambda f: f["chi2_dust"] + f["chi2_lines"]
        ax_f = os.path.join(DM, "fit3d_results_psl2axis.pkl")
        ah = pickle.load(open(ax_f, "rb"))["fits"][0] if os.path.exists(ax_f) else None
        if ah is not None:
            ah["par"] = dict(zip(ah["names"], ah["theta"]))
            info_axis = ah
        axis_txt = ""
        if ah is not None:
            pa_ = ah["par"]
            axis_txt = f"""    Refitted with the shell axis held within 25&deg; of the sky plane and 40&deg; of PSL's PA (i &isin; [&minus;25&deg;, 25&deg;], PA &isin; [25&deg;, 105&deg;], `fit3d_extra.py --bound`), PSL2 gives stage-1 dust &chi;&sup2; {ah['chi2_stage1']:.0f} ({ah['chi2_stage1'] - S['PSL2']['chi2']:.0f} above the free fit, so the dust barely constrains the axis),
    then dust {ah['chi2_dust']:.0f} and line &chi;&sup2; {ah['chi2_lines']:.0f} / {ah['n_lines']}, the lowest line &chi;&sup2; and the lowest dust + line total so far ({tot(ah):.0f}).
    Its velocity law (V &prop; r<sup>{-pa_['wind_a']:.2f}</sup>, {pa_['v0']:.0f} km/s) and &sigma;<sub>turb</sub> ({pa_['sigma_turb']:.1f} km/s) are close to PSLK's, but the shell axis sits on the PA {pa_['psi']:.0f}&deg; edge of the allowed range (i = {deg(pa_['incl'])}&deg;): the lines would turn it further from PSL's {b['par']['psi']:.0f}&deg;, as PSLK's ({pk['psi']:.0f}&deg;) and the free PSL2 fit's ({p2['psi']:.0f}&deg;) also do.
    The {tot(ak) - tot(ah):.0f} between PSL2 and PSLK is small next to line &chi;&sup2;/N &asymp; {ah['chi2_lines'] / ah['n_lines']:.1f}, so the second-limb and clump geometries are not separated.
"""
        out += md(f"""
  * **{'With the shell axis held near PSL&rsquo;s, the second limb gives the lowest dust + line total; the line-of-sight shell is rejected' if ah is not None and tot(ah) < tot(ak) else 'The lines keep the clumps and reject PSL2&rsquo;s line-of-sight shell'}** (LTE stage 2 as above, structure frozen, `fit3d_psl_more.log`{', `fit3d_psl2axis.log`' if ah is not None else ''}).
    PSLK gives dust &chi;&sup2; {ak['chi2_dust']:.0f} and line &chi;&sup2; {ak['chi2_lines']:.0f} / {ak['n_lines']} (PSL: {b['chi2_dust']:.0f}, {b['chi2_lines']:.0f}), a dust + line total of {tot(ak):.0f} against {tot(b):.0f} for PSL.
    Its shell inclination (i = {deg(pk['incl'])}&deg;, PSL {deg(b['par']['incl'])}&deg;) and velocity law (V &prop; r<sup>{-pk['wind_a']:.2f}</sup>, {pk['v0']:.0f} km/s at 2500 au) stay close to PSL's, while the shell axis turns from PA {b['par']['psi']:.0f}&deg; to {pk['psi']:.0f}&deg;; almost all of the gain is in the dust, and the lines improve by only {b['chi2_lines'] - ak['chi2_lines']:.0f}.
    Fitted freely, PSL2 puts its shell axis near the line of sight (i = {deg(p2['incl'])}&deg;) and its lines are worse than PSL's ({a2['chi2_lines']:.0f}), with a nearly constant expansion speed ({p2['v0']:.0f} km/s, V &prop; r<sup>{-p2['wind_a']:.2f}</sup>) and &sigma;<sub>turb</sub> at its {p2['sigma_turb']:.0f} km/s bound (total {tot(a2):.0f}).
{axis_txt}    All PSL variants remain at line &chi;&sup2;/N &asymp; {min([ak['chi2_lines']] + ([ah['chi2_lines']] if ah is not None else [])) / ak['n_lines']:.1f}&ndash;{a2['chi2_lines'] / a2['n_lines']:.1f}.
""")
        cf = [os.path.join(DM, f) for f in ("fit3d_results_psl_clump.pkl", "fit3d_results_pslk_lvg.pkl")]
        if all(os.path.exists(f) for f in cf):
            cl = {}
            for f in cf:
                for x in pickle.load(open(f, "rb"))["fits"]:
                    cl[(x["geo"], x["exc"])] = dict(x, par=dict(zip(x["names"], x["theta"])))
            lv = pstl.get("st2", {}).get(("PSL", "lvg_free"))
            c1, c2, k0 = cl[("PSL", "lvg_clump")], cl[("PSLK", "lvg_clump")], cl[("PSLK", "lvg_free")]
            scan = pickle.load(open(os.path.join(DM, "psl_fv_scan.pkl"), "rb"))
            sc = {k: v[1] for k, v in scan.items()}      # log f_v -> line chi2 (entries: dust chi2, line chi2, per line)
            smin = min(sc, key=sc.get)
            out += md(f"""
  * **Clumped LVG fits the lines as well as LTE, not better.** With a volume filling factor f<sub>v</sub> for the line-emitting gas (level populations evaluated at n(H<sub>2</sub>)/f<sub>v</sub>, mean column held, `--exc lvg_clump`),
    PSL reaches line &chi;&sup2; {c1['chi2_lines']:.0f} at f<sub>v</sub> = {10 ** c1['par']['log_fv']:.2f} (smooth LVG {lv['chi2_lines'] if lv else float('nan'):.0f}, LTE {b['chi2_lines']:.0f}) and PSLK {c2['chi2_lines']:.0f} at f<sub>v</sub> = {10 ** c2['par']['log_fv']:.2f} (smooth LVG {k0['chi2_lines']:.0f}, LTE {ak['chi2_lines']:.0f}); gas-to-dust stays at its upper bound of {10 ** c1['par']['log_gtd']:.0f} in all four LVG fits.
    &sigma;<sub>turb</sub> falls to {c1['par']['sigma_turb']:.1f} and {c2['par']['sigma_turb']:.1f} km/s (smooth LVG PSL: {lv['par']['sigma_turb'] if lv else float('nan'):.0f} km/s; the lower bound is 0.3), close to the LTE values ({b['par']['sigma_turb']:.1f}, {pk['sigma_turb']:.1f}).
    A one-dimensional f<sub>v</sub> cut at the smooth PSL LVG solution (products fixed, no refit) has its minimum at f<sub>v</sub> &asymp; {10 ** smin:.1f} ({sc[smin]:.0f}) and tends to the LTE value at that solution ({sc[min(sc)]:.0f} at f<sub>v</sub> = {10 ** min(sc):g}).
    The clumped fits end only {min(b['chi2_lines'] - c1['chi2_lines'], ak['chi2_lines'] - c2['chi2_lines']):.0f}&ndash;{max(b['chi2_lines'] - c1['chi2_lines'], ak['chi2_lines'] - c2['chi2_lines']):.0f} below LTE, which is the f<sub>v</sub> &rarr; 0 limit, so the lines ask for the 0.9 mm transitions to be close to thermalised: local densities about {1 / 10 ** c1['par']['log_fv']:.0f}&times; the smooth model at gas-to-dust 10 or more.
    f<sub>v</sub> &asymp; {10 ** max(c1['par']['log_fv'], c2['par']['log_fv']):.2f} is better read as an upper limit than as a measurement. This removes the need for gas-to-dust above the 1&ndash;10 prior but gives no independent gas-to-dust ratio.
""")
            info_clump = dict(PSL=c1, PSLK=c2, PSLK_lvg=k0)
    out += fig(os.path.join(FIG, "psl_more_dust_compare.png"),
               "B7 (top) and B9 (bottom) dust on the fitted pixels: data, then (data &minus; model)/error (&plusmn;5) for PSL, PSL2 (second limb), PSLK (two clumps), PSLB (free opacity slope) and PSLTB (free slope and T<sub>d</sub> gradient), "
               "from their stage-1 dust-only fits, and ring means of data and models. East to the left; cross: adopted centre.")
    return out, dict(S=S, w1=w1, w2=w2, axis=locals().get("info_axis"), clump=locals().get("info_clump"), pklte=locals().get("ak"))


def density_report():
    fits = pickle.load(open(os.path.join(DM, "fit_results.pkl"), "rb"))["fits"]
    lines = pickle.load(open(os.path.join(DM, "lines_results.pkl"), "rb"))
    cen = Table.read(os.path.join(DM, "centres.ecsv"))
    order = ["uniform", "shell", "p0.5", "p1", "p1.5", "p2", "p3", "shell_env"]
    by = {(f["family"], f["t0"]): f for f in fits}

    def row(f):
        th = f["theta"]
        extra = ""
        if f["family"] == "shell_env":
            extra = "f_env=%.2f, p_env=%.2f" % (th[3], th[4])
        return [f["family"], "%g" % f["t0"], "%.0f / %d" % (f["chi2"], f["dof"]), "%.3f" % f["mdust"],
                "%.0f" % f["r_in"] if f["family"] in ("shell", "shell_env") else "-", "%.0f" % f["r_out"],
                "%.2f" % f["tau_B7"], "%.2f" % f["tau_B9"]] + ["%.2f" % f["enclosed"][k] for k in (1000, 2000, 3000)] + [extra]

    fit_rows = [row(by[(fam, 15.0)]) for fam in order if (fam, 15.0) in by]
    sens_rows = [row(by[("shell_env", t)]) for t in (12.0, 15.0, 20.0)]
    hdr = ["family", "T<sub>d</sub> (K)", "&chi;&sup2; / dof", "M<sub>dust</sub> (M<sub>&odot;</sub>)", "R<sub>in</sub> (au)",
           "R<sub>out</sub> (au)", "&tau;(B7)", "&tau;(B9)", "frac &lt;1000 au", "frac &lt;2000 au", "frac &lt;3000 au", "extra"]
    seen, crow = set(), []
    for r in cen:
        if r["method"] in ("centroid", "gauss") and (r["dataset"], r["method"]) not in seen:
            seen.add((r["dataset"], r["method"]))
            crow.append([r["dataset"], r["method"], "%.2f" % r["beam_arcsec"], "%+.2f" % r["dra_arcsec"],
                         "%+.2f" % r["ddec_arcsec"]])
    sh = by[("shell_env", 15.0)]
    th = sh["theta"]
    runs = lines["runs"]
    lrows = []
    for r in runs:
        if r["vel"] == "const" or r["family"] == "shell_env":
            lrows.append([r["family"], r["vel"], r["case"], "%.2f" % r["gas_mass"]] +
                         ["%.0f" % r["mom0_" + k][0] for k in ("CO32", "13CO32", "SO32", "SO8877")])
    obs = lines["obs"]
    INTRO = CEN = C1A = DISK = C1B = C1C = C1D = DUST = LINES = ASYM = EJECT = SED = CAV = ""
    INTRO += md("""
**Question.** How much material is inside the MUBLO, and what is its radial density structure, from dust and gas together?
This report supersedes the first-pass grid in `DENSITY_MODELS.md`, which used 0.25&Prime; maps, T = 30 K and gas-to-dust 100.
""")
    crefs = [[("<b>%s</b>" % lab) if lab.startswith("ADOPTED") else lab, "%+.3f" % x, "%+.3f" % y,
              "%.2f" % np.hypot(x - ac.REFS[1][1][0], y - ac.REFS[1][1][1])] for lab, (x, y) in ac.REFS]
    CEN += "<h2>1. The compact ALMA source is the centre; the dust and high-J lines are displaced toward the bright arc</h2>" + md(f"""
**All radii, ring profiles, line moment-0 profiles and 3D-model apertures in this report are measured from one adopted centre:
RA = {ac.CENTRE.ra.to_string(unit='hour', sep=':', precision=4)}, Dec = {ac.CENTRE.dec.to_string(sep=':', precision=3)} (ICRS;
{ac.CENTRE.ra.deg:.7f}, {ac.CENTRE.dec.deg:.7f}).**
It is the **ALMA position of the compact central source**, the object adopted as the counterpart of the compact 4.8 &micro;m (JWST F480M) source, taken from ALMA and not from JWST.
`compact_source.py` fits a point source (restoring-beam Gaussian) plus a local background to the native-resolution B3, B7 and B9 continuum
(peak 6.6, 14.7 and 16.4&sigma;); the adopted position is the weighted mean over bands, with the band-to-band scatter and the spread over fit box size and background model included in the error:
(&Delta;RA, &Delta;Dec) = ({ac.REFS[1][1][0]:+.3f} &plusmn; 0.010, {ac.REFS[1][1][1]:+.3f} &plusmn; 0.018)&Prime; from the nominal position (0.08&Prime;, about 700 au).
An earlier centre from minimising the azimuthal ring scatter on B7 (+0.17&Prime;, +0.12&Prime;) described the geometry of the bright arc, not a source position, and is not used.
The adopted position is not the centroid of the extended dust (0.12&ndash;0.2&Prime; away), of the B7 high-J lines (0.12&ndash;0.33&Prime; away) or the centre of the JWST extinction hole (0.34&Prime; away); it lies 0.04&ndash;0.10&Prime; from the
3 mm SO and CS centroids (1a).
""")
    CEN += table(["position", "&Delta;RA cos&delta; (&Prime;)", "&Delta;Dec (&Prime;)", "distance from adopted centre (&Prime;)"], crefs)
    CEN += fig(os.path.join(FIG, "compact_source.png"),
                "Point-source fits to the compact source in each band (diamonds, with fit and systematic errors) and the adopted weighted mean (X) on the native-resolution images. Offsets from the nominal position, east to the left.")
    C1A += "<h3>1a. The 3 mm lines are centred on the compact source to 0.1&Prime;; the Band 7 lines are not</h3>" + md("""
Offsets from the compact source (error: fit statistics and band scatter; the line centroid errors are statistical only, and the centroid and Gaussian estimates of a line differ by about 0.04&Prime;, which is the fairer yardstick):

* **3 mm SO 3-2 and CS 2-1 (0.25&Prime;)**: 0.04&ndash;0.10&Prime; from the compact source (0.2&ndash;0.4 beam), the means lying 0.06&Prime; south. By statistical errors alone the Dec offset is 2&ndash;4&sigma;;
  against the estimator spread it is 1&ndash;3 times the spread. These are close to, and perhaps slightly south of, the compact source: consistent to about 0.1&Prime;, not shown to be identical.
* **Band 7 SO 8-7 and CS 7-6 (0.25&Prime;)**: 0.12&ndash;0.33&Prime; east-north-east of the compact source, towards the bright arc, with large errors; inconsistent with the compact source at the 2&ndash;6&sigma; level.
* **Continuum centroids and Gaussians (native)**: 0.12&ndash;0.20&Prime; east-north-east; arc-dominated.
* **Ellipse region** (`mublo_ellipse.reg`) centre: 0.03&Prime; from the compact source.
* **Caveat**: the 0.25&Prime; line maps put the compact source and a piece of the arc in one beam, so a line centroid is a blend; native-resolution line centroids are not available.
  Which geometric hypotheses survive depends on this offset, so it needs the native-resolution line maps (or the Band 7 lines re-imaged with a 3 mm-like taper) before it is used as a test.
""")
    C1A += fig(os.path.join(FIG, "compact_vs_lines.png"),
                "Compact-source position (orange X, with the per-band fits as diamonds) against the line and dust centroids on the native B9 image. Circles: moment-map centroids; squares: 2D Gaussian centres; "
                "blue: 3 mm lines (SO 3-2, CS 2-1; with and without ambient-cloud channels); green: Band 7 SO 8-7 and CS 7-6; pink: continuum.")
    DISK += "<h2>4. A rotating disk is excluded; a planar ejection disk is disfavoured but not excluded</h2>" + md("""
`disk_models.py`: Monte Carlo of tracer points uniformly filling a disk of radius 4000 au (the dust plateau edge), viewed at inclination <i>i</i>, optically thin, 8 km/s local dispersion.
The red-minus-blue centroid offset is computed for the same |v&minus;v<sub>sys</sub>| = 50&ndash;165 km/s windows as in the SO 3-2 measurement and compared with the observed (&minus;0.09, +0.06)&Prime;
(0.11&Prime;, 36&deg; &plusmn; 12&deg; from the continuum major axis at PA 160&deg;; SO only, p = 0.02&ndash;0.04, not corroborated by CS or other species).
The continuum axis ratio q = 0.80 (0.68&ndash;0.87) gives i = 37&deg; (30&ndash;47&deg;) if the plateau is a circular disk.

* **Continuum**: a tilted disk of this size reproduces the elliptical plateau with an edge, as expected; the data do not require a disk, but do not exclude one at i &asymp; 37&deg;.
* **Keplerian disk, mass budget**: 150 km/s line-of-sight speed at <i>i</i> = 37&deg; means v<sub>circ</sub> = 250 km/s, i.e. a central mass of 7&times;10<sup>3</sup> Msun at 100 au and 3&times;10<sup>5</sup> Msun at 4000 au
  (`disk_models_kepler_mass.ecsv`). The dust+gas budget is 0.3&ndash;3 Msun. Even the ~10 km/s seen at ~4000 au needs ~10<sup>3</sup> Msun. **Fails by 3&ndash;5 orders of magnitude** unless the wings are not rotation.
* **Keplerian disk, wing geometry**: for M = 3 Msun no gas reaches 50 km/s outside ~1 au (no wings at all). For M = 10<sup>3</sup> Msun the wings come from r &lt; ~350 au and the offset is &le; 0.07&Prime;, along the major axis (0&ndash;0.3&deg; in the model).
  For M = 3&times;10<sup>5</sup> Msun the offset is 0.3&ndash;0.5&Prime; along the major axis. The observed offset direction is 36&deg; &plusmn; 12&deg; from the major axis: 3&sigma; from the Keplerian prediction.
* **Planar ejection disk** (radial flow confined to the plane, v<sub>los</sub> = 150 km/s at the edge): needs no central mass, and reproduces the continuum like the Keplerian disk. It predicts the offset along the **minor** axis (89&ndash;90&deg; from the major axis in every run, with or without H/R = 0.3),
  3&ndash;4 times larger than observed (0.45&Prime; at i = 40&deg;; 0.11&Prime; only at i &asymp; 80&deg;, which contradicts q = 0.8). The observed direction is 54&deg; &plusmn; 12&deg; from that prediction: 4&sigma;.
  If the wing-emitting region is only &lt; ~1000 au across instead of 4000 au the size matches, but not the direction.
* **Control**: a spherical ballistic expansion with the same edge speed gives zero offset (0.001&Prime;), so a measured offset does measure disk-like asymmetry.
* **Verdict, with caveats**: the observed offset direction lies between the two predictions, and neither model matches it. A Keplerian disk is excluded on the mass budget alone. A planar ejection disk is not excluded by the continuum, but gives the wrong direction and size for the SO offset;
  since the SO offset is not seen in other species and its centre (1a) may be contaminated by the arc, the planar test is weak, not a rejection. A mixture (rotation plus planar expansion, e.g. a merger-driven flow with angular momentum) can produce an intermediate angle and is not constrained by these data.
  Tests that would discriminate: native-resolution moment-1 maps of SO/CS (does the velocity gradient lie along the major or the minor axis?), and position-velocity cuts along both axes.
""")
    DISK += fig(os.path.join(FIG, "disk_models.png"),
                "Predicted red-minus-blue wing offset (left: size, log scale; right: angle from the continuum major axis) against inclination for planar ejection disks (blue, green) and Keplerian disks (orange, pink). "
                "Grey band: observed SO 3-2 offset; light band: inclination range from the continuum axis ratio. Keplerian M = 3 Msun gives no wings and is not shown.")
    ce = pickle.load(open(os.path.join(JI, "work", "density_models", "core_extended_results.pkl"), "rb"))["fits"]
    ce15 = {f["family"]: f for f in ce if f["t0"] == 15.0}
    gc = pickle.load(open(os.path.join(DM, "geometry_cartoons.pkl"), "rb"))[0]
    L1 = load_line_shell()
    LB = min(L1["fits"], key=lambda f: f["chi2"])
    c13w = co13_case_c()[0]["30|red"]
    gsc = co_isotope_grid().meta["x13_scan"]["wind1"]
    fz = co_freezeout.freezeout(sh["mdust"], sh["r_out"])
    PSTL, pstl = pstl_section()
    PSLX, pslx = pslx_section(pstl)
    # geometries of section 8 (fit3d_extra.py): dust + line totals per excitation
    xg = {(f["geo"], f["exc"]): f for f in pickle.load(open(os.path.join(DM, "fit3d_results_extra.pkl"), "rb"))["fits"]}
    xtot = {g: xg[(g, "lte_free")]["chi2_dust"] + xg[(g, "lte_free")]["chi2_lines"] for g in ("TB", "TC", "BS", "MS")}
    F1 = {f["variant"]: f for f in L1["fits"]}
    VB = min((f for f in L1["fits"] if f["variant"].startswith("V")), key=lambda f: f["chi2"])
    h1v = dict(zip(F1["H1"]["names"], F1["H1"]["theta"]))["v_ref"]
    hom_age = 2500 * 1.496e8 / h1v / 3.156e7
    RS = rate_section(sh["mdust"], sh["r_out"])[1]
    SPEC, SPN = species_section()
    AMB, AMBD = ambient_section(sh)
    FSN = failed_sn_numbers(sh["mdust"])
    SHARED.update(sh=sh, SPN=SPN, FSN=FSN, fz=fz, RS=RS, vel=dict(h1=F1["H1"]["chi2"], vb=VB["chi2"], age=hom_age, v=h1v))
    SUMMARY = "<h2>Conclusions</h2>" + md(f"""
* **Centre.** The compact ALMA source (with a faint 4.8 &micro;m counterpart) is adopted as the centre. The extended dust and the Band 7 lines are displaced 0.1&ndash;0.3&Prime; toward the bright arc (ENE); the 3 mm lines are centred on the compact source to ~0.1&Prime;. (Section 1)
* **Radial dust structure.** The ring profiles are edge-brightened: after the central spike the plateau rises slightly from 0.17&Prime; to 0.33&Prime; before the edge falls over 0.4&ndash;0.55&Prime;. A uniform sphere + core cannot do this (plateau ratio 0.83 against 1.05&ndash;1.07).
  The best description is a centrally concentrated interior (n &prop; r<sup>&minus;1.2 to &minus;1.4</sup>, ~10% of the mass) inside a shell whose density jumps by 3&ndash;5&times; at ~2400&ndash;2500 au and fades over ~1200 au. &chi;&sup2; separates the families only weakly; the shape test is the plateau ratio, which is the same in B7 and B9, so it is column density. Dust mass {sh['mdust']:.2f} M<sub>&odot;</sub> at 15 K ({by[('shell_env', 12.0)]['mdust']:.2f} at 12 K). (Section 2)
* **Shape on the sky.** The dust is one-sided: a partial shell with the dense side at PA &asymp; 75&deg; and the WSW side nearly empty. The asymmetry is the same in B7 and B9, so it is in column density, not temperature. A flattened disk does not fit better than a sphere at any thickness.
  In 3D, a thin limb at {pstl['psl']['sol']['r_l']:.0f} au toward PA {pstl['psl']['sol']['psi_l']:.0f}&deg; holding about {100 * pstl['psl']['sol']['f_l']:.0f}% of the dust lowers the dust &chi;&sup2; from {pstl['ps']['chi2']:.0f} to {pstl['psl']['chi2']:.0f} (728 points); {('A second limb segment (PSL2) or two clumps (PSLK) just north of it lower this to %.0f&ndash;%.0f, and with them the limb width is about %.0f&ndash;%.0f au (Gaussian &sigma;, at most marginally resolved); with the lines included, PSL2 with its shell axis held near PSL&rsquo;s has the lowest dust + line total (%.0f, PSLK %.0f; the two are not separated), while the free PSL2 fit, which tilts the shell axis toward the line of sight, is rejected by the lines; LVG with clumped gas (filling factor &lesssim; %.2f) fits the lines as well as LTE without gas-to-dust above 10. ' % (pslx['S']['PSL2']['chi2'], pslx['S']['PSLK']['chi2'], pslx['S']['PSLK']['sol']['w_l'], pslx['S']['PSL2']['sol']['w_l'], pslx['axis']['chi2_dust'] + pslx['axis']['chi2_lines'], pslx['pklte']['chi2_dust'] + pslx['pklte']['chi2_lines'], 10 ** max(pslx['clump']['PSL']['par']['log_fv'], pslx['clump']['PSLK']['par']['log_fv']))) if pslx and pslx.get('axis') and pslx.get('clump') else ''}No 3D model is statistically acceptable. A radial dust temperature gradient is not separated from the density with three bands. (Section 3)
* **Disks.** A Keplerian disk would need 10<sup>3</sup>&ndash;10<sup>5</sup> M<sub>&odot;</sub> against 0.3&ndash;3 M<sub>&odot;</sub> of gas and dust, so it is excluded. A planar ejection disk predicts the SO wing offset in the wrong direction; that test rests on one line, so it is disfavoured, not excluded. (Section 4)
* **Gas.** The line-emitting gas is not distributed like the dust. SO 8&ndash;7 is compact and slow at the centre; CS 7&ndash;6 extends beyond the dust edge and is mostly fast there. A flow whose speed falls steeply outward
  (in effect a fast inner component inside a slow envelope) reproduces the SO profile and line shape (best total &chi;<sup>2</sup> {LB['chi2']:.0f} for {LB['n']} points), but it underpredicts the SO peak and does not reproduce the CS halo.
  A constant-speed shell is excluded, because it predicts a double-peaked line. Homologous expansion (V &prop; r) with a temperature gradient fits the same rings nearly as well (&chi;<sup>2</sup> {F1['H1']['chi2']:.0f} against {VB['chi2']:.0f}), and it is what the 3D LTE fits of the sphere, the one-sided shells and PS
  to sector spectra of four lines select when allowed (V &prop; r<sup>0.9&ndash;1</sup>, sections 3a and 5d). It is the one law that fits both data sets, and corresponds to a single ejection about {hom_age:.0f} yr ago ({h1v:.0f} km/s at 2500 au);
  the ring data alone do not separate it from the steep fall, and the LVG fits do not constrain the exponent, so this is the simplest description, not a demonstrated one. The gas-to-dust ratio is several to ~10.
  In the line models the 12CO wing is saturated, so the observed 13CO/12CO ratio sets X(13CO) &asymp; {gsc['best']:.1e} per H<sub>2</sub> (gas-to-dust 10, one structure), i.e. X(CO) &asymp; {gsc['x_co']['9'][1]:.0e}&ndash;{gsc['x_co']['89'][1]:.0e} for 12C/13C = 9&ndash;89.
  These are gas-phase abundances. A CO molecule meets a grain once per {fz['t_stick'][0.03]:.0f}&ndash;{fz['t_stick'][1.0]:.0f} yr for grain radii 0.03&ndash;1 &mu;m ({fz['t_stick'][0.1]:.0f} yr at 0.1 &mu;m; set by the measured dust density, not by the gas-to-dust ratio),
  against an age of {fz['ages'][0]:.0f}&ndash;{fz['ages'][1]:.0f} yr, and at T<sub>d</sub> &lt; {fz['t_crit'][0]:.0f} K it stays there, so freeze-out can have removed a comparable or larger amount of CO (and of SO and CS, at 0.8 times the rate)
  unless the grains are micron-sized or desorption is efficient. CO-based gas masses are lower limits for that reason as well (CO report, mass section). (Section 5)
* **Origin.** The material was mostly ejected, not swept up. The surrounding gas has a mean density of {sci(mean_density()['n'])}&ndash;{sci(mean_density()['aces'][1])} cm<sup>&minus;3</sup>, which gives {mean_density()['msw'][0]:.3f}&ndash;{mean_density()['msw'][1]:.2f} M<sub>&odot;</sub> inside R<sub>out</sub>; equal swept-up and ejected masses need {sci0(mean_density()['need']['gas-to-dust 1']['n'] / mean_density()['n'])}&ndash;{sci0(mean_density()['need']['gas-to-dust 10']['n'] / mean_density()['n'])} times the Herschel mean density for gas-to-dust 1&ndash;10 and {sci0(mean_density()['need']['gas-to-dust 100']['n'] / mean_density()['n'])} times for 100.
  If swept-up gas kept its molecules, HCN limits the surrounding density to &lt; {sci(hcn_wing()['n12'])}&ndash;{sci(hcn_wing()['n20'])} cm<sup>&minus;3</sup>, at most {hcn_wing()['m12']:.1f}&ndash;{hcn_wing()['m20']:.1f} M<sub>&odot;</sub> swept up (section 14). A steady wind would need eruptive mass-loss rates, so a single ejection is the simpler reading. It is not demonstrated. (Section 6)
* **Temperature.** In 0.25&Prime; (2000 au) rings the dust temperature is flat (~13 K, OH94) within 0.5&Prime;. At 0.10&Prime; the compact source itself is 16&ndash;20 K (&beta; = 2&ndash;1.8) against 8&ndash;9 K for the extended dust in the same images at the same &beta;, warmer in every fit variant. It is not hot.
  The integrated SED is fitted by one optically thin temperature below the 15.3 K Band 9 peak brightness temperature for most opacities, so an isothermal model with T &ge; 15.3 K fits only with CDE carbon; with the measured gradient the free-T fits stand.
  A two-temperature fit, with the warm component set by the compact-source colour, is consistent with this and leaves the bulk temperature and mass unchanged; with 1 dof it is a consistency check only. (Section 7)
* **Luminosity.** The whole dust structure radiates about 10&ndash;20 L<sub>&odot;</sub>, which bounds the central source if its light is absorbed (more if the compact source is warmer than about 40 K, which the heating limits of 11b disfavour). Forward-modelled central heating of the section 2 structure improves the 3-band profile fit (&Delta;&chi;&sup2; &asymp; 42) for 3&ndash;8 L<sub>&odot;</sub> radiated above the floor; SO 8&ndash;7/2&ndash;1 in LTE allows only &le; 1.5 L<sub>&odot;</sub>, an optimistic limit.
  The working range is about 1&ndash;8 L<sub>&odot;</sub>, bound &le; 10. That excludes massive-star mergers, AGB / post-AGB common-envelope products, bright stripped helium stars and the luminous phase of WD + WD mergers.
  No variant passes luminosity, H-poor composition and ejecta mass together: the faint ones (low-mass mergers, common envelope from a low-mass subgiant) eject H-rich gas, and the H-poor ones leave bright remnants. If the H-poor reading is wrong (the HCN non-detections would also follow from nitrogen held in N<sub>2</sub>; section 13), common-envelope ejection by a low-mass subgiant fits best. (Section 11)
  One object in the ACES field implies {RS['rg_old'][0]:.2f}&ndash;{RS['rg_old'][1]:.1f} such events per year in the Galaxy if the progenitors are old (scaling with stellar mass), at or above the rates of all mergers as luminous as V1309 Sco and of all common-envelope events,
  or {RS['rg_yng'][0]:.3f}&ndash;{RS['rg_yng'][1]:.2f} if they are young (scaling with star formation), about the rate of V838 Mon-like events. The known red-nova remnants hold {RS['dust_x'][0]:.0f}&ndash;{sci(RS['dust_x'][1], 0)} times less dust.
  In globular clusters, star-level reddening data and far-infrared limits would show {RS['gc']['n'][0]:.1f} such dust clouds at the same rate per unit mass with conservative far-infrared assumptions, and {RS['gc']['n'][1]:.1f} with nominal ones ({RS['gc']['nrange'][0]:.1f}&ndash;{RS['gc']['nrange'][1]:.1f} over both and the input ranges). None is established, which has a probability of {RS['gc']['p0'][0]:.0f}% in the conservative case ({RS['gc']['p0'][1]:.0f}% in the nominal one) and limits the GC rate per unit mass to below {RS['gc']['rf'][1]:.1f} times the CMZ one at 95% ({RS['gc']['rf'][0]:.1f} nominal). (Section 11g)
  A blind search of the ACES SO 3(2)&ndash;2(1) mosaic recovers the MUBLO at S/N {RS['blind']['snr']:.0f} and finds no second compact source with a line this broad (the next broadest of {RS['blind']['npos']} peaks has &sigma;<sub>v</sub> = {RS['blind']['nxt']:.0f} km/s against {RS['blind']['sigma']:.0f}).
  A source with {RS['blind']['f90'][65]:.2f} of its line flux would be recovered in 90% of cases, so the count of one is not limited by the search. (Section 11h)
* **Hydrogen-poor gas, or nitrogen in N<sub>2</sub>.** A 3D matched filter on {SPN['nlines']} lines of {SPN['nspecies']} species finds no secure new detection; OCS is a candidate at {SPN['ocs_snr']:.1f}&sigma; (CS template) to {SPN['ocs_snr_so']:.1f}&sigma; (SO template) from two lines.
  The limits are {SPN['tight'][0]:.1f}&ndash;{SPN['tight'][1]:.1f} times deeper than the per-pixel ones for {SPN['ntight']} species. Every tight limit is on a molecule that contains both hydrogen and nitrogen.
  A deficit of elemental nitrogen alone is not a plausible cause: the only process that destroys nitrogen is helium burning, which acts on gas that has already lost its hydrogen, and neither dust nor ice takes nitrogen selectively.
  Two readings remain: hydrogen-poor gas, or gas of normal hydrogen content whose nitrogen is in N<sub>2</sub> and that formed little HCN.
  HCN is detected only in the red line wing, at HCN/CS = {hcn_wing()['r']:.3f} &plusmn; {hcn_wing()['e']:.3f} and mostly at the edge of the CS emission (section 14b), about the value of the earlier limit. HCN/CS is about {rsig(SPN['hcn']['survey'])} times or more below oxygen-rich stellar envelopes of normal composition (approx.), which favours the first by analogy. The limits do not decide:
  no abundant nitrogen-bearing, hydrogen-free molecule has a usable line (CN and PN are not covered, NS is blended with 12CO 3&ndash;2), and the hydrogen-bearing, nitrogen-free species that are covered are ions or carbon chains, which have other reasons to be weak.
  SO/CS = {SPN['so_cs']:.1f}, detected SO<sub>2</sub> and the absence of carbon chains indicate oxygen-rich gas, which argues against carbon-rich (R CrB-like) ejecta. H<sub>2</sub>S against SO is the most direct test still to be made; CN 1&ndash;0, NS or PN would show whether nitrogen is in molecules at all. (Section 13)
* **Failed supernova.** The collapse of a red supergiant to a black hole would give the observed speed ({FSN['v']:.0f} km/s), an energy of 10<sup>47</sup>&ndash;10<sup>48</sup> erg, and a dark remnant.
  It is strained by the dust mass ({FSN['mdust']:.2f} M<sub>&odot;</sub> needs &ge; {FSN['mgas'](2, 1.0):.0f} M<sub>&odot;</sub> of metal-rich gas) and does not explain the missing HCN. About {FSN['n_mid'][0]:.2f}&ndash;{FSN['n_mid'][1]:.2f} are expected in the ACES field. It is not excluded. (Section 10a)
* **Isotopes.** 34SO is detected (S/N 13): 32S/34S &asymp; 12&ndash;17 after the SO opacity correction, below solar and consistent with the Galactic Centre and CK Vul. 13CO is detected in the red wing and shows that 12CO is optically thick within ~1&Prime;;
  at r = 1&ndash;1.5&Prime; it gives 12C/13C &gt; ~8 (3&sigma;), which disfavours CNO-equilibrium carbon there (with caveats on excitation).
  Corrected with 13CO, the CO red wing holds {c13w['R9']['M_gas'][1]:.1f}&ndash;{c13w['R89']['M_gas'][1]:.1f} M<sub>&odot;</sub> of gas for 12C/13C = 9&ndash;89 (X(CO) = 10<sup>&minus;4</sup>, T<sub>ex</sub> = 30 K), {c13w['R9']['ratio_to_thin']:.0f}&ndash;{c13w['R89']['ratio_to_thin']:.0f} times the optically thin value. Limits on 33S, 36S, 17O and 18O exclude only strong enrichment; 16O/18O &gt; ~6 excludes the most 18O-rich (HdC-like) values. (Section 12)

**Geometry scorecard.** Each row names the section where the geometry is tested and what fails. &chi;<sup>2</sup>(B7) is the illustrative 20-ring B7 comparison of the section 2 figure.

| geometry | what it predicts | verdict | section |
|---|---|---|---|
| hollow (thin) shell, nothing inside | limb-brightened rim, central dip; &chi;<sup>2</sup>(B7) {gc['hollow']:.0f} | **fails**: the data peak at the centre | 2 |
| ring / torus (face-on) | central hole; &chi;<sup>2</sup>(B7) {gc['ring']:.0f} | **fails** at the centre (spike, not hole) | 2 |
| steep power law (n &prop; r<sup>&minus;2</sup>, r<sup>&minus;3</sup>) | cusp, no plateau; &chi;<sup>2</sup>(B7) {gc['plaw']:.0f} | **fails** | 2 |
| uniform sphere | plateau falling outward, soft edge; &chi;<sup>2</sup>(B7) {gc['sphere']:.0f} | **fails**: misses the spike, and the plateau falls where the data rise | 2 |
| filled sphere + compact core | spike, plateau falling outward; plateau ratio 0.83 | **fails the shape test** (data 1.05&ndash;1.07) although its &chi;&sup2; is close to the best | 2 |
| shell (inner edge ~2400 au, soft outer fall) + centrally concentrated interior | spike, level-to-rising plateau, soft edge; plateau ratio 1.05&ndash;1.08 | **best radial description** (not formally acceptable) | 2 |
| face-on flat disk + core | step edge; &chi;<sup>2</sup>(B7) {gc['flat']:.0f} | **fails** at the edge | 2 |
| tilted disk (i &asymp; 37&deg;) + core | soft edge from projection; &chi;<sup>2</sup>(B7) {gc['tilt']:.0f} | radial profile **fits**, but the 3D fit drives the thickness to a sphere | 2, 3 |
| any symmetric body | uniform brightness around the ring | **fails**: m=1 asymmetry 0.6&ndash;0.7 | 3 |
| one-sided partial shell (open to WSW) | bright ENE limb, achromatic | **best 3D dust fit**, best with a thin limb added (PSL, dust &chi;&sup2; {pstl['psl']['chi2']:.0f} / 728; {pslx['S']['PSL2']['chi2']:.0f}&ndash;{pslx['S']['PSLK']['chi2']:.0f} with a second limb segment or two clumps added; PSL2 with the shell axis held near PSL&rsquo;s has the lowest dust + line total, {pslx['axis']['chi2_dust'] + pslx['axis']['chi2_lines']:.0f}; not formally acceptable); cause (drift, ambient gradient, anisotropic ejection) open | 3 |
| Keplerian disk | wing offset along the major axis; needs a large central mass | **excluded** by the mass budget | 4 |
| planar ejection disk | wing offset along the minor axis | **disfavoured** (4&sigma; in direction, one line) | 4 |
| gas following the dust (one T, one X) | SO as extended as the dust | **fails**: SO is more compact | 5 |
| constant-speed expanding shell | double-peaked lines | **fails** | 5 |
| speed falling steeply outward / fast core + slow envelope | narrow core plus wings | **partly**: fits SO, misses the SO peak and the CS halo; exponent at its bound | 5 |
| homologous expansion (V &prop; r) | slowest gas at the centre | **fits both data sets**: 1D &chi;<sup>2</sup> {F1['H1']['chi2']:.0f} with a T gradient (best steep fall {VB['chi2']:.0f}); selected by the 3D LTE fits; age &asymp; {hom_age:.0f} yr | 5 |
| clumpy shell (two clumps added to PSL) | B7 excess north of the limb | PSLK dust &chi;&sup2; {pslx['S']['PSLK']['chi2']:.0f} / 728 in stage 1, dust + line total {pslx['pklte']['chi2_dust'] + pslx['pklte']['chi2_lines']:.0f}, close to a second limb segment with the shell axis held near PSL&rsquo;s (PSL2, {pslx['axis']['chi2_dust'] + pslx['axis']['chi2_lines']:.0f}); only two clumps tried, not formally acceptable | 3 |
| torus + bipolar lobes, bow shock, episodic shells | see section 8 | dust + line totals (LTE): bow shock {xtot['BS']:.0f}, about equal to PS ({pstl['lte_ps_total']:.0f}); torus + lobes {xtot['TB']:.0f}, three shells {xtot['MS']:.0f}, two components {xtot['TC']:.0f}; all far above PS with a limb ({pstl['lte']['chi2_dust'] + pstl['lte']['chi2_lines']:.0f}) | 8 |
| infall | see section 8 | **not modelled** | 8 |
""")
    C1B += "<h3>1b. Dust, 3 mm lines and the JWST extinction hole are centred in three different places</h3>" + md("""
Centre estimators in every dataset (continuum and line centroids, 2D Gaussians and ring-scatter minimisation). These are not the adopted centre;
they show where each tracer's emission is centred. Offsets are from the nominal position
(RA 266.4905821, Dec &minus;28.9529931); RA increases to the left in the figure.
""")
    C1B += fig(os.path.join(FIG, "centre_comparison.png"),
                "Centres from each dataset. Filled symbols: continuum and line moments with ambient-cloud channels masked; open: "
                "full-window line moments. Circles: centroid; squares: 2D Gaussian; diamonds: ring-scatter. "
                "Black x: the rejected B7 ring-scatter centre. No uncertainties are shown.")
    C1B += table(["dataset", "method", "beam (&Prime;)", "&Delta;RA cos&delta; (&Prime;)", "&Delta;Dec (&Prime;)"], crow)
    C1B += md("""
* **B3 low vs high resolution agree** to about 0.05&ndash;0.1&Prime; (under 5% of the 2.3&Prime; beam). Convolving the native B3
  image to the ACES beam shifts its centroid by about 0.1&Prime;, which is the size of the resolution effect.
* **The three dust bands agree** with each other at about (+0.15 to +0.25&Prime;, +0.09 to +0.12&Prime;), so the dust centre is not a B7 artefact.
* **ACES line centres are usable once the ambient-cloud channels are masked.** A channel is ambient when the mean ACES
  spectrum in a 10&ndash;25&Prime; ring around the source exceeds 1 mJy/beam (SO: about &minus;40 to +5 and +35 to +85 km/s;
  CS: &minus;140 to &minus;100 and &minus;60 to +100 km/s). With those channels removed the ACES centroids are SO (&minus;0.13&Prime;, &minus;0.11&Prime;)
  and CS (&minus;0.11&Prime;, &minus;0.07&Prime;), within 0.1&ndash;0.15&Prime; of the 0.25&Prime; line centres (about 5% of the 2.8&Prime; beam).
  The centroid is the adopted ACES estimator; the 2D-Gaussian fit within the small aperture is less stable (CS: +0.31&Prime;, &minus;0.17&Prime;).
* **Lines and dust are offset.** The 3 mm line centres (SO, CS, both resolutions) lie within about 0.15&Prime; of the nominal position (the B7 high-J lines are the exception);
  the dust centre lies about 0.2&Prime; (about 1600 au at 8.2 kpc) away at PA &asymp; 57&deg; (NE). Using the ACES centroids the offset is
  about 0.36&Prime; (about 3000 au) in the same direction. (These are the dust and line centroids; the profiles in sections 2&ndash;5 are measured about the compact source, which lies between them, see the table above.)
""")
    C1B += "<h4>Uncertainties and the JWST extinction hole</h4>" + md("""
Uncertainties are Monte Carlo: beam-correlated noise at each map's measured rms is added and the estimator repeated
(150 draws; 30 for the slow ring estimator, whose errors are floored at its 0.04&Prime; grid step/&radic;12).
`centroid_analysis.py` makes the figures; `jwst_centroid.py` and `centroid_velocity.py` the other two analyses.
""")
    C1B += fig(os.path.join(FIG, "centre_comparison_errorbars.png"),
                "Figure 1 with 1&sigma; errors, zoomed to the inner 1&Prime; and 0.5&Prime;, and the JWST hole centres added (black: F480M, grey: F212N; "
                "several estimators each). The unchanged original is `centre_comparison.png`.")
    C1B += fig(os.path.join(FIG, "centre_comparison_images.png"),
                "The same estimators drawn over the native-resolution continuum and the 0.25&Prime; line moment maps (orange; errors 1&sigma;), "
                "with the F480M hole centre (green star) and the nominal position (blue +). Last panel: JWST F480M residual mosaic (dark = extinction).")
    C1B += fig(os.path.join(FIG, "centre_comparison_images_aces.png"),
                "ACES-resolution maps (2&ndash;3&Prime; beams, +-5&Prime; fields) with the same markers. At these beams errors are 0.05&ndash;0.18&Prime;.")
    C1B += md("""
**Group means (centroid estimator, 1&sigma; statistical in brackets).**

| group | &Delta;RA cos&delta; (&Prime;) | &Delta;Dec (&Prime;) |
|---|---|---|
| continuum B3, B7, B9, native beams | +0.17 (0.007) | +0.09 (0.006) |
| 3 mm lines, SO 3-2 and CS 2-1, 0.25&Prime;, ambient channels masked | +0.03 (0.012) | +0.01 (0.011) |
| B7 high-J lines, SO 8<sub>8</sub>-7<sub>7</sub> and CS 7-6, 0.25&Prime; | +0.28 (0.03) | +0.18 (0.03) |
| JWST F480M extinction hole (edge, ellipse and &tau;-mass methods) | &minus;0.28 (0.04) | 0.00 (0.04) |
| JWST F212N extinction hole | &minus;0.17 (0.06) | &minus;0.01 (0.04) |

* **The continuum and the 3 mm lines are offset**, by about 0.14&Prime; in RA (about 10&sigma;; about 1100 au), and the three dust bands agree with each other to 0.02&Prime;.
  The offset is not specific to one estimator: Gaussian, centroid and ring estimators give the same sign.
* **The offset depends on the line.** The two B7 high-J lines are not centred with the 3 mm lines; their centroids lie with the dust, or farther NE
  (the 2D-Gaussian fits give (+0.16, +0.11) for SO 8-7 and (+0.26, +0.11) for CS 7-6, so the estimator spread is as large as the
  statistical error). This fits the idea that the low-J 3 mm lines are optically thick (SO 3-2 is about &tau; 2&ndash;3 from the ³⁴SO ratio) and so average
  over the whole emitting surface, while the high-J lines are optically thin and follow the asymmetric dense gas that the dust also follows.
  It does not show that the 3 mm centroid is the mass centre. Differences in excitation, and the unexplained S/W brightness of the 3 mm maps
  (a possible bias toward the west), would shift an optically-thick centroid too.
* **The JWST extinction hole is on the other side**: the edge fits and the &tau; = &minus;ln(I/I<sub>bg</sub>) mass centroid agree to 0.01&Prime;, at
  about 0.28&Prime; west (F480M) and 0.17&Prime; west (F212N, with a larger statistical error, 0.055&Prime;) of the nominal position, so 0.45&Prime; from the dust centroid.
  The 3 mm line centroid lies between the dust and the hole. The hole is absorption against the extended background, so it
  traces the column of cold dust along each sight line, not the mass centre either; a centre set by the extinction would be near neither the dust nor the lines.
  Of the three, the 3 mm lines are the most central, but this is a statement about where the estimators sit, not a measurement of the explosion centre.
""")
    C1B += fig(os.path.join(FIG, "jwst_centroid.png"),
                "JWST extinction hole. Left: residual mosaics (stars subtracted) with edge points, best circle and ellipse; middle: extinction map with the &tau;-mass centroid; right: offsets by method.")
    C1C += "<h3>1c. Only SO 3&ndash;2 shows a velocity-dependent centroid shift, and no other line confirms it</h3>" + md("""
**Centroid versus velocity.** For each velocity window the line map is fit as the line-integrated map plus its two gradients, giving the window's
shift relative to the integrated map (linear in the data, so no collapse toward the aperture centre in faint channels). The window width (9&ndash;120 km/s)
is scanned for the largest shift significance, and the significance is calibrated against a null made of a zero-shift model plus noise with the measured
beam and channel correlation, counting the search over widths and velocities.

* **SO 3-2 shows a velocity-dependent shift in the standard run**: blue wing (&minus;165 to &minus;50 km/s) at (+0.06, &minus;0.04)&Prime;, red wing at (&minus;0.04, +0.03)&Prime;
  relative to the integrated map, so red minus blue is (&minus;0.09 &plusmn; 0.02, +0.06 &plusmn; 0.02)&Prime; (0.11&Prime;, about 900 au; red to the NW, PA about 304&deg;).
  Largest significance 5.1&sigma; at a width of 120 km/s; p = 0.04 after the search over widths and velocities (ellipse mode, all channels: p = 0.02, blue +0.04&Prime; E, red &minus;0.045&Prime; E).
* **Supporting species do not corroborate it.** Standard mode (ambient-cloud channels masked at 3 mm), p over all widths: SO 2(2)-1(1) 0.22, CS 2-1 0.20, <sup>34</sup>SO/SO<sub>2</sub> 97.70 GHz 0.14, SO<sub>2</sub> 4(3,1)-3(2,2) 0.08, SO 8-7 0.67, CS 7-6 0.32.
  SO 2(2)-1(1) and SO<sub>2</sub> show weak blue-versus-red trends (SO 2(2)-1(1) blue wing is shifted north, SO<sub>2</sub> blue wing south-west), neither significant, and their sense is not consistently the same as SO 3-2.
* **Ellipse mode (every channel kept, centroids only inside `mublo_ellipse.reg`)**: CS 2-1 becomes formally significant (p &lt; 0.01) but with the *opposite* sense to SO 3-2 (blue to the NW, red to the SE);
  because ambient-cloud channels are now included, this is more likely cloud emission leaking into the aperture than a source velocity gradient. The 97.70 GHz feature gives p = 0.02 with a large (0.1&ndash;0.2&Prime;) and poorly constrained red shift.
  The B7 high-J lines remain insignificant (SO 8-7 p = 0.30, CS 7-6 p = 0.12).
* **Not usable here:** HC<sub>3</sub>N 38-37 (template correlates at &rho; = 0.77 with the neighbouring <sup>12</sup>CO 3-2 wings, so no window passes the blend mask) and <sup>12</sup>CO 3-2 itself (cloud emission and absorption dominate; formal errors of 0.001&Prime; are not meaningful). CO is treated separately in `co_analysis.html`.
* The shifts are about &plusmn;0.05&Prime; about the 3 mm centroid, a third of the dust&ndash;line offset, so a velocity gradient does not explain that offset.
  **Net:** the SO 3-2 gradient is a p &asymp; 0.02&ndash;0.04 result in one line, with no support from the other tracers and with CS 2-1 contradicting it when ambient channels are allowed; it should be treated as suggestive only.
""")
    C1C += fig(os.path.join(FIG, "centroid_velocity.png"),
                "Left: template amplitude spectrum (grey: ambient channels masked). Middle: east and north shift of each velocity window (width chosen to maximise the offset significance) relative to the line-integrated map; "
                "titles give the maximum significance and p-values from the null Monte Carlo. Right: window positions on the sky, coloured by velocity, with the line-integrated centroid, the nominal position, the B7 dust centroid and the JWST F480M hole.")
    C1C += fig(os.path.join(FIG, "centroid_velocity_summary.png"),
                "Blue / core / red mean shifts (24 km/s windows) for all species, standard mode (ambient-cloud channels masked at 3 mm). p-values are over all widths and velocities. HC3N and CO are blended / cloud-dominated.")
    C1C += fig(os.path.join(FIG, "centroid_velocity_summary_ellipse.png"),
                "As above in ellipse mode: every channel kept, centroids computed only inside mublo_ellipse.reg.")
    C1C += fig(os.path.join(FIG, "centroid_velocity_highJ.png"),
                "Centroid versus velocity for the Band 7 high-J lines (standard mode). Ellipse-mode versions: centroid_velocity_ellipse.png, centroid_velocity_highJ_ellipse.png.")
    C1D += pm_section()
    cps = pickle.load(open(os.path.join(DM, "core_pl_shell_results.pkl"), "rb"))
    CP = {(f["family"], f["t0"]): f for f in cps["fits"]}
    cpo = cps["obs"]
    obs_edge = {b: fcps.edge_metric(cpo[b + "_mean"], cpo["rc"]) for b in ("B3", "B7", "B9")}
    best15, best12 = CP[("pl+shell+core", 15.0)], CP[("pl+shell+core", 12.0)]
    uc15 = CP[("uniform+core", 15.0)]

    def n_jump(f):
        q = f["q"]
        a, b = fcps.rho_dust(f["family"], q, np.array([q["r_in"] - 20.0, q["r_in"] + 20.0])) / (dm_.MU_H2 * dm_.MH)
        return a, b

    j15, j12 = n_jump(best15), n_jump(best12)
    m_sh15 = 10 ** best15["q"]["lm_sh"]
    m_pl15 = 10 ** best15["q"]["lm_pl"]
    cp_rows = []
    for t in (15.0, 12.0, 20.0):
        for fam in fcps.FAMILIES:
            f = CP[(fam, t)]
            q = f["q"]
            geo = ", ".join(lab % q[k] for k, lab in (("p", "p %.2f"), ("r_in", "R<sub>in</sub> %.0f"), ("dr", "&Delta;R %.0f"),
                                                      ("r_out", "R<sub>out</sub> %.0f")) if k in q)
            cp_rows.append([fam, "%g" % t, "%.0f / %d" % (f["chi2"], f["dof"]), "%.2f / %.2f" % (f["edge"]["B7"], f["edge"]["B9"]),
                            "%.3f" % f["m_dust"], "%.1e, %.0f au" % (f["m_core"], q["r_core"]), geo + ", taper %.0f" % q["w"],
                            ", ".join(f["at_bound"]) or "-"])
    DUST += "<h2>2. The dust is edge-brightened: a centrally concentrated interior inside a shell with an inner edge at ~2400 au and a soft outer fall to ~4800 au</h2>" + md(f"""
About the compact source the B3, B7 and B9 ring profiles show a central spike (r &lt; 0.1&Prime;; B7 0.66 mJy/beam) and then a plateau that does not fall:
from 0.17&Prime; to 0.33&Prime; it rises slightly (B7 0.40 &rarr; 0.42 mJy/beam, B9 2.14 &rarr; 2.35), before the edge falls over 0.4&ndash;0.55&Prime; (3300&ndash;4500 au).
A filled sphere of uniform density projects to a column that falls outward, so a plateau that stays level or rises means the emission is weighted toward the edge.

**Plateau ratio.** The shape test used here is the mean brightness over 0.30&ndash;0.36&Prime; divided by the mean over 0.16&ndash;0.22&Prime; (grey bands in the figure).
Observed: B3 {obs_edge['B3']:.2f}, B7 {obs_edge['B7']:.2f}, B9 {obs_edge['B9']:.2f}. B3 does not discriminate: its 0.18&Prime; &times; 0.14&Prime; beam blends the spike into the plateau, and every family gives 0.78&ndash;0.90 there.
In B7 and B9 the filled sphere + core gives {uc15['edge']['B7']:.2f} and {uc15['edge']['B9']:.2f}, against {obs_edge['B7']:.2f} and {obs_edge['B9']:.2f} observed.

The families below (`fit_core_pl_shell.py`) are sums of up to three components, each with its own mass: a uniform core, an interior power law n &prop; r<sup>&minus;p</sup> from 100 au, and a shell from R<sub>in</sub> to R<sub>in</sub> + &Delta;R.
Every family has a Gaussian outer taper of width W beyond its outer radius, so the soft fall at 0.4&ndash;0.55&Prime; is not forced onto the geometry. They are fitted jointly to B3, B7 and B9 rings &le; 0.6&Prime; at uniform T<sub>d</sub>, with full radiative transfer along each ray (B9 &tau; reaches ~0.3).
""")
    DUST += fig(os.path.join(FIG, "core_pl_shell_T15.png"),
                "Ring profiles about the adopted centre (points) and the best fit of each family at T<sub>d</sub> = 15 K. Legends give the plateau ratio (0.30&ndash;0.36&Prime; / 0.16&ndash;0.22&Prime;, grey bands) of the data and of each model. "
                "Lower left: residuals (B7 circles, B9 squares). Lower middle: fitted density n(H<sub>2</sub>) for gas-to-dust 1 (multiply by the gas-to-dust ratio). "
                "Lower right: the best fit (pl+shell+core) as a line-of-sight cut through the centre, to scale, with its density on a log colour scale (as in the geometry cartoons below; spherical, since these fits use ring means, and section 3a adds the one-sided shell and the thin limb), and the parameters of all four fits. The 12 K version is core_pl_shell_T12.png.")
    DUST += table(["family", "T<sub>d</sub> (K)", "&chi;&sup2; / dof", "plateau ratio B7 / B9 (data {:.2f} / {:.2f})".format(obs_edge["B7"], obs_edge["B9"]),
                   "M<sub>dust</sub> (M<sub>&odot;</sub>)", "core M<sub>dust</sub>, R", "geometry (au)", "at bound"], cp_rows)
    DUST += md(f"""
* **The filled sphere + core fails the shape test.** At 15 K and at 12 K it gives a plateau ratio of about 0.83 in B7 and B9 against 1.05&ndash;1.07, and its residuals have the corresponding pattern in both bands:
  too bright at 0.15&ndash;0.25&Prime; and too faint at 0.30&ndash;0.40&Prime; (figure, lower left). The earlier version of this section called it the best description because its &chi;&sup2; was lowest among the families tried then;
  those families had no shell, and &chi;&sup2; is not sensitive to this shape (next bullet).
* **&chi;&sup2; alone separates the families weakly.** The ring errors include the azimuthal scatter per independent beam, because the source is one-sided (section 3), so the plateau rings have 5&ndash;10% errors and the
  ~25% difference in plateau ratio is spread over a few correlated rings. At 15 K the best edge-brightened model improves &chi;&sup2; from {uc15['chi2']:.0f} to {best15['chi2']:.0f} for three more parameters;
  at 12 K the families are within {max(CP[(f_, 12.0)]['chi2'] for f_ in fcps.FAMILIES) - min(CP[(f_, 12.0)]['chi2'] for f_ in fcps.FAMILIES):.0f} of each other, and shell + core falls back to a nearly filled shell
  (R<sub>in</sub> {CP[('shell+core', 12.0)]['q']['r_in']:.0f} au). The argument for an edge-brightened structure rests on the plateau ratio and the residual pattern, which are the same in B7 and B9.
* **Best description: centrally concentrated interior + shell.** At 15 K the core + power law + shell model ({best15['chi2']:.0f}/{best15['dof']}, plateau ratio {best15['edge']['B7']:.2f} / {best15['edge']['B9']:.2f}) has
  - a shell whose density jumps up at R<sub>in</sub> = {best15['q']['r_in']:.0f} au ({best12['q']['r_in']:.0f} au at 12 K) by a factor of {j15[1]/j15[0]:.1f} ({j12[1]/j12[0]:.1f} at 12 K) and then falls as a Gaussian of width {best15['q']['w']:.0f} au,
    so the density is down by e<sup>2</sup> at about {best15['q']['r_in'] + 2*best15['q']['w']:.0f} au. The fitted flat-topped thickness &Delta;R goes to zero: the data need an inner edge and a soft outer fall, not a top-hat shell.
    The shell holds {m_sh15:.2f} M<sub>&odot;</sub> of dust, {100*m_sh15/best15['m_dust']:.0f}% of the total.
  - an interior n &prop; r<sup>&minus;{best15['q']['p']:.1f}</sup> (p = {best12['q']['p']:.1f} at 12 K) holding {m_pl15:.3f} M<sub>&odot;</sub> ({100*m_pl15/best15['m_dust']:.0f}%). This interior, not the separate uniform core, makes the central spike;
    the uniform core ({best15['m_core']:.1e} M<sub>&odot;</sub>, R &asymp; {best15['q']['r_core']:.0f} au) is degenerate with it and should not be read as a distinct object. The interior slope is steeper than shallow, but it carries little mass.
  - Without a shell, the power law + core family drives p to its lower bound of &minus;1 at 15 K (density rising outward), which is the same edge weighting expressed differently.
* **Column density, not temperature.** An outward-rising dust temperature could also brighten the edge, but it would raise the plateau ratio more in B9 than in B7. The ratios are nearly equal (B7 {obs_edge['B7']:.2f}, B9 {obs_edge['B9']:.2f}),
  and the 2000 au ring temperatures are flat (section 7b). T<sub>d</sub> = 20 K is excluded for every family (&chi;&sup2; {min(CP[(f_, 20.0)]['chi2'] for f_ in fcps.FAMILIES):.0f}&ndash;{max(CP[(f_, 20.0)]['chi2'] for f_ in fcps.FAMILIES):.0f}).
* **Sphere, ring or tilted disk is not decided by the radial profile.** A shell, a ring and a tilted disk with a bright rim can project to similar azimuthal means. Section 3 uses the 2D shape, and the 3D fit (3a) uses this radial structure as its starting point.
* **Mass.** {best15['m_dust']:.2f} M<sub>&odot;</sub> of dust at 15 K and {best12['m_dust']:.2f} at 12 K, the same as the earlier single-component fits ({sh['mdust']:.2f} and {by[('shell_env', 12.0)]['mdust']:.2f}), since the mass is set by the total flux.
  For gas-to-dust 1&ndash;10 that is {best15['m_dust']:.2f}&ndash;{10*best12['m_dust']:.1f} M<sub>&odot;</sub> of gas. Peak shell density n(H<sub>2</sub>) &asymp; {j15[1]:.1e} &times; (gas-to-dust) cm<sup>&minus;3</sup> at 15 K.
* No family is formally acceptable (reduced &chi;&sup2; 2&ndash;2.5 at 12&ndash;15 K). The largest remaining residual is at 0.45&ndash;0.55&Prime;, where every model is too bright in B9 and too faint in B7, so the outer fall is not a single-temperature Gaussian.

Method: ring profiles about the adopted centre; errors combine the azimuthal scatter per independent beam, the off-source rms and a 5% floor. Ossenkopf &amp; Henning mrn6 opacity, CMB subtracted, each band convolved with its beam.

**Earlier single-component fits (no core, no taper; kept for reference).** These are the fits behind the previous version of this section and of the geometry cartoons. A top-hat shell without a core collapses to a filled sphere because nothing else can supply the central spike;
with a central component the shell is preferred.
""")
    DUST += fig(os.path.join(FIG, "geom_dust_profile.png"),
                "Illustrative single-component geometries without a central component (line-of-sight cross-sections above, B7 ring profile against the data below). A hollow shell alone gives a central dip; it is the shell plus a centrally concentrated interior (above) that matches.")
    DUST += fig(os.path.join(FIG, "density_fit_T15_profiles.png"),
                "Ring profiles (points) in B3, B7 and B9 and the best fit of each family at T<sub>d</sub> = 15 K; none reproduces the central spike.")
    DUST += table(hdr, fit_rows)
    DUST += "<p>Sensitivity of <code>shell_env</code> to dust temperature:</p>" + table(hdr, sens_rows)
    DUST += fig(os.path.join(FIG, "density_core_extended_T15.png"),
                "Core plus extended-component fits at T<sub>d</sub> = 15 K (core: dotted, uniform+core only). The core improves the innermost rings but does not remove the plateau misfit.")
    LINES += line_section(lines, lrows, sh)
    asy = Table.read(os.path.join(DM, "asymmetry.ecsv"))
    clab = lambda c: "adopted centre (compact source)" if c.startswith("adopted") else "nominal position"
    arow = [[clab(r["centre"]), r["band"], "%.2f" % r["m1_amp"], "%.0f" % r["m1_pa"], "%.2f" % r["m2_amp"]] for r in asy]
    A4 = {(clab(r["centre"])[:3], r["band"]): r for r in asy}
    a_ = lambda b, k="m1_amp", c="ado": A4[(c, b)][k]
    ASYM += "<h2>3. The dust is one-sided: a partial shell, brighter to the ENE in column density, not in temperature</h2>" + md("""
All bands were smoothed to a common 0.2&Prime; circular beam and measured in 30&deg; position-angle sectors (N through E) in an annulus
0.10&ndash;0.40&Prime;. The m=1 amplitude is the one-sided (limb) fraction of the mean; m=2 is elongation.
""")
    ASYM += fig(os.path.join(FIG, "geom_dust_shape.png"),
                "B7 dust about the compact source (left) and four candidate shapes on the sky (east to the left), with the measurement that rules each in or out.")
    ASYM += fig(os.path.join(FIG, "dust_asymmetry.png"),
                "Top: sector means (normalised) about the adopted centre (the compact source; left, labelled 'adopted dust centre') and about the nominal position (right). Bottom: spectral indices by sector.")
    ASYM += table(["centre", "band", "m=1 amplitude", "m=1 PA (deg)", "m=2 amplitude"], arow)
    ASYM += md(f"""
* **One-sided.** About the compact source the bright side is at PA {min(a_(b, 'm1_pa') for b in ('B3', 'B7', 'B9')):.0f}&ndash;{max(a_(b, 'm1_pa') for b in ('B3', 'B7', 'B9')):.0f}&deg; (east-north-east), with
  m=1 = {a_('B7'):.2f} (B7) and {a_('B9'):.2f} (B9): the annulus brightness varies by roughly &plusmn;{100*a_('B7'):.0f}%. About the nominal position the contrast is larger
  ({a_('B7', c='nom'):.2f} in B7) at PA {a_('B7', 'm1_pa', 'nom'):.0f}&deg;. The 3D fits below find the same axis (&psi; &asymp; 75&deg;).
* **Not a temperature asymmetry.** A one-sided warm region would raise the contrast toward shorter wavelength; B9 ({a_('B9'):.2f}) is not more contrasted than B7 ({a_('B7'):.2f}),
  and the PA agrees to within 4&deg; between the two. The asymmetry is in column density.
* **B3 is less one-sided** (m=1 = {a_('B3'):.2f}). All bands are at the same 0.2&Prime; beam, so this is not resolution. Either B3 contains a more symmetric component than the B7/B9 dust (free-free or a flatter-spectrum dust population), or the B3 sector means are noisier; not analysed further.
* No formal errors: the sector means are not independent beams and the B3 and B7/B9 beams are treated as circular (geometric mean). Differences of a few 0.01 in m=1 or a few degrees in PA are not significant.
""")
    t_dyn_yr = sh["r_out"] * AU_KM / 60.0 / YR_S
    t_dyn_yr_fast = sh["r_out"] * AU_KM / 130.0 / YR_S
    (sx, sy), (dx_, dy_) = ac.REFS[1][1], ac.REFS[2][1]
    off = np.hypot(dx_ - sx, dy_ - sy)
    d_au = off * 8200.0
    v_drift = d_au * AU_KM / (t_dyn_yr * YR_S)
    pm = v_drift / (4.74 * 8200.0) * 1e3
    m_lo, m_hi = sh["mdust"] * 1.0, sh["mdust"] * 10.0
    mdot_lo, mdot_hi = m_lo / t_dyn_yr, m_hi / t_dyn_yr
    ke = lambda m: 0.5 * m * MSUN_G * (6e6) ** 2
    lw_lo, lw_hi = ke(m_lo) / (t_dyn_yr * YR_S), ke(m_hi) / (t_dyn_yr * YR_S)
    vol = 4 / 3 * np.pi * (sh["r_out"] * AU_CM) ** 3
    sw = lambda n: vol * n * 2.8 * MH_G / MSUN_G
    # momentum: P = M V against what the present light can push (L t / c), and the net (dipole) momentum of the
    # one-sided shell of the PS dust fit (exp(A cos gamma) shell: <cos gamma> = coth A - 1/A, Langevin)
    LSUN_ERG, C_CMS, KMS_CGS = 3.828e33, 2.998e10, 1e5
    p_lo, p_hi = m_lo * 60.0, m_hi * 60.0                         # Msun km/s
    pcgs = lambda pp: pp * MSUN_G * KMS_CGS
    p_rad = 10.0 * LSUN_ERG * t_dyn_yr * YR_S / C_CMS             # L <= 10 Lsun (section 11) over R/V, single scattering
    l_req = lambda pp: pcgs(pp) * C_CMS / (t_dyn_yr * YR_S) / LSUN_ERG
    psb = pickle.load(open(os.path.join(DM, "ps_dust_compare.pkl"), "rb"))["ps"][0]
    f_shl = 1.0 - psb["f_core"] - psb["f_int"]
    lang = 1.0 / np.tanh(psb["amp_ps"]) - 1.0 / psb["amp_ps"]
    dip = f_shl * lang * np.cos(np.radians(psb["incl"]))       # net sky-plane momentum / P, for radial motion at V
    rr = np.linspace(psb["r_in"], 6000.0, 4000)
    r_o = psb["r_in"] + psb["dr_sh"]
    wr = rr ** 2 * np.where(rr < r_o, 1.0, np.exp(-0.5 * ((rr - r_o) / psb["w_t"]) ** 2))
    r_sh = float((rr * wr).sum() / wr.sum())                       # mass-weighted shell radius
    d_mass = dip * r_sh                                            # mass-centroid offset from a source fixed at the shell centre
    v_rec = lambda pp: dip * pp / 1.0                              # km/s for a 1 Msun remnant
    slow = lambda m, n: m / (m + sw(n))
    EJECT += "<h2>6. The material was ejected, not swept up, and a single event is the simpler reading</h2>" + md(f"""
Order-of-magnitude assessment from the fitted geometry, not a fit of a wind or bow-shock model. Inputs:
R<sub>out</sub> = {sh['r_out']:.0f} au, V = 60 km/s (the SO wings extend to roughly &plusmn;130 km/s), M<sub>gas</sub> = {m_lo:.2f}&ndash;{m_hi:.1f} M<sub>&odot;</sub>
(dust {sh['mdust']:.2f} M<sub>&odot;</sub> times gas-to-dust 1&ndash;10; section 5 prefers the upper half of this range), distance 8.2 kpc.
The source is the compact ALMA source with its JWST F480M counterpart (adopted centre); the extended dust centroid lies {off:.2f}&Prime; ({d_au:.0f} au) from it, toward the bright side.

| quantity | value | assumption |
|---|---|---|
| expansion time R/V | {t_dyn_yr:.0f} yr ({t_dyn_yr_fast:.0f} yr at 130 km/s) | free expansion at constant speed |
| source drift needed to explain the {off:.2f}&Prime; ({d_au:.0f} au) dust&ndash;source offset | {v_drift:.0f} km/s | offset built up over R/V |
| corresponding proper motion | {pm:.2f} mas/yr | 8.2 kpc |
| mean mass-loss rate to build the shell | {mdot_lo:.1e}&ndash;{mdot_hi:.1e} M<sub>&odot;</sub>/yr | all gas mass delivered over R/V |
| kinetic energy / mean mechanical luminosity | {ke(m_lo):.0e}&ndash;{ke(m_hi):.0e} erg / {lw_lo:.0e}&ndash;{lw_hi:.0e} erg/s | 60 km/s |
| ambient mass inside R<sub>out</sub> | {sw(1e4):.3f} / {sw(1e5):.2f} / {sw(1e6):.1f} M<sub>&odot;</sub> at n(H<sub>2</sub>) = 10<sup>4</sup> / 10<sup>5</sup> / 10<sup>6</sup> cm<sup>-3</sup> | uniform ambient medium |
| slow-down from sweeping up that mass, V/V<sub>0</sub> = M/(M + M<sub>swept</sub>) | {slow(m_lo, 1e5):.2f}&ndash;{slow(m_hi, 1e5):.2f} at 10<sup>5</sup>, {slow(m_lo, 1e6):.2f}&ndash;{slow(m_hi, 1e6):.2f} at 10<sup>6</sup> cm<sup>-3</sup> | momentum conserved |
| radial momentum P = M V | {p_lo:.0f}&ndash;{p_hi:.0f} M<sub>&odot;</sub> km/s = {pcgs(p_lo):.1e}&ndash;{pcgs(p_hi):.1e} g cm/s ({p_hi * 130 / 60:.0f} M<sub>&odot;</sub> km/s if all gas moved at 130 km/s) | all gas at 60 km/s |
| momentum the present source can supply, L t/c | {p_rad:.1e} g cm/s, {pcgs(p_lo) / p_rad:.0e}&ndash;{pcgs(p_hi) / p_rad:.0e} times less than P | L &le; 10 L<sub>&odot;</sub> (section 11) for R/V, every photon absorbed once |
| luminosity radiation driving would need / energy it would radiate | {l_req(p_lo):.0e}&ndash;{l_req(p_hi):.0e} L<sub>&odot;</sub> for R/V / P c = {pcgs(p_lo) * C_CMS:.0e}&ndash;{pcgs(p_hi) * C_CMS:.0e} erg | single scattering |
| net momentum of the one-sided shell | {dip * p_lo:.0f}&ndash;{dip * p_hi:.0f} M<sub>&odot;</sub> km/s ({100 * dip:.0f}% of P) toward PA {psb['psi']:.0f}&deg; | PS dust fit (section 3): shell fraction {f_shl:.2f}, modulation exp(A cos &gamma;) with A = {psb['amp_ps']:.2f} so &lang;cos &gamma;&rang; = {lang:.2f}, axis {psb['incl']:.0f}&deg; from the sky plane; radial motion at V; gas follows dust |
| recoil of the remnant if that momentum was not balanced | ({v_rec(p_lo):.0f}&ndash;{v_rec(p_hi):.0f} km/s) &times; (1 M<sub>&odot;</sub>/M<sub>rem</sub>) toward PA {(psb['psi'] + 180) % 360:.0f}&deg;; {v_rec(p_lo) * t_dyn_yr * YR_S / AU_KM:.0f}&ndash;{v_rec(p_hi) * t_dyn_yr * YR_S / AU_KM:.0f} au over R/V for 1 M<sub>&odot;</sub> | momentum conservation |
| offset of the mass centroid from a source fixed at the shell centre | {d_mass:.0f} au ({d_mass / 8200:.2f}&Prime;) toward PA {psb['psi']:.0f}&deg;, against {d_au:.0f} au measured | PS geometry, mass-weighted shell radius {r_sh:.0f} au |

**What the numbers establish**

* **The shell is mostly ejected material, not swept-up gas.** The surrounding gas has a mean density of {sci(mean_density()['n'])}&ndash;{sci(mean_density()['aces'][1])} cm<sup>&minus;3</sup> (section 14a), so the
  ambient mass inside R<sub>out</sub> is {mean_density()['msw'][0]:.3f}&ndash;{mean_density()['msw'][1]:.2f} M<sub>&odot;</sub>, well below the fitted mass. A swept-up mass equal to the ejecta mass would need a dense core of {sci(mean_density()['need']['gas-to-dust 1']['n'])}&ndash;{sci(mean_density()['need']['gas-to-dust 10']['n'])} cm<sup>&minus;3</sup> around the MUBLO (gas-to-dust 1&ndash;10). If swept-up gas kept its molecules, HCN in the line wings limits the surrounding density to &lt; {sci(hcn_wing()['n12'])}&ndash;{sci(hcn_wing()['n20'])} cm<sup>&minus;3</sup> (section 14).
* **A steady wind would need eruptive mass loss**: {mdot_lo:.0e}&ndash;{mdot_hi:.0e} M<sub>&odot;</sub>/yr sustained for about {t_dyn_yr:.0f} yr, orders of magnitude above stellar-wind rates.
  An impulsive ejection (merger, common-envelope or explosive event) needs no such sustained rate and is the simpler reading.
* **The momentum did not come from the present source's light.** P is {pcgs(p_lo) / p_rad:.0e}&ndash;{pcgs(p_hi) / p_rad:.0e} times what a &le; 10 L<sub>&odot;</sub> source can deliver in R/V.
  Driving it by radiation would take {l_req(p_lo):.0e}&ndash;{l_req(p_hi):.0e} L<sub>&odot;</sub> for {t_dyn_yr:.0f} yr, or {pcgs(p_lo) * C_CMS:.0e}&ndash;{pcgs(p_hi) * C_CMS:.0e} erg radiated in a shorter burst; luminous red novae radiate about 10<sup>45</sup>&ndash;10<sup>48</sup> erg (approx.).
  Multiple scattering in the dust gains a factor of order the infrared optical depth, which is not large enough to close a gap of 10<sup>5</sup>. The ejection was dynamical (merger, common-envelope ejection or explosion), which agrees with the energy argument in 11a.
  For comparison, proto-planetary nebula outflows carry about 10<sup>37</sup>&ndash;10<sup>40</sup> g cm/s, up to ~10<sup>3</sup> times what their 10<sup>3</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> central stars can supply (Bujarrabal et al. 2001, approx.); MUBLO is at the upper end of that momentum range with a much fainter source.
* **Lopsided ejection would kick the remnant at about the drift speed in the table**, and in the observed sense: the extra mass toward PA {psb['psi']:.0f}&deg; carries a net {dip * p_lo:.0f}&ndash;{dip * p_hi:.0f} M<sub>&odot;</sub> km/s, so a remnant of
  1 M<sub>&odot;</sub> would recoil at {v_rec(p_lo):.0f}&ndash;{v_rec(p_hi):.0f} km/s away from the bright side (proportionally less for a heavier one), against the {v_drift:.0f} km/s drift that would build the offset.
  The offset does not require either a drift or a kick, though: with the source fixed at the centre of the shell, the excess mass on the bright side alone puts the mass centroid {d_mass:.0f} au from the source, against {d_au:.0f} au measured.
  This agreement is partly by construction, since the PS fit reproduces the dust image and with it the centroid. The offset therefore does not separate a stationary source with a lopsided ejection from a drift or a recoil;
  that needs the centre of the shell located independently of its mass distribution, which the present fits do not do (the shell centre is fixed at the adopted source).
* **The source offset needs only a slow drift, if it is a drift**: {v_drift:.0f} km/s ({pm:.2f} mas/yr), {13*pm:.0f} mas over the 13 years between the 2012 and 2025 ALMA data. The measured limits (1d) are tens of mas/yr, and even the best follow-up configuration considered there reaches about 1.3 mas/yr at 3&sigma;, so this drift is not testable with ALMA astrometry at present.

**What is not established**

* **Cause of the one-sided shell.** A drifting source, an ambient density gradient (denser cloud on the bright side) and an anisotropic ejection all produce a one-sided, achromatic limb.
  The dust alone does not separate them (section 3: the moving-source geometry G2 fits the dust better than a symmetric modulation, but through the axis tilt, not through a source drift).
* **Impulsive versus steady, from kinematics: the line widths do not separate them.** For almost any expanding geometry the sight line through the centre crosses the widest range of
  line-of-sight velocities, so the projected line width is largest at the centre and falls toward the edge. That holds for homologous expansion (v &prop; r; the width scales with the path length),
  for a constant-speed shell (double-peaked at the centre, single and narrow at the limb) and for a steady wind. The data behave this way (figure below, `linewidth_radius.py`):
  the ring-mean moment-2 width of SO 3&ndash;2 falls from 73 &plusmn; 1 km/s at the centre to 58 &plusmn; 2 km/s at 0.55&ndash;0.65&Prime;, and CS 2&ndash;1 and SO 2&ndash;1 from 73&ndash;74 to 62&ndash;65 km/s.
  The lines are no narrower at the centre than elsewhere; they are 10&ndash;25% wider, as the &sigma;<sub>v</sub> panel of MUBLO_LTE_maps also shows. (An earlier version of this section said the reverse; that was wrong.)
  A 10&ndash;25% fall is what a 0.25&Prime; beam leaves of most expanding geometries, so this has not been turned into a quantitative test.
* **A separate narrow component sits at the centre.** Under the broad emission, SO 8&ndash;7 and CS 7&ndash;6 have a narrow peak at v<sub>LSR</sub> &asymp; 43&ndash;46 km/s with FWHM 28 &plusmn; 2 and 30 &plusmn; 4 km/s in the central ring,
  confined to r &lt; 0.25&Prime; (one beam). This is the "slow gas at the centre" of 5a. It is narrow where the broad gas is widest, so it is not the slow end of the same expanding flow:
  it is a distinct compact, slow component (or gas nearly at rest near the source). The 1D fits (5c) absorb it into a speed law that falls steeply outward; a two-component model is the more direct description.
  The alternative is that it is the slow end of one homologous flow: with V &prop; r the gas nearest the source is the slowest, and if the emission is concentrated there the central sight line shows a narrow peak on broad wings.
  That model (H1 in 5c, V &prop; r with T &prop; r<sup>&minus;0.24</sup>) fits the SO 8&ndash;7 rings and spectrum as well as the steep fall (profile &chi;<sup>2</sup> {F1['H1']['chi_parts']['SO8877'][0]:.0f} against {VB['chi_parts']['SO8877'][0]:.0f}), so the narrow peak does not by itself require a second component.

Tests that would discriminate:

1. Where is the ambient dense gas relative to the bright limb? The ACES ambient-cloud channels (masked above) map this directly.
2. Line kinematics at native resolution: the shape of the width-versus-radius curve (sharper at native resolution than in the 0.25&Prime; beam) separates a filled homologous flow from a shell, and a bulk velocity offset or one-sided velocity gradient would indicate a moving source.
3. Astrometry of the compact source at the sub-mas/yr level (the required drift); current and planned ALMA epochs do not reach it, so this test is not available.
""")
    EJECT += fig(os.path.join(FIG, "linewidth_radius.png"),
                 "Line width against radius about the compact source, 0.25&Prime; matched cubes (`linewidth_radius.py`). Left: moment-2 width of the ring-mean spectrum (baseline removed, smoothed to 10 km/s, "
                 "&minus;160 to +240 km/s; errors are noise only) for the three 3 mm lines with the highest S/N; the 3 mm lines include some ambient-cloud emission at 0&ndash;90 km/s. Middle: SO 3&ndash;2 ring spectra, peak-normalised: "
                 "the line narrows outward. Right: SO 8&ndash;7 ring spectra in K: a narrow peak at about 45 km/s confined to the central beam sits on a weak broad component. Rings inside 0.25&Prime; are not independent.")
    DUST3D, LINES3D = fit3d_section()
    SED += sed_section()
    CAV += "<h2>Caveats</h2>" + md("""
* The 1D fits (sections 2, 5) are spherically symmetric, applied to a source whose continuum is a partial shell with a bright ENE limb: they describe the
  azimuthally averaged radial structure. Section 6 treats the asymmetry.
* The dust temperature is an assumption (uniform in radius, except the PST/PSLT variants of 3a), and the fitted mass scales inversely with it.
* Dust opacity (mrn6) is fixed; the earlier carbon-versus-silicate analysis shows the opacity choice moves the mass.
* The 1D LVG populations ignore the dust radiation field.
* Line models assume Sobolev LVG with a single radial velocity law plus local turbulence; a slow central component, a velocity field that is not monotonic in radius, or non-radial motions are not modelled.
  Parameters at fit bounds (5c) mean the adopted functional forms are too restrictive, and local minima are not excluded.
* 3D fits: stage-1 dust structure frozen in the line fits, uniform T<sub>kin</sub>, one-parameter asymmetry (plus the limb, second limb or clumps in PSL, PSL2, PSLK), gas-to-dust and X degenerate in LTE, 125 au cells (62.5 au for the limb-width tests), 2&times; coarsened line grid (central SO 8&ndash;7 moment about 4% low), local minima not excluded.
* Line-aperture errors ignore channel correlation (5a), so formal significances of single annulus measurements are upper limits.
* The inner density is zero by construction in `shell_env`; the data constrain what fraction of dust lies inside about 1000 au
  only through the central dip in the profiles.
""")
    CAV += md("""
**Reproduce:** `native_dust_profiles.py` &rarr; `fit_density_models.py` &rarr; `plot_fit_models.py`; `centre_comparison.py`;
`run_line_models.py` &rarr; `plot_line_models.py`; `obs3d.py` &rarr; `fit3d.py` &rarr; `plot3d.py`; `binary_ejecta.py`; `compact_colour.py`; `build_reports.py`.
""")
    psc = pickle.load(open(os.path.join(DM, "ps_dust_compare.pkl"), "rb"))
    pss, psq = psc["summary"], psc["ps"][0]
    ps_chi2 = psc["ps"][1]
    ASYM += "<h3>3a. In 3D, a one-sided shell with an inner edge and a thin ENE limb, around a centrally concentrated interior, fits the dust best; a flattened disk does no better than a sphere</h3>" + DUST3D
    ASYM += md(f"""
**Improved one-sided shell (PS), informed by section 2.** G2 above is a filled shell (its R<sub>in</sub> goes to the 300 au floor) whose one-sidedness, 1 + A cos &gamma;, is at its bound A = 3.
Its azimuthal-mean profile has a plateau ratio of {pss[('G2', 'B7')]['plateau']:.2f} (B7) and {pss[('G2', 'B9')]['plateau']:.2f} (B9), against 1.07 and 1.00 for the same pixels, so it has the radial shape that section 2 rejects;
its &chi;&sup2; advantage over the sphere comes from the asymmetry.
PS (`model3d_extra.py`, kind "PS") puts the section 2 radial structure into 3D: a uniform core, an interior n &prop; r<sup>&minus;p</sup> from 100 au, and a shell with an inner edge R<sub>in</sub>, a flat part &Delta;R and a Gaussian outer taper W,
with only the shell modulated one-sidedly by exp(A cos &gamma;) about an axis at PA &psi; and inclination i. Dust-only fit (stage 1, same pixels and errors as G2; 8 starts converge to the same solution):

| | G2 | PS |
|---|---|---|
| dust &chi;&sup2; (B3 + B7 + B9, 728 pixels) | 6956 | {ps_chi2:.0f} |
| B7 / B9 &chi;&sup2; | {pss[('G2', 'B7')]['chi2']:.0f} / {pss[('G2', 'B9')]['chi2']:.0f} | {pss[('PS', 'B7')]['chi2']:.0f} / {pss[('PS', 'B9')]['chi2']:.0f} |
| plateau ratio B7 / B9 (data 1.07 / 1.00) | {pss[('G2', 'B7')]['plateau']:.2f} / {pss[('G2', 'B9')]['plateau']:.2f} | {pss[('PS', 'B7')]['plateau']:.2f} / {pss[('PS', 'B9')]['plateau']:.2f} |
| free parameters (dust) | 8 | 11 |

* **PS structure.** Shell inner edge R<sub>in</sub> = {psq['r_in']:.0f} au, flat for &Delta;R = {psq['dr_sh']:.0f} au, then a taper W = {psq['w_t']:.0f} au. Interior n &prop; r<sup>&minus;{psq['p_int']:.2f}</sup> with {100*psq['f_int']:.0f}% of the mass;
  uniform core {100*psq['f_core']:.1f}% (R &asymp; {psq['r_core']:.0f} au, degenerate with the interior as in section 2). Dust mass {10**psq['log_md']:.3f} M<sub>&odot;</sub> at 15 K.
* **One-sidedness.** A = {psq['amp_ps']:.2f}, so the shell density is e<sup>2A</sup> &asymp; {np.exp(2*psq['amp_ps']):.0f} times higher on the bright side than on the opposite side, at PA {psq['psi']:.0f}&deg;; the faint (WSW) side is open in the sense of being an order of magnitude thinner, not empty.
  The linear form 1 + A cos &gamma; used in G1/G2 does worse for the same radial structure (&chi;&sup2; 7387, A = 1.86), and modulating the interior as well does not help (7338).
* **Inclination is not constrained by the dust**: fits with i from &minus;22&deg; to +42&deg; are within &Delta;&chi;&sup2; = 3. G2's i &asymp; &plusmn;48&deg; was not tested for the same degeneracy and should be treated with the same caution.
* **What still fails.** Both models are too faint along the brightest part of the ENE arc (0.2&ndash;0.4&Prime; east, red in the residuals) and too bright just inside it. A smooth cos &gamma; modulation of a spherical shell does not make an arc that narrow;
  a thinner bright limb is tested below (PSL).
* **Lines (stage 2: structure frozen, kinematics, abundances, gas-to-dust and T<sub>gas</sub> free; same 580 sector-spectrum bins as G2).**

  | | dust &chi;&sup2; | line &chi;&sup2; LTE | line &chi;&sup2; LVG | total (LTE) |
  |---|---|---|---|---|
  | S (sphere) | 15673 | 1618 | 1709 | 17291 |
  | G1 | 8098 | 1739 | &ndash; | 9837 |
  | G2 | 6957 | 1966 | 2325 | 8923 |
  | PS | 6591 | 1856 | 1995 | 8447 |

  PS has the lowest total, almost all from the dust. The lines do not separate the geometries: the sphere fits them best, and the spread (1618&ndash;1966) is small next to the dust differences, as in 5d.
  PS's velocity law rises outward. In the first run (table) it went to the bound a = &minus;1 (V = 72 km/s at 2500 au). With the bound widened to a = &minus;2.5 and the fit repeated (`fit3d_ps_amin-2p5.log`), LTE returns a = &minus;1.01 (V = 71 km/s at 2500 au, V &prop; r, i.e. homologous; line &chi;&sup2; 1855)
  and LVG a = &minus;0.54 (V = 86 km/s, &sigma;<sub>turb</sub> = 11.5 km/s; line &chi;&sup2; 2000). Both are inside the bound, so the near-homologous law is what these data prefer, not a bound artefact.
  The LVG solution is poorly determined: the first run reached &chi;&sup2; 1995 with a = &minus;1 and &sigma;<sub>turb</sub> &asymp; 2 km/s, and the rerun 2000 with a = &minus;0.54 and &sigma;<sub>turb</sub> = 11.5, so a and &sigma;<sub>turb</sub> trade off.
  This is opposite to the steep fall (a &asymp; 2.5) of the 1D fit in 5c. The two fits weight different data (the 1D fit, ring-resolved SO 8&ndash;7; the 3D fit, five sector spectra of four lines), so the tension remains: the sector spectra favour near-homologous expansion, the SO 8&ndash;7 rings a fast core.
  First run: gas-to-dust 10 (LVG, at its bound); T<sub>gas</sub> 8 K (LTE) and 11 K (LVG); &sigma;<sub>turb</sub> 1.4&ndash;2 km/s; i &asymp; &minus;6 to &minus;8&deg;. Rerun: gas-to-dust 10 (LVG, at its bound); T<sub>gas</sub> 8 K; i &asymp; &minus;6&deg; (LTE) and +0.5&deg; (LVG).
  The LTE fits also return a gas-to-dust ratio (8.6 and 7.3), but in LTE only gas-to-dust &times; X enters (see PSL below), so those values are not measurements.
""")
    ASYM += fig(os.path.join(FIG, "ps_dust_compare.png"),
                "B7 (top) and B9 (bottom) dust on the fitted pixels: data, G2 model and residual, PS model and residual ((data &minus; model)/error, &plusmn;5), and ring means of data and models with the plateau ratio (grey bands). East to the left; cross: adopted centre.")
    ASYM += PSTL + PSLX
    DISK += fig(os.path.join(FIG, "geom_disks.png"),
        "Sky view (east to the left) of the continuum ellipse (major axis PA 160&deg;) with the observed red-minus-blue SO 3&ndash;2 wing offset (black) and the offset direction each disk model predicts (red).")
    LINES += "<h3>5d. In 3D, the lines do not distinguish the expanding geometries</h3>" + LINES3D
    CAND = "<h2>8. Geometries still to test</h2>" + md(f"""
No model tested so far reproduces both lines. The dust and the SO line fit reasonably; the CS emission beyond the dust edge and the brightness of the SO core do not. These are the candidates not yet modelled,
in the order I would try them. Each is matched to the observation that would test it.

1. **Slow equatorial torus with fast bipolar lobes.** This is the common geometry of luminous red novae and other merger ejecta. The SO core would be the torus and the CS halo and fast wings the lobes.
   It also offers a natural reason for the one-sided dust, through one lobe or one side of the torus. Test: native-resolution position-velocity cuts along and across PA &asymp; 75&deg;.
2. **Two kinematic components**: a compact fast outflow inside a slow, extended envelope. This is what the steep 1D velocity law approximates, made explicit with separate abundances so that CS can extend beyond the SO.
3. **Bow shock or partial cap from a moving source.** This explains the one-sided limb. It predicts a velocity gradient along the axis and dense ambient gas on the bright side.
4. **Multiple episodic shells.** These would give discrete velocity components and steps in the profile; the CO step at +105..+115 km/s is a candidate.
5. **Infall.** Optically thin spectra cannot separate it from outflow. Self-absorption in the optically thick SO 3&ndash;2 or CO would.
6. **A clumpy shell.** The central spike could be a clump on the sight line rather than a core. Native B9 structure and clump velocities would test it.

**Status (2026-11-16).** Candidates 1&ndash;4 are implemented as 3D geometries TB (torus + bipolar lobes), TC (two kinematic components), BS (bow shock) and MS (three shells) in `model3d_extra.py` and are being fitted jointly to the dust and lines (`fit3d_extra.py`, SLURM job 51663054; results to `fit3d_results_extra.pkl`, figure from `plot3d_extra.py`).
Short dust-only fits already give dust &chi;&sup2; 9600&ndash;11800 for the four, between the sphere (15700) and the tilted one-sided shell G2 (7000).
**Update (2026-11-20): the joint fits are complete** (`fit3d_extra.log`). Dust &chi;&sup2; / line &chi;&sup2; (LTE; 728 and 580 points): bow shock BS {xg[('BS', 'lte_free')]['chi2_dust']:.0f} / {xg[('BS', 'lte_free')]['chi2_lines']:.0f},
torus + lobes TB {xg[('TB', 'lte_free')]['chi2_dust']:.0f} / {xg[('TB', 'lte_free')]['chi2_lines']:.0f}, three shells MS {xg[('MS', 'lte_free')]['chi2_dust']:.0f} / {xg[('MS', 'lte_free')]['chi2_lines']:.0f},
two kinematic components TC {xg[('TC', 'lte_free')]['chi2_dust']:.0f} / {xg[('TC', 'lte_free')]['chi2_lines']:.0f}; the LVG line &chi;&sup2; are {min(xg[(g, 'lvg_free')]['chi2_lines'] for g in ('TB', 'TC', 'BS', 'MS')):.0f}&ndash;{max(xg[(g, 'lvg_free')]['chi2_lines'] for g in ('TB', 'TC', 'BS', 'MS')):.0f}.
The bow shock matches the dust about as well as PS and has about the same total ({xtot['BS']:.0f} against {pstl['lte_ps_total']:.0f}); its lines are the worst of the four. The two-component model has the best lines of any geometry tried ({xg[('TC', 'lte_free')]['chi2_lines']:.0f})
but a symmetric-shell dust fit, so its total is {xtot['TC']:.0f}. None approaches PS with a thin limb (PSL, below), and with every line &chi;&sup2;/N near 3 the line differences rank the models without separating them.
A fifth geometry, PS (centrally concentrated interior + one-sided shell with an inner edge, from section 2), gives dust &chi;&sup2; {ps_chi2:.0f}, below G2.
**Update (2026-11-18).** PS with a thin ENE limb (PSL) lowers this to {pstl['psl']['chi2']:.0f} and has the lowest LTE dust + line total ({pstl['lte']['chi2_dust'] + pstl['lte']['chi2_lines']:.0f}) inside the luminosity budget; a radial dust temperature gradient adds little and is not separated from the density (section 3a).
The largest remaining residual, a B7 excess just north of the limb (PA 0&ndash;45&deg;, 0.3&ndash;0.5&Prime;), is a candidate for a second limb segment or a clumpy shell (candidate 6).
**Update (2026-11-19).** Both were tried (section 3a): a second limb segment (PSL2, dust &chi;&sup2; {pslx['S']['PSL2']['chi2']:.0f}) and two clumps (PSLK, {pslx['S']['PSLK']['chi2']:.0f}) remove most of that excess and fit about equally well; a free opacity slope (PSLB, {pslx['S']['PSLB']['chi2']:.0f}) does much less. In the LTE line fits the free PSL2 fit puts the shell axis near the line of sight and its lines are worse than PSL's; with the axis held within 40&deg; of PSL's PA and 25&deg; of the sky plane, PSL2 has the lowest dust + line total ({pslx['axis']['chi2_dust'] + pslx['axis']['chi2_lines']:.0f}, PSLK {pslx['pklte']['chi2_dust'] + pslx['pklte']['chi2_lines']:.0f}), with the axis on the PA 105&deg; edge of that range. The second-limb and clump geometries are not separated by the lines.
The L2 ballistic models of section 9 are a separate, 2D test of the one-sided dust.
""") + fig(os.path.join(FIG, "geom_candidates.png"), "Schematics of the geometries not yet modelled, what each would explain, and the observation that would test it.")
    CAV += md(f"""
**Model runs behind this report.** The 1D line refit is complete. The 1D homologous variants (5c), the 3D run with wider velocity bounds (5d) and the joint fits of the section 8 geometries are complete. Both 3D runs stopped before the LVG fits of G1 and DP;
the LTE fits of all five geometries are complete. The PS variants (section 3a) have dust-only fits for PST, PSL and PSLT (`fit3d_pstl_dust.log`; the unbounded-gradient run is `fit3d_pstl_dust_q15.log`) and LTE line fits for PSL and PSLT (`fit3d_psl.log`, `fit3d_pslt.log`); {'the PSL LVG fit is in the table' if ('PSL', 'lvg_free') in pstl['st2'] else 'the PSL LVG fit is running'}.
""")
    BINARY = binary_section()
    PROG = progenitor_section(sh["mdust"])
    LUM = luminosity_section()
    ISO = isotope_section()
    body = (INTRO + SUMMARY + CEN + C1A + C1B + C1C + C1D + DUST + ASYM + DISK + LINES + EJECT + SED + CAND + BINARY + PROG + LUM + ISO + SPEC + AMB + CAV)
    return page("MUBLO radial density structure", body)


# ---------------------------------------------------------------- dip-search report
def dip_report():
    surv = Table.read(os.path.join(DIP, "vetted_survivors.ecsv"))
    inj = Table.read(os.path.join(DIP, "injection_recovery.ecsv"))
    rows = [[r["obs"], "%.4f" % r["ra"], "%.4f" % r["dec"], "%.1f" % r["snr"], "%.2f" % r["radius"],
             "%.2f" % r["amp"], "%.3f" % r["p212"] if np.isfinite(r["p212"]) else "-"] for r in surv]
    irows = []
    for fr in sorted(set(inj["frac"])):
        s = inj[inj["frac"] == fr]
        irows.append(["%.2f" % fr, len(s), "%.0f%%" % (100 * np.mean(s["found"])), "%.0f%%" % (100 * np.mean(s["passed"]))])
    text = open(os.path.join(JI, "DIP_SEARCH.md")).read()
    body = "<p>Source notes (<code>DIP_SEARCH.md</code>), with the survivor and injection tables read from the data products.</p>"
    body += md(text.split("\n", 1)[1])
    body += "<h2>Figures</h2>"
    body += fig(os.path.join(DIP, "mublo_like_montage.png"), "Candidates passing the MUBLO-like cuts.")
    body += fig(os.path.join(DIP, "vetted_survivors_montage.png"),
                "Visual vetting of the survivors; six of the nine non-MUBLO survivors sit on bright-star diffraction-spike subtraction residuals.")
    body += "<h2>Survivors</h2>" + table(["field", "RA", "Dec", "S/N", "radius (&Prime;)", "amp", "p(F212N star deficit)"], rows)
    body += ("<h2>Injection-recovery</h2><p>MUBLO-profile injections; <em>found</em> = the matched filter recovers it, "
             "<em>passed</em> = it also passes the MUBLO-like cuts. The cuts were tuned on MUBLO itself, and the "
             "dip/bump asymmetry (0 of 477 mirrored bumps pass) is unexplained.</p>")
    body += table(["central depth / local bg", "N", "found", "passed cuts"], irows)
    # forced spectra of the ACES line mosaics at the three best candidates (aces_blind_search.py)
    mn = lambda t: t.replace("-", "&minus;")
    lname = {"SO32": "SO 3(2)&ndash;2(1)", "CS21": "CS 2&ndash;1"}
    frc = aces_blind()["forced"]
    frows = []
    for r in frc:
        if not r["covered"]:
            frows.append([str(r["name"]), lname[str(r["line"])], "outside the mosaic"] + ["&ndash;"] * 5)
            continue
        frows.append([str(r["name"]), lname[str(r["line"])], mn("%.1f / %.1f / %.1f" % (r["snr30"], r["snr65"], r["snr100"])), mn("%.0f" % r["v0_65"]),
                      mn("%.3f" % r["amp65_rel"]), "%.2f" % (5 * r["noise65_rel"]), "%.1f%%" % (100 * r["frac_above65"]), mn("%.1f" % r["snr65_vmublo"])])
    fso = {str(r["name"]): r for r in frc if str(r["line"]) == "SO32"}
    flim = 5 * max(fso["o064"]["noise65_rel"], fso["o116"]["noise65_rel"])
    body += "<h2>No broad SO or CS line at the two candidates inside the ACES line mosaics</h2>" + md(f"""
The blind broad-line search of the ACES SO 3(2)&ndash;2(1) and CS 2&ndash;1 mosaics (`aces_blind_search.py`; section 11h of `density_structure.html`) measured forced spectra at the three best candidates.
The filter is the one used for that search: the point-source amplitude after emission smoother than 4&Prime; is removed, correlated with Gaussian templates of &sigma;<sub>v</sub> = 30, 65 and 100 km/s.
The S/N is in units of the local scatter of the filter output, and amplitudes are relative to the MUBLO's in the same template and line.

* **o064.** The largest SO response in the 65 km/s template is S/N {fso['o064']['snr65']:.1f} at {mn('%.0f' % fso['o064']['v0_65'])} km/s. {fso['o064']['frac_above65']:.1%} of the pixels 3&ndash;60&Prime; away are at least as high, and at the MUBLO's velocity the S/N is {fso['o064']['snr65_vmublo']:.1f}.
* **o116.** The largest SO response is S/N {mn('%.1f' % fso['o116']['snr65'])}.
* **o086** lies outside both mosaics.
* **Limit.** A line with &sigma;<sub>v</sub> = 65 km/s and {flim:.2f} of the MUBLO's amplitude would stand at 5 times the local noise at o064 and o116. If either is a MUBLO analogue, its SO line is more than {1 / flim:.0f} times weaker than the MUBLO's.
""") + table(["position", "line", "S/N in the 30 / 65 / 100 km/s templates", "velocity of the largest 65 km/s response (km/s)", "amplitude / MUBLO",
                 "5 &times; local noise / MUBLO", "pixels 3&ndash;60&Prime; away at least as high", "S/N at the MUBLO's velocity"], frows)
    body += fig(os.path.join(FIG, "aces_blind_forced.png"),
                "SO 3(2)&ndash;2(1) (blue) and CS 2&ndash;1 (red) at the MUBLO and at the three best dip candidates. First and third columns: beam-weighted spectrum and the mean of a "
                "6&ndash;15&Prime; annulus (grey). Second and fourth: filtered spectrum (point-source amplitude), local channel noise (grey band) and the &sigma;<sub>v</sub> = 65 km/s "
                "template with the largest S/N. o086 has no data on source.")
    return page("JWST F480M compact-dip search for MUBLO analogs", body)


# ---------------------------------------------------------------- Roman: stars behind the MUBLO
def behind_section(rdir):
    """'Stars behind the MUBLO' section of roman.html, from roman_behind_stars.py and roman_lightcurves.py."""
    bs = json.load(open(os.path.join(rdir, "behind", "behind_stars.json")))
    su = bs["_setup"]
    names = [k for k in bs if not k.startswith("_")]
    mn = lambda t: t.replace("-", "&minus;")
    fsig = su["field_dA_sigma"]
    rows = []
    for k in names:
        r = bs[k]
        ab = r["abmag"]
        sn = r["sn"]
        f212 = "%.2f" % ab["F212N"] if sn["F212N"] >= su["sn_det"] else "&gt; %.2f" % (-2.5 * np.log10(3 * r["eflux"]["F212N"]) + 23.9)
        da = mn("%+.2f (%.0f%%)" % (r["dA"], r["dA_pct"])) if np.isfinite(r["dA"]) else "not detected below 2.2 &mu;m"
        res48 = mn("%+.2f (%.0f%%)" % (r["res48"], r["res48_pct"])) if np.isfinite(r["res48"]) else "&ndash;"
        d2 = mn("%+.1f&sigma;" % r["d212_213_sig"]) if np.isfinite(r["d212_213_sig"]) else "&ndash;"
        du = r["dust"]
        if sn["F212N"] >= su["sn_det"]:
            colr = mn("%+.2f (%.0f%%)" % (r["col_212_480"], r["col_pct"]))
        else:
            colr = "&gt; %.1f" % (-2.5 * np.log10(3 * r["eflux"]["F212N"]) + 23.9 - ab["F480M"])
        rows.append(["<b>%s</b>" % k, mn("(%+.2f, %+.2f)" % (r["e"], r["n"])), "%.2f" % r["r"], "%.0f" % r["pa"], f212,
                     "%.2f" % ab["F480M"], da, colr, res48, d2,
                     mn("%.1f &plusmn; %.1f" % (du["aks_gas_sector_T15"], du["eaks_gas_sector_T15"])),
                     mn("%.1f &plusmn; %.1f" % (du["aks_gas_spot_T15"], du["eaks_gas_spot_T15"]))])
    B, D = bs["B"], bs["D"]
    bands = su["bands"]
    rq = su["res48_q"]
    sig48 = (rq[3] - rq[1]) / 2
    # light curves (roman_lightcurves.py)
    lc = Table.read(os.path.join(rdir, "lightcurves", "roman_lc.ecsv"))
    lrows = []
    for f in sorted(set(lc["filter"])):
        s = lc[lc["filter"] == f]
        n = len(set(s["date"]))
        dates = sorted(set(s["date"]))
        b_ = s[s["star"] == "B"]
        frac = np.median(b_["err"] / b_["ref_flux"])
        mx = {k: np.max(np.abs(s[s["star"] == k]["dflux"] / s[s["star"] == k]["err"])) for k in names}
        lrows.append([f, str(n), "%s to %s" % (dates[0][:10], dates[-1][:10]), "%.0f%%" % (100 * frac),
                      " ".join("%s %.1f" % (k, v) for k, v in mx.items())])
    g = lambda q, k: bs[k]["dust"][q]
    txt = f"""
Six catalogue stars lie within 1&Prime; of the adopted centre (JWST o069 per-exposure catalogues), labelled A&ndash;F by their offsets.
A star behind the MUBLO is seen through its dust; a star in front is not.
They probe the MUBLO's extinction along individual lines of sight, and any change in it with time.

**Candidates from the JWST colours.** In the catalogue F212N &minus; F480M colour, compared with stars 2&ndash;8&Prime; away, B is redder than 96% of the field and D than 91%.
A, the compact 4.8 &mu;m source, has no F212N counterpart. C, E and F have field colours.
Read with A<sub>&lambda;</sub> &prop; &lambda;<sup>&minus;2.3</sup>, the colour of B would mean about 2 mag of extra K-band extinction.
The SEDs below test that reading, using all eight Roman filters as well.

### Photometry

* **Forced photometry at the JWST positions** in the eight Roman filters (1.2.0 coadds, all passes combined) and in JWST F212N and F480M. The MIRI F770W treasury mosaic has no data at the MUBLO.
* **Fitting.** A Gaussian PSF of the measured band FWHM is fitted within 1.5 FWHM of each star, together with every catalogue source within a further 2 FWHM (non-negative) and a background plane. In each band the catalogue is first tied to the image by the median centroid offset of bright stars; the offsets are &le; {max(max(abs(v) for v in bands[b]['tie_mas']) for b in bands):.0f} mas.
* **Aperture correction.** The Gaussian-core flux is scaled to a 0.35&Prime; aperture using field stars without a comparable neighbour (factor {bands['F129']['apcor']:.2f}&ndash;{bands['F213']['apcor']:.2f} in Roman F129&ndash;F213, {bands['JWST F212N']['apcor']:.2f} in F212N, {bands['JWST F480M']['apcor']:.2f} in F480M). Absolute magnitudes are uncertain by about 0.1&ndash;0.3 mag: star E comes out at F213 = {bs['E']['abmag']['F213']:.2f} and F146 = {bs['E']['abmag']['F146']:.2f} AB, against 17.49&ndash;17.59 and 19.41&ndash;19.52 in the Roman 1.2.0 catalogues.
* **Comparison sample.** The same fit for {su['n_field']} field stars 2&ndash;8&Prime; from the centre that are detected in both F212N and F480M.
* **Extinction relative to the field.** Each star is fitted over the bands detected at &ge; 3&sigma; from 1.29 to 2.2 &mu;m (F129&ndash;F213, F212N) as m<sub>b</sub> = m<sub>0</sub> + c<sub>b</sub> + A k(&lambda;<sub>b</sub>), with k = (&lambda;/2.15 &mu;m)<sup>&minus;{su['alpha']:.1f}</sup> and c<sub>b</sub> a colour template set iteratively from the field. &Delta;A<sub>K<sub>s</sub></sub> is the star's A minus the field median. The field spread (16&ndash;84%, &plusmn;{fsig:.2f} mag) includes intrinsic colours and patchy foreground extinction.
* **Bands not in the fit.** Almost no field star is detected at 1.06 &mu;m or shorter, so these bands carry no template and are shown only as limits. F480M is left out of the fit; its residual against the fit, with A<sub>4.8</sub>/A<sub>K<sub>s</sub></sub> = {su['k_mir']:.2f} (approx.), measures any 4.8 &mu;m excess.
* **Dust column at each star.** The B7 337 GHz continuum at its native {su['dust']['bmaj']:.2f}&Prime; &times; {su['dust']['bmin']:.2f}&Prime; beam, averaged over the sector of the ring through the star (|&Delta;r| &lt; 0.1&Prime;, |&Delta;PA| &lt; 45&deg;) and over r &lt; 0.05&Prime; at the star. It is converted to A<sub>K<sub>s</sub></sub> for optically thin dust at 15 K with the mrn6 opacity, gas-to-dust 100 and N<sub>H</sub>/A<sub>K<sub>s</sub></sub> = 3.5 &times; 10<sup>22</sup> cm<sup>&minus;2</sup> mag<sup>&minus;1</sup> (approx.). The mrn6 absorption opacity at 2.15 &mu;m would give about {g('aks_mrn6_sector_T15', 'B') / g('aks_gas_sector_T15', 'B'):.0f} times more; 10 K or 20 K changes it by a factor of about {g('aks_gas_sector_T10', 'B') / g('aks_gas_sector_T15', 'B'):.1f} or {g('aks_gas_sector_T15', 'B') / g('aks_gas_sector_T20', 'B'):.1f}.

Scripts: `roman_behind_stars.py` (photometry, SEDs, dust column), `roman_lightcurves.py` (light curves; `roman-py313` environment), `roman_l2_select.py` (per-exposure inventory).
"""
    out = md(txt)
    out += table(["star", "offset (E, N) &Prime;", "r (&Prime;)", "PA (&deg;)", "F212N (AB)", "F480M (AB)",
                  "&Delta;A<sub>K<sub>s</sub></sub>, 1.3&ndash;2.2 &mu;m (% of field lower)", "F212N &minus; F480M (% of field bluer)",
                  "4.8 &mu;m residual, mag (% of field lower)", "F212N &minus; F213 vs field", "B7 A<sub>K<sub>s</sub></sub>, ring sector",
                  "B7 A<sub>K<sub>s</sub></sub>, at the star"], rows)
    out += md(f"""
Field reference values: &Delta;A<sub>K<sub>s</sub></sub> 16&ndash;84% = &plusmn;{fsig:.2f} mag; 4.8 &mu;m residual 16&ndash;84% = {mn('%+.2f' % rq[1])} to {mn('%+.2f' % rq[3])} mag; F212N &minus; F213 = {mn('%+.2f' % su['d212_213_median'])} &plusmn; {su['d212_213_sigma']:.2f} mag (median, robust &sigma;). The B7 A<sub>K<sub>s</sub></sub> columns use 15 K and the gas-to-dust conversion; errors are from the map noise only.

### None of the six stars is redder than the field from 1.3 to 2.2 &mu;m

* **B and D.** &Delta;A<sub>K<sub>s</sub></sub> = {mn('%+.2f' % B['dA'])} and {mn('%+.2f' % D['dA'])} mag, higher than {B['dA_pct']:.0f}% and {D['dA_pct']:.0f}% of the field.
* **C, E and F.** At or below the field median.
* **Limit for B.** With a &lambda;<sup>&minus;{su['alpha']:.1f}</sup> law, extra extinction toward B is below about {B['dA'] + 2 * fsig:.1f} mag in K<sub>s</sub> (&Delta;A plus twice the field spread).
* **A.** Not detected at 2.2 &mu;m or shorter (F212N &gt; {-2.5 * np.log10(3 * bs['A']['eflux']['F212N']) + 23.9:.1f} AB), consistent with a source embedded in the MUBLO.

### B and D are bright at 4.8 &mu;m for their near-infrared SEDs

* **Size of the excess.** F480M lies {mn('%+.2f' % B['res48'])} and {mn('%+.2f' % D['res48'])} mag from the extension of their fits, against a field spread of &plusmn;{sig48:.2f}. B is below every field star and D below {100 - D['res48_pct']:.0f}% of them.
* **Direction in the colour plane.** The colour-colour panel shows B and D displaced along F212N &minus; F480M almost at fixed F146 &minus; F212N. Reddening with a &lambda;<sup>&minus;{su['alpha']:.1f}</sup> law moves stars along the arrow instead. So their red F212N &minus; F480M is not reddening of that kind, and the 2 mag reading above does not hold for that law.
* **Compact at 4.8 &mu;m.** A free-width Gaussian gives {B['f480m_width']['fwhm']:.2f}&Prime; FWHM for B and {D['f480m_width']['fwhm']:.2f}&Prime; for D. Field stars within a factor 1.6 in flux give a median of {B['f480m_width']['field_fwhm_q'][1]:.2f}&Prime; and {D['f480m_width']['field_fwhm_q'][1]:.2f}&Prime;, with 16&ndash;84% ranges of {B['f480m_width']['field_fwhm_q'][0]:.2f}&ndash;{B['f480m_width']['field_fwhm_q'][2]:.2f}&Prime; and {D['f480m_width']['field_fwhm_q'][0]:.2f}&ndash;{D['f480m_width']['field_fwhm_q'][2]:.2f}&Prime;. Both are within the field range, and the centroids lie within {max(B['f480m_width']['shift'], D['f480m_width']['shift']):.2f}&Prime; (about {round(8200 * max(B['f480m_width']['shift'], D['f480m_width']['shift']), -1):.0f} au) of the catalogue positions. So the excess is not the MUBLO's extended emission. At these fluxes the test is loose: for D, structure up to about {(D['f480m_width']['field_fwhm_q'][2]**2 - D['f480m_width']['field_fwhm_q'][1]**2)**0.5:.2f}&Prime; across is not excluded.
* **Rarity.** {100 * su['p_excess48']:.1f}% of field stars have a residual below {mn('%.1f' % su['excess'])} mag. Two or more of six random stars would show one with probability {100 * su['p_two_of_six']:.1f}%. The threshold was chosen after seeing B and D, so this probability is optimistic.

### Two readings of the 4.8 &mu;m excess

* **Intrinsic excess.** Warm circumstellar dust, as around a mass-losing giant or a young star, raises the 4.8 &mu;m flux without changing the 1.3&ndash;2.2 &mu;m colours. On this reading B and D lie either in front of or behind the MUBLO, and their position next to it is a coincidence at the level given above.
* **Grey extinction.** A star behind dust whose extinction is flat from 1.3 to 2.2 &mu;m and smaller at 4.8 &mu;m shows the same pattern. Such dust has grains grown to about a micron or larger; the millimetre spectral index of the MUBLO dust (&beta; &asymp; 1.2) also points to grown grains. The near-infrared extinction needed is the excess divided by (1 &minus; A<sub>4.8</sub>/A<sub>2.1</sub>); for an illustrative ratio of 0.5 it is about {-2 * B['res48']:.1f} mag for B and {-2 * D['res48']:.1f} mag for D.
* **What the B7 column says.** At B the ring sector gives A<sub>K<sub>s</sub></sub> &asymp; {g('aks_gas_sector_T15', 'B'):.0f} mag and the beam at the star {g('aks_gas_spot_T15', 'B'):.1f} &plusmn; {g('eaks_gas_spot_T15', 'B'):.1f}, so a few magnitudes of grey extinction at B are allowed. At D the sector gives {g('aks_gas_sector_T15', 'D'):.1f} &plusmn; {g('eaks_gas_sector_T15', 'D'):.1f} mag with the gas conversion and {g('aks_mrn6_sector_T15', 'D'):.0f} &plusmn; {g('eaks_mrn6_sector_T15', 'D'):.0f} with the mrn6 opacity ratio, so about 2 mag at D needs the higher conversion.
* **Separating the two.** The present data do not. A near-infrared spectrum would: a star behind the MUBLO should show ice absorption at 3.0 and 4.67 &mu;m from the MUBLO's cold dust, which a dusty giant in front would lack. A measured mid-infrared SED would also help, since warm dust makes the excess grow with wavelength.

### Smaller points

* **D is brighter in F212N than in F213** by {abs(D['d212_213_sig']):.1f}&sigma; more than the field offset. F212N contains H<sub>2</sub> 1&ndash;0 S(1) at 2.122 &mu;m, so this could be line emission. It could also be variability between the JWST epoch (2026-09-18) and the Roman F213 passes (2026-09-30 to 10-19).
* **Short-wavelength detections without a stellar SED.** D has a {D['sn']['F062']:.0f}&sigma; detection at 0.62 &mu;m and B one at {B['sn']['F062']:.0f}&sigma;, with nothing at 0.87 or 1.06 &mu;m. A star does not produce that pattern, so these are treated as artefacts. They are not used in the fits.
* **B and C** are 0.33&Prime; apart, 1.7 times the Roman FWHM, and are fitted together at fixed positions.
""")
    out += fig(os.path.join(FIG, "MUBLO_behind_stars_stamps.png"),
               "The six stars in Roman F129, F146, F213, JWST F212N and F480M, stretched on the local background (grey) with half of it black. "
               "Cyan: B7 337 GHz continuum at 3, 10, 30 and 100&sigma;. Magenta: B and D, the two stars with a 4.8 &mu;m excess.")
    out += fig(os.path.join(FIG, "MUBLO_behind_stars_sed.png"),
               "SEDs (AB) of A&ndash;F. Filled points are in the 1.3&ndash;2.2 &mu;m fit, open points are not, triangles are 3&sigma; limits. "
               "Grey: the field template reddened over the field's 16&ndash;84% range of extinction, anchored at 2.12 &mu;m. Red: the fit; dotted: its extension to 4.8 &mu;m. "
               "F212N and F213 differ by the template offset (narrow against broad band and their aperture corrections). "
               "Right: F146 &minus; F212N against F212N &minus; F480M with the &lambda;<sup>&minus;2.3</sup> reddening vector, and &Delta;A<sub>K<sub>s</sub></sub> of the six stars against the field.")
    out += md(f"""
### Light curves show no variability over three weeks

* **Data.** The 1.2.0 coadds are one pass each, all on one pixel grid. Filters with two or more passes give short light curves: F146 has ten passes within 5 hours on the night of 2026-09-29; F213 has four from 2026-09-30 to 10-19, and F062 and F184 three each from 2026-10-07 to 10-20.
* **Method** (`roman_lightcurves.py`). Each pass minus the median of the passes, with a scale per pass from comparison stars 1.5&ndash;8&Prime; away; aperture r = 0.11&Prime; at the six positions. The error combines the background scatter with the scatter of comparison stars of similar brightness.
* **Result.** No star varies significantly. The table gives the largest |&Delta;f/&sigma;| of each star in each filter. The one excursion above 4&sigma; is F in F062, a band in which none of the six is detected; it is not counted.
* **What a change would mean.** At a transverse speed of 100 km s<sup>&minus;1</sup> (illustrative) the MUBLO moves about 1.2 au across a background star in three weeks, so a change over this span would point to the star itself or to au-scale structure in front of it.
* **Per-exposure data.** The 60 romancal 1.2.0 L2 exposures that contain all six stars (`roman_l2_select.py`; inventory in `work/roman/lightcurves/l2_exposures.ecsv`) cover the same four nights. Per-exposure photometry was left for a later epoch (decision of 2026-12-10).
""")
    out += table(["filter", "passes", "dates", "median error of B per pass", "max |&Delta;f/&sigma;| per star"], lrows)
    out += fig(os.path.join(FIG, "MUBLO_roman_lightcurves.png"),
               "Aperture flux of (pass &minus; scaled median of passes) at the six stars, per filter, in &mu;Jy. Points are offset in time by star for clarity.")
    return out


# ---------------------------------------------------------------- Roman report
def roman_report():
    rdir = os.path.join(config.WORKROOT, "roman")
    ext = json.load(open(os.path.join(rdir, "roman_extinction.json")))
    con = json.load(open(os.path.join(rdir, "roman_contrast.json")))
    mod, setup = ext["_model"], ext["_setup"]
    bands = [b for b in ext if not b.startswith("_")]
    mn = lambda t: t.replace("-", "&minus;")
    rows = []
    for b in bands:
        r = ext[b]
        rows.append([b, "%.2f" % r["lam"], "%.3f" % r["fwhm"], "%.2f" % r["native"], "<b>%.2f</b>" % r["common"], "%.2f" % r["hole"],
                     "%.2f (%.2f&ndash;%.2f)" % (r["null_median"], r["null_16"], r["null_84"]), "%.3f" % r["p_null"],
                     mn("%.2f at (%+.2f, %+.2f)" % (r["deepest"], r["deepest_e"], r["deepest_n"])),
                     "%.2f (%.2f&ndash;%.2f)" % (r["deepest_null_median"], r["deepest_null_16"], r["deepest_null_84"]),
                     "&lt; 1/%d" % r["n_null"] if r["deepest_p_null"] == 0 else "%.3f" % r["deepest_p_null"]])
    plateau = [b for b in bands if 1.4 < ext[b]["lam"] and b != "JWST F212N"]
    wts = np.array([((ext[b]["null_84"] - ext[b]["null_16"]) / 2) ** -2 for b in plateau])
    vals = np.array([ext[b]["common"] for b in plateau])
    pmean = float((wts * vals).sum() / wts.sum())
    perr = float(wts.sum() ** -0.5)
    chi_flat = float((wts * (vals - pmean) ** 2).sum())
    rplat = [ext[b]["common"] for b in plateau if not b.startswith("JWST")]
    # an optically thin screen with no light in front, matched to the 4.8 um ratio and scaled with
    # A_lambda ~ lambda^-2.3, predicts this ratio at 1.46 um
    tau48 = -np.log(ext["JWST F480M"]["common"])
    thin146 = float(np.exp(-tau48 * (ext["JWST F480M"]["lam"] / ext["F146"]["lam"]) ** 2.3))
    crow = [[f, str(len(c["coadds"])), "/".join(c["versions"]), "%.3f" % c["background"], "%.3f" % c["patch"], "%.2f" % c["ratio"]]
            for f, c in con.items()]
    alts = mod["alternatives"]
    body = md(f"""
Roman WFI program 1054 (Galactic Center survey, released 2026-12-07) covers the MUBLO in all eight imaging filters.
This page uses the level 3 coadds of sky tile 267m27x51y30 in calibration software 1.2.0; the MUBLO lies 24&Prime; inside the eastern edge of the tile.
Visits were taken between 2026-09-29 and October; the 2026-09-15 visits are trailed by several arcsec and left out.
JWST F212N and F480M are from 2026-09-18.
Stars cross-matched between Roman F213/F158 and JWST F212N agree to within about 10 mas, so the two can be overlaid without re-registration.

Scripts: `roman_cutouts.py` (cutouts from the ASDF coadds; runs in the `roman-py313` environment), `roman_extinction.py` (shadow depth in every band), `roman_multicolor.py` (composites), `roman_behind_stars.py` and `roman_lightcurves.py` (the stars projected on the MUBLO).

## The shadow appears between 1.06 and 1.29 &mu;m and has the same depth from 1.46 to 4.8 &mu;m

Method, as in `jwst_extinction.py`: the diffuse surface brightness inside r &lt; {setup['r_in']:.2f}&Prime; of the adopted centre against an annulus {setup['r_out'][0]:.1f}&ndash;{setup['r_out'][1]:.1f}&Prime; out, sigma-clipped means with compact sources masked.
Every band is first smoothed to a {setup['fwhm']:.2f}&Prime; Gaussian PSF and resampled onto one {setup['pix']:.2f}&Prime; grid, so the star mask, aperture and annulus are the same in all ten bands.
The null distribution comes from the same aperture placed at 400 random positions in a 13&Prime; box, at least 3&Prime; from the MUBLO. Two statistics are given:

* **Fixed aperture on the adopted centre.** This is the estimator used for the depth.
* **Deepest aperture within 0.5&Prime; of the centre.** This statistic includes the look-elsewhere effect, but it is biased low: at random positions its median is about 0.8 against about 1.03 for the fixed aperture. It is used only for significance.

The results:

* **No shadow at 1.06 &mu;m and shorter.** At 0.62, 0.87 and 1.06 &mu;m the ratio is within 0.02 of unity.
* **Onset at 1.29 &mu;m.** The ratio there is {ext['F129']['common']:.2f}.
* **Plateau from 1.46 to 4.8 &mu;m.** The ratio is {min(rplat):.2f}&ndash;{max(rplat):.2f} in the four Roman filters and {ext['JWST F480M']['common']:.2f} in F480M. The weighted mean over the five bands from 1.46 to 4.8 &mu;m is {pmean:.2f} &plusmn; {perr:.2f}, and the scatter about it gives &chi;<sup>2</sup> = {chi_flat:.1f} for {len(plateau) - 1} degrees of freedom. The errors are the spread of the random-position null, which comes from stellar crowding and is partly correlated between bands. A &chi;<sup>2</sup> this small says the bands agree within that spread; it does not show that the depth is constant to &plusmn;{perr:.2f}.
* **Significance.** From 1.46 &mu;m upward, the deepest aperture at the MUBLO is lower than at all 400 random positions.
* **Roman and JWST agree at 2.1 &mu;m.** At the same resolution JWST F212N gives {ext['JWST F212N']['common']:.2f} and Roman F213 gives {ext['F213']['common']:.2f}.

A flat depth over a factor of three in wavelength is what an opaque screen produces. Its ratio is the fraction of the diffuse light that originates in front of it, and does not follow e<sup>&minus;&tau;</sup>.
For comparison, consider a screen with no light in front, made thin enough to give the 4.8 &mu;m ratio, with A<sub>&lambda;</sub> &prop; &lambda;<sup>&minus;2.3</sup>. It would leave {thin146:.3f} at 1.46 &mu;m, against the measured {ext['F146']['common']:.2f}.
This agrees with the millimetre column, which makes the MUBLO opaque at every one of these wavelengths.

At 4.8 &mu;m the compact source near the adopted centre adds light to the aperture.
With the aperture on the JWST hole, 0.20&Prime; west, the ratio is {ext['JWST F480M']['hole']:.2f}, against {ext['JWST F480M']['common']:.2f} on the adopted centre.

### Where the diffuse light comes from

The rise back to unity below 1.3 &mu;m says that at those wavelengths essentially all the diffuse light at this position comes from in front of the MUBLO.
Light from behind it, and from the Galactic centre stellar population in general, is suppressed there by the foreground extinction (A<sub>K<sub>s</sub></sub> &asymp; 2.4 mag, approx.).

To describe the curve, fix A<sub>&lambda;</sub> &prop; &lambda;<sup>&minus;{mod['alpha']:.1f}</sup> and fit the ratio as f = 1/(1 + g&middot;10<sup>&minus;0.4 A<sub>extra</sub>(&lambda;)</sup>). Here g is the intrinsic ratio of the diffuse light behind the MUBLO to that in front, and A<sub>extra</sub> is the extinction between the two.
The fit gives g = {mod['g']:.2f} ({mod['g_68'][0]:.2f}&ndash;{mod['g_68'][1]:.2f}) and A<sub>K<sub>s</sub>,extra</sub> = {mod['a_ks_extra']:.2f} ({mod['a_ks_extra_68'][0]:.2f}&ndash;{mod['a_ks_extra_68'][1]:.2f}) mag, with &chi;<sup>2</sup> = {mod['chi2']:.1f} for {mod['npts']} points.
For &alpha; = 1.8 to 3.0, A<sub>K<sub>s</sub>,extra</sub> runs from {alts['1.8']['a_ks_extra']:.2f} to {alts['3.0']['a_ks_extra']:.2f} mag and g from {alts['1.8']['g']:.2f} to {alts['3.0']['g']:.2f}.

The model has two populations. It places the onset where the light from behind becomes visible through the extra extinction.
A third component would fit as well: Galactic disk light in front of the Galactic centre, with less extinction than the nuclear stars.
The plateau itself needs no model: about {pmean:.0%} of the diffuse light reaching us at 1.5&ndash;4.8 &mu;m at this position comes from in front of the MUBLO, including any disk light.
If disk light is minor at these wavelengths, the light from behind is comparable to that in front (g &asymp; 1 within a factor of about two). That would place the MUBLO within the stellar distribution of the nuclear disk rather than near its front.
""")
    body += table(["band", "&lambda; (&mu;m)", "native FWHM (&Prime;)", "on/off, native", "on/off, 0.22&Prime;", "on/off at JWST hole",
                   "random positions: median (16&ndash;84%)", "P(random &le; MUBLO)", "deepest within 0.5&Prime; at (E, N)",
                   "deepest at random positions", "P(random &le; MUBLO)"], rows)
    body += fig(os.path.join(FIG, "MUBLO_roman_extinction.png"),
                "Left: on/off ratio against wavelength, all bands at %.2f&Prime;. Filled: aperture on the adopted centre; open: deepest aperture within 0.5&Prime; (biased low); "
                "grey bars: the fixed aperture at 400 random positions (16&ndash;84%%); green: the opaque-screen model with &alpha; = %.1f. "
                "Right: radial profiles, stars included, normalised to the annulus. The F480M spike inside 0.1&Prime; is the compact 4.8 &mu;m source." % (setup["fwhm"], mod["alpha"]))
    body += "<h2>Raw contrast per filter</h2>" + md(
        "Median within 0.35&Prime; of the JWST hole against the 40th percentile at 1.2&ndash;4&Prime;, at native resolution and without a star mask (`roman_cutouts.py`). "
        "This is the stretch reference for the images; the table above is the measurement.") + table(
        ["filter", "coadds", "software", "background (MJy/sr)", "patch (MJy/sr)", "ratio"], crow)
    body += fig(os.path.join(FIG, "MUBLO_roman_filters.png"),
                "The eight Roman filters at 6&Prime; and 2&Prime; half-width. Every panel is stretched on the local background: background mid-grey, patch dark. Cyan circle: r = 1&Prime;.")
    body += "<h2>Multicolour composites</h2>" + md(f"""
Every channel is smoothed to the coarsest PSF of its composite and divided by its local background. One fractional scale is then used for all channels: background grey, half the background black.
So a colour means the same fractional contrast in every composite.
A composite whose blue channel lies at or below 1.06 &mu;m shows the MUBLO as a blue hole; the 0.62/0.87/1.06 &mu;m composite shows nothing at the position and is the control.
An ALMA channel is emission and is scaled differently: one at zero flux, three at its peak within 3&Prime;.

Caveats:

* **Gaussian PSF matching.** The Roman PSF has broader wings than a Gaussian, and the saturated star 2.5&Prime; south-west has a large halo in Roman. So at the same nominal resolution the Roman shadow looks displaced and elongated towards the north-east compared with JWST.
* **Earlier test.** Blurring F212N with a fitted Roman F213 kernel reproduced the F213 dip centroid (+0.29, +0.15)&Prime; to within its scatter. The north-east elongation in the Roman composites is therefore not read as structure.
* **Dust emission.** The 337 GHz 5&sigma; contour also extends about 0.5&Prime; north-east. That extension is in the ALMA data and is independent of the Roman PSF.
""")
    body += fig(os.path.join(FIG, "MUBLO_roman_multicolor.png"),
                "Seven composites at 10&Prime; and 2.5&Prime; half-width. Dashed circles: r = 1&Prime; and 0.3&Prime; about the JWST hole. Saturated star cores are white.")
    body += fig(os.path.join(FIG, "MUBLO_roman_alma_contours.png"),
                "ALMA 337 GHz continuum (5, 10, 20, 40, 80&sigma;) and SO 3(2)&ndash;2(1) moment 0 (30&ndash;90% of peak) on the Roman 2.1/1.5/1.1 &mu;m composite.")
    body += fig(os.path.join(FIG, "MUBLO_roman_wide.png"),
                "Roman 2.1/1.5/1.1 &mu;m over the tile out to 60&Prime; west; the tile ends 24&Prime; east of the MUBLO. "
                "The dark lane at about (+18, +20)&Prime; is dark at 1.06 and 1.46 &mu;m but not at 2.1 &mu;m, a different colour from the MUBLO.")
    body += "<h2>Stars behind the MUBLO</h2>" + behind_section(rdir)
    body += "<h2>Not done yet</h2>" + md("""
* **Near-infrared spectra of B and D** to tell grey extinction from an intrinsic 4.8 &mu;m excess (ice absorption at 3.0 and 4.67 &mu;m would place a star behind the MUBLO).
* **Compact-source limits in the Roman filters for `central_source_sed.py`.** F212N already gives the deepest near-infrared limit at higher resolution. The Roman bands lie at shorter wavelengths with more extinction, so their limits are expected to add little.
* **Star counts and a colour-magnitude diagram on and off the MUBLO.** These would use the 1.2.0 source catalogues (`*_cat.parquet`), as `jwst_cmd_onoff.py` does.
* **A hole centroid from star-subtracted Roman maps.** This is the `jwst_centroid.py` recipe. It needs Roman PSF photometry of the whole field; `roman_behind_stars.py` fits only selected stars with a Gaussian PSF.
""")
    return page("Roman WFI at the MUBLO: images, shadow depth and the stars projected on it", body)


# ---------------------------------------------------------------- movie report
def movie_report():
    text = open(os.path.join(config.ROOT, "historic_movie", "README.md")).read()
    body = md(text.split("\n", 1)[1])
    body += fig(os.path.join(MOVIE, "historic_montage.png"), "All epochs, 10&Prime; box, north up.")
    body += fig(os.path.join(MOVIE, "mublo_historic_movie.gif"), "Historic movie, 21 frames (1 s each), 1998&ndash;2026.")
    body += fig(os.path.join(MOVIE, "mublo_vvv_movie.gif"), "VVV/VVVX year-stack movie, 2010&ndash;2022.")
    return page("MUBLO historic imaging movie", body)


# ---------------------------------------------------------------- review
SHARED = {}          # numbers computed by density_report() and reused by review_report()


def review_report():
    """Review of the two Overleaf projects: what is best supported, who it matters to, and what the next steps gave."""
    if not SHARED:
        density_report()
    sh, SPN, FSN, fz, RS, vel = (SHARED[k] for k in ("sh", "SPN", "FSN", "fz", "RS", "vel"))
    cb, amb, old, cds = SPN["cb"], SPN["amb"], SPN["old"], SPN["cds"]
    GCR, BL = RS["gc"], RS["blind"]
    r2 = lambda x: "%d" % float("%.2g" % x)
    hcn_x = ("at least %.0f times below the ratio in the surrounding cloud (%.1f from H13CN; the contrast is a few times smaller if the ambient CS line is optically thick)" % (amb["HCN"] / cb["HCN"]["ratio_CS_ul3_thin"], amb["HCN"])
             if "HCN" in amb else "well below the ratio in the surrounding cloud")
    so_x = "about %.0f times above it" % (SPN["so_cs"] / amb["SO"]) if "SO" in amb else "well above it"
    with open(os.path.join(config.WORKROOT, "co_wing_pairs", "cs21_contsub.pkl"), "rb") as fh:
        csd = pickle.load(fh)          # co_wing_pairs.py --cs-contsub: CS 2-1 pairs, pipeline vs symmetric uv continuum fit
    cs_dmax = max(abs(csd["sym"]["spec"][w]["r<0.3"][k] - csd["pipe"]["spec"][w]["r<0.3"][k])
                  for w in csd["pipe"]["spec"] for k in ("Ip", "Im"))
    cs_r = ["%.2f &plusmn; %.2f" % (csd["sym"]["spec"][w]["r<0.3"]["ratio"], csd["sym"]["spec"][w]["r<0.3"]["e_ratio"])
            for w in ((100.0, 110.0), (110.0, 120.0))]
    # co_clean_compare.py: wing metrics of the `_w12` and `_w12msbm` cubes; co_emission_*.py on `_w12msbm` (work/co/, the
    # default since 2026-11-24) and on `_w12` (work/co/w12_automask/, CO_EMISSION_CUBES=auto)
    ccm = json.load(open(os.path.join(config.WORKROOT, "co_clean_methods", "compare.json")))
    co_w = {k: ccm[k]["red"] for k in ("w12", "w12msbm")}
    co_dil = [json.load(open(os.path.join(config.WORKROOT, "co", d, "thickthin.json")))["dilution_wing_55_70"] for d in ("w12_automask", "")]
    co_cen = [json.load(open(os.path.join(config.WORKROOT, "co", d, "centroid_summary.json")))["matched"]["W20"]["subbins"]
              for d in ("w12_automask", "")]
    co_dcen = max(abs(co_cen[1][b][k] - co_cen[0][b][k]) for b in co_cen[0] for k in ("cE", "cN"))
    co_mom = [Table.read(os.path.join(config.WORKROOT, "co", d, "moments_summary.ecsv")) for d in ("w12_automask", "")]
    co_dmom = max(abs(r1["mom0_ellipse_mean"] / r0["mom0_ellipse_mean"] - 1) for r0, r1 in zip(*co_mom) if r0["res"] == "matched")
    isl = json.load(open(os.path.join(config.WORKROOT, "co_clean_methods", "inject", "islands.json")))
    co_cr = isl["truth"]["contrast"] / isl["dirty_eps"]["contrast"]      # true / dirty contrast in the injection test
    body = md(f"""
This page reviews the results in the two Overleaf projects as they stood on 22 November 2026: the paper-2 project (`main.tex` and the four `claude_*.tex` reports) and the paper-1 project
(the published paper, arXiv:2404.07808, with the ALMA Cycle 11&ndash;13, DDT and JWST Cycle 4&ndash;6 proposals and the reviewer feedback). The paper-1 project was read only. None of its files was changed; one file, `claude_JWSTcy6_revised.tex`, was added to it later (see the decisions at the end of this page).
It answers three questions: which conclusions are best supported, which are of most interest and to whom, and what can still be done with the data in hand. The eight steps proposed in answer to the third were then carried out
as far as the data and the queue allowed, and their outcomes are given here. The numbers are read from the same products as `density_structure.html` and `co_analysis.html`, where the analysis is described in full.

## The documents disagreed on mass and hydrogen content

| document | gas mass | hydrogen |
|---|---|---|
| paper 1, and paper-2 `main.tex` before this review | 20&ndash;55 M<sub>&odot;</sub> (dust mass &times; 100) | deficiency "permitted, not required" |
| JWST Cycle 6 proposal (paper-1 project) | 0.07&ndash;7 M<sub>&odot;</sub> | "extremely poor in hydrogen"; a WD + WD merger "most likely" |
| density and CO reports | 0.3&ndash;3 M<sub>&odot;</sub> (dust mass &times; 1&ndash;10) | hydrogen-poor origins leave remnants of 10<sup>2</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub>, above the &le; 10 L<sub>&odot;</sub> bound |

* **The continuum measures the dust mass.** The paper uses &kappa;<sub>230</sub> = 1.14 cm<sup>2</sup> per gram of dust and finds 0.2&ndash;0.55 M<sub>&odot;</sub> of dust for 30&ndash;14.7 K.
  The density report uses the Ossenkopf &amp; Henning coagulated-grain opacity (&kappa;<sub>337</sub> = 3.24 cm<sup>2</sup>/g) and finds {sh['mdust']:.2f} M<sub>&odot;</sub> at 15 K. At a fixed temperature the two differ by a factor 1.87, which is the opacity. Neither opacity is measured for this dust.
* **The gas mass is the dust mass times an assumed ratio.** A ratio of 100 gives the paper's 20&ndash;55 M<sub>&odot;</sub>. Ratios of 1&ndash;10 give 0.2&ndash;5.5 M<sub>&odot;</sub> with the paper's opacity and 0.3&ndash;3 M<sub>&odot;</sub> with the report's.
* **The ratio of 1&ndash;10 is a prior.** It is what dust condensed from metal-enriched ejecta would give. The line fits do not measure it: in LTE the ratio is degenerate with the molecular abundances, and clumped non-LTE models fit equally well.
  The CO-based masses are lower limits because the 12CO wing is optically thick and because CO can freeze onto the grains (below). If the gas is an ordinary hydrogen-rich stellar envelope, the ratio is of order 100 and the mass moves toward the paper's value.
* **What was changed.** The two passages of `main.tex` that gave "20&ndash;55 M<sub>&odot;</sub> of gas" now give the dust mass first and then the gas mass for both ratios, and say that the continuum does not distinguish them. No other text in `main.tex` was changed in that round; a later round added a paragraph on the limits table and reworded one sentence of the discussion (see the decisions at the end of this page).
* **The JWST Cycle 6 proposal.** It is in the paper-1 project. Three of its statements are not supported by the later analysis: a WD + WD merger remnant should still radiate 10<sup>3</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> (approx.) against the &le; 10 L<sub>&odot;</sub> bound;
  the sulphur chemistry points to oxygen-rich gas, not the carbon-rich gas of R CrB-type ejecta; and "extremely poor in hydrogen" is the more likely reading of the HCN limits but is not established, because gas of normal hydrogen content with its nitrogen in N<sub>2</sub> would give the same limits. The proposal itself is unchanged; a reworded copy, `claude_JWSTcy6_revised.tex`, was added beside it (see the decisions at the end of this page).

## Best-supported conclusions

1. **Morphology.** A compact source and a one-sided partial shell (arc at 0.33&Prime;, about 2700 au, PA 60&ndash;78&deg;). The asymmetry is the same in Bands 3, 7 and 9, so it is in column density, not temperature. The profile is edge-brightened: the plateau ratio is 1.05&ndash;1.07 against 0.83 for a filled sphere with a core.
2. **Cold and faint.** The bulk dust is at 13&ndash;15 K and the compact source at 16&ndash;20 K. The dust radiates about 10&ndash;20 L<sub>&odot;</sub> in total; the central source is bounded at &le; 10 L<sub>&odot;</sub> (working range about 1&ndash;8). The absorption-corrected X-ray luminosity is below 1.6 &times; 10<sup>34</sup> erg/s.
3. **Location.** The object lies behind the near 3 kpc arm (more than 5 kpc away) and in front of CMZ gas at +60 to +92 km/s. This rests on the foreground CO screens having &tau;(CO 3&ndash;2) of about 2 or more.
4. **Ejected, not swept up.** Sweeping up a mass equal to the ejecta would need {sci(mean_density()['need']['gas-to-dust 1']['n'])}&ndash;{sci(mean_density()['need']['gas-to-dust 10']['n'])} cm<sup>&minus;3</sup> (gas-to-dust 1&ndash;10), {sci0(mean_density()['need']['gas-to-dust 1']['n'] / mean_density()['n'])}&ndash;{sci0(mean_density()['need']['gas-to-dust 10']['n'] / mean_density()['n'])} times the mean density of the surrounding gas. The expansion age R/V is 140&ndash;310 yr over the lines and radii used. A constant-speed shell predicts a double-peaked line, which is not seen.
5. **Chemistry, stated relative to the surrounding cloud.** HCN/CS is {hcn_x}, and SO/CS is {so_x}. Both ratios are measured with the same conversion in the source and in the cloud. 34SO is detected (S/N 13), giving 32S/34S &asymp; 12&ndash;17, and 12CO is optically thick within about 1&Prime;.

## Less secure conclusions, and what this round changed

* **Gas mass.** It depends on the gas-to-dust ratio and on X(CO). CO freeze-out is now treated and makes the CO-based masses lower limits (below).
* **Velocity law.** The ring profiles and the 3D sector spectra used to prefer different laws. Homologous expansion now fits both, but it is not separated from a steep outward fall by the ring data alone (below).
* **Hydrogen deficiency.** Every tight limit is on a molecule that contains both hydrogen and nitrogen, and the matched-filter search did not change that. A nitrogen deficit is not the alternative. Hydrogen-rich gas with its nitrogen in N<sub>2</sub> is, and the argument against it is an analogy with oxygen-rich stellar envelopes (below).
* **Carbon-to-oxygen ratio.** SO/CS = {SPN['so_cs']:.1f} with SO<sub>2</sub> detected suggests oxygen-rich gas. It is not a measurement of C/O.
* **OCS.** A candidate at {SPN['ocs_snr']:.1f}&sigma; (CS template) to {SPN['ocs_snr_so']:.1f}&sigma; (SO template) from two lines of the same data. It is not a secure detection.
* **Event rates.** They rest on one object. The blind search (below) finds no second one and measures a completeness of {BL['c1'][65]:.2f} at the MUBLO's line flux, so the count is not limited by the search. The Poisson range of one object, the stellar mass in the field and the visibility time remain the main uncertainties.
* **Analogue count.** The "order ten" JWST extinction-dip analogues come from cuts tuned on the MUBLO itself. Two of the three best candidates lie inside the ACES line mosaics and neither has a broad SO or CS line (below).
* **Disk exclusion.** The mass budget rules out only a self-gravitating disk. A dark central mass is disfavoured on other grounds: the SO wing offset is 3&sigma; from the Keplerian direction (one line), and no X-ray source is seen.

## Who would find which result interesting

The names are suggestions from the literature. None comes from the project documents except the four acknowledged in paper 1 (McGuire, Izquierdo, Kastner, Aydi).

| result | community | people (suggestions) |
|---|---|---|
| 0.3&ndash;3 M<sub>&odot;</sub> at about 100 km/s around a remnant of &le; 10 L<sub>&odot;</sub> after about 200 yr; no merger variant matches luminosity, composition and ejecta mass together | red novae, common-envelope evolution | Kami&#324;ski, Tylenda, Pejcha, MacLeod, Ivanova, Blagorodnova, Soker |
| a WD + WD merger remnant should still be at 10<sup>3</sup>&ndash;10<sup>4</sup> L<sub>&odot;</sub> (approx.) | R CrB stars, double-degenerate mergers | Clayton, Karambelkar, Kasliwal, Schwab, Shen |
| about {sh['mdust']:.1f} M<sub>&odot;</sub> of 15 K dust from one event; the known red-nova remnants hold {RS['dust_x'][0]:.0f} to {sci(RS['dust_x'][1], 0)} times less | dust formation in transients | Matsuura, Sarangi, R. Lau |
| gas dominated by SO and SO<sub>2</sub>, poor in HCN and SiO | circumstellar chemistry | Danilovich, Decin, Ag&uacute;ndez, Cernicharo |
| a slow, massive, cold shell around a dark remnant | failed supernovae, black-hole formation | Kochanek, Neustadt, Fern&aacute;ndez, Quataert |
| a rate of {RS['rg_yng'][0]:.2f}&ndash;{RS['rg_old'][1]:.1f} per year in the Galaxy; extinction-dip analogues; globular-cluster dust holes | transients in dense stellar systems, nuclear star cluster | K. De, Kremer, S. Rose, Naoz, Sch&ouml;del, Nogueras-Lara |
| broad lines without a massive dark object; the only compact source this broad in the ACES SO mosaic | CMZ compact clouds and intermediate-mass black-hole candidates | Oka, Takekawa, the ACES collaboration |

The JWST Cycle 5 reviewers rated the intermediate-mass black hole angle highest. The present evidence points away from it, so a proposal now has to rest on the unexplained ejection itself.

## Outcome of the next steps

### Mass and hydrogen statements reconciled in `main.tex` (step 1)

Done as described in the first section. The paper now gives the dust mass and both gas-mass conversions.

### No usable line of CN, PN, NS or NO is covered, so hydrogen-poor gas and nitrogen held in N<sub>2</sub> are not separated (step 2)

The question was whether any nitrogen-bearing molecule without hydrogen is covered by the Band 3, 7 and 9 windows. If one were detected at a normal abundance, hydrogen would be what the HCN lacks. If it were absent as well, the nitrogen would be either in N<sub>2</sub> or destroyed by helium burning, and the second case is hydrogen-poor too.
""") + SPN["ctab"] + md(f"""
* **Coverage.** CN and PN have no line in any window. NS J=15/2&ndash;13/2 is covered, but lies 24 km/s from 12CO 3&ndash;2, inside a line 300 km/s wide. NO is covered only in a line with E<sub>u</sub> = 116 K, which holds 3 &times; 10<sup>&minus;5</sup> of the population at 11 K.
  The usable lines are C<sub>3</sub>N N=10&ndash;9 and SiN N=2&ndash;1; N<sub>2</sub>O 4&ndash;3 is too weak to constrain anything.
* **Search.** The 3D matched filter of the isotopologue analysis was run on {SPN['nlines']} lines of {SPN['nspecies']} species, with CS 2&ndash;1 and SO 3(2)&ndash;2(1) as templates. The quoted uncertainty is the largest of three estimates: thermal noise, a null from velocity-shifted spectra, and a null from about {SPN['n_off']:.0f} independent positions in the surrounding field.
* **No secure new detection.** HCN and SiO are 2&sigma; against the field scatter. OCS is the candidate described above. The limits are {SPN['tight'][0]:.1f}&ndash;{SPN['tight'][1]:.1f} times deeper than the per-pixel limits of the paper table for {SPN['ntight']} species.
* **Nitrogen without hydrogen.** C<sub>3</sub>N/CS &lt; {cb['C3N']['ratio_CS_ul3_tau']:.2f}&ndash;{cb['C3N']['ratio_CS_ul3_thin']:.2f} and SiN/CS &lt; {cb['SiN']['ratio_CS_ul3_tau']:.3f}&ndash;{cb['SiN']['ratio_CS_ul3_thin']:.3f}. C<sub>3</sub>N is a carbon-chain radical, expected only in carbon-rich gas, and SiN has no reference abundance while SiO is undetected. Neither is a test of the nitrogen content.
* **Hydrogen without nitrogen.** The covered species are molecular ions (H13CO+, HCS+, HOCO+) and carbon chains (CCH, C<sub>4</sub>H, CH<sub>3</sub>CCH). Ions are expected to be rare at the mean density of {sci(SPN['nmean'][0], 0)}&ndash;{sci(SPN['nmean'][1], 0)} cm<sup>&minus;3</sup> (as H<sub>2</sub>) whatever the hydrogen content, and carbon chains are not expected in oxygen-rich gas.
* **A deficit of nitrogen alone is not expected.** Hydrogen burning makes nitrogen. The only process that destroys it is helium burning, which acts on gas that has already lost its hydrogen, and neither dust nor ice takes nitrogen selectively. Nitrogen-poor gas would therefore be hydrogen-poor as well.
* **Result.** What is established is the HCN deficit: HCN/CS is at least {SPN['amb']['HCN'] / cb['HCN']['ratio_CS_ul3_thin']:.0f} times below the cloud and, at &lt; {SPN['hcn']['tau']:.3f}, about {rsig(SPN['hcn']['survey'])} times or more below oxygen-rich stellar envelopes of normal composition (IK Tau, VY CMa and survey medians; approx.).
  Two readings remain: hydrogen-poor gas, or gas of normal hydrogen content whose nitrogen is in N<sub>2</sub> and that formed no HCN. The envelope comparison favours the first by analogy. It is not a measurement of hydrogen, and HCN in those envelopes comes from shocks and photochemistry that are not modelled here. (Density report, section 13.)

### The sulphur chemistry indicates oxygen-rich gas (step 3)

* SO/CS = {SPN['so_cs']:.1f}, SO<sub>2</sub> is detected and no carbon chain is. In carbon-rich gas CS dominates the sulphur and SO is rare; in oxygen-rich gas the reverse holds.
* This argues against carbon-rich ejecta of the R CrB type. It is suggestive and not a C/O measurement: SO/CS also rises with time and with shock or cosmic-ray processing in ordinary clouds, SiO (the usual marker of oxygen-rich outflows) is absent, and freeze-out could change the gas-phase ratio. (Density report, section 13e.)

### A blind search of the ACES SO cube finds no second MUBLO down to about a third of its line flux (step 4)

* **Search.** `aces_blind_search.py` filtered the ACES SO 3(2)&ndash;2(1) mosaic ({BL['area']:.3f} deg&sup2;) for compact sources with broad lines, using Gaussian templates of &sigma;<sub>v</sub> = 30, 65 and 100 km/s, and measured CS 2&ndash;1 at the same positions.
  Negative peaks give the null sample and {BL['ninj']:,} injected sources give the completeness. The S/N is relative to the local scatter of the filter output, not to thermal noise.
* **The MUBLO is recovered** at S/N {BL['snr']:.0f} with &sigma;<sub>v</sub> = {BL['sigma']:.0f} km/s. Of {BL['npos']} positive peaks with S/N &ge; 8 it is the only one with &sigma;<sub>v</sub> above {BL['nxt']:.0f} km/s; the median is {BL['med']:.0f} km/s.
* **{BL['nsel'] - 1} other peaks meet all cuts** with the width cut at 20 km/s, and {'none' if BL['nsel25'] == 1 else BL['nsel25'] - 1} with it at 25 km/s. One is a blend of narrow components in the Stone cloud, with the line mix of cloud gas. The other is an OH/IR star whose SiO 2&ndash;1 line is {BL['sio5']:.0f} times its SO line.
  The width cut was lowered from 25 to 20 km/s after the first candidate list had been seen. {'None' if BL['nneg_sel'] == 0 else BL['nneg_sel']} of the {BL['nneg']} negative peaks with S/N &ge; 8 meets all cuts.
* **Completeness.** A point source with the MUBLO's line flux and |v<sub>0</sub>| &le; 150 km/s is recovered in {min(BL['c1'].values()):.1%}&ndash;{max(BL['c1'].values()):.1%} of the injections for &sigma;<sub>v</sub> = 30&ndash;100 km/s. 90% completeness is reached at {min(BL['f90'].values()):.2f}&ndash;{max(BL['f90'].values()):.2f} of its flux.
  Broad lines centred beyond &plusmn;150 km/s are lost at the band edge: for velocities uniform over &plusmn;250 km/s the completeness at the MUBLO's flux is {BL['c1_all']:.2f} for &sigma;<sub>v</sub> = 65 km/s.
* **Event rates.** The count of one stands and is not limited by the search, so the rates are unchanged.
* **Extinction-dip candidates.** Two of the three best JWST candidates lie inside the mosaics and neither has a broad SO or CS line. A line with {BL['lim']:.2f} of the MUBLO's amplitude would stand at 5 times the local noise. The third is outside the mosaics.
* **Not tested.** Resolved sources, line profiles that are not Gaussian, &sigma;<sub>v</sub> between 20 and 30 km/s and velocities beyond &plusmn;250 km/s. The cuts were chosen knowing the MUBLO. (Density report, section 11h.)

### Homologous expansion fits both data sets but is not demonstrated (step 5)

* The queued fits were completed: homologous laws on the ring profiles, and 3D fits allowed to have speed rising outward.
* With a temperature gradient, V &prop; r fits the ring data nearly as well as the best steeply falling law (&chi;<sup>2</sup> {vel['h1']:.0f} against {vel['vb']:.0f}). The 3D LTE fits select V &prop; r<sup>0.9&ndash;1</sup> when allowed to.
* It corresponds to a single ejection about {vel['age']:.0f} yr ago ({vel['v']:.0f} km/s at 2500 au). The ring data alone do not separate the two laws and the non-LTE fits do not constrain the exponent, so this is the simplest description that fits both data sets. (Density report, sections 5c and 5d.)

### CO freeze-out makes the CO-based masses lower limits (step 6)

* A CO molecule meets a grain once per {fz['t_stick'][0.03]:.0f}&ndash;{fz['t_stick'][1.0]:.0f} yr for grain radii of 0.03&ndash;1 &micro;m ({fz['t_stick'][0.1]:.0f} yr at 0.1 &micro;m). This follows from the measured dust density and does not depend on the gas-to-dust ratio.
* The age adopted for this estimate is {fz['ages'][0]:.0f}&ndash;{fz['ages'][1]:.0f} yr, and below T<sub>d</sub> = {fz['t_crit'][0]:.0f} K the molecule stays on the grain. Freeze-out can therefore have removed an amount of CO comparable to or larger than what remains, unless the grains are micron-sized or desorption is efficient.
* CS and SO stick at 0.8 times the CO rate, so abundance ratios among the three are affected less than the absolute abundances. (CO report, section 26; density report, section 5.)

### Re-imaging jobs (step 7)

Two jobs were submitted: the multiscale re-imaging of 12CO 3&ndash;2, which tests whether the CO knots are cleaning artefacts, and the continuum subtraction of CS 2&ndash;1 with symmetric line-free windows, which tests the CS wing asymmetry. Both have finished.

* **12CO 3&ndash;2 (job 52155988, finished 2026-11-24):** multiscale clean with the broad user mask, all 158 channels of the 10 km/s cube (`_w12msbm`). In the red wing the island/ring contrast of the JvM image is {co_w['w12msbm']['con_jvm']:.2f}, against {co_w['w12']['con_jvm']:.2f} in the `_w12` cube and {co_w['w12']['con_dirty']:.2f} in the dirty image (about {co_w['w12']['con_dirty'] * co_cr:.2f} expected from the injection test). The plain image has {co_w['w12msbm']['peaks_img']} local maxima above 6&sigma; against {co_w['w12']['peaks_img']}, and {co_w['w12msbm']['comp']:.0%} of the red-wing flux is in components ({co_w['w12']['comp']:.0%} before). The compact knots of the `_w12` cube are therefore cleaning artefacts.
* At 0.25&Prime; the re-clean leaves the wing results as they were: the moment-0 means over the ellipse change by at most {co_dmom:.0%}, the wing centroids by at most {co_dcen:.3f}&Prime;, and the red emission at +150&ndash;210 km/s stays 0.69&Prime; west-northwest of the source. At native resolution the red-wing brightness on the central beam at &Delta; = +55&ndash;70 km/s falls from {co_dil[0]['T_native']:.1f} to {co_dil[1]['T_native']:.1f} K ({co_dil[0]['T_matched']:.1f} and {co_dil[1]['T_matched']:.1f} K at 0.25&Prime;). The native-to-matched ratio drops from {co_dil[0]['R']:.2f} to {co_dil[1]['R']:.2f}, and the Gaussian source size it implies grows from {co_dil[0]['gaussian_source']['best']['theta_FWHM_arcsec']:.2f}&Prime; to {co_dil[1]['gaussian_source']['best']['theta_FWHM_arcsec']:.2f}&Prime;. Quantities taken from native-resolution peaks of the `_w12` cube depend on the cleaning. Since 2026-11-24 the `_w12msbm` cube is the default for the CO emission analysis (decision of the author); the `_w12` products are kept in `work/co/w12_automask/`. The 1.69 km/s cube, which has almost no CLEAN components and so no knots, is still used for the absorption analyses, the line models and the stacked spectra. (CO report, sections 12 and 20.)

* **CS 2&ndash;1 (job 52047361, finished 2026-11-23):** the symmetric subtraction changes the r &lt; 0.3&Prime; means by at most {cs_dmax:.4f} K at |&Delta;| = 60&ndash;160 km/s. The blue-to-red ratio stays at {cs_r[0]} (100&ndash;110 km/s) and {cs_r[1]} (110&ndash;120 km/s), so the CS asymmetry does not come from the pipeline's line-free ranges. (CO report, section 24.7.)

### Globular-cluster dust-hole test (step 8)

`gc_hole_test.py` searched the star-level reddening data of {GCR['n_searched']} clusters ({GCR['f_searched']:.0%} of the mass of the Galactic system) for a hole like the one MUBLO's dust would make.

* A hole is excluded over {GCR['meff']} &times; 10<sup>7</sup> M<sub>&odot;</sub> of cluster stars, not the {sci(GCR['assumed'])} M<sub>&odot;</sub> assumed before. The reddening data alone would then show {GCR['opt'][0]:.2f}&ndash;{GCR['opt'][1]:.2f} holes at the CMZ rate per unit stellar mass, and finding none has a probability of {GCR['p0opt'][0]:.0f}&ndash;{GCR['p0opt'][1]:.0f}%.
* Far-infrared limits for {GCR['fir_n']} clusters ({sci(GCR['fir_mass'])} M<sub>&odot;</sub>) carry more weight. Combined, the expected number is {GCR['n'][0]:.1f} with conservative far-infrared assumptions, which are adopted, and {GCR['n'][1]:.1f} with nominal ones; finding none has a probability of {GCR['p0'][0]:.0f}% and {GCR['p0'][1]:.0f}%.
* The 95% upper limit on the GC rate per unit mass is {GCR['rf'][1]:.1f} times the CMZ rate in the conservative case and {GCR['rf'][0]:.1f} in the nominal one ({GCR['rfrange'][0]:.2f}&ndash;{GCR['rfrange'][1]:.1f} over both and the input ranges). This is close to the earlier estimate, with less weight on the reddening data and more on the far-infrared.
* The far-infrared numbers rest on an estimate of the dust temperature in a cluster and on the recovery of extended emission; neither was checked against the reductions in the papers.
* Coherent reddening excesses of 0.10&ndash;0.17 mag in NGC 6712, NGC 6838, NGC 3201 and the outskirts of &omega; Cen are not excluded as intracluster dust; all four lie behind patchy foreground dust.
* M31 offers no comparable test with existing data: its cluster system would hold {GCR['m31'][0]:.1f}&ndash;{GCR['m31'][1]:.0f} optically thick clouds at the CMZ rate, each under 1&Prime; across.

## A failed supernova of a red supergiant is the one origin added in this round

Paper 1 mentions it qualitatively; it had not been tested against the measurements. It is the hydrogen-rich reading with a dark remnant, and so the natural home of the paper's larger gas masses.

* **In its favour.** Models (approx.) predict several M<sub>&odot;</sub> ejected at about 100 km/s with 10<sup>47</sup>&ndash;10<sup>48</sup> erg, against an observed {FSN['v']:.0f} km/s and {sci(FSN['ke'](0.3))}&ndash;{sci(FSN['ke'](3.0))} erg for 0.3&ndash;3 M<sub>&odot;</sub>. A black hole with no surviving star satisfies the luminosity bound. The envelope is oxygen-rich.
* **Against it.** {FSN['mdust']:.2f} M<sub>&odot;</sub> of dust needs {FSN['mgas'](1, 0.5):.0f} M<sub>&odot;</sub> of solar-metallicity gas with half the metals condensed, and still {FSN['mgas'](2, 1.0):.0f} M<sub>&odot;</sub> at twice solar with all of them condensed, against an envelope of about 5&ndash;15 M<sub>&odot;</sub> (approx.).
  A supergiant envelope is rich in hydrogen and enhanced in nitrogen, so the missing HCN would have to be chemical (nitrogen in N<sub>2</sub>), whereas HCN/CS is {ORICH['hcn_cs_vycma'][0]:.0f}&ndash;{ORICH['hcn_cs_vycma'][1]:.0f} in the supergiant VY CMa (approx.). The models are spherical and the dust is one-sided.
* **Rate.** One failed supernova per {r2(1 / FSN['rate'][0])} yr in the Galaxy (approx.), scaled to the CMZ by star formation rate and seen for 300&ndash;1000 yr, gives {FSN['n_mid'][0]:.2f}&ndash;{FSN['n_mid'][1]:.2f} expected in the ACES field, a {100 * (1 - np.exp(-FSN['n_mid'][0])):.0f}&ndash;{100 * (1 - np.exp(-FSN['n_mid'][1])):.0f}% chance of at least one.
* **Assessment.** It is not excluded. It is strained mainly by the dust mass, and it would be removed by a hydrogen limit that does not involve nitrogen. (Density report, section 10a.)

## Observations that would separate the open readings

""") + table(["setup", "lines (GHz)", "tests", "note"], [[c.replace(" of 13d", " of step 2") for c in r] for r in HN_TUNINGS]) + md(f"""
* The sideband arithmetic is ours and should be checked in the ALMA Observing Tool. The Cycle 13 line proposal in the paper-1 project does not include CN, NS, NO, PN or H<sub>2</sub>S.
* H<sub>2</sub>S is the most direct. It is a neutral hydride of an element known to be abundant here, so neither the ion nor the carbon-chain caveat applies to it, and it does not involve nitrogen. H<sub>2</sub>S/SO is about {ORICH['h2s_so'][0]:.1f}&ndash;{ORICH['h2s_so'][1]:.0f} in oxygen-rich envelopes and in V838 Mon (approx.).
  A detection would show hydrogen-rich gas. A limit would be a second argument by analogy, since among oxygen-rich AGB stars H<sub>2</sub>S is detected only at the highest mass-loss rates (approx.).
* CN 1&ndash;0, NS or PN would show whether any nitrogen is in molecules other than N<sub>2</sub>. A detection would point to missing hydrogen. A non-detection would leave both readings open.
* **Expansion.** {FSN['v']:.0f} km/s is {FSN['mas']:.1f} mas/yr at 8.2 kpc. The shell edge moves {5 * FSN['mas']:.0f} mas in 5 yr, about a seventh of the Band 9 beam. A repeat at the same frequency and configuration tests the age for any ejection model.
* **Water ice.** The 3.0 &micro;m band in absorption against the background, in NIRSpec spectra, would show hydrogen directly if the grains carry mantles. A non-detection would not be decisive.
* **OCS.** A deeper Band 3 integration, or OCS 9&ndash;8 at 109.46 GHz, would confirm or remove the candidate.

## Decisions taken on 22 November 2026, and what stays open

This review left six questions with the authors. A. Ginsburg answered them on 22 November 2026, and the answers were carried out as follows.

1. **Line catalogue for CCH and HCS+: the difference was judged immaterial.** The paper table uses Einstein A values that match the JPL entries; the CDMS values are lower by factors {cds['CCH']:.2f} and {cds['HCS+']:.2f}, which would loosen the per-pixel limits from CCH/CS &lt; {old['CCH']:.2f} to {old['CCH'] * cds['CCH']:.1f} and from HCS+/CS &lt; {old['HCS+']:.2f} to {old['HCS+'] * cds['HCS+']:.2f}.
   The per-pixel values were left as they are. The table note now states the two factors. Which catalogue is right is still not established.
2. **Limits table: the matched-filter limits were added beside the per-pixel ones.** `tab_limits.tex` has a second column, headed "3D filter", with the limits of section 13 of the density report after the CS opacity correction.
   They are deeper than the per-pixel limits by factors of {SPN['tight'][0]:.1f}&ndash;{SPN['tight'][1]:.1f} for {SPN['ntight']} species, and the note lists six species that had no per-pixel limit. A new paragraph in the limits subsection of `main.tex` describes the column.
   The numbers quoted in the text of `main.tex` are still the per-pixel ones, and the subsection "Why this is not proof" has not been revised to use the deeper limits.
3. **White-dwarf merger statements: reworded.** The discussion in `main.tex` no longer says that "a supporting case has been made for white-dwarf mergers". It says that such a merger has been proposed and that the data neither require nor exclude it;
   that the sulphur chemistry is of the oxygen-rich kind, while R CrB stars are carbon-rich (Clayton 2012), so the chemistry does not favour that channel and is not a measurement of C/O; and that the hydrogen deficiency expected of white-dwarf ejecta is permitted but not required.
   The JWST Cycle 6 proposal was not changed: the submitted proposals stay in the paper-1 project as the record of what was submitted. The rewording is in a separate file in that project, `claude_JWSTcy6_revised.tex`.
   It is a copy of the proposal in which seven sentences are changed, none longer than the one it replaces, so that it compiles to the same seven pages, with its first figure on page 1 and the science case ending on page 4. The original sentences are kept as comments.
   The counter-arguments listed in the first section did not fit and are left as a comment in the source. The copy still carries the proposers' statement that they wrote all of the text, with a comment that the statement does not cover the reworded lines.
4. **Gas-to-dust ratio: both conventions are carried and neither leads.** The answer was to let the data decide, or to consider both. Three kinds of data bear on the ratio and none measures it.
   The continuum gives the dust mass only. The line fits depend on the ratio only through its product with the abundances in LTE, and the clumped non-LTE fits remove the preference of the smooth ones for a ratio of 10 or more.
   The HCN limits make hydrogen-poor gas, and so a low ratio, the more likely reading, without excluding hydrogen-rich gas whose nitrogen is in N<sub>2</sub>, for which the ratio would be near 100.
   So the dust mass is quoted first and the gas mass for ratios of 1&ndash;10 and of 100, as `main.tex` does since the first round; the models of the density report use 1&ndash;10 as a prior and say so. A single gas mass or kinetic energy still needs an adopted ratio and a stated reason for it.
5. **Globular clusters: the conservative far-infrared case leads.** Section 11g of the density report, its conclusions and step 8 above quote the conservative case first
   (expected number {GCR['n'][0]:.1f}, probability of finding none {GCR['p0'][0]:.0f}%, 95% limit {GCR['rf'][1]:.1f} times the CMZ rate) and the nominal one second ({GCR['n'][1]:.1f}, {GCR['p0'][1]:.0f}%, {GCR['rf'][0]:.1f}).
6. **Blind-search intermediates: deleted.** The four binned and filtered cubes in `work/aces_blind/` (about 60 GB) were removed. The `bin` and `filter` stages of `aces_blind_search.py` regenerate them, and the `forced`, `e2e` and `vet` stages need them; the tables, stamps and figures remain.

Four points in `main.tex` were noticed while making these changes. They were not among the questions and the text was left as it is.

* **"Nitrogen depletion".** The abstract and "Why this is not proof" say that hydrogen depletion and nitrogen depletion are degenerate. Section 13 of the density report argues that a deficit of elemental nitrogen alone is not a plausible cause, and that the two readings are hydrogen-poor gas and hydrogen-normal gas with its nitrogen in N<sub>2</sub>.
* **"Every constraint tighter than N/N(CS) ~ 0.3 comes from a molecule that contains nitrogen".** The per-pixel column of the paper's own table has H13CO+ (&lt; {old['H13CO+']:.3f}), SiO (&lt; {old['SiO']:.3f}), HCS+ (&lt; {old['HCS+']:.2f}) and HOCO+ (&lt; {old['HOCO+']:.2f}) below 0.3 without nitrogen, and HNCO (&lt; {old['HNCO']:.2f}), which the sentence lists, above it.
* **"A factor three to six" for CCH and "two to five" for HCO+.** With the 3D-filter limits these become about {5 / cb['CCH']['ratio_CS_ul3_tau']:.0f}&ndash;{10 / cb['CCH']['ratio_CS_ul3_tau']:.0f} for CCH and, scaling by the gain in the H13CO+ limit, about {2 * old['H13CO+'] / cb['H13CO+']['ratio_CS_ul3_tau']:.0f}&ndash;{5 * old['H13CO+'] / cb['H13CO+']['ratio_CS_ul3_tau']:.0f} for HCO+.
  That is more than "a factor of a few", which is how the assessment describes the hydrogen-bearing, nitrogen-free limits. Section 13d of the density report gives reasons other than hydrogen content for both: low density for the ions and oxygen-rich gas for the carbon chains.
* **Luminosity.** The bound of about 10 L<sub>&odot;</sub> on the central source (density report, section 11) is not in `main.tex`.
""")
    return page("Review of the MUBLO results and of the next steps", body)


def main():
    os.makedirs(OUT, exist_ok=True)
    pages = {"density_structure.html": ("Radial density structure (dust + CO/SO)", density_report),
             "dip_search.html": ("JWST F480M compact-dip search", dip_report),
             "roman.html": ("Roman WFI: images, shadow depth from 0.6 to 4.8 um, and stars behind the MUBLO", roman_report),
             "historic_movie.html": ("Historic imaging movie", movie_report),
             "review.html": ("Review of the results and of the next steps", review_report)}
    for name, (_, fn) in pages.items():
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(fn())
        print("wrote", name, os.path.getsize(os.path.join(OUT, name)) // 1024, "KB")
    idx = "<ul>%s</ul>" % "".join('<li><a href="%s">%s</a></li>' % (n, t) for n, (t, _) in pages.items())
    idx += '<ul><li><a href="co_analysis.html">12CO 3-2 emission and absorption (assembled by build_co_report.py)</a></li></ul>'
    with open(os.path.join(OUT, "index.html"), "w") as fh:
        fh.write(page("MUBLO analysis reports", idx))


if __name__ == "__main__":
    main()

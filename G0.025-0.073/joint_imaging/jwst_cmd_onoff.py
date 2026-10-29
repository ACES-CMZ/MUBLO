#!/usr/bin/env python3
"""
Colour-magnitude diagram of stars on and immediately off the MUBLO.

If the MUBLO is an opaque screen, stars behind it are reddened or absent; if the
4.8 um deficit measured in jwst_extinction.py is a translucent tau ~ 0.7 screen,
stars behind it should be reddened by a modest amount and none should be
missing.  The colour of stars projected on the source against those just outside
it is the test.

Both observations can now do this.  o069 covers the position on NRCA1 (F212N)
and NRCALONG (F480M); o061 covers it on NRCB2 and NRCBLONG.  The per-detector
"basic" catalogues exist only for NRCA, so o061 is carried by its consensus
catalogue alone -- ``f480m_nrca_o061`` lands 2.9" away at the edge of the chip
and has 6 sources inside 8", against 151 in the consensus.  Two observations
taken at different rolls with different detectors are the strongest check
available on the reddening: an instrumental effect would not repeat.

Three samples are built:
  o069 consensus -- f{212n,480m}_o069_consensus.fits, sources confirmed in >= 2
                    exposures.  Clean, and the faint end is not made of
                    per-exposure artefacts, at the cost of depth.
  o069 basic     -- f{212n,480m}_nrca_o069_indivexp_merged_m2_dao_basic.fits,
                    the per-exposure merged catalogues, cut on qfit and
                    saturation.  Deeper, noisier.
  o061 consensus -- the same consensus build for the other observation.

Positions are measured from the mm continuum peak (B7 and B9 agree to 0.02"),
which sits 0.42" from the coordinate carried in config.py.  At these radii that
offset matters: it is comparable to the on-source aperture.

Magnitudes are instrumental, -2.5 log10(flux): the catalogues carry no flux_jy
or mag_vega column and VEGA_ZEROPOINT_JY in the pipeline has no F480M entry.
That costs nothing here -- the zero point is common to the on and off samples,
so the colour *difference* between them, the quantity being measured, is
unaffected.  Absolute colours on these axes have no physical meaning.

Outputs in png_figures/: MUBLO_JWST_CMD.{png,pdf}
"""
import argparse
import functools
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

CATDIR = "/orange/adamginsburg/jwst/gc-treasury/catalogs"
# The "_vetted" build, which applies the extended-emission gate: a peak has to
# stand out on the deep i2d (``prominence``, ``local_emission_snr``,
# ``sky_clean``) to survive, so knots of nebulosity fit as stars are dropped.
# It removes 32% of F212N rows and 8% of F480M, and it matters here because the
# MUBLO sits on structured diffuse emission -- spurious peaks on that emission
# would land in the star counts exactly where the counts are being measured.
BASIC = "%s_nrca_%s_indivexp_merged_m2_dao_basic_vetted.fits"
#: The un-vetted build.  Used ONLY to ask whether a position has any detection
#: at all: a source the emission gate rejected is still a detection, and
#: testing against the vetted list would manufacture dropouts out of it.
BASIC_ALL = "%s_nrca_%s_indivexp_merged_m2_dao_basic.fits"
CONSENSUS = "%s_%s_consensus.fits"
#: Default observation.  o069 is the one with per-detector catalogues over the
#: MUBLO, so it stays the default for callers that ask for one observation.
OBS_DEFAULT = "o069"
FIGDIR = os.path.join(config.ROOT, "png_figures")

# mm continuum peak from the B7 and B9 selfcal pbcor maps (they agree to 0.02")
PEAK = SkyCoord(266.4906991 * u.deg, -28.9529382 * u.deg, frame="icrs")

R_ON = 1.0            # arcsec; the mm source is ~0.4" across
R_OFF = (1.5, 8.0)    # arcsec; "immediately off": same crowding, same chip
MATCH = 0.08          # arcsec, cross-band match radius, after alignment
QFIT_MAX = 0.5        # PSF fit quality; above this the "source" is fit residual
EDGES = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0])
R_INNER = 2.0         # arcsec; the aperture the significance test uses
R_FIELD = (3.0, 12.0)  # arcsec; the comparison field for that test

# Power-law NIR extinction index for the Galactic centre, A_lambda ~ lambda^-a
# (Fritz et al. 2011, Nogueras-Lara et al. 2020 give a = 2.0-2.2 across this
# range).  A(2.12)/A(4.80) = (4.80/2.12)^a ~ 5.6, so a colour excess converts to
# an optical depth at 4.8 um as tau_480 = 0.921 * E / (ratio - 1).
ALPHA = 2.1


def load_basic(band, nmatch_min=0, quality=True, vetted=True,
               obs=OBS_DEFAULT):
    """The per-exposure merged catalogue.

    ``nmatch_min`` requires the source to have been matched in at least that
    many exposures (``nmatch_good``), which throws out the single-frame
    detections that make up the bulk of the faint end.  ``quality=False``
    returns every row, for asking whether a position has ANY counterpart --
    a source rejected on qfit is still a detection, and calling it a
    non-detection would manufacture dropouts.
    """
    t = Table.read(os.path.join(CATDIR,
                                (BASIC if vetted else BASIC_ALL)
                                % (band, obs)))
    flux = np.asarray(t["flux"], dtype="float64")
    good = np.isfinite(flux) & (flux > 0)
    if nmatch_min and "nmatch_good" in t.colnames:
        good &= np.asarray(t["nmatch_good"], dtype="float64") >= nmatch_min
    if not quality:
        t = t[good]
        return (SkyCoord(t["skycoord"]),
                -2.5 * np.log10(np.asarray(t["flux"], dtype="float64")))
    if "is_saturated" in t.colnames:
        good &= ~np.asarray(t["is_saturated"], dtype=bool)
    if "qfit" in t.colnames:
        q = np.asarray(t["qfit"], dtype="float64")
        good &= np.isfinite(q) & (q < QFIT_MAX)
    t = t[good]
    return (SkyCoord(t["skycoord"]),
            -2.5 * np.log10(np.asarray(t["flux"], dtype="float64")))


def load_consensus(band, obs=OBS_DEFAULT):
    t = Table.read(os.path.join(CATDIR, CONSENSUS % (band, obs)))
    m = np.asarray(t["refmag"], dtype="float64")
    good = np.isfinite(m) & (np.asarray(t["n_exposures"], dtype="float64") >= 2)
    t, m = t[good], m[good]
    return SkyCoord(t["skycoord"]), m


def align(sc480, sc212):
    """Remove the F212N-to-F480M frame offset before matching.

    The two catalogues are registered independently and sit ~0.14" apart
    (dRA 0.05", dDec 0.13" in the o069 consensus pair).  That is larger than a
    sensible match radius, so matching the raw positions throws away most of the
    real pairs: 987 of 31234 F480M consensus sources matched at 0.12" before
    this correction.
    """
    idx, sep, _ = sc480.match_to_catalog_sky(sc212)
    m = sep.arcsec < 0.3
    dra = ((sc480.ra.deg[m] - sc212.ra.deg[idx[m]]) * 3600.0
           * np.cos(np.radians(sc480.dec.deg[m])))
    ddec = (sc480.dec.deg[m] - sc212.dec.deg[idx[m]]) * 3600.0
    dra, ddec = float(np.median(dra)), float(np.median(ddec))
    print("frame offset F480M - F212N: dRA %+.4f\", dDec %+.4f\" (%d pairs)"
          % (dra, ddec, m.sum()))
    return SkyCoord(sc480.ra - dra / np.cos(sc480.dec.rad) * u.arcsec,
                    sc480.dec - ddec * u.arcsec, frame=sc480.frame.name)


def build(loader, label):
    sc212, m212 = loader("f212n")
    sc480, m480 = loader("f480m")
    print("\n=== %s ===" % label)
    sc480 = align(sc480, sc212)
    idx, sep, _ = sc480.match_to_catalog_sky(sc212)
    ok = sep.arcsec < MATCH
    sc = sc480[ok]
    colour = m212[idx[ok]] - m480[ok]
    mag = m480[ok]
    r = sc.separation(PEAK).arcsec
    print("matched %d of %d F480M sources within %.2f\"" % (ok.sum(),
                                                            len(sc480), MATCH))
    return dict(label=label, sc=sc, colour=colour, mag=mag, r=r)


def report(s):
    r, colour = s["r"], s["colour"]
    on = r < R_ON
    off = (r > R_OFF[0]) & (r < R_OFF[1])
    med_off = float(np.median(colour[off])) if off.sum() else np.nan
    scat = float(np.std(colour[off])) if off.sum() else np.nan
    print("on  (r < %.1f\"):   %3d stars" % (R_ON, on.sum()))
    print("off (%.1f-%.1f\"): %3d stars, median colour %+.3f, scatter %.3f"
          % (R_OFF[0], R_OFF[1], off.sum(), med_off, scat))
    for i in np.argsort(r[on]):
        print("   on-source star at %.3f\": F212N-F480M = %+.3f  (%+.2f sigma "
              "from the field)" % (r[on][i], colour[on][i],
                                   (colour[on][i] - med_off) / scat))
    # With a handful of stars inside 1" the single-aperture test has little
    # power; the colour as a function of radius uses every star and shows
    # whether reddening rises toward the source at all.
    cen, med, err, cnt = [], [], [], []
    print("   median colour by radius:")
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (r >= a) & (r < b)
        if m.sum() == 0:
            continue
        cen.append(0.5 * (a + b))
        med.append(float(np.median(colour[m])))
        err.append(float(np.std(colour[m])) / np.sqrt(m.sum()))
        cnt.append(int(m.sum()))
        print("     %4.1f-%4.1f\"  N=%4d  median %+.3f +/- %.3f"
              % (a, b, cnt[-1], med[-1], err[-1]))
    s.update(on=on, off=off, med_off=med_off, scat=scat,
             cen=np.array(cen), med=np.array(med), err=np.array(err), cnt=cnt)
    return s


def significance(s):
    """Inner aperture against the field, and what the colour excess implies.

    Split by brightness as well: if the reddening were an artefact of
    incompleteness -- faint stars dropping out of F212N first inside the
    shadow -- it should weaken when only bright stars are kept.
    """
    r, c, m = s["r"], s["colour"], s["mag"]
    inn = r < R_INNER
    out = (r > R_FIELD[0]) & (r < R_FIELD[1])
    ratio = (4.80 / 2.12) ** ALPHA
    print("   inner %.0f\" vs %.0f-%.0f\" field:" % (R_INNER, *R_FIELD))
    cuts = [(np.inf, "all"),
            (float(np.percentile(m, 50)), "bright half"),
            (float(np.percentile(m, 25)), "bright quartile")]
    for cut, name in cuts:
        k = m < cut
        a, b = c[inn & k], c[out & k]
        if a.size < 3 or b.size < 10:
            continue
        _, p = sps.mannwhitneyu(a, b, alternative="greater")
        d = float(np.median(a) - np.median(b))
        tau = 0.921 * d / (ratio - 1.0)
        print("     %-16s N=%3d/%4d  excess %+.3f mag  ->  tau_4.8um %.3f, "
              "A_2.12um %.2f mag  (p = %.4f)"
              % (name, a.size, b.size, d, tau, 2.5 / np.log(10) * tau * ratio,
                 p))
    k = np.isfinite(m)
    a, b = c[inn & k], c[out & k]
    _, p = sps.mannwhitneyu(a, b, alternative="greater")
    s["pval"] = p
    s["excess"] = float(np.median(a) - np.median(b))
    return s


def panels(fig, gs_row, s, nrow):
    on, off = s["on"], s["off"]
    colour, mag, r = s["colour"], s["mag"], s["r"]

    ax = fig.add_subplot(nrow, 3, gs_row * 3 + 1)
    ax.scatter(colour[off], mag[off], s=6, c="0.6", lw=0,
               label="off (%.1f$-$%.1f$^{\\prime\\prime}$), N=%d"
               % (R_OFF[0], R_OFF[1], off.sum()))
    ax.scatter(colour[on], mag[on], s=42, c="#d62728", edgecolor="k", lw=0.5,
               zorder=5, label="on ($r<$%.1f$^{\\prime\\prime}$), N=%d"
               % (R_ON, on.sum()))
    ax.axvline(s["med_off"], color="0.4", lw=1.0, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("F212N $-$ F480M (instrumental)")
    ax.set_ylabel("F480M (instrumental)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("%s: colour-magnitude" % s["label"], fontsize=10)

    ax = fig.add_subplot(nrow, 3, gs_row * 3 + 2)
    ax.errorbar(s["cen"], s["med"], yerr=s["err"], marker="o", color="#1f77b4",
                lw=1.2, capsize=3)
    ax.axhline(s["med_off"], color="0.4", lw=1.0, ls="--",
               label="off-source median")
    ax.axvspan(0, R_ON, color="#d62728", alpha=0.12)
    for x, y, n in zip(s["cen"], s["med"], s["cnt"]):
        ax.annotate("%d" % n, (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=6.5, color="0.35")
    ax.set_xlabel("radius from mm peak (arcsec)")
    ax.set_ylabel("median F212N $-$ F480M")
    ax.legend(fontsize=7.5)
    ax.set_title("%s: reddening vs radius" % s["label"], fontsize=10)
    ax.annotate("inner %.0f$^{\\prime\\prime}$ redder by %+.2f mag, $p$ = %s"
                % (R_INNER, s["excess"],
                   ("%.3f" % s["pval"]) if s["pval"] > 1e-3
                   else ("%.0e" % s["pval"])), (0.03, 0.06),
                xycoords="axes fraction", ha="left", fontsize=7.5,
                color="#d62728")

    ax = fig.add_subplot(nrow, 3, gs_row * 3 + 3)
    sc = s["sc"]
    dra = (sc.ra.deg - PEAK.ra.deg) * 3600.0 * np.cos(PEAK.dec.rad)
    ddec = (sc.dec.deg - PEAK.dec.deg) * 3600.0
    sel = r < R_OFF[1]
    lo, hi = np.percentile(colour[off], [5, 95])
    im = ax.scatter(-dra[sel], ddec[sel], c=colour[sel], s=18, lw=0,
                    cmap="RdYlBu_r", vmin=lo, vmax=hi)
    for rad in (R_ON, R_OFF[0]):
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, color="k", lw=1.0))
    ax.plot(0, 0, marker="+", color="k", ms=11, mew=1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("$\\Delta$RA (arcsec, E left)")
    ax.set_ylabel("$\\Delta$Dec (arcsec)")
    ax.set_title("%s: colour on the sky" % s["label"], fontsize=10)
    fig.colorbar(im, ax=ax, label="F212N $-$ F480M")


def main(observations=("o069", "o061")):
    """Build every sample that has catalogues, one row of panels each.

    o069 gets both the consensus and the deeper per-exposure build; o061 gets
    the consensus alone, because its F480M falls on NRCBLONG and the only
    per-detector catalogue is NRCA.
    """
    samples = []
    for obs in observations:
        samples.append(significance(report(build(
            functools.partial(load_consensus, obs=obs),
            "%s consensus" % obs))))
        basic = os.path.join(CATDIR, BASIC % ("f480m", obs))
        if os.path.exists(basic):
            samples.append(significance(report(build(
                functools.partial(load_basic, obs=obs), "%s basic" % obs))))
        else:
            print("\n=== %s basic: no F480M per-detector catalogue "
                  "(%s), consensus only" % (obs, os.path.basename(basic)))

    nrow = len(samples)
    fig = plt.figure(figsize=(15.0, 4.8 * nrow))
    for i, s in enumerate(samples):
        panels(fig, i, s, nrow)
    fig.suptitle("Stars on and off the MUBLO, centred on the mm continuum "
                 "peak: JWST o069 (NRCA1 + NRCALONG) and o061 (NRCB2 + "
                 "NRCBLONG)\n"
                 "instrumental magnitudes -- the zero point is common to both "
                 "samples, so the on$-$off colour difference is unaffected, "
                 "and absolute colours carry no meaning.\n"
                 "Labels on the radial panels give the number of stars per "
                 "bin.  Two observations at different rolls on different "
                 "detectors are an independent check on the reddening.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if nrow == 1 else 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, "MUBLO_JWST_CMD.%s" % ext), dpi=200)
    plt.close(fig)
    print("\nwrote %s/MUBLO_JWST_CMD.{png,pdf}" % FIGDIR)

    print("\n=== the two observations side by side")
    print("   %-18s %10s %10s %10s" % ("sample", "excess", "p", "N inner"))
    for s in samples:
        print("   %-18s %+10.3f %10.4f %10d"
              % (s["label"], s["excess"], s["pval"],
                 int((s["r"] < R_INNER).sum())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", default="o069,o061",
                    help="comma-separated observations to build")
    args = ap.parse_args()
    os.makedirs(FIGDIR, exist_ok=True)
    main(tuple(o.strip() for o in args.obs.split(",") if o.strip()))

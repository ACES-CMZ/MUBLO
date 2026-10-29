#!/usr/bin/env python3
"""
Is the MUBLO's line width an expansion, and if so how fast and how old?

Run ``make_matched_cubes.py`` first.  This reads its line cubes, which share one
0.25" circular beam and one 0.05" pixel grid, and asks whether the ~160 km/s
line width is a radial expansion rather than turbulence, rotation or a blend.

The test

    A sphere expanding radially shows its full velocity range only on the
    central line of sight, which passes through both the approaching and the
    receding side.  A line of sight at projected radius R misses the poles of
    the velocity field and samples a smaller range,

        sigma(R) = sigma_0 sqrt(1 - (R/R_out)^2),

    and the profile on the central sightline is flat-topped (a thin shell) or
    parabolic (a filled sphere), never Gaussian.  Turbulence gives a Gaussian
    profile and a flat sigma(R); solid-body rotation gives sigma rising outward.

So two independent signatures are measured:

1.  The shape of the central profile, by fitting both a Gaussian and
    ``a (1 - ((v-v0)/v_exp)^2)^p`` and comparing chi2.  p = 0 is a thin shell,
    p = 1 a uniformly filled sphere, and p large approaches a Gaussian, so the
    fitted p says which the data prefer without being told.
2.  sigma(R), from Gaussian fits to annulus-stacked spectra.  Stacked spectra
    rather than a moment-2 map: moment 2 is biased by noise wherever the signal
    is weak, which is exactly the outer annuli that carry the test.

From the sigma(R) fit,

        v_exp = sqrt(3) sigma_0

because a flat-topped profile of half-width w has sigma = w/sqrt(3), and then

        t = R_out / v_exp

is the age under free expansion at constant velocity.  No inclination
correction enters: the central sightline measures the radial velocity directly.

Also measured, because they bear on the interpretation:

*   The velocity gradient, from a plane fit to moment 1 weighted by moment 0.
    A bow shock predicts a gradient along the axis from the interior source
    through the continuum arc (PA ~ 60 deg; see the morphology section of the
    paper).  What the gradient actually does is a separate question from
    whether the source expands.
*   A position-velocity cut along that gradient.

Caveats

*   A bright compact core with broad lines plus a fainter extended envelope
    with narrow lines reproduces the sigma(R) decline with no expansion at all.
    The flat-topped central profile is the part of the evidence that
    discriminates between the two, and it is strong in only one line.
*   The 0.25" beam is larger than the innermost annulus, so sigma(R) is
    smoothed at small R.  That flattens the profile near the centre and biases
    R_out high and sigma_0 low; the fitted R_out is an upper bound and the age
    with it.
*   Free expansion at constant velocity is the simplest assumption available.
    Any deceleration against the ambient medium makes the true age larger, so
    R_out/v_exp is a lower bound.
*   Different tracers give different sigma_0 and so different v_exp.  A single
    coherent expanding structure should not do that, and the spread is reported
    rather than averaged away.

Outputs
    work/kinematics/<line>_mom{0,1,2}.fits
    png_figures/MUBLO_kinematics.{png,pdf}

Usage:
    python kinematics.py
    python kinematics.py --lines SO32,CS21 --snr 5
"""
import argparse
import os
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import figure_style as fs  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

fs.apply_style()
import matplotlib.pyplot as plt  # noqa: E402

MATCHED = mmc.OUTDIR
OUTDIR = os.path.join(config.WORKROOT, "kinematics")
FIGDIR = os.path.join(config.ROOT, "png_figures")

#: Galactic centre distance, the same value the rest of the analysis uses.
DISTANCE = 8.2 * u.kpc

#: Lines bright enough to carry the test, in the order they are reported.
LINES = ("SO32", "CS21", "SO2_431")

#: Systemic velocity, only ever used to centre fit windows and to define
#: line-free channels.  The fits solve for v0 themselves.
V_SYS = 45.0
#: Half-width of the window the moments and fits use, and of the line-free
#: region used for the baseline and the rms.  The line is ~160 km/s FWHM, so
#: 220 km/s covers it and 250 km/s is safely outside.
V_WINDOW = 220.0
V_LINEFREE = 250.0
#: Window for the profile fits.  Wider than V_WINDOW so the fit sees the
#: baseline on both sides and cannot trade width against a floor.
V_FIT = 400.0

#: Annulus edges for sigma(R), in arcsec.  The outermost bin of the cube
#: (R > 0.8") is too faint to fit reliably and is excluded.
EDGES = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.80])

#: Position angle of the axis from the interior continuum source through the
#: arc, east of north.  A bow shock predicts a velocity gradient along it.
PA_ARC = 60.0

COLORS = {"SO32": "#d62728", "CS21": "#1f77b4", "SO2_431": "#2ca02c",
          "SO8877": "#9467bd"}
LABELS = {"SO32": r"SO $3_2$--$2_1$", "CS21": "CS 2--1",
          "SO2_431": r"SO$_2$ $4_{3,1}$--$3_{2,2}$",
          "SO8877": r"SO $8_8$--$7_7$"}


def label_of(name):
    if name in LABELS:
        return LABELS[name]
    meta = mmc.LINES.get(name)
    return "%s %s" % (meta["species"], meta["transition"]) if meta else name


# ---------------------------------------------------------------- profiles

def gaussian(v, a, v0, sigma):
    return a * np.exp(-0.5 * ((v - v0) / sigma) ** 2)


def expanding(v, a, v0, vexp, p):
    """Optically thin sphere expanding radially at ``vexp``.

    ``p`` sets how the emission is distributed in radius: p = 0 is a thin shell
    and gives a flat-topped profile, p = 1 a uniformly filled sphere and gives a
    parabola.  Large p approaches a Gaussian, so leaving p free lets the data
    choose between an expansion and a turbulent line without being told which
    to prefer.
    """
    x = np.clip(1.0 - ((v - v0) / vexp) ** 2, 0.0, None)
    return a * x ** p


def sigma_law(r, sigma0, rout):
    """Velocity dispersion against projected radius for a radial expansion."""
    return sigma0 * np.sqrt(np.clip(1.0 - (r / rout) ** 2, 1e-6, None))


# ------------------------------------------------------------------- data

def load(name):
    """A matched cube, its velocity axis, and a radius map about the peak.

    The centre is the moment-0 peak of the line itself rather than the
    catalogue position: the two differ by ~0.1", which matters when the
    innermost annulus is 0.15" across.
    """
    path = os.path.join(MATCHED, "%s_matched.fits" % name)
    hdu = fits.open(path)[0]
    data = np.squeeze(hdu.data).astype("float64")
    hdr = hdu.header
    nv = data.shape[0]
    vel = hdr["CRVAL3"] + (np.arange(nv) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"]

    linefree = np.abs(vel - V_SYS) > V_LINEFREE
    data = data - np.median(data[linefree], axis=0)[None]

    cel = WCS(hdr).celestial
    pix = abs(cel.proj_plane_pixel_scales()[0].to(u.arcsec)).value
    window = np.abs(vel - V_SYS) < V_WINDOW
    mom0 = data[window].sum(axis=0) * abs(hdr["CDELT3"])
    cy, cx = np.unravel_index(np.nanargmax(mom0), mom0.shape)

    ny, nx = data.shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    radius = np.hypot(xx - cx, yy - cy) * pix
    # PA east of north; x increases west for a negative CDELT1
    pa = np.degrees(np.arctan2(-(xx - cx), (yy - cy))) % 360.0
    return dict(name=name, data=data, vel=vel, hdr=hdr, pix=pix,
                radius=radius, pa=pa, centre=(cy, cx), linefree=linefree,
                window=window, dv=abs(hdr["CDELT3"]), wcs=cel)


def annulus_spectrum(c, rmin, rmax):
    m = (c["radius"] >= rmin) & (c["radius"] < rmax)
    spec = np.array([np.nanmean(plane[m]) for plane in c["data"]])
    return spec, float(np.std(spec[c["linefree"]])), m


def fit_gaussian(vel, spec, rms):
    ok = np.abs(vel - V_SYS) < V_FIT
    p, cov = curve_fit(gaussian, vel[ok], spec[ok],
                       p0=[np.nanmax(spec[ok]), V_SYS, 60.0],
                       sigma=np.full(ok.sum(), rms))
    chi2 = np.sum(((gaussian(vel[ok], *p) - spec[ok]) / rms) ** 2)
    return p, np.sqrt(np.diag(cov)), chi2 / (ok.sum() - 3)


def fit_expanding(vel, spec, rms):
    ok = np.abs(vel - V_SYS) < V_FIT
    amax = np.nanmax(spec[ok])
    p, cov = curve_fit(expanding, vel[ok], spec[ok],
                       p0=[amax, V_SYS, 140.0, 0.5],
                       sigma=np.full(ok.sum(), rms),
                       bounds=([0.0, V_SYS - 100, 20.0, 0.0],
                               [10 * amax + 1, V_SYS + 100, 500.0, 3.0]))
    chi2 = np.sum(((expanding(vel[ok], *p) - spec[ok]) / rms) ** 2)
    return p, np.sqrt(np.diag(cov)), chi2 / (ok.sum() - 4)


# --------------------------------------------------------------- measures

def moments(c, snr):
    """Moment 0, 1 and 2, masked where moment 0 is below ``snr``."""
    d, vel = c["data"], c["vel"]
    win, dv = c["window"], c["dv"]
    dw, vw = d[win], vel[win]
    mom0 = dw.sum(axis=0) * dv
    rms = np.median(np.std(d[c["linefree"]], axis=0))
    emom0 = rms * dv * np.sqrt(win.sum())
    good = mom0 > snr * emom0
    safe = np.where(mom0 == 0, np.nan, mom0)
    mom1 = np.where(good, (dw * vw[:, None, None]).sum(axis=0) * dv / safe,
                    np.nan)
    var = (dw * (vw[:, None, None] - mom1) ** 2).sum(axis=0) * dv / safe
    mom2 = np.where(good, np.sqrt(np.clip(var, 0.0, None)), np.nan)
    return mom0, mom1, mom2, good, rms


def velocity_gradient(c, mom0, mom1, good):
    """Plane fit to moment 1, weighted by moment 0.

    Returns the gradient magnitude in km/s/arcsec, its position angle east of
    north, and the 1-sigma error on the magnitude.
    """
    cy, cx = c["centre"]
    ny, nx = mom1.shape
    yy, xx = np.mgrid[:ny, :nx]
    east = -(xx - cx) * c["pix"]
    north = (yy - cy) * c["pix"]
    g = good & np.isfinite(mom1)
    design = np.column_stack([np.ones(g.sum()), east[g], north[g]])
    w = mom0[g]
    ata = design.T @ (design * w[:, None])
    coef = np.linalg.solve(ata, design.T @ (w * mom1[g]))
    resid = mom1[g] - design @ coef
    cov = np.linalg.pinv(ata) * np.sum(w * resid ** 2) / (g.sum() - 3)
    ge, gn = coef[1], coef[2]
    mag = np.hypot(ge, gn)
    err = np.sqrt(ge ** 2 * cov[1, 1] + gn ** 2 * cov[2, 2]
                  + 2 * ge * gn * cov[1, 2]) / mag
    return mag, np.degrees(np.arctan2(ge, gn)) % 360.0, err


def sigma_profile(c, edges=EDGES):
    """Gaussian sigma against projected radius, from stacked annuli."""
    rad, sig, err = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        spec, rms, m = annulus_spectrum(c, a, b)
        p, e, _ = fit_gaussian(c["vel"], spec, rms)
        rad.append(float(np.mean(c["radius"][m])))
        sig.append(abs(p[2]))
        err.append(float(e[2]))
    return np.array(rad), np.array(sig), np.array(err)


def expansion(c, edges=EDGES):
    """v_exp, R_out and the age, from the sigma(R) law."""
    rad, sig, err = sigma_profile(c, edges)
    p, cov = curve_fit(sigma_law, rad, sig, p0=[sig[0], 1.0], sigma=err,
                       absolute_sigma=True)
    e = np.sqrt(np.diag(cov))
    chi2 = np.sum(((sigma_law(rad, *p) - sig) / err) ** 2) / (len(rad) - 2)
    sigma0, rout = p
    # A flat-topped profile of half-width w has sigma = w/sqrt(3).
    vexp = np.sqrt(3.0) * sigma0
    evexp = np.sqrt(3.0) * e[0]
    rout_au = (rout * u.arcsec * DISTANCE).to(u.au, u.dimensionless_angles())
    erout_au = (e[1] * u.arcsec * DISTANCE).to(u.au, u.dimensionless_angles())
    age = (rout_au / (vexp * u.km / u.s)).to(u.yr)
    eage = age * np.hypot(e[1] / rout, evexp / vexp)
    return dict(rad=rad, sigma=sig, esigma=err, sigma0=sigma0,
                esigma0=e[0], rout=rout, erout=e[1], chi2=chi2,
                vexp=vexp, evexp=evexp, rout_au=rout_au.value,
                erout_au=erout_au.value, age=age.value, eage=eage.value)


def pv(c, pa_deg, halfwidth=0.25, step=0.1, extent=0.9):
    """Position-velocity cut along ``pa_deg``, averaged over ``halfwidth``."""
    cy, cx = c["centre"]
    ny, nx = c["data"].shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    t = np.radians(pa_deg)
    along = (-(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)) * c["pix"]
    across = np.abs((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) * c["pix"]
    offsets = np.arange(-extent, extent + 0.5 * step, step)
    out = np.full((len(c["vel"]), len(offsets)), np.nan)
    for j, s in enumerate(offsets):
        m = (np.abs(along - s) < 0.5 * step) & (across < halfwidth)
        if m.any():
            out[:, j] = np.nanmean(c["data"][:, m], axis=1)
    return out, offsets


# --------------------------------------------------------------- outputs

def write_map(name, data, c, bunit, comment=""):
    hdr = c["wcs"].to_header()
    hdr["BUNIT"] = bunit
    hdr["BMAJ"] = c["hdr"]["BMAJ"]
    hdr["BMIN"] = c["hdr"]["BMIN"]
    hdr["BPA"] = c["hdr"].get("BPA", 0.0)
    if comment:
        hdr["COMMENT"] = comment
    path = os.path.join(OUTDIR, name)
    fits.PrimaryHDU(data.astype("float32"), hdr).writeto(path, overwrite=True)
    return path


def figure(cubes, results, snr):
    fig = plt.figure(figsize=(13.5, 7.2))
    ref = cubes[LINES[0]] if LINES[0] in cubes else cubes[list(cubes)[0]]
    refname = ref["name"]

    # a: the line narrows outward
    ax = fig.add_subplot(2, 3, 1)
    for (a, b), col in zip([(0.0, 0.15), (0.45, 0.60)], ["#d62728", "#1f77b4"]):
        spec, _, _ = annulus_spectrum(ref, a, b)
        ax.step(ref["vel"], spec / np.nanmax(spec), where="mid", color=col,
                lw=1.1, label=r"$%.2f<R<%.2f^{\prime\prime}$" % (a, b))
    ax.axvline(V_SYS, color="0.5", lw=0.8, ls=":")
    ax.set_xlim(-220, 300)
    ax.set_xlabel(r"$v_{\rm LSR}$ (km s$^{-1}$)")
    ax.set_ylabel("normalised %s" % label_of(refname))
    ax.legend(fontsize=8)
    ax.set_title("the line narrows outward", fontsize=10)

    # b: shape of the central profile
    ax = fig.add_subplot(2, 3, 2)
    spec, rms, _ = annulus_spectrum(ref, 0.0, EDGES[1])
    pg, _, x2g = fit_gaussian(ref["vel"], spec, rms)
    pe, ee, x2e = fit_expanding(ref["vel"], spec, rms)
    ok = np.abs(ref["vel"] - V_SYS) < V_FIT
    ax.step(ref["vel"], spec, where="mid", color="0.35", lw=1.0,
            label=r"data, $R<%.2f^{\prime\prime}$" % EDGES[1])
    ax.plot(ref["vel"][ok], gaussian(ref["vel"][ok], *pg), color="#1f77b4",
            lw=1.4, label=r"Gaussian, $\chi^2_\nu=%.2f$" % x2g)
    ax.plot(ref["vel"][ok], expanding(ref["vel"][ok], *pe), color="#d62728",
            lw=1.4, label=r"expansion, $v_{\rm exp}=%.0f$, $\chi^2_\nu=%.2f$"
            % (pe[2], x2e))
    ax.axvspan(pe[1] - pe[2], pe[1] + pe[2], color="#d62728", alpha=0.07)
    ax.set_xlim(-220, 300)
    ax.set_xlabel(r"$v_{\rm LSR}$ (km s$^{-1}$)")
    ax.set_ylabel("$T_B$ (K)")
    ax.legend(fontsize=8)
    ax.set_title("flat-topped, not Gaussian", fontsize=10)

    # c: sigma(R)
    ax = fig.add_subplot(2, 3, 3)
    for name, res in results.items():
        col = COLORS.get(name, "0.4")
        ax.errorbar(res["rad"], res["sigma"], yerr=res["esigma"], fmt="o",
                    ms=4, color=col,
                    label=r"%s: $v_{\rm exp}=%.0f$" % (label_of(name),
                                                       res["vexp"]))
        xs = np.linspace(0, res["rout"] * 0.999, 200)
        ax.plot(xs, sigma_law(xs, res["sigma0"], res["rout"]), color=col,
                lw=1.1, alpha=0.8)
    ax.set_xlabel("projected radius (arcsec)")
    ax.set_ylabel(r"line $\sigma_v$ (km s$^{-1}$)")
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 95)
    ax.legend(fontsize=8)
    ax.set_title(r"$\sigma(R)=\sigma_0\sqrt{1-(R/R_{\rm out})^2}$", fontsize=10)

    # d, e: moment 1 and moment 2
    mom0, mom1, mom2, good, _ = moments(ref, snr)
    half = ref["data"].shape[1] / 2.0 * ref["pix"]
    ext = [half, -half, -half, half]
    grad = velocity_gradient(ref, mom0, mom1, good)
    for i, (arr, title, cmap, lo, hi) in enumerate(
            [(mom1, "%s moment 1" % label_of(refname), "RdBu_r", 20, 65),
             (mom2, "%s moment 2" % label_of(refname), "magma", 30, 85)]):
        ax = fig.add_subplot(2, 3, 4 + i)
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                       extent=ext)
        ax.contour(mom0, levels=np.nanmax(mom0) * np.array([0.2, 0.5, 0.8]),
                   colors="k", linewidths=0.6, extent=ext)
        ax.set_xlim(1.0, -1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel(r"$\Delta$RA (arcsec, E left)")
        ax.set_ylabel(r"$\Delta$Dec (arcsec)")
        plt.colorbar(im, ax=ax, label="km s$^{-1}$")
        ax.set_title(title, fontsize=10)
        if i == 0:
            for pa_deg, col, lab in [
                    (grad[1], "k", r"$\nabla v$, PA %.0f$^\circ$" % grad[1]),
                    (PA_ARC, "#2ca02c",
                     r"arc axis, PA %.0f$^\circ$" % PA_ARC)]:
                t = np.radians(pa_deg)
                ax.plot([0.9 * np.sin(t), -0.9 * np.sin(t)],
                        [0.9 * np.cos(t), -0.9 * np.cos(t)], color=col,
                        lw=1.4, ls="--", label=lab)
            ax.legend(fontsize=7.5, loc="lower left")

    # f: position-velocity along the gradient
    ax = fig.add_subplot(2, 3, 6)
    img, offsets = pv(ref, grad[1])
    im = ax.imshow(img, origin="lower", aspect="auto", cmap="inferno",
                   extent=[offsets[0], offsets[-1], ref["vel"][-1],
                           ref["vel"][0]], vmin=0)
    ax.set_ylim(-180, 260)
    ax.set_xlabel(r"offset along PA %.0f$^\circ$ (arcsec)" % grad[1])
    ax.set_ylabel(r"$v_{\rm LSR}$ (km s$^{-1}$)")
    plt.colorbar(im, ax=ax, label="$T_B$ (K)")
    ax.set_title("position-velocity along the gradient", fontsize=10)

    vlo = min(r["vexp"] for r in results.values())
    vhi = max(r["vexp"] for r in results.values())
    fig.suptitle("MUBLO kinematics: the line width is an expansion, "
                 r"$v_{\rm exp}\simeq%.0f$--$%.0f$ km s$^{-1}$" % (vlo, vhi),
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIGDIR, "MUBLO_kinematics")
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--lines", default=",".join(LINES),
                    help="comma-separated matched-cube names to measure")
    ap.add_argument("--snr", type=float, default=5.0,
                    help="moment-0 S/N a pixel needs to enter the moment maps")
    ap.add_argument("--arc-radius", type=float, default=0.33,
                    help="continuum arc radius in arcsec, for the second age")
    args = ap.parse_args()
    names = [n for n in args.lines.split(",") if n]

    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)

    cubes, results = {}, {}
    for name in names:
        path = os.path.join(MATCHED, "%s_matched.fits" % name)
        if not os.path.exists(path):
            print("=== %s: no matched cube, skipping" % name)
            continue
        cubes[name] = load(name)
        results[name] = expansion(cubes[name])
    if not results:
        print("no cubes to measure")
        return

    print("=== central profile: expansion against a Gaussian")
    print("   %-10s %9s %10s %7s %9s %9s"
          % ("line", "v_exp", "p", "v0", "chi2 exp", "chi2 gauss"))
    for name, c in cubes.items():
        spec, rms, _ = annulus_spectrum(c, 0.0, EDGES[1])
        pg, _, x2g = fit_gaussian(c["vel"], spec, rms)
        pe, ee, x2e = fit_expanding(c["vel"], spec, rms)
        print("   %-10s %4.0f+/-%-3.0f %5.2f+/-%-4.2f %+6.1f %8.2f %10.2f"
              % (name, pe[2], ee[2], pe[3], ee[3], pe[1], x2e, x2g))
    print("   p = 0 is a thin shell, p = 1 a filled sphere; large p is")
    print("   indistinguishable from the Gaussian a turbulent line would give.")

    print("\n=== sigma(R) and the expansion it implies")
    for name, r in results.items():
        print("   %s" % label_of(name))
        print("      sigma measured: %s"
              % "  ".join("%.0f" % s for s in r["sigma"]))
        print("      sigma model   : %s"
              % "  ".join("%.0f" % s
                          for s in sigma_law(r["rad"], r["sigma0"], r["rout"])))
        print("      sigma_0 %5.1f +/- %.1f km/s   R_out %5.2f +/- %.2f\"  "
              "chi2r %.2f" % (r["sigma0"], r["esigma0"], r["rout"],
                              r["erout"], r["chi2"]))
        print("      v_exp = sqrt(3) sigma_0 = %.0f +/- %.0f km/s"
              % (r["vexp"], r["evexp"]))
        print("      R_out = %.0f +/- %.0f au  ->  t = R/v = %.0f +/- %.0f yr"
              % (r["rout_au"], r["erout_au"], r["age"], r["eage"]))

    print("\n=== age against the continuum arc at %.2f\"" % args.arc_radius)
    arc_au = (args.arc_radius * u.arcsec * DISTANCE).to(
        u.au, u.dimensionless_angles())
    print("   the arc sits at %.0f au; if it is the leading edge," % arc_au.value)
    for name, r in results.items():
        t = (arc_au / (r["vexp"] * u.km / u.s)).to(u.yr)
        print("      %-10s %.0f au / %3.0f km/s = %3.0f yr"
              % (name, arc_au.value, r["vexp"], t.value))

    print("\n=== velocity gradient")
    for name, c in cubes.items():
        mom0, mom1, mom2, good, rms = moments(c, args.snr)
        mag, pa_deg, err = velocity_gradient(c, mom0, mom1, good)
        print("   %-10s %5.1f +/- %.1f km/s/arcsec toward PA %3.0f deg  "
              "(%.0f km/s across 0.66\")" % (name, mag, err, pa_deg, mag * 0.66))
    print("   a bow shock predicts a gradient along PA %.0f deg, the axis from"
          % PA_ARC)
    print("   the interior continuum source through the arc.")

    print("\n=== writing maps to %s" % OUTDIR)
    n = 0
    for name, c in cubes.items():
        mom0, mom1, mom2, good, rms = moments(c, args.snr)
        write_map("%s_mom0.fits" % name, np.where(good, mom0, np.nan), c,
                  "K km/s", "moment 0 over |v-%.0f| < %.0f km/s"
                  % (V_SYS, V_WINDOW))
        write_map("%s_mom1.fits" % name, mom1, c, "km/s",
                  "intensity-weighted velocity, masked below %.0f sigma"
                  % args.snr)
        write_map("%s_mom2.fits" % name, mom2, c, "km/s",
                  "velocity dispersion; noise-biased where faint, see "
                  "sigma(R) for the unbiased profile")
        n += 3
    print("   %d maps" % n)

    print("\n=== figure")
    print("   wrote %s.{png,pdf}" % figure(cubes, results, args.snr))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
How dense can the medium around the MUBLO be without the expanding material having swept up a detectable amount of
ambient (Galactic Centre) gas?

If the ejecta have swept up the ambient medium out to their outer radius R, the swept-up mass is
M_sw = (4/3) pi R^3 n(H2) mu m_H (mu = 2.8 per H2).  If that gas kept the ambient chemistry, it carries
N_X = X_amb M_sw / (mu m_H) molecules of each species X, moving with the shell.  For each species whose ambient
abundance has been measured, this script measures the MUBLO's line emission in a 0.7" aperture and converts it to
the largest M_sw, and so n(H2), that ambient-composition gas could have without exceeding it.  The 0.7" aperture
contains the whole beam-convolved shell (R_out = 3896 au = 0.475", beam 0.25").

Inputs
* The 18" wide-field cubes of species_matched_filter.py (work/species_filter/wide/B3_spw*_wide.npy: 0.25" beam,
  0.05" pixels, K, per-pixel line-free median removed).  All lines used here are in Band 3.
* Ambient columns from ambient_ratios.py (ACES, annulus 10-50", |v - 45| < 60 km/s, thin LTE at 11.6 K; HCN is
  H13CN x 25) and N(H2) = 3.77e22 cm^-2, the median of the HiGAL "source only" 36" column map in the same annulus.
  X_amb = N_X / N(H2).  The Herschel column counts gas at all velocities on the line of sight, so X_amb may be low
  for the gas at the MUBLO velocity; the density limits scale as 1 / X_amb.
* R_out = 3896 au from the shell + envelope dust fit at 15 K (work/density_models/fit_results.pkl).  For a fixed
  mass limit, n_max scales as R^-3.

Velocity windows.  The ambient cloud fills v_LSR = -60..+75 km/s with narrow emission and resolved-out negative
bowls, which cancel broad emission in a sum over the whole line.  Only BLUE = (-140, -40) and RED = (75, 230) km/s
are used.  The fraction of a co-moving shell's emission that falls in them is the fraction of the CS 2-1 emission
that does (F_WIN, computed over the channels each line's cube covers).  For a thin shell expanding at V the profile
is a box of half-width V; the box fractions for V = 60, 100 and 130 km/s are the systematic range.

Noise.  The same aperture is placed on a 0.5" grid at 2-8" from the MUBLO (about 750 positions; neighbouring
apertures overlap, so they are not independent) and sigma is 1.4826 x the median absolute deviation of the sums.
This includes cloud emission and imaging residuals, which exceed the thermal noise for HCN, SiO and CS.

HCN 1-0 in the line wings (hcn_wing).  HCN is the one ambient tracer measured in a window: the red-wing sum is
about 5 sigma against the field.  Its distribution is compared with CS 2-1 in the same window: aperture sums inside
0.3" and in 0.3-0.7", and three shape statistics within 1" (flux-weighted mean radius, fraction of the flux inside
0.3", centroid).  The null is "HCN distributed like CS": the CS map scaled to the HCN flux plus a noise patch cut
from the HCN map at an off-source position (about 4700 overlapping patches, of order 35 independent ones).  Ratios
N(HCN)/N(CS) use thin LTE at the species-filter T_ex and the same CS opacity factor as tab_limits.tex.

Outputs: work/swept_up/limits.json, png_figures/hcn_wing_morphology.png and a printed table.
"""
import json
import os
import pickle
import sys

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import molecules as mol  # noqa: E402

OUT = os.path.join(config.WORKROOT, "swept_up")
FIG = os.path.join(config.ROOT, "png_figures")
SPECIES_COMBINED = os.path.join(config.WORKROOT, "species_filter", "species_combined.ecsv")
WIDE = os.path.join(config.WORKROOT, "species_filter", "wide")
AMBIENT = os.path.join(config.WORKROOT, "aces", "ambient_ratios.json")
NH2_AMB = 3.77e22                 # cm^-2, HiGAL source-only column, median over the 10-50" annulus
VSYS = 45.0
C_KMS = 299792.458
PIX = 0.05                        # arcsec
R_AP = 0.7                        # arcsec
R_OFF = (2.0, 8.0)                # arcsec, annulus of off-source aperture centres
OFF_STEP = 10                     # pixels between off-source centres
WINDOWS = {"blue": (-140.0, -40.0), "red": (75.0, 230.0), "core": (-40.0, 75.0), "total": (-250.0, 330.0)}
DIST_AU = 8200.0
AU_CM = 1.495978707e13
ARCSEC2_CM2 = (DIST_AU * AU_CM) ** 2
MU, MH, MSUN = 2.8, 1.6735575e-24, 1.98847e33
TEX = (8.0, 11.584, 20.0, 40.0)
WING = {"red": (75.0, 230.0), "red_75_150": (75.0, 150.0), "blue": (-140.0, -40.0)}
RINGS = ((0.0, 0.3), (0.3, 0.7), (0.0, 0.7))
HALF = 24                         # half-size (pixels) of the patches used in the morphology test (1.2")
# line key -> ambient-column species
SPECIES = {"CS21": "CS", "SO32": "SO", "HCN10": "HCN", "HNCO404": "HNCO", "SiO21": "SiO",
           "HC3N1110": "HC3N", "H13COp10": "H13CO+", "HN13C10": "HN13C"}


def line_info(key):
    for row in mol.LINES:
        if row[0] == key:
            return dict(species=row[1], freq=row[2], eupper=row[3], loga=row[4], gu=row[5])
    raise KeyError(key)


def band3_axes():
    out = {}
    for label, path in mmc._cube_paths().items():
        if label.startswith("B3"):
            h = fits.getheader(path)
            out[label] = (h["CRVAL3"] + (np.arange(h["NAXIS3"]) + 1 - h["CRPIX3"]) * h["CDELT3"]) / 1e9
    return out


def wide_cube(key, axes):
    f0 = line_info(key)["freq"]
    for label, nu in axes.items():
        if nu.min() < f0 < nu.max():
            path = os.path.join(WIDE, label.replace(" ", "_") + "_wide.npy")
            if not os.path.exists(path):
                raise FileNotFoundError("%s: run species_matched_filter.py first to build the wide cubes" % path)
            v = C_KMS * (1.0 - nu / f0)
            return np.load(path, mmap_mode="r"), v
    raise ValueError("%s is not in a Band 3 window" % key)


def aperture_maps(cube, v, windows):
    """Aperture sum (K km/s arcsec^2) at every position, for each velocity window, and the velocity range covered."""
    n = int(np.ceil(R_AP / PIX))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    disk = (np.hypot(dx, dy) * PIX < R_AP).astype(float)
    dv = abs(np.median(np.diff(v)))
    maps, cover = {}, {}
    for name, (a, b) in windows.items():
        sel = np.where((v > a) & (v < b))[0]
        if sel.size == 0:
            maps[name], cover[name] = None, (np.nan, np.nan)
            continue
        m = np.asarray(cube[sel.min():sel.max() + 1], dtype=float).sum(axis=0) * dv
        maps[name] = fftconvolve(m, disk, mode="same") * PIX ** 2
        cover[name] = (float(v[sel].min()), float(v[sel].max()))
    return maps, cover


def field_stats(ap):
    ny, nx = ap.shape
    yy, xx = np.indices(ap.shape)
    cy, cx = ny / 2 - 0.5, nx / 2 - 0.5
    r = np.hypot(xx - cx, yy - cy) * PIX
    grid = np.zeros(ap.shape, bool)
    grid[::OFF_STEP, ::OFF_STEP] = True
    off = ap[grid & (r > R_OFF[0]) & (r < R_OFF[1])]
    on = float(ap[ny // 2, nx // 2])   # pixel (180, 180) is the MUBLO position to 0.025"
    med = float(np.median(off))
    sig = float(1.4826 * np.median(np.abs(off - med)))
    return dict(on=on - med, sigma=sig, snr=(on - med) / sig, p_field=float((off - med >= on - med).mean()),
                n_off=int(off.size))


def box_fraction(vexp, covered):
    """Fraction of a thin shell's box profile (v_sys +- vexp) inside the blue and red windows, as covered."""
    tot = 0.0
    for name in ("blue", "red"):
        a, b = covered[name]
        if np.isfinite(a):
            tot += max(0.0, min(vexp, b - VSYS) - max(-vexp, a - VSYS))
    return tot / (2.0 * vexp)


def window_map(cube, v, a, b):
    """Integrated intensity (K km/s) over a < v < b, minus the median over the off-source annulus."""
    dv = abs(np.median(np.diff(v)))
    sel = np.where((v > a) & (v < b))[0]
    m = np.asarray(cube[sel.min():sel.max() + 1], dtype=float).sum(axis=0) * dv
    yy, xx = np.indices(m.shape)
    r = np.hypot(xx - (m.shape[1] / 2 - 0.5), yy - (m.shape[0] / 2 - 0.5)) * PIX
    return m - np.median(m[(r > R_OFF[0]) & (r < R_OFF[1])])


def ring_sum(m, rin, rout):
    """Sum over rin <= r < rout at every position (K km/s arcsec^2) and its field statistics."""
    n = int(np.ceil(rout / PIX))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(dx, dy) * PIX
    ap = fftconvolve(m, ((rr >= rin) & (rr < rout)).astype(float), mode="same") * PIX ** 2
    return field_stats(ap)


def sector_sums(m, rin=0.3, rout=0.7, width=45.0):
    """Sums over 45-degree sectors of the rin-rout annulus (PA east of north), with field statistics."""
    n = int(np.ceil(rout / PIX))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(dx, dy) * PIX
    pa = np.degrees(np.arctan2(-dx, dy)) % 360.0      # x increases to the west on the sky grid
    out = {}
    for p0 in np.arange(0.0, 360.0, width):
        k = ((rr >= rin) & (rr < rout) & (((pa - p0 + width / 2) % 360.0) < width)).astype(float)
        # fftconvolve flips the kernel; flip it back so the sector keeps its orientation
        ap = fftconvolve(m, k[::-1, ::-1], mode="same") * PIX ** 2
        out["%.0f" % p0] = field_stats(ap)
    return out


def shape_stats(p, rp, xa, ya):
    a = rp < 1.0
    tot = p[a].sum()
    return np.array([(p[a] * rp[a]).sum() / tot, p[rp < 0.3].sum() / tot,
                     (p[a] * xa[a]).sum() / tot, (p[a] * ya[a]).sum() / tot])


def hcn_wing(axes):
    """HCN 1-0 against CS 2-1 in the line wings: ring sums, ratios and the morphology test."""
    from astropy.table import Table
    import isotopologue_matched_filter as imf
    tex = float(imf.TEX)
    mf = Table.read(SPECIES_COMBINED)
    tfac = float(mf["ratio_CS_ul3_thin"][0] / mf["ratio_CS_ul3_tau"][0])
    kconv = (mol.column_from_w_thin(line_info("HCN10"), 1.0, tex)
             / mol.column_from_w_thin(line_info("CS21"), 1.0, tex)) / tfac
    hc, hv = wide_cube("HCN10", axes)
    cc, cv = wide_cube("CS21", axes)
    out = dict(tex=tex, tau_factor=tfac, n_per_w_ratio=kconv, windows={})
    yy, xx = np.indices((2 * HALF + 1, 2 * HALF + 1))
    rp = np.hypot(xx - HALF, yy - HALF) * PIX
    xa, ya = (xx - HALF) * -PIX, (yy - HALF) * PIX
    maps = {}
    for name, (a, b) in WING.items():
        h, c = window_map(hc, hv, a, b), window_map(cc, cv, a, b)
        maps[name] = (h, c)
        rings = {}
        for rin, rout in RINGS:
            sh, sc = ring_sum(h, rin, rout), ring_sum(c, rin, rout)
            rings["%.1f-%.1f" % (rin, rout)] = dict(
                W_hcn=sh["on"], sig_hcn=sh["sigma"], snr_hcn=sh["snr"], W_cs=sc["on"], sig_cs=sc["sigma"],
                ratio=sh["on"] / sc["on"] * kconv, ratio_err=sh["sigma"] / sc["on"] * kconv,
                ratio_ul3=(max(sh["on"], 0.0) + 3 * sh["sigma"]) / sc["on"] * kconv)
        cy, cx = h.shape[0] // 2, h.shape[1] // 2
        h0 = h[cy - HALF:cy + HALF + 1, cx - HALF:cx + HALF + 1]
        c0 = c[cy - HALF:cy + HALF + 1, cx - HALF:cx + HALF + 1]
        scale = h0[rp < 1].sum() / c0[rp < 1].sum()
        obs, cs_shape = shape_stats(h0, rp, xa, ya), shape_stats(c0, rp, xa, ya)
        r = np.hypot(*np.indices(h.shape) - (h.shape[0] / 2 - 0.5)) * PIX
        cand = [(y, x) for y in range(HALF + 2, h.shape[0] - HALF - 2, 4)
                for x in range(HALF + 2, h.shape[1] - HALF - 2, 4) if R_OFF[0] + 0.6 < r[y, x] < R_OFF[1] + 0.5]
        sims = np.array([shape_stats(scale * c0 + h[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1], rp, xa, ya)
                         for y, x in cand])
        off_obs, off_sim = np.hypot(obs[2], obs[3]), np.hypot(sims[:, 2], sims[:, 3])
        sectors = dict(hcn=sector_sums(h), cs=sector_sums(c))
        area_off = np.pi * ((R_OFF[1] + 0.5) ** 2 - (R_OFF[0] + 0.6) ** 2)
        out["windows"][name] = dict(
            rings=rings, sectors=sectors, n_null=len(cand), n_indep=area_off / (2 * HALF * PIX) ** 2,
            hcn=dict(mean_r=obs[0], f03=obs[1], x=obs[2], y=obs[3], offset=off_obs),
            cs=dict(mean_r=cs_shape[0], f03=cs_shape[1], x=cs_shape[2], y=cs_shape[3]),
            null=dict(mean_r=(sims[:, 0].mean(), sims[:, 0].std()), f03=(sims[:, 1].mean(), sims[:, 1].std()),
                      offset=(off_sim.mean(), off_sim.std())),
            p=dict(mean_r=float((sims[:, 0] >= obs[0]).mean()), f03=float((sims[:, 1] <= obs[1]).mean()),
                   offset=float((off_sim >= off_obs).mean())))
    wing_figure(maps, out)
    return out


def wing_figure(maps, out):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    h, c = maps["red_75_150"]
    cy, cx = h.shape[0] // 2, h.shape[1] // 2
    n = 36                                        # 1.8" half-width
    sl = (slice(cy - n, cy + n + 1), slice(cx - n, cx + n + 1))
    ext = [(n + 0.5) * PIX, -(n + 0.5) * PIX, -(n + 0.5) * PIX, (n + 0.5) * PIX]
    yy, xx = np.indices(h.shape)
    r = np.hypot(xx - (h.shape[1] / 2 - 0.5), yy - (h.shape[0] / 2 - 0.5)) * PIX
    off = (r > R_OFF[0]) & (r < R_OFF[1])
    sh, sc = (1.4826 * np.median(np.abs(m[off] - np.median(m[off]))) for m in (h, c))
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, m, s, lab in ((axs[0], c, sc, "CS 2-1"), (axs[1], h, sh, "HCN 1-0")):
        im = ax.imshow(m[sl] / s, origin="lower", cmap="RdBu_r", vmin=-8, vmax=8, extent=ext)
        ax.contour(m[sl] / s, [3, 5, 8, 16], colors="k", linewidths=0.7, origin="lower", extent=ext)
        ax.contour(c[sl] / sc, [0.5 * np.nanmax(c[sl] / sc)], colors="lime", linewidths=1.0, origin="lower", extent=ext)
        ax.add_patch(plt.Circle((0, 0), 0.3, fill=False, ec="0.3", ls=":"))
        ax.add_patch(plt.Circle((0, 0), 0.7, fill=False, ec="0.3", ls=":"))
        ax.set_title("%s, +75 to +150 km/s (S/N)" % lab, fontsize=9)
        ax.set_xlabel("RA offset (arcsec)")
        plt.colorbar(im, ax=ax, fraction=0.046)
    axs[0].set_ylabel("Dec offset (arcsec)")
    rb = np.arange(0, 1.5, 0.1)
    for m, s, col, lab in ((c, sc, "k", "CS 2-1"), (h, sh, "C3", "HCN 1-0")):
        prof = np.array([m[(r >= a) & (r < a + 0.1)].mean() for a in rb])
        axs[2].plot(rb + 0.05, prof / prof.max(), "-o", color=col, ms=3, label=lab)
    axs[2].axhline(0, color="0.6", lw=0.5)
    axs[2].set_xlabel("r (arcsec)")
    axs[2].set_ylabel("azimuthal mean / peak")
    axs[2].legend(fontsize=8)
    axs[2].set_title("radial profiles, +75 to +150 km/s", fontsize=9)
    # aperture spectra
    import matplotlib.ticker  # noqa: F401
    for key, scale, col in (("CS21", None, "k"), ("HCN10", 1.0, "C3")):
        cube, v = wide_cube(key, band3_axes())
        sub = np.asarray(cube[:, cy - 15:cy + 16, cx - 15:cx + 16], dtype=float)
        ry, rx = np.indices(sub.shape[1:])
        spec = sub[:, np.hypot(rx - 15, ry - 15) * PIX < R_AP].sum(axis=1) * PIX ** 2
        o = np.argsort(v)
        v, spec = v[o], spec[o]
        nb = len(v) // 6 * 6
        vb, sb = v[:nb].reshape(-1, 6).mean(1), spec[:nb].reshape(-1, 6).mean(1)
        f = out["windows"]["red"]["rings"]["0.0-0.7"]
        fac = f["W_hcn"] / f["W_cs"] if scale is None else 1.0
        axs[3].step(vb, sb * fac, where="mid", color=col,
                    label=("CS 2-1 x %.2f" % fac) if scale is None else "HCN 1-0")
    for nm, (a, b) in WINDOWS.items():
        if nm in ("blue", "red"):
            axs[3].axvspan(a, b, color="0.9", zorder=0)
    axs[3].axhline(0, color="0.6", lw=0.5)
    axs[3].set_xlim(-350, 450)
    axs[3].set_xlabel("v_LSR (km/s)")
    axs[3].set_ylabel("K arcsec$^2$ (0.7\" aperture)")
    axs[3].legend(fontsize=8)
    axs[3].set_title("0.7\" aperture spectra (grey: windows used)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hcn_wing_morphology.png"), dpi=110)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    amb = dict(json.load(open(AMBIENT))["columns"])
    fits_ = {(f["family"], f["t0"]): f for f in
             pickle.load(open(os.path.join(config.WORKROOT, "density_models", "fit_results.pkl"), "rb"))["fits"]}
    r_out = float(fits_[("shell_env", 15.0)]["r_out"])
    m_per_n = 4.0 / 3.0 * np.pi * (r_out * AU_CM) ** 3 * MU * MH / MSUN
    axes = band3_axes()

    # CS 2-1 aperture profile, for the window fraction over each line's covered range
    cs_cube, cs_v = wide_cube("CS21", axes)
    cs_spec = np.asarray(cs_cube[:, 166:195, 166:195], dtype=float)
    yy, xx = np.indices(cs_spec.shape[1:])
    cs_prof = cs_spec[:, np.hypot(xx - 14.0, yy - 14.0) * PIX < R_AP].sum(axis=1)

    def cs_fraction(cover):
        tot = cs_prof[(cs_v > WINDOWS["total"][0]) & (cs_v < WINDOWS["total"][1])].sum()
        inwin = sum(cs_prof[(cs_v >= cover[w][0]) & (cs_v <= cover[w][1])].sum()
                    for w in ("blue", "red") if np.isfinite(cover[w][0]))
        return float(inwin / tot)

    summary = dict(r_out_au=r_out, r_ap_arcsec=R_AP, nh2_amb=NH2_AMB, swept_mass_per_n=m_per_n, windows=WINDOWS,
                   species={})
    print("R_out = %.0f au; M_sw = %.3g Msun x n(H2)/cm^-3" % (r_out, m_per_n))
    print("%-9s %7s %7s %7s | %6s %5s | %8s | %-27s | %-17s | %s" % (
        "line", "W_blue", "W_red", "W_win", "sigma", "S/N", "X_amb", "M_lim (Msun) Tex 8/12/20/40",
        "n_max Tex 12/20", "F_win CS, box 60/100/130"))
    for key, sp in SPECIES.items():
        cube, v = wide_cube(key, axes)
        maps, cover = aperture_maps(cube, v, WINDOWS)
        maps["win"] = maps["blue"] + maps["red"]
        st = {name: field_stats(m) for name, m in maps.items() if m is not None}
        f_cs = cs_fraction(cover)
        f_box = {vv: box_fraction(vv, cover) for vv in (60.0, 100.0, 130.0)}
        w, sg = st["win"]["on"], st["win"]["sigma"]
        w_lim = max(w, 0.0) + 3.0 * sg
        x_amb = amb[sp] / NH2_AMB
        info = line_info(key)
        by_tex = {}
        for tex in TEX:
            per_w = mol.column_from_w_thin(info, 1.0, tex) * ARCSEC2_CM2 / x_amb * MU * MH / MSUN  # Msun per W
            by_tex[str(tex)] = dict(M_meas=w / f_cs * per_w, M_lim=w_lim / f_cs * per_w,
                                    n_meas=w / f_cs * per_w / m_per_n, n_lim=w_lim / f_cs * per_w / m_per_n,
                                    n_lim_box={str(vv): w_lim / max(fb, 1e-3) * per_w / m_per_n
                                               for vv, fb in f_box.items()})
        summary["species"][key] = dict(stats=st, cover=cover, f_win_cs=f_cs,
                                       f_win_box={str(k): x for k, x in f_box.items()},
                                       x_amb=x_amb, w_lim=w_lim, by_tex=by_tex)
        print("%-9s %7.1f %7.1f %7.1f | %6.1f %5.1f | %8.2e | %6.3g %6.3g %6.3g %6.3g | %8.2e %8.2e | %.2f, %.2f/%.2f/%.2f" % (
            key, st["blue"]["on"], st["red"]["on"], w, sg, w / sg, x_amb,
            *[by_tex[str(t)]["M_lim"] for t in TEX], by_tex["11.584"]["n_lim"], by_tex["20.0"]["n_lim"],
            f_cs, *f_box.values()))
    print("\nper window (on - field median / field sigma (S/N, fraction of off positions >= on))")
    for key, d in summary["species"].items():
        print("%-9s " % key + "  ".join("%s %.0f/%.0f (%.1f, p=%.3f)" % (n, s["on"], s["sigma"], s["snr"], s["p_field"])
                                        for n, s in d["stats"].items())
              + "   covered %.0f..%.0f km/s" % (d["cover"]["blue"][0], d["cover"]["red"][1]))
    summary["hcn_wing"] = hw = hcn_wing(axes)
    print("\nHCN 1-0 against CS 2-1 in the wings: N(HCN)/N(CS) (CS opacity factor %.2f, T_ex %.1f K)" % (
        hw["tau_factor"], hw["tex"]))
    for name, d in hw["windows"].items():
        print("  %-11s " % name + "  ".join("%s\": HCN %.0f+-%.0f (%.1f) ratio %.3f+-%.3f" % (
            k, x["W_hcn"], x["sig_hcn"], x["snr_hcn"], x["ratio"], x["ratio_err"]) for k, x in d["rings"].items()))
        print("              <r> HCN %.2f vs CS-shaped null %.2f+-%.2f (p=%.4f); f(<0.3\") %.2f vs %.2f+-%.2f (p=%.4f); "
              "centroid offset %.2f\" (%.2f E, %.2f N), null %.2f (p=%.3f); %d null patches, ~%.0f independent" % (
                  d["hcn"]["mean_r"], *d["null"]["mean_r"], d["p"]["mean_r"], d["hcn"]["f03"], *d["null"]["f03"],
                  d["p"]["f03"], d["hcn"]["offset"], d["hcn"]["x"], d["hcn"]["y"], d["null"]["offset"][0],
                  d["p"]["offset"], d["n_null"], d["n_indep"]))
        print("              sectors 0.3-0.7\" (PA: HCN S/N / CS S/N) " + "  ".join(
            "%s: %.1f/%.1f" % (k, d["sectors"]["hcn"][k]["snr"], d["sectors"]["cs"][k]["snr"]) for k in d["sectors"]["hcn"]))
    with open(os.path.join(OUT, "limits.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()

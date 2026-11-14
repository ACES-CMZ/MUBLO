#!/usr/bin/env python3
"""
Run the density-structure model grid (density_models.py) and compare with the
0.25" matched-beam data.

For each density profile the gas mass is set so the model reproduces the Band 7
central flux density (13.9 mJy/beam), so the profiles are compared on shape
and on the predicted Band 3 and Band 9 fluxes, not on a free amplitude.  The
same model then gives CO and SO moment-0 profiles for each velocity field.

Usage:
    python run_density_models.py                  # baseline grid, T0 = 30 K
    python run_density_models.py --t0 15 --tag T15
Writes work/density_models/grid_<tag>.npz and png_figures/density_models_<tag>.{png,pdf}
"""
import argparse
import os
import pickle
import sys
import warnings
from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import density_models as dm  # noqa: E402

warnings.simplefilter("ignore")
OUTDIR = os.path.join(config.WORKROOT, "density_models")
FIGDIR = os.path.join(config.ROOT, "png_figures")
MATCHED = os.path.join(config.WORKROOT, "matched")
PEAK = SkyCoord(266.4906991 * u.deg, -28.9529382 * u.deg)
EDGES = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80])
RC = 0.5 * (EDGES[1:] + EDGES[:-1])
BANDS = {"B3": 92.72e9, "B7": 337.0e9, "B9": 641.0e9}
B7_PEAK = 13.9e-3                       # Jy/beam at the matched 0.25" beam
LINES = [("CO32", "co", 345.796), ("13CO32", "13co", 330.588), ("SO32", "so", 99.300),
         ("SO8877", "so", 344.311)]
V_SYS, V_WINDOW, V_LINEFREE = 45.0, 220.0, 250.0

DENSITIES = [
    dict(density="uniform", r_in=0.0, name="uniform"),
    dict(density="shell", r_in=2000.0, name="shell2000"),
    dict(density="shell", r_in=2500.0, name="shell2500"),
    dict(density="power", p=1.0, r_in=200.0, name="p1"),
    dict(density="power", p=1.5, r_in=200.0, name="p1.5"),
    dict(density="power", p=2.0, r_in=200.0, name="p2"),
    dict(density="power", p=3.0, r_in=200.0, name="p3"),
]
VELOCITIES = [
    dict(velocity="const", name="const"),
    dict(velocity="wind", wind_a=0.5, name="wind0.5"),
    dict(velocity="wind", wind_a=1.0, name="wind1"),
]


# ---------------------------------------------------------------- data
def centre_pix(wcs):
    return [float(a) for a in wcs.celestial.world_to_pixel(PEAK)]


def ring_profile(img, cx, cy, pix_arcsec=0.05):
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - cx, yy - cy) * pix_arcsec
    out = np.full(len(RC), np.nan)
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        m = (rr >= lo) & (rr < hi) & np.isfinite(img)
        if m.any():
            out[i] = img[m].mean()
    return out


def observed():
    obs = {}
    for b in BANDS:
        with fits.open(os.path.join(MATCHED, "cont_%s_matched.fits" % b)) as h:
            d = np.squeeze(h[0].data)
            cx, cy = centre_pix(WCS(h[0].header))
        obs["cont_" + b] = ring_profile(d, cx, cy)
    for name in ("SO32", "SO8877"):
        with fits.open(os.path.join(MATCHED, "%s_matched.fits" % name)) as h:
            cube = np.squeeze(h[0].data)
            hd = h[0].header
            cx, cy = centre_pix(WCS(hd).celestial)
        v = hd["CRVAL3"] + hd["CDELT3"] * (np.arange(cube.shape[0]) - (hd["CRPIX3"] - 1))
        off = np.abs(v - V_SYS) > V_LINEFREE
        base = np.nanmedian(cube[off], axis=0)
        sel = np.abs(v - V_SYS) <= V_WINDOW
        dv = abs(hd["CDELT3"])
        mom0 = np.nansum((cube[sel] - base), axis=0) * dv
        obs["mom0_" + name] = ring_profile(mom0, cx, cy)
        n = int(round(cx)), int(round(cy))
        obs["spec_" + name] = (v - V_SYS, cube[:, n[1], n[0]] - base[n[1], n[0]])
    return obs


# ---------------------------------------------------------------- run
def run_one(args):
    dens, vel, t0, tq = args
    kw = {**dens, **vel}
    kw["name"] = "%s|%s" % (dens["name"], vel["name"])
    base = dm.Model(**{k: v for k, v in kw.items()}, t0=t0, t_q=tq)
    mass = dm.fit_mass(base, BANDS["B7"], B7_PEAK)
    m = replace(base, mass=mass)
    res = dict(name=m.name, dens=dens["name"], vel=vel["name"], mass=mass, label=m.label(), model=asdict(m))
    c = 120
    for b, f in BANDS.items():
        im = dm.dust_image(m, f)
        res["cont_" + b] = dm.radial_profile(im, EDGES)
    r = np.arange(0.5, dm.R_MAX, 1.0)
    cum = np.cumsum(4 * np.pi * r ** 2 * m.n_h2(r))
    res["frac_inside"] = {k: float(cum[int(k) - 1] / cum[-1]) for k in (500, 1000, 2000, 2500)}
    res["n_peak"] = float(np.max(m.n_h2(r)))
    res["N_H2_centre"] = float(np.sum(m.n_h2(np.hypot(0.0, np.arange(-dm.R_MAX, dm.R_MAX, 5.0) + 2.5))) * 5.0 * dm.AU)
    for key, sp, f in LINES:
        mom0, spec, v = dm.line_moment0(m, sp, f)
        res["mom0_" + key] = dm.radial_profile(mom0, EDGES)
        res["spec_" + key] = (v, spec)
    print(m.name, "M=%.2f Msun" % mass, "B3/B9 centre: %.3e %.3e" % (res["cont_B3"][0], res["cont_B9"][0]),
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=30.0)
    ap.add_argument("--tq", type=float, default=0.0)
    ap.add_argument("--tag", default="T30")
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    jobs = [(d, v, a.t0, a.tq) for d in DENSITIES for v in VELOCITIES]
    with Pool(a.nproc) as p:
        out = p.map(run_one, jobs, chunksize=1)
    with open(os.path.join(OUTDIR, "grid_%s.pkl" % a.tag), "wb") as fh:
        pickle.dump(dict(runs=out, obs=observed(), edges=EDGES, t0=a.t0, tq=a.tq), fh)
    print("saved", len(out), "runs")


if __name__ == "__main__":
    main()

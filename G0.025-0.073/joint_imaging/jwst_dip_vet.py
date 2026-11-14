#!/usr/bin/env python3
"""
Vet the candidates from ``jwst_dip_search.py`` against the measured MUBLO hole.

For every candidate (dips by default; ``--kind bump`` mirrors the test for
positive excursions, as a null control) it measures

* ring profile of (I - local bg) out to 4 arcsec, and its match to the MUBLO
  profile measured the same way: amplitude scale ``amp`` (1 = MUBLO), Pearson
  ``corr`` and rms mismatch ``rel`` (fraction of the dip depth);
* azimuthal symmetry: the weakest of four quadrant means over the strongest
  (``qmin``, 1 = isotropic, <0 = a quadrant is not a dip) and the
  peak-to-peak of eight annulus sectors in units of the dip depth (``grad``;
  large for the edge of a nebula or a dust lane);
* F212N and F480M star counts within 2 arcsec against the 5-20 arcsec density,
  with the Poisson probability of seeing that few (``p212``, ``p480``).

Usage:  python jwst_dip_vet.py [--kind dip|bump] [--snr 5]
Writes work/dip_search/vetted_<kind>.ecsv
"""
import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from scipy.stats import poisson

import jwst_dip_search as ds

warnings.simplefilter('ignore')
CATDIR = '/orange/adamginsburg/jwst/gc-treasury/catalogs'
EDGES = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])   # arcsec
R_BG = (5.0, 10.0)
R_STAR = 2.0
R_FIELD = (5.0, 20.0)
HALF = int(np.ceil(R_FIELD[1] / ds.PIX))


def load_field(obs):
    """Residual image, validity mask (no NaN / spikes) and the WCS."""
    path = os.path.join(ds.PIPE, f'jw10678-{obs}_t001_nircam_{ds.SUFFIX.replace("f480m-merged", "clear-f480m-merged")}')
    with fits.open(path, memmap=True) as h:
        d = np.array(h['SCI'].data, dtype=np.float32)
        w = WCS(h['SCI'].header)
    bg = ds.block_stat(d, ds.nanmedian_rows)
    r = d - bg
    sig = ds.block_stat(r, ds.robust_std_rows)
    bad = ~np.isfinite(r) | (np.abs(r) > ds.CLIP * np.maximum(sig, 1e-3))
    bad = binary_dilation(bad, iterations=3)
    return d, ~bad, w


def profile(d, good, x, y):
    """Ring profile, bg, quadrant means and annulus sector spread around (x, y)."""
    h = int(np.ceil(R_BG[1] / ds.PIX))
    y0, x0 = max(y - h, 0), max(x - h, 0)
    cut = d[y0:y + h + 1, x0:x + h + 1]
    g = good[y0:y + h + 1, x0:x + h + 1] & np.isfinite(cut)
    yy, xx = np.indices(cut.shape)
    dy, dx = (yy + y0 - y) * ds.PIX, (xx + x0 - x) * ds.PIX
    rr = np.hypot(dx, dy)
    ann = g & (rr >= R_BG[0]) & (rr <= R_BG[1])
    if ann.sum() < 200:
        return None
    bg = np.median(cut[ann])
    prof = np.full(len(EDGES) - 1, np.nan)
    for i in range(len(prof)):
        m = g & (rr >= EDGES[i]) & (rr < EDGES[i + 1])
        if m.sum() > 0.5 * np.pi * (EDGES[i + 1] ** 2 - EDGES[i] ** 2) / ds.PIX ** 2:
            prof[i] = cut[m].mean() - bg
    return prof, bg, cut, g, dx, dy, rr


def shape_metrics(prof, bg, cut, g, dx, dy, rr, rad, sign=1):
    """Quadrant and sector measures at the detection radius ``rad``."""
    disk = g & (rr <= rad)
    ang = np.arctan2(dy, dx)
    dI = cut[disk].mean() - bg if disk.sum() else np.nan
    quad = []
    for k in range(4):
        lo = -np.pi + k * np.pi / 2
        m = disk & (ang >= lo) & (ang < lo + np.pi / 2)
        quad.append(cut[m].mean() - bg if m.sum() > 3 else np.nan)
    quad = np.array(quad)
    qmin = np.nanmin(sign * quad) / (sign * dI) if np.isfinite(dI) and dI != 0 else np.nan
    ann = g & (rr > 2.5 * rad) & (rr <= 5 * rad)
    sec = []
    for k in range(8):
        lo = -np.pi + k * np.pi / 4
        m = ann & (ang >= lo) & (ang < lo + np.pi / 4)
        sec.append(np.median(cut[m]) if m.sum() > 5 else np.nan)
    sec = np.array(sec)
    grad = (np.nanmax(sec) - np.nanmin(sec)) / abs(dI) if np.isfinite(dI) and dI != 0 else np.nan
    return qmin, grad


def star_counts(tree, xy0, rad):
    inner = len(tree.query_ball_point(xy0, rad))
    outer = len(tree.query_ball_point(xy0, R_FIELD[1])) - len(tree.query_ball_point(xy0, R_FIELD[0]))
    area_out = np.pi * (R_FIELD[1] ** 2 - R_FIELD[0] ** 2)
    return inner, outer / area_out * np.pi * rad ** 2


def make_tree(band, obs):
    path = os.path.join(CATDIR, f'{band}_merged_{obs}_indivexp_merged_m2_dao_basic_vetted.fits')
    if not os.path.exists(path):
        return None
    t = Table.read(path)
    flux = np.asarray(t['flux'], dtype=float)
    ok = np.isfinite(flux) & (flux > 0) & (np.asarray(t['nmatch_good'], dtype=float) >= 4)
    ok &= np.asarray(t['qfit'], dtype=float) < 0.5
    ok &= ~np.asarray(t['is_saturated'], dtype=bool)
    sc = SkyCoord(t['skycoord'][ok])
    return sc


def to_xy(sc, ra0, dec0):
    dx = (sc.ra.deg - ra0) * np.cos(np.deg2rad(dec0)) * 3600
    dy = (sc.dec.deg - dec0) * 3600
    return np.column_stack([dx, dy])


def vet_obs(args):
    obs, rows, sign, template = args
    d, good, w = load_field(obs)
    cats = {b: make_tree(b, obs) for b in ('f212n', 'f480m')}
    out = []
    for r in rows:
        x, y = int(r['x']), int(r['y'])
        res = profile(d, good, x, y)
        if res is None:
            continue
        prof, bg, cut, g, dx, dy, rr = res
        qmin, grad = shape_metrics(prof, bg, cut, g, dx, dy, rr, float(r['radius']), sign)
        row = dict(obs=obs, ra=float(r['ra']), dec=float(r['dec']), x=x, y=y, snr=float(r['snr']),
                   radius=float(r['radius']), dI=float(r['dI']), bg=float(bg), qmin=float(qmin), grad=float(grad),
                   star_sigma=float(r['star_sigma']))
        for i in range(len(prof)):
            row[f'p{i}'] = float(prof[i])
        for band, sc in cats.items():
            tag = 'p212' if band == 'f212n' else 'p480'
            if sc is None:
                row[tag], row['n' + tag[1:]], row['e' + tag[1:]] = np.nan, -1, np.nan
                continue
            xy = to_xy(sc, row['ra'], row['dec'])
            near = np.hypot(xy[:, 0], xy[:, 1]) < R_FIELD[1] + 1
            tree = cKDTree(xy[near])
            n0, e0 = star_counts(tree, [0, 0], R_STAR)
            row[tag] = float(poisson.cdf(n0, e0)) if e0 > 0 else np.nan
            row['n' + tag[1:]], row['e' + tag[1:]] = n0, e0
        out.append(row)
    return out


def template_profile():
    """MUBLO ring profile from o061, measured exactly as for the candidates."""
    d, good, w = load_field('o061')
    x, y = [int(round(float(a))) for a in w.world_to_pixel(ds.MUBLO)]
    res = profile(d, good, x, y)
    return res[0], res[1]


def score(t, template):
    """amp / corr / rel against the MUBLO ring profile (first 8 rings)."""
    P = np.array([[r[f'p{i}'] for i in range(len(template))] for r in t])
    amp = np.full(len(t), np.nan)
    corr = np.full(len(t), np.nan)
    rel = np.full(len(t), np.nan)
    for k, p in enumerate(P):
        m = np.isfinite(p)
        if m.sum() < 6:
            continue
        T = template[m]
        a = (p[m] @ T) / (T @ T)
        amp[k] = a
        corr[k] = np.corrcoef(p[m], T)[0, 1]
        rel[k] = np.sqrt(np.mean((p[m] - a * T) ** 2)) / abs(a * T.min()) if a != 0 else np.nan
    t['amp'], t['corr'], t['rel'] = amp, corr, rel
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='dip', choices=['dip', 'bump'])
    ap.add_argument('--snr', type=float, default=5.0)
    ap.add_argument('--nproc', type=int, default=8)
    a = ap.parse_args()
    sign = 1 if a.kind == 'dip' else -1
    tmpl, tbg = template_profile()
    print('MUBLO template (MJy/sr):', np.round(tmpl, 2), 'bg', round(float(tbg), 1), flush=True)
    t = Table.read(os.path.join(ds.OUTDIR, 'all_candidates.ecsv'))
    t = t[(t['kind'] == a.kind) & (np.abs(t['snr']) >= a.snr) & (t['star_sigma'] < 8)]
    if a.kind == 'bump':   # mirror: the control sees the same S/N distribution
        t['snr'] = -t['snr']
    print(len(t), a.kind, 'candidates to vet', flush=True)
    jobs = [(o, t[t['obs'] == o], sign, tmpl) for o in np.unique(t['obs'])]
    with Pool(a.nproc) as p:
        rows = [r for chunk in p.map(vet_obs, jobs, chunksize=1) for r in chunk]
    v = Table(rows=rows)
    v = score(v, sign * tmpl)
    v.meta['template'] = [float(x) for x in tmpl]
    v.write(os.path.join(ds.OUTDIR, f'vetted_{a.kind}.ecsv'), overwrite=True)
    print('wrote', len(v), flush=True)


if __name__ == '__main__':
    main()

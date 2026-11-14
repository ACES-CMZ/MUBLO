#!/usr/bin/env python3
"""
Injection-recovery for ``jwst_dip_search.py`` + ``jwst_dip_vet.py``.

MUBLO-shaped dips (the o061 ring profile, scaled so the central depth is
``frac`` x the local background) are added to the F480M residual mosaics at
random positions, and the search and the shape/symmetry cuts are run on the
result.  Reports, as a function of ``frac``, the fraction recovered by the
search (S/N >= SNR_MIN) and the fraction that also pass the MUBLO-like cuts.

Usage:  python jwst_dip_inject.py [--fields o061 o069 ...] [--n 12]
Writes work/dip_search/injection_recovery.ecsv
"""
import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
from astropy.table import Table, vstack
from scipy.ndimage import binary_dilation

import jwst_dip_search as ds
import jwst_dip_vet as vet

warnings.simplefilter('ignore')
FRACS = (0.15, 0.25, 0.4, 0.6)
FIELDS = ('o061', 'o064', 'o066', 'o069', 'o083', 'o085', 'o100', 'o111')
MATCH = 1.5   # arcsec


def template_shape(tmpl):
    """Profile vs radius normalised to 1 at the centre."""
    rc = 0.5 * (vet.EDGES[:-1] + vet.EDGES[1:])
    f = tmpl / tmpl[0]
    return rc, f


def inject(d, w, rng, tmpl, n):
    rc, f = template_shape(tmpl)
    bg = ds.block_stat(d, ds.nanmedian_rows)
    ny, nx = d.shape
    out = d.copy()
    truth = []
    pad = int(8 / ds.PIX)
    tries = 0
    while len(truth) < n * len(FRACS) and tries < 20000:
        tries += 1
        x, y = int(rng.integers(pad, nx - pad)), int(rng.integers(pad, ny - pad))
        cut = d[y - pad:y + pad + 1, x - pad:x + pad + 1]
        if np.isfinite(cut).mean() < 0.95 or not np.isfinite(bg[y, x]) or bg[y, x] <= 5:
            continue
        if any(np.hypot(x - tx, y - ty) * ds.PIX < 12 for tx, ty, _ in truth):
            continue
        frac = FRACS[len(truth) % len(FRACS)]
        yy, xx = np.indices(cut.shape)
        rr = np.hypot(xx - pad, yy - pad) * ds.PIX
        prof = np.interp(rr, rc, f, right=0.0)
        out[y - pad:y + pad + 1, x - pad:x + pad + 1] += (-frac * bg[y, x] * prof).astype(np.float32)
        truth.append((x, y, frac))
    return out, truth


def run_field(args):
    obs, n, seed, tmpl = args
    rng = np.random.default_rng(seed)
    d, good, w = vet.load_field(obs)
    dinj, truth = inject(d, w, rng, tmpl, n)
    # search on the injected array
    t = ds.search(obs, data=dinj, write=False)
    t = t[t['kind'] == 'dip']
    # good mask for the injected image, as in the search
    bg = ds.block_stat(dinj, ds.nanmedian_rows)
    r = dinj - bg
    sig = ds.block_stat(r, ds.robust_std_rows)
    ok = ~(~np.isfinite(r) | (np.abs(r) > ds.CLIP * np.maximum(sig, 1e-3)))
    ok = ~binary_dilation(~ok, iterations=3)
    rows = []
    for x, y, frac in truth:
        row = dict(obs=obs, x=x, y=y, frac=frac, found=False, snr=np.nan, passed=False)
        if len(t):
            sep = np.hypot(t['x'] - x, t['y'] - y) * ds.PIX
            k = int(np.argmin(sep))
            if sep[k] < MATCH:
                row['found'] = True
                row['snr'] = float(t['snr'][k])
                res = vet.profile(dinj, ok, int(t['x'][k]), int(t['y'][k]))
                if res is not None:
                    prof, bgl, cut, g, dx, dy, rr = res
                    qmin, grad = vet.shape_metrics(prof, bgl, cut, g, dx, dy, rr, float(t['radius'][k]))
                    m = np.isfinite(prof)
                    T = tmpl[m]
                    a = (prof[m] @ T) / (T @ T)
                    corr = np.corrcoef(prof[m], T)[0, 1]
                    rel = np.sqrt(np.mean((prof[m] - a * T) ** 2)) / abs(a * T.min()) if a else np.nan
                    row['passed'] = bool((row['snr'] <= -5) and 0.5 < a < 2 and corr > 0.9 and rel < 0.5
                                         and qmin > 0.4 and grad < 0.7)
                    row.update(amp=float(a), corr=float(corr), rel=float(rel), qmin=float(qmin), grad=float(grad))
        rows.append(row)
    print(obs, 'injected', len(truth), 'found', sum(r['found'] for r in rows),
          'passed', sum(r['passed'] for r in rows), flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fields', nargs='+', default=list(FIELDS))
    ap.add_argument('--n', type=int, default=12, help='injections per frac per field')
    ap.add_argument('--nproc', type=int, default=8)
    a = ap.parse_args()
    tmpl, _ = vet.template_profile()
    jobs = [(o, a.n, i, tmpl) for i, o in enumerate(a.fields)]
    with Pool(min(a.nproc, len(jobs))) as p:
        res = [r for ch in p.map(run_field, jobs, chunksize=1) for r in ch]
    t = Table(rows=res)
    t.write(os.path.join(ds.OUTDIR, 'injection_recovery.ecsv'), overwrite=True)
    for f in FRACS:
        m = t['frac'] == f
        print(f'frac {f:.2f}: n={m.sum()}  search-recovered {np.mean(t["found"][m]):.2f}  '
              f'pass cuts {np.mean(t["passed"][m]):.2f}')

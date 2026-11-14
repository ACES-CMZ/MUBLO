#!/usr/bin/env python3
"""
Search the JWST F480M star-subtracted mosaics for compact dips in the diffuse
emission like the one at the MUBLO.

The MUBLO shows up in the PSF-subtracted F480M residual as a ~1 arcsec dark
spot, about 25-40% below the local diffuse level.  This script runs a
multi-scale disk-minus-annulus filter over every field,

    dI(x; r) = mean(I in disk r) - mean(I in annulus 2.5 r .. 5 r),

normalised by the local scatter of dI (robust, estimated in blocks), and lists
local minima below -SNR_MIN.  The disk-minus-annulus is the matched filter for
a top-hat dip on a flat local background; the MUBLO profile is close enough to
that (dI = -8, -5.6, -3.5, -2.9 MJy/sr at r = 0.5, 1, 1.5, 2 arcsec) that a
fitted template would change the ranking little.

Pixels that are NaN, or that deviate from the local background by more than
CLIP robust sigma (star-subtraction residuals), are excluded from both
averages, and a filter position is kept only if most of the disk and annulus
are valid.  The same search is run for positive excursions, which have no
astrophysical reason to be the same shape: the ratio of negative to positive
detections at a given threshold is the control.

Usage:
    python jwst_dip_search.py o061            # one field
    python jwst_dip_search.py o061 --map      # also save the SNR map
Writes work/dip_search/dips_<obs>.ecsv
"""
import argparse
import os
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS
from scipy.ndimage import (binary_dilation, distance_transform_edt, maximum_filter,
                           minimum_filter, zoom)
from scipy.signal import fftconvolve

warnings.simplefilter('ignore')
PIPE = '/orange/adamginsburg/jwst/gc-treasury/F480M/pipeline'
SUFFIX = ('f480m-merged_resbgsub_hybpsf_m5_daophot_basic_mergedcat_residual_i2d.fits')
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work', 'dip_search')
MUBLO = SkyCoord(266.4905821 * u.deg, -28.9529931 * u.deg)
PIX = 0.0629           # arcsec; checked against the WCS below
RADII = (0.5, 1.0, 1.5, 2.0, 3.0)
CLIP = 6.0             # robust sigma for residual spikes
BLOCK = 128            # px, local background / scatter blocks
MIN_FRAC = 0.6         # valid fraction of disk and annulus
SNR_MIN = 4.0
SEP = 5.0              # arcsec, minimum separation of reported peaks


def block_stat(a, func, block=BLOCK):
    """Blockwise statistic of finite pixels, interpolated back to full size."""
    ny, nx = a.shape
    by, bx = -(-ny // block), -(-nx // block)
    pad = np.full((by * block, bx * block), np.nan, dtype=np.float32)
    pad[:ny, :nx] = a
    b = pad.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    fin = np.isfinite(b).sum(-1)
    out = np.full((by, bx), np.nan)
    ok = fin > 0.2 * block * block
    out[ok] = func(b[ok])
    if not ok.any():
        return np.full(a.shape, np.nan)
    if (~ok).any():
        idx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    full = zoom(out, block, order=1, mode='nearest')
    return full[:ny, :nx]


def nanmedian_rows(b):
    return np.nanmedian(b, axis=-1)


def robust_std_rows(b):
    m = np.nanmedian(b, axis=-1, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(b - m), axis=-1)


def disk_annulus(r_arcsec):
    rp = r_arcsec / PIX
    k = int(np.ceil(5 * rp))
    ky, kx = np.indices((2 * k + 1, 2 * k + 1)) - k
    rr = np.hypot(kx, ky)
    return (rr <= rp).astype(np.float32), ((rr > 2.5 * rp) & (rr <= 5 * rp)).astype(np.float32)


def masked_mean(v, good, kern):
    num = fftconvolve(v, kern, mode='same')
    den = fftconvolve(good, kern, mode='same')
    frac = den / kern.sum()
    return np.where(frac > MIN_FRAC, num / np.maximum(den, 1e-6), np.nan)


def add_star_veto(t, obs, rad=0.75):
    """Brightest unsubtracted F480M pixel within ``rad`` of each candidate, in local robust sigmas.

    A star-subtraction residual that goes negative sits on top of a star; the MUBLO
    hole has no star in it.  ``star_sigma`` large means a source is present there.
    """
    path = os.path.join(PIPE, f'jw10678-{obs}_t001_nircam_clear-f480m-merged_i2d.fits')
    with fits.open(path, memmap=True) as h:
        raw = np.array(h['SCI'].data, dtype=np.float32)
    bg = block_stat(raw, nanmedian_rows)
    sg = block_stat(raw - bg, robust_std_rows)
    k = int(np.ceil(rad / PIX))
    ky, kx = np.indices((2 * k + 1, 2 * k + 1)) - k
    inside = np.hypot(kx, ky) <= rad / PIX
    out = []
    for x, y in zip(t['x'], t['y']):
        y0, x0 = max(y - k, 0), max(x - k, 0)
        cut = raw[y0:y + k + 1, x0:x + k + 1]
        m = inside[(y0 - (y - k)):(y0 - (y - k)) + cut.shape[0], (x0 - (x - k)):(x0 - (x - k)) + cut.shape[1]]
        val = np.nanmax(np.where(m, cut, np.nan)) if np.isfinite(cut[m]).any() else np.nan
        out.append((val - bg[y, x]) / max(sg[y, x], 1e-3))
    t['star_sigma'] = np.array(out)


def search(obs, save_map=False, data=None, write=True):
    """Run the filter on field ``obs``; ``data`` substitutes an array (e.g. with injected dips)."""
    path = os.path.join(PIPE, f'jw10678-{obs}_t001_nircam_{SUFFIX.replace("f480m-merged", "clear-f480m-merged")}')
    with fits.open(path, memmap=True) as h:
        sci = h['SCI']
        w = WCS(sci.header)
        d = np.array(sci.data, dtype=np.float32) if data is None else data
    scale = abs(w.proj_plane_pixel_scales()[0].to(u.arcsec).value)
    assert abs(scale - PIX) < 2e-3, scale
    bg = block_stat(d, nanmedian_rows)
    r = d - bg
    sig = block_stat(r, robust_std_rows)
    bad = ~np.isfinite(r) | (np.abs(r) > CLIP * np.maximum(sig, 1e-3))
    bad = binary_dilation(bad, iterations=3)
    good = (~bad).astype(np.float32)
    v = np.where(bad, 0.0, d).astype(np.float32)
    snrs, dis = [], []
    for rad in RADII:
        disk, ann = disk_annulus(rad)
        dI = masked_mean(v, good, disk) - masked_mean(v, good, ann)
        s = block_stat(dI, robust_std_rows, block=256)
        snrs.append(dI / np.maximum(s, 1e-6))
        dis.append(dI)
    snrs = np.array(snrs)
    dis = np.array(dis)
    rows = []
    for sign, name in ((+1, 'dip'), (-1, 'bump')):
        # sign * snrs is negative for a dip (sign=+1) or for a bump (sign=-1)
        ext = sign * snrs
        comb = np.nan_to_num(np.nanmin(ext, axis=0), nan=0.0)
        footprint = int(2 * SEP / PIX) | 1
        pk = (comb == minimum_filter(comb, size=footprint)) & (comb < -SNR_MIN)
        for y, x in zip(*np.nonzero(pk)):
            i = int(np.nanargmin(ext[:, y, x]))
            c = w.pixel_to_world(x, y)
            rows.append(dict(obs=obs, kind=name, ra=c.ra.deg, dec=c.dec.deg, x=x, y=y, radius=RADII[i],
                             snr=float(snrs[i, y, x]), dI=float(dis[i, y, x]), local_bg=float(bg[y, x]),
                             local_sigma=float(sig[y, x]),
                             sep_mublo=float(c.separation(MUBLO).arcsec)))
    t = Table(rows=rows) if rows else Table(names=['obs', 'kind', 'ra', 'dec', 'x', 'y', 'radius', 'snr', 'dI',
                                                   'local_bg', 'local_sigma', 'sep_mublo'],
                                            dtype=['U8', 'U4', 'f8', 'f8', 'i8', 'i8', 'f8', 'f8', 'f8', 'f8', 'f8', 'f8'])
    if rows and write:
        add_star_veto(t, obs)
    t.meta['valid_arcmin2'] = float(np.isfinite(d).sum() * PIX ** 2 / 3600)
    t.meta['masked_fraction'] = float(bad[np.isfinite(d)].mean())
    if not write:
        return t
    os.makedirs(OUTDIR, exist_ok=True)
    t.write(os.path.join(OUTDIR, f'dips_{obs}.ecsv'), overwrite=True)
    if save_map:
        np.savez_compressed(os.path.join(OUTDIR, f'snrmap_{obs}.npz'), snr=np.nanmin(snrs, axis=0).astype(np.float16))
    print(obs, 'valid arcmin2 %.1f' % t.meta['valid_arcmin2'], 'masked %.2f' % t.meta['masked_fraction'],
          'dips', int((t['kind'] == 'dip').sum()), 'bumps', int((t['kind'] == 'bump').sum()), flush=True)
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('obs')
    ap.add_argument('--map', action='store_true')
    a = ap.parse_args()
    search(a.obs, a.map)

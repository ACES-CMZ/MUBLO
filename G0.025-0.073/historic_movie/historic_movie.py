"""MUBLO multi-instrument historic movie: 10" box, north up, east left, every epoch registered to VVV 2013."""
import io
import os
import sys
import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.time import Time
from astropy.visualization import simple_norm
from astropy.wcs import WCS
from reproject import reproject_interp, reproject_exact
from scipy.ndimage import gaussian_filter, shift as ndshift
from skimage.registration import phase_cross_correlation
import astropy.units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

warnings.simplefilter('ignore')
OUT = sys.argv[1]
RA, DEC = 266.4905821, -28.9529931
C = SkyCoord(RA * u.deg, DEC * u.deg)
PIX = 0.1
N = 401                         # 40" registration box
BOX = 10.0
MAXSHIFT = 3.0
ERRMAX = 0.8
HST = '/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073'
JW = '/orange/adamginsburg/jwst/gc-treasury'

W = WCS(naxis=2)
W.wcs.ctype = ['RA---TAN', 'DEC--TAN']
W.wcs.crval = [RA, DEC]
W.wcs.cdelt = [-PIX / 3600, PIX / 3600]
W.wcs.crpix = [N // 2 + 1, N // 2 + 1]


def yr(mjd):
    return Time(mjd, format='mjd').decimalyear


def regrid(data, wcs, exact=False):
    """Cut a 60" box out of a big image and resample onto the common grid."""
    cut = Cutout2D(data, C, 60 * u.arcsec, wcs=wcs, mode='partial', fill_value=np.nan)
    fn = reproject_exact if exact else reproject_interp
    out, fp = fn((cut.data, cut.wcs), W, shape_out=(N, N))
    return out


def load(path, ext=0, exact=False):
    with fits.open(path, memmap=True) as h:
        hd = h[ext].header.copy()
        if 'GLON' in str(hd.get('CTYPE1', '')):
            hd['CTYPE1'], hd['CTYPE2'] = 'GLON-TAN', 'GLAT-TAN'
        w = WCS(hd).celestial
        return regrid(h[ext].data, w, exact), hd


frames = []     # dict(epoch, label, img, reg=bool)

# --- VVV/VVVX year stacks (already registered to 2013 and on a 0.17" grid)
v = np.load(f'{OUT}/vvv_full_stacks.npz')
w17 = WCS(naxis=2)
w17.wcs.ctype = ['RA---TAN', 'DEC--TAN']
w17.wcs.crval = [RA, DEC]
w17.wcs.cdelt = [-0.17 / 3600, 0.17 / 3600]
w17.wcs.crpix = [235 // 2 + 1, 235 // 2 + 1]
for k in v.files:
    if not k.startswith('y'):
        continue
    y = k[1:]
    img, _ = reproject_interp((v[k], w17), W, shape_out=(N, N))
    ep = yr(float(v['mjd' + y]))
    frames.append(dict(epoch=ep, label=f'VVV{"X" if int(y) >= 2021 else ""} Ks', img=img,
                       note=f'N={int(v["n" + y])}', reg=False))

ref = None
for f in frames:
    if f['label'].startswith('VVV Ks') and int(f['epoch']) == 2013:
        ref = f['img']


def hp(im, s1, s2):
    im = np.nan_to_num(im, nan=0.0)
    return gaussian_filter(im, s1) - gaussian_filter(im, s2)


def add(label, epoch, img, note='', sig=(4, 25), reg=True):
    f = dict(epoch=epoch, label=label, img=img, note=note, reg=False)
    if reg and np.isfinite(img).mean() > 0.3:
        sh, err, _ = phase_cross_correlation(hp(ref, 4, 25), hp(img, *sig), upsample_factor=10,
                                             normalization=None)
        mag = np.hypot(*sh) * PIX
        if mag <= MAXSHIFT and err <= ERRMAX:
            f['img'] = ndshift(np.nan_to_num(img, nan=np.nanmedian(img)), sh, order=1)
            f['reg'] = True
        f['shift'] = (sh * PIX).round(2)
        f['err'] = round(float(err), 2)
    print(label, round(epoch, 2), f.get('shift'), f.get('err'), 'registered' if f['reg'] else 'WCS only',
          f'finite={np.isfinite(img).mean():.2f}', flush=True)
    frames.append(f)


# --- 2MASS Ks (2000-10-07)
with fits.open(f'{HST}/historic_movie/raw/2mass_K_cutout.fits') as h:
    im = h[0].data.astype(float)
    img = reproject_interp((im, WCS(h[0].header)), W, shape_out=(N, N))[0]
add('2MASS Ks', 2000.77, img, sig=(8, 25))

# --- HST WFPC2 F606W (program 7909, 1998-08-19)
img, hd = load(f'{HST}/hlsp_appp_hst_wfpc2_sfd-pu4k2rn01_f606w_v2_sci.fits')
add('HST WFPC2 F606W', 1998.63, img)

# --- HST NICMOS F190N (2008 Apr 28) and F187N
for filt in ('f190n',):
    img, hd = load(f'/orange/adamginsburg/cmz/hst_paschenalpha/hlsp_hpsgc_hst_nicmos-nic3_gc_{filt}_v1_img.fits')
    add(f'HST NICMOS {filt.upper()}', 2008.32, img)

# --- HST WFC3/IR
for fn, lab in [('hst_12182_48_wfc3_ir_f127m_drz.fits', 'F127M'),
                ('hst_12182_48_wfc3_ir_f139m_drz.fits', 'F139M'),
                ('hst_12182_d9_wfc3_ir_f153m_drz.fits', 'F153M'),
                ('hst_12663_d1_wfc3_ir_f153m_drz.fits', 'F153M')]:
    with fits.open(f'{HST}/{fn}', memmap=True) as h:
        ext = 1 if len(h) > 1 else 0
        hd = h[ext].header
        h0 = h[0].header
        ep = yr(float(h0.get('EXPSTART') or hd.get('EXPSTART')))
        img = regrid(h[ext].data, WCS(hd).celestial, exact=True)
    add(f'HST WFC3/IR {lab}', ep, img)

# --- GNS Ks (2015-06-06/07, HAWK-I)
with fits.open(f'{HST}/Field6_chip3holo_2_cal.fits', memmap=True) as h:
    img = regrid(h[0].data, WCS(h[0].header).celestial)
add('GNS HAWK-I Ks', 2015.43, img, sig=(5, 25))

# --- JWST NIRCam F212N (2026-09-18)
done = False
for obs in ('o061', 'o069'):
    p = f'{JW}/F212N/pipeline/jw10678-{obs}_t001_nircam_clear-f212n-merged_i2d.fits'
    if not os.path.exists(p):
        continue
    with fits.open(p, memmap=True) as h:
        w = WCS(h['SCI'].header).celestial
        x, y = w.world_to_pixel(C)
        ny, nx = h['SCI'].data.shape
        if not (0 <= x < nx and 0 <= y < ny):
            continue
        img = regrid(h['SCI'].data, w, exact=True)
    add(f'JWST NIRCam F212N', 2026.72, img, sig=(5, 25))
    done = True
    break
print('JWST', done)

frames.sort(key=lambda f: f['epoch'])
np.savez(f'{OUT}/historic_frames.npz',
         **{f'f{i:02d}': f['img'] for i, f in enumerate(frames)},
         epochs=np.array([f['epoch'] for f in frames]),
         labels=np.array([f['label'] for f in frames]))

c = N // 2
hb = int(round(BOX / 2 / PIX))
pages = []
for f in frames:
    im = f['img'][c - hb:c + hb + 1, c - hb:c + hb + 1]
    fin = im[np.isfinite(im)]
    fig, ax = plt.subplots(figsize=(4, 4.2), dpi=110)
    e = BOX / 2
    if fin.size > 50:
        norm = simple_norm(fin, 'asinh', min_percent=2, max_percent=99.7, asinh_a=0.1)
        ax.imshow(im, origin='lower', cmap='gray_r', norm=norm, extent=[e, -e, -e, e], interpolation='bicubic')
    ax.set_xlim(e, -e)
    ax.set_ylim(-e, e)
    ax.add_patch(Circle((0, 0), 0.6, fill=False, ec='C1', lw=1))
    ax.set_title(f'{f["label"]}  {f["epoch"]:.2f}' + (f'  {f["note"]}' if f['note'] else '') +
                 ('' if f['reg'] or f['label'].startswith('VVV') else '  (WCS only)'), fontsize=9)
    ax.set_xlabel('dRA (arcsec, east left)')
    ax.set_ylabel('dDec (arcsec)')
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    pages.append(Image.open(io.BytesIO(buf.getvalue())).convert('P'))
pages[0].save(f'{OUT}/mublo_historic_movie.gif', save_all=True, append_images=pages[1:], duration=1000, loop=0)
print('wrote', len(pages), 'frames')

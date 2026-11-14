"""MUBLO VVV/VVVX Ks year-stack movie: 10" box, north up, east left."""
import glob
import sys
import warnings
from collections import defaultdict

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.visualization import simple_norm
from astropy.wcs import WCS, FITSFixedWarning
from reproject import reproject_interp
from scipy.ndimage import gaussian_filter, median_filter, shift as ndshift
from skimage.registration import phase_cross_correlation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
import io

warnings.simplefilter('ignore', FITSFixedWarning)
warnings.simplefilter('ignore')
OUT = sys.argv[1]
B = '/orange/adamginsburg/vvv_lc_work'
D = 'mublo_266.4905821_-28.9529931'
RA, DEC = 266.4905821, -28.9529931
PIX = 0.17          # output grid, arcsec
NREG = 235          # registration box 40"
BOX = 10.0
REFYEAR = '2013'
MAXSHIFT = 4.0      # arcsec

# common north-up TAN grid centred on MUBLO
w = WCS(naxis=2)
w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
w.wcs.crval = [RA, DEC]
w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
w.wcs.crpix = [NREG // 2 + 1, NREG // 2 + 1]

byyear = defaultdict(list)
mjds = defaultdict(list)
for sub in ('p3_cutouts', 'raw_cutouts'):
    for f in sorted(glob.glob(f'{B}/{sub}/{D}/*.fits')):
        with fits.open(f) as h:
            hd = h[0].header
            dat = h[0].data.astype(float)
        year = hd['DATE-OBS'][:4]
        bad = ~np.isfinite(dat)
        dat[bad] = np.nan
        dat = np.nan_to_num(dat, nan=np.nanmedian(dat))
        dat = dat - median_filter(dat, size=41, mode='nearest')
        wi = WCS(hd)
        rp, fp = reproject_interp((dat, wi), w, shape_out=(NREG, NREG), order=1)
        if np.isfinite(rp).mean() < 0.9:
            continue
        byyear[year].append(rp)
        mjds[year].append(hd['MJD-OBS'])
print({y: len(v) for y, v in sorted(byyear.items())}, flush=True)

stacks = {y: np.nanmedian(np.array(v), axis=0) for y, v in sorted(byyear.items())}
n = {y: len(v) for y, v in byyear.items()}


def prep(im):
    im = np.nan_to_num(im, nan=0.0)
    return gaussian_filter(im, 2.0) - gaussian_filter(im, 8.0)


# raw VVVX frames: per-frame registration (raw WCS off by 1.4-3 arcsec)
ref0 = prep(stacks[REFYEAR])
for y in ('2021', '2022'):
    if y not in byyear:
        continue
    good = []
    for fr in byyear[y]:
        sh, err, _ = phase_cross_correlation(ref0, prep(fr), upsample_factor=10, normalization=None)
        if np.hypot(*sh) * PIX > MAXSHIFT or err > 0.7:
            continue
        good.append(ndshift(np.nan_to_num(fr, nan=0.0), sh, order=1))
    print(y, 'registered', len(good), 'of', len(byyear[y]), flush=True)
    if good:
        stacks[y] = np.median(np.array(good), axis=0)
        n[y] = len(good)
    else:
        del stacks[y]


def prep(im):
    im = np.nan_to_num(im, nan=0.0)
    return gaussian_filter(im, 2.0) - gaussian_filter(im, 8.0)


ref = prep(stacks[REFYEAR])
shifts = {}
for y, im in stacks.items():
    sh, err, _ = phase_cross_correlation(ref, prep(im), upsample_factor=20, normalization=None)
    if np.hypot(*sh) * PIX > MAXSHIFT:
        print(y, 'shift too large, rejected', sh * PIX)
        sh = np.zeros(2)
    shifts[y] = sh * PIX
    stacks[y] = ndshift(np.nan_to_num(im, nan=0.0), sh, order=1)
    print(y, 'shift (dy,dx) arcsec', np.round(shifts[y], 2), flush=True)

np.savez(f'{OUT}/vvv_full_stacks.npz', **{'y' + y: v for y, v in stacks.items()},
         **{'mjd' + y: np.mean(mjds[y]) for y in stacks}, **{'n' + y: n[y] for y in stacks})
c = NREG // 2
hb = int(round(BOX / 2 / PIX))
crop = {y: im[c - hb:c + hb + 1, c - hb:c + hb + 1] for y, im in stacks.items()}
allv = np.concatenate([v.ravel() for v in crop.values()])
norm = simple_norm(allv, 'asinh', min_percent=2, max_percent=99.8, asinh_a=0.1)
np.savez(f'{OUT}/vvv_year_stacks.npz', **{'y' + y: v for y, v in crop.items()})

frames = []
for y, im in crop.items():
    fig, ax = plt.subplots(figsize=(4, 4), dpi=110)
    e = BOX / 2
    ax.imshow(im, origin='lower', cmap='gray_r', norm=norm,
              extent=[e, -e, -e, e], interpolation='bicubic')
    ax.add_patch(Circle((0, 0), 0.6, fill=False, ec='C1', lw=1))
    ax.set_xlabel('dRA (arcsec, east left)')
    ax.set_ylabel('dDec (arcsec)')
    ax.set_title(f'VVV/VVVX Ks {y}  (N={n[y]})', fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    frames.append(Image.open(io.BytesIO(buf.getvalue())).convert('P'))
frames[0].save(f'{OUT}/mublo_vvv_movie.gif', save_all=True, append_images=frames[1:],
               duration=500, loop=0)
print('wrote', OUT)

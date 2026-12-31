"""
Proposal Cycle 6 figure
"""
import os
import sys

from astropy import units as u
import astroquery
import astroquery.herschel.higal
import pylab as pl
pl.rcParams['figure.dpi'] = 200
pl.rcParams['font.size'] = 12
pl.rcParams['axes.labelsize'] = 14
pl.rcParams['xtick.labelsize'] = 12
pl.rcParams['ytick.labelsize'] = 12
pl.rcParams['legend.fontsize'] = 11
from astropy.coordinates import SkyCoord
from astropy import units as u
import matplotlib.colors as mcolors
import numpy as np
import dust_emissivity
from astropy.visualization import simple_norm
from astropy.table import Table
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

if 'ulimtbl' not in locals():
    ulimtbl = Table.read('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED.ecsv')


from astropy.table import Table
centrfittbl = Table.read('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/centroid_fits.ecsv')
centrfittbl.add_index(['Image Data', 'Image Type'])

import glob
from spectral_cube import SpectralCube

path = '/orange/adamginsburg/ACES/data/2021.1.00172.L/science_goal.uid___A001_X1590_X30a8/group.uid___A001_X1590_X30a9/member.uid___A001_X15a0_X13c/calibrated/working/'
imgs = sorted(glob.glob(f"{path}/*.cube.*.image"))
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    cubes = [SpectralCube.read(fn) for fn in imgs[:1]]
try:
    b3beam = cubes[0].beams.common_beam()
except AttributeError:
    b3beam = cubes[0].beam

# JWST Proposal Figure

# dust_beta_map.py
#    B3     92.7 GHz       2.05 +/-  0.12 mJy
#   B7    337.0 GHz      81.57 +/-  8.18 mJy
#   B9    641.0 GHz     302.42 +/- 60.55 mJy
b3flx = (2.05*u.mJy).to(u.Jy)
b7flx = (81.57*u.mJy).to(u.Jy)
b9flx = (302*u.mJy).to(u.Jy)
b3wl = (92.7*u.GHz).to(u.um, u.spectral())
b7wl = (337*u.GHz).to(u.um, u.spectral())
b9wl = (641*u.GHz).to(u.um, u.spectral())

pl.figure(figsize=(9,4.5))
ax = pl.subplot()
# inset axes....
x1, x2, y1, y2 = 400, 1000, 0.04, 0.45  # subregion of the original image


ulwl = ulimtbl['Wavelength']
#ax.plot(ulwl[ulwl < 800*u.um], ulimtbl['Flux'][ulwl < 800*u.um], 'v', markerfacecolor='none', markeredgecolor='k')
#ax.plot(ulwl[ulwl > 1*u.cm], ulimtbl['Flux'][ulwl > 1*u.cm], 'v', markerfacecolor='none', markeredgecolor='k')
ax.plot(b3wl, b3flx, 's', markeredgecolor='k', markerfacecolor='b')
ax.plot(b7wl, b7flx, 's', markeredgecolor='k', markerfacecolor='b')
ax.plot(b9wl, b9flx, 's', markeredgecolor='k', markerfacecolor='b')

axins = ax.inset_axes(
    bounds=[0.65, 0.45, 0.3, 0.25],
    xlim=(x1, x2), ylim=(y1, y2),
    #xticklabels=[], yticklabels=[]
)

temperatures = [10, 15, 20, 25]

nurange = np.geomspace(10*u.GHz, 100*u.THz, 1000)
beta = 1.13 # see https://data.rc.ufl.edu/secure/adamginsburg/ACES/broadline_sources/G0.025-0.073/png_figures/MUBLO_dust_alpha_beta_maps.png
for tem, ls in zip(temperatures, ('-', '--', '-.', ':')):
    bm = b3beam.sr
    column = dust_emissivity.dust.colofsnu(nu=b3wl.to(u.GHz, u.spectral()),
                                           snu_per_beam=b3flx/bm,
                                           beta=beta,
                                           nu0=271.1*u.GHz, 
                                           kappa0=0.0114*u.cm**2*u.g**-1,
                                           temperature=tem*u.K)
    mbb = dust_emissivity.blackbody.modified_blackbody(nurange,
                                                       temperature=tem*u.K,
                                                       beta=beta,
                                                       nu0=271.1*u.GHz, 
                                                       kappa0=0.0114*u.cm**2*u.g**-1*100,
                                                       column=column,
                                                      ).to(u.Jy/u.sr)*bm
    L, = ax.plot(nurange.to(u.um, u.spectral()), mbb.to(u.Jy), linestyle=ls, zorder=-5, label=f'T={tem} K')#\nN={column.value:0.1e} cm$^{{-2}}$')
    axins.plot(nurange.to(u.um, u.spectral()), mbb.to(u.Jy), linestyle=ls, zorder=-5, 
               color=L.get_color(),
               label=f'T={tem} K')#\nN={column.value:0.1e} cm$^{{-2}}$')


# The infrared background of the general region, per JWST pixel.  ISO SWS01
# saw the diffuse Galactic-centre emission in an aperture of 14x20 to 20x33
# arcsec, so dividing by that aperture gives a surface brightness; multiplying
# by the solid angle of one JWST pixel gives what a spectrum of uniform
# background would contribute to a single spaxel, which is what has to be
# subtracted from, and sets the photon noise on, any point-source measurement.
# The curve is drawn over the MIRI MRS range alone, 4.93-28.2 um, using the
# spaxel of whichever MRS channel covers each wavelength.  Continuing it into
# the NIRSpec IFU (0.1" spaxel) or onto the MIRI imager (0.11" pixel) puts a
# factor 3.8 step at 5.3 um and a factor 6.2 step at 28 um into the curve,
# which read as spectral features and are only the pixel area changing.  The
# SWS grating scan is spiky at the 10% level from order joins and imperfect
# dark subtraction; a running median takes those out without moving the
# continuum.
sys.path.insert(0, os.path.join(
    '/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073', 'ir_background'))
import ir_background_spectrum as irb
from scipy.ndimage import median_filter

#: (upper wavelength [um], spaxel size ["]) for the four MIRI MRS channels;
#: Ch1 and Ch2 share 0.196".
JWST_PIXEL = [(11.70, 0.196), (17.98, 0.245), (1e4, 0.273)]
#: MRS wavelength coverage, the range the background curve is drawn over
MRS_RANGE = (4.93, 28.2)
ISO_MEDIAN = 101     # samples; the SWS grid is ~50000 points over 2.4-45 um


def jwst_pixel_arcsec(wave_um):
    """Spaxel size, arcsec, of whichever MRS channel covers each wavelength."""
    out = np.full(np.shape(wave_um), JWST_PIXEL[-1][1])
    for hi, pix in JWST_PIXEL[::-1]:
        out[np.asarray(wave_um) < hi] = pix
    return out


sws = irb.load_sws()
if sws is None:
    print("ISO SWS spectrum not found; skipping the background curve")
else:
    iso_wave, iso_sb = sws                       # um, MJy/sr
    iso_sb = median_filter(iso_sb, size=ISO_MEDIAN, mode="nearest")
    keep = (iso_wave >= MRS_RANGE[0]) & (iso_wave <= MRS_RANGE[1])
    iso_wave, iso_sb = iso_wave[keep], iso_sb[keep]
    omega_pix = ((jwst_pixel_arcsec(iso_wave) * u.arcsec) ** 2).to(u.sr).value
    iso_jy = iso_sb * 1e6 * omega_pix            # MJy/sr -> Jy per pixel
    ax.plot(iso_wave, iso_jy, color='red', alpha=0.5, linewidth=1.5,
            zorder=-3)
    # labelled in place rather than in the legend, which is already four
    # modified blackbodies long
    itarg = np.argmin(np.abs(iso_wave - 7.5))
    ax.annotate('ISO bg', xy=(iso_wave[itarg]-0.1, iso_jy[itarg]),
                xytext=(9.0, 4.0e-2), color='red', ha='center', va='center',
                fontsize=12, weight='bold',
                arrowprops=dict(arrowstyle='->', edgecolor='red',
                                facecolor='red', shrinkB=4,
                                connectionstyle='arc3,rad=-0.2'))
    print("ISO background per MRS spaxel: %.3g Jy at 6 um, %.3g at 10 um, "
          "%.3g at 20 um" % tuple(iso_jy[np.argmin(np.abs(iso_wave - w))]
                                  for w in (6., 10., 20.)))

# Measured diffuse background at the MUBLO, per JWST spaxel.  Same per-pixel
# basis as the ISO curve above: a surface brightness measured in an annulus
# around the source, multiplied by the solid angle of the spaxel of whichever
# mode covers that wavelength.  The annulus avoids the source itself, so these
# are the sky the proposed observations have to work against, not the MUBLO.
# The JWST points use the star-subtracted residual mosaics, so they are the
# diffuse emission between the stars rather than the stars themselves.
from astropy.coordinates import SkyCoord as _SkyCoord
from astropy.wcs import WCS as _WCS
from astropy.nddata import Cutout2D as _Cutout2D
from astropy.io import fits as _fits

MUBLO = _SkyCoord(266.4905821 * u.deg, -28.9529931 * u.deg, frame='icrs')
_MOS = '/orange/adamginsburg/jwst/gc-treasury/mosaics'
_CMZ = '/orange/adamginsburg/cmz/mipsgal_24micron_data'
_HERE = '/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/'

#: (wavelength um, file, inner ", outer ", spaxel ", label, instrument).
#: The NIRCam points and the two shortest Spitzer bands are put on the 0.1"
#: NIRSpec IFU spaxel, since those wavelengths are what the IFU would observe
#: and the two data sets are then directly comparable; the longer Spitzer and
#: MIPS bands are on the MRS channel spaxel jwst_pixel_arcsec returns.
DIFFUSE = [
    (2.121, _MOS + '/f212n_residual_mosaic.fits', 2.5, 6.0, 0.10, 'F212N',
     'nircam'),
    (4.828, _MOS + '/f480m_residual_mosaic.fits', 2.5, 6.0, 0.10, 'F480M',
     'nircam'),
    (3.550, _HERE + 'SPITZER_stolovy_I1_13368832_0000_6_E8709676_maic.fits',
     2.0, 6.0, 0.10, 'IRAC 1', 'spitzer'),
    (4.493, _HERE + 'SPITZER_stolovy_I2_13368832_0000_6_E8709929_maic.fits',
     2.0, 6.0, 0.10, 'IRAC 2', 'spitzer'),
    (5.731, _HERE + 'SPITZER_stolovy_I3_13368832_0000_6_E8709933_maic.fits',
     2.0, 6.0, None, 'IRAC 3', 'spitzer'),
    (7.872, _HERE + 'SPITZER_stolovy_I4_13368832_0000_6_E8709940_maic.fits',
     2.0, 6.0, None, 'IRAC 4', 'spitzer'),
    (23.68, _CMZ + '/gc_mosaic_MIPSGAL_gal.fits', 2.0, 6.0, None, 'MIPS 24',
     'spitzer'),
]


def annulus_median(path, rin, rout):
    """Median surface brightness, MJy/sr, in an annulus about the MUBLO."""
    with _fits.open(path, memmap=True) as hl:
        hdu = hl[0] if hl[0].data is not None else hl[1]
        wcs = _WCS(hdu.header).celestial
        cut = _Cutout2D(np.squeeze(hdu.data), MUBLO,
                        2 * (rout + 1) * u.arcsec, wcs=wcs, copy=True)
    scale = abs(cut.wcs.proj_plane_pixel_scales()[0].to(u.arcsec)).value
    x0, y0 = (float(v) for v in cut.wcs.world_to_pixel(MUBLO))
    yy, xx = np.mgrid[:cut.data.shape[0], :cut.data.shape[1]]
    rad = np.hypot(xx - x0, yy - y0) * scale
    keep = (rad > rin) & (rad < rout) & np.isfinite(cut.data)
    return float(np.median(cut.data[keep])), int(keep.sum())


#: NIRSpec IFU wavelength coverage, for drawing the JWST background levels
#: across the band they apply to rather than as isolated points.
NIRSPEC_RANGE = (0.97, 5.27)

jwst_bkg, spitzer_bkg = [], []
for wl, path, rin, rout, spaxel, tag, inst in DIFFUSE:
    if not os.path.exists(path):
        print('missing %s; skipping the %.2f um background point' % (path, wl))
        continue
    sb, npix = annulus_median(path, rin, rout)
    pix = spaxel if spaxel is not None else float(jwst_pixel_arcsec([wl])[0])
    omega = ((pix * u.arcsec) ** 2).to(u.sr).value
    jy = sb * 1e6 * omega
    (jwst_bkg if inst == 'nircam' else spitzer_bkg).append((wl, jy, pix, tag))
    print('diffuse %-8s %6.3f um  %8.1f MJy/sr in %.1f-%.1f" (%d px)  -> '
          '%.4g Jy per %.3f" pixel' % (tag, wl, sb, rin, rout, npix, jy, pix))

# The two JWST measurements are broad-band, so they are drawn as the level a
# single 0.1" NIRSpec spaxel sees, extended across the range that instrument
# covers.  They sit below the 5 sigma per-spaxel sensitivity at 3600 s, which
# is the point: the diffuse background is not detected in one spaxel of one
# spectral element, it has to be averaged over spaxels or channels.
NIRCAM_COLOUR = 'orange'
for wl, jy, pix, tag in jwst_bkg:
    # an explicit colour, so these markers do not advance the property cycle
    # and recolour the MIRI imaging points plotted further down
    ax.plot([wl], [jy], 'p', color=NIRCAM_COLOUR,
            markerfacecolor=NIRCAM_COLOUR,
            markeredgecolor='k', markersize=9, linestyle='none', zorder=-1)

if jwst_bkg:
    ax.annotate('NIRCam bg', xy=(jwst_bkg[-1][0], jwst_bkg[-1][1]),
                xytext=(5.0, 3.0e-7), color=NIRCAM_COLOUR, ha='center',
                va='center', fontsize=12, weight='bold',
                bbox=dict(facecolor='white', alpha=0.75, edgecolor='none',
                          boxstyle='square,pad=0.15'),
                arrowprops=dict(arrowstyle='->', edgecolor=NIRCAM_COLOUR,
                                facecolor=NIRCAM_COLOUR, shrinkB=7,
                                connectionstyle='arc3,rad=-0.2'))

# Spitzer/MIPS: single measurements, labelled the way the ISO curve is, in
# cyan so they read apart from the red ISO curve and the red JWST levels
SPITZER_COLOUR = 'darkcyan'
for wl, jy, pix, tag in spitzer_bkg:
    ax.plot([wl], [jy], 'D', color=SPITZER_COLOUR,
            markerfacecolor=SPITZER_COLOUR,
            markeredgecolor='k', markersize=7, linestyle='none', zorder=-1)

if spitzer_bkg:
    # below the ISO label, pointing down and right at the nearest Spitzer
    # point: above it, the arrow had to cross the ISO text to reach the data
    ax.annotate('Spitzer bg', xy=(spitzer_bkg[3][0], spitzer_bkg[3][1]),
                xytext=(2.8, 1.2e-2), color=SPITZER_COLOUR, ha='center',
                va='center', fontsize=12, weight='bold',
                arrowprops=dict(arrowstyle='->', edgecolor=SPITZER_COLOUR,
                                facecolor=SPITZER_COLOUR, shrinkB=7,
                                connectionstyle='arc3,rad=-0.25'))

#ax.indicate_inset_zoom(axins, edgecolor="black", )
def mark_inset_behind(parent, inset, loc1, loc2, **kwargs):
    """mark_inset, with the connectors drawn behind the inset.

    mark_inset adds the two connector patches to the INSET axes with clipping
    turned off, so wherever a connector crosses the inset it paints over it --
    an axes draws its own background before any of its children, so no zorder
    on the connector can put it underneath.  Reparenting the connectors to the
    parent axes lets the inset, which is drawn later and at a higher zorder,
    cover the parts that fall inside it.  Their transform is display
    coordinates, so the reparenting leaves the geometry untouched.
    """
    pp, p1, p2 = mark_inset(parent, inset, loc1=loc1, loc2=loc2, **kwargs)
    for p in (p1, p2):
        p.remove()
        p.set_clip_on(False)
        parent.add_patch(p)
    inset.set_zorder(max(inset.get_zorder(), parent.get_zorder() + 1))
    return pp, p1, p2


blah = mark_inset_behind(ax, axins, loc1=3, loc2=2)
axins.plot(b7wl, b7flx, 's', markeredgecolor='k', markerfacecolor='b')
axins.plot(b9wl, b9flx, 's', markeredgecolor='k', markerfacecolor='b')

# The ALMA label sits in the inset, where the Band 7 and Band 9 points are
# resolved from each other, rather than on the main panel where it lands under
# the legend.  One arrow per point, both from the same text.
alma_label_xy = (950., 0.39)      # top right corner of the inset
alma_arrow_from1 = (750., 0.300) # from the left
alma_arrow_from2 = (950., 0.295) # just below it, so the arrows clear the text
print("doing the loops...")
for wl, flx, rad, alma_arrow_from in ((b9wl, b9flx, 0.2, alma_arrow_from1), (b7wl, b7flx, -0.3, alma_arrow_from2)):
    axins.annotate('', xy=(wl.value, flx.value), xytext=alma_arrow_from,
                   arrowprops=dict(arrowstyle='->', edgecolor='b',
                                   facecolor='b', shrinkA=2, shrinkB=5,
                                   connectionstyle='arc3,rad=%g' % rad))
alma_text = axins.text(alma_label_xy[0], alma_label_xy[1], 'ALMA', color='b',
                       ha='right', va='top', weight='bold')

# A third arrow from the same label out to the Band 3 point, which sits on the
# parent axes rather than in the inset: the tail is given in the inset's data
# coordinates and the head in the parent's, so both ends track their own axes
# when the inset is repositioned further down.  annotation_clip=False keeps the
# arrow drawn where it leaves the inset's bounding box.
# A ConnectionPatch, not an annotation: it has one end in each set of data
# coordinates, and it is a child of the INSET, which is the last axes drawn,
# so the whole arrow lands on top.  An annotation on the parent axes is
# painted before the inset and disappears under it, and a figure-level artist
# does not reliably win either.  clip_on is off so the part that leaves the
# inset's box towards the Band 3 point is still drawn.  Both ends are resolved
# at draw time, so this survives the inset being repositioned further down.
from matplotlib.patches import ConnectionPatch

# An annotation whose tail is anchored to the ALMA text itself: with an Artist
# as textcoords, xytext is a fraction of that text's own bounding box, so
# (0.5, 0.5) is its centre and the arrow keeps leaving the word wherever the
# label is moved to.  shrinkA pulls the visible tail back out to the edge of
# the word, so the arrow reads as coming from the centre of the label without
# being drawn across the letters.  (ConnectionPatch cannot do this -- it takes
# only transforms and strings as coordinates.)  It belongs to the inset, the
# last axes drawn, so the whole arrow lands on top of it.
alma_b3_arrow = axins.annotate(
    '', xy=(b3wl.value, b3flx.value), xycoords=ax.transData,
    xytext=(0.5, 0.5), textcoords=alma_text,
    annotation_clip=False, zorder=20,
    arrowprops=dict(arrowstyle='->', edgecolor='b', facecolor='b',
                    shrinkA=12, shrinkB=5,
                    connectionstyle='arc3,rad=-0.25'))
alma_b3_arrow.set_clip_on(False)
if alma_b3_arrow.arrow_patch is not None:
    alma_b3_arrow.arrow_patch.set_clip_on(False)
    alma_b3_arrow.arrow_patch.set_zorder(20)


ax.loglog();
ax.axis([1,1e5,5e-4,200]);
pl.legend(loc='upper right');
ax.set_xlabel(r"Wavelength [$\mu$m]")
ax.set_ylabel("Flux Density $S_\\nu$ [Jy]")
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits.pdf', bbox_inches='tight')
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits.png', bbox_inches='tight')
ax.axis([1,3e5,1e-5,300]);
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits_VLA.pdf', bbox_inches='tight')
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits_VLA.png', bbox_inches='tight')

# SMA?
ax.plot((230*u.GHz).to(u.um, u.spectral()), (26.0*u.mJy).to(u.Jy), 's', markeredgecolor='k', markerfacecolor='r')
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits_VLA_SMA.pdf', bbox_inches='tight')
# pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_upperlimits_VLA_SMA.png', bbox_inches='tight')

axins.loglog()
#axins.semilogx()

# logscale: hide ticks
# holy fucking hackery.  This took absolutely forever to come up with.
axins.yaxis.set_major_formatter(lambda x, y: f"{x:0.2f}")
axins.yaxis.set_minor_formatter(lambda x, y: "")
axins.set_ylim(y1, y2)
axins.yaxis.set_ticks([0.05, 0.1, 0.2, 0.4, ]);

axins.xaxis.set_minor_formatter(lambda x, y: "")
axins.xaxis.set_major_formatter(lambda x, y: f"{int(x):3d}")
axins.xaxis.set_ticks([500,700,1000]);
# the inset is a quarter of the panel; it does not need the panel's tick size
axins.tick_params(labelsize=11)



pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_observed_B9_wide.pdf', bbox_inches='tight')
pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_observed_B9_wide.png', bbox_inches='tight')


# JWST sensitivities, all pulled from JIST (https://jist.stsci.edu/jist) with
# fetch_jist_sensitivity.py.  JIST reports S/N per spectral element for a flat
# f_nu point source at a per-mode default input flux and exposure time, both
# recorded in each JSON, so the n sigma sensitivity is
#     f(n sigma, t) = f_in * n / SN * sqrt(t_default / t),
# which holds while the measurement is background- or detector-noise limited.
# The MRS and NIRSpec IFU grids assume two integrations (a two-point nod), and
# a background of 120% of the minimum zodiacal level.  That background is left
# as JIST reports it: at this position the Galactic Centre dominates the sky,
# and the Galactic Centre emission is the thing being measured, so the zodiacal
# term is not the relevant comparison.
#
# Every curve here is PER PIXEL sensitivity, in Jy in one spaxel or one imager
# pixel, so that it can be read against the per-pixel ISO, Spitzer and NIRCam
# backgrounds plotted above.  JIST reports the POINT SOURCE limit, the flux of
# a source whose light, summed over the N_eff pixels the PSF covers, reaches
# n sigma: F_point = n sigma_pix sqrt(N_eff).  The limit for one pixel is
# therefore F_point / sqrt(N_eff), with N_eff = 2.266 (FWHM/pixel)^2 floored at
# one pixel.
import json

JWST_TEXP = 3600.  # seconds on source; the default for anything unlisted

#: On-source photon time per spectral element from the APT file
#: (NIRSpec-MIRIMRS_4_MUBLO_v4/v5 times report).  Each curve is drawn at its
#: own exposure, not at one global value, since they differ by an order of
#: magnitude across the programme.
#: APT v6 ramps: NRSIRS2 readout, one integration per dither, four dithers.
#: The prism was dropped from the programme in v6 -- binned to prism
#: resolution the gratings reach 2-3x deeper, and below 1.7 um the backlight
#: is only 0.4-0.8 uJy per spaxel, which the prism would not detect.
NIRSPEC_TEXP = {'F170LP IFU G235H': 5252.,    # NRSIRS2 18 gr x 1 int x 4 dith
                'F290LP IFU G395H': 3501.}    # NRSIRS2 12 gr x 1 int x 4 dith;
                                              # 7002 s where pointing 2 overlaps
#: MRS, by sub-band: A and B get one exposure, C gets two.
MRS_TEXP = {'SHORT': 666., 'MEDIUM': 666., 'LONG': 1332.}
jist_dir = '/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/'


def n_eff(fwhm_arcsec, pixel_arcsec):
    """Pixels the PSF spreads over, floored at one."""
    return np.maximum(1.0, 2.266 * (np.asarray(fwhm_arcsec, dtype=float)
                                    / np.asarray(pixel_arcsec,
                                                 dtype=float)) ** 2)


def diffraction_fwhm(wave_um, factor=1.025, diameter_m=6.5):
    """Diffraction FWHM, arcsec.  1.025 lambda/D for an imager, 1.03 for the
    NIRSpec IFU, which is what the JWST documentation quotes."""
    return factor * (np.asarray(wave_um) * 1e-6) / diameter_m * 206264.806


def mrs_fwhm(wave_um):
    """MRS PSF FWHM, arcsec: the linear fit in the MIRI MRS documentation."""
    return 0.033 * np.asarray(wave_um) + 0.106


def per_pixel(wave_um, point_flux, fwhm_arcsec, pixel_arcsec):
    """Point-source limit -> limit in one pixel."""
    return point_flux / np.sqrt(n_eff(fwhm_arcsec, pixel_arcsec))


def jist_nsigma(fn, config, texp=JWST_TEXP, nsigma=5, trim=1):
    """Wavelength [um] and n sigma point-source sensitivity [Jy] for one config.

    `trim` drops that many points from each end of the grid.  The first and
    last sample of every MRS sub-band and every grating sits on the edge of the
    wavelength solution, where the S/N JIST reports drops abruptly; plotted,
    those points appear as a narrow spike at each band boundary rather than as
    a feature of the sensitivity.
    """
    data = json.load(open(jist_dir + fn))
    cfg = data['configs'][config]
    wave = np.array(cfg['wave_um'])
    sn = np.array(cfg['sn'])
    ok = sn > 0  # JIST reports saturated points as S/N = 0
    wave, sn = wave[ok], sn[ok]
    if trim and wave.size > 2 * trim + 2:
        wave, sn = wave[trim:-trim], sn[trim:-trim]
    flux = (data['input_flux_mjy'] * nsigma / sn
            * np.sqrt(data['texp_s'] / texp))
    return wave, (flux * u.mJy).to(u.Jy)


#: Pandeia per-pixel 5 sigma limits, computed with the MEASURED Galactic Centre
#: background rather than the ETC default zodiacal sky.  These supersede the
#: JIST route above for the plotted curves: JIST reports a POINT SOURCE limit,
#: and converting that to a per-pixel limit by dividing by sqrt(N_eff) breaks
#: where the PSF is undersampled -- at 2.4 um the NIRSpec PSF FWHM is about
#: 0.08", smaller than the 0.103" spaxel, so N_eff is about 1 and the
#: conversion returns the point-source number with its encircled-energy losses
#: still in it, about 3x too pessimistic.  Pandeia is run instead with a flat
#: EXTENDED source in MJy/sr, so no such conversion is involved.
PANDEIA_NPZ = jist_dir + 'pandeia_perpixel_5sigma.npz'
PANDEIA_CASE = 'gc'      # 'gc' = measured background; 'default' = minzodi
#: NIRSpec sees the same patch of sky NIRCam imaged, and the NIRCam mosaic
#: resolves out the stars that inflate the IRAC-beam background at 2-5 um.
#: The NIRSpec curves therefore use the (darker, 5.9x) NIRCam sky, which is
#: also the level being measured.  MRS and MIRI imaging keep the Spitzer
#: background, since no NIRCam measurement exists past 5 um.
NIRSPEC_CASE = 'nircam'


def pandeia_curve(mode, case=PANDEIA_CASE):
    """(wavelength um, 5 sigma Jy per pixel) for one mode, or None."""
    if not os.path.exists(PANDEIA_NPZ):
        return None
    with np.load(PANDEIA_NPZ, allow_pickle=True) as z:
        key = '%s/%s/limit_Jy_per_pixel' % (mode, case)
        if key not in z.files:
            return None
        wave = np.array(z['%s/%s/wavelength_um' % (mode, case)])
        flux = np.array(z[key])
    # The first and last samples of every grating segment sit on the edge of
    # the wavelength solution, where the reported S/N collapses and the limit
    # spikes by orders of magnitude.  Those are band edges, not sensitivity,
    # so they are masked out the same way the JIST curves were trimmed.
    good = np.isfinite(flux) & (flux > 0)
    if good.sum() > 4:
        flux = np.where(good & (flux < 5.0 * np.median(flux[good])),
                        flux, np.nan)
    return wave, flux


# MIRI imaging: the broad-band filters from 7.7 um out past the SED peak.
# F1130W is the narrow PAH filter and is the least sensitive of the set.
#
# These are SINGLE PIXEL limits at a 100 s exposure, not the PSF-weighted
# point-source limits used for the spectroscopy curves.  JIST reports the flux
# of a point source detected at n sigma with its light summed over the PSF; a
# measurement that uses one 0.11" pixel instead collects only the fraction of
# that light which lands in the peak pixel, so the source has to be brighter by
# sqrt(N_eff), where N_eff = 4 pi sigma_PSF^2 / A_pix = 2.266 (FWHM/pixel)^2 is
# the number of pixels the PSF spreads over.  The MIRI imager PSF is
# diffraction limited, FWHM = 1.025 lambda / D with D = 6.5 m.
MIRI_TEXP = 67.         # seconds per image: 4 dithers x 16.65 s, FASTR1,
                        # 6 groups, from the APT times report
MIRI_PIXEL = 0.11       # arcsec, MIRI imager


def miri_n_eff(wave_um, pixel_arcsec=MIRI_PIXEL):
    """Pixels the diffraction-limited MIRI PSF spreads over, floored at 1."""
    return n_eff(diffraction_fwhm(wave_um), pixel_arcsec)


miri_filters = ('F770W IMAGER', 'F1000W IMAGER', 'F1130W IMAGER',
                'F1280W IMAGER', 'F1800W IMAGER', 'F2100W IMAGER',
                'F2550W IMAGER')
miri_pts = [jist_nsigma('jist_MIRI_Imaging.json', f, texp=MIRI_TEXP, trim=0)
            for f in miri_filters]
miri_wls = np.array([w[0] for w, f in miri_pts]) * u.um
miri_point = u.Quantity([f[0] for w, f in miri_pts])
miri_flx = miri_point / np.sqrt(miri_n_eff(miri_wls.value))
_pan = [pandeia_curve('miri_imaging_%s' % f.split()[0].lower())
        for f in miri_filters]
if all(c is not None for c in _pan):
    miri_wls = np.array([float(c[0][0]) for c in _pan]) * u.um
    miri_flx = u.Quantity([float(c[1][0]) for c in _pan], u.Jy)
    print("  MIRI imaging from pandeia (%s background)" % PANDEIA_CASE)
for name, wl, fpt, fpx in zip(miri_filters, miri_wls, miri_point, miri_flx):
    print("  %-14s %5.2f um  point %.3g Jy  per pixel %.3g Jy  (N_eff %.1f)"
          % (name, wl.value, fpt.value, fpx.value,
             miri_n_eff(wl.value)))
dots, = pl.plot(miri_wls, miri_flx, 'o')

mirit = pl.text(24, 3.2e-5, 'JWST MIRI (proposed)', color=dots.get_color(),
                weight='bold', ha='center', fontsize=11, va='center',)
pl.annotate('', xy=(12.79, 3.13e-6), xytext=(15.5, 1.7e-5),
            arrowprops=dict(facecolor=dots.get_color(), arrowstyle='->',
                            connectionstyle='arc3,rad=0.15', shrinkB=6,
                            edgecolor=dots.get_color()))
mirit.set_bbox(dict(facecolor='white', alpha=0.75, edgecolor='none'))




#pl.text(300, 50, 'Herschel', color='k', ha='center')
#pl.text(25, 2, 'Spitzer', color='k', ha='center')

pl.text(1.5e3, 0.085, 'SMA', color='r', ha='center')

# MIRI MRS: one curve per sub-band, drawn in a single color
mrs_color = 'indigo'
mrs_curves = {}
for band in ('CH1 SHORT', 'CH1 MEDIUM', 'CH1 LONG',
             'CH2 SHORT', 'CH2 MEDIUM', 'CH2 LONG',
             'CH3 SHORT', 'CH3 MEDIUM', 'CH3 LONG',
             'CH4 SHORT', 'CH4 MEDIUM', 'CH4 LONG'):
    pan = pandeia_curve('miri_mrs_%s_%s' % (band.split()[0].lower(),
                                            band.split()[1].lower()))
    if pan is None:
        wave, flux = jist_nsigma(
            'jist_MIRI_Medium-Resolution_Spectroscopy.json',
            band, texp=MRS_TEXP[band.split()[1]])
        flux = per_pixel(wave, flux, mrs_fwhm(wave), jwst_pixel_arcsec(wave))
    else:
        wave, flux = pan
    mrs, = pl.plot(wave, flux, linewidth=1, color=mrs_color)
    mrs_curves[band] = (np.asarray(wave), np.asarray(flux))


def _mrs_point(band, wave_um):
    """Point on a plotted MRS curve nearest `wave_um`, for the arrow head."""
    wave, flux = mrs_curves[band]
    good = np.isfinite(flux) & (flux > 0)
    idx = np.argmin(np.abs(wave[good] - wave_um))
    return float(wave[good][idx]), float(flux[good][idx])


pl.annotate('JWST MRS\n(proposed)', xy=(10, 1), xytext=(5, 10),
            color=mrs_color, weight='bold', ha='center', fontsize=14, va='center')

# land the head on the ch3 curve rather than in empty space above it; the
# drop is steep enough that the crossing of the ISO spectrum reads clearly
# _mrs_head = _mrs_point('CH3 MEDIUM', 15.0)
# ch3 medium cuts through IRS, that was wrong.
_mrs_head = _mrs_point('CH4 MEDIUM', 20.0)
pl.annotate('', xy=(_mrs_head[0], _mrs_head[1] * 1.45), xytext=(8.0, 1.6),
            arrowprops=dict(facecolor=mrs_color,
                            connectionstyle="arc3,rad=-0.18",
                            arrowstyle='->', shrinkB=4,
                            edgecolor=mrs_color,),
            ha='left', va='bottom')

# NIRSpec IFU: the two configurations this programme takes -- the
# high-resolution gratings G235H (1.66-3.17 um) and G395H (2.87-5.27 um).
# The G140H pairings and the prism are not part of the proposal.
nirspec_color = 'darkviolet'
NIRSPEC_SPAXEL = 0.10      # arcsec, NIRSpec IFU spaxel
nirspec_curves = {}
for config in ('F170LP IFU G235H', 'F290LP IFU G395H'):
    pan = pandeia_curve('nirspec_ifu_%s_%s'
                        % (config.split()[-1].lower(), config.split()[0].lower()),
                        case=NIRSPEC_CASE)
    if pan is None:
        wave, flux = jist_nsigma('jist_NIRSpec_IFU.json', config,
                                 texp=NIRSPEC_TEXP[config])
        flux = per_pixel(wave, flux, diffraction_fwhm(wave, factor=1.03),
                         NIRSPEC_SPAXEL)
    else:
        wave, flux = pan
    pl.plot(wave, flux, linestyle='-', linewidth=1.6, color=nirspec_color,
            zorder=-4)
    nirspec_curves[config.split()[-1]] = (np.asarray(wave), np.asarray(flux))


def _curve_point(config, wave_um):
    """Point on a plotted NIRSpec curve nearest `wave_um`, for arrow heads."""
    wave, flux = nirspec_curves[config]
    good = np.isfinite(flux)
    idx = np.argmin(np.abs(wave[good] - wave_um))
    return float(wave[good][idx]), float(flux[good][idx])


pl.annotate('NIRSpec IFU\n(proposed)', xy=(1.04, 2.6e-4), xytext=(1.04, 2.6e-4),
            color=nirspec_color, weight='bold', ha='left', fontsize=13, va='center')
# one arrow per grating; the prism is no longer part of the programme, so both
# arrows land on solid curves
_g235h = _curve_point('G235H', 1.95)
_g395h = _curve_point('G395H', 3.6)
for tail, head, rad in (((1.35, 7.0e-5), (_g235h[0], _g235h[1] * 1.4), 0.22),
                        ((2.10, 7.0e-5), (_g395h[0], _g395h[1] * 1.4), -0.22)):
    pl.annotate('', xy=head, xytext=tail,
                arrowprops=dict(facecolor=nirspec_color,
                                connectionstyle="arc3,rad=%g" % rad,
                                arrowstyle='->',
                                edgecolor=nirspec_color,),
                ha='left', va='bottom')

pl.axis([1.0,5000,1e-7,200]);

from matplotlib.transforms import Bbox
# AnchoredPositionLocator does not exist in matplotlib (InsetPosition, the
# class that did this job, was removed in 3.8).  Setting the inset's position
# directly does the same thing: drop the locator that ax.inset_axes installed,
# then place the axes at new_bounds, expressed in `ax` axes coordinates and
# converted to the figure coordinates set_position expects.
new_bounds = [0.65, 0.10, 0.31, 0.30]
for artist in blah:      # the connectors drawn for the inset's old position
    artist.remove()
axins.set_axes_locator(None)
axins.set_position(Bbox.from_bounds(*new_bounds)
                   .transformed(ax.transAxes)
                   .transformed(ax.figure.transFigure.inverted()))
blah = mark_inset_behind(ax, axins, loc1=3, loc2=4, zorder=-5)
axins.set_facecolor('white')
axins.set_zorder(10)




# Check the layout mechanically rather than by eye: every label is tested
# against every curve, marker, arrow and other label.  Anything printed here
# is a text-over-line or text-over-text collision in the saved figure.
from figure_collisions import report_collisions
report_collisions(pl.gcf(), pad=1.5,
                  ignore_pairs=[
                      # the inset's own tick labels sit on its axes by design
                      ('ALMA', 'Line2D'),
                  ])

pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_observed_B9_and_JWST_wide.pdf', bbox_inches='tight')
pl.savefig('/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/SED_with_observed_B9_and_JWST_wide.png', bbox_inches='tight')

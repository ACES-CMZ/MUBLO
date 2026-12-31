#!/usr/bin/env python3
"""
Public Chandra ACIS-I observations with the MUBLO on a chip, with dates, livetimes and off-axis angles.

    python -I chandra_coverage.py work/exposure_times/chanmaster.xml work/exposure_times/chandra_fov \
        work/exposure_times/chandra_acisi_near_mublo.ecsv

chanmaster.xml: HEASARC TAP query of chanmaster within 0.6 deg of Sgr A* (votable).
chandra_fov/<obsid>.fov1.fits.gz: level-1 field-of-view files from
    https://cxc.cfa.harvard.edu/cdaftp/byobsid/<last digit>/<obsid>/primary/
for the ACIS-I observations with a nominal target within 20' of the MUBLO.  The survey pointings all carry the same
nominal target position, so the coverage has to be taken from these polygons and not from the catalogue position.
"""
import sys, glob, os, numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.path import Path
S=SkyCoord(266.4905821,-28.9529931,unit='deg')
t=Table.read(sys.argv[1],format='votable'); t.rename_column(t.colnames[0],'obsid')
info={int(r['obsid']):r for r in t if not np.ma.is_masked(r['time'])}
rows=[]; bad=[]
for f in sorted(glob.glob(sys.argv[2]+'/*.fits.gz')):
    o=int(os.path.basename(f).split('.')[0])
    try:
        h=fits.open(f)
    except OSError as e:
        bad.append((o,str(e)[:60])); continue
    hdu=[x for x in h[1:] if 'X' in (x.columns.names if hasattr(x,'columns') else [])]
    if not hdu: bad.append((o,'no X')); continue
    d,hd=hdu[0].data,hdu[0].header
    on=None
    for r in d:
        x,y=np.array(r['X'],float),np.array(r['Y'],float); g=np.isfinite(x)&np.isfinite(y)&(x!=0)
        w=WCS(naxis=2); w.wcs.ctype=['RA---TAN','DEC--TAN']; w.wcs.crval=[hd['TCRVL1'],hd['TCRVL2']]; w.wcs.crpix=[hd['TCRPX1'],hd['TCRPX2']]; w.wcs.cdelt=[hd['TCDLT1'],hd['TCDLT2']]
        sx,sy=w.wcs_world2pix(S.ra.deg,S.dec.deg,1); k=abs(hd['TCDLT2'])*3600; p=np.c_[(x[g]-sx)*k,(y[g]-sy)*k]
        if len(p)>2 and Path(p).contains_point((0,0)):
            q=np.vstack([p,p[:1]]); a,b=q[:-1],q[1:]; ab=b-a
            u=np.clip(-(a*ab).sum(1)/np.maximum((ab**2).sum(1),1e-9),0,1)
            on=(int(r['CCD_ID']) if 'CCD_ID' in d.names else -1, float(np.hypot(*(a+u[:,None]*ab).T).min()))
    r=info[o]
    pnt=SkyCoord(hd['RA_PNT'],hd['DEC_PNT'],unit='deg').separation(S).arcmin if 'RA_PNT' in hd else np.nan
    rows.append((o,str(r['name']).strip(),Time(float(r['time']),format='mjd').strftime('%Y-%m-%d'),float(hd.get('EXPOSURE') or r['exposure']),round(pnt,2),on[0] if on else -1,round(on[1],0) if on else np.nan,str(r['pi']).strip(),str(r['sequence_number'])))
T=Table(rows=rows,names='obsid name date exposure_s offaxis_arcmin ccd edge_arcsec pi sequence_number'.split()); T.sort('date')
print('files',len(T),'bad',bad)
O=T[T['ccd']>=0]; y=np.array([int(d[:4]) for d in O['date']])
O[y>=2015].pprint_all()
cm=O['name']=='CMZ Molecular Cloud'; e=O['exposure_s']/1e3
def p(l,m): print('%-45s n=%3d %.1f ks  %s .. %s'%(l,m.sum(),e[m].sum(),min(O['date'][m]) if m.any() else '',max(O['date'][m]) if m.any() else ''))
p('all on chip',y>0); p('2015-2022',(y>=2015)&(y<=2022)); p('CMZ survey 2021-22',cm&(y<=2022)); p('CMZ survey 2021-23',cm&(y<=2023)); p('CMZ survey 2023-26',cm&(y>=2023)); p('Clavel',O['pi']=='Clavel'); p('before 2015',y<2015); p('through 2023',y<=2023)
for m in (3,4,5,6,7): p('offaxis<%d, 2015-22'%m,(O['offaxis_arcmin']<m)&(y>=2015)&(y<=2022)); 
for m in (3,4,5,6,7): p('offaxis<%d, thru 2023'%m,(O['offaxis_arcmin']<m)&(y<=2023))
O.meta={'comments':['Public ACIS-I observations whose level-1 field-of-view polygon (fov1) contains the MUBLO; HEASARC chanmaster + Chandra archive, retrieved 2026-12-30',
 'exposure_s: EXPOSURE (livetime) from the fov1 header, no vignetting, dither or bad-pixel correction; offaxis from RA_PNT/DEC_PNT; edge = distance to the nearest chip edge']}
O.write(sys.argv[3],format='ascii.ecsv',overwrite=True)

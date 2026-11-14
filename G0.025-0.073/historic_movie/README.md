# MUBLO historic imaging movie
Run order: `python vvv_year_stacks.py v2` (VVV/VVVX year stacks from /orange/adamginsburg/vvv_lc_work cutouts), then
`python historic_movie.py v2`. Output `v2/mublo_historic_movie.gif` (21 frames, 1 s each, 10" box, north up),
`v2/historic_frames.npz` (all frames on a 0.1" grid, 40" box).
Epochs: HST WFPC2 F606W 1998.63 (no stars at MUBLO in box, WCS only), 2MASS Ks 2000.77, HST NICMOS F190N 2008.32,
VVV Ks 2010-2019 + VVVX 2021-22 (year stacks), HST WFC3/IR F127M/F139M 2011.12, F153M 2011.37 and 2012.73,
GNS HAWK-I Ks 2015.43 (local Field6_chip3holo_2_cal.fits), JWST NIRCam F212N 2026.72.
Each frame is cross-correlated against the VVV 2013 stack (shift cap 3", corr error <0.8) else WCS only.
Checked and not usable: HAWK-I 2019 Ks (0103.B-0262) misses MUBLO by ~15"; UKIDSS GCS/GPS (WFAU down, GC not in GCS).

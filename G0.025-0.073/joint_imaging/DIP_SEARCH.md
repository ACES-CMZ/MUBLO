# F480M compact-dip search (MUBLO analogs)

Scripts (in `joint_imaging/`): `jwst_dip_search.py` (disk-minus-annulus matched filter, all 68 fields of
JWST 10678 F480M star-subtracted residuals, 927.6 arcmin^2), `jwst_dip_vet.py` (profile/symmetry/star-count
vetting vs the measured MUBLO hole), `jwst_dip_inject.py` (injection-recovery).

Results (2026-11-13):
- Filter alone: 2430 dips / 10549 bumps at S/N>=4; 491 star-free dips after physical cuts. MUBLO is S/N -6 to -6.5
  (r=0.5", dI ~ -8 MJy/sr, ~0.39 x local bg) -- not unique by S/N.
- Vetting (S/N>=5, no star at the position): 236 dips -> 11 pass the MUBLO-like cuts
  (amp 0.5-2, ring-profile corr>0.9, rel<0.5, weakest quadrant>0.4 of mean, sector spread<0.7 of depth);
  MUBLO itself is recovered (o061 and o069 = one object). Mirrored cuts on 477 bumps: 0 pass.
- Visual check of the other 9 (`work/dip_search/vetted_survivors_montage.png`, untracked): 6 sit on bright-star diffraction-spike
  subtraction residuals (o083, o085 x2, o066, o069@266.517, o071). Plausible compact analogs, all weaker than
  MUBLO (S/N -5.3 to -5.5): o064 (266.4113,-28.9330), o116 (266.7749,-28.5320), o086 (266.4991,-28.7127).
- Star counts: MUBLO has no F212N deficit (p=0.36 in o069). o086 has n=0 vs 16 expected (p~1e-7) but is next to
  a bright-star residual; o064 p=0.008; o116 p=0.07.
- ACES 3 mm continuum (12m, 2.3" beam): MUBLO 2.2 mJy/beam (8 sigma); o064 1.8 sigma, o116 2.1 sigma, others <2.3 sigma;
  o086 and one o085 position are outside the ACES footprint.
- ACES SO 3(2)-2(1) and CS 2-1 line mosaics (aces_blind_search.py, notes ACES_BLIND_SEARCH.md): no broad line at o064 or o116
  (SO S/N +3.1 at -142 km/s and -1.3 in the sigma_v = 65 km/s template; a line of 0.11 x the MUBLO's amplitude would be 5x the
  local filter noise); o086 is outside both mosaics.
- Injection-recovery (MUBLO-shaped dips in 8 fields, 96 per depth): search recovers 3%/36%/77%/94% at central
  depth 0.15/0.25/0.40/0.60 x local bg; fraction also passing the cuts: 0/4/36/71%. At MUBLO's depth the cuts keep
  ~36%, so the 3 plausible analogs imply order ten similar-depth objects, with large uncertainty.
Caveats: the dip/bump asymmetry in the raw search is not explained; the vetting cuts were tuned on MUBLO itself;
injected dips go onto residuals that already include real structure, so recovery is a property of this data set only.

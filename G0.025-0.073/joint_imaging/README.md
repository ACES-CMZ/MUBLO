# Joint multi-configuration imaging of the MUBLO (2025.1.00021.S)

Line and continuum imaging that combines both array configurations of every band
observed twice.

## Which bands qualify

| band | frequency | TM1 (extended) | TM2 (compact) | joint image |
|------|-----------|----------------|---------------|-------------|
| B3   | 85-99 GHz | `X67e8`        | —             | no, one configuration only |
| B7   | 330-345 GHz | `X67e2` (0.061x0.048") | `X67e4` (0.253x0.183") | yes |
| B9   | 630-652 GHz | `Xa2f` (0.067x0.046")  | `Xa31` (0.368x0.258")  | yes |

The two configurations of B7 share the spectral setup (spw 25/27/29/31), as do
the two of B9 (spw 45-59), so the visibilities combine directly.

## Self-calibration

Pipeline self-calibration converged for all four members that enter the joint
images and improved the delivered continuum dynamic range in each case:

| member | config | DR without selfcal | DR with selfcal |
|--------|--------|-----|-----|
| X67e2 | B7 TM1 | 10.2 | 11.4 |
| X67e4 | B7 TM2 | 84.9 | 91.2 |
| Xa2f  | B9 TM1 |  9.3 | 10.0 |
| Xa31  | B9 TM2 | 46.3 | 55.9 |

so the self-calibrated visibilities are used. `image_joint.py` re-reads
`sc_success` from each member's `*selfcal.json` at run time and falls back to
the regular calibration for any member whose self-calibration did not converge
(Band 3 is the one member of the program where it failed). When the two
configurations of a band disagree, each MS is split with its own preferred
column so tclean sees a single uniform data column.

## Pipeline

```
run_download_b9.sbatch   fetch the B9 raw ASDMs + auxiliary packages (~156 GB)
run_restore.sbatch       scriptForPI restore per member OUS  ->  *_targets.ms
run_image.sbatch         joint tclean per band, continuum and per-spw cubes
```

Submit the whole chain with SLURM dependencies:

```bash
./submit_all.sh --dry-run     # print the sbatch commands
./submit_all.sh               # 1 download + 4 restores + 2 continuum + 12 cubes
```

Completed stages are detected and skipped, so `submit_all.sh` can be re-run
after a failure without redoing finished work.

Individual stages:

```bash
sbatch --export=ALL,MEMBER=B7_TM1 run_restore.sbatch
sbatch --export=ALL,BAND=B7,IMTYPE=cont run_image.sbatch
sbatch --export=ALL,BAND=B9,IMTYPE=line,SPW=45 run_image.sbatch
```

## Restore stage

`restore_member.py` runs the ALMA-delivered `member.*.scriptForPI.py` with
`DOCONTSUB=True`, which executes

```
hifa_restoredata -> hif_mstransform -> hifa_flagtargets -> hif_uvcontsub -> hif_selfcal
```

and leaves in `<member>/calibrated/working/`:

- `<asdm>_targets.ms` — science targets, continuum + lines
- `<asdm>_targets_line.ms` — the same, continuum subtracted using `cont.dat`

with `DATA` = pipeline calibration and `CORRECTED_DATA` = pipeline calibration
plus the delivered self-calibration. `hif_selfcal` runs in restore mode: it
applies the `sc_workdir__*` gain tables shipped inside
`calibration/*auxproducts.tgz` instead of solving again.

B3 and B7 already have `raw/`, `calibration/` and `script/` on disk. B9 was
fetched product-only, so `download_b9_raw.py` gets its ASDMs and auxiliary tars
first (Xa2f 2x56 GB, Xa31 42 GB, plus 2 GB of auxiliary packages).

CASA build: `casa-6.6.6-17-pipeline-2025.1.0.35` (the delivery was reduced with
CASA 6.6.6.18 / pipeline 2025.1.0.37).

## Imaging stage

Set in `config.py`, per band:

| | B7 | B9 |
|---|---|---|
| cell | 0.009" | 0.009" |
| continuum image | 3600 px = 32.4" | 1800 px = 16.2" |
| cube image | 512 px = 4.6" | 512 px = 4.6" |
| channel binning | 2 (1.74 km/s) | 4 (1.83 km/s) |
| spws | 25, 27, 29, 31 | 45, 47, 49, 51, 53, 55, 57, 59 |

The continuum images span the full primary-beam field of view: 32.4" covers the
29.6" of the delivered B7 TM2 image, and 16.2" covers the 15.7" of B9 TM2. The
cell is set by the TM1 beam (~5 pixels across the minor axis) and applies to the
whole image, so the continuum images are large; the cubes stay affordable by
covering only a 4.6" box around the MUBLO.

Continuum imaging uses the pipeline `cont.dat` line-free selection (4.9 GHz of
the 7.5 GHz in B7). `cont.dat` records LSRK frequency ranges while MS selection
works in the MS frame, so `image_joint.py` converts them to per-EB channel
ranges with `ms.cvelfreqs`.

`mtmfs`/`nterms=2` with scales `[0, 5, 15]` px for continuum, `hogbom` with
`restoringbeam='common'` for cubes; `briggs` `robust=0.5`; auto-multithresh
masking; `nsigma` stopping (2 for continuum, 3 for cubes) rather than fixed
thresholds, so the per-channel noise sets the cleaning depth.

### Cube spectral axis

The two configurations were executed months apart, so their spectral windows sit
at different LSRK frequencies — 59.9 MHz in Band 9 (636.0310 vs 635.9711 GHz for
spw 45), which is 61 native channels. Over that non-overlapping edge only one
configuration contributes, the synthesised beam there is the single-configuration
beam, and `restoringbeam='common'` then keys the entire cube to it: the first
attempt produced B9 cubes at 0.346x0.229" instead of the ~0.091x0.061" that 465
of 480 channels actually had.

`common_spectral_axis()` therefore sets tclean `start`/`width`/`nchan` from the
LSRK range the two configurations share. The range comes from the delivered
per-configuration pipeline cubes, whose `SPECSYS=LSRK` axes the pipeline derived
over the whole execution; `ms.cvelfreqs` converts at a single timestamp and lands
~20 MHz low in Band 9, which is enough to readmit edge channels.

Resulting cubes: B7 935-951 channels at ~1.7 km/s, B9 462 channels at ~1.8 km/s,
with per-channel beams uniform to within 0.2% of the median in every cube.

Cubes are made from `*_targets.ms`, keeping the continuum in. The MUBLO line
width is sigma ~ 160 km/s, i.e. FWHM ~ 380 km/s = 0.43 GHz at 337 GHz, which is
a sizeable fraction of a spectral window, so the `cont.dat` "line-free" ranges
may contain its wings. Pass `CONTSUB=1` to image the pipeline
continuum-subtracted MSs instead.

## Outputs

```
work/images/<band>/G0.025-0.073_<band>_joint_cont.image.tt0[.pbcor].fits
work/images/<band>/G0.025-0.073_<band>_joint_spw<N>.image[.pbcor].fits
work/logs/casa_*.log
```

`work/` is excluded from git.

## CS excitation and the resolved dust SED

Two further scripts use the joint images for a pixel-by-pixel CS analysis.

`apply_jvm.py` has to run first. tclean restores an image as
`model (*) clean_beam + residual`, but the residual is in Jy per *dirty* beam,
and the joint dirty beam is a narrow core on a broad plateau from the compact
configuration, so its volume is about 2.5x the fitted Gaussian's. That is
harmless in a deeply cleaned image and not harmless in these cubes, which clean
only to nsigma=3 and over most channels have nothing to clean, leaving the
restored cube essentially pure residual with every brightness overstated by
1/epsilon. The symptom: the CS 7-6 cube's continuum baseline integrated over
r=1" gave 199 mJy against 92 mJy for the continuum image of the same data, a
ratio of 2.16 where 1/epsilon = 2.34. The script writes `*.JvM.image.fits` using
`image - (1 - epsilon) * residual`, with epsilon = Omega_clean/Omega_dirty
measured per channel from the PSF out to its first null. After correction the
cube and continuum agree to 4% in Band 7 and 16% in Band 9, and the matched
continuum fluxes reproduce the independent TM2 aperture photometry.

`make_matched_cubes.py` then puts three CS lines and three continuum bands on
one 0.25" circular beam and one 0.05" pixel grid:

| line | frequency | E_u/k | data |
|---|---|---|---|
| CS 2-1 | 97.981 GHz | 7.1 K | Band 3 spw29, single configuration |
| CS 7-6 | 342.883 GHz | 65.8 K | Band 7 spw29, joint |
| CS 13-12 | 636.532 GHz | 213.9 K | Band 9 spw45, joint |

Band 3 has no joint image because it was observed once. Its products are used as
delivered: CS 2-1 is detected there at 44 sigma, so the pipeline cleaned those
channels deeply and the model rather than the residual dominates.

`cs_rotation_diagram.py` fits a Gaussian plus a constant baseline per pixel
(the constant absorbs the continuum, which the cubes retain), converts to
N_u/g_u, places a matched-filter limit on CS 13-12 using the CS 7-6 profile of
the same pixel, and solves the two-point rotation diagram. It also fits the
three continuum points per pixel and compares the two.

Outputs land in `work/cs_analysis/` (27 maps, `summary.txt`, `cs_regions.ecsv`)
and `png_figures/CS_rotation_diagram_*`.

## Dust composition

`dust_opacity.py` computes absorption opacity per gram of dust from optical
constants: optool's `lnk_data` tables (amorphous carbon Zubko+96 and
Preibisch+93, astrosilicate, pyroxene Mg70) and Draine's graphite dielectric
functions (1/3-2/3 rule for the two axes). Grains are MRN a^-3.5,
0.005-0.25 um, as Mie spheres, DHS (hollow spheres, f_max = 0.8) or CDE in the
small-particle limit, plus a Mie-sphere "grown" distribution to 1 mm. n and k
are extrapolated as power laws past the end of each table. optool itself is
not built; the code here only reads its data files.

`carbon_dust_sed.py` fits the MUBLO continuum with each opacity and with
external carbon/silicate mixtures (carbon mass fraction f_C, one T_d):
optically thin integrated fits of the total (1") and long-baseline core
SEDs, and per-pixel Sigma_dust, T_d fits with tau carried on the matched
images, summed over r < 1". Outputs land in `work/dust_sed/carbon/` and
`png_figures/MUBLO_dust_carbon_vs_silicate.*`.

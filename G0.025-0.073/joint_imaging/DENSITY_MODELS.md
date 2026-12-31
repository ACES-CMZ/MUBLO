> **Superseded (2026-11-14).** The baseline below used the 0.25" matched continuum, a uniform dust temperature without the
> T_d ~ 15 K prior, and CO populations with doubled collision rates (fixed since; CO 3-2 is saturated either way). The current
> analysis (native-resolution dust fits, `shell_env` profile, centre comparison, asymmetry, 3D joint fits) is in
> `reports/density_structure.html`; scripts: `native_dust_profiles.py`, `fit_density_models.py`, `run_line_models.py`,
> `centre_comparison.py`, `dust_asymmetry.py`, `model3d.py`, `obs3d.py`, `fit3d.py`, `plot3d.py`, `build_reports.py`.

# Radial density-structure models (density_models.py, run_density_models.py, plot_density_models.py)

Spherical, radially expanding cloud; dust continuum (OH94 mrn6, gas:dust 100, 8.2 kpc) and CO / 13CO / SO line
moment 0 (Sobolev LVG populations from LAMDA, then formal ray trace with dust absorption), 0.25" beam.
Density: uniform sphere, top-hat shell (2000-3000, 2500-3000 au), n ~ r^-p (p = 1, 1.5, 2, 3; 200-3000 au).
Velocity: constant 60 km/s, or 60 km/s (r/2500 au)^-a with a = 0.5, 1 (capped at 400 km/s).
Each density profile is scaled in gas mass to the Band 7 central flux (13.9 mJy/beam). T = 30 K, X(CO) = 1e-4,
X(13CO) = 4e-6, X(SO) = 1e-8 (all constant).

Baseline results (T0 = 30 K, `work/density_models/summary_T30.txt`):
- Gas mass for the B7 peak: 3.3 (r^-3) to 16 (shell 2500-3000) Msun; shells need 13-16, uniform 8.
  Fraction of the mass inside 1000 au: 0 for shells, 4-59% for the uniform/power-law profiles.
- B3 is reproduced within 3% (T = 30 K); B9 is over-predicted by 1.5-1.8, so 30 K is too warm or the
  B9 emission is more optically thick / diluted than modelled.
- 0.25" dust profiles cannot separate the models: all fall faster than observed beyond 0.5" (R_out = 3000 au is
  too small for the outer profile), the thin shells show a limb-brightened ring (peak at 0.2") the matched maps
  do not, but a compact central source would hide that.
- Lines: constant-V shells give sharp double horns at +-60 km/s; V falling outward smooths and broadens them.
  The observed SO 8-7 central spectrum is too noisy for more than a qualitative statement. SO 8(8)-7(7) is
  over-predicted 3-4x at X(SO) = 1e-8; the matched SO 3(2)-2(1) moment includes ambient-cloud emission, so it
  is not comparable. No matched CO cube exists, so CO is prediction only.
Caveats: the Sobolev populations ignore the dust radiation field; sphericity; 0.25" beam only.

#!/usr/bin/env python3
"""
Put the three CS lines and the three continuum bands on a common beam and grid.

A rotation diagram compares line strengths across bands, so every input has to
represent the same solid angle and the same sky pixels.  This script cuts each
input around the MUBLO, convolves it to a common circular beam, converts to
brightness temperature, and reprojects onto one pixel grid.

Inputs, and why each comes from where it does:

    CS 2-1    97.981 GHz  E_u/k   7.1 K  Band 3 spw29, delivered pipeline cube.
                                         Band 3 was observed in one array
                                         configuration only, so there is no
                                         joint image for it.
    CS 7-6   342.883 GHz  E_u/k  65.8 K  Band 7 spw29, joint TM1+TM2 cube.
    CS 13-12 636.532 GHz  E_u/k 213.9 K  Band 9 spw45, joint TM1+TM2 cube.

The joint products used here are the JvM-corrected ones written by
``apply_jvm.py``.  Without that correction the barely-cleaned cubes carry their
residual in Jy per dirty beam and every brightness is overstated by 1/epsilon,
about 2.4.  The Band 3 products are the ALMA pipeline's own and are used as
delivered: CS 2-1 is detected there at 44 sigma, so the pipeline cleaned those
channels deeply and the model, not the residual, dominates.  The same is not
true of the fainter CS 7-6, which is why the correction matters for it.

    continuum  92.7 GHz  Band 3, delivered (single configuration)
               338   GHz  Band 7, joint
               642   GHz  Band 9, joint

The common beam is set by the coarsest input, Band 3 spw25 at 0.2045x0.1606".

Missing flux is not a concern at the scales of interest: the shortest baselines
give a largest recoverable scale of ~25" at 98 GHz, ~7" at 343 GHz and ~4" at
636 GHz, all far larger than the ~1" source, so convolving to a common beam is
enough to make the bands comparable.

Usage:
    python make_matched_cubes.py            # write work/matched/
    python make_matched_cubes.py --force    # rebuild even if outputs exist
"""
import argparse
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.convolution import convolve_fft
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_interp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import molecules as mol  # noqa: E402

OUTDIR = os.path.join(config.WORKROOT, "matched")

# Common resolution and grid.  The target has to enclose every input beam, and
# the coarsest is Band 3 spw25 at 0.2045x0.1606" (the lowest frequency of the
# program, 86 GHz).  0.25" circular clears that with margin; 0.05" pixels give
# five across it.
TARGET_BEAM = radio_beam.Beam(0.25 * u.arcsec)
CELL = 0.05 * u.arcsec
FIELD = 4.0 * u.arcsec
NPIX = int(round((FIELD / CELL).to(u.dimensionless_unscaled).value))

# Velocity range kept around each line.  The published CS 2-1 fit has
# v_cen = 47 km/s and sigma = 165 km/s, so +-700 km/s spans the line and leaves
# line-free channels at both ends for a baseline.
VSYS = 45.0
VWIDTH = 700.0

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")

B3_PRODUCT = os.path.join(
    config.MEMBERS["B7_TM1"]["path"].replace("X3833_X67e0", "X3833_X67e6")
    .replace("X3833_X67e1", "X3833_X67e7").replace("X3833_X67e2", "X3833_X67e8"),
    "product")

def _cube_paths():
    """Every science cube of the program, keyed by band and spw."""
    paths = {}
    for spw in (25, 27, 29, 31):
        paths["B3 spw%d" % spw] = os.path.join(
            B3_PRODUCT, "member.uid___A001_X3833_X67e8._G0.02467-0.0727_"
                        "_sci.spw%d.cube.I.pbcor.fits" % spw)
    for band in ("B7", "B9"):
        for spw in config.BANDS[band]["spws"]:
            paths["%s spw%d" % (band, spw)] = os.path.join(
                config.IMAGEDIR, band,
                "G0.025-0.073_%s_joint_spw%d.JvM.image.pbcor.fits" % (band, spw))
    return paths


def _coverage(paths):
    out = {}
    for label, path in paths.items():
        if not os.path.exists(path):
            continue
        hdr = fits.getheader(path)
        f0 = hdr["CRVAL3"] + (1 - hdr["CRPIX3"]) * hdr["CDELT3"]
        f1 = f0 + (hdr["NAXIS3"] - 1) * hdr["CDELT3"]
        out[label] = (min(f0, f1), max(f0, f1), path)
    return out


def build_line_table():
    """molecules.LINES, each resolved to the cube that covers it."""
    cover = _coverage(_cube_paths())
    table = {}
    for key, species, freq, eupper, loga, gu, transition, role in mol.LINES:
        fobs = freq * 1e9 * (1.0 - VSYS / 2.99792458e5)
        match = [(lab, p) for lab, (lo, hi, p) in cover.items() if lo < fobs < hi]
        if not match:
            print("   %s (%s %s) is not covered by any cube" % (key, species, transition))
            continue
        label, path = match[0]
        table[key] = dict(restfreq=freq * u.GHz, freq=freq, eupper=eupper,
                          loga=loga, gu=gu, key=key,
                          species=species, transition=transition, role=role,
                          band=label.split()[0], cube=label, path=path)
    return table


LINES = build_line_table()


# The joint continuum images are mtmfs tt0 planes exported with dropdeg, so they
# carry no spectral axis; their reference frequency is the tclean reffreq, which
# is what tt0 is defined at.  Band 3 keeps its CRVAL3.
CONTINUUM = {
    "B3": dict(path=os.path.join(B3_PRODUCT,
                                 "member.uid___A001_X3833_X67e8._G0.02467-0.0727_"
                                 "_sci.spw25_27_29_31.cont.I.tt0.pbcor.fits"),
               freq=None),
    "B7": dict(path=os.path.join(config.IMAGEDIR, "B7",
                                 "G0.025-0.073_B7_joint_cont.JvM.image.tt0.pbcor.fits"),
               freq=float(config.BANDS["B7"]["reffreq"].replace("GHz", "")) * u.GHz),
    "B9": dict(path=os.path.join(config.IMAGEDIR, "B9",
                                 "G0.025-0.073_B9_joint_cont.JvM.image.tt0.pbcor.fits"),
               freq=float(config.BANDS["B9"]["reffreq"].replace("GHz", "")) * u.GHz),
}


def target_wcs():
    """Common tangent-plane grid centred on the MUBLO."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.crval = [COORD.ra.deg, COORD.dec.deg]
    w.wcs.crpix = [NPIX / 2 + 0.5, NPIX / 2 + 0.5]
    cell = CELL.to(u.deg).value
    w.wcs.cdelt = [-cell, cell]
    w.wcs.cunit = ["deg", "deg"]
    return w


def spatial_cutout_slices(header, radius=2.6 * u.arcsec):
    """Index ranges of a box around the source, clipped to the array.

    The radius has to exceed half the diagonal of the output grid
    (4" / 2 * sqrt(2) = 2.83", so 2.6" plus the beam is close enough) or the
    corners of the reprojected map come back NaN and there is no source-free
    area left to measure noise in.
    """
    ww = WCS(header).celestial
    pix = abs(header["CDELT1"]) * u.deg
    x, y = [float(v) for v in ww.world_to_pixel(COORD)]
    half = int(np.ceil((radius / pix).to(u.dimensionless_unscaled).value))
    xs = max(0, int(x) - half)
    xe = min(header["NAXIS1"], int(x) + half + 1)
    ys = max(0, int(y) - half)
    ye = min(header["NAXIS2"], int(y) + half + 1)
    return xs, xe, ys, ye


def smoothing_kernel(native, pixscale):
    """Kernel taking ``native`` to TARGET_BEAM, plus the Jy/beam rescaling."""
    kernel_beam = TARGET_BEAM.deconvolve(native)
    kernel = kernel_beam.as_kernel(pixscale)
    kernel = kernel.array / kernel.array.sum()
    # convolving with a unit-sum kernel conserves total flux, so the result is
    # still per native beam; scale to per target beam
    scale = float(TARGET_BEAM.sr / native.sr)
    return kernel, scale


def to_kelvin(data_jy_per_beam, freq):
    """Jy/beam on the target beam -> K."""
    equiv = u.brightness_temperature(freq, TARGET_BEAM)
    return (data_jy_per_beam * u.Jy / u.beam).to(u.K, equivalencies=equiv).value


def process_cube(name, meta, twcs, force=False):
    out = os.path.join(OUTDIR, "%s_matched.fits" % name)
    if os.path.exists(out) and not force:
        print("   %s exists, skipping" % os.path.basename(out))
        return out

    print("== %s  (%s, %s)" % (name, meta["band"], os.path.basename(meta["path"])))
    hdul = fits.open(meta["path"], memmap=True)
    header = hdul[0].header
    native = radio_beam.Beam.from_fits_header(header)
    pixscale = abs(header["CDELT1"]) * u.deg
    restfreq = meta["restfreq"]

    nchan = header["NAXIS3"]
    f0 = header["CRVAL3"] + (1 - header["CRPIX3"]) * header["CDELT3"]
    freqs = (f0 + np.arange(nchan) * header["CDELT3"]) * u.Hz
    vel = (restfreq - freqs) / restfreq * 2.99792458e5 * u.km / u.s

    keep = np.where(np.abs(vel.value - VSYS) < VWIDTH)[0]
    if keep.size == 0:
        raise ValueError("%s: line at %s falls outside the cube" % (name, restfreq))
    c0, c1 = int(keep.min()), int(keep.max()) + 1
    xs, xe, ys, ye = spatial_cutout_slices(header)

    data = hdul[0].data
    sub = data[c0:c1, ys:ye, xs:xe] if data.ndim == 3 else data[0, c0:c1, ys:ye, xs:xe]
    sub = np.asarray(sub, dtype="float64")
    hdul.close()

    cut_wcs = WCS(header).celestial[ys:ye, xs:xe]
    kernel, scale = smoothing_kernel(native, pixscale)
    print("   native beam %.4fx%.4f\" -> %.3f\" circular  (scale x%.3f)"
          % (native.major.to(u.arcsec).value, native.minor.to(u.arcsec).value,
             TARGET_BEAM.major.to(u.arcsec).value, scale))
    print("   %d channels, %.2f to %.2f km/s, dv %.2f km/s"
          % (c1 - c0, vel[c0].value, vel[c1 - 1].value,
             abs(np.median(np.diff(vel[c0:c1].value)))))

    cut_header = cut_wcs.to_header()
    out_cube = np.empty((c1 - c0, NPIX, NPIX), dtype="float32")
    for i in range(sub.shape[0]):
        plane = sub[i]
        smoothed = convolve_fft(plane, kernel, nan_treatment="interpolate",
                                preserve_nan=True, allow_huge=True) * scale
        rep, _ = reproject_interp((smoothed, cut_header), twcs,
                                  shape_out=(NPIX, NPIX))
        out_cube[i] = to_kelvin(rep, restfreq)

    vout = vel[c0:c1].value
    hdr = twcs.to_header()
    hdr["CTYPE3"] = "VRAD"
    hdr["CUNIT3"] = "km/s"
    hdr["CRPIX3"] = 1.0
    hdr["CRVAL3"] = float(vout[0])
    hdr["CDELT3"] = float(np.median(np.diff(vout)))
    hdr["RESTFRQ"] = float(restfreq.to(u.Hz).value)
    hdr["SPECSYS"] = "LSRK"
    hdr["BUNIT"] = "K"
    hdr["BMAJ"] = TARGET_BEAM.major.to(u.deg).value
    hdr["BMIN"] = TARGET_BEAM.minor.to(u.deg).value
    hdr["BPA"] = 0.0
    hdr["LINE"] = name
    hdr["SPECIES"] = meta["species"]
    hdr["TRANSITN"] = meta["transition"]
    hdr["EUPPER"] = (meta["eupper"], "upper level energy / k [K]")
    hdr["LOGA"] = (meta["loga"], "log10 Einstein A [1/s]")
    hdr["GUPPER"] = (meta["gu"], "upper level degeneracy")
    hdr["ROLE"] = (meta["role"], "fit or limit")
    hdr["CUBE"] = meta["cube"]
    hdr["ORIGFILE"] = os.path.basename(meta["path"])

    os.makedirs(OUTDIR, exist_ok=True)
    fits.PrimaryHDU(out_cube, hdr).writeto(out, overwrite=True)
    print("   wrote %s  %s" % (out, out_cube.shape))
    return out


def process_continuum(band, meta, twcs, force=False):
    path = meta["path"]
    out = os.path.join(OUTDIR, "cont_%s_matched.fits" % band)
    if os.path.exists(out) and not force:
        print("   %s exists, skipping" % os.path.basename(out))
        return out

    print("== continuum %s  (%s)" % (band, os.path.basename(path)))
    hdul = fits.open(path, memmap=True)
    header = hdul[0].header
    native = radio_beam.Beam.from_fits_header(header)
    pixscale = abs(header["CDELT1"]) * u.deg
    freq = meta["freq"]
    if freq is None:
        freq = header["CRVAL3"] * u.Hz

    xs, xe, ys, ye = spatial_cutout_slices(header)
    plane = np.squeeze(hdul[0].data)
    while plane.ndim > 2:
        plane = plane[0]
    plane = np.asarray(plane[ys:ye, xs:xe], dtype="float64")
    hdul.close()

    kernel, scale = smoothing_kernel(native, pixscale)
    smoothed = convolve_fft(plane, kernel, nan_treatment="interpolate",
                            preserve_nan=True, allow_huge=True) * scale
    cut_header = WCS(header).celestial[ys:ye, xs:xe].to_header()
    rep, _ = reproject_interp((smoothed, cut_header), twcs, shape_out=(NPIX, NPIX))

    print("   native beam %.4fx%.4f\" -> %.3f\" circular, nu = %.3f GHz"
          % (native.major.to(u.arcsec).value, native.minor.to(u.arcsec).value,
             TARGET_BEAM.major.to(u.arcsec).value, freq.to(u.GHz).value))

    hdr = twcs.to_header()
    hdr["BUNIT"] = "Jy/beam"
    hdr["BMAJ"] = TARGET_BEAM.major.to(u.deg).value
    hdr["BMIN"] = TARGET_BEAM.minor.to(u.deg).value
    hdr["BPA"] = 0.0
    hdr["RESTFRQ"] = float(freq.to(u.Hz).value)
    hdr["BAND"] = band
    hdr["ORIGFILE"] = os.path.basename(path)

    os.makedirs(OUTDIR, exist_ok=True)
    fits.PrimaryHDU(rep.astype("float32"), hdr).writeto(out, overwrite=True)
    print("   wrote %s" % out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    twcs = target_wcs()
    print("common grid: %d x %d pixels of %.3f\" (%.1f\" field), beam %.2f\" circular"
          % (NPIX, NPIX, CELL.to(u.arcsec).value, FIELD.to(u.arcsec).value,
             TARGET_BEAM.major.to(u.arcsec).value))

    for name, meta in LINES.items():
        if not os.path.exists(meta["path"]):
            raise IOError("missing %s" % meta["path"])
        process_cube(name, meta, twcs, force=args.force)

    for band, meta in CONTINUUM.items():
        if not os.path.exists(meta["path"]):
            raise IOError("missing %s" % meta["path"])
        process_continuum(band, meta, twcs, force=args.force)

    print("\nmatched products in %s" % OUTDIR)


if __name__ == "__main__":
    main()

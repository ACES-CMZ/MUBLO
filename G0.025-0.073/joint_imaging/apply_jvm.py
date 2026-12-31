"""
Apply the JvM correction to the joint tclean products.

Run inside CASA:

    casa --nogui --nologger -c apply_jvm.py

Why this is needed
------------------

tclean restores an image as ``model (*) clean_beam + residual``.  The model term
is in Jy per clean beam, but the residual is in Jy per *dirty* beam, and for
these data the two differ by a factor of about 2.5: the dirty beam of a joint
TM1+TM2 dataset has a narrow core sitting on a broad plateau contributed by the
compact configuration, so its volume is much larger than the fitted Gaussian's.

That mismatch is harmless when an image is cleaned deeply enough that the
residual is negligible.  It is not harmless here.  The line cubes are cleaned
only to nsigma=3, and over most channels there is no emission to clean at all,
so the restored cube is essentially pure residual and every brightness is
overstated by 1/epsilon.

The symptom that exposed it: integrating the continuum baseline of the CS 7-6
cube over a 1" aperture gave 199 mJy, against 92 mJy for the continuum image of
the same data over the same aperture, a ratio of 2.16 where 1/epsilon = 2.34.

The correction (Jorsater & van Moorsel 1995; Czekala et al. 2021) rescales the
residual to clean-beam units:

    image_JvM = model (*) clean_beam + epsilon * residual
              = image - (1 - epsilon) * residual

with epsilon = Omega_clean / Omega_dirty, both measured from the same PSF plane,
Omega_dirty integrated out to the first null of the azimuthally averaged PSF.

The second form is what this script uses, since it needs only the images tclean
already wrote.  Outputs are named ``*.JvM.image.fits`` and
``*.JvM.image.pbcor.fits`` and carry EPSILON in the header.
"""
import glob
import json
import os
import sys

import numpy as np
from astropy.io import fits
from casatools import image as image_tool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def psf_epsilon(psf_path):
    """epsilon = Omega_clean / Omega_dirty per channel, from a .psf image."""
    ia = image_tool()
    ia.open(psf_path)
    shape = ia.shape()
    csys = ia.coordsys()
    pix = abs(csys.increment("n")["numeric"][0]) * 206264.806
    nchan = shape[3] if len(shape) > 3 else 1
    beams = ia.restoringbeam()

    eps = np.empty(nchan)
    for ch in range(nchan):
        plane = ia.getchunk(blc=[0, 0, 0, ch],
                            trc=[shape[0] - 1, shape[1] - 1, 0, ch]).squeeze()
        if "major" in beams:
            rb = beams
        else:
            rb = beams["beams"]["*%d" % ch]["*0"]
        omega_clean = (np.pi * rb["major"]["value"] * rb["minor"]["value"]
                       / (4 * np.log(2)) / pix ** 2)

        ny, nx = plane.shape
        cy, cx = ny // 2, nx // 2
        yy, xx = np.mgrid[:ny, :nx]
        rad = np.hypot(xx - cx, yy - cy)
        prof = np.array([plane[(rad >= k) & (rad < k + 1)].mean()
                         for k in range(min(cy, cx))])
        negative = np.where(prof < 0)[0]
        null = negative[0] if negative.size else prof.size
        omega_dirty = plane[rad < null].sum()
        eps[ch] = omega_clean / omega_dirty
    ia.close()
    return eps


def correct(basename, mtmfs):
    tt = ".tt0" if mtmfs else ""
    image_fits = basename + ".image" + tt + ".fits"
    residual_fits = basename + ".residual" + tt + ".fits"
    pb_fits = basename + ".pb" + tt + ".fits"
    psf_casa = basename + ".psf" + tt
    for path in (image_fits, residual_fits, pb_fits, psf_casa):
        if not os.path.exists(path):
            print("   missing %s, skipping" % os.path.basename(path))
            return None

    eps = psf_epsilon(psf_casa)
    print("   epsilon: %d channel(s), median %.4f, range %.4f-%.4f"
          % (eps.size, np.median(eps), eps.min(), eps.max()))

    with fits.open(image_fits) as hdul:
        image = hdul[0].data.astype("float32")
        header = hdul[0].header.copy()
    residual = fits.getdata(residual_fits).astype("float32")
    pb = fits.getdata(pb_fits).astype("float32")

    if image.ndim == 3:
        if eps.size != image.shape[0]:
            raise ValueError("%s: %d psf channels vs %d image channels"
                             % (basename, eps.size, image.shape[0]))
        corrected = image - (1.0 - eps[:, None, None].astype("float32")) * residual
    else:
        corrected = image - (1.0 - float(np.median(eps))) * residual

    header["EPSILON"] = (float(np.median(eps)), "JvM Omega_clean/Omega_dirty")
    header["JVMCORR"] = (True, "residual rescaled to clean-beam units")
    out_image = basename + ".JvM.image" + tt + ".fits"
    fits.PrimaryHDU(corrected, header).writeto(out_image, overwrite=True)

    with np.errstate(invalid="ignore", divide="ignore"):
        pbcor = corrected / pb
    pbcor[~np.isfinite(pbcor)] = np.nan
    out_pbcor = basename + ".JvM.image" + tt + ".pbcor.fits"
    fits.PrimaryHDU(pbcor.astype("float32"), header).writeto(out_pbcor, overwrite=True)

    # how much this changed things, over the inner quarter of the field
    sl = (slice(None),) * (image.ndim - 2) + (
        slice(image.shape[-2] // 4, 3 * image.shape[-2] // 4),
        slice(image.shape[-1] // 4, 3 * image.shape[-1] // 4))
    before = np.nanmax(image[sl])
    after = np.nanmax(corrected[sl])
    print("   peak %.4f -> %.4f mJy/beam (x%.3f)"
          % (before * 1e3, after * 1e3, after / before if before else np.nan))
    print("   wrote %s" % os.path.basename(out_image))
    return dict(basename=os.path.basename(basename), epsilon_median=float(np.median(eps)),
                epsilon_min=float(eps.min()), epsilon_max=float(eps.max()),
                peak_before=float(before), peak_after=float(after))


def main():
    # JVM_BASENAMES=a,b: correct only these tclean basenames (paths relative to
    # IMAGEDIR/<band> are not needed; give absolute paths) and leave
    # jvm_epsilon.json alone.  Used for re-cleaned cubes with an OUT_TAG.
    only = os.environ.get("JVM_BASENAMES")
    if only:
        for base in only.split(","):
            print("== %s" % base)
            correct(base, mtmfs=False)
        return

    records = []
    for band in ("B7", "B9"):
        outdir = os.path.join(config.IMAGEDIR, band)
        cont = os.path.join(outdir, "G0.025-0.073_%s_joint_cont" % band)
        print("== %s continuum" % band)
        rec = correct(cont, mtmfs=True)
        if rec:
            records.append(rec)
        for spw in config.BANDS[band]["spws"]:
            base = os.path.join(outdir, "G0.025-0.073_%s_joint_spw%d" % (band, spw))
            if not os.path.exists(base + ".image.fits"):
                continue
            print("== %s spw%d" % (band, spw))
            rec = correct(base, mtmfs=False)
            if rec:
                records.append(rec)

    path = os.path.join(config.WORKROOT, "jvm_epsilon.json")
    with open(path, "w") as fh:
        json.dump(records, fh, indent=2)
    print("\nwrote %s" % path)


main()

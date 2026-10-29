#!/usr/bin/env python3
"""
Is the arc seen in the joint continuum images real, or a stretch artefact?

An earlier version of this analysis claimed an arc from the 0.25" line maps and
had to withdraw it: the radial profile of those maps declines monotonically from
the centre with no cavity, and the apparent shell was an artefact of an asinh
stretch.  The joint continuum images are a different measurement -- 0.072" in
Band 7 and 0.087" in Band 9, three to five times finer than the matched line
beam -- so the question has to be asked again, and this time answered with
numbers rather than by eye.

Three tests, each applied independently to Band 7 and Band 9, which come from
different receivers, different executions and different frequencies, so an
instrumental artefact has no reason to reproduce between them:

1.  Radial profile about the emission centroid.  A filled source peaks at r=0.
    A shell peaks at r>0 and shows a central depression.  The depth of any
    central dip is quoted against the local noise.
2.  Azimuthal profile in the annulus containing the peak.  A shell that is a
    genuine arc is bright over a limited range of position angle; a filled
    source with a bright knot is not.
3.  Cross-band agreement.  If the two bands put the arc at the same position
    angle and the same radius, it is on the sky.

The noise is measured from an off-source annulus in the same image, and every
profile is quoted in units of that noise.
"""
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402

COORD = SkyCoord(config.MUBLO_RA_DEG * u.deg, config.MUBLO_DEC_DEG * u.deg,
                 frame="icrs")
CUT = 3.0 * u.arcsec           # generous, so the noise annulus is off source
SRC_RADIUS = 0.9               # arcsec; beyond this is treated as background
BANDS = ["B3", "B7", "B9"]


def prejvm_path(band):
    """The same image without the JvM residual rescaling, if it exists.

    JvM replaces the residual with one scaled by epsilon = Omega_clean/Omega_dirty,
    which divides the far-field rms by ~2 while changing the peak by <1%.  Any
    "significance" quoted against that rms is therefore not a sensitivity, and
    the dip significances must be quoted pre-JvM (or as a fractional contrast,
    which JvM leaves unchanged).
    """
    path = mmc.CONTINUUM[band]["path"]
    alt = path.replace(".JvM.image", ".image")
    return alt if (alt != path and os.path.exists(alt)) else None


def load(band, jvm=True):
    path = mmc.CONTINUUM[band]["path"]
    if not jvm:
        alt = prejvm_path(band)
        if alt is None:
            return None
        path = alt
    if not os.path.exists(path):
        return None
    with fits.open(path) as hdul:
        data = np.squeeze(hdul[0].data)
        while data.ndim > 2:
            data = data[0]
        hdr = hdul[0].header
    beam = radio_beam.Beam.from_fits_header(hdr)
    wcs = WCS(hdr).celestial
    cut = Cutout2D(data.astype("float64"), COORD, CUT, wcs=wcs)
    pix = abs(hdr["CDELT1"]) * 3600.0
    return dict(band=band, data=cut.data, pix=pix, beam=beam,
                cx=cut.input_position_cutout[0], cy=cut.input_position_cutout[1],
                freq=mmc.CONTINUUM[band].get("freq", np.nan))


def centroid(d, radius=0.6):
    """Flux-weighted centroid within `radius` of the catalogue position.

    Not used for the radial profile.  For a crescent the flux-weighted centroid
    sits *on* the crescent rather than at its centre of curvature, so a profile
    taken about it describes a ring around a point on the arc and says nothing
    about whether the source is shell-like.  It is reported only as a measure of
    how far the emission is displaced from the catalogue position.
    """
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - d["cx"], yy - d["cy"]) * d["pix"]
    m = (r < radius) & np.isfinite(d["data"]) & (d["data"] > 0)
    if m.sum() < 5:
        return d["cx"], d["cy"]
    w = d["data"][m]
    return float((xx[m] * w).sum() / w.sum()), float((yy[m] * w).sum() / w.sum())


# One centre and one set of radius bins for every band, so that the profiles
# can be compared with each other.  The centre is the catalogue position, which
# is fixed externally and cannot be pulled onto a feature by the data.
RBINS = np.arange(0.0, 0.92, 0.06)
ABINS = np.arange(0, 360, 20)
AZ_RING = (0.12, 0.36)          # arcsec; the radius range of the apparent arc


def common_profiles(d, cx, cy):
    """Radial and azimuthal profiles on the shared grid, about (cx, cy)."""
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - cx, yy - cy) * d["pix"]
    pa = np.degrees(np.arctan2(yy - cy, -(xx - cx))) % 360.0   # E of N
    bkg = (r > 1.4) & np.isfinite(d["data"])
    rms = float(np.nanstd(d["data"][bkg]))
    base = float(np.nanmedian(d["data"][bkg]))
    npix_per_beam = max(1.0, d["beam"].sr.to(u.arcsec ** 2).value / d["pix"] ** 2)

    rad = []
    for lo, hi in zip(RBINS[:-1], RBINS[1:]):
        m = (r >= lo) & (r < hi) & np.isfinite(d["data"])
        if m.sum() < 3:
            rad.append(np.nan)
            continue
        rad.append((np.nanmean(d["data"][m]) - base) / rms)
    ann = (r >= AZ_RING[0]) & (r < AZ_RING[1]) & np.isfinite(d["data"])
    az, aerr = [], []
    for a0 in ABINS:
        m = ann & (pa >= a0) & (pa < a0 + (ABINS[1] - ABINS[0]))
        if m.sum() < 3:
            az.append(np.nan)
            aerr.append(np.nan)
            continue
        az.append((np.nanmean(d["data"][m]) - base) / rms)
        aerr.append(1.0 / np.sqrt(max(1.0, m.sum() / npix_per_beam)))
    return np.array(rad), np.array(az), np.array(aerr), rms


def profiles(d, cx, cy):
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - cx, yy - cy) * d["pix"]
    pa = np.degrees(np.arctan2(yy - cy, -(xx - cx))) % 360.0   # E of N-ish
    bkg = (r > 1.4) & np.isfinite(d["data"])
    rms = float(np.nanstd(d["data"][bkg]))
    base = float(np.nanmedian(d["data"][bkg]))

    # radial profile in beam-major-width rings, so adjacent points are
    # roughly independent
    step = max(d["beam"].major.to(u.arcsec).value, d["pix"] * 2)
    edges = np.arange(0.0, SRC_RADIUS + step, step / 2.0)
    rad = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi) & np.isfinite(d["data"])
        if m.sum() < 3:
            continue
        npix_per_beam = max(1.0, d["beam"].sr.to(u.arcsec ** 2).value
                            / d["pix"] ** 2)
        nbeam = max(1.0, m.sum() / npix_per_beam)
        rad.append((0.5 * (lo + hi), (np.nanmean(d["data"][m]) - base) / rms,
                    1.0 / np.sqrt(nbeam), int(m.sum())))
    rad = np.array(rad)

    # azimuthal profile in the annulus that contains the radial peak
    if len(rad):
        rpk = rad[np.nanargmax(rad[:, 1]), 0]
    else:
        rpk = 0.2
    ann = (r > max(0.0, rpk - step / 2)) & (r < rpk + step / 2) & np.isfinite(d["data"])
    az = []
    for a0 in np.arange(0, 360, 30):
        m = ann & (pa >= a0) & (pa < a0 + 30)
        if m.sum() < 3:
            continue
        az.append((a0 + 15, (np.nanmean(d["data"][m]) - base) / rms, int(m.sum())))
    az = np.array(az)
    return rad, az, rms, base, rpk


def main():
    print("Continuum morphology test.  All brightnesses in units of the "
          "off-source rms\nof the same image (background annulus r > 1.4\").\n")
    store = {}
    for band in BANDS:
        d = load(band)
        if d is None:
            print("%s: no continuum image" % band)
            continue
        cx, cy = centroid(d)
        rad, az, rms, base, rpk = profiles(d, cx, cy)
        store[band] = (d, rad, az, rms, rpk)
        off = np.hypot(cx - d["cx"], cy - d["cy"]) * d["pix"]

        print("=" * 70)
        print("%s   beam %.3f x %.3f\"   rms %.4g Jy/beam   centroid offset "
              "%.3f\" from the catalogue position"
              % (band, d["beam"].major.to(u.arcsec).value,
                 d["beam"].minor.to(u.arcsec).value, rms, off))
        print("  radial profile (about the centroid):")
        print("     r[\"]   I/rms   +/-   npix")
        for rr, val, err, npix in rad:
            print("   %6.3f  %6.1f  %4.1f  %5d" % (rr, val, err, npix))
        if len(rad):
            i0 = 0
            ipk = int(np.nanargmax(rad[:, 1]))
            centre_val, centre_err = rad[i0, 1], rad[i0, 2]
            peak_val, peak_err = rad[ipk, 1], rad[ipk, 2]
            dip = peak_val - centre_val
            edip = float(np.hypot(peak_err, centre_err))
            print("   peak at r = %.3f\"  (%.1f beams from centre)"
                  % (rad[ipk, 0],
                     rad[ipk, 0] / d["beam"].major.to(u.arcsec).value))
            if ipk == 0:
                print("   -> centrally peaked: no cavity")
            else:
                print("   -> central deficit %.1f +/- %.1f rms  (%.1f sigma)"
                      % (dip, edip, dip / edip if edip > 0 else np.nan))
        if len(az):
            print("  azimuthal profile in the r = %.3f\" annulus:" % rpk)
            print("     PA[deg]  I/rms")
            for a, val, npix in az:
                print("   %8.0f  %6.1f" % (a, val))
            amax = az[np.nanargmax(az[:, 1])]
            amin = az[np.nanargmin(az[:, 1])]
            print("   brightest PA %.0f deg (%.1f rms), faintest PA %.0f deg "
                  "(%.1f rms), contrast %.1f"
                  % (amax[0], amax[1], amin[0], amin[1],
                     amax[1] / amin[1] if amin[1] > 0 else np.inf))

    # ---- the comparison that actually tests the arc: one centre, one set of
    # radius and position-angle bins, applied identically to every band.
    print("=" * 70)
    print("Common-centre test.  Centre = the catalogue position in every band;")
    print("identical radius and position-angle bins, so the bands are directly")
    print("comparable.  Azimuthal ring: %.2f-%.2f\".\n" % AZ_RING)
    comm = {}
    for band in BANDS:
        d = load(band)
        if d is None:
            continue
        comm[band] = common_profiles(d, d["cx"], d["cy"]) + (d,)

    if comm:
        hdr_ = "  r[\"]  " + "".join("%9s" % b for b in comm)
        print(hdr_)
        for i, lo in enumerate(RBINS[:-1]):
            row = "  %5.3f  " % (0.5 * (lo + RBINS[i + 1]))
            row += "".join("%9.1f" % comm[b][0][i] for b in comm)
            print(row)
        print("\n  PA[deg]" + "".join("%9s" % b for b in comm))
        for i, a0 in enumerate(ABINS):
            row = "  %5.0f  " % (a0 + (ABINS[1] - ABINS[0]) / 2)
            row += "".join("%9.1f" % comm[b][1][i] for b in comm)
            print(row)
        print()
        for b in comm:
            rad, az, aerr, rms, d = comm[b]
            ok = np.isfinite(rad)
            if ok.sum() < 3:
                continue
            ipk = int(np.nanargmax(rad))
            rpk = 0.5 * (RBINS[ipk] + RBINS[ipk + 1])
            r0 = rad[0]
            print("  %s: radial peak at %.3f\" (%.1f beams), centre %.1f rms, "
                  "peak %.1f rms"
                  % (b, rpk, rpk / d["beam"].major.to(u.arcsec).value, r0,
                     rad[ipk]))
            aok = np.isfinite(az)
            if aok.sum() > 4:
                amax, amin = np.nanmax(az), np.nanmin(az)
                sig = float(np.nanmedian(aerr[aok]))
                print("       azimuthal contrast %.1f (%.1f to %.1f rms, "
                      "bin error %.1f rms) -> %.1f sigma modulation"
                      % (amax / amin if amin > 0 else np.inf, amin, amax, sig,
                         (amax - amin) / (sig * np.sqrt(2)) if sig > 0 else np.nan))
        bl = [b for b in comm if np.isfinite(comm[b][1]).sum() > 4]
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                a, b = comm[bl[i]][1], comm[bl[j]][1]
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() > 4:
                    print("  azimuthal profiles %s vs %s correlate at r = %+.2f"
                          % (bl[i], bl[j], np.corrcoef(a[m], b[m])[0, 1]))

    if "B7" in store and "B9" in store:
        print("=" * 70)
        a7 = store["B7"][2]
        a9 = store["B9"][2]
        if len(a7) and len(a9):
            pa7 = a7[np.nanargmax(a7[:, 1]), 0]
            pa9 = a9[np.nanargmax(a9[:, 1]), 0]
            r7, r9 = store["B7"][4], store["B9"][4]
            print("cross-band: brightest PA  B7 %.0f deg, B9 %.0f deg "
                  "(difference %.0f deg)" % (pa7, pa9, abs(pa7 - pa9)))
            print("            peak radius   B7 %.3f\", B9 %.3f\"" % (r7, r9))
            common = min(len(a7), len(a9))
            if common > 4:
                c = np.corrcoef(a7[:common, 1], a9[:common, 1])[0, 1]
                print("            azimuthal profiles correlate at r = %.2f "
                      "over %d position-angle bins" % (c, common))


if __name__ == "__main__":
    main()


def hole_test(band, nangle=36, rmax=0.75):
    """Does any cut through the brightest pixel show a limb on the far side?

    A limb-brightened shell has a local minimum between two maxima along a cut
    through its centre.  A filled but lopsided source declines monotonically
    away from its peak in every direction.  This walks outward from the
    brightest pixel along `nangle` position angles and reports any secondary
    maximum that rises more than 3 sigma above the minimum preceding it.
    """
    from scipy.ndimage import map_coordinates
    d = load(band)
    if d is None:
        return
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r0 = np.hypot(xx - d["cx"], yy - d["cy"]) * d["pix"]
    inner = r0 < 0.6
    flat = np.where(inner & np.isfinite(d["data"]), d["data"], -np.inf)
    py, px = np.unravel_index(np.argmax(flat), flat.shape)
    bkg = (r0 > 1.4) & np.isfinite(d["data"])
    rms = float(np.nanstd(d["data"][bkg]))
    base = float(np.nanmedian(d["data"][bkg]))

    steps = np.arange(0, rmax, d["pix"] / 2.0)
    found = []
    for pa in np.arange(0, 360, 360.0 / nangle):
        th = np.radians(pa)
        xs = px - steps * np.sin(th) / d["pix"]
        ys = py + steps * np.cos(th) / d["pix"]
        prof = (map_coordinates(np.nan_to_num(d["data"]), [ys, xs], order=1,
                                mode="nearest") - base) / rms
        # walk out: record the deepest minimum and any later rise above it
        running_min = np.inf
        best = 0.0
        for k in range(1, len(prof)):
            running_min = min(running_min, prof[k])
            best = max(best, prof[k] - running_min)
        if best > 3.0:
            found.append((pa, best))
    print("  %s: peak pixel at offset (%.3f, %.3f)\" from the catalogue position"
          % (band, -(px - d["cx"]) * d["pix"], (py - d["cy"]) * d["pix"]))
    if found:
        print("     secondary maxima along %d/%d position angles; "
              "largest rise %.1f rms at PA %.0f"
              % (len(found), nangle, max(f[1] for f in found),
                 max(found, key=lambda f: f[1])[0]))
        print("     position angles: %s"
              % ", ".join("%.0f" % f[0] for f in found))
    else:
        print("     no secondary maximum above 3 rms along any of %d cuts: "
              "the source declines monotonically from its peak" % nangle)


if __name__ != "__main__":
    pass


def two_component(band, rmax=0.8, jvm=True):
    """Locate the secondary maximum and measure the minimum between the two.

    The cut test says a secondary maximum exists; this says where it is, how far
    from the primary, and how deep the intervening minimum is.  All three
    quantities are wanted before the structure can be called two-component
    rather than one lopsided source.
    """
    from scipy.ndimage import map_coordinates
    d = load(band, jvm=jvm)
    if d is None:
        return None
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r0 = np.hypot(xx - d["cx"], yy - d["cy"]) * d["pix"]
    flat = np.where((r0 < 0.6) & np.isfinite(d["data"]), d["data"], -np.inf)
    py, px = np.unravel_index(np.argmax(flat), flat.shape)
    bkg = (r0 > 1.4) & np.isfinite(d["data"])
    rms = float(np.nanstd(d["data"][bkg]))
    base = float(np.nanmedian(d["data"][bkg]))
    img = (np.nan_to_num(d["data"]) - base) / rms

    steps = np.arange(0, rmax, d["pix"] / 3.0)
    best = None
    for pa in np.arange(180, 330, 2.0):
        th = np.radians(pa)
        xs = px - steps * np.sin(th) / d["pix"]
        ys = py + steps * np.cos(th) / d["pix"]
        prof = map_coordinates(img, [ys, xs], order=1, mode="nearest")
        running_min, imin = np.inf, 0
        for k in range(1, len(prof)):
            if prof[k] < running_min:
                running_min, imin = prof[k], k
            rise = prof[k] - running_min
            if best is None or rise > best[0]:
                best = (rise, pa, steps[k], steps[imin], prof[k], running_min,
                        prof[0])
    if best is None:
        return None
    rise, pa, s2, smin, i2, imin_val, i1 = best
    print("  %s: primary %.1f rms; secondary %.1f rms at %.3f\" along PA %.0f; "
          "minimum %.1f rms at %.3f\"" % (band, i1, i2, s2, pa, imin_val, smin))
    print("       the minimum lies %.1f rms below the fainter of the two maxima"
          % (min(i1, i2) - imin_val))
    frac = 1.0 - imin_val / min(i1, i2) if min(i1, i2) > 0 else np.nan
    print("       fractional depth of the minimum below the fainter maximum: "
          "%.0f%%" % (100 * frac))
    return dict(band=band, pa=pa, sep=s2, dip=min(i1, i2) - imin_val,
                frac=frac, rms=rms, primary=i1, secondary=i2,
                minimum=imin_val, beam=d["beam"].major.to(u.arcsec).value)


def ridge_test(band, rmin=0.10, rmax=0.60, dpa=5.0):
    """Trace the brightness ridge about the interior maximum.

    The earlier retraction of an "arc" rested on the azimuthally averaged radial
    profile about the catalogue position, which declines monotonically.  That
    rejects a limb-brightened shell -- there is no cavity -- but it does not
    reject a curved ridge, because averaging over position angle dilutes a
    feature that spans only part of the azimuth.

    This traces, for every position angle about the interior (fainter) maximum,
    the radius at which the brightness peaks and the brightness there.  A
    curved ridge appears as a run of adjacent position angles whose peak radii
    agree and whose peak brightnesses are high; a filled elliptical source
    gives peak radii that go to the inner bound at every angle.
    """
    from scipy.ndimage import map_coordinates
    d = load(band)
    res = two_component(band)
    if d is None or res is None:
        return None
    ny, nx = d["data"].shape
    yy, xx = np.mgrid[:ny, :nx]
    r0 = np.hypot(xx - d["cx"], yy - d["cy"]) * d["pix"]
    flat = np.where((r0 < 0.6) & np.isfinite(d["data"]), d["data"], -np.inf)
    py, px = np.unravel_index(np.argmax(flat), flat.shape)
    bkg = (r0 > 1.4) & np.isfinite(d["data"])
    rms = float(np.nanstd(d["data"][bkg]))
    base = float(np.nanmedian(d["data"][bkg]))
    img = (np.nan_to_num(d["data"]) - base) / rms

    # centre the trace on the interior maximum, not on the bright ridge
    th = np.radians(res["pa"])
    cx = px - res["sep"] * np.sin(th) / d["pix"]
    cy = py + res["sep"] * np.cos(th) / d["pix"]

    steps = np.arange(rmin, rmax, d["pix"] / 3.0)
    rows = []
    for pa in np.arange(0, 360, dpa):
        t = np.radians(pa)
        xs = cx - steps * np.sin(t) / d["pix"]
        ys = cy + steps * np.cos(t) / d["pix"]
        prof = map_coordinates(img, [ys, xs], order=1, mode="nearest")
        k = int(np.argmax(prof))
        rows.append((pa, steps[k], prof[k], k > 0 and k < len(steps) - 1))
    rows = np.array([(a, b, c, float(e)) for a, b, c, e in rows])

    # a ridge point is an interior maximum that is bright
    thresh = 0.5 * np.nanmax(rows[:, 2])
    ridge = rows[(rows[:, 3] > 0) & (rows[:, 2] > thresh)]
    print("  %s: %d/%d position angles have an interior brightness maximum "
          "above %.0f rms" % (band, len(ridge), len(rows), thresh))
    if len(ridge):
        pas = ridge[:, 0]
        # contiguous run, allowing for the 0/360 wrap
        span = pas.max() - pas.min()
        if span > 180:
            pas = np.where(pas > 180, pas - 360, pas)
            span = pas.max() - pas.min()
        print("       spanning PA %.0f to %.0f (%.0f deg), radius %.3f +/- "
              "%.3f\", brightness %.0f-%.0f rms"
              % (pas.min() % 360, pas.max() % 360, span,
                 np.median(ridge[:, 1]), np.std(ridge[:, 1]),
                 ridge[:, 2].min(), ridge[:, 2].max()))
        print("       radius scatter is %.2f of the beam"
              % (np.std(ridge[:, 1]) / res["beam"]))
    return rows

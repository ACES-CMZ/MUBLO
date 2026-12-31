#!/usr/bin/env python3
"""Total exposure time toward the MUBLO, per facility / instrument / filter, with observation dates.

    python mublo_exposure_times.py                    # JWST + Roman + Chandra
    python mublo_exposure_times.py --scan-other-jwst  # also test other local JWST programs for coverage

Read-only on all data.  Writes work/exposure_times/mublo_exposure_times.{ecsv,md}; per-exposure detail goes to stdout.
Runs in the system python313 env (astropy, asdf, gwcs; roman_datamodels is not needed: the Roman ASDF trees are read
as tagged dicts).

The exposure is the time AT the MUBLO pixel (config.MUBLO_RA_DEG, config.MUBLO_DEC_DEG), not the nominal per-visit time.

JWST (program 10678, GC Treasury), NIRCam F212N and F480M, MIRI F770W
    Adopted: the CON (context) extension of each observation-level i2d at the MUBLO pixel.  Each set bit is one input
    image (HDRTAB row in the same order); distinct exposures are summed with their EFFEXPTM.
    Cross-check: every per-exposure *_cal.fits in <filter>/pipeline is tested with its S_REGION and its SIP WCS; an
    exposure counts if the MUBLO lands on a detector pixel that is finite and not DO_NOT_USE.
    The survey mosaics carry only an inverse-variance WHT map (not seconds), so they are not used for time.

Roman (program 1054), WFI F062-F213, romancal 1.2.0 coadds of sky tile 267m27x51y30
    Adopted: the coadd ``context`` bitmask at the MUBLO pixel; bit i is input image i of
    meta.individual_image_meta (checked against meta.resample.members), summed with effective_exposure_time over
    distinct exposures (visit_id + exposure number).  The trailed 2026-09-15/16 visits (v01002001, 1.0.x only) are
    left out, as in roman_cutouts.py; they are reported in the notes.
    Cross-check: the *_wcs.asdf companions of the L2 members (L2_v120_mublo/wcs): MUBLO inside the 4088x4088 detector.

Chandra ACIS-I
    The report's "708 ks" is quoted from Ginsburg et al. (2024, arXiv:2404.07808, sec. V.2), which attributes it to
    "recently taken Chandra X-ray data (Vikhlinin et al. in prep.) comprising 708 ksec effective integration at this
    location"; no ObsID list is given there or in this repository.  The local files are tabulated separately: per
    ObsID the livetime of the GTIs of the ACIS-I chips (x DTCOR, equal to EXPOSURE), with the position checked
    against the image and the chip polygons of the data-subspace sky(x,y) filter.  No exposure maps are available
    locally, so vignetting and dither losses near chip edges are not included.
"""
import argparse
import glob
import os
import re
import sys
import warnings
from collections import OrderedDict

import asdf
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config  # noqa: E402

warnings.simplefilter("ignore", FITSFixedWarning)
warnings.filterwarnings("ignore", module="asdf")
warnings.filterwarnings("ignore", category=UserWarning, message=".*tag.*")

RA, DEC = config.MUBLO_RA_DEG, config.MUBLO_DEC_DEG
COORD = SkyCoord(RA * u.deg, DEC * u.deg, frame="icrs")
OUTDIR = os.path.join(HERE, "work", "exposure_times")
OUTBASE = os.path.join(OUTDIR, "mublo_exposure_times")

JWST_ROOT = "/orange/adamginsburg/jwst/gc-treasury"
JWST_FILTERS = [("NIRCam", "F212N"), ("NIRCam", "F480M"), ("MIRI", "F770W")]
CAL_RE = re.compile(r"^jw(\d{5})(\d{3})(\d{3})_(\d{5})_(\d{5})_([a-z0-9]+)_cal\.fits$")
#: Other local JWST program directories tested with --scan-other-jwst (observation-level i2d only).
OTHER_JWST = ["sgra", "gc2211", "gc2211_o023", "gc2211_o028", "gc2211_o046", "gc2211_o049", "gc2211_o050",
              "gc3571", "gc9257", "gc1266", "sickle", "arches", "quintuplet"]
DO_NOT_USE = 1

ROMAN_L3 = "/orange/adamginsburg/roman/gc_first_look/L3_v120"
ROMAN_L3_OLD = "/orange/adamginsburg/roman/gc_first_look/L3"
ROMAN_L2WCS = "/orange/adamginsburg/roman/gc_first_look/L2_v120_mublo/wcs"
ROMAN_FILTERS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
ROMAN_TILE = "267m27x51y30"
ROMAN_TILE_OLD = "267m27x30y49"
TRAILED = "_p_v01002001"
L2_NPIX = 4088

CHANDRA_GLOB = "/orange/adamginsburg/cmz/chandra/sgra/acisf*_full_img2.fits"
CHANDRA_PAPER_S = 708e3
CHANDRA_DITHER_ARCSEC = 16.0     # ACIS-I dither is 16" peak to peak; closer than this to a chip edge loses time
ACIS_PIX_ARCSEC = 0.492


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def tangent_offsets(ra, dec):
    """Offsets (arcsec, E and N) of RA/Dec arrays from the MUBLO, small-field approximation."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    dra = (ra - RA + 180.0) % 360.0 - 180.0
    return dra * np.cos(np.radians(DEC)) * 3600.0, (dec - DEC) * 3600.0


def point_in_poly(px, py, xs, ys):
    """Ray-casting point-in-polygon test (polygon given by vertex arrays, not closed)."""
    inside = False
    n = len(xs)
    j = n - 1
    for i in range(n):
        if ((ys[i] > py) != (ys[j] > py)) and (px < (xs[j] - xs[i]) * (py - ys[i]) / (ys[j] - ys[i]) + xs[i]):
            inside = not inside
        j = i
    return inside


def dist_to_poly(px, py, xs, ys):
    """Shortest distance from a point to the edges of a polygon."""
    best = np.inf
    n = len(xs)
    for i in range(n):
        x1, y1, x2, y2 = xs[i], ys[i], xs[(i + 1) % n], ys[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else min(1.0, max(0.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        best = min(best, np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))
    return best


def parse_s_region(s):
    vals = [float(t) for t in s.replace("(", " ").replace(")", " ").replace(",", " ").split()
            if re.match(r"^[-+]?\d", t)]
    return np.array(vals[0::2]), np.array(vals[1::2])


def bits_set(words):
    """Indices of set bits in a sequence of 32-bit context words (plane p, bit b -> 32 p + b)."""
    out = []
    for p, w in enumerate(np.asarray(words).astype(np.int64) & 0xFFFFFFFF):
        w = int(w)
        b = 0
        while w:
            if w & 1:
                out.append(32 * p + b)
            w >>= 1
            b += 1
    return out


def utc_date(t):
    return Time(t).utc.isot[:10]


def epoch_string(records, key="date"):
    """'YYYY-MM-DD (N exp, T s); ...' grouped by UT date."""
    groups = OrderedDict()
    for r in sorted(records, key=lambda r: r["start"]):
        g = groups.setdefault(r[key], [0, 0.0])
        g[0] += 1
        g[1] += r["texp"]
    return "; ".join("%s (%d exp, %.0f s)" % (k, n, t) for k, (n, t) in groups.items())


# ----------------------------------------------------------------------------------------------------------------
# JWST
# ----------------------------------------------------------------------------------------------------------------
def jwst_cal_footprints(filt, margin=10.0):
    """Every per-exposure cal file of ``filt``: does the MUBLO land on a good detector pixel?"""
    pipe = os.path.join(JWST_ROOT, filt, "pipeline")
    names = sorted(n for n in os.listdir(pipe) if CAL_RE.match(n))
    hits, n_sreg = [], 0
    for n in names:
        path = os.path.join(pipe, n)
        # DQ is stored as int32 + BZERO; read it unscaled so that memmap works, then restore the uint32 value
        with fits.open(path, memmap=True, do_not_scale_image_data=True) as h:
            ph, sh = h[0].header, h["SCI"].header
            sreg = sh.get("S_REGION", ph.get("S_REGION", ""))
            if not sreg:
                continue
            xs, ys = tangent_offsets(*parse_s_region(sreg))
            if not (point_in_poly(0.0, 0.0, xs, ys) or dist_to_poly(0.0, 0.0, xs, ys) < margin):
                continue
            n_sreg += 1
            ny, nx = sh["NAXIS2"], sh["NAXIS1"]
            x, y = (float(v) for v in WCS(sh).celestial.all_world2pix(RA, DEC, 0))
            ix, iy = int(round(x)), int(round(y))
            on = (0 <= ix < nx) and (0 <= iy < ny)
            dq, sci = -1, np.nan
            if on:
                dq = (int(h["DQ"].data[iy, ix]) + int(h["DQ"].header.get("BZERO", 0))) & 0xFFFFFFFF
                sci = float(h["SCI"].section[iy, ix])
            good = on and dq >= 0 and not (dq & DO_NOT_USE) and np.isfinite(sci)
            m = CAL_RE.match(n)
            hits.append(dict(file=n, obs="o" + m.group(2), expkey=n[:25], detector=ph["DETECTOR"].lower(),
                             x=x, y=y, edge=min(x, y, nx - 1 - x, ny - 1 - y), dq=dq, good=good,
                             texp=float(ph["EFFEXPTM"]), start=ph["DATE-BEG"], end=ph["DATE-END"],
                             date=ph["DATE-BEG"][:10], program=ph["PROGRAM"]))
    return names, n_sreg, hits


def jwst_obs_i2d(filt, obs):
    pipe = os.path.join(JWST_ROOT, filt, "pipeline")
    if filt == "F770W":
        pats = ["jw10678-%s_t001_miri_clear-f770w-mirimage_data_i2d.fits" % obs,
                "jw10678-%s_t001_miri_clear-f770w-mirimage_i2d.fits" % obs]
    else:
        pats = ["jw10678-%s_t001_nircam_clear-%s-merged_i2d.fits" % (obs, filt.lower()),
                "jw10678-%s_t001_nircam_clear-%s-merged_data_i2d.fits" % (obs, filt.lower())]
    for p in pats:
        if os.path.exists(os.path.join(pipe, p)):
            return os.path.join(pipe, p)
    return None


def jwst_context(path):
    """Inputs contributing to the i2d at the MUBLO pixel, from CON + HDRTAB."""
    with fits.open(path, memmap=True) as h:
        w = WCS(h["SCI"].header).celestial
        ny, nx = h["SCI"].data.shape
        x, y = (float(v) for v in w.world_to_pixel(COORD))
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < nx and 0 <= iy < ny):
            return dict(path=path, inside=False, recs=[], ninputs=0)
        con = np.asarray(h["CON"].section[:, iy, ix]) if h["CON"].data.ndim == 3 else np.asarray([h["CON"].section[iy, ix]])
        sci = float(h["SCI"].section[iy, ix])
        tab = Table.read(h["HDRTAB"])
    idx = bits_set(con)
    recs = []
    for i in idx:
        r = tab[i]
        recs.append(dict(file=str(r["FILENAME"]), expkey=str(r["FILENAME"])[:25], detector=str(r["DETECTOR"]).lower(),
                         texp=float(r["EFFEXPTM"]), start=str(r["DATE-BEG"]), date=str(r["DATE-BEG"])[:10]))
    return dict(path=path, inside=True, x=x, y=y, sci=sci, con=[int(c) for c in np.asarray(con).astype(np.int64) & 0xFFFFFFFF],
                ninputs=len(tab), recs=recs)


def jwst_mosaic_wht(filt):
    path = os.path.join(JWST_ROOT, "mosaics", "%s_mosaic.fits" % filt.lower())
    if not os.path.exists(path):
        return None
    with fits.open(path, memmap=True) as h:
        w = WCS(h[0].header).celestial
        x, y = (int(round(float(v))) for v in w.world_to_pixel(COORD))
        ny, nx = h[0].shape
        if not (0 <= x < nx and 0 <= y < ny):
            return dict(path=path, sci=np.nan, wht=np.nan)
        return dict(path=path, sci=float(h[0].section[y, x]),
                    wht=float(h["WHT"].section[y, x]) if "WHT" in h else np.nan)


def scan_other_jwst():
    """Observation-level i2d products of other local JWST programs whose WCS contains the MUBLO."""
    found, nfiles = [], 0
    for d in OTHER_JWST:
        root0 = os.path.join("/orange/adamginsburg/jwst", d)
        for root, _dirs, files in os.walk(root0):
            for f in files:
                if not (f.endswith("_i2d.fits") and "-o" in f and "residual" not in f and "model" not in f):
                    continue
                nfiles += 1
                path = os.path.join(root, f)
                try:
                    with fits.open(path, memmap=True) as h:
                        ext = "SCI" if "SCI" in h else 0
                        hd = h[ext].header
                        if hd.get("NAXIS", 0) < 2:
                            continue
                        x, y = (float(v) for v in WCS(hd).celestial.world_to_pixel(COORD))
                        if 0 <= x < hd["NAXIS1"] and 0 <= y < hd["NAXIS2"]:
                            found.append((d, f, float(h[ext].section[int(y), int(x)])))
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    print("   could not test %s: %s" % (path, exc))
    return nfiles, found


def jwst_rows(scan_other):
    rows = []
    other_note = "other local JWST programs not scanned in this run (use --scan-other-jwst)"
    if scan_other:
        nfiles, found = scan_other_jwst()
        if found:
            other_note = "other local JWST programs containing the position: " + ", ".join(
                "%s/%s (pixel value %.3g)" % f for f in found)
        else:
            other_note = ("no observation-level i2d of other local JWST programs (%s; %d files) contains the position"
                          % (", ".join(OTHER_JWST), nfiles))
        print("JWST other-program scan: %d files, %d containing the MUBLO" % (nfiles, len(found)))
    for inst, filt in JWST_FILTERS:
        names, n_sreg, cal = jwst_cal_footprints(filt)
        good = [r for r in cal if r["good"]]
        print("\nJWST %s %s: %d cal files, %d with S_REGION near the MUBLO, %d with a good pixel there"
              % (inst, filt, len(names), n_sreg, len(good)))
        for r in cal:
            print("   cal %-45s x=%7.1f y=%7.1f edge=%6.1f px dq=%d good=%s %s %.3f s"
                  % (r["file"], r["x"], r["y"], r["edge"], r["dq"], r["good"], r["start"], r["texp"]))
        cal_exp = OrderedDict()
        for r in good:
            cal_exp.setdefault(r["expkey"], r)
        obs_list = sorted({r["obs"] for r in cal})
        con_exp = OrderedDict()
        con_notes = []
        for obs in obs_list:
            path = jwst_obs_i2d(filt, obs)
            if path is None:
                con_notes.append("%s: no observation-level i2d found" % obs)
                continue
            c = jwst_context(path)
            if not c["inside"]:
                con_notes.append("%s: MUBLO outside %s" % (obs, os.path.basename(path)))
                continue
            exps = OrderedDict()
            for r in c["recs"]:
                exps.setdefault(r["expkey"], r)
            con_exp.update(exps)
            con_notes.append("%s: CON %s -> %d of %d input images, %d exposures (%s)"
                             % (obs, c["con"], len(c["recs"]), c["ninputs"], len(exps),
                                ",".join(sorted({r["detector"] for r in c["recs"]}))))
            print("   i2d %s pixel (%.1f, %.1f) SCI=%.3g CON=%s" % (os.path.basename(path), c["x"], c["y"], c["sci"], c["con"]))
            for r in c["recs"]:
                print("       CON input %-48s %s %.3f s" % (r["file"], r["start"], r["texp"]))
        mos = jwst_mosaic_wht(filt)
        adopt = list(con_exp.values()) if con_exp else list(cal_exp.values())
        method = ("i2d CON context bits at the MUBLO pixel (observation-level products), mapped to HDRTAB inputs; "
                  "sum of EFFEXPTM over distinct exposures") if con_exp else (
                  "per-exposure cal.fits footprints (S_REGION + SIP WCS, pixel finite and not DO_NOT_USE); "
                  "sum of EFFEXPTM over distinct exposures")
        agree = set(con_exp) == set(cal_exp)
        notes = ["program 10678 (GC Treasury)"]
        if obs_list:
            notes.append("observations " + ", ".join(obs_list))
        notes += con_notes
        if con_exp or obs_list:
            notes.append("cal-footprint cross-check: %d exposures (%s CON)"
                         % (len(cal_exp), "agrees with" if agree else "DIFFERS from"))
        else:
            notes.append("no cal file (%d tested) has an S_REGION within 10 arcsec of the MUBLO, so no observation-level "
                         "product to test" % len(names))
        if not agree:
            notes.append("CON-only: %s; cal-only: %s" % (sorted(set(con_exp) - set(cal_exp)), sorted(set(cal_exp) - set(con_exp))))
        if good:
            notes.append("min distance of the MUBLO to the edge of a covering detector: %.0f px"
                         % min(r["edge"] for r in good))
        if mos is not None:
            notes.append("survey mosaic %s at MUBLO: SCI=%.3g, WHT=%.3g (inverse-variance weight, not seconds)"
                         % (os.path.basename(mos["path"]), mos["sci"], mos["wht"]))
        if filt == "F770W" and not adopt:
            notes.append("no MIRI F770W exposure covers the MUBLO (mosaic is zero there, as found by find_jwst_pointing.py)")
        notes.append(other_note)
        if inst == "NIRCam":
            notes.append("F212N (SW) and F480M (LW) are taken simultaneously, so the dates are shared")
        dates = sorted(r["start"] for r in adopt)
        rows.append(dict(facility="JWST", instrument=inst, filter_or_band=filt, n_exposures=len(adopt),
                         total_exposure_s=round(float(sum(r["texp"] for r in adopt)), 3),
                         date_first=dates[0][:19] if dates else "", date_last=dates[-1][:19] if dates else "",
                         epochs=jwst_epochs(adopt, cal), method=method,
                         source_files_glob=jwst_glob(filt, obs_list),
                         notes="; ".join(n for n in notes if n)))
    return rows


def jwst_glob(filt, obs_list):
    pipe = os.path.join(JWST_ROOT, filt, "pipeline")
    i2d = [jwst_obs_i2d(filt, o) for o in obs_list]
    i2d = [os.path.basename(f) for f in i2d if f]
    cal = os.path.join(pipe, "jw10678*_cal.fits")
    if not i2d:
        return cal + " (all tested, none cover the MUBLO)"
    return "%s/{%s} (adopted, CON); %s (cross-check)" % (pipe, ",".join(i2d), cal)


def jwst_epochs(adopt, cal):
    obs_of = {r["expkey"]: r["obs"] for r in cal}
    groups = OrderedDict()
    for r in sorted(adopt, key=lambda r: r["start"]):
        k = obs_of.get(r["expkey"], "o" + r["expkey"][7:10])
        g = groups.setdefault(k, [0, 0.0, r["start"], r["start"]])
        g[0] += 1
        g[1] += r["texp"]
        g[3] = r["start"]
    return "; ".join("%s %s, exposure starts %s-%s UT (%d exp, %.0f s)"
                     % (k, g[2][:10], g[2][11:16], g[3][11:16], g[0], g[1])
                     for k, g in groups.items())


# ----------------------------------------------------------------------------------------------------------------
# Roman
# ----------------------------------------------------------------------------------------------------------------
def roman_coadd_context(path):
    """Contributing input images at the MUBLO pixel of one coadd."""
    with asdf.open(path, lazy_load=True, memmap=False) as af:
        r = af["roman"]
        m = r["meta"]
        ver = str(m["calibration_software_version"])
        w = m["wcs"]
        x, y = (float(v) for v in w.invert(RA, DEC, with_bounding_box=False))
        ny, nx = r["data"].shape
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < nx and 0 <= iy < ny):
            return dict(path=path, ver=ver, inside=False, recs=[], box_weight=False)
        ctx = np.asarray(r["context"][:, iy, ix])
        wt = float(np.asarray(getattr(r["weight"], "value", r["weight"])[iy, ix]))
        box = np.asarray(getattr(r["weight"], "value", r["weight"])[max(iy - 3, 0):iy + 4, max(ix - 3, 0):ix + 4])
        im = m["individual_image_meta"]
        fnames = [str(v) for v in im["basic"]["filename"]]
        members = [str(v) for v in m["resample"]["members"]]
        exp, obs = im["exposure"], im["observation"]
        recs = []
        for i in bits_set(ctx):
            recs.append(dict(file=fnames[i], member=members[i] if i < len(members) else "",
                             expkey="%s_%04d" % (str(obs["visit_id"][i]), int(obs["exposure"][i])),
                             texp=float(exp["effective_exposure_time"][i]),
                             start=Time(exp["start_time"][i]).utc.isot, date=utc_date(exp["start_time"][i]),
                             exec_plan=int(obs["execution_plan"][i]), pass_=int(obs["pass"][i])))
        return dict(path=path, ver=ver, inside=True, x=x, y=y, ctx=[int(c) for c in ctx], weight=wt,
                    box_weight=bool(np.any(np.isfinite(box) & (box > 0))), recs=recs,
                    order_ok=fnames == members)


def roman_l2_footprints():
    """L2 members (wcs companions) whose detector contains the MUBLO."""
    inside = {}
    for p in sorted(glob.glob(os.path.join(ROMAN_L2WCS, "*_wcs.asdf"))):
        name = os.path.basename(p).replace("_wcs.asdf", "_cal.asdf")
        with asdf.open(p, lazy_load=True, memmap=False) as af:
            r = af["roman"]
            w = r["wcs_l2"] if "wcs_l2" in r else r["meta"]["wcs"]
            x, y = (float(v) for v in w.invert(RA, DEC, with_bounding_box=False))
            eff = float(r["meta"]["exposure"]["effective_exposure_time"])
        inside[name] = (-0.5 <= x < L2_NPIX - 0.5 and -0.5 <= y < L2_NPIX - 0.5, x, y, eff)
    return inside


def roman_rows():
    rows = []
    l2 = roman_l2_footprints()
    l2_in = {k for k, v in l2.items() if v[0]}
    print("\nRoman L2 wcs companions: %d files, %d with the MUBLO on the detector" % (len(l2), len(l2_in)))
    trailed = OrderedDict()
    for p in sorted(glob.glob(os.path.join(ROMAN_L3_OLD, "*", "*%s*%s*_coadd.asdf" % (TRAILED, ROMAN_TILE_OLD)))):
        c = roman_coadd_context(p)
        f = re.search(r"_(f\d{3})_coadd", p).group(1).upper()
        t = trailed.setdefault(f, OrderedDict())
        for r in c["recs"]:
            t.setdefault(r["expkey"], r)
    for filt in ROMAN_FILTERS:
        paths = sorted(p for p in glob.glob(os.path.join(ROMAN_L3, filt, "*%s*_coadd.asdf" % ROMAN_TILE))
                       if TRAILED not in p)
        exps = OrderedDict()
        used, empty, order_bad = [], [], []
        print("\nRoman %s: %d coadds" % (filt, len(paths)))
        for p in paths:
            c = roman_coadd_context(p)
            b = os.path.basename(p)
            if not c["inside"] or not c["recs"]:
                empty.append(b)
                print("   coadd %s: MUBLO %s, context empty (box weight>0: %s)"
                      % (b, "inside" if c["inside"] else "outside", c["box_weight"]))
                continue
            used.append(b)
            if not c["order_ok"]:
                order_bad.append(b)
            print("   coadd %s v%s pixel (%.1f, %.1f) context=%s weight=%.3g" % (b, c["ver"], c["x"], c["y"], c["ctx"], c["weight"]))
            for r in c["recs"]:
                fp = l2.get(r["file"])
                print("       input %-48s %s %.2f s  L2-footprint: %s" % (r["file"], r["start"], r["texp"],
                      "n/a" if fp is None else ("inside" if fp[0] else "OUTSIDE (x=%.0f y=%.0f)" % (fp[1], fp[2]))))
                exps.setdefault(r["expkey"], r)
        recs = list(exps.values())
        ctx_inputs = {r["file"] for r in recs}
        # L2 footprint cross-check restricted to this filter and to the coadds with any coverage
        l2_f = {k for k in l2_in if ("_%s_" % filt.lower()) in k}
        l2_exp = {re.sub(r"_wfi\d\d_.*", "", k) for k in l2_f}
        ctx_exp = {re.sub(r"_wfi\d\d_.*", "", k) for k in ctx_inputs}
        dates = sorted(r["start"] for r in recs)
        passes = sorted({(r["exec_plan"], r["pass_"]) for r in recs})
        notes = ["program 1054; romancal 1.2.0 coadds of tile %s" % ROMAN_TILE,
                 "coadds with the MUBLO in context: %d of %d (%s)" % (len(used), len(paths), ", ".join(
                     re.search(r"_p_(v\d+)_", u_).group(1) for u_ in used))]
        if empty:
            notes.append("coadds without coverage at the pixel: " + ", ".join(re.search(r"_p_(v\d+)_", e).group(1) for e in empty))
        notes.append("execution plan/pass: " + ", ".join("%d/%d" % pp for pp in passes))
        notes.append("L2-footprint cross-check: %d exposures with the MUBLO on a detector (%s context)"
                     % (len(l2_exp), "agrees with" if l2_exp == ctx_exp else "DIFFERS from"))
        if l2_exp != ctx_exp:
            notes.append("L2-only: %s; context-only: %s" % (sorted(l2_exp - ctx_exp), sorted(ctx_exp - l2_exp)))
        if order_bad:
            notes.append("WARNING individual_image_meta order differs from resample.members in " + ", ".join(order_bad))
        if filt in trailed and trailed[filt]:
            t = list(trailed[filt].values())
            notes.append("excluded trailed visits v01002001 (1.0.x coadds): %d exposures, %.0f s at the pixel, %s"
                         % (len(t), sum(r["texp"] for r in t), epoch_string(t)))
        rows.append(dict(facility="Roman", instrument="WFI", filter_or_band=filt, n_exposures=len(recs),
                         total_exposure_s=round(float(sum(r["texp"] for r in recs)), 3),
                         date_first=dates[0][:19] if dates else "", date_last=dates[-1][:19] if dates else "",
                         epochs=epoch_string(recs),
                         method=("coadd context bitmask at the MUBLO pixel -> individual_image_meta rows; sum of "
                                 "effective_exposure_time over distinct exposures (trailed v01002001 visits excluded)"),
                         source_files_glob=os.path.join(ROMAN_L3, filt, "r01054_p_v*_%s_%s_coadd.asdf" % (ROMAN_TILE, filt.lower())),
                         notes="; ".join(notes)))
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Chandra
# ----------------------------------------------------------------------------------------------------------------
def chandra_obsid(path):
    with fits.open(path, memmap=True) as h:
        hd = h[0].header
        w = WCS(hd).celestial
        ny, nx = h[0].data.shape
        x, y = (float(v) for v in w.world_to_pixel(COORD))
        on_image = 0 <= x < nx and 0 <= y < ny
        counts = int(h[0].data[int(round(y)), int(round(x))]) if on_image else -1
        # physical sky pixel (0.492") of the position, from the image-to-physical keywords (FITS 1-based)
        sx = hd["CRVAL1P"] + (x + 1.0 - hd["CRPIX1P"]) * hd["CDELT1P"]
        sy = hd["CRVAL2P"] + (y + 1.0 - hd["CRPIX2P"]) * hd["CDELT2P"]
        # data-subspace filters: DSTYPn names the column, DSVALn (first component) its region / range
        dss = {str(hd[k]): str(hd["DSVAL" + k[5:]]) for k in hd
               if k.startswith("DSTYP") and ("DSVAL" + k[5:]) in hd}
        polys = [p for p in dss.get("sky(x,y)", "").split("|") if p.startswith("Polygon")]
        energy = dss.get("energy", "")
        on_chip, edge = False, np.nan
        for p in polys:
            v = np.array([float(t) for t in p[p.index("(") + 1:p.rindex(")")].split(",")])
            px, py = v[0::2], v[1::2]
            d = dist_to_poly(sx, sy, px, py) * ACIS_PIX_ARCSEC
            if point_in_poly(sx, sy, px, py):
                on_chip, edge = True, d
                break
            edge = d if not np.isfinite(edge) else min(edge, d)
        dtcor = float(hd.get("DTCOR", 1.0))
        chips = {}
        for ext in h[1:]:
            if ext.name == "GTI" and "CCD_ID" in ext.header:
                g = ext.data
                chips[int(ext.header["CCD_ID"])] = float(np.sum(g["STOP"] - g["START"])) * dtcor
        pnt = SkyCoord(hd["RA_PNT"] * u.deg, hd["DEC_PNT"] * u.deg, frame="icrs")
        return dict(file=os.path.basename(path), obsid=str(hd["OBS_ID"]), date_obs=hd["DATE-OBS"], date_end=hd["DATE-END"],
                    exposure=float(hd["EXPOSURE"]), livetime=float(hd.get("LIVETIME", np.nan)), chips=chips,
                    on_image=on_image, on_chip=on_chip, edge_arcsec=edge, counts=counts,
                    offaxis=COORD.separation(pnt).arcmin, detnam=hd.get("DETNAM", ""), title=hd.get("TITLE", ""),
                    observer=hd.get("OBSERVER", ""), seq=hd.get("SEQ_NUM", ""), energy=energy)


def chandra_rows():
    obs = [chandra_obsid(p) for p in sorted(glob.glob(CHANDRA_GLOB))]
    print("\nChandra local ObsIDs:")
    for o in obs:
        print("   %s %s..%s EXPOSURE=%.1f s chips=%s on_image=%s on_chip=%s edge=%.1f\" off-axis=%.2f' counts(8x8 bin)=%d "
              "energy=%s seq=%s PI=%s | %s" % (o["obsid"], o["date_obs"], o["date_end"], o["exposure"],
              {k: round(v, 1) for k, v in o["chips"].items()}, o["on_image"], o["on_chip"], o["edge_arcsec"],
              o["offaxis"], o["counts"], o["energy"], o["seq"], o["observer"], o["title"]))
    use = [o for o in obs if o["on_image"] and o["on_chip"]]
    # The MUBLO's chip is not identified (the sky polygons are not labelled by ccd_id), so the per-ObsID time is the
    # largest ACIS-I chip GTI livetime; chip-to-chip differences are a few seconds.
    for o in use:
        o["t"] = max(o["chips"].values()) if o["chips"] else o["exposure"]
    total = sum(o["t"] for o in use)
    near_edge = [o["obsid"] for o in use if o["edge_arcsec"] < CHANDRA_DITHER_ARCSEC]
    energies = sorted({o["energy"] for o in use})
    epochs = "; ".join("ObsID %s %s (%.1f ks, off-axis %.1f', %.0f\" from chip edge; PI %s)"
                       % (o["obsid"], o["date_obs"][:10], o["t"] / 1e3, o["offaxis"], o["edge_arcsec"],
                          o["observer"].replace("Dr ", "")) for o in use)
    dates = sorted(o["date_obs"] for o in use)
    rows = [dict(facility="Chandra", instrument="ACIS-I", filter_or_band="3-8 keV (as quoted)", n_exposures=-1,
                 total_exposure_s=CHANDRA_PAPER_S, date_first="", date_last="", epochs="",
                 method=("quoted: Ginsburg et al. 2024 (arXiv:2404.07808) sec. V.2, '708 ksec effective integration at "
                         "this location', data attributed to Vikhlinin et al. in prep."),
                 source_files_glob="(none in this repository)",
                 notes=("ObsIDs, dates and exposure maps behind 708 ks are not listed in the paper, the report sources "
                        "(build_reports.py, claude_density_structure.tex, imbh_advocacy.tex all quote the paper) or the "
                        "repository; the 3-sigma limit there is <2.8e-5 cts/s (3-8 keV) -> 7e-16 erg/s/cm2 for a "
                        "Gamma=2 power law; n_exposures/dates unknown (masked)")),
            dict(facility="Chandra", instrument="ACIS-I", filter_or_band="local full-band images (%s eV)" % ",".join(energies),
                 n_exposures=len(use), total_exposure_s=round(float(total), 1),
                 date_first=dates[0][:19] if dates else "", date_last=dates[-1][:19] if dates else "",
                 epochs=epochs,
                 method=("header livetime per ObsID (largest ACIS-I chip GTI x DTCOR, = EXPOSURE), position checked on "
                         "the image and inside the ACIS-I chip polygons; no exposure map, so no vignetting/dither correction"),
                 source_files_glob=CHANDRA_GLOB,
                 notes=("these %d ObsIDs sum to %.1f ks, not 708 ks (difference %.0f ks); 24376 and 26445 are from "
                        "Vikhlinin's program (seq 901818; plausibly part of the 'Vikhlinin et al. in prep.' data, "
                        "not confirmed), 12949/13438/13508 "
                        "from Terrier's Sgr A* echo program (seq 900981); images are 0.5-7 keV, 8x8-binned (3.9\"/pix); "
                        "MUBLO within the %.0f\" dither width of the (dither-broadened) chip outline in: %s, so the "
                        "at-pixel exposure there is probably below the header value (not quantified without an "
                        "exposure map); off-axis vignetting at 1.4-1.9' is a few per cent (not applied)"
                        % (len(use), total / 1e3, (CHANDRA_PAPER_S - total) / 1e3, CHANDRA_DITHER_ARCSEC,
                           ", ".join(near_edge) if near_edge else "none")))]
    return rows


# ----------------------------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------------------------
COLS = ["facility", "instrument", "filter_or_band", "n_exposures", "total_exposure_s", "date_first", "date_last",
        "epochs", "method", "source_files_glob", "notes"]


def write(rows):
    os.makedirs(OUTDIR, exist_ok=True)
    t = Table(rows=[[r[c] for c in COLS] for r in rows], names=COLS)
    n = np.array(t["n_exposures"])
    t["n_exposures"] = MaskedColumn(n, mask=n < 0, dtype=int)
    for c in ("date_first", "date_last", "epochs"):
        v = np.array(t[c], dtype=str)
        t[c] = MaskedColumn(v, mask=v == "")
    t["total_exposure_s"].format = ".1f"
    t["total_exposure_s"].unit = u.s
    t.meta["comments"] = ["Exposure time toward the MUBLO (ICRS %.7f %.7f) at the source pixel, per filter."
                          % (RA, DEC), "Written by joint_imaging/mublo_exposure_times.py on %s UT."
                          % Time.now().utc.isot[:19]]
    t.write(OUTBASE + ".ecsv", format="ascii.ecsv", overwrite=True)

    def cell(v, nodata):
        if np.ma.is_masked(v):
            return "none" if nodata else "unknown"
        return str(v).replace("|", "/").replace("\n", " ")

    def table_lines(cols):
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        for r in t:
            nodata = (not np.ma.is_masked(r["n_exposures"])) and r["n_exposures"] == 0
            out.append("| " + " | ".join("%.1f" % r[c] if c == "total_exposure_s" else cell(r[c], nodata)
                                         for c in cols) + " |")
        return out

    lines = (["# Exposure time toward the MUBLO", "",
              "Position ICRS RA %.7f, Dec %.7f (deg); time at the source pixel, not the nominal visit time. "
              "Written by `joint_imaging/mublo_exposure_times.py` on %s UT." % (RA, DEC, Time.now().utc.isot[:19]),
              "", "## Summary", ""]
             + table_lines(COLS[:7]) + ["", "## Full table (same rows as the .ecsv)", ""] + table_lines(COLS))
    with open(OUTBASE + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote %s.ecsv and %s.md" % (OUTBASE, OUTBASE))
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan-other-jwst", action="store_true",
                   help="also test observation-level i2d files of other local JWST programs (slow, ~10 min)")
    args = p.parse_args()
    rows = jwst_rows(args.scan_other_jwst) + roman_rows() + chandra_rows()
    t = write(rows)
    print()
    t["facility", "instrument", "filter_or_band", "n_exposures", "total_exposure_s", "date_first", "date_last"].pprint(max_width=200)


if __name__ == "__main__":
    main()

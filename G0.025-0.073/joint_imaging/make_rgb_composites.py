#!/usr/bin/env python3
"""
RGB composites of the MUBLO, for comparison against the existing panels.

  A.  ``nir_alma``, near-IR to submm:  red = ALMA Band 9 (450 um),
      green = JWST F480M, blue = JWST F212N.  Red marks where cold dust emits
      and the near-IR does not, so the arc stands out against the stellar
      field.
  B.  ``alma``, submm continuum only:  red = Band 3 (3 mm),
      green = Band 7 (850 um), blue = Band 9 (450 um).  All three trace the
      same dust, so colour here is spectral index: blue where the emission is
      steep (optically thin, warm or small), red where it is flat.
  C.  ``alma_lines``, continuum against gas:  red = CS 2-1 + SO 3(2)-2(1)
      moment 0, green = Band 3 continuum, blue = Band 7 + Band 9 continuum.
      Every map enters at its own native resolution -- 0.18" for the Band 3
      cubes and continuum, 0.072" for Band 7, 0.087" for Band 9 -- and the
      coarser ones are interpolated up onto the finest grid (Band 7, 0.009"
      pixels) rather than everything being smoothed down to a common beam.
      Red is where the gas lines are bright relative to the dust, blue-white
      where the submm dust dominates.  The resolution mismatch is part of the
      picture: the red channel is a factor 2.5 blurrier than the blue one, so
      a red halo around a blue-white peak can be the beam rather than gas.

A channel built from more than one map (the red and blue channels of C) is the
mean of its members after each has been stretched on its own cut, so neither
member swamps the other; the print-out lists the cut used for each.

Each channel is reprojected onto the finest grid of its composite -- F212N for
A, Band 7 for B, the matched grid for C -- and stretched on its own asinh,
because the channels of a composite span very different surface brightnesses
and a shared cut would leave one of them black.  That makes the colours
qualitative: they say where each map is bright relative to its own dynamic
range, not the ratio of one map to another.  ``--shared-alma`` puts the three
ALMA bands of composite B on one cut instead, which does make the colour a
spectral index, at the cost of the 3 mm channel going nearly black.

Outputs
    png_figures/MUBLO_rgb_composites.{png,pdf}          all three side by side
    png_figures/MUBLO_rgb_{nir_alma,alma,alma_lines}.{png,pdf}

Usage:
    python make_rgb_composites.py
    python make_rgb_composites.py --size 1.0 --asinh 0.2
"""
import argparse
import os
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from reproject import reproject_interp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
from make_multiwavelength_panels import (  # noqa: E402
    COORD, FIGDIR, MOSAICS, SIZE, ASINH_A, JWST_VMIN, JWST_VMAX,
    FS_LABEL, FS_TICK, FS_AXIS, cutout, extent_of, crosshair, beam_patch,
    psf_patch, scalebar, moment0)

#: (channel label, colour for the label, [(kind, key), ...]).  Order is R, G, B.
#: A channel with several sources is their mean after per-source stretching.
COMPOSITES = {
    "nir_alma": [("450 $\\mu$m", "#ff5a4d", [("alma", "B9")]),
                 ("4.8 $\\mu$m", "#69e07a", [("jwst", "f480m_mosaic.fits")]),
                 ("2.12 $\\mu$m", "#6fb7ff", [("jwst", "f212n_mosaic.fits")])],
    "alma": [("3 mm", "#ff5a4d", [("alma", "B3")]),
             ("850 $\\mu$m", "#69e07a", [("alma", "B7")]),
             ("450 $\\mu$m", "#6fb7ff", [("alma", "B9")])],
    "alma_lines": [("CS 2-1 + SO 3(2)-2(1)", "#ff5a4d",
                    [("line", "CS21"), ("line", "SO32")]),
                   ("3 mm", "#69e07a", [("alma", "B3")]),
                   ("450 + 850 $\\mu$m", "#6fb7ff",
                    [("alma", "B9"), ("alma", "B7")])],
}
#: which map supplies the grid everything else is reprojected onto: either a
#: channel index, whose first map is used, or a (channel, map) pair.  For
#: ``alma_lines`` that is Band 7, the finest beam and pixel of the five maps.
GRID_CHANNEL = {"nir_alma": 2, "alma": 1, "alma_lines": (2, 1)}
#: One-line description of each composite, printed with its cuts.  Not drawn
#: on the panels: the per-channel labels in the corner already say what is in
#: them, and a second caption repeating that crowds a 1.5" field.
TITLES = {"nir_alma": "F212N + F480M + ALMA 450 $\\mu$m",
          "alma": "ALMA 450 + 850 $\\mu$m + 3 mm",
          "alma_lines": "ALMA continuum + CS/SO, native resolution"}

#: Default lower percentile per composite.  The line maps of ``alma_lines``
#: are noisier per pixel than the continuum, so a 1% floor leaves their
#: background well up the asinh curve and the panel reads as noise.
LO_PCT = {"nir_alma": 1.0, "alma": 1.0, "alma_lines": 25.0}

#: PSF/beam marker for the grid channel of each composite
JWST_FWHM = {"f212n_mosaic.fits": 0.07, "f480m_mosaic.fits": 0.16}


def load_channel(kind, key, size):
    """(data, wcs, beam or None) for one map of one channel."""
    if kind == "alma":
        path = mmc.CONTINUUM[key]["path"]
        data, w = cutout(path, size)
        beam = radio_beam.Beam.from_fits_header(fits.getheader(path))
        return np.squeeze(data) * 1e3, w, beam        # mJy/beam
    if kind == "cont":
        path = os.path.join(mmc.OUTDIR, "cont_%s_matched.fits" % key)
        data, w = cutout(path, size)
        beam = radio_beam.Beam.from_fits_header(fits.getheader(path))
        return np.squeeze(data) * 1e3, w, beam        # mJy/beam, 0.25" beam
    if kind == "line":
        return native_moment0(key, size)              # Jy/beam km/s
    data, w = cutout(os.path.join(MOSAICS, key), size)
    return data, w, None                              # MJy/sr


#: Moment window and line-free baseline, matching make_multiwavelength_panels.
V_SYS, V_WINDOW, V_LINEFREE, V_EDGE = 45.0, 220.0, 250.0, 700.0


def native_moment0(key, size, pad=1.6):
    """Moment 0 of a line at the native resolution of its own cube.

    ``make_multiwavelength_panels.moment0`` works on the matched cubes, which
    are all smoothed to a 0.25" beam; this reads the delivered cube instead, so
    the Band 3 lines come in at 0.18" and the Band 7 lines at 0.07".  Only the
    channels within V_EDGE of systemic and only the pixels inside the cutout
    are touched, so the 38 GB Band 3 cubes never have to be read in full.

    ``pad`` widens the spatial cutout, so that reprojecting onto a finer grid
    afterwards does not run off the edge of the array.
    """
    meta = mmc.LINES[key]
    cache = os.path.join(config.WORKROOT, "rgb_native_moments",
                         "%s_%.2farcsec.npz" % (key, size.to(u.arcsec).value))
    if os.path.exists(cache):
        z = np.load(cache)
        beam = radio_beam.Beam(float(z["bmaj"]) * u.arcsec,
                               float(z["bmin"]) * u.arcsec,
                               float(z["bpa"]) * u.deg)
        return z["m0"], WCS(fits.Header.fromstring(str(z["hdr"]))), beam
    with fits.open(meta["path"], memmap=True) as hl:
        hdr = hl[0].header
        wcs = WCS(hdr)
        wcel = wcs.celestial
        scale = abs(wcel.proj_plane_pixel_scales()[0].to(u.arcsec)).value
        x0, y0 = (float(v) for v in wcel.world_to_pixel(COORD))
        half = int(np.ceil(pad * size.to(u.arcsec).value / scale))
        xs = slice(max(int(round(x0)) - half, 0), int(round(x0)) + half + 1)
        ys = slice(max(int(round(y0)) - half, 0), int(round(y0)) + half + 1)

        nchan = hdr["NAXIS3"]
        freq = (hdr["CRVAL3"]
                + (np.arange(nchan) + 1 - hdr["CRPIX3"]) * hdr["CDELT3"])
        rest = meta["restfreq"].to(u.Hz).value
        vel = 2.99792458e5 * (rest - freq) / rest       # radio convention
        keep = np.abs(vel - V_SYS) < V_EDGE
        if not keep.any():
            raise ValueError("%s: no channels within %.0f km/s of systemic"
                             % (key, V_EDGE))
        zs = slice(int(np.argmax(keep)), nchan - int(np.argmax(keep[::-1])))

        cube = np.squeeze(hl[0].data[..., zs, ys, xs]).astype("float64")
        beam = radio_beam.Beam.from_fits_header(hdr)
    vel = vel[zs]
    dv = abs(vel[1] - vel[0])
    linefree = np.abs(vel - V_SYS) > V_LINEFREE
    cube = cube - np.median(cube[linefree], axis=0)[None]
    window = np.abs(vel - V_SYS) < V_WINDOW
    m0 = cube[window].sum(axis=0) * dv                  # Jy/beam km/s
    wout = wcel[ys, xs]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, m0=m0, hdr=wout.to_header().tostring(),
             bmaj=beam.major.to(u.arcsec).value,
             bmin=beam.minor.to(u.arcsec).value,
             bpa=beam.pa.to(u.deg).value)
    return m0, wout, beam


def asinh_cut(a, vmin, vmax, asinh_a):
    x = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.arcsinh(x / asinh_a) / np.arcsinh(1.0 / asinh_a)


def channel_limits(kind, data, lo_pct, hi_pct):
    """Per-map cut.  JWST keeps the fixed cut the other figures use."""
    if kind == "jwst":
        return JWST_VMIN, JWST_VMAX
    good = data[np.isfinite(data)]
    return float(np.percentile(good, lo_pct)), float(np.percentile(good, hi_pct))


def build(name, size, asinh_a, lo_pct, hi_pct, shared_alma=False):
    chans = COMPOSITES[name]
    loaded = [[load_channel(kind, key, size) for kind, key in srcs]
              for _, _, srcs in chans]
    gi = GRID_CHANNEL[name]
    gc, gm = gi if isinstance(gi, tuple) else (gi, 0)
    ref_data, ref_wcs, ref_beam = loaded[gc][gm]
    hdr = ref_wcs.to_header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"], hdr["NAXIS2"] = ref_data.shape[1], ref_data.shape[0]

    if shared_alma and name == "alma":
        allv = np.concatenate([d[np.isfinite(d)].ravel()
                               for chan in loaded for d, _, _ in chan])
        shared = (float(np.percentile(allv, lo_pct)),
                  float(np.percentile(allv, hi_pct)))
    else:
        shared = None

    planes, info = [], []
    for (label, colour, srcs), maps in zip(chans, loaded):
        parts, cuts = [], []
        for (kind, key), (data, w, _beam) in zip(srcs, maps):
            arr = data if w is ref_wcs else \
                reproject_interp((data, w), hdr, shape_out=ref_data.shape)[0]
            vmin, vmax = shared or channel_limits(kind, data, lo_pct, hi_pct)
            parts.append(asinh_cut(arr, vmin, vmax, asinh_a))
            cuts.append((kind, key, vmin, vmax, float(np.nanmax(data))))
        planes.append(parts[0] if len(parts) == 1 else np.mean(parts, axis=0))
        info.append((label, colour, cuts))
    return np.nan_to_num(np.dstack(planes)), ref_wcs, ref_beam, info


def panel(ax, rgb, wcs, beam, info, size):
    ax.imshow(rgb, origin="lower", extent=extent_of(wcs, rgb))
    s = size.to(u.arcsec).value
    ax.set_xlim(s, -s)
    ax.set_ylim(-s, s)
    ax.set_aspect("equal")
    ax.grid(False)
    for k, (label, colour, _cuts) in enumerate(info):
        ax.text(0.96, 0.94 - 0.095 * k, label, transform=ax.transAxes,
                ha="right", va="top", color=colour, fontsize=FS_LABEL,
                zorder=7, path_effects=[withStroke(linewidth=2.5,
                                                   foreground="k")])
    if beam is not None:
        beam_patch(ax, beam)
    crosshair(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=SIZE.to(u.arcsec).value,
                    help="half-size of each panel, arcsec")
    ap.add_argument("--asinh", type=float, default=ASINH_A,
                    help="asinh softening parameter")
    ap.add_argument("--lo-percent", type=float, default=None,
                    help="lower percentile for the ALMA channels; the "
                         "per-composite default in LO_PCT if not given")
    ap.add_argument("--hi-percent", type=float, default=100.0,
                    help="upper percentile for the ALMA channels")
    ap.add_argument("--shared-alma", action="store_true",
                    help="put the three ALMA bands of composite B on one cut, "
                         "which turns colour into spectral index")
    ap.add_argument("--composites", default="nir_alma,alma,alma_lines",
                    help="comma-separated composites to draw")
    args = ap.parse_args()
    size = args.size * u.arcsec
    names = [n for n in args.composites.split(",") if n]

    os.makedirs(FIGDIR, exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 5.6),
                             sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.02), squeeze=False)
    axes = axes[0]

    for ax, name in zip(axes, names):
        lo_pct = args.lo_percent if args.lo_percent is not None \
            else LO_PCT[name]
        rgb, wcs, beam, info = build(name, size, args.asinh, lo_pct,
                                     args.hi_percent, args.shared_alma)
        panel(ax, rgb, wcs, beam, info, size)
        print("=== %s: %s" % (name, TITLES[name].replace("$\\mu$", "u")))
        for label, colour, cuts in info:
            for kind, key, vmin, vmax, peak in cuts:
                print("   %-22s %-5s %-22s cut %9.4f to %9.4f, peak %.4g"
                      % (label.replace("$\\mu$", "u"), kind, key, vmin, vmax,
                         peak))
        # each composite also written on its own, at the same stretch
        f1, a1 = plt.subplots(figsize=(5.6, 5.6))
        panel(a1, rgb, wcs, beam, info, size)
        a1.set_xlabel(r"$\Delta\alpha$ ['']", fontsize=FS_AXIS)
        a1.set_ylabel(r"$\Delta\delta$ ['']", fontsize=FS_AXIS)
        a1.tick_params(labelsize=FS_TICK, direction="out", length=4)
        f1.tight_layout()
        for ext in ("png", "pdf"):
            f1.savefig(os.path.join(FIGDIR, "MUBLO_rgb_%s.%s" % (name, ext)),
                       dpi=200, bbox_inches="tight")
        plt.close(f1)

    scalebar(axes[0])
    for ax in axes:
        ax.tick_params(labelsize=FS_TICK, direction="out", length=4)
    axes[0].set_ylabel(r"$\Delta\delta$ ['']", fontsize=FS_AXIS)
    fig.supxlabel(r"$\Delta\alpha$ ['']", fontsize=FS_AXIS, y=0.03)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "MUBLO_rgb_composites")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=200, bbox_inches="tight")
    print("\n=== wrote %s.{png,pdf} and MUBLO_rgb_{%s}.{png,pdf}"
          % (out, ",".join(names)))


if __name__ == "__main__":
    main()

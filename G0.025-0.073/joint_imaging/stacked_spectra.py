#!/usr/bin/env python3
"""
Stacked spectra of the detected lines and of the informative non-detections.

The counterpart, for 2025.1.00021.S, of Figure 2 of Ginsburg et al. (2024),
which showed ACES spectra of the detected lines on the left and of the
relevant non-detections on the right, offset vertically.  Here the
non-detections are split in two columns: the hydrogen-bearing species, and the
hydrogen-free species together with the rare isotopologues of the detected
molecules.

Every spectrum is the mean brightness temperature in a 0.5" radius aperture on
the MUBLO, taken from the same cached aperture spectra as
isotopologue_ratios.py, baselined on line-free channels away from every
catalogued bright line, and averaged to BIN_KMS.  Non-detections carry a dashed
Gaussian at the 3 sigma matched-filter limit, with the MUBLO profile
(v = 45 km/s, sigma = 67 km/s).

The error on that limit comes from the field.  The formal error of the matched
filter treats the channels as independent and misses the structure that
resolved-out extended emission leaves in every aperture.  The same aperture and
the same matched filter are therefore applied on rings of source-free positions
around the MUBLO, and the standard deviation of their S/N multiplies the formal
error, as cs_rotation_diagram.empirical_limit_scale does for the per-pixel
limits of tab_lines.tex.  HCN 1-0 shows the size of the effect: its matched
filter gives 6.4 sigma against the channel noise and 2.2 sigma against the
field.  Across the plotted non-detections the factor runs from 1.1 to 2.9.  The
Band 7 and Band 9 joint images are 4.6" across, so their rings (1.2" and 1.7")
hold 17 apertures; the Band 3 rings (2, 3 and 4") hold 55.

Usage:
    python stacked_spectra.py            # figure
    python stacked_spectra.py --survey   # S/N table for every candidate
"""
import argparse
import os
import re
import sys

import numpy as np
import radio_beam
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import isotopologue_ratios as iso  # noqa: E402
import line_inventory as inv  # noqa: E402

FIGDIR = os.path.join(config.ROOT, "png_figures")
OFFDIR = os.path.join(os.path.dirname(iso.CACHE), "offsource_apertures")
RADIUS = 0.5        # arcsec, the aperture of isotopologue_ratios.py
BIN_KMS = 10.0
VLIM = (-400.0, 500.0)
CKMS = 2.99792458e5

# (cache key, label, rest frequency GHz, multiplier)
DETECTED = [
    ("SO32", "SO 3(2)-2(1)", 99.299870, 1),
    ("CS21", "CS 2-1", 97.980953, 1),
    ("SO2211", "SO 2(2)-1(1)", 86.093950, 1),
    ("34SO32", r"$^{34}$SO 3(2)-2(1)", 97.715317, 1),
    ("SO2_431", r"SO$_2$ 4(3,1)-3(2,2)", 332.505242, 10),
    ("CS76", "CS 7-6", 342.882850, 10),
    ("SO8877", "SO 8(8)-7(7)", 344.310612, 10),
    ("13CO32", r"$^{13}$CO 3-2", 330.587965, 1),
    ("CO32", "CO 3-2", 345.795990, 1),
]

HYDROGENIC = [
    ("HCN10", "HCN 1-0", 88.631602, 1),
    ("H13CN10", r"H$^{13}$CN 1-0", 86.339920, 1),
    ("HN13C10", r"HN$^{13}$C 1-0", 87.090850, 1),
    ("HNC76", "HNC 7-6", 634.510830, 5),
    ("H13COp10", r"H$^{13}$CO$^+$ 1-0", 86.754288, 1),
    ("HC18Op10", r"HC$^{18}$O$^+$ 1-0", 85.162220, 1),
    ("HCSp21", r"HCS$^+$ 2-1", 85.347890, 1),
    ("HOCOp404", r"HOCO$^+$ 4(0,4)-3(0,3)", 85.531512, 1),
    ("HNCO404", "HNCO 4(0,4)-3(0,3)", 87.925237, 1),
    ("HC3N1110", r"HC$_3$N 11-10", 100.076392, 1),
    ("CCH10", "CCH 1(3/2)-0(1/2)", 87.316925, 1),
    ("CH3OH211", r"CH$_3$OH 2(1,1)-1(1,0)", 97.582798, 1),
    ("H2CS10010", r"H$_2$CS 10(0,10)-9(0,9)", 342.944369, 5),
    ("H2CO919", r"H$_2$CO 9(1,9)-8(1,8)", 631.702827, 5),
    ("H40a", r"H40$\alpha$", 99.022952, 1),
]

HFREE = [
    ("SiO21", "SiO 2-1", 86.846960, 1),
    # rest frequency from B and D fitted to the CDMS SiO 2-1, 5-4, 6-5 and 8-7
    # frequencies (residuals < 0.1 MHz)
    ("SiO1514_fit", "SiO 15-14", 650.956250, 5),
    ("SiO21v1", "SiO v=1 2-1", 86.243428, 1),
    ("OCS87", "OCS 8-7", 97.301208, 1),
    ("OCS76", "OCS 7-6", 85.139103, 1),
    ("SO4544", "SO 4(5)-4(4)", 100.029640, 1),
    ("CS1312", "CS 13-12", 636.532460, 5),
    ("C33S21", r"C$^{33}$S 2-1", 97.172060, 1),
    ("33SO9887", r"$^{33}$SO 9(8)-8(7)", 343.088290, 5),
    ("S18O2211", r"S$^{18}$O 2(2)-1(1)", 99.803320, 1),
]

# Covered and checked by --survey; not plotted unless moved into a list above.
EXTRA = [
    # SO 2(2)-1(1) sits 304 km/s away and fills the red half of the window
    ("CCS7665", "CCS 7(6)-6(5)", 86.181391, 1),
    ("SO2_13212", r"SO$_2$ 13(2,12)-12(1,11)", 345.338538, 1),
    ("SO2_11667", r"SO$_2$ 11(6,6)-12(5,7)", 331.580244, 1),
    ("34SO7867", r"$^{34}$SO 7(8)-6(7)", 333.902130, 1),
    ("SO18O_13212", r"SO$^{18}$O 13(2,12)-12(1,11)", 332.589530, 1),
    ("SO18O_14213", r"SO$^{18}$O 14(2,13)-13(1,12)", 342.685300, 1),
    ("HC3N3837", r"HC$_3$N 38-37", 345.609010, 1),
    ("SO1718", "SO 17(18)-17(17)", 630.708370, 1),
    ("SO1111", "SO 11(11)-11(10)", 651.493460, 1),
    ("SO2_955", r"SO$_2$ 9(5,5)-8(4,4)", 632.193370, 1),
    ("SO2_1055", r"SO$_2$ 10(5,5)-9(4,6)", 651.299910, 1),
    ("SO2_18315", r"SO$_2$ 18(3,15)-17(2,16)", 653.109720, 1),
    ("34SO1515", r"$^{34}$SO 15(15)-14(14)", 632.647840, 1),
    ("34SO1615", r"$^{34}$SO 16(15)-15(14)", 633.293150, 1),
    ("C33S1312", r"C$^{33}$S 13-12", 631.280350, 1),
    ("13CS1413", r"$^{13}$CS 14-13", 647.076150, 1),
]

# The red-wing window in which abundance_comparison.py measures CO.
CO_WINDOWS = {"13CO32": (120.0, 200.0), "CO32": (120.0, 200.0),
              "CS21": (120.0, 200.0)}

_CUBES = {}


def cubes():
    if not _CUBES:
        _CUBES["paths"] = inv.cube_paths()
        _CUBES["headers"] = inv.load_headers(_CUBES["paths"])
    return _CUBES["paths"], _CUBES["headers"]


def plain(label):
    """Strip the mathtext from a label: r'H$^{13}$CN 1-0' -> 'H13CN 1-0'."""
    return re.sub(r"[$^_{}]", "", label)


def short(name):
    """'SO2 13(2,12)-12(1,11)' -> 'SO2', for contaminant tick labels."""
    return name.split()[0]


def ring_positions(halfwidth):
    """Aperture centres, as (dx, dy) arcsec offsets; row 0 is the MUBLO.

    Neighbouring apertures on a ring are about one aperture diameter apart.
    The Band 7 and 9 joint images are 4.6" across, which leaves room for rings
    at 1.2" and 1.7"; Band 3 gets rings at 2, 3 and 4".
    """
    radii = (2.0, 3.0, 4.0) if halfwidth > 4.0 + RADIUS + 0.1 else (1.2, 1.7)
    pos = [(0.0, 0.0)]
    for r in radii:
        if r + RADIUS + 0.05 > halfwidth:
            continue
        n = int(2 * np.pi * r / (2 * RADIUS))
        ang = 2 * np.pi * np.arange(n) / n
        pos.extend(zip(r * np.cos(ang), r * np.sin(ang)))
    return np.array(pos)


def offsource_spectra(label, path):
    """Aperture spectra (Jy) at the MUBLO and at the ring positions.

    One pass through the cube serves every line in it, so the result is cached
    per cube.  ``complete`` is False for apertures that reach blanked pixels.
    """
    os.makedirs(OFFDIR, exist_ok=True)
    fn = os.path.join(OFFDIR, "%s_r%.2f.npz" % (label.replace(" ", "_"),
                                                 RADIUS))
    if os.path.exists(fn):
        d = np.load(fn)
        return d["freq"], d["spec"], d["pos"], d["complete"]
    with fits.open(path, memmap=True) as hdul:
        hdr = hdul[0].header
        beam = radio_beam.Beam.from_fits_header(hdr)
        pix = abs(hdr["CDELT1"]) * 3600.0
        ppb = float(beam.sr / ((pix * u.arcsec) ** 2).to(u.sr))
        x, y = [float(v) for v in WCS(hdr).celestial.world_to_pixel(inv.COORD)]
        nx, ny, nchan = hdr["NAXIS1"], hdr["NAXIS2"], hdr["NAXIS3"]
        pos = ring_positions(min(x, nx - 1 - x, y, ny - 1 - y) * pix)
        reach = (np.hypot(*pos.T).max() + RADIUS) / pix + 2
        ys, ye = max(0, int(y - reach)), min(ny, int(y + reach) + 1)
        xs, xe = max(0, int(x - reach)), min(nx, int(x + reach) + 1)
        yy, xx = np.mgrid[ys:ye, xs:xe]
        masks = [np.hypot(xx - (x + dx / pix), yy - (y + dy / pix)) * pix
                 < RADIUS for dx, dy in pos]
        data = hdul[0].data
        cube = data if data.ndim == 3 else data[0]
        mid = np.asarray(cube[nchan // 2, ys:ye, xs:xe])
        complete = np.array([np.isfinite(mid[m]).all() for m in masks])
        spec = np.zeros((len(pos), nchan))
        for c0 in range(0, nchan, 64):
            c1 = min(nchan, c0 + 64)
            # whole rows are contiguous on disk; a strided box is far slower
            blk = np.asarray(cube[c0:c1, ys:ye], dtype="float64")[:, :, xs:xe]
            for i, m in enumerate(masks):
                spec[i, c0:c1] = np.nansum(blk[:, m], axis=1) / ppb
        f0 = hdr["CRVAL3"] + (1 - hdr["CRPIX3"]) * hdr["CDELT3"]
        freq = f0 + np.arange(nchan) * hdr["CDELT3"]
    np.savez(fn, freq=freq, spec=spec, pos=pos, complete=complete)
    return freq, spec, pos, complete


def reduce(vel, spec, jtok, contam):
    """Baseline, bin and matched-filter one aperture spectrum in Jy."""
    order = np.argsort(vel)
    vel, tb = vel[order], spec[order] * jtok

    def linefree(v):
        off = np.abs(v - inv.VSYS) > inv.LINEFREE_KMS
        for _, vc in contam:
            off &= np.abs(v - vc) > iso.BASELINE_HALF
        if off.sum() < 20:
            off = np.abs(v - inv.VSYS) > 300.0
            for _, vc in contam:
                off &= np.abs(v - vc) > 150.0
        return off

    base, _ = inv.robust_baseline(vel, tb, linefree(vel))
    tb = tb - base
    dv = abs(np.median(np.diff(vel)))
    nb = max(1, int(round(BIN_KMS / dv)))
    n = vel.size // nb
    vb = vel[:n * nb].reshape(n, nb).mean(1)
    tbb = tb[:n * nb].reshape(n, nb).mean(1)
    _, rms = inv.robust_baseline(vb, tbb, linefree(vb))

    # Matched filter on the plotted bins, so the dashed limit belongs to the
    # spectrum drawn.  isotopologue_ratios.masked_matched_filter does the same
    # on 20 km/s bins but returns nothing for the Band 9 windows, where its
    # contaminant masks leave no line-free channels.
    tpl = np.exp(-0.5 * ((vb - inv.VSYS) / inv.SIGMA) ** 2)
    good = np.isfinite(tbb)
    sw2 = np.sum(tpl[good] ** 2)
    amp = np.sum(tpl[good] * tbb[good]) / sw2
    return dict(vel=vb, tb=tbb, rms=rms, amp=amp, eamp=rms / np.sqrt(sw2),
                vcover=(vel.min(), vel.max()))


def spectrum(key, label, freq):
    """Baselined, binned mean T_B in the aperture, with matched-filter S/N."""
    paths, headers = cubes()
    cube = inv.find_cube(freq, paths, headers)
    if cube is None:
        return None
    out = iso.cached_spectrum(key, paths[cube], freq, RADIUS)
    if out is None:
        return None
    vel, spec, beam = out
    omega = (np.pi * (RADIUS * u.arcsec) ** 2).to(u.sr)
    jtok = beam.jtok(freq * u.GHz).value * float(beam.sr / omega)
    # the line itself, under a catalogue frequency that differs from ours
    contam = [(nm, vc) for nm, vc in
              iso.contaminant_velocities(freq, exclude_ghz=(freq,))
              if nm != plain(label)]
    s = reduce(vel, spec, jtok, contam)

    fq, offspec, pos, complete = offsource_spectra(cube, paths[cube])
    voff = (freq * 1e9 - fq) / (freq * 1e9) * CKMS
    keep = np.abs(voff - inv.VSYS) < 900
    chi = []
    for i in np.flatnonzero(complete)[1:]:
        r = reduce(voff[keep], offspec[i, keep], jtok, contam)
        if np.isfinite(r["amp"]) and r["eamp"] > 0:
            chi.append(r["amp"] / r["eamp"])
    chi = np.array(chi)
    scale = max(1.0, float(np.std(chi))) if chi.size >= 8 else 1.0

    order = np.argsort(vel)
    amp20, eamp20, blends = iso.masked_matched_filter(vel[order], spec[order],
                                                      freq)
    s.update(cube=cube, snr=s["amp"] / s["eamp"],
             snr_field=s["amp"] / (s["eamp"] * scale), scale=scale,
             noff=chi.size, chi_med=np.median(chi) if chi.size else np.nan,
             lim3=iso.NSIGMA * s["eamp"] * scale,
             snr20=amp20 / eamp20 if eamp20 > 0 else np.nan,
             contam=[(nm, vc) for nm, vc in contam
                     if VLIM[0] + 30 < vc < VLIM[1] - 30],
             blends=blends or [])
    return s


def survey():
    print("0.5\" aperture, %g km/s bins; matched filter v = %g, sigma = %g "
          "km/s.  S/N uses the channel noise, S/N_f the scatter at %s"
          % (BIN_KMS, inv.VSYS, inv.SIGMA, "off-source apertures"))
    print("%-12s %-27s %-8s %6s %6s %5s %4s %6s %6s %7s %7s %13s  %s"
          % ("key", "line", "cube", "S/N", "S/N_f", "scale", "noff", "chimed",
             "S/N20", "T_tpl", "3sig_f", "v covered", "blends"))
    for group in (DETECTED, HYDROGENIC, HFREE, EXTRA):
        for key, label, freq, _ in group:
            s = spectrum(key, label, freq)
            if s is None:
                print("%-12s %-27s not covered" % (key, plain(label)))
                continue
            print("%-12s %-27s %-8s %6.1f %6.1f %5.2f %4d %6.2f %6.1f %7.3f "
                  "%7.3f %6.0f,%-6.0f  %s"
                  % (key, plain(label), s["cube"], s["snr"], s["snr_field"],
                     s["scale"], s["noff"], s["chi_med"], s["snr20"], s["amp"],
                     s["lim3"], s["vcover"][0], s["vcover"][1],
                     "; ".join(s["blends"])), flush=True)
        print()


def panel(ax, group, color_cycle, limit_template, windows=None):
    """Stack the spectra bottom-up so that no two traces cross.

    Each spectrum sits a fixed gap above the 99.5th percentile of the one
    below it, measured from its own 0.5th percentile.  Returns, per row from
    the top, the label artists and the contaminant marks drawn under the row.
    """
    spectra = [(key, label, freq, mult, spectrum(key, label, freq))
               for key, label, freq, mult in group]
    spectra = [row for row in spectra if row[4] is not None]
    inview = [(np.nanpercentile(s["tb"][(s["vel"] > VLIM[0]) & (s["vel"] < VLIM[1])]
                                * m, [0.5, 99.5]))
              for _, _, _, m, s in spectra]
    span = np.median([hi - lo for lo, hi in inview])
    gap = 0.45 * span
    offsets = np.zeros(len(spectra))
    top = None
    for i in range(len(spectra) - 1, -1, -1):
        lo, hi = inview[i]
        offsets[i] = 0.0 if top is None else top - min(lo, 0.0) + gap
        top = offsets[i] + max(hi, 0.0)
    rows = []
    for i, (key, label, freq, mult, s) in enumerate(spectra):
        c = color_cycle[i % len(color_cycle)]
        y0 = offsets[i]
        lo, hi = inview[i]
        ax.axhline(y0, color=c, ls=":", lw=0.8, alpha=0.5)
        if windows and key in windows:
            w0, w1 = windows[key]
            ax.fill_between([w0, w1], y0 + min(lo, 0), y0 + hi, color="gold",
                            alpha=0.3, lw=0, zorder=0)
        ax.step(s["vel"], s["tb"] * mult + y0, where="mid", color=c, lw=0.8)
        if limit_template:
            v = np.linspace(max(VLIM[0], s["vcover"][0]),
                            min(VLIM[1], s["vcover"][1]), 400)
            ax.plot(v, y0 + mult * s["lim3"]
                    * np.exp(-0.5 * ((v - inv.VSYS) / inv.SIGMA) ** 2),
                    color=c, ls="--", lw=1.0, alpha=0.85)
        txt = label + ("  ($\\times$%g)" % mult if mult != 1 else "")
        tl = ax.text(VLIM[0] + 20, y0 + max(hi, 0) + 0.08 * gap, txt, color=c,
                     fontsize=10, va="bottom", ha="left",
                     bbox=dict(facecolor="w", edgecolor="none", alpha=0.7,
                               pad=0.5))
        tc = ax.annotate(s["cube"], xy=(1, 0), xycoords=tl, xytext=(6, 0),
                         textcoords="offset points", color="0.45",
                         fontsize=7.5, va="bottom", ha="left")
        marks = []
        for nm, vc in s["contam"]:
            marks += ax.plot([vc, vc], [y0 + min(lo, 0) - 0.05 * gap,
                                        y0 + min(lo, 0) - 0.3 * gap],
                             color="0.4", lw=0.9)
            marks.append(ax.text(vc, y0 + min(lo, 0) - 0.32 * gap, short(nm),
                                 fontsize=6.5, color="0.4", ha="center",
                                 va="top"))
        rows.append(dict(key=key, label=tl, cube=tc, marks=marks))
    lo0 = inview[-1][0] if spectra else 0.0
    ax.set_xlim(*VLIM)
    ax.set_ylim(min(lo0, 0) - 0.6 * gap, top + 0.9 * gap)
    ax.axvline(inv.VSYS, color="0.75", lw=0.6, zorder=0)
    ax.set_xlabel(r"$V_{\rm LSR}$ [km s$^{-1}$]")
    return rows


def hits(row, marks, renderer):
    """Window extents of the marks that overlap a row's label or cube label."""
    boxes = [m.get_window_extent(renderer) for m in marks]
    return [b for b in boxes
            if any(a.get_window_extent(renderer).overlaps(b)
                   for a in (row["label"], row["cube"]))]


def clear_label(fig, ax, row, marks):
    """Slide a row label to the right until it clears the marks above it.

    A row label sits in the gap where the row above draws its contaminant
    ticks.  Returns False if the label would leave the axes first.
    """
    for _ in range(len(marks) + 1):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = hits(row, marks, renderer)
        if not boxes:
            return True
        x1 = ax.transData.inverted().transform((max(b.x1 for b in boxes), 0))[0]
        row["label"].set_x(x1 + 10)
        fig.canvas.draw()
        if row["cube"].get_window_extent(renderer).x1 > \
                ax.get_window_extent(renderer).x1:
            return False
    return False


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["k", "#d62728"]
    groups = [
        (DETECTED, False, "Detected"),
        (HYDROGENIC, True, "Hydrogen-bearing, not detected"),
        (HFREE, True, "Hydrogen-free and rare isotopologues, not detected"),
    ]
    nmax = max(len(g[0]) for g in groups)
    fig, axes = plt.subplots(1, 3, figsize=(18, 1.0 * nmax + 2))
    panels = []
    for ax, (group, lim, title) in zip(axes, groups):
        panels.append(panel(ax, group, colors, lim, windows=CO_WINDOWS))
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel(r"Mean brightness temperature in 0.5$''$ aperture, "
                       r"$T_B$ [K] + offset")
    fig.tight_layout()

    for ax, rows in zip(axes, panels):
        for upper, row in zip(rows[:-1], rows[1:]):
            if not clear_label(fig, ax, row, upper["marks"]):
                print("label of %s overlaps a contaminant tick" % row["key"])

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "MUBLO_stacked_spectra")
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out, ext), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s.{png,pdf}" % out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", action="store_true")
    args = ap.parse_args()
    if args.survey:
        survey()
    else:
        figure()


if __name__ == "__main__":
    main()

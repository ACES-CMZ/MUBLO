#!/usr/bin/env python3
"""
Gaussian fits to the aperture-mean spectrum of every detected line, in one common aperture.

tab_lines.tex used to list, for each line, the median over pixels of a per-pixel Gaussian fit
(cs_rotation_diagram.py).  Two problems with that: each line is fitted on its own set of pixels
(665 for SO 3-2, 68 for SO 8-7), so the columns are not comparable between lines, and the medians
inherit the per-pixel width bound (with a 20 km/s bound, 40 of the 68 SO 8-7 pixels sat on it).
Here every line is measured the same way in the same aperture:

* the mean brightness temperature in a 0.5" radius aperture on the MUBLO, baselined on line-free
  channels and binned to 10 km/s, exactly as stacked_spectra.py and so_rotation_diagram.py form it
  (so the W listed here belongs to the same spectra as the SO rotation diagram);
* a Gaussian plus a constant, fitted over -400 < v < +500 km/s with channels near catalogued
  contaminant lines masked, sigma bounded to SIG_MIN-500 km/s (SIG_MIN = 5 km/s, half a channel);
* errors: the formal fit errors from the channel rms, multiplied by the off-source scatter factor of
  the same aperture (stacked_spectra.spectrum 'scale', the factor by which resolved-out structure
  makes the matched-filter scatter at source-free positions exceed the channel-noise prediction).
  Flux-scale uncertainty (5, 10, 20% in Bands 3, 7, 9) is listed separately, not included.

W is the Gaussian integral A sigma sqrt(2 pi); W_sum, the direct channel sum over |v - 45| < 250 km/s
(within the covered range), is given beside it as a check on profiles that are not Gaussian.

Undetected lines (role 'limit' in make_matched_cubes.LINES) get the 3 sigma limit of stacked_spectra.py in the
same aperture: the matched filter with the MUBLO profile (v = 45, sigma = 67 km/s), its error multiplied by
the off-source scatter factor, times sigma sqrt(2 pi).  As in the 3D-filter column of tab_limits.tex, the
limit is the measured value, if positive, plus 3 sigma.  Lines that stacked_spectra flags as blended
(H2CS 10-9 lies 54 km/s from CS 7-6) carry the blend in column 'blend'.

SO 8(8)-7(7) lies at the edge of its spectral window; the spectrum ends at about +200 km/s, and the
fit uses the channels that exist.

Writes work/cs_analysis/line_aperture_fits.ecsv.

Usage:
    python line_aperture_fits.py
"""
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import line_inventory as inv  # noqa: E402
import make_matched_cubes as mmc  # noqa: E402
import stacked_spectra as ss  # noqa: E402

OUT = os.path.join(config.WORKROOT, "cs_analysis", "line_aperture_fits.ecsv")
SIG_MIN, SIG_MAX = 5.0, 500.0
FIT_RANGE = (-400.0, 500.0)
SUM_HALF = 250.0
FLUXCAL = {"B3": 0.05, "B7": 0.10, "B9": 0.20}

# mmc.LINES key -> (stacked_spectra cache key, label).  The cache keys follow stacked_spectra.DETECTED
# so the cached aperture spectra are reused.
KEYS = {
    "CS21": ("CS21", "CS 2-1"),
    "CS76": ("CS76", "CS 7-6"),
    "SO2211": ("SO2211", "SO 2(2)-1(1)"),
    "SO32": ("SO32", "SO 3(2)-2(1)"),
    "SO8877": ("SO8877", "SO 8(8)-7(7)"),
    "S34O32": ("34SO32", "34SO 3(2)-2(1)"),
    "SO2_431": ("SO2_431", "SO2 4(3,1)-3(2,2)"),
}


def gauss_const(v, amp, v0, sigma, base):
    return amp * np.exp(-0.5 * ((v - v0) / sigma) ** 2) + base


def fit_one(key):
    meta = mmc.LINES[key]
    skey, label = KEYS[key]
    freq = meta["restfreq"].to("GHz").value
    s = ss.spectrum(skey, label, freq)
    if s is None:
        print("%-10s not covered" % key)
        return None
    v, tb, rms = s["vel"], s["tb"], s["rms"]
    use = np.isfinite(tb) & (v > FIT_RANGE[0]) & (v < FIT_RANGE[1])
    for _, vc in s["contam"]:
        use &= np.abs(v - vc) > 60.0
    vv, tt = v[use], tb[use]
    w0 = max(np.sum(tt[np.abs(vv - inv.VSYS) < SUM_HALF]) * abs(np.median(np.diff(v))), 0.0)
    a0 = max(np.nanmax(tt), 3 * rms)
    p0 = [a0, inv.VSYS, min(max(w0 / (a0 * np.sqrt(2 * np.pi)), 2 * SIG_MIN), 150.0), 0.0]
    bounds = ([0.0, -250.0, SIG_MIN, -10 * rms], [np.inf, 350.0, SIG_MAX, 10 * rms])
    popt, pcov = curve_fit(gauss_const, vv, tt, p0=p0, sigma=np.full(vv.size, rms),
                           absolute_sigma=True, bounds=bounds, maxfev=20000)
    perr = np.sqrt(np.diag(pcov)) * s["scale"]
    amp, v0, sig, base = popt
    chi2r = float(np.sum(((gauss_const(vv, *popt) - tt) / rms) ** 2) / (vv.size - 4))
    norm = np.sqrt(2 * np.pi)
    w = amp * sig * norm
    # dW/dA = sig norm, dW/dsig = amp norm, with the A-sigma covariance
    jac = np.array([sig * norm, 0.0, amp * norm, 0.0])
    ew = float(np.sqrt(jac @ pcov @ jac)) * s["scale"]
    insum = np.isfinite(tb) & (np.abs(v - inv.VSYS) < SUM_HALF)
    dv = abs(np.median(np.diff(v)))
    wsum = float(np.sum(tb[insum] - base) * dv)
    ewsum = float(rms * np.sqrt(insum.sum()) * dv * s["scale"])
    railed = sig <= SIG_MIN * 1.05 or sig >= SIG_MAX * 0.958
    row = dict(key=key, species=meta["species"], transition=meta["transition"], band=meta["band"],
               freq=freq, radius_arcsec=ss.RADIUS, bin_kms=float(dv), W=float(w), eW=ew,
               peak=float(amp), epeak=float(perr[0]), v0=float(v0), ev0=float(perr[1]),
               sigma=float(sig), esigma=float(perr[2]), base=float(base), chi2r=chi2r,
               W_sum=wsum, eW_sum=ewsum, rms=float(rms), field_scale=float(s["scale"]),
               snr_field_mf=float(s["snr_field"]), vmax_cover=float(s["vcover"][1]),
               fluxcal=FLUXCAL[meta["band"]], railed=bool(railed))
    print("%-10s W %7.1f +- %5.1f (sum %7.1f +- %5.1f)  peak %.3f K  v0 %+6.1f +- %4.1f  "
          "sigma %5.1f +- %4.1f  chi2r %.2f  field x%.2f  MF S/N %.1f%s"
          % (key, w, ew, wsum, ewsum, amp, v0, perr[1], sig, perr[2], chi2r, s["scale"],
             s["snr_field"], "  RAILED" if railed else ""))
    return row


def limit_one(key):
    """3 sigma limit on W (K km/s) for an undetected line, same aperture and spectra as stacked_spectra."""
    meta = mmc.LINES[key]
    match = [e for e in ss.HYDROGENIC + ss.HFREE if e[0] == key]
    if not match:
        raise KeyError("%s is not in stacked_spectra.HYDROGENIC or HFREE" % key)
    skey, label, freq, _ = match[0]
    s = ss.spectrum(skey, label, freq)
    if s is None:
        print("%-10s not covered" % key)
        return None
    norm = inv.SIGMA * np.sqrt(2 * np.pi)
    row = dict(key=key, species=meta["species"], transition=meta["transition"], band=meta["band"],
               freq=freq, radius_arcsec=ss.RADIUS, kind="limit", W_mf=float(s["amp"] * norm),
               limitW=float(max(s["amp"], 0.0) * norm + s["lim3"] * norm),
               blend="; ".join(s["blends"]), field_scale=float(s["scale"]),
               snr_field_mf=float(s["snr_field"]), vmax_cover=float(s["vcover"][1]))
    print("%-10s W_mf %7.1f  3sigma limit %6.1f K km/s  field x%.2f  S/N %.1f"
          % (key, row["W_mf"], row["limitW"], s["scale"], s["snr_field"]))
    return row


def perpixel_radial(key, edges=(0.0, 0.15, 0.3, 0.6)):
    """Median per-pixel sigma (cs_rotation_diagram.py maps) and pixel count in rings about the MUBLO."""
    path = os.path.join(config.WORKROOT, "cs_analysis", "%s_sigma.fits" % key)
    sig = fits.getdata(path)
    hdr = fits.getheader(path)
    x, y = WCS(hdr).celestial.world_to_pixel(inv.COORD)
    yy, xx = np.indices(sig.shape)
    r = np.hypot(xx - x, yy - y) * abs(hdr["CDELT1"]) * 3600.0
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.isfinite(sig) & (r >= lo) & (r < hi)
        out.append(dict(r_lo=lo, r_hi=hi, npix=int(m.sum()),
                        sigma_med=float(np.median(sig[m])) if m.any() else float("nan")))
    return out


def main():
    rows = [r for r in (fit_one(k) for k in KEYS) if r is not None]
    lims = [r for r in (limit_one(k) for k, m in mmc.LINES.items() if m["role"] == "limit")
            if r is not None]
    cols = sorted(set().union(*[r.keys() for r in rows + lims]) - {"key"})
    blank = dict((c, np.nan) for c in cols)
    blank.update(species="", transition="", band="", kind="", railed=False, blend="")
    t = Table([dict(blank, key=r["key"], **dict((c, r[c]) for c in r if c != "key"))
               for r in [dict(r, kind="fit") for r in rows] + lims],
              names=["key", "species", "transition", "band", "kind"] +
              [c for c in cols if c not in ("species", "transition", "band", "kind")])
    # per-pixel widths against radius, for the table note on the B7 lines
    t.meta["perpixel_sigma_rings"] = {k: perpixel_radial(k) for k in ("SO8877", "CS76", "SO2_431")}
    for k, rings in t.meta["perpixel_sigma_rings"].items():
        print("%-8s per-pixel median sigma: %s" % (k, "  ".join("%.2f-%.2f\" %.1f (n=%d)"
              % (g["r_lo"], g["r_hi"], g["sigma_med"], g["npix"]) for g in rings)))
    t.meta["comments"] = ["Gaussian + constant fits to the 0.5 arcsec aperture-mean spectra "
                          "(line_aperture_fits.py); errors include the off-source scatter factor."]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t.write(OUT, overwrite=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

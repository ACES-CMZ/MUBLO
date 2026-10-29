#!/usr/bin/env python3
"""
Absorption opacities for carbonaceous and silicate dust from optical constants.

``dust_surface_density.py`` reads the Ossenkopf & Henning (1994) tables, which
fix the composition (silicate plus amorphous carbon in OH94's proportions).
To ask what the MUBLO continuum implies if the dust has *no* silicates, the
opacity has to be built from the optical constants of each material, so this
module computes kappa_abs(lambda) in cm^2 per gram of dust for one material at
a time and leaves the mixing to the caller.

Optical constants

    The n, k tables distributed with optool (Dominik, Min & Tazaki 2021,
    https://github.com/cdominik/optool, lnk_data/), cached in
    ./opacity_tables/lnk/.  Only the data files are used; the opacities are
    computed here.

        c-z        amorphous carbon, Zubko et al. (1996); the carbon of the
                   DIANA standard opacities (Woitke et al. 2016)   rho 1.80
        c-p        amorphous carbon, Preibisch et al. (1993)       rho 1.80
        c-gra      graphite, Draine (2003), 1/3-2/3 Bruggeman mix
                   of the two axes                                  rho 2.16
        c-org      CHON organics, Henning et al. (1996)             rho 1.50
        astrosil   astronomical silicate, Draine (2003)             rho 3.30
        pyr-mg70   amorphous pyroxene Mg0.7Fe0.3SiO3,
                   Dorschner et al. (1995); the DIANA silicate      rho 3.01

    Graphite is anisotropic.  optool's c-gra merges the two axes into one
    isotropic index with the Bruggeman rule, which makes a sphere behave as a
    good conductor and drives its far-infrared absorption down by about an
    order of magnitude.  The usual treatment (Draine & Lee 1984; Draine 2003)
    computes the two axes separately and averages the opacities,
    kappa = kappa(E || c) / 3 + 2 kappa(E _|_ c) / 3, so ``graphite`` does
    that with Draine's own dielectric functions for a = 0.1 um grains,
    https://www.astro.princeton.edu/~draine/dust/dust.diel.html, cached in
    ./opacity_tables/draine/ (rho 2.24).

    Beyond the long-wavelength end of a table (800 um for c-p, 1000 um for
    c-gra, 500 um for pyr-mg70) log n and log k are continued linearly in
    log lambda, with the slope fitted over the last half decade of the table.
    Band 3 (3.2 mm) needs that extension for those three materials.

Grain models

    ``kappa_mie``       homogeneous spheres, full Mie theory, integrated over a
                        power-law size distribution n(a) ~ a^-q.
    ``kappa_small``     the small-particle (Rayleigh) limit, where absorption
                        per unit mass is independent of size, for three
                        shapes: spheres, a distribution of hollow spheres
                        (DHS, Min et al. 2005, vacuum fraction uniform in
                        [0, fmax]) and a continuous distribution of
                        ellipsoids (CDE, Bohren & Huffman 1983 eq. 12.41).
                        Valid where 2 pi a |m| / lambda << 1, which for an
                        a_max = 0.25 um population holds longward of ~10 um.

    Grain shape matters far more for carbon than for silicate.  Carbon has a
    large, conductor-like |m| in the far-infrared, and a sphere is the shape
    that absorbs least per unit mass in that regime; any departure from it
    raises the millimetre opacity.  The spread between the three shapes is
    reported rather than one of them chosen.
"""
import os

import numpy as np

TABLEDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "opacity_tables", "lnk")
LNK_URL = "https://raw.githubusercontent.com/cdominik/optool/master/lnk_data/%s"
DRAINE_DIR = os.path.join(os.path.dirname(TABLEDIR), "draine")
DRAINE_URL = "https://www.astro.princeton.edu/~draine/dust/diel/%s"

#: Draine (2003) graphite, one dielectric table per axis, and its density.
GRAPHITE = {"gra-par": "callindex.out_CpaD03_0.10",
            "gra-perp": "callindex.out_CpeD03_0.10"}
RHO_GRAPHITE = 2.24

#: key -> (file, label)
MATERIALS = {
    "c-z": ("c-z-Zubko1996.lnk", "amorphous C (Zubko+96)"),
    "c-p": ("c-p-Preibisch1993.lnk", "amorphous C (Preibisch+93)"),
    "c-gra": ("c-gra-Draine2003.lnk", "graphite (Draine 03)"),
    "c-org": ("c-org-Henning1996.lnk", "organics (Henning+96)"),
    "astrosil": ("astrosil-Draine2003.lnk", "astrosilicate (Draine 03)"),
    "pyr-mg70": ("pyr-mg70-Dorschner1995.lnk", "pyroxene Mg70 (Dorschner+95)"),
    "graphite": (None, "graphite (Draine 03, 1/3-2/3)"),
}

#: Fraction of a decade at the long-wavelength end of a table used to fit the
#: power-law continuation of n and k.
TAIL_DEX = 0.5


def read_lnk(key):
    """lambda (um), n, k and bulk density (g cm^-3) for one material."""
    path = _fetch(TABLEDIR, MATERIALS[key][0], LNK_URL)
    rows = [ln.split() for ln in open(path)
            if ln.strip() and not ln.lstrip().startswith("#")]
    rho = float(rows[0][1])
    d = np.array(rows[1:], dtype="float64")
    order = np.argsort(d[:, 0])
    return d[order, 0], d[order, 1], d[order, 2], rho


def _fetch(directory, fname, url):
    """Path to a cached data file, downloading it on first use."""
    path = os.path.join(directory, fname)
    if not os.path.exists(path):
        import requests
        os.makedirs(directory, exist_ok=True)
        r = requests.get(url % fname, timeout=60)
        r.raise_for_status()
        with open(path, "w") as fh:
            fh.write(r.text)
    return path


def read_draine(key):
    """lambda (um), n, k and density for one axis of Draine (2003) graphite.

    Columns: wave(um), eps_1 - 1, eps_2, Re(n) - 1, Im(n), after 5 header
    lines.
    """
    path = _fetch(DRAINE_DIR, GRAPHITE[key], DRAINE_URL)
    d = np.loadtxt(path, skiprows=5)
    order = np.argsort(d[:, 0])
    return (d[order, 0], d[order, 3] + 1.0, d[order, 4], RHO_GRAPHITE)


def refractive_index(key, lam_um):
    """Complex m = n + ik at ``lam_um``.

    Log-log interpolation inside the table.  Shortward of it n and k are held
    at their first values (irrelevant here); longward, a power law fitted over
    the last ``TAIL_DEX`` of the table.
    """
    lam, n, k, rho = read_draine(key) if key in GRAPHITE else read_lnk(key)
    x = np.log(np.atleast_1d(np.asarray(lam_um, dtype="float64")))
    ll = np.log(lam)
    out = []
    for col in (n, k):
        lc = np.log(col)
        val = np.interp(x, ll, lc)
        tail = ll > ll[-1] - TAIL_DEX * np.log(10.0)
        if tail.sum() >= 2:
            p = np.polyfit(ll[tail], lc[tail], 1)
            long = x > ll[-1]
            val[long] = np.polyval(p, x[long])
        out.append(np.exp(val))
    return out[0] + 1j * out[1], rho


def mie_q(m, x):
    """Absorption and extinction efficiencies of homogeneous spheres.

    Bohren & Huffman (1983) BHMIE, vectorised over ``x`` and ``m`` (equal
    shapes).  The logarithmic derivative D_n(mx) is built by downward
    recurrence, the Riccati-Bessel functions of x by upward recurrence, and
    every element stops at its own n_max = x + 4 x^(1/3) + 2.
    """
    m = np.atleast_1d(np.asarray(m, dtype="complex128"))
    x = np.atleast_1d(np.asarray(x, dtype="float64"))
    m = np.broadcast_to(m, x.shape).copy()
    nstop = (x + 4.0 * x ** (1.0 / 3.0) + 2.0).astype(int)
    nmax = int(nstop.max())
    mx = m * x
    nstart = int(max(nmax, np.abs(mx).max())) + 16
    dn = np.zeros((nmax + 1,) + x.shape, dtype="complex128")
    d = np.zeros(x.shape, dtype="complex128")
    for n in range(nstart, 0, -1):
        if n <= nmax:
            dn[n] = d
        d = n / mx - 1.0 / (d + n / mx)
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    xi1 = psi1 - 1j * chi1
    qext = np.zeros(x.shape)
    qsca = np.zeros(x.shape)
    with np.errstate(all="ignore"):
        for n in range(1, nmax + 1):
            live = n <= nstop
            psi = (2 * n - 1) * psi1 / x - psi0
            chi = (2 * n - 1) * chi1 / x - chi0
            xi = psi - 1j * chi
            ga = dn[n] / m + n / x
            gb = m * dn[n] + n / x
            an = (ga * psi - psi1) / (ga * xi - xi1)
            bn = (gb * psi - psi1) / (gb * xi - xi1)
            qext += np.where(live, (2 * n + 1) * (an + bn).real, 0.0)
            qsca += np.where(live, (2 * n + 1)
                             * (np.abs(an) ** 2 + np.abs(bn) ** 2), 0.0)
            psi0, psi1 = psi1, np.where(live, psi, psi1)
            chi0, chi1 = chi1, np.where(live, chi, chi1)
            xi1 = psi1 - 1j * chi1
    qext *= 2.0 / x ** 2
    qsca *= 2.0 / x ** 2
    return qext - qsca, qext


def kappa_mie(key, lam_um, amin=0.005, amax=0.25, q=3.5, nper_dex=40):
    """kappa_abs (cm^2 per g of dust) for Mie spheres, n(a) ~ a^-q.

    Sizes are log-spaced; the work is done in chunks of similar x so that
    every chunk runs to about its own number of Mie terms.
    """
    if key == "graphite":
        return (kappa_mie("gra-par", lam_um, amin, amax, q, nper_dex)
                + 2.0 * kappa_mie("gra-perp", lam_um, amin, amax, q,
                                  nper_dex)) / 3.0
    lam_um = np.atleast_1d(np.asarray(lam_um, dtype="float64"))
    m, rho = refractive_index(key, lam_um)
    nsize = max(int(np.log10(amax / amin) * nper_dex), 2)
    a = np.geomspace(amin, amax, nsize)                     # um
    w = a ** (1.0 - q)                                      # per d ln a
    aa, ll = np.meshgrid(a, lam_um)
    mm = np.broadcast_to(m[:, None], aa.shape)
    x = (2.0 * np.pi * aa / ll).ravel()
    qabs = np.empty(x.size)
    order = np.argsort(x)
    edges = [0]
    while edges[-1] < x.size:
        lo = edges[-1]
        xmax = x[order[lo]] * 2.0 + 1.0
        hi = int(np.searchsorted(x[order], xmax, side="right"))
        # keep the D_n array to a few x 1e6 elements
        nterm = xmax + 4.0 * xmax ** (1.0 / 3.0) + 2.0
        hi = min(hi, lo + max(int(4e6 / nterm), 1))
        edges.append(max(hi, lo + 1))
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = order[lo:hi]
        qabs[idx] = mie_q(mm.ravel()[idx], x[idx])[0]
    qabs = qabs.reshape(aa.shape)
    area = np.sum(w * np.pi * (a * 1e-4) ** 2 * qabs, axis=1)
    mass = np.sum(w * 4.0 / 3.0 * np.pi * (a * 1e-4) ** 3) * rho
    return area / mass


def kappa_small(key, lam_um, shape="sphere", fmax=0.8, nf=200):
    """kappa_abs (cm^2 per g of dust) in the small-particle limit.

    C_abs / V = k Im(alpha / V), k = 2 pi / lambda, per unit volume of solid
    material:

        sphere   3 (e - 1) / (e + 2)
        DHS      3 (e - 1)(2e + 1) / [(e + 2)(2e + 1) - 2 f (e - 1)^2]
                 averaged over the vacuum fraction f uniform in [0, fmax]
                 (Bohren & Huffman eq. 5.36 with a vacuum core)
        CDE      2 e / (e - 1) Log e
    """
    if key == "graphite":
        return (kappa_small("gra-par", lam_um, shape, fmax, nf)
                + 2.0 * kappa_small("gra-perp", lam_um, shape, fmax, nf)) / 3.0
    lam_um = np.atleast_1d(np.asarray(lam_um, dtype="float64"))
    m, rho = refractive_index(key, lam_um)
    eps = m ** 2
    k = 2.0 * np.pi / (lam_um * 1e-4)
    if shape == "sphere":
        pol = 3.0 * (eps - 1.0) / (eps + 2.0)
    elif shape == "dhs":
        f = np.linspace(0.0, fmax, nf)[:, None]
        pol = np.mean(3.0 * (eps - 1.0) * (2.0 * eps + 1.0)
                      / ((eps + 2.0) * (2.0 * eps + 1.0)
                         - 2.0 * f * (eps - 1.0) ** 2), axis=0)
    elif shape == "cde":
        pol = 2.0 * eps / (eps - 1.0) * np.log(eps)
    else:
        raise ValueError("shape must be sphere, dhs or cde, not %r" % shape)
    return k * pol.imag / rho


def _selftest():
    """Check the Mie code against published values and the Rayleigh limit."""
    # Bohren & Huffman (1983) Appendix A example: m = 1.55, a = 0.525 um,
    # lambda = 0.6328 um, Q_ext = Q_sca = 3.10543
    qabs, qext = mie_q(1.55 + 0j, 2.0 * np.pi * 0.525 / 0.6328)
    assert abs(qext[0] - 3.10543) < 1e-5, qext
    assert abs(qabs[0]) < 1e-8, qabs
    # small-particle limit, strongly absorbing (carbon-like) index
    for mval in (2.0 + 1.0j, 10.0 + 8.0j):
        x = 1e-4
        qabs, _ = mie_q(mval, x)
        eps = mval ** 2
        ray = 4.0 * x * ((eps - 1.0) / (eps + 2.0)).imag
        assert abs(qabs[0] / ray - 1.0) < 1e-3, (mval, qabs, ray)
    # geometric limit: Q_ext -> 2 for large absorbing spheres
    _, qext = mie_q(1.5 + 1.0j, 2000.0)
    assert abs(qext[0] - 2.0) < 0.02, qext
    return True


if __name__ == "__main__":
    _selftest()
    print("Mie self-test passed")
    lam = np.array([24.0, 70.0, 160.0, 467.0, 887.0, 1300.0, 3233.0])
    print("kappa_abs, cm^2 per g dust, a = 0.005-0.25 um MRN spheres")
    print("%-10s" % "lambda" + "".join("%10.0f" % v for v in lam))
    for key in MATERIALS:
        kap = kappa_mie(key, lam)
        print("%-10s" % key + "".join("%10.3g" % v for v in kap))

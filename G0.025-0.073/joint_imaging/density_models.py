#!/usr/bin/env python3
"""
Forward models of the MUBLO radial density structure: dust continuum and
CO / SO line emission from a spherically symmetric, radially expanding cloud.

The question is how much material sits inside the ~2000-3000 au shell the
data seem to show.  This module predicts, for a chosen density profile and
velocity field, what the 0.25" matched-beam images would show, so that
profiles can be compared with the observed radial profiles.

Density profiles   n_H2(r) shapes, all normalised to a total gas mass:
    uniform   filled sphere of radius R_OUT
    shell     top-hat between R_IN and R_OUT
    power     n ~ r^-p between an inner cutoff and R_OUT
Velocity fields    V(r), purely radial and outward:
    const     V = V_REF at all radii
    wind      V = V_REF (r / R_REF)^-a, a central wind whose speed falls
              outward (capped at V_MAX inside)
Temperature        T(r) = T0 (r / R_REF)^-q, gas and dust at the same T.

Dust:    formal transfer along rays with the Ossenkopf & Henning MRN-no-ice
         opacities used in dust_surface_density.py, gas-to-dust 100.
Lines:   level populations from a large-velocity-gradient (Sobolev) solution
         for the expanding flow, using LAMDA collision rates, then a formal
         ray trace in position-velocity space including dust absorption.
         ``lte=True`` replaces the populations by Boltzmann ones.  The
         continuum is subtracted by differencing runs with and without the
         line, so absorption against the dust is kept.

Constant abundances X(CO) and X(SO) relative to H2 are inputs.

Caveats (see also DENSITY_MODELS.md):
*   Spherical symmetry; the observed source is not exactly round.
*   The Sobolev populations assume the velocity gradient, not the local line
    width, sets the escape probability; where the gradient vanishes (constant
    V along the flow direction) the escape probability is angle averaged and
    that direction contributes little.
*   The radiation field in the statistical equilibrium is the CMB only; the
    dust continuum is not added to the excitation.
*   Distance 8.2 kpc, so 1" = 8200 au.
"""
import argparse
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

H = 6.62607015e-27
KB = 1.380649e-16
C = 2.99792458e10
MH = 1.6735575e-24
MSUN = 1.98847e33
AU = 1.495978707e13
TCMB = 2.725
MU_H2 = 2.8             # mass per H2 molecule in units of m_H (He included)
GAS_TO_DUST = 100.0
AU_PER_ARCSEC = 8200.0  # 8.2 kpc
LAMDA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lamda")
BEAM_FWHM = 0.25        # arcsec, the matched-cube common beam
R_REF = 2500.0          # au, where T0 and V_REF are quoted
R_OUT = 3000.0
R_MAX = 3300.0          # ray-tracing extent, au


# ---------------------------------------------------------------- physics
def planck(nu, T):
    """B_nu in cgs; ``nu`` in Hz."""
    x = np.minimum(H * nu / (KB * np.asarray(T, dtype=float)), 600.0)
    return 2 * H * nu ** 3 / C ** 2 / np.expm1(x)


def tb_rj(nu, inten):
    """Rayleigh-Jeans brightness temperature, the convention of the cubes."""
    return C ** 2 * inten / (2 * KB * nu ** 2)


# ---------------------------------------------------------------- model
@dataclass
class Model:
    """One density + velocity + temperature prescription."""
    density: str = "shell"        # uniform | shell | power
    r_in: float = 2000.0          # au; shell inner edge, or power-law cutoff
    r_out: float = R_OUT
    p: float = 2.0                # power-law index
    velocity: str = "const"       # const | wind
    v_ref: float = 60.0           # km/s at R_REF
    wind_a: float = 0.5           # V ~ r^-a
    v_max: float = 400.0
    t0: float = 30.0              # K at R_REF
    t_q: float = 0.0              # T ~ r^-q
    mass: float = 1.0             # Msun of gas, set by ``fit_mass``
    sigma_turb: float = 1.0       # km/s
    x_co: float = 1.0e-4
    x_13co: float = 4.0e-6
    x_so: float = 1.0e-8
    x_cs: float = 1.0e-8
    x_rcut: float = 0.0           # au; abundances are zero beyond this radius (0 = no cut)
    x_s: float = 0.0              # abundance ~ (r / R_REF)^-x_s
    opr: float = 3.0
    gtd: float = GAS_TO_DUST      # gas-to-dust mass ratio
    f_env: float = 0.0            # shell_env: mass fraction in the outer envelope
    p_env: float = 2.0            # shell_env: envelope power-law index
    r_env: float = 6000.0         # shell_env: envelope outer radius (au)
    name: str = ""

    def shape(self, r):
        r = np.asarray(r, dtype=float)
        if self.density == "uniform":
            return (r < self.r_out).astype(float)
        if self.density == "shell":
            return ((r >= self.r_in) & (r < self.r_out)).astype(float)
        if self.density == "power":
            s = np.where((r >= self.r_in) & (r < self.r_out), (np.maximum(r, 1.0) / R_REF) ** (-self.p), 0.0)
            return s
        if self.density == "shell_env":
            # thick shell [r_in, r_out) plus a power-law envelope [r_out, r_env), each of unit mass
            rr = np.arange(0.5, R_MAX, 1.0)
            sh = lambda x: ((x >= self.r_in) & (x < self.r_out)).astype(float)
            en = lambda x: np.where((x >= self.r_out) & (x < self.r_env), (np.maximum(x, 1.0) / R_REF) ** (-self.p_env), 0.0)
            i_sh = np.sum(4 * np.pi * rr ** 2 * sh(rr))
            i_en = np.sum(4 * np.pi * rr ** 2 * en(rr))
            return (1.0 - self.f_env) * sh(r) / i_sh + self.f_env * en(r) / max(i_en, 1e-30)
        raise ValueError(self.density)

    def _norm(self):
        rr = np.arange(0.5, R_MAX, 1.0)
        shell_mass_au3 = np.sum(4 * np.pi * rr ** 2 * self.shape(rr) * 1.0)   # au^3 per unit n
        return shell_mass_au3 * AU ** 3 * MU_H2 * MH / MSUN                  # Msun per cm^-3

    def n_h2(self, r):
        """H2 number density (cm^-3) at radius r (au)."""
        return self.mass / self._norm() * self.shape(r)

    def vel(self, r):
        """Outward speed (km/s)."""
        r = np.asarray(r, dtype=float)
        if self.velocity == "const":
            return np.full_like(r, self.v_ref)
        if self.velocity == "wind":
            return np.minimum(self.v_ref * (np.maximum(r, 1.0) / R_REF) ** (-self.wind_a), self.v_max)
        raise ValueError(self.velocity)

    def xfac(self, r):
        """Radial modulation of the molecular abundances (1 for uniform abundances)."""
        r = np.asarray(r, dtype=float)
        f = (np.maximum(r, 1.0) / R_REF) ** (-self.x_s)
        if self.x_rcut > 0:
            f = f * (r < self.x_rcut)
        return f

    def temp(self, r):
        r = np.asarray(r, dtype=float)
        return np.clip(self.t0 * (np.maximum(r, 1.0) / R_REF) ** (-self.t_q), 3.0, 1000.0)

    def label(self):
        d = {"uniform": "uniform sphere", "shell": "shell %d-%d au" % (self.r_in, self.r_out),
             "power": "r$^{-%g}$ %d-%d au" % (self.p, self.r_in, self.r_out),
             "shell_env": "shell %d-%d au + %d%% r$^{-%g}$ envelope" % (self.r_in, self.r_out, 100 * self.f_env, self.p_env)}[self.density]
        v = {"const": "V=%g" % self.v_ref, "wind": "V$\\propto r^{-%g}$" % self.wind_a}[self.velocity]
        return "%s, %s" % (d, v)


# ---------------------------------------------------------------- dust
_KAPPA = {}


def kappa(freq_hz, table="mrn6"):
    """Dust opacity cm^2 per g of dust, from the Ossenkopf & Henning table."""
    if table not in _KAPPA:
        import dust_surface_density as dsd
        _KAPPA[table] = dsd.kappa_of(table)
    return float(_KAPPA[table](freq_hz))


def ray_grid(dz=5.0, dp=10.0, pmax=None):
    pmax = R_MAX if pmax is None else pmax
    z = np.arange(-R_MAX, R_MAX, dz) + dz / 2
    p = np.arange(0.0, pmax, dp) + dp / 2
    return p, z


def dust_rays(model, freq_hz, p=None, z=None, table="mrn6"):
    """Dust-only intensity (cgs) vs impact parameter p (au), CMB-subtracted."""
    if p is None:
        p, z = ray_grid()
    dz = z[1] - z[0]
    kap = kappa(freq_hz, table)
    inten = np.full(p.shape, planck(freq_hz, TCMB))
    for zk in z[::-1]:                       # from the back to the observer
        r = np.hypot(p, zk)
        rho_d = model.n_h2(r) * MU_H2 * MH / model.gtd
        dtau = kap * rho_d * dz * AU
        s = planck(freq_hz, model.temp(r))
        e = np.exp(-dtau)
        inten = inten * e + s * (1 - e)
    return p, inten - planck(freq_hz, TCMB)


# ---------------------------------------------------------------- LAMDA
class Lamda:
    """A LAMDA molecular data file truncated to ``nlev`` levels."""

    def __init__(self, fname, nlev):
        path = os.path.join(LAMDA_DIR, fname)
        if not os.path.exists(path):
            import requests
            os.makedirs(LAMDA_DIR, exist_ok=True)
            r = requests.get("https://home.strw.leidenuniv.nl/~moldata/datafiles/" + fname, timeout=60)
            r.raise_for_status()
            with open(path, "w") as fh:
                fh.write(r.text)
        lines = [l.rstrip("\n") for l in open(path)]
        idx = [0]

        def nxt():
            while lines[idx[0]].startswith("!"):
                idx[0] += 1
            out = lines[idx[0]]
            idx[0] += 1
            return out

        self.name = nxt().split()[0]
        self.weight = float(nxt().split()[0])
        nl = int(nxt().split()[0])
        rows = [nxt().split() for _ in range(nl)]
        self.E = np.array([float(r[1]) for r in rows])[:nlev]        # cm^-1
        self.g = np.array([float(r[2]) for r in rows])[:nlev]
        self.nlev = len(self.E)
        nt = int(nxt().split()[0])
        rad = [nxt().split() for _ in range(nt)]
        rad = [r for r in rad if int(r[1]) <= nlev and int(r[2]) <= nlev]
        self.up = np.array([int(r[1]) - 1 for r in rad])
        self.lo = np.array([int(r[2]) - 1 for r in rad])
        self.A = np.array([float(r[3]) for r in rad])
        self.nu = np.array([float(r[4]) for r in rad]) * 1e9
        npart = int(nxt().split()[0])
        self.partners = {}
        for _ in range(npart):
            pname = nxt().split()
            key = pname[1].lower() if len(pname) > 1 else "h2"
            nct = int(nxt().split()[0])
            ntemp = int(nxt().split()[0])
            temps = np.array(nxt().split(), dtype=float)
            crows = [nxt().split() for _ in range(nct)]
            crows = [r for r in crows if int(r[1]) <= nlev and int(r[2]) <= nlev]
            cu = np.array([int(r[1]) - 1 for r in crows])
            cl = np.array([int(r[2]) - 1 for r in crows])
            rates = np.array([[float(x) for x in r[3:3 + ntemp]] for r in crows])
            self.partners[key] = (temps, cu, cl, rates)

    def find(self, freq_ghz, tol=0.05):
        k = int(np.argmin(np.abs(self.nu - freq_ghz * 1e9)))
        if abs(self.nu[k] - freq_ghz * 1e9) > tol * 1e9:
            raise ValueError("no transition near %.3f GHz" % freq_ghz)
        return k

    def lte(self, T):
        T = np.atleast_1d(T)
        w = self.g[None, :] * np.exp(-self.E[None, :] * 1.4387769 / T[:, None])
        return w / w.sum(1, keepdims=True)

    def collision_rates(self, T, n_h2, opr):
        """Collisional rate matrices C[z, i, j] (s^-1, i -> j)."""
        nz = len(T)
        Cm = np.zeros((nz, self.nlev, self.nlev))
        fo = opr / (1 + opr)
        for key, (temps, cu, cl, rates) in self.partners.items():
            if key.endswith("oh2") or "ortho" in key:
                frac = fo
            elif key.endswith("ph2") or "para" in key:
                frac = 1 - fo
            else:
                frac = 1.0
            dens = n_h2 * frac
            for k in range(len(cu)):
                kd = np.interp(T, temps, rates[k])               # u -> l
                dE = (self.E[cu[k]] - self.E[cl[k]]) * 1.4387769
                ku = kd * self.g[cu[k]] / self.g[cl[k]] * np.exp(-dE / T)
                Cm[:, cu[k], cl[k]] += dens * kd
                Cm[:, cl[k], cu[k]] += dens * ku
        return Cm


_LAMDA = {}


def lamda(name):
    spec = {"co": ("co.dat", 21), "13co": ("13co.dat", 21), "so": ("so@lique.dat", 40),
            "cs": ("cs.dat", 25)}[name]
    if name not in _LAMDA:
        _LAMDA[name] = Lamda(*spec)
    return _LAMDA[name]


def lvg_populations(mol, T, n_h2, n_mol, V, dVdr, r, sigma_turb, opr=3.0, lte=False,
                    maxit=200, tol=1e-4, jext=None):
    """Fractional level populations per zone in the Sobolev approximation.

    ``V`` km/s, ``dVdr`` km/s per au, ``r`` au, all on the zone grid.  ``jext``
    (nz, ntransitions) is an extra mean intensity (cgs) added to the CMB, e.g.
    the dust radiation field.
    """
    if lte:
        return mol.lte(T)
    nz = len(T)
    Cm = mol.collision_rates(T, n_h2, opr)
    mu, wmu = np.polynomial.legendre.leggauss(16)
    mu = 0.5 * (mu + 1)
    wmu = 0.5 * wmu
    # velocity gradient along a ray at angle mu to the radial direction, cm/s per cm
    g = (mu[None, :] ** 2 * dVdr[:, None] + (1 - mu[None, :] ** 2) * (V / np.maximum(r, 1.0))[:, None])
    g = np.abs(g) * 1e5 / AU + 1e-30
    # statistical equilibrium needs a floor so interior zones with r~0 stay finite
    pop = mol.lte(T)
    nup, nlo, gu, gl = mol.up, mol.lo, mol.g[mol.up], mol.g[mol.lo]
    Bul = C ** 2 * mol.A / (2 * H * mol.nu ** 3)
    Blu = Bul * gu / gl
    Jbg = np.broadcast_to(planck(mol.nu, TCMB), (nz, len(mol.nu))).copy()
    if jext is not None:
        Jbg = Jbg + jext
    tau_pref = mol.A * C ** 3 / (8 * np.pi * mol.nu ** 3)
    for it in range(maxit):
        xl, xu = pop[:, nlo], pop[:, nup]
        tau0 = tau_pref[None, :] * n_mol[:, None] * (xl * gu / gl - xu)         # (nz, nt) per (cm/s/cm)
        tau = tau0[:, :, None] / g[:, None, :]
        small = np.abs(tau) < 1e-6
        beta_mu = np.where(small, 1 - tau / 2, -np.expm1(-np.clip(tau, -50, 700)) / np.where(small, 1, tau))
        beta = (beta_mu * wmu[None, None, :]).sum(-1)
        Rm = Cm + 1e-25            # tiny all-to-all floor keeps cold, low-density zones nonsingular
        rate_ul = beta * (mol.A[None, :] + Bul[None, :] * Jbg)
        rate_lu = beta * Blu[None, :] * Jbg
        Rm[:, nup, nlo] += rate_ul
        Rm[:, nlo, nup] += rate_lu
        A = np.transpose(Rm, (0, 2, 1)).copy()            # A[z, i, j] = rate j -> i
        A[:, np.arange(mol.nlev), np.arange(mol.nlev)] = -Rm.sum(2)
        A[:, 0, :] = 1.0
        b = np.zeros((nz, mol.nlev))
        b[:, 0] = 1.0
        try:
            new = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:       # a zone with an exactly singular rate matrix (extreme tau): least squares
            new = np.stack([np.linalg.lstsq(A[i], b[i], rcond=None)[0] for i in range(nz)])
        new = np.clip(new, 1e-60, None)
        new /= new.sum(1, keepdims=True)
        err = np.max(np.abs(new - pop) / np.maximum(pop, 1e-12))
        pop = 0.5 * pop + 0.5 * new if it < 50 else 0.8 * pop + 0.2 * new
        pop /= pop.sum(1, keepdims=True)
        if err < tol:
            break
    return pop


# ---------------------------------------------------------------- lines
def line_cube(model, species, freq_ghz, table="mrn6", lte=False, vmax=250.0, dv=2.5,
              p=None, z=None, n_zone_step=10.0):
    """Continuum-subtracted brightness temperature (K) vs (p, v) before beam smoothing.

    ``species`` is "co", "13co" or "so".  Returns p (au), v (km/s), Tb (np, nv),
    and the dust-only intensity (cgs) per ray.
    """
    mol = lamda(species)
    k = mol.find(freq_ghz)
    nu = mol.nu[k]
    if p is None:
        p, z = ray_grid()
    dz = z[1] - z[0]
    v = np.arange(-vmax, vmax + dv / 2, dv)
    # populations on a 1-D zone grid
    rz = np.arange(n_zone_step / 2, R_MAX + n_zone_step, n_zone_step)
    nh2 = model.n_h2(rz)
    x = {"co": model.x_co, "13co": model.x_13co, "so": model.x_so, "cs": model.x_cs}[species]
    xz = x * model.xfac(rz)
    ok = (nh2 > 0) & (xz > 1e-30)
    Tz = model.temp(rz)
    Vz = model.vel(rz)
    dVdr = np.gradient(Vz, rz)
    pop_all = np.tile(mol.lte(np.array([30.0])), (len(rz), 1))
    pop_all[ok] = lvg_populations(mol, Tz[ok], nh2[ok], nh2[ok] * xz[ok], Vz[ok], dVdr[ok], rz[ok],
                                  model.sigma_turb, model.opr, lte)
    xu = pop_all[:, mol.up[k]]
    xl = pop_all[:, mol.lo[k]]
    gu, gl = mol.g[mol.up[k]], mol.g[mol.lo[k]]
    A = mol.A[k]
    kap = kappa(nu, table)
    sig_kms = np.sqrt(KB * Tz / (mol.weight * MH) / 1e10 + model.sigma_turb ** 2)
    i_bg = planck(nu, TCMB)
    I_line = np.full((len(p), len(v)), i_bg)
    I_cont = np.full(len(p), i_bg)
    for zk in z[::-1]:
        r = np.hypot(p, zk)
        mu = zk / np.maximum(r, 1e-9)
        n = model.n_h2(r)
        T = model.temp(r)
        a_d = kap * n * MU_H2 * MH / model.gtd                       # cm^2/cm^3 = 1/cm
        bd = planck(nu, T)
        dtd = a_d * dz * AU
        e = np.exp(-dtd)
        I_cont = I_cont * e + bd * (1 - e)
        act = n > 0
        if not act.any():
            I_line = I_line * np.exp(-dtd)[:, None] + (bd * (1 - np.exp(-dtd)))[:, None]
            continue
        nmol = n * x * model.xfac(r)
        xl_r = np.interp(r, rz, xl)
        xu_r = np.interp(r, rz, xu)
        sig = np.interp(r, rz, sig_kms)
        vlos = model.vel(r) * mu
        phi = np.exp(-0.5 * ((v[None, :] - vlos[:, None]) / sig[:, None]) ** 2) / (np.sqrt(2 * np.pi) * sig[:, None] * 1e5)
        # alpha (1/cm): C^2/(8 pi nu^2) * (C/nu) * A * (n_l g_u/g_l - n_u) * phi_v
        pre = C ** 3 / (8 * np.pi * nu ** 3) * A
        a_l = pre * (nmol * (xl_r * gu / gl - xu_r))[:, None] * phi
        # j_nu = h nu / 4 pi n_u A phi_nu, with phi_nu = phi_v c / nu
        j_l = H * nu / (4 * np.pi) * (nmol * xu_r)[:, None] * A * phi * (C / nu)
        a_tot = a_l + a_d[:, None]
        s_tot = (j_l + (a_d * bd)[:, None]) / np.maximum(a_tot, 1e-300)
        dtau = a_tot * dz * AU
        e2 = np.exp(-dtau)
        I_line = I_line * e2 + s_tot * (1 - e2)
    tb = tb_rj(nu, I_line - I_cont[:, None])
    return p, v, tb, nu


# ---------------------------------------------------------------- imaging
def to_image(p_au, prof, pix=0.01, half=1.2):
    """Axisymmetric profile -> 2-D image (arcsec grid); prof can be (np,) or (np, nv)."""
    ax = np.arange(-half, half + pix / 2, pix)
    xx, yy = np.meshgrid(ax, ax)
    rr = np.hypot(xx, yy) * AU_PER_ARCSEC
    prof = np.asarray(prof)
    if prof.ndim == 1:
        return np.interp(rr, p_au, prof, right=0.0)
    out = np.empty((prof.shape[1],) + rr.shape)
    for k in range(prof.shape[1]):
        out[k] = np.interp(rr, p_au, prof[:, k], right=0.0)
    return out


def beam_smooth(img, pix=0.01, fwhm=BEAM_FWHM):
    """Gaussian beam smoothing; ``fwhm`` is a scalar or (bmaj, bmin) in arcsec.

    The orientation of an elliptical beam is irrelevant for the azimuthal
    profile of an axisymmetric image, so the axes are left along x and y.
    """
    fw = np.broadcast_to(np.asarray(fwhm, dtype=float), (2,))
    sig = fw / 2.3548 / pix
    if img.ndim == 2:
        return gaussian_filter(img, (sig[1], sig[0]), mode="constant")
    return np.array([gaussian_filter(i, (sig[1], sig[0]), mode="constant") for i in img])


def radial_profile(img, edges_arcsec, pix=0.01, half=1.2):
    ax = np.arange(-half, half + pix / 2, pix)
    xx, yy = np.meshgrid(ax, ax)
    rr = np.hypot(xx, yy)
    return np.array([img[(rr >= lo) & (rr < hi)].mean() for lo, hi in zip(edges_arcsec[:-1], edges_arcsec[1:])])


OMEGA_BEAM = 1.1331 * (BEAM_FWHM / 206265.0) ** 2


def dust_image(model, freq_hz, table="mrn6", beam=None, pix=0.01, half=1.2, dz=5.0):
    """Beam-convolved dust image in Jy/beam; ``beam`` = (bmaj, bmin) arcsec, default the matched 0.25" beam."""
    p, z = ray_grid(dz=dz)
    p, I = dust_rays(model, freq_hz, p=p, z=z, table=table)
    img = to_image(p, I, pix=pix, half=half)
    bm = BEAM_FWHM if beam is None else beam
    omega = 1.1331 * np.prod(np.broadcast_to(np.asarray(bm, dtype=float), (2,))) / 206265.0 ** 2
    return beam_smooth(img, pix=pix, fwhm=bm) * 1e23 * omega


def fit_mass(model, freq_hz, target_jy_beam, table="mrn6"):
    """Gas mass (Msun) giving the observed central flux density, in Jy/beam."""
    def f(lm):
        m = replace(model, mass=10 ** lm)
        im = dust_image(m, freq_hz, table)
        return np.log(im[im.shape[0] // 2, im.shape[1] // 2] / target_jy_beam)
    lo, hi = -5.0, 4.0
    if f(lo) > 0:
        return 10 ** lo
    if f(hi) < 0:
        return np.nan
    return 10 ** brentq(f, lo, hi, xtol=1e-3)


def line_moment0(model, species, freq_ghz, lte=False, vwin=220.0, **kw):
    """Beam-convolved moment-0 image (K km/s), channel cube, and v axis."""
    p, v, tb, nu = line_cube(model, species, freq_ghz, lte=lte, **kw)
    cube = beam_smooth(to_image(p, tb))
    dv = v[1] - v[0]
    sel = np.abs(v) <= vwin
    mom0 = cube[sel].sum(0) * dv
    n = cube.shape[1] // 2
    return mom0, cube[:, n, n], v


def selftest():
    """Thin-dust flux and LVG -> LTE limit."""
    m = Model(density="uniform", mass=1e-3, t0=50.0, velocity="const", v_ref=0.0)
    nu = 337e9
    p, I = dust_rays(m, nu)
    dist = AU_PER_ARCSEC * 206265.0 * AU
    flux_model = np.sum(2 * np.pi * p * (I) * 10.0) * AU ** 2 * 1e23 / dist ** 2
    mdust = m.mass / GAS_TO_DUST * MSUN
    flux_thin = kappa(nu) * mdust * (planck(nu, 50.0) - planck(nu, TCMB)) / dist ** 2 * 1e23
    print("dust flux: ray trace %.4e Jy, analytic thin %.4e Jy, ratio %.4f" % (flux_model, flux_thin, flux_model / flux_thin))
    mol = lamda("co")
    T = np.array([30.0, 30.0])
    pop = lvg_populations(mol, T, np.array([1e12, 1e12]), np.array([1e8, 1e8]), np.array([0.0, 0.0]),
                          np.array([0.0, 0.0]), np.array([100.0, 100.0]), 1.0, 3.0)
    lte = mol.lte(T)
    print("LVG vs LTE populations at n=1e12: max |dx|/x over levels 0-5 = %.2e" %
          np.max(np.abs(pop[0, :6] - lte[0, :6]) / lte[0, :6]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()

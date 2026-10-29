"""
Could the MUBLO, as a ~100-200 yr old Type Iax remnant, supply the Galactic
Center 511 keV point source or the X-ray flare seen in reflection by IXPE?

Order-of-magnitude bookkeeping for the Discussion of Paper II.  Nothing here
is fitted; every input is a literature number, listed below with its source,
and the script only propagates them.

Positrons.  At an age of 100-200 yr the only positron emitter left from a
thermonuclear explosion is 44Ti -> 44Sc -> 44Ca (56Co and 22Na have decayed,
26Al is negligible).  The positron rate per solar mass of ejected 44Ti is
    R(t) = f_beta+ (M_sun / 44 m_u) / tau exp(-t / tau),
and the line flux at distance d per line of branching ratio b is
    F = b (M / 44 m_u) / tau exp(-t / tau) / (4 pi d^2).
A 511 keV photon rate L_511 corresponds to a positron rate L_511 / (2 - 1.5 f_Ps)
for a positronium fraction f_Ps.  Comparing an injection rate with an
annihilation rate assumes the positrons slow down and annihilate within the
source age.

Echo geometry.  For Thomson scattering the degree of polarization fixes the
scattering angle, P = sin^2 theta / (1 + cos^2 theta), and the light-travel
delay of a cloud at projected distance R from the source is
    t = (R / c) tan(theta / 2),
with theta > 90 deg (cloud behind the source) giving the long delay.  The
polarization vector is perpendicular to the projected source-cloud line.  The
source fluence the echo requires scales as the square of the true
source-cloud distance R / sin(theta).

Usage:
    python iax_positrons_ixpe.py
"""
import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord

DIST = 8.2 * u.kpc

# --- 44Ti chain -----------------------------------------------------------
TI44_HALFLIFE = 58.9 * u.yr            # Ahmad et al. 2006
SC44_BETAPLUS = 0.943                  # 44Sc beta+ branch (NNDC)
TI44_LINES = {"67.9 keV": 0.930, "78.3 keV": 0.964, "1157 keV": 0.999}
LINE78 = TI44_LINES["78.3 keV"]
AGES = [100, 200] * u.yr

# --- yields of ejected 44Ti [Msun] ---------------------------------------
# Fink+2014 Table B2 (ejecta, 14 models N1def..N1600Cdef).  Their Table B4
# puts a further 7.5e-9 - 2.9e-7 Msun of 44Ti in the bound remnants.
YIELDS = {
    "Iax deflagration ejecta (Fink+2014)": (1.97e-7, 2.57e-6),
    "1991bg-like He detonation (Crocker+2017, per event)": (0.013, 0.03),
}
# Crocker+2017: SN1991bg-like rate in the nuclear bulge, per century
NB_91BG_RATE = (4.7e-3, 2.3e-3)

# --- 511 keV --------------------------------------------------------------
GCS_L511 = 6.0e41 / u.s                # Siegert+2016, (6.0 +- 1.5)e41 ph/s
GCS_FPS = 0.94                         # Siegert+2016, +- 0.19
GALACTIC_EPLUS = 5e43 / u.s            # Siegert+2016: (3.5-6)e43 e+/s
CASA_TI44_FLUX = 4.2e-5                # ph/cm2/s, 44Sc lines, Weinberger+2020
G19_TI44_LIMIT = 1.0e-5                # ph/cm2/s, SPI 2 sigma at G1.9+0.3

# --- positions (ICRS) -----------------------------------------------------
MUBLO = SkyCoord(266.4905821, -28.9529931, unit="deg")
SGRASTAR = SkyCoord("17h45m40.0409s", "-29d00m28.118s")   # Reid & Brunthaler 2004
ARCHES = SkyCoord(266.460, -28.822, unit="deg")           # Khabibullin+2025 A.1
G19 = SkyCoord(l=1.87, b=0.32, unit="deg", frame="galactic")
REGIONS = {
    # name: (center, PD, ePD, PA_pol, ePA_pol); Khabibullin+2025 Table A.1
    # and Sect. 5.  Sgr A (re) after subtracting the large region:
    # PD 0.44 +- 0.18, PA 35 +- 12 deg.
    "Sgr A (r=270\")": (SkyCoord(266.566, -28.891, unit="deg"),
                        0.37, 0.09, -43.0, 7.0),
    "Sgr A (re) (r=60\")": (SkyCoord(266.550, -28.891, unit="deg"),
                            0.23, 0.13, 30.0, 16.0),
}
MARIN_PD, MARIN_EPD, MARIN_R = 0.31, 0.11, 25.0 * u.pc   # Marin+2023
MARIN_DSC = 36 * u.pc                  # Marin+2023 Methods, for "few 1e47 erg"


def ti44_rate(mass, age):
    """Decays per second of `mass` [Msun] of 44Ti at `age`."""
    tau = TI44_HALFLIFE / np.log(2)
    natoms = (mass * u.Msun / (44 * const.u)).decompose()
    return (natoms / tau * np.exp(-(age / tau).decompose())).to(1 / u.s)


def line_flux(mass, age, branching=LINE78):
    return (branching * ti44_rate(mass, age)
            / (4 * np.pi * DIST ** 2)).to(1 / u.cm ** 2 / u.s).value


def eplus_from_511(l511, fps):
    return l511 / (2.0 - 1.5 * fps)


def scattering_angles(pd):
    """The two Thomson scattering angles [deg] that give polarization pd."""
    mu = np.sqrt((1.0 - pd) / (1.0 + pd))
    return np.degrees(np.arccos(mu)), np.degrees(np.arccos(-mu))


def projected(c1, c2):
    return (c1.separation(c2).to(u.rad).value * DIST).to(u.pc)


def pol_angle(source, cloud):
    """Polarization angle [deg, -90..90] predicted for light from `source`."""
    pa = source.position_angle(cloud).to(u.deg).value + 90.0
    return (pa + 90.0) % 180.0 - 90.0


def delay(r, theta_deg):
    return (r / const.c * np.tan(np.radians(theta_deg) / 2)).to(u.yr)


def positrons():
    print("== 44Ti positrons, d = %s" % DIST)
    tau = (TI44_HALFLIFE / np.log(2)).to(u.yr)
    print("tau(44Ti) = %.1f yr" % tau.value)
    for age in AGES:
        rate = SC44_BETAPLUS * ti44_rate(1.0, age)
        print("  t = %s: %.2e e+/s per Msun of 44Ti; 78 keV line %.3f"
              " ph/cm2/s per Msun" % (age, rate.value, line_flux(1.0, age)))
    gcs = [eplus_from_511(GCS_L511, f) for f in (0.0, GCS_FPS, 1.0)]
    print("GCS e+ rate: %.1e (f_Ps=0), %.1e (f_Ps=%.2f), %.1e (f_Ps=1) e+/s"
          % (gcs[0].value, gcs[1].value, GCS_FPS, gcs[2].value))
    iax_max = YIELDS["Iax deflagration ejecta (Fink+2014)"][1]
    for age in AGES:
        per = SC44_BETAPLUS * ti44_rate(1.0, age)
        need = [(g / per).decompose().value for g in (gcs[0], gcs[2])]
        print("  44Ti needed for the GCS at %s: %.1e (f_Ps=0) - %.1e (f_Ps=1)"
              " Msun = %.0f - %.0f x the Iax maximum; 78 keV line"
              " %.1e - %.1e ph/cm2/s = %.1f - %.1f x Cas A"
              % (age, need[0], need[1], need[0] / iax_max, need[1] / iax_max,
                 line_flux(need[0], age), line_flux(need[1], age),
                 line_flux(need[0], age) / CASA_TI44_FLUX,
                 line_flux(need[1], age) / CASA_TI44_FLUX))
    for age in AGES:
        print("%s:" % age)
        for name, (lo, hi) in YIELDS.items():
            rates = [SC44_BETAPLUS * ti44_rate(m, age) for m in (lo, hi)]
            print("  %s" % name)
            print("    e+ rate %.1e - %.1e e+/s"
                  % (rates[0].value, rates[1].value))
            print("    = %.1e - %.1e of the GCS (f_Ps=1), %.1e - %.1e"
                  " (f_Ps=0); %.1e - %.1e of the Galactic rate"
                  % ((rates[0] / gcs[2]).value, (rates[1] / gcs[2]).value,
                     (rates[0] / gcs[0]).value, (rates[1] / gcs[0]).value,
                     (rates[0] / GALACTIC_EPLUS).value,
                     (rates[1] / GALACTIC_EPLUS).value))
            print("    78 keV line %.1e - %.1e ph/cm2/s (Cas A %.1e)"
                  % (line_flux(lo, age), line_flux(hi, age), CASA_TI44_FLUX))
    print("G1.9+0.3 is %.2f deg from the MUBLO (SPI 2 sigma limit %.1e"
          " ph/cm2/s there)" % (MUBLO.separation(G19).deg, G19_TI44_LIMIT))
    for age in AGES:
        mlim = G19_TI44_LIMIT / line_flux(1.0, age)
        elim = SC44_BETAPLUS * ti44_rate(mlim, age)
        print("  a 78 keV limit of %.1e at the MUBLO would mean 44Ti < %.1e"
              " Msun at %s, e+ < %.1e /s = %.2f (f_Ps=0) - %.2f (f_Ps=1)"
              " of the GCS"
              % (G19_TI44_LIMIT, mlim, age, elim.value,
                 (elim / gcs[0]).value, (elim / gcs[2]).value))
    rate, erate = NB_91BG_RATE
    for age in AGES:
        prob = [1 - np.exp(-r / 100 * age.value)
                for r in (rate - erate, rate, rate + erate)]
        print("P(>=1 SN1991bg-like event in the nuclear bulge in the last %s)"
              " = %.3f (%.3f - %.3f)" % (age, prob[1], prob[0], prob[2]))


def echo():
    print("\n== IXPE echo geometry")
    print("MUBLO - Sgr A*: %.2f arcmin = %.1f pc, PA %.1f deg"
          % (MUBLO.separation(SGRASTAR).arcmin,
             projected(MUBLO, SGRASTAR).value,
             SGRASTAR.position_angle(MUBLO).deg))
    for name, (cen, pd, epd, papol, epapol) in REGIONS.items():
        print("%s (PA_pol observed %+.0f +- %.0f deg)" % (name, papol, epapol))
        for sname, src in (("Sgr A*", SGRASTAR), ("MUBLO", MUBLO),
                           ("Arches", ARCHES)):
            pred = pol_angle(src, cen)
            diff = (papol - pred + 90.0) % 180.0 - 90.0
            print("  from %-7s R = %5.1f pc, direction seen from region"
                  " %.1f deg, predicted PA_pol %+.1f deg (obs - pred %+.0f deg"
                  " = %.1f sigma)"
                  % (sname, projected(src, cen).value,
                     cen.position_angle(src).deg, pred, diff,
                     abs(diff) / epapol))
        for p in (pd - epd, pd, pd + epd):
            th = scattering_angles(p)
            out = []
            for sname, src in (("Sgr A*", SGRASTAR), ("MUBLO", MUBLO)):
                r = projected(src, cen)
                out.append("%s %.0f / %.0f yr, D_sc %.1f pc"
                           % (sname, delay(r, th[0]).value,
                              delay(r, th[1]).value,
                              (r / np.sin(np.radians(th[1]))).value))
            print("  PD %.2f: theta %.0f / %.0f deg; %s" % (p, th[0], th[1],
                                                            "; ".join(out)))
        th = scattering_angles(pd)[1]
        ratio = (projected(MUBLO, cen) / projected(SGRASTAR, cen)) ** 2
        dsc = projected(MUBLO, cen) / np.sin(np.radians(th))
        print("  fluence needed from the MUBLO / from Sgr A*: %.2f"
              " (same theta %.0f deg); MUBLO D_sc / Marin D_sc = %.2f,"
              " squared %.2f" % (ratio, th, (dsc / MARIN_DSC).decompose(),
                                 ((dsc / MARIN_DSC) ** 2).decompose()))
    th = scattering_angles(MARIN_PD)
    print("Marin+2023: PD %.2f -> theta %.0f / %.0f deg, delay %.0f / %.0f yr"
          " at R = %s"
          % (MARIN_PD, th[0], th[1], delay(MARIN_R, th[0]).value,
             delay(MARIN_R, th[1]).value, MARIN_R))


if __name__ == "__main__":
    positrons()
    echo()

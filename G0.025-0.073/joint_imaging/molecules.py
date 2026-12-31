"""
Molecular data and LTE radiative transfer for the MUBLO line analysis.

Line parameters come from CDMS/JPL through Splatalogue and partition functions
from the CDMS species table, so every species is on one system.  Values are
recorded here rather than queried at run time: they are static reference data,
and hard-coding them keeps the analysis reproducible without a network call.

Where a transition has hyperfine structure that the ~350 km/s MUBLO line width
cannot resolve, the total (hyperfine-summed) entry is used, which is what the
CDMS partition function assumes.  HCN 1-0 is the case that matters: its g_u = 9
includes the factor of three from nitrogen hyperfine structure, and the CDMS
partition function carries the same factor.
"""
import numpy as np
from astropy import constants as const

# CDMS log10(Q) at the standard grid, by species, with the CDMS tag recorded.
PARTITION_TEMPS = np.array([2.725, 5.0, 9.375, 18.75, 37.5, 75.0, 150.0,
                            225.0, 300.0])
PARTITION = {
    # species: (cdms tag, log10 Q at PARTITION_TEMPS)
    "CS":     ("44501", [0.429, 0.663, 0.920, 1.212, 1.508, 1.807, 2.107, 2.283, 2.409]),
    "SO":     ("48501", [0.606, 0.870, 1.202, 1.590, 1.956, 2.296, 2.618, 2.801, 2.929]),
    "SO2":    ("64502", [0.731, 1.116, 1.519, 1.968, 2.418, 2.869, 3.323, 3.600, 3.807]),
    "OCS":    ("60503", [1.030, 1.290, 1.511, 1.810, 2.110, 2.410, 2.711, 2.887, 3.012]),
    "HCN":    ("27501", [0.702, 0.911, 1.155, 1.439, 1.732, 2.029, 2.329, 2.512, 2.657]),
    "HN13C":  ("28515", [0.230, 0.440, 0.684, 0.969, 1.262, 1.559, 1.858, 2.034, 2.158]),
    "H13CO+": ("30504", [0.231, 0.442, 0.686, 0.971, 1.264, 1.561, 1.860, 2.035, 2.160]),
    "HNCO":   ("43511", [0.741, 0.992, 1.266, 1.632, 2.069, 2.521, 2.975, 3.241, 3.431]),
    "H2CS":   ("46509", [0.578, 0.942, 1.440, 1.960, 2.424, 2.875, 3.326, 3.590, 3.778]),
    "H2CO":   ("30501", [0.305, 0.652, 1.140, 1.650, 2.109, 2.558, 3.009, 3.272, 3.460]),
    "CH3OH":  ("32504", [1.075, 1.427, 1.893, 2.439, 2.964, 3.466, 3.989, 4.322, 4.569]),
    "HC3N":   ("51501", [1.108, 1.366, 1.636, 1.936, 2.236, 2.536, 2.837, 3.013, 3.138]),
    "SiO":    ("44505", [0.474, 0.712, 0.970, 1.263, 1.560, 1.859, 2.159, 2.335, 2.461]),
    "34SO":   ("50501", [0.611, 0.875, 1.208, 1.597, 1.964, 2.304, 2.626, 2.809, 2.938]),
    "CCH":    ("25501", [0.831, 1.041, 1.285, 1.570, 1.863, 2.160, 2.484, 2.716, 2.911]),
    "HCS+":   ("45506", [0.400, 0.680, 0.978, 1.271, 1.568, 1.867, 2.167, 2.343, 2.468]),
    "HOCO+":  ("45522", [0.753, 1.004, 1.285, 1.669, 2.113, 2.564, 3.016, 3.280, 3.469]),
}

# Every transition used, with the cube that covers it.
# (key, species, frequency GHz, E_u K, log10 A, g_u, transition, role)
# SO transitions are N(J), i.e. N_J; Splatalogue lists them as J(N) (see so_labels.py).
LINES = [
    # --- detected, and the basis of the excitation analysis ---
    ("CS21",    "CS",   97.980950,   7.05, -4.772,  5, "2-1",                 "fit"),
    ("CS76",    "CS",  342.883000,  65.83, -3.074, 15, "7-6",                 "fit"),
    ("CS1312",  "CS",  636.532460, 213.89, -2.255, 27, "13-12",               "limit"),
    ("SO2211",  "SO",   86.093950,  19.31, -5.271,  5, "2(2)-1(1)",           "fit"),
    ("SO32",    "SO",   99.299870,   9.23, -4.940,  7, "2(3)-1(2)",           "fit"),
    ("SO8877",  "SO",  344.310612,  87.48, -3.277, 17, "8(8)-7(7)",           "fit"),
    # The 97.70 GHz feature was initially assigned to SO2 7(3,5)-8(2,6).  It is
    # 34SO 2(3)-1(2) at 97.715317 GHz, 39.8 km/s away: the fitted centroid sits
    # 32.5 km/s blueward of systemic (34SO would appear at -39.8), and the
    # observed W(97.70)/W(332.51) = 4.0 exceeds the largest ratio SO2 can
    # produce in LTE at any temperature (0.10) by a factor of 40.
    ("S34O32",  "34SO", 97.715317,   9.09, -4.961,  7, "2(3)-1(2)",           "fit"),
    ("SO2_431", "SO2", 332.505242,  31.29, -3.483,  9, "4(3,1)-3(2,2)",       "fit"),
    ("SO2_13212", "SO2", 345.338538, 92.98, -3.623, 27, "13(2,12)-12(1,11)",  "fit"),

    # --- hydrogen-bearing species, all expected to be bright in ordinary
    #     Galactic Centre gas; used to bound the hydrogen content ---
    ("HCN10",   "HCN",   88.631602,   4.25, -4.617,  9, "1-0",                "limit"),
    ("HN13C10", "HN13C", 87.090850,   4.18, -4.729,  3, "1-0",                "limit"),
    ("H13COp10", "H13CO+", 86.754288, 4.16, -4.414,  3, "1-0",                "limit"),
    ("HNCO404", "HNCO",  87.925237,  10.55, -5.057,  9, "4(0,4)-3(0,3)",      "limit"),
    ("CH3OH211", "CH3OH", 97.582798, 21.56, -5.581, 20, "2(1,1)-1(1,0)",      "limit"),
    ("HC3N1110", "HC3N", 100.076392, 28.82, -4.110, 23, "11-10",              "limit"),
    ("H2CS10010", "H2CS", 342.944369, 90.59, -3.217, 21, "10(0,10)-9(0,9)",   "limit"),
    ("H2CO919", "H2CO",  631.702827, 163.60, -2.127, 57, "9(1,9)-8(1,8)",     "limit"),
    # These three are hydrogen-bearing, nitrogen-free and non-refractory, with
    # low upper-level energies in the most sensitive band.  HCS+ is the sharpest
    # test available: it carries sulphur, which the detected species show to be
    # abundant, so a limit on it constrains hydrogen at fixed sulphur.
    ("CCH10",   "CCH",   87.316925,   4.19, -5.656,  5, "1(3/2)-0(1/2)",      "limit"),
    ("HCSp21",  "HCS+",  85.347890,   6.14, -4.878,  5, "2-1",                "limit"),
    ("HOCOp404", "HOCO+", 85.531512, 10.26, -4.888,  9, "4(0,4)-3(0,3)",      "limit"),

    # --- hydrogen-free species that are also undetected, which is what stops
    #     the hydrogen argument from being a selection effect ---
    ("OCS87",   "OCS",   97.301208,  21.01, -5.588, 17, "8-7",                "limit"),
    ("SiO21",   "SiO",   86.846960,   6.25, -4.532,  5, "2-1",                "limit"),
]

LINE_BY_KEY = {row[0]: dict(zip(
    ("key", "species", "freq", "eupper", "loga", "gu", "transition", "role"), row))
    for row in LINES}

# Species that carry hydrogen, for the census in the write-up.
HYDROGEN_BEARING = {"HCN", "HN13C", "H13CO+", "HNCO", "H2CS", "H2CO", "CH3OH",
                    "HC3N", "CCH", "HCS+", "HOCO+"}

# Of those, the ones that carry no nitrogen: only these bound hydrogen without
# the hydrogen/nitrogen degeneracy discussed in the write-up.
NITROGEN_FREE = {"H13CO+", "H2CS", "H2CO", "CH3OH", "CCH", "HCS+", "HOCO+"}

# Galactic Centre isotope ratios used to convert rare-isotopologue limits.
# 12C/13C = 25 is the value usually adopted for the CMZ (Halfen et al. 2017;
# Humire et al. 2020 give 20-30 across CMZ clouds).
C12_C13 = 25.0


def partition_function(species, tex):
    """Q(T) by log-log interpolation of the CDMS grid."""
    if species not in PARTITION:
        raise KeyError("no partition function for %s" % species)
    logq = np.array(PARTITION[species][1])
    out = 10.0 ** np.interp(np.log10(np.asarray(tex, dtype="float64")),
                            np.log10(PARTITION_TEMPS), logq)
    return out


def einstein_a(loga):
    return 10.0 ** loga


def rayleigh_jeans(tex, freq_hz):
    """J(T) = (h nu / k) / (exp(h nu / k T) - 1)."""
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    tex = np.asarray(tex, dtype="float64")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out = (h * freq_hz / k) / np.expm1(h * freq_hz / (k * tex))
    return out


def peak_tau(line, ntot, tex, sigma_kms):
    """Line-centre optical depth of a Gaussian profile in LTE.

    tau integrated over velocity is
        (c^3 / 8 pi nu^3) A_ul N_u [exp(h nu / k T) - 1],
    and dividing by sigma sqrt(2 pi) converts that to the peak of a Gaussian.
    """
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    c = const.c.cgs.value
    freq = line["freq"] * 1e9
    aul = einstein_a(line["loga"])
    q = partition_function(line["species"], tex)
    nupper = ntot * line["gu"] / q * np.exp(-line["eupper"] / tex)
    tau_dv = (c ** 3 / (8 * np.pi * freq ** 3)) * aul * nupper \
        * np.expm1(h * freq / (k * tex))
    return tau_dv / (sigma_kms * 1e5 * np.sqrt(2.0 * np.pi))


def model_peak_tb(line, ntot, tex, sigma_kms, tbg=2.7255, tcont=0.0):
    """Peak line brightness above the continuum, in LTE with optical depth.

    ``tcont`` is the continuum brightness temperature at this frequency, in the
    same Rayleigh-Jeans units.  It matters: the MUBLO carries a strong dust
    continuum that rises steeply with frequency, and at the observed 2.5 K
    (641 GHz) it is larger than J(T_ex) = 1.6 K for a 10 K excitation
    temperature.  Omitting it overpredicts the high-frequency lines, because
    the line then has to supply all of the emission rather than competing with
    a background it partly absorbs.  The emergent line-only signal is

        Delta T = [J(T_ex) - J(T_bg) - T_cont] (1 - exp(-tau)),

    which goes into absorption when the continuum exceeds the source function.
    """
    freq = line["freq"] * 1e9
    tau = peak_tau(line, ntot, tex, sigma_kms)
    contrast = rayleigh_jeans(tex, freq) - rayleigh_jeans(tbg, freq) - tcont
    return contrast * (1.0 - np.exp(-tau)), tau


def column_from_w_thin(line, w_k_kms, tex):
    """Total column from an integrated intensity, optically thin LTE.

    N_tot = (8 pi k nu^2 W / (h c^3 A_ul)) * Q(T) / g_u * exp(E_u / T)
    """
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    c = const.c.cgs.value
    freq = line["freq"] * 1e9
    aul = einstein_a(line["loga"])
    nupper = 8.0 * np.pi * k * freq ** 2 * (w_k_kms * 1e5) / (h * c ** 3 * aul)
    q = partition_function(line["species"], tex)
    return nupper * q / line["gu"] * np.exp(line["eupper"] / tex)


def nupper_from_w_thin(line, w_k_kms):
    """Upper-level column density from an integrated intensity, optically thin.

    N_u = 8 pi k nu^2 W / (h c^3 A_ul).  This is the quantity a population
    diagram plots, and unlike ``column_from_w_thin`` it needs no temperature:
    the temperature dependence enters only when N_u is converted to a total
    column.  Kept separate so the population diagram does not have to round
    trip through Q(T) and back.
    """
    h = const.h.cgs.value
    k = const.k_B.cgs.value
    c = const.c.cgs.value
    freq = line["freq"] * 1e9
    aul = einstein_a(line["loga"])
    return 8.0 * np.pi * k * freq ** 2 * (w_k_kms * 1e5) / (h * c ** 3 * aul)


def thick_correction(tau):
    """Factor converting an optically-thin N_u to the true N_u: tau/(1-e^-tau).

    Unity in the thin limit; 1.7 at tau = 1; it diverges as the line saturates,
    which is why the correction is only quoted where tau is modest.
    """
    tau = np.asarray(tau, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(tau > 1e-4, tau / (1.0 - np.exp(-tau)), 1.0)
    return out

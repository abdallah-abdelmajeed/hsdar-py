# Farquhar-von Caemmerer-Berry (FvCB) C3 Photosynthesis Model
#
# Clean-room implementation of the biochemical leaf photosynthesis model
# used to replace SCOPE's previous simplified light-use-efficiency (LUE)
# placeholder. Equations and default parameters follow the published,
# model-defining literature:
#   Farquhar G.D., von Caemmerer S., Berry J.A. (1980) A biochemical model
#     of photosynthetic CO2 assimilation in leaves of C3 species. Planta
#     149:78-90.
#   von Caemmerer S. (2000) Biochemical Models of Leaf Photosynthesis.
#     CSIRO Publishing. (Ac/Aj formulation, Michaelis-Menten CO2 response)
#   Farquhar G.D., Wong S.C. (1984) An empirical model of stomatal
#     conductance. Aust. J. Plant Physiol. 11:191-210. (non-rectangular
#     hyperbola light response of electron transport, J)
#   Bernacchi C.J., Singsaas E.L., Pimentel C., Portis A.R., Long S.P.
#     (2001) Improved temperature response functions for models of
#     Rubisco-limited photosynthesis. Plant Cell Environ. 24:253-259.
#     (Arrhenius temperature scaling of Kc, Ko, Gamma*, Vcmax, Rd)
#   Medlyn B.E. et al. (2002) Temperature response of parameters of a
#     biochemically based model of photosynthesis. II. A review of
#     experimental data. Plant Cell Environ. 25:1167-1179. (peaked
#     Arrhenius function for Jmax, including entropy/deactivation terms)
#
# Known simplifications (documented, not silently assumed): intercellular
# CO2 (Ci) is taken as a fixed fraction of ambient CO2 (Ci = 0.7 * Ca)
# rather than solved from a coupled stomatal-conductance model (e.g.
# Ball-Berry/Medlyn), and canopy-scale assimilation uses a "big-leaf"
# LAI-scaling of the leaf-level rate rather than an explicit sunlit/shaded
# leaf-fraction integration (the latter is what the full SCOPE model does
# and is a substantially larger undertaking). TPU (triose-phosphate
# utilization) limitation is not modelled; only Rubisco- and
# electron-transport-limited rates (Ac, Aj) are considered, as is standard
# in simplified FvCB implementations.

import numpy as np

R_GAS = 8.314  # J / mol / K


def _arrhenius(Ea, Tleaf_K, Tref_K=298.15):
    """Simple Arrhenius temperature scaling relative to 25 degC."""
    return np.exp(Ea * (Tleaf_K - Tref_K) / (Tref_K * R_GAS * Tleaf_K))


def _peaked_arrhenius(Ea, dS, Ed, Tleaf_K, Tref_K=298.15):
    """Peaked ("modified") Arrhenius function (Medlyn et al. 2002)
    capturing an optimum temperature and decline at high leaf
    temperature; used for Jmax."""
    arr = _arrhenius(Ea, Tleaf_K, Tref_K)
    num = 1.0 + np.exp((Tref_K * dS - Ed) / (Tref_K * R_GAS))
    den = 1.0 + np.exp((Tleaf_K * dS - Ed) / (Tleaf_K * R_GAS))
    return arr * num / den


def farquhar_assimilation(APAR, Tleaf, Vcmax25, Jmax25, Rd25,
                          Ca=400.0, O=210.0, Ci_frac=0.7,
                          alpha=0.3, theta=0.7):
    """Farquhar-von Caemmerer-Berry C3 leaf photosynthesis.

    Computes Rubisco-limited (Ac) and electron-transport-limited (Aj) net
    CO2 assimilation rates and returns the smaller (light+CO2-limited
    gross assimilation), following Farquhar, von Caemmerer & Berry (1980).

    Parameters
    ----------
    APAR : float
        Absorbed photosynthetically active radiation (umol photons/m2/s)
    Tleaf : float
        Leaf temperature (K)
    Vcmax25 : float
        Maximum carboxylation rate at 25C (umol CO2/m2/s)
    Jmax25 : float
        Maximum electron transport rate at 25C (umol/m2/s)
    Rd25 : float
        Dark respiration rate at 25C (umol CO2/m2/s)
    Ca : float
        Ambient CO2 mole fraction (umol/mol, i.e. ppm)
    O : float
        Ambient O2 mole fraction (mmol/mol; 210 = present-day ~21%)
    Ci_frac : float
        Ci/Ca ratio used in the absence of a coupled stomatal
        conductance model (0.7 is a typical well-watered C3 value)
    alpha : float
        Quantum yield of electron transport (mol e- equivalents per mol
        absorbed photon)
    theta : float
        Curvature factor of the non-rectangular hyperbola light response
        of J

    Returns
    -------
    dict with Ac, Aj, Agross (=min(Ac,Aj)), Anet (=Agross-Rd), Rd, Ci, and
    the temperature-scaled Vcmax/Jmax/GammaStar/Kc/Ko
    """
    # Bernacchi et al. (2001) Arrhenius parameters (25C references)
    Kc25, Ec = 404.9, 79430.0
    Ko25, Eo = 278400.0, 36380.0
    GammaStar25, Eg = 42.75, 37830.0
    Ev = 65330.0       # Vcmax activation energy
    Er = 46390.0       # Rd activation energy
    Ej, dSj, Edj = 43540.0, 640.0, 200000.0  # Jmax peaked-Arrhenius params

    Kc = Kc25 * _arrhenius(Ec, Tleaf)
    Ko = Ko25 * _arrhenius(Eo, Tleaf)
    GammaStar = GammaStar25 * _arrhenius(Eg, Tleaf)
    Vcmax = Vcmax25 * _arrhenius(Ev, Tleaf)
    Rd = Rd25 * _arrhenius(Er, Tleaf)
    Jmax = Jmax25 * _peaked_arrhenius(Ej, dSj, Edj, Tleaf)

    Ci = Ci_frac * Ca

    # Rubisco-limited rate (von Caemmerer 2000)
    Ac = Vcmax * (Ci - GammaStar) / (Ci + Kc * (1.0 + O / Ko))

    # Electron transport rate: non-rectangular hyperbola light response
    # (Farquhar & Wong 1984)
    I2 = alpha * APAR
    J = (I2 + Jmax - np.sqrt(np.maximum((I2 + Jmax) ** 2 - 4 * theta * I2 * Jmax, 0))) / (2 * theta)

    # Electron-transport-limited rate
    Aj = J * (Ci - GammaStar) / (4 * (Ci + 2 * GammaStar))

    Agross = max(min(Ac, Aj), 0.0)
    Anet = Agross - Rd

    return {"Ac": Ac, "Aj": Aj, "Agross": Agross, "Anet": Anet, "Rd": Rd,
            "Ci": Ci, "Vcmax": Vcmax, "Jmax": Jmax, "GammaStar": GammaStar,
            "Kc": Kc, "Ko": Ko}


def par_absorbed(wavelengths, canopy_reflectance, PAR_incident):
    """Absorbed PAR (umol photons/m2 ground/s), from incident PAR flux and
    canopy PAR-band reflectance. This ignores radiation transmitted to and
    lost at the soil surface (a simplification -- a full treatment needs
    the canopy's absorptance, not just 1 - reflectance); documented, not
    hidden."""
    idx = (wavelengths >= 400) & (wavelengths <= 700)
    if not np.any(idx):
        return 0.0
    fapar = 1.0 - np.mean(canopy_reflectance[idx])
    fapar = min(max(fapar, 0.0), 1.0)
    return PAR_incident * fapar

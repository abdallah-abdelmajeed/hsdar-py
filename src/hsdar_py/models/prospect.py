# hsdar_py/models/prospect.py
#
# PROSPECT Leaf Model (Clean Room Implementation)
#
# Equations follow the published, model-defining literature:
#   Stern F. (1964) Transmission of isotropic radiation across an interface
#     between two dielectrics. Appl. Opt., 3(1):111-113.
#   Allen W.A. (1973) Transmission of isotropic light across a dielectric
#     surface in two and three dimensions. J. Opt. Soc. Am., 63(6):664-666.
#   Allen W.A., Gausman H.W., Richardson A.J., Thomas J.R. (1969) Interaction
#     of isotropic light with a compact plant leaf. J. Opt. Soc. Am. 59(10).
#   Stokes G.G. (1862) On the intensity of light reflected from or
#     transmitted through a pile of plates. Proc. Roy. Soc. Lond. 11:545-556.
#   Jacquemoud S., Baret F. (1990) PROSPECT: a model of leaf optical
#     properties spectra. Remote Sens. Environ. 34:75-91.
#   Feret J-B. et al. (2008) PROSPECT-4 and 5. Remote Sens. Environ. 112.
#   Feret J-B., Gitelson A., Noble S., Jacquemoud S. (2017) PROSPECT-D.
#     Remote Sens. Environ. 193:204-215.
#
# The specific absorption coefficients (nr, kab, kcar, kant, kbrown, kw, km)
# bundled in data/prospect_d_spectra.txt are the published PROSPECT-D
# calibration data from Feret et al. (2017), used here (with citation) as the
# physical definition of the model's pigment/water/dry-matter optical
# properties -- the same data underlying every independent PROSPECT
# implementation (MATLAB, R, Python). This is original code; no hsdar source
# was consulted.

from importlib import resources
from typing import List

import numpy as np
from scipy.special import exp1


class LeafSpectrum:
    """
    Class to store leaf spectral properties
    """
    def __init__(self, wavelengths: List[float], reflectance: List[float], transmittance: List[float]):
        self.wavelengths = np.array(wavelengths)
        self.reflectance = np.array(reflectance)
        self.transmittance = np.array(transmittance)

    def __getitem__(self, key):
        # Allow dict-like access for backward compatibility
        if key == 'wavelength':
            return self.wavelengths
        elif key == 'reflectance':
            return self.reflectance
        elif key == 'transmittance':
            return self.transmittance
        raise KeyError(key)

    def __iter__(self):
        # Support tuple unpacking: wl, refl, trans = prospect()
        yield self.wavelengths
        yield self.reflectance
        yield self.transmittance

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


_SPECTRAL_LIB_CACHE = None


def _spectral_lib():
    """Load the bundled PROSPECT-D specific absorption coefficient table."""
    global _SPECTRAL_LIB_CACHE
    if _SPECTRAL_LIB_CACHE is None:
        data_path = resources.files("hsdar_py.data").joinpath("prospect_d_spectra.txt")
        tab = np.loadtxt(str(data_path))
        _SPECTRAL_LIB_CACHE = {
            'wl': tab[:, 0],
            'nr': tab[:, 1],
            'kab': tab[:, 2],
            'kcar': tab[:, 3],
            'kant': tab[:, 4],
            'kbrown': tab[:, 5],
            'kw': tab[:, 6],
            'km': tab[:, 7],
        }
    return _SPECTRAL_LIB_CACHE


def _calctav(alpha_deg, nr):
    """Average transmissivity of a dielectric surface (Stern 1964; Allen 1973)."""
    n2 = nr * nr
    npx = n2 + 1
    nm = n2 - 1
    a = (nr + 1) ** 2 / 2.0
    k = -(n2 - 1) ** 2 / 4.0
    sa = np.sin(np.deg2rad(alpha_deg))

    if alpha_deg != 90:
        b1 = np.sqrt((sa ** 2 - npx / 2) ** 2 + k)
    else:
        b1 = 0.0
    b2 = sa ** 2 - npx / 2
    b = b1 - b2

    ts = (k ** 2 / (6 * b ** 3) + k / b - b / 2) - (k ** 2 / (6 * a ** 3) + k / a - a / 2)
    tp1 = -2 * n2 * (b - a) / npx ** 2
    tp2 = -2 * n2 * npx * np.log(b / a) / nm ** 2
    tp3 = n2 * (1 / b - 1 / a) / 2
    tp4 = 16 * n2 ** 2 * (n2 ** 2 + 1) * np.log((2 * npx * b - nm ** 2) / (2 * npx * a - nm ** 2)) / (npx ** 3 * nm ** 2)
    tp5 = 16 * n2 ** 3 * (1 / (2 * npx * b - nm ** 2) - 1 / (2 * npx * a - nm ** 2)) / npx ** 3
    tp = tp1 + tp2 + tp3 + tp4 + tp5

    return (ts + tp) / (2 * sa ** 2)


def _plate_tau(k):
    """Escape function for a plate of random path lengths (Allen 1969)."""
    tau = np.ones_like(k)
    pos = k > 0
    kk = k[pos]
    tau[pos] = (1 - kk) * np.exp(-kk) + kk ** 2 * exp1(kk)
    return tau


def _refl_trans_one_layer(alpha, nr, tau):
    """Reflectance/transmittance of one absorbing plate (Allen et al. 1969)."""
    talf = _calctav(alpha, nr)
    ralf = 1.0 - talf
    t12 = _calctav(90, nr)
    r12 = 1.0 - t12
    t21 = t12 / (nr * nr)
    r21 = 1 - t21

    denom = 1.0 - r21 * r21 * tau * tau
    Ta = talf * tau * t21 / denom
    Ra = ralf + r21 * tau * Ta

    t = t12 * tau * t21 / denom
    r = r12 + r21 * tau * t

    return r, t, Ra, Ta


def _stokes_n_layers(r, t, Ra, Ta, N):
    """Combine the top plate with the remaining (N-1) layers (Stokes 1862)."""
    D = np.sqrt((1 + r + t) * (1 + r - t) * (1.0 - r + t) * (1.0 - r - t))
    rq = r * r
    tq = t * t
    a = (1 + rq - tq + D) / (2 * r)
    b = (1 - rq + tq + D) / (2 * t)

    bNm1 = np.power(b, N - 1)
    bN2 = bNm1 * bNm1
    a2 = a * a
    denom = a2 * bN2 - 1
    Rsub = a * (bN2 - 1) / denom
    Tsub = bNm1 * (a2 - 1) / denom

    zero_abs = (r + t) >= 1.0
    if np.any(zero_abs):
        Tsub[zero_abs] = t[zero_abs] / (t[zero_abs] + (1 - t[zero_abs]) * (N - 1))
        Rsub[zero_abs] = 1 - Tsub[zero_abs]

    denom2 = 1 - Rsub * r
    tran = Ta * Tsub / denom2
    refl = Ra + Ta * Rsub * t / denom2

    return refl, tran


def prospect(N: float = 1.5, Cab: float = 40.0, Car: float = 10.0, Cbrown: float = 0.0,
             Cw: float = 0.01, Cm: float = 0.009, ant: float = 0.0, version: str = 'PROSPECT-D',
             wavelengths: List[float] = None) -> LeafSpectrum:
    """
    Simulate leaf reflectance and transmittance using the PROSPECT
    generalized plate model (Allen 1969; Jacquemoud & Baret 1990;
    Feret et al. 2008, 2017).

    Parameters:
    -----------
    N : Leaf structure parameter (1.0-3.0)
    Cab : Chlorophyll a+b content (μg/cm²)
    Car : Carotenoid content (μg/cm²)
    Cbrown : Brown pigment content (arbitrary units)
    Cw : Equivalent water thickness (cm)
    Cm : Dry matter content (g/cm²)
    ant : Anthocyanin content (μg/cm²)
    version : 'PROSPECT-D' or 'PROSPECT-5'
    wavelengths : Wavelength array (nm); must be a subset of 400-2500 (1nm steps)

    Returns:
    --------
    LeafSpectrum object with wavelength, reflectance, transmittance
    """
    lib = _spectral_lib()
    wl_lib = lib['wl']

    if wavelengths is None:
        idx = np.arange(len(wl_lib))
    else:
        wavelengths = np.round(np.asarray(wavelengths, dtype=float)).astype(int)
        wl_lib_int = np.round(wl_lib).astype(int)
        idx = np.searchsorted(wl_lib_int, wavelengths)
        if not np.all(wl_lib_int[idx] == wavelengths):
            raise ValueError("wavelengths must be a subset of 400-2500 nm (1 nm steps)")

    nr = lib['nr'][idx]
    kab = lib['kab'][idx]
    kcar = lib['kcar'][idx]
    kant = lib['kant'][idx] if version.upper() != '5' and version != 'PROSPECT-5' else 0.0
    kbrown = lib['kbrown'][idx]
    kw = lib['kw'][idx]
    km = lib['km'][idx]
    wl_out = wl_lib[idx]

    kall = (Cab * kab + Car * kcar + ant * kant + Cbrown * kbrown + Cw * kw + Cm * km) / N

    tau = _plate_tau(kall)
    r, t, Ra, Ta = _refl_trans_one_layer(40.0, nr, tau)
    R, T = _stokes_n_layers(r, t, Ra, Ta, N)

    R = np.clip(R, 0, 1)
    T = np.clip(T, 0, 1)

    return LeafSpectrum(wl_out.tolist(), R.tolist(), T.tolist())

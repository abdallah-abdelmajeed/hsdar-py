# PROSAIL Canopy Model (Clean Room Implementation)
#
# PROSAIL = PROSPECT (leaf optics) + 4SAIL (canopy radiative transfer).
# The 4SAIL equations follow the published, model-defining literature:
#   Verhoef W. (1984) Light scattering by leaf layers with application to
#     canopy reflectance modeling: the SAIL model. Remote Sens. Environ. 16.
#   Verhoef W., Jia L., Xiao Q., Su Z. (2007) Unified optical-thermal
#     four-stream radiative transfer theory for homogeneous vegetation
#     canopies. IEEE TGRS 45(6):1808-1822.
#   Campbell G.S. (1990) Derivation of an angle density function for
#     canopies with ellipsoidal leaf angle distributions. Agric. For.
#     Meteorol. 49:173-176.
#   Kuusk A. (1985) The hot spot effect of a uniform vegetative cover.
#     Sov. J. Remote Sens. 3, 645-658 (basis of the hotspot correction).
#   Suits G.H. (1972) The calculation of the directional reflectance of a
#     vegetative canopy. Remote Sens. Environ. 2:117-125 (volume scattering).
#
# The bundled soil reflectance spectra (data/soil_reflectance.txt: a dry and
# a wet mineral soil, 400-2500 nm) are standard reference soil optical
# properties distributed alongside essentially every independent PROSAIL
# implementation. This is original code; no hsdar source was consulted.

from importlib import resources

import numpy as np

from .prospect import prospect

_SOIL_LIB_CACHE = None


def _soil_spectral_lib():
    global _SOIL_LIB_CACHE
    if _SOIL_LIB_CACHE is None:
        data_path = resources.files("hsdar_py.data").joinpath("soil_reflectance.txt")
        tab = np.loadtxt(str(data_path))
        _SOIL_LIB_CACHE = {"wl": np.arange(400, 2501), "dry": tab[:, 0], "wet": tab[:, 1]}
    return _SOIL_LIB_CACHE


def _soil_reflectance(wl, rsoil, psoil):
    lib = _soil_spectral_lib()
    wl_int = np.round(wl).astype(int)
    lib_int = lib["wl"]
    idx = np.searchsorted(lib_int, wl_int)
    if not np.all(lib_int[idx] == wl_int):
        raise ValueError("wl must be a subset of 400-2500 nm (1 nm steps)")
    return rsoil * (psoil * lib["dry"][idx] + (1 - psoil) * lib["wet"][idx])


# --- Leaf angle distribution functions --------------------------------------

def _lidf_verhoef(a, b, n=18):
    """Verhoef (1984, 1998) bimodal LIDF, solved iteratively (Newton step)."""
    step = 90.0 / n
    angles = (np.arange(n) * step)[::-1]
    lidf = np.zeros(n)
    freq = 1.0
    for i, angle in enumerate(angles):
        tl1 = np.radians(angle)
        if a > 1.0:
            f = 1.0 - np.cos(tl1)
        else:
            eps = 1e-8
            x = 2.0 * tl1
            p = float(x)
            delx = 1.0
            y = x
            while delx >= eps:
                y = a * np.sin(x) + 0.5 * b * np.sin(2.0 * x)
                dx = 0.5 * (y - x + p)
                x = x + dx
                delx = abs(dx)
            f = (2.0 * y + p) / np.pi
        freq = freq - f
        lidf[i] = freq
        freq = float(f)
    return lidf[::-1]


def _lidf_campbell(alpha, n=18):
    """Campbell (1990) ellipsoidal LIDF from mean leaf angle alpha (degrees)."""
    excent = np.exp(-1.6184e-5 * alpha**3 + 2.1145e-3 * alpha**2 - 1.2390e-1 * alpha + 3.2491)
    step = 90.0 / n
    freq = np.zeros(n)
    for i in range(n):
        tl1 = np.radians(i * step)
        tl2 = np.radians((i + 1) * step)
        x1 = excent / np.sqrt(1.0 + excent**2 * np.tan(tl1) ** 2)
        x2 = excent / np.sqrt(1.0 + excent**2 * np.tan(tl2) ** 2)
        if excent == 1.0:
            freq[i] = abs(np.cos(tl1) - np.cos(tl2))
        else:
            alph = excent / np.sqrt(abs(1.0 - excent**2))
            alph2 = alph**2
            x12 = x1**2
            x22 = x2**2
            if excent > 1.0:
                alpx1 = np.sqrt(alph2 + x12)
                alpx2 = np.sqrt(alph2 + x22)
                dum = x1 * alpx1 + alph2 * np.log(x1 + alpx1)
                freq[i] = abs(dum - (x2 * alpx2 + alph2 * np.log(x2 + alpx2)))
            else:
                almx1 = np.sqrt(alph2 - x12)
                almx2 = np.sqrt(alph2 - x22)
                dum = x1 * almx1 + alph2 * np.arcsin(x1 / alph)
                freq[i] = abs(dum - (x2 * almx2 + alph2 * np.arcsin(x2 / alph)))
    return freq / np.sum(freq)


# --- Geometric scattering functions (Suits 1972; Verhoef 2001) -------------

def _volscatt(tts, tto, psi, ttl):
    cts, cto = np.cos(np.radians(tts)), np.cos(np.radians(tto))
    sts, sto = np.sin(np.radians(tts)), np.sin(np.radians(tto))
    cospsi = np.cos(np.radians(psi))
    psir = np.radians(psi)
    cttl, sttl = np.cos(np.radians(ttl)), np.sin(np.radians(ttl))
    cs, co = cttl * cts, cttl * cto
    ss, so = sttl * sts, sttl * sto

    cosbts = -cs / ss if abs(ss) > 1e-6 else 5.0
    cosbto = -co / so if abs(so) > 1e-6 else 5.0

    if abs(cosbts) < 1.0:
        bts, ds = np.arccos(cosbts), ss
    else:
        bts, ds = np.pi, cs
    chi_s = 2.0 / np.pi * ((bts - np.pi * 0.5) * cs + np.sin(bts) * ss)

    if abs(cosbto) < 1.0:
        bto, doo = np.arccos(cosbto), so
    elif tto < 90.0:
        bto, doo = np.pi, co
    else:
        bto, doo = 0.0, -co
    chi_o = 2.0 / np.pi * ((bto - np.pi * 0.5) * co + np.sin(bto) * so)

    btran1 = abs(bts - bto)
    btran2 = np.pi - abs(bts + bto - np.pi)
    if psir <= btran1:
        bt1, bt2, bt3 = psir, btran1, btran2
    elif psir <= btran2:
        bt1, bt2, bt3 = btran1, psir, btran2
    else:
        bt1, bt2, bt3 = btran1, btran2, psir

    t1 = 2.0 * cs * co + ss * so * cospsi
    t2 = np.sin(bt2) * (2.0 * ds * doo + ss * so * np.cos(bt1) * np.cos(bt3)) if bt2 > 0.0 else 0.0
    denom = 2.0 * np.pi**2
    frho = max(((np.pi - bt2) * t1 + t2) / denom, 0.0)
    ftau = max((-bt2 * t1 + t2) / denom, 0.0)
    return chi_s, chi_o, frho, ftau


def _weighted_sum_over_lidf(lidf, tts, tto, psi):
    n = len(lidf)
    step = 90.0 / n
    litab = np.arange(n) * step + step / 2.0
    cts, cto = np.cos(np.radians(tts)), np.cos(np.radians(tto))
    ctscto = cts * cto

    ks = ko = bf = sob = sof = 0.0
    for i, ttl in enumerate(litab):
        cttl = np.cos(np.radians(ttl))
        chi_s, chi_o, frho, ftau = _volscatt(tts, tto, psi, ttl)
        ksli = chi_s / cts
        koli = chi_o / cto
        sobli = frho * np.pi / ctscto
        sofli = ftau * np.pi / ctscto
        bfli = cttl**2
        ks += ksli * lidf[i]
        ko += koli * lidf[i]
        bf += bfli * lidf[i]
        sob += sobli * lidf[i]
        sof += sofli * lidf[i]
    return ks, ko, bf, sob, sof


def _hotspot_calculations(alf, lai, ko, ks):
    """Hotspot correction (Kuusk 1985), 20-step exponential Simpson integration."""
    fhot = lai * np.sqrt(ko * ks)
    x1, y1, f1 = 0.0, 0.0, 1.0
    fint = (1.0 - np.exp(-alf)) * 0.05
    sumint = 0.0
    for istep in range(1, 21):
        x2 = -np.log(1.0 - istep * fint) / alf if istep < 20 else 1.0
        y2 = -(ko + ks) * lai * x2 + fhot * (1.0 - np.exp(-alf * x2)) / alf
        f2 = np.exp(y2)
        sumint += (f2 - f1) * (x2 - x1) / (y2 - y1)
        x1, y1, f1 = x2, y2, f2
    tsstoo = f1
    if np.isnan(sumint):
        sumint = 0.0
    return tsstoo, sumint


def _jfunc1(k, l, t):
    """J1 canopy radiative transfer integral (Verhoef 1984, 2007)."""
    del_ = (k - l) * t
    out = np.zeros_like(l, dtype=float)
    small = np.abs(del_) <= 1e-3
    out[~small] = (np.exp(-l[~small] * t) - np.exp(-k * t)) / (k - l[~small])
    out[small] = 0.5 * t * (np.exp(-k * t) + np.exp(-l[small] * t)) * (1.0 - del_[small] ** 2 / 12.0)
    return out


def _jfunc2(k, l, t):
    return (1.0 - np.exp(-(k + l) * t)) / (k + l)


def foursail(rho, tau, lidfa, lidfb, typelidf, lai, hspot, tts, tto, psi, rsoil):
    """4SAIL canopy radiative transfer model (Verhoef 1984, 2007).

    Parameters mirror the widely used ``foursail`` signature: leaf
    ``rho``/``tau`` spectra, leaf angle distribution (``lidfa``, ``lidfb``,
    ``typelidf``: 1=Verhoef bimodal, 2=Campbell ellipsoidal), ``lai``,
    hotspot size ``hspot``, sun/view geometry (``tts``, ``tto``, ``psi``,
    degrees), and the soil reflectance spectrum ``rsoil``.

    Returns a dict with every canopy reflectance/transmittance component
    (tss, too, tsstoo, rdd, tdd, rsd, tsd, rdo, tdo, rso, rsos, rsod, rddt,
    rsdt, rdot, rsodt, rsost, rsot).
    """
    rho = np.asarray(rho, dtype=float)
    tau = np.asarray(tau, dtype=float)
    n_bands = len(rho)

    tants, tanto = np.tan(np.radians(tts)), np.tan(np.radians(tto))
    cospsi = np.cos(np.radians(psi))
    dso = np.sqrt(tants**2 + tanto**2 - 2 * tants * tanto * cospsi)

    lidf = _lidf_verhoef(lidfa, lidfb) if typelidf == 1 else _lidf_campbell(lidfa)
    ks, ko, bf, sob, sof = _weighted_sum_over_lidf(lidf, tts, tto, psi)

    sdb, sdf = 0.5 * (ks + bf), 0.5 * (ks - bf)
    dob, dof = 0.5 * (ko + bf), 0.5 * (ko - bf)
    ddb, ddf = 0.5 * (1 + bf), 0.5 * (1 - bf)

    sigb = ddb * rho + ddf * tau
    sigf = ddf * rho + ddb * tau
    sigf[sigf == 0] = 1e-36
    sigb[sigb == 0] = 1e-36
    att = 1.0 - sigf
    m = np.sqrt(np.clip(att**2 - sigb**2, 0, None))
    sb = sdb * rho + sdf * tau
    sf = sdf * rho + sdb * tau
    vb = dob * rho + dof * tau
    vf = dof * rho + dob * tau
    w = sob * rho + sof * tau

    zeros, ones = np.zeros(n_bands), np.ones(n_bands)

    if lai <= 0:
        return dict(tss=ones, too=ones, tsstoo=ones, rdd=zeros, tdd=ones,
                    rsd=zeros, tsd=zeros, rdo=zeros, tdo=zeros, rso=zeros,
                    rsos=zeros, rsod=zeros, rddt=rsoil, rsdt=rsoil, rdot=rsoil,
                    rsodt=zeros, rsost=rsoil, rsot=rsoil,
                    gammasdf=zeros, gammasdb=zeros, gammasod=zeros,
                    gammasos=zeros, gammaso=zeros)

    e1 = np.exp(-m * lai)
    e2 = e1**2
    rinf = (att - m) / sigb
    rinf2 = rinf**2
    re = rinf * e1
    denom = 1.0 - rinf2 * e2

    j1ks, j2ks = _jfunc1(ks, m, lai), _jfunc2(ks, m, lai)
    j1ko, j2ko = _jfunc1(ko, m, lai), _jfunc2(ko, m, lai)

    pss = (sf + sb * rinf) * j1ks
    qss = (sf * rinf + sb) * j2ks
    pv = (vf + vb * rinf) * j1ko
    qv = (vf * rinf + vb) * j2ko

    tdd = (1.0 - rinf2) * e1 / denom
    rdd = rinf * (1.0 - e2) / denom
    tsd = (pss - re * qss) / denom
    rsd = (qss - re * pss) / denom
    tdo = (pv - re * qv) / denom
    rdo = (qv - re * pv) / denom

    # "Gamma" factors (Verhoef 2007): the fraction of a unit, uniformly
    # distributed internal source within the canopy (thermal emission, or
    # here, chlorophyll fluorescence) that reaches an observer in the
    # tto/psi direction. Used by scope() as the canopy SIF escape probability.
    gammasdf = (1.0 + rinf) * (j1ks - re * j2ks) / denom
    gammasdb = (1.0 + rinf) * (-re * j1ks + j2ks) / denom

    tss = np.exp(-ks * lai)
    too = np.exp(-ko * lai)
    z = _jfunc2(np.array(ks), np.array(ko), lai)
    g1 = (z - j1ks * too) / (ko + m)
    g2 = (z - j1ko * tss) / (ks + m)
    tv1 = (vf * rinf + vb) * g1
    tv2 = (vf + vb * rinf) * g2
    t1 = tv1 * (sf + sb * rinf)
    t2 = tv2 * (sf * rinf + sb)
    t3 = (rdo * qss + tdo * pss) * rinf
    rsod = (t1 + t2 - t3) / (1.0 - rinf2)

    t4 = tv1 * (1.0 + rinf)
    t5 = tv2 * (1.0 + rinf)
    t6 = (rdo * j2ks + tdo * j1ks) * (1.0 + rinf) * rinf
    gammasod = (t4 + t5 - t6) / (1.0 - rinf2)

    alf = 1e36
    if hspot > 0.0:
        alf = (dso / hspot) * 2.0 / (ks + ko)
    if alf == 0.0:
        tsstoo = tss
        sumint = (1.0 - tss) / (ks * lai)
    else:
        tsstoo, sumint = _hotspot_calculations(alf, lai, ko, ks)

    rsos = w * lai * sumint
    rso = rsos + rsod
    gammasos = ko * lai * sumint
    gammaso = gammasos + gammasod

    dn = 1.0 - rsoil * rdd
    dn = np.where(dn < 1e-36, 1e-36, dn)
    rddt = rdd + tdd * rsoil * tdd / dn
    rsdt = rsd + (tsd + tss) * rsoil * tdd / dn
    rdot = rdo + tdd * rsoil * (tdo + too) / dn
    rsodt = ((tss + tsd) * tdo + (tsd + tss * rsoil * rdd) * too) * rsoil / dn
    rsost = rso + tsstoo * rsoil
    rsot = rsost + rsodt

    return dict(tss=tss, too=too, tsstoo=tsstoo, rdd=rdd, tdd=tdd, rsd=rsd,
                tsd=tsd, rdo=rdo, tdo=tdo, rso=rso, rsos=rsos, rsod=rsod,
                rddt=rddt, rsdt=rsdt, rdot=rdot, rsodt=rsodt, rsost=rsost, rsot=rsot,
                gammasdf=gammasdf, gammasdb=gammasdb, gammasod=gammasod,
                gammasos=gammasos, gammaso=gammaso)


def prosail(N=1.5, Cab=40.0, Car=10.0, Cbrown=0.0, Cw=0.01, Cm=0.009, ant=0.0,
            LAI=3.0, LIDFa=-0.35, LIDFb=-0.15, TypeLidf=1, hspot=0.01,
            tts=30.0, tto=0.0, psi=0.0, rsoil=1.0, psoil=0.5,
            version="PROSPECT-D", factor="SDR", wavelengths=None):
    """PROSAIL canopy reflectance model: PROSPECT leaf optics + 4SAIL canopy
    radiative transfer (Verhoef 1984, 2007).

    Parameters
    ----------
    N, Cab, Car, Cbrown, Cw, Cm, ant : PROSPECT leaf parameters, see `prospect`
    LAI : Leaf area index (m2/m2)
    LIDFa, LIDFb : Leaf inclination distribution parameters. If
        ``TypeLidf=1`` (Verhoef bimodal), LIDFa controls average leaf slope
        and LIDFb controls bimodality. If ``TypeLidf=2`` (Campbell
        ellipsoidal), LIDFa is the mean leaf angle in degrees (0-90; 57
        approximates a spherical distribution) and LIDFb is ignored.
    TypeLidf : 1 = Verhoef bimodal, 2 = Campbell ellipsoidal
    hspot : Hotspot size parameter (leaf width / canopy height)
    tts, tto, psi : Solar zenith, view zenith, relative azimuth (degrees)
    rsoil : Soil brightness scalar
    psoil : Soil moisture mixing fraction (1=dry soil spectrum, 0=wet)
    version : 'PROSPECT-D' or 'PROSPECT-5'
    factor : 'SDR' (bidirectional, default), 'BHR', 'DHR', or 'HDR'
    wavelengths : Wavelength array (nm); must be a subset of 400-2500 (1nm)

    Returns
    -------
    dict with wavelength, reflectance (per `factor`), transmittance
    (bi-hemispherical canopy transmittance), LAI, and `all_factors` (every
    4SAIL component, for advanced use).
    """
    leaf = prospect(N=N, Cab=Cab, Car=Car, Cbrown=Cbrown, Cw=Cw, Cm=Cm, ant=ant,
                    version=version, wavelengths=wavelengths)
    wl = leaf.wavelengths

    soil_spec = _soil_reflectance(wl, rsoil, psoil)

    sail_out = foursail(leaf.reflectance, leaf.transmittance, LIDFa, LIDFb,
                        TypeLidf, LAI, hspot, tts, tto, psi, soil_spec)

    factor_map = {"SDR": "rsot", "BHR": "rddt", "DHR": "rsdt", "HDR": "rdot"}
    if factor not in factor_map:
        raise ValueError("factor must be one of 'SDR', 'BHR', 'DHR', 'HDR'")
    refl_out = sail_out[factor_map[factor]]

    return {
        "wavelength": wl,
        "reflectance": np.clip(refl_out, 0, 1),
        "transmittance": np.clip(sail_out["tdd"], 0, 1),
        "LAI": LAI,
        "all_factors": sail_out,
    }


def sail_canopy_reflectance(wavelengths, LAI=3.0, rsoil=0.2, p=1.0, L=0.5, h=0.1, s=30):
    """Backward-compatible wrapper: canopy reflectance only, simple leaf
    angle input (`s`, mean leaf angle in degrees -> Campbell ellipsoidal LIDF).

    `p` and `L` are accepted for signature compatibility but no longer used
    now that PROSAIL couples a physically correct 4SAIL model; canopy
    structure is instead controlled by `LAI`, leaf angle `s`, and hotspot `h`.
    """
    result = prosail(LAI=LAI, LIDFa=s, TypeLidf=2, hspot=h, rsoil=rsoil, psoil=0.5,
                     wavelengths=wavelengths)
    return result["reflectance"]

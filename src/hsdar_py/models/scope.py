# SCOPE Model (Clean Room Implementation)

import numpy as np
from .prospect import prospect
from .prosail import prosail
from .photosynthesis import farquhar_assimilation, par_absorbed


def calculate_fluorescence(wavelengths, Cab, Car, ant, Rd, Jmax, Tleaf):
    """
    Calculate leaf-level fluorescence spectrum
    Based on public literature equations (simplified)
    """
    # Energy partition between photochemistry and fluorescence
    phi_PQ = 0.83  # Photochemical quenching fraction
    phi_D = 0.17   # Dissipation fraction
    
    # Temperature adjustment for fluorescence
    temp_factor = 1.0 + 0.02 * (Tleaf - 298.0) / 298.0
    
    # Total fluorescence yield
    fluor_yield = phi_D * temp_factor
    
    # Red fluorescence peak (around 685 nm)
    fluor_685 = np.zeros_like(wavelengths, dtype=float)
    idx = np.where(np.abs(wavelengths - 685) <= 20)[0]
    if len(idx) > 0:
        fluor_685[idx] = fluor_yield * 0.6 * \
                         np.exp(-((wavelengths[idx] - 685)**2) / (2 * 15**2))
    
    # Far-red fluorescence peak (around 740 nm)
    fluor_740 = np.zeros_like(wavelengths, dtype=float)
    idx = np.where(np.abs(wavelengths - 740) <= 30)[0]
    if len(idx) > 0:
        fluor_740[idx] = fluor_yield * 0.4 * \
                         np.exp(-((wavelengths[idx] - 740)**2) / (2 * 25**2))
    
    return {
        'SIF_687': float(np.max(fluor_685)),
        'SIF_760': float(np.max(fluor_740)),
        'total': fluor_685 + fluor_740
    }


def scope(N=1.5, Cab=40.0, Car=10.0, Cbrown=0.0,
          Cw=0.01, Cm=0.009, ant=0.0,
          LAI=3.0, p=0.2, rsoil=0.2, L=0.5,
          h=0.1, s=0.0, vmax=80.0,
          Jmax=120.0, Rd=1.5, Tleaf=298.0,
          O2=210.0, CO2=400.0, PAR_incident=1500.0, wavelengths=None) -> dict:
    """
    Simulate vegetation fluorescence, reflectance, and biophysical parameters using SCOPE model
    
    Parameters:
    -----------
    N: Leaf structure parameter
    Cab: Chlorophyll a+b content (μg/cm2)
    Car: Carotenoid content (μg/cm2)
    Cbrown: Brown pigment content
    Cw: Equivalent water thickness (cm)
    Cm: Dry matter content (g/cm2)
    ant: Anthocyanin content
    LAI: Leaf Area Index
    p: Soil background scaling (retained for backward compatibility; no
        longer used now that canopy RT is the physically correct 4SAIL
        model -- see prosail())
    rsoil: Soil brightness scalar (multiplies a 50/50 dry/wet soil mix)
    L: LAI vertical distribution (retained for backward compatibility; no
        longer used)
    h: Hotspot parameter (passed to prosail() as hspot)
    s: Mean leaf inclination angle in degrees (Campbell ellipsoidal LIDF)
    vmax: Leaf-level maximum carboxylation rate Vcmax25 at 25C (umol CO2/m2 leaf/s)
    Jmax: Leaf-level maximum electron transport rate Jmax25 at 25C (umol/m2 leaf/s)
    Rd: Leaf-level dark respiration rate Rd25 at 25C (umol CO2/m2 leaf/s)
    Tleaf: Leaf temperature (K)
    O2: Ambient O2 mole fraction (mmol/mol; 210 = present-day ~21%)
    CO2: Ambient CO2 mole fraction (umol/mol, i.e. ppm)
    PAR_incident: Incident photosynthetically active radiation
        (umol photons/m2/s); default 1500 is a typical clear-sky midday value
    wavelengths: Optional wavelength array
    
    Returns:
    --------
    dict with keys: wavelength, reflectance, transmittance, fluorescence,
    SIF, APAR, GPP (canopy gross primary production, umol CO2/m2 ground/s),
    Rd_canopy, NEP (=GPP-Rd_canopy), and 'photosynthesis' (full
    Farquhar-von Caemmerer-Berry detail; see hsdar_py.models.photosynthesis)
    """
    if wavelengths is None:
        wavelengths = np.arange(400, 2501, 1)
    
    # Step 1: Leaf optical properties
    leaf = prospect(N=N, Cab=Cab, Car=Car, Cbrown=Cbrown, Cw=Cw, Cm=Cm, ant=ant,
                    version="PROSPECT-D", wavelengths=wavelengths)
    leaf_reflectance = leaf['reflectance']
    leaf_transmittance = leaf['transmittance']
    
    # Step 2: Leaf-level fluorescence model
    fluorescence = calculate_fluorescence(wavelengths, Cab, Car, ant, Rd, Jmax, Tleaf)

    # Step 3: Canopy RT via prosail (4SAIL). `p` and `L` are retained in
    # this function's signature for backward compatibility but no longer
    # map onto anything in the physically correct 4SAIL canopy model; `s`
    # (mean leaf angle) and `h` (hotspot) are passed through as LIDFa
    # (Campbell ellipsoidal LIDF) and hspot.
    canopy = prosail(N=N, Cab=Cab, Car=Car, Cbrown=Cbrown, Cw=Cw, Cm=Cm, ant=ant,
                     LAI=LAI, LIDFa=s, TypeLidf=2, hspot=h, rsoil=rsoil, psoil=0.5,
                     wavelengths=wavelengths)
    canopy_reflectance = canopy['reflectance']

    # Step 4: Canopy-scale SIF escape using the 4SAIL "gamma" factors
    # (Verhoef 2007): the fraction of a unit, uniformly distributed
    # internal source within the canopy (here, leaf fluorescence) that
    # reaches the sensor -- the physically appropriate tool for a diffuse
    # emission source, reusing 4SAIL's own optical coefficients rather
    # than an ad hoc "1 - mean(reflectance)" scaling.
    gammaso = canopy['all_factors']['gammaso']
    canopy_fluorescence = fluorescence['total'] * gammaso
    sif_687 = float(np.interp(687, wavelengths, canopy_fluorescence))
    sif_760 = float(np.interp(760, wavelengths, canopy_fluorescence))

    # Step 5: APAR and canopy photosynthesis (Farquhar-von Caemmerer-Berry;
    # see hsdar_py.models.photosynthesis for equations/citations).
    # Leaf-level biochemical capacities (vmax, Jmax, Rd) are scaled to the
    # canopy by LAI ("big-leaf" scaling, de Pury & Farquhar 1997) and
    # driven by canopy-total APAR.
    apar = par_absorbed(wavelengths, canopy_reflectance, PAR_incident)
    fvcb = farquhar_assimilation(APAR=apar, Tleaf=Tleaf,
                                 Vcmax25=vmax * LAI, Jmax25=Jmax * LAI,
                                 Rd25=Rd * LAI, Ca=CO2, O=O2)

    return {
        'wavelength': wavelengths,
        'reflectance': canopy_reflectance,
        'transmittance': canopy['transmittance'],
        'fluorescence': canopy_fluorescence,
        'SIF': {
            'SIF_687': sif_687,
            'SIF_760': sif_760
        },
        'APAR': float(apar),
        'GPP': float(fvcb['Agross']),
        'Rd_canopy': float(fvcb['Rd']),
        'NEP': float(fvcb['Anet']),
        'all_factors': canopy['all_factors'],
        'photosynthesis': fvcb
    }

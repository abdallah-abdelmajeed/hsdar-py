# Vegetation Index calculations (clean-room implementation)

import numpy as np


def _interp(wavelengths, spectra, target):
    """Linear interpolation helper for 1D or 2D spectra."""
    # spectra shape: (bands, samples)
    if spectra.ndim == 1:
        return np.interp(target, wavelengths, spectra)
    else:
        return np.array([np.interp(target, wavelengths, spectra[:, i]) 
                         for i in range(spectra.shape[1])])


def vegetation_indices(data=None, wavelengths=None, reflectance=None,
                       index=None):
    """
    Calculate vegetation indices from a reflectance spectrum or matrix.

    Parameters
    ----------
    data : pandas.DataFrame, optional
        DataFrame with columns 'wavelength' and 'reflectance', or with
        a wavelength column plus sample columns.
    wavelengths : array-like, optional
        Wavelength vector (nm). Required if ``reflectance`` is supplied.
    reflectance : array-like, optional
        Reflectance value(s). A 1-D array for a single spectrum or a 2-D
        array (samples x bands) when ``wavelengths`` is the band axis.
    index : list of str, optional
        Subset of indices to compute. If None, all are returned.

    Returns
    -------
    dict
        Mapping of index name to scalar or array of values.
    """
    # Resolve input into (wavelengths, spectra_matrix) where spectra is (bands, samples)
    if data is not None:
        cols = list(data.columns)
        wl_col = next((c for c in cols if "wave" in c.lower()), None)
        if wl_col is not None:
            wavelengths = np.asarray(data[wl_col], dtype=float)
            spec_cols = [c for c in cols if c != wl_col]
            spectra = data[spec_cols].to_numpy(dtype=float)  # rows x samples
            
            # Detect format. Check the unambiguous signal first: if the
            # number of *columns* already matches the wavelength vector,
            # this is wide format (rows=samples, cols=bands) and needs a
            # transpose -- checked before the row-count heuristic below so a
            # square n_samples == n_bands table isn't mishandled.
            if spectra.shape[1] == len(wavelengths):
                spectra = spectra.T
            elif spectra.shape[0] >= spectra.shape[1]:
                # Long format: (bands, samples), nothing to do.
                pass
            else:
                # Wide format: (samples, bands) -> transpose
                spectra = spectra.T
        else:
            raise ValueError("DataFrame must contain a 'wavelength' column.")
    else:
        wavelengths = np.asarray(wavelengths, dtype=float)
        spectra = np.asarray(reflectance, dtype=float)
        if spectra.ndim == 1:
            spectra = spectra.reshape(-1, 1)  # bands x 1
        else:
            # Assume (samples, bands) -> transpose to (bands, samples)
            spectra = spectra.T

    # Verify shapes match
    n_bands = spectra.shape[0]
    assert len(wavelengths) == n_bands, f"wavelengths ({len(wavelengths)}) != bands ({n_bands})"

    def G(wl):
        return _interp(wavelengths, spectra, wl)

    def calc(name):
        if name == "NDVI":
            return (G(800) - G(670)) / (G(800) + G(670))
        if name == "EVI":
            return 2.5 * (G(800) - G(670)) / (
                G(800) + 6 * G(670) - 7.5 * G(470) + 1)
        if name == "NDWI":
            return (G(560) - G(850)) / (G(560) + G(850))
        if name == "GNDVI":
            return (G(800) - G(560)) / (G(800) + G(560))
        if name == "SR":
            return G(800) / G(670)
        if name == "PRI":
            return (G(531) - G(570)) / (G(531) + G(570))
        if name == "SIPI":
            return (G(800) - G(445)) / (G(800) - G(670))
        if name == "NDRE":
            return (G(790) - G(720)) / (G(790) + G(720))
        if name == "CI_green":
            return G(550) / G(770) - 1
        if name == "MCARI":
            return ((G(700) - G(670)) - 0.2 * (G(700) - G(550))) * \
                   (G(700) / G(670))
        raise ValueError(f"Unknown index: {name}")

    all_names = ["NDVI", "EVI", "NDWI", "GNDVI", "SR", "PRI", "SIPI",
                 "NDRE", "CI_green", "MCARI"]

    names = index if index is not None else all_names
    out = {}
    for n in names:
        val = calc(n)
        # Convert to scalar if single sample
        if spectra.shape[1] == 1:
            if isinstance(val, np.ndarray):
                val = float(val.item() if val.size == 1 else val[0])
            out[n] = val
        else:
            out[n] = val
    return out

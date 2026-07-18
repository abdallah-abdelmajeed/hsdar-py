# Field Workflow: Zonal Extraction and Per-Plot Vegetation Indices
#
# Tools for the common field-spectroscopy / precision-agriculture workflow:
# given a multi/hyperspectral raster (drone, airborne, or satellite image)
# and a shapefile/polygon layer delineating field plots, summarise band
# reflectance per plot and derive vegetation indices per plot. Built on
# 'rasterio' (raster) and 'geopandas'/'shapely' (vector), the standard,
# actively maintained Python geospatial stack.

import numpy as np
import pandas as pd

from .models.prosail import prosail
from .vegetation_indices import vegetation_indices


def simulate_field_raster(n_plots_x=4, n_plots_y=3, plot_size_px=20,
                          bands=None, lai_range=(0.5, 6), cab_range=(20, 60),
                          cw_range=(0.005, 0.025), noise_sd=0.02, seed=4517):
    """Simulate a small multi-band field raster with known per-plot
    vegetation properties.

    Generates a self-contained, reproducible example dataset: an array
    divided into rectangular "field plots", each simulated with
    :func:`hsdar_py.models.prosail.prosail` using different LAI/chlorophyll/
    water content, plus matching plot polygons. This avoids depending on
    large external imagery for examples/tests while still giving realistic,
    physically simulated spectra.

    Parameters
    ----------
    n_plots_x, n_plots_y : int
        Number of plots in the x/y directions.
    plot_size_px : int
        Size of each (square) plot, in pixels.
    bands : dict, optional
        Mapping of band name -> centre wavelength (nm). Defaults to a
        Sentinel-2-like 6-band set.
    lai_range, cab_range, cw_range : tuple
        Ranges from which per-plot LAI, chlorophyll (Cab), and water
        thickness (Cw) are drawn (uniform).
    noise_sd : float
        Standard deviation of multiplicative per-pixel noise (0 = noiseless).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        "array": ndarray of shape (n_bands, height, width)
        "transform": an affine-like tuple (xmin, xres, 0, ymax, 0, -yres)
            usable with `rasterio.transform.Affine(*transform)`
        "crs": EPSG code (int)
        "plots": a geopandas.GeoDataFrame, one polygon per plot, with the
            simulated LAI/Cab/Cw used
        "bands": the band-name -> wavelength mapping used
    """
    import geopandas as gpd
    from shapely.geometry import box

    if bands is None:
        bands = {"blue": 490, "green": 560, "red": 665,
                 "red_edge": 705, "nir": 842, "swir": 1610}

    rng = np.random.default_rng(seed)
    n_plots = n_plots_x * n_plots_y
    lai_vals = rng.uniform(lai_range[0], lai_range[1], n_plots)
    cab_vals = rng.uniform(cab_range[0], cab_range[1], n_plots)
    cw_vals = rng.uniform(cw_range[0], cw_range[1], n_plots)

    band_names = list(bands.keys())
    n_bands = len(band_names)
    width = n_plots_x * plot_size_px
    height = n_plots_y * plot_size_px
    arr = np.full((n_bands, height, width), np.nan)

    res = 10.0
    x0, y0 = 500000.0, 4500000.0

    plot_id = 0
    geoms = []
    rows = []
    for row in range(n_plots_y):
        for col in range(n_plots_x):
            canopy = prosail(N=1.5, Cab=cab_vals[plot_id], Car=8, Cw=cw_vals[plot_id],
                             Cm=0.006, LAI=lai_vals[plot_id], LIDFa=-0.35, LIDFb=-0.15,
                             TypeLidf=1, hspot=0.02, tts=30, tto=0, psi=0,
                             rsoil=1, psoil=0.5)
            band_vals = np.interp(list(bands.values()), canopy["wavelength"], canopy["reflectance"])

            r0, r1 = row * plot_size_px, (row + 1) * plot_size_px
            c0, c1 = col * plot_size_px, (col + 1) * plot_size_px

            for b in range(n_bands):
                noise = rng.normal(1.0, noise_sd, (plot_size_px, plot_size_px)) if noise_sd > 0 else 1.0
                arr[b, r0:r1, c0:c1] = band_vals[b] * noise

            xmin = x0 + col * plot_size_px * res
            xmax = x0 + (col + 1) * plot_size_px * res
            ymax = y0 + (n_plots_y - row) * plot_size_px * res
            ymin = y0 + (n_plots_y - row - 1) * plot_size_px * res

            geoms.append(box(xmin, ymin, xmax, ymax))
            rows.append({"plot_id": plot_id + 1, "LAI": lai_vals[plot_id],
                        "Cab": cab_vals[plot_id], "Cw": cw_vals[plot_id]})
            plot_id += 1

    arr = np.clip(arr, 0, 1)
    plots = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32633")

    # Affine(a, b, c, d, e, f): a=xres, c=xmin (upper-left x), e=-yres,
    # f=ymax (upper-left y). NOT (xmin, xres, ...) -- that ordering silently
    # scrambles row/col mapping (caught via zonal-extraction unit tests).
    transform = (res, 0.0, x0, 0.0, -res, y0 + height * res)

    return {"array": arr, "transform": transform, "crs": "EPSG:32633",
            "plots": plots, "bands": bands}


def _band_stat_fn(stat):
    if stat == "mean":
        return np.nanmean
    if stat == "median":
        return np.nanmedian
    if stat == "sd":
        return np.nanstd
    if stat == "min":
        return np.nanmin
    if stat == "max":
        return np.nanmax
    if stat == "n":
        return lambda x: np.sum(~np.isnan(x))
    raise ValueError(f"Unknown stat: {stat}")


def extract_by_plot(raster, transform, polygons, crs=None, id_col=None,
                    stats=("mean", "sd"), wl=None, band_names=None):
    """Extract per-plot zonal statistics from a raster using polygons.

    Summarises raster band values within each polygon (e.g. field plot,
    management zone, or ground-truth quadrat) -- the geospatial equivalent
    of a groupby-summarise, but for pixels falling inside each polygon.

    Parameters
    ----------
    raster : ndarray (n_bands, height, width), or a file path readable by
        `rasterio.open()`
    transform : an affine 6-tuple (xmin, xres, 0, ymax, 0, -yres), or
        `rasterio.Affine`. Ignored if `raster` is a file path.
    polygons : geopandas.GeoDataFrame, or a file path to a shapefile / any
        vector format readable by `geopandas.read_file()`
    crs : CRS of `raster`, required if `raster` is an array (not a file)
        and `polygons` needs reprojecting to match
    id_col : str, optional
        Column in `polygons` uniquely identifying each plot. If `None`, a
        sequential `plot_id` is created.
    stats : tuple of str
        Any of "mean", "median", "sd", "min", "max", "n" (pixel count)
    wl : array-like, optional
        Wavelengths (nm) per raster band, used to label output columns
    band_names : list of str, optional
        Explicit band names (overrides `wl`-derived names)

    Returns
    -------
    pandas.DataFrame with one row per polygon and columns `<band>_<stat>`
    for every band x statistic combination, plus the id column and any
    other polygon attribute columns.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.mask import geometry_mask
    from rasterio.transform import Affine

    if isinstance(raster, str):
        with rasterio.open(raster) as src:
            arr = src.read()
            transform = src.transform
            crs = src.crs
    else:
        arr = np.asarray(raster)
        transform = transform if isinstance(transform, Affine) else Affine(*transform)

    if isinstance(polygons, str):
        polygons = gpd.read_file(polygons)
    if crs is not None and polygons.crs is not None and str(polygons.crs) != str(crs):
        polygons = polygons.to_crs(crs)

    if id_col is None:
        polygons = polygons.copy()
        polygons["plot_id"] = range(1, len(polygons) + 1)
        id_col = "plot_id"

    n_bands, height, width = arr.shape
    if band_names is None:
        if wl is not None:
            band_names = [f"b{round(w)}nm" for w in wl]
        else:
            band_names = [f"band{i + 1}" for i in range(n_bands)]

    fn_map = {s: _band_stat_fn(s) for s in stats}

    records = []
    for _, poly_row in polygons.iterrows():
        mask = geometry_mask([poly_row.geometry], out_shape=(height, width),
                             transform=transform, invert=True)
        rec = {id_col: poly_row[id_col]}
        for b in range(n_bands):
            band_pixels = arr[b][mask].astype(float)
            for stat in stats:
                rec[f"{band_names[b]}_{stat}"] = float(fn_map[stat](band_pixels)) if band_pixels.size else np.nan
        records.append(rec)

    result = pd.DataFrame(records)

    extra_cols = [c for c in polygons.columns if c not in (id_col, polygons.geometry.name)]
    if extra_cols:
        result = result.merge(polygons[[id_col] + extra_cols], on=id_col)

    return result


def vi_by_plot(raster, transform, polygons, wl, crs=None, id_col=None,
               index=None, gdf_out=False, band_names=None):
    """Calculate vegetation indices per field plot.

    Combines :func:`extract_by_plot` and
    :func:`hsdar_py.vegetation_indices.vegetation_indices`: extracts mean
    band reflectance within each polygon, then computes vegetation indices
    per plot. This is the typical workflow for summarising drone/airborne/
    satellite imagery over ground-truth field plots or management zones.

    Parameters
    ----------
    raster, transform, polygons, crs, id_col, band_names : see
        :func:`extract_by_plot`
    wl : array-like
        Wavelengths (nm) of each raster band, in band order. Required.
    index : list of str, optional
        Vegetation index names to compute; `None` computes all available.
    gdf_out : bool
        If `True`, returns a `geopandas.GeoDataFrame` (indices joined back
        onto the plot polygons, useful for mapping) instead of a plain
        `pandas.DataFrame`.

    Returns
    -------
    pandas.DataFrame (or GeoDataFrame if `gdf_out=True`) with one row per
    plot, the mean per-band reflectance, and one column per vegetation index.
    """
    import geopandas as gpd

    if wl is None:
        raise ValueError("`wl` (band wavelengths, nm) is required to compute vegetation indices.")

    if isinstance(polygons, str):
        polygons = gpd.read_file(polygons)
    if id_col is None:
        polygons = polygons.copy()
        polygons["plot_id"] = range(1, len(polygons) + 1)
        id_col = "plot_id"

    band_means = extract_by_plot(raster, transform, polygons, crs=crs, id_col=id_col,
                                 stats=("mean",), wl=wl, band_names=band_names)
    band_cols = [c for c in band_means.columns if c.endswith("_mean")]
    refl_mat = band_means[band_cols].to_numpy(dtype=float)

    vi = vegetation_indices(wavelengths=np.asarray(wl, dtype=float), reflectance=refl_mat, index=index)
    vi_df = pd.DataFrame(vi)

    out = pd.concat([band_means[[id_col] + band_cols].reset_index(drop=True),
                     vi_df.reset_index(drop=True)], axis=1)

    if gdf_out:
        out = gpd.GeoDataFrame(polygons[[id_col, polygons.geometry.name]].merge(out, on=id_col))

    return out

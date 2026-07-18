# Visualization helpers for hsdar-py (optional, requires matplotlib)

import numpy as np

from .vegetation_indices import vegetation_indices


def _check_mpl():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for plotting. Install with "
            "`pip install hsdar-py[plotting]`."
        ) from e


def plot_spectrum(wavelengths, reflectance, ax=None, **kwargs):
    """Plot a single reflectance spectrum."""
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    ax.plot(wavelengths, reflectance, **kwargs)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.grid(True, alpha=0.3)
    return ax


def plot_canopy_lai(wavelengths, lai_list, refl_fn, ax=None):
    """Plot canopy reflectance curves for a sequence of LAI values."""
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    for lai in lai_list:
        refl = refl_fn(wavelengths, LAI=lai)
        ax.plot(wavelengths, refl, label=f"LAI={lai}")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Canopy reflectance")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_sif(sif_dict, ax=None):
    """Bar plot of SIF peaks (687 and 760 nm)."""
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    keys = list(sif_dict.keys())
    vals = [sif_dict[k] for k in keys]
    ax.bar(keys, vals)
    ax.set_ylabel("SIF (a.u.)")
    ax.set_title("Sun-induced fluorescence peaks")
    return ax


def plot_indices(indices_dict, ax=None):
    """Bar plot of computed vegetation indices."""
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    names = list(indices_dict.keys())
    vals = [float(indices_dict[n]) for n in names]
    ax.bar(names, vals)
    ax.set_ylabel("Index value")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3)
    return ax


# --- Field-workflow visualization: maps, per-plot summaries, composites ---

def plot_field_map(plots_gdf, fill_col, label_col=None, cmap="viridis", ax=None, title=None):
    """Map field plots colored by a vegetation index or band value.

    A publication-ready choropleth map: field plot polygons colored by any
    numeric column (typically a vegetation index from
    :func:`hsdar_py.field_extraction.vi_by_plot`), with optional plot labels.

    Parameters
    ----------
    plots_gdf : geopandas.GeoDataFrame
        Plot polygons with a numeric `fill_col` column.
    fill_col : str
        Column to map to fill color.
    label_col : str, optional
        Column to label each plot with (e.g. plot id).
    cmap : str
        Matplotlib colormap name.
    """
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    plots_gdf.plot(column=fill_col, cmap=cmap, edgecolor="white", linewidth=1.2,
                   legend=True, ax=ax, legend_kwds={"label": fill_col, "shrink": 0.8})

    if label_col is not None:
        for _, row in plots_gdf.iterrows():
            c = row.geometry.centroid
            ax.annotate(str(row[label_col]), (c.x, c.y), ha="center", va="center",
                       color="white", fontweight="bold", fontsize=10)

    ax.set_title(title or f"Field plots - {fill_col}", fontweight="bold")
    ax.set_axis_off()
    return ax


def plot_vi_by_plot(vi_df, index_col, id_col="plot_id", sort=True, cmap="viridis", ax=None):
    """Compare a vegetation index across field plots (bar chart).

    Parameters
    ----------
    vi_df : pandas.DataFrame or geopandas.GeoDataFrame
        One row per plot, as returned by
        :func:`hsdar_py.field_extraction.vi_by_plot`.
    index_col : str
        Vegetation index column to plot.
    id_col : str
        Plot identifier column (x-axis).
    sort : bool
        Sort plots by index value (descending)?
    """
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))

    df = vi_df[[id_col, index_col]].copy()
    if sort:
        df = df.sort_values(index_col, ascending=False)

    norm_vals = (df[index_col] - df[index_col].min()) / (df[index_col].max() - df[index_col].min() + 1e-12)
    colors = plt.get_cmap(cmap)(norm_vals)

    ax.bar(df[id_col].astype(str), df[index_col], color=colors)
    ax.set_xlabel("Plot")
    ax.set_ylabel(index_col)
    ax.set_title(f"{index_col} by field plot", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_rgb_composite(array, band_names, r=None, g=None, b=None, plots_gdf=None,
                       transform=None, ax=None, title="False-color composite"):
    """RGB / false-color composite of a multi-band raster array.

    Renders a 3-band composite (true color or false color, e.g.
    NIR-Red-Green) with each band independently stretched (2nd-98th
    percentile) for display.

    Parameters
    ----------
    array : ndarray (n_bands, height, width)
    band_names : list of str
        Name of each band/layer, in array order.
    r, g, b : str or int, optional
        Band names or indices for the red/green/blue channels. Defaults to
        a false-color NIR composite if "nir"/"red"/"green" bands are present.
    plots_gdf : geopandas.GeoDataFrame, optional
        Plot polygons to overlay; requires `transform` to align pixel and
        map coordinates.
    transform : rasterio.Affine, optional
        Affine transform, used only when overlaying `plots_gdf`.
    """
    plt = _check_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    if r is None or g is None or b is None:
        if all(n in band_names for n in ("nir", "red", "green")):
            r, g, b = "nir", "red", "green"
        else:
            r, g, b = band_names[-1], band_names[0], band_names[min(1, len(band_names) - 1)]

    def band_idx(x):
        return band_names.index(x) if isinstance(x, str) else x

    def stretch(x):
        lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
        return np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)

    rgb = np.dstack([stretch(array[band_idx(r)]), stretch(array[band_idx(g)]), stretch(array[band_idx(b)])])
    ax.imshow(rgb)
    ax.set_title(title, fontweight="bold")
    ax.set_axis_off()
    ax.text(0.01, 1.02, f"R={r}  G={g}  B={b}", transform=ax.transAxes, fontsize=9)

    if plots_gdf is not None and transform is not None:
        import rasterio
        from rasterio import Affine

        affine_transform = transform if isinstance(transform, Affine) else Affine(*transform)
        for geom in plots_gdf.geometry:
            xs, ys = geom.exterior.xy
            rows, cols = rasterio.transform.rowcol(affine_transform, list(xs), list(ys))
            ax.plot(list(cols) + [cols[0]], list(rows) + [rows[0]], color="white", linewidth=1.5)

    return ax



"""
Field workflow: real Sentinel-2 imagery + real plot shapefile.

Uses two datasets bundled with hsdar-py, both from the SVREC dry bean
breeding trial (Michigan State University, 2022 season):

1. **Plot boundaries** (real shapefile, CC BY 4.0):
   Volpato, L., Wright, E., & Gomez, F. (2023). Digital Phenotyping in
   Plant Breeding... Zenodo. https://doi.org/10.5281/zenodo.7922584

2. **Sentinel-2A surface reflectance** (real 5-band GeoTIFF, 10 m,
   2022-09-29, 3.8% cloud cover):
   Copernicus Sentinel-2A L2A, accessed via Microsoft Planetary Computer.
   Free under the Copernicus Sentinel Data Policy.

Key real-world observation: the individual breeding row plots (0.93 m wide)
are smaller than a single Sentinel-2 pixel (10 m x 10 m). Meaningful
plot-scale analysis at this scale requires drone/airborne imagery. At
Sentinel-2 resolution, this workflow demonstrates **block-level** (replicate-
level) analysis, where each block covers ~43 m x 45 m (~20 S2 pixels).
The low measured NDVI (~0.09) reflects late-season dry-bean senescence
(harvest in September-October) and soil-background mixing -- both physically
expected effects that validate the measurement.
"""

from importlib import resources
import numpy as np
import geopandas as gpd
import rasterio
from shapely.ops import unary_union

from hsdar_py.field_extraction import vi_by_plot
from hsdar_py.visualization import plot_field_map, plot_vi_by_plot, plot_rgb_composite


def load_bundled_data():
    """Load the real shapefile and Sentinel-2 GeoTIFF bundled with hsdar-py."""
    shp_path = str(resources.files("hsdar_py.data").joinpath(
        "dry_bean_plots", "SVREC_final_plot_7m.shp"))
    tif_path = str(resources.files("hsdar_py.data").joinpath(
        "sentinel2_svrec", "sentinel2_svrec_2022_s2a.tif"))

    plots = gpd.read_file(shp_path)

    with rasterio.open(tif_path) as src:
        array = src.read()
        transform = src.transform
        crs = str(src.crs)
        tags = src.tags()
        band_names = tags["bands"].split(",")
        wavelengths = [int(w) for w in tags["wavelengths_nm"].split(",")]

    return plots, array, transform, crs, band_names, wavelengths


def build_rep_blocks(plots):
    """Dissolve individual row plots into 4 convex-hull replicate blocks.

    Individual breeding plots (0.93 m wide) are sub-pixel at Sentinel-2
    resolution (10 m). Convex-hull blocks per replicate (~43 m x 45 m)
    contain enough pixels for meaningful S2 extraction.
    """
    blocks = []
    for rep in sorted(plots["REP"].unique()):
        sub = plots[plots["REP"] == rep]
        hull = unary_union(sub.geometry).convex_hull
        blocks.append({"block_id": rep, "geometry": hull})
    return gpd.GeoDataFrame(blocks, crs=plots.crs)


def main():
    plots, array, transform, crs, band_names, wl = load_bundled_data()
    print(f"Loaded {len(plots)} real plots from SVREC 2022 dry bean trial")
    print(f"Sentinel-2: {array.shape} | CRS: {crs} | bands: {band_names}")

    # --- Block-level S2 VI extraction -----------------------------------
    rep_blocks = build_rep_blocks(plots)
    print(f"\nDissolving into {len(rep_blocks)} replicate blocks for S2 extraction")

    vi = vi_by_plot(array, transform, rep_blocks, wl=wl, crs=crs,
                    id_col="block_id", index=["NDVI", "GNDVI", "NDRE"],
                    gdf_out=True, band_names=band_names)

    print("\nReal Sentinel-2 VI per replicate block:")
    print(vi[["block_id", "NDVI", "GNDVI", "NDRE"]].to_string(index=False))
    print(f"\nMean NDVI={vi['NDVI'].mean():.3f}  (low = late-season senescence + "
          "soil mixing at 10 m resolution; both physically expected)")

    # --- Visualizations --------------------------------------------------
    import matplotlib.pyplot as plt

    # 1. False-color composite (NIR-Red-Green) with all plot outlines
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    plot_rgb_composite(array, band_names, r="nir", g="red", b="green",
                       plots_gdf=plots, transform=transform, ax=ax1,
                       title="Sentinel-2 NIR-Red-Green, SVREC 29-Sep-2022")
    fig1.savefig("s2_false_color_svrec.png", dpi=120, bbox_inches="tight")
    print("\nSaved s2_false_color_svrec.png")

    # 2. NDVI choropleth per replicate block
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    plot_field_map(vi, fill_col="NDVI",
                   title="Real S2 NDVI by replicate block (Sep 2022)", ax=ax2)
    fig2.savefig("s2_ndvi_blocks.png", dpi=120, bbox_inches="tight")
    print("Saved s2_ndvi_blocks.png")

    # 3. Bar chart
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    plot_vi_by_plot(vi, index_col="NDVI", id_col="block_id", ax=ax3)
    fig3.savefig("s2_ndvi_bar.png", dpi=120, bbox_inches="tight")
    print("Saved s2_ndvi_bar.png")


if __name__ == "__main__":
    main()

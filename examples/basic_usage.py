# hsdar-py Python Package - Basic Usage Examples
# ==============================================
# Install: pip install hsdar-py
# Or: pip install -e D:/opencode_hub/Hsdar_py

import numpy as np
import pandas as pd
import hsdar_py
from hsdar_py.models import prospect, prosail, scope

# 1. PROSPECT Leaf Optical Properties
# -----------------------------------
# Simulate leaf reflectance and transmittance
spec = prospect(N=1.5, Cab=40, Car=10, Cw=0.01, Cm=0.009)
print("PROSPECT output:")
print(f"  Wavelengths: {spec['wavelength'].shape}")
print(f"  Reflectance range: {spec['reflectance'].min():.4f} - {spec['reflectance'].max():.4f}")
print(f"  Transmittance range: {spec['transmittance'].min():.6f} - {spec['transmittance'].max():.4f}")

# PROSPECT-D with anthocyanins
spec_d = prospect(N=1.5, Cab=45, Car=12, Cw=0.012, Cm=0.01, ant=2, version="PROSPECT-D")
print(f"\nPROSPECT-D reflectance range: {spec_d['reflectance'].min():.4f} - {spec_d['reflectance'].max():.4f}")

# 2. PROSAIL Canopy Reflectance
# -----------------------------
# Simulate canopy reflectance
canopy = prosail(LAI=3.0, Cab=40, Car=10, Cw=0.01, Cm=0.009,
                 p=1.0, rsoil="autommean", L=0.5, h=0.1, s=30)
print(f"\nPROSAIL output:")
print(f"  Reflectance range: {canopy['reflectance'].min():.4f} - {canopy['reflectance'].max():.4f}")
print(f"  Transmittance range: {canopy['transmittance'].min():.6f} - {canopy['transmittance'].max():.4f}")

# Compare multiple LAI values
lai_values = [0.5, 1, 2, 3, 5]
print("\nLAI comparison:")
for lai in lai_values:
    can = prosail(LAI=lai, Cab=40, Cw=0.01)
    print(f"  LAI={lai}: refl={can['reflectance'].min():.4f}-{can['reflectance'].max():.4f}")

# 3. SCOPE Model (Radiative Transfer + Fluorescence + Photosynthesis)
# --------------------------------------------------------------------
scope_out = scope(LAI=3, Cab=45, Cw=0.015, vmax=80, Jmax=120)
print(f"\nSCOPE output:")
print(f"  Reflectance range: {scope_out['reflectance'].min():.4f} - {scope_out['reflectance'].max():.4f}")
print(f"  Fluorescence range: {scope_out['fluorescence'].min():.6f} - {scope_out['fluorescence'].max():.6f}")
print(f"  GPP: {scope_out['GPP']:.6f}")
print(f"  SIF_760: {scope_out['SIF']['SIF_760']:.6f}")
print(f"  SIF_687: {scope_out['SIF']['SIF_687']:.6f}")

# Compare healthy vs stressed vegetation
healthy = scope(LAI=3, Cab=45, Cw=0.015, vmax=80, Jmax=120)
stressed = scope(LAI=3, Cab=30, Cw=0.005, vmax=50, Jmax=80)
print(f"\nHealthy GPP: {healthy['GPP']:.4f}, Stressed GPP: {stressed['GPP']:.4f}")
print(f"Healthy SIF_760: {healthy['SIF']['SIF_760']:.4f}, Stressed SIF_760: {stressed['SIF']['SIF_760']:.4f}")

# 4. Vegetation Indices
# ---------------------
# From DataFrame (single spectrum)
wl = np.arange(400, 2501, 1)
ref = np.random.uniform(0.05, 0.5, len(wl))
df = pd.DataFrame({'wavelength': wl, 'reflectance': ref})
vi = hsdar_py.vegetation_indices(data=df)
print("\nVegetation Indices (single spectrum):")
for k, v in vi.items():
    print(f"  {k}: {v:.4f}")

# From DataFrame (multiple samples - wide format)
df_wide = pd.DataFrame({f'sample_{i}': np.random.uniform(0.05, 0.5, len(wl)) for i in range(3)})
df_wide['wavelength'] = wl
vi_multi = hsdar_py.vegetation_indices(data=df_wide)
print("\nVegetation Indices (3 samples):")
for k, v in vi_multi.items():
    print(f"  {k}: {v}")

# From arrays (single spectrum)
vi_arr = hsdar_py.vegetation_indices(wavelengths=wl, reflectance=ref)
print("\nVegetation Indices (array input):")
for k, v in vi_arr.items():
    print(f"  {k}: {v:.4f}")

# 5. Parse Hyperspectral Data (ENVI, GeoTIFF, NetCDF, HDF5)
# ---------------------------------------------------------
# Note: Requires optional dependencies (rioxarray, netCDF4, h5py, rasterio)
# cube = hsdar_py.parse_hypercube("path/to/file.hdr")  # ENVI
# cube = hsdar_py.parse_hypercube("path/to/file.tif")  # GeoTIFF
# cube = hsdar_py.parse_hypercube("path/to/file.nc")   # NetCDF
# cube = hsdar_py.parse_hypercube("path/to/file.h5")   # HDF5

# 6. Advanced: Stress Sensitivity Analysis
# -----------------------------------------
# Simulate spectral response to drought/heat stress
cab_vals = np.arange(20, 65, 5)
cw_vals = np.linspace(0.002, 0.02, 9)

# Generate response surface
response = []
for cab in cab_vals:
    for cw in cw_vals:
        can = prosail(Cab=cab, Cw=cw)
        # Calculate NDVI
        wl = can['wavelength']
        refl = can['reflectance']
        idx_nir = np.argmin(np.abs(wl - 800))
        idx_red = np.argmin(np.abs(wl - 670))
        ndvi = (refl[idx_nir] - refl[idx_red]) / (refl[idx_nir] + refl[idx_red])
        response.append({'Cab': cab, 'Cw': cw, 'NDVI': ndvi})

response_df = pd.DataFrame(response)
print("\nNDVI Response Surface (first 10 rows):")
print(response_df.head(10).to_string())

# Pivot for heatmap plotting
pivot = response_df.pivot(index='Cab', columns='Cw', values='NDVI')
print(f"\nNDVI range: {pivot.values.min():.3f} - {pivot.values.max():.3f}")

# Plot (requires matplotlib)
# import matplotlib.pyplot as plt
# plt.figure(figsize=(8, 6))
# plt.contourf(pivot.columns, pivot.index, pivot.values, levels=20, cmap='RdYlGn')
# plt.colorbar(label='NDVI')
# plt.xlabel('Water Content (cm)')
# plt.ylabel('Chlorophyll (ug/cm2)')
# plt.title('NDVI Response to Chlorophyll and Water Content')
# plt.show()

print("\nAll examples completed successfully!")

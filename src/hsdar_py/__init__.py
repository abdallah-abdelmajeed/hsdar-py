# High-Spectral Data Analysis and Rendering Package

__version__ = "1.0.0"
__author__ = "Abdallah Abdelmajeed"
__email__ = "abdallah.abdelmajeed@up.poznan.pl"
__status__ = "Production"

# Core models
from .models import prospect, LeafSpectrum, prosail, scope

# Vegetation indices
from .vegetation_indices import vegetation_indices

# Field workflow: zonal extraction and per-plot vegetation indices (optional,
# requires geopandas/rasterio/shapely)
try:
    from .field_extraction import simulate_field_raster, extract_by_plot, vi_by_plot
    _FIELD_EXTRACTION_AVAILABLE = True
except ImportError:
    _FIELD_EXTRACTION_AVAILABLE = False

# Visualization (optional)
try:
    from .visualization import (
        plot_spectrum, plot_canopy_lai, plot_sif, plot_indices,
        plot_field_map, plot_vi_by_plot, plot_rgb_composite
    )
    _VISUALIZATION_AVAILABLE = True
except ImportError:
    _VISUALIZATION_AVAILABLE = False

__all__ = [
    'prospect', 'LeafSpectrum', 'prosail', 'scope',
    'vegetation_indices',
]

if _FIELD_EXTRACTION_AVAILABLE:
    __all__ += ['simulate_field_raster', 'extract_by_plot', 'vi_by_plot']

if _VISUALIZATION_AVAILABLE:
    __all__ += ['plot_spectrum', 'plot_canopy_lai', 'plot_sif', 'plot_indices',
                'plot_field_map', 'plot_vi_by_plot', 'plot_rgb_composite']
"""
Python unit tests for hsdar-py package
"""
import pytest
import numpy as np

# Import modules to test
from hsdar_py.models.prospect import prospect
from hsdar_py.models.prosail import prosail, sail_canopy_reflectance
from hsdar_py.models.scope import scope, calculate_fluorescence


class TestPROSPECT:
    """Tests for PROSPECT leaf model"""
    
    def test_prospect_default_params(self):
        """Test PROSPECT with default parameters"""
        wavelengths, reflectance, transmittance = prospect()
        
        assert len(wavelengths) == 2101  # 400-2500 nm at 1nm
        assert len(reflectance) == len(wavelengths)
        assert len(transmittance) == len(wavelengths)
    
    def test_prospect_chlorophyll_effect(self):
        """Test that higher chlorophyll reduces reflectance at 680nm"""
        wl, refl_low, _ = prospect(Cab=20, wavelengths=np.arange(400, 901, 5))
        _, refl_high, _ = prospect(Cab=60, wavelengths=np.arange(400, 901, 5))
        
        # Find 680nm index
        idx_680 = np.argmin(np.abs(wl - 680))
        
        # Higher chlorophyll should have lower reflectance in red region
        assert refl_high[idx_680] < refl_low[idx_680]
    
    def test_prospect_bounds(self):
        """Test that reflectance and transmittance are in valid range"""
        wavelengths, reflectance, transmittance = prospect()
        
        assert np.all(reflectance >= 0) and np.all(reflectance <= 1)
        assert np.all(transmittance >= 0) and np.all(transmittance <= 1)
    
    def test_prospect_water_effect(self):
        """Test water absorption in NIR region"""
        wl, refl_dry, _ = prospect(Cw=0.001, wavelengths=np.arange(800, 1001, 5))
        _, refl_wet, _ = prospect(Cw=0.05, wavelengths=np.arange(800, 1001, 5))
        
        # Higher water content should lower NIR reflectance
        assert np.mean(refl_wet) < np.mean(refl_dry)

    def test_prospect_realistic_magnitude(self):
        """Regression test: reflectance magnitude should match known leaf optics.

        A generalized-plate-model bug previously produced reflectance ~0.4-0.7
        across the whole spectrum (dominated by an incorrect surface Fresnel
        term), instead of the characteristic low reflectance in the
        chlorophyll absorption bands and a high NIR plateau. See
        Jacquemoud & Baret (1990) / Feret et al. (2017) for expected ranges.
        """
        wl, refl, _ = prospect(N=1.5, Cab=40, Car=8, Cw=0.01, Cm=0.009)

        idx_450 = np.argmin(np.abs(wl - 450))  # blue absorption
        idx_670 = np.argmin(np.abs(wl - 670))  # red absorption
        idx_550 = np.argmin(np.abs(wl - 550))  # green peak
        idx_800 = np.argmin(np.abs(wl - 800))  # NIR plateau

        assert refl[idx_450] < 0.15
        assert refl[idx_670] < 0.15
        assert refl[idx_800] > 0.30
        # Green peak should sit between the absorption dips and the NIR plateau
        assert refl[idx_670] < refl[idx_550] < refl[idx_800]


class TestPROSAIL:
    """Tests for PROSAIL canopy model"""
    
    def test_sail_default_params(self):
        """Test SAIL with default parameters"""
        wl = np.arange(400, 901, 5)
        reflectance = sail_canopy_reflectance(wl, LAI=3.0)
        
        assert len(reflectance) == len(wl)
        assert np.all(reflectance >= 0) and np.all(reflectance <= 1)
    
    def test_sail_lai_effect(self):
        """Test that higher LAI changes canopy reflectance"""
        wl = np.arange(400, 901, 5)
        # Use explicit leaf parameters to ensure consistent behavior
        refl_low_lai = sail_canopy_reflectance(wl, LAI=1.0, rsoil=0.3)
        refl_high_lai = sail_canopy_reflectance(wl, LAI=5.0, rsoil=0.3)
        
        # With higher LAI, the canopy reflectance should approach leaf reflectance
        # and differ from soil-dominated low-LAI case
        assert not np.allclose(refl_high_lai, refl_low_lai)
    
    def test_sail_soil_reflectance(self):
        """Test soil reflectance effect"""
        wl = np.arange(400, 901, 5)
        refl_dark_soil = sail_canopy_reflectance(wl, LAI=1.0, rsoil=0.1)
        refl_bright_soil = sail_canopy_reflectance(wl, LAI=1.0, rsoil=0.5)
        
        # Brighter soil should increase canopy reflectance
        assert np.mean(refl_bright_soil) > np.mean(refl_dark_soil)

    def test_prosail_lai_nir_red_relationship(self):
        """Regression test: NIR should increase and red should decrease with LAI.

        A previous ad hoc 2-stream approximation of SAIL got this backwards
        in places (e.g. tied soil reflectance directly to LAI). The correct
        4SAIL model should show the classic saturating relationship: canopy
        NIR reflectance increases with LAI, red decreases, both saturating
        at high LAI.
        """
        from hsdar_py.models.prosail import prosail

        lai_values = [0.5, 2, 4, 8]
        nir, red = [], []
        for lai in lai_values:
            c = prosail(LAI=lai, Cab=40, Car=8, Cw=0.01, Cm=0.009)
            wl = c["wavelength"]
            nir.append(c["reflectance"][np.argmin(np.abs(wl - 800))])
            red.append(c["reflectance"][np.argmin(np.abs(wl - 670))])

        assert all(n2 >= n1 for n1, n2 in zip(nir, nir[1:]))
        assert all(r2 <= r1 for r1, r2 in zip(red, red[1:]))


class TestSCOPE:
    """Tests for SCOPE coupled model"""
    
    def test_scope_default_params(self):
        """Test SCOPE with default parameters"""
        result = scope()
        
        assert 'wavelength' in result
        assert 'reflectance' in result
        assert 'fluorescence' in result
        assert 'SIF' in result
    
    def test_scope_sif_output(self):
        """Test SIF output structure"""
        result = scope(Cab=45, LAI=3.0)
        
        assert 'SIF_687' in result['SIF']
        assert 'SIF_760' in result['SIF']
        assert result['SIF']['SIF_687'] > 0
    
    def test_scope_gpp_positive(self):
        """Test that GPP is positive for healthy vegetation"""
        result = scope(Cab=45, LAI=3.0, vmax=80)
        
        assert result['GPP'] > 0
    
    def test_scope_stress_response(self):
        """Test that stress reduces GPP"""
        healthy = scope(Cab=45, LAI=3.0)
        stressed = scope(Cab=20, LAI=3.0)
        
        assert healthy['GPP'] > stressed['GPP']


class TestFluorescence:
    """Tests for fluorescence calculations"""
    
    def test_fluorescence_red_peak(self):
        """Test that fluorescence peaks at 685nm"""
        wavelengths = np.arange(400, 901, 5)
        fluor = calculate_fluorescence(wavelengths, Cab=40, Car=10, ant=0, Rd=1.5, Jmax=120, Tleaf=298)
        
        # Red fluorescence should be positive
        assert fluor['SIF_687'] > 0
    
    def test_fluorescence_temperature_effect(self):
        """Test temperature effect on fluorescence"""
        wavelengths = np.arange(400, 901, 5)
        fluor_cold = calculate_fluorescence(wavelengths, Tleaf=283, Cab=40, Car=10, ant=0, Rd=1.5, Jmax=120)  # 10°C
        fluor_warm = calculate_fluorescence(wavelengths, Tleaf=308, Cab=40, Car=10, ant=0, Rd=1.5, Jmax=120)  # 35°C
        
        # Higher temperature should increase fluorescence (simplified)
        assert fluor_warm['SIF_687'] >= fluor_cold['SIF_687']


class TestIntegration:
    """Integration tests for full workflows"""
    
    def test_prospect_prosail_chain(self):
        """Test PROSPECT -> PROSAIL workflow"""
        wl, refl, trans = prospect(Cab=40, wavelengths=np.arange(400, 901, 5))
        canopy_refl = sail_canopy_reflectance(wl, LAI=3.0)
        
        assert len(canopy_refl) == len(wl)
    
    def test_scope_energy_balance(self):
        """Test that total energy is conserved"""
        result = scope(Cab=40, LAI=3.0)
        
        # Reflectance + transmittance + fluorescence should be <= 1
        total = result['reflectance'] + result['transmittance'] + result['fluorescence']
        assert np.all(total <= 1.01)  # Small tolerance for numerical errors


class TestFieldExtraction:
    """Tests for the shapefile/raster zonal-extraction field workflow."""

    def test_simulate_field_raster_shape(self):
        from hsdar_py import simulate_field_raster
        demo = simulate_field_raster(n_plots_x=3, n_plots_y=2, plot_size_px=10)
        assert demo["array"].shape == (6, 20, 30)
        assert len(demo["plots"]) == 6
        assert not np.any(np.isnan(demo["array"]))

    def test_extract_by_plot_matches_pixels(self):
        """Regression test: zonal means should match the known per-plot
        simulated value, not NaN or a mismatched region.

        A previous bug swapped the affine transform argument order
        (rasterio.Affine is (xres, 0, xmin, 0, -yres, ymax), not
        (xmin, xres, 0, ymax, 0, -yres)), which silently misaligned pixel
        row/col lookups and made every zonal extraction return NaN.
        """
        from hsdar_py import simulate_field_raster
        from hsdar_py.field_extraction import extract_by_plot

        demo = simulate_field_raster(n_plots_x=2, n_plots_y=2, plot_size_px=10, noise_sd=0.0)
        wl = list(demo["bands"].values())
        stats = extract_by_plot(demo["array"], demo["transform"], demo["plots"],
                                crs=demo["crs"], id_col="plot_id", stats=("mean",), wl=wl)

        assert not stats.filter(like="_mean").isna().any().any()
        # Noise-free simulation: zonal mean should equal the exact simulated
        # band value for every plot/band.
        band_names = [f"b{round(w)}nm" for w in wl]
        for b in range(demo["array"].shape[0]):
            expected = demo["array"][b][0, 0]  # constant within a noise-free plot
            actual = stats[f"{band_names[b]}_mean"].iloc[0]
            assert abs(actual - expected) < 1e-9

    def test_vi_by_plot_correlates_with_lai(self):
        from hsdar_py import simulate_field_raster
        from hsdar_py.field_extraction import vi_by_plot

        # Hold Cab/Cw nearly constant across plots so LAI is the dominant
        # source of variation (with all three varying independently and
        # only a handful of plots, the NDVI-LAI correlation is not
        # guaranteed to be strong/positive).
        demo = simulate_field_raster(n_plots_x=4, n_plots_y=3, plot_size_px=10, noise_sd=0.0,
                                     cab_range=(38, 42), cw_range=(0.009, 0.011))
        wl = list(demo["bands"].values())
        vi = vi_by_plot(demo["array"], demo["transform"], demo["plots"], wl=wl,
                        id_col="plot_id", index=["NDVI"])
        merged = vi.merge(demo["plots"][["plot_id", "LAI"]], on="plot_id")
        assert np.corrcoef(merged["NDVI"], merged["LAI"])[0, 1] > 0.5


class TestFvCB:
    """Regression tests for the Farquhar-von Caemmerer-Berry photosynthesis model."""

    def test_gpp_positive_and_healthy_greater_than_stressed(self):
        """Regression test: healthy (higher Cab) should give higher GPP than
        stressed (lower Cab) via the APAR -> J -> Aj -> GPP chain."""
        from hsdar_py.models.scope import scope
        healthy = scope(Cab=45, LAI=3.0)
        stressed = scope(Cab=20, LAI=3.0)
        assert healthy['GPP'] > 0
        assert healthy['GPP'] > stressed['GPP']

    def test_gpp_has_optimum_temperature_response(self):
        """Regression test: a previous simplified LUE placeholder had NO
        temperature dependence. The FvCB model (Bernacchi et al. 2001;
        Medlyn et al. 2002 peaked Arrhenius for Jmax) should show GPP
        increasing from cool temperatures to an optimum near 25-35C,
        then declining at high temperature."""
        from hsdar_py.models.scope import scope
        temps_C = [10, 25, 30, 45]
        gpp = [scope(Cab=45, LAI=3, Tleaf=tc + 273.15)['GPP'] for tc in temps_C]
        assert gpp[1] > gpp[0]   # 25C > 10C
        assert gpp[3] < gpp[2]   # 45C < 30C (past the optimum)

    def test_gpp_increases_with_co2(self):
        """FvCB A-Ci response: GPP should increase monotonically and
        saturate (diminishing returns) with rising CO2."""
        from hsdar_py.models.scope import scope
        co2_vals = [200, 400, 800, 1600]
        gpp = [scope(Cab=45, LAI=3, CO2=c)['GPP'] for c in co2_vals]
        assert all(b > a for a, b in zip(gpp, gpp[1:]))
        assert (gpp[3] - gpp[2]) < (gpp[1] - gpp[0])  # saturation

    def test_scope_returns_fvcb_detail(self):
        """scope() should expose full FvCB detail under 'photosynthesis'
        key, and NEP = GPP - Rd_canopy."""
        from hsdar_py.models.scope import scope
        import numpy as np
        res = scope(Cab=45, LAI=3)
        ps = res['photosynthesis']
        assert {'Ac', 'Aj', 'Agross', 'Anet', 'Rd'} <= set(ps.keys())
        assert res['GPP'] == min(ps['Ac'], ps['Aj'])
        np.testing.assert_allclose(res['NEP'], res['GPP'] - res['Rd_canopy'], atol=1e-10)


class TestScopeFourSail:
    """Regression tests: SCOPE's canopy RT now reuses the fixed 4SAIL engine."""

    def test_scope_sif_increases_and_saturates_with_lai(self):
        """A previous ad hoc canopy fluorescence-escape formula has been
        replaced by the 4SAIL "gamma" factors (Verhoef 2007). Canopy SIF
        should increase with LAI and saturate at high LAI.
        """
        from hsdar_py.models.scope import scope

        sif_760 = [scope(LAI=lai, Cab=40)['SIF']['SIF_760'] for lai in (0.5, 1, 3, 6)]
        assert all(b >= a for a, b in zip(sif_760, sif_760[1:]))
        assert (sif_760[3] - sif_760[2]) < (sif_760[1] - sif_760[0])

    def test_scope_reflectance_matches_prosail(self):
        """scope() and prosail() should share the same 4SAIL engine and
        agree exactly on canopy reflectance for equivalent parameters."""
        from hsdar_py.models.scope import scope
        from hsdar_py.models.prosail import prosail
        import numpy as np

        # Python scope() doesn't expose sun/view geometry (unlike R's);
        # it always uses tts=30, tto=0, psi=0 internally.
        sc = scope(LAI=3.0, Cab=40, Car=8, Cw=0.01, Cm=0.009, s=0.0, h=0.1, rsoil=1.0)
        ps = prosail(LAI=3.0, Cab=40, Car=8, Cw=0.01, Cm=0.009,
                    LIDFa=0.0, TypeLidf=2, hspot=0.1, tts=30, tto=0, psi=0,
                    rsoil=1.0, psoil=0.5)
        np.testing.assert_allclose(sc['reflectance'], ps['reflectance'], atol=1e-8)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
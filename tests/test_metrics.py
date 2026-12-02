"""
Tests for metrics and physical property utilities.

Tests cover:
- PhysicalProperty class for property metadata
- Property name lookup
- Unit formatting (LaTeX and plain text)
"""

import pytest


class TestPhysicalProperty:
    """Tests for PhysicalProperty metadata class."""

    def test_property_creation(self):
        """Test PhysicalProperty object creation."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("bp")

        assert prop.prop == "bp"
        assert prop.name is not None
        assert prop.metric is not None
        assert prop.text_metric is not None

    def test_enthalpy_property(self):
        """Test enthalpy property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("h")

        assert prop.name == "Enthalpy"
        assert "kJ" in prop.metric
        assert "mol" in prop.metric
        assert prop.text_metric == "kJ/mol"

    def test_gibbs_energy_property(self):
        """Test Gibbs free energy property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("g")

        assert prop.name == "Gibbs Free Energy"
        assert "kJ" in prop.metric
        assert prop.text_metric == "kJ/mol"

    def test_standard_enthalpy_property(self):
        """Test standard enthalpy of formation metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("h298")

        assert prop.name == "Standard Enthalpy of Formation"
        assert prop.text_metric == "kJ/mol"

    def test_entropy_property(self):
        """Test entropy property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("s")

        assert prop.name == "Entropy"
        assert "J" in prop.metric
        assert "K" in prop.metric
        assert prop.text_metric == "J/mol.K"

    def test_heat_capacity_property(self):
        """Test heat capacity property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("cp")

        assert prop.name == "Heat Capacity"
        assert prop.text_metric == "J/mol.K"

    def test_boiling_point_property(self):
        """Test boiling point property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("bp")

        assert prop.name == "Boiling Point"
        assert prop.metric == "K"
        assert prop.text_metric == "K"

    def test_critical_temperature_property(self):
        """Test critical temperature property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("tc")

        assert prop.name == "Critical Temperature"
        assert prop.metric == "K"
        assert prop.text_metric == "K"

    def test_critical_pressure_property(self):
        """Test critical pressure property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("pc")

        assert prop.name == "Critical Pressure"
        assert prop.metric == "bar"
        assert prop.text_metric == "bar"

    def test_dynamic_viscosity_property(self):
        """Test dynamic viscosity property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("mu")

        assert prop.name == "Dynamic Viscosity"
        assert prop.metric == "Pa.s"
        assert prop.text_metric == "Pa.s"

    def test_acentric_factor_property(self):
        """Test acentric factor property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("af")

        assert prop.name == "Acentric Factor"
        assert prop.metric == "-"
        assert prop.text_metric == "-"

    def test_kinematic_viscosity_property(self):
        """Test kinematic viscosity property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("nu")

        assert prop.name == "Kinematic Viscosity"
        assert "m" in prop.metric
        assert prop.text_metric == "m2/s"

    def test_surface_tension_property(self):
        """Test surface tension property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("st")

        assert prop.name == "Surface Tension"
        assert "N" in prop.metric
        assert prop.text_metric == "N/m"

    def test_activation_energy_property(self):
        """Test activation energy property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("ea")

        assert prop.name == "Activation Energy"
        assert "kJ" in prop.metric
        assert prop.text_metric == "kJ/mol"

    def test_unknown_property(self):
        """Test unknown property returns prop string as name."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("unknown_prop")

        assert prop.name == "unknown_prop"
        assert prop.metric == "-"
        assert prop.text_metric == "-"

    def test_latex_metric_formatting(self):
        """Test that LaTeX metrics contain proper formatting."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        # Enthalpy should have superscript
        prop_h = PhysicalProperty("h")
        assert "$^{-1}$" in prop_h.metric

        # Entropy should have multiple superscripts
        prop_s = PhysicalProperty("s")
        assert "$^{-1}$" in prop_s.metric

    def test_all_properties_consistent(self):
        """Test that all known properties have consistent metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        known_props = ["h", "g", "h298", "s", "cp", "bp", "tc", "pc",
                      "mu", "af", "nu", "st", "ea"]

        for prop_name in known_props:
            prop = PhysicalProperty(prop_name)

            # Name should not be the raw abbreviation (except for unknown)
            assert prop.name != prop_name or prop_name in ["mu", "af", "nu", "st"]

            # Metrics should be non-empty
            assert len(prop.metric) > 0
            assert len(prop.text_metric) > 0


class TestPhysicalPropertyUsage:
    """Tests for PhysicalProperty usage patterns."""

    def test_property_display_string(self):
        """Test creating display strings from property metadata."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("bp")
        display = f"{prop.name}: {prop.text_metric}"

        assert display == "Boiling Point: K"

    def test_property_plot_label(self):
        """Test creating plot labels with LaTeX formatting."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        prop = PhysicalProperty("h")
        label = f"{prop.name} ({prop.metric})"

        assert "Enthalpy" in label
        assert "kJ" in label

    def test_multiple_properties(self):
        """Test creating multiple property instances."""
        from chemperium.postprocessing.metrics import PhysicalProperty

        props = [PhysicalProperty(p) for p in ["h", "s", "cp"]]

        assert len(props) == 3
        assert all(p.name != p.prop for p in props)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

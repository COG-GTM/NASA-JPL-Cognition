"""Tests for the Monte Carlo simulation module."""

import math

import numpy as np
import pytest

from monte_carlo_simulation.mission_reliability import (
    DEEP_SPACE_SUBSYSTEMS,
    FailureMode,
    MissionConfig,
    MissionReliabilitySimulator,
    SubsystemConfig,
)
from monte_carlo_simulation.radiation_environment import (
    RadiationEnvironmentConfig,
    RadiationEnvironmentModel,
)
from monte_carlo_simulation.trajectory_uncertainty import (
    TrajectoryUncertaintyAnalyzer,
)


class TestTrajectoryUncertaintyAnalyzer:
    def test_edl_monte_carlo(self):
        analyzer = TrajectoryUncertaintyAnalyzer(n_samples=200, seed=42)
        result = analyzer.run_edl_monte_carlo()
        assert result.n_samples == 200
        assert len(result.landing_latitude_deg) == 200
        assert len(result.landing_longitude_deg) == 200
        assert result.mean_landing_error_km >= 0
        assert result.success_rate >= 0
        assert result.success_rate <= 1

    def test_orbit_insertion_monte_carlo(self):
        analyzer = TrajectoryUncertaintyAnalyzer(n_samples=200, seed=42)
        result = analyzer.run_orbit_insertion_monte_carlo(
            nominal_delta_v_ms=1000.0,
            target_altitude_km=400.0,
        )
        assert result.n_samples == 200
        assert len(result.landing_altitude_km) == 200
        assert result.success_rate >= 0

    def test_ellipse_dimensions(self):
        analyzer = TrajectoryUncertaintyAnalyzer(n_samples=500, seed=42)
        result = analyzer.run_edl_monte_carlo()
        assert result.percentile_99_ellipse_km[0] >= 0
        assert result.percentile_99_ellipse_km[1] >= 0

    def test_plot_results(self):
        analyzer = TrajectoryUncertaintyAnalyzer(n_samples=200, seed=42)
        result = analyzer.run_edl_monte_carlo()
        fig = analyzer.plot_results(result)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)


class TestMissionReliabilitySimulator:
    def test_reliability_analysis(self):
        sim = MissionReliabilitySimulator(n_samples=500, seed=42)
        result = sim.run_reliability_analysis()
        assert result.n_samples == 500
        assert 0 <= result.mission_success_rate <= 1
        assert result.mean_time_to_first_failure_hours > 0
        assert result.availability > 0
        assert result.availability <= 1

    def test_custom_mission(self):
        sim = MissionReliabilitySimulator(n_samples=200, seed=42)
        config = MissionConfig(
            name="Test Mission",
            duration_hours=365.25 * 24,  # 1 year
            subsystems=DEEP_SPACE_SUBSYSTEMS[:3],
        )
        result = sim.run_reliability_analysis(config)
        assert result.mission_config.name == "Test Mission"
        assert len(result.subsystem_survival_rates) == 3

    def test_subsystem_survival_rates(self):
        sim = MissionReliabilitySimulator(n_samples=500, seed=42)
        result = sim.run_reliability_analysis()
        for name, rate in result.subsystem_survival_rates.items():
            assert 0 <= rate <= 1, f"{name} has invalid survival rate: {rate}"

    def test_matches_per_sample_draw_order(self):
        """Batched draws must equal one rng.exponential/weibull call per unit, per sample."""
        config = MissionConfig(
            name="Draw order",
            duration_hours=10 * 8766,
            subsystems=DEEP_SPACE_SUBSYSTEMS,
        )
        n_samples = 300
        result = MissionReliabilitySimulator(n_samples=n_samples, seed=7).run_reliability_analysis(
            config
        )

        rng = np.random.default_rng(7)
        expected = {sub.name: np.zeros(n_samples) for sub in config.subsystems}
        for i in range(n_samples):
            for sub in config.subsystems:
                times = []
                for _ in range(sub.redundancy_level):
                    if sub.failure_mode in (FailureMode.WEAROUT, FailureMode.THERMAL_CYCLING):
                        scale = sub.mtbf_hours / np.exp(
                            np.log(math.gamma(1 + 1 / sub.weibull_shape))
                        )
                        times.append(float(rng.weibull(sub.weibull_shape) * scale))
                    elif sub.failure_mode == FailureMode.RADIATION_SEE:
                        times.append(float(rng.exponential(1.0 / (1.0 / sub.mtbf_hours))))
                    else:
                        times.append(float(rng.exponential(sub.mtbf_hours)))
                expected[sub.name][i] = max(times)

        for name, times in expected.items():
            np.testing.assert_array_equal(result.first_failure_times[name], times)
        critical = np.column_stack(
            [expected[sub.name] for sub in config.subsystems if sub.is_critical]
        )
        np.testing.assert_array_equal(
            result.mission_lifetime_distribution,
            np.minimum(critical.min(axis=1), config.duration_hours),
        )
        assert result.mission_success_rate == float(
            np.mean(np.all(critical >= config.duration_hours, axis=1))
        )

    def test_plot_results(self):
        sim = MissionReliabilitySimulator(n_samples=200, seed=42)
        result = sim.run_reliability_analysis()
        fig = sim.plot_results(result)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_negative_zero_mtbf_rejected(self):
        config = MissionConfig(
            name="Bad MTBF",
            duration_hours=8766,
            subsystems=[SubsystemConfig("CDH", FailureMode.RANDOM, mtbf_hours=-0.0)],
        )
        with pytest.raises(ValueError, match="scale < 0"):
            MissionReliabilitySimulator(n_samples=10, seed=0).run_reliability_analysis(config)


class TestRadiationEnvironmentModel:
    def test_radiation_analysis(self):
        model = RadiationEnvironmentModel(n_samples=500, seed=42)
        result = model.run_analysis()
        assert result.n_samples == 500
        assert result.mean_total_dose_krad > 0
        assert result.dose_99_percentile_krad >= result.mean_total_dose_krad
        assert result.see_rate_per_day >= 0

    def test_jupiter_environment(self):
        model = RadiationEnvironmentModel(n_samples=200, seed=42)
        config = RadiationEnvironmentConfig(
            environment_type="jupiter",
            mission_duration_years=6.0,
        )
        result = model.run_analysis(config)
        assert result.mean_total_dose_krad > 0

    def test_shielding_reduces_dose(self):
        model = RadiationEnvironmentModel(n_samples=500, seed=42)
        thin_config = RadiationEnvironmentConfig(shielding_thickness_mm_al=1.0)
        thick_config = RadiationEnvironmentConfig(shielding_thickness_mm_al=10.0)
        thin_result = model.run_analysis(thin_config)
        # Re-init to reset RNG
        model2 = RadiationEnvironmentModel(n_samples=500, seed=42)
        thick_result = model2.run_analysis(thick_config)
        assert thick_result.mean_total_dose_krad < thin_result.mean_total_dose_krad

    def test_plot_results(self):
        model = RadiationEnvironmentModel(n_samples=200, seed=42)
        result = model.run_analysis()
        fig = model.plot_results(result)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

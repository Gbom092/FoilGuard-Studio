"""Testes dos modelos de defeito construtivo e do índice de sensibilidade."""

from __future__ import annotations

import numpy as np
import pytest

from construction.leading_edge import apply_leading_edge_defect, bump_shape
from construction.roughness import (
    apply_roughness,
    roughness_levels,
    transition_position,
)
from construction.simulator import (
    DefectCase,
    DefectOutcome,
    ProfileSensitivity,
    aggregate_sensitivity,
    build_robustness_rankings,
    compute_degradation,
    generate_defect_cases,
)
from construction.waviness import apply_waviness, susceptible_region, waviness_shape
from core.config import (
    ConstructionConfig,
    LeadingEdgeConfig,
    MonteCarloConfig,
    RoughnessConfig,
    TrailingGapConfig,
    WavinessConfig,
)
from xfoil.polar import Polar


class TestRoughness:
    """Modelo de rugosidade."""

    def test_zero_amplitude_reproduces_original(self, naca2412):
        result = apply_roughness(naca2412, 0.0, RoughnessConfig())
        assert np.allclose(result.coords, naca2412.coords)

    def test_perturbation_grows_with_amplitude(self, naca2412):
        config = RoughnessConfig()
        small = apply_roughness(naca2412, 0.0005, config)
        large = apply_roughness(naca2412, 0.0020, config)

        deviation_small = np.max(np.abs(small.coords[:, 1] - naca2412.coords[:, 1]))
        deviation_large = np.max(np.abs(large.coords[:, 1] - naca2412.coords[:, 1]))
        assert deviation_large > deviation_small > 0

    def test_geometry_remains_valid(self, naca2412):
        rough = apply_roughness(naca2412, 0.0015, RoughnessConfig())
        assert rough.validate(repair=True).valid
        assert not rough.has_self_intersection()

    def test_leading_and_trailing_edges_preserved(self, naca2412):
        rough = apply_roughness(naca2412, 0.002, RoughnessConfig())
        assert rough.coords[0, 1] == pytest.approx(naca2412.coords[0, 1], abs=1e-9)
        assert rough.coords[-1, 1] == pytest.approx(naca2412.coords[-1, 1], abs=1e-9)

    def test_transition_moves_forward_with_roughness(self):
        config = RoughnessConfig()
        smooth = transition_position(0.0, config)
        light = transition_position(0.0002, config)
        heavy = transition_position(0.0020, config)
        assert smooth == 1.0
        assert heavy < light < smooth
        assert heavy >= config.xtr_min

    def test_transition_respects_minimum(self):
        config = RoughnessConfig(xtr_min=0.05)
        assert transition_position(0.5, config) == pytest.approx(0.05)

    def test_levels_are_geometrically_spaced(self):
        config = RoughnessConfig(k_min=0.0001, k_max=0.0016, n_levels=5)
        levels = roughness_levels(config)
        values = [level.k for level in levels]
        assert len(values) == 5
        assert values[0] == pytest.approx(0.0001)
        assert values[-1] == pytest.approx(0.0016)
        ratios = np.diff(np.log(values))
        assert np.allclose(ratios, ratios[0])

    def test_disabled_produces_no_levels(self):
        assert roughness_levels(RoughnessConfig(enabled=False)) == []

    def test_reproducible_with_fixed_seed(self, naca2412):
        config = RoughnessConfig(random_seed=99)
        a = apply_roughness(naca2412, 0.001, config)
        b = apply_roughness(naca2412, 0.001, config)
        assert np.allclose(a.coords, b.coords)


class TestWaviness:
    """Abaulamento entre nervuras."""

    def test_zero_amplitude_reproduces_original(self, naca2412):
        result = apply_waviness(naca2412, 0.0, WavinessConfig())
        assert np.allclose(result.coords, naca2412.coords)

    def test_only_unsheeted_region_deforms(self, naca2412):
        config = WavinessConfig(le_sheeting_end=0.15, te_sheeting_start=0.85)
        deformed = apply_waviness(naca2412, 0.01, config)

        delta = np.abs(deformed.coords[:, 1] - naca2412.coords[:, 1])
        x = naca2412.coords[:, 0]
        protected = (x < 0.15) | (x > 0.85)
        assert np.max(delta[protected]) < 1e-9
        assert np.max(delta[~protected]) > 1e-4

    def test_shape_is_continuous_at_boundaries(self):
        config = WavinessConfig(le_sheeting_end=0.15, te_sheeting_start=0.85)
        x = np.linspace(0.10, 0.90, 400)
        shape = waviness_shape(x, config)
        # Sem degrau: a maior variação entre pontos vizinhos é pequena.
        assert np.max(np.abs(np.diff(shape))) < 0.05
        assert shape[0] == pytest.approx(0.0)
        assert shape[-1] == pytest.approx(0.0)

    def test_amplitude_scales_linearly(self, naca2412):
        config = WavinessConfig()
        single = apply_waviness(naca2412, 0.005, config)
        double = apply_waviness(naca2412, 0.010, config)

        d1 = np.max(np.abs(single.coords[:, 1] - naca2412.coords[:, 1]))
        d2 = np.max(np.abs(double.coords[:, 1] - naca2412.coords[:, 1]))
        assert d2 == pytest.approx(2 * d1, rel=1e-6)

    def test_negative_amplitude_inverts(self, naca2412):
        config = WavinessConfig()
        outward = apply_waviness(naca2412, 0.01, config)
        inward = apply_waviness(naca2412, -0.01, config)
        delta_out = outward.coords[:, 1] - naca2412.coords[:, 1]
        delta_in = inward.coords[:, 1] - naca2412.coords[:, 1]
        assert np.allclose(delta_out, -delta_in)

    def test_lower_surface_factor_zero_affects_only_upper(self, naca2412):
        config = WavinessConfig(lower_surface_factor=0.0)
        deformed = apply_waviness(naca2412, 0.01, config)
        upper_ref, lower_ref = naca2412.surfaces()
        upper_new, lower_new = deformed.surfaces()
        assert np.max(np.abs(lower_new[:, 1] - lower_ref[:, 1])) < 1e-9
        assert np.max(np.abs(upper_new[:, 1] - upper_ref[:, 1])) > 1e-4

    def test_upper_surface_factor_inverts_upper_only(self, naca2412):
        upper_ref, lower_ref = naca2412.surfaces()
        normal = apply_waviness(naca2412, 0.01, WavinessConfig()).surfaces()
        inverted = apply_waviness(naca2412, 0.01, WavinessConfig(upper_surface_factor=-1.0)).surfaces()
        d_normal = normal[0][:, 1] - upper_ref[:, 1]
        d_inv = inverted[0][:, 1] - upper_ref[:, 1]
        assert np.max(d_normal) > 1e-4 and np.allclose(d_inv, -d_normal)       # extradorso afunda
        assert np.allclose(inverted[1][:, 1], normal[1][:, 1])                  # intradorso igual
        flat = apply_waviness(naca2412, 0.01, WavinessConfig(upper_surface_factor=0.0)).surfaces()
        assert np.max(np.abs(flat[0][:, 1] - upper_ref[:, 1])) < 1e-9

    def test_geometry_remains_valid(self, naca2412):
        deformed = apply_waviness(naca2412, 0.02, WavinessConfig())
        assert deformed.validate(repair=True).valid

    def test_region_accessor(self):
        start, end = susceptible_region(WavinessConfig(le_sheeting_end=0.2, te_sheeting_start=0.8))
        assert (start, end) == (0.2, 0.8)


class TestLeadingEdge:
    """Protuberâncias e amassados no bordo de ataque."""

    def test_zero_amplitude_reproduces_original(self, naca2412):
        result = apply_leading_edge_defect(naca2412, 0.0, LeadingEdgeConfig())
        assert np.allclose(result.coords, naca2412.coords)

    def test_bump_is_localized(self):
        x = np.linspace(0.0, 1.0, 500)
        shape = bump_shape(x, position=0.02, width=0.02)
        assert shape[np.argmin(np.abs(x - 0.02))] > 0.5
        assert shape[np.argmin(np.abs(x - 0.50))] < 1e-6

    def test_bump_is_smooth(self):
        x = np.linspace(0.0, 0.2, 400)
        shape = bump_shape(x, 0.02, 0.02)
        second_derivative = np.diff(shape, n=2)
        assert np.all(np.isfinite(second_derivative))
        assert np.max(np.abs(np.diff(shape))) < 0.1

    def test_upper_only_by_default(self, naca2412):
        config = LeadingEdgeConfig(surface="upper")
        deformed = apply_leading_edge_defect(naca2412, 0.005, config)
        upper_ref, lower_ref = naca2412.surfaces()
        upper_new, lower_new = deformed.surfaces()
        assert np.max(np.abs(lower_new[:, 1] - lower_ref[:, 1])) < 1e-9
        assert np.max(np.abs(upper_new[:, 1] - upper_ref[:, 1])) > 1e-4

    def test_negative_sign_creates_dent(self, naca2412):
        bump = apply_leading_edge_defect(
            naca2412, 0.004, LeadingEdgeConfig(sign=1.0)
        )
        dent = apply_leading_edge_defect(
            naca2412, 0.004, LeadingEdgeConfig(sign=-1.0)
        )
        assert bump.max_thickness() > naca2412.max_thickness() - 1e-9
        assert np.allclose(
            bump.coords[:, 1] - naca2412.coords[:, 1],
            -(dent.coords[:, 1] - naca2412.coords[:, 1]),
        )

    def test_geometry_remains_valid(self, naca2412):
        deformed = apply_leading_edge_defect(naca2412, 0.006, LeadingEdgeConfig())
        assert deformed.validate(repair=True).valid


class TestCaseGeneration:
    """Geração dos casos de defeito."""

    def test_baseline_always_first(self, naca2412):
        cases = generate_defect_cases(naca2412, ConstructionConfig())
        assert cases[0].family == "baseline"
        assert np.allclose(cases[0].airfoil.coords, naca2412.coords)

    def test_all_families_present(self, naca2412):
        cases = generate_defect_cases(naca2412, ConstructionConfig())
        families = {case.family for case in cases}
        assert families == {
            "baseline", "roughness", "waviness", "leading_edge",
            "trailing_gap", "thickness", "camber", "step", "combined",
        }

    def test_disabled_families_absent(self, naca2412):
        config = ConstructionConfig(
            roughness=RoughnessConfig(enabled=False),
            waviness=WavinessConfig(enabled=False),
            trailing_gap=TrailingGapConfig(enabled=False),
            include_combined=False,
        )
        config.thickness.enabled = False
        config.camber.enabled = False
        config.step.enabled = False
        cases = generate_defect_cases(naca2412, config)
        families = {case.family for case in cases}
        assert families == {"baseline", "leading_edge"}

    def test_all_generated_geometries_valid(self, naca2412):
        for case in generate_defect_cases(naca2412, ConstructionConfig()):
            assert case.airfoil.validate(repair=True).valid, case.label

    def test_roughness_cases_carry_transition(self, naca2412):
        cases = generate_defect_cases(naca2412, ConstructionConfig())
        rough = [c for c in cases if c.family == "roughness"]
        assert all(c.xtr_top is not None and c.xtr_top < 1.0 for c in rough)


class TestDegradationIndex:
    """Cálculo da degradação e do índice de sensibilidade."""

    BASELINE = {
        "CLmax": 1.60, "CLref": 1.10, "CDref": 0.0120,
        "CL_CDref": 92.0, "alpha_stall": 14.0,
    }

    def test_identical_metrics_give_zero_degradation(self):
        degradation, deltas, percent = compute_degradation(self.BASELINE, self.BASELINE)
        assert all(v == pytest.approx(0.0) for v in degradation.values())
        assert all(v == pytest.approx(0.0) for v in deltas.values())

    def test_worse_lift_counts_as_degradation(self):
        perturbed = dict(self.BASELINE, CLmax=1.44)  # -10%
        degradation, _, percent = compute_degradation(self.BASELINE, perturbed)
        assert degradation["CLmax"] == pytest.approx(0.1, abs=1e-6)
        assert percent["CLmax"] == pytest.approx(-10.0, abs=1e-4)

    def test_higher_drag_counts_as_degradation(self):
        perturbed = dict(self.BASELINE, CDref=0.0132)  # +10%
        degradation, _, percent = compute_degradation(self.BASELINE, perturbed)
        assert degradation["CDref"] == pytest.approx(0.1, abs=1e-6)
        assert percent["CDref"] == pytest.approx(-10.0, abs=1e-4)

    def test_improvement_is_not_credited(self):
        """Melhoras não reduzem o índice: o objetivo é medir risco, não ganho."""
        perturbed = dict(self.BASELINE, CLmax=1.80)
        degradation, _, _ = compute_degradation(self.BASELINE, perturbed)
        assert degradation["CLmax"] == pytest.approx(0.0)

    def test_aggregate_mean_versus_worst_case(self):
        cases = [
            _outcome("leve", "roughness", {"CLmax": 0.05}),
            _outcome("severo", "waviness", {"CLmax": 0.25}),
        ]
        weights = {"CLmax": 1.0}
        mean_index, _, _, _ = aggregate_sensitivity(cases, weights, worst_case=False)
        worst_index, _, _, _ = aggregate_sensitivity(cases, weights, worst_case=True)
        assert mean_index == pytest.approx(0.15)
        assert worst_index == pytest.approx(0.25)

    def test_aggregate_by_family(self):
        cases = [
            _outcome("r1", "roughness", {"CLmax": 0.10}),
            _outcome("r2", "roughness", {"CLmax": 0.20}),
            _outcome("w1", "waviness", {"CLmax": 0.05}),
        ]
        _, by_family, _, _ = aggregate_sensitivity(cases, {"CLmax": 1.0})
        assert by_family["roughness"] == pytest.approx(0.15)
        assert by_family["waviness"] == pytest.approx(0.05)

    def test_zero_weights_raise(self):
        cases = [_outcome("x", "roughness", {"CLmax": 0.1})]
        with pytest.raises(ValueError):
            aggregate_sensitivity(cases, {"CLmax": 0.0})

    def test_no_valid_cases_returns_nan(self):
        assert np.isnan(aggregate_sensitivity([], {"CLmax": 1.0})[0])

    def test_robustness_is_inverse_of_sensitivity(self):
        low = ProfileSensitivity("robusto", {}, sensitivity_index=0.05)
        high = ProfileSensitivity("fragil", {}, sensitivity_index=0.40)
        assert low.robustness > high.robustness
        assert 0 < high.robustness <= 1

    def test_rankings_are_inverses(self):
        results = [
            ProfileSensitivity("A", {}, sensitivity_index=0.12),
            ProfileSensitivity("B", {}, sensitivity_index=0.40),
            ProfileSensitivity("C", {}, sensitivity_index=0.26),
        ]
        robust, sensitive = build_robustness_rankings(results)
        assert [r["profile"] for r in robust] == ["A", "C", "B"]
        assert [r["profile"] for r in sensitive] == ["B", "C", "A"]

    def test_invalid_results_listed_last(self):
        results = [
            ProfileSensitivity("ok", {}, sensitivity_index=0.10),
            ProfileSensitivity("falhou", {}, sensitivity_index=float("nan")),
        ]
        robust, _ = build_robustness_rankings(results)
        assert robust[-1]["profile"] == "falhou"
        assert robust[-1]["rank"] == -1


def _outcome(label: str, family: str, degradation: dict) -> DefectOutcome:
    """Constrói um resultado de defeito sintético."""
    from xfoil.geometry import Airfoil

    case = DefectCase(
        label=label, base_label=label, family=family, airfoil=Airfoil.naca4("0012")
    )
    polar = Polar(
        name=label,
        data={k: np.arange(5.0) for k in ("alpha", "CL", "CD", "CM")},
    )
    return DefectOutcome(
        case=case, polar=polar, metrics={"CLmax": 1.0}, degradation=degradation
    )


class TestRibSpacing:
    """Número de bolhas derivado da geometria real da asa."""

    def test_falls_back_to_half_waves_without_geometry(self):
        from construction.waviness import bay_count

        config = WavinessConfig(n_half_waves=3)
        assert bay_count(config) == 3

    def test_derived_from_chord_and_rib_spacing(self):
        from construction.waviness import bay_count

        # Região livre = 70% de 750 mm = 525 mm; nervuras a cada 90 mm -> 6 vãos.
        config = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        assert bay_count(config) == 6

    def test_shorter_chord_gives_fewer_bays(self):
        from construction.waviness import bay_count

        root = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        tip = WavinessConfig(chord_mm=418.0, rib_spacing_mm=90.0)
        assert bay_count(tip) < bay_count(root)

    def test_at_least_one_bay(self):
        from construction.waviness import bay_count

        config = WavinessConfig(chord_mm=50.0, rib_spacing_mm=500.0)
        assert bay_count(config) == 1

    def test_explicit_chord_overrides_config(self):
        from construction.waviness import bay_count

        config = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        assert bay_count(config, chord_mm=418.0) == 3

    def test_bays_are_zero_at_ribs(self):
        """Cada bolha é nula nas bordas do vão — é ali que está a nervura."""
        from construction.waviness import bay_waviness_shape

        config = WavinessConfig(le_sheeting_end=0.15, te_sheeting_start=0.85)
        edges = np.linspace(0.15, 0.85, 5)  # 4 vãos
        shape = bay_waviness_shape(edges, config, n_bays=4)
        assert np.allclose(shape, 0.0, atol=1e-9)

    def test_bays_peak_in_the_middle(self):
        from construction.waviness import bay_waviness_shape

        config = WavinessConfig(le_sheeting_end=0.15, te_sheeting_start=0.85)
        centers = np.array([0.2375, 0.4125, 0.5875, 0.7625])  # meio de 4 vãos
        shape = bay_waviness_shape(centers, config, n_bays=4)
        assert np.all(shape > 0.99)

    def test_more_bays_means_higher_local_curvature(self, naca2412):
        """Bolhas mais curtas curvam mais para a mesma amplitude."""
        few = apply_waviness(
            naca2412, 0.01, WavinessConfig(chord_mm=750.0, rib_spacing_mm=180.0)
        )
        many = apply_waviness(
            naca2412, 0.01, WavinessConfig(chord_mm=750.0, rib_spacing_mm=60.0)
        )
        curvature = lambda f: np.max(np.abs(np.diff(f.surfaces()[0][:, 1], n=2)))
        assert curvature(many) > curvature(few)

    def test_geometry_remains_valid_with_many_bays(self, naca2412):
        deformed = apply_waviness(
            naca2412, 0.015, WavinessConfig(chord_mm=750.0, rib_spacing_mm=50.0)
        )
        assert deformed.validate(repair=True).valid


class TestBayVariability:
    """Variabilidade de amplitude entre vãos (Monte Carlo)."""

    def test_no_seed_is_deterministic(self, naca2412):
        config = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        a = apply_waviness(naca2412, 0.01, config)
        b = apply_waviness(naca2412, 0.01, config)
        assert np.allclose(a.coords, b.coords)

    def test_same_seed_reproduces(self, naca2412):
        config = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        a = apply_waviness(naca2412, 0.01, config, seed=7)
        b = apply_waviness(naca2412, 0.01, config, seed=7)
        assert np.allclose(a.coords, b.coords)

    def test_different_seeds_differ(self, naca2412):
        config = WavinessConfig(chord_mm=750.0, rib_spacing_mm=90.0)
        a = apply_waviness(naca2412, 0.01, config, seed=1)
        b = apply_waviness(naca2412, 0.01, config, seed=2)
        assert not np.allclose(a.coords, b.coords)

    def test_zero_cv_ignores_seed(self, naca2412):
        config = WavinessConfig(
            chord_mm=750.0, rib_spacing_mm=90.0, bay_amplitude_cv=0.0
        )
        a = apply_waviness(naca2412, 0.01, config, seed=1)
        b = apply_waviness(naca2412, 0.01, config, seed=99)
        assert np.allclose(a.coords, b.coords)

    def test_amplitudes_average_near_one(self):
        from construction.waviness import sample_bay_amplitudes

        rng = np.random.default_rng(0)
        values = sample_bay_amplitudes(2000, 0.35, rng)
        assert np.mean(values) == pytest.approx(1.0, abs=0.05)
        assert np.all(values >= 0)

    def test_amplitudes_are_never_negative(self):
        from construction.waviness import sample_bay_amplitudes

        rng = np.random.default_rng(3)
        assert np.all(sample_bay_amplitudes(500, 2.0, rng) >= 0)

    def test_monte_carlo_generates_realizations(self, naca2412):
        config = ConstructionConfig(
            roughness=RoughnessConfig(enabled=False),
            leading_edge=LeadingEdgeConfig(enabled=False),
            trailing_gap=TrailingGapConfig(enabled=False),
            waviness=WavinessConfig(amplitudes=[0.01], chord_mm=750, rib_spacing_mm=90),
            monte_carlo=MonteCarloConfig(enabled=True, n_realizations=5),
            include_combined=False,
        )
        cases = generate_defect_cases(naca2412, config)
        waviness = [c for c in cases if c.family == "waviness"]
        assert len(waviness) == 5
        assert {c.realization for c in waviness} == {0, 1, 2, 3, 4}
        assert {c.base_label for c in waviness} == {"waviness_a+0.0100"}
        # Geometrias efetivamente distintas entre realizações.
        assert not np.allclose(waviness[0].airfoil.coords, waviness[1].airfoil.coords)

    def test_all_realizations_are_valid(self, naca2412):
        config = ConstructionConfig(
            waviness=WavinessConfig(amplitudes=[0.02], chord_mm=600, rib_spacing_mm=70),
            monte_carlo=MonteCarloConfig(enabled=True, n_realizations=6),
        )
        for case in generate_defect_cases(naca2412, config):
            assert case.airfoil.validate(repair=True).valid, case.label

    def test_index_reports_dispersion(self):
        """Com realizações, o índice vem acompanhado de desvio."""
        cases = [
            _outcome_mc("wav", "waviness", "wav_r0", {"CLmax": 0.10}),
            _outcome_mc("wav", "waviness", "wav_r1", {"CLmax": 0.20}),
            _outcome_mc("wav", "waviness", "wav_r2", {"CLmax": 0.15}),
        ]
        index, _, _, std = aggregate_sensitivity(cases, {"CLmax": 1.0})
        assert index == pytest.approx(0.15)
        assert std > 0

    def test_no_dispersion_without_realizations(self):
        cases = [
            _outcome_mc("a", "waviness", "a", {"CLmax": 0.10}),
            _outcome_mc("b", "roughness", "b", {"CLmax": 0.20}),
        ]
        _, _, _, std = aggregate_sensitivity(cases, {"CLmax": 1.0})
        assert std == pytest.approx(0.0)

    def test_realizations_are_averaged_before_cases(self):
        """Um caso com muitas realizações não pode dominar a média."""
        cases = [
            _outcome_mc("w", "waviness", f"w_r{i}", {"CLmax": 0.30})
            for i in range(10)
        ] + [_outcome_mc("r", "roughness", "r", {"CLmax": 0.10})]
        index, _, _, _ = aggregate_sensitivity(cases, {"CLmax": 1.0})
        # Média dos dois CASOS (0.30 e 0.10), não das 11 realizações.
        assert index == pytest.approx(0.20)

    def test_distinguishability(self):
        from construction.simulator import distinguishable

        a = ProfileSensitivity("a", {}, sensitivity_index=0.10, sensitivity_std=0.01)
        b = ProfileSensitivity("b", {}, sensitivity_index=0.30, sensitivity_std=0.01)
        c = ProfileSensitivity("c", {}, sensitivity_index=0.11, sensitivity_std=0.05)
        assert distinguishable(a, b)
        assert not distinguishable(a, c)


class TestTrailingGap:
    """Folga no fechamento do bordo de fuga."""

    def test_zero_gap_reproduces_original(self, naca2412):
        from construction.trailing_edge import apply_trailing_gap

        result = apply_trailing_gap(naca2412, 0.0, TrailingGapConfig())
        assert np.allclose(result.coords, naca2412.coords)

    def test_gap_opens_trailing_edge(self, naca2412):
        from construction.trailing_edge import apply_trailing_gap

        gap = 0.0015
        deformed = apply_trailing_gap(naca2412, gap, TrailingGapConfig())
        assert deformed.trailing_edge_thickness() == pytest.approx(
            naca2412.trailing_edge_thickness() + 2 * gap, abs=1e-6
        )

    def test_leading_edge_is_untouched(self, naca2412):
        from construction.trailing_edge import apply_trailing_gap

        deformed = apply_trailing_gap(naca2412, 0.002, TrailingGapConfig())
        x = naca2412.coords[:, 0]
        delta = np.abs(deformed.coords[:, 1] - naca2412.coords[:, 1])
        assert np.max(delta[x < 0.85]) < 1e-9

    def test_ramp_is_smooth(self):
        from construction.trailing_edge import gap_ramp

        x = np.linspace(0.85, 1.0, 300)
        ramp = gap_ramp(x, 0.10)
        assert ramp[0] == pytest.approx(0.0)
        assert ramp[-1] == pytest.approx(1.0)
        # Derivada nula nas pontas: sem quebra de inclinação.
        derivative = np.diff(ramp)
        assert derivative[0] == pytest.approx(0.0, abs=1e-4)
        assert derivative[-1] == pytest.approx(0.0, abs=1e-4)

    def test_negative_gap_closes(self, naca2412):
        from construction.trailing_edge import apply_trailing_gap

        thick = naca2412.copy()
        deformed = apply_trailing_gap(thick, -0.0005, TrailingGapConfig())
        assert deformed.coords[0, 1] < naca2412.coords[0, 1]

    def test_geometry_remains_valid(self, naca2412):
        from construction.trailing_edge import apply_trailing_gap

        deformed = apply_trailing_gap(naca2412, 0.003, TrailingGapConfig())
        report = deformed.validate(repair=False)
        assert not deformed.has_self_intersection()

    def test_levels_sorted_by_severity(self):
        from construction.trailing_edge import trailing_gap_levels

        config = TrailingGapConfig(gaps=[0.002, 0.0005, 0.001])
        assert trailing_gap_levels(config) == [0.0005, 0.001, 0.002]

    def test_disabled_produces_no_levels(self):
        from construction.trailing_edge import trailing_gap_levels

        assert trailing_gap_levels(TrailingGapConfig(enabled=False)) == []


def _outcome_mc(family_label: str, family: str, label: str, degradation: dict):
    """Resultado sintético com rótulo-base separado do rótulo da realização."""
    from xfoil.geometry import Airfoil

    case = DefectCase(
        label=label, base_label=family_label, family=family,
        airfoil=Airfoil.naca4("0012"),
    )
    polar = Polar(name=label, data={k: np.arange(5.0) for k in ("alpha", "CL", "CD", "CM")})
    return DefectOutcome(
        case=case, polar=polar, metrics={"CLmax": 1.0}, degradation=degradation
    )

"""Testes da parametrização geométrica, restrições e função objetivo."""

from __future__ import annotations

import numpy as np
import pytest

from core.config import AeroConstraint, GeometryConstraints, ObjectiveTerm
from optimizer.constraints import (
    check_aerodynamics,
    check_geometry,
    shape_deviation,
)
from optimizer.geometry_parameterization import (
    CSTParameterization,
    CSTParameters,
    HicksHenneParameterization,
    ParameterizationError,
    bernstein_matrix,
    class_function,
)
from optimizer.nsga2 import crowding_distance, fast_non_dominated_sort, nsga2
from optimizer.objectives import ObjectiveFunction, relative_improvement
from xfoil.geometry import Airfoil


class TestCST:
    """Parametrização Class-Shape Transformation."""

    def test_bernstein_partition_of_unity(self):
        psi = np.linspace(0, 1, 25)
        assert np.allclose(bernstein_matrix(psi, 6).sum(axis=1), 1.0)

    def test_class_function_endpoints(self):
        values = class_function(np.array([0.0, 0.5, 1.0]))
        assert values[0] == pytest.approx(0.0)
        assert values[2] == pytest.approx(0.0)
        assert values[1] > 0

    def test_fit_reproduces_geometry(self, naca2412):
        cst = CSTParameterization(order=8)
        params, rms = cst.fit(naca2412)
        assert rms < 1e-3

        rebuilt = cst.to_airfoil(params, "rebuilt")
        assert rebuilt.max_thickness() == pytest.approx(
            naca2412.max_thickness(), abs=2e-3
        )
        assert rebuilt.max_camber() == pytest.approx(naca2412.max_camber(), abs=2e-3)

    def test_higher_order_fits_better(self, naca2412):
        _, rms_low = CSTParameterization(order=3).fit(naca2412)
        _, rms_high = CSTParameterization(order=9).fit(naca2412)
        assert rms_high <= rms_low

    def test_generated_geometry_is_valid(self, naca2412):
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        rebuilt = cst.to_airfoil(params, "gerado")
        report = rebuilt.validate(repair=True)
        assert report.valid
        assert not rebuilt.has_self_intersection()

    def test_vector_roundtrip(self, naca2412):
        cst = CSTParameterization(order=5)
        params, _ = cst.fit(naca2412)
        vector = params.to_vector()
        assert len(vector) == params.n_parameters

        restored = CSTParameters.from_vector(vector, 5, params.te_thickness)
        assert np.allclose(restored.to_vector(), vector)

    def test_wrong_vector_length_raises(self):
        with pytest.raises(ParameterizationError):
            CSTParameters.from_vector([0.1, 0.2, 0.3], order=6)

    def test_bounds_contain_seed(self, naca2412):
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        bounds = cst.bounds(params, amplitude=0.3, absolute_floor=0.02)
        seed = params.to_vector()
        assert len(bounds) == len(seed)
        for value, (low, high) in zip(seed, bounds):
            assert low <= value <= high

    def test_perturbed_coefficients_stay_smooth(self, naca2412):
        """Qualquer vetor dentro dos limites gera uma curva suave."""
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        bounds = np.array(cst.bounds(params, 0.3, 0.02))
        rng = np.random.default_rng(11)

        for _ in range(12):
            vector = rng.uniform(bounds[:, 0], bounds[:, 1])
            candidate = cst.to_airfoil(
                CSTParameters.from_vector(vector, 6, params.te_thickness), "c"
            )
            assert np.all(np.isfinite(candidate.coords))
            # Suavidade: a segunda diferença do extradorso permanece limitada.
            upper, _ = candidate.surfaces()
            curvature = np.diff(upper[:, 1], n=2)
            assert np.max(np.abs(curvature)) < 0.05

    def test_le_radius_relation(self, naca2412):
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        assert params.leading_edge_radius() > 0.0


class TestHicksHenne:
    """Parametrização por funções-bolha."""

    def test_zero_vector_reproduces_seed(self, naca2412):
        hh = HicksHenneParameterization(n_bumps=6)
        result = hh.to_airfoil(naca2412, hh.seed_vector(), "igual")
        # A tolerância cobre apenas a reamostragem na malha cosseno; nenhuma
        # perturbação é aplicada com o vetor nulo.
        assert result.max_thickness() == pytest.approx(naca2412.max_thickness(), abs=1e-4)
        assert result.max_camber() == pytest.approx(naca2412.max_camber(), abs=1e-4)

    def test_perturbation_changes_geometry(self, naca2412):
        hh = HicksHenneParameterization(n_bumps=6, amplitude=0.01)
        vector = np.zeros(hh.n_parameters)
        vector[2] = 0.008
        result = hh.to_airfoil(naca2412, vector, "perturbado")
        assert result.max_thickness() > naca2412.max_thickness()

    def test_bounds_are_symmetric(self):
        hh = HicksHenneParameterization(n_bumps=4, amplitude=0.02)
        bounds = hh.bounds()
        assert len(bounds) == 8
        assert all(low == -high for low, high in bounds)

    def test_wrong_length_raises(self, naca2412):
        hh = HicksHenneParameterization(n_bumps=4)
        with pytest.raises(ParameterizationError):
            hh.to_airfoil(naca2412, [0.0, 0.0], "x")


class TestConstraints:
    """Restrições geométricas e aerodinâmicas."""

    def test_valid_geometry_passes(self, naca2412):
        limits = GeometryConstraints(thickness_min=0.08, thickness_max=0.20)
        report = check_geometry(naca2412, limits)
        assert report.feasible
        assert report.penalty == 0.0

    def test_thin_airfoil_violates_minimum(self, naca2412):
        limits = GeometryConstraints(thickness_min=0.20, thickness_max=0.30)
        report = check_geometry(naca2412, limits)
        assert not report.feasible
        assert report.penalty > 0
        assert any("espessura" in v for v in report.violations)

    def test_penalty_grows_with_violation(self, naca2412):
        small = check_geometry(
            naca2412, GeometryConstraints(thickness_min=0.13, thickness_max=0.30)
        )
        large = check_geometry(
            naca2412, GeometryConstraints(thickness_min=0.25, thickness_max=0.30)
        )
        assert large.penalty > small.penalty

    def test_self_intersecting_rejected_immediately(self, naca2412):
        upper, lower = naca2412.surfaces()
        lower[len(lower) // 2, 1] += 0.3
        broken = Airfoil("x", np.vstack([upper[::-1], lower[1:]]))
        report = check_geometry(broken, GeometryConstraints())
        assert not report.feasible
        assert any("interseção" in v for v in report.violations)

    def test_shape_deviation_zero_for_identical(self, naca2412):
        assert shape_deviation(naca2412, naca2412) == pytest.approx(0.0, abs=1e-9)

    def test_shape_deviation_limits_search(self, naca2412):
        thicker = Airfoil("grosso", naca2412.coords * np.array([1.0, 1.6]))
        limits = GeometryConstraints(max_shape_deviation=0.005)
        report = check_geometry(thicker, limits, reference=naca2412)
        assert not report.feasible

    def test_aero_constraint_satisfied(self):
        report = check_aerodynamics(
            {"CMref": -0.02}, [AeroConstraint("CMref", ">=", -0.05)]
        )
        assert report.feasible

    def test_aero_constraint_violated(self):
        report = check_aerodynamics(
            {"CMref": -0.20}, [AeroConstraint("CMref", ">=", -0.05)]
        )
        assert not report.feasible
        assert report.penalty > 0

    def test_aero_constraint_less_equal(self):
        constraints = [AeroConstraint("CDref", "<=", 0.02)]
        assert check_aerodynamics({"CDref": 0.015}, constraints).feasible
        assert not check_aerodynamics({"CDref": 0.030}, constraints).feasible

    def test_aero_constraint_equality_with_tolerance(self):
        constraints = [AeroConstraint("CMref", "==", -0.05, tolerance=0.01)]
        assert check_aerodynamics({"CMref": -0.055}, constraints).feasible
        assert not check_aerodynamics({"CMref": -0.10}, constraints).feasible

    def test_missing_metric_is_infeasible(self):
        report = check_aerodynamics(
            {"CLmax": 1.5}, [AeroConstraint("CMref", ">=", -0.05)]
        )
        assert not report.feasible


class TestObjectiveFunction:
    """Função objetivo composta e guarda de equilíbrio."""

    @pytest.fixture
    def baseline(self) -> dict:
        return {
            "CLmax": 1.50, "CLref": 1.00, "CDref": 0.0100,
            "CL_CDref": 100.0, "alpha_stall": 14.0, "CDmin": 0.0080,
        }

    def test_relative_improvement_signs(self):
        assert relative_improvement(1.1, 1.0, "maximize") == pytest.approx(0.1, abs=1e-6)
        assert relative_improvement(0.9, 1.0, "minimize") == pytest.approx(0.1, abs=1e-6)
        assert relative_improvement(0.0, 0.1, "target", target=0.0) == pytest.approx(1.0, abs=1e-4)

    def test_baseline_scores_zero_merit(self, baseline):
        fn = ObjectiveFunction([ObjectiveTerm("CLmax", "maximize", 1.0)], baseline)
        evaluation = fn.evaluate(baseline)
        assert evaluation.merit == pytest.approx(0.0, abs=1e-9)
        assert evaluation.balance_penalty == pytest.approx(0.0)

    def test_improvement_lowers_objective(self, baseline):
        fn = ObjectiveFunction([ObjectiveTerm("CLmax", "maximize", 1.0)], baseline)
        better = dict(baseline, CLmax=1.65)
        assert fn.evaluate(better).value < fn.evaluate(baseline).value

    def test_weights_scale_different_magnitudes_fairly(self, baseline):
        """10% de ganho vale o mesmo em CLmax e em CDref, dados pesos iguais."""
        fn = ObjectiveFunction(
            [
                ObjectiveTerm("CLmax", "maximize", 0.5),
                ObjectiveTerm("CDref", "minimize", 0.5),
            ],
            baseline,
        )
        cl_gain = fn.evaluate(dict(baseline, CLmax=1.65))
        cd_gain = fn.evaluate(dict(baseline, CDref=0.009))
        assert cl_gain.merit == pytest.approx(cd_gain.merit, rel=1e-6)

    def test_balance_guard_penalizes_hidden_degradation(self, baseline):
        """Ganhar CLmax às custas de CD absurdo deve ser punido."""
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline, balance_scale=5.0
        )
        honest = fn.evaluate(dict(baseline, CLmax=1.65))
        greedy = fn.evaluate(dict(baseline, CLmax=1.65, CDref=0.030, CL_CDref=55.0))
        assert greedy.balance_penalty > 0
        assert greedy.value > honest.value

    def test_small_degradation_within_tolerance_not_penalized(self, baseline):
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline, balance_tolerance=0.05
        )
        evaluation = fn.evaluate(dict(baseline, CLmax=1.65, CDref=0.0102))
        assert evaluation.balance_penalty == pytest.approx(0.0)

    def test_constraint_penalty_included(self, baseline):
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline, penalty_scale=10.0
        )
        with_penalty = fn.evaluate(baseline, constraint_penalty=0.5, feasible=False)
        assert with_penalty.constraint_penalty == pytest.approx(5.0)
        assert not with_penalty.feasible

    def test_missing_metric_treated_as_deterioration(self, baseline):
        fn = ObjectiveFunction([ObjectiveTerm("CLmax", "maximize", 1.0)], baseline)
        evaluation = fn.evaluate({"CLmax": float("nan")})
        assert evaluation.merit < 0

    def test_no_objectives_raises(self, baseline):
        with pytest.raises(ValueError):
            ObjectiveFunction([], baseline)

    def test_describe_is_serializable(self, baseline):
        fn = ObjectiveFunction([ObjectiveTerm("CLmax", "maximize", 1.0)], baseline)
        description = fn.describe()
        assert "terms" in description and "balance_guard" in description


class TestNSGA2:
    """Componentes do algoritmo multiobjetivo."""

    def test_non_dominated_sort_identifies_front(self):
        objectives = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 1.0], [5.0, 6.0]])
        fronts = fast_non_dominated_sort(objectives)
        assert set(fronts[0].tolist()) == {0, 1, 2}
        assert fronts[1].tolist() == [3]

    def test_crowding_distance_extremes_are_infinite(self):
        objectives = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 1.0]])
        distances = crowding_distance(objectives)
        assert np.isinf(distances[0]) and np.isinf(distances[2])
        assert np.isfinite(distances[1])

    def test_nsga2_finds_pareto_front(self):
        """Problema clássico: minimizar x² e (x-2)² simultaneamente."""

        def evaluate(x):
            return [float(x[0] ** 2), float((x[0] - 2.0) ** 2)]

        front = nsga2(
            evaluate, bounds=[(-1.0, 3.0)], population_size=16,
            generations=12, random_seed=5,
        )
        assert len(front) >= 2
        # A fronteira ótima está em x ∈ [0, 2].
        for solution in front:
            assert -0.2 <= solution.x[0] <= 2.2

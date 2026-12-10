"""Testes das melhorias avançadas do otimizador.

Cobre as cinco extensões incorporadas a partir da análise do otimizador de
referência: pré-filtro por modelo substituto, rampa de restrições, coerência de
forma, bandas de busca por região e penalização de ``dCD/dalpha``.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.config import (
    AeroConstraint,
    AnalysisConfig,
    ObjectiveTerm,
    PrefilterConfig,
    ShapeCoherenceConfig,
)
from optimizer.constraints import check_aerodynamics, ramped_limit
from optimizer.geometry_parameterization import (
    CSTParameterization,
    regional_band_factors,
)
from optimizer.objectives import ObjectiveFunction
from optimizer.shape_envelope import (
    ShapeEnvelope,
    ShapeToleranceConfig,
    detect_reflex,
)
from optimizer.surrogate import (
    HAS_NEURALFOIL,
    SurrogatePrefilter,
    _relaxed_limit,
    surrogate_available,
)
from xfoil.geometry import Airfoil
from xfoil.polar import reference_drag_slope


class TestRegionalBands:
    """Bandas de busca CST por região do perfil."""

    def test_leading_edge_is_tighter_than_trailing_edge(self):
        factors = regional_band_factors(7, 0.55, 1.60)
        assert factors[0] == pytest.approx(0.55)
        assert factors[-1] == pytest.approx(1.60)
        assert factors[0] < factors[len(factors) // 2] < factors[-1]

    def test_factors_are_monotonic_and_smooth(self):
        factors = regional_band_factors(11, 0.5, 2.0)
        assert np.all(np.diff(factors) >= -1e-12)
        # Sem saltos: a maior variação entre vizinhos é modesta.
        assert np.max(np.diff(factors)) < 0.5

    def test_uniform_when_factors_are_one(self):
        factors = regional_band_factors(9, 1.0, 1.0)
        assert np.allclose(factors, 1.0)

    def test_bounds_reflect_regions(self, naca2412):
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        bounds = np.array(cst.bounds(params, amplitude=0.3, absolute_floor=0.02))
        widths = bounds[:, 1] - bounds[:, 0]

        n = params.order + 1
        # Dentro do extradorso, a última banda é mais larga que a primeira.
        assert widths[n - 1] > widths[0]

    def test_bounds_still_contain_seed(self, naca2412):
        cst = CSTParameterization(order=6)
        params, _ = cst.fit(naca2412)
        seed = params.to_vector()
        for value, (low, high) in zip(seed, cst.bounds(params)):
            assert low <= value <= high


class TestConstraintRamp:
    """Rampa de restrições ao longo da busca."""

    def test_limit_starts_relaxed_and_ends_exact(self):
        constraint = AeroConstraint("CMmin", ">=", 0.0)
        assert ramped_limit(constraint, 0.0) < 0.0
        assert ramped_limit(constraint, 1.0) == pytest.approx(0.0)

    def test_limit_is_monotonic(self):
        constraint = AeroConstraint("CMmin", ">=", -0.05)
        values = [ramped_limit(constraint, p) for p in np.linspace(0, 1, 11)]
        assert np.all(np.diff(values) >= -1e-12)

    def test_upper_bound_ramps_downward(self):
        constraint = AeroConstraint("CDref", "<=", 0.02)
        assert ramped_limit(constraint, 0.0) > 0.02
        assert ramped_limit(constraint, 1.0) == pytest.approx(0.02)

    def test_candidate_accepted_early_rejected_late(self):
        constraint = AeroConstraint("CMmin", ">=", 0.0)
        metrics = {"CMmin": -0.03}
        assert check_aerodynamics(metrics, [constraint], progress=0.0).feasible
        assert not check_aerodynamics(metrics, [constraint], progress=1.0).feasible

    def test_final_solution_respects_declared_limit(self):
        """A rampa é artifício de busca: no fim, o limite original vale."""
        constraint = AeroConstraint("CMmin", ">=", -0.05)
        report = check_aerodynamics({"CMmin": -0.06}, [constraint], progress=1.0)
        assert not report.feasible

    def test_violation_message_shows_declared_limit(self):
        constraint = AeroConstraint("CMmin", ">=", 0.0)
        report = check_aerodynamics({"CMmin": -0.5}, [constraint], progress=0.2)
        assert "0.00000" in report.violations[0]
        assert "rampa" in report.violations[0]

    def test_ramp_disabled_by_progress_one(self):
        constraint = AeroConstraint("CLmax", ">=", 1.5)
        assert not check_aerodynamics({"CLmax": 1.4}, [constraint], progress=1.0).feasible


class TestShapeEnvelope:
    """Coerência de forma com o perfil de partida."""

    def test_seed_is_always_coherent_with_itself(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(naca2412)
        assert envelope.check(naca2412) == []
        assert envelope.penalty(naca2412)[0] == pytest.approx(0.0)

    def test_small_change_is_accepted(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(naca2412)
        similar = Airfoil.naca4("2413").normalize()
        assert envelope.penalty(similar)[0] == pytest.approx(0.0)

    def test_large_camber_change_is_rejected(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(naca2412)
        different = Airfoil.naca4("8412").normalize()
        penalty, notes = envelope.penalty(different)
        assert penalty > 0
        assert any("curvatura" in n or "arqueamento" in n for n in notes)

    def test_large_thickness_change_is_rejected(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(naca2412)
        thick = Airfoil.naca4("2421").normalize()
        penalty, notes = envelope.penalty(thick)
        assert penalty > 0
        assert any("espessura" in n for n in notes)

    def test_penalty_grows_with_deviation(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(naca2412)
        mild = envelope.penalty(Airfoil.naca4("5412").normalize())[0]
        severe = envelope.penalty(Airfoil.naca4("9412").normalize())[0]
        assert severe > mild

    def test_can_be_disabled(self, naca2412):
        envelope = ShapeEnvelope.from_airfoil(
            naca2412, ShapeToleranceConfig(enabled=False)
        )
        assert envelope.penalty(Airfoil.naca4("9421").normalize())[0] == 0.0

    def test_describe_is_serializable(self, naca2412):
        import json

        envelope = ShapeEnvelope.from_airfoil(naca2412)
        json.dumps(envelope.describe())

    # -- reflex --------------------------------------------------------- #
    def test_conventional_airfoil_has_no_reflex(self, naca2412):
        assert not detect_reflex(naca2412)

    def test_reflexed_airfoil_is_detected(self):
        """Constrói um perfil com reflex e confirma a detecção."""
        reflexed = _make_reflexed()
        assert detect_reflex(reflexed)

    def test_losing_reflex_is_penalized(self):
        reflexed = _make_reflexed()
        envelope = ShapeEnvelope.from_airfoil(
            reflexed,
            ShapeToleranceConfig(
                camber_station=1.0, thickness_station=1.0,
                camber_rms=1.0, le_thickness=1.0, enforce_reflex=True,
            ),
        )
        # Tolerâncias enormes: só o reflex pode reprovar.
        penalty, notes = envelope.penalty(Airfoil.naca4("2412").normalize())
        assert penalty > 0
        assert any("reflex" in n for n in notes)

    def test_reflex_check_can_be_disabled(self):
        reflexed = _make_reflexed()
        envelope = ShapeEnvelope.from_airfoil(
            reflexed,
            ShapeToleranceConfig(
                camber_station=1.0, thickness_station=1.0,
                camber_rms=1.0, le_thickness=1.0, enforce_reflex=False,
            ),
        )
        assert envelope.penalty(Airfoil.naca4("2412").normalize())[0] == 0.0


class TestDragSlopePenalty:
    """Penalização de dCD/dalpha (separação progressiva)."""

    def test_slope_computed_over_reference_interval(self):
        alpha = np.linspace(-4, 12, 33)
        cd = 0.010 + 0.0005 * alpha
        config = AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=8.0)
        assert reference_drag_slope(alpha, cd, config) == pytest.approx(0.0005, abs=1e-9)

    def test_slope_nan_when_interval_empty(self):
        alpha = np.array([10.0, 11.0, 12.0])
        cd = np.array([0.01, 0.011, 0.012])
        config = AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=2.0)
        assert np.isnan(reference_drag_slope(alpha, cd, config))

    @pytest.fixture
    def baseline(self) -> dict:
        return {
            "CLmax": 1.5, "CLref": 1.0, "CDref": 0.010,
            "CL_CDref": 100.0, "alpha_stall": 14.0, "CDmin": 0.008,
            "CD_slope_ref": 0.001,
        }

    def test_gentle_slope_not_penalized(self, baseline):
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline,
            drag_slope_limit=0.0015,
        )
        evaluation = fn.evaluate(dict(baseline, CD_slope_ref=0.001))
        assert evaluation.balance_penalty == pytest.approx(0.0)

    def test_steep_slope_penalized(self, baseline):
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline,
            drag_slope_limit=0.0015, drag_slope_weight=0.3,
        )
        gentle = fn.evaluate(dict(baseline, CLmax=1.6, CD_slope_ref=0.001))
        steep = fn.evaluate(dict(baseline, CLmax=1.6, CD_slope_ref=0.006))
        assert steep.value > gentle.value
        assert any("dCD/dalpha" in n for n in steep.notes)

    def test_penalty_can_be_disabled(self, baseline):
        fn = ObjectiveFunction(
            [ObjectiveTerm("CLmax", "maximize", 1.0)], baseline,
            drag_slope_weight=0.0,
        )
        evaluation = fn.evaluate(dict(baseline, CD_slope_ref=0.02))
        assert evaluation.balance_penalty == pytest.approx(0.0)

    def test_missing_metric_is_ignored(self, baseline):
        fn = ObjectiveFunction([ObjectiveTerm("CLmax", "maximize", 1.0)], baseline)
        evaluation = fn.evaluate({k: v for k, v in baseline.items() if k != "CD_slope_ref"})
        assert np.isfinite(evaluation.value)


class TestSurrogatePrefilter:
    """Pré-filtro por modelo substituto."""

    def test_limits_are_relaxed_in_the_right_direction(self):
        lower = AeroConstraint("CMmin", ">=", -0.05)
        upper = AeroConstraint("CDref", "<=", 0.02)
        assert _relaxed_limit(lower) < -0.05
        assert _relaxed_limit(upper) > 0.02

    def test_relaxation_has_absolute_floor(self):
        """Limite em zero precisa de folga absoluta, não proporcional."""
        constraint = AeroConstraint("CMmin", ">=", 0.0)
        assert _relaxed_limit(constraint) < -1e-3

    def test_disabled_accepts_everything(self, naca2412):
        prefilter = SurrogatePrefilter(
            constraints=[AeroConstraint("CLmax", ">=", 99.0)], enabled=False
        )
        assert prefilter.evaluate(naca2412).accepted
        assert prefilter.stats.evaluated == 0

    def test_availability_message(self):
        available, message = surrogate_available()
        assert isinstance(available, bool)
        assert message

    @pytest.mark.skipif(not HAS_NEURALFOIL, reason="NeuralFoil não instalado")
    def test_rejects_clearly_infeasible_candidate(self):
        """Perfil muito arqueado viola um limite de momento apertado."""
        prefilter = SurrogatePrefilter(
            constraints=[AeroConstraint("CMmin", ">=", -0.04)],
            reynolds=500_000.0,
        )
        verdict = prefilter.evaluate(Airfoil.naca4("9512").normalize())
        assert not verdict.accepted
        assert "CMmin" in verdict.reason

    @pytest.mark.skipif(not HAS_NEURALFOIL, reason="NeuralFoil não instalado")
    def test_accepts_plausible_candidate(self):
        prefilter = SurrogatePrefilter(
            constraints=[AeroConstraint("CMmin", ">=", -0.15)],
            reynolds=500_000.0,
        )
        assert prefilter.evaluate(Airfoil.naca4("2412").normalize()).accepted

    @pytest.mark.skipif(not HAS_NEURALFOIL, reason="NeuralFoil não instalado")
    def test_is_fast(self):
        """A peneira só se paga se for ordens de grandeza mais rápida."""
        import time

        prefilter = SurrogatePrefilter(reynolds=500_000.0)
        airfoil = Airfoil.naca4("4412").normalize()
        prefilter.evaluate(airfoil)  # aquece o modelo

        started = time.perf_counter()
        for _ in range(10):
            prefilter.evaluate(airfoil)
        elapsed = (time.perf_counter() - started) / 10
        assert elapsed < 0.15

    @pytest.mark.skipif(not HAS_NEURALFOIL, reason="NeuralFoil não instalado")
    def test_stats_are_recorded(self):
        prefilter = SurrogatePrefilter(
            constraints=[AeroConstraint("CMmin", ">=", -0.04)],
            reynolds=500_000.0,
        )
        for digits in ("2412", "9512", "6412"):
            prefilter.evaluate(Airfoil.naca4(digits).normalize())
        assert prefilter.stats.evaluated == 3
        assert 0.0 <= prefilter.stats.rejection_rate <= 1.0
        assert "descartados" in prefilter.stats.summary()

    @pytest.mark.skipif(not HAS_NEURALFOIL, reason="NeuralFoil não instalado")
    def test_estimates_are_physically_ordered(self):
        """O substituto precisa ao menos ordenar corretamente os perfis."""
        prefilter = SurrogatePrefilter(reynolds=500_000.0)
        cl_max = {}
        for digits in ("0012", "2412", "6412"):
            verdict = prefilter.evaluate(Airfoil.naca4(digits).normalize())
            cl_max[digits] = verdict.metrics["CLmax"]
        assert cl_max["0012"] < cl_max["2412"] < cl_max["6412"]


def _make_reflexed() -> Airfoil:
    """Constrói um perfil com reflex a partir de um NACA simétrico.

    Superpõe uma linha de curvatura média em S: positiva no meio, negativa
    junto ao bordo de fuga — a assinatura dos perfis auto-estáveis.
    """
    base = Airfoil.naca4("0012").normalize()
    xs, thickness, _ = base.thickness_distribution(200)
    camber = 0.030 * np.sin(np.pi * xs) - 0.055 * np.sin(np.pi * xs**3.2)

    upper = np.column_stack([xs, camber + thickness / 2])
    lower = np.column_stack([xs, camber - thickness / 2])
    coords = np.vstack([upper[::-1], lower[1:]])
    return Airfoil("reflexed", coords).normalize()

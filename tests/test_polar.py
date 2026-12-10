"""Testes da extração de métricas e da detecção de estol."""

from __future__ import annotations

import numpy as np
import pytest

from core.config import AnalysisConfig
from tests.conftest import make_polar
from xfoil.parser import PolarParseError, diagnose_stdout, parse_polar_text
from xfoil.polar import (
    MAX_PLAUSIBLE_LD,
    METRIC_NAMES,
    Polar,
    PolarError,
    compute_metrics,
    detect_stall,
    laminar_drag_floor,
    lift_curve_slope,
    moving_average,
    relative_gain,
    sanitize_polar,
)

POLAR_TEXT = """
       XFOIL         Version 6.99

 Calculated polar for: NACA 2412

 1 1 Reynolds number fixed          Mach number fixed

 xtrf =   1.000 (top)        1.000 (bottom)
 Mach =   0.000     Re =     0.500 e 6     Ncrit =   9.000

   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr
  ------- -------- --------- --------- -------- ------- -------
  -2.000  -0.0300   0.00700   0.00200  -0.0500  0.7000  0.7000
   0.000   0.2200   0.00650   0.00180  -0.0510  0.6500  0.7200
   2.000   0.4500   0.00680   0.00190  -0.0520  0.5500  0.7500
   4.000   0.6800   0.00760   0.00220  -0.0530  0.4500  0.8000
"""


class TestParser:
    """Leitura dos arquivos de polar."""

    def test_parse_valid_polar(self):
        data = parse_polar_text(POLAR_TEXT)
        assert len(data["alpha"]) == 4
        assert data["CL"][1] == pytest.approx(0.22)
        assert "CM" in data and "Top_Xtr" in data

    def test_parse_rejects_missing_header(self):
        with pytest.raises(PolarParseError):
            parse_polar_text("apenas texto sem cabecalho\n1 2 3\n")

    def test_parse_rejects_empty_data(self):
        header = POLAR_TEXT.split("-------\n")[0] + "-------\n"
        with pytest.raises(PolarParseError):
            parse_polar_text(header)

    def test_parse_drops_invalid_rows(self):
        """Linhas com CD não positivo são descartadas na sanitização."""
        corrupted = POLAR_TEXT + "   6.000   0.9000  -0.00100   0.00000  -0.0540  0.4  0.8\n"
        data = parse_polar_text(corrupted)
        assert len(data["alpha"]) == 4
        assert np.all(data["CD"] > 0)

    def test_parse_sorts_and_deduplicates(self):
        """Varredura bidirecional gera alphas repetidos e fora de ordem."""
        extra = POLAR_TEXT + "   0.000   0.2200   0.00650   0.00180  -0.0510  0.65  0.72\n"
        data = parse_polar_text(extra)
        assert len(data["alpha"]) == 4
        assert np.all(np.diff(data["alpha"]) > 0)

    def test_diagnose_detects_convergence_failure(self):
        diag = diagnose_stdout(" VISCAL:  Convergence failed\n VISCAL:  Convergence failed\n")
        assert diag.failed_points == 2

    def test_diagnose_empty_stdout(self):
        diag = diagnose_stdout("")
        assert diag.has_errors


class TestStallDetection:
    """Detecção robusta do ângulo de estol."""

    @pytest.fixture
    def analysis(self) -> AnalysisConfig:
        return AnalysisConfig(alpha_min=-6, alpha_max=18, alpha_step=0.5)

    def test_stall_found_near_cl_max(self, analysis):
        polar = make_polar(cl_max=1.5, alpha_max=18.0)
        stall = detect_stall(polar.alpha, polar.cl, analysis)
        # O modelo tem alpha0 = -2 e a0 = 0.11, logo CLmax em ~11.6°.
        assert 9.0 < stall["alpha_stall"] < 14.0
        assert stall["CLmax"] == pytest.approx(1.5, abs=0.05)

    def test_numerical_noise_does_not_create_false_stall(self, analysis):
        """Um pico espúrio de um ponto não deve ser tomado como estol."""
        alpha = np.arange(-4.0, 12.0, 0.5)
        cl = 0.11 * (alpha + 2.0)
        cl[10] += 0.02  # ruído de um ponto isolado
        stall = detect_stall(alpha, cl, analysis)
        # A curva ainda é linear: o estol deve ficar no fim da faixa (truncado).
        assert stall["alpha_stall"] >= alpha[-2]
        assert stall.get("stall_method") == "truncated"

    def test_truncated_polar_flagged(self, analysis):
        alpha = np.arange(-4.0, 6.0, 0.5)
        cl = 0.11 * (alpha + 2.0)
        stall = detect_stall(alpha, cl, analysis)
        assert stall.get("stall_method") == "truncated"
        assert stall["alpha_stall"] == pytest.approx(alpha[-1])

    def test_criteria_are_configurable(self):
        polar = make_polar(cl_max=1.4)
        results = {}
        for criterion in ("cl_max", "dcl_dalpha", "hybrid"):
            cfg = AnalysisConfig(stall_criterion=criterion)
            results[criterion] = detect_stall(polar.alpha, polar.cl, cfg)["alpha_stall"]
        # O critério híbrido nunca é mais otimista que o do pico de CL.
        assert results["hybrid"] <= results["cl_max"] + 1e-9

    def test_moving_average_preserves_length_and_mean(self):
        values = np.array([1.0, 5.0, 2.0, 8.0, 3.0, 7.0, 4.0])
        smoothed = moving_average(values, 3)
        assert len(smoothed) == len(values)
        assert np.std(smoothed) < np.std(values)

    def test_moving_average_window_one_is_identity(self):
        values = np.array([1.0, 2.0, 3.0])
        assert np.allclose(moving_average(values, 1), values)

    def test_lift_curve_slope(self):
        alpha = np.arange(-5.0, 8.0, 0.25)
        cl = 0.1 * (alpha + 3.0)
        slope, alpha_zero = lift_curve_slope(alpha, cl)
        assert slope == pytest.approx(0.1, abs=1e-6)
        assert alpha_zero == pytest.approx(-3.0, abs=1e-6)


class TestMetrics:
    """Cálculo das métricas aerodinâmicas."""

    @pytest.fixture
    def analysis(self) -> AnalysisConfig:
        return AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=8.0)

    def test_all_metric_keys_present(self, analysis):
        metrics = compute_metrics(make_polar(), analysis)
        assert set(metrics) == set(METRIC_NAMES)

    def test_reference_metrics_within_range(self, analysis):
        polar = make_polar()
        metrics = compute_metrics(polar, analysis)
        mask = (polar.alpha >= 0.0) & (polar.alpha <= 8.0)
        assert metrics["CLref"] == pytest.approx(float(np.mean(polar.cl[mask])), rel=0.05)
        assert metrics["CLref"] < metrics["CLmax"]
        assert metrics["CDref"] >= metrics["CDmin"]

    def test_reference_statistic_max(self):
        polar = make_polar()
        cfg = AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=8.0, ref_statistic="max")
        metrics = compute_metrics(polar, cfg)
        mask = (polar.alpha >= 0.0) & (polar.alpha <= 8.0)
        assert metrics["CLref"] == pytest.approx(float(np.max(polar.cl[mask])))

    def test_reference_statistic_at_alpha(self):
        polar = make_polar()
        cfg = AnalysisConfig(ref_statistic="at_alpha", ref_alpha_point=4.0)
        metrics = compute_metrics(polar, cfg)
        expected = float(np.interp(4.0, polar.alpha, polar.cl))
        assert metrics["CLref"] == pytest.approx(expected, rel=1e-6)

    def test_efficiency_consistency(self, analysis):
        metrics = compute_metrics(make_polar(), analysis)
        assert metrics["CL_CDmax"] >= metrics["CL_CDref"]
        assert 0 < metrics["CL_CDmax"] < 400

    def test_missing_cm_is_nan_not_zero(self, analysis):
        alpha = np.arange(-4.0, 10.0, 0.5)
        polar = Polar(
            name="sem_cm",
            data={
                "alpha": alpha,
                "CL": 0.1 * (alpha + 2),
                "CD": np.full_like(alpha, 0.01),
                "CM": np.full_like(alpha, np.nan),
            },
        )
        metrics = compute_metrics(polar, analysis)
        assert np.isnan(metrics["CMref"])
        assert not np.isnan(metrics["CLref"])

    def test_short_polar_raises(self, analysis):
        polar = Polar(
            name="curta",
            data={k: np.array([1.0, 2.0]) for k in ("alpha", "CL", "CD", "CM")},
        )
        with pytest.raises(PolarError):
            compute_metrics(polar, analysis)

    def test_validate_flags_implausible_efficiency(self):
        alpha = np.arange(-4.0, 10.0, 0.5)
        polar = Polar(
            name="absurda",
            data={
                "alpha": alpha,
                "CL": np.full_like(alpha, 1.5),
                "CD": np.full_like(alpha, 1e-5),
                "CM": np.full_like(alpha, -0.05),
            },
        )
        problems = polar.validate()
        assert any("implausível" in p for p in problems)


class TestRelativeGain:
    """Ganho percentual com o sinal correto por tipo de objetivo."""

    def test_maximize(self):
        assert relative_gain(1.0, 1.2, "CL", "maximize") == pytest.approx(20.0)
        assert relative_gain(1.0, 0.8, "CL", "maximize") == pytest.approx(-20.0)

    def test_minimize_positive_when_reduced(self):
        assert relative_gain(0.02, 0.018, "CD", "minimize") == pytest.approx(10.0)
        assert relative_gain(0.02, 0.022, "CD", "minimize") == pytest.approx(-10.0)

    def test_target_reduces_error(self):
        gain = relative_gain(-0.10, -0.05, "CM", "target", target=0.0)
        assert gain == pytest.approx(50.0)

    def test_target_moving_away_is_negative(self):
        gain = relative_gain(-0.05, -0.10, "CM", "target", target=0.0)
        assert gain == pytest.approx(-100.0)

    def test_undefined_when_baseline_zero(self):
        assert np.isnan(relative_gain(0.0, 0.5, "CM", "maximize"))

    def test_nan_input_returns_nan(self):
        assert np.isnan(relative_gain(np.nan, 1.0, "CL", "maximize"))


class TestNonPhysicalDrag:
    """Pontos com arrasto impossível não podem virar mérito no ranking."""

    def _polar(self, cd_values, reynolds=5e5):
        alpha = np.arange(0.0, len(cd_values) * 1.0, 1.0)
        cl = 0.4 + 0.1 * alpha
        return Polar(
            "teste",
            {
                "alpha": alpha, "CL": cl,
                "CD": np.asarray(cd_values, dtype=float),
                "CM": -0.05 * np.ones_like(alpha),
            },
            metadata={"reynolds": reynolds},
        )

    def test_piso_cai_com_o_reynolds(self):
        """Blasius: o arrasto mínimo escala com 1/√Re."""
        assert laminar_drag_floor(1e6) < laminar_drag_floor(1e5)
        assert laminar_drag_floor(4e5) == pytest.approx(
            laminar_drag_floor(1e5) / 2.0, rel=1e-9
        )
        assert laminar_drag_floor(0.0) == 0.0

    def test_ponto_impossivel_e_descartado(self):
        polar = self._polar([0.010, 0.011, 1e-5, 0.012, 0.013])
        removed = sanitize_polar(polar)
        assert removed == 1
        assert polar.n_points == 4
        assert float(np.min(polar.cd)) >= laminar_drag_floor(5e5) * 0.8

    def test_polar_saudavel_nao_e_tocada(self):
        polar = self._polar([0.010, 0.011, 0.012, 0.013, 0.014])
        assert sanitize_polar(polar) == 0
        assert polar.n_points == 5

    def test_descarte_e_registrado(self):
        polar = self._polar([0.010, 1e-5, 0.012, 0.013])
        sanitize_polar(polar)
        assert polar.metadata["nonphysical_points"] == 1
        assert any("piso físico" in m for m in polar.messages)

    def test_eficiencia_absurda_desaparece(self):
        """O sintoma que levou um perfil ao primeiro lugar indevidamente."""
        polar = self._polar([0.010, 1e-5, 1e-5, 0.012, 0.013])
        assert float(np.max(polar.cl_cd)) > 10_000
        sanitize_polar(polar)
        assert float(np.max(polar.cl_cd)) < MAX_PLAUSIBLE_LD

    def test_reynolds_ausente_nao_descarta_nada(self):
        polar = self._polar([0.010, 1e-5, 0.012], reynolds=0.0)
        assert sanitize_polar(polar) == 0

    def test_intervalo_de_referencia_vazio_e_erro(self):
        """Antes, a métrica era interpolada de outra faixa, em silêncio."""
        polar = Polar(
            "teste",
            {
                "alpha": np.array([12.0, 13.0, 14.0, 15.0]),
                "CL": np.array([1.0, 1.1, 1.2, 1.15]),
                "CD": np.array([0.02, 0.03, 0.04, 0.06]),
                "CM": np.array([-0.05, -0.05, -0.05, -0.05]),
            },
            metadata={"reynolds": 5e5},
        )
        config = AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=8.0)
        with pytest.raises(PolarError, match="intervalo de referência"):
            compute_metrics(polar, config)

    def test_metricas_registram_os_pontos_de_referencia(self):
        polar = self._polar([0.010] * 12)
        config = AnalysisConfig(alpha_ref_min=0.0, alpha_ref_max=8.0)
        compute_metrics(polar, config)
        assert polar.metadata["reference_points"] == 9

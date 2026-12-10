"""Testes matemáticos do TOPSIS: normalização, pesos, ranking e sensibilidade."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from core.config import (
    CRITERION_BENEFIT,
    CRITERION_COST,
    CRITERION_MIN_BOUND,
    CRITERION_TARGET,
    MetricSpec,
    TopsisConfig,
    WeightSensitivityConfig,
)
from topsis.metrics import DecisionMatrixError, build_decision_matrix
from topsis.normalization import NormalizationError, normalize, scale_diagnostics
from topsis.sensitivity import (
    analyze_weight_sensitivity,
    generate_weight_grid,
    kendall_tau,
    optimize_weights,
)
from topsis.topsis import (
    criterion_contributions,
    dominance_warnings,
    run_topsis,
    scores_only,
)
from topsis.weighting import (
    WeightingError,
    cap_dominance,
    critic_weights,
    entropy_weights,
    expert_weights,
    hybrid_weights,
    normalize_weights,
)


def make_config(metrics: dict, **kwargs) -> TopsisConfig:
    """Configuração de TOPSIS para os testes."""
    config = TopsisConfig(metrics=metrics, **kwargs)
    config.weight_sensitivity = WeightSensitivityConfig(enabled=False)
    return config


class TestNormalization:
    """Propriedades matemáticas de cada método de normalização."""

    @pytest.fixture
    def matrix(self) -> np.ndarray:
        return np.array([[1.0, 100.0], [2.0, 200.0], [4.0, 400.0]])

    def test_vector_columns_are_unit_norm(self, matrix):
        result = normalize(matrix, ["benefit", "cost"], "vector")
        assert np.allclose(np.linalg.norm(result, axis=0), 1.0)

    def test_vector_is_scale_invariant(self, matrix):
        """Multiplicar uma coluna por uma constante não altera o resultado."""
        scaled = matrix.copy()
        scaled[:, 1] *= 1000.0
        a = normalize(matrix, ["benefit", "benefit"], "vector")
        b = normalize(scaled, ["benefit", "benefit"], "vector")
        assert np.allclose(a, b)

    def test_minmax_maps_to_unit_interval(self, matrix):
        result = normalize(matrix, ["benefit", "benefit"], "minmax")
        assert np.allclose(result.min(axis=0), 0.0)
        assert np.allclose(result.max(axis=0), 1.0)

    def test_minmax_constant_column_is_neutral(self):
        matrix = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        result = normalize(matrix, ["benefit", "benefit"], "minmax")
        assert np.allclose(result[:, 1], 0.5)

    def test_zscore_centers_and_scales(self, matrix):
        result = normalize(matrix, ["benefit", "benefit"], "zscore")
        assert np.allclose(result.mean(axis=0), 0.0, atol=1e-12)
        assert np.allclose(result.std(axis=0), 1.0)

    def test_linear_max_benefit_and_cost(self, matrix):
        result = normalize(matrix, ["benefit", "cost"], "linear_max")
        assert result[:, 0].max() == pytest.approx(1.0)
        assert result[:, 1].max() == pytest.approx(1.0)  # menor custo -> 1

    def test_invalid_method_raises(self, matrix):
        with pytest.raises(NormalizationError):
            normalize(matrix, ["benefit", "cost"], "inexistente")

    def test_non_finite_raises(self):
        with pytest.raises(NormalizationError):
            normalize(np.array([[1.0, np.nan]]), ["benefit", "benefit"], "vector")

    def test_scale_diagnostics_detects_low_dispersion(self):
        matrix = np.array([[1.0, 10.0], [2.0, 10.001], [3.0, 10.002]])
        report = scale_diagnostics(matrix, ["variavel", "constante"])
        assert report[1]["range"] < report[0]["range"]


class TestWeighting:
    """Métodos de determinação dos pesos."""

    def test_normalize_weights_sums_to_one(self):
        assert normalize_weights([1, 2, 3]).sum() == pytest.approx(1.0)

    def test_negative_weights_rejected(self):
        with pytest.raises(WeightingError):
            normalize_weights([1.0, -0.5])

    def test_zero_sum_rejected(self):
        with pytest.raises(WeightingError):
            normalize_weights([0.0, 0.0])

    def test_expert_weights_renormalized(self):
        specs = {
            "a": MetricSpec(CRITERION_BENEFIT, 2.0),
            "b": MetricSpec(CRITERION_COST, 3.0),
        }
        weights = expert_weights(specs)
        assert weights.sum() == pytest.approx(1.0)
        assert weights[1] > weights[0]

    def test_entropy_favors_dispersed_criterion(self):
        # Coluna 0 muito dispersa, coluna 1 quase constante.
        matrix = np.array([[0.1, 0.50], [0.5, 0.501], [0.9, 0.499]])
        weights = entropy_weights(matrix)
        assert weights[0] > weights[1]
        assert weights.sum() == pytest.approx(1.0)

    def test_critic_penalizes_redundant_criterion(self):
        """Um critério redundante recebe menos peso que um independente.

        As três colunas têm a mesma dispersão; a diferença está apenas na
        estrutura de correlação: as duas primeiras são idênticas (redundantes
        entre si) e a terceira é independente.
        """
        base = np.array([0.1, 0.4, 0.6, 0.9])
        independent = np.array([0.5, 0.1, 0.9, 0.5])
        matrix = np.column_stack([base, base, independent])
        weights = critic_weights(matrix)

        assert weights.sum() == pytest.approx(1.0)
        assert weights[0] == pytest.approx(weights[1], rel=1e-6)
        assert weights[2] > weights[0]

    def test_hybrid_between_components(self):
        expert = np.array([0.8, 0.2])
        statistical = np.array([0.2, 0.8])
        combined = hybrid_weights(expert, statistical, 0.5)
        assert combined.sum() == pytest.approx(1.0)
        assert combined[0] == pytest.approx(0.5, abs=1e-9)

    def test_hybrid_geometric_mean_does_not_revive_zero_expert(self):
        """Peso de especialista quase nulo não é ressuscitado pela variância."""
        expert = np.array([0.999, 0.001])
        statistical = np.array([0.01, 0.99])
        combined = hybrid_weights(expert, statistical, 0.7)
        assert combined[0] > combined[1]

    def test_cap_dominance_enforces_ceiling(self):
        capped = cap_dominance(np.array([0.80, 0.10, 0.10]), max_weight=0.45)
        assert capped.max() <= 0.45 + 1e-9
        assert capped.sum() == pytest.approx(1.0)

    def test_cap_dominance_noop_when_below_ceiling(self):
        weights = np.array([0.4, 0.35, 0.25])
        assert np.allclose(cap_dominance(weights, 0.45), weights)


class TestTopsisCore:
    """Correção do método e transparência das etapas."""

    @pytest.fixture
    def known_case(self):
        """Caso construído com vencedor conhecido: A domina em tudo."""
        metrics = {
            "A": {"CLmax": 2.0, "CDref": 0.010},
            "B": {"CLmax": 1.5, "CDref": 0.020},
            "C": {"CLmax": 1.0, "CDref": 0.030},
        }
        config = make_config(
            {
                "CLmax": MetricSpec(CRITERION_BENEFIT, 0.5),
                "CDref": MetricSpec(CRITERION_COST, 0.5),
            }
        )
        return metrics, config

    def test_dominant_alternative_wins(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert result.ranking()[0]["profile"] == "A"
        assert result.rank_of("A") == 1
        assert result.rank_of("C") == 3

    def test_dominant_alternative_has_closeness_one(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert result.closeness[result.alternatives.index("A")] == pytest.approx(1.0)
        assert result.closeness[result.alternatives.index("C")] == pytest.approx(0.0)

    def test_scores_bounded(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert np.all(result.scores >= 0.0) and np.all(result.scores <= 1.0)

    def test_cost_direction_inverts_preference(self):
        metrics = {"A": {"CD": 0.01}, "B": {"CD": 0.03}}
        cost_config = make_config({"CD": MetricSpec(CRITERION_COST, 1.0)})
        benefit_config = make_config({"CD": MetricSpec(CRITERION_BENEFIT, 1.0)})

        cost = run_topsis(build_decision_matrix(metrics, cost_config), cost_config)
        benefit = run_topsis(build_decision_matrix(metrics, benefit_config), benefit_config)
        assert cost.ranking()[0]["profile"] == "A"
        assert benefit.ranking()[0]["profile"] == "B"

    def test_target_criterion_prefers_closest(self):
        metrics = {
            "perto": {"CM": -0.051},
            "longe": {"CM": -0.200},
            "outro_lado": {"CM": 0.010},
        }
        config = make_config({"CM": MetricSpec(CRITERION_TARGET, 1.0, target=-0.05)})
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert result.ranking()[0]["profile"] == "perto"
        assert result.rank_of("longe") == 3

    def test_target_transform_inverse_gives_same_order(self):
        metrics = {"a": {"CM": -0.06}, "b": {"CM": -0.02}, "c": {"CM": -0.30}}
        config = make_config({"CM": MetricSpec(CRITERION_TARGET, 1.0, target=-0.05)})

        deviation = run_topsis(
            build_decision_matrix(metrics, config, target_transform="deviation"), config
        )
        inverse = run_topsis(
            build_decision_matrix(metrics, config, target_transform="inverse"), config
        )
        assert deviation.ranking()[0]["profile"] == inverse.ranking()[0]["profile"]

    def test_min_bound_penalizes_violation(self):
        metrics = {"ok": {"CM": -0.02, "CL": 1.0}, "viola": {"CM": -0.30, "CL": 1.0}}
        config = make_config(
            {
                "CM": MetricSpec(
                    CRITERION_MIN_BOUND, 0.5, bound=-0.05,
                    violation_policy="penalize", penalty_factor=0.5,
                ),
                "CL": MetricSpec(CRITERION_BENEFIT, 0.5),
            }
        )
        matrix = build_decision_matrix(metrics, config)
        assert matrix.penalties[matrix.alternatives.index("viola")] == pytest.approx(0.5)
        result = run_topsis(matrix, config)
        assert result.ranking()[0]["profile"] == "ok"

    def test_infeasible_policy_zeroes_score(self):
        metrics = {"ok": {"CM": -0.02}, "viola": {"CM": -0.30}}
        config = make_config(
            {
                "CM": MetricSpec(
                    CRITERION_MIN_BOUND, 1.0, bound=-0.05,
                    violation_policy="infeasible",
                )
            }
        )
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert result.score_of("viola") == 0.0
        assert "viola" not in result.top_n(5, feasible_only=True)

    def test_scale_does_not_dominate(self):
        """CL/CD (~80) não pode dominar CD (~0.02) por causa da escala."""
        metrics = {
            "a": {"CL_CDref": 80.0, "CDref": 0.030},
            "b": {"CL_CDref": 79.0, "CDref": 0.010},
        }
        config = make_config(
            {
                "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.5),
                "CDref": MetricSpec(CRITERION_COST, 0.5),
            }
        )
        result = run_topsis(build_decision_matrix(metrics, config), config)
        # 'b' tem CD três vezes menor e CL/CD apenas 1% pior: deve vencer.
        assert result.ranking()[0]["profile"] == "b"

    def test_audit_tables_expose_all_steps(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        audit = result.audit_tables()
        for key in (
            "1_matriz_original", "2_matriz_normalizada", "3_pesos",
            "4_matriz_ponderada", "5_solucao_ideal", "6_solucao_anti_ideal",
            "7_distancia_ideal", "8_distancia_anti_ideal",
            "9_score_final", "10_ranking",
        ):
            assert key in audit

    def test_weighted_matrix_equals_normalized_times_weights(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert np.allclose(
            result.weighted_matrix, result.normalized_matrix * result.weights
        )

    def test_weights_sum_to_one(self, known_case):
        metrics, config = known_case
        result = run_topsis(build_decision_matrix(metrics, config), config)
        assert result.weights.sum() == pytest.approx(1.0)

    def test_scores_only_matches_full_run(self, known_case):
        metrics, config = known_case
        matrix = build_decision_matrix(metrics, config)
        full = run_topsis(matrix, config)
        fast = scores_only(matrix, config, full.weights)
        assert np.allclose(full.scores, fast)

    def test_missing_metric_imputed_as_worst(self):
        metrics = {"a": {"CLmax": 1.5}, "b": {"CLmax": float("nan")}}
        config = make_config({"CLmax": MetricSpec(CRITERION_BENEFIT, 1.0)})
        matrix = build_decision_matrix(metrics, config, missing_policy="worst")
        assert matrix.raw[matrix.alternatives.index("b"), 0] == pytest.approx(1.5)

    def test_missing_metric_drop_policy(self):
        metrics = {"a": {"CLmax": 1.5}, "b": {"CLmax": float("nan")}}
        config = make_config({"CLmax": MetricSpec(CRITERION_BENEFIT, 1.0)})
        matrix = build_decision_matrix(metrics, config, missing_policy="drop")
        assert matrix.alternatives == ["a"]

    def test_no_enabled_metrics_raises(self):
        config = make_config({"CLmax": MetricSpec(CRITERION_BENEFIT, 1.0, enabled=False)})
        with pytest.raises(Exception):
            config.validate()

    def test_empty_alternatives_raises(self):
        config = make_config({"CLmax": MetricSpec(CRITERION_BENEFIT, 1.0)})
        with pytest.raises(DecisionMatrixError):
            build_decision_matrix({}, config)


class TestWeightSensitivity:
    """Estabilidade do ranking e otimização dos pesos."""

    @pytest.fixture
    def case(self):
        metrics = {
            "A": {"CLmax": 1.9, "CDref": 0.012, "alpha_stall": 15.0},
            "B": {"CLmax": 1.8, "CDref": 0.011, "alpha_stall": 14.0},
            "C": {"CLmax": 1.4, "CDref": 0.020, "alpha_stall": 12.0},
            "D": {"CLmax": 1.2, "CDref": 0.025, "alpha_stall": 11.0},
        }
        config = make_config(
            {
                "CLmax": MetricSpec(CRITERION_BENEFIT, 0.4),
                "CDref": MetricSpec(CRITERION_COST, 0.35),
                "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.25),
            }
        )
        return metrics, config

    def test_weight_grid_rows_sum_to_one(self):
        config = WeightSensitivityConfig(weight_min=0.1, weight_max=0.4, weight_step=0.1)
        grid = generate_weight_grid([0.5, 0.3, 0.2], config)
        assert np.allclose(grid.sum(axis=1), 1.0)
        assert np.all(grid >= 0)

    def test_weight_grid_includes_nominal(self):
        config = WeightSensitivityConfig(weight_min=0.1, weight_max=0.4, weight_step=0.1)
        grid = generate_weight_grid([0.5, 0.3, 0.2], config)
        assert np.allclose(grid[0], [0.5, 0.3, 0.2])

    def test_kendall_tau_identical_is_one(self):
        ranks = np.array([1, 2, 3, 4])
        assert kendall_tau(ranks, ranks) == pytest.approx(1.0)

    def test_kendall_tau_reversed_is_minus_one(self):
        assert kendall_tau(np.array([1, 2, 3]), np.array([3, 2, 1])) == pytest.approx(-1.0)

    def test_sensitivity_statistics(self, case):
        metrics, config = case
        matrix = build_decision_matrix(metrics, config)
        nominal = run_topsis(matrix, config)
        sensitivity_config = WeightSensitivityConfig(
            weight_min=0.1, weight_max=0.5, weight_step=0.1
        )
        result = analyze_weight_sensitivity(matrix, config, nominal, sensitivity_config)

        assert result.n_samples > 5
        for stats in result.statistics.values():
            assert 0.0 <= stats["top1_frequency"] <= 1.0
            assert stats["top3_frequency"] >= stats["top1_frequency"]
            assert stats["top5_frequency"] >= stats["top3_frequency"]
            assert 0.0 <= stats["robustness_score"] <= 1.0
        # A soma das frequências de Top 1 é 1 (um vencedor por amostra).
        assert sum(s["top1_frequency"] for s in result.statistics.values()) == pytest.approx(1.0)

    def test_dominant_alternative_is_always_first(self):
        metrics = {
            "domina": {"CLmax": 2.0, "CDref": 0.010},
            "media": {"CLmax": 1.5, "CDref": 0.020},
            "fraca": {"CLmax": 1.0, "CDref": 0.030},
        }
        config = make_config(
            {
                "CLmax": MetricSpec(CRITERION_BENEFIT, 0.5),
                "CDref": MetricSpec(CRITERION_COST, 0.5),
            }
        )
        matrix = build_decision_matrix(metrics, config)
        nominal = run_topsis(matrix, config)
        result = analyze_weight_sensitivity(
            matrix, config, nominal,
            WeightSensitivityConfig(weight_min=0.1, weight_max=0.9, weight_step=0.1),
        )
        assert result.statistics["domina"]["top1_frequency"] == pytest.approx(1.0)
        assert result.kendall_tau_mean == pytest.approx(1.0)

    def test_optimize_weights_avoids_concentration(self, case):
        metrics, config = case
        matrix = build_decision_matrix(metrics, config)
        base = np.array([0.90, 0.05, 0.05])
        optimized, diagnostics = optimize_weights(
            matrix, config, base, n_perturbations=10, max_iterations=6, random_seed=3
        )
        assert optimized.sum() == pytest.approx(1.0)
        assert np.all(optimized >= 0)
        assert diagnostics["weight_entropy_normalized"] > 0.0
        assert -1.0 <= diagnostics["stability_kendall_tau"] <= 1.0


class TestWeightOptimizationBudget:
    """A busca de pesos precisa terminar em tempo previsível."""

    def _matrix(self, n_alternatives: int):
        from core.config import AppConfig
        from core.presets import apply_configuration_preset

        app = AppConfig()
        apply_configuration_preset(app, "wing")
        config = app.topsis
        names = [m for m, spec in config.metrics.items() if spec.enabled][:5]
        rng = np.random.default_rng(3)
        metrics = {
            f"p{i}": {m: float(rng.random() + 0.5) for m in names}
            for i in range(n_alternatives)
        }
        return build_decision_matrix(metrics, config), config

    def test_kendall_e_rapido_em_lote_grande(self):
        """A versão quadrática levava 50 ms; a busca faz dezenas de milhares."""
        rng = np.random.default_rng(0)
        a = np.arange(600.0)
        b = rng.permutation(a)
        started = time.perf_counter()
        for _ in range(50):
            kendall_tau(a, b)
        assert (time.perf_counter() - started) / 50 < 0.010

    def test_kendall_mantem_os_extremos(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert kendall_tau(a, a) == pytest.approx(1.0)
        assert kendall_tau(a, a[::-1]) == pytest.approx(-1.0)

    def test_kendall_com_serie_constante(self):
        """Sem variação não há pares a comparar; não pode devolver nan."""
        a = np.ones(5)
        assert math.isfinite(kendall_tau(a, np.arange(5.0)))

    def test_orcamento_de_tempo_e_respeitado(self):
        matrix, config = self._matrix(300)
        base = np.full(len(matrix.criteria), 1.0 / len(matrix.criteria))
        started = time.perf_counter()
        _, diagnostics = optimize_weights(
            matrix, config, base, max_iterations=10_000, max_seconds=3.0
        )
        elapsed = time.perf_counter() - started
        assert elapsed < 20.0
        assert diagnostics["stopped_early"]
        assert diagnostics["elapsed_seconds"] > 0

    def test_progresso_e_reportado(self):
        matrix, config = self._matrix(120)
        base = np.full(len(matrix.criteria), 1.0 / len(matrix.criteria))
        seen = []
        optimize_weights(
            matrix, config, base, max_iterations=4, max_seconds=60.0,
            progress=lambda done, total, label, detail: seen.append(done),
        )
        assert seen

    def test_cancelamento_interrompe_a_busca(self):
        matrix, config = self._matrix(120)
        base = np.full(len(matrix.criteria), 1.0 / len(matrix.criteria))
        _, diagnostics = optimize_weights(
            matrix, config, base, max_iterations=10_000, max_seconds=60.0,
            cancelled=lambda: True,
        )
        assert "cancelado" in diagnostics["stopped_early"]

    def test_pesos_continuam_validos_apos_interrupcao(self):
        matrix, config = self._matrix(200)
        base = np.full(len(matrix.criteria), 1.0 / len(matrix.criteria))
        weights, _ = optimize_weights(
            matrix, config, base, max_iterations=10_000, max_seconds=2.0
        )
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(weights > 0)


class TestDominanceAndLiftFloor:
    """Proteções contra um perfil vencer por ser extremo num só critério."""

    def _config(self):
        from core.config import AppConfig
        from core.presets import apply_configuration_preset

        app = AppConfig()
        apply_configuration_preset(app, "wing")
        return app.topsis

    def test_contribuicoes_somam_um(self):
        config = self._config()
        names = [m for m, spec in config.metrics.items() if spec.enabled]
        rng = np.random.default_rng(1)
        metrics = {
            f"p{i}": {m: float(rng.random() + 0.5) for m in names}
            for i in range(12)
        }
        matrix = build_decision_matrix(metrics, config)
        result = run_topsis(matrix, config)
        shares = criterion_contributions(result, 0)
        assert sum(shares.values()) == pytest.approx(1.0)

    def test_extremo_em_um_criterio_e_denunciado(self):
        """O padrão exato do perfil invertido: pior em tudo, melhor em um."""
        config = self._config()
        names = [m for m, spec in config.metrics.items() if spec.enabled]
        metrics = {}
        for i in range(10):
            metrics[f"comum{i}"] = {m: 1.0 + 0.01 * i for m in names}
        # Extremo em CLref, medíocre no resto.
        metrics["extremo"] = {m: 0.9 for m in names}
        metrics["extremo"]["CLref"] = 50.0

        matrix = build_decision_matrix(metrics, config)
        result = run_topsis(matrix, config)
        findings = dominance_warnings(result, top=3, threshold=0.6)

        assert findings
        assert findings[0]["perfil"] == "extremo"
        assert findings[0]["criterio_dominante"] == "CLref"
        assert findings[0]["fracao"] > 0.9

    def test_conjunto_equilibrado_nao_gera_alerta(self):
        config = self._config()
        names = [m for m, spec in config.metrics.items() if spec.enabled]
        rng = np.random.default_rng(5)
        metrics = {
            f"p{i}": {m: float(1.0 + 0.2 * rng.random()) for m in names}
            for i in range(20)
        }
        matrix = build_decision_matrix(metrics, config)
        result = run_topsis(matrix, config)
        assert dominance_warnings(result, top=3, threshold=0.95) == []

    def test_piso_de_sustentacao_descarta_quem_nao_sustenta(self):
        config = self._config()
        config.min_reference_lift = 0.0
        names = [m for m, spec in config.metrics.items() if spec.enabled]
        metrics = {
            "bom": {m: 1.0 for m in names},
            "outro": {m: 0.9 for m in names},
            "invertido": {m: 0.5 for m in names},
        }
        metrics["invertido"]["CLref"] = -0.7

        matrix = build_decision_matrix(metrics, config)
        assert "invertido" not in matrix.alternatives
        assert len(matrix.alternatives) == 2

    def test_piso_desligado_mantem_todos(self):
        """Na empenagem invertida, sustentação negativa é o objetivo."""
        config = self._config()
        config.min_reference_lift = None
        names = [m for m, spec in config.metrics.items() if spec.enabled]
        metrics = {
            "bom": {m: 1.0 for m in names},
            "invertido": {m: 0.5 for m in names},
        }
        metrics["invertido"]["CLref"] = -0.7
        matrix = build_decision_matrix(metrics, config)
        assert "invertido" in matrix.alternatives

    def test_preset_de_asa_voadora_usa_alvo_no_momento(self):
        """Piso premiaria o Cm mais positivo do lote, que é um perfil que não voa."""
        from core.config import AppConfig
        from core.presets import apply_configuration_preset

        app = AppConfig()
        apply_configuration_preset(app, "flying_wing")
        spec = app.topsis.metrics["CMref"]
        assert spec.criterion == "target"
        assert spec.target == pytest.approx(0.03)
        assert app.topsis.min_reference_lift == 0.0

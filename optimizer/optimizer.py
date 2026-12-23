r"""Otimizador de perfis com o XFOIL como avaliador aerodinâmico.

Escolha do algoritmo
--------------------

O problema tem as seguintes características, que determinam o método:

* **variáveis contínuas** (coeficientes CST ou amplitudes de Hicks-Henne),
  tipicamente 8 a 16;
* **função objetivo sem gradiente analítico** — cada avaliação é uma execução
  completa do XFOIL;
* **ruidosa e localmente descontínua** — pequenas mudanças de geometria podem
  fazer um ponto da polar deixar de convergir, criando degraus em ``CLmax``;
* **multimodal** — há famílias distintas de perfis com desempenho semelhante;
* **cara** — cada avaliação custa segundos.

Nessas condições, métodos baseados em gradiente (**L-BFGS-B**, **SLSQP**) são
inadequados: a diferenciação numérica amplifica o ruído do XFOIL e produz
direções de busca sem sentido. **Nelder-Mead** é livre de gradiente, mas
puramente local e frágil em mais de ~10 dimensões — fica disponível apenas
como refinamento final de uma solução já boa.

A escolha padrão é a **evolução diferencial** (Storn & Price): populacional,
livre de gradiente, robusta a ruído, com poucos hiperparâmetros e capaz de
escapar de mínimos locais. Quando o usuário declara objetivos genuinamente
conflitantes e quer ver a troca explícita, o **NSGA-II** está disponível
(:mod:`optimizer.nsga2`).

Fluxo de cada avaliação::

    vetor de projeto -> geometria -> restrições geométricas (barato)
                     -> XFOIL -> polar -> métricas
                     -> restrições aerodinâmicas -> função objetivo

Candidatos geometricamente inválidos são rejeitados **antes** do XFOIL, o que
economiza a parte cara do laço.
"""

from __future__ import annotations

import copy

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AnalysisConfig, AppConfig, OptimizerConfig, XfoilConfig
from core.logging_setup import get_logger
from optimizer.constraints import (
    ConstraintReport,
    check_aerodynamics,
    check_geometry,
)
from optimizer.geometry_parameterization import (
    CSTParameterization,
    CSTParameters,
    HicksHenneParameterization,
    ParameterizationError,
)
from optimizer.nsga2 import ParetoSolution, nsga2
from optimizer.shape_envelope import ShapeEnvelope, ShapeToleranceConfig
from optimizer.surrogate import PrefilterStats, SurrogatePrefilter
from optimizer.objectives import ObjectiveEvaluation, ObjectiveFunction, relative_improvement
from xfoil.geometry import Airfoil
from xfoil.polar import Polar, compute_metrics, relative_gain
from xfoil.runner import AnalysisRequest, XfoilRunner

logger = get_logger(__name__)


@dataclass
class IterationRecord:
    """Registro de uma avaliação do otimizador."""

    index: int
    objective: float
    merit: float
    feasible: bool
    metrics: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    elapsed: float = 0.0


@dataclass
class OptimizationResult:
    """Resultado completo da otimização de um perfil.

    Attributes:
        profile: Nome do perfil original.
        original: Geometria de partida.
        optimized: Geometria otimizada.
        original_metrics: Métricas do perfil de partida.
        optimized_metrics: Métricas do perfil otimizado.
        gains: Ganho percentual por métrica (positivo = melhora).
        deltas: Variação absoluta por métrica.
        history: Histórico de avaliações.
        best_objective: Melhor valor de :math:`J`.
        initial_objective: Valor de :math:`J` do perfil de partida.
        design_vector: Vetor de projeto vencedor.
        n_evaluations: Total de avaliações realizadas.
        elapsed: Tempo total [s].
        stop_reason: Motivo da parada.
        pareto_front: Fronteira de Pareto (apenas no modo NSGA-II).
        constraint_report: Estado final das restrições.
        succeeded: ``True`` se a otimização produziu um perfil válido e melhor.
    """

    profile: str
    original: Airfoil
    optimized: Airfoil
    original_metrics: Dict[str, float]
    optimized_metrics: Dict[str, float]
    gains: Dict[str, float] = field(default_factory=dict)
    deltas: Dict[str, float] = field(default_factory=dict)
    history: List[IterationRecord] = field(default_factory=list)
    best_objective: float = float("nan")
    initial_objective: float = float("nan")
    design_vector: Optional[np.ndarray] = None
    n_evaluations: int = 0
    elapsed: float = 0.0
    stop_reason: str = ""
    pareto_front: List[ParetoSolution] = field(default_factory=list)
    constraint_report: Optional[ConstraintReport] = None
    succeeded: bool = True
    original_polar: Optional[Polar] = None
    optimized_polar: Optional[Polar] = None
    prefilter_stats: Optional[PrefilterStats] = None
    shape_envelope: Optional[Dict[str, object]] = None
    #: Parametrização usada (tipo, ordem, vetor semente, limites…), para os
    #: gráficos de pontos de controle. Ver :func:`describe_parameterization`.
    param_info: Optional[Dict[str, object]] = None
    #: Métricas por caso (pontos de projeto e defeitos), original e otimizado:
    #: ``{"original"|"otimizado": {caso: {métrica: valor}}}``.
    case_summary: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None

    def objective_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        """Melhor valor do objetivo acumulado ao longo das avaliações."""
        if not self.history:
            return np.array([]), np.array([])
        idx = np.array([h.index for h in self.history])
        values = np.array([h.objective for h in self.history])
        return idx, np.minimum.accumulate(values)

    def to_json_dict(self, config: AppConfig) -> Dict[str, object]:
        """Serialização completa para ``*_optimization.json``."""
        data = self._json_core(config)
        info = self.param_info or {}
        if info:
            def _l(v):
                return np.asarray(v, float).tolist() if v is not None else None

            data["parameterization"] = {
                "kind": info.get("kind"),
                "order": info.get("order"),
                "fit_rms": info.get("rms"),
                "te_thickness": info.get("te_thickness"),
                "bump_centers": _l(info.get("centers")),
                "seed_vector": _l(info.get("seed")),
                "optimized_vector": _l(self.design_vector),
                "bounds": _l(info.get("bounds")),
            }
        return data

    def _json_core(self, config: AppConfig) -> Dict[str, object]:
        return {
            "profile": self.profile,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "succeeded": self.succeeded,
            "stop_reason": self.stop_reason,
            "xfoil": {
                "reynolds": config.xfoil.reynolds,
                "ncrit": config.xfoil.ncrit,
                "panels": config.xfoil.panels,
                "mach": config.xfoil.mach,
                "iterations": config.xfoil.max_iterations,
            },
            "analysis": {
                "alpha_min": config.analysis.alpha_min,
                "alpha_max": config.analysis.alpha_max,
                "alpha_step": config.analysis.alpha_step,
                "alpha_ref_min": config.analysis.alpha_ref_min,
                "alpha_ref_max": config.analysis.alpha_ref_max,
            },
            "optimizer": {
                "algorithm": config.optimizer.algorithm,
                "parameterization": config.optimizer.parameterization,
                "cst_order": config.optimizer.cst_order,
                "population_size": config.optimizer.population_size,
                "max_iterations": config.optimizer.max_iterations,
                "stall_generations": config.optimizer.stall_generations,
                "n_evaluations": self.n_evaluations,
                "elapsed_seconds": round(self.elapsed, 2),
            },
            "objectives": [
                {
                    "metric": o.metric,
                    "sense": o.sense,
                    "weight": o.weight,
                    "target": o.target,
                }
                for o in config.optimizer.objectives
            ],
            "constraints": {
                "geometry": {
                    "thickness_min": config.optimizer.geometry.thickness_min,
                    "thickness_max": config.optimizer.geometry.thickness_max,
                    "camber_min": config.optimizer.geometry.camber_min,
                    "camber_max": config.optimizer.geometry.camber_max,
                    "le_radius_min": config.optimizer.geometry.le_radius_min,
                    "te_thickness_max": config.optimizer.geometry.te_thickness_max,
                },
                "aerodynamic": [
                    {
                        "metric": c.metric,
                        "operator": c.operator,
                        "value": c.value,
                    }
                    for c in config.optimizer.aero_constraints
                ],
                "final_violations": (
                    self.constraint_report.violations if self.constraint_report else []
                ),
            },
            "objective_value": {
                "initial": self.initial_objective,
                "final": self.best_objective,
                "improvement": (
                    self.initial_objective - self.best_objective
                    if math.isfinite(self.initial_objective)
                    else None
                ),
            },
            "metrics": {
                "original": {k: _safe(v) for k, v in self.original_metrics.items()},
                "optimized": {k: _safe(v) for k, v in self.optimized_metrics.items()},
                "delta": {k: _safe(v) for k, v in self.deltas.items()},
                "gain_percent": {k: _safe(v) for k, v in self.gains.items()},
            },
            "geometry": {
                "original": self.original.geometric_summary(),
                "optimized": self.optimized.geometric_summary(),
            },
            "design_vector": (
                self.design_vector.tolist() if self.design_vector is not None else None
            ),
            "shape_envelope": self.shape_envelope,
            "prefilter": (
                {
                    "evaluated": self.prefilter_stats.evaluated,
                    "rejected": self.prefilter_stats.rejected,
                    "rejection_rate": round(self.prefilter_stats.rejection_rate, 4),
                    "seconds": round(self.prefilter_stats.seconds, 2),
                    "reasons": self.prefilter_stats.reasons,
                }
                if self.prefilter_stats
                else None
            ),
        }


def _safe(value: float) -> Optional[float]:
    """Converte ``nan``/``inf`` em ``None`` para o JSON."""
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


class ProfileOptimizer:
    """Otimiza um perfil por vez usando o XFOIL como avaliador.

    Args:
        config: Configuração completa da aplicação.
        runner: Executor do XFOIL (compartilhado, para reaproveitar o cache).
        progress: Callback ``(avaliação, máximo, melhor_objetivo)``.
        should_stop: Callable consultada a cada avaliação; ``True`` cancela.
        observer: Opcional, só para acompanhar a busca (a interface desenha o
            perfil e os gráficos ao vivo). Recebe ``(evento, dados)``:
            ``"start"`` com o perfil de partida e ``"eval"`` a cada candidato.
            Não altera nada do cálculo; erros nele são ignorados.
    """

    def __init__(
        self,
        config: AppConfig,
        runner: XfoilRunner,
        progress: Optional[Callable[[int, int, float], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        observer: Optional[Callable[[str, Dict[str, object]], None]] = None,
    ) -> None:
        self.config = config
        self.observer = observer
        self.opt_config: OptimizerConfig = config.optimizer
        self.runner = runner
        self.progress = progress
        self.should_stop = should_stop or (lambda: False)
        self._envelope: Optional[ShapeEnvelope] = None
        self._prefilter: Optional[SurrogatePrefilter] = None

    # ------------------------------------------------------------------ #
    def optimize(self, airfoil: Airfoil) -> OptimizationResult:
        """Otimiza um perfil.

        Args:
            airfoil: Geometria de partida, já validada.

        Returns:
            :class:`OptimizationResult`. Em caso de falha na análise do perfil
            original, retorna um resultado com ``succeeded=False`` e a geometria
            original preservada — nunca levanta exceção que interrompa o lote.
        """
        started = time.perf_counter()
        logger.info("=== Otimizando %s ===", airfoil.name)
        mfg = self.opt_config.manufacturing
        if mfg.te_gap > 0:
            # Bordo de fuga com a abertura pedida (TGAP) já na partida: a
            # comparação com o original mede só a mudança de forma, não a do
            # bordo de fuga.
            from xfoil.shapes import set_te_gap

            airfoil = set_te_gap(airfoil, mfg.te_gap, mfg.te_gap_blend, name=airfoil.name)
            logger.info("%s: bordo de fuga aberto em %.2f %% da corda (TGAP, mistura %.2f).",
                        airfoil.name, 100 * mfg.te_gap, mfg.te_gap_blend)

        # --- 1. linha de base -------------------------------------------- #
        base_polar = self._analyze(airfoil, label=f"{airfoil.name}__baseline")
        if base_polar.status == "failed":
            logger.error(
                "[ERROR] Perfil de partida %s não convergiu; otimização abortada.",
                airfoil.name,
            )
            empty = {k: float("nan") for k in ("CLmax", "CLref", "CDref")}
            return OptimizationResult(
                profile=airfoil.name,
                original=airfoil,
                optimized=airfoil.copy(f"{airfoil.name}_optimized"),
                original_metrics=empty,
                optimized_metrics=empty,
                stop_reason="perfil original não convergiu no XFOIL",
                succeeded=False,
                elapsed=time.perf_counter() - started,
            )

        self._payload = None
        if any(o.metric == "payload_kg" for o in self.opt_config.objectives) or any(
                c.metric == "payload_kg" for c in self.opt_config.aero_constraints):
            from performance.payload_metric import PayloadEvaluator

            self._payload = PayloadEvaluator(self.config.performance)
        base_metrics = self._metrics(base_polar)
        self._cases = self._case_definitions()
        self._case_fns = None
        self._case_base = None
        if len(self._cases) > 1:
            self._case_base = {}
            for case in self._cases:
                pol = self._analyze_case(airfoil, case, f"{airfoil.name}__base_{case['label']}")
                if pol.status == "failed":
                    logger.error("[ERROR] %s: caso '%s' não convergiu no perfil de partida; "
                                 "otimização robusta/multiponto abortada.", airfoil.name, case["label"])
                    return OptimizationResult(
                        profile=airfoil.name, original=airfoil, optimized=airfoil.copy(f"{airfoil.name}_optimized"),
                        original_metrics=base_metrics, optimized_metrics=base_metrics,
                        stop_reason=f"caso '{case['label']}' não convergiu no perfil original", succeeded=False,
                        elapsed=time.perf_counter() - started)
                self._case_base[case["label"]] = self._metrics(pol)
            self._case_fns = {
                c["label"]: ObjectiveFunction(self.opt_config.objectives, self._case_base[c["label"]],
                                              penalty_scale=self.opt_config.penalty_scale,
                                              drag_slope_weight=self.opt_config.drag_slope_weight,
                                              drag_slope_limit=self.opt_config.drag_slope_limit)
                for c in self._cases}
            logger.info("%s: %d casos por candidato (%s).", airfoil.name, len(self._cases),
                        ", ".join(c["label"] for c in self._cases))
        objective_fn = ObjectiveFunction(
            self.opt_config.objectives,
            base_metrics,
            penalty_scale=self.opt_config.penalty_scale,
            drag_slope_weight=self.opt_config.drag_slope_weight,
            drag_slope_limit=self.opt_config.drag_slope_limit,
        )

        # Envelope de coerência: mantém o candidato na mesma família do perfil
        # de partida (arqueamento, espessura por estação, reflex).
        coherence = self.opt_config.shape_coherence
        self._envelope = ShapeEnvelope.from_airfoil(
            airfoil,
            ShapeToleranceConfig(
                camber_station=coherence.camber_station,
                thickness_station=coherence.thickness_station,
                camber_rms=coherence.camber_rms,
                le_thickness=coherence.le_thickness,
                enforce_reflex=coherence.enforce_reflex,
                enabled=coherence.enabled,
            ),
            n_stations=coherence.n_stations,
        )

        # Pré-filtro: descarta candidatos claramente ruins antes do XFOIL.
        prefilter_config = self.opt_config.prefilter
        self._prefilter = SurrogatePrefilter(
            constraints=self.opt_config.aero_constraints,
            alpha_min=self.config.analysis.alpha_min,
            alpha_max=self.config.analysis.alpha_max,
            alpha_step=prefilter_config.alpha_step,
            reynolds=self.config.xfoil.reynolds,
            ncrit=self.config.xfoil.ncrit,
            model_size=prefilter_config.model_size,
            enabled=prefilter_config.enabled,
        )

        # --- 2. parametrização -------------------------------------------- #
        try:
            builder, bounds, seed_vector = self._setup_parameterization(airfoil)
            if mfg.te_gap > 0:
                from xfoil.shapes import set_te_gap

                raw_builder = builder

                def builder(vector, name, _raw=raw_builder, _gap=mfg.te_gap, _blend=mfg.te_gap_blend):
                    return set_te_gap(_raw(vector, name), _gap, _blend, name=name)
        except ParameterizationError as exc:
            logger.error("[ERROR] %s: %s", airfoil.name, exc)
            return OptimizationResult(
                profile=airfoil.name,
                original=airfoil,
                optimized=airfoil.copy(f"{airfoil.name}_optimized"),
                original_metrics=base_metrics,
                optimized_metrics=base_metrics,
                stop_reason=f"parametrização falhou: {exc}",
                succeeded=False,
                elapsed=time.perf_counter() - started,
            )

        # --- 3. estado da busca -------------------------------------------- #
        # "Máx. iterações" e "gerações sem melhoria" contam gerações: o
        # orçamento em avaliações usa o tamanho real de cada geração.
        generation, generations = self._generation_size(len(seed_vector))
        state = _SearchState(
            max_evaluations=(generations + 1) * generation,
            max_time=self.opt_config.max_time_seconds,
            stall_limit=self.opt_config.stall_generations * generation,
            tolerance=self.opt_config.tolerance,
            started=started,
        )

        def evaluate(vector: np.ndarray) -> float:
            return self._evaluate_scalar(
                vector, builder, airfoil, objective_fn, state
            )

        self._observe("start", profile=airfoil.name, original=airfoil, polar=base_polar, metrics=base_metrics,
                      param_info={k: v for k, v in (getattr(self, "_param_info", None) or {}).items()
                                  if k != "model"} or None,
                      max_evaluations=state.max_evaluations)

        initial_eval = evaluate(seed_vector)
        state.initial_objective = initial_eval
        logger.info(
            "%s: objetivo inicial J = %.6f (referência).", airfoil.name, initial_eval
        )

        # --- 4. busca ------------------------------------------------------- #
        pareto: List[ParetoSolution] = []
        if self.opt_config.algorithm == "nsga2" and len(self.opt_config.objectives) > 1:
            best_vector, pareto = self._run_nsga2(
                builder, airfoil, objective_fn, state, bounds, seed_vector
            )
        elif self.opt_config.algorithm == "nelder_mead":
            best_vector = self._run_nelder_mead(evaluate, bounds, seed_vector, state)
        else:
            best_vector = self._run_differential_evolution(
                evaluate, bounds, seed_vector, state
            )

        # --- 5. resultado final --------------------------------------------- #
        optimized = builder(best_vector, f"{airfoil.name}_optimized")
        geo_report = check_geometry(optimized, self.opt_config.geometry, airfoil)
        final_polar = self._analyze(optimized, label=f"{airfoil.name}__optimized")

        if final_polar.status == "failed":
            logger.error(
                "[ERROR] %s: perfil otimizado não convergiu na análise final; "
                "mantendo a geometria original.",
                airfoil.name,
            )
            optimized = airfoil.copy(f"{airfoil.name}_optimized")
            final_polar = base_polar
            final_metrics = dict(base_metrics)
            state.stop_reason = "análise final do perfil otimizado falhou"
            succeeded = False
        else:
            final_metrics = self._metrics(final_polar)
            succeeded = True
        case_summary = None
        if self._case_fns is not None:
            opt_cases = {}
            for case in self._cases:
                pol = self._analyze_case(optimized, case, f"{airfoil.name}__final_{case['label']}")
                if pol.status != "failed":
                    opt_cases[case["label"]] = self._metrics(pol)
            case_summary = {"original": self._case_base, "otimizado": opt_cases}

        aero_report = check_aerodynamics(final_metrics, self.opt_config.aero_constraints)
        final_report = geo_report.merge(aero_report)
        if final_report.violations:
            logger.warning(
                "%s: solução final viola restrições — %s",
                airfoil.name, "; ".join(final_report.violations),
            )

        gains, deltas = self._compute_gains(base_metrics, final_metrics)

        result = OptimizationResult(
            profile=airfoil.name,
            original=airfoil,
            optimized=optimized,
            original_metrics=base_metrics,
            optimized_metrics=final_metrics,
            gains=gains,
            deltas=deltas,
            history=state.history,
            best_objective=state.best_value,
            initial_objective=state.initial_objective,
            design_vector=np.asarray(best_vector, dtype=float),
            n_evaluations=state.n_evaluations,
            elapsed=time.perf_counter() - started,
            stop_reason=state.stop_reason or "critério de parada atingido",
            pareto_front=pareto,
            constraint_report=final_report,
            succeeded=succeeded,
            original_polar=base_polar,
            optimized_polar=final_polar,
            prefilter_stats=self._prefilter.stats if self._prefilter else None,
            shape_envelope=self._envelope.describe() if self._envelope else None,
            param_info={k: v for k, v in (getattr(self, "_param_info", None) or {}).items()
                        if k != "model"} or None,
            case_summary=case_summary,
        )
        if result.prefilter_stats and result.prefilter_stats.evaluated:
            logger.info("%s: pré-filtro — %s", airfoil.name, result.prefilter_stats.summary())
        logger.info(
            "%s: otimização concluída em %.1fs, %d avaliações, J: %.6f -> %.6f (%s).",
            airfoil.name, result.elapsed, result.n_evaluations,
            result.initial_objective, result.best_objective, result.stop_reason,
        )
        return result

    # ------------------------------------------------------------------ #
    def _setup_parameterization(
        self, airfoil: Airfoil
    ) -> Tuple[Callable[[np.ndarray, str], Airfoil], List[Tuple[float, float]], np.ndarray]:
        """Prepara o construtor de geometria, os limites e a semente."""
        info = describe_parameterization(airfoil, self.opt_config)
        self._param_info = info
        if info["kind"] == "hicks_henne":
            hh = info["model"]
            base = airfoil.copy()

            def build_hh(vector: np.ndarray, name: str) -> Airfoil:
                return hh.to_airfoil(base, vector, name)

            return build_hh, info["bounds"], np.asarray(info["seed"], float)

        cst = info["model"]
        order = int(info["order"])
        te_thickness = float(info["te_thickness"])
        logger.info(
            "%s: ajuste CST de ordem %d com erro RMS %.2e c.", airfoil.name, order, info["rms"],
        )

        def build_cst(vector: np.ndarray, name: str) -> Airfoil:
            candidate = CSTParameters.from_vector(vector, order, te_thickness)
            return cst.to_airfoil(candidate, name)

        return build_cst, info["bounds"], np.asarray(info["seed"], float)

    # ------------------------------------------------------------------ #
    def _analyze(self, airfoil: Airfoil, label: str) -> Polar:
        """Executa uma análise XFOIL para o otimizador."""
        request = AnalysisRequest(
            airfoil=airfoil,
            xfoil=self.config.xfoil,
            analysis=self.config.analysis,
            label=label,
            tag="optimization",
        )
        return self.runner.run(request)

    def _metrics(self, polar: Polar) -> Dict[str, float]:
        """Métricas da polar, com a carga útil quando algum objetivo a usa."""
        metrics = compute_metrics(polar, self.config.analysis)
        if getattr(self, "_payload", None) is not None:
            metrics["payload_kg"] = self._payload(polar, metrics)
        return metrics

    def _case_definitions(self) -> List[Dict[str, object]]:
        """Pontos de projeto × defeitos avaliados em cada candidato.

        Sem multiponto nem robustez, um caso só: o do projeto (caminho antigo).
        """
        from core.config import FlightPhase

        mp, rb = self.opt_config.multipoint, self.opt_config.robust
        if mp.enabled:
            points = [p if isinstance(p, FlightPhase) else FlightPhase(**p) for p in mp.points]
        else:
            points = [FlightPhase("projeto", float(self.config.xfoil.reynolds), 1.0)]
        cases: List[Dict[str, object]] = []
        for pt in points:
            cases.append(dict(label=pt.name, point=pt.name, reynolds=float(pt.reynolds), weight=float(pt.weight),
                              xtr=None, te=0.0, defect=False))
            if rb.enabled:
                if rb.rough_xtr > 0:
                    cases.append(dict(label=f"{pt.name}·rugoso", point=pt.name, reynolds=float(pt.reynolds),
                                      weight=float(pt.weight), xtr=float(rb.rough_xtr), te=0.0, defect=True))
                if rb.te_thickness > 0:
                    cases.append(dict(label=f"{pt.name}·BF grosso", point=pt.name, reynolds=float(pt.reynolds),
                                      weight=float(pt.weight), xtr=None, te=float(rb.te_thickness), defect=True))
        return cases

    def _analyze_case(self, airfoil: Airfoil, case: Dict[str, object], label: str) -> Polar:
        import copy as _copy

        cfg = _copy.copy(self.config.xfoil)
        cfg.reynolds = float(case["reynolds"])
        foil = airfoil
        if case["te"]:
            from xfoil.shapes import set_te_thickness

            foil = set_te_thickness(airfoil, float(case["te"]), name=airfoil.name)
        xtr = case["xtr"]
        request = AnalysisRequest(airfoil=foil, xfoil=cfg, analysis=self.config.analysis, label=label,
                                  xtr_top=xtr, xtr_bottom=xtr, tag="optimization")
        return self.runner.run(request)

    def _combine_cases(self, values: Dict[str, float]) -> float:
        """J total: por ponto, pior caso ou média com os defeitos; entre pontos, média ponderada."""
        rb = self.opt_config.robust
        by_point: Dict[str, Tuple[float, List[float], float]] = {}
        for case in self._cases:
            v = values[case["label"]]
            clean, defects, w = by_point.get(case["point"], (float("nan"), [], float(case["weight"])))
            if case["defect"]:
                defects.append(v)
            else:
                clean = v
            by_point[case["point"]] = (clean, defects, w)
        total = wsum = 0.0
        for clean, defects, w in by_point.values():
            if defects and rb.mode == "pior":
                j = max([clean] + defects)
            elif defects:
                j = (1 - rb.weight) * clean + rb.weight * float(np.mean(defects))
            else:
                j = clean
            total += w * j
            wsum += w
        return total / wsum if wsum > 0 else float("nan")

    def _evaluate_scalar(
        self,
        vector: np.ndarray,
        builder: Callable[[np.ndarray, str], Airfoil],
        reference: Airfoil,
        objective_fn: ObjectiveFunction,
        state: "_SearchState",
    ) -> float:
        """Avalia um vetor de projeto e devolve :math:`J`."""
        if state.should_stop(self.should_stop):
            return state.best_value if math.isfinite(state.best_value) else 1e6

        started = time.perf_counter()
        state.n_evaluations += 1
        index = state.n_evaluations
        name = f"{reference.name}__cand{index:05d}"

        # 1) geometria + restrições geométricas (barato, antes do XFOIL)
        try:
            candidate = builder(np.asarray(vector, float), name)
        except (ParameterizationError, ValueError) as exc:
            state.record(index, self.opt_config.failure_penalty, 0.0, False,
                         {}, [f"geometria inválida: {exc}"], time.perf_counter() - started)
            return float(self.opt_config.failure_penalty)

        geo_cfg = self.opt_config.geometry
        gap = self.opt_config.manufacturing.te_gap
        if gap > 0 and geo_cfg.te_thickness_max < gap * 1.05:
            # O TGAP fixa o bordo de fuga: o teto de espessura não pode barrá-lo.
            geo_cfg = copy.copy(geo_cfg)
            geo_cfg.te_thickness_max = gap * 1.05 + 1e-4
        geo_report = check_geometry(candidate, geo_cfg, reference)
        mf = self.opt_config.manufacturing.limits()
        if mf.active():
            from xfoil.shapes import check_manufacturing, manufacturing_penalty

            mf_pen = manufacturing_penalty(candidate, mf)
            if mf_pen > 0:
                geo_report.feasible = False
                geo_report.penalty += mf_pen
                geo_report.violations.extend(f"fabricação: {m}" for m in check_manufacturing(candidate, mf))

        # 1b) coerência de forma com a semente (mantém a família do perfil)
        if self._envelope is not None:
            shape_penalty, shape_notes = self._envelope.penalty(candidate)
            if shape_penalty > 0:
                geo_report.feasible = False
                geo_report.penalty += shape_penalty
                geo_report.violations.extend(shape_notes)

        if not geo_report.feasible:
            value = float(
                self.opt_config.failure_penalty * 0.1
                + self.opt_config.penalty_scale * geo_report.penalty
            )
            state.record(index, value, 0.0, False, {}, geo_report.violations,
                         time.perf_counter() - started)
            self._observe_eval(index, candidate, value, False, {}, None, vector, state)
            return value

        # 1c) pré-filtro por modelo substituto (milissegundos, antes do XFOIL)
        if self._prefilter is not None:
            verdict = self._prefilter.evaluate(candidate)
            if not verdict.accepted:
                # Penalização intermediária: pior que um candidato viável, mas
                # melhor que falha de convergência, porque a estimativa é
                # aproximada e a região pode conter soluções boas.
                value = float(self.opt_config.failure_penalty * 0.3)
                state.record(
                    index, value, 0.0, False, {},
                    [f"pré-filtro: {verdict.reason}"],
                    time.perf_counter() - started, vector=np.asarray(vector, float),
                )
                return value

        # 2) XFOIL
        if getattr(self, "_case_fns", None) is not None:
            return self._evaluate_cases(candidate, name, index, vector, state, geo_report, started)
        polar = self._analyze(candidate, label=name)
        if polar.status == "failed":
            value = float(self.opt_config.failure_penalty)
            state.record(index, value, 0.0, False, {},
                         ["XFOIL não convergiu"], time.perf_counter() - started)
            return value

        try:
            metrics = self._metrics(polar)
        except ValueError as exc:
            value = float(self.opt_config.failure_penalty)
            state.record(index, value, 0.0, False, {}, [str(exc)],
                         time.perf_counter() - started)
            return value

        # 3) restrições aerodinâmicas + função objetivo
        aero_report = check_aerodynamics(
            metrics,
            self.opt_config.aero_constraints,
            progress=state.constraint_progress(self.opt_config.constraint_ramp_fraction),
            initial_slack=self.opt_config.constraint_initial_slack,
        )
        combined = geo_report.merge(aero_report)
        evaluation: ObjectiveEvaluation = objective_fn.evaluate(
            metrics, combined.penalty, combined.feasible
        )

        state.record(
            index, evaluation.value, evaluation.merit, combined.feasible,
            metrics, combined.violations + evaluation.notes,
            time.perf_counter() - started, vector=np.asarray(vector, float),
        )
        self._observe_eval(index, candidate, evaluation.value, combined.feasible, metrics, polar, vector, state)
        if self.progress:
            self.progress(index, state.max_evaluations, state.best_value)
        return evaluation.value

    def _evaluate_cases(self, candidate: Airfoil, name: str, index: int, vector, state: "_SearchState",
                        geo_report, started: float) -> float:
        """Avalia o candidato em todos os pontos de projeto e defeitos (robusto/multiponto)."""
        values: Dict[str, float] = {}
        first_metrics: Dict[str, float] = {}
        notes: List[str] = []
        feasible = geo_report.feasible
        for case in self._cases:
            polar = self._analyze_case(candidate, case, f"{name}_{case['label']}")
            if polar.status == "failed":
                value = float(self.opt_config.failure_penalty)
                state.record(index, value, 0.0, False, first_metrics,
                             [f"XFOIL não convergiu no caso '{case['label']}'"], time.perf_counter() - started)
                return value
            try:
                metrics = self._metrics(polar)
            except ValueError as exc:
                value = float(self.opt_config.failure_penalty)
                state.record(index, value, 0.0, False, first_metrics, [str(exc)], time.perf_counter() - started)
                return value
            report = geo_report
            if not case["defect"]:
                # Restrições aerodinâmicas valem nos pontos de projeto, não nos defeitos.
                aero = check_aerodynamics(
                    metrics, self.opt_config.aero_constraints,
                    progress=state.constraint_progress(self.opt_config.constraint_ramp_fraction),
                    initial_slack=self.opt_config.constraint_initial_slack)
                report = geo_report.merge(aero)
                feasible = feasible and report.feasible
                notes += [f"{case['label']}: {v}" for v in aero.violations]
                if not first_metrics:
                    first_metrics = metrics
            ev = self._case_fns[case["label"]].evaluate(metrics, report.penalty, report.feasible)
            values[case["label"]] = ev.value
        value = self._combine_cases(values)
        state.record(index, value, -value, feasible, first_metrics, notes,
                     time.perf_counter() - started, vector=np.asarray(vector, float))
        self._observe_eval(index, candidate, value, feasible, first_metrics, None, vector, state)
        if self.progress:
            self.progress(index, state.max_evaluations, state.best_value)
        return value

    # ------------------------------------------------------------------ #
    def _observe(self, event: str, **data: object) -> None:
        """Avisa o observador (só acompanhamento; nunca interfere na busca)."""
        if self.observer is None:
            return
        try:
            self.observer(event, data)
        except Exception:  # noqa: BLE001 - quem observa não pode derrubar a otimização
            logger.debug("Observador da otimização falhou.", exc_info=True)

    def _observe_eval(self, index: int, candidate: Airfoil, value: float, feasible: bool,
                      metrics: Dict[str, float], polar: Optional[Polar], vector, state: "_SearchState") -> None:
        if self.observer is None:
            return
        self._observe("eval", index=index, candidate=candidate, vector=np.asarray(vector, float).copy(),
                      value=float(value), feasible=bool(feasible),
                      metrics=dict(metrics or {}), polar=polar, improved=state.last_improvement == index,
                      best_value=float(state.best_value), max_evaluations=state.max_evaluations,
                      elapsed=time.perf_counter() - state.started)

    # ------------------------------------------------------------------ #
    def _generation_size(self, n_vars: int) -> Tuple[int, int]:
        """Avaliações por geração e número de gerações do algoritmo configurado.

        Na evolução diferencial (SciPy) ``population_size`` é um multiplicador:
        a população tem ``population_size × n_variáveis`` indivíduos.
        """
        pop = max(1, self.opt_config.population_size)
        if self.opt_config.algorithm == "nsga2" and len(self.opt_config.objectives) > 1:
            return max(8, pop * 2), max(5, self.opt_config.max_iterations // 4)
        if self.opt_config.algorithm == "nelder_mead":
            return pop, self.opt_config.max_iterations
        if self.opt_config.seed_with_original:
            mult = min(max(5, pop), 15)
        else:
            mult = pop
        return mult * max(1, n_vars), self.opt_config.max_iterations

    def _run_differential_evolution(
        self,
        evaluate: Callable[[np.ndarray], float],
        bounds: Sequence[Tuple[float, float]],
        seed: np.ndarray,
        state: "_SearchState",
    ) -> np.ndarray:
        """Executa a evolução diferencial com os critérios de parada configurados."""
        from scipy.optimize import differential_evolution

        def callback(intermediate_result=None, convergence=None) -> bool:  # noqa: ANN001
            """Interrompe por estagnação, tempo ou cancelamento do usuário."""
            return state.should_stop(self.should_stop)

        init: object = "sobol"
        if self.opt_config.seed_with_original:
            # Injeta a semente e uma nuvem em torno dela na população inicial.
            rng = np.random.default_rng(self.opt_config.random_seed)
            b = np.asarray(bounds, float)
            n_pop = max(5, self.opt_config.population_size) * len(seed)
            n_pop = min(n_pop, 15 * len(seed))
            population = rng.uniform(b[:, 0], b[:, 1], size=(n_pop, len(seed)))
            population[0] = np.clip(seed, b[:, 0], b[:, 1])
            spread = 0.1 * (b[:, 1] - b[:, 0])
            for i in range(1, min(5, n_pop)):
                population[i] = np.clip(
                    seed + rng.normal(0.0, spread), b[:, 0], b[:, 1]
                )
            init = population

        try:
            outcome = differential_evolution(
                evaluate,
                bounds=list(bounds),
                strategy="best1bin",
                maxiter=self.opt_config.max_iterations,
                popsize=self.opt_config.population_size,
                tol=self.opt_config.tolerance,
                mutation=(0.5, 1.0),
                recombination=0.7,
                seed=self.opt_config.random_seed,
                polish=False,
                init=init,
                callback=callback,
                workers=1,  # o paralelismo fica a cargo do XFOIL/lote de perfis
            )
            best = np.asarray(outcome.x, dtype=float)
            if not state.stop_reason:
                state.stop_reason = str(getattr(outcome, "message", "convergência"))
        except Exception as exc:  # pragma: no cover - proteção do lote
            logger.error("Evolução diferencial interrompida: %s", exc)
            state.stop_reason = f"erro no otimizador: {exc}"
            best = state.best_vector if state.best_vector is not None else np.asarray(seed)

        # A melhor solução viável já registrada é sempre preferível: se a busca
        # foi interrompida no meio de uma geração, ``outcome.x`` pode ser pior.
        # Reusar o vetor registrado evita uma avaliação extra do XFOIL.
        if state.best_vector is not None and math.isfinite(state.best_value):
            best = state.best_vector
        return best

    def _run_nelder_mead(
        self,
        evaluate: Callable[[np.ndarray], float],
        bounds: Sequence[Tuple[float, float]],
        seed: np.ndarray,
        state: "_SearchState",
    ) -> np.ndarray:
        """Refinamento local por Nelder-Mead (simplex)."""
        from scipy.optimize import minimize

        logger.info(
            "Nelder-Mead selecionado: busca puramente local, adequada apenas para "
            "refinar uma solução já boa."
        )
        outcome = minimize(
            evaluate,
            x0=np.asarray(seed, float),
            method="Nelder-Mead",
            bounds=list(bounds),
            options={
                "maxiter": self.opt_config.max_iterations,
                "xatol": self.opt_config.tolerance,
                "fatol": self.opt_config.tolerance,
                "disp": False,
            },
        )
        state.stop_reason = str(outcome.message)
        best = np.asarray(outcome.x, float)
        if state.best_vector is not None and state.best_value < float(outcome.fun):
            best = state.best_vector
        return best

    def _run_nsga2(
        self,
        builder: Callable[[np.ndarray, str], Airfoil],
        reference: Airfoil,
        objective_fn: ObjectiveFunction,
        state: "_SearchState",
        bounds: Sequence[Tuple[float, float]],
        seed: np.ndarray,
    ) -> Tuple[np.ndarray, List[ParetoSolution]]:
        """Executa o NSGA-II e escolhe o ponto da fronteira pelos pesos do usuário."""
        terms = list(self.opt_config.objectives)

        def multi_evaluate(vector: np.ndarray) -> List[float]:
            # Reaproveita todo o pipeline escalar, mas devolve o vetor de
            # objetivos separados (cada um a minimizar).
            scalar = self._evaluate_scalar(
                vector, builder, reference, objective_fn, state
            )
            record = state.history[-1]
            if not record.metrics:
                return [scalar] * len(terms)
            values = []
            for term in terms:
                baseline = objective_fn.baseline.get(term.metric, float("nan"))
                current = record.metrics.get(term.metric, float("nan"))
                u = relative_improvement(current, baseline, term.sense, term.target)
                values.append(-u if math.isfinite(u) else 1e3)
            if not record.feasible:
                values = [v + 1e2 for v in values]
            return values

        def callback(generation: int, front: List[ParetoSolution]) -> bool:
            return state.should_stop(self.should_stop)

        front = nsga2(
            multi_evaluate,
            bounds=list(bounds),
            population_size=max(8, self.opt_config.population_size * 2),
            generations=max(5, self.opt_config.max_iterations // 4),
            seed_individuals=[np.asarray(seed, float)],
            random_seed=self.opt_config.random_seed,
            callback=callback,
        )
        if not front:
            return np.asarray(seed, float), []

        # Escalariza a fronteira com os pesos declarados para escolher um ponto.
        weights = np.array([objective_fn.weights.get(t.metric, 0.0) for t in terms])
        scores = np.array([float(np.dot(weights, s.objectives)) for s in front])
        best = front[int(np.argmin(scores))]
        state.stop_reason = f"NSGA-II: fronteira com {len(front)} soluções"
        return best.x, front

    # ------------------------------------------------------------------ #
    def _compute_gains(
        self,
        original: Dict[str, float],
        optimized: Dict[str, float],
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Ganhos percentuais e variações absolutas por métrica."""
        senses = {t.metric: (t.sense, t.target) for t in self.opt_config.objectives}
        default_senses = {
            "CLmax": "maximize", "CLref": "maximize", "CLmean": "maximize",
            "CL_CDref": "maximize", "CL_CDmax": "maximize",
            "alpha_stall": "maximize", "CL_alpha": "maximize",
            "CDmin": "minimize", "CDref": "minimize", "CDmax": "minimize",
            "CMref": "target", "CMmin": "maximize", "CMmax": "maximize",
        }
        gains: Dict[str, float] = {}
        deltas: Dict[str, float] = {}
        for metric, value in optimized.items():
            base = original.get(metric, float("nan"))
            deltas[metric] = (
                float(value - base)
                if math.isfinite(value) and math.isfinite(base)
                else float("nan")
            )
            sense, target = senses.get(
                metric, (default_senses.get(metric, "maximize"), None)
            )
            if sense == "target" and target is None:
                # CM sem alvo declarado: o padrão de projeto é aproximar de zero.
                target = 0.0
            gains[metric] = relative_gain(base, value, metric, sense, target)
        return gains, deltas


# --------------------------------------------------------------------------- #
# Estado interno da busca
# --------------------------------------------------------------------------- #


@dataclass
class _SearchState:
    """Controla histórico, melhor solução e critérios de parada."""

    max_evaluations: int
    max_time: float
    stall_limit: int
    tolerance: float
    started: float
    n_evaluations: int = 0
    best_value: float = float("inf")
    best_vector: Optional[np.ndarray] = None
    last_improvement: int = 0
    initial_objective: float = float("nan")
    stop_reason: str = ""
    history: List[IterationRecord] = field(default_factory=list)
    _cancelled: bool = False

    def record(
        self,
        index: int,
        value: float,
        merit: float,
        feasible: bool,
        metrics: Dict[str, float],
        notes: Sequence[str],
        elapsed: float,
        vector: Optional[np.ndarray] = None,
    ) -> None:
        """Registra uma avaliação e atualiza a melhor solução conhecida."""
        self.history.append(
            IterationRecord(
                index=index,
                objective=float(value),
                merit=float(merit),
                feasible=bool(feasible),
                metrics=dict(metrics),
                notes=list(notes),
                elapsed=float(elapsed),
            )
        )
        if feasible and value < self.best_value - self.tolerance:
            self.best_value = float(value)
            self.last_improvement = index
            if vector is not None:
                self.best_vector = np.asarray(vector, float).copy()
            logger.debug("Nova melhor solução na avaliação %d: J = %.6f.", index, value)

    def constraint_progress(self, ramp_fraction: float) -> float:
        """Fração da rampa de restrições já percorrida, em ``[0, 1]``.

        Com ``ramp_fraction = 0`` a rampa é desativada e os limites valem
        integralmente desde a primeira avaliação. Caso contrário, o aperto é
        linear e completa-se quando ``ramp_fraction`` do orçamento de avaliações
        foi consumido — deixando o restante da busca inteiramente sob os limites
        declarados pelo usuário.
        """
        if ramp_fraction <= 0.0:
            return 1.0
        budget = max(1.0, self.max_evaluations * ramp_fraction)
        return float(min(1.0, self.n_evaluations / budget))

    def should_stop(self, external: Callable[[], bool]) -> bool:
        """Avalia todos os critérios de parada."""
        if self._cancelled:
            return True
        if external():
            self.stop_reason = "cancelado pelo usuário"
            self._cancelled = True
            return True
        if self.n_evaluations >= self.max_evaluations:
            self.stop_reason = f"máximo de {self.max_evaluations} avaliações atingido"
            self._cancelled = True
            return True
        elapsed = time.perf_counter() - self.started
        if elapsed >= self.max_time:
            self.stop_reason = f"tempo máximo de {self.max_time:.0f}s atingido"
            self._cancelled = True
            return True
        stalled = self.n_evaluations - self.last_improvement
        if self.last_improvement > 0 and stalled >= self.stall_limit:
            self.stop_reason = f"{stalled} avaliações sem melhoria"
            self._cancelled = True
            return True
        return False


def describe_parameterization(airfoil: Airfoil, opt_config) -> Dict[str, object]:
    """Parametrização de um perfil, como o otimizador a monta.

    Returns:
        ``kind`` (``cst`` ou ``hicks_henne``), ``model`` (objeto da
        parametrização), ``seed`` (vetor de partida), ``bounds`` (limites de
        busca) e, no CST, ``order``, ``te_thickness`` e ``rms`` (erro do ajuste
        [c]); no Hicks-Henne, ``centers``, ``width_exponent`` e ``n_bumps``.
    """
    if opt_config.parameterization == "hicks_henne":
        hh = HicksHenneParameterization(
            n_bumps=opt_config.hicks_henne_bumps, amplitude=opt_config.hicks_henne_amplitude,
        )
        return {"kind": "hicks_henne", "model": hh, "seed": hh.seed_vector(),
                "bounds": hh.bounds(), "centers": np.asarray(hh._centers, float),
                "width_exponent": hh.width_exponent, "n_bumps": hh.n_bumps}
    cst = CSTParameterization(order=opt_config.cst_order)
    params, rms = cst.fit(airfoil)
    bounds = cst.bounds(
        params,
        amplitude=opt_config.cst_bound_amplitude,
        absolute_floor=opt_config.cst_bound_absolute_floor,
        leading_edge_factor=opt_config.cst_leading_edge_factor,
        trailing_edge_factor=opt_config.cst_trailing_edge_factor,
    )
    return {"kind": "cst", "model": cst, "seed": params.to_vector(), "bounds": bounds,
            "order": params.order, "te_thickness": params.te_thickness, "rms": rms}

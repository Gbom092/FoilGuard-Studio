"""Pipeline de seleção: geometrias → XFOIL → métricas → TOPSIS → vencedores.

Implementa o fluxo principal::

    PERFIS DE INPUT -> VALIDAÇÃO -> ANÁLISE XFOIL -> COEFICIENTES
    -> MÉTRICAS -> TOPSIS -> RANKING -> 5 MELHORES -> PASTA DE VENCEDORES
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AppConfig
from core.logging_setup import get_logger
from core.presets import preset_rationale
from iolayer.csv_export import save_coefficients, save_comparison_table, save_table
from iolayer.file_manager import copy_winners
from iolayer.report import ReportBuilder, config_summary
from plots.polars import plot_geometries, plot_polar_set
from plots.topsis_plots import (
    plot_criteria_contribution,
    plot_ranking,
    plot_weight_influence,
    plot_weight_sensitivity,
    plot_weights,
)
from pipelines.context import (
    PipelineCancelled,
    RunContext,
    quarantine_run_failures,
)
from topsis.metrics import DecisionMatrix, build_decision_matrix
from topsis.sensitivity import SensitivityResult, analyze_weight_sensitivity, optimize_weights
from topsis.topsis import TopsisResult, dominance_warnings, run_topsis
from flow.report import FlowFigure, build_flow_figures
from xfoil.imported import load_polar_folder, split_polar_files
from xfoil.geometry import Airfoil, load_airfoil_folder
from xfoil.polar import Polar, compute_metrics
from xfoil.runner import AnalysisRequest

logger = get_logger(__name__)


@dataclass
class SelectionResult:
    """Resultado completo do pipeline de seleção.

    Attributes:
        airfoils: Geometrias carregadas, por nome.
        polars: Polares obtidas, por nome.
        metrics: Métricas por perfil.
        matrix: Matriz de decisão.
        topsis: Resultado do TOPSIS.
        weight_sensitivity: Análise de estabilidade dos pesos (se executada).
        winners: Nomes dos perfis vencedores.
        failures: Falhas de leitura e de análise ``(item, motivo)``.
        suspicious: Perfis que entraram no ranking apesar de a polar ter tido
            pontos descartados por serem fisicamente impossíveis.
        outputs: Arquivos gerados, por categoria.
        optimized_weights_diagnostics: Diagnóstico da otimização de pesos.
    """

    airfoils: Dict[str, Airfoil] = field(default_factory=dict)
    polars: Dict[str, Polar] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    matrix: Optional[DecisionMatrix] = None
    topsis: Optional[TopsisResult] = None
    weight_sensitivity: Optional[SensitivityResult] = None
    winners: List[str] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    #: Perfis que entraram no ranking, mas cuja polar teve pontos descartados.
    suspicious: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)
    optimized_weights_diagnostics: Dict[str, float] = field(default_factory=dict)
    #: Figuras de escoamento 2D dos vencedores (painéis e, opcionalmente, LBM).
    flow_figures: List[FlowFigure] = field(default_factory=list)
    #: Perfis que a empenagem de referência não consegue trimar.
    trim_warnings: List[Tuple[str, str]] = field(default_factory=list)
    #: Sensibilidade construtiva por perfil (com ``robustness`` no TOPSIS).
    robustness: Dict[str, object] = field(default_factory=dict)
    #: Perfis que ficaram fora do ranking final por não passarem pelo
    #: pré-filtro da robustez ``(perfil, motivo)``.
    robustness_excluded: List[Tuple[str, str]] = field(default_factory=list)
    #: Métricas de cada fase de voo, por perfil (``topsis.flight_phases``).
    phase_metrics: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    #: Perfis reprovados pelos filtros práticos ``perfil -> motivo``.
    filtered: Dict[str, str] = field(default_factory=dict)
    #: Perfis da frente de Pareto nos critérios ativos.
    pareto: List[str] = field(default_factory=list)
    #: Ranking com incerteza (Monte Carlo), quando ligado.
    uncertainty: object = None

    @property
    def n_analyzed(self) -> int:
        """Número de perfis com polar utilizável."""
        return sum(1 for p in self.polars.values() if p.status != "failed")


def run_selection(
    context: RunContext,
    input_folder: Optional[Path | str] = None,
    profile_filter: Optional[Sequence[str]] = None,
    export_format: str = "csv",
    generate_plots: bool = True,
    generate_report: bool = True,
) -> SelectionResult:
    """Executa o pipeline completo de seleção.

    Args:
        context: Contexto de execução.
        input_folder: Pasta de perfis; padrão ``inputs/profiles_selection``.
        profile_filter: Nomes de arquivo a incluir (execução em lote parcial).
        export_format: ``csv``, ``xlsx`` ou ``both`` para os coeficientes.
        generate_plots: Gera os gráficos.
        generate_report: Gera o relatório HTML.

    Returns:
        :class:`SelectionResult`.

    Raises:
        PipelineCancelled: Se o usuário cancelar a execução.
        ValueError: Se nenhum perfil válido for carregado.
    """
    config = context.config
    workspace = context.workspace
    reporter = context.reporter
    result = SelectionResult()

    # ------------------------------------------------------------------ #
    reporter.stage("Carregando e validando geometrias")
    folder = Path(input_folder) if input_folder else workspace.selection_inputs()
    polar_files = split_polar_files(folder) if folder.is_dir() else []
    airfoils, failures = load_airfoil_folder(folder, exclude=polar_files)
    result.failures.extend(failures)
    imported, import_failures = load_polar_folder(
        folder, taken_names=[a.name for a in airfoils]
    ) if polar_files else ({}, [])
    result.failures.extend(import_failures)

    if profile_filter:
        wanted = {Path(f).stem.lower() for f in profile_filter}
        airfoils = [
            a for a in airfoils
            if a.name.lower() in wanted
            or (a.source and a.source.stem.lower() in wanted)
        ]
        imported = {
            n: p for n, p in imported.items()
            if n.lower() in wanted
            or Path(str(p.metadata.get("file", ""))).stem.lower() in wanted
        }

    if not airfoils and not imported:
        raise ValueError(
            f"Nenhum perfil válido em {folder}. Verifique se há arquivos .dat "
            f"ou polares prontas e consulte o log para os motivos das rejeições."
        )
    result.airfoils = {a.name: a for a in airfoils}
    reporter.message(f"{len(airfoils)} perfil(is) carregado(s) de {folder.name}.")
    if imported:
        reporter.message(
            f"{len(imported)} polar(es) pronta(s) importada(s) sem XFOIL: "
            f"{', '.join(list(imported)[:8])}{'…' if len(imported) > 8 else ''}."
        )

    # ------------------------------------------------------------------ #
    reporter.stage("Análise XFOIL" if getattr(context.runner, "name", "") != "NeuralFoil"
                   else "Análise NeuralFoil")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado antes da análise XFOIL")

    requests = [
        AnalysisRequest(
            airfoil=a,
            xfoil=config.xfoil,
            analysis=config.analysis,
            tag="selection",
        )
        for a in airfoils
    ]
    polars = context.runner.run_batch(
        requests,
        n_workers=config.runtime.resolved_workers(),
        progress=reporter.progress,
    ) if requests else {}
    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")
    polars = dict(polars)
    polars.update(_extend_past_stall(context, airfoils, polars))
    polars.update(imported)

    result.polars = polars

    failed = [n for n, p in polars.items() if p.status == "failed"]
    for name in failed:
        result.failures.append((name, "; ".join(polars[name].messages) or "XFOIL falhou"))
    if failed:
        reporter.message(
            f"{len(failed)} perfil(is) não convergiram e ficaram fora do ranking: "
            f"{', '.join(failed[:8])}{'…' if len(failed) > 8 else ''}"
        )

    # ------------------------------------------------------------------ #
    reporter.stage("Exportando coeficientes e extraindo métricas")
    coefficient_files: List[Path] = []
    for name, polar in polars.items():
        if polar.status == "failed":
            continue
        coefficient_files.append(
            save_coefficients(polar, workspace.coefficients, export_format)
        )
        try:
            result.metrics[name] = compute_metrics(polar, config.analysis)
        except ValueError as exc:
            result.failures.append((name, f"métricas não calculadas: {exc}"))
            logger.error("[ERROR] %s: %s", name, exc)
            continue

        clt = result.metrics[name].get("CLt_trim", float("nan"))
        if np.isfinite(clt) and abs(clt) > config.analysis.trim.tail_cl_max:
            result.trim_warnings.append(
                (name, f"a empenagem de referência precisaria de CL = {clt:.2f} para "
                       f"trimar (limite {config.analysis.trim.tail_cl_max:.2f}): aumente "
                       "V_H ou recue o CG")
            )

        discarded = int(polar.metadata.get("nonphysical_points", 0) or 0)
        if discarded:
            result.suspicious.append(
                (
                    name,
                    f"{discarded} ponto(s) com arrasto fisicamente impossível "
                    f"foram descartados; restaram "
                    f"{polar.metadata.get('reference_points', 0)} ponto(s) no "
                    "intervalo de referência",
                )
            )
    result.outputs["coefficients"] = coefficient_files

    if not result.metrics:
        raise ValueError(
            "Nenhum perfil produziu métricas válidas. Verifique a instalação do "
            "XFOIL e os logs individuais em outputs/logs."
        )
    reporter.message(f"Métricas calculadas para {len(result.metrics)} perfil(is).")

    # ------------------------------------------------------------------ #
    if config.topsis.flight_phases.enabled:
        reporter.stage("Fases de voo (vários Reynolds)")
        _flight_phase_metrics(context, result, airfoils)
        if reporter.cancelled():
            raise PipelineCancelled("cancelado nas fases de voo")
    if _uses_metric(config, "payload_kg"):
        reporter.stage("Carga útil por perfil")
        from performance.payload_metric import PayloadEvaluator

        evaluator = PayloadEvaluator(config.performance, workspace.root)
        names = list(result.metrics)
        for k, name in enumerate(names, start=1):
            result.metrics[name]["payload_kg"] = evaluator(polars[name], result.metrics[name])
            reporter.progress(k, len(names), name, "ok")
        best = max(names, key=lambda n: result.metrics[n].get("payload_kg", float("-inf"))
                   if np.isfinite(result.metrics[n].get("payload_kg", float("nan"))) else float("-inf"))
        reporter.message(f"Carga útil calculada; maior: {best} com "
                         f"{result.metrics[best].get('payload_kg', float('nan')):.2f} kg.")

    # ------------------------------------------------------------------ #
    reporter.stage("TOPSIS")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado antes do TOPSIS")

    ranked_metrics = result.metrics
    if _uses_robustness(config):
        ranked_metrics = _construction_robustness(context, result)
        reporter.stage("TOPSIS")

    if config.topsis.filters.active():
        from topsis.extensions import apply_filters

        kept, removed = apply_filters(result.airfoils, ranked_metrics, config.topsis.filters)
        result.filtered = removed
        if removed:
            reporter.message(f"{len(removed)} perfil(is) reprovado(s) nos filtros práticos e fora da decisão: "
                             f"{', '.join(list(removed)[:8])}{'…' if len(removed) > 8 else ''}.")
        if not kept:
            raise ValueError("Nenhum perfil passou nos filtros práticos (longarina, CM, bordo de fuga…).")
        ranked_metrics = {k: ranked_metrics[k] for k in kept}

    matrix = build_decision_matrix(ranked_metrics, config.topsis)
    from topsis.extensions import pareto_mask

    mask = pareto_mask(matrix)
    result.pareto = [a for a, m in zip(matrix.alternatives, mask) if m]
    if config.topsis.pareto_only and 2 <= len(result.pareto) < len(matrix.alternatives):
        reporter.message(f"Só a frente de Pareto entra no TOPSIS: {len(result.pareto)} de "
                         f"{len(matrix.alternatives)} perfis.")
        ranked_metrics = {k: ranked_metrics[k] for k in result.pareto}
        matrix = build_decision_matrix(ranked_metrics, config.topsis)
    result.matrix = matrix

    weights = None
    if config.topsis.weight_sensitivity.optimize_weights:
        reporter.message("Otimizando os pesos para maximizar a robustez do ranking…")
        base = np.array(
            [config.topsis.metrics[c].weight for c in matrix.criteria], dtype=float
        )
        settings = config.topsis.weight_sensitivity
        reporter.message(
            f"Buscando pesos robustos sobre {len(matrix.alternatives)} perfis "
            f"(até {settings.optimize_iterations} gerações ou "
            f"{settings.optimize_max_seconds:.0f}s)."
        )
        weights, diagnostics = optimize_weights(
            matrix, config.topsis, base,
            n_perturbations=settings.optimize_perturbations,
            max_iterations=settings.optimize_iterations,
            max_seconds=settings.optimize_max_seconds,
            progress=reporter.progress,
            cancelled=reporter.cancelled,
        )
        if diagnostics.get("stopped_early"):
            reporter.message(
                f"Busca de pesos encerrada antes do fim: "
                f"{diagnostics['stopped_early']}. O melhor vetor encontrado "
                "foi mantido."
            )
        result.optimized_weights_diagnostics = diagnostics
        reporter.message(
            f"Pesos otimizados (Kendall-τ = {diagnostics['stability_kendall_tau']:.3f}, "
            f"peso máximo = {diagnostics['max_weight']:.3f})."
        )

    topsis_result = run_topsis(matrix, config.topsis, weights=weights)
    result.topsis = topsis_result
    result.winners = topsis_result.top_n(config.topsis.top_n_winners)

    unc = config.topsis.uncertainty
    if unc.enabled:
        reporter.stage("Ranking com incerteza (Monte Carlo)")
        from topsis.extensions import uncertain_ranking

        result.uncertainty = uncertain_ranking(
            matrix, config.topsis, topsis_result.weights, samples=unc.samples, weight_spread=unc.weight_spread,
            metric_noise_pct=unc.metric_noise_pct, seed=unc.seed, cancelled=reporter.cancelled)
        top = result.uncertainty.rows()[0] if result.uncertainty.rows() else None
        if top:
            reporter.message(f"{top['perfil']} fica em 1º em {top['1º lugar [%]']:.0f} % dos "
                             f"{result.uncertainty.samples} sorteios.")

    # ------------------------------------------------------------------ #
    if config.topsis.weight_sensitivity.enabled:
        reporter.stage("Sensibilidade do ranking aos pesos")
        result.weight_sensitivity = analyze_weight_sensitivity(
            matrix,
            config.topsis,
            topsis_result,
            progress=lambda done, total: reporter.progress(
                done, total, "combinações de pesos", "running"
            ),
        )

    # ------------------------------------------------------------------ #
    reporter.stage("Exportando ranking e vencedores")
    ranking_rows = topsis_result.ranking()
    weight_rows = [
        {
            "criterio": c,
            "peso": float(w),
            "direcao": d,
            "tipo": matrix.specs[c].criterion,
            "alvo": matrix.specs[c].target,
            "limite": matrix.specs[c].bound,
        }
        for c, w, d in zip(topsis_result.criteria, topsis_result.weights, topsis_result.directions)
    ]
    extra_sheets: Dict[str, List[dict]] = {
        "pesos": weight_rows,
        "matriz_original": topsis_result.audit_tables()["1_matriz_original"],  # type: ignore[arg-type]
        "matriz_normalizada": topsis_result.audit_tables()["2_matriz_normalizada"],  # type: ignore[arg-type]
        "diagnostico_escala": topsis_result.diagnostics,
    }
    if result.weight_sensitivity:
        extra_sheets["robustez_pesos"] = result.weight_sensitivity.table()
    if result.uncertainty is not None:
        extra_sheets["ranking_incerteza"] = result.uncertainty.rows()
    if result.filtered:
        extra_sheets["filtrados"] = [{"perfil": k, "motivo": v} for k, v in result.filtered.items()]
    if result.phase_metrics:
        extra_sheets["fases_de_voo"] = [
            {"perfil": n, "fase": ph, **{k: v for k, v in m.items() if isinstance(v, (int, float))}}
            for n, phases in result.phase_metrics.items() for ph, m in phases.items()]

    result.outputs["ranking"] = save_table(
        ranking_rows, workspace.rankings, "ranking", extra_sheets=extra_sheets
    )
    result.outputs["weights"] = save_table(
        weight_rows, workspace.rankings, "pesos_utilizados", formats=("csv",)
    )
    result.outputs["winners"] = copy_winners(
        result.airfoils, result.winners, workspace.winners
    )

    if result.weight_sensitivity:
        result.outputs["weight_sensitivity"] = save_table(
            result.weight_sensitivity.table(),
            workspace.rankings,
            "sensibilidade_pesos",
        )

    if result.winners:
        result.outputs["comparison"] = save_comparison_table(
            result.metrics,
            result.winners,
            list(topsis_result.criteria),
            workspace.rankings,
            "comparacao_vencedores",
            scores={n: topsis_result.score_of(n) for n in result.winners},
        )

    # ------------------------------------------------------------------ #
    if generate_plots:
        reporter.stage("Gerando gráficos")
        result.outputs["plots"] = _build_plots(context, result)

    flow = config.flow
    if generate_plots and flow.report_mode != "none" and flow.report_top_n > 0 and result.winners:
        reporter.stage("Escoamento 2D dos vencedores")
        alpha = (flow.report_alpha if flow.report_alpha is not None
                 else 0.5 * (config.analysis.alpha_ref_min + config.analysis.alpha_ref_max))
        result.flow_figures = build_flow_figures(
            result.airfoils, result.winners[: flow.report_top_n], alpha, flow,
            workspace.plots / "selection" / "escoamento",
            cancelled=reporter.cancelled, message=reporter.message,
        )
        result.outputs["flow"] = [
            p for f in result.flow_figures for p in (f.panel_image, f.lbm_image) if p
        ]

    if generate_report:
        reporter.stage("Gerando relatório")
        report_path = build_selection_report(context, result)
        result.outputs["report"] = [report_path]

    # A quarentena vem por último: o relatório precisa registrar as falhas
    # antes de os arquivos saírem da pasta de entrada.
    result.outputs.update(
        quarantine_run_failures(context, folder, result.failures, result.airfoils)
    )

    reporter.stage("Concluído")
    reporter.message(
        f"Seleção concluída: {result.n_analyzed} perfil(is) analisado(s), "
        f"vencedor = {result.winners[0] if result.winners else 'n/d'}."
    )
    return result


def _uses_metric(config: AppConfig, name: str) -> bool:
    spec = config.topsis.metrics.get(name)
    return bool(spec is not None and spec.enabled and spec.weight > 0)


def _flight_phase_metrics(context: RunContext, result: SelectionResult, airfoils) -> None:
    """Roda o XFOIL em cada fase de voo e troca as métricas pela média ponderada."""
    import copy as _copy

    from core.config import FlightPhase
    from topsis.extensions import weighted_phase_metrics

    config = context.config
    reporter = context.reporter
    phases = [p if isinstance(p, FlightPhase) else FlightPhase(**p) for p in config.topsis.flight_phases.phases]
    names = [a for a in airfoils if a.name in result.metrics]
    per: Dict[str, Dict[str, Dict[str, float]]] = {a.name: {} for a in names}
    for ph in phases:
        cfg = _copy.deepcopy(config.xfoil)
        cfg.reynolds = float(ph.reynolds)
        requests = [AnalysisRequest(airfoil=a, xfoil=cfg, analysis=config.analysis, tag=f"fase_{ph.name}")
                    for a in names]
        reporter.message(f"Fase '{ph.name}': Re = {ph.reynolds:,.0f}, peso {ph.weight:g}.".replace(",", "."))
        polars = context.runner.run_batch(requests, n_workers=config.runtime.resolved_workers(),
                                          progress=reporter.progress)
        for name, pol in dict(polars).items():
            if pol.status == "failed":
                continue
            try:
                per[name][ph.name] = compute_metrics(pol, config.analysis)
            except ValueError:
                continue
        if reporter.cancelled():
            return
    weights = {ph.name: float(ph.weight) for ph in phases}
    for name, by_phase in per.items():
        if by_phase:
            result.phase_metrics[name] = by_phase
            result.metrics[name] = weighted_phase_metrics(by_phase, weights)
        else:
            result.failures.append((name, "nenhuma fase de voo convergiu"))
            result.metrics.pop(name, None)


def _uses_robustness(config: AppConfig) -> bool:
    spec = config.topsis.metrics.get("robustness")
    return bool(spec is not None and spec.enabled and spec.weight > 0)


def _construction_robustness(context: RunContext, result: SelectionResult) -> Dict[str, Dict[str, float]]:
    """Calcula a robustez construtiva dos candidatos e a põe nas métricas.

    A análise de defeitos custa ~10 a 15 polares por perfil. Por isso, quando
    há mais perfis que ``topsis.robustness_top_k``, um TOPSIS preliminar sem a
    robustez escolhe os candidatos, e só eles seguem para o ranking final: um
    critério calculado para uma parte dos perfis decidiria por imputação.

    Returns:
        Métricas dos perfis que entram no ranking final.
    """
    from construction.simulator import ConstructionSensitivitySimulator

    config = context.config
    reporter = context.reporter
    with_geometry = [n for n in result.metrics if n in result.airfoils]
    for name in result.metrics:
        if name not in result.airfoils:
            result.robustness_excluded.append(
                (name, "polar importada sem geometria: não dá para simular defeitos"))

    candidates = list(with_geometry)
    k = config.topsis.robustness_top_k
    if k and len(candidates) > k:
        pre = copy.deepcopy(config.topsis)
        pre.metrics["robustness"].enabled = False
        if pre.enabled_metrics():
            reporter.stage("Pré-classificação sem a robustez")
            pre_matrix = build_decision_matrix({n: result.metrics[n] for n in candidates}, pre)
            order = run_topsis(pre_matrix, pre).top_n(len(pre_matrix.alternatives))
            keep = order[:k]
            for pos, name in enumerate(order[k:], start=k + 1):
                result.robustness_excluded.append(
                    (name, f"{pos}º na pré-classificação (só os {k} primeiros passam pela "
                           "análise de defeitos; ajuste topsis.robustness_top_k)"))
            candidates = keep
    reporter.message(
        f"Robustez construtiva: {len(candidates)} perfil(is) com defeitos simulados "
        f"(agregação {'pelo pior caso' if config.construction.aggregate_worst_case else 'pela média'}).")

    # Só o índice interessa aqui: lote, mapa na corda, ruído e Reynolds extras
    # ficam para a análise de sensibilidade completa (aba 3).
    light = copy.deepcopy(config)
    light.construction.chordwise.enabled = False
    light.construction.monte_carlo.lot_samples = 0
    light.construction.noise_check = False
    light.construction.extra_reynolds = []
    light.construction.payload_metric = False
    simulator = ConstructionSensitivitySimulator(light, context.runner, progress=reporter.progress)
    for pos, name in enumerate(candidates, start=1):
        if reporter.cancelled():
            raise PipelineCancelled("cancelado durante a análise de robustez")
        reporter.stage(f"Robustez construtiva: {name} ({pos}/{len(candidates)})")
        sens = simulator.analyze_profile(result.airfoils[name])
        result.robustness[name] = sens
        result.metrics[name]["robustness"] = float(sens.robustness)
    return {n: result.metrics[n] for n in candidates}


def _peak_at_sweep_end(polar: Polar, alpha_max: float, margin: float = 1.0) -> bool:
    """``True`` se o CL máximo caiu no fim da varredura (estol não alcançado)."""
    if polar.status == "failed" or polar.n_points < 3:
        return False
    alpha = np.asarray(polar.alpha, dtype=float)
    cl = np.asarray(polar.cl, dtype=float)
    if not np.any(np.isfinite(cl)):
        return False
    a_peak = float(alpha[int(np.nanargmax(cl))])
    a_last = float(np.nanmax(alpha))
    return a_last >= alpha_max - margin and a_peak >= a_last - margin


def _extend_past_stall(
    context: RunContext, airfoils: Sequence[Airfoil], polars: Dict[str, Polar]
) -> Dict[str, Polar]:
    """Reroda o XFOIL além do pico quando a varredura parou antes do estol.

    Sem pontos depois do pico não há docilidade nem ângulo de estol
    confiáveis. Só os perfis cujo CL ainda crescia no fim da faixa são
    rerodados, com ``alpha_max`` estendido em ``analysis.extend_past_stall``
    graus; se o XFOIL não converge além do pico mesmo com a faixa maior, nada
    muda e a métrica fica ausente.
    """
    from dataclasses import replace

    config = context.config
    extra = float(config.analysis.extend_past_stall)
    if extra <= 0:
        return {}
    by_name = {a.name: a for a in airfoils}
    targets = [
        name for name, polar in polars.items()
        if name in by_name and _peak_at_sweep_end(polar, config.analysis.alpha_max)
    ]
    if not targets:
        return {}
    analysis = replace(config.analysis, alpha_max=config.analysis.alpha_max + extra)
    context.reporter.message(
        f"{len(targets)} perfil(is) ainda sem estol no fim da faixa; rerodando o "
        f"XFOIL até {analysis.alpha_max:.1f}° para medir a docilidade."
    )
    requests = [
        AnalysisRequest(airfoil=by_name[n], xfoil=config.xfoil, analysis=analysis,
                        tag="selection_estendida")
        for n in targets
    ]
    extended = context.runner.run_batch(
        requests, n_workers=config.runtime.resolved_workers(),
        progress=context.reporter.progress,
    )
    improved: Dict[str, Polar] = {}
    for name, polar in extended.items():
        if polar.status != "failed" and polar.n_points > polars[name].n_points:
            polar.metadata["extended_past_stall"] = True
            improved[name] = polar
    return improved


def _build_plots(context: RunContext, result: SelectionResult) -> List[Path]:
    """Gera todos os gráficos do pipeline de seleção."""
    workspace = context.workspace
    plots_dir = workspace.plots / "selection"
    written: List[Path] = []

    written.extend(
        plot_polar_set(result.polars, plots_dir, "polares", highlight=result.winners)
    )
    if result.winners:
        written.append(
            plot_geometries(
                [result.airfoils[n] for n in result.winners if n in result.airfoils],
                plots_dir,
                "geometrias_vencedores",
                "Geometrias dos perfis vencedores",
            )
        )
    if result.topsis:
        written.append(plot_ranking(result.topsis, plots_dir))
        written.append(plot_weights(result.topsis, plots_dir))
        written.append(plot_criteria_contribution(result.topsis, plots_dir))
    if result.weight_sensitivity:
        written.extend(plot_weight_sensitivity(result.weight_sensitivity, plots_dir))
        try:
            written.append(plot_weight_influence(result.weight_sensitivity, plots_dir))
        except (ValueError, IndexError) as exc:  # pragma: no cover
            logger.warning("Gráfico de influência dos pesos não gerado: %s", exc)
    return written


def build_selection_report(context: RunContext, result: SelectionResult) -> Path:
    """Monta o relatório HTML consolidado da seleção.

    Args:
        context: Contexto de execução.
        result: Resultado do pipeline.

    Returns:
        Caminho do relatório gerado.
    """
    config = context.config
    workspace = context.workspace
    plots_dir = workspace.plots / "selection"

    report = ReportBuilder(
        "Seleção de perfis aerodinâmicos por TOPSIS",
        f"Configuração: {config.topsis.configuration} — "
        f"Re = {config.xfoil.reynolds:,.0f}".replace(",", "."),
    )

    topsis = result.topsis
    report.cards(
        {
            "Perfis carregados": len(result.airfoils),
            "Analisados com sucesso": result.n_analyzed,
            "Falhas": len(result.failures),
            "Polares com pontos descartados": len(result.suspicious),
            "Critérios no TOPSIS": len(topsis.criteria) if topsis else 0,
            "Vencedor": result.winners[0] if result.winners else "—",
        }
    )

    report.heading("1. Parâmetros da análise")
    report.key_values(config_summary(config, str(getattr(context.runner, 'executable', 'XFOIL'))))
    report.paragraph(
        "<strong>Justificativa dos pesos iniciais:</strong> "
        + preset_rationale(config.topsis.configuration)
    )

    if result.failures:
        items = "".join(
            f"<li><code>{name}</code>: {reason}</li>" for name, reason in result.failures[:40]
        )
        report.note(
            f"<strong>{len(result.failures)} ocorrência(s) registrada(s):</strong>"
            f"<ul>{items}</ul>",
            kind="fail",
        )

    if result.suspicious:
        report.heading("1.1. Perfis com pontos descartados")
        report.paragraph(
            "O XFOIL nem sempre avisa quando não converge: em vez de recusar o "
            "ponto, às vezes devolve um arrasto praticamente nulo. Um ponto "
            "assim produz eficiência de milhares, domina a normalização e leva "
            "o perfil ao topo do ranking por defeito numérico, não por mérito. "
            "Os pontos abaixo do piso físico foram descartados antes do "
            "cálculo; os perfis abaixo são os que perderam pontos e, por isso, "
            "merecem conferência na polar antes de serem levados a sério."
        )
        report.table(
            [{"perfil": n, "observação": m} for n, m in result.suspicious]
        )

    if result.trim_warnings:
        report.note(
            "<strong>Empenagem de referência insuficiente</strong> para trimar: "
            + "; ".join(f"{n}: {m}" for n, m in result.trim_warnings)
            + ". As métricas de trimagem desses perfis supõem uma cauda que estolaria."
        )

    concentration = (
        dominance_warnings(result.topsis) if result.topsis is not None else []
    )
    if concentration:
        report.heading("1.2. Vantagem concentrada em um único critério")
        report.paragraph(
            "O score do TOPSIS é uma razão entre distâncias, e uma razão não "
            "mostra de onde veio o resultado. A decomposição abaixo abre a "
            "distância à solução anti-ideal — a parcela que empurra o perfil "
            "para cima — critério a critério. Um perfil que deve quase toda a "
            "vantagem a um só critério não é o melhor do conjunto: é o mais "
            "extremo naquele critério. Vale conferir se o critério está "
            "formulado corretamente (um alvo costuma ser mais adequado que um "
            "piso) e se o peso reflete a intenção de projeto."
        )
        report.table(concentration)

    report.heading("2. Ranking geral")
    if topsis:
        report.table(topsis.ranking(), highlight_first=True)
        report.image(plots_dir / "topsis_ranking.png", "Score TOPSIS por perfil")

    if result.robustness:
        report.heading("2.1. Robustez construtiva")
        cfg = config.construction
        report.paragraph(
            "Critério <code>robustness</code> = 1/(1 + S), com S o índice de sensibilidade "
            "construtiva do módulo 3: perda ponderada das métricas sob rugosidade, ondulação "
            "entre nervuras, defeito no bordo de ataque e folga no bordo de fuga, agregada "
            + ("pelo <strong>pior caso</strong>." if cfg.aggregate_worst_case else "pela média.")
            + " 1 = nenhuma perda; quanto menor, mais o desempenho depende da qualidade da construção."
        )
        rows = []
        for name, sens in result.robustness.items():
            fam = getattr(sens, "by_family", {}) or {}
            worst = max(fam, key=lambda f: fam[f]) if fam else "—"
            rows.append({
                "perfil": name,
                "robustez": getattr(sens, "robustness", float("nan")),
                "índice S": getattr(sens, "sensitivity_index", float("nan")),
                "defeito mais prejudicial": worst,
                "casos sem convergir": len(getattr(sens, "failed_cases", []) or []),
            })
        rows.sort(key=lambda r: -(r["robustez"] if np.isfinite(r["robustez"]) else -1))
        report.table(rows)
        if result.robustness_excluded:
            items = "".join(f"<li><code>{n}</code>: {why}</li>" for n, why in result.robustness_excluded[:60])
            report.note(f"<strong>Fora do ranking final ({len(result.robustness_excluded)}):</strong>"
                        f"<ul>{items}</ul>", kind="note")

    if result.uncertainty is not None:
        report.heading("2.2. Ranking com incerteza")
        unc = config.topsis.uncertainty
        report.paragraph(
            f"{result.uncertainty.samples} sorteios: pesos com dispersão log-normal de "
            f"{100 * unc.weight_spread:.0f} % em torno dos do especialista e ruído de {unc.metric_noise_pct:g} % "
            "nas métricas (incerteza típica do XFOIL). A tabela mostra com que frequência cada perfil "
            "ficou em 1º e entre os três primeiros: um vencedor que só ganha numa fração pequena dos "
            "sorteios não é uma escolha robusta.")
        report.table(result.uncertainty.rows()[:20], highlight_first=True)
        img = plots_dir / "ranking_incerteza.png"
        try:
            from topsis.extensions import uncertainty_figure

            img.parent.mkdir(parents=True, exist_ok=True)
            if uncertainty_figure(result.uncertainty, img):
                report.image(img, "Probabilidade de cada posição")
        except Exception:  # noqa: BLE001
            pass
    if result.pareto:
        report.heading("2.3. Frente de Pareto")
        report.paragraph(
            f"{len(result.pareto)} perfil(is) não dominado(s) nos critérios ativos (nenhum outro é melhor ou "
            "igual em todos e melhor em pelo menos um): "
            + ", ".join(f"<code>{n}</code>" for n in result.pareto[:40])
            + (" — só eles entraram no TOPSIS." if config.topsis.pareto_only else "."))
    if result.filtered:
        report.heading("2.4. Reprovados nos filtros práticos")
        report.table([{"perfil": k, "motivo": v} for k, v in result.filtered.items()])
    if result.phase_metrics:
        report.heading("2.5. Fases de voo")
        report.paragraph("Métricas usadas no TOPSIS = média ponderada das fases: " + ", ".join(
            f"{getattr(p, 'name', p.get('name') if isinstance(p, dict) else p)} "
            f"(Re {getattr(p, 'reynolds', 0):,.0f}, peso {getattr(p, 'weight', 0):g})".replace(",", ".")
            for p in config.topsis.flight_phases.phases) + ".")

    report.heading("3. Pesos e critérios")
    if topsis:
        report.table(
            [
                {
                    "critério": c,
                    "tipo": result.matrix.specs[c].criterion,
                    "direção efetiva": d,
                    "peso": float(w),
                    "alvo": result.matrix.specs[c].target,
                    "limite": result.matrix.specs[c].bound,
                }
                for c, d, w in zip(topsis.criteria, topsis.directions, topsis.weights)
            ]
        )
        report.image(plots_dir / "topsis_pesos.png", "Comparação entre métodos de ponderação")
        report.image(
            plots_dir / "topsis_contribuicao.png",
            "Contribuição de cada critério para a distância à solução ideal",
        )
        if result.optimized_weights_diagnostics:
            report.key_values(
                result.optimized_weights_diagnostics,
                "Diagnóstico da otimização automática dos pesos",
            )

    report.heading("4. Auditoria do cálculo TOPSIS")
    report.paragraph(
        "As tabelas abaixo reproduzem todas as etapas do método, na ordem em que "
        "são executadas. Nenhum passo é uma caixa-preta."
    )
    if topsis:
        audit = topsis.audit_tables()
        labels = [
            ("1_matriz_original", "1. Matriz de decisão original"),
            ("1b_matriz_efetiva", "1b. Matriz efetiva (critérios-alvo convertidos em desvio)"),
            ("2_matriz_normalizada", f"2. Matriz normalizada ({config.topsis.normalization})"),
            ("4_matriz_ponderada", "4. Matriz ponderada"),
        ]
        for key, title in labels:
            inner = ReportBuilder("")
            inner.table(audit[key])  # type: ignore[arg-type]
            report.collapsible(title, inner)

        inner = ReportBuilder("")
        inner.table(
            [
                {
                    "critério": c,
                    "solução ideal": float(topsis.ideal[j]),
                    "solução anti-ideal": float(topsis.anti_ideal[j]),
                    "direção": topsis.directions[j],
                }
                for j, c in enumerate(topsis.criteria)
            ]
        )
        report.collapsible("5 e 6. Soluções ideal e anti-ideal", inner)

        inner = ReportBuilder("")
        inner.table(
            [
                {
                    "perfil": name,
                    "S+ (distância à ideal)": float(topsis.distance_ideal[i]),
                    "S- (distância à anti-ideal)": float(topsis.distance_anti_ideal[i]),
                    "coeficiente de proximidade": float(topsis.closeness[i]),
                    "penalização": float(topsis.penalties[i]),
                    "score final": float(topsis.scores[i]),
                    "posição": int(topsis.ranks[i]),
                }
                for i, name in enumerate(topsis.alternatives)
            ]
        )
        report.collapsible("7 a 10. Distâncias, score e ranking", inner)

        inner = ReportBuilder("")
        inner.paragraph(
            "O <em>poder discriminante</em> indica quanto o critério separa as "
            "alternativas. Valores muito baixos significam que o critério quase "
            "não influencia o ranking, independentemente do peso atribuído."
        )
        inner.table(topsis.diagnostics)
        report.collapsible("Diagnóstico de escala dos critérios", inner)

    if result.weight_sensitivity:
        report.heading("5. Estabilidade do ranking")
        sens = result.weight_sensitivity
        report.paragraph(
            f"Foram testadas <strong>{sens.n_samples}</strong> combinações de pesos. "
            f"A concordância média de Kendall-τ com o ranking nominal foi "
            f"<strong>{sens.kendall_tau_mean:.3f}</strong> "
            f"({_tau_reading(sens.kendall_tau_mean)})."
        )
        report.table(sens.table())
        report.image(
            plots_dir / "sensibilidade_pesos_frequencias.png",
            "Frequência de aparição no topo do ranking",
        )
        report.image(
            plots_dir / "sensibilidade_pesos_dispersao.png",
            "Dispersão da posição sob variação dos pesos",
        )
        report.image(
            plots_dir / "influencia_pesos.png",
            "Influência do peso de cada critério sobre a posição",
        )

    report.heading("6. Perfis vencedores")
    if result.winners:
        report.paragraph(
            "As geometrias originais foram copiadas para "
            f"<code>{workspace.winners}</code>."
        )
        report.table(
            [
                {"posição": i, "perfil": name, "score": result.topsis.score_of(name)}
                for i, name in enumerate(result.winners, start=1)
            ]
        )
        report.image(plots_dir / "geometrias_vencedores.png", "Geometrias dos vencedores")

    report.heading("7. Polares")
    for stem, caption in (
        ("polares_CL_alpha", "Coeficiente de sustentação"),
        ("polares_CD_alpha", "Coeficiente de arrasto"),
        ("polares_CM_alpha", "Coeficiente de momento"),
        ("polares_CLCD_alpha", "Eficiência aerodinâmica"),
        ("polares_polar_arrasto", "Polar de arrasto"),
    ):
        report.image(plots_dir / f"{stem}.png", caption)

    if result.flow_figures:
        report.heading("8. Escoamento 2D dos vencedores")
        report.paragraph(
            "Cp e linhas de corrente pelo método de painéis (invíscido, instantâneo)"
            + (" e túnel de vento LBM-LES com contorno interpolado de Bouzidi, "
               "médias sobre ciclos completos de desprendimento. Os números do LBM "
               "são qualitativos: a malha resolve Reynolds da ordem de 10³, não o "
               "da asa real." if any(f.lbm for f in result.flow_figures) else ".")
        )
        report.table([f.row() for f in result.flow_figures])
        for f in result.flow_figures:
            report.image(f.panel_image, f"{f.name}: painéis a α = {f.alpha:.1f}°")
            if f.lbm_image:
                report.image(f.lbm_image, f"{f.name}: túnel de vento LBM-LES")

    if result.matrix is not None and result.matrix.dropped_criteria:
        report.note(
            "Critérios retirados do TOPSIS por excesso de valores ausentes: "
            + "; ".join(f"<strong>{k}</strong> ({v})"
                        for k, v in result.matrix.dropped_criteria.items())
            + ". Os pesos restantes foram renormalizados."
        )

    report.heading("9. Conclusões" if result.flow_figures else "8. Conclusões")
    report.paragraph(_selection_conclusions(result))

    return report.save(workspace.reports / "relatorio_selecao.html")


def _tau_reading(tau: float) -> str:
    """Interpretação textual do Kendall-tau médio."""
    if tau >= 0.90:
        return "ranking muito estável"
    if tau >= 0.75:
        return "ranking estável"
    if tau >= 0.55:
        return "estabilidade moderada — revise os pesos"
    return "ranking instável: a escolha depende fortemente dos pesos adotados"


def _selection_conclusions(result: SelectionResult) -> str:
    """Texto de conclusões gerado a partir dos números da execução."""
    if not result.topsis or not result.winners:
        return "Não foi possível concluir a seleção."

    leader = result.winners[0]
    parts = [
        f"O perfil <strong>{leader}</strong> lidera o ranking com score "
        f"{result.topsis.score_of(leader):.4f}."
    ]

    if result.weight_sensitivity:
        stats = result.weight_sensitivity.statistics.get(leader, {})
        top1 = stats.get("top1_frequency", 0.0) * 100
        parts.append(
            f"Sob variação dos pesos, permaneceu em primeiro lugar em "
            f"{top1:.0f}% das {result.weight_sensitivity.n_samples} combinações testadas."
        )
        if top1 < 50:
            runner_up = result.winners[1] if len(result.winners) > 1 else None
            parts.append(
                "Como a liderança não é dominante, a escolha entre os primeiros "
                "colocados deve considerar critérios adicionais — facilidade de "
                "construção, disponibilidade de dados experimentais e robustez "
                "construtiva (ver o módulo de sensibilidade a imprecisões)."
                + (f" O concorrente mais próximo é <strong>{runner_up}</strong>." if runner_up else "")
            )

    weak = [
        d["criterion"] for d in result.topsis.diagnostics
        if float(d.get("discriminative_power", 0)) < 0.05
    ]
    if weak:
        parts.append(
            "Os critérios <code>" + "</code>, <code>".join(weak) + "</code> "
            "apresentaram pouca dispersão entre os perfis analisados e, na prática, "
            "quase não influenciaram o ranking — considere removê-los ou ampliar o "
            "conjunto de perfis candidatos."
        )

    infeasible = [
        r["profile"] for r in result.topsis.ranking() if r.get("feasible") is False
    ]
    if infeasible:
        parts.append(
            f"{len(infeasible)} perfil(is) foram marcados como inviáveis por violarem "
            "limites configurados e receberam score nulo."
        )

    return " ".join(parts)

"""Pipeline de otimização: otimiza cada perfil e ordena os resultados por TOPSIS.

Fluxo::

    PERFIS -> OTIMIZAÇÃO INDIVIDUAL -> XFOIL ITERATIVO -> PERFIL OTIMIZADO
    -> ANÁLISE FINAL -> GANHOS RELATIVOS -> TOPSIS ENTRE OTIMIZADOS -> RANKING
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AppConfig, MetricSpec, TopsisConfig
from core.logging_setup import get_logger
from iolayer.csv_export import save_coefficients, save_table
from iolayer.file_manager import safe_filename, save_geometry
from iolayer.report import ReportBuilder, config_summary
from optimizer.optimizer import OptimizationResult, ProfileOptimizer
from pipelines.context import (
    PipelineCancelled,
    RunContext,
    quarantine_run_failures,
)
from plots.optimization_plots import (
    plot_convergence,
    plot_gains,
    plot_optimization_summary,
    plot_pareto_front,
)
from topsis.metrics import build_decision_matrix
from topsis.topsis import TopsisResult, run_topsis
from xfoil.geometry import Airfoil, load_airfoil_folder

logger = get_logger(__name__)

#: Métricas exibidas nas tabelas de ganho.
GAIN_METRICS = (
    "CLmax", "CLref", "CDref", "CDmax", "CDmin",
    "CMref", "CMmin", "alpha_stall", "CL_CDref", "CL_CDmax",
)


@dataclass
class OptimizationPipelineResult:
    """Resultado do pipeline de otimização.

    Attributes:
        results: Resultado individual por perfil.
        topsis: TOPSIS entre os perfis otimizados.
        ranking_mode: Modo usado (``absolute``, ``relative_gain`` ou ``hybrid``).
        failures: Perfis que falharam ``(nome, motivo)``.
        outputs: Arquivos gerados por categoria.
    """

    results: List[OptimizationResult] = field(default_factory=list)
    topsis: Optional[TopsisResult] = None
    ranking_mode: str = "hybrid"
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)

    @property
    def successful(self) -> List[OptimizationResult]:
        """Otimizações bem-sucedidas."""
        return [r for r in self.results if r.succeeded]


def run_optimization(
    context: RunContext,
    input_folder: Optional[Path | str] = None,
    profile_filter: Optional[Sequence[str]] = None,
    generate_plots: bool = True,
    generate_report: bool = True,
) -> OptimizationPipelineResult:
    """Otimiza todos os perfis de uma pasta, um por vez.

    Args:
        context: Contexto de execução.
        input_folder: Pasta de perfis; padrão ``inputs/profiles_optimization``.
        profile_filter: Subconjunto de arquivos a processar.
        generate_plots: Gera gráficos por perfil e o comparativo de ganhos.
        generate_report: Gera o relatório HTML.

    Returns:
        :class:`OptimizationPipelineResult`.

    Raises:
        PipelineCancelled: Cancelamento pelo usuário.
        ValueError: Nenhum perfil válido encontrado.
    """
    config = context.config
    config.optimizer.validate()
    workspace = context.workspace
    reporter = context.reporter
    outcome = OptimizationPipelineResult(ranking_mode=config.optimizer.final_ranking_mode)

    reporter.stage("Carregando perfis para otimização")
    folder = Path(input_folder) if input_folder else workspace.optimization_inputs()
    airfoils, failures = load_airfoil_folder(folder)
    outcome.failures.extend(failures)

    if profile_filter:
        wanted = {Path(f).stem.lower() for f in profile_filter}
        airfoils = [
            a for a in airfoils
            if a.name.lower() in wanted or (a.source and a.source.stem.lower() in wanted)
        ]
    if not airfoils:
        raise ValueError(f"Nenhum perfil válido em {folder}.")

    reporter.message(
        f"{len(airfoils)} perfil(is) para otimizar com "
        f"'{config.optimizer.algorithm}' e parametrização "
        f"'{config.optimizer.parameterization}'."
    )

    if getattr(context.runner, "name", "") == "NeuralFoil":
        # Com a rede como avaliador único, a peneira (que também é a rede)
        # seria só custo repetido.
        config = config.copy()
        config.optimizer.prefilter.enabled = False
        logger.info("Avaliador único: %s (pré-filtro desligado).", context.runner.executable)

    # ------------------------------------------------------------------ #
    for position, airfoil in enumerate(airfoils, start=1):
        if reporter.cancelled():
            raise PipelineCancelled("otimização cancelada pelo usuário")

        reporter.stage(f"Otimizando {airfoil.name} ({position}/{len(airfoils)})")

        def progress(evaluation: int, maximum: int, best: float) -> None:
            reporter.progress(
                evaluation, maximum, airfoil.name,
                f"J = {best:.5f}" if math.isfinite(best) else "buscando",
            )

        optimizer = ProfileOptimizer(
            config, context.runner, progress=progress,
            should_stop=reporter.should_cancel,
            # Só a interface nova define ``observe`` (perfil e gráficos ao vivo).
            observer=getattr(reporter, "observe", None),
        )
        try:
            result = optimizer.optimize(airfoil)
        except Exception as exc:  # pragma: no cover - proteção do lote
            logger.error("[ERROR] Otimização de %s falhou: %s", airfoil.name, exc)
            outcome.failures.append((airfoil.name, str(exc)))
            continue

        outcome.results.append(result)
        if not result.succeeded:
            outcome.failures.append((airfoil.name, result.stop_reason))

        _export_profile_outputs(context, result, generate_plots)

    if not outcome.results:
        raise ValueError("Nenhum perfil pôde ser otimizado.")

    # ------------------------------------------------------------------ #
    reporter.stage("TOPSIS entre os perfis otimizados")
    outcome.topsis = _rank_optimized(context, outcome)

    reporter.stage("Exportando ranking final")
    outcome.outputs.setdefault("rankings", []).extend(_export_ranking(context, outcome))

    if generate_plots:
        outcome.outputs.setdefault("plots", []).append(
            plot_gains(outcome.results, workspace.plots / "optimization")
        )

    if generate_report:
        reporter.stage("Gerando relatório")
        outcome.outputs["report"] = [build_optimization_report(context, outcome)]

    sources = {a.name: a for a in airfoils}
    outcome.outputs.update(
        quarantine_run_failures(context, folder, outcome.failures, sources)
    )

    reporter.stage("Concluído")
    reporter.message(
        f"Otimização concluída: {len(outcome.successful)}/{len(outcome.results)} "
        f"perfil(is) com sucesso."
    )
    return outcome


# --------------------------------------------------------------------------- #
# Saídas por perfil
# --------------------------------------------------------------------------- #


def _export_profile_outputs(
    context: RunContext, result: OptimizationResult, generate_plots: bool
) -> None:
    """Grava geometria, coeficientes, JSON e gráficos de um perfil otimizado."""
    workspace = context.workspace
    folder = workspace.optimized
    stem = safe_filename(result.profile)

    save_geometry(result.optimized, folder, suffix="")
    # O nome do perfil já contém "_optimized"; garante o padrão exigido.
    expected = folder / f"{stem}_optimized.dat"
    written = folder / f"{safe_filename(result.optimized.name)}.dat"
    if written != expected and written.is_file():
        written.replace(expected)

    if result.optimized_polar and result.optimized_polar.status != "failed":
        polar = result.optimized_polar
        original_name = polar.name
        polar.name = f"{stem}_optimized"
        save_coefficients(polar, folder, "csv")
        polar.name = original_name

    payload = result.to_json_dict(context.config)
    (folder / f"{stem}_optimization.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if generate_plots:
        plots_dir = workspace.plots / "optimization"
        plot_optimization_summary(result, folder, f"{stem}_optimization")
        plot_optimization_summary(result, plots_dir, f"{stem}_optimization")
        plot_convergence(result, plots_dir, f"{stem}_convergencia")
        if result.param_info:
            from plots.parameterization_plots import plot_parameterization

            try:
                plot_parameterization(result.original, result.param_info, plots_dir,
                                      f"{stem}_parametrizacao",
                                      optimized_vector=result.design_vector,
                                      optimized=result.optimized)
            except Exception as exc:  # noqa: BLE001 - a figura não derruba a otimização
                logger.warning("%s: gráfico da parametrização falhou: %s", result.profile, exc)
        if result.pareto_front:
            labels = [t.metric for t in context.config.optimizer.objectives]
            plot_pareto_front(result, labels, plots_dir, f"{stem}_pareto")


# --------------------------------------------------------------------------- #
# Ranking final
# --------------------------------------------------------------------------- #


def _rank_optimized(
    context: RunContext, outcome: OptimizationPipelineResult
) -> Optional[TopsisResult]:
    """Executa o TOPSIS entre os perfis otimizados.

    Três modos são suportados:

    * ``absolute`` — usa as métricas finais. Responde "qual perfil otimizado é
      o melhor?".
    * ``relative_gain`` — usa os ganhos percentuais. Responde "qual perfil
      respondeu melhor à otimização?" — útil para decidir onde investir mais
      esforço de refinamento.
    * ``hybrid`` — combina ambos, acrescentando as colunas de ganho às métricas
      absolutas com metade do peso, que é o compromisso mais informativo para a
      decisão de projeto.
    """
    successful = outcome.successful
    if not successful:
        logger.warning("Nenhuma otimização bem-sucedida; TOPSIS final não executado.")
        return None
    if len(successful) == 1:
        logger.info("Apenas um perfil otimizado; o ranking final é trivial.")

    config = context.config
    mode = config.optimizer.final_ranking_mode
    base_specs = config.topsis.enabled_metrics()

    metrics_by_profile: Dict[str, Dict[str, float]] = {}
    specs: Dict[str, MetricSpec] = {}

    if mode in ("absolute", "hybrid"):
        for name, spec in base_specs.items():
            specs[name] = spec
        for result in successful:
            metrics_by_profile[result.profile] = dict(result.optimized_metrics)

    if mode in ("relative_gain", "hybrid"):
        gain_weight_scale = 0.5 if mode == "hybrid" else 1.0
        for name, spec in base_specs.items():
            key = f"gain_{name}"
            # O ganho já é orientado a "positivo = melhor", então é sempre
            # um critério de benefício, qualquer que seja a métrica de origem.
            specs[key] = MetricSpec(
                criterion="benefit",
                weight=spec.weight * gain_weight_scale,
                enabled=True,
            )
        for result in successful:
            row = metrics_by_profile.setdefault(result.profile, {})
            for name in base_specs:
                row[f"gain_{name}"] = float(result.gains.get(name, 0.0))

    ranking_config = TopsisConfig(
        configuration=config.topsis.configuration,
        normalization=config.topsis.normalization,
        weighting_method=config.topsis.weighting_method,
        hybrid_expert_share=config.topsis.hybrid_expert_share,
        distance_p=config.topsis.distance_p,
        top_n_winners=config.topsis.top_n_winners,
        metrics=specs,
    )
    matrix = build_decision_matrix(metrics_by_profile, ranking_config)
    return run_topsis(matrix, ranking_config)


def _export_ranking(
    context: RunContext, outcome: OptimizationPipelineResult
) -> List[Path]:
    """Exporta ``ranking_optimized.csv``/``.xlsx`` com valores e ganhos."""
    workspace = context.workspace
    by_profile = {r.profile: r for r in outcome.results}

    rows: List[Dict[str, object]] = []
    ordered = (
        [r["profile"] for r in outcome.topsis.ranking()]
        if outcome.topsis
        else [r.profile for r in outcome.results]
    )

    for position, name in enumerate(ordered, start=1):
        result = by_profile.get(str(name))
        if result is None:
            continue
        row: Dict[str, object] = {
            "posicao": position,
            "perfil": result.profile,
            "topsis_score": (
                outcome.topsis.score_of(str(name)) if outcome.topsis else float("nan")
            ),
            "sucesso": result.succeeded,
            "avaliacoes": result.n_evaluations,
            "tempo_s": round(result.elapsed, 1),
            "motivo_parada": result.stop_reason,
        }
        for metric in GAIN_METRICS:
            row[f"{metric}_inicial"] = result.original_metrics.get(metric, float("nan"))
            row[f"{metric}_final"] = result.optimized_metrics.get(metric, float("nan"))
            row[f"ganho_{metric}_%"] = result.gains.get(metric, float("nan"))
        rows.append(row)

    for name, reason in outcome.failures:
        rows.append({"posicao": -1, "perfil": name, "sucesso": False, "motivo_parada": reason})

    geometry_rows = [
        {
            "perfil": r.profile,
            **{f"original_{k}": v for k, v in r.original.geometric_summary().items()},
            **{f"otimizado_{k}": v for k, v in r.optimized.geometric_summary().items()},
        }
        for r in outcome.results
    ]

    return save_table(
        rows,
        workspace.rankings,
        "ranking_optimized",
        extra_sheets={"geometria": geometry_rows},
    )


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #


def build_optimization_report(
    context: RunContext, outcome: OptimizationPipelineResult
) -> Path:
    """Monta o relatório HTML da otimização."""
    config = context.config
    workspace = context.workspace
    plots_dir = workspace.plots / "optimization"

    report = ReportBuilder(
        "Otimização de perfis aerodinâmicos",
        f"Algoritmo: {config.optimizer.algorithm} — "
        f"parametrização: {config.optimizer.parameterization}",
    )

    report.cards(
        {
            "Perfis processados": len(outcome.results),
            "Otimizações bem-sucedidas": len(outcome.successful),
            "Falhas": len(outcome.failures),
            "Avaliações aerodinâmicas": sum(r.n_evaluations for r in outcome.results),
            "Melhor perfil": (
                outcome.topsis.ranking()[0]["profile"] if outcome.topsis else "—"
            ),
        }
    )

    report.heading("1. Parâmetros")
    report.key_values(config_summary(config, str(getattr(context.runner, 'executable', 'XFOIL'))))
    report.key_values(
        {
            "Algoritmo": config.optimizer.algorithm,
            "Parametrização": config.optimizer.parameterization,
            "Ordem CST": config.optimizer.cst_order,
            "População": config.optimizer.population_size,
            "Máx. iterações": config.optimizer.max_iterations,
            "Gerações sem melhoria": config.optimizer.stall_generations,
            "Tempo máximo [s]": config.optimizer.max_time_seconds,
            "Modo do ranking final": config.optimizer.final_ranking_mode,
        },
        "Configuração do otimizador",
    )
    report.table(
        [
            {"métrica": o.metric, "sentido": o.sense, "peso": o.weight, "alvo": o.target}
            for o in config.optimizer.objectives
        ]
    )
    if config.optimizer.aero_constraints:
        report.heading("Restrições aerodinâmicas", 3)
        report.table(
            [
                {"métrica": c.metric, "operador": c.operator, "valor": c.value}
                for c in config.optimizer.aero_constraints
            ]
        )

    report.note(
        "A função objetivo inclui uma <strong>guarda de equilíbrio</strong>: "
        "métricas relevantes que não são objetivos explícitos são monitoradas e "
        "qualquer degradação acima de 5 % é penalizada. Isso evita soluções que "
        "aumentam uma métrica às custas do restante do comportamento do perfil."
    )

    report.heading("2. Ranking final dos perfis otimizados")
    if outcome.topsis:
        report.table(outcome.topsis.ranking(), highlight_first=True)
        report.paragraph(
            f"Modo de ranqueamento: <code>{outcome.ranking_mode}</code>. "
            + {
                "absolute": "Considera apenas o desempenho final.",
                "relative_gain": "Considera apenas o ganho obtido pela otimização.",
                "hybrid": "Combina desempenho final e ganho relativo, com o ganho "
                          "recebendo metade do peso.",
            }[outcome.ranking_mode]
        )

    report.heading("3. Ganhos por perfil")
    report.image(plots_dir / "ganhos_otimizacao.png", "Ganhos percentuais por métrica")
    report.table(
        [
            {
                "perfil": r.profile,
                **{
                    f"Δ{m}": r.deltas.get(m, float("nan"))
                    for m in ("CLmax", "CLref", "CDref", "CMref", "alpha_stall", "CL_CDref")
                },
                **{
                    f"{m} [%]": r.gains.get(m, float("nan"))
                    for m in ("CLmax", "CLref", "CDref", "CMref", "alpha_stall", "CL_CDref")
                },
            }
            for r in outcome.results
        ]
    )

    report.heading("4. Detalhamento por perfil")
    for result in outcome.results:
        stem = safe_filename(result.profile)
        inner = ReportBuilder("")
        inner.key_values(
            {
                "Status": "sucesso" if result.succeeded else "falhou",
                "Motivo da parada": result.stop_reason,
                "Avaliações": result.n_evaluations,
                "Tempo [s]": round(result.elapsed, 1),
                "J inicial": result.initial_objective,
                "J final": result.best_objective,
                "Espessura original": result.original.max_thickness(),
                "Espessura otimizada": result.optimized.max_thickness(),
                "Camber original": result.original.max_camber(),
                "Camber otimizado": result.optimized.max_camber(),
            }
        )
        inner.table(
            [
                {
                    "métrica": m,
                    "original": result.original_metrics.get(m, float("nan")),
                    "otimizado": result.optimized_metrics.get(m, float("nan")),
                    "Δ": result.deltas.get(m, float("nan")),
                    "ganho [%]": result.gains.get(m, float("nan")),
                }
                for m in GAIN_METRICS
            ]
        )
        if result.case_summary:
            cfg_o = context.config.optimizer
            inner.paragraph(
                "Casos avaliados em cada candidato"
                + (f" (otimização robusta, modo <strong>{cfg_o.robust.mode}</strong>)" if cfg_o.robust.enabled else "")
                + (" em vários pontos de projeto" if cfg_o.multipoint.enabled else "")
                + ": o J de cada ponto combina o liso com os defeitos e os pontos entram pelos pesos.")
            keys = [o.metric for o in cfg_o.objectives] + ["CLmax", "CL_CDref", "CDref"]
            keys = list(dict.fromkeys(keys))
            rows = []
            for case, orig in result.case_summary.get("original", {}).items():
                opt = result.case_summary.get("otimizado", {}).get(case, {})
                for k in keys:
                    rows.append({"caso": case, "métrica": k, "original": orig.get(k, float("nan")),
                                 "otimizado": opt.get(k, float("nan"))})
            inner.table(rows)
        if result.constraint_report and result.constraint_report.violations:
            inner.note(
                "Restrições violadas na solução final: "
                + "; ".join(result.constraint_report.violations),
                kind="fail",
            )
        inner.image(plots_dir / f"{stem}_optimization.png", "Geometria e polares")
        if result.param_info:
            info = result.param_info
            if info.get("kind") == "hicks_henne":
                desc = (f"Hicks-Henne com {info.get('n_bumps')} bolhas por superfície: cada "
                        "quadrado é o centro de uma bolha, a seta a amplitude otimizada "
                        "(ampliada) e a faixa os limites de busca.")
            else:
                desc = (f"CST de ordem {info.get('order')} (erro do ajuste ao perfil original "
                        f"RMS {float(info.get('rms', float('nan'))):.1e} c). Em cima, cada ponto "
                        "de controle está onde o coeficiente Aᵢ mais atua na superfície; vazado "
                        "= partida, cheio = otimizado, faixa = quanto ele pode mover a superfície "
                        "dentro dos limites. Embaixo, a função de forma S(ψ) e o polígono de "
                        "controle de Bernstein (Aᵢ em ψ = i/n), com os limites de busca.")
            inner.paragraph(desc)
            inner.image(plots_dir / f"{stem}_parametrizacao.png",
                        "Parametrização e pontos de controle")
        inner.image(plots_dir / f"{stem}_convergencia.png", "Convergência da otimização")
        if result.pareto_front:
            inner.image(plots_dir / f"{stem}_pareto.png", "Fronteira de Pareto")
        report.collapsible(
            f"{result.profile} — {'sucesso' if result.succeeded else 'falhou'}", inner
        )

    if outcome.failures:
        report.heading("5. Falhas")
        report.table([{"perfil": n, "motivo": r} for n, r in outcome.failures])

    report.heading("6. Conclusões")
    report.paragraph(_optimization_conclusions(outcome))

    return report.save(workspace.reports / "relatorio_otimizacao.html")


def _optimization_conclusions(outcome: OptimizationPipelineResult) -> str:
    """Conclusões geradas a partir dos resultados."""
    successful = outcome.successful
    if not successful:
        return "Nenhuma otimização foi concluída com sucesso."

    parts: List[str] = []
    if outcome.topsis:
        leader = outcome.topsis.ranking()[0]["profile"]
        parts.append(f"O melhor resultado global foi <strong>{leader}</strong>.")

    best_gain = max(
        successful,
        key=lambda r: max(
            (v for v in r.gains.values() if math.isfinite(v)), default=-math.inf
        ),
    )
    top_metric = max(
        ((m, v) for m, v in best_gain.gains.items() if math.isfinite(v)),
        key=lambda item: item[1],
        default=(None, 0.0),
    )
    if top_metric[0]:
        parts.append(
            f"O maior ganho isolado foi de {top_metric[1]:.1f}% em "
            f"<code>{top_metric[0]}</code>, no perfil {best_gain.profile}."
        )

    truncated = [r.profile for r in successful if "avaliações" in r.stop_reason or "tempo" in r.stop_reason]
    if truncated:
        parts.append(
            f"{len(truncated)} otimização(ões) pararam por limite de orçamento "
            "(avaliações ou tempo) e não por convergência — aumentar "
            "<code>max_iterations</code> ou <code>max_time_seconds</code> pode "
            "render ganhos adicionais."
        )

    violated = [
        r.profile for r in successful
        if r.constraint_report and r.constraint_report.violations
    ]
    if violated:
        parts.append(
            "Atenção: a solução final de "
            + ", ".join(violated)
            + " ainda viola restrições declaradas. Reveja se os limites são "
            "compatíveis com o perfil de partida."
        )

    return " ".join(parts)

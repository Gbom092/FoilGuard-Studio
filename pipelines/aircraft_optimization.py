"""Pipeline de otimização da configuração da aeronave.

Roda depois da análise: reaproveita as polares de seção já calculadas e busca
a combinação de torções, cordas, envergadura e incidência do profundor que
maximiza a carga útil, respeitando envergadura, margem estática e a exigência
de que o estol comece pela raiz.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from aircraft.optimize import ConfigurationOptimizer, OptimizationOutcome
from core.logging_setup import get_logger
from iolayer.csv_export import save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder
from performance.atmosphere import isa_conditions
from performance.propulsion import build_thrust_model
from pipelines.aircraft import (
    AircraftPipelineResult,
    _geometry_rows,
    _payload_from_polar,
    _spanwise_rows,
)
from pipelines.context import RunContext
from plots.aircraft_plots import (
    plot_aircraft_polar,
    plot_drag_breakdown,
    plot_planform,
    plot_spanwise_load,
    plot_stall_progression,
)

logger = get_logger(__name__)


def run_configuration_optimization(
    context: RunContext,
    analysis: AircraftPipelineResult,
    max_iterations: Optional[int] = None,
    generate_plots: bool = True,
    generate_report: bool = True,
) -> AircraftPipelineResult:
    """Otimiza a configuração a partir de uma análise já feita.

    Args:
        context: Contexto de execução.
        analysis: Resultado da análise da aeronave de partida.
        max_iterations: Sobrescreve as gerações da busca.
        generate_plots: Regenera os gráficos com a configuração otimizada.
        generate_report: Regenera o relatório.

    Returns:
        Novo :class:`AircraftPipelineResult`, agora com a aeronave otimizada.

    Raises:
        ValueError: Análise de partida incompleta.
    """
    if analysis.aircraft is None or analysis.polar is None:
        raise ValueError("A otimização precisa de uma análise concluída.")

    config = context.config
    performance = config.performance
    settings = performance.configuration_optimizer
    reporter = context.reporter
    root = context.workspace.aircraft

    if max_iterations is not None:
        settings.max_iterations = int(max_iterations)

    from structure.mass_change import spar_per_metre

    reporter.stage("Otimizando a configuração")
    thrust = build_thrust_model(
        performance.propulsion, base_dir=context.workspace.root,
        density=isa_conditions(
            performance.mission.altitude_m,
            performance.mission.temperature_offset_c,
        )[2],
    )
    optimizer = ConfigurationOptimizer(
        analysis.aircraft,
        analysis.bank,
        performance,
        thrust,
        settings,
        progress=reporter.progress,
        cancelled=reporter.cancelled,
        workers=int(settings.workers) if int(getattr(settings, "workers", 0) or 0) > 0
        else context.config.runtime.resolved_workers(),
        mass_budget=config.structure.mass,
        spar_kg_per_m=spar_per_metre(analysis),
    )
    reporter.message(
        f"{len(optimizer.variables)} variável(is) de projeto; orçamento de "
        f"aproximadamente {optimizer._budget()} avaliações."
    )

    outcome = optimizer.run()
    for message in outcome.messages:
        reporter.message(message)

    # ------------------------------------------------------------------ #
    result = AircraftPipelineResult(
        aircraft=outcome.aircraft,
        polar=outcome.polar,
        bank=analysis.bank,
        reynolds=analysis.reynolds,
        failures=list(analysis.failures),
    )

    if outcome.aircraft is not None:
        destination = root / "otimizada.yaml"
        outcome.aircraft.save(destination)
        result.outputs["aircraft"] = [destination]
        reporter.message(f"Configuração otimizada gravada em {destination.name}.")

    if outcome.polar is not None:
        try:
            result.payload = _payload_from_polar(
                context, outcome.aircraft, outcome.polar
            )
        except Exception as error:  # noqa: BLE001
            result.failures.append(("carga útil da otimizada", str(error)))

        result.outputs["tables"] = save_table(
            [p.to_row() for p in outcome.polar.points],
            root / "tables",
            f"{safe_filename(outcome.aircraft.name)}_polar3d",
            extra_sheets={
                "variaveis": outcome.comparison_rows(),
                "distribuicao": _spanwise_rows(outcome.polar),
                "geometria": _geometry_rows(outcome.aircraft),
            },
        )

    if generate_plots and outcome.polar is not None:
        reporter.stage("Gerando gráficos da configuração otimizada")
        plots_dir = root / "plots_otimizada"
        written = [plot_planform(outcome.aircraft, plots_dir)]
        for figure in (
            plot_aircraft_polar(outcome.polar, plots_dir),
            plot_spanwise_load(outcome.polar, plots_dir),
            plot_stall_progression(outcome.polar, plots_dir),
            plot_drag_breakdown(outcome.polar, plots_dir),
        ):
            if figure is not None:
                written.append(figure)
        result.outputs["plots"] = written

    if generate_report:
        reporter.stage("Gerando relatório da otimização")
        result.outputs["report"] = [
            _build_report(context, analysis, result, outcome)
        ]

    reporter.stage("Concluído")
    return result


def performance_min(context: RunContext) -> float:
    return float(context.config.performance.flight.rotation_accel_deg_s2)


def _build_report(
    context: RunContext,
    before: AircraftPipelineResult,
    after: AircraftPipelineResult,
    outcome: OptimizationOutcome,
) -> Path:
    """Relatório comparando a configuração de partida com a otimizada."""
    root = context.workspace.aircraft
    settings = context.config.performance.configuration_optimizer

    report = ReportBuilder(
        "Otimização da configuração",
        "Torções, cordas e trimagem ajustadas para maximizar a carga útil",
    )

    gain = (
        outcome.payload_kg - outcome.baseline_payload_kg
        if math.isfinite(outcome.payload_kg)
        and math.isfinite(outcome.baseline_payload_kg)
        else float("nan")
    )
    report.cards(
        {
            "Variáveis de projeto": len(outcome.variables),
            "Avaliações": outcome.evaluations,
            "Tempo de busca": f"{outcome.elapsed:.0f} s",
            "Carga útil inicial": f"{outcome.baseline_payload_kg:.3f} kg",
            "Carga útil otimizada": f"{outcome.payload_kg:.3f} kg",
            "Ganho": f"{gain:+.3f} kg",
        }
    )

    report.heading("1. O que foi otimizado")
    report.paragraph(
        "As variáveis abaixo governam a distribuição de sustentação ao longo "
        "da envergadura — e com ela o arrasto induzido, o lugar onde o estol "
        "começa e o custo da trimagem. As três exigências puxam em direções "
        "diferentes, e é essa disputa que a busca resolve."
    )
    report.table(outcome.comparison_rows())

    report.heading("2. Restrições impostas")
    report.key_values(
        {
            "Envergadura máxima [m]": settings.max_span_m or "sem limite",
            "Área máxima [m²]": settings.max_area_m2 or "sem limite",
            "Margem estática": (
                f"{settings.min_static_margin} a {settings.max_static_margin}"
            ),
            "Início do estol até |y|/(b/2)": settings.max_stall_position,
            "Rotação em V_R [°/s²]": (
                f"{outcome.rotation_accel:.0f} (mínimo {performance_min(context):.0f})"
                if math.isfinite(outcome.rotation_accel) else "não verificada"
            ),
            "Objetivo": settings.objective,
        }
    )

    report.heading("3. Antes e depois")
    rows = []
    for label, item in (("partida", before), ("otimizada", after)):
        if item.polar is None:
            continue
        row = {"configuração": label}
        row.update(item.polar.summary())
        if item.payload is not None:
            row["Carga útil [kg]"] = round(item.payload.payload_kg, 3)
        rows.append(row)
    report.table(rows, highlight_first=False)

    plots = root / "plots_otimizada"
    if (plots / "planta.png").is_file():
        report.image(plots / "planta.png", "Planta da configuração otimizada.")
    if (plots / "distribuicao_envergadura.png").is_file():
        report.image(
            plots / "distribuicao_envergadura.png",
            "Distribuição na envergadura da configuração otimizada.",
        )
    if (plots / "polar_3d.png").is_file():
        report.image(plots / "polar_3d.png", "Polar da configuração otimizada.")

    if outcome.violations:
        report.heading("4. Restrições ainda violadas")
        report.paragraph(
            "A busca não encontrou nenhuma configuração que satisfizesse todos "
            "os limites. O resultado abaixo é o melhor compromisso encontrado, "
            "e cada item precisa de uma decisão de projeto — relaxar o limite "
            "ou mudar algo que a otimização não pode mexer, como a posição do "
            "CG ou o perfil das seções."
        )
        for problem in outcome.violations:
            report.note(problem, "warning")

    if outcome.messages:
        report.heading("5. Observações")
        for message in outcome.messages:
            report.note(message, "note")

    return report.save(root / "reports" / "relatorio_otimizacao_config.html")

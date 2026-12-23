"""Pipeline de desempenho de missão.

Fluxo::

    PERFIS -> XFOIL 2D -> ASA FINITA + AERONAVE -> CORRIDA DE DECOLAGEM
    -> SUBIDA -> BISSEÇÃO NA CARGA -> RANKING EM QUILOGRAMAS

O ponto do módulo é o último passo. Os outros pipelines respondem "qual perfil
é melhor" numa escala adimensional; este responde na unidade que a competição
pontua. Quando os dois rankings discordam — e discordam com frequência — é o
ranking em quilogramas que está certo sobre o que vai acontecer na pista.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger
from iolayer.csv_export import save_coefficients, save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder, config_summary
from performance.aerodynamics import AerodynamicsError, AircraftAerodynamics
from performance.atmosphere import isa_conditions
from performance.payload import PayloadResult, maximum_payload
from performance.propulsion import ThrustModel, build_thrust_model
from performance.providers import from_section_polar
from pipelines.context import (
    PipelineCancelled,
    RunContext,
    quarantine_run_failures,
)
from plots.mission_plots import (
    plot_payload_ranking,
    plot_payload_vs_aero,
    plot_payload_vs_distance,
    plot_takeoff_forces,
)
from xfoil.geometry import load_airfoil_folder
from xfoil.polar import compute_metrics
from xfoil.runner import AnalysisRequest

logger = get_logger(__name__)


@dataclass
class MissionPipelineResult:
    """Resultado do pipeline de desempenho de missão.

    Attributes:
        results: Carga útil por perfil, do maior para o menor.
        metrics: Métricas aerodinâmicas 2D de cada perfil.
        density: Densidade do ar considerada [kg/m³].
        thrust: Modelo de tração usado.
        failures: Falhas ``(item, motivo)``.
        outputs: Arquivos gerados por categoria.
    """

    results: List[PayloadResult] = field(default_factory=list)
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    density: float = float("nan")
    thrust: Optional[ThrustModel] = None
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)


def run_mission(
    context: RunContext,
    input_folder: Optional[Path | str] = None,
    profile_filter: Optional[Sequence[str]] = None,
    generate_plots: bool = True,
    generate_report: bool = True,
    export_format: str = "csv",
) -> MissionPipelineResult:
    """Calcula a carga útil máxima de cada perfil.

    Args:
        context: Contexto de execução.
        input_folder: Pasta de perfis; padrão ``inputs/profiles_selection``.
        profile_filter: Subconjunto de arquivos.
        generate_plots: Gera os gráficos.
        generate_report: Gera o relatório HTML.
        export_format: ``csv`` ou ``xlsx`` para os coeficientes.

    Returns:
        :class:`MissionPipelineResult`.

    Raises:
        PipelineCancelled: Cancelamento pelo usuário.
        ValueError: Nenhum perfil válido ou nenhuma polar convergida.
    """
    config = context.config
    workspace = context.workspace
    reporter = context.reporter
    performance = config.performance
    outcome = MissionPipelineResult()

    root = workspace.mission

    # ------------------------------------------------------------------ #
    reporter.stage("Carregando perfis")
    folder = Path(input_folder) if input_folder else workspace.mission_inputs()
    airfoils, failures = load_airfoil_folder(folder)
    outcome.failures.extend(failures)

    if profile_filter:
        wanted = {Path(f).stem.lower() for f in profile_filter}
        airfoils = [
            a for a in airfoils
            if a.name.lower() in wanted
            or (a.source and a.source.stem.lower() in wanted)
        ]
    if not airfoils:
        raise ValueError(f"Nenhum perfil válido em {folder}.")

    temperature, pressure, density = isa_conditions(
        performance.mission.altitude_m, performance.mission.temperature_offset_c
    )
    outcome.density = density
    outcome.thrust = build_thrust_model(
        performance.propulsion, base_dir=workspace.root, density=density
    )

    reporter.message(
        f"{len(airfoils)} perfil(is); densidade {density:.4f} kg/m³ a "
        f"{performance.mission.altitude_m:.0f} m; pista útil de "
        f"{performance.mission.usable_runway_m:.0f} m."
    )

    # ------------------------------------------------------------------ #
    from pipelines.context import solver_name

    reporter.stage(f"Análise {solver_name(context)}")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado antes da análise XFOIL")

    requests = [
        AnalysisRequest(
            airfoil=a, xfoil=config.xfoil, analysis=config.analysis, tag="mission"
        )
        for a in airfoils
    ]
    polars = context.runner.run_batch(
        requests,
        n_workers=config.runtime.resolved_workers(),
        progress=reporter.progress,
    )

    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")

    for name, polar in polars.items():
        if polar.status == "failed":
            outcome.failures.append(
                (name, "; ".join(polar.messages) or "XFOIL falhou")
            )

    # ------------------------------------------------------------------ #
    reporter.stage("Calculando carga útil")
    coefficient_files: List[Path] = []

    for name, polar in polars.items():
        if polar.status == "failed":
            continue
        if reporter.cancelled():
            raise PipelineCancelled("cancelado durante o cálculo de desempenho")

        coefficient_files.append(
            save_coefficients(polar, root / "coefficients", export_format)
        )
        try:
            metrics = compute_metrics(polar, config.analysis)
        except ValueError as error:
            outcome.failures.append((name, f"métricas não calculadas: {error}"))
            continue
        outcome.metrics[name] = metrics

        try:
            result = _evaluate_profile(
                polar, metrics, performance, outcome.thrust, density
            )
        except AerodynamicsError as error:
            outcome.failures.append((name, str(error)))
            logger.error("[ERROR] %s: %s", name, error)
            continue

        _annotate(result, metrics, performance)
        outcome.results.append(result)

    if not outcome.results:
        raise ValueError(
            "Nenhum perfil produziu resultado de desempenho. Verifique as "
            "polares e os parâmetros da aeronave."
        )

    outcome.results.sort(key=lambda r: r.payload_kg, reverse=True)
    outcome.outputs["coefficients"] = coefficient_files

    # ------------------------------------------------------------------ #
    reporter.stage("Exportando tabelas")
    outcome.outputs["rankings"] = save_table(
        [r.to_row() for r in outcome.results],
        root / "rankings",
        "mission_payload",
        extra_sheets={"varredura_carga": _sweep_rows(outcome.results)},
    )

    if generate_plots:
        reporter.stage("Gerando gráficos")
        plots_dir = root / "plots"
        written = [plot_payload_ranking(outcome.results, plots_dir)]
        curve = plot_payload_vs_distance(
            outcome.results, plots_dir, performance.mission.usable_runway_m
        )
        if curve is not None:
            written.append(curve)
        scatter = plot_payload_vs_aero(
            outcome.results, outcome.metrics, plots_dir
        )
        if scatter is not None:
            written.append(scatter)
        for result in outcome.results:
            figure = plot_takeoff_forces(
                result, plots_dir, f"{safe_filename(result.profile)}_corrida",
                obstacle_height_m=performance.mission.obstacle_height_m,
                runway_m=performance.mission.usable_runway_m,
            )
            if figure is not None:
                written.append(figure)
        outcome.outputs["plots"] = written

    if generate_report:
        reporter.stage("Gerando relatório")
        outcome.outputs["report"] = [build_mission_report(context, outcome)]

    load_failures = [
        (name, reason) for name, reason in outcome.failures if "/" not in name
    ]
    sources = {a.name: a for a in airfoils}
    outcome.outputs.update(
        quarantine_run_failures(context, folder, load_failures, sources)
    )

    reporter.stage("Concluído")
    best = outcome.results[0]
    reporter.message(
        f"Maior carga útil: {best.profile} com {best.payload_kg:.2f} kg "
        f"(limitado por {best.limiting})."
    )
    return outcome


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #


def _evaluate_profile(polar, metrics, performance, thrust, density) -> PayloadResult:
    """Monta a aerodinâmica 3D e busca a carga útil de um perfil."""
    cl_max = metrics.get("CLmax", float("nan"))

    free = AircraftAerodynamics.from_polar(
        polar, performance.aircraft, cl_max_section=cl_max, in_ground_effect=False
    )
    coefficients, ceiling = from_section_polar(free, performance.aircraft)
    return maximum_payload(
        coefficients, ceiling, free, thrust, performance.aircraft,
        performance.mission, density, profile_name=polar.name,
    )


def _annotate(result: PayloadResult, metrics: Dict[str, float], performance) -> None:
    """Acrescenta observações de leitura ao resultado.

    Duas armadilhas justificam este passo. A primeira é a polar truncada: se a
    varredura de alpha não alcançou o estol, o ``CLmax`` é o último ponto
    convergido e **não** o máximo real — a carga sai subestimada, e o usuário
    precisa saber disso antes de descartar um perfil. A segunda é a atitude de
    corrida fora da faixa analisada, que faria o arrasto de rolagem vir de uma
    extrapolação achatada.
    """
    alpha_stall = metrics.get("alpha_stall", float("nan"))
    ground_alpha = performance.aircraft.ground_alpha_deg

    if math.isfinite(alpha_stall) and ground_alpha > alpha_stall:
        result.notes.append(
            f"A atitude de corrida ({ground_alpha:.1f}°) está acima do estol "
            f"({alpha_stall:.1f}°): revise o trem de pouso ou a incidência."
        )
    if result.limiting == "subida":
        result.notes.append(
            "A carga é limitada pela subida, não pela pista: ganho aqui vem de "
            "tração, não de perfil."
        )
    run = result.takeoff
    if run is not None and math.isfinite(run.ground_roll_m):
        obstacle_leg = run.distance_to_obstacle_m - run.ground_roll_m
        if math.isfinite(obstacle_leg) and obstacle_leg > 0.4 * run.distance_to_obstacle_m:
            result.notes.append(
                f"Do total de {run.distance_to_obstacle_m:.1f} m, "
                f"{obstacle_leg:.1f} m foram gastos entre a rotação e o "
                "obstáculo: a decolagem é limitada pela subida inicial, não "
                "pela aceleração."
            )
    if run is not None and run.stalled:
        result.notes.append(
            "A trajetória encostou no CLmax: a rotação está sendo comandada "
            "além do que a asa sustenta. Reduza 'max_pitch_deg'."
        )


def _sweep_rows(results: Sequence[PayloadResult]) -> List[Dict[str, object]]:
    """Tabela longa perfil × carga × distância."""
    rows: List[Dict[str, object]] = []
    for result in results:
        for point in result.sweep:
            row: Dict[str, object] = {"perfil": result.profile}
            row.update(point)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #


def build_mission_report(
    context: RunContext, outcome: MissionPipelineResult
) -> Path:
    """Monta o relatório HTML do desempenho de missão."""
    config = context.config
    performance = config.performance
    root = context.workspace.mission
    plots_dir = root / "plots"

    report = ReportBuilder(
        "Desempenho de missão",
        "Carga útil máxima na pista disponível, por perfil aerodinâmico",
    )

    best = outcome.results[0] if outcome.results else None
    report.cards(
        {
            "Perfis avaliados": len(outcome.results),
            "Melhor perfil": best.profile if best else "—",
            "Carga útil máxima": f"{best.payload_kg:.2f} kg" if best else "—",
            "Pista útil": f"{performance.mission.usable_runway_m:.0f} m",
            "Densidade do ar": f"{outcome.density:.4f} kg/m³",
        }
    )

    report.heading("1. Premissas")
    report.paragraph(
        "O cálculo parte da polar 2D de cada perfil, corrige para asa finita, "
        "soma o arrasto do restante da aeronave e integra a corrida de "
        "decolagem. A carga útil é a maior massa que ainda decola dentro da "
        "pista e sobe acima da razão mínima exigida."
    )
    report.key_values(config_summary(config))
    report.key_values(
        {
            "Área alar [m²]": performance.aircraft.wing_area_m2,
            "Envergadura [m]": performance.aircraft.wing_span_m,
            "Alongamento": f"{performance.aircraft.aspect_ratio:.2f}",
            "Massa vazia [kg]": performance.aircraft.empty_mass_kg,
            "CD0 do restante": performance.aircraft.cd0_extra,
            "Fator de Oswald": performance.aircraft.oswald_efficiency,
            "CLmax asa / perfil": performance.aircraft.cl_3d_factor,
            "Atitude de corrida [°]": performance.aircraft.ground_alpha_deg,
            "Atrito de rolamento": performance.aircraft.rolling_friction,
            "Efeito solo": performance.aircraft.ground_effect,
        },
        title="Aeronave",
    )
    if outcome.thrust is not None:
        report.key_values(outcome.thrust.describe(), title="Propulsão")
    report.key_values(
        {
            "Pista [m]": performance.mission.runway_length_m,
            "Margem descontada [m]": performance.mission.safety_margin_m,
            "Altitude [m]": performance.mission.altitude_m,
            "Desvio de temperatura [°C]": performance.mission.temperature_offset_c,
            "Vento de proa [m/s]": performance.mission.headwind_ms,
            "V_rotação / V_estol": performance.mission.rotation_margin,
            "V_subida / V_estol": performance.mission.climb_speed_factor,
            "Razão de subida mínima [m/s]": performance.mission.min_climb_rate_ms,
        },
        title="Missão",
    )

    report.heading("2. Ranking em quilogramas")
    report.table([r.to_row() for r in outcome.results], highlight_first=True)
    report.image(plots_dir / "ranking_carga_util.png",
                 "Carga útil máxima por perfil.")

    report.heading("3. Margem de projeto")
    report.paragraph(
        "A inclinação da curva junto à carga máxima diz quanto o resultado "
        "perdoa erro de estimativa de peso. Curva íngreme significa que "
        "algumas centenas de gramas a mais custam a decolagem."
    )
    report.image(plots_dir / "carga_vs_distancia.png",
                 "Distância de decolagem em função da carga.")

    scatter = plots_dir / "carga_vs_aerodinamica.png"
    if scatter.is_file():
        report.heading("4. A métrica aerodinâmica prevê a carga?")
        report.paragraph(
            "Se a correlação for alta, escolher por CL/CD leva ao mesmo perfil "
            "que escolher por carga útil, e o ranking clássico basta. Se for "
            "baixa, a métrica aerodinâmica estava respondendo a outra pergunta."
        )
        report.image(scatter, "Carga útil contra a métrica de eficiência.")

    report.heading("5. Detalhe por perfil")
    for result in outcome.results:
        detail = ReportBuilder("", "")
        detail.key_values(
            {
                "Carga útil [kg]": f"{result.payload_kg:.3f}",
                "Massa total [kg]": f"{result.total_mass_kg:.3f}",
                "Distância de decolagem [m]": (
                    f"{result.takeoff.distance_m:.1f}" if result.takeoff else "—"
                ),
                "Margem de pista [m]": f"{result.margin_m:.1f}",
                "V_estol [m/s]": f"{result.stall_speed_ms:.2f}",
                "V_rotação [m/s]": (
                    f"{result.takeoff.liftoff_speed_ms:.2f}" if result.takeoff else "—"
                ),
                "Razão de subida [m/s]": (
                    f"{result.climb.climb_rate_ms:.2f}" if result.climb else "—"
                ),
                "CLmax da asa": f"{result.cl_max_wing:.3f}",
                "Critério limitante": result.limiting,
            }
        )
        for note in result.notes:
            detail.note(note, "warning")
        figure = plots_dir / f"{safe_filename(result.profile)}_corrida.png"
        if figure.is_file():
            detail.image(figure, "Corrida de decolagem na carga máxima.")
        report.collapsible(
            f"{result.profile} — {result.payload_kg:.2f} kg", detail
        )

    if outcome.failures:
        report.heading("6. Falhas")
        report.table(
            [{"item": n, "motivo": r} for n, r in outcome.failures]
        )

    return report.save(root / "reports" / "relatorio_missao.html")

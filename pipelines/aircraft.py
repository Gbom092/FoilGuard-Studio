"""Pipeline da aeronave completa.

Fluxo::

    GEOMETRIA (YAML ou XFLR5) -> PERFIS -> XFOIL EM VÁRIOS REYNOLDS
    -> VLM + FAIXAS VISCOSAS -> POLAR 3D -> ESTOL POR SEÇÃO CRÍTICA
    -> TRIMAGEM E MARGEM ESTÁTICA -> CARGA ÚTIL COM A POLAR REAL
"""

from __future__ import annotations

import re

import copy

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.tail_wake import TailWakeResult, analyze_tail_wake, report_section as tail_wake_section
from aircraft.analysis import AircraftAnalyzer, AircraftPolar, spanwise_table
from aircraft.controls import TrimSolution
from aircraft.vlm import VLMError
from core.config import Analysis3DConfig
from aircraft.controls import (
    ControlAnalyzer,
    ControlAssessment,
    classify_controls,
    deflection_warnings,
)
from aircraft.lateral import (
    BetaSweep,
    CrosswindCase,
    LateralAnalyzer,
    LateralDerivatives,
)
from aircraft.ground_set import GroundPolarSet, build_ground_set
from aircraft.geometry import Aircraft, GeometryError
from aircraft.performance_link import Polar3DAerodynamics, sync_performance_config
from aircraft.strip import SectionPolarBank, build_polar_bank, maybe_add_flap_polars, reynolds_levels
from core.logging_setup import get_logger
from iolayer.csv_export import save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder, config_summary
from performance.atmosphere import isa_conditions
from performance.payload import PayloadResult, maximum_payload
from performance.propulsion import build_thrust_model
from performance.providers import from_ground_set, from_section_polar
from pipelines.context import PipelineCancelled, RunContext
from structure.analysis import StructureResult, analyze_structure
from plots.aircraft_plots import (
    plot_aircraft_polar,
    plot_drag_breakdown,
    plot_planform,
    plot_spanwise_load,
    plot_beta_sweep,
    plot_control_trim,
    plot_stall_progression,
    plot_structure,
)
from xfoil.geometry import Airfoil, load_airfoil_folder

logger = get_logger(__name__)


@dataclass
class AircraftPipelineResult:
    """Resultado da análise da aeronave completa.

    Attributes:
        aircraft: Geometria analisada.
        polar: Polar 3D em ar livre.
        ground_polar: Polar 3D na menor altura resolvida, quando calculada.
        ground_set: Conjunto de polares em várias alturas.
        payload: Carga útil calculada com a polar 3D, se pedida.
        structure: Análise estrutural, quando pedida.
        informed_empty_mass: Massa vazia declarada na geometria, antes de a
            estimativa estrutural substituí-la.
        lateral: Derivadas látero-direcionais.
        beta_sweep: Varredura em derrapagem, quando pedida.
        controls: Eficácia e autoridade dos comandos, quando declarados.
        crosswind: Caso de vento de través na corrida, quando pedido.
        tail_wake: Esteira da asa no profundor, quando há profundor.
        bank: Banco de polares de seção.
        reynolds: Reynolds analisados.
        failures: Falhas ``(item, motivo)``.
        outputs: Arquivos gerados por categoria.
    """

    aircraft: Optional[Aircraft] = None
    polar: Optional[AircraftPolar] = None
    ground_polar: Optional[AircraftPolar] = None
    ground_set: Optional[GroundPolarSet] = None
    payload: Optional[PayloadResult] = None
    structure: Optional[StructureResult] = None
    informed_empty_mass: float = float("nan")
    lateral: Optional[LateralDerivatives] = None
    beta_sweep: Optional[BetaSweep] = None
    controls: Optional[ControlAssessment] = None
    crosswind: Optional[CrosswindCase] = None
    tail_wake: Optional[TailWakeResult] = None
    bank: Optional[SectionPolarBank] = None
    reynolds: List[float] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)
    #: Correção de CLmax com que as polares foram montadas (:mod:`aircraft.clmax_correction`).
    clmax_key: Tuple = ("",)


class _Skipped(Exception):
    """Etapa desligada pelo usuário."""


def run_aircraft(
    context: RunContext,
    aircraft: Optional[Aircraft] = None,
    aircraft_file: Optional[Path | str] = None,
    profiles_folder: Optional[Path | str] = None,
    compute_payload: bool = True,
    generate_plots: bool = True,
    generate_report: bool = True,
) -> AircraftPipelineResult:
    """Analisa a aeronave completa e, opcionalmente, a carga útil.

    Args:
        context: Contexto de execução.
        aircraft: Geometria já carregada; tem precedência sobre o arquivo.
        aircraft_file: YAML da aeronave; padrão vem da configuração.
        profiles_folder: Pasta onde procurar os ``.dat`` dos perfis.
        compute_payload: Calcula a carga útil com a polar 3D.
        generate_plots: Gera os gráficos.
        generate_report: Gera o relatório HTML.

    Returns:
        :class:`AircraftPipelineResult`.

    Raises:
        PipelineCancelled: Cancelamento pelo usuário.
        GeometryError: Geometria inválida ou perfis ausentes.
    """
    config = context.config
    workspace = context.workspace
    reporter = context.reporter
    performance = config.performance
    settings = copy.deepcopy(performance.analysis3d)
    outcome = AircraftPipelineResult()

    root = workspace.aircraft

    # ------------------------------------------------------------------ #
    reporter.stage("Carregando a aeronave")
    plane = aircraft or _load_aircraft(
        aircraft_file or performance.aircraft_file, workspace.root
    )
    plane.validate()
    outcome.aircraft = plane
    from aircraft.slipstream import attach_to_settings

    attach_to_settings(settings, performance, aircraft=plane)
    outcome.informed_empty_mass = float(plane.empty_mass_kg)
    reporter.message(
        f"'{plane.name}': {plane.reference_area:.4f} m², envergadura "
        f"{plane.reference_span:.3f} m, alongamento {plane.wing.aspect_ratio:.2f}."
    )

    # ------------------------------------------------------------------ #
    reporter.stage("Localizando perfis")
    folder = Path(profiles_folder) if profiles_folder else workspace.aircraft_inputs()
    airfoils, missing = _resolve_airfoils(plane, folder)
    for name in missing:
        outcome.failures.append((name, f"perfil não encontrado em {folder}"))
    if not airfoils:
        raise GeometryError(
            f"Nenhum dos perfis da aeronave foi encontrado em {folder}. "
            f"Perfis pedidos: {', '.join(plane.airfoil_names()) or '(nenhum)'}."
        )
    if missing:
        reporter.message(
            f"{len(missing)} perfil(is) não encontrado(s): {', '.join(missing)}. "
            "As faixas correspondentes ficam sem correção viscosa."
        )

    # ------------------------------------------------------------------ #
    from pipelines.context import solver_name

    reporter.stage(f"Analisando perfis no {solver_name(context)}")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado antes da análise XFOIL")

    analyzer = AircraftAnalyzer(plane, None, settings, airfoils=airfoils)
    # Faixas sopradas pela hélice têm Reynolds maior: corda equivalente.
    chords = list(analyzer.mesh.strip_chord * np.sqrt(analyzer._q0))
    levels = reynolds_levels(
        chords, settings.velocity_ms, settings.kinematic_viscosity,
        settings.n_reynolds,
    )
    if np.any(np.abs(np.asarray(analyzer._q0) - 1.0) > 1e-3):
        # Com a esteira, os níveis sem ela também entram no banco: as faixas
        # fora do sopro e a comparação sem hélice usam polares no Reynolds
        # certo, em vez de interpolar entre níveis esticados pela esteira.
        plain = reynolds_levels(
            list(analyzer.mesh.strip_chord), settings.velocity_ms, settings.kinematic_viscosity,
            settings.n_reynolds,
        )
        levels = sorted(set(levels) | set(plain))
    outcome.reynolds = levels
    reporter.message(
        f"Reynolds locais entre {min(levels):,.0f} e {max(levels):,.0f}".replace(",", ".")
        + f" — {len(levels)} nível(is) por perfil."
    )

    bank, failures = build_polar_bank(
        context.runner, airfoils, levels, config.xfoil, config.analysis,
        n_workers=config.runtime.resolved_workers(), progress=reporter.progress,
    )
    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")
    failures += maybe_add_flap_polars(
        bank, context.runner, airfoils, plane, levels, settings, config.xfoil, config.analysis,
        n_workers=config.runtime.resolved_workers(), progress=reporter.progress, message=reporter.message,
    )
    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")

    outcome.bank = bank
    outcome.failures.extend(failures)
    if not bank.names():
        raise GeometryError(
            "Nenhuma polar de seção convergiu; a análise viscosa não é possível."
        )

    # ------------------------------------------------------------------ #
    reporter.stage("Resolvendo a aeronave (VLM + faixas viscosas)")
    from aircraft.drag_buildup import parasite_for_analysis

    parasite = parasite_for_analysis(plane, performance)
    if performance.drag.enabled:
        reporter.message(f"Arrasto parasita pelo build-up de componentes: CD0 = {parasite:.4f}.")
    if performance.slipstream.enabled and not settings.runtime_propellers:
        reporter.message("Atenção: esteira da hélice ligada, mas sem diâmetro ou tração (nem modelo de "
                         "propulsão que os dê); a polar sai sem a esteira.")
    if settings.runtime_propellers:
        p0 = settings.runtime_propellers[0]
        reporter.message(
            f"Esteira da hélice ligada: tração {p0.thrust:.1f} N a {p0.speed:.1f} m/s, "
            f"q na esteira desenvolvida = {p0.far_wake_ratio():.2f}× o livre.")
    analyzer = AircraftAnalyzer(
        plane, bank, settings, parasite_cd=parasite,
        trim_control=settings.trim_control, airfoils=airfoils,
        cancelled=reporter.cancelled,
    )
    polar = analyzer.run()
    if reporter.cancelled():
        raise PipelineCancelled("análise cancelada pelo usuário")
    outcome.polar = polar
    from aircraft.clmax_correction import describe, key_of

    outcome.clmax_key = key_of(config)
    polar.clmax_info = describe(config.analysis, polar.cl_max,
                                [airfoils[s.airfoil] for s in plane.wing.sections if s.airfoil in airfoils])

    reporter.message(
        f"CLmax utilizável {polar.cl_max:.3f} a {polar.stall_alpha:.1f}°; "
        f"margem estática {polar.static_margin:.3f}."
    )
    for name, value in polar.clmax_info.items():
        reporter.message(f"{name}: {value}.")
    for warning in polar.warnings:
        reporter.message(f"Atenção: {warning}")

    # ------------------------------------------------------------------ #
    lateral_analyzer: Optional[LateralAnalyzer] = None
    lateral_alpha = 0.0
    try:
        lateral_alpha = (
            polar.trim_alpha if math.isfinite(polar.trim_alpha)
            else (polar.best_efficiency().alpha if polar.best_efficiency() else 0.0)
        )
    except Exception:  # noqa: BLE001
        lateral_alpha = 0.0
    try:
        if not settings.lateral_derivatives:
            raise _Skipped()
        reporter.stage("Estabilidade látero-direcional")
        reference_alpha = lateral_alpha
        lateral_analyzer = LateralAnalyzer(plane, mesh=analyzer.mesh)
        from aircraft.analysis import configure_solver

        configure_solver(lateral_analyzer.solver, plane, settings)
        lateral_alpha = reference_alpha
        outcome.lateral = lateral_analyzer.evaluate(reference_alpha)
        reporter.message(
            f"Cn_beta = {outcome.lateral.cn_beta:+.4f} /rad, "
            f"Cl_beta = {outcome.lateral.cl_beta:+.4f} /rad a "
            f"{reference_alpha:.1f}°."
        )

        if settings.beta_max_deg > 0:
            outcome.beta_sweep = lateral_analyzer.sweep(
                reference_alpha,
                beta_max=settings.beta_max_deg,
                beta_step=settings.beta_step_deg,
                derivatives=outcome.lateral,
            )
            reporter.message(
                "A derivada descreve a curva até "
                f"{outcome.beta_sweep.linear_limit_deg:.1f}° de derrapagem."
            )

        for note in outcome.lateral.warnings():
            reporter.message(f"Atenção: {note}")
    except _Skipped:
        reporter.message("Derivadas látero-direcionais desligadas.")
    except Exception as error:  # pragma: no cover - proteção de pipeline
        outcome.failures.append(("estabilidade lateral", str(error)))
        logger.error("[ERROR] estabilidade lateral não calculada: %s", error)

    # ------------------------------------------------------------------ #
    if plane.horizontal_tail is not None and settings.tail_wake:
        reporter.stage("Esteira da asa no profundor")
        try:
            outcome.tail_wake = _run_tail_wake(plane, polar, analyzer, settings, reporter)
            tw = outcome.tail_wake
            reporter.message(
                f"dε/dα = {tw.depsilon:.3f} (clássico {tw.depsilon_classic:.3f}); "
                f"eficiência do profundor {tw.efficiency:.2f}."
            )
            for note in tw.warnings:
                reporter.message(f"Atenção: {note}")
        except Exception as error:  # pragma: no cover - proteção de pipeline
            outcome.failures.append(("esteira × profundor", str(error)))
            logger.error("[ERROR] esteira × profundor não calculada: %s", error)

    # ------------------------------------------------------------------ #
    if compute_payload:
        complete_payload(context, outcome, settings, parasite)

    # ------------------------------------------------------------------ #
    if performance.mission.crosswind_ms > 0 and lateral_analyzer is not None and settings.crosswind_check:
        # Depois da carga útil de propósito: é da trajetória que sai a
        # velocidade de rotação, e é nela que a derrapagem por vento de
        # través é maior.
        reporter.stage("Vento de través na corrida")
        try:
            outcome.crosswind = _crosswind_case(
                context, plane, lateral_analyzer, outcome, lateral_alpha
            )
            reporter.message(
                f"Vento de través de {performance.mission.crosswind_ms:.1f} m/s "
                f"impõe {outcome.crosswind.beta_deg:.1f}° de derrapagem a "
                f"{outcome.crosswind.speed_ms:.1f} m/s."
            )
            for note in outcome.crosswind.warnings():
                reporter.message(f"Atenção: {note}")
        except ValueError as error:
            outcome.failures.append(("vento de través", str(error)))

    # ------------------------------------------------------------------ #
    controls = ControlAnalyzer(plane, mesh=analyzer.mesh)
    from aircraft.analysis import configure_solver as _cfg_solver

    _cfg_solver(controls.solver, plane, settings)
    if controls.has_controls() and settings.control_analysis:
        reporter.stage("Superfícies de controle")
        try:
            outcome.controls = _assess_controls(
                context, controls, outcome, lateral_alpha, settings
            )
            resumo = outcome.controls
            if resumo.pitch_control and resumo.trims:
                pior = max(resumo.trims, key=lambda t: t.usage)
                reporter.message(
                    f"Equilíbrio exige até {pior.deflection:+.1f}° de "
                    f"'{resumo.pitch_control}' "
                    f"({pior.usage * 100:.0f} % do curso)."
                )
            if resumo.roll is not None:
                reporter.message(
                    f"Rolamento: {resumo.roll.rate_deg_s:+.0f} °/s com "
                    f"{resumo.roll.deflection:.0f}° de "
                    f"'{resumo.roll.control}' (pb/2V = "
                    f"{resumo.roll.helix_angle:+.3f})."
                )
            if resumo.rudder is not None:
                reporter.message(
                    f"Vento de través: {resumo.rudder.deflection:+.1f}° de "
                    f"'{resumo.rudder.control}', "
                    f"{resumo.rudder.usage * 100:.0f} % do curso."
                )
            for note in resumo.warnings:
                reporter.message(f"Atenção: {note}")
        except (VLMError, ValueError) as error:
            outcome.failures.append(("comandos", str(error)))
            logger.error("[ERROR] comandos não avaliados: %s", error)

    # ------------------------------------------------------------------ #
    if config.structure.enabled:
        reporter.stage("Dimensionando a longarina")
        try:
            outcome.structure = _run_structure(context, plane, polar, outcome)
            spar = outcome.structure.spar
            reporter.message(
                f"Longarina: {spar.section.label}, {spar.mass_kg * 1000:.0f} g, "
                f"flecha de {spar.tip_deflection * 1000:.0f} mm na ponta."
            )
            reporter.message(
                f"Massa vazia estimada: "
                f"{outcome.structure.empty_mass_kg:.3f} kg contra "
                f"{performance.aircraft.empty_mass_kg:.3f} kg informados."
            )
            for note in outcome.structure.warnings:
                reporter.message(f"Atenção: {note}")

            # A massa estimada muda a carga útil, que muda a massa total, que
            # muda a longarina. Uma segunda passada fecha o laço; mais que
            # isso não muda o resultado de forma perceptível.
            if config.structure.use_estimated_mass and compute_payload:
                reporter.stage("Recalculando com a massa estimada")
                # A massa vazia mora na geometria: o bloco de desempenho é
                # sincronizado a partir dela a cada cálculo de carga útil.
                # Escrever só no bloco de desempenho seria apagado na próxima
                # sincronização.
                plane.empty_mass_kg = float(outcome.structure.empty_mass_kg)
                performance.aircraft.empty_mass_kg = plane.empty_mass_kg
                outcome.payload = _payload_from_polar(
                    context, plane, polar, outcome.ground_set
                )
                outcome.structure = _run_structure(context, plane, polar, outcome)
                reporter.message(
                    f"Carga útil com a massa estimada: "
                    f"{outcome.payload.payload_kg:.2f} kg."
                )
        except (ValueError, KeyError) as error:
            outcome.failures.append(("estrutura", str(error)))
            logger.error("[ERROR] análise estrutural não concluída: %s", error)

    # ------------------------------------------------------------------ #
    reporter.stage("Exportando tabelas")
    outcome.outputs["tables"] = save_table(
        [p.to_row() for p in polar.points],
        root / "tables",
        f"{safe_filename(plane.name)}_polar3d",
        extra_sheets={
            "distribuicao": _spanwise_rows(polar),
            "geometria": _geometry_rows(plane),
            **(
                {"polar_efeito_solo": [p.to_row() for p in outcome.ground_polar.points]}
                if outcome.ground_polar is not None else {}
            ),
            **(
                {"lateral": [outcome.lateral.to_row()]}
                if outcome.lateral is not None else {}
            ),
            **(
                {
                    "esteira_profundor": outcome.tail_wake.rows(),
                    "posicao_profundor": [c.to_row() for c in outcome.tail_wake.positions],
                }
                if outcome.tail_wake is not None else {}
            ),
            **(
                {"derrapagem": outcome.beta_sweep.rows()}
                if outcome.beta_sweep is not None else {}
            ),
            **(
                {
                    "comandos": [
                        d.to_row() for d in outcome.controls.derivatives
                    ],
                    "trimagem": outcome.controls.trim_rows(),
                }
                if outcome.controls is not None else {}
            ),
            **(
                {
                    "esforcos": outcome.structure.spar.rows(outcome.structure.loads),
                    "massa": outcome.structure.mass.rows(),
                }
                if outcome.structure is not None else {}
            ),
        },
    )

    if generate_plots:
        reporter.stage("Gerando gráficos")
        plots_dir = root / "plots"
        written = [plot_planform(plane, plots_dir)]
        written += _slipstream_comparison(plane, bank, settings, parasite, airfoils, polar, plots_dir,
                                          reporter)
        for figure in (
            plot_aircraft_polar(polar, plots_dir),
            plot_spanwise_load(polar, plots_dir),
            plot_stall_progression(polar, plots_dir),
            plot_drag_breakdown(polar, plots_dir),
            (
                plot_structure(outcome.structure, plots_dir)
                if outcome.structure is not None else None
            ),
            (
                plot_control_trim(outcome.controls, plots_dir)
                if outcome.controls is not None else None
            ),
            (
                plot_beta_sweep(
                    outcome.beta_sweep, plots_dir, outcome.crosswind
                )
                if outcome.beta_sweep is not None else None
            ),
        ):
            if figure is not None:
                written.append(figure)
        if outcome.payload is not None and outcome.payload.takeoff is not None:
            # Trajetória da decolagem na carga máxima (página Missão › Decolagem).
            try:
                from plots.mission_plots import plot_takeoff_forces

                figure = plot_takeoff_forces(outcome.payload, plots_dir, "decolagem_corrida",
                                             obstacle_height_m=performance.mission.obstacle_height_m,
                                             runway_m=performance.mission.usable_runway_m)
                if figure is not None:
                    written.append(figure)
            except Exception as exc:  # noqa: BLE001 - gráfico não derruba a análise
                logger.warning("Gráfico da decolagem não gerado: %s", exc)
        outcome.outputs["plots"] = written

    if generate_report:
        reporter.stage("Gerando relatório")
        outcome.outputs["report"] = [build_aircraft_report(context, outcome)]

    reporter.stage("Concluído")
    return outcome


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #


def _slipstream_comparison(plane, bank, settings, parasite, airfoils, polar, plots_dir, reporter) -> list:
    """Com a esteira ligada: a mesma distribuição na envergadura sem a hélice, e as duas juntas.

    Resolve a aeronave sem hélice só numa varredura curta até o α do gráfico
    (a correção pós-estol parte do ângulo anterior, então o α sozinho poderia
    cair noutro ramo da solução).
    """
    if not getattr(settings, "runtime_propellers", None):
        return []
    from plots.aircraft_plots import _stall_point, plot_spanwise_comparison, plot_spanwise_load

    on = _stall_point(polar)
    if on is None:
        return []
    reporter.message(f"Distribuição na envergadura sem a hélice, para comparar (α = {on.alpha:.1f}°).")
    step = max(abs(getattr(settings, "alpha_step", 1.0) or 1.0), 0.5)
    angles = sorted({round(a, 6) for a in np.arange(on.alpha - 6.0, on.alpha, step)} | {round(on.alpha, 6)})
    try:
        off_analyzer = AircraftAnalyzer(
            plane, bank, settings, parasite_cd=parasite, trim_control=settings.trim_control,
            airfoils=airfoils, propellers=[], cancelled=reporter.cancelled,
        )
        off_polar = off_analyzer.run(angles)
        off = min(off_polar.points, key=lambda p: abs(p.alpha - on.alpha))
    except Exception as exc:  # noqa: BLE001 - comparação não derruba a análise
        reporter.message(f"Comparação sem a hélice não saiu: {exc}")
        return []
    out = []
    for figure in (
        plot_spanwise_load(off_polar, plots_dir, point=off, stem="distribuicao_envergadura_sem_helice"),
        plot_spanwise_comparison(polar.aircraft, off, on, plots_dir),
    ):
        if figure is not None:
            out.append(figure)
    return out


def _run_tail_wake(plane, polar, analyzer, settings, reporter) -> TailWakeResult:
    """Esteira × profundor com o mesmo VLM (e correção não linear) da polar."""
    top = settings.alpha_max
    if math.isfinite(polar.stall_alpha):
        top = min(top, polar.stall_alpha + 2.0)
    step = max(1.0, settings.alpha_step)
    alphas = list(np.arange(settings.alpha_min, top + 1e-9, step))
    pts = sorted(polar.points, key=lambda p: p.alpha)
    xs = np.array([p.alpha for p in pts])
    cds = np.array([p.cd_viscous for p in pts])

    def cd0(alpha: float) -> float:
        return float(np.interp(alpha, xs, cds)) if xs.size else float("nan")

    ref = polar.trim_alpha if math.isfinite(polar.trim_alpha) else (
        polar.best_efficiency().alpha if polar.best_efficiency() else 4.0
    )
    return analyze_tail_wake(
        plane, alphas, analyzer=analyzer, wing_cd0=cd0, reference_alpha=ref,
        message=reporter.message,
    )



def _load_aircraft(path: Path | str, root: Path) -> Aircraft:
    """Lê a aeronave do YAML, aceitando caminho relativo à raiz do projeto."""
    candidate = Path(path)
    if not candidate.is_absolute() and not candidate.is_file():
        candidate = Path(root) / candidate
    if not candidate.is_file():
        from aircraft.geometry import example_aircraft

        logger.warning(
            "Arquivo de aeronave '%s' não encontrado; usando a aeronave de "
            "exemplo. Edite-a na interface ou grave a sua.", candidate,
        )
        return example_aircraft()
    return Aircraft.load(candidate)


def _resolve_airfoils(
    aircraft: Aircraft, folder: Path
) -> Tuple[Dict[str, Airfoil], List[str]]:
    """Casa os nomes de perfil da aeronave com os arquivos disponíveis.

    A comparação ignora maiúsculas, espaços e traços, porque o nome que vem do
    XFLR5 ("NACA 4412") raramente é idêntico ao nome do arquivo
    ("naca4412.dat"). Casar exatamente obrigaria o usuário a renomear arquivos
    para agradar ao programa.
    """
    available, _ = load_airfoil_folder(folder, deduplicate=False)
    index: Dict[str, Airfoil] = {}
    for airfoil in available:
        index[_key(airfoil.name)] = airfoil
        if airfoil.source is not None:
            index.setdefault(_key(airfoil.source.stem), airfoil)

    resolved: Dict[str, Airfoil] = {}
    missing: List[str] = []
    for name in aircraft.airfoil_names():
        found = index.get(_key(name))
        if found is None:
            # NACA de 4 dígitos (ex.: o NACA0009 padrão dos winglets) é gerado na hora.
            m = re.fullmatch(r"naca(\d{4})", _key(name))
            if m:
                found = Airfoil.naca4(m.group(1))
                found.name = name
        if found is None:
            missing.append(name)
            continue
        resolved[name] = found
    return resolved, missing


def _key(name: str) -> str:
    """Chave de comparação tolerante para nomes de perfil."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def complete_payload(context: RunContext, outcome: AircraftPipelineResult,
                     settings: Optional[Analysis3DConfig] = None, parasite: Optional[float] = None) -> None:
    """Efeito solo e carga útil de uma análise que já tem a polar.

    É a parte mais demorada da análise completa (três alturas do solo). As
    páginas que só usam a polar livre não a rodam; quando outra precisar da
    carga, ela é acrescentada aqui ao mesmo resultado.
    """
    from aircraft.drag_buildup import parasite_for_analysis
    from aircraft.slipstream import attach_to_settings

    performance, reporter = context.config.performance, context.reporter
    plane, polar = outcome.aircraft, outcome.polar
    if settings is None:
        settings = copy.deepcopy(performance.analysis3d)
        attach_to_settings(settings, performance, aircraft=plane)
    if parasite is None:
        parasite = parasite_for_analysis(plane, performance)
    if performance.aircraft.ground_effect:
        reporter.stage("Resolvendo a aeronave em várias alturas do solo")
        outcome.ground_set = build_ground_set(
            plane, outcome.bank, settings, performance.aircraft.wing_height_m,
            parasite_cd=parasite, free_air_polar=polar,
            progress=reporter.progress, cancelled=reporter.cancelled,
        )
        if reporter.cancelled():
            raise PipelineCancelled("análise cancelada pelo usuário")
        outcome.ground_polar = outcome.ground_set.at_ground()
        reporter.message(
            f"CLmax de {outcome.ground_polar.cl_max:.3f} junto ao solo contra "
            f"{polar.cl_max:.3f} em ar livre."
        )
    reporter.stage("Calculando carga útil com a polar 3D")
    try:
        outcome.payload = _payload_from_polar(context, plane, polar, outcome.ground_set)
        reporter.message(
            f"Carga útil máxima: {outcome.payload.payload_kg:.2f} kg "
            f"(limitado por {outcome.payload.limiting})."
        )
    except (ValueError, GeometryError) as error:
        outcome.failures.append(("carga útil", str(error)))
        logger.error("[ERROR] carga útil não calculada: %s", error)


def _payload_from_polar(
    context: RunContext,
    plane: Aircraft,
    polar: AircraftPolar,
    ground_set: Optional[GroundPolarSet] = None,
) -> PayloadResult:
    """Roda a busca de carga útil usando as polares 3D calculadas.

    A corrida de decolagem usa a polar **em efeito solo**, quando ela existe; a
    subida usa a de ar livre, porque nesse momento a aeronave já saiu do efeito
    do chão. São duas aerodinâmicas diferentes no mesmo cálculo, e tratá-las
    como uma só daria uma decolagem pessimista ou uma subida otimista,
    conforme qual das duas fosse adotada.
    """
    performance = context.config.performance
    aircraft_config = sync_performance_config(
        performance.aircraft, plane, polar
    )
    _, _, density = isa_conditions(
        performance.mission.altitude_m, performance.mission.temperature_offset_c
    )
    thrust = build_thrust_model(
        performance.propulsion, base_dir=context.workspace.root, density=density
    )

    free = Polar3DAerodynamics.from_aircraft_polar(
        polar, plane, in_ground_effect=False,
    )
    if ground_set is not None:
        coefficients, ceiling = from_ground_set(ground_set)
    else:
        coefficients, ceiling = from_section_polar(free, aircraft_config)

    return maximum_payload(
        coefficients, ceiling, free, thrust, aircraft_config,
        performance.mission, density, profile_name=plane.name,
    )


def _crosswind_case(
    context: RunContext,
    plane: Aircraft,
    analyzer: LateralAnalyzer,
    outcome: AircraftPipelineResult,
    alpha_deg: float,
) -> CrosswindCase:
    """Avalia o vento de través na velocidade em que a aeronave rotaciona.

    A velocidade de rotação vem da trajetória de decolagem quando ela existe —
    é o instante em que a derrapagem é maior e a deriva ainda tem pouca
    pressão dinâmica. Sem trajetória calculada, usa-se a velocidade de
    referência da análise.
    """
    performance = context.config.performance
    speed = performance.analysis3d.velocity_ms
    if outcome.payload is not None and outcome.payload.takeoff is not None:
        candidate = outcome.payload.takeoff.rotation_speed_ms
        if math.isfinite(candidate) and candidate > 0:
            speed = candidate

    _, _, density = isa_conditions(
        performance.mission.altitude_m, performance.mission.temperature_offset_c
    )
    limit = (
        outcome.beta_sweep.linear_limit_deg
        if outcome.beta_sweep is not None else 90.0
    )
    return analyzer.crosswind(
        alpha_deg,
        crosswind_ms=performance.mission.crosswind_ms,
        speed_ms=speed,
        density=density,
        linear_limit_deg=limit,
    )


def _assess_controls(
    context: RunContext,
    analyzer: ControlAnalyzer,
    outcome: AircraftPipelineResult,
    alpha_deg: float,
    settings: Analysis3DConfig,
) -> ControlAssessment:
    """Avalia eficácia, trimagem, rolamento e leme dos comandos declarados."""
    derivatives = analyzer.derivatives(alpha_deg)
    roles = classify_controls(derivatives)

    trims: List[TrimSolution] = []
    pitch = roles.get("pitch", "")
    if pitch:
        for alpha in settings.alphas():
            try:
                trims.append(analyzer.trim(alpha, pitch))
            except VLMError:
                break

    roll = None
    roll_control = roles.get("roll", "")
    if roll_control:
        speed = settings.velocity_ms
        roll = analyzer.roll_rate(
            alpha_deg, roll_control, speed_ms=speed,
            roll_damping=(
                outcome.lateral.cl_p if outcome.lateral is not None else None
            ),
        )

    rudder = None
    yaw_control = roles.get("yaw", "")
    if yaw_control and outcome.crosswind is not None:
        rudder = analyzer.balance_yaw(
            alpha_deg, outcome.crosswind.beta_deg, yaw_control
        )

    applied = {}
    if roll is not None:
        applied[roll.control] = roll.deflection
    notes = deflection_warnings(
        derivatives, trims + ([rudder] if rudder is not None else []), applied
    )
    if roll is not None:
        notes.extend(roll.warnings())

    return ControlAssessment(
        derivatives=derivatives,
        trims=trims,
        roll=roll,
        rudder=rudder,
        pitch_control=pitch,
        roll_control=roll_control,
        yaw_control=yaw_control,
        warnings=notes,
    )


def _run_structure(
    context: RunContext,
    plane: Aircraft,
    polar: AircraftPolar,
    outcome: AircraftPipelineResult,
) -> StructureResult:
    """Dimensiona a longarina na massa total mais alta que a aeronave verá.

    Se a carga útil já foi calculada, é ela que define o caso de projeto — não
    faria sentido dimensionar para o avião vazio, que é justamente a condição
    em que a estrutura menos sofre.
    """
    performance = context.config.performance
    total_mass = performance.aircraft.empty_mass_kg
    if outcome.payload is not None:
        total_mass = outcome.payload.total_mass_kg
    _, _, density = isa_conditions(
        performance.mission.altitude_m, performance.mission.temperature_offset_c
    )
    return analyze_structure(
        plane, polar, context.config.structure,
        total_mass_kg=total_mass,
        density=density,
        velocity_ms=performance.analysis3d.velocity_ms,
    )


def _spanwise_rows(polar: AircraftPolar) -> List[Dict[str, object]]:
    """Distribuição na envergadura em todos os ângulos, em tabela longa."""
    rows: List[Dict[str, object]] = []
    for point in polar.points:
        for entry in spanwise_table(point):
            row: Dict[str, object] = {"alpha": point.alpha}
            row.update(entry)
            rows.append(row)
    return rows


def _geometry_rows(aircraft: Aircraft) -> List[Dict[str, object]]:
    """Seções de todas as superfícies, em tabela."""
    rows: List[Dict[str, object]] = []
    for surface in aircraft.surfaces:
        for section in surface.sections:
            rows.append(
                {
                    "superficie": surface.name,
                    "tipo": surface.kind,
                    "y": section.y,
                    "corda": section.chord,
                    "offset": section.offset,
                    "torcao": section.twist,
                    "diedro": section.dihedral,
                    "perfil": section.airfoil,
                    "incidencia_superficie": surface.incidence,
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #


def build_aircraft_report(
    context: RunContext, outcome: AircraftPipelineResult
) -> Path:
    """Monta o relatório HTML da aeronave completa."""
    config = context.config
    root = context.workspace.aircraft
    plots_dir = root / "plots"
    plane = outcome.aircraft
    polar = outcome.polar

    report = ReportBuilder(
        "Aeronave completa",
        "Aerodinâmica 3D, estol por seção crítica, trimagem e carga útil",
    )

    cards = {
        "Aeronave": plane.name if plane else "—",
        "CLmax utilizável": f"{polar.cl_max:.3f}" if polar else "—",
        "Alpha de estol": f"{polar.stall_alpha:.1f}°" if polar else "—",
        "Margem estática": f"{polar.static_margin:.3f}" if polar else "—",
    }
    if outcome.payload is not None:
        cards["Carga útil"] = f"{outcome.payload.payload_kg:.2f} kg"
    report.cards(cards)

    report.heading("1. Geometria")
    report.key_values(plane.describe())
    report.image(plots_dir / "planta.png", "Planta da aeronave.")
    report.table(_geometry_rows(plane))

    report.heading("2. Método")
    report.paragraph(
        "A sustentação e o arrasto induzido vêm de um método de vórtices em "
        "ferradura; o arrasto de perfil e o estol vêm das polares do XFOIL "
        "aplicadas faixa a faixa, cada uma no seu Reynolds local. O acoplamento "
        "é fraco: a polar é confiável até o início do estol e não descreve o "
        "pós-estol."
    )
    report.key_values(config_summary(config))
    report.key_values(
        {
            "Faixas na envergadura": analyzer_strips(outcome),
            "Reynolds analisados": ", ".join(
                f"{r:,.0f}".replace(",", ".") for r in outcome.reynolds
            ),
            "Velocidade de referência [m/s]": config.performance.analysis3d.velocity_ms,
            "Acoplamento viscoso": config.performance.analysis3d.viscous,
        },
        title="Discretização",
    )

    report.heading("3. Polar da aeronave")
    trim_control = config.performance.analysis3d.trim_control
    if trim_control:
        report.note(
            f"Esta polar é de **voo equilibrado**: em cada ângulo o comando "
            f"'{trim_control}' foi defletido o quanto o equilíbrio "
            "exige, e o CL, o arrasto e a distribuição na envergadura já "
            "incluem essa deflexão. Numa asa voadora a diferença não é "
            "detalhe — o elevon defletido para cima descarrega a ponta e "
            "reduz o CLmax utilizável. A coluna 'deflexao_trim' da tabela "
            "exportada traz a deflexão de cada ponto.",
            "note",
        )
    if outcome.ground_polar is not None:
        report.note(
            "Duas polares foram calculadas: uma em ar livre e outra **em efeito "
            "solo**, esta última com a aeronave espelhada abaixo do plano do "
            "chão (método das imagens). A corrida de decolagem usa a segunda; a "
            "subida, a primeira.",
            "note",
        )
    report.image(plots_dir / "polar_3d.png", "CL, polar de arrasto, eficiência e momento.")
    report.key_values(polar.summary())
    report.image(
        plots_dir / "decomposicao_arrasto.png",
        "De onde vem o arrasto em cada ângulo de ataque.",
    )

    report.heading("4. Onde a asa estola")
    report.paragraph(
        "O estol começa na faixa cujo coeficiente de sustentação local alcança "
        "primeiro o clmax da própria seção. A posição importa tanto quanto o "
        "ângulo: estol iniciado na raiz avisa e preserva o aileron; iniciado na "
        "ponta, tira a autoridade lateral no pior momento."
    )
    report.image(plots_dir / "distribuicao_envergadura.png", "Distribuição na envergadura.")
    report.image(plots_dir / "progressao_estol.png", "Progressão do estol.")

    if polar.warnings:
        report.heading("5. Avisos")
        for warning in polar.warnings:
            report.note(warning, "warning")

    if outcome.ground_polar is not None:
        report.heading("5.1. Efeito solo")
        report.paragraph(
            "Diferente de um fator empírico, que só reduziria o arrasto "
            "induzido, o plano de solo altera a solução inteira: a sustentação "
            "cresce para o mesmo ângulo, a distribuição na envergadura muda e "
            "o ponto de início do estol se desloca."
        )
        comparison = []
        for label, item in (("ar livre", outcome.polar), ("efeito solo", outcome.ground_polar)):
            row = {"condição": label}
            row.update(item.summary())
            comparison.append(row)
        report.table(comparison)

    if outcome.lateral is not None:
        lateral = outcome.lateral
        report.heading("5.2. Estabilidade látero-direcional")
        report.paragraph(
            "As derivadas abaixo saem do mesmo VLM, resolvido com derrapagem e "
            "com taxas de rolamento e de guinada. Cn_beta positivo significa "
            "que a aeronave aponta o nariz para o vento; Cl_beta negativo, que "
            "derrapar nivela as asas. Numa asa voadora sem braço de cauda, é o "
            "primeiro dos dois que costuma faltar."
        )
        report.key_values(lateral.summary())
        if lateral.shares:
            report.table(
                [
                    {
                        "superfície": share.name,
                        "Cy_beta": round(share.cy_beta, 5),
                        "Cn_beta": round(share.cn_beta, 5),
                        "Cl_beta": round(share.cl_beta, 5),
                    }
                    for share in lateral.shares
                ]
            )
        for note in lateral.warnings():
            report.note(note, "warning")

        if outcome.beta_sweep is not None:
            sweep = outcome.beta_sweep
            report.heading("5.3. Até onde a derivada vale", level=3)
            report.paragraph(
                "A derivada é a inclinação da curva na origem, e citá-la só é "
                "legítimo enquanto a curva for reta. O gráfico traz a resposta "
                "calculada e a derivada estendida como reta tracejada: onde as "
                "duas se separam, é a curva que vale. No modelo a curva entorta "
                "pelo fator cos β; na aeronave real ela entorta antes, quando a "
                "deriva estola — o que um método potencial não captura. O "
                "limite abaixo é, portanto, otimista."
            )
            report.image(
                plots_dir / "derrapagem.png",
                "Guinada, rolamento e força lateral contra derrapagem.",
            )
            report.key_values(sweep.summary())
            report.table(sweep.rows())

        if outcome.crosswind is not None:
            crosswind = outcome.crosswind
            report.heading("5.4. Vento de través na corrida", level=3)
            report.paragraph(
                "Em voo livre um vento constante de través **não** produz "
                "derrapagem: a aeronave voa em relação à massa de ar e apenas "
                "deriva em relação ao solo. Na corrida de decolagem é "
                "diferente — as rodas prendem a trajetória à pista e o nariz "
                "aponta na direção dela, de modo que o vento lateral vira "
                "derrapagem de verdade. O caso é avaliado na velocidade de "
                "rotação, que é onde a derrapagem é maior e a deriva ainda tem "
                "pouca pressão dinâmica."
            )
            report.key_values(crosswind.summary())
            for note in crosswind.warnings():
                report.note(note, "warning")

    if outcome.tail_wake is not None:
        tail_wake_section(report, outcome.tail_wake, outcome.aircraft, plots_dir, "5.5.")

    if outcome.payload is not None:
        report.heading("6. Carga útil com a aerodinâmica real")
        report.paragraph(
            "O CLmax e a eficiência de envergadura usados aqui não são "
            "estimativas: saíram da polar 3D desta aeronave."
        )
        payload = outcome.payload
        report.key_values(
            {
                "Carga útil [kg]": f"{payload.payload_kg:.3f}",
                "Massa total [kg]": f"{payload.total_mass_kg:.3f}",
                "Distância de decolagem [m]": (
                    f"{payload.takeoff.distance_m:.1f}" if payload.takeoff else "—"
                ),
                "V de estol [m/s]": f"{payload.stall_speed_ms:.2f}",
                "Razão de subida [m/s]": (
                    f"{payload.climb.climb_rate_ms:.2f}" if payload.climb else "—"
                ),
                "Critério limitante": payload.limiting,
            }
        )
        for note in payload.notes:
            report.note(note, "warning")

    if outcome.controls is not None:
        controls = outcome.controls
        report.heading("6.1. Superfícies de controle", level=3)
        report.paragraph(
            "A deflexão não move painel nenhum: gira a normal dos painéis "
            "atrás da dobradiça, que é o tratamento linearizado clássico. "
            "Vale enquanto a deflexão for moderada — acima de uns 15° a "
            "superfície real separa, a eficácia satura, e o modelo continua "
            "linear prometendo mais do que o comando entrega."
        )
        report.key_values(controls.summary())
        report.table([d.summary() for d in controls.derivatives])

        if controls.trims:
            report.image(
                plots_dir / "trimagem.png",
                "Deflexão de equilíbrio ao longo da faixa de ângulos.",
            )
            report.paragraph(
                "Onde a curva sai da faixa sombreada, a aeronave não trima: "
                "não é questão de pilotagem, é curso de comando que acabou. "
                "Recuar o CG reduz a deflexão exigida; aumentar a superfície "
                "de arfagem, também."
            )

        if controls.roll is not None:
            report.key_values(
                controls.roll.summary(), title="Rolamento em regime"
            )
            report.paragraph(
                "O número comparável entre projetos é o ângulo de hélice "
                "pb/2V, que não depende da velocidade. Abaixo de 0,07 a "
                "aeronave responde devagar ao aileron para esta classe."
            )

        if controls.rudder is not None:
            report.key_values(
                controls.rudder.summary(),
                title="Leme para o vento de través",
            )
            report.paragraph(
                "Este é o fecho do caso de vento de através: a análise "
                "látero-direcional diz quanto momento a derrapagem produz, e "
                "aqui se vê se o leme dá conta dele com curso de sobra."
            )

        for note in controls.warnings:
            report.note(note, "warning")

    if outcome.structure is not None:
        structure = outcome.structure
        report.heading("7. Estrutura")
        report.paragraph(
            "A distribuição de sustentação usada aqui é a mesma da polar 3D — "
            "não uma aproximação elíptica. O cortante integra essa carga da "
            "ponta para a raiz, e o momento fletor integra o cortante. A "
            "longarina escolhida é a mais leve do catálogo que atende a "
            "flexão, cisalhamento, flecha, torção e encaixe no perfil."
        )
        report.image(
            plots_dir / "esforcos_estruturais.png",
            "Carga, esforços e linha elástica.",
        )
        report.key_values(structure.loads.summary(), title="Cargas de projeto")
        report.key_values(structure.spar.summary(), title="Longarina")
        report.key_values(
            structure.spar.section.describe(), title="Seção escolhida"
        )
        report.table(
            [
                {
                    "papel": role,
                    "material": material.name,
                    "E [GPa]": round(material.young_modulus / 1e9, 1),
                    "G [GPa]": round(material.shear_modulus / 1e9, 2),
                    "σ admissível [MPa]": round(
                        material.tensile_allowable / 1e6, 0
                    ),
                    "τ admissível [MPa]": round(
                        material.shear_allowable / 1e6, 1
                    ),
                    "densidade [g/cm³]": round(material.density / 1000.0, 2),
                }
                for role, material in structure.spar.section.materials()
            ]
        )
        report.note(
            "As tensões acima são **admissíveis de projeto**, não a ruptura do "
            "corpo de prova. Um ensaio de flexão em três pontos da própria "
            "longarina vale mais que qualquer tabela: materiais próprios podem "
            "ser cadastrados em 'structure.custom_materials' ou pelo botão "
            "'Materiais próprios…' na aba da aeronave.",
            "note",
        )

        report.heading("7.1. Orçamento de massa", level=3)
        report.paragraph(
            "Com a massa saindo da geometria, aumentar a asa deixa de ser "
            "grátis: a longarina cresce mais que proporcionalmente, porque o "
            "momento na raiz sobe com o quadrado do braço. É esse termo que "
            "cria um ótimo de envergadura em vez de empurrar a otimização "
            "para a maior asa possível."
        )
        report.table(structure.mass.rows())
        report.key_values(
            {
                "Massa vazia estimada [kg]": round(structure.empty_mass_kg, 3),
                "Massa vazia informada [kg]": round(
                    outcome.informed_empty_mass, 3
                ),
                "Usada no cálculo de carga útil": (
                    "estimada" if config.structure.use_estimated_mass
                    else "informada"
                ),
                "Passadas do alívio inercial": structure.passes,
            }
        )
        for note in structure.warnings:
            report.note(note, "warning")

    if outcome.failures:
        report.heading("8. Falhas")
        report.table([{"item": n, "motivo": r} for n, r in outcome.failures])

    return report.save(root / "reports" / "relatorio_aeronave.html")


def analyzer_strips(outcome: AircraftPipelineResult) -> int:
    """Número de faixas usadas na análise."""
    if outcome.polar and outcome.polar.points:
        return len(outcome.polar.points[0].strips)
    return 0

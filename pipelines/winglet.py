"""Pipeline do otimizador de winglets e endplates (módulo 5)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import Aircraft
from aircraft.strip import build_polar_bank, reynolds_levels
from aircraft.winglet import (
    WingletEvaluator,
    WingletStudy,
    attach_winglets,
    optimize_winglets,
    report_section,
    strip_winglets,
    wing_tip,
)
from core.logging_setup import get_logger
from iolayer.csv_export import save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder
from pipelines.aircraft import _resolve_airfoils
from pipelines.context import PipelineCancelled, RunContext
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


@dataclass
class WingletPipelineResult:
    """Resultado do otimizador de winglets."""

    study: Optional[WingletStudy] = None
    aircraft: Optional[Aircraft] = None          # aeronave base (sem winglet)
    best_aircraft: Optional[Aircraft] = None     # com o winglet escolhido
    comparison: Dict[str, Dict[str, object]] = field(default_factory=dict)  # base/best: polar, sweep, loads
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)


def _winglet_airfoil(name: str, folder: Path) -> Optional[Airfoil]:
    from xfoil.geometry import load_airfoil_folder

    key = "".join(ch for ch in name.lower() if ch.isalnum())
    try:
        available, _ = load_airfoil_folder(folder, deduplicate=False)
    except Exception:  # noqa: BLE001
        available = []
    for foil in available:
        names = [foil.name] + ([foil.source.stem] if foil.source is not None else [])
        if any("".join(ch for ch in n.lower() if ch.isalnum()) == key for n in names):
            return foil
    match = re.fullmatch(r"naca(\d{4})", key)
    if match:
        foil = Airfoil.naca4(match.group(1))
        foil.name = name
        return foil
    return None


def run_winglet(
    context: RunContext,
    aircraft: Aircraft,
    profiles_folder: Optional[Path | str] = None,
    generate_report: bool = True,
) -> WingletPipelineResult:
    """Otimiza o winglet da aeronave e gera tabelas, figuras e relatório."""
    config = context.config
    reporter = context.reporter
    settings = config.performance.analysis3d
    cfg = config.performance.winglet
    cfg.validate()
    out = WingletPipelineResult()
    base = strip_winglets(aircraft)
    base.validate()
    out.aircraft = base
    root = context.workspace.aircraft / "winglet"

    # ------------------------------------------------------------------ #
    reporter.stage("Polares das seções (asa e winglet)")
    folder = Path(profiles_folder) if profiles_folder else context.workspace.aircraft_inputs()
    airfoils, missing = _resolve_airfoils(base, folder)
    for name in missing:
        out.failures.append((name, f"perfil não encontrado em {folder}"))
    foil = _winglet_airfoil(cfg.airfoil, folder)
    if foil is None:
        out.failures.append((cfg.airfoil, "perfil do winglet não encontrado (use um .dat ou NACA de 4 dígitos)"))
    else:
        airfoils[cfg.airfoil] = foil

    bank = None
    if settings.viscous and airfoils:
        c_tip = wing_tip(base)[3]
        chords = list(AircraftAnalyzer(base, None, settings).mesh.strip_chord)
        chords += [c_tip * cfg.root_chord_range[0] * cfg.taper_range[0], c_tip * cfg.root_chord_range[1]]
        levels = reynolds_levels(chords, settings.velocity_ms, settings.kinematic_viscosity,
                                 max(settings.n_reynolds, 3))
        try:
            bank, failures = build_polar_bank(
                context.runner, airfoils, levels, config.xfoil, config.analysis,
                n_workers=config.runtime.resolved_workers(), progress=reporter.progress,
            )
            out.failures.extend(failures)
            if not bank.names():
                bank = None
        except Exception as exc:  # noqa: BLE001 - sem XFOIL a busca segue com a estimativa
            out.failures.append(("XFOIL", str(exc)))
            bank = None
        if bank is None:
            reporter.message("Sem polares do XFOIL: arrasto de perfil pela estimativa de placa plana.")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")

    from aircraft.drag_buildup import parasite_for_analysis

    parasite = parasite_for_analysis(base, config.performance)

    # ------------------------------------------------------------------ #
    reporter.stage("Testando formatos de winglet")
    evaluator = WingletEvaluator(base, cfg, settings, bank=bank, parasite_cd=parasite)
    reporter.message(
        f"Sem winglet: CDi {evaluator.baseline.cdi:.5f}, CL/CD {evaluator.baseline.ld:.2f} no CL "
        f"{cfg.design_cl:.2f}."
    )
    study = optimize_winglets(
        evaluator,
        progress=lambda d, t, msg: reporter.progress(d, t, msg, "ok"),
        cancelled=reporter.cancelled,
    )
    if reporter.cancelled():
        raise PipelineCancelled("otimização de winglets cancelada")
    out.study = study
    if study.best is not None:
        out.best_aircraft = attach_winglets(base, study.best.design, cfg.n_span)
        reporter.message(f"Melhor: {study.best.design.label()}.")
    for w in study.warnings:
        reporter.message(f"Atenção: {w}")

    # ------------------------------------------------------------------ #
    comparison: Dict[str, Dict[str, object]] = {}
    if out.best_aircraft is not None:
        from aircraft.lateral import LateralAnalyzer

        reporter.stage("Comparação sem e com o winglet (α e β)")
        for key, plane, metrics in (("base", base, study.baseline), ("best", out.best_aircraft, study.best)):
            entry: Dict[str, object] = {}
            try:
                analyzer = AircraftAnalyzer(plane, bank, settings, parasite_cd=parasite,
                                            cancelled=reporter.cancelled)
                entry["polar"] = analyzer.run()
                point = analyzer.evaluate(metrics.alpha_design_cl)
                wi = plane.surfaces.index(plane.wing)
                wing = sorted((s for s in point.strips if s.surface == wi and s.y >= 0), key=lambda s: s.y)
                entry["loads"] = ([s.y for s in wing], [s.cl * s.chord for s in wing])
            except Exception as exc:  # noqa: BLE001
                out.failures.append((f"polar ({key})", str(exc)))
            try:
                beta_max = settings.beta_max_deg if settings.beta_max_deg > 0 else 15.0
                entry["sweep"] = LateralAnalyzer(plane).sweep(
                    metrics.alpha_design_cl, beta_max=beta_max, beta_step=max(settings.beta_step_deg, 1.0))
            except Exception as exc:  # noqa: BLE001
                out.failures.append((f"derrapagem ({key})", str(exc)))
            comparison[key] = entry
            if reporter.cancelled():
                raise PipelineCancelled("cancelado na comparação final")
    out.comparison = comparison

    # ------------------------------------------------------------------ #
    reporter.stage("Exportando")
    name = safe_filename(base.name)
    b = study.baseline
    rows = [m.to_row(b) for m in study.evaluated]
    extra = {"todos": rows}
    for key, entry in comparison.items():
        if entry.get("polar") is not None:
            extra[f"polar_{key}"] = [{"alpha": q.alpha, "CL": q.cl, "CD": q.cd, "Cm": q.cm}
                                     for q in entry["polar"].points]
        if entry.get("sweep") is not None:
            extra[f"beta_{key}"] = entry["sweep"].rows()
    out.outputs["tables"] = save_table(
        [b.to_row(b)] + [m.to_row(b) for m in study.ranking(30)], root / "tabelas",
        f"{name}_winglet_ranking", extra_sheets=extra,
    )
    if out.best_aircraft is not None:
        out.outputs["aircraft"] = [out.best_aircraft.save(root / f"{name}_com_winglet.yaml")]
    if generate_report:
        reporter.stage("Gerando relatório")
        report = ReportBuilder(f"Winglet / endplate: {base.name}",
                               f"{study.summary()['objetivo']} · {len(study.evaluated)} formatos",
                               footer="Gerado pelo FoilGuard Studio (Aeronave 3D › Winglet, VLM + faixas viscosas).")
        report_section(report, study, base, root / "figuras", cfg, comparison)
        if out.failures:
            report.heading("Falhas", 3)
            report.table([{"item": a, "motivo": m} for a, m in out.failures])
        html = report.save(root / f"{name}_winglet.html")
        pdf = report.save_pdf(root / f"{name}_winglet.pdf")
        out.outputs["report"] = [p for p in (html, pdf) if p is not None]
    reporter.stage("Concluído")
    return out

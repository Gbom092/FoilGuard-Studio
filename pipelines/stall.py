"""Pipeline da progressão do estol (Aeronave 3D › Estol)."""

from __future__ import annotations

import copy

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import Aircraft
from aircraft.stall import StallAnalyzer, StallResult, report_section
from aircraft.strip import build_polar_bank, maybe_add_flap_polars, reynolds_levels
from core.logging_setup import get_logger
from iolayer.csv_export import save_table
from iolayer.file_manager import safe_filename
from iolayer.report import ReportBuilder
from pipelines.aircraft import _resolve_airfoils
from pipelines.context import PipelineCancelled, RunContext

logger = get_logger(__name__)


@dataclass
class StallPipelineResult:
    result: Optional[StallResult] = None
    aircraft: Optional[Aircraft] = None
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)


def run_stall(context: RunContext, aircraft: Aircraft, profiles_folder: Optional[Path | str] = None,
              generate_report: bool = True) -> StallPipelineResult:
    config = context.config
    reporter = context.reporter
    settings = copy.deepcopy(config.performance.analysis3d)
    cfg = config.performance.stall
    cfg.validate()
    if cfg.velocity_ms > 0:
        settings.velocity_ms = cfg.velocity_ms
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = StallPipelineResult(aircraft=plane)
    root = context.workspace.aircraft / "estol"

    reporter.stage("Polares das seções (XFOIL)")
    folder = Path(profiles_folder) if profiles_folder else context.workspace.aircraft_inputs()
    airfoils, missing = _resolve_airfoils(plane, folder)
    for name in missing:
        out.failures.append((name, f"perfil não encontrado em {folder}"))
    if not airfoils:
        raise ValueError(f"Nenhum perfil da aeronave foi encontrado em {folder}.")
    from aircraft.slipstream import attach_to_settings

    attach_to_settings(settings, config.performance, aircraft=plane)
    pre = AircraftAnalyzer(plane, None, settings)
    chords = pre.mesh.strip_chord * np.sqrt(pre._q0)
    levels = reynolds_levels(chords, settings.velocity_ms, settings.kinematic_viscosity, max(settings.n_reynolds, 3))
    bank, failures = build_polar_bank(
        context.runner, airfoils, levels, config.xfoil, config.analysis,
        n_workers=config.runtime.resolved_workers(), progress=reporter.progress,
    )
    out.failures.extend(failures)
    if reporter.cancelled():
        raise PipelineCancelled("cancelado durante a análise XFOIL")
    if getattr(cfg, "trimmed", True):
        out.failures.extend(maybe_add_flap_polars(
            bank, context.runner, airfoils, plane, levels, settings, config.xfoil, config.analysis,
            n_workers=config.runtime.resolved_workers(), progress=reporter.progress, message=reporter.message,
        ))
        if reporter.cancelled():
            raise PipelineCancelled("cancelado durante a análise XFOIL")
    if not bank.names():
        raise ValueError("Nenhuma polar de seção foi obtida; sem clmax não há análise de estol.")

    reporter.stage("Seção crítica e progressão do estol")
    from aircraft.drag_buildup import parasite_for_analysis

    parasite = parasite_for_analysis(plane, config.performance, speed=settings.velocity_ms)
    analyzer = StallAnalyzer(plane, bank, settings, cfg, parasite_cd=parasite, airfoils=airfoils)
    reporter.message("Polares por perfil: " + ", ".join(
        f"{n} ({len(bank.data[n].polars)} Re)"
        for n in bank.names()) + f"; Reynolds {', '.join(f'{r:,.0f}'.replace(',', '.') for r in levels)}.")
    try:
        res = analyzer.run(progress=lambda d, t, msg: reporter.progress(d, t, msg, "ok"),
                           cancelled=reporter.cancelled)
    except ValueError as exc:
        extra = "; ".join(f"{n}: {m}" for n, m in out.failures[:6])
        raise ValueError(f"{exc}" + (f" Falhas nas polares: {extra}" if extra else "")) from exc
    if reporter.cancelled():
        raise PipelineCancelled("análise de estol cancelada")
    out.result = res
    reporter.message(
        f"Início do estol a {res.alpha_onset:.1f}° (CLmax {res.cl_max_linear:.3f}), "
        f"em |y|/(b/2) = {res.onset_rel:.2f} ({res.summary()['região']})."
    )
    for w in res.warnings:
        reporter.message(f"Atenção: {w}")

    reporter.stage("Exportando")
    name = safe_filename(plane.name)
    extra = {}
    if res.alphas.size:
        extra["progressao"] = [
            {"alpha": float(a), "CL_nao_linear": float(c), "CL_linear": float(l),
             "area_estolada_%": 100 * float(f)}
            for a, c, l, f in zip(res.alphas, res.cl_nonlinear, res.cl_linear_curve, res.stalled_fraction)
        ]
    if res.washout:
        extra["washout"] = [c.to_row() for c in res.washout]
    out.outputs["tables"] = save_table([s.to_row() for s in res.strips], root / "tabelas", f"{name}_estol",
                                       extra_sheets=extra)
    if generate_report:
        reporter.stage("Gerando relatório")
        report = ReportBuilder(f"Progressão do estol: {plane.name}",
                               f"Método da seção crítica · V = {res.velocity:.1f} m/s",
                               footer="Gerado pelo FoilGuard Studio (Aeronave 3D › Estol, VLM + polares do XFOIL).")
        report_section(report, res, root / "figuras")
        if out.failures:
            report.heading("Falhas", 3)
            report.table([{"item": a, "motivo": m} for a, m in out.failures])
        html = report.save(root / f"{name}_estol.html")
        pdf = report.save_pdf(root / f"{name}_estol.pdf")
        out.outputs["report"] = [p for p in (html, pdf) if p is not None]
    reporter.stage("Concluído")
    return out

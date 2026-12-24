"""Pipelines da polar de arrasto, da esteira da hélice e do momento de charneira."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aircraft.geometry import Aircraft
from core.logging_setup import get_logger
from iolayer.file_manager import safe_filename
from pipelines.context import PipelineCancelled, RunContext

logger = get_logger(__name__)
#: Posição da densidade na tupla de ``isa_conditions``.
DENSITY_INDEX = 2


@dataclass
class ExtraResult:
    kind: str
    aircraft: Optional[Aircraft] = None
    result: object = None
    base: object = None
    figure_dir: Path = Path(".")
    figures: List[Path] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)

    @property
    def warnings(self) -> List[str]:
        return list(getattr(self.result, "warnings", []) or [])


def _ensure_base(context: RunContext, plane: Aircraft, base, profiles_folder, payload: bool = True):
    """Análise completa desta geometria, reaproveitada quando existe.

    ``payload=False`` dispensa o efeito solo e a carga útil, que são a maior
    parte do tempo: só quem usa a carga pede.
    """
    from pipelines.aircraft import complete_payload, run_aircraft
    from pipelines.flight import same_geometry

    from aircraft.clmax_correction import key_of

    fresh = base is not None and getattr(base, "polar", None) is not None and same_geometry(plane, base.aircraft)
    same_clmax = fresh and tuple(getattr(base, "clmax_key", ("",))) == key_of(context.config)
    if not same_clmax:
        context.reporter.stage("Análise completa da aeronave (polar 3D)")
        context.reporter.message("A correção do CLmax ou do arrasto mudou desde a última análise: rodando Polar e estabilidade de "
                                 "novo." if fresh else
                                 "Sem análise completa recente desta geometria: rodando Polar e estabilidade antes.")
        base = run_aircraft(context, aircraft=plane, profiles_folder=profiles_folder, compute_payload=payload,
                            generate_plots=False, generate_report=False)
    elif payload and getattr(base, "payload", None) is None and getattr(base, "bank", None) is not None \
            and not any(f[0] == "carga útil" for f in getattr(base, "failures", [])):
        context.reporter.message("A análise anterior foi feita sem a carga útil: calculando só o que falta.")
        complete_payload(context, base)
    if context.reporter.cancelled():
        raise PipelineCancelled("cancelado")
    return base


def _density(config) -> float:
    try:
        from performance.atmosphere import isa_conditions

        m = config.performance.mission
        return float(isa_conditions(m.altitude_m, m.temperature_offset_c)[DENSITY_INDEX])
    except Exception:  # noqa: BLE001
        return 1.225


def _report(title, subtitle, out_html: Path, sections, failures):
    from iolayer.report import ReportBuilder

    rb = ReportBuilder(title, subtitle, footer="Gerado pelo FoilGuard Studio (Aeronave 3D).")
    for kind, *args in sections:
        getattr(rb, kind)(*args)
    if failures:
        rb.heading("Falhas", 3)
        rb.table([{"item": a, "motivo": m} for a, m in failures])
    html = rb.save(out_html)
    pdf = rb.save_pdf(out_html.with_suffix(".pdf"))
    return [p for p in (html, pdf) if p is not None]


# --------------------------------------------------------------------------- #
def run_drag_polar(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                   mass_kg: float = 0.0, generate_report: bool = True) -> ExtraResult:
    from aircraft.drag_buildup import parasite_buildup
    from aircraft.drag_polar import analyze_drag_polar, figures
    from iolayer.csv_export import save_table
    from performance.propulsion import build_thrust_model

    config = context.config
    perf = config.performance
    perf.drag.validate()
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("arrasto", aircraft=plane)
    root = context.workspace.aircraft / "polar_arrasto"
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder, mass_kg <= 0 and perf.flight.payload_kg <= 0)
    out.base = base

    context.reporter.stage("Polar de arrasto")
    rho = _density(config)
    settings = perf.analysis3d
    if mass_kg <= 0:
        payload = perf.flight.payload_kg if perf.flight.payload_kg > 0 else (
            base.payload.payload_kg if getattr(base, "payload", None) is not None else 0.0)
        mass_kg = float(plane.empty_mass_kg) + float(payload)
    try:
        model = build_thrust_model(perf.propulsion, density=rho)
        thrust_fn = lambda v: float(model.thrust(v))  # noqa: E731
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("tração", str(exc)))
        thrust_fn = None
    res = analyze_drag_polar(
        base.polar, plane, mass_kg=mass_kg, density=rho,
        buildup_fn=lambda v: parasite_buildup(plane, perf.drag, v, settings.kinematic_viscosity),
        thrust_fn=thrust_fn, reference_speed=settings.velocity_ms)
    out.result = res
    context.reporter.message(
        f"CD0 {res.cd0:.4f}, e {res.oswald:.2f}, (L/D) máx {res.ld_max:.1f} em CL {res.cl_ld_max:.2f}; "
        f"parasita (build-up) {res.buildup.total:.4f}.")
    if not perf.drag.enabled:
        res.warnings.append("O build-up não está ligado na polar 3D (Polar e estabilidade usa o parasita antigo "
                            "da fuselagem); aqui o parasita já é o do build-up.")
    out.figures = figures(res, out.figure_dir)
    name = safe_filename(plane.name)
    out.outputs["tables"] = save_table(res.rows(), root / "tabelas", f"{name}_polar_arrasto",
                                       extra_sheets={"build_up": res.buildup.rows()})
    if generate_report:
        secs = [("key_values", res.summary(), "Resumo"),
                ("heading", "Arrasto parasita por componente", 3), ("table", res.buildup.rows())]
        secs += [("image", p, "") for p in out.figures]
        out.outputs["report"] = _report(f"Polar de arrasto: {plane.name}", f"ρ = {rho:.3f} kg/m³",
                                        root / f"{name}_polar_arrasto.html", secs, out.failures)
    return out


# --------------------------------------------------------------------------- #
def run_slipstream(context: RunContext, aircraft: Aircraft, base=None, reference_alpha: float = 4.0,
                   generate_report: bool = True) -> ExtraResult:
    from aircraft.drag_buildup import parasite_for_analysis
    from aircraft.slipstream import propellers_from_config
    from aircraft.slipstream_study import figures, run_study
    from pipelines.flight import same_geometry

    config = context.config
    perf = config.performance
    cfg = copy.deepcopy(perf.slipstream)
    cfg.enabled = True
    cfg.validate()
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("hélice", aircraft=plane)
    root = context.workspace.aircraft / "helice"
    out.figure_dir = root / "figuras"
    rho = _density(config)
    props = propellers_from_config(cfg, aircraft=plane, propulsion=perf.propulsion, speed=cfg.speed_ms,
                                   density=rho)
    if not props:
        raise ValueError("Defina o diâmetro e a tração da hélice (ou o modelo de propulsão).")
    bank = None
    if base is not None and getattr(base, "bank", None) is not None and same_geometry(plane, base.aircraft):
        bank = base.bank
    context.reporter.stage("Aeronave com e sem a esteira da hélice")
    res = run_study(plane, perf.analysis3d, props, cfg.speed_ms, reference_alpha=reference_alpha, bank=bank,
                    parasite_cd=parasite_for_analysis(plane, perf, speed=cfg.speed_ms),
                    cancelled=context.reporter.cancelled)
    if context.reporter.cancelled():
        raise PipelineCancelled("cancelado")
    out.result = res
    out.figures = figures(res, plane, out.figure_dir)
    if generate_report:
        name = safe_filename(plane.name)
        secs = [("key_values", res.summary(), "Resumo"),
                ("key_values", {k: (f"{v:.4g}" if isinstance(v, float) else v)
                                for k, v in props[0].describe().items()}, "Hélice")]
        secs += [("image", p, "") for p in out.figures]
        out.outputs["report"] = _report(f"Esteira da hélice: {plane.name}", f"V = {cfg.speed_ms:.1f} m/s",
                                        root / f"{name}_helice.html", secs, out.failures)
    return out


# --------------------------------------------------------------------------- #
def design_speed(config) -> float:
    """Velocidade de dimensionamento da charneira (VD se não informada)."""
    perf = config.performance
    cfg = perf.hinge
    if cfg.speed_ms > 0:
        return float(cfg.speed_ms)
    fl = perf.flight
    cruise = fl.cruise_speed_ms if fl.cruise_speed_ms > 0 else perf.analysis3d.velocity_ms
    return float(fl.vd_factor * cruise)


def run_hinge(context: RunContext, aircraft: Aircraft, generate_report: bool = True) -> ExtraResult:
    from aircraft.hinge import figures, analyze_hinge
    from aircraft.slipstream import propellers_from_config
    from iolayer.csv_export import save_table

    config = context.config
    perf = config.performance
    cfg = perf.hinge
    cfg.validate()
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("charneira", aircraft=plane)
    root = context.workspace.aircraft / "charneira"
    out.figure_dir = root / "figuras"
    rho = _density(config)
    speed = design_speed(config)
    props = []
    if perf.slipstream.enabled:
        props = propellers_from_config(perf.slipstream, aircraft=plane, propulsion=perf.propulsion, speed=speed,
                                       density=rho)
    context.reporter.stage("Momento de charneira")
    res = analyze_hinge(plane, perf.analysis3d, cfg, speed, rho, propellers=props)
    out.result = res
    for c in res.controls:
        context.reporter.message(f"'{c.name}': servo ≥ {c.servo_torque_kgfcm:.1f} kgf·cm "
                                 f"({c.servo_torque_nm:.3f} N·m) a {speed:.1f} m/s.")
    out.figures = figures(res, out.figure_dir)
    name = safe_filename(plane.name)
    rows = [c.to_row() for c in res.controls]
    extra = {}
    for c in res.controls:
        for s in c.sides:
            extra[f"{c.name}_{s.side}"[:28]] = s.table
    out.outputs["tables"] = save_table(rows, root / "tabelas", f"{name}_charneira", extra_sheets=extra)
    if generate_report:
        secs = [("key_values", res.summary(), "Resumo"), ("table", rows)]
        secs += [("image", p, "") for p in out.figures]
        out.outputs["report"] = _report(f"Momento de charneira: {plane.name}",
                                        f"V = {speed:.1f} m/s · FS {cfg.safety_factor:g}",
                                        root / f"{name}_charneira.html", secs, out.failures)
    return out

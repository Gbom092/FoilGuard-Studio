"""Pipeline de voo: peso e balanceamento, desempenho, V-n, dinâmica e controle.

Parte da análise completa da aeronave (polar 3D, carga útil, esteira); se não
houver uma recente da mesma geometria, roda-a antes. Tudo o mais é VLM e
contas rápidas.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from aircraft.geometry import Aircraft
from core.logging_setup import get_logger
from iolayer.file_manager import safe_filename
from pipelines.context import PipelineCancelled, RunContext

logger = get_logger(__name__)


@dataclass
class FlightResult:
    aircraft: Optional[Aircraft] = None
    base: object = None                      # AircraftPipelineResult usado
    weight_balance: object = None
    performance: object = None
    dynamics: object = None
    control: object = None
    figure_dir: Path = Path(".")
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)

    @property
    def warnings(self) -> List[str]:
        out = []
        for part in (self.weight_balance, self.performance, self.dynamics, self.control):
            out += list(getattr(part, "warnings", []) or [])
        return out


def same_geometry(a: Aircraft, b: Optional[Aircraft]) -> bool:
    if b is None:
        return False
    try:
        da, db = a.to_dict(), b.to_dict()
    except Exception:  # noqa: BLE001
        return False
    for d in (da, db):
        d.pop("cg_x", None)
        d.pop("empty_mass_kg", None)
    return da == db


def _thrust_slope(model, speed: float, electric: bool, sigma: float) -> float:
    dv = 0.5
    t = np.asarray(model.thrust(np.array([speed - dv, speed + dv])), float)
    slope = float((t[1] - t[0]) / (2 * dv))
    return slope if electric else slope * sigma


def wb_figure(wb, out: Path) -> Path:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4), dpi=130, layout="constrained")
    ax = fig.subplots()
    xs = [c.cg_x for c in wb.cases]
    ms = [c.mass_kg for c in wb.cases]
    ax.plot(xs, ms, color="#0072B2", marker="o", label="condições de carregamento")
    for c in wb.cases:
        ax.annotate(c.name, (c.cg_x, c.mass_kg), textcoords="offset points", xytext=(6, -4), fontsize=7)
    ax.axvline(wb.neutral_point, color="#D55E00", lw=1.5, label="ponto neutro")
    ax.axvline(wb.aft_limit, color="#D55E00", ls="--", lw=1, label="limite traseiro (margem mínima)")
    if math.isfinite(wb.forward_limit):
        ax.axvline(wb.forward_limit, color="#009E73", ls="--", lw=1, label="limite dianteiro (rotação)")
        ax.axvspan(wb.forward_limit, wb.aft_limit, color="#009E73", alpha=0.08)
    ax.axvspan(wb.le_mac, wb.le_mac + wb.mac, color="#999999", alpha=0.08, label="corda média")
    ax.set_xlabel("x do CG [m]")
    ax.set_ylabel("massa [kg]")
    ax.set_title("Passeio do CG", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    p = out / "peso_balanceamento.png"
    fig.savefig(p)
    return p


def run_flight(context: RunContext, aircraft: Aircraft, profiles_folder: Optional[Path | str] = None,
               base=None, generate_report: bool = True) -> FlightResult:
    from aircraft.control_authority import analyze_control, figures as control_figures
    from aircraft.controls import ControlAnalyzer, classify_controls
    from aircraft.dynamics import analyze_dynamics, figures as dyn_figures
    from aircraft.lateral import LateralAnalyzer
    from iolayer import latex
    from iolayer.csv_export import save_table
    from iolayer.report import ReportBuilder
    from performance.atmosphere import isa_conditions
    from performance.envelope import PolarCurve, analyze_performance, figures as perf_figures
    from performance.propulsion import build_thrust_model
    from performance.weight_balance import analyze_weight_balance
    from pipelines.aircraft import run_aircraft

    config = context.config
    reporter = context.reporter
    perf_cfg = config.performance
    cfg = perf_cfg.flight
    cfg.validate()
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = FlightResult(aircraft=plane)
    root = context.workspace.aircraft / "voo"
    out.figure_dir = root / "figuras"
    out.figure_dir.mkdir(parents=True, exist_ok=True)

    if base is None or getattr(base, "polar", None) is None or not same_geometry(plane, base.aircraft):
        reporter.stage("Análise completa da aeronave (polar 3D)")
        reporter.message("Sem análise completa recente desta geometria: rodando Polar e estabilidade antes.")
        base = run_aircraft(context, aircraft=plane, profiles_folder=profiles_folder, compute_payload=True,
                            generate_plots=False, generate_report=False)
    out.base = base
    if reporter.cancelled():
        raise PipelineCancelled("cancelado")
    polar = base.polar
    curve = PolarCurve.from_polar(polar)
    payload = cfg.payload_kg if cfg.payload_kg > 0 else (
        base.payload.payload_kg if getattr(base, "payload", None) is not None else 0.0)

    reporter.stage("Peso e balanceamento")
    wb = analyze_weight_balance(plane, cfg, polar.neutral_point, payload)
    out.weight_balance = wb
    mass = wb.loaded.mass_kg
    loaded = copy.deepcopy(plane)
    loaded.cg_x, loaded.cg_z = wb.loaded.cg_x, wb.loaded.cg_z

    reporter.stage("Desempenho em voo e diagrama V-n")
    mission = perf_cfg.mission
    _t, _p, rho = isa_conditions(mission.altitude_m, mission.temperature_offset_c)
    electric = perf_cfg.propulsion.model == "electric"

    def thrust_factory(density):
        return build_thrust_model(perf_cfg.propulsion, base_dir=context.workspace.root, density=density)

    model = thrust_factory(rho)
    note = next(iter(model.describe().values()), "") if hasattr(model, "describe") else ""
    perf = analyze_performance(curve, mass, plane.reference_area, plane.reference_chord, mission.altitude_m,
                               mission.temperature_offset_c, thrust_factory, electric, cfg, str(note))
    out.performance = perf
    reporter.message(f"Vs {perf.stall_speed:.1f} m/s, Vmax {perf.v_max:.1f} m/s, RC máx {perf.rc_max:.2f} m/s.")
    if perf.vn is not None and config.structure.load_factor < perf.vn.n_design_pos - 1e-6:
        perf.warnings.append(
            f"A estrutura (Aeronave 3D › Estrutura) usa n = {config.structure.load_factor:.2f}, abaixo do n de "
            f"projeto do V-n ({perf.vn.n_design_pos:.2f}).")

    reporter.stage("Estabilidade dinâmica")
    v_cruise = cfg.cruise_speed_ms if cfg.cruise_speed_ms > 0 else max(perf.v_md, 1.3 * perf.stall_speed)
    cl = mass * 9.80665 / (0.5 * rho * v_cruise ** 2 * plane.reference_area)
    alpha = curve.alpha_at(cl)
    try:
        lat = LateralAnalyzer(loaded).evaluate(alpha)
        slope = _thrust_slope(model, v_cruise, electric, rho / 1.225)
        out.dynamics = analyze_dynamics(loaded, curve, lat, mass, wb.inertia, v_cruise, rho,
                                        tail_wake=getattr(base, "tail_wake", None), thrust_slope=slope)
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("dinâmica", str(exc)))
        logger.exception("dinâmica")

    reporter.stage("Autoridade de controle")
    try:
        roles = classify_controls(ControlAnalyzer(loaded).derivatives(alpha))
        v_rot = float("nan")
        pl = getattr(base, "payload", None)
        if pl is not None and getattr(pl, "takeoff", None) is not None:
            v_rot = pl.takeoff.rotation_speed_ms
        if not (math.isfinite(v_rot) and v_rot > 0):
            v_rot = mission.rotation_margin * perf.stall_speed
        effect = None
        bank = getattr(base, "bank", None)
        if (bank is not None and getattr(bank, "has_flaps", lambda: False)()
                and getattr(perf_cfg.analysis3d, "flap_polars", True)):
            from aircraft.strip import ControlEffectiveness

            levels = list(getattr(base, "reynolds", []) or []) or [3e5]
            effect = ControlEffectiveness(bank, loaded, float(np.median(levels)))
        out.control = analyze_control(loaded, curve, roles, wb, perf, out.dynamics, mass, rho, model, electric,
                                      cfg, perf_cfg.aircraft, v_rot, mission.crosswind_ms, effectiveness=effect)
        wb.forward_limit = out.control.forward_cg_limit
        if math.isfinite(wb.forward_limit):
            for c in wb.cases:
                if c.cg_x < wb.forward_limit:
                    wb.warnings.append(f"Condição '{c.name}': CG à frente do limite dianteiro da rotação "
                                       f"({wb.forward_limit:.4f} m).")
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("controle", str(exc)))
        logger.exception("controle")
    if reporter.cancelled():
        raise PipelineCancelled("cancelado")

    reporter.stage("Figuras, tabelas, LaTeX e relatório")
    figs = [(wb_figure(wb, out.figure_dir), "Passeio do CG com os limites dianteiro e traseiro.")]
    figs += perf_figures(perf, out.figure_dir)
    if out.dynamics is not None:
        figs += dyn_figures(out.dynamics, out.figure_dir)
    if out.control is not None:
        figs += control_figures(out.control, out.figure_dir)
    name = safe_filename(plane.name)
    sheets = {
        "casos_cg": [c.to_row() for c in wb.cases],
        "desempenho": [{"V_ms": v, "CL": c, "D_N": d, "T_N": t, "Preq_W": pr, "Pdisp_W": pa, "RC_ms": rc}
                       for v, c, d, t, pr, pa, rc in zip(perf.curve.speed, perf.curve.cl, perf.curve.drag,
                                                         perf.curve.thrust, perf.curve.power_required,
                                                         perf.curve.power_available, perf.curve.rc)],
        "teto": [{"altitude_m": h, "RCmax_ms": r} for h, r in perf.ceiling],
        "curva": [{"V_ms": t.speed, "n": t.n, "limite": t.limit, "raio_m": t.radius, "taxa_deg_s": t.rate_deg_s}
                  for t in perf.turn],
    }
    if perf.vn is not None:
        sheets["vn"] = perf.vn.corner_rows()
    if out.dynamics is not None:
        sheets["modos"] = [m.to_row() for m in out.dynamics.modes]
        sheets["derivadas"] = out.dynamics.derivative_rows()
    if out.control is not None and out.control.roll_rows:
        sheets["rolamento"] = out.control.roll_rows
    out.outputs["tables"] = save_table([l.to_row() for l in wb.lines], root / "tabelas", f"{name}_voo",
                                       extra_sheets=sheets)
    tex = latex.write_sections(latex.flight_sections(out), root / "latex",
                               title=f"Desempenho e estabilidade: {plane.name}")
    out.outputs["latex"] = [tex]
    if generate_report:
        rb = ReportBuilder(f"Voo: {plane.name}", f"{mass:.2f} kg · {mission.altitude_m:.0f} m",
                           footer="Gerado pelo FoilGuard Studio (desempenho, V-n, dinâmica, controle).")
        rb.heading("1. Peso e balanceamento")
        rb.key_values(_fmt(wb.summary()))
        rb.table([_fmt(l.to_row()) for l in wb.lines])
        rb.table([_fmt(c.to_row()) for c in wb.cases])
        rb.heading("2. Desempenho em voo e V-n")
        rb.key_values(_fmt(perf.summary()))
        if perf.vn is not None:
            rb.table([_fmt(r) for r in perf.vn.corner_rows()])
        if out.dynamics is not None:
            rb.heading("3. Estabilidade dinâmica")
            rb.key_values(_fmt(out.dynamics.summary()))
            rb.table([_fmt(m.to_row()) for m in out.dynamics.modes])
            rb.table([_fmt(r) for r in out.dynamics.derivative_rows()])
        if out.control is not None:
            rb.heading("4. Autoridade de controle")
            rb.key_values(_fmt(out.control.summary()))
            if out.control.roll_rows:
                rb.table([_fmt(r) for r in out.control.roll_rows])
        rb.heading("Figuras")
        for path, caption in figs:
            rb.image(path, caption)
        for w in out.warnings:
            rb.note(w, "warning")
        if out.failures:
            rb.table([{"item": a, "motivo": m} for a, m in out.failures])
        html = rb.save(root / f"{name}_voo.html")
        pdf = rb.save_pdf(root / f"{name}_voo.pdf")
        out.outputs["report"] = [p for p in (html, pdf) if p is not None]
    reporter.stage("Concluído")
    return out


def _fmt(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

"""Pipeline da calibração com voo real (Validação › Voo real)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from aircraft.geometry import Aircraft
from pipelines.aero_extras import ExtraResult, _ensure_base, _report
from pipelines.aircraft_studies import _root, _sections_for
from pipelines.context import RunContext


def current_clmax_factor(config, base) -> float:
    """Fator de ``clmax`` já embutido na polar da análise (média das seções da asa)."""
    from aircraft.clmax_correction import factor_for

    mode = config.analysis.clmax_correction
    if mode == "manual":
        return float(config.analysis.clmax_factor)
    if mode == "ensaios":
        text = (getattr(base.polar, "clmax_info", {}) or {}).get("Correção do CLmax", "")
        try:
            return float(text.split("×")[1].split()[0].replace(",", "."))
        except (IndexError, ValueError):
            return factor_for(0.12)
    return 1.0


def run_flight_log(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                   generate_report: bool = True) -> ExtraResult:
    from performance.atmosphere import isa_conditions
    from performance.envelope import PolarCurve
    from performance.flight_log import FlightLogError, figures, fit_flight, load_log
    from performance.propulsion import build_thrust_model

    perf, rep = context.config.performance, context.reporter
    cfg = perf.flight_log
    cfg.validate()
    if not cfg.file.strip():
        raise FlightLogError("Escolha o arquivo do registro de voo.")
    path = Path(cfg.file.strip())
    if not path.is_absolute():
        path = context.workspace.root / path
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("voo real", aircraft=plane)
    root = _root(context, "voo_real")
    out.figure_dir = root / "figuras"
    rep.stage("Lendo o registro")
    log = load_log(path)
    rep.message(f"{log.source}: {log.t[-1]:.0f} s, V até {np.max(log.v):.1f} m/s, "
                f"altura até {np.ptp(log.h):.0f} m" + ("" if log.throttle is None else ", com manete") + ".")
    base = _ensure_base(context, plane, base, profiles_folder, cfg.mass_kg <= 0 and perf.flight.payload_kg <= 0)
    out.base = base
    mass = float(cfg.mass_kg)
    if mass <= 0:
        load = perf.flight.payload_kg if perf.flight.payload_kg > 0 else (
            base.payload.payload_kg if getattr(base, "payload", None) is not None else 0.0)
        mass = float(plane.empty_mass_kg) + (float(load) if math.isfinite(load) else 0.0)
    m = perf.mission

    def density(rise):
        # Baixo o bastante para ser linear na altura: dois pontos resolvem.
        top = max(float(np.max(rise)), 1.0)
        lo, hi = (isa_conditions(m.altitude_m + z, m.temperature_offset_c)[2] for z in (0.0, top))
        return lo + (hi - lo) * np.asarray(rise) / top

    rho0 = isa_conditions(m.altitude_m, m.temperature_offset_c)[2]
    try:
        model = build_thrust_model(perf.propulsion, base_dir=context.workspace.root, density=rho0)

        def thrust(v):
            # O modelo elétrico resolve um ponto por vez: tabela em V.
            grid = np.linspace(0.0, max(float(np.max(v)), 1.0) * 1.02, 40)
            return np.interp(v, grid, np.asarray(model.thrust(grid), float))
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("tração", str(exc)))
        thrust = None
    curve = PolarCurve.from_polar(base.polar)
    rep.stage("Ajustando arrasto e tração")
    res = fit_flight(log, mass, plane.reference_area, density, curve.cd_at, thrust, cl_max=curve.cl_max,
                     indicated=cfg.speed_kind == "indicada", motor=cfg.motor, window_s=cfg.smooth_s,
                     t_range=(cfg.t_start_s, cfg.t_end_s if cfg.t_end_s > 0 else 1e9), stalled=cfg.stalled)
    # O que aplicar na configuração: sobre o que a polar e a tração já tinham.
    res.apply = {}
    if "cd0" in res.fitted:
        res.apply["cd0"] = float(np.clip(getattr(perf.drag, "flight_cd0", 0.0) + res.dcd0, -0.05, 0.2))
    if "thrust" in res.fitted:
        res.apply["thrust"] = float(np.clip(perf.propulsion.flight_factor * res.k_thrust, 0.2, 2.0))
    if "CLmax" in res.errors:
        res.apply["clmax"] = float(np.clip(current_clmax_factor(context.config, base) * (1 + res.errors["CLmax"]), 0.5, 1.2))
    out.result = res
    out.figures = figures(res, out.figure_dir)
    if generate_report:
        secs = _sections_for(res, [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Voo real contra previsão: {plane.name}", log.source, root / "voo_real.html", secs,
                                        out.failures)
    rep.stage("Concluído")
    return out

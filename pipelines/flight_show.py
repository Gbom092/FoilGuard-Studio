"""Pipelines do dimensionamento dos comandos e do voo simulado em 3D.

Os dois partem da análise completa da aeronave (polar 3D e polares das
seções), que roda antes se a geometria mudou, e usam a mesma massa, inércias,
trem e propulsão da Simulação 6-DOF.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np

from aircraft.geometry import Aircraft
from core.logging_setup import get_logger
from pipelines.aero_extras import ExtraResult, _ensure_base, _report
from pipelines.aircraft_studies import _fmt_rows, _root, _sections_for, sim_settings
from pipelines.context import PipelineCancelled, RunContext

logger = get_logger(__name__)
G = 9.80665


def _speeds(perf, polar, mass: float, area: float, rho: float):
    """(Vs, V de cruzeiro) com a polar 3D."""
    cl_max = float(np.max(polar.cl))
    vs = math.sqrt(2 * mass * G / (rho * area * max(cl_max, 0.3)))
    vc = float(perf.flight.cruise_speed_ms)
    if vc <= 0:
        pts = [p for p in polar.points if p.cl > 0.1 and p.cd > 0]
        best = max(pts, key=lambda p: p.cl / p.cd) if pts else None
        v_md = math.sqrt(2 * mass * G / (rho * area * best.cl)) if best is not None else 1.5 * vs
        vc = max(v_md, 1.3 * vs)
    return vs, vc


def _effect_scale(bank, plane, base, roles, aircraft_controls) -> dict:
    """Fator das polares defletidas / curva de projeto, por papel."""
    from aircraft.control_sizing import plain_flap_factor
    from aircraft.strip import ControlEffectiveness

    out = {}
    if bank is None or not getattr(bank, "has_flaps", lambda: False)():
        return out
    levels = list(getattr(base, "reynolds", []) or []) or [3e5]
    effect = ControlEffectiveness(bank, plane, float(np.median(levels)))
    for role, name in roles.items():
        c = aircraft_controls.get(name)
        if c is None or not effect.available(name):
            continue
        ref = 10.0
        k = 0.5 * (effect.factor(name, ref) + effect.factor(name, -ref))
        out[role] = float(np.clip(k / plain_flap_factor(ref, 1 - c.hinge_chord), 0.5, 1.3))
    return out


# --------------------------------------------------------------------------- #
def run_control_sizing(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                       generate_report: bool = True) -> ExtraResult:
    from aircraft.control_sizing import (ELEVON_TAIL_MSG, GOOD_ROLES_MSG, ROLE_LABEL, Requirements, SizingBounds, figures,
                                         fit_endplates, plain_flap_factor, size_controls, tip_fin, with_endplates)
    from aircraft.sim6dof import build_tables
    from performance.envelope import PolarCurve
    from performance.weight_balance import analyze_weight_balance

    perf = context.config.performance
    cfg = perf.control_sizing
    cfg.validate()
    plane = copy.deepcopy(aircraft)
    plane.validate()
    roles = [r for r, on in (("roll", cfg.aileron), ("pitch", cfg.elevator), ("yaw", cfg.rudder)) if on]
    if not roles and not cfg.endplate_rudder:
        raise ValueError(GOOD_ROLES_MSG)
    if cfg.uses_elevon(plane):
        if plane.horizontal_tail is not None:
            raise ValueError(ELEVON_TAIL_MSG)
        roles = ["elevon"] + (["yaw"] if cfg.rudder else [])
    out = ExtraResult("dimensionamento dos comandos", aircraft=plane)
    root = _root(context, "comandos")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder, perf.studies3d.sim_payload_kg < 0)
    out.base = base
    settings, thrust, _pl = sim_settings(context, plane, base)
    fl = perf.flight
    context.reporter.stage("Condição de projeto")
    tables = build_tables(plane, base.polar, thrust, settings, perf.analysis3d)
    area, rho = plane.reference_area, settings.density
    vs, vc = _speeds(perf, base.polar, settings.mass_kg, area, rho)
    payload = max(settings.mass_kg - plane.empty_mass_kg, 0.0)
    wb = analyze_weight_balance(plane, fl, base.polar.neutral_point, payload)
    mac = plane.wing.mean_aerodynamic_chord
    gear_x = settings.main_gear_x if math.isfinite(settings.main_gear_x) else wb.loaded.cg_x + 0.15 * mac
    height = float(perf.aircraft.wing_height_m)
    if plane.landing_gear is not None and plane.landing_gear.cg_height > 0:
        height = float(plane.landing_gear.cg_height) - wb.loaded.cg_z
    v_rot = settings.vr_factor * vs
    v_hinge = perf.hinge.speed_ms if perf.hinge.speed_ms > 0 else fl.vd_factor * vc
    wind = cfg.crosswind_ms if cfg.crosswind_ms > 0 else (perf.mission.crosswind_ms or 3.0)
    req = Requirements(
        mass=wb.loaded.mass_kg, cg_x=wb.loaded.cg_x, cg_z=wb.loaded.cg_z, rho=rho, v_stall=vs, v_rotation=v_rot,
        v_approach=fl.approach_factor * vs, v_max=max(1.25 * vc, 1.6 * vs), v_hinge=v_hinge,
        inertia=settings.inertia, gear_x=gear_x, ground_height=height,
        ground_alpha=float(perf.aircraft.ground_alpha_deg), thrust_vr=thrust(v_rot),
        thrust_line_z=fl.thrust_line_z_m, rotation_accel=fl.rotation_accel_deg_s2, roll_time_30=fl.roll_time_30_s,
        crosswind=wind, max_usage=cfg.max_usage, servo_kgfcm=cfg.servo_kgfcm,
        hinge_factor=perf.hinge.safety_factor * perf.hinge.linkage_ratio * perf.hinge.viscous_factor,
        roll_helix=cfg.roll_helix, cn_beta_min=cfg.cn_beta_min if cfg.resize_tail else 0.0, friction=settings.rolling_friction,
        stall_reach=cfg.stall_reach, extra_cases=((wb.empty.mass_kg, wb.empty.cg_x),),
        sideslip_max=cfg.sideslip_max_deg if cfg.endplate_rudder else 0.0)
    flap, defl = (cfg.flap_min, cfg.flap_max), (cfg.deflection_min, cfg.deflection_max)
    tail_y0 = (0.0, 0.3) if cfg.tail_free_span else (0.0, 0.0)
    tail_y1 = (0.7, 1.0) if cfg.tail_free_span else (1.0, 1.0)
    bounds = {"roll": SizingBounds(flap, (cfg.aileron_y0_min, cfg.aileron_y0_max),
                                   (cfg.aileron_y1_min, cfg.aileron_y1_max), defl),
              "elevon": SizingBounds(flap, (cfg.elevon_y0_min, cfg.elevon_y0_max),
                                     (cfg.aileron_y1_min, cfg.aileron_y1_max), defl),
              "pitch": SizingBounds(flap, tail_y0, tail_y1, defl), "yaw": SizingBounds(flap, tail_y0, tail_y1, defl)}
    scale = _effect_scale(getattr(base, "bank", None), plane, base, tables.roles,
                          {c.name: c for s in plane.surfaces for c in s.controls})
    both = [scale.pop(r) for r in ("pitch", "roll") if r in scale] if "elevon" in roles else []
    if both:
        scale["elevon"] = float(np.mean(both))

    def hinge(ac) -> dict:
        from aircraft.hinge import analyze_hinge

        h = analyze_hinge(ac, perf.analysis3d, perf.hinge, v_hinge, rho,
                          alphas=[perf.hinge.alpha_min_deg, perf.hinge.alpha_max_deg])
        return {c.name: c.servo_torque_kgfcm for c in h.controls}

    def factor(role, d, r):
        return plain_flap_factor(d, r) * scale.get(role, 1.0)

    curve = PolarCurve.from_polar(base.polar)
    drawn, plate = plane, {}
    if cfg.endplate_rudder:
        req.cn_beta_min = cfg.endplate_cn_beta_min
        if cfg.crosswind_ms <= 0 and perf.mission.crosswind_ms <= 0:
            req.crosswind = wind = 0.0
        roles = [r for r in roles if r != "yaw"] + ["yaw"]
        if tip_fin(plane) is None and plane.vertical_tail is None:
            context.reporter.stage("Tamanho do endplate")
            lo, hi = cfg.endplate_height_min_m, cfg.endplate_height_max_m
            sides = ("both", "down", "up") if cfg.endplate_side == "auto" else (cfg.endplate_side,)
            h, side, solved = fit_endplates(plane, req, curve, bounds, "elevon" if cfg.uses_elevon(plane) else "roll",
                                            (lo, hi), sides, effectiveness=factor, coeffs=tables.coeffs,
                                            cancelled=context.reporter.cancelled, message=context.reporter.message)
            if context.reporter.cancelled():
                raise PipelineCancelled("cancelado")
            drawn = with_endplates(plane, h, side)
            c = float(drawn.surfaces[-1].sections[0].chord)
            plate = {"height": h, "chord": c, "area": h * c, "side": side}
            if not solved:
                out.warnings_extra = [f"Nem o endplate mais alto da faixa ({1000 * hi:.0f} mm) cumpre todos os requisitos "
                                      "do leme."]
    context.reporter.stage("Mapas de eficácia e otimização")
    res = size_controls(drawn, req, curve, bounds, roles, effectiveness=factor, split_travel=cfg.split_travel,
                        coeffs=tables.coeffs, hinge=hinge,
                        weights=(cfg.weight_area, cfg.weight_torque, cfg.weight_deflection),
                        tail_range=(cfg.tail_area_min, cfg.tail_area_max) if cfg.resize_tail and not plate else None,
                        cancelled=context.reporter.cancelled, message=context.reporter.message)
    if context.reporter.cancelled():
        raise PipelineCancelled("cancelado")
    if plate:
        res.endplate, res.added, res.original = plate, copy.deepcopy(drawn.surfaces[len(plane.surfaces):]), plane
        res.warnings += getattr(out, "warnings_extra", [])
        res.warnings.append("Os endplates são novos: a polar, o arrasto, a massa e o CG usados aqui são os da aeronave sem "
                            "eles. Depois de aplicar, rode Polar e estabilidade de novo.")
    if scale:
        res.eff_source = "curva de projeto calibrada pelas polares defletidas: " + ", ".join(
            f"{ROLE_LABEL[k]} ×{v:.2f}" for k, v in scale.items())
    out.result = res
    out.figures = figures(res, out.figure_dir)
    if generate_report and res.designs:
        cond = {"Massa [kg]": req.mass, "CG x [m]": req.cg_x, "V de estol [m/s]": vs, "V de rotação [m/s]": v_rot,
                "V de aproximação [m/s]": req.v_approach, "V de charneira [m/s]": v_hinge,
                "Vento de través [m/s]": wind, "Eficácia dos flapes": res.eff_source}
        secs = _sections_for(res, [
            ("heading", "Condição de projeto", 3),
            ("key_values", {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in cond.items()}, ""),
            ("heading", "Geometria dos comandos", 3), ("table", res.geometry_rows()),
            ("heading", "Requisitos", 3), ("table", _fmt_rows([c.to_row() for c in res.checks])),
            ("heading", "Conferência no VLM completo", 3), ("table", _fmt_rows(res.verification))]
            + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Dimensionamento dos comandos: {plane.name}",
                                        f"{req.mass:.2f} kg, V de rotação {v_rot:.1f} m/s", root / "comandos.html",
                                        secs, out.failures)
    context.reporter.stage("Concluído")
    return out


# --------------------------------------------------------------------------- #
def _wheels(plane: Aircraft, settings) -> np.ndarray:
    """Contato das três rodas nos eixos da geometria (as mesmas contas do 6-DOF)."""
    c = plane.reference_chord
    tri = settings.gear == "triciclo"
    x1 = settings.main_gear_x if math.isfinite(settings.main_gear_x) else plane.cg_x + (0.15 if tri else -0.20) * c
    if math.isfinite(settings.third_wheel_x):
        x3 = settings.third_wheel_x
    elif tri:
        f = plane.fuselage
        x3 = f.nose_x(plane.wing.position[0]) + 0.05 * f.length if f is not None else plane.cg_x - 0.85 * c
    else:
        ht = plane.horizontal_tail
        x3 = ht.position[0] + ht.sections[0].offset + ht.sections[0].chord if ht is not None else plane.cg_x + 3 * c
    half = 0.5 * (settings.gear_track_m if settings.gear_track_m > 0 else 0.15 * plane.reference_span)
    z = plane.cg_z - settings.gear_height_m
    return np.array([[x1, half, z], [x1, -half, z], [x3, 0.0, z if tri else plane.cg_z - 0.35 * settings.gear_height_m]])


def run_flight_show(context: RunContext, aircraft: Aircraft, profiles_folder=None, base=None,
                    generate_report: bool = True) -> ExtraResult:
    from aircraft.drag_buildup import parasite_for_analysis
    from aircraft.dynamics import analyze_dynamics
    from aircraft.flight_show import (CHAPTERS, FlightShow, FreeFlight, build_chapters, build_show_tables, control_words, figures,
                                      landing_chapter, takeoff_chapter)
    from aircraft.lateral import LateralAnalyzer
    from aircraft.sim6dof import build_tables, simulate
    from aircraft.slipstream import propellers_from_config
    from performance.envelope import PolarCurve

    perf = context.config.performance
    cfg = perf.flight_show
    cfg.validate()
    rep = context.reporter
    plane = copy.deepcopy(aircraft)
    plane.validate()
    out = ExtraResult("voo simulado", aircraft=plane)
    root = _root(context, "voo_simulado")
    out.figure_dir = root / "figuras"
    base = _ensure_base(context, plane, base, profiles_folder, perf.studies3d.sim_payload_kg < 0)
    out.base = base
    if getattr(base, "bank", None) is None:
        raise ValueError("O voo simulado precisa das polares das seções. Rode Polar e estabilidade com a parte "
                         "viscosa ligada.")
    settings, thrust, _pl = sim_settings(context, plane, base)
    rho = settings.density
    vs, vc = _speeds(perf, base.polar, settings.mass_kg, plane.reference_area, rho)
    if cfg.speed_ms > 0:
        vc = float(cfg.speed_ms)
    rep.stage("Derivadas, comandos e efeito solo (VLM)")
    aero = build_tables(plane, base.polar, thrust, settings, perf.analysis3d)
    aero.thrust_z = -(perf.flight.thrust_line_z_m - plane.cg_z)
    slip = copy.deepcopy(perf.slipstream)
    slip.enabled = True

    def props(v: float):
        return propellers_from_config(slip, aircraft=plane, propulsion=perf.propulsion, speed=v, density=rho)

    rep.stage("Asa e comandos até depois do estol")
    tab = build_show_tables(plane, base.bank, perf.analysis3d, aero, parasite_for_analysis(plane, perf),
                            propellers=props if cfg.propwash else None, thrust=thrust, v_stall=vs, v_top=1.5 * vc,
                            progress=lambda d, t, m: rep.progress(d, t, m, "ok"), cancelled=rep.cancelled)
    if rep.cancelled():
        raise PipelineCancelled("cancelado")
    # A eficácia da corrida passa a ser a das polares, não a do escoamento potencial.
    i = tab.i_ref
    for role, key, col in (("pitch", "Cm", tab.cm_de), ("roll", "Cl", tab.croll_da)):
        c = aero.ctl.get(role)
        if c and abs(c[key]) > 1e-9:
            k = float(np.clip(col[i] / c[key], 0.3, 1.2))
            aero.ctl[role] = {n: v * k for n, v in c.items()}
    if cfg.propwash and tab.prop_v.size:
        aero.control_gain = tab.prop_gain
    warnings, modes, sim = [], [], None
    chapters = []
    if cfg.takeoff:
        rep.stage("Decolagem (6-DOF)")
        settings.mode = "decolagem"
        sim = simulate(aero, plane, settings)
        chapters.append(takeoff_chapter(sim, plane))
        warnings += sim.warnings
    rep.stage("Modos de estabilidade")
    try:
        curve = PolarCurve.from_polar(base.polar)
        cl = settings.mass_kg * G / (0.5 * rho * vc * vc * plane.reference_area)
        lat = LateralAnalyzer(plane).evaluate(curve.alpha_at(cl))
        dyn = analyze_dynamics(plane, curve, lat, settings.mass_kg, settings.inertia, vc, rho,
                               tail_wake=getattr(base, "tail_wake", None),
                               thrust_slope=(thrust(vc + 0.5) - thrust(vc - 0.5)))
        modes = dyn.modes
        warnings += dyn.warnings
    except Exception as exc:  # noqa: BLE001
        out.failures.append(("modos", str(exc)))
        logger.exception("modos do voo simulado")
    keys = [k for k in CHAPTERS if k != "decolagem" and (
        cfg.wakes and plane.horizontal_tail is not None if k == "esteiras" else cfg.gust if k == "rajada" else False if k == "pouso" else cfg.stall if k in ("progressao", "estol") else cfg.modes)]
    rep.stage("Voo livre")
    ff = FreeFlight(tab, settings.mass_kg, settings.inertia, rho, cfg.propwash)
    ff.asymmetry = float(cfg.stall_asymmetry_deg)
    ff.gust_case = (float(cfg.gust_up_ms), float(cfg.gust_side_ms), float(cfg.gust_length_s))
    ff.stall_hold, ff.stall_bank = float(cfg.stall_hold_s), float(cfg.stall_bank_deg)
    ff.coordinate = bool(cfg.coordinated_roll)
    air, warn = build_chapters(ff, vc, vs, modes, keys, rep.message, rep.cancelled)
    chapters += air
    if cfg.landing:
        rep.stage("Pouso (6-DOF)")
        settings.mode = "pouso"
        land = simulate(aero, plane, settings)
        chapters.append(landing_chapter(land, plane))
        warnings += [f"Pouso: {w}" for w in land.warnings]
    if rep.cancelled():
        raise PipelineCancelled("cancelado")
    if tab.elevon:
        for c in chapters:
            c.use_elevon()
        warn = [control_words(w, True) for w in warn]
        warnings = [control_words(w, True) for w in warnings]
    if not chapters:
        raise ValueError("Nenhum capítulo pôde ser simulado: a aeronave não tem comandos declarados.")
    show = FlightShow(plane, tab, chapters, settings.mass_kg, tuple(settings.inertia), rho,
                      float(base.polar.neutral_point), vc, vs, settings.vr_factor * vs,
                      wheels=_wheels(plane, settings), modes=list(modes), folder=str(profiles_folder or "") or None,
                      warnings=list(dict.fromkeys(warnings + warn)))
    out.result = show
    out.figures = figures(show, out.figure_dir)
    if generate_report:
        secs = _sections_for(show, [("heading", "Modos", 3), ("table", _fmt_rows([m.to_row() for m in modes]))]
                             + [("image", p, "") for p in out.figures])
        out.outputs["report"] = _report(f"Voo simulado: {plane.name}", f"{settings.mass_kg:.2f} kg",
                                        root / "voo_simulado.html", secs, out.failures)
    rep.stage("Concluído")
    return out

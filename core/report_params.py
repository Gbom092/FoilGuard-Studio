"""Parâmetros que determinam cada etapa do relatório de aerodinâmica.

Lê a configuração (e, quando existem, os campos das abas) e devolve linhas
curtas, usadas no Painel do relatório e na tabela "Condições da análise" de
cada seção do relatório exportado. Sem dependência da interface gráfica.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Leitura segura de valores
# --------------------------------------------------------------------------- #

def _get(obj: Any, path: str, default: Any = None) -> Any:
    for name in path.split("."):
        if obj is None:
            return default
        obj = getattr(obj, name, None)
    return default if obj is None else obj


def _num(v: Any, fmt: str = "{:g}") -> str:
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return "—"


def _on(v: Any) -> str:
    return "sim" if bool(v) else "não"


def _widget(app: Any, tab: str, name: str, default: Any = None) -> Any:
    w = getattr(getattr(app, tab, None), name, None)
    if w is None:
        return default
    try:
        return w.get() if not hasattr(w, "variable") else w.get(default)
    except Exception:  # noqa: BLE001
        return default


def _var(app: Any, tab: str, name: str) -> Optional[bool]:
    v = getattr(getattr(app, tab, None), name, None)
    try:
        return bool(v.get()) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# Parâmetros que determinam cada etapa
# --------------------------------------------------------------------------- #

def _p_selection(app, c) -> List[str]:
    t = c.topsis
    metrics = [f"{k} ({_num(m.weight, '{:.2f}')})" for k, m in (t.metrics or {}).items() if m.enabled]
    out = [f"Re {_num(c.xfoil.reynolds, '{:,.0f}')}, Ncrit {_num(c.xfoil.ncrit)}",
           f"α {_num(c.analysis.alpha_min)}…{_num(c.analysis.alpha_max)}° (passo {_num(c.analysis.alpha_step)})",
           f"configuração {t.configuration}, pesos {t.weighting_method}, normalização {t.normalization}",
           "métricas (peso): " + (", ".join(metrics) or "nenhuma")]
    if t.flight_phases.enabled:
        out.append("fases de voo: " + ", ".join(f"{p.name} Re {p.reynolds:,.0f}" for p in t.flight_phases.phases))
    out.append(f"avaliador {t.evaluator}")
    return out


def _p_optimization(app, c) -> List[str]:
    o = c.optimizer
    g = o.geometry
    m = o.manufacturing
    obj = [f"{'máx' if t.sense.startswith('max') else 'mín'} {t.metric} ({_num(t.weight)})" for t in o.objectives]
    con = [f"{a.metric} {a.operator} {_num(a.value)}" for a in o.aero_constraints]
    out = [f"Re {_num(c.xfoil.reynolds, '{:,.0f}')}, Ncrit {_num(c.xfoil.ncrit)}",
           "objetivos: " + (", ".join(obj) or "padrão da aba"),
           "restrições: " + (", ".join(con) or "nenhuma"),
           f"espessura {_num(100 * g.thickness_min, '{:.1f}')}…{_num(100 * g.thickness_max, '{:.1f}')} %, "
           f"BF máx. {_num(100 * g.te_thickness_max, '{:.2f}')} %",
           f"{o.parameterization.upper()} ordem {o.cst_order}, {o.algorithm}, pop. {o.population_size}, "
           f"{o.max_iterations} gerações"]
    if m.thickness_stations:
        out.append("espessura em estações: " + "; ".join(f"{x:g}: {100 * t:g} %" for x, t in m.thickness_stations))
    if m.te_gap:
        out.append(f"TGAP {_num(100 * m.te_gap)} %")
    if o.multipoint.enabled:
        out.append("multiponto: " + ", ".join(f"{p.name} Re {p.reynolds:,.0f}" for p in o.multipoint.points))
    if o.robust.enabled:
        out.append(f"robusta ({o.robust.mode}, peso {_num(o.robust.weight)})")
    return out


def _p_sensitivity(app, c) -> List[str]:
    k = c.construction
    on = [name for name, sub in (("rugosidade", k.roughness), ("ondulação", k.waviness),
                                 ("bordo de ataque", k.leading_edge), ("BF grosso", k.trailing_gap),
                                 ("espessura", k.thickness), ("arqueamento", k.camber), ("degrau", k.step),
                                 ("posição na corda", k.chordwise)) if sub.enabled]
    out = [_solver(c), "defeitos: " + (", ".join(on) or "nenhum"),
           f"rugosidade k {_num(1e3 * k.roughness.k_min, '{:.2f}')}…{_num(1e3 * k.roughness.k_max, '{:.2f}')} mm"
           if k.roughness.enabled else "",
           f"abaulamento: fator extradorso {_num(k.waviness.upper_surface_factor)}, intradorso "
           f"{_num(k.waviness.lower_surface_factor)}" if k.waviness.enabled else "",
           f"tolerâncias: perda {_num(k.tolerance_loss_percent)} %, estol {_num(k.tolerance_stall_deg)}°, "
           f"clmax {_num(k.tolerance_clmax)}",
           f"Monte Carlo {k.monte_carlo.n_realizations} realizações" if k.monte_carlo.enabled else "",
           f"Re {_num(c.xfoil.reynolds, '{:,.0f}')}"]
    return out


def _p_cfd(app, c) -> List[str]:
    f = c.flow
    tu = _widget(app, "openfoam_tab", "tu", None)
    return [f"Re {_num(_widget(app, 'openfoam_tab', 're', None), '{:,.0f}')}",
            f"α {_num(_widget(app, 'openfoam_tab', 'a0', None))}…{_num(_widget(app, 'openfoam_tab', 'a1', None))}° "
            f"(passo {_num(_widget(app, 'openfoam_tab', 'da', None))})",
            f"modelo {f.openfoam_model}, Tu {_num(tu)} %, {f.openfoam_iterations} iterações",
            f"URANS: {f.openfoam_urans_mode}"]


def _p_geometry(app, c) -> List[str]:
    if getattr(app, "aircraft_tab", None) is None:
        return ["geometria da aeronave da análise (tabelas abaixo)"]
    try:
        from gui.aircraft_info import describe_aircraft
    except ImportError:  # sem Tkinter (interface PySide6)
        try:
            from gui_qt.aircraft_state import describe

            return [describe(app.aircraft_tab.aircraft)]
        except Exception:  # noqa: BLE001
            return ["geometria da aeronave da análise (tabelas abaixo)"]
    return [describe_aircraft(app)]


def _a3(c):
    return c.performance.analysis3d


def _solver(c) -> str:
    solver = getattr(getattr(c, "project", None), "solver", "xfoil")
    return "polares 2D pelo " + ("NeuralFoil" if solver == "neuralfoil" else "XFOIL")


def _p_polar(app, c) -> List[str]:
    a = _a3(c)
    d = c.performance.drag
    return [_solver(c) + f", V {_num(a.velocity_ms)} m/s, {a.n_reynolds} níveis de Re",
            f"α {_num(a.alpha_min)}…{_num(a.alpha_max)}° (passo {_num(a.alpha_step)})",
            f"correção não linear {_on(a.nonlinear_lift)}, pós-estol {a.post_stall}, viscosa {_on(a.viscous)}",
            f"polares com flape/elevon {_on(a.flap_polars)}, trimado por {a.trim_control or '—'}",
            f"parasita: fuselagem {_on(d.include_fuselage)}, build-up por componente {_on(d.enabled)}"
            + (f" ({len(d.items)} itens)" if d.enabled else "")]


def _p_slip(app, c) -> List[str]:
    s = c.performance.slipstream
    return [f"{s.count} hélice(s) em x {_num(s.x_m)}, y {_num(s.y_m)}, z {_num(s.z_m)} m",
            "diâmetro " + (f"{_num(s.diameter_m)} m" if s.diameter_m else "da hélice do modelo") + ", tração "
            + (f"{_num(s.thrust_n)} N" if s.thrust_n else "do modelo de propulsão"),
            f"swirl {_on(s.swirl)} ({s.rotation})"]


def _p_winglet(app, c) -> List[str]:
    w = c.performance.winglet
    return [f"objetivo {w.objective}, famílias {', '.join(w.families)}, arranjos {', '.join(w.layouts)}",
            f"CL de projeto {_num(w.design_cl)}, perfil {w.airfoil}",
            f"altura {_num(w.height_range[0])}…{_num(w.height_range[1])} m, "
            f"ΔCD máx. {_num(100 * w.max_cd_increase)} %"]


def _p_stall(app, c) -> List[str]:
    s = c.performance.stall
    a = _a3(c)
    return [_solver(c), f"trimado {_on(s.trimmed)} ({a.trim_control or 'sem comando de trimagem'})",
            f"V do Re local {_num(s.velocity_ms) if s.velocity_ms else _num(a.velocity_ms)} m/s, "
            f"fator de clmax {_num(s.clmax_factor)}",
            f"progressão não linear {_on(s.nonlinear)}, profundor {_on(s.include_tail)}, "
            f"efeito solo {_on(s.ground_effect)}",
            f"estudo de washout {_on(s.washout_study)} (até {_num(s.washout_max_deg)}°)"]


def _cg(app) -> str:
    tab = getattr(app, "aircraft_tab", None)
    try:
        return _num(tab.cg_x.get(tab.aircraft.cg_x), "{:.3f}")
    except Exception:  # noqa: BLE001
        return "—"


def _p_tail_wake(app, c) -> List[str]:
    a0, a1 = _widget(app, "tail_wake_tab", "a0", None), _widget(app, "tail_wake_tab", "a1", None)
    out = []
    if a0 is not None and a1 is not None:
        out.append(f"α {_num(a0)}…{_num(a1)}°, referência {_num(_widget(app, 'tail_wake_tab', 'aref', None))}°")
    a = _a3(c)
    out.append(f"na análise completa: α {_num(a.alpha_min)}…{_num(a.alpha_max)}°, V {_num(a.velocity_ms)} m/s")
    out.append("posição do profundor e da asa: Geometria")
    return out


def _p_static(app, c) -> List[str]:
    a = _a3(c)
    return [f"CG x {_cg(app)} m", f"margem estática mín. {_num(100 * c.performance.flight.min_static_margin)} %",
            f"comando de trimagem {a.trim_control or '—'}, faixa {_num(a.elevator_min)}…{_num(a.elevator_max)}°",
            f"derivadas laterais {_on(a.lateral_derivatives)}"]


def _p_crosswind(app, c) -> List[str]:
    a = _a3(c)
    return [f"vento de través {_num(c.performance.mission.crosswind_ms)} m/s",
            f"β até {_num(a.beta_max_deg)}° (passo {_num(a.beta_step_deg)})",
            f"CG x {_cg(app)} m"]


def _p_control(app, c) -> List[str]:
    a = _a3(c)
    ac = c.performance.aircraft
    return [f"faixa do comando {_num(a.elevator_min)}…{_num(a.elevator_max)}°",
            f"rotação: arfagem máx. {_num(ac.max_pitch_deg)}°, taxa {_num(ac.pitch_rate_deg_s)}°/s",
            f"CG x {_cg(app)} m, trem principal x {_num(c.performance.flight.main_gear_x_m)} m"]


def _p_dynamics(app, c) -> List[str]:
    f = c.performance.flight
    return [f"raios de giração {', '.join(_num(r) for r in f.gyration_radii)} m",
            f"velocidade de cruzeiro {_num(f.cruise_speed_ms) if f.cruise_speed_ms else 'automática'} m/s",
            f"massa: Peso e balanceamento ({len(f.items)} itens), CG x {_cg(app)} m"]


def _p_takeoff(app, c) -> List[str]:
    m = c.performance.mission
    ac = c.performance.aircraft
    p = c.performance.propulsion
    return [f"pista {_num(m.runway_length_m)} m, obstáculo {_num(m.obstacle_height_m)} m",
            f"altitude {_num(m.altitude_m)} m, ΔT {_num(m.temperature_offset_c)} °C, vento de proa "
            f"{_num(m.headwind_ms)} m/s",
            f"μ rolagem {_num(ac.rolling_friction)}, α no solo {_num(ac.ground_alpha_deg)}°, altura da asa "
            f"{_num(ac.wing_height_m)} m, efeito solo {_on(ac.ground_effect)}",
            f"propulsão {p.model} (tração estática {_num(p.static_thrust_n)} N)",
            f"margem de rotação {_num(m.rotation_margin)}, carga útil máx. {_num(m.max_payload_kg)} kg"]


def _p_cruise(app, c) -> List[str]:
    f = c.performance.flight
    return [f"cruzeiro {_num(f.cruise_speed_ms) if f.cruise_speed_ms else 'automático'} m/s, "
            f"carga útil {_num(f.payload_kg)} kg",
            f"V-n: n {_num(f.n_min)}…{_num(f.n_max)}, rajadas {_num(f.gust_vc_ms)}/{_num(f.gust_vd_ms)} m/s",
            f"teto até {_num(f.ceiling_max_m)} m, subida de serviço {_num(f.service_climb_ms)} m/s",
            "polar 3D: da análise completa"]


#: Etapas ligadas à análise completa quando ``gui.aircraft_info`` (Tkinter) não está disponível.
_LINKED_FALLBACK = (
    ("Margem estática e ponto neutro", None), ("Derivadas látero-direcionais (β)", ("owner", "lateral_on")),
    ("Esteira da asa no profundor (dε/dα)", ("owner", "tail_wake_on")),
    ("Autoridade e trimagem dos comandos", ("owner", "controls_on")),
    ("Carga útil na decolagem", ("owner", "with_payload")), ("Efeito solo na corrida", ("owner", "ground_effect")),
    ("Vento de través", ("owner", "crosswind_on")),
    ("Estrutura: cargas, longarina e massa", ("owner", "structure_enabled")),
    ("Esteira da hélice", ("slipstream_tab", "enabled")),
    ("Arrasto parasita da fuselagem", ("drag_tab", "include_fuselage")),
    ("Arrasto parasita por componente", ("drag_tab", "use_buildup")),
)


def _linked_items(app, owner):
    try:
        from gui.aircraft_info import linked_items
    except ImportError:
        return [dict(label=label, var=var) for label, var in _LINKED_FALLBACK]
    return linked_items(app, owner)


def _p_full(app, c) -> List[str]:
    linked_items = _linked_items

    owner = getattr(app, "aircraft_tab", None)
    on, off = [], []
    for item in linked_items(app, owner):
        if item.get("var") is None:
            on.append(item["label"])
            continue
        tab, name = item["var"]
        obj = owner if tab == "owner" else getattr(app, tab, None)
        v = getattr(obj, name, None)
        try:
            (on if v is not None and v.get() else off).append(item["label"])
        except Exception:  # noqa: BLE001
            continue
    return ["ligadas: " + (", ".join(on) or "—"), "desligadas: " + (", ".join(off) or "nenhuma")]


#: Etapa → (como roda, o que calcula, ligada?, parâmetros).
STEPS: Dict[str, Dict[str, Any]] = {
    "selection_tab": dict(how="própria aba", what="ranking TOPSIS das polares XFOIL", params=_p_selection),
    "optimization_tab": dict(how="própria aba", what="perfil otimizado e comparação com o original",
                             params=_p_optimization),
    "sensitivity_tab": dict(how="própria aba", what="perda de desempenho com defeitos de construção",
                            params=_p_sensitivity),
    "openfoam_tab": dict(how="própria aba", what="polar RANS para validar o XFOIL", params=_p_cfd),
    "geometry_page": dict(how="entrada", what="asa, empenagens, comandos e CG usados por todo o 3D",
                          params=_p_geometry),
    "drag_tab": dict(how="análise completa", what="polar 3D: CL, CD induzido e parasita", params=_p_polar),
    "slipstream_tab": dict(how="análise completa (ou aba)", what="efeito da esteira da hélice na polar",
                           active=lambda app: _var(app, "slipstream_tab", "enabled"), params=_p_slip),
    "winglet_tab": dict(how="própria aba", what="dispositivo de ponta escolhido pelo otimizador",
                        params=_p_winglet),
    "stall_tab": dict(how="própria aba", what="início e progressão do estol na envergadura", params=_p_stall),
    "tail_wake_tab": dict(how="análise completa (ou aba)", what="dε/dα e posição da esteira no profundor",
                          active=lambda app: _var(app, "aircraft_tab", "tail_wake_on"), params=_p_tail_wake),
    "static_page": dict(how="análise completa", what="ponto neutro, margem estática, equilíbrio",
                        params=_p_static),
    "crosswind_page": dict(how="análise completa", what="derivadas em β e derrapagem com vento de través",
                           active=lambda app: _var(app, "aircraft_tab", "lateral_on"), params=_p_crosswind),
    "control_page": dict(how="análise de voo", what="autoridade e trimagem dos comandos, rotação",
                         active=lambda app: _var(app, "aircraft_tab", "controls_on"), params=_p_control),
    "dynamics_page": dict(how="análise de voo", what="modos dinâmicos (MIL-F-8785C)", params=_p_dynamics),
    "takeoff_page": dict(how="análise completa", what="corrida de decolagem e carga útil máxima",
                         active=lambda app: _var(app, "aircraft_tab", "with_payload"), params=_p_takeoff),
    "flight_tab": dict(how="própria aba", what="cruzeiro, subida, teto, V-n e pouso", params=_p_cruise),
    "aircraft_tab": dict(how="tudo de uma vez", what="polar 3D e tudo o que está ligado abaixo",
                         params=_p_full),
}


def collect_config(app: Any):
    try:
        return app.collect_config()
    except Exception:  # noqa: BLE001 - campo inválido numa aba: mostra o que já está na configuração
        return app.app_config


def step_params(app: Any, attr: str, config: Any) -> List[str]:
    info = STEPS.get(attr)
    if info is None:
        return []
    try:
        return [p for p in info["params"](app, config) if p]
    except Exception as exc:  # noqa: BLE001
        return [f"(não foi possível ler: {exc})"]


def step_active(app: Any, attr: str) -> Optional[bool]:
    fn = STEPS.get(attr, {}).get("active")
    return fn(app) if fn else None



"""Situação do projeto: o que passa, o que falha e a página que resolve.

Lê os resultados já calculados das páginas (nada é rodado aqui) e devolve uma
linha por requisito. Independente da interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping

from core.dashboard import BAD, GOOD, NEUTRAL, WARN, margin_status

ORDER = {BAD: 0, WARN: 1, NEUTRAL: 2, GOOD: 3}


@dataclass
class Verdict:
    name: str
    status: str
    text: str
    page: str                       # onde se resolve (ou onde se calcula)
    action: str = "Abrir"


def _num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _c(text: str) -> str:
    import re

    return re.sub(r"(?<=\d)\.(?=\d)", ",", text)


def _same(result: Any, plane: Any) -> bool:
    from pipelines.flight import same_geometry

    other = getattr(result, "aircraft", None)
    return other is None or plane is None or same_geometry(plane, other)


def project_verdict(results: Mapping[str, Any], config: Any, plane: Any) -> List[Verdict]:
    """``results``: último resultado por página (``None`` se ainda não rodou)."""
    out: List[Verdict] = []

    def add(name, status, text, page, action="Abrir"):
        out.append(Verdict(name, status, _c(text), page, action))

    def guard(name: str, page: str, attr: str, build) -> None:
        """Só julga resultado da geometria atual; senão diz o que rodar."""
        r = results.get(attr)
        if r is None:
            add(name, NEUTRAL, "ainda não calculado", page, "Calcular")
        elif not _same(r, plane):
            add(name, NEUTRAL, "calculado com outra geometria: rode de novo", page, "Atualizar")
        else:
            try:
                build(r)
            except Exception:  # noqa: BLE001 - resultado salvo por versão antiga
                add(name, NEUTRAL, "resultado incompleto: rode de novo", page, "Atualizar")

    perf = config.performance
    opt = perf.configuration_optimizer

    def margin(r):
        p = r.polar
        sm = (p.neutral_point - plane.cg_x) / plane.reference_chord
        st, note = margin_status(sm, perf.flight.min_static_margin, float(opt.max_static_margin))
        fix = {BAD: "avance o CG" if sm < 0 else "recue o CG", WARN: "ajuste o CG"}.get(st, "")
        add("Margem estática", st, f"{100 * sm:.1f} %, {note}" + (f": {fix}" if fix else ""), "geometry_page")

    def trim(r):
        pts = [p for p in r.polar.usable() if p.cl > 0.2]
        if not perf.analysis3d.trim_control:
            add("Trimagem até o estol", NEUTRAL, "polar sem comando de trimagem: escolha um em Trimagem", "aircraft_tab")
            return
        bad = [p for p in pts if p.trim_clamped]
        used = max((abs(p.deflection) for p in pts), default=0.0)
        if bad:
            add("Trimagem até o estol", BAD, f"o comando acaba em α = {min(p.alpha for p in bad):.0f}°, antes do estol",
                "control_sizing_tab", "Dimensionar")
        else:
            add("Trimagem até o estol", GOOD, f"equilibra com até {used:.0f}°", "aircraft_tab")

    def onset(r):
        x = _num(r.polar.stall_relative)
        if not math.isfinite(x):
            add("Onde o estol começa", WARN, "não apareceu na faixa de α: aumente α final", "aircraft_tab")
        else:
            ok = x <= opt.max_stall_position
            add("Onde o estol começa", GOOD if ok else WARN,
                f"a {100 * x:.0f} % da semienvergadura" + ("" if ok else ", perto do aileron"),
                "stall_tab" if ok else "stall_fix_tab", "Abrir" if ok else "Corrigir")

    def clmax(r):
        info = getattr(r.polar, "clmax_info", {}) or {}
        likely = info.get("CLmax provável em voo", "")
        if config.analysis.clmax_correction:
            add("CLmax", GOOD, f"{r.polar.cl_max:.2f}, com correção por ensaios ou fator manual", "aircraft_tab")
        else:
            add("CLmax", WARN, f"{r.polar.cl_max:.2f} sem correção" + (f"; provável em voo: {likely}" if likely else "")
                + ". Ligue a Correção do CLmax", "aircraft_tab")

    def takeoff(r):
        pay = getattr(r, "payload", None)
        if pay is None:
            add("Decolagem e carga útil", NEUTRAL, "análise sem carga útil", "takeoff_page", "Calcular")
            return
        kg, run = _num(pay.payload_kg), _num(getattr(getattr(pay, "takeoff", None), "ground_roll_m", None))
        ok = math.isfinite(kg) and kg > 0
        text = f"leva {kg:.2f} kg" if ok else "não decola na pista"
        if math.isfinite(run):
            text += f", corrida de {run:.0f} m em {perf.mission.usable_runway_m:.0f} m de pista"
        add("Decolagem e carga útil", GOOD if ok else BAD, text, "takeoff_page")

    for name, build, page in (("Margem estática", margin, "aircraft_tab"), ("Trimagem até o estol", trim, "aircraft_tab"),
                              ("Onde o estol começa", onset, "aircraft_tab"), ("CLmax", clmax, "aircraft_tab"),
                              ("Decolagem e carga útil", takeoff, "aircraft_tab")):
        guard(name, page, "aircraft_tab", build)

    def rotation(r):
        c = r.control
        if c is None or not c.rotation:
            add("Rotação na decolagem", BAD, "sem profundor ou elevon declarado", "geometry_page")
            return
        worst = min(c.rotation, key=lambda k: k.at_vr)
        ok = worst.at_vr >= c.target_accel
        add("Rotação na decolagem", GOOD if ok else BAD,
            f"{worst.at_vr:.0f} °/s² com CG {worst.name} (mínimo {c.target_accel:.0f})",
            "control_page" if ok else "control_sizing_tab", "Abrir" if ok else "Dimensionar")

    def roll(r):
        rows = getattr(r.control, "roll_rows", None) or []
        if not rows:
            add("Rolamento", BAD, "sem aileron ou elevon declarado", "geometry_page")
            return
        w = max(rows, key=lambda k: k["t30_s"] / max(k["meta_s"], 1e-9))
        ok = w["t30_s"] <= w["meta_s"]
        add("Rolamento", GOOD if ok else BAD, f"30° em {w['t30_s']:.2f} s na {w['condicao']} (máximo {w['meta_s']:.1f} s)",
            "control_page" if ok else "control_sizing_tab", "Abrir" if ok else "Dimensionar")

    def modes(r):
        ms = getattr(r.dynamics, "modes", None) or []
        bad = [m for m in ms if m.ok is False]
        if not ms:
            add("Estabilidade dinâmica", NEUTRAL, "modos não calculados", "dynamics_page")
        elif bad:
            add("Estabilidade dinâmica", WARN if all(m.name.startswith("espiral") for m in bad) else BAD,
                "não atende: " + ", ".join(m.name for m in bad), "dynamics_page")
        else:
            add("Estabilidade dinâmica", GOOD, "todos os modos atendem", "dynamics_page")

    for name, build, page in (("Rotação na decolagem", rotation, "flight_tab"), ("Rolamento", roll, "flight_tab"),
                              ("Estabilidade dinâmica", modes, "flight_tab")):
        guard(name, page, "flight_tab", build)

    def stall_flight(r):
        c = next((k for k in r.result.chapters if k.key == "estol"), None)
        verdict = dict(c.metrics).get("controle no estol", "") if c is not None else ""
        if not verdict:
            add("Controle no estol", NEUTRAL, "o voo simulado não teve o capítulo Estol", "flight_show_tab")
        else:
            bad = "não obedece" in verdict
            add("Controle no estol", BAD if bad else GOOD, verdict, "stall_fix_tab" if bad else "flight_show_tab",
                "Corrigir" if bad else "Abrir")

    guard("Controle no estol", "flight_show_tab", "flight_show_tab", stall_flight)

    def spar(r):
        s = getattr(r, "structure", None)
        if s is None:
            add("Longarina", NEUTRAL, "estrutura desligada na análise", "structure_page")
            return
        m = min(_num(s.spar.bending_margin), _num(s.spar.shear_margin))
        warn = list(s.warnings)
        add("Longarina", BAD if m < 0 else WARN if warn else GOOD,
            f"{s.spar.section.label}, folga de {100 * m:.0f} %" + (f"; {warn[0]}" if warn else ""), "structure_page")

    guard("Longarina", "aircraft_tab", "aircraft_tab", spar)

    def servos(r):
        rows = [(c.name, _num(c.servo_torque_kgfcm)) for c in r.result.controls]
        name, t = max(rows, key=lambda k: k[1])
        have = float(perf.control_sizing.servo_kgfcm)
        if have <= 0:
            add("Servos", WARN, f"{name} pede {t:.1f} kgf·cm; informe o torque do servo em Dimensionar comandos",
                "hinge_tab")
        else:
            add("Servos", GOOD if t <= have else BAD, f"{name} pede {t:.1f} de {have:.1f} kgf·cm", "hinge_tab")

    guard("Servos", "hinge_tab", "hinge_tab", servos)

    def flutter(r):
        f = getattr(r.result, "flutter", None)
        if f is None:
            add("Flutter e divergência", NEUTRAL, "flutter não calculado", "aeroelastic_tab")
            return
        v = min((x for x in (_num(f.flutter_speed), _num(f.divergence_speed)) if math.isfinite(x)), default=math.inf)
        vd = _num(f.reference_speed)
        if not math.isfinite(v):
            add("Flutter e divergência", GOOD, f"não ocorrem até {f.speeds[-1]:.0f} m/s", "aeroelastic_tab")
        else:
            k = v / vd if vd > 0 else math.nan
            add("Flutter e divergência", GOOD if k >= 1.2 else WARN if k >= 1.0 else BAD,
                f"a {v:.0f} m/s, {k:.2f} × VD (mínimo 1,2)", "aeroelastic_tab")

    guard("Flutter e divergência", "aeroelastic_tab", "aeroelastic_tab", flutter)

    log = results.get("flight_log_tab")
    if log is not None:
        r = getattr(log, "result", None)
        worst = max((abs(_num(x)) for x in getattr(r, "errors", {}).values()), default=math.nan)
        if math.isfinite(worst):
            add("Previsão contra voo real", GOOD if worst <= 0.10 else WARN, f"maior diferença de {100 * worst:.0f} %",
                "flight_log_tab")
    return sorted(out, key=lambda v: ORDER[v.status])


def headline(rows: List[Verdict]) -> str:
    n: Dict[str, int] = {s: sum(v.status == s for v in rows) for s in ORDER}
    parts = [f"{n[GOOD]} de {len(rows)} passam"]
    if n[BAD]:
        parts.append(f"{n[BAD]} {'falha' if n[BAD] == 1 else 'falham'}")
    if n[WARN]:
        parts.append(f"{n[WARN]} {'pede' if n[WARN] == 1 else 'pedem'} atenção")
    if n[NEUTRAL]:
        parts.append(f"{n[NEUTRAL]} sem cálculo")
    return " · ".join(parts)

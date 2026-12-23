"""Números-chave do projeto (painel inicial) e comparação entre versões.

Independente da interface: o painel e a página de comparação da interface
PySide6 só desenham o que sai daqui.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

GOOD, WARN, BAD, NEUTRAL = "ok", "atenção", "problema", "—"


@dataclass
class Metric:
    name: str
    value: float
    unit: str = ""
    status: str = NEUTRAL
    note: str = ""
    digits: int = 2

    def text(self) -> str:
        if self.value is None or not math.isfinite(self.value):
            return "—"
        return f"{self.value:.{self.digits}f}".replace(".", ",") + (f" {self.unit}" if self.unit else "")


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def margin_status(sm: float, sm_min: float, sm_max: float) -> Tuple[str, str]:
    if not _finite(sm):
        return NEUTRAL, ""
    if sm < 0:
        return BAD, "instável"
    if sm < sm_min or sm > sm_max + 0.10:
        return (WARN if sm < sm_min else BAD), f"faixa usual {100 * sm_min:.0f} a {100 * sm_max:.0f} %"
    if sm > sm_max:
        return WARN, f"acima de {100 * sm_max:.0f} %: rotação pode ficar difícil"
    return GOOD, f"faixa {100 * sm_min:.0f} a {100 * sm_max:.0f} %"


def geometry_metrics(aircraft: Any, config: Any, static_margin: float = float("nan")) -> List[Metric]:
    """O que dá para saber sem rodar nada (geometria + VLM linear)."""
    out: List[Metric] = []
    if aircraft is None:
        return out
    s = float(getattr(aircraft, "reference_area", float("nan")))
    b = float(getattr(aircraft, "reference_span", float("nan")))
    out.append(Metric("Área de referência", s, "m²", digits=3))
    out.append(Metric("Envergadura", b, "m", digits=3))
    if _finite(s) and s > 0 and _finite(b):
        out.append(Metric("Alongamento", b * b / s, digits=2))
    out.append(Metric("Massa vazia", float(getattr(aircraft, "empty_mass_kg", float("nan"))), "kg", digits=3))
    if _finite(static_margin):
        opt = config.performance.configuration_optimizer
        st, note = margin_status(static_margin, config.performance.flight.min_static_margin,
                                 float(getattr(opt, "max_static_margin", 0.25)))
        out.append(Metric("Margem estática (VLM linear)", 100 * static_margin, "%", st, note, digits=1))
    return out


def analysis_metrics(result: Any, config: Any) -> List[Metric]:
    """Números da última análise completa (página Polar e estabilidade)."""
    out: List[Metric] = []
    if result is None:
        return out
    perf = config.performance
    plane = getattr(result, "aircraft", None)
    polar = getattr(result, "polar", None)
    pay = getattr(result, "payload", None)
    if pay is not None:
        kg = float(getattr(pay, "payload_kg", float("nan")))
        out.append(Metric("Carga útil prevista", kg, "kg", GOOD if _finite(kg) and kg > 0 else BAD,
                          f"limitada por: {getattr(pay, 'limiting', '')}" if getattr(pay, "limiting", "") else "",
                          digits=3))
        mt = float(getattr(pay, "total_mass_kg", float("nan")))
        out.append(Metric("MTOW", mt, "kg", digits=3))
        to = getattr(pay, "takeoff", None)
        runway = float(perf.mission.usable_runway_m)
        if to is not None:
            roll = float(getattr(to, "ground_roll_m", float("nan")))
            cleared = bool(getattr(to, "cleared", True))
            st = NEUTRAL
            if _finite(roll) and runway > 0:
                st = GOOD if cleared and roll <= 0.9 * runway else WARN if cleared and roll <= runway else BAD
            out.append(Metric("Corrida de decolagem", roll, "m", st, f"pista útil {runway:.0f} m", digits=1))
        vs = float(getattr(pay, "stall_speed_ms", float("nan")))
        out.append(Metric("Velocidade de estol", vs, "m/s", digits=2))
    if polar is not None:
        out.append(Metric("CLmax da aeronave", float(getattr(polar, "cl_max", float("nan"))), digits=3))
        try:
            best = polar.best_efficiency()
            if best is not None:
                out.append(Metric("(L/D) máxima", float(best.efficiency), "", digits=1))
        except Exception:  # noqa: BLE001
            pass
        x_np = float(getattr(polar, "neutral_point", float("nan")))
        if plane is not None and _finite(x_np) and getattr(plane, "reference_chord", 0) > 0:
            sm = (x_np - plane.cg_x) / plane.reference_chord
            opt = perf.configuration_optimizer
            st, note = margin_status(sm, perf.flight.min_static_margin, float(getattr(opt, "max_static_margin", 0.25)))
            out.append(Metric("Margem estática", 100 * sm, "%", st, note, digits=1))
    return out


# --------------------------------------------------------------------------- #
# Comparação de versões
# --------------------------------------------------------------------------- #
_SKIP_TOP = {"runtime", "figures", "report"}


def flatten(data: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if not prefix and k in _SKIP_TOP:
                continue
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(data, (list, tuple)):
        if data and all(not isinstance(x, (dict, list, tuple)) for x in data):
            out[prefix] = list(data)
        else:
            for i, v in enumerate(data):
                tag = v.get("name") if isinstance(v, dict) and v.get("name") else str(i)
                out.update(flatten(v, f"{prefix}[{tag}]"))
    else:
        out[prefix] = data
    return out


def _pretty(key: str) -> str:
    return key.replace("project.aircraft.", "aeronave.").replace("performance.", "")


def diff(a: Dict[str, Any], b: Dict[str, Any], numeric_tol: float = 1e-9) -> List[Dict[str, Any]]:
    """Linhas ``parâmetro, A, B, Δ, Δ%`` só do que mudou."""
    fa, fb = flatten(a), flatten(b)
    rows = []

    def tops(f):
        return {k.split(".", 1)[0].split("[", 1)[0] for k in f}

    ta, tb = tops(fa), tops(fb)
    for key in sorted(set(fa) | set(fb)):
        top = key.split(".", 1)[0].split("[", 1)[0]
        if (key not in fa and top not in ta) or (key not in fb and top not in tb):
            continue  # bloco inteiro ausente num dos lados: só não foi preenchido
        va, vb = fa.get(key, "—"), fb.get(key, "—")
        if va == vb:
            continue
        row = {"parâmetro": _pretty(key), "A": va, "B": vb, "Δ": "", "Δ %": ""}
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            d = float(vb) - float(va)
            if abs(d) <= numeric_tol:
                continue
            row["Δ"] = d
            row["Δ %"] = 100 * d / abs(va) if va else float("nan")
        rows.append(row)
    # A geometria e a missão primeiro: são o que mais se compara.
    rows.sort(key=lambda r: (not r["parâmetro"].startswith("aeronave."), r["parâmetro"]))
    return rows


def compare_metrics(ma: List[Metric], mb: List[Metric]) -> List[Dict[str, Any]]:
    da = {m.name: m for m in ma}
    db = {m.name: m for m in mb}
    rows = []
    for name in list(da) + [n for n in db if n not in da]:
        a, b = da.get(name), db.get(name)
        va = a.value if a else float("nan")
        vb = b.value if b else float("nan")
        row = {"grandeza": name + (f" [{(a or b).unit}]" if (a or b).unit else ""),
               "A": a.text().rsplit(" ", 1)[0] if a and (a.unit and a.text() != "—") else (a.text() if a else "—"),
               "B": b.text().rsplit(" ", 1)[0] if b and (b.unit and b.text() != "—") else (b.text() if b else "—"),
               "Δ": f"{vb - va:+.3g}".replace(".", ",") if _finite(va) and _finite(vb) else "—"}
        rows.append(row)
    return rows


def load_version(path: Any, trust_results: bool = True) -> Tuple[Any, Optional[Any]]:
    """``(config, resultado da análise completa ou None)`` de um projeto salvo."""
    from pathlib import Path

    from core.config import load_config

    path = Path(path)
    if path.suffix.lower() == ".fgproj":
        import tempfile

        from core.project_bundle import unpack

        path, _ = unpack(path, Path(tempfile.mkdtemp(prefix="fg_cmp_")))
    config = load_config(path)
    if not config.project.aircraft and config.performance.aircraft_file:
        # Projeto sem a geometria embutida: a do arquivo da aeronave.
        try:
            from aircraft.geometry import Aircraft

            f = Path(config.performance.aircraft_file)
            if not f.is_absolute() and not f.is_file():
                f = path.parent / f
            config.project.aircraft = Aircraft.load(f).to_dict()
        except Exception:  # noqa: BLE001
            pass
    result = None
    if trust_results:
        from core.results_store import load, results_path

        try:
            entry = load(results_path(path)).get("aircraft_tab")
            result = getattr(entry, "result", None)
        except Exception:  # noqa: BLE001
            result = None
    return config, result

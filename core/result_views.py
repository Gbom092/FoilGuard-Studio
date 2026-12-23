"""O que o painel de resultados mostra primeiro: números-chave e a lista curta.

Separado da interface (sem tkinter) para ser testável. Cada aba tem uma
receita; as que não têm caem no genérico, que procura o ``summary()`` do
resultado e pega os primeiros números.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Card = Tuple[str, str]
TopList = Tuple[List[str], List[Tuple[List[str], Any]]]   # colunas, [(valores, chave)]


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _ok(x: Any) -> bool:
    return math.isfinite(_f(x))


def fmt(value: Any, nd: int = 3) -> str:
    """Número curto, com vírgula decimal; texto passa como está."""
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, (int, float)):
        v = float(value)
        if not math.isfinite(v):
            return "—"
        if abs(v) >= 1000 or (v == int(v) and abs(v) < 1e6):
            return f"{v:,.0f}".replace(",", ".")
        return f"{v:.{nd}g}".replace(".", ",")
    text = str(value)
    return text if len(text) <= 28 else text[:27] + "…"


def summary_dict(result: Any) -> Dict[str, Any]:
    """O ``summary()`` do resultado ou do objeto principal dentro dele."""
    for obj in (result, getattr(result, "result", None), getattr(result, "study", None),
                getattr(result, "polar", None)):
        fn = getattr(obj, "summary", None)
        if callable(fn):
            try:
                data = fn()
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, dict) and data:
                return data
    return {}


def _pick(data: Dict[str, Any], wanted: Sequence[Tuple[str, str]], limit: int = 4) -> List[Card]:
    """Entradas de ``data`` cujo nome contém cada trecho pedido, na ordem pedida."""
    out: List[Card] = []
    used = set()
    for fragment, label in wanted:
        for key, value in data.items():
            if key in used or fragment.lower() not in str(key).lower():
                continue
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                continue
            out.append((label or str(key), fmt(value)))
            used.add(key)
            break
        if len(out) >= limit:
            break
    return out


def _generic_cards(data: Dict[str, Any], limit: int = 4) -> List[Card]:
    out: List[Card] = []
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            continue
        out.append((str(key), fmt(value)))
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- #
# Receitas por aba
# --------------------------------------------------------------------------- #

def _selection(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    topsis = getattr(result, "topsis", None)
    if topsis is None:
        return [], None
    rows = list(topsis.ranking())
    if not rows:
        return [], None
    metrics = getattr(result, "metrics", {}) or {}
    first = str(rows[0]["profile"])
    m1 = metrics.get(first, {})
    cards = [("Vencedor", first), ("Nota TOPSIS", fmt(_f(rows[0]["topsis_score"])))]
    if _ok(m1.get("CLmax")):
        cards.append(("CLmax", fmt(_f(m1["CLmax"]))))
    if _ok(m1.get("CL_CDref")):
        cards.append(("L/D op.", fmt(_f(m1["CL_CDref"]))))
    top = []
    for k, row in enumerate(rows[:5], start=1):
        name = str(row["profile"])
        m = metrics.get(name, {})
        top.append(([str(k), name, fmt(_f(row["topsis_score"])), fmt(_f(m.get("CLmax"))),
                     fmt(_f(m.get("CL_CDref")))], name))
    return cards, (["#", "Perfil", "Nota", "CLmax", "L/D op."], top)


def _optimization(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    items = list(getattr(result, "results", []) or [])
    if not items:
        return [], None
    ok = [r for r in items if getattr(r, "succeeded", False)]
    cards = [("Melhoraram", f"{len(ok)} de {len(items)}")]
    best = ok[0] if ok else None
    if best is not None:
        cards.insert(0, ("Melhor", str(best.profile)))
        gains = getattr(best, "gains", {}) or {}
        for key, label in (("CLmax", "ganho CLmax"), ("CL_CDref", "ganho L/D")):
            if _ok(gains.get(key)):
                cards.append((label, f"{_f(gains[key]):+.1f} %".replace(".", ",")))
    top = []
    for r in items[:5]:
        gains = getattr(r, "gains", {}) or {}
        top.append(([str(r.profile), "sim" if getattr(r, "succeeded", False) else "não",
                     _gain(gains.get("CLmax")), _gain(gains.get("CL_CDref")), _gain(gains.get("CDref"))],
                    getattr(r, "output_file", None) or r.profile))
    return cards[:4], (["Perfil", "Melhorou", "CLmax", "L/D", "CD"], top)


def _gain(x: Any) -> str:
    return f"{_f(x):+.1f} %".replace(".", ",") if _ok(x) else "—"


def _mission(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    rows = [r for r in (getattr(result, "results", []) or []) if _ok(getattr(r, "payload_kg", None))]
    if not rows:
        return [], None
    rows.sort(key=lambda r: -_f(r.payload_kg))
    best = rows[0]
    cards = [("Melhor perfil", str(best.profile)), ("Carga útil", f"{fmt(_f(best.payload_kg))} kg")]
    if getattr(best, "limiting", ""):
        cards.append(("Limitado por", str(best.limiting)))
    top = [([str(k), str(r.profile), f"{fmt(_f(r.payload_kg))} kg", str(getattr(r, "limiting", "") or "")],
            str(r.profile)) for k, r in enumerate(rows[:5], start=1)]
    return cards, (["#", "Perfil", "Carga útil", "Limitado por"], top)


def _sensitivity(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    ranking = list(getattr(result, "robust_ranking", []) or [])
    items = list(getattr(result, "results", []) or [])
    cards: List[Card] = []
    if ranking:
        cards.append(("Mais robusto", str(ranking[0].get("profile", ranking[0].get("perfil", "")))))
    if items:
        best = min(items, key=lambda r: _f(r.sensitivity_index) if _ok(r.sensitivity_index) else 1e9)
        if _ok(best.sensitivity_index):
            cards.append(("Menor índice", fmt(_f(best.sensitivity_index))))
    top = []
    for k, row in enumerate(ranking[:5], start=1):
        name = str(row.get("profile", row.get("perfil", "")))
        top.append(([str(k), name] + [fmt(v) for key, v in list(row.items())[1:3]], name))
    cols = ["#", "Perfil"] + ([str(k) for k in list(ranking[0].keys())[1:3]] if ranking else [])
    return cards, ((cols, top) if top else None)


def _aircraft(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    polar = getattr(result, "polar", None)
    if polar is None:
        return [], None
    cards: List[Card] = []
    if _ok(getattr(polar, "cl_max", None)):
        cards.append(("CLmax", fmt(polar.cl_max)))
    if _ok(getattr(polar, "stall_alpha", None)):
        cards.append(("α de estol", f"{fmt(polar.stall_alpha)}°"))
    if _ok(getattr(polar, "static_margin", None)):
        cards.append(("Margem estática", f"{100 * polar.static_margin:.1f} %".replace(".", ",")))
    best = getattr(polar, "best_efficiency", None)
    point = best() if callable(best) else None
    if point is not None and _ok(getattr(point, "efficiency", None)):
        cards.append(("L/D máx", fmt(point.efficiency)))
    payload = getattr(result, "payload", None)
    if len(cards) < 4 and payload is not None and _ok(getattr(payload, "payload_kg", None)):
        cards.append(("Carga útil", f"{fmt(payload.payload_kg)} kg"))
    return cards[:4], None


def winglet_options(result: Any) -> List[Tuple[str, Any]]:
    """``(chave, métricas)`` do melhor formato e do melhor de cada tipo/posição."""
    study = getattr(result, "study", None)
    best = getattr(study, "best", None)
    if best is None:
        return []
    out = [("best", best)]
    try:
        for (family, layout), m in study.best_by_layout().items():
            if m is not best:
                out.append((f"{family}|{layout}", m))
    except Exception:  # noqa: BLE001
        pass
    return out


def winglet_design(result: Any, key: str) -> Any:
    """O formato de uma linha da lista curta do winglet."""
    for k, m in winglet_options(result):
        if k == key:
            return m.design
    return None


def _winglet_name(design: Any, short: bool = False) -> str:
    """``winglet acima e abaixo, 120 mm`` (o rótulo completo fica na tabela de Detalhes)."""
    family = {"winglet": "winglet", "endplate": "endplate"}.get(design.family, design.family)
    layout = {"up": "acima", "down": "abaixo", "both": "acima e abaixo"}.get(design.layout, design.layout)
    if short:
        return f"{family} {layout}"
    return f"{family} {layout}, {1000 * design.height:.0f} mm"


def _winglet(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    study = getattr(result, "study", None)
    options = winglet_options(result)
    if study is None or not options:
        return [], None
    b, w = study.baseline, study.best
    cards: List[Card] = [("Melhor", _winglet_name(w.design, short=True))]
    for label, value in (("ΔCD", 100 * (w.cd / b.cd - 1) if b.cd else float("nan")),
                         ("ΔCL/CD", 100 * (w.ld / b.ld - 1) if b.ld else float("nan"))):
        if _ok(value):
            cards.append((label, f"{value:+.1f} %".replace(".", ",")))
    if _ok(w.cn_beta):
        cards.append(("Cnβ", fmt(w.cn_beta)))
    rows = []
    for key, m in options:
        row = m.to_row(b)
        name = ("★ " if key == "best" else "") + _winglet_name(m.design)
        rows.append(([name, f"{_f(row.get('dCD_%')):+.1f}", f"{_f(row.get('dCL/CD_%')):+.1f}",
                      fmt(m.cn_beta)], key))
    return cards[:4], (["Formato", "ΔCD %", "ΔCL/CD %", "Cnβ"], rows)


RECIPES: Dict[str, Callable[[Any], Tuple[List[Card], Optional[TopList]]]] = {
    "selection_tab": _selection,
    "optimization_tab": _optimization,
    "mission_tab": _mission,
    "sensitivity_tab": _sensitivity,
    "aircraft_tab": _aircraft,
    "winglet_tab": _winglet,
}

#: Para as abas sem receita: que entradas do ``summary()`` viram cartão.
SUMMARY_KEYS: Dict[str, Sequence[Tuple[str, str]]] = {
    "stall_tab": (("início do estol, seção", "Início do estol"), ("CLmax pela seção", "CLmax"),
                  ("região", "Onde começa"), ("margem do aileron (não linear)", "Margem do aileron"),
                  ("margem do aileron (linear)", "Margem do aileron")),
    "drag_tab": (("CD0", "CD0"), ("L/D máx", "L/D máx"), ("e ", "Oswald"), ("CL de L/D", "CL de L/D máx")),
    "slipstream_tab": (("CLmax sem / com", "CLmax sem / com"), ("CL a", "CL sem / com"),
                       ("q na esteira", "q na esteira"), ("tração", "Tração")),
    "winglet_tab": (("melhor", "Melhor"), ("ganho", "Ganho"), ("CDi", "CDi"), ("Cn", "Cnβ")),
    "hinge_tab": (("servo", "Servo"), ("momento", "Momento máx"), ("torque", "Torque")),
    "tail_wake_tab": (("dε/dα", "dε/dα"), ("ε", "ε"), ("q", "q no profundor")),
}


def _flight(result: Any) -> Tuple[List[Card], Optional[TopList]]:
    perf = getattr(result, "performance", None)
    cards: List[Card] = []
    if perf is not None:
        for attr, label, unit in (("stall_speed", "Vs", " m/s"), ("v_max", "Vmax", " m/s"),
                                  ("rc_max", "RC máx", " m/s")):
            v = getattr(perf, attr, None)
            if _ok(v):
                cards.append((label, f"{fmt(v)}{unit}"))
    control = getattr(result, "control", None)
    if control is not None and getattr(control, "rotation", None):
        r = control.rotation[0]
        cards.append((f"θ̈ na rotação ({r.name})", f"{fmt(r.at_vr)} °/s²"))
    return cards[:4], None


RECIPES["flight_tab"] = _flight


def view(tab_attr: str, result: Any) -> Tuple[List[Card], Optional[TopList]]:
    """``(cartões, lista curta)`` do resultado de uma aba. Nunca levanta."""
    try:
        fn = RECIPES.get(tab_attr)
        if fn is not None:
            cards, top = fn(result)
            if cards or top:
                return cards, top
        data = summary_dict(result)
        keys = SUMMARY_KEYS.get(tab_attr)
        cards = _pick(data, keys) if keys else []
        if not cards:
            cards = _generic_cards(data)
        return cards, None
    except Exception:  # noqa: BLE001 - o painel nunca derruba a aba
        return [], None


def failure_count(result: Any) -> int:
    return len(getattr(result, "failures", []) or [])

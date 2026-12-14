"""Resumo em linguagem simples de cada resultado, e os números-chave.

O resumo é o que aparece no topo do painel de resultados ("Vencedor: X, 72 %
de chance de ser o 1º…"); os números-chave vão para o histórico de execuções
e permitem comparar duas execuções lado a lado. Tudo é defensivo: um campo
ausente só some do texto.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

Numbers = Dict[str, float]


def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _ok(x: Any) -> bool:
    return math.isfinite(_f(x))


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}g}".replace(".", ",")


def selection(result: Any) -> Tuple[str, Numbers]:
    topsis = getattr(result, "topsis", None)
    if topsis is None:
        return "Nenhum perfil chegou ao ranking. Veja o log e a lista de falhas.", {}
    rows = list(topsis.ranking())
    if not rows:
        return "Ranking vazio.", {}
    first = str(rows[0]["profile"])
    s1 = _f(rows[0]["topsis_score"])
    nums: Numbers = {"nota TOPSIS do 1º": s1, "perfis no ranking": float(len(rows))}
    parts = [f"Vencedor: {first} (nota {_fmt(s1)})."]
    if len(rows) > 1:
        second = str(rows[1]["profile"])
        s2 = _f(rows[1]["topsis_score"])
        gap = (s1 - s2) / s1 if s1 > 0 else float("nan")
        nums["vantagem sobre o 2º [%]"] = 100 * gap
        if _ok(gap):
            tight = " Diferença pequena: confira o 2º também." if gap < 0.03 else ""
            parts.append(f"O 2º é {second}, {_pct(gap)} abaixo.{tight}")
    unc = getattr(result, "uncertainty", None)
    if unc is not None and getattr(unc, "p_first", None):
        p = unc.p_first.get(first, float("nan"))
        best = max(unc.p_first, key=unc.p_first.get)
        nums["chance do vencedor ser 1º [%]"] = 100 * _f(p)
        if best == first:
            parts.append(f"Com a incerteza dos pesos e do XFOIL, {first} fica em 1º em {_pct(p)} dos sorteios.")
        else:
            parts.append(f"Atenção: com incerteza, {best} é 1º mais vezes ({_pct(unc.p_first[best])}) do que "
                         f"{first} ({_pct(p)}). A escolha entre os dois não é decidida pelos números.")
    ws = getattr(result, "weight_sensitivity", None)
    tau = _f(getattr(ws, "kendall_tau_mean", float("nan")))
    if _ok(tau):
        nums["Kendall-τ dos pesos"] = tau
        word = ("muito estável" if tau >= 0.9 else "estável" if tau >= 0.75 else
                "moderadamente estável" if tau >= 0.55 else "dependente dos pesos")
        parts.append(f"Ranking {word} quando os pesos mudam (τ = {_fmt(tau, 2)}).")
    filtered = getattr(result, "filtered", {}) or {}
    if filtered:
        parts.append(f"{len(filtered)} perfil(is) cortado(s) pelos filtros.")
    failures = getattr(result, "failures", []) or []
    if failures:
        parts.append(f"{len(failures)} perfil(is) falharam (ver log).")
    metrics = (getattr(result, "metrics", {}) or {}).get(first, {})
    for key in ("CLmax", "CL_CDref", "CMref", "payload_kg"):
        if _ok(metrics.get(key)):
            nums[f"{key} do 1º"] = _f(metrics[key])
    return " ".join(parts), nums


def optimization(result: Any) -> Tuple[str, Numbers]:
    items = list(getattr(result, "results", []) or [])
    if not items:
        return "Nenhum perfil otimizado. Veja o log.", {}
    ok = [r for r in items if getattr(r, "succeeded", False)]
    nums: Numbers = {"perfis melhorados": float(len(ok)), "perfis otimizados": float(len(items))}
    topsis = getattr(result, "topsis", None)
    order = [str(r["profile"]) for r in topsis.ranking()] if topsis is not None else []
    order += [r.profile for r in items if r.profile not in order]
    by_name = {r.profile: r for r in items}
    ranked = [by_name[n] for n in order if n in by_name]
    keys = ("CLmax", "CLref", "CDref", "CL_CDref")
    labels = {"CLmax": "CLmax", "CLref": "CL op.", "CDref": "arrasto", "CL_CDref": "L/D"}

    def gains_of(r) -> str:
        bits = []
        for key in keys:
            g = _f((getattr(r, "gains", {}) or {}).get(key))
            if _ok(g) and abs(g) >= 0.5:
                bits.append(f"{labels[key]} {'+' if g >= 0 else ''}{g:.1f} %".replace(".", ","))
        return ", ".join(bits) or "sem ganho relevante"

    if len(items) == 1:
        r = items[0]
        text = (f"{r.profile}: {gains_of(r)}." if getattr(r, "succeeded", False)
                else f"{r.profile} não melhorou ({getattr(r, 'stop_reason', '') or 'ver log'}).")
    else:
        lines = [f"{len(ok)} de {len(items)} perfis melhoraram. Ranking final:"]
        for k, r in enumerate(ranked, start=1):
            mark = "" if getattr(r, "succeeded", False) else " (não melhorou)"
            lines.append(f"{k}º {r.profile}{mark}: {gains_of(r)}")
        text = "\n".join(lines)
    for k, r in enumerate(ranked, start=1):
        for key in keys:
            g = _f((getattr(r, "gains", {}) or {}).get(key))
            if _ok(g):
                nums[f"{k}º {r.profile}: ganho {key} [%]"] = g
    return text, nums


def sensitivity(result: Any) -> Tuple[str, Numbers]:
    ranking = list(getattr(result, "robust_ranking", []) or [])
    items = list(getattr(result, "results", []) or [])
    if not items:
        return "Nenhum perfil analisado. Veja o log.", {}
    parts = []
    nums: Numbers = {}
    if ranking:
        name = str(ranking[0].get("profile", ranking[0].get("perfil", "")))
        parts.append(f"Mais robusto à fabricação: {name}.")
    best = min(items, key=lambda r: _f(r.sensitivity_index) if _ok(r.sensitivity_index) else 1e9)
    if _ok(best.sensitivity_index):
        nums["menor índice de sensibilidade"] = _f(best.sensitivity_index)
    fam = getattr(best, "by_family", {}) or {}
    if fam:
        worst = max(fam, key=lambda k: _f(fam[k]) if _ok(fam[k]) else -1)
        parts.append(f"O defeito que mais pesa nele é {worst}: é onde a fabricação deve caprichar.")
    retried = sum(len(getattr(r, "retried", []) or []) for r in items)
    failed = sum(len(getattr(r, "failed_cases", []) or []) for r in items)
    if failed:
        parts.append(f"{failed} caso(s) não convergiram" + (f" ({retried} refeitos)" if retried else "") + ".")
    return " ".join(parts) or "Análise concluída.", nums


def mission(result: Any) -> Tuple[str, Numbers]:
    rows = [r for r in (getattr(result, "results", []) or []) if _ok(getattr(r, "payload_kg", None))]
    if not rows:
        return "Nenhuma carga útil calculada. Veja o log.", {}
    rows.sort(key=lambda r: -_f(r.payload_kg))
    best = rows[0]
    parts = [f"Maior carga útil: {best.profile}, {_fmt(_f(best.payload_kg))} kg."]
    if getattr(best, "limiting", ""):
        parts.append(f"Quem trava a carga é: {best.limiting}.")
    nums: Numbers = {"carga útil máxima [kg]": _f(best.payload_kg)}
    if len(rows) > 1:
        d = _f(best.payload_kg) - _f(rows[1].payload_kg)
        parts.append(f"{_fmt(d)} kg a mais que o 2º ({rows[1].profile}).")
    return " ".join(parts), nums


def aircraft(result: Any) -> Tuple[str, Numbers]:
    polar = getattr(result, "polar", None)
    if polar is None:
        return "Sem polar 3D. Veja o log.", {}
    parts = []
    nums: Numbers = {}
    clmax = _f(getattr(polar, "cl_max", float("nan")))
    if _ok(clmax):
        nums["CLmax 3D"] = clmax
        parts.append(f"CLmax da aeronave {_fmt(clmax)}")
    sm = _f(getattr(polar, "static_margin", float("nan")))
    if _ok(sm):
        nums["margem estática [%]"] = 100 * sm
        tag = ("instável" if sm < 0 else "pouco estável" if sm < 0.05 else
               "boa" if sm <= 0.2 else "alta (profundor pode faltar)")
        parts.append(f"margem estática {100 * sm:.1f} % ({tag})")
    if _ok(getattr(polar, "stall_relative", None)):
        y = _f(polar.stall_relative)
        nums["início do estol [2y/b]"] = y
        parts.append(f"estol começa em {_pct(y)} da semienvergadura" + (" (perto da ponta: cuidado)" if y > 0.6
                                                                           else ""))
    payload = getattr(result, "payload", None)
    if payload is not None and _ok(getattr(payload, "payload_kg", None)):
        nums["carga útil [kg]"] = _f(payload.payload_kg)
        parts.append(f"carga útil {_fmt(_f(payload.payload_kg))} kg")
    text = ("; ".join(parts) + ".") if parts else "Análise concluída."
    return text[0].upper() + text[1:], nums


SUMMARIZERS = {
    "selection_tab": selection,
    "optimization_tab": optimization,
    "sensitivity_tab": sensitivity,
    "mission_tab": mission,
    "aircraft_tab": aircraft,
}


def summarize(tab_attr: str, result: Any) -> Tuple[str, Numbers]:
    fn = SUMMARIZERS.get(tab_attr)
    if fn is None:
        return generic(result)
    try:
        return fn(result)
    except Exception as exc:  # noqa: BLE001 - resumo nunca derruba a aba
        return f"Concluído (resumo indisponível: {exc}).", {}


def generic(result: Any) -> Tuple[str, Numbers]:
    failures = getattr(result, "failures", []) or []
    outputs = getattr(result, "outputs", {}) or {}
    n = sum(len(v) for v in outputs.values()) if isinstance(outputs, dict) else 0
    text = f"Concluído: {n} arquivo(s) gerado(s)." if n else "Concluído."
    if failures:
        text += f" {len(failures)} falha(s), ver log."
    return text, {}


def diff_numbers(a: Numbers, b: Numbers) -> List[Tuple[str, float, float]]:
    keys = list(dict.fromkeys(list(a) + list(b)))
    return [(k, _f(a.get(k)), _f(b.get(k))) for k in keys]

"""Gráficos da análise de sensibilidade construtiva."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from construction.simulator import ProfileSensitivity
from core.logging_setup import get_logger
from plots.style import apply_style, color, save_figure, truncate

logger = get_logger(__name__)


def plot_robustness_ranking(
    results: Sequence[ProfileSensitivity],
    destination: Path | str,
    stem: str = "ranking_robustez",
) -> Path:
    """Ranking de robustez construtiva (menor índice = mais robusto)."""
    apply_style()
    valid = [r for r in results if np.isfinite(r.sensitivity_index)]
    valid.sort(key=lambda r: r.sensitivity_index)

    if not valid:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "nenhum índice calculado", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{stem}.png")

    names = [r.profile for r in valid][::-1]
    values = [r.sensitivity_index for r in valid][::-1]
    errors = [r.sensitivity_std for r in valid][::-1]
    has_uncertainty = any(e > 0 for e in errors)

    height = max(3.0, 0.36 * len(names) + 1.4)
    figure, axis = plt.subplots(figsize=(7.6, height))
    # Gradiente: verde (robusto) a vermelho (sensível).
    normalized = np.array(values) / max(values) if max(values) > 0 else np.zeros(len(values))
    colors = plt.cm.RdYlGn_r(normalized)
    axis.barh(
        range(len(names)), values, color=colors,
        xerr=errors if has_uncertainty else None,
        error_kw={"ecolor": "#444444", "capsize": 3, "lw": 1.0},
    )
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(truncate(names, 24))
    axis.set_xlabel("Índice de sensibilidade construtiva")
    title = "Ranking de robustez construtiva\n(menor sensibilidade = maior robustez)"
    if has_uncertainty:
        title += "\nbarras = variabilidade entre realizações de fabricação"
    axis.set_title(title)
    for i, (value, error) in enumerate(zip(values, errors)):
        label = f"{value:.3f}" + (f" ± {error:.3f}" if error > 0 else "")
        axis.text(value + error + max(values) * 0.02, i, label, va="center", fontsize=8)
    axis.set_xlim(0, (max(values) + max(errors or [0])) * 1.30)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_degradation_by_defect(
    result: ProfileSensitivity,
    destination: Path | str,
    stem: Optional[str] = None,
    metrics: Sequence[str] = ("CLmax", "CLref", "CDref", "CL_CDref", "alpha_stall"),
) -> Path:
    """Variação percentual de cada métrica por caso de defeito, para um perfil."""
    apply_style()
    name = stem or f"{result.profile}_degradacao"
    cases = [o for o in result.outcomes if o.ok and o.case.family != "baseline"]

    if not cases:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "nenhum caso convergiu", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{name}.png")

    labels = [o.case.label for o in cases]
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(metrics))

    figure, axis = plt.subplots(figsize=(max(7.5, 1.15 * len(labels) + 2), 4.8))
    for j, metric in enumerate(metrics):
        values = [float(o.percent.get(metric, np.nan)) for o in cases]
        axis.bar(x + j * width, values, width=width, label=metric, color=color(j))

    axis.axhline(0.0, color="#333333", linewidth=0.9)
    axis.set_xticks(x + width * (len(metrics) - 1) / 2)
    axis.set_xticklabels(truncate(labels, 18), rotation=25, ha="right")
    axis.set_ylabel("Variação [%] (negativo = piora)")
    axis.set_title(f"{result.profile}: efeito dos defeitos construtivos")
    axis.legend(ncol=min(len(metrics), 5), loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{name}.png")


def plot_defect_comparison(
    results: Sequence[ProfileSensitivity],
    destination: Path | str,
    stem: str = "comparacao_defeitos",
) -> Path:
    """Índice parcial por família de defeito, comparando todos os perfis.

    Responde à pergunta de projeto mais útil do módulo: *qual defeito de
    fabricação custa mais caro em cada perfil?*
    """
    apply_style()
    valid = [r for r in results if r.by_family]
    if not valid:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "sem dados por família de defeito", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{stem}.png")

    families = sorted({f for r in valid for f in r.by_family})
    names = [r.profile for r in valid]
    x = np.arange(len(names))
    width = 0.8 / max(1, len(families))

    figure, axis = plt.subplots(figsize=(max(7.0, 1.2 * len(names) + 2), 4.6))
    for j, family in enumerate(families):
        values = [float(r.by_family.get(family, np.nan)) for r in valid]
        axis.bar(x + j * width, values, width=width, label=family, color=color(j))

    axis.set_xticks(x + width * (len(families) - 1) / 2)
    axis.set_xticklabels(truncate(names, 16), rotation=20, ha="right")
    axis.set_ylabel("Índice de sensibilidade parcial")
    axis.set_title("Sensibilidade por família de defeito")
    axis.legend(loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_absolute_vs_robustness(
    results: Sequence[ProfileSensitivity],
    destination: Path | str,
    stem: str = "desempenho_vs_robustez",
    metric: str = "CL_CDref",
) -> Path:
    """Desempenho absoluto × robustez construtiva.

    O gráfico mais importante do módulo: separa explicitamente as duas
    dimensões da decisão. O quadrante superior direito reúne os perfis que são
    simultaneamente bons e pouco sensíveis à qualidade de fabricação.
    """
    apply_style()
    valid = [
        r for r in results
        if np.isfinite(r.sensitivity_index)
        and np.isfinite(r.baseline_metrics.get(metric, np.nan))
    ]
    if not valid:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "dados insuficientes", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{stem}.png")

    performance = np.array([r.baseline_metrics[metric] for r in valid])
    robustness = np.array([r.robustness for r in valid])

    figure, axis = plt.subplots(figsize=(7.0, 5.4))
    axis.scatter(performance, robustness, s=60, color=color(0), alpha=0.85, zorder=3)
    for r, px, py in zip(valid, performance, robustness):
        axis.annotate(
            r.profile[:16], (px, py), textcoords="offset points",
            xytext=(6, 4), fontsize=8,
        )

    axis.axvline(float(np.median(performance)), color="#AAAAAA", linestyle="--", linewidth=0.9)
    axis.axhline(float(np.median(robustness)), color="#AAAAAA", linestyle="--", linewidth=0.9)
    axis.set_xlabel(f"Desempenho absoluto — {metric}")
    axis.set_ylabel("Robustez construtiva  1/(1+S)")
    axis.set_title("Desempenho absoluto × robustez construtiva")
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_index_with_uncertainty(
    results: Sequence[ProfileSensitivity],
    destination: Path | str,
    stem: str = "indice_com_incerteza",
) -> Optional[Path]:
    """Índice de sensibilidade com a incerteza de fabricação sobreposta.

    Responde a pergunta que o ranking sozinho não responde: *a diferença entre
    estes perfis é maior que a variabilidade da minha própria construção?*
    Perfis cujas faixas se sobrepõem não são distinguíveis por este critério —
    escolher entre eles pela terceira casa decimal é ilusão de precisão.

    Retorna ``None`` quando não há realizações de Monte Carlo (sem incerteza
    estimada, o gráfico não tem o que mostrar).
    """
    apply_style()
    valid = [
        r for r in results
        if np.isfinite(r.sensitivity_index) and r.sensitivity_std > 0
    ]
    if len(valid) < 2:
        return None

    valid.sort(key=lambda r: r.sensitivity_index)
    names = [r.profile for r in valid]
    values = np.array([r.sensitivity_index for r in valid])
    errors = np.array([r.sensitivity_std for r in valid])

    figure, axis = plt.subplots(figsize=(max(6.5, 1.1 * len(names) + 2), 4.6))
    x = np.arange(len(names))

    axis.errorbar(
        x, values, yerr=errors, fmt="o", markersize=7, color=color(0),
        capsize=5, lw=1.5, label="índice ± variabilidade construtiva",
    )

    # Sombreia a faixa do líder: quem cai dentro dela é indistinguível dele.
    lower, upper = values[0] - errors[0], values[0] + errors[0]
    axis.axhspan(lower, upper, color=color(2), alpha=0.15,
                 label=f"faixa de '{names[0][:18]}'")

    for i, (v, e) in enumerate(zip(values, errors)):
        if i > 0 and v - e <= upper:
            axis.annotate(
                "indistinguível", (i, v), textcoords="offset points",
                xytext=(0, 16), ha="center", fontsize=7, color="#B8860B",
            )

    axis.set_xticks(x)
    axis.set_xticklabels(truncate(names, 16), rotation=25, ha="right")
    axis.set_ylabel("Índice de sensibilidade")
    axis.set_title("O ranking sobrevive à variabilidade de fabricação?")
    axis.legend(loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_defect_geometries(
    result: ProfileSensitivity,
    destination: Path | str,
    stem: Optional[str] = None,
    amplify: float = 5.0,
) -> Path:
    """Geometria ideal × geometrias deformadas, com a diferença ampliada."""
    apply_style()
    name = stem or f"{result.profile}_geometrias_defeito"
    cases = [o.case for o in result.outcomes]
    baseline = next((c for c in cases if c.family == "baseline"), None)
    others = [c for c in cases if c.family != "baseline"]

    if baseline is None or not others:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "sem geometrias para comparar", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{name}.png")

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.0, 6.0), gridspec_kw={"height_ratios": [1.6, 1.0]}
    )

    top.plot(baseline.airfoil.x, baseline.airfoil.y, color="#000000",
             linewidth=1.8, label="ideal", zorder=4)
    xs, t_ref, camber_ref = baseline.airfoil.thickness_distribution(200)

    for i, case in enumerate(others[:6]):
        top.plot(
            case.airfoil.x, case.airfoil.y, color=color(i),
            linewidth=1.0, alpha=0.85, label=case.label,
        )
        _, t_mod, camber_mod = case.airfoil.thickness_distribution(200)
        delta = (camber_mod + t_mod / 2) - (camber_ref + t_ref / 2)
        bottom.plot(xs, delta * amplify, color=color(i), label=case.label)

    top.set_aspect("equal", adjustable="datalim")
    top.set_ylabel("y/c")
    top.set_title(f"{result.profile}: geometria ideal × deformada")
    top.legend(loc="best", fontsize=8, ncol=2)

    bottom.axhline(0.0, color="#888888", linewidth=0.8)
    bottom.set_xlabel("x/c")
    bottom.set_ylabel(rf"$\Delta y/c$ do extradorso (×{amplify:g})")
    bottom.legend(loc="best", fontsize=7, ncol=3)

    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{name}.png")


# --------------------------------------------------------------------------- #
# Mapa das imperfeições, resposta à intensidade e mapa de calor
# --------------------------------------------------------------------------- #

#: Pares de métricas do mapa das imperfeições.
MAP_PAIRS = (("CLmax", "CDref"), ("CLref", "CL_CDref"), ("alpha_stall", "CMref"))

#: Métricas das curvas de resposta e do mapa de calor.
RESPONSE_METRICS = ("CLmax", "CLref", "CDref", "CL_CDref", "alpha_stall", "CMref")

METRIC_LABELS = {
    "CLmax": "CLmax", "CLref": "CLref", "CDref": "CDref", "CL_CDref": "CL/CDref",
    "alpha_stall": "α estol", "CMref": "CMref", "CDmin": "CDmin",
}

_FAMILY_ORDER = ("roughness", "waviness", "leading_edge", "trailing_gap")
_FAMILY_SHORT = {
    "roughness": "rugosidade", "waviness": "ondulação", "leading_edge": "bordo de ataque",
    "trailing_gap": "folga no bordo de fuga", "combined": "todos combinados",
}


def _family_color(family: str) -> str:
    if family == "combined":
        return "#000000"
    order = list(_FAMILY_ORDER)
    return color(order.index(family) if family in order else len(order))


def _case_name(p) -> str:
    fam = _FAMILY_SHORT.get(p["family"], p["family"])
    if np.isfinite(p.get("intensity", np.nan)):
        return f"{fam} {100 * p['intensity']:.2g}%c"
    return fam


def _case_points(result: ProfileSensitivity, metrics: Sequence[str]):
    """Um ponto por caso (média das realizações), com a intensidade."""
    from construction.simulator import defect_intensity

    groups: Dict[str, list] = {}
    for o in result.outcomes:
        if o.ok and o.case.family != "baseline":
            groups.setdefault(o.case.base_label or o.case.label, []).append(o)
    points = []
    for label, outs in groups.items():
        values = {}
        spread = {}
        for m in metrics:
            v = np.array([o.percent.get(m, np.nan) for o in outs], float)
            v = v[np.isfinite(v)]
            values[m] = float(v.mean()) if v.size else np.nan
            spread[m] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        points.append({
            "label": label, "family": outs[0].case.family,
            "intensity": defect_intensity(outs[0].case), "values": values, "spread": spread,
        })
    return points


def build_sensitivity_map(result: ProfileSensitivity, pairs=MAP_PAIRS):
    """Figura do mapa das imperfeições (sem salvar)."""
    apply_style()
    metrics = sorted({m for p in pairs for m in p})
    points = _case_points(result, metrics)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.4 * len(pairs), 5.2))
    axes = np.atleast_1d(axes)
    if not points:
        for ax in axes:
            ax.text(0.5, 0.5, "nenhum caso de defeito convergiu", ha="center", va="center",
                    transform=ax.transAxes)
        return fig

    # Intensidade relativa dentro da família (tamanho do marcador).
    by_family: Dict[str, list] = {}
    for p in points:
        by_family.setdefault(p["family"], []).append(p)
    for fam, ps in by_family.items():
        top = max((q["intensity"] for q in ps if np.isfinite(q["intensity"])), default=np.nan)
        for q in ps:
            rel = q["intensity"] / top if np.isfinite(q["intensity"]) and top > 0 else 1.0
            q["size"] = 40 + 200 * rel

    for ax, (mx, my) in zip(axes, pairs):
        pts = [p for p in points if np.isfinite(p["values"][mx]) and np.isfinite(p["values"][my])]
        if not pts:
            ax.text(0.5, 0.5, f"sem {mx}/{my}", ha="center", va="center", transform=ax.transAxes)
            continue
        X = np.array([p["values"][mx] for p in pts])
        Y = np.array([p["values"][my] for p in pts])
        lo = (min(X.min(), 0.0), min(Y.min(), 0.0))
        span = np.array([max(max(X.max(), 0.0) - lo[0], 1e-9), max(max(Y.max(), 0.0) - lo[1], 1e-9)])

        # Trajetória de cada família: do ideal ao defeito mais intenso.
        for fam, ps in by_family.items():
            if fam == "combined":
                continue
            ps = sorted([q for q in ps if q in pts], key=lambda q: q["intensity"])
            if not ps:
                continue
            xs = [0.0] + [q["values"][mx] for q in ps]
            ys = [0.0] + [q["values"][my] for q in ps]
            ax.plot(xs, ys, color=_family_color(fam), lw=1.0, alpha=0.55, zorder=1)

        for fam in list(_FAMILY_ORDER) + ["combined"]:
            ps = [q for q in by_family.get(fam, []) if q in pts]
            if not ps:
                continue
            ax.scatter([q["values"][mx] for q in ps], [q["values"][my] for q in ps],
                       s=[q["size"] for q in ps], color=_family_color(fam),
                       marker="X" if fam == "combined" else "o", edgecolor="white", lw=0.8,
                       zorder=3, label=_FAMILY_SHORT.get(fam, fam))
            for q in ps:
                sx, sy = q["spread"][mx], q["spread"][my]
                if sx > 0 or sy > 0:
                    ax.errorbar(q["values"][mx], q["values"][my], xerr=sx, yerr=sy,
                                color=_family_color(fam), lw=0.8, alpha=0.6, zorder=2)
            strongest = max(ps, key=lambda q: q["intensity"] if np.isfinite(q["intensity"]) else 0)
            if fam != "combined" and np.isfinite(strongest["intensity"]):
                ax.annotate(f"{100 * strongest['intensity']:.2g}%c",
                            (strongest["values"][mx], strongest["values"][my]),
                            xytext=(5, 5), textcoords="offset points", fontsize=7,
                            color=_family_color(fam))

        ax.plot([0.0], [0.0], marker="+", ms=12, mew=1.5, color="#333333", zorder=5)
        ax.annotate("sem defeito", (0.0, 0.0), xytext=(5, 4), textcoords="offset points",
                    fontsize=7, color="#333333")
        ax.set_title(f"{METRIC_LABELS.get(mx, mx)} × {METRIC_LABELS.get(my, my)}", fontsize=10)

        pad_x = 0.10 * span[0] + 0.2
        pad_y = 0.10 * span[1] + 0.2
        ax.set_xlim(lo[0] - pad_x, max(X.max(), 0.0) + pad_x + 0.06 * span[0])
        ax.set_ylim(lo[1] - pad_y, max(Y.max(), 0.0) + pad_y + 0.06 * span[1])
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xlabel(f"Δ {METRIC_LABELS.get(mx, mx)} [%]   (← piora)")
        ax.set_ylabel(f"Δ {METRIC_LABELS.get(my, my)} [%]   (← piora)")
    axes[0].legend(fontsize=7, loc="upper left", title="defeito (tamanho = intensidade)",
                   title_fontsize=7)
    fig.suptitle(f"{result.profile}: mapa das imperfeições, efeito de cada uma em relação ao perfil sem defeito  "
                 "(variações orientadas: negativo = piora; em CD, negativo = arrasto maior)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def plot_sensitivity_map(result: ProfileSensitivity, destination: Path | str,
                         stem: Optional[str] = None) -> Path:
    """Mapa das imperfeições: efeito de cada caso de defeito de um perfil."""
    fig = build_sensitivity_map(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_mapa'}.png")


def build_dose_response(result: ProfileSensitivity, metrics=RESPONSE_METRICS,
                        allowed_loss: float = 2.0):
    """Figura da variação das métricas em função da intensidade de cada defeito."""
    from construction.simulator import FAMILY_LABELS, family_response

    apply_style()
    data = family_response(result, metrics)
    fams = [f for f in _FAMILY_ORDER if f in data]
    n = max(len(fams), 1)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    if not fams:
        axes[0, 0].text(0.5, 0.5, "sem casos de defeito", ha="center", va="center",
                        transform=axes[0, 0].transAxes)
        return fig
    markers = ("o", "s", "^", "D", "v", "P")
    for ax, fam in zip(axes.ravel(), fams):
        d = data[fam]
        x = 100 * d["intensity"]
        for j, m in enumerate(metrics):
            y = d[m]
            if not np.any(np.isfinite(y[1:])):
                continue
            ax.errorbar(x, y, yerr=d[f"{m}_std"], color=color(j), marker=markers[j % len(markers)],
                        ms=5, lw=1.5, capsize=2, label=METRIC_LABELS.get(m, m))
        ax.axhline(0, color="#999999", lw=0.7)
        ax.axhline(-allowed_loss, color="#555555", lw=0.9, ls=":")
        ax.text(x[-1], -allowed_loss, f" -{allowed_loss:g}%", va="bottom", ha="right", fontsize=7,
                color="#555555")
        ax.set_title(FAMILY_LABELS.get(fam, fam), fontsize=10)
        ax.set_xlabel("intensidade do defeito [% da corda]")
        ax.set_ylabel("variação orientada [%]")
    axes.ravel()[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{result.profile}: quanto cada métrica piora conforme o defeito aumenta  "
                 f"(negativo = piora; em CD, arrasto maior; pontilhado = perda de {allowed_loss:g}%)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def plot_dose_response(result: ProfileSensitivity, destination: Path | str,
                       stem: Optional[str] = None, allowed_loss: float = 2.0) -> Path:
    fig = build_dose_response(result, allowed_loss=allowed_loss)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_resposta'}.png")


def build_defect_heatmap(result: ProfileSensitivity, metrics=RESPONSE_METRICS):
    """Mapa de calor defeito × métrica: variação no nível mais severo da família."""
    apply_style()
    points = _case_points(result, metrics)
    fams = [f for f in list(_FAMILY_ORDER) + ["combined"] if any(p["family"] == f for p in points)]
    M = np.full((len(fams), len(metrics)), np.nan)
    for i, fam in enumerate(fams):
        ps = [p for p in points if p["family"] == fam]
        strongest = max(ps, key=lambda q: q["intensity"] if np.isfinite(q["intensity"]) else 0)
        for j, m in enumerate(metrics):
            M[i, j] = strongest["values"][m]
    fig, ax = plt.subplots(figsize=(1.25 * len(metrics) + 3.2, 0.62 * max(len(fams), 1) + 1.8))
    if not fams:
        ax.text(0.5, 0.5, "sem casos de defeito", ha="center", va="center", transform=ax.transAxes)
        return fig
    lim = max(np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0, 0.5)
    im = ax.imshow(M, cmap="PuOr", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics])
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([_FAMILY_SHORT.get(f, f) for f in fams])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="variação orientada [%]\n(negativo = piora; em CD, arrasto maior)",
                 shrink=0.85)
    ax.set_title(f"{result.profile}: variação no nível mais severo de cada defeito", fontsize=10)
    fig.tight_layout()
    return fig


def plot_defect_heatmap(result: ProfileSensitivity, destination: Path | str,
                        stem: Optional[str] = None) -> Path:
    fig = build_defect_heatmap(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_mapa_calor'}.png")


def build_stall_figure(result: ProfileSensitivity, stall_tol_deg: float = 1.0,
                       clmax_tol: float = 0.05):
    """Estol: curvas CL-α, antecipação do estol e perda de CLmax por defeito."""
    from construction.simulator import FAMILY_LABELS, defect_intensity, family_response

    apply_style()
    base = result.baseline_metrics
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    ax_curve, ax_map, ax_da, ax_dcl = axes.ravel()

    # (a) curvas CL-α: ideal × nível mais forte de cada família ----------------- #
    baseline = next((o for o in result.outcomes if o.case.family == "baseline" and o.ok), None)

    def draw(o, col, ls, lw, label):
        a, cl = np.asarray(o.polar.alpha, float), np.asarray(o.polar.cl, float)
        if a.size < 2:
            return
        order = np.argsort(a)
        ax_curve.plot(a[order], cl[order], color=col, ls=ls, lw=lw, label=label)
        st = o.metrics.get("alpha_stall", np.nan)
        if np.isfinite(st):
            ax_curve.plot([st], [np.interp(st, a[order], cl[order])], marker="v", color=col, ms=8,
                          mec="white")
        am, cm = o.metrics.get("alpha_CLmax", np.nan), o.metrics.get("CLmax", np.nan)
        if np.isfinite(am) and np.isfinite(cm):
            ax_curve.plot([am], [cm], marker="^", color=col, ms=8, mec="white")

    if baseline is not None:
        draw(baseline, "#333333", "-", 2.4, "sem defeito")
    strongest: Dict[str, object] = {}
    for o in result.outcomes:
        if not o.ok or o.case.family == "baseline" or o.case.realization:
            continue
        fam = o.case.family
        x = defect_intensity(o.case)
        cur = strongest.get(fam)
        if cur is None or (np.isfinite(x) and x > defect_intensity(cur.case)):
            strongest[fam] = o
    for fam in list(_FAMILY_ORDER) + ["combined"]:
        o = strongest.get(fam)
        if o is not None:
            x = defect_intensity(o.case)
            lab = _FAMILY_SHORT.get(fam, fam) + (f" {100 * x:.2g}%c" if np.isfinite(x) else "")
            draw(o, _family_color(fam), "--" if fam != "combined" else ":", 1.6, lab)
    ax_curve.set_xlabel("α [°]")
    ax_curve.set_ylabel("CL")
    ax_curve.set_title("CL × α: ideal e nível mais forte de cada defeito\n"
                       "(▼ início do estol, ▲ CLmax)", fontsize=10)
    ax_curve.legend(fontsize=7, loc="lower right")
    if np.isfinite(base.get("CLmax", np.nan)):
        top = base["CLmax"]
        ax_curve.set_ylim(top * 0.45, top * 1.12)
        st = base.get("alpha_stall", np.nan)
        if np.isfinite(st):
            ax_curve.set_xlim(st - 10, st + 7)

    # (b) mapa Δα_estol × ΔCLmax ---------------------------------------------- #
    pts = _case_points(result, ["alpha_stall", "CLmax"])
    groups: Dict[str, list] = {}
    for o in result.outcomes:
        if o.ok and o.case.family != "baseline":
            groups.setdefault(o.case.base_label or o.case.label, []).append(o)
    for p in pts:
        outs = groups.get(p["label"], [])
        for m in ("alpha_stall", "CLmax"):
            v = np.array([o.deltas.get(m, np.nan) for o in outs], float)
            v = v[np.isfinite(v)]
            p[f"d_{m}"] = float(v.mean()) if v.size else np.nan
    ok = [p for p in pts if np.isfinite(p["d_alpha_stall"]) and np.isfinite(p["d_CLmax"])]
    if ok:
        by_fam: Dict[str, list] = {}
        for p in ok:
            by_fam.setdefault(p["family"], []).append(p)
        for fam in list(_FAMILY_ORDER) + ["combined"]:
            ps = sorted(by_fam.get(fam, []), key=lambda q: q["intensity"] if np.isfinite(q["intensity"]) else 9)
            if not ps:
                continue
            col = _family_color(fam)
            if fam != "combined":
                ax_map.plot([0] + [q["d_alpha_stall"] for q in ps], [0] + [q["d_CLmax"] for q in ps],
                            color=col, lw=1.0, alpha=0.55)
            top = max((q["intensity"] for q in ps if np.isfinite(q["intensity"])), default=np.nan)
            sizes = [40 + 200 * (q["intensity"] / top if np.isfinite(q["intensity"]) and top > 0 else 1)
                     for q in ps]
            ax_map.scatter([q["d_alpha_stall"] for q in ps], [q["d_CLmax"] for q in ps], s=sizes,
                           color=col, marker="X" if fam == "combined" else "o", edgecolor="white",
                           zorder=3, label=_FAMILY_SHORT.get(fam, fam))
        ax_map.plot([0], [0], marker="+", ms=12, mew=1.5, color="#333333", zorder=5)
        ax_map.annotate("sem defeito", (0, 0), xytext=(5, 4), textcoords="offset points", fontsize=7)
        ax_map.axvspan(-stall_tol_deg, 0, color="#009E73", alpha=0.06)
        ax_map.axhspan(-clmax_tol, 0, color="#009E73", alpha=0.06)
        ax_map.text(-stall_tol_deg, -clmax_tol, f" dentro das tolerâncias\n ({stall_tol_deg:g}° e {clmax_tol:g})",
                    fontsize=7, color="#006B4F", va="top")
        xs_all = [p["d_alpha_stall"] for p in ok]
        ys_all = [p["d_CLmax"] for p in ok]
        sx = max(-min(xs_all + [0]), 0.2)
        sy = max(-min(ys_all + [0]), 0.02)
        ax_map.set_xlim(min(xs_all + [0]) - 0.12 * sx, max(xs_all + [0]) + 0.18 * sx)
        ax_map.set_ylim(min(ys_all + [0]) - 0.12 * sy, max(ys_all + [0]) + 0.12 * sy)
        ax_map.set_title("antecipação do estol × perda de CLmax (tamanho = intensidade)", fontsize=9)
        ax_map.legend(fontsize=7, loc="lower right")
    ax_map.axhline(0, color="#999999", lw=0.6)
    ax_map.axvline(0, color="#999999", lw=0.6)
    ax_map.set_xlabel("Δα de estol [°]   (negativo = estol antecipado)")
    ax_map.set_ylabel("ΔCLmax   (negativo = perda)")

    # (c) e (d) resposta à intensidade, em valores absolutos ------------------- #
    data = family_response(result, ["alpha_stall", "CLmax"], absolute=True)
    for ax, m, tol, ylab in ((ax_da, "alpha_stall", stall_tol_deg, "Δα de estol [°]"),
                             (ax_dcl, "CLmax", clmax_tol, "ΔCLmax")):
        for fam in _FAMILY_ORDER:
            if fam not in data:
                continue
            d = data[fam]
            ax.errorbar(100 * d["intensity"], d[m], yerr=d[f"{m}_std"], color=_family_color(fam),
                        marker="o", ms=5, capsize=2, label=FAMILY_LABELS.get(fam, fam).split(" (")[0])
        ax.axhline(0, color="#999999", lw=0.7)
        ax.axhline(-tol, color="#555555", lw=0.9, ls=":")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(left=0)
        ax.set_xlabel("intensidade do defeito [% da corda] (escala log)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    ax_da.set_title(f"antecipação do estol (pontilhado: {stall_tol_deg:g}°)", fontsize=10)
    ax_dcl.set_title(f"perda de CLmax (pontilhado: {clmax_tol:g})", fontsize=10)
    fig.suptitle(f"{result.profile}: estol antecipado e CL perdido pelos defeitos "
                 f"(ideal: α estol {base.get('alpha_stall', np.nan):.1f}°, CLmax {base.get('CLmax', np.nan):.3f})",
                 fontsize=11)
    fig.tight_layout()
    return fig


def plot_stall_effects(result: ProfileSensitivity, destination: Path | str,
                       stem: Optional[str] = None, stall_tol_deg: float = 1.0,
                       clmax_tol: float = 0.05) -> Path:
    fig = build_stall_figure(result, stall_tol_deg, clmax_tol)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_estol'}.png")


def _effect_lines(outs, base) -> List[str]:
    """Texto do efeito de um caso (média das realizações), em valores físicos."""
    def mean(field, key):
        v = np.array([getattr(o, field).get(key, np.nan) for o in outs], float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else np.nan

    lines = []
    d_clmax = mean("deltas", "CLmax")
    if np.isfinite(d_clmax):
        pct = 100 * d_clmax / abs(base.get("CLmax", np.nan))
        lines.append(f"CLmax {d_clmax:+.3f} ({pct:+.1f}%)")
    d_st = mean("deltas", "alpha_stall")
    if np.isfinite(d_st):
        lines.append(f"estol {d_st:+.1f}°" + (" (antecipado)" if d_st < -0.05 else ""))
    for key, name in (("CDref", "CDref"), ("CL_CDref", "CL/CDref")):
        d = mean("deltas", key)
        b = base.get(key, np.nan)
        if np.isfinite(d) and np.isfinite(b) and b:
            lines.append(f"{name} {100 * d / abs(b):+.1f}%")
    d_cm = mean("deltas", "CMref")
    if np.isfinite(d_cm):
        lines.append(f"CMref {d_cm:+.3f}")
    return lines


def build_defect_schematic(result: ProfileSensitivity):
    """Mapa das imperfeições sobre o perfil: onde cada uma fica e o que ela causa.

    Cada família aparece no nível mais forte simulado, com a deformação
    ampliada (fator indicado) para ficar visível, e uma caixa com o efeito.
    """
    from construction.simulator import defect_intensity

    apply_style()
    base_out = next((o for o in result.outcomes if o.case.family == "baseline"), None)
    fig, ax = plt.subplots(figsize=(13, 7.2))
    if base_out is None:
        ax.text(0.5, 0.5, "sem perfil ideal", ha="center", va="center", transform=ax.transAxes)
        return fig
    xy0 = np.asarray(base_out.case.airfoil.coords, float)
    ax.fill(xy0[:, 0], xy0[:, 1], color="#DDDDDD", zorder=1)
    ax.plot(xy0[:, 0], xy0[:, 1], color="#555555", lw=1.0, zorder=2)
    i_le = int(np.argmin(xy0[:, 0]))

    groups: Dict[str, Dict[str, list]] = {}
    for o in result.outcomes:
        if o.ok and o.case.family in _FAMILY_ORDER:
            groups.setdefault(o.case.family, {}).setdefault(o.case.base_label or o.case.label, []).append(o)

    # Posição da caixa de texto (fração do eixo) e ponto de ancoragem.
    boxes = {"leading_edge": (0.02, 0.97), "waviness": (0.33, 0.97),
             "trailing_gap": (0.70, 0.97), "roughness": (0.30, 0.20)}
    for fam in _FAMILY_ORDER:
        cases = groups.get(fam)
        if not cases:
            continue
        label, outs = max(cases.items(), key=lambda kv: defect_intensity(kv[1][0].case))
        o = outs[0]
        col = _family_color(fam)
        xy = np.asarray(o.case.airfoil.coords, float)
        if xy.shape != xy0.shape:
            continue
        dy = xy[:, 1] - xy0[:, 1]
        peak = float(np.max(np.abs(dy)))
        anchor = None
        factor = 1.0
        if fam != "roughness" and peak > 1e-9:
            factor = float(np.clip(0.035 / peak, 1.0, 400.0))
            shown = np.abs(dy) > 0.02 * peak
            y_exag = xy0[:, 1] + factor * dy
            yy = np.where(shown, y_exag, np.nan)
            ax.plot(xy0[:, 0], yy, color=col, lw=2.2, zorder=4)
            k = int(np.argmax(np.abs(dy)))
            anchor = (xy0[k, 0], y_exag[k])
        if fam == "roughness":
            # Faixa ao longo da superfície e transição forçada.
            ax.plot(xy0[:, 0], xy0[:, 1], color=col, lw=4.0, alpha=0.35, zorder=3)
            for xtr, surf in ((o.case.xtr_top, "upper"), (o.case.xtr_bottom, "lower")):
                if xtr is None or not np.isfinite(xtr) or xtr >= 0.999:
                    continue
                part = xy0[: i_le + 1] if surf == "upper" else xy0[i_le:]
                order = np.argsort(part[:, 0])
                ytr = float(np.interp(xtr, part[order, 0], part[order, 1]))
                ax.plot([xtr], [ytr], marker="|", ms=18, mew=2.5, color=col, zorder=5)
                ax.annotate(f"transição\nforçada {xtr:.2f}c", (xtr, ytr),
                            xytext=(0, 14 if surf == "upper" else -34), textcoords="offset points",
                            ha="center", fontsize=7, color=col)
            lower = xy0[i_le:]
            anchor = (0.5, float(np.interp(0.5, np.sort(lower[:, 0]),
                                           lower[np.argsort(lower[:, 0]), 1])))
        x_int = defect_intensity(o.case)
        title = _FAMILY_SHORT.get(fam, fam).capitalize() + f" {100 * x_int:.2g}% c"
        if factor > 1.0:
            title += f"  (desenho ×{factor:.0f})"
        text = title + "\n" + "\n".join(_effect_lines(outs, result.baseline_metrics))
        bx, by = boxes[fam]
        ax.annotate(text, xy=anchor if anchor else (0.5, 0.0), xycoords="data",
                    xytext=(bx, by), textcoords="axes fraction", va="top", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=col, lw=1.6),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.3), zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.36, 0.48)
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.grid(False)
    ax.set_title(f"{result.profile}: onde fica cada imperfeição e o que ela causa "
                 "(nível mais forte simulado; valores em relação ao perfil ideal)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_defect_schematic(result: ProfileSensitivity, destination: Path | str,
                          stem: Optional[str] = None) -> Path:
    fig = build_defect_schematic(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_imperfeicoes'}.png")


# --------------------------------------------------------------------------- #
# Monte Carlo: dispersão entre realizações
# --------------------------------------------------------------------------- #

#: (chave, rótulo, unidade): valores físicos com sinal; CD e CL/CD em %.
MC_METRICS = (
    ("CLmax", "ΔCLmax", "abs"),
    ("alpha_stall", "Δα estol [°]", "abs"),
    ("CDref", "ΔCDref [%]", "rel"),
    ("CL_CDref", "ΔCL/CDref [%]", "rel"),
)


def monte_carlo_groups(result: ProfileSensitivity) -> Dict[str, list]:
    """Casos com mais de uma realização: ``{rótulo do caso: [saídas]}``."""
    groups: Dict[str, list] = {}
    for o in result.outcomes:
        if o.case.family != "baseline" and o.case.base_label:
            groups.setdefault(o.case.base_label, []).append(o)
    return {k: v for k, v in groups.items() if len(v) > 1}


def _mc_values(outs, key: str, kind: str, base: Dict[str, float]) -> np.ndarray:
    v = np.array([o.deltas.get(key, np.nan) if o.ok else np.nan for o in outs], float)
    if kind == "rel":
        b = base.get(key, np.nan)
        v = 100 * v / abs(b) if np.isfinite(b) and b else np.full_like(v, np.nan)
    return v[np.isfinite(v)]


def monte_carlo_table(result: ProfileSensitivity) -> List[Dict[str, object]]:
    """Média, desvio-padrão e intervalo de 95% da média por caso de Monte Carlo."""
    from construction.simulator import defect_intensity

    rows = []
    for label, outs in sorted(monte_carlo_groups(result).items(),
                              key=lambda kv: defect_intensity(kv[1][0].case)):
        x = defect_intensity(outs[0].case)
        row: Dict[str, object] = {
            "defeito": _FAMILY_SHORT.get(outs[0].case.family, outs[0].case.family),
            "intensidade [%c]": round(100 * x, 4) if np.isfinite(x) else "—",
            "realizações ok": f"{sum(o.ok for o in outs)}/{len(outs)}",
        }
        for key, name, kind in MC_METRICS:
            v = _mc_values(outs, key, kind, result.baseline_metrics)
            if v.size:
                sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
                row[f"{name} média"] = float(v.mean())
                row[f"{name} σ"] = sd
                row[f"{name} IC95% da média"] = f"± {1.96 * sd / np.sqrt(v.size):.3g}"
            else:
                row[f"{name} média"] = float("nan")
        rows.append(row)
    return rows


def build_monte_carlo_figure(result: ProfileSensitivity):
    """Dispersão entre realizações de Monte Carlo (``None`` se não houver)."""
    from construction.simulator import defect_intensity

    groups = monte_carlo_groups(result)
    if not groups:
        return None
    apply_style()
    base = result.baseline_metrics
    ordered = sorted(groups.items(), key=lambda kv: defect_intensity(kv[1][0].case))
    labels = [f"{100 * defect_intensity(o[0].case):.2g}%c" for _, o in ordered]
    fam = ordered[0][1][0].case.family
    col = _family_color(fam)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    ax_env, ax_conv = axes[0, 0], axes[1, 2]
    metric_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]

    # (a) envelope das curvas CL × α no nível mais forte ----------------------- #
    strongest = ordered[-1][1]
    base_out = next((o for o in result.outcomes if o.case.family == "baseline" and o.ok), None)
    grid = None
    curves = []
    def _curve(o):
        try:
            return np.asarray(o.polar.alpha, float), np.asarray(o.polar.cl, float)
        except (KeyError, AttributeError):
            return np.zeros(0), np.zeros(0)

    for o in strongest:
        if not o.ok:
            continue
        a, cl = _curve(o)
        if a.size < 3:
            continue
        order = np.argsort(a)
        ax_env.plot(a[order], cl[order], color=col, lw=0.6, alpha=0.45)
        grid = a[order] if grid is None else grid
        lo, hi = max(grid.min(), a.min()), min(grid.max(), a.max())
        grid = grid[(grid >= lo) & (grid <= hi)]
        curves.append((a[order], cl[order]))
    if curves and grid is not None and grid.size > 2:
        M = np.array([np.interp(grid, a, c) for a, c in curves])
        ax_env.fill_between(grid, M.min(axis=0), M.max(axis=0), color=col, alpha=0.18,
                            label="faixa mín.–máx.")
        ax_env.plot(grid, M.mean(axis=0), color=col, lw=1.8, label="média das realizações")
        ax_env.plot(grid, M.mean(axis=0) + M.std(axis=0, ddof=1), color=col, lw=0.9, ls="--",
                    label="média ± 1σ")
        ax_env.plot(grid, M.mean(axis=0) - M.std(axis=0, ddof=1), color=col, lw=0.9, ls="--")
    if base_out is not None:
        a, cl = _curve(base_out)
        if a.size:
            o = np.argsort(a)
            ax_env.plot(a[o], cl[o], color="#222222", lw=1.4, label="sem defeito")
    st = base.get("alpha_stall", np.nan)
    if np.isfinite(st) and np.isfinite(base.get("CLmax", np.nan)):
        ax_env.set_xlim(st - 10, st + 7)
        ax_env.set_ylim(0.45 * base["CLmax"], 1.12 * base["CLmax"])
    ax_env.set_xlabel("α [°]")
    ax_env.set_ylabel("CL")
    ax_env.set_title(f"CL × α nas {len(curves)} realizações ({_FAMILY_SHORT.get(fam, fam)} "
                     f"{labels[-1]})", fontsize=10)
    ax_env.legend(fontsize=7, loc="lower right")

    # (b–e) dispersão por métrica e intensidade ------------------------------- #
    rng = np.random.default_rng(0)
    for ax, (key, name, kind) in zip(metric_axes, MC_METRICS):
        data = [_mc_values(outs, key, kind, base) for _, outs in ordered]
        pos = np.arange(1, len(data) + 1)
        valid = [d if d.size else np.array([np.nan]) for d in data]
        bp = ax.boxplot(valid, positions=pos, widths=0.45, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#222222"))
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.25)
        for p, d in zip(pos, data):
            if d.size:
                ax.scatter(p + rng.uniform(-0.12, 0.12, d.size), d, s=14, color=col, zorder=3)
                m, sd = d.mean(), d.std(ddof=1) if d.size > 1 else 0.0
                ax.errorbar(p + 0.32, m, yerr=sd, fmt="D", color="#222222", ms=4, capsize=3)
                ax.annotate(f"σ={sd:.3g}", (p + 0.36, m), fontsize=7, va="center")
        ax.axhline(0, color="#999999", lw=0.7)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
        ax.set_xlim(0.4, len(pos) + 0.9)
        ax.set_xlabel(f"intensidade ({_FAMILY_SHORT.get(fam, fam)})")
        ax.set_ylabel(name)
        ax.set_title(f"{name}: realizações, caixa (quartis) e média ± 1σ", fontsize=9)

    # (f) convergência da média ---------------------------------------------- #
    for j, ((label, outs), lab) in enumerate(zip(ordered, labels)):
        v = np.array([o.deltas.get("CLmax", np.nan) for o in outs if o.ok], float)
        v = v[np.isfinite(v)]
        if v.size < 2:
            continue
        n = np.arange(1, v.size + 1)
        mean = np.cumsum(v) / n
        se = np.array([v[:k].std(ddof=1) / np.sqrt(k) if k > 1 else np.nan for k in n])
        line, = ax_conv.plot(n, mean, marker=("o", "s", "^", "D", "v")[j % 5], ms=4,
                             color=color(j), label=lab)
        ax_conv.fill_between(n, mean - 1.96 * se, mean + 1.96 * se, color=line.get_color(), alpha=0.15)
    ax_conv.set_xlabel("número de realizações")
    ax_conv.set_ylabel("média acumulada de ΔCLmax")
    ax_conv.set_title("Convergência da média (faixa = IC 95%)", fontsize=9)
    ax_conv.legend(fontsize=7, title="intensidade", title_fontsize=7)

    fig.suptitle(f"{result.profile}: Monte Carlo, dispersão entre realizações do defeito "
                 "(sem defeito = 0; ΔCD > 0 = arrasto maior)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_monte_carlo(result: ProfileSensitivity, destination: Path | str,
                     stem: Optional[str] = None) -> Optional[Path]:
    fig = build_monte_carlo_figure(result)
    if fig is None:
        return None
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_monte_carlo'}.png")

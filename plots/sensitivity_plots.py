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

_FAMILY_ORDER = ("roughness", "waviness", "leading_edge", "trailing_gap",
                 "thickness", "camber", "step")
_FAMILY_SHORT = {
    "roughness": "rugosidade", "waviness": "ondulação", "leading_edge": "bordo de ataque",
    "trailing_gap": "folga no bordo de fuga", "thickness": "espessura",
    "camber": "arqueamento", "step": "degrau/junta", "combined": "todos combinados",
}


def _finish(fig, rect_bottom: bool = False) -> None:
    """Layout restrito: títulos, suptítulo e legendas externas nunca se sobrepõem."""
    try:
        fig.set_layout_engine("constrained")
        fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.06, wspace=0.04)
    except Exception:  # noqa: BLE001 - versões antigas do Matplotlib
        _finish(fig)


_FAMILY_COLORS = {
    "roughness": "#0072B2", "waviness": "#D55E00", "leading_edge": "#009E73",
    "trailing_gap": "#CC79A7", "thickness": "#E69F00", "camber": "#56B4E9",
    "step": "#882255", "combined": "#000000",
}
_FAMILY_MARKERS = {
    "roughness": "o", "waviness": "s", "leading_edge": "^", "trailing_gap": "v",
    "thickness": "D", "camber": "P", "step": "X", "combined": "*",
}


def _family_color(family: str) -> str:
    return _FAMILY_COLORS.get(family, "#777777")


def _case_name(p) -> str:
    fam = _FAMILY_SHORT.get(p["family"], p["family"])
    x = p.get("signed", p.get("intensity", np.nan))
    if np.isfinite(x):
        return f"{fam} {100 * x:+.2g}%c" if p["family"] in _SIGNED else f"{fam} {100 * x:.2g}%c"
    return fam


_SIGNED = ("thickness", "camber", "step")


def _case_points(result: ProfileSensitivity, metrics: Sequence[str]):
    """Um ponto por caso (média das realizações), com a intensidade."""
    from construction.simulator import defect_intensity, signed_intensity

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
            "signed": signed_intensity(outs[0].case),
        })
    return points


def build_sensitivity_map(result: ProfileSensitivity, pairs=MAP_PAIRS):
    """Figura do mapa das imperfeições (sem salvar)."""
    apply_style()
    metrics = sorted({m for p in pairs for m in p})
    points = _case_points(result, metrics)
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.1 * len(pairs), 6.8))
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
        # Escala pelos defeitos isolados: o caso combinado costuma estar muito
        # longe e espremeria todos os outros num canto. Se ficar fora, ele é
        # desenhado na borda, com o valor escrito.
        core = [p for p in pts if p["family"] != "combined"] or pts
        X = np.array([p["values"][mx] for p in core])
        Y = np.array([p["values"][my] for p in core])
        lo = (min(X.min(), 0.0), min(Y.min(), 0.0))
        span = np.array([max(max(X.max(), 0.0) - lo[0], 1e-9), max(max(Y.max(), 0.0) - lo[1], 1e-9)])
        pad_x = 0.12 * span[0] + 0.2
        pad_y = 0.12 * span[1] + 0.2
        xlim = (lo[0] - pad_x, max(X.max(), 0.0) + pad_x)
        ylim = (lo[1] - pad_y, max(Y.max(), 0.0) + pad_y)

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
            if fam == "combined":
                for q in ps:
                    vx, vy = q["values"][mx], q["values"][my]
                    cx = float(np.clip(vx, xlim[0] + 0.04 * (xlim[1] - xlim[0]), xlim[1]))
                    cy = float(np.clip(vy, ylim[0] + 0.04 * (ylim[1] - ylim[0]), ylim[1]))
                    ax.scatter([cx], [cy], s=150, color=_family_color(fam), marker="X",
                               edgecolor="white", lw=0.8, zorder=4, label=_FAMILY_SHORT[fam])
                    if (cx, cy) != (vx, vy):
                        ax.annotate(f"fora da escala\n({vx:+.0f}%, {vy:+.0f}%)", (cx, cy),
                                    xytext=(8, 6), textcoords="offset points", fontsize=7)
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

        ax.plot([0.0], [0.0], marker="+", ms=14, mew=2.0, color="#111111", zorder=5,
                label="_sem defeito")
        ax.set_title(f"{METRIC_LABELS.get(mx, mx)} × {METRIC_LABELS.get(my, my)}", fontsize=10)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xlabel(f"Δ {METRIC_LABELS.get(mx, mx)} [%]   (← piora)")
        ax.set_ylabel(f"Δ {METRIC_LABELS.get(my, my)} [%]   (← piora)")
    handles, labels = axes[0].get_legend_handles_labels()
    for h in handles:
        try:
            h.set_sizes([60])
        except AttributeError:
            pass
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), fontsize=8,
               frameon=False, title="defeito (tamanho do ponto = intensidade; + = sem defeito)",
               title_fontsize=8)
    fig.suptitle(f"{result.profile}: efeito de cada imperfeição em relação ao perfil sem defeito "
                 "(negativo = piora)", fontsize=11)
    _finish(fig)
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
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.3 * rows + 1.0), squeeze=False,
                             sharey="row")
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
        ax.set_title(_FAMILY_SHORT.get(fam, fam).capitalize(), fontsize=10)
        ax.set_xlabel("intensidade [% c]", fontsize=8)
        ax.tick_params(labelsize=8)
    for r in range(rows):
        axes[r, 0].set_ylabel("variação [%]  (− = piora)", fontsize=8)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8,
               frameon=False)
    fig.suptitle(f"{result.profile}: quanto cada métrica piora conforme o defeito aumenta "
                 f"(pontilhado = perda de {allowed_loss:g}%)", fontsize=11)
    _finish(fig)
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
    _finish(fig)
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
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6))
    ax_curve, ax_map = axes.ravel()
    ax_da = ax_dcl = None  # a resposta à intensidade já está no gráfico de resposta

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
            from construction.simulator import signed_intensity

            x = signed_intensity(o.case)
            fmt = "+.2g" if fam in _SIGNED else ".2g"
            lab = _FAMILY_SHORT.get(fam, fam) + (f" {100 * x:{fmt}}%c" if np.isfinite(x) else "")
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
        ax_map.plot([0], [0], marker="+", ms=14, mew=2.0, color="#111111", zorder=5)
        ax_map.axvspan(-stall_tol_deg, 0, color="#009E73", alpha=0.08)
        ax_map.axhspan(-clmax_tol, 0, color="#009E73", alpha=0.08)
        ax_map.text(0.02, 0.02, f"faixas verdes: tolerância ({stall_tol_deg:g}° de estol, "
                    f"{clmax_tol:g} de CLmax)   + = sem defeito", transform=ax_map.transAxes,
                    fontsize=7.5, color="#006B4F")
        xs_all = [p["d_alpha_stall"] for p in ok]
        ys_all = [p["d_CLmax"] for p in ok]
        sx = max(-min(xs_all + [0]), 0.2)
        sy = max(-min(ys_all + [0]), 0.02)
        ax_map.set_xlim(min(xs_all + [0]) - 0.12 * sx, max(xs_all + [0]) + 0.18 * sx)
        ax_map.set_ylim(min(ys_all + [0]) - 0.12 * sy, max(ys_all + [0]) + 0.12 * sy)
        ax_map.set_title("antecipação do estol × perda de CLmax (tamanho = intensidade)", fontsize=10)
    ax_map.axhline(0, color="#999999", lw=0.6)
    ax_map.axvline(0, color="#999999", lw=0.6)
    ax_map.set_xlabel("Δα de estol [°]   (negativo = estol antecipado)")
    ax_map.set_ylabel("ΔCLmax   (negativo = perda)")

    fig.suptitle(f"{result.profile}: estol antecipado e CL perdido pelos defeitos "
                 f"(ideal: α estol {base.get('alpha_stall', np.nan):.1f}°, CLmax {base.get('CLmax', np.nan):.3f})",
                 fontsize=11)
    _finish(fig)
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
    fig, ax = plt.subplots(figsize=(14, 8.2))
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
    boxes = {"leading_edge": (0.0, 0.985), "step": (0.25, 0.985), "waviness": (0.51, 0.985),
             "trailing_gap": (0.77, 0.985), "roughness": (0.0, 0.25), "thickness": (0.36, 0.25),
             "camber": (0.72, 0.25)}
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
        if fam in ("thickness", "camber") and peak > 1e-9:
            # Erro global: em vez de redesenhar o perfil inteiro, aponta para
            # onde o desvio é máximo.
            k = int(np.argmax(np.abs(dy)))
            anchor = (xy0[k, 0], xy0[k, 1])
            ax.plot([xy0[k, 0]], [xy0[k, 1]], marker="o", ms=6, color=col, zorder=5)
        elif fam != "roughness" and peak > 1e-9:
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
        if fam in _SIGNED:
            x_int = float(o.case.parameters.get({"step": "height"}.get(fam, "delta"), x_int))
            title = _FAMILY_SHORT.get(fam, fam).capitalize() + f" {100 * x_int:+.2g}% c"
        else:
            title = _FAMILY_SHORT.get(fam, fam).capitalize() + f" {100 * x_int:.2g}% c"
        if factor > 1.0:
            title += f"\n(desenho ×{factor:.0f})"
        text = title + "\n" + "\n".join(_effect_lines(outs, result.baseline_metrics))
        bx, by = boxes[fam]
        ax.annotate(text, xy=anchor if anchor else (0.5, 0.0), xycoords="data",
                    xytext=(bx, by), textcoords="axes fraction", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=col, lw=1.6),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.3), zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.46, 0.50)
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.grid(False)
    ax.set_title(f"{result.profile}: onde fica cada imperfeição e o que ela causa "
                 "(nível mais forte simulado; valores em relação ao perfil ideal)", fontsize=10)
    _finish(fig)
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
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.2))
    ax_conv = axes[1, 1]
    metric_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]

    # (b–e) dispersão por métrica e intensidade ------------------------------- #
    rng = np.random.default_rng(0)
    for ax, (key, name, kind) in zip(metric_axes, MC_METRICS[:3]):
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
        ax.set_title(name, fontsize=10)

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
    from matplotlib.ticker import MaxNLocator

    ax_conv.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(f"{result.profile}: Monte Carlo da ondulação, quanto o resultado varia de uma "
                 "asa para outra (pontos = realizações; losango = média ± 1σ)", fontsize=11)
    _finish(fig)
    return fig


def plot_monte_carlo(result: ProfileSensitivity, destination: Path | str,
                     stem: Optional[str] = None) -> Optional[Path]:
    fig = build_monte_carlo_figure(result)
    if fig is None:
        return None
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_monte_carlo'}.png")


# --------------------------------------------------------------------------- #
# Envoltória de incerteza nas polares
# --------------------------------------------------------------------------- #

def _polar_arrays(o):
    try:
        a = np.asarray(o.polar.alpha, float)
        cl = np.asarray(o.polar.cl, float)
        cd = np.asarray(o.polar.cd, float)
    except (KeyError, AttributeError):
        return None
    ok = np.isfinite(a) & np.isfinite(cl) & np.isfinite(cd) & (cd > 0)
    if np.count_nonzero(ok) < 3:
        return None
    a, cl, cd = a[ok], cl[ok], cd[ok]
    order = np.argsort(a)
    return a[order], cl[order], cd[order]


def envelope_samples(result: ProfileSensitivity):
    """Amostras da envoltória: o lote, se houver; senão todos os casos de defeito.

    Returns:
        ``(saídas, descrição)``.
    """
    if result.lot:
        return [o for o in result.lot if o.ok], "lote fabricado (todos os defeitos sorteados juntos)"
    outs = [o for o in result.outcomes if o.ok and o.case.family not in ("baseline", "combined")]
    return outs, "todos os casos de defeito simulados (ative o Monte Carlo para um lote)"


def polar_envelope(result: ProfileSensitivity) -> Optional[Dict[str, np.ndarray]]:
    """Estatística por α das polares das amostras (CL, CD, CL/CD).

    Cada polar é interpolada na grade de α do perfil ideal, só dentro da faixa
    que ela convergiu; a estatística de um α usa as amostras disponíveis nele
    (mínimo 3), porque amostras diferentes falham ou estolam em α distintos.
    """
    base = next((o for o in result.outcomes if o.case.family == "baseline" and o.ok), None)
    if base is None:
        return None
    arr = _polar_arrays(base)
    if arr is None:
        return None
    grid, cl0, cd0 = arr
    samples, _ = envelope_samples(result)
    stack = {"CL": [], "CD": [], "LD": []}
    for o in samples:
        pa = _polar_arrays(o)
        if pa is None:
            continue
        a, cl, cd = pa
        inside = (grid >= a.min()) & (grid <= a.max())
        cl_i = np.where(inside, np.interp(grid, a, cl), np.nan)
        cd_i = np.where(inside, np.interp(grid, a, cd), np.nan)
        stack["CL"].append(cl_i)
        stack["CD"].append(cd_i)
        stack["LD"].append(cl_i / cd_i)
    if not stack["CL"]:
        return None
    out: Dict[str, np.ndarray] = {"alpha": grid, "n": np.array(len(stack["CL"])),
                                  "CL_nom": cl0, "CD_nom": cd0, "LD_nom": cl0 / cd0}
    for key, rows in stack.items():
        M = np.array(rows)
        count = np.sum(np.isfinite(M), axis=0)
        # Só onde ao menos metade das amostras convergiu: nas bordas da
        # varredura sobram poucas polares e a faixa vira ruído.
        enough = count >= max(3, int(np.ceil(0.5 * M.shape[0])))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(M, axis=0)
                std = np.nanstd(M, axis=0, ddof=1)
                lo, hi = np.nanmin(M, axis=0), np.nanmax(M, axis=0)
        for name, v in (("mean", mean), ("std", std), ("min", lo), ("max", hi)):
            out[f"{key}_{name}"] = np.where(enough, v, np.nan)
        out[f"{key}_count"] = count
    return out


def build_polar_envelope(result: ProfileSensitivity):
    """Curva nominal, faixa ±1σ e faixa mín.–máx. de CL, CD e CL/CD × α."""
    apply_style()
    env = polar_envelope(result)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.4))
    if env is None:
        for ax in axes:
            ax.text(0.5, 0.5, "sem polares suficientes", ha="center", va="center",
                    transform=ax.transAxes)
        return fig
    _, source = envelope_samples(result)
    a = env["alpha"]
    spec = (("CL", "CL", color(0)), ("CD", "CD", color(1)), ("LD", "CL/CD", color(2)))
    for ax, (key, name, col) in zip(axes, spec):
        mean, sd = env[f"{key}_mean"], env[f"{key}_std"]
        ax.fill_between(a, env[f"{key}_min"], env[f"{key}_max"], color=col, alpha=0.15,
                        lw=0, label="mín.–máx. das amostras")
        ax.fill_between(a, mean - sd, mean + sd, color=col, alpha=0.35, lw=0,
                        label="média ± 1σ")
        ax.plot(a, mean, color=col, lw=1.0, ls="--", label="média das amostras")
        ax.plot(a, env[f"{key}_nom"], color="#111111", lw=2.0, label="nominal (sem defeito)")
        ax.set_xlabel("α [°]")
        ax.set_ylabel(name)
        ax.grid(alpha=0.25)
    st = result.baseline_metrics.get("alpha_stall", np.nan)
    if np.isfinite(st):
        for ax in axes:
            ax.axvline(st, color="#777777", lw=0.8, ls=":")
    # Janela útil: do início da varredura até alguns graus depois do estol.
    a_hi = float(a.max())
    if np.isfinite(st):
        a_hi = min(a_hi, st + 6.0)
    win = (a >= a.min()) & (a <= a_hi)
    for ax, (key, _, _) in zip(axes, spec):
        vals = np.concatenate([env[f"{key}_nom"][win], env[f"{key}_min"][win],
                               env[f"{key}_max"][win]])
        vals = vals[np.isfinite(vals)]
        if vals.size:
            lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
            if key == "CD":
                lo = 0.0
                hi = min(hi, 4.0 * float(np.nanmax(env["CD_nom"][win])))
            pad = 0.06 * (hi - lo or 1.0)
            ax.set_ylim(lo - (0 if key == "CD" else pad), hi + pad)
        ax.set_xlim(float(a.min()) - 0.5, a_hi + 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#777777", lw=0.8, ls=":"))
    labels.append("estol nominal")
    fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"{result.profile}: envoltória de incerteza das polares, {int(env['n'])} amostras "
                 f"({source})", fontsize=10)
    _finish(fig)
    return fig


def plot_polar_envelope(result: ProfileSensitivity, destination: Path | str,
                        stem: Optional[str] = None) -> Path:
    fig = build_polar_envelope(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_envoltoria'}.png")


# --------------------------------------------------------------------------- #
# Tornado
# --------------------------------------------------------------------------- #

TORNADO_METRICS = (("CLmax", "CLmax"), ("CDmin", "CDmin"), ("CL_CDmax", "(CL/CD)max"))


def tornado_rows(result: ProfileSensitivity, metric: str) -> List[Dict[str, object]]:
    """Variação (orientada, %) da métrica no menor e no maior nível de cada defeito.

    Famílias de nível ± usam o nível mais negativo e o mais positivo; as de
    nível positivo, só o maior. Negativo = piora.
    """
    from construction.simulator import signed_intensity

    groups: Dict[str, Dict[float, list]] = {}
    for o in result.outcomes:
        if o.ok and o.case.family in _FAMILY_ORDER:
            x = signed_intensity(o.case)
            if np.isfinite(x):
                groups.setdefault(o.case.family, {}).setdefault(round(x, 10), []).append(o)
    rows = []
    for fam in _FAMILY_ORDER:
        by_x = groups.get(fam)
        if not by_x:
            continue

        def mean_at(x):
            v = np.array([o.percent.get(metric, np.nan) for o in by_x[x]], float)
            v = v[np.isfinite(v)]
            return float(v.mean()) if v.size else np.nan

        xs = sorted(by_x)
        lo_x = xs[0] if fam in _SIGNED and xs[0] < 0 else None
        hi_x = xs[-1] if xs[-1] > 0 else None
        row = {"family": fam, "low_x": lo_x, "high_x": hi_x,
               "low": mean_at(lo_x) if lo_x is not None else np.nan,
               "high": mean_at(hi_x) if hi_x is not None else np.nan}
        row["span"] = float(np.nanmax(np.abs([row["low"], row["high"], 0.0])))
        rows.append(row)
    rows.sort(key=lambda r: -r["span"])
    return rows


def build_tornado(result: ProfileSensitivity, metrics=TORNADO_METRICS):
    """Ranking de sensibilidade (um defeito por vez).

    Cada defeito tem até duas barras: o nível abaixo do nominal e o nível acima
    (ou só o maior nível, nas famílias sem nível negativo). A cor diz o efeito:
    laranja = piora, azul = melhora; o nível vai escrito ao lado da barra. A
    faixa cinza em torno do zero é o ruído numérico do XFOIL.
    """
    from matplotlib.patches import Patch

    apply_style()
    if np.isfinite(result.baseline_metrics.get("payload_kg", np.nan)):
        metrics = tuple(metrics) + (("payload_kg", "carga útil"),)
    n = len(metrics)
    cols = 2 if n > 3 else n
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(6.4 * cols, 4.3 * nrows + 0.8), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    axes = axes.ravel()
    c_bad, c_good = "#D55E00", "#0072B2"
    for ax, (key, name) in zip(axes, metrics):
        rows = tornado_rows(result, key)
        if not rows:
            ax.text(0.5, 0.5, "sem dados", ha="center", va="center", transform=ax.transAxes)
            continue
        rows = rows[::-1]  # maior barra no topo
        span = max(r["span"] for r in rows) or 1.0
        for i, r in enumerate(rows):
            bars = [(r["low"], r["low_x"]), (r["high"], r["high_x"])]
            bars = [(v, x) for v, x in bars if x is not None and np.isfinite(v)]
            h = 0.34 if len(bars) == 2 else 0.5
            for k, (v, x) in enumerate(bars):
                yc = i + (h / 2 + 0.02 if k == 0 and len(bars) == 2 else
                          -(h / 2 + 0.02) if len(bars) == 2 else 0.0)
                ax.barh(yc, v, height=h, color=c_bad if v < 0 else c_good,
                        edgecolor="none", zorder=3)
                lvl = (f"{100 * x:+.2g}" if r["family"] in _SIGNED else f"{100 * x:.2g}")
                ax.annotate(f"{v:+.1f}% ({lvl}%c)", (v, yc), xytext=(3 if v >= 0 else -3, 0),
                            textcoords="offset points", va="center",
                            ha="left" if v >= 0 else "right", fontsize=7)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels([_FAMILY_SHORT.get(r["family"], r["family"]) for r in rows], fontsize=9)
        ax.axvline(0, color="#333333", lw=0.9, zorder=4)
        lim = max(1.0, span * 2.6)
        noise = float(getattr(result, "noise_percent", {}).get(key, 0.0) or 0.0)
        if noise > 0:
            ax.axvspan(-noise, noise, color="#888888", alpha=0.25, lw=0, zorder=1)
            lim = max(lim, 1.4 * noise)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel(f"Δ {name} [%]")
        ax.set_title(name, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
        ax.text(0.01, 0.01, "← piora", transform=ax.transAxes, fontsize=8, color=c_bad,
                va="bottom")
        ax.text(0.99, 0.01, "melhora →", transform=ax.transAxes, fontsize=8, color=c_good,
                va="bottom", ha="right")
    handles = [Patch(color=c_bad, label="piora"), Patch(color=c_good, label="melhora")]
    if getattr(result, "noise_percent", None):
        handles.append(Patch(color="#888888", alpha=0.35, label="ruído numérico do XFOIL"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{result.profile}: um defeito por vez, do mais ao menos influente "
                 "(entre parênteses, o nível do defeito)", fontsize=11)
    _finish(fig)
    return fig


def plot_tornado(result: ProfileSensitivity, destination: Path | str,
                 stem: Optional[str] = None) -> Path:
    fig = build_tornado(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_tornado'}.png")


# --------------------------------------------------------------------------- #
# Mapa ao longo da corda
# --------------------------------------------------------------------------- #

def chordwise_matrix(result: ProfileSensitivity) -> Optional[Dict[str, np.ndarray]]:
    """ΔCL e ΔCD [%] por posição do calombo (linhas) e α (colunas)."""
    base = next((o for o in result.outcomes if o.case.family == "baseline" and o.ok), None)
    if base is None or not result.chordwise:
        return None
    pa = _polar_arrays(base)
    if pa is None:
        return None
    grid, cl0, cd0 = pa
    items = sorted(((float(o.case.parameters.get("x", np.nan)), o) for o in result.chordwise),
                   key=lambda t: t[0])
    xs, dcl, dcd = [], [], []
    for x, o in items:
        arr = _polar_arrays(o)
        xs.append(x)
        if arr is None:
            dcl.append(np.full(grid.size, np.nan))
            dcd.append(np.full(grid.size, np.nan))
            continue
        a, cl, cd = arr
        inside = (grid >= a.min()) & (grid <= a.max())
        dcl.append(np.where(inside, np.interp(grid, a, cl) - cl0, np.nan))
        dcd.append(np.where(inside, (np.interp(grid, a, cd) / cd0 - 1.0) * 100.0, np.nan))
    return {"x": np.array(xs), "alpha": grid, "dCL": np.array(dcl), "dCD": np.array(dcd),
            "amplitude": float(items[0][1].case.parameters.get("amplitude", np.nan))}


def _edges(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    if v.size == 1:
        return np.array([v[0] - 0.5, v[0] + 0.5])
    mid = 0.5 * (v[1:] + v[:-1])
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def build_chordwise_map(result: ProfileSensitivity):
    """Mapa de zonas críticas: calombo varrido ao longo da corda × α."""
    from matplotlib.colors import TwoSlopeNorm

    apply_style()
    data = chordwise_matrix(result)
    if data is None:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "Mapa ao longo da corda desligado ou sem polares\n"
                "(construction.chordwise.enabled)", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off")
        return fig
    fig = plt.figure(figsize=(12.5, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 2, 2], width_ratios=[40, 1], hspace=0.12)
    ax_geo = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax_geo)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax_geo)
    cax1, cax2 = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 1])

    base = next(o for o in result.outcomes if o.case.family == "baseline")
    xy = np.asarray(base.case.airfoil.coords, float)
    ax_geo.fill(xy[:, 0], xy[:, 1], color="#DDDDDD")
    ax_geo.plot(xy[:, 0], xy[:, 1], color="#555555", lw=0.8)
    for o in result.chordwise:
        xb = np.asarray(o.case.airfoil.coords, float)
        if xb.shape == xy.shape:
            dy = xb[:, 1] - xy[:, 1]
            k = int(np.argmax(np.abs(dy)))
            ax_geo.plot([xy[k, 0]], [xy[k, 1]], marker="v" if dy[k] < 0 else "^", ms=7,
                        color=color(2), zorder=3)
    pad = 0.15 * (xy[:, 1].max() - xy[:, 1].min())
    ax_geo.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + 2 * pad)
    ax_geo.set_yticks([])
    ax_geo.set_title(f"{result.profile}: calombo de Hicks-Henne de {100 * data['amplitude']:.2g}% c "
                     f"em {len(data['x'])} posições (▲ = pico de cada calombo)", fontsize=10)
    plt.setp(ax_geo.get_xticklabels(), visible=False)

    xe, ae = _edges(data["x"]), _edges(data["alpha"])
    for ax, cax, key, cmap, label in (
        (ax1, cax1, "dCL", "BrBG", "ΔCL (bump − nominal)"),
        (ax2, cax2, "dCD", "PuOr_r", "ΔCD [%] (+ = mais arrasto)"),
    ):
        M = data[key]
        finite = M[np.isfinite(M)]
        lim = float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0
        lim = lim if lim > 0 else 1.0
        ax.set_facecolor("#BBBBBB")
        mesh = ax.pcolormesh(xe, ae, np.ma.masked_invalid(M.T), cmap=cmap,
                             norm=TwoSlopeNorm(0.0, -lim, lim), shading="flat")
        fig.colorbar(mesh, cax=cax, label=label, extend="both")
        ax.set_ylabel("α [°]")
        st = result.baseline_metrics.get("alpha_stall", np.nan)
        if np.isfinite(st):
            ax.axhline(st, color="#333333", lw=0.8, ls=":")
        for x in data["x"]:
            ax.axvline(x, color="white", lw=0.3, alpha=0.6)
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax2.set_xlabel("posição do pico do calombo x/c   (pontilhado: estol nominal; cinza: não convergiu)")
    ax2.set_xlim(max(0.0, xe[0]), min(1.0, xe[-1]))
    _finish(fig)
    return fig


def plot_chordwise_map(result: ProfileSensitivity, destination: Path | str,
                       stem: Optional[str] = None) -> Optional[Path]:
    if not result.chordwise:
        return None
    fig = build_chordwise_map(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_mapa_corda'}.png")


# --------------------------------------------------------------------------- #
# Erro normal ampliado
# --------------------------------------------------------------------------- #

def normal_error_cases(result: ProfileSensitivity) -> Dict[str, object]:
    """Casos disponíveis para o visualizador: maior nível de cada família,
    o combinado e as amostras do lote. ``{rótulo: saída}``."""
    from construction.simulator import defect_intensity, signed_intensity

    out: Dict[str, object] = {}
    combined = next((o for o in result.outcomes if o.case.family == "combined"), None)
    if combined is not None:
        out["todos combinados"] = combined
    best: Dict[str, object] = {}
    for o in result.outcomes:
        if o.case.family in _FAMILY_ORDER and o.case.realization == 0:
            cur = best.get(o.case.family)
            if cur is None or defect_intensity(o.case) > defect_intensity(cur.case):
                best[o.case.family] = o
    for fam in _FAMILY_ORDER:
        if fam in best:
            o = best[fam]
            x = signed_intensity(o.case)
            out[f"{_FAMILY_SHORT[fam]} {100 * x:+.2g}%c" if fam in _SIGNED
                else f"{_FAMILY_SHORT[fam]} {100 * x:.2g}%c"] = o
    for o in result.lot:
        out[f"lote: amostra {o.case.realization + 1}" + ("" if o.ok else " (não convergiu)")] = o
    return out


def build_normal_error(result: ProfileSensitivity, case_label: Optional[str] = None,
                       scale: Optional[float] = None, chord_mm: float = 0.0):
    """Perfil com o desvio normal ampliado (em cima) e Δn × x/c (embaixo).

    Args:
        case_label: Caso do painel de cima (chave de :func:`normal_error_cases`);
            padrão = todos combinados.
        scale: Fator de ampliação; ``None`` escolhe um que deixe o desvio visível.
        chord_mm: Corda real [mm]; > 0 acrescenta o eixo em milímetros.
    """
    from construction.shape_errors import normal_deviation

    apply_style()
    cases = normal_error_cases(result)
    base = next((o for o in result.outcomes if o.case.family == "baseline"), None)
    fig = plt.figure(figsize=(12.5, 7.6))
    if base is None or not cases:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "sem casos", ha="center", va="center", transform=ax.transAxes)
        return fig
    nominal = base.case.airfoil
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.28)
    ax_top, ax_bot = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    label = case_label if case_label in cases else next(iter(cases))
    chosen = cases[label]
    xu, du, xl, dl = normal_deviation(nominal, chosen.case.airfoil)
    peak = float(np.nanmax(np.abs(np.concatenate([du, dl])))) if du.size else 0.0
    if scale is None:
        scale = float(np.clip(0.04 / peak, 1.0, 500.0)) if peak > 0 else 1.0
        scale = float(np.round(scale, -1)) if scale >= 20 else float(np.round(scale))
    up, lo = nominal.surfaces()
    ax_top.fill(np.asarray(nominal.coords)[:, 0], np.asarray(nominal.coords)[:, 1],
                color="#E4E4E4", zorder=1)
    ax_top.plot(np.asarray(nominal.coords)[:, 0], np.asarray(nominal.coords)[:, 1],
                color="#444444", lw=1.0, label="nominal", zorder=2)
    col = color(1)
    for surf, dn in ((up, du), (lo, dl)):
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.gradient(surf[:, 1], surf[:, 0])
        slope = np.where(np.isfinite(slope), slope, 0.0)
        sgn = 1.0 if surf is up else -1.0
        nx, ny = -slope * sgn, np.full_like(slope, sgn)
        norm_ = np.sqrt(nx ** 2 + ny ** 2)
        nx, ny = nx / norm_, ny / norm_
        xs, ys = surf[:, 0] + scale * dn * nx, surf[:, 1] + scale * dn * ny
        ax_top.plot(xs, ys, color=col, lw=1.6, zorder=3)
        step = max(1, len(surf) // 45)
        sel = np.arange(0, len(surf), step)
        sel = sel[np.abs(dn[sel]) > 0.03 * max(peak, 1e-12)]
        if sel.size:
            ax_top.quiver(surf[sel, 0], surf[sel, 1], scale * dn[sel] * nx[sel],
                          scale * dn[sel] * ny[sel], angles="xy", scale_units="xy", scale=1,
                          color=col, width=0.0018, headwidth=3, headlength=3.5, zorder=4)
    ax_top.plot([], [], color=col, lw=1.6, label=f"{label} (desvio ×{scale:g})")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel("x/c")
    ax_top.set_ylabel("y/c")
    ax_top.legend(fontsize=8, loc="upper right")
    ax_top.set_title(f"{result.profile}: desvio normal à superfície ampliado ×{scale:g} "
                     f"(pico {100 * peak:.3g}% c" + (f" = {peak * chord_mm:.2f} mm" if chord_mm > 0 else "")
                     + ")", fontsize=10)

    # Painel de baixo: um traço por caso de família (+ combinado).
    lines = [(k, v) for k, v in cases.items() if not k.startswith("lote")]
    if label.startswith("lote"):
        lines.append((label, chosen))
    for j, (k, o) in enumerate(lines):
        xu2, du2, xl2, dl2 = normal_deviation(nominal, o.case.airfoil)
        fam = o.case.family
        c = "#000000" if fam == "combined" else (_family_color(fam) if fam in _FAMILY_ORDER else color(6))
        lw = 2.0 if k == label else 1.1
        mk = _FAMILY_MARKERS.get(fam, ".")
        every = max(1, len(xu2) // 9)
        ax_bot.plot(xu2, 100 * du2, color=c, lw=lw, label=k, marker=mk, ms=4,
                    markevery=(j % every, every))
        ax_bot.plot(xl2, 100 * dl2, color=c, lw=lw, ls="--", marker=mk, ms=4, mfc="none",
                    markevery=(j % every, every))
    ax_bot.axhline(0, color="#777777", lw=0.7)
    ax_bot.set_xlim(0, 1)
    ax_bot.set_xlabel("x/c   (contínua: extradorso · tracejada: intradorso)")
    ax_bot.set_ylabel("Δn [% c]  (+ = para fora)")
    fig.legend(*ax_bot.get_legend_handles_labels(), loc="outside lower center", ncol=4,
               fontsize=8, frameon=False)
    if chord_mm > 0:
        sec = ax_bot.secondary_yaxis("right", functions=(lambda v: v * chord_mm / 100.0,
                                                         lambda v: v * 100.0 / chord_mm))
        sec.set_ylabel("Δn [mm]")
    _finish(fig)
    return fig


def plot_normal_error(result: ProfileSensitivity, destination: Path | str,
                      chord_mm: float = 0.0, stem: Optional[str] = None) -> Path:
    fig = build_normal_error(result, chord_mm=chord_mm)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_erro_normal'}.png")


# --------------------------------------------------------------------------- #
# Lote: requisitos e taxa de aprovação
# --------------------------------------------------------------------------- #

#: Métricas com requisito: (chave, rótulo, sentido) — ``>=`` mínimo, ``<=`` máximo.
YIELD_METRICS = (("CLmax", "CLmax", ">="), ("CL_CDmax", "(CL/CD)max", ">="),
                 ("payload_kg", "carga útil [kg]", ">="),
                 ("CDmin", "CDmin", "<="))


def lot_requirements(result: ProfileSensitivity, loss_percent: float = 5.0,
                     absolute: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Requisito de cada métrica: absoluto, se dado; senão o nominal com
    ``loss_percent`` de piora admitida."""
    absolute = dict(absolute or {})
    req: Dict[str, float] = {}
    for key, _, sense in YIELD_METRICS:
        if key in absolute and absolute[key] is not None and np.isfinite(float(absolute[key])):
            req[key] = float(absolute[key])
            continue
        nom = float(result.baseline_metrics.get(key, np.nan))
        if np.isfinite(nom):
            f = loss_percent / 100.0
            req[key] = nom * (1 - f) if sense == ">=" else nom * (1 + f)
    return req


def bootstrap_ci(flags: np.ndarray, n_boot: int = 300, seed: int = 3, level: float = 0.95):
    """Intervalo de confiança (percentil) da proporção de ``flags`` verdadeiros."""
    flags = np.asarray(flags, bool)
    if n_boot <= 0 or flags.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, flags.size, size=(int(n_boot), flags.size))
    means = flags[idx].mean(axis=1)
    lo, hi = np.percentile(means, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)


def lot_yield(result: ProfileSensitivity, requirements: Dict[str, float], n_boot: int = 0) -> Dict[str, object]:
    """Taxa de aprovação do lote: fração das amostras que atendem cada requisito
    e todos ao mesmo tempo; com ``n_boot`` > 0, intervalos de confiança de 95 %
    por bootstrap (o lote é uma amostra finita: 30 perfis dão uma taxa com
    incerteza de ±15 pontos)."""
    samples = [o for o in result.lot if o.ok]
    # O lote guarda também as amostras que não convergiram (sem métricas).
    n_total = len(result.lot)
    out: Dict[str, object] = {"n": len(samples), "n_total": n_total, "per_metric": {}}
    if not samples:
        out["yield"] = float("nan")
        return out
    passed = np.ones(len(samples), bool)
    for key, _, sense in YIELD_METRICS:
        if key not in requirements:
            continue
        v = np.array([o.metrics.get(key, np.nan) for o in samples], float)
        ok = (v >= requirements[key]) if sense == ">=" else (v <= requirements[key])
        ok &= np.isfinite(v)
        out["per_metric"][key] = float(ok.mean())
        passed &= ok
    out["passed"] = passed
    # Amostra que não convergiu conta como reprovada.
    out["yield"] = float(passed.sum() / max(n_total, 1))
    if n_boot > 0:
        flags = np.concatenate([passed, np.zeros(max(n_total - len(samples), 0), bool)])
        out["yield_ci"] = bootstrap_ci(flags, n_boot)
        out["per_metric_ci"] = {}
        for key, _, sense in YIELD_METRICS:
            if key not in requirements:
                continue
            v = np.array([o.metrics.get(key, np.nan) for o in samples], float)
            ok = ((v >= requirements[key]) if sense == ">=" else (v <= requirements[key])) & np.isfinite(v)
            out["per_metric_ci"][key] = bootstrap_ci(ok, n_boot)
    return out


def build_yield_figure(result: ProfileSensitivity, requirements: Dict[str, float]):
    """Dispersão do lote com histogramas marginais, requisitos e aprovação."""
    apply_style()
    samples = [o for o in result.lot if o.ok]
    if not samples:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "Sem lote: ligue o Monte Carlo e defina \"amostras do lote\" > 0.",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    y = lot_yield(result, requirements)
    passed = y["passed"]
    base = result.baseline_metrics
    pairs = [("CLmax", "CLmax"), ("CL_CDmax", "(CL/CD)max")]
    if np.isfinite(base.get("payload_kg", np.nan)):
        pairs.append(("payload_kg", "carga útil [kg]"))
    fig = plt.figure(figsize=(13 if len(pairs) == 2 else 15, 7.2))
    outer = fig.add_gridspec(1, len(pairs), wspace=0.28)
    c_ok, c_bad, c_req = color(0), color(1), "#CC3311"
    for k, (ykey, yname) in enumerate(pairs):
        g = outer[k].subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                                 wspace=0.05, hspace=0.05)
        ax = fig.add_subplot(g[1, 0])
        hx = fig.add_subplot(g[0, 0], sharex=ax)
        hy = fig.add_subplot(g[1, 1], sharey=ax)
        xv = np.array([o.metrics.get("CDmin", np.nan) for o in samples], float)
        yv = np.array([o.metrics.get(ykey, np.nan) for o in samples], float)
        ax.scatter(xv[passed], yv[passed], s=26, color=c_ok, label="atende", zorder=3)
        ax.scatter(xv[~passed], yv[~passed], s=34, color=c_bad, marker="x", label="reprova", zorder=3)
        ax.scatter([base.get("CDmin", np.nan)], [base.get(ykey, np.nan)], marker="*", s=260,
                   color="#111111", zorder=4, label="nominal")
        if "CDmin" in requirements:
            ax.axvline(requirements["CDmin"], color=c_req, ls="--", lw=1.3)
            ax.annotate(f"CDmin ≤ {requirements['CDmin']:.4f}", (requirements["CDmin"], 1.0),
                        xycoords=("data", "axes fraction"), xytext=(4, -12),
                        textcoords="offset points", fontsize=7, color=c_req)
        if ykey in requirements:
            ax.axhline(requirements[ykey], color=c_req, ls="--", lw=1.3)
            ax.annotate(f"{yname} ≥ {requirements[ykey]:.3g}", (0.0, requirements[ykey]),
                        xycoords=("axes fraction", "data"), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, color=c_req)
        fx, fy = np.isfinite(xv), np.isfinite(yv)
        hx.hist(xv[fx], bins=12, color="#999999")
        hy.hist(yv[fy], bins=12, color="#999999", orientation="horizontal")
        for h in (hx, hy):
            h.tick_params(labelbottom=False, labelleft=False)
            h.grid(alpha=0.2)
        ax.set_xlabel("CDmin")
        ax.set_ylabel(yname)
        ax.grid(alpha=0.25)
        if k == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3,
                       fontsize=9, frameon=False)
    pm = y["per_metric"]
    detail = "  ·  ".join(f"{name}: {100 * pm[key]:.0f}%" for key, name, _ in YIELD_METRICS if key in pm)
    fig.suptitle(f"{result.profile}: lote de {y['n_total']} perfis fabricados, aprovação "
                 f"{100 * y['yield']:.0f}% (todos os requisitos)   ·   {detail}", fontsize=11)
    _finish(fig)
    return fig


def plot_yield(result: ProfileSensitivity, requirements: Dict[str, float],
               destination: Path | str, stem: Optional[str] = None) -> Optional[Path]:
    if not result.lot:
        return None
    fig = build_yield_figure(result, requirements)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_aprovacao'}.png")



# --------------------------------------------------------------------------- #
# Sobol (sensibilidade global no lote)
# --------------------------------------------------------------------------- #

SOBOL_METRICS = (("CLmax", "CLmax"), ("CL_CDmax", "(CL/CD)max"), ("payload_kg", "carga útil"))


def build_sobol_figure(result: ProfileSensitivity, metrics=SOBOL_METRICS):
    """Quanto da variação de cada métrica no lote vem de cada defeito."""
    from construction.global_sensitivity import sobol_indices
    from construction.simulator import LOT_PARAM_LABELS

    apply_style()
    data = [(k, n, sobol_indices(result, k)) for k, n in metrics]
    data = [t for t in data if t[2] is not None]
    if not data:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "Sobol precisa do lote (Monte Carlo ligado, 20 ou mais amostras).",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    fig, axes = plt.subplots(1, len(data), figsize=(4.3 * len(data), 6.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (key, name, d) in zip(axes, data):
        order = np.argsort(d["ST"])
        labels = [LOT_PARAM_LABELS.get(d["names"][i], d["names"][i]) for i in order]
        y = np.arange(len(order))
        weak = d["q2"] < 0.5
        s1 = np.minimum(d["S1"], d["ST"])  # S1 > ST só aparece por erro de estimativa
        ax.barh(y, 100 * d["ST"][order], color=color(5), height=0.7, label="total (com interações)",
                alpha=0.45 if weak else 1.0, hatch="//" if weak else None)
        ax.barh(y, 100 * s1[order], color=color(0), height=0.42, label="sozinho",
                alpha=0.45 if weak else 1.0)
        for yi, i in zip(y, order):
            ax.annotate(f"{100 * d['ST'][i]:.0f}%", (100 * d["ST"][i], yi), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 110)
        ax.set_xlabel("parcela da variação [%]")
        q2 = d["q2"]
        warn = "" if q2 >= 0.5 else "  ⚠ pouco confiável"
        ax.set_title(f"{name}  (Q² = {q2:.2f}, n = {d['n']}){warn}", fontsize=10,
                     **({"color": "#B00000"} if q2 < 0.5 else {}))
        ax.grid(axis="x", alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"{result.profile}: de onde vem a variação no lote (índices de Sobol; "
                 "todos os defeitos variando juntos)", fontsize=11)
    _finish(fig)
    return fig


def plot_sobol(result: ProfileSensitivity, destination: Path | str,
               stem: Optional[str] = None) -> Optional[Path]:
    if not result.lot:
        return None
    fig = build_sobol_figure(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_sobol'}.png")


# --------------------------------------------------------------------------- #
# Vários Reynolds
# --------------------------------------------------------------------------- #

REYNOLDS_METRICS = (("CLmax", "CLmax"), ("CL_CDmax", "(CL/CD)max"), ("payload_kg", "carga útil"))


def reynolds_matrix(result: ProfileSensitivity, metric: str):
    """``(famílias, reynolds, matriz % orientada)`` incluindo o Reynolds nominal."""
    from construction.simulator import defect_intensity

    nominal = float(result.outcomes[0].polar.metadata.get("reynolds", np.nan)) if result.outcomes else np.nan
    best: Dict[str, object] = {}
    for o in result.outcomes:
        if not o.ok or o.case.realization or o.case.family == "baseline":
            continue
        fam = o.case.family
        cur = best.get(fam)
        if fam == "combined" or cur is None or defect_intensity(o.case) > defect_intensity(cur.case):
            best[fam] = o
    res = sorted(result.by_reynolds)
    cols = sorted(set([nominal] + res)) if np.isfinite(nominal) else res
    fams = [f for f in list(_FAMILY_ORDER) + ["combined"]
            if f in best or any(f in result.by_reynolds[r] for r in res)]
    M = np.full((len(fams), len(cols)), np.nan)
    for i, f in enumerate(fams):
        for j, re in enumerate(cols):
            if np.isfinite(nominal) and abs(re - nominal) < 1:
                if f in best:
                    M[i, j] = best[f].percent.get(metric, np.nan)
            else:
                M[i, j] = (result.by_reynolds.get(re, {}).get(f) or {}).get(metric, np.nan)
    return fams, cols, M


def build_reynolds_figure(result: ProfileSensitivity, metrics=REYNOLDS_METRICS):
    """Efeito do maior nível de cada defeito em cada Reynolds (mapa de calor)."""
    from matplotlib.colors import TwoSlopeNorm

    apply_style()
    if not result.by_reynolds:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "Sem Reynolds extras (construction.extra_reynolds).", ha="center",
                va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    use = [(k, n) for k, n in metrics if np.any(np.isfinite(reynolds_matrix(result, k)[2]))]
    fig, axes = plt.subplots(1, len(use), figsize=(4.4 * len(use), 6.2))
    axes = np.atleast_1d(axes)
    for ax, (key, name) in zip(axes, use):
        fams, cols, M = reynolds_matrix(result, key)
        lim = float(np.nanmax(np.abs(M))) if np.any(np.isfinite(M)) else 1.0
        lim = max(lim, 1.0)
        ax.imshow(np.ma.masked_invalid(M), cmap="PuOr", norm=TwoSlopeNorm(0, -lim, lim),
                  aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, "—" if not np.isfinite(v) else f"{v:+.1f}", ha="center",
                        va="center", fontsize=8,
                        color="white" if np.isfinite(v) and abs(v) > 0.6 * lim else "#111111")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{c / 1e3:.0f} mil" for c in cols], fontsize=8)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([_FAMILY_SHORT.get(f, f) for f in fams], fontsize=8)
        ax.set_xlabel("Reynolds")
        ax.set_title(f"Δ {name} [%]", fontsize=10)
        ax.grid(False)
    fig.suptitle(f"{result.profile}: o mesmo defeito em cada Reynolds (maior nível simulado; "
                 "negativo = piora)", fontsize=11)
    _finish(fig)
    return fig


def plot_reynolds(result: ProfileSensitivity, destination: Path | str,
                  stem: Optional[str] = None) -> Optional[Path]:
    if not result.by_reynolds:
        return None
    fig = build_reynolds_figure(result)
    return save_figure(fig, Path(destination) / f"{stem or result.profile + '_reynolds'}.png")

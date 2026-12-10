"""Gráficos do módulo de desempenho de missão."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from core.logging_setup import get_logger
from performance.payload import PayloadResult
from plots.style import apply_style, color, save_figure, truncate

logger = get_logger(__name__)


def plot_payload_ranking(
    results: Sequence[PayloadResult],
    destination: Path | str,
    stem: str = "ranking_carga_util",
) -> Path:
    """Carga útil máxima por perfil, em quilogramas."""
    apply_style()
    valid = [r for r in results if np.isfinite(r.payload_kg)]
    valid.sort(key=lambda r: r.payload_kg)

    if not valid:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "nenhuma carga calculada", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{stem}.png")

    names = [r.profile for r in valid]
    values = [r.payload_kg for r in valid]
    # Cor pelo critério limitante: informa de imediato onde está o gargalo.
    palette = {"pista": color(0), "subida": color(3), "limite da busca": color(4)}
    colors = [palette.get(r.limiting, "#999999") for r in valid]

    height = max(3.0, 0.38 * len(names) + 1.5)
    figure, axis = plt.subplots(figsize=(7.8, height))
    axis.barh(range(len(names)), values, color=colors)
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(truncate(names, 24))
    axis.set_xlabel("Carga útil máxima [kg]")
    axis.set_title("Carga útil por perfil\n(cor = critério que limitou)")

    top = max(values) if max(values) > 0 else 1.0
    for i, r in enumerate(valid):
        axis.text(
            r.payload_kg + top * 0.015, i,
            f"{r.payload_kg:.2f} kg  ({r.limiting})",
            va="center", fontsize=8,
        )
    axis.set_xlim(0, top * 1.42)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c)
        for c in (palette["pista"], palette["subida"])
    ]
    # Fora da área de plotagem: com rótulos longos à direita das barras, uma
    # legenda interna cobriria justamente o texto que ela deveria explicar.
    axis.legend(
        handles, ["limitado pela pista", "limitado pela subida"],
        loc="upper center", bbox_to_anchor=(0.5, -0.20),
        ncol=2, fontsize=8, frameon=False,
    )
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_payload_vs_distance(
    results: Sequence[PayloadResult],
    destination: Path | str,
    runway_m: float,
    stem: str = "carga_vs_distancia",
) -> Optional[Path]:
    """Distância de decolagem em função da carga, para cada perfil.

    É o gráfico que mostra a **margem**: dois perfis podem levar a mesma carga
    máxima e chegar lá com inclinações muito diferentes. O de curva mais suave
    perdoa erro de estimativa de peso; o de curva quase vertical não.
    """
    apply_style()
    with_sweep = [r for r in results if r.sweep]
    if not with_sweep:
        return None

    figure, axis = plt.subplots(figsize=(7.6, 5.0))
    for i, result in enumerate(with_sweep):
        loads = [p["carga_kg"] for p in result.sweep]
        distances = [
            p["distancia_m"] if np.isfinite(p["distancia_m"]) else np.nan
            for p in result.sweep
        ]
        axis.plot(loads, distances, marker="o", markersize=3,
                  color=color(i), label=result.profile[:20])
        # A estrela vai na distância real, não sobre a linha da pista: quando o
        # limite é a subida, a carga máxima ocorre com pista sobrando, e marcar
        # na linha esconderia justamente essa folga.
        if np.isfinite(result.payload_kg) and result.takeoff is not None:
            distance = result.takeoff.distance_m
            if np.isfinite(distance):
                axis.plot([result.payload_kg], [distance], marker="*",
                          markersize=13, color=color(i), zorder=5)

    axis.axhline(runway_m, color="#B22222", linestyle="--", linewidth=1.2,
                 label=f"pista disponível ({runway_m:.0f} m)")
    axis.set_xlabel("Carga útil [kg]")
    axis.set_ylabel("Distância de decolagem [m]")
    axis.set_ylim(0, runway_m * 2.0)
    axis.set_title("Distância de decolagem × carga\n(★ = carga máxima de cada perfil)")
    axis.legend(loc="upper left", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_takeoff_forces(
    result: PayloadResult,
    destination: Path | str,
    stem: Optional[str] = None,
    obstacle_height_m: float = 0.0,
    runway_m: float = 0.0,
) -> Optional[Path]:
    """Trajetória de decolagem na carga máxima.

    O gráfico responde à pergunta que o critério de decolagem faz: a aeronave
    alcança a altura do obstáculo **antes** do fim da pista? E mostra onde o
    esforço foi gasto — quanto de pista na aceleração até a rotação, e quanto
    entre a rotação e o obstáculo.
    """
    apply_style()
    run = result.takeoff
    if run is None or not run.history:
        return None

    data = run.to_arrays()
    name = stem or f"{result.profile}_decolagem"

    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(8.0, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]},
    )

    top.plot(data["x"], data["z"], color=color(0), lw=2.0)
    if obstacle_height_m > 0:
        top.axhline(obstacle_height_m, color="#B22222", linestyle="--", lw=1.2,
                    label=f"obstáculo ({obstacle_height_m:.2f} m)")
    if runway_m > 0:
        top.axvline(runway_m, color="#444444", linestyle=":", lw=1.2,
                    label=f"fim da pista ({runway_m:.0f} m)")
    if np.isfinite(run.ground_roll_m):
        top.axvline(run.ground_roll_m, color="#2CA02C", linestyle="-.", lw=1.0,
                    label=f"rotação ({run.ground_roll_m:.1f} m)")
    top.set_ylabel("Altura [m]")
    top.set_title(
        f"{result.profile}: decolagem com {result.payload_kg:.2f} kg de carga"
    )
    top.legend(loc="upper left", fontsize=8)

    middle.plot(data["x"], data["velocidade"], color=color(2), lw=1.6,
                label="velocidade")
    if np.isfinite(run.rotation_speed_ms):
        middle.axhline(run.rotation_speed_ms, color="#888888", linestyle=":",
                       label=f"V de rotação ({run.rotation_speed_ms:.1f} m/s)")
    middle.set_ylabel("Velocidade [m/s]")
    middle.legend(loc="lower right", fontsize=8)

    bottom.plot(data["x"], data["alpha"], color=color(3), lw=1.6, label="α")
    bottom.plot(data["x"], data["pitch"], color=color(1), lw=1.2,
                linestyle="--", label="atitude")
    bottom.plot(data["x"], data["gamma"], color=color(4), lw=1.2,
                linestyle=":", label="trajetória γ")
    bottom.set_xlabel("Distância percorrida [m]")
    bottom.set_ylabel("Ângulo [°]")
    bottom.legend(loc="upper left", fontsize=8, ncol=3)

    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{name}.png")


def plot_payload_vs_aero(
    results: Sequence[PayloadResult],
    metrics: dict,
    destination: Path | str,
    metric: str = "CL_CDref",
    stem: str = "carga_vs_aerodinamica",
) -> Optional[Path]:
    """Carga útil × métrica aerodinâmica clássica.

    O gráfico que justifica o módulo existir. Se os pontos não se alinharem, a
    métrica aerodinâmica que orientava a escolha **não** é um bom substituto
    para a pontuação — e o ranking por ela estava escolhendo o perfil errado.
    """
    apply_style()
    points = [
        (r, metrics.get(r.profile, {}).get(metric))
        for r in results
        if np.isfinite(r.payload_kg)
    ]
    points = [(r, v) for r, v in points if v is not None and np.isfinite(v)]
    if len(points) < 3:
        return None

    x = np.array([v for _, v in points])
    y = np.array([r.payload_kg for r, _ in points])

    figure, axis = plt.subplots(figsize=(7.0, 5.2))
    axis.scatter(x, y, s=70, color=color(0), zorder=3, alpha=0.85)
    for (result, value) in points:
        axis.annotate(result.profile[:16], (value, result.payload_kg),
                      textcoords="offset points", xytext=(6, 4), fontsize=8)

    if x.size >= 3 and np.ptp(x) > 0:
        correlation = float(np.corrcoef(x, y)[0, 1])
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 50)
        axis.plot(grid, slope * grid + intercept, color="#AAAAAA",
                  linestyle="--", lw=1.0)
        axis.set_title(
            f"Carga útil × {metric}\ncorrelação de Pearson = {correlation:.2f}"
        )
    else:
        axis.set_title(f"Carga útil × {metric}")

    axis.set_xlabel(metric)
    axis.set_ylabel("Carga útil máxima [kg]")
    return save_figure(figure, Path(destination) / f"{stem}.png")

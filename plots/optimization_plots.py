"""Gráficos do módulo de otimização."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from core.logging_setup import get_logger
from plots.style import apply_style, color, save_figure, truncate

logger = get_logger(__name__)


def plot_optimization_summary(
    result,  # OptimizationResult; anotação evita import circular
    destination: Path | str,
    stem: Optional[str] = None,
) -> Path:
    """Painel consolidado da otimização de um perfil.

    Reúne em uma figura: geometria original × otimizada, as quatro polares e a
    evolução da função objetivo — o resumo que o projetista precisa para
    aprovar ou rejeitar o resultado de uma só olhada.

    Args:
        result: :class:`~optimizer.optimizer.OptimizationResult`.
        destination: Pasta de destino.
        stem: Nome do arquivo; padrão ``<perfil>_optimization``.

    Returns:
        Caminho do arquivo.
    """
    apply_style()
    name = stem or f"{result.profile}_optimization"
    figure = plt.figure(figsize=(12.0, 8.0))
    grid = figure.add_gridspec(3, 2, height_ratios=[1.0, 1.3, 1.3], hspace=0.42, wspace=0.25)

    # --- geometria -------------------------------------------------------- #
    axis = figure.add_subplot(grid[0, :])
    axis.plot(result.original.x, result.original.y, color=color(0), label="original")
    axis.plot(
        result.optimized.x, result.optimized.y,
        color=color(1), linestyle="--", label="otimizado",
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_title(f"{result.profile}: geometria original × otimizada")
    axis.set_ylabel("y/c")
    axis.legend(loc="best", ncol=2)

    # --- polares ---------------------------------------------------------- #
    panels = [
        (grid[1, 0], "CL", r"$C_L$"),
        (grid[1, 1], "CD", r"$C_D$"),
        (grid[2, 0], "CM", r"$C_M$"),
        (grid[2, 1], "CL_CD", r"$C_L/C_D$"),
    ]
    for cell, key, ylabel in panels:
        axis = figure.add_subplot(cell)
        for i, (polar, label) in enumerate(
            ((result.original_polar, "original"), (result.optimized_polar, "otimizado"))
        ):
            if polar is None or polar.status == "failed" or polar.n_points < 2:
                continue
            y = polar.cl_cd if key == "CL_CD" else polar.data.get(key)
            if y is None or not np.any(np.isfinite(y)):
                continue
            axis.plot(
                polar.alpha, y, color=color(i),
                linestyle="-" if i == 0 else "--", label=label,
            )
        axis.set_xlabel(r"$\alpha$ [graus]")
        axis.set_ylabel(ylabel)
        if key == "CM":
            axis.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(loc="best", fontsize=8)

    return save_figure(figure, Path(destination) / f"{name}.png")


def plot_convergence(
    result,  # OptimizationResult
    destination: Path | str,
    stem: Optional[str] = None,
) -> Path:
    """Evolução da função objetivo ao longo das avaliações.

    Mostra cada avaliação (pontos) e o melhor valor acumulado (linha), separando
    candidatos viáveis de inviáveis — que é a informação diagnóstica mais útil
    quando a otimização não progride.
    """
    apply_style()
    name = stem or f"{result.profile}_convergencia"
    figure, axis = plt.subplots(figsize=(8.0, 4.6))

    if not result.history:
        axis.text(0.5, 0.5, "sem histórico de avaliações", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{name}.png")

    idx = np.array([h.index for h in result.history])
    values = np.array([h.objective for h in result.history])
    feasible = np.array([h.feasible for h in result.history])

    # Recorta a escala: penalizações de falha são ordens de grandeza maiores e
    # achatariam a região de interesse.
    finite = values[np.isfinite(values)]
    if finite.size:
        upper = float(np.percentile(finite[finite < np.inf], 90))
        lower = float(np.min(finite))
        margin = max(abs(upper - lower) * 0.15, 1e-3)
        axis.set_ylim(lower - margin, upper + margin)

    axis.scatter(idx[feasible], values[feasible], s=12, color=color(0),
                 alpha=0.55, label="candidatos viáveis")
    if np.any(~feasible):
        axis.scatter(idx[~feasible], values[~feasible], s=12, color=color(1),
                     alpha=0.35, marker="x", label="inviáveis / não convergidos")

    best_idx, best_curve = result.objective_curve()
    axis.plot(best_idx, best_curve, color=color(2), linewidth=2.0, label="melhor acumulado")

    if np.isfinite(result.initial_objective):
        axis.axhline(
            result.initial_objective, color="#888888", linestyle="--",
            linewidth=1.0, label="perfil original",
        )

    axis.set_xlabel("Avaliação")
    axis.set_ylabel("Função objetivo J (minimizar)")
    axis.set_title(f"{result.profile}: convergência da otimização")
    axis.legend(loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{name}.png")


def plot_gains(
    results: Sequence,  # Sequence[OptimizationResult]
    destination: Path | str,
    stem: str = "ganhos_otimizacao",
    metrics: Sequence[str] = ("CLmax", "CLref", "CDref", "CL_CDref", "alpha_stall"),
) -> Path:
    """Ganhos percentuais por métrica, comparando todos os perfis otimizados."""
    apply_style()
    valid = [r for r in results if r.succeeded]
    if not valid:
        logger.warning("Nenhuma otimização bem-sucedida para plotar ganhos.")
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "nenhuma otimização bem-sucedida", ha="center", va="center")
        return save_figure(figure, Path(destination) / f"{stem}.png")

    names = [r.profile for r in valid]
    x = np.arange(len(names))
    width = 0.8 / max(1, len(metrics))

    figure, axis = plt.subplots(figsize=(max(7.0, 1.3 * len(names) + 2), 4.6))
    for j, metric in enumerate(metrics):
        values = [float(r.gains.get(metric, np.nan)) for r in valid]
        axis.bar(x + j * width, values, width=width, label=metric, color=color(j))

    axis.axhline(0.0, color="#333333", linewidth=0.9)
    axis.set_xticks(x + width * (len(metrics) - 1) / 2)
    axis.set_xticklabels(truncate(names, 16), rotation=20, ha="right")
    axis.set_ylabel("Ganho [%] (positivo = melhora)")
    axis.set_title("Ganhos da otimização por métrica")
    axis.legend(ncol=min(len(metrics), 5), loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_pareto_front(
    result,  # OptimizationResult
    objective_labels: Sequence[str],
    destination: Path | str,
    stem: Optional[str] = None,
) -> Optional[Path]:
    """Fronteira de Pareto (apenas quando o NSGA-II foi usado com 2 objetivos)."""
    if not result.pareto_front or len(objective_labels) < 2:
        return None

    apply_style()
    name = stem or f"{result.profile}_pareto"
    objectives = np.array([s.objectives for s in result.pareto_front])

    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    # Objetivos internos são "perda"; converte para "melhoria %" na exibição.
    axis.scatter(-objectives[:, 0] * 100, -objectives[:, 1] * 100,
                 s=32, color=color(0), alpha=0.85)
    axis.set_xlabel(f"melhoria em {objective_labels[0]} [%]")
    axis.set_ylabel(f"melhoria em {objective_labels[1]} [%]")
    axis.set_title(f"{result.profile}: fronteira de Pareto ({len(result.pareto_front)} soluções)")
    axis.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")
    axis.axvline(0.0, color="#888888", linewidth=0.8, linestyle=":")
    return save_figure(figure, Path(destination) / f"{name}.png")

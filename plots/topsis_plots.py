"""Gráficos do TOPSIS: ranking, pesos, estabilidade e influência dos critérios."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from core.logging_setup import get_logger
from plots.style import apply_style, color, save_figure, truncate
from topsis.sensitivity import SensitivityResult
from topsis.topsis import TopsisResult

logger = get_logger(__name__)


def plot_ranking(
    result: TopsisResult,
    destination: Path | str,
    stem: str = "topsis_ranking",
    top_n: int = 20,
) -> Path:
    """Barras horizontais do score TOPSIS, do melhor para o pior.

    Args:
        result: Resultado do TOPSIS.
        destination: Pasta de destino.
        stem: Nome do arquivo.
        top_n: Número máximo de perfis exibidos.

    Returns:
        Caminho do arquivo.
    """
    apply_style()
    rows = result.ranking()[:top_n]
    names = [str(r["profile"]) for r in rows][::-1]
    scores = [float(r["topsis_score"]) for r in rows][::-1]
    feasible = [bool(r["feasible"]) for r in rows][::-1]

    height = max(3.0, 0.34 * len(names) + 1.2)
    figure, axis = plt.subplots(figsize=(7.6, height))
    colors = [color(0) if f else "#C0C0C0" for f in feasible]
    axis.barh(range(len(names)), scores, color=colors)
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(truncate(names, 24))
    axis.set_xlabel("Coeficiente de proximidade (score TOPSIS)")
    axis.set_title("Ranking TOPSIS")
    axis.set_xlim(0.0, max(1.0, max(scores) * 1.12) if scores else 1.0)

    for i, (score, ok) in enumerate(zip(scores, feasible)):
        label = f"{score:.3f}" + ("" if ok else "  (inviável)")
        axis.text(score + 0.01, i, label, va="center", fontsize=8)

    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_weights(
    result: TopsisResult,
    destination: Path | str,
    stem: str = "topsis_pesos",
) -> Path:
    """Compara os pesos do especialista, estatísticos e finais."""
    apply_style()
    detail = result.weight_detail
    criteria = result.criteria
    series = [("final", result.weights.tolist(), color(0))]
    if "expert" in detail:
        series.insert(0, ("especialista", list(detail["expert"]), color(1)))  # type: ignore[arg-type]
    for key, label in (("critic", "CRITIC"), ("entropy", "entropia")):
        if key in detail:
            series.insert(1, (label, list(detail[key]), color(2)))  # type: ignore[arg-type]

    x = np.arange(len(criteria))
    width = 0.8 / max(1, len(series))
    figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * len(criteria) + 2), 4.2))
    for i, (label, values, col) in enumerate(series):
        axis.bar(x + i * width, values, width=width, label=label, color=col)

    axis.set_xticks(x + width * (len(series) - 1) / 2)
    axis.set_xticklabels(truncate(criteria, 14), rotation=20, ha="right")
    axis.set_ylabel("Peso")
    axis.set_title(f"Pesos dos critérios (método: {detail.get('method', 'n/d')})")
    axis.legend(loc="best")
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_criteria_contribution(
    result: TopsisResult,
    destination: Path | str,
    stem: str = "topsis_contribuicao",
    top_n: int = 8,
) -> Path:
    """Contribuição de cada critério para a distância à solução ideal.

    Mostra, para os melhores perfis, quanto cada critério contribui para a
    distância :math:`S^{+}`. Um perfil bem colocado por um único critério
    aparece com uma barra dominante, o que é um alerta de decisão frágil.
    """
    apply_style()
    rows = result.ranking()[:top_n]
    names = [str(r["profile"]) for r in rows]
    indices = [result.alternatives.index(n) for n in names]

    contributions = np.abs(result.weighted_matrix[indices] - result.ideal)
    totals = contributions.sum(axis=1, keepdims=True)
    fractions = np.divide(
        contributions, np.where(totals < 1e-12, 1.0, totals)
    )

    figure, axis = plt.subplots(figsize=(max(6.5, 0.9 * len(names) + 2), 4.4))
    bottom = np.zeros(len(names))
    for j, criterion in enumerate(result.criteria):
        axis.bar(
            range(len(names)), fractions[:, j], bottom=bottom,
            label=criterion, color=color(j),
        )
        bottom += fractions[:, j]

    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(truncate(names, 14), rotation=25, ha="right")
    axis.set_ylabel("Fração da distância à solução ideal")
    axis.set_title("Contribuição de cada critério (menor = melhor no critério)")
    axis.legend(ncol=2, loc="upper right", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_weight_sensitivity(
    sensitivity: SensitivityResult,
    destination: Path | str,
    stem: str = "sensibilidade_pesos",
    top_n: int = 10,
) -> List[Path]:
    """Gráficos de estabilidade do ranking frente à variação dos pesos.

    Produz duas figuras: frequências de Top 1/3/5 e a dispersão das posições
    (média com barras de desvio e faixa melhor–pior).

    Args:
        sensitivity: Resultado da análise de sensibilidade.
        destination: Pasta de destino.
        stem: Prefixo dos arquivos.
        top_n: Perfis exibidos.

    Returns:
        Lista de arquivos escritos.
    """
    apply_style()
    rows = sensitivity.table()[:top_n]
    names = [str(r["profile"]) for r in rows]
    written: List[Path] = []

    # --- frequências de aparição no topo --------------------------------- #
    x = np.arange(len(names))
    width = 0.26
    figure, axis = plt.subplots(figsize=(max(6.5, 0.95 * len(names) + 2), 4.4))
    for i, (key, label) in enumerate(
        (("top1_frequency", "Top 1"), ("top3_frequency", "Top 3"), ("top5_frequency", "Top 5"))
    ):
        axis.bar(
            x + i * width, [float(r[key]) * 100 for r in rows],
            width=width, label=label, color=color(i),
        )
    axis.set_xticks(x + width)
    axis.set_xticklabels(truncate(names, 14), rotation=25, ha="right")
    axis.set_ylabel("Frequência [%]")
    axis.set_ylim(0, 105)
    axis.set_title(
        f"Estabilidade do ranking — {sensitivity.n_samples} combinações de pesos "
        f"(Kendall-τ médio = {sensitivity.kendall_tau_mean:.3f})"
    )
    axis.legend(loc="best")
    written.append(save_figure(figure, Path(destination) / f"{stem}_frequencias.png"))

    # --- dispersão das posições ------------------------------------------- #
    figure, axis = plt.subplots(figsize=(max(6.5, 0.95 * len(names) + 2), 4.4))
    means = np.array([float(r["mean_rank"]) for r in rows])
    stds = np.array([float(r["std_rank"]) for r in rows])
    best = np.array([float(r["best_rank"]) for r in rows])
    worst = np.array([float(r["worst_rank"]) for r in rows])

    axis.vlines(x, best, worst, color="#CCCCCC", linewidth=6, label="faixa melhor–pior")
    axis.errorbar(
        x, means, yerr=stds, fmt="o", color=color(0), capsize=4,
        label="posição média ± desvio",
    )
    axis.set_xticks(x)
    axis.set_xticklabels(truncate(names, 14), rotation=25, ha="right")
    axis.set_ylabel("Posição no ranking")
    axis.invert_yaxis()
    axis.set_title("Dispersão da posição sob variação dos pesos")
    axis.legend(loc="best")
    written.append(save_figure(figure, Path(destination) / f"{stem}_dispersao.png"))

    return written


def plot_weight_influence(
    sensitivity: SensitivityResult,
    destination: Path | str,
    stem: str = "influencia_pesos",
    top_n: int = 6,
) -> Path:
    """Posição dos melhores perfis em função do peso de cada critério.

    Para cada critério, ordena as amostras pelo peso daquele critério e traça a
    posição média móvel dos perfis mais bem colocados. Revela qual critério é
    responsável por eventuais trocas de liderança.
    """
    apply_style()
    rows = sensitivity.table()[:top_n]
    names = [str(r["profile"]) for r in rows]
    indices = [sensitivity.alternatives.index(n) for n in names]
    criteria = sensitivity.criteria

    n_cols = min(3, len(criteria))
    n_rows = int(np.ceil(len(criteria) / n_cols))
    figure, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 3.2 * n_rows), squeeze=False
    )

    for j, criterion in enumerate(criteria):
        axis = axes[j // n_cols][j % n_cols]
        weights = sensitivity.weight_samples[:, j]
        order = np.argsort(weights)
        sorted_weights = weights[order]
        # Agrupa em faixas para reduzir ruído visual.
        n_bins = min(12, max(3, len(sorted_weights) // 12))
        edges = np.linspace(sorted_weights[0], sorted_weights[-1] + 1e-12, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for k, (name, idx) in enumerate(zip(names, indices)):
            ranks = sensitivity.rank_matrix[order, idx]
            means = [
                float(np.mean(ranks[(sorted_weights >= edges[b]) & (sorted_weights < edges[b + 1])]))
                if np.any((sorted_weights >= edges[b]) & (sorted_weights < edges[b + 1]))
                else np.nan
                for b in range(n_bins)
            ]
            axis.plot(centers, means, marker="o", markersize=3, color=color(k), label=name)
        axis.set_title(criterion, fontsize=10)
        axis.set_xlabel("peso")
        axis.set_ylabel("posição média")
        axis.invert_yaxis()

    for j in range(len(criteria), n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=min(len(names), 4))
    figure.suptitle("Influência do peso de cada critério sobre o ranking")
    figure.tight_layout(rect=(0, 0.08, 1, 0.96))
    return save_figure(figure, Path(destination) / f"{stem}.png")

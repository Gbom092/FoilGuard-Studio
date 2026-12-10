"""Estilo comum e utilidades dos gráficos.

O backend ``Agg`` é forçado porque toda a geração de figuras ocorre fora da
thread principal (worker da GUI ou processo de lote): backends interativos não
são *thread-safe* e travariam a interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from core.logging_setup import get_logger  # noqa: E402

logger = get_logger(__name__)

#: Paleta qualitativa segura para daltonismo (Okabe-Ito).
PALETTE: List[str] = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#000000",
]

#: Resolução padrão das figuras salvas.
DPI = 140

BASE_RC = {
    "figure.dpi": 110,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "figure.autolayout": False,
}


def apply_style() -> None:
    """Aplica o estilo global (idempotente)."""
    plt.rcParams.update(BASE_RC)


def color(index: int) -> str:
    """Cor da paleta pelo índice, com repetição cíclica."""
    return PALETTE[index % len(PALETTE)]


def save_figure(figure: Figure, path: Path | str, close: bool = True) -> Path:
    """Salva uma figura criando o diretório se necessário.

    Args:
        figure: Figura do matplotlib.
        path: Caminho de destino (a extensão define o formato).
        close: Fecha a figura após salvar (evita vazamento de memória em lote).

    Returns:
        O caminho escrito.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, bbox_inches="tight")
    if close:
        plt.close(figure)
    logger.debug("Gráfico salvo: %s", target.name)
    return target


def truncate(labels: Sequence[str], length: int = 18) -> List[str]:
    """Encurta rótulos longos para caberem nos eixos."""
    return [
        label if len(label) <= length else label[: length - 1] + "…" for label in labels
    ]

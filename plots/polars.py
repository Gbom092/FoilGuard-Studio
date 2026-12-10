"""Gráficos de polares e de geometria."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from core.logging_setup import get_logger
from plots.style import apply_style, color, save_figure, truncate
from xfoil.geometry import Airfoil
from xfoil.polar import Polar

logger = get_logger(__name__)


def plot_polar_set(
    polars: Mapping[str, Polar],
    destination: Path | str,
    stem: str = "polares",
    highlight: Optional[Sequence[str]] = None,
    max_curves: int = 12,
) -> List[Path]:
    """Gera o conjunto de gráficos de polar: CL, CD, CM e CL/CD versus alpha.

    Args:
        polars: Polares por perfil.
        destination: Pasta de destino.
        stem: Prefixo dos arquivos.
        highlight: Perfis a destacar; os demais são desenhados em cinza claro.
        max_curves: Número máximo de curvas por figura, para manter a leitura.

    Returns:
        Lista de arquivos escritos.
    """
    apply_style()
    valid = {n: p for n, p in polars.items() if p.status != "failed" and p.n_points > 2}
    if not valid:
        logger.warning("Nenhuma polar válida para plotar.")
        return []

    selected = list(highlight) if highlight else []
    others = [n for n in valid if n not in selected]
    order = selected + others[: max(0, max_curves - len(selected))]

    panels = [
        ("CL", "CL", r"$C_L$", f"{stem}_CL_alpha"),
        ("CD", "CD", r"$C_D$", f"{stem}_CD_alpha"),
        ("CM", "CM", r"$C_M$", f"{stem}_CM_alpha"),
        ("CL_CD", "CL/CD", r"$C_L/C_D$", f"{stem}_CLCD_alpha"),
    ]

    written: List[Path] = []
    for key, _, ylabel, filename in panels:
        figure, axis = plt.subplots(figsize=(7.0, 4.6))
        for i, name in enumerate(order):
            polar = valid[name]
            y = polar.cl_cd if key == "CL_CD" else polar.data.get(key)
            if y is None or not np.any(np.isfinite(y)):
                continue
            emphasised = not selected or name in selected
            axis.plot(
                polar.alpha, y,
                color=color(i) if emphasised else "#BBBBBB",
                linewidth=1.8 if emphasised else 1.0,
                alpha=1.0 if emphasised else 0.6,
                label=name if emphasised else None,
                zorder=3 if emphasised else 1,
            )
        axis.set_xlabel(r"$\alpha$ [graus]")
        axis.set_ylabel(ylabel)
        axis.set_title(f"{ylabel} × ângulo de ataque")
        if key == "CM":
            axis.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(ncol=2, loc="best")
        written.append(save_figure(figure, Path(destination) / f"{filename}.png"))

    written.append(_plot_drag_polar(valid, order, selected, destination, stem))
    return written


def _plot_drag_polar(
    polars: Mapping[str, Polar],
    order: Sequence[str],
    selected: Sequence[str],
    destination: Path | str,
    stem: str,
) -> Path:
    """Polar de arrasto clássica ``CL × CD``."""
    figure, axis = plt.subplots(figsize=(6.0, 5.2))
    for i, name in enumerate(order):
        polar = polars[name]
        emphasised = not selected or name in selected
        axis.plot(
            polar.cd, polar.cl,
            color=color(i) if emphasised else "#BBBBBB",
            linewidth=1.8 if emphasised else 1.0,
            label=name if emphasised else None,
        )
    axis.set_xlabel(r"$C_D$")
    axis.set_ylabel(r"$C_L$")
    axis.set_title("Polar de arrasto")
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend(loc="best", ncol=2)
    return save_figure(figure, Path(destination) / f"{stem}_polar_arrasto.png")


def plot_geometries(
    airfoils: Sequence[Airfoil],
    destination: Path | str,
    stem: str = "geometrias",
    title: str = "Comparação de geometrias",
) -> Path:
    """Sobrepõe geometrias de perfis em escala real.

    Args:
        airfoils: Perfis a desenhar.
        destination: Pasta de destino.
        stem: Nome do arquivo.
        title: Título da figura.

    Returns:
        Caminho do arquivo escrito.
    """
    apply_style()
    figure, axis = plt.subplots(figsize=(8.0, 3.0))
    for i, airfoil in enumerate(airfoils):
        axis.plot(
            airfoil.x, airfoil.y,
            color=color(i), linewidth=1.5, label=airfoil.name,
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("x/c")
    axis.set_ylabel("y/c")
    axis.set_title(title)
    axis.legend(loc="best", ncol=2)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_geometry_difference(
    reference: Airfoil,
    modified: Airfoil,
    destination: Path | str,
    stem: str,
    title: str = "Geometria de referência × modificada",
    amplify: float = 1.0,
) -> Path:
    """Compara duas geometrias e mostra a diferença ampliada.

    Args:
        reference: Perfil de referência.
        modified: Perfil modificado.
        destination: Pasta de destino.
        stem: Nome do arquivo.
        title: Título.
        amplify: Fator de ampliação do painel inferior; 1.0 mantém a escala.

    Returns:
        Caminho do arquivo.
    """
    apply_style()
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 5.2), gridspec_kw={"height_ratios": [2, 1]}
    )

    top.plot(reference.x, reference.y, color=color(0), label=reference.name)
    top.plot(modified.x, modified.y, color=color(1), linestyle="--", label=modified.name)
    top.set_aspect("equal", adjustable="datalim")
    top.set_ylabel("y/c")
    top.set_title(title)
    top.legend(loc="best")

    xs, t_ref, camber_ref = reference.thickness_distribution(200)
    _, t_mod, camber_mod = modified.thickness_distribution(200)
    upper_delta = (camber_mod + t_mod / 2) - (camber_ref + t_ref / 2)
    lower_delta = (camber_mod - t_mod / 2) - (camber_ref - t_ref / 2)

    bottom.plot(xs, upper_delta * amplify, color=color(2), label="extradorso")
    bottom.plot(xs, lower_delta * amplify, color=color(3), label="intradorso")
    bottom.axhline(0.0, color="#888888", linewidth=0.8)
    bottom.set_xlabel("x/c")
    bottom.set_ylabel(
        r"$\Delta y/c$" + (f" (×{amplify:g})" if amplify != 1.0 else "")
    )
    bottom.legend(loc="best", ncol=2)

    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")

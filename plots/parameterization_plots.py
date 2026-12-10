"""Parametrização geométrica do otimizador: forma do perfil e pontos de controle."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from optimizer.geometry_parameterization import bernstein_matrix, class_function
from plots.style import PALETTE, apply_style, save_figure

C_UPPER = PALETTE[0]
C_LOWER = PALETTE[1]
C_OPT = PALETTE[2]

_PSI = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 400)))


def _surfaces(airfoil):
    upper, lower = airfoil.surfaces()
    return upper, lower


def _frame_geo(ax, legend: bool = True) -> None:
    """Eixo da geometria em escala real (razão de aspecto 1:1)."""
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.03, 1.03)
    y0, y1 = ax.get_ylim()
    pad = 0.08 * (y1 - y0)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    if legend:
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=5, frameon=False)


def _cst_surface(coeffs: np.ndarray, order: int, te_half: float, psi=_PSI) -> np.ndarray:
    return class_function(psi) * (bernstein_matrix(psi, order) @ coeffs) + psi * te_half


def _influence_peaks(order: int) -> np.ndarray:
    """Posição ψ onde cada termo C(ψ)·B_i(ψ) é máximo: onde o coeficiente atua."""
    psi = np.linspace(1e-4, 1 - 1e-4, 4000)
    basis = class_function(psi)[:, None] * bernstein_matrix(psi, order)
    return psi[np.argmax(basis, axis=0)], basis.max(axis=0)


def _build_cst(ax_geo, ax_su, ax_sl, airfoil, info, optimized_vector=None, optimized=None,
               legend: bool = True):
    order = int(info["order"])
    n = order + 1
    seed = np.asarray(info["seed"], float)
    bounds = np.asarray(info["bounds"], float)
    te_half = 0.5 * float(info.get("te_thickness", 0.0))
    opt = np.asarray(optimized_vector, float) if optimized_vector is not None else None

    up, lo = _surfaces(airfoil)
    ax_geo.plot(up[:, 0], up[:, 1], color="#999999", lw=0.9, label="perfil original (.dat)")
    ax_geo.plot(lo[:, 0], lo[:, 1], color="#999999", lw=0.9)
    ax_geo.plot(_PSI, _cst_surface(seed[:n], order, te_half), color="#222222", lw=0.7, ls="--",
                label=f"ajuste CST (RMS {info.get('rms', np.nan):.1e} c)")
    ax_geo.plot(_PSI, _cst_surface(seed[n:], order, -te_half), color="#222222", lw=0.7, ls="--")
    if opt is not None:
        ax_geo.plot(_PSI, _cst_surface(opt[:n], order, te_half), color=C_OPT, lw=1.0,
                    label="otimizado")
        ax_geo.plot(_PSI, _cst_surface(opt[n:], order, -te_half), color=C_OPT, lw=1.0)

    peaks, peak_val = _influence_peaks(order)
    for surf, sl, col, sign in (("extradorso", slice(0, n), C_UPPER, 1), ("intradorso", slice(n, 2 * n), C_LOWER, -1)):
        a0 = seed[sl]
        y0 = _cst_surface(a0, order, sign * te_half, peaks)
        lo_b, hi_b = bounds[sl, 0], bounds[sl, 1]
        # Faixa que a superfície pode varrer naquele ponto mexendo só A_i.
        ax_geo.vlines(peaks, y0 + peak_val * (lo_b - a0), y0 + peak_val * (hi_b - a0), color=col,
                      lw=3, alpha=0.25)
        ax_geo.plot(peaks, y0, "o", mfc="white", mec=col, mew=1.1, ms=4.5,
                    label=f"pontos de controle, {surf}")
        for i, (px, py) in enumerate(zip(peaks, y0)):
            ax_geo.annotate(f"A{i}", (px, py), xytext=(0, 6 * sign - (4 if sign < 0 else 0)),
                            textcoords="offset points", ha="center", fontsize=6, color=col)
        if opt is not None:
            y1 = _cst_surface(opt[sl], order, sign * te_half, peaks)
            ax_geo.plot(peaks, y1, "o", color=col, ms=3.8)
            for px, ya, yb in zip(peaks, y0, y1):
                if abs(yb - ya) > 2e-4:
                    ax_geo.annotate("", xy=(px, yb), xytext=(px, ya),
                                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    _frame_geo(ax_geo, legend)
    if legend:
        ax_geo.set_title("Forma do perfil e pontos de controle CST (cada ponto fica onde o "
                         "coeficiente Aᵢ mais atua; faixa = o que ele pode mover dentro dos limites)",
                         fontsize=9)

    # Espaço da função de forma: polígono de controle exato de Bernstein.
    xi = np.arange(n) / order
    for ax, sl, col, name in ((ax_su, slice(0, n), C_UPPER, "extradorso"),
                              (ax_sl, slice(n, 2 * n), C_LOWER, "intradorso")):
        a0 = seed[sl]
        ax.plot(_PSI, bernstein_matrix(_PSI, order) @ a0, color="#222222", ls="--", lw=1.2,
                label="S(ψ) de partida")
        ax.plot(xi, a0, "o--", color=col, mfc="white", mew=1.6, lw=1.0, label="polígono de partida")
        ax.vlines(xi, bounds[sl, 0], bounds[sl, 1], color=col, lw=5, alpha=0.22, label="limites de busca")
        if opt is not None:
            ax.plot(_PSI, bernstein_matrix(_PSI, order) @ opt[sl], color=C_OPT, lw=1.8,
                    label="S(ψ) otimizada")
            ax.plot(xi, opt[sl], "o-", color=col, lw=1.4, label="polígono otimizado")
        for i, (x, a) in enumerate(zip(xi, a0)):
            ax.annotate(f"A{i}", (x, a), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xlabel("ψ = x/c")
        ax.set_ylabel("S(ψ) = y / [√ψ (1−ψ)]")
        ax.set_title(f"Função de forma e polígono de controle, {name}", fontsize=9)
        ax.legend(fontsize=7)


def _build_hh(ax_geo, ax_amp, airfoil, info, optimized_vector=None, optimized=None,
              legend: bool = True):
    centers = np.asarray(info["centers"], float)
    nb = int(info["n_bumps"])
    bounds = np.asarray(info["bounds"], float)
    opt = np.asarray(optimized_vector, float) if optimized_vector is not None else np.zeros(2 * nb)
    up, lo = _surfaces(airfoil)
    ax_geo.plot(up[:, 0], up[:, 1], color="#222222", lw=0.9, label="perfil de partida")
    ax_geo.plot(lo[:, 0], lo[:, 1], color="#222222", lw=0.9)
    if optimized is not None:
        ou, ol = _surfaces(optimized)
        ax_geo.plot(ou[:, 0], ou[:, 1], color=C_OPT, lw=1.0, label="otimizado")
        ax_geo.plot(ol[:, 0], ol[:, 1], color=C_OPT, lw=1.0)
    amp = float(np.max(np.abs(bounds))) or 1.0
    for surf, part, sl, col in (("extradorso", up, slice(0, nb), C_UPPER),
                                ("intradorso", lo, slice(nb, 2 * nb), C_LOWER)):
        order = np.argsort(part[:, 0])
        yc = np.interp(centers, part[order, 0], part[order, 1])
        ax_geo.plot(centers, yc, "s", mfc="white", mec=col, mew=1.1, ms=4.5,
                    label=f"centros das bolhas, {surf}")
        scale = 0.04 / amp
        ax_geo.vlines(centers, yc - amp * scale, yc + amp * scale, color=col, lw=4, alpha=0.22)
        for c, y, a in zip(centers, yc, opt[sl]):
            if abs(a) > 1e-9:
                ax_geo.annotate("", xy=(c, y + a * scale), xytext=(c, y),
                                arrowprops=dict(arrowstyle="->", color=col, lw=1.3))
    _frame_geo(ax_geo, legend)
    if legend:
        ax_geo.set_title("Forma do perfil e bolhas de Hicks-Henne (setas = amplitude otimizada, "
                         "ampliada; faixa = limites)", fontsize=9)

    psi = np.linspace(1e-4, 1.0, 400)
    w = float(info.get("width_exponent", 3.0))
    for c in centers:
        e = np.log(0.5) / np.log(max(c, 1e-6))
        ax_amp.plot(psi, amp * np.sin(np.pi * psi ** e) ** w, color="#BBBBBB", lw=0.8)
    ax_amp.vlines(centers, bounds[:nb, 0], bounds[:nb, 1], color="#777777", lw=6, alpha=0.18,
                  label="limites")
    ax_amp.plot(centers - 0.006, opt[:nb], "o", color=C_UPPER, label="amplitude, extradorso")
    ax_amp.plot(centers + 0.006, opt[nb:], "s", color=C_LOWER, label="amplitude, intradorso")
    ax_amp.axhline(0, color="#999999", lw=0.7)
    ax_amp.set_xlabel("x/c")
    ax_amp.set_ylabel("amplitude [c]")
    ax_amp.set_title("Amplitude de cada bolha (cinza: forma das funções-bolha)", fontsize=9)
    ax_amp.legend(fontsize=7)


def build_parameterization_figure(airfoil, info: Dict[str, object],
                                  optimized_vector: Optional[Sequence[float]] = None,
                                  optimized=None, title: str = "", compact: bool = False):
    """Figura da parametrização de um perfil (sem salvar).

    Args:
        airfoil: Perfil de partida.
        info: Resultado de :func:`optimizer.optimizer.describe_parameterization`
            ou ``OptimizationResult.param_info``.
        optimized_vector: Vetor de projeto otimizado, se houver.
        optimized: Geometria otimizada, se houver.
    """
    apply_style()
    if compact:
        # Prévia na interface: só a geometria, em escala real e traço fino.
        from matplotlib.figure import Figure

        fig = Figure(figsize=(4.0, 1.9), dpi=100)
        ax = fig.add_axes([0.10, 0.22, 0.88, 0.68])
        hidden = [fig.add_axes([0, 0, 0.001, 0.001], visible=False) for _ in range(2)]
        if info.get("kind") == "hicks_henne":
            _build_hh(ax, hidden[0], airfoil, info, optimized_vector, optimized, legend=False)
        else:
            _build_cst(ax, hidden[0], hidden[1], airfoil, info, optimized_vector, optimized,
                       legend=False)
        ax.set_title(title or airfoil.name, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
        return fig
    if info.get("kind") == "hicks_henne":
        fig = plt.figure(figsize=(12.5, 8.0))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.0], hspace=0.5)
        _build_hh(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), airfoil, info,
                  optimized_vector, optimized)
        desc = f"Hicks-Henne: {info.get('n_bumps')} bolhas por superfície, {2 * int(info.get('n_bumps', 0))} variáveis"
    else:
        fig = plt.figure(figsize=(12.5, 9.0))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.0], hspace=0.5, wspace=0.22)
        _build_cst(fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
                   airfoil, info, optimized_vector, optimized)
        order = int(info.get("order", 0))
        desc = (f"CST ordem {order}: {order + 1} coeficientes por superfície, "
                f"{2 * (order + 1)} variáveis; erro do ajuste RMS {info.get('rms', np.nan):.1e} c")
    fig.suptitle(f"{title or airfoil.name}: parametrização para a otimização ({desc})", fontsize=10)
    return fig


def plot_parameterization(airfoil, info, destination: Path | str, stem: Optional[str] = None,
                          optimized_vector=None, optimized=None) -> Path:
    fig = build_parameterization_figure(airfoil, info, optimized_vector, optimized)
    return save_figure(fig, Path(destination) / f"{stem or airfoil.name + '_parametrizacao'}.png")

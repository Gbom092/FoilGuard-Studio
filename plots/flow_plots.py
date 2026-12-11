"""Figuras do módulo de escoamento 2D (painéis e LBM-LES)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


from flow.panel import HessSmith, PanelSolution
from plots.style import PALETTE, apply_style, plt, save_figure


def plot_panel_solution(
    solver: HessSmith, solution: PanelSolution, name: str, path: Path | str
) -> Path:
    """Cp na superfície e campo de velocidade potencial com linhas de corrente."""
    apply_style()
    fig, (ax_cp, ax_f) = plt.subplots(
        2, 1, figsize=(8, 7.5), gridspec_kw={"height_ratios": [1.0, 1.35], "hspace": 0.4}
    )
    up = solution.upper
    ax_cp.plot(solution.xc[up], -solution.cp[up], color=PALETTE[0], label="extradorso")
    ax_cp.plot(solution.xc[~up], -solution.cp[~up], color=PALETTE[1], ls="--", label="intradorso")
    ax_cp.set_xlabel("x/c")
    ax_cp.set_ylabel("−Cp")
    ax_cp.set_title(
        f"{name} · α = {solution.alpha:.1f}° · CL = {solution.cl:.3f} · "
        f"CM¼ = {solution.cm_c4:.3f} (painéis, invíscido)"
    )
    ax_cp.legend()
    gx, gy = np.meshgrid(np.linspace(-0.3, 1.3, 200), np.linspace(-0.4, 0.4, 100))
    u, v = solver.velocity_field(gx, gy, solution)
    speed = np.hypot(u, v)
    mesh = ax_f.pcolormesh(gx, gy, speed, cmap="viridis", shading="auto", vmin=0,
                           vmax=float(np.nanpercentile(speed, 99.5)))
    ax_f.streamplot(gx, gy, np.nan_to_num(u), np.nan_to_num(v), color="white",
                    linewidth=0.6, density=1.4, arrowsize=0.6)
    ax_f.fill(solver.x, solver.y, color="#333333", zorder=5)
    ax_f.set_aspect("equal")
    ax_f.grid(False)
    ax_f.set_title("|V|/V∞ e linhas de corrente")
    fig.colorbar(mesh, ax=ax_f, fraction=0.03, pad=0.01)
    return save_figure(fig, path)


#: Janela padrão das figuras do LBM, em cordas.
LBM_VIEW = (-0.6, 2.4, -0.65, 0.65)


def lbm_view(tunnel) -> tuple:
    """Janela de visualização limitada ao domínio do nível grosso."""
    x0, x1, y0, y1 = tunnel.level_extents()[0]
    v = LBM_VIEW
    return (max(v[0], x0), min(v[1], x1), max(v[2], y0), min(v[3], y1))


def plot_lbm_snapshot(
    tunnel, name: str, path: Path | str, stats: Optional[Dict[str, float]] = None,
    show_levels: bool = True,
) -> Path:
    """Velocidade, vorticidade, pressão e histórico de CL/CD do túnel LBM."""
    apply_style()
    stats = stats or tunnel.averaged()
    extent = lbm_view(tunnel)
    fig = plt.figure(figsize=(8, 12))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 0.7], hspace=0.3)
    panels = [
        ("speed", "viridis", (0.0, 1.8), "|u|/U∞"),
        ("vorticity", "RdBu_r", (-12.0, 12.0), "ω·c/U∞"),
        ("pressure", "cividis", (-2.5, 1.0), "Cp"),
    ]
    axes = [fig.add_subplot(gs[k]) for k in range(3)]
    xo, yo = tunnel.outline_chord
    for ax, (key, cmap, (lo, hi), label) in zip(axes, panels):
        img = tunnel.render(key, extent, width=900)
        im = ax.imshow(img, origin="lower", cmap=plt.get_cmap(cmap).with_extremes(bad="#444444"),
                       vmin=lo, vmax=hi,
                       interpolation="bilinear", extent=extent, aspect="equal")
        ax.fill(xo, yo, color="#444444", zorder=3)
        if show_levels and tunnel.n_levels > 1:
            for lx0, lx1, ly0, ly1 in tunnel.level_extents()[1:]:
                ax.plot([lx0, lx1, lx1, lx0, lx0], [ly0, ly0, ly1, ly1, ly0],
                        color="white", lw=0.5, ls=":", alpha=0.7)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("x/c")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label=label)
    regime = (f"periódico, St = {stats['strouhal']:.2f}" if stats.get("periodic")
              else "estacionário")
    axes[0].set_title(
        f"{name} · α = {tunnel.alpha:.1f}° · Re = {tunnel.effective_reynolds:,.0f} · "
        f"CL ≈ {stats['cl']:.2f}, CD ≈ {stats['cd']:.3f} ({regime}; qualitativos)\n"
        f"{tunnel.describe()} · LES {tunnel.sgs}, colisão {tunnel.collision}", fontsize=9,
    )
    axh = fig.add_subplot(gs[3])
    if tunnel.history:
        h = np.asarray(tunnel.history)
        axh.plot(h[:, 0], h[:, 1], color=PALETTE[0], lw=1.0, label="CL")
        axh.plot(h[:, 0], h[:, 2], color=PALETTE[1], lw=1.0, ls="--", label="CD")
        if np.isfinite(stats["cl"]):
            axh.axhline(stats["cl"], color=PALETTE[0], lw=0.8, ls=":")
            axh.axhline(stats["cd"], color=PALETTE[1], lw=0.8, ls=":")
        axh.legend(ncol=2, loc="upper right")
    axh.set_xlabel("travessias da corda (t·U/c)")
    axh.set_title("Histórico; pontilhado = média sobre ciclos completos", fontsize=9)
    return save_figure(fig, path)


def plot_rans_polar(points, name: str, reynolds: float, path: Path | str) -> Path:
    """Polar RANS (OpenFOAM): CL(α), CD(α), polar de arrasto e CM(α)."""
    apply_style()
    a = np.array([p.alpha for p in points])
    cl = np.array([p.cl for p in points])
    cd = np.array([p.cd for p in points])
    cm = np.array([p.cm for p in points])
    ok = np.array([p.status in ("convergiu", "média estável", "limite de iterações") for p in points])
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for axis, (xv, yv, xl, yl) in zip(ax.ravel(), (
        (a, cl, "α [°]", "CL"), (a, cd, "α [°]", "CD"),
        (cd, cl, "CD", "CL"), (a, cm, "α [°]", "CM¼"),
    )):
        axis.plot(xv[ok], yv[ok], color=PALETTE[0], marker="o", ms=4, label="convergido")
        if np.any(~ok):
            axis.plot(xv[~ok], yv[~ok], color=PALETTE[1], marker="x", ms=6, ls="none",
                      label="oscilante / não convergido")
        axis.set_xlabel(xl)
        axis.set_ylabel(yl)
    ax[0, 0].legend()
    fig.suptitle(f"{name} · RANS k-ω SST γ-Reθ · Re = {reynolds:,.0f}".replace(",", "."), fontsize=11)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_lbm_polar(points, name: str, reynolds: float, path: Path | str) -> Path:
    """Polar LBM: CL(α), CD(α), polar de arrasto e Strouhal/amplitude."""
    apply_style()
    pts = [p for p in points if p.usable]
    a = np.array([p.alpha for p in pts])
    cl = np.array([p.cl for p in pts])
    cd = np.array([p.cd for p in pts])
    amp = np.array([p.cl_amplitude for p in pts])
    ok = np.array([p.converged for p in pts], dtype=bool)
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for axis, (xv, yv, xl, yl) in zip(ax.ravel()[:3], (
        (a, cl, "α [°]", "CL"), (a, cd, "α [°]", "CD"), (cd, cl, "CD", "CL"),
    )):
        if xv.size:
            order = np.argsort(a)
            axis.plot(xv[order], yv[order], color=PALETTE[0], lw=1, alpha=0.6)
            axis.plot(xv[ok], yv[ok], color=PALETTE[0], marker="o", ms=5, ls="none", label="convergido")
            if np.any(~ok):
                axis.plot(xv[~ok], yv[~ok], color=PALETTE[1], marker="x", ms=7, ls="none",
                          label="não convergido")
        axis.set_xlabel(xl)
        axis.set_ylabel(yl)
    if a.size:
        ax[0, 0].fill_between(a[np.argsort(a)], (cl - amp)[np.argsort(a)], (cl + amp)[np.argsort(a)],
                              color=PALETTE[0], alpha=0.15, label="amplitude de CL")
        ax[0, 0].legend(fontsize=8)
    st = np.array([p.strouhal for p in pts])
    m = np.isfinite(st)
    ax[1, 1].plot(a[m], st[m], color=PALETTE[2], marker="s", ms=5)
    ax[1, 1].set_xlabel("α [°]")
    ax[1, 1].set_ylabel("St = f·c/U (desprendimento)")
    if not np.any(m):
        ax[1, 1].text(0.5, 0.5, "sem desprendimento periódico", ha="center", va="center",
                      transform=ax[1, 1].transAxes, color="#666666")
    bad = [p for p in points if not p.usable]
    title = f"{name} · LBM-LES 2D · Re = {reynolds:,.0f}".replace(",", ".")
    if bad:
        title += "  (" + ", ".join(f"α={p.alpha:g}° {p.status}" for p in bad) + ")"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return save_figure(fig, path)

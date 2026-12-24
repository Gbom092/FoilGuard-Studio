"""Gráficos do módulo de aeronave completa."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from aircraft.analysis import AeroPoint, AircraftPolar
from aircraft.geometry import SURFACE_VTAIL, Aircraft
from core.logging_setup import get_logger
from aircraft.controls import ControlAssessment
from aircraft.lateral import BetaSweep, CrosswindCase
from structure.analysis import StructureResult
from plots.style import apply_style, color, save_figure

logger = get_logger(__name__)


def plot_planform(
    aircraft: Aircraft, destination: Path | str, stem: str = "planta"
) -> Path:
    """Planta da aeronave vista de cima, com as seções marcadas."""
    apply_style()
    figure, axis = plt.subplots(figsize=(8.0, 5.0))

    for index, surface in enumerate(aircraft.surfaces):
        if surface.kind == SURFACE_VTAIL:
            continue
        mirrors = (1.0, -1.0) if surface.symmetric else (1.0,)
        x0, _, _ = surface.position
        for mirror in mirrors:
            ys = [mirror * s.y for s in surface.sections]
            leading = [x0 + s.offset for s in surface.sections]
            trailing = [x0 + s.offset + s.chord for s in surface.sections]
            axis.plot(ys, leading, color=color(index), lw=1.6)
            axis.plot(ys, trailing, color=color(index), lw=1.6)
            axis.fill_between(ys, leading, trailing, color=color(index), alpha=0.18)
            axis.plot(
                [ys[0], ys[0]], [leading[0], trailing[0]], color=color(index), lw=1.2
            )
            axis.plot(
                [ys[-1], ys[-1]], [leading[-1], trailing[-1]],
                color=color(index), lw=1.2,
            )
            for section, y in zip(surface.sections, ys):
                axis.plot(
                    [y, y],
                    [x0 + section.offset, x0 + section.offset + section.chord],
                    color=color(index), lw=0.7, alpha=0.6, linestyle=":",
                )
        axis.plot([], [], color=color(index), lw=2, label=surface.name)

    axis.axhline(aircraft.cg_x, color="#B22222", linestyle="--", lw=1.0)
    axis.plot([0.0], [aircraft.cg_x], marker="o", color="#B22222", markersize=8)
    axis.annotate(
        "CG", (0.0, aircraft.cg_x), textcoords="offset points",
        xytext=(8, -4), color="#B22222", fontsize=9,
    )

    axis.set_xlabel("y [m]  (envergadura)")
    axis.set_ylabel("x [m]  (sentido do escoamento)")
    axis.set_title(f"{aircraft.name}: planta")
    axis.set_aspect("equal", adjustable="datalim")
    axis.invert_yaxis()
    axis.legend(loc="best", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def _shade_runs(axis, y: np.ndarray, mask: np.ndarray) -> None:
    """Sombreia os trechos contínuos de ``y`` onde ``mask`` é verdadeiro."""
    start = None
    for k, flag in enumerate(list(mask) + [False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            lo = y[start] if start == 0 else 0.5 * (y[start - 1] + y[start])
            hi = y[k - 1] if k == len(y) else 0.5 * (y[k - 1] + y[k])
            axis.axvspan(lo, hi, color="#F2C94C", alpha=0.25, lw=0, zorder=0)
            start = None


def plot_spanwise_load(
    polar: AircraftPolar,
    destination: Path | str,
    point: Optional[AeroPoint] = None,
    stem: str = "distribuicao_envergadura",
) -> Optional[Path]:
    """Distribuição de sustentação e margem para o estol ao longo da envergadura.

    O gráfico que responde à pergunta de projeto que nenhuma análise 2D
    responde: **onde** a asa estola primeiro. A curva de ``cl`` local encostando
    na de ``clmax`` local marca a seção crítica.
    """
    apply_style()
    chosen = point or _stall_point(polar)
    if chosen is None:
        return None

    strips = [s for s in sorted(chosen.strips, key=lambda s: s.y) if s.surface == 0]
    if not strips:
        return None

    y = np.array([s.y for s in strips])
    cl = np.array([s.cl for s in strips])
    cl_max = np.array([s.cl_max for s in strips])
    # cl de cada faixa é referido à pressão dinâmica local; dentro da esteira
    # da hélice ela é maior, então a carga real é cl·c·(q/q∞).
    q_ratio = np.array([float(getattr(s, "q_ratio", 1.0) or 1.0) for s in strips])
    load = np.array([s.cl * s.chord for s in strips]) * q_ratio
    in_wash = q_ratio > 1.0 + 1e-3

    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0]},
    )

    top.plot(y, cl, color=color(0), lw=1.8, label="$c_l$ local")
    if np.any(np.isfinite(cl_max)):
        top.plot(y, cl_max, color="#B22222", lw=1.4, linestyle="--",
                 label="$c_{l\\,max}$ local")
        critical = chosen.strips[chosen.critical_strip]
        top.plot([critical.y], [critical.cl], marker="*", markersize=15,
                 color="#B22222", zorder=5, label="seção crítica")
    if np.any(in_wash):
        for axis in (top, bottom):
            _shade_runs(axis, y, in_wash)
        top.plot([], [], color="#F2C94C", alpha=0.35, lw=8, label="esteira da hélice")
    top.set_ylabel("$c_l$ (pressão local)" if np.any(in_wash) else "$c_l$")
    top.set_title(
        f"{polar.aircraft}: distribuição na envergadura a α = {chosen.alpha:.1f}°"
    )
    top.legend(loc="lower center", fontsize=8, ncol=3)

    load_label = ("$c_l \\cdot c \\cdot q/q_\\infty$  (carga local)" if np.any(in_wash)
                  else "$c_l \\cdot c$  (carga local)")
    bottom.plot(y, load, color=color(2), lw=1.8, label=load_label)
    elliptical = _elliptical_reference(y, load)
    if elliptical is not None:
        bottom.plot(y, elliptical, color="#888888", lw=1.2, linestyle=":",
                    label="elíptica de mesma sustentação")
    bottom.set_xlabel("y [m]")
    bottom.set_ylabel("carga local [m]")
    bottom.legend(loc="lower center", fontsize=8, ncol=2)

    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_aircraft_polar(
    polar: AircraftPolar, destination: Path | str, stem: str = "polar_3d"
) -> Optional[Path]:
    """Polar da aeronave: CL(α), CL×CD, CL/CD e Cm(α)."""
    apply_style()
    if not polar.points:
        return None

    usable = polar.usable()
    alpha = np.array([p.alpha for p in polar.points])
    cl = np.array([p.cl for p in polar.points])
    cd = np.array([p.cd for p in polar.points])
    cm = np.array([p.cm for p in polar.points])

    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    (a1, a2), (a3, a4) = axes

    a1.plot(alpha, cl, color=color(0), lw=1.8)
    a1.set_xlabel("α [°]"); a1.set_ylabel("$C_L$"); a1.set_title("Sustentação")

    a2.plot(cd, cl, color=color(1), lw=1.8)
    a2.set_xlabel("$C_D$"); a2.set_ylabel("$C_L$"); a2.set_title("Polar de arrasto")

    with np.errstate(divide="ignore", invalid="ignore"):
        efficiency = np.where(cd > 0, cl / cd, np.nan)
    a3.plot(alpha, efficiency, color=color(2), lw=1.8)
    a3.set_xlabel("α [°]"); a3.set_ylabel("$C_L/C_D$"); a3.set_title("Eficiência")

    a4.plot(alpha, cm, color=color(3), lw=1.8)
    a4.axhline(0.0, color="#888888", lw=0.9)
    if math.isfinite(polar.trim_alpha):
        a4.plot([polar.trim_alpha], [0.0], marker="o", color="#B22222", markersize=8)
        a4.annotate(
            f"equilíbrio {polar.trim_alpha:.1f}°", (polar.trim_alpha, 0.0),
            textcoords="offset points", xytext=(6, 10), fontsize=8, color="#B22222",
        )
    a4.set_xlabel("α [°]"); a4.set_ylabel("$C_m$"); a4.set_title("Momento em torno do CG")

    if math.isfinite(polar.stall_alpha) and len(usable) < len(polar.points):
        for axis in (a1, a3, a4):
            axis.axvline(polar.stall_alpha, color="#B22222", linestyle="--", lw=1.0)
            axis.axvspan(
                polar.stall_alpha, alpha.max(), color="#B22222", alpha=0.08
            )
        a1.annotate(
            "além do início do estol:\nfora da validade do método",
            (polar.stall_alpha, cl.min()), textcoords="offset points",
            xytext=(8, 14), fontsize=7, color="#B22222",
        )

    figure.suptitle(f"{polar.aircraft}: polar da aeronave completa")
    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_drag_breakdown(
    polar: AircraftPolar, destination: Path | str, stem: str = "decomposicao_arrasto"
) -> Optional[Path]:
    """Decomposição do arrasto: induzido, viscoso e parasita.

    Mostra onde está o arrasto em cada regime. Em baixa velocidade e alto
    :math:`C_L` — decolagem — o induzido domina, e reduzi-lo passa por
    envergadura e distribuição, não por perfil.
    """
    apply_style()
    usable = polar.usable()
    if len(usable) < 2:
        return None

    alpha = np.array([p.alpha for p in usable])
    induced = np.array([p.cd_induced for p in usable])
    viscous = np.array([p.cd_viscous for p in usable])
    parasite = np.array([p.cd_parasite for p in usable])

    figure, axis = plt.subplots(figsize=(7.6, 5.0))
    axis.stackplot(
        alpha, parasite, viscous, induced,
        labels=["parasita (fuselagem etc.)", "viscoso das superfícies", "induzido"],
        colors=[color(4), color(1), color(0)], alpha=0.85,
    )
    axis.set_xlabel("α [°]")
    axis.set_ylabel("$C_D$")
    axis.set_title(f"{polar.aircraft}: de onde vem o arrasto")
    axis.legend(loc="upper left", fontsize=8)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_stall_progression(
    polar: AircraftPolar, destination: Path | str, stem: str = "progressao_estol"
) -> Optional[Path]:
    """Margem para o estol ao longo da envergadura, em vários ângulos.

    Acompanha a margem encolhendo conforme o ângulo cresce e mostra por onde a
    região estolada se espalha — informação de projeto mais rica que o simples
    ângulo de estol.
    """
    apply_style()
    usable = [p for p in polar.points if any(np.isfinite(s.cl_max) for s in p.strips)]
    if len(usable) < 2:
        return None

    selected = usable[:: max(1, len(usable) // 6)][-6:]
    figure, axis = plt.subplots(figsize=(8.0, 5.0))

    for index, point in enumerate(selected):
        strips = [s for s in sorted(point.strips, key=lambda s: s.y) if s.surface == 0]
        y = np.array([s.y for s in strips])
        margin = np.array([s.margin for s in strips])
        axis.plot(y, margin, color=color(index), lw=1.5, label=f"α = {point.alpha:.0f}°")

    axis.axhline(0.0, color="#B22222", lw=1.4)
    axis.annotate(
        "estol local", (axis.get_xlim()[0], 0.0), textcoords="offset points",
        xytext=(6, -12), color="#B22222", fontsize=8,
    )
    axis.set_xlabel("y [m]")
    axis.set_ylabel("$c_{l\\,max} - c_l$  (margem)")
    axis.set_title(f"{polar.aircraft}: progressão do estol na envergadura")
    axis.legend(loc="best", fontsize=8, ncol=2)
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_spanwise_comparison(
    name: str,
    off: AeroPoint,
    on: AeroPoint,
    destination: Path | str,
    stem: str = "distribuicao_envergadura_comparacao_helice",
) -> Optional[Path]:
    """Distribuição na envergadura sem e com a esteira da hélice, no mesmo α.

    Em cima, ``cl`` local (referido à pressão local) e ``clmax`` local; embaixo,
    a carga real ``cl·c·q/q∞``. A faixa sombreada é onde a esteira sopra.
    """
    apply_style()

    def arrays(point):
        strips = [s for s in sorted(point.strips, key=lambda s: s.y) if s.surface == 0]
        y = np.array([s.y for s in strips])
        cl = np.array([s.cl for s in strips])
        clmax = np.array([s.cl_max for s in strips])
        q = np.array([float(getattr(s, "q_ratio", 1.0) or 1.0) for s in strips])
        load = np.array([s.cl * s.chord for s in strips]) * q
        return y, cl, clmax, q, load

    y0, cl0, cm0, _q0, load0 = arrays(off)
    y1, cl1, cm1, q1, load1 = arrays(on)
    if y0.size == 0 or y1.size == 0:
        return None
    c_off, c_on = color(0), color(1)
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]},
    )
    wash = q1 > 1.0 + 1e-3
    if np.any(wash):
        for axis in (top, bottom):
            _shade_runs(axis, y1, wash)
    top.plot(y0, cl0, color=c_off, lw=1.8, label="$c_l$ sem hélice")
    top.plot(y1, cl1, color=c_on, lw=1.8, label="$c_l$ com hélice")
    if np.any(np.isfinite(cm0)):
        top.plot(y0, cm0, color="#555555", lw=1.2, linestyle="--", label="$c_{l\\,max}$ local")
    for point, col in ((off, c_off), (on, c_on)):
        crit = point.strips[point.critical_strip]
        top.plot([crit.y], [crit.cl], marker="*", markersize=14, color=col, zorder=5)
    top.plot([], [], marker="*", ls="", color="#555555", markersize=10, label="seção crítica")
    if np.any(wash):
        top.plot([], [], color="#F2C94C", alpha=0.35, lw=8, label="esteira da hélice")
    top.set_ylabel("$c_l$ (pressão local)")
    top.set_title(f"{name}: distribuição na envergadura sem e com a hélice, α = {on.alpha:.1f}°")
    top.legend(loc="lower center", fontsize=8, ncol=3)

    bottom.plot(y0, load0, color=c_off, lw=1.8, label=f"sem hélice (CL = {off.cl:.3f})")
    bottom.plot(y1, load1, color=c_on, lw=1.8, label=f"com hélice (CL = {on.cl:.3f})")
    bottom.set_xlabel("y [m]")
    bottom.set_ylabel("carga local $c_l \\cdot c \\cdot q/q_\\infty$ [m]")
    bottom.legend(loc="lower center", fontsize=8, ncol=2)
    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")


def _stall_point(polar: AircraftPolar) -> Optional[AeroPoint]:
    """Ponto mais próximo do início do estol, ou o de maior CL."""
    if not polar.points:
        return None
    if math.isfinite(polar.stall_alpha):
        return min(polar.points, key=lambda p: abs(p.alpha - polar.stall_alpha))
    return max(polar.points, key=lambda p: p.cl)


def _elliptical_reference(y: np.ndarray, load: np.ndarray) -> Optional[np.ndarray]:
    """Distribuição elíptica com a mesma sustentação total.

    Serve de régua: a distribuição elíptica é a de menor arrasto induzido para
    uma dada sustentação e envergadura, então o afastamento em relação a ela
    diz quanto a asa está deixando na mesa.
    """
    if y.size < 3:
        return None
    half = max(np.abs(y).max(), 1e-9)
    shape = np.sqrt(np.maximum(0.0, 1.0 - (y / half) ** 2))
    total = np.trapezoid(load, y) if hasattr(np, "trapezoid") else np.trapz(load, y)
    reference = np.trapezoid(shape, y) if hasattr(np, "trapezoid") else np.trapz(shape, y)
    if abs(reference) < 1e-12:
        return None
    return shape * (total / reference)


def plot_structure(
    result: StructureResult,
    destination: Path | str,
    stem: str = "esforcos_estruturais",
) -> Optional[Path]:
    """Cortante, momento fletor e linha elástica ao longo da semi-envergadura.

    Três painéis empilhados porque as três curvas contam a mesma história em
    escalas diferentes: o cortante acumula a sustentação de fora para dentro, o
    momento acumula o cortante, e a flecha é a integral dupla da curvatura.
    Ver os três juntos deixa evidente por que a raiz manda no dimensionamento.
    """
    apply_style()
    loads = result.loads
    if loads.y.size < 2:
        return None

    figure, axes = plt.subplots(3, 1, figsize=(8.0, 8.4), sharex=True)
    top, middle, bottom = axes

    top.plot(loads.y, loads.lift_per_length, color=color(0), lw=1.8,
             label="sustentação por metro")
    if np.any(loads.weight_per_length > 0):
        top.plot(loads.y, loads.weight_per_length, color=color(2), lw=1.4,
                 linestyle="--", label="alívio inercial")
        top.plot(loads.y, loads.lift_per_length - loads.weight_per_length,
                 color=color(1), lw=1.6, label="carga líquida")
    top.set_ylabel("carga [N/m]")
    top.set_title(
        f"Esforços a {loads.condition}"
    )
    top.legend(loc="best")

    middle.plot(loads.y, loads.shear, color=color(1), lw=1.8, label="cortante [N]")
    twin = middle.twinx()
    twin.plot(loads.y, loads.moment, color=color(3), lw=1.8,
              label="momento fletor [N·m]")
    middle.set_ylabel("cortante [N]")
    twin.set_ylabel("momento [N·m]")
    handles = middle.get_lines() + twin.get_lines()
    middle.legend(handles, [h.get_label() for h in handles], loc="best")

    if result.spar.deflection.size:
        bottom.plot(loads.y, result.spar.deflection * 1000.0,
                    color=color(0), lw=1.8, label="flecha [mm]")
        limit = (
            result.spar.deflection.max() * 1000.0
            if result.spar.deflection.size else 0.0
        )
        bottom.axhline(0.0, color="#888888", lw=0.8)
        bottom.set_ylabel("flecha [mm]")
        bottom.set_title(
            f"{result.spar.section.label} — flecha de {limit:.0f} mm na ponta",
            fontsize=10,
        )
    bottom.set_xlabel("y [m]")

    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_beta_sweep(
    sweep: BetaSweep,
    destination: Path | str,
    crosswind: Optional[CrosswindCase] = None,
    stem: str = "derrapagem",
) -> Optional[Path]:
    """Resposta à derrapagem, com a tangente da derivada por cima.

    O gráfico existe para responder a uma pergunta só: até onde a derivada
    descreve a aeronave. A curva cheia é a resposta calculada; a reta tracejada
    é a derivada estendida. Enquanto as duas andam juntas, citar `Cn_beta` no
    relatório de projeto é legítimo; onde elas se separam, não é.
    """
    apply_style()
    if sweep.beta.size < 2:
        return None

    figure, axes = plt.subplots(1, 3, figsize=(11.0, 4.0), sharex=True)
    curves = (
        (axes[0], sweep.cn, sweep.derivatives.cn_beta, "$C_n$", "guinada"),
        (axes[1], sweep.croll, sweep.derivatives.cl_beta, "$C_l$", "rolamento"),
        (axes[2], sweep.cy, sweep.derivatives.cy_beta, "$C_y$", "força lateral"),
    )
    radians = np.radians(sweep.beta)

    for axis, values, slope, symbol, title in curves:
        axis.plot(sweep.beta, values, color=color(0), lw=1.9, label="calculado")
        axis.plot(
            sweep.beta, slope * radians, color="#B22222", lw=1.3,
            linestyle="--", label="tangente (derivada)",
        )
        if sweep.linear_limit_deg > 0:
            axis.axvline(
                sweep.linear_limit_deg, color="#888888", lw=1.0,
                linestyle=":", label=f"linear até {sweep.linear_limit_deg:.0f}°",
            )
        if crosswind is not None and crosswind.beta_deg <= sweep.beta[-1]:
            axis.axvline(
                crosswind.beta_deg, color=color(2), lw=1.2,
                label=f"vento de través ({crosswind.beta_deg:.1f}°)",
            )
        axis.axhline(0.0, color="#BBBBBB", lw=0.8)
        axis.set_xlabel("derrapagem β [°]")
        axis.set_ylabel(symbol)
        axis.set_title(title, fontsize=10)

    axes[0].legend(loc="best", fontsize=8)
    figure.suptitle(
        f"Resposta à derrapagem a α = {sweep.alpha:.1f}°", fontsize=11
    )
    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")


def plot_control_trim(
    assessment: ControlAssessment,
    destination: Path | str,
    stem: str = "trimagem",
) -> Optional[Path]:
    """Deflexão de equilíbrio ao longo da faixa de ângulos de ataque.

    A curva responde à pergunta que decide se o avião voa: em toda atitude que
    ele vai usar, o comando de arfagem consegue equilibrá-lo? As faixas
    sombreadas marcam o curso disponível; onde a curva sai delas, a aeronave
    simplesmente não trima.
    """
    apply_style()
    if not assessment.trims:
        return None

    alphas = np.array([t.alpha for t in assessment.trims])
    deflections = np.array([t.deflection for t in assessment.trims])
    limit = next(
        (
            d.max_deflection for d in assessment.derivatives
            if d.name == assessment.pitch_control
        ),
        0.0,
    )
    up = next((d.limit(-1.0) for d in assessment.derivatives if d.name == assessment.pitch_control), limit)

    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    if limit > 0:
        axis.axhspan(-up, limit, color="#4C9F70", alpha=0.10,
                     label=(f"curso disponível (±{limit:.0f}°)" if up == limit else
                            f"curso disponível (−{up:.0f}° a +{limit:.0f}°)"))
        axis.axhline(+limit, color="#4C9F70", lw=1.0, linestyle="--")
        axis.axhline(-up, color="#4C9F70", lw=1.0, linestyle="--")

    axis.plot(alphas, deflections, color=color(0), lw=1.9,
              label=f"'{assessment.pitch_control}' para equilibrar")
    fora = np.array([not t.within_limit for t in assessment.trims])
    if fora.any():
        axis.plot(alphas[fora], deflections[fora], "o", color="#B22222",
                  markersize=6, label="não trima")
    axis.axhline(0.0, color="#BBBBBB", lw=0.8)
    axis.set_xlabel("ângulo de ataque α [°]")
    axis.set_ylabel("deflexão [°]")
    axis.set_title("Deflexão de equilíbrio")
    axis.legend(loc="best", fontsize=9)
    figure.tight_layout()
    return save_figure(figure, Path(destination) / f"{stem}.png")

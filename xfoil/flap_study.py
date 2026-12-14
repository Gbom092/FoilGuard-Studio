r"""Perfil com flape: polares por deflexão, eficácia e momento de charneira 2D.

O flape é aplicado na geometria (:func:`xfoil.shapes.flapped`) e cada
deflexão vira uma polar viscosa do XFOIL. Saem, por deflexão:

* CLmax e ângulo de estol, :math:`c_{l0}` (α = 0), :math:`c_{m0}`, (L/D) máx;
* a eficácia :math:`\tau = \partial\alpha_{L0}/\partial\delta`, comparada à
  teoria de perfil fino :math:`\tau = 1 - (\theta_f - \sin\theta_f)/\pi`,
  :math:`\cos\theta_f = 1 - 2 x_h`;
* o momento de charneira 2D pelo Cp do XFOIL (``CPWR``):
  :math:`C_h = -\frac{1}{c_f^2}\oint_{flape} (\mathbf r\times d\mathbf F)_z`,
  positivo com o bordo de fuga para baixo.

As polares do flape alimentam o flape da aeronave 3D quando os perfis
gravados (``<perfil>_flape+10.dat``…) são usados nas seções.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from xfoil.geometry import Airfoil
from xfoil.shapes import flapped


@dataclass
class FlapCase:
    delta: float
    airfoil: Airfoil
    polar: object = None
    cl_max: float = float("nan")
    alpha_stall: float = float("nan")
    cl0: float = float("nan")
    cm0: float = float("nan")
    alpha_l0: float = float("nan")
    ld_max: float = float("nan")
    cd_min: float = float("nan")
    ch: Dict[float, float] = field(default_factory=dict)   # α -> Ch
    ok: bool = False

    def to_row(self) -> dict:
        row = {"δ [°]": self.delta, "CLmax": self.cl_max, "α estol [°]": self.alpha_stall, "cl0": self.cl0,
               "αL0 [°]": self.alpha_l0, "cm0": self.cm0, "L/D máx": self.ld_max, "CDmin": self.cd_min}
        for a, v in sorted(self.ch.items()):
            row[f"Ch (α={a:g}°)"] = v
        return row


@dataclass
class FlapStudy:
    base_name: str
    x_hinge: float
    y_frac: float
    reynolds: float
    cases: List[FlapCase] = field(default_factory=list)
    tau: float = float("nan")
    tau_theory: float = float("nan")
    ch_delta: float = float("nan")       # dCh/dδ [/°] em α = 0
    ch_alpha: float = float("nan")       # dCh/dα [/°] com δ = 0
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        ok = [c for c in self.cases if c.ok]
        out: Dict[str, object] = {"perfil": self.base_name, "dobradiça x/c": self.x_hinge,
                                  "Reynolds": self.reynolds,
                                  "eficácia τ = −dαL0/dδ": self.tau, "τ teórico (perfil fino)": self.tau_theory}
        if math.isfinite(self.ch_delta):
            out["Chδ [/°] (α = 0)"] = self.ch_delta
        if math.isfinite(self.ch_alpha):
            out["Chα [/°] (δ = 0)"] = self.ch_alpha
        for c in ok:
            out[f"δ = {c.delta:+g}°: CLmax / α estol"] = f"{c.cl_max:.3f} / {c.alpha_stall:.1f}°"
        return out


def tau_theory(x_hinge: float) -> float:
    theta = math.acos(1.0 - 2.0 * x_hinge)
    return 1.0 - (theta - math.sin(theta)) / math.pi


def hinge_moment(cp: Dict[str, np.ndarray], x_hinge_point: np.ndarray, x_hinge: float, chord_flap: float) -> float:
    """Ch 2D a partir da distribuição de Cp (positivo = bordo de fuga para baixo)."""
    x, y, c = cp["x"], cp["y"], cp["cp"]
    if not np.all(np.isfinite(y)):
        return float("nan")
    pts = np.column_stack([x, y])
    mid = 0.5 * (pts[1:] + pts[:-1])
    d = np.diff(pts, axis=0)
    cpm = 0.5 * (c[1:] + c[:-1])
    # Normal externa para ordem Selig (horário): (dy, -dx); força = -Cp·n·ds.
    force = -cpm[:, None] * np.column_stack([d[:, 1], -d[:, 0]])
    sel = mid[:, 0] > x_hinge
    r = mid[sel] - x_hinge_point
    mz = float(np.sum(r[:, 0] * force[sel, 1] - r[:, 1] * force[sel, 0]))
    return -mz / chord_flap ** 2


def run_flap_study(runner, airfoil: Airfoil, xfoil_cfg, analysis_cfg, x_hinge: float, deltas: Sequence[float],
                   y_frac: float = 0.5, ch_alphas: Sequence[float] = (0.0, 4.0, 8.0),
                   progress: Optional[Callable[[int, int, str], None]] = None,
                   cancelled: Callable[[], bool] = lambda: False) -> FlapStudy:
    from xfoil.runner import AnalysisRequest

    study = FlapStudy(airfoil.name, float(x_hinge), float(y_frac), float(xfoil_cfg.reynolds))
    study.tau_theory = tau_theory(x_hinge)
    deltas = sorted({float(d) for d in deltas} | {0.0})
    total = len(deltas)
    upper, lower = airfoil.resample(161).surfaces()
    yu = float(np.interp(x_hinge, upper[:, 0], upper[:, 1]))
    yl = float(np.interp(x_hinge, lower[:, 0], lower[:, 1]))
    hinge_pt = np.array([x_hinge, yl + y_frac * (yu - yl)])
    cf = 1.0 - x_hinge
    for k, d in enumerate(deltas, start=1):
        if cancelled():
            break
        if progress:
            progress(k - 1, total, f"δ = {d:+g}°")
        geo = flapped(airfoil, x_hinge, d, y_frac, name=f"{airfoil.name}_flape{d:+g}")
        case = FlapCase(delta=d, airfoil=geo)
        try:
            polar = runner.run(AnalysisRequest(airfoil=geo, xfoil=xfoil_cfg, analysis=analysis_cfg,
                                               label=geo.name, tag=f"flape{d:+g}"))
        except Exception as exc:  # noqa: BLE001
            study.warnings.append(f"δ = {d:+g}°: {exc}")
            study.cases.append(case)
            continue
        case.polar = polar
        if polar is not None and polar.n_points >= 3:
            a, cl, cd, cm = polar.alpha, polar.cl, polar.cd, polar.cm
            i = int(np.argmax(cl))
            case.cl_max, case.alpha_stall = float(cl[i]), float(a[i])
            lin = (a >= -4) & (a <= 6)
            if lin.sum() >= 2:
                slope, icpt = np.polyfit(a[lin], cl[lin], 1)
                case.cl0 = float(icpt)
                case.alpha_l0 = float(-icpt / slope) if slope > 0 else float("nan")
            case.cm0 = float(np.interp(0.0, a, cm)) if a.min() <= 0 <= a.max() else float("nan")
            pos = cl > 0
            if pos.any():
                case.ld_max = float(np.max(cl[pos] / cd[pos]))
            case.cd_min = float(np.min(cd))
            case.ok = True
        if hasattr(runner, "cp_distribution"):
            for a in ch_alphas:
                if cancelled():
                    break
                cp = runner.cp_distribution(geo, xfoil_cfg, float(a))
                if cp is not None:
                    case.ch[float(a)] = hinge_moment(cp, hinge_pt, x_hinge, cf)
        study.cases.append(case)
    ok = [c for c in study.cases if c.ok and math.isfinite(c.alpha_l0) and abs(c.delta) <= 15]
    if len(ok) >= 2:
        study.tau = float(-np.polyfit([c.delta for c in ok], [c.alpha_l0 for c in ok], 1)[0])
    base = next((c for c in study.cases if c.delta == 0.0), None)
    if base is not None and len(base.ch) >= 2:
        al = sorted(base.ch)
        study.ch_alpha = float(np.polyfit(al, [base.ch[a] for a in al], 1)[0])
    pairs = [(c.delta, c.ch.get(0.0)) for c in study.cases if c.ch.get(0.0) is not None and abs(c.delta) <= 15
             and math.isfinite(c.ch.get(0.0))]
    if len(pairs) >= 2:
        study.ch_delta = float(np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)[0])
    if math.isfinite(study.tau) and math.isfinite(study.tau_theory) and study.tau < 0.5 * study.tau_theory:
        study.warnings.append("Eficácia bem abaixo da teoria: com o flape muito defletido a camada limite "
                              "descola no flape (normal acima de ~15–20° num flape simples).")
    if progress:
        progress(total, total, "concluído")
    return study


def figures(study: FlapStudy, out: Path) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
    ok = [c for c in study.cases if c.ok]
    paths = []
    fig = Figure(figsize=(12, 7.5), dpi=120, layout="constrained")
    ax = fig.subplot_mosaic([["geo", "geo", "geo"], ["cl", "polar", "cm"]], height_ratios=[1, 2])
    for i, c in enumerate(study.cases):
        col = palette[i % len(palette)]
        ax["geo"].plot(c.airfoil.x, c.airfoil.y, color=col, lw=0.9, label=f"δ = {c.delta:+g}°")
        if c.ok:
            p = c.polar
            ax["cl"].plot(p.alpha, p.cl, color=col, lw=1.1)
            ax["polar"].plot(p.cd, p.cl, color=col, lw=1.1)
            ax["cm"].plot(p.alpha, p.cm, color=col, lw=1.1)
    ax["geo"].set_aspect("equal")
    ax["geo"].legend(fontsize=7, ncol=min(len(study.cases), 6))
    ax["geo"].set_title(f"{study.base_name}: flape com dobradiça em {100 * study.x_hinge:.0f} % da corda, "
                        f"Re = {study.reynolds:,.0f}".replace(",", "."), fontsize=10)
    for k, (xl, yl) in {"cl": ("α [°]", "cl"), "polar": ("cd", "cl"), "cm": ("α [°]", "cm")}.items():
        ax[k].set_xlabel(xl)
        ax[k].set_ylabel(yl)
        ax[k].grid(alpha=0.3)
    p = out / "flape_polares.png"
    fig.savefig(p)
    paths.append(p)
    if ok:
        fig = Figure(figsize=(12, 3.8), dpi=120, layout="constrained")
        a1, a2, a3 = fig.subplots(1, 3)
        d = [c.delta for c in ok]
        a1.plot(d, [c.cl_max for c in ok], marker="o", color=palette[0], label="CLmax")
        a1.plot(d, [c.cl0 for c in ok], marker="s", color=palette[1], label="cl em α = 0")
        a1.set_xlabel("δ [°]")
        a1.legend(fontsize=7)
        a1.grid(alpha=0.3)
        a2.plot(d, [c.alpha_l0 for c in ok], marker="o", color=palette[2], label="αL0 (XFOIL)")
        if math.isfinite(study.tau_theory):
            a0 = next((c.alpha_l0 for c in ok if c.delta == 0), 0.0)
            dd = np.linspace(min(d), max(d), 20)
            a2.plot(dd, a0 - study.tau_theory * dd, ls="--", color="#999999",
                    label=f"perfil fino (τ = {study.tau_theory:.2f})")
        a2.set_xlabel("δ [°]")
        a2.set_ylabel("αL0 [°]")
        a2.legend(fontsize=7)
        a2.grid(alpha=0.3)
        for i, al in enumerate(sorted({a for c in ok for a in c.ch})):
            pts = [(c.delta, c.ch[al]) for c in ok if al in c.ch]
            a3.plot([q[0] for q in pts], [q[1] for q in pts], marker="o", color=palette[i % len(palette)],
                    label=f"α = {al:g}°")
        a3.set_xlabel("δ [°]")
        a3.set_ylabel("Ch (positivo = BF para baixo)")
        a3.grid(alpha=0.3)
        if a3.lines:
            a3.legend(fontsize=7)
        a3.set_title("Momento de charneira 2D", fontsize=9)
        p = out / "flape_eficacia.png"
        fig.savefig(p)
        paths.append(p)
    return paths


def save_airfoils(study: FlapStudy, folder: Path) -> List[Path]:
    """Grava cada perfil defletido em ``.dat`` (para usar nas seções da aeronave)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for c in study.cases:
        if c.delta != 0.0:
            out.append(c.airfoil.to_dat(folder / f"{c.airfoil.name}.dat"))
    return out


def copy_config(cfg):
    return copy.deepcopy(cfg)

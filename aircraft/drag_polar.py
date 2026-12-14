r"""Polar de arrasto da aeronave: composição, ajuste parabólico e curvas.

Parte da polar 3D (VLM + faixas viscosas), que já separa o arrasto em três
parcelas: induzido (VLM, Trefftz ou campo próximo com hélice), de perfil
(XFOIL, faixa a faixa, asa e empenagens) e parasita (fuselagem, trem, etc.,
pelo build-up quando ligado).

Ajustes, só nos pontos antes do estol e com CL ≥ 0:

* parabólico simples :math:`C_D = C_{D0} + k\,C_L^2`, com
  :math:`e = 1/(\pi A k)` (Oswald da aeronave completa);
* com deslocamento :math:`C_D = C_{D,min} + k'(C_L - C_{L,min D})^2`, que
  representa melhor perfis arqueados (o arrasto mínimo não fica em CL = 0).

Com a massa: velocidades de mínimo arrasto (:math:`(L/D)_{max}`) e de
mínima potência (:math:`C_L^{3/2}/C_D` máximo), e as curvas de arrasto e
potência requerida contra a velocidade, com o CD0 parasita recalculado em cada
velocidade (o atrito cai com o Reynolds).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

G = 9.80665
COLORS = {"induzido": "#0072B2", "perfil": "#E69F00", "parasita": "#009E73", "total": "#000000",
          "ajuste": "#D55E00", "tração": "#CC79A7"}


@dataclass
class DragPolarResult:
    aircraft: str
    aspect_ratio: float
    reference_area: float
    cl: np.ndarray
    cd: np.ndarray
    cd_induced: np.ndarray
    cd_profile: np.ndarray
    cd_parasite: np.ndarray
    alpha: np.ndarray
    fit_mask: np.ndarray
    cd0: float = float("nan")
    k: float = float("nan")
    oswald: float = float("nan")
    cd_min: float = float("nan")
    cl_min_drag: float = float("nan")
    k_offset: float = float("nan")
    fit_rms: float = float("nan")
    ld_max: float = float("nan")
    cl_ld_max: float = float("nan")
    endurance_max: float = float("nan")      # CL^1.5/CD
    cl_endurance: float = float("nan")
    mass_kg: float = float("nan")
    density: float = 1.225
    v_min_drag: float = float("nan")
    v_min_power: float = float("nan")
    v_stall: float = float("nan")
    speeds: np.ndarray = field(default_factory=lambda: np.empty(0))
    drag_curves: Dict[str, np.ndarray] = field(default_factory=dict)   # N, por parcela
    power: np.ndarray = field(default_factory=lambda: np.empty(0))
    thrust: Optional[np.ndarray] = None
    v_max: float = float("nan")
    buildup: object = None
    breakdown_cl: float = float("nan")
    breakdown: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "CD0 (ajuste CD0 + k·CL²)": self.cd0, "k": self.k, "Oswald da aeronave e": self.oswald,
            "CDmin (ajuste deslocado)": self.cd_min, "CL do arrasto mínimo": self.cl_min_drag,
            "(L/D) máx": self.ld_max, "CL de (L/D) máx": self.cl_ld_max,
            "CL^1,5/CD máx": self.endurance_max, "CL de mínima potência": self.cl_endurance,
        }
        if math.isfinite(self.mass_kg):
            out.update({"massa [kg]": self.mass_kg, "V de estol [m/s]": self.v_stall,
                        "V de mínimo arrasto [m/s]": self.v_min_drag,
                        "V de mínima potência [m/s]": self.v_min_power})
            if math.isfinite(self.v_max):
                out["V máxima (tração = arrasto) [m/s]"] = self.v_max
        if self.buildup is not None:
            out["CD0 parasita (build-up)"] = self.buildup.total
        return out

    def rows(self) -> List[dict]:
        return [{"alpha": float(a), "CL": float(c), "CD": float(d), "CDi": float(i), "CD perfil": float(p),
                 "CD parasita": float(q), "L/D": float(c / d) if d > 0 else float("nan")}
                for a, c, d, i, p, q in zip(self.alpha, self.cl, self.cd, self.cd_induced,
                                            self.cd_profile, self.cd_parasite)]


def _interp_cd(cl_target, cl, cd):
    order = np.argsort(cl)
    return np.interp(cl_target, cl[order], cd[order], left=np.nan, right=np.nan)


def analyze_drag_polar(polar, aircraft, mass_kg: float = float("nan"), density: float = 1.225,
                       buildup_fn=None, thrust_fn=None, breakdown_cl: float = float("nan"),
                       reference_speed: float = 12.0) -> DragPolarResult:
    """Monta a polar de arrasto a partir da polar 3D.

    Args:
        polar: :class:`~aircraft.analysis.AircraftPolar`.
        aircraft: Geometria (área e alongamento).
        mass_kg: Massa para as velocidades características (opcional).
        buildup_fn: ``V -> DragBuildup``; quando dado, o parasita vem dele
            (recalculado em cada velocidade nas curvas contra V).
        thrust_fn: ``V -> T [N]`` para a curva de tração e a V máxima.
        breakdown_cl: CL da composição do arrasto (padrão: o de (L/D) máx).
    """
    pts = [p for p in polar.points if math.isfinite(p.cl) and math.isfinite(p.cd)]
    if len(pts) < 3:
        raise ValueError("Polar 3D com pontos insuficientes para a polar de arrasto.")
    alpha = np.array([p.alpha for p in pts])
    cl = np.array([p.cl for p in pts])
    cdi = np.array([p.cd_induced for p in pts])
    cdp = np.array([p.cd_viscous for p in pts])
    cdq = np.array([p.cd_parasite for p in pts])
    buildup = None
    if buildup_fn is not None:
        buildup = buildup_fn(float(reference_speed))
        cdq = np.full_like(cl, buildup.total)
    cd = cdi + cdp + cdq
    s = float(aircraft.reference_area)
    ar = float(aircraft.wing.aspect_ratio)
    stall = np.array([bool(getattr(p, "stalled", False)) for p in pts])
    mask = (~stall) & (cl >= 0)
    first_stall = np.where(stall)[0]
    if first_stall.size:
        mask &= np.arange(len(cl)) < first_stall[0]
    if mask.sum() < 3:
        mask = cl >= 0
    res = DragPolarResult(polar.aircraft if hasattr(polar, "aircraft") else aircraft.name, ar, s, cl, cd, cdi,
                          cdp, cdq, alpha, mask, buildup=buildup, density=density)
    c, d = cl[mask], cd[mask]
    if len(c) >= 2:
        A = np.vstack([np.ones_like(c), c ** 2]).T
        (res.cd0, res.k), *_ = np.linalg.lstsq(A, d, rcond=None)
        res.oswald = 1.0 / (math.pi * ar * res.k) if res.k > 0 else float("nan")
    if len(c) >= 3:
        a2, a1, a0 = np.polyfit(c, d, 2)
        if a2 > 0:
            res.k_offset = float(a2)
            res.cl_min_drag = float(-a1 / (2 * a2))
            res.cd_min = float(a0 - a1 ** 2 / (4 * a2))
            res.fit_rms = float(np.sqrt(np.mean((np.polyval([a2, a1, a0], c) - d) ** 2)))
    pos = cl > 0
    if pos.any():
        ld = np.where(pos, cl / cd, -np.inf)
        i = int(np.argmax(ld))
        res.ld_max, res.cl_ld_max = float(ld[i]), float(cl[i])
        en = np.where(pos, np.abs(cl) ** 1.5 / cd, -np.inf)
        j = int(np.argmax(en))
        res.endurance_max, res.cl_endurance = float(en[j]), float(cl[j])
    res.breakdown_cl = breakdown_cl if math.isfinite(breakdown_cl) else res.cl_ld_max
    if math.isfinite(res.breakdown_cl):
        bc = res.breakdown_cl
        res.breakdown = {"induzido": float(_interp_cd(bc, cl, cdi)), "perfil (asa e empenagens)": float(
            _interp_cd(bc, cl, cdp))}
        if buildup is not None:
            for k_, v in buildup.grouped().items():
                res.breakdown[k_] = float(v)
        else:
            res.breakdown["parasita"] = float(_interp_cd(bc, cl, cdq))
    if math.isfinite(mass_kg) and mass_kg > 0:
        res.mass_kg = float(mass_kg)
        w = mass_kg * G
        cl_max = float(np.max(cl))
        res.v_stall = math.sqrt(2 * w / (density * s * cl_max))
        if math.isfinite(res.cl_ld_max) and res.cl_ld_max > 0:
            res.v_min_drag = math.sqrt(2 * w / (density * s * res.cl_ld_max))
        if math.isfinite(res.cl_endurance) and res.cl_endurance > 0:
            res.v_min_power = math.sqrt(2 * w / (density * s * res.cl_endurance))
        v = np.linspace(res.v_stall * 1.02, max(res.v_stall * 3.0, 25.0), 80)
        q = 0.5 * density * v ** 2
        clv = w / (q * s)
        cdi_v = _interp_cd(clv, cl, cdi)
        cdp_v = _interp_cd(clv, cl, cdp)
        if buildup_fn is not None:
            cdq_v = np.array([buildup_fn(float(x)).total for x in v])
        else:
            cdq_v = _interp_cd(clv, cl, cdq)
        res.speeds = v
        res.drag_curves = {"induzido": q * s * cdi_v, "perfil": q * s * cdp_v, "parasita": q * s * cdq_v}
        res.drag_curves["total"] = sum(res.drag_curves[k_] for k_ in ("induzido", "perfil", "parasita"))
        res.power = res.drag_curves["total"] * v
        if thrust_fn is not None:
            try:
                t = np.array([float(thrust_fn(float(x))) for x in v])
                res.thrust = t
                diff = t - res.drag_curves["total"]
                ok = np.isfinite(diff)
                idx = np.where(ok[:-1] & ok[1:] & (diff[:-1] > 0) & (diff[1:] <= 0))[0]
                if idx.size:
                    k_ = int(idx[-1])
                    res.v_max = float(v[k_] + (v[k_ + 1] - v[k_]) * diff[k_] / (diff[k_] - diff[k_ + 1]))
            except Exception as exc:  # noqa: BLE001
                res.warnings.append(f"curva de tração indisponível: {exc}")
    if math.isfinite(res.oswald) and res.oswald > 1.0:
        res.warnings.append("Oswald do ajuste > 1: a faixa ajustada inclui pontos onde o arrasto de perfil cai "
                            "com o CL (perfil arqueado); use o ajuste deslocado.")
    return res


def figures(res: DragPolarResult, out: Path) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    # 1. Polar CD × CL com as parcelas e os ajustes.
    fig = Figure(figsize=(11, 4.4), dpi=130, layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    order = np.argsort(res.cl)
    c = res.cl[order]
    ax1.plot(res.cd[order], c, color=COLORS["total"], marker="o", ms=3, label="total")
    ax1.plot(res.cd_induced[order], c, color=COLORS["induzido"], label="induzido")
    ax1.plot(res.cd_profile[order], c, color=COLORS["perfil"], label="perfil (XFOIL)")
    ax1.plot(res.cd_parasite[order], c, color=COLORS["parasita"], label="parasita")
    if math.isfinite(res.cd0):
        cc = np.linspace(0, float(np.max(c)), 60)
        ax1.plot(res.cd0 + res.k * cc ** 2, cc, color=COLORS["ajuste"], ls="--",
                 label=f"CD0 + kCL² (CD0 {res.cd0:.4f}, e {res.oswald:.2f})")
    if math.isfinite(res.ld_max):
        ax1.plot([0, res.cl_ld_max / res.ld_max * 1.6], [0, res.cl_ld_max * 1.6], color="#999999", lw=0.8)
        ax1.plot(res.cl_ld_max / res.ld_max, res.cl_ld_max, marker="*", ms=12, color=COLORS["ajuste"],
                 label=f"(L/D) máx {res.ld_max:.1f} em CL {res.cl_ld_max:.2f}")
    ax1.set_xlabel("CD")
    ax1.set_ylabel("CL")
    ax1.set_xlim(left=0)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)
    ax1.set_title("Polar de arrasto", fontsize=10)
    ax2.plot(res.alpha, res.cl / res.cd, color=COLORS["total"], marker="o", ms=3, label="L/D")
    ax2b = ax2.twinx()
    ax2b.plot(res.alpha, np.abs(res.cl) ** 1.5 / np.where(res.cl > 0, res.cd, np.nan), color=COLORS["induzido"],
              ls="--", label="CL^1,5/CD")
    ax2b.grid(False)
    ax2.set_xlabel("α [°]")
    ax2.set_ylabel("L/D")
    ax2b.set_ylabel("CL^1,5/CD", color=COLORS["induzido"])
    ax2.grid(alpha=0.3)
    ax2.set_title("Eficiência aerodinâmica", fontsize=10)
    p = out / "polar_arrasto.png"
    fig.savefig(p)
    paths.append(p)

    # 2. Composição do arrasto.
    if res.breakdown:
        fig = Figure(figsize=(9, 3.8), dpi=130, layout="constrained")
        ax = fig.subplots()
        items = sorted(res.breakdown.items(), key=lambda kv: -abs(kv[1]))
        total = sum(v for _, v in items if math.isfinite(v))
        palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000"]
        for i, (name, v) in enumerate(items):
            ax.barh(i, v, color=palette[i % len(palette)])
            ax.text(v, i, f"  {v:.4f} ({100 * v / total:.0f} %)" if total > 0 else "", va="center", fontsize=7)
        ax.set_yticks(range(len(items)), [k for k, _ in items], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("CD (referido à área alar)")
        ax.set_title(f"Composição do arrasto em CL = {res.breakdown_cl:.2f} (total {total:.4f})", fontsize=10)
        ax.grid(alpha=0.3, axis="x")
        p = out / "composicao_arrasto.png"
        fig.savefig(p)
        paths.append(p)

    # 3. Arrasto e potência contra V.
    if res.speeds.size:
        fig = Figure(figsize=(11, 4.2), dpi=130, layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        v = res.speeds
        base = np.zeros_like(v)
        for key in ("parasita", "perfil", "induzido"):
            y = np.nan_to_num(res.drag_curves[key])
            ax1.fill_between(v, base, base + y, color=COLORS[key], alpha=0.35, lw=0, label=key)
            base = base + y
        ax1.plot(v, res.drag_curves["total"], color=COLORS["total"], lw=1.4, label="arrasto total")
        if res.thrust is not None:
            ax1.plot(v, res.thrust, color=COLORS["tração"], lw=1.4, label="tração disponível")
        for val, lab in ((res.v_min_drag, "V mín. arrasto"), (res.v_min_power, "V mín. potência"),
                         (res.v_max, "V máx")):
            if math.isfinite(val):
                ax1.axvline(val, color="#999999", ls=":", lw=1)
                ax1.text(val, ax1.get_ylim()[1] * 0.95, lab, rotation=90, fontsize=7, va="top")
        ax1.set_xlabel("V [m/s]")
        ax1.set_ylabel("força [N]")
        ax1.set_title(f"Arrasto em voo nivelado ({res.mass_kg:.2f} kg)", fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=7)
        ax2.plot(v, res.power, color=COLORS["total"], label="potência requerida")
        if res.thrust is not None:
            ax2.plot(v, res.thrust * v, color=COLORS["tração"], label="potência disponível (T·V)")
        ax2.set_xlabel("V [m/s]")
        ax2.set_ylabel("potência [W]")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7)
        ax2.set_title("Potência", fontsize=10)
        p = out / "arrasto_velocidade.png"
        fig.savefig(p)
        paths.append(p)
    return paths

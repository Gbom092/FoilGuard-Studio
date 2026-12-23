"""Estudo da esteira da hélice: a aeronave com e sem o sopro, lado a lado.

Roda a polar na velocidade da condição escolhida (tipicamente a de rotação
na decolagem, quando a esteira pesa mais) com e sem as hélices e compara CL,
CD e CM contra α, a carga na envergadura, a eficácia do comando de arfagem e
a estabilidade (Cmα). Com o banco de polares do XFOIL da última análise
completa, a correção viscosa e o estol entram; sem ele, é VLM linear.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from aircraft.slipstream import Propeller


@dataclass
class SlipstreamStudy:
    speed: float
    propellers: List[Propeller]
    reference_alpha: float
    off: object = None              # AircraftPolar sem hélice
    on: object = None               # com hélice
    loads: Dict[str, Dict[str, list]] = field(default_factory=dict)
    control: str = ""
    cm_delta: Dict[str, float] = field(default_factory=dict)   # dCm/dδ [/°]
    cm_alpha: Dict[str, float] = field(default_factory=dict)   # [/°]
    tail_q: float = float("nan")
    viscous: bool = False
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        def at(polar, attr):
            pts = polar.points
            k = int(np.argmin([abs(p.alpha - self.reference_alpha) for p in pts]))
            return getattr(pts[k], attr)

        p0 = self.propellers[0]
        out: Dict[str, object] = {
            "velocidade [m/s]": self.speed, "tração por hélice [N]": p0.thrust,
            "v induzida no disco [m/s]": p0.induced_velocity(),
            "q na esteira desenvolvida / q livre": p0.far_wake_ratio(),
            f"CL a {self.reference_alpha:g}° sem / com": f"{at(self.off, 'cl'):.3f} / {at(self.on, 'cl'):.3f}",
            f"CD a {self.reference_alpha:g}° sem / com": f"{at(self.off, 'cd'):.4f} / {at(self.on, 'cd'):.4f}",
            f"CM a {self.reference_alpha:g}° sem / com": f"{at(self.off, 'cm'):+.3f} / {at(self.on, 'cm'):+.3f}",
            "CLmax sem / com": f"{max(p.cl for p in self.off.points):.3f} / {max(p.cl for p in self.on.points):.3f}",
        }
        if self.cm_alpha:
            out["Cmα sem / com [/°]"] = f"{self.cm_alpha.get('sem', float('nan')):+.4f} / " \
                                       f"{self.cm_alpha.get('com', float('nan')):+.4f}"
        if self.cm_delta:
            out[f"eficácia do '{self.control}' dCm/dδ sem / com [/°]"] = \
                f"{self.cm_delta.get('sem', float('nan')):+.4f} / {self.cm_delta.get('com', float('nan')):+.4f}"
        if math.isfinite(self.tail_q):
            out["q médio no profundor / q livre"] = self.tail_q
        out["correção viscosa (XFOIL)"] = "sim" if self.viscous else "não (VLM linear)"
        return out


def run_study(aircraft, settings, propellers: Sequence[Propeller], speed: float,
              reference_alpha: float = 4.0, bank=None, parasite_cd: float = 0.0,
              alphas: Optional[Sequence[float]] = None, cancelled=None) -> SlipstreamStudy:
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.geometry import SURFACE_HTAIL

    st = copy.deepcopy(settings)
    st.velocity_ms = float(speed)
    st.trim_control = ""
    if bank is None:
        st.viscous = False
        st.nonlinear_lift = False
    res = SlipstreamStudy(speed=float(speed), propellers=list(propellers), reference_alpha=float(reference_alpha),
                          viscous=bank is not None)
    angles = list(alphas) if alphas is not None else st.alphas()
    analyzers = {}
    for key, props in (("sem", []), ("com", list(propellers))):
        an = AircraftAnalyzer(aircraft, bank, st, parasite_cd=parasite_cd, propellers=props, cancelled=cancelled)
        analyzers[key] = an
        polar = an.run(angles)
        setattr(res, "off" if key == "sem" else "on", polar)
        point = an.evaluate(reference_alpha)
        load = {"y": [], "carga": [], "surface": []}
        for s in point.strips:
            surf = aircraft.surfaces[s.surface]
            if surf.kind == "vtail":
                continue
            load["y"].append(s.y)
            load["carga"].append(s.cl * s.chord * s.q_ratio)
            load["surface"].append(surf.name)
        res.loads[key] = load
        cms = [p.cm for p in polar.points]
        als = [p.alpha for p in polar.points]
        lin = [i for i, p in enumerate(polar.points) if not p.stalled]
        if len(lin) >= 2:
            res.cm_alpha[key] = float(np.polyfit([als[i] for i in lin], [cms[i] for i in lin], 1)[0])
        if key == "com":
            idx = [i for i in range(an.mesh.n_strips) if aircraft.surfaces[an.mesh.strip_surface[i]].kind
                   == SURFACE_HTAIL]
            if idx:
                sol = an.solver.solve(reference_alpha)
                if sol.strip_q_ratio is not None:
                    w = an.mesh.strip_area[idx]
                    res.tail_q = float(np.sum(sol.strip_q_ratio[idx] * w) / np.sum(w))
    trim = analyzers["sem"]._resolve_trim_control("auto")
    if trim:
        res.control = trim
        for key, an in analyzers.items():
            up = an.solver.solve(reference_alpha, deflections={trim: 2.0}).cm
            dn = an.solver.solve(reference_alpha, deflections={trim: -2.0}).cm
            res.cm_delta[key] = float((up - dn) / 4.0)
    p0 = propellers[0]
    tip_y = aircraft.reference_span / 2
    if abs(p0.y) + p0.radius > 0.6 * tip_y:
        res.warnings.append("A esteira cobre boa parte da semiasa: refine 'n_span' da asa.")
    if not res.viscous:
        res.warnings.append("Sem polares do XFOIL (rode Polar e estabilidade antes): estudo linear, sem estol.")
    return res


def figures(res: SlipstreamStudy, aircraft, out: Path) -> List[Path]:
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    c_off, c_on = "#0072B2", "#D55E00"

    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, attr, lab in zip(axes, ("cl", "cd", "cm"), ("CL", "CD", "CM (CG)")):
        for polar, col, name in ((res.off, c_off, "sem hélice"), (res.on, c_on, "com hélice")):
            ax.plot([p.alpha for p in polar.points], [getattr(p, attr) for p in polar.points], color=col,
                    marker="o", ms=3, label=name)
        ax.set_xlabel("α [°]")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Aeronave com e sem a esteira da hélice, V = {res.speed:.1f} m/s", fontsize=10)
    p = out / "helice_polar.png"
    fig.savefig(p)
    paths.append(p)

    fig = Figure(figsize=(12, 4.6), dpi=130, layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    for key, col, name in (("sem", c_off, "sem hélice"), ("com", c_on, "com hélice")):
        d = res.loads.get(key)
        if not d:
            continue
        for surf in dict.fromkeys(d["surface"]):
            pts = sorted((y, c) for y, c, s in zip(d["y"], d["carga"], d["surface"]) if s == surf)
            ls = "-" if surf == aircraft.wing.name else "--"
            ax1.plot([a for a, _ in pts], [b for _, b in pts], color=col, ls=ls,
                     label=f"{name}: {surf}")
    for prop in res.propellers:
        ax1.axvspan(prop.y - prop.radius, prop.y + prop.radius, color="#999999", alpha=0.15)
    ax1.set_xlabel("y [m]")
    ax1.set_ylabel("carga  cl·c·q/q∞  [m]")
    ax1.set_title(f"Carga na envergadura a α = {res.reference_alpha:g}° (faixa cinza = disco)", fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)

    # Vista de cima com o tubo da esteira.
    for surf in aircraft.surfaces:
        if surf.kind == "vtail":
            continue
        xs, ys = [], []
        for sec in surf.sections:
            xs.append(surf.position[0] + sec.offset)
            ys.append(sec.y)
        le = [(x, y) for x, y in zip(xs, ys)]
        te = [(x + sec.chord, sec.y) for x, sec in zip(xs, surf.sections)]
        poly = le + te[::-1]
        for sgn in (1, -1) if surf.symmetric else (1,):
            ax2.add_patch(Polygon([(sgn * y, x) for x, y in poly], closed=True, fc="#DDDDDD", ec="#555555",
                                  lw=0.8))
    for prop in res.propellers:
        vi = prop.induced_velocity()
        xs = np.linspace(prop.x, prop.x + 1.5, 40)
        du = vi * (1 + (xs - prop.x) / np.sqrt((xs - prop.x) ** 2 + prop.radius ** 2))
        rs = prop.radius * np.sqrt((prop.speed + vi) / (prop.speed + du))
        ax2.fill_betweenx(xs, prop.y - rs, prop.y + rs, color=c_on, alpha=0.15, lw=0)
        ax2.plot([prop.y - prop.radius, prop.y + prop.radius], [prop.x, prop.x], color=c_on, lw=3)
    ax2.set_aspect("equal")
    ax2.autoscale_view()
    ax2.invert_yaxis()
    ax2.set_xlabel("y [m]")
    ax2.set_ylabel("x [m]")
    ax2.set_title("Vista de cima: disco e esteira (contração)", fontsize=9)
    ax2.add_patch(Circle((0, 0), 0.0))
    p = out / "helice_carga.png"
    fig.savefig(p)
    paths.append(p)
    if res.propellers:
        paths.append(radial_figure(res.propellers[0], aircraft, out))
        paths.append(axis_figure(res.propellers[0], aircraft, out))
    return paths


def axis_figure(prop, aircraft, out: Path, alphas=(0.0, 6.0, 12.0)) -> Path:
    """Vista lateral: eixo e borda da esteira em alguns α, com a asa e a
    empenagem (linha de corda da raiz)."""
    import copy as _copy

    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    ax = fig.subplots()
    for surf in aircraft.surfaces:
        sec = surf.sections[0]
        x0 = surf.position[0] + sec.offset
        if surf.kind == "vtail":
            ax.plot([x0, x0 + sec.chord, x0 + surf.sections[-1].offset + surf.sections[-1].chord,
                     x0 + surf.sections[-1].offset, x0],
                    [surf.position[2], surf.position[2], surf.position[2] + surf.sections[-1].y,
                     surf.position[2] + surf.sections[-1].y, surf.position[2]], color="#777777", lw=1)
        else:
            ax.plot([x0, x0 + sec.chord], [surf.position[2]] * 2, color="#333333", lw=3)
    x_end = max(s.position[0] + s.sections[0].offset + s.sections[0].chord for s in aircraft.surfaces) + 0.2
    dx = np.linspace(0.0, x_end - prop.x, 120)
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    vi = prop.induced_velocity()
    for a, col in zip(alphas, colors):
        p = _copy.copy(prop)
        p.alpha_deg, p.beta_deg = a, 0.0
        _yc, zc, _ty, _tz = p.axis_path(dx)
        du = vi * (1 + dx / np.sqrt(dx ** 2 + p.radius ** 2))
        rs = p.radius * np.sqrt((p.speed + vi) / (p.speed + du))
        # Desenho no referencial do corpo girado de α (escoamento horizontal).
        ax.plot(prop.x + dx, zc, color=col, lw=1.6, label=f"eixo, α = {a:g}°" + ("" if p.curved else " (reto)"))
        ax.fill_between(prop.x + dx, zc - rs, zc + rs, color=col, alpha=0.08, lw=0)
    ax.plot([prop.x, prop.x], [prop.z - prop.radius, prop.z + prop.radius], color="#000000", lw=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m] (eixos do corpo)")
    ax.set_ylabel("z [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Vista lateral: eixo da esteira em cada α (o tubo sobe com o escoamento e desce com o "
                 "downwash atrás da asa)", fontsize=9)
    path = Path(out) / "helice_eixo.png"
    fig.savefig(path)
    return path


def radial_figure(prop, aircraft, out: Path) -> Path:
    """Perfil radial da esteira no bordo de ataque da asa: disco uniforme ×
    distribuição da BEMT (a que estiver em uso aparece em traço cheio)."""
    import copy as _copy

    from matplotlib.figure import Figure

    from aircraft.slipstream import bemt_radial

    try:
        x_le = float(aircraft.wing.position[0] + aircraft.wing.sections[0].offset)
    except Exception:  # noqa: BLE001
        x_le = prop.x + prop.radius
    uni = _copy.copy(prop)
    uni.radial = None
    bem = _copy.copy(prop)
    if bem.radial is None:
        bem.radial = bemt_radial(None, None, prop.diameter, prop.speed, prop.density, prop.rpm)
    y = np.linspace(-1.3 * prop.radius, 1.3 * prop.radius, 241)
    pts = np.column_stack([np.full_like(y, x_le), prop.y + y, np.full_like(y, prop.z)])
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    for model, col, name in ((uni, "#0072B2", "disco atuador uniforme"), (bem, "#D55E00", "BEMT (radial)")):
        if model.radial is None and model is bem:
            continue
        v = model.velocity(pts) * prop.speed
        ls = "-" if (model.radial is not None) == (prop.radial is not None) else "--"
        a1.plot(y / prop.radius, v[:, 0], color=col, ls=ls, label=name)
        a2.plot(y / prop.radius, v[:, 2], color=col, ls=ls, label=name)
    a1.set_ylabel("Δu axial [m/s]")
    a2.set_ylabel("w (swirl, vertical) [m/s]")
    for ax in (a1, a2):
        ax.set_xlabel("(y − y_hélice)/R")
        ax.axvline(-1, color="#999999", lw=0.8)
        ax.axvline(1, color="#999999", lw=0.8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Esteira no bordo de ataque da asa (x = {x_le:.3f} m); traço cheio = modelo em uso", fontsize=10)
    p = Path(out) / "helice_perfil.png"
    fig.savefig(p)
    return p

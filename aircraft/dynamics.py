r"""Estabilidade dinâmica: modos longitudinais e látero-direcionais.

Equações de pequenas perturbações em eixos de estabilidade, voo nivelado em
:math:`V_0` (Nelson, *Flight Stability and Automatic Control*, cap. 4 e 5;
Etkin e Reid). As derivadas adimensionais vêm do VLM da aeronave:

* longitudinais: :math:`C_{L\alpha}`, :math:`C_{m\alpha}`, :math:`C_{Lq}`,
  :math:`C_{mq}` (diferença centrada em :math:`\hat q = q\bar c/2V`),
  :math:`C_{D0}` e :math:`C_{D\alpha}` da polar 3D, e
  :math:`C_{m\dot\alpha} = -2\eta V_H C_{L\alpha,h}(l_h/\bar c)\,d\varepsilon/d\alpha`
  com o :math:`d\varepsilon/d\alpha` do próprio VLM;
* látero-direcionais: as do módulo lateral (:math:`C_{Y\beta}`,
  :math:`C_{l\beta}`, :math:`C_{n\beta}`, :math:`C_{lp}`, :math:`C_{np}`,
  :math:`C_{lr}`, :math:`C_{nr}`, ...).

Com as inércias, montam-se as matrizes de estado
:math:`[u, w, q, \theta]` e :math:`[v, p, r, \phi]` e os autovalores dão os
modos: período curto e fugoide; rolamento, espiral e dutch roll. Os critérios
de qualidade de voo de referência são os da MIL-F-8785C, classe I, categoria
B, nível 1 (feitos para aviões tripulados; num aeromodelo servem de régua,
não de requisito).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

G = 9.80665


@dataclass
class Mode:
    name: str
    eigenvalue: complex
    wn: float = float("nan")          # [rad/s]
    zeta: float = float("nan")
    period: float = float("nan")      # [s]
    time_half: float = float("nan")   # tempo para metade (estável) [s]
    time_double: float = float("nan") # tempo para dobrar (instável) [s]
    tau: float = float("nan")         # constante de tempo (modo real) [s]
    criterion: str = ""
    ok: Optional[bool] = None

    @classmethod
    def build(cls, name: str, lam: complex) -> "Mode":
        m = cls(name, complex(lam))
        re, im = lam.real, abs(lam.imag)
        if im > 1e-9:
            m.wn = math.hypot(re, im)
            m.zeta = -re / m.wn
            m.period = 2 * math.pi / im
        else:
            m.tau = -1.0 / re if abs(re) > 1e-12 else float("inf")
        if re < -1e-12:
            m.time_half = math.log(2) / -re
        elif re > 1e-12:
            m.time_double = math.log(2) / re
        return m

    def to_row(self) -> Dict[str, object]:
        lam = self.eigenvalue
        return {"modo": self.name, "autovalor": f"{lam.real:+.4f} {lam.imag:+.4f}j",
                "wn_rad_s": self.wn, "zeta": self.zeta, "periodo_s": self.period, "tau_s": self.tau,
                "t_metade_s": self.time_half, "t_dobro_s": self.time_double, "criterio": self.criterion,
                "atende": "—" if self.ok is None else ("sim" if self.ok else "não")}


@dataclass
class DynamicResult:
    speed: float
    density: float
    mass: float
    inertia: Tuple[float, float, float]
    alpha_trim: float
    cl_trim: float
    longitudinal: Dict[str, float]
    lateral: Dict[str, float]
    a_long: np.ndarray
    a_lat: np.ndarray
    modes: List[Mode] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def mode(self, name: str) -> Optional[Mode]:
        return next((m for m in self.modes if m.name == name), None)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"V [m/s]": self.speed, "α de equilíbrio [°]": self.alpha_trim,
                                  "CL de equilíbrio": self.cl_trim}
        for m in self.modes:
            if math.isfinite(m.wn):
                out[f"{m.name}: ωn [rad/s], ζ"] = f"{m.wn:.2f}, {m.zeta:.3f}"
            elif math.isfinite(m.time_double):
                out[f"{m.name}: tempo para dobrar [s]"] = m.time_double
            else:
                out[f"{m.name}: constante de tempo [s]"] = m.tau
        return out

    def derivative_rows(self) -> List[Dict[str, object]]:
        rows = [{"derivada": k, "valor": v, "grupo": "longitudinal"} for k, v in self.longitudinal.items()]
        rows += [{"derivada": k, "valor": v, "grupo": "látero-direcional"} for k, v in self.lateral.items()]
        return rows


def longitudinal_derivatives(aircraft, polar_curve, alpha_trim: float, tail_wake=None,
                             q_step: float = 0.01) -> Dict[str, float]:
    """Derivadas longitudinais adimensionais (por radiano) no α de equilíbrio."""
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    solver = VLMSolver(build_mesh(aircraft), aircraft.reference_area, aircraft.reference_chord,
                       aircraft.reference_span, cg=(aircraft.cg_x, 0.0, aircraft.cg_z))
    da = 1.0
    p, m = solver.solve(alpha_trim + da), solver.solve(alpha_trim - da)
    cla = (p.cl - m.cl) / math.radians(2 * da)
    cma = (p.cm - m.cm) / math.radians(2 * da)
    qp = solver.solve(alpha_trim, 0.0, (0.0, q_step, 0.0))
    qm = solver.solve(alpha_trim, 0.0, (0.0, -q_step, 0.0))
    clq = (qp.cl - qm.cl) / (2 * q_step)
    cmq = (qp.cm - qm.cm) / (2 * q_step)
    al = polar_curve.alpha
    cd = np.interp(polar_curve.alpha, polar_curve.alpha, polar_curve.cd)
    cd0 = float(np.interp(alpha_trim, al, cd))
    cda = float(np.degrees(np.gradient(cd, al)[int(np.argmin(abs(al - alpha_trim)))]))
    cmad = 0.0
    tail = aircraft.horizontal_tail
    if tail is not None:
        s_ratio = tail.area / aircraft.reference_area
        root = tail.sections[0]
        lt = tail.position[0] + root.offset + 0.25 * root.chord - aircraft.cg_x
        vh = s_ratio * lt / aircraft.reference_chord
        if tail_wake is not None and math.isfinite(tail_wake.depsilon) and math.isfinite(tail_wake.cla_tail_isolated):
            deps, cla_h, eta = tail_wake.depsilon, tail_wake.cla_tail_isolated, 1.0
        else:
            ar = aircraft.wing.aspect_ratio
            deps = 2 * cla / (math.pi * ar)
            ar_h = tail.span ** 2 / tail.area
            cla_h = 2 * math.pi * ar_h / (2 + math.sqrt(4 + ar_h ** 2))
            eta = 0.9
        cmad = -2 * eta * vh * cla_h * (lt / aircraft.reference_chord) * deps
    return {"CLalpha": cla, "Cmalpha": cma, "CLq": clq, "Cmq": cmq, "Cmalpha_dot": cmad, "CD_eq": cd0,
            "CDalpha": cda}


def analyze_dynamics(aircraft, polar_curve, lateral, mass: float, inertia: Tuple[float, float, float],
                     speed: float, density: float, tail_wake=None, thrust_slope: float = 0.0) -> DynamicResult:
    """Monta as matrizes de estado e identifica os modos.

    ``thrust_slope`` é dT/dV [N/(m/s)] na velocidade de equilíbrio: a hélice
    perde tração com a velocidade, o que amortece a fugoide (entra em X_u).
    """
    s, c, b = aircraft.reference_area, aircraft.reference_chord, aircraft.reference_span
    ixx, iyy, izz = inertia
    q = 0.5 * density * speed ** 2
    w = mass * G
    cl0 = w / (q * s)
    alpha = polar_curve.alpha_at(cl0)
    ld = longitudinal_derivatives(aircraft, polar_curve, alpha, tail_wake)
    u0 = speed
    qs = q * s
    # Longitudinal (Nelson, tab. 4.3), CDu = CLu = Cmu = 0 (baixo Mach).
    xu = -2 * ld["CD_eq"] * qs / (mass * u0) + thrust_slope / mass
    xw = -(ld["CDalpha"] - cl0) * qs / (mass * u0)
    zu = -2 * cl0 * qs / (mass * u0)
    zw = -(ld["CLalpha"] + ld["CD_eq"]) * qs / (mass * u0)
    zq = -ld["CLq"] * qs * c / (2 * mass * u0)
    mw = ld["Cmalpha"] * qs * c / (u0 * iyy)
    mwd = ld["Cmalpha_dot"] * qs * c ** 2 / (2 * u0 ** 2 * iyy)
    mq = ld["Cmq"] * qs * c ** 2 / (2 * u0 * iyy)
    a_long = np.array([
        [xu, xw, 0.0, -G],
        [zu, zw, u0 + zq, 0.0],
        [mwd * zu, mw + mwd * zw, mq + mwd * (u0 + zq), 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    # Látero-direcional (Nelson, tab. 5.2), Ixz ≈ 0 em eixos de estabilidade.
    lat = {"CYbeta": lateral.cy_beta, "Clbeta": lateral.cl_beta, "Cnbeta": lateral.cn_beta,
           "CYp": lateral.cy_p, "Clp": lateral.cl_p, "Cnp": lateral.cn_p,
           "CYr": lateral.cy_r, "Clr": lateral.cl_r, "Cnr": lateral.cn_r}
    yv = lat["CYbeta"] * qs / (mass * u0)
    yp = lat["CYp"] * qs * b / (2 * mass * u0)
    yr = lat["CYr"] * qs * b / (2 * mass * u0)
    lv = lat["Clbeta"] * qs * b / (ixx * u0)
    lp = lat["Clp"] * qs * b ** 2 / (2 * ixx * u0)
    lr = lat["Clr"] * qs * b ** 2 / (2 * ixx * u0)
    nv = lat["Cnbeta"] * qs * b / (izz * u0)
    np_ = lat["Cnp"] * qs * b ** 2 / (2 * izz * u0)
    nr = lat["Cnr"] * qs * b ** 2 / (2 * izz * u0)
    a_lat = np.array([
        [yv, yp, yr - u0, G],
        [lv, lp, lr, 0.0],
        [nv, np_, nr, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])
    ld["dT/dV [N s/m]"] = thrust_slope
    res = DynamicResult(speed, density, mass, inertia, alpha, cl0, ld, lat, a_long, a_lat)
    res.modes = _classify_long(np.linalg.eigvals(a_long)) + _classify_lat(np.linalg.eigvals(a_lat))
    _criteria(res)
    return res


def _classify_long(eig: np.ndarray) -> List[Mode]:
    pairs = [e for e in eig if e.imag > 1e-9]
    reals = sorted([e for e in eig if abs(e.imag) <= 1e-9], key=lambda e: abs(e.real))
    modes = []
    if len(pairs) == 2:
        sp, ph = sorted(pairs, key=lambda e: -abs(e))
        modes += [Mode.build("período curto", sp), Mode.build("fugoide", ph)]
    elif len(pairs) == 1:
        e = pairs[0]
        small, large = (reals[0], reals[-1]) if len(reals) == 2 else (None, None)
        if large is not None and abs(e) < min(abs(small), abs(large)):
            # Período curto superamortecido: duas raízes reais. ωn e ζ
            # equivalentes do par: ωn² = λ1λ2 e 2ζωn = −(λ1 + λ2).
            modes.append(Mode.build("fugoide", e))
            sp = Mode("período curto", complex(small))
            if small.real < 0 and large.real < 0:
                sp.wn = math.sqrt(small.real * large.real)
                sp.zeta = -(small.real + large.real) / (2 * sp.wn)
                sp.time_half = math.log(2) / -small.real
            else:
                sp.time_double = math.log(2) / max(small.real, large.real)
            modes.insert(0, sp)
        else:
            modes.append(Mode.build("período curto", e))
            modes += [Mode.build("fugoide (raiz real)", r) for r in reals[:1]]
    else:
        modes += [Mode.build(f"longitudinal real {k + 1}", r) for k, r in enumerate(reals)]
    return modes


def _classify_lat(eig: np.ndarray) -> List[Mode]:
    pairs = [e for e in eig if e.imag > 1e-9]
    reals = sorted([e for e in eig if abs(e.imag) <= 1e-9], key=lambda e: abs(e.real))
    modes = []
    if pairs:
        modes.append(Mode.build("dutch roll", pairs[0]))
    if len(reals) >= 2:
        modes.append(Mode.build("espiral", reals[0]))
        modes.append(Mode.build("rolamento", reals[-1]))
    elif len(reals) == 1:
        modes.append(Mode.build("rolamento", reals[0]))
    return modes


def _criteria(res: DynamicResult) -> None:
    for m in res.modes:
        if m.name == "período curto":
            m.criterion = "0,30 ≤ ζ ≤ 2,0"
            m.ok = 0.30 <= m.zeta <= 2.0
        elif m.name == "fugoide":
            m.criterion = "ζ ≥ 0,04"
            m.ok = m.zeta >= 0.04
        elif m.name == "dutch roll":
            m.criterion = "ζ ≥ 0,08; ζωn ≥ 0,15; ωn ≥ 0,4"
            m.ok = m.zeta >= 0.08 and m.zeta * m.wn >= 0.15 and m.wn >= 0.4
        elif m.name == "rolamento":
            m.criterion = "τ ≤ 1,4 s"
            m.ok = 0 < m.tau <= 1.4
        elif m.name == "espiral":
            m.criterion = "tempo para dobrar ≥ 20 s (ou estável)"
            m.ok = not math.isfinite(m.time_double) or m.time_double >= 20.0
        if m.ok is False:
            res.warnings.append(f"{m.name}: não atende {m.criterion} (MIL-F-8785C classe I, nível 1).")
        if m.eigenvalue.real > 1e-9 and m.name != "espiral":
            res.warnings.append(f"{m.name} instável (parte real {m.eigenvalue.real:+.3f}).")


def figures(res: DynamicResult, out_dir) -> List[Tuple[object, str]]:
    from pathlib import Path

    from matplotlib.figure import Figure
    from scipy.linalg import expm

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = []
    fig = Figure(figsize=(11, 4), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    colors = {"período curto": "#0072B2", "fugoide": "#009E73", "dutch roll": "#D55E00", "rolamento": "#CC79A7",
              "espiral": "#E69F00"}
    for m in res.modes:
        lam = m.eigenvalue
        col = colors.get(m.name, "#555555")
        a1.plot([lam.real] * (2 if lam.imag else 1), [lam.imag, -lam.imag][:2 if lam.imag else 1], "x", ms=9,
                mew=2, color=col, label=m.name)
    a1.axvline(0, color="#999999", lw=0.8)
    a1.axhline(0, color="#999999", lw=0.8)
    a1.set_xlabel("Re [1/s]")
    a1.set_ylabel("Im [rad/s]")
    a1.set_title("Autovalores", fontsize=10)
    a1.legend(fontsize=7)
    a1.grid(alpha=0.3)
    # Respostas livres: perturbação de 1° em α (longitudinal) e 1° em β (lateral).
    t = np.linspace(0, 20, 400)
    x0 = np.array([0.0, res.speed * math.radians(1.0), 0.0, 0.0])
    lon = np.array([expm(res.a_long * ti) @ x0 for ti in t])
    a2.plot(t, np.degrees(lon[:, 1] / res.speed), color="#0072B2", label="Δα [°]")
    a2.plot(t, np.degrees(lon[:, 3]), color="#009E73", label="Δθ [°]")
    a2.plot(t, lon[:, 0], color="#999999", label="Δu [m/s]")
    a2.set_xlabel("t [s]")
    a2.set_title("Resposta longitudinal a Δα = 1°", fontsize=10)
    a2.legend(fontsize=7)
    a2.grid(alpha=0.3)
    x0 = np.array([res.speed * math.radians(1.0), 0.0, 0.0, 0.0])
    lat = np.array([expm(res.a_lat * ti) @ x0 for ti in t])
    a3.plot(t, np.degrees(lat[:, 0] / res.speed), color="#D55E00", label="Δβ [°]")
    a3.plot(t, np.degrees(lat[:, 3]), color="#CC79A7", label="Δφ [°]")
    a3.plot(t, np.degrees(lat[:, 2]), color="#E69F00", label="r [°/s]")
    a3.set_xlabel("t [s]")
    a3.set_title("Resposta látero-direcional a Δβ = 1°", fontsize=10)
    a3.legend(fontsize=7)
    a3.grid(alpha=0.3)
    p = out / "dinamica_modos.png"
    fig.savefig(p)
    figs.append((p, f"Autovalores e respostas livres a V = {res.speed:.1f} m/s."))
    return figs

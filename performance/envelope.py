r"""Desempenho em voo e diagrama V-n a partir da polar 3D da aeronave.

**Desempenho.** Em cada velocidade o voo nivelado pede
:math:`C_L = 2W/(\rho V^2 S)`; o :math:`C_D` sai da polar 3D (VLM + faixas
viscosas + parasita) no trecho antes do estol. Daí arrasto
:math:`D = qSC_D`, potência requerida :math:`P_r = DV`, empuxo e potência
disponíveis do modelo de propulsão, razão de subida
:math:`RC = (T-D)V/W` e ângulo de subida :math:`\sin\gamma = (T-D)/W`.

* Velocidades: estol (com o CLmax da polar), mínima e máxima (T = D), de
  máxima eficiência, de mínima potência, de melhor razão (Vy) e de melhor
  ângulo (Vx).
* Teto: a curva é refeita em altitudes crescentes até a maior razão de
  subida cair a zero (absoluto) ou ao valor de serviço.
* Curva: fator de carga máximo em cada velocidade, o menor entre o limite
  aerodinâmico :math:`C_{L,max}qS/W`, o estrutural e o de tração
  (:math:`T = D` na curva); raio :math:`R = V^2/(g\sqrt{n^2-1})`.
* Pouso: aproximação a :math:`k_{ap}V_s` com motor reduzido, ângulo de
  planeio pela eficiência, toque a :math:`k_{td}V_s` e corrida com atrito.

**Diagrama V-n** (FAR 23.333 a 23.341, aplicado ao aeromodelo): linhas de
manobra :math:`n = C_{L,max}qS/W` até :math:`n_{max}` em :math:`V_A`, o
lado negativo com :math:`C_{L,min}`, :math:`V_C` e :math:`V_D = k V_C`, e as
linhas de rajada de Pratt,
:math:`n = 1 \pm K_g U_{de} V a/(2W/S)` com
:math:`K_g = 0{,}88\mu_g/(5{,}3+\mu_g)` e
:math:`\mu_g = 2(W/S)/(\rho \bar c a g)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

G = 9.80665
RHO0 = 1.225


@dataclass
class PolarCurve:
    """Polar 3D utilizável (antes do estol), interpolável em CL."""

    cl: np.ndarray
    cd: np.ndarray
    alpha: np.ndarray
    cl_max: float
    cl_alpha: float            # [1/rad]

    @classmethod
    def from_polar(cls, polar) -> "PolarCurve":
        pts = sorted(polar.usable(), key=lambda p: p.alpha)
        cl = np.array([p.cl for p in pts])
        cd = np.array([p.cd for p in pts])
        al = np.array([p.alpha for p in pts])
        # Mantém só o ramo crescente de CL (interpolação em CL).
        keep = np.r_[True, np.diff(cl) > 1e-6]
        cl, cd, al = cl[keep], cd[keep], al[keep]
        lin = (al >= 0) & (al <= 6)
        if lin.sum() < 2:
            lin = np.ones_like(al, bool)
        slope = float(np.degrees(np.polyfit(al[lin], cl[lin], 1)[0])) if lin.sum() >= 2 else 2 * math.pi
        return cls(cl, cd, al, float(polar.cl_max), slope)

    def cd_at(self, cl: np.ndarray) -> np.ndarray:
        """CD em função de CL; fora da faixa, extrapola a parábola ajustada."""
        cl = np.asarray(cl, float)
        coef = np.polyfit(self.cl, self.cd, 2)
        inside = (cl >= self.cl[0]) & (cl <= self.cl[-1])
        out = np.polyval(coef, cl)
        out[inside] = np.interp(cl[inside], self.cl, self.cd)
        return np.maximum(out, 1e-4)

    def alpha_at(self, cl: float) -> float:
        return float(np.interp(cl, self.cl, self.alpha))


@dataclass
class PerformanceCurve:
    altitude_m: float
    density: float
    speed: np.ndarray
    cl: np.ndarray
    drag: np.ndarray
    thrust: np.ndarray
    power_required: np.ndarray
    power_available: np.ndarray
    rc: np.ndarray
    climb_angle_deg: np.ndarray
    feasible: np.ndarray       # CL ≤ CLmax


@dataclass
class TurnPoint:
    speed: float
    n: float
    limit: str
    radius: float
    rate_deg_s: float


@dataclass
class Landing:
    approach_speed: float
    touchdown_speed: float
    glide_angle_deg: float
    air_distance: float
    ground_roll: float

    @property
    def total(self) -> float:
        return self.air_distance + self.ground_roll


@dataclass
class VnDiagram:
    vs1: float
    vs_neg: float
    va: float
    vc: float
    vd: float
    n_max: float
    n_min: float
    gust_vc: float
    gust_vd: float
    kg: float
    mu_g: float
    maneuver: Dict[str, np.ndarray] = field(default_factory=dict)   # V, n+ , n−
    gust_points: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    n_design_pos: float = float("nan")
    n_design_neg: float = float("nan")

    def corner_rows(self) -> List[Dict[str, object]]:
        rows = [
            {"ponto": "Vs1 (estol, n = 1)", "V_ms": self.vs1, "n": 1.0},
            {"ponto": "VA (manobra)", "V_ms": self.va, "n": self.n_max},
            {"ponto": "VC (cruzeiro)", "V_ms": self.vc, "n": self.n_max},
            {"ponto": "VD (mergulho)", "V_ms": self.vd, "n": self.n_max},
            {"ponto": "VD, negativo", "V_ms": self.vd, "n": 0.0},
            {"ponto": "VC, negativo", "V_ms": self.vc, "n": self.n_min},
        ]
        for name, (v, n) in self.gust_points.items():
            rows.append({"ponto": name, "V_ms": v, "n": n})
        return rows


@dataclass
class FlightPerformance:
    mass_kg: float
    weight_n: float
    area: float
    curve: PerformanceCurve
    stall_speed: float
    v_min: float
    v_max: float
    v_md: float                 # máxima L/D
    v_mp: float                 # mínima potência
    v_y: float
    v_x: float
    ld_max: float
    rc_max: float
    gamma_max_deg: float
    ceiling_absolute: float
    ceiling_service: float
    ceiling: List[Tuple[float, float]] = field(default_factory=list)   # (altitude, RCmax)
    turn: List[TurnPoint] = field(default_factory=list)
    landing: Optional[Landing] = None
    vn: Optional[VnDiagram] = None
    thrust_note: str = ""
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        best_turn = min((t for t in self.turn if t.n > 1.0001), key=lambda t: t.radius, default=None)
        out = {
            "massa [kg]": self.mass_kg,
            "V de estol [m/s]": self.stall_speed,
            "V mínima (empuxo) [m/s]": self.v_min,
            "V máxima [m/s]": self.v_max,
            "V de máxima L/D [m/s]": self.v_md,
            "L/D máxima": self.ld_max,
            "V de mínima potência [m/s]": self.v_mp,
            "Vy (melhor razão) [m/s]": self.v_y,
            "razão de subida máxima [m/s]": self.rc_max,
            "Vx (melhor ângulo) [m/s]": self.v_x,
            "ângulo de subida máximo [°]": self.gamma_max_deg,
            "teto absoluto [m]": self.ceiling_absolute,
            "teto de serviço [m]": self.ceiling_service,
        }
        if best_turn is not None:
            out["menor raio de curva [m]"] = best_turn.radius
            out["  em V [m/s], n"] = f"{best_turn.speed:.1f}, {best_turn.n:.2f}"
        if self.landing is not None:
            out["V de aproximação [m/s]"] = self.landing.approach_speed
            out["corrida de pouso [m]"] = self.landing.ground_roll
            out["pouso total [m]"] = self.landing.total
        if self.vn is not None:
            out["VA / VC / VD [m/s]"] = f"{self.vn.va:.1f} / {self.vn.vc:.1f} / {self.vn.vd:.1f}"
            out["n de projeto (+ / −)"] = f"{self.vn.n_design_pos:.2f} / {self.vn.n_design_neg:.2f}"
        return out


def _thrust_at(thrust_model, speeds: np.ndarray, sigma: float, electric: bool) -> np.ndarray:
    t = np.asarray(thrust_model.thrust(speeds), float)
    # O modelo eletromecânico já usa a densidade; o quadrático e a tabela
    # são medidos no campo, então escalam com a densidade relativa.
    return t if electric else t * sigma


def performance_curve(polar: PolarCurve, mass: float, area: float, density: float, thrust: np.ndarray,
                      speeds: np.ndarray, altitude: float) -> PerformanceCurve:
    w = mass * G
    q = 0.5 * density * speeds ** 2
    cl = w / (q * area)
    cd = polar.cd_at(cl)
    drag = q * area * cd
    rc = (thrust - drag) * speeds / w
    gamma = np.degrees(np.arcsin(np.clip((thrust - drag) / w, -1, 1)))
    return PerformanceCurve(altitude, density, speeds, cl, drag, thrust, drag * speeds, thrust * speeds, rc, gamma,
                            cl <= polar.cl_max)


def analyze_performance(polar: PolarCurve, mass: float, area: float, chord: float, altitude: float,
                        temp_offset: float, thrust_factory: Callable[[float], object], electric: bool,
                        cfg, thrust_note: str = "") -> FlightPerformance:
    """Curvas, velocidades características, teto, curva, pouso e V-n."""
    from performance.atmosphere import isa_conditions

    w = mass * G
    _t, _p, rho = isa_conditions(altitude, temp_offset)
    vs = math.sqrt(2 * w / (rho * area * polar.cl_max))
    speeds = np.linspace(0.85 * vs, 4.5 * vs, 300)
    model = thrust_factory(rho)
    thrust = _thrust_at(model, speeds, rho / RHO0, electric)
    curve = performance_curve(polar, mass, area, rho, thrust, speeds, altitude)
    ok = curve.feasible
    excess = curve.thrust - curve.drag
    fly = ok & (excess >= 0)
    v_min = float(curve.speed[fly].min()) if fly.any() else float("nan")
    v_max = float(curve.speed[fly].max()) if fly.any() else float("nan")
    ld = np.where(ok, w / curve.drag, -np.inf)
    k_md = int(np.argmax(ld))
    pr = np.where(ok, curve.power_required, np.inf)
    k_mp = int(np.argmin(pr))
    rc = np.where(ok, curve.rc, -np.inf)
    k_y = int(np.argmax(rc))
    gam = np.where(ok, curve.climb_angle_deg, -np.inf)
    k_x = int(np.argmax(gam))
    perf = FlightPerformance(
        mass_kg=mass, weight_n=w, area=area, curve=curve, stall_speed=vs, v_min=v_min, v_max=v_max,
        v_md=float(curve.speed[k_md]), v_mp=float(curve.speed[k_mp]), v_y=float(curve.speed[k_y]),
        v_x=float(curve.speed[k_x]), ld_max=float(ld[k_md]), rc_max=float(rc[k_y]),
        gamma_max_deg=float(gam[k_x]), ceiling_absolute=float("nan"), ceiling_service=float("nan"),
        thrust_note=thrust_note)
    if not fly.any():
        perf.warnings.append("O empuxo disponível não sustenta voo nivelado em nenhuma velocidade nesta massa.")

    # Teto.
    alts = np.arange(altitude, max(cfg.ceiling_max_m, altitude) + 1e-6, 100.0)
    for h in alts:
        _t, _p, rho_h = isa_conditions(float(h), temp_offset)
        vs_h = math.sqrt(2 * w / (rho_h * area * polar.cl_max))
        sp = np.linspace(vs_h, 4.5 * vs_h, 200)
        c = performance_curve(polar, mass, area, rho_h, _thrust_at(thrust_factory(rho_h), sp, rho_h / RHO0, electric),
                              sp, float(h))
        r = float(np.max(np.where(c.feasible, c.rc, -np.inf)))
        perf.ceiling.append((float(h), r))
        if not math.isfinite(perf.ceiling_service) and r < cfg.service_climb_ms:
            perf.ceiling_service = float(h)
        if r <= 0:
            perf.ceiling_absolute = float(h)
            break
    if not math.isfinite(perf.ceiling_absolute):
        perf.warnings.append(f"Teto acima de {cfg.ceiling_max_m:.0f} m (limite da busca).")

    # Curva coordenada.
    for v, t, d in zip(curve.speed, curve.thrust, curve.drag):
        q = 0.5 * rho * v ** 2
        n_aero = polar.cl_max * q * area / w
        # n pelo empuxo: T = qS(CD(CL = nW/qS)), resolvido por busca.
        ns = np.linspace(1.0, max(n_aero, 1.0), 60)
        dn = q * area * polar.cd_at(ns * w / (q * area))
        n_thr = float(ns[dn <= t].max()) if (dn <= t).any() else 1.0
        n = min(n_aero, cfg.n_max, n_thr)
        limit = {n_aero: "estol", cfg.n_max: "estrutura", n_thr: "empuxo"}[n]
        radius = v ** 2 / (G * math.sqrt(n * n - 1)) if n > 1.0001 else float("inf")
        rate = math.degrees(G * math.sqrt(max(n * n - 1, 0)) / v)
        perf.turn.append(TurnPoint(float(v), float(n), limit, float(radius), float(rate)))

    # Pouso.
    v_ap = cfg.approach_factor * vs
    v_td = cfg.touchdown_factor * vs
    cl_ap = w / (0.5 * rho * v_ap ** 2 * area)
    ld_ap = cl_ap / float(polar.cd_at(np.array([cl_ap]))[0])
    gamma = math.atan(1.0 / ld_ap)
    air = cfg.landing_obstacle_m / math.tan(gamma) if cfg.landing_obstacle_m > 0 else 0.0
    # Corrida: a = −[μ(W − L) + D]/m, com CL de rolagem = do toque/1,1 (atitude no chão).
    cl_g = 0.5 * w / (0.5 * rho * v_td ** 2 * area)
    cd_g = float(polar.cd_at(np.array([cl_g]))[0])
    vs_roll = np.linspace(v_td, 0, 400)
    dist = 0.0
    for v1, v2 in zip(vs_roll[:-1], vs_roll[1:]):
        v = 0.5 * (v1 + v2)
        q = 0.5 * rho * v * v
        lift = q * area * cl_g
        decel = (cfg.landing_friction * max(w - lift, 0) + q * area * cd_g) / mass
        dist += v * (v1 - v2) / max(decel, 1e-6)
    perf.landing = Landing(v_ap, v_td, math.degrees(gamma), air, dist)

    perf.vn = vn_diagram(polar, mass, area, chord, cfg, perf)
    return perf


def vn_diagram(polar: PolarCurve, mass: float, area: float, chord: float, cfg, perf: FlightPerformance) -> VnDiagram:
    """Envelope de manobra e rajada ao nível do mar (velocidades equivalentes)."""
    w = mass * G
    ws = w / area
    cl_min = cfg.cl_min if cfg.cl_min < 0 else -0.6 * polar.cl_max
    vs1 = math.sqrt(2 * ws / (RHO0 * polar.cl_max))
    vs_neg = math.sqrt(2 * ws / (RHO0 * abs(cl_min)))
    va = vs1 * math.sqrt(cfg.n_max)
    if cfg.cruise_speed_ms > 0:
        vc = cfg.cruise_speed_ms
    else:
        vc = max(perf.v_max * 0.9 if math.isfinite(perf.v_max) else 0.0, va)
    vd = cfg.vd_factor * vc
    a = polar.cl_alpha
    mu = 2 * ws / (RHO0 * chord * a * G)
    kg = 0.88 * mu / (5.3 + mu)
    v = np.linspace(0, vd, 300)
    n_pos = np.minimum(0.5 * RHO0 * v ** 2 * polar.cl_max / ws, cfg.n_max)
    n_neg = np.maximum(0.5 * RHO0 * v ** 2 * cl_min / ws, cfg.n_min)
    # Lado negativo fecha linearmente de n_min em VC a 0 em VD.
    beyond = v > vc
    n_neg[beyond] = cfg.n_min * (vd - v[beyond]) / max(vd - vc, 1e-9)
    dn = lambda ude, vv: kg * ude * vv * a / (2 * ws)  # noqa: E731
    gust = {"rajada +VC": (vc, 1 + dn(cfg.gust_vc_ms, vc)), "rajada −VC": (vc, 1 - dn(cfg.gust_vc_ms, vc)),
            "rajada +VD": (vd, 1 + dn(cfg.gust_vd_ms, vd)), "rajada −VD": (vd, 1 - dn(cfg.gust_vd_ms, vd))}
    vn = VnDiagram(vs1, vs_neg, va, vc, vd, cfg.n_max, cfg.n_min, cfg.gust_vc_ms, cfg.gust_vd_ms, kg, mu,
                   {"V": v, "n_pos": n_pos, "n_neg": n_neg}, gust)
    vn.n_design_pos = max(cfg.n_max, max(n for _v, n in gust.values()))
    vn.n_design_neg = min(cfg.n_min, min(n for _v, n in gust.values()))
    if vn.n_design_pos > cfg.n_max + 1e-6:
        perf.warnings.append(f"A rajada de projeto leva a n = {vn.n_design_pos:.2f}, acima do n de manobra "
                             f"({cfg.n_max:.2f}): a estrutura deve ser dimensionada para a rajada.")
    if vc < va:
        perf.warnings.append("VC menor que VA: confira a velocidade de cruzeiro.")
    return vn


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #


def figures(perf: FlightPerformance, out_dir) -> List[Tuple[object, str]]:
    from pathlib import Path

    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = perf.curve
    figs = []
    fig = Figure(figsize=(11, 4), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    ok = c.feasible
    a1.plot(c.speed[ok], c.drag[ok], color="#0072B2", label="arrasto (empuxo requerido)")
    a1.plot(c.speed, c.thrust, color="#D55E00", label="empuxo disponível")
    a2.plot(c.speed[ok], c.power_required[ok], color="#0072B2", label="potência requerida")
    a2.plot(c.speed, c.power_available, color="#D55E00", label="potência disponível")
    for ax in (a1, a2):
        for v, lab, col in ((perf.stall_speed, "Vs", "#999999"), (perf.v_md, "V(L/D)max", "#009E73"),
                            (perf.v_mp, "Vmp", "#CC79A7"), (perf.v_max, "Vmax", "#E69F00")):
            if math.isfinite(v):
                ax.axvline(v, color=col, ls=":", lw=1)
                ax.text(v, ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] else 0, lab, rotation=90, fontsize=7,
                        va="top", ha="right", color=col)
        ax.set_xlabel("V [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    a1.set_ylabel("força [N]")
    a2.set_ylabel("potência [W]")
    a1.set_title(f"Empuxo requerido e disponível ({perf.mass_kg:.2f} kg, {c.altitude_m:.0f} m)", fontsize=10)
    a2.set_title("Potência requerida e disponível", fontsize=10)
    p = out / "desempenho_empuxo_potencia.png"
    fig.savefig(p)
    figs.append((p, "Empuxo e potência requeridos e disponíveis em voo nivelado."))

    fig = Figure(figsize=(11, 4), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(c.speed[ok], c.rc[ok], color="#0072B2")
    a1.axhline(0, color="#999999", lw=0.8)
    a1.plot([perf.v_y], [perf.rc_max], "o", color="#D55E00", label=f"Vy = {perf.v_y:.1f} m/s")
    a1.set_xlabel("V [m/s]")
    a1.set_ylabel("razão de subida [m/s]")
    a1.legend(fontsize=7)
    a1.set_title("Subida", fontsize=10)
    if perf.ceiling:
        h, r = zip(*perf.ceiling)
        a2.plot(r, h, color="#009E73", marker="o", ms=2)
        a2.axvline(0, color="#999999", lw=0.8)
        a2.set_xlabel("razão de subida máxima [m/s]")
        a2.set_ylabel("altitude [m]")
        top = max(h)
        names = [f"{k} {v:.0f} m" if math.isfinite(v) else f"{k} acima de {top:.0f} m" for k, v in
                 (("serviço", perf.ceiling_service), ("absoluto", perf.ceiling_absolute))]
        a2.set_title("Teto: " + ", ".join(names),
                     fontsize=9)
    tv = [t for t in perf.turn if math.isfinite(t.radius)]
    if tv:
        a3.plot([t.speed for t in tv], [t.radius for t in tv], color="#CC79A7", label="raio")
        tw = a3.twinx()
        tw.plot([t.speed for t in tv], [t.n for t in tv], color="#E69F00", ls="--", label="n")
        tw.set_ylabel("fator de carga n", color="#B07000")
        tw.grid(False)
        a3.set_xlabel("V [m/s]")
        a3.set_ylabel("raio de curva [m]")
        a3.set_title("Curva coordenada (limite: estol, estrutura ou empuxo)", fontsize=9)
    for ax in (a1, a2, a3):
        ax.grid(alpha=0.3)
    p = out / "desempenho_subida_teto_curva.png"
    fig.savefig(p)
    figs.append((p, "Razão de subida, teto e curva coordenada."))

    if perf.vn is not None:
        vn = perf.vn
        fig = Figure(figsize=(9, 5), dpi=130, layout="constrained")
        ax = fig.subplots()
        d = vn.maneuver
        ax.plot(d["V"], d["n_pos"], color="#0072B2", lw=2, label="manobra")
        ax.plot(d["V"], d["n_neg"], color="#0072B2", lw=2)
        ax.plot([vn.vd, vn.vd], [0, vn.n_max], color="#0072B2", lw=2)
        for name, (v, n) in vn.gust_points.items():
            ax.plot([0, v], [1, n], color="#D55E00", ls="--", lw=1)
            ax.plot([v], [n], "o", color="#D55E00", ms=4)
        ax.plot([], [], color="#D55E00", ls="--", label="rajada (Pratt)")
        for v, lab in ((vn.vs1, "Vs1"), (vn.va, "VA"), (vn.vc, "VC"), (vn.vd, "VD")):
            ax.axvline(v, color="#999999", ls=":", lw=1)
            ax.text(v, ax.get_ylim()[0], f" {lab}", fontsize=8, va="bottom")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axhline(1, color="#999999", lw=0.5, ls=":")
        ax.set_xlabel("V equivalente [m/s]")
        ax.set_ylabel("fator de carga n")
        ax.set_title(f"Diagrama V-n ({perf.mass_kg:.2f} kg): n de projeto {vn.n_design_pos:.2f} / "
                     f"{vn.n_design_neg:.2f}", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        p = out / "diagrama_vn.png"
        fig.savefig(p)
        figs.append((p, "Diagrama V-n de manobra e rajada."))
    return figs

r"""Autoridade de controle: rotação na decolagem, rolamento, leme e trimagem.

**Rotação.** Na corrida, com a atitude de solo, a aeronave gira em torno do
contato do trem principal :math:`G`. Somam-se em torno de :math:`G` o
momento aerodinâmico (VLM em efeito solo, profundor no curso máximo de
cabrar), o da sustentação e do arrasto aplicados no ponto de referência, o
do peso no CG e o da tração na linha de tração:

.. math:: M_G = M_{ref} + (z_{ref}-z_G)D - (x_{ref}-x_G)L + (x_{CG}-x_G)W - (z_T-z_G)T + (z_{CG}-z_G)\,m a

O último termo é o da inércia: :math:`G` anda com a aeronave, que ainda está
acelerando na corrida com :math:`m a = T - D - \mu (W - L)`. Sem ele a tração
inteira apareceria como momento de picar em torno do trem, mesmo passando
pelo CG, e quase nenhum avião leve rodaria no papel.

e :math:`\ddot\theta = M_G / (I_{yy} + m\,r_{CG,G}^2)`. A rotação é possível
quando :math:`\ddot\theta` passa do mínimo pedido (Sadraey, *Aircraft
Design*, cap. 12, sugere 7 a 15 °/s² para aviões pequenos). O mesmo cálculo
dá a menor velocidade de rotação e o **limite dianteiro do CG**.

**Rolamento.** Rolamento permanente com o aileron no curso máximo
(:math:`C_{l\delta}\delta + C_{lp}\hat p = 0`) somado à constante de tempo do
modo de rolamento: :math:`t_{30} \approx \tau + 30°/p`.

**Leme.** Deflexão que anula a guinada da derrapagem do vento de través na
velocidade de rotação, e o maior vento de través que o curso do leme segura.

**Trimagem.** Deflexão do profundor para :math:`C_m = 0` de :math:`1{,}1V_s`
até a velocidade máxima, com o CG carregado e vazio.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

G = 9.80665


@dataclass
class RotationCase:
    name: str
    cg_x: float
    speeds: np.ndarray
    theta_ddot: np.ndarray        # [°/s²]
    deflection: float             # curso usado [°]
    at_vr: float                  # θ̈ na velocidade de rotação
    v_min_rotation: float         # menor V com θ̈ ≥ meta


@dataclass
class TrimLine:
    name: str
    cg_x: float
    speeds: np.ndarray
    deflection: np.ndarray
    limit: float
    limit_up: float = 0.0


@dataclass
class ControlAuthority:
    pitch: str
    roll: str
    yaw: str
    v_rotation: float
    target_accel: float
    gear_x: float
    rotation: List[RotationCase] = field(default_factory=list)
    forward_cg_limit: float = float("nan")
    roll_rows: List[Dict[str, object]] = field(default_factory=list)
    rudder: Dict[str, object] = field(default_factory=dict)
    trims: List[TrimLine] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    #: Fator viscoso do comando de arfagem na rotação (XFOIL / perfil fino).
    pitch_effectiveness: float = 1.0

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "profundor / aileron / leme": f"{self.pitch or '—'} / {self.roll or '—'} / {self.yaw or '—'}",
            "V de rotação [m/s]": self.v_rotation,
            "trem principal x [m]": self.gear_x,
        }
        if abs(self.pitch_effectiveness - 1.0) > 1e-6:
            out["eficácia viscosa do comando de arfagem (XFOIL / VLM)"] = self.pitch_effectiveness
        for r in self.rotation:
            out[f"θ̈ na rotação, CG {r.name} [°/s²]"] = r.at_vr
            out[f"menor V de rotação, CG {r.name} [m/s]"] = r.v_min_rotation
        if math.isfinite(self.forward_cg_limit):
            out["limite dianteiro do CG [m]"] = self.forward_cg_limit
        for row in self.roll_rows:
            out[f"tempo para 30°, {row['condicao']} [s]"] = row["t30_s"]
        if self.rudder:
            if self.rudder.get("vento_ms", 0) > 0:
                out["leme no vento de través [°]"] = self.rudder.get("deflexao_deg")
            out["vento de través máximo [m/s]"] = self.rudder.get("vento_max_ms")
        for t in self.trims:
            finite = t.deflection[np.isfinite(t.deflection)]
            if finite.size:
                out[f"trimagem, CG {t.name} [°]"] = f"{finite.min():+.1f} a {finite.max():+.1f}"
        return out


def _gear_moment(solver, aircraft, alpha, deflections, speed, rho, polar_curve, mass, cg, gear, thrust, z_t,
                 iyy, friction: float = 0.05) -> float:
    """θ̈ [°/s²] em torno do trem principal."""
    sol = solver.solve(alpha, deflections=deflections)
    s, c = aircraft.reference_area, aircraft.reference_chord
    q = 0.5 * rho * speed ** 2
    lift = q * s * sol.cl
    drag = q * s * float(polar_curve.cd_at(np.array([max(sol.cl, 0.0)]))[0])
    x_ref, z_ref = aircraft.cg_x, aircraft.cg_z
    xg, zg = gear
    m_ref = q * s * c * sol.cm
    w = mass * G
    accel_force = thrust - drag - friction * max(w - lift, 0.0)
    m_g = (m_ref + (z_ref - zg) * drag - (x_ref - xg) * lift + (cg[0] - xg) * w - (z_t - zg) * thrust
           + (cg[1] - zg) * accel_force)
    i_g = iyy + mass * ((cg[0] - xg) ** 2 + (cg[1] - zg) ** 2)
    return math.degrees(m_g / i_g)


def analyze_control(aircraft, polar_curve, roles: Dict[str, str], wb, perf, dyn, mass: float, rho: float,
                    thrust_model, electric: bool, cfg, perf_cfg, v_rotation: float,
                    crosswind_ms: float, effectiveness=None) -> ControlAuthority:
    from aircraft.controls import ControlAnalyzer

    pitch, roll, yaw = roles.get("pitch", ""), roles.get("roll", ""), roles.get("yaw", "")
    mac = aircraft.wing.mean_aerodynamic_chord
    lg = getattr(aircraft, "landing_gear", None)
    if lg is not None and math.isfinite(getattr(lg, "main_x", float("nan"))):
        gear_x = float(lg.main_x)                  # trem definido na Geometria vale primeiro
    else:
        gear_x = cfg.main_gear_x_m if cfg.main_gear_x_m != 0 else wb.loaded.cg_x + 0.15 * mac
    gear = (gear_x, -perf_cfg.wing_height_m)
    res = ControlAuthority(pitch, roll, yaw, v_rotation, cfg.rotation_accel_deg_s2, gear_x)
    iyy = wb.inertia[1]
    sigma = rho / 1.225

    def thrust_at(v):
        t = float(np.asarray(thrust_model.thrust(np.array([v])), float)[0])
        return t if electric else t * sigma

    # -- rotação ---------------------------------------------------------- #
    mu = float(getattr(perf_cfg, "rolling_friction", 0.05))
    if pitch:
        ground = ControlAnalyzer(aircraft, ground_height=perf_cfg.wing_height_m)
        der = ground.derivative(pitch, perf_cfg.ground_alpha_deg)
        # Curso que cabra: mesmo sinal de Cm_delta (momento positivo = cabrar).
        dmax = der.limit(der.cm_delta)
        delta = math.copysign(dmax, der.cm_delta)
        # O VLM superestima a eficácia de um flape simples; com as polares
        # defletidas do XFOIL a deflexão vira a equivalente viscosa.
        k = effectiveness.factor(pitch, delta) if effectiveness is not None else 1.0
        res.pitch_effectiveness = float(k)
        delta_vlm = delta * k
        speeds = np.linspace(0.5 * perf.stall_speed, 1.6 * max(v_rotation, perf.stall_speed), 25)
        cases = [("carregado", wb.loaded), ("vazio", wb.empty)]
        for name, case in cases:
            cg = (case.cg_x, case.cg_z)
            m = case.mass_kg
            acc = np.array([_gear_moment(ground.solver, aircraft, perf_cfg.ground_alpha_deg, {pitch: delta_vlm}, v, rho,
                                         polar_curve, m, cg, gear, thrust_at(v), cfg.thrust_line_z_m, iyy, mu)
                            for v in speeds])
            at_vr = float(np.interp(v_rotation, speeds, acc))
            okv = speeds[acc >= cfg.rotation_accel_deg_s2]
            res.rotation.append(RotationCase(name, cg[0], speeds, acc, delta, at_vr,
                                             float(okv.min()) if okv.size else float("nan")))
        # Limite dianteiro: CG que dá exatamente a aceleração mínima em VR.
        xs = np.linspace(wb.loaded.cg_x - 0.6 * mac, gear_x - 0.01 * mac, 40)
        acc = np.array([_gear_moment(ground.solver, aircraft, perf_cfg.ground_alpha_deg, {pitch: delta_vlm}, v_rotation,
                                     rho, polar_curve, mass, (x, wb.loaded.cg_z), gear, thrust_at(v_rotation),
                                     cfg.thrust_line_z_m, iyy, mu) for x in xs])
        good = xs[acc >= cfg.rotation_accel_deg_s2]
        res.forward_cg_limit = float(good.min()) if good.size else float("nan")
        for r in res.rotation:
            if r.at_vr < cfg.rotation_accel_deg_s2:
                res.warnings.append(
                    f"Com o CG {r.name}, o profundor dá {r.at_vr:.1f} °/s² na rotação ({v_rotation:.1f} m/s), "
                    f"abaixo de {cfg.rotation_accel_deg_s2:.0f} °/s²: a decolagem pode não rodar. Aumente o "
                    "profundor ou o curso, recue o CG ou aproxime o trem principal do CG.")
        if not good.size:
            res.warnings.append("Nenhuma posição de CG à frente do trem permite rodar com a aceleração pedida.")
    else:
        res.warnings.append("Nenhum comando de arfagem identificado: rotação e trimagem não avaliadas.")

    # -- rolamento -------------------------------------------------------- #
    if roll:
        free = ControlAnalyzer(aircraft)
        tau = dyn.mode("rolamento").tau if dyn is not None and dyn.mode("rolamento") is not None else 0.0
        for name, v in (("aproximação", cfg.approach_factor * perf.stall_speed), ("cruzeiro", dyn.speed if dyn else
                                                                                 perf.v_md)):
            cl = mass * G / (0.5 * rho * v * v * aircraft.reference_area)
            a = polar_curve.alpha_at(cl)
            rp = free.roll_rate(a, roll, speed_ms=v)
            t30 = (tau if math.isfinite(tau) and tau > 0 else 0.0) + 30.0 / max(abs(rp.rate_deg_s), 1e-9)
            res.roll_rows.append({"condicao": name, "V_ms": v, "deflexao_deg": rp.deflection,
                                  "pb_2V": rp.helix_angle, "taxa_deg_s": rp.rate_deg_s, "t30_s": t30,
                                  "meta_s": cfg.roll_time_30_s})
            if t30 > cfg.roll_time_30_s:
                res.warnings.append(f"Rolamento em {name}: {t30:.2f} s para 30°, acima de {cfg.roll_time_30_s:.1f} s.")

    # -- leme no vento de través ----------------------------------------- #
    if yaw:
        free = ControlAnalyzer(aircraft)
        # Sem vento de través informado, avalia 5° de derrapagem só para achar o máximo.
        beta = math.degrees(math.atan2(crosswind_ms, v_rotation)) if crosswind_ms > 0 else 5.0
        cl = mass * G / (0.5 * rho * v_rotation ** 2 * aircraft.reference_area)
        a = polar_curve.alpha_at(min(cl, polar_curve.cl_max))
        sol = free.balance_yaw(a, beta, yaw)
        lim = free.derivative(yaw, a).max_deflection
        beta_max = beta * lim / abs(sol.deflection) if abs(sol.deflection) > 1e-9 else float("inf")
        res.rudder = {"V_ms": v_rotation, "vento_ms": crosswind_ms, "beta_deg": beta, "deflexao_deg": sol.deflection, "curso_deg": lim,
                      "vento_max_ms": v_rotation * math.tan(math.radians(min(beta_max, 89.0)))}
        if crosswind_ms > 0 and not sol.within_limit:
            res.warnings.append(f"O leme precisa de {sol.deflection:.1f}° para o vento de través de "
                                f"{crosswind_ms:.1f} m/s na rotação (curso {lim:.0f}°).")

    # -- trimagem no envelope -------------------------------------------- #
    if pitch:
        v_top = perf.v_max if math.isfinite(perf.v_max) else 3 * perf.stall_speed
        speeds = np.linspace(1.1 * perf.stall_speed, v_top, 12)
        for name, case in (("carregado", wb.loaded), ("vazio", wb.empty)):
            plane = copy.deepcopy(aircraft)
            plane.cg_x, plane.cg_z = case.cg_x, case.cg_z
            ca = ControlAnalyzer(plane)
            defl = []
            for v in speeds:
                cl = case.mass_kg * G / (0.5 * rho * v * v * plane.reference_area)
                try:
                    defl.append(ca.trim(polar_curve.alpha_at(cl), pitch).deflection)
                except Exception:  # noqa: BLE001
                    defl.append(float("nan"))
            pd = ca.derivative(pitch, 0.0)
            line = TrimLine(name, case.cg_x, speeds, np.array(defl), pd.limit(1.0), pd.limit(-1.0))
            res.trims.append(line)
            over = [pd.limit(d) for d in line.deflection if np.isfinite(d) and abs(d) > pd.limit(d)]
            if over:
                res.warnings.append(f"Trimagem com o CG {name} passa do curso do profundor ({over[0]:.0f}°) em parte "
                                    "do envelope.")
    return res


def figures(res: ControlAuthority, out_dir) -> List[Tuple[object, str]]:
    from pathlib import Path

    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = []
    fig = Figure(figsize=(11, 4), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    colors = {"carregado": "#0072B2", "vazio": "#D55E00"}
    for r in res.rotation:
        a1.plot(r.speeds, r.theta_ddot, color=colors.get(r.name, "#555"), label=f"CG {r.name} ({r.cg_x:.3f} m)")
    a1.axhline(res.target_accel, color="#999999", ls="--", lw=1, label="mínimo pedido")
    a1.axvline(res.v_rotation, color="#009E73", ls=":", lw=1, label="V de rotação")
    a1.set_xlabel("V [m/s]")
    a1.set_ylabel("aceleração angular em torno do trem [°/s²]")
    a1.set_title("Rotação na decolagem (profundor no curso máximo)", fontsize=10)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=7)
    for t in res.trims:
        a2.plot(t.speeds, t.deflection, color=colors.get(t.name, "#555"), marker="o", ms=3, label=f"CG {t.name}")
        a2.axhline(t.limit, color="#999999", ls="--", lw=1)
        a2.axhline(-(getattr(t, "limit_up", 0.0) or t.limit), color="#999999", ls="--", lw=1)
    a2.set_xlabel("V [m/s]")
    a2.set_ylabel("deflexão do profundor para trimar [°]")
    a2.set_title("Trimagem no envelope", fontsize=10)
    a2.grid(alpha=0.3)
    if res.trims:
        a2.legend(fontsize=7)
    p = out / "controle_rotacao_trimagem.png"
    fig.savefig(p)
    figs.append((p, "Rotação na decolagem e deflexão de trimagem do profundor."))
    return figs

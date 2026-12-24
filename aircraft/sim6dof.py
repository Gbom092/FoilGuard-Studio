r"""Simulação no tempo, com 6 graus de liberdade, da decolagem e do pouso.

Corpo rígido (eixos do corpo: x à frente, y à direita, z para baixo; terra
NED com a pista em z = 0), integrado por Runge–Kutta de 4ª ordem.

Aerodinâmica (coeficientes em torno do CG):

* CL, CD e Cm de α vêm da **polar não linear** da última análise completa
  (com o estol do acoplamento viscoso);
* efeito solo **variando com a altura**: o VLM linear com a imagem do solo dá,
  em várias alturas, a razão de CLα, a de arrasto induzido e o ΔCm, que são
  interpolados pela altura da asa a cada passo;
* derivadas dinâmicas e de comando do próprio VLM, em convenção padrão
  (CLq, Cmq, Cmα̇, CYβ, Clβ, Cnβ, Clp, Cnp, Clr, Cnr, CYr e as dos comandos);
* tração do modelo de propulsão, na linha de tração.

Trem de pouso: três rodas (triciclo ou convencional) como molas com
amortecedor; atrito de rolamento (ou de frenagem no pouso) na direção da roda
e força lateral de pneu saturada em μ·N. A bequilha segue o leme.

Piloto (controladores simples, ganhos pela eficácia de cada comando):

* decolagem: profundor neutro até V_R; depois leva a atitude a θ de rotação
  numa taxa fixa e, no ar, a θ de subida; leme segura o eixo da pista e o
  aileron as asas niveladas;
* pouso: rampa de planeio com potência reduzida, arredondamento a uma altura
  dada, toque, profundor neutro e freio. Com través, o piloto adaptativo vem
  em caranguejo (inclina para corrigir a deriva e deixa o nariz no vento) e,
  no arredondamento, alinha o nariz com o leme e baixa a asa do lado do vento.

Vento: través constante e rajada lateral 1−cos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

G = 9.80665


# --------------------------------------------------------------------------- #
@dataclass
class SimSettings:
    mode: str = "decolagem"                 # decolagem | pouso
    mass_kg: float = 0.0
    inertia: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: float = 1.225
    vr_factor: float = 1.10                 # V_R = fator × V_estol (solo)
    theta_rotation_deg: float = 10.0
    rotation_rate_deg_s: float = 12.0
    theta_climb_deg: float = 8.0
    target_height_m: float = 5.0
    crosswind_ms: float = 0.0               # positivo = vento vindo da direita
    gust_ms: float = 0.0
    gust_start_s: float = 2.0
    gust_length_s: float = 1.0
    gear: str = "triciclo"                  # triciclo | convencional
    gear_height_m: float = 0.12             # altura do CG acima do contato das rodas
    gear_track_m: float = 0.0               # 0 = 15 % da envergadura
    main_gear_x: float = float("nan")       # x (geometria) do trem principal
    third_wheel_x: float = float("nan")     # bequilha (triciclo) ou bequilha de cauda
    tail_bumper_x: float = float("nan")     # ponto de toque da cauda (tail strike)
    rolling_friction: float = 0.05
    brake_friction: float = 0.08
    side_friction: float = 0.6
    gear_static_deflection_m: float = 0.02  # deflexão estática de cada roda
    gear_damping: float = 0.6               # ζ do amortecedor
    pilot: str = "adaptativo"               # adaptativo | fixo
    alpha_dot_tau_s: float = 0.02           # filtro da derivada de α
    approach_height_m: float = 10.0
    glide_deg: float = 4.0
    approach_factor: float = 1.3
    flare_height_m: float = 0.8
    dt: float = 0.004
    t_max: float = 30.0


@dataclass
class AeroTables:
    """Tudo o que o integrador precisa da aeronave."""

    s: float
    c: float
    b: float
    alpha: np.ndarray                       # [°]
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    cd0: float
    cl_max: float
    ge_hb: np.ndarray                       # h/b
    ge_cla: np.ndarray                      # CLα(h)/CLα(∞)
    ge_cdi: np.ndarray                      # CDi(h)/CDi(∞)
    ge_dcm: np.ndarray                      # ΔCm (h) no α de referência, por rad
    der: Dict[str, float]                   # derivadas por rad (convenção padrão)
    ctl: Dict[str, Dict[str, float]]        # comando -> derivadas por rad
    ctl_max: Dict[str, float]               # comando -> curso máx [°]
    roles: Dict[str, str]
    thrust: Callable[[float], float]
    thrust_z: float                          # linha de tração abaixo do CG [m] (corpo)
    wing_z: float                            # altura da asa acima do CG [m]
    #: Ganho dos comandos na esteira da hélice, ``(papel, V, manete) -> fator``.
    control_gain: Optional[Callable[[str, float, float], float]] = None
    #: Curso com o bordo de fuga para cima [°], quando é diferente.
    ctl_up: Dict[str, float] = field(default_factory=dict)

    def limit(self, role: str, sign: float) -> float:
        """Curso [rad] no sentido de ``sign`` (positivo: bordo de fuga desce)."""
        full = self.ctl_max.get(role, 25.0)
        return math.radians(getattr(self, "ctl_up", {}).get(role, full) if sign < 0 else full)

    def coeffs(self, alpha_deg: float, hb: float) -> Tuple[float, float, float]:
        cl = float(np.interp(alpha_deg, self.alpha, self.cl))
        cd = float(np.interp(alpha_deg, self.alpha, self.cd))
        cm = float(np.interp(alpha_deg, self.alpha, self.cm))
        if np.isfinite(hb) and hb < self.ge_hb[-1]:
            k_cl = float(np.interp(hb, self.ge_hb, self.ge_cla))
            k_cd = float(np.interp(hb, self.ge_hb, self.ge_cdi))
            dcm = float(np.interp(hb, self.ge_hb, self.ge_dcm))
            cl = cl * k_cl
            cd = self.cd0 + (cd - self.cd0) * k_cd
            cm = cm + dcm * math.radians(alpha_deg)
        return cl, cd, cm


def _std_solve(solver, alpha, beta_std=0.0, rates_std=(0.0, 0.0, 0.0), deflections=None):
    """Solução do VLM em convenção padrão de mecânica de voo.

    Geometria: x para trás, z para cima. Corpo: x à frente, z para baixo.
    β padrão = −β da geometria; p = −p_geo, q = q_geo, r = −r_geo; Cl e Cn
    trocam de sinal; CY não.
    """
    p, q, r = rates_std
    sol = solver.solve(alpha, -beta_std, (-p, q, -r), deflections)
    return sol.cl, sol.cdi, sol.cm, sol.cy, -sol.croll, -sol.cn


def build_tables(aircraft, polar, thrust_model, settings: SimSettings, config=None) -> AeroTables:
    from aircraft.analysis import configure_solver
    from aircraft.controls import ControlAnalyzer, classify_controls
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    mesh = build_mesh(aircraft)
    cg = (aircraft.cg_x, 0.0, aircraft.cg_z)
    sref, cref, bref = aircraft.reference_area, aircraft.reference_chord, aircraft.reference_span
    solver = VLMSolver(mesh, sref, cref, bref, cg=cg)
    if config is not None:
        configure_solver(solver, aircraft, config)
    pts = sorted(polar.points, key=lambda p: p.alpha)
    al = np.array([p.alpha for p in pts], float)
    cl = np.array([p.cl for p in pts], float)
    cd = np.array([p.cd for p in pts], float)
    cm = np.array([p.cm for p in pts], float)
    a_ref = 4.0
    # Polar trimada por comando: o Cm dela é zero por construção e o CL já
    # inclui a deflexão. A simulação comanda a deflexão, então precisa da
    # aeronave com o comando neutro (senão ficaria sem estabilidade estática).
    trimmed = [getattr(p, "cm_neutral", float("nan")) for p in pts]
    trim_defl = np.array([float(getattr(p, "deflection", 0.0) or 0.0) for p in pts])
    if np.any(np.abs(trim_defl) > 1e-9):
        cm = np.where(np.isfinite(trimmed), trimmed, cm)
    # Derivadas (por rad), em convenção padrão.
    d = math.radians(1.0)
    st = 0.02
    base = _std_solve(solver, a_ref)
    der: Dict[str, float] = {}
    q_p, q_m = _std_solve(solver, a_ref, 0, (0, st, 0)), _std_solve(solver, a_ref, 0, (0, -st, 0))
    der["CLq"] = (q_p[0] - q_m[0]) / (2 * st)
    der["Cmq"] = (q_p[2] - q_m[2]) / (2 * st)
    b_p, b_m = _std_solve(solver, a_ref, 2.0), _std_solve(solver, a_ref, -2.0)
    for i, k in ((3, "CY"), (4, "Cl"), (5, "Cn")):
        der[k + "beta"] = (b_p[i] - b_m[i]) / math.radians(4.0)
    from aircraft.lateral import body_yaw_slope

    der["Cnbeta"] -= body_yaw_slope(aircraft)       # a fuselagem desestabiliza
    for j, nm in ((0, "p"), (2, "r")):
        rp = [0.0, 0.0, 0.0]
        rm = [0.0, 0.0, 0.0]
        rp[j], rm[j] = st, -st
        sp, sm = _std_solve(solver, a_ref, 0, tuple(rp)), _std_solve(solver, a_ref, 0, tuple(rm))
        for i, k in ((3, "CY"), (4, "Cl"), (5, "Cn")):
            der[k + nm] = (sp[i] - sm[i]) / (2 * st)
    a_p, a_m = _std_solve(solver, a_ref + 1), _std_solve(solver, a_ref - 1)
    cla = (a_p[0] - a_m[0]) / math.radians(2.0)
    der["CLalpha_vlm"] = cla
    # Cmα̇ pelo atraso do downwash na empenagem (como na estabilidade dinâmica).
    der["Cmadot"] = 0.0
    der["CLadot"] = 0.0
    tail = aircraft.horizontal_tail
    if tail is not None:
        root = tail.sections[0]
        lt = tail.position[0] + root.offset + 0.25 * root.chord - aircraft.cg_x
        vh = tail.area / sref * lt / cref
        ar = aircraft.wing.aspect_ratio
        ar_h = tail.span ** 2 / tail.area
        cla_h = 2 * math.pi * ar_h / (2 + math.sqrt(4 + ar_h ** 2))
        der["Cmadot"] = -2 * 0.9 * vh * cla_h * (lt / cref) * (2 * cla / (math.pi * ar))
        der["CLadot"] = -der["Cmadot"] * cref / max(lt, 1e-6)
    # Comandos.
    ctl: Dict[str, Dict[str, float]] = {}
    ctl_max: Dict[str, float] = {}
    ctl_up: Dict[str, float] = {}
    roles: Dict[str, str] = {}
    if mesh.control_names:
        try:
            roles = classify_controls(ControlAnalyzer(aircraft, mesh=mesh).derivatives(a_ref))
        except Exception:  # noqa: BLE001
            roles = {}
        maxes = {c.name: c for s in aircraft.surfaces for c in s.controls}
        for role, name in roles.items():
            sp = _std_solve(solver, a_ref, deflections={name: 2.0})
            sm = _std_solve(solver, a_ref, deflections={name: -2.0})
            k = math.radians(4.0)
            ctl[role] = {"CL": (sp[0] - sm[0]) / k, "Cm": (sp[2] - sm[2]) / k, "CY": (sp[3] - sm[3]) / k,
                         "Cl": (sp[4] - sm[4]) / k, "Cn": (sp[5] - sm[5]) / k}
            item = maxes.get(name)
            ctl_max[role] = item.limit(1.0) if item is not None else 25.0
            if item is not None and item.limit(-1.0) != ctl_max[role]:
                ctl_up[role] = item.limit(-1.0)
        if "pitch" in ctl and np.any(np.abs(trim_defl) > 1e-9):
            cl = cl - ctl["pitch"]["CL"] * np.radians(trim_defl)
    # Efeito solo em várias alturas (h = altura da asa ao solo).
    hb = np.array([0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2])
    ref_lo, ref_hi = base, a_p
    cla_inf = cla
    cdi_inf = max(base[1], 1e-6)
    k_cla, k_cdi, dcm = [], [], []
    for h in hb:
        gs = VLMSolver(mesh, sref, cref, bref, cg=cg, ground_height=float(h * bref))
        lo, hi = _std_solve(gs, a_ref - 1), _std_solve(gs, a_ref + 1)
        mid = _std_solve(gs, a_ref)
        k_cla.append(((hi[0] - lo[0]) / math.radians(2.0)) / cla_inf)
        k_cdi.append(min(1.0, max(mid[1], 0.0) / cdi_inf * (base[0] / max(mid[0], 1e-6)) ** 2))
        dcm.append((mid[2] - base[2]) / math.radians(a_ref))
    hb = np.append(hb, 5.0)
    k_cla.append(1.0)
    k_cdi.append(1.0)
    dcm.append(0.0)
    wing_z = float(aircraft.wing.position[2] - aircraft.cg_z)
    return AeroTables(sref, cref, bref, al, cl, cd, cm, float(np.min(cd)), float(np.max(cl)), hb,
                      np.array(k_cla), np.array(k_cdi), np.array(dcm), der, ctl, ctl_max, roles,
                      thrust_model, 0.0, wing_z, ctl_up=ctl_up)


# --------------------------------------------------------------------------- #
def _rot(phi: float, theta: float, psi: float) -> np.ndarray:
    """Matriz corpo → terra (sequência 3-2-1)."""
    cf, sf, ct, s_t, cp, sp = math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), math.cos(psi), \
        math.sin(psi)
    return np.array([
        [ct * cp, sf * s_t * cp - cf * sp, cf * s_t * cp + sf * sp],
        [ct * sp, sf * s_t * sp + cf * cp, cf * s_t * sp - sf * cp],
        [-s_t, sf * ct, cf * ct],
    ])


@dataclass
class SimResult:
    mode: str
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    h: np.ndarray
    v: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    q: np.ndarray
    elevator: np.ndarray
    aileron: np.ndarray
    rudder: np.ndarray
    wind: np.ndarray
    loads: np.ndarray                         # (n, 3) normal das rodas [N]
    events: Dict[str, float] = field(default_factory=dict)
    roles: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    point_mass_distance: float = float("nan")
    throttle: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def summary(self) -> Dict[str, object]:
        e = self.events
        out: Dict[str, object] = {"Manobra": self.mode,
                                  "Comandos (profundor / aileron / leme)":
                                      " / ".join(self.roles.get(k, "—") for k in ("pitch", "roll", "yaw"))}
        labels = (("vr", "V de rotação [m/s]"), ("t_rot", "Início da rotação [s]"),
                  ("x_lof", "Distância até sair do chão [m]"), ("t_lof", "Tempo até sair do chão [s]"),
                  ("v_lof", "V de saída do chão [m/s]"), ("x_target", "Distância até a altura alvo [m]"),
                  ("theta_max", "Atitude máxima [°]"), ("alpha_max", "α máximo [°]"),
                  ("q_max", "Taxa de arfagem máxima [°/s]"), ("y_ground", "Desvio lateral máximo no chão [m]"),
                  ("y_max", "Desvio lateral máximo (com o trecho no ar) [m]"),
                  ("phi_max", "Inclinação máxima [°]"), ("x_td", "Toque: distância desde o início [m]"),
                  ("sink_td", "Razão de descida no toque [m/s]"), ("v_td", "V no toque [m/s]"),
                  ("roll_landing", "Corrida no chão após o toque [m]"), ("load_max", "Maior carga numa roda [N]"))
        for k, lab in labels:
            if k in e and math.isfinite(e[k]):
                out[lab] = e[k]
        if math.isfinite(self.point_mass_distance):
            out["Decolagem de ponto de massa (comparação) [m]"] = self.point_mass_distance
        return out


def simulate(tab: AeroTables, aircraft, s: SimSettings) -> SimResult:
    """Integra a manobra e devolve as séries temporais e os eventos."""
    m = s.mass_kg
    ixx, iyy, izz = s.inertia
    rho = s.density
    sref, cref, bref = tab.s, tab.c, tab.b
    cg_x, cg_z = aircraft.cg_x, aircraft.cg_z

    def body(xg: float, yg: float, zg: float) -> np.ndarray:
        return np.array([-(xg - cg_x), yg, -(zg - cg_z)])

    mac_le = aircraft.cg_x - 0.25 * cref
    tri = s.gear == "triciclo"
    main_x = s.main_gear_x if math.isfinite(s.main_gear_x) else (cg_x + 0.15 * cref if tri else cg_x - 0.20 * cref)
    if math.isfinite(s.third_wheel_x):
        third_x = s.third_wheel_x
    elif tri:
        fus = aircraft.fuselage
        third_x = (fus.nose_x(aircraft.wing.position[0]) + 0.05 * fus.length) if fus is not None else \
            mac_le - 0.6 * cref
    else:
        ht = aircraft.horizontal_tail
        third_x = (ht.position[0] + ht.sections[0].offset + ht.sections[0].chord) if ht is not None else \
            cg_x + 3 * cref
    track = s.gear_track_m if s.gear_track_m > 0 else 0.15 * bref
    zc = cg_z - s.gear_height_m
    wheels = [body(main_x, 0.5 * track, zc), body(main_x, -0.5 * track, zc)]
    if tri:
        wheels.append(body(third_x, 0.0, zc))
    else:
        # Bequilha de cauda mais alta: o avião parado fica cabrado.
        wheels.append(body(third_x, 0.0, cg_z - 0.35 * s.gear_height_m))
    wheels = np.array(wheels)
    bumper = None
    if tri:
        ht = aircraft.horizontal_tail
        fus = aircraft.fuselage
        if math.isfinite(s.tail_bumper_x):
            bx = s.tail_bumper_x
        elif fus is not None:
            bx = fus.nose_x(aircraft.wing.position[0]) + 0.92 * fus.length
        else:
            bx = ht.position[0] if ht is not None else cg_x + 2 * cref
        bz = cg_z - (0.5 * fus.max_width if fus is not None else 0.5 * s.gear_height_m)
        bumper = body(bx, 0.0, bz)
    # Rigidez para ~2 cm de deflexão estática em cada roda (pela parcela de
    # peso que ela leva no equilíbrio de momentos), amortecimento ζ ≈ 0,6.
    xa, xb = abs(wheels[0, 0]), abs(wheels[2, 0])
    share_main = xb / max(xa + xb, 1e-9)
    loads0 = np.array([0.5 * share_main, 0.5 * share_main, 1.0 - share_main]) * m * G
    loads0 = np.maximum(loads0, 0.05 * m * G)
    k_sp = loads0 / max(s.gear_static_deflection_m, 1e-3)
    c_sp = 2 * s.gear_damping * np.sqrt(k_sp * loads0 / G)
    roles = tab.roles
    ctl = tab.ctl
    vs_ground = math.sqrt(2 * m * G / (rho * sref * max(tab.cl_max, 0.3)))
    vr = s.vr_factor * vs_ground

    # Estado: [xe, ye, ze, u, v, w, phi, theta, psi, p, q, r]
    st = np.zeros(14)          # +1: integral do erro de atitude (piloto PID); +1: α filtrado (α̇)
    mode_land = s.mode == "pouso"
    events: Dict[str, float] = {"vr": vr}
    if mode_land:
        v0 = s.approach_factor * math.sqrt(2 * m * G / (rho * sref * max(tab.cl_max, 0.3)))
        cl_req = m * G / (0.5 * rho * v0 ** 2 * sref)
        a0 = float(np.interp(cl_req, tab.cl[: int(np.argmax(tab.cl)) + 1], tab.alpha[: int(np.argmax(tab.cl)) + 1]))
        gam = -math.radians(s.glide_deg)
        th0 = math.radians(a0) + gam
        st[2] = -s.approach_height_m
        st[3], st[5] = v0 * math.cos(math.radians(a0)), v0 * math.sin(math.radians(a0))
        st[13] = math.radians(a0)
        st[7] = th0
        x_aim = s.approach_height_m / math.tan(-gam)
    else:
        # Parado, apoiado no trem: convencional cabrado sobre as duas rodas.
        if not tri:
            st[7] = math.atan2(wheels[0, 2] - wheels[2, 2], wheels[0, 0] - wheels[2, 0])
        r0 = _rot(0.0, st[7], 0.0)
        st[2] = -float(np.max((r0 @ wheels.T)[2])) + 0.019
    hist: Dict[str, list] = {k: [] for k in ("t", "x", "y", "h", "v", "alpha", "beta", "theta", "phi", "psi", "q",
                                             "de", "da", "dr", "wind", "loads", "thr")}
    de_trim = 0.0
    if mode_land and "pitch" in ctl and abs(ctl["pitch"]["Cm"]) > 1e-9:
        cm0 = float(np.interp(a0, tab.alpha, tab.cm))
        de_trim = -cm0 / ctl["pitch"]["Cm"]
    theta_start = float(st[7])
    pitch_err = [0.0]
    phase = {"rot": False, "air": mode_land, "td": False, "flare": False}
    flags = {"t_rot": math.nan}

    def throttle(t: float, h: float, x: float, v_air: float, alpha: float) -> float:
        if not mode_land:
            return min(1.0, t / 0.5)
        if phase["td"] or phase["flare"]:
            return 0.0
        # Potência para a rampa: T = D − W sen γ.
        cl_, cd_, _ = tab.coeffs(alpha, 9.0)
        qd = 0.5 * rho * v_air ** 2
        t_req = cd_ * qd * sref - m * G * math.sin(math.radians(s.glide_deg))
        t_av = max(tab.thrust(v_air), 1e-6)
        return float(np.clip(t_req / t_av, 0.0, 1.0))

    adaptive = s.pilot == "adaptativo"
    v_ref = max(vr, 1.0)

    def controls(t, x_, h, v_air, alpha, beta, phi, theta, psi, p, q, r, ye, qd, ipitch=0.0, aero=None, vel=(0.0, 0.0)):
        """Piloto. ``fixo``: PID de atitude com ganhos constantes (só a
        conversão momento → deflexão acompanha a pressão dinâmica).
        ``adaptativo``: inversão dinâmica: a deflexão cancela o momento
        aerodinâmico previsto pelas tabelas (Cm(α, h/b), amortecimento,
        efeito solo) e impõe a dinâmica desejada; a banda ωn é programada com
        a velocidade (mais suave em baixa velocidade, onde o comando satura)
        e cai quando o comando satura, o que evita o ciclo-limite."""
        aero = aero or {}

        def cmd(role, err, rate, wn, zeta, inertia, length, integral=0.0):
            """Deflexão para a aceleração angular ωn²·erro + ωn³·∫erro − 2ζωn·taxa."""
            if role not in ctl:
                return 0.0
            eff = ctl[role][{"pitch": "Cm", "roll": "Cl", "yaw": "Cn"}[role]]
            if tab.control_gain is not None:
                eff *= tab.control_gain(role, v_air, min(1.0, t / 0.5) if not mode_land else 0.0)
            if abs(eff) < 1e-6:
                return 0.0
            qs = max(qd, 1.0) * sref * length
            if adaptive:
                wn = wn * float(np.clip(v_air / v_ref, 0.6, 1.4))
            # Com ζ = 0,8 o integrador em ωn³ deixa um par de polos com ζ ≈ 0,18
            # (a subida oscilava); a 1/4 disso o par volta a ζ ≈ 0,7.
            k_int = 0.25 if adaptive else 1.0
            moment = inertia * (wn * wn * err + k_int * wn ** 3 * integral - 2.0 * zeta * wn * rate)
            if adaptive:
                moment -= aero.get(role, 0.0) * qs
            delta = moment / (qs * eff)
            lim = tab.limit(role, delta)
            if adaptive and abs(delta) > lim:
                # Saturado: reduz a banda (não insiste num comando impossível).
                k = lim / abs(delta)
                moment = inertia * (k * wn * wn * err - 2.0 * zeta * math.sqrt(k) * wn * rate)
                moment -= aero.get(role, 0.0) * qs
                delta = moment / (qs * eff)
            return float(np.clip(delta, -tab.limit(role, -1.0), tab.limit(role, 1.0)))

        # Arfagem.
        if mode_land:
            if phase["td"]:
                de = 0.0
                pitch_err[0] = 0.0
            else:
                if h < s.flare_height_m and not phase["flare"]:
                    phase["flare"] = True
                    events["t_flare"] = t
                if phase["flare"] and adaptive:
                    # Razão de descida proporcional à altura das rodas: quebra
                    # a rampa sem subir de novo e sem flutuar.
                    sink = 0.20 + 0.60 * max(h - s.gear_height_m, 0.0)
                    theta_cmd = theta + 0.10 * float(np.clip(vel[1] - sink, -1.5, 1.5))
                elif phase["flare"]:
                    theta_cmd = math.radians(max(a_flare, 2.0))
                else:
                    h_ref = max(0.0, (x_aim - x_) * math.tan(math.radians(s.glide_deg)))
                    theta_cmd = th0 + 0.08 * (h_ref - h)
                # Pouso sem integral: na rampa o compensador é o trim; um
                # integrador carregado na rampa estolaria no arredondamento.
                pitch_err[0] = 0.0
                if adaptive:
                    # Proteção de α: a atitude pedida não leva α além do de
                    # arredondamento (0,9 CLmáx), que é o que estola no flare.
                    theta_cmd = min(theta_cmd, theta + math.radians(a_flare - alpha))
                    if phase["flare"]:
                        theta_cmd = min(theta_cmd, theta_strike)      # sem tocar a cauda
                de = (0.0 if adaptive else de_trim) + cmd("pitch", theta_cmd - theta, q, 4.0, 0.8, iyy, cref)
        else:
            if not phase["rot"] and v_air >= vr:
                phase["rot"] = True
                flags["t_rot"] = t
            if not phase["rot"]:
                de = 0.0
                pitch_err[0] = 0.0
            else:
                target = math.radians(s.theta_climb_deg if phase["air"] else s.theta_rotation_deg)
                ramp = math.radians(s.rotation_rate_deg_s) * (t - flags["t_rot"])
                theta_cmd = min(target, max(ramp, theta_start))
                if adaptive and phase["air"]:
                    theta_cmd = min(theta_cmd, theta + math.radians(a_protect - alpha))
                if adaptive and not phase["air"]:
                    theta_cmd = min(theta_cmd, theta_strike)
                pitch_err[0] = theta_cmd - theta
                de = cmd("pitch", theta_cmd - theta, q, 4.0, 0.8, iyy, cref, ipitch)
        # Látero-direcional: leme segura o eixo da pista, aileron as asas niveladas.
        psi_cmd = -math.atan2(0.4 * ye, max(v_air, 3.0))
        dr = cmd("yaw", psi_cmd - psi, r, 2.5, 0.8, izz, bref)
        da = cmd("roll", -phi, p, 5.0, 0.8, ixx, bref)
        if mode_land and adaptive and not phase["td"]:
            # Inclina para levar a deriva a zero; asa baixa limitada perto do chão.
            drift = float(np.clip(-0.5 * ye, -2.0, 2.0)) - vel[0]
            top = math.radians(8.0 if phase["flare"] else 15.0)
            bank = float(np.clip(drift / (0.9 * G), -top, top))
            da = cmd("roll", bank - phi, p, 5.0, 0.8, ixx, bref)
            if phase["flare"]:
                dr = cmd("yaw", -psi, r, 3.0, 0.8, izz, bref)         # tira o caranguejo
            else:
                dr = cmd("yaw", beta, r, 2.5, 0.8, izz, bref)         # sem derrapagem: nariz no vento
        return de, da, dr

    theta_strike = math.inf
    if bumper is not None:
        dz, dx = wheels[0, 2] - bumper[2], wheels[0, 0] - bumper[0]
        if dx > 1e-6:
            theta_strike = math.atan2(dz, dx) - math.radians(1.5)
    a_protect = float(np.interp(0.9 * tab.cl_max, tab.cl[: int(np.argmax(tab.cl)) + 1],
                                tab.alpha[: int(np.argmax(tab.cl)) + 1]))
    a_flare = float(np.interp(0.9 * tab.cl_max, tab.cl[: int(np.argmax(tab.cl)) + 1],
                              tab.alpha[: int(np.argmax(tab.cl)) + 1])) if mode_land else 0.0

    def wind_at(t: float) -> float:
        w = s.crosswind_ms
        if s.gust_ms and s.gust_start_s <= t <= s.gust_start_s + s.gust_length_s:
            w += 0.5 * s.gust_ms * (1 - math.cos(2 * math.pi * (t - s.gust_start_s) / s.gust_length_s))
        return w

    # A bequilha vira para o lado em que o leme leva o nariz (Cn do leme pode
    # ser negativo para deflexão positiva, conforme a convenção da geometria).
    steer = math.copysign(0.8, ctl["yaw"]["Cn"]) if "yaw" in ctl and abs(ctl["yaw"]["Cn"]) > 1e-9 else 0.8

    def deriv(t, y, cmds_out=None):
        xe, ye, ze, u, v, w, phi, theta, psi, p, q, r, ipitch, alpha_f = y
        R = _rot(phi, theta, psi)
        wind_e = np.array([0.0, -wind_at(t), 0.0])      # vindo da direita → sopra para −y
        vel_b = np.array([u, v, w])
        rel_b = vel_b - R.T @ wind_e
        va = float(np.linalg.norm(rel_b))
        alpha = math.degrees(math.atan2(rel_b[2], rel_b[0])) if va > 0.5 else 0.0
        beta = math.asin(np.clip(rel_b[1] / va, -1, 1)) if va > 0.5 else 0.0
        h_wing = -ze + tab.wing_z * math.cos(theta) + s.gear_height_m * 0.0
        hb = max(h_wing, 0.01) / bref
        qd = 0.5 * rho * va ** 2
        cl, cd, cm = tab.coeffs(alpha, hb)
        vv = max(va, 1.0)
        ph, qh, rh = p * bref / (2 * vv), q * cref / (2 * vv), r * bref / (2 * vv)
        D = tab.der
        # α̇ de verdade, pela derivada filtrada de α (estado α_f, τ = 20 ms):
        # no período curto α̇ ≈ q, mas na rotação no solo, na rajada e no
        # arredondamento os dois diferem (α̇ ≠ q quando a trajetória curva).
        tau = max(s.alpha_dot_tau_s, 1e-3)
        adot_raw = (math.radians(alpha) - alpha_f) / tau
        adot = adot_raw if va > 2.0 else 0.0
        adh = adot * cref / (2 * vv)
        cl += D["CLq"] * qh + D.get("CLadot", 0.0) * adh
        cm += D["Cmq"] * qh + D["Cmadot"] * adh
        cy = D["CYbeta"] * beta + D["CYp"] * ph + D["CYr"] * rh
        croll = D["Clbeta"] * beta + D["Clp"] * ph + D["Clr"] * rh
        cn = D["Cnbeta"] * beta + D["Cnp"] * ph + D["Cnr"] * rh
        thr_now = throttle(t, -ze, xe, va, alpha) * max(tab.thrust(max(va, 0.0)), 0.0)
        # Para o piloto adaptativo: só o momento estático de arfagem previsto
        # (Cm(α, h/b) da tabela e o da tração). Amortecimentos ficam com a
        # malha de taxa; no solo, o momento de guinada do vento é segurado
        # pelas rodas, então o látero-direcional não é cancelado.
        cm_static = tab.coeffs(alpha, hb)[2]
        aero = {"pitch": cm_static + thr_now * tab.thrust_z / max(qd * sref * cref, 1e-6)}

        pitch_err[0] = 0.0
        de, da, dr = controls(t, xe, -ze, va, alpha, beta, phi, theta, psi, p, q, r, ye, qd, ipitch, aero,
                              tuple((R @ vel_b)[1:3]))
        lim = tab.limit("pitch", de)
        saturated = abs(de) >= lim - 1e-9 and pitch_err[0] * ipitch > 0
        dint = 0.0 if saturated else pitch_err[0]
        for role, dlt in (("pitch", de), ("roll", da), ("yaw", dr)):
            c = ctl.get(role)
            if c:
                if tab.control_gain is not None:
                    dlt = dlt * tab.control_gain(role, va, throttle(t, -ze, xe, va, alpha))
                cl += c["CL"] * dlt
                cm += c["Cm"] * dlt
                cy += c["CY"] * dlt
                croll += c["Cl"] * dlt
                cn += c["Cn"] * dlt
        a = math.radians(alpha)
        fx = qd * sref * (-cd * math.cos(a) + cl * math.sin(a))
        fz = qd * sref * (-cd * math.sin(a) - cl * math.cos(a))
        fy = qd * sref * cy
        mx, my, mz = qd * sref * bref * croll, qd * sref * cref * cm, qd * sref * bref * cn
        thr = thr_now
        fx += thr
        my += thr * tab.thrust_z
        # Peso.
        g_b = R.T @ np.array([0.0, 0.0, m * G])
        fx, fy, fz = fx + g_b[0], fy + g_b[1], fz + g_b[2]
        # Trem.
        loads = np.zeros(3)
        omega = np.array([p, q, r])
        contacts = [(i, wheels[i]) for i in range(3)]
        if bumper is not None:
            contacts.append((3, bumper))
        for i, rb in contacts:
            pe = np.array([xe, ye, ze]) + R @ rb
            pen = pe[2]
            if pen <= 0:
                continue
            ve = R @ (vel_b + np.cross(omega, rb))
            if i == 3:
                n_force = 20 * m * G * pen / 0.01 + 2 * math.sqrt(20 * m * G / 0.01 * m) * max(ve[2], 0)
            else:
                n_force = k_sp[i] * pen + c_sp[i] * ve[2]
            n_force = max(n_force, 0.0)
            if i < 3:
                loads[i] = n_force
            elif n_force > 0 and cmds_out is not None:
                cmds_out["strike"] = True
            # Direção da roda (bequilha segue o leme no triciclo).
            heading = psi + (dr * steer if (i == 2) else 0.0)
            d_long = np.array([math.cos(heading), math.sin(heading), 0.0])
            d_lat = np.array([-math.sin(heading), math.cos(heading), 0.0])
            v_long, v_lat = float(ve @ d_long), float(ve @ d_lat)
            mu = (s.brake_friction if (mode_land and phase["td"] and i < 2) else s.rolling_friction)
            f_long = -mu * n_force * math.tanh(v_long / 0.2)
            f_lat = -s.side_friction * n_force * math.tanh(v_lat / 0.3)
            if i == 3:
                f_lat = 0.0
            fe = np.array([0.0, 0.0, -n_force]) + f_long * d_long + f_lat * d_lat
            fb = R.T @ fe
            fx, fy, fz = fx + fb[0], fy + fb[1], fz + fb[2]
            mom = np.cross(rb, fb)
            mx, my, mz = mx + mom[0], my + mom[1], mz + mom[2]
        # Equações de Euler (Ixz ≈ 0).
        du = fx / m - (q * w - r * v)
        dv = fy / m - (r * u - p * w)
        dw = fz / m - (p * v - q * u)
        dp = (mx - (izz - iyy) * q * r) / ixx
        dq = (my - (ixx - izz) * p * r) / iyy
        dr_ = (mz - (iyy - ixx) * p * q) / izz
        ct = math.cos(theta) if abs(math.cos(theta)) > 1e-6 else 1e-6
        dphi = p + (q * math.sin(phi) + r * math.cos(phi)) * math.tan(theta)
        dth = q * math.cos(phi) - r * math.sin(phi)
        dpsi = (q * math.sin(phi) + r * math.cos(phi)) / ct
        pos_dot = R @ vel_b
        if cmds_out is not None:
            cmds_out.update(alpha=alpha, beta=math.degrees(beta), va=va, de=de, da=da, dr=dr, loads=loads,
                            wind=wind_at(t), thr=throttle(t, -ze, xe, va, alpha))
        dalpha_f = adot_raw
        return np.array([*pos_dot, du, dv, dw, dphi, dth, dpsi, dp, dq, dr_, dint, dalpha_f])

    t = 0.0
    dt = s.dt
    y_state = st.copy()
    record_every = max(1, int(round(0.02 / dt)))
    k = 0
    x_lof = t_lof = v_lof = x_target = x_td = sink_td = v_td = math.nan
    airborne_since = None
    while t < s.t_max:
        info: Dict[str, object] = {}
        k1 = deriv(t, y_state, info)
        if k % record_every == 0:
            hist["t"].append(t)
            hist["x"].append(y_state[0])
            hist["y"].append(y_state[1])
            hist["h"].append(-y_state[2])
            hist["v"].append(info["va"])
            hist["alpha"].append(info["alpha"])
            hist["beta"].append(info["beta"])
            hist["theta"].append(math.degrees(y_state[7]))
            hist["phi"].append(math.degrees(y_state[6]))
            hist["psi"].append(math.degrees(y_state[8]))
            hist["q"].append(math.degrees(y_state[10]))
            hist["de"].append(math.degrees(info["de"]))
            hist["da"].append(math.degrees(info["da"]))
            hist["dr"].append(math.degrees(info["dr"]))
            hist["wind"].append(info["wind"])
            hist["loads"].append(info["loads"])
            hist["thr"].append(info["thr"])
        k2 = deriv(t + dt / 2, y_state + dt / 2 * k1)
        k3 = deriv(t + dt / 2, y_state + dt / 2 * k2)
        k4 = deriv(t + dt, y_state + dt * k3)
        y_state = y_state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        k += 1
        loads = info["loads"]
        if info.get("strike") and "tail_strike_s" not in events:
            events["tail_strike_s"] = t
        on_ground = float(np.sum(loads)) > 1e-3
        if not np.all(np.isfinite(y_state)) or abs(y_state[7]) > math.radians(80) or abs(y_state[6]) > math.radians(80):
            events["divergiu_s"] = t
            break
        if not mode_land:
            if not on_ground:
                airborne_since = airborne_since if airborne_since is not None else t
                if t - airborne_since > 0.15 and not phase["air"]:
                    phase["air"] = True
                    x_lof, t_lof, v_lof = float(y_state[0]), float(airborne_since), float(info["va"])
            else:
                airborne_since = None
            if phase["air"] and -y_state[2] >= s.target_height_m:
                x_target = float(y_state[0])
                break
        else:
            if on_ground and not phase["td"]:
                phase["td"] = True
                x_td, v_td = float(y_state[0]), float(info["va"])
                events["t_td"] = t
                R = _rot(*y_state[6:9])
                sink_td = float((R @ y_state[3:6])[2])
            if phase["td"] and float(np.linalg.norm(y_state[3:6])) < 0.5:
                break
    arr = {k: np.array(v) for k, v in hist.items()}
    res = SimResult(s.mode, arr["t"], arr["x"], arr["y"], arr["h"], arr["v"], arr["alpha"], arr["beta"],
                    arr["theta"], arr["phi"], arr["psi"], arr["q"], arr["de"], arr["da"], arr["dr"], arr["wind"],
                    arr["loads"].reshape(-1, 3) if arr["loads"].size else np.zeros((0, 3)), roles=dict(roles),
                    throttle=arr["thr"])
    events.update(t_rot=flags["t_rot"], x_lof=x_lof, t_lof=t_lof, v_lof=v_lof, x_target=x_target, x_td=x_td,
                  sink_td=sink_td, v_td=v_td)
    if res.t.size:
        moving = res.v > 0.6 * vr           # α só tem sentido com o avião andando
        settled = res.t > 1.0                # sem o assentamento inicial no trem
        ground = np.sum(res.loads, axis=1) > 1e-3 if res.loads.size else np.zeros_like(res.t, bool)
        events["theta_max"] = float(np.max(res.theta))
        events["alpha_max"] = float(np.max(res.alpha[moving])) if np.any(moving) else math.nan
        events["q_max"] = float(np.max(np.abs(res.q[settled]))) if np.any(settled) else math.nan
        events["y_max"] = float(np.max(np.abs(res.y)))
        events["y_ground"] = float(np.max(np.abs(res.y[ground]))) if np.any(ground) else math.nan
        events["phi_max"] = float(np.max(np.abs(res.phi)))
        events["load_max"] = float(np.max(res.loads)) if res.loads.size else math.nan
        if mode_land and math.isfinite(x_td):
            events["roll_landing"] = float(res.x[-1] - x_td)
    res.events = events
    _sim_warnings(res, tab, s, bumper is not None)
    return res


def _sim_warnings(res: SimResult, tab: AeroTables, s: SimSettings, has_bumper: bool) -> None:
    e = res.events
    if "divergiu_s" in e:
        res.warnings.append(f"A simulação perdeu o controle aos {e['divergiu_s']:.1f} s (atitude acima de 80°): "
                            "revise CG, comandos e ganhos.")
    if res.mode == "decolagem" and not math.isfinite(e.get("x_lof", math.nan)):
        res.warnings.append("Não saiu do chão no tempo simulado: tração insuficiente, V_R alta ou profundor sem "
                            "autoridade para rodar.")
    stall = float(tab.alpha[int(np.argmax(tab.cl))])
    if math.isfinite(e.get("alpha_max", math.nan)) and e["alpha_max"] > stall - 1.0:
        res.warnings.append(f"α chegou a {e['alpha_max']:.1f}°, perto do estol ({stall:.1f}°): reduza a atitude de "
                            "rotação ou de subida.")
    if "tail_strike_s" in e:
        res.warnings.append(f"A cauda tocou o chão aos {e['tail_strike_s']:.1f} s: atitude de rotação alta para a "
                            "altura do trem.")
    if "pitch" not in res.roles:
        res.warnings.append("Sem comando de arfagem identificado: a rotação não é comandada.")
    if res.mode == "pouso" and math.isfinite(e.get("sink_td", math.nan)) and e["sink_td"] > 1.0:
        res.warnings.append(f"Toque a {e['sink_td']:.2f} m/s de razão de descida (> 1 m/s): arredonde mais alto.")
    if math.isfinite(e.get("y_ground", math.nan)) and e["y_ground"] > 1.5:
        res.warnings.append(f"Desvio lateral de {e['y_ground']:.1f} m na corrida: o leme (e a bequilha) não "
                            "seguram o vento/rajada; aumente a deriva/leme ou reduza o vento admitido.")


def figures(res: SimResult, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    paths = []
    fig = Figure(figsize=(12, 6.4), dpi=130, layout="constrained")
    ax = fig.subplots(2, 3)
    ax[0, 0].plot(res.x, res.h, color=cols[0])
    ax[0, 0].set_xlabel("x [m]")
    ax[0, 0].set_ylabel("altura do CG [m]")
    ax[0, 0].set_title("Trajetória", fontsize=9)
    ax[0, 1].plot(res.t, res.v, color=cols[0])
    ax[0, 1].set_ylabel("V [m/s]")
    ax[0, 2].plot(res.t, res.theta, color=cols[0], label="θ")
    vr_ = res.events.get("vr", 0.0)
    ax[0, 2].plot(res.t, np.where(res.v > 0.6 * vr_, res.alpha, np.nan), color=cols[1], label="α")
    ax[0, 2].set_ylabel("[°]")
    ax[0, 2].legend(fontsize=7)
    ax[1, 0].plot(res.t, res.q, color=cols[2])
    ax[1, 0].set_ylabel("q [°/s]")
    ax[1, 1].plot(res.t, res.elevator, color=cols[3])
    ax[1, 1].set_ylabel("profundor [°]")
    if res.loads.size:
        for i, (lab, c) in enumerate(zip(("principal dir.", "principal esq.", "bequilha"), cols[:3])):
            ax[1, 2].plot(res.t, res.loads[:, i], color=c, label=lab)
        ax[1, 2].legend(fontsize=7)
    ax[1, 2].set_ylabel("carga nas rodas [N]")
    for a in ax.flat:
        a.grid(alpha=0.3)
        if a is not ax[0, 0]:
            a.set_xlabel("t [s]")
    for k, lab in (("t_rot", "rotação"), ("t_lof", "sai do chão")):
        tt = res.events.get(k, math.nan)
        if math.isfinite(tt):
            for a in (ax[0, 1], ax[0, 2], ax[1, 1]):
                a.axvline(tt, color="#888888", ls="--", lw=0.8)
    fig.suptitle(f"Simulação 6-DOF: {res.mode} (longitudinal)", fontsize=11)
    p = out / f"sim6dof_{res.mode}_longitudinal.png"
    fig.savefig(p)
    paths.append(p)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(res.x, res.y, color=cols[0])
    a1.set_xlabel("x [m]")
    a1.set_ylabel("desvio lateral y [m]")
    a2.plot(res.t, res.beta, color=cols[0], label="β")
    a2.plot(res.t, res.phi, color=cols[1], label="φ")
    a2.plot(res.t, res.psi, color=cols[2], label="ψ")
    a2.set_ylabel("[°]")
    a2.legend(fontsize=7)
    a3.plot(res.t, res.rudder, color=cols[3], label="leme")
    a3.plot(res.t, res.aileron, color=cols[4], label="aileron")
    a3.plot(res.t, res.wind, color="#777777", ls="--", label="vento lateral [m/s]")
    a3.set_ylabel("[°] / [m/s]")
    a3.legend(fontsize=7)
    for a in (a2, a3):
        a.set_xlabel("t [s]")
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
        # Voo reto dá só ruído numérico (1e-13): mostra zero, não o ruído ampliado.
        lo, hi = a.get_ylim()
        if hi - lo < 0.1:
            a.set_ylim(0.5 * (lo + hi) - 0.5, 0.5 * (lo + hi) + 0.5)
    fig.suptitle(f"Simulação 6-DOF: {res.mode} (látero-direcional)", fontsize=11)
    p = out / f"sim6dof_{res.mode}_lateral.png"
    fig.savefig(p)
    paths.append(p)
    return paths

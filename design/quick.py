"""Estimativas de pré-dimensionamento a partir de um perfil já escolhido.

Reúne, num só módulo e sem interface, as calculadoras do FoilGuard: varredura
de corda e envergadura por missão, asa 3D por linha sustentadora simplificada,
balanço de tração na decolagem, curva de potência, autonomia, ponto neutro e
CG, volume de cauda e verificação da longarina.

São modelos **de primeira ordem**, úteis para enquadrar o projeto em minutos.
Os módulos 4 (desempenho) e 5 (aeronave completa, VLM) fazem o mesmo trabalho
com física bem mais completa; quando os números divergirem, valem os deles.

Correções em relação ao FoilGuard original
------------------------------------------

* O fator de Oswald usa a correlação de Raymer para asa reta
  (``e = 1,78(1 - 0,045 AR^0,68) - 0,64``) em vez de uma fórmula ad hoc.
* O momento fletor na raiz da longarina usa sustentação elíptica,
  ``M = n W b / (3 pi)``, em vez de carga concentrada a ``b/4``.
* O gradiente de *downwash* é estimado por ``2 a_w / (pi AR)`` em vez de fixo
  em 0,4.
* A densidade do ar é parâmetro de todas as funções (o original misturava
  1,225 e 1,15 kg/m³ entre telas).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

G = 9.81
RHO_SL = 1.225

#: Tipos de missão aceitos por :func:`size_wing`.
MISSION_SPEED = "velocidade"
MISSION_PAYLOAD = "carga"
MISSION_STOL = "stol"
MISSIONS = (MISSION_PAYLOAD, MISSION_SPEED, MISSION_STOL)

#: Tensão de ruptura de referência [MPa] dos materiais da longarina.
SPAR_MATERIALS: Dict[str, Tuple[float, bool]] = {
    # nome: (tensão de ruptura MPa, é tubo?)
    "Fibra de carbono (tubo)": (600.0, True),
    "Alumínio 6061 (tubo)": (310.0, True),
    "Fibra de vidro (vareta)": (150.0, False),
    "Madeira (pinho/spruce)": (40.0, False),
}


def oswald_raymer(aspect_ratio: float) -> float:
    """Fator de Oswald para asa reta (Raymer), limitado a ``[0,5; 0,95]``."""
    ar = max(float(aspect_ratio), 1.0)
    e = 1.78 * (1.0 - 0.045 * ar ** 0.68) - 0.64
    return float(min(max(e, 0.5), 0.95))


# --------------------------------------------------------------------------- #
# Dimensionamento da asa
# --------------------------------------------------------------------------- #


@dataclass
class WingSizing:
    """Melhor geometria de asa retangular para uma missão."""

    profile: str
    mission: str
    span: float
    chord: float
    area: float
    aspect_ratio: float
    mass: float
    cl_required: float
    drag: float
    lift_to_drag: float
    stall_speed: float
    score: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def size_wing(
    profile: str,
    cl_max: float,
    cd_profile: float,
    mission: str,
    speed: float,
    empty_mass: float,
    wing_area_density: float,
    chord_range: Tuple[float, float],
    span_range: Tuple[float, float],
    rho: float = RHO_SL,
    max_aspect_ratio: float = 20.0,
    cl_margin: float = 1.0,
    n_grid: int = 60,
) -> Optional[WingSizing]:
    """Varredura de corda × envergadura de uma asa retangular.

    A massa cresce com a área (``empty_mass + area * wing_area_density``) e a
    asa tem de sustentar o peso na velocidade de projeto com
    ``CL <= cl_max / cl_margin``. O objetivo depende da missão:

    * ``velocidade`` — menor arrasto na velocidade de projeto;
    * ``carga`` — maior ``L/D`` na velocidade de projeto;
    * ``stol`` — menor velocidade de estol.

    Args:
        profile: Nome do perfil (só para identificação).
        cl_max: CL máximo do perfil (2D; a função aplica 0,9 para 3D).
        cd_profile: Arrasto de perfil médio na faixa de operação.
        mission: Uma de :data:`MISSIONS`.
        speed: Velocidade de projeto [m/s].
        empty_mass: Massa sem a asa [kg].
        wing_area_density: Massa da asa por área [kg/m²].
        chord_range, span_range: Limites [m].
        rho: Densidade do ar [kg/m³].
        max_aspect_ratio: Alongamento máximo admitido.
        cl_margin: Margem sobre o CL máximo (1,2 = usar até CLmax/1,2).
        n_grid: Pontos por eixo da varredura.

    Returns:
        :class:`WingSizing` ótimo, ou ``None`` se nenhuma geometria for viável.
    """
    if mission not in MISSIONS:
        raise ValueError(f"missão desconhecida: {mission}; use {MISSIONS}")
    if speed <= 0 or cl_max <= 0 or cd_profile <= 0:
        return None
    cl_max_3d = 0.9 * cl_max
    b = np.linspace(span_range[0], span_range[1], n_grid)[:, None]
    c = np.linspace(chord_range[0], chord_range[1], n_grid)[None, :]
    area = b * c
    ar = b / c
    mass = empty_mass + area * wing_area_density
    weight = mass * G
    q = 0.5 * rho * speed ** 2
    cl_req = weight / (q * area)
    e = np.vectorize(oswald_raymer)(ar)
    cd = cd_profile + cl_req ** 2 / (np.pi * ar * e)
    drag = q * area * cd
    ld = cl_req / cd
    v_stall = np.sqrt(2.0 * weight / (rho * area * cl_max_3d))
    feasible = (cl_req <= cl_max_3d / cl_margin) & (ar <= max_aspect_ratio) & (cl_req > 0)
    if not np.any(feasible):
        return None
    if mission == MISSION_SPEED:
        score = drag
    elif mission == MISSION_PAYLOAD:
        score = 1.0 / ld
    else:
        score = v_stall
    score = np.where(feasible, score, np.inf)
    i, j = np.unravel_index(int(np.argmin(score)), score.shape)
    return WingSizing(
        profile=profile, mission=mission,
        span=float(b[i, 0]), chord=float(c[0, j]), area=float(area[i, j]),
        aspect_ratio=float(ar[i, j]), mass=float(mass[i, j]),
        cl_required=float(cl_req[i, j]), drag=float(drag[i, j]),
        lift_to_drag=float(ld[i, j]), stall_speed=float(v_stall[i, j]),
        score=float(score[i, j]),
    )


def wing_map(
    cl_max: float, cd_profile: float, mission: str, speed: float, empty_mass: float, wing_area_density: float,
    chord_range: Tuple[float, float], span_range: Tuple[float, float], rho: float = RHO_SL,
    max_aspect_ratio: float = 20.0, cl_margin: float = 1.0, n_grid: int = 60,
) -> Dict[str, np.ndarray]:
    """A mesma varredura de :func:`size_wing`, com as malhas inteiras (para o
    mapa corda × envergadura): ``span``, ``chord``, ``ld``, ``drag``,
    ``v_stall``, ``cl_req`` e ``feasible``."""
    b = np.linspace(span_range[0], span_range[1], n_grid)[:, None]
    c = np.linspace(chord_range[0], chord_range[1], n_grid)[None, :]
    area = b * c
    ar = b / c
    weight = (empty_mass + area * wing_area_density) * G
    q = 0.5 * rho * speed ** 2
    cl_req = weight / (q * area)
    e = np.vectorize(oswald_raymer)(ar)
    cd = cd_profile + cl_req ** 2 / (np.pi * ar * e)
    cl3 = 0.9 * cl_max
    return {"span": b[:, 0], "chord": c[0, :], "ld": cl_req / cd, "drag": q * area * cd,
            "v_stall": np.sqrt(2.0 * weight / (rho * area * cl3)), "cl_req": cl_req,
            "feasible": (cl_req <= cl3 / cl_margin) & (ar <= max_aspect_ratio) & (cl_req > 0)}


def rank_profiles_for_mission(
    profiles: Sequence[Dict[str, float]], **kwargs
) -> List[WingSizing]:
    """Dimensiona a asa para cada perfil e ordena pelo objetivo da missão.

    Args:
        profiles: Itens com ``name``, ``cl_max`` e ``cd``.
        **kwargs: Repassados a :func:`size_wing`.
    """
    ranking: List[WingSizing] = []
    for item in profiles:
        result = size_wing(item["name"], item["cl_max"], item["cd"], **kwargs)
        if result is not None:
            ranking.append(result)
    ranking.sort(key=lambda r: r.score)
    return ranking


# --------------------------------------------------------------------------- #
# Asa 3D
# --------------------------------------------------------------------------- #


def wing_3d(
    cl: float, cd_profile: float, span: float, root_chord: float, tip_chord: float,
    cl_alpha_2d: float = 2 * np.pi,
) -> Dict[str, float]:
    """Desempenho de asa trapezoidal por linha sustentadora simplificada.

    Args:
        cl: CL de operação da asa.
        cd_profile: Arrasto de perfil.
        span: Envergadura [m].
        root_chord, tip_chord: Cordas [m].
        cl_alpha_2d: Inclinação 2D [1/rad].

    Returns:
        Área, alongamento, afilamento, Oswald, ``CDi``, ``CD`` 3D, ``L/D`` 3D e
        inclinação 3D da curva de sustentação (Helmbold) [1/rad].
    """
    area = 0.5 * (root_chord + tip_chord) * span
    ar = span ** 2 / area
    taper = tip_chord / root_chord if root_chord > 0 else 1.0
    e = oswald_raymer(ar)
    # Afilamento ~0,4 aproxima a distribuição elíptica: pequeno bônus.
    e *= 1.0 + 0.05 * math.exp(-((taper - 0.4) / 0.25) ** 2)
    e = min(e, 0.98)
    cdi = cl ** 2 / (np.pi * ar * e)
    cd3 = cd_profile + cdi
    a0 = cl_alpha_2d
    a3 = a0 / (math.sqrt(1.0 + (a0 / (np.pi * ar)) ** 2) + a0 / (np.pi * ar))
    return {
        "area": area, "aspect_ratio": ar, "taper": taper, "oswald": e,
        "CDi": cdi, "CD_3D": cd3, "LD_3D": cl / cd3 if cd3 > 0 else float("nan"),
        "CL_alpha_3D": a3,
    }


# --------------------------------------------------------------------------- #
# Propulsão e energia
# --------------------------------------------------------------------------- #


def thrust_model(
    power: float, speed: float, prop_diameter_in: float,
    rho: float = RHO_SL, figure_of_merit: float = 0.75, eta_dynamic: float = 0.70,
) -> float:
    """Tração [N] por disco atuador (estática) com limite de potência (dinâmica).

    Combinação harmônica ``1/T = 1/T_estática + 1/T_potência``.
    """
    diam = prop_diameter_in * 0.0254
    disk = np.pi * (diam / 2) ** 2
    p_eff = power * figure_of_merit
    t_static = (2.0 * rho * disk * p_eff ** 2) ** (1.0 / 3.0)
    if speed < 0.1:
        return float(t_static)
    t_power = power * eta_dynamic / speed
    return float(1.0 / (1.0 / t_static + 1.0 / t_power))


def takeoff_budget(
    mass: float, v_takeoff: float, runway: float, power: float,
    prop_diameter_in: float = 14.0, rho: float = RHO_SL,
    rolling_friction: float = 0.04, lift_unload: float = 0.3,
) -> Dict[str, float]:
    """Quanto arrasto aerodinâmico a decolagem tolera.

    Tração média pela regra de Simpson em ``V = 0, V/2, V``; descontam-se a
    força de aceleração para atingir ``v_takeoff`` em ``runway`` metros e o
    atrito de rolamento (com a asa já aliviando ``lift_unload`` do peso).

    Returns:
        ``max_drag`` [N] (o orçamento), ``thrust``, ``f_accel``, ``f_roll`` e
        ``feasible``.
    """
    t0 = thrust_model(power, 0.0, prop_diameter_in, rho)
    t1 = thrust_model(power, 0.5 * v_takeoff, prop_diameter_in, rho)
    t2 = thrust_model(power, v_takeoff, prop_diameter_in, rho)
    thrust = (t0 + 4 * t1 + t2) / 6.0
    f_accel = mass * v_takeoff ** 2 / (2.0 * runway)
    f_roll = rolling_friction * mass * G * (1.0 - lift_unload)
    budget = thrust - f_accel - f_roll
    return {
        "max_drag": budget, "thrust": thrust, "thrust_static": t0,
        "f_accel": f_accel, "f_roll": f_roll, "feasible": bool(budget > 0.1),
    }


def ground_effect_factor(span: float, height: float) -> float:
    """Redução do arrasto induzido pelo efeito solo (``phi`` de McCormick)."""
    if height <= 0 or span <= 0:
        return 1.0
    r = 16.0 * (height / span) ** 2
    return float(r / (1.0 + r))


def power_curve(
    mass: float, area: float, span: float, cl_max: float, cd0: float,
    rho: float = RHO_SL, v_max: Optional[float] = None, n: int = 80,
) -> Dict[str, np.ndarray]:
    """Potência requerida ``P(V)`` em voo nivelado, do estol a ``v_max``.

    Returns:
        ``speed`` [m/s], ``power`` [W], ``drag`` [N], ``v_stall``,
        ``v_min_power`` e ``v_max_range`` (máximo ``L/D``).
    """
    w = mass * G
    ar = span ** 2 / area
    e = oswald_raymer(ar)
    v_stall = math.sqrt(2.0 * w / (rho * area * cl_max))
    v_top = v_max or 4.0 * v_stall
    v = np.linspace(v_stall, v_top, n)
    cl = 2.0 * w / (rho * v ** 2 * area)
    cd = cd0 + cl ** 2 / (np.pi * ar * e)
    drag = 0.5 * rho * v ** 2 * area * cd
    power = drag * v
    k = 1.0 / (np.pi * ar * e)
    v_md = math.sqrt(2.0 * w / (rho * area) * math.sqrt(k / cd0))
    v_mp = v_md / 3 ** 0.25
    return {
        "speed": v, "power": power, "drag": drag, "v_stall": v_stall,
        "v_min_power": max(v_mp, v_stall), "v_max_range": max(v_md, v_stall),
    }


def endurance(
    drag: float, speed: float, capacity_mah: float, cells: int,
    usable_fraction: float = 0.8, efficiency: float = 0.65,
) -> Dict[str, float]:
    """Autonomia e alcance com bateria LiPo (3,7 V nominais por célula)."""
    voltage = cells * 3.7
    energy_wh = capacity_mah / 1000.0 * voltage * usable_fraction
    power = drag * speed / max(efficiency, 1e-6)
    hours = energy_wh / power if power > 0 else float("inf")
    return {
        "power_w": power, "current_a": power / voltage,
        "time_min": hours * 60.0, "range_km": speed * 3.6 * hours,
        "energy_wh": energy_wh,
    }


def propulsion_required(drag: float, speed: float, cells: int, efficiency: float = 0.65) -> Dict[str, float]:
    """Potência elétrica e corrente para vencer ``drag`` a ``speed``."""
    power = drag * speed / max(efficiency, 1e-6)
    voltage = cells * 3.7
    return {"watts": power, "amps": power / voltage, "volts": voltage, "hp": power / 746.0}


# --------------------------------------------------------------------------- #
# Estabilidade longitudinal
# --------------------------------------------------------------------------- #


def neutral_point(
    mac: float, wing_area: float, wing_span: float, tail_area: float, tail_arm: float,
    tail_efficiency: float = 0.9, a_wing: float = 2 * np.pi, a_tail: float = 2 * np.pi,
    tail_span: Optional[float] = None,
) -> Dict[str, float]:
    """Ponto neutro a partir do bordo de ataque da corda média.

    ``h_n = 0,25 + eta V_H (a_t/a_w)(1 - de/da)``, com ``de/da = 2 a_w/(pi AR)``
    e inclinações corrigidas para 3D por Helmbold.
    """
    ar_w = wing_span ** 2 / wing_area
    ar_t = (tail_span ** 2 / tail_area) if tail_span else 4.0

    def helmbold(a0: float, ar: float) -> float:
        return a0 / (math.sqrt(1.0 + (a0 / (np.pi * ar)) ** 2) + a0 / (np.pi * ar))

    aw = helmbold(a_wing, ar_w)
    at = helmbold(a_tail, ar_t)
    downwash = min(2.0 * aw / (np.pi * ar_w), 0.8)
    vh = tail_area * tail_arm / (wing_area * mac)
    hn = 0.25 + tail_efficiency * vh * (at / aw) * (1.0 - downwash)
    return {
        "h_n": hn, "x_np": hn * mac, "tail_volume": vh,
        "downwash_gradient": downwash, "a_wing_3d": aw, "a_tail_3d": at,
    }


def recommended_cg(x_np: float, mac: float, static_margin: float = 0.10) -> float:
    """Posição do CG [m a partir do BA] para a margem estática pedida."""
    return x_np - static_margin * mac


def tail_sizing(
    wing_area: float, mac: float, tail_arm: float, cm_wing: float, cl_max_wing: float,
    cl_max_tail: float, static_margin: float = 0.10, tail_efficiency: float = 0.9,
) -> Dict[str, float]:
    """Área de empenagem horizontal pelos dois critérios do FoilGuard.

    * **Estabilidade:** volume de cauda ``V_H = 0,45 + 1,8 |min(CM,0)|``
      (correlação de aeromodelo de carga; perfis de muito momento pedem mais).
    * **Trimagem no CLmax:** a empenagem precisa equilibrar
      ``|CM_ac - CLmax (h_cg - h_ac)|`` sem estolar:
      ``V_H >= |CM - CLmax·ME| / (eta CLmax_cauda)``.

    Returns:
        Áreas pelos dois critérios, a recomendada (a maior), a folga do
        critério físico e um veredito (``seguro``, ``margem_baixa``,
        ``cauda_fraca``).
    """
    vh_stab = 0.45 + 1.8 * abs(min(cm_wing, 0.0))
    s_stab = vh_stab * wing_area * mac / tail_arm
    moment = abs(cm_wing - cl_max_wing * static_margin)
    vh_trim = moment / max(tail_efficiency * cl_max_tail, 1e-6)
    s_trim = vh_trim * wing_area * mac / tail_arm
    slack = (s_stab - s_trim) / s_stab
    if s_trim > s_stab:
        verdict = "cauda_fraca"
    else:
        verdict = "margem_baixa" if slack < 0.25 else "seguro"
    return {
        "area_stability": s_stab, "area_trim": s_trim,
        "area_recommended": max(s_stab, s_trim), "vh_stability": vh_stab,
        "vh_trim": vh_trim, "slack": slack, "verdict": verdict,
    }


# --------------------------------------------------------------------------- #
# Estrutura
# --------------------------------------------------------------------------- #


def spar_check(
    mass: float, span: float, diameter_mm: float, material: str,
    load_factor: float, wall_mm: float = 1.0,
) -> Dict[str, float]:
    """Fator de segurança à flexão da longarina na raiz.

    Sustentação elíptica: ``M_raiz = n W b / (3 pi)`` (cada semi-asa leva
    ``nW/2`` com centroide a ``4(b/2)/(3 pi)`` da raiz).

    Returns:
        ``moment`` [N·m], ``stress`` [MPa], ``safety_factor``, ``inertia`` [m⁴].
    """
    if material not in SPAR_MATERIALS:
        raise ValueError(f"material desconhecido: {material}")
    strength, is_tube = SPAR_MATERIALS[material]
    moment = load_factor * mass * G * span / (3.0 * np.pi)
    r = diameter_mm / 2000.0
    if is_tube:
        ri = max(r - wall_mm / 1000.0, 0.0)
        inertia = np.pi * (r ** 4 - ri ** 4) / 4.0
    else:
        inertia = np.pi * r ** 4 / 4.0
    if inertia <= 0:
        return {"moment": moment, "stress": float("inf"), "safety_factor": 0.0, "inertia": 0.0}
    stress = moment * r / inertia / 1e6
    return {
        "moment": moment, "stress": stress,
        "safety_factor": strength / stress if stress > 0 else float("inf"),
        "inertia": inertia,
    }


# --------------------------------------------------------------------------- #
# Ponte para o módulo 5
# --------------------------------------------------------------------------- #


def aircraft_from_sizing(
    name: str,
    wing_airfoil: str,
    span: float,
    chord: float,
    mass: float,
    tail_area: float,
    tail_span: float,
    tail_arm: float,
    cg_x: float,
    tail_airfoil: str = "NACA0009",
    vertical_volume: float = 0.04,
    extra_cd0: float = 0.0,
    dihedral: float = 2.0,
) -> Dict[str, object]:
    """Dicionário de aeronave (formato de ``config/aeronave.yaml``).

    Asa retangular, empenagem horizontal retangular com o braço ``tail_arm``
    medido entre os quartos de corda, e deriva dimensionada pelo volume de
    cauda vertical ``V_v = S_v l_t / (S b)`` com alongamento 1,5. Superfícies
    de comando padrão (aileron, profundor e leme) entram para que o módulo 5
    possa trimar e calcular a estabilidade látero-direcional.

    Args:
        name: Nome da aeronave.
        wing_airfoil: Nome do perfil da asa (sem extensão).
        span, chord: Asa [m].
        mass: Massa vazia [kg].
        tail_area, tail_span: Empenagem horizontal [m², m].
        tail_arm: Distância c/4 da asa → c/4 da empenagem [m].
        cg_x: CG a partir do bordo de ataque da asa [m].
        tail_airfoil: Perfil das empenagens.
        vertical_volume: Volume de cauda vertical.
        extra_cd0: Arrasto parasita adicional referido à área alar.
        dihedral: Diedro da asa [graus].
    """
    if min(span, chord, tail_area, tail_span, tail_arm) <= 0:
        raise ValueError("dimensões da asa e da empenagem devem ser positivas")
    area = span * chord
    c_h = tail_area / tail_span
    x_h = 0.25 * chord + tail_arm - 0.25 * c_h
    s_v = vertical_volume * area * span / tail_arm
    h_v = math.sqrt(1.5 * s_v)
    c_v = s_v / h_v
    x_v = 0.25 * chord + tail_arm - 0.25 * c_v

    def section(y: float, c: float, foil: str, dih: float = 0.0) -> Dict[str, object]:
        return {"y": round(y, 4), "chord": round(c, 4), "offset": 0.0, "twist": 0.0,
                "dihedral": dih, "airfoil": foil}

    return {
        "name": name,
        "cg_x": round(cg_x, 4),
        "cg_z": 0.0,
        "empty_mass_kg": round(mass, 3),
        "fuselage": {
            "length": round(tail_arm + chord, 3), "max_width": 0.12, "wetted_area": 0.0,
            "skin_friction": 0.008, "extra_cd0": round(extra_cd0, 5), "munk_factor": 1.0,
        },
        "surfaces": [
            {
                "name": "asa", "kind": "wing", "position": [0.0, 0.0, 0.0], "incidence": 0.0,
                "symmetric": True, "n_span": 18, "n_chord": 6, "span_distribution": "cosine",
                "sections": [section(0.0, chord, wing_airfoil, dihedral),
                             section(span / 2, chord, wing_airfoil, dihedral)],
                "controls": [{"name": "aileron", "hinge_chord": 0.75, "y_start": round(0.6 * span / 2, 4),
                              "y_end": round(span / 2, 4), "antisymmetric": True, "gain": 1.0,
                              "max_deflection": 18.0}],
            },
            {
                "name": "profundor", "kind": "htail", "position": [round(x_h, 4), 0.0, 0.02],
                "incidence": 0.0, "symmetric": True, "n_span": 8, "n_chord": 4,
                "span_distribution": "cosine",
                "sections": [section(0.0, c_h, tail_airfoil), section(tail_span / 2, c_h, tail_airfoil)],
                "controls": [{"name": "profundor", "hinge_chord": 0.65, "y_start": 0.0,
                              "y_end": round(tail_span / 2, 4), "antisymmetric": False,
                              "max_deflection": 20.0}],
            },
            {
                "name": "deriva", "kind": "vtail", "position": [round(x_v, 4), 0.0, 0.02],
                "incidence": 0.0, "symmetric": False, "n_span": 6, "n_chord": 3,
                "span_distribution": "cosine",
                "sections": [section(0.0, c_v, tail_airfoil), section(h_v, c_v, tail_airfoil)],
                "controls": [{"name": "leme", "hinge_chord": 0.60, "y_start": 0.0,
                              "y_end": round(h_v, 4), "antisymmetric": False,
                              "max_deflection": 25.0}],
            },
        ],
    }

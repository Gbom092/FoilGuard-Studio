r"""Rotação na decolagem: a aeronave consegue levantar o nariz em V_R?

Balanço de momentos em torno do trem principal, com o profundor todo a cabrar
e o avião ainda acelerando:

.. math:: \ddot\theta = \frac{q S c\,C_m + (z_{cg}-z_g) D + (x_t - x_{cg})
          (L - W) - (z_T - z_g)\,T + (z_{cg}-z_g)\,m a}{I_{yy} + m r^2}

É a mesma conta do dimensionador de comandos, aqui para uma configuração
qualquer da busca do otimizador 3D. Os coeficientes vêm da polar da aeronave
com o comando neutro; o VLM linear com a imagem do solo dá a correção do
efeito solo e a eficácia do profundor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from aircraft.geometry import Aircraft

G = 9.80665


@dataclass
class RotationCase:
    """O que não muda durante a busca: trem, propulsão e exigência."""

    gear_x: float
    ground_height: float                    # CG acima do solo [m]
    ground_alpha: float
    thrust: Callable[[float], float]
    thrust_z: float = 0.0
    rho: float = 1.225
    vr_factor: float = 1.1
    friction: float = 0.05
    required: float = 10.0                  # θ̈ mínima [°/s²]
    ry: float = 0.38                        # raio de giração adimensional em arfagem
    length: float = 1.0
    iyy: float = 0.0                        # 0 = pelo raio de giração


def elevator(aircraft: Aircraft) -> Optional[Tuple[str, float, float]]:
    """``(nome, curso para cabrar [°], corda do comando / corda)`` do profundor."""
    tail = aircraft.horizontal_tail
    pool = [c for c in (tail.controls if tail is not None else []) if not c.antisymmetric]
    if not pool:                            # asa voadora: elevon simétrico na asa
        pool = [c for c in aircraft.wing.controls if not c.antisymmetric] if tail is None else []
    if not pool:
        return None
    c = max(pool, key=lambda k: (k.y_end - k.y_start) * (1 - k.hinge_chord))
    # Atrás do CG, cabrar é subir o bordo de fuga; num canard, descer.
    front = tail is not None and tail.position[0] + 0.5 * tail.sections[0].chord < aircraft.cg_x
    return c.name, c.limit(1.0 if front else -1.0), float(1 - c.hinge_chord)


def case_from_config(aircraft: Aircraft, performance, thrust, density: float) -> RotationCase:
    """Condição de decolagem a partir das páginas de Desempenho e da Geometria.

    O trem fica onde está na aeronave de partida: a busca muda a asa, não ele.
    """
    fl, st, pa = performance.flight, performance.studies3d, performance.aircraft
    gear = aircraft.landing_gear
    mac = aircraft.wing.mean_aerodynamic_chord
    x = fl.main_gear_x_m if fl.main_gear_x_m > 0 else math.nan
    height = float(st.sim_gear_height_m)
    if gear is not None:
        if math.isfinite(gear.main_x):
            x = float(gear.main_x)
        if gear.cg_height > 0:
            height = float(gear.cg_height)
    if not math.isfinite(x):
        x = aircraft.cg_x + 0.15 * mac
    length = fl.fuselage_length_m if fl.fuselage_length_m > 0 else (
        aircraft.fuselage.length if aircraft.fuselage is not None else 0.6 * aircraft.reference_span)
    return RotationCase(x, height, float(pa.ground_alpha_deg), lambda v: float(thrust.thrust(v)),
                        float(fl.thrust_line_z_m), float(density), float(st.sim_vr_factor),
                        float(pa.rolling_friction), float(fl.rotation_accel_deg_s2), float(fl.gyration_radii[1]),
                        float(length), float(fl.inertia_kgm2[1]))


def rotation_acceleration(aircraft: Aircraft, polar, mass: float, case: RotationCase, mesh=None) -> float:
    """θ̈ [°/s²] em V_R com o profundor todo a cabrar; ``nan`` sem profundor."""
    from aircraft.control_sizing import plain_flap_factor
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    ctl = elevator(aircraft)
    if ctl is None or not polar.points:
        return math.nan
    name, travel, ratio = ctl
    s, c, b = aircraft.reference_area, aircraft.reference_chord, aircraft.reference_span
    pts = sorted(polar.points, key=lambda p: p.alpha)
    al = np.array([p.alpha for p in pts], float)
    a0 = case.ground_alpha
    free_cm = [getattr(p, "cm_neutral", math.nan) for p in pts]
    trimmed = any(abs(float(getattr(p, "deflection", 0.0) or 0.0)) > 1e-9 for p in pts)
    cm = np.array([n if trimmed and math.isfinite(n) else p.cm for n, p in zip(free_cm, pts)], float)
    vs = math.sqrt(2 * mass * G / (case.rho * s * max(float(polar.cl_max), 0.3)))
    vr = case.vr_factor * vs
    q = 0.5 * case.rho * vr * vr
    mesh = mesh if mesh is not None else build_mesh(aircraft)
    cg = (aircraft.cg_x, 0.0, aircraft.cg_z)
    height = max(case.ground_height + aircraft.wing.position[2] - aircraft.cg_z, 0.03 * b)
    ground = VLMSolver(mesh, s, c, b, cg=cg, ground_height=height)
    g0, gd = ground.solve(a0), ground.solve(a0, deflections={name: 5.0})
    f0 = VLMSolver(mesh, s, c, b, cg=cg).solve(a0)
    k = 1.0 / math.radians(5.0)
    cmd, cld = (gd.cm - g0.cm) * k, (gd.cl - g0.cl) * k
    delta = math.copysign(math.radians(travel) * plain_flap_factor(travel, ratio), cmd)
    cl = float(np.interp(a0, al, [p.cl for p in pts])) + g0.cl - f0.cl + cld * delta
    cmt = float(np.interp(a0, al, cm)) + g0.cm - f0.cm + cmd * delta
    if trimmed:                             # tira do CL a deflexão que trima
        cl -= cld * math.radians(float(np.interp(a0, al, [getattr(p, "deflection", 0.0) or 0.0 for p in pts])))
    cd = float(np.interp(a0, al, [p.cd for p in pts]))
    lift, drag, w = q * s * cl, q * s * cd, mass * G
    thr = case.thrust(vr)
    zg = aircraft.cg_z - case.ground_height
    arm = case.gear_x - aircraft.cg_x
    accel = thr - drag - case.friction * max(w - lift, 0.0)
    m = (q * s * c * cmt + case.ground_height * drag + arm * (lift - w) - (case.thrust_z - zg) * thr
         + case.ground_height * accel)
    iyy = case.iyy if case.iyy > 0 else mass * (case.length * case.ry / 2) ** 2
    return math.degrees(m / (iyy + mass * (arm ** 2 + case.ground_height ** 2)))

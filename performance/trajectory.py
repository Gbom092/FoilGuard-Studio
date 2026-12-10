r"""Decolagem por integração da trajetória, com transposição de obstáculo.

Por que a trajetória inteira
----------------------------

Um cálculo que para na velocidade de rotação responde "o avião levanta o nariz
dentro da pista?". A pergunta do regulamento é outra: **"o avião passa por cima
do obstáculo dentro da pista?"**. São critérios diferentes, e o segundo é bem
mais exigente — uma carga que rotaciona nos últimos metros não sobe os 90 cm
seguintes, e seria aprovada pelo primeiro critério.

A diferença aparece justamente no regime que decide um projeto de AeroDesign: a
carga máxima. Perto dela a aceleração residual é pequena, e o trecho entre a
rotação e o obstáculo consome uma fração grande da pista.

Modelo
------

Integração no tempo, com estado :math:`(x, z, v_x, v_z)` e atitude comandada.

Na **rolagem** a atitude é a do trem de pouso e a trajetória é horizontal:

.. math::

    N = \max\bigl(0,\; W - L - T\sin\theta\bigr), \qquad
    m\,\dot{v}_x = T\cos\theta - D - \mu N

Na **rotação**, a partir de :math:`V_{rot}`, a atitude sobe a uma taxa limitada
até o valor máximo admitido. É o que o piloto faz, e limitar a taxa importa: uma
rotação instantânea daria um pico de sustentação que não existe.

Em **voo**, com ângulo de trajetória :math:`\gamma = \arctan(v_z/v_x)` e ângulo
de ataque :math:`\alpha = \theta - \gamma`:

.. math::

    m\,\dot{v}_x = T\cos\theta - D\cos\gamma - L\sin\gamma

    m\,\dot{v}_z = T\sin\theta - D\sin\gamma + L\cos\gamma - W

O ângulo de ataque não é imposto: ele **sai** da diferença entre a atitude
comandada e a trajetória que o avião consegue fazer. É por isso que uma carga
alta produz um avião que levanta o nariz e não sobe — a atitude cresce, a
trajetória não acompanha, e o ângulo de ataque vai até o estol.

Efeito solo e estol
-------------------

Os coeficientes vêm do conjunto de polares interpolado pela **altura
instantânea**, então o ganho do solo vai sumindo conforme a aeronave sobe. E o
``CL`` é limitado pelo ``CLmax`` daquela altura: passado o estol, a simulação
não continua gerando sustentação inexistente — ela registra o estol e segue com
o que sobrou.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from core.config import AircraftConfig, MissionConfig
from core.logging_setup import get_logger
from performance.atmosphere import GRAVITY

logger = get_logger(__name__)

#: Tempo máximo simulado, como trava de segurança [s].
MAX_TIME = 60.0


@dataclass
class TrajectoryResult:
    """Resultado da simulação de decolagem.

    Attributes:
        cleared: A aeronave transpôs o obstáculo dentro da pista.
        distance_to_obstacle_m: Distância percorrida até alcançar a altura do
            obstáculo [m]. ``inf`` se não alcançou.
        ground_roll_m: Distância até tirar as rodas do chão [m].
        liftoff_speed_ms: Velocidade no instante da decolagem.
        stall_speed_ms: Velocidade de estol junto ao solo.
        rotation_speed_ms: Velocidade em que a rotação começa.
        height_at_runway_end_m: Altura alcançada no fim da pista.
        max_alpha_deg: Maior ângulo de ataque atingido.
        stalled: Alguma parte da trajetória passou do ``CLmax``.
        weight_n: Peso considerado [N].
        reason: Motivo da falha, quando houver.
        history: Estados registrados ao longo da simulação.
    """

    cleared: bool
    distance_to_obstacle_m: float
    ground_roll_m: float
    liftoff_speed_ms: float
    stall_speed_ms: float
    rotation_speed_ms: float
    height_at_runway_end_m: float
    max_alpha_deg: float
    stalled: bool
    weight_n: float
    reason: str = ""
    history: List[dict] = field(default_factory=list)

    @property
    def distance_m(self) -> float:
        """Distância de decolagem, no critério ativo."""
        return self.distance_to_obstacle_m

    def to_arrays(self) -> dict:
        """Histórico em arrays, para os gráficos."""
        if not self.history:
            return {}
        keys = self.history[0].keys()
        return {k: np.array([step[k] for step in self.history]) for k in keys}


def simulate_takeoff(
    coefficients: Callable[[float, float], Tuple[float, float]],
    cl_max_at: Callable[[float], float],
    thrust_at: Callable[[float], float],
    aircraft: AircraftConfig,
    mission: MissionConfig,
    total_mass_kg: float,
    density: float,
) -> TrajectoryResult:
    """Integra a decolagem até o obstáculo, o fim da pista ou a estagnação.

    Args:
        coefficients: Função ``(alpha_deg, altura) -> (CL, CD)`` da aeronave.
        cl_max_at: Função ``altura -> CLmax`` utilizável.
        thrust_at: Função ``velocidade -> tração [N]``.
        aircraft: Configuração da aeronave.
        mission: Pista, atmosfera e critérios.
        total_mass_kg: Massa total [kg].
        density: Densidade do ar [kg/m³].

    Returns:
        :class:`TrajectoryResult`.
    """
    weight = total_mass_kg * GRAVITY
    area = aircraft.wing_area_m2
    step = mission.time_step_s
    usable = mission.usable_runway_m
    obstacle = mission.obstacle_height_m
    wing_height = aircraft.wing_height_m

    cl_max_ground = cl_max_at(wing_height)
    if not math.isfinite(cl_max_ground) or cl_max_ground <= 0:
        return _failure(weight, "CLmax não determinado: o estol não foi encontrado")

    stall_speed = math.sqrt(2.0 * weight / (density * area * cl_max_ground))
    rotation_speed = mission.rotation_margin * stall_speed

    x = z = 0.0
    vx = vz = 0.0
    pitch = aircraft.ground_alpha_deg
    time = 0.0

    ground_roll = float("inf")
    liftoff_speed = float("nan")
    distance_to_obstacle = float("inf")
    height_at_end = 0.0
    max_alpha = -90.0
    stalled = False
    airborne = False
    history: List[dict] = []

    while time < MAX_TIME:
        speed = math.hypot(vx, vz)
        height = wing_height + z
        gamma = math.degrees(math.atan2(vz, vx)) if speed > 1e-6 else 0.0

        # Atitude comandada: fixa na rolagem, subindo a taxa limitada depois.
        if speed >= rotation_speed:
            pitch = min(
                aircraft.max_pitch_deg, pitch + aircraft.pitch_rate_deg_s * step
            )
        # No chão o ângulo de ataque é a própria atitude — que começa na do
        # trem de pouso e sobe quando o piloto rotaciona. Manter a atitude
        # inicial durante a rotação impediria a sustentação de crescer, e o
        # avião nunca sairia do chão.
        alpha = pitch - gamma if airborne else pitch
        max_alpha = max(max_alpha, alpha)

        cl, cd = coefficients(alpha, height)
        ceiling = cl_max_at(height)
        if math.isfinite(ceiling) and cl > ceiling:
            cl = ceiling
            stalled = True

        pressure = 0.5 * density * speed**2
        lift = pressure * area * cl
        drag = pressure * area * cd
        thrust = float(thrust_at(speed))

        pitch_rad = math.radians(pitch)
        gamma_rad = math.radians(gamma)

        if not airborne:
            normal = max(0.0, weight - lift - thrust * math.sin(pitch_rad))
            friction = aircraft.rolling_friction * normal
            ax = (thrust * math.cos(pitch_rad) - drag - friction) / total_mass_kg
            az = 0.0
            if normal <= 0.0 and speed >= rotation_speed:
                airborne = True
                ground_roll = x
                liftoff_speed = speed
        else:
            normal = 0.0
            ax = (
                thrust * math.cos(pitch_rad)
                - drag * math.cos(gamma_rad)
                - lift * math.sin(gamma_rad)
            ) / total_mass_kg
            az = (
                thrust * math.sin(pitch_rad)
                - drag * math.sin(gamma_rad)
                + lift * math.cos(gamma_rad)
                - weight
            ) / total_mass_kg

        history.append(
            {
                "tempo": time, "x": x, "z": z, "velocidade": speed,
                "alpha": alpha, "pitch": pitch, "gamma": gamma,
                "tracao": thrust, "sustentacao": lift, "arrasto": drag,
                "normal": normal, "CL": cl, "altura": height,
            }
        )

        # O vento de proa não muda a aerodinâmica: muda o quanto de chão o
        # avião precisa cobrir para atingir a mesma velocidade aerodinâmica.
        ground_speed_x = max(0.0, vx - mission.headwind_ms)

        vx += ax * step
        vz += az * step
        if not airborne:
            vz = 0.0
        x += ground_speed_x * step + 0.5 * ax * step**2
        z = max(0.0, z + vz * step + 0.5 * az * step**2)
        time += step

        if z >= obstacle and not math.isfinite(distance_to_obstacle):
            distance_to_obstacle = x
            break

        if x >= usable:
            height_at_end = z
            break

        # Estagnação: acelerando menos que 1 cm/s² e ainda no chão.
        if not airborne and ax < 0.01 and speed > 1.0:
            return _failure(
                weight,
                f"a aceleração se anula a {speed:.1f} m/s: tração insuficiente",
                history=history, stall_speed=stall_speed,
                rotation_speed=rotation_speed,
            )

    cleared = math.isfinite(distance_to_obstacle) and distance_to_obstacle <= usable
    reason = ""
    if not cleared:
        if obstacle <= 0.0 and math.isfinite(ground_roll) and ground_roll <= usable:
            # Sem obstáculo declarado, rotacionar dentro da pista basta.
            cleared = True
            distance_to_obstacle = ground_roll
        elif not math.isfinite(ground_roll):
            reason = (
                f"não rotacionou dentro da pista (V de rotação "
                f"{rotation_speed:.1f} m/s não foi alcançada)"
            )
        else:
            reason = (
                f"rotacionou a {ground_roll:.1f} m mas só alcançou "
                f"{height_at_end:.2f} m no fim da pista, contra os "
                f"{obstacle:.2f} m exigidos"
            )

    return TrajectoryResult(
        cleared=cleared,
        distance_to_obstacle_m=distance_to_obstacle,
        ground_roll_m=ground_roll,
        liftoff_speed_ms=liftoff_speed,
        stall_speed_ms=stall_speed,
        rotation_speed_ms=rotation_speed,
        height_at_runway_end_m=height_at_end,
        max_alpha_deg=max_alpha,
        stalled=stalled,
        weight_n=weight,
        reason=reason,
        history=history,
    )


def _failure(
    weight: float,
    reason: str,
    history: Optional[List[dict]] = None,
    stall_speed: float = float("nan"),
    rotation_speed: float = float("nan"),
) -> TrajectoryResult:
    """Resultado de uma decolagem inviável."""
    return TrajectoryResult(
        cleared=False,
        distance_to_obstacle_m=math.inf,
        ground_roll_m=math.inf,
        liftoff_speed_ms=float("nan"),
        stall_speed_ms=stall_speed,
        rotation_speed_ms=rotation_speed,
        height_at_runway_end_m=0.0,
        max_alpha_deg=float("nan"),
        stalled=False,
        weight_n=weight,
        reason=reason,
        history=history or [],
    )

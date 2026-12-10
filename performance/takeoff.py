r"""Corrida de decolagem e segmento de subida.

Equação da corrida
------------------

Durante a corrida no solo, com a atitude travada pelo trem de pouso, a
aceleração vem do balanço de quatro forças:

.. math::

    m\,\frac{dV}{dt} = T(V) - D(V) - \mu\,\bigl(W - L(V)\bigr)

O termo de atrito é o que torna o problema interessante: à medida que a asa
ganha sustentação, o peso sobre as rodas diminui e o atrito cai junto. Uma
asa que sustenta mais cedo acelera melhor mesmo arrastando mais — e é por isso
que o perfil de maior ``CL/CD`` nem sempre é o que decola mais curto.

Integração no espaço
--------------------

Em vez de integrar no tempo, integra-se na velocidade, usando
:math:`V\,dV = a\,ds`:

.. math:: s = \int_{0}^{V_{LO}} \frac{V}{a(V)}\,dV

A vantagem é direta: a variável de interesse é a distância, e a integral no
espaço a entrega sem passar pelo tempo. Usa-se a regra do trapézio sobre uma
malha uniforme em :math:`V`, que converge rápido porque :math:`V/a` é suave em
toda a faixa — exceto se a aceleração se anular, caso tratado explicitamente
como "o avião não acelera até a rotação".

Velocidade de rotação
---------------------

.. math:: V_{LO} = k_{rot}\,V_{stall}, \qquad
          V_{stall} = \sqrt{\frac{2W}{\rho\,S\,C_{L\max}}}

Rotacionar exatamente na velocidade de estol não é voo, é um instante de
equilíbrio seguido de estol; a margem usual é 10 a 20 %.

Vento de proa
-------------

O vento de proa reduz a **velocidade de solo** necessária, não a velocidade
aerodinâmica. A integração é feita em velocidade aerodinâmica, mas a distância
percorrida usa :math:`V_{solo} = V - V_{vento}`, que é onde o ganho aparece.

Segmento de subida
------------------

Decolar dentro da pista não basta: existe carga que rotaciona e depois não
sobe. A razão de subida em voo estabilizado é

.. math:: RC = \frac{V_2\,\bigl(T(V_2) - D\bigr)}{W}

avaliada em :math:`V_2 = k_{climb}\,V_{stall}`, fora do efeito solo — porque a
aeronave já saiu dele, e mantê-lo aqui daria uma subida otimista que não existe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.config import AircraftConfig, MissionConfig
from core.logging_setup import get_logger
from performance.aerodynamics import AircraftAerodynamics
from performance.atmosphere import GRAVITY
from performance.propulsion import ThrustModel

logger = get_logger(__name__)


@dataclass
class TakeoffResult:
    """Resultado da corrida de decolagem.

    Attributes:
        distance_m: Distância percorrida até a rotação [m]. ``inf`` quando a
            aeronave não acelera até :math:`V_{LO}`.
        liftoff_speed_ms: Velocidade aerodinâmica de rotação.
        stall_speed_ms: Velocidade de estol na configuração e peso atuais.
        weight_n: Peso total considerado [N].
        min_acceleration: Menor aceleração encontrada na corrida [m/s²].
        limiting_speed_ms: Velocidade onde a aceleração foi mínima — indica
            onde a corrida "empaca" quando a distância explode.
        feasible: ``True`` se houve aceleração positiva em toda a corrida.
        reason: Motivo da inviabilidade, quando houver.
        speeds: Malha de velocidades usada na integração.
        distances: Distância acumulada em cada velocidade.
    """

    distance_m: float
    liftoff_speed_ms: float
    stall_speed_ms: float
    weight_n: float
    min_acceleration: float
    limiting_speed_ms: float
    feasible: bool
    reason: str = ""
    speeds: np.ndarray = field(default_factory=lambda: np.empty(0))
    distances: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass
class ClimbResult:
    """Resultado do segmento de subida.

    Attributes:
        climb_rate_ms: Razão de subida [m/s]. Negativa significa que a
            aeronave não se sustenta em subida com essa carga.
        climb_speed_ms: Velocidade :math:`V_2` usada.
        thrust_n: Tração disponível em :math:`V_2`.
        drag_n: Arrasto em :math:`V_2`.
        gradient: Gradiente de subida (adimensional, ``RC/V_2``).
    """

    climb_rate_ms: float
    climb_speed_ms: float
    thrust_n: float
    drag_n: float
    gradient: float


def takeoff_run(
    aero: AircraftAerodynamics,
    thrust: ThrustModel,
    aircraft: AircraftConfig,
    mission: MissionConfig,
    total_mass_kg: float,
    density: float,
) -> TakeoffResult:
    """Integra a corrida de decolagem até a velocidade de rotação.

    Args:
        aero: Aerodinâmica da aeronave (com efeito solo, se ativado).
        thrust: Modelo de tração.
        aircraft: Configuração da aeronave.
        mission: Pista, atmosfera e critérios.
        total_mass_kg: Massa total (vazio + carga útil) [kg].
        density: Densidade do ar [kg/m³].

    Returns:
        :class:`TakeoffResult`.
    """
    weight = total_mass_kg * GRAVITY
    area = aircraft.wing_area_m2

    v_stall = aero.stall_speed(weight, density, area)
    v_liftoff = mission.rotation_margin * v_stall

    # Coeficientes durante a corrida: a atitude é fixa, imposta pelo trem de
    # pouso, e não varia com a velocidade.
    cl_ground, cd_ground_section = aero.section_at_alpha(aircraft.ground_alpha_deg)
    cl_ground = min(cl_ground, aero.cl_max_wing)
    cd_ground = (
        cd_ground_section + aero.cd0_extra + float(aero.induced_drag(cl_ground))
    )

    n = int(mission.integration_steps)
    speeds = np.linspace(0.0, v_liftoff, n + 1)
    q = 0.5 * density * speeds**2

    lift = q * area * cl_ground
    drag = q * area * cd_ground
    available = thrust.thrust(speeds)

    # O peso sobre as rodas nunca é negativo: a partir do momento em que a asa
    # sustenta o avião inteiro, o atrito simplesmente desaparece.
    normal_load = np.maximum(0.0, weight - lift)
    friction = aircraft.rolling_friction * normal_load

    acceleration = (available - drag - friction) * GRAVITY / weight
    min_index = int(np.argmin(acceleration[1:]) + 1) if n >= 1 else 0
    min_acceleration = float(acceleration[min_index])

    if min_acceleration <= 1e-6:
        return TakeoffResult(
            distance_m=math.inf,
            liftoff_speed_ms=v_liftoff,
            stall_speed_ms=v_stall,
            weight_n=weight,
            min_acceleration=min_acceleration,
            limiting_speed_ms=float(speeds[min_index]),
            feasible=False,
            reason=(
                f"aceleração se anula a {speeds[min_index]:.1f} m/s: "
                "tração insuficiente para chegar à rotação"
            ),
            speeds=speeds,
        )

    # Velocidade de solo: o vento de proa não muda a aerodinâmica, muda o
    # quanto de chão o avião precisa cobrir para atingir a mesma velocidade
    # aerodinâmica.
    ground_speed = np.maximum(0.0, speeds - mission.headwind_ms)
    integrand = ground_speed / acceleration

    distances = np.concatenate(
        [[0.0], np.cumsum(np.diff(speeds) * (integrand[:-1] + integrand[1:]) / 2.0)]
    )

    return TakeoffResult(
        distance_m=float(distances[-1]),
        liftoff_speed_ms=v_liftoff,
        stall_speed_ms=v_stall,
        weight_n=weight,
        min_acceleration=min_acceleration,
        limiting_speed_ms=float(speeds[min_index]),
        feasible=True,
        speeds=speeds,
        distances=distances,
    )


def climb_rate(
    aero_free: AircraftAerodynamics,
    thrust: ThrustModel,
    aircraft: AircraftConfig,
    mission: MissionConfig,
    total_mass_kg: float,
    density: float,
    stall_speed_ms: Optional[float] = None,
) -> ClimbResult:
    """Razão de subida no segmento seguinte à decolagem.

    Args:
        aero_free: Aerodinâmica **fora** do efeito solo.
        thrust: Modelo de tração.
        aircraft: Configuração da aeronave.
        mission: Critérios de missão.
        total_mass_kg: Massa total [kg].
        density: Densidade do ar [kg/m³].
        stall_speed_ms: Velocidade de estol já calculada; recalculada se
            ausente.

    Returns:
        :class:`ClimbResult`.
    """
    weight = total_mass_kg * GRAVITY
    area = aircraft.wing_area_m2

    v_stall = stall_speed_ms or aero_free.stall_speed(weight, density, area)
    v2 = mission.climb_speed_factor * v_stall

    q = 0.5 * density * v2**2
    cl = weight / (q * area)
    cd = aero_free.drag_coefficient(cl)
    drag = q * area * cd
    available = float(thrust.thrust(v2))

    rate = v2 * (available - drag) / weight
    return ClimbResult(
        climb_rate_ms=float(rate),
        climb_speed_ms=float(v2),
        thrust_n=available,
        drag_n=float(drag),
        gradient=float(rate / v2) if v2 > 0 else 0.0,
    )

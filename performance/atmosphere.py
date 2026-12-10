r"""Atmosfera padrão (ISA) com desvio de temperatura.

Por que a altitude entra no cálculo
-----------------------------------

A densidade aparece em toda a cadeia: na sustentação, no arrasto e na
velocidade de estol. Uma competição a 600 m de altitude num dia quente pode ter
densidade 10 % menor que ao nível do mar em dia padrão, e a distância de
decolagem cresce aproximadamente com :math:`1/\rho^{2}` — os mesmos 10 % viram
mais de 20 % de pista. Ignorar isso é a diferença entre o avião decolar no
projeto e não decolar no campeonato.

Modelo
------

Troposfera padrão, com gradiente térmico :math:`L = -6{,}5\,\text{K/km}`:

.. math::

    T = T_0 + L\,h + \Delta T, \qquad
    p = p_0\left(\frac{T_0 + L\,h}{T_0}\right)^{-g/(L R)}, \qquad
    \rho = \frac{p}{R\,T}

O desvio :math:`\Delta T` (dia quente) entra apenas na temperatura usada para
a densidade, não na integração da pressão — que é o tratamento usual de
"altitude-densidade" em desempenho de aeronaves.
"""

from __future__ import annotations

from typing import Tuple

#: Temperatura ao nível do mar [K].
T0 = 288.15
#: Pressão ao nível do mar [Pa].
P0 = 101325.0
#: Gradiente térmico da troposfera [K/m].
LAPSE_RATE = -0.0065
#: Constante do ar seco [J/(kg·K)].
R_AIR = 287.058
#: Aceleração da gravidade [m/s²].
GRAVITY = 9.80665


def isa_conditions(
    altitude_m: float, temperature_offset_c: float = 0.0
) -> Tuple[float, float, float]:
    """Condições atmosféricas na altitude indicada.

    Args:
        altitude_m: Altitude-pressão [m].
        temperature_offset_c: Desvio em relação à ISA [°C].

    Returns:
        Tupla ``(temperatura [K], pressão [Pa], densidade [kg/m³])``.

    Raises:
        ValueError: Altitude fora da troposfera modelada.
    """
    if not -500.0 <= altitude_m <= 11000.0:
        raise ValueError("Altitude fora da troposfera padrão (-500 a 11000 m).")

    t_standard = T0 + LAPSE_RATE * altitude_m
    pressure = P0 * (t_standard / T0) ** (-GRAVITY / (LAPSE_RATE * R_AIR))
    temperature = t_standard + temperature_offset_c
    density = pressure / (R_AIR * temperature)
    return temperature, pressure, density


def air_density(altitude_m: float, temperature_offset_c: float = 0.0) -> float:
    """Densidade do ar [kg/m³] na altitude e desvio térmico indicados."""
    return isa_conditions(altitude_m, temperature_offset_c)[2]

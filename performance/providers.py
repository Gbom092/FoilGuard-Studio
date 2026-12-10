r"""Fontes de coeficientes para a simulação de decolagem.

A trajetória precisa de duas funções: os coeficientes da aeronave em um dado
ângulo de ataque e altura, e o ``CLmax`` utilizável naquela altura. Este módulo
constrói essas funções a partir das duas origens possíveis.

**Da polar 2D do perfil** (módulo 4). A sustentação da seção é corrigida para
asa finita por um fator, o arrasto induzido é somado analiticamente e o efeito
solo entra pelo fator de Wieselsberger, agora avaliado na **altura
instantânea** em vez de uma altura fixa.

**Da polar 3D da aeronave** (módulo 5). Os coeficientes vêm do conjunto de
polares resolvido em várias alturas pelo método das imagens, sem nenhuma
correção empírica.

As duas expõem a mesma interface, de modo que a simulação de trajetória não
precisa saber de onde os números vieram.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

from aircraft.ground_set import GroundPolarSet
from core.config import AircraftConfig
from core.logging_setup import get_logger
from performance.aerodynamics import AircraftAerodynamics, ground_effect_factor

logger = get_logger(__name__)

#: Assinatura de uma fonte de coeficientes.
CoefficientProvider = Callable[[float, float], Tuple[float, float]]
CeilingProvider = Callable[[float], float]


def from_section_polar(
    aero: AircraftAerodynamics, config: AircraftConfig
) -> Tuple[CoefficientProvider, CeilingProvider]:
    """Coeficientes da aeronave a partir da polar 2D do perfil.

    Args:
        aero: Aerodinâmica montada da polar 2D, **sem** efeito solo aplicado.
        config: Configuração da aeronave.

    Returns:
        Tupla ``(coeficientes, clmax)``.
    """
    span = config.wing_span_m

    def coefficients(alpha_deg: float, height: float) -> Tuple[float, float]:
        cl_section, cd_section = aero.section_at_alpha(alpha_deg)
        cl = min(cl_section * config.cl_3d_factor, aero.cl_max_wing)

        factor = 1.0
        if config.ground_effect:
            factor = ground_effect_factor(height, span)
        induced = cl**2 / (math.pi * config.oswald_efficiency * aero.aspect_ratio)
        return float(cl), float(cd_section + config.cd0_extra + factor * induced)

    def ceiling(_height: float) -> float:
        # A correção de Wieselsberger não fala sobre sustentação máxima, então
        # o CLmax não varia com a altura nesta origem. É uma limitação do
        # modelo 2D, não uma propriedade do escoamento.
        return float(aero.cl_max_wing)

    return coefficients, ceiling


def from_ground_set(
    ground_set: GroundPolarSet,
) -> Tuple[CoefficientProvider, CeilingProvider]:
    """Coeficientes da aeronave a partir das polares 3D em várias alturas.

    Args:
        ground_set: Conjunto já resolvido.

    Returns:
        Tupla ``(coeficientes, clmax)``.
    """
    return ground_set.coefficients, ground_set.cl_max

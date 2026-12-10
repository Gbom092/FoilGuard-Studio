r"""Cargas ao longo da envergadura.

De onde vem a distribuição
--------------------------

Não de uma aproximação elíptica: vem da mesma solução VLM que produziu a polar
3D. Cada faixa já tem área, corda e ``cl`` local, então a sustentação por
unidade de envergadura sai direto de

.. math:: \ell(y) = q\, c_l(y)\, c(y)

com :math:`q = \tfrac{1}{2}\rho V^2`. Uma asa com washout, afilamento e
*endplates* carrega bem diferente de uma elipse — e é justamente perto da ponta,
onde essas diferenças são maiores, que a aproximação elíptica engana para o lado
inseguro.

Integração
----------

Partindo da ponta em direção à raiz:

.. math::
    V(y) = \int_y^{b/2} \ell(\eta)\,\mathrm{d}\eta, \qquad
    M(y) = \int_y^{b/2} V(\eta)\,\mathrm{d}\eta

O momento em cada estação é, portanto, a integral do cortante — e não
:math:`V \cdot braço`, que só valeria para carga concentrada.

Alívio inercial
---------------

A massa da própria asa age para baixo e **alivia** a flexão: a longarina não
precisa aguentar a sustentação inteira, e sim a sustentação menos o peso do que
está distribuído ao longo dela. Ignorar isso é conservador, mas numa asa
voadora, em que quase toda a massa está na asa, o conservadorismo chega a ser
grande demais para ser útil. O alívio entra com o mesmo fator de carga da
sustentação, porque é a mesma aceleração que atua nos dois.

Torção
------

O momento de torção em cada estação vem do momento de perfil mais a
excentricidade entre o centro aerodinâmico local e o eixo elástico — que se
assume no ponto informado da corda. É a parcela que dimensiona a resistência a
torção do conjunto (o ``GJ`` da seção), não a flexão.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from aircraft.analysis import AeroPoint
from aircraft.geometry import SURFACE_WING, Aircraft
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Aceleração da gravidade [m/s²].
GRAVITY = 9.80665


@dataclass
class SpanLoads:
    """Esforços ao longo da semi-envergadura.

    Todos os vetores têm o mesmo tamanho e vão da raiz (``y = 0``) à ponta.

    Attributes:
        y: Estações na envergadura [m].
        chord: Corda local [m].
        lift_per_length: Sustentação por metro, já com o fator de carga [N/m].
        weight_per_length: Peso distribuído por metro, com o fator de carga
            [N/m]. Positivo, subtraído da sustentação.
        shear: Força cortante [N].
        moment: Momento fletor [N·m].
        torsion: Momento de torção [N·m].
        load_factor: Fator de carga usado.
        safety_factor: Fator de segurança aplicado aos esforços.
        condition: Descrição da condição analisada.
    """

    y: np.ndarray
    chord: np.ndarray
    lift_per_length: np.ndarray
    weight_per_length: np.ndarray
    shear: np.ndarray
    moment: np.ndarray
    torsion: np.ndarray
    load_factor: float
    safety_factor: float
    condition: str = ""

    @property
    def half_span(self) -> float:
        """Semi-envergadura coberta pelas cargas [m]."""
        return float(self.y[-1]) if self.y.size else 0.0

    @property
    def root_moment(self) -> float:
        """Momento fletor na raiz [N·m] — o maior de todos."""
        return float(np.max(np.abs(self.moment))) if self.moment.size else 0.0

    @property
    def root_shear(self) -> float:
        """Cortante na raiz [N]."""
        return float(np.max(np.abs(self.shear))) if self.shear.size else 0.0

    @property
    def root_torsion(self) -> float:
        """Torção na raiz [N·m]."""
        return float(np.max(np.abs(self.torsion))) if self.torsion.size else 0.0

    def rows(self) -> List[Dict[str, object]]:
        """Tabela para exportação."""
        return [
            {
                "y": float(self.y[i]),
                "corda": float(self.chord[i]),
                "sustentacao_por_metro": float(self.lift_per_length[i]),
                "peso_por_metro": float(self.weight_per_length[i]),
                "cortante": float(self.shear[i]),
                "momento_fletor": float(self.moment[i]),
                "torcao": float(self.torsion[i]),
            }
            for i in range(self.y.size)
        ]

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Fator de carga": round(self.load_factor, 2),
            "Fator de segurança": round(self.safety_factor, 2),
            "Condição": self.condition,
            "Momento fletor na raiz [N·m]": round(self.root_moment, 2),
            "Cortante na raiz [N]": round(self.root_shear, 1),
            "Torção na raiz [N·m]": round(self.root_torsion, 2),
            "Semi-envergadura [m]": round(self.half_span, 3),
        }


def build_loads(
    point: AeroPoint,
    aircraft: Aircraft,
    total_mass_kg: float,
    load_factor: float = 2.5,
    safety_factor: float = 1.5,
    density: float = 1.225,
    velocity_ms: float = 14.0,
    distributed_mass_kg: float = 0.0,
    elastic_axis: float = 0.25,
    section_cm: float = -0.05,
    condition: str = "",
) -> SpanLoads:
    r"""Monta os esforços a partir de um ponto da polar 3D.

    A forma da distribuição vem do VLM; a **escala** é ajustada para que a
    sustentação total corresponda a :math:`n\,m\,g`. Esse reescalonamento é o
    que liga a aerodinâmica ao caso de projeto: a polar foi resolvida numa
    velocidade de referência, e o dimensionamento acontece na condição crítica,
    que é outra.

    Args:
        point: Ponto da polar 3D de onde sai a distribuição.
        aircraft: Geometria; usa apenas a asa principal.
        total_mass_kg: Massa total da aeronave na condição analisada.
        load_factor: Fator de carga :math:`n`.
        safety_factor: Fator de segurança aplicado aos esforços finais.
        density: Massa específica do ar [kg/m³].
        velocity_ms: Velocidade da condição [m/s].
        distributed_mass_kg: Massa distribuída ao longo da **semi-asa**, para
            o alívio inercial. Zero desliga o alívio.
        elastic_axis: Posição do eixo elástico em frações da corda.
        section_cm: Momento de perfil em torno de ``c/4``, usado na torção.
            Negativo em perfil convencional; perto de zero num perfil
            refletido de asa voadora.
        condition: Texto que descreve o caso, para o relatório.

    Returns:
        :class:`SpanLoads`.

    Raises:
        ValueError: Se o ponto não tiver faixas de asa.
    """
    wing_index = _wing_index(aircraft)
    strips = [s for s in point.strips if s.surface == wing_index and s.y >= 0.0]
    if len(strips) < 2:
        raise ValueError(
            "O ponto da polar não tem faixas suficientes na semi-asa direita "
            "para montar a distribuição de esforços."
        )
    strips.sort(key=lambda s: s.y)

    y = np.array([s.y for s in strips], dtype=float)
    chord = np.array([s.chord for s in strips], dtype=float)
    cl = np.array([s.cl for s in strips], dtype=float)

    # As faixas dão valores nos **centros**, então a primeira fica a meia
    # largura da raiz e a última a meia largura da ponta. Integrar só entre
    # elas perderia justamente o trecho da raiz, onde o momento é máximo.
    # Estende-se a carga por continuidade até a raiz e até zero na ponta
    # física, que é onde a circulação de fato acaba.
    tip = _wing_tip(aircraft)
    y, chord, cl = _extend_to_ends(y, chord, cl, tip)

    dynamic_pressure = 0.5 * density * velocity_ms**2
    shape = dynamic_pressure * cl * chord

    # Reescalonamento: a integral da forma tem de dar metade do peso majorado.
    half_weight = 0.5 * load_factor * total_mass_kg * GRAVITY
    integral = float(np.trapezoid(shape, y)) if y.size > 1 else 0.0
    if abs(integral) < 1e-9:
        raise ValueError(
            "A distribuição de sustentação integra a zero no ponto escolhido; "
            "escolha um ângulo de ataque com sustentação positiva."
        )
    lift_per_length = shape * (half_weight / integral)

    # Alívio inercial, distribuído proporcionalmente à área local — é como a
    # massa de revestimento, nervura e longarina de fato se distribui.
    weight_per_length = np.zeros_like(y)
    if distributed_mass_kg > 0.0:
        area_shape = chord.copy()
        area_integral = float(np.trapezoid(area_shape, y))
        if area_integral > 0:
            weight_per_length = (
                area_shape
                * (load_factor * distributed_mass_kg * GRAVITY / area_integral)
            )

    net = lift_per_length - weight_per_length

    shear = _integrate_from_tip(net, y)
    moment = _integrate_from_tip(shear, y)

    # Torção: momento de perfil mais a excentricidade entre o centro
    # aerodinâmico (c/4) e o eixo elástico informado.
    eccentricity = (elastic_axis - 0.25) * chord
    pitching = section_cm * dynamic_pressure * chord**2
    torsion_per_length = pitching + net * eccentricity
    torsion = _integrate_from_tip(torsion_per_length, y)

    factor = float(safety_factor)
    return SpanLoads(
        y=y,
        chord=chord,
        lift_per_length=lift_per_length * factor,
        weight_per_length=weight_per_length * factor,
        shear=shear * factor,
        moment=moment * factor,
        torsion=torsion * factor,
        load_factor=float(load_factor),
        safety_factor=factor,
        condition=condition or f"n = {load_factor:.1f}, V = {velocity_ms:.1f} m/s",
    )


def _integrate_from_tip(values: np.ndarray, y: np.ndarray) -> np.ndarray:
    r"""Integra da ponta para a raiz, com ``y`` crescente.

    O cortante numa estação é tudo o que está **para fora** dela, então a
    integração começa na ponta, onde vale zero, e cresce em direção à raiz:

    .. math:: F(y_i) = \int_{y_i}^{b/2} v(\eta)\,\mathrm{d}\eta
    """
    if y.size < 2:
        return np.zeros_like(values)
    trapezoids = 0.5 * (values[:-1] + values[1:]) * np.diff(y)
    # Soma dos trechos à direita de cada estação; zero na ponta.
    suffix = np.concatenate([np.cumsum(trapezoids[::-1])[::-1], [0.0]])
    return suffix


def _extend_to_ends(
    y: np.ndarray, chord: np.ndarray, cl: np.ndarray, tip: float
) -> tuple:
    """Prolonga a distribuição até a raiz e até a ponta física."""
    if y[0] > 1e-9:
        y = np.concatenate([[0.0], y])
        chord = np.concatenate([[chord[0]], chord])
        cl = np.concatenate([[cl[0]], cl])
    if tip > y[-1] + 1e-9:
        y = np.concatenate([y, [tip]])
        chord = np.concatenate([chord, [chord[-1]]])
        cl = np.concatenate([cl, [0.0]])
    return y, chord, cl


def _wing_tip(aircraft: Aircraft) -> float:
    """Semi-envergadura da asa principal [m]."""
    return float(aircraft.wing.half_span)


def _wing_index(aircraft: Aircraft) -> int:
    """Índice da asa principal na lista de superfícies."""
    for index, surface in enumerate(aircraft.surfaces):
        if surface.kind == SURFACE_WING:
            return index
    raise ValueError("A aeronave não tem uma superfície do tipo 'wing'.")


def critical_point(
    points: Sequence[AeroPoint], target_cl: Optional[float] = None
) -> AeroPoint:
    """Escolhe o ponto da polar que dimensiona a estrutura.

    Sem alvo, é o de maior sustentação utilizável: é lá que a asa carrega mais
    e, mais importante, onde a distribuição fica mais carregada na ponta.

    Args:
        points: Pontos da polar.
        target_cl: Sustentação alvo; escolhe o ponto mais próximo.

    Raises:
        ValueError: Se a lista estiver vazia.
    """
    usable = [p for p in points if p.cl > 0]
    if not usable:
        raise ValueError("Nenhum ponto com sustentação positiva na polar.")
    if target_cl is None:
        return max(usable, key=lambda p: p.cl)
    return min(usable, key=lambda p: abs(p.cl - target_cl))

r"""Ponte entre a polar 3D e o cálculo de carga útil.

O que muda em relação ao módulo 4
---------------------------------

O módulo de desempenho, sozinho, precisa de dois parâmetros que o usuário
**estima**: o ``cl_3d_factor``, que traduz o ``clmax`` do perfil para o da asa,
e o alongamento com um fator de Oswald arbitrado. São exatamente os dois pontos
em que uma polar 2D não consegue falar pela aeronave.

Com a aeronave modelada, os dois deixam de ser palpite:

* o :math:`C_{L\max}` vem do **início real do estol**, detectado pela seção
  crítica, já contando torção, afilamento e a mistura de perfis ao longo da
  envergadura;
* a eficiência de envergadura vem do próprio cálculo do arrasto induzido, e não
  de uma tabela.

Efeito solo
-----------

Quando o pipeline resolve uma **segunda polar com o plano de solo presente**
(método das imagens), essa polar já contém o efeito solo por inteiro: mais
sustentação para o mesmo ângulo, distribuição alterada, arrasto induzido menor.
Nesse caso nenhum fator empírico é aplicado — seria contar o mesmo efeito duas
vezes.

O fator de Wieselsberger continua disponível para quando só existe a polar de
ar livre; ele é uma aproximação sobre o arrasto induzido apenas, e o módulo
avisa qual dos dois caminhos foi usado.

Como o acoplamento é feito
--------------------------

O arrasto da polar 3D é separado em duas parcelas: a induzida, que depende de
:math:`C_L^2`, e todo o resto (viscoso das superfícies mais parasita), que
depende do ângulo de ataque. A parcela induzida é ajustada por mínimos
quadrados a

.. math:: C_{D_i} = \frac{C_L^{2}}{\pi\,e_{ef}\,AR}

o que devolve um fator de Oswald **efetivo e medido**, não arbitrado. Essa
separação é o que permite aplicar o efeito solo corretamente: perto do chão só
a parcela induzida cai, e o resto do arrasto continua o mesmo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from aircraft.analysis import AircraftPolar
from aircraft.geometry import Aircraft
from core.config import AircraftConfig
from core.logging_setup import get_logger
from performance.aerodynamics import AerodynamicsError, AircraftAerodynamics, ground_effect_factor

logger = get_logger(__name__)


@dataclass
class Polar3DAerodynamics(AircraftAerodynamics):
    """Aerodinâmica da aeronave vinda da polar 3D calculada.

    Mantém a mesma interface usada pela corrida de decolagem e pela busca de
    carga útil, de modo que todo o módulo 4 funciona sem alteração — o que
    muda é a origem dos números.

    Attributes:
        effective_oswald: Fator de Oswald ajustado à polar calculada.
        stall_alpha: Ângulo de início do estol [graus].
        ground_source: Como o efeito solo foi obtido: ``imagens``,
            ``wieselsberger`` ou ``nenhum``.
    """

    effective_oswald: float = float("nan")
    stall_alpha: float = float("nan")
    ground_source: str = "nenhum"

    @classmethod
    def from_aircraft_polar(
        cls,
        polar: AircraftPolar,
        geometry: Aircraft,
        in_ground_effect: bool = False,
        wing_height_m: float = 0.20,
    ) -> "Polar3DAerodynamics":
        """Constrói a aerodinâmica de desempenho a partir da polar 3D.

        Args:
            polar: Polar da aeronave já calculada.
            geometry: Geometria correspondente.
            in_ground_effect: Aplica o fator de Wieselsberger à parcela
                induzida.
            wing_height_m: Altura da asa em relação ao solo [m].

        Returns:
            Instância pronta para o cálculo de decolagem.

        Raises:
            AerodynamicsError: Polar curta demais ou sem estol detectado.
        """
        usable = polar.usable()
        if len(usable) < 3:
            raise AerodynamicsError(
                f"Polar 3D de '{polar.aircraft}' tem pontos de menos para o "
                "cálculo de desempenho."
            )

        alpha = np.array([p.alpha for p in usable], dtype=float)
        cl = np.array([p.cl for p in usable], dtype=float)
        cd_induced = np.array([p.cd_induced for p in usable], dtype=float)
        cd_other = np.array(
            [p.cd_viscous + p.cd_parasite for p in usable], dtype=float
        )

        aspect_ratio = geometry.wing.aspect_ratio
        oswald = _fit_oswald(cl, cd_induced, aspect_ratio)

        # Uma polar já resolvida com o plano de solo traz o efeito inteiro
        # dentro dela; aplicar o fator empírico por cima contaria duas vezes.
        computed_in_ground = polar.ground_height is not None

        factor = 1.0
        source = "nenhum"
        if computed_in_ground:
            source = "imagens"
        elif in_ground_effect:
            factor = ground_effect_factor(wing_height_m, geometry.reference_span)
            source = "wieselsberger"

        cl_max = polar.cl_max
        if not math.isfinite(cl_max) or cl_max <= 0:
            raise AerodynamicsError(
                f"Polar 3D de '{polar.aircraft}' sem CLmax utilizável: o estol "
                "não foi alcançado na varredura de alpha."
            )

        return cls(
            alpha=alpha,
            cl_section=cl,
            cd_section=cd_other,
            cl_max_wing=float(cl_max),
            aspect_ratio=float(aspect_ratio),
            oswald=float(oswald),
            cd0_extra=0.0,
            ground_factor=float(factor),
            profile=polar.aircraft,
            effective_oswald=float(oswald),
            stall_alpha=float(polar.stall_alpha),
            ground_source=source,
        )

    def describe(self) -> dict:
        """Resumo do que foi extraído da polar 3D."""
        return {
            "CLmax da aeronave": round(self.cl_max_wing, 4),
            "Alpha de estol [°]": round(self.stall_alpha, 2),
            "Alongamento": round(self.aspect_ratio, 3),
            "Oswald efetivo (ajustado)": round(self.effective_oswald, 4),
            "Efeito solo": self.ground_source,
            "Fator de efeito solo": round(self.ground_factor, 4),
        }


def _fit_oswald(cl: np.ndarray, cd_induced: np.ndarray, aspect_ratio: float) -> float:
    r"""Ajusta o fator de Oswald efetivo por mínimos quadrados.

    Ajusta :math:`C_{D_i} = k\,C_L^{2}` sem termo constante — a origem é um
    ponto físico, não um grau de liberdade: sem sustentação não há arrasto
    induzido. Daí :math:`e_{ef} = 1/(\pi\,AR\,k)`.
    """
    if aspect_ratio <= 0:
        return 1.0
    x = cl**2
    valid = np.isfinite(x) & np.isfinite(cd_induced) & (x > 1e-9)
    if valid.sum() < 2:
        return 1.0
    slope = float(np.sum(x[valid] * cd_induced[valid]) / np.sum(x[valid] ** 2))
    if slope <= 1e-12:
        return 1.0
    return float(1.0 / (math.pi * aspect_ratio * slope))


def sync_performance_config(
    config: AircraftConfig, geometry: Aircraft, polar: Optional[AircraftPolar] = None
) -> AircraftConfig:
    """Alinha o bloco de desempenho com a aeronave modelada.

    Área alar, envergadura e massa vazia passam a vir da geometria, e não de
    campos digitados à parte. Manter os dois conjuntos em paralelo seria a
    receita para uma carga útil calculada com a asa de um projeto e a
    aerodinâmica de outro.

    Args:
        config: Bloco de desempenho a atualizar (modificado no lugar).
        geometry: Aeronave modelada.
        polar: Polar 3D, quando disponível.

    Returns:
        O próprio ``config``, já atualizado.
    """
    config.wing_area_m2 = float(geometry.reference_area)
    config.wing_span_m = float(geometry.reference_span)
    config.empty_mass_kg = float(geometry.empty_mass_kg)
    # O arrasto do resto do avião e o CLmax da asa deixam de ser estimativas:
    # já estão dentro da polar 3D.
    config.cd0_extra = 0.0
    config.cl_3d_factor = 1.0
    if polar is not None and math.isfinite(polar.static_margin):
        logger.info(
            "Desempenho sincronizado com a aeronave '%s': S=%.4f m², b=%.3f m.",
            geometry.name, config.wing_area_m2, config.wing_span_m,
        )
    return config

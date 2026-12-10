r"""Da polar 2D do perfil à polar 3D da aeronave.

O que o XFOIL não sabe
----------------------

A polar do XFOIL descreve uma seção de asa de envergadura infinita. Três
correções separam esse resultado da aeronave real, e nenhuma delas é pequena.

**1. Sustentação máxima da asa finita.** A distribuição de sustentação ao longo
da envergadura não é uniforme; a estação mais carregada estola primeiro e
arrasta as vizinhas. A asa nunca atinge o :math:`c_{l\max}` da seção. O fator
``cl_3d_factor`` (0,85–0,92 para asas de aeromodelo bem comportadas) traduz
essa perda. É o parâmetro mais influente do módulo inteiro, porque
:math:`C_{L\max}` fixa a velocidade de rotação e a distância de decolagem
escala com :math:`1/C_{L\max}`.

**2. Arrasto induzido.** Não existe em 2D e domina em baixa velocidade e alto
:math:`C_L` — que é precisamente o regime da decolagem:

.. math:: C_{D_i} = \frac{C_L^{2}}{\pi\,e\,AR}

**3. Arrasto do resto do avião.** Fuselagem, empenagem, trem de pouso e
interferência. Entra como ``cd0_extra``, referido à área alar.

Efeito solo
-----------

Perto do solo a esteira de vórtices é bloqueada e o arrasto induzido cai. Usa-se
o fator clássico de Wieselsberger:

.. math::

    \phi = \frac{(16h/b)^{2}}{1 + (16h/b)^{2}}

Com a asa a 0,2 m do solo e envergadura de 2,2 m, :math:`\phi \approx 0{,}70` —
uma redução de 30 % no induzido durante toda a corrida. Desprezar o efeito solo
é conservador; incluí-lo é mais realista, e a opção fica com o usuário.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from core.config import AircraftConfig
from core.logging_setup import get_logger
from xfoil.polar import Polar

logger = get_logger(__name__)


class AerodynamicsError(ValueError):
    """Polar insuficiente para montar a aerodinâmica da aeronave."""


@dataclass
class AircraftAerodynamics:
    """Coeficientes da aeronave completa, derivados da polar do perfil.

    Attributes:
        alpha: Ângulos da polar 2D [graus].
        cl_section: Sustentação da seção.
        cd_section: Arrasto da seção.
        cl_max_wing: :math:`C_{L\\max}` já corrigido para asa finita.
        aspect_ratio: Alongamento.
        oswald: Fator de Oswald.
        cd0_extra: Arrasto parasita de tudo exceto a asa.
        ground_factor: Fator de efeito solo sobre o induzido (1 = sem efeito).
        profile: Nome do perfil, para rastreabilidade.
    """

    alpha: np.ndarray
    cl_section: np.ndarray
    cd_section: np.ndarray
    cl_max_wing: float
    aspect_ratio: float
    oswald: float
    cd0_extra: float
    ground_factor: float
    profile: str = ""

    # -- construção --------------------------------------------------------- #
    @classmethod
    def from_polar(
        cls,
        polar: Polar,
        config: AircraftConfig,
        cl_max_section: Optional[float] = None,
        in_ground_effect: bool = True,
    ) -> "AircraftAerodynamics":
        """Monta a aerodinâmica da aeronave a partir da polar do perfil.

        Args:
            polar: Polar 2D convergida.
            config: Configuração da aeronave.
            cl_max_section: ``CLmax`` da seção. Quando ``None``, usa o máximo
                da polar — o que superestima se a varredura não alcançou o
                estol, motivo pelo qual o pipeline passa o valor detectado
                pelo critério de estol configurado.
            in_ground_effect: Aplica o fator de Wieselsberger.

        Returns:
            Instância pronta para consulta.

        Raises:
            AerodynamicsError: Polar com menos de três pontos.
        """
        if polar.n_points < 3:
            raise AerodynamicsError(
                f"Polar de '{polar.name}' tem pontos de menos para o cálculo 3D."
            )

        order = np.argsort(polar.alpha)
        alpha = np.asarray(polar.alpha, float)[order]
        cl = np.asarray(polar.cl, float)[order]
        cd = np.asarray(polar.cd, float)[order]

        section_max = (
            float(cl_max_section)
            if cl_max_section is not None and math.isfinite(cl_max_section)
            else float(np.nanmax(cl))
        )

        factor = 1.0
        if in_ground_effect and config.ground_effect:
            factor = ground_effect_factor(config.wing_height_m, config.wing_span_m)

        return cls(
            alpha=alpha,
            cl_section=cl,
            cd_section=cd,
            cl_max_wing=section_max * config.cl_3d_factor,
            aspect_ratio=config.aspect_ratio,
            oswald=config.oswald_efficiency,
            cd0_extra=config.cd0_extra,
            ground_factor=factor,
            profile=polar.name,
        )

    # -- consultas ---------------------------------------------------------- #
    def section_at_alpha(self, alpha_deg: float) -> tuple:
        """Coeficientes 2D no ângulo indicado, por interpolação.

        Fora da faixa da polar os valores das extremidades são mantidos — sem
        extrapolação, que produziria arrasto negativo ou sustentação
        impossível.

        Returns:
            Tupla ``(cl, cd)`` da seção.
        """
        cl = float(np.interp(alpha_deg, self.alpha, self.cl_section))
        cd = float(np.interp(alpha_deg, self.alpha, self.cd_section))
        return cl, cd

    def induced_drag(self, cl: float | np.ndarray) -> np.ndarray:
        """Arrasto induzido no :math:`C_L` indicado, já com efeito solo."""
        cl_array = np.asarray(cl, dtype=float)
        induced = cl_array**2 / (math.pi * self.oswald * self.aspect_ratio)
        return induced * self.ground_factor

    def drag_coefficient(self, cl: float, alpha_deg: Optional[float] = None) -> float:
        """Arrasto total da aeronave no ponto de operação indicado.

        Args:
            cl: Coeficiente de sustentação da aeronave.
            alpha_deg: Quando informado, o arrasto de perfil é lido nesse
                ângulo (situação da corrida, com atitude travada pelo trem de
                pouso). Quando ``None``, é lido no ângulo que produz o ``cl``
                pedido (situação de voo livre).

        Returns:
            :math:`C_D` total referido à área alar.
        """
        if alpha_deg is not None:
            _, cd_profile = self.section_at_alpha(alpha_deg)
        else:
            cd_profile = self.profile_drag_at_cl(cl)
        return float(cd_profile + self.cd0_extra + self.induced_drag(cl))

    def profile_drag_at_cl(self, cl: float) -> float:
        """Arrasto de perfil no ``cl`` pedido, no ramo ascendente da polar.

        A polar é dupla-valorada: o mesmo ``cl`` ocorre antes e depois do
        estol. Só o ramo anterior ao :math:`c_{l\\max}` tem sentido físico aqui,
        e é o único consultado.
        """
        peak = int(np.argmax(self.cl_section))
        branch_cl = self.cl_section[: peak + 1]
        branch_cd = self.cd_section[: peak + 1]
        if branch_cl.size < 2:
            return float(self.cd_section[0])
        return float(np.interp(cl, branch_cl, branch_cd))

    def stall_speed(self, weight_n: float, density: float, area: float) -> float:
        """Velocidade de estol da aeronave [m/s].

        .. math:: V_{stall} = \\sqrt{\\frac{2W}{\\rho\\,S\\,C_{L\\max}}}
        """
        if self.cl_max_wing <= 0:
            raise AerodynamicsError(
                f"CLmax não positivo para '{self.profile}'; verifique a polar."
            )
        return math.sqrt(2.0 * weight_n / (density * area * self.cl_max_wing))


def ground_effect_factor(height_m: float, span_m: float) -> float:
    """Fator de redução do arrasto induzido por efeito solo (Wieselsberger).

    Args:
        height_m: Altura da asa em relação ao solo [m].
        span_m: Envergadura [m].

    Returns:
        Fator em ``(0, 1]``: 1 significa ausência de efeito solo.
    """
    if height_m <= 0 or span_m <= 0:
        return 1.0
    ratio = (16.0 * height_m / span_m) ** 2
    return float(ratio / (1.0 + ratio))

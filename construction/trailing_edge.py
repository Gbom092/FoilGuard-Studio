r"""Folga ou degrau no fechamento do bordo de fuga.

Motivação construtiva
---------------------

Numa asa entelada, o revestimento do extradorso e o do intradorso são colados um
ao outro no bordo de fuga. O fechamento raramente é perfeito: sobra um degrau de
poucos décimos de milímetro, uma pequena abertura, ou uma linha de cola que
engrossa a saída.

É um defeito **fisicamente distinto** dos outros três do módulo. Rugosidade age
sobre a transição, abaulamento e protuberância mudam a curvatura local — a folga
de bordo de fuga altera a **condição de Kutta**, que é onde a circulação em torno
do perfil é fixada. Consequências típicas:

* engrossamento da esteira, com aumento do arrasto de base;
* deslocamento do ``CM``, porque a carga junto ao bordo de fuga tem o maior
  braço em relação ao quarto de corda;
* pequena perda de ``dCL/dalpha``, já que a circulação efetiva cai.

Modelo
------

O bordo de fuga é aberto por :math:`g` (meia-abertura), com o degrau **rampeado**
ao longo dos últimos ``ramp_length`` da corda:

.. math::

    \delta(x) = \pm\, g \cdot t(x)^{2}\,(3 - 2\,t(x)), \qquad
    t(x) = \operatorname{clip}\!\left(\frac{x - x_0}{L},\ 0,\ 1\right)

com :math:`x_0 = 1 - L`. O sinal é ``+`` no extradorso e ``−`` no intradorso, de
modo que a abertura total no bordo de fuga seja :math:`2g`.

A rampa usa **smoothstep** (:math:`3t^2 - 2t^3`) em vez de linear porque a
derivada é nula nas duas extremidades. Uma rampa linear introduziria uma quebra
de inclinação no ponto onde ela começa, e o XFOIL leria essa quebra como um
degrau geométrico — gerando um pico de pressão que seria artefato do modelo e
não do defeito real. É a mesma preocupação que motivou as janelas suaves nos
demais modelos de defeito deste módulo.
"""

from __future__ import annotations

from typing import List

import numpy as np

from core.config import TrailingGapConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


def gap_ramp(x: np.ndarray, ramp_length: float) -> np.ndarray:
    """Perfil da rampa de abertura ao longo da corda.

    Args:
        x: Coordenadas ``x/c``.
        ramp_length: Extensão da rampa a partir do bordo de fuga.

    Returns:
        Valores em ``[0, 1]``: zero antes da rampa, 1 no bordo de fuga, com
        derivada nula nas duas extremidades.
    """
    length = max(float(ramp_length), 1e-6)
    start = 1.0 - length
    t = np.clip((np.asarray(x, dtype=float) - start) / length, 0.0, 1.0)
    return t**2 * (3.0 - 2.0 * t)


def apply_trailing_gap(
    airfoil: Airfoil,
    gap: float,
    config: TrailingGapConfig,
    name_suffix: str = "",
) -> Airfoil:
    """Abre o bordo de fuga por ``gap`` de cada lado, com rampa suave.

    Args:
        airfoil: Perfil de referência.
        gap: Meia-abertura no bordo de fuga, em frações da corda. Positiva
            abre; negativa fecha (sobreposição de colagem).
        config: Parâmetros do defeito.
        name_suffix: Sufixo do nome resultante.

    Returns:
        Novo perfil. Com ``gap = 0`` retorna cópia exata do original.
    """
    if abs(gap) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{name_suffix}")

    upper, lower = airfoil.surfaces()
    upper, lower = upper.copy(), lower.copy()

    upper[:, 1] += gap * gap_ramp(upper[:, 0], config.ramp_length)
    lower[:, 1] -= gap * gap_ramp(lower[:, 0], config.ramp_length)

    coords = np.vstack([upper[::-1], lower[1:]])
    return Airfoil(f"{airfoil.name}{name_suffix}", coords, airfoil.source)


def trailing_gap_levels(config: TrailingGapConfig) -> List[float]:
    """Aberturas configuradas, ordenadas por severidade crescente."""
    if not config.enabled:
        return []
    return sorted({float(g) for g in config.gaps if abs(g) > 0}, key=abs)

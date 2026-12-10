r"""Protuberâncias e amassados localizados no bordo de ataque.

Motivação construtiva
---------------------

O bordo de ataque é a região mais crítica e a mais sujeita a dano: excesso de
cola, emenda de filme mal assentada, lixamento irregular, amassado de pouso ou
transporte. Como é ali que se dá o pico de sucção e a formação da bolha laminar
de separação, um defeito de poucos décimos de milímetro tem efeito
desproporcional sobre ``CLmax`` e sobre o arrasto.

Modelo
------

Perturbação local do tipo **gaussiana modificada**, aplicada normal à superfície:

.. math::

    \delta(x) = s\,A \exp\!\left(-\frac{(x - x_0)^2}{2\sigma^2}\right),
    \qquad \sigma = \frac{w}{2\sqrt{2\ln 2}}

onde :math:`x_0` = ``position``, :math:`A` = ``amplitude``, :math:`w` =
``width`` é a **largura a meia altura** (FWHM) e :math:`s = \pm 1` distingue
protuberância de amassado.

A gaussiana é preferível a uma bolha de suporte compacto (tipo *bump* cúbico)
porque é :math:`C^{\infty}`: não introduz descontinuidade de curvatura em
nenhuma ordem, o que evita picos de pressão numéricos que seriam artefato do
modelo e não do defeito. A cauda é truncada em :math:`4\sigma` e a perturbação
é atenuada por uma janela junto ao bordo de ataque e ao bordo de fuga para não
deslocar o ponto de estagnação nem abrir o bordo de fuga.

O parâmetro ``surface`` permite aplicar o defeito no extradorso (caso mais
severo, por afetar a região de sucção), no intradorso, ou em ambos.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from core.config import LeadingEdgeConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)

#: Converte largura a meia altura (FWHM) em desvio-padrão.
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def bump_shape(
    x: np.ndarray, position: float, width: float, truncation: float = 4.0
) -> np.ndarray:
    """Forma normalizada da protuberância (amplitude unitária).

    Args:
        x: Coordenadas ``x/c``.
        position: Centro do defeito ``x_0/c``.
        width: Largura a meia altura ``w/c``.
        truncation: Truncamento da cauda, em múltiplos de :math:`\\sigma`.

    Returns:
        Vetor de valores em ``[0, 1]``.
    """
    x = np.asarray(x, dtype=float)
    sigma = max(width * FWHM_TO_SIGMA, 1e-6)
    delta = x - position
    shape = np.exp(-(delta**2) / (2.0 * sigma**2))
    shape[np.abs(delta) > truncation * sigma] = 0.0
    # Janela de extremidade: vai a zero exatamente no ponto de estagnação e no
    # bordo de fuga, mas recupera a amplitude plena em poucos milésimos de
    # corda — um defeito a 2% da corda não pode ser artificialmente atenuado.
    return shape * _edge_window(x)


def _edge_window(
    x: np.ndarray, le_width: float = 0.004, te_width: float = 0.05
) -> np.ndarray:
    """Janela suave (``smoothstep``) que anula a perturbação nas extremidades.

    Args:
        x: Coordenadas ``x/c``.
        le_width: Largura da transição junto ao bordo de ataque.
        te_width: Largura da transição junto ao bordo de fuga.

    Returns:
        Valores em ``[0, 1]``, com derivada nula nas duas bordas.
    """

    def smoothstep(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, 1.0)
        return t**2 * (3.0 - 2.0 * t)

    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return smoothstep(x / le_width) * smoothstep((1.0 - x) / te_width)


def apply_leading_edge_defect(
    airfoil: Airfoil,
    amplitude: float,
    config: LeadingEdgeConfig,
    name_suffix: str = "",
) -> Airfoil:
    """Aplica a protuberância/amassado no bordo de ataque.

    Args:
        airfoil: Perfil de referência.
        amplitude: Amplitude ``A`` em frações da corda.
        config: Parâmetros do defeito (posição, largura, superfície, sinal).
        name_suffix: Sufixo do nome resultante.

    Returns:
        Novo perfil. Com ``amplitude = 0`` retorna cópia exata do original.
    """
    if abs(amplitude) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{name_suffix}")

    upper, lower = airfoil.surfaces()
    magnitude = amplitude * float(config.sign)

    if config.surface in ("upper", "both"):
        shape = bump_shape(upper[:, 0], config.position, config.width)
        upper = upper.copy()
        upper[:, 1] += magnitude * shape
    if config.surface in ("lower", "both"):
        shape = bump_shape(lower[:, 0], config.position, config.width)
        lower = lower.copy()
        lower[:, 1] -= magnitude * shape

    coords = np.vstack([upper[::-1], lower[1:]])
    return Airfoil(f"{airfoil.name}{name_suffix}", coords, airfoil.source)


def leading_edge_levels(config: LeadingEdgeConfig) -> List[float]:
    """Amplitudes configuradas, ordenadas por severidade crescente."""
    if not config.enabled:
        return []
    return sorted({float(a) for a in config.amplitudes if abs(a) > 0}, key=abs)

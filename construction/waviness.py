r"""Abaulamento (*waviness*) da região entre nervuras.

Motivação construtiva
---------------------

Numa asa de aeromodelo com revestimento tensionado (monokote, papel, filme) o
recobrimento se apoia apenas nas nervuras. Onde há **chapeamento** — tipicamente
os primeiros 15 % da corda, junto ao bordo de ataque, e os últimos 15 %, junto
ao bordo de fuga — a superfície é rígida e mantém a forma projetada. Entre esses
dois trechos, o filme fica sem apoio e **abaula** entre nervuras: para dentro,
por tensionamento do filme, ou para fora, por pressão interna.

O efeito aerodinâmico é relevante justamente porque ocorre na região de
recuperação de pressão do extradorso: uma concavidade ali antecipa a separação e
degrada ``CLmax``, enquanto uma convexidade altera o gradiente adverso.

Modelo
------

A perturbação é aplicada **normal à superfície**, dentro da região suscetível
:math:`[x_1, x_2]` = ``[le_sheeting_end, te_sheeting_start]``:

.. math::

    \delta(x) = A\;\sin\!\left(\frac{n\pi\,(x - x_1)}{x_2 - x_1}\right)\,
                W(x), \qquad x \in [x_1, x_2]

com :math:`n` = ``n_half_waves`` meias-ondas e a janela de transição suave

.. math::

    W(x) = \sin^{2}\!\left(\frac{\pi\,(x - x_1)}{x_2 - x_1}\right)

A janela :math:`W` é o ponto importante do modelo: sem ela, a perturbação
terminaria abruptamente na fronteira do chapeamento, criando uma
**descontinuidade de inclinação** que o XFOIL interpretaria como um degrau
geométrico — gerando um pico de pressão espúrio que nada tem a ver com o defeito
real. Com :math:`W`, a amplitude e sua primeira derivada vão suavemente a zero
nas duas bordas, que é o comportamento físico do filme colado ao chapeamento.

O extradorso recebe a perturbação multiplicada por ``upper_surface_factor``
(``1.0`` = para fora; negativo = para dentro, o filme puxado para a cavidade) e
o intradorso por ``lower_surface_factor``, o que permite representar desde
abaulamento simétrico (``1.0`` e ``1.0``) até defeito só no extradorso
(intradorso ``0.0``), só no intradorso (extradorso ``0.0``) ou com os dois
lados no mesmo sentido (um dos fatores negativo).

Número de bolhas: da geometria real, não de um palpite
-------------------------------------------------------

Quantas bolhas cabem na região livre não é arbitrário — sai da **corda local**
e do **espaçamento real das nervuras**:

.. math::

    n_{\text{vãos}} = \operatorname{round}\!\left(
        \frac{(x_2 - x_1)\, c}{s_{\text{nervura}}} \right)

Uma asa de corda 750 mm com nervuras a cada 90 mm tem cerca de 6 vãos na região
livre; uma de corda 418 mm tem 3. São perturbações geometricamente distintas, e
a diferença importa: bolhas mais curtas têm curvatura local maior para a mesma
amplitude, e portanto efeito aerodinâmico diferente.

Como ``chord_mm`` e ``rib_spacing_mm`` são grandezas que o usuário **mede com
uma régua**, o modelo deixa de depender de um número abstrato. Quando não são
informados, o programa cai no modo antigo, com ``n_half_waves`` explícito.

Variabilidade entre vãos
------------------------

Numa asa real os vãos não são idênticos: tensão do filme, cola e manuseio
variam. Cada vão pode receber amplitude sorteada com coeficiente de variação
``bay_amplitude_cv``, o que permite rodar várias realizações e obter uma
**distribuição** de degradação em vez de um valor único.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from core.config import WavinessConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


def susceptible_region(config: WavinessConfig) -> Tuple[float, float]:
    """Faixa de corda suscetível ao abaulamento.

    Returns:
        Tupla ``(x_inicial, x_final)`` em frações da corda.
    """
    return float(config.le_sheeting_end), float(config.te_sheeting_start)


def bay_count(config: WavinessConfig, chord_mm: Optional[float] = None) -> int:
    """Número de vãos entre nervuras dentro da região suscetível.

    Args:
        config: Parâmetros do abaulamento.
        chord_mm: Corda local em milímetros. Se ``None`` (ou se o espaçamento
            de nervuras não estiver configurado), usa ``n_half_waves``.

    Returns:
        Número de vãos, sempre >= 1.
    """
    chord = chord_mm if chord_mm is not None else config.chord_mm
    spacing = config.rib_spacing_mm

    if not chord or not spacing or chord <= 0 or spacing <= 0:
        return max(1, int(config.n_half_waves))

    x1, x2 = susceptible_region(config)
    free_length_mm = (x2 - x1) * chord
    return max(1, int(round(free_length_mm / spacing)))


def bay_waviness_shape(
    x: np.ndarray,
    config: WavinessConfig,
    n_bays: int,
    amplitudes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Forma do abaulamento com uma bolha por vão de nervura.

    Cada vão recebe uma meia-senoide própria, nula nas duas bordas — que é
    exatamente onde está a nervura, ponto de apoio rígido do revestimento.
    Isso reproduz a física melhor do que uma onda contínua ao longo de toda a
    região livre: o filme é preso a cada nervura, não solto de ponta a ponta.

    Args:
        x: Coordenadas ``x/c``.
        config: Parâmetros do abaulamento.
        n_bays: Número de vãos.
        amplitudes: Amplitude relativa de cada vão (média 1.0). ``None`` usa
            amplitude uniforme.

    Returns:
        Vetor de forma, nulo fora da região suscetível.
    """
    x1, x2 = susceptible_region(config)
    xs = np.asarray(x, dtype=float)
    shape = np.zeros_like(xs)

    if x2 - x1 <= 1e-9 or n_bays < 1:
        return shape

    edges = np.linspace(x1, x2, n_bays + 1)
    scale = np.ones(n_bays) if amplitudes is None else np.asarray(amplitudes, float)

    for i in range(n_bays):
        a, b = edges[i], edges[i + 1]
        mask = (xs >= a) & (xs <= b)
        if not np.any(mask):
            continue
        t = (xs[mask] - a) / (b - a)
        shape[mask] += float(scale[i]) * np.sin(np.pi * t)

    return shape


def sample_bay_amplitudes(
    n_bays: int, coefficient_of_variation: float, rng: np.random.Generator
) -> np.ndarray:
    """Sorteia a amplitude relativa de cada vão.

    Numa asa real os vãos não saem idênticos — tensão do filme, cola e manuseio
    variam de um para o outro. Sortear a amplitude permite rodar várias
    realizações e obter uma **distribuição** de degradação, em vez de um número
    único que finge uma precisão que a fabricação não tem.

    Args:
        n_bays: Número de vãos.
        coefficient_of_variation: Desvio relativo (0 = todos iguais).
        rng: Gerador aleatório.

    Returns:
        Vetor de amplitudes relativas não negativas, de média próxima de 1.
    """
    if coefficient_of_variation <= 0:
        return np.ones(n_bays)
    values = 1.0 + rng.normal(0.0, coefficient_of_variation, size=n_bays)
    return np.clip(values, 0.0, None)


def waviness_shape(x: np.ndarray, config: WavinessConfig) -> np.ndarray:
    """Forma normalizada do abaulamento (amplitude unitária).

    Args:
        x: Coordenadas ``x/c``.
        config: Parâmetros do abaulamento.

    Returns:
        Vetor com valores em ``[-1, 1]``, nulo fora da região suscetível.
    """
    x1, x2 = susceptible_region(config)
    span = x2 - x1
    if span <= 1e-9:
        return np.zeros_like(x)

    xi = (np.asarray(x, dtype=float) - x1) / span
    inside = (xi >= 0.0) & (xi <= 1.0)
    shape = np.zeros_like(xi)
    n = max(1, int(config.n_half_waves))
    shape[inside] = (
        np.sin(n * np.pi * xi[inside]) * np.sin(np.pi * xi[inside]) ** 2
    )
    return shape


def apply_waviness(
    airfoil: Airfoil,
    amplitude: float,
    config: WavinessConfig,
    name_suffix: str = "",
    chord_mm: Optional[float] = None,
    seed: Optional[int] = None,
    bay_values: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Airfoil:
    """Aplica o abaulamento entre nervuras.

    Args:
        airfoil: Perfil de referência.
        amplitude: Amplitude ``A`` em frações da corda. Positiva = para fora
            (bolha), negativa = para dentro (afundamento).
        config: Parâmetros do modelo.
        name_suffix: Sufixo do nome do perfil resultante.
        chord_mm: Corda local em milímetros. Quando informada (junto com
            ``rib_spacing_mm``), o número de bolhas sai da geometria real.
        seed: Semente para a variabilidade entre vãos. ``None`` desativa o
            sorteio e usa amplitude uniforme — o comportamento determinístico.
        bay_values: Amplitudes relativas já amostradas ``(extradorso,
            intradorso)``, uma por vão (ex.: do hipercubo latino). Têm
            prioridade sobre ``seed``.

    Returns:
        Novo perfil. Com ``amplitude = 0`` retorna cópia exata do original.
    """
    if abs(amplitude) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{name_suffix}")

    upper, lower = airfoil.surfaces()

    n_bays = bay_count(config, chord_mm)
    amps_lower = None
    if bay_values is not None:
        bay_amplitudes = np.asarray(bay_values[0], float)[:n_bays]
        amps_lower = np.asarray(bay_values[1], float)[:n_bays]
    elif seed is not None and config.bay_amplitude_cv > 0:
        rng = np.random.default_rng(seed)
        bay_amplitudes = sample_bay_amplitudes(
            n_bays, config.bay_amplitude_cv, rng
        )
        if config.independent_surfaces:
            amps_lower = sample_bay_amplitudes(n_bays, config.bay_amplitude_cv, rng)
    else:
        bay_amplitudes = None
    if amps_lower is None:
        amps_lower = bay_amplitudes

    shape_upper = bay_waviness_shape(upper[:, 0], config, n_bays, bay_amplitudes)
    shape_lower = bay_waviness_shape(lower[:, 0], config, n_bays, amps_lower)

    new_upper = upper.copy()
    new_lower = lower.copy()
    new_upper[:, 1] += amplitude * getattr(config, "upper_surface_factor", 1.0) * shape_upper
    new_lower[:, 1] -= amplitude * config.lower_surface_factor * shape_lower

    coords = np.vstack([new_upper[::-1], new_lower[1:]])
    return Airfoil(f"{airfoil.name}{name_suffix}", coords, airfoil.source)


def lhs_bay_amplitudes(
    n_samples: int, n_bays: int, config: WavinessConfig, rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Amplitudes relativas por vão para ``n_samples`` realizações, por LHS.

    Cada vão (e, com ``independent_surfaces``, cada lado) é uma dimensão do
    hipercubo; os quantis uniformes viram normais com média 1 e desvio
    ``bay_amplitude_cv``, cortadas em zero como no sorteio puro.
    """
    from scipy.stats import norm

    from construction.shape_errors import latin_hypercube

    cv = max(float(config.bay_amplitude_cv), 0.0)
    if cv <= 0:
        ones = np.ones(n_bays)
        return [(ones, ones) for _ in range(n_samples)]
    d = n_bays * (2 if config.independent_surfaces else 1)
    u = latin_hypercube(n_samples, d, rng)
    z = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    a = np.clip(1.0 + cv * z, 0.0, None)
    out = []
    for row in a:
        up = row[:n_bays]
        lo = row[n_bays:] if config.independent_surfaces else up
        out.append((up, lo))
    return out


def waviness_levels(config: WavinessConfig) -> List[float]:
    """Amplitudes configuradas, ordenadas por severidade crescente."""
    if not config.enabled:
        return []
    return sorted({float(a) for a in config.amplitudes if abs(a) > 0}, key=abs)

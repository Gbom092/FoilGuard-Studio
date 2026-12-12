r"""Modelo de rugosidade de superfície.

Motivação física
----------------

Em aeromodelos de AeroDesign a superfície real (monokote sobre nervuras, fibra
lixada, impressão 3D) nunca é hidraulicamente lisa. O efeito aerodinâmico da
rugosidade se manifesta por **dois mecanismos distintos**, e um modelo honesto
precisa representar os dois:

1. **Antecipação da transição laminar-turbulenta.** Este é, de longe, o efeito
   dominante no regime de baixo Reynolds (:math:`10^5`–:math:`10^6`). Uma
   rugosidade de poucos décimos de milímetro basta para disparar a transição no
   bordo de ataque, eliminando a extensão laminar que dá ao perfil seu baixo
   arrasto. O resultado típico é um aumento de ``CD`` de 30–60 % com pouca
   mudança em ``CLmax``.

2. **Perturbação geométrica da superfície.** Micro-ondulações alteram
   localmente a distribuição de pressão e a estabilidade da camada limite.

Modelo de transição
-------------------

O XFOIL trata a transição explicitamente, então a rugosidade é traduzida em uma
posição de transição forçada :math:`x_{tr}`. Adota-se a correlação empírica

.. math::

    x_{tr}(k) = \max\Bigl(x_{tr}^{\min},\;
                          x_{tr}^{0}\,\exp(-C_k \, k/c)\Bigr)

com :math:`k/c` a altura de rugosidade adimensional e :math:`C_k` =
``transition_sensitivity`` (padrão 400, calibrado para que :math:`k/c = 10^{-3}`
— cerca de 0,25 mm em corda de 250 mm — leve a transição praticamente ao bordo
de ataque, comportamento consistente com o critério de rugosidade admissível
:math:`Re_k \approx 200`).

O decaimento exponencial foi escolhido em vez de linear porque reproduz a
saturação observada: uma vez que a transição chega ao bordo de ataque,
aumentar a rugosidade praticamente não altera mais a posição.

Modelo geométrico
-----------------

Ruído de banda limitada, superposto normalmente à superfície:

.. math::

    \delta(s) = k_{rms}\sqrt{2}\,
        \sum_{p=1}^{P} \frac{1}{\sqrt{P}}
        \sin\!\left(\frac{2\pi s}{\lambda_p} + \phi_p\right)

com comprimentos de onda :math:`\lambda_p` distribuídos em torno de
``wavelength`` e fases :math:`\phi_p` aleatórias de semente fixa (a análise é
reprodutível). A amplitude é atenuada perto do bordo de ataque e do bordo de
fuga por uma janela suave, evitando que o ruído destrua o nariz ou abra o bordo
de fuga — o que produziria uma geometria inválida em vez de um defeito realista.

Limitações declaradas
---------------------

O XFOIL é um método de painéis com camada limite integral: ele **não** resolve
rugosidade distribuída. O modelo aqui é, portanto, uma **representação
equivalente**, adequada para *comparar perfis entre si* quanto à sensibilidade,
e não para prever o ``CD`` absoluto de uma asa rugosa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from core.config import RoughnessConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


@dataclass
class RoughnessLevel:
    """Um nível de rugosidade a ser simulado.

    Attributes:
        k: Altura característica de rugosidade em frações da corda.
        label: Rótulo legível.
        xtr_top: Posição de transição forçada resultante no extradorso.
        xtr_bottom: Idem para o intradorso.
    """

    k: float
    label: str
    xtr_top: float
    xtr_bottom: float


def transition_position(
    k: float, config: RoughnessConfig, baseline_xtr: float = 1.0
) -> float:
    """Posição de transição forçada correspondente a uma rugosidade.

    Args:
        k: Altura de rugosidade em frações da corda.
        config: Parâmetros do modelo.
        baseline_xtr: Posição de transição do perfil liso (1.0 = livre).

    Returns:
        Posição :math:`x_{tr}/c` em ``[xtr_min, baseline_xtr]``.
    """
    if k <= 0.0 or not config.force_transition:
        return float(baseline_xtr)
    decayed = baseline_xtr * math.exp(-config.transition_sensitivity * k)
    return float(max(config.xtr_min, min(baseline_xtr, decayed)))


def roughness_levels(
    config: RoughnessConfig,
    baseline_xtr_top: float = 1.0,
    baseline_xtr_bottom: float = 1.0,
    transition=None,
) -> List[RoughnessLevel]:
    """Gera os níveis de rugosidade configurados.

    Os níveis são distribuídos **geometricamente** entre ``k_min`` e ``k_max``,
    e não linearmente, porque o efeito aerodinâmico satura: uma progressão
    geométrica amostra melhor a região de transição rápida.

    Args:
        config: Parâmetros de rugosidade.
        baseline_xtr_top: Transição do perfil liso, extradorso.
        baseline_xtr_bottom: Transição do perfil liso, intradorso.

    Returns:
        Lista de :class:`RoughnessLevel`, do mais leve ao mais severo.
    """
    if not config.enabled or config.n_levels < 1:
        return []

    k_min = max(config.k_min, 1e-6)
    k_max = max(config.k_max, k_min * 1.0001)
    if config.n_levels == 1:
        values = [k_max]
    else:
        values = np.geomspace(k_min, k_max, config.n_levels).tolist()

    levels: List[RoughnessLevel] = []
    for k in values:
        levels.append(
            RoughnessLevel(
                k=float(k),
                label=f"roughness_k{k:.5f}",
                xtr_top=(transition(k)[0] if transition else
                         transition_position(k, config, baseline_xtr_top)),
                xtr_bottom=(transition(k)[1] if transition else
                            transition_position(k, config, baseline_xtr_bottom)),
            )
        )
    return levels


def apply_roughness(
    airfoil: Airfoil,
    k: float,
    config: RoughnessConfig,
    name_suffix: str = "",
) -> Airfoil:
    """Superpõe o ruído geométrico de rugosidade à superfície do perfil.

    Args:
        airfoil: Perfil de referência.
        k: Amplitude RMS da rugosidade em frações da corda.
        config: Parâmetros do modelo.
        name_suffix: Sufixo do nome do perfil resultante.

    Returns:
        Novo perfil perturbado. Com ``k = 0`` retorna uma cópia exata do
        original (propriedade verificada nos testes).
    """
    if k <= 0.0:
        return airfoil.copy(f"{airfoil.name}{name_suffix}")

    upper, lower = airfoil.surfaces()
    rng = np.random.default_rng(config.random_seed)
    n_modes = 6
    wavelengths = config.wavelength * np.geomspace(0.5, 2.0, n_modes)

    def perturb(surface: np.ndarray, sign: float) -> np.ndarray:
        x = surface[:, 0]
        noise = np.zeros_like(x)
        for wavelength in wavelengths:
            phase = rng.uniform(0.0, 2.0 * math.pi)
            noise += np.sin(2.0 * math.pi * x / max(wavelength, 1e-6) + phase)
        noise *= math.sqrt(2.0) * k / math.sqrt(n_modes)
        # Janela suave: zera nas extremidades para preservar nariz e bordo de fuga.
        window = np.sin(np.pi * np.clip(x, 0.0, 1.0)) ** 2
        out = surface.copy()
        out[:, 1] += sign * noise * window
        return out

    new_upper = perturb(upper, +1.0)
    new_lower = perturb(lower, -1.0)
    # Garante que as superfícies continuem partindo do mesmo bordo de ataque.
    new_upper[0] = upper[0]
    new_lower[0] = lower[0]

    coords = np.vstack([new_upper[::-1], new_lower[1:]])
    result = Airfoil(f"{airfoil.name}{name_suffix}", coords, airfoil.source)
    return result



# --------------------------------------------------------------------------- #
# Rugosidade crítica: transição por Re_k
# --------------------------------------------------------------------------- #

def _surfaces_from_dump(bl):
    """Separa a saída do DUMP em extradorso e intradorso, do BA para o BF."""
    x = np.asarray(bl["x"], float)
    n = len(x)
    # O DUMP vai do BF superior ao BA, ao BF inferior e segue pela esteira.
    i_le = int(np.argmin(x[: max(n - 1, 1)]))
    upper = {k: np.asarray(v, float)[: i_le + 1][::-1] for k, v in bl.items()}
    lower = {k: np.asarray(v, float)[i_le:] for k, v in bl.items()}
    # Corta a esteira: o intradorso termina no primeiro ponto em x >= 1.
    xl = lower["x"]
    end = int(np.argmax(xl >= 0.9999)) + 1 if np.any(xl >= 0.9999) else len(xl)
    lower = {k: v[:end] for k, v in lower.items()}
    return upper, lower


def roughness_velocity_ratio(k: float, dstar: np.ndarray) -> np.ndarray:
    """u(k)/Ue na camada limite laminar (perfil de Pohlhausen, δ = δ*/0,3)."""
    delta = np.maximum(np.asarray(dstar, float) / 0.3, 1e-12)
    eta = np.clip(k / delta, 0.0, 1.0)
    return 2 * eta - 2 * eta ** 3 + eta ** 4


def critical_transition(bl, k: float, reynolds: float, re_k_crit: float = 600.0,
                        xtr_min: float = 0.0):
    """Transição forçada pela rugosidade em cada superfície.

    Para rugosidade de altura ``k`` (fração da corda), a transição ocorre no
    primeiro ponto, a partir do bordo de ataque, em que

    .. math:: Re_k = \\frac{u_k\\,k}{\\nu} = \\frac{u_k}{U_\\infty}\\,\\frac{k}{c}\\,Re_c \\ge Re_{k,crit}

    com :math:`u_k` a velocidade na altura ``k`` dentro da camada limite
    laminar (Pohlhausen, a partir de :math:`U_e` e :math:`\\delta^*` do XFOIL).

    Returns:
        ``(xtr_extradorso, xtr_intradorso, detalhe)``; 1.0 = a rugosidade não
        dispara a transição antes do bordo de fuga.
    """
    out = []
    detail = {}
    for name, surf in zip(("top", "bottom"), _surfaces_from_dump(bl)):
        x, ue, ds = surf["x"], np.abs(surf["ue"]), surf["dstar"]
        rek = roughness_velocity_ratio(k, ds) * ue * k * reynolds
        hit = np.nonzero((rek >= re_k_crit) & (x > 1e-4))[0]
        xtr = float(max(x[hit[0]], xtr_min)) if hit.size else 1.0
        out.append(min(xtr, 1.0))
        detail[name] = {"x": x, "re_k": rek}
    return out[0], out[1], detail


def make_transition_fn(config: RoughnessConfig, bl, reynolds: float,
                       baseline_xtr: tuple = (1.0, 1.0)):
    """Função ``k -> (xtr_top, xtr_bottom)`` do modelo escolhido.

    Com ``transition_model = critical`` e a camada limite disponível, usa o
    critério de Re_k; senão, o modelo exponencial.
    """
    if config.transition_model == "critical" and bl is not None:
        def fn(k: float):
            if k <= 0 or not config.force_transition:
                return baseline_xtr
            xt, xb, _ = critical_transition(bl, k, reynolds, config.critical_reynolds,
                                            config.xtr_min)
            return min(xt, baseline_xtr[0]), min(xb, baseline_xtr[1])
        fn.model = "critical"
    else:
        def fn(k: float):
            return (transition_position(k, config, baseline_xtr[0]),
                    transition_position(k, config, baseline_xtr[1]))
        fn.model = "empirical"
    return fn

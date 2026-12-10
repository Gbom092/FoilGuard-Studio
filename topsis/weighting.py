r"""Determinação dos pesos dos critérios.

Quatro métodos são oferecidos, todos produzindo vetores normalizados
(:math:`\sum_j w_j = 1`).

1. Pesos de especialista (``expert``)
-------------------------------------

Os valores declarados na configuração, apenas renormalizados. São a opção
padrão porque codificam conhecimento de projeto que nenhum método estatístico
consegue inferir de uma amostra de perfis.

2. Entropia de Shannon (``entropy``)
------------------------------------

Para uma coluna normalizada para somar 1, :math:`p_{ij} = r_{ij}/\sum_k r_{kj}`:

.. math::

    e_j = -\frac{1}{\ln m}\sum_{i=1}^{m} p_{ij}\ln p_{ij}, \qquad
    d_j = 1 - e_j, \qquad w_j = \frac{d_j}{\sum_k d_k}

Critérios em que as alternativas são muito parecidas têm entropia alta e
recebem peso baixo. **Limitação conhecida:** o método mede apenas dispersão, e
não relevância física. Um critério irrelevante mas ruidoso ganharia peso alto.

3. CRITIC (``critic``)
----------------------

.. math::

    C_j = \sigma_j \sum_{k=1}^{n}\bigl(1 - \rho_{jk}\bigr), \qquad
    w_j = \frac{C_j}{\sum_l C_l}

Combina dispersão (:math:`\sigma_j`) com **independência**: critérios muito
correlacionados com os demais carregam informação redundante e são
desvalorizados. Em polares de perfis isso é importante, pois ``CLmax``,
``CLref`` e ``CLmean`` são fortemente correlacionados entre si.

4. Híbrido (``hybrid``) — recomendado
--------------------------------------

.. math::

    w_j = \frac{w_j^{\text{esp}\,\lambda}\; w_j^{\text{est}\,(1-\lambda)}}
               {\sum_k w_k^{\text{esp}\,\lambda}\; w_k^{\text{est}\,(1-\lambda)}}

Média **geométrica** ponderada entre o peso do especialista e o peso
estatístico (CRITIC), com :math:`\lambda` = ``hybrid_expert_share``. A média
geométrica é preferível à aritmética aqui porque preserva a natureza
multiplicativa dos pesos e impede que um critério com peso de especialista
próximo de zero seja "ressuscitado" apenas por ter variância alta — exatamente
a patologia que o enunciado pede para evitar.

Salvaguarda contra dominância
-----------------------------

Independentemente do método, :func:`cap_dominance` limita o peso máximo de
qualquer critério, garantindo que nenhum sozinho decida o ranking.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.config import MetricSpec, TopsisConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

EPS = 1e-12


class WeightingError(ValueError):
    """Erro na determinação dos pesos."""


def normalize_weights(weights: Sequence[float]) -> np.ndarray:
    """Renormaliza um vetor de pesos para somar 1.

    Args:
        weights: Pesos não negativos.

    Returns:
        Vetor normalizado.

    Raises:
        WeightingError: Se houver peso negativo ou soma nula.
    """
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0):
        raise WeightingError("Pesos negativos não são admitidos.")
    total = float(np.sum(w))
    if total < EPS:
        raise WeightingError("A soma dos pesos é nula.")
    return w / total


def expert_weights(specs: Mapping[str, MetricSpec]) -> np.ndarray:
    """Pesos declarados pelo usuário, renormalizados."""
    return normalize_weights([spec.weight for spec in specs.values()])


def entropy_weights(normalized: np.ndarray) -> np.ndarray:
    """Pesos pelo método da entropia de Shannon.

    Args:
        normalized: Matriz normalizada ``(m, n)``. Valores negativos (z-score)
            são deslocados para o domínio positivo antes do cálculo, pois a
            entropia exige :math:`p_{ij} \\ge 0`.

    Returns:
        Vetor de pesos ``(n,)``.
    """
    x = np.asarray(normalized, dtype=float)
    m, n = x.shape
    if m < 2:
        logger.warning("Entropia exige ao menos 2 alternativas; usando pesos iguais.")
        return np.full(n, 1.0 / n)

    shifted = x - np.min(x, axis=0) + EPS
    totals = np.sum(shifted, axis=0)
    p = shifted / np.where(totals < EPS, 1.0, totals)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > EPS, np.log(p), 0.0)
    entropy = -np.sum(p * log_p, axis=0) / np.log(m)
    diversity = 1.0 - entropy
    diversity = np.clip(diversity, 0.0, None)

    if float(np.sum(diversity)) < EPS:
        logger.warning(
            "Todos os critérios têm entropia máxima (alternativas indistinguíveis); "
            "usando pesos iguais."
        )
        return np.full(n, 1.0 / n)
    return normalize_weights(diversity)


def critic_weights(normalized: np.ndarray) -> np.ndarray:
    """Pesos pelo método CRITIC (dispersão × independência).

    Args:
        normalized: Matriz normalizada ``(m, n)``.

    Returns:
        Vetor de pesos ``(n,)``.
    """
    x = np.asarray(normalized, dtype=float)
    m, n = x.shape
    if m < 3:
        logger.warning("CRITIC exige ao menos 3 alternativas; usando pesos iguais.")
        return np.full(n, 1.0 / n)

    sigma = np.std(x, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    if corr.ndim == 0:  # n == 1
        corr = np.ones((1, 1))

    conflict = np.sum(1.0 - corr, axis=1)
    information = sigma * conflict
    information = np.clip(information, 0.0, None)

    if float(np.sum(information)) < EPS:
        logger.warning("CRITIC degenerado (sem dispersão); usando pesos iguais.")
        return np.full(n, 1.0 / n)
    return normalize_weights(information)


def hybrid_weights(
    expert: np.ndarray, statistical: np.ndarray, expert_share: float = 0.6
) -> np.ndarray:
    r"""Combinação geométrica entre pesos de especialista e estatísticos.

    Args:
        expert: Pesos do especialista (normalizados).
        statistical: Pesos estatísticos (normalizados).
        expert_share: :math:`\lambda \in [0, 1]`, participação do especialista.

    Returns:
        Vetor combinado e normalizado.
    """
    lam = float(np.clip(expert_share, 0.0, 1.0))
    e = np.clip(np.asarray(expert, float), EPS, None)
    s = np.clip(np.asarray(statistical, float), EPS, None)
    combined = (e**lam) * (s ** (1.0 - lam))
    return normalize_weights(combined)


def cap_dominance(
    weights: np.ndarray, max_weight: float = 0.45, iterations: int = 50
) -> np.ndarray:
    """Impede que um único critério domine o ranking.

    Aplica um teto ``max_weight`` e redistribui o excedente proporcionalmente
    entre os critérios abaixo do teto, iterando até a convergência.

    Args:
        weights: Pesos normalizados.
        max_weight: Teto por critério. Ignorado se ``1/n > max_weight``.
        iterations: Máximo de iterações de redistribuição.

    Returns:
        Pesos normalizados respeitando o teto.
    """
    w = normalize_weights(weights)
    n = len(w)
    if n == 0 or 1.0 / n >= max_weight:
        return w

    for _ in range(iterations):
        excess_mask = w > max_weight
        if not np.any(excess_mask):
            break
        excess = float(np.sum(w[excess_mask] - max_weight))
        w[excess_mask] = max_weight
        free = ~excess_mask
        free_total = float(np.sum(w[free]))
        if free_total < EPS:
            w[free] = excess / max(1, int(free.sum()))
            break
        w[free] += excess * w[free] / free_total
    else:  # pragma: no cover - convergência é rápida na prática
        logger.debug("cap_dominance não convergiu em %d iterações.", iterations)

    return normalize_weights(w)


def compute_weights(
    normalized: np.ndarray,
    specs: Mapping[str, MetricSpec],
    config: TopsisConfig,
    max_weight: Optional[float] = 0.45,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Calcula o vetor de pesos conforme o método configurado.

    Args:
        normalized: Matriz já normalizada ``(m, n)``.
        specs: Especificações dos critérios (ordem = colunas).
        config: Configuração do TOPSIS.
        max_weight: Teto anti-dominância; ``None`` desativa.

    Returns:
        Tupla ``(pesos, detalhamento)``. O detalhamento contém os componentes
        de cada método, para exibição na GUI e no relatório.
    """
    expert = expert_weights(specs)
    method = config.weighting_method

    detail: Dict[str, object] = {
        "method": method,
        "criteria": list(specs.keys()),
        "expert": expert.tolist(),
    }

    if method == "expert":
        weights = expert
    elif method == "entropy":
        weights = entropy_weights(normalized)
        detail["entropy"] = weights.tolist()
    elif method == "critic":
        weights = critic_weights(normalized)
        detail["critic"] = weights.tolist()
    else:  # hybrid
        statistical = critic_weights(normalized)
        detail["critic"] = statistical.tolist()
        detail["expert_share"] = config.hybrid_expert_share
        weights = hybrid_weights(expert, statistical, config.hybrid_expert_share)

    detail["before_cap"] = weights.tolist()
    if max_weight is not None:
        capped = cap_dominance(weights, max_weight)
        if not np.allclose(capped, weights):
            logger.info(
                "Teto anti-dominância de %.0f%% aplicado aos pesos.", max_weight * 100
            )
        weights = capped
    detail["final"] = weights.tolist()
    return weights, detail


def weights_as_dict(
    weights: Sequence[float], criteria: Sequence[str]
) -> Dict[str, float]:
    """Converte o vetor de pesos em dicionário ``critério -> peso``."""
    return {c: float(w) for c, w in zip(criteria, weights)}

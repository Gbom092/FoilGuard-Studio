r"""Normalização da matriz de decisão.

Este é o passo mais sensível de todo o método: sem normalização adequada, uma
métrica com escala numérica grande (``CL/CD ~ 80``) domina outra com escala
pequena (``CD ~ 0.02``) **apenas por causa das unidades**, e não por relevância
física. Todas as fórmulas abaixo produzem colunas adimensionais e comparáveis.

Seja :math:`X = [x_{ij}]` a matriz ``m × n`` (m alternativas, n critérios).

Normalização vetorial (``vector``) — padrão do TOPSIS clássico
--------------------------------------------------------------

.. math::

    r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^{m} x_{kj}^{2}}}

Preserva as razões entre alternativas e é invariante a mudança de unidade.
Não é invariante à translação: uma coluna com valores todos próximos, mas longe
de zero (ex.: ``alpha_stall ~ 14 a 16``), resulta em valores normalizados muito
próximos entre si, o que reduz a influência efetiva do critério. Esse efeito é
físico e desejado — pouca dispersão significa pouco poder discriminatório — mas
deve ser conhecido pelo usuário.

Normalização linear pelo máximo (``linear_max``)
------------------------------------------------

.. math::

    r_{ij} = \frac{x_{ij}}{\max_k x_{kj}} \quad\text{(benefício)}, \qquad
    r_{ij} = \frac{\min_k x_{kj}}{x_{ij}} \quad\text{(custo)}

Interpretação direta ("fração do melhor"), mas exige valores estritamente
positivos e é sensível a *outliers*.

Normalização min-max (``minmax``)
----------------------------------

.. math::

    r_{ij} = \frac{x_{ij} - \min_k x_{kj}}{\max_k x_{kj} - \min_k x_{kj}}

Mapeia toda coluna para :math:`[0, 1]`, equalizando o poder discriminatório dos
critérios. É a opção mais robusta quando as métricas têm escalas muito
diferentes, mas **destrói a informação de dispersão relativa**: um critério em
que todos os perfis são praticamente iguais passa a ter a mesma amplitude de um
critério muito discriminante. Use com pesos de especialista, não com entropia.

Padronização z-score (``zscore``)
----------------------------------

.. math::

    r_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}

Centra e escala pela dispersão. Produz valores negativos, o que é
matematicamente aceitável no TOPSIS (as distâncias continuam bem definidas),
e é a melhor escolha quando as distribuições são aproximadamente simétricas.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Guarda numérica contra divisão por zero.
EPS = 1e-12

VALID_METHODS = ("vector", "linear_max", "minmax", "zscore")


class NormalizationError(ValueError):
    """Método inválido ou coluna degenerada."""


def normalize(
    matrix: np.ndarray,
    directions: Sequence[str],
    method: str = "vector",
) -> np.ndarray:
    """Normaliza a matriz de decisão.

    Args:
        matrix: Matriz ``(m, n)`` de valores efetivos.
        directions: ``"benefit"`` ou ``"cost"`` por coluna. Usado apenas por
            ``linear_max``; os demais métodos são independentes da direção
            (a direção entra na escolha das soluções ideal e anti-ideal).
        method: Um de :data:`VALID_METHODS`.

    Returns:
        Matriz normalizada ``(m, n)``.

    Raises:
        NormalizationError: Método desconhecido ou dados inconsistentes.
    """
    if method not in VALID_METHODS:
        raise NormalizationError(
            f"Método de normalização '{method}' inválido. Use um de {VALID_METHODS}."
        )
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.size == 0:
        raise NormalizationError("Matriz de decisão vazia ou com dimensão incorreta.")
    if not np.all(np.isfinite(x)):
        raise NormalizationError("Matriz de decisão contém valores não finitos.")
    if len(directions) != x.shape[1]:
        raise NormalizationError("Número de direções difere do número de colunas.")

    if method == "vector":
        return _vector(x)
    if method == "linear_max":
        return _linear_max(x, directions)
    if method == "minmax":
        return _minmax(x)
    return _zscore(x)


def _vector(x: np.ndarray) -> np.ndarray:
    """Normalização euclidiana por coluna."""
    norms = np.sqrt(np.sum(x**2, axis=0))
    degenerate = norms < EPS
    if np.any(degenerate):
        logger.warning(
            "Normalização vetorial: %d coluna(s) com norma nula; mantidas em zero.",
            int(degenerate.sum()),
        )
        norms = np.where(degenerate, 1.0, norms)
    return x / norms


def _linear_max(x: np.ndarray, directions: Sequence[str]) -> np.ndarray:
    """Normalização linear pelo melhor valor de cada coluna."""
    out = np.zeros_like(x)
    for j, direction in enumerate(directions):
        column = x[:, j]
        if direction == "benefit":
            best = float(np.max(column))
            out[:, j] = column / best if abs(best) > EPS else 0.0
        else:
            best = float(np.min(column))
            safe = np.where(np.abs(column) > EPS, column, EPS)
            out[:, j] = best / safe if abs(best) > EPS else 0.0
    if np.any(x <= 0.0):
        logger.warning(
            "Normalização 'linear_max' aplicada a coluna com valores não positivos: "
            "o resultado pode ser não monótono. Considere 'minmax' ou 'zscore'."
        )
    return out


def _minmax(x: np.ndarray) -> np.ndarray:
    """Normalização min-max por coluna."""
    lo = np.min(x, axis=0)
    hi = np.max(x, axis=0)
    span = hi - lo
    degenerate = span < EPS
    if np.any(degenerate):
        names = np.where(degenerate)[0].tolist()
        logger.warning(
            "Normalização min-max: coluna(s) %s são constantes; fixadas em 0.5 "
            "(critério sem poder discriminatório).",
            names,
        )
    safe = np.where(degenerate, 1.0, span)
    out = (x - lo) / safe
    out[:, degenerate] = 0.5
    return out


def _zscore(x: np.ndarray) -> np.ndarray:
    """Padronização z-score por coluna."""
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0, ddof=0)
    degenerate = sigma < EPS
    if np.any(degenerate):
        logger.warning(
            "Z-score: %d coluna(s) com desvio nulo; fixadas em 0.",
            int(degenerate.sum()),
        )
    safe = np.where(degenerate, 1.0, sigma)
    out = (x - mu) / safe
    out[:, degenerate] = 0.0
    return out


def scale_diagnostics(
    matrix: np.ndarray, criteria: Sequence[str]
) -> List[dict]:
    """Diagnóstico de escala e dispersão por critério.

    Ajuda o usuário a perceber quando um critério tem pouca (ou demasiada)
    influência efetiva sobre o ranking. O ``discriminative_power`` é o
    coeficiente de variação normalizado — quanto maior, mais o critério separa
    as alternativas.

    Args:
        matrix: Matriz ``(m, n)`` de valores efetivos.
        criteria: Nomes dos critérios.

    Returns:
        Lista de dicionários, um por critério.
    """
    x = np.asarray(matrix, dtype=float)
    report = []
    for j, name in enumerate(criteria):
        column = x[:, j]
        mean = float(np.mean(column))
        std = float(np.std(column))
        span = float(np.max(column) - np.min(column))
        cv = std / abs(mean) if abs(mean) > EPS else float("inf")
        report.append(
            {
                "criterion": name,
                "min": float(np.min(column)),
                "max": float(np.max(column)),
                "mean": mean,
                "std": std,
                "range": span,
                "coefficient_of_variation": cv,
                "discriminative_power": (
                    float(std / (span + EPS)) if span > EPS else 0.0
                ),
            }
        )
    return report

r"""Implementação compacta do NSGA-II para otimização multiobjetivo.

*Non-dominated Sorting Genetic Algorithm II* (Deb et al., 2002). Usado quando o
usuário declara mais de um objetivo e quer ver a **fronteira de Pareto** em vez
de uma única solução escalarizada.

Quando preferir NSGA-II à evolução diferencial escalarizada:

* quando os objetivos são genuinamente conflitantes (``CLmax`` × ``CDref``) e o
  usuário não sabe de antemão qual troca aceitar;
* quando se deseja ver o custo marginal de cada ganho.

Quando preferir a evolução diferencial:

* quando os pesos relativos já são conhecidos pelo projeto (caso típico do
  AeroDesign, em que a pontuação da competição define a troca);
* quando o orçamento de avaliações do XFOIL é apertado — a DE escalarizada
  converge com bem menos avaliações do que uma fronteira completa.

Operadores implementados: **SBX** (*simulated binary crossover*) e **mutação
polinomial**, os operadores canônicos do NSGA-II para variáveis reais.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class ParetoSolution:
    """Um ponto da fronteira de Pareto.

    Attributes:
        x: Vetor de projeto.
        objectives: Valores dos objetivos (todos a minimizar).
        rank: Frente de não dominância (0 = fronteira ótima).
        crowding: Distância de aglomeração.
    """

    x: np.ndarray
    objectives: np.ndarray
    rank: int = 0
    crowding: float = 0.0


def fast_non_dominated_sort(objectives: np.ndarray) -> List[np.ndarray]:
    """Ordenação rápida por não dominância.

    Args:
        objectives: Matriz ``(N, k)``, todos os objetivos a **minimizar**.

    Returns:
        Lista de frentes; cada frente é um array de índices.
    """
    n = len(objectives)
    domination_count = np.zeros(n, dtype=int)
    dominated: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if _dominates(objectives[i], objectives[j]):
                dominated[i].append(j)
                domination_count[j] += 1
            elif _dominates(objectives[j], objectives[i]):
                dominated[j].append(i)
                domination_count[i] += 1

    current = [i for i in range(n) if domination_count[i] == 0]
    fronts[0] = current
    while current:
        nxt: List[int] = []
        for i in current:
            for j in dominated[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    nxt.append(j)
        if nxt:
            fronts.append(nxt)
        current = nxt

    return [np.array(f, dtype=int) for f in fronts if len(f)]


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """``True`` se ``a`` domina ``b`` (minimização)."""
    return bool(np.all(a <= b) and np.any(a < b))


def crowding_distance(objectives: np.ndarray) -> np.ndarray:
    """Distância de aglomeração de uma frente.

    Args:
        objectives: Matriz ``(N, k)`` dos indivíduos da frente.

    Returns:
        Vetor ``(N,)``; extremos recebem ``inf`` para serem sempre preservados.
    """
    n, k = objectives.shape
    distance = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)

    for j in range(k):
        order = np.argsort(objectives[:, j])
        values = objectives[order, j]
        span = values[-1] - values[0]
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        if span < 1e-12:
            continue
        distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def _sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    bounds: np.ndarray,
    eta: float,
    rng: np.random.Generator,
    probability: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cruzamento binário simulado (SBX)."""
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > probability:
        return c1, c2
    for i in range(len(p1)):
        if rng.random() > 0.5 or abs(p1[i] - p2[i]) < 1e-14:
            continue
        u = rng.random()
        beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
        c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
        c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
    return (
        np.clip(c1, bounds[:, 0], bounds[:, 1]),
        np.clip(c2, bounds[:, 0], bounds[:, 1]),
    )


def _polynomial_mutation(
    x: np.ndarray,
    bounds: np.ndarray,
    eta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação polinomial com probabilidade ``1/n`` por gene."""
    out = x.copy()
    probability = 1.0 / len(x)
    for i in range(len(x)):
        if rng.random() > probability:
            continue
        lo, hi = bounds[i]
        span = hi - lo
        if span < 1e-14:
            continue
        u = rng.random()
        delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
        out[i] = np.clip(out[i] + delta * span, lo, hi)
    return out


def nsga2(
    evaluate: Callable[[np.ndarray], Sequence[float]],
    bounds: Sequence[Tuple[float, float]],
    population_size: int = 24,
    generations: int = 40,
    eta_crossover: float = 15.0,
    eta_mutation: float = 20.0,
    seed_individuals: Optional[Sequence[np.ndarray]] = None,
    random_seed: int = 42,
    callback: Optional[Callable[[int, List[ParetoSolution]], bool]] = None,
) -> List[ParetoSolution]:
    """Executa o NSGA-II.

    Args:
        evaluate: Função ``x -> [f1, f2, ...]``, todos a **minimizar**.
        bounds: Limites por variável.
        population_size: Tamanho da população (arredondado para par).
        generations: Número de gerações.
        eta_crossover: Índice de distribuição do SBX.
        eta_mutation: Índice de distribuição da mutação.
        seed_individuals: Indivíduos injetados na população inicial.
        random_seed: Semente do gerador.
        callback: ``(geração, fronteira) -> parar?``.

    Returns:
        Fronteira de Pareto final, ordenada por aglomeração decrescente.
    """
    rng = np.random.default_rng(random_seed)
    b = np.asarray(bounds, dtype=float)
    n_var = len(b)
    pop_size = max(4, population_size + population_size % 2)

    population = rng.uniform(b[:, 0], b[:, 1], size=(pop_size, n_var))
    if seed_individuals:
        for i, seed in enumerate(seed_individuals[:pop_size]):
            population[i] = np.clip(np.asarray(seed, float), b[:, 0], b[:, 1])

    objectives = np.array([evaluate(x) for x in population], dtype=float)

    for generation in range(generations):
        # --- seleção por torneio binário usando rank + crowding ------------ #
        fronts = fast_non_dominated_sort(objectives)
        ranks = np.zeros(pop_size, dtype=int)
        crowding = np.zeros(pop_size)
        for r, front in enumerate(fronts):
            ranks[front] = r
            crowding[front] = crowding_distance(objectives[front])

        parents = np.empty_like(population)
        for i in range(pop_size):
            a, c = rng.integers(0, pop_size, size=2)
            if (ranks[a], -crowding[a]) <= (ranks[c], -crowding[c]):
                parents[i] = population[a]
            else:
                parents[i] = population[c]

        # --- reprodução ---------------------------------------------------- #
        offspring = np.empty_like(population)
        for i in range(0, pop_size, 2):
            c1, c2 = _sbx_crossover(parents[i], parents[i + 1], b, eta_crossover, rng)
            offspring[i] = _polynomial_mutation(c1, b, eta_mutation, rng)
            offspring[i + 1] = _polynomial_mutation(c2, b, eta_mutation, rng)

        offspring_objectives = np.array([evaluate(x) for x in offspring], dtype=float)

        # --- elitismo (mu + lambda) ---------------------------------------- #
        merged = np.vstack([population, offspring])
        merged_objectives = np.vstack([objectives, offspring_objectives])
        merged_fronts = fast_non_dominated_sort(merged_objectives)

        selected: List[int] = []
        for front in merged_fronts:
            if len(selected) + len(front) <= pop_size:
                selected.extend(front.tolist())
                continue
            distances = crowding_distance(merged_objectives[front])
            order = np.argsort(-distances)
            remaining = pop_size - len(selected)
            selected.extend(front[order[:remaining]].tolist())
            break

        population = merged[selected]
        objectives = merged_objectives[selected]

        if callback is not None:
            front = _build_front(population, objectives)
            if callback(generation + 1, front):
                logger.info("NSGA-II interrompido na geração %d.", generation + 1)
                break

    return _build_front(population, objectives)


def _build_front(population: np.ndarray, objectives: np.ndarray) -> List[ParetoSolution]:
    """Constrói a lista de soluções da primeira frente."""
    fronts = fast_non_dominated_sort(objectives)
    best = fronts[0]
    distances = crowding_distance(objectives[best])
    solutions = [
        ParetoSolution(
            x=population[i].copy(),
            objectives=objectives[i].copy(),
            rank=0,
            crowding=float(d),
        )
        for i, d in zip(best, distances)
    ]
    solutions.sort(key=lambda s: -s.crowding)
    return solutions

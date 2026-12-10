r"""Análise de sensibilidade e estabilidade do ranking frente aos pesos.

Um ranking TOPSIS só é útil para decisão de projeto se for **estável**: se uma
mudança de 5 % em um peso troca o vencedor, a escolha foi determinada pelo
arbítrio do analista, não pela aerodinâmica. Este módulo quantifica isso.

Geração das combinações de pesos
--------------------------------

``grid`` (padrão)
    Varredura sistemática: para cada critério :math:`j` e cada valor
    :math:`w \in \{w_{\min}, w_{\min}+\Delta, \dots, w_{\max}\}`, fixa-se
    :math:`w_j = w` e **renormalizam-se proporcionalmente** os demais pesos,

    .. math::
        w_k' = (1 - w)\,\frac{w_k}{\sum_{l \neq j} w_l}, \quad k \neq j

    o que preserva as proporções relativas entre os critérios não perturbados e
    garante :math:`\sum_k w_k' = 1`. É determinístico e interpretável: cada
    amostra responde "e se este critério valesse tanto?".

``dirichlet``
    Amostragem aleatória no simplex a partir de uma Dirichlet centrada no vetor
    de pesos nominal, :math:`w \sim \mathrm{Dir}(\alpha \, w^{0})`. Cobre o
    espaço de forma mais uniforme e é preferível quando há muitos critérios,
    onde a varredura um-a-um explora pouco do simplex.

Métricas de robustez
--------------------

Para cada perfil :math:`i`, sobre as :math:`N` amostras de peso:

* :math:`f_1^{(i)}, f_3^{(i)}, f_5^{(i)}` — frequência de aparição no Top 1,
  Top 3 e Top 5;
* :math:`\bar{p}_i` e :math:`\sigma_{p_i}` — posição média e desvio-padrão;
* **Ranking Robustness Score**

  .. math::
      \mathrm{RRS}_i = \frac{1}{2}\,f_3^{(i)}
                     + \frac{1}{4}\left(1 - \frac{\bar{p}_i - 1}{m - 1}\right)
                     + \frac{1}{4}\left(1 - \frac{\sigma_{p_i}}{\sigma_{\max}}\right)

  com :math:`\sigma_{\max} = (m-1)/2` (desvio máximo possível). O índice pesa
  presença no topo, posição média e constância, e vale 1 para um perfil que é
  sempre o primeiro colocado.

Estabilidade global do ranking
------------------------------

Concordância média de Kendall-:math:`\tau` entre o ranking nominal e os
rankings perturbados. Valores acima de ~0,85 indicam decisão robusta.
"""

from __future__ import annotations

import math
import time

import itertools
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau as scipy_kendalltau

from core.config import TopsisConfig, WeightSensitivityConfig
from core.logging_setup import get_logger
from topsis.metrics import DecisionMatrix
from topsis.topsis import TopsisResult, run_topsis, scores_only
from topsis.weighting import normalize_weights

logger = get_logger(__name__)

EPS = 1e-12


@dataclass
class SensitivityResult:
    """Resultado da análise de sensibilidade dos pesos.

    Attributes:
        alternatives: Nomes dos perfis.
        criteria: Nomes dos critérios.
        weight_samples: Matriz ``(N, n)`` com os vetores de peso testados.
        rank_matrix: Matriz ``(N, m)`` com a posição de cada perfil por amostra.
        statistics: Estatísticas por perfil (ver :meth:`table`).
        kendall_tau_mean: Concordância média com o ranking nominal.
        nominal_weights: Vetor de pesos nominal.
        nominal_ranking: Ranking nominal (nomes ordenados).
    """

    alternatives: List[str]
    criteria: List[str]
    weight_samples: np.ndarray
    rank_matrix: np.ndarray
    statistics: Dict[str, Dict[str, float]]
    kendall_tau_mean: float
    nominal_weights: np.ndarray
    nominal_ranking: List[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        """Número de combinações de pesos avaliadas."""
        return int(self.rank_matrix.shape[0])

    def table(self) -> List[Dict[str, object]]:
        """Tabela de robustez, ordenada pelo *Ranking Robustness Score*."""
        rows = [
            {"profile": name, **{k: float(v) for k, v in stats.items()}}
            for name, stats in self.statistics.items()
        ]
        rows.sort(key=lambda r: -float(r["robustness_score"]))
        for position, row in enumerate(rows, start=1):
            row["robustness_rank"] = position
        return rows

    def summary_text(self, top: int = 5) -> str:
        """Resumo textual no formato pedido no enunciado."""
        lines = [
            f"Análise de sensibilidade dos pesos — {self.n_samples} combinações",
            f"Concordância média de Kendall-tau com o ranking nominal: "
            f"{self.kendall_tau_mean:.3f}",
            "",
        ]
        for row in self.table()[:top]:
            lines += [
                f"{row['profile']}",
                f"  Top 1 = {row['top1_frequency'] * 100:.0f}%",
                f"  Top 3 = {row['top3_frequency'] * 100:.0f}%",
                f"  Top 5 = {row['top5_frequency'] * 100:.0f}%",
                f"  Posição média = {row['mean_rank']:.2f} "
                f"(desvio {row['std_rank']:.2f})",
                f"  Ranking Robustness Score = {row['robustness_score']:.3f}",
                "",
            ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Geração de combinações de pesos
# --------------------------------------------------------------------------- #


def generate_weight_grid(
    base_weights: Sequence[float],
    config: WeightSensitivityConfig,
) -> np.ndarray:
    """Varredura sistemática: um critério por vez, demais renormalizados.

    Args:
        base_weights: Vetor de pesos nominal.
        config: Faixa e passo da varredura.

    Returns:
        Matriz ``(N, n)`` de vetores de peso, incluindo o nominal na primeira
        linha e sem duplicatas.
    """
    base = normalize_weights(base_weights)
    n = len(base)
    samples: List[np.ndarray] = [base.copy()]

    n_steps = int(round((config.weight_max - config.weight_min) / config.weight_step))
    values = [
        config.weight_min + k * config.weight_step for k in range(max(0, n_steps) + 1)
    ]
    values = [v for v in values if 0.0 < v < 1.0]

    for j in range(n):
        others = np.delete(np.arange(n), j)
        rest_total = float(np.sum(base[others]))
        for value in values:
            w = np.empty(n)
            w[j] = value
            if rest_total < EPS:
                w[others] = (1.0 - value) / max(1, len(others))
            else:
                w[others] = (1.0 - value) * base[others] / rest_total
            samples.append(w)

    array = np.array(samples)
    # Remove duplicatas com tolerância numérica.
    _, unique = np.unique(np.round(array, 8), axis=0, return_index=True)
    return array[np.sort(unique)]


def generate_weight_dirichlet(
    base_weights: Sequence[float],
    config: WeightSensitivityConfig,
) -> np.ndarray:
    """Amostragem Dirichlet centrada no vetor nominal.

    A concentração é derivada da faixa configurada: quanto mais estreita a
    janela ``[weight_min, weight_max]``, maior a concentração (menor dispersão).

    Args:
        base_weights: Vetor nominal.
        config: Parâmetros de amostragem.

    Returns:
        Matriz ``(N, n)`` com o vetor nominal na primeira linha.
    """
    base = normalize_weights(base_weights)
    rng = np.random.default_rng(config.random_seed)
    spread = max(config.weight_max - config.weight_min, 1e-3)
    concentration = float(np.clip(1.0 / spread, 2.0, 200.0))
    alpha = np.clip(base * concentration * len(base), 0.05, None)
    samples = rng.dirichlet(alpha, size=max(1, config.n_samples - 1))
    return np.vstack([base, samples])


def generate_weight_samples(
    base_weights: Sequence[float], config: WeightSensitivityConfig
) -> np.ndarray:
    """Despacha para o gerador configurado."""
    if config.mode == "dirichlet":
        return generate_weight_dirichlet(base_weights, config)
    return generate_weight_grid(base_weights, config)


# --------------------------------------------------------------------------- #
# Concordância de rankings
# --------------------------------------------------------------------------- #


def kendall_tau(rank_a: np.ndarray, rank_b: np.ndarray) -> float:
    r"""Coeficiente :math:`\tau` de Kendall entre dois vetores de posição.

    .. math:: \tau = \frac{C - D}{\binom{m}{2}}

    onde :math:`C` e :math:`D` são os pares concordantes e discordantes.

    A contagem é feita em :math:`O(m \log m)` por ordenação, e não pela
    comparação de todos os pares. A diferença não é de estilo: com 585
    alternativas, a versão quadrática levava 50 ms por chamada, e a otimização
    de pesos faz dezenas de milhares delas — horas de espera por uma conta que
    leva minutos.

    Args:
        rank_a: Posições no ranking A.
        rank_b: Posições no ranking B.

    Returns:
        Valor em ``[-1, 1]``; 1 = rankings idênticos.
    """
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)
    m = a.size
    if m < 2 or b.size != m:
        return 1.0
    if np.all(a == a[0]) or np.all(b == b[0]):
        # Sem variação não há pares a comparar; tratar como idênticos evita
        # propagar ``nan`` para a função objetivo.
        return 1.0

    tau = float(scipy_kendalltau(a, b).statistic)
    return 0.0 if not math.isfinite(tau) else tau


def analyze_weight_sensitivity(
    matrix: DecisionMatrix,
    topsis_config: TopsisConfig,
    nominal_result: TopsisResult,
    sensitivity_config: Optional[WeightSensitivityConfig] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> SensitivityResult:
    """Executa a análise de sensibilidade do ranking aos pesos.

    Args:
        matrix: Matriz de decisão.
        topsis_config: Configuração do TOPSIS (normalização, distância).
        nominal_result: Resultado com os pesos nominais.
        sensitivity_config: Parâmetros da varredura; usa os de
            ``topsis_config.weight_sensitivity`` se omitido.
        progress: Callback ``(concluídas, total)``.

    Returns:
        :class:`SensitivityResult`.
    """
    cfg = sensitivity_config or topsis_config.weight_sensitivity
    samples = generate_weight_samples(nominal_result.weights, cfg)
    m = len(matrix.alternatives)
    n_samples = len(samples)

    logger.info(
        "Sensibilidade dos pesos: %d combinações (modo '%s') sobre %d perfis.",
        n_samples, cfg.mode, m,
    )

    rank_matrix = np.empty((n_samples, m), dtype=int)
    for k, weights in enumerate(samples):
        scores = scores_only(matrix, topsis_config, weights)
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(m, dtype=int)
        ranks[order] = np.arange(1, m + 1)
        rank_matrix[k] = ranks
        if progress and (k % 50 == 0 or k == n_samples - 1):
            progress(k + 1, n_samples)

    nominal_ranks = nominal_result.ranks
    taus = np.array([kendall_tau(nominal_ranks, rank_matrix[k]) for k in range(n_samples)])

    statistics: Dict[str, Dict[str, float]] = {}
    sigma_max = max((m - 1) / 2.0, EPS)
    for i, name in enumerate(matrix.alternatives):
        positions = rank_matrix[:, i]
        top1 = float(np.mean(positions <= 1))
        top3 = float(np.mean(positions <= 3))
        top5 = float(np.mean(positions <= 5))
        mean_rank = float(np.mean(positions))
        std_rank = float(np.std(positions))
        position_quality = 1.0 - (mean_rank - 1.0) / max(m - 1, 1)
        stability = 1.0 - min(std_rank / sigma_max, 1.0)
        statistics[name] = {
            "top1_frequency": top1,
            "top3_frequency": top3,
            "top5_frequency": top5,
            "mean_rank": mean_rank,
            "std_rank": std_rank,
            "best_rank": float(np.min(positions)),
            "worst_rank": float(np.max(positions)),
            "nominal_rank": float(nominal_ranks[i]),
            "robustness_score": float(
                0.50 * top3 + 0.25 * position_quality + 0.25 * stability
            ),
        }

    result = SensitivityResult(
        alternatives=list(matrix.alternatives),
        criteria=list(matrix.criteria),
        weight_samples=samples,
        rank_matrix=rank_matrix,
        statistics=statistics,
        kendall_tau_mean=float(np.mean(taus)),
        nominal_weights=nominal_result.weights.copy(),
        nominal_ranking=[r["profile"] for r in nominal_result.ranking()],  # type: ignore[misc]
    )
    logger.info(
        "Estabilidade do ranking: Kendall-tau médio = %.3f.", result.kendall_tau_mean
    )
    return result


# --------------------------------------------------------------------------- #
# Otimização dos pesos
# --------------------------------------------------------------------------- #


def optimize_weights(
    matrix: DecisionMatrix,
    topsis_config: TopsisConfig,
    base_weights: Sequence[float],
    perturbation: float = 0.15,
    n_perturbations: int = 60,
    entropy_weight: float = 0.35,
    prior_weight: float = 0.25,
    random_seed: int = 7,
    max_iterations: int = 60,
    max_seconds: float = 300.0,
    progress: Optional[Callable[[int, int, str, str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    r"""Busca um vetor de pesos que produza um ranking robusto.

    Algoritmo (explicitado conforme exigido)
    ----------------------------------------

    Minimiza-se, por **evolução diferencial** (SciPy, estratégia
    ``best1bin``), o funcional

    .. math::

        J(w) = -\;\mathbb{E}_{\tilde{w}\sim\mathcal{P}(w)}
                 \bigl[\tau(\mathrm{rank}(w), \mathrm{rank}(\tilde{w}))\bigr]
               \;-\; \lambda_H \frac{H(w)}{\ln n}
               \;+\; \lambda_P \, \lVert w - w^{0} \rVert_2

    onde:

    * o primeiro termo premia **estabilidade**: o ranking gerado por :math:`w`
      deve sobreviver a perturbações aleatórias :math:`\tilde{w}` de amplitude
      ``perturbation`` (distribuição Dirichlet centrada em :math:`w`);
    * :math:`H(w) = -\sum_j w_j \ln w_j` é a entropia do próprio vetor de
      pesos. Maximizá-la **impede a concentração em uma única métrica** — que é
      precisamente o comportamento indesejado descrito no enunciado;
    * o último termo ancora a solução ao vetor do especialista :math:`w^{0}`,
      evitando que a busca produza pesos estatisticamente estáveis mas
      aerodinamicamente sem sentido.

    A evolução diferencial foi escolhida porque o funcional é **não suave**
    (rankings são funções degrau dos pesos) e portanto inacessível a métodos
    baseados em gradiente. A parametrização é feita em coordenadas irrestritas
    :math:`z \in \mathbb{R}^n` mapeadas ao simplex por *softmax*, o que elimina
    a restrição :math:`\sum w_j = 1` do problema.

    Args:
        matrix: Matriz de decisão.
        topsis_config: Configuração do TOPSIS.
        base_weights: Vetor do especialista, usado como âncora e semente.
        perturbation: Amplitude relativa das perturbações de teste.
        n_perturbations: Número de perturbações por avaliação.
        entropy_weight: :math:`\lambda_H`.
        prior_weight: :math:`\lambda_P`.
        random_seed: Semente (garante reprodutibilidade).
        max_iterations: Gerações da evolução diferencial.
        max_seconds: Orçamento de tempo. Esgotado, devolve o melhor vetor
            encontrado até ali. O custo por avaliação cresce com o número de
            alternativas, então um lote grande pode levar horas para completar
            todas as gerações — e o ganho das últimas costuma ser marginal.
        progress: Callback ``(geração, total, rótulo, detalhe)``.
        cancelled: Consultado a cada geração; interrompe a busca.

    Returns:
        Tupla ``(pesos_otimizados, diagnóstico)``.
    """
    from scipy.optimize import differential_evolution

    base = normalize_weights(base_weights)
    n = len(base)
    if n < 2:
        return base, {"objective": 0.0, "note": "menos de 2 critérios"}

    m = len(matrix.alternatives)
    rng = np.random.default_rng(random_seed)
    concentration = float(np.clip(1.0 / max(perturbation, 1e-3), 2.0, 200.0))

    def to_simplex(z: np.ndarray) -> np.ndarray:
        """Softmax numericamente estável."""
        e = np.exp(np.asarray(z, float) - np.max(z))
        return e / np.sum(e)

    def ranks_from(weights: np.ndarray) -> np.ndarray:
        scores = scores_only(matrix, topsis_config, weights)
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(m, dtype=int)
        ranks[order] = np.arange(1, m + 1)
        return ranks

    def objective(z: np.ndarray) -> float:
        w = to_simplex(z)
        reference = ranks_from(w)
        alpha = np.clip(w * concentration * n, 0.05, None)
        perturbed = rng.dirichlet(alpha, size=n_perturbations)
        taus = np.array([kendall_tau(reference, ranks_from(p)) for p in perturbed])
        stability = float(np.mean(taus))
        entropy = float(-np.sum(w * np.log(np.clip(w, 1e-12, None))) / np.log(n))
        anchor = float(np.linalg.norm(w - base))
        return -stability - entropy_weight * entropy + prior_weight * anchor

    # Semente: o logit dos pesos do especialista.
    seed_z = np.log(np.clip(base, 1e-6, None))
    seed_z -= np.mean(seed_z)

    logger.info(
        "Otimizando pesos por evolução diferencial (%d critérios, %d gerações).",
        n, max_iterations,
    )
    started = time.perf_counter()
    state = {"generation": 0, "stopped": ""}

    def watch(intermediate, convergence=None) -> bool:
        """Acompanha a busca e decide se ela deve parar antes do fim."""
        state["generation"] += 1
        elapsed = time.perf_counter() - started

        if progress is not None:
            progress(
                state["generation"], max_iterations, "otimizando pesos",
                f"{elapsed:.0f}s de {max_seconds:.0f}s",
            )
        if cancelled is not None and cancelled():
            state["stopped"] = "cancelado pelo usuário"
            return True
        if elapsed >= max_seconds:
            state["stopped"] = (
                f"orçamento de {max_seconds:.0f}s esgotado na geração "
                f"{state['generation']}"
            )
            logger.warning(
                "Otimização de pesos interrompida: %s. O melhor vetor "
                "encontrado até aqui foi mantido.", state["stopped"],
            )
            return True
        return False

    outcome = differential_evolution(
        objective,
        bounds=[(-4.0, 4.0)] * n,
        strategy="best1bin",
        maxiter=max_iterations,
        popsize=10,
        tol=1e-3,
        seed=random_seed,
        polish=False,
        init="sobol",
        x0=seed_z,
        callback=watch,
    )

    optimized = to_simplex(outcome.x)
    final_ranks = ranks_from(optimized)
    alpha = np.clip(optimized * concentration * n, 0.05, None)
    final_taus = np.array(
        [
            kendall_tau(final_ranks, ranks_from(p))
            for p in rng.dirichlet(alpha, size=n_perturbations)
        ]
    )
    diagnostics = {
        "objective": float(outcome.fun),
        "stability_kendall_tau": float(np.mean(final_taus)),
        "weight_entropy_normalized": float(
            -np.sum(optimized * np.log(np.clip(optimized, 1e-12, None))) / np.log(n)
        ),
        "distance_to_expert": float(np.linalg.norm(optimized - base)),
        "max_weight": float(np.max(optimized)),
        "iterations": int(getattr(outcome, "nit", 0)),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "stopped_early": state["stopped"],
        "alternatives": int(m),
    }
    logger.info(
        "Pesos otimizados: estabilidade tau = %.3f, entropia = %.3f, peso máximo = %.3f.",
        diagnostics["stability_kendall_tau"],
        diagnostics["weight_entropy_normalized"],
        diagnostics["max_weight"],
    )
    return optimized, diagnostics

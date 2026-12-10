r"""Implementação transparente do método TOPSIS.

*Technique for Order of Preference by Similarity to Ideal Solution*
(Hwang & Yoon, 1981). Nenhuma etapa é escondida: o objeto
:class:`TopsisResult` guarda **todas** as matrizes intermediárias, de modo que o
usuário possa auditar o cálculo passo a passo.

Formulação
----------

Dada a matriz de decisão :math:`X = [x_{ij}]` (``m`` alternativas, ``n``
critérios), com direção :math:`\delta_j \in \{\text{benefício}, \text{custo}\}`
e pesos :math:`w_j` com :math:`\sum_j w_j = 1`:

**1. Normalização** — ver :mod:`topsis.normalization`:

.. math:: R = [r_{ij}]

**2. Matriz ponderada:**

.. math:: v_{ij} = w_j \, r_{ij}

**3. Solução ideal positiva** :math:`A^{+}` **e negativa** :math:`A^{-}`:

.. math::

    v_j^{+} = \begin{cases}
        \max_i v_{ij} & \text{se } \delta_j = \text{benefício}\\
        \min_i v_{ij} & \text{se } \delta_j = \text{custo}
    \end{cases}
    \qquad
    v_j^{-} = \begin{cases}
        \min_i v_{ij} & \text{benefício}\\
        \max_i v_{ij} & \text{custo}
    \end{cases}

**4. Distâncias de Minkowski de ordem** :math:`p` (padrão :math:`p = 2`,
euclidiana):

.. math::

    S_i^{+} = \Bigl(\sum_j |v_{ij} - v_j^{+}|^{p}\Bigr)^{1/p}, \qquad
    S_i^{-} = \Bigl(\sum_j |v_{ij} - v_j^{-}|^{p}\Bigr)^{1/p}

**5. Coeficiente de proximidade:**

.. math:: C_i = \frac{S_i^{-}}{S_i^{+} + S_i^{-}} \in [0, 1]

A alternativa com maior :math:`C_i` é a preferida. :math:`C_i = 1` significa
coincidência com a solução ideal; :math:`C_i = 0`, com a anti-ideal.

**6. Penalização por violação de limites** (extensão deste software):

.. math:: C_i^{\text{final}} = \pi_i \, C_i

onde :math:`\pi_i \in (0, 1]` é o fator acumulado das violações da alternativa.
Alternativas marcadas como inviáveis recebem :math:`C_i^{\text{final}} = 0` e
são listadas separadamente, **sem** serem excluídas do relatório — o usuário
precisa ver por que foram descartadas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.config import TopsisConfig
from core.logging_setup import get_logger
from topsis.metrics import DecisionMatrix
from topsis.normalization import normalize, scale_diagnostics
from topsis.weighting import compute_weights, normalize_weights, weights_as_dict

logger = get_logger(__name__)

EPS = 1e-12


@dataclass
class TopsisResult:
    """Resultado completo e auditável de uma execução do TOPSIS.

    Attributes:
        alternatives: Nomes na ordem original das linhas.
        criteria: Nomes dos critérios.
        directions: Direção efetiva por critério.
        raw_matrix: (1) Matriz de decisão original.
        effective_matrix: Matriz após transformação de critérios-alvo.
        normalized_matrix: (2) Matriz normalizada.
        weights: (3) Vetor de pesos aplicado.
        weighted_matrix: (4) Matriz ponderada.
        ideal: (5) Solução ideal positiva.
        anti_ideal: (6) Solução ideal negativa.
        distance_ideal: (7) Distâncias à solução ideal.
        distance_anti_ideal: (8) Distâncias à solução anti-ideal.
        closeness: Coeficiente de proximidade bruto.
        scores: (9) Score final, após penalizações.
        ranks: (10) Posição no ranking (1 = melhor).
        feasible: Viabilidade por alternativa.
        penalties: Fator de penalização aplicado.
        violations: Violações por alternativa.
        weight_detail: Detalhamento do cálculo dos pesos.
        diagnostics: Diagnóstico de escala por critério.
    """

    alternatives: List[str]
    criteria: List[str]
    directions: List[str]
    raw_matrix: np.ndarray
    effective_matrix: np.ndarray
    normalized_matrix: np.ndarray
    weights: np.ndarray
    weighted_matrix: np.ndarray
    ideal: np.ndarray
    anti_ideal: np.ndarray
    distance_ideal: np.ndarray
    distance_anti_ideal: np.ndarray
    closeness: np.ndarray
    scores: np.ndarray
    ranks: np.ndarray
    feasible: np.ndarray
    penalties: np.ndarray
    violations: Dict[str, List[str]] = field(default_factory=dict)
    weight_detail: Dict[str, object] = field(default_factory=dict)
    diagnostics: List[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def ranking(self) -> List[Dict[str, object]]:
        """Ranking ordenado do melhor para o pior.

        Returns:
            Lista de dicionários com posição, nome, score, distâncias, o valor
            original de cada critério e o estado de viabilidade.
        """
        order = np.argsort(-self.scores, kind="stable")
        rows: List[Dict[str, object]] = []
        for position, i in enumerate(order, start=1):
            alt = self.alternatives[i]
            row: Dict[str, object] = {
                "rank": position,
                "profile": alt,
                "topsis_score": float(self.scores[i]),
                "closeness": float(self.closeness[i]),
                "distance_ideal": float(self.distance_ideal[i]),
                "distance_anti_ideal": float(self.distance_anti_ideal[i]),
                "feasible": bool(self.feasible[i]),
                "penalty_factor": float(self.penalties[i]),
            }
            for j, crit in enumerate(self.criteria):
                row[crit] = float(self.raw_matrix[i, j])
            if self.violations.get(alt):
                row["violations"] = "; ".join(self.violations[alt])
            rows.append(row)
        return rows

    def top_n(self, n: int = 5, feasible_only: bool = True) -> List[str]:
        """Nomes das ``n`` melhores alternativas.

        Args:
            n: Quantidade desejada.
            feasible_only: Ignora alternativas inviáveis.

        Returns:
            Lista de nomes, do melhor para o pior.
        """
        order = np.argsort(-self.scores, kind="stable")
        names: List[str] = []
        for i in order:
            if feasible_only and not self.feasible[i]:
                continue
            names.append(self.alternatives[i])
            if len(names) >= n:
                break
        return names

    def score_of(self, profile: str) -> float:
        """Score final de um perfil específico."""
        try:
            return float(self.scores[self.alternatives.index(profile)])
        except ValueError:
            return float("nan")

    def rank_of(self, profile: str) -> int:
        """Posição de um perfil no ranking (``-1`` se ausente)."""
        try:
            return int(self.ranks[self.alternatives.index(profile)])
        except ValueError:
            return -1

    def weights_dict(self) -> Dict[str, float]:
        """Pesos como dicionário ``critério -> peso``."""
        return weights_as_dict(self.weights, self.criteria)

    def audit_tables(self) -> Dict[str, object]:
        """Todas as etapas do cálculo, prontas para exibição/serialização.

        Returns:
            Dicionário com as dez etapas exigidas pelo requisito de
            transparência do método.
        """
        return {
            "1_matriz_original": _labelled(self.raw_matrix, self.alternatives, self.criteria),
            "1b_matriz_efetiva": _labelled(
                self.effective_matrix, self.alternatives, self.criteria
            ),
            "2_matriz_normalizada": _labelled(
                self.normalized_matrix, self.alternatives, self.criteria
            ),
            "3_pesos": self.weights_dict(),
            "4_matriz_ponderada": _labelled(
                self.weighted_matrix, self.alternatives, self.criteria
            ),
            "5_solucao_ideal": dict(zip(self.criteria, self.ideal.tolist())),
            "6_solucao_anti_ideal": dict(zip(self.criteria, self.anti_ideal.tolist())),
            "7_distancia_ideal": dict(
                zip(self.alternatives, self.distance_ideal.tolist())
            ),
            "8_distancia_anti_ideal": dict(
                zip(self.alternatives, self.distance_anti_ideal.tolist())
            ),
            "9_score_final": dict(zip(self.alternatives, self.scores.tolist())),
            "10_ranking": dict(zip(self.alternatives, self.ranks.tolist())),
            "direcoes": dict(zip(self.criteria, self.directions)),
            "detalhamento_dos_pesos": self.weight_detail,
            "diagnostico_de_escala": self.diagnostics,
        }


def _labelled(
    matrix: np.ndarray, rows: Sequence[str], cols: Sequence[str]
) -> List[Dict[str, object]]:
    """Converte uma matriz em lista de registros rotulados."""
    out = []
    for i, name in enumerate(rows):
        record: Dict[str, object] = {"profile": name}
        for j, col in enumerate(cols):
            record[col] = float(matrix[i, j])
        out.append(record)
    return out


# --------------------------------------------------------------------------- #
# Núcleo do método
# --------------------------------------------------------------------------- #


def run_topsis(
    matrix: DecisionMatrix,
    config: TopsisConfig,
    weights: Optional[Sequence[float]] = None,
    apply_dominance_cap: bool = True,
) -> TopsisResult:
    """Executa o TOPSIS sobre uma matriz de decisão.

    Args:
        matrix: Matriz de decisão construída por
            :func:`topsis.metrics.build_decision_matrix`.
        config: Configuração (normalização, método de pesos, ordem da distância).
        weights: Pesos explícitos. Se ``None``, são calculados pelo método
            configurado. Usado pela análise de sensibilidade para injetar
            vetores de teste.
        apply_dominance_cap: Aplica o teto anti-dominância aos pesos.

    Returns:
        :class:`TopsisResult` com todas as etapas registradas.

    Raises:
        ValueError: Se a matriz for degenerada (menos de duas alternativas).
    """
    m, n = matrix.effective.shape
    if m < 1:
        raise ValueError("TOPSIS exige ao menos uma alternativa.")
    if m == 1:
        logger.warning(
            "TOPSIS com uma única alternativa: o score é trivialmente 1.0."
        )

    # (2) normalização ----------------------------------------------------- #
    normalized = normalize(matrix.effective, matrix.directions, config.normalization)

    # (3) pesos ------------------------------------------------------------ #
    if weights is None:
        w, weight_detail = compute_weights(
            normalized,
            matrix.specs,
            config,
            max_weight=0.45 if apply_dominance_cap else None,
        )
    else:
        w = normalize_weights(weights)
        weight_detail = {"method": "explicit", "final": w.tolist()}

    if len(w) != n:
        raise ValueError(
            f"Vetor de pesos com {len(w)} elementos para {n} critérios."
        )

    # (4) matriz ponderada -------------------------------------------------- #
    weighted = normalized * w

    # (5)/(6) soluções ideal e anti-ideal ----------------------------------- #
    ideal = np.empty(n)
    anti_ideal = np.empty(n)
    for j, direction in enumerate(matrix.directions):
        column = weighted[:, j]
        if direction == "benefit":
            ideal[j], anti_ideal[j] = float(np.max(column)), float(np.min(column))
        else:
            ideal[j], anti_ideal[j] = float(np.min(column)), float(np.max(column))

    # (7)/(8) distâncias de Minkowski --------------------------------------- #
    p = float(config.distance_p)
    d_plus = np.power(np.sum(np.abs(weighted - ideal) ** p, axis=1), 1.0 / p)
    d_minus = np.power(np.sum(np.abs(weighted - anti_ideal) ** p, axis=1), 1.0 / p)

    # (9) coeficiente de proximidade ---------------------------------------- #
    denominator = d_plus + d_minus
    degenerate = denominator < EPS
    if np.any(degenerate):
        logger.warning(
            "%d alternativa(s) equidistante(s) e degenerada(s); score fixado em 0.5.",
            int(degenerate.sum()),
        )
    closeness = np.where(degenerate, 0.5, d_minus / np.where(degenerate, 1.0, denominator))

    scores = closeness * matrix.penalties
    scores = np.where(matrix.feasible, scores, 0.0)

    # (10) ranking ---------------------------------------------------------- #
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(m, dtype=int)
    ranks[order] = np.arange(1, m + 1)

    result = TopsisResult(
        alternatives=list(matrix.alternatives),
        criteria=list(matrix.criteria),
        directions=list(matrix.directions),
        raw_matrix=matrix.raw,
        effective_matrix=matrix.effective,
        normalized_matrix=normalized,
        weights=w,
        weighted_matrix=weighted,
        ideal=ideal,
        anti_ideal=anti_ideal,
        distance_ideal=d_plus,
        distance_anti_ideal=d_minus,
        closeness=closeness,
        scores=scores,
        ranks=ranks,
        feasible=matrix.feasible,
        penalties=matrix.penalties,
        violations=matrix.violations,
        weight_detail=weight_detail,
        diagnostics=scale_diagnostics(matrix.effective, matrix.criteria),
    )
    logger.info(
        "TOPSIS concluído: %d alternativas, %d critérios, líder = %s (score %.4f).",
        m, n, result.alternatives[int(order[0])], float(scores[order[0]]),
    )
    return result


def criterion_contributions(
    result: "TopsisResult", index: int
) -> Dict[str, float]:
    r"""Fração da vantagem de uma alternativa devida a cada critério.

    O score do TOPSIS é uma razão entre distâncias, e uma razão esconde de onde
    veio o resultado. Esta decomposição abre a distância à solução anti-ideal —
    a parcela que **empurra a alternativa para cima** — critério a critério:

    .. math:: f_j = \frac{(v_{ij} - v_j^{-})^{2}}{\sum_k (v_{ik} - v_k^{-})^{2}}

    Serve para responder à pergunta que o número sozinho não responde: *por que
    este perfil ganhou?* Uma alternativa que deve quase toda a vantagem a um
    único critério não é a melhor no conjunto — é a mais extrema naquele
    critério, o que costuma indicar peso mal distribuído ou critério mal
    formulado.

    Args:
        result: Resultado do TOPSIS.
        index: Linha da alternativa.

    Returns:
        Mapa ``critério -> fração em [0, 1]``.
    """
    weighted = result.weighted_matrix[index]
    gaps = (weighted - result.anti_ideal) ** 2
    total = float(np.sum(gaps))
    if total <= 0:
        return {name: 0.0 for name in result.criteria}
    return {
        name: float(gap / total) for name, gap in zip(result.criteria, gaps)
    }


def dominance_warnings(
    result: "TopsisResult", top: int = 5, threshold: float = 0.60
) -> List[Dict[str, object]]:
    """Alternativas do topo cuja vantagem vem quase toda de um só critério.

    Args:
        result: Resultado do TOPSIS.
        top: Quantas posições do topo examinar.
        threshold: Fração a partir da qual a concentração é reportada.

    Returns:
        Lista de registros com o critério dominante e a fração.
    """
    order = np.argsort(result.ranks)[:top]
    findings: List[Dict[str, object]] = []

    for index in order:
        shares = criterion_contributions(result, int(index))
        if not shares:
            continue
        criterion, share = max(shares.items(), key=lambda item: item[1])
        if share < threshold:
            continue
        findings.append(
            {
                "posicao": int(result.ranks[index]),
                "perfil": result.alternatives[index],
                "criterio_dominante": criterion,
                "fracao": round(float(share), 4),
                "peso_do_criterio": round(
                    float(result.weights[result.criteria.index(criterion)]), 4
                ),
            }
        )
    return findings


def scores_only(
    matrix: DecisionMatrix,
    config: TopsisConfig,
    weights: Sequence[float],
) -> np.ndarray:
    """Versão enxuta usada nos milhares de laços da análise de sensibilidade.

    Reproduz exatamente a matemática de :func:`run_topsis`, mas sem construir o
    objeto de resultado — o que a torna cerca de uma ordem de grandeza mais
    rápida quando chamada milhares de vezes.

    Args:
        matrix: Matriz de decisão.
        config: Configuração.
        weights: Vetor de pesos (será renormalizado).

    Returns:
        Vetor de scores finais ``(m,)``.
    """
    normalized = normalize(matrix.effective, matrix.directions, config.normalization)
    w = normalize_weights(weights)
    weighted = normalized * w

    is_benefit = np.array([d == "benefit" for d in matrix.directions])
    col_max = weighted.max(axis=0)
    col_min = weighted.min(axis=0)
    ideal = np.where(is_benefit, col_max, col_min)
    anti_ideal = np.where(is_benefit, col_min, col_max)

    p = float(config.distance_p)
    d_plus = np.power(np.sum(np.abs(weighted - ideal) ** p, axis=1), 1.0 / p)
    d_minus = np.power(np.sum(np.abs(weighted - anti_ideal) ** p, axis=1), 1.0 / p)
    denominator = d_plus + d_minus
    closeness = np.where(denominator < EPS, 0.5, d_minus / np.where(denominator < EPS, 1.0, denominator))
    return np.where(matrix.feasible, closeness * matrix.penalties, 0.0)

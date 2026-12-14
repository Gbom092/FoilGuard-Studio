"""Montagem da matriz de decisão a partir das métricas dos perfis.

Este módulo faz a ponte entre a camada aerodinâmica (:mod:`xfoil.polar`) e a
camada de decisão (:mod:`topsis.topsis`). Ele é responsável por:

* montar a matriz ``alternativas × critérios``;
* aplicar a transformação de critérios do tipo **alvo** (``target``) em
  critérios de custo equivalentes;
* avaliar a viabilidade das alternativas frente a limites (``min_bound`` /
  ``max_bound``);
* tratar valores ausentes (``nan``) sem contaminar o ranking.

Transformação de critérios-alvo
-------------------------------

Para uma métrica com valor desejado :math:`x^\\star` são oferecidas duas
transformações:

``deviation`` (padrão)
    :math:`d_i = |x_i - x^\\star|`, tratado como **custo**. É monótona,
    numericamente estável e mantém a escala da métrica original.

``inverse``
    :math:`s_i = \\dfrac{1}{|x_i - x^\\star| + \\varepsilon}`, tratado como
    **benefício** — a forma citada no enunciado. É útil quando se deseja
    saturar rapidamente a recompensa perto do alvo, mas tem escala fortemente
    não linear: um único perfil muito próximo do alvo pode dominar a coluna
    após a normalização. Por isso o padrão é ``deviation``.

Ambas produzem a mesma **ordem**; diferem apenas na distribuição das distâncias
dentro da coluna, o que afeta o peso efetivo do critério no TOPSIS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.config import (
    CRITERION_BENEFIT,
    CRITERION_COST,
    CRITERION_MAX_BOUND,
    CRITERION_MIN_BOUND,
    CRITERION_TARGET,
    MetricSpec,
    TopsisConfig,
)
from core.logging_setup import get_logger
from xfoil.polar import METRIC_DESCRIPTIONS, METRIC_NAMES

logger = get_logger(__name__)

#: Epsilon da transformação ``inverse``.
TARGET_EPSILON = 1e-4

#: Direção efetiva de cada tipo de critério após a transformação.
_EFFECTIVE_DIRECTION = {
    CRITERION_BENEFIT: "benefit",
    CRITERION_COST: "cost",
    CRITERION_TARGET: "cost",       # vira desvio absoluto (padrão)
    CRITERION_MIN_BOUND: "benefit",
    CRITERION_MAX_BOUND: "cost",
}


#: Política de ausentes por métrica, sobrepondo a global. A docilidade falta
#: quando o XFOIL não convergiu depois do pico: é falha numérica, não defeito
#: do perfil, e imputar o pior valor puniria o perfil pela limitação do solver.
METRIC_MISSING_POLICY: Dict[str, str] = {"docility": "mean"}


class DecisionMatrixError(ValueError):
    """A matriz de decisão não pôde ser montada."""


@dataclass
class DecisionMatrix:
    """Matriz de decisão pronta para o TOPSIS.

    Attributes:
        alternatives: Nomes das alternativas (perfis), na ordem das linhas.
        criteria: Nomes dos critérios, na ordem das colunas.
        raw: Matriz ``(m, n)`` com os valores originais das métricas.
        effective: Matriz ``(m, n)`` após a transformação de critérios-alvo.
        directions: ``"benefit"`` ou ``"cost"`` por coluna (após transformação).
        specs: Especificação original de cada critério.
        feasible: Vetor booleano ``(m,)`` de viabilidade das alternativas.
        penalties: Fator multiplicativo ``(m,)`` aplicado ao score final.
        violations: Descrição textual das violações por alternativa.
        imputed: Máscara ``(m, n)`` marcando valores que foram imputados.
    """

    alternatives: List[str]
    criteria: List[str]
    raw: np.ndarray
    effective: np.ndarray
    directions: List[str]
    specs: Dict[str, MetricSpec]
    feasible: np.ndarray
    penalties: np.ndarray
    violations: Dict[str, List[str]] = field(default_factory=dict)
    imputed: Optional[np.ndarray] = None
    #: Critérios retirados por excesso de valores ausentes, com o motivo.
    dropped_criteria: Dict[str, str] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        """Dimensões ``(alternativas, critérios)``."""
        return self.raw.shape  # type: ignore[return-value]

    def to_records(self) -> List[Dict[str, object]]:
        """Representação tabular dos valores originais (para CSV/relatório)."""
        records = []
        for i, alt in enumerate(self.alternatives):
            row: Dict[str, object] = {"profile": alt}
            for j, crit in enumerate(self.criteria):
                row[crit] = float(self.raw[i, j])
            row["feasible"] = bool(self.feasible[i])
            row["penalty_factor"] = float(self.penalties[i])
            if self.violations.get(alt):
                row["violations"] = "; ".join(self.violations[alt])
            records.append(row)
        return records


#: Métricas que não saem da polar e são calculadas por outro módulo durante a
#: seleção, só quando habilitadas no TOPSIS.
DERIVED_METRICS: Dict[str, str] = {
    "payload_kg": "Carga útil máxima [kg] na decolagem com a asa e a missão de Missão › Carga útil "
                  "(asa finita, propulsão, pista); a calcular por perfil",
    "robustness": "Robustez construtiva 1/(1+S) sob defeitos simulados (módulo 3); "
                  "roda o XFOIL nos perfis com defeitos",
}


def available_metrics() -> Dict[str, str]:
    """Métricas disponíveis para seleção no TOPSIS.

    Returns:
        Dicionário ``nome -> descrição``.
    """
    out = {name: METRIC_DESCRIPTIONS.get(name, "") for name in METRIC_NAMES}
    out.update(DERIVED_METRICS)
    return out


def _reject_non_lifting(
    metrics_by_profile: Mapping[str, Optional[Mapping[str, float]]],
    alternatives: Sequence[str],
    config: TopsisConfig,
) -> Dict[str, str]:
    """Descarta perfis que não sustentam no intervalo de referência.

    O TOPSIS compara distâncias, não impõe física: um perfil com sustentação
    negativa na faixa de operação continua podendo vencer o ranking por ser
    **extremo em outro critério** — e vence, porque ser o pior de todos em
    sustentação o coloca no anti-ideal daquela coluna, o que não o impede de
    estar no ideal de outra.

    A barreira é opcional e desligada por padrão: numa seleção de empenagem
    invertida, sustentação negativa é o objetivo, não um defeito.

    Args:
        metrics_by_profile: Métricas por perfil.
        alternatives: Perfis considerados.
        config: Configuração do TOPSIS.

    Returns:
        Mapa ``perfil -> motivo`` dos descartados.
    """
    floor = config.min_reference_lift
    if floor is None:
        return {}

    excluded: Dict[str, str] = {}
    for name in alternatives:
        source = metrics_by_profile.get(name) or {}
        value = source.get("CLref", float("nan"))
        if value is not None and np.isfinite(value) and value < floor:
            excluded[name] = (
                f"CLref = {value:.4f} abaixo do piso de {floor:.4f}: o perfil "
                "não sustenta no intervalo de referência"
            )

    if excluded:
        logger.warning(
            "%d perfil(is) descartado(s) por não sustentarem no intervalo de "
            "referência (CLref < %.3f): %s",
            len(excluded), floor,
            ", ".join(list(excluded)[:6]) + ("…" if len(excluded) > 6 else ""),
        )
    return excluded


def build_decision_matrix(
    metrics_by_profile: Mapping[str, Mapping[str, float]],
    config: TopsisConfig,
    target_transform: str = "deviation",
    missing_policy: str = "worst",
) -> DecisionMatrix:
    """Monta a matriz de decisão a partir das métricas calculadas.

    Args:
        metrics_by_profile: ``{perfil: {métrica: valor}}``.
        config: Configuração do TOPSIS (métricas habilitadas e seus critérios).
        target_transform: ``deviation`` ou ``inverse`` (ver docstring do módulo).
        missing_policy: Tratamento de ``nan``:

            * ``worst`` — imputa o pior valor observado na coluna, penalizando
              a alternativa sem removê-la (padrão);
            * ``drop`` — remove a alternativa que tiver qualquer valor ausente;
            * ``mean`` — imputa a média da coluna (neutro).

    Returns:
        :class:`DecisionMatrix`.

    Raises:
        DecisionMatrixError: Se não sobrar nenhuma alternativa ou critério.
    """
    specs = config.enabled_metrics()
    criteria = list(specs.keys())
    if not criteria:
        raise DecisionMatrixError("Nenhum critério habilitado no TOPSIS.")

    alternatives = [
        name for name, m in metrics_by_profile.items() if m is not None
    ]
    if not alternatives:
        raise DecisionMatrixError("Nenhuma alternativa disponível para o TOPSIS.")

    excluded = _reject_non_lifting(metrics_by_profile, alternatives, config)
    if excluded:
        alternatives = [a for a in alternatives if a not in excluded]
        if not alternatives:
            raise DecisionMatrixError(
                "Todos os perfis foram descartados por não gerarem sustentação "
                "no intervalo de referência. Se a intenção é justamente "
                "sustentação negativa, desative 'topsis.min_reference_lift'."
            )

    raw = np.full((len(alternatives), len(criteria)), np.nan, dtype=float)
    for i, alt in enumerate(alternatives):
        source = metrics_by_profile[alt]
        for j, crit in enumerate(criteria):
            value = source.get(crit, float("nan"))
            raw[i, j] = float(value) if value is not None else float("nan")

    # --- critérios com dados demais faltando ----------------------------- #
    dropped_criteria: Dict[str, str] = {}
    limit = getattr(config, "max_missing_fraction", 1.0)
    if limit < 1.0 and raw.size:
        fraction = (~np.isfinite(raw)).mean(axis=0)
        sparse = [j for j, f in enumerate(fraction) if f > limit]
        if sparse and len(sparse) < len(criteria):
            for j in sparse:
                dropped_criteria[criteria[j]] = (
                    f"{fraction[j] * 100:.0f}% dos perfis sem valor "
                    f"(limite {limit * 100:.0f}%)"
                )
            keep_cols = [j for j in range(len(criteria)) if j not in sparse]
            raw = raw[:, keep_cols]
            criteria = [criteria[j] for j in keep_cols]
            specs = {c: specs[c] for c in criteria}
            logger.warning(
                "Critério(s) retirado(s) do TOPSIS por excesso de ausentes: %s. "
                "Os pesos restantes foram renormalizados.",
                "; ".join(f"{k} ({v})" for k, v in dropped_criteria.items()),
            )

    # --- tratamento de ausentes ------------------------------------------ #
    imputed = ~np.isfinite(raw)
    if missing_policy == "drop":
        keep = ~imputed.any(axis=1)
        dropped = [alternatives[i] for i in np.where(~keep)[0]]
        if dropped:
            logger.warning(
                "Removidos do TOPSIS por métricas ausentes: %s", ", ".join(dropped)
            )
        alternatives = [a for a, k in zip(alternatives, keep) if k]
        raw = raw[keep]
        imputed = imputed[keep]
        if not alternatives:
            raise DecisionMatrixError(
                "Todas as alternativas foram removidas por métricas ausentes."
            )
    else:
        raw = _impute(raw, imputed, criteria, specs, missing_policy)

    # --- transformação de critérios-alvo ---------------------------------- #
    effective = raw.copy()
    directions: List[str] = []
    for j, crit in enumerate(criteria):
        spec = specs[crit]
        direction = _EFFECTIVE_DIRECTION[spec.criterion]
        if spec.criterion == CRITERION_TARGET:
            target = float(spec.target if spec.target is not None else 0.0)
            deviation = np.abs(raw[:, j] - target)
            if target_transform == "inverse":
                effective[:, j] = 1.0 / (deviation + TARGET_EPSILON)
                direction = "benefit"
            else:
                effective[:, j] = deviation
                direction = "cost"
        directions.append(direction)

    # --- viabilidade e penalizações --------------------------------------- #
    feasible = np.ones(len(alternatives), dtype=bool)
    penalties = np.ones(len(alternatives), dtype=float)
    violations: Dict[str, List[str]] = {a: [] for a in alternatives}

    for j, crit in enumerate(criteria):
        spec = specs[crit]
        if spec.criterion not in (CRITERION_MIN_BOUND, CRITERION_MAX_BOUND):
            continue
        bound = float(spec.bound if spec.bound is not None else 0.0)
        if spec.criterion == CRITERION_MIN_BOUND:
            violated = raw[:, j] < bound
            text = f"{crit} = {{:.4f}} < limite {bound:.4f}"
        else:
            violated = raw[:, j] > bound
            text = f"{crit} = {{:.4f}} > limite {bound:.4f}"

        for i in np.where(violated)[0]:
            alt = alternatives[i]
            violations[alt].append(text.format(raw[i, j]))
            if spec.violation_policy == "infeasible":
                feasible[i] = False
            else:
                penalties[i] *= spec.penalty_factor

    n_infeasible = int((~feasible).sum())
    if n_infeasible:
        logger.warning(
            "%d perfil(is) marcado(s) como inviável(is) por violação de limite.",
            n_infeasible,
        )

    return DecisionMatrix(
        alternatives=alternatives,
        criteria=criteria,
        raw=raw,
        effective=effective,
        directions=directions,
        specs=dict(specs),
        feasible=feasible,
        penalties=penalties,
        violations={k: v for k, v in violations.items() if v},
        imputed=imputed,
        dropped_criteria=dropped_criteria,
    )


def _impute(
    raw: np.ndarray,
    mask: np.ndarray,
    criteria: Sequence[str],
    specs: Mapping[str, MetricSpec],
    policy: str,
) -> np.ndarray:
    """Preenche valores ausentes segundo a política escolhida."""
    out = raw.copy()
    for j, crit in enumerate(criteria):
        column = out[:, j]
        missing = mask[:, j]
        if not missing.any():
            continue
        finite = column[~missing]
        if finite.size == 0:
            raise DecisionMatrixError(
                f"Critério '{crit}' não tem nenhum valor válido; desabilite-o."
            )
        column_policy = METRIC_MISSING_POLICY.get(crit, policy)
        if column_policy == "mean":
            fill = float(np.mean(finite))
        else:  # worst
            spec = specs[crit]
            direction = _EFFECTIVE_DIRECTION[spec.criterion]
            if spec.criterion == CRITERION_TARGET:
                # Pior = mais distante do alvo.
                target = float(spec.target if spec.target is not None else 0.0)
                fill = float(finite[int(np.argmax(np.abs(finite - target)))])
            elif direction == "benefit":
                fill = float(np.min(finite))
            else:
                fill = float(np.max(finite))
        out[missing, j] = fill
        logger.warning(
            "Critério '%s': %d valor(es) ausente(s) imputado(s) com %.6g (política '%s').",
            crit, int(missing.sum()), fill, column_policy,
        )
    return out

r"""Função objetivo do otimizador.

Escalonamento por referência
----------------------------

Combinar ``CLmax`` (~1,8), ``CDref`` (~0,02) e ``alpha_stall`` (~15°) numa única
soma ponderada exige adimensionalizar cada termo, ou os pesos declarados pelo
usuário não teriam o significado que ele espera. Cada métrica é convertida em
uma **melhoria relativa ao perfil de partida**:

.. math::

    u_k = \begin{cases}
      \dfrac{f_k - f_k^{0}}{|f_k^{0}| + \epsilon} & \text{maximizar}\\[2ex]
      \dfrac{f_k^{0} - f_k}{|f_k^{0}| + \epsilon} & \text{minimizar}\\[2ex]
      \dfrac{|f_k^{0} - f_k^{\star}| - |f_k - f_k^{\star}|}{|f_k^{0} - f_k^{\star}| + \epsilon}
        & \text{alvo } f_k^{\star}
    \end{cases}

Assim :math:`u_k = 0` reproduz o perfil de partida, :math:`u_k = 0{,}1` é uma
melhoria de 10 % naquele critério, e os pesos :math:`\omega_k` (normalizados
para somar 1) têm interpretação direta de "quanto vale cada ponto percentual de
melhoria".

A função a **minimizar** é

.. math::

    J = -\sum_k \omega_k u_k \;+\; \mu\,P_{\text{restrições}} \;+\; B

Guarda de equilíbrio aerodinâmico
---------------------------------

O termo :math:`B` é a **guarda de equilíbrio**, que responde diretamente ao
requisito de não aceitar ganhos desbalanceados. Para um conjunto de métricas
vigiadas que **não** estão entre os objetivos, qualquer degradação além de uma
tolerância :math:`\theta` (padrão 5 %) é penalizada quadraticamente:

.. math::

    B = \beta \sum_{k \in \mathcal{W}} \bigl[\max(0,\; -u_k - \theta)\bigr]^{2}

Sem esse termo, maximizar ``CLmax`` levaria naturalmente a perfis de arrasto
muito alto — que é exatamente a patologia que se quer evitar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from core.config import ObjectiveTerm
from core.logging_setup import get_logger

logger = get_logger(__name__)

EPS = 1e-9

#: Métricas vigiadas pela guarda de equilíbrio quando não são objetivos.
DEFAULT_WATCHED = {
    "CLmax": "maximize",
    "CLref": "maximize",
    "CDref": "minimize",
    "CDmin": "minimize",
    "CL_CDref": "maximize",
    "alpha_stall": "maximize",
}


@dataclass
class ObjectiveEvaluation:
    """Detalhamento da avaliação de um candidato.

    Attributes:
        value: Valor de :math:`J` (quanto menor, melhor).
        merit: Termo de mérito :math:`\\sum \\omega_k u_k` (quanto maior, melhor).
        improvements: Melhoria relativa :math:`u_k` por métrica objetivo.
        constraint_penalty: Contribuição das restrições.
        balance_penalty: Contribuição da guarda de equilíbrio.
        feasible: Viabilidade do candidato.
        notes: Mensagens de diagnóstico.
    """

    value: float
    merit: float = 0.0
    improvements: Dict[str, float] = field(default_factory=dict)
    constraint_penalty: float = 0.0
    balance_penalty: float = 0.0
    feasible: bool = True
    notes: List[str] = field(default_factory=list)


def relative_improvement(
    current: float,
    baseline: float,
    sense: str,
    target: Optional[float] = None,
) -> float:
    """Melhoria relativa adimensional de uma métrica.

    Positivo sempre significa melhora.

    Args:
        current: Valor do candidato.
        baseline: Valor do perfil de partida.
        sense: ``maximize``, ``minimize`` ou ``target``.
        target: Alvo, obrigatório para ``sense == "target"``.

    Returns:
        Melhoria relativa, ou ``nan`` se algum valor não for finito.
    """
    if not (math.isfinite(current) and math.isfinite(baseline)):
        return float("nan")

    if sense == "target":
        if target is None:
            return float("nan")
        err0 = abs(baseline - target)
        err1 = abs(current - target)
        return float((err0 - err1) / (err0 + EPS))

    scale = abs(baseline) + EPS
    delta = current - baseline
    if sense == "minimize":
        delta = -delta
    return float(delta / scale)


class ObjectiveFunction:
    """Função objetivo composta, escalonada pelo perfil de partida.

    Args:
        objectives: Termos declarados pelo usuário.
        baseline_metrics: Métricas do perfil original (referência de escala).
        penalty_scale: Multiplicador :math:`\\mu` da penalização de restrições.
        balance_scale: Multiplicador :math:`\\beta` da guarda de equilíbrio.
        balance_tolerance: Tolerância :math:`\\theta` de degradação aceitável.
        watched_metrics: Métricas vigiadas; ``None`` usa :data:`DEFAULT_WATCHED`.
        drag_slope_weight: Peso da penalização de :math:`dC_D/d\\alpha`.
        drag_slope_limit: Inclinação tolerada sem penalização [1/grau].
    """

    def __init__(
        self,
        objectives: Sequence[ObjectiveTerm],
        baseline_metrics: Mapping[str, float],
        penalty_scale: float = 10.0,
        balance_scale: float = 5.0,
        balance_tolerance: float = 0.05,
        watched_metrics: Optional[Mapping[str, str]] = None,
        drag_slope_weight: float = 0.30,
        drag_slope_limit: float = 0.0015,
    ) -> None:
        if not objectives:
            raise ValueError("Nenhum objetivo declarado para a otimização.")

        self.objectives = list(objectives)
        self.baseline = dict(baseline_metrics)
        self.penalty_scale = float(penalty_scale)
        self.balance_scale = float(balance_scale)
        self.balance_tolerance = float(balance_tolerance)
        self.drag_slope_weight = float(drag_slope_weight)
        self.drag_slope_limit = float(drag_slope_limit)

        total = sum(max(0.0, o.weight) for o in self.objectives)
        if total <= 0:
            raise ValueError("A soma dos pesos dos objetivos é nula.")
        self.weights = {o.metric: max(0.0, o.weight) / total for o in self.objectives}

        objective_names = {o.metric for o in self.objectives}
        source = dict(watched_metrics or DEFAULT_WATCHED)
        self.watched = {
            k: v
            for k, v in source.items()
            if k not in objective_names and math.isfinite(self.baseline.get(k, float("nan")))
        }

        missing = [
            o.metric
            for o in self.objectives
            if not math.isfinite(self.baseline.get(o.metric, float("nan")))
        ]
        if missing:
            logger.warning(
                "Métricas de referência ausentes no perfil original: %s. "
                "Esses termos serão ignorados na função objetivo.",
                ", ".join(missing),
            )

    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        metrics: Mapping[str, float],
        constraint_penalty: float = 0.0,
        feasible: bool = True,
    ) -> ObjectiveEvaluation:
        """Avalia um candidato.

        Args:
            metrics: Métricas do candidato.
            constraint_penalty: Penalização acumulada das restrições.
            feasible: Viabilidade reportada pelas restrições.

        Returns:
            :class:`ObjectiveEvaluation` (``value`` deve ser minimizado).
        """
        merit = 0.0
        improvements: Dict[str, float] = {}
        notes: List[str] = []

        for term in self.objectives:
            baseline = self.baseline.get(term.metric, float("nan"))
            current = metrics.get(term.metric, float("nan"))
            if not math.isfinite(baseline):
                continue
            u = relative_improvement(current, baseline, term.sense, term.target)
            if not math.isfinite(u):
                notes.append(f"{term.metric} indisponível no candidato")
                # Trata como forte deterioração para empurrar a busca para longe.
                u = -1.0
            improvements[term.metric] = u
            merit += self.weights[term.metric] * u

        balance_penalty = 0.0
        for name, sense in self.watched.items():
            baseline = self.baseline[name]
            current = metrics.get(name, float("nan"))
            u = relative_improvement(current, baseline, sense)
            if not math.isfinite(u):
                continue
            excess = -u - self.balance_tolerance
            if excess > 0.0:
                balance_penalty += excess**2
                notes.append(
                    f"{name} degradado em {(-u) * 100:.1f}% (guarda de equilíbrio)"
                )
        balance_penalty *= self.balance_scale

        slope_penalty, slope_note = self._drag_slope_penalty(metrics)
        if slope_note:
            notes.append(slope_note)

        value = (
            -merit
            + self.penalty_scale * float(constraint_penalty)
            + balance_penalty
            + slope_penalty
        )
        return ObjectiveEvaluation(
            value=float(value),
            merit=float(merit),
            improvements=improvements,
            constraint_penalty=float(self.penalty_scale * constraint_penalty),
            balance_penalty=float(balance_penalty + slope_penalty),
            feasible=bool(feasible),
            notes=notes,
        )

    def _drag_slope_penalty(
        self, metrics: Mapping[str, float]
    ) -> tuple[float, str]:
        r"""Penaliza arrasto que **cresce rápido** no intervalo de referência.

        Arrasto médio alto e arrasto que cresce rápido são defeitos diferentes:
        o primeiro costuma vir de atrito e espessura; o segundo indica bolha de
        separação se expandindo ao longo da janela operacional. Um perfil pode
        ter ``CDref`` aceitável e ainda assim degradar depressa dentro da faixa
        em que a aeronave realmente opera.

        A penalização é quadrática no excesso relativo, ativada só acima de
        ``drag_slope_limit``:

        .. math::

            P_s = \omega_s
                  \left[\max\left(0,\ \frac{s - s_{\lim}}{s_{\lim}}\right)\right]^{2}

        Args:
            metrics: Métricas do candidato.

        Returns:
            Tupla ``(penalização, nota de diagnóstico)``.
        """
        slope = metrics.get("CD_slope_ref", float("nan"))
        if (
            self.drag_slope_weight <= 0
            or not math.isfinite(slope)
            or slope <= self.drag_slope_limit
        ):
            return 0.0, ""

        excess = (slope - self.drag_slope_limit) / max(self.drag_slope_limit, 1e-9)
        penalty = self.drag_slope_weight * excess**2
        return (
            float(penalty),
            f"dCD/dalpha = {slope:.5f}/grau acima do limite "
            f"{self.drag_slope_limit:.5f} (separação progressiva)",
        )

    def describe(self) -> Dict[str, object]:
        """Descrição serializável da função objetivo (vai para o JSON de saída)."""
        return {
            "terms": [
                {
                    "metric": o.metric,
                    "sense": o.sense,
                    "weight": self.weights.get(o.metric, 0.0),
                    "target": o.target,
                    "baseline": self.baseline.get(o.metric),
                }
                for o in self.objectives
            ],
            "penalty_scale": self.penalty_scale,
            "balance_guard": {
                "scale": self.balance_scale,
                "tolerance": self.balance_tolerance,
                "watched_metrics": sorted(self.watched),
            },
            "drag_slope_guard": {
                "weight": self.drag_slope_weight,
                "limit": self.drag_slope_limit,
            },
        }

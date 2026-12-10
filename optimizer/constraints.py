r"""Restrições geométricas e aerodinâmicas do otimizador.

O tratamento adotado é de **penalização exterior**: um candidato que viola uma
restrição não é descartado, mas recebe um acréscimo proporcional ao quadrado da
violação relativa. Isso é preferível ao descarte puro porque:

* mantém informação de gradiente para a população da evolução diferencial —
  um candidato "quase viável" ainda orienta a busca na direção certa;
* evita que a população inicial, frequentemente inviável, fique sem nenhum
  indivíduo avaliável.

Para uma restrição :math:`g(x) \le 0` a penalização é

.. math::

    P = \mu \sum_k \omega_k \left(\frac{\max(0, g_k)}{s_k}\right)^{2}

com :math:`s_k` a escala natural da restrição (o próprio limite, ou 1 quando o
limite é nulo), o que torna a soma adimensional e comparável entre restrições
de naturezas diferentes (espessura, momento, arrasto).

As restrições geométricas são verificadas **antes** de chamar o XFOIL: um
candidato geometricamente inválido é rejeitado imediatamente, economizando a
avaliação mais cara do laço.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from core.config import AeroConstraint, GeometryConstraints
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


@dataclass
class ConstraintReport:
    """Resultado da avaliação das restrições de um candidato.

    Attributes:
        feasible: ``True`` se nenhuma restrição foi violada.
        penalty: Penalização adimensional acumulada (0 quando viável).
        violations: Descrição textual de cada violação.
        details: Valor da violação por restrição.
    """

    feasible: bool = True
    penalty: float = 0.0
    violations: List[str] = field(default_factory=list)
    details: Dict[str, float] = field(default_factory=dict)

    def merge(self, other: "ConstraintReport") -> "ConstraintReport":
        """Combina dois relatórios."""
        return ConstraintReport(
            feasible=self.feasible and other.feasible,
            penalty=self.penalty + other.penalty,
            violations=self.violations + other.violations,
            details={**self.details, **other.details},
        )


def _quadratic_penalty(violation: float, scale: float) -> float:
    """Penalização quadrática normalizada pela escala da restrição."""
    if violation <= 0.0:
        return 0.0
    denominator = abs(scale) if abs(scale) > 1e-9 else 1.0
    return float((violation / denominator) ** 2)


def check_geometry(
    airfoil: Airfoil,
    limits: GeometryConstraints,
    reference: Optional[Airfoil] = None,
) -> ConstraintReport:
    """Verifica as restrições geométricas de um candidato.

    Verificações:

    * validade estrutural (sem NaN, sem auto-interseção, bordo de fuga fechado);
    * espessura máxima dentro de ``[thickness_min, thickness_max]``;
    * posição da espessura máxima dentro da faixa admissível;
    * curvatura (camber) dentro de ``[camber_min, camber_max]``;
    * raio do bordo de ataque acima de ``le_radius_min``;
    * espessura do bordo de fuga abaixo de ``te_thickness_max``;
    * desvio máximo em relação ao perfil de referência, quando fornecido.

    Args:
        airfoil: Geometria candidata.
        limits: Limites configurados.
        reference: Perfil de partida, para limitar o desvio de forma.

    Returns:
        :class:`ConstraintReport`.
    """
    report = ConstraintReport()

    if not np.all(np.isfinite(airfoil.coords)):
        report.feasible = False
        report.violations.append("coordenadas não finitas")
        report.penalty += 10.0
        return report

    if airfoil.has_self_intersection():
        report.feasible = False
        report.violations.append("auto-interseção entre superfícies")
        report.penalty += 10.0
        return report

    checks = (
        ("thickness_min", limits.thickness_min - airfoil.max_thickness(),
         limits.thickness_min, "espessura máxima abaixo do mínimo"),
        ("thickness_max", airfoil.max_thickness() - limits.thickness_max,
         limits.thickness_max, "espessura máxima acima do limite"),
        ("thickness_pos_min", limits.max_thickness_pos_min - airfoil.max_thickness_position(),
         limits.max_thickness_pos_min, "espessura máxima muito à frente"),
        ("thickness_pos_max", airfoil.max_thickness_position() - limits.max_thickness_pos_max,
         limits.max_thickness_pos_max, "espessura máxima muito atrás"),
        ("camber_min", limits.camber_min - airfoil.max_camber(),
         max(abs(limits.camber_min), 0.01), "curvatura abaixo do mínimo"),
        ("camber_max", airfoil.max_camber() - limits.camber_max,
         max(abs(limits.camber_max), 0.01), "curvatura acima do máximo"),
        ("le_radius", limits.le_radius_min - airfoil.leading_edge_radius(),
         limits.le_radius_min, "raio do bordo de ataque abaixo do mínimo"),
        ("te_thickness", airfoil.trailing_edge_thickness() - limits.te_thickness_max,
         max(limits.te_thickness_max, 1e-3), "bordo de fuga espesso demais"),
    )

    for key, violation, scale, message in checks:
        if violation > 1e-9:
            report.feasible = False
            report.violations.append(f"{message} ({key}: excesso de {violation:.5f})")
            report.details[key] = float(violation)
            report.penalty += _quadratic_penalty(violation, scale)

    if reference is not None and limits.max_shape_deviation > 0:
        deviation = shape_deviation(airfoil, reference)
        excess = deviation - limits.max_shape_deviation
        if excess > 1e-9:
            report.feasible = False
            report.violations.append(
                f"desvio de forma {deviation:.4f}c acima do limite "
                f"{limits.max_shape_deviation:.4f}c"
            )
            report.details["shape_deviation"] = float(excess)
            report.penalty += _quadratic_penalty(excess, limits.max_shape_deviation)

    return report


def shape_deviation(candidate: Airfoil, reference: Airfoil, n: int = 120) -> float:
    """Desvio máximo entre duas geometrias, medido normal à corda.

    Args:
        candidate: Perfil candidato.
        reference: Perfil de referência.
        n: Número de estações de comparação.

    Returns:
        Desvio máximo em frações da corda.
    """
    xs, t_c, camber_c = candidate.thickness_distribution(n)
    _, t_r, camber_r = reference.thickness_distribution(n)
    upper_dev = np.abs((camber_c + t_c / 2) - (camber_r + t_r / 2))
    lower_dev = np.abs((camber_c - t_c / 2) - (camber_r - t_r / 2))
    return float(max(np.max(upper_dev), np.max(lower_dev)))


def ramped_limit(
    constraint: AeroConstraint,
    progress: float,
    initial_slack: float = 1.0,
) -> float:
    r"""Limite de uma restrição num dado ponto da busca.

    Rampa de restrições
    -------------------

    Restrições duras desde a primeira geração criam um problema prático: a
    população inicial pode ser **inteiramente inviável**, e o algoritmo gasta
    boa parte do orçamento apenas procurando a região viável, em vez de
    procurar boas soluções dentro dela. O caso extremo é ``CM >= 0`` em asa
    voadora, que quase nenhum perfil arbitrário satisfaz.

    A solução é começar com o limite afrouxado e apertá-lo linearmente:

    .. math::

        g(\tau) = g^{\star} - (1 - \tau)\,\sigma\,|g^{\star}|_{\text{esc}},
        \qquad \tau = \min(1,\ \text{progresso}/\text{fração de rampa})

    onde :math:`\sigma` é ``initial_slack``. No fim da rampa o limite é
    exatamente o declarado pelo usuário, de modo que **a solução final respeita
    a restrição original** — o afrouxamento é um artifício de busca, não uma
    concessão no resultado.

    A escala usa um piso absoluto para limites próximos de zero, onde um
    afrouxamento proporcional seria nulo.

    Args:
        constraint: Restrição declarada.
        progress: Fração da busca já consumida, em ``[0, 1]``.
        initial_slack: Folga inicial relativa (1.0 = 100% da escala).

    Returns:
        Limite efetivo nesta altura da busca.
    """
    tau = float(np.clip(progress, 0.0, 1.0))
    if tau >= 1.0:
        return float(constraint.value)

    scale = max(abs(constraint.value), 0.05)
    slack = (1.0 - tau) * initial_slack * scale

    if constraint.operator == ">=":
        return float(constraint.value - slack)
    if constraint.operator == "<=":
        return float(constraint.value + slack)
    return float(constraint.value)


def check_aerodynamics(
    metrics: Mapping[str, float],
    constraints: Sequence[AeroConstraint],
    progress: float = 1.0,
    initial_slack: float = 1.0,
) -> ConstraintReport:
    """Verifica as restrições aerodinâmicas sobre as métricas de um candidato.

    Args:
        metrics: Métricas calculadas a partir da polar.
        constraints: Lista de restrições configuradas.
        progress: Fração da busca já consumida, em ``[0, 1]``. Com ``1.0`` os
            limites declarados valem integralmente; valores menores aplicam a
            rampa descrita em :func:`ramped_limit`.
        initial_slack: Folga relativa no início da rampa.

    Returns:
        :class:`ConstraintReport`. O campo ``details`` guarda a violação
        medida contra o limite **efetivo**, e ``violations`` sempre reporta o
        limite **declarado**, para que a mensagem não confunda o usuário.
    """
    report = ConstraintReport()

    for constraint in constraints:
        value = metrics.get(constraint.metric, float("nan"))
        if value is None or not np.isfinite(value):
            report.feasible = False
            report.violations.append(
                f"{constraint.metric} indisponível para verificar a restrição"
            )
            report.penalty += constraint.weight * 1.0
            continue

        limit = ramped_limit(constraint, progress, initial_slack)
        if constraint.operator == ">=":
            violation = limit - value
        elif constraint.operator == "<=":
            violation = value - limit
        else:  # "=="
            violation = abs(value - constraint.value) - constraint.tolerance

        if violation > 1e-12:
            report.feasible = False
            ramp_note = (
                "" if progress >= 1.0
                else f" [limite corrente {limit:.5f}, rampa em {progress * 100:.0f}%]"
            )
            report.violations.append(
                f"{constraint.metric} = {value:.5f} viola "
                f"{constraint.metric} {constraint.operator} {constraint.value:.5f}"
                + ramp_note
            )
            report.details[constraint.metric] = float(violation)
            report.penalty += constraint.weight * _quadratic_penalty(
                violation, constraint.value
            )

    return report

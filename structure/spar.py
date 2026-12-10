r"""Dimensionamento da longarina.

O que é dimensionar aqui
------------------------

Dada a distribuição de esforços e um conjunto de seções candidatas — um
catálogo de tubos que a equipe consegue comprar, ou uma varredura de dimensões
de uma longarina em caixa que ela mesma vai laminar — escolher a **mais leve
que passa em todos os critérios**:

1. **Flexão**: :math:`M(y) \le M_{adm}` em toda estação.
2. **Cisalhamento**: :math:`V(y) \le V_{adm}`.
3. **Flecha**: a ponta não pode subir mais que a fração da semi-envergadura
   que a equipe aceita. Não é critério de ruptura, é de qualidade de voo — uma
   asa muito flexível muda de incidência sob carga e pode entrar em divergência.
4. **Torção**: a ponta não pode torcer mais que o limite informado. Uma asa que
   torce sob carga perde exatamente o washout que foi projetado para proteger
   a ponta do estol.
5. **Encaixe**: a seção tem de caber dentro da espessura do perfil.

Flecha e torção
---------------

.. math::
    \theta(y) = \int_0^y \frac{M}{EI}\,\mathrm{d}\eta, \qquad
    w(y) = \int_0^y \theta\,\mathrm{d}\eta, \qquad
    \phi(y) = \int_0^y \frac{T}{GJ}\,\mathrm{d}\eta

com engaste na raiz (:math:`w = 0`, :math:`\theta = 0`). Para uma viga em
balanço com carga uniforme isso reproduz exatamente :math:`wL^4/8EI`, que é o
teste de verificação do módulo.

Por que a busca é exaustiva
---------------------------

Porque o espaço é pequeno — algumas centenas de combinações — e porque a massa
não é monótona nas dimensões quando há dois materiais envolvidos. Uma busca
exaustiva ordenada por massa dá a resposta ótima sem truque nenhum, e em
milissegundos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from core.logging_setup import get_logger
from structure.loads import SpanLoads
from structure.sections import SparSection, sorted_by_mass

logger = get_logger(__name__)


@dataclass
class SizingCriteria:
    """Limites que a longarina precisa respeitar.

    Attributes:
        max_tip_deflection_fraction: Flecha máxima da ponta, em frações da
            semi-envergadura. 0.05 é um valor comum para aeromodelo.
        max_tip_twist_deg: Torção máxima da ponta [graus].
        thickness_ratio: Espessura relativa do perfil onde a longarina passa.
        usable_thickness: Fração da espessura do perfil realmente disponível
            para a longarina, descontando revestimento e folga.
        min_margin: Margem mínima exigida em cada critério de resistência.
            0.0 aceita a peça no limite; 0.2 exige 20 % de folga.
    """

    max_tip_deflection_fraction: float = 0.05
    max_tip_twist_deg: float = 3.0
    thickness_ratio: float = 0.12
    usable_thickness: float = 0.80
    min_margin: float = 0.0

    def validate(self) -> None:
        """Confere os limites."""
        if not 0 < self.max_tip_deflection_fraction < 1:
            raise ValueError(
                "max_tip_deflection_fraction deve estar entre 0 e 1."
            )
        if self.max_tip_twist_deg <= 0:
            raise ValueError("max_tip_twist_deg deve ser positivo.")
        if not 0 < self.thickness_ratio < 1:
            raise ValueError("thickness_ratio deve estar entre 0 e 1.")
        if not 0 < self.usable_thickness <= 1:
            raise ValueError("usable_thickness deve estar entre 0 e 1.")
        if self.min_margin < 0:
            raise ValueError("min_margin não pode ser negativo.")


@dataclass
class SparResult:
    """Longarina dimensionada e suas margens.

    Attributes:
        section: Seção escolhida.
        mass_kg: Massa da longarina inteira (as duas semi-asas).
        tip_deflection: Flecha da ponta [m].
        tip_deflection_fraction: Flecha em frações da semi-envergadura.
        tip_twist_deg: Torção da ponta [graus].
        bending_margin: ``1 - M/M_adm`` no ponto mais solicitado.
        shear_margin: ``1 - V/V_adm`` no ponto mais solicitado.
        fits_until: Estação mais externa em que a seção ainda cabe no perfil.
        deflection: Flecha ao longo da envergadura [m].
        twist_deg: Torção ao longo da envergadura [graus].
        passed: A seção atende a todos os critérios.
        notes: Motivos de reprovação, quando houver.
    """

    section: SparSection
    mass_kg: float
    tip_deflection: float
    tip_deflection_fraction: float
    tip_twist_deg: float
    bending_margin: float
    shear_margin: float
    fits_until: float
    deflection: np.ndarray = field(default_factory=lambda: np.empty(0))
    twist_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    passed: bool = True
    notes: List[str] = field(default_factory=list)

    @property
    def critical_criterion(self) -> str:
        """Qual critério está mais perto do limite."""
        options = {
            "flexão": self.bending_margin,
            "cisalhamento": self.shear_margin,
        }
        return min(options, key=lambda k: options[k])

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Longarina": self.section.label,
            "Massa da longarina [kg]": round(self.mass_kg, 3),
            "Margem em flexão": round(self.bending_margin, 3),
            "Margem em cisalhamento": round(self.shear_margin, 3),
            "Critério mais crítico": self.critical_criterion,
            "Flecha na ponta [mm]": round(self.tip_deflection * 1000.0, 1),
            "Flecha / semi-envergadura": round(self.tip_deflection_fraction, 4),
            "Torção na ponta [°]": round(self.tip_twist_deg, 2),
            "Cabe no perfil até y = [m]": round(self.fits_until, 3),
            "Aprovada": "sim" if self.passed else "não",
        }

    def rows(self, loads: SpanLoads) -> List[Dict[str, object]]:
        """Tabela estação a estação."""
        allowable_moment = self.section.allowable_moment
        allowable_shear = self.section.allowable_shear
        return [
            {
                "y": float(loads.y[i]),
                "momento_fletor": float(loads.moment[i]),
                "cortante": float(loads.shear[i]),
                "uso_flexao": (
                    float(abs(loads.moment[i]) / allowable_moment)
                    if allowable_moment > 0 else float("nan")
                ),
                "uso_cisalhamento": (
                    float(abs(loads.shear[i]) / allowable_shear)
                    if allowable_shear > 0 else float("nan")
                ),
                "flecha": float(self.deflection[i]) if self.deflection.size else 0.0,
                "torcao_graus": (
                    float(self.twist_deg[i]) if self.twist_deg.size else 0.0
                ),
            }
            for i in range(loads.y.size)
        ]


# --------------------------------------------------------------------------- #
# Avaliação e busca
# --------------------------------------------------------------------------- #


def evaluate_section(
    section: SparSection,
    loads: SpanLoads,
    criteria: SizingCriteria,
) -> SparResult:
    """Verifica uma seção contra os esforços, sem escolher nada.

    Args:
        section: Seção a verificar.
        loads: Esforços já majorados.
        criteria: Limites.

    Returns:
        :class:`SparResult` com ``passed`` indicando se atende a tudo.
    """
    criteria.validate()
    y = loads.y
    moment = np.abs(loads.moment)
    shear = np.abs(loads.shear)

    allowable_moment = section.allowable_moment
    allowable_shear = section.allowable_shear
    bending_margin = (
        1.0 - float(np.max(moment)) / allowable_moment
        if allowable_moment > 0 else -math.inf
    )
    shear_margin = (
        1.0 - float(np.max(shear)) / allowable_shear
        if allowable_shear > 0 else -math.inf
    )

    deflection = _deflection(loads.moment, y, section.bending_stiffness)
    twist = _twist(loads.torsion, y, section.torsional_stiffness)

    half_span = loads.half_span
    tip_deflection = float(deflection[-1]) if deflection.size else 0.0
    fraction = abs(tip_deflection) / half_span if half_span > 0 else 0.0
    tip_twist = float(twist[-1]) if twist.size else 0.0

    # Encaixe: a espessura disponível cai com a corda, então o aperto é na
    # ponta. Reporta até onde a seção ainda cabe.
    available = (
        criteria.thickness_ratio * criteria.usable_thickness * loads.chord
    )
    fits = available >= section.height
    fits_until = float(y[fits][-1]) if np.any(fits) else 0.0

    mass = 2.0 * section.mass_per_length * half_span

    notes: List[str] = []
    if bending_margin < criteria.min_margin:
        notes.append(
            f"flexão: margem {bending_margin:+.3f} contra "
            f"{criteria.min_margin:.2f} exigida"
        )
    if shear_margin < criteria.min_margin:
        notes.append(
            f"cisalhamento: margem {shear_margin:+.3f} contra "
            f"{criteria.min_margin:.2f} exigida"
        )
    if fraction > criteria.max_tip_deflection_fraction:
        notes.append(
            f"flecha: {fraction:.3f} da semi-envergadura contra "
            f"{criteria.max_tip_deflection_fraction:.3f} admitida"
        )
    if abs(tip_twist) > criteria.max_tip_twist_deg:
        notes.append(
            f"torção: {tip_twist:+.2f}° contra "
            f"{criteria.max_tip_twist_deg:.2f}° admitidos"
        )
    if fits_until < half_span - 1e-9:
        notes.append(
            f"encaixe: a seção só cabe no perfil até y = {fits_until:.3f} m, "
            f"de {half_span:.3f} m"
        )

    return SparResult(
        section=section,
        mass_kg=float(mass),
        tip_deflection=tip_deflection,
        tip_deflection_fraction=float(fraction),
        tip_twist_deg=tip_twist,
        bending_margin=float(bending_margin),
        shear_margin=float(shear_margin),
        fits_until=fits_until,
        deflection=deflection,
        twist_deg=twist,
        passed=not notes,
        notes=notes,
    )


def size_spar(
    candidates: Iterable[SparSection],
    loads: SpanLoads,
    criteria: Optional[SizingCriteria] = None,
) -> SparResult:
    """Escolhe a longarina mais leve que atende a todos os critérios.

    Args:
        candidates: Seções disponíveis.
        loads: Esforços já majorados.
        criteria: Limites; usa os padrões se omitido.

    Returns:
        A :class:`SparResult` aprovada mais leve.

    Raises:
        ValueError: Se a lista estiver vazia ou nenhuma candidata passar. No
            segundo caso, a mensagem traz a que chegou mais perto e o que
            faltou — é a informação de que o projetista precisa para decidir se
            muda de material, de seção ou de critério.
    """
    criteria = criteria or SizingCriteria()
    ordered = sorted_by_mass(candidates)
    if not ordered:
        raise ValueError("Nenhuma seção candidata foi fornecida.")

    evaluated: List[SparResult] = []
    for section in ordered:
        result = evaluate_section(section, loads, criteria)
        if result.passed:
            logger.info(
                "Longarina dimensionada: %s, %.3f kg.",
                section.label, result.mass_kg,
            )
            return result
        evaluated.append(result)

    best = min(evaluated, key=lambda r: len(r.notes))
    raise ValueError(
        "Nenhuma das "
        f"{len(ordered)} seções candidatas atende aos critérios. A que chegou "
        f"mais perto foi '{best.section.label}', reprovada por: "
        + "; ".join(best.notes)
        + "."
    )


# --------------------------------------------------------------------------- #
# Integrações
# --------------------------------------------------------------------------- #


def _deflection(
    moment: np.ndarray, y: np.ndarray, bending_stiffness: float
) -> np.ndarray:
    r"""Linha elástica de uma viga engastada na raiz.

    Integra :math:`M/EI` duas vezes a partir de ``y = 0``, com
    :math:`w(0) = w'(0) = 0`.
    """
    if y.size < 2 or bending_stiffness <= 0:
        return np.zeros_like(y)
    curvature = moment / bending_stiffness
    slope = _cumulative_trapezoid(curvature, y)
    return _cumulative_trapezoid(slope, y)


def _twist(
    torsion: np.ndarray, y: np.ndarray, torsional_stiffness: float
) -> np.ndarray:
    r"""Ângulo de torção acumulado, em graus."""
    if y.size < 2 or torsional_stiffness <= 0:
        return np.zeros_like(y)
    return np.degrees(_cumulative_trapezoid(torsion / torsional_stiffness, y))


def _cumulative_trapezoid(values: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integral cumulativa da raiz para a ponta, começando em zero."""
    trapezoids = 0.5 * (values[:-1] + values[1:]) * np.diff(y)
    return np.concatenate([[0.0], np.cumsum(trapezoids)])

r"""Análise estrutural completa: das cargas à massa vazia.

Encadeamento::

    POLAR 3D -> PONTO CRÍTICO -> CARGAS NA ENVERGADURA -> LONGARINA
    -> MASSA DA LONGARINA -> ORÇAMENTO DE MASSA -> MASSA VAZIA

O laço do alívio inercial
-------------------------

Há uma circularidade real aqui: o alívio inercial depende da massa da asa, que
depende da longarina, que depende das cargas, que dependem do alívio. Resolver
isso "de uma vez" exigiria um sistema implícito; na prática duas ou três
passadas convergem, porque a longarina é uma fração modesta da massa da asa e o
alívio é uma correção de segunda ordem sobre a flexão.

A primeira passada roda sem alívio — o caso conservador. A partir da massa que
sai dela, o alívio entra e a longarina é redimensionada. O laço para quando a
massa estimada muda menos que a tolerância.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from aircraft.analysis import AeroPoint, AircraftPolar
from aircraft.geometry import Aircraft
from core.config import StructureConfig
from core.logging_setup import get_logger
from structure.loads import SpanLoads, build_loads, critical_point
from structure.mass import MassBreakdown, estimate_empty_mass
from structure.materials import get_material, resolve_catalog
from structure.sections import (
    SparSection,
    box_family,
    elliptic_family,
    rod_family,
    tube_family,
)
from structure.spar import SizingCriteria, SparResult, size_spar

logger = get_logger(__name__)

#: Passadas máximas do laço de alívio inercial.
MAX_RELIEF_PASSES = 5

#: Convergência do laço, em kg.
RELIEF_TOLERANCE = 1e-3


@dataclass
class StructureResult:
    """Resultado da análise estrutural.

    Attributes:
        loads: Esforços na condição de projeto.
        spar: Longarina dimensionada.
        mass: Orçamento de massa.
        design_point: Ponto da polar usado.
        passes: Passadas do laço de alívio inercial.
        warnings: Observações relevantes.
    """

    loads: SpanLoads
    spar: SparResult
    mass: MassBreakdown
    design_point: AeroPoint
    passes: int = 1
    warnings: List[str] = field(default_factory=list)

    @property
    def empty_mass_kg(self) -> float:
        """Massa vazia estimada [kg]."""
        return self.mass.total

    def summary(self) -> Dict[str, object]:
        """Resumo unificado para o relatório."""
        merged: Dict[str, object] = {
            "Ponto de projeto: alpha [°]": round(self.design_point.alpha, 2),
            "Ponto de projeto: CL": round(self.design_point.cl, 4),
        }
        merged.update(self.loads.summary())
        merged.update(self.spar.summary())
        merged.update(self.mass.summary())
        return merged


def build_candidates(config: StructureConfig) -> List[SparSection]:
    """Monta a lista de seções candidatas a partir da configuração.

    Raises:
        ValueError: Se o catálogo não gerar nenhuma seção válida.
    """
    materials = resolve_catalog(config.custom_materials)
    material = get_material(config.spar.material, materials)
    web = get_material(config.spar.web_material, materials)
    catalog = config.spar

    sections: List[SparSection] = []
    for kind in catalog.kinds:
        if kind == "tube":
            sections.extend(
                tube_family(material, catalog.diameters_mm, catalog.walls_mm)
            )
        elif kind == "elliptic":
            sections.extend(
                elliptic_family(
                    material, catalog.widths_mm, catalog.heights_mm,
                    catalog.walls_mm,
                )
            )
        elif kind == "box":
            sections.extend(
                box_family(
                    material, web, catalog.widths_mm, catalog.heights_mm,
                    catalog.cap_thicknesses_mm, catalog.web_thicknesses_mm,
                    catalog.web_count,
                )
            )
        elif kind == "rod":
            sections.extend(
                rod_family(material, catalog.widths_mm, catalog.heights_mm)
            )

    if not sections:
        raise ValueError(
            "O catálogo de longarinas não gerou nenhuma seção válida. "
            "Confira as listas de dimensões em 'structure.spar'."
        )
    return sections


def criteria_from_config(config: StructureConfig) -> SizingCriteria:
    """Converte a configuração nos critérios de dimensionamento."""
    return SizingCriteria(
        max_tip_deflection_fraction=config.criteria.max_tip_deflection_fraction,
        max_tip_twist_deg=config.criteria.max_tip_twist_deg,
        thickness_ratio=config.criteria.thickness_ratio,
        usable_thickness=config.criteria.usable_thickness,
        min_margin=config.criteria.min_margin,
    )


def analyze_structure(
    aircraft: Aircraft,
    polar: AircraftPolar,
    config: StructureConfig,
    total_mass_kg: float,
    density: float = 1.225,
    velocity_ms: float = 14.0,
) -> StructureResult:
    """Dimensiona a longarina e estima a massa vazia.

    Args:
        aircraft: Geometria validada.
        polar: Polar 3D de onde sai a distribuição de sustentação.
        config: Configuração estrutural.
        total_mass_kg: Massa total na condição de projeto (vazia + carga).
        density: Massa específica do ar [kg/m³].
        velocity_ms: Velocidade da análise, usada se a de projeto for zero.

    Returns:
        :class:`StructureResult`.

    Raises:
        ValueError: Se a polar não servir ou nenhuma longarina passar.
    """
    config.validate()
    candidates = build_candidates(config)
    criteria = criteria_from_config(config)

    design_velocity = config.design_velocity_ms or velocity_ms
    target = config.target_cl or None
    point = critical_point(polar.usable(), target)

    warnings: List[str] = []
    distributed = 0.0
    result: Optional[SparResult] = None
    loads: Optional[SpanLoads] = None
    breakdown: Optional[MassBreakdown] = None
    previous_mass = math.inf
    passes = 0

    for passes in range(1, MAX_RELIEF_PASSES + 1):
        loads = build_loads(
            point,
            aircraft,
            total_mass_kg=total_mass_kg,
            load_factor=config.load_factor,
            safety_factor=config.safety_factor,
            density=density,
            velocity_ms=design_velocity,
            distributed_mass_kg=distributed,
            elastic_axis=config.elastic_axis,
            section_cm=config.section_cm,
            condition=(
                f"n = {config.load_factor:.1f} × {config.safety_factor:.2f}, "
                f"V = {design_velocity:.1f} m/s, alpha = {point.alpha:.1f}°"
            ),
        )
        result = size_spar(candidates, loads, criteria)
        breakdown = estimate_empty_mass(
            aircraft,
            spar_mass_kg=result.mass_kg,
            skin_mass_per_area=config.mass.skin_mass_per_area,
            rib_mass_per_area=config.mass.rib_mass_per_area,
            ribs_per_meter=config.mass.ribs_per_meter,
            thickness_ratio=config.criteria.thickness_ratio,
            tail_mass_per_area=config.mass.tail_mass_per_area,
            fuselage_mass_per_length=config.mass.fuselage_mass_per_length,
            fixed_items=config.mass.fixed_items,
            contingency=config.mass.contingency,
        )

        if not config.inertial_relief:
            break
        # Só a massa que está distribuída ao longo da asa alivia a flexão. O
        # motor na raiz e a bateria na fuselagem não aliviam nada: o momento
        # que eles produzem no braço deles é desprezível.
        wing_mass = _wing_distributed_mass(breakdown)
        if abs(wing_mass - previous_mass) < RELIEF_TOLERANCE:
            break
        previous_mass = wing_mass
        distributed = 0.5 * wing_mass

    assert loads is not None and result is not None and breakdown is not None

    if passes >= MAX_RELIEF_PASSES:
        warnings.append(
            "O laço de alívio inercial não convergiu em "
            f"{MAX_RELIEF_PASSES} passadas; o resultado é o da última."
        )
    warnings.extend(result.notes)
    if result.tip_deflection_fraction > 0.6 * criteria.max_tip_deflection_fraction:
        warnings.append(
            f"A flecha da ponta ({result.tip_deflection * 1000:.0f} mm) já "
            "consome mais da metade do limite. Uma asa nesse regime muda de "
            "incidência sob carga, e o CLmax real fica abaixo do calculado."
        )

    return StructureResult(
        loads=loads,
        spar=result,
        mass=breakdown,
        design_point=point,
        passes=passes,
        warnings=warnings,
    )


def _wing_distributed_mass(breakdown: MassBreakdown) -> float:
    """Massa que está espalhada ao longo da asa, e só ela."""
    wing_items = ("longarina", "revestimento da asa", "nervuras")
    return float(
        sum(item.mass_kg for item in breakdown.items if item.name in wing_items)
    )

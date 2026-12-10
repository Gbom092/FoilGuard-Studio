r"""Massa vazia estimada a partir da geometria.

Por que isto muda os resultados
-------------------------------

Enquanto a massa vazia é um número digitado, a otimização de configuração
enxerga envergadura e área como grátis: aumentar a asa sempre melhora a carga
útil, porque nada no modelo cobra por isso. O resultado é uma aeronave ótima no
papel e impossível na bancada.

Com a massa saindo da geometria, cada metro de envergadura a mais aparece como
longarina mais pesada — e a longarina cresce **mais que linearmente**, porque o
momento fletor na raiz sobe com o quadrado do braço. É esse termo que cria o
ótimo interior que faltava.

O que entra na conta
--------------------

``longarina``
    A que o dimensionamento escolheu, para as duas semi-asas.

``revestimento``
    Massa por área molhada — as duas faces da asa.

``nervuras``
    Contadas por metro de envergadura, cada uma com área igual à seção do
    perfil naquela estação, aproximada por :math:`0{,}7\,t/c\,c^2`.

``empenagens``
    Massa por área de superfície, para profundor e derivas.

``fuselagem``
    Massa por metro de comprimento.

``itens fixos``
    Motor, ESC, bateria, servos, receptor, trem de pouso — o que a equipe
    pesou na balança. Não há como estimar isso de geometria, e nem se deve.

``contingência``
    Uma fração aplicada ao total. Cola, fita, reforço local, parafuso: nada
    disso está modelado e tudo isso pesa. Um projeto que não reserva
    contingência erra sempre para baixo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from aircraft.geometry import SURFACE_WING, Aircraft
from core.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class MassItem:
    """Uma linha do orçamento de massa.

    Attributes:
        name: Nome do item.
        mass_kg: Massa [kg].
        source: ``"geometria"``, ``"dimensionamento"`` ou ``"informado"``.
    """

    name: str
    mass_kg: float
    source: str = "geometria"


@dataclass
class MassBreakdown:
    """Orçamento de massa completo.

    Attributes:
        items: Itens individuais.
        contingency: Fração aplicada sobre a soma dos itens.
    """

    items: List[MassItem] = field(default_factory=list)
    contingency: float = 0.10

    @property
    def subtotal(self) -> float:
        """Soma dos itens, sem contingência [kg]."""
        return float(sum(item.mass_kg for item in self.items))

    @property
    def total(self) -> float:
        """Massa vazia estimada [kg]."""
        return self.subtotal * (1.0 + self.contingency)

    def add(self, name: str, mass_kg: float, source: str = "geometria") -> None:
        """Acrescenta um item, ignorando massa nula."""
        if mass_kg > 0:
            self.items.append(MassItem(name, float(mass_kg), source))

    def rows(self) -> List[Dict[str, object]]:
        """Tabela para exportação, com a contingência e o total no fim."""
        rows: List[Dict[str, object]] = [
            {
                "item": item.name,
                "massa_kg": round(item.mass_kg, 4),
                "fracao": (
                    round(item.mass_kg / self.subtotal, 4)
                    if self.subtotal > 0 else 0.0
                ),
                "origem": item.source,
            }
            for item in self.items
        ]
        rows.append({
            "item": "contingência",
            "massa_kg": round(self.subtotal * self.contingency, 4),
            "fracao": round(self.contingency, 4),
            "origem": "margem",
        })
        rows.append({
            "item": "TOTAL (massa vazia)",
            "massa_kg": round(self.total, 4),
            "fracao": 1.0,
            "origem": "",
        })
        return rows

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        heaviest = (
            max(self.items, key=lambda i: i.mass_kg).name if self.items else "—"
        )
        return {
            "Massa vazia estimada [kg]": round(self.total, 3),
            "Soma dos itens [kg]": round(self.subtotal, 3),
            "Contingência": round(self.contingency, 3),
            "Item mais pesado": heaviest,
            "Itens": len(self.items),
        }


def estimate_empty_mass(
    aircraft: Aircraft,
    spar_mass_kg: float = 0.0,
    skin_mass_per_area: float = 0.25,
    rib_mass_per_area: float = 0.9,
    ribs_per_meter: float = 6.0,
    thickness_ratio: float = 0.12,
    tail_mass_per_area: float = 0.9,
    fuselage_mass_per_length: float = 0.35,
    fixed_items: Optional[Dict[str, float]] = None,
    contingency: float = 0.10,
) -> MassBreakdown:
    """Monta o orçamento de massa da aeronave.

    Args:
        aircraft: Geometria validada.
        spar_mass_kg: Massa da longarina dimensionada.
        skin_mass_per_area: Massa por m² **molhado** do revestimento.
        rib_mass_per_area: Massa por m² de material de nervura.
        ribs_per_meter: Nervuras por metro de envergadura.
        thickness_ratio: Espessura relativa do perfil.
        tail_mass_per_area: Massa por m² de superfície de empenagem.
        fuselage_mass_per_length: Massa por metro de fuselagem.
        fixed_items: Itens pesados na balança, ``nome -> kg``.
        contingency: Fração de margem sobre o total.

    Returns:
        :class:`MassBreakdown`.
    """
    breakdown = MassBreakdown(contingency=float(contingency))

    wing = aircraft.wing
    wing_area = wing.area

    breakdown.add("longarina", spar_mass_kg, "dimensionamento")
    breakdown.add("revestimento da asa", 2.0 * wing_area * skin_mass_per_area)

    # Nervuras: área da seção ~ 0.7 * (t/c) * c², integrada pela contagem por
    # metro de envergadura.
    rib_area = 0.0
    stations = wing.span_stations()
    for station in stations:
        chord = wing.interpolate(abs(float(station)))[0]
        rib_area += 0.7 * thickness_ratio * chord**2
    rib_count = max(ribs_per_meter * wing.span, 1.0)
    rib_area = rib_area / max(len(stations), 1) * rib_count
    breakdown.add("nervuras", rib_area * rib_mass_per_area)

    tail_area = sum(
        surface.area
        for surface in aircraft.surfaces
        if surface.kind != SURFACE_WING
    )
    breakdown.add("empenagens", tail_area * tail_mass_per_area)

    if aircraft.fuselage is not None:
        breakdown.add(
            "fuselagem",
            aircraft.fuselage.length * fuselage_mass_per_length,
        )

    for name, mass in (fixed_items or {}).items():
        breakdown.add(str(name), float(mass), "informado")

    logger.info(
        "Massa vazia estimada em %.3f kg (%d itens, contingência %.0f %%).",
        breakdown.total, len(breakdown.items), contingency * 100.0,
    )
    return breakdown

"""Massa vazia e CG depois de mudar a geometria.

Não estima a aeronave inteira: parte da massa e do CG que você informou e soma
só a diferença das superfícies que mudaram, com as massas por área de
**Estrutura** (revestimento, nervuras, empenagens, contingência):

    m₂ = m₁ + Σ Δm        x₂ = (m₁ x₁ + Σ (m x)₂ − Σ (m x)₁) / m₂

Uma superfície que só muda de lugar (enflechamento) não muda a massa, mas leva o
CG junto. A longarina entra só se a análise de Estrutura a dimensionou.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from aircraft.geometry import SURFACE_VTAIL, SURFACE_WING, Aircraft

#: Centro de massa de uma seção, em fração da corda (casca e nervuras).
CHORD_CG = 0.42
#: Espessura relativa usada na área das nervuras (a mesma do orçamento).
THICKNESS = 0.12


@dataclass
class MassChange:
    """Diferença de massa e CG entre duas geometrias."""

    empty_before: float
    empty_after: float
    cg_before: Tuple[float, float]
    cg_after: Tuple[float, float]
    parts: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def matters(self) -> bool:
        return abs(self.empty_after - self.empty_before) > 5e-4 or abs(self.cg_after[0] - self.cg_before[0]) > 5e-5

    def text(self, cg: bool = True) -> str:
        out = f"massa vazia {self.empty_before:.3f} → {self.empty_after:.3f} kg"
        if cg:
            out += f", CG x {1000 * self.cg_before[0]:.1f} → {1000 * self.cg_after[0]:.1f} mm"
        return out.replace(".", ",")


def surface_mass(surface, cfg, spar_kg_per_m: float = 0.0) -> Tuple[float, float, float]:
    """``(massa, momento em x, momento em z)`` de uma superfície (os dois lados)."""
    from aircraft.mesh import _point

    ys = np.linspace(surface.sections[0].y, surface.sections[-1].y, 41)
    mid = 0.5 * (ys[1:] + ys[:-1])
    dy = np.diff(ys)
    mirrors = (1.0, -1.0) if surface.symmetric else (1.0,)
    if surface.kind == SURFACE_VTAIL and abs(surface.position[1]) < 1e-9:
        mirrors = (1.0,)                    # deriva central: uma só
    grow = 1.0 + float(cfg.contingency)
    m = mx = mz = 0.0
    for y, h in zip(mid, dy):
        chord, offset = surface.interpolate(float(y))[:2]
        if surface.kind == SURFACE_WING:
            per_m = (2.0 * chord * cfg.skin_mass_per_area
                     + cfg.ribs_per_meter * 0.7 * THICKNESS * chord ** 2 * cfg.rib_mass_per_area + spar_kg_per_m)
        else:
            per_m = chord * cfg.tail_mass_per_area
        dm = per_m * grow * float(h)
        for mirror in mirrors:
            p = _point(surface, float(y), chord, offset, CHORD_CG, mirror)
            m, mx, mz = m + dm, mx + dm * float(p[0]), mz + dm * float(p[2])
    return m, mx, mz


def mass_change(before: Aircraft, after: Aircraft, cfg, spar_kg_per_m: float = 0.0) -> MassChange:
    """Massa vazia e CG de ``after`` a partir dos informados em ``before``.

    ``cfg``: :class:`core.config.MassBudgetConfig`."""
    rows = {}
    for sign, plane in ((-1.0, before), (1.0, after)):
        for s in plane.surfaces:
            r = rows.setdefault(s.name, np.zeros(3))
            r += sign * np.array(surface_mass(s, cfg, spar_kg_per_m))
    d = sum(rows.values(), np.zeros(3))
    m1 = float(before.empty_mass_kg)
    m2 = max(m1 + float(d[0]), 0.05 * m1)
    cg = tuple(float((m1 * c + d[k]) / m2) for k, c in ((1, before.cg_x), (2, before.cg_z)))
    return MassChange(m1, m2, (float(before.cg_x), float(before.cg_z)), cg,
                      [(n, float(r[0])) for n, r in rows.items() if abs(r[0]) > 5e-4])


def with_mass(before: Aircraft, after: Aircraft, cfg, move_cg: bool = True,
              spar_kg_per_m: float = 0.0) -> Tuple[Aircraft, MassChange]:
    """Cópia de ``after`` com massa vazia e CG atualizados.

    ``move_cg=False`` mantém o CG de ``after``: é o caso de uma otimização que
    escolheu a posição do CG (quem a atinge é o arranjo interno)."""
    change = mass_change(before, after, cfg, spar_kg_per_m)
    plane = copy.deepcopy(after)
    plane.empty_mass_kg = change.empty_after
    if move_cg:
        plane.cg_x, plane.cg_z = change.cg_after
    return plane, change


def spar_per_metre(result: Optional[object]) -> float:
    """kg por metro de envergadura da longarina dimensionada (0 sem Estrutura)."""
    spar = getattr(getattr(result, "structure", None), "spar", None)
    plane = getattr(result, "aircraft", None)
    if spar is None or plane is None:
        return 0.0
    return float(getattr(spar, "mass_kg", 0.0) or 0.0) / max(2.0 * plane.wing.sections[-1].y, 1e-6)

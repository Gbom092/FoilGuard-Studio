r"""Peso e balanceamento: CG vazio e carregado, passeio do CG e inércias.

A planilha soma momentos de cada item, :math:`x_{CG} = \sum m_i x_i / \sum m_i`.
A margem estática em cada condição é :math:`(x_{PN} - x_{CG})/\bar c`, com o
ponto neutro da polar 3D (ele não depende do CG). O limite traseiro do CG é o
que deixa a margem mínima pedida; o dianteiro sai da rotação na decolagem
(:mod:`aircraft.control_authority`), quando calculada.

Inércias: estimadas com a massa carregada pelos raios de giração
adimensionais de Roskam (Airplane Design, parte V): :math:`I_{xx} = m (b R_x/2)^2`,
:math:`I_{yy} = m (L R_y/2)^2`, :math:`I_{zz} = m ((b+L)/2 \cdot R_z/2)^2`.
Valores medidos (pêndulo bifilar) substituem a estimativa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from aircraft.geometry import Aircraft


@dataclass
class MassLine:
    name: str
    mass_kg: float
    x_m: float
    z_m: float
    payload: bool

    def to_row(self) -> Dict[str, object]:
        return {"item": self.name, "massa_kg": self.mass_kg, "x_m": self.x_m, "z_m": self.z_m,
                "carga_util": "sim" if self.payload else "não", "momento_kgm": self.mass_kg * self.x_m}


@dataclass
class LoadCase:
    name: str
    mass_kg: float
    cg_x: float
    cg_z: float
    static_margin: float

    def to_row(self) -> Dict[str, object]:
        return {"condicao": self.name, "massa_kg": self.mass_kg, "cg_x_m": self.cg_x, "cg_z_m": self.cg_z,
                "margem_estatica_%": 100 * self.static_margin}


@dataclass
class WeightBalance:
    lines: List[MassLine]
    cases: List[LoadCase]
    neutral_point: float
    mac: float
    le_mac: float                      # x do BA da corda média [m]
    aft_limit: float                   # x máximo do CG pela margem mínima
    forward_limit: float = float("nan")  # x mínimo pela rotação (preenchido depois)
    inertia: Tuple[float, float, float] = (float("nan"),) * 3
    inertia_source: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def empty(self) -> LoadCase:
        return self.cases[0]

    @property
    def loaded(self) -> LoadCase:
        return self.cases[-1]

    def pct_mac(self, x: float) -> float:
        return 100 * (x - self.le_mac) / self.mac if self.mac > 0 else float("nan")

    def summary(self) -> Dict[str, object]:
        out = {
            "massa vazia [kg]": self.empty.mass_kg,
            "massa carregada [kg]": self.loaded.mass_kg,
            "CG vazio [m] (% CMA)": f"{self.empty.cg_x:.4f} ({self.pct_mac(self.empty.cg_x):.1f} %)",
            "CG carregado [m] (% CMA)": f"{self.loaded.cg_x:.4f} ({self.pct_mac(self.loaded.cg_x):.1f} %)",
            "passeio do CG [mm]": round(1000 * (max(c.cg_x for c in self.cases) - min(c.cg_x for c in self.cases)), 2),
            "ponto neutro [m] (% CMA)": f"{self.neutral_point:.4f} ({self.pct_mac(self.neutral_point):.1f} %)",
            "margem estática vazio / carregado [%]":
                f"{100 * self.empty.static_margin:.1f} / {100 * self.loaded.static_margin:.1f}",
            "limite traseiro do CG [m]": self.aft_limit,
            "Ixx, Iyy, Izz [kg·m²]": ", ".join(f"{v:.4f}" for v in self.inertia),
            "inércias": self.inertia_source,
        }
        if math.isfinite(self.forward_limit):
            out["limite dianteiro do CG (rotação) [m]"] = self.forward_limit
        return out


def _get(item, key, default):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _tail_x(aircraft: Aircraft) -> float:
    xs = []
    for s in aircraft.surfaces:
        for sec in s.sections:
            xs.append(s.position[0] + sec.offset + sec.chord)
    return max(xs) if xs else aircraft.reference_chord * 4


def mass_lines(aircraft: Aircraft, cfg, payload_kg: float) -> List[MassLine]:
    """Planilha efetiva: a do usuário ou a padrão (vazio no CG + carga útil)."""
    lines = [MassLine(str(_get(it, "name", "item")), float(_get(it, "mass_kg", 0.0)), float(_get(it, "x_m", 0.0)),
                      float(_get(it, "z_m", 0.0)), bool(_get(it, "payload", False))) for it in cfg.items]
    if not lines:
        lines.append(MassLine("aeronave vazia", aircraft.empty_mass_kg, aircraft.cg_x, aircraft.cg_z, False))
    if payload_kg > 0 and not any(l.payload for l in lines):
        x = cfg.payload_x_m if cfg.payload_x_m != 0 else aircraft.cg_x
        lines.append(MassLine("carga útil", payload_kg, x, cfg.payload_z_m, True))
    return lines


def _cg(lines: Sequence[MassLine]) -> Tuple[float, float, float]:
    m = sum(l.mass_kg for l in lines)
    if m <= 0:
        return 0.0, float("nan"), float("nan")
    return m, sum(l.mass_kg * l.x_m for l in lines) / m, sum(l.mass_kg * l.z_m for l in lines) / m


def analyze_weight_balance(aircraft: Aircraft, cfg, neutral_point: float, payload_kg: float) -> WeightBalance:
    lines = mass_lines(aircraft, cfg, payload_kg)
    wing = aircraft.wing
    mac = wing.mean_aerodynamic_chord
    le_mac = _le_mac(aircraft)
    empty = [l for l in lines if not l.payload]
    pay = [l for l in lines if l.payload]
    cases = []

    def case(name, subset):
        m, x, z = _cg(subset)
        sm = (neutral_point - x) / mac if math.isfinite(neutral_point) and mac > 0 else float("nan")
        cases.append(LoadCase(name, m, x, z, sm))

    case("vazia", empty)
    total_pay = sum(l.mass_kg for l in pay)
    if total_pay > 0:
        for frac in (0.25, 0.5, 0.75):
            scaled = empty + [MassLine(l.name, l.mass_kg * frac, l.x_m, l.z_m, True) for l in pay]
            case(f"{int(frac * 100)} % da carga", scaled)
        case("carregada", lines)
    wb = WeightBalance(lines=lines, cases=cases, neutral_point=neutral_point, mac=mac, le_mac=le_mac,
                       aft_limit=neutral_point - cfg.min_static_margin * mac)
    wb.inertia, wb.inertia_source = inertia(aircraft, cfg, lines)
    for c in cases:
        if math.isfinite(c.static_margin) and c.static_margin < cfg.min_static_margin:
            wb.warnings.append(f"Condição '{c.name}': margem estática {100 * c.static_margin:.1f} % abaixo da "
                               f"mínima ({100 * cfg.min_static_margin:.0f} %); o CG está atrás do limite "
                               f"traseiro ({wb.aft_limit:.4f} m).")
    if not cfg.items:
        wb.warnings.append("Planilha de massas vazia: usada a massa vazia no CG da aeronave e a carga útil em "
                           "um ponto só. Preencha os itens para um passeio de CG real.")
    return wb


def _le_mac(aircraft: Aircraft) -> float:
    """x do bordo de ataque da corda média aerodinâmica (integração numérica)."""
    wing = aircraft.wing
    tip = wing.sections[-1].y
    n = 200
    num = den = 0.0
    for k in range(n):
        y = (k + 0.5) / n * tip
        c, off = wing.interpolate(y)[:2]
        num += c * c * off
        den += c * c
    return wing.position[0] + (num / den if den > 0 else 0.0)


def inertia(aircraft: Aircraft, cfg, lines: Sequence[MassLine]) -> Tuple[Tuple[float, float, float], str]:
    """Ixx, Iyy, Izz em torno do CG carregado."""
    given = [float(v) for v in cfg.inertia_kgm2]
    if all(v > 0 for v in given):
        return tuple(given), "informadas"
    m, x_cg, z_cg = _cg(lines)
    b = aircraft.reference_span
    length = cfg.fuselage_length_m if cfg.fuselage_length_m > 0 else _tail_x(aircraft) - min(
        s.position[0] for s in aircraft.surfaces) + 0.15 * aircraft.reference_chord
    rx, ry, rz = cfg.gyration_radii
    est = (m * (b * rx / 2) ** 2, m * (length * ry / 2) ** 2, m * ((b + length) / 2 * rz / 2) ** 2)
    out = tuple(g if g > 0 else e for g, e in zip(given, est))
    src = "estimadas pelos raios de giração (Roskam)"
    if any(v > 0 for v in given):
        src = "parte informada, parte estimada"
    return out, src

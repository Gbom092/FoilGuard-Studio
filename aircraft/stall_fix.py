r"""Mudanças na asa para a aeronave continuar obedecendo ao aileron no estol.

Três caminhos, cada um com uma intensidade contínua que a busca minimiza:

* **torção** (*washout*): a ponta com menos incidência, linear da raiz à ponta;
* **afilamento**: ponta mais larga com a mesma área e a linha de 25 % da corda
  no lugar, o que baixa o cl local e sobe o Reynolds da ponta;
* **perfil da ponta**: outro perfil da seção em que o aileron começa até a ponta.

Quem julga é o voo simulado do capítulo do estol, não a posição em que ele
começa: o critério é obedecer ao aileron com a assimetria de construção para
os dois lados.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from aircraft.geometry import Aircraft

TWIST, TAPER, FOIL, BOTH, TRAVEL = "torcao", "afilamento", "perfil", "combinado", "curso"
LABEL = {"atual": "Atual", TWIST: "Mais torção", TAPER: "Ponta mais larga", FOIL: "Outro perfil na ponta",
         BOTH: "Torção e ponta mais larga", TRAVEL: "Menos curso para cabrar"}


def add_washout(aircraft: Aircraft, degrees: float) -> Aircraft:
    """Tira ``degrees`` de incidência na ponta, linear a partir da raiz."""
    plane = copy.deepcopy(aircraft)
    secs = plane.wing.sections
    y0, h = secs[0].y, max(secs[-1].y - secs[0].y, 1e-9)
    for s in secs:
        s.twist = float(s.twist - degrees * (s.y - y0) / h)
    return plane


def tip_ratio(aircraft: Aircraft) -> float:
    """Corda da ponta / corda da raiz."""
    secs = aircraft.wing.sections
    return float(secs[-1].chord / secs[0].chord)


def widen_tip(aircraft: Aircraft, ratio: float) -> Aircraft:
    """Leva a razão ponta/raiz a ``ratio`` com a mesma área e a linha de 25 %."""
    plane = copy.deepcopy(aircraft)
    wing = plane.wing
    secs = wing.sections
    y0, h = secs[0].y, max(secs[-1].y - secs[0].y, 1e-9)
    old = [(s.chord, s.offset + 0.25 * s.chord) for s in secs]
    # Soma uma cunha linear: asa de bordos retos continua de bordos retos.
    wedge = ratio * secs[0].chord - secs[-1].chord
    area = aircraft.wing.area
    for s in secs:
        s.chord = float(s.chord + wedge * (s.y - y0) / h)
    k = area / wing.area
    for s, (_c, quarter) in zip(secs, old):
        s.chord = float(s.chord * k)
        s.offset = float(quarter - 0.25 * s.chord)
    return plane


def limit_nose_up(aircraft: Aircraft, travel: float) -> Aircraft:
    """Cópia com o curso do profundor (ou elevon) para cabrar em ``travel`` [°]."""
    from aircraft.rotation import elevator

    plane = copy.deepcopy(aircraft)
    ctl = elevator(plane)
    if ctl is None:
        raise ValueError("Sem profundor declarado.")
    tail = plane.horizontal_tail
    front = tail is not None and tail.position[0] + 0.5 * tail.sections[0].chord < plane.cg_x
    for s in plane.surfaces:
        for c in s.controls:
            if c.name != ctl[0]:
                continue
            if front:
                c.up_deflection, c.max_deflection = c.limit(-1.0), float(travel)
            else:
                c.up_deflection = float(travel)
    return plane


def change_tip_airfoil(aircraft: Aircraft, airfoil: str) -> Aircraft:
    """Troca o perfil das seções a partir de onde o aileron começa."""
    plane = copy.deepcopy(aircraft)
    wing = plane.wing
    ail = [c.y_start for c in wing.controls if c.antisymmetric]
    start = min(ail) if ail else 0.6 * wing.sections[-1].y
    for i, s in enumerate(wing.sections):
        if i and (s.y >= start - 1e-6 or i == len(wing.sections) - 1):
            s.airfoil = airfoil
    return plane


@dataclass
class StallTest:
    """O ensaio do estol de uma aeronave, com a assimetria para os dois lados."""

    ok: bool
    reached: bool                           # o profundor leva ao estol
    verdict: str
    bank: float
    onset: float                            # α da primeira faixa [°]
    where: float                            # |y|/(b/2) dela
    aileron: float                          # fração do aileron que sobra no α máximo
    cl_max: float


@dataclass
class Option:
    kind: str
    amount: float
    change: str
    aircraft: Aircraft
    test: StallTest
    payload: float = math.nan
    v_stall: float = math.nan
    ld_max: float = math.nan
    show: object = None
    #: Por que não usar esta opção, mesmo resolvendo o estol.
    blocked: List[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LABEL[self.kind]


@dataclass
class StallFixResult:
    current: Option
    options: List[Option] = field(default_factory=list)
    best: Optional[Option] = None
    warnings: List[str] = field(default_factory=list)
    evaluations: int = 0

    def rows(self) -> List[Dict[str, object]]:
        out = []
        for o in [self.current] + self.options:
            t = o.test
            out.append({"opção": o.label + (" ★" if o is self.best else ""), "mudança": o.change,
                        "no estol": t.verdict, "inclinação máx. [°]": t.bank,
                        "estol começa em [|y|/(b/2)]": t.where, "aileron que sobra [%]": 100 * t.aileron,
                        "CLmax": t.cl_max, "V de estol [m/s]": o.v_stall, "L/D máx.": o.ld_max,
                        "carga útil [kg]": o.payload})
        return out

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for o in [self.current] + self.options:
            t = o.test
            cost = ""
            if o is not self.current and math.isfinite(o.payload) and math.isfinite(self.current.payload):
                cost = (f"; carga {o.payload:.2f} kg ({o.payload - self.current.payload:+.2f}), L/D "
                        f"{o.ld_max:.1f} ({o.ld_max - self.current.ld_max:+.1f}), V de estol {o.v_stall:.1f} m/s "
                        f"({o.v_stall - self.current.v_stall:+.1f})")
            elif o is self.current:
                cost = f"; carga {o.payload:.2f} kg, L/D {o.ld_max:.1f}, V de estol {o.v_stall:.1f} m/s"
            name = o.label + (" (recomendada)" if o is self.best else "")
            out[name] = (f"{o.change}: {t.verdict}, inclina até {t.bank:.0f}°, estol começa em "
                         f"{t.where:.2f} de b/2{cost}").replace(".", ",")
        out["Simulações de estol"] = self.evaluations
        return out


#: Malha da busca: muitas tentativas só para achar o ponto; quem fecha o
#: veredito é a malha da análise.
DRAFT_SPAN, DRAFT_CHORD = 30, 8


def draft(aircraft: Aircraft) -> Aircraft:
    """Cópia com a asa em malha mais leve, para a busca."""
    plane = copy.deepcopy(aircraft)
    wing = plane.wing
    wing.n_span, wing.n_chord = min(int(wing.n_span), DRAFT_SPAN), min(int(wing.n_chord), DRAFT_CHORD)
    return plane


def smallest(make: Callable[[float], Tuple[Aircraft, StallTest]], low: float, high: float, step: float,
             cancelled: Callable[[], bool] = lambda: False):
    """Menor intensidade que passa no ensaio: testa o topo (e, se ele falha,
    75 % e 50 % da faixa: exagerar também pode piorar) e depois bisseca.

    Devolve ``(intensidade, aeronave, ensaio)`` ou ``None``."""
    top = high
    for part in (1.0, 0.75, 0.5):
        high = low + part * (top - low)
        plane, test = make(high)
        if test.ok:
            break
        if cancelled():
            return None
    else:
        return None
    best = (high, plane, test)
    n_lo, n_hi = 0, max(int(round((high - low) / step)), 1)
    while n_hi - n_lo > 1 and not cancelled():
        mid = (n_lo + n_hi) // 2
        plane, test = make(low + mid * step)
        if test.ok:
            n_hi, best = mid, (low + mid * step, plane, test)
        else:
            n_lo = mid
    return best

r"""Dimensionamento e otimização das superfícies de comando (asa e empenagem).

Para uma asa e uma empenagem dadas, escolhe a **corda móvel**, o **trecho da
envergadura** e o **curso** de aileron, profundor e leme: a menor superfície
(e o menor servo) que ainda cumpre os requisitos de pilotagem.

Mapa de eficácia
----------------

O VLM é linear na deflexão, e a deflexão entra só no lado direito do sistema.
Então o efeito de um comando que vai de :math:`y_1` a :math:`y_2` é a **soma**
dos efeitos dos trechos dele. Cada superfície é dividida em trechos estreitos;
para algumas posições da dobradiça resolve-se uma deflexão unitária por
trecho. O resultado é uma tabela (dobradiça × trecho) de CL, Cm, Cl e Cn por
radiano, e qualquer candidato é uma soma e uma interpolação: milhares por
segundo, sem perder a física do VLM (downwash, efeito de ponta, a asa
reagindo à empenagem). O escolhido é conferido depois, resolvido por inteiro.

Eficácia real do flape
----------------------

O escoamento potencial superestima um flape simples. O fator
:func:`plain_flap_factor` reduz a eficácia com a deflexão e com a corda móvel;
com polares defletidas do XFOIL disponíveis, entra o fator delas.

Requisitos
----------

======================  =====================================================
Profundor               :math:`\ddot\theta` mínima em torno do trem em V_R e
                        trimagem do voo lento ao rápido com sobra de curso
Aileron                 tempo máximo para 30° de inclinação na aproximação e
                        distância até a ponta (estol e guinada adversa)
Leme                    vento de través na rotação com sobra de curso
Todos                   torque de charneira dentro do servo
======================  =====================================================

Elevon (asa voadora)
--------------------

Sem empenagem horizontal, uma só superfície na asa arfa (os dois lados juntos)
e rola (lados opostos). O curso é dividido: :math:`\delta_e + \delta_a \le
\delta_{max}`, para os dois comandos cheios caberem juntos no batente. O
dimensionamento escolhe a corda, o trecho, o curso total e a divisão, e cumpre
de uma vez os requisitos do profundor e os do aileron. Duas diferenças físicas
em relação à cauda entram na conta:

* defletir para cabrar tira sustentação da própria asa, e a aeronave compensa
  com mais α. Com CL constante, o momento útil é o em torno do **ponto
  neutro**: :math:`C_{m\delta} + SM\,C_{L\delta}`;
* o rolamento parte da deflexão que já está trimando a aproximação, onde o
  flape rende menos, e o servo é dimensionado para o curso total.

Na geometria o elevon são dois comandos no mesmo trecho, um simétrico e um
antissimétrico; a malha soma as duas deflexões.

Tamanho da empenagem
--------------------

Quando nenhum comando cumpre os requisitos, :func:`resize_tail` procura a menor
mudança de área da empenagem (mesma forma e mesmo ponto de 1/4 da corda da
raiz) que resolve. Os dois sentidos são testados, porque os efeitos são
opostos:

* **horizontal**: área maior dá mais momento para rodar e trimar;
* **deriva**: área maior aumenta o leme e, mais ainda, a tendência de apontar
  para o vento. No través a deriva menor é que ajuda, e quem segura a redução
  é a estabilidade direcional mínima (:math:`C_{n\beta}`).

O momento de charneira vem da mesma tabela: a carga dos painéis atrás da
dobradiça, por α e por δ. As contas de rotação e de trimagem seguem
:mod:`aircraft.control_authority`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_HTAIL, SURFACE_VTAIL, SURFACE_WING, Aircraft, ControlSurface
from core.logging_setup import get_logger

logger = get_logger(__name__)

G = 9.80665
NM_TO_KGFCM = 100.0 / 9.80665
ROLES = ("roll", "pitch", "yaw")
ROLE_LABEL = {"roll": "aileron", "pitch": "profundor", "yaw": "leme", "elevon": "elevon"}
GOOD_ROLES_MSG = "Escolha ao menos um comando para dimensionar."
ELEVON_TAIL_MSG = ("O elevon é para asa voadora, e esta aeronave tem empenagem horizontal. Em Arfagem e rolamento, "
                   "escolha Automático ou Aileron e profundor, ou tire a empenagem na Geometria.")
ROLE_KIND = {"roll": SURFACE_WING, "pitch": SURFACE_HTAIL, "yaw": SURFACE_VTAIL,
             "elevon": SURFACE_WING}
#: Os dois comandos que formam o elevon na geometria: (simétrico, antissimétrico).
ELEVON_NAMES = ("elevon_arfagem", "elevon_rolagem")
#: Malha do mapa. A resposta do VLM é contínua na posição da dobradiça
#: (:func:`aircraft.mesh.hinge_share`), então não precisa de borda em cima dela.
MAP_CHORD_PANELS = 8
MAP_SEGMENTS = 12
MAP_RATIOS = (0.12, 0.18, 0.25, 0.33, 0.42, 0.50)


def plain_flap_factor(delta_deg: float, flap_ratio: float) -> float:
    r"""Eficácia de um flape simples em relação à do perfil fino.

    Aproximação para fresta vedada: perto de 0,85 em deflexões pequenas
    (camada limite na dobradiça e no bordo de fuga), caindo depois de uns 12°
    quando o escoamento começa a separar no lado de sucção, mais cedo quanto
    maior a corda móvel. É uma curva de projeto, não um ensaio: com polares
    defletidas do XFOIL, use o fator delas.
    """
    d = abs(float(delta_deg))
    knee = 14.0 - 10.0 * (float(np.clip(flap_ratio, 0.1, 0.5)) - 0.25)
    drop = 0.022 * max(0.0, d - knee)
    return float(np.clip(0.85 - drop, 0.45, 0.85))


def time_to_bank(croll: float, clp: float, ixx: float, rho: float, speed: float, area: float, span: float,
                 bank_deg: float = 30.0) -> Tuple[float, float]:
    """``(tempo até a inclinação [s], pb/2V)`` com o comando dando ``croll`` de Cl."""
    helix = croll / max(abs(clp), 1e-9)
    p = helix * 2.0 * speed / span
    q = 0.5 * rho * speed ** 2
    tau = ixx / max(abs(clp) * q * area * span * span / (2 * speed), 1e-12)
    if p < 1e-9:
        return 99.0, 0.0
    # φ(t) = p·(t − τ(1 − e^{−t/τ})), resposta de 1ª ordem.
    target = math.radians(bank_deg) / p
    t = target + tau
    for _ in range(12):
        f = t - tau * (1 - math.exp(-t / tau)) - target
        t = max(t - f / max(1 - math.exp(-t / tau), 1e-6), 1e-6)
    return t, helix


def aircraft_roll_time(aircraft: Aircraft, polar, mass: float, flight, rho: float) -> float:
    """Tempo para 30° [s] na aproximação com o aileron ou elevon todo; ``inf`` sem ele.

    A mesma conta do dimensionamento, sobre a geometria pronta. ``flight``:
    :class:`core.config.FlightConfig`."""
    from aircraft.controls import ControlAnalyzer
    from aircraft.lateral import LateralAnalyzer

    moving = [c for c in aircraft.wing.controls if c.antisymmetric]
    if not moving or not math.isfinite(polar.cl_max) or polar.cl_max <= 0:
        return math.inf
    c = max(moving, key=lambda k: (k.y_end - k.y_start) * (1 - k.hinge_chord))
    s, b = aircraft.reference_area, aircraft.reference_span
    v = flight.approach_factor * math.sqrt(2 * mass * G / (rho * s * polar.cl_max))
    need = polar.cl_max / flight.approach_factor ** 2
    pts = sorted(polar.usable(), key=lambda p: p.cl)
    alpha = float(np.interp(need, [p.cl for p in pts], [p.alpha for p in pts]))
    ratio = 1.0 - c.hinge_chord

    def eff(angle: float) -> float:
        return math.radians(angle) * plain_flap_factor(angle, ratio)

    throw = eff(c.max_deflection)
    if _elevon_pair(aircraft.wing) is not None:     # em cima da deflexão que trima
        t0 = float(np.interp(need, [p.cl for p in pts], [getattr(p, "deflection", 0.0) or 0.0 for p in pts]))
        throw = 0.5 * (eff(t0 + c.max_deflection) - eff(t0 - c.max_deflection))
    an = ControlAnalyzer(aircraft)
    cld = abs(an.derivative(c.name, alpha).croll_delta)
    clp = LateralAnalyzer(aircraft, mesh=an.mesh).evaluate(alpha).cl_p
    ixx = float(flight.inertia_kgm2[0]) or mass * (b * float(flight.gyration_radii[0]) / 2) ** 2
    return time_to_bank(cld * max(throw, 0.0), clp, ixx, rho, v, s, b)[0]


def _pin_controls(surface) -> None:
    """Seções extras nas pontas dos comandos, para a malha terminar ali."""
    from aircraft.geometry import Section

    ys = {round(s.y, 6) for s in surface.sections}
    for c in list(surface.controls):
        for y in (c.y_start, c.y_end):
            if round(y, 6) in ys or not surface.sections[0].y < y < surface.sections[-1].y:
                continue
            chord, offset, twist, foil, _b, _f = surface.interpolate(y)
            left = max((s for s in surface.sections if s.y < y), key=lambda s: s.y)
            surface.sections.append(Section(y=float(y), chord=chord, offset=offset, twist=twist,
                                            dihedral=left.dihedral, airfoil=foil))
            ys.add(round(y, 6))
    surface.sections.sort(key=lambda s: s.y)


# --------------------------------------------------------------------------- #
@dataclass
class ControlDesign:
    """Um comando candidato, em frações da corda e da semienvergadura."""

    role: str
    flap_ratio: float           # corda móvel / corda local
    y0: float                   # início [fração da envergadura da superfície]
    y1: float                   # fim
    deflection: float           # curso [°] (no elevon, o total)
    roll: float = 0.0           # elevon: parte do curso para rolar [°]; o resto arfa
    down: float = 0.0           # curso de arfagem para picar [°]; 0 = igual ao de cabrar

    @property
    def pitch(self) -> float:
        """Curso disponível para arfar [°]."""
        return self.deflection - self.roll if self.role == "elevon" else self.deflection

    @property
    def pitch_down(self) -> float:
        """Curso para picar [°]."""
        return self.down if self.down > 0 else self.pitch

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return self.flap_ratio, self.y0, self.y1, self.deflection


@dataclass
class Check:
    """Um requisito e o quanto o comando entrega."""

    role: str
    name: str
    value: float
    target: float
    unit: str
    higher_is_better: bool
    ok: bool

    @property
    def usage(self) -> float:
        """Fração do requisito consumida: ≤ 1 cumpre."""
        if self.higher_is_better:
            return self.target / self.value if self.value > 1e-9 else 9.99
        return self.value / self.target if self.target > 1e-9 else (0.0 if self.value <= 1e-9 else 9.99)

    @property
    def shortfall(self) -> float:
        """Quanto falta, em fração do limite (≤ 0 cumpre). Continua crescendo
        longe da meta, para o otimizador sempre saber para onde melhorar."""
        d = self.target - self.value if self.higher_is_better else self.value - self.target
        v = d / max(abs(self.target), 1e-9)
        return min(v, 1e6) if math.isfinite(v) else 1e6

    def to_row(self) -> Dict[str, object]:
        return {"comando": ROLE_LABEL[self.role], "requisito": self.name, "valor": self.value,
                "limite": ("≥ " if self.higher_is_better else "≤ ") + f"{self.target:.3g}", "unidade": self.unit,
                "uso do limite [%]": 100 * self.usage, "cumpre": "sim" if self.ok else "não"}


@dataclass
class Requirements:
    """Condição de projeto e metas (SI, graus)."""

    mass: float
    cg_x: float
    cg_z: float
    rho: float
    v_stall: float
    v_rotation: float
    v_approach: float
    v_max: float
    v_hinge: float
    inertia: Tuple[float, float, float]
    gear_x: float
    ground_height: float
    ground_alpha: float
    thrust_vr: float
    thrust_line_z: float
    rotation_accel: float = 10.0
    roll_time_30: float = 1.3
    crosswind: float = 3.0
    max_usage: float = 0.75
    servo_kgfcm: float = 0.0            # 0 = sem limite
    hinge_factor: float = 1.5           # FS × relação de braços × fator viscoso
    alpha_hinge: float = 10.0
    roll_helix: float = 0.0             # pb/2V mínimo (0 = não exige)
    cn_beta_min: float = 0.0            # estabilidade direcional mínima [/rad] (0 = não exige)
    friction: float = 0.05
    #: Profundor e estol: ``""`` (não exige), ``alcanca`` (com o curso leva a
    #: aeronave ao CLmax) ou ``evita`` (o curso acaba 1° antes dele).
    stall_reach: str = ""
    #: Outras condições de carga para a trimagem: ``(massa, x do CG)``.
    extra_cases: Tuple[Tuple[float, float], ...] = ()
    #: Derrapagem ao rolar com o curso todo [°]; 0 não exige do leme.
    sideslip_max: float = 0.0


@dataclass
class SurfaceMap:
    """Resposta por radiano de cada trecho, por posição da dobradiça."""

    role: str
    surface_index: int
    span: float
    edges: np.ndarray                    # frações da envergadura da superfície
    ratios: np.ndarray                   # corda móvel / corda
    resp: Dict[str, np.ndarray]          # nome -> (n_ratio, n_seg), por rad
    area: np.ndarray                     # (n_ratio, n_seg) área móvel [m²]
    #: Momento de charneira por q, por trecho: H/q = h0 + ha·α + hd·δ (α em °, δ em rad)
    h0: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    ha: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    hd: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def _cover(self, y0: float, y1: float) -> np.ndarray:
        lo, hi = self.edges[:-1], self.edges[1:]
        return np.clip((np.minimum(hi, y1) - np.maximum(lo, y0)) / (hi - lo), 0.0, 1.0)

    def _row(self, table: np.ndarray, ratio: float) -> np.ndarray:
        r = float(np.clip(ratio, self.ratios[0], self.ratios[-1]))
        k = int(np.clip(np.searchsorted(self.ratios, r) - 1, 0, len(self.ratios) - 2))
        f = (r - self.ratios[k]) / (self.ratios[k + 1] - self.ratios[k])
        return (1 - f) * table[k] + f * table[k + 1]

    def derivative(self, name: str, d: ControlDesign) -> float:
        return float(self._row(self.resp[name], d.flap_ratio) @ self._cover(d.y0, d.y1))

    def moving_area(self, d: ControlDesign) -> float:
        return float(self._row(self.area, d.flap_ratio) @ self._cover(d.y0, d.y1))

    def hinge(self, d: ControlDesign, alpha: float) -> float:
        """|H|/q de um lado, no pior sinal da deflexão."""
        cov = self._cover(d.y0, d.y1)
        base = float((self._row(self.h0, d.flap_ratio) + alpha * self._row(self.ha, d.flap_ratio)) @ cov)
        dlt = math.radians(d.deflection) * float(self._row(self.hd, d.flap_ratio) @ cov)
        return abs(base) + abs(dlt)


# --------------------------------------------------------------------------- #
def _segmented(aircraft: Aircraft, index: int, antisymmetric: bool, ratio: float, segments: int) -> Tuple[Aircraft, np.ndarray]:
    """Cópia só com trechos estreitos na superfície ``index``."""
    plane = copy.deepcopy(aircraft)
    for s in plane.surfaces:
        s.controls = []
    surf = plane.surfaces[index]
    surf.n_chord = MAP_CHORD_PANELS
    surf.n_span = max(int(surf.n_span), segments)
    y0, y1 = float(surf.sections[0].y), float(surf.sections[-1].y)
    st = surf.span_stations(_mesh_span(surf))
    # Trechos sobre bordas da malha: um trecho cobre faixas inteiras.
    pick = np.unique(np.round(np.linspace(0, len(st) - 1, segments + 1)).astype(int))
    edges = st[pick]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        surf.controls.append(ControlSurface(name=f"seg{k:02d}", hinge_chord=1.0 - ratio, y_start=float(a),
                                            y_end=float(b), antisymmetric=antisymmetric, max_deflection=30.0))
    return plane, (edges - y0) / max(y1 - y0, 1e-9)


def _mesh_span(surface) -> int:
    from aircraft.mesh import _limited_span_panels

    return _limited_span_panels(surface)[0]


def _hinge_force(mesh, sol, ci: int, side: float, frac: np.ndarray, point: np.ndarray) -> float:
    """Momento de charneira por pressão dinâmica [m³] de um lado do comando."""
    sel = mesh.control_masks[ci] & (mesh.strip_side[mesh.strip] == side)
    if not np.any(sel):
        return 0.0
    arm = point[sel] - mesh.control_hinge_points[ci][sel]
    return 2.0 * float(np.sum(np.cross(arm, sol.panel_force[sel] * frac[sel, None]) * mesh.control_hinges[ci][sel]))


def _behind_hinge(mesh, ci: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fração de cada painel atrás da dobradiça e onde a força dela age
    (o mesmo tratamento de :func:`aircraft.hinge.analyze_hinge`)."""
    mid = 0.5 * (mesh.vortex_a + mesh.vortex_b)
    hpts = mesh.control_hinge_points[ci]
    q = mesh.corners
    le, te = 0.5 * (q[:, 0] + q[:, 1]), 0.5 * (q[:, 2] + q[:, 3])
    d = te - le
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    unit = d / length[:, None]
    behind = np.einsum("ij,ij->i", te - hpts, unit)
    frac = np.clip(behind / length, 0.0, 1.0)
    point = np.where((frac < 1.0)[:, None], hpts + 0.5 * behind[:, None] * unit, mid)
    return frac, point


def _light(aircraft: Aircraft, index: int) -> Aircraft:
    """Malha mais leve nas superfícies que só interferem na ``index``."""
    plane = copy.deepcopy(aircraft)
    for i, s in enumerate(plane.surfaces):
        if i != index:
            s.n_span, s.n_chord = min(int(s.n_span), 30), min(int(s.n_chord), 8)
    return plane


def build_map(aircraft: Aircraft, role: str, alpha: float, ground_height: Optional[float] = None,
              ratios: Sequence[float] = MAP_RATIOS, segments: int = MAP_SEGMENTS,
              cancelled: Callable[[], bool] = lambda: False) -> Optional[SurfaceMap]:
    """Mapa de eficácia do comando ``role``; ``None`` se não houver superfície."""
    index = next((i for i, s in enumerate(aircraft.surfaces) if s.kind == ROLE_KIND[role]), None)
    if index is None:
        return None
    aircraft = _light(aircraft, index)
    if role == "elevon":
        # O mapa simétrico dá arfagem, sustentação e charneira; o antissimétrico,
        # rolamento e guinada.
        both = _wing_map(aircraft, index, False, alpha, ground_height, ratios, segments, cancelled)
        if both is None or ground_height is not None:
            return both                 # em efeito solo só a arfagem interessa
        anti = _wing_map(aircraft, index, True, alpha, None, ratios, segments, cancelled)
        if anti is None:
            return None
        both.resp.update({k: anti.resp[k] for k in ("Cl", "Cn", "CY")})
        return both
    return _wing_map(aircraft, index, role == "roll", alpha, ground_height, ratios, segments, cancelled, role)


def _wing_map(aircraft: Aircraft, index: int, antisymmetric: bool, alpha: float, ground_height, ratios, segments,
              cancelled, role: str = "elevon") -> Optional[SurfaceMap]:
    """Mapa de uma superfície com deflexão simétrica ou antissimétrica."""
    from aircraft.controls import ControlAnalyzer
    from aircraft.mesh import build_mesh

    names = ("CL", "Cm", "Cl", "Cn", "CY")
    n_r = len(ratios)
    out: Dict[str, np.ndarray] = {}
    area = h0 = ha = hd = None
    edges = None
    step = 2.0
    for r, ratio in enumerate(ratios):
        if cancelled():
            return None
        plane, edges = _segmented(aircraft, index, antisymmetric, ratio, segments)
        mesh = build_mesh(plane)
        an = ControlAnalyzer(plane, mesh=mesh, ground_height=ground_height)
        n_s = len(edges) - 1
        if area is None:
            out = {n: np.zeros((n_r, n_s)) for n in names}
            area, h0, ha, hd = (np.zeros((n_r, n_s)) for _ in range(4))
        base0, base1 = an.solver.solve(alpha), an.solver.solve(alpha + 4.0)
        for k in range(n_s):
            ci = mesh.control_index(f"seg{k:02d}")
            p = an.solver.solve(alpha, deflections={f"seg{k:02d}": step})
            rad = math.radians(step)
            # Convenção padrão (Cl e Cn trocam de sinal em relação à geometria).
            out["CL"][r, k] = (p.cl - base0.cl) / rad
            out["Cm"][r, k] = (p.cm - base0.cm) / rad
            out["Cl"][r, k] = -(p.croll - base0.croll) / rad
            out["Cn"][r, k] = -(p.cn - base0.cn) / rad
            out["CY"][r, k] = (p.cy - base0.cy) / rad
            area[r, k] = sum(mesh.control_strip_area[ci].values())
            frac, point = _behind_hinge(mesh, ci)
            hb = _hinge_force(mesh, base0, ci, 1.0, frac, point)
            hb1 = _hinge_force(mesh, base1, ci, 1.0, frac, point)
            ha[r, k] = (hb1 - hb) / 4.0
            h0[r, k] = hb - ha[r, k] * alpha
            # Charneira com o comando inteiro defletido: a do próprio trecho
            # domina; a dos vizinhos entra pela solução de curso inteiro abaixo.
            hd[r, k] = (_hinge_force(mesh, p, ci, 1.0, frac, point) - hb) / rad
        full = an.solver.solve(alpha, deflections={f"seg{k:02d}": step for k in range(n_s)})
        for k in range(n_s):
            ci = mesh.control_index(f"seg{k:02d}")
            frac, point = _behind_hinge(mesh, ci)
            hd[r, k] = (_hinge_force(mesh, full, ci, 1.0, frac, point) - (h0[r, k] + ha[r, k] * alpha)) \
                / math.radians(step)
    surf = aircraft.surfaces[index]
    span = float(surf.sections[-1].y - surf.sections[0].y)
    return SurfaceMap(role, index, span, np.asarray(edges, float), np.asarray(ratios, float), out, area, h0, ha, hd)


def scale_tail(aircraft: Aircraft, index: int, k: float) -> Aircraft:
    """Cópia com a área da superfície ``index`` multiplicada por ``k``.

    A forma não muda (corda e envergadura por √k; num endplate, só a altura,
    por k), o ponto de 1/4 da corda da
    raiz fica no lugar (o braço de cauda também) e as medidas saem em
    milímetros inteiros. Derivas presas nas pontas da horizontal acompanham.
    """
    plane = copy.deepcopy(aircraft)
    if abs(k - 1.0) < 1e-9:
        return plane
    surf = plane.surfaces[index]
    f = g = math.sqrt(k)
    if surf.kind == SURFACE_VTAIL and tip_fin(plane) == index:
        # Endplate: só a altura muda. Com a corda maior que a da ponta ele
        # passaria do bordo de fuga e o vórtice de ponta da asa cairia dentro
        # da malha dele, o que estraga a solução do VLM.
        f, g = k, 1.0
    root, tip = float(surf.sections[0].chord), float(surf.sections[-1].y)
    old_y = [float(q.y) for q in surf.sections]
    y0 = old_y[0]
    for q in surf.sections:
        q.y = round(y0 + (q.y - y0) * f, 3)
        q.chord, q.offset = round(q.chord * g, 4 if g == 1.0 else 3), round(q.offset * f, 3)
    new_y = [float(q.y) for q in surf.sections]
    for c in surf.controls:
        c.y_start, c.y_end = (float(np.interp(v, old_y, new_y)) for v in (c.y_start, c.y_end))
    x, y, z = surf.position
    surf.position = (round(x - 0.25 * (surf.sections[0].chord - root), 4), y, z)
    if surf.kind == SURFACE_HTAIL:
        for other in plane.surfaces:
            oy = float(other.position[1])
            if other.kind == SURFACE_VTAIL and abs(abs(oy) - tip) < 0.01:
                other.position = (other.position[0], math.copysign(new_y[-1], oy), other.position[2])
    plane.validate()
    return plane


SIDE_LABEL = {"both": "centrado na asa", "up": "para cima", "down": "para baixo"}


def tip_fin(aircraft: Aircraft) -> Optional[int]:
    """Índice do endplate (superfície vertical na ponta da asa), se houver."""
    wing = aircraft.wing
    tip = wing.position[1] + wing.sections[-1].y
    return next((i for i, s in enumerate(aircraft.surfaces) if s.kind == SURFACE_VTAIL
                 and abs(abs(s.position[1]) - tip) < 0.03 * tip), None)


def endplates(aircraft: Aircraft, height: float, side: str = "both", airfoil: str = "NACA0009") -> List[object]:
    """Par de endplates retangulares, com a corda da ponta da asa.

    ``side``: ``both`` (metade para cima, metade para baixo), ``up`` ou
    ``down``. O centrado é uma superfície só, com o leme de ponta a ponta."""
    from aircraft.winglet import WingletDesign, winglet_surfaces

    out = winglet_surfaces(aircraft, WingletDesign("up" if side == "both" else side, height, airfoil=airfoil,
                                                   family="endplate"))
    if side == "both":
        for s in out:
            x, y, z = s.position
            t = math.radians(s.tilt)
            s.position = (x, y - 0.5 * height * math.sin(t), z - 0.5 * height * math.cos(t))
            s.n_span = 6                    # par: uma borda da malha cai no plano da asa
    used = {s.name for s in aircraft.surfaces}
    for s in out:
        s.name = "endplate" if "endplate" not in used else "endplate do leme"
    return out


def with_endplates(aircraft: Aircraft, height: float, side: str = "both", airfoil: str = "NACA0009") -> Aircraft:
    plane = copy.deepcopy(aircraft)
    plane.surfaces.extend(endplates(plane, height, side, airfoil))
    plane.validate()
    return plane


def fit_endplates(aircraft: Aircraft, req: Requirements, polar_curve, bounds: Dict[str, "SizingBounds"], roll_role: str,
                  heights: Tuple[float, float], sides: Sequence[str] = ("both",), airfoil: str = "NACA0009",
                  step: float = 0.01, effectiveness=None, coeffs=None, cancelled=lambda: False,
                  message=lambda _m: None) -> Tuple[float, str, bool]:
    """Menor altura de endplate cujo leme cumpre os requisitos: ``(altura, lado, cumpre?)``.

    Bisseção na altura, com a asa em malha leve; o dimensionamento final roda
    depois na malha da aeronave."""
    from aircraft.stall_fix import draft

    light = draft(aircraft)
    first = ControlSizer(light, req, polar_curve, (roll_role,), effectiveness, coeffs, cancelled, lambda _m: None)
    if cancelled() or roll_role not in first.maps:
        return heights[1], sides[0], False
    first.set_roll(first.optimize(roll_role, bounds[roll_role]))

    def works(h: float, side: str) -> bool:
        message(f"Endplate {SIDE_LABEL[side]} de {1000 * h:.0f} mm")
        sz = ControlSizer(with_endplates(light, h, side, airfoil), req, polar_curve, ("yaw",), effectiveness, coeffs,
                          cancelled, lambda _m: None)
        if cancelled() or "yaw" not in sz.maps:
            return False
        sz.roll_moments = first.roll_moments
        cs = sz.checks(sz.optimize("yaw", bounds["yaw"]))
        worst[side] = max(c.shortfall for c in cs)
        return all(c.ok for c in cs)

    n_lo, n_hi = (int(round(h / step)) for h in heights)
    best: Optional[Tuple[int, str]] = None
    worst: Dict[str, float] = {}            # quanto falta em cada lado, no último teste
    for side in sides:
        lo, hi = n_lo, n_hi if best is None else best[0] - 1
        if hi < lo or cancelled() or not works(hi * step, side):
            continue
        if works(lo * step, side):
            best = (lo, side)
            break
        while hi - lo > 1 and not cancelled():
            mid = (lo + hi) // 2
            if works(mid * step, side):
                hi = mid
            else:
                lo = mid
        best = (hi, side)
    if best is None:
        return n_hi * step, min(worst, key=worst.get) if worst else sides[0], False
    return best[0] * step, best[1], True


def apply_designs(aircraft: Aircraft, maps: Dict[str, SurfaceMap], designs: Dict[str, ControlDesign],
                  tail: Optional[Dict[str, "TailChange"]] = None, added: Sequence[object] = ()) -> Aircraft:
    """Cópia da aeronave com os comandos novos (mantém nome e ganho dos
    existentes; os outros comandos da superfície não mudam). ``tail`` muda
    antes o tamanho das empenagens dos comandos pedidos; ``added`` são os
    endplates criados, que entram junto com o leme."""
    plane = copy.deepcopy(aircraft)
    if added and "yaw" in designs:
        if len(plane.surfaces) != maps["yaw"].surface_index:
            raise ValueError("As superfícies da aeronave mudaram desde o dimensionamento. Rode de novo.")
        plane.surfaces.extend(copy.deepcopy(list(added)))
    for role in designs:
        t = (tail or {}).get(role)
        if t is not None and abs(t.factor - 1.0) > 1e-9:
            surf = plane.surfaces[maps[role].surface_index]
            if surf.kind != ROLE_KIND[role] or abs(surf.area - t.area_before) > 1e-6:
                raise ValueError(f"A empenagem do {ROLE_LABEL[role]} mudou desde o dimensionamento. Rode de novo.")
            plane = scale_tail(plane, maps[role].surface_index, t.factor)
    for role, d in designs.items():
        m = maps[role]
        surf = plane.surfaces[m.surface_index]
        if surf.kind != ROLE_KIND[role] or abs(surf.sections[-1].y - surf.sections[0].y - m.span) > 1e-6:
            raise ValueError(f"A superfície do {ROLE_LABEL[role]} mudou desde o dimensionamento. Rode de novo.")
        y0 = float(surf.sections[0].y)
        if role == "elevon":
            _place_elevon(plane, surf, d, y0, m.span, _travels(m, d))
            continue
        same = [c for c in surf.controls if c.antisymmetric == (role == "roll")]
        old = max(same, key=lambda k: (k.y_end - k.y_start) * (1 - k.hinge_chord)) if same else None
        used = {c.name for s in plane.surfaces for c in s.controls if c is not old}
        name = old.name if old is not None else ROLE_LABEL[role]
        while old is None and name in used:
            name += "_2"
        new = ControlSurface(name=name, hinge_chord=round(1.0 - d.flap_ratio, 4), y_start=round(y0 + d.y0 * m.span, 5),
                             y_end=min(round(y0 + d.y1 * m.span, 5), float(surf.sections[-1].y)),
                             antisymmetric=role == "roll", gain=old.gain if old is not None else 1.0,
                             max_deflection=round(d.deflection, 2))
        if role == "pitch":
            new.max_deflection, new.up_deflection = _travels(m, d)
        if old is not None:
            surf.controls[surf.controls.index(old)] = new
        else:
            surf.controls.append(new)
    plane.validate()
    return plane


def _elevon_pair(surf) -> Optional[Tuple[ControlSurface, ControlSurface]]:
    """(simétrico, antissimétrico) no mesmo trecho e na mesma dobradiça."""
    for a in surf.controls:
        for b in surf.controls:
            if not a.antisymmetric and b.antisymmetric and max(
                    abs(a.y_start - b.y_start), abs(a.y_end - b.y_end), abs(a.hinge_chord - b.hinge_chord)) < 1e-6:
                return a, b
    return None


def _travels(m: SurfaceMap, d: ControlDesign) -> Tuple[float, float]:
    """``(curso, curso para cima)`` da geometria: cabrar sobe o bordo de fuga
    quando a superfície fica atrás do CG e desce num canard."""
    if d.pitch_down == d.pitch:
        return round(d.pitch, 2), 0.0
    up, down = (d.pitch, d.pitch_down) if m.derivative("Cm", d) < 0 else (d.pitch_down, d.pitch)
    return round(down, 2), round(up, 2)


def _place_elevon(plane: Aircraft, surf, d: ControlDesign, y0: float, span: float,
                  travels: Tuple[float, float]) -> None:
    """Põe o elevon na asa, no lugar dos comandos que ocupam o mesmo trecho."""
    start = round(y0 + d.y0 * span, 5)
    end = min(round(y0 + d.y1 * span, 5), float(surf.sections[-1].y))
    pair = _elevon_pair(surf)
    names = tuple(c.name for c in pair) if pair else ELEVON_NAMES
    surf.controls = [c for c in surf.controls
                     if not (pair and any(c is p for p in pair)) and (c.y_end <= start + 1e-6 or c.y_start >= end - 1e-6)]
    used = {c.name for s in plane.surfaces for c in s.controls}
    for name, anti, travel, up in ((names[0], False, travels[0], travels[1]), (names[1], True, d.roll, 0.0)):
        while name in used:
            name += "_2"
        used.add(name)
        surf.controls.append(ControlSurface(name=name, hinge_chord=round(1.0 - d.flap_ratio, 4), y_start=start,
                                            y_end=end, antisymmetric=anti, gain=1.0,
                                            max_deflection=round(travel, 2), up_deflection=round(up, 2)))


# --------------------------------------------------------------------------- #
@dataclass
class SizingBounds:
    flap_ratio: Tuple[float, float] = (0.18, 0.42)
    y0: Tuple[float, float] = (0.0, 0.0)
    y1: Tuple[float, float] = (1.0, 1.0)
    deflection: Tuple[float, float] = (15.0, 25.0)
    #: Elevon: fração do curso total reservada para rolar.
    roll_share: Tuple[float, float] = (0.25, 0.70)


@dataclass
class TailChange:
    """Mudança de tamanho de uma empenagem e o compromisso que levou a ela."""

    role: str
    factor: float                       # área nova / atual
    area_before: float                  # [m²]
    area_after: float
    solved: bool
    #: Uma linha por área testada: fator e uso de cada requisito.
    trials: List[Dict[str, float]] = field(default_factory=list)
    margin_before: float = math.nan     # margem estática (horizontal) ou Cnβ (deriva)
    margin_after: float = math.nan

    @property
    def label(self) -> str:
        return "empenagem horizontal" if self.role == "pitch" else "deriva"


@dataclass
class SizingResult:
    aircraft: Aircraft
    requirements: Requirements
    original: Optional[Aircraft] = None
    designs: Dict[str, ControlDesign] = field(default_factory=dict)
    checks: List[Check] = field(default_factory=list)
    before: Dict[str, ControlDesign] = field(default_factory=dict)
    before_checks: List[Check] = field(default_factory=list)
    maps: Dict[str, SurfaceMap] = field(default_factory=dict)
    torque: Dict[str, float] = field(default_factory=dict)           # kgf·cm
    area: Dict[str, float] = field(default_factory=dict)             # m²
    before_torque: Dict[str, float] = field(default_factory=dict)
    before_area: Dict[str, float] = field(default_factory=dict)
    sweeps: Dict[str, dict] = field(default_factory=dict)
    verification: List[Dict[str, object]] = field(default_factory=list)
    evaluations: int = 0
    tail: Dict[str, TailChange] = field(default_factory=dict)
    #: Endplates criados para o leme (superfícies a acrescentar) e o tamanho.
    added: List[object] = field(default_factory=list)
    endplate: Dict[str, float] = field(default_factory=dict)
    #: Derrapagem ao rolar com o curso todo: sem leme e com ele [°].
    sideslip: Tuple[float, float] = (math.nan, math.nan)
    max_crosswind: float = math.nan      # través que o leme novo segura [m/s]
    #: Elevon: margem estática e CL que a trimagem tira na aproximação.
    elevon_info: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    eff_source: str = "curva de projeto para flape simples (sem polares defletidas)"

    @property
    def feasible(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def geometry_rows(self) -> List[Dict[str, object]]:
        rows = []
        for role, d in self.designs.items():
            b = self.before.get(role)
            span = self.maps[role].span
            t = self.tail.get(role)
            old = span
            if t is not None and t.factor != 1.0:
                now = self.aircraft.surfaces[self.maps[role].surface_index]
                was = self.original.surfaces[self.maps[role].surface_index]
                old = float(was.sections[-1].y - was.sections[0].y)
                for label, x, y in ((f"{t.label}: área [cm²]", 1e4 * was.area, 1e4 * now.area),
                                    (f"{t.label}: envergadura [mm]", 1000 * was.span, 1000 * now.span),
                                    (f"{t.label}: corda da raiz [mm]", 1000 * was.sections[0].chord,
                                     1000 * now.sections[0].chord),
                                    (f"{t.label}: corda da ponta [mm]", 1000 * was.sections[-1].chord,
                                     1000 * now.sections[-1].chord)):
                    rows.append({"comando": ROLE_LABEL[role], "grandeza": label, "atual": round(x, 1),
                                 "novo": round(y, 1)})
            for label, x, y, scale, so in (
                    ("corda móvel [% da corda]", b and b.flap_ratio, d.flap_ratio, 100.0, 100.0),
                    ("início [mm]", b and b.y0, d.y0, 1000 * span, 1000 * old),
                    ("fim [mm]", b and b.y1, d.y1, 1000 * span, 1000 * old),
                    ("curso [°]", b and b.deflection, d.deflection, 1.0, 1.0)):
                rows.append({"comando": ROLE_LABEL[role], "grandeza": label,
                             "atual": round(x * so, 1) if x is not None else "—", "novo": round(y * scale, 1)})
            if role == "elevon":
                for label, attr in (("curso para arfar [°]", "pitch"), ("curso para rolar [°]", "roll")):
                    rows.append({"comando": ROLE_LABEL[role], "grandeza": label,
                                 "atual": round(getattr(b, attr), 1) if b else "—", "novo": round(getattr(d, attr), 1)})
            rows.append({"comando": ROLE_LABEL[role], "grandeza": "área móvel, total [cm²]",
                         "atual": round(1e4 * self.before_area[role], 1) if role in self.before_area else "—",
                         "novo": round(1e4 * self.area[role], 1)})
            rows.append({"comando": ROLE_LABEL[role], "grandeza": "torque do servo [kgf·cm]",
                         "atual": round(self.before_torque[role], 2) if role in self.before_torque else "—",
                         "novo": round(self.torque[role], 2)})
        return rows

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"Todos os requisitos": "cumpridos" if self.feasible else "não cumpridos"}
        for t in self.tail.values():
            if t.factor != 1.0:
                out[t.label] = (f"{100 * (t.factor - 1):+.0f} % de área, de {1e4 * t.area_before:.0f} para "
                                f"{1e4 * t.area_after:.0f} cm²")
            else:
                out[t.label] = "tamanho mantido: nenhuma área na faixa testada cumpre tudo"
            if math.isfinite(t.margin_after) and t.factor != 1.0:
                if t.role == "pitch":
                    out["margem estática com a empenagem nova"] = (f"{100 * t.margin_after:.0f} % (era "
                                                                   f"{100 * t.margin_before:.0f} %)")
        for role, d in self.designs.items():
            span = self.maps[role].span
            out[ROLE_LABEL[role]] = (f"corda móvel {100 * d.flap_ratio:.0f} %, de {1000 * d.y0 * span:.0f} a "
                                     f"{1000 * d.y1 * span:.0f} mm, curso ±{d.deflection:.0f}°")
            arf = (f"±{d.pitch:.0f}° para arfar" if d.pitch_down == d.pitch else
                   f"{d.pitch:.0f}° para cabrar, {d.pitch_down:.0f}° para picar")
            if role == "elevon":
                out[ROLE_LABEL[role]] += f" ({arf} e ±{d.roll:.0f}° para rolar)"
            elif d.pitch_down != d.pitch:
                out[ROLE_LABEL[role]] = out[ROLE_LABEL[role]].replace(f"curso ±{d.deflection:.0f}°", f"curso de {arf}")
            old = self.before_area.get(role)
            change = f" (era {1e4 * old:.0f})" if old else ""
            out[f"área móvel [cm²], {ROLE_LABEL[role]}"] = f"{1e4 * self.area[role]:.0f}{change}"
            old_t = self.before_torque.get(role)
            change = f" (era {old_t:.2f})" if old_t is not None else ""
            out[f"torque do servo [kgf·cm], {ROLE_LABEL[role]}"] = f"{self.torque[role]:.2f}{change}"
        for c in self.checks:
            sign = "≥" if c.higher_is_better else "≤"
            out[f"{ROLE_LABEL[c.role]}: {c.name}"] = (f"{c.value:.3g} {c.unit} ({sign} {c.target:.3g}): "
                                                    + ("cumpre" if c.ok else "NÃO cumpre"))
        if self.elevon_info:
            i = self.elevon_info
            out["elevon para trimar a aproximação [°]"] = f"{i['trim']:+.1f}"
            out["CL perdido nessa trimagem"] = f"{i['cl_lost']:.3f} ({100 * i['cl_lost'] / i['cl']:.0f} % do CL)"
            out["margem estática"] = f"{100 * i['margin']:.0f} %"
        if self.endplate:
            e = self.endplate
            out["endplate novo"] = (f"{SIDE_LABEL[e['side']]}, {1000 * e['height']:.0f} mm de altura, corda {1000 * e['chord']:.0f} mm, "
                                    f"{1e4 * e['area']:.0f} cm² por lado")
        if math.isfinite(self.sideslip[0]):
            out["derrapagem ao rolar até 45° no curso todo [°]"] = (f"{self.sideslip[0]:.1f} sem leme, "
                                                            f"{self.sideslip[1]:.1f} com leme")
        if math.isfinite(self.max_crosswind):
            out["través que o leme segura na rotação [m/s]"] = f"{self.max_crosswind:.1f}"
        out["candidatos avaliados"] = self.evaluations
        return out


class ControlSizer:
    """Avalia e otimiza os comandos de uma aeronave.

    Args:
        aircraft: Aeronave no CG de projeto.
        req: Condição de projeto e metas.
        polar_curve: ``alpha_at(cl)``, ``cd_at(cl)`` e ``cl_max``.
        effectiveness: ``(role, δ, corda móvel) -> fator``; padrão
            :func:`plain_flap_factor`.
        coeffs: ``(α, h/b) -> (CL, CD, Cm)`` com comandos neutros, em torno do
            CG da aeronave recebida (a mesma tabela do 6-DOF, com perfis e
            efeito solo). Sem ela, o VLM linear.
    """

    def __init__(self, aircraft: Aircraft, req: Requirements, polar_curve, roles: Sequence[str] = ROLES,
                 effectiveness: Optional[Callable[[str, float, float], float]] = None,
                 coeffs: Optional[Callable[[float, float], Tuple[float, float, float]]] = None,
                 cancelled: Callable[[], bool] = lambda: False,
                 message: Callable[[str], None] = lambda _m: None) -> None:
        from aircraft.controls import ControlAnalyzer
        from aircraft.lateral import LateralAnalyzer

        self.aircraft = copy.deepcopy(aircraft)
        self.aircraft.cg_x, self.aircraft.cg_z = req.cg_x, req.cg_z
        self.req = req
        self.curve = polar_curve
        self.eff = effectiveness or (lambda _role, d, r: plain_flap_factor(d, r))
        self.cancelled = cancelled
        self.maps: Dict[str, SurfaceMap] = {}
        self.ground_map: Optional[SurfaceMap] = None
        self.evaluations = 0
        #: Torque do cálculo completo / torque do mapa, por papel.
        self.hinge_scale: Dict[str, float] = {}
        q_a = 0.5 * req.rho * req.v_approach ** 2
        s = self.aircraft.reference_area
        self.alpha_app = float(polar_curve.alpha_at(min(req.mass * G / (q_a * s), 0.95 * polar_curve.cl_max)))
        self.alpha_vr = float(polar_curve.alpha_at(min(
            req.mass * G / (0.5 * req.rho * req.v_rotation ** 2 * s), 0.95 * polar_curve.cl_max)))
        for role in roles:
            message(f"Mapa de eficácia: {ROLE_LABEL[role]}")
            m = build_map(self.aircraft, role, {"roll": self.alpha_app, "pitch": 2.0, "yaw": self.alpha_vr,
                                               "elevon": self.alpha_app}[role],
                          cancelled=cancelled)
            if m is not None:
                self.maps[role] = m
        #: Papel que arfa e papel que rola: os dois são o elevon na asa voadora.
        axis = next((r for r in ("elevon", "pitch") if r in self.maps), None)
        if axis:
            message(f"Mapa de eficácia: {ROLE_LABEL[axis]} em efeito solo")
            self.ground_map = build_map(self.aircraft, axis, req.ground_alpha, ground_height=req.ground_height,
                                        cancelled=cancelled)
        clean = copy.deepcopy(self.aircraft)
        for surf in clean.surfaces:
            surf.controls = []
        free = ControlAnalyzer(clean)
        if axis:
            c = self.aircraft.reference_chord
            shift = (req.cg_x - aircraft.cg_x) / c
            if coeffs is not None:
                cl, _cd, cm = coeffs(req.ground_alpha, req.ground_height / self.aircraft.reference_span)
                self.ground_base = (cl, cm + cl * shift)
            else:
                gs = ControlAnalyzer(clean, ground_height=req.ground_height).solver.solve(req.ground_alpha)
                self.ground_base = (float(gs.cl), float(gs.cm))
            speeds = np.linspace(1.1 * req.v_stall, max(req.v_max, 1.3 * req.v_stall), 9)
            #: (V, Cm a anular no CG do caso, deslocamento do CG em cordas)
            self.trim_cm = []
            for mass, x in ((req.mass, req.cg_x),) + tuple(req.extra_cases):
                for v in speeds:
                    need = mass * G / (0.5 * req.rho * v * v * s)
                    if need > polar_curve.cl_max:
                        continue
                    a = float(polar_curve.alpha_at(need))
                    if coeffs is not None:
                        cl, _cd, cm = coeffs(a, math.inf)
                        cm += cl * (x - aircraft.cg_x) / c
                    else:
                        sol = free.solver.solve(a)
                        cm = float(sol.cm) + float(sol.cl) * (x - req.cg_x) / c
                    self.trim_cm.append((float(v), float(cm), (x - req.cg_x) / c))
            #: Cm a anular para manter o CLmax (ou 1° antes dele, se é para evitar).
            a_s = float(getattr(polar_curve, "alpha_stall", math.nan))
            if not math.isfinite(a_s):
                a_s = float(polar_curve.alpha_at(0.999 * polar_curve.cl_max))
            self.alpha_stall = a_s
            a_s -= 1.0 if req.stall_reach == "evita" else 0.0
            if coeffs is not None:
                cl, _cd, cm = coeffs(a_s, math.inf)
                self.stall_cm = cm + cl * shift
            else:
                self.stall_cm = float(free.solver.solve(a_s).cm)
        if "elevon" in self.maps:
            p0, p1 = free.solver.solve(0.0), free.solver.solve(4.0)
            fus = self.aircraft.fuselage
            body = fus.pitching_moment_slope(s, self.aircraft.reference_chord) if fus is not None else 0.0
            self.margin = -float((p1.cm - p0.cm + body * math.radians(4.0)) / (p1.cl - p0.cl))
            #: Cm a anular na aproximação: o rolamento parte dessa deflexão.
            if coeffs is not None:
                cl, _cd, cm = coeffs(self.alpha_app, math.inf)
                self.app_cm = cm + cl * shift
            else:
                self.app_cm = float(free.solver.solve(self.alpha_app).cm)
            self.app_cl = req.mass * G / (q_a * s)
        if "roll" in self.maps or "elevon" in self.maps:
            self.clp = float(LateralAnalyzer(clean).evaluate(self.alpha_app).cl_p)
        if "yaw" in self.maps:
            self.beta = math.degrees(math.atan2(max(req.crosswind, 0.0), req.v_rotation))
            self.cn_beta = -float(free.solver.solve(self.alpha_vr, self.beta).cn) if req.crosswind > 0 else 0.0
            #: Estabilidade direcional [/rad]: VLM menos a fuselagem (Munk).
            self.cnb = float(free.solver.solve(self.alpha_vr, 2.0).cn) / math.radians(2.0)
            fus = self.aircraft.fuselage
            if fus is not None:
                body = float(fus.pitching_moment_slope(s, self.aircraft.reference_span))
                self.cnb -= body
                # A fuselagem desestabiliza: alivia o leme no través.
                self.cn_beta += body * math.radians(self.beta)
        if "yaw" in self.maps and req.sideslip_max > 0:
            self.lat = LateralAnalyzer(clean).evaluate(self.alpha_app)
        self.free = free

    # ------------------------------------------------------------------ #
    def current(self) -> Dict[str, ControlDesign]:
        """Os comandos que a aeronave já tem, no formato do otimizador."""
        out = {}
        for role, m in self.maps.items():
            surf = self.aircraft.surfaces[m.surface_index]
            if role == "elevon":
                pair = _elevon_pair(surf)
                if pair is not None:
                    a, b = pair
                    y0 = float(surf.sections[0].y)
                    out[role] = ControlDesign(role, 1.0 - a.hinge_chord, (a.y_start - y0) / m.span,
                                              (a.y_end - y0) / m.span, a.max_deflection + b.max_deflection,
                                              b.max_deflection)
                    self._read_travels(out[role], m, a, b.max_deflection)
                continue
            pool = [c for c in surf.controls if c.antisymmetric == (role == "roll")]
            if not pool:
                continue
            c = max(pool, key=lambda k: (k.y_end - k.y_start) * (1 - k.hinge_chord))
            y0 = float(surf.sections[0].y)
            out[role] = ControlDesign(role, 1.0 - c.hinge_chord, (c.y_start - y0) / m.span, (c.y_end - y0) / m.span,
                                      c.max_deflection)
            if role == "pitch":
                self._read_travels(out[role], m, c, 0.0)
        return out

    @staticmethod
    def _read_travels(d: ControlDesign, m: SurfaceMap, c: ControlSurface, roll: float) -> None:
        if c.limit(-1.0) == c.limit(1.0):
            return
        nose = math.copysign(1.0, m.derivative("Cm", d))
        d.deflection, d.down = c.limit(nose) + roll, c.limit(-nose)

    # -- requisitos ------------------------------------------------------ #
    def _effective(self, d: ControlDesign, angle: Optional[float] = None) -> float:
        """Deflexão equivalente no VLM [rad], com o sinal de ``angle`` (padrão: o curso)."""
        a = d.deflection if angle is None else angle
        return math.radians(a) * self.eff(d.role, a, d.flap_ratio)

    def _pitch_power(self, d: ControlDesign, dx: float = 0.0) -> float:
        """Cm por radiano com o CL do voo mantido, no CG deslocado ``dx`` cordas.

        No elevon, a sustentação que a deflexão tira volta com α, e sobra o
        momento em torno do ponto neutro, igual para qualquer CG."""
        m = self.maps[d.role]
        cmd, cld = m.derivative("Cm", d), m.derivative("CL", d)
        return cmd + cld * (self.margin if d.role == "elevon" else dx)

    def approach_trim(self, d: ControlDesign) -> float:
        """Deflexão do elevon que trima a aproximação [°], positiva para baixo."""
        k = self._pitch_power(d) * self.eff(d.role, 8.0, d.flap_ratio)
        return float(np.clip(-math.degrees(self.app_cm / k), -60.0, 60.0)) if abs(k) > 1e-9 else 60.0

    def rotation(self, d: ControlDesign) -> float:
        """θ̈ [°/s²] em torno do trem principal em V_R com o profundor a cabrar."""
        r, ac = self.req, self.aircraft
        s, c = ac.reference_area, ac.reference_chord
        q = 0.5 * r.rho * r.v_rotation ** 2
        cmd, cld = self.ground_map.derivative("Cm", d), self.ground_map.derivative("CL", d)
        delta = math.copysign(self._effective(d, d.pitch), cmd)
        cl = self.ground_base[0] + cld * delta
        cm = self.ground_base[1] + cmd * delta
        lift, drag = q * s * cl, q * s * float(self.curve.cd_at(np.array([max(cl, 0.0)]))[0])
        zg = -r.ground_height
        w = r.mass * G
        # A aeronave ainda acelera: a inércia no CG equilibra quase toda a tração.
        accel_force = r.thrust_vr - drag - r.friction * max(w - lift, 0.0)
        m_g = (q * s * c * cm + (r.cg_z - zg) * drag - (r.cg_x - r.gear_x) * lift + (r.cg_x - r.gear_x) * w
               - (r.thrust_line_z - zg) * r.thrust_vr + (r.cg_z - zg) * accel_force)
        inertia = r.inertia[1] + r.mass * ((r.cg_x - r.gear_x) ** 2 + (r.cg_z - zg) ** 2)
        return math.degrees(m_g / inertia)

    def trim_usage(self, d: ControlDesign) -> Tuple[float, float]:
        """Maior fração do curso usada para trimar e a velocidade em que ocorre."""
        worst, speed = 0.0, float("nan")
        for v, up, need in self._trim_needs(d):
            use = need / max(d.pitch if up else d.pitch_down, 1e-6)
            if use > worst:
                worst, speed = use, v
        return worst, speed

    def _trim_needs(self, d: ControlDesign) -> List[Tuple[float, bool, float]]:
        """``(V, cabrando?, deflexão [°])`` de cada ponto de trimagem."""
        out = []
        for v, cm, dx in self.trim_cm:
            eff = abs(self._pitch_power(d, dx))
            need = math.degrees(abs(cm) / eff) / self.eff(d.role, 8.0, d.flap_ratio) if eff > 1e-9 else 999.0
            out.append((v, cm < 0, need))
        return out

    def split_travel(self, d: ControlDesign, least: float = 5.0) -> ControlDesign:
        """Curso para picar só do tamanho que a trimagem pede (piso ``least``).

        A decolagem e a aproximação dimensionam o curso para cabrar; para picar
        sobra curso, e curso à toa pede mais servo e folga na instalação."""
        need = max([n for _v, up, n in self._trim_needs(d) if not up] or [0.0])
        down = float(math.ceil(max(need / max(self.req.max_usage, 1e-6), least) - 1e-9))
        return replace(d, down=down if down < d.pitch else 0.0)

    def stall_usage(self, d: ControlDesign) -> float:
        """Fração do curso para manter a aeronave no CLmax, em voo lento e reto.

        Acima de 1, o profundor acaba antes do estol. Negativa quando a
        aeronave já cabra sozinha até lá (não há o que segurar)."""
        eff = abs(self._pitch_power(d) * self._effective(d, d.pitch))
        return -self.stall_cm / eff if eff > 1e-9 else 99.0

    def roll_time(self, d: ControlDesign) -> Tuple[float, float]:
        """Tempo para 30° partindo de asas niveladas [s] e pb/2V."""
        r = self.req
        cld = self.maps[d.role].derivative("Cl", d)
        throw = self._effective(d)
        if d.role == "elevon":              # em cima da deflexão que já trima
            t0 = self.approach_trim(d)
            throw = 0.5 * (self._effective(d, t0 + d.roll) - self._effective(d, t0 - d.roll))
        return time_to_bank(abs(cld) * max(throw, 0.0), self.clp, r.inertia[0], r.rho, r.v_approach,
                            self.aircraft.reference_area, self.aircraft.reference_span)

    #: (Cl, Cn) do comando de rolamento no curso todo, na aproximação.
    roll_moments: Optional[Tuple[float, float]] = None

    def set_roll(self, d: ControlDesign) -> None:
        """Guarda os momentos do comando de rolamento ``d`` no curso todo."""
        m = self.maps[d.role]
        throw = self._effective(d)
        if d.role == "elevon":
            t0 = self.approach_trim(d)
            throw = 0.5 * (self._effective(d, t0 + d.roll) - self._effective(d, t0 - d.roll))
        self.roll_moments = (m.derivative("Cl", d) * throw, m.derivative("Cn", d) * throw)

    def roll_sideslip(self, d: Optional[ControlDesign] = None) -> float:
        """Maior derrapagem [°] ao rolar até 45° com o curso todo.

        Integra as equações látero-direcionais linearizadas na aproximação
        (β, p, r, φ). Com ``d``, o leme cancela a guinada do rolamento e segura
        β, até ``max_usage`` do curso: a mesma lei do capítulo Rolamento."""
        if self.roll_moments is None:
            return 0.0
        r, ac, D = self.req, self.aircraft, self.lat
        cl_a, cn_a = self.roll_moments
        sign = math.copysign(1.0, cl_a) if cl_a else 1.0
        cl_a, cn_a = abs(cl_a), sign * cn_a
        cl_r = cn_r = cy_r = 0.0
        if d is not None:
            m, e = self.maps["yaw"], self.req.max_usage * self._effective(d)
            cl_r, cn_r, cy_r = (m.derivative(k, d) * e for k in ("Cl", "Cn", "CY"))
        v, b = r.v_approach, ac.reference_span
        q = 0.5 * r.rho * v * v * ac.reference_area
        kx, kz, ky, h = q * b / r.inertia[0], q * b / r.inertia[2], q / (r.mass * v), b / (2 * v)
        hold = 2.0 * max(self.cnb, 0.02)
        beta = p = yaw = phi = top = 0.0
        dt = 0.01
        for _ in range(300):
            u = 0.0
            if abs(cn_r) > 1e-9:
                u = min(max((-cn_a - D.cn_p * p * h + hold * beta) / cn_r, -1.0), 1.0)
            dp = kx * (cl_a + D.cl_p * p * h + D.cl_beta * beta + D.cl_r * yaw * h + cl_r * u)
            dr = kz * (cn_a + D.cn_p * p * h + self.cnb * beta + D.cn_r * yaw * h + cn_r * u)
            db = ky * (D.cy_beta * beta + cy_r * u) - yaw + G / v * math.sin(phi)
            p, yaw = p + dt * dp, yaw + dt * dr
            beta, phi = beta + dt * db, phi + dt * p
            top = max(top, abs(beta))
            if abs(phi) >= math.radians(45.0) or top > 1.5:
                break
        return min(math.degrees(top), 90.0)

    def rudder_usage(self, d: ControlDesign) -> float:
        """Fração do curso do leme que o vento de través na rotação consome."""
        cnd = self.maps["yaw"].derivative("Cn", d)
        cap = abs(cnd) * self._effective(d)
        return abs(self.cn_beta) / cap if cap > 1e-12 else 9.99

    def max_crosswind(self, d: ControlDesign) -> float:
        """Maior vento de través na rotação dentro da fração do curso [m/s]."""
        use = self.rudder_usage(d)
        if self.beta <= 0 or use <= 0:
            return math.nan
        beta = min(self.beta * self.req.max_usage / use, 60.0)
        return self.req.v_rotation * math.tan(math.radians(beta))

    def servo_torque(self, d: ControlDesign) -> float:
        """Torque do servo do lado mais carregado [kgf·cm]."""
        q = 0.5 * self.req.rho * self.req.v_hinge ** 2
        h = self.maps[d.role].hinge(d, self.req.alpha_hinge if d.role != "yaw" else 0.0) * q
        return h * self.req.hinge_factor * NM_TO_KGFCM * self.hinge_scale.get(d.role, 1.0)

    def checks(self, d: ControlDesign) -> List[Check]:
        r = self.req
        out: List[Check] = []

        def add(name, value, target, unit, higher):
            ok = value >= target - 1e-9 if higher else value <= target + 1e-9
            out.append(Check(d.role, name, float(value), float(target), unit, higher, bool(ok)))

        if d.role in ("pitch", "elevon"):
            add("aceleração na rotação", self.rotation(d), r.rotation_accel, "°/s²", True)
            add("curso usado na trimagem", 100 * self.trim_usage(d)[0], 100 * r.max_usage, "%", False)
            if r.stall_reach == "alcanca":
                add("curso para chegar ao estol", 100 * self.stall_usage(d), 100.0, "%", False)
            elif r.stall_reach == "evita":
                add("curso a 1° do estol", 100 * self.stall_usage(d), 100.0, "%", True)
        if d.role in ("roll", "elevon"):
            t30, helix = self.roll_time(d)
            add("tempo para 30°", t30, r.roll_time_30, "s", False)
            if r.roll_helix > 0:
                add("ângulo de hélice pb/2V", helix, r.roll_helix, "", True)
        if d.role == "yaw":
            if r.crosswind > 0:
                add("curso usado no través", 100 * self.rudder_usage(d), 100 * r.max_usage, "%", False)
            if r.sideslip_max > 0 and self.roll_moments is not None:
                add("derrapagem ao rolar", self.roll_sideslip(d), r.sideslip_max, "°", False)
            if r.cn_beta_min > 0:
                add("estabilidade direcional Cnβ", self.cnb, r.cn_beta_min, "/rad", True)
        if r.servo_kgfcm > 0:
            add("torque do servo", self.servo_torque(d), r.servo_kgfcm, "kgf·cm", False)
        return out

    # -- otimização ------------------------------------------------------ #
    #: Comando escolhido, para os avisos.
    last: Optional[ControlDesign] = None
    #: Pesos de área móvel, torque e curso no objetivo.
    weights = (1.0, 0.5, 0.15)

    def cost(self, d: ControlDesign, area_ref: float, torque_ref: float) -> float:
        """Área móvel, torque e curso, normalizados, mais a punição dos requisitos."""
        self.evaluations += 1
        m = self.maps[d.role]
        c = (self.weights[0] * m.moving_area(d) / area_ref + self.weights[1] * self.servo_torque(d) / torque_ref
             + self.weights[2] * d.deflection / 25.0)
        for k in self.checks(d):
            if not k.ok:
                c += 200.0 * max(k.shortfall, 0.0) + 2.0
        return c

    def optimize(self, role: str, bounds: SizingBounds, seed: int = 3) -> ControlDesign:
        from scipy.optimize import differential_evolution

        m = self.maps[role]
        ref = ControlDesign(role, 0.30, bounds.y0[0], bounds.y1[1], 20.0, 10.0 if role == "elevon" else 0.0)
        a_ref, t_ref = max(m.moving_area(ref), 1e-6), max(self.servo_torque(ref), 1e-6)
        lims = [bounds.flap_ratio, bounds.y0, bounds.y1, bounds.deflection]
        if role == "elevon":
            lims.append(bounds.roll_share)
        free = [i for i, (a, b) in enumerate(lims) if b - a > 1e-9]
        fixed = [a for a, _b in lims]

        def design(x) -> ControlDesign:
            v = list(fixed)
            for i, val in zip(free, x):
                v[i] = float(val)
            if v[2] < v[1] + 0.12:
                v[2] = min(v[1] + 0.12, 1.0)
                v[1] = v[2] - 0.12
            if role == "elevon":
                v[4] *= v[3]
            return ControlDesign(role, *v)

        if not free:
            return design([])
        sol = differential_evolution(lambda x: self.cost(design(x), a_ref, t_ref), [lims[i] for i in free],
                                     seed=seed, popsize=14, maxiter=70, tol=1e-7, polish=False,
                                     callback=lambda *_a, **_k: bool(self.cancelled()))
        return design(sol.x)

    def rounded(self, d: ControlDesign, bounds: SizingBounds) -> ControlDesign:
        """Medidas construíveis: corda de 1 em 1 %, envergadura de 5 em 5 mm e
        curso de 1 em 1°, sem perder um requisito já cumprido."""
        span_mm = 1000 * self.maps[d.role].span
        ok = all(c.ok for c in self.checks(d))
        best, best_cost = None, float("inf")
        a_ref, t_ref = max(self.maps[d.role].moving_area(d), 1e-9), max(self.servo_torque(d), 1e-9)

        def grid(v, step, lo, hi):
            return sorted({float(np.clip(f(v / step) * step, lo, hi)) for f in (math.floor, math.ceil)})

        def edges(v, lo, hi):
            return [v] if hi - lo < 1e-9 else [float(np.clip(x / span_mm, lo, hi)) for x in
                                              (5 * math.floor(v * span_mm / 5), 5 * math.ceil(v * span_mm / 5))]

        for r in grid(d.flap_ratio, 0.01, *bounds.flap_ratio):
            for a in edges(d.y0, *bounds.y0):
                for b in edges(d.y1, *bounds.y1):
                    for x, w in ((x, w) for x in grid(d.deflection, 1.0, *bounds.deflection)
                                 for w in (grid(d.roll, 1.0, 1.0, x - 1.0) if d.role == "elevon" else [0.0])):
                        if b - a < 0.05:
                            continue
                        cand = ControlDesign(d.role, r, a, b, x, w)
                        if ok and not all(c.ok for c in self.checks(cand)):
                            continue
                        c = self.cost(cand, a_ref, t_ref)
                        if c < best_cost:
                            best, best_cost = cand, c
        return best or d

    def verify(self, plane: Aircraft, designs: Dict[str, ControlDesign]) -> List[Dict[str, object]]:
        """Confere o mapa resolvendo a aeronave final por inteiro no VLM."""
        from aircraft.controls import ControlAnalyzer

        fine = copy.deepcopy(plane)
        fine.cg_x, fine.cg_z = self.req.cg_x, self.req.cg_z
        for role in designs:
            surf = fine.surfaces[self.maps[role].surface_index]
            surf.n_chord = MAP_CHORD_PANELS
            surf.n_span = max(int(surf.n_span), MAP_SEGMENTS)
            _pin_controls(surf)
        an = ControlAnalyzer(fine)
        rows = []
        key = {"roll": ("Cl", "croll_delta"), "pitch": ("Cm", "cm_delta"), "yaw": ("Cn", "cn_delta")}
        alphas = {"roll": self.alpha_app, "pitch": 2.0, "yaw": self.alpha_vr}
        todo = [(role, d, axis) for role, d in designs.items()
                for axis in (("pitch", "roll") if role == "elevon" else (role,))]
        for role, d, axis in todo:
            m = self.maps[role]
            surf = fine.surfaces[m.surface_index]
            ctrl = next(c for c in surf.controls if c.antisymmetric == (axis == "roll")
                        and abs(1 - c.hinge_chord - d.flap_ratio) < 1e-3)
            direct = getattr(an.derivative(ctrl.name, self.alpha_app if role == "elevon" else alphas[axis]),
                             key[axis][1])
            fast = m.derivative(key[axis][0], d)
            rows.append({"comando": ROLE_LABEL[role], "derivada": key[axis][0] + "_δ [/rad]", "mapa": fast,
                         "VLM direto": direct, "diferença [%]": 100 * (fast - direct) / direct if direct else 0.0})
        return rows

    def sweep(self, role: str, d: ControlDesign, bounds: SizingBounds, n: int = 29) -> dict:
        """Mapa corda × envergadura do pior requisito, no curso escolhido."""
        r = np.linspace(0.13, 0.48, n)
        if role == "roll":
            e = np.linspace(0.12, 0.95, n)           # envergadura do aileron, até o y1 escolhido
            pairs = [(max(d.y1 - x, 0.0), d.y1) for x in e]
        else:
            e = np.linspace(0.2, 1.0, n)
            pairs = [(max(d.y1 - x, 0.0), d.y1) for x in e]
        use = np.zeros((n, n))
        area = np.zeros((n, n))
        for i, ratio in enumerate(r):
            for j, (a, b) in enumerate(pairs):
                c = ControlDesign(role, float(ratio), float(a), float(b), d.deflection, d.roll)
                use[j, i] = min(max(k.usage if math.isfinite(k.usage) else 9.99 for k in self.checks(c)), 3.0)
                area[j, i] = self.maps[role].moving_area(c)
        return {"ratio": r, "extent": e, "usage": use, "area": area}


def size_controls(aircraft: Aircraft, req: Requirements, polar_curve, bounds: Dict[str, SizingBounds],
                  roles: Sequence[str] = ROLES, effectiveness=None, coeffs=None, weights=None, hinge=None,
                  tail_range: Optional[Tuple[float, float]] = None,
                  cancelled=lambda: False, message=lambda _m: None, split_travel: bool = False) -> SizingResult:
    """Dimensiona os comandos pedidos e devolve a aeronave com eles.

    ``hinge``: função ``aeronave -> {comando: torque do servo [kgf·cm]}``
    (:func:`aircraft.hinge.analyze_hinge`). Calibra o torque do mapa nos
    comandos atuais e dá o número final dos novos.

    ``tail_range``: menor e maior área de empenagem permitidas, em fração da
    atual. Com ela, a empenagem muda quando o comando sozinho não basta.
    """
    sizer = ControlSizer(aircraft, req, polar_curve, roles, effectiveness, coeffs, cancelled, message)
    if weights is not None:
        sizer.weights = tuple(weights)
    res = SizingResult(aircraft=copy.deepcopy(aircraft), requirements=req, original=copy.deepcopy(aircraft))
    if cancelled():
        return res
    res.maps = sizer.maps
    for role in roles:
        if role not in sizer.maps:
            res.warnings.append(f"Sem superfície para o {ROLE_LABEL[role]} (falta uma empenagem desse tipo)."
                                + (" Para criar uma, ligue Leme nos endplates." if role == "yaw" else ""))
    res.before = {k: v for k, v in sizer.current().items() if k in roles}
    now = _torques(hinge, aircraft, sizer.maps, res.before)
    for role, value in now.items():
        fast = sizer.servo_torque(res.before[role])
        if fast > 1e-9:
            sizer.hinge_scale[role] = float(np.clip(value / fast, 0.5, 2.5))
    for role, d in res.before.items():
        res.before_checks += sizer.checks(d)
        res.before_area[role] = sizer.maps[role].moving_area(d)
        res.before_torque[role] = sizer.servo_torque(d)
    first = sizer
    for role in roles:
        sizer = first
        if role not in sizer.maps or cancelled():
            continue
        message(f"Otimizando o {ROLE_LABEL[role]}")
        b = bounds[role]
        if role == "yaw":
            now = first.current()
            rolling = next((d for d in (res.designs.get(r) or now.get(r) for r in ("elevon", "roll")) if d), None)
            if rolling is not None:
                sizer.set_roll(rolling)
        d = sizer.rounded(sizer.optimize(role, b), b)
        if tail_range is not None and role in ("pitch", "yaw") and not all(c.ok for c in sizer.checks(d)):
            change, better, best = resize_tail(aircraft, sizer, role, b, d, polar_curve, coeffs, tail_range, cancelled,
                                               message)
            res.tail[role] = change
            if better is not None:
                sizer, d = better, best
                res.maps[role] = sizer.maps[role]
        res.designs[role] = d
        # Torque do comando novo pelo cálculo completo; se ele passar do servo
        # (o mapa errou para menos), recalibra e busca de novo uma vez.
        for _ in range(2):
            trial = apply_designs(aircraft, sizer.maps, {role: d}, res.tail)
            real = _torques(hinge, trial, sizer.maps, {role: d}).get(role)
            if real is None:
                break
            fast = sizer.servo_torque(d) / sizer.hinge_scale.get(role, 1.0)
            sizer.hinge_scale[role] = real / max(fast, 1e-9)
            if req.servo_kgfcm <= 0 or real <= req.servo_kgfcm:
                break
            d = sizer.rounded(sizer.optimize(role, b), b)
            res.designs[role] = d
        if split_travel and role in ("pitch", "elevon"):
            d = res.designs[role] = sizer.split_travel(d)
        cs = sizer.checks(d)
        sizer.last = d
        res.checks += cs
        res.area[role] = sizer.maps[role].moving_area(d)
        res.torque[role] = sizer.servo_torque(d)
        res.sweeps[role] = sizer.sweep(role, d, b)
        if role == "yaw":
            res.max_crosswind = sizer.max_crosswind(d)
            if sizer.roll_moments is not None and req.sideslip_max > 0:
                res.sideslip = (sizer.roll_sideslip(), sizer.roll_sideslip(d))
        if role == "elevon":
            _elevon_notes(res, sizer, d)
        if sizer is not first:
            first.evaluations += sizer.evaluations
        for c in cs:
            if not c.ok:
                res.warnings.append(_advice(role, c, sizer))
    sizer = first
    sizer.maps = res.maps
    res.evaluations = sizer.evaluations
    for t in res.tail.values():
        res.warnings += _tail_notes(t)
    if res.designs:
        res.aircraft = apply_designs(aircraft, res.maps, res.designs, res.tail)
        message("Conferindo no VLM completo")
        res.verification = sizer.verify(res.aircraft, res.designs)
        for v in res.verification:
            if abs(v["diferença [%]"]) > 8:
                res.warnings.append(f"{v['comando']}: o mapa e o VLM direto diferem {v['diferença [%]']:+.1f} % em "
                                    f"{v['derivada']}; refine a malha da superfície na Geometria.")
    return res


def _elevon_notes(res: SizingResult, sizer: ControlSizer, d: ControlDesign) -> None:
    trim = sizer.approach_trim(d)
    lost = -sizer.maps["elevon"].derivative("CL", d) * sizer._effective(d, trim)
    res.elevon_info = {"trim": trim, "cl_lost": lost, "cl": sizer.app_cl, "margin": sizer.margin}
    if sizer.margin < 0.03:
        res.warnings.append(f"A margem estática é {100 * sizer.margin:.0f} %: asa voadora precisa de algo entre 5 e "
                            "15 %. Avance o CG antes de confiar no elevon.")
    if lost > 0.10 * sizer.app_cl:
        res.warnings.append(f"Trimar a aproximação tira {lost:.2f} de CL ({100 * lost / sizer.app_cl:.0f} %): o estol "
                            "trimado vem em velocidade maior. Perfil refletido, washout com enflechamento ou CG mais "
                            "atrás reduzem essa perda.")


def _shifted_coeffs(base: Aircraft, plane: Aircraft, coeffs, req: Requirements):
    """``coeffs`` da aeronave com outra empenagem: a tabela da atual mais a
    diferença entre as duas no VLM (linear em α, no ar e em efeito solo)."""
    from aircraft.controls import ControlAnalyzer

    if coeffs is None:
        return None
    fit = {}
    for key, height in (("ar", None), ("solo", req.ground_height)):
        rows = []
        for ac, sign in ((plane, 1.0), (base, -1.0)):
            clean = copy.deepcopy(ac)
            for surf in clean.surfaces:
                surf.controls = []
            sol = ControlAnalyzer(clean, ground_height=height).solver
            p = [sol.solve(a) for a in (0.0, 8.0)]
            rows.append(sign * np.array([[p[0].cl, (p[1].cl - p[0].cl) / 8], [p[0].cm, (p[1].cm - p[0].cm) / 8]]))
        fit[key] = rows[0] + rows[1]

    def shifted(alpha, hb):
        cl, cd, cm = coeffs(alpha, hb)
        d = fit["ar" if not math.isfinite(hb) else "solo"] @ np.array([1.0, alpha])
        return cl + float(d[0]), cd, cm + float(d[1])

    return shifted


def _static_margin(sizer: ControlSizer) -> float:
    a, b = sizer.free.solver.solve(0.0), sizer.free.solver.solve(4.0)
    ac = sizer.aircraft
    fus = ac.fuselage.pitching_moment_slope(ac.reference_area, ac.reference_chord) if ac.fuselage is not None else 0.0
    return -float((b.cm - a.cm + fus * math.radians(4.0)) / (b.cl - a.cl))


def resize_tail(aircraft: Aircraft, base: ControlSizer, role: str, bounds: SizingBounds, design: ControlDesign,
                polar_curve, coeffs, limits: Tuple[float, float], cancelled=lambda: False, message=lambda _m: None):
    """Menor mudança de área da empenagem com que algum comando cumpre tudo.

    Devolve ``(TailChange, ControlSizer novo, comando novo)``; os dois últimos
    são ``None`` quando nenhuma área da faixa resolve (a empenagem fica como
    está e a tabela mostra o compromisso).
    """
    index = base.maps[role].surface_index
    area = float(aircraft.surfaces[index].area)
    done: Dict[float, tuple] = {}

    def run(k: float):
        k = round(k, 3)
        if k in done:
            return done[k]
        if k == 1.0:
            sz, d = base, design
        else:
            message(f"Empenagem do {ROLE_LABEL[role]} com {100 * k:.0f} % da área")
            plane = scale_tail(aircraft, index, k)
            sz = ControlSizer(plane, base.req, polar_curve, (role,), base.eff,
                              _shifted_coeffs(aircraft, plane, coeffs, base.req), cancelled)
            sz.weights, sz.hinge_scale, sz.roll_moments = base.weights, dict(base.hinge_scale), base.roll_moments
            d = sz.rounded(sz.optimize(role, bounds), bounds)
        cs = sz.checks(d)
        done[k] = (sz, d, cs, all(c.ok for c in cs))
        return done[k]

    lo, hi = min(limits[0], 1.0), max(limits[1], 1.0)
    grid = sorted({1.0, *np.round(np.linspace(1.0, hi, 5), 3), *np.round(np.linspace(lo, 1.0, 4), 3)},
                  key=lambda k: abs(k - 1.0))
    for k in grid:
        if cancelled():
            break
        run(float(k))
    good = [k for k, v in done.items() if v[3]]
    pick = None
    if good:
        pick = min(good, key=lambda k: abs(k - 1.0))
        # Bisseção entre a última área que não cumpre e a primeira que cumpre.
        bad = max((k for k in done if not done[k][3] and (k - 1.0) * (pick - 1.0) >= 0 and abs(k - 1) < abs(pick - 1)),
                  key=lambda k: abs(k - 1.0), default=1.0)
        while abs(pick - bad) > 0.02 and not cancelled():
            mid = round(0.5 * (pick + bad), 3)
            if run(mid)[3]:
                pick = mid
            else:
                bad = mid
    trials = [{"area": k, **{c.name: c.usage for c in done[k][2]}} for k in sorted(done)]
    first = base.cnb if role == "yaw" else _static_margin(base)
    change = TailChange(role, pick or 1.0, area, area, pick is not None, trials, first, first)
    if pick is None:
        return change, None, None
    sz, d = done[pick][:2]
    change.area_after = float(sz.aircraft.surfaces[index].area)
    change.margin_after = sz.cnb if role == "yaw" else _static_margin(sz)
    return change, sz, d


def _tail_notes(t: TailChange) -> List[str]:
    """Avisos sobre a empenagem mudada, ou por que ela não mudou."""
    if t.solved:
        out = [f"A {t.label} muda {100 * (t.factor - 1):+.0f} % de área. Os números aqui usam a massa e o CG "
               "antigos: depois de aplicar, rode de novo."]
        if t.role == "pitch" and t.margin_after > 0.25:
            out.append(f"A margem estática vai a {100 * t.margin_after:.0f} %: a aeronave fica mais pesada de "
                       "arfagem. Recuar o CG pode dispensar parte da empenagem.")
        return out
    names = [k for k in t.trials[0] if k != "area"]
    small, big = t.trials[0], t.trials[-1]
    parts = [f"{n}: {100 * small[n]:.0f} % do limite com {100 * small['area']:.0f} % da área e {100 * big[n]:.0f} % com "
             f"{100 * big['area']:.0f} %" for n in names]
    return [f"Mudar o tamanho da {t.label} não resolve na faixa permitida ({'; '.join(parts)})."]


def _torques(hinge, plane: Aircraft, maps, designs) -> Dict[str, float]:
    """Torque por papel pelo cálculo completo de charneira."""
    if hinge is None or not designs:
        return {}
    out = {}
    if "elevon" in designs:
        # O servo move os dois modos juntos: um comando só, com o curso total.
        d, one = designs["elevon"], copy.deepcopy(plane)
        surf = one.surfaces[maps["elevon"].surface_index]
        pair = _elevon_pair(surf)
        if pair is not None:
            surf.controls = [c for c in surf.controls if c is not pair[1]]
            pair[0].max_deflection, pair[0].up_deflection = d.deflection, 0.0
            value = hinge(one).get(pair[0].name)
            if value is not None:
                out["elevon"] = float(value)
        designs = {k: v for k, v in designs.items() if k != "elevon"}
        if not designs:
            return out
    table = hinge(plane)
    for role, d in designs.items():
        surf = plane.surfaces[maps[role].surface_index]
        for c in surf.controls:
            if c.antisymmetric == (role == "roll") and abs(1 - c.hinge_chord - d.flap_ratio) < 1e-3 and c.name in table:
                out[role] = float(table[c.name])
    return out


def _advice(role: str, c: Check, sizer: ControlSizer) -> str:
    head = f"{ROLE_LABEL[role]}: {c.name} fica em {c.value:.3g} {c.unit} mesmo no limite das variáveis"
    wind = sizer.max_crosswind(sizer.last) if role == "yaw" and sizer.last is not None else math.nan
    fix = {
        "aceleração na rotação": "recue o CG, aproxime o trem principal do CG ou aumente a empenagem horizontal",
        "curso usado na trimagem": "ajuste a incidência da empenagem ou a posição do CG",
        "curso para chegar ao estol": "recue o CG ou aumente a empenagem horizontal",
        "curso a 1° do estol": "o profundor que roda e trima a aeronave ainda chega ao estol; avance o CG, reduza a "
                               "exigência de rotação ou escolha não exigir e garanta um estol que comece na raiz",
        "tempo para 30°": "aumente a faixa do aileron ou a velocidade de aproximação, ou reduza Ixx",
        "ângulo de hélice pb/2V": "aumente a faixa do aileron na envergadura ou o curso máximo",
        "curso usado no través": f"o leme segura {wind:.1f} m/s; uma "
                                "deriva maior piora o través (aponta mais para o vento)",
        "derrapagem ao rolar": "aumente a altura máxima do endplate ou a área da deriva, ou reduza o curso de rolamento",
        "estabilidade direcional Cnβ": "aumente a deriva ou o braço de cauda",
        "torque do servo": "use um servo mais forte ou reduza a velocidade de dimensionamento",
    }[c.name]
    if role == "elevon":
        fix = {
            "aceleração na rotação": "recue o CG, aproxime o trem principal do CG ou aumente o enflechamento, que dá "
                                     "braço ao elevon",
            "curso usado na trimagem": "use um perfil com mais reflexo, torça a ponta para baixo (com enflechamento) "
                                       "ou recue o CG",
            "curso para chegar ao estol": "recue o CG ou aumente o enflechamento",
            "tempo para 30°": "aumente a faixa do elevon, o curso ou a velocidade de aproximação, ou reduza Ixx",
            "ângulo de hélice pb/2V": "aumente a faixa do elevon na envergadura ou o curso máximo",
        }.get(c.name, fix)
    return f"{head} (meta {c.target:.3g}). A superfície não basta: {fix}."


# --------------------------------------------------------------------------- #
def figures(res: SizingResult, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    colors = {"roll": "#D55E00", "pitch": "#0072B2", "yaw": "#009E73", "elevon": "#CC79A7"}
    # 1. Planta com os comandos antes e depois.
    fig = Figure(figsize=(11, 5), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2, width_ratios=(2.4, 1))
    from aircraft.mesh import _point

    seen = set()
    for i, surf in enumerate(res.aircraft.surfaces):
        vertical = surf.kind == SURFACE_VTAIL
        ax = a2 if vertical else a1
        ys = [s.y for s in surf.sections]
        for mirror in ((1.0, -1.0) if surf.symmetric and not vertical else (1.0,)):
            def pt(y, f, surf=surf):
                c, off = surf.interpolate(y)[:2]
                p = _point(surf, y, c, off, f, mirror)
                return (p[0], p[2]) if vertical else (p[1], p[0])

            poly = [pt(y, 0.0) for y in ys] + [pt(y, 1.0) for y in ys[::-1]]
            ax.fill(*zip(*poly), facecolor="#9FB4CC", alpha=0.25, edgecolor="#5A6B80", lw=1)
            for role, m in res.maps.items():
                if m.surface_index != i or role not in res.designs:
                    continue
                d = res.designs[role]
                for dd, st in ((res.before.get(role), "old"), (d, "new")):
                    if dd is None:
                        continue
                    # O comando atual é desenhado na superfície atual.
                    on = res.original.surfaces[i] if st == "old" and res.original is not None else surf
                    first, last = float(on.sections[0].y), float(on.sections[-1].y)
                    y0, y1 = first + dd.y0 * (last - first), first + dd.y1 * (last - first)
                    yy = [y0] + [k.y for k in on.sections if y0 < k.y < y1] + [y1]
                    q = [pt(y, 1 - dd.flap_ratio, on) for y in yy] + [pt(y, 1.0, on) for y in yy[::-1]]
                    lab = ROLE_LABEL[role] + (" (atual)" if st == "old" else " (novo)")
                    kw = {} if lab in seen else {"label": lab}
                    seen.add(lab)
                    if st == "new":
                        ax.fill(*zip(*q), facecolor=colors[role], alpha=0.75, edgecolor=colors[role], lw=1.2, **kw)
                    else:
                        ax.fill(*zip(*q), facecolor="none", edgecolor="#777777", lw=1.4, ls="--", **kw)
    for t in res.tail.values():
        if t.factor == 1.0 or res.original is None:
            continue
        i = res.maps[t.role].surface_index
        surf = res.original.surfaces[i]
        ys = [s.y for s in surf.sections]
        for mirror in ((1.0, -1.0) if surf.symmetric and t.role == "pitch" else (1.0,)):
            q = []
            for y, f in [(y, 0.0) for y in ys] + [(y, 1.0) for y in ys[::-1]]:
                c, off = surf.interpolate(y)[:2]
                p = _point(surf, y, c, off, f, mirror)
                q.append((p[0], p[2]) if t.role == "yaw" else (p[1], p[0]))
            (a2 if t.role == "yaw" else a1).fill(*zip(*q), facecolor="none", edgecolor="#CC0000", lw=1.3, ls=":",
                                               label=f"{t.label} (atual)" if mirror > 0 else None)
    a1.invert_yaxis()
    for ax, t in ((a1, "Planta"), (a2, "Deriva")):
        ax.set_aspect("equal")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
    a1.set_xlabel("y [m]")
    a1.set_ylabel("x [m]")
    a2.set_xlabel("x [m]")
    a2.set_ylabel("z [m]")
    p = out / "comandos_planta.png"
    fig.savefig(p)
    paths.append(p)
    # 2. Uso de cada requisito, antes e depois.
    fig = Figure(figsize=(9, 0.55 * max(len(res.checks), 3) + 1.4), dpi=130, layout="constrained")
    ax = fig.subplots()
    old = {(c.role, c.name): c for c in res.before_checks}
    for k, c in enumerate(res.checks):
        b = old.get((c.role, c.name))
        if b is not None:
            ax.barh(k + 0.2, min(100 * b.usage, 250), 0.34, color="#A9A9A9", label="atual" if k == 0 else None)
        ax.barh(k - 0.2, min(100 * c.usage, 250), 0.34, color=colors[c.role], alpha=0.9 if c.ok else 0.45)
        ax.text(min(100 * c.usage, 250) + 1.5, k - 0.2, f"{c.value:.3g} {c.unit}", va="center", fontsize=7)
    ax.axvline(100, color="#CC0000", lw=1.3, ls="--", label="limite")
    ax.set_yticks(range(len(res.checks)), [f"{ROLE_LABEL[c.role]}: {c.name}" for c in res.checks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("uso do limite [%] (até 100 cumpre)")
    ax.set_title("Requisitos: comandos atuais (cinza) e novos (cor)", fontsize=10)
    ax.margins(x=0.12)
    fig.legend(fontsize=7, loc="outside lower right", ncols=2)
    p = out / "comandos_requisitos.png"
    fig.savefig(p)
    paths.append(p)
    # Tamanho da empenagem: o uso de cada requisito com o melhor comando.
    if res.tail:
        fig = Figure(figsize=(5.4 * len(res.tail), 4), dpi=130, layout="constrained")
        marks = ("o", "s", "^", "D")
        for ax, t in zip(np.atleast_1d(fig.subplots(1, len(res.tail))), res.tail.values()):
            x = [100 * k["area"] for k in t.trials]
            top = 1.0
            for i, n in enumerate(k for k in t.trials[0] if k != "area"):
                y = np.clip([100 * k[n] for k in t.trials], 0, 250)
                top = max(top, float(y.max()))
                ax.plot(x, y, marker=marks[i % 4], color=("#0072B2", "#D55E00", "#009E73", "#CC79A7")[i % 4], label=n)
            ax.axhline(100, color="#CC0000", ls="--", lw=1.3, label="limite")
            ax.axvline(100, color="#777777", ls=":", label="área atual")
            if t.factor != 1.0:
                ax.axvline(100 * t.factor, color="black", lw=1.4, label="escolhida")
            ax.set_ylim(0, 1.1 * top)
            ax.set_xlabel(f"área da {t.label} [% da atual]")
            ax.set_ylabel("uso do limite [%] (até 100 cumpre)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        p = out / "comandos_empenagem.png"
        fig.savefig(p)
        paths.append(p)
    # 3. Espaço de projeto.
    if res.sweeps:
        fig = Figure(figsize=(4.3 * len(res.sweeps), 4), dpi=130, layout="constrained")
        axes = np.atleast_1d(fig.subplots(1, len(res.sweeps)))
        for ax, (role, sw) in zip(axes, res.sweeps.items()):
            d = res.designs[role]
            cs = ax.contourf(100 * sw["ratio"], 100 * sw["extent"], 1e4 * sw["area"], 12, cmap="Blues")
            fig.colorbar(cs, ax=ax, label="área móvel [cm²]")
            if sw["usage"].min() < 1 < sw["usage"].max():
                ax.contour(100 * sw["ratio"], 100 * sw["extent"], sw["usage"], [1.0], colors="#CC0000",
                           linewidths=1.8)
            ax.contourf(100 * sw["ratio"], 100 * sw["extent"], sw["usage"], [1.0, 99], colors="none",
                        hatches=["///"])
            ax.plot(100 * d.flap_ratio, 100 * (d.y1 - d.y0), "o", ms=9, mfc="#FFC400", mec="black", label="escolhido")
            b = res.before.get(role)
            if b is not None:
                ax.plot(100 * b.flap_ratio, 100 * (b.y1 - b.y0), "s", ms=7, mfc="#BBBBBB", mec="black", label="atual")
            ax.set_xlabel("corda móvel [% da corda]")
            ax.set_ylabel("envergadura do comando [%]")
            ax.set_title(f"{ROLE_LABEL[role].capitalize()} a ±{d.deflection:.0f}° (hachura: não cumpre)", fontsize=9)
            ax.legend(fontsize=7)
        p = out / "comandos_espaco_projeto.png"
        fig.savefig(p)
        paths.append(p)
    return paths

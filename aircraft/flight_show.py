r"""Voo simulado para a vista 3D: decolagem, comandos, modos, esteiras e estol.

Junta, numa linha do tempo por capítulos, o que as análises da aeronave
calculam:

==================  ==========================================================
Decolagem           6-DOF com trem, atrito e efeito solo (:mod:`aircraft.sim6dof`)
Período curto       degrau duplo de profundor, comandos presos depois
Rolamento           aileron no curso até inclinar e reversão
Dutch roll          pulso de leme, comandos presos depois
Fugoide             pulso longo de profundor, comandos presos depois
Espiral             15° de inclinação inicial, comandos presos
Rajada              1−cos vertical e depois lateral, comandos presos
Esteiras            varredura lenta de α: downwash, esteira viscosa e jato
Progressão          varredura lenta até o estol profundo, faixa a faixa
Estol               motor cortado, α subindo até passar do CLmax, recuperação
Pouso               6-DOF: rampa, arredondamento, toque e corrida, com o través
==================  ==========================================================

Aerodinâmica
------------

Numa malha de α que passa do estol, o VLM com as polares das seções (Viterna
depois do clmax) dá CL, CD, Cm, o estado de cada faixa e a resposta a uma
deflexão de aileron e de profundor. A **perda de comando no estol** é a razão
entre essa resposta e a do voo em α baixo: não há fator arbitrado. O profundor
leva ainda a pressão dinâmica da esteira viscosa da asa. Com a hélice ligada,
profundor e leme são multiplicados pela razão com/sem jato do VLM.

No capítulo do estol cada semiasa voa no α dela (rolamento e uma pequena
diferença de incidência entre as asas), então a queda de asa e a autorrotação
aparecem quando a geometria leva a elas. Dentro do estol o piloto pede inclinação
para os dois lados com o aileron: com o estol na raiz a asa obedece; com o estol
na ponta o aileron está na região descolada, o amortecimento de rolamento
inverte e a aeronave cai de asa. Fora do modelo: histerese, flexibilidade e
parafuso desenvolvido.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_HTAIL, SURFACE_WING, Aircraft
from core.logging_setup import get_logger

logger = get_logger(__name__)

G = 9.80665
#: Quadros por segundo gravados (a vista interpola entre eles).
RATE = 60.0
STATE = ("x", "y", "h", "phi", "theta", "psi", "v", "alpha", "beta", "p", "q", "r", "de", "da", "dr",
         "throttle", "n")
CHAPTERS = ("decolagem", "curto", "rolamento", "dutch", "fugoide", "espiral", "rajada", "esteiras", "progressao",
            "estol", "pouso")
CHAPTER_LABEL = {"decolagem": "Decolagem", "curto": "Período curto", "rolamento": "Rolamento",
                 "dutch": "Dutch roll", "fugoide": "Fugoide", "espiral": "Espiral", "esteiras": "Esteiras",
                 "progressao": "Progressão do estol", "estol": "Estol em voo", "rajada": "Rajada",
                 "pouso": "Pouso"}


def _comma(text: str) -> str:
    """Vírgula decimal nos textos mostrados."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", str(text))


# --------------------------------------------------------------------------- #
@dataclass
class ShowTables:
    """Aerodinâmica por α (graus), com o estol, e as derivadas fixas."""

    alpha: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    # Por radiano de deflexão.
    cl_de: np.ndarray
    cm_de: np.ndarray
    croll_da: np.ndarray
    cn_da: np.ndarray
    # Faixas da asa: posição, cl, estolada em α, α de estol.
    strip_y: np.ndarray
    strip_cl: np.ndarray                   # (nα, faixas)
    strip_ratio: np.ndarray                # cl / clmax
    strip_alpha_stall: np.ndarray          # α da aeronave em que a faixa estola
    strip_area: np.ndarray
    tail_alpha_stall: float
    # Esteira da asa na empenagem.
    eps: np.ndarray
    q_tail: np.ndarray
    wake_clearance: np.ndarray             # empenagem − centro da esteira [m]
    wake_half: np.ndarray
    # Constantes.
    der: Dict[str, float] = field(default_factory=dict)
    yaw: Dict[str, float] = field(default_factory=dict)
    limits: Dict[str, float] = field(default_factory=dict)       # rad
    names: Dict[str, str] = field(default_factory=dict)
    s: float = 1.0
    c: float = 1.0
    b: float = 1.0
    # Jato da hélice: ganho de comando por velocidade, com tração cheia.
    prop_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    prop_pitch: np.ndarray = field(default_factory=lambda: np.zeros(0))
    prop_yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    thrust_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    thrust_n: np.ndarray = field(default_factory=lambda: np.zeros(0))
    prop: Optional[dict] = None                                 # x, y, z, diâmetro, rpm, sentido, nº
    elevon: bool = False                    # uma superfície só arfa e rola (asa voadora)
    #: Arrasto de perfil por faixa (nα, faixas); vazio = sem guinada pelo estol.
    strip_cd: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    #: Depois do fim da tabela (α até 90°): placa plana, para o voo que passa
    #: dela. Chaves alpha, cl, cd, cm, strip_cl, strip_cd; vazio = congela.
    deep: Dict[str, np.ndarray] = field(default_factory=dict)
    #: Curso com o bordo de fuga para cima [rad], quando é diferente.
    limits_up: Dict[str, float] = field(default_factory=dict)

    def limit(self, role: str, sign: float) -> float:
        """Curso [rad] no sentido de ``sign`` (positivo: bordo de fuga desce)."""
        full = self.limits.get(role, 0.4)
        return getattr(self, "limits_up", {}).get(role, full) if sign < 0 else full

    def clip(self, role: str, value):
        return np.clip(value, -self.limit(role, -1.0), self.limit(role, 1.0))

    @property
    def nose_up(self) -> float:
        """Sentido do profundor que cabra: −1 (bordo de fuga para cima) atrás do CG."""
        return math.copysign(1.0, float(self.cm_de[self.i_ref]))

    def set_nose_up(self, travel: float) -> None:
        """Troca só o curso para cabrar [rad]."""
        if self.nose_up < 0:
            self.limits_up = dict(getattr(self, "limits_up", {}), pitch=travel)
        else:
            self.limits_up = dict(getattr(self, "limits_up", {}), pitch=self.limit("pitch", -1.0))
            self.limits["pitch"] = travel

    @property
    def i_ref(self) -> int:
        return int(np.argmin(np.abs(self.alpha - 4.0)))

    @property
    def alpha_peak(self) -> float:
        return float(self.alpha[int(np.argmax(self.cl))])

    @property
    def cl_max(self) -> float:
        return float(np.max(self.cl))

    def at(self, table: np.ndarray, alpha: float) -> float:
        return float(np.interp(alpha, self.alpha, table))

    def thrust(self, v: float) -> float:
        return float(np.interp(v, self.thrust_v, self.thrust_n)) if self.thrust_v.size else 0.0

    def prop_gain(self, role: str, v: float, throttle: float) -> float:
        """Ganho de eficácia do comando na esteira da hélice."""
        tab = self.prop_pitch if role == "pitch" else self.prop_yaw if role == "yaw" else np.zeros(0)
        if not tab.size:
            return 1.0
        return 1.0 + (float(np.interp(v, self.prop_v, tab)) - 1.0) * float(np.clip(throttle, 0.0, 1.0))

    def retained(self, role: str, alpha: float) -> float:
        """Eficácia que sobra em α, em relação a α = 4° (1 = toda)."""
        tab = {"roll": self.croll_da, "pitch": self.cm_de * self.q_tail}.get(role)
        if tab is None:
            return 1.0
        ref = tab[self.i_ref]
        return float(np.interp(alpha, self.alpha, tab) / ref) if abs(ref) > 1e-9 else 1.0

    def stalled_fraction(self, alpha: float) -> float:
        a = self.strip_area
        return float(a[self.strip_alpha_stall <= alpha].sum() / max(a.sum(), 1e-12))


def _deep_stall(aircraft: Aircraft, mesh, wing, alpha, cl, cd, cm, strip_cl, strip_cd) -> Dict[str, np.ndarray]:
    """CL, CD e Cm de placa plana além do último α da tabela.

    Com tudo descolado a força é normal à corda: ``CN = CD90·senα/(0,44 +
    0,56·senα)``, com ``CD90 = 1,11 + 0,018·AR`` (Viterna e Corrigan), e o
    centro de pressão recua de ~25 % para 50 % da corda, ``xcp = 0,5 −
    0,175·(1 − 2α/π)`` (Montgomerie). É esse recuo que empurra o nariz para
    baixo; congelar o Cm da tabela deixaria a asa voadora girar até α = 90°.
    A passagem da tabela para a placa leva 12°."""
    flat = np.where(~np.asarray(mesh.strip_vertical, bool))[0]
    area, chord = np.asarray(mesh.strip_area)[flat], np.asarray(mesh.strip_chord)[flat]
    nose, twist = np.asarray(mesh.strip_le)[flat], np.asarray(mesh.strip_twist)[flat]
    nose = nose[:, 0] if nose.ndim == 2 else nose
    s, c = aircraft.reference_area, aircraft.reference_chord
    cd90 = 1.11 + 0.018 * aircraft.reference_span ** 2 / s
    grid = np.concatenate([[alpha[-1]], np.arange(alpha[-1] + 3.0, 90.0, 4.0), [90.0]])

    def plate(a):
        a = np.radians(np.clip(a, 1.0, 90.0))
        return cd90 * np.sin(a) / (0.44 + 0.56 * np.sin(a)), 0.5 - 0.175 * (1.0 - 2.0 * a / math.pi)

    out = {k: [] for k in ("cl", "cd", "cm", "strip_cl", "strip_cd")}
    for a in grid:
        cn, xcp = plate(a + twist)
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        k = min((a - alpha[-1]) / 12.0, 1.0)
        total = float(np.sum(area * cn)) / s
        moment = -float(np.sum(area * cn * (nose + xcp * chord - aircraft.cg_x))) / (s * c)
        cw, _x = plate(a + np.asarray(mesh.strip_twist)[wing])
        for name, now, then in (("cl", cl[-1], total * ca), ("cd", cd[-1], total * sa + 0.02), ("cm", cm[-1], moment),
                                ("strip_cl", strip_cl[-1], cw * ca), ("strip_cd", strip_cd[-1], cw * sa + 0.02)):
            out[name].append((1 - k) * now + k * then)
    return {"alpha": grid, **{k: np.array(v) for k, v in out.items()}}


def control_words(text: str, elevon: bool) -> str:
    """Na asa voadora, profundor e aileron são o mesmo elevon."""
    if not elevon:
        return text
    for a, b in (("ao aileron", "ao elevon"), ("Profundor", "Elevon (arfar)"), ("profundor", "elevon (arfar)"),
                 ("Aileron", "Elevon (rolar)"), ("aileron", "elevon (rolar)")):
        text = text.replace(a, b)
    return text


@dataclass
class Chapter:
    key: str
    label: str
    t: np.ndarray
    data: Dict[str, np.ndarray]
    loads: Optional[np.ndarray] = None
    events: List[Tuple[float, str]] = field(default_factory=list)
    metrics: List[Tuple[str, str]] = field(default_factory=list)
    note: str = ""

    def __post_init__(self) -> None:
        self.events = [(t, _comma(x)) for t, x in self.events]
        self.metrics = [(_comma(k), _comma(v)) for k, v in self.metrics]
        self.note = _comma(self.note)

    def use_elevon(self) -> None:
        """Troca os nomes dos comandos nos textos do capítulo."""
        self.events = [(t, control_words(x, True)) for t, x in self.events]
        self.metrics = [(control_words(k, True), control_words(v, True)) for k, v in self.metrics]
        self.note = control_words(self.note, True)

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if self.t.size else 0.0

    def frame(self, t: float) -> Dict[str, float]:
        t = float(np.clip(t, 0.0, self.duration))
        out = {k: float(np.interp(t, self.t, v)) for k, v in self.data.items()}
        out["t"] = t
        if self.loads is not None:
            out["loads"] = np.array([np.interp(t, self.t, self.loads[:, k]) for k in range(self.loads.shape[1])])
        return out


@dataclass
class FlightShow:
    """Tudo o que a vista 3D precisa, sem referência a solver algum."""

    aircraft: Aircraft
    tables: ShowTables
    chapters: List[Chapter]
    mass: float
    inertia: Tuple[float, float, float]
    density: float
    neutral_point: float
    v_cruise: float
    v_stall: float
    v_rotation: float
    wheels: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))     # contato, eixos da geometria
    modes: List[object] = field(default_factory=list)
    takeoff: object = None
    folder: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return sum(c.duration for c in self.chapters)

    def starts(self) -> List[float]:
        return list(np.concatenate([[0.0], np.cumsum([c.duration for c in self.chapters])[:-1]]))

    def locate(self, t: float) -> Tuple[int, float]:
        """Capítulo e tempo local de um instante da linha do tempo."""
        s = self.starts()
        k = int(np.clip(np.searchsorted(s, t + 1e-9, side="right") - 1, 0, len(s) - 1))
        return k, float(np.clip(t - s[k], 0.0, self.chapters[k].duration))

    def static_margin(self) -> float:
        return (self.neutral_point - self.aircraft.cg_x) / self.aircraft.reference_chord

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"Massa simulada [kg]": self.mass, "V de estol [m/s]": self.v_stall,
                                  "V de rotação [m/s]": self.v_rotation, "V de cruzeiro [m/s]": self.v_cruise,
                                  "Margem estática [%]": 100 * self.static_margin()}
        for c in self.chapters:
            for k, v in c.metrics:
                out[f"{c.label}: {k}"] = v
        return out


# --------------------------------------------------------------------------- #
def build_show_tables(aircraft: Aircraft, bank, settings, aero, parasite: float = 0.0, propellers=None,
                      thrust: Optional[Callable[[float], float]] = None, v_stall: float = 9.0, v_top: float = 30.0,
                      progress: Callable[[int, int, str], None] = lambda *_a: None,
                      cancelled: Callable[[], bool] = lambda: False, airfoils=None) -> ShowTables:
    """Tabelas por α com o estol.

    Args:
        aero: :class:`aircraft.sim6dof.AeroTables` (derivadas e papéis dos comandos).
        propellers: Função ``V -> [Propeller]`` da esteira, ou ``None``.
    """
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.control_sizing import _elevon_pair
    from aircraft.tail_wake import analyze_tail_wake

    st = copy.deepcopy(settings)
    st.trim_control = ""
    st.viscous = True
    st.nonlinear_lift = True
    st.runtime_propellers = []
    an = AircraftAnalyzer(aircraft, bank, st, parasite_cd=parasite, trim_control="", airfoils=airfoils)
    mesh = an.mesh
    roles = aero.roles
    step = 8.0
    rad = math.radians(step)
    grid = np.concatenate([np.arange(-6.0, 8.0, 2.0), np.arange(8.0, 27.0, 1.0)])
    wing_id = next(i for i, s in enumerate(aircraft.surfaces) if s.kind == SURFACE_WING)
    wing = np.where((np.asarray(mesh.strip_surface) == wing_id) & (mesh.strip_y >= -1e-9))[0]
    wing = wing[np.argsort(mesh.strip_y[wing])]
    tail_id = next((i for i, s in enumerate(aircraft.surfaces) if s.kind == SURFACE_HTAIL), None)
    tail = np.where(np.asarray(mesh.strip_surface) == tail_id)[0] if tail_id is not None else np.zeros(0, int)
    rows, cls, cds, ratio, margin, tail_m = [], [], [], [], [], []
    done: List[float] = []
    for k, a in enumerate(grid):
        if cancelled():
            break
        try:
            p = an.evaluate(float(a))
            base = an.last_neutral          # a mesma solução do ponto, sem resolver de novo
            de = an._solve(float(a), {roles["pitch"]: -step}) if "pitch" in roles else None
            da = an._solve(float(a), {roles["roll"]: step}) if "roll" in roles else None
        except Exception as exc:  # noqa: BLE001 - pós-estol sem convergência: fica até aqui
            logger.warning("Tabela do voo simulado parou em α = %.0f°: %s", a, exc)
            break
        rows.append((p.cl, p.cd, p.cm,
                     (base.cl - de.cl) / rad if de is not None else 0.0,
                     (base.cm - de.cm) / rad if de is not None else 0.0,
                     -(da.croll - base.croll) / rad if da is not None else 0.0,
                     -(da.cn - base.cn) / rad if da is not None else 0.0))
        cls.append([p.strips[i].cl for i in wing])
        cds.append([p.strips[i].cd for i in wing])
        ratio.append([p.strips[i].cl / p.strips[i].cl_max if p.strips[i].cl_max > 0 else np.nan for i in wing])
        margin.append([p.strips[i].margin for i in wing])
        tail_m.append(min((p.strips[i].margin for i in tail), default=np.inf))
        done.append(float(a))
        progress(k + 1, len(grid), f"α = {a:.0f}°")
    if len(done) < 6:
        raise ValueError("O VLM com as polares não convergiu em ângulos suficientes para o voo simulado.")
    al = np.array(done)
    r = np.array(rows)
    stalled = np.logical_or.accumulate(np.array(margin) < 0, axis=0)
    a_stall = np.array([al[np.argmax(col)] if col.any() else np.inf for col in stalled.T])
    # Entre dois ângulos da malha, o estol da faixa sai por interpolação da margem.
    m = np.array(margin)
    for j in range(m.shape[1]):
        i = int(np.argmax(stalled[:, j])) if stalled[:, j].any() else 0
        if i > 0 and m[i - 1, j] > 0 > m[i, j]:
            a_stall[j] = al[i - 1] + (al[i] - al[i - 1]) * m[i - 1, j] / (m[i - 1, j] - m[i, j])

    def smooth(v, onset):
        """Média de 3 pontos só depois do início do estol, onde a solução
        salta entre células de estol vizinhas."""
        out = v.copy()
        for i in range(1, len(v) - 1):
            if al[i] > onset:
                out[i] = 0.25 * v[i - 1] + 0.5 * v[i] + 0.25 * v[i + 1]
        return out

    onset = float(np.min(a_stall)) if np.isfinite(a_stall).any() else np.inf
    cols = [smooth(r[:, k], min(onset, 14.0)) for k in range(7)]
    tm = np.array(tail_m)
    tail_stall = float(al[np.argmax(tm < 0)]) if np.any(tm < 0) else math.inf
    # Esteira da asa na empenagem.
    eps, qt, clr, half = (np.zeros_like(al), np.ones_like(al), np.full_like(al, 9.0), np.zeros_like(al))
    if tail_id is not None and not cancelled():
        sub = al[::2] if len(al) > 10 else al
        cdv = [r[int(np.argmin(np.abs(al - a))), 1] for a in al]
        try:
            tw = analyze_tail_wake(aircraft, list(sub), analyzer=an, position_study=False,
                                   wing_cd0=lambda a: max(float(np.interp(a, al, cdv)) - parasite - 0.0, 0.008))
            ta = np.array([p.alpha for p in tw.points])
            eps, qt, clr, half = (np.interp(al, ta, [getattr(p, k) for p in tw.points])
                                  for k in ("epsilon", "q_ratio", "clearance", "wake_half_width"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Esteira na empenagem indisponível: %s", exc)
    tab = ShowTables(al, cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6],
                     np.asarray(mesh.strip_y)[wing], np.array(cls), np.array(ratio), a_stall,
                     np.asarray(mesh.strip_area)[wing], tail_stall, eps, qt, clr, half, der=dict(aero.der),
                     yaw=dict(aero.ctl.get("yaw", {})),
                     limits={k: math.radians(v) for k, v in aero.ctl_max.items()}, names=dict(roles),
                     limits_up={k: math.radians(v) for k, v in getattr(aero, "ctl_up", {}).items()},
                     s=aero.s, c=aero.c, b=aero.b)
    tab.strip_cd = np.array(cds)
    if al[-1] < 80.0:
        tab.deep = _deep_stall(aircraft, mesh, wing, al, tab.cl, tab.cd, tab.cm, tab.strip_cl, tab.strip_cd)
    tab.elevon = tail_id is None and {"pitch", "roll"} <= set(roles) and _elevon_pair(
        aircraft.surfaces[wing_id]) is not None
    if thrust is not None:
        tab.thrust_v = np.linspace(0.0, max(v_top * 1.4, 30.0), 60)
        tab.thrust_n = np.maximum([float(thrust(v)) for v in tab.thrust_v], 0.0)
    if propellers is not None and not cancelled():
        _propwash_gain(tab, aircraft, st, propellers, v_stall, v_top)
    return tab


def _propwash_gain(tab: ShowTables, aircraft, settings, propellers, v_stall: float, v_top: float) -> None:
    """Razão com/sem jato da eficácia de profundor e leme, no VLM linear."""
    from aircraft.analysis import AircraftAnalyzer

    speeds = np.array([0.5 * v_stall, 0.8 * v_stall, 1.1 * v_stall, 1.5 * v_stall, max(v_top, 2.0 * v_stall)])
    free = AircraftAnalyzer(aircraft, None, settings, propellers=[])
    pitch, yaw = [], []

    def power(an, name, attr):
        p = an.solver.solve(4.0, deflections={name: 4.0})
        m = an.solver.solve(4.0, deflections={name: -4.0})
        return getattr(p, attr) - getattr(m, attr)

    ref = {k: power(free, tab.names[k], a) for k, a in (("pitch", "cm"), ("yaw", "cn")) if k in tab.names}
    for v in speeds:
        props = propellers(float(v))
        if not props:
            return
        an = AircraftAnalyzer(aircraft, None, settings, propellers=props)
        pitch.append(power(an, tab.names["pitch"], "cm") / ref["pitch"] if "pitch" in ref else 1.0)
        yaw.append(power(an, tab.names["yaw"], "cn") / ref["yaw"] if "yaw" in ref else 1.0)
    p = props[0]
    tab.prop_v, tab.prop_pitch, tab.prop_yaw = speeds, np.clip(pitch, 0.5, 6.0), np.clip(yaw, 0.5, 6.0)
    tab.prop = {"x": p.x, "y": p.y, "z": p.z, "diameter": p.diameter, "rpm": p.rpm, "clockwise": p.clockwise,
                "count": len(props)}


# --------------------------------------------------------------------------- #
# Voo livre
# --------------------------------------------------------------------------- #
class FreeFlight:
    """Integra a aeronave no ar (sem trem) com um piloto dado."""

    def __init__(self, tab: ShowTables, mass: float, inertia, rho: float, propwash: bool = True) -> None:
        self.tab, self.m, self.inertia, self.rho, self.propwash = tab, mass, inertia, rho, propwash
        self.fast = 0.01
        #: Diferença de incidência entre as semiasas [°] (> 0: a direita tem
        #: mais e estola antes). Com ``split`` cada semiasa voa no α dela.
        self.asymmetry = 0.0
        self.split = False
        #: Teste no estol: tempo mantendo o estol [s] e inclinação pedida ao
        #: aileron para cada lado [°].
        self.stall_hold = 3.6
        self.stall_bank = 15.0
        #: Tempo de reação do piloto no estol [s].
        self.pilot_delay = 0.25
        #: Ar em movimento ``t -> (través vindo da direita, corrente para cima)`` [m/s].
        self.gust: Optional[Callable[[float], Tuple[float, float]]] = None
        self._air = (0.0, 0.0)
        #: Rajadas do capítulo Rajada: vertical, lateral [m/s] e duração [s].
        self.gust_case = (3.0, 3.0, 0.6)
        self._halves = None
        deep = getattr(tab, "deep", None) or {}
        #: CL, CD e Cm da tabela seguidos pela placa plana.
        self._force = {k: np.concatenate([getattr(tab, k), deep[k][1:]]) if deep else getattr(tab, k)
                       for k in ("cl", "cd", "cm")}
        self._alpha = np.concatenate([tab.alpha, deep["alpha"][1:]]) if deep else tab.alpha

    def _at(self, name: str, alpha: float) -> float:
        return float(np.interp(alpha, self._alpha, self._force[name]))

    def _control(self, alpha: float) -> float:
        """Eficácia dos comandos além da tabela: cai para 30 % em α = 60°."""
        return float(np.interp(alpha, (self.tab.alpha[-1], 60.0), (1.0, 0.3))) if self.tab.alpha[-1] < 60.0 else 1.0

    # -- semiasas separadas ------------------------------------------------ #
    def _prepare_halves(self):
        t = self.tab
        cl = np.array(t.strip_cl, float)
        cd = np.array(t.strip_cd, float) if t.strip_cd.shape == cl.shape else np.zeros_like(cl)
        # A solução salta entre células de estol vizinhas: média entre faixas e
        # entre ângulos, só depois do início do estol.
        late = t.alpha > np.min(t.strip_alpha_stall)
        for m in (cl, cd):
            pad = np.pad(m, ((1, 1), (1, 1)), mode="edge")
            soft = sum(w * pad[1 + i:pad.shape[0] - 1 + i, 1 + j:pad.shape[1] - 1 + j] for i, a in
                       ((-1, 0.25), (0, 0.5), (1, 0.25)) for j, b in ((-1, 0.25), (0, 0.5), (1, 0.25))
                       for w in (a * b,))
            m[late] = soft[late]
        deep = getattr(t, "deep", None) or {}
        if deep:
            cl = np.vstack([cl, deep["strip_cl"][1:]])
            cd = np.vstack([cd, deep["strip_cd"][1:]])
        arm = np.abs(t.strip_y)
        w = t.strip_area * arm / (t.s * t.b)
        self._halves = (cl, cd, arm, w, 1.0)
        # Escala para que, longe do estol, o amortecimento seja o Clp do VLM.
        i = t.i_ref
        slope = np.degrees((cl[i + 1] - cl[i - 1]) / (t.alpha[i + 1] - t.alpha[i - 1]))
        strip_clp = -2.0 * float(np.sum(w * slope * 2.0 * arm / t.b))
        self._halves = (cl, cd, arm, w, float(np.clip(t.der["Clp"] / strip_clp, 0.3, 1.5)))

    def halves(self, alpha: float, p: float, va: float) -> Tuple[float, float]:
        """(Cl, Cn) da diferença entre as semiasas: rolamento e assimetria.

        A que desce tem α local maior (``p·y/V``). Antes do estol isso freia o
        rolamento; depois do clmax a sustentação dela cai e o rolamento se
        alimenta sozinho (autorrotação), com o arrasto puxando o nariz.
        """
        if self._halves is None:
            self._prepare_halves()
        t = self.tab
        cl, cd, arm, w, k = self._halves
        da = np.degrees(p * arm / va) + 0.5 * self.asymmetry
        col = np.arange(len(arm))

        def look(m, a):
            f = np.clip(np.interp(a, self._alpha, np.arange(len(self._alpha))), 0, len(self._alpha) - 1.001)
            i = f.astype(int)
            return m[i, col] * (1 - f + i) + m[i + 1, col] * (f - i)

        right, left = alpha + da, alpha - da
        return (-k * float(np.sum(w * (look(cl, right) - look(cl, left)))),
                float(np.sum(w * (look(cd, right) - look(cd, left)))))

    # ------------------------------------------------------------------ #
    def trim(self, v: float) -> Tuple[float, float, float]:
        """(α [°], δe [rad], manete) do voo nivelado; CL no máximo do pico."""
        t = self.tab
        q = 0.5 * self.rho * v * v * t.s
        need = self.m * G / q
        top = int(np.argmax(t.cl)) + 1
        de, thr, a = 0.0, 0.5, 4.0
        for _ in range(30):
            a = float(np.interp(need - t.at(t.cl_de, a) * de, t.cl[:top], t.alpha[:top]))
            g = self._gain("pitch", v, thr)
            cmd = t.at(t.cm_de, a) * t.at(t.q_tail, a) * g
            de = -t.at(t.cm, a) / cmd if abs(cmd) > 1e-6 else 0.0
            thr = float(np.clip(t.at(t.cd, a) * q / max(t.thrust(v), 1e-6), 0.0, 1.0))
        return a, float(t.clip("pitch", de)), thr

    def _gain(self, role: str, v: float, thr: float) -> float:
        return self.tab.prop_gain(role, v, thr) if self.propwash else 1.0

    def deriv(self, y, cmd, out=None):
        t = self.tab
        _x, _y, _z, u, v, w, phi, th, psi, p, q, r = y
        de, da, dr, thr = cmd
        cf, sf, ct, st_, cp, sp = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th), math.cos(psi), \
            math.sin(psi)
        ua, vb, wa = u, v, w
        side, up = self._air
        if side or up:                      # velocidade em relação ao ar (vento na terra: −y e −z)
            ua -= -side * ct * sp + up * st_
            vb -= -side * (sf * st_ * sp + cf * cp) - up * sf * ct
            wa -= -side * (cf * st_ * sp - sf * cp) - up * cf * ct
        va = max(math.sqrt(ua * ua + vb * vb + wa * wa), 1.0)
        alpha = math.degrees(math.atan2(wa, ua))
        beta = math.asin(max(-1.0, min(1.0, vb / va)))
        qs = 0.5 * self.rho * va * va * t.s
        d = t.der
        ph, qh, rh = p * t.b / (2 * va), q * t.c / (2 * va), r * t.b / (2 * va)
        gp, gy = self._gain("pitch", va, thr), self._gain("yaw", va, thr)
        qt = t.at(t.q_tail, alpha)
        hold = self._control(alpha)
        gp, gy, da = gp * hold, gy * hold, da * hold
        cl = self._at("cl", alpha) + d["CLq"] * qh + t.at(t.cl_de, alpha) * qt * gp * de
        cd = self._at("cd", alpha)
        # α̇ ≈ q no período curto: os dois amortecimentos somam.
        cm = self._at("cm", alpha) + (d["Cmq"] + d.get("Cmadot", 0.0)) * qh + t.at(t.cm_de, alpha) * qt * gp * de
        yc = t.yaw
        cy = d["CYbeta"] * beta + d["CYp"] * ph + d["CYr"] * rh + yc.get("CY", 0.0) * gy * dr
        half_l, half_n = self.halves(alpha, p, va) if self.split else (d["Clp"] * ph, 0.0)
        cr = d["Clbeta"] * beta + half_l + d["Clr"] * rh + t.at(t.croll_da, alpha) * da \
            + yc.get("Cl", 0.0) * gy * dr
        cn = d["Cnbeta"] * beta + d["Cnp"] * ph + d["Cnr"] * rh + t.at(t.cn_da, alpha) * da \
            + yc.get("Cn", 0.0) * gy * dr + half_n
        a = math.radians(alpha)
        ca, sa = math.cos(a), math.sin(a)
        m = self.m
        fx = qs * (-cd * ca + cl * sa) + thr * t.thrust(va) - m * G * st_
        fy = qs * cy + m * G * sf * ct
        fz = qs * (-cd * sa - cl * ca) + m * G * cf * ct
        ixx, iyy, izz = self.inertia
        lx, my, nz = qs * t.b * cr, qs * t.c * cm, qs * t.b * cn
        if out is not None:
            out.update(alpha=alpha, beta=math.degrees(beta), v=va, n=qs * (cl * ca + cd * sa) / (m * G))
        ct = ct if abs(ct) > 1e-4 else 1e-4
        return np.array([
            ct * cp * u + (sf * st_ * cp - cf * sp) * v + (cf * st_ * cp + sf * sp) * w,
            ct * sp * u + (sf * st_ * sp + cf * cp) * v + (cf * st_ * sp - sf * cp) * w,
            -st_ * u + sf * ct * v + cf * ct * w,
            fx / m - (q * w - r * v), fy / m - (r * u - p * w), fz / m - (p * v - q * u),
            p + (q * sf + r * cf) * st_ / ct, q * cf - r * sf, (q * sf + r * cf) / ct,
            (lx - (izz - iyy) * q * r) / ixx, (my - (ixx - izz) * p * r) / iyy, (nz - (iyy - ixx) * p * q) / izz])

    def start(self, v: float, alpha: float, h: float = 60.0, phi: float = 0.0) -> np.ndarray:
        a = math.radians(alpha)
        return np.array([0, 0, -h, v * math.cos(a), 0, v * math.sin(a), phi, a, 0, 0, 0, 0], float)

    def fly(self, y0, pilot: Callable, t_end: float, stop: Optional[Callable] = None) -> Tuple[np.ndarray, Dict]:
        """RK4; ``pilot(t, y, info) -> (δe, δa, δr, manete)`` [rad, 0–1]."""
        dt = self.fast
        y = np.array(y0, float)
        hist = {k: [] for k in STATE}
        ts = []
        t = 0.0
        info: Dict[str, float] = {}
        self._air = (0.0, 0.0)
        self.deriv(y, (0, 0, 0, 0), info)
        while t <= t_end + 1e-9:
            self._air = self.gust(t) if self.gust is not None else (0.0, 0.0)
            de, da, dr, thr = pilot(t, y, info)
            cmd = tuple(float(self.tab.clip(k, c))
                        for c, k in ((de, "pitch"), (da, "roll"), (dr, "yaw"))) + (float(np.clip(thr, 0, 1)),)
            k1 = self.deriv(y, cmd, info)
            ts.append(t)
            for k, v in zip(STATE, (y[0], y[1], -y[2], *np.degrees(y[6:9]), info["v"], info["alpha"], info["beta"],
                                    *np.degrees(y[9:12]), *np.degrees(cmd[:3]), cmd[3], info["n"])):
                hist[k].append(float(v))
            if stop is not None and stop(t, y, info):
                break
            k2 = self.deriv(y + dt / 2 * k1, cmd)
            k3 = self.deriv(y + dt / 2 * k2, cmd)
            k4 = self.deriv(y + dt * k3, cmd)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
            if not np.all(np.isfinite(y)) or abs(y[7]) > 1.45 or y[2] > -1.0:
                break
        return np.array(ts), {k: np.array(v) for k, v in hist.items()}


def _resample(t: np.ndarray, data: Dict[str, np.ndarray], loads=None):
    n = max(int(round(t[-1] * RATE)), 1)
    tt = np.linspace(0.0, t[-1], n + 1)
    d = {k: np.interp(tt, t, v) for k, v in data.items()}
    ld = np.column_stack([np.interp(tt, t, loads[:, k]) for k in range(loads.shape[1])]) if loads is not None else None
    return tt, d, ld


def _peaks(t: np.ndarray, x: np.ndarray) -> List[int]:
    return [i for i in range(1, len(x) - 1) if x[i] >= x[i - 1] and x[i] > x[i + 1]]


def _mode_text(m) -> List[Tuple[str, str]]:
    """Modo linear em palavras: período e amortecimento, ou constante de tempo."""
    if m is None:
        return []
    out = []
    if math.isfinite(m.period):
        out.append(("período do modo linear", f"{m.period:.2f} s"))
    if math.isfinite(m.zeta):
        out.append(("amortecimento ζ", f"{m.zeta:.2f}"))
    if math.isfinite(m.time_half):
        out.append(("tempo para cair à metade", f"{m.time_half:.2f} s"))
    if math.isfinite(m.time_double):
        out.append(("tempo para dobrar", f"{m.time_double:.1f} s"))
    if m.criterion:
        out.append((f"critério {m.criterion}", "atende" if m.ok else "não atende"))
    return out


# --------------------------------------------------------------------------- #
def takeoff_chapter(sim, plane) -> Chapter:
    """Decolagem do 6-DOF no formato da vista."""
    t = sim.t
    phi = np.radians(sim.phi)
    grad = (lambda x: np.gradient(x, t)) if t.size > 2 else np.zeros_like
    data = {"x": sim.x, "y": sim.y, "h": sim.h, "phi": sim.phi, "theta": sim.theta, "psi": sim.psi, "v": sim.v,
            "wind": sim.wind,
            "alpha": sim.alpha, "beta": sim.beta, "p": np.degrees(grad(phi)), "q": sim.q, "r": grad(sim.psi),
            "de": sim.elevator, "da": sim.aileron, "dr": sim.rudder,
            "throttle": np.minimum(1.0, t / 0.5), "n": np.ones_like(t)}
    tt, d, ld = _resample(t, data, sim.loads)
    e = sim.events
    c = Chapter("decolagem", CHAPTER_LABEL["decolagem"], tt, d, ld, note="Corrida, rotação em torno do trem e saída "
                "do chão, com efeito solo.")

    def ok(k):
        return math.isfinite(e.get(k, math.nan))

    if ok("t_rot"):
        c.events.append((e["t_rot"], f"Rotação a {e['vr']:.1f} m/s"))
        c.metrics += [("início da rotação", f"{e['t_rot']:.2f} s, {np.interp(e['t_rot'], t, sim.x):.1f} m")]
    if ok("t_lof"):
        c.events.append((e["t_lof"], f"Saiu do chão: {e['x_lof']:.1f} m de pista"))
        c.metrics += [("tempo até sair do chão", f"{e['t_lof']:.2f} s"), ("pista até sair do chão", f"{e['x_lof']:.1f} m"),
                      ("V ao sair do chão", f"{e['v_lof']:.1f} m/s")]
        if ok("t_rot"):
            c.metrics.append(("duração da rotação", f"{e['t_lof'] - e['t_rot']:.2f} s"))
    if ok("theta_max"):
        c.metrics.append(("atitude máxima", f"{e['theta_max']:.1f}°"))
    if ok("q_max"):
        c.metrics.append(("maior taxa de arfagem", f"{e['q_max']:.0f}°/s"))
    if ok("x_target"):
        c.metrics.append(("pista até a altura alvo", f"{e['x_target']:.1f} m"))
    if sim.wind.size and np.max(np.abs(sim.wind)) > 0.05:
        c.metrics += [("vento de través, máximo", f"{np.max(np.abs(sim.wind)):.1f} m/s"),
                      ("desvio lateral no chão", f"{e.get('y_ground', 0.0):.2f} m")]
    if "tail_strike_s" in e:
        c.events.append((e["tail_strike_s"], "A cauda tocou o chão"))
    c.events.sort()
    c.__post_init__()
    return c


def landing_chapter(sim, plane) -> Chapter:
    """Pouso do 6-DOF no formato da vista."""
    phi, psi = np.radians(sim.phi), np.radians(sim.psi)
    t = sim.t
    grad = (lambda x: np.gradient(x, t)) if t.size > 2 else np.zeros_like
    data = {"x": sim.x, "y": sim.y, "h": sim.h, "phi": sim.phi, "theta": sim.theta, "psi": sim.psi, "v": sim.v,
            "alpha": sim.alpha, "beta": sim.beta, "p": np.degrees(grad(phi)), "q": sim.q, "r": np.degrees(grad(psi)),
            "de": sim.elevator, "da": sim.aileron, "dr": sim.rudder, "throttle": sim.throttle,
            "n": np.ones_like(t), "wind": sim.wind}
    # Parado, α e β não têm sentido: o ar quase não se move.
    slow = np.clip(sim.v / 3.0, 0.0, 1.0)
    data["alpha"], data["beta"] = sim.alpha * slow, sim.beta * slow
    tt, d, ld = _resample(t, data, sim.loads)
    e = sim.events
    c = Chapter("pouso", CHAPTER_LABEL["pouso"], tt, d, ld,
                note="Rampa com motor reduzido, arredondamento, toque e corrida com freio.")
    has = lambda k: math.isfinite(e.get(k, math.nan))  # noqa: E731
    if has("t_flare"):
        c.events.append((e["t_flare"], "Arredondamento, motor cortado"))
    if has("x_td"):
        i = int(np.searchsorted(t, e["t_td"]))
        i = min(i, len(t) - 1)
        c.events.append((e["t_td"], f"Toque a {e['v_td']:.1f} m/s, descendo {max(e['sink_td'], 0):.1f} m/s"))
        c.metrics += [("V no toque", f"{e['v_td']:.1f} m/s"), ("razão de descida no toque", f"{e['sink_td']:.2f} m/s"),
                      ("distância do toque, desde o início", f"{e['x_td']:.1f} m"),
                      ("inclinação e guinada no toque", f"{round(sim.phi[i]) + 0:d}° e {round(sim.psi[i]) + 0:d}°")]
    if has("roll_landing"):
        c.metrics.append(("corrida no chão", f"{e['roll_landing']:.1f} m"))
    if has("y_max"):
        c.metrics.append(("desvio lateral máximo", f"{e['y_max']:.2f} m"))
    if sim.wind.size and np.max(np.abs(sim.wind)) > 0.05:
        c.metrics.append(("vento de través, máximo", f"{np.max(np.abs(sim.wind)):.1f} m/s"))
    if has("load_max"):
        c.metrics.append(("maior carga numa roda", f"{e['load_max']:.0f} N"))
    if has("tail_strike_s"):
        c.events.append((e["tail_strike_s"], "A cauda tocou o chão"))
    c.events.sort()
    c.__post_init__()
    return c


def build_chapters(ff: FreeFlight, v_cruise: float, v_stall: float, modes: Sequence[object] = (),
                   keys: Sequence[str] = CHAPTERS, progress: Callable[[str], None] = lambda _s: None,
                   cancelled: Callable[[], bool] = lambda: False) -> Tuple[List[Chapter], List[str]]:
    """Capítulos em voo livre, na ordem de ``keys``."""
    tab = ff.tab
    a0, de0, thr0 = ff.trim(v_cruise)
    lim = tab.limits
    mode = {getattr(m, "name", ""): m for m in modes}
    out: List[Chapter] = []
    warnings: List[str] = []
    if thr0 >= 0.999:
        warnings.append(f"A tração não sustenta o voo nivelado a {v_cruise:.1f} m/s: a manete fica cheia e a "
                        "aeronave perde velocidade nos capítulos em voo.")

    def add(key, t, d, events=(), metrics=(), note=""):
        tt, dd, _ = _resample(t, d)
        out.append(Chapter(key, CHAPTER_LABEL[key], tt, dd, None, sorted(events), list(metrics), note))

    def level(y, k=1.0):
        """Aileron e leme que nivelam as asas."""
        _u, info = y, None
        va = max(float(np.linalg.norm(y[3:6])), 1.0)
        qs = 0.5 * ff.rho * va * va * tab.s
        alpha = math.degrees(math.atan2(y[5], y[3]))
        da = dr = 0.0
        eff = tab.at(tab.croll_da, alpha)
        if "roll" in lim and abs(eff) > 1e-6:
            da = ff.inertia[0] * (-k * 9.0 * y[6] - 5.0 * y[9]) / (qs * tab.b * eff)
        if "yaw" in lim and abs(tab.yaw.get("Cn", 0.0)) > 1e-6:
            dr = ff.inertia[2] * (-3.0 * y[11]) / (qs * tab.b * tab.yaw["Cn"])
        return da, dr

    def coordinate(y, info, da):
        """Leme que cancela a guinada do rolamento e segura a derrapagem."""
        cndr = tab.yaw.get("Cn", 0.0) if "yaw" in lim and getattr(ff, "coordinate", False) else 0.0
        if abs(cndr) < 1e-6:
            return 0.0
        va = max(float(np.linalg.norm(y[3:6])), 1.0)
        beta = math.radians(info.get("beta", 0.0))
        cn = tab.der["Cnp"] * y[9] * tab.b / (2 * va) + tab.at(tab.cn_da, info.get("alpha", a0)) * da
        return (-cn + 2.0 * tab.der["Cnbeta"] * beta) / (cndr * ff._gain("yaw", va, thr0))

    sp = 1.0          # todos os capítulos começam com 1 s trimado
    for key in keys:
        if cancelled():
            break
        if key in ("decolagem", "pouso"):
            continue
        progress(CHAPTER_LABEL[key])
        y0 = ff.start(v_cruise, a0)
        if key == "curto" and "pitch" in lim:
            m = mode.get("período curto")
            width = float(np.clip(0.35 * m.period if m is not None and math.isfinite(m.period) else 0.2, 0.12, 0.5))
            amp = min(0.35 * min(tab.limit("pitch", 1.0), tab.limit("pitch", -1.0)), math.radians(8.0))
            up = -math.copysign(1.0, tab.at(tab.cm_de, a0)) * -1.0      # sinal que cabra
            def pilot(t, _y, _i):
                s = 1.0 if sp <= t < sp + width else -1.0 if sp + width <= t < sp + 2 * width else 0.0
                return de0 + s * up * amp, 0.0, 0.0, thr0
            t, d = ff.fly(y0, pilot, 5.0)
            free = t >= sp + 2 * width
            back = np.where(free & (np.abs(d["alpha"] - a0) > 0.1 * np.max(np.abs(d["alpha"] - a0))))[0]
            settle = float(t[back[-1]] - sp - 2 * width) if back.size else 0.0
            add(key, t, d, [(sp, f"Profundor {math.degrees(up * amp):+.0f}°"), (sp + 2 * width, "Comando preso")],
                [("taxa de arfagem máxima", f"{np.max(np.abs(d['q'])):.0f}°/s"),
                 ("fator de carga", f"{d['n'].min():.2f} a {d['n'].max():.2f}"),
                 ("α volta a 10 % em", f"{settle:.2f} s")] + _mode_text(m),
                "Profundor num sentido e no outro; depois a aeronave volta sozinha ao equilíbrio.")
        elif key == "rolamento" and "roll" in lim:
            sign = math.copysign(1.0, tab.at(tab.croll_da, a0))
            st = {"phase": 0, "t30": math.nan, "t45": math.nan}

            def pilot(t, y, info):
                phi = math.degrees(y[6])
                if t < sp:
                    return de0, 0.0, 0.0, thr0
                if math.isnan(st["t30"]) and phi >= 30:
                    st["t30"] = t - sp
                if st["phase"] == 0:
                    if phi >= 45 or t > sp + 6:
                        st["phase"], st["t45"] = 1, t
                    return de0, sign * lim["roll"], coordinate(y, info, sign * lim["roll"]), thr0
                da, dr = level(y)
                return de0, da, coordinate(y, info, da) if getattr(ff, "coordinate", False) else dr, thr0
            t, d = ff.fly(y0, pilot, 6.5)
            pmax = float(np.max(np.abs(d["p"])))
            helix = math.radians(pmax) * tab.b / (2 * v_cruise)
            adverse = float(np.max(np.abs(d["beta"][(t > sp) & (t < sp + 0.6)]))) if np.any(t > sp) else 0.0
            ev = [(sp, f"Aileron no curso ({math.degrees(lim['roll']):.0f}°)")]
            if math.isfinite(st["t30"]):
                ev.append((sp + st["t30"], f"30° em {st['t30']:.2f} s"))
            if math.isfinite(st["t45"]):
                ev.append((st["t45"], "Comando oposto: nivelando as asas"))
            add(key, t, d, ev,
                [("tempo para 30°", f"{st['t30']:.2f} s" if math.isfinite(st["t30"]) else "não chegou"),
                 ("taxa de rolamento máxima", f"{pmax:.0f}°/s"), ("pb/2V", f"{helix:.3f}"),
                 ("derrapagem que o aileron causa" + (", com leme" if getattr(ff, "coordinate", False) and "yaw" in lim
                                                     else ""),
                  f"{adverse:.1f}°")] + _mode_text(mode.get("rolamento")),
                "Aileron no curso inteiro até 45°; depois o comando inverte e nivela as asas.")
        elif key == "dutch" and "yaw" in lim:
            m = mode.get("dutch roll")
            per = m.period if m is not None and math.isfinite(m.period) else 1.0
            width = float(np.clip(0.5 * per, 0.25, 0.8))
            end = float(np.clip(sp + width + 3.5 * per, 4.0, 10.0))
            amp = 0.35 * lim["yaw"]
            t, d = ff.fly(y0, lambda t, _y, _i: (de0, 0.0, amp if sp <= t < sp + width else 0.0, thr0), end)
            add(key, t, d, [(sp, f"Leme {math.degrees(amp):+.0f}°"), (sp + width, "Comando solto no centro")],
                [("derrapagem máxima", f"{np.max(np.abs(d['beta'])):.1f}°"),
                 ("inclinação induzida", f"{np.max(np.abs(d['phi'])):.1f}°")] + _mode_text(m),
                "Pulso de leme: o nariz e as asas oscilam juntos até amortecer.")
        elif key == "fugoide" and "pitch" in lim:
            m = mode.get("fugoide") or mode.get("fugoide (raiz real)")
            per = m.period if m is not None and math.isfinite(m.period) else 8.0
            end = float(np.clip(sp + 2.2 * per, 8.0, 30.0))
            up = math.copysign(1.0, tab.at(tab.cm_de, a0))
            amp = math.radians(1.5)
            t, d = ff.fly(y0, lambda t, _y, _i: (de0 + (up * amp if sp <= t < sp + 1.0 else 0.0), 0.0, 0.0, thr0),
                          end)
            dv = d["v"] - v_cruise
            pk = [i for i in _peaks(t, dv) if t[i] > sp + 0.5]
            extra = [("período medido na simulação", f"{np.mean(np.diff(t[pk])):.1f} s")] if len(pk) > 1 else []
            add(key, t, d, [(sp, "Profundor a cabrar por 1 s"), (sp + 1.0, "Comando preso")],
                [("variação de velocidade", f"{dv.min():+.1f} a {dv.max():+.1f} m/s"),
                 ("variação de altura", f"{d['h'].min() - 60:+.1f} a {d['h'].max() - 60:+.1f} m")] + extra
                + _mode_text(m), "Troca lenta entre altura e velocidade, com α quase constante.")
        elif key == "espiral":
            y1 = ff.start(v_cruise, a0, phi=math.radians(15.0))
            t, d = ff.fly(y1, lambda _t, _y, _i: (de0, 0.0, 0.0, thr0), 10.0,
                          stop=lambda _t, y, _i: abs(y[6]) > math.radians(65))
            add(key, t, d, [(0.0, "15° de inclinação, comandos soltos no centro")],
                [("inclinação depois de " + f"{t[-1]:.0f} s", f"{d['phi'][-1]:.0f}°")]
                + _mode_text(mode.get("espiral")),
                "Diz se a aeronave nivela sozinha ou fecha a curva devagar.")
        elif key == "rajada" and (ff.gust_case[0] or ff.gust_case[1]):
            t, d, ev, met, warn = _gust_run(ff, y0, a0, de0, thr0, level)
            if warn:
                warnings.append(warn)
            add(key, t, d, ev, met, "Rajada 1−cos vertical e depois lateral, com os comandos presos; no fim o piloto "
                                    "nivela as asas.")
        elif key == "esteiras":
            add(key, *_wake_sweep(ff, v_cruise))
        elif key == "progressao":
            add(key, *_stall_sweep(ff))
        elif key == "estol" and "pitch" in lim:
            r = _stall_run(ff, y0, a0, de0, thr0, level, v_stall)
            if r[-1]:
                warnings.append(r[-1])
            add(key, *r[:-1])
    return out, warnings


def _quasi_static(ff: FreeFlight, t: np.ndarray, alpha: np.ndarray, v_max: float) -> Dict[str, np.ndarray]:
    """Séries de uma varredura de α sem dinâmica: V sustenta o peso em cada
    α (até o CLmax; depois dele fica a de estol) e o profundor trima."""
    tab = ff.tab
    cl = np.interp(np.minimum(alpha, tab.alpha_peak), tab.alpha, tab.cl)
    v = np.minimum(np.sqrt(2 * ff.m * G / (ff.rho * tab.s * np.maximum(cl, 0.15))), v_max)
    d = {k: np.zeros_like(t) for k in STATE}
    d.update(x=np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]), h=np.full_like(t, 60.0),
             theta=alpha.copy(), v=v, alpha=alpha)
    d["n"] = np.interp(alpha, tab.alpha, tab.cl) * 0.5 * ff.rho * v * v * tab.s / (ff.m * G)
    de, thr = [], []
    for a, vv in zip(alpha, v):
        th = float(np.clip(0.5 * ff.rho * vv * vv * tab.s * tab.at(tab.cd, a) / max(tab.thrust(vv), 1e-6), 0, 1))
        cmd = tab.at(tab.cm_de, a) * tab.at(tab.q_tail, a) * ff._gain("pitch", vv, th)
        need = -tab.at(tab.cm, a) / cmd if abs(cmd) > 1e-6 else 0.0
        de.append(math.degrees(tab.clip("pitch", need)))
        thr.append(th)
    d["de"], d["throttle"] = np.array(de), np.array(thr)
    return d


def _gust_run(ff: FreeFlight, y0, a0, de0, thr0, level):
    """Rajada vertical em t = 1 s e lateral depois que a primeira amortece."""
    tab = ff.tab
    up, side, length = ff.gust_case
    t1 = 1.0
    t2 = t1 + length + (3.0 if up else 0.0)
    t3 = t2 + length + 1.2

    def pulse(t, start):
        return 0.5 * (1 - math.cos(2 * math.pi * (t - start) / length)) if start <= t <= start + length else 0.0

    ff.gust = lambda t: (side * pulse(t, t2), up * pulse(t, t1))
    try:
        t, d = ff.fly(y0, lambda t, y, _i: (de0, *(level(y) if t >= t3 else (0.0, 0.0)), thr0), t3 + 2.5)
    finally:
        ff.gust = None
        ff._air = (0.0, 0.0)
    d["updraft"] = np.array([up * pulse(x, t1) for x in t])
    d["wind"] = np.array([side * pulse(x, t2) for x in t])
    ev, met, warn = [], [], ""
    first, second = (t >= t1) & (t < t2), (t >= t2)
    if up and first.any():
        ev.append((t1, f"Rajada vertical de {up:.0f} m/s"))
        margin = tab.alpha_peak - float(np.max(d["alpha"][first]))
        met += [("fator de carga na rajada vertical", f"{np.min(d['n'][first]):.2f} a {np.max(d['n'][first]):.2f}"),
                ("α máximo", f"{np.max(d['alpha'][first]):.1f}° ({margin:.1f}° antes do CLmax)" if margin > 0 else
                 f"{np.max(d['alpha'][first]):.1f}° (passou do CLmax)"),
                ("variação de altura", f"{np.ptp(d['h'][first]):.1f} m")]
        if margin <= 0:
            warn = f"A rajada vertical de {up:.1f} m/s leva a asa ao estol nesta velocidade."
    if side and second.any():
        ev += [(t2, f"Rajada lateral de {side:.0f} m/s, da direita"), (t3, "Piloto nivela")]
        met += [("derrapagem máxima", f"{np.max(np.abs(d['beta'][second])):.1f}°"),
                ("inclinação máxima", f"{np.max(np.abs(d['phi'][second])):.0f}°"),
                ("desvio lateral", f"{np.max(np.abs(d['y'][second])):.1f} m")]
    return t, d, ev, met, warn


def _stall_sweep(ff: FreeFlight):
    """α subindo devagar até o estol profundo: a ordem em que as faixas
    estolam e o que sobra de cada comando."""
    tab = ff.tab
    lo, top = max(tab.alpha_peak - 10.0, 2.0), float(tab.alpha[-1])
    t = np.linspace(0.0, 14.0, 841)
    alpha = lo + (top - lo) * np.clip((t - 0.5) / 12.0, 0, 1)
    d = _quasi_static(ff, t, alpha, 1e9)

    def when(a):
        return float(np.interp(a, alpha, t))

    st = tab.strip_alpha_stall
    onset = float(np.min(st))
    ev, met = [], []
    half = tab.b / 2
    if math.isfinite(onset):
        i = int(np.argmin(st))
        ev.append((when(onset), f"Primeira faixa: |y|/(b/2) = {abs(tab.strip_y[i]) / half:.2f}, α = {onset:.1f}°"))
        met.append(("primeira faixa a estolar", f"α = {onset:.1f}° em |y|/(b/2) = {abs(tab.strip_y[i]) / half:.2f}"))
    ev.append((when(tab.alpha_peak), f"CLmax = {tab.cl_max:.2f}"))
    met.append(("CLmax da aeronave", f"{tab.cl_max:.2f} em α = {tab.alpha_peak:.0f}°"))
    for role, label in (("roll", "aileron"), ("pitch", "profundor")):
        if role not in tab.names:
            continue
        fine = np.linspace(4.0, top, 400)
        keep = np.array([tab.retained(role, a) for a in fine])
        low = np.where(keep < 0.5)[0]
        met.append((f"{label} no início do estol e no CLmax",
                    f"{100 * tab.retained(role, min(onset, top)):.0f} % e {100 * tab.retained(role, tab.alpha_peak):.0f} %"))
        if low.size:
            ev.append((when(fine[low[0]]), f"{label.capitalize()} com metade da eficácia"))
            met.append((f"{label} cai à metade em", f"α = {fine[low[0]]:.1f}°"))
        else:
            met.append((f"{label} cai à metade em", "não cai na faixa de α"))
    met.append((f"asa estolada em α = {top:.0f}°", f"{100 * tab.stalled_fraction(top):.0f} %"))
    return t, d, ev, met, ("Varredura lenta de α, sem dinâmica. Listrado: faixa estolada; os tufos soltos mostram o "
                           "descolamento.")


def _wake_sweep(ff: FreeFlight, v_cruise: float):
    """Varredura quase estática de α, com V que sustenta o peso em cada α."""
    tab = ff.tab
    top = tab.alpha_peak - 1.0
    lo = max(-2.0, float(tab.alpha[0]))
    t = np.linspace(0.0, 14.0, 841)
    s = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 6.5, 0, 1))
    back = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 8.0) / 5.0, 0, 1))
    a_c = ff.trim(v_cruise)[0]
    alpha = lo + (top - lo) * s + (a_c - top) * back
    d = _quasi_static(ff, t, alpha, 1.4 * v_cruise)
    lin = (tab.alpha >= 0) & (tab.alpha <= 8)
    slope = float(np.polyfit(tab.alpha[lin], tab.eps[lin], 1)[0]) if lin.sum() > 1 else math.nan
    inside = np.where(np.abs(tab.wake_clearance) < tab.wake_half)[0]
    met = [("downwash em cruzeiro", f"{tab.at(tab.eps, a_c):.1f}°"),
           ("dε/dα", f"{slope:.2f}: a empenagem sente {100 * (1 - slope):.0f} % da variação de α"),
           ("esteira viscosa sobre a empenagem",
            f"de α = {tab.alpha[inside[0]]:.0f}° a {tab.alpha[inside[-1]]:.0f}°" if inside.size else "não toca"),
           ("menor q na empenagem", f"{100 * tab.q_tail.min():.0f} % do ar livre")]
    if tab.prop_v.size:
        met.append(("jato da hélice em cruzeiro",
                    f"profundor ×{tab.prop_gain('pitch', v_cruise, 1):.2f}, leme ×{tab.prop_gain('yaw', v_cruise, 1):.2f} "
                    "com motor cheio"))
        vs = float(tab.prop_v[2])
        met.append((f"jato da hélice a {vs:.0f} m/s",
                    f"profundor ×{tab.prop_gain('pitch', vs, 1):.2f}, leme ×{tab.prop_gain('yaw', vs, 1):.2f}"))
    ev = [(0.0, "α sobe devagar"), (6.5, "Perto do CLmax"), (8.0, "Volta ao cruzeiro")]
    return t, d, ev, met, "Varredura lenta de α, sem dinâmica: V acompanha o CL para sustentar o peso."


def _stall_run(ff: FreeFlight, y0, a0, de0, thr0, level, v_stall):
    tab = ff.tab
    goal = min(tab.alpha_peak + 2.0, float(tab.alpha[-1]) - 1.0)
    y0 = np.array(y0, float)
    y0[2] = -90.0                          # a recuperação de um estol ruim pede altura
    wanted: List[Tuple[float, float]] = []
    seen: List[Tuple[float, float, float]] = []
    lag = int(round(ff.pilot_delay / ff.fast))
    st = {"free": False, "upset": False, "phase": 0, "t": math.inf, "sat": 0.0, "last": 0.0, "t_stall": math.nan,
          "t_sat": math.nan, "t_test": math.nan}
    onset = float(np.min(tab.strip_alpha_stall))

    # Aileron de compensação: anula em cruzeiro a assimetria entre as asas e
    # fica fixo, como num voo de verdade. O resto o piloto corrige.
    eff0 = tab.at(tab.croll_da, a0)
    qsb0 = 0.5 * ff.rho * max(v_stall, 1.0) ** 2 * tab.s * tab.b
    ff.split = True
    trim_da = -ff.halves(a0, 0.0, max(v_stall, 1.0))[0] / eff0 if "roll" in tab.limits and abs(eff0) > 1e-6 else 0.0

    def pilot(t, y, info):
        # Dentro do estol: inclinação pedida para a direita e depois para a esquerda.
        want = 0.0
        if st["phase"] == 1 and "roll" in tab.limits:
            u = (t - st["t"]) / max(ff.stall_hold, 1e-6)
            want = ff.stall_bank if u < 0.40 else -ff.stall_bank if u < 0.80 else 0.0
        wanted.append((t, want))
        # Piloto de verdade: reage com atraso e com a mão do cruzeiro, sem saber
        # quanto o aileron perdeu. O leme só amortece a guinada.
        seen.append((want, float(y[6]), float(y[9])))
        w, phi_seen, p_seen = seen[max(len(seen) - 1 - lag, 0)]
        da = trim_da - ff.inertia[0] * (6.0 * (phi_seen - math.radians(w)) + 3.5 * p_seen) / (qsb0 * eff0) \
            if "roll" in tab.limits and abs(eff0) > 1e-6 else 0.0
        dr = level(y)[1]
        if t < 1.0:
            return de0, da, dr, thr0
        a = info["alpha"]
        va = info["v"]
        qs = 0.5 * ff.rho * va * va * tab.s * tab.c
        cmd_eff = tab.at(tab.cm_de, a) * tab.at(tab.q_tail, a) * ff._gain("pitch", va, 0.0 if st["phase"] < 2 else 1.0)
        if math.isnan(st["t_stall"]) and a >= onset:
            st["t_stall"] = t
        if st["phase"] == 2 and st["upset"] and a < tab.alpha_peak - 6.0:
            st["free"] = True
        if st["phase"] == 0:
            target = a0 + 2.2 * (t - 1.0)
            if a >= goal or t > 14.0 or st["sat"] > 1.8:
                st["phase"], st["t"], st["t_test"] = 1, t, t
        if st["phase"] >= 1:
            target = goal
            if st["phase"] == 1 and (t > st["t"] + ff.stall_hold or abs(y[6]) > math.radians(55)):
                st["phase"], st["t"], st["upset"] = 2, t, abs(y[6]) > math.radians(30)
            if st["phase"] == 2:
                target = a0
        elif st["phase"] == 0:
            target = min(target, goal + 0.5)
        if st["free"]:                       # asas voando de novo: primeiro nivela, só depois puxa
            flat = min(max((math.radians(35) - abs(y[6])) / math.radians(20), 0.0), 1.0)
            pull = min(max(-y[7] / 0.4, 0.0), 1.0)
            top = int(np.argmax(tab.cl)) + 1
            even = float(np.interp(ff.m * G * tab.c / qs, tab.cl[:top], tab.alpha[:top]))       # α do voo nivelado
            even -= 15.0 * max(y[7], 0.0)
            target = flat * (even + pull * max(a0 + 4.0 - even, 0.0))
        thr = 0.0 if st["phase"] < 2 else min(1.0, (t - st["t"]) / 0.6)
        wn = 3.5
        turn = math.radians(2.2) if st["phase"] == 0 else 0.0
        if st["free"]:                      # na saída do mergulho, a própria trajetória curva já pede arfagem
            load = tab.at(tab.cl, target) * qs / tab.c / (ff.m * G)
            turn = G / va * (load - math.cos(y[7]) * math.cos(y[6]))
        moment = ff.inertia[1] * (wn * wn * math.radians(target - a) - 1.6 * wn * (y[10] - turn)) - tab.at(tab.cm, a) * qs
        if st["free"]:                      # em alta velocidade o amortecimento de arfagem domina: compensar
            moment -= (tab.der["Cmq"] + tab.der.get("Cmadot", 0.0)) * turn * tab.c / (2 * va) * qs
            moment += 3.0 * ff.inertia[1] * wn * wn * math.radians(target - a)
        de = moment / (qs * cmd_eff) if abs(cmd_eff) > 1e-6 else 0.0
        if st["phase"] == 1:                # manche todo atrás, mantido
            de = math.copysign(tab.limit("pitch", cmd_eff), cmd_eff)
        if abs(de) >= tab.limit("pitch", de) and st["phase"] == 0:
            if st["sat"] == 0.0:
                st["t_sat"] = t
            st["sat"] += t - st["last"]
        st["last"] = t
        return de, da, dr, thr

    def stop(t, _y, info):
        if st["free"]:
            return _y[7] > math.radians(-2) and abs(_y[6]) < math.radians(5) and t > st["t"] + 3.0
        return (st["phase"] == 2 and t > st["t"] + 3.0 and info["alpha"] < a0 + 1.5
                and abs(_y[6]) < math.radians(8))

    ff.split = True
    try:
        t, d = ff.fly(y0, pilot, 22.0, stop)
    finally:
        ff.split = False
    d["want"] = np.interp(t, *np.array(wanted).T)
    d["asym"] = np.full_like(t, ff.asymmetry)
    amax = float(np.max(d["alpha"]))
    warn = ""
    ev = [(1.0, "Motor cortado, α subindo")]
    if math.isfinite(st["t_stall"]):
        i = int(np.argmin(tab.strip_alpha_stall))
        rel = abs(tab.strip_y[i]) / (tab.b / 2)
        where = "na raiz" if rel < 0.4 else "no meio da semiasa" if rel < 0.7 else "na ponta"
        ev.append((st["t_stall"], f"Estol começa {where} (α = {onset:.1f}°)"))
    peak = np.where(d["alpha"] >= tab.alpha_peak)[0]
    if peak.size:
        ev.append((float(t[peak[0]]), f"CLmax = {tab.cl_max:.2f} (α = {tab.alpha_peak:.0f}°)"))
    if math.isfinite(st["t_sat"]):
        ev.append((st["t_sat"], "Profundor no fim do curso"))
    if math.isfinite(st["t"]):
        ev.append((st["t"], "Recuperação: nariz abaixo e motor"))
    # Obedece ao aileron? Compara a inclinação com a que o piloto pediu.
    phi = d["phi"]
    held = (t >= st["t_stall"]) & (t <= st["t"]) if math.isfinite(st["t_stall"]) else t < 0
    bank = float(np.max(np.abs(phi[held]))) if held.any() else 0.0
    tested = math.isfinite(st["t_test"]) and "roll" in tab.limits and amax >= onset
    obeys = bank <= ff.stall_bank + 10.0
    asked = held & (t >= st["t_test"]) if tested else held
    swing = float(np.ptp(phi[asked])) if asked.any() else 0.0        # de um lado ao outro: ideal 2 × o pedido
    verdict = ("não testado" if not tested or ff.stall_bank <= 0 else "não obedece ao aileron" if not obeys
               else "obedece ao aileron" if swing >= 0.8 * ff.stall_bank else "responde pouco ao aileron")
    if tested and ff.stall_bank > 0:
        ev.append((st["t_test"], f"Piloto pede {ff.stall_bank:.0f}° para a direita"))
        if t[-1] > st["t_test"] + 0.40 * ff.stall_hold:
            ev.append((st["t_test"] + 0.40 * ff.stall_hold, f"Piloto pede {ff.stall_bank:.0f}° para a esquerda"))
    if tested and not obeys:
        k = int(np.where(held & (np.abs(phi) > max(ff.stall_bank, 10.0)))[0][0])
        ev.append((float(t[k]), f"A asa {'direita' if phi[k] > 0 else 'esquerda'} cai sem comando"
                   if d["want"][k] * phi[k] <= 0 else "A aeronave passa da inclinação pedida"))
    if amax < onset - 0.3:
        warn = (f"O profundor satura e α não passa de {amax:.1f}°: com este CG a aeronave não chega ao estol "
                f"({onset:.1f}°) em voo lento e reto.")
    h_loss = float(d["h"][0] - np.min(d["h"]))
    met = [("V mínima na manobra", f"{np.min(d['v']):.1f} m/s"), ("α máximo", f"{amax:.1f}°"),
           ("primeira faixa a estolar", f"α = {onset:.1f}°, |y|/(b/2) = "
                                      f"{abs(tab.strip_y[int(np.argmin(tab.strip_alpha_stall))]) / (tab.b / 2):.2f}")
           if math.isfinite(onset) else ("estol", "não encontrado na faixa de α"),
           ("asa estolada no α máximo", f"{100 * tab.stalled_fraction(amax):.0f} %"),
           ("aileron que sobra no α máximo", f"{100 * tab.retained('roll', amax):.0f} %"),
           ("profundor que sobra no α máximo", f"{100 * tab.retained('pitch', amax):.0f} %"),
           ("controle no estol", verdict),
           ("inclinação máxima no estol", f"{bank:.0f}° (piloto pediu {ff.stall_bank:.0f}°)"),
           ("altura perdida", f"{h_loss:.1f} m")]
    if ff.asymmetry:
        met.append(("diferença de incidência entre as asas", f"{abs(ff.asymmetry):.1f}°"))
    note = ("Motor cortado e α subindo cerca de 2°/s até o estol. Com o manche todo atrás, o piloto pede inclinação "
            "para os dois lados; depois, recuperação.")
    return t, d, ev, met, note, warn


# --------------------------------------------------------------------------- #
def figures(show: FlightShow, out_dir) -> List[Path]:
    """Séries por capítulo e a perda de comando com α, para o relatório."""
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    t = show.tables
    fig = Figure(figsize=(11, 7), dpi=130, layout="constrained")
    ax = fig.subplots(2, 2)
    a = ax[0, 0]
    a.plot(t.alpha, t.cl, color="#0072B2", label="CL")
    a.set_ylabel("CL")
    b = a.twinx()
    b.fill_between(t.alpha, [100 * t.stalled_fraction(x) for x in t.alpha], color="#D55E00", alpha=0.25)
    b.set_ylabel("asa estolada [%]", color="#D55E00")
    b.set_ylim(0, 100)
    a.set_title("Sustentação e área estolada", fontsize=10)
    a = ax[0, 1]
    for role, col, lab in (("roll", "#D55E00", "aileron"), ("pitch", "#0072B2", "profundor")):
        if role in t.names:
            a.plot(t.alpha, [100 * t.retained(role, x) for x in t.alpha], color=col,
                   label=control_words(lab, t.elevon))
    if np.isfinite(t.strip_alpha_stall).any():
        a.axvline(np.min(t.strip_alpha_stall), color="#555555", ls=":", label="início do estol")
    a.set_ylabel("eficácia que sobra [%]")
    a.set_title("Comandos no estol (100 % = α de 4°)", fontsize=10)
    a.legend(fontsize=7)
    a = ax[1, 0]
    a.plot(t.alpha, t.eps, color="#009E73", label="downwash ε na empenagem [°]")
    a.plot(t.alpha, 100 * (1 - t.q_tail), color="#CC79A7", label="perda de q na esteira viscosa [%]")
    a.set_title("Esteira da asa na empenagem", fontsize=10)
    a.legend(fontsize=7)
    a = ax[1, 1]
    if t.prop_v.size:
        a.plot(t.prop_v, t.prop_pitch, color="#0072B2", marker="o", label=control_words("profundor", t.elevon))
        a.plot(t.prop_v, t.prop_yaw, color="#009E73", marker="s", label="leme")
        a.legend(fontsize=7)
    a.axhline(1, color="#555555", ls=":")
    a.set_xlabel("V [m/s]")
    a.set_ylabel("eficácia com jato / sem jato")
    a.set_title("Jato da hélice (tração cheia)", fontsize=10)
    for k in (ax[0, 0], ax[0, 1], ax[1, 0]):
        k.set_xlabel("α [°]")
    for k in ax.flat:
        k.grid(alpha=0.3)
    p = out / "voo_estol_esteiras.png"
    fig.savefig(p)
    paths.append(p)
    for c in show.chapters:
        fig = Figure(figsize=(11, 5.4), dpi=120, layout="constrained")
        axs = fig.subplots(2, 2, sharex=True).ravel()
        groups = ((("theta", "θ", "#0072B2"), ("alpha", "α", "#D55E00"), ("phi", "φ", "#009E73"),
                   ("beta", "β", "#CC79A7")),
                  (("de", "profundor", "#0072B2"), ("da", "aileron", "#D55E00"), ("dr", "leme", "#009E73")),
                  (("v", "V [m/s]", "#0072B2"),), (("h", "altura do CG [m]", "#D55E00"),))
        for x, g, lab in zip(axs, groups, ("ângulos [°]", "deflexões [°]", "V [m/s]", "altura [m]")):
            for k, name, col in g:
                x.plot(c.t, c.data[k], color=col, label=control_words(name, t.elevon))
            for te, _txt in c.events:
                x.axvline(te, color="#777777", lw=0.8, ls=":")
            x.set_ylabel(lab)
            x.grid(alpha=0.3)
            if len(g) > 1:
                x.legend(fontsize=7, ncols=len(g))
        axs[2].set_xlabel("t [s]")
        axs[3].set_xlabel("t [s]")
        fig.suptitle(c.label, fontsize=11)
        p = out / f"voo_{c.key}.png"
        fig.savefig(p)
        paths.append(p)
    return paths

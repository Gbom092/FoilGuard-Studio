r"""Gerador e otimizador de winglets e endplates.

Cada formato é descrito por :class:`WingletDesign` (configuração acima, abaixo
ou as duas; altura; corda na base e no topo; enflechamento; inclinação para
fora; *toe*; posição da base na corda da ponta) e montado como superfícies
verticais inclinadas na ponta da asa. A aeronave resultante passa pelo mesmo
VLM com faixas viscosas da análise completa, então o arrasto de perfil do
próprio winglet entra na conta: sem ele, qualquer otimização de arrasto
induzido simplesmente cresce o winglet até o limite.

As comparações são feitas no mesmo **CL de projeto** (o arrasto induzido só se
compara assim) e com a mesma área de referência (a da asa): o winglet não
entra na área, e a sustentação que ele gera aparece como ganho de CL.

A busca sorteia formatos num hipercubo latino (com as configurações como
variável categórica), acrescenta casos de referência (endplate retangular,
winglet vertical) e refina os melhores com busca por padrões.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_VTAIL, Aircraft, LiftingSurface, Section
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Nome das superfícies criadas aqui (permite substituí-las numa nova rodada).
UPPER_NAME = "winglet superior"
LOWER_NAME = "winglet inferior"
WINGLET_NAMES = (UPPER_NAME, LOWER_NAME)

LATERAL_OBJECTIVES = ("cn_beta", "cl_beta", "cy_beta", "lateral")
#: Escalas de Cn_beta, Cl_beta e Cy_beta no objetivo lateral ponderado [1/rad].
LATERAL_SCALES = (0.05, 0.05, 0.2)

FAMILY_LABEL = {"winglet": "winglet", "endplate": "endplate"}

LAYOUT_LABEL = {"up": "acima", "down": "abaixo", "both": "acima e abaixo"}

#: Variáveis contínuas: nome do atributo e da faixa na configuração.
CONTINUOUS = (
    ("height", "height_range"),
    ("lower_ratio", "lower_ratio_range"),
    ("root_chord", "root_chord_range"),
    ("taper", "taper_range"),
    ("sweep", "sweep_range"),
    ("cant", "cant_range"),
    ("toe", "toe_range"),
    ("x_position", "x_position_range"),
)


@dataclass
class WingletDesign:
    """Um formato de winglet.

    Attributes:
        layout: ``up``, ``down`` ou ``both``.
        height: Comprimento do winglet superior (ou do único) ao longo dele [m].
        lower_ratio: Comprimento do inferior / superior, só no ``both``.
        root_chord: Corda na base / corda da ponta da asa.
        taper: Corda no topo / corda na base.
        sweep: Enflechamento do bordo de ataque [graus].
        cant: Inclinação para fora a partir da vertical [graus].
        toe: *Toe-out* [graus]: positivo leva o bordo de ataque para fora.
        x_position: 0 alinha o bordo de ataque com o da ponta, 1 alinha os
            bordos de fuga.
        airfoil: Perfil do winglet.
        family: ``winglet`` (inclinação ``cant`` livre) ou ``endplate``
            (perpendicular ao plano da asa na ponta; ``cant`` é ignorado).
    """

    layout: str = "up"
    height: float = 0.10
    lower_ratio: float = 1.0
    root_chord: float = 1.0
    taper: float = 1.0
    sweep: float = 0.0
    cant: float = 0.0
    toe: float = 0.0
    x_position: float = 0.0
    airfoil: str = "NACA0009"
    family: str = "winglet"

    def label(self) -> str:
        cant = "perpendicular à asa" if self.family == "endplate" else f"cant={self.cant:.0f}°"
        return (f"{FAMILY_LABEL.get(self.family, self.family)} {LAYOUT_LABEL.get(self.layout, self.layout)}, "
                f"h={self.height * 1000:.0f} mm, c={self.root_chord:.2f}/{self.taper:.2f}, "
                f"Λ={self.sweep:.0f}°, {cant}, toe={self.toe:+.1f}°, x={self.x_position:.2f}")

    def to_row(self) -> Dict[str, object]:
        return {"tipo": self.family, "configuracao": self.layout, "altura_m": self.height,
                "inferior_rel": self.lower_ratio if self.layout == "both" else float("nan"),
                "corda_base_rel": self.root_chord, "afilamento": self.taper,
                "enflechamento_deg": self.sweep,
                "cant_deg": float("nan") if self.family == "endplate" else self.cant, "toe_out_deg": self.toe,
                "posicao_x": self.x_position, "perfil": self.airfoil}


# --------------------------------------------------------------------------- #
# Geração da geometria
# --------------------------------------------------------------------------- #


def strip_winglets(aircraft: Aircraft) -> Aircraft:
    """Cópia da aeronave sem os winglets criados por este módulo."""
    plane = copy.deepcopy(aircraft)
    plane.surfaces = [s for s in plane.surfaces if s.name not in WINGLET_NAMES]
    return plane


def wing_tip(aircraft: Aircraft) -> Tuple[float, float, float, float, float]:
    """Ponta da asa: ``(x do BA, y, z, corda, diedro local [graus])``."""
    wing = aircraft.wing
    tip = wing.sections[-1]
    x, y, z = wing.position
    dihedral = wing.sections[-2].dihedral
    return (x + tip.offset, y + tip.y, z + wing.dihedral_height(tip.y), tip.chord, dihedral)


def _wrap(angle: float) -> float:
    """Ângulo em (−180°, 180°]."""
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _parts(aircraft: Aircraft, design: WingletDesign) -> List[Tuple[str, float, float, float]]:
    """``(nome, comprimento, tilt, torção)`` de cada winglet do lado direito.

    Winglet: o superior inclina ``cant`` para fora; o inferior usa
    ``tilt = 180 − cant`` (também para fora). Endplate: perpendicular ao plano
    da asa na ponta, ``tilt = −Γ`` em cima e ``180 − Γ`` embaixo, com Γ o
    diedro do último painel. Embaixo a normal da superfície aponta para
    dentro, então o mesmo *toe-out* entra com sinal oposto na torção.
    """
    dihedral = wing_tip(aircraft)[4]
    if design.family == "endplate":
        up_tilt, down_tilt = -dihedral, 180.0 - dihedral
    else:
        up_tilt, down_tilt = design.cant, 180.0 - design.cant
    parts = []
    if design.layout in ("up", "both"):
        parts.append((UPPER_NAME, design.height, _wrap(up_tilt), design.toe))
    if design.layout in ("down", "both"):
        h = design.height * (design.lower_ratio if design.layout == "both" else 1.0)
        parts.append((LOWER_NAME, h, _wrap(down_tilt), -design.toe))
    return parts


def winglet_surfaces(aircraft: Aircraft, design: WingletDesign, n_span: int = 6,
                     n_chord: Optional[int] = None) -> List[LiftingSurface]:
    """Superfícies do winglet para a aeronave (sem modificá-la)."""
    x_le, y_tip, z_tip, c_tip, _dih = wing_tip(aircraft)
    n_chord = int(n_chord or max(3, min(aircraft.wing.n_chord, 6)))
    c_root = c_tip * design.root_chord
    c_top = c_root * design.taper
    x0 = x_le + design.x_position * (c_tip - c_root)
    parts = _parts(aircraft, design)
    out = []
    for name, h, tilt, twist in parts:
        sweep_offset = h * math.tan(math.radians(design.sweep))
        out.append(LiftingSurface(
            name, SURFACE_VTAIL,
            [Section(0.0, c_root, 0.0, twist, airfoil=design.airfoil),
             Section(h, c_top, sweep_offset, twist, airfoil=design.airfoil)],
            position=(x0, y_tip, z_tip), symmetric=True, n_span=int(n_span), n_chord=n_chord,
            span_distribution="uniform", tilt=float(tilt)))
    return out


def attach_winglets(aircraft: Aircraft, design: Optional[WingletDesign], n_span: int = 6) -> Aircraft:
    """Aeronave com o winglet (ou sem nenhum, se ``design`` for ``None``).

    Os winglets vão para o fim da lista de superfícies, depois da deriva: a
    deriva continua sendo a ``vertical_tail`` da aeronave.
    """
    plane = strip_winglets(aircraft)
    if design is not None:
        plane.surfaces.extend(winglet_surfaces(plane, design, n_span))
    plane.validate()
    return plane


def projected_extent(aircraft: Aircraft, design: Optional[WingletDesign]) -> Dict[str, float]:
    """Envergadura total, alturas verticais acima/abaixo da ponta [m] e área."""
    _x, y_tip, _z, c_tip, _d = wing_tip(aircraft)
    out = {"span": 2 * y_tip, "up": 0.0, "down": 0.0, "area": 0.0}
    if design is None:
        return out
    mean = 0.5 * c_tip * design.root_chord * (1 + design.taper)
    for _name, h, tilt, _tw in _parts(aircraft, design):
        t = math.radians(tilt)
        vertical = h * math.cos(t)
        if vertical >= 0:
            out["up"] = max(out["up"], vertical)
        else:
            out["down"] = max(out["down"], -vertical)
        out["span"] = max(out["span"], 2 * (y_tip + max(0.0, h * math.sin(t))))
        out["area"] += 2 * h * mean
    return out


# --------------------------------------------------------------------------- #
# Avaliação
# --------------------------------------------------------------------------- #


@dataclass
class WingletMetrics:
    """Desempenho de um formato (ou da asa sem winglet)."""

    design: Optional[WingletDesign]
    alpha_design_cl: float = float("nan")    # α onde CL = CL de projeto
    cl_design: float = float("nan")
    cdi: float = float("nan")
    cd: float = float("nan")
    cd_viscous: float = float("nan")
    ld: float = float("nan")
    oswald: float = float("nan")
    cl_at_alpha: float = float("nan")        # CL no α de projeto
    cl_alpha: float = float("nan")           # [1/rad]
    rbm: float = float("nan")                # momento fletor na raiz (adimensional)
    span: float = float("nan")
    height_up: float = 0.0
    height_down: float = 0.0
    added_area: float = 0.0
    cn_beta: float = float("nan")
    cl_beta: float = float("nan")
    cy_beta: float = float("nan")
    score: float = float("-inf")
    feasible: bool = False
    violations: List[str] = field(default_factory=list)
    source: str = "sorteio"

    def to_row(self, base: Optional["WingletMetrics"] = None) -> Dict[str, object]:
        row: Dict[str, object] = {}
        if self.design is not None:
            row.update(self.design.to_row())
        row.update({
            "origem": self.source, "viavel": self.feasible, "pontuacao": self.score,
            "alpha_CLproj_deg": self.alpha_design_cl, "CDi": self.cdi, "CD": self.cd,
            "CL/CD": self.ld, "Oswald": self.oswald, "CL_no_alpha_proj": self.cl_at_alpha,
            "CLalpha_1/rad": self.cl_alpha, "Cn_beta": self.cn_beta, "Cl_beta": self.cl_beta,
            "Cy_beta": self.cy_beta, "envergadura_m": self.span, "altura_acima_m": self.height_up,
            "altura_abaixo_m": self.height_down, "area_winglets_m2": self.added_area,
        })
        if base is not None:
            row.update({
                "dCDi_%": _pct(self.cdi, base.cdi), "dCD_%": _pct(self.cd, base.cd),
                "dCL/CD_%": _pct(self.ld, base.ld), "dCL_%": _pct(self.cl_at_alpha, base.cl_at_alpha),
                "dMfletor_%": _pct(self.rbm, base.rbm),
            })
        row["restricoes"] = "; ".join(self.violations)
        return row


def _pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0) if b and math.isfinite(a) and math.isfinite(b) else float("nan")


def estimated_section_cd(reynolds: float, thickness: float = 0.10) -> float:
    r"""Arrasto de perfil estimado quando não há polar do XFOIL.

    Placa plana com transição (Prandtl-Schlichting,
    :math:`C_f = 0{,}074 Re^{-0,2} - 1742/Re`, nunca abaixo do laminar
    :math:`1{,}328/\sqrt{Re}`) dos dois lados, vezes o fator de forma
    :math:`1 + 2t/c + 60(t/c)^4`.
    """
    re = max(float(reynolds), 1e3)
    cf = max(0.074 * re ** -0.2 - 1742.0 / re, 1.328 / math.sqrt(re))
    return 2.0 * cf * (1.0 + 2.0 * thickness + 60.0 * thickness ** 4)


class WingletEvaluator:
    """Avalia formatos de winglet numa aeronave.

    Args:
        aircraft: Aeronave base (winglets deste módulo são removidos).
        cfg: :class:`~core.config.WingletConfig`.
        settings: :class:`~core.config.Analysis3DConfig` da análise 3D.
        bank: Polares de seção (asa e perfil do winglet); ``None`` usa a
            estimativa de placa plana para o arrasto de perfil.
        parasite_cd: Arrasto parasita fixo (fuselagem etc.).
        need_lateral: Calcula as derivadas laterais em toda avaliação.
    """

    def __init__(self, aircraft: Aircraft, cfg, settings, bank=None, parasite_cd: float = 0.0,
                 need_lateral: Optional[bool] = None) -> None:
        self.base = strip_winglets(aircraft)
        self.cfg = cfg
        self.settings = copy.deepcopy(settings)
        # Na busca: VLM linear, sem trimagem (comparação justa e rápida).
        self.settings.nonlinear_lift = False
        self.bank = bank
        self.viscous_source = ("polares 2D dos perfis (XFOIL/NeuralFoil)" if bank is not None and self.settings.viscous
                               else "estimativa de placa plana (sem polares 2D)")
        self.parasite_cd = float(parasite_cd)
        lateral = cfg.objective in LATERAL_OBJECTIVES
        self.need_lateral = lateral if need_lateral is None else bool(need_lateral)
        self.baseline = self.evaluate(None, lateral=True)
        self.baseline.feasible = True
        self.baseline.score = self._score(self.baseline)
        self.baseline.source = "sem winglet"

    # -- uma avaliação ---------------------------------------------------- #
    def evaluate(self, design: Optional[WingletDesign], lateral: Optional[bool] = None) -> WingletMetrics:
        from aircraft.analysis import AircraftAnalyzer

        m = WingletMetrics(design=design)
        try:
            plane = attach_winglets(self.base, design, self.cfg.n_span)
            analyzer = AircraftAnalyzer(plane, self.bank, self.settings, parasite_cd=self.parasite_cd)
            s0, s6 = analyzer._solve(0.0), analyzer._solve(6.0)
            slope = (s6.cl - s0.cl) / 6.0
            m.cl_alpha = math.degrees(slope)
            a_star = (self.cfg.design_cl - s0.cl) / slope if abs(slope) > 1e-9 else float("nan")
            m.alpha_design_cl = float(a_star)
            sol = analyzer._solve(a_star)
            if abs(slope) > 1e-9 and abs(sol.cl - self.cfg.design_cl) > 1e-4:
                # A esteira acompanha α, então CL(α) não é exatamente reta.
                a_star += (self.cfg.design_cl - sol.cl) / slope
                m.alpha_design_cl = float(a_star)
                sol = analyzer._solve(a_star)
            analyzer._check_solution(sol, a_star)
            point = analyzer._assemble(sol)
            m.cl_design = point.cl
            m.cdi = point.cd_induced
            if self.bank is None or not self.settings.viscous:
                m.cd_viscous = self._estimated_viscous(analyzer)
            else:
                m.cd_viscous = point.cd_viscous
            m.cd = m.cdi + m.cd_viscous + self.parasite_cd
            m.ld = m.cl_design / m.cd if m.cd > 0 else float("nan")
            m.oswald = point.oswald
            m.cl_at_alpha = float(s0.cl + slope * self.cfg.design_alpha)
            m.rbm = self._root_bending(analyzer.mesh, sol, plane)
            if self.need_lateral if lateral is None else lateral:
                from aircraft.lateral import LateralAnalyzer

                lat = LateralAnalyzer(plane, mesh=analyzer.mesh).evaluate(a_star)
                m.cn_beta, m.cl_beta, m.cy_beta = lat.cn_beta, lat.cl_beta, lat.cy_beta
        except Exception as exc:  # noqa: BLE001 - formato ruim não derruba a busca
            m.violations.append(f"falha na solução: {exc}")
            return m
        ext = projected_extent(self.base, design)
        m.span, m.height_up, m.height_down, m.added_area = ext["span"], ext["up"], ext["down"], ext["area"]
        return m

    def _estimated_viscous(self, analyzer) -> float:
        mesh = analyzer.mesh
        re = analyzer._reynolds
        total = sum(estimated_section_cd(re[i]) * mesh.strip_area[i] for i in range(mesh.n_strips))
        return float(total / self.base.reference_area)

    @staticmethod
    def _root_bending(mesh, sol, plane: Aircraft) -> float:
        """Momento fletor da semiasa direita (asa + winglet) na raiz."""
        wing_idx = [i for i, s in enumerate(plane.surfaces) if s is plane.wing or s.name in WINGLET_NAMES]
        mid = 0.5 * (mesh.vortex_a + mesh.vortex_b)
        mask = np.isin(mesh.surface_index, wing_idx) & (mid[:, 1] > 0)
        z0 = plane.wing.position[2]
        f = sol.panel_force[mask]
        return float(np.sum(mid[mask, 1] * f[:, 2] - (mid[mask, 2] - z0) * f[:, 1]))

    # -- pontuação e restrições ------------------------------------------- #
    def _score(self, m: WingletMetrics) -> float:
        o = self.cfg.objective
        b = getattr(self, "baseline", None)
        if o == "cdi":
            return -m.cdi
        if o == "cl":
            return m.cl_at_alpha
        if o == "cl_cd":
            return m.ld
        if o == "cn_beta":
            return m.cn_beta
        if o == "cl_beta":
            return -m.cl_beta
        if o == "cy_beta":
            return -m.cy_beta
        # Escalas fixas (ordem de grandeza típica de cada derivada), e não a
        # do caso base: normalizar pelo valor base faz a derivada que começa
        # perto de zero dominar a soma.
        wn, wl, wy = self.cfg.lateral_weights
        ref = b or m
        return (wn * (m.cn_beta - ref.cn_beta) / LATERAL_SCALES[0]
                - wl * (m.cl_beta - ref.cl_beta) / LATERAL_SCALES[1]
                - wy * (m.cy_beta - ref.cy_beta) / LATERAL_SCALES[2])

    def judge(self, m: WingletMetrics) -> WingletMetrics:
        """Aplica restrições e pontuação."""
        cfg, b = self.cfg, self.baseline
        if not m.violations:
            if cfg.max_span_m > 0 and m.span > cfg.max_span_m + 1e-9:
                m.violations.append(f"envergadura {m.span:.3f} m > {cfg.max_span_m:.3f} m")
            if cfg.max_height_up_m > 0 and m.height_up > cfg.max_height_up_m + 1e-9:
                m.violations.append(f"altura acima {m.height_up * 1000:.0f} mm > limite")
            if cfg.max_height_down_m > 0 and m.height_down > cfg.max_height_down_m + 1e-9:
                m.violations.append(f"altura abaixo {m.height_down * 1000:.0f} mm > limite")
            if (cfg.max_cd_increase > 0 and cfg.objective not in ("cdi", "cl_cd")
                    and m.cd > b.cd * (1 + cfg.max_cd_increase)):
                m.violations.append(f"CD +{_pct(m.cd, b.cd):.1f} % > limite")
            if cfg.objective in LATERAL_OBJECTIVES:
                if cfg.min_cn_beta > -1 and not m.cn_beta >= cfg.min_cn_beta:
                    m.violations.append(f"Cn_beta {m.cn_beta:+.4f} < {cfg.min_cn_beta:+.4f}")
                if cfg.max_cl_beta < 1 and not m.cl_beta <= cfg.max_cl_beta:
                    m.violations.append(f"Cl_beta {m.cl_beta:+.4f} > {cfg.max_cl_beta:+.4f}")
            if cfg.max_rbm_increase > 0 and m.rbm > b.rbm * (1 + cfg.max_rbm_increase):
                m.violations.append(f"momento fletor +{_pct(m.rbm, b.rbm):.1f} % > limite")
        score = self._score(m) if not any("falha" in v for v in m.violations) else float("nan")
        m.feasible = not m.violations and math.isfinite(score)
        m.score = float(score) if m.feasible else float("-inf")
        return m

    def run(self, design: WingletDesign, source: str = "sorteio") -> WingletMetrics:
        m = self.judge(self.evaluate(design))
        m.source = source
        return m


# --------------------------------------------------------------------------- #
# Busca
# --------------------------------------------------------------------------- #


@dataclass
class WingletStudy:
    """Resultado da otimização."""

    objective: str
    baseline: WingletMetrics
    evaluated: List[WingletMetrics] = field(default_factory=list)
    best: Optional[WingletMetrics] = None
    references: List[WingletMetrics] = field(default_factory=list)
    viscous_source: str = "XFOIL"
    warnings: List[str] = field(default_factory=list)

    def ranking(self, n: int = 15) -> List[WingletMetrics]:
        ok = sorted((m for m in self.evaluated if m.feasible), key=lambda m: -m.score)
        out, seen = [], set()
        for m in ok:
            key = (tuple(round(v, 3) for v in asdict(m.design).values() if isinstance(v, float))
                   + (m.design.layout, m.design.family))
            if key not in seen:
                seen.add(key)
                out.append(m)
            if len(out) >= n:
                break
        return out

    def best_by_layout(self) -> Dict[Tuple[str, str], WingletMetrics]:
        """Melhor formato de cada ``(tipo, configuração)``."""
        out: Dict[Tuple[str, str], WingletMetrics] = {}
        for m in self.ranking(10_000):
            out.setdefault((m.design.family, m.design.layout), m)
        return out

    def summary(self) -> Dict[str, object]:
        b, w = self.baseline, self.best
        out: Dict[str, object] = {"objetivo": OBJECTIVE_LABEL.get(self.objective, self.objective),
                                  "formatos avaliados": len(self.evaluated),
                                  "viáveis": sum(m.feasible for m in self.evaluated),
                                  "arrasto de perfil": self.viscous_source}
        if w is not None:
            out.update({
                "melhor formato": w.design.label(),
                "ΔCDi no CL de projeto [%]": _pct(w.cdi, b.cdi),
                "ΔCD no CL de projeto [%]": _pct(w.cd, b.cd),
                "ΔCL/CD [%]": _pct(w.ld, b.ld),
                "ΔCL no α de projeto [%]": _pct(w.cl_at_alpha, b.cl_at_alpha),
                "Δ momento fletor na raiz [%]": _pct(w.rbm, b.rbm),
                "Cn_beta (sem → com)": f"{b.cn_beta:+.4f} → {w.cn_beta:+.4f}",
                "Cl_beta (sem → com)": f"{b.cl_beta:+.4f} → {w.cl_beta:+.4f}",
                "Cy_beta (sem → com)": f"{b.cy_beta:+.4f} → {w.cy_beta:+.4f}",
                "envergadura total [m]": w.span,
            })
        return out


OBJECTIVE_LABEL = {
    "cdi": "menor arrasto induzido no CL de projeto",
    "cl": "maior CL no α de projeto",
    "cl_cd": "maior CL/CD no CL de projeto",
    "cn_beta": "maior Cn_beta (estabilidade direcional)",
    "cl_beta": "Cl_beta mais negativo (efeito diedro)",
    "cy_beta": "maior força lateral por derrapagem",
    "lateral": "látero-direcional ponderado (Cn_beta, Cl_beta, Cy_beta)",
}


def _latin_hypercube(n: int, dims: int, rng: np.random.Generator) -> np.ndarray:
    cut = (np.arange(n)[:, None] + rng.random((n, dims))) / n
    for d in range(dims):
        cut[:, d] = cut[rng.permutation(n), d]
    return cut


def _design_from_unit(u: Sequence[float], layout: str, cfg, family: str = "winglet") -> WingletDesign:
    values = {}
    for k, (name, rng_name) in enumerate(CONTINUOUS):
        lo, hi = getattr(cfg, rng_name)
        values[name] = float(lo + (hi - lo) * min(max(u[k], 0.0), 1.0))
    if family == "endplate":
        values["cant"] = 0.0
    return WingletDesign(layout=layout, airfoil=cfg.airfoil, family=family, **values)


def _unit_from_design(d: WingletDesign, cfg) -> np.ndarray:
    out = []
    for name, rng_name in CONTINUOUS:
        lo, hi = getattr(cfg, rng_name)
        out.append(0.5 if hi <= lo else (getattr(d, name) - lo) / (hi - lo))
    return np.clip(np.array(out), 0.0, 1.0)


def reference_designs(cfg) -> List[Tuple[str, WingletDesign]]:
    """Casos clássicos, dentro das faixas pedidas, para comparação."""
    clip = lambda v, r: float(min(max(v, r[0]), r[1]))  # noqa: E731
    h = clip(0.5 * sum(cfg.height_range), cfg.height_range)
    base = dict(height=h, root_chord=clip(1.0, cfg.root_chord_range), taper=clip(1.0, cfg.taper_range),
                sweep=clip(0.0, cfg.sweep_range), cant=clip(0.0, cfg.cant_range), toe=clip(0.0, cfg.toe_range),
                x_position=clip(0.0, cfg.x_position_range), airfoil=cfg.airfoil,
                lower_ratio=clip(1.0, cfg.lower_ratio_range))
    out = []
    fam = "endplate" if "endplate" in cfg.families else "winglet"
    if "both" in cfg.layouts:
        out.append(("endplate retangular", WingletDesign(layout="both", family=fam, **base)))
    if "up" in cfg.layouts and "winglet" in cfg.families:
        out.append(("winglet vertical", WingletDesign(layout="up", **{**base,
                    "root_chord": clip(0.65, cfg.root_chord_range), "taper": clip(0.4, cfg.taper_range),
                    "sweep": clip(30.0, cfg.sweep_range), "x_position": clip(1.0, cfg.x_position_range)})))
    if "down" in cfg.layouts:
        out.append((f"{fam} inferior", WingletDesign(layout="down", family=fam, **base)))
    if "up" in cfg.layouts and cfg.families == ["endplate"]:
        out.append(("endplate superior", WingletDesign(layout="up", family="endplate", **base)))
    return out


def optimize_winglets(evaluator: WingletEvaluator,
                      progress: Callable[[int, int, str], None] = lambda *_a: None,
                      cancelled: Callable[[], bool] = lambda: False) -> WingletStudy:
    """Sorteio + refinamento local dos melhores."""
    cfg = evaluator.cfg
    rng = np.random.default_rng(cfg.seed)
    study = WingletStudy(objective=cfg.objective, baseline=evaluator.baseline,
                         viscous_source=evaluator.viscous_source)
    total = cfg.samples + cfg.refine_top * cfg.refine_iterations + 3
    count = 0

    def tick(msg: str) -> None:
        nonlocal count
        count += 1
        progress(count, total, msg)

    for name, design in reference_designs(cfg):
        m = evaluator.run(design, name)
        study.references.append(m)
        study.evaluated.append(m)
        tick(name)

    unit = _latin_hypercube(cfg.samples, len(CONTINUOUS), rng)
    combos = [(f, lay) for f in cfg.families for lay in cfg.layouts]
    picks = [combos[i % len(combos)] for i in range(cfg.samples)]
    order = rng.permutation(len(picks))
    picks = [picks[i] for i in order]
    for k in range(cfg.samples):
        if cancelled():
            break
        family, layout = picks[k]
        m = evaluator.run(_design_from_unit(unit[k], layout, cfg, family))
        study.evaluated.append(m)
        tick(f"formato {k + 1}/{cfg.samples}")

    # Busca por padrões nos melhores (um por configuração antes de repetir).
    seeds: List[WingletMetrics] = []
    by_layout = study.best_by_layout()
    seeds.extend(by_layout.values())
    for m in study.ranking(cfg.refine_top + len(seeds)):
        if m not in seeds:
            seeds.append(m)
    seeds = sorted(seeds, key=lambda m: -m.score)[: cfg.refine_top]
    for seed in seeds:
        if cancelled():
            break
        best = seed
        x = _unit_from_design(seed.design, cfg)
        step = 0.15
        budget = cfg.refine_iterations
        while budget > 0 and step > 0.01 and not cancelled():
            improved = False
            for d in rng.permutation(len(CONTINUOUS)):
                if budget <= 0:
                    break
                lo, hi = getattr(cfg, CONTINUOUS[d][1])
                name = CONTINUOUS[d][0]
                if (hi <= lo or (name == "lower_ratio" and seed.design.layout != "both")
                        or (name == "cant" and seed.design.family == "endplate")):
                    continue
                for sign in (+1, -1):
                    trial = x.copy()
                    trial[d] = min(max(trial[d] + sign * step, 0.0), 1.0)
                    if trial[d] == x[d]:
                        continue
                    m = evaluator.run(_design_from_unit(trial, seed.design.layout, cfg, seed.design.family),
                                      "refino")
                    study.evaluated.append(m)
                    budget -= 1
                    tick("refino")
                    if m.feasible and m.score > best.score:
                        best, x, improved = m, trial, True
                        break
                    if budget <= 0:
                        break
            if not improved:
                step *= 0.5
    ranking = study.ranking(1)
    study.best = ranking[0] if ranking else None
    if study.best is not None:
        # Derivadas laterais de quem vai para o relatório.
        for m in study.ranking(10) + study.references:
            if not math.isfinite(m.cn_beta):
                full = evaluator.evaluate(m.design, lateral=True)
                m.cn_beta, m.cl_beta, m.cy_beta = full.cn_beta, full.cl_beta, full.cy_beta
    _study_warnings(study, cfg)
    return study


def _study_warnings(study: WingletStudy, cfg) -> None:
    b, w = study.baseline, study.best
    if w is None:
        study.warnings.append("Nenhum formato atendeu às restrições; relaxe os limites.")
        return
    if study.objective in ("cdi", "cl_cd") and w.cd >= b.cd:
        study.warnings.append("O melhor formato não reduz o CD total: o arrasto de perfil do winglet "
                              "supera o ganho em arrasto induzido neste CL de projeto.")
    for name, rng_name in CONTINUOUS:
        lo, hi = getattr(cfg, rng_name)
        v = getattr(w.design, name)
        if name == "cant" and w.design.family == "endplate":
            continue
        if hi > lo and (name != "lower_ratio" or w.design.layout == "both") and \
                min(v - lo, hi - v) < 0.02 * (hi - lo):
            study.warnings.append(f"'{name}' do melhor formato está no limite da faixa ({v:.3g}); "
                                  "o ótimo pode estar fora dela.")
    if w.span > b.span * 1.005:
        study.warnings.append(f"A inclinação do winglet aumenta a envergadura de {b.span:.3f} para "
                              f"{w.span:.3f} m: parte do ganho vem disso. Se houver limite de "
                              "envergadura (regulamento), defina-o em 'envergadura máxima'.")
    if study.objective in LATERAL_OBJECTIVES and w.cl_beta < -0.15:
        study.warnings.append(f"Cl_beta de {w.cl_beta:+.3f}/rad é um efeito diedro forte: pode piorar o "
                              "dutch roll e o comportamento com rajada lateral.")
    if math.isfinite(w.rbm) and w.rbm > b.rbm * 1.05:
        study.warnings.append(f"O winglet aumenta o momento fletor na raiz em {_pct(w.rbm, b.rbm):.1f} %: "
                              "confira a longarina.")
    if w.design.layout in ("down", "both"):
        study.warnings.append(f"O winglet inferior desce {w.height_down * 1000:.0f} mm abaixo da ponta: "
                              "confira a folga no solo na rotação e no pouso.")


# --------------------------------------------------------------------------- #
# Figuras e relatório
# --------------------------------------------------------------------------- #


def _right_polygons(surface: LiftingSurface) -> List[np.ndarray]:
    """Painéis (BA → BF) do lado direito da superfície, entre seções."""
    from aircraft.mesh import _point

    out = []
    for a, b in zip(surface.sections[:-1], surface.sections[1:]):
        out.append(np.array([
            _point(surface, a.y, a.chord, a.offset, 0.0, 1.0), _point(surface, b.y, b.chord, b.offset, 0.0, 1.0),
            _point(surface, b.y, b.chord, b.offset, 1.0, 1.0), _point(surface, a.y, a.chord, a.offset, 1.0, 1.0),
        ]))
    return out


COMPARE_COLORS = {"base": "#7F7F7F", "best": "#0072B2"}
COMPARE_LABELS = {"base": "sem winglet", "best": "com winglet"}


def geometry_figure(aircraft: Aircraft, design: WingletDesign):
    """Três vistas e perspectiva da ponta da asa com o winglet, cotadas."""
    from matplotlib.figure import Figure

    base = strip_winglets(aircraft)
    wing = base.wing
    wl = winglet_surfaces(base, design)
    x_le, y_tip, z_tip, c_tip, dih = wing_tip(base)
    wing_polys = _right_polygons(wing)
    wl_polys = [(s, _right_polygons(s)) for s in wl]
    fill = {UPPER_NAME: "#0072B2", LOWER_NAME: "#D55E00"}

    fig = Figure(figsize=(11, 7.2), dpi=120, layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1])
    ax3 = fig.add_subplot(grid[:, 0], projection="3d")
    front = fig.add_subplot(grid[0, 1])
    side = fig.add_subplot(grid[0, 2])
    top = fig.add_subplot(grid[1, 1])
    info = fig.add_subplot(grid[1, 2])
    info.axis("off")

    # Recorte: o terço externo da semiasa e a altura do winglet.
    reach = max([abs(p[:, 2] - z_tip).max() for _s, ps in wl_polys for p in ps] + [0.05])
    y_min = max(0.0, y_tip - max(2.0 * c_tip, 2.5 * reach))

    def draw(ax, i, j, poly, color, alpha):
        ax.fill(poly[:, i], poly[:, j], color=color, alpha=alpha, lw=0)
        ax.plot(np.append(poly[:, i], poly[0, i]), np.append(poly[:, j], poly[0, j]), color=color, lw=1.2)

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    for poly in wing_polys:
        if poly[:, 1].max() < y_min:
            continue
        clip = poly.copy()
        for pts in (clip,):
            pts[:, 1] = np.maximum(pts[:, 1], y_min)
        ax3.add_collection3d(Poly3DCollection([clip], facecolor="#BBBBBB", edgecolor="#555555", alpha=0.6))
        draw(top, 1, 0, clip, "#999999", 0.25)
    for surface, polys in wl_polys:
        for poly in polys:
            ax3.add_collection3d(Poly3DCollection([poly], facecolor=fill[surface.name],
                                                  edgecolor="k", alpha=0.75))
            draw(front, 1, 2, poly, fill[surface.name], 0.35)
            draw(side, 0, 2, poly, fill[surface.name], 0.35)
            draw(top, 1, 0, poly, fill[surface.name], 0.35)

    # Asa na vista frontal (linha com diedro e espessura) e lateral (perfil).
    t = 0.12 * c_tip
    yy = np.linspace(y_min, y_tip, 20)
    zz = wing.position[2] + np.array([wing.dihedral_height(y - wing.position[1]) for y in yy])
    front.fill_between(yy, zz - t / 2, zz + t / 2, color="#999999", alpha=0.6, lw=0)
    xs = np.linspace(0, 1, 60)
    thick = 5 * 0.12 * (0.2969 * np.sqrt(xs) - 0.126 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1015 * xs ** 4)
    side.fill_between(x_le + xs * c_tip, z_tip - thick * c_tip, z_tip + thick * c_tip, color="#999999",
                      alpha=0.6, lw=0, label="ponta da asa")
    side.legend(fontsize=7, loc="upper left")

    for ax, title, xl, yl in ((front, "Vista frontal (de trás para a frente)", "y [m]", "z [m]"),
                              (side, "Vista lateral (de fora)", "x [m]", "z [m]"),
                              (top, "Vista superior", "y [m]", "x [m]")):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    top.invert_yaxis()
    front.set_xlim(y_min, None)

    allp = np.vstack([p for _s, ps in wl_polys for p in ps] + [np.array([[x_le, y_min, z_tip],
                                                                           [x_le + c_tip, y_tip, z_tip]])])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = (hi - lo).max()
    mid = 0.5 * (hi + lo)
    ax3.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax3.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax3.set_zlim(mid[2] - span / 2, mid[2] + span / 2)
    ax3.view_init(elev=22, azim=-125)
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_zlabel("z")
    ax3.set_title(f"Perspectiva: {FAMILY_LABEL[design.family]} {LAYOUT_LABEL[design.layout]}", fontsize=9)

    c_root = c_tip * design.root_chord
    ext = projected_extent(base, design)
    lines = [
        f"Tipo: {FAMILY_LABEL[design.family]} {LAYOUT_LABEL[design.layout]}",
        f"Altura (ao longo): {design.height * 1000:.0f} mm"
        + (f"  ·  inferior {design.height * design.lower_ratio * 1000:.0f} mm" if design.layout == "both" else ""),
        f"Altura vertical: +{ext['up'] * 1000:.0f} / −{ext['down'] * 1000:.0f} mm",
        f"Corda na base: {c_root * 1000:.0f} mm ({design.root_chord:.0%} da ponta)",
        f"Corda no topo: {c_root * design.taper * 1000:.0f} mm",
        f"Enflechamento do BA: {design.sweep:.1f}°",
        ("Perpendicular à asa (diedro da ponta "
         f"{dih:.1f}°)") if design.family == "endplate" else f"Cant (para fora): {design.cant:.1f}°",
        f"Toe-out: {design.toe:+.1f}°",
        f"Base a {design.x_position * (c_tip - c_root) * 1000:.0f} mm do BA da ponta",
        f"Perfil: {design.airfoil}",
        f"Envergadura total: {ext['span']:.3f} m",
        f"Área dos winglets (2 lados): {ext['area'] * 1e4:.0f} cm²",
    ]
    info.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace",
              transform=info.transAxes)
    return fig


def _sym_sweep(sweep) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Varredura em β espelhada para −β (Cy, Cn e Cl são ímpares em β)."""
    b = np.asarray(sweep.beta, float)
    keep = b > 0
    beta = np.concatenate([-b[keep][::-1], b])
    def odd(v):
        v = np.asarray(v, float)
        return np.concatenate([-v[keep][::-1], v])
    return beta, odd(sweep.cy), odd(sweep.cn), odd(sweep.croll)


def alpha_figure(comparison: Dict[str, Dict[str, object]]):
    """CL, CD e Cm contra α, sem e com o winglet."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.6), dpi=120, layout="constrained")
    axes = fig.subplots(1, 3)
    for key in ("base", "best"):
        pol = comparison.get(key, {}).get("polar")
        if pol is None:
            continue
        a = [q.alpha for q in pol.points]
        for ax, attr in zip(axes, ("cl", "cd", "cm")):
            ax.plot(a, [getattr(q, attr) for q in pol.points], color=COMPARE_COLORS[key], marker="o", ms=3,
                    label=COMPARE_LABELS[key])
    for ax, label in zip(axes, ("CL", "CD", "Cm (CG)")):
        ax.set_xlabel("α [°]")
        ax.set_ylabel(label)
        ax.set_title(f"{label} × α", fontsize=10)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    return fig


def beta_figure(comparison: Dict[str, Dict[str, object]]):
    """Cy, Cn e Cl (rolamento) contra β, sem e com o winglet."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.6), dpi=120, layout="constrained")
    axes = fig.subplots(1, 3)
    alpha = None
    for key in ("base", "best"):
        sw = comparison.get(key, {}).get("sweep")
        if sw is None:
            continue
        alpha = sw.alpha
        beta, cy, cn, cr = _sym_sweep(sw)
        d = sw.derivatives
        for ax, v, slope, name in zip(axes, (cy, cn, cr), (d.cy_beta, d.cn_beta, d.cl_beta),
                                      ("Cy", "Cn", "Cl")):
            ax.plot(beta, v, color=COMPARE_COLORS[key], marker="o", ms=3,
                    label=f"{COMPARE_LABELS[key]} ({name}β = {slope:+.4f}/rad)")
    for ax, label in zip(axes, ("Cy (força lateral)", "Cn (guinada)", "Cl (rolamento)")):
        ax.set_xlabel("β [°]")
        ax.set_ylabel(label.split()[0])
        ax.set_title(f"{label} × β", fontsize=10)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    if alpha is not None:
        fig.suptitle(f"Derrapagem a α = {alpha:.1f}° (CL de projeto)", fontsize=10)
    return fig


def figures(study: WingletStudy, aircraft: Aircraft, out_dir: Path,
            comparison: Optional[Dict[str, Dict[str, object]]] = None) -> List[Tuple[Path, str]]:
    from matplotlib.figure import Figure

    from plots.style import PALETTE as C

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs: List[Tuple[Path, str]] = []
    b = study.baseline
    lay_color = {"up": C[0], "down": C[1], "both": C[2]}
    fam_marker = {"winglet": "o", "endplate": "s"}

    if study.best is not None:
        p = out_dir / "winglet_formato.png"
        geometry_figure(aircraft, study.best.design).savefig(p)
        figs.append((p, "Formato escolhido: perspectiva, três vistas da ponta direita e cotas."))
    if comparison:
        if any(v.get("polar") is not None for v in comparison.values()):
            p = out_dir / "winglet_alpha.png"
            alpha_figure(comparison).savefig(p)
            figs.append((p, "CL, CD e Cm contra α sem e com o winglet (polar completa, VLM + faixas viscosas)."))
        if any(v.get("sweep") is not None for v in comparison.values()):
            p = out_dir / "winglet_beta.png"
            beta_figure(comparison).savefig(p)
            figs.append((p, "Força lateral, guinada e rolamento contra a derrapagem, sem e com o winglet. "
                            "A curva em β negativo é o espelho da positiva (aeronave simétrica)."))

    fig = Figure(figsize=(11, 4), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    for fam in ("winglet", "endplate"):
        for lay in ("up", "down", "both"):
            pts = [m for m in study.evaluated if m.design and m.design.layout == lay
                   and m.design.family == fam and math.isfinite(m.cdi)]
            if not pts:
                continue
            for group, ok in (([m for m in pts if m.feasible], True), ([m for m in pts if not m.feasible], False)):
                if not group:
                    continue
                kw = dict(s=14, color=lay_color[lay], alpha=0.8 if ok else 0.3,
                          marker=fam_marker[fam] if ok else "x")
                a1.scatter([m.added_area * 1e4 for m in group], [_pct(m.cdi, b.cdi) for m in group],
                           label=f"{fam} {LAYOUT_LABEL[lay]}" + ("" if ok else " (fora das restrições)"), **kw)
                a2.scatter([_pct(m.rbm, b.rbm) for m in group], [_pct(m.ld, b.ld) for m in group], **kw)
    if study.best:
        w = study.best
        a1.scatter([w.added_area * 1e4], [_pct(w.cdi, b.cdi)], s=140, facecolor="none", edgecolor="k", lw=1.5,
                   label="escolhido")
        a2.scatter([_pct(w.rbm, b.rbm)], [_pct(w.ld, b.ld)], s=140, facecolor="none", edgecolor="k", lw=1.5)
    for ax in (a1, a2):
        ax.axhline(0, color="#999999", lw=0.8)
        ax.grid(alpha=0.3)
    a2.axvline(0, color="#999999", lw=0.8)
    a1.set_xlabel("área dos winglets [cm²]")
    a1.set_ylabel("ΔCDi no CL de projeto [%]")
    a1.set_title("Arrasto induzido contra tamanho", fontsize=10)
    a1.legend(fontsize=6.5)
    a2.set_xlabel("Δ momento fletor na raiz [%]")
    a2.set_ylabel("ΔCL/CD no CL de projeto [%]")
    a2.set_title("Eficiência contra carga na longarina", fontsize=10)
    p = out_dir / "winglet_nuvem.png"
    fig.savefig(p)
    figs.append((p, "Todos os formatos avaliados (círculo = winglet, quadrado = endplate, × = fora das "
                    "restrições). O círculo preto marca o escolhido."))

    loads = {k: v.get("loads") for k, v in (comparison or {}).items() if v.get("loads")}
    if loads:
        fig = Figure(figsize=(11, 3.4), dpi=130, layout="constrained")
        ax = fig.subplots()
        for key, (ys, load) in loads.items():
            ax.plot(ys, load, color=COMPARE_COLORS[key], marker="o", ms=2, label=COMPARE_LABELS[key])
        ax.set_xlabel("y [m]")
        ax.set_ylabel("cl·c [m]")
        ax.set_title(f"Carregamento da asa no CL de projeto ({b.cl_design:.2f})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        p = out_dir / "winglet_carregamento.png"
        fig.savefig(p)
        figs.append((p, "Carga na envergadura no CL de projeto: o winglet mantém a carga até a ponta."))
    return figs


def report_section(report, study: WingletStudy, aircraft: Aircraft, plots_dir: Path, cfg,
                   comparison: Optional[Dict[str, Dict[str, object]]] = None) -> None:
    b = study.baseline
    report.heading("1. Objetivo e método")
    report.paragraph(
        f"Objetivo: **{OBJECTIVE_LABEL.get(study.objective, study.objective)}**. Cada formato é montado como "
        "superfícies inclinadas na ponta da asa e resolvido pelo VLM da aeronave inteira com as faixas viscosas "
        f"(arrasto de perfil: {study.viscous_source}). Arrasto e CL/CD são comparados no CL de projeto "
        f"({cfg.design_cl:.2f}), com a área de referência da asa; o CL no α de projeto ({cfg.design_alpha:.1f}°) "
        "mede o ganho de sustentação. Na busca o VLM é linear e sem trimagem; a polar final usa a configuração "
        "completa. Busca: casos de referência, hipercubo latino e busca por padrões nos melhores.")
    report.key_values({k: (round(v, 4) if isinstance(v, float) else v) for k, v in study.summary().items()})
    report.heading("2. Faixas e restrições")
    rows = [{"variável": n, "mínimo": getattr(cfg, r)[0], "máximo": getattr(cfg, r)[1]} for n, r in CONTINUOUS]
    report.table(rows)
    report.key_values({
        "tipos": ", ".join(FAMILY_LABEL[x] for x in cfg.families),
        "configurações": ", ".join(LAYOUT_LABEL[x] for x in cfg.layouts),
        "perfil do winglet": cfg.airfoil,
        "envergadura máxima [m]": cfg.max_span_m or "livre",
        "altura máxima acima [m]": cfg.max_height_up_m or "livre",
        "altura máxima abaixo [m]": cfg.max_height_down_m or "livre",
        "aumento máximo de CD": f"{cfg.max_cd_increase:.0%}" if cfg.max_cd_increase else "livre",
        "aumento máximo do momento fletor": f"{cfg.max_rbm_increase:.0%}" if cfg.max_rbm_increase else "livre",
    })
    report.heading("3. Resultados")
    for path, caption in figures(study, aircraft, plots_dir, comparison):
        report.image(path, caption)
    report.heading("Sem winglet, referências e melhores formatos", 3)
    rows = [b.to_row(b)] + [m.to_row(b) for m in study.references] + [m.to_row(b) for m in study.ranking(10)]
    report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    report.heading("Melhor de cada configuração", 3)
    report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.to_row(b).items()}
                  for m in study.best_by_layout().values()])
    for w in study.warnings:
        report.note(w, "warning")
    report.paragraph(
        "Limites: esteira reta do VLM; junção asa-winglet sem carenagem (a interferência viscosa na junção e o "
        "arrasto de onda de pressão na quina não entram); arrasto de perfil do winglet pela polar do perfil no "
        "Reynolds local, sem o escoamento cruzado da ponta.")

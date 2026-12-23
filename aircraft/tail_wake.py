r"""Interferência da esteira da asa no profundor.

O VLM já resolve a asa e o profundor juntos, então o *downwash* da asa já
reduz o ângulo que o profundor enxerga em toda a polar. Este módulo **separa**
esse efeito para que ele possa ser visto e usado no projeto da cauda:

1. ângulo de *downwash* :math:`\varepsilon` em cada faixa do profundor (só a
   velocidade induzida pela asa, com a circulação resolvida da aeronave
   inteira) e a média ponderada pela área;
2. gradiente :math:`d\varepsilon/d\alpha`, comparado com a estimativa clássica
   :math:`2 C_{L\alpha,w}/(\pi A_w)`;
3. ângulo efetivo do profundor :math:`\alpha_h = \alpha + i_h - \varepsilon`
   e a sustentação dele;
4. eficiência instalada: inclinação da sustentação do profundor atrás da asa
   dividida pela dele isolado, que no escoamento potencial vale
   :math:`\eta\,(1 - d\varepsilon/d\alpha)` com :math:`\eta = 1`;
5. posição da esteira da asa na estação do profundor e a perda de pressão
   dinâmica estimada pela esteira viscosa (Silverstein e Katzoff, NACA TR 648);
6. estudo de posição: altura e braço do profundor contra
   :math:`d\varepsilon/d\alpha`, margem estática e ângulo de equilíbrio.

Limites: a esteira do VLM é reta (não enrola nem afunda com o tempo), o que é
bom em ângulos moderados. Perto do estol o *downwash* real muda e a esteira
viscosa engrossa: ali o resultado é indicativo.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import Aircraft, LiftingSurface, SURFACE_HTAIL, SURFACE_WING
from aircraft.mesh import build_mesh
from aircraft.vlm import VLMSolver, _mirror, horseshoe_velocity
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Arrasto de perfil da asa usado na esteira viscosa quando não há polar.
DEFAULT_WING_CD0 = 0.012


@dataclass
class WakePoint:
    """Resultado em um ângulo de ataque."""

    alpha: float
    cl: float
    epsilon: float                 # downwash médio no profundor [graus]
    alpha_tail: float              # α + i_h − ε [graus]
    cl_tail: float                 # CL do profundor, pela área dele
    cm_tail: float                 # contribuição do profundor ao Cm (referência da asa)
    wake_height: float             # altura do centro da esteira na estação do profundor [m]
    clearance: float               # profundor − esteira [m] (positivo: acima)
    wake_half_width: float         # meia espessura da esteira viscosa [m]
    q_ratio: float                 # pressão dinâmica no profundor / q∞ (estimativa viscosa)
    in_wake: bool
    epsilon_strips: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_strips: np.ndarray = field(default_factory=lambda: np.empty(0))

    def to_row(self) -> Dict[str, object]:
        return {"alpha": self.alpha, "CL": self.cl, "epsilon_deg": self.epsilon,
                "alpha_profundor_deg": self.alpha_tail, "CL_profundor": self.cl_tail,
                "Cm_profundor": self.cm_tail, "altura_esteira_m": self.wake_height,
                "folga_m": self.clearance, "meia_espessura_esteira_m": self.wake_half_width,
                "q_profundor_q_inf": self.q_ratio, "na_esteira": self.in_wake}


@dataclass
class PositionCase:
    """Um caso do estudo de posição do profundor."""

    dz: float                      # deslocamento vertical do profundor [m]
    arm_factor: float              # braço / braço atual
    tail_x: float
    tail_z: float
    depsilon: float
    efficiency: float
    static_margin: float
    trim_alpha: float
    clearance: float               # na α de referência [m]

    def to_row(self) -> Dict[str, object]:
        return {"dz_m": self.dz, "braco_rel": self.arm_factor, "x_profundor_m": self.tail_x,
                "z_profundor_m": self.tail_z, "deps_dalpha": self.depsilon,
                "eficiencia": self.efficiency, "margem_estatica": self.static_margin,
                "alpha_equilibrio_deg": self.trim_alpha, "folga_esteira_m": self.clearance}


@dataclass
class TailWakeResult:
    """Análise completa da esteira no profundor."""

    points: List[WakePoint] = field(default_factory=list)
    depsilon: float = float("nan")            # dε/dα (regressão no trecho linear)
    depsilon_classic: float = float("nan")    # 2 CLα_w / (π A_w)
    cla_wing: float = float("nan")            # asa isolada [1/rad]
    cla_tail_isolated: float = float("nan")   # profundor isolado, pela área dele [1/rad]
    cla_tail_installed: float = float("nan")  # profundor atrás da asa [1/rad]
    efficiency: float = float("nan")          # instalado / isolado
    cla_aircraft: float = float("nan")        # aeronave completa [1/rad]
    np_shift: float = float("nan")            # ponto neutro perdido pelo downwash [fração de c]
    epsilon0: float = float("nan")            # ε com α = 0 [graus]
    incidence: float = 0.0
    reference_alpha: float = float("nan")
    tail_arm: float = float("nan")
    tail_height: float = float("nan")         # z do profundor − z do BF da asa [m]
    wing_cd0: float = DEFAULT_WING_CD0
    positions: List[PositionCase] = field(default_factory=list)
    position_dz: List[float] = field(default_factory=list)
    position_arms: List[float] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        ref = self.reference_point()
        out = {
            "dε/dα (VLM)": self.depsilon,
            "dε/dα (2CLα/πA)": self.depsilon_classic,
            "ε a α = 0 [°]": self.epsilon0,
            "eficiência do profundor (1 − dε/dα)": self.efficiency,
            "ponto neutro perdido pelo downwash [% da CMA]": 100 * self.np_shift,
            "CLα profundor isolado [1/rad]": self.cla_tail_isolated,
            "CLα profundor instalado [1/rad]": self.cla_tail_installed,
            "braço do profundor [m]": self.tail_arm,
            "altura do profundor sobre o BF da asa [m]": self.tail_height,
        }
        if ref is not None:
            out.update({
                "α de referência [°]": ref.alpha,
                "ε na referência [°]": ref.epsilon,
                "α efetivo do profundor [°]": ref.alpha_tail,
                "folga até o centro da esteira [m]": ref.clearance,
                "q no profundor / q∞": ref.q_ratio,
            })
        return out

    def reference_point(self) -> Optional[WakePoint]:
        if not self.points:
            return None
        if math.isfinite(self.reference_alpha):
            return min(self.points, key=lambda p: abs(p.alpha - self.reference_alpha))
        return self.points[len(self.points) // 2]

    def rows(self) -> List[Dict[str, object]]:
        return [p.to_row() for p in self.points]


# --------------------------------------------------------------------------- #
# Cálculo
# --------------------------------------------------------------------------- #


def _surface_index(aircraft: Aircraft, kind: str) -> int:
    for i, s in enumerate(aircraft.surfaces):
        if s.kind == kind:
            return i
    return -1


def _solver(aircraft: Aircraft, mesh=None, ground_height: Optional[float] = None) -> VLMSolver:
    mesh = mesh or build_mesh(aircraft)
    return VLMSolver(mesh, aircraft.reference_area, aircraft.reference_chord,
                     aircraft.reference_span, cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
                     ground_height=ground_height)


def wing_downwash(solver: VLMSolver, gamma: np.ndarray, alpha_deg: float,
                  wing_mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Ângulo de *downwash* [graus] induzido **só pela asa** nos pontos dados.

    Positivo para baixo, medido no referencial do vento. Os vórtices livres
    discretos representam uma folha contínua; para que um ponto do profundor
    que passa perto de um deles não leia o pico do filamento isolado, o núcleo
    usado aqui vale metade da largura típica das faixas da asa.
    """
    mesh = solver.mesh
    spacing = np.median(np.linalg.norm(mesh.vortex_b[wing_mask] - mesh.vortex_a[wing_mask], axis=1))
    core = max(float(np.max(solver.core_radius)), 0.5 * float(spacing))
    a = math.radians(alpha_deg)
    wake = np.array([math.cos(a), 0.0, math.sin(a)])
    w = np.where(wing_mask)[0]
    vel = horseshoe_velocity(points, mesh.vortex_a[w], mesh.vortex_b[w], wake,
                             core_radius=core,
                             trail_a=mesh.trail_a[w], trail_b=mesh.trail_b[w])
    if solver.ground_z is not None:
        vel = vel - horseshoe_velocity(
            points, _mirror(mesh.vortex_a[w], solver.ground_z), _mirror(mesh.vortex_b[w], solver.ground_z),
            np.array([wake[0], 0.0, -wake[2]]), core_radius=core,
            trail_a=_mirror(mesh.trail_a[w], solver.ground_z),
            trail_b=_mirror(mesh.trail_b[w], solver.ground_z))
    v = np.einsum("mnk,n->mk", vel, gamma[w])
    x_w = np.array([math.cos(a), 0.0, math.sin(a)])
    z_w = np.array([-math.sin(a), 0.0, math.cos(a)])
    return np.degrees(np.arctan2(-(v @ z_w), 1.0 + v @ x_w))


def _wing_te(aircraft: Aircraft) -> Tuple[float, float, float]:
    """Bordo de fuga da raiz da asa ``(x, z)`` e corda média aerodinâmica."""
    wing = aircraft.wing
    root = wing.sections[0]
    return (wing.position[0] + root.offset + root.chord, wing.position[2],
            wing.mean_aerodynamic_chord)


def _tail_reference(tail: LiftingSurface) -> Tuple[float, float]:
    """Ponto de referência do profundor: 1/4 da corda da raiz ``(x, z)``."""
    root = tail.sections[0]
    return tail.position[0] + root.offset + 0.25 * root.chord, tail.position[2]


def viscous_wake(cd0: float, distance: float, chord: float) -> Tuple[float, float]:
    r"""Esteira viscosa da asa (Silverstein e Katzoff, NACA TR 648).

    Meia espessura :math:`\zeta = 0{,}68\,c\sqrt{c_{d0}(x/c + 0{,}15)}` e perda de
    pressão dinâmica no centro :math:`\Delta q/q = 2{,}42\sqrt{c_{d0}}/(x/c + 0{,}3)`.

    Returns:
        ``(meia espessura [m], perda de q no centro)``.
    """
    xc = max(distance / max(chord, 1e-9), 0.0)
    half = 0.68 * chord * math.sqrt(max(cd0, 0.0) * (xc + 0.15))
    loss = 2.42 * math.sqrt(max(cd0, 0.0)) / (xc + 0.3)
    return half, min(loss, 0.95)


def _q_ratio(clearance: float, half: float, loss: float) -> float:
    """Pressão dinâmica no profundor: perfil cos² dentro da esteira."""
    if half <= 0 or abs(clearance) >= half:
        return 1.0
    return 1.0 - loss * math.cos(0.5 * math.pi * clearance / half) ** 2


def analyze_tail_wake(
    aircraft: Aircraft,
    alphas: Sequence[float],
    analyzer=None,
    ground_height: Optional[float] = None,
    wing_cd0: Optional[Callable[[float], float]] = None,
    reference_alpha: float = float("nan"),
    position_study: bool = True,
    dz_factors: Sequence[float] = (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5),
    arm_factors: Sequence[float] = (0.8, 1.0, 1.2),
    message: Callable[[str], None] = lambda _m: None,
) -> TailWakeResult:
    """Analisa a esteira da asa no profundor ao longo de ``alphas``.

    Args:
        aircraft: Aeronave com asa e profundor.
        alphas: Ângulos de ataque [graus].
        analyzer: :class:`~aircraft.analysis.AircraftAnalyzer` já montado (com
            polares e correção não linear); ``None`` usa o VLM linear.
        ground_height: Altura em relação ao solo [m] (``None`` = ar livre).
        wing_cd0: Arrasto de perfil da asa em função de α, para a esteira
            viscosa; ``None`` usa 0,012.
        reference_alpha: Ângulo para os números de resumo (ex.: o de
            equilíbrio); ``nan`` usa o meio da varredura.
        position_study: Roda o estudo de altura e braço do profundor.
        dz_factors: Deslocamentos verticais do profundor, em cordas médias.
        arm_factors: Braços relativos ao atual.

    Raises:
        ValueError: Aeronave sem profundor.
    """
    tail = aircraft.horizontal_tail
    if tail is None:
        raise ValueError("A aeronave não tem profundor (superfície do tipo 'htail').")
    i_wing = _surface_index(aircraft, SURFACE_WING)
    i_tail = _surface_index(aircraft, SURFACE_HTAIL)

    if analyzer is not None:
        mesh, solver = analyzer.mesh, analyzer.solver
        solve = analyzer._solve
    else:
        mesh = build_mesh(aircraft)
        solver = _solver(aircraft, mesh, ground_height)
        solve = solver.solve
    wing_mask = mesh.surface_index == i_wing
    tail_mask = mesh.surface_index == i_tail
    tail_strips = sorted({int(s) for s in mesh.strip[tail_mask]})
    s_ref, c_ref = aircraft.reference_area, aircraft.reference_chord
    s_tail = tail.area

    x_te, z_te, mac = _wing_te(aircraft)
    x_t, z_t = _tail_reference(tail)
    res = TailWakeResult(incidence=float(tail.incidence), reference_alpha=float(reference_alpha),
                         tail_arm=float(x_t - aircraft.cg_x), tail_height=float(z_t - z_te))

    ctrl = mesh.control[tail_mask]
    area = mesh.area[tail_mask]
    strip_of = mesh.strip[tail_mask]
    for alpha in alphas:
        sol = solve(float(alpha))
        eps_panel = wing_downwash(solver, sol.gamma, alpha, wing_mask, ctrl)
        eps_strip = np.array([np.average(eps_panel[strip_of == s], weights=area[strip_of == s])
                              for s in tail_strips])
        strip_area = np.array([area[strip_of == s].sum() for s in tail_strips])
        eps = float(np.average(eps_strip, weights=strip_area))
        a = math.radians(alpha)
        lift_dir = np.array([-math.sin(a), 0.0, math.cos(a)])
        force = sol.panel_force[tail_mask]
        cl_tail = float((force @ lift_dir).sum() / (0.5 * s_tail))
        mid = 0.5 * (mesh.vortex_a[tail_mask] + mesh.vortex_b[tail_mask])
        moment = np.cross(mid - np.array([aircraft.cg_x, 0.0, aircraft.cg_z]), force).sum(axis=0)
        cm_tail = float(moment[1] / (0.5 * s_ref * c_ref))
        # Centro da esteira: sai do bordo de fuga na direção do escoamento local,
        # que já vem inclinado pelo downwash (média entre o BF e o profundor ≈ ε).
        dx = x_t - x_te
        z_wake = z_te + dx * math.tan(math.radians(alpha - eps))
        clearance = z_t - z_wake
        cd0 = float(wing_cd0(alpha)) if wing_cd0 is not None else DEFAULT_WING_CD0
        if not math.isfinite(cd0) or cd0 <= 0:
            cd0 = DEFAULT_WING_CD0
        half, loss = viscous_wake(cd0, math.hypot(dx, clearance), mac)
        q = _q_ratio(clearance, half, loss)
        res.points.append(WakePoint(
            alpha=float(alpha), cl=float(sol.cl), epsilon=eps, alpha_tail=float(alpha + tail.incidence - eps),
            cl_tail=cl_tail, cm_tail=cm_tail, wake_height=float(z_wake), clearance=float(clearance),
            wake_half_width=float(half), q_ratio=float(q), in_wake=bool(abs(clearance) < half),
            epsilon_strips=eps_strip, y_strips=mesh.strip_y[tail_strips]))
    if res.points:
        res.wing_cd0 = float(wing_cd0(res.reference_point().alpha)) if wing_cd0 else DEFAULT_WING_CD0

    # Gradientes no trecho linear (até metade da faixa positiva, sem estol).
    al = np.array([p.alpha for p in res.points])
    lin = (al >= min(0.0, al.max() - 1)) & (al <= max(6.0, al.min() + 2))
    if lin.sum() < 2:
        lin = np.ones_like(al, bool)
    if lin.sum() >= 2:
        eps = np.array([p.epsilon for p in res.points])
        clt = np.array([p.cl_tail for p in res.points])
        res.depsilon = float(np.polyfit(al[lin], eps[lin], 1)[0])
        res.epsilon0 = float(np.polyval(np.polyfit(al[lin], eps[lin], 1), 0.0))
        res.cla_tail_installed = float(np.degrees(np.polyfit(al[lin], clt[lin], 1)[0]))
        res.cla_aircraft = float(np.degrees(np.polyfit(al[lin], [p.cl for p in np.array(res.points)[lin]], 1)[0]))

    # Asa isolada e profundor isolado (mesma posição, sem a outra superfície).
    wing_only = Aircraft(name="asa", surfaces=[aircraft.wing], cg_x=aircraft.cg_x, cg_z=aircraft.cg_z)
    sw = _solver(wing_only, ground_height=ground_height)
    res.cla_wing = (sw.solve(4.0).cl - sw.solve(0.0).cl) / math.radians(4.0)
    tail_only = Aircraft(name="profundor", surfaces=[_as_wing(tail)], cg_x=aircraft.cg_x, cg_z=aircraft.cg_z)
    st = VLMSolver(build_mesh(tail_only), s_tail, tail.mean_aerodynamic_chord, tail.span,
                   cg=(aircraft.cg_x, 0.0, aircraft.cg_z), ground_height=ground_height)
    res.cla_tail_isolated = (st.solve(4.0).cl - st.solve(0.0).cl) / math.radians(4.0)
    ar = aircraft.wing.aspect_ratio
    res.depsilon_classic = float(2.0 * res.cla_wing / (math.pi * ar)) if ar > 0 else float("nan")
    if math.isfinite(res.cla_tail_installed) and res.cla_tail_isolated > 0:
        res.efficiency = float(res.cla_tail_installed / res.cla_tail_isolated)
    # ΔxNP/c = V_H · CLα_h · (dε/dα) / CLα: quanto o ponto neutro recuaria sem downwash.
    if all(map(math.isfinite, (res.depsilon, res.cla_aircraft))) and res.cla_aircraft > 0:
        vh = res.tail_arm * s_tail / (s_ref * c_ref)
        res.np_shift = float(vh * res.cla_tail_isolated * res.depsilon / res.cla_aircraft)

    _warnings(res)
    if position_study:
        message("Esteira × profundor: estudo de posição…")
        res.position_dz = [float(f * mac) for f in dz_factors]
        res.position_arms = [float(f) for f in arm_factors]
        res.positions = _position_study(aircraft, res.position_dz, res.position_arms, ground_height,
                                        res.reference_point().alpha if res.points else 4.0,
                                        res.wing_cd0)
    return res


def _as_wing(tail: LiftingSurface) -> LiftingSurface:
    """Cópia do profundor tratada como asa (para resolvê-lo isolado)."""
    other = copy.deepcopy(tail)
    other.kind = SURFACE_WING
    other.controls = []
    return other


def _moved(aircraft: Aircraft, dz: float, arm_factor: float) -> Aircraft:
    plane = copy.deepcopy(aircraft)
    tail = plane.horizontal_tail
    x0, y0, z0 = tail.position
    x_new = plane.cg_x + (x0 - plane.cg_x) * arm_factor
    dx = x_new - x0
    tail.position = (x_new, y0, z0 + dz)
    # A deriva acompanha o braço (não a altura): numa cauda em T o profundor
    # sobe pela deriva, que continua onde está.
    fin = plane.vertical_tail
    if fin is not None:
        fx, fy, fz = fin.position
        fin.position = (fx + dx, fy, fz)
    return plane


def _position_study(aircraft: Aircraft, dzs: Sequence[float], arms: Sequence[float],
                    ground_height: Optional[float], ref_alpha: float, cd0: float) -> List[PositionCase]:
    """VLM linear em α = 0 e 4° para cada posição do profundor."""
    out = []
    i_wing = _surface_index(aircraft, SURFACE_WING)
    for arm in arms:
        for dz in dzs:
            plane = _moved(aircraft, dz, arm)
            try:
                mesh = build_mesh(plane)
                solver = _solver(plane, mesh, ground_height)
                tail_mask = mesh.surface_index == _surface_index(plane, SURFACE_HTAIL)
                wing_mask = mesh.surface_index == i_wing
                s0, s4 = solver.solve(0.0), solver.solve(4.0)
                ctrl = mesh.control[tail_mask]
                area = mesh.area[tail_mask]
                e0 = float(np.average(wing_downwash(solver, s0.gamma, 0.0, wing_mask, ctrl), weights=area))
                e4 = float(np.average(wing_downwash(solver, s4.gamma, 4.0, wing_mask, ctrl), weights=area))
                lift_dir = lambda a: np.array([-math.sin(a), 0.0, math.cos(a)])  # noqa: E731
                # Mesma normalização do profundor isolado (S = 1, q = 1/2).
                cl0 = (s0.panel_force[tail_mask] @ lift_dir(0.0)).sum() / 0.5
                cl4 = (s4.panel_force[tail_mask] @ lift_dir(math.radians(4.0))).sum() / 0.5
                tail_only = Aircraft(surfaces=[_as_wing(plane.horizontal_tail)], cg_x=plane.cg_x)
                st = VLMSolver(build_mesh(tail_only), 1.0, 1.0, 1.0, ground_height=ground_height)
                iso = (st.solve(4.0).cl - st.solve(0.0).cl)
                eff = float((cl4 - cl0) / iso) if abs(iso) > 1e-12 else float("nan")
                slope = (s4.cm - s0.cm) / (s4.cl - s0.cl) if abs(s4.cl - s0.cl) > 1e-9 else float("nan")
                trim = float(-s0.cm * 4.0 / (s4.cm - s0.cm)) if abs(s4.cm - s0.cm) > 1e-12 else float("nan")
                x_te, z_te, _mac = _wing_te(plane)
                x_t, z_t = _tail_reference(plane.horizontal_tail)
                eps_ref = e0 + (e4 - e0) * ref_alpha / 4.0
                z_wake = z_te + (x_t - x_te) * math.tan(math.radians(ref_alpha - eps_ref))
                out.append(PositionCase(dz=float(dz), arm_factor=float(arm), tail_x=float(x_t), tail_z=float(z_t),
                                        depsilon=float((e4 - e0) / 4.0), efficiency=eff,
                                        static_margin=float(-slope), trim_alpha=trim,
                                        clearance=float(z_t - z_wake)))
            except Exception as exc:  # noqa: BLE001 - um caso ruim não derruba o estudo
                logger.warning("Estudo de posição (dz=%.3f, braço ×%.2f): %s", dz, arm, exc)
    return out


def _warnings(res: TailWakeResult) -> None:
    # Aviso só quando a perda de pressão dinâmica é sensível (> 5 %).
    hit = [p for p in res.points if p.in_wake and p.q_ratio < 0.95]
    if hit:
        worst = min(hit, key=lambda p: p.q_ratio)
        res.warnings.append(
            f"Entre {hit[0].alpha:.0f}° e {hit[-1].alpha:.0f}° o profundor passa pela esteira viscosa da asa; "
            f"o pior caso é a {worst.alpha:.0f}° (folga {worst.clearance * 1000:+.0f} mm, meia espessura "
            f"{worst.wake_half_width * 1000:.0f} mm), com pressão dinâmica ≈ {worst.q_ratio:.0%} da do "
            "escoamento livre: menos autoridade do profundor e queda local da estabilidade. Subir ou baixar "
            "o profundor (estudo de posição) tira a cauda dessa faixa.")
    if math.isfinite(res.efficiency) and res.efficiency < 0.5:
        res.warnings.append(f"Eficiência do profundor de {res.efficiency:.2f}: mais da metade da "
                            "sustentação dele se perde no downwash da asa.")
    if math.isfinite(res.depsilon) and math.isfinite(res.depsilon_classic) and res.depsilon_classic > 0:
        dev = res.depsilon / res.depsilon_classic - 1.0
        if abs(dev) > 0.3:
            res.warnings.append(
                f"dε/dα do VLM ({res.depsilon:.3f}) difere {dev:+.0%} da estimativa clássica "
                f"({res.depsilon_classic:.3f}); a fórmula 2CLα/πA vale para o profundor no plano da asa "
                "e longe dela, e o VLM considera a posição real.")


# --------------------------------------------------------------------------- #
# Figuras e relatório
# --------------------------------------------------------------------------- #


def figures(res: TailWakeResult, aircraft: Aircraft, out_dir: Path) -> List[Tuple[Path, str]]:
    """Gráficos da análise; devolve ``(caminho, legenda)``."""
    from matplotlib.figure import Figure

    from plots.style import PALETTE as C

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs: List[Tuple[Path, str]] = []
    al = np.array([p.alpha for p in res.points])
    eps = np.array([p.epsilon for p in res.points])

    fig = Figure(figsize=(11, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(al, eps, color=C[0], marker="o", ms=3, label="ε médio (VLM)")
    if math.isfinite(res.depsilon_classic) and math.isfinite(res.epsilon0):
        a1.plot(al, res.epsilon0 + res.depsilon_classic * al, color=C[1], ls="--",
                label=f"ε0 + (2CLα/πA)·α, dε/dα = {res.depsilon_classic:.3f}")
    a1.set_xlabel("α [°]")
    a1.set_ylabel("ε [°]")
    a1.set_title(f"Downwash no profundor (dε/dα = {res.depsilon:.3f})", fontsize=10)
    a1.legend(fontsize=7)
    a2.plot(al, al, color="#999999", ls=":", label="α da aeronave")
    a2.plot(al, [p.alpha_tail for p in res.points], color=C[2], marker="o", ms=3, label="α efetivo do profundor")
    a2.set_xlabel("α [°]")
    a2.set_ylabel("ângulo [°]")
    a2.set_title(f"α_h = α + i_h − ε (i_h = {res.incidence:+.1f}°)", fontsize=10)
    a2.legend(fontsize=7)
    a3.plot(al, [p.cl_tail for p in res.points], color=C[3], marker="o", ms=3, label="CL do profundor")
    a3b = a3.twinx()
    a3b.plot(al, [p.cm_tail for p in res.points], color=C[4], marker="s", ms=3, label="Cm do profundor")
    a3b.grid(False)
    a3.set_xlabel("α [°]")
    a3.set_ylabel("CL_h (área do profundor)", color=C[3])
    a3b.set_ylabel("ΔCm (ref. da asa)", color=C[4])
    a3.set_title(f"Eficiência instalada {res.efficiency:.2f}", fontsize=10)
    p = out_dir / "esteira_downwash.png"
    fig.savefig(p)
    figs.append((p, "Downwash médio no profundor, ângulo efetivo e sustentação/momento do profundor."))

    fig = Figure(figsize=(11, 3.8), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    clear = np.array([p.clearance for p in res.points]) * 1000
    half = np.array([p.wake_half_width for p in res.points]) * 1000
    a1.fill_between(al, -half, half, color=C[5], alpha=0.25, label="esteira viscosa (±meia espessura)")
    a1.axhline(0, color=C[5], lw=1)
    a1.plot(al, clear, color=C[0], marker="o", ms=3, label="profundor (1/4 da corda da raiz)")
    a1.set_xlabel("α [°]")
    a1.set_ylabel("altura relativa ao centro da esteira [mm]")
    a1.set_title("Posição do profundor em relação à esteira da asa", fontsize=10)
    a1.legend(fontsize=7)
    a2.plot(al, [p.q_ratio for p in res.points], color=C[3], marker="o", ms=3)
    a2.set_ylim(min(0.5, min(p.q_ratio for p in res.points) - 0.05), 1.02)
    a2.set_xlabel("α [°]")
    a2.set_ylabel("q_profundor / q∞")
    a2.set_title("Pressão dinâmica no profundor (esteira viscosa)", fontsize=10)
    p = out_dir / "esteira_posicao.png"
    fig.savefig(p)
    figs.append((p, "Altura do profundor em relação ao centro da esteira da asa e perda de pressão "
                    "dinâmica estimada (Silverstein e Katzoff)."))

    ref = res.reference_point()
    fig = Figure(figsize=(11, 3.6), dpi=130, layout="constrained")
    a1, a2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.4]})
    if ref is not None and ref.epsilon_strips.size:
        order = np.argsort(ref.y_strips)
        a1.plot(ref.y_strips[order], ref.epsilon_strips[order], color=C[0], marker="o", ms=3)
        a1.axhline(ref.epsilon, color=C[1], ls="--", label=f"média {ref.epsilon:.2f}°")
        a1.set_xlabel("y [m]")
        a1.set_ylabel("ε [°]")
        a1.set_title(f"Downwash ao longo do profundor (α = {ref.alpha:.1f}°)", fontsize=10)
        a1.legend(fontsize=7)
    # Vista lateral: asa, profundor e esteira em três ângulos.
    wing, tail = aircraft.wing, aircraft.horizontal_tail
    for surf, col in ((wing, C[0]), (tail, C[2])):
        r = surf.sections[0]
        x0 = surf.position[0] + r.offset
        a2.plot([x0, x0 + r.chord], [surf.position[2]] * 2, color=col, lw=4, solid_capstyle="butt")
    x_te, z_te, _ = _wing_te(aircraft)
    x_t, _ = _tail_reference(tail)
    sel = [res.points[0], ref or res.points[len(res.points) // 2], res.points[-1]]
    for k, pnt in enumerate(sel):
        xs = np.linspace(x_te, x_t + 0.3 * (x_t - x_te), 30)
        zc = z_te + (xs - x_te) * math.tan(math.radians(pnt.alpha - pnt.epsilon))
        h = np.array([viscous_wake(res.wing_cd0, x - x_te, wing.mean_aerodynamic_chord)[0] for x in xs])
        col = (C[3], C[4], C[5])[k]
        a2.plot(xs, zc, color=col, lw=1.2, label=f"esteira a {pnt.alpha:.0f}°")
        a2.fill_between(xs, zc - h, zc + h, color=col, alpha=0.15)
    a2.set_aspect("equal", adjustable="datalim")
    a2.set_xlabel("x [m] (eixos do avião)")
    a2.set_ylabel("z [m]")
    a2.set_title("Vista lateral: asa, profundor e esteira", fontsize=10)
    a2.legend(fontsize=7)
    p = out_dir / "esteira_vista.png"
    fig.savefig(p)
    figs.append((p, "Distribuição do downwash na envergadura do profundor e vista lateral da esteira."))

    if res.positions:
        dzs, arms = res.position_dz, res.position_arms
        grid = {(c.dz, c.arm_factor): c for c in res.positions}
        fig = Figure(figsize=(11, 3.6), dpi=130, layout="constrained")
        axes = fig.subplots(1, 3)
        cols = [C[0], C[1], C[2], C[3], C[4]]
        for ax, key, label in ((axes[0], "depsilon", "dε/dα"), (axes[1], "static_margin", "margem estática"),
                               (axes[2], "clearance", "folga até a esteira [mm]")):
            for k, arm in enumerate(arms):
                ys = [getattr(grid[(dz, arm)], key) * (1000 if key == "clearance" else 1)
                      if (dz, arm) in grid else np.nan for dz in dzs]
                ax.plot(np.array(dzs) * 1000, ys, color=cols[k % len(cols)], marker="o", ms=3,
                        label=f"braço ×{arm:g}")
            ax.axvline(0, color="#999999", ls=":")
            ax.set_xlabel("deslocamento vertical do profundor [mm]")
            ax.set_title(label, fontsize=10)
        axes[0].legend(fontsize=7)
        p = out_dir / "esteira_estudo_posicao.png"
        fig.savefig(p)
        figs.append((p, "Estudo de posição do profundor (VLM linear, α de 0 a 4°): gradiente de downwash, "
                        "margem estática e folga até a esteira no α de referência. Linha pontilhada: "
                        "posição atual."))
    return figs


def report_section(report, res: TailWakeResult, aircraft: Aircraft, plots_dir: Path, number: str = "") -> None:
    """Acrescenta a seção ao :class:`~iolayer.report.ReportBuilder`."""
    report.heading(f"{number} Esteira da asa no profundor".strip())
    report.paragraph(
        "O VLM resolve asa e profundor juntos; aqui o efeito da asa sobre o profundor é separado: "
        "downwash médio (só a velocidade induzida pela asa, ponderada pela área do profundor), "
        "gradiente dε/dα, ângulo efetivo do profundor, eficiência instalada (CLα do profundor atrás da "
        "asa dividido pelo dele isolado, que no escoamento potencial é 1 − dε/dα), posição da esteira "
        "e a perda de pressão dinâmica que a esteira viscosa causa quando passa pelo profundor "
        "(Silverstein e Katzoff, NACA TR 648).")
    report.key_values({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.summary().items()})
    for path, caption in figures(res, aircraft, plots_dir):
        report.image(path, caption)
    report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in res.rows()])
    if res.positions:
        report.heading("Estudo de posição do profundor", 3)
        report.paragraph("Cada linha move o profundor (e o braço da deriva junto) e resolve o VLM linear em "
                         "α = 0 e 4°. Margem estática positiva = estável; a folga é medida no α de referência.")
        report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.to_row().items()}
                      for c in res.positions])
    for w in res.warnings:
        report.note(w, "warning")
    report.paragraph("Limites: esteira reta (sem enrolamento nem afundamento), válida em ângulos moderados; "
                     "a perda de pressão dinâmica é uma correlação de esteira bidimensional.")


def save_report(res: TailWakeResult, aircraft: Aircraft, out_dir: Path) -> Dict[str, Optional[Path]]:
    """Relatório próprio (HTML + PDF) da análise."""
    from iolayer.report import ReportBuilder

    out_dir = Path(out_dir)
    rb = ReportBuilder(f"Esteira × profundor: {aircraft.name}",
                       f"VLM · i_h = {res.incidence:+.1f}° · CG em x = {aircraft.cg_x:.3f} m",
                       footer="Gerado pelo FoilGuard Studio (Aeronave 3D, VLM).")
    report_section(rb, res, aircraft, out_dir / "figuras")
    html = rb.save(out_dir / f"esteira_profundor_{_safe(aircraft.name)}.html")
    pdf = rb.save_pdf(out_dir / f"esteira_profundor_{_safe(aircraft.name)}.pdf")
    return {"html": html, "pdf": pdf}


def _safe(name: str) -> str:
    import re

    return re.sub(r"[^\w.-]+", "_", str(name)).strip("_") or "aeronave"

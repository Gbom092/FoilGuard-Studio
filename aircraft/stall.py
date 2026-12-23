r"""Progressão do estol na envergadura pelo método da seção crítica.

**Método clássico (linear).** Com o VLM linear, o ``cl`` de cada faixa é uma
reta em α: :math:`c_l(y,\alpha) = c_{l0}(y) + k(y)\,\alpha` (carga básica,
da torção e da curvatura, mais a carga adicional, proporcional a α). A curva
:math:`c_{l,max}(y)` vem da polar do XFOIL de cada seção no Reynolds local. A
seção crítica é a primeira em que :math:`c_l(y)` toca :math:`c_{l,max}(y)`; o
ângulo em que isso acontece é o início do estol e o CL da asa nesse ângulo é
o :math:`C_{L,max}` pelo método da seção crítica. Cada faixa tem o próprio
ângulo de estol :math:`\alpha_s(y) = (c_{l,max} - c_{l0})/k`, e a ordem
desses ângulos é a ordem em que o estol se espalha.

**Progressão (não linear).** O método clássico supõe que a carga não muda
quando uma seção estola, o que deixa de valer logo depois do início. Para ver
o estol se espalhar de verdade usa-se o acoplamento não linear do módulo 5
(correção de ângulo de van Dam): cada faixa só segue a polar viscosa até o
próprio :math:`c_{l,max}` e passa a estolar, a carga se redistribui e as
vizinhas são as próximas. Uma faixa está estolada quando o ângulo efetivo
dela passa do ângulo do :math:`c_{l,max}` da seção.

**Washout.** Um estudo rápido (VLM linear) aplica torção linear na asa, nula
na raiz e Δθ na ponta, e mostra como o início do estol migra para dentro e
quanto se perde de :math:`C_{L,max}`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_HTAIL, SURFACE_WING, Aircraft
from core.logging_setup import get_logger

logger = get_logger(__name__)

ROOT_LIMIT = 0.4
TIP_LIMIT = 0.7


def region_label(relative: float) -> str:
    if not math.isfinite(relative):
        return "indefinida"
    if relative < ROOT_LIMIT:
        return "raiz"
    if relative <= TIP_LIMIT:
        return "meio da semiasa"
    return "ponta"


@dataclass
class StripStall:
    """Uma faixa da metade direita."""

    surface: str
    y: float
    y_rel: float
    chord: float
    reynolds: float
    cl0: float                  # cl linear a α = 0
    cl_slope: float             # dcl/dα linear [1/grau]
    cl_max: float               # já multiplicado pelo fator
    alpha_stall_linear: float   # [graus]
    alpha_stall_nonlinear: float = float("nan")
    in_aileron: bool = False
    polygon: Optional[np.ndarray] = None   # contorno em planta (x, y)

    def to_row(self) -> Dict[str, object]:
        return {"superficie": self.surface, "y_m": self.y, "y_rel": self.y_rel, "corda_m": self.chord,
                "Re": self.reynolds, "cl0": self.cl0, "dcl_dalpha_1/grau": self.cl_slope, "clmax": self.cl_max,
                "alpha_estol_linear_deg": self.alpha_stall_linear,
                "alpha_estol_nao_linear_deg": self.alpha_stall_nonlinear, "no_aileron": self.in_aileron}


@dataclass
class WashoutCase:
    twist_tip: float
    alpha_onset: float
    cl_max: float
    onset_rel: float
    aileron_margin: float

    def to_row(self) -> Dict[str, object]:
        return {"torcao_ponta_deg": self.twist_tip, "alpha_inicio_deg": self.alpha_onset, "CLmax": self.cl_max,
                "inicio_y_rel": self.onset_rel, "margem_aileron_deg": self.aileron_margin}


@dataclass
class StallResult:
    """Resultado da análise de progressão do estol."""

    aircraft_name: str
    velocity: float
    clmax_factor: float
    strips: List[StripStall] = field(default_factory=list)
    # Linear (seção crítica).
    cl0: float = float("nan")
    cl_alpha: float = float("nan")          # [1/grau]
    alpha_onset: float = float("nan")
    cl_max_linear: float = float("nan")
    onset_y: float = float("nan")
    onset_rel: float = float("nan")
    onset_surface: str = ""
    aileron_span: List[Tuple[float, float]] = field(default_factory=list)   # (y_rel ini, fim)
    alpha_aileron_linear: float = float("nan")
    # Não linear.
    alphas: np.ndarray = field(default_factory=lambda: np.empty(0))
    cl_nonlinear: np.ndarray = field(default_factory=lambda: np.empty(0))
    cl_linear_curve: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_cl: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))      # (α, faixa)
    strip_ratio: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))   # cl/clmax
    strip_stalled: np.ndarray = field(default_factory=lambda: np.empty((0, 0), bool))
    stalled_fraction: np.ndarray = field(default_factory=lambda: np.empty(0))   # área estolada / área
    cl_max_nonlinear: float = float("nan")
    alpha_cl_max_nonlinear: float = float("nan")
    alpha_onset_nonlinear: float = float("nan")
    alpha_aileron_nonlinear: float = float("nan")
    peak_found: bool = False
    cl_max_criterion: str = ""
    washout: List[WashoutCase] = field(default_factory=list)
    washout_recommended: float = float("nan")
    warnings: List[str] = field(default_factory=list)

    # -- conveniências ---------------------------------------------------- #
    @property
    def aileron_margin_linear(self) -> float:
        return self.alpha_aileron_linear - self.alpha_onset

    @property
    def aileron_margin_nonlinear(self) -> float:
        return self.alpha_aileron_nonlinear - self.alpha_onset_nonlinear

    def stall_order(self) -> List[StripStall]:
        """Faixas na ordem em que estolam (não linear quando houver)."""
        key = (lambda s: s.alpha_stall_nonlinear if math.isfinite(s.alpha_stall_nonlinear) else 1e9)
        if not any(math.isfinite(s.alpha_stall_nonlinear) for s in self.strips):
            key = (lambda s: s.alpha_stall_linear)
        return sorted(self.strips, key=key)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "velocidade (Reynolds) [m/s]": self.velocity,
            "fator sobre o clmax 2D": self.clmax_factor,
            "início do estol, seção crítica [°]": self.alpha_onset,
            "CLmax pela seção crítica": self.cl_max_linear,
            "onde começa (|y|/(b/2))": self.onset_rel,
            "região": region_label(self.onset_rel),
        }
        if self.onset_surface and self.onset_surface != "asa":
            out["superfície onde começa"] = self.onset_surface
        if self.aileron_span:
            out["aileron estola em (linear) [°]"] = self.alpha_aileron_linear
            out["margem do aileron (linear) [°]"] = self.aileron_margin_linear
        if self.alphas.size:
            out["início do estol, não linear [°]"] = self.alpha_onset_nonlinear
            out["CLmax não linear"] = self.cl_max_nonlinear if self.peak_found else "acima da varredura"
            out["α do CLmax não linear [°]"] = self.alpha_cl_max_nonlinear if self.peak_found else "—"
            if self.peak_found:
                out["critério do CLmax não linear"] = self.cl_max_criterion
            if self.peak_found:
                k = int(np.argmin(abs(self.alphas - self.alpha_cl_max_nonlinear)))
                out["envergadura estolada no CLmax [%]"] = 100 * float(self.stalled_fraction[k])
            if self.aileron_span:
                out["aileron estola em (não linear) [°]"] = self.alpha_aileron_nonlinear
                out["margem do aileron (não linear) [°]"] = self.aileron_margin_nonlinear
        if math.isfinite(self.washout_recommended):
            out["washout sugerido na ponta [°]"] = self.washout_recommended
        return out


# --------------------------------------------------------------------------- #
# Cálculo
# --------------------------------------------------------------------------- #


def _aileron_ranges(aircraft: Aircraft) -> List[Tuple[float, float]]:
    """Trechos de aileron da asa em ``|y|/(b/2)``."""
    wing = aircraft.wing
    tip = wing.position[1] + wing.sections[-1].y
    out = []
    for c in wing.controls:
        if c.antisymmetric:
            out.append(((wing.position[1] + c.y_start) / tip, (wing.position[1] + c.y_end) / tip))
    return out


def _strip_polygons(aircraft: Aircraft, mesh, indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Contorno em planta (x, y) de cada faixa, pelos pontos do bordo de fuga."""
    polys = {}
    for i in indices:
        panels = np.where(mesh.strip == i)[0]
        last = panels[-1]
        surface = aircraft.surfaces[int(mesh.strip_surface[i])]
        pts = []
        for p in (mesh.trail_a[last], mesh.trail_b[last]):
            y_local = abs(p[1]) - surface.position[1]
            chord = surface.interpolate(y_local)[0]
            pts.append((p[0] - chord, p[1], p[0]))
        (le_a, ya, te_a), (le_b, yb, te_b) = pts
        polys[i] = np.array([[le_a, ya], [le_b, yb], [te_b, yb], [te_a, ya]])
    return polys


class StallAnalyzer:
    """Monta e roda a análise.

    Args:
        aircraft: Aeronave (a da subaba Geometria).
        bank: Polares de seção; sem elas não há ``clmax`` por faixa.
        settings: :class:`~core.config.Analysis3DConfig`.
        cfg: :class:`~core.config.StallConfig`.
        parasite_cd: Arrasto parasita (não muda o estol; só a polar).
        airfoils: Perfis carregados (correção de curvatura do VLM).
    """

    def __init__(self, aircraft: Aircraft, bank, settings, cfg, parasite_cd: float = 0.0,
                 airfoils=None) -> None:
        if bank is None:
            raise ValueError("A análise de estol precisa das polares do XFOIL (clmax de cada seção).")
        self.aircraft = aircraft
        self.bank = bank
        self.cfg = cfg
        self.parasite = parasite_cd
        self.airfoils = airfoils
        base = copy.deepcopy(settings)
        if not getattr(cfg, "trimmed", True):
            base.trim_control = ""
        base.viscous = True
        if cfg.velocity_ms > 0:
            base.velocity_ms = cfg.velocity_ms
        self.linear_settings = copy.deepcopy(base)
        self.linear_settings.nonlinear_lift = False
        self.nonlinear_settings = copy.deepcopy(base)
        self.nonlinear_settings.nonlinear_lift = True
        self.ground = cfg.ground_height_m if cfg.ground_effect and cfg.ground_height_m > 0 else None
        kinds = [SURFACE_WING] + ([SURFACE_HTAIL] if cfg.include_tail else [])
        self.surface_ids = [i for i, s in enumerate(aircraft.surfaces) if s.kind in kinds]

    def _analyzer(self, plane: Aircraft, nonlinear: bool):
        from aircraft.analysis import AircraftAnalyzer

        settings = self.nonlinear_settings if nonlinear else self.linear_settings
        return AircraftAnalyzer(plane, self.bank, settings,
                                parasite_cd=self.parasite, ground_height=self.ground, airfoils=self.airfoils,
                                trim_control=getattr(settings, "trim_control", "") or "")

    def _selected(self, analyzer) -> List[int]:
        mesh = analyzer.mesh
        return [i for i in range(mesh.n_strips)
                if int(mesh.strip_surface[i]) in self.surface_ids and mesh.strip_y[i] >= -1e-9
                and not mesh.strip_vertical[i]]

    def _linear(self, plane: Aircraft) -> Tuple[object, List[int], object, object]:
        lin = self._analyzer(plane, nonlinear=False)
        p0, p1 = lin.evaluate(0.0), lin.evaluate(LINEAR_ALPHA)
        return lin, self._selected(lin), p0, p1

    def _onset(self, plane: Aircraft):
        """α e CL do início, posição relativa, faixa crítica, (cl0, k, clmax, αs) por faixa,
        o analisador linear e os pontos a 0 e 6°."""
        lin, sel, p0, p1 = self._linear(plane)
        half = plane.reference_span / 2

        def scan(ref):
            data, best = {}, (float("inf"), -1)
            for i in sel:
                s0, s1 = p0.strips[i], p1.strips[i]
                k = (s1.cl - s0.cl) / LINEAR_ALPHA
                cmax = ref.strips[i].cl_max * self.cfg.clmax_factor
                a = (cmax - s0.cl) / k if k > 1e-6 and math.isfinite(cmax) else float("inf")
                data[i] = (s0.cl, k, cmax, a)
                if a < best[0]:
                    best = (a, i)
            return data, best

        data, best = scan(p0)
        if getattr(lin, "trim_control", "") and math.isfinite(best[0]):
            # Trimada, a deflexão do comando muda com α e, com as polares do
            # perfil defletido, o clmax também: refaz com o clmax no ângulo
            # estimado do início (duas passadas bastam).
            for _ in range(2):
                ref = lin.evaluate(float(best[0]))
                data, best = scan(ref)
                if not math.isfinite(best[0]):
                    break
        cl_alpha = (p1.cl - p0.cl) / LINEAR_ALPHA
        a_on, crit = best
        if crit < 0 or not math.isfinite(a_on):
            missing = sorted({plane.surfaces[int(p0.strips[i].surface)].name for i in sel
                              if not math.isfinite(p0.strips[i].cl_max)})
            raise ValueError(
                "Nenhuma faixa tem clmax nas polares 2D, então não há início de estol para achar. "
                + (f"Superfícies sem clmax: {', '.join(missing)}. " if missing else "")
                + "Causas comuns: a polar do XFOIL falhou nesse Reynolds (veja as falhas no log da análise da "
                "aeronave) ou a varredura 2D termina antes do estol: aumente o α final em Início › Parâmetros "
                "do projeto e rode de novo.")
        rel = abs(lin.mesh.strip_y[crit]) / half if crit >= 0 else float("nan")
        return a_on, p0.cl + cl_alpha * a_on, rel, crit, data, lin, (p0, p1)

    def run(self, progress: Callable[[int, int, str], None] = lambda *_a: None,
            cancelled: Callable[[], bool] = lambda: False) -> StallResult:
        cfg = self.cfg
        plane = self.aircraft
        res = StallResult(aircraft_name=plane.name, velocity=self.linear_settings.velocity_ms,
                          clmax_factor=cfg.clmax_factor)
        n_wash = int(round(abs(cfg.washout_max_deg) / max(cfg.washout_step_deg, 1e-6))) + 1 if cfg.washout_study else 0

        # 1. Seção crítica (linear).
        a_on, cl_on, rel, crit, data, lin, (p0, p1) = self._onset(plane)
        mesh = lin.mesh
        half = plane.reference_span / 2
        res.cl0, res.cl_alpha = p0.cl, (p1.cl - p0.cl) / LINEAR_ALPHA
        res.alpha_onset, res.cl_max_linear, res.onset_rel = float(a_on), float(cl_on), float(rel)
        res.onset_y = float(mesh.strip_y[crit])
        res.onset_surface = "asa" if plane.surfaces[int(mesh.strip_surface[crit])].kind == SURFACE_WING else \
            plane.surfaces[int(mesh.strip_surface[crit])].name
        res.aileron_span = _aileron_ranges(plane)
        sel = sorted(data, key=lambda i: (int(mesh.strip_surface[i]), mesh.strip_y[i]))
        polys = _strip_polygons(plane, mesh, sel)
        for i in sel:
            cl0, k, cmax, a = data[i]
            surf = plane.surfaces[int(mesh.strip_surface[i])]
            y_rel = abs(mesh.strip_y[i]) / half
            in_ail = surf.kind == SURFACE_WING and any(lo <= y_rel <= hi for lo, hi in res.aileron_span)
            res.strips.append(StripStall(
                surface=surf.name, y=float(mesh.strip_y[i]), y_rel=float(y_rel), chord=float(mesh.strip_chord[i]),
                reynolds=float(p0.strips[i].reynolds), cl0=float(cl0), cl_slope=float(k), cl_max=float(cmax),
                alpha_stall_linear=float(a), in_aileron=in_ail, polygon=polys[i]))
        ail = [s.alpha_stall_linear for s in res.strips if s.in_aileron]
        res.alpha_aileron_linear = float(min(ail)) if ail else float("nan")
        progress(1, 1, "seção crítica")

        # 2. Progressão não linear.
        if cfg.nonlinear and not cancelled():
            nl = self._analyzer(plane, nonlinear=True)
            top = a_on + cfg.sweep_beyond_deg
            # Proteção: um início de estol absurdo (faixa com cl quase sem
            # variar com α) não pode virar uma varredura de milhares de ângulos.
            if top > cfg.sweep_start_deg + 45.0:
                logger.warning("Início de estol linear em %.1f° (fora do usual); varredura limitada a %.0f°.",
                               a_on, cfg.sweep_start_deg + 45.0)
                top = cfg.sweep_start_deg + 45.0
            alphas = np.arange(cfg.sweep_start_deg, top + 1e-9, max(cfg.sweep_step_deg, 0.05))
            cls, rows_cl, rows_ratio, rows_stall = [], [], [], []
            areas = np.array([mesh.strip_area[i] for i in sel])
            total = len(alphas) + n_wash
            for k, a in enumerate(alphas):
                if cancelled():
                    break
                try:
                    pt = nl.evaluate(float(a))
                except Exception as exc:  # noqa: BLE001 - solução que não converge encerra a varredura
                    res.warnings.append(f"Não linear parou em {a:.1f}°: {exc}")
                    break
                cls.append(pt.cl)
                cl_row = np.array([pt.strips[i].cl for i in sel])
                cmax_row = np.array([pt.strips[i].cl_max * cfg.clmax_factor for i in sel])
                rows_cl.append(cl_row)
                rows_ratio.append(cl_row / np.where(cmax_row > 0, cmax_row, np.nan))
                # Margem não linear vem em ângulo (negativa = passou do αclmax).
                # Com fator < 1, a faixa também conta como estolada ao passar do
                # clmax reduzido.
                margin = np.array([pt.strips[i].margin for i in sel])
                rows_stall.append((margin < 0) | (cl_row >= cmax_row - 1e-9))
                progress(k + 1, total, f"α = {a:.1f}°")
            n = len(cls)
            res.alphas = alphas[:n]
            res.cl_nonlinear = np.array(cls)
            res.cl_linear_curve = res.cl0 + res.cl_alpha * res.alphas
            res.strip_cl = np.array(rows_cl).reshape(n, len(sel))
            res.strip_ratio = np.array(rows_ratio).reshape(n, len(sel))
            # Depois do pico o problema não linear admite mais de uma solução
            # (células de estol) e uma faixa pode "desestolar" de um ângulo
            # para o seguinte. Para o avanço do estol vale o primeiro ângulo em
            # que ela estolou: daí em diante conta como estolada.
            res.strip_stalled = np.logical_or.accumulate(
                np.array(rows_stall, bool).reshape(n, len(sel)), axis=0)
            wing_cols = np.array([plane.surfaces[int(mesh.strip_surface[i])].kind == SURFACE_WING for i in sel])
            w_area = areas * wing_cols
            res.stalled_fraction = (res.strip_stalled * w_area).sum(axis=1) / max(w_area.sum(), 1e-12)
            for j, strip in enumerate(res.strips):
                hit = np.where(res.strip_stalled[:, j])[0]
                strip.alpha_stall_nonlinear = float(res.alphas[hit[0]]) if hit.size else float("nan")
            first = np.where(res.strip_stalled.any(axis=1))[0]
            res.alpha_onset_nonlinear = float(res.alphas[first[0]]) if first.size else float("nan")
            ail_nl = [s.alpha_stall_nonlinear for s in res.strips if s.in_aileron]
            res.alpha_aileron_nonlinear = float(np.nanmin(ail_nl)) if ail_nl and np.isfinite(ail_nl).any() \
                else float("nan")
            if n:
                k = int(np.argmax(res.cl_nonlinear))
                if k < n - 1:
                    res.peak_found, res.cl_max_criterion = True, "pico"
                elif n >= 3:
                    # Sem pico (a polar da seção termina num patamar): CLmax
                    # onde a curva achata, inclinação < 10 % da linear.
                    slope = np.gradient(res.cl_nonlinear, res.alphas)
                    flat = np.where((slope < 0.1 * res.cl_alpha) & (res.alphas > res.alpha_onset))[0]
                    if flat.size:
                        k = int(flat[0])
                        res.peak_found, res.cl_max_criterion = True, "patamar (dCL/dα < 10 % da linear)"
                res.cl_max_nonlinear = float(res.cl_nonlinear[k])
                res.alpha_cl_max_nonlinear = float(res.alphas[k])

        # 3. Estudo de washout (linear).
        if cfg.washout_study and not cancelled():
            for k in range(n_wash):
                d = -k * abs(cfg.washout_step_deg)
                if abs(d) > abs(cfg.washout_max_deg) + 1e-9:
                    break
                twisted = copy.deepcopy(plane)
                wing = twisted.wing
                tip = wing.sections[-1].y
                for sec in wing.sections:
                    sec.twist += d * (sec.y / tip if tip > 0 else 0.0)
                try:
                    a_w, cl_w, rel_w, _crit, data_w, lin_w, _p = self._onset(twisted)
                    ail_w = [data_w[i][3] for i in data_w
                             if twisted.surfaces[int(lin_w.mesh.strip_surface[i])].kind == SURFACE_WING
                             and any(lo <= abs(lin_w.mesh.strip_y[i]) / half <= hi for lo, hi in res.aileron_span)]
                    margin = (min(ail_w) - a_w) if ail_w else float("nan")
                    res.washout.append(WashoutCase(d, float(a_w), float(cl_w), float(rel_w), float(margin)))
                except Exception as exc:  # noqa: BLE001
                    res.warnings.append(f"Washout {d:.1f}°: {exc}")
                progress(len(res.alphas) + k + 1, len(res.alphas) + n_wash, f"washout {d:.1f}°")
            res.washout_recommended = _recommend(res, cfg)
        _warnings(res, cfg)
        return res


#: Segundo ângulo da reta linear [graus].
LINEAR_ALPHA = 6.0


def _recommend(res: StallResult, cfg) -> float:
    """Menor washout que tira o início do estol da região do aileron.

    Com aileron: margem do aileron ≥ ``target_aileron_margin_deg``. Sem
    aileron: início do estol na metade interna da semiasa.
    """
    for case in res.washout:
        ok = (case.aileron_margin >= cfg.target_aileron_margin_deg if res.aileron_span
              else case.onset_rel <= 0.5)
        if ok:
            return case.twist_tip
    return float("nan")


def _warnings(res: StallResult, cfg) -> None:
    if res.onset_rel > TIP_LIMIT:
        res.warnings.append(
            f"O estol começa na ponta ({res.onset_rel:.0%} da semienvergadura): tendência de queda de asa, "
            "com o aileron dentro da região estolada. Washout, menos afilamento ou um perfil de ponta com "
            "clmax maior empurram o início para dentro.")
    if res.aileron_span and math.isfinite(res.aileron_margin_linear) and \
            res.aileron_margin_linear < cfg.target_aileron_margin_deg:
        res.warnings.append(
            f"O trecho do aileron estola só {res.aileron_margin_linear:.1f}° depois do início "
            f"(meta: {cfg.target_aileron_margin_deg:.1f}°): pouca autoridade de rolamento no estol.")
    if res.alphas.size and not res.peak_found:
        res.warnings.append("A varredura não linear terminou antes do CLmax da asa; aumente 'graus além do "
                            "início'.")
    elif res.cl_max_criterion.startswith("patamar"):
        res.warnings.append("A curva CL(α) não linear não tem pico: o CLmax não linear foi tomado onde ela "
                            "achata. Com pós-estol 'patamar' a seção não perde sustentação depois do "
                            "clmax; use 'viterna' (Polar e estabilidade) para ver a queda.")
    if res.onset_surface and res.onset_surface != "asa":
        res.warnings.append(f"A primeira superfície a estolar é '{res.onset_surface}', não a asa.")
    if res.washout and not math.isfinite(res.washout_recommended):
        res.warnings.append("Nenhum washout da faixa estudada atingiu a meta; aumente a torção máxima ou mude "
                            "afilamento/perfis da ponta.")


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #

STALL_CMAP = "viridis"


def _wing_strips(res: StallResult) -> List[Tuple[int, StripStall]]:
    names = {s.surface for s in res.strips}
    wing_name = res.strips[0].surface if res.strips else ""
    return [(j, s) for j, s in enumerate(res.strips) if s.surface == wing_name] if names else []


def _shade_ailerons(ax, res: StallResult, vertical: bool = True) -> None:
    for k, (lo, hi) in enumerate(res.aileron_span):
        if vertical:
            ax.axvspan(lo, hi, color="#E69F00", alpha=0.15, lw=0, label="aileron" if k == 0 else None)


def classic_figure(res: StallResult):
    """cl(y) em vários CL contra clmax(y): o método da seção crítica."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4.2), dpi=120, layout="constrained")
    ax = fig.subplots()
    ws = _wing_strips(res)
    y = np.array([s.y_rel for _j, s in ws])
    cmax = np.array([s.cl_max for _j, s in ws])
    ax.plot(y, cmax, color="#D55E00", lw=2.2, label="clmax(y) da seção (XFOIL, Re local)")
    colors = ["#56B4E9", "#009E73", "#0072B2", "#000000"]
    for frac, col in zip((0.25, 0.5, 0.75, 1.0), colors):
        cl_target = frac * res.cl_max_linear
        a = (cl_target - res.cl0) / res.cl_alpha if res.cl_alpha else float("nan")
        cl = np.array([s.cl0 + s.cl_slope * a for _j, s in ws])
        ax.plot(y, cl, color=col, lw=1.8 if frac == 1.0 else 1.2,
                label=f"cl(y) com CL = {cl_target:.2f} (α = {a:.1f}°)")
    ax.plot([res.onset_rel], [np.interp(res.onset_rel, y, cmax)], "o", ms=10, mfc="none", mec="#D55E00", mew=2,
            label=f"seção crítica: |y|/(b/2) = {res.onset_rel:.2f}")
    _shade_ailerons(ax, res)
    ax.set_xlabel("|y| / (b/2)")
    ax.set_ylabel("cl local")
    ax.set_xlim(0, 1)
    ax.set_title(f"Método da seção crítica: CLmax = {res.cl_max_linear:.3f} a α = {res.alpha_onset:.1f}°",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    return fig


def map_figure(res: StallResult):
    """Ângulo de estol de cada faixa e mapa cl/clmax (y, α)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.2), dpi=120, layout="constrained")
    a1, a2 = fig.subplots(1, 2)
    ws = _wing_strips(res)
    y = np.array([s.y_rel for _j, s in ws])
    a1.plot(y, [s.alpha_stall_linear for _j, s in ws], color="#0072B2", marker="o", ms=3,
            label="linear (seção crítica)")
    if res.alphas.size:
        a1.plot(y, [s.alpha_stall_nonlinear for _j, s in ws], color="#D55E00", marker="s", ms=3,
                label="não linear (com redistribuição)")
    a1.axhline(res.alpha_onset, color="#0072B2", ls=":", lw=1)
    _shade_ailerons(a1, res)
    a1.set_xlabel("|y| / (b/2)")
    a1.set_ylabel("α em que a faixa estola [°]")
    a1.set_title("Ordem do estol na envergadura (mais baixo = estola antes)", fontsize=10)
    a1.set_xlim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=7)
    if res.alphas.size:
        cols = [j for j, _s in ws]
        ratio = res.strip_ratio[:, cols]
        mesh = a2.pcolormesh(y, res.alphas, ratio, cmap=STALL_CMAP, shading="nearest", vmin=0.0, vmax=1.0)
        a2.contour(y, res.alphas, res.strip_stalled[:, cols].astype(float), levels=[0.5], colors="#D55E00",
                   linewidths=1.8)
        fig.colorbar(mesh, ax=a2, label="cl / clmax")
        for lo, hi in res.aileron_span:
            a2.axvline(lo, color="#E69F00", ls="--", lw=1)
            a2.axvline(hi, color="#E69F00", ls="--", lw=1)
        a2.set_xlabel("|y| / (b/2)")
        a2.set_ylabel("α [°]")
        a2.grid(False)                      # a grade do tema riscaria o mapa
        a2.set_title("cl/clmax (não linear); linha laranja: fronteira estolada", fontsize=10)
    else:
        a2.axis("off")
    return fig


def lift_figure(res: StallResult):
    """CL(α) linear e não linear e fração estolada da asa."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.8), dpi=120, layout="constrained")
    ax = fig.subplots()
    if res.alphas.size:
        ax.plot(res.alphas, res.cl_linear_curve, color="#999999", ls="--", label="CL linear")
        ax.plot(res.alphas, res.cl_nonlinear, color="#0072B2", marker="o", ms=3, label="CL não linear")
    ax.plot([res.alpha_onset], [res.cl_max_linear], "D", color="#D55E00", ms=8,
            label=f"seção crítica (CLmax {res.cl_max_linear:.3f})")
    if res.peak_found:
        ax.plot([res.alpha_cl_max_nonlinear], [res.cl_max_nonlinear], "*", color="#009E73", ms=13,
                label=f"CLmax não linear {res.cl_max_nonlinear:.3f} ({res.cl_max_criterion})")
    ax.set_xlabel("α [°]")
    ax.set_ylabel("CL")
    ax.grid(alpha=0.3)
    if res.alphas.size:
        tw = ax.twinx()
        tw.fill_between(res.alphas, 0, 100 * res.stalled_fraction, color="#E69F00", alpha=0.25, lw=0)
        tw.plot(res.alphas, 100 * res.stalled_fraction, color="#E69F00", lw=1.2, label="área estolada da asa")
        tw.set_ylabel("área estolada da asa [%]", color="#B07000")
        tw.set_ylim(0, 100)
        tw.grid(False)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Sustentação e avanço do estol", fontsize=10)
    return fig


def planform_figure(res: StallResult):
    """Planta colorida pelo α em que cada faixa estola."""
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4.0), dpi=120, layout="constrained")
    ax = fig.subplots()
    # Com a progressão não linear, só ela colore a planta: uma faixa que não
    # estola na varredura fica cinza, e não com o α da seção crítica (misturar
    # os dois métodos punha faixas que não estolam como se estolassem antes).
    nonlinear = any(math.isfinite(s.alpha_stall_nonlinear) for s in res.strips)
    values = [s.alpha_stall_nonlinear if nonlinear else s.alpha_stall_linear for s in res.strips]
    polys = []
    for s in res.strips:
        p = s.polygon
        polys.append(np.column_stack([p[:, 1], p[:, 0]]))
        polys.append(np.column_stack([-p[:, 1], p[:, 0]]))
    vals = np.repeat(values, 2)
    finite = np.isfinite(vals)
    coll = PolyCollection([p for p, f in zip(polys, finite) if f], array=vals[finite], cmap=STALL_CMAP,
                          edgecolors="#333333", linewidths=0.3)
    ax.add_collection(coll)
    nan_polys = [p for p, f in zip(polys, finite) if not f]
    if nan_polys:
        ax.add_collection(PolyCollection(nan_polys, facecolor="#DDDDDD", edgecolors="#333333", linewidths=0.3))
    fig.colorbar(coll, ax=ax, label="α em que a faixa estola [°]", orientation="horizontal", shrink=0.6,
                 aspect=40, pad=0.02)
    # "1º" em cada região que estola primeiro (pode haver mais de uma célula).
    finite_vals = [v for v in values if math.isfinite(v)]
    if finite_vals:
        first = min(finite_vals)
        idx = sorted(range(len(res.strips)), key=lambda j: (res.strips[j].surface, abs(res.strips[j].y)))
        groups, current = [], []
        for j in idx:
            if math.isfinite(values[j]) and values[j] <= first + 1e-6:
                current.append(j)
            elif current:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        half = max(abs(s.y) for s in res.strips) or 1.0
        for g in groups:
            c = np.mean([res.strips[j].polygon.mean(axis=0) for j in g], axis=0)
            signs = (1,) if abs(c[1]) < 0.05 * half else (1, -1)
            for sign in signs:
                ax.annotate("1º", (sign * c[1], c[0]), ha="center", va="center", color="white", fontsize=9,
                            weight="bold")
    ax.autoscale()
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    kind = "não linear" if nonlinear else "linear"
    ax.grid(False)
    ax.set_title(f"Ordem do estol em planta ({kind}); cinza = não estola na varredura", fontsize=10)
    return fig


def washout_figure(res: StallResult):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.6), dpi=120, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    t = [c.twist_tip for c in res.washout]
    a1.plot(t, [c.onset_rel for c in res.washout], color="#0072B2", marker="o", ms=3)
    a1.axhspan(TIP_LIMIT, 1.0, color="#D55E00", alpha=0.1, lw=0)
    a1.set_ylim(0, 1)
    a1.set_ylabel("início do estol |y|/(b/2)")
    a1.set_title("Onde o estol começa", fontsize=10)
    a2.plot(t, [c.cl_max for c in res.washout], color="#009E73", marker="o", ms=3)
    a2.set_ylabel("CLmax (seção crítica)")
    a2.set_title("CLmax", fontsize=10)
    if res.aileron_span:
        a3.plot(t, [c.aileron_margin for c in res.washout], color="#E69F00", marker="o", ms=3)
        a3.axhline(0, color="#999999", lw=0.8)
        a3.set_ylabel("margem do aileron [°]")
        a3.set_title("Aileron estola depois do início", fontsize=10)
    else:
        a3.axis("off")
    for ax in (a1, a2, a3):
        if ax.axison:
            ax.set_xlabel("torção na ponta [°] (linear, 0 na raiz)")
            ax.grid(alpha=0.3)
            if math.isfinite(res.washout_recommended):
                ax.axvline(res.washout_recommended, color="#555555", ls="--", lw=1)
    return fig


def figures(res: StallResult, out_dir: Path) -> List[Tuple[Path, str]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [
        ("estol_secao_critica.png", classic_figure, "cl(y) em CL crescente contra clmax(y): o ponto de toque é a "
         "seção crítica e define o CLmax pelo método."),
        ("estol_ordem.png", map_figure, "Ângulo em que cada faixa estola (linear e não linear) e mapa de cl/clmax."),
        ("estol_planta.png", planform_figure, "Planta colorida pela ordem do estol."),
        ("estol_sustentacao.png", lift_figure, "CL linear e não linear e área estolada da asa."),
    ]
    if res.washout:
        items.append(("estol_washout.png", washout_figure, "Estudo de washout: início do estol, CLmax e margem "
                      "do aileron contra a torção na ponta."))
    out = []
    for name, fn, caption in items:
        p = out_dir / name
        fn(res).savefig(p)
        out.append((p, caption))
    return out


def report_section(report, res: StallResult, plots_dir: Path) -> None:
    report.heading("1. Método")
    report.paragraph(
        "Método da seção crítica com a distribuição de sustentação do VLM da aeronave (Aeronave 3D) e o clmax de cada "
        "seção pela polar do XFOIL no Reynolds local. O início do estol é o ângulo em que a primeira faixa "
        "alcança o próprio clmax; o CL nesse ângulo é o CLmax pelo método. A progressão depois disso usa o "
        "acoplamento não linear (correção de ângulo de van Dam), em que cada faixa satura no clmax e a carga "
        "se redistribui. O washout é estudado com torção linear, nula na raiz.")
    report.key_values({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.summary().items()})
    for w in res.warnings:
        report.note(w, "warning")
    report.heading("2. Resultados")
    for path, caption in figures(res, plots_dir):
        report.image(path, caption)
    report.heading("Ordem do estol (primeiras faixas)", 3)
    report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.to_row().items()}
                  for s in res.stall_order()[:12]])
    if res.washout:
        report.heading("Estudo de washout", 3)
        report.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.to_row().items()}
                      for c in res.washout])
    report.paragraph(
        "Limites: o clmax 2D da seção é aplicado em 3D (o fator permite reduzi-lo); o VLM não captura a "
        "separação tridimensional na ponta nem o estol do enflechamento; o pós-estol não linear é indicativo.")

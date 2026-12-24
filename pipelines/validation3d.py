"""Validação da análise 3D contra asas ensaiadas em túnel.

Caso que vem com o programa: sete asas afiladas da série NACA 44 (alongamento
8 a 12, afilamento 2,5 e 3,5, ponta 4412), da NACA TN 1270. Cada asa é
montada com a geometria do relatório e passa pela mesma análise das outras
páginas (VLM com as polares das seções), no Reynolds do ensaio. Comparam-se
os valores **tabelados** no relatório: inclinação de CL, α de sustentação
nula, CLmax, CDmin e L/D máximo.

Limites: o ensaio é a Re de 3 a 4 milhões, bem acima do de um aeromodelo. Ele
confere o método 3D (carga na envergadura, estol e arrasto induzido); o
comportamento do perfil a Reynolds baixo é conferido em *Ensaios de túnel*.
"""

from __future__ import annotations

import copy
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from pipelines.context import PipelineCancelled, RunContext, solver_name
from pipelines.validation import BUILTIN_DIR

DATA = BUILTIN_DIR / "asas_naca_tn1270.yaml"
#: métrica → (rótulo, tolerância, relativa?)
METRICS = {"cla": ("CLα [1/°]", 0.05, True), "alpha0": ("α de CL = 0 [°]", 0.5, False),
           "clmax": ("CLmax", 0.10, False), "cdmin": ("CDmin", 0.15, True), "ldmax": ("L/D máx.", 0.10, True)}
FT2 = 0.09290304


@dataclass
class WingCase:
    name: str
    aspect_ratio: float
    taper: float                            # raiz / ponta
    span: float
    area: float
    root_t: float
    washout: float
    reynolds: float
    reference: Dict[str, float]
    source: str = ""
    link: str = ""

    @property
    def label(self) -> str:
        return (f"NACA 44{self.root_t:g}–4412 · A = {self.aspect_ratio:.0f} · afilamento "
                f"{self.taper:g} · Re {self.reynolds / 1e6:.1f} mi").replace(".", ",")

    @property
    def chords(self):
        root = 2 * self.area / (self.span * (1 + 1 / self.taper))
        return root, root / self.taper

    @property
    def mac(self) -> float:
        r, t = self.chords
        lam = t / r
        return 2 / 3 * r * (1 + lam + lam * lam) / (1 + lam)


def load_cases(path: Path = DATA) -> List[WingCase]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = []
    for w in raw["asas"]:
        ref = {k: (float(w[k]) if w.get(k) is not None else math.nan) for k in METRICS}
        out.append(WingCase(str(w["nome"]), float(w["AR"]), float(w["afilamento"]), float(raw["envergadura_m"]),
                            float(w["area_ft2"]) * FT2, float(w["t_raiz"]), float(w["washout"]),
                            float(w["reynolds"]), ref, raw["fonte"], raw["link"]))
    return out


def naca4_dat(folder: Path, m: float, p: float, t: float, n: int = 100) -> str:
    """Grava um NACA de 4 dígitos com espessura fracionária; devolve o nome."""
    name = f"NACA{m:.0f}{p:.0f}{t:g}".replace(".", "p")
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n + 1)))
    m, p, t = m / 100, p / 10, t / 100
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
    dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dy)
    up = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])[::-1]
    lo = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])[1:]
    text = name + "\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in np.vstack([up, lo]))
    (folder / f"{name}.dat").write_text(text + "\n", encoding="utf-8")
    return name


def build_wing(case: WingCase, folder: Path, stations: int = 6):
    """A asa do ensaio, sem empenagem nem fuselagem, linha de 25 % reta.

    Construção por réguas (geratrizes retas entre raiz e ponta): numa asa
    afilada a espessura e a torção **não** variam em linha reta com a
    envergadura, porque a corda pesa na interpolação. A meia semienvergadura,
    com afilamento 2,5, a torção é 29 % da da ponta, não 50 %.
    """
    from aircraft.geometry import SURFACE_WING, Aircraft, LiftingSurface, Section

    root, tip = case.chords
    secs = []
    for eta in np.linspace(0.0, 1.0, stations):
        c = root + (tip - root) * eta
        share = eta * tip / c
        t = case.root_t * (1 - share) + 12.0 * share
        secs.append(Section(float(eta * case.span / 2), float(c), float(0.25 * (root - c)),
                            float(-case.washout * share), airfoil=naca4_dat(folder, 4, 4, round(t, 2))))
    wing = LiftingSurface("asa", SURFACE_WING, secs, n_span=30, n_chord=6)
    return Aircraft(name=f"asa {case.name}", surfaces=[wing], cg_x=0.25 * root, empty_mass_kg=50.0)


def measure(polar) -> Dict[str, float]:
    """As mesmas grandezas do relatório, tiradas da polar calculada."""
    pts = sorted(polar.points, key=lambda p: p.alpha)
    al, cl, cd = (np.array([getattr(p, k) for p in pts], float) for k in ("alpha", "cl", "cd"))
    lin = (al >= -2) & (al <= 6)
    k, c0 = np.polyfit(al[lin], cl[lin], 1)
    top = int(np.argmax(cl))
    fine = np.linspace(al[0], al[min(top + 1, len(al) - 1)], 600)
    from scipy.interpolate import PchipInterpolator

    f_cl, f_cd = PchipInterpolator(al, cl), PchipInterpolator(al, cd)
    y, d = f_cl(fine), f_cd(fine)
    return {"cla": float(k), "alpha0": float(-c0 / k), "clmax": float(np.max(y)), "cdmin": float(np.min(d)),
            "ldmax": float(np.max(y / np.maximum(d, 1e-6))), "passed_peak": float(top < len(al) - 1)}


def compare(ref: Dict[str, float], calc: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    out = {}
    for k, (_l, tol, rel) in METRICS.items():
        r, c = ref.get(k, math.nan), calc.get(k, math.nan)
        if not (math.isfinite(r) and math.isfinite(c)):
            continue
        err = (c / r - 1) if rel else (c - r)
        out[k] = {"ref": r, "calc": c, "err": err, "ok": float(abs(err) <= tol)}
    return out


@dataclass
class WingValidation:
    solver: str
    cases: List[WingCase] = field(default_factory=list)
    metrics: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    polars: Dict[str, object] = field(default_factory=dict)
    clmax_mode: str = ""
    drag_mode: str = ""
    warnings: List[str] = field(default_factory=list)

    def bias(self) -> Dict[str, Dict[str, float]]:
        """Erro médio (com sinal) e absoluto médio de cada grandeza."""
        out = {}
        for k in METRICS:
            e = np.array([m[k]["err"] for m in self.metrics.values() if k in m])
            if e.size:
                out[k] = {"mean": float(e.mean()), "abs": float(np.abs(e).mean()), "n": float(e.size)}
        return out

    @staticmethod
    def _err(k: str, v: float) -> str:
        return (f"{100 * v:+.1f} %" if METRICS[k][2] else f"{v:+.2f}" + ("°" if k == "alpha0" else "")).replace(".", ",")

    def rows(self) -> List[Dict[str, object]]:
        rows = []
        for c in self.cases:
            m = self.metrics.get(c.name, {})
            row: Dict[str, object] = {"asa": c.label}
            for k, (lab, _t, _r) in METRICS.items():
                row[lab] = (f"{m[k]['calc']:.4g} / {m[k]['ref']:.4g} ({self._err(k, m[k]['err'])})"
                            + ("" if m[k]["ok"] else " ✗")) if k in m else "—"
            rows.append(row)
        return rows

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"Solver das seções": self.solver, "Asas": len(self.cases)}
        for k, b in self.bias().items():
            lab, tol, rel = METRICS[k]
            ok = sum(int(m[k]["ok"]) for m in self.metrics.values() if k in m)
            tt = f"{100 * tol:.0f} %" if rel else f"{tol:g}".replace(".", ",")
            out[f"{lab}: erro médio"] = (f"{self._err(k, b['mean'])} (absoluto {self._err(k, b['abs']).lstrip('+')}); "
                                        f"{ok} de {b['n']:.0f} dentro de ±{tt}")
        if getattr(self, "clmax_mode", ""):
            out["Correção do CLmax"] = self.clmax_mode
        if getattr(self, "drag_mode", ""):
            out["Correção do arrasto"] = self.drag_mode
        thin = [m for c in self.cases if c.root_t <= 16.5 and (m := self.metrics.get(c.name))]
        if thin and len(thin) < len(self.metrics):
            parts = [f"{METRICS[k][0]} {self._err(k, float(np.mean([m[k]['err'] for m in thin if k in m])))}"
                     for k in ("cla", "alpha0", "clmax") if any(k in m for m in thin)]
            out["Só as asas de raiz até 16 % de espessura"] = "; ".join(parts)
        b = self.bias().get("clmax")
        if b and b["mean"] > 0.05:
            out["Leitura"] = (f"o CLmax sai em média {b['mean']:.2f} acima do ensaio. Isso vem das polares 2D: ligue a "
                              "Correção do CLmax em Polar e estabilidade, ou deixe margem sobre a V de estol").replace(".", ",", 1)
        if self.cases:
            out["Fonte"] = self.cases[0].source
            out["Reynolds"] = "3 a 4 milhões, acima do de aeromodelo: confere o método 3D, não o perfil a Re baixo"
        return out


def run_validation3d(context: RunContext, cases: Optional[Sequence[WingCase]] = None, generate_report: bool = True):
    from pipelines.aircraft import run_aircraft
    from pipelines.airfoil_tools import ToolResult

    cases = list(cases if cases is not None else load_cases())
    if not cases:
        raise ValueError("Nenhuma asa escolhida.")
    rep = context.reporter
    res = WingValidation(solver_name(context), cases)
    root = context.workspace.outputs / "validacao_asas"
    root.mkdir(parents=True, exist_ok=True)
    original = context.config.performance.analysis3d
    config_mode = {"": "nenhuma", "ensaios": "calibrada com ensaios (com estas mesmas asas, então o acerto aqui não é independente)", "manual":
                   f"fator manual {context.config.analysis.clmax_factor:.2f}"}[context.config.analysis.clmax_correction]
    st = copy.deepcopy(original)
    st.alpha_min, st.alpha_max, st.alpha_step = -5.0, 27.0, 1.0
    st.viscous = st.nonlinear_lift = st.camber_correction = True
    st.trim_control = ""
    st.lateral_derivatives = st.tail_wake = st.control_analysis = st.flap_polars = False
    st.crosswind_check = False
    try:
        context.config.performance.analysis3d = st
        with tempfile.TemporaryDirectory() as tmp:
            for i, case in enumerate(cases):
                if rep.cancelled():
                    raise PipelineCancelled("cancelado")
                rep.progress(i, len(cases), case.label, "rodando")
                st.velocity_ms = case.reynolds * st.kinematic_viscosity / case.mac
                try:
                    r = run_aircraft(context, aircraft=build_wing(case, Path(tmp)), profiles_folder=tmp,
                                     compute_payload=False, generate_plots=False, generate_report=False)
                    calc = measure(r.polar)
                except PipelineCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - uma asa não derruba as outras
                    res.warnings.append(f"{case.label}: {exc}")
                    continue
                if not calc["passed_peak"]:
                    calc["clmax"] = math.nan
                    res.warnings.append(f"{case.label}: a polar não passou do pico até α = 27°; CLmax não comparado.")
                res.polars[case.name] = r.polar
                res.metrics[case.name] = compare(case.reference, calc)
    finally:
        context.config.performance.analysis3d = original
    if not res.metrics:
        raise ValueError("Nenhuma asa pôde ser calculada. " + " ".join(res.warnings))
    rep.progress(len(cases), len(cases), "", "pronto")
    res.clmax_mode = config_mode
    if context.config.analysis.drag_correction:
        res.drag_mode = "calibrada com ensaios (o CDmin destas asas entrou no ajuste; o L/D, não)"
    out = ToolResult("validação 3D", res, figures=[_figure(res, root)])
    if generate_report:
        from iolayer.report import ReportBuilder

        rb = ReportBuilder("Validação da análise 3D contra asas ensaiadas", "",
                           footer="Gerado pelo FoilGuard Studio (Validação › Asas em túnel).")
        rb.key_values(res.summary(), "Resumo")
        rb.table(res.rows(), "Calculado / ensaio (erro)")
        rb.image(out.figures[0], "")
        for w in res.warnings:
            rb.note(w, "warning")
        out.outputs["report"] = [rb.save(root / "validacao_asas.html")]
    return out


def _figure(res: WingValidation, root: Path) -> Path:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 3.6), dpi=130, layout="constrained")
    ax = fig.subplots(1, len(METRICS))
    marks = "osD^vP*"
    for a, (k, (lab, tol, rel)) in zip(ax, METRICS.items()):
        pts = [(c, res.metrics[c.name][k]) for c in res.cases if k in res.metrics.get(c.name, {})]
        if not pts:
            a.set_axis_off()
            continue
        v = [m[q] for _c, m in pts for q in ("ref", "calc")]
        pad = 0.15 * (max(v) - min(v) + 1e-9)
        x = np.array([min(v) - pad, max(v) + pad])
        band = np.abs(x) * tol if rel else np.full(2, tol)
        a.fill_between(x, x - band, x + band, color="#56B4E9", alpha=0.18, label="tolerância")
        a.plot(x, x, color="#333333", lw=1)
        for i, (_c, m) in enumerate(pts):
            a.plot(m["ref"], m["calc"], marks[i % 7], ms=7, color="#0072B2" if m["ok"] else "#D55E00", mec="#111111", mew=0.6)
        a.set_xlim(*x)
        lo, hi = min(min(v), (x - band).min()), max(max(v), (x + band).max())
        a.set_ylim(lo, hi)
        a.set_title(lab, fontsize=10)
        a.set_xlabel("ensaio")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("calculado")
    ax[0].legend(fontsize=7, loc="upper left")
    p = root / "validacao_asas.png"
    fig.savefig(p)
    return p

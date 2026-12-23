"""Validação do solver 2D contra ensaios de túnel publicados.

Cada caso de referência é um CSV com cabeçalho de comentários (``# perfil:``,
``# reynolds:``, ``# fonte:``…) e as colunas ``alpha, cl, cd, cm``. O programa
traz casos prontos em ``core/validation_data/`` (Eppler 387 no túnel LTPT da
NASA Langley, TM-4062) e lê os do usuário em ``inputs/validacao/``.

Para cada caso roda a polar no mesmo Reynolds (XFOIL ou NeuralFoil) e compara:

* **RMS de ΔCL** na faixa linear (α até 7°);
* **erro médio de CD** [%] na faixa colada (α até 8°, onde o CD foi medido);
* **ΔCLmax**, quando o ensaio passa do pico;
* **RMS de ΔCm**.

Cada métrica tem uma tolerância; o caso "passa" quando todas ficam dentro.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from pipelines.context import PipelineCancelled, RunContext, solver_name

BUILTIN_DIR = Path(__file__).resolve().parent.parent / "core" / "validation_data"
USER_SUBFOLDER = "validacao"

#: Tolerâncias padrão (métrica → limite).
DEFAULT_TOLERANCES = {"cl_rms": 0.06, "cd_err_pct": 20.0, "clmax_abs": 0.15, "cm_rms": 0.02}
LABELS = {"cl_rms": "RMS ΔCL (linear)", "cd_err_pct": "erro médio CD [%]", "clmax_abs": "|ΔCLmax|",
          "cm_rms": "RMS ΔCm"}


@dataclass
class ReferenceCase:
    name: str
    airfoil: str
    reynolds: float
    source: str
    alpha: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    path: Path
    ncrit: float = float("nan")
    note: str = ""

    @property
    def label(self) -> str:
        return f"{Path(self.airfoil).stem.upper()} · Re {self.reynolds / 1000:.0f} mil"


def read_reference(path: Path | str) -> ReferenceCase:
    path = Path(path)
    meta: Dict[str, str] = {}
    rows: List[List[float]] = []
    header: Optional[List[str]] = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.match(r"#\s*([^:]+):\s*(.*)", s)
            if m:
                meta[m.group(1).strip().lower()] = m.group(2).strip()
            continue
        sep = r"[;\t]" if (";" in s or "\t" in s) else r","
        parts = [p.strip() for p in re.split(sep, s)]
        if header is None and any(p.lower() in ("alpha", "alfa", "cl") for p in parts):
            header = [p.lower() for p in parts]
            continue
        vals = []
        for p in parts:
            try:
                vals.append(float(p.replace(",", ".")) if p else float("nan"))
            except ValueError:
                vals.append(float("nan"))
        rows.append(vals)
    if not rows or "reynolds" not in meta or "perfil" not in meta:
        raise ValueError(f"{path.name}: falta '# perfil:', '# reynolds:' ou as linhas de dados.")
    header = header or ["alpha", "cl", "cd", "cm"]
    width = max(len(r) for r in rows)
    arr = np.full((len(rows), width), np.nan)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r

    def col(*names):
        for n in names:
            if n in header and header.index(n) < width:
                return arr[:, header.index(n)]
        return np.full(len(rows), np.nan)

    alpha = col("alpha", "alfa", "aoa")
    order = np.argsort(alpha)
    return ReferenceCase(
        name=path.stem, airfoil=meta["perfil"], reynolds=float(meta["reynolds"].replace(" ", "").replace("_", "")),
        source=meta.get("fonte", ""), alpha=alpha[order], cl=col("cl")[order], cd=col("cd")[order],
        cm=col("cm")[order], path=path, ncrit=float(meta.get("ncrit", "nan")), note=meta.get("obs", ""))


def list_references(user_dir: Optional[Path | str] = None) -> List[ReferenceCase]:
    out: List[ReferenceCase] = []
    dirs = [BUILTIN_DIR] + ([Path(user_dir)] if user_dir else [])
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.csv")):
            try:
                out.append(read_reference(f))
            except Exception:  # noqa: BLE001 - arquivo do usuário mal formatado: ignorado
                continue
    return out


def resolve_airfoil(case: ReferenceCase):
    from xfoil.geometry import Airfoil

    p = Path(case.airfoil)
    if not p.is_absolute():
        p = case.path.parent / p
    if p.is_file():
        return Airfoil.from_file(p)
    from pipelines.airfoil_tools import load_airfoil

    return load_airfoil(case.airfoil)


def compare(case: ReferenceCase, polar, tolerances: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Métricas de erro do ``polar`` (com ``alpha, cl, cd, cm``) contra o ensaio."""
    tol = dict(DEFAULT_TOLERANCES, **(tolerances or {}))
    out: Dict[str, float] = {}
    if polar is None or getattr(polar, "n_points", len(getattr(polar, "alpha", []))) < 3:
        return out
    pa, pcl, pcd, pcm = (np.asarray(getattr(polar, k), float) for k in ("alpha", "cl", "cd", "cm"))
    lo, hi = float(np.min(pa)), float(np.max(pa))
    inside = (case.alpha >= lo) & (case.alpha <= hi)

    def interp(y, a):
        ok = np.isfinite(y)
        return np.interp(a, pa[ok], y[ok]) if ok.sum() >= 2 else np.full_like(a, np.nan)

    lin = inside & (case.alpha <= 7.0) & np.isfinite(case.cl)
    if lin.sum() >= 2:
        out["cl_rms"] = float(np.sqrt(np.mean((interp(pcl, case.alpha[lin]) - case.cl[lin]) ** 2)))
    att = inside & (case.alpha <= 8.0) & np.isfinite(case.cd) & (case.cd > 0)
    if att.sum() >= 2:
        out["cd_err_pct"] = float(100 * np.mean(np.abs(interp(pcd, case.alpha[att]) / case.cd[att] - 1.0)))
    cl_ok = np.isfinite(case.cl)
    if cl_ok.sum() >= 3:
        k = int(np.nanargmax(case.cl))
        if 0 < k < len(case.cl) - 1:  # o ensaio passou do pico
            out["clmax_ref"] = float(case.cl[k])
            out["clmax_calc"] = float(np.nanmax(pcl))
            out["clmax_abs"] = abs(out["clmax_calc"] - out["clmax_ref"])
    cmk = inside & np.isfinite(case.cm) & (case.alpha <= 8.0)
    if cmk.sum() >= 2:
        out["cm_rms"] = float(np.sqrt(np.mean((interp(pcm, case.alpha[cmk]) - case.cm[cmk]) ** 2)))
    fails = [k for k, lim in tol.items() if k in out and not out[k] <= lim]
    out["passed"] = float(not fails)
    out["n_checked"] = float(sum(1 for k in tol if k in out))
    return out


@dataclass
class ValidationResult:
    solver: str
    cases: List[ReferenceCase] = field(default_factory=list)
    polars: Dict[str, object] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    tolerances: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TOLERANCES))
    warnings: List[str] = field(default_factory=list)

    def rows(self) -> List[Dict[str, object]]:
        out = []
        for c in self.cases:
            m = self.metrics.get(c.name, {})
            row: Dict[str, object] = {"caso": c.label}
            for k in DEFAULT_TOLERANCES:
                v = m.get(k)
                row[LABELS[k]] = "—" if v is None else (f"{v:.1f}" if k == "cd_err_pct" else f"{v:.3f}")
            row["resultado"] = ("sem polar" if not m else "dentro da tolerância" if m.get("passed") else
                                "FORA da tolerância")
            out.append(row)
        return out

    def summary(self) -> Dict[str, object]:
        n_ok = sum(1 for m in self.metrics.values() if m.get("passed"))
        out: Dict[str, object] = {"solver": self.solver, "casos": len(self.cases),
                                  "dentro da tolerância": f"{n_ok} de {len(self.cases)}"}
        for k, v in self.tolerances.items():
            out[f"tolerância {LABELS[k]}"] = v
        for c in self.cases:
            out[f"fonte ({c.label})"] = c.source
        return out


def run_validation(context: RunContext, cases: Sequence[ReferenceCase],
                   tolerances: Optional[Dict[str, float]] = None, generate_report: bool = True):
    from matplotlib.figure import Figure

    from pipelines.airfoil_tools import ToolResult
    from xfoil.runner import AnalysisRequest

    if not cases:
        raise ValueError("Nenhum caso de referência escolhido.")
    reporter = context.reporter
    res = ValidationResult(solver_name(context), list(cases), tolerances=dict(DEFAULT_TOLERANCES,
                                                                               **(tolerances or {})))
    root = context.workspace.outputs / "validacao"
    root.mkdir(parents=True, exist_ok=True)
    figures: List[Path] = []
    for i, case in enumerate(cases):
        if reporter.cancelled():
            raise PipelineCancelled("cancelado")
        reporter.progress(i, len(cases), case.label, "rodando")
        try:
            airfoil = resolve_airfoil(case)
        except Exception as exc:  # noqa: BLE001
            res.warnings.append(f"{case.label}: perfil não carregou ({exc}).")
            continue
        xf = copy.deepcopy(context.config.xfoil)
        xf.reynolds = float(case.reynolds)
        if math.isfinite(case.ncrit) and hasattr(xf, "ncrit"):
            xf.ncrit = float(case.ncrit)
        an = copy.deepcopy(context.config.analysis)
        an.alpha_min = float(np.floor(np.nanmin(case.alpha))) - 1.0
        an.alpha_max = float(np.ceil(np.nanmax(case.alpha))) + 1.0
        an.alpha_step = min(float(an.alpha_step), 0.5)
        polar = context.runner.run(AnalysisRequest(airfoil=airfoil, xfoil=xf, analysis=an,
                                                   label=f"{airfoil.name}_Re{case.reynolds:.0f}", tag="validacao"))
        if polar is None or getattr(polar, "n_points", 0) < 3:
            res.warnings.append(f"{case.label}: o solver não convergiu.")
            continue
        res.polars[case.name] = polar
        res.metrics[case.name] = compare(case, polar, res.tolerances)
        figures.append(_figure(case, polar, res.metrics[case.name], res.solver, root, Figure))
    reporter.progress(len(cases), len(cases), "", "pronto")
    out = ToolResult("validação", res, figures=figures)
    if generate_report:
        from iolayer.report import ReportBuilder

        rb = ReportBuilder(f"Validação do {res.solver} contra ensaios", "",
                           footer="Gerado pelo FoilGuard Studio (Validação › Ensaios de túnel).")
        rb.key_values({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in res.summary().items()}, "Resumo")
        rb.table(res.rows(), "Métricas por caso")
        for p in figures:
            rb.image(p, "")
        out.outputs["report"] = [rb.save(root / "validacao.html")]
    return out


def _figure(case: ReferenceCase, polar, m, solver: str, root: Path, Figure) -> Path:
    fig = Figure(figsize=(12, 4.0), dpi=120, layout="constrained")
    ax = fig.subplots(1, 3)
    ref, calc = "#222222", "#0072B2"
    ax[0].plot(case.alpha, case.cl, "o", color=ref, ms=4, label="ensaio")
    ax[0].plot(polar.alpha, polar.cl, color=calc, label=solver)
    okd = np.isfinite(case.cd)
    ax[1].plot(case.cd[okd], case.cl[okd], "o", color=ref, ms=4, label="ensaio")
    ax[1].plot(polar.cd, polar.cl, color=calc, label=solver)
    ax[2].plot(case.alpha, case.cm, "o", color=ref, ms=4, label="ensaio")
    ax[2].plot(polar.alpha, polar.cm, color=calc, label=solver)
    for a, (xl, yl) in zip(ax, (("α [°]", "CL"), ("CD", "CL"), ("α [°]", "Cm"))):
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ok = "dentro da tolerância" if m.get("passed") else "fora da tolerância"
    fig.suptitle(f"{case.label}: {solver} × ensaio ({ok})", fontsize=10)
    p = root / f"validacao_{case.name}.png"
    fig.savefig(p)
    return p

"""Pipelines de ferramentas de perfil 2D: flape e comparação com túnel de vento."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger
from iolayer.file_manager import safe_filename
from pipelines.context import PipelineCancelled, RunContext
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


def load_airfoil(text: str) -> Airfoil:
    """``NACA2412``/``2412`` gera o NACA de 4 dígitos; senão lê o arquivo ``.dat``."""
    t = str(text or "").strip().strip('"')
    m = re.fullmatch(r"(?i)(?:naca\s*)?(\d{4})", t)
    if m:
        return Airfoil.naca4(m.group(1))
    if not t:
        raise ValueError("Escolha um perfil (.dat) ou digite um NACA de 4 dígitos.")
    foil = Airfoil.from_file(Path(t))
    foil.validate(repair=True)
    return foil


@dataclass
class ToolResult:
    kind: str
    result: object = None
    figures: List[Path] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    outputs: Dict[str, List[Path]] = field(default_factory=dict)

    @property
    def warnings(self) -> List[str]:
        return list(getattr(self.result, "warnings", []) or [])


# --------------------------------------------------------------------------- #
# Flape
# --------------------------------------------------------------------------- #

def run_flap(context: RunContext, airfoil: Airfoil, x_hinge: float, deltas: Sequence[float],
             y_frac: float = 0.5, ch_alphas: Sequence[float] = (0.0, 4.0, 8.0),
             save_dat: bool = True, generate_report: bool = True) -> ToolResult:
    from iolayer.csv_export import save_table
    from iolayer.report import ReportBuilder
    from xfoil.flap_study import figures, run_flap_study, save_airfoils

    reporter = context.reporter
    root = context.workspace.outputs / "flape" / safe_filename(airfoil.name)
    reporter.stage("Polares do perfil com flape")
    study = run_flap_study(context.runner, airfoil, context.config.xfoil, context.config.analysis, x_hinge,
                           deltas, y_frac=y_frac, ch_alphas=ch_alphas,
                           progress=lambda d, t, m: reporter.progress(d, t, m, "ok"),
                           cancelled=reporter.cancelled)
    if reporter.cancelled():
        raise PipelineCancelled("cancelado")
    out = ToolResult("flape", study)
    bad = [c for c in study.cases if not c.ok]
    if bad:
        out.failures.append(("polares com flape",
                             f"{len(bad)} de {len(study.cases)} deflexão(ões) sem polar no XFOIL "
                             f"(δ = {', '.join(f'{c.delta:+g}°' for c in bad)}); veja o Log"))
        if len(bad) == len(study.cases):
            raise RuntimeError("O XFOIL não convergiu em nenhuma deflexão do flape (veja o Log). Tente outro "
                               "Reynolds, menos painéis ou deflexões menores.")
    out.figures = figures(study, root / "figuras")
    out.outputs["tables"] = save_table([c.to_row() for c in study.cases], root, f"{safe_filename(airfoil.name)}_flape")
    if save_dat:
        out.outputs["dat"] = save_airfoils(study, root / "perfis")
        reporter.message(f"Perfis defletidos gravados em {root / 'perfis'} (use nas seções da aeronave para o "
                         "flape 3D).")
    if generate_report:
        rb = ReportBuilder(f"Flape: {airfoil.name}", f"dobradiça em {100 * x_hinge:.0f} % da corda",
                           footer="Gerado pelo FoilGuard Studio (Perfil 2D › Flape).")
        rb.key_values({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in study.summary().items()},
                      "Resumo")
        rb.table([c.to_row() for c in study.cases])
        for p in out.figures:
            rb.image(p, "")
        html = rb.save(root / "flape.html")
        out.outputs["report"] = [html]
    return out


# --------------------------------------------------------------------------- #
# Comparação com túnel
# --------------------------------------------------------------------------- #

def read_tunnel_polar(path: Path | str) -> Dict[str, np.ndarray]:
    """Lê uma polar de túnel (UIUC/Selig, CSV ou texto em colunas).

    Reconhece cabeçalhos com ``alpha``, ``cl``, ``cd`` e ``cm`` em qualquer
    ordem; sem cabeçalho, assume ``alpha, CL, CD, CM``. Linhas não numéricas
    são ignoradas.
    """
    text = Path(path).read_text(errors="replace")
    header: Optional[List[str]] = None
    rows = []
    for line in text.splitlines():
        parts = re.split(r"[,;\s\t]+", line.strip())
        parts = [p for p in parts if p]
        if not parts:
            continue
        try:
            vals = [float(p.replace(",", ".")) for p in parts]
        except ValueError:
            low = [p.lower() for p in parts]
            if any(k in low for k in ("alpha", "alfa", "aoa", "cl")):
                header = low
            continue
        if len(vals) >= 2:
            rows.append(vals)
    if len(rows) < 3:
        raise ValueError(f"{Path(path).name}: menos de 3 linhas numéricas.")
    width = min(len(r) for r in rows)
    arr = np.array([r[:width] for r in rows])
    names = ["alpha", "CL", "CD", "CM"][:width]
    if header:
        mapping = {}
        for i, h in enumerate(header[:width]):
            if h in ("alpha", "alfa", "aoa", "a"):
                mapping["alpha"] = i
            elif h in ("cl",):
                mapping["CL"] = i
            elif h in ("cd",):
                mapping["CD"] = i
            elif h in ("cm", "cm25", "cm_c/4"):
                mapping["CM"] = i
        if "alpha" in mapping and "CL" in mapping:
            return {k: arr[:, i] for k, i in mapping.items()}
    return {k: arr[:, i] for i, k in enumerate(names)}


@dataclass
class TunnelComparison:
    airfoil: str
    reynolds: float
    xtr_rough: float
    tunnel: Dict[str, np.ndarray]
    clean: object = None
    rough: object = None
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"perfil": self.airfoil, "Reynolds": self.reynolds,
                                  "transição forçada (rugoso)": self.xtr_rough}
        for key, m in self.metrics.items():
            for k, v in m.items():
                out[f"{key}: {k}"] = v
        return out


def _metrics(tunnel: Dict[str, np.ndarray], polar) -> Dict[str, float]:
    if polar is None or polar.n_points < 3:
        return {}
    a_t, cl_t = tunnel["alpha"], tunnel["CL"]
    lo, hi = max(a_t.min(), polar.alpha.min()), min(a_t.max(), polar.alpha.max())
    sel = (a_t >= lo) & (a_t <= hi)
    out = {"CLmax túnel": float(cl_t.max()), "CLmax XFOIL": float(polar.cl.max()),
           "ΔCLmax": float(polar.cl.max() - cl_t.max())}
    if sel.sum() >= 2:
        cl_x = np.interp(a_t[sel], polar.alpha, polar.cl)
        out["RMS de CL na faixa comum"] = float(np.sqrt(np.mean((cl_x - cl_t[sel]) ** 2)))
    if "CD" in tunnel:
        out["CDmin túnel"] = float(np.min(tunnel["CD"]))
        out["CDmin XFOIL"] = float(np.min(polar.cd))
        out["ΔCDmin [%]"] = 100.0 * (out["CDmin XFOIL"] / out["CDmin túnel"] - 1.0)
    return out


def run_tunnel_compare(context: RunContext, airfoil: Airfoil, tunnel_file: Path | str, reynolds: float,
                       xtr_rough: float = 0.05, generate_report: bool = True) -> ToolResult:
    from iolayer.report import ReportBuilder
    from matplotlib.figure import Figure
    from xfoil.runner import AnalysisRequest

    reporter = context.reporter
    tunnel = read_tunnel_polar(tunnel_file)
    cfg = copy.deepcopy(context.config.xfoil)
    if reynolds > 0:
        cfg.reynolds = float(reynolds)
    an = copy.deepcopy(context.config.analysis)
    an.alpha_min = min(an.alpha_min, float(np.floor(tunnel["alpha"].min())))
    an.alpha_max = max(an.alpha_max, float(np.ceil(tunnel["alpha"].max())))
    res = TunnelComparison(airfoil.name, cfg.reynolds, xtr_rough, tunnel)
    reporter.stage("XFOIL liso")
    res.clean = context.runner.run(AnalysisRequest(airfoil=airfoil, xfoil=cfg, analysis=an, label=airfoil.name,
                                                   tag="tunel_liso"))
    if reporter.cancelled():
        raise PipelineCancelled("cancelado")
    reporter.stage("XFOIL rugoso (transição forçada)")
    res.rough = context.runner.run(AnalysisRequest(airfoil=airfoil, xfoil=cfg, analysis=an, xtr_top=xtr_rough,
                                                   xtr_bottom=xtr_rough, label=f"{airfoil.name}_rugoso",
                                                   tag="tunel_rugoso"))
    for key, pol in (("liso", res.clean), ("rugoso", res.rough)):
        m = _metrics(tunnel, pol)
        if m:
            res.metrics[key] = m
        else:
            res.warnings.append(f"XFOIL {key} sem polar utilizável.")
    root = context.workspace.outputs / "tunel" / safe_filename(airfoil.name)
    root.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 4.2), dpi=120, layout="constrained")
    ax = fig.subplots(1, 3)
    colors = {"túnel": "#000000", "liso": "#0072B2", "rugoso": "#D55E00"}
    ax[0].plot(tunnel["alpha"], tunnel["CL"], "o", color=colors["túnel"], ms=3, label="túnel")
    if "CD" in tunnel:
        ax[1].plot(tunnel["CD"], tunnel["CL"], "o", color=colors["túnel"], ms=3, label="túnel")
    if "CM" in tunnel:
        ax[2].plot(tunnel["alpha"], tunnel["CM"], "o", color=colors["túnel"], ms=3, label="túnel")
    for key, pol in (("liso", res.clean), ("rugoso", res.rough)):
        if pol is None or pol.n_points < 2:
            continue
        lab = f"XFOIL {key}" + (f" (xtr {xtr_rough:g})" if key == "rugoso" else "")
        ax[0].plot(pol.alpha, pol.cl, color=colors[key], label=lab)
        ax[1].plot(pol.cd, pol.cl, color=colors[key], label=lab)
        ax[2].plot(pol.alpha, pol.cm, color=colors[key], label=lab)
    for a, (xl, yl) in zip(ax, (("α [°]", "CL"), ("CD", "CL"), ("α [°]", "CM"))):
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(f"{airfoil.name}: túnel × XFOIL, Re = {cfg.reynolds:,.0f}".replace(",", "."), fontsize=10)
    p = root / "tunel_xfoil.png"
    fig.savefig(p)
    out = ToolResult("túnel", res, figures=[p])
    if generate_report:
        rb = ReportBuilder(f"Túnel × XFOIL: {airfoil.name}", Path(tunnel_file).name,
                           footer="Gerado pelo FoilGuard Studio (Perfil 2D › Túnel × XFOIL).")
        rb.key_values({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in res.summary().items()}, "Resumo")
        rb.image(p, "")
        out.outputs["report"] = [rb.save(root / "tunel.html")]
    return out

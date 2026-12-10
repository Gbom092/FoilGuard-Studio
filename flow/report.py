"""Figuras de escoamento 2D dos perfis vencedores, para o relatório da seleção."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from core.logging_setup import get_logger
from flow.lbm import REFINEMENT_PRESETS, LBMSolver, LBMWindTunnel
from flow.panel import HessSmith, resample_for_panels
from iolayer.file_manager import safe_filename
from plots.flow_plots import plot_lbm_snapshot, plot_panel_solution
from xfoil.geometry import Airfoil

logger = get_logger(__name__)


@dataclass
class FlowFigure:
    """Figuras e números de escoamento de um perfil."""

    name: str
    alpha: float
    panel_cl: float
    panel_cm: float
    panel_image: Path
    lbm: Dict[str, float] = field(default_factory=dict)
    lbm_image: Optional[Path] = None

    def row(self) -> Dict[str, object]:
        row: Dict[str, object] = {
            "perfil": self.name,
            "alpha": self.alpha,
            "CL painéis": self.panel_cl,
            "CM¼ painéis": self.panel_cm,
        }
        if self.lbm:
            row.update({
                "CL LBM": self.lbm.get("cl", float("nan")),
                "CD LBM": self.lbm.get("cd", float("nan")),
                "St (f·c/U)": self.lbm.get("strouhal", float("nan")),
                "LBM convergiu": "sim" if self.lbm.get("converged") else "não",
            })
        return row


def build_tunnel(x, y, alpha: float, settings):
    """Túnel LBM conforme ``flow.lbm_*`` da configuração."""
    common = dict(alpha_deg=alpha, reynolds=settings.lbm_reynolds,
                  collision=settings.lbm_collision, sgs=settings.lbm_sgs,
                  backend=settings.lbm_backend)
    if settings.lbm_mesh == "uniforme":
        return LBMWindTunnel(x, y, nx=settings.lbm_nx, ny=settings.lbm_nx // 2, **common)
    chord, levels = REFINEMENT_PRESETS[settings.lbm_mesh]
    return LBMSolver(x, y, chord_cells=chord, n_levels=levels, **common)


def build_flow_figures(
    airfoils: Mapping[str, Airfoil],
    names: Sequence[str],
    alpha: float,
    settings,
    out_dir: Path | str,
    cancelled: Callable[[], bool] = lambda: False,
    message: Callable[[str], None] = lambda _m: None,
) -> List[FlowFigure]:
    """Gera Cp por painéis e, se pedido, o túnel LBM-LES de cada perfil.

    Args:
        airfoils: Geometrias por nome (polares importadas não têm e são puladas).
        names: Perfis na ordem do ranking.
        alpha: Ângulo das figuras [graus].
        settings: :class:`core.config.FlowConfig`.
        out_dir: Pasta das figuras.
        cancelled: Consultado entre perfis.
        message: Canal de mensagens para a interface.
    """
    out = Path(out_dir)
    figures: List[FlowFigure] = []
    for name in names:
        if cancelled():
            break
        foil = airfoils.get(name)
        if foil is None:
            continue
        stem = safe_filename(name)
        try:
            x, y = resample_for_panels(foil.x, foil.y, 160)
            solver = HessSmith(x, y)
            sol = solver.solve(alpha)
            panel_png = plot_panel_solution(solver, sol, name, out / f"{stem}_paineis.png")
        except (ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Painéis falharam para %s: %s", name, exc)
            continue
        fig = FlowFigure(name=name, alpha=alpha, panel_cl=sol.cl, panel_cm=sol.cm_c4,
                         panel_image=panel_png)
        if settings.report_mode == "panel_lbm":
            message(f"Túnel de vento LBM-LES: {name} (α = {alpha:.1f}°)…")
            try:
                xr, yr = resample_for_panels(foil.x, foil.y, 200)
                tunnel = build_tunnel(xr, yr, alpha, settings)
                stats = tunnel.run_until_converged(settings.lbm_max_flow_times,
                                                   settings.lbm_tolerance)
                fig.lbm = stats
                fig.lbm_image = plot_lbm_snapshot(tunnel, name, out / f"{stem}_lbm.png", stats)
            except FloatingPointError as exc:
                logger.warning("LBM divergiu para %s: %s", name, exc)
        figures.append(fig)
    return figures

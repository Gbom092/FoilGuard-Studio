"""Estimativa de custo antes de rodar: quantas polares e quanto tempo.

Os números são ordens de grandeza, não promessas. O tempo de uma polar sai do
número de α e de painéis; depois de cada execução a razão entre o tempo real e
o estimado é guardada por aba (:func:`calibrate`) e corrige as próximas
estimativas daquela aba no mesmo computador.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from core.config import AppConfig

#: Segundos por ponto de α com 220 painéis num núcleo de PC comum.
SECONDS_PER_ALPHA = 0.06


@dataclass
class CostEstimate:
    polars: int
    seconds: float
    detail: str = ""
    upper_bound: bool = False

    def text(self) -> str:
        if self.polars <= 0:
            return "Nada a calcular com estes campos (pasta vazia ou filtro sem perfis)."
        prefix = "até " if self.upper_bound else "≈ "
        polars = f"{prefix}{self.polars:,} polar(es)".replace(",", ".")
        return f"{polars} · {prefix}{format_duration(self.seconds)}" + (f" · {self.detail}" if self.detail else "")


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "?"
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


def workers(config: AppConfig) -> int:
    n = int(config.runtime.n_workers or 0)
    if n <= 0:
        n = max(1, (os.cpu_count() or 2) - 1)
    return max(1, n)


def polar_seconds(config: AppConfig) -> float:
    a = config.analysis
    n_alpha = max(1, int((a.alpha_max - a.alpha_min) / max(a.alpha_step, 1e-3)) + 1)
    return n_alpha * SECONDS_PER_ALPHA * (config.xfoil.panels / 220.0) ** 1.5


def count_profiles(folder: str | Path, wanted: Optional[Sequence[str]] = None) -> int:
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".dat", ".txt")]
    if wanted:
        keys = {Path(w).stem.lower() for w in wanted}
        files = [p for p in files if p.stem.lower() in keys]
    return len(files)


def _parallel(config: AppConfig, polars: int, each: float) -> float:
    return math.ceil(polars / workers(config)) * each if polars else 0.0


#: Segundos por polar inteira no NeuralFoil (rede ``xlarge``, um núcleo).
NEURALFOIL_SECONDS = 0.02


def _polar_seconds_for(config: AppConfig, evaluator: str) -> float:
    return NEURALFOIL_SECONDS if evaluator == "neuralfoil" else polar_seconds(config)


def selection(config: AppConfig, n_profiles: int) -> CostEstimate:
    t = config.topsis
    phases = len(t.flight_phases.phases) if t.flight_phases.enabled else 0
    per = 1 + phases
    polars = n_profiles * per
    extra = []
    if phases:
        extra.append(f"{phases} fases de voo")
    metrics = getattr(t, "metrics", {}) or {}
    if "payload_kg" in metrics and getattr(metrics["payload_kg"], "enabled", True):
        extra.append("carga útil (missão por perfil)")
    neural = t.evaluator == "neuralfoil"
    each = _polar_seconds_for(config, t.evaluator)
    seconds = (polars * each if neural else _parallel(config, polars, each)) + \
        (n_profiles * 2.0 if "carga útil" in " ".join(extra) else 0.0)
    if neural:
        extra.append("NeuralFoil")
    return CostEstimate(polars, seconds, f"{n_profiles} perfil(is)" + (", " + ", ".join(extra) if extra else ""))


def optimization(config: AppConfig, n_profiles: int) -> CostEstimate:
    o = config.optimizer
    if o.parameterization == "cst":
        n_vars = 2 * (o.cst_order + 1)
    else:
        n_vars = 2 * o.hicks_henne_bumps
    pop = max(5, o.population_size) * n_vars
    cases = 1
    if o.robust.enabled:
        cases += int(o.robust.rough_xtr > 0) + int(o.robust.te_thickness > 0)
    if o.multipoint.enabled:
        cases *= max(1, len(o.multipoint.points))
    evals = pop * (o.max_iterations + 1)
    polars = n_profiles * evals * cases
    # Na otimização as polares vão em paralelo dentro da população.
    if o.evaluator == "neuralfoil":
        seconds = min(polars * NEURALFOIL_SECONDS * 1.5, n_profiles * o.max_time_seconds)
    else:
        seconds = min(_parallel(config, polars, polar_seconds(config) * 0.6), n_profiles * o.max_time_seconds)
    detail = f"{n_profiles} perfil(is) × {evals} avaliações" + (f" × {cases} casos" if cases > 1 else "")
    if o.evaluator == "neuralfoil":
        detail += ", NeuralFoil"
    return CostEstimate(polars, seconds, detail, upper_bound=True)


def sensitivity(config: AppConfig, n_profiles: int) -> CostEstimate:
    c = config.construction
    defects = sum(1 for k in ("roughness", "waviness", "leading_edge", "trailing_gap", "thickness", "camber", "step")
                  if getattr(getattr(c, k, None), "enabled", False))
    reals = max(1, c.monte_carlo.n_realizations) if c.monte_carlo.enabled else 1
    lot = c.monte_carlo.lot_samples if c.monte_carlo.enabled else 0
    per = 1 + defects * reals + lot
    bands = getattr(c.roughness, "alpha_bands", 1) if c.roughness.enabled else 1
    per += max(0, bands - 1) * reals
    polars = n_profiles * per
    return CostEstimate(polars, _parallel(config, polars, polar_seconds(config)),
                        f"{n_profiles} perfil(is), {defects} defeito(s)" + (f", {reals} realizações" if reals > 1
                                                                            else ""))


def mission(config: AppConfig, n_profiles: int) -> CostEstimate:
    return CostEstimate(n_profiles, _parallel(config, n_profiles, polar_seconds(config)) + 2.0 * n_profiles,
                        f"{n_profiles} perfil(is)")


ESTIMATORS: Dict[str, Callable[[AppConfig, int], CostEstimate]] = {
    "selection_tab": selection,
    "optimization_tab": optimization,
    "sensitivity_tab": sensitivity,
    "mission_tab": mission,
}


def calibrated(estimate: CostEstimate, factor: Optional[float]) -> CostEstimate:
    if factor and math.isfinite(factor) and 0.05 < factor < 50:
        estimate.seconds *= factor
    return estimate


def update_factor(old: Optional[float], estimated: float, actual: float) -> Optional[float]:
    """Média móvel da razão real/estimado (peso 0,5 na medida nova)."""
    if estimated <= 1 or actual <= 0:
        return old
    ratio = actual / estimated
    return ratio if not old else 0.5 * old + 0.5 * ratio

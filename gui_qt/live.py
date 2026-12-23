"""Estado ao vivo da otimização, para desenhar enquanto ela roda.

O otimizador chama ``LiveOptimization.push`` na thread do cálculo a cada
candidato; a interface lê ``snapshot()`` num ``QTimer``. Só guarda o que os
gráficos usam (histórico, melhor forma, último candidato, polares) e devolve
objetos com os mesmos nomes de campo de ``OptimizationResult``, de modo que os
gráficos da página servem para os dois casos sem mudança.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class _Record:
    index: int
    objective: float
    feasible: bool
    metrics: Dict[str, float] = field(default_factory=dict)


class LiveItem:
    """Perfil em otimização, com a cara de um ``OptimizationResult``."""

    live = True

    def __init__(self, profile: str, original, polar, metrics, param_info, max_evaluations: int) -> None:
        self.profile = profile
        self.original = original
        self.optimized = original
        self.candidate = None
        self.candidate_feasible = True
        self.original_polar = polar
        self.optimized_polar = polar
        self.original_metrics = dict(metrics or {})
        self.optimized_metrics = dict(metrics or {})
        self.param_info = param_info
        self.design_vector = None
        self.history: List[_Record] = []
        self.initial_objective = float("nan")
        self.best_objective = float("nan")
        self.n_evaluations = 0
        self.max_evaluations = int(max_evaluations or 0)
        self.elapsed = 0.0
        self.stop_reason = "em andamento"
        self.succeeded = True
        self.gains: Dict[str, float] = {}
        self.case_summary = None
        self.pareto_front: list = []
        self.shape_envelope = None
        self.constraint_report = None
        self.improvements = 0

    def objective_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.history:
            return np.array([]), np.array([])
        idx = np.array([h.index for h in self.history])
        val = np.array([h.objective if h.feasible else np.inf for h in self.history], float)
        best = np.minimum.accumulate(val)
        ok = np.isfinite(best)
        return idx[ok], best[ok]


class LiveOptimization:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.current: Optional[LiveItem] = None
            self.finished: List[LiveItem] = []
            self.version = 0
            self.active = False

    # chamado na thread do cálculo --------------------------------------- #
    def push(self, event: str, data: Dict[str, Any]) -> None:
        with self._lock:
            if event == "start":
                if self.current is not None:
                    self.current.stop_reason = "concluído"
                    self.finished.append(self.current)
                self.current = LiveItem(str(data.get("profile", "")), data.get("original"), data.get("polar"),
                                        data.get("metrics"), data.get("param_info"),
                                        int(data.get("max_evaluations", 0) or 0))
                self.active = True
            elif event == "eval" and self.current is not None:
                it = self.current
                index = int(data.get("index", 0))
                value = float(data.get("value", np.nan))
                feasible = bool(data.get("feasible", False))
                it.history.append(_Record(index, value, feasible, dict(data.get("metrics") or {})))
                it.n_evaluations = index
                it.max_evaluations = int(data.get("max_evaluations", it.max_evaluations) or it.max_evaluations)
                it.elapsed = float(data.get("elapsed", it.elapsed))
                it.candidate = data.get("candidate")
                it.candidate_feasible = feasible
                if index == 1 or not np.isfinite(it.initial_objective):
                    it.initial_objective = value
                if data.get("improved"):
                    if data.get("candidate") is not None:
                        it.optimized = data["candidate"]
                    it.best_objective = value
                    it.design_vector = data.get("vector")
                    if data.get("metrics"):
                        it.optimized_metrics = dict(data["metrics"])
                    if data.get("polar") is not None:
                        it.optimized_polar = data["polar"]
                    it.improvements += 1
            else:
                return
            self.version += 1

    # chamado na interface ------------------------------------------------ #
    def snapshot(self) -> Tuple[int, Any]:
        """``(versão, resultado parecido com OptimizationPipelineResult)``."""
        with self._lock:
            items = list(self.finished) + ([self.current] if self.current is not None else [])
            # cópias rasas: a lista de histórico pode crescer durante o desenho
            out = []
            for it in items:
                c = SimpleNamespace(**{k: v for k, v in it.__dict__.items()})
                c.history = list(it.history)
                c.live = True
                c.objective_curve = LiveItem.objective_curve.__get__(c)
                out.append(c)
            return self.version, SimpleNamespace(results=out, topsis=None, ranking_mode="", failures=[], live=True)

    def current_profile(self) -> str:
        with self._lock:
            return self.current.profile if self.current is not None else ""

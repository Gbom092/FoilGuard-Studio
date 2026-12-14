"""Extensões da seleção: fases de voo, filtros práticos, Pareto e ranking com incerteza.

* **Fases de voo**: cada métrica vira a média ponderada dos valores em vários
  Reynolds (decolagem, subida, cruzeiro…).
* **Filtros práticos**: espessura na longarina, |CM| máximo, bordo de fuga,
  reflexo e curvatura; quem reprova sai da decisão (com o motivo).
* **Frente de Pareto**: perfis não dominados nos critérios ativos (benefício e
  custo já com a direção efetiva do TOPSIS).
* **Ranking com incerteza (tipo SMAA, Lahdelma e Salminen 2001)**: sorteia
  pesos (log-normal em torno dos do especialista) e ruído relativo nas métricas
  e refaz o TOPSIS; a saída é, por perfil, a probabilidade de ser 1º, de ficar
  entre os 3 primeiros e a posição média.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def weighted_phase_metrics(per_phase: Mapping[str, Mapping[str, float]],
                           weights: Mapping[str, float]) -> Dict[str, float]:
    """Média ponderada das métricas sobre as fases (ignora valores não finitos)."""
    keys = set()
    for m in per_phase.values():
        keys |= set(m)
    out: Dict[str, float] = {}
    for k in keys:
        num = den = 0.0
        for phase, m in per_phase.items():
            v = m.get(k, float("nan"))
            w = float(weights.get(phase, 0.0))
            if isinstance(v, (int, float)) and math.isfinite(v) and w > 0:
                num += w * v
                den += w
        out[k] = num / den if den > 0 else float("nan")
    return out


def apply_filters(airfoils: Mapping[str, object], metrics: Mapping[str, Mapping[str, float]],
                  filters) -> Tuple[List[str], Dict[str, str]]:
    """Perfis aprovados e motivo de cada reprovação."""
    from xfoil.shapes import ManufacturingLimits, check_manufacturing

    lim = ManufacturingLimits(spar_x=filters.spar_x, spar_min_thickness=filters.spar_min_thickness,
                              max_curvature=filters.max_curvature, no_reflex=filters.no_reflex,
                              min_te_thickness=filters.min_te_thickness)
    kept, removed = [], {}
    for name, m in metrics.items():
        reasons = []
        foil = airfoils.get(name)
        if foil is not None and lim.active():
            reasons += check_manufacturing(foil, lim)
        if filters.cm_abs_max > 0:
            cm = m.get("CMref", float("nan"))
            if math.isfinite(cm) and abs(cm) > filters.cm_abs_max:
                reasons.append(f"|CMref| = {abs(cm):.3f} > {filters.cm_abs_max:.3f}")
        if reasons:
            removed[name] = "; ".join(reasons)
        else:
            kept.append(name)
    return kept, removed


def pareto_mask(matrix) -> np.ndarray:
    """``True`` nos perfis não dominados (na matriz efetiva, com as direções do TOPSIS)."""
    x = np.array(matrix.effective, dtype=float)
    sign = np.array([1.0 if d == "benefit" else -1.0 for d in matrix.directions])
    y = x * sign                         # tudo como "maior é melhor"
    y = np.where(np.isfinite(y), y, -np.inf)
    n = y.shape[0]
    mask = np.ones(n, bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominated = np.all(y >= y[i], axis=1) & np.any(y > y[i], axis=1)
        if np.any(dominated):
            mask[i] = False
    return mask


@dataclass
class UncertainRanking:
    alternatives: List[str]
    p_first: Dict[str, float] = field(default_factory=dict)
    p_top3: Dict[str, float] = field(default_factory=dict)
    mean_rank: Dict[str, float] = field(default_factory=dict)
    rank_counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))   # (perfil, posição)
    samples: int = 0

    def rows(self) -> List[dict]:
        order = sorted(self.alternatives, key=lambda a: (-self.p_first[a], self.mean_rank[a]))
        return [{"perfil": a, "1º lugar [%]": 100 * self.p_first[a], "entre os 3 primeiros [%]": 100 * self.p_top3[a],
                 "posição média": self.mean_rank[a]} for a in order]


def uncertain_ranking(matrix, topsis_config, base_weights: Sequence[float], samples: int = 400,
                      weight_spread: float = 0.25, metric_noise_pct: float = 3.0, seed: int = 7,
                      cancelled=lambda: False) -> UncertainRanking:
    """Monte Carlo nos pesos e nas métricas, refazendo o TOPSIS a cada sorteio."""
    from topsis.topsis import run_topsis

    rng = np.random.default_rng(seed)
    names = list(matrix.alternatives)
    n = len(names)
    w0 = np.asarray(base_weights, float)
    w0 = w0 / w0.sum() if w0.sum() > 0 else np.full(len(w0), 1.0 / max(len(w0), 1))
    counts = np.zeros((n, n), int)
    ranks_sum = np.zeros(n)
    done = 0
    for _ in range(int(samples)):
        if cancelled():
            break
        w = w0 * np.exp(rng.normal(0.0, weight_spread, size=w0.shape))
        w = w / w.sum()
        m = copy.copy(matrix)
        noise = 1.0 + rng.normal(0.0, metric_noise_pct / 100.0, size=matrix.effective.shape)
        m.effective = np.array(matrix.effective, float) * noise
        m.raw = np.array(matrix.raw, float) * noise
        try:
            res = run_topsis(m, topsis_config, weights=w)
        except Exception:  # noqa: BLE001 - sorteio degenerado
            continue
        ranks = np.asarray(res.ranks, int)
        for i, r in enumerate(ranks):
            counts[i, min(max(r, 1), n) - 1] += 1
        ranks_sum += ranks
        done += 1
    out = UncertainRanking(alternatives=names, rank_counts=counts, samples=done)
    for i, a in enumerate(names):
        out.p_first[a] = counts[i, 0] / done if done else float("nan")
        out.p_top3[a] = counts[i, :3].sum() / done if done else float("nan")
        out.mean_rank[a] = ranks_sum[i] / done if done else float("nan")
    return out


def uncertainty_figure(res: UncertainRanking, out_path, top: int = 12):
    from matplotlib.figure import Figure

    rows = res.rows()[:top]
    if not rows:
        return None
    names = [r["perfil"] for r in rows]
    idx = [res.alternatives.index(a) for a in names]
    k = min(top, res.rank_counts.shape[1])
    data = res.rank_counts[idx, :k] / max(res.samples, 1) * 100
    fig = Figure(figsize=(9, 0.35 * len(names) + 1.6), dpi=120, layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xticks(range(k), [str(i + 1) for i in range(k)], fontsize=8)
    ax.set_xlabel("posição no ranking")
    for i in range(len(names)):
        for j in range(k):
            if data[i, j] >= 5:
                ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if data[i, j] < 50 else "black")
    fig.colorbar(im, ax=ax, label="% dos sorteios")
    ax.set_title(f"Ranking com incerteza ({res.samples} sorteios de pesos e métricas)", fontsize=10)
    fig.savefig(out_path)
    return out_path

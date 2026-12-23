"""Gráficos de diagnóstico da seleção TOPSIS (interface PySide6).

Cálculos e desenhos ficam aqui, separados da página, para poderem ser
testados sem abrir janela. Cada ``plot_*`` recebe a ``Figure`` do matplotlib e
um :class:`ViewData`; o cálculo pesado (Monte Carlo, NeuralFoil por Re) fica em
cache no próprio ``ViewData``.

Todos os gráficos usam o resultado que a seleção já produziu
(``SelectionResult``): matriz de decisão, pesos, distâncias, polares e
geometrias. Nenhum roda XFOIL de novo. As duas exceções são indicadas no
próprio gráfico: o Cp vem do método de painéis (invíscido, instantâneo) e a
estabilidade por Re usa o NeuralFoil.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------- #
# Dados
# ---------------------------------------------------------------------- #
@dataclass
class ViewData:
    """O que os gráficos precisam: resultado, parâmetros e caches."""

    result: Any
    distance_p: float = 2.0
    top_k: int = 5
    alpha_cp: float = 4.0
    palette: Any = None
    model_size: str = "large"
    cache: Dict[str, Any] = field(default_factory=dict)

    @property
    def topsis(self):
        return self.result.topsis

    def order(self) -> np.ndarray:
        """Índices das alternativas do melhor para o pior."""
        return np.argsort(-np.asarray(self.topsis.scores, float), kind="stable")

    def top(self, k: Optional[int] = None) -> List[int]:
        return [int(i) for i in self.order()[: (k or self.top_k)]]

    def name(self, i: int) -> str:
        return self.topsis.alternatives[i]

    def color(self, k: int) -> str:
        series = tuple(getattr(self.palette, "series", ()) or ())
        if k < len(series):
            return series[k]
        import matplotlib

        return matplotlib.colormaps["tab10"](k % 10)

    def muted(self) -> str:
        return getattr(self.palette, "muted", "#888888")

    def text(self) -> str:
        return getattr(self.palette, "text", "#222222")

    def accent(self) -> str:
        return getattr(self.palette, "accent", "#1F6FB5")

    def warn(self) -> str:
        return getattr(self.palette, "warn", "#F0A030")


# ---------------------------------------------------------------------- #
# Cálculos
# ---------------------------------------------------------------------- #
def good_scores(topsis) -> np.ndarray:
    """Matriz (m, n) em [0, 1] por critério, 1 = melhor (mín-máx no sentido certo)."""
    eff = np.asarray(topsis.effective_matrix, float)
    lo, hi = np.nanmin(eff, axis=0), np.nanmax(eff, axis=0)
    span = np.where(hi - lo > EPS, hi - lo, 1.0)
    s = (eff - lo) / span
    cost = np.array([d != "benefit" for d in topsis.directions])
    s[:, cost] = 1.0 - s[:, cost]
    s[:, (hi - lo) <= EPS] = 1.0
    return np.clip(s, 0.0, 1.0)


def rescore(topsis, weights: Sequence[float], p: float = 2.0) -> np.ndarray:
    """C* com outro vetor de pesos (mesma matemática de ``run_topsis``).

    A normalização não depende dos pesos, então reaproveita a matriz
    normalizada do resultado; penalidades e viabilidade também valem.
    """
    w = np.asarray(weights, float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / max(len(w), 1))
    v = np.asarray(topsis.normalized_matrix, float) * w
    benefit = np.array([d == "benefit" for d in topsis.directions])
    ideal = np.where(benefit, v.max(axis=0), v.min(axis=0))
    anti = np.where(benefit, v.min(axis=0), v.max(axis=0))
    dp = np.power(np.sum(np.abs(v - ideal) ** p, axis=1), 1.0 / p)
    dm = np.power(np.sum(np.abs(v - anti) ** p, axis=1), 1.0 / p)
    den = dp + dm
    c = np.where(den < EPS, 0.5, dm / np.where(den < EPS, 1.0, den))
    return np.where(np.asarray(topsis.feasible, bool), c * np.asarray(topsis.penalties, float), 0.0)


def ranks_of(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def dirichlet_positions(topsis, p: float = 2.0, samples: int = 1000, concentration: float = 100.0,
                        seed: int = 7) -> Tuple[np.ndarray, int]:
    """Contagem (perfil, posição) com pesos sorteados de Dirichlet(c · w).

    Com ``c = 100`` um peso de 0,25 varia com desvio ≈ 0,043 (±17 %).
    """
    rng = np.random.default_rng(seed)
    w0 = np.asarray(topsis.weights, float)
    w0 = w0 / w0.sum()
    m = len(topsis.alternatives)
    counts = np.zeros((m, m), int)
    alpha = np.maximum(concentration * w0, 1e-3)
    for w in rng.dirichlet(alpha, size=int(samples)):
        r = ranks_of(rescore(topsis, w, p))
        counts[np.arange(m), r - 1] += 1
    return counts, int(samples)


def tornado(topsis, p: float = 2.0, deltas: Sequence[float] = (-0.2, -0.1, 0.1, 0.2)) -> Dict[str, Any]:
    """Margem do líder (C*₁ − melhor rival) quando cada peso varia ±δ.

    Margem negativa = o líder perde o 1.º lugar.
    """
    w0 = np.asarray(topsis.weights, float)
    w0 = w0 / w0.sum()
    base = np.asarray(topsis.scores, float)
    leader = int(np.argmax(base))

    def margin(s: np.ndarray) -> Tuple[float, int]:
        rivals = np.delete(np.arange(len(s)), leader)
        if len(rivals) == 0:
            return float(s[leader]), leader
        best = int(rivals[np.argmax(s[rivals])])
        return float(s[leader] - s[best]), best

    nominal, runner = margin(base)
    rows = []
    for j, crit in enumerate(topsis.criteria):
        out = {}
        for d in deltas:
            w = w0.copy()
            w[j] *= 1.0 + d
            s = rescore(topsis, w, p)
            m, _ = margin(s)
            out[d] = (m, int(np.argmax(s)))
        rows.append((crit, out))
    return {"leader": leader, "runner": runner, "nominal": nominal, "rows": rows, "deltas": tuple(deltas)}


def _polar_arrays(polar) -> Optional[Tuple[np.ndarray, ...]]:
    if polar is None or getattr(polar, "status", "ok") == "failed":
        return None
    d = polar.data
    a = np.asarray(d.get("alpha", []), float)
    if a.size < 3:
        return None
    o = np.argsort(a)
    cl = np.asarray(d["CL"], float)[o]
    cd = np.asarray(d["CD"], float)[o]
    cm = np.asarray(d.get("CM", np.full(a.size, np.nan)), float)[o]
    return a[o], cl, cd, cm


def alpha_rank_curves(result, names: Sequence[str], step: float = 0.5) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Posição de cada perfil por CL/CD em cada α (1 = mais eficiente)."""
    data = {}
    for n in names:
        arr = _polar_arrays(result.polars.get(n))
        if arr is not None:
            data[n] = arr
    if len(data) < 2:
        return np.array([]), {}
    lo = max(float(v[0][0]) for v in data.values())
    hi = min(float(v[0][-1]) for v in data.values())
    if hi - lo < step:
        lo = min(float(v[0][0]) for v in data.values())
        hi = max(float(v[0][-1]) for v in data.values())
    grid = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    eff = {}
    for n, (a, cl, cd, _cm) in data.items():
        e = np.interp(grid, a, cl / np.maximum(cd, EPS), left=np.nan, right=np.nan)
        eff[n] = e
    names_ok = list(eff)
    E = np.vstack([eff[n] for n in names_ok])
    ranks = np.full(E.shape, np.nan)
    for k in range(E.shape[1]):
        col = E[:, k]
        ok = np.isfinite(col)
        if ok.sum() < 2:
            continue
        r = ranks_of(np.where(ok, col, -np.inf))
        ranks[ok, k] = r[ok]
    return grid, {n: ranks[i] for i, n in enumerate(names_ok)}


def re_rank_curves(result, names: Sequence[str], re_ref: float, factors=(0.5, 0.7, 1.0, 1.4, 2.0),
                   model_size: str = "large") -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Posição por (CL/CD)máx em cada Re, pelo NeuralFoil. Levanta ImportError sem ele."""
    import neuralfoil as nf

    res = np.asarray(factors, float) * re_ref
    alphas = np.arange(-4.0, 16.01, 0.5)
    emax: Dict[str, np.ndarray] = {}
    for n in names:
        foil = result.airfoils.get(n)
        if foil is None:
            continue
        coords = foil.resample(120).coords if hasattr(foil, "resample") else foil.coords
        vals = []
        for re in res:
            out = nf.get_aero_from_coordinates(coordinates=np.asarray(coords, float), alpha=alphas, Re=float(re),
                                               model_size=model_size)
            e = np.asarray(out["CL"], float).ravel() / np.maximum(np.asarray(out["CD"], float).ravel(), EPS)
            vals.append(float(np.nanmax(e)))
        emax[n] = np.asarray(vals)
    keys = list(emax)
    E = np.vstack([emax[k] for k in keys]) if keys else np.zeros((0, len(res)))
    ranks = np.vstack([ranks_of(E[:, k]) for k in range(E.shape[1])]).T if keys else E
    return res, {k: ranks[i].astype(float) for i, k in enumerate(keys)}, emax


def split_surfaces(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(extradorso, intradorso), cada um com x crescente."""
    c = np.asarray(coords, float)
    i = int(np.argmin(c[:, 0]))
    up, lo = c[: i + 1][::-1], c[i:]
    if np.mean(up[:, 1]) < np.mean(lo[:, 1]):
        up, lo = lo, up

    def clean(s):
        s = s[np.argsort(s[:, 0], kind="stable")]
        _, k = np.unique(s[:, 0], return_index=True)
        return s[k]

    return clean(up), clean(lo)


def thickness_camber(coords: np.ndarray, n: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    up, lo = split_surfaces(coords)
    x0 = max(up[0, 0], lo[0, 0])
    x1 = min(up[-1, 0], lo[-1, 0])
    x = x0 + (x1 - x0) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yu = np.interp(x, up[:, 0], up[:, 1])
    yl = np.interp(x, lo[:, 0], lo[:, 1])
    return x, yu - yl, 0.5 * (yu + yl)


def panel_cp(coords: np.ndarray, alpha: float):
    from flow.panel import HessSmith, resample_for_panels

    c = np.asarray(coords, float)
    x, y = resample_for_panels(c[:, 0], c[:, 1], 160)
    return HessSmith(x, y).solve(float(alpha))


# ---------------------------------------------------------------------- #
# Desenho
# ---------------------------------------------------------------------- #
def _empty(fig, text: str, d: ViewData) -> None:
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", color=d.muted(), transform=ax.transAxes, wrap=True)


def plot_geometry(fig, d: ViewData) -> None:
    from matplotlib.ticker import MultipleLocator

    ax = fig.add_subplot(111)
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    ys = []
    for k, i in enumerate(d.top(min(d.top_k, 5))):
        foil = d.result.airfoils.get(d.name(i))
        if foil is None:
            continue
        c = np.asarray(foil.coords)
        ys.append(c[:, 1])
        ax.plot(c[:, 0], c[:, 1], linestyle=styles[k % 5], color=d.color(k), lw=1.8 if k == 0 else 1.3,
                label=f"{d.name(i)} (rank {k + 1})")
    ax.set_xlim(-0.02, 1.02)
    if ys:
        lo, hi = min(float(y.min()) for y in ys), max(float(y.max()) for y in ys)
        ax.set_ylim(lo - 0.03, hi + 0.03)
    ax.set_aspect("equal", adjustable="box")
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_pareto(fig, d: ViewData) -> None:
    t = d.topsis
    ax = fig.add_subplot(111)
    crit = list(t.criteria)
    order = np.argsort(-np.asarray(t.weights, float))
    if len(crit) < 2:
        _bars_only(ax, d)
        return
    i, j = int(order[0]), int(order[1])
    raw = np.asarray(t.raw_matrix, float)
    good = good_scores(t)
    xs, ys = raw[:, i], raw[:, j]
    front = [a for a in range(len(xs))
             if not any(np.all(good[b, [i, j]] >= good[a, [i, j]]) and np.any(good[b, [i, j]] > good[a, [i, j]])
                        for b in range(len(xs)) if b != a)]
    ax.scatter(xs, ys, s=22, color=d.muted(), alpha=0.7, label="perfis", zorder=2)
    if len(front) >= 2:
        pts = sorted(front, key=lambda a: xs[a])
        ax.plot(xs[pts], ys[pts], "-", lw=1.4, color=d.color(1), label="frente de Pareto", zorder=3)
    for k, a in enumerate(d.top(3)):
        ax.scatter([xs[a]], [ys[a]], s=80 if k == 0 else 45, zorder=4, marker="*" if k == 0 else "o",
                   color=d.warn() if k == 0 else d.color(0))
        ax.annotate(f"{k + 1}º {d.name(a)}", (xs[a], ys[a]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel(f"{crit[i]} (peso {t.weights[i]:.2f})")
    ax.set_ylabel(f"{crit[j]} (peso {t.weights[j]:.2f})")
    ax.legend(loc="lower left", fontsize=8)


def _bars_only(ax, d: ViewData) -> None:
    s = np.asarray(d.topsis.scores, float)
    ax.barh(range(len(s)), np.sort(s))
    ax.set_xlabel("C*")


def plot_scores(fig, d: ViewData) -> None:
    t = d.topsis
    ax = fig.add_subplot(111)
    order = d.order()
    s = np.asarray(t.scores, float)[order]
    names = [d.name(i) for i in order]
    winners = set(d.result.winners or [])
    feas = np.asarray(t.feasible, bool)[order]
    y = np.arange(len(order))
    colors = [d.accent() if n in winners else d.muted() for n in names]
    bars = ax.barh(y, s, color=colors, height=0.7)
    for b, ok in zip(bars, feas):
        if not ok:
            b.set_hatch("///")
            b.set_alpha(0.5)
    for k, v in enumerate(s):
        ax.text(v + 0.01, k, f"{v:.3f}", va="center", fontsize=8, color=d.text())
    n_win = sum(1 for n in names if n in winners)
    if 0 < n_win < len(names):
        ax.axhline(n_win - 0.5, color=d.warn(), ls="--", lw=1.3)
        ax.text(0.99, n_win - 0.5, f"corte Top {n_win}", color=d.warn(), fontsize=8, ha="right", va="bottom",
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1.0, float(s.max()) + 0.08))
    ax.set_xlabel("C* (proximidade relativa à solução ideal)")
    ax.grid(axis="y", visible=False)


def _criteria_labels(t) -> List[str]:
    return [f"{c}\nw={w:.2f}" for c, w in zip(t.criteria, np.asarray(t.weights, float) / np.sum(t.weights))]


def plot_radar(fig, d: ViewData) -> None:
    t = d.topsis
    n = len(t.criteria)
    if n < 3:
        _empty(fig, "O radar precisa de 3 critérios ou mais. Use as coordenadas paralelas.", d)
        return
    s = good_scores(t)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    for k, i in enumerate(d.top()):
        v = np.r_[s[i], s[i][:1]]
        a = np.r_[ang, ang[:1]]
        ax.plot(a, v, linestyle=styles[k % 5], color=d.color(k), lw=1.8 if k == 0 else 1.3,
                label=f"{k + 1}º {d.name(i)}")
        if k == 0:
            ax.fill(a, v, color=d.color(k), alpha=0.12)
    ax.set_xticks(ang, _criteria_labels(t), fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "0,5", "", "1"], fontsize=7)
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1.05), fontsize=8, frameon=False)


def plot_parallel(fig, d: ViewData) -> None:
    t = d.topsis
    s = good_scores(t)
    x = np.arange(len(t.criteria))
    ax = fig.add_subplot(111)
    top = d.top()
    for i in range(len(t.alternatives)):
        if i not in top:
            ax.plot(x, s[i], color=d.muted(), alpha=0.35, lw=0.9)
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    for k, i in enumerate(top):
        ax.plot(x, s[i], linestyle=styles[k % 5], marker="o", ms=4, color=d.color(k), lw=2.0 if k == 0 else 1.4,
                label=f"{k + 1}º {d.name(i)}")
    for xi in x:
        ax.axvline(xi, color=d.muted(), lw=0.6, alpha=0.5)
    ax.set_xticks(x, _criteria_labels(t), fontsize=8)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("desempenho normalizado (1 = melhor do grupo)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_contribution(fig, d: ViewData) -> None:
    t = d.topsis
    s = good_scores(t)
    w = np.asarray(t.weights, float) / np.sum(t.weights)
    contrib = s * w
    order = d.order()
    ax = fig.add_subplot(111)
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for j, crit in enumerate(t.criteria):
        vals = contrib[order, j]
        ax.barh(y, vals, left=left, color=d.color(j + 1) if j + 1 < 7 else None, height=0.7,
                label=f"{crit} (w={w[j]:.2f})", edgecolor=getattr(d.palette, "card", "white"), linewidth=0.6)
        left += vals
    sc = np.asarray(t.scores, float)[order]
    ax.scatter(sc, y, marker="|", s=160, color=d.text(), zorder=5, label="C* (TOPSIS)")
    ax.set_yticks(y, [d.name(i) for i in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Σ wⱼ · scoreᵢⱼ (score mín-máx, 1 = melhor)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_distances(fig, d: ViewData) -> None:
    t = d.topsis
    dp = np.asarray(t.distance_ideal, float)
    dm = np.asarray(t.distance_anti_ideal, float)
    ax = fig.add_subplot(111)
    xmax = float(dp.max()) * 1.15 + EPS
    ymax = float(dm.max()) * 1.15 + EPS
    xx = np.linspace(0, xmax, 50)
    for c in (0.2, 0.4, 0.6, 0.8):
        k_ = c / (1 - c)
        ax.plot(xx, k_ * xx, ls=":", lw=0.9, color=d.muted())
        # rótulo na borda por onde a reta sai do quadro
        if k_ * xmax <= ymax:
            pos, ha, va = (xmax, k_ * xmax), "right", "bottom"
        else:
            pos, ha, va = (ymax / k_, ymax), "left", "top"
        ax.text(*pos, f" C*={c:.1f} ", fontsize=7, color=d.muted(), ha=ha, va=va)
    winners = set(d.result.winners or [])
    others = [i for i in range(len(dp)) if d.name(i) not in winners]
    ax.scatter(dp[others], dm[others], s=24, color=d.muted(), alpha=0.8, label="demais", zorder=3)
    win = [i for i in range(len(dp)) if d.name(i) in winners]
    ax.scatter(dp[win], dm[win], s=34, color=d.color(1), label="vencedores", zorder=4)
    for k, i in enumerate(d.top(3)):
        ax.annotate(f"{k + 1}º {d.name(i)}", (dp[i], dm[i]), xytext=(8, -12 * k + 4), textcoords="offset points",
                    fontsize=8, arrowprops=dict(arrowstyle="-", color=d.muted(), lw=0.6))
    lead = d.top(1)[0]
    ax.scatter([dp[lead]], [dm[lead]], marker="*", s=110, color=d.warn(), zorder=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("D⁺ até a solução ideal (menor = melhor)")
    ax.set_ylabel("D⁻ até a anti-ideal (maior = melhor)")
    ax.legend(loc="lower right", fontsize=8)


def plot_dirichlet(fig, d: ViewData) -> None:
    t = d.topsis
    key = ("dirichlet", d.distance_p)
    if key not in d.cache:
        d.cache[key] = dirichlet_positions(t, d.distance_p)
    counts, n = d.cache[key]
    order = d.order()
    m = len(order)
    shown = order[: min(m, 12)]
    cols = min(m, 10)
    P = 100.0 * counts[shown][:, :cols] / max(n, 1)
    ax = fig.add_subplot(111)
    im = ax.imshow(P, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for r in range(P.shape[0]):
        for c in range(P.shape[1]):
            v = P[r, c]
            if v >= 0.5:
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="black" if v > 55 else "white")
    ax.set_xticks(range(cols), [f"{k + 1}º" for k in range(cols)], fontsize=8)
    ax.set_yticks(range(len(shown)), [f"{d.name(i)}  ({P[r, 0]:.0f}% 1º)" for r, i in enumerate(shown)], fontsize=8)
    ax.set_xlabel(f"posição no ranking ({n} sorteios de pesos Dirichlet, c = 100)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("probabilidade [%]")
    cb.ax.tick_params(labelsize=7)


def plot_tornado(fig, d: ViewData) -> None:
    t = d.topsis
    if len(t.alternatives) < 2:
        _empty(fig, "O tornado precisa de 2 perfis ou mais.", d)
        return
    tr = tornado(t, d.distance_p)
    nominal = tr["nominal"]
    rows = sorted(tr["rows"], key=lambda r: max(abs(v[0] - nominal) for v in r[1].values()))
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))
    c_minus, c_plus = d.color(1), d.color(2)
    for k, (crit, out) in enumerate(rows):
        for delta, alpha, h in ((-0.2, 0.45, 0.7), (0.2, 0.45, 0.7), (-0.1, 1.0, 0.42), (0.1, 1.0, 0.42)):
            m, lead = out[delta]
            ax.barh(k, m - nominal, left=nominal, height=h, color=c_minus if delta < 0 else c_plus, alpha=alpha)
        flips = [f"{'+' if dl > 0 else '−'}{abs(dl) * 100:.0f}%→{d.name(v[1])}" for dl, v in out.items()
                 if v[1] != tr["leader"]]
        if flips:
            ax.text(0.0, k + 0.42, "  troca: " + ", ".join(flips), transform=ax.get_yaxis_transform(), fontsize=7,
                    va="top", ha="left", color=d.warn())
    ax.axvline(nominal, color=d.text(), lw=1.2)
    lo = min(v[0] for _c, out in rows for v in out.values())
    hi = max(v[0] for _c, out in rows for v in out.values())
    pad = 0.15 * max(hi - lo, abs(nominal) * 0.05, 1e-4)
    if lo <= 0.25 * nominal:
        ax.axvline(0.0, color=d.warn(), lw=1.2, ls="--")
        ax.set_xlim(min(lo, 0.0) - pad, hi + pad)
    else:
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"nenhuma variação troca o líder (margem mínima {lo:.3f}, nominal {nominal:.3f})",
                     fontsize=8, color=d.muted(), loc="left")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlabel(f"margem do líder {d.name(tr['leader'])}: C*₁ − C*₂ (traço = nominal)")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=c_minus, label="peso −10 % (escuro) / −20 % (claro)"),
                       Patch(color=c_plus, label="peso +10 % (escuro) / +20 % (claro)")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    ax.grid(axis="y", visible=False)


def _rank_lines(ax, d: ViewData, x, ranks: Dict[str, np.ndarray], marker=None) -> None:
    top_names = [d.name(i) for i in d.top()]
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    for n, r in ranks.items():
        if n not in top_names:
            ax.plot(x, r, color=d.muted(), alpha=0.35, lw=0.9, marker=marker, ms=3)
    for k, n in enumerate(top_names):
        if n in ranks:
            ax.plot(x, ranks[n], linestyle=styles[k % 5], color=d.color(k), lw=2.0 if k == 0 else 1.4,
                    marker=marker, ms=4, label=f"{k + 1}º TOPSIS: {n}")
    m = max((np.nanmax(r) for r in ranks.values() if np.isfinite(r).any()), default=1)
    ax.set_ylim(m + 0.5, 0.5)
    ax.set_yticks(range(1, int(m) + 1))
    ax.set_ylabel("posição (1 = melhor)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_alpha_rank(fig, d: ViewData) -> None:
    names = list(d.topsis.alternatives)
    grid, ranks = alpha_rank_curves(d.result, names)
    if not ranks:
        _empty(fig, "Polares insuficientes para comparar por α.", d)
        return
    ax = fig.add_subplot(111)
    _rank_lines(ax, d, grid, ranks)
    ax.set_xlabel("α [°]  ·  posição por eficiência CL/CD naquele ângulo")


def plot_re_rank(fig, d: ViewData) -> None:
    names = list(d.topsis.alternatives)
    re_ref = 0.0
    for n in names:
        pol = d.result.polars.get(n)
        if pol is not None:
            re_ref = float(pol.metadata.get("reynolds", 0.0) or 0.0)
            if re_ref > 0:
                break
    if re_ref <= 0:
        _empty(fig, "Reynolds da análise não encontrado nas polares.", d)
        return
    key = ("re", re_ref, d.model_size)
    if key not in d.cache:
        try:
            d.cache[key] = re_rank_curves(d.result, names, re_ref, model_size=d.model_size)
        except ImportError:
            d.cache[key] = None
    data = d.cache[key]
    if data is None:
        _empty(fig, "Instale o NeuralFoil (pip install neuralfoil) para ver a estabilidade por Re.", d)
        return
    res, ranks, _ = data
    ax = fig.add_subplot(111)
    _rank_lines(ax, d, res, ranks, marker="o")
    ax.set_xscale("log")
    ax.set_xticks(res, [f"{r / 1e3:.0f}k" for r in res])
    ax.minorticks_off()
    ax.axvline(re_ref, color=d.warn(), ls="--", lw=1.0)
    ax.set_xlabel(f"Re  ·  posição por (CL/CD)máx, NeuralFoil {d.model_size} (tracejado = Re da análise)")


def plot_cp(fig, d: ViewData) -> None:
    ax = fig.add_subplot(111)
    for k, i in enumerate(d.top(min(d.top_k, 3))):
        foil = d.result.airfoils.get(d.name(i))
        if foil is None:
            continue
        sol = panel_cp(foil.coords, d.alpha_cp)
        up = np.asarray(sol.upper, bool)
        if up.size != sol.xc.size:
            up = sol.yc >= 0
        for mask, ls in ((up, "-"), (~up, "--")):
            o = np.argsort(sol.xc[mask])
            ax.plot(sol.xc[mask][o], sol.cp[mask][o], ls=ls, color=d.color(k), lw=1.6 if k == 0 else 1.2,
                    label=f"{k + 1}º {d.name(i)} (Cl={sol.cl:.2f})" if ls == "-" else None)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"x/c  ·  α = {d.alpha_cp:g}°  ·  contínua = extradorso, tracejada = intradorso")
    ax.set_ylabel("Cp (invíscido, painéis)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_polar_envelope(fig, d: ViewData) -> None:
    axes = fig.subplots(2, 2)
    (a1, a2), (a3, a4) = axes
    styles = ("-", "--", ":")
    any_data = False
    for k, i in enumerate(d.top(3)):
        arr = _polar_arrays(d.result.polars.get(d.name(i)))
        if arr is None:
            continue
        any_data = True
        a, cl, cd, cm = arr
        kw = dict(ls=styles[k], color=d.color(k), lw=1.6 if k == 0 else 1.2)
        a1.plot(a, cl, label=f"{k + 1}º {d.name(i)}", **kw)
        a2.plot(cd, cl, **kw)
        a3.plot(a, cl / np.maximum(cd, EPS), **kw)
        a4.plot(a, cm, **kw)
    if not any_data:
        fig.clear()
        _empty(fig, "Sem polares dos melhores.", d)
        return
    a1.set_xlabel("α [°]"); a1.set_ylabel("CL")
    a2.set_xlabel("CD"); a2.set_ylabel("CL")
    a3.set_xlabel("α [°]"); a3.set_ylabel("CL/CD")
    a4.set_xlabel("α [°]"); a4.set_ylabel("CM")
    for ax in (a1, a2, a3, a4):
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    a1.legend(fontsize=7, loc="lower right")


def plot_thickness_camber(fig, d: ViewData) -> None:
    a1, a2 = fig.subplots(2, 1, sharex=True)
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    for k, i in enumerate(d.top(min(d.top_k, 5))):
        foil = d.result.airfoils.get(d.name(i))
        if foil is None:
            continue
        x, t, c = thickness_camber(foil.coords)
        kw = dict(ls=styles[k % 5], color=d.color(k), lw=1.6 if k == 0 else 1.2)
        k_t = int(np.argmax(t))
        k_c = int(np.argmax(np.abs(c)))
        a1.plot(x, t, label=f"{k + 1}º {d.name(i)}: t={t[k_t] * 100:.1f}% em {x[k_t] * 100:.0f}%, "
                            f"f={c[k_c] * 100:.1f}% em {x[k_c] * 100:.0f}%", **kw)
        a2.plot(x, c, **kw)
    a1.set_ylabel("espessura t/c")
    a2.set_ylabel("arqueamento f/c")
    a2.set_xlabel("x/c")
    a1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)


#: (grupo, rótulo, função, explicação curta). A ordem é a dos menus.
VIEWS: List[Tuple[str, str, Any, str]] = [
    ("Geometria", "Sobreposição geométrica (escala real)", plot_geometry,
     "Melhores do ranking com x/c e y/c na mesma escala."),
    ("Geometria", "Frente de Pareto", plot_pareto,
     "Os dois critérios de maior peso; a linha liga os perfis que nenhum outro supera nos dois."),
    ("Decisão", "Score C* com linha de corte", plot_scores,
     "Barras azuis = vencedores; tracejado = corte do Top N; hachurado = reprovado."),
    ("Decisão", "Radar normalizado", plot_radar,
     "Cada eixo é um critério reescalado de 0 (pior do grupo) a 1 (melhor do grupo)."),
    ("Decisão", "Coordenadas paralelas", plot_parallel,
     "Todos os perfis em cinza; os melhores destacados. Linha no alto = bom naquele critério."),
    ("Decisão", "Contribuição ponderada wⱼ·scoreᵢⱼ", plot_contribution,
     "De onde vem a nota de cada perfil. O traço marca o C* real do TOPSIS para comparar."),
    ("Decisão", "Distâncias D⁺ × D⁻", plot_distances,
     "Canto superior esquerdo = longe do pior e perto do ideal. Linhas pontilhadas = C* constante."),
    ("Robustez", "Probabilidade de posição (Monte Carlo Dirichlet)", plot_dirichlet,
     "Pesos sorteados em torno dos atuais; célula = % dos sorteios em que o perfil ficou naquela posição."),
    ("Robustez", "Tornado dos pesos ±10/20 %", plot_tornado,
     "Quanto a vantagem do líder muda quando um peso varia. Se alguma barra passa do zero (tracejado), o líder troca."),
    ("Robustez", "Estabilidade do rank por α", plot_alpha_rank,
     "Posição por CL/CD em cada ângulo, das polares da seleção. Linha plana = perfil consistente."),
    ("Robustez", "Estabilidade do rank por Re", plot_re_rank,
     "Posição por (CL/CD)máx de 0,5× a 2× o Re da análise, calculada pelo NeuralFoil."),
    ("Aerodinâmica", "Comparação de Cp", plot_cp,
     "Método de painéis (invíscido): bom para comparar picos de sucção e gradiente, sem camada-limite."),
    ("Aerodinâmica", "Envelopes de polar dos Top 3", plot_polar_envelope,
     "CL×α, polar de arrasto, CL/CD×α e CM×α das polares usadas no ranking."),
    ("Aerodinâmica", "Espessura e arqueamento locais", plot_thickness_camber,
     "Distribuição ao longo da corda; a legenda traz máximos e posições."),
]

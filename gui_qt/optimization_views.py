"""Gráficos da otimização de perfis (interface PySide6).

Só leem o ``OptimizationPipelineResult`` (e, antes de rodar, a parametrização
que o otimizador montaria para o perfil da pasta). Nada aqui roda XFOIL: o Cp
é do método de painéis, como na seleção.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gui_qt.selection_views import _empty, panel_cp, thickness_camber

EPS = 1e-12

#: Ordem preferida das métricas de ganho mostradas.
GAIN_ORDER = ("CLmax", "CLref", "CDref", "CL_CDref", "CL_CDmax", "alpha_stall", "CMref", "CDmin", "payload_kg")


@dataclass
class OptViewData:
    result: Any = None
    profile: str = ""
    palette: Any = None
    alpha_cp: float = 4.0
    #: ``nome -> (airfoil, info)`` da parametrização de partida (antes de rodar).
    preview: Dict[str, Any] = field(default_factory=dict)
    objective_labels: Sequence[str] = ()

    # cores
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

    def warn(self) -> str:
        return getattr(self.palette, "warn", "#F0A030")

    def accent(self) -> str:
        return getattr(self.palette, "accent", "#1F6FB5")

    # dados
    def items(self) -> List[Any]:
        return list(getattr(self.result, "results", None) or [])

    def ordered(self) -> List[Any]:
        items = self.items()
        topsis = getattr(self.result, "topsis", None)
        if topsis is None:
            return items
        order = [str(r["profile"]) for r in topsis.ranking()]
        by = {r.profile: r for r in items}
        out = [by[n] for n in order if n in by]
        return out + [r for r in items if r.profile not in order]

    def current(self):
        for r in self.items():
            if r.profile == self.profile:
                return r
        return None


def gain_metrics(items: Sequence[Any], limit: int = 6) -> List[str]:
    keys = set()
    for r in items:
        keys |= {k for k, v in (r.gains or {}).items() if v is not None and np.isfinite(v)}
    ordered = [k for k in GAIN_ORDER if k in keys]
    return ordered[:limit]


def _need_result(fig, d: OptViewData):
    r = d.current()
    if r is None:
        _empty(fig, "Rode a otimização para ver este gráfico (ou escolha um perfil já otimizado).", d)
    return r


def _geo_axes(ax, ys) -> None:
    from matplotlib.ticker import MultipleLocator

    ax.set_xlim(-0.02, 1.02)
    if ys:
        lo = min(float(np.min(y)) for y in ys)
        hi = max(float(np.max(y)) for y in ys)
        ax.set_ylim(lo - 0.03, hi + 0.03)
    ax.set_aspect("equal", adjustable="box")
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")


# ---------------------------------------------------------------------- #
# Geometria
# ---------------------------------------------------------------------- #
def plot_shape(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    live = bool(getattr(r, "live", False))
    ax = fig.add_subplot(111)
    o, n = np.asarray(r.original.coords), np.asarray(r.optimized.coords)
    cand = getattr(r, "candidate", None) if live else None
    if cand is not None and r.stop_reason == "em andamento":
        c = np.asarray(cand.coords)
        ok = getattr(r, "candidate_feasible", True)
        ax.plot(c[:, 0], c[:, 1], color=d.color(2) if ok else d.color(4), lw=0.9, alpha=0.75, ls=":",
                label="candidato sendo avaliado" + ("" if ok else " (inviável)"))
    ax.plot(o[:, 0], o[:, 1], color=d.muted(), lw=1.4, label=f"{r.profile} (partida)")
    ax.plot(n[:, 0], n[:, 1], color=d.color(1), lw=1.8, ls="--",
            label="melhor até agora" if live and r.stop_reason == "em andamento" else "otimizado")
    # Escala fixa pela partida: o quadro não pula a cada candidato.
    ax.set_xlim(-0.02, 1.02)
    span = float(o[:, 1].max() - o[:, 1].min())
    ax.set_ylim(float(o[:, 1].min()) - 0.03 - 0.25 * span, float(o[:, 1].max()) + 0.03 + 0.25 * span)
    from matplotlib.ticker import MultipleLocator

    ax.set_aspect("equal", adjustable="box")
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    x0, t0, c0 = thickness_camber(o)
    x1, t1, c1 = thickness_camber(n)
    k0, k1 = int(np.argmax(t0)), int(np.argmax(t1))
    j0, j1 = int(np.argmax(np.abs(c0))), int(np.argmax(np.abs(c1)))
    head = f"t: {t0[k0] * 100:.1f}% → {t1[k1] * 100:.1f}%   ·   f: {c0[j0] * 100:.1f}% → {c1[j1] * 100:.1f}%"
    if live and r.stop_reason == "em andamento":
        head = (f"AO VIVO · avaliação {r.n_evaluations}"
                + (f"/{r.max_evaluations}" if r.max_evaluations else "")
                + (f" · J {r.initial_objective:.4f} → {r.best_objective:.4f}" if np.isfinite(r.best_objective) else "")
                + f" · {r.improvements} melhoria(s)   ·   " + head)
    ax.set_title(head, fontsize=8, color=d.warn() if live and r.stop_reason == "em andamento" else d.muted(),
                 loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_all_shapes(fig, d: OptViewData) -> None:
    items = [r for r in d.ordered() if getattr(r, "succeeded", True)]
    if not items:
        _empty(fig, "Nenhum perfil otimizado com sucesso ainda.", d)
        return
    ax = fig.add_subplot(111)
    styles = ("-", "--", ":", "-.", (0, (5, 1, 1, 1)))
    ys = []
    for k, r in enumerate(items[:6]):
        c = np.asarray(r.optimized.coords)
        ys.append(c[:, 1])
        ax.plot(c[:, 0], c[:, 1], ls=styles[k % 5], color=d.color(k), lw=1.8 if k == 0 else 1.3,
                label=f"{k + 1}º {r.profile} otimizado")
    _geo_axes(ax, ys)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_thickness_camber_delta(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    a1, a2 = fig.subplots(2, 1, sharex=True)
    for coords, label, col, ls in ((r.original.coords, "partida", d.muted(), "-"),
                                   (r.optimized.coords, "otimizado", d.color(1), "--")):
        x, t, c = thickness_camber(np.asarray(coords))
        a1.plot(x, t, color=col, ls=ls, lw=1.6, label=label)
        a2.plot(x, c, color=col, ls=ls, lw=1.6)
    a1.set_ylabel("espessura t/c")
    a2.set_ylabel("arqueamento f/c")
    a2.set_xlabel("x/c")
    a1.legend(fontsize=8, loc="upper right")


def _param_source(d: OptViewData):
    """(airfoil de partida, info, vetor otimizado, perfil otimizado) do perfil escolhido."""
    r = d.current()
    if r is not None and r.param_info:
        return r.original, r.param_info, r.design_vector, r.optimized
    pv = d.preview.get(d.profile)
    if pv is not None:
        return pv[0], pv[1], None, None
    return None


def plot_parameterization(fig, d: OptViewData) -> None:
    from plots.parameterization_plots import _PSI, _cst_surface, _influence_peaks
    from optimizer.geometry_parameterization import bernstein_matrix

    src = _param_source(d)
    if src is None:
        _empty(fig, "Escolha um perfil da pasta (ou rode a otimização) para ver a parametrização.", d)
        return
    airfoil, info, opt, optimized = src
    c_up, c_lo, c_opt, ink = d.color(1), d.color(2), d.color(3), d.text()
    up, lo = airfoil.surfaces()
    if info.get("kind") == "hicks_henne":
        _plot_hh(fig, d, airfoil, info, opt, optimized)
        return
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    ax = fig.add_subplot(gs[0, :])
    order = int(info["order"])
    n = order + 1
    seed = np.asarray(info["seed"], float)
    bounds = np.asarray(info["bounds"], float)
    te_half = 0.5 * float(info.get("te_thickness", 0.0))
    opt = np.asarray(opt, float) if opt is not None else None
    ax.plot(up[:, 0], up[:, 1], color=d.muted(), lw=0.9, label=".dat de partida")
    ax.plot(lo[:, 0], lo[:, 1], color=d.muted(), lw=0.9)
    ax.plot(_PSI, _cst_surface(seed[:n], order, te_half), color=ink, lw=0.8, ls=":",
            label=f"ajuste CST (RMS {float(info.get('rms', np.nan)):.1e} c)")
    ax.plot(_PSI, _cst_surface(seed[n:], order, -te_half), color=ink, lw=0.8, ls=":")
    if opt is not None:
        ax.plot(_PSI, _cst_surface(opt[:n], order, te_half), color=c_opt, lw=1.4, label="otimizado")
        ax.plot(_PSI, _cst_surface(opt[n:], order, -te_half), color=c_opt, lw=1.4)
    peaks, peak_val = _influence_peaks(order)
    for surf, sl, col, sign in (("extradorso", slice(0, n), c_up, 1), ("intradorso", slice(n, 2 * n), c_lo, -1)):
        a0 = seed[sl]
        y0 = _cst_surface(a0, order, sign * te_half, peaks)
        ax.vlines(peaks, y0 + peak_val * (bounds[sl, 0] - a0), y0 + peak_val * (bounds[sl, 1] - a0), color=col,
                  lw=3, alpha=0.3)
        ax.plot(peaks, y0, "o", mfc=getattr(d.palette, "card", "white"), mec=col, mew=1.2, ms=5,
                label=f"controle, {surf}")
        if opt is not None:
            y1 = _cst_surface(opt[sl], order, sign * te_half, peaks)
            for px, ya, yb in zip(peaks, y0, y1):
                if abs(yb - ya) > 2e-4:
                    ax.annotate("", xy=(px, yb), xytext=(px, ya), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    _geo_axes(ax, [up[:, 1], lo[:, 1]])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.05), fontsize=7, frameon=False)
    ax.set_title(f"CST ordem {order}: {2 * n} variáveis · faixa = o que cada Aᵢ pode mover dentro dos limites",
                 fontsize=8, color=d.muted(), loc="left")
    xi = np.arange(n) / order
    for k, (sl, col, name) in enumerate(((slice(0, n), c_up, "extradorso"), (slice(n, 2 * n), c_lo, "intradorso"))):
        a = fig.add_subplot(gs[1, k])
        a0 = seed[sl]
        a.plot(_PSI, bernstein_matrix(_PSI, order) @ a0, color=ink, ls=":", lw=1.0)
        a.plot(xi, a0, "o--", color=col, mfc=getattr(d.palette, "card", "white"), lw=1.0, label="partida")
        a.vlines(xi, bounds[sl, 0], bounds[sl, 1], color=col, lw=5, alpha=0.22)
        if opt is not None:
            a.plot(_PSI, bernstein_matrix(_PSI, order) @ opt[sl], color=c_opt, lw=1.6)
            a.plot(xi, opt[sl], "o-", color=col, lw=1.3, label="otimizado")
        a.set_title(f"S(ψ) e polígono, {name}", fontsize=8)
        a.set_xlabel("ψ = x/c", fontsize=8)
        a.tick_params(labelsize=7)
        a.legend(fontsize=7)


def _plot_hh(fig, d, airfoil, info, opt, optimized) -> None:
    centers = np.asarray(info["centers"], float)
    nb = int(info["n_bumps"])
    bounds = np.asarray(info["bounds"], float)
    vec = np.asarray(opt, float) if opt is not None else np.zeros(2 * nb)
    gs = fig.add_gridspec(2, 1)
    ax = fig.add_subplot(gs[0])
    up, lo = airfoil.surfaces()
    ax.plot(up[:, 0], up[:, 1], color=d.muted(), lw=1.0, label="partida")
    ax.plot(lo[:, 0], lo[:, 1], color=d.muted(), lw=1.0)
    if optimized is not None:
        ou, ol = optimized.surfaces()
        ax.plot(ou[:, 0], ou[:, 1], color=d.color(3), lw=1.4, label="otimizado")
        ax.plot(ol[:, 0], ol[:, 1], color=d.color(3), lw=1.4)
    for surf, part, col in (("extradorso", up, d.color(1)), ("intradorso", lo, d.color(2))):
        o = np.argsort(part[:, 0])
        ax.plot(centers, np.interp(centers, part[o, 0], part[o, 1]), "s", mfc="none", mec=col, ms=5,
                label=f"centros, {surf}")
    _geo_axes(ax, [up[:, 1], lo[:, 1]])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.05), fontsize=7, frameon=False)
    a = fig.add_subplot(gs[1])
    a.vlines(centers, bounds[:nb, 0], bounds[:nb, 1], color=d.muted(), lw=6, alpha=0.25, label="limites")
    a.plot(centers - 0.006, vec[:nb], "o", color=d.color(1), label="extradorso")
    a.plot(centers + 0.006, vec[nb:], "s", color=d.color(2), label="intradorso")
    a.axhline(0, color=d.muted(), lw=0.7)
    a.set_xlabel("x/c")
    a.set_ylabel("amplitude [c]")
    a.set_title(f"Hicks-Henne: {nb} bolhas por superfície", fontsize=8)
    a.legend(fontsize=7)


# ---------------------------------------------------------------------- #
# Desempenho
# ---------------------------------------------------------------------- #
def _polar(p):
    if p is None or getattr(p, "status", "ok") == "failed":
        return None
    a = np.asarray(p.data.get("alpha", []), float)
    if a.size < 2:
        return None
    o = np.argsort(a)
    cl = np.asarray(p.data["CL"], float)[o]
    cd = np.asarray(p.data["CD"], float)[o]
    cm = np.asarray(p.data.get("CM", np.full(a.size, np.nan)), float)[o]
    return a[o], cl, cd, cm


def plot_polars(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    axes = fig.subplots(2, 2)
    (a1, a2), (a3, a4) = axes
    drawn = False
    for pol, label, col, ls in ((r.original_polar, "partida", d.muted(), "-"),
                                (r.optimized_polar, "otimizado", d.color(1), "--")):
        arr = _polar(pol)
        if arr is None:
            continue
        drawn = True
        a, cl, cd, cm = arr
        kw = dict(color=col, ls=ls, lw=1.6)
        a1.plot(a, cl, label=label, **kw)
        a2.plot(cd, cl, **kw)
        a3.plot(a, cl / np.maximum(cd, EPS), **kw)
        a4.plot(a, cm, **kw)
    if not drawn:
        fig.clear()
        _empty(fig, "As polares não foram guardadas neste resultado.", d)
        return
    for ax, xl, yl in ((a1, "α [°]", "CL"), (a2, "CD", "CL"), (a3, "α [°]", "CL/CD"), (a4, "α [°]", "CM")):
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.tick_params(labelsize=7)
    a1.legend(fontsize=7, loc="lower right")


def plot_cp(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    ax = fig.add_subplot(111)
    for coords, label, col, lw in ((r.original.coords, "partida", d.muted(), 1.3),
                                   (r.optimized.coords, "otimizado", d.color(1), 1.7)):
        sol = panel_cp(coords, d.alpha_cp)
        up = np.asarray(sol.upper, bool)
        if up.size != sol.xc.size:
            up = sol.yc >= 0
        for mask, ls in ((up, "-"), (~up, "--")):
            o = np.argsort(sol.xc[mask])
            ax.plot(sol.xc[mask][o], sol.cp[mask][o], ls=ls, color=col, lw=lw,
                    label=f"{label} (Cl={sol.cl:.2f})" if ls == "-" else None)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"x/c  ·  α = {d.alpha_cp:g}°  ·  contínua = extradorso, tracejada = intradorso")
    ax.set_ylabel("Cp (invíscido, painéis)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_gains(fig, d: OptViewData) -> None:
    items = [r for r in d.ordered() if getattr(r, "succeeded", True)]
    if not items:
        _empty(fig, "Nenhum perfil otimizado com sucesso ainda.", d)
        return
    metrics = gain_metrics(items)
    if not metrics:
        _empty(fig, "Sem ganhos calculados.", d)
        return
    ax = fig.add_subplot(111)
    y = np.arange(len(metrics))
    h = 0.8 / len(items)
    for k, r in enumerate(items[:6]):
        vals = [float(r.gains.get(m, np.nan)) for m in metrics]
        bars = ax.barh(y + (k - (len(items[:6]) - 1) / 2) * h, vals, height=h * 0.92, color=d.color(k),
                       label=r.profile, edgecolor=getattr(d.palette, "card", "white"), linewidth=0.5)
        if r.profile == d.profile:
            for b in bars:
                b.set_hatch("///")
    ax.axvline(0, color=d.text(), lw=0.9)
    ax.set_yticks(y, metrics, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("ganho [%] (positivo = melhora, já no sentido da métrica)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False,
              title="hachurado = perfil escolhido", title_fontsize=7)


def plot_cases(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    cs = getattr(r, "case_summary", None)
    if not cs or not cs.get("otimizado"):
        _empty(fig, "Sem casos extras: ligue a otimização robusta ou os vários pontos de projeto.", d)
        return
    cases = list(cs["otimizado"].keys())
    metrics = [m for m in GAIN_ORDER if any(m in (cs["otimizado"].get(c) or {}) for c in cases)][:4]
    if not metrics:
        _empty(fig, "Casos sem métricas comparáveis.", d)
        return
    axes = fig.subplots(1, len(metrics))
    axes = np.atleast_1d(axes)
    x = np.arange(len(cases))
    for ax, m in zip(axes, metrics):
        o = [float((cs.get("original", {}).get(c) or {}).get(m, np.nan)) for c in cases]
        n = [float((cs["otimizado"].get(c) or {}).get(m, np.nan)) for c in cases]
        ax.bar(x - 0.2, o, 0.38, color=d.muted(), label="partida")
        ax.bar(x + 0.2, n, 0.38, color=d.color(1), label="otimizado")
        ax.set_xticks(x, cases, rotation=25, ha="right", fontsize=7)
        ax.set_title(m, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=7)


def plot_final_ranking(fig, d: OptViewData) -> None:
    t = getattr(d.result, "topsis", None)
    if t is None:
        _empty(fig, "O ranking final aparece quando mais de um perfil é otimizado.", d)
        return
    rows = t.ranking()
    ax = fig.add_subplot(111)
    names = [str(r["profile"]) for r in rows]
    s = [float(r["topsis_score"]) for r in rows]
    y = np.arange(len(rows))
    cols = [d.accent() if n == d.profile else d.color(1) for n in names]
    ax.barh(y, s, color=cols, height=0.65 if len(rows) > 3 else 0.4)
    for k, v in enumerate(s):
        ax.text(v + 0.01, k, f"{v:.3f}", va="center", fontsize=8, color=d.text())
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    mode = {"absolute": "valores absolutos", "relative_gain": "ganhos relativos", "hybrid": "híbrido"}
    ax.set_xlabel(f"C* do TOPSIS entre os otimizados (modo {mode.get(getattr(d.result, 'ranking_mode', ''), '?')})")
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------- #
# Convergência
# ---------------------------------------------------------------------- #
def plot_convergence(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    if not r.history:
        _empty(fig, "Sem histórico de avaliações.", d)
        return
    ax = fig.add_subplot(111)
    idx = np.array([h.index for h in r.history])
    val = np.array([h.objective for h in r.history], float)
    feas = np.array([h.feasible for h in r.history], bool)
    fin = val[np.isfinite(val)]
    if fin.size:
        hi = float(np.percentile(fin, 90))
        lo = float(np.min(fin))
        m = max(abs(hi - lo) * 0.15, 1e-3)
        ax.set_ylim(lo - m, hi + m)
    ax.scatter(idx[feas], val[feas], s=10, color=d.color(1), alpha=0.5, label="viáveis")
    if np.any(~feas):
        ax.scatter(idx[~feas], val[~feas], s=12, marker="x", color=d.color(4), alpha=0.45,
                   label="inviáveis / sem convergência")
    bi, bc = r.objective_curve()
    ax.plot(bi, bc, color=d.warn(), lw=2.0, label="melhor acumulado")
    if np.isfinite(r.initial_objective):
        ax.axhline(r.initial_objective, color=d.muted(), ls="--", lw=1.0, label="perfil de partida")
    if getattr(r, "live", False) and r.stop_reason == "em andamento":
        ax.set_xlabel(f"avaliação  ·  {r.n_evaluations}"
                      + (f" de até {r.max_evaluations}" if r.max_evaluations else "")
                      + f" em {r.elapsed:.0f} s  ·  AO VIVO")
        if r.max_evaluations:
            ax.set_xlim(0, max(r.max_evaluations, r.n_evaluations) * 1.02)
    else:
        ax.set_xlabel(f"avaliação  ·  {r.n_evaluations} avaliações em {r.elapsed:.0f} s  ·  "
                      f"parada: {r.stop_reason or '—'}")
    ax.set_ylabel("J (minimizar)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def _objective_pair(r, d: OptViewData) -> List[str]:
    keys = [k for k in d.objective_labels]
    hist_keys = set()
    for h in r.history[:50]:
        hist_keys |= set(h.metrics or {})
    keys = [k for k in keys if k in hist_keys]
    for k in GAIN_ORDER:
        if len(keys) >= 2:
            break
        if k in hist_keys and k not in keys:
            keys.append(k)
    return keys[:2]


def plot_search_space(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    pair = _objective_pair(r, d) if r.history else []
    if len(pair) < 2:
        _empty(fig, "O histórico não guarda duas métricas para cruzar.", d)
        return
    mx, my = pair
    pts = [(h.index, (h.metrics or {}).get(mx), (h.metrics or {}).get(my), h.feasible) for h in r.history]
    pts = [p for p in pts if p[1] is not None and p[2] is not None and np.isfinite(p[1]) and np.isfinite(p[2])]
    if not pts:
        _empty(fig, "Sem avaliações com essas métricas.", d)
        return
    arr = np.array([(p[0], p[1], p[2]) for p in pts], float)
    feas = np.array([p[3] for p in pts], bool)
    ax = fig.add_subplot(111)
    sc = ax.scatter(arr[feas, 1], arr[feas, 2], c=arr[feas, 0], cmap="viridis", s=12, alpha=0.75)
    if np.any(~feas):
        ax.scatter(arr[~feas, 1], arr[~feas, 2], marker="x", s=10, color=d.muted(), alpha=0.5, label="inviáveis")
    om, nm = r.original_metrics or {}, r.optimized_metrics or {}
    if mx in om and my in om:
        ax.scatter([om[mx]], [om[my]], marker="s", s=70, color=d.text(), label="partida", zorder=5)
    if mx in nm and my in nm:
        ax.scatter([nm[mx]], [nm[my]], marker="*", s=140, color=d.warn(), label="otimizado", zorder=6)
    ax.set_xlabel(mx)
    ax.set_ylabel(my)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("nº da avaliação")
    cb.ax.tick_params(labelsize=7)
    ax.legend(loc="best", fontsize=8)


def plot_pareto(fig, d: OptViewData) -> None:
    r = _need_result(fig, d)
    if r is None:
        return
    front = getattr(r, "pareto_front", None) or []
    if not front:
        _empty(fig, "A fronteira de Pareto só existe com o algoritmo NSGA-II.", d)
        return
    obj = np.array([s.objectives for s in front], float)
    if obj.shape[1] < 2:
        _empty(fig, "A fronteira precisa de 2 objetivos ou mais.", d)
        return
    labels = list(d.objective_labels) + [f"objetivo {k + 1}" for k in range(obj.shape[1])]
    ax = fig.add_subplot(111)
    x, y = -obj[:, 0] * 100, -obj[:, 1] * 100
    o = np.argsort(x)
    ax.plot(x[o], y[o], color=d.color(1), lw=1.0, alpha=0.6)
    ax.scatter(x, y, s=30, color=d.color(1), zorder=3, label=f"{len(front)} soluções não dominadas")
    ax.axhline(0, color=d.muted(), ls=":", lw=0.8)
    ax.axvline(0, color=d.muted(), ls=":", lw=0.8)
    ax.set_xlabel(f"melhoria em {labels[0]} [%]")
    ax.set_ylabel(f"melhoria em {labels[1]} [%]")
    ax.legend(fontsize=8)


#: (grupo, rótulo, função, explicação). ``True`` no 5º campo = usa o perfil escolhido.
VIEWS = [
    ("Geometria", "Partida × otimizado (escala real)", plot_shape,
     "Forma do perfil escolhido antes e depois, com x/c e y/c na mesma escala."),
    ("Geometria", "Espessura e arqueamento locais", plot_thickness_camber_delta,
     "Onde a otimização tirou ou pôs espessura e arqueamento ao longo da corda."),
    ("Geometria", "Parametrização e pontos de controle", plot_parameterization,
     "Variáveis que o otimizador mexe. Funciona antes de rodar: escolha o perfil no canto."),
    ("Geometria", "Todos os otimizados sobrepostos", plot_all_shapes,
     "Os perfis otimizados na ordem do ranking final."),
    ("Desempenho", "Polares partida × otimizado", plot_polars,
     "CL×α, polar de arrasto, CL/CD×α e CM×α do avaliador usado na otimização."),
    ("Desempenho", "Comparação de Cp", plot_cp,
     "Método de painéis (invíscido): mostra como mudaram os picos de sucção e a recuperação de pressão."),
    ("Desempenho", "Ganhos por métrica", plot_gains,
     "Ganho percentual de cada perfil; positivo é sempre melhora (arrasto que cai conta como ganho)."),
    ("Desempenho", "Pontos de projeto e defeitos", plot_cases,
     "Métricas em cada Reynolds e em cada defeito de fabricação, antes e depois."),
    ("Desempenho", "Ranking final (C*)", plot_final_ranking,
     "TOPSIS entre os perfis otimizados, no modo escolhido em Critérios de parada."),
    ("Convergência", "Função objetivo J", plot_convergence,
     "Cada ponto é uma avaliação; a linha é o melhor até ali. Linha plana no fim = convergiu ou parou por estagnação."),
    ("Convergência", "Espaço de busca", plot_search_space,
     "Avaliações no plano dos dois primeiros objetivos, coloridas pela ordem: mostra para onde a busca andou."),
    ("Convergência", "Fronteira de Pareto (NSGA-II)", plot_pareto,
     "Trocas entre os dois primeiros objetivos; só existe com o NSGA-II."),
]

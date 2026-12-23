"""Gráficos de diagnóstico do TOPSIS (gui_qt.selection_views), sem abrir janela."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

from core.config import TopsisConfig  # noqa: E402
from gui_qt import selection_views as sv  # noqa: E402
from topsis.metrics import DecisionMatrix  # noqa: E402
from topsis.topsis import run_topsis  # noqa: E402
from xfoil.geometry import Airfoil  # noqa: E402
from xfoil.polar import Polar  # noqa: E402

CODES = ("2412", "4412", "6409", "0012", "4415")


def _result():
    rng = np.random.default_rng(1)
    raw = np.column_stack([rng.uniform(1.2, 1.8, 5), rng.uniform(0.006, 0.012, 5), rng.uniform(30, 60, 5)])
    names = [f"NACA{c}" for c in CODES]
    m = DecisionMatrix(alternatives=names, criteria=["CLmax", "CDref", "CL_CDref"], raw=raw, effective=raw.copy(),
                       directions=["benefit", "cost", "benefit"], specs={}, feasible=np.ones(5, bool),
                       penalties=np.ones(5))
    t = run_topsis(m, TopsisConfig(), weights=[0.4, 0.2, 0.4])
    airfoils = {n: Airfoil.naca4(c) for n, c in zip(names, CODES)}
    a = np.arange(-4, 14.1, 0.5)
    polars = {}
    for k, n in enumerate(names):
        cl = 0.1 * (a + 2 + k * 0.3)
        cd = 0.008 + 0.0004 * (a - k) ** 2 / 10
        polars[n] = Polar(name=n, data={"alpha": a, "CL": cl, "CD": cd, "CM": -0.05 - 0.01 * k + 0 * a},
                          metadata={"reynolds": 3e5})
    return SimpleNamespace(topsis=t, airfoils=airfoils, polars=polars, winners=t.top_n(2))


def test_rescore_reproduces_topsis():
    r = _result()
    s = sv.rescore(r.topsis, r.topsis.weights, 2.0)
    assert np.allclose(s, r.topsis.scores)


def test_good_scores_orientation():
    r = _result()
    g = sv.good_scores(r.topsis)
    raw = r.topsis.raw_matrix
    assert g[np.argmax(raw[:, 0]), 0] == pytest.approx(1.0)
    assert g[np.argmin(raw[:, 1]), 1] == pytest.approx(1.0)  # custo: menor = melhor


def test_dirichlet_counts_and_tornado():
    r = _result()
    counts, n = sv.dirichlet_positions(r.topsis, samples=200)
    assert counts.sum(axis=1).tolist() == [200] * 5 and counts.sum(axis=0).tolist() == [200] * 5
    tr = sv.tornado(r.topsis)
    assert tr["nominal"] > 0 and len(tr["rows"]) == 3


def test_thickness_camber_naca():
    x, t, c = sv.thickness_camber(Airfoil.naca4("4412").coords)
    assert t.max() == pytest.approx(0.12, abs=0.004)
    assert c.max() == pytest.approx(0.04, abs=0.003)
    assert x[np.argmax(c)] == pytest.approx(0.4, abs=0.05)


def test_alpha_rank_curves():
    r = _result()
    grid, ranks = sv.alpha_rank_curves(r, list(r.polars))
    assert len(grid) > 10 and set(ranks) == set(r.polars)
    col = np.array([ranks[n][5] for n in ranks])
    assert sorted(col.tolist()) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("view", [v for v in sv.VIEWS if v[2] is not sv.plot_re_rank], ids=lambda v: v[1])
def test_every_view_draws(view):
    d = sv.ViewData(result=_result(), top_k=3)
    fig = Figure()
    view[2](fig, d)
    assert fig.axes
    fig.canvas.draw() if hasattr(fig.canvas, "draw") else None

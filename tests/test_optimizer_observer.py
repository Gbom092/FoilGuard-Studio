"""O observador da otimização (perfil ao vivo na interface) não muda o resultado."""

import numpy as np
import pytest

from core.config import AppConfig, ObjectiveTerm
from optimizer.optimizer import ProfileOptimizer
from xfoil.geometry import Airfoil
from xfoil.polar import Polar


class FakeRunner:
    def run(self, request, use_cache=True):
        foil = request.airfoil
        a = np.arange(-4.0, 16.01, 0.5)
        a0 = -2.0 - 60 * foil.max_camber()
        cl = np.minimum(0.105 * (a - a0), 1.2 + 4 * foil.max_camber() - 0.01 * np.maximum(a - 12, 0) ** 2)
        cd = 0.008 + 0.01 * cl ** 2 + 0.2 * abs(foil.max_thickness() - 0.12)
        data = {"alpha": a, "CL": cl, "CD": cd, "CDp": cd * 0.5, "CM": np.full_like(a, -0.08),
                "Top_Xtr": np.full_like(a, 0.5), "Bot_Xtr": np.full_like(a, 0.9)}
        return Polar(name=request.label, data=data, metadata={}, status="ok")


def _config():
    cfg = AppConfig()
    cfg.optimizer.objectives = [ObjectiveTerm("CLmax", "maximize", 0.6), ObjectiveTerm("CDref", "minimize", 0.4)]
    cfg.optimizer.max_iterations = 4
    cfg.optimizer.population_size = 3
    cfg.optimizer.prefilter.enabled = False
    return cfg


def test_observer_sees_every_candidate_and_changes_nothing():
    foil = Airfoil.naca4("4412")
    plain = ProfileOptimizer(_config(), FakeRunner()).optimize(foil)
    events = []
    watched = ProfileOptimizer(_config(), FakeRunner(), observer=lambda e, d: events.append((e, d))).optimize(foil)

    assert watched.best_objective == pytest.approx(plain.best_objective)
    assert np.allclose(watched.optimized.coords, plain.optimized.coords)
    assert events[0][0] == "start" and events[0][1]["profile"] == foil.name
    evals = [d for e, d in events if e == "eval"]
    assert len(evals) == watched.n_evaluations
    best = [d for d in evals if d["improved"]][-1]
    assert best["value"] == pytest.approx(watched.best_objective)


def test_observer_errors_do_not_stop_the_search():
    def boom(_e, _d):
        raise RuntimeError("tela fechada")

    res = ProfileOptimizer(_config(), FakeRunner(), observer=boom).optimize(Airfoil.naca4("2412"))
    assert res.n_evaluations > 1


def test_live_state_follows_events():
    from gui_qt.live import LiveOptimization

    live = LiveOptimization()
    ProfileOptimizer(_config(), FakeRunner(), observer=live.push).optimize(Airfoil.naca4("4412"))
    _v, snap = live.snapshot()
    item = snap.results[0]
    assert item.n_evaluations == len(item.history) > 1
    idx, curve = item.objective_curve()
    assert np.all(np.diff(curve) <= 1e-12)

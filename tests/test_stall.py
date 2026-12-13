"""Progressão do estol pelo método da seção crítica."""

from __future__ import annotations

import math

import numpy as np
import pytest



def _plane(taper=1.0, washout=0.0):
    """Asa reta de perfil único; afilamento forte leva o estol para a ponta."""
    from aircraft.geometry import Aircraft, LiftingSurface, Section

    c = 0.30
    wing = LiftingSurface("asa", "wing", [Section(0.0, c, 0.0, 0.0, airfoil="NACA2412"),
                                         Section(1.0, c * taper, 0.25 * c * (1 - taper), washout,
                                                 airfoil="NACA2412")], n_span=20, n_chord=4)
    tail = LiftingSurface("profundor", "htail", [Section(0.0, 0.16, airfoil="NACA2412"),
                                                 Section(0.3, 0.12, airfoil="NACA2412")],
                          position=(0.9, 0.0, 0.05), n_span=6, n_chord=3)
    plane = Aircraft(name="teste", surfaces=[wing, tail], cg_x=0.08)
    plane.validate()
    return plane


_CACHE: dict = {}


@pytest.fixture
def runs(tmp_path_factory, config, profiles_folder):
    """Roda a pipeline com o XFOIL de teste para três asas (uma vez por módulo)."""
    from pipelines.context import build_context
    from pipelines.stall import run_stall

    if _CACHE:
        return _CACHE
    folder = profiles_folder
    config.performance.analysis3d.n_reynolds = 1
    st = config.performance.stall
    st.sweep_step_deg, st.sweep_beyond_deg = 1.0, 6.0
    st.washout_max_deg, st.washout_step_deg = -4.0, 2.0
    out = {}
    for key, plane in (("base", _plane()), ("tapered", _plane(0.3)), ("washout", _plane(0.3, -4.0))):
        ctx = build_context(config, root=tmp_path_factory.mktemp(key))
        out[key] = run_stall(ctx, plane, folder, generate_report=(key == "base"))
    _CACHE.update(out)
    return out


def test_classic_onset_is_where_cl_touches_clmax(runs):
    res = runs["base"].result
    assert math.isfinite(res.alpha_onset) and res.alpha_onset > 0
    crit = min(res.strips, key=lambda s: s.alpha_stall_linear)
    assert crit.alpha_stall_linear == pytest.approx(res.alpha_onset)
    cl = crit.cl0 + crit.cl_slope * res.alpha_onset
    assert cl == pytest.approx(crit.cl_max, rel=1e-6)
    # Nenhuma outra faixa passou do clmax nesse ângulo.
    for s in res.strips:
        assert s.cl0 + s.cl_slope * res.alpha_onset <= s.cl_max + 1e-6
    assert res.cl_max_linear == pytest.approx(res.cl0 + res.cl_alpha * res.alpha_onset)


def test_taper_moves_stall_out_and_washout_brings_it_back(runs):
    base, tapered, washed = (runs[k].result for k in ("base", "tapered", "washout"))
    assert tapered.onset_rel > base.onset_rel
    assert washed.onset_rel < tapered.onset_rel
    # Com a ponta crítica, o washout atrasa o início e aqui até sobe o CLmax.
    assert washed.alpha_onset > tapered.alpha_onset


def test_nonlinear_progression(runs):
    res = runs["base"].result
    assert res.alphas.size > 3
    assert np.all(np.diff(res.stalled_fraction) >= -1e-9)
    assert res.stalled_fraction[-1] > res.stalled_fraction[0]
    assert res.alpha_onset_nonlinear >= res.alphas[0]
    assert np.nanmax(res.cl_nonlinear) <= np.nanmax(res.cl_linear_curve) + 1e-6


def test_washout_study_monotonic(runs):
    w = runs["tapered"].result.washout
    assert [c.twist_tip for c in w] == [0.0, -2.0, -4.0]
    assert w[-1].onset_rel <= w[0].onset_rel
    assert w[-1].alpha_onset > w[0].alpha_onset


def test_outputs(runs):
    out = runs["base"].outputs
    assert out["report"][0].is_file()
    html = out["report"][0].read_text(encoding="utf-8")
    assert "seção crítica" in html
    assert out["tables"]

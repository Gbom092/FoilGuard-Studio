"""Aferições do VLM depois da auditoria (dez/2026)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import Aircraft, LiftingSurface, Section, SURFACE_WING, example_aircraft
from aircraft.mesh import build_mesh
from aircraft.strip import SectionData, SectionPolar, SectionPolarBank
from aircraft.vlm import VLMSolver
from core.config import Analysis3DConfig


def _rect(ar=6.0, ns=16, nc=6, c=0.3):
    b2 = ar * c / 2
    w = LiftingSurface("w", SURFACE_WING, [Section(0.0, c), Section(b2, c)], n_span=ns, n_chord=nc)
    return Aircraft(surfaces=[w], cg_x=0.25 * c)


def _solver(ac, **kw):
    m = build_mesh(ac)
    return VLMSolver(m, ac.reference_area, ac.reference_chord, ac.reference_span,
                     cg=(ac.cg_x, 0.0, ac.cg_z), **kw)


def test_oswald_nao_passa_de_um_na_asa_retangular():
    """Antes: e = 1,08 com 16 faixas (impossível); Trefftz discreto agora."""
    for ns, nc in ((16, 6), (32, 8)):
        sol = _solver(_rect(ns=ns, nc=nc)).solve(4.0)
        assert 0.9 < sol.oswald < 1.02


def test_inclinacao_nao_cresce_com_alfa():
    """Ramos livres pela superfície até o bordo de fuga: CL linear em α."""
    s = _solver(_rect())
    slopes = [s.solve(a).cl / math.radians(a) for a in (2.0, 8.0, 12.0)]
    assert max(slopes) - min(slopes) < 0.03
    assert 4.2 < slopes[0] < 4.5          # AR 6 retangular (superfície sustentadora)


@pytest.mark.parametrize("hb, ref", [(0.1, 0.513), (0.2, 0.707), (0.4, 0.876)])
def test_efeito_solo_segue_a_formula_de_prandtl(hb, ref):
    """φ = 1 − exp(−2,48 (2h/b)^0,768): redução do arrasto induzido em solo."""
    ac = _rect(ns=24)
    free = _solver(ac).solve(4.0)
    ground = _solver(ac, ground_height=hb * ac.reference_span).solve(4.0)
    ratio = (ground.cdi / ground.cl ** 2) / (free.cdi / free.cl ** 2)
    assert ratio == pytest.approx(ref, abs=0.04)


def _bank():
    def polar(name, a0, clmax, astall):
        al = np.arange(-8.0, astall + 0.01, 0.5)
        lin = 0.105 * (al - a0)
        cl = np.array([min(l, clmax - 0.006 * (astall - a) ** 2) if a > astall - 6 else l
                       for a, l in zip(al, lin)])
        cd = 0.01 + 0.01 * (cl - 0.4) ** 2
        return SectionData(name, [SectionPolar(name, 2e5, cl, cd, np.full_like(cl, -0.08),
                                               float(cl.max()), float(cl.min()), al)])
    return SectionPolarBank({"NACA4412": polar("NACA4412", -3.0, 1.4, 12.0),
                             "NACA0009": polar("NACA0009", 0.0, 1.0, 10.0)})


def test_sustentacao_nao_linear_satura_no_clmax():
    ac = example_aircraft("NACA4412")
    lin = AircraftAnalyzer(ac, _bank(), Analysis3DConfig(alpha_min=0, alpha_max=18, alpha_step=2,
                                                         nonlinear_lift=False)).run()
    nl = AircraftAnalyzer(ac, _bank(), Analysis3DConfig(alpha_min=0, alpha_max=18, alpha_step=2,
                                                        nonlinear_lift=True)).run()
    cl_lin = np.array([p.cl for p in lin.points])
    cl_nl = np.array([p.cl for p in nl.points])
    # A curva não linear curva para baixo e fica abaixo da linear no fim.
    assert cl_nl[-1] < cl_lin[-1] - 0.2
    # Com o pós-estol de Viterna a curva tem pico e cai depois dele.
    peak = int(np.argmax(cl_nl))
    assert 0 < peak < len(cl_nl) - 1
    assert np.all(np.diff(cl_nl[:peak + 1]) > -1e-6)
    # (com o vortex lattice de Lan o patamar depois do pico é mais plano)
    assert cl_nl[-1] < cl_nl[peak]
    # Cada faixa com polar respeita o clmax dela.
    for strip in nl.points[-1].strips:
        if math.isfinite(strip.cl_max):
            assert strip.cl <= strip.cl_max + 1e-3
    assert math.isfinite(nl.stall_alpha)


def test_patamar_mantem_curva_monotona():
    ac = example_aircraft("NACA4412")
    nl = AircraftAnalyzer(ac, _bank(), Analysis3DConfig(alpha_min=0, alpha_max=18, alpha_step=2,
                                                        nonlinear_lift=True, post_stall="patamar")).run()
    cl_nl = np.array([p.cl for p in nl.points])
    assert np.all(np.diff(cl_nl) > -1e-6)


def test_viterna_continua_e_cai():
    p = _bank().data["NACA4412"].polars[0]
    p.cd_max = 1.11 + 0.018 * 8.0
    a_end = float(p.alpha[-1])
    before = p.cl_at_alpha(a_end - 1e-3)
    after = p.cl_at_alpha(a_end + 1e-3)
    assert abs(after - before) < 5e-3
    far = [p.cl_at_alpha(a) for a in (a_end + 10, a_end + 25, 45.0)]
    assert far[0] < before and far[-1] < far[0] + 0.3
    assert 0.6 < p.cl_at_alpha(45.0) < 1.4
    assert p.cd_at_alpha(60.0) > 0.8


def test_malha_aumenta_corda_antes_de_cortar_faixas(caplog):
    from aircraft.mesh import _limited_span_panels, MAX_PANEL_ASPECT
    wing = example_aircraft("NACA4412").wing
    wing.n_span, wing.n_chord = 60, 4
    with caplog.at_level("WARNING"):
        n_span, n_chord = _limited_span_panels(wing)
    assert n_span == 60 and n_chord > 4
    assert not any("Usando" in r.message for r in caplog.records)
    chord = float(np.mean([s.chord for s in wing.sections]))
    narrow = float(np.min(np.diff(wing.span_stations(60))))
    assert chord / n_chord / narrow <= MAX_PANEL_ASPECT + 1e-9


def test_numba_igual_ao_numpy():
    from aircraft import vlm
    from aircraft.mesh import build_mesh
    from aircraft.vlm_kernels import HAS_NUMBA, horseshoe_velocity_fast
    if not HAS_NUMBA:
        import pytest
        pytest.skip("numba ausente")
    m = build_mesh(example_aircraft("NACA4412"))
    u = np.array([math.cos(0.2), 0.0, math.sin(0.2)])
    for core in (0.0, 1e-3):
        for trails in ((m.trail_a, m.trail_b), (None, None)):
            a = vlm._horseshoe_velocity_numpy(m.control, m.vortex_a, m.vortex_b, u, core, *trails)
            b = horseshoe_velocity_fast(m.control, m.vortex_a, m.vortex_b, u, core, *trails)
            assert np.allclose(a, b, rtol=1e-10, atol=1e-12 * np.max(np.abs(a)))

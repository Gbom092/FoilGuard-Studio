"""Esteira da hélice, build-up de arrasto, polar de arrasto e momento de charneira."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AeroPoint, AircraftAnalyzer, AircraftPolar
from aircraft.drag_buildup import (body_form_factor, cf_laminar, cf_mixed, cf_turbulent, legacy_parasite,
                                   parasite_buildup, parasite_for_analysis)
from aircraft.drag_polar import analyze_drag_polar
from aircraft.geometry import example_aircraft
from aircraft.hinge import NM_TO_KGFCM, analyze_hinge
from aircraft.slipstream import Propeller, propellers_from_config
from core.config import Analysis3DConfig, AppConfig, DragConfig, HingeConfig, SlipstreamConfig
from tests.test_controls import plane_with_controls


# --------------------------------------------------------------------------- #
# Esteira
# --------------------------------------------------------------------------- #

def test_disco_atuador_quantidade_de_movimento():
    p = Propeller(0.0, 0.0, 0.0, 0.4, 25.0, 12.0)
    vi = p.induced_velocity()
    assert 2 * p.density * p.disk_area * vi * (p.speed + vi) == pytest.approx(25.0, rel=1e-10)
    far = p.velocity(np.array([[50.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-50.0, 0.0, 0.0], [0.5, 0.0, 1.0]]))
    assert far[0, 0] == pytest.approx(2 * vi / 12.0, rel=1e-3)     # longe atrás: 2 v_i
    assert far[1, 0] == pytest.approx(vi / 12.0, rel=1e-6)         # no disco: v_i
    assert abs(far[2, 0]) < 1e-3 and abs(far[3, 0]) < 1e-6        # à frente e fora do tubo


def test_swirl_horario_desce_do_lado_direito():
    p = Propeller(0.0, 0.0, 0.0, 0.4, 25.0, 12.0, rpm=7000, clockwise=True)
    v = p.velocity(np.array([[0.3, 0.12, 0.0], [0.3, -0.12, 0.0], [0.3, 0.0, 0.12]]))
    assert v[0, 2] < 0 < v[1, 2]       # direita desce, esquerda sobe
    assert v[2, 1] > 0                 # em cima vai para a direita
    q = Propeller(0.0, 0.0, 0.0, 0.4, 25.0, 12.0, rpm=7000, clockwise=False)
    assert q.velocity(np.array([[0.3, 0.12, 0.0]]))[0, 2] > 0


def test_config_monta_helices():
    cfg = SlipstreamConfig(enabled=True, diameter_m=0.36, thrust_n=20.0, count=2, y_m=0.4,
                           counter_rotating=True)
    props = propellers_from_config(cfg, aircraft=example_aircraft(), speed=10.0)
    assert len(props) == 2 and props[1].y == -0.4 and props[0].clockwise != props[1].clockwise
    assert math.isfinite(props[0].recovery_x)
    assert propellers_from_config(SlipstreamConfig(enabled=False)) == []


def test_helice_aumenta_sustentacao_e_q_local():
    ac = example_aircraft()
    cfg = Analysis3DConfig(viscous=False, nonlinear_lift=False)
    p = Propeller(-0.15, 0.0, 0.0, 0.36, 30.0, 10.0)
    off = AircraftAnalyzer(ac, None, cfg).evaluate(4.0)
    on_an = AircraftAnalyzer(ac, None, cfg, propellers=[p])
    on = on_an.evaluate(4.0)
    assert on.cl > off.cl * 1.1
    q = [s.q_ratio for s in on.strips]
    assert max(q) > 2.0 and min(q) == pytest.approx(1.0, abs=1e-3)


def test_campo_proximo_igual_trefftz_sem_helice():
    ac = example_aircraft()
    an = AircraftAnalyzer(ac, None, Analysis3DConfig(viscous=False, nonlinear_lift=False))
    sol = an.solver.solve(6.0)
    a = math.radians(6.0)
    u = np.array([math.cos(a), 0.0, math.sin(a)])
    near = an.solver._near_field_cdi(sol.gamma, u, u)
    assert near == pytest.approx(sol.cdi, rel=0.05)


# --------------------------------------------------------------------------- #
# Build-up
# --------------------------------------------------------------------------- #

def test_atrito_de_placa_plana():
    assert cf_laminar(1e6) == pytest.approx(1.328e-3, rel=1e-6)
    assert cf_turbulent(1e7) == pytest.approx(0.455 / 7 ** 2.58, rel=1e-9)
    assert cf_mixed(1e6, 0.0) == pytest.approx(cf_turbulent(1e6))
    assert cf_laminar(1e6) < cf_mixed(1e6, 0.5) < cf_turbulent(1e6)
    assert cf_mixed(1e6, 1.0) == pytest.approx(cf_laminar(1e6))
    # Rugosidade grande limita o Reynolds turbulento e sobe o atrito.
    assert cf_mixed(1e7, 0.0, 1.0, 200e-6) > cf_mixed(1e7, 0.0, 1.0, 0.0)
    assert body_form_factor(8.0) == pytest.approx(1 + 60 / 512 + 0.02)


def test_build_up_soma_e_porcentagens():
    ac = example_aircraft()
    cfg = DragConfig(interference_pct=10.0, protuberance_pct=0.0)
    b = parasite_buildup(ac, cfg, 12.0)
    assert b.total == pytest.approx(1.1 * sum(c.cd0 for c in b.components))
    roda = next(c for c in b.components if c.name.startswith("roda do trem"))
    assert roda.cd_area == pytest.approx(2 * 0.25 * 0.065 * 0.025)
    # O atrito cai com a velocidade: o CD0 também.
    assert parasite_buildup(ac, cfg, 20.0).total < b.total
    perf = AppConfig().performance
    assert parasite_for_analysis(ac, perf) == pytest.approx(legacy_parasite(ac))
    perf.drag.enabled = True
    assert parasite_for_analysis(ac, perf) == pytest.approx(
        parasite_buildup(ac, perf.drag, perf.analysis3d.velocity_ms, perf.analysis3d.kinematic_viscosity).total)


# --------------------------------------------------------------------------- #
# Polar de arrasto
# --------------------------------------------------------------------------- #

def test_ajuste_parabolico_recupera_cd0_e_oswald():
    ac = example_aircraft()
    ar = ac.wing.aspect_ratio
    e = 0.8
    pol = AircraftPolar(aircraft="x")
    for a in np.arange(-2, 12, 1.0):
        cl = 0.3 + 0.08 * a
        pol.points.append(AeroPoint(alpha=float(a), cl=cl, cd=0.0, cd_induced=cl ** 2 / (math.pi * ar * e),
                                    cd_viscous=0.012, cd_parasite=0.008, cm=0.0, oswald=e, stalled=False,
                                    critical_strip=0, min_margin=1.0, strips=[]))
    r = analyze_drag_polar(pol, ac, mass_kg=5.0)
    assert r.cd0 == pytest.approx(0.020, rel=1e-6)
    assert r.oswald == pytest.approx(e, rel=1e-6)
    k = 1 / (math.pi * ar * e)
    assert r.ld_max == pytest.approx(1 / (2 * math.sqrt(0.02 * k)), rel=0.02)
    assert r.v_min_power < r.v_min_drag
    assert r.drag_curves["total"].size == r.speeds.size


# --------------------------------------------------------------------------- #
# Charneira
# --------------------------------------------------------------------------- #

def test_charneira_sinais_e_ordem_de_grandeza():
    res = analyze_hinge(plane_with_controls(), Analysis3DConfig(nonlinear_lift=False), HingeConfig(), 20.0)
    names = {c.name: c for c in res.controls}
    assert set(names) == {"aileron", "profundor", "leme"}
    for c in res.controls:
        for s in c.sides:
            assert s.ch_delta < 0          # o escoamento tende a trazer a superfície de volta
            assert -0.03 < s.ch_delta < -0.004
        assert c.servo_torque_kgfcm == pytest.approx(c.servo_torque_nm * NM_TO_KGFCM)
    for c in (names["aileron"], names["profundor"]):
        assert all(s.ch_alpha < 0 for s in c.sides)
    assert len(names["aileron"].sides) == 2 and len(names["leme"].sides) == 1
    # Momento escala com q.
    slow = analyze_hinge(plane_with_controls(), Analysis3DConfig(nonlinear_lift=False), HingeConfig(), 10.0)
    t20 = names["profundor"].servo_torque_nm
    t10 = next(c for c in slow.controls if c.name == "profundor").servo_torque_nm
    assert t20 == pytest.approx(4 * t10, rel=1e-6)

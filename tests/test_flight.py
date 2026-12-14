"""Peso e balanceamento, desempenho, V-n, dinâmica, controle e LaTeX."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AircraftAnalyzer
from core.config import AppConfig
from performance.envelope import PolarCurve, analyze_performance
from performance.propulsion import build_thrust_model
from performance.weight_balance import analyze_weight_balance
from tests.test_controls import plane_with_controls


@pytest.fixture(scope="module")
def setup():
    cfg = AppConfig()
    st = cfg.performance.analysis3d
    st.viscous = False
    plane = plane_with_controls()
    plane.empty_mass_kg = 3.0
    polar = AircraftAnalyzer(plane, None, st, parasite_cd=0.02).run(list(range(-4, 15)))
    return cfg, plane, polar, PolarCurve.from_polar(polar)


def test_weight_balance(setup):
    cfg, plane, polar, _ = setup
    f = cfg.performance.flight
    f.items = [{"name": "estrutura", "mass_kg": 3.0, "x_m": 0.08, "z_m": 0.0, "payload": False},
               {"name": "carga", "mass_kg": 2.0, "x_m": 0.12, "z_m": 0.0, "payload": True}]
    try:
        wb = analyze_weight_balance(plane, f, polar.neutral_point, 0.0)
    finally:
        f.items = []
    assert wb.empty.cg_x == pytest.approx(0.08)
    assert wb.loaded.cg_x == pytest.approx((3 * 0.08 + 2 * 0.12) / 5)
    assert wb.loaded.static_margin < wb.empty.static_margin
    assert len(wb.cases) == 5
    assert all(v > 0 for v in wb.inertia)
    assert wb.aft_limit == pytest.approx(polar.neutral_point - 0.05 * wb.mac)


def _perf(setup, mass=5.0):
    cfg, plane, _polar, curve = setup
    tf = lambda rho: build_thrust_model(cfg.performance.propulsion, density=rho)  # noqa: E731
    return analyze_performance(curve, mass, plane.reference_area, plane.reference_chord, 600.0, 0.0, tf, False,
                               cfg.performance.flight)


def test_performance_consistency(setup):
    _cfg, plane, _polar, curve = setup
    perf = _perf(setup)
    rho = perf.curve.density
    assert perf.stall_speed == pytest.approx(math.sqrt(2 * 5 * 9.80665 / (rho * plane.reference_area * curve.cl_max)))
    assert perf.v_mp < perf.v_md            # mínima potência abaixo da máxima L/D
    assert perf.v_x <= perf.v_y
    assert perf.v_min < perf.v_max
    # L/D máxima coerente com a polar.
    ld_polar = max(c / d for c, d in zip(curve.cl, curve.cd) if c > 0)
    assert perf.ld_max == pytest.approx(ld_polar, rel=0.05)
    # No Vmax, T = D.
    k = int(np.argmin(abs(perf.curve.speed - perf.v_max)))
    assert perf.curve.thrust[k] == pytest.approx(perf.curve.drag[k], rel=0.05)
    assert perf.landing.ground_roll > 0


def test_heavier_is_slower_and_climbs_less(setup):
    light, heavy = _perf(setup, 4.0), _perf(setup, 6.0)
    assert heavy.stall_speed == pytest.approx(light.stall_speed * math.sqrt(1.5), rel=1e-6)
    assert heavy.rc_max < light.rc_max
    assert heavy.ceiling[0][1] < light.ceiling[0][1]


def test_vn_diagram(setup):
    cfg = setup[0].performance.flight
    vn = _perf(setup).vn
    assert vn.va == pytest.approx(vn.vs1 * math.sqrt(cfg.n_max))
    assert vn.vd == pytest.approx(cfg.vd_factor * vn.vc)
    assert 0 < vn.kg < 1
    up_vc = vn.gust_points["rajada +VC"][1]
    assert up_vc - 1 == pytest.approx(1 - vn.gust_points["rajada −VC"][1])
    assert vn.n_design_pos >= cfg.n_max


def test_dynamics_modes(setup):
    from aircraft.dynamics import analyze_dynamics
    from aircraft.lateral import LateralAnalyzer

    _cfg, plane, _polar, curve = setup
    v, rho, m = 13.0, 1.15, 5.0
    cl = m * 9.80665 / (0.5 * rho * v * v * plane.reference_area)
    lat = LateralAnalyzer(plane).evaluate(curve.alpha_at(cl))
    b = plane.reference_span
    inertia = (m * (b * 0.25 / 2) ** 2, 0.3, 0.6)
    res = analyze_dynamics(plane, curve, lat, m, inertia, v, rho, thrust_slope=-1.0)
    names = {md.name for md in res.modes}
    assert {"período curto", "fugoide", "dutch roll", "rolamento", "espiral"} <= names
    sp, ph = res.mode("período curto"), res.mode("fugoide")
    assert sp.wn > 3 * ph.wn and sp.zeta > 0.2
    # Fugoide de Lanchester: período ≈ π√2 V/g; a estabilidade estática e o
    # amortecimento em arfagem alongam o período, então só a ordem de grandeza.
    assert ph.period == pytest.approx(math.pi * math.sqrt(2) * v / 9.80665, rel=0.5)
    assert res.longitudinal["Cmq"] < 0 and res.longitudinal["Cmalpha"] < 0
    assert res.mode("rolamento").eigenvalue.real < 0


def test_state_matrix_matches_nelson_navion():
    """Matriz longitudinal com as derivadas dimensionais do Navion (Nelson, ex. 4.2)."""
    u0, g = 176.0, 32.2
    xu, xw, zu, zw, mw, mwd, mq = -0.045, 0.036, -0.369, -2.02, -0.05, -0.0051, -2.05
    a = np.array([[xu, xw, 0, -g], [zu, zw, u0, 0], [mwd * zu, mw + mwd * zw, mq + mwd * u0, 0], [0, 0, 1, 0]])
    from aircraft.dynamics import _classify_long

    modes = {m.name: m for m in _classify_long(np.linalg.eigvals(a))}
    assert modes["período curto"].wn == pytest.approx(3.6, abs=0.05)
    assert modes["período curto"].zeta == pytest.approx(0.69, abs=0.01)
    assert modes["fugoide"].wn == pytest.approx(0.214, abs=0.005)
    assert modes["fugoide"].zeta == pytest.approx(0.08, abs=0.005)


def test_control_authority(setup):
    from aircraft.control_authority import analyze_control
    from aircraft.controls import ControlAnalyzer, classify_controls

    cfg, plane, polar, curve = setup
    f = cfg.performance.flight
    wb = analyze_weight_balance(plane, f, polar.neutral_point, 2.0)
    perf = _perf(setup, wb.loaded.mass_kg)
    roles = classify_controls(ControlAnalyzer(plane).derivatives(4.0))
    assert roles == {"pitch": "profundor", "roll": "aileron", "yaw": "leme"}
    model = build_thrust_model(cfg.performance.propulsion, density=1.15)
    ca = analyze_control(plane, curve, roles, wb, perf, None, wb.loaded.mass_kg, 1.15, model, False, f,
                         cfg.performance.aircraft, 1.1 * perf.stall_speed, 3.0)
    rot = ca.rotation[0]
    assert np.all(np.diff(rot.theta_ddot) > 0)          # mais velocidade, mais autoridade
    assert math.isfinite(ca.forward_cg_limit) and ca.forward_cg_limit < ca.gear_x
    assert ca.roll_rows and all(r["t30_s"] > 0 for r in ca.roll_rows)
    assert ca.rudder["vento_max_ms"] > 0
    assert len(ca.trims) == 2


def test_latex_escape_and_numbers(tmp_path):
    from iolayer import latex

    assert latex.number(0.1234) == "0{,}1234"
    assert latex.number(float("nan")) == "--"
    assert "\\%" in latex.escape("10 %") and "$\\alpha$" in latex.escape("α")
    sec = latex.Section("teste", "Teste")
    sec.add_kv({"CL_max": 1.5, "ok": True}, "Resumo")
    sec.add_table([{"a": 1.0, "b": "x_y"}], "Tabela")
    main = latex.write_sections([sec], tmp_path)
    text = (tmp_path / "secoes" / "teste.tex").read_text(encoding="utf-8")
    assert "\\toprule" in text and "x\\_y" in text and "[completar" in text
    assert "\\input{secoes/teste}" in main.read_text(encoding="utf-8")


def test_flight_pipeline(tmp_path, config, profiles_folder):
    from pipelines.context import build_context
    from pipelines.flight import run_flight
    from tests.test_stall import _plane

    plane = _plane(0.6)
    config.performance.analysis3d.n_reynolds = 1
    config.performance.analysis3d.alpha_step = 2.0
    r = run_flight(build_context(config, root=tmp_path), plane, profiles_folder)
    assert r.performance is not None and r.weight_balance is not None and r.dynamics is not None
    assert r.outputs["latex"][0].is_file()
    assert (r.figure_dir / "diagrama_vn.png").is_file()
    assert r.outputs["report"][0].is_file()
    # A segunda rodada reaproveita a análise completa.
    r2 = run_flight(build_context(config, root=tmp_path), plane, profiles_folder, base=r.base)
    assert r2.base is r.base

"""CLmax corrigido, curso assimétrico, leme no endplate, voo real, painel e quadros."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from aircraft.clmax_correction import band, corrected, factor_for, key_of, thickness_of
from aircraft.geometry import Aircraft, ControlSurface, LiftingSurface, Section
from aircraft.strip import SectionPolar
from core.config import AppConfig


def wing(controls=(), airfoil="NACA0012") -> Aircraft:
    s = LiftingSurface("asa", "wing", [Section(0.0, 0.5, 0.0, airfoil=airfoil), Section(1.0, 0.35, 0.25, airfoil=airfoil)],
                       n_span=12, n_chord=6, controls=list(controls))
    return Aircraft("asa", [s], cg_x=0.18, empty_mass_kg=3.0)


def elevon(up=0.0):
    return [ControlSurface("elevon_arfagem", 0.75, 0.3, 0.95, max_deflection=18.0, up_deflection=up),
            ControlSurface("elevon_rolagem", 0.75, 0.3, 0.95, antisymmetric=True, max_deflection=8.0)]


# --------------------------------------------------------------------------- #
def test_correcao_so_mexe_perto_do_estol():
    a = np.linspace(-6, 14, 41)
    cl = 0.3 + 0.1 * a - 0.0005 * np.clip(a - 6, 0, None) ** 3
    p = SectionPolar("x", 3e5, cl, 0.01 + 0.01 * cl ** 2, np.zeros_like(a), float(cl.max()), float(cl.min()), a)
    q = corrected(p, 0.85)
    assert q.cl_max == pytest.approx(0.85 * p.cl_max)
    assert q.cl[-1] == pytest.approx(0.85 * p.cl_max, rel=1e-3)
    low = (cl > 0) & (cl < 0.7 * p.cl_max)
    assert np.allclose(q.cl[low], cl[low], atol=1e-6)
    assert np.all(np.diff(q.cl) > 0) and q.alpha_cl_max == p.alpha_cl_max
    assert q.zero_lift_angle == pytest.approx(p.zero_lift_angle)
    assert corrected(p, 1.0) is p
    up = corrected(p, 1.1)
    assert up.cl_max == pytest.approx(1.1 * p.cl_max) and np.all(np.diff(up.cl) > 0)


def test_fator_cai_com_a_espessura_e_a_chave_muda():
    f = [factor_for(t) for t in (0.09, 0.12, 0.15, 0.18, 0.24, 0.30)]
    assert f[0] == f[1] == 0.95 and all(b <= a for a, b in zip(f, f[1:])) and f[-1] == 0.78
    x = 0.5 * (1 + np.cos(np.linspace(0, 2 * np.pi, 161)))

    class Foil:
        coords = np.column_stack([x, 0.6 * np.sqrt(x) * (1 - x) * np.where(np.arange(161) < 80, 1, -1)])

    assert 0.40 < thickness_of(Foil()) < 0.50
    lo, hi = band(1.6, "", 0.15)
    assert lo < 0.89 * 1.6 < hi <= 1.6
    cfg = AppConfig()
    assert key_of(cfg) == ("",)
    cfg.analysis.clmax_correction = "ensaios"
    assert key_of(cfg) == ("ensaios",)
    cfg.performance.drag.flight_cd0 = 0.004
    assert key_of(cfg) == ("ensaios", 0.004)


def test_curso_para_cima_vale_em_todo_lugar():
    from aircraft.controls import ControlAnalyzer
    from aircraft.rotation import elevator
    from aircraft.stall_fix import limit_nose_up

    plane = wing(elevon(up=12.0))
    c = plane.wing.controls[0]
    assert c.limit(-1) == 12.0 and c.limit(1) == 18.0
    assert Aircraft.from_dict(plane.to_dict()).wing.controls[0].up_deflection == 12.0
    d = ControlAnalyzer(plane).derivative("elevon_arfagem", 4.0)
    assert d.cm_delta < 0 and d.limit(-1) == 12.0 and d.limit(1) == 18.0
    assert elevator(plane)[1] == 12.0                       # cabrar sobe o bordo de fuga
    p = limit_nose_up(wing(elevon()), 9.0)
    assert p.wing.controls[0].limit(-1) == 9.0 and p.wing.controls[0].limit(1) == 18.0
    assert p.wing.controls[1].limit(-1) == 8.0
    roll = ControlSurface("a", antisymmetric=True, max_deflection=20.0, up_deflection=5.0)
    assert roll.limit(-1) == 20.0


def test_leme_no_endplate_e_reconhecido_e_fica_na_ponta():
    from aircraft.control_sizing import scale_tail, tip_fin, with_endplates
    from aircraft.controls import ControlAnalyzer, classify_controls

    for side in ("both", "up", "down"):
        plane = with_endplates(wing(elevon()), 0.2, side)
        i = tip_fin(plane)
        assert i == 1 and plane.surfaces[1].sections[-1].y == pytest.approx(0.2)
        plane.surfaces[1].controls = [ControlSurface("leme", 0.7, 0.0, 0.2)]
        roles = classify_controls(ControlAnalyzer(plane).derivatives(4.0))
        assert roles == {"pitch": "elevon_arfagem", "roll": "elevon_rolagem", "yaw": "leme"}
    z = with_endplates(wing(), 0.2, "both").surfaces[1].position[2]
    assert z == pytest.approx(-0.1)
    big = scale_tail(plane, 1, 1.5)
    assert big.surfaces[1].sections[0].chord == pytest.approx(0.35)      # só a altura muda
    assert big.surfaces[1].sections[-1].y == pytest.approx(0.3)


def test_variaveis_da_asa_inteira():
    from aircraft.control_sizing import with_endplates
    from aircraft.optimize import apply_variables, build_variables

    o = AppConfig().performance.configuration_optimizer
    o.optimize_twist = o.optimize_chord = o.optimize_elevator = False
    o.optimize_washout = o.optimize_sweep = o.optimize_cg = o.optimize_elevon = True
    plane = with_endplates(wing(elevon()), 0.2, "up")
    v = build_variables(plane, o)
    assert [k.kind for k in v] == ["washout", "sweep", "cg", "elevon"]
    q = apply_variables(plane, v, [-3.0, 5.0, 0.20, 0.5])
    assert q.wing.sections[-1].twist == pytest.approx(-3.0) and q.wing.sections[0].twist == 0
    move = math.tan(math.radians(5.0))
    assert q.wing.sections[-1].offset == pytest.approx(0.25 + move)
    assert q.surfaces[1].position[0] == pytest.approx(plane.surfaces[1].position[0] + move)
    assert q.cg_x == 0.20 and {c.y_start for c in q.wing.controls} == {0.5}
    assert plane.wing.controls[0].y_start == 0.3


# --------------------------------------------------------------------------- #
G = 9.80665


def _write_flight(path, dcd, k, glide=True):
    w, s, dt = 8 * G, 0.8, 0.02
    rng = np.random.default_rng(1)
    t = np.arange(0, 70, dt)
    v, h, th = [16.0], [40.0], [1.0]
    for x in t[1:]:
        m = 1.0 if (x % 26) < 14 or not glide else 0.0
        cl = w / (0.5 * 1.1 * v[-1] ** 2 * s)
        drag = 0.5 * 1.1 * v[-1] ** 2 * s * (0.035 + 0.06 * cl ** 2 + dcd)
        a = np.clip((15 + 2.5 * math.sin(x / 7) - v[-1]) * 0.8, -2, 2)
        climb = (k * m * 30 * (1 - (v[-1] / 30) ** 2) - drag) / w - a / G
        v.append(v[-1] + a * dt)
        h.append(h[-1] + v[-1] * climb * dt)
        th.append(m)
    rows = ["Date,Time,ASpd(kmh),Alt(m),Thr(%)"]
    for i in range(0, t.size, 5):
        rows.append(f"2026-01-01,00:{int(t[i] // 60):02d}:{t[i] % 60:06.3f},{3.6 * (v[i] + 0.2 * rng.standard_normal()):.2f},"
                    f"{h[i] + 0.1 * rng.standard_normal():.2f},{100 * th[i]:.0f}")
    path.write_text("\n".join(rows), "utf-8")


def _fit(path, **kw):
    from performance.flight_log import fit_flight, load_log

    return fit_flight(load_log(path), 8.0, 0.8, lambda z: np.full_like(z, 1.1), lambda c: 0.035 + 0.06 * np.asarray(c) ** 2,
                      lambda v: 30 * (1 - (np.asarray(v) / 30) ** 2), cl_max=1.4, indicated=False, **kw)


def test_voo_real_devolve_arrasto_e_tracao(tmp_path):
    _write_flight(tmp_path / "v.csv", 0.02, 0.8)
    f = _fit(tmp_path / "v.csv")
    assert f.fitted == ("cd0", "thrust")
    assert f.dcd0 == pytest.approx(0.02, abs=0.004) and f.k_thrust == pytest.approx(0.8, abs=0.04)
    assert f.dcd0_sigma < 0.01 and "Tração real / prevista" in f.summary()


def test_voo_real_so_com_motor_nao_inventa_arrasto(tmp_path):
    _write_flight(tmp_path / "v.csv", 0.0, 0.8, glide=False)
    f = _fit(tmp_path / "v.csv")
    assert f.fitted == ("thrust",) and f.dcd0 == 0.0 and any("planeio" in w for w in f.warnings)


def test_voo_real_erros_claros(tmp_path):
    from performance.flight_log import FlightLogError, load_log

    p = tmp_path / "a.csv"
    p.write_text("tempo;velocidade\n" + "\n".join(f"{i};10,5" for i in range(30)), "utf-8")
    with pytest.raises(FlightLogError, match="velocidade e altitude"):
        load_log(p)
    (tmp_path / "b.bin").write_bytes(b"x")
    with pytest.raises(FlightLogError, match="binário"):
        load_log(tmp_path / "b.bin")
    p.write_text("tempo (s);airspeed (km/h);altitude (ft)\n" + "\n".join(f"{i / 5:.1f};36,0;{i}" for i in range(60)), "utf-8")
    log = load_log(p)
    assert log.v[5] == pytest.approx(10.0) and log.h[-1] == pytest.approx(0.3048 * 59, abs=0.4)


def test_ardupilot_texto(tmp_path):
    from performance.flight_log import load_log

    rows = ["FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns", "FMT, 1, 20, ARSP, QBf, TimeUS,I,Airspeed",
            "FMT, 2, 20, BARO, QBf, TimeUS,I,Alt", "FMT, 3, 20, ATT, Qff, TimeUS,Roll,Pitch"]
    for i in range(100):
        rows += [f"ARSP, {i * 200000}, 0, 14.5", f"BARO, {i * 200000}, 0, {i * 0.5}", f"ATT, {i * 200000}, 3.0, 1.0"]
    p = tmp_path / "x.log"
    p.write_text("\n".join(rows), "utf-8")
    log = load_log(p)
    assert log.v[3] == pytest.approx(14.5) and log.roll[3] == pytest.approx(3.0) and not log.ground_speed


def test_calibracao_entra_no_arrasto_e_na_tracao():
    from aircraft.drag_buildup import parasite_for_analysis
    from performance.propulsion import build_thrust_model

    p = AppConfig().performance
    base, t0 = parasite_for_analysis(wing(), p), float(build_thrust_model(p.propulsion).thrust(np.array([10.0]))[0])
    p.drag.flight_cd0, p.propulsion.flight_factor = 0.006, 0.8
    assert parasite_for_analysis(wing(), p) == pytest.approx(base + 0.006)
    assert float(build_thrust_model(p.propulsion).thrust(np.array([10.0]))[0]) == pytest.approx(0.8 * t0)


# --------------------------------------------------------------------------- #
def test_situacao_do_projeto():
    from core.dashboard import BAD, NEUTRAL
    from core.verdict import headline, project_verdict

    plane = wing(elevon())
    rows = project_verdict({}, AppConfig(), plane)
    assert rows and all(v.status == NEUTRAL and v.page for v in rows)

    class Polar:
        neutral_point, stall_relative, cl_max, clmax_info = 0.10, 0.9, 1.3, {}
        points = []

        def usable(self):
            return []

    class R:
        aircraft, polar, payload, structure = plane, Polar(), None, None

    by = {v.name: v for v in project_verdict({"aircraft_tab": R()}, AppConfig(), plane)}
    assert by["Margem estática"].status == BAD and by["Onde o estol começa"].page == "stall_fix_tab"
    other = copy.deepcopy(plane)
    other.wing.sections[-1].chord = 0.3
    by = {v.name: v for v in project_verdict({"aircraft_tab": R()}, AppConfig(), other)}
    assert "outra geometria" in by["Margem estática"].text
    assert "sem cálculo" in headline(rows)


def test_quadros_separados():
    from matplotlib.figure import Figure

    from gui_qt.panels import panels, solo

    fig = Figure(layout="constrained")
    ax = fig.subplots(2, 2)
    for i, a in enumerate(ax.flat):
        a.plot([0, i])
        a.set_title(f"Q{i}")
    twin = ax[0, 1].twinx()
    bar = fig.colorbar(ax[1, 1].scatter([0, 1], [0, 1], c=[0, 1]), ax=ax[1, 1])
    found = panels(fig)
    assert [t for t, _a in found] == ["Q0", "Q1", "Q2", "Q3"]
    assert twin in found[1][1] and bar.ax in found[3][1]
    solo(fig, 1)
    assert set(fig.axes) == {ax[0, 1], twin}
    one = Figure()
    one.subplots().plot([0, 1])
    assert panels(one) == []


# --------------------------------------------------------------------------- #
def test_arrasto_corrigido_so_no_trecho_colado():
    from aircraft import drag_correction as dc

    assert dc.factor_for(1e5) == 1.11 and dc.factor_for(9e6) == 1.22 and 1.11 < dc.factor_for(1e6) < 1.22
    a = np.linspace(-6, 14, 41)
    cl = 0.3 + 0.08 * a
    p = SectionPolar("x", 2.5e5, cl, np.full_like(a, 0.01), np.zeros_like(a), float(cl.max()), float(cl.min()), a)
    q = dc.corrected(p, 2.5e5)
    mid = (cl > 0) & (cl < 0.7 * cl.max())
    assert np.allclose(q.cd[mid], 0.0111) and q.cd[-1] == pytest.approx(0.01) and q.cd[0] == pytest.approx(0.01)
    cfg = AppConfig()
    cfg.analysis.drag_correction = True
    assert key_of(cfg) == ("", "arrasto")


def test_massa_e_cg_seguem_a_geometria():
    from aircraft.control_sizing import with_endplates
    from core.config import MassBudgetConfig
    from structure.mass_change import mass_change, with_mass

    b, cfg = wing(), MassBudgetConfig(contingency=0.0)
    same = mass_change(b, copy.deepcopy(b), cfg)
    assert not same.matters
    p, c = with_mass(b, with_endplates(b, 0.2, "up"), cfg)
    add = 2 * 0.2 * 0.35 * cfg.tail_mass_per_area
    assert p.empty_mass_kg == pytest.approx(3.0 + add)
    x = 0.25 + 0.42 * 0.35                                  # centro de massa do endplate
    assert p.cg_x == pytest.approx((3.0 * 0.18 + add * x) / (3.0 + add)) and p.cg_z > b.cg_z
    back, _c = with_mass(p, b, cfg)                         # tirar devolve o que era
    assert back.empty_mass_kg == pytest.approx(3.0) and back.cg_x == pytest.approx(0.18)
    swept = copy.deepcopy(b)
    for s in swept.wing.sections:
        s.offset += 0.1 * s.y
    q, c = with_mass(b, swept, cfg)
    assert q.empty_mass_kg == pytest.approx(3.0) and q.cg_x > 0.18
    assert with_mass(b, swept, cfg, move_cg=False)[0].cg_x == 0.18


def test_tempo_para_30_graus_piora_com_menos_elevon():
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.control_sizing import aircraft_roll_time
    from core.config import Analysis3DConfig

    st = Analysis3DConfig(viscous=False, alpha_min=0, alpha_max=10, alpha_step=5)
    fl = AppConfig().performance.flight
    big = wing(elevon())
    polar = AircraftAnalyzer(big, None, st).run()
    small = copy.deepcopy(big)
    for c in small.wing.controls:
        c.y_start = 0.75
    t = [aircraft_roll_time(p, polar, 6.0, fl, 1.2) for p in (big, small)]
    assert 0 < t[0] < t[1] < 99
    assert aircraft_roll_time(wing(), polar, 6.0, fl, 1.2) == math.inf

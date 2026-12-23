"""Dimensionamento dos comandos, voo simulado e vista 3D."""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import pytest

from aircraft.geometry import Aircraft, ControlSurface, LiftingSurface, Section

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _plane() -> Aircraft:
    return Aircraft.load("config/aeronave.yaml") if os.path.isfile("config/aeronave.yaml") else pytest.skip("sem yaml")


class _Curve:
    cl_max = 1.35

    def alpha_at(self, cl):
        return (cl - 0.35) / 0.08

    def cd_at(self, cl):
        return 0.03 + 0.05 * np.asarray(cl, float) ** 2


def _requirements(**kw):
    from aircraft.control_sizing import Requirements

    vs = 11.0
    base = dict(mass=6.0, cg_x=0.085, cg_z=0.0, rho=1.2, v_stall=vs, v_rotation=1.1 * vs, v_approach=1.3 * vs,
                v_max=2.2 * vs, v_hinge=2.2 * vs, inertia=(0.35, 0.25, 0.55), gear_x=0.13, ground_height=0.2,
                ground_alpha=2.0, thrust_vr=22.0, thrust_line_z=0.0, roll_helix=0.07, crosswind=2.0)
    base.update(kw)
    return Requirements(**base)


def _bounds(**kw):
    from aircraft.control_sizing import SizingBounds

    tail = SizingBounds((0.2, 0.42))
    out = {"roll": SizingBounds((0.18, 0.42), (0.4, 0.8), (0.9, 0.97)), "pitch": tail, "yaw": tail}
    out.update(kw)
    return out


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("hinge", [0.65, 0.75, 0.85])
def test_flap_effectiveness_matches_thin_airfoil(hinge):
    """τ = 1 − (θh − sen θh)/π já com poucos painéis, e contínuo na dobradiça."""
    from aircraft.controls import ControlAnalyzer

    def tau(h, n):
        sec = [Section(y=y, chord=1.0, offset=0.0, twist=0.0, dihedral=0.0, airfoil="NACA0012") for y in (0.0, 200.0)]
        wing = LiftingSurface(name="asa", kind="wing", sections=sec, n_span=6, n_chord=n, symmetric=True)
        wing.controls = [ControlSurface("f", h, 0.0, 200.0)]
        a = ControlAnalyzer(Aircraft(name="x", surfaces=[wing]))
        cla = (a.solver.solve(1.0).cl - a.solver.solve(-1.0).cl) / math.radians(2.0)
        return a.derivative("f", 0.0).cl_delta / cla

    th = math.acos(1 - 2 * hinge)
    exact = 1 - (th - math.sin(th)) / math.pi
    for n in (4, 6, 8):
        assert tau(hinge, n) == pytest.approx(exact, rel=0.04)
    assert 0 < tau(hinge, 6) - tau(hinge + 0.01, 6) < 0.03


def test_rotation_includes_run_inertia():
    """Tração que passa pelo CG não pode virar momento de picar em torno do trem."""
    from aircraft.control_authority import _gear_moment
    from aircraft.controls import ControlAnalyzer

    ac = _plane()
    solver = ControlAnalyzer(ac).solver
    args = (solver, ac, 2.0, {"profundor": -15.0}, 12.0, 1.2, _Curve(), 6.0, (0.085, 0.0), (0.13, -0.2))
    a = _gear_moment(*args, 0.0, 0.0, 0.25)
    b = _gear_moment(*args, 30.0, 0.0, 0.25)
    assert b == pytest.approx(a, abs=1e-6)
    assert _gear_moment(*args, 30.0, 0.05, 0.25) < b          # tração acima do CG pica


def test_control_map_matches_full_vlm_and_meets_requirements():
    from aircraft.control_sizing import size_controls

    ac = _plane()
    res = size_controls(ac, _requirements(), _Curve(), _bounds())
    assert set(res.designs) == {"roll", "pitch", "yaw"}
    assert all(abs(v["diferença [%]"]) < 6 for v in res.verification), res.verification
    assert res.feasible, [c.to_row() for c in res.checks]
    # Menor que o comando atual, que tinha folga, e no limite de algum requisito.
    assert res.area["roll"] < res.before_area["roll"] and res.area["pitch"] < res.before_area["pitch"]
    assert max(c.usage for c in res.checks if c.role == "roll") > 0.9
    # Medidas construíveis e geometria válida, com os nomes de antes.
    d = res.designs["roll"]
    assert (100 * d.flap_ratio) % 1 == pytest.approx(0, abs=1e-6) or (100 * d.flap_ratio) % 1 > 0.999
    assert [c.name for s in res.aircraft.surfaces for c in s.controls] == ["aileron", "profundor", "leme"]


def test_sizing_reacts_to_requirements_and_reports_infeasible():
    from aircraft.control_sizing import size_controls

    ac = _plane()
    easy = size_controls(ac, _requirements(), _Curve(), _bounds(), roles=("roll",))
    hard = size_controls(ac, _requirements(roll_helix=0.11), _Curve(), _bounds(), roles=("roll",))
    assert hard.area["roll"] > 1.2 * easy.area["roll"]
    storm = size_controls(ac, _requirements(crosswind=9.0), _Curve(), _bounds(), roles=("yaw",))
    assert not storm.feasible and any("través" in w for w in storm.warnings)
    # Limite de servo respeitado também pelo cálculo completo (aqui 30 % acima do mapa).
    def hinge(plane):
        c = plane.wing.controls[0]
        return {c.name: 25.0 * (1 - c.hinge_chord) ** 2 * (c.y_end - c.y_start) * c.max_deflection / 20}
    lim = size_controls(ac, _requirements(servo_kgfcm=0.8, roll_helix=0.05), _Curve(), _bounds(), roles=("roll",),
                        hinge=hinge)
    assert lim.torque["roll"] == pytest.approx(hinge(lim.aircraft)["aileron"], rel=1e-6)


def test_apply_designs_rejects_changed_surface():
    from aircraft.control_sizing import apply_designs, size_controls

    ac = _plane()
    res = size_controls(ac, _requirements(), _Curve(), _bounds(), roles=("roll",))
    other = copy.deepcopy(ac)
    other.wing.sections[-1].y += 0.1
    with pytest.raises(ValueError, match="mudou"):
        apply_designs(other, res.maps, res.designs)
    bare = copy.deepcopy(ac)
    bare.wing.controls = []
    new = apply_designs(bare, res.maps, res.designs)
    assert new.wing.controls[0].antisymmetric and new.wing.controls[0].name == "aileron"


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def show():
    """Voo com tabelas analíticas: sem polares, rápido e com resposta conhecida."""
    from aircraft.flight_show import FlightShow, FreeFlight, ShowTables, build_chapters

    ac = _plane()
    al = np.arange(-6.0, 27.0, 1.0)
    cl = np.where(al <= 14, 0.35 + 0.08 * al, 1.47 - 0.02 * (al - 14))
    y = np.linspace(0.05, 1.05, 14)
    st = 13.0 + 6.0 * y
    loss = np.interp(al, [12, 22], [1.0, 0.2])
    der = dict(CLq=6.0, Cmq=-11.0, Cmadot=-4.0, CLadot=1.0, CYbeta=-0.3, Clbeta=-0.05, Cnbeta=0.06, CYp=0.0, Clp=-0.45,
               Cnp=-0.03, CYr=0.12, Clr=0.12, Cnr=-0.08)
    tab = ShowTables(al, cl, 0.035 + 0.05 * cl ** 2, 0.03 - 0.012 * al, np.full_like(al, 0.4), -0.95 * loss, -0.18 * loss,
                     np.full_like(al, 0.004), y, np.outer(cl, np.ones(14)), np.outer(cl / 1.47, np.ones(14)), st,
                     np.full(14, 0.02), math.inf, 2.0 + 0.35 * al, np.full_like(al, 0.95), 0.1 - 0.02 * al,
                     np.full_like(al, 0.03), der, {"CY": 0.12, "Cl": 0.004, "Cn": -0.045},
                     {"pitch": 0.35, "roll": 0.31, "yaw": 0.43},
                     {"pitch": "profundor", "roll": "aileron", "yaw": "leme"}, ac.reference_area, ac.reference_chord,
                     ac.reference_span, np.array([6.0, 12.0, 24.0]), np.array([4.0, 2.0, 1.1]), np.array([5.0, 2.2, 1.1]),
                     np.linspace(0, 40, 9), np.linspace(40, 5, 9),
                     dict(x=-0.2, y=0.0, z=0.0, diameter=0.5, rpm=0.0, clockwise=True, count=1))
    ff = FreeFlight(tab, 6.0, (0.35, 0.25, 0.55), 1.2)
    ch, warn = build_chapters(ff, 15.0, 11.0)
    return FlightShow(ac, tab, ch, 6.0, (0.35, 0.25, 0.55), 1.2, 0.14, 15.0, 11.0, 12.0,
                      wheels=np.array([[0.13, 0.15, -0.2], [0.13, -0.15, -0.2], [-0.2, 0, -0.2]]), warnings=warn), ff


def test_free_flight_trims_and_conserves(show):
    s, ff = show
    a, de, thr = ff.trim(15.0)
    t, d = ff.fly(ff.start(15.0, a), lambda *_: (de, 0.0, 0.0, thr), 4.0)
    assert np.ptp(d["v"]) < 0.1 and np.ptp(d["h"]) < 0.3 and abs(d["n"][-1] - 1) < 0.02
    assert np.max(np.abs(d["phi"])) < 1e-6


def test_chapters_signs_and_timeline(show):
    s, _ = show
    by = {c.key: c for c in s.chapters}
    assert set(by) == {"curto", "rolamento", "dutch", "fugoide", "espiral", "rajada", "esteiras", "progressao", "estol"}
    roll = by["rolamento"].data
    assert roll["phi"].max() > 44 and np.interp(1.2, by["rolamento"].t, roll["da"]) < 0      # rola à direita
    stall = by["estol"].data
    assert stall["alpha"].max() > 14 and stall["alpha"][-1] < 12 and stall["throttle"].min() == 0
    prog = by["progressao"]
    assert np.all(np.diff(prog.data["alpha"]) >= 0) and any("CLmax" in e for _t, e in prog.events)
    # A linha do tempo cobre todos os capítulos, sem buracos.
    for start, c in zip(s.starts(), s.chapters):
        k, local = s.locate(start + 0.5 * c.duration)
        assert s.chapters[k] is c and local == pytest.approx(0.5 * c.duration)
    assert s.locate(s.duration)[0] == len(s.chapters) - 1
    assert not any("." in v for c in s.chapters for _k, v in c.metrics if any(ch.isdigit() for ch in v))
    assert s.tables.retained("roll", 4.0) == pytest.approx(1.0) and s.tables.retained("roll", 22.0) < 0.3


def test_scene_geometry_and_stall_state(show):
    from aircraft.scene3d import N_LOAD, Effects, build_parts, hinge_matrix, model_matrix, strip_state

    s, _ = show
    parts = build_parts(s.aircraft, s.wheels, s.tables.names)
    ctrl = [p for p in parts if p.control]
    assert sorted(p.control for p in ctrl) == ["pitch", "pitch", "roll", "roll", "yaw"]
    # Deflexão positiva: bordo de fuga para baixo (horizontal) ou para a direita (leme).
    for p in ctrl:
        i = int(np.argmax(p.pos[:, 0]))
        q = (hinge_matrix(p, 10.0) @ np.array([*p.pos[i], 1.0]))[:3] - p.pos[i]
        if p.control == "yaw":
            assert q[1] > 0
        elif p.control == "pitch" or p.hinge[1] > 0:
            assert q[2] < 0
        else:
            assert q[2] > 0                      # aileron do lado esquerdo sobe
    # Nariz para cima e asa direita para baixo no mundo.
    f = dict(phi=20.0, theta=10.0, psi=0.0, x=0.0, y=0.0, h=5.0)
    m = model_matrix(f, (s.aircraft.cg_x, 0, s.aircraft.cg_z))
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0)
    assert (m @ [-1, 0, 0, 1])[2] > 5 and (m @ [s.aircraft.cg_x, 1, 0, 1])[2] < 5
    # Rolando para a direita, a semiasa direita (que desce) estola primeiro.
    fr = dict(alpha=15.0, p=80.0, v=12.0)
    _r, sev = strip_state(s.tables, fr)
    assert np.sum(sev[:N_LOAD] > 0) > np.sum(sev[N_LOAD:] > 0)
    fx = Effects(s)
    fr = s.chapters[-1].frame(5.0)
    eye = np.array([2.0, 2.0, 1.0])
    for b in fx.wing_wake(fr, 1.0, eye) + fx.propwash({**fr, "throttle": 1.0}, 1.0, eye) + fx.wool(fr, 1.0, sev, eye) \
            + fx.separation(fr, 1.0, sev, eye):
        assert len(b.pos) == len(b.rgba) and np.isfinite(b.pos).all() and b.rgba.max() <= 1.0 + 1e-9


def test_player_steps_frames_and_renders(show):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui_qt.flight3d import RATE, FlightPlayer

    s, _ = show
    p = FlightPlayer()
    assert not p.play_btn.isEnabled()
    p.set_show(s)
    p.line.setValue(100)
    p.step(1)
    assert p.line.value() == 101 and p.canvas.time == pytest.approx(101 / RATE)
    p.step(-10)
    assert p.line.value() == 91
    p.go_to("estol")
    assert p.canvas.current()[0].key == "estol"
    p.jump(-1)
    assert p.canvas.current()[0].key == "progressao"
    p.line.setValue(p.line.maximum())
    img = p.canvas.render(QSize(480, 270))
    assert img.width() == 480 and not img.isNull()
    colors = {img.pixel(x, y) for x in range(0, 480, 24) for y in range(0, 270, 18)}
    assert len(colors) > 10
    p.set_show(None)
    p.deleteLater()
    app.processEvents()


def test_pages_registered_and_config_validates():
    from core.config import AppConfig, ConfigError, ControlSizingConfig
    from core.navigation import labels

    assert labels()["control_sizing_tab"] and labels()["flight_show_tab"]
    AppConfig().performance.validate()
    with pytest.raises(ConfigError):
        ControlSizingConfig(aileron_y0_max=0.95).validate()
    with pytest.raises(ConfigError):
        ControlSizingConfig(flap_min=0.4, flap_max=0.3).validate()


def test_new_settings_survive_save_and_load(tmp_path):
    from core.config import AppConfig, ControlSizingConfig, FlightShowConfig

    c = AppConfig()
    c.performance.control_sizing.flap_max = 0.35
    c.performance.flight_show.stall = False
    c.save(tmp_path / "p.yaml")
    d = AppConfig.load(tmp_path / "p.yaml")
    assert isinstance(d.performance.control_sizing, ControlSizingConfig) and d.performance.control_sizing.flap_max == 0.35
    assert isinstance(d.performance.flight_show, FlightShowConfig) and d.performance.flight_show.stall is False


# --------------------------------------------------------------------------- #
def test_scale_tail_keeps_shape_and_quarter_chord():
    from aircraft.control_sizing import scale_tail

    ac = _plane()
    i = next(k for k, s in enumerate(ac.surfaces) if s.kind == "htail")
    a, b = ac.surfaces[i], scale_tail(ac, i, 1.44).surfaces[i]
    assert b.area == pytest.approx(1.44 * a.area, rel=0.01) and b.aspect_ratio == pytest.approx(a.aspect_ratio, rel=0.01)
    assert b.position[0] + 0.25 * b.sections[0].chord == pytest.approx(a.position[0] + 0.25 * a.sections[0].chord, abs=1e-4)
    assert b.controls[0].y_end == pytest.approx(b.sections[-1].y)


def test_bigger_fin_makes_crosswind_worse_and_stability_better():
    """O sinal físico que decide para que lado a deriva muda."""
    from aircraft.control_sizing import ControlDesign, ControlSizer, scale_tail

    ac = _plane()
    i = next(k for k, s in enumerate(ac.surfaces) if s.kind == "vtail")
    d = ControlDesign("yaw", 0.35, 0.0, 1.0, 25.0)
    a, b = (ControlSizer(scale_tail(ac, i, k), _requirements(), _Curve(), ("yaw",)) for k in (1.0, 1.5))
    assert b.rudder_usage(d) > a.rudder_usage(d) and b.cnb > a.cnb > 0
    # O través informado consome exatamente a fração permitida.
    w = a.max_crosswind(d)
    c = ControlSizer(ac, _requirements(crosswind=w), _Curve(), ("yaw",))
    assert c.rudder_usage(d) == pytest.approx(a.req.max_usage, rel=0.06)


def test_tail_grows_only_when_control_is_not_enough():
    from aircraft.control_sizing import ControlSizer, apply_designs, size_controls

    ac = _plane()
    span = (0.7, 1.6)
    easy = size_controls(ac, _requirements(), _Curve(), _bounds(), roles=("pitch",), tail_range=span)
    assert easy.feasible and not easy.tail
    # Pede um pouco mais do que o melhor profundor da empenagem atual entrega.
    top = size_controls(ac, _requirements(rotation_accel=1000.0), _Curve(), _bounds(), roles=("pitch",))
    goal = next(c.value for c in top.checks if "rotação" in c.name) + 40.0
    req = _requirements(rotation_accel=goal)
    assert not size_controls(ac, req, _Curve(), _bounds(), roles=("pitch",)).feasible
    res = size_controls(ac, req, _Curve(), _bounds(), roles=("pitch",), tail_range=span)
    t = res.tail["pitch"]
    assert res.feasible and t.solved and 1.0 < t.factor < 1.6 and t.margin_after > t.margin_before
    # Aplicar na aeronave original dá a mesma aeronave, e ela cumpre sozinha.
    new = apply_designs(ac, res.maps, res.designs, res.tail)
    assert new.horizontal_tail.area == pytest.approx(t.area_after)
    again = ControlSizer(new, req, _Curve(), ("pitch",))
    assert all(c.ok for c in again.checks(again.current()["pitch"]))
    with pytest.raises(ValueError, match="mudou"):
        apply_designs(new, res.maps, res.designs, res.tail)


def test_conflicting_fin_requirements_keep_the_fin():
    from aircraft.control_sizing import size_controls

    ac = _plane()
    res = size_controls(ac, _requirements(crosswind=9.0, cn_beta_min=0.08), _Curve(), _bounds(), roles=("yaw",),
                        tail_range=(0.7, 1.6))
    t = res.tail["yaw"]
    assert not res.feasible and not t.solved and t.factor == 1.0 and len(t.trials) >= 6
    assert res.aircraft.surfaces[res.maps["yaw"].surface_index].area == pytest.approx(t.area_before)
    assert 0 < res.max_crosswind < 9.0 and any("não resolve" in w for w in res.warnings)


# --------------------------------------------------------------------------- #
def test_half_wings_damp_before_stall_and_autorotate_after(show):
    _, ff = show
    ff.asymmetry, ff._halves = 0.0, None
    v = 12.0
    low = ff.halves(4.0, 1.0, v)[0]
    assert low == pytest.approx(ff.tab.der["Clp"] * ff.tab.b / (2 * v), rel=0.05)      # amortece como o Clp
    assert ff.halves(22.0, 1.0, v)[0] > 0                                             # autorrotação
    assert ff.halves(10.0, 0.0, v)[0] == pytest.approx(0.0, abs=1e-12)
    ff.asymmetry = 2.0
    assert ff.halves(6.0, 0.0, v)[0] < 0 < ff.halves(22.0, 0.0, v)[0]                  # direita levanta, depois cai
    ff.asymmetry = 0.0


def test_root_stall_obeys_and_tip_stall_drops_a_wing(show):
    """Mesma aeronave e mesmo piloto; só muda onde a asa estola."""
    import copy

    from aircraft.flight_show import build_chapters

    _, ff = show
    out = {}
    for where in ("raiz", "ponta"):
        f = copy.copy(ff)
        f.tab = t = copy.deepcopy(ff.tab)
        f.asymmetry, f._halves = 0.5, None
        x = np.abs(t.strip_y) / (t.b / 2)
        # Ponta: a parte externa passa do clmax antes e o aileron some. Raiz: ela passa depois.
        shift = (6.0 if where == "ponta" else -3.0) * x
        for m in (t.strip_cl, t.strip_cd):
            for j in range(m.shape[1]):
                m[:, j] = np.interp(t.alpha + shift[j], t.alpha, m[:, j])
        t.croll_da = t.croll_da * (np.interp(t.alpha, [13.0, 18.0], [1.0, 0.2]) if where == "ponta" else 1.0)
        c = build_chapters(f, 15.0, 11.0, keys=("estol",))[0][0]
        out[where] = c, dict(c.metrics)
    a, b = out["raiz"], out["ponta"]
    assert a[1]["controle no estol"].startswith("obedece") and b[1]["controle no estol"].startswith("não obedece")
    assert np.abs(a[0].data["phi"]).max() < 25 < np.abs(b[0].data["phi"]).max()
    assert np.ptp(a[0].data["phi"]) > 12                    # inclina para o lado pedido e volta
    assert not any("cai" in e for _t, e in a[0].events) and any("Piloto pede" in e for _t, e in a[0].events)


def test_gust_signs_and_calm_air(show):
    """Rajada de baixo aumenta α e a carga; a da direita derrapa para a direita."""
    from aircraft.flight_show import build_chapters

    _, ff = show
    c = build_chapters(ff, 15.0, 11.0, keys=("rajada",))[0][0]
    d, t = c.data, c.t
    a0 = d["alpha"][0]
    first = (t > 1.0) & (t < 1.6)
    assert d["alpha"][first].max() > a0 + 4 and d["n"][first].max() > 1.4
    assert d["updraft"].max() == pytest.approx(3.0, abs=0.05) and d["wind"].max() == pytest.approx(3.0, abs=0.05)
    k = int(np.argmax(d["wind"]))
    assert d["beta"][k] > 4                                    # vento relativo pelo lado direito
    assert ff.gust is None and ff._air == (0.0, 0.0)           # os outros capítulos voam em ar calmo


def test_landing_holds_centerline_in_crosswind():
    """Caranguejo na rampa, nariz alinhado no toque, descida suave."""
    from aircraft.flight_show import landing_chapter
    from aircraft.sim6dof import AeroTables, SimSettings, simulate

    ac = _plane()
    al = np.arange(-6.0, 19.0, 1.0)
    cl = np.where(al <= 14, 0.35 + 0.08 * al, 1.47 - 0.03 * (al - 14))
    hb = np.array([0.05, 0.2, 0.5, 5.0])
    der = dict(CLq=6.0, Cmq=-11.0, Cmadot=-4.0, CLadot=1.0, CYbeta=-0.3, Clbeta=-0.05, Cnbeta=0.06, CYp=0.0, Clp=-0.45,
               Cnp=-0.03, CYr=0.12, Clr=0.12, Cnr=-0.08)
    ctl = {"pitch": {"CL": 0.4, "Cm": -0.95, "CY": 0, "Cl": 0, "Cn": 0},
           "roll": {"CL": 0, "Cm": 0, "CY": 0, "Cl": -0.18, "Cn": 0.004},
           "yaw": {"CL": 0, "Cm": 0, "CY": 0.12, "Cl": 0.004, "Cn": -0.045}}
    tab = AeroTables(ac.reference_area, ac.reference_chord, ac.reference_span, al, cl, 0.035 + 0.05 * cl ** 2,
                     0.03 - 0.012 * al, 0.03, 1.47, hb, np.array([1.2, 1.1, 1.03, 1.0]), np.array([0.6, 0.8, 0.95, 1.0]),
                     np.zeros(4), der, ctl, {"pitch": 20.0, "roll": 18.0, "yaw": 25.0},
                     {"pitch": "profundor", "roll": "aileron", "yaw": "leme"}, lambda v: max(30 - 0.8 * v, 0), 0.0, 0.0)
    sim = simulate(tab, ac, SimSettings(mode="pouso", mass_kg=6.0, inertia=(0.35, 0.25, 0.55), crosswind_ms=3.0,
                                        main_gear_x=0.13, third_wheel_x=-0.2, gear_height_m=0.2, t_max=40.0))
    c = landing_chapter(sim, ac)
    e = sim.events
    k = int(np.searchsorted(sim.t, e["t_td"]))
    assert np.abs(sim.y[:k]).max() < 0.5 and e["y_max"] < 3.0 and 0 <= e["sink_td"] < 0.6
    approach = (sim.t > 3) & (sim.t < e["t_flare"])
    i = int(np.searchsorted(sim.t, e["t_td"]))
    crab, touch = sim.psi[approach].mean(), sim.psi[min(i, len(sim.psi) - 1)]
    assert crab > 5 and abs(touch) < 0.6 * crab                # nariz no vento, depois alinhado com a pista
    assert any("Toque" in x for _t, x in c.events) and dict(c.metrics)["vento de través, máximo"] == "3,0 m/s"


def test_two_aircraft_share_the_scene(show):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui_qt.flight3d import FlightCanvas, aligned

    s, _ = show
    b = copy.deepcopy(s)
    c = b.chapters[0]
    n = len(c.t)
    c.t = np.append(c.t, c.t[-1] + 2.0)
    c.data = {k: np.append(v, v[-1]) for k, v in c.data.items()}
    long = aligned(s, b)
    assert long.chapters[0].duration == pytest.approx(s.chapters[0].duration + 2.0) and len(s.chapters[0].t) == n
    cv = FlightCanvas()
    cv.set_show(s, b, ("A", "B"))
    cv.time = 1.0
    ch, f = cv.current()
    g = cv.other_frame(ch, f)[1]
    assert g["y"] - f["y"] > 0.5 * (s.aircraft.reference_span + b.aircraft.reference_span)     # sem se tocar
    img = cv.render(QSize(480, 270))
    assert not img.isNull() and cv.scene.hidden_from == 2 * cv.n_parts
    cv.set_show(s)
    assert cv.other is None and len(cv.parts) == cv.n_parts
    cv.render(QSize(320, 180))
    cv.deleteLater()
    app.processEvents()


def test_elevator_can_be_asked_to_reach_or_avoid_the_stall():
    from aircraft.control_sizing import ControlDesign, ControlSizer, size_controls

    ac = _plane()
    d = ControlDesign("pitch", 0.35, 0.0, 1.0, 25.0)
    z = ControlSizer(ac, _requirements(), _Curve(), ("pitch",))
    weak = ControlDesign("pitch", 0.2, 0.0, 1.0, 12.0)
    assert 0 < z.stall_usage(d) < z.stall_usage(weak)
    a, b = (size_controls(ac, _requirements(stall_reach=k), _Curve(), _bounds(), roles=("pitch",))
            for k in ("alcanca", "evita"))
    va = next(c for c in a.checks if "chegar ao estol" in c.name)
    vb = next(c for c in b.checks if "1° do estol" in c.name)
    assert va.ok and va.value <= 100 and (vb.ok or b.warnings)


def test_rotation_check_sees_the_gear_position():
    from types import SimpleNamespace as NS

    from aircraft.rotation import RotationCase, rotation_acceleration

    ac = _plane()
    al = np.arange(-4.0, 16.0, 1.0)
    pts = [NS(alpha=a, cl=0.35 + 0.08 * a, cd=0.04, cm=0.03 - 0.012 * a, deflection=0.0) for a in al]
    polar = NS(points=pts, cl_max=1.47)

    def accel(gear, mass=6.0):
        return rotation_acceleration(ac, polar, mass, RotationCase(gear, 0.2, 2.0, lambda _v: 22.0, length=1.0))
    assert accel(0.12) > accel(0.16) > accel(0.40) and accel(0.12) > 0 > accel(0.40)
    bare = copy.deepcopy(ac)
    bare.horizontal_tail.controls = []
    assert math.isnan(rotation_acceleration(bare, polar, 6.0, RotationCase(0.12, 0.2, 2.0, lambda _v: 22.0)))


# --------------------------------------------------------------------------- #
def test_wing_changes_keep_area_and_quarter_chord():
    from aircraft.stall_fix import add_washout, change_tip_airfoil, smallest, tip_ratio, widen_tip

    ac = _plane()
    r = min(tip_ratio(ac) + 0.2, 1.0)
    wide = widen_tip(ac, r)
    assert tip_ratio(wide) == pytest.approx(r) and wide.wing.area == pytest.approx(ac.wing.area)
    for a, b in zip(ac.wing.sections, wide.wing.sections):
        assert a.offset + 0.25 * a.chord == pytest.approx(b.offset + 0.25 * b.chord)
    tw = add_washout(ac, 3.0).wing.sections
    assert tw[0].twist == ac.wing.sections[0].twist and tw[-1].twist == pytest.approx(ac.wing.sections[-1].twist - 3.0)
    new = change_tip_airfoil(ac, "X").wing.sections
    assert new[-1].airfoil == "X" and new[0].airfoil != "X"
    from types import SimpleNamespace as NS

    hit = smallest(lambda x: (x, NS(ok=x >= 2.6)), 0.0, 6.0, 0.25)
    assert hit[0] == pytest.approx(2.75)
    assert smallest(lambda x: (x, NS(ok=False)), 0.0, 6.0, 0.25) is None


def test_straight_wing_stays_straight_when_the_tip_grows():
    from aircraft.stall_fix import widen_tip

    ac = _plane()
    secs = ac.wing.sections
    h = secs[-1].y
    for s in secs:
        s.chord = 0.4 - 0.25 * s.y / h
    w = widen_tip(ac, 0.8).wing.sections
    for s in w:
        assert s.chord == pytest.approx(w[0].chord + (w[-1].chord - w[0].chord) * s.y / h)


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("layout", ["up", "down", "both"])
@pytest.mark.parametrize("family", ["endplate", "winglet"])
def test_panel_method_handles_winglets(layout, family, tmp_path):
    """Normais para fora nos dois lados e CLα perto do VLM (antes saía sem sentido)."""
    from aircraft.mesh import build_mesh
    from aircraft.panel3d import PanelSolver, build_model
    from aircraft.vlm import VLMSolver
    from aircraft.winglet import WingletDesign, attach_winglets
    from pipelines.validation3d import naca4_dat

    ac = _plane()
    foils = {s.airfoil for x in ac.surfaces for s in x.sections}
    for f in foils | {"NACA0009"}:
        name = naca4_dat(tmp_path, 0, 4, 9.0) if f == "NACA0009" else naca4_dat(tmp_path, 2, 4, 12.0)
        (tmp_path / f"{f}.dat").write_text((tmp_path / f"{name}.dat").read_text())
    ac.surfaces = [ac.wing]
    p = attach_winglets(ac, WingletDesign(layout=layout, height=0.15, family=family, cant=20.0))
    m = build_model(p, tmp_path, n_chord=8)
    for g in (g for g in m.grids if g.kind == "wing"):
        n = g.shape[0] * g.shape[1]
        c = m.panels.center[g.start:g.start + n].reshape(*g.shape, 3)
        nn = (m.panels.normal * m.panels.area[:, None])[g.start:g.start + n].reshape(*g.shape, 3)
        assert np.all(np.sum((c - c.mean(1, keepdims=True)) * nn, axis=(1, 2)) > 0), g.name
    s = PanelSolver(m)
    v = VLMSolver(build_mesh(p), p.reference_area, p.reference_chord, p.reference_span, cg=(p.cg_x, 0, p.cg_z))
    a = (s.solve(5.0).cl - s.solve(1.0).cl) / 4
    b = (v.solve(5.0).cl - v.solve(1.0).cl) / 4
    assert a == pytest.approx(b, rel=0.10)
    assert abs(s.solve(4.0).cy) < 1e-3


def test_fuselage_reduces_directional_stability():
    from aircraft.geometry import Fuselage
    from aircraft.lateral import LateralAnalyzer, body_yaw_slope

    ac = _plane()
    ac.fuselage = None
    clean = LateralAnalyzer(ac).evaluate(4.0)
    ac.fuselage = Fuselage(length=1.3, max_width=0.14)
    an = LateralAnalyzer(ac)
    full = an.evaluate(4.0)
    body = body_yaw_slope(ac)
    assert body > 0 and full.cn_beta == pytest.approx(clean.cn_beta - body)
    assert sum(s.cn_beta for s in full.shares) == pytest.approx(full.cn_beta, rel=0.02)
    sw = an.sweep(4.0, 5.0, 2.5, derivatives=full)
    assert sw.cn[1] == pytest.approx(full.cn_beta * math.radians(2.5), rel=0.05)


def test_tunnel_wings_match_the_report_geometry(tmp_path):
    from pipelines.validation3d import METRICS, build_wing, compare, load_cases

    cases = load_cases()
    assert len(cases) == 7 and math.isnan(cases[1].reference["cdmin"])
    for c, mac_ft in zip(cases, (1.990, 1.592, 1.328, 1.990, 2.070, 1.656, 1.380)):
        assert c.mac / 0.3048 == pytest.approx(mac_ft, rel=0.007)                 # CMA da Tabela I
        assert c.span ** 2 / c.area == pytest.approx(c.aspect_ratio, rel=0.005)
    ac = build_wing(cases[0], tmp_path, stations=3)
    mid, tip = ac.wing.sections[1], ac.wing.sections[2]
    assert mid.twist / tip.twist == pytest.approx(0.2857, abs=1e-3)               # construção por réguas
    out = compare({k: 1.0 for k in METRICS}, {"cla": 1.04, "clmax": 1.2})
    assert out["cla"]["ok"] and not out["clmax"]["ok"] and "cdmin" not in out


# --------------------------------------------------------------------------- #
# Elevon (asa voadora)
# --------------------------------------------------------------------------- #
def _flying_wing() -> Aircraft:
    def sec(y, c, off, tw=0.0, foil="NACA0010"):
        return Section(y=y, chord=c, offset=off, twist=tw, dihedral=0.0, airfoil=foil)

    wing = LiftingSurface(name="asa", kind="wing", sections=[sec(0, .36, 0), sec(1.0, .20, .488, -3.0)], n_span=16,
                          n_chord=6, symmetric=True)
    fin = LiftingSurface(name="deriva", kind="vtail", sections=[sec(0, .20, 0), sec(.32, .12, .09)], n_span=5,
                         n_chord=4, symmetric=True, position=(.493, 1.0, 0.0))
    fin.controls = [ControlSurface("leme", .6, 0.0, .32, max_deflection=25.0)]
    ac = Aircraft(name="voadora", surfaces=[wing, fin])
    ac.empty_mass_kg, ac.cg_x = 2.0, .2785
    return ac


class _WingCurve:
    cl_max = 1.1

    def alpha_at(self, cl):
        return (cl - .05) / .075

    def cd_at(self, cl):
        return .015 + .05 * np.asarray(cl, float) ** 2


def _wing_requirements(**kw):
    base = dict(mass=2.8, cg_x=.2785, rho=1.156, v_stall=8.7, v_rotation=9.6, v_approach=11.3, v_max=14.6,
                v_hinge=14.6, inertia=(.175, .0162, .153), gear_x=.2985, thrust_vr=28.0, crosswind=2.0)
    base.update(kw)
    return _requirements(**base)


@pytest.fixture(scope="module")
def elevon():
    from aircraft.control_sizing import SizingBounds, size_controls

    b = {"elevon": SizingBounds((.18, .42), (.1, .75), (.88, .97), (12, 25))}

    def hinge(plane):
        return {c.name: 0.05 * c.max_deflection for s in plane.surfaces for c in s.controls}

    return size_controls(_flying_wing(), _wing_requirements(), _WingCurve(), b, roles=("elevon",), hinge=hinge)


def test_elevon_shares_travel_and_meets_both_requirements(elevon):
    d = elevon.designs["elevon"]
    assert elevon.feasible, [c.to_row() for c in elevon.checks]
    assert {"aceleração na rotação", "curso usado na trimagem", "tempo para 30°"} <= {c.name for c in elevon.checks}
    assert d.pitch > 0 and d.roll > 0 and d.pitch + d.roll == pytest.approx(d.deflection)
    assert len(elevon.verification) == 2 and all(abs(v["diferença [%]"]) < 9 for v in elevon.verification)
    # Um par no mesmo trecho, com a soma dos cursos no batente, e o servo com o curso total.
    a, r = [c for c in elevon.aircraft.wing.controls]
    assert (a.antisymmetric, r.antisymmetric) == (False, True)
    assert (a.y_start, a.y_end, a.hinge_chord) == (r.y_start, r.y_end, r.hinge_chord)
    assert a.max_deflection + r.max_deflection == pytest.approx(d.deflection)
    assert elevon.torque["elevon"] == pytest.approx(0.05 * d.deflection, rel=1e-6)


def test_elevon_pitch_power_matches_constant_lift_solve(elevon):
    """Cmδ + SM·CLδ é o momento que sobra quando α devolve a sustentação perdida."""
    from aircraft.control_sizing import ControlSizer
    from aircraft.controls import ControlAnalyzer

    ac, d = _flying_wing(), elevon.designs["elevon"]
    sizer = ControlSizer(ac, _wing_requirements(), _WingCurve(), ("elevon",))
    solve = ControlAnalyzer(elevon.aircraft).solver.solve
    p0, p1, up = solve(4.0), solve(5.0), solve(4.0, deflections={"elevon_arfagem": -5.0})
    da = (p0.cl - up.cl) / (p1.cl - p0.cl)
    back = solve(4.0 + da, deflections={"elevon_arfagem": -5.0})
    assert back.cl == pytest.approx(p0.cl, abs=2e-3)
    assert (back.cm - p0.cm) / math.radians(-5.0) == pytest.approx(sizer._pitch_power(d), rel=0.10)


def test_elevon_replaces_overlapping_controls_and_is_found_again(elevon):
    from aircraft.control_sizing import ControlSizer, apply_designs

    ac = _flying_wing()
    ac.wing.controls = [ControlSurface("flape", .75, 0.0, .3), ControlSurface("aileron", .75, .7, .97, antisymmetric=True)]
    new = apply_designs(ac, elevon.maps, elevon.designs)
    assert [c.name for c in new.wing.controls] == ["flape", "elevon_arfagem", "elevon_rolagem"]
    again = apply_designs(new, elevon.maps, elevon.designs)
    assert [c.name for c in again.wing.controls] == ["flape", "elevon_arfagem", "elevon_rolagem"]
    now = ControlSizer(elevon.aircraft, _wing_requirements(), _WingCurve(), ("elevon",)).current()["elevon"]
    assert now.as_tuple() == pytest.approx(elevon.designs["elevon"].as_tuple(), abs=1e-3)


def test_elevon_moves_as_one_part_and_one_servo(elevon):
    from aircraft.hinge import analyze_hinge
    from aircraft.scene3d import build_parts, part_deflection
    from core.config import Analysis3DConfig, HingeConfig

    names = {"pitch": "elevon_arfagem", "roll": "elevon_rolagem"}
    parts = [p for p in build_parts(elevon.aircraft, np.zeros((0, 3)), names) if p.name == "elevon_arfagem"]
    assert len(parts) == 2
    got = sorted(part_deflection(p, {"pitch": -6.0, "roll": 4.0}) * p.gain for p in parts)
    assert got == pytest.approx([-10.0, -2.0])
    h = analyze_hinge(elevon.aircraft, Analysis3DConfig(), HingeConfig(), 14.6, alphas=[0.0, 8.0])
    one = [c for c in h.controls if "elevon" in c.name]
    assert len(one) == 1 and one[0].max_deflection == pytest.approx(elevon.designs["elevon"].deflection)


def test_elevon_is_automatic_only_without_a_horizontal_tail():
    from core.config import ConfigError, ControlSizingConfig
    from core.preflight import check
    from core.config import AppConfig

    wing, plane = _flying_wing(), _plane()
    assert ControlSizingConfig().uses_elevon(wing) and not ControlSizingConfig().uses_elevon(plane)
    assert not ControlSizingConfig(pitch_roll="separados").uses_elevon(wing)
    with pytest.raises(ConfigError):
        ControlSizingConfig(pitch_roll="x").validate()
    c = AppConfig()
    c.performance.control_sizing.pitch_roll = "elevon"
    assert any("asa voadora" in i.text for i in check("control_sizing_tab", c, plane, with_vlm=False))


# --------------------------------------------------------------------------- #
# Torção rápida no VLM, α além da tabela e malha de busca
# --------------------------------------------------------------------------- #
def test_repeated_twist_solves_match_the_direct_one(elevon):
    """A partir da segunda torção o VLM reaproveita a inversa: o resultado é o mesmo."""
    from aircraft.controls import ControlAnalyzer

    s = ControlAnalyzer(elevon.aircraft).solver
    n = s.mesh.n_strips
    tw = np.random.default_rng(3).uniform(-0.3, 0.3, n)
    defl = {"elevon_arfagem": -8.0, "elevon_rolagem": 5.0}
    s._twist_cache = None
    direct = s.solve(12.0, deflections=defl, strip_twist=tw)
    assert s._twist_cache[1] is None
    s._twist_cache = None
    jac = s.twist_jacobian(12.0, defl, tw)
    for _ in range(3):
        s.solve(12.0, deflections=defl, strip_twist=0.4 * tw)
    fast = s.solve(12.0, deflections=defl, strip_twist=tw)
    assert s._twist_cache[1] is not None
    assert fast.strip_cl == pytest.approx(direct.strip_cl, abs=1e-6)
    assert (fast.cl, fast.cm, fast.cdi, fast.croll) == pytest.approx((direct.cl, direct.cm, direct.cdi, direct.croll),
                                                                     abs=1e-7)
    assert np.abs(s.twist_jacobian(12.0, defl, tw) - jac).max() < 0.02 * np.abs(jac).max()
    # Outra deflexão não pode herdar a matriz anterior.
    other = s.solve(12.0, strip_twist=tw)
    s._twist_cache = None
    assert other.cl == pytest.approx(s.solve(12.0, strip_twist=tw).cl, abs=1e-9)


def test_beyond_the_table_a_flat_plate_pushes_the_nose_down():
    from aircraft.controls import ControlAnalyzer
    from aircraft.flight_show import _deep_stall

    ac = _flying_wing()
    mesh = ControlAnalyzer(ac).solver.mesh
    wing = np.where((np.asarray(mesh.strip_surface) == 0) & (mesh.strip_y >= 0))[0]
    row = np.ones((3, len(wing)))
    d = _deep_stall(ac, mesh, wing, np.array([24.0, 25.0, 26.0]), [1.0] * 3, [0.3] * 3, [-0.05] * 3, row, 0.3 * row)
    assert d["alpha"][0] == 26.0 and d["alpha"][-1] == 90.0
    assert (d["cl"][0], d["cm"][0]) == (1.0, -0.05)                # emenda sem salto
    assert abs(d["cl"][-1]) < 1e-6 and 1.0 < d["cd"][-1] < 1.5     # placa normal ao vento
    assert d["cm"][-1] < d["cm"][3] < -0.05


def test_stall_search_uses_a_lighter_wing_mesh_only():
    from aircraft.stall_fix import draft

    ac = _flying_wing()
    ac.wing.n_span, ac.wing.n_chord = 60, 12
    d = draft(ac)
    assert (d.wing.n_span, d.wing.n_chord) == (30, 8) and (ac.wing.n_span, ac.wing.n_chord) == (60, 12)
    assert d.wing.sections == ac.wing.sections

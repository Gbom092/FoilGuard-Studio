"""Winglets e endplates: geometria, física de referência e otimizador."""

from __future__ import annotations

import math

import pytest

from aircraft.geometry import Aircraft, LiftingSurface, Section, example_aircraft
from aircraft.mesh import build_mesh
from aircraft.vlm import VLMSolver
from aircraft.winglet import (
    LOWER_NAME,
    UPPER_NAME,
    WingletDesign,
    WingletEvaluator,
    attach_winglets,
    estimated_section_cd,
    optimize_winglets,
    projected_extent,
)
from core.config import AppConfig


def _rect(h=0.0, tilts=(0.0,)):
    c, b = 0.5, 3.0
    surfaces = [LiftingSurface("asa", "wing", [Section(0, c), Section(b / 2, c)], n_span=16, n_chord=4)]
    if h > 0:
        for k, t in enumerate(tilts):
            surfaces.append(LiftingSurface(f"ep{k}", "vtail", [Section(0, c), Section(h, c)],
                                           position=(0, b / 2, 0), n_span=6, n_chord=4, tilt=t))
    plane = Aircraft(surfaces=surfaces, cg_x=0.12)
    plane.validate()
    return plane


def _oswald(plane):
    s = VLMSolver(build_mesh(plane), plane.reference_area, plane.reference_chord, plane.reference_span,
                  cg=(plane.cg_x, 0, 0)).solve(5.0)
    return s.cl ** 2 / (math.pi * plane.wing.aspect_ratio * s.cdi)


@pytest.mark.parametrize("hb", [0.05, 0.1])
def test_endplate_matches_hoerner(hb):
    """e/e0 = 1 + 1,9 h/b (Hoerner, Fluid-Dynamic Drag), h = altura total."""
    e0 = _oswald(_rect())
    up = _oswald(_rect(hb * 3.0, (0.0,))) / e0
    both = _oswald(_rect(hb * 3.0, (0.0, 180.0))) / e0
    assert up == pytest.approx(1 + 1.9 * hb, abs=0.03)
    assert both == pytest.approx(1 + 1.9 * 2 * hb, abs=0.04)


def test_up_and_down_are_mirror_images():
    e_up = _oswald(_rect(0.3, (0.0,)))
    e_down = _oswald(_rect(0.3, (180.0,)))
    assert e_up == pytest.approx(e_down, rel=0.01)


def test_tilt_zero_keeps_vertical_fin_unchanged():
    plane = _rect(0.3, (0.0,))
    mesh = build_mesh(plane)
    fin = mesh.surface_index == 1
    assert abs(mesh.normal[fin][:, 2]).max() < 1e-12
    assert abs(abs(mesh.control[fin][:, 1]) - 1.5).max() < 1e-12


def test_attach_and_extent():
    plane = example_aircraft()
    d = WingletDesign(layout="both", height=0.10, lower_ratio=0.5, cant=30.0)
    with_w = attach_winglets(plane, d)
    names = [s.name for s in with_w.surfaces]
    assert names[-2:] == [UPPER_NAME, LOWER_NAME]
    assert with_w.vertical_tail is plane.vertical_tail or with_w.vertical_tail.name == plane.vertical_tail.name
    ext = projected_extent(plane, d)
    assert ext["up"] == pytest.approx(0.10 * math.cos(math.radians(30)))
    assert ext["down"] == pytest.approx(0.05 * math.cos(math.radians(30)))
    assert ext["span"] == pytest.approx(plane.reference_span + 2 * 0.10 * 0.5)
    # Rodar de novo substitui, não acumula.
    again = attach_winglets(with_w, WingletDesign(layout="up"))
    assert [s.name for s in again.surfaces].count(UPPER_NAME) == 1
    assert LOWER_NAME not in [s.name for s in again.surfaces]


def test_endplate_is_perpendicular_to_wing():
    from aircraft.winglet import wing_tip, winglet_surfaces

    plane = example_aircraft()
    dih = wing_tip(plane)[4]
    d = WingletDesign(layout="both", family="endplate", cant=30.0, height=0.1)
    up, down = winglet_surfaces(plane, d)
    assert up.tilt == pytest.approx(-dih)
    assert down.tilt == pytest.approx(180.0 - dih)
    # Direção do endplate · direção da envergadura da ponta = 0.
    g = math.radians(dih)
    for s in (up, down):
        t = math.radians(s.tilt)
        assert math.sin(t) * math.cos(g) + math.cos(t) * math.sin(g) == pytest.approx(0.0, abs=1e-12)
    assert projected_extent(plane, d)["span"] == pytest.approx(
        plane.reference_span + 2 * 0.1 * math.sin(math.radians(180 - dih)), abs=1e-9)


def test_estimated_cd_is_plausible():
    assert 0.008 < estimated_section_cd(1e5) < 0.025
    assert estimated_section_cd(1e6) < estimated_section_cd(1e5)


@pytest.fixture(scope="module")
def cfg():
    c = AppConfig()
    w = c.performance.winglet
    w.samples, w.refine_iterations, w.refine_top = 24, 8, 1
    return c


def test_winglet_reduces_induced_drag(cfg):
    w = cfg.performance.winglet
    w.objective = "cdi"
    ev = WingletEvaluator(example_aircraft(), w, cfg.performance.analysis3d)
    m = ev.run(WingletDesign(layout="up", height=0.12))
    assert m.feasible
    assert m.cl_design == pytest.approx(w.design_cl, abs=1e-3)
    assert m.cdi < 0.95 * ev.baseline.cdi
    assert m.rbm > ev.baseline.rbm
    # Toe simétrico entre os winglets de cima e de baixo.
    up = ev.run(WingletDesign(layout="up", height=0.12, toe=3.0))
    down = ev.run(WingletDesign(layout="down", height=0.12, toe=3.0))
    assert up.cdi == pytest.approx(down.cdi, rel=0.02)


def test_lower_winglet_reduces_dihedral_effect(cfg):
    w = cfg.performance.winglet
    ev = WingletEvaluator(example_aircraft(), w, cfg.performance.analysis3d, need_lateral=True)
    up = ev.evaluate(WingletDesign(layout="up", height=0.12))
    down = ev.evaluate(WingletDesign(layout="down", height=0.12))
    assert up.cl_beta < ev.baseline.cl_beta < down.cl_beta


def test_optimizer_respects_constraints(cfg):
    w = cfg.performance.winglet
    w.objective = "cdi"
    w.max_span_m = example_aircraft().reference_span + 0.04
    w.max_height_down_m = 0.03
    try:
        ev = WingletEvaluator(example_aircraft(), w, cfg.performance.analysis3d)
        study = optimize_winglets(ev)
    finally:
        w.max_span_m = 0.0
        w.max_height_down_m = 0.0
    best = study.best
    assert best is not None and best.feasible
    assert best.span <= example_aircraft().reference_span + 0.04 + 1e-9
    assert best.height_down <= 0.03 + 1e-9
    assert best.cdi < study.baseline.cdi
    assert any(not m.feasible for m in study.evaluated)


def test_families_and_figures(cfg, tmp_path):
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.lateral import LateralAnalyzer
    from aircraft.winglet import figures

    w = cfg.performance.winglet
    w.families = ["winglet", "endplate"]
    try:
        ev = WingletEvaluator(example_aircraft(), w, cfg.performance.analysis3d)
        study = optimize_winglets(ev)
    finally:
        w.families = ["winglet"]
    fams = {m.design.family for m in study.evaluated}
    assert fams == {"winglet", "endplate"}
    assert all(m.design.cant == 0 for m in study.evaluated if m.design.family == "endplate")
    assert {k[0] for k in study.best_by_layout()} == {"winglet", "endplate"}
    plane = example_aircraft()
    best = attach_winglets(plane, study.best.design)
    comp = {}
    for key, p in (("base", plane), ("best", best)):
        comp[key] = {"polar": AircraftAnalyzer(p, None, cfg.performance.analysis3d).run([0.0, 4.0, 8.0]),
                     "sweep": LateralAnalyzer(p).sweep(4.0, 10.0, 5.0)}
    names = [p.name for p, _ in figures(study, plane, tmp_path, comp)]
    assert {"winglet_formato.png", "winglet_alpha.png", "winglet_beta.png", "winglet_nuvem.png"} <= set(names)


def test_lateral_objective_keeps_stability(cfg):
    w = cfg.performance.winglet
    w.objective = "lateral"
    try:
        ev = WingletEvaluator(example_aircraft(), w, cfg.performance.analysis3d)
        study = optimize_winglets(ev)
    finally:
        w.objective = "cdi"
    best = study.best
    assert best.cn_beta >= 0 and best.cl_beta <= 0
    assert best.score > 0


def test_pipeline(tmp_path, profiles_folder, config):
    from pipelines.context import build_context
    from pipelines.winglet import run_winglet

    w = config.performance.winglet
    w.samples, w.refine_iterations, w.refine_top = 12, 4, 1
    config.performance.analysis3d.alpha_max = 8.0
    config.performance.analysis3d.alpha_step = 4.0
    config.performance.analysis3d.n_reynolds = 1
    plane = example_aircraft(airfoil="NACA4412", tip_airfoil="NACA2412")
    for s in plane.surfaces:
        if s.kind != "wing":
            for sec in s.sections:
                sec.airfoil = "NACA2412"
    result = run_winglet(build_context(config, root=tmp_path), plane, profiles_folder)
    assert result.study.best is not None
    assert result.best_aircraft is not None
    assert result.outputs["report"][0].is_file()
    assert result.outputs["aircraft"][0].is_file()
    assert {"polar", "sweep"} <= set(result.comparison["best"])
    assert result.comparison["base"]["sweep"].derivatives.cn_beta != result.comparison["best"]["sweep"].derivatives.cn_beta
    back = Aircraft.load(result.outputs["aircraft"][0])
    assert any(s.tilt != 0 or s.name == UPPER_NAME for s in back.surfaces)


def test_apply_best_to_current_geometry_and_analyse(tmp_path, profiles_folder, config):
    """O formato escolhido vai para a geometria atual (não a da análise) e a análise completa roda com ele."""
    from aircraft.winglet import WINGLET_NAMES, attach_winglets
    from core.result_views import view, winglet_design, winglet_options
    from pipelines.aircraft import run_aircraft
    from pipelines.context import build_context
    from pipelines.winglet import run_winglet

    w = config.performance.winglet
    w.samples, w.refine_iterations, w.refine_top = 10, 2, 1
    a3 = config.performance.analysis3d
    a3.alpha_max, a3.alpha_step, a3.n_reynolds = 8.0, 4.0, 1
    plane = example_aircraft(airfoil="NACA4412", tip_airfoil="NACA2412")
    for s in plane.surfaces:
        if s.kind != "wing":
            for sec in s.sections:
                sec.airfoil = "NACA2412"
    result = run_winglet(build_context(config, root=tmp_path), plane, profiles_folder, generate_report=False)
    keys = [k for k, _m in winglet_options(result)]
    assert keys[0] == "best"
    cards, top = view("winglet_tab", result)
    assert cards and top and top[1][0][1] == "best"

    # Geometria editada depois da análise: o winglet entra nela, sem desfazer a edição.
    edited = plane.copy() if hasattr(plane, "copy") else __import__("copy").deepcopy(plane)
    edited.cg_x = plane.cg_x + 0.01
    design = winglet_design(result, "best")
    with_w = attach_winglets(edited, design, w.n_span)
    assert with_w.cg_x == pytest.approx(edited.cg_x)
    assert sum(s.name in WINGLET_NAMES for s in with_w.surfaces) >= 1
    again = attach_winglets(with_w, design, w.n_span)       # aplicar de novo substitui, não duplica
    assert sum(s.name in WINGLET_NAMES for s in again.surfaces) == sum(s.name in WINGLET_NAMES
                                                                      for s in with_w.surfaces)

    # O perfil do winglet (NACA0009) não está na pasta: é gerado, sem falha de perfil.
    out = run_aircraft(build_context(config, root=tmp_path), aircraft=with_w, profiles_folder=profiles_folder,
                       compute_payload=False, generate_plots=False, generate_report=False)
    assert out.polar is not None
    assert not [f for f in out.failures if f[0] == design.airfoil]

    # Salva e abre como projeto: o winglet continua lá.
    path = tmp_path / "com_winglet.yaml"
    with_w.save(path)
    back = Aircraft.load(path)
    assert [s.name for s in back.surfaces if s.name in WINGLET_NAMES] == \
        [s.name for s in with_w.surfaces if s.name in WINGLET_NAMES]

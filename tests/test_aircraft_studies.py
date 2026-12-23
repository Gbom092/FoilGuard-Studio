"""Estudos da aeronave 3D: VLM (fuselagem, esteira), convergência, XFLR5/AVL,
aeroelasticidade, BEMT/APC, Pareto, Monte Carlo, limites do CG, STL/DXF e CFD 3D."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from aircraft.geometry import example_aircraft


def _plane():
    return example_aircraft()


def test_fuselage_and_relaxed_wake_change_vlm_modestly():
    from aircraft.analysis import configure_solver
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver
    from core.config import Analysis3DConfig

    ac = _plane()
    mesh = build_mesh(ac)
    out = {}
    for key, cfg in (("base", Analysis3DConfig()), ("fus", Analysis3DConfig(fuselage_vlm=True)),
                     ("wake", Analysis3DConfig(wake_relax=2))):
        s = VLMSolver(mesh, ac.reference_area, ac.reference_chord, ac.reference_span, cg=(ac.cg_x, 0, 0))
        configure_solver(s, ac, cfg)
        a, b = s.solve(2.0), s.solve(6.0)
        out[key] = ((b.cl - a.cl) / 4.0, b.cm, s.solve(4.0, beta_deg=5.0).cn)
    slope0, slope_f = out["base"][0], out["fus"][0]
    # Upwash do corpo: mais inclinação de CL, poucos por cento.
    assert 1.01 < slope_f / slope0 < 1.2
    # Esteira alinhada: muda pouco a sustentação, mas muda.
    assert abs(out["wake"][0] / slope0 - 1) < 0.03
    assert out["wake"][2] != pytest.approx(out["base"][2], rel=1e-6)


def test_body_doublet_reproduces_cylinder_upwash():
    """Ao lado de um corpo longo, w/V = α R²/y² (cilindro em escoamento cruzado)."""
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    ac = _plane()
    s = VLMSolver(build_mesh(ac), ac.reference_area, ac.reference_chord, ac.reference_span)
    x = np.linspace(-20, 20, 4001)
    s.set_body(x, np.full_like(x, 0.1))
    a = math.radians(4.0)
    fs = np.array([math.cos(a), 0.0, math.sin(a)])
    v = s._body_velocity(np.array([[0.0, 0.3, 0.0]]), fs)
    assert v[0, 2] == pytest.approx(math.sin(a) * 0.1 ** 2 / 0.3 ** 2, rel=0.02)


def test_vlm_convergence_and_gci():
    from aircraft.studies3d import vlm_convergence

    r = vlm_convergence(_plane(), 4.0, 2.0)
    assert [l.panels for l in r.levels] == sorted(l.panels for l in r.levels)
    assert set(r.gci) == {"cl", "cdi", "cm", "cl_alpha", "neutral_point"}
    assert abs(r.levels[-1].cl - r.levels[0].cl) < 0.05
    assert "CL" in r.summary()


def test_avl_xflr5_roundtrip_and_polar_import(tmp_path):
    from aircraft.polar_io import read_xflr5_polar, write_avl, write_xflr5_plane
    from aircraft.xflr5 import import_plane

    ac = _plane()
    avl = write_avl(ac, tmp_path / "a.avl").read_text()
    assert avl.count("SURFACE") == 3 and "YDUPLICATE" in avl and "NACA" in avl
    back, _w = import_plane(write_xflr5_plane(ac, tmp_path / "a.xml"))
    assert back.reference_span == pytest.approx(ac.reference_span)
    assert back.reference_area == pytest.approx(ac.reference_area)
    assert back.cg_x == pytest.approx(ac.cg_x)
    txt = tmp_path / "T1-14 m_s-VLM2.txt"
    txt.write_text("xflr5 v6.61\n\nPlane name :  teste\n\n  alpha      Beta       CL          CDi        CDv"
                   "        CD         CY         Cl         Cm\n"
                   + "".join(f"  {a:6.3f}   0.000   {0.08 * a + 0.3:.5f}   0.01   0.02   {0.03 + 0.001 * a * a:.5f}"
                             f"   0   0   {-0.01 * a:.5f}\n" for a in range(-2, 11)))
    p = read_xflr5_polar(txt)
    assert p.alpha[0] == -2 and p.get("cl")[-1] == pytest.approx(1.1) and p.get("cm").size == 13


def test_aeroelastic_washout_and_divergence():
    from aircraft.studies3d import aeroelastic_loop

    ac = _plane()
    fwd = aeroelastic_loop(ac, 20.0, 1.2, 8.0, ei_root=150.0, gj_root=40.0, load_factor=2.0, elastic_axis=0.28)
    aft = aeroelastic_loop(ac, 20.0, 1.2, 8.0, ei_root=150.0, gj_root=40.0, load_factor=2.0, elastic_axis=0.45)
    assert fwd.converged and aft.converged
    assert fwd.deflection[-1] > 0.005
    # Eixo elástico atrás do centro aerodinâmico: torção a cabrar (wash-in) e
    # divergência a velocidade menor.
    assert aft.twist_deg[-1] > fwd.twist_deg[-1]
    assert math.isfinite(aft.v_divergence)
    assert not math.isfinite(fwd.v_divergence) or fwd.v_divergence > aft.v_divergence
    stiff = aeroelastic_loop(ac, 20.0, 1.2, 8.0, ei_root=1e5, gj_root=1e5, load_factor=2.0)
    assert np.max(np.abs(stiff.cl_flex - stiff.cl_rigid)) < 1e-3


def test_bemt_apc_and_electric_curve(tmp_path):
    from core.config import BatteryConfig, MotorConfig, PropellerConfig
    from performance.bemt import bemt_curve, read_apc_per3
    from performance.electric import ElectricPropulsion

    c = bemt_curve(0.5588, 0.254, 2, 6000)
    assert c.ct[0] > c.ct[len(c.ct) // 2] > 0 and 0.4 < c.j_zero_thrust / (0.254 / 0.5588) < 1.5
    assert 0.5 < float(np.max(c.efficiency)) < 0.9
    apc = tmp_path / "PER3_10x6E.dat"
    lines = []
    for rpm in (3000, 6000):
        lines += [f"         PROP RPM =     {rpm}", "", "  V      J     Pe     Ct     Cp    PWR   Torque  Thrust",
                  " (mph)  (Adv_Ratio)  -  -  -  (Hp)  (In-Lbf)  (Lbf)", ""]
        for k in range(12):
            j = 0.06 * k
            lines.append(f"  {k:.1f}  {j:.2f}  0.5  {0.11 * (1 - j / 0.66):.4f}  {0.05 * (1 - j / 0.9):.4f}  0.1  1.0  1.0")
    apc.write_text("\n".join(lines))
    a = read_apc_per3(apc, 5800)
    assert a.rpm == 6000 and a.ct[0] == pytest.approx(0.11) and len(a.blocks) == 2
    lin = ElectricPropulsion(MotorConfig(), PropellerConfig(), BatteryConfig())
    bem = ElectricPropulsion(MotorConfig(), PropellerConfig(coefficients="bemt"), BatteryConfig())
    apcm = ElectricPropulsion(MotorConfig(), PropellerConfig(coefficients="apc", apc_file=str(apc)), BatteryConfig())
    for m in (lin, bem, apcm):
        assert m.thrust(0.0) > m.thrust(15.0) >= 0.0
    assert bem.curve is not None and apcm.curve is not None and lin.curve is None


def test_score_expression_and_pareto_front():
    from aircraft.optimize import pareto_front
    from core.config import ConfigError, ConfigurationOptimizerConfig
    from core.score_expr import evaluate_expression

    assert evaluate_expression("10*carga + 5*carga/vazia", {"carga": 6, "vazia": 3}) == 70
    with pytest.raises(ValueError):
        evaluate_expression("__import__('os').system('x')", {})
    bad = ConfigurationOptimizerConfig(objective="score", score_expression="carga + foo")
    with pytest.raises(ConfigError):
        bad.validate()
    rows = [dict(carga=5.0, margem=0.10, envergadura=2.0, penalidade=0.0),
            dict(carga=6.0, margem=0.08, envergadura=2.0, penalidade=0.0),
            dict(carga=4.0, margem=0.09, envergadura=2.1, penalidade=0.0),    # dominado
            dict(carga=7.0, margem=0.12, envergadura=1.9, penalidade=2.0)]    # inviável
    assert sorted(pareto_front(rows)) == [0, 1]


def test_monte_carlo_and_cg_limits():
    from aircraft.studies3d import cg_limits, monte_carlo

    ac = _plane()

    class P:  # polar mínima
        neutral_point = ac.cg_x + 0.1 * ac.reference_chord
        cl_max = 1.4
        stall_cl = 1.4
        points = []

        @staticmethod
        def best_efficiency():
            class B:
                cl, cd, efficiency = 0.8, 0.06, 0.8 / 0.06
            return B()

    mc = monte_carlo(ac, P, n=400, sigma_cg=0.01, min_margin=0.05, payload_fn=lambda pol: 5.0, seed=1)
    mu, sd, _p5, _p95 = mc.stats("margem")
    assert mu == pytest.approx(0.1, abs=0.01) and sd == pytest.approx(0.01 / ac.reference_chord, rel=0.15)
    assert "P(margem < mínima)" in mc.summary()
    assert np.nanmean(mc.samples["carga"]) == pytest.approx(5.0, abs=0.05)

    class Ctl:
        forward_cg_limit = ac.cg_x - 0.03

    lim = cg_limits(ac, P, None, Ctl, 0.05)
    assert lim.forward_limit < ac.cg_x < lim.aft_limit
    assert not lim.warnings


def test_stl_dxf_and_panel_view(tmp_path):
    from aircraft.export3d import panel_delta_cp, panel_quads, read_stl_triangles, write_dxf, write_stl
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    ac = _plane()
    tris = read_stl_triangles(write_stl(ac, tmp_path / "a.stl"))
    assert tris.shape[1:] == (3, 3) and len(tris) > 1000
    span = tris[..., 1].max() - tris[..., 1].min()
    assert span == pytest.approx(1000 * ac.reference_span, rel=0.01)
    text = write_dxf(ac, tmp_path / "a.dxf", ribs_per_surface=6, spar=(0.3, 0.01, 0.006)).read_text()
    assert text.count("POLYLINE") >= 3 + 18 and "LONGARINA" in text and text.rstrip().endswith("EOF")
    m = build_mesh(ac)
    sol = VLMSolver(m, ac.reference_area, ac.reference_chord, ac.reference_span).solve(4.0)
    q = panel_quads(m)
    assert q.shape == (m.n_panels, 4, 3)
    cl_from_cp = np.sum(panel_delta_cp(sol, m) * m.area * m.normal[:, 2]) / ac.reference_area
    assert cl_from_cp == pytest.approx(sol.cl, rel=0.05)


class FakeFoam3D:
    """OpenFOAM falso para o CFD 3D: malha, casos, forças, y⁺ e pressão."""

    def __init__(self, ac, oscillate_at=None):
        self.ac = ac
        self.calls = []
        self.oscillate_at = oscillate_at
        self.runs = {}

    def __call__(self, case, script):
        self.calls.append((case.name, script))
        if script == "Allmesh":
            stls = sorted(p.stem for p in (case / "constant/triSurface").glob("*.stl"))
            assert stls == sorted(["asa", "profundor", "deriva"]) or "fuselagem" in stls
            snappy = (case / "system/snappyHexMeshDict").read_text()
            assert "wakeBox" in snappy and "firstLayerThickness" in snappy
            (case / "constant/polyMesh").mkdir(parents=True)
            (case / "constant/polyMesh/points").write_text("()")
            (case / "log.checkMesh").write_text("    cells:            812345\n    Mesh non-orthogonality Max: 61.2 "
                                                "average: 8\n    Max skewness = 3.1 OK.\nMesh OK.\n")
            (case / "mesh.done").write_text("ok")
            return 0
        info = __import__("json").loads((case / "case_info.json").read_text())
        alpha = info["alpha"]
        allrun = (case / "Allrun").read_text()
        resume = "decomposePar" not in allrun and "potentialFoam" not in allrun and info["ramp"] == 0 and \
            (case / "postProcessing").exists()
        n = self.runs.get(case.name, 0)
        self.runs[case.name] = n + 1
        osc = self.oscillate_at is not None and abs(alpha - self.oscillate_at) < 1e-9 and n == 0
        it0 = 0 if n == 0 else 100
        d = case / "postProcessing/forceCoeffs" / str(it0)
        d.mkdir(parents=True)
        rows = "".join(f"{it0 + i} {0.03:.4f} {0.08 * alpha + 0.2 + (0.05 * (-1) ** i if osc else 0):.5f} "
                       f"{-0.01 * alpha:.4f}\n" for i in range(1, 101))
        (d / "coefficient.dat").write_text("# Time Cd Cl CmPitch\n" + rows)
        for patch, frac in (("asa", 0.85), ("profundor", 0.1), ("deriva", 0.0)):
            dp = case / f"postProcessing/forceCoeffs_{patch}/0"
            dp.mkdir(parents=True, exist_ok=True)
            (dp / "coefficient.dat").write_text("# Time Cd Cl CmPitch\n" + "".join(
                f"{i} 0.01 {frac * (0.08 * alpha + 0.2):.5f} 0.0\n" for i in range(1, 51)))
        dy = case / "postProcessing/yPlus/0"
        dy.mkdir(parents=True, exist_ok=True)
        (dy / "yPlus.dat").write_text("# Time patch min max average\n100 asa 2 80 35\n100 profundor 1 50 28\n")
        t = case / str(it0 + 100)
        t.mkdir()
        for f in ("U", "p", "k", "omega", "nut"):
            vec = f == "U"
            body = "3((1 0 0) (1 0 0) (1 0 0))" if vec else "3(0.1 0.2 0.3)"
            (t / f).write_text(f"FoamFile {{}}\ninternalField   nonuniform List<{'vector' if vec else 'scalar'}> "
                               f"{body};\nboundaryField {{}}\n")
        # Pressão na asa: perfil de Cp sintético nas duas faces.
        ds = case / f"postProcessing/surfaces/{it0 + 100}"
        ds.mkdir(parents=True, exist_ok=True)
        lines = ["# x y z p"]
        w = self.ac.wing
        for y in np.linspace(0.02, w.sections[-1].y, 25):
            c = 0.32
            for u in np.linspace(0, 1, 30):
                for side in (1, -1):
                    cp = (-1.2 * (1 - u) if side > 0 else 0.3 * (1 - u))
                    lines.append(f"{u * c:.5f} {y:.5f} {side * 0.01:.5f} {cp * 0.5 * 15 ** 2:.5f}")
        (ds / "p_asa.raw").write_text("\n".join(lines))
        (case / "run.done").write_text("ok")
        return 0


def test_cfd3d_case_with_fake_runner(tmp_path):
    from flow.cfd3d import Case3DSettings, continuation_sequence, first_layer_height, run_cfd3d

    ac = _yaml_plane()
    assert continuation_sequence([0, 4, 8, -2, 2], 2.0) == [(2.0, None), (4.0, 2.0), (8.0, 4.0), (0.0, 2.0),
                                                           (-2.0, 0.0)]
    y1 = first_layer_height(15, 1.5e-5, 0.3, 30)
    assert 3e-4 < y1 < 3e-3
    fake = FakeFoam3D(ac, oscillate_at=4.0)
    s = Case3DSettings(alphas=[0.0, 4.0, 2.0], iterations=200, ramp_iterations=50, speed_ms=15.0)
    live = []
    r = run_cfd3d(ac, tmp_path / "cfd", s, runner=fake, live=live.append)
    assert [p.alpha for p in r.points] == [0.0, 2.0, 4.0]
    assert [p.cl for p in r.points] == pytest.approx([0.2, 0.36, 0.52], abs=0.02)
    first = (tmp_path / "cfd" / "a+02.0" / "Allrun").read_text()
    assert "fvSchemes.ramp" in first and "potentialFoam" in first          # partida do zero, com arranque
    warm = (tmp_path / "cfd" / "a+00.0" / "Allrun").read_text()
    assert "potentialFoam" not in warm and "fvSchemes.ramp" not in warm     # continuação
    p0 = next(p for p in r.points if p.alpha == 0.0)
    assert p0.warm_from == 2.0 and "0.1 0.2 0.3" in (tmp_path / "cfd" / "a+00.0" / "0" / "p").read_text()
    p4 = next(p for p in r.points if p.alpha == 4.0)
    assert p4.retried and "retomado" in p4.status and fake.runs["a+04.0"] == 2
    assert p4.by_patch["asa"][0] == pytest.approx(0.85 * 0.52, abs=0.01)
    assert p4.yplus["asa"] == (35.0, 80.0)
    assert r.mesh_quality["células"] == 812345 and r.mesh_quality["checkMesh"] == "OK"
    assert r.cp_sections and r.cp_sections[0][3].min() < -0.5               # Cp do extradorso
    # Segunda rodada: malha reaproveitada.
    fake.calls.clear()
    run_cfd3d(ac, tmp_path / "cfd", Case3DSettings(alphas=[6.0], iterations=200, ramp_iterations=50), runner=fake)
    assert fake.calls == [("a+06.0", "Allrun")]
    # Derrapagem: modelo inteiro (sem plano de simetria) e GCI em três malhas.
    fk = FakeFoam3D(ac)
    rb = run_cfd3d(ac, tmp_path / "cfd_b", Case3DSettings(alphas=[4.0], beta=5.0, iterations=200,
                                                         ramp_iterations=50), runner=fk, gci=True, gci_alpha=4.0)
    bm = (tmp_path / "cfd_b" / "malha" / "system" / "blockMeshDict").read_text()
    assert "symmetryPlane" not in bm and len(rb.gci_levels) == 3 and set(rb.gci) == {"CL", "CD", "Cm"}


def test_pipelines_end_to_end(tmp_path, config, profiles_folder):
    from pipelines.aircraft_studies import (run_aeroelastic, run_propeller, run_robustness, run_view3d,
                                            run_vlm_convergence, run_xflr5_compare)
    from pipelines.context import build_context
    from tests.test_stall import _plane as stall_plane

    plane = stall_plane(0.6)
    config.performance.analysis3d.n_reynolds = 1
    config.performance.analysis3d.alpha_step = 2.0
    st = config.performance.studies3d
    st.mc_samples = 20
    st.ae_ei_root, st.ae_gj_root = 200.0, 60.0
    ctx = build_context(config, root=tmp_path)
    r = run_vlm_convergence(ctx, plane)
    assert r.figures[0].is_file() and r.outputs["report"][0].is_file()
    x = run_xflr5_compare(build_context(config, root=tmp_path), plane, [], profiles_folder)
    base = x.base
    assert x.outputs["exports"][0].suffix == ".avl"
    a = run_aeroelastic(build_context(config, root=tmp_path), plane, profiles_folder, base=base)
    assert a.result.deflection.size and a.figures
    p = run_propeller(build_context(config, root=tmp_path))
    assert len(p.result.curves) >= 2 and len(p.figures) == 3   # coeficientes, tração, ao longo da pá
    rb = run_robustness(build_context(config, root=tmp_path), plane, profiles_folder, base=base)
    assert rb.result.mc.samples["margem"].size == 20 and len(rb.figures) == 2
    v = run_view3d(build_context(config, root=tmp_path), plane, profiles_folder, base=base)
    assert v.result.exports["STL"].is_file() and v.result.exports["DXF"].is_file() and v.figures[0].is_file()


def test_pareto_pipeline_small_budget(tmp_path, config, profiles_folder):
    from pipelines.aircraft_studies import run_pareto
    from pipelines.context import build_context
    from tests.test_stall import _plane as stall_plane

    plane = stall_plane(0.6)
    config.performance.analysis3d.n_reynolds = 1
    config.performance.analysis3d.alpha_step = 2.0
    oc = config.performance.configuration_optimizer
    oc.max_iterations, oc.population, oc.alpha_step = 1, 1, 4.0
    oc.optimize_chord = False
    oc.objective, oc.score_expression = "score", "10*carga - 2*envergadura"
    r = run_pareto(build_context(config, root=tmp_path), plane, profiles_folder)
    o = r.result.outcome
    assert o.objective == "score" and o.archive and o.evaluations >= 1
    assert all("merito" in row for row in o.archive)
    assert r.figures[0].is_file() and "Pontos na frente de Pareto" in r.result.summary()


def test_slipstream_bemt_radial_model():
    """Esteira com a distribuição radial da BEMT: mesma vazão e torque, outra forma."""
    from aircraft.slipstream import Propeller, propellers_from_config
    from core.config import ConfigError, PropulsionConfig, SlipstreamConfig
    from performance.bemt import radial_profile

    x, g, h = radial_profile(0.4064, 0.2032, 2, 7000, 10)
    assert np.trapezoid(2 * x * g, x) == pytest.approx(1.0)
    assert np.trapezoid(2 * x * x * h, x) == pytest.approx(1.0)
    assert g[0] == 0 and g[-1] == 0 and 0.4 < x[np.argmax(g)] < 0.9
    uni = Propeller(-0.2, 0, 0, 0.4064, 30, 10, rpm=7000)
    bem = Propeller(-0.2, 0, 0, 0.4064, 30, 10, rpm=7000, radial=(x, g, h))
    r = np.linspace(0, 0.3, 600)
    pts = np.column_stack([np.full_like(r, 0.3), r, np.zeros_like(r)])
    fu = np.trapezoid(2 * np.pi * r * uni.velocity(pts)[:, 0], r)
    fb = np.trapezoid(2 * np.pi * r * bem.velocity(pts)[:, 0], r)
    assert fb == pytest.approx(fu, rel=0.06)
    vb = bem.velocity(pts)[:, 0]
    assert vb[5] < 0.3 * vb.max()                       # quase nada perto do cubo
    cfg = SlipstreamConfig(enabled=True, thrust_n=30, rpm=7000, model="bemt")
    props = propellers_from_config(cfg, propulsion=PropulsionConfig())
    assert props and props[0].radial is not None and props[0].describe()["modelo da esteira"] == "BEMT (radial)"
    with pytest.raises(ConfigError):
        SlipstreamConfig(model="xyz").validate()


def test_curved_slipstream_and_propeller_normal_force():
    from aircraft.mesh import build_mesh
    from aircraft.slipstream import propellers_from_config
    from aircraft.vlm import VLMSolver
    from core.config import SlipstreamConfig

    ac = _plane()
    mesh = build_mesh(ac)
    out = {}
    for key, curved, nf in (("reto", False, False), ("curvo", True, False), ("normal", True, True)):
        cfg = SlipstreamConfig(enabled=True, thrust_n=30, rpm=7000, diameter_m=0.4, x_m=-0.25,
                               curved=curved, normal_force=nf)
        props = propellers_from_config(cfg, aircraft=ac, speed=10)
        s = VLMSolver(mesh, ac.reference_area, ac.reference_chord, ac.reference_span, cg=(ac.cg_x, 0, 0))
        s.set_slipstream(props)
        lo, hi = s.solve(0.0), s.solve(12.0)
        out[key] = ((hi.cm - lo.cm) / 12.0, (hi.cl - lo.cl) / 12.0)
        if key == "curvo":
            p = props[0]
            p.alpha_deg = 12.0
            _y, zc, _ty, tz = p.axis_path(np.array([0.0, 0.3]))
            assert zc[1] > p.z and tz[0] > 0          # sobe com o escoamento
            assert s.solve(12.0).cl == pytest.approx(hi.cl)   # cache por α consistente
    # Eixo curvo tira a empenagem da esteira em α alto: menos estável;
    # a força normal da hélice à frente do CG desestabiliza mais ainda.
    assert out["reto"][0] < out["curvo"][0] < out["normal"][0] < 0
    assert out["normal"][1] > out["curvo"][1]


def test_flutter_goland_wing():
    """Asa de Goland com modos assumidos: flutter perto de 137 m/s (Wright & Cooper)."""
    from aircraft.flutter import flutter_analysis, theodorsen
    from aircraft.geometry import Section

    assert abs(theodorsen(0.0) - 1) < 1e-12 and abs(theodorsen(1.0) - (0.5394 - 0.1003j)) < 2e-3
    ac = _plane()
    w = ac.wing
    foil = w.sections[0].airfoil
    w.sections = [Section(0.0, 1.8288, 0.0, 0, 0, foil), Section(6.096, 1.8288, 0.0, 0, 0, foil)]
    w.controls = []
    w.n_span = 20
    for s in ac.surfaces:
        if s is not w:
            s.position = (s.position[0] + 3.0, s.position[1], s.position[2])
    r = flutter_analysis(ac, 9.77e6, 0.987e6, 1.225, elastic_axis=0.33, cg_chord=0.43, gyration=0.538,
                         wing_mass_kg=35.71 * 6.096 * 2, stiffness_exponent=0, v_max=250, n_speeds=80,
                         lift_slope_ratio=1.0)
    assert 125 < r.flutter_speed < 150
    assert 10 < r.flutter_hz < 15
    assert 230 < r.divergence_speed < 320
    # CG na frente do eixo elástico: sem flutter na faixa.
    r2 = flutter_analysis(ac, 9.77e6, 0.987e6, 1.225, elastic_axis=0.33, cg_chord=0.25, gyration=0.538,
                          wing_mass_kg=35.71 * 6.096 * 2, stiffness_exponent=0, v_max=250, n_speeds=60,
                          lift_slope_ratio=1.0)
    assert not (r2.flutter_speed < 1.1 * r.flutter_speed)


def _yaml_plane():
    from aircraft.geometry import Aircraft

    return Aircraft.load(Path(__file__).resolve().parents[1] / "config" / "aeronave.yaml")


def _synthetic_polar(ac):
    from types import SimpleNamespace as NS

    from aircraft.mesh import build_mesh
    from aircraft.vlm import VLMSolver

    s = VLMSolver(build_mesh(ac), ac.reference_area, ac.reference_chord, ac.reference_span, cg=(ac.cg_x, 0, ac.cg_z))
    pts = []
    for a in np.arange(-6, 19, 1.0):
        sol = s.solve(min(a, 13))
        cl = sol.cl + 0.35 - (0.05 * (a - 13) ** 1.5 if a > 13 else 0.0)
        pts.append(NS(alpha=a, cl=cl, cd=0.04 + 0.06 * cl ** 2, cm=sol.cm - 0.02))
    return NS(points=pts)


def test_sim6dof_takeoff_landing_and_crosswind():
    from aircraft.sim6dof import SimSettings, build_tables, simulate

    ac = _yaml_plane()
    st = SimSettings(mass_kg=7.0, inertia=(0.6, 0.5, 1.0))
    tab = build_tables(ac, _synthetic_polar(ac), lambda v: max(35 - v, 0.0), st)
    d = tab.der
    # Convenção padrão: estável em arfagem, guinada e rolamento.
    assert d["Cmq"] < 0 and d["Cnbeta"] > 0 and d["Clbeta"] < 0 and d["Clp"] < 0 and d["Cnr"] < 0
    assert set(tab.roles) == {"pitch", "roll", "yaw"}
    assert tab.ge_cla[0] > 1.1 and tab.ge_cdi[0] < 0.6 and tab.ge_cla[-1] == 1.0
    r = simulate(tab, ac, st)
    e = r.events
    assert math.isfinite(e["x_lof"]) and 10 < e["x_lof"] < 150
    assert e["v_lof"] > e["vr"] and math.isfinite(e["x_target"]) and e["x_target"] > e["x_lof"]
    assert abs(e["y_max"]) < 1e-6 and "divergiu_s" not in e
    w = simulate(tab, ac, SimSettings(mass_kg=7.0, inertia=(0.6, 0.5, 1.0), crosswind_ms=3.0, gust_ms=3.0))
    assert 0.05 < w.events["y_ground"] < 3.0 and np.max(np.abs(w.rudder)) > 0.5
    land = simulate(tab, ac, SimSettings(mode="pouso", mass_kg=7.0, inertia=(0.6, 0.5, 1.0)))
    le = land.events
    assert math.isfinite(le["x_td"]) and 0 < le["sink_td"] < 1.0 and le["roll_landing"] > 5
    assert land.v[-1] < 1.0


def test_panel_method_sphere_and_aircraft():
    """Esfera: Cp = 1 − 9/4 sen²θ; aeronave: CLα e Cmα perto do VLM."""
    from aircraft.panel3d import Grid, PanelModel, PanelSet, PanelSolver, influence, run_panel_study

    quad = np.array([[[0, 0, 0], [1, 0, 0], [1.2, 0.8, 0], [0, 1, 0]]], float)
    ps = PanelSet.from_corners(quad)
    d, s = influence(np.array([[2.0, 1.0, 0.5]]), ps)
    assert d[0, 0] == pytest.approx(0.0107132, rel=1e-4) and s[0, 0] == pytest.approx(-0.0494962, rel=1e-4)
    nth, nph = 16, 24
    th, ph = np.linspace(0, math.pi, nth + 1), np.linspace(0, 2 * math.pi, nph + 1)
    P = np.array([[(math.cos(t), math.sin(t) * math.cos(f), math.sin(t) * math.sin(f)) for f in ph] for t in th])
    q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    ps = PanelSet.from_corners(q)
    if np.mean(np.sum(ps.normal * ps.center, 1)) < 0:
        ps = PanelSet.from_corners(q[:, ::-1])
    m = PanelModel(ps, [Grid("esfera", "body", 0, (nth, nph))], np.array([], int), np.array([], int),
                   np.zeros((0, 2, 3)), np.zeros((0, 3)), math.pi, 1, 1, np.zeros(3), np.zeros(len(ps), bool))
    sv = PanelSolver(m)
    sv._wake_matrix = lambda a: np.zeros((len(ps), 0))
    sol = sv.solve(0.0)
    theta = np.arccos(np.clip(ps.center[:, 0] / np.linalg.norm(ps.center, axis=1), -1, 1))
    eq = np.abs(theta - math.pi / 2) < 0.15
    assert np.mean(sol.cp[eq]) == pytest.approx(-1.25, abs=0.05)
    ac = _yaml_plane()
    r = run_panel_study(ac, [0.0, 4.0, 8.0])
    cla = np.polyfit(r.alphas, r.cl, 1)[0]
    cla_v = np.polyfit(r.alphas, r.vlm_cl, 1)[0]
    cma, cma_v = np.polyfit(r.alphas, r.cm, 1)[0], np.polyfit(r.alphas, r.vlm_cm, 1)[0]
    assert cla == pytest.approx(cla_v, rel=0.08) and cma == pytest.approx(cma_v, rel=0.25)
    assert r.cl[0] > 0.1                      # perfil arqueado: sustenta em α = 0 (o VLM plano, não)
    assert r.sections and r.sections[0][3].min() < -0.5
    rf = run_panel_study(ac, [0.0, 4.0], fuselage=True)
    assert np.all(np.isfinite(rf.cl)) and 0.6 < (rf.cl[1] - rf.cl[0]) / (r.cl[1] - r.cl[0]) < 1.2


# --------------------------------------------------------------------------- #
# Melhorias 1 e 2: VLM, fuselagem, esteira, BEMT, aeroelasticidade, 6-DOF,
# painéis viscosos, Monte Carlo com VLM e NSGA-II.
# --------------------------------------------------------------------------- #
def test_vlm_core_follows_panel_width():
    from aircraft.mesh import build_mesh
    from aircraft.vlm import VORTEX_CORE_PANEL_FRACTION, VLMSolver

    ac = _plane()
    mesh = build_mesh(ac)
    s = VLMSolver(mesh, ac.reference_area, ac.reference_chord, ac.reference_span)
    width = np.linalg.norm(mesh.vortex_b - mesh.vortex_a, axis=1)
    assert np.ndim(s.core_radius) == 1 and np.all(s.core_radius > 0)
    assert np.all(s.core_radius <= VORTEX_CORE_PANEL_FRACTION * width + 1e-12)
    assert mesh.corners is not None and mesh.corners.shape == (mesh.n_panels, 4, 3)


def test_panels_match_vlm_and_stitched_junction_is_closed():
    from aircraft.panel3d import PanelSet, build_model, influence, run_panel_study

    ac = example_aircraft("NACA4412")
    r = run_panel_study(ac, [0.0, 4.0])
    # Mesma curvatura (α_L0 por perfil fino) nos dois métodos.
    assert np.allclose(r.cl, r.vlm_cl, rtol=0.05)
    m = build_model(ac, fuselage=True)
    fus = ac.fuselage
    xw = ac.wing.position[0] + 0.5 * ac.wing.sections[0].chord
    sub = PanelSet.from_corners(m.panels.corners[~m.hidden])
    d, _ = influence(np.array([[xw, 0.0, fus.z_axis]]), sub)
    assert d.sum() == pytest.approx(-1.0, abs=5e-3)            # superfície fechada
    rf = run_panel_study(ac, [0.0, 4.0], fuselage=True)
    slope = lambda v: v[1] - v[0]                               # noqa: E731
    assert 0.9 < slope(rf.cl) / slope(r.cl) < 1.02


def test_vlm_body_carryover_is_modest():
    from aircraft.panel3d import zero_lift_angles
    from aircraft.studies3d import _solver
    from core.config import Analysis3DConfig

    ac = example_aircraft("NACA4412")
    z = zero_lift_angles(ac)
    k = []
    for fus in (False, True):
        v = _solver(ac, Analysis3DConfig(fuselage_vlm=fus), z)
        k.append(v.solve(4.0).cl - v.solve(0.0).cl)
    assert 1.0 <= k[1] / k[0] < 1.05


def test_curved_slipstream_uses_vlm_downwash():
    from aircraft.mesh import build_mesh
    from aircraft.slipstream import propellers_from_config
    from aircraft.vlm import VLMSolver
    from core.config import SlipstreamConfig

    ac = _plane()
    cfg = SlipstreamConfig(enabled=True, thrust_n=30, rpm=7000, diameter_m=0.4, x_m=-0.25, curved=True)
    props = propellers_from_config(cfg, aircraft=ac, speed=10)
    s = VLMSolver(build_mesh(ac), ac.reference_area, ac.reference_chord, ac.reference_span)
    s.set_slipstream(props)
    s.solve(8.0)
    xs, eps = props[0].eps_profile
    behind = xs > ac.wing.position[0] + ac.wing.sections[0].chord + 0.05
    assert np.all(eps[behind] > 0) and np.all(eps[xs < xs[2] - 1e-9] == 0)
    _y, zc, *_ = props[0].axis_path(np.array([0.0, 1.0]))
    assert np.all(np.isfinite(zc))


def test_bemt_blade_table_and_reynolds_sections(tmp_path):
    from performance.bemt import (TableSection, bemt_curve, bemt_point, blade_chord, generic_section,
                                  read_blade_table)

    d, p = 0.3556, 0.1524
    x = np.linspace(0.15, 1.0, 14)
    tab = np.column_stack([x * 7.0, blade_chord(x) * 7.0, np.degrees(np.arctan(p / (np.pi * x * d)))])
    f = tmp_path / "pa.csv"
    np.savetxt(f, tab, delimiter=";", header="r [pol]; c [pol]; beta", comments="")
    b = read_blade_table(f)
    assert b.x[-1] == pytest.approx(1.0) and b.pitch_at_75(d) == pytest.approx(p, rel=0.01)
    g = bemt_curve(d, p, 2, 8000, points=6)
    t = bemt_curve(d, p, 2, 8000, points=6, blade=b)
    assert np.allclose(g.ct, t.ct, atol=0.002)
    # Reynolds mais alto: menos arrasto de perfil.
    assert generic_section(0.05, 3e5)[1] < generic_section(0.05, 5e4)[1]
    sec = TableSection([5e4, 2e5], [np.array([-5.0, 10.0])] * 2, [np.array([-0.4, 1.2]), np.array([-0.4, 1.3])],
                       [np.array([0.03, 0.05]), np.array([0.015, 0.03])])
    cl_mid, cd_mid = sec(np.radians(10.0), 1e5)
    assert 1.2 < cl_mid < 1.3 and 0.03 < cd_mid < 0.05
    assert abs(sec(np.radians(60.0), 1e5)[0] - 0.9 * np.sin(np.radians(120.0))) < 1e-9
    e = bemt_point(d, p, 2, 8000, 8.0, elements=True, section=sec)
    assert e["reynolds"].min() > 1e4 and e["thrust"] > 0


def test_beam_modes_flutter_multimode_and_aileron_reversal():
    from aircraft.flutter import beam_modes, flutter_analysis
    from aircraft.geometry import ControlSurface, Section

    L, EI, GJ, m, I = 2.0, 50.0, 30.0, 0.8, 0.002
    yn, wb, W, wt, T = beam_modes(L, lambda y: EI, lambda y: GJ, lambda y: m, lambda y: I, 3, 2)
    assert wb[0] == pytest.approx(1.8751 ** 2 * np.sqrt(EI / (m * L ** 4)), rel=1e-3)
    assert wb[1] == pytest.approx(4.6941 ** 2 * np.sqrt(EI / (m * L ** 4)), rel=1e-3)
    assert wt[0] == pytest.approx(np.pi / 2 * np.sqrt(GJ / (I * L ** 2)), rel=1e-3)
    ac = _plane()
    w = ac.wing
    foil = w.sections[0].airfoil
    w.sections = [Section(0.0, 1.8288, 0.0, 0, 0, foil), Section(6.096, 1.8288, 0.0, 0, 0, foil)]
    w.controls = [ControlSurface("aileron", 0.75, 4.0, 6.0, antisymmetric=True)]
    w.n_span = 20
    for s in ac.surfaces:
        if s is not w:
            s.position = (s.position[0] + 3.0, s.position[1], s.position[2])
    r = flutter_analysis(ac, 9.77e6, 0.987e6, 1.225, elastic_axis=0.33, cg_chord=0.43, gyration=0.538,
                         wing_mass_kg=35.71 * 6.096 * 2, stiffness_exponent=0, v_max=250, n_speeds=50,
                         lift_slope_ratio=1.0, n_bending=3, n_torsion=2)
    assert len(r.mode_names) == 5 and r.damping.shape[1] == 5
    assert r.natural_hz[0] == pytest.approx(7.88, abs=0.1) and r.natural_hz[3] == pytest.approx(13.86, abs=0.1)
    assert 130 < r.flutter_speed < 145
    eff = r.roll_effectiveness
    assert eff[0] == pytest.approx(1.0, abs=0.02) and eff[-1] < eff[0]
    assert np.isfinite(r.reversal_speed) and r.reversal_speed > 50


def test_landing_gear_geometry_and_adaptive_pilot():
    from aircraft.geometry import Aircraft, LandingGear
    from aircraft.sim6dof import SimSettings, build_tables, simulate

    ac = _yaml_plane()
    ac.landing_gear = LandingGear("triciclo", main_x=ac.cg_x + 0.05, track=0.4, static_deflection_m=0.03)
    back = Aircraft.from_dict(ac.to_dict())
    assert back.landing_gear.main_x == pytest.approx(ac.cg_x + 0.05)
    assert np.isnan(back.landing_gear.third_x) and back.landing_gear.track == 0.4
    st = SimSettings(mass_kg=7.0, inertia=(0.6, 0.5, 1.0))
    tab = build_tables(ac, _synthetic_polar(ac), lambda v: max(35 - v, 0.0), st)
    assert tab.der["CLadot"] > 0 and tab.der["Cmadot"] < 0
    land = simulate(tab, ac, SimSettings(mass_kg=7.0, inertia=(0.6, 0.5, 1.0), mode="pouso"))
    e = land.events
    assert e["sink_td"] < 0.5 and "tail_strike_s" not in e and e["alpha_max"] < 12
    fixed = simulate(tab, ac, SimSettings(mass_kg=7.0, inertia=(0.6, 0.5, 1.0), pilot="fixo"))
    assert np.isfinite(fixed.events["x_lof"])


def test_panel_viscous_coupling_stalls_with_polar():
    from aircraft.panel3d import run_panel_study

    from tests.test_vlm_audit import _bank

    ac = example_aircraft("NACA4412")
    r = run_panel_study(ac, [4.0, 16.0], bank=_bank(), speed=15.0)
    assert r.viscous and np.all(r.cd_profile > 0.005)
    assert r.cl_visc[0] == pytest.approx(r.cl[0], rel=0.06)
    assert r.cl_visc[1] < r.cl[1] - 0.1 and r.stalled[1] > 0
    assert "CL viscoso" in r.rows()[0]


def test_monte_carlo_with_vlm_trim():
    from aircraft.studies3d import monte_carlo

    ac = _yaml_plane()

    class P:
        neutral_point = ac.cg_x + 0.1 * ac.reference_chord
        cl_max = 1.4
        stall_cl = 1.4
        points = []

        @staticmethod
        def best_efficiency():
            class B:
                cl, cd, efficiency = 0.8, 0.06, 0.8 / 0.06
            return B()

    mc = monte_carlo(ac, P, n=30, sigma_cg=0.01, vlm_trim={"speed": 14.0, "density": 1.2, "cd0": 0.03},
                     sigma_tail_inc=0.3)
    for k in ("alpha_trim", "de_trim", "cauda_N", "cdi_trim", "ld_trim"):
        assert np.isfinite(mc.samples[k]).all(), k
    # CG para trás: menos margem e profundor menos picado.
    order = np.argsort(mc.samples["cg"])
    assert mc.samples["margem"][order[0]] > mc.samples["margem"][order[-1]]
    assert "Profundor de trim (VLM) [°]" in mc.summary()


def test_nsga2_converges_and_respects_constraints():
    from aircraft.optimize import nsga2

    def zdt1(x):
        f1 = x[0]
        g = 1 + 9 * np.mean(x[1:])
        return (f1, g * (1 - np.sqrt(f1 / g))), max(0.0, 0.2 - f1), None

    front = nsga2(zdt1, [(0, 1)] * 5, 32, 120, 3)
    g = np.array([1 + 9 * np.mean(x[1:]) for x, _ in front])
    f1 = np.array([x[0] for x, _ in front])
    assert np.median(g) < 1.05 and f1.min() >= 0.2 - 1e-9 and np.ptp(f1) > 0.5

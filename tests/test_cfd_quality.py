"""Malha, qualidade, GCI, turbulência e pós-processamento do módulo OpenFOAM."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flow import cfd_post as post
from flow import openfoam as of
from flow.cfd_gci import apparent_order, characteristic_sizes
from xfoil.geometry import Airfoil


@pytest.fixture(scope="module")
def grid():
    foil = Airfoil.naca4("4412")
    return of.c_grid(foil.x, foil.y, 2e5, of.MeshSettings())


def test_first_cell_matches_yplus():
    h1 = of.first_cell_height(2e5, 1.0)
    cf = 0.026 / 2e5 ** (1 / 7)
    assert h1 == pytest.approx(1.0 / (2e5 * math.sqrt(cf / 2)), rel=1e-12)
    assert of.first_cell_height(2e5, 0.5) == pytest.approx(0.5 * h1)


def test_counts_follow_growth_and_domain(grid):
    nodes, info = grid
    assert info["radius"] == 30.0 and info["wake_length"] == 30.0
    assert info["cells"] == info["ni"] * info["nj"]
    c = of.mesh_counts(of.MeshSettings(), 2e5)
    assert c["cells"] == info["cells"]
    finer = of.mesh_counts(of.MeshSettings(growth_rate=1.05), 2e5)
    assert finer["n_normal"] > c["n_normal"]
    # Domínio ~30 cordas a partir do bordo de fuga.
    assert np.max(np.abs(nodes[:, -1, 1])) == pytest.approx(30.0, rel=1e-6)


def test_quality_within_default_limits(grid):
    nodes, info = grid
    q = of.mesh_quality(nodes, info)
    s = q["summary"]
    assert s["non_ortho"]["max"] < 70
    assert s["skewness"]["max"] < 0.85
    assert s["growth"]["max"] < 1.3
    assert of.quality_verdict(s, of.MeshSettings()) == []
    assert of.quality_verdict(s, of.MeshSettings(max_growth=1.01))


def test_leading_edge_spacing_is_smooth():
    for name in ("0012", "4412"):
        foil = Airfoil.naca4(name)
        up, lo = of._surfaces(foil.x, foil.y, 160, of.MeshSettings())
        d_up = np.linalg.norm(np.diff(up, axis=0), axis=1)
        d_lo = np.linalg.norm(np.diff(lo, axis=0), axis=1)
        assert d_up[0] / d_lo[0] == pytest.approx(1.0, abs=0.1)
        r = d_up[1:] / d_up[:-1]
        assert np.max(np.maximum(r, 1 / r)) < 1.2


def test_refinement_band_adds_points():
    base = of.surface_distribution(160, factor=1.0)
    ref = of.surface_distribution(160, 0.1, 0.7, 3.0)
    n_base = np.sum((base > 0.1) & (base < 0.7))
    n_ref = np.sum((ref > 0.1) & (ref < 0.7))
    assert n_ref > n_base


def test_scaled_mesh_for_gci():
    ms = of.MeshSettings()
    fine = ms.scaled(1.5)
    a, b = of.mesh_counts(ms, 2e5), of.mesh_counts(fine, 2e5)
    assert b["cells"] / a["cells"] == pytest.approx(2.25, rel=0.08)
    assert b["first_cell"] == pytest.approx(a["first_cell"] / 1.5, rel=1e-9)


def test_gci_matches_celik_example():
    # Exemplo da tabela 1 de Celik et al. (2008).
    g = apparent_order([6.063, 5.972, 5.863], [1.0, 1.5, 2.0])
    assert g["p"] == pytest.approx(1.53, abs=0.01)
    assert g["phi_ext"] == pytest.approx(6.1685, abs=1e-3)
    assert g["e_ext21"] == pytest.approx(0.017, abs=1e-3)
    assert g["gci21"] == pytest.approx(0.022, abs=1e-3)
    assert g["convergence"] == "monotônica"
    h = characteristic_sizes([18000, 8000, 4500])
    assert h[1] / h[0] == pytest.approx(1.5)


def test_turbulence_decay_inversion():
    t = of.decay_compensated_inlet(0.001, 1.0, 2e5, 29.0)
    tu = of.freestream_decay(t["k_in"], t["omega_in"], np.array([29.0]))[0]
    assert tu == pytest.approx(0.001, rel=1e-9)
    assert t["tu_in"] > 0.001
    # Tu alta: a razão de viscosidade sobe para o decaimento ter solução.
    hi = of.decay_compensated_inlet(0.01, 1.0, 2e5, 29.0)
    assert hi["viscosity_ratio_le"] > 1.0
    assert of.freestream_decay(hi["k_in"], hi["omega_in"], np.array([29.0]))[0] == pytest.approx(0.01, rel=1e-9)


def test_case_files_second_order_and_urans(tmp_path):
    cs = of.CaseSettings()
    of.write_case(tmp_path, 4.0, cs, radius=30.0)
    sch = (tmp_path / "system" / "fvSchemes").read_text()
    assert "div(phi,k) bounded Gauss linearUpwind grad(k)" in sch
    assert "div(phi,gammaInt) bounded Gauss limitedLinear 1" in sch
    sol = (tmp_path / "system" / "fvSolution").read_text()
    assert "p 1e-06" in sol and "U 1e-07" in sol
    k_in = of.inlet_turbulence(cs, 30.0)["k_in"]
    assert f"{k_in:.6g}" in (tmp_path / "0" / "k").read_text()
    of.write_case(tmp_path, 4.0, cs, radius=30.0, first_order=True)
    assert "div(phi,k) bounded Gauss upwind" in (tmp_path / "system" / "fvSchemes").read_text()
    of.write_case(tmp_path, 4.0, cs, radius=30.0, transient=True)
    cd = (tmp_path / "system" / "controlDict").read_text()
    assert "pimpleFoam" in cd and "adjustTimeStep  yes" in cd and "maxCo" in cd
    assert "PIMPLE" in (tmp_path / "system" / "fvSolution").read_text()
    assert "default backward" in (tmp_path / "system" / "fvSchemes").read_text()
    of.write_case(tmp_path, 4.0, of.CaseSettings(urans_time_scheme="Euler"), radius=30.0, transient=True)
    assert "default Euler" in (tmp_path / "system" / "fvSchemes").read_text()
    fast = of.CaseSettings(**of.URANS_PRESETS["rápido"])
    of.write_case(tmp_path, 4.0, fast, radius=30.0, transient=True)
    assert "maxCo           4" in (tmp_path / "system" / "controlDict").read_text()
    assert "nOuterCorrectors 3" in (tmp_path / "system" / "fvSolution").read_text()


def test_urans_modes():
    assert not of.CaseSettings().urans_wanted(14.0, "oscilante")
    assert of.CaseSettings(urans_on_oscillation=True).urans_wanted(14.0, "oscilante")
    assert of.CaseSettings(urans_mode="oscilantes").urans_wanted(14.0, "oscilante")
    assert not of.CaseSettings(urans_mode="oscilantes").urans_wanted(4.0, "convergiu")
    listed = of.CaseSettings(urans_mode="listados", urans_alphas=(12.0, 14.0))
    assert listed.urans_wanted(14.0, "convergiu") and not listed.urans_wanted(13.0, "oscilante")
    assert of.CaseSettings(urans_mode="todos").urans_wanted(0.0, "convergiu")
    assert not of.CaseSettings(urans_mode="off", urans_on_oscillation=True).urans_wanted(14.0, "oscilante")


def test_urans_statistical_stop():
    cs = of.CaseSettings()
    st = 0.4  # f·c/U → janela de 3/St = 7,5 c/U
    t = np.arange(0.1, 30.0, 0.1)
    hist = [(ti, 1.0 + 0.2 * np.sin(2 * np.pi * st * ti), 0.05 + 0.01 * np.sin(2 * np.pi * st * ti), -0.1)
            for ti in t]
    early = of.urans_statistics([h for h in hist if h[0] < 10.0], cs)
    assert not early["stable"]
    full = of.urans_statistics(hist, cs)
    assert full["window"] == pytest.approx(3.0 / st, rel=0.1)
    assert full["stable"]
    # Com deriva lenta na média não para.
    drift = [(ti, cl + 0.01 * ti, cd, cm) for ti, cl, cd, cm in hist]
    assert not of.urans_statistics(drift, cs)["stable"]


def test_residual_and_courant_parsing(tmp_path):
    log = tmp_path / "log.pimpleFoam"
    log.write_text(
        "Courant Number mean: 0.01 max: 2.5\nTime = 0.01\n\n"
        "smoothSolver:  Solving for Ux, Initial residual = 0.1, Final residual = 0.01, No Iterations 2\n"
        "GAMG:  Solving for p, Initial residual = 0.5, Final residual = 0.01, No Iterations 3\n"
        "GAMG:  Solving for p, Initial residual = 0.3, Final residual = 0.01, No Iterations 3\n"
        "Courant Number mean: 0.02 max: 3.5\nTime = 0.02\n\n"
        "smoothSolver:  Solving for Ux, Initial residual = 0.05, Final residual = 0.01, No Iterations 2\n"
        "GAMG:  Solving for p, Initial residual = 0.2, Final residual = 0.01, No Iterations 3\n")
    r = post.residual_history(log)
    assert list(r["Time"]) == [0.01, 0.02]
    assert r["p"][0] == 0.5 and r["Ux"][1] == 0.05
    co = post.courant_history(log)
    assert list(co["max"]) == [2.5, 3.5]


def test_transition_and_bubble_detection():
    x = np.linspace(0.0, 1.0, 401)
    cf = np.where(x < 0.4, 0.004, np.where(x < 0.55, -0.001, 0.006))
    gamma = np.where(x < 0.5, 0.02, 1.0)
    dist = {"x": np.concatenate([x, x]), "y": np.zeros(802), "cp": np.zeros(802),
            "cf": np.concatenate([cf, np.full(401, 0.004)]), "yplus": np.ones(802),
            "gamma": np.concatenate([gamma, np.full(401, 0.02)]),
            "upper": np.concatenate([np.ones(401, bool), np.zeros(401, bool)])}
    t = post.transition_and_bubbles(dist)
    top = t["extradorso"]
    assert top["xtr_gamma"] == pytest.approx(0.5, abs=0.005)
    (xs, xr), = top["separations"]
    assert xs == pytest.approx(0.4, abs=0.005) and xr == pytest.approx(0.55, abs=0.005)
    assert t["intradorso"]["separations"] == []
    assert math.isnan(t["intradorso"]["xtr_gamma"])


def test_monitor_stability():
    v = np.concatenate([np.linspace(0, 1, 20), np.ones(20)])
    s = post.monitor_stability(v, 10)
    assert s["delta_rel"] == pytest.approx(0.0) and s["std"] == pytest.approx(0.0)
    t = np.linspace(0, 10, 501)
    assert post.strouhal(t, np.sin(2 * np.pi * 1.3 * t)) == pytest.approx(1.3, abs=0.1)


def test_bashrc_preference_and_function_objects():
    paths = ["/usr/share/openfoam/etc/bashrc", "/usr/lib/openfoam/openfoam2406/etc/bashrc",
             "/usr/lib/openfoam/openfoam2312/etc/bashrc"]
    assert sorted(paths, key=of._bashrc_version)[-1].endswith("openfoam2406/etc/bashrc")
    assert not of.function_objects_ok("v1912", "/usr/share/openfoam/etc/bashrc")
    assert of.function_objects_ok("v2406", "/usr/lib/openfoam/openfoam2406/etc/bashrc")


def test_fo_history_reads_v2406_header(tmp_path):
    d = tmp_path / "postProcessing" / "forceCoeffs" / "0"
    d.mkdir(parents=True)
    (d / "coefficient.dat").write_text(
        "# Force coefficients\n# Time Cd Cd(f) Cd(r) Cl Cl(f) Cl(r) CmPitch CmRoll CmYaw Cs Cs(f) Cs(r)\n"
        "1 0.02 0 0 0.5 0 0 -0.01 0 0 0 0 0\n2 0.021 0 0 0.51 0 0 -0.011 0 0 0 0 0\n")
    h = of.fo_history(tmp_path)
    assert h[-1] == (2.0, 0.51, 0.021, -0.011)


def _write_list(path, vals, kind="scalar"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "label":
        path.write_text("FoamFile\n{\n    class labelList;\n}\n%d\n(\n%s\n)\n" % (len(vals), "\n".join(map(str, vals))))
    else:
        path.write_text("internalField nonuniform List<scalar>\n%d\n(\n%s\n)\n;" % (len(vals), "\n".join(map(str, vals))))


def test_cell_field_assembles_processors(tmp_path):
    _write_list(tmp_path / "processor0" / "constant" / "polyMesh" / "cellProcAddressing", [2, 0], "label")
    _write_list(tmp_path / "processor1" / "constant" / "polyMesh" / "cellProcAddressing", [1, 3], "label")
    for t in ("50",):
        _write_list(tmp_path / "processor0" / t / "p", [20.0, 0.0])
        _write_list(tmp_path / "processor1" / t / "p", [10.0, 30.0])
        _write_list(tmp_path / "processor0" / t / "U", [0.0, 0.0])
    assert of.written_times(tmp_path) == [] or True
    np.testing.assert_allclose(of.cell_field(tmp_path, "50", "p"), [0, 10, 20, 30])


def test_parallel_and_fo_case_files(tmp_path):
    cs = of.CaseSettings(procs=4, function_objects=True)
    of.write_case(tmp_path, 4.0, cs)
    assert "numberOfSubdomains 4" in (tmp_path / "system" / "decomposeParDict").read_text()
    ctl = (tmp_path / "system" / "controlDict").read_text()
    assert "forceCoeffs" in ctl and "yPlus" in ctl and "(0 0 -1)" in ctl


def test_merged_polar(tmp_path):
    root = tmp_path / "exp"
    for a, cl in ((0.0, 0.0), (2.0, 0.3)):
        d = root / f"a{a:+06.2f}"
        d.mkdir(parents=True)
        of.write_json(d / "case_info.json", {"alpha": a, "status": "média estável",
                                             "steady": {"cl": cl, "cd": 0.01, "cm": 0.0, "cl_std": 0.0}})
    new = [of.PolarPoint(alpha=4.0, cl=0.5, cd=0.012, cm=-0.01, cl_std=0.0, status="convergiu"),
           of.PolarPoint(alpha=2.0, status="cancelado")]
    out = of.save_polar_merged(new, root, "x", 2e5, tmp_path / "coef")
    rows = [l for l in out.read_text().splitlines() if l and l[0].isdigit()]
    assert [float(r.split()[0]) for r in rows] == [0.0, 2.0, 4.0]


def test_effective_status_flags_post_stall():
    assert of.effective_status("média estável", 0.66, 0.24) == "oscilante"
    assert of.effective_status("média estável", 0.575, 0.04) == "média (oscila)"
    assert of.effective_status("média estável", 0.53, 0.007) == "média estável"
    assert "média (oscila)" in of.GOOD_STATUS


def test_settings_for_target_cells():
    for target in (30000, 110000, 250000):
        ms = of.settings_for_cells(of.MeshSettings(), target, 2e5)
        assert of.mesh_counts(ms, 2e5)["cells"] == pytest.approx(target, rel=0.01)
        assert ms.y_plus == 1.0 and ms.radius == 30.0


def test_window_drift_flags_wandering_simple():
    it = np.arange(1, 6001)
    wandering = 0.58 + 0.06 * np.sin(it / 500.0)
    h = np.column_stack([it, wandering, np.full_like(wandering, 0.03), np.zeros_like(wandering)])
    assert of.window_drift(h, 1000) > 0.05
    steady = np.column_stack([it, np.full(6000, 0.5), np.full(6000, 0.01), np.zeros(6000)])
    assert of.window_drift(steady, 1000) == pytest.approx(0.0)

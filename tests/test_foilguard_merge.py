"""Testes das funcionalidades vindas do FoilGuard.

Cobrem: polares prontas na seleção, métricas de docilidade e trimagem,
método de painéis, túnel de vento LBM-LES (CPU) e pré-dimensionamento.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from design import quick
from flow import lbm as lbm_module
from flow.lbm import LBMWindTunnel, tau_from_reynolds
from flow.panel import HessSmith, resample_for_panels
from pipelines.context import build_context
from pipelines.selection import run_selection
from tests.conftest import make_polar
from xfoil.geometry import Airfoil
from xfoil.imported import (
    load_polar_file,
    load_polar_folder,
    looks_like_polar,
    profile_name_from_file,
)
from xfoil.polar import METRIC_NAMES, compute_metrics, stall_docility, trim_balance


def _write_foilguard_polar(path: Path, polar) -> Path:
    """Grava uma polar no formato dos ``coef_*.txt`` do FoilGuard (tabulado)."""
    lines = ["alpha\tCL\tCD\tCDp\tCM\tTop_Xtr\tBot_Xtr"]
    for a, cl, cd, cm in zip(polar.alpha, polar.cl, polar.cd, polar.cm):
        lines.append(f"{a:.6f}\t{cl:.6f}\t{cd:.6f}\t{cd / 3:.6f}\t{cm:.6f}\t0.5\t0.9")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Polares prontas
# --------------------------------------------------------------------------- #


class TestImportedPolars:
    def test_name_strips_prefix(self):
        assert profile_name_from_file("coef_e793.txt") == "e793"
        assert profile_name_from_file("S1223_coef.csv") == "S1223"

    def test_foilguard_format(self, tmp_path):
        path = _write_foilguard_polar(tmp_path / "coef_teste.txt", make_polar())
        assert looks_like_polar(path)
        polar = load_polar_file(path)
        assert polar.name == "teste"
        assert polar.metadata["source"] == "importada"
        assert polar.n_points == make_polar().n_points

    def test_geometry_is_not_a_polar(self, tmp_path, naca2412):
        path = naca2412.to_dat(tmp_path / "naca.txt")
        assert not looks_like_polar(path)

    def test_duplicate_alphas_and_bad_cd_dropped(self, tmp_path):
        path = tmp_path / "coef_x.txt"
        path.write_text(
            "alpha CL CD CM\n0 0.2 0.01 -0.05\n0 0.4 0.03 -0.05\n1 0.3 0.0 -0.05\n"
            "2 0.5 0.012 -0.05\n3 0.6 0.013 -0.05\n",
            encoding="utf-8",
        )
        polar = load_polar_file(path)
        assert polar.alpha.tolist() == [0.0, 2.0, 3.0]
        assert polar.cl[0] == pytest.approx(0.2)

    def test_semicolon_decimal_comma(self, tmp_path):
        path = tmp_path / "polar_br.csv"
        path.write_text("alpha;CL;CD\n0;0,2;0,010\n1;0,3;0,011\n2;0,4;0,012\n", encoding="utf-8")
        polar = load_polar_file(path)
        assert polar.cl.tolist() == pytest.approx([0.2, 0.3, 0.4])

    def test_name_clash_with_geometry(self, tmp_path):
        _write_foilguard_polar(tmp_path / "coef_NACA2412.txt", make_polar())
        polars, _ = load_polar_folder(tmp_path, taken_names=["NACA2412"])
        assert list(polars) == ["NACA2412 (polar)"]

    def test_selection_mixes_geometries_and_polars(self, config, tmp_path, profiles_folder):
        _write_foilguard_polar(profiles_folder / "coef_pronto.txt", make_polar("pronto", cl_max=1.9))
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert "pronto" in result.metrics
        assert result.n_analyzed == 5
        # A polar não é tratada como geometria nem vai para a quarentena.
        assert (profiles_folder / "coef_pronto.txt").is_file()
        assert not any("coef_pronto" in name for name, _ in result.failures)

    def test_selection_with_polars_only(self, config, tmp_path):
        folder = tmp_path / "so_polares"
        folder.mkdir()
        for i, clmax in enumerate((1.4, 1.6, 1.8)):
            _write_foilguard_polar(folder / f"coef_p{i}.txt", make_polar(f"p{i}", cl_max=clmax))
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=folder,
                               generate_plots=False, generate_report=False)
        assert set(result.metrics) == {"p0", "p1", "p2"}
        assert result.winners


# --------------------------------------------------------------------------- #
# Métricas novas
# --------------------------------------------------------------------------- #


class TestNewMetrics:
    def test_metric_names_registered(self):
        for name in ("docility", "CD_trim", "CL_CD_trim"):
            assert name in METRIC_NAMES

    def test_trim_balance_moment_equilibrium(self, config):
        trim = config.analysis.trim
        r = trim_balance(1.2, -0.30, 0.02, trim)
        # CM_ac + CL·(h_cg − h_ac) − eta·V_H·CL_t = 0  (positivo cabrando)
        residual = -0.30 + 1.2 * trim.cg_offset - trim.tail_efficiency * trim.tail_volume * r["CLt_trim"]
        assert residual == pytest.approx(0.0, abs=1e-12)
        assert r["CLt_trim"] < 0  # cauda empurra para baixo
        expected = (trim.tail_efficiency * trim.tail_area_ratio * r["CLt_trim"] ** 2
                    / (math.pi * trim.tail_aspect_ratio * trim.tail_oswald))
        assert r["CD_trim"] == pytest.approx(expected)

    def test_strong_moment_costs_more(self, config):
        mild = trim_balance(1.2, -0.05, 0.02, config.analysis.trim)
        strong = trim_balance(1.2, -0.35, 0.02, config.analysis.trim)
        assert strong["CD_trim"] > 5 * mild["CD_trim"]
        assert strong["CL_CD_trim"] < mild["CL_CD_trim"]

    def test_trim_metrics_in_compute(self, config):
        m = compute_metrics(make_polar(cm=-0.10), config.analysis)
        assert m["CD_trim"] > 0
        assert m["CL_CD_trim"] < m["CL_CDref"]

    def test_docility_bounds(self):
        alpha = np.arange(0, 20, 1.0)
        gentle = np.minimum(0.1 * alpha, 1.5)
        assert stall_docility(alpha, gentle) == 1.0
        abrupt = np.where(alpha <= 15, 0.1 * alpha, 0.6)
        assert stall_docility(alpha, abrupt) == 0.0

    def test_docility_unknown_without_post_stall(self):
        alpha = np.arange(0, 10, 1.0)
        assert math.isnan(stall_docility(alpha, 0.1 * alpha))


# --------------------------------------------------------------------------- #
# Método de painéis
# --------------------------------------------------------------------------- #


class TestPanelMethod:
    def _solver(self, digits: str) -> HessSmith:
        foil = Airfoil.naca4(digits)
        x, y = resample_for_panels(foil.x, foil.y, 160)
        return HessSmith(x, y)

    def test_symmetric_zero_lift(self):
        sol = self._solver("0012").solve(0.0)
        assert abs(sol.cl) < 1e-3
        assert abs(sol.cm_c4) < 1e-3

    def test_lift_slope_close_to_thin_airfoil(self):
        hs = self._solver("0012")
        slope = (hs.solve(4.0).cl - hs.solve(-4.0).cl) / 8.0
        # Teoria de perfil fino: 2π/rad = 0,1097/°; perfis espessos um pouco acima.
        assert 0.105 < slope < 0.13

    def test_pressure_and_kutta_joukowski_agree(self):
        sol = self._solver("2412").solve(5.0)
        assert sol.cl == pytest.approx(sol.cl_kj, rel=0.03)
        assert abs(sol.cd_p) < 0.01

    def test_cambered_moment_negative(self):
        sol = self._solver("4412").solve(0.0)
        assert sol.cl > 0.4
        assert -0.14 < sol.cm_c4 < -0.08

    def test_stagnation_point(self):
        sol = self._solver("0012").solve(3.0)
        assert sol.cp.max() == pytest.approx(1.0, abs=0.03)

    def test_velocity_field_masks_interior(self):
        hs = self._solver("0012")
        sol = hs.solve(0.0)
        u, v = hs.velocity_field(np.array([[0.3, 3.0]]), np.array([[0.0, 0.0]]), sol)
        assert np.isnan(u[0, 0])
        assert u[0, 1] == pytest.approx(1.0, abs=0.02)


# --------------------------------------------------------------------------- #
# LBM-LES
# --------------------------------------------------------------------------- #


class TestLBM:
    @pytest.fixture
    def contour(self):
        foil = Airfoil.naca4("2412")
        return resample_for_panels(foil.x, foil.y, 120)

    def test_tau_from_reynolds(self):
        tau = tau_from_reynolds(1000.0, 0.08, 100.0)
        assert (tau - 0.5) / 3 == pytest.approx(0.08 * 100 / 1000)
        assert tau_from_reynolds(1e7, 0.08, 100.0) == lbm_module.TAU_MIN["bgk"]

    def test_numpy_and_numba_agree(self, contour):
        if not lbm_module.HAS_NUMBA:
            pytest.skip("numba não instalado")
        a = LBMWindTunnel(*contour, alpha_deg=5, reynolds=800, nx=120, ny=60, use_numba=False)
        b = LBMWindTunnel(*contour, alpha_deg=5, reynolds=800, nx=120, ny=60, use_numba=True)
        a.step(40)
        b.step(40)
        assert np.allclose(a.f, b.f, atol=1e-10)
        assert a.coefficients() == pytest.approx(b.coefficients(), rel=1e-8)

    def test_mass_conserved_and_stable(self, contour):
        t = LBMWindTunnel(*contour, alpha_deg=4, reynolds=1500, nx=160, ny=80)
        t.step(800)
        rho = t.f.sum(axis=2)[~t.solid]
        assert np.all(np.isfinite(rho))
        assert abs(rho.mean() - 1.0) < 0.02

    def test_lift_and_drag_have_physical_sign(self, contour):
        t = LBMWindTunnel(*contour, alpha_deg=6, reynolds=1000, nx=200, ny=100)
        history = []
        for _ in range(12):
            t.step(150)
            history.append(t.coefficients())
        cl, cd = np.mean(history[-6:], axis=0)
        assert cl > 0.2
        assert cd > 0.0

    def test_alpha_change_moves_geometry(self, contour):
        t = LBMWindTunnel(*contour, alpha_deg=0, nx=120, ny=60)
        before = t.solid.copy()
        t.set_alpha(10)
        assert (before != t.solid).any()
        assert t.solid.sum() == pytest.approx(before.sum(), rel=0.1)

    def test_snapshot_fields(self, contour):
        t = LBMWindTunnel(*contour, nx=120, ny=60)
        t.step(10)
        s = t.snapshot()
        assert s.speed.shape == (60, 120)
        assert np.isnan(s.vorticity[t.solid]).all()


# --------------------------------------------------------------------------- #
# Pré-dimensionamento
# --------------------------------------------------------------------------- #


class TestQuickDesign:
    kwargs = dict(
        speed=14.0, empty_mass=6.0, wing_area_density=0.8,
        chord_range=(0.25, 0.5), span_range=(1.5, 2.6), rho=1.1,
    )

    def test_oswald_range(self):
        assert 0.5 <= quick.oswald_raymer(4) <= 0.95
        assert quick.oswald_raymer(6) > quick.oswald_raymer(15)

    def test_size_wing_respects_lift(self):
        r = quick.size_wing("p", 1.6, 0.02, quick.MISSION_PAYLOAD, **self.kwargs)
        assert r is not None
        weight = r.mass * quick.G
        lift = 0.5 * 1.1 * 14.0 ** 2 * r.area * r.cl_required
        assert lift == pytest.approx(weight, rel=1e-9)
        assert r.cl_required <= 0.9 * 1.6

    def test_stol_prefers_more_area(self):
        stol = quick.size_wing("p", 1.6, 0.02, quick.MISSION_STOL, **self.kwargs)
        speed = quick.size_wing("p", 1.6, 0.02, quick.MISSION_SPEED, **self.kwargs)
        assert stol.area > speed.area

    def test_infeasible_returns_none(self):
        kw = dict(self.kwargs, speed=3.0)
        assert quick.size_wing("p", 1.2, 0.02, quick.MISSION_PAYLOAD, **kw) is None

    def test_rank_orders_by_score(self):
        rows = quick.rank_profiles_for_mission(
            [{"name": "a", "cl_max": 1.4, "cd": 0.03}, {"name": "b", "cl_max": 1.8, "cd": 0.015}],
            mission=quick.MISSION_PAYLOAD, **self.kwargs,
        )
        assert [r.profile for r in rows] == ["b", "a"]

    def test_thrust_decreases_with_speed(self):
        assert quick.thrust_model(600, 0, 14) > quick.thrust_model(600, 15, 14)

    def test_power_curve_minimum_between_stall_and_top(self):
        c = quick.power_curve(10, 0.8, 2.2, 1.5, 0.03)
        j = int(np.argmin(c["power"]))
        assert 0 <= j < len(c["power"]) - 1
        assert c["v_max_range"] >= c["v_min_power"]

    def test_neutral_point_aft_of_quarter_chord(self):
        r = quick.neutral_point(0.35, 0.9, 2.4, 0.16, 0.85, tail_span=0.8)
        assert r["h_n"] > 0.25
        assert quick.recommended_cg(r["x_np"], 0.35, 0.1) < r["x_np"]

    def test_tail_sizing_weak_tail(self):
        r = quick.tail_sizing(0.9, 0.35, 0.85, cm_wing=-0.25, cl_max_wing=2.2,
                              cl_max_tail=0.3, static_margin=0.1)
        assert r["verdict"] == "cauda_fraca"

    def test_spar_elliptic_moment(self):
        r = quick.spar_check(10, 2.0, 16, "Fibra de carbono (tubo)", 3.0)
        assert r["moment"] == pytest.approx(3 * 10 * quick.G * 2.0 / (3 * math.pi))
        assert r["safety_factor"] > 0


# --------------------------------------------------------------------------- #
# Itens da segunda rodada
# --------------------------------------------------------------------------- #

from core.config import MetricSpec  # noqa: E402
from flow.crosscheck import crosscheck_airfoil, geometry_flags  # noqa: E402
from flow.lbm import build_links, periodic_average  # noqa: E402
from topsis.metrics import build_decision_matrix  # noqa: E402


class TestMissingCriteria:
    def _config(self, config):
        cfg = config.topsis
        cfg.metrics = {
            "CLmax": MetricSpec("benefit", 0.5),
            "docility": MetricSpec("benefit", 0.3),
            "CDref": MetricSpec("cost", 0.2),
        }
        return cfg

    def test_sparse_criterion_dropped(self, config):
        cfg = self._config(config)
        metrics = {f"p{i}": {"CLmax": 1.2 + 0.1 * i, "CDref": 0.01 + 0.001 * i,
                             "docility": (0.8 if i == 0 else float("nan"))} for i in range(4)}
        m = build_decision_matrix(metrics, cfg)
        assert "docility" not in m.criteria
        assert "docility" in m.dropped_criteria

    def test_docility_imputed_with_mean(self, config):
        cfg = self._config(config)
        metrics = {"a": {"CLmax": 1.2, "CDref": 0.01, "docility": 1.0},
                   "b": {"CLmax": 1.3, "CDref": 0.011, "docility": 0.0},
                   "c": {"CLmax": 1.4, "CDref": 0.012, "docility": 0.5},
                   "d": {"CLmax": 1.5, "CDref": 0.013, "docility": float("nan")}}
        m = build_decision_matrix(metrics, cfg)
        j = m.criteria.index("docility")
        assert m.raw[m.alternatives.index("d"), j] == pytest.approx(0.5)


class TestExtendPastStall:
    def test_rerun_when_peak_at_end(self, config, tmp_path, profiles_folder):
        config.analysis.alpha_max = 6.0   # o falso XFOIL ainda não estolou aqui
        config.analysis.extend_past_stall = 14.0
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        extended = [n for n, p in result.polars.items() if p.metadata.get("extended_past_stall")]
        assert extended
        assert any(np.isfinite(result.metrics[n]["docility"]) for n in extended)

    def test_disabled(self, config, tmp_path, profiles_folder):
        config.analysis.alpha_max = 6.0
        config.analysis.extend_past_stall = 0.0
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert not any(p.metadata.get("extended_past_stall") for p in result.polars.values())


class TestBouzidi:
    @pytest.fixture
    def contour(self):
        foil = Airfoil.naca4("2412")
        return resample_for_panels(foil.x, foil.y, 120)

    def test_q_in_unit_interval_and_varied(self, contour):
        t = LBMWindTunnel(*contour, alpha_deg=3, nx=160, ny=80)
        q = t.links.q
        assert np.all((q > 0) & (q <= 1))
        assert q.std() > 0.1          # não é a escadinha (q = 1/2 constante)

    def test_halfway_option(self, contour):
        t = LBMWindTunnel(*contour, nx=120, ny=60, interpolated=False)
        assert np.all(t.links.q == 0.5)

    def test_links_point_into_solid(self, contour):
        t = LBMWindTunnel(*contour, nx=120, ny=60)
        L = t.links
        ny, nx = t.solid.shape
        from flow.lbm import CX, CY
        assert np.all(~t.solid[L.y, L.x])
        assert np.all(t.solid[(L.y + CY[L.i]) % ny, (L.x + CX[L.i]) % nx])

    def test_less_sensitive_to_subcell_position(self, contour):
        x, y = contour
        spread = {}
        for interp in (True, False):
            cls = []
            for shift in (0.0, 0.5):
                t = LBMWindTunnel(x, y + shift / 56.0, alpha_deg=5, reynolds=800,
                                  nx=160, ny=80, interpolated=interp)
                for _ in range(16):
                    t.step(100)
                cls.append(np.mean([h[1] for h in t.history[-6:]]))
            spread[interp] = abs(cls[0] - cls[1])
        assert spread[True] < spread[False]


class TestPeriodicAverage:
    def test_sine_signal(self):
        t = np.linspace(0, 30, 3000)
        cl = 0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t)
        cd = 0.1 + 0.01 * np.sin(2 * np.pi * t)
        r = periodic_average(t, cl, cd)
        assert r["periodic"] == 1.0
        assert r["strouhal"] == pytest.approx(0.5, rel=0.02)
        assert r["cl"] == pytest.approx(0.8, abs=0.005)
        assert r["converged"] == 1.0

    def test_steady_signal(self):
        t = np.linspace(0, 10, 500)
        r = periodic_average(t, 0.5 + 0.2 * np.exp(-t), 0.1 + 0 * t)
        assert r["periodic"] == 0.0
        assert r["cl"] == pytest.approx(0.5, abs=1e-3)
        assert r["converged"] == 1.0

    def test_decaying_oscillation_not_converged(self):
        t = np.linspace(0, 12, 2400)
        cl = 0.5 + 0.4 * np.exp(-0.15 * t) * np.sin(2 * np.pi * 1.5 * t)
        r = periodic_average(t, cl, 0.1 + 0 * t)
        assert r["converged"] == 0.0

    def test_run_until_converged_returns_stats(self):
        foil = Airfoil.naca4("0012")
        x, y = resample_for_panels(foil.x, foil.y, 100)
        t = LBMWindTunnel(x, y, alpha_deg=0, reynolds=500, nx=120, ny=60)
        stats = t.run_until_converged(max_flow_times=12)
        assert abs(stats["cl"]) < 0.05
        assert stats["cd"] > 0


class TestCrossCheck:
    def test_clean_naca_passes(self):
        assert crosscheck_airfoil(Airfoil.naca4("4412")).ok

    def test_noisy_geometry_flagged(self):
        foil = Airfoil.naca4("2412")
        coords = foil.coords.copy()
        coords[:, 1] += np.random.default_rng(0).normal(0, 3e-4, len(coords))
        r = crosscheck_airfoil(Airfoil("ruidoso", coords))
        assert not r.ok
        assert r.noise > 8e-5

    def test_with_xfoil_inviscid(self, fake_xfoil):
        r = crosscheck_airfoil(Airfoil.naca4("2412"), fake_xfoil)
        assert len(r.xfoil_cl) >= 2
        assert np.isfinite(r.cl_rms) and np.isfinite(r.slope_ratio)

    def test_geometry_flags_clean(self):
        flags = geometry_flags(Airfoil.naca4("0012"))
        assert flags["max_kink_deg"] < 5
        assert flags["noise"] < 1e-5


class TestFlowInReport:
    def test_panel_figures_in_selection_report(self, config, tmp_path, profiles_folder):
        config.flow.report_mode = "panel"
        config.flow.report_top_n = 2
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=profiles_folder)
        assert len(result.flow_figures) == 2
        assert all(f.panel_image.is_file() for f in result.flow_figures)
        html = result.outputs["report"][0].read_text(encoding="utf-8")
        assert "Escoamento 2D dos vencedores" in html

    def test_none_mode(self, config, tmp_path, profiles_folder):
        config.flow.report_mode = "none"
        context = build_context(config, root=tmp_path)
        result = run_selection(context, input_folder=profiles_folder)
        assert result.flow_figures == []


class TestAircraftBridge:
    def test_generated_aircraft_is_valid(self):
        from aircraft.geometry import Aircraft

        data = quick.aircraft_from_sizing("t", "NACA4412", 2.4, 0.38, 8.0, 0.16, 0.8, 0.85, 0.13)
        plane = Aircraft.from_dict(data)
        plane.validate()
        assert plane.airfoil_names() == ["NACA4412", "NACA0009"]
        htail = next(s for s in plane.surfaces if s.kind == "htail")
        c_h = 0.16 / 0.8
        # braço entre quartos de corda
        assert htail.position[0] + 0.25 * c_h - 0.25 * 0.38 == pytest.approx(0.85)

    def test_rejects_bad_dimensions(self):
        with pytest.raises(ValueError):
            quick.aircraft_from_sizing("t", "X", 0, 0.3, 5, 0.1, 0.5, 0.8, 0.1)


# --------------------------------------------------------------------------- #
# Terceira rodada: LBM refinado, motores e OpenFOAM
# --------------------------------------------------------------------------- #

import shutil as _shutil  # noqa: E402

from flow import openfoam as of  # noqa: E402
from flow.lbm import LBMSolver, available_backends, resolve_backend  # noqa: E402


def _foil_xy(digits="2412", n=160):
    foil = Airfoil.naca4(digits)
    return resample_for_panels(foil.x, foil.y, n)


class TestRefinedLBM:
    def test_levels_nest_and_align(self):
        t = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=3, backend="numpy", reynolds=300)
        for parent, child in zip(t.levels, t.levels[1:]):
            assert child.h * 2 == parent.h
            i0, i1, j0, j1 = child.box
            assert child.x0 == parent.x0 + i0 * parent.h
            assert child.nx == 2 * (i1 - i0) + 1
            assert parent.frozen.any()

    def test_viscosity_scaling_between_levels(self):
        t = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=3, backend="numpy", reynolds=300)
        nus = [(lev.tau - 0.5) / 3 for lev in t.levels]
        assert nus[1] == pytest.approx(2 * nus[0])
        assert nus[2] == pytest.approx(2 * nus[1])
        assert t.effective_reynolds == pytest.approx(300, rel=1e-6)

    def test_numpy_numba_identical_multilevel(self):
        if "numba" not in available_backends():
            pytest.skip("numba não instalado")
        a = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=3, backend="numpy", reynolds=400, alpha_deg=4)
        b = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=3, backend="numba", reynolds=400, alpha_deg=4)
        a.step(6)
        b.step(6)
        for la, lb in zip(a.levels, b.levels):
            assert np.allclose(la.f, lb.f, atol=1e-11)

    def test_refined_matches_uniform(self):
        x, y = _foil_xy("0012")
        res = {}
        for L in (1, 2):
            t = LBMSolver(x, y, alpha_deg=6, reynolds=200, chord_cells=48, n_levels=L,
                          sgs="none", backend="numba" if "numba" in available_backends() else "numpy")
            for _ in range(10):
                t.step(max(int(48 / 0.08 / t.fine_steps_per_step / 2), 1))
            res[L] = np.mean([h[1] for h in t.history[-4:]]), np.mean([h[2] for h in t.history[-4:]])
        assert res[2][0] == pytest.approx(res[1][0], rel=0.05)
        assert res[2][1] == pytest.approx(res[1][1], rel=0.05)

    def test_sgs_auto(self):
        lo = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=2, reynolds=500, backend="numpy")
        hi = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=2, reynolds=1e5, backend="numpy")
        assert lo.sgs == "vreman"
        assert hi.sgs == "smagorinsky"

    def test_render_uses_finest_level(self):
        t = LBMSolver(*_foil_xy(), chord_cells=64, n_levels=2, backend="numpy", reynolds=300)
        t.step(2)
        img = t.render("speed", (-0.5, 2.0, -0.5, 0.5), width=200)
        assert img.shape == (80, 200)
        assert np.isnan(img).any() and np.isfinite(img).sum() > 0.8 * img.size

    def test_airfoil_outside_finest_box_rejected(self):
        with pytest.raises(ValueError):
            LBMSolver(*_foil_xy(), chord_cells=64, n_levels=2, alpha_deg=40, backend="numpy")

    def test_backend_resolution(self):
        assert resolve_backend("auto") in available_backends()
        if "cupy" not in available_backends():
            with pytest.raises(RuntimeError):
                resolve_backend("cupy")
        with pytest.raises(ValueError):
            resolve_backend("fortran")


class TestOpenFoamMesh:
    @pytest.mark.parametrize("digits", ["0012", "4412", "2421", "6409"])
    def test_c_grid_valid(self, digits):
        foil = Airfoil.naca4(digits)
        P, info = of.c_grid(foil.x, foil.y, 2e5)
        q = [P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]]
        area = 0.5 * sum(q[k][..., 0] * q[(k + 1) % 4][..., 1]
                         - q[(k + 1) % 4][..., 0] * q[k][..., 1] for k in range(4))
        assert (area > 0).all() or (area < 0).all()
        assert info["first_cell"] == pytest.approx(of.first_cell_height(2e5), rel=1e-9)

    def test_first_cell_scales_with_reynolds(self):
        assert of.first_cell_height(1e6) < of.first_cell_height(1e5)

    def test_polymesh_consistent(self, tmp_path):
        foil = Airfoil.naca4("0012")
        P, info = of.c_grid(foil.x, foil.y, 2e5, of.MeshSettings(n_surface=40, n_wake=15, n_normal=30))
        stats = of.write_polymesh(P, info, tmp_path)
        mesh = tmp_path / "constant" / "polyMesh"

        def body(name):
            text = (mesh / name).read_text()
            text = text[text.index("}") + 1:]
            start = text.index("(")
            return text[start + 1:text.rindex(")")].split("\n")

        owner = [int(v) for v in body("owner") if v.strip()]
        neigh = [int(v) for v in body("neighbour") if v.strip()]
        assert len(owner) == stats["faces"]
        assert all(o < n for o, n in zip(owner, neigh))
        counts = np.bincount(owner + neigh, minlength=stats["cells"])
        assert (counts == 6).all()          # hexaedros: 6 faces por célula
        assert (tmp_path / "constant" / "wall_geometry.npz").is_file()

    def test_wall_force_zero_for_uniform_pressure(self, tmp_path):
        foil = Airfoil.naca4("0012")
        P, info = of.c_grid(foil.x, foil.y, 2e5, of.MeshSettings(n_surface=40, n_wake=15, n_normal=30))
        stats = of.write_polymesh(P, info, tmp_path)
        t = tmp_path / "100"
        t.mkdir()
        n = stats["cells"]
        (t / "p").write_text("internalField nonuniform List<scalar>\n%d\n(\n%s\n)\n;" % (n, "\n".join(["0.7"] * n)))
        (t / "U").write_text("internalField nonuniform List<vector>\n%d\n(\n%s\n)\n;" % (n, "\n".join(["(0 0 0)"] * n)))
        cl, cd, cm = of.wall_coefficients(tmp_path, t, 4.0, 2e5)
        assert abs(cl) < 1e-6 and abs(cd) < 1e-6 and abs(cm) < 1e-6


class TestOpenFoamCase:
    def test_retheta_t(self):
        assert of.retheta_t(0.001) == pytest.approx(1136.5, rel=0.01)
        assert of.retheta_t(0.03) < of.retheta_t(0.005)

    def test_wsl_path(self):
        assert of.to_wsl_path("C:\\Users\\x\\caso") == "/mnt/c/Users/x/caso"

    def test_write_case_files(self, tmp_path):
        of.write_case(tmp_path, 5.0, of.CaseSettings(reynolds=3e5))
        for f in ("0/U", "0/p", "0/k", "0/omega", "0/nut", "0/ReThetat", "0/gammaInt",
                  "constant/transportProperties", "constant/turbulenceProperties",
                  "system/controlDict", "system/fvSchemes", "system/fvSolution"):
            assert (tmp_path / f).is_file(), f
        assert "kOmegaSSTLM" in (tmp_path / "constant/turbulenceProperties").read_text()
        assert "3.333333333e-06" in (tmp_path / "constant/transportProperties").read_text()

    def test_saved_polar_is_importable(self, tmp_path):
        pts = [of.PolarPoint(a, 0.1 * a, 0.01 + 0.001 * a * a, -0.05, 0.0, 3000, "convergiu")
               for a in (0.0, 2.0, 4.0, 6.0)]
        pts.append(of.PolarPoint(8.0, 0.8, 0.05, -0.05, 0.2, 4000, "oscilante"))
        path = of.save_polar(pts, "teste", 2e5, tmp_path)
        polar = load_polar_file(path)
        assert polar.metadata["reynolds"] == pytest.approx(2e5)
        assert polar.n_points == 4            # o ponto oscilante fica de fora

    def test_check_reports_missing(self):
        ok, msg = of.check_openfoam("native", "/nao/existe/bashrc")
        assert not ok


def _openfoam_available() -> bool:
    try:
        return of.check_openfoam("native")[0]
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _openfoam_available(), reason="OpenFOAM não instalado")
def test_openfoam_short_run(tmp_path):
    foil = Airfoil.naca4("0012")
    pts = of.run_polar(foil.x, foil.y, "n0012", [2.0], tmp_path,
                       of.CaseSettings(reynolds=2e5, iterations=40, write_interval=20, average_window=20,
                                       potential_init=False),
                       of.MeshSettings(n_surface=60, n_wake=20, n_normal=50, radius=15.0), workers=1)
    assert np.isfinite(pts[0].cl)
    # 40 iterações são só o começo do transitório: confere o sinal e a ordem.
    assert abs(pts[0].cl) < 3


class TestCudaKernels:
    def test_fallback_without_gpu(self):
        from flow import lbm
        if lbm.HAS_CUPY:
            pytest.skip("GPU presente: verificação real feita pelo motor")
        assert lbm.verify_cuda_kernels() is False

    def test_source_compiles(self):
        try:
            from cupy_backends.cuda.libs import nvrtc
        except Exception:
            pytest.skip("NVRTC indisponível")
        from flow.lbm import _CUDA_SOURCE
        prog = nvrtc.createProgram(_CUDA_SOURCE, "lbm.cu", [], [])
        nvrtc.compileProgram(prog, ["--gpu-architecture=compute_70"])
        assert len(nvrtc.getPTX(prog)) > 1000

    def test_short_run_not_nan(self):
        from flow.lbm import periodic_average
        t = np.linspace(0, 2, 50)
        avg = periodic_average(t, 1 + 0.1 * np.sin(9 * t), 0.05 + 0 * t)
        assert np.isfinite(avg["cl"]) and avg["converged"] == 0.0


def _naca0012(n=61):
    t = np.linspace(0, np.pi, n)
    x = (1 + np.cos(t)) / 2
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    return np.r_[x, x[::-1][1:]], np.r_[yt, -yt[::-1][1:]]


class TestLBMSweep:
    def test_parse_devices(self):
        from flow.lbm_sweep import gpu_count, parse_devices

        assert parse_devices("cpu,cpu") == ["cpu:0", "cpu:1"]
        assert parse_devices(parse_devices("cpu,cpu")) == ["cpu:0", "cpu:1"]
        if gpu_count() == 0:
            assert parse_devices("todas") == ["cpu:0"]
            with pytest.raises(ValueError):
                parse_devices("0")

    def test_alpha_range(self):
        from flow.lbm_sweep import alpha_range

        assert alpha_range(-2, 4, 2) == [-2, 0, 2, 4]

    def test_two_workers_queue(self, tmp_path):
        from flow.lbm_sweep import run_sweep, save_sweep

        x, y = _naca0012()
        events = []
        pts = run_sweep(x, y, [0, 2, 4], 300, {"mesh": "uniforme", "nx": 120}, "cpu,cpu",
                        max_flow_times=0.4, progress=lambda e, d, a, _: events.append((e, d, a)))
        assert [p.alpha for p in pts] == [0, 2, 4]
        assert all(p.usable for p in pts)
        assert pts[0].cl < pts[1].cl < pts[2].cl
        assert {d for e, d, _ in events if e == "start"} == {"cpu:0", "cpu:1"}
        path = save_sweep(pts, "n0012", 300, tmp_path)
        data = np.loadtxt(path, comments="#", skiprows=3)
        assert data.shape == (3, 6)

    def test_cancel(self):
        import threading

        from flow.lbm_sweep import run_sweep

        x, y = _naca0012()
        flag = threading.Event()
        threading.Timer(3.0, flag.set).start()
        pts = run_sweep(x, y, [0, 2, 4, 6], 300, {"mesh": "uniforme", "nx": 120}, "cpu",
                        max_flow_times=500, tolerance=1e-12, cancelled=flag.is_set)
        assert all(p.status in ("cancelado", "não rodado") for p in pts[1:])


class TestFusedLayout:
    """A reorganização usada pelos núcleos CUDA (índices planos) é idêntica ao
    caminho genérico; na GPU, os núcleos ainda se autoverificam contra ela."""

    @pytest.mark.parametrize("levels", [1, 3])
    def test_flat_equals_generic(self, levels):
        from flow.lbm import LBMSolver, to_numpy

        x, y = _naca0012()
        out = []
        for mode in (False, "flat"):
            s = LBMSolver(x, y, 6.0, 2000.0, chord_cells=64, n_levels=levels, backend="numpy")
            s._use_fused(mode)
            s.step(12)
            out.append(([to_numpy(l.f) for l in s.levels], s._fx, s._fy))
        for a, b in zip(out[0][0], out[1][0]):
            np.testing.assert_allclose(a, b, atol=1e-13)
        assert out[0][1] == pytest.approx(out[1][1], rel=1e-10)
        assert out[0][2] == pytest.approx(out[1][2], rel=1e-10)


def test_openfoam_export_case(tmp_path):
    """Cenário salvo: case.foam, último instante e figura dos campos."""
    from flow import openfoam as of

    ok, _ = of.check_openfoam("native")
    if not ok:
        pytest.skip("OpenFOAM não instalado")
    x, y = _naca0012()
    pts = of.run_polar(x, y, "N12", [4.0], tmp_path / "casos",
                       of.CaseSettings(reynolds=2e5, iterations=40, write_interval=20, average_window=20),
                       of.MeshSettings(n_surface=80, n_wake=30, n_normal=50), workers=1,
                       export_dir=tmp_path / "salvo")
    case = tmp_path / "salvo" / "N12_Re200000" / "a+04.00"
    assert pts[0].case_dir == str(case)
    assert (case / "case.foam").is_file() and (case / "campos.png").is_file()
    f = of.rans_fields(case)
    assert f["speed"].shape == f["cp"].shape == f["vorticity"].shape


def test_openfoam_case_speed_settings(tmp_path):
    of.write_case(tmp_path, 4.0, of.CaseSettings())
    sol = (tmp_path / "system" / "fvSolution").read_text()
    ctl = (tmp_path / "system" / "controlDict").read_text()
    assert "nNonOrthogonalCorrectors 0" in sol and "potentialFlow" in sol and "Phi" in sol
    assert "runTimeModifiable true" in ctl and "stopAt          endTime;" in ctl
    assert "div(div(phi,U))" in (tmp_path / "system" / "fvSchemes").read_text()
    assert of.request_stop(tmp_path)
    assert "stopAt          writeNow;" in (tmp_path / "system" / "controlDict").read_text()


def test_openfoam_stop_helpers_without_processes(tmp_path):
    assert of.stop_orphans("native", under=tmp_path) == 0
    of.stop_solver(tmp_path, "native")  # sem solver.pid: não faz nada
    of.stop_all_solvers()

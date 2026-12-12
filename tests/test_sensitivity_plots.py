"""Mapa ideal × anti-ideal, resposta à intensidade e tolerâncias da sensibilidade."""

from __future__ import annotations

import numpy as np
import pytest

from construction.simulator import (
    DefectCase, DefectOutcome, ProfileSensitivity, aggregate_sensitivity, compute_degradation,
    family_response, tolerance_limits,
)
from plots.sensitivity_plots import plot_defect_heatmap, plot_dose_response, plot_sensitivity_map
from xfoil.geometry import Airfoil
from xfoil.polar import Polar

BASE = {"CLmax": 1.9, "CLref": 1.2, "CDref": 0.018, "CL_CDref": 66.0, "alpha_stall": 12.0,
        "CMref": -0.22}


def _airfoil():
    t = np.linspace(0, np.pi, 41)
    x = (1 + np.cos(t)) / 2
    y = 0.06 * np.sin(t)
    return Airfoil("P", np.column_stack([np.r_[x, x[::-1][1:]], np.r_[y, -y[::-1][1:]]]))


def _outcome(family, key, value, effects, rep=0):
    m = dict(BASE)
    for k, e in effects.items():
        m[k] = BASE[k] * (1 + e * value)
    case = DefectCase(label=f"{family}_{value}_{rep}", base_label=f"{family}_{value}",
                      family=family, airfoil=_airfoil(), parameters={key: value}, realization=rep)
    polar = Polar(name=case.label, data={"alpha": np.zeros(1)}, metadata={}, status="ok")
    d, dl, pc = compute_degradation(BASE, m)
    return DefectOutcome(case=case, polar=polar, metrics=m, degradation=d, deltas=dl, percent=pc)


@pytest.fixture
def result():
    outs = [_outcome("roughness", "k", k, {"CLmax": -20.0, "CDref": 50.0}) for k in (0.001, 0.002)]
    outs += [_outcome("waviness", "amplitude", a, {"CLmax": -1.0}, r)
             for a in (0.01, 0.02) for r in range(2)]
    outs += [_outcome("trailing_gap", "gap", g, {"CMref": 20.0}) for g in (0.001,)]
    return ProfileSensitivity(profile="P", baseline_metrics=BASE, outcomes=outs)


def test_cm_is_measured_with_floor():
    d, _, pc = compute_degradation({"CMref": -0.002}, {"CMref": -0.012})
    # Sem piso seria -500%; com piso de 0,05 é -20%.
    assert pc["CMref"] == pytest.approx(-20.0)
    assert d["CMref"] == pytest.approx(0.20)


def test_family_response_starts_at_ideal(result):
    data = family_response(result, ["CLmax", "CDref"])
    rough = data["roughness"]
    assert rough["intensity"][0] == 0 and rough["CLmax"][0] == 0
    np.testing.assert_allclose(rough["CLmax"][1:], [-2.0, -4.0])
    # CD maior aparece como variação negativa (piora).
    assert rough["CDref"][-1] < 0
    assert len(data["waviness"]["intensity"]) == 3  # realizações agregadas


def test_tolerance_interpolates(result):
    rows = {r["defeito"].split(" ")[0]: r for r in tolerance_limits(result, ["CLmax"], 2.0)}
    assert rows["Rugosidade"]["CLmax [%c]"] == pytest.approx(0.1)  # -2% em k/c = 0,001
    assert str(rows["Ondulação"]["CLmax [%c]"]).startswith(">")


def test_mean_weights_families_equally(result):
    w = {"CLmax": 1.0}
    idx, fam, _, _ = aggregate_sensitivity(result.outcomes, w, worst_case=False)
    assert idx == pytest.approx(np.mean(list(fam.values())))


def test_plots_written(result, tmp_path):
    for fn in (plot_sensitivity_map, plot_dose_response, plot_defect_heatmap):
        assert fn(result, tmp_path).is_file()


def test_stall_table_and_absolute_tolerance(result, tmp_path):
    from construction.simulator import stall_table
    from plots.sensitivity_plots import plot_stall_effects

    BASE_ST = dict(BASE, alpha_stall=12.0, alpha_CLmax=13.0)
    outs = []
    for k, da, dcl in ((0.001, -1.0, -0.05), (0.002, -3.0, -0.15)):
        m = dict(BASE_ST, alpha_stall=12.0 + da, alpha_CLmax=13.0 + da, CLmax=1.9 + dcl)
        case = DefectCase(label=f"r{k}", family="roughness", airfoil=_airfoil(), parameters={"k": k})
        a = np.arange(-4, 18, 1.0)
        polar = Polar(name=case.label, data={"alpha": a, "CL": 0.1 * a, "CD": 0 * a + 0.02,
                                             "CM": 0 * a}, metadata={}, status="ok")
        d, dl, pc = compute_degradation(BASE_ST, m)
        outs.append(DefectOutcome(case=case, polar=polar, metrics=m, degradation=d, deltas=dl, percent=pc))
    res = ProfileSensitivity(profile="Q", baseline_metrics=BASE_ST, outcomes=outs)
    rows = stall_table(res)
    assert rows[0]["Δα estol [°]"] == pytest.approx(-3.0)
    assert rows[0]["ΔCLmax"] == pytest.approx(-0.15)
    tol = tolerance_limits(res, ["alpha_stall"], 1.0, absolute=True)[0]
    assert tol["alpha_stall [%c]"] == pytest.approx(0.1)  # 1° de antecipação em k/c = 0,001
    assert plot_stall_effects(res, tmp_path).is_file()


def test_defect_schematic_with_real_cases(tmp_path):
    from core.config import ConstructionConfig
    from construction.simulator import generate_defect_cases
    from plots.sensitivity_plots import plot_defect_schematic

    af = _airfoil()
    outs = []
    for c in generate_defect_cases(af, ConstructionConfig(), (1.0, 1.0)):
        p = Polar(name=c.label, data={"alpha": np.zeros(1)}, metadata={}, status="ok")
        m = dict(BASE) if c.family == "baseline" else dict(BASE, CLmax=1.8, alpha_stall=11.0)
        d, dl, pc = compute_degradation(BASE, m)
        outs.append(DefectOutcome(case=c, polar=p, metrics=m, degradation=d, deltas=dl, percent=pc))
    res = ProfileSensitivity(profile="S", baseline_metrics=BASE, outcomes=outs)
    assert plot_defect_schematic(res, tmp_path).is_file()


def test_monte_carlo_figure_and_table(tmp_path):
    from plots.sensitivity_plots import monte_carlo_table, plot_monte_carlo

    rng = np.random.default_rng(0)
    outs = []
    for a in (0.01, 0.02):
        for r in range(5):
            o = _outcome("waviness", "amplitude", a, {"CLmax": -2.0 * (1 + 0.3 * rng.standard_normal())}, r)
            o.case.base_label = f"w{a}"
            outs.append(o)
    res = ProfileSensitivity(profile="M", baseline_metrics=BASE, outcomes=outs)
    rows = monte_carlo_table(res)
    assert len(rows) == 2 and rows[0]["realizações ok"] == "5/5"
    assert rows[1]["ΔCLmax σ"] > 0
    assert plot_monte_carlo(res, tmp_path).is_file()
    single = ProfileSensitivity(profile="S", baseline_metrics=BASE, outcomes=outs[:1])
    assert plot_monte_carlo(single, tmp_path) is None


# --------------------------------------------------------------------------- #
# Novas imperfeições, lote (LHS), mapa na corda, envoltória, tornado, aprovação
# --------------------------------------------------------------------------- #

from construction import shape_errors as se  # noqa: E402
from construction.simulator import (  # noqa: E402
    generate_chordwise_cases,
    generate_lot_cases,
    lot_ranges,
)
from core.config import ConstructionConfig  # noqa: E402


def _polar_outcome(family, params, shift=0.0, label=None, rep=0):
    a = np.arange(-4.0, 14.0, 1.0)
    cl = 0.1 * a + 0.4 - shift
    cd = 0.010 + 0.0004 * a ** 2 + shift * 0.01
    case = DefectCase(label=label or f"{family}_{rep}", family=family, airfoil=_airfoil(),
                      parameters=params, realization=rep)
    polar = Polar(name=case.label, data={"alpha": a, "CL": cl, "CD": cd}, metadata={}, status="ok")
    m = {"CLmax": float(cl.max()), "CDmin": float(cd.min()), "CL_CDmax": float((cl / cd).max())}
    d, dl, pc = compute_degradation(m if family == "baseline" else BASE_P, m)
    return DefectOutcome(case=case, polar=polar, metrics=m, degradation=d, deltas=dl, percent=pc)


_a = np.arange(-4.0, 14.0, 1.0)
BASE_P = {"CLmax": float((0.1 * _a + 0.4).max()), "CDmin": 0.010,
          "CL_CDmax": float(((0.1 * _a + 0.4) / (0.010 + 0.0004 * _a ** 2)).max())}


@pytest.fixture
def full_result():
    base = _polar_outcome("baseline", {}, 0.0, "baseline")
    outs = [base,
            _polar_outcome("thickness", {"delta": -0.004}, 0.05, "t-"),
            _polar_outcome("thickness", {"delta": 0.004}, -0.02, "t+"),
            _polar_outcome("roughness", {"k": 0.001}, 0.1, "r1")]
    lot = [_polar_outcome("lot", {"roughness_k": 0.0005}, 0.02 * i, f"lot{i}", i) for i in range(8)]
    cw = [_polar_outcome("chordwise", {"x": x, "amplitude": 0.002}, 0.01 * k, f"cw{k}")
          for k, x in enumerate((0.1, 0.4, 0.8))]
    return ProfileSensitivity(profile="P", baseline_metrics=BASE_P, outcomes=outs, lot=lot,
                              chordwise=cw)


def test_shape_errors_change_only_target():
    f = Airfoil.naca4("2412")
    t0, c0 = se.max_thickness(f), se.max_camber(f)
    assert se.max_thickness(se.apply_thickness_error(f, 0.004)) == pytest.approx(t0 + 0.004, abs=2e-4)
    assert se.max_camber(se.apply_thickness_error(f, 0.004)) == pytest.approx(c0, abs=2e-4)
    assert se.max_camber(se.apply_camber_error(f, 0.003)) == pytest.approx(c0 + 0.003, abs=2e-4)
    sym = Airfoil.naca4("0012")
    assert se.max_camber(se.apply_camber_error(sym, 0.004)) == pytest.approx(0.004, abs=2e-4)
    st = se.apply_step(f, 0.001, 0.15, 0.05, 0.01)
    xu, du, xl, dl = se.normal_deviation(f, st)
    assert du.max() == pytest.approx(0.001, rel=0.05) and np.allclose(dl, 0)
    assert np.allclose(se.apply_thickness_error(f, 0.0).coords, f.coords)


def test_latin_hypercube_strata():
    u = se.latin_hypercube(10, 3, np.random.default_rng(1))
    for j in range(3):
        assert sorted(np.floor(u[:, j] * 10).astype(int)) == list(range(10))


def test_lot_and_chordwise_cases():
    cfg = ConstructionConfig()
    cfg.monte_carlo.enabled = True
    cfg.monte_carlo.lot_samples = 12
    f = Airfoil.naca4("2412")
    lot = generate_lot_cases(f, cfg)
    assert len(lot) == 12
    rng = lot_ranges(cfg)
    for c in lot:
        for k, v in c.parameters.items():
            assert rng[k][0] - 1e-12 <= v <= rng[k][1] + 1e-12
        assert c.airfoil.validate(repair=True).valid
    # Espessura cobre o lado negativo e o positivo.
    th = [c.parameters["thickness_delta"] for c in lot]
    assert min(th) < 0 < max(th)
    cw = generate_chordwise_cases(f, cfg)
    assert len(cw) == cfg.chordwise.n_positions
    cfg.monte_carlo.enabled = False
    assert generate_lot_cases(f, cfg) == []


def test_signed_family_tolerance_and_response(full_result):
    data = family_response(full_result, ["CLmax"])
    x = data["thickness"]["intensity"]
    assert list(np.round(x, 4)) == [-0.004, 0.0, 0.004]
    row = next(r for r in tolerance_limits(full_result, ["CLmax"], 2.0)
               if r["defeito"].startswith("Espessura"))
    assert "/" in str(row["CLmax [%c]"]) or str(row["CLmax [%c]"]).startswith(">")


def test_new_figures(full_result, tmp_path):
    from plots import sensitivity_plots as sp

    env = sp.polar_envelope(full_result)
    assert env["CL_mean"].shape == env["alpha"].shape
    assert np.nanmax(env["CL_max"] - env["CL_min"]) > 0
    rows = sp.tornado_rows(full_result, "CLmax")
    th = next(r for r in rows if r["family"] == "thickness")
    assert th["low_x"] < 0 < th["high_x"]
    m = sp.chordwise_matrix(full_result)
    assert m["dCL"].shape == (3, env["alpha"].size)
    req = sp.lot_requirements(full_result, 5.0)
    y = sp.lot_yield(full_result, req)
    assert 0.0 <= y["yield"] <= 1.0 and y["n"] == 8
    req2 = sp.lot_requirements(full_result, 5.0, {"CLmax": 99.0})
    assert sp.lot_yield(full_result, req2)["yield"] == 0.0
    for fn in (sp.plot_polar_envelope, sp.plot_tornado, sp.plot_chordwise_map):
        assert fn(full_result, tmp_path).is_file()
    assert sp.plot_normal_error(full_result, tmp_path, chord_mm=300).is_file()
    assert sp.plot_yield(full_result, req, tmp_path).is_file()


def test_report_pdf(tmp_path):
    pytest.importorskip("reportlab")
    from iolayer.report import ReportBuilder

    rb = ReportBuilder("Teste α", "sub")
    rb.cards({"a": 1, "b": "x"})
    rb.heading("1. Seção Δ")
    rb.paragraph("<strong>forte</strong> e <code>código</code> &gt; 2")
    rb.table([{f"c{i}": i * 0.5 for i in range(14)} for _ in range(5)])
    inner = ReportBuilder("")
    inner.note("aviso", "fail")
    rb.collapsible("perfil", inner)
    out = rb.save_pdf(tmp_path / "r.pdf")
    assert out is not None and out.stat().st_size > 1000


def test_failed_lot_sample_is_described(full_result):
    from construction.simulator import describe_case
    from plots import sensitivity_plots as sp

    cfg = ConstructionConfig()
    case = DefectCase(label="lot_s003", family="lot", airfoil=_airfoil(), realization=3,
                      parameters={"roughness_k": 0.00015, "waviness_amplitude": 0.019,
                                  "thickness_delta": -0.002})
    text = describe_case(case, cfg)
    # A ondulação (95% da faixa) vem antes da espessura (50%) e da rugosidade (10%).
    assert text.index("ondulação") < text.index("espessura") < text.index("rugosidade")
    assert "95% da faixa" in text
    full_result.lot.append(DefectOutcome(case=case, polar=Polar(name="x", data={}, status="failed")))
    y = sp.lot_yield(full_result, sp.lot_requirements(full_result, 5.0))
    assert y["n_total"] == 9 and y["n"] == 8
    assert "lote: amostra 4 (não convergiu)" in sp.normal_error_cases(full_result)


# --------------------------------------------------------------------------- #
# Rugosidade crítica, Sobol, carga útil, ruído, Reynolds
# --------------------------------------------------------------------------- #

def _fake_bl(dstar_scale=1.0):
    # DUMP sintético: BF superior -> BA -> BF inferior -> esteira.
    xs = np.linspace(1.0, 0.0, 60)
    xu = xs
    xl = xs[::-1][1:]
    xw = np.linspace(1.01, 1.3, 8)
    x = np.r_[xu, xl, xw]
    ue = np.r_[1.0 + 0.6 * np.exp(-xu / 0.05), 1.0 + 0.0 * xl, np.ones(8)]
    ds = dstar_scale * np.r_[0.0004 + 0.004 * xu, 0.0004 + 0.004 * xl, np.full(8, 0.01)]
    return {"x": x, "ue": ue, "dstar": ds, "s": np.arange(len(x)), "y": 0 * x,
            "theta": ds / 2.5, "cf": 0 * x}


def test_critical_roughness_transition():
    from construction.roughness import critical_transition, roughness_velocity_ratio

    assert roughness_velocity_ratio(0.0, np.array([1e-3]))[0] == 0.0
    assert roughness_velocity_ratio(1.0, np.array([1e-3]))[0] == pytest.approx(1.0)
    bl = _fake_bl()
    # Rugosidade baixa: não dispara; alta: dispara perto do bordo de ataque.
    xt, xb, _ = critical_transition(bl, 1e-5, 3e5, 600)
    assert xt == 1.0 and xb == 1.0
    xt, xb, _ = critical_transition(bl, 2e-3, 3e5, 600)
    assert xt < 0.2
    # Reynolds maior dispara com rugosidade menor.
    k = 6e-4
    assert critical_transition(bl, k, 1e6, 600)[0] <= critical_transition(bl, k, 3e5, 600)[0]


def test_sobol_recovers_known_function():
    from construction.global_sensitivity import sobol_indices
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    lot = []
    for i in range(60):
        p = {"a": rng.random(), "b": rng.random(), "c": rng.random()}
        y = 4.0 * p["a"] + 1.0 * p["b"] ** 2 + 0.0 * p["c"]
        lot.append(SimpleNamespace(ok=True, metrics={"m": y},
                                   case=SimpleNamespace(parameters=p)))
    d = sobol_indices(SimpleNamespace(lot=lot), "m")
    st = dict(zip(d["names"], d["ST"]))
    assert d["q2"] > 0.95
    assert st["a"] > 0.8 and st["c"] < 0.05
    assert np.all(d["S1"] <= d["ST"] + 1e-9)


def test_tornado_and_reynolds_with_noise_and_payload(full_result, tmp_path):
    from plots import sensitivity_plots as sp

    full_result.noise_percent = {"CLmax": 0.5, "CDmin": 0.2}
    full_result.baseline_metrics["payload_kg"] = 6.0
    for o in full_result.outcomes:
        o.metrics["payload_kg"] = 6.0 - 0.1
        o.percent["payload_kg"] = -1.7
    assert sp.plot_tornado(full_result, tmp_path).is_file()
    full_result.by_reynolds = {1.5e5: {"baseline": {"CLmax": 1.0},
                                       "thickness": {"CLmax": -3.0}}}
    fams, cols, M = sp.reynolds_matrix(full_result, "CLmax")
    assert "thickness" in fams and 1.5e5 in cols
    assert sp.plot_reynolds(full_result, tmp_path).is_file()
    assert sp.plot_sobol(full_result, tmp_path).is_file()

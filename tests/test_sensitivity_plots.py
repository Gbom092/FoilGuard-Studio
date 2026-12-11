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

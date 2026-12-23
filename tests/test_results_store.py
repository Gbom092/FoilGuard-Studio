"""Análises salvas com o projeto: os resultados reais das pipelines gravam e voltam."""

import pickle

import pytest

from core.results_store import Entry, load, results_path, save
from pipelines.context import build_context


def test_results_path():
    from pathlib import Path

    assert results_path(Path("a/projeto_a.yaml")) == Path("a/projeto_a_analises.fgres")


def test_roundtrip_and_shared_objects(tmp_path, config, profiles_folder):
    from pipelines.flight import run_flight
    from pipelines.selection import run_selection
    from tests.test_stall import _plane

    config.performance.analysis3d.n_reynolds = 1
    config.performance.analysis3d.alpha_step = 2.0
    context = build_context(config, root=tmp_path)
    sel = run_selection(context, input_folder=profiles_folder, generate_plots=True)
    flight = run_flight(build_context(config, root=tmp_path), _plane(0.6), profiles_folder)
    entries = {
        "selection_tab": Entry(sel, 1000.0, 12.0, [str(p) for p in sel.outputs.get("plots", [])]),
        "aircraft_tab": Entry(flight.base, 1001.0, 30.0),
        "flight_tab": Entry(flight, 1002.0, 40.0, [], 1),
    }
    target = tmp_path / "projeto_a_analises.fgres"
    n, skipped = save(target, entries)
    assert n == 3 and skipped == []
    back = load(target)
    assert set(back) == set(entries)
    assert back["flight_tab"].result.base is back["aircraft_tab"].result   # o mesmo objeto, como na sessão
    assert back["flight_tab"].failures == 1 and back["selection_tab"].seconds == 12.0
    assert back["selection_tab"].result.topsis.ranking()[0]["profile"] == sel.topsis.ranking()[0]["profile"]
    assert back["aircraft_tab"].result.polar.static_margin == pytest.approx(flight.base.polar.static_margin)


@pytest.mark.parametrize("kind", ["optimization", "sensitivity"])
def test_2d_pipelines_pickle(kind, config, tmp_path, naca2412, airfoil_set):
    from core.config import ObjectiveTerm

    config.optimizer.objectives = [ObjectiveTerm("CLmax", "maximize", 0.6), ObjectiveTerm("CL_CDref", "maximize", 0.4)]
    config.optimizer.aero_constraints = []
    config.optimizer.cst_order = 4
    config.optimizer.population_size = 3
    config.optimizer.max_iterations = 3
    config.optimizer.stall_generations = 2
    config.construction.roughness.n_levels = 2
    config.construction.waviness.amplitudes = [0.01]
    config.construction.leading_edge.amplitudes = [0.004]
    folder = tmp_path / "perfis"
    folder.mkdir()
    context = build_context(config, root=tmp_path)
    if kind == "optimization":
        from pipelines.optimization import run_optimization

        naca2412.to_dat(folder / "naca2412.dat")
        result = run_optimization(context, input_folder=folder, generate_plots=False, generate_report=False)
    else:
        from pipelines.sensitivity import run_sensitivity

        for airfoil in airfoil_set[:2]:
            airfoil.to_dat(folder / f"{airfoil.name}.dat")
        result = run_sensitivity(context, input_folder=folder, generate_plots=False, generate_report=False)
    pickle.loads(pickle.dumps(result))


def test_unpicklable_is_skipped(tmp_path):
    n, skipped = save(tmp_path / "x.fgres", {"ok": Entry({"a": 1}, 1.0), "ruim": Entry(lambda: 0, 2.0)})
    assert n == 1 and skipped == ["ruim"]
    assert set(load(tmp_path / "x.fgres")) == {"ok"}


def test_missing_or_corrupt_file(tmp_path):
    assert load(tmp_path / "nao_existe.fgres") == {}
    bad = tmp_path / "ruim.fgres"
    bad.write_bytes(b"lixo")
    assert load(bad) == {}

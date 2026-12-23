"""Salvar o projeto guarda as análises; abrir o projeto põe as abas de volta como feitas."""

from __future__ import annotations

import os
import sys

import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture
def window(monkeypatch):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("sem tela")
    from gui import prefs

    monkeypatch.setattr(prefs, "add_recent_project", lambda *a, **k: None)
    monkeypatch.setattr(prefs, "remember_folder", lambda *a, **k: None)
    from gui.main_window import MainWindow

    try:
        app = MainWindow()
    except tk.TclError as exc:
        pytest.skip(f"Tk indisponível: {exc}")
    app.withdraw()
    yield app
    app.destroy()


def test_save_and_reopen_restores_tabs(window, tmp_path, config, profiles_folder):
    from core.results_store import Entry, results_path
    from pipelines.context import build_context
    from pipelines.flight import run_flight
    from pipelines.selection import run_selection
    from tests.test_stall import _plane

    app = window
    config.performance.analysis3d.n_reynolds = 1
    config.performance.analysis3d.alpha_step = 2.0
    sel = run_selection(build_context(config, root=tmp_path), input_folder=profiles_folder, generate_plots=True)
    flight = run_flight(build_context(config, root=tmp_path), _plane(0.6), profiles_folder)
    figs = [p for p in sel.outputs.get("plots", []) if str(p).endswith(".png")]
    app.selection_tab.restore(Entry(sel, 1_700_000_000.0, 12.0, [str(p) for p in figs]))
    app.aircraft_tab.restore(Entry(flight.base, 1_700_000_100.0, 30.0))
    app.flight_tab.restore(Entry(flight, 1_700_000_200.0, 40.0))
    geometry_name = app.aircraft_tab.aircraft.name
    assert geometry_name != flight.base.aircraft.name            # a análise não trocou a geometria da aba

    project = tmp_path / "proj" / "projeto_a.yaml"
    project.parent.mkdir()
    app.update()
    app._save_to(project)
    assert results_path(project).is_file()
    assert "3 análise(s) salva(s)" in app.status.get()

    # Outro projeto limpa as abas; reabrir o primeiro restaura.
    for tab in app._result_tabs():
        tab.clear_result()
    assert app.selection_tab.last_result is None
    assert app.open_project(project)
    assert "3 análise(s)" in app.status.get()
    assert app.selection_tab.last_success_at == 1_700_000_000.0
    assert app.flight_tab.last_result.base is app.aircraft_tab.last_result
    assert app.aircraft_tab.aircraft.name == geometry_name
    assert app.selection_tab.ranking_tree.get_children()
    assert "Salvo com o projeto" in app.selection_tab.result_header.status_text.get()
    assert len(app.selection_tab.gallery._paths) == len(figs)
    text = app.home._state("selection_tab")[0]
    assert text.startswith("✓ calculado em ")                     # data, não só a hora
    assert app.static_page.home_status().startswith("✓")

    # Projeto sem análises salvas: as abas ficam pendentes.
    other = tmp_path / "outro.yaml"
    app.app_config.save(other)
    assert app.open_project(other)
    assert app.selection_tab.last_result is None and app.aircraft_tab.last_result is None

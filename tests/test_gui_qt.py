"""Interface PySide6: janela, tema, Seleção rodando de verdade e projeto com análises."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    from gui import prefs

    store = {}
    monkeypatch.setattr(prefs, "get", lambda k, d=None: store.get(k, d))
    monkeypatch.setattr(prefs, "set", lambda k, v: store.__setitem__(k, v))
    monkeypatch.setattr(prefs, "add_recent_project", lambda *a, **k: None)
    app = QApplication.instance() or QApplication([])
    from gui_qt.main_window import MainWindow

    w = MainWindow()
    yield w
    w.close()
    # processEvents não executa deleteLater: as janelas se acumulavam e cada nova
    # demorava mais, porque o estilo do aplicativo refaz todas.
    from PySide6.QtCore import QCoreApplication, QEvent

    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _wait(page, seconds=120):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.time() + seconds
    while (page.job.running or page.job.timer.isActive()) and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.02)
    QApplication.processEvents()


def test_navigation_and_themes(window):
    from core.navigation import MODE_REPORT, labels

    assert "selection_tab" in window.pages
    window.apply_theme("claro")
    assert window.palette.name == "claro"
    window.apply_theme("escuro")
    window.set_mode(MODE_REPORT)
    assert window._items["openfoam_tab"].text(0).endswith(labels()["openfoam_tab"])
    # todas as etapas das duas navegações já estão na interface nova
    for mode in (MODE_REPORT, "projeto"):
        window.set_mode(mode)
        for attr in window._items:
            window.goto(attr)
            assert type(window.stack.currentWidget()).__name__ != "PendingPage", attr


def test_theme_switch_only_restyles_what_is_on_screen(window):
    """Trocar o tema refazia o estilo de todas as páginas e travava a janela."""
    from PySide6.QtWidgets import QApplication, QDialog

    from gui_qt import theme

    window.goto("flight_tab")
    first, other = window.palette.name, "claro" if window.palette is theme.DARK else "escuro"
    app_css, away = QApplication.instance().styleSheet(), window.pages["stall_tab"]
    before = away.styleSheet()
    window.apply_theme(other)
    assert QApplication.instance().styleSheet() == app_css and away.styleSheet() == before
    assert window.pages["flight_tab"].deck.palette.name == other
    window.goto("stall_tab")  # a página aberta depois entra no tema novo
    assert away.styleSheet() != before and away.deck.palette.name == other
    dlg = QDialog(window)
    dlg.show()
    assert dlg.styleSheet() == window.header.styleSheet()
    dlg.close()
    window.apply_theme(first)
    assert away.deck.palette.name == first


def test_report_mode_offers_all_pages(window):
    from core.navigation import MODE_REPORT

    window.set_mode(MODE_REPORT)
    assert "flight_show_tab" not in window._items
    assert not window.show_all.isHidden() and "+" in window.show_all.text()
    window.goto("flight_tab")
    window.show_all.click()
    assert window.mode == "projeto" and window.current_attr() == "flight_tab"
    assert "flight_show_tab" in window._items and window.show_all.isHidden()


def test_selection_runs_and_project_keeps_results(window, config, profiles_folder, tmp_path):
    from core.results_store import Entry, load, results_path, save

    window.app_config = config
    page = window.pages["selection_tab"]
    page.load_from_config(config)
    page.folder.setText(str(profiles_folder))
    page.generate_report.setChecked(False)
    page.start()
    _wait(page)
    assert page.last_result is not None and page.last_result.winners
    assert page.ranking.rowCount() == len(page.last_result.topsis.ranking())
    assert "✓" in window._items["selection_tab"].text(0) or "→" in window._items["selection_tab"].text(0)

    # Projeto: análise de outra aba (só na interface clássica) é preservada ao salvar.
    project = tmp_path / "proj.yaml"
    config.save(project)
    save(results_path(project), {"aircraft_tab": Entry({"x": 1}, 1.0)})
    window.project_path = project
    window._save_to(project)
    entries = load(results_path(project))
    assert set(entries) == {"aircraft_tab", "selection_tab"}
    page.clear_result()
    page.ranking.setRowCount(0)
    assert window.open_project(project)
    assert page.last_result is not None and page.ranking.rowCount() > 0


def test_optimization_page_config_roundtrip_and_views(window, tmp_path):
    """Otimização no Qt: configuração ida e volta e todos os gráficos com um resultado real (NeuralFoil)."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    from gui_qt.optimization_views import VIEWS
    from xfoil.geometry import Airfoil

    page = window.pages["optimization_tab"]
    c = window.app_config.copy()
    page.apply_to_config(c)
    page.load_from_config(c)
    c2 = window.app_config.copy()
    page.apply_to_config(c2)
    assert [o.metric for o in c2.optimizer.objectives] == [o.metric for o in c.optimizer.objectives]

    prof = tmp_path / "perfis"
    prof.mkdir()
    Airfoil.naca4("4412").to_dat(prof / "NACA4412.dat")
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    page.prepare(str(prof), ["NACA4412"])
    page.ev_neural.setChecked(True)
    page.ev_size.set("xsmall")
    page.population.set(2)
    page.max_iterations.set(3)
    page.start()
    _wait(page, 300)
    assert page.last_result is not None and page.table.rowCount() == 1
    for _g, _l, fn, _n in VIEWS:
        fig = Figure()
        fn(fig, page._data)
        assert fig.axes


def test_sensitivity_page_runs_and_draws_every_view(window, config, profiles_folder):
    """Sensibilidade no Qt: ida e volta da configuração, rodada curta e todos os gráficos."""
    from matplotlib.figure import Figure

    page = window.pages["sensitivity_tab"]
    window.app_config = config
    page.load_from_config(config)
    c = config.copy()
    page.apply_to_config(c)
    assert c.construction.sensitivity_weights
    page.folder.setText(str(profiles_folder))
    first = sorted(profiles_folder.glob("*.dat"))[0].stem
    page.filter.setText(first)
    page.generate_report.setChecked(False)
    page.generate_plots.setChecked(False)
    page.mc_on.setChecked(True)
    page.mc_n.set(2)
    page.mc_lot.set(8)
    page.cw_n.set(3)
    page.start()
    _wait(page, 600)
    assert page.last_result is not None and page.table.rowCount() >= 1
    for name, g in page.deck.groups.items():
        for label, painter, _note in g["views"]:
            fig = Figure()
            out = painter(fig)
            assert out is not None or fig.axes, (name, label)
    assert "<table>" in page.tolerances.toHtml() or page.tolerances.toPlainText()


def test_sensitivity_preview_follows_the_form(window, profiles_folder):
    """Prévia das imperfeições: muda com o formulário e o campo escolhe a imperfeição."""
    from matplotlib.figure import Figure

    from gui_qt.sensitivity_preview import plot_defects

    page = window.pages["sensitivity_tab"]
    page.folder.setText(str(profiles_folder))
    page._update_preview()
    assert page._preview.airfoil is not None and page._preview.cases.get("waviness")
    n_before = len(page._preview.cases["waviness"])
    page.waviness_amplitudes.setText("0.004, 0.008, 0.012, 0.016")
    page._update_preview()
    assert len(page._preview.cases["waviness"]) == 4 != n_before or n_before == 4
    page._focus_changed(None, page.le_amplitudes)
    assert page.show_defect.currentData() == "leading_edge"
    page.le_on.setChecked(False)
    page._update_preview()
    assert not page._preview.cases.get("leading_edge")
    for focus in ("all", "roughness", "waviness", "chordwise", "combined", "leading_edge"):
        page._preview.focus = focus
        for size in ((7, 4), (16, 9)):  # painel estreito (lista) e janela larga (caixas)
            fig = Figure(figsize=size, dpi=100)
            plot_defects(fig, page._preview)
            assert fig.axes


def test_sensitivity_checkboxes_add_to_all_view(window, profiles_folder):
    """Em "Todas", ligar/desligar acrescenta ou tira do desenho, sem trocar a visão."""
    page = window.pages["sensitivity_tab"]
    page.folder.setText(str(profiles_folder))
    page.show_defect.setCurrentIndex(page.show_defect.findData("all"))
    page.le_on.setChecked(False)
    page._update_preview()
    assert not page._preview.cases.get("leading_edge")
    page.le_on.click()  # o usuário liga
    page._update_preview()
    assert page.show_defect.currentData() == "all"
    assert page._preview.highlight == "leading_edge" and page._preview.cases.get("leading_edge")
    page._clear_highlight()
    page.le_on.click()  # desliga
    page._update_preview()
    assert page.show_defect.currentData() == "all" and not page._preview.cases.get("leading_edge")
    # Numa imperfeição só, marcar outra passa a mostrar a outra.
    page.show_defect.setCurrentIndex(page.show_defect.findData("waviness"))
    page.gap_on.click()
    assert page.show_defect.currentData() == "trailing_gap"


def test_geometry_page_edits_the_shared_aircraft(window):
    from PySide6.QtWidgets import QTableWidgetItem

    page = window.pages["geometry_page"]
    plane = window.plane.aircraft
    wing = plane.surfaces[0]
    page.surface_box.setCurrentIndex(0)
    seen = []
    window.plane.changed.connect(lambda: seen.append(1))
    # corda da ponta pela tabela
    last = len(wing.sections) - 1
    page.sections.item(last, 1).setText("0.18")
    assert abs(wing.sections[-1].chord - 0.18) < 1e-12 and seen
    # texto inválido volta ao valor anterior
    page.sections.item(last, 1).setText("abc")
    assert abs(wing.sections[-1].chord - 0.18) < 1e-12
    assert page.sections.item(last, 1).text() == "0.18"
    # seção e comando novos
    n = len(wing.sections)
    page._add_section()
    assert len(wing.sections) == n + 1
    page._add_control()
    assert wing.controls
    # superfície nova aparece na lista e o projeto leva a geometria
    page._add_surface()
    assert page.surface_box.count() == len(plane.surfaces)
    cfg = window.collect_config()
    assert len(cfg.project.aircraft["surfaces"]) == len(plane.surfaces)


def test_shared_fields_follow_between_pages(window):
    takeoff, cross = window.pages["takeoff_page"], window.pages["crosswind_page"]
    w = takeoff.form_spec.widget("performance.mission.crosswind_ms")
    w.setText("4.5")
    w.editingFinished.emit()
    assert window.app_config.performance.mission.crosswind_ms == 4.5
    assert cross.form_spec.widget("performance.mission.crosswind_ms").text() == "4.5"
    # caixa da análise completa liga a estrutura na página dela
    air = window.pages["aircraft_tab"]
    box = next(b for b, p, _t in air._linked if p == "structure.enabled")
    box.setChecked(not box.isChecked())
    assert window.pages["structure_page"].form_spec.widget("structure.enabled").isChecked() == box.isChecked()


def test_aircraft_analysis_runs_and_feeds_linked_pages(window, tmp_path):
    pytest.importorskip("neuralfoil")
    window.app_config.project.solver = "neuralfoil"
    window.app_config.neuralfoil.model_size = "xsmall"
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    page = window.pages["aircraft_tab"]
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert page.last_result is not None and page.last_result.polar is not None
    assert page.summary.rowCount() > 5
    for attr in ("static_page", "takeoff_page", "crosswind_page"):
        linked = window.pages[attr]
        assert linked.summary.rowCount() > 0, attr
    assert "✓" in window._items["static_page"].text(0)


def test_live_figures_are_captured_and_saved_with_the_project(window, tmp_path):
    """Gráficos gerados na hora: a análise guarda as figuras e elas voltam com o projeto."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    window.app_config.project.solver = "neuralfoil"
    window.app_config.neuralfoil.model_size = "xsmall"
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    page = window.pages["aircraft_tab"]
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert page.live_figures, "nenhuma figura capturada"
    views = page.deck.groups["Gráficos"]["views"]
    assert views and all(v[1] is not None for v in views)
    out = views[0][1](Figure())
    assert isinstance(out, Figure) and out.axes  # figura viva, não imagem
    # linked page usa as figuras da análise completa
    static = window.pages["static_page"]
    sv = static.deck.groups["Gráficos"]["views"]
    assert sv and isinstance(sv[0][1](Figure()), Figure)
    # salvar e abrir o projeto mantém as figuras vivas
    proj = tmp_path / "proj.yaml"
    window._save_to(proj)
    page.clear_result()
    assert not page.live_figures
    window.open_project(proj)
    assert window.pages["aircraft_tab"].live_figures


@pytest.mark.parametrize("attr", ["drag_tab", "slipstream_tab", "hinge_tab", "tail_wake_tab", "stall_tab",
                                  "winglet_tab"])
def test_aircraft_tool_pages_run_and_draw(window, tmp_path, attr, monkeypatch):
    """Lote 2: cada página roda a análise e desenha todos os gráficos."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    c = window.app_config
    c.project.solver = "neuralfoil"
    c.neuralfoil.model_size = "xsmall"
    c.runtime.outputs_dir = str(tmp_path / "out")
    c.performance.winglet.samples = 6
    c.performance.winglet.refine_iterations = 0
    c.performance.winglet.refine_top = 1
    page = window.pages[attr]
    page.load_from_config(c)
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert page.last_result is not None
    assert page.summary.rowCount() > 2
    views = page.deck.groups["Gráficos"]["views"]
    assert views and all(v[1] is not None for v in views), [v[0] for v in views]
    for label, painter, _note in views:
        fig = Figure(figsize=(8, 5))
        out = painter(fig)
        target = out if isinstance(out, Figure) else fig
        assert target.axes, label
    if attr == "stall_tab":
        page.slider.setValue(page.slider.maximum())
        page.deck.select("Gráficos", "Progressão (α)")
        page.slider.setValue(1)
        assert page.alpha_label.text().startswith("α =")
    if attr == "winglet_tab":
        from PySide6.QtWidgets import QMessageBox

        from aircraft.winglet import WINGLET_NAMES

        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
        n0 = len(window.plane.aircraft.surfaces)
        page._apply_best()
        assert any(s.name in WINGLET_NAMES for s in window.plane.aircraft.surfaces)
        page._remove()
        assert len(window.plane.aircraft.surfaces) == n0


def test_drag_items_and_ranges_roundtrip(window):
    from core.config import DragItemConfig

    c = window.app_config
    c.performance.drag.items = [DragItemConfig(name="roda", kind="roda", a_m=0.06, b_m=0.02, count=2)]
    c.performance.winglet.height_range = [0.05, 0.15]
    c.performance.winglet.layouts = ["up"]
    drag, wl = window.pages["drag_tab"], window.pages["winglet_tab"]
    drag.load_from_config(c)
    wl.load_from_config(c)
    drag.items.add_row()
    out = c.copy()
    drag.apply_to_config(out)
    wl.apply_to_config(out)
    assert len(out.performance.drag.items) == 2 and out.performance.drag.items[0].count == 2
    assert list(out.performance.winglet.height_range) == [0.05, 0.15]
    assert list(out.performance.winglet.layouts) == ["up"]


def test_flight_analysis_feeds_weight_vn_dynamics_control(window, tmp_path):
    """Lote 3: a análise de voo preenche peso, V-n, dinâmica e controle; a planilha entra na análise."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    c = window.app_config
    c.project.solver = "neuralfoil"
    c.neuralfoil.model_size = "xsmall"
    c.runtime.outputs_dir = str(tmp_path / "out")
    wb = window.pages["wb_page"]
    wb._seed()
    wb.items.add_row()
    vn = window.pages["vn_page"]
    vn.form_spec.widgets["performance.flight.n_max"].set(3.0)
    cfg = window.build_config_for(window.pages["flight_tab"])
    assert len(cfg.performance.flight.items) == 2 and cfg.performance.flight.n_max == 3.0
    page = window.pages["flight_tab"]
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert page.last_result is not None and page.last_result.performance is not None
    for attr in ("wb_page", "vn_page", "dynamics_page", "control_page"):
        p = window.pages[attr]
        assert p.summary.rowCount() > 0, attr
        views = p.deck.groups["Gráficos"]["views"]
        assert views and views[0][1] is not None, attr
        out = views[0][1](Figure())
        assert isinstance(out, Figure) and out.axes, attr
        assert "✓" in window._items[attr].text(0) or attr not in window._items


def test_openfoam_page_live_polar_and_mesh(window, tmp_path, monkeypatch):
    """Lote 4: polar do OpenFOAM ao vivo (solver simulado), malha real e polar salva para a seleção."""
    import sys
    from pathlib import Path

    from matplotlib.figure import Figure

    import flow.openfoam as of
    from xfoil.geometry import Airfoil

    sys.path.insert(0, str(Path(__file__).parent))
    calls = {}

    def fake(x, y, name, alphas, workdir, cs=None, ms=None, workers=2, progress=None, message=lambda m: None,
             cancelled=lambda: False, **_k):
        calls["cs"], calls["ms"], calls["alphas"] = cs, ms, list(alphas)
        pts = []
        for a in alphas:
            progress(a, {"state": "rodando", "iteration": 100, "max_iterations": 1000, "cl": 0.1 * a,
                         "residuals": {"p": 1e-4}, "residual_targets": {"p": 1e-6}, "elapsed": 1.0})
            p = of.PolarPoint(alpha=a, cl=0.3 + 0.1 * a, cd=0.01 + 0.001 * a * a, cm=-0.05, iterations=900,
                              status="convergiu" if a < 6 else "oscilante", cl_std=0.01)
            progress(a, {"state": p.status, "iteration": 900, "max_iterations": 1000, "point": p})
            pts.append(p)
        return pts

    monkeypatch.setattr(of, "run_polar", fake)
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    window.app_config.runtime.inputs_dir = str(tmp_path / "in")
    page = window.pages["openfoam_tab"]
    root = Path(__file__).resolve().parent.parent
    page.set_airfoil(Airfoil.from_file(root / "inputs" / "profiles_aircraft" / "naca4412.dat"))
    page.re.set(150000)
    page.a0.set(0)
    page.a1.set(8)
    page.da.set(2)
    page.relax_u.set(0.5)  # editar a relaxação vira "personalizado"
    assert page.relax_preset.get() == "personalizado"
    page.start()
    _wait(page, 120)
    r = page.last_result
    assert r is not None and r.kind == "polar" and len(r.points) == 5
    assert calls["alphas"] == [0.0, 2.0, 4.0, 6.0, 8.0] and calls["cs"].reynolds == 150000
    assert abs(calls["cs"].relax_u - 0.5) < 1e-9
    assert r.polar_file is not None and r.polar_file.is_file()
    assert page.angles.rowCount() == 5 and page.angles.item(4, 1).text() == "oscilante"
    views = page.deck.groups["Polar"]["views"]
    assert [v[0] for v in views][:2] == ["CL × α", "CL × CD"]
    for _label, painter, _n in views:
        fig = Figure()
        painter(fig)
        assert fig.axes
    page.to_selection()
    assert (tmp_path / "in" / "profiles_selection" / r.polar_file.name).is_file()
    # malha de verdade (sem OpenFOAM)
    page.n_surface.set(80)
    page.show_mesh()
    _wait(page, 120)
    assert page.last_result is r  # a polar continua sendo o resultado da página
    import pickle

    assert len(pickle.loads(pickle.dumps(r)).points) == 5
    assert page.deck.groups["Malha"]["views"]
    # configuração vai e volta
    cfg = window.build_config_for(page)
    assert abs(cfg.flow.openfoam_relax_u - 0.5) < 1e-9 and cfg.flow.openfoam_relax_preset == "personalizado"


def test_report_panel_reads_steps_and_exports_latex(window, tmp_path, monkeypatch):
    """Lote 5: cada execução guarda as seções; o painel lê os parâmetros sem erro e exporta o LaTeX."""
    pytest.importorskip("neuralfoil")
    from iolayer import project_report

    monkeypatch.setattr(project_report, "compile_pdf", lambda main, timeout=240.0: None)
    c = window.app_config
    c.project.solver = "neuralfoil"
    c.neuralfoil.model_size = "xsmall"
    c.runtime.outputs_dir = str(tmp_path / "out")
    page = window.pages["aircraft_tab"]
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert (tmp_path / "out" / "relatorio_secoes" / "polar3d" / "secao.json").is_file()
    rp = window.pages["report_page"]
    window.goto("report_page")
    rp.refresh()
    params = {a: rp.table.item(r, 4).text() for a, r in rp._rows}
    assert all("não foi possível" not in t for t in params.values()), params
    assert "ligadas:" in params["aircraft_tab"]
    states = {a: rp.table.item(r, 1).text() for a, r in rp._rows}
    assert states["aircraft_tab"].startswith("✓") and states["selection_tab"].startswith("○")
    assert rp.sec_states["polar3d"].text().startswith("✓")
    main = rp.export_latex(str(tmp_path / "rel"))
    assert main is not None and main.is_file() and list((main.parent / "secoes").glob("*.tex"))


def test_editor_design_and_flow_pages(window, tmp_path):
    """Lote 6: editor (edição + DXF), pré-dimensionamento (cálculos e campos salvos) e escoamento 2D."""
    from matplotlib.figure import Figure

    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    window.app_config.runtime.inputs_dir = str(tmp_path / "in")
    ed = window.pages["editor_tab"]
    ed.picker.set("2412")
    ed.picker2.set("4415")
    ed.blend_w.set(0.5)
    ed.t_max.set(14)
    ed.new_name.setText("misto")
    ed.start()
    assert ed.current is not None and abs(ed.current.max_thickness() - 0.14) < 2e-3
    assert ed.current.name == "misto"
    for _l, painter, _n in ed.deck.groups["Gráficos"]["views"]:
        fig = Figure()
        painter(fig)
        assert fig.axes
    lines = ed.write_dxf(tmp_path / "n.dxf")
    assert (tmp_path / "n.dxf").is_file() and lines[0].startswith("5 nervura")
    ed._send()
    assert (tmp_path / "in" / "profiles_selection" / "misto.dat").is_file()
    assert window.app_config.project.active_airfoil.endswith("misto.dat")

    de = window.pages["design_tab"]
    de.size_one()
    assert de.sizing is not None and de.rank.rowCount() == 1
    de.use_sizing()
    de.calc_power()
    de.calc_stability()
    de.calc_spar()
    assert de._last_cg is not None and len(de._sections) >= 4
    fig = Figure()
    de.deck.groups["Gráficos"]["views"][0][1](fig)
    assert fig.axes
    assert de.export_report(str(tmp_path / "p.html")).is_file()
    de.f["speed"].set(17.5)
    cfg = window.collect_config()
    assert float(cfg.design["speed"]) == 17.5
    de.f["speed"].set(10)
    de.load_from_config(cfg)
    assert de.f["speed"].get() == 17.5

    fl = window.pages["flow_tab"]
    fl.naca.setText("4412")
    fl._load_naca()
    names = [v[0] for v in fl.deck.groups["Painéis"]["views"]]
    assert names == ["Cp", "Campo e linhas de corrente"]
    for _l, painter, _n in fl.deck.groups["Painéis"]["views"]:
        fig = Figure()
        painter(fig)
        assert fig.axes
    fl.run_panel_polar()
    assert "Polar invíscida" in [v[0] for v in fl.deck.groups["Painéis"]["views"]]
    # túnel: alguns passos na CPU e um quadro desenhado
    fl.lbm_nx.set(120)
    fl.backend.set("numpy")
    assert fl._ensure_tunnel()
    fl.tunnel.step(20)
    fl.draw_tunnel()
    assert fl._image is not None and "Re efetivo" in fl.lbm_info.text()


def test_flow_sweep_and_mission_and_flap(window, tmp_path, monkeypatch):
    """Lote 6: polar LBM (varredura simulada), carga útil e flape com o NeuralFoil."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    import flow.lbm_sweep as sw
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    c = window.app_config
    c.project.solver = "neuralfoil"
    c.neuralfoil.model_size = "xsmall"
    c.runtime.outputs_dir = str(tmp_path / "out")

    def fake_sweep(x, y, alphas, re, spec, devices, max_ft, name="", snapshot_dir=None, progress=None,
                   cancelled=lambda: False):
        pts = []
        for a in alphas:
            progress("start", devices[0], a, None)
            p = sw.SweepPoint(alpha=a, device="cpu", cl=0.1 * a + 0.3, cd=0.02 + 0.001 * a * a, converged=a < 8,
                              flow_times=5.0, seconds=1.0)
            p.status = "convergiu" if a < 8 else "não convergiu"
            progress("done", devices[0], a, p)
            pts.append(p)
        return pts

    monkeypatch.setattr(sw, "run_sweep", fake_sweep)
    fl = window.pages["flow_tab"]
    fl.naca.setText("2412")
    fl._load_naca()
    fl.sw_a0.set(0)
    fl.sw_a1.set(10)
    fl.sw_da.set(2)
    fl.sw_devices.setText("cpu")
    fl.start()
    _wait(fl, 120)
    r = fl.last_result
    assert isinstance(r, dict) and r["kind"] == "sweep" and len(r["points"]) == 6, fl.log.toPlainText()[-800:]
    assert "Polar LBM" in fl.deck.groups, fl.log.toPlainText()[-1500:]
    fig = Figure()
    fl.deck.groups["Polar LBM"]["views"][0][1](fig)
    assert fig.axes

    mi = window.pages["mission_tab"]
    mi.generate_report.setChecked(False)
    mi.start()
    _wait(mi, 600)
    assert mi.ranking.rowCount() >= 3 and mi.deck.groups["Gráficos"]["views"]

    fp = window.pages["flap_tab"]
    fp.picker.set("2412")
    fp.deltas.setText("10")
    fp.generate_report.setChecked(False)
    fp.start()
    _wait(fp, 600)
    assert fp.last_result is not None and fp.summary.rowCount() > 3
    assert [v[0] for v in fp.deck.groups["Gráficos"]["views"]][0] == "Polares por deflexão"


def test_openfoam_added_angles_keep_the_rest_of_the_polar(window, tmp_path, monkeypatch):
    """Ângulos acrescentados, refino perto do estol e rerodar selecionados somam à polar."""
    from pathlib import Path

    import flow.openfoam as of
    from xfoil.geometry import Airfoil

    runs = []

    def fake(x, y, name, alphas, workdir, cs=None, ms=None, workers=2, progress=None, **_k):
        runs.append((list(alphas), cs))
        pts = []
        for a in alphas:
            p = of.PolarPoint(alpha=a, cl=0.3 + 0.1 * a - (0.03 * (a - 10) ** 2 if a > 10 else 0), cd=0.02,
                              cm=-0.05, iterations=900, status="convergiu", cl_std=0.01)
            progress(a, {"state": p.status, "iteration": 900, "max_iterations": 1000, "point": p})
            pts.append(p)
        return pts

    monkeypatch.setattr(of, "run_polar", fake)
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    page = window.pages["openfoam_tab"]
    root = Path(__file__).resolve().parent.parent
    page.set_airfoil(Airfoil.from_file(root / "inputs" / "profiles_aircraft" / "naca4412.dat"))
    page.a0.set(0)
    page.a1.set(14)
    page.da.set(2)
    page.start()
    _wait(page, 120)
    assert len(page._live) == 8
    cs = runs[0][1]
    assert cs.continuation and cs.ramp_iterations == 500 and tuple(cs.ramp_relax) == (0.55, 0.25, 0.5, 0.45)
    page.extra.setText("13 15")
    page.run_extra()
    _wait(page, 120)
    assert runs[-1][0] == [13.0, 15.0] and len(page._live) == 10 and page.angles.rowCount() == 10
    assert [page.angles.item(r, 0).text() for r in range(3)] == ["+0.0", "+2.0", "+4.0"]
    page.refine_stall()
    _wait(page, 120)
    assert runs[-1][0] and all(abs(a % 0.5) < 1e-9 for a in runs[-1][0]) and len(page._live) > 10
    page.angles.selectRow(page._rows[2.0])
    page.rerun_selected()
    _wait(page, 120)
    assert runs[-1][0] == [2.0] and len(page._live) > 10
    page.relax_preset.set("alta curvatura")
    page._relax_preset_chosen()
    cfg = window.build_config_for(page)
    assert cfg.flow.openfoam_algorithm == "simple" and abs(cfg.flow.openfoam_relax_u - 0.6) < 1e-9


def test_openfoam_adaptive_descent_residuals_surface_transition(window, tmp_path, monkeypatch):
    """Ângulos acrescentados e pulados aparecem na tabela; ramo de descida no gráfico; resíduos ao vivo,
    superfície (Cp, Cf, y⁺) e transição × α com o XFOIL."""
    import numpy as np
    from pathlib import Path

    from matplotlib.figure import Figure

    import flow.cfd_report as cr
    import flow.openfoam as of
    from xfoil.geometry import Airfoil

    def cl_of(a):
        return 0.4 + 0.1 * a if a <= 10 else 1.4 - 0.15 * (a - 10)

    def fake(x, y, name, alphas, workdir, cs=None, ms=None, workers=2, progress=None, **_k):
        pts = []
        for a in list(alphas) + [9.0]:
            if a == 9.0:
                progress(a, {"state": "na fila", "added": True})
            if a == 14:
                p = of.PolarPoint(alpha=a, status=of.SKIPPED_STATUS)
                progress(a, {"state": of.SKIPPED_STATUS, "point": p})
                pts.append(p)
                continue
            progress(a, {"state": "rodando", "iteration": 0, "restart": True, "ramp_until": 500})
            for it in (200, 400, 600, 800):
                progress(a, {"state": "rodando", "iteration": it, "max_iterations": 3000, "cl": cl_of(a),
                             "residuals": {"p": 1e-2 / it, "Ux": 1e-3 / it}, "ramp_until": 500})
            case = tmp_path / f"a{a:+06.2f}"
            case.mkdir(exist_ok=True)
            xs = np.linspace(0, 1, 40)
            np.savez(case / "superficie.npz", x=np.r_[xs, xs], y=np.r_[xs * 0 + .05, xs * 0 - .05],
                     cp=np.r_[-1 + xs, 0.3 + 0 * xs], cf=np.r_[0.01 - 0.02 * xs, 0.005 + 0 * xs],
                     yplus=np.r_[0.5 + xs, 0.4 + 0 * xs], upper=np.r_[np.ones(40), np.zeros(40)].astype(bool))
            p = of.PolarPoint(alpha=a, cl=cl_of(a), cd=0.02, cm=-0.05, iterations=900, status="convergiu",
                              cl_std=0.01, case_dir=str(case), yplus_max=2.5 if a == 12 else 0.8,
                              xtr_top=0.5 - 0.03 * a, xtr_bot=0.9)
            progress(a, {"state": p.status, "point": p})
            pts.append(p)
        for a in (10.0, 8.0):
            p = of.PolarPoint(alpha=a, cl=cl_of(a) - 0.2, cd=0.03, cm=-0.04, iterations=700, status="convergiu",
                              branch="descida")
            progress(a, {"state": "rodando", "branch": "descida", "iteration": 100, "restart": True})
            progress(a, {"state": p.status, "point": p, "branch": "descida"})
            pts.append(p)
        return pts

    monkeypatch.setattr(of, "run_polar", fake)
    monkeypatch.setattr(cr, "xfoil_reference", lambda foil, alphas, re, tu, *a, **k: {"_": list(alphas)})
    monkeypatch.setattr(cr, "xfoil_at", lambda ref, a: {"cl": cl_of(a) + 0.05, "cd": 0.018, "cm": -0.05,
                                                         "xtr_top": 0.55 - 0.03 * a, "xtr_bot": 0.95})
    window.app_config.runtime.outputs_dir = str(tmp_path / "out")
    page = window.pages["openfoam_tab"]
    root = Path(__file__).resolve().parent.parent
    page.set_airfoil(Airfoil.from_file(root / "inputs" / "profiles_aircraft" / "naca4412.dat"))
    page.a0.set(0)
    page.a1.set(14)
    page.da.set(2)
    page.start()
    _wait(page, 120)
    labels = [page.angles.item(r, 0).text() for r in range(page.angles.rowCount())]
    assert "+9.0" in labels and "+10.0 ↓" in labels and "+8.0 ↓" in labels
    states = {page.angles.item(r, 0).text(): page.angles.item(r, 1).text() for r in range(page.angles.rowCount())}
    assert states["+14.0"] == of.SKIPPED_STATUS
    assert "⚠ y⁺ máx 2.5" in page.angles.item(page._rows[12.0], 5).text()
    assert sorted(page._live_d) == [8.0, 10.0] and page._xfoil
    assert {"Convergência", "Superfície", "Transição"} <= set(page.deck.groups)
    # resíduos guardados ao vivo, com o fim do arranque marcado
    assert len(page._res[4.0]) == 4 and page._ramp[4.0] == 500
    page.angles.selectRow(page._rows[4.0])
    for group in ("Polar", "Convergência", "Superfície", "Transição"):
        for _l, painter, _n in page.deck.groups[group]["views"]:
            fig = Figure()
            painter(fig)
            assert fig.axes, group
    fig = Figure()
    page._plot(fig, "alpha", "cl")
    assert "descida (histerese)" in [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert (tmp_path / "out" / "coefficients").is_dir()


@pytest.mark.parametrize("attr", ["vlm_conv_tab", "xflr_tab", "aeroelastic_tab", "propeller_tab", "pareto_tab",
                                  "robust_tab", "view3d_tab", "cfd3d_tab", "sim6dof_tab", "panel3d_tab"])
def test_aircraft_study_pages_run_and_draw(window, tmp_path, attr, monkeypatch):
    """Estudos 3D: cada página roda e desenha (CFD 3D com um OpenFOAM falso)."""
    pytest.importorskip("neuralfoil")
    from matplotlib.figure import Figure

    c = window.app_config
    c.project.solver = "neuralfoil"
    c.neuralfoil.model_size = "xsmall"
    c.runtime.outputs_dir = str(tmp_path / "out")
    c.performance.analysis3d.alpha_step = 2.0
    c.performance.analysis3d.n_reynolds = 1
    st = c.performance.studies3d
    st.mc_samples = 20
    st.mc_payload = False
    st.ae_ei_root, st.ae_gj_root = 300.0, 80.0
    st.cfd3d_alphas = [0.0, 4.0]
    oc = c.performance.configuration_optimizer
    oc.max_iterations, oc.population, oc.alpha_step, oc.optimize_chord = 1, 1, 4.0, False
    if attr == "cfd3d_tab":
        import flow.cfd3d as cfd3d

        real = cfd3d.run_cfd3d

        def fake_runner(case, script):
            if script == "Allmesh":
                (case / "constant/polyMesh").mkdir(parents=True)
                (case / "mesh.done").write_text("ok")
                return 0
            d = case / "postProcessing/forceCoeffs/0"
            d.mkdir(parents=True)
            a = float(case.name[1:])
            (d / "coefficient.dat").write_text("# Time Cd Cl CmPitch\n" + "".join(
                f"{i} 0.04 {0.08 * a + 0.3} -0.02\n" for i in range(1, 60)))
            return 0

        monkeypatch.setattr(cfd3d, "run_cfd3d", lambda *a, **k: real(*a, **{**k, "runner": fake_runner}))
    page = window.pages[attr]
    page.load_from_config(c)
    page.generate_report.setChecked(False)
    page.start()
    _wait(page, 600)
    assert page.last_result is not None, attr
    assert page.summary.rowCount() > 2
    views = page.deck.groups["Gráficos"]["views"]
    assert views and all(v[1] is not None for v in views), [v[0] for v in views]
    for label, painter, _note in views:
        fig = Figure(figsize=(8, 5))
        out = painter(fig)
        target = out if isinstance(out, Figure) else fig
        assert target.axes, label
    if attr == "pareto_tab":
        assert page.apply_btn.isEnabled()
        page._apply()
        assert window.plane.aircraft.name.endswith("otimizada")


def test_geometry_fuselage_card_roundtrip(window):
    page = window.pages["geometry_page"]
    page.fus_on.setChecked(True)
    page.fus_len.set(0.9)
    page.fus_x.set(-0.2)
    page._fuselage_changed()
    f = window.plane.aircraft.fuselage
    assert f is not None and f.length == pytest.approx(0.9) and f.x_nose == pytest.approx(-0.2)
    page.fus_x.set("")
    page._fuselage_changed()
    import math

    assert not math.isfinite(window.plane.aircraft.fuselage.x_nose)
    page.fus_on.setChecked(False)
    assert window.plane.aircraft.fuselage is None


def test_cfd3d_live_view(window):
    from matplotlib.figure import Figure

    page = window.pages["cfd3d_tab"]
    page.deck.set_views("Ao vivo", [("Resíduos e CL", page._paint_live, "")])
    for it in (10, 20, 30):
        page._live_q.put({"alpha": 2.0, "iteration": it, "residuals": {"Ux": 1e-2 / it, "p": 1e-1 / it},
                          "cl_hist": [0.1, 0.2, 0.25], "it_hist": [10, 20, 30]})
    page._poll_live()
    assert len(page._live_hist[2.0]) == 3
    fig = Figure()
    page._paint_live(fig)
    assert len(fig.axes) == 2 and fig.axes[0].lines


def test_usability_fixes_manual_switches_and_autoload(window, monkeypatch):
    """F1/Manual, opção principal ligada ao rodar da página, perfis carregados
    sozinhos e números da Geometria no modelo rápido de missão."""
    import webbrowser

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url) or True)
    w = window
    # Manual: menu com atalho F1 e botão em cada página.
    acts = [a for m in w.menuBar().actions() for a in m.menu().actions()]
    f1 = [a for a in acts if a.shortcut().toString() == "F1"]
    assert f1
    w.goto("stall_tab")
    f1[0].trigger()
    assert opened and opened[-1].startswith("file:")
    assert w.current_attr() == "stall_tab"
    # Estrutura: rodar daqui liga "Dimensionar a longarina".
    page = w.pages["structure_page"]
    box = page.form_spec.widget("structure.enabled")
    box.setChecked(False)
    src = w.pages["aircraft_tab"]
    monkeypatch.setattr(src, "start", lambda: None)
    page.start()
    assert box.isChecked() and w.app_config.structure.enabled
    # Decolagem: rodar daqui marca "Carga útil na decolagem".
    src.payload.setChecked(False)
    w.pages["takeoff_page"].start()
    assert src.payload.isChecked()
    # Editor abre com o perfil base desenhado.
    w.goto("editor_tab")
    ed = w.pages["editor_tab"]
    assert ed.base is not None
    # Escoamento 2D: sem perfil, usa o NACA digitado em vez de só avisar.
    fl = w.pages["flow_tab"]
    fl.airfoil = None
    fl.naca.setText("4412")
    assert fl._require() and fl.airfoil is not None
    # Carga útil: copia área, envergadura e massa da Geometria.
    mi = w.pages["mission_tab"]
    mi._from_geometry()
    ac = w.plane.aircraft
    assert mi.form_spec.widget("performance.aircraft.wing_area_m2").get() == pytest.approx(ac.reference_area, rel=1e-3)
    # Nome da página de aeroelasticidade (inclui flutter).
    assert w.pages["aeroelastic_tab"].title == "Aeroelasticidade e flutter"


def test_painel_comparacao_validacao_e_projeto_completo(window, tmp_path, monkeypatch):
    """Painel inicial, selo de checagem, validação contra ensaios, gráficos do
    pré-dimensionamento e .fgproj (salvar e abrir)."""
    from PySide6.QtWidgets import QApplication

    w = window
    app = QApplication.instance()
    home = w.pages["home_page"]
    home.refresh(wait=True)
    app.processEvents()
    names = [m.name for m in home.metrics]
    assert "Massa vazia" in names and any(n.startswith("Margem estática") for n in names)
    assert home.tiles.count() == len(home.metrics)
    # Selo da checagem: CG atrás do ponto neutro vira erro na página.
    plane = w.plane.aircraft
    old_cg = plane.cg_x
    plane.cg_x = old_cg + 0.8 * plane.reference_chord
    page = w.pages["static_page"]
    page.refresh_checks()
    assert page.check_badge.isVisibleTo(page) and "erro" in page.check_badge.text()
    plane.cg_x = old_cg
    # Validação contra ensaios (NeuralFoil, rápido).
    import pytest

    pytest.importorskip("neuralfoil")
    v = w.pages["validation_tab"]
    assert v.cases.count() >= 2
    v.solver.set("neuralfoil")
    v.generate_report.setChecked(False)
    v.start()
    _wait(v, 300)
    assert v.last_result is not None and "2 de 2" in dict(v.summary_rows(v.last_result))["dentro da tolerância"]
    # Pré-dimensionamento com gráficos.
    d = w.pages["design_tab"]
    d.size_one()
    d.calc_takeoff()
    d.calc_stability()
    d.calc_spar()
    assert {"Mapa corda × envergadura", "Orçamento da decolagem", "CG e ponto neutro", "Longarina"} <= set(d._views)
    from matplotlib.figure import Figure

    for painter, _cap in d._views.values():
        fig = Figure()
        painter(fig)
        assert fig.axes
    # Projeto completo: exporta e abre de volta.
    w.app_config.project.name = "Versao A"
    yaml_a = tmp_path / "a.yaml"
    w._save_to(yaml_a)
    bundle = w.export_bundle(tmp_path / "a.fgproj")
    assert bundle.is_file()
    assert w.open_project(bundle)
    assert w.bundle_path == bundle and w.project_path.name == "projeto.yaml"
    assert w.app_config.project.name == "Versao A"
    assert "a.fgproj" in w.windowTitle()
    # Comparar com uma versão de pista diferente.
    from core.config import load_config

    b = load_config(w.project_path)
    b.performance.mission.runway_length_m = 33.0
    b.save(tmp_path / "b.yaml")
    c = w.pages["compare_page"]
    c.b_path.setText(str(tmp_path / "b.yaml"))
    assert c.compare()
    assert any(r["parâmetro"] == "mission.runway_length_m" for r in c.diff_rows)


def test_splash_freezes_last_frame_and_bar_follows_the_load():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from gui_qt.splash import LAST_FRAME, MODULES_SHARE, Splash

    seen = []

    def ready(progress):
        for k in range(4):
            progress(k, 4, "página")
            seen.append(s.still.value)
        progress(1, 1, "")
        seen.append(s.still.value)

    assert LAST_FRAME.is_file()
    s = Splash(ready, sound=False)
    s.show()
    s.skip()
    assert s.layout().currentWidget() is s.still and s._video_over
    img = s.still.grab().toImage()
    assert img.pixelColor(3, 3).lightness() > 200                 # quadro claro, não a tela preta do vídeo
    s._watch = __import__("PySide6.QtCore", fromlist=["QTimer"]).QTimer(s)
    s._loaded = True
    s._check()
    assert seen[0] == MODULES_SHARE and seen == sorted(seen) and seen[-1] == 1.0
    assert s._closed and not s.isVisible()
    app.processEvents()


def test_style_survives_a_folder_with_spaces_and_accents(window):
    """O caminho da pasta não entra no estilo: num "Área de Trabalho" ele quebrava as caixas."""
    from PySide6.QtCore import QFile

    from gui_qt import theme

    css = theme.stylesheet(window.palette)
    assert "url(fgassets:" in css and str(theme.ASSETS.as_posix()) not in css
    assert QFile.exists("fgassets:check.svg")


def test_pages_fit_a_small_screen(window):
    """1366 × 768: a janela cabe e nenhum formulário passa por baixo dos resultados."""
    from PySide6.QtWidgets import QApplication

    from gui_qt.widgets import FormScroll

    window.resize(1366, 700)
    window.show()
    for attr, page in window.pages.items():
        window.goto(attr)
        QApplication.processEvents()
        QApplication.processEvents()
        assert page.width() <= window.stack.width(), attr
        for s in page.findChildren(FormScroll):
            assert s.widget().width() <= s.viewport().width() + 1, attr
            assert s.width() <= s.parentWidget().width() + 1, attr
    assert window.width() <= 1366 and window.height() <= 700


def test_run_bar_shows_time_and_learns_from_the_last_run(window):
    page = window.pages["stall_tab"]
    bar = page.run_bar
    assert bar.left.text() == "Pronto para rodar" and page.progress.mirror is bar
    for turn in range(2):
        page.progress.reset()
        page.progress.set_stage("VLM")
        page.progress.set_elapsed(10.0)
        if turn == 0:
            assert "calculando" in bar.right.text()             # sem histórico não inventa
        page.progress.set_stage("Figuras")
        page.progress.set_elapsed(12.0)
        if turn == 1:
            assert "faltam" in bar.right.text() and bar.bar.value() > 300
        page.progress.set_elapsed(30.0)
        bar.save()
        page.progress.finish("Concluído em 30 s")
        assert "levou 30 s" in bar.right.text() and bar.bar.value() == 1000
    page.progress.reset()
    page.progress.set_elapsed(5.0)
    page.progress.finish("Cancelado")
    assert "parou" in bar.right.text() and bar.bar.value() == 0
    bar.idle()
    assert "≈ 30 s" in bar.right.text()
    assert window.pages["editor_tab"].run_bar.isHidden()


def test_winglet_tip_shows_front_top_and_side(window):
    import types

    from matplotlib.figure import Figure

    from aircraft.winglet import WingletDesign

    fig = Figure(figsize=(6, 2.5))
    page = window.pages["winglet_tab"]
    page._tip_views(fig, types.SimpleNamespace(aircraft=window.plane.aircraft), WingletDesign(height=0.2, sweep=30.0))
    assert [a.get_title()[:7] for a in fig.axes] == ["De fren", "De cima", "De lado"]
    side = fig.axes[2]
    assert (side.get_xlabel(), side.get_ylabel()) == ("x [m]", "z [m]")
    assert max(line.get_ydata().max() for line in side.lines) > 0.19


def test_combo_ends_long_text_with_ellipsis_and_units_stay_together(window):
    from PySide6.QtWidgets import QComboBox

    from gui_qt.widgets import ComboBox, keep_units

    assert keep_units("Vento de través [m/s]") == "Vento de través [m/\u2060s]"
    assert keep_units("Massa / asa") == "Massa / asa"
    box = ComboBox()
    box.addItem("1 · quadrático (só a tração estática)")
    box.resize(120, 28)
    box.grab()
    assert box._cut
    box.resize(500, 28)
    box.grab()
    assert not box._cut
    # Nenhuma página usa o combo do Qt, que corta a letra no meio.
    plain = [b for p in window.pages.values() for b in p.findChildren(QComboBox) if not isinstance(b, ComboBox)]
    assert not plain


def test_page_outside_the_mode_leaves_no_wrong_item_marked(window):
    window.set_mode("projeto")
    window.goto("openfoam_tab")
    window.goto("report_page")
    assert window.nav.currentItem() is None and not window.nav.selectedItems()


def test_style_icons_exist_for_both_themes():
    import re

    from gui_qt import theme

    for p in theme.THEMES.values():
        names = re.findall(r"url\(fgassets:([^)]+)\)", theme.stylesheet(p))
        assert len(set(names)) >= 5 and all((theme.ASSETS / n).is_file() for n in names)


def test_report_figure_is_wrapped_and_readable_in_a_narrow_panel(window):
    from matplotlib.figure import Figure

    from gui_qt.widgets import _FitArea

    fig = Figure(figsize=(12, 3.8), layout="constrained")
    for ax in fig.subplots(1, 3):
        ax.set_title("Curva coordenada (limite: estol, estrutura ou empuxo)")
    area = _FitArea()
    area.resize(560, 260)
    area.set_figure(fig, "#ffffff")
    assert area.w_in < 12 and all("\n" in ax.get_title() for ax in fig.axes)
    area.resize(1500, 800)
    area._fit()
    assert area.w_in == 12

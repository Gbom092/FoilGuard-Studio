"""Fluxo do relatório de aerodinâmica: navegação e leitura dos parâmetros."""

from types import SimpleNamespace

from core.config import AppConfig
from gui.report_flow import REPORT_NAVIGATION, STEPS, step_active, step_params


def _attrs():
    return [attr for _group, nodes in REPORT_NAVIGATION for _label, attr in nodes]


def test_navigation_order_and_unique():
    attrs = _attrs()
    assert len(attrs) == len(set(attrs))
    assert attrs[:4] == ["selection_tab", "optimization_tab", "sensitivity_tab", "openfoam_tab"]
    assert attrs[-1] == "aircraft_tab"
    assert all(a in STEPS for a in attrs if a != "report_page")


def test_params_read_without_errors():
    app = SimpleNamespace(app_config=AppConfig())
    for attr in STEPS:
        lines = step_params(app, attr, AppConfig())
        assert lines, attr
        assert not any(line.startswith("(não foi possível") for line in lines), (attr, lines)


def test_active_from_toggles():
    on = SimpleNamespace(get=lambda: True)
    off = SimpleNamespace(get=lambda: False)
    app = SimpleNamespace(slipstream_tab=SimpleNamespace(enabled=off),
                          aircraft_tab=SimpleNamespace(tail_wake_on=on, lateral_on=off))
    assert step_active(app, "slipstream_tab") is False
    assert step_active(app, "tail_wake_tab") is True
    assert step_active(app, "crosswind_page") is False
    assert step_active(app, "selection_tab") is None


def test_tabs_follow_main_solver():
    from types import SimpleNamespace

    from gui.base_tab import BaseTab

    cfg = SimpleNamespace(project=SimpleNamespace(solver="neuralfoil"))
    fake = SimpleNamespace(xfoil_only=False)
    assert BaseTab.evaluator_for(fake, cfg) == "neuralfoil"
    fake.xfoil_only = True
    assert BaseTab.evaluator_for(fake, cfg) == "xfoil"

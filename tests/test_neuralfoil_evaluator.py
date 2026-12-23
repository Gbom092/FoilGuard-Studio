"""NeuralFoil como avaliador: runner compatível, seleção e otimização sem XFOIL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("neuralfoil")

from core.config import AppConfig, ObjectiveTerm  # noqa: E402
from pipelines.context import build_context  # noqa: E402
from pipelines.optimization import run_optimization  # noqa: E402
from pipelines.selection import run_selection  # noqa: E402
from xfoil.neuralfoil_runner import NeuralFoilRunner  # noqa: E402
from xfoil.runner import AnalysisRequest  # noqa: E402


def _no_xfoil(config: AppConfig) -> AppConfig:
    config.xfoil.executable = "/caminho/que/nao/existe/xfoil"
    return config


def test_polar_do_naca2412_e_plausivel(config, naca2412):
    runner = NeuralFoilRunner(config.xfoil, config.runtime)
    config.xfoil.reynolds = 3e5
    polar = runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis))
    assert polar.status in ("ok", "partial") and polar.n_points > 30
    cl0 = float(np.interp(0.0, polar.alpha, polar.cl))
    assert 0.15 < cl0 < 0.35                      # ~0,25 para o NACA 2412
    assert 1.1 < np.max(polar.cl) < 1.6
    assert 0.004 < np.min(polar.cd) < 0.015
    assert polar.metadata["evaluator"] == "neuralfoil"
    assert 0 <= polar.metadata["confidence_ref_mean"] <= 1


def test_transicao_forcada_aumenta_o_arrasto(config, naca2412):
    runner = NeuralFoilRunner(config.xfoil, config.runtime)
    free = runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis))
    rough = runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis, xtr_top=0.05, xtr_bottom=0.05))
    assert np.min(rough.cd) > 1.2 * np.min(free.cd)


def test_selecao_sem_xfoil(config, tmp_path, profiles_folder):
    config = _no_xfoil(config)
    config.topsis.evaluator = "neuralfoil"
    context = build_context(config, root=tmp_path, evaluator="neuralfoil")
    result = run_selection(context, input_folder=profiles_folder, generate_plots=False)
    assert result.n_analyzed == 4 and result.winners
    report = Path(result.outputs["report"][0]).read_text(encoding="utf-8")
    assert "NeuralFoil" in report


def test_otimizacao_com_neuralfoil_como_avaliador_unico(config, tmp_path, naca2412):
    config = _no_xfoil(config)
    config.optimizer.evaluator = "neuralfoil"
    config.optimizer.objectives = [ObjectiveTerm("CLmax", "maximize", 0.6), ObjectiveTerm("CL_CDref", "maximize", 0.4)]
    config.optimizer.aero_constraints = []
    config.optimizer.cst_order = 4
    config.optimizer.population_size = 4
    config.optimizer.max_iterations = 8
    config.optimizer.prefilter.enabled = True              # é desligado sozinho nesse modo
    folder = tmp_path / "otim"
    folder.mkdir()
    naca2412.to_dat(folder / "naca2412.dat")
    context = build_context(config, root=tmp_path, evaluator="neuralfoil")
    result = run_optimization(context, input_folder=folder, generate_plots=False, generate_report=True)
    item = result.results[0]
    assert item.n_evaluations > 20
    assert item.best_objective <= item.initial_objective + 1e-9
    assert item.prefilter_stats is None or item.prefilter_stats.evaluated == 0


def test_xfoil_ausente_continua_erro_com_avaliador_xfoil(config, tmp_path):
    from xfoil.runner import XfoilNotFoundError

    with pytest.raises(XfoilNotFoundError):
        build_context(_no_xfoil(config), root=tmp_path)


def test_main_solver_runs_aircraft_and_stall(config, tmp_path, profiles_folder):
    """Solver principal NeuralFoil: a análise completa (com polares de elevon) e o estol rodam sem XFOIL."""
    from aircraft.geometry import ControlSurface
    from pipelines.aircraft import run_aircraft
    from pipelines.stall import run_stall
    from tests.test_stall import _plane

    config.project.solver = "neuralfoil"
    config.xfoil.executable = str(tmp_path / "nao_existe" / "xfoil")     # prova que o XFOIL não é chamado
    config.performance.analysis3d.n_reynolds = 2
    config.performance.analysis3d.alpha_step = 2.0
    config.performance.analysis3d.alpha_max = 14.0
    plane = _plane(0.6)
    wing = plane.surfaces[0]
    wing.controls.append(ControlSurface("elevon", hinge_chord=0.75, y_start=0.2, y_end=0.9))
    config.performance.analysis3d.trim_control = "elevon"
    context = build_context(config, root=tmp_path, evaluator="neuralfoil")
    result = run_aircraft(context, aircraft=plane, profiles_folder=profiles_folder, compute_payload=False,
                          generate_plots=False, generate_report=False)
    assert result.polar is not None and result.polar.points
    stall = run_stall(build_context(config, root=tmp_path, evaluator="neuralfoil"), plane, profiles_folder,
                      generate_report=False)
    assert stall.result is not None


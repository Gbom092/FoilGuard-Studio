"""Testes ponta a ponta dos três pipelines, usando o XFOIL de teste."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.config import AppConfig, ObjectiveTerm
from core.missions import apply_mission, load_missions, mission_names
from pipelines.context import build_context
from pipelines.aircraft import run_aircraft
from pipelines.mission import run_mission
from pipelines.optimization import run_optimization
from pipelines.selection import run_selection
from pipelines.sensitivity import run_sensitivity


@pytest.fixture
def context(config: AppConfig, tmp_path: Path):
    """Contexto de execução com workspace temporário."""
    return build_context(config, root=tmp_path)


class TestSelectionPipeline:
    """Fluxo completo de seleção."""

    def test_end_to_end(self, context, profiles_folder):
        result = run_selection(
            context, input_folder=profiles_folder, generate_plots=False
        )

        assert result.n_analyzed == 4
        assert result.topsis is not None
        assert len(result.winners) >= 1
        assert result.topsis.weights.sum() == pytest.approx(1.0)

    def test_fases_carga_util_filtros_pareto_e_incerteza(self, context, profiles_folder):
        from core.config import MetricSpec

        t = context.config.topsis
        t.flight_phases.enabled = True
        t.metrics["payload_kg"] = MetricSpec(criterion="benefit", weight=1.0, enabled=True)
        t.uncertainty.enabled = True
        t.uncertainty.samples = 50
        first = run_selection(context, input_folder=profiles_folder, generate_plots=False, generate_report=False)
        cms = sorted(abs(m["CMref"]) for m in first.metrics.values())
        t.filters.spar_x = 0.25
        t.filters.spar_min_thickness = 0.10                  # todos passam
        t.filters.cm_abs_max = 0.5 * (cms[-1] + cms[-2])     # o mais arqueado sai
        result = run_selection(context, input_folder=profiles_folder, generate_plots=False)
        assert result.phase_metrics and all(len(v) == 3 for v in result.phase_metrics.values())
        assert all("payload_kg" in result.metrics[n] for n in result.metrics)
        assert result.filtered and all("CMref" in m for m in result.filtered.values())
        assert set(result.matrix.alternatives).isdisjoint(result.filtered)
        assert result.pareto
        rows = result.uncertainty.rows()
        assert rows and abs(sum(r["1º lugar [%]"] for r in rows) - 100) < 1e-6

    def test_coefficient_files_written_with_metadata(self, context, profiles_folder):
        run_selection(context, input_folder=profiles_folder,
                      generate_plots=False, generate_report=False)
        files = list(context.workspace.coefficients.glob("*_coef.csv"))
        assert len(files) == 4

        content = files[0].read_text(encoding="utf-8")
        assert content.startswith("#")
        for key in ("reynolds", "ncrit", "panels", "alpha_min", "timestamp"):
            assert key in content
        assert "alpha,CL,CD" in content.replace(" ", "")

    def test_ranking_files_written(self, context, profiles_folder):
        run_selection(context, input_folder=profiles_folder,
                      generate_plots=False, generate_report=False)
        assert (context.workspace.rankings / "ranking.csv").is_file()
        assert (context.workspace.rankings / "ranking.xlsx").is_file()
        assert (context.workspace.rankings / "pesos_utilizados.csv").is_file()

    def test_winner_geometries_copied(self, context, profiles_folder):
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        copied = list(context.workspace.winners.glob("*.dat"))
        assert len(copied) == len(result.winners)
        # São geometrias reais, não apenas nomes.
        assert all(len(p.read_text().splitlines()) > 50 for p in copied)

    def test_report_generated(self, context, profiles_folder):
        result = run_selection(context, input_folder=profiles_folder, generate_plots=False)
        report = result.outputs["report"][0]
        assert report.is_file()
        html = report.read_text(encoding="utf-8")
        assert "Ranking geral" in html
        assert "Auditoria do cálculo TOPSIS" in html

    def test_plots_generated(self, context, profiles_folder):
        result = run_selection(context, input_folder=profiles_folder, generate_report=False)
        assert len(result.outputs["plots"]) >= 5
        assert all(Path(p).is_file() for p in result.outputs["plots"])

    def test_weight_sensitivity_runs(self, context, profiles_folder):
        context.config.topsis.weight_sensitivity.enabled = True
        context.config.topsis.weight_sensitivity.weight_step = 0.15
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert result.weight_sensitivity is not None
        assert result.weight_sensitivity.n_samples > 3
        assert -1.0 <= result.weight_sensitivity.kendall_tau_mean <= 1.0

    def test_profile_filter(self, context, profiles_folder):
        result = run_selection(
            context, input_folder=profiles_folder, profile_filter=["NACA2412"],
            generate_plots=False, generate_report=False,
        )
        assert len(result.airfoils) == 1

    def test_empty_folder_raises(self, context, tmp_path):
        empty = tmp_path / "vazia"
        empty.mkdir()
        with pytest.raises(ValueError):
            run_selection(context, input_folder=empty)

    def test_invalid_profile_does_not_stop_batch(self, context, profiles_folder):
        (profiles_folder / "quebrado.dat").write_text("sem numeros aqui\n")
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert result.n_analyzed == 4
        assert any("quebrado" in name for name, _ in result.failures)

    def test_cache_speeds_second_run(self, context, profiles_folder):
        first = run_selection(context, input_folder=profiles_folder,
                              generate_plots=False, generate_report=False)
        second = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert all(p.metadata.get("from_cache") for p in second.polars.values())
        assert first.winners == second.winners


class TestOptimizationPipeline:
    """Fluxo completo de otimização."""

    @pytest.fixture
    def small_config(self, config: AppConfig) -> AppConfig:
        """Orçamento reduzido para a suíte rodar rápido."""
        config.optimizer.objectives = [
            ObjectiveTerm("CLmax", "maximize", 0.6),
            ObjectiveTerm("CL_CDref", "maximize", 0.4),
        ]
        config.optimizer.aero_constraints = []
        config.optimizer.cst_order = 4
        config.optimizer.population_size = 3
        config.optimizer.max_iterations = 3
        config.optimizer.stall_generations = 2
        config.optimizer.max_time_seconds = 120.0
        return config

    @pytest.fixture
    def single_profile(self, tmp_path, naca2412) -> Path:
        folder = tmp_path / "otim"
        folder.mkdir()
        naca2412.to_dat(folder / "naca2412.dat")
        return folder

    def test_end_to_end(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        result = run_optimization(
            context, input_folder=single_profile,
            generate_plots=False, generate_report=False,
        )

        assert len(result.results) == 1
        item = result.results[0]
        assert item.n_evaluations > 0
        assert item.optimized.validate(repair=True).valid
        assert "CLmax" in item.gains

    def test_robusta_multiponto_carga_util_e_fabricacao(self, small_config, tmp_path, single_profile):
        cfg = small_config
        cfg.optimizer.objectives = [ObjectiveTerm("payload_kg", "maximize", 0.5),
                                    ObjectiveTerm("CL_CDref", "maximize", 0.5)]
        cfg.optimizer.robust.enabled = True
        cfg.optimizer.multipoint.enabled = True
        cfg.optimizer.manufacturing.spar_x = 0.25
        cfg.optimizer.manufacturing.spar_min_thickness = 0.10
        context = build_context(cfg, root=tmp_path)
        result = run_optimization(context, input_folder=single_profile,
                                  generate_plots=False, generate_report=True)
        item = result.results[0]
        assert "payload_kg" in item.original_metrics
        cases = item.case_summary["original"]
        assert set(cases) == {"decolagem", "decolagem·rugoso", "decolagem·BF grosso",
                              "cruzeiro", "cruzeiro·rugoso", "cruzeiro·BF grosso"}
        assert item.best_objective <= item.initial_objective + 1e-6
        from xfoil.shapes import thickness_at

        assert thickness_at(item.optimized, 0.25) >= 0.10 - 1e-3

    def test_parameterization_exported(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        result = run_optimization(context, input_folder=single_profile,
                                  generate_plots=True, generate_report=True)
        item = result.results[0]
        assert item.param_info["kind"] == "cst" and item.param_info["order"] == 4
        assert len(item.param_info["seed"]) == 10
        pngs = list((context.workspace.plots / "optimization").glob("*_parametrizacao.png"))
        assert pngs
        html = result.outputs["report"][0].read_text(encoding="utf-8")
        assert "Parametrização e pontos de controle" in html
        data = json.loads(next(context.workspace.root.rglob("*_optimization.json")).read_text(
            encoding="utf-8"))
        assert len(data["parameterization"]["optimized_vector"]) == 10

    def test_optimizer_improves_or_keeps_objective(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        result = run_optimization(
            context, input_folder=single_profile,
            generate_plots=False, generate_report=False,
        )
        item = result.results[0]
        # A semente é o próprio perfil original, então o melhor J nunca é pior.
        assert item.best_objective <= item.initial_objective + 1e-6

    def test_outputs_written(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        run_optimization(context, input_folder=single_profile,
                         generate_plots=False, generate_report=False)

        folder = context.workspace.optimized
        assert list(folder.glob("*_optimized.dat"))
        json_files = list(folder.glob("*_optimization.json"))
        assert json_files

        payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        for key in ("profile", "xfoil", "objectives", "constraints", "metrics", "geometry"):
            assert key in payload
        assert "gain_percent" in payload["metrics"]

    def test_final_ranking_written(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        run_optimization(context, input_folder=single_profile,
                         generate_plots=False, generate_report=False)
        assert (context.workspace.rankings / "ranking_optimized.csv").is_file()
        assert (context.workspace.rankings / "ranking_optimized.xlsx").is_file()

    def test_geometry_constraints_respected(self, small_config, tmp_path, single_profile):
        small_config.optimizer.geometry.thickness_min = 0.10
        small_config.optimizer.geometry.thickness_max = 0.15
        context = build_context(small_config, root=tmp_path)
        result = run_optimization(context, input_folder=single_profile,
                                  generate_plots=False, generate_report=False)
        thickness = result.results[0].optimized.max_thickness()
        assert 0.095 <= thickness <= 0.155

    def test_report_generated(self, small_config, tmp_path, single_profile):
        context = build_context(small_config, root=tmp_path)
        result = run_optimization(context, input_folder=single_profile, generate_plots=False)
        report = Path(result.outputs["report"][0])
        assert report.is_file()
        assert "Ganhos por perfil" in report.read_text(encoding="utf-8")


class TestSensitivityPipeline:
    """Fluxo completo de sensibilidade construtiva."""

    @pytest.fixture
    def small_config(self, config: AppConfig) -> AppConfig:
        config.construction.roughness.n_levels = 2
        config.construction.waviness.amplitudes = [0.01]
        config.construction.leading_edge.amplitudes = [0.004]
        return config

    @pytest.fixture
    def two_profiles(self, tmp_path, airfoil_set) -> Path:
        folder = tmp_path / "sens"
        folder.mkdir()
        for airfoil in airfoil_set[:2]:
            airfoil.to_dat(folder / f"{airfoil.name}.dat")
        return folder

    def test_end_to_end(self, small_config, tmp_path, two_profiles):
        context = build_context(small_config, root=tmp_path)
        result = run_sensitivity(
            context, input_folder=two_profiles,
            generate_plots=False, generate_report=False,
        )

        assert len(result.results) == 2
        assert len(result.robust_ranking) == 2
        for item in result.results:
            assert np.isfinite(item.sensitivity_index)
            assert item.sensitivity_index >= 0.0
            assert len(item.outcomes) >= 4

    def test_baseline_has_zero_degradation(self, small_config, tmp_path, two_profiles):
        context = build_context(small_config, root=tmp_path)
        result = run_sensitivity(context, input_folder=two_profiles,
                                 generate_plots=False, generate_report=False)
        for item in result.results:
            baseline = next(o for o in item.outcomes if o.case.family == "baseline")
            assert all(v == pytest.approx(0.0, abs=1e-9) for v in baseline.degradation.values())

    def test_defects_degrade_performance(self, small_config, tmp_path, two_profiles):
        """A rugosidade antecipa a transição e deve aumentar o arrasto."""
        context = build_context(small_config, root=tmp_path)
        result = run_sensitivity(context, input_folder=two_profiles,
                                 generate_plots=False, generate_report=False)
        item = result.results[0]
        defects = [o for o in item.outcomes if o.ok and o.case.family != "baseline"]
        assert defects
        # Ao menos um caso deve apresentar degradação mensurável.
        assert any(sum(o.degradation.values()) > 0 for o in defects)

    def test_rankings_are_consistent(self, small_config, tmp_path, two_profiles):
        context = build_context(small_config, root=tmp_path)
        result = run_sensitivity(context, input_folder=two_profiles,
                                 generate_plots=False, generate_report=False)
        robust_first = result.robust_ranking[0]["profile"]
        sensitive_last = result.sensitive_ranking[-1]["profile"]
        assert robust_first == sensitive_last

    def test_outputs_written(self, small_config, tmp_path, two_profiles):
        context = build_context(small_config, root=tmp_path)
        run_sensitivity(context, input_folder=two_profiles,
                        generate_plots=False, generate_report=False)
        root = context.workspace.sensitivity
        assert (root / "rankings" / "sensitivity_ranking.csv").is_file()
        assert (root / "rankings" / "sensitivity_ranking.xlsx").is_file()
        assert list((root / "profiles").glob("*.dat"))
        assert list((root / "coefficients").glob("*_coef.csv"))

    def test_deformed_geometries_are_valid(self, small_config, tmp_path, two_profiles):
        from xfoil.geometry import Airfoil

        context = build_context(small_config, root=tmp_path)
        run_sensitivity(context, input_folder=two_profiles,
                        generate_plots=False, generate_report=False)
        for path in (context.workspace.sensitivity / "profiles").glob("*.dat"):
            assert Airfoil.from_file(path).validate(repair=True).valid, path.name

    def test_report_generated(self, small_config, tmp_path, two_profiles):
        context = build_context(small_config, root=tmp_path)
        result = run_sensitivity(context, input_folder=two_profiles, generate_plots=False)
        report = Path(result.outputs["report"][0])
        html = report.read_text(encoding="utf-8")
        assert "robustez construtiva" in html.lower()
        assert "Degradação relativa" in html or "degradação" in html.lower()


class TestMissions:
    """Catálogo de missões."""

    def test_catalog_loads(self):
        missions = load_missions()
        assert missions
        assert "carga_maxima" in missions

    def test_all_missions_are_valid(self, config):
        for name in mission_names():
            merged = apply_mission(config, name)
            merged.validate()

    def test_mission_replaces_metrics(self, config):
        merged = apply_mission(config, "eficiencia_cruzeiro")
        assert "CL_CDref" in merged.topsis.metrics
        assert merged.topsis.metrics["CL_CDref"].weight == pytest.approx(0.40)

    def test_mission_inherits_untouched_fields(self, config):
        original_reynolds = config.xfoil.reynolds
        merged = apply_mission(config, "carga_maxima")
        assert merged.xfoil.reynolds == original_reynolds

    def test_unknown_mission_raises(self, config):
        from core.config import ConfigError

        with pytest.raises(ConfigError):
            apply_mission(config, "missao_inexistente")


class TestConfigRoundtrip:
    """Serialização da configuração."""

    def test_yaml_roundtrip(self, config, tmp_path):
        path = config.save(tmp_path / "cfg.yaml")
        reloaded = AppConfig.load(path)
        assert reloaded.xfoil.reynolds == config.xfoil.reynolds
        assert reloaded.analysis.alpha_step == config.analysis.alpha_step
        assert set(reloaded.topsis.metrics) == set(config.topsis.metrics)

    def test_json_roundtrip(self, config, tmp_path):
        path = config.save(tmp_path / "cfg.json")
        reloaded = AppConfig.load(path)
        assert reloaded.topsis.configuration == config.topsis.configuration

    def test_metric_specs_survive_roundtrip(self, config, tmp_path):
        config.topsis.metrics["CMref"] = type(
            config.topsis.metrics["CLref"]
        )(criterion="target", weight=0.2, target=-0.05)
        path = config.save(tmp_path / "cfg.yaml")
        reloaded = AppConfig.load(path)
        assert reloaded.topsis.metrics["CMref"].criterion == "target"
        assert reloaded.topsis.metrics["CMref"].target == pytest.approx(-0.05)

    def test_default_config_file_is_valid(self):
        from core.config import DEFAULT_CONFIG_PATH

        loaded = AppConfig.load(DEFAULT_CONFIG_PATH)
        loaded.validate()
        loaded.optimizer.validate()
        assert loaded.xfoil.reynolds == 500_000.0
        assert loaded.xfoil.panels == 220
        assert loaded.analysis.alpha_step == 0.25


class TestQuarantine:
    """Isolamento automático de arquivos com erro e duplicados."""

    @pytest.fixture
    def messy_folder(self, tmp_path, airfoil_set):
        """Pasta com perfis bons, um ilegível e uma duplicata."""
        from xfoil.geometry import Airfoil

        folder = tmp_path / "bagunca"
        folder.mkdir()
        for airfoil in airfoil_set[:2]:
            airfoil.to_dat(folder / f"{airfoil.name}.dat")
        airfoil_set[0].to_dat(folder / "copia_do_primeiro.dat")
        (folder / "ilegivel.dat").write_text("isto nao e um perfil\n")
        return folder

    def test_files_are_moved_to_subfolders(self, context, messy_folder):
        run_selection(context, input_folder=messy_folder,
                      generate_plots=False, generate_report=False)

        assert (messy_folder / "_com_erro" / "ilegivel.dat").is_file()
        assert (messy_folder / "_duplicados" / "copia_do_primeiro.dat").is_file()
        # Os arquivos saíram da pasta principal.
        assert not (messy_folder / "ilegivel.dat").exists()
        assert not (messy_folder / "copia_do_primeiro.dat").exists()

    def test_good_profiles_are_untouched(self, context, messy_folder, airfoil_set):
        run_selection(context, input_folder=messy_folder,
                      generate_plots=False, generate_report=False)
        for airfoil in airfoil_set[:2]:
            assert (messy_folder / f"{airfoil.name}.dat").is_file()

    def test_reason_log_is_written(self, context, messy_folder):
        run_selection(context, input_folder=messy_folder,
                      generate_plots=False, generate_report=False)
        log = (messy_folder / "_com_erro" / "_motivos.txt").read_text(encoding="utf-8")
        assert "ilegivel.dat" in log

    def test_second_run_ignores_quarantined(self, context, messy_folder):
        """A subpasta não é varrida: a rodada seguinte não vê os isolados."""
        first = run_selection(context, input_folder=messy_folder,
                              generate_plots=False, generate_report=False)
        second = run_selection(context, input_folder=messy_folder,
                               generate_plots=False, generate_report=False)
        assert len(second.airfoils) == len(first.airfoils)
        assert not second.failures

    def test_can_be_disabled(self, context, messy_folder):
        context.config.runtime.quarantine_failed = False
        run_selection(context, input_folder=messy_folder,
                      generate_plots=False, generate_report=False)
        assert (messy_folder / "ilegivel.dat").is_file()
        assert not (messy_folder / "_com_erro").exists()

    def test_report_still_lists_failures(self, context, messy_folder):
        """O relatório é gerado antes da quarentena e registra o ocorrido."""
        result = run_selection(context, input_folder=messy_folder, generate_plots=False)
        html = Path(result.outputs["report"][0]).read_text(encoding="utf-8")
        assert "ilegivel.dat" in html


class TestMissionPipeline:
    """Fluxo completo de desempenho de missão."""

    def test_end_to_end(self, context, profiles_folder):
        result = run_mission(
            context, input_folder=profiles_folder,
            generate_plots=False, generate_report=False,
        )
        assert result.results
        assert all(r.payload_kg >= 0 for r in result.results)
        # O ranking sai ordenado do maior para o menor.
        loads = [r.payload_kg for r in result.results]
        assert loads == sorted(loads, reverse=True)
        assert result.density > 0

    def test_ranking_file_written(self, context, profiles_folder):
        result = run_mission(
            context, input_folder=profiles_folder,
            generate_plots=False, generate_report=False,
        )
        files = result.outputs["rankings"]
        assert files and all(Path(f).is_file() for f in files)

    def test_report_and_plots(self, context, profiles_folder):
        result = run_mission(context, input_folder=profiles_folder)
        report = result.outputs["report"][0]
        assert report.is_file()
        text = report.read_text("utf-8")
        assert "Carga útil" in text or "carga útil" in text
        assert result.outputs["plots"]

    def test_runway_length_changes_payload(self, context, profiles_folder):
        context.config.performance.mission.runway_length_m = 40.0
        context.config.performance.mission.min_climb_rate_ms = 0.0
        short = run_mission(
            context, input_folder=profiles_folder,
            generate_plots=False, generate_report=False,
        )
        context.config.performance.mission.runway_length_m = 120.0
        long = run_mission(
            context, input_folder=profiles_folder,
            generate_plots=False, generate_report=False,
        )
        by_name = {r.profile: r.payload_kg for r in short.results}
        for item in long.results:
            if item.profile in by_name:
                assert item.payload_kg >= by_name[item.profile]

    def test_profile_filter(self, context, profiles_folder):
        result = run_mission(
            context, input_folder=profiles_folder, profile_filter=["NACA2412"],
            generate_plots=False, generate_report=False,
        )
        assert len(result.results) == 1


class TestAircraftPipeline:
    """Fluxo completo da aeronave completa."""

    @pytest.fixture
    def plane(self, profiles_folder):
        from aircraft.geometry import example_aircraft

        aircraft = example_aircraft(airfoil="NACA4412", tip_airfoil="NACA2412")
        for surface in aircraft.surfaces:
            if surface.kind != "wing":
                for section in surface.sections:
                    section.airfoil = "NACA2412"
        return aircraft

    def test_end_to_end(self, context, profiles_folder, plane):
        context.config.performance.analysis3d.alpha_max = 10.0
        context.config.performance.analysis3d.alpha_step = 2.0
        context.config.performance.analysis3d.n_reynolds = 2
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False, generate_plots=False, generate_report=False,
        )
        assert result.polar is not None
        assert len(result.polar.points) == 8
        assert result.bank is not None and result.bank.names()
        assert len(result.reynolds) == 2
        # O arrasto é a soma das parcelas em todos os pontos.
        for item in result.polar.points:
            assert item.cd == pytest.approx(
                item.cd_induced + item.cd_viscous + item.cd_parasite
            )

    def test_etapas_desligadas(self, context, profiles_folder, plane):
        a3 = context.config.performance.analysis3d
        a3.alpha_max, a3.alpha_step, a3.n_reynolds = 8.0, 2.0, 1
        a3.lateral_derivatives = a3.tail_wake = a3.control_analysis = False
        context.config.performance.drag.enabled = True
        context.config.performance.slipstream.enabled = True
        context.config.performance.slipstream.diameter_m = 0.36
        context.config.performance.slipstream.thrust_n = 20.0
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False, generate_plots=False, generate_report=False,
        )
        assert result.lateral is None and result.tail_wake is None and result.controls is None
        assert result.polar.points[0].cd_parasite == pytest.approx(
            __import__("aircraft.drag_buildup", fromlist=["x"]).parasite_buildup(
                plane, context.config.performance.drag, a3.velocity_ms, a3.kinematic_viscosity).total)
        assert any(s.q_ratio > 1.5 for s in result.polar.points[0].strips)

    def test_tables_and_report(self, context, profiles_folder, plane):
        context.config.performance.analysis3d.alpha_max = 8.0
        context.config.performance.analysis3d.alpha_step = 2.0
        context.config.performance.analysis3d.n_reynolds = 1
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False,
        )
        assert result.outputs["tables"]
        # Esteira × profundor entra sozinha quando há profundor.
        assert result.tail_wake is not None and result.tail_wake.points
        assert 0.2 < result.tail_wake.depsilon < 0.8
        report = result.outputs["report"][0].read_text(encoding="utf-8")
        assert "Esteira da asa no profundor" in report
        assert result.outputs["plots"]
        report = result.outputs["report"][0]
        assert report.is_file()
        assert "Aeronave" in report.read_text("utf-8")

    def test_estrutura_e_lateral_no_relatorio(
        self, context, profiles_folder, plane
    ):
        """A análise estrutural e a lateral chegam até o relatório."""
        context.config.performance.analysis3d.alpha_max = 8.0
        context.config.performance.analysis3d.alpha_step = 2.0
        context.config.performance.analysis3d.n_reynolds = 1
        context.config.structure.enabled = True
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False,
        )
        assert result.lateral is not None
        assert result.structure is not None, result.failures
        assert result.structure.spar.passed
        assert result.structure.empty_mass_kg > 0
        texto = result.outputs["report"][0].read_text("utf-8")
        assert "Estabilidade látero-direcional" in texto
        assert "Orçamento de massa" in texto

    def test_varredura_e_vento_de_traves_no_relatorio(
        self, context, profiles_folder, plane
    ):
        """A varredura em derrapagem e o vento de través chegam ao relatório."""
        context.config.performance.analysis3d.alpha_max = 8.0
        context.config.performance.analysis3d.alpha_step = 2.0
        context.config.performance.analysis3d.n_reynolds = 1
        context.config.performance.analysis3d.beta_max_deg = 12.0
        context.config.performance.analysis3d.beta_step_deg = 4.0
        context.config.performance.mission.crosswind_ms = 3.0
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False,
        )
        assert result.beta_sweep is not None
        assert result.beta_sweep.beta[-1] == pytest.approx(12.0)
        assert result.crosswind is not None
        assert result.crosswind.beta_deg > 0
        texto = result.outputs["report"][0].read_text("utf-8")
        assert "Até onde a derivada vale" in texto
        assert "Vento de través na corrida" in texto

    def test_comandos_chegam_ao_relatorio(
        self, context, profiles_folder, plane
    ):
        """Com comandos declarados, a aba de autoridade aparece no relatório."""
        from aircraft.geometry import ControlSurface

        plane.wing.controls = [
            ControlSurface("aileron", 0.75, 0.7, plane.wing.half_span,
                           antisymmetric=True, max_deflection=18.0)
        ]
        plane.horizontal_tail.controls = [
            ControlSurface("profundor", 0.65, 0.0,
                           plane.horizontal_tail.half_span, max_deflection=20.0)
        ]
        plane.validate()
        context.config.performance.analysis3d.alpha_max = 8.0
        context.config.performance.analysis3d.alpha_step = 4.0
        context.config.performance.analysis3d.n_reynolds = 1
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False,
        )
        assert result.controls is not None, result.failures
        assert result.controls.pitch_control == "profundor"
        assert result.controls.roll_control == "aileron"
        assert result.controls.trims
        assert result.controls.roll is not None
        texto = result.outputs["report"][0].read_text("utf-8")
        assert "Superfícies de controle" in texto

    def test_sem_comandos_a_secao_nao_aparece(
        self, context, profiles_folder, plane
    ):
        context.config.performance.analysis3d.alpha_max = 6.0
        context.config.performance.analysis3d.alpha_step = 3.0
        context.config.performance.analysis3d.n_reynolds = 1
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False, generate_plots=False, generate_report=False,
        )
        assert result.controls is None

    def test_sem_vento_de_traves_o_caso_nao_e_calculado(
        self, context, profiles_folder, plane
    ):
        context.config.performance.analysis3d.alpha_max = 6.0
        context.config.performance.analysis3d.alpha_step = 3.0
        context.config.performance.analysis3d.n_reynolds = 1
        context.config.performance.analysis3d.beta_max_deg = 0.0
        context.config.performance.mission.crosswind_ms = 0.0
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False, generate_plots=False, generate_report=False,
        )
        assert result.lateral is not None
        assert result.beta_sweep is None
        assert result.crosswind is None

    def test_massa_estimada_realimenta_a_carga_util(
        self, context, profiles_folder, plane
    ):
        """Com 'use_estimated_mass', a massa vazia informada é substituída."""
        context.config.performance.analysis3d.alpha_max = 8.0
        context.config.performance.analysis3d.alpha_step = 2.0
        context.config.performance.analysis3d.n_reynolds = 1
        context.config.structure.enabled = True
        context.config.structure.use_estimated_mass = True
        plane.empty_mass_kg = 6.0
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            generate_plots=False, generate_report=False,
        )
        assert result.structure is not None, result.failures
        assert result.informed_empty_mass == pytest.approx(6.0)
        assert plane.empty_mass_kg == pytest.approx(
            result.structure.empty_mass_kg
        )
        assert plane.empty_mass_kg < 6.0

    def test_perfil_ausente_e_registrado(self, context, profiles_folder, plane):
        plane.wing.sections[-1].airfoil = "PERFIL_QUE_NAO_EXISTE"
        context.config.performance.analysis3d.alpha_max = 6.0
        context.config.performance.analysis3d.alpha_step = 3.0
        context.config.performance.analysis3d.n_reynolds = 1
        result = run_aircraft(
            context, aircraft=plane, profiles_folder=profiles_folder,
            compute_payload=False, generate_plots=False, generate_report=False,
        )
        assert any("PERFIL_QUE_NAO_EXISTE" in name for name, _ in result.failures)
        assert result.polar is not None


class TestRobustnessInTopsis:
    """Robustez construtiva como critério do TOPSIS (missão construcao_artesanal)."""

    def test_mission_weights(self, config):
        cfg = apply_mission(config, "construcao_artesanal")
        m = cfg.topsis.enabled_metrics()
        assert "robustness" in m
        assert sum(s.weight for s in m.values()) == pytest.approx(1.0)
        assert cfg.construction.aggregate_worst_case

    def test_prefilter_and_ranking(self, config, tmp_path, profiles_folder):
        cfg = apply_mission(config, "construcao_artesanal")
        cfg.topsis.robustness_top_k = 2
        cfg.topsis.weight_sensitivity.enabled = False
        ctx = build_context(cfg, root=tmp_path)
        result = run_selection(ctx, input_folder=profiles_folder, generate_plots=False)
        assert "robustness" in result.topsis.criteria
        assert len(result.robustness) == 2
        assert len(result.robustness_excluded) == 2
        assert set(result.topsis.alternatives) == set(result.robustness)
        for name in result.robustness:
            r = result.metrics[name]["robustness"]
            assert 0.0 < r <= 1.0
        html = result.outputs["report"][0].read_text(encoding="utf-8")
        assert "Robustez construtiva" in html

    def test_without_robustness_unchanged(self, context, profiles_folder):
        result = run_selection(context, input_folder=profiles_folder,
                               generate_plots=False, generate_report=False)
        assert not result.robustness
        assert "robustness" not in result.topsis.criteria

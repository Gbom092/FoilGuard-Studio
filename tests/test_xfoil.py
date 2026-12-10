"""Testes de integração da camada XFOIL (com o duplo de teste e com o real)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.config import AnalysisConfig, RuntimeConfig, XfoilConfig
from xfoil.geometry import Airfoil
from xfoil.runner import (
    AnalysisRequest,
    PolarCache,
    XfoilNotFoundError,
    XfoilRunner,
    build_analysis_setup,
    build_command_script,
    build_geometry_setup,
    build_solver_setup,
    check_xfoil,
    find_xfoil,
)

#: Marca para testes que exigem o XFOIL verdadeiro.
requires_real_xfoil = pytest.mark.skipif(
    not check_xfoil(os.environ.get("XFOIL_PATH"))[0],
    reason="XFOIL real não disponível neste ambiente",
)


class TestCommandBuilding:
    """Montagem dos três blocos de comandos."""

    def test_geometry_setup_disables_graphics(self):
        lines = build_geometry_setup(XfoilConfig(), "perfil.dat")
        assert "PLOP" in lines
        assert any(line.startswith("G F") for line in lines)

    def test_geometry_setup_applies_panel_parameters(self):
        config = XfoilConfig(panels=200, te_le_density_ratio=1.15)
        lines = build_geometry_setup(config, "p.dat")
        assert "N 200" in lines
        assert any(line.startswith("R 1.15") for line in lines)
        assert "PANE" in lines and "PPAR" in lines

    def test_solver_setup_sets_ncrit_and_transition(self):
        lines = build_solver_setup(XfoilConfig(ncrit=7.5), 0.10, 0.30)
        assert any("N 7.500" in line for line in lines)
        assert any(line.startswith("XTR 0.1000 0.3000") for line in lines)

    def test_analysis_setup_bidirectional_sweep(self):
        analysis = AnalysisConfig(alpha_min=-8, alpha_max=16, bidirectional_sweep=True)
        lines = build_analysis_setup(XfoilConfig(), analysis, "polar.txt", 500)
        aseq = [line for line in lines if line.startswith("ASEQ")]
        assert len(aseq) == 2
        assert "INIT" in lines

    def test_analysis_setup_single_sweep(self):
        analysis = AnalysisConfig(alpha_min=0, alpha_max=10, bidirectional_sweep=False)
        lines = build_analysis_setup(XfoilConfig(), analysis, "polar.txt", 500)
        assert len([line for line in lines if line.startswith("ASEQ")]) == 1

    def test_script_ends_with_quit(self, naca2412):
        request = AnalysisRequest(naca2412, XfoilConfig(), AnalysisConfig())
        script = build_command_script(request, "p.dat", "polar.txt", 500)
        assert script.strip().endswith("QUIT")
        assert "OPER" in script and "PACC" in script


class TestExecutableDiscovery:
    """Localização do executável."""

    def test_explicit_path_found(self, fake_xfoil):
        assert find_xfoil(str(fake_xfoil)) == Path(fake_xfoil).resolve()

    def test_missing_path_raises(self):
        with pytest.raises(XfoilNotFoundError):
            find_xfoil("/caminho/que/nao/existe/xfoil")

    def test_check_reports_failure_clearly(self):
        ok, message = check_xfoil("/caminho/inexistente/xfoil")
        assert not ok
        assert "não encontrado" in message.lower() or "not" in message.lower()


class TestCacheKey:
    """Determinismo e sensibilidade da chave de cache."""

    def _request(self, **overrides) -> AnalysisRequest:
        foil = Airfoil.naca4("2412").normalize()
        xfoil = XfoilConfig(**{k: v for k, v in overrides.items() if k in XfoilConfig.__dataclass_fields__})
        analysis = AnalysisConfig(
            **{k: v for k, v in overrides.items() if k in AnalysisConfig.__dataclass_fields__}
        )
        return AnalysisRequest(foil, xfoil, analysis)

    def test_identical_requests_share_key(self):
        assert self._request().cache_key() == self._request().cache_key()

    def test_reynolds_changes_key(self):
        assert self._request(reynolds=3e5).cache_key() != self._request(reynolds=5e5).cache_key()

    def test_alpha_range_changes_key(self):
        assert self._request(alpha_max=20.0).cache_key() != self._request(alpha_max=25.0).cache_key()

    def test_geometry_changes_key(self):
        a = AnalysisRequest(Airfoil.naca4("2412").normalize(), XfoilConfig(), AnalysisConfig())
        b = AnalysisRequest(Airfoil.naca4("4412").normalize(), XfoilConfig(), AnalysisConfig())
        assert a.cache_key() != b.cache_key()

    def test_transition_override_changes_key(self):
        base = self._request()
        rough = AnalysisRequest(
            base.airfoil, base.xfoil, base.analysis, xtr_top=0.05, xtr_bottom=0.05
        )
        assert base.cache_key() != rough.cache_key()


class TestRunnerWithFakeXfoil:
    """Execução completa contra o duplo de teste."""

    @pytest.fixture
    def runner(self, config) -> XfoilRunner:
        return XfoilRunner(config.xfoil, config.runtime, config.runtime.outputs_dir)

    def test_successful_run(self, runner, config, naca2412):
        request = AnalysisRequest(naca2412, config.xfoil, config.analysis)
        polar = runner.run(request)

        assert polar.status in ("ok", "partial")
        assert polar.n_points > 20
        assert np.all(polar.cd > 0)
        assert polar.metadata["reynolds"] == config.xfoil.reynolds
        assert polar.metadata["panels"] == config.xfoil.panels
        assert "timestamp" in polar.metadata

    def test_metadata_is_complete(self, runner, config, naca2412):
        polar = runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis))
        for key in (
            "profile", "reynolds", "ncrit", "panels", "iterations",
            "alpha_min", "alpha_max", "alpha_step", "timestamp", "status",
        ):
            assert key in polar.metadata

    def test_cache_avoids_second_execution(self, runner, config, naca2412):
        request = AnalysisRequest(naca2412, config.xfoil, config.analysis)
        first = runner.run(request)
        second = runner.run(request)

        assert second.metadata.get("from_cache") is True
        assert np.allclose(first.alpha, second.alpha)

    def test_cache_disabled_reruns(self, config, naca2412):
        runtime = RuntimeConfig(
            use_cache=False,
            cache_dir=config.runtime.cache_dir,
            outputs_dir=config.runtime.outputs_dir,
        )
        runner = XfoilRunner(config.xfoil, runtime, config.runtime.outputs_dir)
        request = AnalysisRequest(naca2412, config.xfoil, config.analysis)
        runner.run(request)
        assert runner.run(request).metadata.get("from_cache") is None

    def test_cache_clear(self, runner, config, naca2412):
        runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis))
        assert runner.cache.clear() > 0

    def test_failure_is_isolated(self, runner, config, naca2412, monkeypatch, tmp_path):
        """O duplo de teste falha quando existe um arquivo FAIL no cwd — mas o
        cwd é o diretório temporário isolado, então isso não pode acontecer:
        aqui usamos um executável inexistente para forçar o caminho de erro."""
        broken = XfoilConfig(
            executable=str(runner.executable), reynolds=3e5, timeout=0.001, max_retries=0
        )
        slow_runner = XfoilRunner(broken, config.runtime, config.runtime.outputs_dir)
        polar = slow_runner.run(
            AnalysisRequest(naca2412, broken, config.analysis), use_cache=False
        )
        assert polar.status == "failed"
        assert polar.messages
        assert polar.n_points == 0

    def test_batch_execution(self, runner, config, airfoil_set):
        requests = [
            AnalysisRequest(foil, config.xfoil, config.analysis) for foil in airfoil_set
        ]
        events = []
        results = runner.run_batch(
            requests, n_workers=1,
            progress=lambda d, t, i, s: events.append((d, t, i, s)),
        )
        assert len(results) == len(airfoil_set)
        assert all(p.status != "failed" for p in results.values())
        assert len(events) == len(airfoil_set)

    def test_batch_uses_cache_on_second_call(self, runner, config, airfoil_set):
        requests = [
            AnalysisRequest(foil, config.xfoil, config.analysis) for foil in airfoil_set
        ]
        runner.run_batch(requests, n_workers=1)
        second = runner.run_batch(requests, n_workers=1)
        assert all(p.metadata.get("from_cache") for p in second.values())

    def test_rerun_failed_only(self, runner, config, airfoil_set):
        requests = [
            AnalysisRequest(foil, config.xfoil, config.analysis) for foil in airfoil_set
        ]
        results = runner.run_batch(requests, n_workers=1)
        # Marca um como falho e verifica que só ele é reprocessado.
        failed_name = requests[0].name()
        results[failed_name].status = "failed"
        updated = runner.rerun_failed(requests, results)
        assert updated[failed_name].status != "failed"

    def test_individual_logs_written(self, runner, config, naca2412):
        runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis), use_cache=False)
        logs = list(Path(config.runtime.outputs_dir).glob("*.log"))
        assert logs

    def test_physically_sensible_results(self, runner, config):
        """Um perfil mais arqueado deve gerar mais sustentação."""
        results = {}
        for digits in ("0012", "4412"):
            foil = Airfoil.naca4(digits).normalize()
            polar = runner.run(AnalysisRequest(foil, config.xfoil, config.analysis))
            results[digits] = float(np.max(polar.cl))
        assert results["4412"] > results["0012"]


@requires_real_xfoil
class TestRealXfoil:
    """Testes contra o XFOIL verdadeiro (pulados se não instalado)."""

    def test_naca2412_matches_known_behaviour(self, tmp_path):
        config = XfoilConfig(reynolds=500_000.0, panels=180, max_iterations=300)
        analysis = AnalysisConfig(alpha_min=-4, alpha_max=12, alpha_step=1.0)
        runtime = RuntimeConfig(use_cache=False, outputs_dir=str(tmp_path))

        runner = XfoilRunner(config, runtime, tmp_path)
        polar = runner.run(AnalysisRequest(Airfoil.naca4("2412").normalize(), config, analysis))

        assert polar.status in ("ok", "partial")
        assert polar.n_points >= 8
        # Valores de referência amplamente documentados para o NACA 2412.
        cl_at_zero = float(np.interp(0.0, polar.alpha, polar.cl))
        assert 0.15 < cl_at_zero < 0.35
        assert 0.004 < float(np.min(polar.cd)) < 0.015


class TestCachedMetadataFreshness:
    """Metadados de pós-processamento acompanham a execução atual, não o cache."""

    @pytest.fixture
    def runner(self, config) -> XfoilRunner:
        return XfoilRunner(config.xfoil, config.runtime, config.runtime.outputs_dir)

    def test_reference_interval_is_refreshed(self, runner, config, naca2412):
        """Mudar o intervalo de referência não reexecuta o XFOIL, mas o
        arquivo de coeficientes precisa declarar o intervalo novo."""
        first = AnalysisConfig(
            alpha_min=-6, alpha_max=18, alpha_step=0.5,
            alpha_ref_min=0.0, alpha_ref_max=8.0,
        )
        polar = runner.run(AnalysisRequest(naca2412, config.xfoil, first))
        assert polar.metadata["alpha_ref_min"] == 0.0

        # Mesma polar (mesma chave de cache), outro intervalo de referência.
        second = AnalysisConfig(
            alpha_min=-6, alpha_max=18, alpha_step=0.5,
            alpha_ref_min=2.0, alpha_ref_max=8.0,
        )
        cached = runner.run(AnalysisRequest(naca2412, config.xfoil, second))
        assert cached.metadata.get("from_cache") is True
        assert cached.metadata["alpha_ref_min"] == 2.0
        assert cached.metadata["alpha_ref_max"] == 8.0

    def test_stall_criterion_is_refreshed(self, runner, config, naca2412):
        base = AnalysisConfig(alpha_min=-6, alpha_max=18, alpha_step=0.5)
        runner.run(AnalysisRequest(naca2412, config.xfoil, base))

        changed = AnalysisConfig(
            alpha_min=-6, alpha_max=18, alpha_step=0.5, stall_criterion="cl_max"
        )
        cached = runner.run(AnalysisRequest(naca2412, config.xfoil, changed))
        assert cached.metadata["stall_criterion"] == "cl_max"

    def test_batch_also_refreshes(self, runner, config, airfoil_set):
        base = AnalysisConfig(alpha_min=-6, alpha_max=18, alpha_step=0.5)
        requests = [AnalysisRequest(a, config.xfoil, base) for a in airfoil_set]
        runner.run_batch(requests, n_workers=1)

        changed = AnalysisConfig(
            alpha_min=-6, alpha_max=18, alpha_step=0.5, alpha_ref_min=3.0
        )
        again = runner.run_batch(
            [AnalysisRequest(a, config.xfoil, changed) for a in airfoil_set],
            n_workers=1,
        )
        assert all(p.metadata["alpha_ref_min"] == 3.0 for p in again.values())

    def test_solver_parameters_still_invalidate_cache(self, runner, config, naca2412):
        """Parâmetros que mudam a polar continuam forçando reexecução."""
        analysis = AnalysisConfig(alpha_min=-6, alpha_max=18, alpha_step=0.5)
        runner.run(AnalysisRequest(naca2412, config.xfoil, analysis))

        other = XfoilConfig(
            executable=config.xfoil.executable, reynolds=900_000.0, panels=160
        )
        fresh = runner.run(AnalysisRequest(naca2412, other, analysis))
        assert fresh.metadata.get("from_cache") is None
        assert fresh.metadata["reynolds"] == 900_000.0


class TestCancellation:
    """Cancelamento responsivo: o pedido chega ao processo do XFOIL."""

    @pytest.fixture()
    def slow_xfoil(self, tmp_path: Path) -> Path:
        """Executável que simplesmente dorme, para simular uma análise longa."""
        if os.name == "nt":  # pragma: no cover - a suíte roda em POSIX
            pytest.skip("teste de cancelamento específico de POSIX")
        script = tmp_path / "slow_xfoil"
        script.write_text("#!/bin/sh\nsleep 60\n", encoding="utf-8")
        script.chmod(0o755)
        return script

    def _runner(self, executable: Path, tmp_path: Path, flag: dict) -> XfoilRunner:
        config = XfoilConfig(
            executable=str(executable), timeout=120.0, max_retries=0
        )
        runtime = RuntimeConfig(
            use_cache=False, cache_dir=str(tmp_path / "cache"),
            outputs_dir=str(tmp_path),
        )
        return XfoilRunner(
            config, runtime, log_dir=tmp_path / "logs",
            cancelled=lambda: flag["cancel"],
        )

    def test_cancelamento_nao_espera_o_timeout(self, slow_xfoil, tmp_path, naca2412):
        """Sem isto, o cancelamento esperaria os 120 s do tempo limite."""
        flag = {"cancel": False}
        runner = self._runner(slow_xfoil, tmp_path, flag)
        request = AnalysisRequest(naca2412, runner.config, AnalysisConfig())

        threading.Timer(0.3, lambda: flag.__setitem__("cancel", True)).start()
        started = time.perf_counter()
        polar = runner.run(request, use_cache=False)
        elapsed = time.perf_counter() - started

        assert polar.status == "cancelled"
        assert elapsed < 5.0

    def test_cancelado_nao_e_o_mesmo_que_falhado(self, slow_xfoil, tmp_path, naca2412):
        """Um perfil cancelado não foi analisado; não é geometria ruim."""
        flag = {"cancel": True}
        runner = self._runner(slow_xfoil, tmp_path, flag)
        polar = runner.run(
            AnalysisRequest(naca2412, runner.config, AnalysisConfig()),
            use_cache=False,
        )
        assert polar.status == "cancelled"
        assert polar.status != "failed"

    def test_lote_paralelo_e_interrompido(self, slow_xfoil, tmp_path, airfoil_set):
        flag = {"cancel": False}
        runner = self._runner(slow_xfoil, tmp_path, flag)
        requests = [
            AnalysisRequest(foil, runner.config, AnalysisConfig())
            for foil in airfoil_set
        ]

        threading.Timer(0.5, lambda: flag.__setitem__("cancel", True)).start()
        started = time.perf_counter()
        runner.run_batch(requests, n_workers=2)
        elapsed = time.perf_counter() - started

        assert elapsed < 10.0

    def test_sem_cancelamento_a_execucao_segue(self, config, naca2412, tmp_path):
        """A verificação não pode interferir na execução normal."""
        runner = XfoilRunner(config.xfoil, config.runtime, tmp_path)
        polar = runner.run(
            AnalysisRequest(naca2412, config.xfoil, config.analysis),
            use_cache=False,
        )
        assert polar.status in ("ok", "partial")

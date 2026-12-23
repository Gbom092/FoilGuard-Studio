"""Testes das peças de usabilidade que não dependem de janela."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core import cost
from core.config import AppConfig
from core.error_help import explain, friendly
from core.help_doc import anchor_for, slug, to_html
from core.history import config_diff, load_all, record
from core.project import QUALITY_LEVELS, WizardAnswers, apply_quality, apply_wizard, detect_quality, reynolds
from core.summaries import selection, summarize


def test_presets_de_qualidade_ida_e_volta():
    c = AppConfig()
    assert detect_quality(c) == "Equilibrado"
    for level in QUALITY_LEVELS:
        apply_quality(c, level)
        assert detect_quality(c) == level
    c.xfoil.panels = 123
    assert detect_quality(c) == "personalizado"


def test_assistente_monta_projeto():
    c = apply_wizard(AppConfig(), WizardAnswers(name="projeto_b", mission="carga_maxima", re_min=4e5, re_max=2e5,
                                                runway_m=45, quality="Rápido"))
    assert c.project.name == "projeto_b"
    assert 2e5 < c.xfoil.reynolds < 4e5          # média geométrica, faixa invertida aceita
    assert c.topsis.flight_phases.enabled
    assert [p.reynolds for p in c.topsis.flight_phases.phases][0] == 2e5
    assert c.performance.mission.runway_length_m == 45
    assert detect_quality(c) == "Rápido"
    assert reynolds(10, 0.3) == pytest.approx(2e5)


def test_projeto_salvo_e_reaberto(tmp_path):
    c = AppConfig()
    c.project.name = "teste"
    c.project.active_airfoil = "NACA4412"
    path = c.save(tmp_path / "p.yaml")
    d = AppConfig.load(path)
    assert d.project.name == "teste" and d.project.active_airfoil == "NACA4412"


def test_estimativa_de_custo_escala_com_opcoes():
    c = AppConfig()
    base = cost.selection(c, 10)
    c.topsis.flight_phases.enabled = True
    assert cost.selection(c, 10).polars == base.polars * (1 + len(c.topsis.flight_phases.phases))
    o1 = cost.optimization(c, 1)
    c.optimizer.robust.enabled = True
    assert cost.optimization(c, 1).polars == 3 * o1.polars
    assert "polar" in base.text()
    assert cost.format_duration(30) == "30 s" and cost.format_duration(600) == "10 min"
    assert cost.update_factor(None, 10, 20) == pytest.approx(2.0)


def test_contagem_de_perfis(tmp_path):
    for n in ("a.dat", "b.dat", "c.txt", "d.csv"):
        (tmp_path / n).write_text("x")
    assert cost.count_profiles(tmp_path) == 3
    assert cost.count_profiles(tmp_path, ["a", "c.txt"]) == 2


def test_erros_traduzidos():
    what, action = explain("Perfil X: XFOIL não convergiu em 5 ângulos")
    assert "convergiu" in what and "iterações" in action
    assert "xfoil" in explain("FileNotFoundError: executável do XFOIL não encontrado")[1].lower()
    assert friendly("algo estranho").endswith("log da aba.")


def test_resumo_da_selecao():
    topsis = SimpleNamespace(ranking=lambda: [{"profile": "A", "topsis_score": 0.8},
                                              {"profile": "B", "topsis_score": 0.79}])
    unc = SimpleNamespace(p_first={"A": 0.4, "B": 0.6})
    res = SimpleNamespace(topsis=topsis, uncertainty=unc, weight_sensitivity=None, filtered={}, failures=[],
                          metrics={"A": {"CLmax": 1.6}})
    text, nums = selection(res)
    assert "Vencedor: A" in text and "B é 1º mais vezes" in text and "Diferença pequena" in text
    assert nums["CLmax do 1º"] == 1.6
    assert summarize("aba_sem_resumo", SimpleNamespace(outputs={}, failures=[]))[0].startswith("Concluído")


def test_historico_e_diferenca(tmp_path):
    c = AppConfig()
    c.runtime.outputs_dir = str(tmp_path)
    r1 = record(c, "selection_tab", "Seleção", 1000.0, 3.0, "ok", {"x": 1.0})
    c2 = c.copy()
    c2.xfoil.panels = 300
    record(c2, "selection_tab", "Seleção", 2000.0, 3.0, "ok", {"x": 2.0})
    recs = load_all(tmp_path)
    assert [r.numbers["x"] for r in recs] == [2.0, 1.0] and r1 is not None
    diff = config_diff(AppConfig.load(recs[1].config_file), AppConfig.load(recs[0].config_file))
    assert ("xfoil.panels", 220, 300) in diff


def test_manual_html_e_ancoras():
    html, heads = to_html("# Título Á\n\ntexto **forte** e `código`\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- item\n")
    assert '<h1 id="titulo-a">' in html and "<b>forte</b>" in html and "<table>" in html and "<li>item</li>" in html
    assert slug("Módulo 1 — Seleção") == "modulo-1-selecao"
    assert anchor_for("selection_tab") and anchor_for("flap_tab")


def test_resumo_da_otimizacao_com_varios_perfis():
    from core.summaries import optimization

    ok = SimpleNamespace(profile="A", succeeded=True, gains={"CLmax": 6.0, "CDref": 2.0}, stop_reason="")
    bad = SimpleNamespace(profile="B", succeeded=False, gains={}, stop_reason="sem melhoria")
    topsis = SimpleNamespace(ranking=lambda: [{"profile": "B"}, {"profile": "A"}])
    text, nums = optimization(SimpleNamespace(results=[ok, bad], topsis=topsis))
    assert "1 de 2 perfis melhoraram" in text
    assert text.index("1º B (não melhorou)") < text.index("2º A: CLmax +6,0 %")
    assert nums["2º A: ganho CLmax [%]"] == 6.0


def test_candidatos_da_otimizacao_pulam_quem_nao_melhorou(tmp_path):
    pytest.importorskip("tkinter")
    from gui.active_profile import optimized_candidates

    (tmp_path / "opt").mkdir()
    for n in ("A", "B"):
        (tmp_path / "opt" / f"{n}_optimized.dat").write_text("x")
    app = SimpleNamespace(app_config=SimpleNamespace(runtime=SimpleNamespace(outputs_dir=str(tmp_path))))
    a = SimpleNamespace(profile="A", succeeded=True, gains={"CLmax": 3.0})
    b = SimpleNamespace(profile="B", succeeded=False, gains={})
    c = SimpleNamespace(profile="C", succeeded=True, gains={"CL_CDref": 4.0})
    topsis = SimpleNamespace(ranking=lambda: [{"profile": "B"}, {"profile": "C"}, {"profile": "A"}])
    out = optimized_candidates(app, SimpleNamespace(results=[a, b, c], topsis=topsis))
    assert [label.split(":")[0] for label, _p in out] == ["3º A_optimized"]   # C não tem .dat, B não melhorou
    assert "CLmax +3,0 %" in out[0][0]


def test_projeto_guarda_a_geometria_da_aeronave(tmp_path):
    from aircraft.geometry import Aircraft, example_aircraft

    plane = example_aircraft()
    plane.name = "DV_TESTE"
    plane.surfaces[0].sections[0].chord = 0.777
    c = AppConfig()
    c.project.aircraft = plane.to_dict()
    d = AppConfig.load(c.save(tmp_path / "p.yaml"))
    back = Aircraft.from_dict(d.project.aircraft)
    assert back.name == "DV_TESTE" and back.surfaces[0].sections[0].chord == pytest.approx(0.777)

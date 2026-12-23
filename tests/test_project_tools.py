"""Checagem antes de rodar, projeto completo (.fgproj), validação contra ensaios,
painel/comparação, pré-triagem da otimização e pacote LaTeX."""

import copy
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aircraft.geometry import example_aircraft
from core import dashboard, preflight
from core.config import AppConfig


@pytest.fixture
def plane():
    return example_aircraft("NACA4412")


# --------------------------------------------------------------------------- #
# Checagem antes de rodar
# --------------------------------------------------------------------------- #
def test_preflight_acusa_pasta_vazia_cg_e_trem(plane, tmp_path):
    cfg = AppConfig()
    empty = tmp_path / "vazia"
    empty.mkdir()
    issues = preflight.check("selection_tab", cfg, plane, empty)
    assert any(i.level == preflight.ERROR and "vazia" in i.text for i in issues)

    ok = preflight.check("aircraft_tab", cfg, plane)
    assert not any(i.level == preflight.ERROR for i in ok), [i.line() for i in ok]

    back = copy.deepcopy(plane)
    back.cg_x += 0.8 * back.reference_chord          # CG atrás do ponto neutro
    issues = preflight.check("aircraft_tab", cfg, back)
    assert any(i.level == preflight.ERROR and "instável" in i.text for i in issues)

    gear = copy.deepcopy(plane)
    from aircraft.geometry import LandingGear

    gear.landing_gear = LandingGear(main_x=gear.cg_x - 0.05)     # trem à frente do CG
    issues = preflight.check("takeoff_page", cfg, gear, with_vlm=False)
    assert any("trem principal" in i.text and i.level == preflight.ERROR for i in issues)

    cfg.performance.analysis3d.alpha_max = 10.0
    issues = preflight.check("stall_tab", cfg, plane, with_vlm=False)
    assert any("estol" in i.text for i in issues)
    assert preflight.summary(issues).startswith("1 aviso") or "aviso" in preflight.summary(issues)


def test_preflight_estima_a_busca_longa(plane):
    cfg = AppConfig()
    cfg.performance.configuration_optimizer.max_iterations = 200
    issues = preflight.check("pareto_tab", cfg, plane, with_vlm=False)
    assert any("avaliações" in i.text for i in issues)


# --------------------------------------------------------------------------- #
# Projeto completo
# --------------------------------------------------------------------------- #
def test_fgproj_leva_perfis_aeronave_e_analises(tmp_path, monkeypatch):
    from core.project_bundle import pack, read_manifest, unpack

    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "entrada"
    (inputs / "profiles_selection" / "_com_erro").mkdir(parents=True)
    (inputs / "profiles_selection" / "a.dat").write_text("A\n1 0\n0 0\n1 0\n")
    (inputs / "profiles_selection" / "_com_erro" / "ruim.dat").write_text("x")
    active = tmp_path / "meu_perfil.dat"
    active.write_text("M\n1 0\n0 0\n1 0\n")
    results = tmp_path / "proj_analises.fgres"
    results.write_bytes(b"conteudo")
    cfg = AppConfig()
    cfg.project.name = "Teste"
    cfg.runtime.inputs_dir = str(inputs)
    cfg.project.active_airfoil = str(active)
    cfg.performance.aircraft_file = ""
    out = pack(cfg, tmp_path / "saida" / "teste", results)
    assert out.suffix == ".fgproj"
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
    assert "inputs/profiles_selection/a.dat" in names
    assert not any("_com_erro" in n for n in names)
    assert "projeto_analises.fgres" in names and "arquivos/meu_perfil.dat" in names
    assert read_manifest(out)["projeto"] == "Teste"

    yaml_path, manifest = unpack(out, tmp_path / "aberto")
    from core.config import load_config

    back = load_config(yaml_path)
    assert Path(back.runtime.inputs_dir).is_absolute()
    assert (Path(back.runtime.inputs_dir) / "profiles_selection" / "a.dat").is_file()
    assert Path(back.project.active_airfoil).is_file()
    assert (yaml_path.parent / "projeto_analises.fgres").read_bytes() == b"conteudo"
    assert manifest["analises"] is True


def test_fgproj_recusa_caminho_para_fora(tmp_path):
    import json

    from core.project_bundle import unpack

    bad = tmp_path / "mau.fgproj"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("manifesto.json", json.dumps({"formato": "foilguard-projeto", "versao": 1}))
        z.writestr("../fora.txt", "x")
    with pytest.raises(ValueError):
        unpack(bad, tmp_path / "dest")
    assert not (tmp_path / "fora.txt").exists()


# --------------------------------------------------------------------------- #
# Validação contra ensaios
# --------------------------------------------------------------------------- #
def test_casos_de_referencia_e_metricas():
    from pipelines.validation import compare, list_references

    refs = list_references()
    assert len(refs) >= 2 and all(r.reynolds in (2e5, 3e5) for r in refs)
    case = refs[0]
    exact = SimpleNamespace(alpha=case.alpha, cl=case.cl, cd=np.where(np.isfinite(case.cd), case.cd, 0.02),
                            cm=case.cm, n_points=len(case.alpha))
    m = compare(case, exact)
    assert m["passed"] == 1.0 and m["cl_rms"] < 1e-9
    off = SimpleNamespace(alpha=case.alpha, cl=case.cl + 0.2, cd=exact.cd * 1.5, cm=case.cm, n_points=len(case.alpha))
    m = compare(case, off)
    assert m["passed"] == 0.0 and m["cl_rms"] == pytest.approx(0.2)


def test_neuralfoil_dentro_da_tolerancia_no_e387(tmp_path, config):
    pytest.importorskip("neuralfoil")
    from pipelines.context import build_context
    from pipelines.validation import list_references, run_validation

    cfg = config
    cfg.runtime.outputs_dir = str(tmp_path / "out")
    ctx = build_context(cfg, root=tmp_path, evaluator="neuralfoil")
    out = run_validation(ctx, list_references(), generate_report=True)
    res = out.result
    assert len(res.metrics) == len(res.cases)
    # Se esta checagem falhar, o NeuralFoil (ou a leitura dos ensaios) piorou.
    assert all(m.get("passed") for m in res.metrics.values()), res.rows()
    assert out.figures and out.outputs["report"][0].is_file()


def test_caso_do_usuario_csv(tmp_path):
    from pipelines.validation import list_references, read_reference

    (tmp_path / "meu.csv").write_text("# perfil: NACA2412\n# reynolds: 3e5\n# fonte: túnel da equipe\n"
                                      "alpha;cl;cd;cm\n0;0,25;0,010;-0,05\n4;0,7;0,012;-0,05\n8;1,1;0,02;-0,04\n")
    ref = read_reference(tmp_path / "meu.csv")
    assert ref.reynolds == 3e5 and ref.cl[1] == pytest.approx(0.7) and ref.source == "túnel da equipe"
    assert any(r.name == "meu" for r in list_references(tmp_path))


# --------------------------------------------------------------------------- #
# Painel e comparação
# --------------------------------------------------------------------------- #
def test_diff_so_o_que_mudou_e_metricas(plane):
    a = AppConfig()
    a.project.aircraft = plane.to_dict()
    b = copy.deepcopy(a)
    b.project.aircraft["empty_mass_kg"] = float(a.project.aircraft["empty_mass_kg"]) + 0.5
    b.performance.mission.runway_length_m = 55.0
    rows = dashboard.diff(a.to_dict(), b.to_dict())
    keys = [r["parâmetro"] for r in rows]
    assert keys[0].startswith("aeronave.") and "mission.runway_length_m" in keys
    assert len(rows) == 2
    geo = dashboard.geometry_metrics(plane, a, 0.12)
    names = {m.name: m for m in geo}
    assert names["Margem estática (VLM linear)"].status == dashboard.GOOD
    assert dashboard.margin_status(-0.02, 0.05, 0.25)[0] == dashboard.BAD


# --------------------------------------------------------------------------- #
# Otimização: lote, substituto e processos
# --------------------------------------------------------------------------- #
def _bare_optimizer(n_var=3):
    from aircraft.optimize import ConfigurationOptimizer, DesignVariable

    opt = ConfigurationOptimizer.__new__(ConfigurationOptimizer)
    opt.variables = [DesignVariable(f"v{i}", "twist", 0, i, -1.0, 1.0, 0.0) for i in range(n_var)]
    opt.use_surrogate = True
    opt._sx, opt._sy, opt.screened = [], [], 0
    opt._screen_rng = np.random.default_rng(0)
    return opt


def test_substituto_descarta_so_o_claramente_ruim():
    opt = _bare_optimizer()
    assert opt._screen([np.zeros(3)] * 5) == {}          # poucos pontos: não opina
    rng = np.random.default_rng(1)
    for _ in range(60):
        x = rng.uniform(-1, 1, 3)
        opt._sx.append(opt._normalized(x))
        opt._sy.append(float(np.sum(x ** 2)))           # tigela: melhor no centro
    cand = [np.zeros(3), np.full(3, 0.95), np.full(3, -0.95), np.array([0.1, -0.1, 0.0]), np.full(3, 0.9),
            np.full(3, -0.9), np.array([0.95, -0.95, 0.95]), np.array([0.0, 0.05, 0.0]), np.full(3, 0.97),
            np.full(3, -0.97)]
    skipped = opt._screen(cand)
    assert 0 not in skipped and 3 not in skipped and 7 not in skipped   # os bons são sempre avaliados
    assert skipped and all(i in (1, 2, 4, 5, 6, 8, 9) for i in skipped)
    assert len(cand) - len(skipped) >= math.ceil(0.3 * len(cand))


def test_nsga2_em_lote_igual_ao_um_por_vez():
    from aircraft.optimize import nsga2

    def f(x):
        return ((float(x[0] ** 2), float((x[0] - 1) ** 2)), 0.0, 0.0)

    calls = []

    def many(xs):
        calls.append(len(xs))
        return [f(x) for x in xs]

    a = nsga2(f, [(-1, 2)], 8, 3, 0)
    b = nsga2(f, [(-1, 2)], 8, 3, 0, evaluate_many=many)
    assert calls and all(c == 8 for c in calls)
    assert [tuple(np.round(x, 9)) for x, _ in a] == [tuple(np.round(x, 9)) for x, _ in b]


# --------------------------------------------------------------------------- #
# Outros
# --------------------------------------------------------------------------- #
def test_mapa_da_asa_coerente_com_o_dimensionamento():
    from design import quick

    kw = dict(mission=quick.MISSION_PAYLOAD, speed=14.0, empty_mass=6.0, wing_area_density=0.8,
              chord_range=(0.25, 0.5), span_range=(1.5, 2.6), cl_margin=1.2)
    best = quick.size_wing("p", 1.6, 0.02, **kw)
    m = quick.wing_map(1.6, 0.02, **kw)
    ld = np.where(m["feasible"], m["ld"], -np.inf)
    i, j = np.unravel_index(int(np.argmax(ld)), ld.shape)
    assert m["span"][i] == pytest.approx(best.span) and m["chord"][j] == pytest.approx(best.chord)


def test_pacote_de_figuras_e_tabelas(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iolayer.project_report import MathSection, write_package, write_project

    fig, ax = plt.subplots()
    ax.plot([0, 1])
    png = tmp_path / "src" / "curva.png"
    png.parent.mkdir()
    fig.savefig(png)
    plt.close(fig)
    sec = MathSection("selecao", "Seleção", "")
    sec.add_table([{"perfil": "A", "nota": 0.8}], "Ranking")
    sec.add_figure(png, "Curva")
    write_project([sec], tmp_path / "rel", "Teste")
    index = write_package([sec], tmp_path / "rel")
    text = index.read_text(encoding="utf-8")
    assert "\\input{pacote/tabelas/selecao_1}" in text and "\\input{pacote/figuras_tex/selecao_1}" in text
    ftex = (tmp_path / "rel" / "pacote" / "figuras_tex" / "selecao_1.tex").read_text(encoding="utf-8")
    assert "\\fglargura" in ftex and "pacote/figuras/selecao__curva.png" in ftex
    assert (tmp_path / "rel" / "pacote" / "figuras" / "selecao__curva.png").is_file()

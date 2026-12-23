"""Relatório exportado: seções guardadas a cada execução, ordem do fluxo, CFD e compilação."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from iolayer import project_report
from iolayer.report_sections import (
    SPECS, cached_info, cache_root, cfd_section, collect, default_keys, load_cached, section_states, store_run,
)
from pipelines.aircraft import run_aircraft
from pipelines.context import build_context
from pipelines.selection import run_selection


@pytest.fixture
def context(config, tmp_path):
    config.runtime.outputs_dir = str(tmp_path / "outputs")
    return build_context(config, root=tmp_path)


@pytest.fixture
def plane():
    from aircraft.geometry import example_aircraft

    aircraft = example_aircraft(airfoil="NACA4412", tip_airfoil="NACA2412")
    for surface in aircraft.surfaces:
        if surface.kind != "wing":
            for section in surface.sections:
                section.airfoil = "NACA2412"
    return aircraft


def _polar_dir(root: Path) -> Path:
    d = root / "openfoam" / "EDVMOD3_Re300000"
    d.mkdir(parents=True)
    (d / "run_info.json").write_text(json.dumps({
        "name": "EDVMOD3", "case": {"reynolds": 3e5, "model": "kOmegaSSTLM", "turbulence_intensity": 0.001,
                                    "iterations": 6000, "average_window": 1000, "auto_stop": True},
        "mesh": {"growth_rate": 1.08, "y_plus": 1.0}}), encoding="utf-8")
    for a, cl in ((0.0, 0.5), (4.0, 0.95)):
        c = d / f"a{a:+06.2f}"
        c.mkdir()
        (c / "case_info.json").write_text(json.dumps({
            "alpha": a, "status": "convergido", "iterations": 2400,
            "steady": {"cl": cl, "cd": 0.012, "cm": -0.1, "cl_std": 1e-4}}), encoding="utf-8")
    return d


def test_specs_follow_report_flow():
    keys = [s.key for s in SPECS]
    assert keys.index("selecao") < keys.index("otimizacao") < keys.index("sensibilidade") < keys.index("cfd") \
        < keys.index("geometria") < keys.index("polar3d") < keys.index("helice") < keys.index("winglet") \
        < keys.index("estol") < keys.index("esteira") < keys.index("estatica") < keys.index("latero") \
        < keys.index("controle") < keys.index("dinamica") < keys.index("decolagem") < keys.index("desempenho")
    assert "flape" not in default_keys() and "charneira" not in default_keys()


def test_cfd_section_from_polar_folder(tmp_path):
    sec = cfd_section(_polar_dir(tmp_path))
    assert sec is not None and sec.key == "cfd"
    text = "".join(sec.blocks)
    assert "Coeficientes do RANS" in text and "completar" in text
    assert any("kOmegaSSTLM" in c for c in sec.conditions)


def test_runs_are_cached_and_exported(context, profiles_folder, plane, tmp_path):
    cfg = context.config
    cfg.performance.analysis3d.alpha_max = 10.0
    cfg.performance.analysis3d.alpha_step = 2.0
    cfg.performance.analysis3d.n_reynolds = 2
    app = SimpleNamespace(app_config=cfg)

    sel = run_selection(context, input_folder=profiles_folder, generate_plots=True)
    assert "selecao" in store_run(app, "selection_tab", sel)
    air = run_aircraft(context, aircraft=plane, profiles_folder=profiles_folder, compute_payload=False,
                       generate_plots=True, generate_report=False)
    saved = store_run(app, "aircraft_tab", air)
    assert {"geometria", "polar3d", "estatica"} <= set(saved)

    # Guardado em disco: uma "sessão nova" (sem resultados na memória) ainda exporta tudo.
    root = cache_root(cfg)
    assert set(cached_info(root)) >= {"selecao", "geometria", "polar3d"}
    polar = load_cached(root, "polar3d")
    assert polar.conditions and polar.figures and all(f.parent == root / "polar3d" for f in polar.figures)
    _polar_dir(Path(cfg.runtime.outputs_dir))
    fresh = SimpleNamespace(app_config=cfg)
    states = section_states(fresh)
    assert states["polar3d"].startswith("✓") and states["cfd"].startswith("✓")

    sections = collect(fresh, default_keys())
    keys = [s.key for s in sections]
    assert keys[:2] == ["metodo", "selecao"]
    assert keys.index("cfd") < keys.index("geometria") < keys.index("polar3d") < keys.index("estatica")

    out = tmp_path / "rel"
    main = project_report.write_project(sections, out, title="Relatório de aerodinâmica: teste")
    body = "".join(p.read_text(encoding="utf-8") for p in sorted((out / "secoes").glob("*.tex")))
    assert "Condições da análise" in body and "Resultado de" in body
    assert "figuras/polar3d__" in body
    for name in __import__("re").findall(r"figuras/([^}]+)\}", body):
        assert (out / "figuras" / name).is_file(), name
    if shutil.which("pdflatex") or shutil.which("latexmk"):
        pdf = project_report.compile_pdf(main)
        log = main.with_suffix(".log")
        assert pdf is not None, log.read_text(errors="ignore")[-3000:] if log.is_file() else "sem log"


def test_cfd_full_report_tables_compile(tmp_path):
    """Tabelas do relatório completo do CFD entram na seção e compilam (cabeçalhos com y⁺, φ, ½, %)."""
    import numpy as np

    from flow.cfd_report import write_latex_tables

    d = _polar_dir(tmp_path)
    rep = d / "relatorio"
    (rep / "figuras").mkdir(parents=True)
    tables = [
        ("Parâmetros da malha", "tab:cfd_malha", [{"Parâmetro": "y⁺ alvo", "Valor": 1.0},
                                                  {"Parâmetro": "Altura da 1ª célula [c]", "Valor": 2.1e-5}],
         ["Parâmetro", "Valor"]),
        ("Malhas do estudo de independência", "tab:cfd_gci_malhas",
         [{"malha": "fina", "células": 120000, "h = (A/N)½": 0.0029, "1ª célula [c]": 2e-5, "CL": 0.95,
           "CD": 0.012, "CM": -0.1}], ["malha", "células", "h = (A/N)½", "1ª célula [c]", "CL", "CD", "CM"]),
        ("Índice de convergência de malha (GCI)", "tab:cfd_gci",
         [{"grandeza": "CL", "φ1 (fina)": 0.95, "GCI fino [%]": 0.4, "p aparente": 1.9, "e_a21 [%]": 0.2}],
         ["grandeza", "φ1 (fina)", "p aparente", "e_a21 [%]", "GCI fino [%]"]),
        ("Coeficientes aerodinâmicos: RANS e XFOIL", "tab:cfd_polar",
         [{"α [°]": 4.0, "CL": 0.95, "CD": 0.012, "CM¼": -0.1, "ΔCL [%]": 1.2, "σ(CL)": np.nan}],
         ["α [°]", "CL", "CD", "CM¼", "ΔCL [%]", "σ(CL)"]),
    ]
    write_latex_tables(tables, rep / f"tabelas_cfd_{d.name}.tex")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(3, 2))
    fig.savefig(rep / "figuras" / "polar.png")
    plt.close(fig)
    sec = cfd_section(d)
    assert "tab:cfd_gci" in "".join(sec.blocks) and sec.figures
    main = project_report.write_project([sec], tmp_path / "rel", title="CFD")
    if shutil.which("pdflatex") or shutil.which("latexmk"):
        pdf = project_report.compile_pdf(main)
        log = main.with_suffix(".log")
        assert pdf is not None, log.read_text(errors="ignore")[-3000:] if log.is_file() else "sem log"

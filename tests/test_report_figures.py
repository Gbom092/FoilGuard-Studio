"""Figuras no padrão de relatório e relatório consolidado do projeto."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from core.config import AppConfig, FiguresConfig
from iolayer.project_report import (MathSection, collect, escape_math, method_section, render,
                                    write_project)
from plots.style import configure_figures, to_math


def test_notacao_matematica():
    assert to_math("CLmax") == r"$C_{L,\max}$"
    assert to_math("CL/CD") == "$C_L/C_D$"
    assert to_math("CDref [-]") == r"$C_{D,\mathrm{ref}}$ [-]"
    assert to_math("alpha [°]") == r"$\alpha$ [°]"
    assert to_math("já $C_L$") == "já $C_L$"           # não mexe no que já é matemática
    assert escape_math("CL × α 5%") == r"$C_L$ $\times$ $\alpha$ 5\%"


def test_padrao_de_relatorio_grava_pdf_e_restaura_a_figura(tmp_path):
    try:
        configure_figures(FiguresConfig(report_style=True, formats=["png", "pdf", "svg"]))
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(np.arange(5), np.arange(5), label="CL")
        ax.set_xlabel("alpha [°]")
        ax.legend()
        before = (fig.get_size_inches().tolist(), ax.xaxis.label.get_text(), ax.xaxis.label.get_fontsize())
        fig.savefig(tmp_path / "f.png")
        after = (fig.get_size_inches().tolist(), ax.xaxis.label.get_text(), ax.xaxis.label.get_fontsize())
        assert before == after
        assert {p.suffix for p in tmp_path.iterdir() if p.is_file()} == {".png", ".pdf", ".svg"}
        assert (tmp_path / "_interativo" / "f.fig.pickle").is_file()   # cópia viva para a aba
        from PIL import Image

        width_cm = Image.open(tmp_path / "f.png").size[0] / 300 * 2.54
        assert 12 < width_cm < 16.5            # 15 cm, menos o corte do bbox tight
        plt.close(fig)
    finally:
        configure_figures(FiguresConfig(report_style=False))


def test_desligado_nao_muda_nada(tmp_path):
    configure_figures(FiguresConfig(report_style=False))
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    fig.savefig(tmp_path / "g.png")
    plt.close(fig)
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["g.png"]


def test_relatorio_consolidado(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    png = tmp_path / "src" / "topsis_ranking.png"
    png.parent.mkdir()
    fig.savefig(png)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)
    sec = MathSection("selecao", "Seleção do perfil", "Texto com α.")
    sec.add_table([{"perfil": "A", "nota": 0.8}], "Ranking")
    sec.add_figure(png, "Curvas CL × α")
    text = render(sec)
    assert "na Tabela~\\ref{tab:selecao-ranking}" in text and "Figura~\\ref{fig:selecao-topsis-ranking}" in text
    main = write_project([method_section(AppConfig(), {"seleção": "NeuralFoil"}), sec], tmp_path / "rel", "Teste")
    body = main.read_text(encoding="utf-8")
    assert "\\listoffigures" in body and "\\input{secoes/02_selecao}" in body
    sel = (tmp_path / "rel" / "secoes" / "02_selecao.tex").read_text(encoding="utf-8")
    assert "figuras/selecao__topsis_ranking.pdf" in sel        # cópia vetorial preferida, prefixada pela seção
    assert "$C_L$ $\\times$ $\\alpha$" in sel
    assert (tmp_path / "rel" / "figuras" / "selecao__topsis_ranking.pdf").is_file()


def test_coleta_so_o_que_rodou(tmp_path):
    cfg = AppConfig()
    cfg.runtime.outputs_dir = str(tmp_path / "outputs")
    app = SimpleNamespace(app_config=cfg)
    keys = [s.key for s in collect(app)]
    assert keys == ["metodo"]

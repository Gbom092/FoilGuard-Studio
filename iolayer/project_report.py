r"""Relatório consolidado do projeto, na ordem do relatório técnico.

Junta os últimos resultados de cada etapa da sessão num documento LaTeX só:

metodologia, seleção, otimização, sensibilidade, CFD 2D, geometria, polar,
hélice, winglet, estol, downwash, estabilidade estática, ventos laterais,
controle, dinâmica, decolagem, cruzeiro e V-n (a ordem do fluxo do relatório
de aerodinâmica; catálogo em ``iolayer.report_sections``). Cada seção traz as
condições da análise e a data do resultado; os resultados ficam guardados em
disco a cada execução, então o relatório não depende da sessão.

Figuras e tabelas são numeradas pelo LaTeX (``\caption`` + ``\label``), com
lista de figuras e de tabelas no início, e cada seção cita as suas pelo número
(``Figura~\ref{…}``). Quando a figura tem cópia em PDF (padrão de relatório
ligado), a cópia vetorial é a usada. Os trechos de discussão ficam como
``[completar]``: o programa não inventa a análise de engenharia.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from iolayer import latex
from iolayer.latex import Section, escape


from iolayer.latex import escape_math  # noqa: E402,F401 - reexportado (usado por outros módulos)


class MathSection(Section):
    """Seção cujas legendas de figura levam notação matemática."""

    def add_figure(self, path: Path, caption: str) -> None:
        path = Path(path)
        if path.is_file():
            self.figures.append(path)
            label = f"{self.key}-{latex._label(path.stem)}"
            self.blocks.append(
                f"\\begin{{figure}}[htbp]\n  \\centering\n  \\includegraphics[width=\\linewidth]{{figuras/{path.name}}}\n"
                f"  \\caption{{{escape_math(caption)}}}\n  \\label{{fig:{label}}}\n\\end{{figure}}\n")

#: Legendas das figuras pelo nome do arquivo (sem extensão).
CAPTIONS: Dict[str, str] = {
    "polares_CL_alpha": "Curvas CL × α dos perfis analisados",
    "polares_CD_alpha": "Curvas CD × α dos perfis analisados",
    "polares_CM_alpha": "Curvas CM × α dos perfis analisados",
    "polares_CLCD_alpha": "Eficiência CL/CD × α dos perfis analisados",
    "polares_polar_arrasto": "Polares de arrasto CL × CD",
    "topsis_ranking": "Ranking TOPSIS dos perfis",
    "topsis_pesos": "Pesos dos critérios do TOPSIS",
    "topsis_contribuicao": "Contribuição de cada critério para a nota TOPSIS",
    "geometrias_vencedores": "Geometria dos perfis mais bem colocados",
    "influencia_pesos": "Influência dos pesos no ranking",
    "sensibilidade_pesos_frequencias": "Frequência de cada posição com pesos perturbados",
    "sensibilidade_pesos_dispersao": "Dispersão das notas com pesos perturbados",
    "ranking_incerteza": "Ranking com incerteza dos pesos e das métricas",
    "ganhos_otimizacao": "Ganhos percentuais da otimização por métrica",
    "flape_polares": "Polares do perfil com flape em cada deflexão",
    "flape_eficacia": "Eficácia do flape e momento de charneira 2D",
}

#: Quantas figuras cada etapa leva, no máximo (as primeiras da lista de prioridade).
MAX_FIGURES = 6

_PRIORITY = {
    "selecao": ["topsis_ranking", "polares_CL_alpha", "polares_polar_arrasto", "polares_CM_alpha",
                "geometrias_vencedores", "ranking_incerteza", "topsis_contribuicao", "sensibilidade_pesos_frequencias"],
    "otimizacao": ["ganhos_otimizacao"],
}


def caption_for(path: Path) -> str:
    stem = Path(path).stem
    if stem in CAPTIONS:
        return CAPTIONS[stem]
    if stem.endswith("_optimization"):
        return f"Geometria e polares, original e otimizado: {stem[:-13]}"
    return stem.replace("_", " ").strip().capitalize()


def _pick(paths: Iterable[Any], priority: List[str], limit: int = MAX_FIGURES) -> List[Path]:
    files = [Path(p) for p in paths if Path(p).suffix.lower() in (".png", ".pdf") and Path(p).is_file()]
    rank = {name: k for k, name in enumerate(priority)}
    files.sort(key=lambda p: rank.get(p.stem, len(rank)))
    seen, out = set(), []
    for p in files:
        if p.stem in seen:
            continue
        seen.add(p.stem)
        out.append(p)
    return out[:limit]


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------- #
# Seções das etapas 2D e da missão
# --------------------------------------------------------------------------- #
def method_section(config: Any, evaluators: Dict[str, str]) -> Section:
    s = MathSection("metodo", "Metodologia e parâmetros das análises",
                "As polares 2D vêm do XFOIL (método de painéis com camada-limite acoplada, transição pelo "
                "critério eⁿ) ou, onde indicado, do NeuralFoil (rede neural treinada sobre resultados do XFOIL). "
                "A aeronave completa usa o método de vórtices (VLM) com as polares viscosas faixa a faixa.")
    data = {"Reynolds de projeto": config.xfoil.reynolds, "Ncrit": config.xfoil.ncrit,
            "Painéis do XFOIL": config.xfoil.panels, "α inicial [°]": config.analysis.alpha_min,
            "α final [°]": config.analysis.alpha_max, "Passo de α [°]": config.analysis.alpha_step,
            "Faixa de referência [°]": f"{config.analysis.alpha_ref_min:g} a {config.analysis.alpha_ref_max:g}"}
    for stage, ev in evaluators.items():
        data[f"Avaliador: {stage}"] = ev
    s.add_kv(data, "Parâmetros comuns das análises 2D")
    return s


def selection_section(result: Any) -> Optional[Section]:
    topsis = getattr(result, "topsis", None)
    if topsis is None:
        return None
    s = MathSection("selecao", "Seleção do perfil",
                "Os perfis candidatos foram comparados pelo método TOPSIS, que ordena as alternativas pela "
                "proximidade relativa à solução ideal nos critérios ponderados.")
    metrics = getattr(result, "metrics", {}) or {}
    rows = []
    for k, r in enumerate(topsis.ranking()[:12], start=1):
        name = str(r["profile"])
        m = metrics.get(name, {})
        rows.append({"posição": k, "perfil": name, "nota TOPSIS": _f(r["topsis_score"]),
                     "CLmax": _f(m.get("CLmax")), "α estol [°]": _f(m.get("alpha_stall")),
                     "CL/CD ref": _f(m.get("CL_CDref")), "CM ref": _f(m.get("CMref"))})
    s.add_table(rows, "Ranking TOPSIS dos perfis candidatos")
    weights = getattr(topsis, "weights", None)
    criteria = list(getattr(topsis, "criteria", []) or [])
    if weights is not None and criteria:
        from xfoil.polar import METRIC_DESCRIPTIONS

        s.add_table([{"critério": str(c), "descrição": METRIC_DESCRIPTIONS.get(str(c), ""), "peso": _f(w)}
                     for c, w in zip(criteria, list(weights))], "Pesos dos critérios")
    unc = getattr(result, "uncertainty", None)
    if unc is not None and hasattr(unc, "rows"):
        s.add_table(unc.rows()[:8], "Ranking com incerteza dos pesos e das métricas")
    for p in _pick((getattr(result, "outputs", {}) or {}).get("plots", []), _PRIORITY["selecao"]):
        s.add_figure(p, caption_for(p))
    return s


def optimization_section(outcome: Any) -> Optional[Section]:
    items = list(getattr(outcome, "results", []) or [])
    if not items:
        return None
    s = MathSection("otimizacao", "Otimização do perfil",
                "Cada perfil de partida foi otimizado individualmente; os perfis otimizados foram depois "
                "comparados entre si por um TOPSIS final.")
    topsis = getattr(outcome, "topsis", None)
    if topsis is not None:
        s.add_table([{"posição": k, "perfil": str(r["profile"]), "nota": _f(r["topsis_score"])}
                     for k, r in enumerate(topsis.ranking(), start=1)], "Ranking final dos perfis otimizados")
    keys = ("CLmax", "CLref", "CDref", "CMref", "alpha_stall", "CL_CDref")
    s.add_table([{"perfil": r.profile, "melhorou": bool(getattr(r, "succeeded", False)),
                  **{f"{m} [%]": _f((getattr(r, "gains", {}) or {}).get(m)) for m in keys}} for r in items],
                "Ganhos percentuais da otimização (positivo = melhora)")
    plots = (getattr(outcome, "outputs", {}) or {}).get("plots", [])
    folder = None
    for p in plots:
        folder = Path(p).parent
        break
    extra = sorted(folder.glob("*_optimization.png")) if folder is not None and folder.is_dir() else []
    for p in _pick(list(plots) + extra, _PRIORITY["otimizacao"]):
        s.add_figure(p, caption_for(p))
    return s


def flap_section(tool: Any) -> Optional[Section]:
    study = getattr(tool, "result", None)
    if study is None or not hasattr(study, "summary"):
        return None
    s = MathSection("flape", "Flape",
                "Polares do perfil com o trecho atrás da charneira girado, eficácia τ = −dα_L0/dδ comparada à "
                "teoria de perfil fino e momento de charneira 2D integrado da distribuição de pressão.")
    s.add_kv(study.summary(), "Resultados do estudo de flape")
    for p in _pick(getattr(tool, "figures", []) or [], ["flape_polares", "flape_eficacia"]):
        s.add_figure(p, caption_for(p))
    return s


def sensitivity_section(outcome: Any) -> Optional[Section]:
    ranking = list(getattr(outcome, "robust_ranking", []) or [])
    if not ranking and not getattr(outcome, "results", None):
        return None
    s = MathSection("sensibilidade", "Sensibilidade construtiva",
                "Efeito dos defeitos de fabricação (rugosidade, ondulação entre nervuras, bordo de ataque, "
                "bordo de fuga, espessura, arqueamento e degraus) nas métricas aerodinâmicas de cada perfil.")
    if ranking:
        cols = [c for c in ranking[0].keys()][:7]
        s.add_table(ranking[:10], "Ranking de robustez construtiva", columns=cols)
    for p in _pick((getattr(outcome, "outputs", {}) or {}).get("plots", []), [], limit=4):
        s.add_figure(p, caption_for(p))
    return s


def mission_section(outcome: Any) -> Optional[Section]:
    rows = list(getattr(outcome, "results", []) or [])
    if not rows:
        return None
    s = MathSection("missao", "Missão: carga útil",
                "Carga útil máxima de cada perfil pela simulação de decolagem e subida com a pista, a atmosfera "
                "e a propulsão do projeto.")
    s.add_table([{"perfil": r.profile, "carga útil [kg]": _f(r.payload_kg), "massa total [kg]": _f(r.total_mass_kg),
                  "V estol [m/s]": _f(r.stall_speed_ms), "pista sobrando [m]": _f(r.margin_m),
                  "limitante": str(r.limiting)} for r in rows[:12]], "Carga útil por perfil")
    for p in _pick((getattr(outcome, "outputs", {}) or {}).get("plots", []), [], limit=4):
        s.add_figure(p, caption_for(p))
    return s


# --------------------------------------------------------------------------- #
# Documento
# --------------------------------------------------------------------------- #
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\IfFileExists{brazilian.ldf}{\usepackage[brazilian]{babel}}{\usepackage[english]{babel}%
  \addto\captionsenglish{\renewcommand{\figurename}{Figura}\renewcommand{\tablename}{Tabela}%
  \renewcommand{\contentsname}{Sumário}\renewcommand{\listfigurename}{Lista de figuras}%
  \renewcommand{\listtablename}{Lista de tabelas}}}
\usepackage{graphicx,booktabs,amsmath,float}
\usepackage[margin=2.5cm]{geometry}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\begin{document}
"""


def _prefer_vector(section: Section) -> None:
    """Troca cada figura PNG pela cópia PDF ao lado, quando existe."""
    new_blocks, new_figs = [], []
    swap = {}
    for f in section.figures:
        pdf = f.with_suffix(".pdf")
        if f.suffix.lower() == ".png" and pdf.is_file():
            swap[f.name] = pdf.name
            new_figs.append(pdf)
        else:
            new_figs.append(f)
    for block in section.blocks:
        for old, new in swap.items():
            block = block.replace(f"figuras/{old}}}", f"figuras/{new}}}")
        new_blocks.append(block)
    section.blocks, section.figures = new_blocks, new_figs


def _cross_refs(section: Section) -> str:
    import re

    tabs = re.findall(r"\\label\{(tab:[^}]+)\}", "".join(section.blocks))
    figs = re.findall(r"\\label\{(fig:[^}]+)\}", "".join(section.blocks))
    def join(refs):
        items = [f"\\ref{{{r}}}" for r in refs]
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]

    parts = []
    if tabs:
        parts.append(("a Tabela~" if len(tabs) == 1 else "as Tabelas~") + join(tabs))
    if figs:
        parts.append(("a Figura~" if len(figs) == 1 else "as Figuras~") + join(figs))
    return ("Os resultados desta etapa estão n" + " e n".join(parts) + ".\n") if parts else ""


def _conditions(section: Section) -> str:
    import time

    items = list(getattr(section, "conditions", []) or [])
    when = getattr(section, "when", 0.0) or 0.0
    if not items and not when:
        return ""
    out = "\\paragraph{Condições da análise.}"
    if when:
        out += " Resultado de " + time.strftime("%d/%m/%Y %H:%M", time.localtime(when)) + "."
    out += "\n"
    if items:
        out += "\\begin{itemize}\n" + "\n".join(f"  \\item {escape_math(i)}" for i in items) + "\n\\end{itemize}\n"
    return out + "\n"


def render(section: Section) -> str:
    head = f"\\section{{{escape(section.title)}}}\n\\label{{sec:{section.key}}}\n"
    intro = escape(section.intro) + "\n\n" if section.intro else ""
    return (head + intro + _conditions(section) + _cross_refs(section)
            + "\n[completar: discussão dos resultados para o projeto]\n\n" + "\n".join(section.blocks))


def write_project(sections: List[Section], out_dir: Path, title: str, author: str = "[completar]") -> Path:
    """Grava ``relatorio_projeto.tex``, ``secoes/`` e ``figuras/``; devolve o ``.tex`` principal."""
    out = Path(out_dir)
    (out / "secoes").mkdir(parents=True, exist_ok=True)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    from iolayer.report_sections import prefix_figures

    inputs = []
    for k, sec in enumerate(sections, start=1):
        _prefer_vector(sec)
        prefix_figures(sec)
        for f in sec.figures:
            target = out / "figuras" / f"{sec.key}__{f.name}"
            if f.resolve() != target.resolve():
                shutil.copy2(f, target)
        name = f"{k:02d}_{sec.key}"
        (out / "secoes" / f"{name}.tex").write_text(render(sec), encoding="utf-8")
        inputs.append(f"\\input{{secoes/{name}}}")
    main = out / "relatorio_projeto.tex"
    main.write_text(
        PREAMBLE + f"\\title{{{escape(title)}}}\n\\author{{{escape(author)}}}\n\\date{{\\today}}\n\\maketitle\n"
        "\\tableofcontents\n\\listoffigures\n\\listoftables\n\\clearpage\n\n" + "\n".join(inputs)
        + "\n\\end{document}\n", encoding="utf-8")
    return main


def write_package(sections: List[Section], out_dir: Path) -> Path:
    """Figuras e tabelas soltas para colar no template do relatório da equipe.

    Em ``pacote/``: cada tabela num ``tabelas/<etapa>_<n>.tex`` e cada figura
    num ``figuras_tex/<etapa>_<n>.tex`` (ambiente completo, com legenda e
    rótulo), as figuras em ``figuras/`` e um ``indice.tex`` com os
    ``\\input`` na ordem do fluxo. A largura das figuras é a macro
    ``\\fglargura`` (padrão ``\\linewidth``), para ajustar num lugar só.
    Chame depois de :func:`write_project`, que já trocou as figuras pelos PDF
    e prefixou os nomes.
    """
    import re

    root = Path(out_dir) / "pacote"
    for sub in ("tabelas", "figuras_tex", "figuras"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    index = ["% Gerado pelo FoilGuard Studio: figuras e tabelas soltas.",
             "% Use \\input{pacote/indice} ou cada arquivo separado.",
             "\\providecommand{\\fglargura}{\\linewidth}", ""]
    for sec in sections:
        for f in sec.figures:
            target = root / "figuras" / f"{sec.key}__{f.name}" if not f.name.startswith(f"{sec.key}__") else \
                root / "figuras" / f.name
            if f.is_file() and f.resolve() != target.resolve():
                shutil.copy2(f, target)
        text = "\n".join(sec.blocks)
        tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S)
        figs = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", text, flags=re.S)
        if not tables and not figs:
            continue
        index.append(f"% --- {sec.title}")
        for k, t in enumerate(tables, start=1):
            name = f"{sec.key}_{k}"
            (root / "tabelas" / f"{name}.tex").write_text(t + "\n", encoding="utf-8")
            index.append(f"\\input{{pacote/tabelas/{name}}}")
        for k, fblock in enumerate(figs, start=1):
            name = f"{sec.key}_{k}"
            fblock = re.sub(r"width=\\(line|text)width", r"width=\\fglargura", fblock)
            fblock = fblock.replace("{figuras/", "{pacote/figuras/")
            if f"{{pacote/figuras/{sec.key}__" not in fblock:
                fblock = re.sub(r"\{pacote/figuras/(?!" + re.escape(sec.key) + r"__)", "{pacote/figuras/"
                                + sec.key + "__", fblock)
            (root / "figuras_tex" / f"{name}.tex").write_text(fblock + "\n", encoding="utf-8")
            index.append(f"\\input{{pacote/figuras_tex/{name}}}")
        index.append("")
    out = root / "indice.tex"
    out.write_text("\n".join(index) + "\n", encoding="utf-8")
    return out


def collect(app: Any, keys: Optional[List[str]] = None) -> List[Section]:
    """Seções na ordem do fluxo do relatório de aerodinâmica (ver ``iolayer.report_sections``)."""
    from iolayer.report_sections import collect as collect_sections

    return collect_sections(app, keys)


def compile_pdf(main: Path, timeout: float = 240.0) -> Optional[Path]:
    """Compila com ``latexmk`` ou ``pdflatex`` (2 passadas, para sumário e listas), se instalados."""
    import subprocess

    main = Path(main)
    if shutil.which("latexmk"):
        cmds = [["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", main.name]]
    elif shutil.which("pdflatex"):
        cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", main.name]
        cmds = [cmd, cmd]
    else:
        return None
    for cmd in cmds:
        try:
            subprocess.run(cmd, cwd=main.parent, capture_output=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
    pdf = main.with_suffix(".pdf")
    return pdf if pdf.is_file() else None

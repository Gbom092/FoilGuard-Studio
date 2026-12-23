r"""Exportação para LaTeX: tabelas (booktabs) e figuras prontas para o relatório.

Cada seção vira um arquivo ``.tex`` independente, que pode ser incluído com
``\input`` no relatório da equipe; ``relatorio.tex`` junta todas num documento
que compila sozinho (pdflatex), útil para conferir. As figuras são copiadas
para ``figuras/`` ao lado. Números saem com vírgula decimal, e os textos que
dependem do projeto ficam como ``[completar]`` em vez de inventados.
"""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence

_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_SYMBOLS = {"α": r"$\alpha$", "β": r"$\beta$", "ε": r"$\varepsilon$", "θ̈": r"$\ddot\theta$", "θ": r"$\theta$",
            "ζ": r"$\zeta$", "ωn": r"$\omega_n$", "ω": r"$\omega$", "Δ": r"$\Delta$", "δ": r"$\delta$",
            "η": r"$\eta$", "μ": r"$\mu$", "ρ": r"$\rho$", "τ": r"$\tau$", "Λ": r"$\Lambda$", "°": r"\textdegree{}",
            "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}", "≤": r"$\leq$", "≥": r"$\geq$",
            "×": r"$\times$", "·": r"$\cdot$", "→": r"$\rightarrow$", "−": "-", "—": "-", "–": "-", "⟂": r"$\perp$",
            "≈": r"$\approx$", "★": r"$\star$", "π": r"$\pi$",
            "ⁿ": r"\textsuperscript{n}", "ᵢ": r"$_i$", "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$", "⁺": r"$^+$",
            "±": r"$\pm$", "∞": r"$\infty$", "∂": r"$\partial$", "σ": r"$\sigma$", "γ": r"$\gamma$",
            "φ": r"$\phi$", "ψ": r"$\psi$", "ν": r"$\nu$", "Γ": r"$\Gamma$", "▸": "", "✓": "", "⚠": ""}


def escape(text: Any) -> str:
    s = str(text)
    out = []
    for ch in s:
        out.append(_SPECIAL.get(ch, ch))
    s = "".join(out)
    for k, v in _SYMBOLS.items():
        s = s.replace(k, v)
    return s


def number(value: Any, digits: int = 4) -> str:
    """Número com vírgula decimal; textos passam escapados."""
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value}"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return escape(value)
    if not math.isfinite(v):
        return "--"
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 10 ** -(digits - 1)):
        text = f"{v:.{max(digits - 1, 1)}e}"
        mant, exp = text.split("e")
        return f"${mant.replace('.', '{,}')}\\times10^{{{int(exp)}}}$"
    text = f"{v:.{digits}g}" if abs(v) >= 1 else f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return text.replace(".", "{,}") if text else "0"


def _label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def key_value_table(data: Mapping[str, Any], caption: str, label: str) -> str:
    rows = "\n".join(f"    {escape(k)} & {number(v)} \\\\" for k, v in data.items())
    return (f"\\begin{{table}}[htbp]\n  \\centering\n  \\caption{{{escape(caption)}}}\n"
            f"  \\label{{tab:{label}}}\n  \\begin{{tabular}}{{lr}}\n    \\toprule\n"
            f"    Grandeza & Valor \\\\\n    \\midrule\n{rows}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")


def table(rows: Sequence[Mapping[str, Any]], caption: str, label: str, columns: Optional[Sequence[str]] = None,
          headers: Optional[Mapping[str, str]] = None, max_rows: int = 40) -> str:
    if not rows:
        return ""
    cols = list(columns or rows[0].keys())
    heads = " & ".join(escape((headers or {}).get(c, c.replace("_", " "))) for c in cols)
    body = "\n".join("    " + " & ".join(number(r.get(c, "")) for c in cols) + r" \\" for r in rows[:max_rows])
    align = "l" + "r" * (len(cols) - 1)
    return (f"\\begin{{table}}[htbp]\n  \\centering\n  \\caption{{{escape(caption)}}}\n  \\label{{tab:{label}}}\n"
            f"  \\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%\n"
            f"  \\begin{{tabular}}{{{align}}}\n    \\toprule\n    {heads} \\\\\n    \\midrule\n{body}\n"
            f"    \\bottomrule\n  \\end{{tabular}}}}\n\\end{{table}}\n")


def escape_math(text: Any) -> str:
    """Escapa para LaTeX com CL, CD, CM, α… em modo matemático (``CL × α`` → ``$C_L$ × $\\alpha$``)."""
    try:
        from plots.style import to_math
    except Exception:  # noqa: BLE001 - sem matplotlib: texto simples
        return escape(text)
    pieces = to_math(str(text)).split("$")
    return "".join(f"${p}$" if k % 2 else escape(p) for k, p in enumerate(pieces))


def figure(path: Path, caption: str, label: str, width: str = r"\linewidth") -> str:
    return (f"\\begin{{figure}}[htbp]\n  \\centering\n  \\includegraphics[width={width}]{{figuras/{path.name}}}\n"
            f"  \\caption{{{escape_math(caption)}}}\n  \\label{{fig:{label}}}\n\\end{{figure}}\n")


@dataclass
class Section:
    """Uma seção do relatório: título, texto, tabelas e figuras."""

    key: str
    title: str
    intro: str = ""
    blocks: List[str] = field(default_factory=list)
    figures: List[Path] = field(default_factory=list)

    def add_kv(self, data: Mapping[str, Any], caption: str) -> None:
        self.blocks.append(key_value_table(data, caption, f"{self.key}-{_label(caption)}"))

    def add_table(self, rows, caption: str, **kw) -> None:
        text = table(rows, caption, f"{self.key}-{_label(caption)}", **kw)
        if text:
            self.blocks.append(text)

    def add_figure(self, path: Path, caption: str) -> None:
        path = Path(path)
        if path.is_file():
            self.figures.append(path)
            self.blocks.append(figure(path, caption, f"{self.key}-{_label(path.stem)}"))

    def render(self) -> str:
        parts = [f"\\section{{{escape(self.title)}}}\n\\label{{sec:{self.key}}}\n"]
        if self.intro:
            parts.append(escape(self.intro) + "\n")
        parts.append("[completar: discussão dos resultados para o projeto]\n")
        parts += self.blocks
        return "\n".join(parts)


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[brazilian]{babel}
\usepackage{graphicx,booktabs,amsmath,float}
\usepackage[margin=2.5cm]{geometry}
\begin{document}
"""


def write_sections(sections: Iterable[Section], out_dir: Path, title: str = "Relatório de aerodinâmica") -> Path:
    """Grava cada seção em ``secoes/``, copia as figuras e cria ``relatorio.tex``."""
    out = Path(out_dir)
    (out / "secoes").mkdir(parents=True, exist_ok=True)
    (out / "figuras").mkdir(parents=True, exist_ok=True)
    inputs = []
    for sec in sections:
        for f in sec.figures:
            target = out / "figuras" / f.name
            if f.resolve() != target.resolve():
                shutil.copy2(f, target)
        (out / "secoes" / f"{sec.key}.tex").write_text(sec.render(), encoding="utf-8")
        inputs.append(f"\\input{{secoes/{sec.key}}}")
    main = out / "relatorio.tex"
    main.write_text(PREAMBLE + f"\\title{{{escape(title)}}}\n\\date{{}}\n\\maketitle\n\n" + "\n".join(inputs)
                    + "\n\\end{document}\n", encoding="utf-8")
    return main


# --------------------------------------------------------------------------- #
# Seções por tipo de resultado
# --------------------------------------------------------------------------- #


def aircraft_sections(result) -> List[Section]:
    """Polar 3D, estabilidade estática e esteira da análise completa."""
    out = []
    polar = getattr(result, "polar", None)
    if polar is None:
        return out
    sec = Section("polar3d", "Polar da aeronave e estabilidade estática",
                  "Polar da aeronave completa pelo método de vórtices (VLM) com as polares viscosas do XFOIL faixa "
                  "a faixa.")
    sec.add_kv(polar.summary(), "Resumo da polar da aeronave")
    rows = [{"alpha": p.alpha, "CL": p.cl, "CD": p.cd, "Cm": p.cm, "CL/CD": p.cl / p.cd if p.cd else float("nan")}
            for p in polar.points]
    sec.add_table(rows, "Polar da aeronave", headers={"alpha": "α [°]"})
    for path in result.outputs.get("plots", []) if getattr(result, "outputs", None) else []:
        if Path(path).suffix.lower() == ".png":
            sec.add_figure(Path(path), Path(path).stem.replace("_", " "))
    out.append(sec)
    lat = getattr(result, "lateral", None)
    if lat is not None:
        s2 = Section("latero", "Estabilidade látero-direcional estática")
        s2.add_kv(lat.summary(), "Derivadas látero-direcionais")
        out.append(s2)
    return out


def stall_section(res, figure_dir: Optional[Path] = None) -> Section:
    sec = Section("estol", "Progressão do estol pelo método da seção crítica",
                  "O início do estol é o ângulo em que o cl local da primeira faixa alcança o clmax da seção no "
                  "Reynolds local; a progressão usa o acoplamento não linear.")
    sec.add_kv(res.summary(), "Resultados do método da seção crítica")
    sec.add_table([s.to_row() for s in res.stall_order()[:12]], "Ordem do estol nas primeiras faixas",
                  columns=["y_rel", "corda_m", "Re", "clmax", "alpha_estol_linear_deg", "alpha_estol_nao_linear_deg"])
    if figure_dir:
        for name in ("estol_secao_critica", "estol_ordem", "estol_planta", "estol_sustentacao", "estol_washout"):
            sec.add_figure(Path(figure_dir) / f"{name}.png", name.replace("_", " "))
    return sec


def tail_wake_section(res, figure_dir: Optional[Path] = None) -> Section:
    sec = Section("esteira", "Interferência da esteira da asa no profundor")
    sec.add_kv(res.summary(), "Downwash e eficiência do profundor")
    if figure_dir:
        for name in ("esteira_downwash", "esteira_posicao", "esteira_vista", "esteira_estudo_posicao"):
            sec.add_figure(Path(figure_dir) / f"{name}.png", name.replace("_", " "))
    return sec


def winglet_section(study, figure_dir: Optional[Path] = None) -> Section:
    sec = Section("winglet", "Winglet e endplate")
    sec.add_kv(study.summary(), "Resultado da otimização de winglet")
    b = study.baseline
    sec.add_table([m.to_row(b) for m in study.ranking(8)], "Melhores formatos",
                  columns=["tipo", "configuracao", "altura_m", "dCDi_%", "dCD_%", "dCL/CD_%", "Cn_beta"])
    if figure_dir:
        for name in ("winglet_formato", "winglet_alpha", "winglet_beta", "winglet_nuvem"):
            sec.add_figure(Path(figure_dir) / f"{name}.png", name.replace("_", " "))
    return sec


def flight_sections(res) -> List[Section]:
    """Peso e balanceamento, desempenho, V-n, dinâmica e controle."""
    out = []
    if res.weight_balance is not None:
        wb = res.weight_balance
        s = Section("peso", "Peso e balanceamento")
        s.add_kv(wb.summary(), "Peso e balanceamento")
        s.add_table([l.to_row() for l in wb.lines], "Planilha de massas")
        s.add_table([c.to_row() for c in wb.cases], "Condições de carregamento")
        s.add_figure(res.figure_dir / "peso_balanceamento.png", "Passeio do CG")
        out.append(s)
    if res.performance is not None:
        p = res.performance
        s = Section("desempenho", "Desempenho em voo",
                    "Curvas de voo nivelado a partir da polar 3D e do modelo de propulsão.")
        s.add_kv(p.summary(), "Desempenho em voo")
        s.add_figure(res.figure_dir / "desempenho_empuxo_potencia.png", "Empuxo e potência")
        s.add_figure(res.figure_dir / "desempenho_subida_teto_curva.png", "Subida, teto e curva")
        out.append(s)
        if p.vn is not None:
            s = Section("vn", "Diagrama V-n", "Envelope de manobra e de rajada (FAR 23, rajadas de Pratt).")
            s.add_table(p.vn.corner_rows(), "Pontos do diagrama V-n", headers={"V_ms": "V [m/s]"})
            s.add_figure(res.figure_dir / "diagrama_vn.png", "Diagrama V-n")
            out.append(s)
    if res.dynamics is not None:
        d = res.dynamics
        s = Section("dinamica", "Estabilidade dinâmica",
                    "Modos das equações linearizadas em eixos de estabilidade; critérios de referência da "
                    "MIL-F-8785C, classe I, nível 1.")
        s.add_table(d.derivative_rows(), "Derivadas de estabilidade")
        s.add_table([m.to_row() for m in d.modes], "Modos dinâmicos",
                    columns=["modo", "wn_rad_s", "zeta", "periodo_s", "tau_s", "t_dobro_s", "atende"])
        s.add_figure(res.figure_dir / "dinamica_modos.png", "Autovalores e respostas")
        out.append(s)
    if res.control is not None:
        c = res.control
        s = Section("controle", "Autoridade de controle")
        s.add_kv(c.summary(), "Autoridade de controle")
        if c.roll_rows:
            s.add_table(c.roll_rows, "Rolamento")
        s.add_figure(res.figure_dir / "controle_rotacao_trimagem.png", "Rotação e trimagem")
        out.append(s)
    return out


def drag_polar_section(extra) -> Section:
    """Polar de arrasto e arrasto parasita por componente."""
    r = extra.result
    s = Section("polar-arrasto", "Polar de arrasto",
                "Arrasto induzido pelo VLM, de perfil pelas polares do XFOIL em cada faixa e parasita por "
                "componente (Raymer para corpos alinhados, Hoerner para corpos rombudos). Ajuste "
                "$C_D = C_{D0} + k C_L^2$ nos pontos antes do estol.")
    s.add_kv(r.summary(), "Polar de arrasto")
    if r.buildup is not None:
        s.add_table(r.buildup.rows(), "Arrasto parasita por componente",
                    columns=["componente", "tipo", "CD·A [cm²]", "CD0 (ref. S)"])
    for p in extra.figures:
        s.add_figure(p, {"polar_arrasto": "Polar de arrasto e eficiência",
                         "composicao_arrasto": "Composição do arrasto",
                         "arrasto_velocidade": "Arrasto e potência em voo nivelado"}.get(Path(p).stem, Path(p).stem))
    return s


def slipstream_section(extra) -> Section:
    """Aeronave com e sem a esteira da hélice."""
    r = extra.result
    s = Section("helice", "Efeito da esteira da hélice",
                "Disco atuador pela teoria da quantidade de movimento, com contração da esteira e rotação; a "
                "velocidade da esteira entra no VLM nos pontos de controle e nos vórtices ligados.")
    s.add_kv(r.summary(), "Esteira da hélice")
    for p in extra.figures:
        s.add_figure(p, {"helice_polar": "CL, CD e CM com e sem a esteira",
                         "helice_carga": "Carga na envergadura e esteira em planta"}.get(Path(p).stem, Path(p).stem))
    return s


def hinge_section(extra) -> Section:
    """Momento de charneira e torque de servo."""
    r = extra.result
    s = Section("charneira", "Momento de charneira e servos",
                "Momento da carga dos painéis do VLM atrás da linha de articulação; "
                "$C_h = H/(q S_c \\bar c_c)$. Torque do servo com o fator de segurança e a razão de braços.")
    s.add_kv(r.summary(), "Charneira")
    s.add_table([c.to_row() for c in r.controls], "Comandos")
    for p in extra.figures:
        s.add_figure(p, "Momento de charneira contra α e δ")
    return s

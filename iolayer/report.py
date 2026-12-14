"""Geração do relatório consolidado em HTML (e em PDF).

O formato HTML foi preferido ao PDF por três razões práticas: não exige
dependência externa de renderização (LaTeX, wkhtmltopdf), permite tabelas
largas com rolagem — as matrizes de auditoria do TOPSIS têm muitas colunas — e
pode ser convertido em PDF pelo próprio navegador ("Imprimir → Salvar como
PDF") quando o usuário precisar de um documento fechado para o relatório de
projeto.

Todas as imagens são incorporadas em base64, de modo que o arquivo ``.html``
seja **autocontido**: pode ser enviado por e-mail ou anexado ao relatório da
equipe sem carregar uma pasta de figuras junto.

O mesmo conteúdo pode ser gravado em PDF (:meth:`ReportBuilder.save_pdf`), com
o ReportLab. Cada bloco é guardado também numa forma neutra, e o PDF é montado
a partir dela: tabelas largas são divididas em partes, figuras ocupam a largura
da página e os blocos recolhíveis viram seções normais.
"""

from __future__ import annotations

import base64
import html
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from core.config import AppConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

_CSS = """
:root { --fg:#1a1a1a; --muted:#666; --line:#e0e0e0; --accent:#0072B2; --bg:#fff; }
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: var(--fg); background: var(--bg); margin: 0; padding: 0 0 4rem;
       line-height: 1.55; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 0 1.5rem; }
header { border-bottom: 3px solid var(--accent); padding: 2rem 0 1.2rem; margin-bottom: 2rem; }
h1 { font-size: 1.7rem; margin: 0 0 .3rem; }
h2 { font-size: 1.25rem; margin: 2.4rem 0 .8rem; padding-bottom: .35rem;
     border-bottom: 1px solid var(--line); }
h3 { font-size: 1.02rem; margin: 1.6rem 0 .5rem; color: #333; }
.sub { color: var(--muted); font-size: .9rem; }
table { border-collapse: collapse; width: 100%; font-size: .84rem; margin: .6rem 0 1.2rem; }
th, td { border: 1px solid var(--line); padding: .35rem .55rem; text-align: right;
         white-space: nowrap; }
th { background: #f5f7f9; font-weight: 600; text-align: center; position: sticky; top: 0; }
td:first-child, th:first-child { text-align: left; }
tbody tr:nth-child(even) { background: #fafbfc; }
tbody tr.top1 { background: #e8f4fb; font-weight: 600; }
tbody tr.infeasible { color: #999; font-style: italic; }
.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 4px;
          max-height: 30rem; overflow-y: auto; }
.scroll table { margin: 0; border: 0; }
figure { margin: 1.2rem 0; }
figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 4px; }
figcaption { color: var(--muted); font-size: .82rem; margin-top: .35rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.card { border: 1px solid var(--line); border-radius: 6px; padding: .9rem 1.1rem; }
.card .label { color: var(--muted); font-size: .78rem; text-transform: uppercase;
               letter-spacing: .04em; }
.card .value { font-size: 1.35rem; font-weight: 600; margin-top: .2rem; }
details { border: 1px solid var(--line); border-radius: 4px; padding: .6rem .9rem;
          margin: .8rem 0; }
summary { cursor: pointer; font-weight: 600; }
.note { background: #fff8e6; border-left: 3px solid #E69F00; padding: .7rem 1rem;
        margin: 1rem 0; font-size: .88rem; }
.fail { background: #fdecea; border-left: 3px solid #D55E00; padding: .7rem 1rem;
        margin: 1rem 0; font-size: .88rem; }
code { background: #f2f4f6; padding: .1rem .3rem; border-radius: 3px; font-size: .86em; }
footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line);
         color: var(--muted); font-size: .82rem; }
"""


_DEFAULT_FOOTER = """Relatório gerado automaticamente pelo <strong>aero_profile_tool</strong>.
As análises aerodinâmicas foram obtidas com o XFOIL (método de painéis com
camada limite integral, escoamento 2D); os resultados são comparativos entre
perfis e não substituem ensaio em túnel de vento ou análise 3D da asa."""


class ReportBuilder:
    """Constrói um relatório HTML autocontido, seção por seção.

    Args:
        title: Título do relatório.
        subtitle: Linha de subtítulo.
    """

    def __init__(self, title: str, subtitle: str = "", footer: Optional[str] = None) -> None:
        self.title = title
        self.subtitle = subtitle
        #: Rodapé do HTML (``None`` = o texto padrão, sobre o XFOIL).
        self.footer = footer
        self._parts: List[str] = []
        #: Os mesmos blocos numa forma neutra, para o PDF.
        self._blocks: List[tuple] = []

    # -- blocos ------------------------------------------------------------- #
    def heading(self, text: str, level: int = 2) -> "ReportBuilder":
        """Adiciona um título de seção."""
        self._parts.append(f"<h{level}>{html.escape(text)}</h{level}>")
        self._blocks.append(("heading", text, level))
        return self

    def paragraph(self, text: str) -> "ReportBuilder":
        """Adiciona um parágrafo (aceita HTML já escapado no chamador)."""
        self._parts.append(f"<p>{text}</p>")
        self._blocks.append(("paragraph", text))
        return self

    def note(self, text: str, kind: str = "note") -> "ReportBuilder":
        """Adiciona uma caixa de aviso (``note``) ou de falha (``fail``)."""
        self._parts.append(f'<div class="{kind}">{text}</div>')
        self._blocks.append(("note", text, kind))
        return self

    def cards(self, items: Mapping[str, Any]) -> "ReportBuilder":
        """Adiciona um painel de indicadores."""
        cells = "".join(
            f'<div class="card"><div class="label">{html.escape(str(k))}</div>'
            f'<div class="value">{_fmt(v)}</div></div>'
            for k, v in items.items()
        )
        self._parts.append(f'<div class="grid">{cells}</div>')
        self._blocks.append(("cards", dict(items)))
        return self

    def table(
        self,
        rows: Sequence[Mapping[str, Any]],
        columns: Optional[Sequence[str]] = None,
        highlight_first: bool = False,
        max_rows: int = 400,
    ) -> "ReportBuilder":
        """Adiciona uma tabela.

        Args:
            rows: Registros.
            columns: Colunas e sua ordem; padrão = chaves do primeiro registro.
            highlight_first: Destaca a primeira linha (líder do ranking).
            max_rows: Corte de segurança para relatórios muito grandes.

        Returns:
            ``self``, para encadeamento.
        """
        if not rows:
            self._parts.append("<p class='sub'>(sem dados)</p>")
            self._blocks.append(("paragraph", "(sem dados)"))
            return self

        cols = list(columns) if columns else list(rows[0].keys())
        self._blocks.append(("table", [dict(r) for r in rows[:max_rows]], cols,
                             highlight_first, len(rows)))
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)

        body: List[str] = []
        for i, row in enumerate(rows[:max_rows]):
            classes = []
            if highlight_first and i == 0:
                classes.append("top1")
            if row.get("feasible") is False:
                classes.append("infeasible")
            attr = f' class="{" ".join(classes)}"' if classes else ""
            cells = "".join(f"<td>{_fmt(row.get(c))}</td>" for c in cols)
            body.append(f"<tr{attr}>{cells}</tr>")

        truncated = (
            f"<p class='sub'>Exibindo {max_rows} de {len(rows)} linhas.</p>"
            if len(rows) > max_rows
            else ""
        )
        self._parts.append(
            f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table></div>{truncated}"
        )
        return self

    def image(self, path: Path | str, caption: str = "") -> "ReportBuilder":
        """Incorpora uma imagem em base64.

        Imagens ausentes são silenciosamente ignoradas para que a falta de um
        gráfico nunca impeça a geração do relatório.
        """
        file = Path(path)
        if not file.is_file():
            logger.debug("Imagem ausente no relatório: %s", file)
            return self
        try:
            encoded = base64.b64encode(file.read_bytes()).decode("ascii")
        except OSError as exc:  # pragma: no cover
            logger.warning("Não foi possível incorporar %s: %s", file, exc)
            return self
        caption_html = (
            f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
        )
        self._parts.append(
            f'<figure><img src="data:image/png;base64,{encoded}" '
            f'alt="{html.escape(caption or file.stem)}">{caption_html}</figure>'
        )
        self._blocks.append(("image", str(file), caption))
        return self

    def images(self, paths: Iterable[Path | str], captions: Optional[Sequence[str]] = None) -> "ReportBuilder":
        """Incorpora várias imagens em sequência."""
        caption_list = list(captions) if captions else []
        for i, path in enumerate(paths):
            self.image(path, caption_list[i] if i < len(caption_list) else "")
        return self

    def collapsible(self, summary: str, content_builder: "ReportBuilder") -> "ReportBuilder":
        """Adiciona um bloco recolhível com o conteúdo de outro builder."""
        self._parts.append(
            f"<details><summary>{html.escape(summary)}</summary>"
            f"{''.join(content_builder._parts)}</details>"
        )
        self._blocks.append(("section", summary, list(content_builder._blocks)))
        return self

    def key_values(self, data: Mapping[str, Any], title: str = "") -> "ReportBuilder":
        """Adiciona uma tabela vertical de parâmetro/valor."""
        if title:
            self.heading(title, 3)
        rows = [{"parâmetro": k, "valor": v} for k, v in data.items()]
        return self.table(rows, ["parâmetro", "valor"])

    # -- saída -------------------------------------------------------------- #
    def render(self) -> str:
        """Renderiza o documento HTML completo."""
        stamp = datetime.now().strftime("%d/%m/%Y às %H:%M")
        subtitle = (
            f'<p class="sub">{html.escape(self.subtitle)}</p>' if self.subtitle else ""
        )
        return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(self.title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
<header>
<h1>{html.escape(self.title)}</h1>
{subtitle}
<p class="sub">Gerado em {stamp} — aero_profile_tool</p>
</header>
{''.join(self._parts)}
<footer>
{self.footer if self.footer is not None else _DEFAULT_FOOTER}
</footer>
</div>
</body>
</html>"""

    def save(self, path: Path | str) -> Path:
        """Grava o relatório em disco.

        Args:
            path: Caminho do arquivo ``.html``.

        Returns:
            O caminho escrito.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.render(), encoding="utf-8")
        logger.info("Relatório gerado: %s", target)
        return target

    def save_pdf(self, path: Path | str) -> Optional[Path]:
        """Grava o relatório em PDF (precisa do ReportLab: ``pip install reportlab``).

        Returns:
            O caminho escrito, ou ``None`` se o ReportLab não estiver instalado
            ou a montagem falhar (o HTML continua valendo).
        """
        try:
            from iolayer.pdf_report import render_pdf
        except ImportError as exc:
            logger.warning("PDF não gerado (%s). Instale com: pip install reportlab", exc)
            return None
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            render_pdf(self.title, self.subtitle, self._blocks, target)
        except Exception as exc:  # noqa: BLE001 - o PDF nunca derruba o relatório
            logger.warning("PDF não gerado: %s", exc)
            return None
        logger.info("Relatório PDF gerado: %s", target)
        return target


def _fmt(value: Any) -> str:
    """Formata um valor para exibição em tabela."""
    if value is None:
        return "<span class='sub'>—</span>"
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "<span class='sub'>n/d</span>"
        if value == 0:
            return "0"
        magnitude = abs(value)
        if magnitude >= 1e5 or magnitude < 1e-4:
            return f"{value:.3e}"
        if magnitude >= 100:
            return f"{value:.1f}"
        if magnitude >= 1:
            return f"{value:.4g}"
        return f"{value:.5f}"
    return html.escape(str(value))


def config_summary(config: AppConfig, evaluator: str = "") -> Dict[str, Any]:
    """Resumo dos parâmetros de análise, para a abertura do relatório."""
    head: Dict[str, Any] = {"Avaliador das polares": evaluator} if evaluator else {}
    return {
        **head,
        "Reynolds": config.xfoil.reynolds,
        "Mach": config.xfoil.mach,
        "Ncrit": config.xfoil.ncrit,
        "Painéis": config.xfoil.panels,
        "Razão de painéis BF/BA": config.xfoil.te_le_density_ratio,
        "Iterações XFOIL": config.xfoil.max_iterations,
        "Alpha inicial [°]": config.analysis.alpha_min,
        "Alpha final [°]": config.analysis.alpha_max,
        "Passo de alpha [°]": config.analysis.alpha_step,
        "Intervalo de referência [°]": (
            f"{config.analysis.alpha_ref_min} a {config.analysis.alpha_ref_max}"
        ),
        "Estatística de referência": config.analysis.ref_statistic,
        "Critério de estol": config.analysis.stall_criterion,
        "Configuração aerodinâmica": config.topsis.configuration,
        "Normalização": config.topsis.normalization,
        "Método de pesos": config.topsis.weighting_method,
    }

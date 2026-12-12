"""Montagem do relatório em PDF a partir dos blocos do :class:`ReportBuilder`.

Usa o ReportLab (``pip install reportlab``) e a fonte DejaVu que vem com o
Matplotlib, para que α, Δ, σ, ≤ e companhia saiam certos no PDF.
"""

from __future__ import annotations

import html
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, List, Sequence

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ACCENT = colors.HexColor("#0072B2")
LINE = colors.HexColor("#D0D0D0")
MUTED = colors.HexColor("#666666")

_FONTS_READY = False


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(ttf / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", str(ttf / "DejaVuSansMono.ttf")))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily

    registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                       italic="DejaVu-Oblique", boldItalic="DejaVu-Bold")
    _FONTS_READY = True


def _styles():
    base = ParagraphStyle("body", fontName="DejaVu", fontSize=9, leading=12.5,
                          alignment=TA_LEFT, spaceAfter=4)
    return {
        "body": base,
        "title": ParagraphStyle("title", parent=base, fontName="DejaVu-Bold", fontSize=17,
                                leading=21, spaceAfter=3),
        "sub": ParagraphStyle("sub", parent=base, fontSize=8.5, textColor=MUTED),
        "h1": ParagraphStyle("h1", parent=base, fontName="DejaVu-Bold", fontSize=13,
                             leading=16, spaceBefore=10, spaceAfter=5, textColor=ACCENT),
        "h2": ParagraphStyle("h2", parent=base, fontName="DejaVu-Bold", fontSize=11.5,
                             leading=14, spaceBefore=8, spaceAfter=4),
        "h3": ParagraphStyle("h3", parent=base, fontName="DejaVu-Bold", fontSize=10,
                             leading=13, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#333333")),
        "caption": ParagraphStyle("caption", parent=base, fontSize=7.5, textColor=MUTED,
                                  spaceAfter=8),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7, leading=8.5, spaceAfter=0),
        "head": ParagraphStyle("head", parent=base, fontName="DejaVu-Bold", fontSize=7,
                               leading=8.5, spaceAfter=0),
    }


_TAG_MAP = (
    (r"<\s*strong\s*>", "<b>"), (r"<\s*/\s*strong\s*>", "</b>"),
    (r"<\s*em\s*>", "<i>"), (r"<\s*/\s*em\s*>", "</i>"),
    (r"<\s*code\s*>", '<font face="DejaVuMono">'), (r"<\s*/\s*code\s*>", "</font>"),
    (r"<\s*br\s*/?\s*>", "<br/>"),
)


def _rich(text: str) -> str:
    """HTML simples do relatório → marcação do ReportLab."""
    out = str(text)
    for pat, rep in _TAG_MAP:
        out = re.sub(pat, rep, out, flags=re.I)
    # Remove o que o ReportLab não entende (mantém b, i, font, br).
    out = re.sub(r"<(?!/?(b|i|font|br)\b)[^>]*>", "", out)
    return out


def _plain(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/d"
        if value == 0:
            return "0"
        m = abs(value)
        if m >= 1e5 or m < 1e-4:
            return f"{value:.3e}"
        if m >= 100:
            return f"{value:.1f}"
        if m >= 1:
            return f"{value:.4g}"
        return f"{value:.5f}"
    return str(value)


def _table(rows: Sequence[dict], cols: Sequence[str], highlight: bool, total: int,
           width: float, st) -> List[Any]:
    """Tabela com quebra de colunas: no máx. ``per`` colunas por parte."""
    cols = list(cols)
    per = 9
    first, rest = cols[0], cols[1:]
    chunks = [rest[i:i + per - 1] for i in range(0, len(rest), per - 1)] or [[]]
    out: List[Any] = []
    for k, chunk in enumerate(chunks):
        cc = [first] + chunk
        data = [[Paragraph(html.escape(str(c)), st["head"]) for c in cc]]
        for r in rows:
            data.append([Paragraph(html.escape(_plain(r.get(c))), st["cell"]) for c in cc])
        # Largura proporcional ao texto mais longo de cada coluna.
        lens = []
        for c in cc:
            longest = max([len(str(c))] + [len(_plain(r.get(c))) for r in rows])
            lens.append(min(max(longest, 4), 40))
        lens[0] = max(lens[0], 8)
        tot = float(sum(lens))
        widths = [width * v / tot for v in lens]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        style = [
            ("GRID", (0, 0), (-1, -1), 0.3, LINE),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F5F8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ]
        for i in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FAFBFC")))
        if highlight and len(data) > 1:
            style.append(("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#E3F1FA")))
        t.setStyle(TableStyle(style))
        if len(chunks) > 1:
            out.append(Paragraph(f"Parte {k + 1} de {len(chunks)} das colunas", st["caption"]))
        out.append(t)
        out.append(Spacer(1, 6))
    if total > len(rows):
        out.append(Paragraph(f"Exibindo {len(rows)} de {total} linhas.", st["caption"]))
    return out


def _image(path: str, caption: str, width: float, max_height: float, st) -> List[Any]:
    p = Path(path)
    if not p.is_file():
        return []
    try:
        from PIL import Image as PILImage

        with PILImage.open(p) as im:
            w, h = im.size
    except Exception:  # noqa: BLE001
        img = Image(str(p))
        w, h = img.imageWidth, img.imageHeight
    scale = min(width / w, max_height / h)
    flow: List[Any] = [Image(str(p), width=w * scale, height=h * scale)]
    if caption:
        flow.append(Paragraph(html.escape(caption), st["caption"]))
    return [KeepTogether(flow)]


def _flow(blocks: Sequence[tuple], width: float, max_h: float, st, depth: int = 0) -> List[Any]:
    out: List[Any] = []
    for b in blocks:
        kind = b[0]
        if kind == "heading":
            level = min(int(b[2]) + depth, 3)
            style = st["h1"] if level <= 2 and depth == 0 else (st["h2"] if level <= 2 else st["h3"])
            out.append(CondPageBreak(40 * mm))
            out.append(Paragraph(html.escape(b[1]), style))
        elif kind == "paragraph":
            out.append(Paragraph(_rich(b[1]), st["body"]))
        elif kind == "note":
            edge = colors.HexColor("#D55E00" if b[2] == "fail" else "#E69F00")
            bg = colors.HexColor("#FDECEA" if b[2] == "fail" else "#FFF8E6")
            t = Table([[Paragraph(_rich(b[1]), st["body"])]], colWidths=[width])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                                   ("LINEBEFORE", (0, 0), (0, -1), 2.5, edge),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
            out += [t, Spacer(1, 6)]
        elif kind == "cards":
            items = list(b[1].items())
            row = [[Paragraph(f'<font size="7" color="#666666">{html.escape(str(k))}</font><br/>'
                              f'<b>{html.escape(_plain(v))}</b>', st["body"]) for k, v in items]]
            if row[0]:
                t = Table(row, colWidths=[width / len(items)] * len(items))
                t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, LINE),
                                       ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
                out += [t, Spacer(1, 6)]
        elif kind == "table":
            out += _table(b[1], b[2], b[3], b[4], width, st)
        elif kind == "image":
            out += _image(b[1], b[2], width, max_h, st)
        elif kind == "section":
            out.append(CondPageBreak(60 * mm))
            out.append(Paragraph(html.escape(b[1]), st["h2"]))
            out += _flow(b[2], width, max_h, st, depth + 1)
    return out


def render_pdf(title: str, subtitle: str, blocks: Sequence[tuple], target: Path) -> Path:
    """Monta o PDF em A4."""
    _register_fonts()
    st = _styles()
    margin = 15 * mm
    doc = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=margin, rightMargin=margin,
                            topMargin=16 * mm, bottomMargin=15 * mm, title=title,
                            author="FoilGuard Studio")
    width = A4[0] - 2 * margin
    max_h = A4[1] - 16 * mm - 15 * mm - 25 * mm
    story: List[Any] = [Paragraph(html.escape(title), st["title"])]
    if subtitle:
        story.append(Paragraph(html.escape(subtitle), st["sub"]))
    story.append(Paragraph(f"Gerado em {datetime.now():%d/%m/%Y às %H:%M} pelo FoilGuard Studio",
                           st["sub"]))
    story.append(Spacer(1, 8))
    story += _flow(blocks, width, max_h, st)

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("DejaVu", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin, 8 * mm, title)
        canvas.drawRightString(A4[0] - margin, 8 * mm, f"página {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return target

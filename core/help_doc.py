"""Manual dentro do programa: o README convertido para HTML, com âncoras.

Um conversor pequeno de Markdown (títulos, parágrafos, listas, tabelas,
blocos de código, negrito e código em linha), sem dependência externa, para
que o botão "?" de cada aba abra a seção certa no navegador, sem internet.
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

README = Path(__file__).resolve().parent.parent / "README.md"

#: Aba -> trecho do título da seção do README.
SECTIONS: Dict[str, str] = {
    "home": "Primeiros passos",
    "selection_tab": "Módulo 1 — Seleção por TOPSIS",
    "optimization_tab": "Módulo 2 — Otimização",
    "sensitivity_tab": "Módulo 3 — Sensibilidade construtiva",
    "editor_tab": "Editor de perfil",
    "flap_tab": "Flape (",
    "tunnel_tab": "Túnel × XFOIL",
    "flow_tab": "Módulo 6 · Escoamento 2D",
    "design_tab": "Módulo 7 · Pré-dimensionamento",
    "mission_tab": "Módulo 4 — Desempenho de missão",
    "takeoff_page": "Módulo 4 — Desempenho de missão",
    "crosswind_page": "Vento de través",
    "geometry_page": "Definindo a aeronave",
    "aircraft_tab": "Módulo 5 — Aeronave completa",
    "drag_tab": "Polar de arrasto e arrasto parasita",
    "stall_tab": "progressão do estol",
    "slipstream_tab": "Esteira da hélice",
    "winglet_tab": "Winglets e endplates",
    "static_page": "Módulo 5 — Aeronave completa",
    "tail_wake_tab": "Esteira da asa × profundor",
    "dynamics_page": "Voo: peso e balanceamento",
    "control_page": "Superfícies de controle",
    "hinge_tab": "Momento de charneira e servos",
    "flight_tab": "Voo: peso e balanceamento",
    "wb_page": "Voo: peso e balanceamento",
    "vn_page": "Voo: peso e balanceamento",
    "structure_page": "Estrutura e massa",
    "openfoam_tab": "CFD RANS com o OpenFOAM",
    "vlm_conv_tab": "Convergência do VLM",
    "xflr_tab": "XFLR5 e AVL",
    "aeroelastic_tab": "Aeroelasticidade e flutter",
    "propeller_tab": "Hélice (BEMT / APC)",
    "pareto_tab": "Otimização e Pareto",
    "robust_tab": "Robustez e limites do CG",
    "view3d_tab": "Vista 3D e exportação",
    "cfd3d_tab": "CFD 3D da aeronave",
    "sim6dof_tab": "Simulação 6-DOF",
    "control_sizing_tab": "Dimensionamento dos comandos",
    "flight_show_tab": "Voo simulado em 3D",
    "stall_fix_tab": "Correção automática do estol",
    "flight_log_tab": "Voo real",
    "validation3d_tab": "Validação da análise 3D",
    "panel3d_tab": "Método de painéis 3D",
    "home_page": "Painel do projeto",
    "compare_page": "Comparar versões",
    "validation_tab": "Validação contra ensaios",
}


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"\s+", "-", text.strip())


def _inline(text: str) -> str:
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
            continue
        s = html.escape(part)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", s)
        s = re.sub(r"\[([^\]]+)\]\(#([^)]+)\)", r'<a href="#\2">\1</a>', s)
        s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
        out.append(s)
    return "".join(out)


def to_html(markdown: str) -> Tuple[str, List[Tuple[int, str, str]]]:
    """HTML e a lista de títulos ``[(nível, texto, id)]``."""
    lines = markdown.splitlines()
    out: List[str] = []
    heads: List[Tuple[int, str, str]] = []
    used: Dict[str, int] = {}
    i = 0
    para: List[str] = []

    def flush():
        if para:
            out.append(f"<p>{_inline(' '.join(para))}</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(block))}</code></pre>")
            i += 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            base = slug(text)
            n = used.get(base, 0)
            used[base] = n + 1
            hid = base if n == 0 else f"{base}-{n}"
            heads.append((level, text, hid))
            out.append(f'<h{level} id="{hid}">{_inline(text)}</h{level}>')
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], rows[2:]
            out.append("<table><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr>")
            for r in body:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>")
            out.append("</table>")
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            flush()
            tag = "ol" if m.group(2)[0].isdigit() else "ul"
            items = []
            while i < len(lines):
                mm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                if mm:
                    items.append(mm.group(3))
                elif lines[i].startswith("  ") and lines[i].strip() and items:
                    items[-1] += " " + lines[i].strip()
                else:
                    break
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(t)}</li>" for t in items) + f"</{tag}>")
            continue
        if not line.strip() or line.strip() == "---":
            flush()
            if line.strip() == "---":
                out.append("<hr>")
            i += 1
            continue
        para.append(line.strip())
        i += 1
    flush()
    return "\n".join(out), heads


CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:24px auto;padding:0 18px;line-height:1.5;
color:#1d1d1f}code{background:#f0f2f5;padding:1px 4px;border-radius:3px;font-size:92%}
pre{background:#f5f7fa;padding:10px;overflow:auto;border-radius:4px}pre code{background:none}
table{border-collapse:collapse;margin:8px 0}th,td{border:1px solid #c8ccd2;padding:4px 8px;vertical-align:top}
th{background:#eef1f5}h1,h2{border-bottom:1px solid #dde1e6;padding-bottom:4px}a{color:#1F5FA6}
:target{background:#fff3c4}"""


def build(target: Path, readme: Path = README) -> Path:
    body, heads = to_html(readme.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = (f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>FoilGuard Studio: manual"
           f"</title><style>{CSS}</style></head><body>{body}</body></html>")
    target.write_text(doc, encoding="utf-8")
    return target


def anchor_for(tab: str, readme: Path = README) -> Optional[str]:
    key = SECTIONS.get(tab)
    if not key:
        return None
    _body, heads = to_html(readme.read_text(encoding="utf-8"))
    for _level, text, hid in heads:
        if key in text:
            return hid
    return None


def manual_url(outputs_dir: str | Path, tab: str = "") -> str:
    """Gera (se preciso) o HTML do manual e devolve a URL com a âncora da aba."""
    target = Path(outputs_dir) / "manual" / "manual.html"
    if not target.is_file() or target.stat().st_mtime < README.stat().st_mtime:
        build(target)
    url = target.resolve().as_uri()
    hid = anchor_for(tab) if tab else None
    if not hid:
        return url
    # No Windows o navegador padrão é aberto sem o "#âncora" da URL; uma página
    # de redirecionamento leva a âncora junto.
    jump = target.parent / "ir.html"
    jump.write_text(f"<!DOCTYPE html><meta charset='utf-8'><meta http-equiv='refresh' "
                    f"content='0;url=manual.html#{hid}'><a href='manual.html#{hid}'>abrir o manual</a>",
                    encoding="utf-8")
    return jump.resolve().as_uri()

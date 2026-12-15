"""Etapa 3: explicações longas dentro das abas viram uma linha e um ⓘ.

Os parágrafos de ajuda (rótulos cinza ou em fonte pequena) ocupavam boa parte
das abas. Com o modo compacto, cada um mostra só a primeira frase seguida de
"ⓘ"; o texto inteiro aparece ao passar o mouse e continua no manual (F1).
*Exibir › Explicações completas* volta ao texto inteiro.
"""

from __future__ import annotations

import re
import tkinter as tk
from typing import List

#: Abaixo disto o texto já é curto e fica como está.
MIN_LENGTH = 110
#: Tamanho máximo da linha que sobra.
HEAD_LENGTH = 95

_GRAYS = {"#666666", "#555555", "#777777", "#888888", "#9a9a9a", "#666", "#555"}


def _is_hint(label: tk.Misc) -> bool:
    try:
        if str(label.cget("textvariable")):
            return False                     # texto que muda (resultados, estado)
        text = str(label.cget("text"))
        if len(text) < MIN_LENGTH:
            return False
        fg = str(label.cget("foreground") or "").lower()
        font = str(label.cget("font") or "")
    except tk.TclError:
        return False
    small = bool(re.search(r"(^|\s)[78](\s|$|\})", font))
    if sum(ch.isdigit() for ch in text) > 8:
        return False                         # dados (propriedades, números), não explicação
    return fg in _GRAYS or small


def head_of(text: str) -> str:
    """Primeira frase (ou o começo do texto), sem cortar palavra."""
    flat = " ".join(text.split())
    m = re.search(r"[.!?](\s|$)", flat)
    first = flat[: m.start() + 1] if m and 25 <= m.start() < HEAD_LENGTH else flat
    if len(first) > HEAD_LENGTH:
        cut = first[:HEAD_LENGTH].rsplit(" ", 1)[0]
        first = cut.rstrip(",;:—- ") + "…"
    return first


def _labels(root: tk.Misc) -> List[tk.Misc]:
    out, stack = [], [root]
    while stack:
        w = stack.pop()
        try:
            stack.extend(w.winfo_children())
        except tk.TclError:
            continue
        if w.winfo_class() in ("TLabel", "Label") and (hasattr(w, "_full_text") or _is_hint(w)):
            out.append(w)
    return out


def apply(root: tk.Misc, compact: bool) -> int:
    """Liga (``compact``) ou desliga o modo compacto; devolve quantos textos foram encurtados."""
    from gui.widgets import _attach_tooltip

    n = 0
    for lab in _labels(root):
        if not hasattr(lab, "_full_text"):
            lab._full_text = str(lab.cget("text"))
            _attach_tooltip(lab, lambda w=lab: w._full_text if getattr(w, "_compact", False) else "")
        full = lab._full_text
        if compact:
            short = head_of(full)
            if short != " ".join(full.split()):
                lab.configure(text=short + "  ⓘ", cursor="question_arrow")
                lab._compact = True
                n += 1
        else:
            lab.configure(text=full, cursor="")
            lab._compact = False
    return n

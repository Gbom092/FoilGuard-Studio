"""Caixas recolhíveis: o título vira um botão "▸ Título" que abre e fecha a caixa.

Funciona sobre qualquer ``ttk.LabelFrame`` já montado, sem mexer na aba: os
filhos são escondidos e devolvidos na mesma ordem e com o mesmo gerenciador
(``pack`` ou ``grid``). Os valores dos campos escondidos continuam valendo.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List


def is_collapsible(frame: tk.Misc) -> bool:
    return hasattr(frame, "_collapse_state")


def make_collapsible(frame: ttk.LabelFrame, collapsed: bool = True) -> None:
    """Transforma ``frame`` em caixa recolhível (idempotente)."""
    if is_collapsible(frame):
        set_collapsed(frame, collapsed)
        return
    title = str(frame.cget("text"))
    label = ttk.Label(frame, text="", cursor="hand2", font=("", 9, "bold"))
    frame.configure(labelwidget=label)
    frame._collapse_title = title
    frame._collapse_label = label
    frame._collapse_state = {"collapsed": False, "saved": []}
    label.bind("<Button-1>", lambda _e: toggle(frame))
    _paint(frame)
    if collapsed:
        set_collapsed(frame, True)


def _paint(frame: Any) -> None:
    arrow = "▸" if frame._collapse_state["collapsed"] else "▾"
    frame._collapse_label.configure(text=f"{arrow} {frame._collapse_title}")


def set_title(frame: Any, title: str) -> None:
    """Troca o título (ex.: mostrar o valor escolhido lá dentro)."""
    if is_collapsible(frame):
        frame._collapse_title = title
        _paint(frame)
    else:
        frame.configure(text=title)


def toggle(frame: Any) -> None:
    set_collapsed(frame, not frame._collapse_state["collapsed"])


def set_collapsed(frame: Any, collapsed: bool) -> None:
    state = frame._collapse_state
    if collapsed == state["collapsed"]:
        return
    if collapsed:
        saved: List[Dict[str, Any]] = []
        skip = (frame._collapse_label, state.get("spacer"))
        packed = [w for w in frame.pack_slaves() if w not in skip]
        for w in packed:
            saved.append({"w": w, "m": "pack", "info": {k: v for k, v in w.pack_info().items() if k != "in"}})
        for w in packed:
            w.pack_forget()
        for w in frame.grid_slaves():
            if w in skip:
                continue
            saved.append({"w": w, "m": "grid"})
            w.grid_remove()
        state["saved"] = saved
        # Sem nenhum filho o Tk zera o tamanho pedido e o título some; um
        # espaçador fino mantém a caixa com a altura do título.
        spacer = state.get("spacer")
        if spacer is None:
            spacer = state["spacer"] = ttk.Frame(frame, height=2, width=10)
        if frame.grid_slaves() and not frame.pack_slaves():
            spacer.grid(row=999, column=0)
        else:
            spacer.pack(fill="x")
    else:
        spacer = state.get("spacer")
        if spacer is not None:
            if spacer.winfo_manager() == "pack":
                spacer.pack_forget()
            elif spacer.winfo_manager() == "grid":
                spacer.grid_forget()
        for item in state["saved"]:
            w = item["w"]
            try:
                if item["m"] == "pack":
                    w.pack(**item["info"])
                else:
                    w.grid()
            except tk.TclError:
                continue
        state["saved"] = []
    state["collapsed"] = collapsed
    _paint(frame)

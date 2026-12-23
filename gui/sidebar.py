"""Barra lateral de navegação: as etapas do projeto numa lista só, com o estado.

Substitui as três fileiras de abas (grupo, área, subaba). Os cadernos de
abas continuam existindo por baixo, só sem a faixa de abas, e a barra lateral
escolhe qual página aparece (``app.goto``).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, List, Sequence, Tuple, Union

Item = Tuple[str, str]                               # (rótulo, atributo da aba)
Node = Union[Item, Tuple[str, Sequence[Item]]]       # item ou (subtítulo, itens)

#: Estrutura da navegação. Subtítulos agrupam itens (áreas da aeronave e as
#: ferramentas de um perfil só).
from core.navigation import NAVIGATION, first_item  # noqa: E402,F401 - reexportados


#: Marcadores de estado (forma e cor diferentes, para não depender só da cor).
MARKS = {"done": "✓", "stale": "⚠", "pending": "○", "tool": "·"}


class Sidebar(ttk.Frame):
    """Lista em árvore das etapas; um clique abre a página."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, width=230)
        self.app = app
        self._ids = {}
        self._labels = {}
        self._lock = False
        style = ttk.Style(self)
        style.configure("Nav.Treeview", borderwidth=0)
        from gui.hidpi import fix_row_heights

        fix_row_heights(self)
        width = int(230 * max(1.0, float(self.winfo_fpixels("1i")) / 96.0))
        from gui.report_flow import MODE_LABELS, MODE_PROJECT

        top = ttk.Frame(self)
        top.pack(side="top", fill="x", padx=4, pady=(4, 2))
        ttk.Label(top, text="Ver:", foreground="#666666").pack(side="left")
        self.mode_choice = tk.StringVar(value=MODE_LABELS[MODE_PROJECT])
        self.mode_combo = ttk.Combobox(top, textvariable=self.mode_choice, state="readonly",
                                       values=list(MODE_LABELS.values()), width=24)
        self.mode_combo.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.mode_combo.bind("<<ComboboxSelected>>", self._mode_picked)
        self.mode = MODE_PROJECT
        self.navigation = NAVIGATION
        self.tree = ttk.Treeview(self, show="tree", selectmode="browse", style="Nav.Treeview")
        self.tree.column("#0", width=width, stretch=True)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.tag_configure("group", font=("", 10, "bold"))
        self.tree.tag_configure("area", font=("", 9, "italic"))
        self.tree.tag_configure("done", foreground="#3A8FD9")
        self.tree.tag_configure("stale", foreground="#D9822B")
        self.tree.tag_configure("final", foreground="#1F5FA6")
        self._fill()
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.after(1000, self._refresh)

    def _fill(self) -> None:
        """Monta a árvore do modo atual (projeto completo ou relatório)."""
        from gui.report_flow import MODE_REPORT, REPORT_NAVIGATION

        self.tree.delete(*self.tree.get_children())
        self._ids, self._labels = {}, {}
        report = self.mode == MODE_REPORT
        self.navigation = REPORT_NAVIGATION if report else NAVIGATION
        if not report:
            home = self.tree.insert("", "end", text="Início", open=True, tags=("group",))
            self._ids["home"] = home
            self._labels["home"] = "Início"
        else:
            self.tree.insert("", "end", text="Relatório de aerodinâmica", open=True, tags=("group",))
        for k, (group, nodes) in enumerate(self.navigation, start=1):
            gid = self.tree.insert("", "end", text=f"{k} · {group}", open=True, tags=("group",))
            self._ids[f"__group{k}"] = gid
            self._add(gid, nodes)

    def set_mode(self, mode: str) -> None:
        from gui.report_flow import MODE_LABELS

        self.mode = mode if mode in MODE_LABELS else self.mode
        self.mode_choice.set(MODE_LABELS[self.mode])
        self._fill()
        self._refresh(once=True)

    def _mode_picked(self, _event=None) -> None:
        from gui.report_flow import MODE_LABELS

        mode = next((k for k, v in MODE_LABELS.items() if v == self.mode_choice.get()), self.mode)
        setter = getattr(self.app, "set_nav_mode", None)
        if callable(setter):
            setter(mode)
        else:
            self.set_mode(mode)

    def _add(self, parent: str, nodes: Sequence[Node]) -> None:
        for node in nodes:
            label, target = node
            if isinstance(target, str):
                iid = self.tree.insert(parent, "end", text=f"   {label}")
                self._ids[target] = iid
                self._labels[target] = label
            else:
                aid = self.tree.insert(parent, "end", text=label, open=(label != "Ferramentas de um perfil"),
                                       tags=("area",))
                self._add(aid, target)

    def _attr_of(self, iid: str) -> str:
        for attr, i in self._ids.items():
            if i == iid and not attr.startswith("__"):
                return attr
        return ""

    def _on_select(self, _event=None) -> None:
        if self._lock:
            return
        sel = self.tree.selection()
        if not sel:
            return
        attr = self._attr_of(sel[0])
        if not attr:
            # Grupo ou área: abre a primeira página dentro dele.
            children = self.tree.get_children(sel[0])
            if children:
                self.tree.item(sel[0], open=True)
                self.highlight_iid(children[0])
                self._on_select()
            return
        if attr in getattr(self.app, "_locations", {}):
            self.app.goto(attr, from_sidebar=True)

    def highlight_iid(self, iid: str) -> None:
        self._lock = True
        try:
            self.tree.selection_set(iid)
            self.tree.see(iid)
        finally:
            self._lock = False

    def highlight(self, attr: str) -> None:
        iid = self._ids.get(attr)
        if iid is None:
            return
        parent = self.tree.parent(iid)
        while parent:
            self.tree.item(parent, open=True)
            parent = self.tree.parent(parent)
        self.highlight_iid(iid)

    def _refresh(self, once: bool = False) -> None:
        home = getattr(self.app, "home", None)
        for attr, iid in self._ids.items():
            if attr.startswith("__") or attr == "home" or home is None:
                continue
            try:
                text, _color = home._state(attr)
            except Exception:  # noqa: BLE001
                text = ""
            if text.startswith("✓"):
                mark, tag = MARKS["done"], ("done",)
            elif text.startswith("⚠"):
                mark, tag = MARKS["stale"], ("stale",)
            elif text.startswith("○"):
                mark, tag = MARKS["pending"], ()
            else:
                mark, tag = MARKS["tool"], ()
            if attr == "aircraft_tab" and self.mode != "projeto":
                tag = tag + ("final",) if not tag else tag
            self.tree.item(iid, text=f" {mark}  {self._labels[attr]}", tags=tag)
        if once:
            return
        if self.winfo_exists():
            self.after(2000, self._refresh)


def hide_tab_strips(style: ttk.Style) -> None:
    """Estilo de caderno sem a faixa de abas (refeito a cada troca de tema)."""
    try:
        style.layout("Bare.TNotebook.Tab", [])
        style.configure("Bare.TNotebook", borderwidth=0, padding=0, tabmargins=0)
    except tk.TclError:
        pass


def notebooks_to_bare(notebooks: List[ttk.Notebook]) -> None:
    for nb in notebooks:
        try:
            nb.configure(style="Bare.TNotebook")
        except tk.TclError:
            continue

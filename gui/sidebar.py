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
NAVIGATION: Sequence[Tuple[str, Sequence[Node]]] = (
    ("Perfil (2D)", (("Seleção (TOPSIS)", "selection_tab"), ("Otimização", "optimization_tab"),
                     ("Sensibilidade construtiva", "sensitivity_tab"),
                     ("Ferramentas de um perfil", (("Editor de perfil", "editor_tab"), ("Flape", "flap_tab"),
                                                   ("Túnel × XFOIL", "tunnel_tab"),
                                                   ("Escoamento 2D", "flow_tab"))))),
    ("Pré-dimensionamento", (("Pré-dimensionamento", "design_tab"),)),
    ("Aeronave (3D)", (("Geometria", "geometry_page"),
                       ("Aerodinâmica", (("Polar e estabilidade", "aircraft_tab"), ("Polar de arrasto", "drag_tab"),
                                         ("Estol", "stall_tab"), ("Hélice (esteira)", "slipstream_tab"),
                                         ("Winglet / endplate", "winglet_tab"))),
                       ("Estabilidade", (("Estabilidade estática", "static_page"),
                                         ("Esteira × profundor", "tail_wake_tab"),
                                         ("Estabilidade dinâmica", "dynamics_page"))),
                       ("Controle", (("Autoridade de controle", "control_page"),
                                     ("Charneira e servos", "hinge_tab"))),
                       ("Desempenho", (("Desempenho em voo", "flight_tab"),)),
                       ("Cargas", (("Peso e balanceamento", "wb_page"), ("Diagrama V-n", "vn_page"))),
                       ("Estruturas", (("Estrutura", "structure_page"),)))),
    ("Missão", (("Decolagem", "takeoff_page"), ("Carga útil", "mission_tab"))),
    ("Validação", (("CFD (OpenFOAM)", "openfoam_tab"),)),
)

#: Marcadores de estado (forma e cor diferentes, para não depender só da cor).
MARKS = {"done": "✓", "stale": "⚠", "pending": "○", "tool": "·"}


def first_item(group: Sequence[Node]) -> str:
    for node in group:
        if isinstance(node[1], str):
            return node[1]
        return first_item(node[1])
    return "home"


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
        home = self.tree.insert("", "end", text="Início", open=True, tags=("group",))
        self._ids["home"] = home
        self._labels["home"] = "Início"
        for k, (group, nodes) in enumerate(NAVIGATION, start=1):
            gid = self.tree.insert("", "end", text=f"{k} · {group}", open=True, tags=("group",))
            self._ids[f"__group{k}"] = gid
            self._add(gid, nodes)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.after(1000, self._refresh)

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

    def _refresh(self) -> None:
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
            self.tree.item(iid, text=f" {mark}  {self._labels[attr]}", tags=tag)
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

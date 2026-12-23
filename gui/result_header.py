"""Topo do painel de resultados: estado, resumo, números-chave, lista curta e próximos passos.

Aparece quando a execução termina, acima das páginas Detalhes / Gráficos / Log.
O que cada aba mostra vem de :mod:`core.result_views` (números e lista) e do
método ``next_actions`` da aba (botões de próximo passo).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, List, Optional, Sequence, Tuple

from gui.palette import ERROR, OK, WARN

Action = Tuple[str, Callable[[], None]]
RowAction = Tuple[str, Callable[[Any], None]]


class ResultHeader(ttk.Frame):
    """Bloco do resultado (vazio e escondido até a primeira execução)."""

    def __init__(self, master: tk.Misc, tab: Any) -> None:
        super().__init__(master)
        self.tab = tab
        self.columnconfigure(0, weight=1)

        status = ttk.Frame(self)
        status.grid(row=0, column=0, sticky="ew")
        status.columnconfigure(1, weight=1)
        self.icon = tk.StringVar(value="")
        self.icon_label = ttk.Label(status, textvariable=self.icon, font=("", 12, "bold"))
        self.icon_label.grid(row=0, column=0, padx=(0, 6))
        self.status_text = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.status_text, font=("", 10, "bold")).grid(row=0, column=1, sticky="w")
        self.failures_link = ttk.Label(status, text="ver falhas ›", foreground="#1F5FA6", cursor="hand2")
        self.failures_link.bind("<Button-1>", lambda _e: tab.show_log())
        self.failures_link.grid(row=0, column=2, padx=6)
        more = ttk.Menubutton(status, text="⋯", width=2, style="Toolbutton")
        menu = tk.Menu(more, tearoff=False)
        menu.add_command(label="Abrir relatório", command=tab.open_report)
        menu.add_command(label="Abrir pasta de saída", command=tab.open_outputs)
        menu.add_command(label="Histórico de execuções…", command=lambda: tab.app.show_history())
        more.configure(menu=menu)
        more.grid(row=0, column=3)
        self._menu = menu

        self.summary = tk.StringVar(value="")
        self.summary_label = ttk.Label(self, textvariable=self.summary, justify="left", wraplength=480)
        self.summary_label.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        self.bind("<Configure>", lambda e: self.summary_label.configure(wraplength=max(e.width - 10, 240)))

        self.cards = ttk.Frame(self)
        self.cards.grid(row=2, column=0, sticky="ew")

        self.list_frame = ttk.Frame(self)
        self.list_frame.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.list_frame.columnconfigure(0, weight=1)
        self.tree: Optional[ttk.Treeview] = None
        self.row_buttons = ttk.Frame(self.list_frame)
        self._row_keys: dict = {}

        ttk.Label(self, text="Próximo passo", foreground="#666666", font=("", 8)).grid(
            row=4, column=0, sticky="w", pady=(8, 0))
        self.actions = ttk.Frame(self)
        self.actions.grid(row=5, column=0, sticky="ew", pady=(2, 6))
        self._actions_label_row = 4

    # ------------------------------------------------------------------ #
    def show_running(self) -> None:
        self.grid_remove()
        progress = getattr(self.tab, "progress", None)
        if progress is not None:
            progress.grid()

    def show_error(self, message: str) -> None:
        self._clear()
        self.icon.set("✗")
        self.icon_label.configure(foreground=ERROR)
        self.status_text.set("Não terminou")
        self.summary.set(message)
        self.failures_link.grid()
        self.grid()

    def show_result(self, result: Any, seconds: float, summary: str, failures: int) -> None:
        from core.result_views import view

        self._clear()
        ok = failures == 0
        self.icon.set("✓" if ok else "⚠")
        self.icon_label.configure(foreground=OK if ok else WARN)
        minutes, secs = divmod(int(round(seconds)), 60)
        took = f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"
        self.status_text.set(f"Concluído em {took}")
        if failures:
            self.failures_link.configure(text=f"{failures} falha(s) ›")
            self.failures_link.grid()
        else:
            self.failures_link.grid_remove()
        self.summary.set(summary or "")
        # Terminado, o progresso só ocupa espaço: o tempo e as falhas estão aqui.
        progress = getattr(self.tab, "progress", None)
        if progress is not None:
            progress.grid_remove()
        has_report = bool((getattr(result, "outputs", {}) or {}).get("report"))
        self._menu.entryconfigure(0, state="normal" if has_report else "disabled")

        cards, top = view(self.tab.attr_name, result)
        for k, (label, value) in enumerate(cards[:4]):
            card = tk.Frame(self.cards, background=_card_bg(self), padx=10, pady=6)
            card.grid(row=0, column=k, sticky="nsew", padx=(0 if k == 0 else 6, 0))
            self.cards.columnconfigure(k, weight=1, uniform="cards")
            lab = tk.Label(card, text=label, background=card["background"], foreground="#666666",
                           font=("", 8), anchor="w", justify="left", wraplength=110)
            lab.pack(fill="x")
            size = 12 if len(value) <= 7 else 10 if len(value) <= 12 else 9
            val = tk.Label(card, text=value, background=card["background"], font=("", size, "bold"),
                           anchor="w", justify="left", wraplength=110)
            val.pack(fill="x")
            # Texto quebra na largura do cartão em vez de sumir na borda.
            card.bind("<Configure>", lambda e, a=lab, b=val: (a.configure(wraplength=max(e.width - 20, 60)),
                                                              b.configure(wraplength=max(e.width - 20, 60))))
        if top is not None and top[1]:
            self._build_list(*top)

        actions: Sequence[Action] = []
        try:
            actions = list(self.tab.next_actions(result) or [])
        except Exception:  # noqa: BLE001 - botão de atalho nunca derruba a aba
            actions = []
        if has_report:
            actions = list(actions) + [("Abrir relatório", self.tab.open_report)]
        # Duas por linha, esticadas: rótulos longos não somem na borda.
        for col in range(2):
            self.actions.columnconfigure(col, weight=1, uniform="act")
        for k, (label, command) in enumerate(actions):
            ttk.Button(self.actions, text=label, command=command).grid(row=k // 2, column=k % 2, sticky="ew",
                                                                       padx=(0, 6), pady=2)
        if actions:
            self.grid_slaves(row=self._actions_label_row)[0].grid()
        else:
            self.grid_slaves(row=self._actions_label_row)[0].grid_remove()
        self.grid()

    # ------------------------------------------------------------------ #
    def _clear(self) -> None:
        for frame in (self.cards, self.actions):
            for child in frame.winfo_children():
                child.destroy()
        for child in self.list_frame.winfo_children():
            if child is not self.row_buttons:
                child.destroy()
        for child in self.row_buttons.winfo_children():
            child.destroy()
        self.row_buttons.grid_remove()
        self.tree = None
        self._row_keys = {}

    def _build_list(self, columns: List[str], rows: List[Tuple[List[str], Any]]) -> None:
        cols = [f"c{k}" for k in range(len(columns))]
        tree = ttk.Treeview(self.list_frame, columns=cols, show="headings", height=min(len(rows), 5),
                            selectmode="browse")
        # A coluna do nome (a primeira que não é "#") ganha a largura do texto; os números ficam estreitos.
        name_col = next((k for k, t in enumerate(columns) if t != "#"), 0)
        longest = max((len(str(v[name_col])) for v, _key in rows if len(v) > name_col), default=10)
        for k, (cid, title) in enumerate(zip(cols, columns)):
            tree.heading(cid, text=title)
            narrow = title in ("#",)
            if narrow:
                width = 36
            elif k == name_col:
                width = max(90, min(7 * longest + 12, 280))
            else:
                width = 72
            tree.column(cid, width=width, minwidth=30, stretch=k == name_col,
                        anchor="w" if k <= name_col else "e")
        for values, key in rows:
            iid = tree.insert("", "end", values=values)
            self._row_keys[iid] = key
        tree.grid(row=0, column=0, sticky="ew")
        children = tree.get_children()
        if children:
            tree.selection_set(children[0])
        self.tree = tree
        row_actions: Sequence[RowAction] = []
        try:
            row_actions = list(self.tab.row_actions() or [])
        except Exception:  # noqa: BLE001
            row_actions = []
        if row_actions:
            for k, (label, fn) in enumerate(row_actions):
                ttk.Button(self.row_buttons, text=label,
                           command=lambda f=fn: f(self.selected_key())).grid(row=0, column=k, padx=(0, 6))
            self.row_buttons.grid(row=1, column=0, sticky="w", pady=(4, 0))
            first = row_actions[0][1]
            tree.bind("<Double-1>", lambda _e: first(self.selected_key()))

    def selected_key(self) -> Any:
        if self.tree is None:
            return None
        sel = self.tree.selection()
        return self._row_keys.get(sel[0]) if sel else None


def _card_bg(widget: tk.Misc) -> str:
    try:
        from gui import theme

        if theme.is_dark():
            return "#2B2F36"
    except Exception:  # noqa: BLE001
        pass
    return "#EEF0F3"

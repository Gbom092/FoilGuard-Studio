"""Modo básico e modo avançado.

No modo básico ficam à vista só as caixas que mudam o resultado no dia a
dia; as de ajuste fino somem e no lugar delas aparece uma linha
"▸ N opções avançadas ocultas". Os valores das caixas ocultas continuam
valendo (vêm da configuração ou do preset), só não poluem a tela.

As caixas são achadas pelo título, sem mexer nas abas; ver :data:`ADVANCED`.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List

#: Começo do título das caixas que só aparecem no modo avançado.
ADVANCED = (
    # Início
    "Execução",
    # Seleção
    "Método de decisão", "Escoamento 2D no relatório", "Decisão: fases de voo, filtros, Pareto e incerteza",
    "Análise de sensibilidade dos pesos",
    # Otimização
    "Algoritmo e parametrização", "Restrições geométricas", "Robustez, pontos de projeto e fabricação",
    "Critérios de parada",
    # Sensibilidade construtiva
    "Geometria real da asa", "Realizações (Monte Carlo)", "Espessura, arqueamento e degrau/junta",
    "Mapa ao longo da corda", "Confiabilidade e efeito no voo", "Índice de sensibilidade",
    # Missão
    "Critérios de aceitação",
    # Escoamento 2D e CFD
    "Verificação de geometrias", "Polar LBM", "Limites de qualidade", "Solver e convergência",
    "Transiente (URANS", "Estudo de malha e relatório",
    # Estol
    "Progressão depois do início", "Estudo de washout",
)


def _is_advanced(text: str) -> bool:
    text = text.strip()
    return any(text.startswith(t) for t in ADVANCED)


class AdvancedMode:
    """Esconde e mostra as caixas avançadas da janela inteira."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._hidden: List[Dict[str, Any]] = []
        self._notes: List[tk.Widget] = []

    def _frames(self) -> List[ttk.LabelFrame]:
        found = []
        stack = [self.app]
        while stack:
            w = stack.pop()
            try:
                children = w.winfo_children()
            except tk.TclError:
                continue
            if isinstance(w, ttk.LabelFrame):
                try:
                    if _is_advanced(str(w.cget("text"))):
                        found.append(w)
                        continue
                except tk.TclError:
                    pass
            stack.extend(children)
        return found

    def apply(self, advanced: bool) -> int:
        """Aplica o modo; devolve quantas caixas ficaram ocultas."""
        if advanced:
            self._show_all()
            return 0
        if self._hidden:
            return len(self._hidden)
        by_parent: Dict[str, List[ttk.LabelFrame]] = {}
        for frame in self._frames():
            manager = frame.winfo_manager()
            if manager not in ("pack", "grid"):
                continue
            record: Dict[str, Any] = {"widget": frame, "manager": manager}
            if manager == "pack":
                record["info"] = frame.pack_info()
                record["order"] = list(frame.master.pack_slaves())
                frame.pack_forget()
            else:
                frame.grid_remove()
            self._hidden.append(record)
            by_parent.setdefault(str(frame.master), []).append(frame)
        for frames in by_parent.values():
            self._add_note(frames)
        return len(self._hidden)

    def _add_note(self, frames: List[ttk.LabelFrame]) -> None:
        parent = frames[0].master
        titles = ", ".join(str(f.cget("text")).strip() for f in frames)
        note = ttk.Label(parent, text=f"▸ {len(frames)} caixa(s) de ajuste fino oculta(s): {titles}. "
                                      "Clique para mostrar (Exibir › Modo avançado).",
                         foreground="#1F5FA6", cursor="hand2", wraplength=520, justify="left", font=("", 8))
        note.bind("<Button-1>", lambda _e: self.app.set_advanced(True))
        try:
            if parent.pack_slaves() or not parent.grid_slaves():
                note.pack(fill="x", padx=8, pady=(2, 6))
            else:
                cols, rows = parent.grid_size()
                note.grid(row=rows, column=0, columnspan=max(cols, 1), sticky="w", padx=8, pady=(2, 6))
        except tk.TclError:
            note.destroy()
            return
        self._notes.append(note)

    def _show_all(self) -> None:
        for note in self._notes:
            try:
                note.destroy()
            except tk.TclError:
                pass
        self._notes = []
        for record in self._hidden:
            frame = record["widget"]
            try:
                if record["manager"] == "grid":
                    frame.grid()
                    continue
                info = dict(record["info"])
                info.pop("in", None)
                order = record["order"]
                after = order[order.index(frame) + 1:] if frame in order else []
                current = set(map(str, frame.master.pack_slaves()))
                before = next((w for w in after if str(w) in current), None)
                if before is not None:
                    frame.pack(before=before, **info)
                else:
                    frame.pack(**info)
            except tk.TclError:
                continue
        self._hidden = []

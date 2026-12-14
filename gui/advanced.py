"""Modo básico e modo avançado.

No modo básico as caixas de ajuste fino ficam recolhidas, só com o título
"▸ …"; um clique abre a caixa. No modo avançado todas ficam abertas. Os
valores das caixas recolhidas continuam valendo.

As caixas são achadas pelo título, sem mexer nas abas; ver :data:`ADVANCED`.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, List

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
    # Comum a todas as abas
    "Relatório e gráficos",
)


def _is_advanced(text: str) -> bool:
    text = text.strip()
    return any(text.startswith(t) for t in ADVANCED)


class AdvancedMode:
    """Recolhe (modo básico) ou abre (modo avançado) as caixas de ajuste fino.

    As caixas não somem: ficam reduzidas ao título "▸ …", e um clique abre só
    aquela. Os valores dentro delas continuam valendo.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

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
                    title = getattr(w, "_collapse_title", None) or str(w.cget("text"))
                    if _is_advanced(title):
                        found.append(w)
                except tk.TclError:
                    pass
            stack.extend(children)
        return found

    def apply(self, advanced: bool) -> int:
        """Aplica o modo; devolve quantas caixas ficaram recolhidas."""
        from gui.collapsible import make_collapsible

        frames = self._frames()
        for frame in frames:
            try:
                make_collapsible(frame, collapsed=not advanced)
            except tk.TclError:
                continue
        return 0 if advanced else len(frames)

"""Tela de início: mapa do programa, estado do projeto e parâmetros comuns."""

from __future__ import annotations

import os
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, List, Optional, Sequence, Tuple

from core.config import AppConfig
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame


class ProjectPanel(ttk.LabelFrame):
    """Parâmetros do XFOIL, faixa de α e execução, compartilhados por todas as abas."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, text="Parâmetros do projeto (valem para todas as abas)")
        xf = ttk.LabelFrame(self, text="XFOIL")
        xf.pack(fill="x", padx=6, pady=4)
        self.reynolds = LabeledEntry(xf, "Reynolds (análise 2D)", 500000, "float")
        self.ncrit = LabeledEntry(xf, "Ncrit", 9.0, "float")
        self.panels = LabeledEntry(xf, "Painéis", 220, "int")
        self.iterations = LabeledEntry(xf, "Iterações", 500, "int")
        self.mach = LabeledEntry(xf, "Mach", 0.0, "float")
        self.timeout = LabeledEntry(xf, "Timeout [s]", 180, "float")
        for i, w in enumerate((self.reynolds, self.ncrit, self.panels, self.iterations, self.mach, self.timeout)):
            w.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)

        al = ttk.LabelFrame(self, text="Faixa de ângulo de ataque das polares 2D")
        al.pack(fill="x", padx=6, pady=4)
        self.alpha_min = LabeledEntry(al, "Alpha inicial [°]", -10.0, "float")
        self.alpha_max = LabeledEntry(al, "Alpha final [°]", 25.0, "float")
        self.alpha_step = LabeledEntry(al, "Passo [°]", 0.25, "float")
        self.alpha_ref_min = LabeledEntry(al, "Referência de [°]", 0.0, "float")
        self.alpha_ref_max = LabeledEntry(al, "Referência até [°]", 8.0, "float")
        for i, w in enumerate((self.alpha_min, self.alpha_max, self.alpha_step, self.alpha_ref_min,
                               self.alpha_ref_max)):
            w.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)
        self.stall_criterion = tk.StringVar(value="hybrid")
        ttk.Label(al, text="Critério de estol 2D:").grid(row=3, column=0, sticky="w", **PADDING)
        ttk.Combobox(al, textvariable=self.stall_criterion, values=["cl_max", "dcl_dalpha", "hybrid"],
                     state="readonly", width=14).grid(row=3, column=1, sticky="w", **PADDING)

        ex = ttk.LabelFrame(self, text="Execução")
        ex.pack(fill="x", padx=6, pady=4)
        cores = os.cpu_count() or 2
        self.workers = LabeledEntry(ex, "Processos paralelos", 0, "int",
                                    tooltip=f"0 = automático ({max(1, cores - 1)} de {cores} núcleos)")
        self.workers.grid(row=0, column=0, sticky="ew")
        self.use_cache = tk.BooleanVar(value=True)
        ttk.Checkbutton(ex, text="Reaproveitar análises idênticas (cache)", variable=self.use_cache).grid(
            row=1, column=0, sticky="w", **PADDING)
        self.quarantine = tk.BooleanVar(value=True)
        ttk.Checkbutton(ex, text="Mover perfis com erro e duplicados para subpastas",
                        variable=self.quarantine).grid(row=2, column=0, sticky="w", **PADDING)

    def apply(self, config: AppConfig) -> None:
        config.xfoil.reynolds = self.reynolds.get(config.xfoil.reynolds)
        config.xfoil.ncrit = self.ncrit.get(config.xfoil.ncrit)
        config.xfoil.panels = self.panels.get(config.xfoil.panels)
        config.xfoil.max_iterations = self.iterations.get(config.xfoil.max_iterations)
        config.xfoil.mach = self.mach.get(config.xfoil.mach)
        config.xfoil.timeout = self.timeout.get(config.xfoil.timeout)
        config.analysis.alpha_min = self.alpha_min.get(config.analysis.alpha_min)
        config.analysis.alpha_max = self.alpha_max.get(config.analysis.alpha_max)
        config.analysis.alpha_step = self.alpha_step.get(config.analysis.alpha_step)
        config.analysis.alpha_ref_min = self.alpha_ref_min.get(config.analysis.alpha_ref_min)
        config.analysis.alpha_ref_max = self.alpha_ref_max.get(config.analysis.alpha_ref_max)
        config.analysis.stall_criterion = self.stall_criterion.get()
        config.runtime.n_workers = self.workers.get(0) or 0
        config.runtime.use_cache = bool(self.use_cache.get())
        config.runtime.quarantine_failed = bool(self.quarantine.get())

    def load(self, config: AppConfig) -> None:
        self.reynolds.set(config.xfoil.reynolds)
        self.ncrit.set(config.xfoil.ncrit)
        self.panels.set(config.xfoil.panels)
        self.iterations.set(config.xfoil.max_iterations)
        self.mach.set(config.xfoil.mach)
        self.timeout.set(config.xfoil.timeout)
        self.alpha_min.set(config.analysis.alpha_min)
        self.alpha_max.set(config.analysis.alpha_max)
        self.alpha_step.set(config.analysis.alpha_step)
        self.alpha_ref_min.set(config.analysis.alpha_ref_min)
        self.alpha_ref_max.set(config.analysis.alpha_ref_max)
        self.stall_criterion.set(config.analysis.stall_criterion)
        self.workers.set(config.runtime.n_workers)
        self.use_cache.set(config.runtime.use_cache)
        self.quarantine.set(config.runtime.quarantine_failed)

    def summary(self) -> str:
        def g(entry, default):
            try:
                return entry.get(default)
            except Exception:  # noqa: BLE001
                return default
        return (f"Re 2D {g(self.reynolds, 0):,.0f} · Ncrit {g(self.ncrit, 0):g} · "
                f"α {g(self.alpha_min, 0):g} a {g(self.alpha_max, 0):g}° (passo {g(self.alpha_step, 0):g}°)"
                ).replace(",", ".")


#: Etapas do mapa: (título, descrição, [(rótulo da subaba, atributo da aba)]).
Step = Tuple[str, str, Sequence[Tuple[str, str]]]


class HomePage(ttk.Frame):
    """Mapa clicável do fluxo de projeto, estado de cada etapa e painel Projeto."""

    def __init__(self, master: tk.Misc, app: Any, steps: Sequence[Step],
                 goto: Callable[[str], None]) -> None:
        super().__init__(master)
        self.app = app
        self.steps = steps
        self.goto = goto
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(1, weight=1)

        ttk.Label(self, text="FoilGuard Studio", font=("", 16, "bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(12, 0))
        # Com rolagem: em telas baixas as últimas etapas ficariam fora da vista.
        left_scroll = ScrollableFrame(self)
        left_scroll.grid(row=1, column=0, sticky="nsew", padx=10, pady=8)
        left = left_scroll.inner
        ttk.Label(left, text="O projeto anda de cima para baixo. Clique numa etapa para abrir; "
                             "o estado mostra o que já foi calculado nesta sessão.",
                  foreground="#666666", wraplength=640, justify="left").pack(anchor="w", pady=(0, 8))

        self._status_vars: List[Tuple[tk.StringVar, str]] = []
        flow = ttk.Frame(left)
        flow.pack(fill="x")
        for k, (title, text, items) in enumerate(steps):
            card = ttk.LabelFrame(flow, text=f"  {title}  ")
            card.grid(row=k, column=0, sticky="ew", pady=3, padx=(0, 6))
            flow.columnconfigure(0, weight=1)
            ttk.Label(card, text=text, wraplength=600, justify="left", foreground="#555555").grid(
                row=0, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 4))
            nested = bool(items) and isinstance(items[0][1], (list, tuple))
            groups = items if nested else [("", items)]
            row = 1
            for area_name, entries in groups:
                if area_name:
                    ttk.Label(card, text=area_name, font=("", 9, "bold")).grid(
                        row=row, column=0, columnspan=3, sticky="w", padx=8, pady=(4, 0))
                    row += 1
                for j, (label, attr) in enumerate(entries):
                    cell = ttk.Frame(card)
                    cell.grid(row=row + j // 3, column=j % 3, sticky="w", padx=6, pady=2)
                    ttk.Button(cell, text=label, width=24, command=lambda a=attr: self.goto(a)).pack(anchor="w")
                    var = tk.StringVar(value="")
                    ttk.Label(cell, textvariable=var, foreground="#2E6B30", font=("", 8)).pack(anchor="w")
                    self._status_vars.append((var, attr))
                row += (len(entries) + 2) // 3

        right_scroll = ScrollableFrame(self)
        right_scroll.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=10, pady=12)
        right = right_scroll.inner
        self.project_panel = ProjectPanel(right)
        self.project_panel.pack(fill="x")
        tips = ttk.LabelFrame(right, text="Primeiros passos")
        tips.pack(fill="x", pady=10)
        ttk.Label(tips, justify="left", wraplength=420, text=(
            "1. Ajuste aqui o XFOIL e a faixa de α (valem para todas as abas).\n"
            "2. Em Perfil (2D), escolha o perfil pela Seleção (TOPSIS) e, se quiser, refine na "
            "Otimização.\n"
            "3. No Pré-dimensionamento, importe o perfil escolhido e gere as dimensões iniciais; "
            "o botão de envio leva a aeronave para Aeronave (3D) › Geometria.\n"
            "4. Em Aeronave (3D), as subabas estão por área: ajuste a Geometria e rode "
            "Aerodinâmica › Polar e estabilidade (a análise completa); as demais partem dela. "
            "Desempenho › Desempenho em voo calcula também peso e balanceamento, V-n, estabilidade "
            "dinâmica e autoridade de controle.\n"
            "5. Em Missão, decolagem e carga útil; em Validação, o CFD.\n"
            "6. Arquivo › Exportar relatório LaTeX junta tudo o que foi calculado.\n"
            "A barra no topo mostra sempre a aeronave e a pasta de perfis em uso."
        )).pack(anchor="w", padx=8, pady=6)
        self._refresh()

    def _refresh(self) -> None:
        for var, attr in self._status_vars:
            tab = getattr(self.app, attr, None)
            when = getattr(tab, "last_success_at", None)
            if hasattr(tab, "home_status"):
                var.set(tab.home_status())
            elif when:
                var.set("✓ calculado às " + time.strftime("%H:%M", time.localtime(when)))
            elif tab is not None and not hasattr(tab, "last_success_at"):
                var.set("ferramenta interativa")
            else:
                var.set("")
        if self.winfo_exists():
            self.after(2000, self._refresh)


def status_line(app: Any) -> str:
    """Texto da barra de estado do topo."""
    parts = []
    tab = getattr(app, "aircraft_tab", None)
    if tab is not None:
        plane = tab.aircraft
        file_var = getattr(tab, "plane_file", None)
        path = file_var.get().strip() if file_var is not None else ""
        parts.append(f"Aeronave: {plane.name}" + (f" ({Path(path).name})" if path else ""))
        folder = tab.folder_var.get()
        if folder:
            parts.append(f"Perfis 3D: {folder}")
    sel = getattr(app, "selection_tab", None)
    winner = _winner(getattr(sel, "last_result", None))
    if winner:
        parts.append(f"Perfil escolhido: {winner}")
    return "   ·   ".join(parts)


def _winner(result: Optional[Any]) -> str:
    if result is None:
        return ""
    for attr in ("winner", "best", "winners"):
        value = getattr(result, attr, None)
        if value:
            if isinstance(value, (list, tuple)):
                value = value[0]
            return str(getattr(value, "name", value))
    ranking = getattr(result, "ranking", None)
    try:
        return str(ranking[0].name) if ranking else ""
    except Exception:  # noqa: BLE001
        return ""

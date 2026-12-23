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



def when_text(when: float) -> str:
    """``às 14:32`` se foi hoje, ``em 14/12 15:30`` se foi antes (análises salvas com o projeto)."""
    t = time.localtime(when)
    if time.strftime("%Y%m%d", t) == time.strftime("%Y%m%d"):
        return "às " + time.strftime("%H:%M", t)
    return "em " + time.strftime("%d/%m %H:%M", t)

class ProjectPanel(ttk.LabelFrame):
    """Parâmetros do XFOIL, faixa de α e execução, compartilhados por todas as abas."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, text="Parâmetros do projeto (valem para todas as abas)")
        #: Chamado com o solver escolhido (a janela principal sincroniza a seleção e a otimização).
        self.on_solver_change: Optional[Callable[[str], None]] = None
        sv = ttk.LabelFrame(self, text="Solver principal das polares 2D")
        sv.pack(fill="x", padx=6, pady=4)
        self.solver = tk.StringVar(value="xfoil")
        ttk.Radiobutton(sv, text="XFOIL", value="xfoil", variable=self.solver,
                        command=self._solver_changed).grid(row=0, column=0, sticky="w", **PADDING)
        ttk.Radiobutton(sv, text="NeuralFoil (rede treinada no XFOIL, ~100× mais rápida)", value="neuralfoil",
                        variable=self.solver, command=self._solver_changed).grid(row=0, column=1, columnspan=2,
                                                                                 sticky="w", **PADDING)
        ttk.Label(sv, text="Tamanho da rede:").grid(row=1, column=0, sticky="w", **PADDING)
        self.model_size = tk.StringVar(value="xlarge")
        self.model_box = ttk.Combobox(sv, textvariable=self.model_size, state="readonly", width=10,
                                      values=("xxsmall", "xsmall", "small", "medium", "large", "xlarge",
                                              "xxlarge", "xxxlarge"))
        self.model_box.grid(row=1, column=1, sticky="w", **PADDING)
        self.solver_status = tk.StringVar(value="")
        self.solver_status_label = ttk.Label(sv, textvariable=self.solver_status, font=("", 8))
        self.solver_status_label.grid(row=1, column=2, sticky="w", **PADDING)
        ttk.Label(sv, text="Vale para a aeronave 3D (polar, estol, voo, decolagem), missão, sensibilidade, "
                           "winglet, hélice, esteira, charneira e flape. Mudar aqui muda também a seleção e a "
                           "otimização, que podem ser trocadas na própria aba. A comparação com o túnel e a do "
                           "CFD são sempre contra o XFOIL. NeuralFoil: sem Mach, erro de poucos % em CL e CD, "
                           "menos certo perto do estol.",
                  foreground="#666666", font=("", 8), wraplength=430, justify="left").grid(
            row=2, column=0, columnspan=3, sticky="w", padx=8, pady=(0, 4))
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

        fg = ttk.LabelFrame(self, text="Figuras dos relatórios")
        fg.pack(fill="x", padx=6, pady=4)
        self.fig_report = tk.BooleanVar(value=False)
        ttk.Checkbutton(fg, text="Padrão de relatório em todas as figuras gravadas (mesma largura, fonte e "
                                 "notação; cópia vetorial)", variable=self.fig_report).grid(
            row=0, column=0, columnspan=2, sticky="w", **PADDING)
        self.fig_width = LabeledEntry(fg, "Largura no documento [cm]", 15.0, "float", width=6)
        self.fig_size = LabeledEntry(fg, "Fonte dos eixos [pt]", 10.0, "float", width=6)
        self.fig_width.grid(row=1, column=0, sticky="ew")
        self.fig_size.grid(row=1, column=1, sticky="ew")
        self.fig_width.set_range(6, 20)
        self.fig_size.set_range(8, 12)
        row = ttk.Frame(fg)
        row.grid(row=2, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Label(row, text="Fonte:").pack(side="left")
        self.fig_family = tk.StringVar(value="serif")
        ttk.Combobox(row, textvariable=self.fig_family, values=["serif", "sans-serif"], state="readonly",
                     width=10).pack(side="left", padx=(4, 12))
        ttk.Label(row, text="Formatos:").pack(side="left")
        self.fig_formats = {ext: tk.BooleanVar(value=ext in ("png", "pdf")) for ext in ("png", "pdf", "svg")}
        for ext, var in self.fig_formats.items():
            ttk.Checkbutton(row, text=ext.upper(), variable=var).pack(side="left", padx=2)
        self.fig_math = tk.BooleanVar(value=True)
        ttk.Checkbutton(fg, text="Rótulos em notação matemática (CL → C_L, alpha → α, CLmax → C_L,max)",
                        variable=self.fig_math).grid(row=3, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(fg, text="Fontes no tamanho real quando a figura entra no documento com a largura acima "
                           "(no LaTeX: \\includegraphics[width=15cm]{…}). O PDF é vetorial: use ele no LaTeX.",
                  foreground="#666666", font=("", 8), wraplength=430, justify="left").grid(
            row=4, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 4))

    def _solver_changed(self, notify: bool = True) -> None:
        neural = self.solver.get() == "neuralfoil"
        self.model_box.configure(state="readonly" if neural else "disabled")
        if neural:
            from xfoil.neuralfoil_runner import neuralfoil_available

            ok, msg = neuralfoil_available()
            self.solver_status.set(f"✓ {msg}" if ok else f"⚠ {msg}")
            try:
                self.solver_status_label.configure(foreground="" if ok else "#B35400")
            except tk.TclError:
                pass
        else:
            self.solver_status.set("")
        if notify and self.on_solver_change is not None:
            self.on_solver_change(self.solver.get())

    def apply(self, config: AppConfig) -> None:
        config.project.solver = self.solver.get()
        if self.solver.get() == "neuralfoil":
            config.neuralfoil.model_size = self.model_size.get()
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
        f = config.figures
        f.report_style = bool(self.fig_report.get())
        f.width_cm = self.fig_width.get(f.width_cm)
        f.font_size = self.fig_size.get(f.font_size)
        f.font_family = self.fig_family.get()
        f.formats = [ext for ext, var in self.fig_formats.items() if var.get()] or ["png"]
        f.math_labels = bool(self.fig_math.get())
        from plots.style import configure_figures

        configure_figures(f)

    def load(self, config: AppConfig) -> None:
        self.solver.set(getattr(config.project, "solver", "xfoil") or "xfoil")
        self.model_size.set(config.neuralfoil.model_size or "xlarge")
        self._solver_changed(notify=False)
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
        f = config.figures
        self.fig_report.set(f.report_style)
        self.fig_width.set(f.width_cm)
        self.fig_size.set(f.font_size)
        self.fig_family.set(f.font_family)
        for ext, var in self.fig_formats.items():
            var.set(ext in f.formats)
        self.fig_math.set(f.math_labels)
        from plots.style import configure_figures

        configure_figures(f)

    def summary(self) -> str:
        def g(entry, default):
            try:
                return entry.get(default)
            except Exception:  # noqa: BLE001
                return default
        solver = "NeuralFoil" if self.solver.get() == "neuralfoil" else "XFOIL"
        return (f"{solver} · Re 2D {g(self.reynolds, 0):,.0f} · Ncrit {g(self.ncrit, 0):g} · "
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

        self._status_vars: List[Tuple[tk.StringVar, str, ttk.Label]] = []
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
                    lab = ttk.Label(cell, textvariable=var, font=("", 8))
                    lab.pack(anchor="w")
                    self._status_vars.append((var, attr, lab))
                row += (len(entries) + 2) // 3

        right_scroll = ScrollableFrame(self)
        right_scroll.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=10, pady=12)
        right = right_scroll.inner
        proj = ttk.LabelFrame(right, text="Projeto")
        proj.pack(fill="x", pady=(0, 8))
        btns = ttk.Frame(proj)
        btns.pack(fill="x", padx=6, pady=4)
        ttk.Button(btns, text="Novo projeto (assistente)…", command=app.new_project).pack(side="left")
        ttk.Button(btns, text="Abrir…", command=app.load_configuration).pack(side="left", padx=4)
        ttk.Button(btns, text="Salvar", command=app.save_project).pack(side="left")
        ttk.Button(btns, text="Ambiente…", command=app.show_environment).pack(side="right")
        qrow = ttk.Frame(proj)
        qrow.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Label(qrow, text="Qualidade das análises:").pack(side="left")
        from core.project import QUALITY_LEVELS, QUALITY_TEXT

        self.quality = tk.StringVar(value="")
        for level in QUALITY_LEVELS:
            ttk.Radiobutton(qrow, text=level, value=level, variable=self.quality,
                            command=lambda lv=level: app.apply_quality(lv)).pack(side="left", padx=3)
        self.quality_text = tk.StringVar(value="")
        ttk.Label(proj, textvariable=self.quality_text, foreground="#666666", font=("", 8), wraplength=420,
                  justify="left").pack(anchor="w", padx=8)
        self._quality_help = QUALITY_TEXT
        self.next_step = tk.StringVar(value="")
        nrow = ttk.Frame(proj)
        nrow.pack(fill="x", padx=6, pady=(4, 6))
        ttk.Label(nrow, textvariable=self.next_step, font=("", 9, "bold"), wraplength=330,
                  justify="left").pack(side="left")
        self._next_attr = ""
        ttk.Button(nrow, text="Ir", width=5, command=lambda: self._next_attr and self.goto(self._next_attr)).pack(
            side="right")
        ttk.Button(proj, text="⚙  Parâmetros do projeto (XFOIL, faixa de α, figuras)…",
                   command=app.show_project).pack(anchor="w", padx=6, pady=(0, 6))
        tips = ttk.LabelFrame(right, text="Primeiros passos")
        tips.pack(fill="x", pady=10)
        ttk.Label(tips, justify="left", wraplength=420, text=(
            "0. Comece por Novo projeto (assistente): ele preenche missão, Reynolds, pista e qualidade.\n"
            "1. Em ⚙ Parâmetros do projeto ficam o XFOIL e a faixa de α (valem para todas as abas).\n"
            "2. A barra à esquerda segue o projeto de cima para baixo; ✓ = calculado, ⚠ = desatualizado, "
            "○ = pendente.\n"
            "3. Em cada aba: ajuste o que aparece aberto e clique em ▶ Rodar no topo. As caixas com ▸ "
            "são ajuste fino; clique no título para abrir.\n"
            "4. Abas de um perfil só (editor, flape, túnel, escoamento 2D) já abrem com o último perfil "
            "escolhido ou gerado; as da aeronave mostram o resumo da aeronave.\n"
            "5. Arquivo › Relatório consolidado do projeto junta tudo o que foi calculado.\n"
            "Exibir › Modo avançado abre todas as caixas de ajuste fino. F1 abre o manual da aba atual."
        )).pack(anchor="w", padx=8, pady=6)
        self._refresh()

    #: Caminho principal do projeto, para sugerir o próximo passo.
    FLOW = (("selection_tab", "1 · Perfil (2D) › Seleção (TOPSIS)"),
            ("design_tab", "2 · Pré-dimensionamento"),
            ("aircraft_tab", "3 · Aeronave (3D) › Aerodinâmica › Polar e estabilidade"),
            ("flight_tab", "3 · Aeronave (3D) › Desempenho em voo"),
            ("mission_tab", "4 · Missão › Carga útil"))

    def _state(self, attr: str) -> Tuple[str, str]:
        """``(texto, cor)`` do estado de uma subaba."""
        from gui.active_profile import DEPENDS_ON_PROFILE

        tab = getattr(self.app, attr, None)
        when = getattr(tab, "last_success_at", None)
        active = getattr(self.app, "active", None)
        if hasattr(tab, "home_status"):
            return tab.home_status(), "#666666"
        if when:
            if active is not None and attr in DEPENDS_ON_PROFILE and active.is_stale(tab):
                return "⚠ desatualizado: o perfil ativo mudou", "#B35400"
            return "✓ calculado " + when_text(when), "#1F5FA6"
        if tab is not None and not hasattr(tab, "last_success_at"):
            return "ferramenta interativa", "#666666"
        return "○ pendente", "#888888"

    def _refresh(self) -> None:
        for var, attr, lab in self._status_vars:
            text, color = self._state(attr)
            var.set(text)
            try:
                lab.configure(foreground=color)
            except tk.TclError:
                pass
        try:
            from core.project import detect_quality

            q = detect_quality(self.app.app_config)
            self.quality.set(q)
            self.quality_text.set(self._quality_help.get(q, "Valores próprios (nenhum preset bate exatamente)."))
            active = getattr(self.app, "active", None)
            if active is not None and not active.spec and getattr(self.app.selection_tab, "last_result", None) \
                    is None:
                self._next_attr = "selection_tab"
                self.next_step.set("Próximo passo: rode a Seleção (TOPSIS) para escolher o perfil.")
            else:
                pending = next(((a, label) for a, label in self.FLOW
                                if self._state(a)[0].startswith(("○", "⚠"))), None)
                if pending:
                    self._next_attr = pending[0]
                    self.next_step.set(f"Próximo passo sugerido: {pending[1]}.")
                else:
                    self._next_attr = ""
                    self.next_step.set("Caminho principal completo. Arquivo › Relatório consolidado (Ctrl+Shift+E) junta tudo.")
        except Exception:  # noqa: BLE001
            pass
        if self.winfo_exists():
            self.after(2000, self._refresh)


def status_line(app: Any) -> str:
    """Texto da barra de estado do topo."""
    parts = []
    solver = getattr(getattr(app.app_config, "project", None), "solver", "xfoil")
    parts.append("Solver: " + ("NeuralFoil" if solver == "neuralfoil" else "XFOIL"))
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

"""Aba da aeronave completa: editor de seções, análise 3D e carga útil."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

from aircraft.geometry import (
    SURFACE_HTAIL,
    SURFACE_KINDS,
    SURFACE_VTAIL,
    SURFACE_WING,
    Aircraft,
    ControlSurface,
    GeometryError,
    LiftingSurface,
    Section,
    example_aircraft,
)
from core.config import AppConfig
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry, set_branch_enabled
from pipelines.aircraft import AircraftPipelineResult, run_aircraft
from pipelines.context import RunContext
from gui.material_editor import MaterialEditor
from structure.materials import (
    MATERIALS,
    get_material,
    resolve_catalog,
    summary_line,
)

logger = get_logger(__name__)


class AircraftTab(BaseTab):
    """Interface do módulo de aeronave completa."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        self.aircraft: Aircraft = example_aircraft()
        self.surface_index = 0
        super().__init__(master, app, "Aeronave completa", "profiles_aircraft")

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Editor de seções, desenho da planta e parâmetros da análise."""
        self._build_file_box(parent)
        self._build_surface_box(parent)
        self._build_section_editor(parent)
        self._build_control_editor(parent)
        self._build_planform(parent)
        self._build_analysis_box(parent)
        self._build_structure_box(parent)
        self._build_takeoff_box(parent)
        self._refresh_all()

    # -- arquivo ------------------------------------------------------- #
    def _build_file_box(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Aeronave")
        box.pack(fill="x", padx=6, pady=6)

        self.plane_file = tk.StringVar(value="config/aeronave.yaml")
        ttk.Entry(box, textvariable=self.plane_file).grid(
            row=0, column=0, columnspan=2, sticky="ew", **PADDING
        )
        ttk.Button(box, text="Abrir…", command=self._open_plane).grid(
            row=0, column=2, sticky="w", **PADDING
        )
        ttk.Button(box, text="Salvar", command=self._save_plane).grid(
            row=0, column=3, sticky="w", **PADDING
        )
        ttk.Button(
            box, text="Importar do XFLR5…", command=self._import_xflr5
        ).grid(row=1, column=0, sticky="w", **PADDING)
        ttk.Button(box, text="Exemplo", command=self._load_example).grid(
            row=1, column=1, sticky="w", **PADDING
        )

        self.plane_info = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.plane_info, foreground="#B8860B",
                  font=("", 8)).grid(row=2, column=0, columnspan=4, sticky="w", padx=6)
        box.columnconfigure(0, weight=1)

    # -- superfície ----------------------------------------------------- #
    def _build_surface_box(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Superfície")
        box.pack(fill="x", padx=6, pady=6)

        self.surface_combo = ttk.Combobox(box, state="readonly", width=26)
        self.surface_combo.grid(row=0, column=0, sticky="w", **PADDING)
        self.surface_combo.bind("<<ComboboxSelected>>", self._on_surface_change)

        ttk.Button(box, text="+ superfície", command=self._add_surface).grid(
            row=0, column=1, sticky="w", **PADDING
        )
        ttk.Button(box, text="− superfície", command=self._remove_surface).grid(
            row=0, column=2, sticky="w", **PADDING
        )

        self.surface_kind = tk.StringVar(value=SURFACE_WING)
        ttk.Label(box, text="Tipo:").grid(row=1, column=0, sticky="e", padx=4)
        ttk.Combobox(
            box, textvariable=self.surface_kind, values=list(SURFACE_KINDS),
            state="readonly", width=10,
        ).grid(row=1, column=1, sticky="w", **PADDING)

        self.surface_incidence = LabeledEntry(box, "Incidência [°]", 0.0, "float", width=8)
        self.surface_x = LabeledEntry(box, "Posição x [m]", 0.0, "float", width=8)
        self.surface_z = LabeledEntry(box, "Posição z [m]", 0.0, "float", width=8)
        self.surface_incidence.grid(row=2, column=0, sticky="ew")
        self.surface_x.grid(row=2, column=1, sticky="ew")
        self.surface_z.grid(row=2, column=2, sticky="ew")

        self.n_span = LabeledEntry(box, "Faixas na envergadura", 16, "int", width=8)
        self.n_chord = LabeledEntry(box, "Painéis na corda", 6, "int", width=8)
        self.n_span.grid(row=3, column=0, sticky="ew")
        self.n_chord.grid(row=3, column=1, sticky="ew")

        self.symmetric = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Simétrica", variable=self.symmetric).grid(
            row=3, column=2, sticky="w", **PADDING
        )
        ttk.Button(box, text="Aplicar à superfície", command=self._apply_surface).grid(
            row=4, column=0, sticky="w", **PADDING
        )
        self.surface_tilt = LabeledEntry(
            box, "Inclinação (só vertical) [°]", 0.0, "float", width=8,
        )
        self.surface_tilt.grid(row=4, column=1, columnspan=2, sticky="ew")
        for column in range(4):
            box.columnconfigure(column, weight=1)

    # -- seções ---------------------------------------------------------- #
    def _build_section_editor(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Seções da superfície")
        box.pack(fill="both", expand=True, padx=6, pady=6)

        columns = ("y", "corda", "offset", "torcao", "diedro", "perfil")
        self.sections = ttk.Treeview(box, columns=columns, show="headings", height=6)
        for column, text, width in (
            ("y", "y [m]", 70), ("corda", "corda [m]", 80),
            ("offset", "recuo [m]", 80), ("torcao", "torção [°]", 80),
            ("diedro", "diedro [°]", 80), ("perfil", "perfil", 130),
        ):
            self.sections.heading(column, text=text)
            self.sections.column(column, width=width, anchor="w")
        self.sections.grid(row=0, column=0, columnspan=6, sticky="nsew", **PADDING)
        self.sections.bind("<<TreeviewSelect>>", self._on_section_select)

        self.section_y = LabeledEntry(box, "y [m]", 0.0, "float", width=8)
        self.section_chord = LabeledEntry(box, "corda [m]", 0.3, "float", width=8)
        self.section_offset = LabeledEntry(box, "recuo [m]", 0.0, "float", width=8)
        self.section_twist = LabeledEntry(box, "torção [°]", 0.0, "float", width=8)
        self.section_dihedral = LabeledEntry(box, "diedro [°]", 0.0, "float", width=8)
        self.section_y.grid(row=1, column=0, sticky="ew")
        self.section_chord.grid(row=1, column=1, sticky="ew")
        self.section_offset.grid(row=1, column=2, sticky="ew")
        self.section_twist.grid(row=1, column=3, sticky="ew")
        self.section_dihedral.grid(row=1, column=4, sticky="ew")

        ttk.Label(box, text="Perfil:").grid(row=2, column=0, sticky="e", padx=4)
        self.section_airfoil = tk.StringVar(value="")
        self.airfoil_combo = ttk.Combobox(box, textvariable=self.section_airfoil, width=22)
        self.airfoil_combo.grid(row=2, column=1, columnspan=2, sticky="ew", **PADDING)
        ttk.Button(box, text="Atualizar lista", command=self._refresh_airfoils).grid(
            row=2, column=3, sticky="w", **PADDING
        )

        ttk.Button(box, text="+ seção", command=self._add_section).grid(
            row=3, column=0, sticky="w", **PADDING
        )
        ttk.Button(box, text="Aplicar", command=self._apply_section).grid(
            row=3, column=1, sticky="w", **PADDING
        )
        ttk.Button(box, text="− seção", command=self._remove_section).grid(
            row=3, column=2, sticky="w", **PADDING
        )

        ttk.Label(
            box,
            text="A geometria entre duas seções é interpolada linearmente, e o perfil "
                 "de uma nervura intermediária é a mistura dos dois perfis vizinhos — "
                 "que é o que a asa construída faz.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=4, column=0, columnspan=6, sticky="w", padx=6)

        box.rowconfigure(0, weight=1)
        for column in range(6):
            box.columnconfigure(column, weight=1)

    # -- comandos --------------------------------------------------------- #
    def _build_control_editor(self, parent: ttk.Frame) -> None:
        """Comandos articulados da superfície selecionada."""
        box = ttk.LabelFrame(parent, text="Comandos da superfície")
        box.pack(fill="both", expand=True, padx=6, pady=6)

        columns = ("nome", "dobradica", "inicio", "fim", "anti", "curso")
        self.controls = ttk.Treeview(
            box, columns=columns, show="headings", height=4
        )
        for column, text, width in (
            ("nome", "comando", 130), ("dobradica", "dobradiça x/c", 100),
            ("inicio", "y inicial [m]", 100), ("fim", "y final [m]", 100),
            ("anti", "antissimétrico", 110), ("curso", "curso [°]", 80),
        ):
            self.controls.heading(column, text=text)
            self.controls.column(column, width=width, anchor="w")
        self.controls.grid(row=0, column=0, columnspan=6, sticky="nsew", **PADDING)
        self.controls.bind("<<TreeviewSelect>>", self._on_control_select)

        self.control_name = LabeledEntry(box, "nome", "profundor", "str", width=14)
        self.control_hinge = LabeledEntry(
            box, "dobradiça x/c", 0.75, "float", width=8,
            tooltip="0,75 articula o quarto de trás da corda",
        )
        self.control_start = LabeledEntry(box, "y inicial [m]", 0.0, "float", width=8)
        self.control_end = LabeledEntry(box, "y final [m]", 0.3, "float", width=8)
        self.control_limit = LabeledEntry(box, "curso [°]", 20.0, "float", width=8)
        self.control_name.grid(row=1, column=0, sticky="ew")
        self.control_hinge.grid(row=1, column=1, sticky="ew")
        self.control_start.grid(row=1, column=2, sticky="ew")
        self.control_end.grid(row=1, column=3, sticky="ew")
        self.control_limit.grid(row=1, column=4, sticky="ew")

        self.control_anti = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box, text="Antissimétrico (aileron)", variable=self.control_anti
        ).grid(row=2, column=0, columnspan=2, sticky="w", **PADDING)
        self.control_gain = LabeledEntry(
            box, "ganho", 1.0, "float", width=8,
            tooltip="Multiplica a deflexão. Negativo inverte o sentido nesta "
                    "superfície — é assim que se monta um elevon",
        )
        self.control_gain.grid(row=2, column=2, sticky="ew")

        ttk.Button(box, text="+ comando", command=self._add_control).grid(
            row=3, column=0, sticky="w", **PADDING
        )
        ttk.Button(box, text="Aplicar", command=self._apply_control).grid(
            row=3, column=1, sticky="w", **PADDING
        )
        ttk.Button(box, text="− comando", command=self._remove_control).grid(
            row=3, column=2, sticky="w", **PADDING
        )

        ttk.Label(
            box,
            text="Comandos com o mesmo nome, ainda que em superfícies diferentes, "
                 "defletem juntos — é assim que se modela um elevon presente nas "
                 "duas semiasas ou um leme repartido entre dois endplates. "
                 "Positivo é bordo de fuga para baixo na horizontal e para a "
                 "direita na vertical.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=4, column=0, columnspan=6, sticky="w", padx=6)

        box.rowconfigure(0, weight=1)
        for column in range(6):
            box.columnconfigure(column, weight=1)

    def _refresh_trim_options(self) -> None:
        """Preenche o seletor de comando de trimagem com os que existem."""
        nomes = sorted(
            {c.name for s in self.aircraft.surfaces for c in s.controls}
        )
        valores = ["(nenhum)", "(automático)"] + nomes
        self.trim_combo.configure(values=valores)
        if self.trim_control.get() not in valores:
            self.trim_control.set("(nenhum)")

    def _refresh_controls(self) -> None:
        """Repopula a lista de comandos da superfície selecionada."""
        self.controls.delete(*self.controls.get_children())
        surface = self._current_surface()
        if surface is None:
            return
        for control in surface.controls:
            self.controls.insert(
                "", "end",
                values=(
                    control.name,
                    f"{control.hinge_chord:.2f}",
                    f"{control.y_start:.3f}",
                    f"{control.y_end:.3f}",
                    "sim" if control.antisymmetric else "não",
                    f"{control.max_deflection:.0f}",
                ),
            )

    def _selected_control(self) -> Optional[int]:
        """Índice do comando selecionado na lista."""
        selection = self.controls.selection()
        if not selection:
            return None
        return self.controls.index(selection[0])

    def _on_control_select(self, _event=None) -> None:
        surface = self._current_surface()
        index = self._selected_control()
        if surface is None or index is None or index >= len(surface.controls):
            return
        control = surface.controls[index]
        self.control_name.set(control.name)
        self.control_hinge.set(control.hinge_chord)
        self.control_start.set(control.y_start)
        self.control_end.set(control.y_end)
        self.control_limit.set(control.max_deflection)
        self.control_gain.set(control.gain)
        self.control_anti.set(bool(control.antisymmetric))

    def _control_from_fields(self) -> ControlSurface:
        """Monta um comando a partir dos campos da interface."""
        return ControlSurface(
            name=self.control_name.get("comando").strip() or "comando",
            hinge_chord=self.control_hinge.get(0.75),
            y_start=self.control_start.get(0.0),
            y_end=self.control_end.get(0.3),
            antisymmetric=bool(self.control_anti.get()),
            gain=self.control_gain.get(1.0),
            max_deflection=self.control_limit.get(20.0),
        )

    def _add_control(self) -> None:
        surface = self._current_surface()
        if surface is None:
            return
        surface.controls.append(self._control_from_fields())
        self._commit_controls(surface)

    def _apply_control(self) -> None:
        surface = self._current_surface()
        index = self._selected_control()
        if surface is None or index is None or index >= len(surface.controls):
            messagebox.showinfo("Comando", "Selecione um comando na lista.")
            return
        surface.controls[index] = self._control_from_fields()
        self._commit_controls(surface)

    def _remove_control(self) -> None:
        surface = self._current_surface()
        index = self._selected_control()
        if surface is None or index is None or index >= len(surface.controls):
            return
        surface.controls.pop(index)
        self._commit_controls(surface)

    def _commit_controls(self, surface) -> None:
        """Valida a geometria e recarrega a lista, desfazendo se inválida.

        Validar aqui, e não na hora de rodar, faz o erro aparecer junto do
        campo que o causou — um trecho que sai da envergadura ou dois comandos
        sobrepostos são erros de digitação, e o lugar de avisar é agora.
        """
        backup = list(surface.controls)
        try:
            self.aircraft.validate()
        except GeometryError as error:
            surface.controls = backup[:-1] if backup else []
            messagebox.showerror("Comando", str(error))
        self._refresh_controls()
        self._refresh_trim_options()
        self._draw_planform()

    # -- planta ---------------------------------------------------------- #
    def _build_planform(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Planta")
        box.pack(fill="x", padx=6, pady=6)
        self.canvas = tk.Canvas(box, height=190, background="#FFFFFF",
                                highlightthickness=1, highlightbackground="#CCCCCC")
        self.canvas.pack(fill="x", padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._draw_planform())

    # -- análise --------------------------------------------------------- #
    def _build_analysis_box(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Análise 3D")
        box.pack(fill="x", padx=6, pady=6)

        self.cg_x = LabeledEntry(box, "CG em x [m]", 0.09, "float", width=8)
        self.empty_mass = LabeledEntry(box, "Massa vazia [kg]", 3.0, "float", width=8)
        self.cg_x.grid(row=0, column=0, sticky="ew")
        self.empty_mass.grid(row=0, column=1, sticky="ew")

        self.velocity = LabeledEntry(
            box, "Velocidade de referência [m/s]", 14.0, "float", width=8,
            tooltip="Define o Reynolds local de cada faixa, pela corda local",
        )
        self.n_reynolds = LabeledEntry(box, "Níveis de Reynolds", 3, "int", width=8)
        self.velocity.grid(row=1, column=0, sticky="ew")
        self.n_reynolds.grid(row=1, column=1, sticky="ew")

        self.alpha3d_min = LabeledEntry(box, "α inicial [°]", -4.0, "float", width=8)
        self.alpha3d_max = LabeledEntry(box, "α final [°]", 16.0, "float", width=8)
        self.alpha3d_step = LabeledEntry(box, "passo de α [°]", 1.0, "float", width=8)
        self.alpha3d_min.grid(row=2, column=0, sticky="ew")
        self.alpha3d_max.grid(row=2, column=1, sticky="ew")
        self.alpha3d_step.grid(row=2, column=2, sticky="ew")

        ttk.Label(box, text="Trimar a polar com o comando:").grid(
            row=3, column=0, sticky="w", **PADDING
        )
        self.trim_control = tk.StringVar(value="(nenhum)")
        self.trim_combo = ttk.Combobox(
            box, textvariable=self.trim_control, state="readonly", width=18
        )
        self.trim_combo.grid(row=3, column=1, sticky="ew", **PADDING)
        ttk.Label(
            box,
            text="Cada ponto da polar sai equilibrado, com a deflexão que o "
                 "equilíbrio exige já incluída no CL e no arrasto.",
            foreground="#666666", font=("", 8), wraplength=340, justify="left",
        ).grid(row=3, column=2, sticky="w", padx=6)

        self.beta_max = LabeledEntry(
            box, "Derrapagem máxima [°]", 15.0, "float", width=8,
            tooltip="Varredura látero-direcional: mostra até onde a derivada "
                    "descreve a curva. Zero deixa só as derivadas.",
        )
        self.beta_step = LabeledEntry(
            box, "passo de β [°]", 2.5, "float", width=8
        )
        self.beta_max.grid(row=4, column=0, sticky="ew")
        self.beta_step.grid(row=4, column=1, sticky="ew")

        self.viscous = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            box, text="Acoplar as polares do XFOIL faixa a faixa", variable=self.viscous
        ).grid(row=5, column=0, columnspan=3, sticky="w", **PADDING)
        self.nonlinear = tk.BooleanVar(value=True)
        chk = ttk.Checkbutton(
            box, text="Sustentação não linear (estol se espalhando)", variable=self.nonlinear
        )
        chk.grid(row=5, column=3, columnspan=2, sticky="w", **PADDING)
        try:
            from gui.widgets import _attach_tooltip
            _attach_tooltip(chk, "Corrige a torção de cada faixa até o cl do VLM bater com o cl "
                                 "viscoso da polar no ângulo efetivo (van Dam). A curva de CL "
                                 "curva perto do estol e o CLmax sai do estol se espalhando. "
                                 "Desligue para comparar com o VLM2 do XFLR5, que é linear.")
        except Exception:  # noqa: BLE001
            pass

        self.with_payload = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            box, text="Calcular a carga útil com a polar 3D", variable=self.with_payload
        ).grid(row=6, column=0, columnspan=3, sticky="w", **PADDING)

        self.optimize_config = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box, text="Otimizar a configuração (torções, cordas, profundor)",
            variable=self.optimize_config,
        ).grid(row=7, column=0, columnspan=2, sticky="w", **PADDING)
        self.opt_iterations = LabeledEntry(box, "Gerações da busca", 20, "int", width=8)
        self.opt_iterations.grid(row=7, column=2, sticky="ew")

        ttk.Label(
            box,
            text="Sem acoplamento viscoso a análise é quase instantânea, mas não tem "
                 "arrasto de perfil nem detecção de estol — serve para conferir a "
                 "geometria, não para decidir projeto.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=8, column=0, columnspan=3, sticky="w", padx=6)

        wake_row = ttk.Frame(box)
        wake_row.grid(row=9, column=0, columnspan=4, sticky="w", **PADDING)
        self.wake_button = ttk.Button(
            wake_row, text="Esteira × profundor (VLM rápido)…",
            command=self._quick_tail_wake,
        )
        self.wake_button.pack(side="left")
        ttk.Button(
            wake_row, text="Winglet / endplate…", command=self._open_winglet_dialog,
        ).pack(side="left", padx=(6, 0))
        ttk.Label(
            wake_row,
            text="downwash, dε/dα, eficiência e posição do profundor em relação à "
                 "esteira, com estudo de altura e braço; a análise completa inclui "
                 "isto com a correção viscosa",
            foreground="#666666", font=("", 8), wraplength=420, justify="left",
        ).pack(side="left", padx=8)
        for column in range(3):
            box.columnconfigure(column, weight=1)

    # -- winglet / endplate ---------------------------------------------- #
    def _open_winglet_dialog(self) -> None:
        """Janela de configuração do otimizador de winglets."""
        from aircraft.winglet import OBJECTIVE_LABEL

        cfg = self.app.app_config.performance.winglet
        win = tk.Toplevel(self)
        win.title("Otimizador de winglet / endplate")
        win.transient(self.winfo_toplevel())
        frame = ttk.Frame(win, padding=8)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Objetivo").grid(row=0, column=0, sticky="w", **PADDING)
        labels = list(OBJECTIVE_LABEL.values())
        keys = list(OBJECTIVE_LABEL.keys())
        objective = tk.StringVar(value=OBJECTIVE_LABEL.get(cfg.objective, labels[0]))
        ttk.Combobox(frame, textvariable=objective, values=labels, state="readonly", width=52).grid(
            row=0, column=1, columnspan=4, sticky="ew", **PADDING)

        ttk.Label(frame, text="Tipo e posição").grid(row=1, column=0, sticky="nw", **PADDING)
        choice = ttk.Frame(frame)
        choice.grid(row=1, column=1, columnspan=4, sticky="w")
        family_vars = {}
        for k, (key, text) in enumerate((("winglet", "Winglet (inclinação para fora livre)"),
                                         ("endplate", "Endplate (perpendicular à asa)"))):
            family_vars[key] = tk.BooleanVar(value=key in cfg.families)
            ttk.Checkbutton(choice, text=text, variable=family_vars[key]).grid(
                row=0, column=k, sticky="w", **PADDING)
        layout_row = ttk.Frame(choice)
        layout_row.grid(row=1, column=0, columnspan=2, sticky="w")
        layout_vars = {}
        for k, (key, text) in enumerate((("up", "acima da asa"), ("down", "abaixo"), ("both", "acima e abaixo"))):
            layout_vars[key] = tk.BooleanVar(value=key in cfg.layouts)
            ttk.Checkbutton(layout_row, text=text, variable=layout_vars[key]).pack(side="left", padx=6)

        entries = {}

        def field(row, col, label, attr, value, width=8):
            ttk.Label(frame, text=label).grid(row=row, column=col, sticky="w", **PADDING)
            var = tk.StringVar(value=str(value))
            ttk.Entry(frame, textvariable=var, width=width).grid(row=row, column=col + 1, sticky="w", **PADDING)
            entries[attr] = var

        field(2, 0, "CL de projeto", "design_cl", cfg.design_cl)
        field(2, 2, "α de projeto (obj. CL) [°]", "design_alpha", cfg.design_alpha)
        field(3, 0, "Perfil do winglet", "airfoil", cfg.airfoil, 12)
        field(3, 2, "Pesos Cn_β, Cl_β, Cy_β", "lateral_weights",
              ", ".join(f"{w:g}" for w in cfg.lateral_weights), 12)

        ttk.Separator(frame).grid(row=4, column=0, columnspan=5, sticky="ew", pady=4)
        ttk.Label(frame, text="Faixa de cada variável", font=("", 9, "bold")).grid(
            row=5, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(frame, text="mínimo").grid(row=5, column=1, sticky="w")
        ttk.Label(frame, text="máximo").grid(row=5, column=2, sticky="w")
        ranges = (
            ("Altura do winglet (ao longo dele) [m]", "height_range"),
            ("Inferior / superior (acima e abaixo)", "lower_ratio_range"),
            ("Corda na base / corda da ponta", "root_chord_range"),
            ("Afilamento (topo / base)", "taper_range"),
            ("Enflechamento do BA [°]", "sweep_range"),
            ("Inclinação para fora, só winglet (cant) [°]", "cant_range"),
            ("Toe-out (BA para fora) [°]", "toe_range"),
            ("Posição na corda (0 = BA, 1 = BF)", "x_position_range"),
        )
        range_vars = {}
        for k, (text, attr) in enumerate(ranges):
            ttk.Label(frame, text=text).grid(row=6 + k, column=0, sticky="w", **PADDING)
            lo, hi = getattr(cfg, attr)
            pair = (tk.StringVar(value=f"{lo:g}"), tk.StringVar(value=f"{hi:g}"))
            ttk.Entry(frame, textvariable=pair[0], width=8).grid(row=6 + k, column=1, sticky="w", **PADDING)
            ttk.Entry(frame, textvariable=pair[1], width=8).grid(row=6 + k, column=2, sticky="w", **PADDING)
            range_vars[attr] = pair

        row = 6 + len(ranges)
        ttk.Separator(frame).grid(row=row, column=0, columnspan=5, sticky="ew", pady=4)
        ttk.Label(frame, text="Restrições (0 desativa)", font=("", 9, "bold")).grid(
            row=row + 1, column=0, sticky="w", **PADDING)
        field(row + 2, 0, "Envergadura total máxima [m]", "max_span_m", cfg.max_span_m)
        field(row + 2, 2, "Aumento máx. de CD (obj. não de arrasto) [%]", "max_cd_increase",
              100 * cfg.max_cd_increase)
        field(row + 3, 0, "Altura máx. acima da ponta [m]", "max_height_up_m", cfg.max_height_up_m)
        field(row + 3, 2, "Aumento máx. do momento fletor na raiz [%]", "max_rbm_increase",
              100 * cfg.max_rbm_increase)
        field(row + 4, 0, "Altura máx. abaixo da ponta [m]", "max_height_down_m", cfg.max_height_down_m)
        field(row + 5, 0, "Cn_β mínimo (obj. laterais; −1 desativa)", "min_cn_beta", cfg.min_cn_beta)
        field(row + 5, 2, "Cl_β máximo (obj. laterais; 1 desativa)", "max_cl_beta", cfg.max_cl_beta)

        ttk.Separator(frame).grid(row=row + 6, column=0, columnspan=5, sticky="ew", pady=4)
        field(row + 7, 0, "Formatos sorteados", "samples", cfg.samples)
        field(row + 7, 2, "Refinos por candidato", "refine_iterations", cfg.refine_iterations)
        field(row + 8, 0, "Candidatos refinados", "refine_top", cfg.refine_top)
        field(row + 8, 2, "Faixas no winglet", "n_span", cfg.n_span)
        ttk.Label(
            frame,
            text="Usa os perfis da pasta e as polares do XFOIL (asa e winglet); o arrasto de perfil do "
                 "winglet entra na conta. Comparação no mesmo CL e com a área da asa como referência.",
            foreground="#666666", font=("", 8), wraplength=620, justify="left",
        ).grid(row=row + 9, column=0, columnspan=5, sticky="w", padx=6)

        def run() -> None:
            try:
                new = copy.deepcopy(cfg)
                new.objective = keys[labels.index(objective.get())]
                new.layouts = [k for k, v in layout_vars.items() if v.get()]
                new.families = [k for k, v in family_vars.items() if v.get()]
                for attr, var in entries.items():
                    text = var.get().strip()
                    if attr == "airfoil":
                        new.airfoil = text
                    elif attr == "lateral_weights":
                        new.lateral_weights = [float(x) for x in text.replace(";", ",").split(",")]
                    elif attr in ("samples", "refine_iterations", "refine_top", "n_span"):
                        setattr(new, attr, int(float(text)))
                    elif attr in ("max_cd_increase", "max_rbm_increase"):
                        setattr(new, attr, float(text.replace(",", ".")) / 100.0)
                    else:
                        setattr(new, attr, float(text.replace(",", ".")))
                for attr, (lo, hi) in range_vars.items():
                    setattr(new, attr, [float(lo.get().replace(",", ".")), float(hi.get().replace(",", "."))])
                new.validate()
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Winglet", f"Valor inválido: {exc}", parent=win)
                return
            self.app.app_config.performance.winglet = new
            win.destroy()
            self._mode = "winglet"
            self.start()
            if not (self._thread and self._thread.is_alive()):
                self._mode = "aircraft"

        buttons = ttk.Frame(frame)
        buttons.grid(row=row + 10, column=0, columnspan=5, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Otimizar", command=run).pack(side="right", padx=4)
        ttk.Button(buttons, text="Fechar", command=win.destroy).pack(side="right")

    def _winglet_done(self, result) -> None:
        study = result.study
        self.tree.delete(*self.tree.get_children())
        if study is None:
            return
        for key, value in study.summary().items():
            self.tree.insert("", "end", values=(key, _fmt(value)))
        for warning in study.warnings:
            self.tree.insert("", "end", values=("atenção", warning[:80]))
        if study.best is not None:
            self._show_winglet_results(result)

    def _show_winglet_results(self, result) -> None:
        """Janela com o formato e a comparação sem/com winglet em α e β."""
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        from aircraft.winglet import alpha_figure, beta_figure, geometry_figure

        study = result.study
        win = tk.Toplevel(self)
        win.title(f"Winglet / endplate: {study.best.design.label()}")
        win.geometry("1180x760")
        notebook = ttk.Notebook(win)
        notebook.pack(fill="both", expand=True)

        def page(title, figure):
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=title)
            canvas = FigureCanvasTkAgg(figure, master=tab)
            NavigationToolbar2Tk(canvas, tab).update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()

        try:
            page("Formato", geometry_figure(result.aircraft, study.best.design))
            if any(v.get("polar") is not None for v in result.comparison.values()):
                page("CL, CD, Cm × α", alpha_figure(result.comparison))
            if any(v.get("sweep") is not None for v in result.comparison.values()):
                page("Cy, Cn, Cl × β", beta_figure(result.comparison))
        except Exception as exc:  # noqa: BLE001 - a janela não deve derrubar a aba
            logger.exception("figuras do winglet")
            ttk.Label(win, text=f"Falha ao desenhar: {exc}").pack()

        # Tabela: sem winglet, escolhido e melhor de cada tipo/posição.
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Comparação")
        b = study.baseline
        columns = ("formato", "ΔCDi %", "ΔCD %", "ΔCL/CD %", "ΔCL(α) %", "Cn_β", "Cl_β", "Cy_β", "ΔM raiz %",
                   "envergadura m")
        tree = ttk.Treeview(tab, columns=columns, show="headings", height=12)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=300 if col == "formato" else 80, anchor="w" if col == "formato" else "e")
        tree.pack(fill="both", expand=True, padx=6, pady=6)
        rows = [("sem winglet", b)] + [("★ " + study.best.design.label(), study.best)] + [
            (m.design.label(), m) for m in study.best_by_layout().values() if m is not study.best]
        for label, m in rows:
            row = m.to_row(b)
            tree.insert("", "end", values=(
                label, *(f"{row[k]:+.1f}" for k in ("dCDi_%", "dCD_%", "dCL/CD_%", "dCL_%")),
                f"{m.cn_beta:+.4f}", f"{m.cl_beta:+.4f}", f"{m.cy_beta:+.4f}", f"{row['dMfletor_%']:+.1f}",
                f"{m.span:.3f}"))
        for warning in study.warnings:
            ttk.Label(tab, text="⚠ " + warning, wraplength=1100, justify="left",
                      foreground="#8a5a00").pack(anchor="w", padx=6)

        bar = ttk.Frame(win)
        bar.pack(fill="x", pady=4)

        def apply() -> None:
            self.aircraft = result.best_aircraft
            self._refresh_all()
            apply_button.state(["disabled"])
            apply_button.configure(text="Aplicado ao editor (salve a aeronave para manter)")

        apply_button = ttk.Button(bar, text="Aplicar à aeronave do editor", command=apply)
        apply_button.pack(side="right", padx=6)
        ttk.Button(bar, text="Fechar", command=win.destroy).pack(side="right")
        ttk.Label(bar, text="Aplicar substitui um winglet aplicado antes.", foreground="#666666").pack(
            side="left", padx=6)

    # -- esteira × profundor --------------------------------------------- #
    def _quick_tail_wake(self) -> None:
        """Roda a análise da esteira no profundor só com o VLM (segundos)."""
        import copy
        import threading

        if self.aircraft.horizontal_tail is None:
            messagebox.showinfo("Esteira × profundor", "A aeronave não tem profundor.")
            return
        try:
            self.aircraft.cg_x = self.cg_x.get(self.aircraft.cg_x)
            self.aircraft.validate()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Geometria inválida", str(exc))
            return
        plane = copy.deepcopy(self.aircraft)
        settings = self.app.app_config.performance.analysis3d
        lo = max(-6.0, settings.alpha_min)
        hi = min(16.0, settings.alpha_max)
        alphas = [lo + i for i in range(int(hi - lo) + 1)]
        out = (Path(self.app.app_config.runtime.outputs_dir) / "aircraft" / "esteira_profundor").resolve()
        self.wake_button.state(["disabled"])
        self.wake_button.configure(text="Calculando…")

        def work() -> None:
            from aircraft.tail_wake import analyze_tail_wake, save_report

            try:
                res = analyze_tail_wake(plane, alphas, reference_alpha=4.0)
                files = save_report(res, plane, out)
                self.after(0, lambda: self._tail_wake_done(res, files, None))
            except Exception as exc:  # noqa: BLE001
                logger.exception("esteira × profundor")
                self.after(0, lambda e=exc: self._tail_wake_done(None, {}, e))

        threading.Thread(target=work, daemon=True, name="esteira").start()

    def _tail_wake_done(self, res, files, error) -> None:
        import os
        import subprocess
        import sys

        self.wake_button.state(["!disabled"])
        self.wake_button.configure(text="Esteira × profundor (VLM rápido)…")
        if error is not None:
            messagebox.showerror("Esteira × profundor", str(error))
            return
        lines = [
            f"dε/dα = {res.depsilon:.3f} (clássico 2CLα/πA = {res.depsilon_classic:.3f})",
            f"Eficiência do profundor = {res.efficiency:.2f}",
            f"Ponto neutro perdido pelo downwash = {100 * res.np_shift:.1f} % da CMA",
        ]
        ref = res.reference_point()
        if ref is not None:
            lines.append(
                f"A {ref.alpha:.0f}°: ε = {ref.epsilon:.2f}°, folga até a esteira "
                f"{ref.clearance * 1000:+.0f} mm, q/q∞ = {ref.q_ratio:.2f}"
            )
        lines += [f"⚠ {w}" for w in res.warnings]
        self.tree.delete(*self.tree.get_children())
        for key, value in res.summary().items():
            self.tree.insert("", "end", values=(key, _fmt(value)))
        for w in res.warnings:
            self.tree.insert("", "end", values=("atenção", w[:80]))
        target = files.get("pdf") or files.get("html")
        if target is not None and messagebox.askyesno(
            "Esteira × profundor", "\n".join(lines) + "\n\nAbrir o relatório?"
        ):
            if sys.platform.startswith("win"):
                os.startfile(str(target))  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", str(target)])


    # -- estrutura: cargas, longarina e massa ----------------------------- #
    def _build_structure_box(self, parent: ttk.Frame) -> None:
        """Dimensionamento da longarina e orçamento de massa.

        A caixa é dividida pelo que o programa **faz** com cada parâmetro, e
        não pelo assunto: a longarina é dimensionada — o programa escolhe a
        peça e calcula margens —, enquanto revestimento, nervuras e itens
        fixos entram apenas como massa. Misturar os dois grupos leva o
        usuário a esperar que o programa dimensione a nervura, o que ele não
        faz.
        """
        box = ttk.LabelFrame(parent, text="Estrutura e massa")
        box.pack(fill="x", padx=6, pady=6)

        self.structure_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box, text="Dimensionar a longarina e estimar a massa vazia",
            variable=self.structure_enabled,
            command=self._update_structure_box,
        ).grid(row=0, column=0, sticky="w", **PADDING)

        self.structure_body = ttk.Frame(box)
        self.structure_body.grid(row=1, column=0, sticky="ew")
        box.columnconfigure(0, weight=1)
        body = self.structure_body
        body.columnconfigure(0, weight=1)

        self._build_design_case(body)
        self._build_spar_group(body)
        self._build_mass_group(body)
        self._update_structure_box()

    # -- caso de projeto -------------------------------------------------- #
    def _build_design_case(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Caso de projeto")
        box.grid(row=0, column=0, sticky="ew", padx=4, pady=4)

        self.load_factor = LabeledEntry(
            box, "Fator de carga n", 2.5, "float", width=8,
            tooltip="Quantas vezes o peso a estrutura precisa aguentar",
        )
        self.safety_factor = LabeledEntry(
            box, "Fator de segurança", 1.5, "float", width=8
        )
        self.design_velocity = LabeledEntry(
            box, "Velocidade de projeto [m/s]", 0.0, "float", width=8,
            tooltip="Zero usa a velocidade de referência da análise 3D",
        )
        self.load_factor.grid(row=0, column=0, sticky="ew")
        self.safety_factor.grid(row=0, column=1, sticky="ew")
        self.design_velocity.grid(row=0, column=2, sticky="ew")

        self.inertial_relief = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            box, text="Descontar o peso da própria asa da flexão",
            variable=self.inertial_relief,
        ).grid(row=1, column=0, columnspan=2, sticky="w", **PADDING)

        self.use_estimated_mass = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box,
            text="Usar a massa estimada na carga útil, no lugar da informada",
            variable=self.use_estimated_mass,
        ).grid(row=2, column=0, columnspan=3, sticky="w", **PADDING)

        for column in range(3):
            box.columnconfigure(column, weight=1)

    # -- longarina: o que é dimensionado ---------------------------------- #
    def _build_spar_group(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="Longarina — dimensionada pelo programa"
        )
        box.grid(row=1, column=0, sticky="ew", padx=4, pady=4)

        ttk.Label(
            box,
            text="A viga que corre ao longo da envergadura e segura a flexão. "
                 "O programa escolhe a peça mais leve do catálogo abaixo que "
                 "aguenta as cargas, e informa as margens.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(4, 2))

        kinds = ttk.Frame(box)
        kinds.grid(row=1, column=0, columnspan=4, sticky="ew")
        ttk.Label(kinds, text="Seções consideradas:").grid(
            row=0, column=0, sticky="w", **PADDING
        )
        self.spar_kinds = {
            "tube": tk.BooleanVar(value=True),
            "elliptic": tk.BooleanVar(value=False),
            "box": tk.BooleanVar(value=False),
            "rod": tk.BooleanVar(value=False),
        }
        for column, (key, label) in enumerate(
            (
                ("tube", "Tubo circular"),
                ("elliptic", "Tubo elíptico"),
                ("box", "Caixa / perfil C"),
                ("rod", "Barra maciça"),
            )
        ):
            ttk.Checkbutton(
                kinds, text=label, variable=self.spar_kinds[key],
                command=self._update_spar_catalog,
            ).grid(row=0, column=column + 1, sticky="w", **PADDING)

        # -- materiais, com as propriedades à vista ---------------------- #
        self.spar_material = tk.StringVar(value="carbono_tecido")
        self.web_material = tk.StringVar(value="balsa")

        ttk.Label(box, text="Material principal").grid(
            row=2, column=0, sticky="w", **PADDING
        )
        self.spar_material_combo = ttk.Combobox(
            box, textvariable=self.spar_material, state="readonly", width=22
        )
        self.spar_material_combo.grid(row=2, column=1, sticky="ew", **PADDING)
        self.spar_material_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._update_material_info()
        )
        ttk.Button(
            box, text="Materiais próprios…", command=self._open_material_editor
        ).grid(row=2, column=2, sticky="w", **PADDING)

        self.spar_material_info = ttk.Label(
            box, text="", foreground="#444444", font=("", 8)
        )
        self.spar_material_info.grid(
            row=3, column=0, columnspan=4, sticky="w", padx=12
        )

        self.web_material_label = ttk.Label(box, text="Material da alma")
        self.web_material_label.grid(row=4, column=0, sticky="w", **PADDING)
        self.web_material_combo = ttk.Combobox(
            box, textvariable=self.web_material, state="readonly", width=22
        )
        self.web_material_combo.grid(row=4, column=1, sticky="ew", **PADDING)
        self.web_material_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._update_material_info()
        )
        self.web_material_info = ttk.Label(
            box, text="", foreground="#444444", font=("", 8)
        )
        self.web_material_info.grid(
            row=5, column=0, columnspan=4, sticky="w", padx=12
        )

        # -- catálogo de dimensões --------------------------------------- #
        catalog = ttk.LabelFrame(box, text="Dimensões disponíveis [mm]")
        catalog.grid(row=6, column=0, columnspan=4, sticky="ew", padx=4, pady=4)
        self.catalog_box = catalog

        ttk.Label(
            catalog,
            text="Liste o que a equipe consegue comprar ou laminar, separado "
                 "por vírgula. A busca só considera estas combinações.",
            foreground="#666666", font=("", 8), wraplength=540, justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 2))

        self.catalog_fields = {
            "diameters_mm": LabeledEntry(
                catalog, "Diâmetros de tubo", "", "str", width=34
            ),
            "walls_mm": LabeledEntry(
                catalog, "Espessuras de parede", "", "str", width=34
            ),
            "widths_mm": LabeledEntry(
                catalog, "Larguras (elíptico, caixa, barra)", "", "str", width=34
            ),
            "heights_mm": LabeledEntry(
                catalog, "Alturas (elíptico, caixa, barra)", "", "str", width=34
            ),
            "cap_thicknesses_mm": LabeledEntry(
                catalog, "Espessuras de mesa (caixa)", "", "str", width=34
            ),
            "web_thicknesses_mm": LabeledEntry(
                catalog, "Espessuras de alma (caixa)", "", "str", width=34
            ),
        }
        for index, entry in enumerate(self.catalog_fields.values()):
            entry.grid(row=1 + index // 2, column=index % 2, sticky="ew")
        for column in range(2):
            catalog.columnconfigure(column, weight=1)

        # -- limites ------------------------------------------------------ #
        limits = ttk.LabelFrame(box, text="Limites de projeto")
        limits.grid(row=7, column=0, columnspan=4, sticky="ew", padx=4, pady=4)

        self.max_deflection = LabeledEntry(
            limits, "Flecha máxima / (b/2)", 0.05, "float", width=8,
            tooltip="0.05 = a ponta pode subir 5 % da semi-envergadura",
        )
        self.max_twist = LabeledEntry(
            limits, "Torção máxima da ponta [°]", 3.0, "float", width=8
        )
        self.min_margin = LabeledEntry(
            limits, "Margem mínima", 0.0, "float", width=8,
            tooltip="0.2 exige 20 % de folga na resistência",
        )
        self.thickness_ratio = LabeledEntry(
            limits, "Espessura do perfil t/c", 0.12, "float", width=8,
            tooltip="Para saber se a longarina cabe dentro da asa",
        )
        self.usable_thickness = LabeledEntry(
            limits, "Fração da espessura utilizável", 0.80, "float", width=8,
            tooltip="Desconta revestimento e folga de montagem",
        )
        self.max_deflection.grid(row=0, column=0, sticky="ew")
        self.max_twist.grid(row=0, column=1, sticky="ew")
        self.min_margin.grid(row=0, column=2, sticky="ew")
        self.thickness_ratio.grid(row=1, column=0, sticky="ew")
        self.usable_thickness.grid(row=1, column=1, sticky="ew")
        for column in range(3):
            limits.columnconfigure(column, weight=1)

        for column in range(4):
            box.columnconfigure(column, weight=1)

    # -- massa: o que não é dimensionado ---------------------------------- #
    def _build_mass_group(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="Revestimento, nervuras e demais itens — só massa"
        )
        box.grid(row=2, column=0, sticky="ew", padx=4, pady=4)

        ttk.Label(
            box,
            text="Nada aqui é dimensionado: são massas por área ou por metro, "
                 "usadas só para somar a massa vazia. A nervura dá forma ao "
                 "perfil e sustenta o revestimento; ela não carrega a flexão "
                 "de envergadura, que é papel da longarina. Se a asa for de "
                 "núcleo de espuma, ponha zero nervuras por metro e leve a "
                 "massa da espuma para o revestimento.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 2))

        self.skin_mass = LabeledEntry(
            box, "Revestimento [kg/m² molhado]", 0.25, "float", width=8
        )
        self.ribs_per_meter = LabeledEntry(
            box, "Nervuras por metro", 6.0, "float", width=8,
            tooltip="6 equivale a uma nervura a cada ~17 cm",
        )
        self.rib_mass = LabeledEntry(
            box, "Material de nervura [kg/m²]", 0.9, "float", width=8
        )
        self.skin_mass.grid(row=1, column=0, sticky="ew")
        self.ribs_per_meter.grid(row=1, column=1, sticky="ew")
        self.rib_mass.grid(row=1, column=2, sticky="ew")

        self.tail_mass = LabeledEntry(
            box, "Empenagens [kg/m²]", 0.9, "float", width=8
        )
        self.fuselage_mass = LabeledEntry(
            box, "Fuselagem [kg/m]", 0.35, "float", width=8
        )
        self.contingency = LabeledEntry(
            box, "Contingência", 0.10, "float", width=8,
            tooltip="Margem sobre o total: cola, fita, reforço local",
        )
        self.tail_mass.grid(row=2, column=0, sticky="ew")
        self.fuselage_mass.grid(row=2, column=1, sticky="ew")
        self.contingency.grid(row=2, column=2, sticky="ew")

        ttk.Label(
            box,
            text="Itens pesados na balança (motor, ESC, bateria, servos, trem) "
                 "ficam em 'structure.mass.fixed_items' no arquivo de "
                 "configuração.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=3, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 4))

        for column in range(3):
            box.columnconfigure(column, weight=1)

    # -- reações da interface --------------------------------------------- #
    def _update_structure_box(self) -> None:
        """Habilita os campos da estrutura conforme a caixa de seleção."""
        set_branch_enabled(self.structure_body, bool(self.structure_enabled.get()))
        if self.structure_enabled.get():
            self._update_spar_catalog()
            self._update_material_info()

    def _material_catalog(self) -> Dict[str, Any]:
        """Catálogo padrão mais os materiais próprios da configuração."""
        try:
            return resolve_catalog(self.app.app_config.structure.custom_materials)
        except ValueError as error:
            logger.warning("Materiais próprios inválidos: %s", error)
            return dict(MATERIALS)

    def _refresh_material_lists(self) -> None:
        """Recarrega os seletores após uma edição de materiais."""
        names = sorted(self._material_catalog())
        for combo, variable in (
            (self.spar_material_combo, self.spar_material),
            (self.web_material_combo, self.web_material),
        ):
            combo.configure(values=names)
            if variable.get() not in names and names:
                variable.set(names[0])
        self._update_material_info()

    def _update_material_info(self) -> None:
        """Mostra as propriedades do material escolhido, embaixo do seletor."""
        catalog = self._material_catalog()
        for variable, label in (
            (self.spar_material, self.spar_material_info),
            (self.web_material, self.web_material_info),
        ):
            try:
                material = get_material(variable.get(), catalog)
            except KeyError:
                label.configure(text="material não encontrado no catálogo")
                continue
            label.configure(text=f"{material.name}:  {summary_line(material)}")

    def _update_spar_catalog(self) -> None:
        """Esmaece as dimensões que a família selecionada não usa.

        Deixar visível o campo que não vale para a seção escolhida é o que
        torna a caixa confusa: quem marcou só 'tubo circular' não precisa
        pensar em espessura de mesa.
        """
        chosen = {key for key, var in self.spar_kinds.items() if var.get()}
        used = {
            "diameters_mm": "tube" in chosen,
            "walls_mm": bool(chosen & {"tube", "elliptic"}),
            "widths_mm": bool(chosen & {"elliptic", "box", "rod"}),
            "heights_mm": bool(chosen & {"elliptic", "box", "rod"}),
            "cap_thicknesses_mm": "box" in chosen,
            "web_thicknesses_mm": "box" in chosen,
        }
        for name, entry in self.catalog_fields.items():
            entry.set_enabled(used[name])
        needs_web = "box" in chosen
        self.web_material_combo.configure(
            state="readonly" if needs_web else "disabled"
        )
        self.web_material_label.configure(
            foreground="" if needs_web else "#9A9A9A"
        )

    def _open_material_editor(self) -> None:
        """Abre o editor de materiais próprios."""
        editor = MaterialEditor(
            self,
            self.app.app_config.structure.custom_materials,
            on_change=self._refresh_material_lists,
        )
        editor.grab_set()

    # -- decolagem: pista, atmosfera, propulsão, critérios ---------------- #
    def _build_takeoff_box(self, parent: ttk.Frame) -> None:
        """Tudo que a carga útil precisa e que não vem da geometria."""
        ground = ttk.LabelFrame(parent, text="Pista e atmosfera")
        ground.pack(fill="x", padx=6, pady=6)

        self.runway = LabeledEntry(ground, "Pista disponível [m]", 60.0, "float", width=9)
        self.safety_margin = LabeledEntry(ground, "Margem descontada [m]", 0.0, "float", width=9)
        self.runway.grid(row=0, column=0, sticky="ew")
        self.safety_margin.grid(row=0, column=1, sticky="ew")

        self.altitude = LabeledEntry(ground, "Altitude [m]", 600.0, "float", width=9)
        self.temp_offset = LabeledEntry(
            ground, "Desvio de temperatura [°C]", 0.0, "float", width=9,
            tooltip="Dia quente reduz a densidade e alonga a corrida",
        )
        self.altitude.grid(row=1, column=0, sticky="ew")
        self.temp_offset.grid(row=1, column=1, sticky="ew")

        # A caixa é de **duas** colunas, e todo o resto dela ocupa as duas.
        # Um campo solto numa terceira coluna cria uma coluna que nada mais
        # divide, e ela estica até cortar os rótulos vizinhos.
        self.headwind = LabeledEntry(
            ground, "Vento de proa [m/s]", 0.0, "float", width=9,
            tooltip="Encurta a corrida; desconta da velocidade de solo",
        )
        self.crosswind = LabeledEntry(
            ground, "Vento de través [m/s]", 0.0, "float", width=9,
            tooltip="Perpendicular à pista. Vira derrapagem na corrida e "
                    "alimenta a análise látero-direcional. Zero desliga.",
        )
        self.headwind.grid(row=2, column=0, sticky="ew")
        self.crosswind.grid(row=2, column=1, sticky="ew")

        self.obstacle = LabeledEntry(
            ground, "Obstáculo a transpor [m]", 0.9, "float", width=9,
            tooltip="A aeronave precisa alcançar esta altura DENTRO da pista. "
                    "Zero exige apenas a rotação.",
        )
        self.friction = LabeledEntry(
            ground, "Atrito de rolamento", 0.05, "float", width=9,
            tooltip="Grama alta 0,08 · grama baixa 0,05 · asfalto 0,03",
        )
        self.obstacle.grid(row=3, column=0, sticky="ew")
        self.friction.grid(row=3, column=1, sticky="ew")

        self.wing_height = LabeledEntry(
            ground, "Altura da asa no solo [m]", 0.20, "float", width=9,
            tooltip="Altura do referencial da aeronave em relação ao chão",
        )
        self.ground_alpha = LabeledEntry(
            ground, "Atitude na corrida [°]", 2.0, "float", width=9,
            tooltip="Ângulo de ataque imposto pelo trem de pouso",
        )
        self.wing_height.grid(row=4, column=0, sticky="ew")
        self.ground_alpha.grid(row=4, column=1, sticky="ew")

        self.max_pitch = LabeledEntry(
            ground, "Atitude máxima na rotação [°]", 12.0, "float", width=9
        )
        self.pitch_rate = LabeledEntry(
            ground, "Taxa de rotação [°/s]", 8.0, "float", width=9,
            tooltip="Velocidade com que o piloto levanta o nariz",
        )
        self.max_pitch.grid(row=5, column=0, sticky="ew")
        self.pitch_rate.grid(row=5, column=1, sticky="ew")

        self.ground_effect = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ground, text="Resolver a aeronave em efeito solo (método das imagens)",
            variable=self.ground_effect, command=self._update_ground_info,
        ).grid(row=6, column=0, columnspan=2, sticky="w", **PADDING)

        self.ground_info = tk.StringVar(value="")
        ttk.Label(ground, textvariable=self.ground_info, foreground="#B8860B",
                  font=("", 8)).grid(row=7, column=0, columnspan=2, sticky="w", padx=6)
        for entry in (self.altitude, self.temp_offset, self.wing_height):
            entry.entry.bind("<KeyRelease>", lambda _e: self._update_ground_info())

        ttk.Label(
            ground,
            text="Com o efeito solo ligado, a aeronave é espelhada abaixo do plano do "
                 "chão e resolvida junto: a sustentação cresce para o mesmo ângulo, a "
                 "distribuição muda e o estol se desloca. Custa uma segunda varredura "
                 "de alpha.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=8, column=0, columnspan=2, sticky="w", padx=6)
        ground.columnconfigure(0, weight=1)
        ground.columnconfigure(1, weight=1)

        power = ttk.LabelFrame(parent, text="Conjunto motor-hélice")
        power.pack(fill="x", padx=6, pady=6)

        header = ttk.Frame(power)
        header.grid(row=0, column=0, sticky="ew", **PADDING)
        ttk.Label(header, text="Como a tração é calculada:").pack(side="left")
        self.propulsion_model = tk.StringVar(value="quadratic")
        ttk.Combobox(
            header, textvariable=self.propulsion_model,
            values=["quadratic", "table", "electric"], state="readonly", width=12,
        ).pack(side="left", padx=8)

        self.model_help = tk.StringVar(value="")
        ttk.Label(
            power, textvariable=self.model_help, foreground="#B8860B",
            font=("", 8), wraplength=560, justify="left",
        ).grid(row=1, column=0, sticky="w", padx=6)

        # --- 1. modelo quadrático ---------------------------------------- #
        self.box_quadratic = ttk.LabelFrame(
            power, text="1 · Quadrático — só a tração estática"
        )
        self.box_quadratic.grid(row=2, column=0, sticky="ew", **PADDING)

        self.static_thrust = LabeledEntry(
            self.box_quadratic, "Tração estática T₀ [N]", 32.0, "float", width=9
        )
        self.zero_thrust_speed = LabeledEntry(
            self.box_quadratic, "Velocidade de tração nula [m/s]", 28.0, "float",
            width=9,
            tooltip="Onde a hélice deixa de tracionar: ~ passo × rotação",
        )
        self.static_thrust.grid(row=0, column=0, sticky="ew")
        self.zero_thrust_speed.grid(row=0, column=1, sticky="ew")
        ttk.Label(
            self.box_quadratic,
            text="T(V) = T₀ · [1 − (V/V₀)²]. É o modelo mais simples e o menos fiel: "
                 "não sabe nada de motor, bateria ou limite de potência.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6)
        self.box_quadratic.columnconfigure(0, weight=1)
        self.box_quadratic.columnconfigure(1, weight=1)

        # --- 2. tabela de bancada ---------------------------------------- #
        self.box_table = ttk.LabelFrame(
            power, text="2 · Tabela — curva V × T medida em bancada"
        )
        self.box_table.grid(row=3, column=0, sticky="ew", **PADDING)

        ttk.Label(self.box_table, text="Arquivo CSV com colunas V e T:").grid(
            row=0, column=0, columnspan=2, sticky="w", **PADDING
        )
        self.thrust_curve = tk.StringVar(value="")
        ttk.Entry(self.box_table, textvariable=self.thrust_curve).grid(
            row=1, column=0, sticky="ew", **PADDING
        )
        ttk.Button(self.box_table, text="Procurar…", command=self._choose_curve).grid(
            row=1, column=1, sticky="w", **PADDING
        )
        ttk.Label(
            self.box_table,
            text="Fora da faixa medida o valor da extremidade é mantido — nunca "
                 "extrapolado, que é a forma mais fácil de inventar tração.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=6)
        self.box_table.columnconfigure(0, weight=1)

        # --- 3. eletromecânico ------------------------------------------- #
        self.box_electric = ttk.LabelFrame(
            power, text="3 · Eletromecânico — motor, hélice e bateria acoplados"
        )
        self.box_electric.grid(row=4, column=0, sticky="ew", **PADDING)

        motor_box = ttk.LabelFrame(self.box_electric, text="Motor")
        motor_box.grid(row=0, column=0, columnspan=2, sticky="ew", **PADDING)
        self.motor_kv = LabeledEntry(motor_box, "Kv [RPM/V]", 500.0, "float", width=9)
        self.motor_resistance = LabeledEntry(
            motor_box, "Resistência interna [Ω]", 0.045, "float", width=9
        )
        self.motor_no_load = LabeledEntry(
            motor_box, "Corrente a vazio [A]", 1.5, "float", width=9
        )
        self.power_limit = LabeledEntry(
            motor_box, "Limite de potência [W]", 600.0, "float", width=9,
            tooltip="Restrição de regulamento; zero desativa",
        )
        self.motor_kv.grid(row=0, column=0, sticky="ew")
        self.motor_resistance.grid(row=0, column=1, sticky="ew")
        self.motor_no_load.grid(row=1, column=0, sticky="ew")
        self.power_limit.grid(row=1, column=1, sticky="ew")
        motor_box.columnconfigure(0, weight=1)
        motor_box.columnconfigure(1, weight=1)

        prop_box = ttk.LabelFrame(self.box_electric, text="Hélice")
        prop_box.grid(row=1, column=0, columnspan=2, sticky="ew", **PADDING)
        self.prop_diameter = LabeledEntry(
            prop_box, "Diâmetro [pol]", 22.0, "float", width=9
        )
        self.prop_pitch = LabeledEntry(prop_box, "Passo [pol]", 10.0, "float", width=9)
        self.prop_static_thrust = LabeledEntry(
            prop_box, "Tração medida na bancada [N]", 0.0, "float", width=9,
            tooltip="Da hélice ISOLADA; calibra o modelo. Zero desativa.",
        )
        self.prop_static_rpm = LabeledEntry(
            prop_box, "Rotação medida junto [RPM]", 0.0, "float", width=9,
            tooltip="Se informada, calibra também a carga sobre o motor",
        )
        self.prop_efficiency = LabeledEntry(
            prop_box, "Fator de instalação", 0.88, "float", width=9,
            tooltip="Quanto sobra da hélice isolada depois de montada no avião. "
                    "Use 1,0 se mediu com ela já montada.",
        )
        self.prop_diameter.grid(row=0, column=0, sticky="ew")
        self.prop_pitch.grid(row=0, column=1, sticky="ew")
        self.prop_static_thrust.grid(row=1, column=0, sticky="ew")
        self.prop_static_rpm.grid(row=1, column=1, sticky="ew")
        self.prop_efficiency.grid(row=2, column=0, sticky="ew")
        prop_box.columnconfigure(0, weight=1)
        prop_box.columnconfigure(1, weight=1)

        battery_box = ttk.LabelFrame(self.box_electric, text="Bateria")
        battery_box.grid(row=2, column=0, columnspan=2, sticky="ew", **PADDING)
        self.battery_cells = LabeledEntry(battery_box, "Células (S)", 6, "int", width=9)
        self.battery_capacity = LabeledEntry(
            battery_box, "Capacidade [mAh]", 1500.0, "float", width=9
        )
        self.battery_resistance = LabeledEntry(
            battery_box, "Resistência interna [Ω]", 0.012, "float", width=9
        )
        self.battery_cells.grid(row=0, column=0, sticky="ew")
        self.battery_capacity.grid(row=0, column=1, sticky="ew")
        self.battery_resistance.grid(row=1, column=0, sticky="ew")
        battery_box.columnconfigure(0, weight=1)
        battery_box.columnconfigure(1, weight=1)

        ttk.Label(
            self.box_electric,
            text="A rotação sai da interseção entre o torque do motor e o da hélice. "
                 "O limite de potência age como acelerador, reduzindo a tensão efetiva "
                 "— e não apenas cortando a corrente, o que subestimaria a tração.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6)
        self.box_electric.columnconfigure(0, weight=1)

        # --- fator comum aos dois primeiros ------------------------------ #
        self.installed_efficiency = LabeledEntry(
            power, "Fator de instalação (modelos 1 e 2)", 1.0, "float", width=9,
            tooltip="Multiplica a tração dos modelos quadrático e tabelado",
        )
        self.installed_efficiency.grid(row=5, column=0, sticky="w", **PADDING)

        power.columnconfigure(0, weight=1)
        self.propulsion_model.trace_add(
            "write", lambda *_: self._update_propulsion_model()
        )

        rules = ttk.LabelFrame(parent, text="Critérios de decolagem")
        rules.pack(fill="x", padx=6, pady=6)

        self.rotation_margin = LabeledEntry(
            rules, "V_rotação / V_estol", 1.10, "float", width=9
        )
        self.climb_factor = LabeledEntry(rules, "V_subida / V_estol", 1.20, "float", width=9)
        self.rotation_margin.grid(row=0, column=0, sticky="ew")
        self.climb_factor.grid(row=0, column=1, sticky="ew")

        self.min_climb = LabeledEntry(
            rules, "Razão de subida mínima [m/s]", 1.0, "float", width=9
        )
        self.max_payload = LabeledEntry(rules, "Teto da busca [kg]", 25.0, "float", width=9)
        self.min_climb.grid(row=1, column=0, sticky="ew")
        self.max_payload.grid(row=1, column=1, sticky="ew")

        ttk.Label(
            rules,
            text="Área alar, envergadura, massa vazia e CLmax não são digitados: saem "
                 "da aeronave modelada. Estes campos são os mesmos da aba 4 — alterar "
                 "aqui altera lá.",
            foreground="#666666", font=("", 8), wraplength=560, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=6)
        rules.columnconfigure(0, weight=1)
        rules.columnconfigure(1, weight=1)

    def _update_propulsion_model(self) -> None:
        """Habilita apenas os campos do modelo escolhido.

        Os três conjuntos de parâmetros descrevem o mesmo conjunto propulsivo
        por caminhos diferentes, e vários têm nomes parecidos — "tração
        estática" aparece em dois deles com significados distintos. Deixar
        todos editáveis ao mesmo tempo convida a preencher campos que não serão
        usados e a acreditar que foram.
        """
        from gui.widgets import set_branch_enabled

        model = self.propulsion_model.get()
        descriptions = {
            "quadratic": "Curva analítica a partir da tração estática. Rápido e "
                         "grosseiro: ignora motor, bateria e limite de potência.",
            "table": "Interpola a curva V × T que você mediu. Fiel ao ensaio, mas "
                     "não acompanha a queda de tensão da bateria.",
            "electric": "Resolve motor, hélice e bateria acoplados. O mais fiel, e "
                        "o único que respeita o limite de potência do regulamento.",
        }
        self.model_help.set(descriptions.get(model, ""))

        set_branch_enabled(self.box_quadratic, model == "quadratic")
        set_branch_enabled(self.box_table, model == "table")
        set_branch_enabled(self.box_electric, model == "electric")
        self.installed_efficiency.set_enabled(model in ("quadratic", "table"))

    def _choose_curve(self) -> None:
        """Seleciona o CSV de bancada."""
        chosen = filedialog.askopenfilename(
            title="Curva de tração medida",
            filetypes=[("CSV", "*.csv"), ("Texto", "*.txt"), ("Todos", "*.*")],
        )
        if chosen:
            self.thrust_curve.set(chosen)

    def _update_ground_info(self) -> None:
        """Mostra a densidade do ar e a razão altura/envergadura."""
        from performance.atmosphere import air_density

        try:
            density = air_density(
                self.altitude.get(0.0) or 0.0, self.temp_offset.get(0.0) or 0.0
            )
        except ValueError:
            self.ground_info.set("altitude fora da faixa modelada")
            return

        text = f"ρ = {density:.4f} kg/m³ ({(density / 1.225 - 1) * 100:+.1f}% vs. ISA)"
        try:
            span = self.aircraft.reference_span
            height = self.wing_height.get(0.0) or 0.0
            if span > 0 and height > 0 and self.ground_effect.get():
                text += f" · h/b = {height / span:.3f}"
        except Exception:  # noqa: BLE001
            pass
        self.ground_info.set(text)

    # ------------------------------------------------------------------ #
    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Resumo da polar 3D."""
        frame = ttk.LabelFrame(parent, text="Resultado da análise")
        frame.pack(fill="both", expand=True)

        columns = ("grandeza", "valor")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=9)
        self.tree.heading("grandeza", text="Grandeza")
        self.tree.heading("valor", text="Valor")
        self.tree.column("grandeza", width=280, anchor="w")
        self.tree.column("valor", width=140, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        """Preenche a aba a partir da configuração."""
        super().load_from_config(config)
        settings = config.performance.analysis3d
        optimizer = config.performance.configuration_optimizer

        aircraft_settings = config.performance.aircraft
        propulsion = config.performance.propulsion
        mission = config.performance.mission

        structure = config.structure
        self.structure_enabled.set(bool(structure.enabled))
        self.load_factor.set(structure.load_factor)
        self.safety_factor.set(structure.safety_factor)
        self.design_velocity.set(structure.design_velocity_ms)
        self.inertial_relief.set(bool(structure.inertial_relief))
        self.use_estimated_mass.set(bool(structure.use_estimated_mass))

        for key, variable in self.spar_kinds.items():
            variable.set(key in structure.spar.kinds)
        self._refresh_material_lists()
        self.spar_material.set(structure.spar.material)
        self.web_material.set(structure.spar.web_material)
        for name, entry in self.catalog_fields.items():
            entry.set(_format_list(getattr(structure.spar, name)))

        self.max_deflection.set(structure.criteria.max_tip_deflection_fraction)
        self.max_twist.set(structure.criteria.max_tip_twist_deg)
        self.min_margin.set(structure.criteria.min_margin)
        self.thickness_ratio.set(structure.criteria.thickness_ratio)
        self.usable_thickness.set(structure.criteria.usable_thickness)

        self.skin_mass.set(structure.mass.skin_mass_per_area)
        self.ribs_per_meter.set(structure.mass.ribs_per_meter)
        self.rib_mass.set(structure.mass.rib_mass_per_area)
        self.tail_mass.set(structure.mass.tail_mass_per_area)
        self.fuselage_mass.set(structure.mass.fuselage_mass_per_length)
        self.contingency.set(structure.mass.contingency)
        self._update_structure_box()

        self.runway.set(mission.runway_length_m)
        self.safety_margin.set(mission.safety_margin_m)
        self.altitude.set(mission.altitude_m)
        self.temp_offset.set(mission.temperature_offset_c)
        self.headwind.set(mission.headwind_ms)
        self.crosswind.set(mission.crosswind_ms)
        self._refresh_trim_options()
        escolhido = str(settings.trim_control or "").strip()
        self.trim_control.set(
            "(nenhum)" if not escolhido
            else "(automático)" if escolhido.lower() == "auto"
            else escolhido
        )
        self.beta_max.set(settings.beta_max_deg)
        self.beta_step.set(settings.beta_step_deg)
        self.obstacle.set(mission.obstacle_height_m)
        self.rotation_margin.set(mission.rotation_margin)
        self.climb_factor.set(mission.climb_speed_factor)
        self.min_climb.set(mission.min_climb_rate_ms)
        self.max_payload.set(mission.max_payload_kg)

        self.friction.set(aircraft_settings.rolling_friction)
        self.wing_height.set(aircraft_settings.wing_height_m)
        self.ground_alpha.set(aircraft_settings.ground_alpha_deg)
        self.ground_effect.set(aircraft_settings.ground_effect)
        self.max_pitch.set(aircraft_settings.max_pitch_deg)
        self.pitch_rate.set(aircraft_settings.pitch_rate_deg_s)

        self.static_thrust.set(propulsion.static_thrust_n)
        self.zero_thrust_speed.set(propulsion.zero_thrust_speed_ms)
        self.installed_efficiency.set(propulsion.installed_efficiency)
        self.thrust_curve.set(propulsion.thrust_curve_csv)
        self.propulsion_model.set(propulsion.model)
        self._update_propulsion_model()

        self.motor_kv.set(propulsion.motor.kv)
        self.motor_resistance.set(propulsion.motor.internal_resistance_ohm)
        self.motor_no_load.set(propulsion.motor.no_load_current_a)
        self.power_limit.set(propulsion.motor.power_limit_w)
        self.prop_diameter.set(propulsion.propeller.diameter_m / 0.0254)
        self.prop_pitch.set(propulsion.propeller.pitch_m / 0.0254)
        self.prop_static_thrust.set(propulsion.propeller.static_thrust_n)
        self.prop_static_rpm.set(propulsion.propeller.static_rpm)
        self.prop_efficiency.set(propulsion.propeller.installed_efficiency)
        self.battery_cells.set(propulsion.battery.cells)
        self.battery_capacity.set(propulsion.battery.capacity_mah)
        self.battery_resistance.set(propulsion.battery.internal_resistance_ohm)

        self.plane_file.set(config.performance.aircraft_file)
        self.velocity.set(settings.velocity_ms)
        self.n_reynolds.set(settings.n_reynolds)
        self.alpha3d_min.set(settings.alpha_min)
        self.alpha3d_max.set(settings.alpha_max)
        self.alpha3d_step.set(settings.alpha_step)
        self.viscous.set(settings.viscous)
        self.nonlinear.set(getattr(settings, "nonlinear_lift", True))
        self.optimize_config.set(optimizer.enabled)
        self.opt_iterations.set(optimizer.max_iterations)

        candidate = Path(config.performance.aircraft_file)
        if candidate.is_file():
            try:
                self.aircraft = Aircraft.load(candidate)
            except Exception as error:  # noqa: BLE001
                logger.warning("Aeronave não carregada: %s", error)

        self._refresh_all()
        self._update_ground_info()

    def apply_to_config(self, config: AppConfig) -> None:
        """Transfere os campos da aba para a configuração.

        Esta aba é autossuficiente: pista, atmosfera, propulsão, altura da asa
        e critérios de decolagem são editados aqui mesmo. Eles compartilham os
        campos da configuração com a aba de desempenho, de modo que os dois
        lugares mostram sempre os mesmos números — o que for alterado aqui
        aparece lá, e vice-versa, sem duas verdades em paralelo.
        """
        self.apply_common_to_config(config)
        settings = config.performance.analysis3d
        optimizer = config.performance.configuration_optimizer

        structure = config.structure
        structure.enabled = bool(self.structure_enabled.get())
        structure.load_factor = self.load_factor.get(structure.load_factor)
        structure.safety_factor = self.safety_factor.get(structure.safety_factor)
        structure.design_velocity_ms = self.design_velocity.get(
            structure.design_velocity_ms
        )
        chosen = [key for key, var in self.spar_kinds.items() if var.get()]
        # Sem nenhuma família marcada não há o que dimensionar; manter a
        # anterior é menos surpreendente do que estourar uma exceção de
        # validação por um clique a menos.
        if chosen:
            structure.spar.kinds = chosen
        structure.spar.material = self.spar_material.get()
        structure.spar.web_material = self.web_material.get()
        for name, entry in self.catalog_fields.items():
            values = _parse_list(entry.get(""))
            # Lista vazia ou ilegível preserva o catálogo anterior: apagar em
            # silêncio o que o usuário tinha cadastrado seria pior do que
            # ignorar o campo malformado.
            if values:
                setattr(structure.spar, name, values)

        structure.criteria.max_tip_deflection_fraction = self.max_deflection.get(
            structure.criteria.max_tip_deflection_fraction
        )
        structure.criteria.max_tip_twist_deg = self.max_twist.get(
            structure.criteria.max_tip_twist_deg
        )
        structure.criteria.min_margin = self.min_margin.get(
            structure.criteria.min_margin
        )
        structure.criteria.thickness_ratio = self.thickness_ratio.get(
            structure.criteria.thickness_ratio
        )
        structure.criteria.usable_thickness = self.usable_thickness.get(
            structure.criteria.usable_thickness
        )

        structure.mass.skin_mass_per_area = self.skin_mass.get(
            structure.mass.skin_mass_per_area
        )
        structure.mass.ribs_per_meter = self.ribs_per_meter.get(
            structure.mass.ribs_per_meter
        )
        structure.mass.rib_mass_per_area = self.rib_mass.get(
            structure.mass.rib_mass_per_area
        )
        structure.mass.tail_mass_per_area = self.tail_mass.get(
            structure.mass.tail_mass_per_area
        )
        structure.mass.fuselage_mass_per_length = self.fuselage_mass.get(
            structure.mass.fuselage_mass_per_length
        )
        structure.mass.contingency = self.contingency.get(
            structure.mass.contingency
        )
        structure.inertial_relief = bool(self.inertial_relief.get())
        structure.use_estimated_mass = bool(self.use_estimated_mass.get())

        config.performance.aircraft_file = self.plane_file.get().strip()
        settings.velocity_ms = self.velocity.get(settings.velocity_ms)
        settings.n_reynolds = max(1, self.n_reynolds.get(settings.n_reynolds))
        settings.alpha_min = self.alpha3d_min.get(settings.alpha_min)
        settings.alpha_max = self.alpha3d_max.get(settings.alpha_max)
        settings.alpha_step = self.alpha3d_step.get(settings.alpha_step)
        settings.viscous = bool(self.viscous.get())
        settings.nonlinear_lift = bool(self.nonlinear.get())

        optimizer.enabled = bool(self.optimize_config.get())
        optimizer.max_iterations = max(1, self.opt_iterations.get(optimizer.max_iterations))

        aircraft_settings = config.performance.aircraft
        propulsion = config.performance.propulsion
        mission = config.performance.mission

        mission.runway_length_m = self.runway.get(mission.runway_length_m)
        mission.safety_margin_m = self.safety_margin.get(mission.safety_margin_m)
        mission.altitude_m = self.altitude.get(mission.altitude_m)
        mission.temperature_offset_c = self.temp_offset.get(mission.temperature_offset_c)
        mission.headwind_ms = self.headwind.get(mission.headwind_ms)
        mission.crosswind_ms = self.crosswind.get(mission.crosswind_ms)
        escolhido = self.trim_control.get()
        settings.trim_control = (
            "" if escolhido == "(nenhum)"
            else "auto" if escolhido == "(automático)"
            else escolhido
        )
        settings.beta_max_deg = self.beta_max.get(settings.beta_max_deg)
        settings.beta_step_deg = self.beta_step.get(settings.beta_step_deg)
        mission.obstacle_height_m = max(
            0.0, self.obstacle.get(mission.obstacle_height_m)
        )
        mission.rotation_margin = self.rotation_margin.get(mission.rotation_margin)
        mission.climb_speed_factor = self.climb_factor.get(mission.climb_speed_factor)
        mission.min_climb_rate_ms = self.min_climb.get(mission.min_climb_rate_ms)
        mission.max_payload_kg = self.max_payload.get(mission.max_payload_kg)

        aircraft_settings.rolling_friction = self.friction.get(
            aircraft_settings.rolling_friction
        )
        aircraft_settings.wing_height_m = self.wing_height.get(
            aircraft_settings.wing_height_m
        )
        aircraft_settings.ground_alpha_deg = self.ground_alpha.get(
            aircraft_settings.ground_alpha_deg
        )
        aircraft_settings.ground_effect = bool(self.ground_effect.get())
        aircraft_settings.max_pitch_deg = self.max_pitch.get(
            aircraft_settings.max_pitch_deg
        )
        aircraft_settings.pitch_rate_deg_s = self.pitch_rate.get(
            aircraft_settings.pitch_rate_deg_s
        )

        propulsion.static_thrust_n = self.static_thrust.get(propulsion.static_thrust_n)
        propulsion.zero_thrust_speed_ms = self.zero_thrust_speed.get(
            propulsion.zero_thrust_speed_ms
        )
        propulsion.installed_efficiency = self.installed_efficiency.get(
            propulsion.installed_efficiency
        )
        propulsion.thrust_curve_csv = self.thrust_curve.get().strip()
        propulsion.model = self.propulsion_model.get()

        propulsion.motor.kv = self.motor_kv.get(propulsion.motor.kv)
        propulsion.motor.internal_resistance_ohm = self.motor_resistance.get(
            propulsion.motor.internal_resistance_ohm
        )
        propulsion.motor.no_load_current_a = self.motor_no_load.get(
            propulsion.motor.no_load_current_a
        )
        propulsion.motor.power_limit_w = self.power_limit.get(
            propulsion.motor.power_limit_w
        )
        # Diâmetro e passo são digitados em polegadas, que é como a hélice vem
        # rotulada, e guardados em metros.
        propulsion.propeller.diameter_m = 0.0254 * self.prop_diameter.get(
            propulsion.propeller.diameter_m / 0.0254
        )
        propulsion.propeller.pitch_m = 0.0254 * self.prop_pitch.get(
            propulsion.propeller.pitch_m / 0.0254
        )
        propulsion.propeller.static_thrust_n = self.prop_static_thrust.get(
            propulsion.propeller.static_thrust_n
        )
        propulsion.propeller.static_rpm = self.prop_static_rpm.get(
            propulsion.propeller.static_rpm
        )
        propulsion.propeller.installed_efficiency = self.prop_efficiency.get(
            propulsion.propeller.installed_efficiency
        )
        propulsion.battery.cells = max(1, self.battery_cells.get(
            propulsion.battery.cells
        ))
        propulsion.battery.capacity_mah = self.battery_capacity.get(
            propulsion.battery.capacity_mah
        )
        propulsion.battery.internal_resistance_ohm = self.battery_resistance.get(
            propulsion.battery.internal_resistance_ohm
        )

        self.aircraft.cg_x = self.cg_x.get(self.aircraft.cg_x)
        self.aircraft.empty_mass_kg = self.empty_mass.get(self.aircraft.empty_mass_kg)
        self.aircraft.validate()

    def execute(self, context: RunContext) -> AircraftPipelineResult:
        """Executa a análise e, se pedida, a otimização de configuração."""
        mode, self._mode = getattr(self, "_mode", "aircraft"), "aircraft"
        if mode == "winglet":
            from pipelines.winglet import run_winglet

            return run_winglet(
                context, self.aircraft, profiles_folder=self.folder_var.get() or None,
                generate_report=bool(self.generate_report.get()),
            )
        result = run_aircraft(
            context,
            aircraft=self.aircraft,
            profiles_folder=self.folder_var.get() or None,
            compute_payload=bool(self.with_payload.get()),
            generate_plots=bool(self.generate_plots.get()),
            generate_report=bool(self.generate_report.get()),
        )
        if self.optimize_config.get():
            from pipelines.aircraft_optimization import run_configuration_optimization

            result = run_configuration_optimization(
                context, result,
                generate_plots=bool(self.generate_plots.get()),
                generate_report=bool(self.generate_report.get()),
            )
        return result

    def on_success(self, result: AircraftPipelineResult) -> None:
        """Popula o resumo do resultado."""
        from pipelines.winglet import WingletPipelineResult

        if isinstance(result, WingletPipelineResult):
            self._winglet_done(result)
            return
        self.tree.delete(*self.tree.get_children())
        if result.polar is None:
            return
        for key, value in result.polar.summary().items():
            self.tree.insert("", "end", values=(key, _fmt(value)))
        if result.payload is not None:
            self.tree.insert(
                "", "end", values=("Carga útil [kg]", f"{result.payload.payload_kg:.3f}")
            )
            self.tree.insert(
                "", "end", values=("Critério limitante", result.payload.limiting)
            )
        if result.lateral is not None:
            self.tree.insert(
                "", "end",
                values=("Cn_beta [1/rad]", f"{result.lateral.cn_beta:+.4f}"),
            )
            self.tree.insert(
                "", "end",
                values=("Cl_beta [1/rad]", f"{result.lateral.cl_beta:+.4f}"),
            )
        if result.crosswind is not None:
            self.tree.insert(
                "", "end",
                values=(
                    "Derrapagem por vento de través [°]",
                    f"{result.crosswind.beta_deg:.1f}",
                ),
            )
        if result.tail_wake is not None:
            tw = result.tail_wake
            self.tree.insert("", "end", values=("dε/dα no profundor", f"{tw.depsilon:.3f}"))
            self.tree.insert("", "end", values=("Eficiência do profundor", f"{tw.efficiency:.2f}"))
        if result.structure is not None:
            spar = result.structure.spar
            self.tree.insert("", "end", values=("Longarina", spar.section.label))
            self.tree.insert(
                "", "end",
                values=("Flecha na ponta [mm]", f"{spar.tip_deflection * 1000:.1f}"),
            )
            self.tree.insert(
                "", "end",
                values=(
                    "Massa vazia estimada [kg]",
                    f"{result.structure.empty_mass_kg:.3f}",
                ),
            )
        for warning in result.polar.warnings:
            self.tree.insert("", "end", values=("atenção", warning[:80]))
        for source in (
            result.lateral.warnings() if result.lateral is not None else [],
            result.crosswind.warnings() if result.crosswind is not None else [],
            result.tail_wake.warnings if result.tail_wake is not None else [],
            result.structure.warnings if result.structure is not None else [],
        ):
            for warning in source:
                self.tree.insert("", "end", values=("atenção", warning[:80]))
        if result.aircraft is not None:
            self.aircraft = result.aircraft
            self._refresh_all()

    # ------------------------------------------------------------------ #
    # Ações do editor
    # ------------------------------------------------------------------ #
    def _current_surface(self) -> Optional[LiftingSurface]:
        if not self.aircraft.surfaces:
            return None
        index = min(self.surface_index, len(self.aircraft.surfaces) - 1)
        return self.aircraft.surfaces[index]

    def _open_plane(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Aeronave", filetypes=[("YAML", "*.yaml *.yml"), ("Todos", "*.*")]
        )
        if not chosen:
            return
        try:
            self.aircraft = Aircraft.load(chosen)
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Aeronave", f"Não foi possível ler o arquivo:\n{error}")
            return
        self.plane_file.set(chosen)
        self.surface_index = 0
        self._refresh_all()

    def _save_plane(self) -> None:
        target = self.plane_file.get().strip() or "config/aeronave.yaml"
        try:
            self.aircraft.cg_x = self.cg_x.get(self.aircraft.cg_x)
            self.aircraft.empty_mass_kg = self.empty_mass.get(self.aircraft.empty_mass_kg)
            self.aircraft.validate()
            path = self.aircraft.save(target)
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Aeronave", f"Não foi possível salvar:\n{error}")
            return
        messagebox.showinfo("Aeronave", f"Gravada em {path}.")

    def _import_xflr5(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Plano do XFLR5", filetypes=[("XML", "*.xml"), ("Todos", "*.*")]
        )
        if not chosen:
            return
        from aircraft.xflr5 import import_plane

        try:
            self.aircraft, warnings = import_plane(chosen)
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("XFLR5", f"Não foi possível importar:\n{error}")
            return
        self.surface_index = 0
        self._refresh_all()
        if warnings:
            messagebox.showwarning("XFLR5", "\n\n".join(warnings[:6]))

    def _load_example(self) -> None:
        self.aircraft = example_aircraft()
        self.surface_index = 0
        self._refresh_all()

    def _on_surface_change(self, _event=None) -> None:
        self.surface_index = max(0, self.surface_combo.current())
        self._refresh_surface()
        self._refresh_sections()
        self._refresh_controls()
        self._refresh_trim_options()
        self._draw_planform()

    def _add_surface(self) -> None:
        self.aircraft.surfaces.append(
            LiftingSurface(
                name=f"superfície {len(self.aircraft.surfaces) + 1}",
                kind=SURFACE_HTAIL,
                sections=[Section(y=0.0, chord=0.15), Section(y=0.25, chord=0.12)],
                position=(0.7, 0.0, 0.0),
                n_span=8, n_chord=4,
            )
        )
        self.surface_index = len(self.aircraft.surfaces) - 1
        self._refresh_all()

    def _remove_surface(self) -> None:
        surface = self._current_surface()
        if surface is None:
            return
        if surface.kind == SURFACE_WING and sum(
            1 for s in self.aircraft.surfaces if s.kind == SURFACE_WING
        ) <= 1:
            messagebox.showwarning(
                "Aeronave", "A aeronave precisa de ao menos uma asa principal."
            )
            return
        self.aircraft.surfaces.remove(surface)
        self.surface_index = 0
        self._refresh_all()

    def _apply_surface(self) -> None:
        surface = self._current_surface()
        if surface is None:
            return
        surface.kind = self.surface_kind.get()
        surface.incidence = self.surface_incidence.get(surface.incidence)
        surface.position = (
            self.surface_x.get(surface.position[0]),
            surface.position[1],
            self.surface_z.get(surface.position[2]),
        )
        surface.n_span = max(2, self.n_span.get(surface.n_span))
        surface.n_chord = max(1, self.n_chord.get(surface.n_chord))
        surface.symmetric = bool(self.symmetric.get())
        # 0 = vertical para cima, + = topo para fora, 180 = para baixo.
        surface.tilt = (self.surface_tilt.get(surface.tilt)
                        if surface.kind == SURFACE_VTAIL else 0.0)
        self._refresh_all()

    def _on_section_select(self, _event=None) -> None:
        surface = self._current_surface()
        selection = self.sections.selection()
        if surface is None or not selection:
            return
        index = self.sections.index(selection[0])
        section = surface.sections[index]
        self.section_y.set(section.y)
        self.section_chord.set(section.chord)
        self.section_offset.set(section.offset)
        self.section_twist.set(section.twist)
        self.section_dihedral.set(section.dihedral)
        self.section_airfoil.set(section.airfoil)

    def _add_section(self) -> None:
        surface = self._current_surface()
        if surface is None:
            return
        last = surface.sections[-1]
        surface.sections.append(
            Section(
                y=last.y + 0.20, chord=last.chord * 0.85, offset=last.offset,
                twist=last.twist, dihedral=last.dihedral, airfoil=last.airfoil,
            )
        )
        self._refresh_sections()
        self._refresh_controls()
        self._refresh_trim_options()
        self._draw_planform()

    def _apply_section(self) -> None:
        surface = self._current_surface()
        selection = self.sections.selection()
        if surface is None or not selection:
            messagebox.showinfo("Seções", "Selecione uma seção na tabela.")
            return
        index = self.sections.index(selection[0])
        section = surface.sections[index]
        section.y = self.section_y.get(section.y)
        section.chord = self.section_chord.get(section.chord)
        section.offset = self.section_offset.get(section.offset)
        section.twist = self.section_twist.get(section.twist)
        section.dihedral = self.section_dihedral.get(section.dihedral)
        section.airfoil = self.section_airfoil.get().strip()
        surface.sections.sort(key=lambda s: s.y)
        self._refresh_sections()
        self._refresh_controls()
        self._refresh_trim_options()
        self._draw_planform()

    def _remove_section(self) -> None:
        surface = self._current_surface()
        selection = self.sections.selection()
        if surface is None or not selection:
            return
        if len(surface.sections) <= 2:
            messagebox.showwarning(
                "Seções", "Uma superfície precisa de ao menos duas seções."
            )
            return
        index = self.sections.index(selection[0])
        del surface.sections[index]
        self._refresh_sections()
        self._refresh_controls()
        self._refresh_trim_options()
        self._draw_planform()

    def _refresh_airfoils(self) -> None:
        """Lê a pasta de perfis e preenche a lista de escolha."""
        folder = Path(self.folder_var.get() or "inputs/profiles_selection")
        names: List[str] = []
        if folder.is_dir():
            names = sorted(
                {p.stem for p in folder.iterdir() if p.suffix.lower() in (".dat", ".txt")}
            )
        self.airfoil_combo["values"] = names

    # ------------------------------------------------------------------ #
    def _refresh_all(self) -> None:
        self._refresh_surface_list()
        self._refresh_surface()
        self._refresh_sections()
        self._refresh_controls()
        self._refresh_trim_options()
        self._refresh_airfoils()
        self._draw_planform()
        self.cg_x.set(self.aircraft.cg_x)
        self.empty_mass.set(self.aircraft.empty_mass_kg)
        try:
            wing = self.aircraft.wing
            self.plane_info.set(
                f"S = {wing.area:.4f} m² · b = {wing.span:.3f} m · AR = "
                f"{wing.aspect_ratio:.2f} · MAC = {wing.mean_aerodynamic_chord:.4f} m "
                f"· V_H = {self.aircraft.tail_volume():.2f}"
            )
        except Exception:  # noqa: BLE001
            self.plane_info.set("aeronave sem asa principal definida")

    def _refresh_surface_list(self) -> None:
        names = [f"{s.name}  ({s.kind})" for s in self.aircraft.surfaces]
        self.surface_combo["values"] = names
        if names:
            self.surface_index = min(self.surface_index, len(names) - 1)
            self.surface_combo.current(self.surface_index)

    def _refresh_surface(self) -> None:
        surface = self._current_surface()
        if surface is None:
            return
        self.surface_kind.set(surface.kind)
        self.surface_incidence.set(surface.incidence)
        self.surface_x.set(surface.position[0])
        self.surface_z.set(surface.position[2])
        self.surface_tilt.set(surface.tilt)
        self.n_span.set(surface.n_span)
        self.n_chord.set(surface.n_chord)
        self.symmetric.set(surface.symmetric)

    def _refresh_sections(self) -> None:
        self.sections.delete(*self.sections.get_children())
        surface = self._current_surface()
        if surface is None:
            return
        for section in surface.sections:
            self.sections.insert(
                "", "end",
                values=(
                    f"{section.y:.3f}", f"{section.chord:.3f}",
                    f"{section.offset:.3f}", f"{section.twist:.2f}",
                    f"{section.dihedral:.2f}", section.airfoil,
                ),
            )

    # ------------------------------------------------------------------ #
    def _draw_planform(self) -> None:
        """Desenha a planta da aeronave no canvas."""
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 120)

        drawable = [s for s in self.aircraft.surfaces if s.kind != SURFACE_VTAIL]
        if not drawable:
            return

        ys, xs = [], []
        for surface in drawable:
            span = surface.sections[-1].y
            ys.extend([-span, span] if surface.symmetric else [0.0, span])
            for section in surface.sections:
                xs.append(surface.position[0] + section.offset)
                xs.append(surface.position[0] + section.offset + section.chord)
        if not xs or not ys:
            return

        y_min, y_max = min(ys), max(ys)
        x_min, x_max = min(xs), max(xs)
        margin = 14
        scale = min(
            (width - 2 * margin) / max(y_max - y_min, 1e-6),
            (height - 2 * margin) / max(x_max - x_min, 1e-6),
        )

        def to_screen(y: float, x: float):
            sx = margin + (y - y_min) * scale
            sy = margin + (x - x_min) * scale
            return sx, sy

        palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")
        for index, surface in enumerate(drawable):
            colour = palette[index % len(palette)]
            mirrors = (1.0, -1.0) if surface.symmetric else (1.0,)
            for mirror in mirrors:
                points = []
                for section in surface.sections:
                    points.append(
                        to_screen(mirror * section.y,
                                  surface.position[0] + section.offset)
                    )
                for section in reversed(surface.sections):
                    points.append(
                        to_screen(
                            mirror * section.y,
                            surface.position[0] + section.offset + section.chord,
                        )
                    )
                flat = [c for point in points for c in point]
                canvas.create_polygon(
                    flat, outline=colour, fill=colour, stipple="gray25", width=2
                )

        cg = to_screen(0.0, self.aircraft.cg_x)
        canvas.create_oval(
            cg[0] - 4, cg[1] - 4, cg[0] + 4, cg[1] + 4,
            fill="#B22222", outline="#B22222",
        )
        canvas.create_text(
            cg[0] + 14, cg[1], text="CG", fill="#B22222", font=("", 8), anchor="w"
        )


def _format_list(values: Any) -> str:
    """Lista numérica em texto separado por vírgula, sem zeros à toa."""
    formatted = []
    for value in values or []:
        number = float(value)
        formatted.append(
            f"{number:g}" if number != int(number) else str(int(number))
        )
    return ", ".join(formatted)


def _parse_list(text: str) -> List[float]:
    """Texto de volta a números positivos.

    A vírgula é ambígua em português: serve de separador de lista e de
    separador decimal. A regra adotada é a que não surpreende ninguém — se
    houver **ponto e vírgula** no texto, ele é o separador da lista e a
    vírgula vale como decimal ("0,5; 0,75; 1"); se não houver, a vírgula
    separa a lista ("0.5, 0.75, 1"). Espaço separa nos dois casos.

    Valores ilegíveis ou não positivos são descartados em silêncio: o campo é
    uma lista de compras, não uma equação.
    """
    raw = str(text)
    if ";" in raw:
        pieces = raw.replace(" ", ";").split(";")
        pieces = [piece.replace(",", ".") for piece in pieces]
    else:
        pieces = raw.replace(" ", ",").split(",")

    values: List[float] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        try:
            number = float(piece)
        except ValueError:
            continue
        if number > 0:
            values.append(number)
    return values


def _fmt(value: Any) -> str:
    """Formata um valor do resumo."""
    if isinstance(value, float):
        return "n/d" if not math.isfinite(value) else f"{value:.4f}"
    return str(value)

"""Aba de análise de sensibilidade a imprecisões construtivas."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, List

from core.config import AppConfig
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext
from pipelines.sensitivity import SensitivityPipelineResult, run_sensitivity

logger = get_logger(__name__)

#: Métricas cujo peso no índice de sensibilidade é editável na interface.
INDEX_METRICS = ("CLmax", "CLref", "CDref", "CL_CDref", "CMref", "alpha_stall")


class SensitivityTab(BaseTab):
    """Interface do pipeline de sensibilidade construtiva."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        self.weight_vars: Dict[str, tk.StringVar] = {}
        super().__init__(
            master, app, "Sensibilidade a imprecisões construtivas", "profiles_sensitivity"
        )

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Controles dos três modelos de defeito e do índice."""
        # --- rugosidade ------------------------------------------------------ #
        rough_box = ttk.LabelFrame(parent, text="Rugosidade de superfície")
        rough_box.pack(fill="x", padx=6, pady=6)

        self.roughness_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            rough_box, text="Simular rugosidade", variable=self.roughness_enabled
        ).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)

        self.k_min = LabeledEntry(rough_box, "Rugosidade mínima [c]", 0.0001, "float", width=10)
        self.k_max = LabeledEntry(rough_box, "Rugosidade máxima [c]", 0.0015, "float", width=10)
        self.k_levels = LabeledEntry(rough_box, "Número de níveis", 3, "int", width=10)
        self.k_min.grid(row=1, column=0, sticky="ew")
        self.k_max.grid(row=1, column=1, sticky="ew")
        self.k_levels.grid(row=2, column=0, sticky="ew")

        self.force_transition = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            rough_box,
            text="Antecipar a transição laminar-turbulenta (efeito dominante)",
            variable=self.force_transition,
        ).grid(row=3, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(
            rough_box,
            text="A rugosidade é modelada de duas formas: ruído geométrico na superfície "
                 "e deslocamento da transição para montante. Em baixo Reynolds o segundo "
                 "mecanismo domina o aumento de arrasto.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=6)
        rough_box.columnconfigure(0, weight=1)
        rough_box.columnconfigure(1, weight=1)

        # --- abaulamento ------------------------------------------------------ #
        wav_box = ttk.LabelFrame(parent, text="Abaulamento entre nervuras")
        wav_box.pack(fill="x", padx=6, pady=6)

        self.waviness_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            wav_box, text="Simular abaulamento", variable=self.waviness_enabled
        ).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)

        self.le_sheeting = LabeledEntry(wav_box, "Chapeamento BA até [c]", 0.15, "float", width=10)
        self.te_sheeting = LabeledEntry(wav_box, "Chapeamento BF desde [c]", 0.85, "float", width=10)
        self.le_sheeting.grid(row=1, column=0, sticky="ew")
        self.te_sheeting.grid(row=1, column=1, sticky="ew")

        ttk.Label(wav_box, text="Amplitudes [c], separadas por vírgula:").grid(
            row=2, column=0, columnspan=2, sticky="w", **PADDING
        )
        self.waviness_amplitudes = tk.StringVar(value="0.005, 0.010, 0.020")
        ttk.Entry(wav_box, textvariable=self.waviness_amplitudes).grid(
            row=3, column=0, columnspan=2, sticky="ew", **PADDING
        )

        self.lower_factor = LabeledEntry(
            wav_box, "Fator do intradorso", 1.0, "float", width=10,
            tooltip="1 = simétrico · 0 = só extradorso · negativo = oposto",
        )
        self.lower_factor.grid(row=4, column=0, sticky="ew")
        ttk.Label(
            wav_box,
            text="Só a região entre os chapeamentos abaula. A perturbação vai suavemente "
                 "a zero nas bordas, evitando degraus geométricos artificiais.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
        wav_box.columnconfigure(0, weight=1)
        wav_box.columnconfigure(1, weight=1)

        # --- nervuras (geometria real) ----------------------------------------- #
        rib_box = ttk.LabelFrame(parent, text="Geometria real da asa (opcional)")
        rib_box.pack(fill="x", padx=6, pady=6)

        self.chord_mm = LabeledEntry(rib_box, "Corda local [mm]", 0.0, "float", width=10)
        self.rib_spacing_mm = LabeledEntry(
            rib_box, "Espaçamento de nervuras [mm]", 0.0, "float", width=10
        )
        self.chord_mm.grid(row=0, column=0, sticky="ew")
        self.rib_spacing_mm.grid(row=0, column=1, sticky="ew")

        self.bay_cv = LabeledEntry(
            rib_box, "Variação entre vãos", 0.35, "float", width=10,
            tooltip="0 = todos os vãos idênticos; 0.35 = ±35% de variação",
        )
        self.bay_cv.grid(row=1, column=0, sticky="ew")

        self.bay_info = tk.StringVar(value="")
        ttk.Label(
            rib_box, textvariable=self.bay_info, foreground="#0072B2", font=("", 8),
        ).grid(row=1, column=1, sticky="w", padx=6)
        for widget in (self.chord_mm.entry, self.rib_spacing_mm.entry):
            widget.bind("<KeyRelease>", lambda _e: self._update_bay_info())

        ttk.Label(
            rib_box,
            text="Com os dois valores preenchidos, o número de bolhas passa a sair da "
                 "geometria real (uma por vão de nervura) em vez do número abstrato. "
                 "São medidas de régua. Deixe em 0 para usar o modo simplificado.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=6)
        rib_box.columnconfigure(0, weight=1)
        rib_box.columnconfigure(1, weight=1)

        # --- bordo de fuga ------------------------------------------------------ #
        te_box = ttk.LabelFrame(parent, text="Folga no bordo de fuga")
        te_box.pack(fill="x", padx=6, pady=6)

        self.gap_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            te_box, text="Simular fechamento imperfeito do bordo de fuga",
            variable=self.gap_enabled,
        ).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)

        ttk.Label(te_box, text="Aberturas [c], separadas por vírgula:").grid(
            row=1, column=0, columnspan=2, sticky="w", **PADDING
        )
        self.gap_values = tk.StringVar(value="0.0006, 0.0015")
        ttk.Entry(te_box, textvariable=self.gap_values).grid(
            row=2, column=0, columnspan=2, sticky="ew", **PADDING
        )
        self.gap_ramp = LabeledEntry(te_box, "Extensão da rampa [c]", 0.10, "float", width=10)
        self.gap_ramp.grid(row=3, column=0, sticky="ew")
        ttk.Label(
            te_box,
            text="Altera a condição de Kutta: engrossa a esteira e desloca o CM — "
                 "efeito distinto dos demais defeitos.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=6)
        te_box.columnconfigure(0, weight=1)

        # --- Monte Carlo -------------------------------------------------------- #
        mc_box = ttk.LabelFrame(parent, text="Realizações (Monte Carlo)")
        mc_box.pack(fill="x", padx=6, pady=6)

        self.mc_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            mc_box, text="Rodar múltiplas realizações por caso de defeito",
            variable=self.mc_enabled, command=self._update_cost_estimate,
        ).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)

        self.mc_n = LabeledEntry(mc_box, "Nº de realizações", 10, "int", width=10)
        self.mc_n.grid(row=1, column=0, sticky="ew")
        self.mc_n.entry.bind("<KeyRelease>", lambda _e: self._update_cost_estimate())

        self.mc_cost = tk.StringVar(value="")
        ttk.Label(
            mc_box, textvariable=self.mc_cost, foreground="#B8860B", font=("", 8),
        ).grid(row=1, column=1, sticky="w", padx=6)

        ttk.Label(
            mc_box,
            text="Cada vão de nervura recebe amplitude sorteada. O índice deixa de ser "
                 "um número e passa a ter média e desvio — permitindo saber se a "
                 "diferença entre dois perfis é maior que a variabilidade da própria "
                 "fabricação. Multiplica o tempo de execução.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=6)
        mc_box.columnconfigure(0, weight=1)

        # --- bordo de ataque --------------------------------------------------- #
        le_box = ttk.LabelFrame(parent, text="Protuberância no bordo de ataque")
        le_box.pack(fill="x", padx=6, pady=6)

        self.le_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            le_box, text="Simular defeito no bordo de ataque", variable=self.le_enabled
        ).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)

        self.le_position = LabeledEntry(le_box, "Posição [c]", 0.02, "float", width=10)
        self.le_width = LabeledEntry(le_box, "Largura [c]", 0.02, "float", width=10)
        self.le_position.grid(row=1, column=0, sticky="ew")
        self.le_width.grid(row=1, column=1, sticky="ew")

        ttk.Label(le_box, text="Amplitudes [c], separadas por vírgula:").grid(
            row=2, column=0, columnspan=2, sticky="w", **PADDING
        )
        self.le_amplitudes = tk.StringVar(value="0.002, 0.005")
        ttk.Entry(le_box, textvariable=self.le_amplitudes).grid(
            row=3, column=0, columnspan=2, sticky="ew", **PADDING
        )

        ttk.Label(le_box, text="Superfície:").grid(row=4, column=0, sticky="w", **PADDING)
        self.le_surface = tk.StringVar(value="upper")
        ttk.Combobox(
            le_box, textvariable=self.le_surface,
            values=["upper", "lower", "both"], state="readonly", width=10,
        ).grid(row=4, column=1, sticky="w", **PADDING)

        ttk.Label(le_box, text="Tipo:").grid(row=5, column=0, sticky="w", **PADDING)
        self.le_sign = tk.StringVar(value="protuberância")
        ttk.Combobox(
            le_box, textvariable=self.le_sign,
            values=["protuberância", "amassado"], state="readonly", width=14,
        ).grid(row=5, column=1, sticky="w", **PADDING)
        le_box.columnconfigure(0, weight=1)
        le_box.columnconfigure(1, weight=1)

        # --- índice de sensibilidade ------------------------------------------- #
        index_box = ttk.LabelFrame(parent, text="Índice de sensibilidade")
        index_box.pack(fill="x", padx=6, pady=6)

        self.include_combined = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            index_box, text="Incluir o caso com todos os defeitos combinados",
            variable=self.include_combined,
        ).grid(row=0, column=0, columnspan=4, sticky="w", **PADDING)

        self.worst_case = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            index_box, text="Agregar pelo pior caso (em vez da média)",
            variable=self.worst_case,
        ).grid(row=1, column=0, columnspan=4, sticky="w", **PADDING)

        ttk.Label(index_box, text="Pesos das métricas no índice:").grid(
            row=2, column=0, columnspan=4, sticky="w", **PADDING
        )
        defaults = {
            "CLmax": 0.25, "CLref": 0.20, "CDref": 0.20,
            "CL_CDref": 0.20, "CMref": 0.05, "alpha_stall": 0.10,
        }
        for index, metric in enumerate(INDEX_METRICS):
            row, column = 3 + index // 3, (index % 3) * 2
            ttk.Label(index_box, text=metric).grid(row=row, column=column, sticky="e", padx=4)
            var = tk.StringVar(value=str(defaults[metric]))
            ttk.Entry(index_box, textvariable=var, width=8).grid(
                row=row, column=column + 1, sticky="w", padx=4
            )
            self.weight_vars[metric] = var

        self.save_geometries = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            index_box, text="Salvar as geometrias deformadas em .dat",
            variable=self.save_geometries,
        ).grid(row=6, column=0, columnspan=4, sticky="w", **PADDING)

    # ------------------------------------------------------------------ #
    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Tabela de robustez."""
        frame = ttk.LabelFrame(parent, text="Ranking de robustez (menor índice = mais robusto)")
        frame.pack(fill="both", expand=True)

        columns = ("pos", "perfil", "indice", "desvio", "robustez", "falhas")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=9)
        for column, text, width in (
            ("pos", "#", 40), ("perfil", "Perfil", 150),
            ("indice", "Índice", 75), ("desvio", "± desvio", 75),
            ("robustez", "Robustez", 75), ("falhas", "Falhas", 55),
        ):
            self.tree.heading(column, text=text)
            self.tree.column(column, width=width, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        ttk.Button(
            frame, text="Gráficos do perfil selecionado (mapa das imperfeições, estol, resposta, tolerâncias)",
            command=self.show_profile_plots,
        ).grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=4)
        self.tree.bind("<Double-1>", lambda _e: self.show_profile_plots())

    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        """Preenche a aba a partir da configuração."""
        super().load_from_config(config)
        construction = config.construction

        self.roughness_enabled.set(construction.roughness.enabled)
        self.k_min.set(construction.roughness.k_min)
        self.k_max.set(construction.roughness.k_max)
        self.k_levels.set(construction.roughness.n_levels)
        self.force_transition.set(construction.roughness.force_transition)

        self.waviness_enabled.set(construction.waviness.enabled)
        self.le_sheeting.set(construction.waviness.le_sheeting_end)
        self.te_sheeting.set(construction.waviness.te_sheeting_start)
        self.waviness_amplitudes.set(
            ", ".join(f"{a:g}" for a in construction.waviness.amplitudes)
        )
        self.lower_factor.set(construction.waviness.lower_surface_factor)

        self.le_enabled.set(construction.leading_edge.enabled)
        self.le_position.set(construction.leading_edge.position)
        self.le_width.set(construction.leading_edge.width)
        self.le_amplitudes.set(
            ", ".join(f"{a:g}" for a in construction.leading_edge.amplitudes)
        )
        self.le_surface.set(construction.leading_edge.surface)
        self.le_sign.set(
            "protuberância" if construction.leading_edge.sign >= 0 else "amassado"
        )

        self.chord_mm.set(construction.waviness.chord_mm)
        self.rib_spacing_mm.set(construction.waviness.rib_spacing_mm)
        self.bay_cv.set(construction.waviness.bay_amplitude_cv)
        self._update_bay_info()

        self.gap_enabled.set(construction.trailing_gap.enabled)
        self.gap_values.set(", ".join(f"{g:g}" for g in construction.trailing_gap.gaps))
        self.gap_ramp.set(construction.trailing_gap.ramp_length)

        self.mc_enabled.set(construction.monte_carlo.enabled)
        self.mc_n.set(construction.monte_carlo.n_realizations)
        self._update_cost_estimate()

        self.include_combined.set(construction.include_combined)
        self.worst_case.set(construction.aggregate_worst_case)
        for metric, var in self.weight_vars.items():
            var.set(str(construction.sensitivity_weights.get(metric, 0.0)))

    def apply_to_config(self, config: AppConfig) -> None:
        """Transfere os campos da aba para a configuração."""
        self.apply_common_to_config(config)
        construction = config.construction

        construction.roughness.enabled = bool(self.roughness_enabled.get())
        construction.roughness.k_min = self.k_min.get(construction.roughness.k_min)
        construction.roughness.k_max = self.k_max.get(construction.roughness.k_max)
        construction.roughness.n_levels = self.k_levels.get(construction.roughness.n_levels)
        construction.roughness.force_transition = bool(self.force_transition.get())

        construction.waviness.enabled = bool(self.waviness_enabled.get())
        construction.waviness.le_sheeting_end = self.le_sheeting.get(
            construction.waviness.le_sheeting_end
        )
        construction.waviness.te_sheeting_start = self.te_sheeting.get(
            construction.waviness.te_sheeting_start
        )
        construction.waviness.amplitudes = _parse_list(
            self.waviness_amplitudes.get(), construction.waviness.amplitudes
        )
        construction.waviness.lower_surface_factor = self.lower_factor.get(
            construction.waviness.lower_surface_factor
        )

        construction.leading_edge.enabled = bool(self.le_enabled.get())
        construction.leading_edge.position = self.le_position.get(
            construction.leading_edge.position
        )
        construction.leading_edge.width = self.le_width.get(construction.leading_edge.width)
        construction.leading_edge.amplitudes = _parse_list(
            self.le_amplitudes.get(), construction.leading_edge.amplitudes
        )
        construction.leading_edge.surface = self.le_surface.get()
        construction.leading_edge.sign = (
            1.0 if self.le_sign.get() == "protuberância" else -1.0
        )

        construction.waviness.chord_mm = self.chord_mm.get(0.0) or 0.0
        construction.waviness.rib_spacing_mm = self.rib_spacing_mm.get(0.0) or 0.0
        construction.waviness.bay_amplitude_cv = self.bay_cv.get(
            construction.waviness.bay_amplitude_cv
        )

        construction.trailing_gap.enabled = bool(self.gap_enabled.get())
        construction.trailing_gap.gaps = _parse_list(
            self.gap_values.get(), construction.trailing_gap.gaps
        )
        construction.trailing_gap.ramp_length = self.gap_ramp.get(
            construction.trailing_gap.ramp_length
        )

        construction.monte_carlo.enabled = bool(self.mc_enabled.get())
        construction.monte_carlo.n_realizations = max(
            1, self.mc_n.get(construction.monte_carlo.n_realizations)
        )

        construction.include_combined = bool(self.include_combined.get())
        construction.aggregate_worst_case = bool(self.worst_case.get())

        weights: Dict[str, float] = {}
        for metric, var in self.weight_vars.items():
            try:
                value = float(var.get().replace(",", "."))
            except ValueError:
                value = 0.0
            if value > 0:
                weights[metric] = value
        if not weights:
            raise ValueError(
                "Defina ao menos um peso positivo para o índice de sensibilidade."
            )
        construction.sensitivity_weights = weights

    # ------------------------------------------------------------------ #
    def execute(self, context: RunContext) -> SensitivityPipelineResult:
        """Executa o pipeline de sensibilidade construtiva."""
        return run_sensitivity(
            context,
            input_folder=self.folder_var.get() or None,
            profile_filter=self.profile_filter(),
            save_defect_geometries=bool(self.save_geometries.get()),
            generate_plots=bool(self.generate_plots.get()),
            generate_report=bool(self.generate_report.get()),
        )

    def _update_bay_info(self) -> None:
        """Mostra quantos vãos a geometria informada produz."""
        from construction.waviness import bay_count
        from core.config import WavinessConfig

        chord = self.chord_mm.get(0.0) or 0.0
        spacing = self.rib_spacing_mm.get(0.0) or 0.0
        if chord <= 0 or spacing <= 0:
            self.bay_info.set("modo simplificado")
            return
        config = WavinessConfig(
            le_sheeting_end=self.le_sheeting.get(0.15),
            te_sheeting_start=self.te_sheeting.get(0.85),
            chord_mm=chord,
            rib_spacing_mm=spacing,
        )
        self.bay_info.set(f"→ {bay_count(config)} vão(s) entre nervuras")

    def _update_cost_estimate(self) -> None:
        """Estima o efeito do Monte Carlo sobre o número de execuções."""
        if not self.mc_enabled.get():
            self.mc_cost.set("")
            return
        n = max(1, self.mc_n.get(10))
        self.mc_cost.set(f"→ ~{n}× mais execuções do XFOIL")

    def show_profile_plots(self) -> None:
        """Abre os gráficos do perfil selecionado no ranking."""
        result = getattr(self, "last_result", None)
        if result is None or not getattr(result, "results", None):
            messagebox.showinfo("Sensibilidade", "Rode a análise primeiro.")
            return
        sel = self.tree.selection()
        name = self.tree.item(sel[0])["values"][1] if sel else None
        chosen = next((r for r in result.results if str(r.profile) == str(name)), None)
        if chosen is None:
            chosen = result.results[0]
        cfg = self.app.app_config.construction
        _profile_plots_window(self, chosen, cfg.tolerance_loss_percent,
                              cfg.tolerance_stall_deg, cfg.tolerance_clmax)

    def on_success(self, result: SensitivityPipelineResult) -> None:
        """Popula o ranking de robustez."""
        self.tree.delete(*self.tree.get_children())
        for row in result.robust_ranking:
            index = row.get("sensitivity_index")
            robustness = row.get("robustness")
            self.tree.insert(
                "", "end",
                values=(
                    row.get("rank"),
                    row.get("profile"),
                    _fmt(index),
                    _fmt(row.get("sensitivity_std")),
                    _fmt(robustness),
                    row.get("n_failed", 0),
                ),
            )


def _table(frame: ttk.Frame, rows: List[Dict[str, Any]], first_width: int = 220) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    tree = ttk.Treeview(frame, columns=cols, show="headings", height=min(len(rows), 12))
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=first_width if c == cols[0] else 115,
                    anchor="w" if c == cols[0] else "center")
    for r in rows:
        tree.insert("", "end", values=[_cell(r[c]) for c in cols])
    tree.pack(fill="x", padx=8, pady=4)


def _cell(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "n/d" if not math.isfinite(value) else f"{value:.4g}"
    return str(value)


def _profile_plots_window(master: tk.Misc, result: Any, loss: float,
                          stall_deg: float = 1.0, clmax_tol: float = 0.05) -> None:
    """Janela com os gráficos de sensibilidade de um perfil."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    from construction.simulator import tolerance_limits
    from plots.sensitivity_plots import (
        RESPONSE_METRICS, build_defect_heatmap, build_dose_response, build_sensitivity_map,
        build_stall_figure, build_defect_schematic, build_monte_carlo_figure,
    )
    from construction.simulator import stall_table

    top = tk.Toplevel(master)
    top.title(f"Sensibilidade construtiva: {result.profile}")
    top.geometry("1400x820")
    nb = ttk.Notebook(top)
    nb.pack(fill="both", expand=True)
    figures = [
        ("Mapa das imperfeições", build_sensitivity_map(result)),
        ("Imperfeições no perfil", build_defect_schematic(result)),
        ("Estol e perda de CL", build_stall_figure(result, stall_deg, clmax_tol)),
        ("Mapa de calor", build_defect_heatmap(result)),
        ("Resposta à intensidade", build_dose_response(result, allowed_loss=loss)),
    ]
    mc = build_monte_carlo_figure(result)
    if mc is not None:
        figures.append(("Monte Carlo (desvio)", mc))
    for title, fig in figures:
        frame = ttk.Frame(nb)
        nb.add(frame, text=title)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        NavigationToolbar2Tk(canvas, frame).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    frame = ttk.Frame(nb)
    nb.add(frame, text="Tabela do estol")
    ttk.Label(frame, text="Δα estol < 0: estol antecipado. ΔCLmax < 0: perda de CL máximo. "
                          "Ordenado pela perda de CLmax.").pack(anchor="w", padx=8, pady=6)
    _table(frame, stall_table(result), 200)
    ta = tolerance_limits(result, ["alpha_stall"], stall_deg, absolute=True)
    tc = {r["defeito"]: r for r in tolerance_limits(result, ["CLmax"], clmax_tol, absolute=True)}
    ttk.Label(frame, text=f"Tolerância [% da corda]: até onde o defeito antecipa o estol menos de "
                          f"{stall_deg:g}° e tira menos de {clmax_tol:g} de CLmax.").pack(anchor="w", padx=8)
    _table(frame, [{"defeito": r["defeito"], f"estol ≤ {stall_deg:g}°": r["alpha_stall [%c]"],
                    f"CLmax ≤ {clmax_tol:g}": tc.get(r["defeito"], {}).get("CLmax [%c]", "—")}
                   for r in ta], 300)

    rows = tolerance_limits(result, RESPONSE_METRICS, loss)
    frame = ttk.Frame(nb)
    nb.add(frame, text=f"Tolerâncias (perda ≤ {loss:g}%)")
    ttk.Label(frame, text=f"Maior intensidade de cada defeito [% da corda] com perda menor que "
                          f"{loss:g}% na métrica. \"> x\": nem o nível mais forte simulado chegou lá.",
              wraplength=1200).pack(anchor="w", padx=8, pady=6)
    if rows:
        cols = list(rows[0].keys())
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=8)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=260 if c == "defeito" else 120, anchor="w" if c == "defeito" else "center")
        for r in rows:
            tree.insert("", "end", values=[r[c] for c in cols])
        tree.pack(fill="both", expand=True, padx=8, pady=4)


def _parse_list(text: str, fallback: List[float]) -> List[float]:
    """Interpreta uma lista de números separados por vírgula."""
    values: List[float] = []
    for token in (text or "").replace(";", ",").split(","):
        token = token.strip().replace(",", ".")
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values or list(fallback)


def _fmt(value: Any) -> str:
    """Formata um número para a tabela."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/d"
    return "n/d" if not math.isfinite(number) else f"{number:.4f}"

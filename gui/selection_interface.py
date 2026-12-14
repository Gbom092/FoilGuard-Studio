"""Aba de seleção de perfis por TOPSIS."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional

from core.config import (
    CONFIG_CUSTOM,
    CONFIG_FLYING_WING,
    CONFIG_HTAIL,
    CONFIG_HTAIL_INVERTED,
    CONFIG_VTAIL,
    CONFIG_WING,
    AppConfig,
    MetricSpec,
)
from core.logging_setup import get_logger
from core.missions import mission_description, mission_names
from core.presets import apply_configuration_preset, preset_rationale
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry, MetricsTable
from iolayer.csv_export import format_comparison_text
from pipelines.context import RunContext
from pipelines.selection import SelectionResult, run_selection
from topsis.metrics import available_metrics

logger = get_logger(__name__)

#: Rótulos legíveis das configurações aerodinâmicas.
CONFIG_LABELS: Dict[str, str] = {
    CONFIG_WING: "Asa",
    CONFIG_FLYING_WING: "Asa voadora",
    CONFIG_HTAIL: "Empenagem horizontal",
    CONFIG_HTAIL_INVERTED: "Empenagem horizontal (perfil invertido)",
    CONFIG_VTAIL: "Empenagem vertical",
    CONFIG_CUSTOM: "Personalizada",
}
_LABEL_TO_CONFIG = {v: k for k, v in CONFIG_LABELS.items()}


FLOW_LABELS = {
    "none": "Nenhum",
    "panel": "Painéis (Cp, instantâneo)",
    "panel_lbm": "Painéis + túnel LBM-LES (lento)",
}


class SelectionTab(BaseTab):
    """Interface do pipeline de seleção."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Seleção de perfis por TOPSIS", "profiles_selection")

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Configuração aerodinâmica, missão, métricas, pesos e sensibilidade."""
        from gui.evaluator_box import EvaluatorBox

        self.evaluator = EvaluatorBox(
            parent, "XFOIL (referência; segundos por polar)",
            "NeuralFoil no lugar do XFOIL (~10 ms por polar)",
            "O NeuralFoil é uma rede treinada sobre o XFOIL: erro típico de poucos % em CL e CD, menos "
            "certeza perto do estol (CLmax e α de estol). Bom para triar centenas de perfis; para a "
            "decisão final, rode o topo do ranking no XFOIL.")
        self.evaluator.pack(fill="x", padx=6, pady=6)
        # --- configuração aerodinâmica ------------------------------------ #
        config_box = ttk.LabelFrame(parent, text="Configuração aerodinâmica")
        config_box.pack(fill="x", padx=6, pady=6)

        self.configuration = tk.StringVar(value=CONFIG_LABELS[CONFIG_WING])
        combo = ttk.Combobox(
            config_box, textvariable=self.configuration,
            values=list(CONFIG_LABELS.values()), state="readonly", width=36,
        )
        combo.grid(row=0, column=0, sticky="w", **PADDING)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset())
        ttk.Button(
            config_box, text="Restaurar pesos sugeridos", command=self._apply_preset
        ).grid(row=0, column=1, **PADDING)

        self.rationale = tk.StringVar(value=preset_rationale(CONFIG_WING))
        ttk.Label(
            config_box, textvariable=self.rationale, wraplength=520,
            foreground="#555555", font=("", 8), justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        # --- missão -------------------------------------------------------- #
        ttk.Label(config_box, text="Missão:").grid(row=2, column=0, sticky="w", **PADDING)
        self.mission = tk.StringVar(value="(nenhuma)")
        names = ["(nenhuma)"] + mission_names()
        mission_combo = ttk.Combobox(
            config_box, textvariable=self.mission, values=names,
            state="readonly", width=36,
        )
        mission_combo.grid(row=3, column=0, sticky="w", **PADDING)
        mission_combo.bind("<<ComboboxSelected>>", lambda _e: self._mission_changed())
        ttk.Button(
            config_box, text="Aplicar missão", command=self._apply_mission
        ).grid(row=3, column=1, **PADDING)

        self.mission_text = tk.StringVar(value="")
        ttk.Label(
            config_box, textvariable=self.mission_text, wraplength=520,
            foreground="#555555", font=("", 8), justify="left",
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))
        config_box.columnconfigure(0, weight=1)

        # --- métricas e pesos ---------------------------------------------- #
        metrics_box = ttk.LabelFrame(parent, text="Métricas e pesos do TOPSIS")
        metrics_box.pack(fill="both", expand=True, padx=6, pady=6)

        self.metrics_table = MetricsTable(metrics_box, available_metrics())
        self.metrics_table.pack(fill="both", expand=True, padx=4, pady=4)

        buttons = ttk.Frame(metrics_box)
        buttons.pack(fill="x", padx=4, pady=(0, 6))
        ttk.Button(
            buttons, text="Normalizar pesos (soma = 1)",
            command=self.metrics_table.normalize_weights,
        ).pack(side="left", padx=4)
        ttk.Label(
            buttons,
            text="'Alvo' aplica-se ao tipo alvo; 'Limite' aos tipos piso/teto.",
            foreground="#666666", font=("", 8),
        ).pack(side="left", padx=8)

        # --- método de normalização e ponderação --------------------------- #
        method_box = ttk.LabelFrame(parent, text="Método de decisão")
        method_box.pack(fill="x", padx=6, pady=6)

        ttk.Label(method_box, text="Normalização:").grid(row=0, column=0, sticky="w", **PADDING)
        self.normalization = tk.StringVar(value="vector")
        ttk.Combobox(
            method_box, textvariable=self.normalization,
            values=["vector", "linear_max", "minmax", "zscore"],
            state="readonly", width=14,
        ).grid(row=0, column=1, sticky="w", **PADDING)

        ttk.Label(method_box, text="Pesos:").grid(row=0, column=2, sticky="e", **PADDING)
        self.weighting = tk.StringVar(value="expert")
        ttk.Combobox(
            method_box, textvariable=self.weighting,
            values=["expert", "entropy", "critic", "hybrid"],
            state="readonly", width=14,
        ).grid(row=0, column=3, sticky="w", **PADDING)

        self.top_n = LabeledEntry(method_box, "Nº de vencedores", 5, "int", width=6)
        self.top_n.grid(row=1, column=0, columnspan=2, sticky="w")
        method_box.columnconfigure(1, weight=1)

        # --- trimagem e escoamento (herdados do FoilGuard) ----------------- #
        trim_box = ttk.LabelFrame(
            parent, text="Empenagem de referência (métricas CD_trim, CL_CD_trim, CLt_trim)"
        )
        trim_box.pack(fill="x", padx=6, pady=6)
        self.trim_vh = LabeledEntry(trim_box, "V_H", 0.50, "float", width=7)
        self.trim_sh = LabeledEntry(trim_box, "S_h/S", 0.18, "float", width=7)
        self.trim_ar = LabeledEntry(trim_box, "AR cauda", 4.0, "float", width=7)
        self.trim_cg = LabeledEntry(trim_box, "h_cg − h_ac", 0.05, "float", width=7,
                                    tooltip="CG atrás do centro aerodinâmico, em frações da corda.")
        for i, w in enumerate((self.trim_vh, self.trim_sh, self.trim_ar, self.trim_cg)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        self.extend_stall = LabeledEntry(
            trim_box, "Estender além do estol [°]", 4.0, "float", width=7,
            tooltip="Se o CL ainda sobe no fim da faixa, o XFOIL é rerodado com alpha_max maior "
                    "para medir a docilidade. 0 desativa.",
        )
        self.extend_stall.grid(row=2, column=0, columnspan=2, sticky="w")

        flow_box = ttk.LabelFrame(parent, text="Escoamento 2D no relatório")
        flow_box.pack(fill="x", padx=6, pady=6)
        self.flow_mode = tk.StringVar(value=FLOW_LABELS["panel"])
        ttk.Combobox(flow_box, textvariable=self.flow_mode, values=list(FLOW_LABELS.values()),
                     state="readonly", width=34).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)
        self.flow_top = LabeledEntry(flow_box, "Vencedores com figuras", 5, "int", width=6)
        self.flow_re = LabeledEntry(flow_box, "Reynolds do LBM", 3000, "float", width=8)
        self.flow_top.grid(row=1, column=0, sticky="w")
        self.flow_re.grid(row=1, column=1, sticky="w")

        # --- fases de voo, filtros, Pareto e incerteza ---------------------- #
        ext = ttk.LabelFrame(parent, text="Decisão: fases de voo, filtros, Pareto e incerteza")
        ext.pack(fill="x", padx=6, pady=6)
        ttk.Label(ext, text=("A carga útil (payload_kg) é uma métrica da tabela acima: marque e dê o peso. Ela usa "
                             "a asa, a propulsão e a pista de Missão › Carga útil."), foreground="#666666",
                  font=("", 8), wraplength=520, justify="left").grid(row=0, column=0, columnspan=4, sticky="w",
                                                                    padx=6)
        self.phases_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(ext, text="Métricas ponderadas por fase de voo (vários Reynolds)",
                        variable=self.phases_on).grid(row=1, column=0, columnspan=4, sticky="w", **PADDING)
        self.phases = LabeledEntry(ext, "Fases (nome Re peso; …)",
                                   "decolagem 200000 0.4; subida 300000 0.2; cruzeiro 400000 0.4", "str",
                                   width=46, tooltip="Cada perfil roda o XFOIL em cada Reynolds; as métricas viram "
                                                     "a média ponderada pelos pesos.")
        self.phases.grid(row=2, column=0, columnspan=4, sticky="ew")
        self.pareto_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(ext, text="Só a frente de Pareto entra no TOPSIS", variable=self.pareto_only).grid(
            row=3, column=0, columnspan=4, sticky="w", **PADDING)
        self.unc_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(ext, text="Ranking com incerteza (Monte Carlo nos pesos e nas métricas)",
                        variable=self.unc_on).grid(row=4, column=0, columnspan=4, sticky="w", **PADDING)
        self.unc_n = LabeledEntry(ext, "Sorteios", 400, "int", width=7)
        self.unc_w = LabeledEntry(ext, "Dispersão dos pesos [%]", 25.0, "float", width=7)
        self.unc_m = LabeledEntry(ext, "Ruído das métricas [%]", 3.0, "float", width=7,
                                  tooltip="Incerteza típica do XFOIL: 2 a 5 % em CL e CD.")
        for i, w in enumerate((self.unc_n, self.unc_w, self.unc_m)):
            w.grid(row=5 + i // 2, column=(i % 2) * 2, columnspan=2, sticky="w")
        ttk.Label(ext, text="Filtros práticos (0 = desligado; quem reprova sai da decisão):",
                  font=("", 8, "bold")).grid(row=7, column=0, columnspan=4, sticky="w", padx=6, pady=(6, 0))
        self.f_spar_x = LabeledEntry(ext, "Longarina x/c", 0.0, "float", width=7)
        self.f_spar_t = LabeledEntry(ext, "Espessura mín. na longarina [%]", 0.0, "float", width=7)
        self.f_cm = LabeledEntry(ext, "|CMref| máximo", 0.0, "float", width=7)
        self.f_te = LabeledEntry(ext, "Bordo de fuga mín. [%]", 0.0, "float", width=7)
        self.f_curv = LabeledEntry(ext, "Curvatura máx. [1/c]", 0.0, "float", width=7,
                                   tooltip="Fora dos primeiros 5 % da corda. Entelagem e balsa: ~10 a 20.")
        for i, w in enumerate((self.f_spar_x, self.f_spar_t, self.f_cm, self.f_te, self.f_curv)):
            w.grid(row=8 + i // 2, column=(i % 2) * 2, columnspan=2, sticky="w")
        self.f_reflex = tk.BooleanVar(value=False)
        ttk.Checkbutton(ext, text="Sem reflexo no bordo de fuga", variable=self.f_reflex).grid(
            row=11, column=0, columnspan=4, sticky="w", **PADDING)

        # --- sensibilidade dos pesos ---------------------------------------- #
        sens_box = ttk.LabelFrame(parent, text="Análise de sensibilidade dos pesos")
        sens_box.pack(fill="x", padx=6, pady=6)

        self.sensitivity_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            sens_box, text="Testar a estabilidade do ranking",
            variable=self.sensitivity_enabled,
        ).grid(row=0, column=0, columnspan=4, sticky="w", **PADDING)

        self.weight_min = LabeledEntry(sens_box, "Peso mínimo", 0.05, "float", width=8)
        self.weight_max = LabeledEntry(sens_box, "Peso máximo", 0.50, "float", width=8)
        self.weight_step = LabeledEntry(sens_box, "Passo", 0.05, "float", width=8)
        self.weight_min.grid(row=1, column=0, sticky="w")
        self.weight_max.grid(row=1, column=1, sticky="w")
        self.weight_step.grid(row=1, column=2, sticky="w")

        self.optimize_weights = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            sens_box, text="Otimizar pesos automaticamente (busca ranking robusto)",
            variable=self.optimize_weights,
        ).grid(row=2, column=0, columnspan=4, sticky="w", **PADDING)
        ttk.Label(
            sens_box,
            text="A otimização usa evolução diferencial maximizando a estabilidade do "
                 "ranking e a entropia dos pesos, ancorada nos pesos do especialista.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=3, column=0, columnspan=4, sticky="w", padx=6)

    # ------------------------------------------------------------------ #
    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Painel de ranking e comparação direta entre perfis."""
        notebook = ttk.Notebook(parent)
        notebook.pack(fill="both", expand=True)

        ranking_frame = ttk.Frame(notebook)
        notebook.add(ranking_frame, text="Ranking")
        self.ranking_tree = ttk.Treeview(
            ranking_frame, columns=("pos", "perfil", "score"),
            show="headings", height=9, selectmode="extended",
        )
        for column, text, width in (
            ("pos", "#", 40), ("perfil", "Perfil", 190), ("score", "Score", 80)
        ):
            self.ranking_tree.heading(column, text=text)
            self.ranking_tree.column(column, width=width, anchor="w")
        scroll = ttk.Scrollbar(
            ranking_frame, orient="vertical", command=self.ranking_tree.yview
        )
        self.ranking_tree.configure(yscrollcommand=scroll.set)
        self.ranking_tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        ttk.Button(
            ranking_frame, text="Comparar perfis selecionados",
            command=self._compare_selected,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
        ranking_frame.rowconfigure(0, weight=1)
        ranking_frame.columnconfigure(0, weight=1)

        compare_frame = ttk.Frame(notebook)
        notebook.add(compare_frame, text="Comparação")
        self.comparison_text = tk.Text(
            compare_frame, height=12, wrap="none", font=("Consolas", 9), state="disabled"
        )
        self.comparison_text.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        """Preenche a aba a partir da configuração."""
        super().load_from_config(config)
        self.evaluator.load(config.topsis.evaluator, config.neuralfoil.model_size)
        self.configuration.set(
            CONFIG_LABELS.get(config.topsis.configuration, CONFIG_LABELS[CONFIG_WING])
        )
        self.rationale.set(preset_rationale(config.topsis.configuration))
        self.normalization.set(config.topsis.normalization)
        self.weighting.set(config.topsis.weighting_method)
        self.top_n.set(config.topsis.top_n_winners)
        self.metrics_table.load(config.topsis.metrics)

        trim = config.analysis.trim
        self.trim_vh.set(trim.tail_volume)
        self.trim_sh.set(trim.tail_area_ratio)
        self.trim_ar.set(trim.tail_aspect_ratio)
        self.trim_cg.set(trim.cg_offset)
        self.extend_stall.set(config.analysis.extend_past_stall)
        self.flow_mode.set(FLOW_LABELS.get(config.flow.report_mode, FLOW_LABELS["panel"]))
        self.flow_top.set(config.flow.report_top_n)
        self.flow_re.set(config.flow.lbm_reynolds)

        t = config.topsis
        self.phases_on.set(t.flight_phases.enabled)
        self.phases.set("; ".join(
            f"{getattr(p, 'name', '')} {getattr(p, 'reynolds', 0):g} {getattr(p, 'weight', 0):g}"
            for p in t.flight_phases.phases))
        self.pareto_only.set(t.pareto_only)
        self.unc_on.set(t.uncertainty.enabled)
        self.unc_n.set(t.uncertainty.samples)
        self.unc_w.set(100 * t.uncertainty.weight_spread)
        self.unc_m.set(t.uncertainty.metric_noise_pct)
        f = t.filters
        self.f_spar_x.set(f.spar_x)
        self.f_spar_t.set(100 * f.spar_min_thickness)
        self.f_cm.set(f.cm_abs_max)
        self.f_te.set(100 * f.min_te_thickness)
        self.f_curv.set(f.max_curvature)
        self.f_reflex.set(f.no_reflex)

        sens = config.topsis.weight_sensitivity
        self.sensitivity_enabled.set(sens.enabled)
        self.weight_min.set(sens.weight_min)
        self.weight_max.set(sens.weight_max)
        self.weight_step.set(sens.weight_step)
        self.optimize_weights.set(sens.optimize_weights)

    def apply_to_config(self, config: AppConfig) -> None:
        """Transfere os campos da aba para a configuração."""
        self.apply_common_to_config(config)
        self.evaluator.apply(config, config.topsis)

        config.topsis.configuration = _LABEL_TO_CONFIG.get(
            self.configuration.get(), CONFIG_WING
        )
        config.topsis.normalization = self.normalization.get()
        config.topsis.weighting_method = self.weighting.get()
        config.topsis.top_n_winners = self.top_n.get(5)

        collected = self.metrics_table.collect()
        if not collected:
            raise ValueError("Selecione ao menos uma métrica para o TOPSIS.")
        config.topsis.metrics = {
            name: MetricSpec(
                criterion=spec["criterion"],
                weight=float(spec["weight"] or 0.0),
                target=spec["target"],
                bound=spec["bound"],
                enabled=True,
            )
            for name, spec in collected.items()
        }

        from core.config import FlightPhase

        t = config.topsis
        t.flight_phases.enabled = bool(self.phases_on.get())
        phases = []
        for chunk in str(self.phases.get("") or "").split(";"):
            parts = chunk.split()
            if len(parts) >= 3:
                try:
                    phases.append(FlightPhase(" ".join(parts[:-2]), float(parts[-2]), float(parts[-1])))
                except ValueError:
                    raise ValueError(f"Fase de voo inválida: '{chunk.strip()}' (use: nome Re peso).")
        if phases:
            t.flight_phases.phases = phases
        t.pareto_only = bool(self.pareto_only.get())
        t.uncertainty.enabled = bool(self.unc_on.get())
        t.uncertainty.samples = max(20, self.unc_n.get(400))
        t.uncertainty.weight_spread = self.unc_w.get(25.0) / 100.0
        t.uncertainty.metric_noise_pct = self.unc_m.get(3.0)
        f = t.filters
        f.spar_x = self.f_spar_x.get(0.0)
        f.spar_min_thickness = self.f_spar_t.get(0.0) / 100.0
        f.cm_abs_max = self.f_cm.get(0.0)
        f.min_te_thickness = self.f_te.get(0.0) / 100.0
        f.max_curvature = self.f_curv.get(0.0)
        f.no_reflex = bool(self.f_reflex.get())

        trim = config.analysis.trim
        trim.tail_volume = self.trim_vh.get(trim.tail_volume)
        trim.tail_area_ratio = self.trim_sh.get(trim.tail_area_ratio)
        trim.tail_aspect_ratio = self.trim_ar.get(trim.tail_aspect_ratio)
        trim.cg_offset = self.trim_cg.get(trim.cg_offset)
        config.analysis.extend_past_stall = self.extend_stall.get(config.analysis.extend_past_stall)
        reverse = {v: k for k, v in FLOW_LABELS.items()}
        config.flow.report_mode = reverse.get(self.flow_mode.get(), "panel")
        config.flow.report_top_n = self.flow_top.get(config.flow.report_top_n)
        config.flow.lbm_reynolds = self.flow_re.get(config.flow.lbm_reynolds)

        sens = config.topsis.weight_sensitivity
        sens.enabled = bool(self.sensitivity_enabled.get())
        sens.weight_min = self.weight_min.get(sens.weight_min)
        sens.weight_max = self.weight_max.get(sens.weight_max)
        sens.weight_step = self.weight_step.get(sens.weight_step)
        sens.optimize_weights = bool(self.optimize_weights.get())

    # ------------------------------------------------------------------ #
    def evaluator_for(self, config: AppConfig) -> str:
        return config.topsis.evaluator

    def execute(self, context: RunContext) -> SelectionResult:
        """Executa o pipeline de seleção."""
        return run_selection(
            context,
            input_folder=self.folder_var.get() or None,
            profile_filter=self.profile_filter(),
            generate_plots=bool(self.generate_plots.get()),
            generate_report=bool(self.generate_report.get()),
        )

    def on_success(self, result: SelectionResult) -> None:
        """Popula o ranking na interface."""
        self.ranking_tree.delete(*self.ranking_tree.get_children())
        if not result.topsis:
            return
        for row in result.topsis.ranking():
            self.ranking_tree.insert(
                "", "end",
                values=(row["rank"], row["profile"], f"{float(row['topsis_score']):.4f}"),
            )
        if result.winners:
            self._show_comparison(result, result.winners)

    # ------------------------------------------------------------------ #
    def _apply_preset(self) -> None:
        """Aplica o preset de pesos da configuração escolhida."""
        key = _LABEL_TO_CONFIG.get(self.configuration.get(), CONFIG_WING)
        config = self.app.app_config.copy()
        apply_configuration_preset(config, key)
        self.metrics_table.load(config.topsis.metrics)
        self.rationale.set(preset_rationale(key))
        self.log.append("INFO", f"Pesos sugeridos para '{CONFIG_LABELS[key]}' aplicados.")

    def _mission_changed(self) -> None:
        """Atualiza a descrição da missão selecionada."""
        name = self.mission.get()
        self.mission_text.set("" if name == "(nenhuma)" else mission_description(name))

    def _apply_mission(self) -> None:
        """Aplica a missão selecionada à configuração da aba."""
        name = self.mission.get()
        if name == "(nenhuma)":
            return
        try:
            # Preserva o que já está digitado na aba (painéis, Reynolds, faixa
            # de alfa…) antes de mesclar a missão. Sem isto, ``load_from_config``
            # devolveria os valores do arquivo e apagaria o que o usuário
            # acabou de digitar, pois a missão só sobrescreve o que declara.
            self.apply_to_config(self.app.app_config)
            config = self.app.apply_mission(name)
        except Exception as exc:
            messagebox.showerror("Missão", str(exc))
            return
        self.load_from_config(config)
        self.log.append("INFO", f"Missão '{name}' aplicada.")

    def _compare_selected(self) -> None:
        """Mostra a comparação direta entre os perfis selecionados no ranking."""
        result: Optional[SelectionResult] = self.last_result
        if result is None:
            messagebox.showinfo("Comparação", "Execute uma seleção primeiro.")
            return
        chosen = [
            self.ranking_tree.item(item)["values"][1]
            for item in self.ranking_tree.selection()
        ]
        if not chosen:
            messagebox.showinfo(
                "Comparação", "Selecione ao menos um perfil no ranking (Ctrl para vários)."
            )
            return
        self._show_comparison(result, [str(c) for c in chosen])

    def _show_comparison(self, result: SelectionResult, profiles: List[str]) -> None:
        """Renderiza a tabela de comparação."""
        if not result.topsis:
            return
        text = format_comparison_text(
            result.metrics,
            profiles,
            list(result.topsis.criteria),
            scores={p: result.topsis.score_of(p) for p in profiles},
        )
        self.comparison_text.configure(state="normal")
        self.comparison_text.delete("1.0", "end")
        self.comparison_text.insert("1.0", text)
        self.comparison_text.configure(state="disabled")

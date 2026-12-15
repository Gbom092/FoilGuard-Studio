"""Aba de otimização de perfis."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, List

from core.config import AeroConstraint, AppConfig, ObjectiveTerm
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext
from pipelines.optimization import OptimizationPipelineResult, run_optimization
from xfoil.polar import METRIC_DESCRIPTIONS, METRIC_NAMES

logger = get_logger(__name__)

#: Tamanho pedido pela prévia da parametrização [px].
PARAM_W, PARAM_H = 360, 190

#: Objetivos oferecidos na interface, com o sentido padrão de cada um.
OBJECTIVE_OPTIONS = [
    ("CLmax", "maximize", "Maximizar CL máximo"),
    ("CLref", "maximize", "Maximizar CL no intervalo de referência"),
    ("alpha_stall", "maximize", "Maximizar ângulo de estol"),
    ("CL_CDref", "maximize", "Maximizar eficiência no intervalo"),
    ("CL_CDmax", "maximize", "Maximizar eficiência máxima"),
    ("CDref", "minimize", "Minimizar arrasto no intervalo"),
    ("CDmax", "minimize", "Minimizar arrasto máximo"),
    ("CDmin", "minimize", "Minimizar arrasto mínimo"),
    ("CMref", "target", "Aproximar CM de um alvo"),
    ("CMmin", "target", "Aproximar CM mínimo de um alvo"),
    ("payload_kg", "maximize", "Maximizar a carga útil (Missão › Carga útil)"),
]

SENSE_LABELS = {"maximize": "maximizar", "minimize": "minimizar", "target": "alvo"}
_LABEL_TO_SENSE = {v: k for k, v in SENSE_LABELS.items()}


class OptimizationTab(BaseTab):
    """Interface do pipeline de otimização."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        self.objective_rows: List[Dict[str, Any]] = []
        self.constraint_rows: List[Dict[str, Any]] = []
        super().__init__(master, app, "Otimização de perfis", "profiles_optimization")

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Algoritmo, objetivos, restrições e critérios de parada."""
        from gui.evaluator_box import EvaluatorBox

        self.evaluator = EvaluatorBox(
            parent, "XFOIL (com o pré-filtro NeuralFoil opcional do modo avançado)",
            "NeuralFoil como avaliador único (sem XFOIL em nenhum momento)",
            "Cada candidato custa milissegundos: dá para usar população e gerações bem maiores. O ótimo "
            "encontrado é o ótimo da rede, que erra alguns % e é menos certa perto do estol; confira o "
            "perfil final no XFOIL antes de construir. O pré-filtro é desligado nesse modo (seria redundante).")
        self.evaluator.pack(fill="x", padx=6, pady=6)
        # --- algoritmo ------------------------------------------------------ #
        algo_box = ttk.LabelFrame(parent, text="Algoritmo e parametrização")
        algo_box.pack(fill="x", padx=6, pady=6)

        ttk.Label(algo_box, text="Algoritmo:").grid(row=0, column=0, sticky="w", **PADDING)
        self.algorithm = tk.StringVar(value="differential_evolution")
        algo_combo = ttk.Combobox(
            algo_box, textvariable=self.algorithm,
            values=["differential_evolution", "nsga2", "nelder_mead"],
            state="readonly", width=24,
        )
        algo_combo.grid(row=0, column=1, sticky="w", **PADDING)
        algo_combo.bind("<<ComboboxSelected>>", lambda _e: self._algorithm_changed())

        ttk.Label(algo_box, text="Parametrização:").grid(row=1, column=0, sticky="w", **PADDING)
        self.parameterization = tk.StringVar(value="cst")
        ttk.Combobox(
            algo_box, textvariable=self.parameterization,
            values=["cst", "hicks_henne"], state="readonly", width=24,
        ).grid(row=1, column=1, sticky="w", **PADDING)

        self.cst_order = LabeledEntry(algo_box, "Ordem CST", 6, "int", width=6)
        self.cst_order.grid(row=2, column=0, sticky="w")
        self.cst_amplitude = LabeledEntry(
            algo_box, "Amplitude de busca", 0.35, "float", width=6,
            tooltip="Variação relativa permitida nos coeficientes CST",
        )
        self.cst_amplitude.grid(row=2, column=1, sticky="w")

        self.algorithm_note = tk.StringVar(value=_algorithm_note("differential_evolution"))
        ttk.Label(
            algo_box, textvariable=self.algorithm_note, wraplength=520,
            foreground="#555555", font=("", 8), justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 4))
        from optimizer.surrogate import surrogate_available

        available, status = surrogate_available()
        self.prefilter = tk.BooleanVar(value=available)
        ttk.Checkbutton(
            algo_box, text="Pré-filtro NeuralFoil (descarta candidatos ruins antes do XFOIL)",
            variable=self.prefilter, state="normal" if available else "disabled",
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=6)
        ttk.Label(
            algo_box, text=("✔ " if available else "✘ ") + status, wraplength=520,
            foreground="#1F5FA6" if available else "#B35400", font=("", 8), justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))
        self._prefilter_available = available
        algo_box.columnconfigure(1, weight=1)

        # --- objetivos ------------------------------------------------------ #
        obj_box = ttk.LabelFrame(parent, text="Objetivos da otimização")
        obj_box.pack(fill="x", padx=6, pady=6)

        headers = ("Usar", "Objetivo", "Sentido", "Peso", "Alvo")
        for column, text in enumerate(headers):
            ttk.Label(obj_box, text=text, font=("", 9, "bold")).grid(
                row=0, column=column, sticky="w", padx=4, pady=(2, 4)
            )

        for index, (metric, sense, description) in enumerate(OBJECTIVE_OPTIONS, start=1):
            enabled = tk.BooleanVar(value=False)
            sense_var = tk.StringVar(value=SENSE_LABELS[sense])
            weight = tk.StringVar(value="0.25")
            target = tk.StringVar(value="0.0" if sense == "target" else "")

            ttk.Checkbutton(obj_box, variable=enabled).grid(row=index, column=0, padx=4)
            ttk.Label(obj_box, text=description, width=34).grid(
                row=index, column=1, sticky="w", padx=4
            )
            ttk.Combobox(
                obj_box, textvariable=sense_var,
                values=list(SENSE_LABELS.values()), state="readonly", width=10,
            ).grid(row=index, column=2, padx=4)
            ttk.Entry(obj_box, textvariable=weight, width=7).grid(row=index, column=3, padx=4)
            ttk.Entry(obj_box, textvariable=target, width=8).grid(row=index, column=4, padx=4)

            self.objective_rows.append(
                {
                    "metric": metric, "enabled": enabled, "sense": sense_var,
                    "weight": weight, "target": target,
                }
            )

        ttk.Label(
            obj_box,
            text="Os pesos são renormalizados internamente para somar 1. Cada termo é "
                 "medido como melhoria relativa ao perfil de partida, de modo que os "
                 "pesos comparem grandezas de escalas diferentes de forma justa.",
            foreground="#666666", font=("", 8), wraplength=540, justify="left",
        ).grid(row=len(OBJECTIVE_OPTIONS) + 1, column=0, columnspan=5, sticky="w", padx=6)

        # --- restrições aerodinâmicas ---------------------------------------- #
        con_box = ttk.LabelFrame(parent, text="Restrições aerodinâmicas")
        con_box.pack(fill="x", padx=6, pady=6)
        for column, text in enumerate(("Usar", "Métrica", "Operador", "Valor")):
            ttk.Label(con_box, text=text, font=("", 9, "bold")).grid(
                row=0, column=column, sticky="w", padx=4, pady=(2, 4)
            )

        defaults = [
            ("CMmin", ">=", "-0.05"),
            ("CMref", ">=", "-0.15"),
            ("CDref", "<=", "0.03"),
            ("alpha_stall", ">=", "12.0"),
            ("CLmax", ">=", "1.2"),
        ]
        for index, (metric, operator, value) in enumerate(defaults, start=1):
            enabled = tk.BooleanVar(value=False)
            metric_var = tk.StringVar(value=metric)
            operator_var = tk.StringVar(value=operator)
            value_var = tk.StringVar(value=value)

            ttk.Checkbutton(con_box, variable=enabled).grid(row=index, column=0, padx=4)
            ttk.Combobox(
                con_box, textvariable=metric_var, values=list(METRIC_NAMES),
                state="readonly", width=16,
            ).grid(row=index, column=1, padx=4)
            ttk.Combobox(
                con_box, textvariable=operator_var, values=[">=", "<=", "=="],
                state="readonly", width=5,
            ).grid(row=index, column=2, padx=4)
            ttk.Entry(con_box, textvariable=value_var, width=10).grid(
                row=index, column=3, padx=4
            )

            self.constraint_rows.append(
                {
                    "enabled": enabled, "metric": metric_var,
                    "operator": operator_var, "value": value_var,
                }
            )

        # --- restrições geométricas ------------------------------------------ #
        geo_box = ttk.LabelFrame(parent, text="Restrições geométricas")
        geo_box.pack(fill="x", padx=6, pady=6)
        grid = ttk.Frame(geo_box)
        grid.pack(fill="x")

        self.thickness_min = LabeledEntry(grid, "Espessura mín. [c]", 0.06, "float", width=8)
        self.thickness_max = LabeledEntry(grid, "Espessura máx. [c]", 0.22, "float", width=8)
        self.camber_min = LabeledEntry(grid, "Camber mín. [c]", -0.02, "float", width=8)
        self.camber_max = LabeledEntry(grid, "Camber máx. [c]", 0.10, "float", width=8)
        self.le_radius_min = LabeledEntry(grid, "Raio BA mín. [c]", 0.002, "float", width=8)
        self.te_thickness_max = LabeledEntry(grid, "Espessura BF máx. [c]", 0.005, "float", width=8)

        for i, widget in enumerate(
            (self.thickness_min, self.thickness_max, self.camber_min,
             self.camber_max, self.le_radius_min, self.te_thickness_max)
        ):
            widget.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        # --- robustez, multiponto e fabricação ------------------------------- #
        rob = ttk.LabelFrame(parent, text="Robustez, pontos de projeto e fabricação")
        rob.pack(fill="x", padx=6, pady=6)
        self.robust_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(rob, text="Otimização robusta (julgar também com defeitos de fabricação)",
                        variable=self.robust_on).grid(row=0, column=0, columnspan=4, sticky="w", **PADDING)
        self.robust_xtr = LabeledEntry(rob, "Caso rugoso: transição em x/c (0 = sem)", 0.05, "float", width=7)
        self.robust_te = LabeledEntry(rob, "Caso BF grosso: espessura [%] (0 = sem)", 0.4, "float", width=7)
        self.robust_mode = tk.StringVar(value="pior caso")
        self.robust_w = LabeledEntry(rob, "Peso dos defeitos (modo média)", 0.5, "float", width=7)
        self.robust_xtr.grid(row=1, column=0, columnspan=2, sticky="w")
        self.robust_te.grid(row=1, column=2, columnspan=2, sticky="w")
        ttk.Label(rob, text="Combinação").grid(row=2, column=0, sticky="w", padx=4)
        ttk.Combobox(rob, textvariable=self.robust_mode, values=("pior caso", "média"), state="readonly",
                     width=10).grid(row=2, column=1, sticky="w")
        self.robust_w.grid(row=2, column=2, columnspan=2, sticky="w")
        self.mp_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(rob, text="Vários pontos de projeto (Reynolds)", variable=self.mp_on).grid(
            row=3, column=0, columnspan=4, sticky="w", **PADDING)
        self.mp_points = LabeledEntry(rob, "Pontos (nome Re peso; …)", "decolagem 200000 0.5; cruzeiro 400000 0.5",
                                      "str", width=44)
        self.mp_points.grid(row=4, column=0, columnspan=4, sticky="ew")
        ttk.Label(rob, text="Restrições de fabricação (0 = desligada):", font=("", 8, "bold")).grid(
            row=5, column=0, columnspan=4, sticky="w", padx=6, pady=(6, 0))
        self.mf_spar_x = LabeledEntry(rob, "Longarina x/c", 0.0, "float", width=7)
        self.mf_spar_t = LabeledEntry(rob, "Espessura mín. na longarina [%]", 0.0, "float", width=7)
        self.mf_curv = LabeledEntry(rob, "Curvatura máx. [1/c]", 0.0, "float", width=7)
        self.mf_te = LabeledEntry(rob, "Bordo de fuga mín. [%]", 0.0, "float", width=7)
        for i, w in enumerate((self.mf_spar_x, self.mf_spar_t, self.mf_curv, self.mf_te)):
            w.grid(row=6 + i // 2, column=(i % 2) * 2, columnspan=2, sticky="w")
        self.mf_reflex = tk.BooleanVar(value=False)
        ttk.Checkbutton(rob, text="Sem reflexo no bordo de fuga", variable=self.mf_reflex).grid(
            row=8, column=0, columnspan=4, sticky="w", **PADDING)
        self.mf_stations = LabeledEntry(
            rob, "Espessura mín. em estações (x/c: t %)", "", "str", width=26,
            tooltip="Pares separados por ponto e vírgula, ex.: 0,6: 6; 0,75: 4; 0,9: 2 (espessura em % da "
                    "corda). Segura a parte de trás do perfil, que a espessura mín. global não segura.")
        self.mf_stations.grid(row=9, column=0, columnspan=4, sticky="w")
        self.mf_gap = LabeledEntry(
            rob, "Bordo de fuga aberto, TGAP [%] (0 = como a forma der)", 0.0, "float", width=7,
            tooltip="Abertura fixa do bordo de fuga, em % da corda, aplicada ao perfil de partida, a cada "
                    "candidato e ao resultado (como o GDES › TGAP do XFOIL). Ex.: 0,5 % para entelagem/balsa.")
        self.mf_gap_blend = LabeledEntry(rob, "Mistura do TGAP [c]", 0.8, "float", width=6,
                                         tooltip="Até onde, a partir do bordo de fuga, a abertura se espalha "
                                                 "(0,8 = padrão do XFOIL).")
        self.mf_gap.grid(row=10, column=0, columnspan=2, sticky="w")
        self.mf_gap_blend.grid(row=10, column=2, columnspan=2, sticky="w")
        ttk.Label(rob, text=("Cada caso extra é uma polar a mais por candidato: robusta com os dois defeitos "
                             "em dois pontos são 6 polares por candidato."), foreground="#666666", font=("", 8),
                  wraplength=540, justify="left").grid(row=11, column=0, columnspan=4, sticky="w", padx=6)

        # --- critérios de parada ---------------------------------------------- #
        stop_box = ttk.LabelFrame(parent, text="Critérios de parada")
        stop_box.pack(fill="x", padx=6, pady=6)
        sgrid = ttk.Frame(stop_box)
        sgrid.pack(fill="x")

        self.population = LabeledEntry(
            sgrid, "População", 6, "int", width=8,
            tooltip="Evolução diferencial: multiplicador, indivíduos por geração = população × "
                    "nº de variáveis (CST ordem 6: 14 variáveis, população 6 = 84). NSGA-II: 2×.")
        self.max_iterations = LabeledEntry(sgrid, "Máx. iterações", 60, "int", width=8,
                                           tooltip="Gerações (cada uma avalia a população inteira).")
        self.stall_generations = LabeledEntry(sgrid, "Gerações sem melhoria", 15, "int", width=8)
        self.tolerance = LabeledEntry(sgrid, "Tolerância", 1e-4, "float", width=8,
                                      tooltip="Melhoria mínima de J para contar como melhoria "
                                              "(J em frações: 1e-4 = 0,01%).")
        self.max_time = LabeledEntry(sgrid, "Tempo máximo [s]", 3600, "float", width=8,
                                     tooltip="Por perfil.")

        for i, widget in enumerate(
            (self.population, self.max_iterations, self.stall_generations,
             self.tolerance, self.max_time)
        ):
            widget.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)
        sgrid.columnconfigure(0, weight=1)
        sgrid.columnconfigure(1, weight=1)

        ttk.Label(stop_box, text="Modo do ranking final:").pack(anchor="w", padx=6, pady=(6, 0))
        self.ranking_mode = tk.StringVar(value="hybrid")
        for value, label in (
            ("absolute", "valores absolutos — qual perfil otimizado é o melhor"),
            ("relative_gain", "ganhos relativos — qual respondeu melhor à otimização"),
            ("hybrid", "híbrido — combina desempenho final e ganho"),
        ):
            ttk.Radiobutton(
                stop_box, text=label, value=value, variable=self.ranking_mode
            ).pack(anchor="w", padx=18)

    # ------------------------------------------------------------------ #
    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Tabela de ganhos por perfil e aba da parametrização."""
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        frame = ttk.Frame(nb)
        nb.add(frame, text="Resultados")
        self._build_param_panel(nb)

        columns = ("perfil", "score", "clmax", "clref", "cdref", "eff")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=8)
        for column, text, width in (
            ("perfil", "Perfil", 150),
            ("score", "TOPSIS", 70),
            ("clmax", "ΔCLmax %", 80),
            ("clref", "ΔCLref %", 80),
            ("cdref", "ΔCDref %", 80),
            ("eff", "ΔCL/CD %", 80),
        ):
            self.tree.heading(column, text=text)
            self.tree.column(column, width=width, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        """Preenche a aba a partir da configuração."""
        super().load_from_config(config)
        opt = config.optimizer
        self.evaluator.load(opt.evaluator, config.neuralfoil.model_size)
        self.algorithm.set(opt.algorithm)
        self.parameterization.set(opt.parameterization)
        self.cst_order.set(opt.cst_order)
        self.cst_amplitude.set(opt.cst_bound_amplitude)
        self.population.set(opt.population_size)
        self.max_iterations.set(opt.max_iterations)
        self.stall_generations.set(opt.stall_generations)
        self.tolerance.set(opt.tolerance)
        self.max_time.set(opt.max_time_seconds)
        self.ranking_mode.set(opt.final_ranking_mode)
        self.prefilter.set(bool(opt.prefilter.enabled) and self._prefilter_available)
        self.robust_on.set(opt.robust.enabled)
        self.robust_xtr.set(opt.robust.rough_xtr)
        self.robust_te.set(100 * opt.robust.te_thickness)
        self.robust_mode.set("pior caso" if opt.robust.mode == "pior" else "média")
        self.robust_w.set(opt.robust.weight)
        self.mp_on.set(opt.multipoint.enabled)
        self.mp_points.set("; ".join(f"{getattr(p, 'name', '')} {getattr(p, 'reynolds', 0):g} "
                                     f"{getattr(p, 'weight', 0):g}" for p in opt.multipoint.points))
        mf = opt.manufacturing
        self.mf_spar_x.set(mf.spar_x)
        self.mf_spar_t.set(100 * mf.spar_min_thickness)
        self.mf_curv.set(mf.max_curvature)
        self.mf_te.set(100 * mf.min_te_thickness)
        self.mf_reflex.set(mf.no_reflex)
        self.mf_stations.set(format_stations(getattr(mf, "thickness_stations", []) or []))
        self.mf_gap.set(100 * getattr(mf, "te_gap", 0.0))
        self.mf_gap_blend.set(getattr(mf, "te_gap_blend", 0.8))

        self.thickness_min.set(opt.geometry.thickness_min)
        self.thickness_max.set(opt.geometry.thickness_max)
        self.camber_min.set(opt.geometry.camber_min)
        self.camber_max.set(opt.geometry.camber_max)
        self.le_radius_min.set(opt.geometry.le_radius_min)
        self.te_thickness_max.set(opt.geometry.te_thickness_max)

        by_metric = {o.metric: o for o in opt.objectives}
        for row in self.objective_rows:
            term = by_metric.get(row["metric"])
            row["enabled"].set(term is not None)
            if term is not None:
                row["sense"].set(SENSE_LABELS.get(term.sense, "maximizar"))
                row["weight"].set(f"{term.weight:g}")
                row["target"].set("" if term.target is None else f"{term.target:g}")

        by_constraint = {c.metric: c for c in opt.aero_constraints}
        for row in self.constraint_rows:
            constraint = by_constraint.get(row["metric"].get())
            row["enabled"].set(constraint is not None)
            if constraint is not None:
                row["operator"].set(constraint.operator)
                row["value"].set(f"{constraint.value:g}")

        self._algorithm_changed()

    def apply_to_config(self, config: AppConfig) -> None:
        """Transfere os campos da aba para a configuração."""
        self.apply_common_to_config(config)
        opt = config.optimizer
        self.evaluator.apply(config, opt)

        opt.algorithm = self.algorithm.get()
        opt.parameterization = self.parameterization.get()
        opt.cst_order = self.cst_order.get(opt.cst_order)
        opt.cst_bound_amplitude = self.cst_amplitude.get(opt.cst_bound_amplitude)
        opt.population_size = self.population.get(opt.population_size)
        opt.max_iterations = self.max_iterations.get(opt.max_iterations)
        opt.stall_generations = self.stall_generations.get(opt.stall_generations)
        opt.tolerance = self.tolerance.get(opt.tolerance)
        opt.max_time_seconds = self.max_time.get(opt.max_time_seconds)
        opt.final_ranking_mode = self.ranking_mode.get()
        if self._prefilter_available:
            opt.prefilter.enabled = bool(self.prefilter.get())
        from core.config import FlightPhase

        opt.robust.enabled = bool(self.robust_on.get())
        opt.robust.rough_xtr = self.robust_xtr.get(0.05)
        opt.robust.te_thickness = self.robust_te.get(0.4) / 100.0
        opt.robust.mode = "pior" if self.robust_mode.get().startswith("pior") else "media"
        opt.robust.weight = self.robust_w.get(0.5)
        opt.multipoint.enabled = bool(self.mp_on.get())
        pts = []
        for chunk in str(self.mp_points.get("") or "").split(";"):
            parts = chunk.split()
            if len(parts) >= 3:
                try:
                    pts.append(FlightPhase(" ".join(parts[:-2]), float(parts[-2]), float(parts[-1])))
                except ValueError:
                    raise ValueError(f"Ponto de projeto inválido: '{chunk.strip()}' (use: nome Re peso).")
        if pts:
            opt.multipoint.points = pts
        mf = opt.manufacturing
        mf.spar_x = self.mf_spar_x.get(0.0)
        mf.spar_min_thickness = self.mf_spar_t.get(0.0) / 100.0
        mf.max_curvature = self.mf_curv.get(0.0)
        mf.min_te_thickness = self.mf_te.get(0.0) / 100.0
        mf.no_reflex = bool(self.mf_reflex.get())
        mf.thickness_stations = parse_stations(self.mf_stations.get(""))
        mf.te_gap = self.mf_gap.get(0.0) / 100.0
        mf.te_gap_blend = self.mf_gap_blend.get(0.8)

        opt.geometry.thickness_min = self.thickness_min.get(opt.geometry.thickness_min)
        opt.geometry.thickness_max = self.thickness_max.get(opt.geometry.thickness_max)
        opt.geometry.camber_min = self.camber_min.get(opt.geometry.camber_min)
        opt.geometry.camber_max = self.camber_max.get(opt.geometry.camber_max)
        opt.geometry.le_radius_min = self.le_radius_min.get(opt.geometry.le_radius_min)
        opt.geometry.te_thickness_max = self.te_thickness_max.get(
            opt.geometry.te_thickness_max
        )

        objectives = []
        for row in self.objective_rows:
            if not row["enabled"].get():
                continue
            sense = _LABEL_TO_SENSE.get(row["sense"].get(), "maximize")
            target_text = row["target"].get().strip().replace(",", ".")
            target = float(target_text) if target_text else None
            if sense == "target" and target is None:
                raise ValueError(
                    f"O objetivo '{row['metric']}' está no modo alvo, mas nenhum "
                    f"valor-alvo foi informado."
                )
            objectives.append(
                ObjectiveTerm(
                    metric=row["metric"],
                    sense=sense,
                    weight=float(row["weight"].get().replace(",", ".") or 1.0),
                    target=target,
                )
            )
        if not objectives:
            raise ValueError("Selecione ao menos um objetivo para a otimização.")
        opt.objectives = objectives

        constraints = []
        for row in self.constraint_rows:
            if not row["enabled"].get():
                continue
            constraints.append(
                AeroConstraint(
                    metric=row["metric"].get(),
                    operator=row["operator"].get(),
                    value=float(row["value"].get().replace(",", ".") or 0.0),
                )
            )
        opt.aero_constraints = constraints
        opt.validate()

    # ------------------------------------------------------------------ #
    def evaluator_for(self, config: AppConfig) -> str:
        return config.optimizer.evaluator

    def execute(self, context: RunContext) -> OptimizationPipelineResult:
        """Executa o pipeline de otimização."""
        return run_optimization(
            context,
            input_folder=self.folder_var.get() or None,
            profile_filter=self.profile_filter(),
            generate_plots=bool(self.generate_plots.get()),
            generate_report=bool(self.generate_report.get()),
        )

    def on_success(self, result: OptimizationPipelineResult) -> None:
        """Popula a tabela de ganhos."""
        self.after(100, self.refresh_param_list)
        self.tree.delete(*self.tree.get_children())
        ordered = (
            [str(r["profile"]) for r in result.topsis.ranking()]
            if result.topsis
            else [r.profile for r in result.results]
        )
        by_profile = {r.profile: r for r in result.results}
        for name in ordered:
            item = by_profile.get(name)
            if item is None:
                continue
            score = result.topsis.score_of(name) if result.topsis else float("nan")
            self.tree.insert(
                "", "end",
                values=(
                    name,
                    f"{score:.4f}",
                    _pct(item.gains.get("CLmax")),
                    _pct(item.gains.get("CLref")),
                    _pct(item.gains.get("CDref")),
                    _pct(item.gains.get("CL_CDref")),
                ),
            )

    # ------------------------------------------------------------------ #
    # Parametrização: forma do perfil e pontos de controle
    # ------------------------------------------------------------------ #
    def _build_param_panel(self, nb: ttk.Notebook) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        frame = ttk.Frame(nb)
        nb.add(frame, text="Parametrização")
        left = ttk.Frame(frame)
        left.pack(side="left", fill="y", padx=4, pady=4)
        ttk.Label(left, text="Perfis (pasta de entrada):").pack(anchor="w")
        self.param_list = tk.Listbox(left, height=9, width=20, exportselection=False)
        self.param_list.pack(fill="y", expand=True)
        self.param_list.bind("<<ListboxSelect>>", lambda _e: self._show_param())
        ttk.Button(left, text="Atualizar lista", command=self.refresh_param_list).pack(fill="x", pady=2)
        ttk.Button(left, text="Abrir completo…", command=self._open_param_window).pack(fill="x")
        self.param_status = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.param_status, wraplength=150, foreground="#555555",
                  font=("", 8), justify="left").pack(fill="x", pady=2)
        right = ttk.Frame(frame)
        right.pack(side="left", fill="both", expand=True)
        from matplotlib.figure import Figure

        # Prévia pequena: pede pouco espaço para não alargar o painel da direita
        # (a divisão inicial da janela fica como antes); a figura mantém
        # escala 1:1 qualquer que seja o tamanho.
        self.param_fig = Figure(figsize=(4.0, 1.9), dpi=100)
        self.param_canvas = FigureCanvasTkAgg(self.param_fig, master=right)
        self.param_canvas.get_tk_widget().configure(width=PARAM_W, height=PARAM_H)
        self.param_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._param_airfoils: Dict[str, Any] = {}
        self.after(300, self.refresh_param_list)

    def refresh_param_list(self) -> None:
        """Lê os perfis da pasta de entrada (os que serão otimizados)."""
        from pathlib import Path

        from xfoil.geometry import load_airfoil_folder

        folder = Path(self.folder_var.get() or ".")
        airfoils = {}
        if folder.is_dir():
            try:
                loaded, _ = load_airfoil_folder(folder)
                wanted = {w.strip().lower() for w in (self.filter_var.get() or "").replace(";", ",").split(",")
                          if w.strip()}
                airfoils = {a.name: a for a in loaded
                            if not wanted or a.name.lower() in wanted
                            or (a.source and a.source.stem.lower() in wanted)}
            except Exception as exc:  # noqa: BLE001
                self.param_status.set(f"Não foi possível ler a pasta: {exc}")
        self._param_airfoils = airfoils
        self.param_list.delete(0, "end")
        done = {r.profile for r in (getattr(self.last_result, "results", None) or [])}
        for name in airfoils:
            self.param_list.insert("end", ("✔ " if name in done else "   ") + name)
        if not airfoils:
            self.param_status.set("Nenhum perfil na pasta de entrada.")
        else:
            self.param_status.set(f"{len(airfoils)} perfil(is). ✔ = já otimizado nesta sessão.")

    def _param_data(self):
        sel = self.param_list.curselection()
        if not sel:
            return None
        name = self.param_list.get(sel[0])[2:].strip()
        result = next((r for r in (getattr(self.last_result, "results", None) or [])
                       if r.profile == name and r.param_info), None)
        if result is not None:
            return name, result.original, result.param_info, result.design_vector, result.optimized
        airfoil = self._param_airfoils.get(name)
        if airfoil is None:
            return None
        from optimizer.optimizer import describe_parameterization

        try:
            config = self.app.app_config.copy()
            self.apply_to_config(config)
            info = describe_parameterization(airfoil, config.optimizer)
        except Exception as exc:  # noqa: BLE001
            self.param_status.set(f"{name}: {exc}")
            return None
        return name, airfoil, info, None, None

    def _show_param(self) -> None:
        from plots.parameterization_plots import build_parameterization_figure

        data = self._param_data()
        if data is None:
            return
        name, airfoil, info, vector, optimized = data
        fig = build_parameterization_figure(airfoil, info, vector, optimized, compact=True,
                                            title=name + (" (partida e otimizado)" if vector is not None
                                                          else " (partida; ainda não otimizado)"))
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        master = self.param_canvas.get_tk_widget().master
        self.param_canvas.get_tk_widget().destroy()
        self.param_canvas = FigureCanvasTkAgg(fig, master=master)
        self.param_canvas.get_tk_widget().configure(width=PARAM_W, height=PARAM_H)
        self.param_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.param_canvas.draw()
        if info.get("kind") == "cst":
            self.param_status.set(f"{name}: CST ordem {info.get('order')}, "
                                  f"{len(info['seed'])} variáveis, erro do ajuste "
                                  f"{float(info.get('rms', float('nan'))):.1e} c.")
        else:
            self.param_status.set(f"{name}: Hicks-Henne, {len(info['seed'])} variáveis.")

    def _open_param_window(self) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        from plots.parameterization_plots import build_parameterization_figure

        data = self._param_data()
        if data is None:
            messagebox.showinfo("Parametrização", "Selecione um perfil na lista.")
            return
        name, airfoil, info, vector, optimized = data
        top = tk.Toplevel(self)
        top.title(f"Parametrização: {name}")
        top.geometry("1250x950")
        fig = build_parameterization_figure(airfoil, info, vector, optimized, title=name)
        canvas = FigureCanvasTkAgg(fig, master=top)
        NavigationToolbar2Tk(canvas, top).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def _algorithm_changed(self) -> None:
        """Atualiza a explicação do algoritmo selecionado."""
        self.algorithm_note.set(_algorithm_note(self.algorithm.get()))


def _algorithm_note(algorithm: str) -> str:
    """Justificativa técnica de cada algoritmo, exibida na interface."""
    notes = {
        "differential_evolution": (
            "Evolução diferencial: populacional, sem gradiente, robusta ao ruído do "
            "XFOIL e capaz de escapar de mínimos locais. É a escolha padrão para "
            "este problema, cujas variáveis são contínuas e a função objetivo é "
            "cara e localmente descontínua."
        ),
        "nsga2": (
            "NSGA-II: gera a fronteira de Pareto em vez de uma única solução. Use "
            "quando os objetivos forem genuinamente conflitantes e você quiser ver "
            "o custo de cada troca. Exige mais avaliações do XFOIL."
        ),
        "nelder_mead": (
            "Nelder-Mead: busca local por simplex, sem gradiente. Adequada apenas "
            "para refinar uma solução já boa — é frágil em muitas dimensões e não "
            "escapa de mínimos locais."
        ),
    }
    return notes.get(algorithm, "")


def _pct(value) -> str:
    """Formata um ganho percentual para a tabela."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/d"
    if number != number:  # nan
        return "n/d"
    return f"{number:+.2f}"


def parse_stations(text: str) -> list:
    """``"0,75: 4; 0,9: 2"`` → ``[[0.75, 0.04], [0.9, 0.02]]`` (espessura em % → fração)."""
    from core.config import ConfigError

    out = []
    for chunk in (text or "").replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ConfigError(f"Estação '{chunk}': use x/c: espessura %, ex.: 0,75: 4.")
        a, b = chunk.split(":", 1)
        try:
            x = float(a.strip().replace(",", "."))
            t = float(b.strip().replace("%", "").replace(",", "."))
        except ValueError:
            raise ConfigError(f"Estação '{chunk}': números inválidos.") from None
        out.append([x, t / 100.0])
    return out


def format_stations(items) -> str:
    parts = []
    for item in items:
        try:
            parts.append(f"{float(item[0]):g}: {100 * float(item[1]):g}".replace(".", ","))
        except (TypeError, ValueError, IndexError):
            continue
    return "; ".join(parts)


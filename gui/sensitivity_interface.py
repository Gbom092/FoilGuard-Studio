"""Aba de análise de sensibilidade a imprecisões construtivas."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, List

from core.config import AppConfig
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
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
        self.rough_model = tk.StringVar(value="crítico (Re_k)")
        ttk.Combobox(rough_box, textvariable=self.rough_model,
                     values=["crítico (Re_k)", "empírico"], state="readonly",
                     width=16).grid(row=5, column=0, sticky="w", **PADDING)
        self.rek_crit = LabeledEntry(
            rough_box, "Re_k crítico", 600.0, "float", width=10,
            tooltip="Transição quando u_k·k/ν passa deste valor (rugosidade distribuída: ~600).")
        self.rek_crit.grid(row=5, column=1, sticky="ew")
        ttk.Label(
            rough_box,
            text="A rugosidade é modelada de duas formas: ruído geométrico na superfície "
                 "e deslocamento da transição. No modelo crítico, a transição sai da camada "
                 "limite calculada pelo XFOIL: ocorre onde Re_k = u_k·k/ν passa do valor "
                 "crítico. Em baixo Reynolds esse mecanismo domina o aumento de arrasto.",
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

        self.upper_factor = LabeledEntry(
            wav_box, "Fator do extradorso", 1.0, "float", width=10,
            tooltip="1 = estufa para fora · negativo = afunda para dentro · 0 = extradorso liso",
        )
        self.upper_factor.grid(row=4, column=0, sticky="ew")
        self.lower_factor = LabeledEntry(
            wav_box, "Fator do intradorso", 1.0, "float", width=10,
            tooltip="1 = estufa para fora · negativo = afunda para dentro · 0 = intradorso liso",
        )
        self.lower_factor.grid(row=4, column=1, sticky="ew")
        ttk.Label(
            wav_box,
            text="Fatores: 1 = a superfície estufa para fora; negativo = afunda para dentro (filme puxado "
                 "para a cavidade); 0 = lado liso. Só a região entre os chapeamentos abaula. A perturbação "
                 "vai suavemente a zero nas bordas, evitando degraus geométricos artificiais.",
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
        self.mc_lot = LabeledEntry(
            mc_box, "Amostras do lote", 30, "int", width=10,
            tooltip="Perfis fabricados com todos os defeitos sorteados juntos: alimentam a "
                    "envoltória das polares e a taxa de aprovação. 0 desliga.",
        )
        self.mc_lot.grid(row=3, column=0, sticky="ew")
        self.mc_lot.entry.bind("<KeyRelease>", lambda _e: self._update_cost_estimate())
        self.mc_sampling = tk.StringVar(value="hipercubo latino")
        ttk.Combobox(mc_box, textvariable=self.mc_sampling,
                     values=["hipercubo latino", "sorteio puro"], state="readonly",
                     width=16).grid(row=3, column=1, sticky="w", **PADDING)
        self.mc_independent = tk.BooleanVar(value=True)
        ttk.Checkbutton(mc_box, text="Extradorso e intradorso sorteados separadamente",
                        variable=self.mc_independent).grid(row=4, column=0, columnspan=2,
                                                           sticky="w", **PADDING)
        self.yield_loss = LabeledEntry(
            mc_box, "Piora admitida no lote [%]", 5.0, "float", width=10,
            tooltip="Requisito padrão da taxa de aprovação: CLmax e (CL/CD)max até X% abaixo "
                    "do nominal e CDmin até X% acima.",
        )
        self.yield_loss.grid(row=5, column=0, sticky="ew")

        ttk.Label(
            mc_box,
            text="Cada vão de nervura recebe amplitude sorteada. O índice deixa de ser "
                 "um número e passa a ter média e desvio — permitindo saber se a "
                 "diferença entre dois perfis é maior que a variabilidade da própria "
                 "fabricação. O hipercubo latino cobre a faixa de forma uniforme com menos "
                 "amostras que o sorteio puro. Multiplica o tempo de execução.",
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

        # --- espessura, arqueamento e degrau ---------------------------------- #
        shape_box = ttk.LabelFrame(parent, text="Espessura, arqueamento e degrau/junta")
        shape_box.pack(fill="x", padx=6, pady=6)
        self.thickness_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(shape_box, text="Espessura máxima fora do nominal",
                        variable=self.thickness_enabled).grid(row=0, column=0, sticky="w", **PADDING)
        self.thickness_deltas = tk.StringVar(value="-0.004, 0.004")
        ttk.Entry(shape_box, textvariable=self.thickness_deltas, width=22).grid(
            row=0, column=1, sticky="ew", **PADDING)
        self.camber_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(shape_box, text="Arqueamento máximo fora do nominal",
                        variable=self.camber_enabled).grid(row=1, column=0, sticky="w", **PADDING)
        self.camber_deltas = tk.StringVar(value="-0.004, 0.004")
        ttk.Entry(shape_box, textvariable=self.camber_deltas, width=22).grid(
            row=1, column=1, sticky="ew", **PADDING)
        self.step_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(shape_box, text="Degrau/junta: alturas [c]",
                        variable=self.step_enabled).grid(row=2, column=0, sticky="w", **PADDING)
        self.step_heights = tk.StringVar(value="-0.0008, 0.0008")
        ttk.Entry(shape_box, textvariable=self.step_heights, width=22).grid(
            row=2, column=1, sticky="ew", **PADDING)
        self.step_position = LabeledEntry(shape_box, "Início do degrau [c]", 0.15, "float", width=10)
        self.step_length = LabeledEntry(shape_box, "Largura da faixa [c]", 0.05, "float", width=10)
        self.step_ramp = LabeledEntry(shape_box, "Rampa [c]", 0.01, "float", width=10)
        self.step_position.grid(row=3, column=0, sticky="ew")
        self.step_length.grid(row=3, column=1, sticky="ew")
        self.step_ramp.grid(row=4, column=0, sticky="ew")
        self.step_surface = tk.StringVar(value="upper")
        ttk.Combobox(shape_box, textvariable=self.step_surface, values=["upper", "lower", "both"],
                     state="readonly", width=10).grid(row=4, column=1, sticky="w", **PADDING)
        ttk.Label(
            shape_box,
            text="Valores em fração da corda, com sinal (negativo = mais fino, menos "
                 "arqueado ou degrau para dentro). O degrau é uma faixa deslocada que começa "
                 "no início indicado (padrão: fim do chapeamento do bordo de ataque), com "
                 "rampas curtas em vez de uma parede vertical.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
        shape_box.columnconfigure(0, weight=1)
        shape_box.columnconfigure(1, weight=1)

        # --- mapa ao longo da corda --------------------------------------------- #
        cw_box = ttk.LabelFrame(parent, text="Mapa ao longo da corda")
        cw_box.pack(fill="x", padx=6, pady=6)
        self.cw_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(cw_box, text="Passear um calombo de Hicks-Henne pela corda",
                        variable=self.cw_enabled, command=self._update_cost_estimate).grid(
            row=0, column=0, columnspan=2, sticky="w", **PADDING)
        self.cw_n = LabeledEntry(cw_box, "Nº de posições", 12, "int", width=10)
        self.cw_amp = LabeledEntry(cw_box, "Altura do calombo [c]", 0.002, "float", width=10)
        self.cw_n.grid(row=1, column=0, sticky="ew")
        self.cw_amp.grid(row=1, column=1, sticky="ew")
        self.cw_n.entry.bind("<KeyRelease>", lambda _e: self._update_cost_estimate())
        ttk.Label(cw_box, text="Mostra onde a superfície mais pesa em CL e CD, em cada α. "
                               "Uma polar a mais por posição.",
                  foreground="#666666", font=("", 8), wraplength=520, justify="left").grid(
            row=2, column=0, columnspan=2, sticky="w", padx=6)
        cw_box.columnconfigure(0, weight=1)
        cw_box.columnconfigure(1, weight=1)

        # --- confiabilidade e voo ---------------------------------------------- #
        rel_box = ttk.LabelFrame(parent, text="Confiabilidade e efeito no voo")
        rel_box.pack(fill="x", padx=6, pady=6)
        self.payload_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(rel_box, text="Calcular a carga útil (módulo 4) de cada caso e do lote",
                        variable=self.payload_on).grid(row=0, column=0, columnspan=2,
                                                       sticky="w", **PADDING)
        self.noise_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(rel_box, text="Medir o ruído numérico do XFOIL (3 polares a mais)",
                        variable=self.noise_on).grid(row=1, column=0, columnspan=2,
                                                     sticky="w", **PADDING)
        ttk.Label(rel_box, text="Reynolds extras (ex.: decolagem), separados por vírgula:").grid(
            row=2, column=0, columnspan=2, sticky="w", **PADDING)
        self.extra_re = tk.StringVar(value="")
        ttk.Entry(rel_box, textvariable=self.extra_re).grid(row=3, column=0, columnspan=2,
                                                            sticky="ew", **PADDING)
        ttk.Label(rel_box,
                  text="A carga útil usa a aeronave e a missão de Missão › Carga útil. Cada Reynolds extra "
                       "recalcula o perfil ideal, o maior nível de cada defeito e o combinado. "
                       "Distribuições medidas dos defeitos vão em "
                       "construction.monte_carlo.distributions no arquivo de configuração.",
                  foreground="#666666", font=("", 8), wraplength=520, justify="left").grid(
            row=4, column=0, columnspan=2, sticky="w", padx=6)
        self.alpha_bands = LabeledEntry(rel_box, "Faixas de α da transição da rugosidade", 3, "int", width=6,
                                        tooltip="A transição causada pela rugosidade é recalculada com a camada "
                                                "limite de cada faixa (1 = uma só, no meio da referência). Cada "
                                                "faixa a mais é uma polar a mais por caso com rugosidade.")
        self.alpha_bands.grid(row=5, column=0, columnspan=2, sticky="w")
        self.retry_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(rel_box, text="Refazer casos sem convergir (passo de α menor, mais iterações)",
                        variable=self.retry_on).grid(row=6, column=0, columnspan=2, sticky="w", **PADDING)
        self.bootstrap = LabeledEntry(rel_box, "Reamostragens do bootstrap (IC 95 %; 0 = desliga)", 300, "int",
                                      width=6, tooltip="Intervalo de confiança da aprovação do lote e dos "
                                                       "índices de Sobol.")
        self.bootstrap.grid(row=7, column=0, columnspan=2, sticky="w")
        rel_box.columnconfigure(0, weight=1)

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
            frame, text="Gráficos do perfil selecionado (imperfeições, envoltória, tornado, "
                        "corda, aprovação, estol, tolerâncias)",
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
        self.upper_factor.set(construction.waviness.upper_surface_factor)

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

        self.rough_model.set("crítico (Re_k)" if construction.roughness.transition_model == "critical"
                             else "empírico")
        self.rek_crit.set(construction.roughness.critical_reynolds)
        self.payload_on.set(construction.payload_metric)
        self.noise_on.set(construction.noise_check)
        self.alpha_bands.set(getattr(construction.roughness, "alpha_bands", 3))
        self.retry_on.set(getattr(construction, "retry_failed", True))
        self.bootstrap.set(getattr(construction, "bootstrap", 300))
        self.extra_re.set(", ".join(f"{r:g}" for r in construction.extra_reynolds))
        self.mc_enabled.set(construction.monte_carlo.enabled)
        self.mc_n.set(construction.monte_carlo.n_realizations)
        self.mc_lot.set(construction.monte_carlo.lot_samples)
        self.mc_sampling.set("hipercubo latino" if construction.monte_carlo.sampling == "lhs"
                             else "sorteio puro")
        self.mc_independent.set(construction.waviness.independent_surfaces)
        self.yield_loss.set(construction.yield_loss_percent)

        self.thickness_enabled.set(construction.thickness.enabled)
        self.thickness_deltas.set(", ".join(f"{v:g}" for v in construction.thickness.deltas))
        self.camber_enabled.set(construction.camber.enabled)
        self.camber_deltas.set(", ".join(f"{v:g}" for v in construction.camber.deltas))
        st = construction.step
        self.step_enabled.set(st.enabled)
        self.step_heights.set(", ".join(f"{v:g}" for v in st.heights))
        self.step_position.set(st.position)
        self.step_length.set(st.length)
        self.step_ramp.set(st.ramp)
        self.step_surface.set(st.surface)
        cw = construction.chordwise
        self.cw_enabled.set(cw.enabled)
        self.cw_n.set(cw.n_positions)
        self.cw_amp.set(cw.amplitude)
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
        construction.waviness.upper_surface_factor = self.upper_factor.get(
            construction.waviness.upper_surface_factor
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
        construction.roughness.transition_model = (
            "critical" if self.rough_model.get().startswith("crítico") else "empirical")
        construction.roughness.critical_reynolds = self.rek_crit.get(
            construction.roughness.critical_reynolds)
        construction.payload_metric = bool(self.payload_on.get())
        construction.noise_check = bool(self.noise_on.get())
        construction.roughness.alpha_bands = max(1, self.alpha_bands.get(3))
        construction.retry_failed = bool(self.retry_on.get())
        construction.bootstrap = max(0, self.bootstrap.get(300))
        construction.extra_reynolds = [r for r in _parse_list(self.extra_re.get(), []) if r > 0]
        construction.monte_carlo.lot_samples = max(
            0, self.mc_lot.get(construction.monte_carlo.lot_samples)
        )
        construction.monte_carlo.sampling = (
            "lhs" if self.mc_sampling.get() == "hipercubo latino" else "random"
        )
        construction.waviness.independent_surfaces = bool(self.mc_independent.get())
        construction.yield_loss_percent = self.yield_loss.get(construction.yield_loss_percent)

        construction.thickness.enabled = bool(self.thickness_enabled.get())
        construction.thickness.deltas = _parse_list(self.thickness_deltas.get(),
                                                    construction.thickness.deltas)
        construction.camber.enabled = bool(self.camber_enabled.get())
        construction.camber.deltas = _parse_list(self.camber_deltas.get(),
                                                 construction.camber.deltas)
        st = construction.step
        st.enabled = bool(self.step_enabled.get())
        st.heights = _parse_list(self.step_heights.get(), st.heights)
        st.position = self.step_position.get(st.position)
        st.length = self.step_length.get(st.length)
        st.ramp = self.step_ramp.get(st.ramp)
        st.surface = self.step_surface.get()
        cw = construction.chordwise
        cw.enabled = bool(self.cw_enabled.get())
        cw.n_positions = max(1, self.cw_n.get(cw.n_positions))
        cw.amplitude = self.cw_amp.get(cw.amplitude)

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
        if not hasattr(self, "mc_lot"):
            return
        parts = []
        if self.mc_enabled.get():
            n = max(1, self.mc_n.get(10))
            parts.append(f"ondulação ×{n}")
            lot = max(0, self.mc_lot.get(0) or 0)
            if lot:
                parts.append(f"+{lot} do lote")
        if getattr(self, "cw_enabled", None) is not None and self.cw_enabled.get():
            parts.append(f"+{max(1, self.cw_n.get(12) or 12)} do mapa na corda")
        self.mc_cost.set(("→ polares por perfil: " + ", ".join(parts)) if parts else "")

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
                              cfg.tolerance_stall_deg, cfg.tolerance_clmax, cfg)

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


class ZoomFigure(ttk.Frame):
    """Figura do Matplotlib que só amplia ou reduz, sem deformar.

    O tamanho da figura em polegadas fica fixo (o do projeto do gráfico); ao
    redimensionar a janela muda só a resolução, como um zoom. Assim a razão de
    aspecto e a disposição de títulos e legendas nunca mudam, e nada se
    sobrepõe.
    """

    TARGET_WIDTH_IN = 12.0

    def __init__(self, master: tk.Misc, fig: Any) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        super().__init__(master)
        self.fig = fig
        w0, h0 = (float(v) for v in fig.get_size_inches())
        # Figuras largas encolhem para ~12 pol: o texto fica proporcionalmente
        # maior na tela (o layout restrito reacomoda tudo nesse tamanho).
        k = min(1.0, self.TARGET_WIDTH_IN / w0)
        self.w_in, self.h_in = w0 * k, h0 * k
        fig.set_size_inches(self.w_in, self.h_in, forward=False)
        self.area = tk.Frame(self, bg="white", highlightthickness=0)
        self.area.pack(side="top", fill="both", expand=True)
        self.canvas = FigureCanvasTkAgg(fig, master=self.area)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(highlightthickness=0)
        bar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        bar.update()
        bar.pack(side="bottom", fill="x")
        self.area.bind("<Configure>", self._fit)
        self.widget.bind("<Map>", lambda _e: self.after_idle(self._refit), add="+")
        self._last = (0, 0)

    def _refit(self) -> None:
        self._apply(self.area.winfo_width(), self.area.winfo_height(), force=True)

    def _fit(self, event: Any) -> None:
        self._apply(event.width, event.height)

    def _apply(self, width: int, height: int, force: bool = False) -> None:
        if width < 20 or height < 20 or (not force and (width, height) == self._last):
            return
        self._last = (width, height)
        dpi = max(30.0, 0.985 * min(width / self.w_in, height / self.h_in))
        ratio = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
        # Telas com escala (125%, 150%…): o Matplotlib multiplica a resolução
        # pela razão de pixels; guardando a original assim, o tamanho em
        # polegadas fica o mesmo em qualquer escala.
        self.fig._original_dpi = dpi / ratio
        self.fig._set_dpi(dpi, forward=False)
        self.fig.set_size_inches(self.w_in, self.h_in, forward=False)
        w, h = int(round(self.w_in * dpi)), int(round(self.h_in * dpi))
        self.widget.place(relx=0.5, rely=0.5, anchor="center", width=w, height=h)
        if (self.widget.winfo_width(), self.widget.winfo_height()) == (w, h):
            # Sem evento de redimensionamento: refaz a imagem no tamanho certo.
            self.canvas._resize_figure_for_canvas_size(w, h)
            self.fig.set_size_inches(self.w_in, self.h_in, forward=False)
        self.canvas.draw_idle()


#: Grupos e páginas da janela de gráficos: (grupo, chave, título, como ler).
_PAGES = (
    ("Visão geral", "schematic", "Onde fica cada imperfeição",
     "Cada imperfeição no nível mais forte simulado, desenhada ampliada sobre o perfil, com o "
     "que ela causa em relação ao perfil sem defeito."),
    ("Visão geral", "tornado", "Quais defeitos mais pesam",
     "Um defeito por vez. Barra para a esquerda = piora. O de cima é onde vale mais a pena "
     "caprichar na fabricação."),
    ("Visão geral", "sobol", "Peso de cada defeito no lote (Sobol)",
     "Com todos os defeitos variando juntos, quanto da variação de cada métrica vem de cada "
     "defeito (escuro: sozinho; claro: com as interações). Q² abaixo de 0,5 = pouco confiável: "
     "aumente as amostras do lote."),
    ("Visão geral", "map", "Mapa das imperfeições",
     "Cada ponto é um caso de defeito. A cruz é o perfil sem defeito; quanto mais para baixo "
     "e para a esquerda, pior. O tamanho do ponto é a intensidade."),
    ("Impacto no voo", "envelope", "Envoltória das polares",
     "Preto: perfil nominal. Faixas: como as polares variam entre as amostras (escura = ±1σ, "
     "clara = mínimo a máximo). Mostra se o estol chega antes e quanto o arrasto sobe."),
    ("Impacto no voo", "stall", "Estol e perda de CL",
     "Esquerda: CL × α do perfil ideal e do nível mais forte de cada defeito (▼ início do "
     "estol, ▲ CLmax). Direita: quanto cada defeito antecipa o estol e tira de CLmax; a faixa "
     "verde é a tolerância."),
    ("Impacto no voo", "reynolds", "Outros Reynolds",
     "O maior nível de cada defeito recalculado em cada Reynolds. Um defeito inofensivo em "
     "cruzeiro pode pesar na decolagem."),
    ("Onde está o problema", "chordwise", "Zonas críticas ao longo da corda",
     "Um calombo pequeno é colocado em cada posição marcada. A cor diz quanto CL (em cima) e "
     "CD (embaixo) mudam em cada α: as regiões fortes pedem mais cuidado com a superfície."),
    ("Onde está o problema", "response", "Resposta à intensidade",
     "Como cada métrica piora à medida que o defeito aumenta. A linha pontilhada é a perda "
     "admitida; onde a curva a cruza é a tolerância de fabricação."),
    ("Onde está o problema", "normal", "Erro na superfície",
     "Em cima, o desvio da superfície ampliado; embaixo, o desvio ao longo da corda de cada "
     "defeito. Serve para conferir se a imperfeição gerada é realista."),
    ("Chance de falha", "yield", "Aprovação do lote",
     "Perfis fabricados com todos os defeitos sorteados juntos. Ajuste os requisitos acima e "
     "clique em Recalcular: o título mostra quantos % do lote atendem."),
    ("Chance de falha", "montecarlo", "Variação entre asas",
     "Quanto o resultado da ondulação varia de uma asa para outra com o mesmo nível de "
     "defeito. A última figura mostra se o número de realizações já basta."),
    ("Tabelas", "tables", "Tolerâncias de fabricação",
     "Até onde cada defeito pode ir antes de a perda passar do limite, em % da corda."),
)


def _profile_plots_window(master: tk.Misc, result: Any, loss: float,
                          stall_deg: float = 1.0, clmax_tol: float = 0.05,
                          cfg: Any = None) -> None:
    """Janela com os gráficos de sensibilidade de um perfil, organizada por pergunta."""
    from plots import sensitivity_plots as sp

    available = {
        "chordwise": bool(result.chordwise),
        "yield": bool(result.lot),
        "montecarlo": bool(sp.monte_carlo_groups(result)),
        "sobol": len([o for o in result.lot if o.ok]) >= 8,
        "reynolds": bool(getattr(result, "by_reynolds", None)),
    }
    builders = {
        "schematic": lambda: sp.build_defect_schematic(result),
        "tornado": lambda: sp.build_tornado(result),
        "map": lambda: sp.build_sensitivity_map(result),
        "envelope": lambda: sp.build_polar_envelope(result),
        "stall": lambda: sp.build_stall_figure(result, stall_deg, clmax_tol),
        "chordwise": lambda: sp.build_chordwise_map(result),
        "response": lambda: sp.build_dose_response(result, allowed_loss=loss),
        "montecarlo": lambda: sp.build_monte_carlo_figure(result),
        "sobol": lambda: sp.build_sobol_figure(result),
        "reynolds": lambda: sp.build_reynolds_figure(result),
    }

    top = tk.Toplevel(master)
    top.title(f"Sensibilidade construtiva: {result.profile}")
    top.geometry("1400x840")
    top.minsize(900, 560)
    paned = ttk.PanedWindow(top, orient="horizontal")
    paned.pack(fill="both", expand=True)

    side = ttk.Frame(paned, width=230)
    paned.add(side, weight=0)
    nav = ttk.Treeview(side, show="tree", selectmode="browse")
    nav.column("#0", width=225)
    nav.pack(fill="both", expand=True, padx=(6, 0), pady=6)

    body = ttk.Frame(paned)
    paned.add(body, weight=1)
    head = ttk.Frame(body)
    head.pack(fill="x", padx=10, pady=(8, 2))
    title_var, help_var = tk.StringVar(), tk.StringVar()
    ttk.Label(head, textvariable=title_var, font=("", 13, "bold")).pack(anchor="w")
    help_lbl = ttk.Label(head, textvariable=help_var, foreground="#444444", wraplength=1050,
                         justify="left")
    help_lbl.pack(anchor="w", pady=(2, 0))
    head.bind("<Configure>", lambda e: help_lbl.configure(wraplength=max(300, e.width - 10)))
    content = ttk.Frame(body)
    content.pack(fill="both", expand=True, padx=6, pady=(2, 6))

    cache: Dict[str, Any] = {}
    pages = {key: (title, text) for _, key, title, text in _PAGES}
    groups: Dict[str, str] = {}
    for group, key, title, _ in _PAGES:
        if not available.get(key, True):
            continue
        if group not in groups:
            groups[group] = nav.insert("", "end", text=group, open=True)
        nav.insert(groups[group], "end", iid=key, text="   " + title)

    def clear() -> None:
        for w in content.winfo_children():
            w.destroy()

    def show(key: str) -> None:
        title, text = pages[key]
        title_var.set(title)
        help_var.set(text)
        clear()
        if key == "normal":
            _normal_error_view(content, result, cfg)
        elif key == "yield":
            _yield_view(content, result, cfg)
        elif key == "tables":
            _tables_view(content, result, loss, stall_deg, clmax_tol)
        else:
            if key not in cache:
                top.configure(cursor="watch")
                top.update_idletasks()
                cache[key] = builders[key]()
                top.configure(cursor="")
            ZoomFigure(content, cache[key]).pack(fill="both", expand=True)

    def on_select(_e=None) -> None:
        sel = nav.selection()
        if sel and sel[0] in pages:
            show(sel[0])

    nav.bind("<<TreeviewSelect>>", on_select)
    nav.selection_set("schematic")

    def on_close() -> None:
        import matplotlib.pyplot as plt

        for fig in cache.values():
            plt.close(fig)
        top.destroy()

    top.protocol("WM_DELETE_WINDOW", on_close)


def _normal_error_view(frame: ttk.Frame, result: Any, cfg: Any) -> None:
    """Erro na superfície, com escolha do caso e do fator de ampliação."""
    from plots.sensitivity_plots import build_normal_error, normal_error_cases

    cases = list(normal_error_cases(result))
    if not cases:
        ttk.Label(frame, text="Sem casos para mostrar.").pack()
        return
    bar = ttk.Frame(frame)
    bar.pack(fill="x", padx=4, pady=(0, 4))
    ttk.Label(bar, text="Caso:").pack(side="left")
    case_var = tk.StringVar(value=cases[0])
    ttk.Combobox(bar, textvariable=case_var, values=cases, state="readonly",
                 width=34).pack(side="left", padx=4)
    ttk.Label(bar, text="Ampliação do desenho (0 = automática):").pack(side="left", padx=(14, 2))
    scale_var = tk.StringVar(value="0")
    ttk.Spinbox(bar, from_=0, to=500, increment=5, textvariable=scale_var,
                width=6).pack(side="left")
    chord = float(getattr(getattr(cfg, "waviness", None), "chord_mm", 0.0) or 0.0)
    holder = {"w": None, "fig": None}

    def redraw(*_a) -> None:
        import matplotlib.pyplot as plt

        try:
            scale = float(scale_var.get().replace(",", "."))
        except ValueError:
            scale = 0.0
        if holder["w"] is not None:
            holder["w"].destroy()
            plt.close(holder["fig"])
        holder["fig"] = build_normal_error(result, case_var.get(), scale if scale > 0 else None, chord)
        holder["w"] = ZoomFigure(frame, holder["fig"])
        holder["w"].pack(fill="both", expand=True)

    ttk.Button(bar, text="Atualizar", command=redraw).pack(side="left", padx=8)
    case_var.trace_add("write", redraw)
    redraw()


def _yield_view(frame: ttk.Frame, result: Any, cfg: Any) -> None:
    """Lote fabricado: requisitos editáveis e taxa de aprovação."""
    from plots.sensitivity_plots import YIELD_METRICS, build_yield_figure, lot_requirements

    loss = float(getattr(cfg, "yield_loss_percent", 5.0) or 5.0)
    req0 = lot_requirements(result, loss, getattr(cfg, "requirements", None))
    bar = ttk.Frame(frame)
    bar.pack(fill="x", padx=4, pady=(0, 4))
    ttk.Label(bar, text="Requisitos:").pack(side="left")
    vars_: Dict[str, tk.StringVar] = {}
    for key, name, sense in YIELD_METRICS:
        ttk.Label(bar, text=f"{name} {'≥' if sense == '>=' else '≤'}").pack(side="left", padx=(10, 2))
        v = tk.StringVar(value=f"{req0.get(key, float('nan')):.4g}")
        ttk.Entry(bar, textvariable=v, width=9).pack(side="left")
        vars_[key] = v
    holder = {"w": None, "fig": None}

    def redraw() -> None:
        import matplotlib.pyplot as plt

        req = {}
        for key, v in vars_.items():
            try:
                req[key] = float(v.get().replace(",", "."))
            except ValueError:
                continue
        if holder["w"] is not None:
            holder["w"].destroy()
            plt.close(holder["fig"])
        holder["fig"] = build_yield_figure(result, req)
        holder["w"] = ZoomFigure(frame, holder["fig"])
        holder["w"].pack(fill="both", expand=True)

    ttk.Button(bar, text="Recalcular", command=redraw).pack(side="left", padx=10)
    redraw()


def _tables_view(frame: ttk.Frame, result: Any, loss: float, stall_deg: float,
                 clmax_tol: float) -> None:
    """Tolerâncias de fabricação e efeito no estol, numa página só."""
    from construction.simulator import stall_table, tolerance_limits
    from plots.sensitivity_plots import RESPONSE_METRICS

    sf = ScrollableFrame(frame)
    sf.pack(fill="both", expand=True)
    inner = sf.inner

    def section(title: str, note: str) -> None:
        ttk.Label(inner, text=title, font=("", 10, "bold")).pack(anchor="w", padx=8, pady=(10, 0))
        ttk.Label(inner, text=note, foreground="#555555", wraplength=1000,
                  justify="left").pack(anchor="w", padx=8, pady=(0, 2))

    rows = tolerance_limits(result, RESPONSE_METRICS, loss)
    section(f"Perda de até {loss:g}% em cada métrica",
            "Maior intensidade do defeito, em % da corda. \"> x\": nem o nível mais forte simulado "
            "chegou a essa perda. Defeitos com sinal: \"−a / +b\" para baixo e para cima do nominal.")
    _table(inner, rows, 260)

    ta = tolerance_limits(result, ["alpha_stall"], stall_deg, absolute=True)
    tc = {r["defeito"]: r for r in tolerance_limits(result, ["CLmax"], clmax_tol, absolute=True)}
    section(f"Estol antecipado até {stall_deg:g}° e perda de CLmax até {clmax_tol:g}",
            "Mesma leitura, com limite absoluto em vez de percentual.")
    _table(inner, [{"defeito": r["defeito"], f"estol ≤ {stall_deg:g}° [%c]": r["alpha_stall [%c]"],
                    f"CLmax ≤ {clmax_tol:g} [%c]": tc.get(r["defeito"], {}).get("CLmax [%c]", "—")}
                   for r in ta], 300)

    section("Efeito de cada caso no estol",
            "Δα estol < 0: o estol chega antes. ΔCLmax < 0: perde CL máximo. Ordenado pela "
            "perda de CLmax.")
    keep = ("defeito", "intensidade [%c]", "Δα estol [°]", "ΔCLmax", "ΔCLmax [%]")
    _table(inner, [{k: r[k] for k in keep} for r in stall_table(result)], 220)

    rough = [o for o in result.outcomes if o.case.family == "roughness"]
    if rough:
        section("Transição causada pela rugosidade",
                "Modelo crítico (Re_k): 1.0 = a rugosidade não antecipa a transição."
                if getattr(result, "roughness_model", "") == "critical" else "Modelo empírico.")
        _table(inner, [{"k [%c]": round(100 * float(o.case.parameters.get("k", 0)), 4),
                        "transição extradorso [x/c]": o.case.parameters.get("xtr_top"),
                        "transição intradorso [x/c]": o.case.parameters.get("xtr_bottom")}
                       for o in rough], 160)
    noise = getattr(result, "noise_percent", {}) or {}
    if noise:
        section("Ruído numérico do XFOIL",
                "Maior variação de cada métrica do perfil ideal só por mudar o painelamento. "
                "Efeitos menores que isso não se distinguem do ruído (faixa cinza no tornado).")
        _table(inner, [{"métrica": k, "ruído [%]": round(v, 3)} for k, v in sorted(noise.items())
                       if k in ("CLmax", "CDmin", "CDref", "CL_CDmax", "CL_CDref", "alpha_stall",
                                "CMref", "payload_kg")], 160)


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

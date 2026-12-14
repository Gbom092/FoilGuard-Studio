"""Aba de desempenho de missão: carga útil máxima na pista disponível."""

from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

from core.config import AppConfig
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext
from pipelines.mission import MissionPipelineResult, run_mission

logger = get_logger(__name__)


class MissionTab(BaseTab):
    """Interface do pipeline de desempenho de missão."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(
            master, app, "Desempenho de missão — carga útil", "profiles_selection"
        )

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Aeronave, propulsão e critérios da missão."""
        # --- aeronave --------------------------------------------------- #
        plane = ttk.LabelFrame(parent, text="Aeronave")
        plane.pack(fill="x", padx=6, pady=6)

        self.wing_area = LabeledEntry(plane, "Área alar [m²]", 0.90, "float", width=10)
        self.span = LabeledEntry(plane, "Envergadura [m]", 2.20, "float", width=10)
        self.empty_mass = LabeledEntry(plane, "Massa vazia [kg]", 3.00, "float", width=10)
        self.cd0_extra = LabeledEntry(
            plane, "CD0 do restante", 0.030, "float", width=10,
            tooltip="Fuselagem, empenagem, trem de pouso e interferência",
        )
        self.wing_area.grid(row=0, column=0, sticky="ew")
        self.span.grid(row=0, column=1, sticky="ew")
        self.empty_mass.grid(row=1, column=0, sticky="ew")
        self.cd0_extra.grid(row=1, column=1, sticky="ew")

        self.oswald = LabeledEntry(plane, "Fator de Oswald", 0.85, "float", width=10)
        self.cl3d = LabeledEntry(
            plane, "CLmax asa / perfil", 0.90, "float", width=10,
            tooltip="A asa finita não atinge o CLmax da seção. Típico: 0,85–0,92",
        )
        self.oswald.grid(row=2, column=0, sticky="ew")
        self.cl3d.grid(row=2, column=1, sticky="ew")

        self.ground_alpha = LabeledEntry(
            plane, "Atitude na corrida [°]", 2.0, "float", width=10,
            tooltip="Ângulo de ataque imposto pelo trem de pouso",
        )
        self.friction = LabeledEntry(
            plane, "Atrito de rolamento", 0.05, "float", width=10,
            tooltip="Grama alta 0,08 · grama baixa 0,05 · asfalto 0,03",
        )
        self.ground_alpha.grid(row=3, column=0, sticky="ew")
        self.friction.grid(row=3, column=1, sticky="ew")

        self.wing_height = LabeledEntry(
            plane, "Altura da asa [m]", 0.20, "float", width=10
        )
        self.wing_height.grid(row=4, column=0, sticky="ew")
        self.ground_effect = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            plane, text="Considerar efeito solo", variable=self.ground_effect
        ).grid(row=4, column=1, sticky="w", **PADDING)

        self.aspect_info = tk.StringVar(value="")
        ttk.Label(plane, textvariable=self.aspect_info, foreground="#B8860B",
                  font=("", 8)).grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
        for entry in (self.wing_area, self.span):
            entry.entry.bind("<KeyRelease>", lambda _e: self._update_aspect_ratio())

        ttk.Label(
            plane,
            text="A polar do XFOIL descreve uma seção de envergadura infinita. Aqui ela "
                 "vira aeronave: perda de CLmax da asa finita, arrasto induzido e "
                 "arrasto de tudo que não é asa.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=6, column=0, columnspan=2, sticky="w", padx=6)
        plane.columnconfigure(0, weight=1)
        plane.columnconfigure(1, weight=1)

        # --- propulsão -------------------------------------------------- #
        power = ttk.LabelFrame(parent, text="Conjunto motor-hélice")
        power.pack(fill="x", padx=6, pady=6)

        ttk.Label(
            power,
            text="Esta aba usa o modelo quadrático ou a tabela de bancada. O modelo "
                 "eletromecânico completo (motor, hélice e bateria acoplados) fica na "
                 "subaba Missão › Decolagem (análise completa da aeronave), e é o mesmo conjunto de parâmetros.",
            foreground="#B8860B", font=("", 8), wraplength=520, justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 0))

        self.static_thrust = LabeledEntry(
            power, "Tração estática [N]", 32.0, "float", width=10
        )
        self.zero_thrust_speed = LabeledEntry(
            power, "Velocidade de tração nula [m/s]", 28.0, "float", width=10,
            tooltip="Aproximadamente o passo geométrico vezes a rotação",
        )
        self.static_thrust.grid(row=1, column=0, sticky="ew")
        self.zero_thrust_speed.grid(row=1, column=1, sticky="ew")

        self.installed_efficiency = LabeledEntry(
            power, "Fator de instalação", 1.0, "float", width=10,
            tooltip="Perdas por bloqueio da fuselagem e esteira sobre a asa",
        )
        self.installed_efficiency.grid(row=2, column=0, sticky="ew")

        ttk.Label(power, text="Curva medida em bancada (CSV com colunas V, T):").grid(
            row=3, column=0, columnspan=2, sticky="w", **PADDING
        )
        self.thrust_curve = tk.StringVar(value="")
        ttk.Entry(power, textvariable=self.thrust_curve).grid(
            row=4, column=0, sticky="ew", **PADDING
        )
        ttk.Button(power, text="Procurar…", command=self._choose_curve).grid(
            row=4, column=1, sticky="w", **PADDING
        )
        ttk.Label(
            power,
            text="Com a tabela, a tração vem do ensaio; sem ela, do modelo quadrático "
                 "T(V) = T0·[1 − (V/V₀)²]. A tabela é sempre preferível — a tração "
                 "cai com a velocidade, e ignorar essa queda infla a carga calculada.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
        power.columnconfigure(0, weight=1)

        # --- missão ------------------------------------------------------ #
        field = ttk.LabelFrame(parent, text="Pista e atmosfera")
        field.pack(fill="x", padx=6, pady=6)

        self.runway = LabeledEntry(field, "Pista disponível [m]", 60.0, "float", width=10)
        self.safety_margin = LabeledEntry(
            field, "Margem descontada [m]", 0.0, "float", width=10
        )
        self.runway.grid(row=0, column=0, sticky="ew")
        self.safety_margin.grid(row=0, column=1, sticky="ew")

        self.altitude = LabeledEntry(field, "Altitude [m]", 600.0, "float", width=10)
        self.temp_offset = LabeledEntry(
            field, "Desvio de temperatura [°C]", 0.0, "float", width=10,
            tooltip="Dia quente reduz a densidade e alonga a corrida",
        )
        self.altitude.grid(row=1, column=0, sticky="ew")
        self.temp_offset.grid(row=1, column=1, sticky="ew")

        self.headwind = LabeledEntry(field, "Vento de proa [m/s]", 0.0, "float", width=10)
        self.obstacle = LabeledEntry(
            field, "Obstáculo a transpor [m]", 0.9, "float", width=10,
            tooltip="A aeronave precisa alcançar esta altura DENTRO da pista. "
                    "Zero exige apenas a rotação.",
        )
        self.headwind.grid(row=2, column=0, sticky="ew")
        self.obstacle.grid(row=3, column=0, sticky="ew")

        self.density_info = tk.StringVar(value="")
        ttk.Label(field, textvariable=self.density_info, foreground="#B8860B",
                  font=("", 8)).grid(row=2, column=1, sticky="w", padx=6)
        for entry in (self.altitude, self.temp_offset):
            entry.entry.bind("<KeyRelease>", lambda _e: self._update_density())
        field.columnconfigure(0, weight=1)
        field.columnconfigure(1, weight=1)

        # --- critérios ---------------------------------------------------- #
        rules = ttk.LabelFrame(parent, text="Critérios de aceitação")
        rules.pack(fill="x", padx=6, pady=6)

        self.rotation_margin = LabeledEntry(
            rules, "V_rotação / V_estol", 1.10, "float", width=10,
            tooltip="Rotacionar na velocidade de estol não é voo. Usual: 1,10–1,20",
        )
        self.climb_factor = LabeledEntry(
            rules, "V_subida / V_estol", 1.20, "float", width=10
        )
        self.rotation_margin.grid(row=0, column=0, sticky="ew")
        self.climb_factor.grid(row=0, column=1, sticky="ew")

        self.min_climb = LabeledEntry(
            rules, "Razão de subida mínima [m/s]", 1.0, "float", width=10
        )
        self.max_payload = LabeledEntry(
            rules, "Teto da busca [kg]", 25.0, "float", width=10
        )
        self.min_climb.grid(row=1, column=0, sticky="ew")
        self.max_payload.grid(row=1, column=1, sticky="ew")

        self.max_pitch = LabeledEntry(
            rules, "Atitude máxima na rotação [°]", 12.0, "float", width=10
        )
        self.pitch_rate = LabeledEntry(
            rules, "Taxa de rotação [°/s]", 8.0, "float", width=10
        )
        self.max_pitch.grid(row=2, column=0, sticky="ew")
        self.pitch_rate.grid(row=2, column=1, sticky="ew")

        ttk.Label(
            rules,
            text="A carga máxima é a maior massa que TRANSPÕE o obstáculo dentro da "
                 "pista e sobe acima da razão mínima. Rotacionar não basta: uma carga "
                 "que levanta o nariz nos últimos metros não sobe os 90 cm seguintes.",
            foreground="#666666", font=("", 8), wraplength=520, justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6)
        rules.columnconfigure(0, weight=1)
        rules.columnconfigure(1, weight=1)

    # ------------------------------------------------------------------ #
    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Tabela de carga útil."""
        frame = ttk.LabelFrame(parent, text="Carga útil máxima por perfil")
        frame.pack(fill="both", expand=True)

        columns = ("pos", "perfil", "carga", "dist", "margem", "vestol", "subida", "limite")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=9)
        for column, text, width in (
            ("pos", "#", 34), ("perfil", "Perfil", 150),
            ("carga", "Carga [kg]", 80), ("dist", "Dist. [m]", 75),
            ("margem", "Margem [m]", 80), ("vestol", "V_estol", 70),
            ("subida", "RC [m/s]", 70), ("limite", "Limitado por", 100),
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
        aircraft = config.performance.aircraft
        propulsion = config.performance.propulsion
        mission = config.performance.mission

        self.wing_area.set(aircraft.wing_area_m2)
        self.span.set(aircraft.wing_span_m)
        self.empty_mass.set(aircraft.empty_mass_kg)
        self.cd0_extra.set(aircraft.cd0_extra)
        self.oswald.set(aircraft.oswald_efficiency)
        self.cl3d.set(aircraft.cl_3d_factor)
        self.ground_alpha.set(aircraft.ground_alpha_deg)
        self.friction.set(aircraft.rolling_friction)
        self.wing_height.set(aircraft.wing_height_m)
        self.ground_effect.set(aircraft.ground_effect)

        self.static_thrust.set(propulsion.static_thrust_n)
        self.zero_thrust_speed.set(propulsion.zero_thrust_speed_ms)
        self.installed_efficiency.set(propulsion.installed_efficiency)
        self.thrust_curve.set(propulsion.thrust_curve_csv)

        self.runway.set(mission.runway_length_m)
        self.safety_margin.set(mission.safety_margin_m)
        self.altitude.set(mission.altitude_m)
        self.temp_offset.set(mission.temperature_offset_c)
        self.headwind.set(mission.headwind_ms)
        self.obstacle.set(mission.obstacle_height_m)
        self.max_pitch.set(aircraft.max_pitch_deg)
        self.pitch_rate.set(aircraft.pitch_rate_deg_s)
        self.rotation_margin.set(mission.rotation_margin)
        self.climb_factor.set(mission.climb_speed_factor)
        self.min_climb.set(mission.min_climb_rate_ms)
        self.max_payload.set(mission.max_payload_kg)

        self._update_aspect_ratio()
        self._update_density()

    def apply_to_config(self, config: AppConfig) -> None:
        """Transfere os campos da aba para a configuração."""
        self.apply_common_to_config(config)
        aircraft = config.performance.aircraft
        propulsion = config.performance.propulsion
        mission = config.performance.mission

        aircraft.wing_area_m2 = self.wing_area.get(aircraft.wing_area_m2)
        aircraft.wing_span_m = self.span.get(aircraft.wing_span_m)
        aircraft.empty_mass_kg = self.empty_mass.get(aircraft.empty_mass_kg)
        aircraft.cd0_extra = self.cd0_extra.get(aircraft.cd0_extra)
        aircraft.oswald_efficiency = self.oswald.get(aircraft.oswald_efficiency)
        aircraft.cl_3d_factor = self.cl3d.get(aircraft.cl_3d_factor)
        aircraft.ground_alpha_deg = self.ground_alpha.get(aircraft.ground_alpha_deg)
        aircraft.rolling_friction = self.friction.get(aircraft.rolling_friction)
        aircraft.wing_height_m = self.wing_height.get(aircraft.wing_height_m)
        aircraft.ground_effect = bool(self.ground_effect.get())

        propulsion.static_thrust_n = self.static_thrust.get(propulsion.static_thrust_n)
        propulsion.zero_thrust_speed_ms = self.zero_thrust_speed.get(
            propulsion.zero_thrust_speed_ms
        )
        propulsion.installed_efficiency = self.installed_efficiency.get(
            propulsion.installed_efficiency
        )
        propulsion.thrust_curve_csv = self.thrust_curve.get().strip()

        mission.runway_length_m = self.runway.get(mission.runway_length_m)
        mission.safety_margin_m = self.safety_margin.get(mission.safety_margin_m)
        mission.altitude_m = self.altitude.get(mission.altitude_m)
        mission.temperature_offset_c = self.temp_offset.get(mission.temperature_offset_c)
        mission.headwind_ms = self.headwind.get(mission.headwind_ms)
        mission.obstacle_height_m = max(0.0, self.obstacle.get(mission.obstacle_height_m))
        aircraft.max_pitch_deg = self.max_pitch.get(aircraft.max_pitch_deg)
        aircraft.pitch_rate_deg_s = self.pitch_rate.get(aircraft.pitch_rate_deg_s)
        mission.rotation_margin = self.rotation_margin.get(mission.rotation_margin)
        mission.climb_speed_factor = self.climb_factor.get(mission.climb_speed_factor)
        mission.min_climb_rate_ms = self.min_climb.get(mission.min_climb_rate_ms)
        mission.max_payload_kg = self.max_payload.get(mission.max_payload_kg)

    # ------------------------------------------------------------------ #
    def execute(self, context: RunContext) -> MissionPipelineResult:
        """Executa o pipeline de desempenho de missão."""
        return run_mission(
            context,
            input_folder=self.folder_var.get() or None,
            profile_filter=self.profile_filter(),
            generate_plots=bool(self.generate_plots.get()),
            generate_report=bool(self.generate_report.get()),
        )

    def on_success(self, result: MissionPipelineResult) -> None:
        """Popula a tabela de carga útil."""
        self.tree.delete(*self.tree.get_children())
        for position, item in enumerate(result.results, start=1):
            distance = item.takeoff.distance_m if item.takeoff else float("nan")
            climb = item.climb.climb_rate_ms if item.climb else float("nan")
            self.tree.insert(
                "", "end",
                values=(
                    position,
                    item.profile,
                    _fmt(item.payload_kg, 2),
                    _fmt(distance, 1),
                    _fmt(item.margin_m, 1),
                    _fmt(item.stall_speed_ms, 1),
                    _fmt(climb, 2),
                    item.limiting,
                ),
            )

    # ------------------------------------------------------------------ #
    def _choose_curve(self) -> None:
        """Seleciona o CSV de bancada."""
        chosen = filedialog.askopenfilename(
            title="Curva de tração medida",
            filetypes=[("CSV", "*.csv"), ("Texto", "*.txt"), ("Todos", "*.*")],
        )
        if chosen:
            self.thrust_curve.set(chosen)

    def _update_aspect_ratio(self) -> None:
        """Mostra o alongamento resultante da área e da envergadura."""
        area = self.wing_area.get(0.0) or 0.0
        span = self.span.get(0.0) or 0.0
        if area <= 0 or span <= 0:
            self.aspect_info.set("")
            return
        self.aspect_info.set(f"→ alongamento AR = {span ** 2 / area:.2f}")

    def _update_density(self) -> None:
        """Mostra a densidade do ar resultante da altitude e do desvio térmico."""
        from performance.atmosphere import air_density

        try:
            density = air_density(
                self.altitude.get(0.0) or 0.0, self.temp_offset.get(0.0) or 0.0
            )
        except ValueError:
            self.density_info.set("altitude fora da faixa")
            return
        loss = (1.0 - density / 1.225) * 100.0
        self.density_info.set(f"→ ρ = {density:.4f} kg/m³  ({loss:+.1f}% vs. ISA)")


def _fmt(value: Any, digits: int = 2) -> str:
    """Formata um número para a tabela."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/d"
    return "n/d" if not math.isfinite(number) else f"{number:.{digits}f}"

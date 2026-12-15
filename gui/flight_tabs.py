"""Desempenho em voo, V-n, peso e balanceamento, dinâmica e controle (GUI).

:class:`FlightTab` roda a análise (Aeronave (3D) › Desempenho › Desempenho em voo) e é dona dos
campos; os formulários de peso e balanceamento e de controle são montados
nas páginas da Aeronave (3D), como a estrutura e a decolagem.
"""

from __future__ import annotations

import copy
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, List, Optional

from core.config import AppConfig
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext


def _f(text, default=0.0) -> float:
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return default


class FlightTab(BaseTab):
    """Desempenho em voo, diagrama V-n e as análises de voo que dependem dele."""

    def __init__(self, master: tk.Misc, app: Any, wb_parent: Optional[tk.Misc] = None,
                 ctrl_parent: Optional[tk.Misc] = None, vn_parent: Optional[tk.Misc] = None) -> None:
        self.wb_parent = wb_parent
        self.ctrl_parent = ctrl_parent
        self.vn_parent = vn_parent
        self._items: List[dict] = []
        super().__init__(master, app, "Desempenho em voo", "profiles_aircraft")

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        from gui.aircraft_info import AircraftInfoBox

        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        ttk.Label(parent, text=(
            "Usa a aeronave da Geometria, a polar 3D da última análise completa (roda uma se não houver da "
            "mesma geometria), a propulsão e a missão (altitude, vento) de Missão › Decolagem e a planilha de "
            "massas de Cargas › Peso e balanceamento. Calcula também o diagrama V-n, a estabilidade dinâmica e a "
            "autoridade de controle, que aparecem nas áreas Cargas, Estabilidade e Controle. Os parâmetros do V-n "
            "(fatores de carga, VD/VC, rajadas) ficam em Cargas › Diagrama V-n."),
            foreground="#666666", wraplength=470, justify="left").pack(anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Condição")
        box.pack(fill="x", padx=6, pady=6)
        self.cruise = LabeledEntry(box, "V de cruzeiro [m/s] (0 = máx. L/D)", 0.0, "float")
        self.payload = LabeledEntry(box, "Carga útil [kg] (0 = máxima calculada)", 0.0, "float")
        self.cruise.grid(row=0, column=0, sticky="ew")
        self.payload.grid(row=0, column=1, sticky="ew")
        vn = ttk.LabelFrame(self.vn_parent or parent, text="Parâmetros do diagrama V-n")
        vn.pack(fill="x", padx=6, pady=6)
        self.n_max = LabeledEntry(vn, "n máximo", 2.5, "float")
        self.n_min = LabeledEntry(vn, "n mínimo", -1.0, "float")
        self.vd_factor = LabeledEntry(vn, "VD / VC", 1.25, "float")
        self.cl_min = LabeledEntry(vn, "CL mínimo (0 = −0,6 CLmax)", 0.0, "float")
        self.gust_vc = LabeledEntry(vn, "Rajada em VC [m/s]", 15.24, "float",
                                    tooltip="FAR 23: 15,24 m/s (50 ft/s). Para aeromodelo, avalie valores menores.")
        self.gust_vd = LabeledEntry(vn, "Rajada em VD [m/s]", 7.62, "float")
        for i, w in enumerate((self.n_max, self.n_min, self.vd_factor, self.cl_min, self.gust_vc, self.gust_vd)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")
        other = ttk.LabelFrame(parent, text="Teto e pouso")
        other.pack(fill="x", padx=6, pady=6)
        self.ceiling_max = LabeledEntry(other, "Altitude máxima da busca [m]", 4000.0, "float")
        self.service = LabeledEntry(other, "RC do teto de serviço [m/s]", 0.5, "float")
        self.friction = LabeledEntry(other, "Atrito no pouso", 0.08, "float",
                                     tooltip="Sem freio ≈ 0,05 a 0,1; com freio ≈ 0,3 a 0,5.")
        self.approach = LabeledEntry(other, "V aproximação / Vs", 1.3, "float")
        self.touchdown = LabeledEntry(other, "V toque / Vs", 1.15, "float")
        self.obstacle = LabeledEntry(other, "Obstáculo no pouso [m]", 0.0, "float")
        for i, w in enumerate((self.ceiling_max, self.service, self.friction, self.approach, self.touchdown,
                               self.obstacle)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")
        self._build_wb(self.wb_parent or parent)
        self._build_ctrl(self.ctrl_parent or parent)

    def _build_wb(self, parent) -> None:
        box = ttk.LabelFrame(parent, text="Planilha de massas")
        box.pack(fill="x", padx=6, pady=6)
        cols = ("item", "massa [kg]", "x [m]", "z [m]", "carga útil")
        self.items_tree = ttk.Treeview(box, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (180, 90, 80, 80, 80)):
            self.items_tree.heading(c, text=c)
            self.items_tree.column(c, width=w, anchor="w" if c == "item" else "e")
        self.items_tree.grid(row=0, column=0, columnspan=6, sticky="ew", **PADDING)
        self.items_tree.bind("<<TreeviewSelect>>", self._on_item)
        self.it_name, self.it_mass, self.it_x, self.it_z = (tk.StringVar(), tk.StringVar(), tk.StringVar(),
                                                             tk.StringVar())
        self.it_pay = tk.BooleanVar(value=False)
        for k, (lab, var, w) in enumerate((("item", self.it_name, 18), ("massa", self.it_mass, 7),
                                           ("x", self.it_x, 7), ("z", self.it_z, 7))):
            ttk.Label(box, text=lab).grid(row=1, column=k, sticky="w", padx=4)
            ttk.Entry(box, textvariable=var, width=w).grid(row=2, column=k, sticky="w", padx=4)
        ttk.Checkbutton(box, text="carga útil", variable=self.it_pay).grid(row=2, column=4, sticky="w")
        bar = ttk.Frame(box)
        bar.grid(row=3, column=0, columnspan=6, sticky="w", pady=4)
        ttk.Button(bar, text="+ adicionar", command=self._add_item).pack(side="left", padx=2)
        ttk.Button(bar, text="Atualizar", command=self._update_item).pack(side="left", padx=2)
        ttk.Button(bar, text="− remover", command=self._remove_item).pack(side="left", padx=2)
        ttk.Button(bar, text="Começar pela aeronave", command=self._seed_items).pack(side="left", padx=8)
        ttk.Label(box, text=("x e z nos eixos da aeronave (x para trás a partir do BA da raiz). Vazia: massa vazia "
                             "no CG da Geometria e carga útil no ponto abaixo."), foreground="#666666",
                  font=("", 8), wraplength=520, justify="left").grid(row=4, column=0, columnspan=6, sticky="w")
        more = ttk.LabelFrame(parent, text="Carga útil, margem e inércias")
        more.pack(fill="x", padx=6, pady=6)
        self.pay_x = LabeledEntry(more, "x da carga útil [m] (0 = CG)", 0.0, "float")
        self.pay_z = LabeledEntry(more, "z da carga útil [m]", 0.0, "float")
        self.min_sm = LabeledEntry(more, "Margem estática mínima [%]", 5.0, "float")
        self.fus_len = LabeledEntry(more, "Comprimento total [m] (0 = estimado)", 0.0, "float")
        self.inertia = LabeledEntry(more, "Ixx, Iyy, Izz [kg·m²] (0 = estimar)", "0, 0, 0", "str",
                                    tooltip="Medidas por pêndulo bifilar substituem a estimativa.")
        self.radii = LabeledEntry(more, "Raios de giração Rx, Ry, Rz", "0.25, 0.38, 0.39", "str")
        for i, w in enumerate((self.pay_x, self.pay_z, self.min_sm, self.fus_len, self.inertia, self.radii)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")

    def _build_ctrl(self, parent) -> None:
        box = ttk.LabelFrame(parent, text="Rotação na decolagem e metas")
        box.pack(fill="x", padx=6, pady=6)
        self.gear_x = LabeledEntry(box, "x do trem principal [m] (0 = CG + 0,15 CMA)", 0.0, "float")
        self.thrust_z = LabeledEntry(box, "z da linha de tração [m]", 0.0, "float")
        self.rot_acc = LabeledEntry(box, "Aceleração de rotação mínima [°/s²]", 10.0, "float",
                                    tooltip="Sadraey sugere 7 a 15 °/s² para aviões pequenos.")
        self.roll_t30 = LabeledEntry(box, "Tempo máximo para 30° de inclinação [s]", 1.3, "float")
        for i, w in enumerate((self.gear_x, self.thrust_z, self.rot_acc, self.roll_t30)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")
        ttk.Label(box, text=("Os comandos (profundor, aileron, leme) são reconhecidos pelo efeito de cada um na "
                             "Geometria; o vento de través vem de Missão › Decolagem."), foreground="#666666",
                  font=("", 8), wraplength=520, justify="left").grid(row=2, column=0, columnspan=2, sticky="w")

    # -- planilha ---------------------------------------------------------- #
    def _refresh_items(self) -> None:
        self.items_tree.delete(*self.items_tree.get_children())
        for it in self._items:
            self.items_tree.insert("", "end", values=(it["name"], f"{it['mass_kg']:.3f}", f"{it['x_m']:.4f}",
                                                      f"{it['z_m']:.4f}", "sim" if it["payload"] else "não"))

    def _form_item(self) -> dict:
        return {"name": self.it_name.get().strip() or "item", "mass_kg": _f(self.it_mass.get()),
                "x_m": _f(self.it_x.get()), "z_m": _f(self.it_z.get()), "payload": bool(self.it_pay.get())}

    def _on_item(self, _e=None) -> None:
        sel = self.items_tree.selection()
        if not sel:
            return
        it = self._items[self.items_tree.index(sel[0])]
        self.it_name.set(it["name"])
        self.it_mass.set(f"{it['mass_kg']:g}")
        self.it_x.set(f"{it['x_m']:g}")
        self.it_z.set(f"{it['z_m']:g}")
        self.it_pay.set(it["payload"])

    def _add_item(self) -> None:
        self._items.append(self._form_item())
        self._refresh_items()

    def _update_item(self) -> None:
        sel = self.items_tree.selection()
        if sel:
            self._items[self.items_tree.index(sel[0])] = self._form_item()
            self._refresh_items()

    def _remove_item(self) -> None:
        sel = self.items_tree.selection()
        if sel:
            del self._items[self.items_tree.index(sel[0])]
            self._refresh_items()

    def _seed_items(self) -> None:
        tab = getattr(self.app, "aircraft_tab", None)
        if tab is None:
            return
        p = tab.aircraft
        self._items = [{"name": "estrutura e sistemas (massa vazia)", "mass_kg": float(p.empty_mass_kg),
                        "x_m": float(p.cg_x), "z_m": float(p.cg_z), "payload": False}]
        self._refresh_items()
        messagebox.showinfo("Planilha", "Planilha iniciada com a massa vazia no CG da Geometria. Separe os "
                                        "componentes (motor, bateria, receptor, servos...) para o passeio real.",
                            parent=self)

    # ------------------------------------------------------------------ #
    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        f = config.performance.flight
        f.cruise_speed_ms = self.cruise.get(f.cruise_speed_ms)
        f.payload_kg = self.payload.get(f.payload_kg)
        f.n_max, f.n_min = self.n_max.get(f.n_max), self.n_min.get(f.n_min)
        f.vd_factor, f.cl_min = self.vd_factor.get(f.vd_factor), self.cl_min.get(f.cl_min)
        f.gust_vc_ms, f.gust_vd_ms = self.gust_vc.get(f.gust_vc_ms), self.gust_vd.get(f.gust_vd_ms)
        f.ceiling_max_m, f.service_climb_ms = self.ceiling_max.get(f.ceiling_max_m), self.service.get(f.service_climb_ms)
        f.landing_friction = self.friction.get(f.landing_friction)
        f.approach_factor, f.touchdown_factor = self.approach.get(f.approach_factor), self.touchdown.get(f.touchdown_factor)
        f.landing_obstacle_m = self.obstacle.get(f.landing_obstacle_m)
        f.items = [dict(it) for it in self._items]
        f.payload_x_m, f.payload_z_m = self.pay_x.get(f.payload_x_m), self.pay_z.get(f.payload_z_m)
        f.min_static_margin = self.min_sm.get(100 * f.min_static_margin) / 100.0
        f.fuselage_length_m = self.fus_len.get(f.fuselage_length_m)
        f.inertia_kgm2 = [_f(v) for v in str(self.inertia.get("0,0,0")).replace(";", ",").split(",")][:3]
        f.gyration_radii = [_f(v, 0.3) for v in str(self.radii.get("0.25,0.38,0.39")).replace(";", ",").split(",")][:3]
        f.main_gear_x_m, f.thrust_line_z_m = self.gear_x.get(f.main_gear_x_m), self.thrust_z.get(f.thrust_line_z_m)
        f.rotation_accel_deg_s2, f.roll_time_30_s = self.rot_acc.get(f.rotation_accel_deg_s2), self.roll_t30.get(f.roll_time_30_s)
        tab = getattr(self.app, "aircraft_tab", None)
        if tab is not None:
            # Lido aqui, na thread da interface: ``execute`` roda em outra thread.
            plane = copy.deepcopy(tab.aircraft)
            plane.cg_x = tab.cg_x.get(plane.cg_x)
            plane.empty_mass_kg = tab.empty_mass.get(plane.empty_mass_kg)
            self._params = dict(plane=plane, folder=self.folder_var.get() or tab.folder_var.get() or None,
                                base=tab.last_result, report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        f = config.performance.flight
        for w, v in ((self.cruise, f.cruise_speed_ms), (self.payload, f.payload_kg), (self.n_max, f.n_max),
                     (self.n_min, f.n_min), (self.vd_factor, f.vd_factor), (self.cl_min, f.cl_min),
                     (self.gust_vc, f.gust_vc_ms), (self.gust_vd, f.gust_vd_ms), (self.ceiling_max, f.ceiling_max_m),
                     (self.service, f.service_climb_ms), (self.friction, f.landing_friction),
                     (self.approach, f.approach_factor), (self.touchdown, f.touchdown_factor),
                     (self.obstacle, f.landing_obstacle_m), (self.pay_x, f.payload_x_m), (self.pay_z, f.payload_z_m),
                     (self.min_sm, 100 * f.min_static_margin), (self.fus_len, f.fuselage_length_m),
                     (self.gear_x, f.main_gear_x_m), (self.thrust_z, f.thrust_line_z_m),
                     (self.rot_acc, f.rotation_accel_deg_s2), (self.roll_t30, f.roll_time_30_s)):
            w.set(v)
        self.inertia.set(", ".join(f"{v:g}" for v in f.inertia_kgm2))
        self.radii.set(", ".join(f"{v:g}" for v in f.gyration_radii))
        self._items = [
            {"name": str(it.get("name", "item") if isinstance(it, dict) else it.name),
             "mass_kg": float(it.get("mass_kg", 0) if isinstance(it, dict) else it.mass_kg),
             "x_m": float(it.get("x_m", 0) if isinstance(it, dict) else it.x_m),
             "z_m": float(it.get("z_m", 0) if isinstance(it, dict) else it.z_m),
             "payload": bool(it.get("payload", False) if isinstance(it, dict) else it.payload)}
            for it in f.items]
        self._refresh_items()

    def execute(self, context: RunContext):
        from pipelines.flight import run_flight

        p = self._params
        return run_flight(context, p["plane"], p["folder"], base=p["base"], generate_report=p["report"])

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=11)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=250)
        self.tree.column("v", width=180, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        bar = ttk.Frame(parent)
        bar.grid(row=1, column=0, sticky="w", pady=4)
        self.view_button = ttk.Button(bar, text="Ver gráficos…", state="disabled", command=self._view)
        # Os gráficos aparecem na página Gráficos da própria aba; o botão fica
        # fora da tela (o atalho continua existindo para quem o chama).
        self.latex_button = ttk.Button(bar, text="Abrir pasta LaTeX", state="disabled", command=self._open_latex)
        self.latex_button.pack(side="left", padx=6)

    def on_success(self, result) -> None:
        self.tree.delete(*self.tree.get_children())
        perf = result.performance
        if perf is not None:
            for k, v in perf.summary().items():
                self.tree.insert("", "end", values=(k, f"{v:.4g}" if isinstance(v, float) else v))
        for w in result.warnings:
            self.tree.insert("", "end", values=("atenção", w[:90]))
        for item, why in result.failures:
            self.tree.insert("", "end", values=(f"falha: {item}", why[:90]))
        self.view_button.state(["!disabled"])
        self.latex_button.state(["!disabled"])
        # A análise completa usada fica disponível para as outras abas.
        tab = getattr(self.app, "aircraft_tab", None)
        if tab is not None and result.base is not None and tab.last_result is not result.base:
            tab.last_result = result.base

    def _view(self) -> None:
        from gui.aircraft3d_tabs import ImageViewer

        if self.last_result is not None:
            ImageViewer(self, "Desempenho em voo e V-n", flight_figures(self.last_result, "desempenho"))

    def _open_latex(self) -> None:
        import webbrowser

        tex = (self._outputs.get("latex") or [None])[0]
        if tex:
            webbrowser.open(Path(tex).parent.resolve().as_uri())


FIGURE_GROUPS = {
    "desempenho": ("desempenho_empuxo_potencia", "desempenho_subida_teto_curva", "diagrama_vn"),
    "vn": ("diagrama_vn",),
    "peso": ("peso_balanceamento",),
    "dinamica": ("dinamica_modos",),
    "controle": ("controle_rotacao_trimagem",),
}


def flight_figures(result, group: str) -> List[Path]:
    folder = getattr(result, "figure_dir", None)
    if folder is None:
        return []
    return [Path(folder) / f"{n}.png" for n in FIGURE_GROUPS[group] if (Path(folder) / f"{n}.png").is_file()]


def wb_rows(result) -> List[tuple]:
    wb = getattr(result, "weight_balance", None)
    if wb is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in wb.summary().items()]
    rows += [(f"  {c.name}", f"{c.mass_kg:.2f} kg, CG {c.cg_x:.4f} m, ME {100 * c.static_margin:.1f} %")
             for c in wb.cases]
    return rows + [("atenção", w) for w in wb.warnings]


def dyn_rows(result) -> List[tuple]:
    d = getattr(result, "dynamics", None)
    if d is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in d.summary().items()]
    rows += [(f"  {m.name}: {m.criterion}", m.to_row()["atende"]) for m in d.modes if m.criterion]
    rows += [(k, f"{v:+.4f}") for k, v in list(d.longitudinal.items()) + list(d.lateral.items())]
    return rows + [("atenção", w) for w in d.warnings]


def ctrl_rows(result) -> List[tuple]:
    c = getattr(result, "control", None)
    if c is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in c.summary().items()]
    return rows + [("atenção", w) for w in c.warnings]

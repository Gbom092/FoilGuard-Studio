"""Aba 7 — Pré-dimensionamento rápido (calculadoras do FoilGuard).

Uma tela única para enquadrar o avião em minutos a partir dos perfis
ranqueados na aba 1: varredura de asa por missão, asa 3D, decolagem, curva de
potência e autonomia, ponto neutro, cauda e longarina. Os módulos 4 e 5 fazem
as versões completas destes cálculos.
"""

from __future__ import annotations

import json
import math
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core.logging_setup import get_logger
from design import quick
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
from iolayer.report import ReportBuilder
from performance.atmosphere import air_density
from plots.style import PALETTE
from xfoil.geometry import Airfoil

logger = get_logger(__name__)

#: Arquivo onde a aba guarda os campos entre sessões.
STATE_FILE = Path("outputs") / "predimensionamento.json"

MISSION_LABELS = {
    "Carga paga (máx. L/D)": quick.MISSION_PAYLOAD,
    "Velocidade (mín. arrasto)": quick.MISSION_SPEED,
    "STOL (mín. V estol)": quick.MISSION_STOL,
}

VERDICTS = {
    "seguro": "SEGURO: margem confortável sobre o critério físico.",
    "margem_baixa": "ALERTA: margem baixa; cuidado em pousos e rotações bruscas.",
    "cauda_fraca": "PERIGO: o perfil da cauda estola antes de trimar o CLmax da asa.",
}


class DesignTab(ttk.Frame):
    """Calculadoras de pré-projeto."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        self.app = app
        self.sizing: Optional[quick.WingSizing] = None
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        ttk.Label(self, text="Pré-dimensionamento rápido", font=("", 12, "bold")).grid(
            row=0, column=0, sticky="w", padx=8, pady=(8, 2)
        )
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        left = ScrollableFrame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=2)
        paned.add(right, weight=3)
        p = left.inner

        # -- Perfil -------------------------------------------------------- #
        box = ttk.LabelFrame(p, text="Perfil de referência")
        box.pack(fill="x", padx=6, pady=6)
        self.profile_var = tk.StringVar()
        self.profile_combo = ttk.Combobox(box, textvariable=self.profile_var, state="readonly")
        self.profile_combo.pack(fill="x", **PADDING)
        self.profile_combo.bind("<<ComboboxSelected>>", lambda _e: self._fill_profile())
        ttk.Button(box, text="Importar perfis da Seleção (Perfil 2D)", command=self.import_selection).pack(fill="x", **PADDING)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.cl_max = LabeledEntry(g, "CLmax", 1.6, width=8)
        self.cd = LabeledEntry(g, "CD de operação", 0.020, width=8)
        self.cm = LabeledEntry(g, "CM¼", -0.10, width=8)
        for i, w in enumerate((self.cl_max, self.cd, self.cm)):
            w.grid(row=i, column=0, sticky="w")
        atm = ttk.Frame(box)
        atm.pack(fill="x")
        self.altitude = LabeledEntry(atm, "Altitude [m]", 600.0, width=8)
        self.delta_t = LabeledEntry(atm, "ΔT ISA [°C]", 10.0, width=8,
                                    tooltip="Dia quente: +10 a +15 °C sobre a ISA.")
        self.altitude.grid(row=0, column=0, sticky="w")
        self.delta_t.grid(row=0, column=1, sticky="w")
        self.rho_label = tk.StringVar()
        ttk.Label(box, textvariable=self.rho_label, foreground="#333333").pack(anchor="w", padx=6)
        for w in (self.altitude, self.delta_t):
            w.variable.trace_add("write", lambda *_: self._update_rho())

        # -- Asa ----------------------------------------------------------- #
        box = ttk.LabelFrame(p, text="1 · Dimensionamento da asa (varredura)")
        box.pack(fill="x", padx=6, pady=6)
        self.mission_var = tk.StringVar(value=list(MISSION_LABELS)[0])
        ttk.Combobox(box, textvariable=self.mission_var, values=list(MISSION_LABELS),
                     state="readonly").pack(fill="x", **PADDING)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.speed = LabeledEntry(g, "V projeto [m/s]", 14.0, width=8)
        self.empty_mass = LabeledEntry(g, "Massa sem asa [kg]", 6.0, width=8)
        self.area_density = LabeledEntry(g, "Asa [kg/m²]", 0.8, width=8)
        self.c_min = LabeledEntry(g, "Corda mín [m]", 0.25, width=8)
        self.c_max = LabeledEntry(g, "Corda máx [m]", 0.50, width=8)
        self.b_min = LabeledEntry(g, "Envergadura mín [m]", 1.5, width=8)
        self.b_max = LabeledEntry(g, "Envergadura máx [m]", 2.6, width=8)
        self.cl_margin = LabeledEntry(g, "Margem sobre CLmax", 1.2, width=8)
        for i, w in enumerate((self.speed, self.empty_mass, self.area_density, self.c_min,
                               self.c_max, self.b_min, self.b_max, self.cl_margin)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Button(row, text="Dimensionar este perfil", command=self.size_one).pack(side="left", expand=True, fill="x", padx=2, pady=3)
        ttk.Button(row, text="Ranquear todos os importados", command=self.size_all).pack(side="left", expand=True, fill="x", padx=2, pady=3)

        # -- Asa 3D -------------------------------------------------------- #
        box = ttk.LabelFrame(p, text="2 · Asa trapezoidal 3D")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.w3_cl = LabeledEntry(g, "CL de operação", 1.0, width=8)
        self.w3_b = LabeledEntry(g, "Envergadura [m]", 2.0, width=8)
        self.w3_cr = LabeledEntry(g, "Corda raiz [m]", 0.40, width=8)
        self.w3_ct = LabeledEntry(g, "Corda ponta [m]", 0.25, width=8)
        for i, w in enumerate((self.w3_cl, self.w3_b, self.w3_cr, self.w3_ct)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        ttk.Button(box, text="Calcular asa 3D", command=self.calc_wing3d).pack(fill="x", **PADDING)

        # -- Decolagem ----------------------------------------------------- #
        box = ttk.LabelFrame(p, text="3 · Orçamento de arrasto na decolagem")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.to_mass = LabeledEntry(g, "Massa total [kg]", 12.0, width=8)
        self.to_v = LabeledEntry(g, "V decolagem [m/s]", 12.0, width=8)
        self.to_run = LabeledEntry(g, "Pista [m]", 50.0, width=8)
        self.to_power = LabeledEntry(g, "Potência [W]", 700.0, width=8)
        self.to_prop = LabeledEntry(g, "Hélice [pol]", 15.0, width=8)
        for i, w in enumerate((self.to_mass, self.to_v, self.to_run, self.to_power, self.to_prop)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        ttk.Button(box, text="Calcular orçamento", command=self.calc_takeoff).pack(fill="x", **PADDING)

        # -- Potência e autonomia ----------------------------------------- #
        box = ttk.LabelFrame(p, text="4 · Curva de potência e autonomia")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.pc_mass = LabeledEntry(g, "Massa [kg]", 12.0, width=8)
        self.pc_area = LabeledEntry(g, "Área asa [m²]", 0.9, width=8)
        self.pc_span = LabeledEntry(g, "Envergadura [m]", 2.4, width=8)
        self.pc_parasite = LabeledEntry(g, "Σ CD·S parasita [m²]", 0.012, width=8,
                                        tooltip="Fuselagem, trem, empenagem: some Cd·área frontal de cada item.")
        self.pc_mah = LabeledEntry(g, "Bateria [mAh]", 5000, width=8)
        self.pc_cells = LabeledEntry(g, "Células LiPo", 4, "int", width=8)
        for i, w in enumerate((self.pc_mass, self.pc_area, self.pc_span, self.pc_parasite,
                               self.pc_mah, self.pc_cells)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Button(row, text="Usar asa dimensionada", command=self.use_sizing).pack(side="left", expand=True, fill="x", padx=2, pady=3)
        ttk.Button(row, text="Calcular curva", command=self.calc_power).pack(side="left", expand=True, fill="x", padx=2, pady=3)

        # -- Estabilidade -------------------------------------------------- #
        box = ttk.LabelFrame(p, text="5 · Ponto neutro, CG e empenagem")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.st_mac = LabeledEntry(g, "Corda média [m]", 0.38, width=8)
        self.st_sw = LabeledEntry(g, "Área asa [m²]", 0.9, width=8)
        self.st_bw = LabeledEntry(g, "Envergadura [m]", 2.4, width=8)
        self.st_sh = LabeledEntry(g, "Área EH [m²]", 0.16, width=8)
        self.st_bh = LabeledEntry(g, "Envergadura EH [m]", 0.8, width=8)
        self.st_lt = LabeledEntry(g, "Braço da cauda [m]", 0.85, width=8)
        self.st_sm = LabeledEntry(g, "Margem estática [%]", 10.0, width=8)
        self.st_clt = LabeledEntry(g, "CLmax perfil EH", 0.9, width=8,
                                   tooltip="NACA 0009 ≈ 0,9; 0012 ≈ 1,2; placa plana ≈ 0,6.")
        for i, w in enumerate((self.st_mac, self.st_sw, self.st_bw, self.st_sh, self.st_bh,
                               self.st_lt, self.st_sm, self.st_clt)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        ttk.Button(box, text="Calcular estabilidade e cauda", command=self.calc_stability).pack(fill="x", **PADDING)

        # -- Longarina ----------------------------------------------------- #
        box = ttk.LabelFrame(p, text="6 · Longarina (flexão na raiz)")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.sp_mass = LabeledEntry(g, "Massa [kg]", 12.0, width=8)
        self.sp_span = LabeledEntry(g, "Envergadura [m]", 2.4, width=8)
        self.sp_diam = LabeledEntry(g, "Diâmetro [mm]", 16.0, width=8)
        self.sp_wall = LabeledEntry(g, "Parede [mm]", 1.0, width=8)
        self.sp_n = LabeledEntry(g, "Fator de carga n", 3.0, width=8)
        for i, w in enumerate((self.sp_mass, self.sp_span, self.sp_diam, self.sp_wall, self.sp_n)):
            w.grid(row=i // 2, column=i % 2, sticky="w")
        self.sp_mat = tk.StringVar(value=list(quick.SPAR_MATERIALS)[0])
        ttk.Combobox(box, textvariable=self.sp_mat, values=list(quick.SPAR_MATERIALS),
                     state="readonly").pack(fill="x", **PADDING)
        ttk.Button(box, text="Verificar longarina", command=self.calc_spar).pack(fill="x", **PADDING)

        # -- Saídas -------------------------------------------------------- #
        box = ttk.LabelFrame(p, text="Saídas")
        box.pack(fill="x", padx=6, pady=6)
        ttk.Button(box, text="Enviar para Aeronave (3D) › Geometria",
                   command=self.send_to_aircraft).pack(fill="x", **PADDING)
        ttk.Button(box, text="Exportar relatório HTML…", command=self.export_report).pack(fill="x", **PADDING)
        ttk.Button(box, text="Limpar resultados", command=self.clear_results).pack(fill="x", **PADDING)

        # -- Resultados ---------------------------------------------------- #
        right.rowconfigure(1, weight=1)
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)
        cols = ("perfil", "b", "c", "AR", "massa", "CLreq", "L/D", "Vestol", "arrasto")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=7)
        heads = {"perfil": "Perfil", "b": "b [m]", "c": "c [m]", "AR": "AR", "massa": "m [kg]",
                 "CLreq": "CL req", "L/D": "L/D", "Vestol": "Vs [m/s]", "arrasto": "D [N]"}
        for c in cols:
            self.tree.heading(c, text=heads[c])
            self.tree.column(c, width=140 if c == "perfil" else 64, anchor="center")
        self.tree.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        self.tree.bind("<<TreeviewSelect>>", self._tree_select)
        self.text = tk.Text(right, height=12, wrap="word", font=("Consolas", 9))
        self.text.grid(row=1, column=0, sticky="nsew")
        self.fig = Figure(figsize=(6, 3.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew", pady=(4, 0))
        self._profiles: Dict[str, Dict[str, float]] = {}
        self._rows: Dict[str, quick.WingSizing] = {}
        self._sections: List[Tuple[str, List[str]]] = []
        self._last_cg: Optional[float] = None
        self._figure_used = False
        self._update_rho()
        self._load_state()

    # ------------------------------------------------------------------ #
    def _write(self, title: str, lines: List[str]) -> None:
        self.text.insert("end", f"\n■ {title}\n" + "\n".join(f"   {l}" for l in lines) + "\n")
        self.text.see("end")
        self._sections.append((title, list(lines)))
        self._save_state()

    # -- atmosfera ------------------------------------------------------ #
    def _rho(self) -> float:
        alt = self._num(self.altitude, "altitude")
        dt = self._num(self.delta_t, "ΔT")
        return air_density(alt, dt)

    def _update_rho(self) -> None:
        try:
            self.rho_label.set(f"ρ = {self._rho():.4f} kg/m³ (ISA + ΔT)")
        except ValueError as exc:
            self.rho_label.set(f"ρ indisponível: {exc}")

    def _num(self, widget: LabeledEntry, name: str) -> float:
        value = widget.get(None)
        if value is None:
            raise ValueError(f"valor inválido em '{name}'")
        return float(value)

    def _guard(self, fn) -> None:
        try:
            fn()
        except ValueError as exc:
            messagebox.showerror("Pré-dimensionamento", str(exc))

    # -- perfis --------------------------------------------------------- #
    def import_selection(self) -> None:
        result = getattr(getattr(self.app, "selection_tab", None), "last_result", None)
        metrics = getattr(result, "metrics", None) or {}
        if not metrics:
            messagebox.showinfo("Perfis", "Rode a Seleção (Perfil 2D) primeiro.")
            return
        winners = list(getattr(result, "winners", []) or [])
        names = [n for n in winners if n in metrics] + sorted(n for n in metrics if n not in winners)
        self._profiles = {}
        for n in names:
            m = metrics[n]
            cd = m.get("CDref", float("nan"))
            if not np.isfinite(cd):
                cd = m.get("CDmin", float("nan"))
            if np.isfinite(m.get("CLmax", np.nan)) and np.isfinite(cd):
                self._profiles[n] = {
                    "name": n, "cl_max": float(m["CLmax"]), "cd": float(cd),
                    "cm": float(m.get("CMref", np.nan)),
                }
        self.profile_combo["values"] = list(self._profiles)
        if self._profiles:
            self.profile_var.set(next(iter(self._profiles)))
            self._fill_profile()
        self._write("Perfis importados", [f"{len(self._profiles)} perfil(is) com CLmax e CD válidos."])

    def _fill_profile(self) -> None:
        item = self._profiles.get(self.profile_var.get())
        if not item:
            return
        self.cl_max.set(f"{item['cl_max']:.4f}")
        self.cd.set(f"{item['cd']:.5f}")
        if np.isfinite(item["cm"]):
            self.cm.set(f"{item['cm']:.4f}")

    # -- 1 · asa -------------------------------------------------------- #
    def _sizing_kwargs(self) -> Dict[str, Any]:
        return dict(
            mission=MISSION_LABELS[self.mission_var.get()],
            speed=self._num(self.speed, "V projeto"),
            empty_mass=self._num(self.empty_mass, "massa sem asa"),
            wing_area_density=self._num(self.area_density, "massa da asa por área"),
            chord_range=(self._num(self.c_min, "corda mín"), self._num(self.c_max, "corda máx")),
            span_range=(self._num(self.b_min, "envergadura mín"), self._num(self.b_max, "envergadura máx")),
            rho=self._rho(),
            cl_margin=self._num(self.cl_margin, "margem sobre CLmax"),
        )

    def _show_rows(self, rows: List[quick.WingSizing]) -> None:
        self.tree.delete(*self.tree.get_children())
        self._rows = {}
        for r in rows:
            iid = self.tree.insert("", "end", values=(
                r.profile, f"{r.span:.2f}", f"{r.chord:.3f}", f"{r.aspect_ratio:.1f}",
                f"{r.mass:.2f}", f"{r.cl_required:.3f}", f"{r.lift_to_drag:.1f}",
                f"{r.stall_speed:.2f}", f"{r.drag:.2f}",
            ))
            self._rows[iid] = r
        if rows:
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.sizing = rows[0]

    def _tree_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel and sel[0] in self._rows:
            self.sizing = self._rows[sel[0]]

    def size_one(self) -> None:
        def run() -> None:
            name = self.profile_var.get() or "perfil"
            r = quick.size_wing(name, self._num(self.cl_max, "CLmax"), self._num(self.cd, "CD"),
                                **self._sizing_kwargs())
            if r is None:
                raise ValueError("nenhuma combinação de corda e envergadura sustenta o peso "
                                 "nesses limites; aumente a área ou a velocidade.")
            self._show_rows([r])
            self._write("Asa dimensionada", [
                f"{r.profile}: b = {r.span:.2f} m, c = {r.chord:.3f} m, S = {r.area:.3f} m², AR = {r.aspect_ratio:.1f}",
                f"massa = {r.mass:.2f} kg, CL req = {r.cl_required:.3f}, L/D = {r.lift_to_drag:.1f}",
                f"V estol = {r.stall_speed:.2f} m/s, arrasto = {r.drag:.2f} N",
            ])
        self._guard(run)

    def size_all(self) -> None:
        def run() -> None:
            if not self._profiles:
                raise ValueError("importe os perfis da seleção primeiro")
            rows = quick.rank_profiles_for_mission(list(self._profiles.values()), **self._sizing_kwargs())
            if not rows:
                raise ValueError("nenhum perfil viável nesses limites")
            self._show_rows(rows)
            self._write("Ranking por missão", [
                f"{i + 1}. {r.profile}  (score {r.score:.4g})" for i, r in enumerate(rows[:10])
            ])
        self._guard(run)

    # -- 2 · asa 3D ----------------------------------------------------- #
    def calc_wing3d(self) -> None:
        def run() -> None:
            r = quick.wing_3d(self._num(self.w3_cl, "CL"), self._num(self.cd, "CD"),
                              self._num(self.w3_b, "envergadura"), self._num(self.w3_cr, "corda raiz"),
                              self._num(self.w3_ct, "corda ponta"))
            self._write("Asa 3D", [
                f"S = {r['area']:.3f} m², AR = {r['aspect_ratio']:.2f}, λ = {r['taper']:.2f}, e = {r['oswald']:.3f}",
                f"CDi = {r['CDi']:.4f}, CD3D = {r['CD_3D']:.4f}, L/D 3D = {r['LD_3D']:.1f}",
                f"CLα 3D = {r['CL_alpha_3D']:.3f} /rad ({math.radians(1) * r['CL_alpha_3D']:.4f} /°)",
            ])
        self._guard(run)

    # -- 3 · decolagem -------------------------------------------------- #
    def calc_takeoff(self) -> None:
        def run() -> None:
            r = quick.takeoff_budget(self._num(self.to_mass, "massa"), self._num(self.to_v, "V decolagem"),
                                     self._num(self.to_run, "pista"), self._num(self.to_power, "potência"),
                                     self._num(self.to_prop, "hélice"), rho=self._rho())
            self._write("Decolagem", [
                f"tração estática = {r['thrust_static']:.1f} N, média na corrida = {r['thrust']:.1f} N",
                f"aceleração exige {r['f_accel']:.1f} N, atrito {r['f_roll']:.1f} N",
                f"arrasto aerodinâmico máximo admissível = {r['max_drag']:.1f} N "
                f"→ {'VIÁVEL' if r['feasible'] else 'INVIÁVEL'}",
            ])
        self._guard(run)

    # -- 4 · potência --------------------------------------------------- #
    def use_sizing(self) -> None:
        if self.sizing is None:
            messagebox.showinfo("Asa", "Dimensione a asa primeiro (seção 1).")
            return
        r = self.sizing
        self.pc_mass.set(f"{r.mass:.2f}")
        self.pc_area.set(f"{r.area:.3f}")
        self.pc_span.set(f"{r.span:.2f}")
        self.st_mac.set(f"{r.chord:.3f}")
        self.st_sw.set(f"{r.area:.3f}")
        self.st_bw.set(f"{r.span:.2f}")
        self.sp_mass.set(f"{r.mass:.2f}")
        self.sp_span.set(f"{r.span:.2f}")
        self.w3_b.set(f"{r.span:.2f}")
        self.w3_cr.set(f"{r.chord:.3f}")
        self.w3_ct.set(f"{r.chord:.3f}")
        self.w3_cl.set(f"{r.cl_required:.3f}")

    def calc_power(self) -> None:
        def run() -> None:
            mass = self._num(self.pc_mass, "massa")
            area = self._num(self.pc_area, "área")
            span = self._num(self.pc_span, "envergadura")
            cd0 = self._num(self.cd, "CD") + self._num(self.pc_parasite, "CD·S parasita") / area
            rho = self._rho()
            curve = quick.power_curve(mass, area, span, 0.9 * self._num(self.cl_max, "CLmax"), cd0, rho=rho)
            v_r = curve["v_max_range"]
            i = int(np.argmin(np.abs(curve["speed"] - v_r)))
            e = quick.endurance(float(curve["drag"][i]), v_r, self._num(self.pc_mah, "bateria"),
                                int(self._num(self.pc_cells, "células")))
            j = int(np.argmin(curve["power"]))
            self._write("Potência e autonomia", [
                f"CD0 total = {cd0:.4f}, V estol = {curve['v_stall']:.2f} m/s",
                f"potência mínima = {curve['power'][j]:.1f} W a {curve['speed'][j]:.1f} m/s",
                f"máximo alcance (L/D máx) a {v_r:.1f} m/s: {e['power_w']:.0f} W elétricos, "
                f"{e['current_a']:.1f} A, {e['time_min']:.1f} min, {e['range_km']:.1f} km",
            ])
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.plot(curve["speed"], curve["power"], color=PALETTE[0], lw=2, label="P requerida")
            ax.axvline(curve["v_stall"], color=PALETTE[1], ls="--", lw=1.2, label="V estol")
            ax.axvline(v_r, color=PALETTE[2], ls=":", lw=1.4, label="L/D máx")
            ax.set_xlabel("V [m/s]")
            ax.set_ylabel("Potência no eixo [W]")
            ax.set_title("Curva de potência requerida (voo nivelado)", fontsize=10)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            self.fig.tight_layout()
            self.canvas.draw_idle()
            self._figure_used = True
        self._guard(run)

    # -- 5 · estabilidade ----------------------------------------------- #
    def calc_stability(self) -> None:
        def run() -> None:
            mac = self._num(self.st_mac, "corda média")
            sw = self._num(self.st_sw, "área asa")
            npnt = quick.neutral_point(mac, sw, self._num(self.st_bw, "envergadura"),
                                       self._num(self.st_sh, "área EH"), self._num(self.st_lt, "braço"),
                                       tail_span=self._num(self.st_bh, "envergadura EH"))
            sm = self._num(self.st_sm, "margem estática") / 100.0
            x_cg = quick.recommended_cg(npnt["x_np"], mac, sm)
            self._last_cg = x_cg
            tail = quick.tail_sizing(sw, mac, self._num(self.st_lt, "braço"), self._num(self.cm, "CM"),
                                     self._num(self.cl_max, "CLmax"), self._num(self.st_clt, "CLmax EH"),
                                     static_margin=sm)
            self._write("Estabilidade longitudinal", [
                f"V_H = {npnt['tail_volume']:.3f}, dε/dα = {npnt['downwash_gradient']:.3f}",
                f"ponto neutro a {npnt['x_np'] * 1000:.0f} mm do BA ({npnt['h_n'] * 100:.1f}% da corda)",
                f"CG para ME de {sm * 100:.0f}%: {x_cg * 1000:.0f} mm do BA ({x_cg / mac * 100:.1f}% da corda)",
                f"EH por estabilidade: {tail['area_stability']:.4f} m²; por trimagem no CLmax: {tail['area_trim']:.4f} m²",
                VERDICTS[tail["verdict"]] + f" (folga {tail['slack'] * 100:.0f}%)",
            ])
        self._guard(run)

    # -- 6 · longarina -------------------------------------------------- #
    def calc_spar(self) -> None:
        def run() -> None:
            r = quick.spar_check(self._num(self.sp_mass, "massa"), self._num(self.sp_span, "envergadura"),
                                 self._num(self.sp_diam, "diâmetro"), self.sp_mat.get(),
                                 self._num(self.sp_n, "fator de carga"), wall_mm=self._num(self.sp_wall, "parede"))
            fs = r["safety_factor"]
            status = "OK" if fs >= 1.5 else ("NO LIMITE" if fs >= 1.0 else "ROMPE")
            self._write("Longarina", [
                f"M raiz (elíptico) = {r['moment']:.1f} N·m, σ máx = {r['stress']:.1f} MPa",
                f"fator de segurança = {fs:.2f} → {status}",
            ])
        self._guard(run)

    # ------------------------------------------------------------------ #
    # Persistência
    # ------------------------------------------------------------------ #
    def _entries(self) -> Dict[str, Any]:
        """Campos persistidos: entradas, combos e o perfil ativo."""
        out: Dict[str, Any] = {}
        for key, value in vars(self).items():
            if isinstance(value, LabeledEntry):
                out[key] = value
        return out

    def collect(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {k: w.variable.get() for k, w in self._entries().items()}
        data["mission"] = self.mission_var.get()
        data["spar_material"] = self.sp_mat.get()
        data["profile"] = self.profile_var.get()
        return data

    def restore(self, data: Dict[str, Any]) -> None:
        entries = self._entries()
        for key, value in (data or {}).items():
            if key in entries:
                entries[key].variable.set(str(value))
        if data.get("mission") in MISSION_LABELS:
            self.mission_var.set(data["mission"])
        if data.get("spar_material") in quick.SPAR_MATERIALS:
            self.sp_mat.set(data["spar_material"])
        if data.get("profile"):
            self.profile_var.set(data["profile"])
        self._update_rho()

    def _save_state(self) -> None:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(json.dumps(self.collect(), ensure_ascii=False, indent=1), "utf-8")
        except OSError as exc:  # pragma: no cover - disco
            logger.warning("Campos do pré-dimensionamento não salvos: %s", exc)

    def _load_state(self) -> None:
        if STATE_FILE.is_file():
            try:
                self.restore(json.loads(STATE_FILE.read_text("utf-8")))
            except (OSError, ValueError) as exc:
                logger.warning("Estado do pré-dimensionamento ilegível: %s", exc)

    def load_from_config(self, config: Any) -> None:
        """Restaura os campos gravados na configuração (se houver)."""
        design = getattr(config, "design", None) or {}
        if design:
            self.restore(design)
        elif not STATE_FILE.is_file():
            mission = config.performance.mission
            self.altitude.set(mission.altitude_m)
            self.delta_t.set(mission.temperature_offset_c)
            self._update_rho()

    def apply_to_config(self, config: Any) -> None:
        """Grava os campos na configuração (e no arquivo de sessão)."""
        config.design = self.collect()
        self._save_state()

    def shutdown(self) -> None:
        self._save_state()

    # ------------------------------------------------------------------ #
    # Saídas
    # ------------------------------------------------------------------ #
    def clear_results(self) -> None:
        self.text.delete("1.0", "end")
        self._sections.clear()
        self.fig.clear()
        self.canvas.draw_idle()
        self._figure_used = False

    def export_report(self) -> None:
        if not self._sections:
            messagebox.showinfo("Relatório", "Nenhum cálculo feito ainda.")
            return
        path = filedialog.asksaveasfilename(
            title="Salvar relatório", defaultextension=".html",
            initialfile="predimensionamento.html", filetypes=[("HTML", "*.html")],
        )
        if not path:
            return
        report = ReportBuilder("Pré-dimensionamento", f"Perfil: {self.profile_var.get() or '(manual)'}")
        report.key_values({
            "CLmax": self.cl_max.variable.get(), "CD de operação": self.cd.variable.get(),
            "CM¼": self.cm.variable.get(), "Altitude [m]": self.altitude.variable.get(),
            "ΔT ISA [°C]": self.delta_t.variable.get(), "ρ [kg/m³]": f"{self._rho():.4f}",
        }, "Entradas")
        for title, lines in self._sections:
            report.heading(title, 3)
            report.paragraph("<br>".join(lines))
        if self._figure_used:
            img = Path(path).with_suffix(".png")
            self.fig.savefig(img, dpi=140, bbox_inches="tight")
            report.image(img, "Curva de potência requerida")
        report.note(
            "Modelos de primeira ordem. Os módulos 4 (desempenho) e 5 (aeronave "
            "completa) fazem estes cálculos com física completa."
        )
        report.save(path)
        messagebox.showinfo("Relatório", f"Gravado em {path}.")

    def send_to_aircraft(self) -> None:
        """Gera a aeronave do módulo 5 a partir da asa e da empenagem daqui."""
        def run() -> None:
            if self.sizing is None:
                raise ValueError("dimensione a asa primeiro (seção 1)")
            r = self.sizing
            if self._last_cg is None:
                self.calc_stability()
            cg = self._last_cg
            if cg is None:
                raise ValueError("calcule a estabilidade primeiro (seção 5)")
            app_config = self.app.app_config
            from iolayer.file_manager import prepare_workspace

            workspace = prepare_workspace(app_config)
            folder = workspace.inputs / "profiles_aircraft"
            folder.mkdir(parents=True, exist_ok=True)
            wing_name = self._export_wing_airfoil(r.profile, folder)
            if not any(p.stem.lower().replace(" ", "") == "naca0009" for p in folder.glob("*.dat")):
                Airfoil.naca4("0009").to_dat(folder / "NACA0009.dat")
            area = r.area
            parasite = self._num(self.pc_parasite, "CD·S parasita") / area
            data = quick.aircraft_from_sizing(
                name=f"predim_{wing_name}", wing_airfoil=wing_name, span=r.span, chord=r.chord,
                mass=r.mass, tail_area=self._num(self.st_sh, "área EH"),
                tail_span=self._num(self.st_bh, "envergadura EH"),
                tail_arm=self._num(self.st_lt, "braço"), cg_x=cg, extra_cd0=parasite,
            )
            from aircraft.geometry import Aircraft

            plane = Aircraft.from_dict(data)
            plane.validate()
            target = Path("config") / "aeronave_predimensionada.yaml"
            plane.save(target)
            app_config.performance.aircraft_file = str(target)
            mission = app_config.performance.mission
            mission.altitude_m = self._num(self.altitude, "altitude")
            mission.temperature_offset_c = self._num(self.delta_t, "ΔT")
            tab = getattr(self.app, "aircraft_tab", None)
            if tab is not None:
                # Só a aeronave e a atmosfera: o resto da aba 5 fica como está.
                tab.plane_file.set(str(target))
                tab.aircraft = plane
                tab.surface_index = 0
                tab.altitude.set(mission.altitude_m)
                tab.temp_offset.set(mission.temperature_offset_c)
                tab._refresh_all()
                self.app.goto("geometry_page")
            self._write("Enviado para Aeronave (3D) › Geometria", [
                f"aeronave gravada em {target}",
                f"perfil da asa: {wing_name} (copiado para {folder})",
                f"CG a {cg * 1000:.0f} mm do BA, massa vazia {r.mass:.2f} kg",
                "deriva por volume de cauda vertical 0,04; ajuste em Aeronave (3D) › Geometria",
            ])
        self._guard(run)

    def _export_wing_airfoil(self, name: str, folder: Path) -> str:
        """Garante o ``.dat`` do perfil da asa na pasta da aeronave."""
        result = getattr(getattr(self.app, "selection_tab", None), "last_result", None)
        foil = (getattr(result, "airfoils", None) or {}).get(name)
        if foil is None:
            raise ValueError(
                f"geometria de '{name}' não encontrada na última seleção; para uma "
                "polar importada, coloque o .dat em inputs/profiles_aircraft"
            )
        from iolayer.file_manager import safe_filename

        stem = safe_filename(name)
        target = folder / f"{stem}.dat"
        if foil.source and Path(foil.source).is_file():
            if Path(foil.source).resolve() != target.resolve():
                shutil.copy2(foil.source, target)
        else:
            foil.to_dat(target)
        return stem

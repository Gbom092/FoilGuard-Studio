"""Aba 9: progressão do estol pelo método da seção crítica."""

from __future__ import annotations

import copy
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import numpy as np

from core.config import AppConfig
from core.logging_setup import get_logger
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext

logger = get_logger(__name__)


class StallTab(BaseTab):
    """Progressão do estol da aeronave da subaba Geometria."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Estol: progressão pelo método da seção crítica", "profiles_aircraft")

    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Aeronave (da subaba Geometria)")
        box.pack(fill="x", padx=6, pady=6)
        self.aircraft_info = tk.StringVar(value="—")
        ttk.Label(box, textvariable=self.aircraft_info, justify="left", wraplength=460).grid(
            row=0, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Button(box, text="Atualizar", command=self._refresh_aircraft).grid(
            row=1, column=0, sticky="w", **PADDING)
        ttk.Button(box, text="Usar a pasta de Polar e estabilidade", command=self._use_aircraft_folder).grid(
            row=1, column=1, sticky="w", **PADDING)
        ttk.Label(box, text="A geometria (seções, torção, perfis, ailerons) é lida da subaba Geometria ao executar. "
                            "Os ailerons são os comandos antissimétricos da asa.",
                  foreground="#666666", font=("", 8), wraplength=460, justify="left").grid(
            row=2, column=0, columnspan=2, sticky="w", padx=6)

        cond = ttk.LabelFrame(parent, text="Condição")
        cond.pack(fill="x", padx=6, pady=6)
        self.velocity = LabeledEntry(cond, "Velocidade [m/s] (0 = a da análise completa)", 0.0, "float",
                                     tooltip="Define o Reynolds de cada faixa. O estol é em baixa velocidade: "
                                             "use a de estol ou de decolagem.")
        self.clmax_factor = LabeledEntry(cond, "Fator sobre o clmax 2D", 1.0, "float",
                                         tooltip="1 = clmax do XFOIL. Valores como 0,9 dão margem para "
                                                 "rugosidade e efeitos 3D.")
        self.velocity.grid(row=0, column=0, sticky="ew")
        self.clmax_factor.grid(row=0, column=1, sticky="ew")
        self.include_tail = tk.BooleanVar(value=False)
        ttk.Checkbutton(cond, text="Analisar também o profundor", variable=self.include_tail).grid(
            row=1, column=0, sticky="w", **PADDING)
        self.ground_effect = tk.BooleanVar(value=False)
        ttk.Checkbutton(cond, text="Efeito solo", variable=self.ground_effect).grid(
            row=2, column=0, sticky="w", **PADDING)
        self.ground_height = LabeledEntry(cond, "Altura da asa ao solo [m]", 0.2, "float")
        self.ground_height.grid(row=2, column=1, sticky="ew")

        prog = ttk.LabelFrame(parent, text="Progressão depois do início (não linear)")
        prog.pack(fill="x", padx=6, pady=6)
        self.nonlinear = tk.BooleanVar(value=True)
        ttk.Checkbutton(prog, text="Calcular a progressão", variable=self.nonlinear).grid(
            row=0, column=0, sticky="w", **PADDING)
        self.sweep_start = LabeledEntry(prog, "Início [°]", 0.0, "float")
        self.sweep_beyond = LabeledEntry(prog, "Graus além do início", 8.0, "float")
        self.sweep_step = LabeledEntry(prog, "Passo [°]", 0.5, "float")
        self.sweep_start.grid(row=1, column=0, sticky="ew")
        self.sweep_beyond.grid(row=1, column=1, sticky="ew")
        self.sweep_step.grid(row=2, column=0, sticky="ew")

        wash = ttk.LabelFrame(parent, text="Estudo de washout (torção linear, 0 na raiz)")
        wash.pack(fill="x", padx=6, pady=6)
        self.washout = tk.BooleanVar(value=True)
        ttk.Checkbutton(wash, text="Rodar o estudo", variable=self.washout).grid(
            row=0, column=0, sticky="w", **PADDING)
        self.washout_max = LabeledEntry(wash, "Torção máxima na ponta [°]", -6.0, "float")
        self.washout_step = LabeledEntry(wash, "Passo [°]", 1.0, "float")
        self.aileron_margin = LabeledEntry(wash, "Margem desejada do aileron [°]", 2.0, "float",
                                           tooltip="O washout sugerido é o menor que faz o trecho do aileron "
                                                   "estolar pelo menos isso depois do início.")
        self.washout_max.grid(row=1, column=0, sticky="ew")
        self.washout_step.grid(row=1, column=1, sticky="ew")
        self.aileron_margin.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.after(500, self._refresh_aircraft)

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=9)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=260)
        self.tree.column("v", width=160, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        self.viewer_button = ttk.Button(parent, text="Ver progressão…", command=self._open_viewer,
                                        state="disabled")
        self.viewer_button.grid(row=1, column=0, sticky="w", pady=4)

    # ------------------------------------------------------------------ #
    def _aircraft_tab(self):
        return getattr(self.app, "aircraft_tab", None)

    def _refresh_aircraft(self) -> None:
        tab = self._aircraft_tab()
        if tab is None:
            return
        plane = tab.aircraft
        try:
            wing = plane.wing
            ail = [c.name for c in wing.controls if c.antisymmetric]
            self.aircraft_info.set(
                f"{plane.name}: envergadura {plane.reference_span:.3f} m, área {plane.reference_area:.4f} m², "
                f"{len(wing.sections)} seções na asa; perfis "
                f"{', '.join(sorted({s.airfoil for s in wing.sections}))}; "
                f"ailerons: {', '.join(ail) if ail else 'nenhum'}.")
        except Exception as exc:  # noqa: BLE001
            self.aircraft_info.set(f"Aeronave inválida: {exc}")

    def _use_aircraft_folder(self) -> None:
        tab = self._aircraft_tab()
        if tab is not None and tab.folder_var.get():
            self.folder_var.set(tab.folder_var.get())

    # ------------------------------------------------------------------ #
    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        st = config.performance.stall
        st.velocity_ms = self.velocity.get(st.velocity_ms)
        st.clmax_factor = self.clmax_factor.get(st.clmax_factor)
        st.include_tail = bool(self.include_tail.get())
        st.ground_effect = bool(self.ground_effect.get())
        st.ground_height_m = self.ground_height.get(st.ground_height_m)
        st.nonlinear = bool(self.nonlinear.get())
        st.sweep_start_deg = self.sweep_start.get(st.sweep_start_deg)
        st.sweep_beyond_deg = self.sweep_beyond.get(st.sweep_beyond_deg)
        st.sweep_step_deg = self.sweep_step.get(st.sweep_step_deg)
        st.washout_study = bool(self.washout.get())
        st.washout_max_deg = -abs(self.washout_max.get(st.washout_max_deg))
        st.washout_step_deg = abs(self.washout_step.get(st.washout_step_deg))
        st.target_aileron_margin_deg = self.aileron_margin.get(st.target_aileron_margin_deg)
        tab = self._aircraft_tab()
        if tab is not None:
            # Lido aqui, na thread da interface: ``execute`` roda em outra thread.
            plane = copy.deepcopy(tab.aircraft)
            plane.cg_x = tab.cg_x.get(plane.cg_x)
            self._params = dict(plane=plane, folder=self.folder_var.get() or tab.folder_var.get() or None,
                                report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        st = config.performance.stall
        self.velocity.set(st.velocity_ms)
        self.clmax_factor.set(st.clmax_factor)
        self.include_tail.set(st.include_tail)
        self.ground_effect.set(st.ground_effect)
        self.ground_height.set(st.ground_height_m)
        self.nonlinear.set(st.nonlinear)
        self.sweep_start.set(st.sweep_start_deg)
        self.sweep_beyond.set(st.sweep_beyond_deg)
        self.sweep_step.set(st.sweep_step_deg)
        self.washout.set(st.washout_study)
        self.washout_max.set(st.washout_max_deg)
        self.washout_step.set(st.washout_step_deg)
        self.aileron_margin.set(st.target_aileron_margin_deg)

    # ------------------------------------------------------------------ #
    def execute(self, context: RunContext):
        from pipelines.stall import run_stall

        p = getattr(self, "_params", None)
        if p is None:
            raise RuntimeError("Aeronave indisponível.")
        return run_stall(context, p["plane"], p["folder"], generate_report=p["report"])

    def on_success(self, result) -> None:
        self.last_result = result
        self.tree.delete(*self.tree.get_children())
        res = result.result
        if res is None:
            return
        for key, value in res.summary().items():
            text = f"{value:.3f}" if isinstance(value, float) else str(value)
            self.tree.insert("", "end", values=(key, text))
        for w in res.warnings:
            self.tree.insert("", "end", values=("atenção", w[:90]))
        self.viewer_button.state(["!disabled"])
        self._open_viewer()

    # ------------------------------------------------------------------ #
    def _open_viewer(self) -> None:
        result = getattr(self.last_result, "result", None)
        if result is None:
            return
        try:
            StallViewer(self, result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("visualizador de estol")
            messagebox.showerror("Progressão de estol", str(exc))


class StallViewer(tk.Toplevel):
    """Janela com a progressão interativa (controle deslizante de α) e os gráficos."""

    def __init__(self, master: tk.Misc, res) -> None:
        super().__init__(master)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        from aircraft.stall import classic_figure, lift_figure, map_figure, planform_figure, washout_figure

        self.res = res
        self.title(f"Progressão de estol: {res.aircraft_name}")
        self.geometry("1200x800")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)

        def page(title, figure):
            tab = ttk.Frame(nb)
            nb.add(tab, text=title)
            canvas = FigureCanvasTkAgg(figure, master=tab)
            NavigationToolbar2Tk(canvas, tab).update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()
            return tab, canvas

        if res.alphas.size:
            self._build_interactive(nb, FigureCanvasTkAgg)
        page("Seção crítica", classic_figure(res))
        page("Ordem do estol", map_figure(res))
        page("Planta", planform_figure(res))
        page("CL e área estolada", lift_figure(res))
        if res.washout:
            page("Washout", washout_figure(res))

    # -- progressão interativa -------------------------------------------- #
    def _build_interactive(self, nb, canvas_cls) -> None:
        from matplotlib.collections import PolyCollection
        from matplotlib.figure import Figure

        res = self.res
        tab = ttk.Frame(nb)
        nb.add(tab, text="Progressão (α)")
        fig = Figure(figsize=(11, 6.6), dpi=100, layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
        self.ax_plan = fig.add_subplot(grid[0, :])
        self.ax_cl = fig.add_subplot(grid[1, 0])
        self.ax_CL = fig.add_subplot(grid[1, 1])

        polys = []
        for s in res.strips:
            p = s.polygon
            polys.append(np.column_stack([p[:, 1], p[:, 0]]))
            polys.append(np.column_stack([-p[:, 1], p[:, 0]]))
        self.coll = PolyCollection(polys, cmap="viridis", edgecolors="#333333", linewidths=0.3)
        self.coll.set_clim(0, 1)
        self.ax_plan.add_collection(self.coll)
        self.stalled_coll = PolyCollection([], facecolor="none", edgecolors="#D55E00", linewidths=1.5,
                                           hatch="///")
        self.ax_plan.add_collection(self.stalled_coll)
        self._polys = polys
        fig.colorbar(self.coll, ax=self.ax_plan, label="cl / clmax", shrink=0.8)
        self.ax_plan.autoscale()
        self.ax_plan.set_aspect("equal")
        self.ax_plan.invert_yaxis()
        self.ax_plan.set_xlabel("y [m]")
        self.ax_plan.set_ylabel("x [m]")

        names = [s.surface for s in res.strips]
        wing = names[0] if names else ""
        self._wing_cols = [j for j, s in enumerate(res.strips) if s.surface == wing]
        y = np.array([res.strips[j].y_rel for j in self._wing_cols])
        self.ax_cl.plot(y, [res.strips[j].cl_max for j in self._wing_cols], color="#D55E00", lw=2, label="clmax(y)")
        (self.cl_line,) = self.ax_cl.plot(y, np.zeros_like(y), color="#0072B2", marker="o", ms=3, label="cl(y)")
        for lo, hi in res.aileron_span:
            self.ax_cl.axvspan(lo, hi, color="#E69F00", alpha=0.15, lw=0)
        self.ax_cl.set_xlim(0, 1)
        top = max(np.nanmax(res.strip_cl[:, self._wing_cols]), max(s.cl_max for s in res.strips)) * 1.1
        self.ax_cl.set_ylim(min(0.0, np.nanmin(res.strip_cl[:, self._wing_cols])), top)
        self.ax_cl.set_xlabel("|y| / (b/2)")
        self.ax_cl.set_ylabel("cl local")
        self.ax_cl.grid(alpha=0.3)
        self.ax_cl.legend(fontsize=8, loc="lower left")

        self.ax_CL.plot(res.alphas, res.cl_linear_curve, color="#999999", ls="--", label="CL linear")
        self.ax_CL.plot(res.alphas, res.cl_nonlinear, color="#0072B2", label="CL não linear")
        tw = self.ax_CL.twinx()
        tw.plot(res.alphas, 100 * res.stalled_fraction, color="#E69F00", label="área estolada")
        tw.set_ylim(0, 100)
        tw.set_ylabel("área estolada [%]", color="#B07000")
        tw.grid(False)
        self.alpha_marker = self.ax_CL.axvline(res.alphas[0], color="#D55E00", lw=1.5)
        self.ax_CL.axvline(res.alpha_onset, color="#0072B2", ls=":", lw=1)
        self.ax_CL.set_xlabel("α [°]")
        self.ax_CL.set_ylabel("CL")
        self.ax_CL.grid(alpha=0.3)
        self.ax_CL.legend(fontsize=8, loc="upper left")

        bar = ttk.Frame(tab)
        bar.pack(side="bottom", fill="x", padx=8, pady=4)
        canvas = canvas_cls(fig, master=tab)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas = canvas

        self.play_button = ttk.Button(bar, text="▶", width=3, command=self._toggle_play)
        self.play_button.pack(side="left")
        self.index = tk.IntVar(value=0)
        self.slider = ttk.Scale(bar, from_=0, to=len(res.alphas) - 1, orient="horizontal",
                                command=lambda v: self._update(int(round(float(v)))))
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.label = tk.StringVar()
        ttk.Label(bar, textvariable=self.label, width=46).pack(side="left")
        self._playing = False
        start = int(np.argmin(abs(res.alphas - res.alpha_onset)))
        self.slider.set(start)
        self._update(start)

    def _update(self, k: int) -> None:
        res = self.res
        k = max(0, min(k, len(res.alphas) - 1))
        ratio = np.repeat(np.nan_to_num(res.strip_ratio[k], nan=0.0), 2)
        self.coll.set_array(np.clip(ratio, 0, 1.2))
        stalled = np.repeat(res.strip_stalled[k], 2)
        self.stalled_coll.set_verts([p for p, s in zip(self._polys, stalled) if s])
        self.cl_line.set_ydata(res.strip_cl[k, self._wing_cols])
        self.alpha_marker.set_xdata([res.alphas[k], res.alphas[k]])
        a = res.alphas[k]
        self.ax_plan.set_title(f"α = {a:.1f}°   CL = {res.cl_nonlinear[k]:.3f}   "
                               f"área estolada {100 * res.stalled_fraction[k]:.0f} %  (hachurado = estolado)",
                               fontsize=10)
        self.ax_cl.set_title(f"cl(y) e clmax(y) a α = {a:.1f}°", fontsize=10)
        self.label.set(f"α = {a:.1f}° · início linear {res.alpha_onset:.1f}° · "
                       f"{'antes' if a < res.alpha_onset else 'depois'} do início")
        self.canvas.draw_idle()

    def _toggle_play(self) -> None:
        self._playing = not self._playing
        self.play_button.configure(text="❚❚" if self._playing else "▶")
        if self._playing:
            self._step()

    def _step(self) -> None:
        if not self._playing or not self.winfo_exists():
            return
        k = int(round(float(self.slider.get()))) + 1
        if k >= len(self.res.alphas):
            k = 0
        self.slider.set(k)
        self._update(k)
        self.after(250, self._step)

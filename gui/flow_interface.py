"""Aba 6 — Escoamento 2D: método de painéis e túnel de vento LBM-LES (CPU ou GPU).

Herdada do FoilGuard (``gui_cfd.py`` e o gráfico de Cp colorido). O túnel de
vento roda numa thread própria e a interface só desenha o último quadro
disponível, de modo que a janela continua respondendo mesmo sem ``numba``.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from pathlib import Path

from core.logging_setup import get_logger
from flow.lbm import (
    HAS_CUPY, HAS_NUMBA, REFINEMENT_PRESETS, LBMSolver, LBMWindTunnel, available_backends,
)
from flow.panel import HessSmith, resample_for_panels
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
from plots.flow_plots import lbm_view
from plots.style import PALETTE
from xfoil.geometry import Airfoil, GeometryError

logger = get_logger(__name__)

FIELDS = {
    "Velocidade |u|/U∞": ("speed", "viridis", None),
    "Vorticidade ω·c/U∞": ("vorticity", "RdBu_r", 12.0),
    "Pressão Cp": ("pressure", "cividis", None),
}

MESH_LABELS = {
    "Uniforme (interativa)": "uniforme",
    "Refinada rápida (256 células/corda)": "rapida",
    "Refinada média (512 células/corda)": "media",
    "Refinada fina (1024 células/corda)": "fina",
}
BACKEND_LABELS = {"cupy": "GPU (CuPy)", "numba": "CPU (numba)", "numpy": "CPU (NumPy)"}
COLLISION_LABELS = {"BGK": "bgk", "Regularizada (experimental)": "regularized"}
SGS_LABELS = {"Automático": "auto", "Vreman": "vreman", "Smagorinsky": "smagorinsky",
              "Nenhum (DNS)": "none"}

#: Intervalo de redesenho do túnel de vento [ms].
FRAME_MS = 70


class FlowTab(ttk.Frame):
    """Visualização do escoamento em torno de um perfil."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        self.app = app
        self.airfoil: Optional[Airfoil] = None
        self.tunnel: Optional[LBMWindTunnel] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._stop = threading.Event()
        self._pending_alpha: Optional[float] = None
        # Lido pela thread do túnel; atualizado só pela thread da interface
        # (variáveis Tk não podem ser lidas de outra thread).
        self._steps_per_frame = 20
        self._error: Optional[str] = None
        self._image = None
        self._build()
        self.after(FRAME_MS, self._refresh)

    # ------------------------------------------------------------------ #
    # Interface
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        ttk.Label(
            self, text="Escoamento 2D: método de painéis e túnel de vento LBM-LES",
            font=("", 12, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 2))

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        left = ScrollableFrame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=1)
        paned.add(right, weight=4)
        self._build_controls(left.inner)
        self._build_plots(right)

    def _build_controls(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Perfil")
        box.pack(fill="x", padx=6, pady=6)
        self.profile_var = tk.StringVar()
        self.profile_combo = ttk.Combobox(box, textvariable=self.profile_var, state="readonly", width=28)
        self.profile_combo.grid(row=0, column=0, columnspan=2, sticky="ew", **PADDING)
        self.profile_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_from_combo())
        ttk.Button(box, text="Abrir .dat…", command=self._open_file).grid(row=1, column=0, sticky="ew", **PADDING)
        ttk.Button(box, text="Perfis da seleção", command=self.refresh_profiles).grid(row=1, column=1, sticky="ew", **PADDING)
        self.naca_var = tk.StringVar(value="2412")
        ttk.Entry(box, textvariable=self.naca_var, width=8).grid(row=2, column=0, sticky="ew", **PADDING)
        ttk.Button(box, text="Gerar NACA 4 dígitos", command=self._load_naca).grid(row=2, column=1, sticky="ew", **PADDING)
        self.profile_info = tk.StringVar(value="Nenhum perfil carregado.")
        ttk.Label(box, textvariable=self.profile_info, foreground="#555555", wraplength=230,
                  justify="left").grid(row=3, column=0, columnspan=2, sticky="w", **PADDING)
        box.columnconfigure(0, weight=1)
        box.columnconfigure(1, weight=1)

        panel = ttk.LabelFrame(parent, text="Método de painéis (invíscido)")
        panel.pack(fill="x", padx=6, pady=6)
        self.panel_alpha = LabeledEntry(panel, "α [°]", 4.0, "float", width=8)
        self.panel_n = LabeledEntry(panel, "Painéis", 160, "int", width=8)
        self.panel_alpha.pack(fill="x")
        self.panel_n.pack(fill="x")
        ttk.Button(panel, text="Calcular Cp e linhas de corrente", command=self.run_panels).pack(fill="x", **PADDING)
        ttk.Button(panel, text="Polar invíscida CL(α), CM(α)", command=self.run_panel_polar).pack(fill="x", **PADDING)
        ttk.Label(
            panel, text="Instantâneo. Sem viscosidade: não prevê arrasto nem estol.",
            foreground="#666666", font=("", 8), wraplength=230, justify="left",
        ).pack(fill="x", padx=6)

        chk_box = ttk.LabelFrame(parent, text="Verificação de geometrias")
        chk_box.pack(fill="x", padx=6, pady=6)
        ttk.Button(chk_box, text="Verificar pasta (painéis × XFOIL invíscido)…",
                   command=self.run_crosscheck).pack(fill="x", **PADDING)
        self.chk_status = tk.StringVar(value="")
        ttk.Label(chk_box, textvariable=self.chk_status, foreground="#555555", wraplength=230,
                  justify="left", font=("", 8)).pack(fill="x", padx=6)

        lbm = ttk.LabelFrame(parent, text="Túnel de vento LBM-LES")
        lbm.pack(fill="x", padx=6, pady=6)
        self.lbm_re = LabeledEntry(lbm, "Reynolds", 3000, "float", width=10,
                                   tooltip="Camada limite resolvida até Re ≈ 5 mil (uniforme, nx 320), 25 mil "
                                           "(rápida), 100 mil (média), 400 mil (fina). Acima disso o "
                                           "LES mantém a simulação estável, mas os números ficam qualitativos.")
        self.lbm_nx = LabeledEntry(lbm, "Malha nx", 320, "int", width=10,
                                   tooltip="Só para a malha Uniforme. ny = nx/2; corda = 35% de nx.")
        self.lbm_steps = LabeledEntry(lbm, "Passos/quadro", 20, "int", width=10)
        for w in (self.lbm_re, self.lbm_nx, self.lbm_steps):
            w.pack(fill="x")
        ttk.Label(lbm, text="α [°]").pack(anchor="w", padx=6)
        self.lbm_alpha = tk.DoubleVar(value=4.0)
        scale = ttk.Scale(lbm, from_=-10, to=25, variable=self.lbm_alpha,
                          command=lambda _v: self._alpha_changed())
        scale.pack(fill="x", padx=6)
        self.lbm_alpha_lbl = ttk.Label(lbm, text="4.0°")
        self.lbm_alpha_lbl.pack(anchor="e", padx=6)
        ttk.Label(lbm, text="Campo").pack(anchor="w", padx=6)
        self.field_var = tk.StringVar(value=list(FIELDS)[1])
        ttk.Combobox(lbm, textvariable=self.field_var, values=list(FIELDS), state="readonly").pack(fill="x", padx=6)
        opts = ttk.Frame(lbm)
        opts.pack(fill="x", padx=4, pady=2)
        self.mesh_var = tk.StringVar(value=list(MESH_LABELS)[0])
        self.backend_var = tk.StringVar(value=BACKEND_LABELS[available_backends()[0]])
        self.collision_var = tk.StringVar(value=list(COLLISION_LABELS)[0])
        self.sgs_var = tk.StringVar(value=list(SGS_LABELS)[0])
        for r, (label, var, values) in enumerate((
            ("Malha", self.mesh_var, list(MESH_LABELS)),
            ("Motor", self.backend_var, [BACKEND_LABELS[b] for b in available_backends()]),
            ("Colisão", self.collision_var, list(COLLISION_LABELS)),
            ("Subgrade", self.sgs_var, list(SGS_LABELS)),
        )):
            ttk.Label(opts, text=label).grid(row=r, column=0, sticky="w")
            ttk.Combobox(opts, textvariable=var, values=values, state="readonly",
                         width=24).grid(row=r, column=1, sticky="ew", pady=1)
        opts.columnconfigure(1, weight=1)
        self.bouzidi_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(lbm, text="Contorno interpolado (Bouzidi)", variable=self.bouzidi_var).pack(anchor="w", padx=6, pady=2)
        self.levels_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(lbm, text="Mostrar caixas dos níveis", variable=self.levels_var).pack(anchor="w", padx=6)
        self.lbm_estimate = tk.StringVar(value="")
        ttk.Button(lbm, text="Estimar custo", command=self._estimate).pack(fill="x", **PADDING)
        ttk.Label(lbm, textvariable=self.lbm_estimate, foreground="#555555", wraplength=230,
                  justify="left", font=("", 8)).pack(fill="x", padx=6)
        row = ttk.Frame(lbm)
        row.pack(fill="x", pady=4)
        self.btn_start = ttk.Button(row, text="▶ Iniciar", command=self.start_tunnel)
        self.btn_start.pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="⏸ Pausar", command=self.pause_tunnel).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="↺ Reiniciar", command=self.reset_tunnel).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(lbm, text="Salvar quadro (PNG)…", command=self.save_frame).pack(fill="x", **PADDING)
        self.lbm_info = tk.StringVar(value="")
        ttk.Label(lbm, textvariable=self.lbm_info, foreground="#333333", wraplength=230,
                  justify="left", font=("Consolas", 8)).pack(fill="x", padx=6, pady=4)
        if not HAS_NUMBA and not HAS_CUPY:
            ttk.Label(
                lbm, text="numba não instalado: rodando em NumPy (mais lento). "
                          "pip install numba acelera ~10x; uma GPU NVIDIA com "
                          "pip install cupy-cuda12x, ~100x.",
                foreground="#B35900", font=("", 8), wraplength=230, justify="left",
            ).pack(fill="x", padx=6)

        self._build_sweep(parent)

    def _build_sweep(self, parent: ttk.Frame) -> None:
        from flow.lbm_sweep import gpu_names

        box = ttk.LabelFrame(parent, text="Polar LBM (varredura de α)")
        box.pack(fill="x", padx=6, pady=6)
        ttk.Label(box, text="Usa Reynolds, malha, colisão e subgrade do túnel acima. Cada "
                            "dispositivo roda um α inteiro; quem termina pega o próximo.",
                  foreground="#555555", wraplength=230, justify="left", font=("", 8)).pack(fill="x", padx=6)
        self.sw_a0 = LabeledEntry(box, "α inicial [°]", -2.0, "float", width=8)
        self.sw_a1 = LabeledEntry(box, "α final [°]", 12.0, "float", width=8)
        self.sw_da = LabeledEntry(box, "Passo [°]", 2.0, "float", width=8)
        self.sw_ft = LabeledEntry(box, "Travessias máx./α", 20.0, "float", width=8,
                                  tooltip="Limite por ângulo; para antes se a média periódica convergir.")
        for w in (self.sw_a0, self.sw_a1, self.sw_da, self.sw_ft):
            w.pack(fill="x")
        names = gpu_names()
        self.sw_devices = LabeledEntry(box, "Dispositivos", "todas" if names else "cpu", "str", width=10,
                                       tooltip="'todas', números de GPU separados por vírgula "
                                               "(ex.: 0,1,2) ou 'cpu'.")
        self.sw_devices.pack(fill="x")
        gpus = "\n".join(f"GPU {i}: {n}" for i, n in enumerate(names)) or "Nenhuma GPU (CuPy): roda na CPU."
        ttk.Label(box, text=gpus, foreground="#555555", wraplength=230, justify="left",
                  font=("", 8)).pack(fill="x", padx=6)
        self.sw_snap = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Salvar figura do campo de cada α", variable=self.sw_snap).pack(anchor="w", padx=6)
        row = ttk.Frame(box)
        row.pack(fill="x", pady=2)
        self.btn_sweep = ttk.Button(row, text="▶ Rodar polar", command=self.start_sweep)
        self.btn_sweep.pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="■ Cancelar", command=self.cancel_sweep).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(box, text="Enviar polar para a pasta de seleção",
                   command=self.sweep_to_selection).pack(fill="x", **PADDING)
        self.sw_status = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.sw_status, foreground="#333333", wraplength=230,
                  justify="left", font=("Consolas", 8)).pack(fill="x", padx=6, pady=4)
        self._sweep_thread: Optional[threading.Thread] = None
        self._sweep_cancel = threading.Event()
        self._sweep_state: Dict[str, Any] = {}
        self.last_lbm_polar: Optional[Path] = None

    def _build_plots(self, parent: ttk.Frame) -> None:
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        nb = ttk.Notebook(parent)
        nb.grid(row=0, column=0, sticky="nsew")
        self.plot_tabs = nb

        f1 = ttk.Frame(nb)
        nb.add(f1, text="Painéis")
        self.fig_panel = Figure(figsize=(8, 6), dpi=100)
        self.canvas_panel = FigureCanvasTkAgg(self.fig_panel, master=f1)
        NavigationToolbar2Tk(self.canvas_panel, f1).update()
        self.canvas_panel.get_tk_widget().pack(fill="both", expand=True)

        f2 = ttk.Frame(nb)
        nb.add(f2, text="Túnel de vento")
        self.fig_lbm = Figure(figsize=(8, 6), dpi=100)
        gs = self.fig_lbm.add_gridspec(3, 1, height_ratios=[3.2, 1, 0.08], hspace=0.35)
        self.ax_field = self.fig_lbm.add_subplot(gs[0])
        self.ax_hist = self.fig_lbm.add_subplot(gs[1])
        self.canvas_lbm = FigureCanvasTkAgg(self.fig_lbm, master=f2)
        self.canvas_lbm.get_tk_widget().pack(fill="both", expand=True)

        f3 = ttk.Frame(nb)
        nb.add(f3, text="Polar LBM")
        self.fig_sweep = Figure(figsize=(8, 6), dpi=100)
        self.canvas_sweep = FigureCanvasTkAgg(self.fig_sweep, master=f3)
        NavigationToolbar2Tk(self.canvas_sweep, f3).update()
        self.canvas_sweep.get_tk_widget().pack(fill="both", expand=True)

    # ------------------------------------------------------------------ #
    # Perfil
    # ------------------------------------------------------------------ #
    def _selection_airfoils(self) -> Dict[str, Airfoil]:
        result = getattr(getattr(self.app, "selection_tab", None), "last_result", None)
        return dict(getattr(result, "airfoils", {}) or {})

    def refresh_profiles(self) -> None:
        """Lista os perfis da última seleção (vencedores primeiro)."""
        foils = self._selection_airfoils()
        result = getattr(self.app.selection_tab, "last_result", None)
        winners = list(getattr(result, "winners", []) or [])
        names = [n for n in winners if n in foils] + sorted(n for n in foils if n not in winners)
        self.profile_combo["values"] = names
        if not names:
            messagebox.showinfo("Perfis", "Rode a Seleção (Perfil 2D) ou abra um .dat.")
            return
        self.profile_var.set(names[0])
        self._load_from_combo()

    def _load_from_combo(self) -> None:
        foil = self._selection_airfoils().get(self.profile_var.get())
        if foil is not None:
            self.set_airfoil(foil)

    def _open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Abrir perfil", filetypes=[("Perfis", "*.dat *.txt *.csv"), ("Todos", "*.*")]
        )
        if not path:
            return
        try:
            foil = Airfoil.from_file(path)
            foil.validate(repair=True)
        except (GeometryError, OSError, ValueError) as exc:
            messagebox.showerror("Perfil", str(exc))
            return
        self.set_airfoil(foil)

    def _load_naca(self) -> None:
        try:
            self.set_airfoil(Airfoil.naca4(self.naca_var.get().strip()))
        except (GeometryError, ValueError) as exc:
            messagebox.showerror("NACA", str(exc))

    def set_airfoil(self, foil: Airfoil) -> None:
        """Define o perfil ativo e reinicia o túnel."""
        self.pause_tunnel()
        self.airfoil = foil
        with self._lock:
            self.tunnel = None
        try:
            t = foil.max_thickness() * 100
            c = foil.max_camber() * 100
            info = f"{foil.name}\nespessura {t:.1f}% · arqueamento {c:.1f}%"
        except Exception:  # pragma: no cover - informação acessória
            info = foil.name
        self.profile_info.set(info)
        self.run_panels()

    def _require_airfoil(self) -> bool:
        if self.airfoil is None:
            messagebox.showinfo("Perfil", "Carregue um perfil primeiro.")
            return False
        return True

    # ------------------------------------------------------------------ #
    # Painéis
    # ------------------------------------------------------------------ #
    def _solver(self) -> HessSmith:
        n = max(int(self.panel_n.get(160) or 160), 40)
        x, y = resample_for_panels(self.airfoil.x, self.airfoil.y, n)
        return HessSmith(x, y)

    def run_panels(self) -> None:
        if not self._require_airfoil():
            return
        alpha = float(self.panel_alpha.get(0.0) or 0.0)
        try:
            hs = self._solver()
            sol = hs.solve(alpha)
        except (ValueError, np.linalg.LinAlgError) as exc:
            messagebox.showerror("Painéis", f"Falha no método de painéis: {exc}")
            return
        fig = self.fig_panel
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.42)
        ax_cp = fig.add_subplot(gs[0])
        ax_f = fig.add_subplot(gs[1])

        up = sol.upper
        ax_cp.plot(sol.xc[up], -sol.cp[up], color=PALETTE[0], lw=1.8, label="extradorso")
        ax_cp.plot(sol.xc[~up], -sol.cp[~up], color=PALETTE[1], lw=1.8, ls="--", label="intradorso")
        ax_cp.set_xlabel("x/c")
        ax_cp.set_ylabel("−Cp")
        ax_cp.set_title(
            f"{self.airfoil.name} · α = {alpha:.1f}° · CL = {sol.cl:.3f} "
            f"(K-J {sol.cl_kj:.3f}) · CM¼ = {sol.cm_c4:.3f}", fontsize=10,
        )
        ax_cp.legend(loc="upper right")
        ax_cp.grid(alpha=0.25)

        gx, gy = np.meshgrid(np.linspace(-0.3, 1.3, 200), np.linspace(-0.4, 0.4, 100))
        u, v = hs.velocity_field(gx, gy, sol)
        speed = np.hypot(u, v)
        mesh = ax_f.pcolormesh(gx, gy, speed, cmap="viridis", shading="auto", vmin=0.0,
                               vmax=float(np.nanpercentile(speed, 99.5)))
        ax_f.streamplot(gx, gy, np.nan_to_num(u), np.nan_to_num(v), color="white",
                        linewidth=0.6, density=1.4, arrowsize=0.6)
        ax_f.fill(hs.x, hs.y, color="#333333", zorder=5)
        ax_f.set_aspect("equal")
        ax_f.set_xlim(-0.3, 1.3)
        ax_f.set_ylim(-0.4, 0.4)
        ax_f.set_title("|V|/V∞ e linhas de corrente (potencial)", fontsize=10)
        ax_f.grid(False)
        fig.colorbar(mesh, ax=ax_f, fraction=0.03, pad=0.01, shrink=0.9)
        self.canvas_panel.draw_idle()
        self.plot_tabs.select(0)

    def run_panel_polar(self) -> None:
        if not self._require_airfoil():
            return
        hs = self._solver()
        alphas = np.arange(-6.0, 14.01, 1.0)
        data = hs.polar(alphas)
        fig = self.fig_panel
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(data["alpha"], data["CL"], color=PALETTE[0], marker="o", ms=3, label="CL")
        ax2 = ax.twinx()
        ax2.plot(data["alpha"], data["CM"], color=PALETTE[1], marker="s", ms=3, ls="--", label="CM¼")
        slope = np.polyfit(data["alpha"], data["CL"], 1)
        a0 = -slope[1] / slope[0]
        ax.set_xlabel("α [°]")
        ax.set_ylabel("CL", color=PALETTE[0])
        ax2.set_ylabel("CM¼", color=PALETTE[1])
        ax.set_title(
            f"{self.airfoil.name} — polar invíscida · dCL/dα = {slope[0]:.4f}/° · "
            f"α(L=0) = {a0:.2f}°", fontsize=10,
        )
        ax.grid(alpha=0.25)
        self.canvas_panel.draw_idle()
        self.plot_tabs.select(0)

    # ------------------------------------------------------------------ #
    # Túnel de vento
    # ------------------------------------------------------------------ #
    def _alpha_changed(self) -> None:
        a = round(float(self.lbm_alpha.get()) * 2) / 2
        self.lbm_alpha_lbl.configure(text=f"{a:.1f}°")
        self._pending_alpha = a

    def _tunnel_spec(self) -> Dict[str, Any]:
        return {
            "mesh": MESH_LABELS[self.mesh_var.get()],
            "nx": max(int(self.lbm_nx.get(320) or 320), 80),
            "backend": {v: k for k, v in BACKEND_LABELS.items()}[self.backend_var.get()],
            "collision": COLLISION_LABELS[self.collision_var.get()],
            "sgs": SGS_LABELS[self.sgs_var.get()],
            "interpolated": bool(self.bouzidi_var.get()),
        }

    def _build_tunnel(self, spec: Dict[str, Any], re: float, alpha: float):
        xr, yr = resample_for_panels(self.airfoil.x, self.airfoil.y, 200)
        common = dict(alpha_deg=alpha, reynolds=re, backend=spec["backend"],
                      collision=spec["collision"], sgs=spec["sgs"],
                      interpolated=spec["interpolated"])
        if spec["mesh"] == "uniforme":
            return LBMWindTunnel(xr, yr, nx=spec["nx"], ny=spec["nx"] // 2, **common)
        chord, levels = REFINEMENT_PRESETS[spec["mesh"]]
        return LBMSolver(xr, yr, chord_cells=chord, n_levels=levels, **common)

    def _estimate(self) -> None:
        if not self._require_airfoil():
            return
        spec = self._tunnel_spec()
        re = float(self.lbm_re.get(3000) or 3000)
        try:
            t = self._build_tunnel(dict(spec, backend="numpy"), re, 0.0)
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("Túnel de vento", str(exc))
            return
        per_ft = t.work_per_step * t.chord_cells / t.u_in / t.fine_steps_per_step
        rates = {"numpy": 4e6, "numba": 3e7, "cupy": 1.5e9}
        rate = rates.get(spec["backend"] if spec["backend"] != "auto" else available_backends()[0], 3e7)
        warn = ""
        if re > t.resolvable_reynolds:
            warn = (f"\nA malha só resolve a camada limite até Re ≈ {t.resolvable_reynolds:,.0f}; "
                    "acima disso o LES vira Smagorinsky e o resultado é qualitativo.")
        self.lbm_estimate.set(
            f"{t.describe().rsplit('; motor', 1)[0]}\n{per_ft:.2e} atualizações por travessia da corda; 20 travessias "
            f"≈ {20 * per_ft / rate / 60:.0f} min (estimativa grosseira para "
            f"{spec['backend']})." + warn
        )

    def _ensure_tunnel(self) -> bool:
        if not self._require_airfoil():
            return False
        spec = self._tunnel_spec()
        re = float(self.lbm_re.get(3000) or 3000)
        with self._lock:
            t = self.tunnel
            if t is None or getattr(self, "_spec", None) != spec:
                try:
                    self.tunnel = self._build_tunnel(spec, re, round(self.lbm_alpha.get() * 2) / 2)
                except (ValueError, RuntimeError) as exc:
                    messagebox.showerror("Túnel de vento", str(exc))
                    return False
                self._spec = spec
                self._image = None
            elif abs(t.reynolds - re) > 1e-9:
                t.set_reynolds(re)
        return True

    def start_tunnel(self) -> None:
        if not self._ensure_tunnel():
            return
        self.plot_tabs.select(1)
        self._error = None
        self._steps_per_frame = max(int(self.lbm_steps.get(20) or 20), 1)
        self._running.set()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        if self.tunnel and self.tunnel.backend == "numba" and self.tunnel.steps_done == 0:
            self.lbm_info.set("Compilando o kernel numba (só na primeira vez)…")

    def pause_tunnel(self) -> None:
        self._running.clear()

    def reset_tunnel(self) -> None:
        with self._lock:
            if self.tunnel is not None:
                self.tunnel.reset()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._running.is_set():
                time.sleep(0.05)
                continue
            steps = self._steps_per_frame
            with self._lock:
                t = self.tunnel
                if t is None:
                    self._running.clear()
                    continue
                if self._pending_alpha is not None and abs(self._pending_alpha - t.alpha) > 1e-9:
                    t.set_alpha(self._pending_alpha)
                self._pending_alpha = None
                try:
                    t.step(steps)
                except FloatingPointError as exc:
                    self._error = str(exc)
                    self._running.clear()
                    continue
            time.sleep(0.001)

    def _refresh(self) -> None:
        try:
            self._steps_per_frame = max(int(self.lbm_steps.get(20) or 20), 1)
            if self._error:
                messagebox.showwarning("Túnel de vento", self._error)
                self._error = None
            # Redesenho adaptativo: o desenho segura a trava do túnel, então
            # na malha grande ele não pode ocupar mais que ~20% do tempo, senão
            # a GPU/CPU fica parada esperando a figura.
            now = time.time()
            if (self._running.is_set() and self.tunnel is not None
                    and now - getattr(self, "_last_draw", 0.0) >= 4.0 * getattr(self, "_draw_cost", 0.0)):
                self._draw_tunnel()
                self._draw_cost = time.time() - now
                self._last_draw = time.time()
        finally:
            self.after(FRAME_MS, self._refresh)

    def _draw_tunnel(self) -> None:
        key, cmap, vlim = FIELDS[self.field_var.get()]
        with self._lock:
            t = self.tunnel
            if t is None:
                return
            extent = lbm_view(t)
            data = t.render(key, extent, width=640 if t.n_levels == 1 else 900)
            outline = t.outline_chord
            boxes = t.level_extents()[1:]
            hist = np.array(t.history[-1500:]) if t.history else np.zeros((0, 3))
            stats = t.averaged()
            info = (t.tau, t.effective_reynolds, t.flow_through_times, t.alpha, t.backend,
                    t.sgs, t.resolvable_reynolds, t.describe())
        ax = self.ax_field
        if (self._image is None or self._image.get_array().shape != data.shape
                or getattr(self, "_img_key", None) != key):
            ax.clear()
            if vlim is None:
                vmin, vmax = (0.0, 1.8) if key == "speed" else (-2.5, 1.0)
            else:
                vmin, vmax = -vlim, vlim
            import matplotlib

            # Nós sólidos (NaN) na cor do perfil: sem pontos brancos na escadinha.
            cmap_obj = matplotlib.colormaps[cmap].with_extremes(bad="#444444")
            self._image = ax.imshow(data, origin="lower", cmap=cmap_obj, vmin=vmin, vmax=vmax,
                                    interpolation="bilinear", aspect="equal", extent=extent)
            (self._outline_line,) = ax.fill(*outline, color="#444444", zorder=3)
            self._box_lines = []
            for x0, x1, y0, y1 in boxes:
                (ln,) = ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="white",
                                lw=0.5, ls=":", alpha=0.7)
                self._box_lines.append(ln)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.grid(False)
            self._img_key = key
        else:
            self._image.set_data(data)
            self._outline_line.set_xy(np.column_stack(outline))
        for ln in getattr(self, "_box_lines", []):
            ln.set_visible(bool(self.levels_var.get()))
        tau, re_eff, ftt, alpha, backend, sgs, re_res, desc = info
        ax.set_title(f"{self.airfoil.name if self.airfoil else ''} · α = {alpha:.1f}° · "
                     f"{self.field_var.get()}", fontsize=10)

        axh = self.ax_hist
        axh.clear()
        if hist.shape[0] > 1:
            axh.plot(hist[:, 0], hist[:, 1], color=PALETTE[0], lw=1.2, label="CL")
            axh.plot(hist[:, 0], hist[:, 2], color=PALETTE[1], lw=1.2, ls="--", label="CD")
            if np.isfinite(stats["cl"]):
                axh.axhline(stats["cl"], color=PALETTE[0], lw=0.8, ls=":")
                axh.axhline(stats["cd"], color=PALETTE[1], lw=0.8, ls=":")
            axh.legend(loc="upper left", ncol=2, fontsize=8)
        axh.set_xlabel("travessias da corda (t·U/c)")
        axh.grid(alpha=0.25)
        self.canvas_lbm.draw_idle()

        if stats["periodic"]:
            regime = f"periódico, St = {stats['strouhal']:.2f} (f·c/U)"
        elif np.isfinite(stats["cl"]):
            regime = "estacionário"
        else:
            regime = "transitório"
        state = "convergido" if stats["converged"] else "ainda variando"
        requested = float(self.lbm_re.get(0) or 0)
        warn = ""
        if re_eff < requested * 0.98:
            warn += f"\nRe limitado pela malha: τ no mínimo ({tau:.5f})."
        if requested > re_res:
            warn += f"\nCamada limite resolvida só até Re ≈ {re_res:,.0f}: qualitativo."
        self.lbm_info.set(
            f"{desc}\nτ fino = {tau:.5f}  Re efetivo = {re_eff:,.0f}  LES {sgs}\n"
            f"t·U/c = {ftt:.2f}  motor = {backend}\n"
            f"CL ≈ {stats['cl']:.3f}  CD ≈ {stats['cd']:.3f}\n"
            f"regime {regime}; média {state}" + warn
        )

    # ------------------------------------------------------------------ #
    # Verificação cruzada
    # ------------------------------------------------------------------ #
    def run_crosscheck(self) -> None:
        from flow.crosscheck import crosscheck_folder
        from xfoil.geometry import load_airfoil_folder
        from xfoil.runner import XfoilNotFoundError, find_xfoil

        folder = filedialog.askdirectory(title="Pasta de perfis a verificar")
        if not folder:
            return
        try:
            executable = find_xfoil(self.app.app_config.xfoil.executable)
        except XfoilNotFoundError:
            executable = None
        airfoils, failures = load_airfoil_folder(folder, deduplicate=False)
        if not airfoils:
            messagebox.showinfo("Verificação", "Nenhum perfil legível na pasta.")
            return
        state: Dict[str, Any] = {"done": None, "progress": (0, len(airfoils), "")}

        def work() -> None:
            state["done"] = crosscheck_folder(
                airfoils, executable,
                progress=lambda k, n, name: state.__setitem__("progress", (k, n, name)),
            )

        threading.Thread(target=work, daemon=True).start()

        def poll() -> None:
            k, n, name = state["progress"]
            self.chk_status.set(f"{k}/{n} {name}" + ("" if executable else " (sem XFOIL)"))
            if state["done"] is None:
                self.after(150, poll)
                return
            results = state["done"]
            bad = sum(not r.ok for r in results)
            self.chk_status.set(f"{len(results) - bad} OK, {bad} a verificar"
                                + ("" if executable else " (XFOIL não encontrado)"))
            self._show_crosscheck(results, failures)

        poll()

    def _show_crosscheck(self, results, failures) -> None:
        top = tk.Toplevel(self)
        top.title("Verificação de geometrias")
        top.geometry("1000x420")
        cols = ("perfil", "situação", "ΔCL rms", "dCL/dα", "ΔCM", "quina", "ruído", "problemas")
        tree = ttk.Treeview(top, columns=cols, show="headings")
        widths = (150, 80, 70, 70, 60, 60, 70, 420)
        for c, w in zip(cols, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="w" if c in ("perfil", "problemas") else "center")

        def fmt(v: float, spec: str) -> str:
            return format(v, spec) if np.isfinite(v) else "—"

        for r in results:
            tree.insert("", "end", values=(
                r.name, "OK" if r.ok else "VERIFICAR", fmt(r.cl_rms, ".3f"),
                fmt(r.slope_ratio, ".3f"), fmt(r.cm_diff, ".3f"), fmt(r.max_kink_deg, ".0f"),
                fmt(r.noise, ".1e"), "; ".join(r.issues),
            ))
        for name, reason in failures:
            tree.insert("", "end", values=(name, "ILEGÍVEL", "", "", "", "", "", reason))
        tree.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ #
    # Polar LBM (varredura em várias GPUs)
    # ------------------------------------------------------------------ #
    def start_sweep(self) -> None:
        from flow.lbm_sweep import alpha_range, parse_devices, run_sweep

        if not self._require_airfoil():
            return
        if self._sweep_thread is not None and self._sweep_thread.is_alive():
            messagebox.showinfo("Polar LBM", "Já há uma varredura rodando.")
            return
        try:
            alphas = alpha_range(float(self.sw_a0.get(-2.0)), float(self.sw_a1.get(12.0)),
                                 float(self.sw_da.get(2.0)))
            devices = parse_devices(str(self.sw_devices.get("todas") or "todas"))
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Polar LBM", str(exc))
            return
        spec = self._tunnel_spec()
        spec.pop("backend", None)
        if spec["mesh"] == "uniforme" and not messagebox.askyesno(
                "Polar LBM",
                "A malha Uniforme tem só ~1,4 corda de altura entre as paredes do túnel: o "
                "bloqueio aumenta CL e CD, cada vez mais com o α (em 12° a área frontal ocupa "
                "~20% da seção). Para números, use uma malha Refinada (4 cordas de altura).\n\n"
                "Rodar assim mesmo?"):
            return
        re = float(self.lbm_re.get(3000) or 3000)
        max_ft = max(float(self.sw_ft.get(20.0) or 20.0), 0.5)
        foil = self.airfoil
        xr, yr = resample_for_panels(foil.x, foil.y, 200)
        out = Path(self.app.app_config.runtime.outputs_dir)
        snaps = out / "plots" / "lbm_sweep" / foil.name if self.sw_snap.get() else None
        devices = devices[:len(alphas)]
        state: Dict[str, Any] = {"devices": {d: "aguardando" for d in devices}, "done": 0,
                                 "total": len(alphas), "points": None, "error": None,
                                 "name": foil.name, "re": re, "t0": time.time()}
        self._sweep_state = state
        self._sweep_cancel.clear()

        def progress(event: str, dev: str, alpha, data) -> None:
            if event == "start":
                state["devices"][dev] = f"α {alpha:+.1f}° iniciando"
            elif event == "progress":
                done, total, cl, cd = data
                state["devices"][dev] = f"α {alpha:+.1f}° {done:4.1f}/{total:g}  CL {cl:.3f}"
            elif event in ("done", "diverged", "error"):
                state["done"] += 1
                state["devices"][dev] = f"α {alpha:+.1f}° {data.status} ({data.seconds / 60:.1f} min)"
            elif event == "fatal":
                state["devices"][dev] = f"falhou: {data}"

        def work() -> None:
            try:
                state["points"] = run_sweep(xr, yr, alphas, re, spec, devices, max_ft, name=foil.name,
                                            snapshot_dir=snaps, progress=progress,
                                            cancelled=self._sweep_cancel.is_set)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Varredura LBM falhou")
                state["error"] = f"{type(exc).__name__}: {exc}"

        self.btn_sweep.configure(state="disabled")
        self._sweep_thread = threading.Thread(target=work, daemon=True)
        self._sweep_thread.start()
        self.after(300, self._poll_sweep)

    def cancel_sweep(self) -> None:
        self._sweep_cancel.set()

    def _poll_sweep(self) -> None:
        from flow.lbm_sweep import device_label, save_sweep

        st = self._sweep_state
        el = (time.time() - st.get("t0", time.time())) / 60
        lines = [f"{st.get('done', 0)}/{st.get('total', 0)} ângulos · {el:.1f} min"]
        lines += [f"{device_label(d).split(' (')[0]}: {txt}" for d, txt in st.get("devices", {}).items()]
        self.sw_status.set("\n".join(lines))
        if self._sweep_thread is not None and self._sweep_thread.is_alive():
            self.after(500, self._poll_sweep)
            return
        self.btn_sweep.configure(state="normal")
        if st.get("error"):
            messagebox.showerror("Polar LBM", st["error"])
            return
        points = st.get("points") or []
        if not points:
            return
        folder = Path(self.app.app_config.runtime.outputs_dir) / "coefficients"
        if any(p.usable for p in points):
            self.last_lbm_polar = save_sweep(points, st["name"], st["re"], folder)
            lines.append(f"Polar: {self.last_lbm_polar}")
            self.sw_status.set("\n".join(lines))
        self._draw_sweep(points, st["name"], st["re"])

    def _draw_sweep(self, points, name: str, re: float) -> None:
        fig = self.fig_sweep
        fig.clear()
        ax1, ax2 = fig.subplots(1, 2)
        ok = [p for p in points if p.usable]
        a = np.array([p.alpha for p in ok])
        cl = np.array([p.cl for p in ok])
        cd = np.array([p.cd for p in ok])
        conv = np.array([p.converged for p in ok], dtype=bool)
        if a.size:
            ax1.plot(a, cl, color=PALETTE[0], lw=1, alpha=0.6)
            ax2.plot(cd, cl, color=PALETTE[0], lw=1, alpha=0.6)
            for mask, mk, col, lab in ((conv, "o", PALETTE[0], "convergido"),
                                       (~conv, "x", PALETTE[1], "não convergido")):
                if np.any(mask):
                    ax1.plot(a[mask], cl[mask], mk, color=col, ms=6, label=lab)
                    ax2.plot(cd[mask], cl[mask], mk, color=col, ms=6)
            ax1.legend(fontsize=8)
        ax1.set_xlabel("α [°]")
        ax1.set_ylabel("CL")
        ax2.set_xlabel("CD")
        ax2.set_ylabel("CL")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.25)
        bad = [p for p in points if not p.usable]
        title = f"{name} · LBM-LES 2D · Re = {re:,.0f}".replace(",", ".")
        if bad:
            title += "\n" + ", ".join(f"α={p.alpha:g}°: {p.status}" for p in bad)
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        self.canvas_sweep.draw_idle()
        self.plot_tabs.select(2)

    def sweep_to_selection(self) -> None:
        import shutil

        if self.last_lbm_polar is None:
            messagebox.showinfo("Polar LBM", "Rode uma polar primeiro.")
            return
        target = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.last_lbm_polar, target / self.last_lbm_polar.name)
        messagebox.showinfo("Polar LBM", f"Copiada para {target}. Entra na próxima seleção.")

    def save_frame(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Salvar quadro", defaultextension=".png", filetypes=[("PNG", "*.png")]
        )
        if path:
            self.fig_lbm.savefig(path, dpi=150, bbox_inches="tight")

    def shutdown(self) -> None:
        """Encerra a thread do túnel (chamado ao fechar a janela)."""
        self._stop.set()
        self._running.clear()
        self._sweep_cancel.set()

    # Compatibilidade com o laço de configuração da janela principal.
    def load_from_config(self, config: Any) -> None:  # noqa: D401
        """Esta aba não persiste campos na configuração."""

    def apply_to_config(self, config: Any) -> None:
        """Esta aba não persiste campos na configuração."""

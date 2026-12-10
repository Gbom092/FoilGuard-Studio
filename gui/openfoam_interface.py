"""Aba 8 — CFD RANS com o OpenFOAM (k-ω SST γ-Reθ).

Gera a malha em C, roda os ângulos em paralelo no WSL (Windows) ou nativo
(Linux), mostra a polar e a grava como ``coef_<perfil>_Re<Re>.txt``, pronta
para entrar na seleção.
"""

from __future__ import annotations

import queue
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from flow.openfoam import (
    CaseSettings, MeshSettings, PolarPoint, check_openfoam, run_polar, save_polar,
)
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
from plots.style import PALETTE
from xfoil.geometry import Airfoil, GeometryError

MESHES = {
    "Normal (~44 mil células)": MeshSettings(),
    "Fina (~100 mil células)": MeshSettings(n_surface=220, n_wake=80, n_normal=150),
}


class OpenFoamTab(ttk.Frame):
    """Polares RANS pelo OpenFOAM."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        self.app = app
        self.airfoil: Optional[Airfoil] = None
        self.points: List[PolarPoint] = []
        self.last_polar: Optional[Path] = None
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._build()
        self.after(200, self._poll)

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        ttk.Label(self, text="CFD RANS com transição (OpenFOAM, k-ω SST γ-Reθ)",
                  font=("", 12, "bold")).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 2))
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        left = ScrollableFrame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=1)
        paned.add(right, weight=3)
        p = left.inner

        box = ttk.LabelFrame(p, text="Perfil")
        box.pack(fill="x", padx=6, pady=6)
        self.profile_var = tk.StringVar()
        self.combo = ttk.Combobox(box, textvariable=self.profile_var, state="readonly")
        self.combo.pack(fill="x", **PADDING)
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._pick())
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Button(row, text="Perfis da seleção", command=self._from_selection).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="Abrir .dat…", command=self._open).pack(side="left", expand=True, fill="x", padx=2)
        self.info = tk.StringVar(value="Nenhum perfil.")
        ttk.Label(box, textvariable=self.info, foreground="#555555").pack(anchor="w", padx=6)

        box = ttk.LabelFrame(p, text="Caso")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.re = LabeledEntry(g, "Reynolds", 200000, width=10)
        self.a0 = LabeledEntry(g, "α inicial [°]", -2, width=6)
        self.a1 = LabeledEntry(g, "α final [°]", 14, width=6)
        self.da = LabeledEntry(g, "Passo [°]", 2, width=6)
        self.iters = LabeledEntry(g, "Iterações máx.", 4000, "int", width=8)
        self.tu = LabeledEntry(g, "Turbulência [%]", 0.1, width=6,
                               tooltip="Túnel de vento ~0,05–0,1%; ar livre com rajada ~0,5–1%.")
        self.workers = LabeledEntry(g, "Ângulos em paralelo", 2, "int", width=6,
                                    tooltip="Cada ângulo usa um núcleo.")
        for i, w in enumerate((self.re, self.a0, self.a1, self.da, self.iters, self.tu, self.workers)):
            w.grid(row=i, column=0, sticky="w")
        self.model = tk.StringVar(value="kOmegaSSTLM")
        ttk.Label(box, text="Modelo").pack(anchor="w", padx=6)
        ttk.Combobox(box, textvariable=self.model, values=["kOmegaSSTLM", "kOmegaSST"],
                     state="readonly").pack(fill="x", padx=6)
        self.mesh = tk.StringVar(value=list(MESHES)[0])
        ttk.Label(box, text="Malha").pack(anchor="w", padx=6)
        ttk.Combobox(box, textvariable=self.mesh, values=list(MESHES), state="readonly").pack(fill="x", padx=6)

        box = ttk.LabelFrame(p, text="OpenFOAM")
        box.pack(fill="x", padx=6, pady=6)
        self.launcher = tk.StringVar(value="auto")
        ttk.Label(box, text="Execução").pack(anchor="w", padx=6)
        ttk.Combobox(box, textvariable=self.launcher, values=["auto", "wsl", "native"],
                     state="readonly").pack(fill="x", padx=6)
        self.bashrc = LabeledEntry(box, "etc/bashrc (opcional)", "", "str", width=22)
        self.bashrc.pack(fill="x")
        ttk.Button(box, text="Verificar instalação", command=self._check).pack(fill="x", **PADDING)
        self.status = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.status, foreground="#333333", wraplength=230,
                  justify="left", font=("", 8)).pack(fill="x", padx=6)
        ttk.Label(
            box, text="Windows: instale o WSL (wsl --install) e, dentro dele, o OpenFOAM "
                      "(Ubuntu 22.04: sudo apt install openfoam, versão v1912, a testada).",
            foreground="#666666", wraplength=230, justify="left", font=("", 8),
        ).pack(fill="x", padx=6)

        row = ttk.Frame(p)
        row.pack(fill="x", padx=6, pady=6)
        self.btn_run = ttk.Button(row, text="▶ Rodar polar", command=self.start)
        self.btn_run.pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="■ Cancelar", command=self._cancel.set).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(p, text="Enviar polar para a pasta de seleção", command=self.to_selection).pack(fill="x", padx=8, pady=2)

        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        self.fig = Figure(figsize=(8, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.log = tk.Text(right, height=10, font=("Consolas", 9))
        self.log.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

    # ------------------------------------------------------------------ #
    def _selection_airfoils(self) -> Dict[str, Airfoil]:
        result = getattr(getattr(self.app, "selection_tab", None), "last_result", None)
        return dict(getattr(result, "airfoils", {}) or {})

    def _from_selection(self) -> None:
        foils = self._selection_airfoils()
        result = getattr(self.app.selection_tab, "last_result", None)
        winners = list(getattr(result, "winners", []) or [])
        names = [n for n in winners if n in foils] + sorted(n for n in foils if n not in winners)
        self.combo["values"] = names
        if names:
            self.profile_var.set(names[0])
            self._pick()
        else:
            messagebox.showinfo("Perfis", "Rode a seleção (aba 1) ou abra um .dat.")

    def _pick(self) -> None:
        foil = self._selection_airfoils().get(self.profile_var.get())
        if foil is not None:
            self.airfoil = foil
            self.info.set(foil.name)

    def _open(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Perfis", "*.dat *.txt"), ("Todos", "*.*")])
        if not path:
            return
        try:
            foil = Airfoil.from_file(path)
            foil.validate(repair=True)
        except (GeometryError, OSError, ValueError) as exc:
            messagebox.showerror("Perfil", str(exc))
            return
        self.airfoil = foil
        self.profile_var.set(foil.name)
        self.info.set(foil.name)

    def _check(self) -> None:
        self.status.set("Verificando…")
        self.update_idletasks()
        ok, msg = check_openfoam(self.launcher.get(), self.bashrc.get("") or None)
        self.status.set(("✔ " if ok else "✘ ") + msg)

    def _write(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self.airfoil is None:
            messagebox.showinfo("OpenFOAM", "Escolha um perfil.")
            return
        if self._thread and self._thread.is_alive():
            return
        try:
            a0, a1, da = float(self.a0.get()), float(self.a1.get()), float(self.da.get())
            alphas = list(np.round(np.arange(a0, a1 + 0.5 * da, da), 4))
            cs = CaseSettings(reynolds=float(self.re.get()), model=self.model.get(),
                              turbulence_intensity=float(self.tu.get()) / 100.0,
                              iterations=int(self.iters.get()))
        except (TypeError, ValueError):
            messagebox.showerror("OpenFOAM", "Valores inválidos.")
            return
        self._cancel.clear()
        self.btn_run.state(["disabled"])
        foil = self.airfoil
        workdir = Path(self.app.app_config.flow.openfoam_workdir)
        ms = MESHES[self.mesh.get()]
        workers = int(self.workers.get(2) or 2)
        launcher, bashrc = self.launcher.get(), (self.bashrc.get("") or None)
        outputs = Path(self.app.app_config.runtime.outputs_dir) / "coefficients"

        def work() -> None:
            try:
                pts = run_polar(foil.x, foil.y, foil.name, alphas, workdir, cs, ms, workers=workers,
                                launcher=launcher, bashrc=bashrc,
                                message=lambda m: self._queue.put(("msg", m)),
                                cancelled=self._cancel.is_set)
                path = save_polar(pts, foil.name, cs.reynolds, outputs, model=cs.model)
                self._queue.put(("done", (pts, path, cs.reynolds)))
            except Exception as exc:  # noqa: BLE001 - relatado na interface
                self._queue.put(("error", str(exc)))

        self._write(f"— {foil.name}: {len(alphas)} ângulos, Re = {cs.reynolds:,.0f}, {cs.model}")
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "msg":
                    self._write(payload)
                elif kind == "error":
                    self._write("ERRO: " + payload)
                    messagebox.showerror("OpenFOAM", payload)
                    self.btn_run.state(["!disabled"])
                elif kind == "done":
                    pts, path, re = payload
                    self.points, self.last_polar = pts, path
                    self._write(f"Polar gravada em {path}")
                    self._plot(pts, re)
                    self.btn_run.state(["!disabled"])
        except queue.Empty:
            pass
        self.after(300, self._poll)

    def _plot(self, pts: List[PolarPoint], re: float) -> None:
        self.fig.clear()
        a = np.array([p.alpha for p in pts])
        cl = np.array([p.cl for p in pts])
        cd = np.array([p.cd for p in pts])
        ok = np.array([p.status in ("convergiu", "limite de iterações") for p in pts])
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        ax1.plot(a[ok], cl[ok], color=PALETTE[0], marker="o", ms=4, label="convergido")
        ax2.plot(cd[ok], cl[ok], color=PALETTE[0], marker="o", ms=4)
        if np.any(~ok):
            ax1.plot(a[~ok], cl[~ok], color=PALETTE[1], marker="x", ls="none", ms=6,
                     label="oscilante / não convergido")
            ax2.plot(cd[~ok], cl[~ok], color=PALETTE[1], marker="x", ls="none", ms=6)
        ax1.set_xlabel("α [°]")
        ax1.set_ylabel("CL")
        ax2.set_xlabel("CD")
        ax2.set_ylabel("CL")
        ax1.legend(fontsize=8)
        for ax in (ax1, ax2):
            ax.grid(alpha=0.25)
        self.fig.suptitle(f"{self.profile_var.get()} · Re = {re:,.0f} · RANS".replace(",", "."), fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def to_selection(self) -> None:
        if self.last_polar is None:
            messagebox.showinfo("Polar", "Rode uma polar primeiro.")
            return
        target = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.last_polar, target / self.last_polar.name)
        messagebox.showinfo("Polar", f"Copiada para {target}. Entra na próxima seleção.")

    # Compatibilidade com a janela principal.
    def load_from_config(self, config: Any) -> None:
        fl = config.flow
        self.launcher.set(fl.openfoam_launcher)
        self.bashrc.set(fl.openfoam_bashrc or "")
        self.workers.set(fl.openfoam_workers)
        self.iters.set(fl.openfoam_iterations)
        self.model.set(fl.openfoam_model)
        self.tu.set(fl.openfoam_turbulence * 100.0)

    def apply_to_config(self, config: Any) -> None:
        fl = config.flow
        fl.openfoam_launcher = self.launcher.get()
        fl.openfoam_bashrc = self.bashrc.get("") or None
        fl.openfoam_workers = int(self.workers.get(fl.openfoam_workers) or fl.openfoam_workers)
        fl.openfoam_iterations = int(self.iters.get(fl.openfoam_iterations) or fl.openfoam_iterations)
        fl.openfoam_model = self.model.get()
        tu = self.tu.get(None)
        if tu is not None:
            fl.openfoam_turbulence = float(tu) / 100.0

    def shutdown(self) -> None:
        self._cancel.set()

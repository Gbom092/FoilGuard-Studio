"""Aba 8 — CFD RANS com o OpenFOAM (k-ω SST γ-Reθ).

Gera a malha em C, roda os ângulos em paralelo no WSL (Windows) ou nativo
(Linux), mostra a polar e a grava como ``coef_<perfil>_Re<Re>.txt``, pronta
para entrar na seleção.
"""

from __future__ import annotations

import math
import queue
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from flow.openfoam import (
    CaseSettings, MeshSettings, PolarPoint, check_openfoam, run_polar, save_polar,
    stop_all_solvers, stop_orphans,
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
        self.auto_stop = tk.BooleanVar(value=True)
        chk = ttk.Checkbutton(g, text="Parar quando a média estabilizar", variable=self.auto_stop)
        chk.grid(row=7, column=0, sticky="w", padx=4)
        try:
            from gui.widgets import _attach_tooltip
            _attach_tooltip(chk, "Cada ângulo para quando a média de CL (±1,5%) e de CD (±3%) das últimas "
                         "400 iterações bate com a das 400 anteriores (mínimo 800 iterações). "
                         "Iterações máx. vira só o teto.")
        except Exception:  # noqa: BLE001
            pass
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
        ttk.Button(p, text="Encerrar simpleFoam esquecidos no WSL", command=self._kill_orphans).pack(
            fill="x", padx=8, pady=2)
        ttk.Button(p, text="Enviar polar para a pasta de seleção", command=self.to_selection).pack(fill="x", padx=8, pady=2)

        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        self.fig = Figure(figsize=(8, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        bottom = ttk.Notebook(right)
        bottom.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self._bottom = bottom
        self._build_progress(bottom)
        self._build_fields_tab(bottom)
        log_frame = ttk.Frame(bottom)
        bottom.add(log_frame, text="Log")
        self.log = tk.Text(log_frame, height=10, font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ #
    # Progresso por ângulo
    # ------------------------------------------------------------------ #
    def _build_progress(self, nb: ttk.Notebook) -> None:
        frame = ttk.Frame(nb)
        nb.add(frame, text="Progresso por ângulo")
        self.prog_summary = tk.StringVar(value="Nenhuma polar rodando.")
        ttk.Label(frame, textvariable=self.prog_summary, font=("", 9, "bold")).pack(anchor="w", padx=4, pady=2)
        holder = ttk.Frame(frame)
        holder.pack(fill="both", expand=True)
        canvas = tk.Canvas(holder, highlightthickness=0, height=170)
        sb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        self.prog_rows_frame = ttk.Frame(canvas)
        self.prog_rows_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.prog_rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._prog_rows: Dict[float, Dict[str, Any]] = {}
        self._prog_t0 = 0.0

    # ------------------------------------------------------------------ #
    # Campos salvos (cenários de cada ângulo)
    # ------------------------------------------------------------------ #
    def _build_fields_tab(self, nb: ttk.Notebook) -> None:
        frame = ttk.Frame(nb)
        nb.add(frame, text="Campos")
        bar = ttk.Frame(frame)
        bar.pack(fill="x", padx=4, pady=2)
        ttk.Label(bar, text="Caso:").pack(side="left")
        self.field_case = tk.StringVar()
        self.field_combo = ttk.Combobox(bar, textvariable=self.field_case, state="readonly", width=42)
        self.field_combo.pack(side="left", padx=4)
        self.field_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_fields())
        ttk.Button(bar, text="Atualizar", command=self._scan_cases).pack(side="left", padx=2)
        ttk.Button(bar, text="Ampliar…", command=self._fields_window).pack(side="left", padx=2)
        ttk.Button(bar, text="Abrir pasta do caso", command=self._open_case_folder).pack(side="left", padx=2)
        ttk.Label(frame, text="Cada ângulo é salvo em outputs/openfoam/<perfil>_Re<Re>/a±αα.αα com a "
                              "malha, o último instante e um case.foam: abra o case.foam no ParaView "
                              "para linhas de corrente, cortes e outros campos.",
                  foreground="#555555", font=("", 8), wraplength=900, justify="left").pack(anchor="w", padx=4)
        self.fields_holder = ttk.Frame(frame)
        self.fields_holder.pack(fill="both", expand=True)
        self._field_canvas = None
        self._cases: Dict[str, Path] = {}
        self.after(500, self._scan_cases)

    def _cases_root(self) -> Path:
        return Path(self.app.app_config.runtime.outputs_dir) / "openfoam"

    def _scan_cases(self) -> None:
        cases: Dict[str, Path] = {}
        root = self._cases_root()
        if root.is_dir():
            for foam in sorted(root.glob("*/a*/case.foam")):
                case = foam.parent
                cases[f"{case.parent.name} / {case.name}"] = case
        self._cases = cases
        self.field_combo.configure(values=list(cases))
        if cases and self.field_case.get() not in cases:
            self.field_case.set(list(cases)[-1])

    @staticmethod
    def _alpha_of(case: Path) -> float:
        try:
            return float(case.name[1:])
        except ValueError:
            return 0.0

    def _show_fields(self) -> None:
        from flow.openfoam import build_rans_fields_figure

        case = self._cases.get(self.field_case.get())
        if case is None:
            return
        try:
            fig = build_rans_fields_figure(case, self._alpha_of(case), case.parent.name)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Campos", f"Não deu para ler o caso: {exc}")
            return
        fig.set_size_inches(10, 2.9)
        fig.suptitle(f"{case.parent.name}  α = {self._alpha_of(case):+.1f}°  (Ampliar… para ver em "
                     "tamanho grande)", fontsize=8)
        for ax in fig.axes:
            ax.title.set_fontsize(8)
            ax.tick_params(labelsize=7)
        fig.subplots_adjust(left=0.05, right=0.97, top=0.80, bottom=0.16, wspace=0.25)
        if self._field_canvas is not None:
            self._field_canvas.get_tk_widget().destroy()
        self._field_canvas = FigureCanvasTkAgg(fig, master=self.fields_holder)
        self._field_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._field_canvas.draw()

    def _fields_window(self) -> None:
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

        from flow.openfoam import build_rans_fields_figure

        case = self._cases.get(self.field_case.get())
        if case is None:
            messagebox.showinfo("Campos", "Escolha um caso.")
            return
        top = tk.Toplevel(self)
        top.title(f"Campos: {self.field_case.get()}")
        top.geometry("1500x520")
        fig = build_rans_fields_figure(case, self._alpha_of(case), case.parent.name)
        canvas = FigureCanvasTkAgg(fig, master=top)
        NavigationToolbar2Tk(canvas, top).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def _open_case_folder(self) -> None:
        import os
        import subprocess
        import sys

        case = self._cases.get(self.field_case.get())
        if case is None:
            return
        if sys.platform.startswith("win"):
            os.startfile(str(case))  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(case)])

    _STATE_COLORS = {"na fila": "#777777", "preparando": "#0072B2", "rodando": "#0072B2",
                     "convergiu": "#009E73", "média estável": "#009E73",
                     "limite de iterações": "#7A5C00",
                     "oscilante": "#CC79A7", "falhou": "#D55E00", "cancelado": "#777777"}

    def _reset_progress(self, alphas, max_it: int) -> None:
        for child in self.prog_rows_frame.winfo_children():
            child.destroy()
        self._prog_rows = {}
        self._prog_t0 = time.time()
        for i, a in enumerate(alphas):
            a = float(a)
            ttk.Label(self.prog_rows_frame, text=f"α {a:+5.1f}°", font=("Consolas", 9)).grid(
                row=i, column=0, sticky="w", padx=(4, 6))
            bar = ttk.Progressbar(self.prog_rows_frame, length=180, maximum=max(int(max_it), 1))
            bar.grid(row=i, column=1, padx=4, pady=1)
            state = tk.Label(self.prog_rows_frame, text="na fila", width=17, anchor="w",
                             font=("", 8, "bold"), fg=self._STATE_COLORS["na fila"])
            state.grid(row=i, column=2, sticky="w")
            info = tk.Label(self.prog_rows_frame, text="", anchor="w", font=("Consolas", 8))
            info.grid(row=i, column=3, sticky="w", padx=4)
            self._prog_rows[a] = {"bar": bar, "state": state, "info": info, "final": False}
        self._bottom.select(0)
        self._update_summary()

    @staticmethod
    def _fmt_time(sec) -> str:
        try:
            sec = float(sec)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(sec):
            return "—"
        m, s = divmod(int(round(sec)), 60)
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")

    def _on_progress(self, alpha: float, info: Dict[str, Any]) -> None:
        row = self._prog_rows.get(float(alpha))
        if row is None:
            return
        state = str(info.get("state", ""))
        key = "falhou" if state.startswith("falhou") else state
        row["state"].configure(text=state[:22], fg=self._STATE_COLORS.get(key, "#333333"))
        it = int(info.get("iteration") or 0)
        mx = int(info.get("max_iterations") or row["bar"]["maximum"])
        row["bar"].configure(maximum=max(mx, 1), value=min(it, mx))
        res = info.get("residuals") or {}
        cl = info.get("cl")
        parts = []
        if key == "rodando":
            parts.append(f"{it}/{mx}")
            parts.append(self._fmt_time(info.get("elapsed")))
            eta = info.get("eta")
            if eta is not None and math.isfinite(float(eta)):
                parts.append(f"faltam ≤{self._fmt_time(eta)}")
            if res:
                worst = max(res, key=res.get)
                target = (info.get("residual_targets") or {}).get(worst)
                parts.append(f"resíduo máx. {res[worst]:.1e} ({worst}"
                             + (f", alvo {target:.0e})" if target else ")"))
            if cl is not None and math.isfinite(float(cl)):
                parts.append(f"CL {float(cl):.4f} (it {info.get('cl_iteration')})")
            if info.get("stopping"):
                parts.append("média estável, gravando")
        elif key in ("convergiu", "média estável", "limite de iterações", "oscilante"):
            row["final"] = True
            row["bar"].configure(value=mx)
            p = info.get("point")
            parts.append(f"{it} it")
            if p is not None:
                parts.append(f"CL {p.cl:.4f}  CD {p.cd:.5f}  CM {p.cm:.4f}")
                if key in ("oscilante", "média estável"):
                    parts.append(f"σ(CL) {p.cl_std:.3f}")
            parts.append(self._fmt_time(info.get("elapsed")))
        elif key in ("falhou", "cancelado"):
            row["final"] = True
            err = info.get("error") or ""
            parts.append(str(err)[:90] if err else "veja a aba Log")
        row["info"].configure(text="  ·  ".join(parts))
        self._update_summary()

    def _update_summary(self) -> None:
        rows = self._prog_rows.values()
        if not rows:
            return
        done = sum(1 for r in rows if r["final"])
        running = sum(1 for r in rows if r["state"].cget("text") == "rodando")
        queued = sum(1 for r in rows if r["state"].cget("text") == "na fila")
        el = self._fmt_time(time.time() - self._prog_t0)
        self.prog_summary.set(f"{done}/{len(self._prog_rows)} concluídos · {running} rodando · "
                              f"{queued} na fila · {el}")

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
                              iterations=int(self.iters.get()),
                              auto_stop=bool(self.auto_stop.get()))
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
        export_dir = Path(self.app.app_config.runtime.outputs_dir) / "openfoam"

        def work() -> None:
            try:
                pts = run_polar(foil.x, foil.y, foil.name, alphas, workdir, cs, ms, workers=workers,
                                launcher=launcher, bashrc=bashrc,
                                message=lambda m: self._queue.put(("msg", m)),
                                cancelled=self._cancel.is_set,
                                progress=lambda a, info: self._queue.put(("prog", (a, info))),
                                export_dir=export_dir)
                path = save_polar(pts, foil.name, cs.reynolds, outputs, model=cs.model)
                self._queue.put(("done", (pts, path, cs.reynolds)))
            except Exception as exc:  # noqa: BLE001 - relatado na interface
                self._queue.put(("error", str(exc)))

        self._write(f"— {foil.name}: {len(alphas)} ângulos, Re = {cs.reynolds:,.0f}, {cs.model}")
        self._reset_progress(alphas, cs.iterations)
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "msg":
                    self._write(payload)
                elif kind == "prog":
                    self._on_progress(*payload)
                elif kind == "error":
                    self._write("ERRO: " + payload)
                    messagebox.showerror("OpenFOAM", payload)
                    self.btn_run.state(["!disabled"])
                elif kind == "done":
                    pts, path, re = payload
                    self.points = pts
                    if path is None:
                        self._write("Nenhum ângulo deu resultado: polar não gravada. Veja o "
                                    "log.simpleFoam indicado acima.")
                    else:
                        self.last_polar = path
                        self._write(f"Polar gravada em {path}")
                    saved = [p for p in pts if getattr(p, "case_dir", "")]
                    if saved:
                        self._write(f"Cenários salvos ({len(saved)} ângulos) em "
                                    f"{Path(saved[0].case_dir).parent}: case.foam (ParaView) e "
                                    "campos.png em cada pasta; veja a subaba Campos.")
                        self._scan_cases()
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
        ok = np.array([p.status in ("convergiu", "média estável", "limite de iterações") for p in pts])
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
        self.auto_stop.set(bool(getattr(fl, "openfoam_auto_stop", True)))
        self.model.set(fl.openfoam_model)
        self.tu.set(fl.openfoam_turbulence * 100.0)

    def apply_to_config(self, config: Any) -> None:
        fl = config.flow
        fl.openfoam_launcher = self.launcher.get()
        fl.openfoam_bashrc = self.bashrc.get("") or None
        fl.openfoam_workers = int(self.workers.get(fl.openfoam_workers) or fl.openfoam_workers)
        fl.openfoam_iterations = int(self.iters.get(fl.openfoam_iterations) or fl.openfoam_iterations)
        fl.openfoam_model = self.model.get()
        fl.openfoam_auto_stop = bool(self.auto_stop.get())
        tu = self.tu.get(None)
        if tu is not None:
            fl.openfoam_turbulence = float(tu) / 100.0

    def _kill_orphans(self) -> None:
        if self._thread and self._thread.is_alive():
            messagebox.showinfo("OpenFOAM", "Há uma polar rodando: cancele antes.")
            return
        try:
            n = stop_orphans(self.launcher.get())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("OpenFOAM", str(exc))
            return
        msg = (f"{n} processo(s) simpleFoam/potentialFoam encerrado(s)." if n
               else "Nenhum simpleFoam esquecido rodando.")
        self._write(msg)
        messagebox.showinfo("OpenFOAM", msg)

    def shutdown(self) -> None:
        self._cancel.set()
        stop_all_solvers()

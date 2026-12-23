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
    RELAX_PRESETS, URANS_PRESETS, CaseSettings, MeshSettings, PolarPoint, check_openfoam, run_polar, save_polar,
    stop_all_solvers, stop_orphans,
)
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
from plots.style import PALETTE
from xfoil.geometry import Airfoil, GeometryError

#: Pontos de partida da malha (preenchem os campos; tudo pode ser ajustado).
MESH_PRESETS = {
    "Grossa": {"n_surface": 120, "growth": 1.12, "y_plus": 1.0, "refine": 2.0},
    "Normal": {"n_surface": 160, "growth": 1.08, "y_plus": 1.0, "refine": 2.0},
    # Recomendada para transição e bolha laminar (~110 mil elementos).
    "Fina": {"n_surface": 250, "growth": 1.05, "y_plus": 0.5, "refine": 2.5},
}


class OpenFoamTab(ttk.Frame):
    """Polares RANS pelo OpenFOAM."""

    URANS_MODES = {"off": "desligado", "oscilantes": "nos oscilantes",
                   "listados": "nos ângulos listados", "todos": "em todos"}
    URANS_SCHEMES = {"backward": "backward (2ª ordem)", "Euler": "Euler (1ª ordem)"}
    URANS_PRESETS_LABELS = {"preciso": "preciso (Co ≤ 1)", "rápido": "rápido (Co ≤ 4)"}
    RELAX_LABELS = {"padrão": "padrão", "amortecido": "amortecido (CL oscila em α baixo)",
                    "rápido": "rápido (já converge bem)", "personalizado": "personalizado"}
    ALGORITHM_LABELS = {"auto": "automático (SIMPLEC → SIMPLE)", "simplec": "SIMPLEC",
                        "simple": "SIMPLE clássico"}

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
        self.iters = LabeledEntry(g, "Iterações máx.", 6000, "int", width=8)
        self.tu = LabeledEntry(g, "Turbulência no BA [%]", 0.1, width=6,
                               tooltip="Túnel de vento ~0,05–0,1%; ar livre com rajada ~0,5–1%.")
        self.workers = LabeledEntry(g, "Ângulos em paralelo", 2, "int", width=6)
        self.procs = LabeledEntry(g, "Núcleos por ângulo (MPI)", 1, "int", width=6,
                                  tooltip="Total = ângulos em paralelo × núcleos por ângulo; deixe "
                                          "1–2 núcleos livres. Ex.: 12 núcleos → 2 ângulos × 5. "
                                          "Malhas finas ganham mais com vários núcleos por ângulo.")
        for i, w in enumerate((self.re, self.a0, self.a1, self.da, self.iters, self.tu, self.workers,
                               self.procs)):
            w.grid(row=i, column=0, sticky="w")
        self.tu_le = tk.BooleanVar(value=True)
        self._checkbox(g, "Compensar o decaimento da Tu até o perfil", self.tu_le, 8,
                    "Sem fonte, a turbulência do k-ω SST decai da entrada até o perfil. Ligado, a "
                    "entrada recebe k e ω maiores para a Tu pedida chegar ao bordo de ataque.")
        self.model = tk.StringVar(value="kOmegaSSTLM")
        ttk.Label(box, text="Modelo").pack(anchor="w", padx=6)
        ttk.Combobox(box, textvariable=self.model, values=["kOmegaSSTLM", "kOmegaSST"],
                     state="readonly").pack(fill="x", padx=6)

        # ---------------------------------------------------------- malha
        box = ttk.LabelFrame(p, text="Malha")
        box.pack(fill="x", padx=6, pady=6)
        row = ttk.Frame(box)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Label(row, text="Partir de:").pack(side="left")
        for nm in MESH_PRESETS:
            ttk.Button(row, text=nm, width=7, command=lambda n=nm: self._preset(n)).pack(side="left", padx=1)
        row = ttk.Frame(box)
        row.pack(fill="x", padx=4, pady=2)
        self.target_cells = LabeledEntry(row, "Elementos desejados", 110000, "int", width=8,
                                         tooltip="Ajusta células na superfície e crescimentos (normal e "
                                                 "esteira) na mesma proporção, mantendo y⁺, domínio e "
                                                 "refino, para chegar perto desse número.")
        self.target_cells.pack(side="left")
        ttk.Button(row, text="Ajustar", width=8, command=self._fit_cells).pack(side="left", padx=4)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.yplus = LabeledEntry(g, "y⁺ alvo", 1.0, width=6)
        self.chord = LabeledEntry(g, "Corda [mm] (só p/ mostrar)", 300, width=6)
        self.radius = LabeledEntry(g, "Domínio [cordas]", 30, width=6,
                                   tooltip="Raio da malha em C a partir do bordo de fuga; a esteira "
                                           "vai até a mesma distância.")
        self.n_surface = LabeledEntry(g, "Células na superfície (por face)", 160, "int", width=6)
        self.growth = LabeledEntry(g, "Crescimento na normal", 1.08, width=6,
                                   tooltip="Razão entre células vizinhas a partir da parede (≤ 1,1 "
                                           "para transição). Define o nº de células na normal.")
        self.wake_growth = LabeledEntry(g, "Crescimento na esteira", 1.08, width=6)
        self.ref_x0 = LabeledEntry(g, "Refino transição de x/c", 0.05, width=6)
        self.ref_x1 = LabeledEntry(g, "até x/c", 0.80, width=6)
        self.ref_f = LabeledEntry(g, "Fator de refino", 2.0, width=6,
                                  tooltip="Pontos por comprimento na faixa onde a transição e a bolha "
                                          "laminar acontecem, em relação ao resto da superfície.")
        for i, w in enumerate((self.yplus, self.chord, self.radius, self.n_surface, self.growth,
                               self.wake_growth, self.ref_x0, self.ref_x1, self.ref_f)):
            w.grid(row=i, column=0, sticky="w")
        self.mesh_info = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.mesh_info, foreground="#0072B2", wraplength=250,
                  justify="left", font=("", 8, "bold")).pack(fill="x", padx=6, pady=2)
        q = ttk.LabelFrame(box, text="Limites de qualidade")
        q.pack(fill="x", padx=4, pady=4)
        self.lim_non = LabeledEntry(q, "Não ortogonalidade máx. [°]", 70, width=6)
        self.lim_skew = LabeledEntry(q, "Assimetria máx.", 0.85, width=6)
        self.lim_ar = LabeledEntry(q, "Razão de aspecto máx.", 50000, width=7)
        self.lim_gr = LabeledEntry(q, "Crescimento máx.", 1.3, width=6)
        for i, w in enumerate((self.lim_non, self.lim_skew, self.lim_ar, self.lim_gr)):
            w.grid(row=i, column=0, sticky="w")
        self.block_q = tk.BooleanVar(value=False)
        self._checkbox(q, "Não rodar se a malha reprovar", self.block_q, 4, "")
        ttk.Button(box, text="Ver malha e qualidade…", command=self._show_mesh).pack(fill="x", **PADDING)
        for w in (self.re, self.yplus, self.chord, self.radius, self.n_surface, self.growth, self.wake_growth):
            w.variable.trace_add("write", lambda *_a: self._update_mesh_info())

        # ------------------------------------------------------ solver
        box = ttk.LabelFrame(p, text="Solver e convergência")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.schemes = tk.StringVar(value="2ª ordem")
        ttk.Label(g, text="Convecção de k, ω, Reθ, γ").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Combobox(g, textvariable=self.schemes, values=["2ª ordem", "1ª ordem"], state="readonly",
                     width=10).grid(row=0, column=1, sticky="w")
        self.res_p = LabeledEntry(g, "Resíduo alvo p", "1e-6", "float", width=7)
        self.res_u = LabeledEntry(g, "Resíduo alvo U", "1e-7", "float", width=7)
        self.res_t = LabeledEntry(g, "Resíduo alvo turbulência", "1e-6", "float", width=7)
        for i, w in enumerate((self.res_p, self.res_u, self.res_t)):
            w.grid(row=1 + i, column=0, columnspan=2, sticky="w")
        self.auto_stop = tk.BooleanVar(value=True)
        self._checkbox(g, "Parar quando as médias estabilizarem", self.auto_stop, 4,
                    "Compara a média dos monitores nas duas últimas janelas. Iterações máx. vira só o teto.")
        self.tol_cl = LabeledEntry(g, "Tolerância CL [%]", 1.5, width=6)
        self.tol_cd = LabeledEntry(g, "Tolerância CD [%]", 3.0, width=6)
        self.tol_cm = LabeledEntry(g, "Tolerância CM [%]", 5.0, width=6)
        self.window = LabeledEntry(g, "Janela da média [it]", 1000, "int", width=6)
        self.min_it = LabeledEntry(g, "Mínimo de iterações", 800, "int", width=6)
        for i, w in enumerate((self.tol_cl, self.tol_cd, self.tol_cm, self.window, self.min_it)):
            w.grid(row=5 + i, column=0, columnspan=2, sticky="w")
        # ------------------------------------------------------ sub-relaxação
        rb = ttk.LabelFrame(box, text="Sub-relaxação (permanente)")
        rb.pack(fill="x", padx=4, pady=(6, 4))
        r = ttk.Frame(rb)
        r.pack(fill="x")
        self.relax_preset = tk.StringVar(value=self.RELAX_LABELS["padrão"])
        ttk.Label(r, text="Preset").grid(row=0, column=0, sticky="w", padx=4)
        pc = ttk.Combobox(r, textvariable=self.relax_preset, values=list(self.RELAX_LABELS.values()),
                          state="readonly", width=30)
        pc.grid(row=0, column=1, sticky="w")
        pc.bind("<<ComboboxSelected>>", lambda _e: self._relax_preset_chosen())
        self.algorithm = tk.StringVar(value=self.ALGORITHM_LABELS["auto"])
        ttk.Label(r, text="Algoritmo").grid(row=1, column=0, sticky="w", padx=4)
        ac = ttk.Combobox(r, textvariable=self.algorithm, values=list(self.ALGORITHM_LABELS.values()),
                          state="readonly", width=30)
        ac.grid(row=1, column=1, sticky="w")
        ac.bind("<<ComboboxSelected>>", lambda _e: self._relax_edited())
        self.relax_u = LabeledEntry(r, "U", 0.8, "float", width=6,
                                    tooltip="Fator da equação do momento. Menor amortece oscilações, "
                                            "converge mais devagar. SIMPLEC: 0,7 a 0,9; SIMPLE: 0,5 a 0,7.")
        self.relax_p = LabeledEntry(r, "p (só no SIMPLE clássico)", 0.3, "float", width=6,
                                    tooltip="Relaxação explícita da pressão. No SIMPLEC a pressão não é "
                                            "relaxada. Usual: 0,2 a 0,3, com U + p ≈ 1.")
        self.relax_t = LabeledEntry(r, "k e ω", 0.6, "float", width=6,
                                    tooltip="Equações da turbulência. 0,4 a 0,7.")
        self.relax_g = LabeledEntry(r, "Reθt e γ (transição)", 0.6, "float", width=6,
                                    tooltip="Equações do modelo de transição (kOmegaSSTLM). Quando o CL "
                                            "oscila em α baixo, é a transição que anda de uma iteração "
                                            "para outra: baixar para 0,3 a 0,5 amortece.")
        for i, w in enumerate((self.relax_u, self.relax_p, self.relax_t, self.relax_g)):
            w.grid(row=2 + i, column=0, columnspan=2, sticky="w")
            w.set_range(0.1, 1.0)
            w.variable.trace_add("write", lambda *_a: self._relax_edited())
        ttk.Label(rb, text="No automático, se o SIMPLEC divergir o ângulo é repetido no SIMPLE clássico com U ≤ "
                           "0,7 e turbulência/transição ≤ 0,5. Relaxação menor tira oscilação numérica; se a "
                           "oscilação for física (bolha que desprende), ela continua, e o que vale é a média.",
                  foreground="#666666", font=("", 8), wraplength=330, justify="left").pack(
            fill="x", padx=6, pady=(0, 4))
        self._relax_lock = False
        # ------------------------------------------------------ URANS
        ub = ttk.LabelFrame(p, text="Transiente (URANS, pimpleFoam)")
        ub.pack(fill="x", padx=6, pady=6)
        u = ttk.Frame(ub)
        u.pack(fill="x")

        def combo(row: int, label: str, var: tk.StringVar, values, tip: str) -> None:
            ttk.Label(u, text=label).grid(row=row, column=0, sticky="w", padx=4)
            cb = ttk.Combobox(u, textvariable=var, values=list(values), state="readonly", width=16)
            cb.grid(row=row, column=1, sticky="w")
            try:
                from gui.widgets import _attach_tooltip
                _attach_tooltip(cb, tip)
            except Exception:  # noqa: BLE001
                pass

        self.urans_mode = tk.StringVar(value=self.URANS_MODES["off"])
        combo(0, "Rodar URANS", self.urans_mode, self.URANS_MODES.values(),
              "Parte da solução permanente de cada ângulo escolhido. 'Nos oscilantes': só onde o "
              "permanente não estabilizou (bolha que desprende, estol). 'Nos ângulos listados': os "
              "da caixa abaixo. 'Em todos': a polar inteira (horas por ângulo com y⁺ ≈ 1).")
        self.urans_alphas = LabeledEntry(u, "Ângulos do URANS [°]", "", "str", width=16,
                                         tooltip="Separados por vírgula ou espaço, ex.: 12 14 16. "
                                                 "Só no modo 'nos ângulos listados'.")
        self.urans_alphas.grid(row=1, column=0, columnspan=2, sticky="w")
        self.urans_scheme = tk.StringVar(value=self.URANS_SCHEMES["backward"])
        combo(2, "Esquema temporal", self.urans_scheme, self.URANS_SCHEMES.values(),
              "backward: 2ª ordem no tempo, menos amortecimento numérico da oscilação; é o "
              "recomendado. Euler: 1ª ordem, mais robusto, amortece amplitude e frequência.")
        self.urans_preset = tk.StringVar(value=self.URANS_PRESETS_LABELS["preciso"])
        combo(3, "Velocidade", self.urans_preset, self.URANS_PRESETS_LABELS.values(),
              "Preciso: Courant ≤ 1 com 1 corrector externo (modo PISO). Rápido: Courant ≤ 4 com 3 "
              "correctors externos e relaxação (PIMPLE); passos ~4× maiores, cada um ~2× mais caro.")
        self.urans_auto = tk.BooleanVar(value=True)
        chk = ttk.Checkbutton(u, text="Parar quando a média estabilizar", variable=self.urans_auto)
        chk.grid(row=4, column=0, columnspan=2, sticky="w", padx=4)
        try:
            from gui.widgets import _attach_tooltip
            _attach_tooltip(chk, "Janela = max(2 c/U, 3 períodos da oscilação). Para quando as "
                                 "médias de CL (±0,005) e CD (±2 %) das duas últimas janelas "
                                 "baterem, depois de 6 c/U; o resultado é a média dessas duas "
                                 "janelas. Desligado: roda até o tempo total e usa a 2ª metade.")
        except Exception:  # noqa: BLE001
            pass
        self.dt = LabeledEntry(u, "Δt máx. URANS [c/U]", 0.005, width=7)
        self.t_end = LabeledEntry(u, "Tempo máx. URANS [c/U]", 15, width=7)
        self.dt.grid(row=5, column=0, columnspan=2, sticky="w")
        self.t_end.grid(row=6, column=0, columnspan=2, sticky="w")

        # ------------------------------------------------------ GCI e relatório
        box = ttk.LabelFrame(p, text="Estudo de malha e relatório")
        box.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(box)
        g.pack(fill="x")
        self.gci_alpha = LabeledEntry(g, "α do estudo [°]", 4, width=6)
        self.gci_r = LabeledEntry(g, "Razão de refinamento r", 1.4, width=6,
                                  tooltip="Celik et al. (2008): r > 1,3 em cada direção. A malha "
                                          "escolhida é a média; a fina e a grossa saem dela.")
        self.gci_alpha.grid(row=0, column=0, sticky="w")
        self.gci_r.grid(row=1, column=0, sticky="w")
        self.gci_info = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.gci_info, foreground="#555555", wraplength=250,
                  justify="left", font=("", 8)).pack(fill="x", padx=6)
        self.btn_gci = ttk.Button(box, text="Rodar estudo de malha (GCI)", command=self.start_gci)
        self.btn_gci.pack(fill="x", **PADDING)
        ttk.Button(box, text="Relatório completo da simulação…", command=self.report).pack(fill="x", **PADDING)
        row = ttk.Frame(box)
        row.pack(fill="x", padx=2, pady=2)
        ttk.Button(row, text="Abrir relatório", command=self._open_report).pack(
            side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="Abrir pasta do relatório", command=self._open_report_folder).pack(
            side="left", expand=True, fill="x", padx=2)
        for w in (self.gci_r,):
            w.variable.trace_add("write", lambda *_a: self._update_mesh_info())
        self.after(300, self._update_mesh_info)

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
            box, text="Windows: instale o WSL (wsl --install) e, dentro dele, o OpenFOAM. "
                      "Recomendado v2406 (CL/CD a cada iteração e y⁺ do OpenFOAM): "
                      "curl -s https://dl.openfoam.com/add-debian-repo.sh | sudo bash e "
                      "sudo apt-get install -y openfoam2406-default. O v1912 do apt "
                      "(sudo apt install openfoam) também funciona. Com as duas, usa a mais nova.",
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
    # Ajustes
    # ------------------------------------------------------------------ #
    @staticmethod
    def _checkbox(parent, text: str, var: tk.BooleanVar, row: int, tip: str) -> None:
        chk = ttk.Checkbutton(parent, text=text, variable=var)
        chk.grid(row=row, column=0, columnspan=2, sticky="w", padx=4)
        if tip:
            try:
                from gui.widgets import _attach_tooltip
                _attach_tooltip(chk, tip)
            except Exception:  # noqa: BLE001
                pass

    def _preset(self, name: str) -> None:
        pr = MESH_PRESETS[name]
        self.n_surface.set(pr["n_surface"])
        self.growth.set(pr["growth"])
        self.wake_growth.set(pr["growth"])
        self.yplus.set(pr["y_plus"])
        self.ref_f.set(pr["refine"])

    def _fit_cells(self) -> None:
        from flow.openfoam import mesh_counts, settings_for_cells

        try:
            target = int(self.target_cells.get())
            ms = settings_for_cells(self._mesh_settings(), target, float(self.re.get()))
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            messagebox.showerror("Malha", f"Valores inválidos ({exc}).")
            return
        self.n_surface.set(ms.n_surface)
        self.growth.set(ms.growth_rate)
        self.wake_growth.set(ms.wake_growth)
        c = mesh_counts(ms, float(self.re.get()))
        self._write(f"Malha ajustada para {c['cells']:,} elementos".replace(",", ".")
                    + f" (pedido: {target:,}".replace(",", ".") + f"): {ms.n_surface} células por face, "
                    f"crescimento {ms.growth_rate:g} na normal e {ms.wake_growth:g} na esteira.")
        if ms.growth_rate > 1.1:
            self._write("Atenção: crescimento na normal acima de 1,1; para transição o recomendado é ≤ 1,1.")

    def _mesh_settings(self) -> MeshSettings:
        return MeshSettings(
            n_surface=int(self.n_surface.get(160)), radius=float(self.radius.get(30.0)),
            y_plus=float(self.yplus.get(1.0)), growth_rate=float(self.growth.get(1.08)),
            wake_growth=float(self.wake_growth.get(1.08)), refine_x0=float(self.ref_x0.get(0.05)),
            refine_x1=float(self.ref_x1.get(0.8)), refine_factor=float(self.ref_f.get(2.0)),
            max_non_orthogonality=float(self.lim_non.get(70.0)), max_skewness=float(self.lim_skew.get(0.85)),
            max_aspect_ratio=float(self.lim_ar.get(5e4)), max_growth=float(self.lim_gr.get(1.3)),
            block_on_quality=bool(self.block_q.get()))

    def _case_settings(self) -> CaseSettings:
        return CaseSettings(
            reynolds=float(self.re.get()), model=self.model.get(),
            turbulence_intensity=float(self.tu.get()) / 100.0, iterations=int(self.iters.get()),
            auto_stop=bool(self.auto_stop.get()), tu_at_leading_edge=bool(self.tu_le.get()),
            turbulence_schemes="second" if self.schemes.get().startswith("2") else "first",
            residual_p=float(self.res_p.get(1e-6)), residual_u=float(self.res_u.get(1e-7)),
            residual_turbulence=float(self.res_t.get(1e-6)),
            stop_tol_cl=float(self.tol_cl.get(1.5)) / 100, stop_tol_cd=float(self.tol_cd.get(3.0)) / 100,
            stop_tol_cm=float(self.tol_cm.get(5.0)) / 100, average_window=int(self.window.get(400)),
            min_iterations=int(self.min_it.get(800)),
            procs=max(int(self.procs.get(1) or 1), 1),
            urans_dt=float(self.dt.get(0.005)), urans_flow_throughs=float(self.t_end.get(15.0)),
            urans_mode=self._key(self.URANS_MODES, self.urans_mode.get(), "off"),
            urans_alphas=tuple(self._urans_alpha_list()),
            urans_time_scheme=self._key(self.URANS_SCHEMES, self.urans_scheme.get(), "backward"),
            urans_auto_stop=bool(self.urans_auto.get()),
            **self._relax_values(),
            **self._strategy(),
            **URANS_PRESETS[self._key(self.URANS_PRESETS_LABELS, self.urans_preset.get(), "preciso")])

    def _strategy(self) -> dict:
        """Encadeamento, arranque suave, passo adaptativo e histerese (da configuração)."""
        fl = self.app.app_config.flow
        return dict(continuation=bool(fl.openfoam_continuation), start_alpha=float(fl.openfoam_start_alpha),
                    ramp_iterations=int(fl.openfoam_ramp_iterations), ramp_relax=tuple(fl.openfoam_ramp_relax),
                    oscillation_abort=bool(fl.openfoam_oscillation_abort), adaptive=bool(fl.openfoam_adaptive),
                    hysteresis=bool(fl.openfoam_hysteresis))

    def _relax_preset_chosen(self) -> None:
        key = self._key(self.RELAX_LABELS, self.relax_preset.get(), "padrão")
        values = RELAX_PRESETS.get(key)
        if not values:
            return
        self._relax_lock = True
        try:
            self.algorithm.set(self.ALGORITHM_LABELS[values["algorithm"]])
            self.relax_u.set(values["relax_u"])
            self.relax_p.set(values["relax_p"])
            self.relax_t.set(values["relax_turbulence"])
            self.relax_g.set(values["relax_transition"])
        finally:
            self._relax_lock = False

    def _relax_edited(self) -> None:
        if getattr(self, "_relax_lock", True):
            return
        current = self._relax_values()
        for key, values in RELAX_PRESETS.items():
            if all(abs(float(values[k]) - float(current[k])) < 1e-9 if k != "algorithm" else values[k] == current[k]
                   for k in values):
                self.relax_preset.set(self.RELAX_LABELS[key])
                return
        self.relax_preset.set(self.RELAX_LABELS["personalizado"])

    def _relax_values(self) -> Dict[str, Any]:
        return {"algorithm": self._key(self.ALGORITHM_LABELS, self.algorithm.get(), "auto"),
                "relax_u": float(self.relax_u.get(0.8) or 0.8), "relax_p": float(self.relax_p.get(0.3) or 0.3),
                "relax_turbulence": float(self.relax_t.get(0.6) or 0.6),
                "relax_transition": float(self.relax_g.get(0.6) or 0.6)}

    @staticmethod
    def _key(table: Dict[str, str], label: str, default: str) -> str:
        return next((k for k, v in table.items() if v == label), default)

    def _urans_alpha_list(self) -> List[float]:
        out: List[float] = []
        for tok in str(self.urans_alphas.get("") or "").replace(";", " ").replace(",", " ").split():
            try:
                out.append(float(tok))
            except ValueError:
                continue
        return out

    def _update_mesh_info(self) -> None:
        from flow.openfoam import mesh_counts

        try:
            ms = self._mesh_settings()
            re = float(self.re.get())
            c = mesh_counts(ms, re)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            self.mesh_info.set("")
            return
        chord = self.chord.get(None)
        mm = f" = {c['first_cell'] * float(chord):.4f} mm" if chord else ""
        th = lambda v: f"{v:,.0f}".replace(",", ".")  # noqa: E731
        self.mesh_info.set(
            f"1ª célula para y⁺ = {ms.y_plus:g} em Re = {th(re)}: {c['first_cell']:.2e} c{mm}\n"
            f"{th(c['cells'])} elementos ({c['n_surface']}×2 superfície, {c['n_wake']}×2 esteira, "
            f"{c['n_normal']} na normal)")
        try:
            r = float(self.gci_r.get(1.4))
            f, g = mesh_counts(ms.scaled(r), re), mesh_counts(ms.scaled(1 / r), re)
            self.gci_info.set(f"Malhas do GCI: grossa {g['cells']:,} · média {c['cells']:,} · "
                              f"fina {f['cells']:,} elementos".replace(",", "."))
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    def _show_mesh(self) -> None:
        if self.airfoil is None:
            messagebox.showinfo("Malha", "Escolha um perfil.")
            return
        try:
            ms, re = self._mesh_settings(), float(self.re.get())
        except (TypeError, ValueError):
            messagebox.showerror("Malha", "Valores inválidos.")
            return
        foil = self.airfoil
        self._write("Gerando a malha para visualização…")

        def work() -> None:
            import tempfile
            from dataclasses import asdict

            from flow.cfd_report import mesh_figures
            from flow.openfoam import c_grid, mesh_quality, quality_verdict

            try:
                nodes, info = c_grid(foil.x, foil.y, re, ms)
                tmp = Path(tempfile.mkdtemp(prefix="fg_malha_"))
                (tmp / "constant").mkdir()
                np.savez(tmp / "constant" / "wall_geometry.npz", nodes=nodes,
                         n_lw=info["n_lower_wake"], i_te_up=info["i_te_up"])
                q = mesh_quality(nodes)
                figs = mesh_figures(tmp, tmp / "fig", {**asdict(ms), **info})
                self._queue.put(("mesh", (info, q["summary"], quality_verdict(q["summary"], ms), figs)))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", f"Malha: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _mesh_window(self, info, summary, issues, figs) -> None:
        top = tk.Toplevel(self)
        top.title(f"Malha: {self.profile_var.get()}")
        top.geometry("1250x820")
        nb = ttk.Notebook(top)
        nb.pack(fill="both", expand=True)
        frame = ttk.Frame(nb)
        nb.add(frame, text="Resumo")
        names = {"non_ortho": "Não ortogonalidade [°]", "skewness": "Assimetria equiangular",
                 "aspect": "Razão de aspecto", "growth": "Crescimento"}
        lines = [f"Elementos: {info['cells']:,}".replace(",", "."),
                 f"Superfície: {info['n_surface']} por face · esteira: {info['n_wake']} por lado · "
                 f"normal: {info['n_normal']}",
                 f"1ª célula: {info['first_cell']:.3e} c (y⁺ alvo {info['y_plus']:g}) · domínio "
                 f"{info['radius']:g} c", ""]
        for k, nm in names.items():
            v = summary[k]
            lines.append(f"{nm:26s} máx. {v['max']:10.4g}   média {v['mean']:9.4g}   p99 {v['p99']:9.4g}")
        lines += ["", "Dentro dos limites." if not issues else "Fora dos limites:\n  " + "\n  ".join(issues)]
        txt = tk.Text(frame, font=("Consolas", 10), height=20)
        txt.insert("1.0", "\n".join(lines))
        txt.configure(state="disabled")
        txt.pack(fill="both", expand=True, padx=8, pady=8)
        top._imgs = []  # type: ignore[attr-defined]
        for path, cap in figs:
            f = ttk.Frame(nb)
            nb.add(f, text=Path(path).stem.replace("malha_", "").replace("_", " "))
            cv = tk.Canvas(f, highlightthickness=0)
            sy = ttk.Scrollbar(f, orient="vertical", command=cv.yview)
            sx = ttk.Scrollbar(f, orient="horizontal", command=cv.xview)
            cv.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
            sy.pack(side="right", fill="y")
            sx.pack(side="bottom", fill="x")
            cv.pack(fill="both", expand=True)
            try:
                img = tk.PhotoImage(file=str(path))
            except tk.TclError:
                continue
            top._imgs.append(img)  # type: ignore[attr-defined]
            cv.create_image(0, 0, anchor="nw", image=img)
            cv.create_text(8, img.height() + 6, anchor="nw", text=cap, width=1100)
            cv.configure(scrollregion=(0, 0, img.width(), img.height() + 40))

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
        self.prog_rows_frame.columnconfigure(2, weight=1)
        self.prog_rows_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=self.prog_rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        # As linhas acompanham a largura do painel e o texto de cada ângulo quebra
        # dentro dela, em vez de passar da borda.
        self._prog_canvas = canvas

        def fit(event=None) -> None:
            width = canvas.winfo_width() if event is None else event.width
            if width < 50:
                return
            canvas.itemconfigure(win, width=width)
            self._wrap_progress_info(width)

        canvas.bind("<Configure>", fit)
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

    def _scan_cases(self, select: Optional[Path] = None) -> None:
        """Lista os casos salvos: a polar mais recente primeiro, ângulos em ordem.

        ``select`` escolhe um caso (ex.: o 1º ângulo da polar que acabou de
        rodar) e mostra os campos dele.
        """
        cases: Dict[str, Path] = {}
        root = self._cases_root()
        if root.is_dir():
            polars = [d for d in root.iterdir() if d.is_dir() and any(d.glob("a*/case.foam"))]

            def stamp(d: Path) -> float:
                return max((f.stat().st_mtime for f in d.glob("a*/case.foam")), default=0.0)

            for polar in sorted(polars, key=stamp, reverse=True):
                for foam in sorted(polar.glob("a*/case.foam"), key=lambda f: self._alpha_of(f.parent)):
                    case = foam.parent
                    cases[f"{polar.name} / {case.name}"] = case
        self._cases = cases
        self.field_combo.configure(values=list(cases))
        if select is not None:
            key = next((k for k, v in cases.items() if Path(v).resolve() == Path(select).resolve()), None)
            if key:
                self.field_case.set(key)
                self._show_fields()
                return
        if cases and self.field_case.get() not in cases:
            self.field_case.set(list(cases)[0])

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

    @staticmethod
    def _open_path(path: Path) -> None:
        import os
        import subprocess
        import sys

        if sys.platform.startswith("win"):
            os.startfile(str(path))  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _find_report(self) -> Optional[Path]:
        """Relatório mais recente: o desta sessão ou o da última polar/caso escolhido."""
        last = getattr(self, "last_report", None)
        if last is not None and Path(last).is_file():
            return Path(last)
        folders = []
        if getattr(self, "last_export", None) is not None:
            folders.append(Path(self.last_export) / "relatorio")
        case = self._cases.get(self.field_case.get()) if hasattr(self, "_cases") else None
        if case is not None:
            folders.append(Path(case).parent / "relatorio")
        root = self._cases_root()
        if root.is_dir():
            folders += [d for d in root.glob("*/relatorio") if d.is_dir()]
        found = [f for d in folders if d.is_dir() for f in d.glob("relatorio_cfd_*.html")]
        return max(found, key=lambda f: f.stat().st_mtime) if found else None

    def _open_report(self) -> None:
        rep = self._find_report()
        if rep is None:
            messagebox.showinfo("Relatório", "Nenhum relatório gerado ainda: use “Relatório completo da "
                                             "simulação…”.")
            return
        pdf = rep.with_suffix(".pdf")
        self._open_path(pdf if pdf.is_file() else rep)

    def _open_report_folder(self) -> None:
        rep = self._find_report()
        if rep is None:
            folder = Path(self.last_export) if getattr(self, "last_export", None) else self._cases_root()
            if not folder.is_dir():
                messagebox.showinfo("Relatório", "Nenhum relatório gerado ainda.")
                return
            self._open_path(folder)
            return
        self._open_path(rep.parent)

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
                     "oscilante": "#CC79A7", "falhou": "#D55E00", "cancelado": "#777777",
                     "URANS": "#E69F00", "média (oscila)": "#56B4E9"}

    def _reset_progress(self, alphas, max_it: int, labels: Optional[List[str]] = None) -> None:
        for child in self.prog_rows_frame.winfo_children():
            child.destroy()
        self._prog_rows = {}
        self._prog_t0 = time.time()
        for i, a in enumerate(alphas):
            a = float(a)
            ttk.Label(self.prog_rows_frame, text=labels[i] if labels else f"α {a:+5.1f}°",
                      font=("Consolas", 9)).grid(
                row=2 * i, column=0, sticky="w", padx=(4, 6), pady=(3, 0))
            bar = ttk.Progressbar(self.prog_rows_frame, length=180, maximum=max(int(max_it), 1))
            bar.grid(row=2 * i, column=1, padx=4, pady=(3, 0))
            state = tk.Label(self.prog_rows_frame, text="na fila", anchor="w",
                             font=("", 8, "bold"), fg=self._STATE_COLORS["na fila"])
            state.grid(row=2 * i, column=2, sticky="w", pady=(3, 0))
            # Detalhes na linha de baixo, na largura toda: quebram em vez de passar da borda.
            info = tk.Label(self.prog_rows_frame, text="", anchor="w", justify="left", font=("Consolas", 8))
            info.grid(row=2 * i + 1, column=1, columnspan=2, sticky="ew", padx=4)
            self._prog_rows[a] = {"bar": bar, "state": state, "info": info, "final": False}
        self._bottom.select(0)
        self._update_summary()
        self.after_idle(lambda: self._wrap_progress_info(self._prog_canvas.winfo_width()))

    def _wrap_progress_info(self, width: int) -> None:
        """Quebra o texto de cada ângulo no espaço que sobra à direita do estado."""
        rows = list(self._prog_rows.values())
        if not rows:
            return
        if int(width) < 50:
            # Painel ainda não desenhado (aba escondida): tenta de novo daqui a pouco.
            self.after(250, lambda: self._wrap_progress_info(self._prog_canvas.winfo_width()))
            return
        try:
            self.prog_rows_frame.update_idletasks()
            x0 = self.prog_rows_frame.grid_bbox(1, 0)[0]
        except (tk.TclError, IndexError, TypeError):
            return
        wrap = max(int(width) - int(x0) - 12, 120)
        for r in rows:
            try:
                if int(str(r["info"].cget("wraplength")) or 0) != wrap:
                    r["info"].configure(wraplength=wrap)
            except tk.TclError:
                pass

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
        if key == "URANS" and not info.get("point"):
            parts.append(f"t = {float(info.get('t') or 0):.2f}/{float(info.get('t_end') or 0):g} c/U")
            parts.append(self._fmt_time(info.get("elapsed")))
            co = info.get("courant")
            if co is not None:
                parts.append(f"Courant máx. {float(co):.1f}")
            if cl is not None and math.isfinite(float(cl)):
                parts.append(f"CL {float(cl):.4f}")
        elif key == "rodando":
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
                c = float(cl)
                parts.append(f"CL {c:.4f} (it {info.get('cl_iteration')})" if abs(c) < 1e3 else
                             "CL explodindo: repetindo com SIMPLE clássico")
            if info.get("stopping"):
                parts.append("média estável, gravando")
        elif key in ("convergiu", "média estável", "limite de iterações", "oscilante", "URANS",
                     "média (oscila)"):
            row["final"] = True
            row["bar"].configure(value=mx)
            p = info.get("point")
            parts.append(f"{it} it")
            if p is not None:
                parts.append(f"CL {p.cl:.4f}  CD {p.cd:.5f}  CM {p.cm:.4f}")
                if key in ("oscilante", "média estável", "URANS", "média (oscila)"):
                    parts.append(f"σ(CL) {p.cl_std:.3f}")
                if key == "URANS" and math.isfinite(p.courant_max):
                    parts.append(f"Courant máx. {p.courant_max:.1f}")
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
            messagebox.showinfo("Perfis", "Rode a Seleção (Perfil 2D) ou abra um .dat.")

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
            cs = self._case_settings()
            ms = self._mesh_settings()
        except (TypeError, ValueError):
            messagebox.showerror("OpenFOAM", "Valores inválidos.")
            return
        self._cancel.clear()
        self.btn_run.state(["disabled"])
        foil = self.airfoil
        workdir = Path(self.app.app_config.flow.openfoam_workdir)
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
                from flow.openfoam import save_polar_merged

                saved = [p for p in pts if p.case_dir]
                path = save_polar_merged(pts, Path(saved[0].case_dir).parent if saved else None,
                                         foil.name, cs.reynolds, outputs, model=cs.model)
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
                    self.btn_gci.state(["!disabled"])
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
                        self._scan_cases(select=Path(saved[0].case_dir))
                    self._plot(pts, re)
                    self.btn_run.state(["!disabled"])
                    if saved:
                        self.last_export = Path(saved[0].case_dir).parent
                        self._write("Relatório completo: botão “Relatório completo da simulação…”.")
                elif kind == "mesh":
                    self._write("Malha pronta.")
                    self._mesh_window(*payload)
                elif kind == "gci":
                    from flow.cfd_gci import gci_summary_lines

                    self.btn_gci.state(["!disabled"])
                    for line in gci_summary_lines(payload):
                        self._write("GCI " + line)
                    self._write(f"Estudo gravado em {payload.get('path')}; entra no relatório da polar "
                                "com o mesmo perfil e Reynolds.")
                elif kind == "report":
                    self.last_report = Path(payload["html"])
                    self._write(f"Relatório: {payload['html']}" + (f" e {payload['pdf'].name}" if payload.get("pdf") else ""))
                    import webbrowser
                    webbrowser.open(Path(payload["html"]).resolve().as_uri())
        except queue.Empty:
            pass
        self.after(300, self._poll)

    def _plot(self, pts: List[PolarPoint], re: float) -> None:
        self.fig.clear()
        a = np.array([p.alpha for p in pts])
        cl = np.array([p.cl for p in pts])
        cd = np.array([p.cd for p in pts])
        from flow.openfoam import GOOD_STATUS

        ok = np.array([p.status in GOOD_STATUS for p in pts])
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

    def start_gci(self) -> None:
        if self.airfoil is None:
            messagebox.showinfo("GCI", "Escolha um perfil.")
            return
        if (self._thread and self._thread.is_alive()):
            messagebox.showinfo("GCI", "Há uma polar rodando.")
            return
        try:
            cs, ms = self._case_settings(), self._mesh_settings()
            alpha, r = float(self.gci_alpha.get()), float(self.gci_r.get(1.4))
        except (TypeError, ValueError):
            messagebox.showerror("GCI", "Valores inválidos.")
            return
        if r < 1.3 and not messagebox.askyesno(
                "GCI", f"r = {r:g} < 1,3. Celik et al. (2008) recomendam r > 1,3. Rodar assim mesmo?"):
            return
        self._cancel.clear()
        self.btn_gci.state(["disabled"])
        self.btn_run.state(["disabled"])
        foil = self.airfoil
        workdir = Path(self.app.app_config.flow.openfoam_workdir)
        launcher, bashrc = self.launcher.get(), (self.bashrc.get("") or None)
        export_dir = Path(self.app.app_config.runtime.outputs_dir) / "openfoam"
        levels = ["fina", "média", "grossa"]
        self._reset_progress([0, 1, 2], cs.iterations, [f"malha {lv}" for lv in levels])

        def work() -> None:
            from flow.cfd_gci import run_gci_study

            try:
                study = run_gci_study(foil.x, foil.y, foil.name, alpha, workdir, cs, ms, ratio=r,
                                      workers=int(self.workers.get(2) or 2), launcher=launcher,
                                      bashrc=bashrc, message=lambda m: self._queue.put(("msg", m)),
                                      cancelled=self._cancel.is_set,
                                      progress=lambda lvl, info: self._queue.put(("prog", (float(levels.index(lvl)), info))),
                                      export_dir=export_dir)
                self._queue.put(("gci", study))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", f"GCI: {exc}"))
            finally:
                self._queue.put(("msg", "Estudo de malha terminado."))
                self.after(0, lambda: self.btn_run.state(["!disabled"]))

        self._write(f"— Estudo de malha (GCI) de {foil.name}, α = {alpha:+.1f}°, r = {r:g}")
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def report(self) -> None:
        root = self._cases_root()
        initial = getattr(self, "last_export", None)
        if initial is None or not Path(initial).is_dir():
            folder = filedialog.askdirectory(title="Pasta da polar (outputs/openfoam/<perfil>_Re<Re>)",
                                             initialdir=str(root) if root.is_dir() else None)
            if not folder:
                return
            initial = Path(folder)
        elif not messagebox.askyesno("Relatório", f"Gerar o relatório da última polar?\n{initial}\n\n"
                                                  "Não = escolher outra pasta."):
            folder = filedialog.askdirectory(initialdir=str(root))
            if not folder:
                return
            initial = Path(folder)
        polar_dir = Path(initial)
        if not (polar_dir / "run_info.json").is_file():
            messagebox.showerror("Relatório", f"{polar_dir} não tem run_info.json: escolha a pasta de "
                                              "uma polar rodada com esta versão.")
            return
        cfg = self.app.app_config
        chord = self.chord.get(None)
        self._write(f"Montando o relatório de {polar_dir.name}…")

        def work() -> None:
            from flow.cfd_report import build_cfd_report

            try:
                out = build_cfd_report(polar_dir, airfoil=None, xfoil_config=cfg.xfoil, runtime=cfg.runtime,
                                       chord_m=float(chord) / 1000 if chord else None,
                                       message=lambda m: self._queue.put(("msg", m)))
                self._queue.put(("report", out))
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", f"Relatório: {exc}"))

        threading.Thread(target=work, daemon=True).start()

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
        self.procs.set(getattr(fl, 'openfoam_procs', 1))
        self.auto_stop.set(bool(getattr(fl, "openfoam_auto_stop", True)))
        self.model.set(fl.openfoam_model)
        self.tu.set(fl.openfoam_turbulence * 100.0)
        self.urans_mode.set(self.URANS_MODES.get(getattr(fl, "openfoam_urans_mode", "off"), self.URANS_MODES["off"]))
        self.urans_alphas.set(" ".join(f"{a:g}" for a in getattr(fl, "openfoam_urans_alphas", []) or []))
        self.urans_scheme.set(self.URANS_SCHEMES.get(getattr(fl, "openfoam_urans_scheme", "backward"),
                                                     self.URANS_SCHEMES["backward"]))
        self.urans_preset.set(self.URANS_PRESETS_LABELS.get(getattr(fl, "openfoam_urans_preset", "preciso"),
                                                            self.URANS_PRESETS_LABELS["preciso"]))
        self.urans_auto.set(bool(getattr(fl, "openfoam_urans_auto_stop", True)))
        self.dt.set(getattr(fl, "openfoam_urans_dt", 0.005))
        self.t_end.set(getattr(fl, "openfoam_urans_time", 15.0))
        self._relax_lock = True
        try:
            self.algorithm.set(self.ALGORITHM_LABELS.get(getattr(fl, "openfoam_algorithm", "auto"),
                                                         self.ALGORITHM_LABELS["auto"]))
            self.relax_u.set(getattr(fl, "openfoam_relax_u", 0.8))
            self.relax_p.set(getattr(fl, "openfoam_relax_p", 0.3))
            self.relax_t.set(getattr(fl, "openfoam_relax_turbulence", 0.6))
            self.relax_g.set(getattr(fl, "openfoam_relax_transition", 0.6))
            self.relax_preset.set(self.RELAX_LABELS.get(getattr(fl, "openfoam_relax_preset", "padrão"),
                                                        self.RELAX_LABELS["personalizado"]))
        finally:
            self._relax_lock = False

    def apply_to_config(self, config: Any) -> None:
        fl = config.flow
        fl.openfoam_launcher = self.launcher.get()
        fl.openfoam_bashrc = self.bashrc.get("") or None
        fl.openfoam_workers = int(self.workers.get(fl.openfoam_workers) or fl.openfoam_workers)
        fl.openfoam_iterations = int(self.iters.get(fl.openfoam_iterations) or fl.openfoam_iterations)
        fl.openfoam_procs = max(int(self.procs.get(1) or 1), 1)
        fl.openfoam_model = self.model.get()
        fl.openfoam_auto_stop = bool(self.auto_stop.get())
        fl.openfoam_urans_mode = self._key(self.URANS_MODES, self.urans_mode.get(), "off")
        fl.openfoam_urans_alphas = self._urans_alpha_list()
        fl.openfoam_urans_scheme = self._key(self.URANS_SCHEMES, self.urans_scheme.get(), "backward")
        fl.openfoam_urans_preset = self._key(self.URANS_PRESETS_LABELS, self.urans_preset.get(), "preciso")
        fl.openfoam_urans_auto_stop = bool(self.urans_auto.get())
        try:
            fl.openfoam_urans_dt = float(self.dt.get(fl.openfoam_urans_dt))
            fl.openfoam_urans_time = float(self.t_end.get(fl.openfoam_urans_time))
        except (TypeError, ValueError):
            pass
        tu = self.tu.get(None)
        if tu is not None:
            fl.openfoam_turbulence = float(tu) / 100.0
        rv = self._relax_values()
        fl.openfoam_relax_preset = self._key(self.RELAX_LABELS, self.relax_preset.get(), "personalizado")
        fl.openfoam_algorithm = rv["algorithm"]
        fl.openfoam_relax_u = min(max(rv["relax_u"], 0.05), 1.0)
        fl.openfoam_relax_p = min(max(rv["relax_p"], 0.05), 1.0)
        fl.openfoam_relax_turbulence = min(max(rv["relax_turbulence"], 0.05), 1.0)
        fl.openfoam_relax_transition = min(max(rv["relax_transition"], 0.05), 1.0)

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

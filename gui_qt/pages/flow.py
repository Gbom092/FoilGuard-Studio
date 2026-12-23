"""Escoamento 2D (PySide6): método de painéis e túnel de vento LBM-LES.

Mesmos cálculos da aba clássica (``gui/flow_interface.py``). O túnel roda
numa thread própria e a interface só redesenha o último quadro (a janela
continua respondendo). A polar LBM e a verificação de pasta rodam como
análise da página (progresso, log e cancelar).
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from gui_qt.pages.spec import SpecPage
from gui_qt.widgets import ComboBox, Card, Choice, ChartDeck, Grid, NumField, TextField, fill_table, hint, table

FIELDS = {"vorticity": ("Vorticidade ω·c/U∞", "RdBu_r", 12.0), "speed": ("Velocidade |u|/U∞", "viridis", None),
          "pressure": ("Pressão Cp", "cividis", None)}
MESHES = {"uniforme": "Uniforme (interativa)", "rapida": "Refinada rápida (256 células/corda)",
          "media": "Refinada média (512 células/corda)", "fina": "Refinada fina (1024 células/corda)"}
BACKENDS = {"cupy": "GPU (CuPy)", "numba": "CPU (numba)", "numpy": "CPU (NumPy)"}
COLLISIONS = {"bgk": "BGK", "regularized": "Regularizada (experimental)"}
SGS = {"auto": "Automático", "vreman": "Vreman", "smagorinsky": "Smagorinsky", "none": "Nenhum (DNS)"}
FRAME_MS = 70


class FlowPage(SpecPage):
    attr = "flow_tab"
    title = "Escoamento 2D: painéis e túnel de vento LBM-LES"
    pills = ("Cp e linhas de corrente", "túnel ao vivo")
    run_text = "Rodar a polar LBM (varredura de α)"
    uses_folder = False

    def __init__(self, app: Any) -> None:
        from flow.lbm import available_backends

        self.airfoil = None
        self.tunnel = None
        self._spec = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._stop = threading.Event()
        self._pending_alpha: Optional[float] = None
        self._steps_per_frame = 20
        self._error: Optional[str] = None
        self._image = None
        self._backends = available_backends()
        self.mode = "sweep"
        self._sweep_state: Dict[str, Any] = {}
        self.last_lbm_polar: Optional[Path] = None
        self._panel = None
        self._panel_polar = None
        super().__init__(app)
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def _build_outputs_card(self) -> None:
        self.generate_plots, self.generate_report = QCheckBox(), QCheckBox()

    # -- formulário ---------------------------------------------------------- #
    def extra_form_top(self, form: QVBoxLayout) -> None:
        from flow.lbm import HAS_CUPY, HAS_NUMBA
        from flow.lbm_sweep import gpu_names

        c = Card("Perfil")
        self.foil_combo = ComboBox()
        self.foil_combo.currentTextChanged.connect(self._from_combo)
        c.add(self.foil_combo)
        row = QHBoxLayout()
        for text, fn in (("Perfis da seleção", self.refresh_profiles), ("Abrir .dat…", self._open_file)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.naca = QLineEdit("2412")
        self.naca.setMaximumWidth(70)
        row.addWidget(self.naca)
        b = QPushButton("NACA 4 dígitos")
        b.clicked.connect(self._load_naca)
        row.addWidget(b)
        c.add_layout(row)
        self.foil_info = hint("Nenhum perfil carregado.")
        c.add(self.foil_info)
        form.addWidget(c)

        c = Card("Método de painéis (invíscido)")
        g = Grid(2)
        self.panel_alpha = g.add("α [°]", NumField(4.0))
        self.panel_n = g.add("Painéis", NumField(160, "int"))
        c.add_layout(g)
        row = QHBoxLayout()
        for text, fn in (("Cp e linhas de corrente", self.run_panels), ("Polar invíscida", self.run_panel_polar)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        c.add(hint("Instantâneo. Sem viscosidade: não prevê arrasto nem estol."))
        form.addWidget(c)
        self.panel_alpha.editingFinished.connect(lambda: self.airfoil is not None and self.run_panels())

        c = Card("Túnel de vento LBM-LES")
        g = Grid(2)
        self.lbm_re = g.add("Reynolds", NumField(3000, width=100),
                            "Camada limite resolvida até Re ≈ 5 mil (uniforme, nx 320), 25 mil (rápida), 100 mil "
                            "(média), 400 mil (fina). Acima disso os números ficam qualitativos.")
        self.lbm_nx = g.add("Malha nx", NumField(320, "int"), "Só para a malha Uniforme. ny = nx/2.")
        self.lbm_steps = g.add("Passos/quadro", NumField(20, "int"))
        self.field = g.add("Campo", Choice({k: v[0] for k, v in FIELDS.items()}))
        c.add_layout(g)
        row = QHBoxLayout()
        row.addWidget(QLabel("α"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(-20, 50)  # meio grau
        self.alpha_slider.setValue(8)
        self.alpha_slider.valueChanged.connect(self._alpha_changed)
        row.addWidget(self.alpha_slider, 1)
        self.alpha_label = QLabel("4.0°")
        row.addWidget(self.alpha_label)
        c.add_layout(row)
        g = Grid(1)
        self.mesh = g.add("Malha", Choice(MESHES))
        self.backend = g.add("Motor", Choice({b: BACKENDS[b] for b in self._backends}))
        self.collision = g.add("Colisão", Choice(COLLISIONS))
        self.sgs = g.add("Subgrade", Choice(SGS))
        c.add_layout(g)
        self.bouzidi = QCheckBox("Contorno interpolado (Bouzidi)")
        self.bouzidi.setChecked(True)
        self.levels = QCheckBox("Mostrar caixas dos níveis")
        self.levels.setChecked(True)
        c.add(self.bouzidi)
        c.add(self.levels)
        row = QHBoxLayout()
        for text, fn in (("▶ Iniciar", self.start_tunnel), ("❚❚ Pausar", self.pause_tunnel),
                         ("↺ Reiniciar", self.reset_tunnel), ("Estimar custo", self._estimate)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        self.lbm_estimate = hint("")
        c.add(self.lbm_estimate)
        if not HAS_NUMBA and not HAS_CUPY:
            c.add(hint("numba não instalado: rodando em NumPy (mais lento). pip install numba acelera ~10x; uma "
                       "GPU NVIDIA com pip install cupy-cuda12x, ~100x."))
        form.addWidget(c)

        c = Card("Polar LBM (varredura de α)")
        c.add(hint("Usa Reynolds, malha, colisão e subgrade do túnel acima. Cada dispositivo roda um α inteiro; "
                   "quem termina pega o próximo. O botão azul embaixo roda a varredura."))
        g = Grid(2)
        self.sw_a0 = g.add("α inicial [°]", NumField(-2.0))
        self.sw_a1 = g.add("α final [°]", NumField(12.0))
        self.sw_da = g.add("Passo [°]", NumField(2.0))
        self.sw_ft = g.add("Travessias máx./α", NumField(20.0),
                           "Limite por ângulo; para antes se a média periódica convergir.")
        c.add_layout(g)
        names = gpu_names()
        g = Grid(1)
        self.sw_devices = g.add("Dispositivos", TextField("todas" if names else "cpu"),
                                "'todas', números de GPU separados por vírgula (ex.: 0,1,2) ou 'cpu'.")
        c.add_layout(g)
        c.add(hint("\n".join(f"GPU {i}: {n}" for i, n in enumerate(names)) or "Nenhuma GPU (CuPy): roda na CPU."))
        self.sw_snap = QCheckBox("Salvar figura do campo de cada α")
        c.add(self.sw_snap)
        self.to_sel = QPushButton("Enviar a polar LBM para a pasta da seleção")
        self.to_sel.setEnabled(False)
        self.to_sel.clicked.connect(self.sweep_to_selection)
        c.add(self.to_sel)
        self.sw_status = hint("")
        c.add(self.sw_status)
        form.addWidget(c)

        c = Card("Verificação de geometrias")
        b = QPushButton("Verificar uma pasta (painéis × XFOIL invíscido)…")
        b.clicked.connect(self.run_crosscheck)
        c.add(b)
        form.addWidget(c)

    def build_results(self, results: QVBoxLayout) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.deck = ChartDeck("Gráficos")
        self.deck.available = True
        self.deck.set_views("Painéis", [])
        results.addWidget(self.deck, 1)
        # Túnel: figura própria, atualizada quadro a quadro (sem recriar a figura).
        tw = QWidget()
        lay = QVBoxLayout(tw)
        lay.setContentsMargins(0, 8, 0, 0)
        self.fig_lbm = Figure(figsize=(8, 6), dpi=100)
        gs = self.fig_lbm.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.35)
        self.ax_field = self.fig_lbm.add_subplot(gs[0])
        self.ax_hist = self.fig_lbm.add_subplot(gs[1])
        self.canvas_lbm = FigureCanvasQTAgg(self.fig_lbm)
        lay.addWidget(self.canvas_lbm, 1)
        row = QHBoxLayout()
        self.lbm_info = QLabel("Carregue um perfil e clique em ▶ Iniciar.")
        self.lbm_info.setObjectName("Hint")
        self.lbm_info.setWordWrap(True)
        row.addWidget(self.lbm_info, 1)
        b = QPushButton("Salvar quadro (PNG)…")
        b.clicked.connect(self.save_frame)
        row.addWidget(b)
        lay.addLayout(row)
        self.tunnel_index = self.deck.tabs.addTab(tw, "Túnel de vento")
        self.check_table = table(["perfil", "situação", "ΔCL rms", "dCL/dα", "ΔCM", "quina", "ruído", "problemas"])
        self.check_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.check_index = self.deck.tabs.addTab(self.check_table, "Verificação")
        self.summary = self.check_table

    def show_rows(self, rows) -> None:
        pass

    def set_palette(self, palette) -> None:
        super().set_palette(palette)
        self._style_lbm()

    def _style_lbm(self) -> None:
        pal = getattr(self.app, "palette", None)
        if pal is None:
            return
        self.fig_lbm.set_facecolor(pal.card)
        for ax in (self.ax_field, self.ax_hist):
            ax.set_facecolor(pal.card)
            ax.tick_params(colors=pal.text)
            for sp in ax.spines.values():
                sp.set_color(pal.grid)
            ax.xaxis.label.set_color(pal.text)
            ax.yaxis.label.set_color(pal.text)
            ax.title.set_color(pal.text)
        self.canvas_lbm.draw_idle()

    # -- perfil ----------------------------------------------------------------- #
    def _selection_airfoils(self) -> Dict[str, Any]:
        return dict(getattr(getattr(self.app.pages.get("selection_tab"), "last_result", None), "airfoils", {})
                    or {})

    def refresh_profiles(self) -> None:
        foils = self._selection_airfoils()
        res = getattr(self.app.pages.get("selection_tab"), "last_result", None)
        winners = list(getattr(res, "winners", []) or [])
        names = [n for n in winners if n in foils] + sorted(n for n in foils if n not in winners)
        if not names:
            QMessageBox.information(self, "Perfis", "Rode a Seleção (Perfil 2D) ou abra um .dat.")
            return
        self.foil_combo.blockSignals(True)
        self.foil_combo.clear()
        self.foil_combo.addItems(names)
        self.foil_combo.blockSignals(False)
        self._from_combo(names[0])

    def _from_combo(self, name: str) -> None:
        foil = self._selection_airfoils().get(name)
        if foil is not None:
            self.set_airfoil(foil)

    def _open_file(self) -> None:
        from xfoil.geometry import Airfoil, GeometryError

        path, _ = QFileDialog.getOpenFileName(self, "Abrir perfil", "", "Perfis (*.dat *.txt *.csv);;Todos (*.*)")
        if not path:
            return
        try:
            foil = Airfoil.from_file(path)
            foil.validate(repair=True)
        except (GeometryError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Perfil", str(exc))
            return
        self.set_airfoil(foil)

    def _load_naca(self) -> None:
        from xfoil.geometry import Airfoil, GeometryError

        try:
            self.set_airfoil(Airfoil.naca4(self.naca.text().strip()))
        except (GeometryError, ValueError) as exc:
            QMessageBox.warning(self, "NACA", str(exc))

    def set_airfoil(self, foil) -> None:
        self.pause_tunnel()
        self.airfoil = foil
        with self._lock:
            self.tunnel = None
        try:
            self.foil_info.setText(f"{foil.name} · espessura {foil.max_thickness() * 100:.1f}% · arqueamento "
                                   f"{foil.max_camber() * 100:.1f}%")
        except Exception:  # noqa: BLE001
            self.foil_info.setText(foil.name)
        self.run_panels()

    def _require(self) -> bool:
        if self.airfoil is None and self.naca.text().strip():
            # Sem perfil carregado: usa o NACA digitado ao lado (em vez de só avisar).
            self._load_naca()
        if self.airfoil is None:
            QMessageBox.information(self, "Perfil", "Carregue um perfil (.dat, da seleção ou um NACA de 4 dígitos).")
            return False
        return True

    # -- painéis ------------------------------------------------------------------ #
    def _solver(self):
        from flow.panel import HessSmith, resample_for_panels

        n = max(int(self.panel_n.get(160) or 160), 40)
        x, y = resample_for_panels(self.airfoil.x, self.airfoil.y, n)
        return HessSmith(x, y)

    def run_panels(self) -> None:
        if not self._require():
            return
        alpha = float(self.panel_alpha.get(0.0) or 0.0)
        try:
            hs = self._solver()
            sol = hs.solve(alpha)
            gx, gy = np.meshgrid(np.linspace(-0.3, 1.3, 200), np.linspace(-0.4, 0.4, 100))
            u, v = hs.velocity_field(gx, gy, sol)
        except (ValueError, np.linalg.LinAlgError) as exc:
            QMessageBox.warning(self, "Painéis", f"Falha no método de painéis: {exc}")
            return
        self._panel = (hs, sol, alpha, gx, gy, u, v)
        views = [("Cp", self._paint_cp, "Distribuição de pressão (−Cp) no extradorso e intradorso."),
                 ("Campo e linhas de corrente", self._paint_field, "|V|/V∞ do escoamento potencial.")]
        if self._panel_polar is not None:
            views.append(("Polar invíscida", self._paint_polar, ""))
        self.deck.set_views("Painéis", views)
        self.deck.tabs.setCurrentIndex(self.deck.groups["Painéis"]["index"])

    def _series(self):
        pal = getattr(self.app, "palette", None)
        return tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73"))

    def _paint_cp(self, fig) -> None:
        hs, sol, alpha, *_ = self._panel
        s = self._series()
        ax = fig.add_subplot(111)
        up = sol.upper
        ax.plot(sol.xc[up], -sol.cp[up], color=s[1 % len(s)], lw=1.8, label="extradorso")
        ax.plot(sol.xc[~up], -sol.cp[~up], color=s[2 % len(s)], lw=1.8, ls="--", label="intradorso")
        ax.set_xlabel("x/c")
        ax.set_ylabel("−Cp")
        ax.set_title(f"{self.airfoil.name} · α = {alpha:.1f}° · CL = {sol.cl:.3f} (K-J {sol.cl_kj:.3f}) · "
                     f"CM¼ = {sol.cm_c4:.3f}")
        ax.legend(loc="upper right")

    def _paint_field(self, fig) -> None:
        hs, sol, alpha, gx, gy, u, v = self._panel
        pal = getattr(self.app, "palette", None)
        ax = fig.add_subplot(111)
        speed = np.hypot(u, v)
        mesh = ax.pcolormesh(gx, gy, speed, cmap="viridis", shading="auto", vmin=0.0,
                             vmax=float(np.nanpercentile(speed, 99.5)))
        ax.streamplot(gx, gy, np.nan_to_num(u), np.nan_to_num(v), color="white", linewidth=0.6, density=1.4,
                      arrowsize=0.6)
        ax.fill(hs.x, hs.y, color=getattr(pal, "muted", "#333333"), zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.4, 0.4)
        ax.set_title(f"|V|/V∞ e linhas de corrente (potencial) · α = {alpha:.1f}°")
        ax.grid(False)
        fig.colorbar(mesh, ax=ax, fraction=0.03, pad=0.01, shrink=0.9)

    def run_panel_polar(self) -> None:
        if not self._require():
            return
        data = self._solver().polar(np.arange(-6.0, 14.01, 1.0))
        self._panel_polar = data
        if self._panel is None:
            self.run_panels()
        else:
            self.run_panels()
        self.deck.select("Painéis", "Polar invíscida")

    def _paint_polar(self, fig) -> None:
        data = self._panel_polar
        s = self._series()
        ax = fig.add_subplot(111)
        ax.plot(data["alpha"], data["CL"], color=s[1 % len(s)], marker="o", ms=3, label="CL")
        ax2 = ax.twinx()
        ax2.plot(data["alpha"], data["CM"], color=s[2 % len(s)], marker="s", ms=3, ls="--", label="CM¼")
        ax2.grid(False)
        slope = np.polyfit(data["alpha"], data["CL"], 1)
        ax.set_xlabel("α [°]")
        ax.set_ylabel("CL")
        ax2.set_ylabel("CM¼")
        ax.set_title(f"{self.airfoil.name}: polar invíscida · dCL/dα = {slope[0]:.4f}/° · α(L=0) = "
                     f"{-slope[1] / slope[0]:.2f}°")

    # -- túnel de vento ---------------------------------------------------------------- #
    def _alpha_changed(self, v: int) -> None:
        a = v / 2.0
        self.alpha_label.setText(f"{a:.1f}°")
        self._pending_alpha = a

    def tunnel_spec(self) -> Dict[str, Any]:
        return {"mesh": self.mesh.get() or "uniforme", "nx": max(int(self.lbm_nx.get(320) or 320), 80),
                "backend": self.backend.get() or self._backends[0], "collision": self.collision.get() or "bgk",
                "sgs": self.sgs.get() or "auto", "interpolated": self.bouzidi.isChecked()}

    def _build_tunnel(self, spec: Dict[str, Any], re: float, alpha: float):
        from flow.lbm import REFINEMENT_PRESETS, LBMSolver, LBMWindTunnel
        from flow.panel import resample_for_panels

        xr, yr = resample_for_panels(self.airfoil.x, self.airfoil.y, 200)
        common = dict(alpha_deg=alpha, reynolds=re, backend=spec["backend"], collision=spec["collision"],
                      sgs=spec["sgs"], interpolated=spec["interpolated"])
        if spec["mesh"] == "uniforme":
            return LBMWindTunnel(xr, yr, nx=spec["nx"], ny=spec["nx"] // 2, **common)
        chord, levels = REFINEMENT_PRESETS[spec["mesh"]]
        return LBMSolver(xr, yr, chord_cells=chord, n_levels=levels, **common)

    def _estimate(self) -> None:
        if not self._require():
            return
        spec = self.tunnel_spec()
        re = float(self.lbm_re.get(3000) or 3000)
        try:
            t = self._build_tunnel(dict(spec, backend="numpy"), re, 0.0)
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Túnel de vento", str(exc))
            return
        per_ft = t.work_per_step * t.chord_cells / t.u_in / t.fine_steps_per_step
        rate = {"numpy": 4e6, "numba": 3e7, "cupy": 1.5e9}.get(spec["backend"], 3e7)
        warn = ""
        if re > t.resolvable_reynolds:
            warn = (f"\nA malha só resolve a camada limite até Re ≈ {t.resolvable_reynolds:,.0f}; acima disso o "
                    "resultado é qualitativo.")
        self.lbm_estimate.setText(f"{t.describe().rsplit('; motor', 1)[0]}\n{per_ft:.2e} atualizações por "
                                  f"travessia da corda; 20 travessias ≈ {20 * per_ft / rate / 60:.0f} min "
                                  f"(estimativa grosseira para {spec['backend']})." + warn)

    def _ensure_tunnel(self) -> bool:
        if not self._require():
            return False
        spec = self.tunnel_spec()
        re = float(self.lbm_re.get(3000) or 3000)
        with self._lock:
            t = self.tunnel
            if t is None or self._spec != spec:
                try:
                    self.tunnel = self._build_tunnel(spec, re, self.alpha_slider.value() / 2.0)
                except (ValueError, RuntimeError) as exc:
                    QMessageBox.warning(self, "Túnel de vento", str(exc))
                    return False
                self._spec = spec
                self._image = None
            elif abs(t.reynolds - re) > 1e-9:
                t.set_reynolds(re)
        return True

    def start_tunnel(self) -> None:
        if not self._ensure_tunnel():
            return
        self.deck.tabs.setCurrentIndex(self.tunnel_index)
        self._error = None
        self._steps_per_frame = max(int(self.lbm_steps.get(20) or 20), 1)
        self._running.set()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="tunel-lbm")
            self._thread.start()
        if self.tunnel is not None and self.tunnel.backend == "numba" and self.tunnel.steps_done == 0:
            self.lbm_info.setText("Compilando o kernel numba (só na primeira vez)…")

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
            with self._lock:
                t = self.tunnel
                if t is None:
                    self._running.clear()
                    continue
                if self._pending_alpha is not None and abs(self._pending_alpha - t.alpha) > 1e-9:
                    t.set_alpha(self._pending_alpha)
                self._pending_alpha = None
                try:
                    t.step(self._steps_per_frame)
                except FloatingPointError as exc:
                    self._error = str(exc)
                    self._running.clear()
                    continue
            time.sleep(0.001)

    def _refresh(self) -> None:
        self._steps_per_frame = max(int(self.lbm_steps.get(20) or 20), 1)
        if self._error:
            QMessageBox.warning(self, "Túnel de vento", self._error)
            self._error = None
        now = time.time()
        if (self._running.is_set() and self.tunnel is not None and self.isVisible()
                and now - getattr(self, "_last_draw", 0.0) >= 4.0 * getattr(self, "_draw_cost", 0.0)):
            self.draw_tunnel()
            self._draw_cost = time.time() - now
            self._last_draw = time.time()
        if self._sweep_state and self.job.running:
            self._sweep_text()

    def draw_tunnel(self) -> None:
        import matplotlib

        from plots.flow_plots import lbm_view

        key = self.field.get() or "vorticity"
        label, cmap, vlim = FIELDS[key]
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
            tau, re_eff, ftt, alpha, backend, sgs, re_res, desc = (
                t.tau, t.effective_reynolds, t.flow_through_times, t.alpha, t.backend, t.sgs,
                t.resolvable_reynolds, t.describe())
        pal = getattr(self.app, "palette", None)
        solid = getattr(pal, "muted", "#444444")
        ax = self.ax_field
        if self._image is None or self._image.get_array().shape != data.shape or getattr(self, "_img_key", "") != key:
            ax.clear()
            vmin, vmax = ((0.0, 1.8) if key == "speed" else (-2.5, 1.0)) if vlim is None else (-vlim, vlim)
            cmap_obj = matplotlib.colormaps[cmap].with_extremes(bad=solid)
            self._image = ax.imshow(data, origin="lower", cmap=cmap_obj, vmin=vmin, vmax=vmax,
                                    interpolation="bilinear", aspect="equal", extent=extent)
            (self._outline,) = ax.fill(*outline, color=solid, zorder=3)
            self._boxes = []
            for x0, x1, y0, y1 in boxes:
                (ln,) = ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="white", lw=0.5, ls=":",
                                alpha=0.7)
                self._boxes.append(ln)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.grid(False)
            self._img_key = key
        else:
            self._image.set_data(data)
            self._outline.set_xy(np.column_stack(outline))
        for ln in self._boxes:
            ln.set_visible(self.levels.isChecked())
        ax.set_title(f"{self.airfoil.name if self.airfoil else ''} · α = {alpha:.1f}° · {label}", fontsize=10)
        s = self._series()
        axh = self.ax_hist
        axh.clear()
        if hist.shape[0] > 1:
            axh.plot(hist[:, 0], hist[:, 1], color=s[1 % len(s)], lw=1.2, label="CL")
            axh.plot(hist[:, 0], hist[:, 2], color=s[2 % len(s)], lw=1.2, ls="--", label="CD")
            if np.isfinite(stats["cl"]):
                axh.axhline(stats["cl"], color=s[1 % len(s)], lw=0.8, ls=":")
                axh.axhline(stats["cd"], color=s[2 % len(s)], lw=0.8, ls=":")
            axh.legend(loc="upper left", ncol=2, fontsize=8)
        axh.set_xlabel("travessias da corda (t·U/c)")
        self._style_lbm()
        if stats["periodic"]:
            regime = f"periódico, St = {stats['strouhal']:.2f} (f·c/U)"
        elif np.isfinite(stats["cl"]):
            regime = "estacionário"
        else:
            regime = "transitório"
        requested = float(self.lbm_re.get(0) or 0)
        warn = ""
        if re_eff < requested * 0.98:
            warn += f" · Re limitado pela malha (τ {tau:.5f})"
        if requested > re_res:
            warn += f" · camada limite resolvida só até Re ≈ {re_res:,.0f}: qualitativo"
        self.lbm_info.setText(f"{desc} · Re efetivo {re_eff:,.0f} · LES {sgs} · t·U/c = {ftt:.2f} · motor {backend}"
                              f"\nCL ≈ {stats['cl']:.3f} · CD ≈ {stats['cd']:.3f} · regime {regime}; média "
                              f"{'convergida' if stats['converged'] else 'ainda variando'}" + warn)

    def save_frame(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Salvar quadro", "tunel.png", "PNG (*.png)")
        if path:
            self.fig_lbm.savefig(path, dpi=150, bbox_inches="tight")

    # -- polar LBM e verificação: análises da página -------------------------------- #
    def start(self) -> None:
        from flow.lbm_sweep import alpha_range, parse_devices

        if not self._require():
            return
        try:
            self._alphas = alpha_range(float(self.sw_a0.get(-2.0)), float(self.sw_a1.get(12.0)),
                                       float(self.sw_da.get(2.0)))
            devices = parse_devices(self.sw_devices.get("todas"))
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Polar LBM", str(exc))
            return
        spec = self.tunnel_spec()
        spec.pop("backend", None)
        if spec["mesh"] == "uniforme" and QMessageBox.question(
                self, "Polar LBM", "A malha Uniforme tem só ~1,4 corda de altura entre as paredes do túnel: o "
                                   "bloqueio aumenta CL e CD, cada vez mais com o α. Para números, use uma malha "
                                   "Refinada.\n\nRodar assim mesmo?") != QMessageBox.Yes:
            return
        self.pause_tunnel()
        self.mode = "sweep"
        self._sweep_spec = spec
        self._devices = devices[:len(self._alphas)]
        self._sweep_state = {"devices": {d: "aguardando" for d in self._devices}, "done": 0,
                             "total": len(self._alphas), "t0": time.time()}
        self._sweep_args = dict(re=float(self.lbm_re.get(3000) or 3000), max_ft=max(float(self.sw_ft.get(20.0)
                                                                                         or 20.0), 0.5),
                                snap=self.sw_snap.isChecked())
        self._foil = self.airfoil
        super().start()

    def run_crosscheck(self, folder: str = "") -> None:
        if self.job.running:
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Pasta de perfis a verificar")
            if not folder:
                return
        self.mode = "check"
        self._check_folder = folder
        super().start()

    def execute(self, context):
        rep = context.reporter
        if self.mode == "check":
            from flow.crosscheck import crosscheck_folder
            from xfoil.geometry import load_airfoil_folder
            from xfoil.runner import XfoilNotFoundError, find_xfoil

            try:
                exe = find_xfoil(context.config.xfoil.executable)
            except XfoilNotFoundError:
                exe = None
                rep.message("XFOIL não encontrado: só a verificação geométrica e os painéis.")
            airfoils, failures = load_airfoil_folder(self._check_folder, deduplicate=False)
            if not airfoils:
                raise ValueError("Nenhum perfil legível na pasta.")
            rep.stage("Painéis × XFOIL invíscido")
            results = crosscheck_folder(airfoils, exe, progress=lambda k, n, name: rep.progress(k, n, name, "ok"))
            return {"kind": "check", "results": results, "failures": failures}
        from flow.lbm_sweep import run_sweep
        from flow.panel import resample_for_panels

        foil, a = self._foil, self._sweep_args
        xr, yr = resample_for_panels(foil.x, foil.y, 200)
        out = Path(context.config.runtime.outputs_dir)
        snaps = out / "plots" / "lbm_sweep" / foil.name if a["snap"] else None
        st = self._sweep_state

        def progress(event: str, dev: str, alpha, data) -> None:
            if event == "start":
                st["devices"][dev] = f"α {alpha:+.1f}° iniciando"
            elif event == "progress":
                done, total, cl, cd = data
                st["devices"][dev] = f"α {alpha:+.1f}° {done:4.1f}/{total:g}  CL {cl:.3f}"
            elif event in ("done", "diverged", "error"):
                st["done"] += 1
                st["devices"][dev] = f"α {alpha:+.1f}° {data.status} ({data.seconds / 60:.1f} min)"
                rep.progress(st["done"], st["total"], f"α {alpha:+.1f}°", "ok" if event == "done" else event)
            elif event == "fatal":
                st["devices"][dev] = f"falhou: {data}"

        rep.stage(f"Polar LBM de {foil.name}: {len(self._alphas)} ângulos")
        points = run_sweep(xr, yr, self._alphas, a["re"], self._sweep_spec, self._devices, a["max_ft"],
                           name=foil.name, snapshot_dir=snaps, progress=progress, cancelled=rep.cancelled)
        path = None
        if points and any(p.usable for p in points):
            from flow.lbm_sweep import save_sweep

            path = save_sweep(points, foil.name, a["re"], out / "coefficients")
        return {"kind": "sweep", "points": list(points), "path": path, "name": foil.name, "re": a["re"]}

    def _sweep_text(self) -> None:
        from flow.lbm_sweep import device_label

        st = self._sweep_state
        el = (time.time() - st.get("t0", time.time())) / 60
        lines = [f"{st.get('done', 0)}/{st.get('total', 0)} ângulos · {el:.1f} min"]
        for d, txt in st.get("devices", {}).items():
            try:
                name = device_label(d).split(" (")[0]
            except Exception:  # noqa: BLE001
                name = str(d)
            lines.append(f"{name}: {txt}")
        self.sw_status.setText("\n".join(lines))

    def on_success(self, result) -> None:
        if not isinstance(result, dict):
            return
        if result["kind"] == "check":
            self._show_check(result["results"], result["failures"])
            if getattr(self, "_sweep_result", None) is not None:
                self.last_result = self._sweep_result
            return
        self._sweep_result = result
        self.show_result(result)

    def show_result(self, result) -> None:
        if not isinstance(result, dict) or result.get("kind") != "sweep":
            return
        self._sweep_result = result
        if self._sweep_state:
            self._sweep_text()
        self.last_lbm_polar = Path(result["path"]) if result.get("path") else None
        self.to_sel.setEnabled(self.last_lbm_polar is not None)
        if self.last_lbm_polar is not None:
            self.log.append_line("INFO", f"Polar LBM gravada em {self.last_lbm_polar}")
        self.deck.set_views("Polar LBM", [("CL × α e CL × CD", self._paint_sweep,
                                           "LBM-LES 2D; × = não convergido.")])
        self.deck.tabs.setCurrentIndex(self.deck.groups["Polar LBM"]["index"])

    def _paint_sweep(self, fig) -> None:
        r = self._sweep_result
        points = r["points"]
        s = self._series()
        ax1, ax2 = fig.subplots(1, 2)
        ok = [p for p in points if p.usable]
        a = np.array([p.alpha for p in ok])
        cl = np.array([p.cl for p in ok])
        cd = np.array([p.cd for p in ok])
        conv = np.array([p.converged for p in ok], dtype=bool)
        if a.size:
            ax1.plot(a, cl, color=s[1 % len(s)], lw=1, alpha=0.6)
            ax2.plot(cd, cl, color=s[1 % len(s)], lw=1, alpha=0.6)
            for mask, mk, col, lab in ((conv, "o", s[1 % len(s)], "convergido"),
                                       (~conv, "x", s[2 % len(s)], "não convergido")):
                if np.any(mask):
                    ax1.plot(a[mask], cl[mask], mk, color=col, ms=6, label=lab)
                    ax2.plot(cd[mask], cl[mask], mk, color=col, ms=6)
            ax1.legend(fontsize=8)
        ax1.set_xlabel("α [°]")
        ax1.set_ylabel("CL")
        ax2.set_xlabel("CD")
        ax2.set_ylabel("CL")
        bad = [p for p in points if not p.usable]
        title = f"{r['name']} · LBM-LES 2D · Re = {r['re']:,.0f}".replace(",", ".")
        if bad:
            title += "\n" + ", ".join(f"α={p.alpha:g}°: {p.status}" for p in bad)
        fig.suptitle(title, fontsize=9)

    def _show_check(self, results, failures) -> None:
        def fmt(v: float, spec: str) -> str:
            return format(v, spec) if np.isfinite(v) else "—"

        rows = [[r.name, "OK" if r.ok else "VERIFICAR", fmt(r.cl_rms, ".3f"), fmt(r.slope_ratio, ".3f"),
                 fmt(r.cm_diff, ".3f"), fmt(r.max_kink_deg, ".0f"), fmt(r.noise, ".1e"), "; ".join(r.issues)]
                for r in results]
        rows += [[name, "ILEGÍVEL", "", "", "", "", "", reason] for name, reason in failures]
        fill_table(self.check_table, rows, numeric_from=2)
        bad = sum(not r.ok for r in results)
        self.app.set_status(f"Verificação: {len(results) - bad} OK, {bad} a verificar.")
        self.deck.tabs.setCurrentIndex(self.check_index)

    def sweep_to_selection(self) -> None:
        if self.last_lbm_polar is None:
            return
        target = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.last_lbm_polar, target / self.last_lbm_polar.name)
        self.app.set_status(f"Polar LBM copiada para {target}: entra na próxima seleção.")

    def shutdown(self) -> None:
        self._stop.set()
        self._running.clear()
        if self.job.running:
            self.job.cancel()

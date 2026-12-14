"""Ferramentas de perfil 2D: flape, editor de perfil e comparação com túnel."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, List, Optional

from core.config import AppConfig
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext


def _floats(text: str) -> List[float]:
    out = []
    for tok in str(text or "").replace(";", " ").replace(",", " ").split():
        try:
            out.append(float(tok))
        except ValueError:
            continue
    return out


class AirfoilPicker(ttk.Frame):
    """Arquivo ``.dat`` ou NACA de 4 dígitos, com atalho para o vencedor da seleção."""

    def __init__(self, master, app, label: str = "Perfil", default: str = "NACA2412") -> None:
        super().__init__(master)
        self.app = app
        self.var = tk.StringVar(value=default)
        ttk.Label(self, text=label).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Entry(self, textvariable=self.var).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(self, text="Abrir…", command=self._browse).grid(row=0, column=2, padx=2)
        ttk.Button(self, text="Vencedor da seleção", command=self._winner).grid(row=0, column=3, padx=2)
        ttk.Button(self, text="Perfil ativo", command=self._active).grid(row=0, column=4, padx=2)
        self.columnconfigure(1, weight=1)
        active = getattr(app, "active", None)
        if active is not None and active.spec:
            self.var.set(active.spec)

    def _active(self) -> None:
        active = getattr(self.app, "active", None)
        if active is None or not active.spec:
            messagebox.showinfo("Perfil", "Nenhum perfil ativo. Escolha um em 'Trocar perfil…' na barra do topo.",
                                parent=self)
            return
        self.var.set(active.spec)

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title="Perfil", filetypes=[("Perfis", "*.dat *.txt"), ("Todos", "*.*")])
        if path:
            self.var.set(path)

    def _winner(self) -> None:
        sel = getattr(self.app, "selection_tab", None)
        res = getattr(sel, "last_result", None)
        foil = None
        winners = list(getattr(res, "winners", []) or [])
        if winners:
            foil = (getattr(res, "airfoils", {}) or {}).get(winners[0])
        src = getattr(foil, "source", None)
        if src:
            self.var.set(str(src))
        elif foil is not None:
            import tempfile

            path = Path(tempfile.gettempdir()) / f"{foil.name}.dat"
            foil.to_dat(path)
            self.var.set(str(path))
        else:
            messagebox.showinfo("Perfil", "Rode a Seleção (TOPSIS) antes, ou escolha o arquivo.", parent=self)

    def load(self):
        from pipelines.airfoil_tools import load_airfoil

        return load_airfoil(self.var.get())


class _ToolTab(BaseTab):
    uses_profiles = False
    figure_title = ""
    _capture = False

    def start(self) -> None:
        # Os parâmetros só são lidos (e validados) ao executar; ao salvar a
        # configuração do programa esta aba não tem o que gravar.
        self._capture = True
        try:
            super().start()
        finally:
            self._capture = False

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=12)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=260)
        self.tree.column("v", width=170, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        self.view_button = ttk.Button(parent, text="Ver gráficos…", state="disabled", command=self._view)
        self.view_button.grid(row=1, column=0, sticky="w", pady=4)

    def _view(self) -> None:
        from gui.aircraft3d_tabs import ImageViewer

        if self.last_result is not None and self.last_result.figures:
            ImageViewer(self, self.figure_title, list(self.last_result.figures))

    def _show(self, result) -> None:
        self.tree.delete(*self.tree.get_children())
        for k, v in result.result.summary().items():
            self.tree.insert("", "end", values=(k, f"{v:.4g}" if isinstance(v, float) else v))
        for w in result.warnings:
            self.tree.insert("", "end", values=("atenção", w[:90]))
        self.view_button.state(["!disabled"])
        self._view()


# --------------------------------------------------------------------------- #
class FlapTab(_ToolTab):
    """Polares do perfil com flape defletido."""

    figure_title = "Flape"

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Perfil com flape (XFOIL)", "profiles_selection")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text=(
            "Gira a parte atrás da dobradiça (como o GDES › FLAP do XFOIL) e roda uma polar por deflexão, "
            "com o Reynolds e a faixa de α do projeto. Saem CLmax, αL0, cm0 e a eficácia τ por deflexão, "
            "comparada à teoria de perfil fino, e o momento de charneira 2D pelo Cp. Os perfis defletidos "
            "ficam gravados em .dat para usar nas seções da aeronave (flape 3D)."),
            foreground="#666666", wraplength=470, justify="left").pack(anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Flape")
        box.pack(fill="x", padx=6, pady=6)
        self.picker = AirfoilPicker(box, self.app)
        self.picker.grid(row=0, column=0, columnspan=2, sticky="ew", **PADDING)
        self.hinge = LabeledEntry(box, "Dobradiça x/c", 0.75, "float")
        self.yfrac = LabeledEntry(box, "Altura da dobradiça (0 = intradorso, 1 = extradorso)", 0.5, "float")
        self.deltas = LabeledEntry(box, "Deflexões [°]", "-10 5 10 15 20 30", "str",
                                   tooltip="Positivo = bordo de fuga para baixo. A deflexão 0 entra sempre.")
        self.ch_alphas = LabeledEntry(box, "α do momento de charneira [°]", "0 4 8", "str")
        for i, w in enumerate((self.hinge, self.yfrac, self.deltas, self.ch_alphas)):
            w.grid(row=1 + i, column=0, columnspan=2, sticky="ew")
        box.columnconfigure(0, weight=1)

    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        if not self._capture:
            return
        self._params = dict(airfoil=self.picker.load(), hinge=self.hinge.get(0.75), yfrac=self.yfrac.get(0.5),
                            deltas=_floats(self.deltas.get("")) or [10.0], ch=_floats(self.ch_alphas.get("")),
                            report=bool(self.generate_report.get()))

    def execute(self, context: RunContext):
        from pipelines.airfoil_tools import run_flap

        p = self._params
        return run_flap(context, p["airfoil"], p["hinge"], p["deltas"], p["yfrac"], p["ch"],
                        generate_report=p["report"])

    def on_success(self, result) -> None:
        self._show(result)


# --------------------------------------------------------------------------- #
class TunnelTab(_ToolTab):
    """Polar de túnel de vento × XFOIL liso e rugoso."""

    figure_title = "Túnel × XFOIL"

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Túnel de vento × XFOIL", "profiles_selection")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text=(
            "Carrega uma polar medida (arquivos do UIUC/Selig, CSV ou texto com colunas α, CL, CD, CM; o "
            "cabeçalho com os nomes é reconhecido) e compara com o XFOIL liso (transição livre) e rugoso "
            "(transição forçada perto do bordo de ataque) no mesmo Reynolds. Mostra a diferença de CLmax, de "
            "CDmin e o erro de CL na faixa comum."), foreground="#666666", wraplength=470,
            justify="left").pack(anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Dados")
        box.pack(fill="x", padx=6, pady=6)
        self.picker = AirfoilPicker(box, self.app)
        self.picker.grid(row=0, column=0, columnspan=3, sticky="ew", **PADDING)
        self.tunnel = tk.StringVar()
        ttk.Label(box, text="Polar do túnel").grid(row=1, column=0, sticky="w", padx=4)
        ttk.Entry(box, textvariable=self.tunnel).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(box, text="Abrir…", command=self._browse).grid(row=1, column=2, padx=2)
        self.re = LabeledEntry(box, "Reynolds do ensaio (0 = o do projeto)", 0.0, "float")
        self.xtr = LabeledEntry(box, "Transição forçada no caso rugoso (x/c)", 0.05, "float",
                                tooltip="Rugosidade de entelagem ou fita de transição: 0,02 a 0,1.")
        self.re.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.xtr.grid(row=3, column=0, columnspan=3, sticky="ew")
        box.columnconfigure(1, weight=1)

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title="Polar do túnel",
                                          filetypes=[("Polares", "*.txt *.dat *.csv *.pol"), ("Todos", "*.*")])
        if path:
            self.tunnel.set(path)

    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        if not self._capture:
            return
        path = self.tunnel.get().strip()
        if not path or not Path(path).is_file():
            raise ValueError("Escolha o arquivo da polar do túnel.")
        self._params = dict(airfoil=self.picker.load(), tunnel=path, re=self.re.get(0.0),
                            xtr=self.xtr.get(0.05), report=bool(self.generate_report.get()))

    def execute(self, context: RunContext):
        from pipelines.airfoil_tools import run_tunnel_compare

        p = self._params
        return run_tunnel_compare(context, p["airfoil"], p["tunnel"], p["re"], p["xtr"], generate_report=p["report"])

    def on_success(self, result) -> None:
        self._show(result)


# --------------------------------------------------------------------------- #
class AirfoilEditorTab(ttk.Frame):
    """Edição geométrica interativa de um perfil, com exportação em .dat."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        self.app = app
        self.base = None
        self.other = None
        self.current = None
        self.rowconfigure(1, weight=1)
        self.columnconfigure(1, weight=1)
        ttk.Label(self, text="Editor de perfil", font=("", 12, "bold")).grid(row=0, column=0, columnspan=2,
                                                                          sticky="w", padx=8, pady=(8, 2))
        left = ttk.Frame(self)
        left.grid(row=1, column=0, sticky="ns", padx=8, pady=6)
        right = ttk.Frame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=8, pady=6)
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        box = ttk.LabelFrame(left, text="Perfis")
        box.pack(fill="x", pady=4)
        self.picker = AirfoilPicker(box, app, "Base")
        self.picker.pack(fill="x", **PADDING)
        self.picker2 = AirfoilPicker(box, app, "Mistura com", default="NACA0012")
        self.picker2.pack(fill="x", **PADDING)
        ttk.Button(box, text="Carregar", command=self._load).pack(anchor="w", **PADDING)

        ed = ttk.LabelFrame(left, text="Edição (aplicada nesta ordem)")
        ed.pack(fill="x", pady=4)
        self.blend_w = LabeledEntry(ed, "Mistura (0 = base, 1 = segundo)", 0.0, "float")
        self.t_max = LabeledEntry(ed, "Espessura máxima [%] (0 = manter)", 0.0, "float")
        self.c_max = LabeledEntry(ed, "Arqueamento máximo [%] (vazio = manter)", "", "str")
        self.le = LabeledEntry(ed, "Fator do raio do bordo de ataque", 1.0, "float")
        self.te = LabeledEntry(ed, "Espessura do bordo de fuga [%] (vazio = manter)", "", "str")
        self.flap_x = LabeledEntry(ed, "Flape: dobradiça x/c", 0.75, "float")
        self.flap_d = LabeledEntry(ed, "Flape: deflexão [°] (0 = sem)", 0.0, "float")
        self.new_name = LabeledEntry(ed, "Nome do perfil novo", "", "str")
        for w in (self.blend_w, self.t_max, self.c_max, self.le, self.te, self.flap_x, self.flap_d, self.new_name):
            w.pack(fill="x")
        bar = ttk.Frame(left)
        bar.pack(fill="x", pady=6)
        ttk.Button(bar, text="Aplicar", command=self._apply).pack(side="left", padx=2)
        ttk.Button(bar, text="Salvar .dat…", command=self._save).pack(side="left", padx=2)
        ttk.Button(bar, text="Enviar para a seleção", command=self._send).pack(side="left", padx=2)
        rib = ttk.LabelFrame(left, text="Nervuras em DXF (perfil editado)")
        rib.pack(fill="x", pady=4)
        self.rib_chords = LabeledEntry(rib, "Cordas [mm] (lista ou raiz ponta nº)", "300 250 5", "str",
                                       tooltip="'300 250 280' = essas cordas; 'raiz ponta nº' com 3 números "
                                               "inteiros no fim gera cordas lineares: '300 250 5'.")
        self.rib_list = tk.BooleanVar(value=False)
        self.rib_spar_x = LabeledEntry(rib, "Longarina x/c", 0.25, "float")
        self.rib_shape = tk.StringVar(value="circulo")
        self.rib_w = LabeledEntry(rib, "Diâmetro / largura da longarina [mm]", 10.0, "float")
        self.rib_h = LabeledEntry(rib, "Altura da longarina [mm] (retângulo)", 10.0, "float")
        self.rib_skin = LabeledEntry(rib, "Chapeamento a descontar [mm]", 0.0, "float",
                                     tooltip="Entelagem ~0,1; balsa 1,5; compensado 0,8. O contorno da nervura "
                                             "é deslocado para dentro por esse valor.")
        self.rib_te = LabeledEntry(rib, "Espessura mínima no bordo de fuga [mm]", 1.0, "float")
        for w in (self.rib_chords, self.rib_spar_x, self.rib_w, self.rib_h, self.rib_skin, self.rib_te):
            w.pack(fill="x")
        rr = ttk.Frame(rib)
        rr.pack(fill="x")
        ttk.Checkbutton(rr, text="cordas da lista (não interpolar)", variable=self.rib_list).pack(side="left")
        ttk.Combobox(rr, textvariable=self.rib_shape, values=("circulo", "retangulo", "nenhum"), state="readonly",
                     width=10).pack(side="left", padx=6)
        ttk.Button(rib, text="Exportar DXF…", command=self._export_dxf).pack(anchor="w", **PADDING)

        self.info = tk.StringVar(value="Carregue um perfil.")
        ttk.Label(left, textvariable=self.info, justify="left", wraplength=360, foreground="#444444").pack(
            anchor="w", pady=4)

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(7, 4.5), dpi=100, layout="constrained")
        self.ax_geo, self.ax_tc = self.fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.3, 1]})
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def home_status(self) -> str:
        return "ferramenta interativa"

    def _load(self) -> None:
        try:
            self.base = self.picker.load()
            self.other = self.picker2.load() if self.picker2.var.get().strip() else None
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Perfil", str(exc), parent=self)
            return
        self.current = self.base
        self._draw()

    def _apply(self) -> None:
        from xfoil import shapes

        if self.base is None:
            self._load()
            if self.base is None:
                return
        try:
            foil = self.base
            w = self.blend_w.get(0.0)
            if w > 0 and self.other is not None:
                foil = shapes.blend(foil, self.other, w)
            t = self.t_max.get(0.0)
            if t > 0:
                foil = shapes.set_max_thickness(foil, t / 100.0)
            c = str(self.c_max.get("") or "").strip()
            if c:
                foil = shapes.set_max_camber(foil, float(c.replace(",", ".")) / 100.0)
            f = self.le.get(1.0)
            if abs(f - 1.0) > 1e-9:
                foil = shapes.scale_le_radius(foil, f)
            te = str(self.te.get("") or "").strip()
            if te:
                foil = shapes.set_te_thickness(foil, float(te.replace(",", ".")) / 100.0)
            d = self.flap_d.get(0.0)
            if abs(d) > 1e-9:
                foil = shapes.flapped(foil, self.flap_x.get(0.75), d)
            name = str(self.new_name.get("") or "").strip()
            foil.name = name or f"{self.base.name}_editado"
            if foil.has_self_intersection():
                raise ValueError("A edição criou um perfil que se cruza; reduza as mudanças.")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Edição", str(exc), parent=self)
            return
        self.current = foil
        self._draw()

    def _draw(self) -> None:
        from xfoil.shapes import decompose

        self.ax_geo.clear()
        self.ax_tc.clear()
        for foil, col, lab in ((self.base, "#999999", "base"), (self.current, "#0072B2", "editado")):
            if foil is None:
                continue
            self.ax_geo.plot(foil.x, foil.y, color=col, lw=1.2, label=f"{lab}: {foil.name}")
            xs, t, c = decompose(foil)
            self.ax_tc.plot(xs, t, color=col, lw=1.1, label=f"espessura ({lab})")
            self.ax_tc.plot(xs, c, color=col, lw=1.1, ls="--", label=f"arqueamento ({lab})")
        self.ax_geo.set_aspect("equal")
        self.ax_geo.grid(alpha=0.3)
        self.ax_geo.legend(fontsize=7)
        self.ax_tc.grid(alpha=0.3)
        self.ax_tc.set_xlabel("x/c")
        self.ax_tc.legend(fontsize=7, ncol=2)
        self.canvas.draw_idle()
        f = self.current
        if f is not None:
            self.info.set(f"{f.name}: espessura {100 * f.max_thickness():.2f} % em {f.max_thickness_position():.2f}c; "
                          f"arqueamento {100 * f.max_camber():.2f} % em {f.max_camber_position():.2f}c; raio do BA "
                          f"{100 * f.leading_edge_radius():.2f} %; BF {100 * f.trailing_edge_thickness():.2f} %.")

    def _save(self) -> Optional[Path]:
        if self.current is None:
            return None
        path = filedialog.asksaveasfilename(title="Salvar perfil", defaultextension=".dat",
                                            initialfile=f"{self.current.name}.dat",
                                            filetypes=[("Perfil", "*.dat")])
        if path:
            self.current.to_dat(path)
            bar = getattr(self.app, "profile_bar", None)
            if bar is not None:
                bar.propose(path, "edição")
            return Path(path)
        return None

    def _rib_chords(self) -> List[float]:
        from construction.ribs import tapered_chords

        vals = _floats(self.rib_chords.get(""))
        if (not self.rib_list.get() and len(vals) == 3 and float(vals[2]).is_integer() and vals[2] >= 2
                and vals[2] < 100):
            return tapered_chords(vals[0], vals[1], int(vals[2]))
        return [v for v in vals if v > 0]

    def _export_dxf(self) -> None:
        from construction.ribs import RibSpec, check_rib, write_ribs_dxf

        foil = self.current or self.base
        if foil is None:
            self._load()
            foil = self.current
            if foil is None:
                return
        chords = self._rib_chords()
        if not chords:
            messagebox.showerror("Nervuras", "Informe as cordas em mm.", parent=self)
            return
        specs = [RibSpec(c, label=f"N{k + 1} {foil.name} c={c:.0f}", spar_x=self.rib_spar_x.get(0.25),
                         spar_shape=self.rib_shape.get() or "circulo", spar_width_mm=self.rib_w.get(10.0),
                         spar_height_mm=self.rib_h.get(10.0), skin_mm=self.rib_skin.get(0.0),
                         min_te_mm=self.rib_te.get(1.0)) for k, c in enumerate(chords)]
        warnings = [w for sp in specs for w in check_rib(foil, sp)]
        path = filedialog.asksaveasfilename(title="Salvar nervuras", defaultextension=".dxf",
                                            initialfile=f"{foil.name}_nervuras.dxf", filetypes=[("DXF", "*.dxf")])
        if not path:
            return
        write_ribs_dxf(foil, specs, path)
        msg = f"{len(specs)} nervura(s) gravada(s) em {path} (mm)."
        if warnings:
            msg += "\n\nAtenção:\n" + "\n".join(warnings)
        messagebox.showinfo("Nervuras", msg, parent=self)

    def _send(self) -> None:
        if self.current is None:
            return
        folder = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        path = self.current.to_dat(folder / f"{self.current.name}.dat")
        messagebox.showinfo("Perfil", f"Gravado em {path}. Ele entra na próxima Seleção (TOPSIS).", parent=self)
        bar = getattr(self.app, "profile_bar", None)
        if bar is not None:
            bar.propose(str(path), "edição")

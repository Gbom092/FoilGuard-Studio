"""Subabas do grupo Aeronave (3D) e Missão que não são a análise completa.

* :class:`GeometryPage` hospeda o editor da aeronave (construído pela aba de
  análise, que é a dona do objeto ``Aircraft``); todas as análises 3D usam essa
  mesma aeronave.
* :class:`SettingsPage` hospeda caixas de parâmetros da análise completa
  (estrutura, decolagem) com o botão para rodá-la e o resumo do resultado.
* :class:`TailWakeTab` e :class:`WingletTab` rodam as análises de esteira no
  profundor e o otimizador de winglets com progresso e log próprios.
"""

from __future__ import annotations

import copy
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any, Callable, List, Optional

from core.config import AppConfig
from core.logging_setup import get_logger
from gui.aircraft_info import AircraftInfoBox
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry, ScrollableFrame
from pipelines.context import RunContext
from core.result_rows import aircraft_plots, static_rows, structure_rows, takeoff_rows, vn_rows  # noqa: F401

logger = get_logger(__name__)


class GeometryPage(ttk.Frame):
    """Página do editor de geometria; o conteúdo é montado pela aba de análise."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        self.app = app
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        head = ttk.Frame(self)
        head.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 2))
        ttk.Label(head, text="Geometria da aeronave", font=("", 12, "bold")).pack(side="left")
        ttk.Label(head, text="Esta é a aeronave usada por todas as análises de Aeronave (3D) e por Missão.",
                  foreground="#666666").pack(side="left", padx=12)
        self.scroll = ScrollableFrame(self)
        self.scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        self.inner = self.scroll.inner

    def home_status(self) -> str:
        tab = getattr(self.app, "aircraft_tab", None)
        return f"aeronave: {tab.aircraft.name}" if tab is not None else ""


class SettingsPage(ttk.Frame):
    """Parâmetros que entram na análise completa da aeronave, com atalho para rodá-la."""

    def __init__(self, master: tk.Misc, app: Any, title: str, note: str,
                 summary: Callable[[Any], List[tuple]], source: str = "aircraft_tab",
                 figures: Optional[Callable[[Any], List[Path]]] = None, run_label: str = "",
                 aircraft_info: bool = True) -> None:
        super().__init__(master)
        self.app = app
        self._summary = summary
        self._source = source
        self._figures = figures
        self._shown = None
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.title_text = title
        ttk.Label(self, text=title, font=("", 12, "bold")).grid(row=0, column=0, sticky="w", padx=8, pady=(8, 2))
        self.scroll = ScrollableFrame(self)
        self.scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)
        self.inner = self.scroll.inner
        if aircraft_info:
            AircraftInfoBox(self.inner, app).pack(fill="x", padx=6, pady=6)
        # Coluna dos parâmetros com a largura que os campos pedem (até 55 % da
        # página); o resto vai para resultados e gráficos.
        def fit(_e=None):
            need = self.scroll.required_width() + 4
            limit = int(0.55 * max(self.winfo_width(), 800))
            self.scroll.canvas.configure(width=min(need, limit))

        self.scroll.inner.bind("<Configure>", fit, add="+")
        self.bind("<Configure>", fit, add="+")
        right = ttk.Frame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=8, pady=6)
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)
        note_label = ttk.Label(right, text=note, wraplength=380, justify="left", foreground="#555555")
        note_label.grid(row=0, column=0, sticky="ew")
        note_label.bind("<Configure>", lambda e: note_label.configure(wraplength=max(e.width - 4, 200)))
        bar = ttk.Frame(right)
        bar.grid(row=1, column=0, sticky="w", pady=8)
        ttk.Button(bar, text=run_label or "▶  Rodar a análise da aeronave", command=self._run).pack(side="left")
        book = ttk.Notebook(right)
        book.grid(row=2, column=0, sticky="nsew")
        self.book = book
        table = ttk.Frame(book)
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, columns=("k", "v"), show="headings", height=14)
        self.tree.heading("k", text="Resultado da última análise")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=230, stretch=True)
        self.tree.column("v", width=160, anchor="e", stretch=True)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        ysb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=ysb.set)
        book.add(table, text="  Resultados  ")
        self.gallery = None
        if figures is not None:
            from gui.figure_gallery import FigureGallery

            self.gallery = FigureGallery(book, "Os gráficos aparecem aqui depois de rodar a análise.")
            book.add(self.gallery, text="  Gráficos  ")
        self.after(1500, self._refresh)

    def home_status(self) -> str:
        from gui.home import when_text

        when = getattr(getattr(self.app, self._source, None), "last_success_at", None)
        return ("✓ na análise " + when_text(when)) if when else "○ pendente"

    def _run(self) -> None:
        tab = getattr(self.app, self._source)
        self.app.goto(self._source)
        tab.start()

    def _refresh(self) -> None:
        result = getattr(getattr(self.app, self._source), "last_result", None)
        if result is not None and result is not self._shown and self.gallery is not None:
            try:
                paths = [Path(p) for p in self._figures(result) if Path(p).is_file()]
            except Exception:  # noqa: BLE001
                paths = []
            self.gallery.set_figures(paths)
            self.book.tab(self.gallery, text=f"  Gráficos ({len(paths)})  " if paths else "  Gráficos  ")
            if paths:
                self.book.select(self.gallery)
        if result is not None and result is not self._shown:
            self._shown = result
            self.tree.delete(*self.tree.get_children())
            try:
                rows = self._summary(result)
            except Exception as exc:  # noqa: BLE001
                rows = [("erro ao resumir", str(exc))]
            for k, v in rows or [("—", "não calculado nesta análise")]:
                self.tree.insert("", "end", values=(k, v))
        if self.winfo_exists():
            self.after(1500, self._refresh)


def _aircraft(app):
    tab = getattr(app, "aircraft_tab", None)
    if tab is None:
        raise RuntimeError("Aba de aeronave indisponível.")
    plane = copy.deepcopy(tab.aircraft)
    try:
        plane.cg_x = tab.cg_x.get(plane.cg_x)
    except Exception:  # noqa: BLE001
        pass
    plane.validate()
    return plane


# --------------------------------------------------------------------------- #
# Esteira × profundor
# --------------------------------------------------------------------------- #


class _TailWakeOutcome:
    def __init__(self, res, outputs) -> None:
        self.result = res
        self.outputs = outputs


class TailWakeTab(BaseTab):
    """Downwash, eficiência e posição do profundor em relação à esteira (VLM)."""

    uses_profiles = False

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Esteira da asa × profundor", "profiles_aircraft")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        box = ttk.LabelFrame(parent, text="Varredura")
        box.pack(fill="x", padx=6, pady=6)
        self.a0 = LabeledEntry(box, "α inicial [°]", -4.0, "float")
        self.a1 = LabeledEntry(box, "α final [°]", 14.0, "float")
        self.da = LabeledEntry(box, "Passo [°]", 1.0, "float")
        self.aref = LabeledEntry(box, "α de referência [°]", 4.0, "float",
                                 tooltip="Ângulo dos números do resumo (use o de cruzeiro ou de equilíbrio).")
        for i, w in enumerate((self.a0, self.a1, self.da, self.aref)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")
        self.position = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Estudo de posição (altura e braço do profundor)",
                        variable=self.position).grid(row=2, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(parent, text=(
            "Só o VLM, sem XFOIL: roda em segundos. Mostra o downwash ε e o dε/dα no profundor, o ângulo "
            "efetivo dele, a eficiência instalada, onde passa a esteira da asa e a perda de pressão dinâmica "
            "quando o profundor a atravessa. A análise completa (Polar e estabilidade) também inclui isto, "
            "com a correção viscosa."), foreground="#666666", wraplength=460, justify="left").pack(
            anchor="w", padx=8, pady=4)

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=10)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=280)
        self.tree.column("v", width=130, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        self.view_button = ttk.Button(parent, text="Ver gráficos…", state="disabled", command=self._view)
        # Gráficos na página Gráficos da aba (botão fora da tela).

    def apply_to_config(self, config: AppConfig) -> None:
        # Lido aqui, na thread da interface: ``execute`` roda em outra thread.
        self.apply_common_to_config(config)
        a0, a1, da = self.a0.get(-4.0), self.a1.get(14.0), max(self.da.get(1.0), 0.1)
        if a1 <= a0:
            raise ValueError("α final deve ser maior que o inicial.")
        self._params = dict(plane=_aircraft(self.app),
                            alphas=[a0 + k * da for k in range(int((a1 - a0) / da + 1e-9) + 1)],
                            ref=self.aref.get(4.0), position=bool(self.position.get()))

    def execute(self, context: RunContext):
        from aircraft.tail_wake import analyze_tail_wake, save_report

        p = self._params
        plane = p["plane"]
        if plane.horizontal_tail is None:
            raise ValueError("A aeronave não tem profundor.")
        context.reporter.stage("Esteira × profundor")
        res = analyze_tail_wake(plane, p["alphas"], reference_alpha=p["ref"],
                                position_study=p["position"], message=context.reporter.message)
        context.reporter.stage("Relatório")
        out = context.workspace.aircraft / "esteira_profundor"
        files = save_report(res, plane, out)
        self._figure_dir = out / "figuras"
        return _TailWakeOutcome(res, {"report": [p for p in (files.get("html"), files.get("pdf")) if p]})

    def on_success(self, outcome) -> None:
        res = outcome.result
        self.tree.delete(*self.tree.get_children())
        for k, v in res.summary().items():
            self.tree.insert("", "end", values=(k, f"{v:.4g}" if isinstance(v, float) else v))
        for w in res.warnings:
            self.tree.insert("", "end", values=("atenção", w[:90]))
        self.view_button.state(["!disabled"])
        self._view()

    def _view(self) -> None:
        folder = getattr(self, "_figure_dir", None)
        if folder:
            ImageViewer(self, "Esteira × profundor", sorted(Path(folder).glob("esteira_*.png")))


class ImageViewer(tk.Toplevel):
    """Mostra PNGs em abas (com rolagem)."""

    def __init__(self, master, title: str, images: List[Path]) -> None:
        super().__init__(master)
        self.title(title)
        self.geometry("1200x700")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self._photos = []
        names = {"esteira_downwash": "Downwash", "esteira_posicao": "Posição da esteira",
                 "esteira_vista": "Envergadura e vista lateral", "esteira_estudo_posicao": "Estudo de posição"}
        for path in images:
            frame = ttk.Frame(nb)
            nb.add(frame, text=names.get(path.stem, path.stem.replace("_", " ")))
            canvas = tk.Canvas(frame, highlightthickness=0)
            bar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
            canvas.configure(yscrollcommand=bar.set)
            bar.pack(side="right", fill="y")
            canvas.pack(fill="both", expand=True)
            photo = tk.PhotoImage(file=str(path))
            self._photos.append(photo)
            canvas.create_image(0, 0, image=photo, anchor="nw")
            canvas.configure(scrollregion=(0, 0, photo.width(), photo.height()))


# --------------------------------------------------------------------------- #
# Winglet / endplate
# --------------------------------------------------------------------------- #


class WingletTab(BaseTab):
    """Otimizador e gerador de winglets e endplates."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Winglet / endplate", "profiles_aircraft")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        self._build_form(parent)

    def _build_form(self, parent: ttk.Frame) -> None:
        """Formulário do otimizador (objetivo, tipos, faixas, restrições e busca)."""
        from aircraft.winglet import OBJECTIVE_LABEL

        cfg = self.app.app_config.performance.winglet
        frame = ttk.LabelFrame(parent, text="Otimizador de winglet / endplate")
        frame.pack(fill="x", padx=6, pady=6)

        ttk.Label(frame, text="Objetivo").grid(row=0, column=0, sticky="w", **PADDING)
        labels = list(OBJECTIVE_LABEL.values())
        keys = list(OBJECTIVE_LABEL.keys())
        objective = tk.StringVar(value=OBJECTIVE_LABEL.get(cfg.objective, labels[0]))
        ttk.Combobox(frame, textvariable=objective, values=labels, state="readonly", width=52).grid(
            row=0, column=1, columnspan=4, sticky="ew", **PADDING)

        ttk.Label(frame, text="Tipo e posição").grid(row=1, column=0, sticky="nw", **PADDING)
        choice = ttk.Frame(frame)
        choice.grid(row=1, column=1, columnspan=4, sticky="w")
        family_vars = {}
        for k, (key, text) in enumerate((("winglet", "Winglet (inclinação para fora livre)"),
                                         ("endplate", "Endplate (perpendicular à asa)"))):
            family_vars[key] = tk.BooleanVar(value=key in cfg.families)
            ttk.Checkbutton(choice, text=text, variable=family_vars[key]).grid(
                row=0, column=k, sticky="w", **PADDING)
        layout_row = ttk.Frame(choice)
        layout_row.grid(row=1, column=0, columnspan=2, sticky="w")
        layout_vars = {}
        for k, (key, text) in enumerate((("up", "acima da asa"), ("down", "abaixo"), ("both", "acima e abaixo"))):
            layout_vars[key] = tk.BooleanVar(value=key in cfg.layouts)
            ttk.Checkbutton(layout_row, text=text, variable=layout_vars[key]).pack(side="left", padx=6)

        entries = {}

        def field(row, col, label, attr, value, width=8):
            ttk.Label(frame, text=label).grid(row=row, column=col, sticky="w", **PADDING)
            var = tk.StringVar(value=str(value))
            ttk.Entry(frame, textvariable=var, width=width).grid(row=row, column=col + 1, sticky="w", **PADDING)
            entries[attr] = var

        field(2, 0, "CL de projeto", "design_cl", cfg.design_cl)
        field(2, 2, "α de projeto (obj. CL) [°]", "design_alpha", cfg.design_alpha)
        field(3, 0, "Perfil do winglet", "airfoil", cfg.airfoil, 12)
        field(3, 2, "Pesos Cn_β, Cl_β, Cy_β", "lateral_weights",
              ", ".join(f"{w:g}" for w in cfg.lateral_weights), 12)

        ttk.Separator(frame).grid(row=4, column=0, columnspan=5, sticky="ew", pady=4)
        ttk.Label(frame, text="Faixa de cada variável", font=("", 9, "bold")).grid(
            row=5, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(frame, text="mínimo").grid(row=5, column=1, sticky="w")
        ttk.Label(frame, text="máximo").grid(row=5, column=2, sticky="w")
        ranges = (
            ("Altura do winglet (ao longo dele) [m]", "height_range"),
            ("Inferior / superior (acima e abaixo)", "lower_ratio_range"),
            ("Corda na base / corda da ponta", "root_chord_range"),
            ("Afilamento (topo / base)", "taper_range"),
            ("Enflechamento do BA [°]", "sweep_range"),
            ("Inclinação para fora, só winglet (cant) [°]", "cant_range"),
            ("Toe-out (BA para fora) [°]", "toe_range"),
            ("Posição na corda (0 = BA, 1 = BF)", "x_position_range"),
        )
        range_vars = {}
        for k, (text, attr) in enumerate(ranges):
            ttk.Label(frame, text=text).grid(row=6 + k, column=0, sticky="w", **PADDING)
            lo, hi = getattr(cfg, attr)
            pair = (tk.StringVar(value=f"{lo:g}"), tk.StringVar(value=f"{hi:g}"))
            ttk.Entry(frame, textvariable=pair[0], width=8).grid(row=6 + k, column=1, sticky="w", **PADDING)
            ttk.Entry(frame, textvariable=pair[1], width=8).grid(row=6 + k, column=2, sticky="w", **PADDING)
            range_vars[attr] = pair

        row = 6 + len(ranges)
        ttk.Separator(frame).grid(row=row, column=0, columnspan=5, sticky="ew", pady=4)
        ttk.Label(frame, text="Restrições (0 desativa)", font=("", 9, "bold")).grid(
            row=row + 1, column=0, sticky="w", **PADDING)
        field(row + 2, 0, "Envergadura total máxima [m]", "max_span_m", cfg.max_span_m)
        field(row + 2, 2, "Aumento máx. de CD (obj. não de arrasto) [%]", "max_cd_increase",
              100 * cfg.max_cd_increase)
        field(row + 3, 0, "Altura máx. acima da ponta [m]", "max_height_up_m", cfg.max_height_up_m)
        field(row + 3, 2, "Aumento máx. do momento fletor na raiz [%]", "max_rbm_increase",
              100 * cfg.max_rbm_increase)
        field(row + 4, 0, "Altura máx. abaixo da ponta [m]", "max_height_down_m", cfg.max_height_down_m)
        field(row + 5, 0, "Cn_β mínimo (obj. laterais; −1 desativa)", "min_cn_beta", cfg.min_cn_beta)
        field(row + 5, 2, "Cl_β máximo (obj. laterais; 1 desativa)", "max_cl_beta", cfg.max_cl_beta)

        ttk.Separator(frame).grid(row=row + 6, column=0, columnspan=5, sticky="ew", pady=4)
        field(row + 7, 0, "Formatos sorteados", "samples", cfg.samples)
        field(row + 7, 2, "Refinos por candidato", "refine_iterations", cfg.refine_iterations)
        field(row + 8, 0, "Candidatos refinados", "refine_top", cfg.refine_top)
        field(row + 8, 2, "Faixas no winglet", "n_span", cfg.n_span)
        ttk.Label(
            frame,
            text="Usa os perfis da pasta e as polares do XFOIL (asa e winglet); o arrasto de perfil do "
                 "winglet entra na conta. Comparação no mesmo CL e com a área da asa como referência.",
            foreground="#666666", font=("", 8), wraplength=620, justify="left",
        ).grid(row=row + 9, column=0, columnspan=5, sticky="w", padx=6)
        self._objective, self._labels, self._keys = objective, labels, keys
        self._layout_vars, self._family_vars = layout_vars, family_vars
        self._entries, self._range_vars = entries, range_vars

    def _read_form(self, base):
        """Configuração do winglet a partir do formulário (valida)."""
        new = copy.deepcopy(base)
        new.objective = self._keys[self._labels.index(self._objective.get())]
        new.layouts = [k for k, v in self._layout_vars.items() if v.get()]
        new.families = [k for k, v in self._family_vars.items() if v.get()]
        for attr, var in self._entries.items():
            text = var.get().strip()
            if attr == "airfoil":
                new.airfoil = text
            elif attr == "lateral_weights":
                new.lateral_weights = [float(x) for x in text.replace(";", ",").split(",")]
            elif attr in ("samples", "refine_iterations", "refine_top", "n_span"):
                setattr(new, attr, int(float(text)))
            elif attr in ("max_cd_increase", "max_rbm_increase"):
                setattr(new, attr, float(text.replace(",", ".")) / 100.0)
            else:
                setattr(new, attr, float(text.replace(",", ".")))
        for attr, (lo, hi) in self._range_vars.items():
            setattr(new, attr, [float(lo.get().replace(",", ".")), float(hi.get().replace(",", "."))])
        new.validate()
        return new

    def _fill_form(self, cfg) -> None:
        from aircraft.winglet import OBJECTIVE_LABEL

        self._objective.set(OBJECTIVE_LABEL.get(cfg.objective, self._labels[0]))
        for k, v in self._layout_vars.items():
            v.set(k in cfg.layouts)
        for k, v in self._family_vars.items():
            v.set(k in cfg.families)
        for attr, var in self._entries.items():
            value = getattr(cfg, attr)
            if attr == "lateral_weights":
                var.set(", ".join(f"{w:g}" for w in value))
            elif attr in ("max_cd_increase", "max_rbm_increase"):
                var.set(f"{100 * value:g}")
            else:
                var.set(str(value))
        for attr, (lo, hi) in self._range_vars.items():
            a, b = getattr(cfg, attr)
            lo.set(f"{a:g}")
            hi.set(f"{b:g}")

    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        config.performance.winglet = self._read_form(config.performance.winglet)
        self._params = dict(plane=_aircraft(self.app),
                            folder=self.folder_var.get() or self.app.aircraft_tab.folder_var.get() or None,
                            report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        self._fill_form(config.performance.winglet)

    def execute(self, context: RunContext):
        from pipelines.winglet import run_winglet

        p = self._params
        return run_winglet(context, p["plane"], profiles_folder=p["folder"], generate_report=p["report"])

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=10)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=240)
        self.tree.column("v", width=200, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        bar = ttk.Frame(parent)
        bar.grid(row=1, column=0, sticky="w", pady=4)
        self.view_button = ttk.Button(bar, text="Ver resultados…", state="disabled",
                                      command=lambda: show_winglet_results(self, self.last_result))
        self.view_button.pack(side="left")
        self.apply_button = ttk.Button(bar, text="Aplicar o melhor à geometria", state="disabled",
                                       command=lambda: self._apply_design("best"))
        self.apply_button.pack(side="left", padx=6)
        row2 = ttk.Frame(parent)
        row2.grid(row=2, column=0, sticky="w")
        self.remove_button = ttk.Button(row2, text="Tirar o winglet da geometria",
                                        command=self._remove_winglet)
        self.remove_button.pack(side="left")
        self.geometry_state = tk.StringVar(value="")
        ttk.Label(row2, textvariable=self.geometry_state, foreground="#666666", font=("", 8)).pack(
            side="left", padx=6)
        self.after(1500, self._refresh_geometry_state)

    def _apply_design(self, key: str) -> None:
        from gui.tab_actions import _winglet_apply

        _winglet_apply(self, key)
        self._refresh_geometry_state(once=True)

    def _remove_winglet(self) -> None:
        from gui.next_steps import remove_winglet

        remove_winglet(self.app)
        self._refresh_geometry_state(once=True)

    def _refresh_geometry_state(self, once: bool = False) -> None:
        from gui.next_steps import current_winglet

        try:
            names = current_winglet(self.app)
            self.geometry_state.set(f"Na geometria agora: {names}." if names else
                                    "A geometria atual não tem winglet.")
            self.remove_button.state(["!disabled"] if names else ["disabled"])
        except Exception:  # noqa: BLE001
            pass
        if not once:
            self.after(2000, self._refresh_geometry_state)

    def on_success(self, result) -> None:
        study = result.study
        self.tree.delete(*self.tree.get_children())
        if study is None:
            return
        for key, value in study.summary().items():
            self.tree.insert("", "end", values=(key, f"{value:.4g}" if isinstance(value, float) else value))
        for warning in study.warnings:
            self.tree.insert("", "end", values=("atenção", warning))
        if study.best is not None:
            self.view_button.state(["!disabled"])
            self.apply_button.state(["!disabled"])
            if not getattr(self, "_restoring", False):
                show_winglet_results(self, result)


def show_winglet_results(owner, result) -> None:
    """Janela com o formato e a comparação sem/com winglet em α e β."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    from aircraft.winglet import alpha_figure, beta_figure, geometry_figure

    study = result.study
    win = tk.Toplevel(owner)
    win.title(f"Winglet / endplate: {study.best.design.label()}")
    win.geometry("1180x760")
    notebook = ttk.Notebook(win)
    notebook.pack(fill="both", expand=True)

    def page(title, figure):
        tab = ttk.Frame(notebook)
        notebook.add(tab, text=title)
        canvas = FigureCanvasTkAgg(figure, master=tab)
        NavigationToolbar2Tk(canvas, tab).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    try:
        page("Formato", geometry_figure(result.aircraft, study.best.design))
        if any(v.get("polar") is not None for v in result.comparison.values()):
            page("CL, CD, Cm × α", alpha_figure(result.comparison))
        if any(v.get("sweep") is not None for v in result.comparison.values()):
            page("Cy, Cn, Cl × β", beta_figure(result.comparison))
    except Exception as exc:  # noqa: BLE001 - a janela não deve derrubar a aba
        logger.exception("figuras do winglet")
        ttk.Label(win, text=f"Falha ao desenhar: {exc}").pack()

    # Tabela: sem winglet, escolhido e melhor de cada tipo/posição.
    tab = ttk.Frame(notebook)
    notebook.add(tab, text="Comparação")
    b = study.baseline
    columns = ("formato", "ΔCDi %", "ΔCD %", "ΔCL/CD %", "ΔCL(α) %", "Cn_β", "Cl_β", "Cy_β", "ΔM raiz %",
               "envergadura m")
    tree = ttk.Treeview(tab, columns=columns, show="headings", height=12)
    for col in columns:
        tree.heading(col, text=col)
        tree.column(col, width=300 if col == "formato" else 80, anchor="w" if col == "formato" else "e")
    tree.pack(fill="both", expand=True, padx=6, pady=6)
    rows = [("sem winglet", b)] + [("★ " + study.best.design.label(), study.best)] + [
        (m.design.label(), m) for m in study.best_by_layout().values() if m is not study.best]
    designs = {}
    for label, m in rows:
        row = m.to_row(b)
        iid = tree.insert("", "end", values=(
            label, *(f"{row[k]:+.1f}" for k in ("dCDi_%", "dCD_%", "dCL/CD_%", "dCL_%")),
            f"{m.cn_beta:+.4f}", f"{m.cl_beta:+.4f}", f"{m.cy_beta:+.4f}", f"{row['dMfletor_%']:+.1f}",
            f"{m.span:.3f}"))
        designs[iid] = None if m is b else m.design
    first = tree.get_children()
    if len(first) > 1:
        tree.selection_set(first[1])
    for warning in study.warnings:
        ttk.Label(tab, text="⚠ " + warning, wraplength=1100, justify="left",
                  foreground="#8a5a00").pack(anchor="w", padx=6)

    bar = ttk.Frame(win)
    bar.pack(fill="x", pady=4)

    def apply() -> None:
        from gui.next_steps import apply_winglet, remove_winglet

        sel = tree.selection()
        if not sel:
            return
        design = designs.get(sel[0])
        app = owner.app
        if design is None:
            ok = remove_winglet(app)
        else:
            cfg = app.app_config.performance.winglet
            folder = getattr(owner, "folder_var", None)
            ok = apply_winglet(app, design, cfg.n_span, (folder.get() if folder is not None else None)
                               or app.aircraft_tab.folder_var.get() or None)
        if ok:
            apply_button.configure(text="Aplicado ✓ (salve o projeto para manter)")
            if hasattr(owner, "_refresh_geometry_state"):
                owner._refresh_geometry_state(once=True)

    apply_button = ttk.Button(bar, text="Aplicar o selecionado à geometria", command=apply)
    apply_button.pack(side="right", padx=6)
    tree.bind("<<TreeviewSelect>>", lambda _e: apply_button.configure(text="Aplicar o selecionado à geometria"))
    ttk.Button(bar, text="Fechar", command=win.destroy).pack(side="right")
    ttk.Label(bar, text="Escolha uma linha da Comparação. Vai para a geometria atual (o resto fica como está) e "
                        "substitui um winglet aplicado antes; \"sem winglet\" tira o winglet.",
              foreground="#666666").pack(side="left", padx=6)




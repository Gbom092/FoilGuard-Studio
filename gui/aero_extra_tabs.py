"""Abas de Aeronave (3D): polar de arrasto, esteira da hélice e charneira/servos."""

from __future__ import annotations

import copy
import tkinter as tk
from tkinter import ttk
from typing import Any, List

from core.config import AppConfig, DragItemConfig
from gui.aircraft_info import AircraftInfoBox
from gui.base_tab import BaseTab
from gui.widgets import PADDING, LabeledEntry
from pipelines.context import RunContext


def _f(text, default=0.0) -> float:
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return default


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _plane(app):
    tab = getattr(app, "aircraft_tab", None)
    if tab is None:
        raise RuntimeError("Aba de aeronave indisponível.")
    plane = copy.deepcopy(tab.aircraft)
    try:
        plane.cg_x = tab.cg_x.get(plane.cg_x)
        plane.empty_mass_kg = tab.empty_mass.get(plane.empty_mass_kg)
    except Exception:  # noqa: BLE001
        pass
    plane.validate()
    return plane, tab


class _ResultsMixin:
    """Árvore de resultados + botão de gráficos, comum às três abas."""

    figure_title = ""

    def build_results_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(parent, columns=("k", "v"), show="headings", height=12)
        self.tree.heading("k", text="Resultado")
        self.tree.heading("v", text="Valor")
        self.tree.column("k", width=290)
        self.tree.column("v", width=170, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")
        self.view_button = ttk.Button(parent, text="Ver gráficos…", state="disabled", command=self._view)
        # Os gráficos aparecem na página Gráficos da própria aba; o botão fica
        # fora da tela (o atalho continua existindo para quem o chama).

    def _fill(self, rows) -> None:
        self.tree.delete(*self.tree.get_children())
        for k, v in rows:
            self.tree.insert("", "end", values=(k, _fmt(v)))

    def _view(self) -> None:
        from gui.aircraft3d_tabs import ImageViewer

        if self.last_result is not None and self.last_result.figures:
            ImageViewer(self, self.figure_title, list(self.last_result.figures))

    def _apply_now(self) -> None:
        """Grava os campos na configuração em uso, para a análise completa ver."""
        try:
            self.apply_to_config(self.app.app_config)
            self.app.app_config.validate()
            status = getattr(self.app, "status", None)
            if status is not None:
                status.set("Configuração aplicada: vale para a próxima análise completa.")
        except Exception as exc:  # noqa: BLE001
            from tkinter import messagebox

            messagebox.showerror("Configuração inválida", str(exc), parent=self)

    def _common_success(self, result, rows) -> None:
        rows = list(rows) + [("atenção", w[:90]) for w in result.warnings]
        rows += [(f"falha: {a}", m[:90]) for a, m in result.failures]
        self._fill(rows)
        self.view_button.state(["!disabled"])
        base = getattr(result, "base", None)
        tab = getattr(self.app, "aircraft_tab", None)
        if tab is not None and base is not None and tab.last_result is not base:
            tab.last_result = base
        self._view()


# --------------------------------------------------------------------------- #
# Polar de arrasto
# --------------------------------------------------------------------------- #

KINDS = ("roda", "perna", "cilindro", "carenagem", "placa", "livre")


class DragPolarTab(_ResultsMixin, BaseTab):
    """Arrasto parasita por componente e polar de arrasto da aeronave."""

    figure_title = "Polar de arrasto"

    def __init__(self, master: tk.Misc, app: Any) -> None:
        self._items: List[dict] = []
        super().__init__(master, app, "Polar de arrasto", "profiles_aircraft")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        ttk.Label(parent, text=(
            "Parte da polar 3D da última análise completa (roda uma se a geometria mudou): induzido do VLM, "
            "perfil do XFOIL faixa a faixa e parasita pelo build-up abaixo. Ajusta CD = CD0 + k·CL², dá o Oswald "
            "da aeronave, (L/D) máx, as velocidades de mínimo arrasto e mínima potência e as curvas contra V."),
            foreground="#666666", wraplength=470, justify="left").pack(anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Build-up do arrasto parasita")
        box.pack(fill="x", padx=6, pady=6)
        self.use_buildup = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Usar o build-up na polar 3D (no lugar do parasita da fuselagem)",
                        variable=self.use_buildup, command=self._apply_now).grid(
            row=0, column=0, columnspan=2, sticky="w", **PADDING)
        self.include_fuselage = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Incluir o arrasto parasita da fuselagem",
                        variable=self.include_fuselage, command=self._apply_now).grid(
            row=4, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(box, text=("Desmarcado: sem build-up, a polar 3D fica sem CD0 parasita (só induzido e arrasto "
                             "de perfil da asa e da empenagem); com build-up, entram só os componentes da lista. "
                             "Vale para todas as análises 3D (polar, estol, winglet, hélice, otimização)."),
                  foreground="#666666", font=("", 8), wraplength=460, justify="left").grid(
            row=5, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 4))
        self.transition = LabeledEntry(box, "Fração laminar da fuselagem", 0.1, "float",
                                       tooltip="0 = toda turbulenta. Fuselagem lisa de balsa/fibra: 0,1 a 0,3.")
        self.rough = LabeledEntry(box, "Rugosidade [µm]", 20.0, "float",
                                  tooltip="Raymer: pintura lisa 10; entelado/compensado 20 a 30.")
        self.q_fus = LabeledEntry(box, "Interferência da fuselagem Q", 1.0, "float",
                                  tooltip="Raymer: 1,0 para fuselagem; até 1,3 com junção mal carenada.")
        self.interf = LabeledEntry(box, "Interferência e frestas [%]", 5.0, "float")
        self.protub = LabeledEntry(box, "Protuberâncias não listadas [%]", 5.0, "float",
                                   tooltip="Chifres, pushrods, parafusos, antenas.")
        self.mass = LabeledEntry(box, "Massa [kg] (0 = vazia + carga útil)", 0.0, "float")
        for i, w in enumerate((self.transition, self.rough, self.q_fus, self.interf, self.protub, self.mass)):
            w.grid(row=1 + i // 2, column=i % 2, sticky="ew")

        items = ttk.LabelFrame(parent, text="Componentes (além da fuselagem da Geometria)")
        items.pack(fill="x", padx=6, pady=6)
        cols = ("item", "tipo", "a [m]", "b [m]", "n", "CD", "CD·A [m²]")
        self.items_tree = ttk.Treeview(items, columns=cols, show="headings", height=6)
        for c, w in zip(cols, (170, 80, 60, 60, 35, 50, 75)):
            self.items_tree.heading(c, text=c)
            self.items_tree.column(c, width=w, anchor="w" if c in ("item", "tipo") else "e")
        self.items_tree.grid(row=0, column=0, columnspan=7, sticky="ew", **PADDING)
        self.items_tree.bind("<<TreeviewSelect>>", self._on_item)
        self.v_name, self.v_kind, self.v_a, self.v_b, self.v_n, self.v_cd, self.v_cda = (
            tk.StringVar(), tk.StringVar(value="roda"), tk.StringVar(), tk.StringVar(), tk.StringVar(value="1"),
            tk.StringVar(value="0"), tk.StringVar(value="0"))
        for k, (lab, var, w) in enumerate((("item", self.v_name, 18), ("tipo", self.v_kind, 9),
                                           ("a", self.v_a, 6), ("b", self.v_b, 6), ("n", self.v_n, 3),
                                           ("CD (0=típico)", self.v_cd, 6), ("CD·A", self.v_cda, 8))):
            ttk.Label(items, text=lab).grid(row=1, column=k, sticky="w", padx=2)
            if var is self.v_kind:
                ttk.Combobox(items, textvariable=var, values=KINDS, state="readonly", width=w).grid(
                    row=2, column=k, sticky="w", padx=2)
            else:
                ttk.Entry(items, textvariable=var, width=w).grid(row=2, column=k, sticky="w", padx=2)
        bar = ttk.Frame(items)
        bar.grid(row=3, column=0, columnspan=7, sticky="w", pady=4)
        ttk.Button(bar, text="+ adicionar", command=self._add).pack(side="left", padx=2)
        ttk.Button(bar, text="Atualizar", command=self._update).pack(side="left", padx=2)
        ttk.Button(bar, text="− remover", command=self._remove).pack(side="left", padx=2)
        ttk.Label(items, text=(
            "roda: a = diâmetro, b = largura · perna: a = comprimento, b = espessura de frente · cilindro "
            "transversal: a = comprimento, b = diâmetro · carenagem (corpo alinhado): a = comprimento, "
            "b = diâmetro · placa: a × b de frente · livre: CD·A direto [m²]. CD frontal típico (Hoerner): "
            "roda 0,25, perna 1,2, cilindro 1,1, placa 1,17."),
            foreground="#666666", font=("", 8), wraplength=520, justify="left").grid(
            row=4, column=0, columnspan=7, sticky="w")

    # -- lista --------------------------------------------------------- #
    def _refresh(self) -> None:
        self.items_tree.delete(*self.items_tree.get_children())
        for it in self._items:
            self.items_tree.insert("", "end", values=(it["name"], it["kind"], f"{it['a_m']:g}", f"{it['b_m']:g}",
                                                      it["count"], f"{it['cd']:g}", f"{it['cd_area_m2']:g}"))

    def _form(self) -> dict:
        return {"name": self.v_name.get().strip() or "item", "kind": self.v_kind.get() or "livre",
                "a_m": _f(self.v_a.get()), "b_m": _f(self.v_b.get()), "count": int(_f(self.v_n.get(), 1)),
                "cd": _f(self.v_cd.get()), "cd_area_m2": _f(self.v_cda.get())}

    def _on_item(self, _e=None) -> None:
        sel = self.items_tree.selection()
        if not sel:
            return
        it = self._items[self.items_tree.index(sel[0])]
        for var, key in ((self.v_name, "name"), (self.v_kind, "kind"), (self.v_a, "a_m"), (self.v_b, "b_m"),
                         (self.v_n, "count"), (self.v_cd, "cd"), (self.v_cda, "cd_area_m2")):
            var.set(f"{it[key]:g}" if isinstance(it[key], float) else str(it[key]))

    def _add(self) -> None:
        self._items.append(self._form())
        self._refresh()

    def _update(self) -> None:
        sel = self.items_tree.selection()
        if sel:
            self._items[self.items_tree.index(sel[0])] = self._form()
            self._refresh()

    def _remove(self) -> None:
        sel = self.items_tree.selection()
        if sel:
            del self._items[self.items_tree.index(sel[0])]
            self._refresh()

    # -- configuração ----------------------------------------------------- #
    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        d = config.performance.drag
        d.enabled = bool(self.use_buildup.get())
        d.include_fuselage = bool(self.include_fuselage.get())
        d.transition = self.transition.get(d.transition)
        d.roughness_um = self.rough.get(d.roughness_um)
        d.fuselage_interference = self.q_fus.get(d.fuselage_interference)
        d.interference_pct = self.interf.get(d.interference_pct)
        d.protuberance_pct = self.protub.get(d.protuberance_pct)
        d.items = [DragItemConfig(**it) for it in self._items]
        if getattr(self, "_capture", False):
            plane, tab = _plane(self.app)
            self._params = dict(plane=plane, base=tab.last_result, mass=self.mass.get(0.0),
                                folder=self.folder_var.get() or tab.folder_var.get() or None,
                                report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        d = config.performance.drag
        self.use_buildup.set(d.enabled)
        self.include_fuselage.set(getattr(d, "include_fuselage", True))
        for w, v in ((self.transition, d.transition), (self.rough, d.roughness_um),
                     (self.q_fus, d.fuselage_interference), (self.interf, d.interference_pct),
                     (self.protub, d.protuberance_pct)):
            w.set(v)
        self._items = []
        for it in d.items:
            src = it if isinstance(it, dict) else it.__dict__
            self._items.append({"name": str(src.get("name", "item")), "kind": str(src.get("kind", "livre")),
                                "a_m": float(src.get("a_m", 0)), "b_m": float(src.get("b_m", 0)),
                                "count": int(src.get("count", 1)), "cd": float(src.get("cd", 0)),
                                "cd_area_m2": float(src.get("cd_area_m2", 0))})
        self._refresh()

    def start(self) -> None:
        self._capture = True
        try:
            super().start()
        finally:
            self._capture = False

    def execute(self, context: RunContext):
        from pipelines.aero_extras import run_drag_polar

        p = self._params
        return run_drag_polar(context, p["plane"], p["folder"], base=p["base"], mass_kg=p["mass"],
                              generate_report=p["report"])

    def on_success(self, result) -> None:
        r = result.result
        rows = list(r.summary().items())
        rows += [(f"  {k}", v) for k, v in r.breakdown.items()]
        self._common_success(result, rows)


# --------------------------------------------------------------------------- #
# Esteira da hélice
# --------------------------------------------------------------------------- #


class SlipstreamTab(_ResultsMixin, BaseTab):
    """A aeronave com e sem a esteira da hélice (disco atuador)."""

    figure_title = "Esteira da hélice"
    uses_profiles = False

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Esteira da hélice", "profiles_aircraft")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        ttk.Label(parent, text=(
            "Disco atuador (quantidade de movimento): a esteira acelera e gira o ar atrás da hélice; a asa e a "
            "empenagem sopradas sentem a pressão dinâmica maior. Esta aba compara a aeronave com e sem a esteira "
            "na velocidade escolhida (use a de rotação na decolagem, onde o efeito é maior). Com a caixa abaixo "
            "marcada, a esteira entra também em Polar e estabilidade, Estol e na decolagem, na velocidade de "
            "referência da análise 3D."), foreground="#666666", wraplength=470, justify="left").pack(
            anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Hélice")
        box.pack(fill="x", padx=6, pady=6)
        self.enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Incluir a esteira na análise completa (polar 3D)", variable=self.enabled,
                        command=self._apply_now).grid(row=0, column=0, columnspan=2, sticky="w", **PADDING)
        self.x = LabeledEntry(box, "x do disco [m]", -0.20, "float",
                              tooltip="Eixos da aeronave: x para trás a partir do BA da raiz; negativo = à frente.")
        self.y = LabeledEntry(box, "y do disco [m]", 0.0, "float")
        self.z = LabeledEntry(box, "z do disco [m]", 0.0, "float")
        self.diam = LabeledEntry(box, "Diâmetro [m] (0 = da propulsão)", 0.0, "float")
        self.thrust = LabeledEntry(box, "Tração por hélice [N] (0 = modelo)", 0.0, "float",
                                   tooltip="Vazio usa o modelo de Missão › Decolagem na velocidade da condição.")
        self.rpm = LabeledEntry(box, "Rotação [rpm] (0 = modelo elétrico)", 0.0, "float",
                                tooltip="Só para o swirl. Sem rpm e sem modelo elétrico, o swirl fica desligado.")
        self.speed = LabeledEntry(box, "Velocidade da condição [m/s]", 10.0, "float")
        self.alpha_ref = LabeledEntry(box, "α da comparação [°]", 4.0, "float")
        for i, w in enumerate((self.x, self.y, self.z, self.diam, self.thrust, self.rpm, self.speed, self.alpha_ref)):
            w.grid(row=1 + i // 2, column=i % 2, sticky="ew")
        self.rotation = tk.StringVar(value="horário")
        r = ttk.Frame(box)
        r.grid(row=6, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(r, text="Giro visto de trás:").pack(side="left")
        ttk.Combobox(r, textvariable=self.rotation, values=("horário", "anti-horário"), state="readonly",
                     width=12).pack(side="left", padx=4)
        self.swirl = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="swirl", variable=self.swirl).pack(side="left", padx=8)
        self.twin = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="bimotor (espelhado em y)", variable=self.twin).pack(side="left", padx=4)
        self.counter = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="contrarrotativas", variable=self.counter).pack(side="left", padx=4)
        ttk.Label(parent, text=(
            "Limitações: a esteira segue a linha de tração (não se curva com α nem com o downwash); metade do "
            "swirl é dada como recuperada pela asa; sem as polares do XFOIL da última análise completa o estudo é "
            "linear. Refine 'n_span' da asa para ter várias faixas dentro do disco."),
            foreground="#666666", font=("", 8), wraplength=470, justify="left").pack(anchor="w", padx=8)

    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        s = config.performance.slipstream
        s.enabled = bool(self.enabled.get())
        s.x_m, s.y_m, s.z_m = self.x.get(s.x_m), self.y.get(s.y_m), self.z.get(s.z_m)
        s.diameter_m, s.thrust_n, s.rpm = self.diam.get(s.diameter_m), self.thrust.get(s.thrust_n), self.rpm.get(s.rpm)
        s.speed_ms = self.speed.get(s.speed_ms)
        s.rotation = self.rotation.get() or "horário"
        s.swirl = bool(self.swirl.get())
        s.count = 2 if self.twin.get() else 1
        s.counter_rotating = bool(self.counter.get())
        if getattr(self, "_capture", False):
            plane, tab = _plane(self.app)
            self._params = dict(plane=plane, base=tab.last_result, alpha=self.alpha_ref.get(4.0),
                                report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        s = config.performance.slipstream
        self.enabled.set(s.enabled)
        for w, v in ((self.x, s.x_m), (self.y, s.y_m), (self.z, s.z_m), (self.diam, s.diameter_m),
                     (self.thrust, s.thrust_n), (self.rpm, s.rpm), (self.speed, s.speed_ms)):
            w.set(v)
        self.rotation.set(s.rotation)
        self.swirl.set(s.swirl)
        self.twin.set(s.count == 2)
        self.counter.set(s.counter_rotating)

    def start(self) -> None:
        self._capture = True
        try:
            super().start()
        finally:
            self._capture = False

    def execute(self, context: RunContext):
        from pipelines.aero_extras import run_slipstream

        p = self._params
        return run_slipstream(context, p["plane"], base=p["base"], reference_alpha=p["alpha"],
                              generate_report=p["report"])

    def on_success(self, result) -> None:
        self._common_success(result, list(result.result.summary().items()))


# --------------------------------------------------------------------------- #
# Charneira e servos
# --------------------------------------------------------------------------- #


class HingeTab(_ResultsMixin, BaseTab):
    """Momento de charneira de cada comando e torque de servo."""

    figure_title = "Momento de charneira"
    uses_profiles = False

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, app, "Momento de charneira e servos", "profiles_aircraft")

    def build_specific_controls(self, parent: ttk.Frame) -> None:
        AircraftInfoBox(parent, self.app, owner=self).pack(fill="x", padx=6, pady=6)
        ttk.Label(parent, text=(
            "VLM com malha fina na corda (≥ 12 painéis nas superfícies com comando): a carga dos painéis atrás da "
            "dobradiça dá o Ch de cada comando contra α e δ, e o momento na velocidade de dimensionamento dá o "
            "torque do servo. Roda em segundos, sem XFOIL. Com a esteira da hélice ligada, o profundor e o leme "
            "soprados entram com a pressão dinâmica maior."), foreground="#666666", wraplength=470,
            justify="left").pack(anchor="w", padx=8, pady=4)
        box = ttk.LabelFrame(parent, text="Dimensionamento")
        box.pack(fill="x", padx=6, pady=6)
        self.speed = LabeledEntry(box, "Velocidade [m/s] (0 = VD)", 0.0, "float",
                                  tooltip="VD = (VD/VC) × V de cruzeiro, de Desempenho › Desempenho em voo.")
        self.a0 = LabeledEntry(box, "α mínimo [°]", -4.0, "float")
        self.a1 = LabeledEntry(box, "α máximo [°]", 14.0, "float")
        self.visc = LabeledEntry(box, "Fator viscoso sobre o Ch", 1.0, "float",
                                 tooltip="1 é conservador. Perfis finos a baixo Reynolds medem 0,6 a 0,9 do Ch "
                                         "potencial.")
        self.sf = LabeledEntry(box, "Fator de segurança", 1.5, "float")
        self.link = LabeledEntry(box, "Braço do servo / braço do horn", 1.0, "float",
                                 tooltip="Horn mais longo que o braço do servo (razão < 1) reduz o torque e o curso.")
        for i, w in enumerate((self.speed, self.a0, self.a1, self.visc, self.sf, self.link)):
            w.grid(row=i // 2, column=i % 2, sticky="ew")

    def apply_to_config(self, config: AppConfig) -> None:
        self.apply_common_to_config(config)
        h = config.performance.hinge
        h.speed_ms = self.speed.get(h.speed_ms)
        h.alpha_min_deg, h.alpha_max_deg = self.a0.get(h.alpha_min_deg), self.a1.get(h.alpha_max_deg)
        h.viscous_factor, h.safety_factor = self.visc.get(h.viscous_factor), self.sf.get(h.safety_factor)
        h.linkage_ratio = self.link.get(h.linkage_ratio)
        if getattr(self, "_capture", False):
            plane, _tab = _plane(self.app)
            self._params = dict(plane=plane, report=bool(self.generate_report.get()))

    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        h = config.performance.hinge
        for w, v in ((self.speed, h.speed_ms), (self.a0, h.alpha_min_deg), (self.a1, h.alpha_max_deg),
                     (self.visc, h.viscous_factor), (self.sf, h.safety_factor), (self.link, h.linkage_ratio)):
            w.set(v)

    def start(self) -> None:
        self._capture = True
        try:
            super().start()
        finally:
            self._capture = False

    def execute(self, context: RunContext):
        from pipelines.aero_extras import run_hinge

        p = self._params
        return run_hinge(context, p["plane"], generate_report=p["report"])

    def on_success(self, result) -> None:
        r = result.result
        rows = list(r.summary().items())
        for c in r.controls:
            row = c.to_row()
            rows.append((f"  {c.name}: Chα / Chδ [/°]", f"{row['Chα [/°]']:+.4f} / {row['Chδ [/°]']:+.4f}"))
            rows.append((f"  {c.name}: |H| máx [N·cm]", f"{row['|H| máx [N·cm]']:.2f} (α {row['em α [°]']:g}°, "
                                                         f"δ {row['em δ [°]']:+g}°)"))
        self._common_success(result, rows)

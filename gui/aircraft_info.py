"""Caixas comuns das abas da aeronave: a aeronave em uso e o que a análise completa calcula junto."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from gui.palette import OFF, ON
from typing import Any, List, Optional

from gui.widgets import PADDING


def _control_kind(plane, control, surface) -> str:
    kind = getattr(surface, "kind", "")
    if kind == "vtail":
        return "leme"
    if kind == "htail":
        return "profundor"
    return "aileron" if control.antisymmetric else "flape/elevon"


def describe_aircraft(app) -> str:
    """Resumo da aeronave da subaba Geometria (uma ou duas linhas)."""
    tab = getattr(app, "aircraft_tab", None)
    if tab is None:
        return "—"
    plane = tab.aircraft
    try:
        wing = plane.wing
        foils = sorted({s.airfoil for s in wing.sections if s.airfoil})
        controls = []
        for surf in plane.surfaces:
            for c in surf.controls:
                kind = _control_kind(plane, c, surf)
                controls.append(c.name if kind.split("/")[0] in c.name.lower() else f"{c.name} ({kind})")
        try:
            cg = float(tab.cg_x.get(plane.cg_x))
        except Exception:  # noqa: BLE001
            cg = plane.cg_x
        surfaces = ", ".join(s.name for s in plane.surfaces)
        return (f"{plane.name}: envergadura {plane.reference_span:.3f} m, área {plane.reference_area:.4f} m², "
                f"AR {wing.aspect_ratio:.2f}, CMA {plane.reference_chord:.3f} m, {len(wing.sections)} seções na "
                f"asa; perfis {', '.join(foils) or '—'}; superfícies: {surfaces}; comandos: "
                f"{', '.join(controls) if controls else 'nenhum'}; CG x = {cg:.3f} m.")
    except Exception as exc:  # noqa: BLE001
        return f"Aeronave inválida: {exc}"


class AircraftInfoBox(ttk.LabelFrame):
    """A aeronave da Geometria que a aba vai usar, com atalhos."""

    def __init__(self, master: tk.Misc, app: Any, owner: Optional[Any] = None, note: str = "") -> None:
        super().__init__(master, text="Aeronave (da subaba Geometria)")
        self.app = app
        self.owner = owner
        self.var = tk.StringVar(value="—")
        ttk.Label(self, textvariable=self.var, justify="left", wraplength=470).grid(
            row=0, column=0, columnspan=3, sticky="w", **PADDING)
        ttk.Button(self, text="Atualizar", command=self.refresh).grid(row=1, column=0, sticky="w", **PADDING)
        ttk.Button(self, text="Editar geometria…", command=lambda: self.app.goto("geometry_page")).grid(
            row=1, column=1, sticky="w", **PADDING)
        if owner is not None and getattr(owner, "uses_profiles", False) and hasattr(owner, "folder_var"):
            ttk.Button(self, text="Usar a pasta de Polar e estabilidade", command=self._use_folder).grid(
                row=1, column=2, sticky="w", **PADDING)
        ttk.Label(self, text=note or "A geometria (seções, torção, perfis, comandos) é lida da subaba Geometria "
                                     "ao executar.", foreground="#666666", font=("", 8), wraplength=470,
                  justify="left").grid(row=2, column=0, columnspan=3, sticky="w", padx=6)
        self._last = ""
        self.after(800, self._tick)

    def refresh(self) -> None:
        text = describe_aircraft(self.app)
        if text != self._last:
            self._last = text
            self.var.set(text)

    def _tick(self) -> None:
        try:
            self.refresh()
        except Exception:  # noqa: BLE001
            pass
        if self.winfo_exists():
            self.after(2000, self._tick)

    def _use_folder(self) -> None:
        tab = getattr(self.app, "aircraft_tab", None)
        if tab is not None and tab.folder_var.get():
            self.owner.folder_var.set(tab.folder_var.get())


# --------------------------------------------------------------------------- #
# O que a análise completa calcula junto
# --------------------------------------------------------------------------- #

def _resolve(app, owner, attr: str, name: str):
    obj = owner if attr == "owner" else getattr(app, attr, None)
    return getattr(obj, name, None) if obj is not None else None


def linked_items(app, owner) -> List[dict]:
    """Etapas da análise completa: rótulo, variável liga/desliga, detalhe e subaba."""

    def n_controls():
        tab = getattr(app, "aircraft_tab", None)
        n = sum(len(s.controls) for s in tab.aircraft.surfaces) if tab is not None else 0
        return f"{n} comando(s)" if n else "a aeronave não tem comandos"

    def tail():
        tab = getattr(app, "aircraft_tab", None)
        return "" if tab is not None and tab.aircraft.horizontal_tail is not None else "sem profundor"

    def wind():
        w = getattr(owner, "crosswind", None)
        try:
            v = float(w.get(0.0)) if w is not None else 0.0
        except Exception:  # noqa: BLE001
            v = 0.0
        return f"{v:g} m/s" if v > 0 else "vento 0: defina em Decolagem"

    return [
        dict(label="Margem estática e ponto neutro", var=None, detail=lambda: "sai da própria polar",
             target="static_page"),
        dict(label="Derivadas látero-direcionais (β)", var=("owner", "lateral_on"), target="static_page",
             detail=lambda: "Cnβ, Clβ, Cyβ e varredura em β"),
        dict(label="Esteira da asa no profundor (dε/dα)", var=("owner", "tail_wake_on"), detail=tail,
             target="tail_wake_tab"),
        dict(label="Autoridade e trimagem dos comandos", var=("owner", "controls_on"), detail=n_controls,
             target="control_page"),
        dict(label="Carga útil na decolagem", var=("owner", "with_payload"), target="takeoff_page"),
        dict(label="Efeito solo na corrida", var=("owner", "ground_effect"), callback=("owner", "_update_ground_info"),
             target="takeoff_page"),
        dict(label="Vento de través", var=("owner", "crosswind_on"), detail=wind, target="takeoff_page"),
        dict(label="Estrutura: cargas, longarina e massa", var=("owner", "structure_enabled"),
             callback=("owner", "_update_structure_box"), target="structure_page"),
        dict(label="Esteira da hélice", var=("slipstream_tab", "enabled"), target="slipstream_tab",
             detail=lambda: "posição e tração na subaba"),
        dict(label="Arrasto parasita da fuselagem", var=("drag_tab", "include_fuselage"), target="drag_tab",
             callback=("drag_tab", "_apply_now"),
             detail=lambda: "desligado = polar 3D sem o CD0 da fuselagem"),
        dict(label="Arrasto parasita por componente", var=("drag_tab", "use_buildup"), target="drag_tab",
             callback=("drag_tab", "_apply_now"),
             detail=lambda: "desligado = parasita da fuselagem (atrito)"),
    ]


class LinkedAnalysesBox(ttk.LabelFrame):
    """O que a análise completa calcula junto: liga/desliga cada etapa e atalho para a subaba."""

    def __init__(self, master: tk.Misc, app: Any, owner: Any) -> None:
        super().__init__(master, text="Calculado junto com esta análise")
        self.app = app
        self.owner = owner
        self._rows = []
        ttk.Label(self, text="Marque o que entra na análise. Abrir › leva à subaba onde o item é configurado "
                             "e onde o resultado aparece.", foreground="#666666", font=("", 8), wraplength=520,
                  justify="left").grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(2, 4))
        for i, item in enumerate(linked_items(app, owner), start=1):
            proxy = tk.BooleanVar(value=True)
            if item.get("var") is None:
                ttk.Label(self, text="   " + item["label"]).grid(row=i, column=0, sticky="w", padx=6, pady=1)
            else:
                ttk.Checkbutton(self, text=item["label"], variable=proxy,
                                command=lambda it=item, p=proxy: self._toggle(it, p)).grid(
                    row=i, column=0, sticky="w", padx=6, pady=1)
            state = tk.StringVar(value="")
            state_label = ttk.Label(self, textvariable=state, font=("", 8, "bold"), width=12)
            state_label.grid(row=i, column=1, sticky="w", padx=(6, 0))
            detail = tk.StringVar(value="")
            ttk.Label(self, textvariable=detail, foreground="#666666", font=("", 8)).grid(
                row=i, column=2, sticky="w", padx=6)
            ttk.Button(self, text="Abrir ›", width=9, command=lambda t=item["target"]: self.app.goto(t)).grid(
                row=i, column=3, sticky="e", padx=4, pady=1)
            self._rows.append((item, proxy, detail, state, state_label))
        self.columnconfigure(2, weight=1)
        self.after(800, self._tick)

    def _toggle(self, item, proxy) -> None:
        var = _resolve(self.app, self.owner, *item["var"])
        if var is None:
            return
        var.set(bool(proxy.get()))
        cb = item.get("callback")
        if cb:
            fn = _resolve(self.app, self.owner, *cb)
            if callable(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass

    def _tick(self) -> None:
        for item, proxy, detail, state, state_label in self._rows:
            on = True
            if item.get("var") is not None:
                var = _resolve(self.app, self.owner, *item["var"])
                try:
                    if var is not None and bool(var.get()) != bool(proxy.get()):
                        proxy.set(bool(var.get()))
                except Exception:  # noqa: BLE001
                    pass
                on = bool(proxy.get())
            # Símbolo junto da cor: ● ligado, ○ desligado (não depende de enxergar o verde).
            state.set(("● sempre" if item.get("var") is None else "● ligado") if on else "○ desligado")
            state_label.configure(foreground=ON if on else OFF)
            try:
                detail.set(item["detail"]() if item.get("detail") else "")
            except Exception:  # noqa: BLE001
                detail.set("")
        if self.winfo_exists():
            self.after(1000, self._tick)

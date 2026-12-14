"""Caixas comuns das abas da aeronave: a aeronave em uso e o que a análise completa calcula junto."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, List, Optional, Tuple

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

def _var(app, attr: str, name: str):
    obj = getattr(app, attr, None)
    return getattr(obj, name, None) if obj is not None else None


def _bool(app, attr, name) -> Optional[bool]:
    v = _var(app, attr, name)
    try:
        return bool(v.get()) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


def linked_items(app) -> List[Tuple[str, Callable[[], str], str]]:
    """(rótulo, estado, subaba onde configurar)."""

    def always(text="sempre"):
        return lambda: text

    def flag(attr, name, on="ligado", off="desligado"):
        def f():
            b = _bool(app, attr, name)
            return "?" if b is None else (on if b else off)
        return f

    def crosswind():
        w = _var(app, "aircraft_tab", "crosswind")
        try:
            v = float(w.get(0.0)) if w is not None else 0.0
        except Exception:  # noqa: BLE001
            v = 0.0
        return f"ligado ({v:g} m/s)" if v > 0 else "desligado (vento 0)"

    def tail():
        tab = getattr(app, "aircraft_tab", None)
        return "sempre" if tab is not None and tab.aircraft.horizontal_tail is not None else "sem profundor"

    def controls():
        tab = getattr(app, "aircraft_tab", None)
        n = sum(len(s.controls) for s in tab.aircraft.surfaces) if tab is not None else 0
        return f"sempre ({n} comando(s))" if n else "sem comandos"

    return [
        ("Estabilidade estática e látero-direcional", always(), "static_page"),
        ("Esteira da asa no profundor (dε/dα)", tail, "tail_wake_tab"),
        ("Autoridade e trimagem dos comandos", controls, "control_page"),
        ("Carga útil na decolagem", flag("aircraft_tab", "with_payload"), "takeoff_page"),
        ("Efeito solo na corrida", flag("aircraft_tab", "ground_effect"), "takeoff_page"),
        ("Vento de través", crosswind, "takeoff_page"),
        ("Estrutura: cargas, longarina e massa", flag("aircraft_tab", "structure_enabled"), "structure_page"),
        ("Esteira da hélice na polar", flag("slipstream_tab", "enabled"), "slipstream_tab"),
        ("Arrasto parasita por componente", flag("drag_tab", "use_buildup", "build-up", "fuselagem (padrão)"),
         "drag_tab"),
    ]


class LinkedAnalysesBox(ttk.LabelFrame):
    """Lista do que a análise completa calcula junto, com o estado e um atalho para configurar."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, text="Calculado junto com esta análise")
        self.app = app
        self._rows: List[Tuple[tk.StringVar, ttk.Label, Callable[[], str]]] = []
        ttk.Label(self, text="Abrir › leva à subaba onde o item é configurado e onde o resultado aparece; o que estiver desligado não entra.",
                  foreground="#666666", font=("", 8), wraplength=520, justify="left").grid(
            row=0, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 4))
        for i, (label, state, target) in enumerate(linked_items(app), start=1):
            ttk.Label(self, text=label).grid(row=i, column=0, sticky="w", padx=6, pady=1)
            var = tk.StringVar(value="")
            lab = ttk.Label(self, textvariable=var, font=("", 8, "bold"))
            lab.grid(row=i, column=1, sticky="w", padx=6)
            ttk.Button(self, text="Abrir ›", width=9, command=lambda t=target: self.app.goto(t)).grid(
                row=i, column=2, sticky="e", padx=4, pady=1)
            self._rows.append((var, lab, state))
        self.columnconfigure(0, weight=1)
        self.after(1000, self._tick)

    def _tick(self) -> None:
        for var, lab, state in self._rows:
            try:
                text = state()
            except Exception:  # noqa: BLE001
                text = "?"
            var.set(text)
            off = text.startswith(("desligado", "sem ", "fuselagem", "?"))
            lab.configure(foreground="#888888" if off else "#2E6B30")
        if self.winfo_exists():
            self.after(1500, self._tick)

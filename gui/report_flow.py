"""Fluxo do relatório de aerodinâmica.

Um modo da barra lateral que mostra só as etapas do relatório, na ordem de
projeto: perfil (seleção, otimização, sensibilidade), validação 2D com CFD,
aeronave 3D (geometria, polar, hélice, winglet, estol), estabilidade e
controle, desempenho e, no fim, o painel do relatório e a análise completa.

O painel (:class:`ReportPanel`) lista cada etapa com o estado, como ela roda,
se está ligada e os parâmetros que determinam o resultado, lidos dos campos
das abas no momento.
"""

from __future__ import annotations

from core.result_rows import crosswind_rows  # noqa: F401

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List

from gui.palette import MUTED, OFF, ON, WARN

from core.navigation import (  # noqa: E402,F401 - reexportados
    MODE_LABELS, MODE_PROJECT, MODE_REPORT, REPORT_NAVIGATION,
)


from core.report_params import (  # noqa: E402,F401 - reexportados
    STEPS, collect_config, step_active, step_params,
)


# --------------------------------------------------------------------------- #
# Seções escolhidas para exportar
# --------------------------------------------------------------------------- #

def chosen_sections() -> List[str]:
    from gui import prefs
    from iolayer.report_sections import SPECS, default_keys

    saved = prefs.get("report_sections", None)
    known = {s.key for s in SPECS}
    if not isinstance(saved, list):
        return default_keys()
    return [k for k in saved if k in known]


def remember_sections(keys: List[str]) -> None:
    from gui import prefs

    prefs.set("report_sections", list(keys))


class SectionPicker(ttk.LabelFrame):
    """Quais seções entram no relatório exportado, com a data do resultado guardado de cada uma."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master, text="Seções do relatório exportado (LaTeX)")
        from iolayer.report_sections import SPECS

        self.app = app
        self.vars: Dict[str, tk.BooleanVar] = {}
        self.states: Dict[str, ttk.Label] = {}
        chosen = set(chosen_sections())
        ttk.Label(self, text="Cada análise guarda as suas seções ao terminar, com as condições daquele momento; "
                             "o relatório junta o último resultado de cada uma, mesmo de sessões anteriores. "
                             "○ = ainda sem resultado guardado.",
                  foreground=MUTED, font=("", 8), wraplength=700, justify="left").grid(
            row=0, column=0, columnspan=6, sticky="w", padx=6, pady=(2, 4))
        per_col = (len(SPECS) + 2) // 3
        for i, spec in enumerate(SPECS):
            col, r = divmod(i, per_col)
            var = tk.BooleanVar(value=spec.key in chosen)
            self.vars[spec.key] = var
            cell = ttk.Frame(self)
            cell.grid(row=1 + r, column=col, sticky="w", padx=6, pady=0)
            ttk.Checkbutton(cell, text=spec.title, variable=var, command=self._save).pack(side="left")
            state = ttk.Label(cell, text="", font=("", 8))
            state.pack(side="left", padx=(4, 0))
            self.states[spec.key] = state
        for c in range(3):
            self.columnconfigure(c, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=2 + per_col, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 4))
        ttk.Button(bar, text="Padrão", command=self._defaults).pack(side="left")
        ttk.Button(bar, text="Só as que têm resultado", command=self._only_ready).pack(side="left", padx=6)

    def _save(self) -> None:
        remember_sections([k for k, v in self.vars.items() if v.get()])

    def _defaults(self) -> None:
        from iolayer.report_sections import default_keys

        keys = set(default_keys())
        for k, v in self.vars.items():
            v.set(k in keys)
        self._save()

    def _only_ready(self) -> None:
        from iolayer.report_sections import section_states

        states = section_states(self.app)
        for k, v in self.vars.items():
            v.set(v.get() and states.get(k, "").startswith("✓"))
        self._save()

    def refresh(self) -> None:
        from iolayer.report_sections import section_states

        try:
            states = section_states(self.app)
        except Exception:  # noqa: BLE001
            return
        for k, lab in self.states.items():
            text = states.get(k, "")
            lab.configure(text=text, foreground=(WARN if "⚠" in text else "#1F5FA6") if text.startswith("✓") else OFF)


# --------------------------------------------------------------------------- #
# Painel do relatório
# --------------------------------------------------------------------------- #

class ReportPanel(ttk.Frame):
    """Todas as etapas do relatório: estado, como rodam, se estão ligadas e o que as determina."""

    def __init__(self, master: tk.Misc, app: Any) -> None:
        super().__init__(master)
        from gui.widgets import ScrollableFrame

        self.app = app
        self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=1)
        ttk.Label(self, text="Painel do relatório de aerodinâmica", font=("", 12, "bold")).grid(
            row=0, column=0, sticky="w", padx=8, pady=(8, 2))
        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 6))
        ttk.Button(bar, text="Atualizar", command=self.refresh).pack(side="left")
        ttk.Button(bar, text="Exportar relatório (LaTeX)…", command=app.export_latex).pack(side="left", padx=6)
        ttk.Button(bar, text="Ir para a análise completa ›", command=lambda: app.goto("aircraft_tab")).pack(
            side="left")
        self.stamp = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.stamp, foreground=MUTED).pack(side="left", padx=10)
        self.scroll = ScrollableFrame(self)
        self.scroll.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self._rows: List[tuple] = []
        self.picker = SectionPicker(self.scroll.inner, app)
        self.picker.grid(row=0, column=0, columnspan=6, sticky="ew", pady=(0, 10))
        self._build()
        self.bind("<Map>", lambda _e: self.after(50, self.refresh), add="+")
        self.after(1500, self._tick)

    def home_status(self) -> str:
        return ""

    def _build(self) -> None:
        inner = self.scroll.inner
        inner.columnconfigure(4, weight=1, minsize=260)
        heads = ("Etapa", "Estado", "Como roda", "Ligada", "Parâmetros que determinam o resultado", "")
        for j, h in enumerate(heads):
            ttk.Label(inner, text=h, font=("", 9, "bold")).grid(row=1, column=j, sticky="w", padx=4, pady=(0, 4))
        r = 2
        n = 0
        for group, nodes in REPORT_NAVIGATION:
            ttk.Label(inner, text=group, font=("", 10, "bold")).grid(row=r, column=0, columnspan=6, sticky="w",
                                                                     padx=2, pady=(8, 2))
            r += 1
            for label, attr in nodes:
                if attr == "report_page":
                    continue
                n += 1
                info = STEPS.get(attr, {})
                name = ttk.Frame(inner)
                name.grid(row=r, column=0, sticky="nw", padx=4, pady=3)
                ttk.Label(name, text=f"{n}. {label}", font=("", 9, "bold")).pack(anchor="w")
                ttk.Label(name, text=info.get("what", ""), foreground=MUTED, font=("", 8),
                          wraplength=220, justify="left").pack(anchor="w")
                state = ttk.Label(inner, text="", width=14)
                state.grid(row=r, column=1, sticky="nw", padx=4, pady=3)
                ttk.Label(inner, text=info.get("how", ""), foreground=MUTED).grid(row=r, column=2, sticky="nw",
                                                                                 padx=4, pady=3)
                active = ttk.Label(inner, text="", font=("", 9, "bold"), width=12)
                active.grid(row=r, column=3, sticky="nw", padx=4, pady=3)
                params = ttk.Label(inner, text="", justify="left", wraplength=320)
                params.grid(row=r, column=4, sticky="nwe", padx=4, pady=3)
                params.bind("<Configure>", lambda e, w=None: e.widget.configure(
                    wraplength=max(e.width - 6, 240)) if abs(int(str(e.widget.cget("wraplength")) or 0)
                                                              - (e.width - 6)) > 8 else None)
                ttk.Button(inner, text="Abrir ›", width=8, command=lambda a=attr: self.app.goto(a)).grid(
                    row=r, column=5, sticky="ne", padx=4, pady=3)
                ttk.Separator(inner, orient="horizontal").grid(row=r + 1, column=0, columnspan=6, sticky="ew")
                self._rows.append((attr, state, active, params))
                r += 2

    def _states(self) -> None:
        home = getattr(self.app, "home", None)
        for attr, state, active, _params in self._rows:
            try:
                text = home._state(attr)[0] if home is not None else ""
            except Exception:  # noqa: BLE001
                text = ""
            if text.startswith("✓"):
                short = text.split(" ", 1)[-1]
                for prefix in ("calculado às ", "calculado em ", "na análise às ", "na análise em "):
                    short = short.replace(prefix, "")
                state.configure(text="✓ " + short, foreground="#1F5FA6")
            elif text.startswith("⚠"):
                state.configure(text="⚠ desatualizado", foreground=WARN)
            elif text.startswith("○"):
                state.configure(text="○ pendente", foreground=OFF)
            else:
                state.configure(text="· entrada" if attr == "geometry_page" else "○ pendente", foreground=OFF)
            on = step_active(self.app, attr)
            how = STEPS.get(attr, {}).get("how", "")
            if on is None and how in ("própria aba", "entrada"):
                active.configure(text="— ao rodar", foreground=OFF)
            elif on is None:
                active.configure(text="● sempre", foreground=ON)
            else:
                active.configure(text="● ligado" if on else "○ desligado", foreground=ON if on else OFF)

    def refresh(self) -> None:
        import time

        config = collect_config(self.app)
        for attr, _state, _active, params in self._rows:
            params.configure(text="\n".join("• " + p for p in step_params(self.app, attr, config)))
        self._states()
        self.picker.refresh()
        self.stamp.set("lido às " + time.strftime("%H:%M:%S"))

    def _tick(self) -> None:
        try:
            if self.winfo_ismapped():
                self._states()
        except tk.TclError:
            return
        self.after(2000, self._tick)


# --------------------------------------------------------------------------- #
# Ventos laterais
# --------------------------------------------------------------------------- #

def build_crosswind_controls(page: Any, app: Any) -> None:
    """Campos da análise de vento lateral, ligados aos mesmos campos da análise completa."""
    tab = app.aircraft_tab
    box = ttk.LabelFrame(page.inner, text="Vento lateral (os mesmos campos de Decolagem e Polar e estabilidade)")
    box.pack(fill="x", padx=6, pady=6)
    ttk.Checkbutton(box, text="Derivadas látero-direcionais (varredura em β)", variable=tab.lateral_on).grid(
        row=0, column=0, columnspan=2, sticky="w", padx=6, pady=2)
    ttk.Checkbutton(box, text="Derrapagem com vento de través na decolagem", variable=tab.crosswind_on).grid(
        row=1, column=0, columnspan=2, sticky="w", padx=6, pady=2)
    for i, (label, entry) in enumerate((("Vento de través [m/s]", tab.crosswind),
                                        ("β máximo [°]", tab.beta_max), ("Passo em β [°]", tab.beta_step)),
                                       start=2):
        ttk.Label(box, text=label).grid(row=i, column=0, sticky="w", padx=6, pady=2)
        ttk.Entry(box, textvariable=entry.variable, width=9).grid(row=i, column=1, sticky="w", padx=6, pady=2)

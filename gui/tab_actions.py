"""Próximos passos e ações de linha de cada aba (ligados às classes na importação).

Fica num lugar só para que o mapa "resultado → o que fazer com ele" do
programa inteiro possa ser lido de uma vez.
"""

from __future__ import annotations

import math
from typing import Any, List, Tuple

from gui import next_steps as ns

Actions = List[Tuple[str, Any]]


def _top_names(result: Any, n: int = 3) -> List[str]:
    topsis = getattr(result, "topsis", None)
    return [str(r["profile"]) for r in topsis.ranking()][:n] if topsis is not None else []


# -- Seleção ---------------------------------------------------------------- #
def _selection_rows(self) -> Actions:
    return [("Abrir no editor", lambda name: ns.open_in_editor(self.app, ns.airfoil_file(self.last_result, name))),
            ("Otimizar este", lambda name: ns.optimize_profiles(self.app, self.folder_var.get(), [name]))]


def _selection_next(self, result) -> Actions:
    names = _top_names(result)
    if not names:
        return []
    return [(f"Otimizar os {len(names)} primeiros",
             lambda: ns.optimize_profiles(self.app, self.folder_var.get(), names)),
            (f"Copiar os {len(names)} para perfis 3D",
             lambda: ns.copy_to_aircraft(self.app, [ns.airfoil_file(result, n) for n in names]))]


# -- Otimização ------------------------------------------------------------- #
def _optimization_rows(self) -> Actions:
    return [("Abrir no editor",
             lambda name: ns.open_in_editor(self.app, ns.optimized_file_for(self.app, self.last_result, name))),
            ("Copiar para perfis 3D",
             lambda name: ns.copy_to_aircraft(self.app, [ns.optimized_file_for(self.app, self.last_result, name)]))]


def _optimization_next(self, result) -> Actions:
    from gui.active_profile import optimized_candidates

    files = [path for _label, path in optimized_candidates(self.app, result)]
    if not files:
        return []
    return [("Abrir o melhor no editor", lambda: ns.open_in_editor(self.app, files[0])),
            ("Copiar para perfis 3D", lambda: ns.copy_to_aircraft(self.app, files))]


# -- Carga útil ------------------------------------------------------------- #
def _mission_rows(self) -> Actions:
    return [("Abrir no editor", lambda name: ns.open_in_editor(self.app, ns.airfoil_file(self.last_result, name)))]


# -- Aeronave --------------------------------------------------------------- #
def _aircraft_next(self, result) -> Actions:
    app = self.app
    return [("Ver o estol", lambda: app.goto("stall_tab")),
            ("Rodar desempenho em voo", lambda: ns.run_tab(app, "flight_tab")),
            ("Estabilidade estática", lambda: app.goto("static_page"))]


def _stall_next(self, result) -> Actions:
    res = getattr(result, "result", None)
    out: Actions = []
    wash = getattr(res, "washout_recommended", float("nan"))
    if res is not None and math.isfinite(wash) and abs(wash) > 1e-6:
        out.append((f"Aplicar washout {wash:+.1f}° na ponta", lambda: ns.apply_washout(self.app, wash)))
    out.append(("Rodar Polar e estabilidade", lambda: ns.run_tab(self.app, "aircraft_tab")))
    return out


def _flight_next(self, result) -> Actions:
    app = self.app
    return [("Diagrama V-n", lambda: app.goto("vn_page")),
            ("Autoridade de controle", lambda: app.goto("control_page")),
            ("Estabilidade dinâmica", lambda: app.goto("dynamics_page"))]


# -- Winglet / endplate ----------------------------------------------------- #
def _winglet_apply(self, key: str) -> None:
    from core.result_views import winglet_design

    design = winglet_design(self.last_result, key)
    cfg = getattr(self.app.app_config.performance, "winglet", None)
    ns.apply_winglet(self.app, design, getattr(cfg, "n_span", 6),
                     self.folder_var.get() or self.app.aircraft_tab.folder_var.get() or None)


def _winglet_rows(self) -> Actions:
    return [("Aplicar à geometria", lambda key: _winglet_apply(self, key))]


def _winglet_next(self, result) -> Actions:
    out: Actions = []
    if getattr(getattr(result, "study", None), "best", None) is not None:
        out.append(("Aplicar o melhor à geometria", lambda: _winglet_apply(self, "best")))
    if ns.current_winglet(self.app):
        out.append(("Tirar o winglet da geometria", lambda: ns.remove_winglet(self.app)))
    out.append(("Rodar Polar e estabilidade", lambda: ns.run_tab(self.app, "aircraft_tab")))
    return out


def _extra_next(target: str, label: str):
    def fn(self, result) -> Actions:
        return [(label, lambda: self.app.goto(target))]
    return fn


def install() -> None:
    """Liga as ações às classes das abas."""
    from gui.aircraft_interface import AircraftTab
    from gui.flight_tabs import FlightTab
    from gui.mission_interface import MissionTab
    from gui.optimization_interface import OptimizationTab
    from gui.selection_interface import SelectionTab
    from gui.stall_interface import StallTab

    SelectionTab.row_actions = _selection_rows
    SelectionTab.next_actions = _selection_next
    OptimizationTab.row_actions = _optimization_rows
    OptimizationTab.next_actions = _optimization_next
    MissionTab.row_actions = _mission_rows
    AircraftTab.next_actions = _aircraft_next
    StallTab.next_actions = _stall_next
    FlightTab.next_actions = _flight_next
    try:
        from gui.aero_extra_tabs import DragPolarTab, HingeTab, SlipstreamTab

        DragPolarTab.next_actions = _extra_next("aircraft_tab", "Ir para Polar e estabilidade")
        HingeTab.next_actions = _extra_next("control_page", "Autoridade de controle")
        SlipstreamTab.next_actions = _extra_next("stall_tab", "Ver o estol")
    except ImportError:
        pass
    try:
        from gui.aircraft3d_tabs import WingletTab

        WingletTab.row_actions = _winglet_rows
        WingletTab.next_actions = _winglet_next
    except ImportError:
        pass

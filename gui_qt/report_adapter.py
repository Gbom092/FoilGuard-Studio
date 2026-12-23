"""Ponte entre a janela PySide6 e o código do relatório (``core.report_params``,
``iolayer.report_sections``), que lê a "aplicação" pelos nomes das abas
clássicas (``aircraft_tab.cg_x``, ``openfoam_tab.re``, ``slipstream_tab.enabled``…).

``ReportApp(window)`` oferece esses nomes com os valores da interface nova,
assim o painel, as seções guardadas e o relatório LaTeX são os mesmos nas
duas interfaces.
"""

from __future__ import annotations

from typing import Any, Callable, Optional


class _Val:
    """Imita um campo da interface clássica: ``get(padrão)``."""

    variable = True

    def __init__(self, fn: Callable[[], Any]) -> None:
        self._fn = fn

    def get(self, default: Any = None) -> Any:
        try:
            v = self._fn()
        except Exception:  # noqa: BLE001
            return default
        return default if v is None else v


def _path(config: Any, path: str) -> Any:
    obj = config
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


class _Ns:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class ReportApp:
    def __init__(self, window: Any) -> None:
        self._w = window
        try:
            self.app_config = window.collect_config()
        except Exception:  # noqa: BLE001
            self.app_config = window.app_config

    def collect_config(self):
        return self.app_config

    def goto(self, attr: str) -> None:
        self._w.goto(attr)

    def _cfg(self, path: str) -> _Val:
        return _Val(lambda: _path(self.app_config, path))

    def __getattr__(self, name: str) -> Any:
        w = self.__dict__["_w"]
        page = w.pages.get(name)
        cfg = self._cfg
        if name == "aircraft_tab":
            plane = w.plane.aircraft
            air = page
            payload = getattr(air, "payload", None)
            return _Ns(aircraft=plane, cg_x=_Val(lambda: plane.cg_x),
                       empty_mass=_Val(lambda: plane.empty_mass_kg),
                       last_result=getattr(air, "last_result", None),
                       lateral_on=cfg("performance.analysis3d.lateral_derivatives"),
                       tail_wake_on=cfg("performance.analysis3d.tail_wake"),
                       controls_on=cfg("performance.analysis3d.control_analysis"),
                       crosswind_on=cfg("performance.analysis3d.crosswind_check"),
                       ground_effect=cfg("performance.aircraft.ground_effect"),
                       structure_enabled=cfg("structure.enabled"),
                       with_payload=_Val(lambda: payload.isChecked() if payload is not None else True),
                       crosswind=cfg("performance.mission.crosswind_ms"))
        if name == "slipstream_tab":
            return _Ns(enabled=cfg("performance.slipstream.enabled"))
        if name == "drag_tab":
            return _Ns(include_fuselage=cfg("performance.drag.include_fuselage"),
                       use_buildup=cfg("performance.drag.enabled"))
        if name == "openfoam_tab":
            last = getattr(page, "last_result", None)
            return _Ns(re=_Val(lambda: page.re.get(None)), a0=_Val(lambda: page.a0.get(None)),
                       a1=_Val(lambda: page.a1.get(None)), da=_Val(lambda: page.da.get(None)),
                       tu=_Val(lambda: 100.0 * self.app_config.flow.openfoam_turbulence),
                       last_export=getattr(last, "export_dir", None))
        if name == "tail_wake_tab":
            return _Ns(a0=_Val(lambda: page.a0.get(None)), a1=_Val(lambda: page.a1.get(None)),
                       aref=_Val(lambda: page.aref.get(None)))
        if page is not None:
            return page
        raise AttributeError(name)


def store_run(window: Any, page: Any) -> list:
    """Guarda as seções do relatório desta execução (como na interface clássica)."""
    from iolayer.report_sections import store_run as _store

    result = getattr(page, "last_result", None)
    if result is None:
        return []
    return _store(ReportApp(window), page.attr, result)


def step_state(window: Any, attr: str) -> Optional[str]:
    """``✓ hh:mm``, ``○ pendente`` ou ``· entrada`` (geometria)."""
    import time

    if attr == "geometry_page":
        return "· entrada" if not window.plane.error else "⚠ geometria inválida"
    page = window.pages.get(attr)
    if page is None:
        return "○ pendente"
    src = window.pages.get(getattr(page, "source", "") or "")
    when = getattr(src if src is not None else page, "last_success_at", None)
    if not when:
        return "○ pendente"
    return "✓ " + time.strftime("%H:%M" if time.time() - when < 86400 else "%d/%m %H:%M", time.localtime(when))


def chosen_sections() -> list:
    """Seções escolhidas para o LaTeX (a mesma preferência da interface clássica)."""
    from gui import prefs
    from iolayer.report_sections import SPECS, default_keys

    saved = prefs.get("report_sections", None)
    known = {s.key for s in SPECS}
    if not isinstance(saved, list):
        return default_keys()
    return [k for k in saved if k in known]


def remember_sections(keys) -> None:
    from gui import prefs

    prefs.set("report_sections", list(keys))

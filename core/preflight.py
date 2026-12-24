"""Checagem antes de rodar: incoerências que só apareceriam no fim da análise.

Cada página pede ``check(attr, config, aircraft, folder)`` antes de começar.
A lista volta com dois níveis:

* ``erro``: a análise vai falhar ou dar um resultado sem sentido (pasta de
  perfis vazia, aeronave instável, trem de pouso à frente do CG…);
* ``aviso``: a análise roda, mas provavelmente não mostra o que se quer (faixa
  de α que não pega o estol, Reynolds do XFOIL longe do voo, busca longa…).

As contas são baratas (milissegundos); a única mais cara é a margem estática
pelo VLM linear (duas soluções, ~0,3 s), guardada por geometria.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ERROR = "erro"
WARNING = "aviso"

#: Páginas que usam a aeronave 3D.
AIRCRAFT_PAGES = {
    "geometry_page", "view3d_tab", "aircraft_tab", "drag_tab", "stall_tab", "slipstream_tab", "winglet_tab",
    "vlm_conv_tab", "xflr_tab", "panel3d_tab", "static_page", "crosswind_page", "tail_wake_tab", "dynamics_page",
    "robust_tab", "control_page", "hinge_tab", "flight_tab", "sim6dof_tab", "wb_page", "vn_page",
    "control_sizing_tab", "flight_show_tab", "stall_fix_tab", "flight_log_tab",
    "structure_page", "aeroelastic_tab", "pareto_tab", "takeoff_page", "cfd3d_tab", "home_page",
}
#: Páginas cujo resultado depende de enxergar o estol da aeronave.
STALL_PAGES = {"stall_tab", "aircraft_tab", "takeoff_page", "sim6dof_tab", "control_sizing_tab",
               "pareto_tab", "flight_tab", "home_page"}
#: Páginas 2D que precisam do CLmax dos perfis.
STALL_2D_PAGES = {"selection_tab", "optimization_tab", "sensitivity_tab", "mission_tab"}
#: Páginas que precisam da pista.
RUNWAY_PAGES = {"takeoff_page", "mission_tab", "aircraft_tab", "pareto_tab", "home_page"}


@dataclass
class Issue:
    level: str
    text: str
    fix: str = ""

    def line(self) -> str:
        head = "Erro" if self.level == ERROR else "Aviso"
        return f"{head}: {self.text}" + (f" {self.fix}" if self.fix else "")


_SM_CACHE: Dict[str, float] = {}


def _plane_key(aircraft: Any) -> str:
    try:
        raw = json.dumps(aircraft.to_dict(), sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        raw = repr(aircraft)
    return hashlib.sha1(raw.encode()).hexdigest()


def static_margin(aircraft: Any, speed: float = 14.0) -> float:
    """Margem estática pelo VLM linear (fração da corda média), com cache."""
    key = f"{_plane_key(aircraft)}:{aircraft.cg_x:.6f}"
    if key not in _SM_CACHE:
        from aircraft.studies3d import _VLMTrim

        _SM_CACHE[key] = float(_VLMTrim(aircraft, speed).static_margin(aircraft.cg_x))
    return _SM_CACHE[key]


def gear_position(aircraft: Any, config: Any) -> float:
    gear = getattr(aircraft, "landing_gear", None)
    x = float(getattr(gear, "main_x", float("nan"))) if gear is not None else float("nan")
    if math.isfinite(x):
        return x
    x = float(getattr(config.performance.flight, "main_gear_x_m", 0.0) or 0.0)
    return x if x > 0 else float("nan")


def _count_profiles(folder: Path) -> int:
    try:
        return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".dat", ".txt"))
    except OSError:
        return 0


def check(attr: str, config: Any, aircraft: Any = None, folder: Optional[str | Path] = None,
          with_vlm: bool = True) -> List[Issue]:
    """Problemas previsíveis antes de rodar a página ``attr``."""
    out: List[Issue] = []
    perf = config.performance

    # -- Perfis (2D) ------------------------------------------------------ #
    if folder:
        f = Path(folder)
        if not f.is_dir():
            out.append(Issue(ERROR, f"A pasta de perfis não existe: {f}.", "Escolha outra no cartão Perfis."))
        elif _count_profiles(f) == 0:
            out.append(Issue(ERROR, f"A pasta de perfis está vazia: {f}.",
                             "Coloque arquivos .dat nela ou escolha outra pasta."))
    if attr in STALL_2D_PAGES and config.analysis.alpha_max < 12.0:
        out.append(Issue(WARNING, f"A faixa de α dos perfis vai só até {config.analysis.alpha_max:g}°: o CLmax "
                                  "provavelmente não aparece.", "Use α máximo de 14° a 18°."))

    plane_ok = aircraft is not None
    if plane_ok and attr in STALL_2D_PAGES | {"selection_tab"}:
        chord = float(getattr(aircraft, "reference_chord", 0.0) or 0.0)
        nu = float(perf.analysis3d.kinematic_viscosity or 1.5e-5)
        re_flight = perf.analysis3d.velocity_ms * chord / nu if chord > 0 else float("nan")
        re_x = float(config.xfoil.reynolds)
        if math.isfinite(re_flight) and re_flight > 0 and not 0.5 <= re_x / re_flight <= 2.0:
            out.append(Issue(WARNING, f"O Reynolds das polares ({re_x:,.0f}) está longe do voo da aeronave "
                                      f"(≈ {re_flight:,.0f} a {perf.analysis3d.velocity_ms:g} m/s na corda média)."
                                      .replace(",", "."), "Ajuste o Reynolds em Parâmetros do projeto."))

    # -- Aeronave (3D) ---------------------------------------------------- #
    if attr in AIRCRAFT_PAGES:
        if not plane_ok:
            out.append(Issue(ERROR, "Nenhuma aeronave carregada.", "Abra ou monte uma na página Geometria."))
            return out
        try:
            aircraft.validate()
        except Exception as exc:  # noqa: BLE001
            out.append(Issue(ERROR, f"A geometria tem um problema: {exc}", "Corrija na página Geometria."))
            return out
        if not float(getattr(aircraft, "empty_mass_kg", 0.0) or 0.0) > 0:
            out.append(Issue(ERROR, "A massa vazia da aeronave é zero.", "Informe a massa na Geometria."))
        cg = float(aircraft.cg_x)
        mac = float(aircraft.reference_chord or 0.0)
        if with_vlm and attr != "geometry_page":
            try:
                sm = static_margin(aircraft, float(perf.analysis3d.velocity_ms))
            except Exception:  # noqa: BLE001 - sem VLM não se acusa nada
                sm = float("nan")
            fl = perf.flight
            sm_max = float(getattr(perf.configuration_optimizer, "max_static_margin", 0.25) or 0.25)
            if math.isfinite(sm):
                if sm < 0:
                    out.append(Issue(ERROR, f"A aeronave é instável: margem estática {100 * sm:.1f} % "
                                            "(ponto neutro à frente do CG).",
                                     "Adiante o CG ou aumente o profundor ou o braço da cauda."))
                elif sm < fl.min_static_margin:
                    out.append(Issue(WARNING, f"Margem estática baixa: {100 * sm:.1f} % "
                                              f"(mínimo {100 * fl.min_static_margin:.0f} %).",
                                     "Adiante um pouco o CG."))
                elif sm > sm_max:
                    out.append(Issue(WARNING, f"Margem estática alta: {100 * sm:.1f} % "
                                              f"(máximo {100 * sm_max:.0f} %). O profundor pode não "
                                              "ter força para rodar na decolagem.", "Atrase um pouco o CG."))
        if attr == "control_sizing_tab" and perf.control_sizing.pitch_roll == "elevon" \
                and aircraft.horizontal_tail is not None:
            out.append(Issue(ERROR, "O elevon é para asa voadora, e esta aeronave tem empenagem horizontal.",
                             "Escolha Automático em Arfagem e rolamento, ou tire a empenagem na Geometria."))
        gx = gear_position(aircraft, config)
        if math.isfinite(gx) and mac > 0:
            if gx <= cg:
                out.append(Issue(ERROR, f"O trem principal (x = {gx:.3f} m) está à frente do CG "
                                        f"(x = {cg:.3f} m): parada, a aeronave senta na cauda.",
                                 "Leve o trem para trás do CG."))
            elif (gx - cg) / mac > 0.30:
                out.append(Issue(WARNING, f"O trem principal está {100 * (gx - cg) / mac:.0f} % da corda atrás do "
                                          "CG: a rotação na decolagem tende a ser difícil.",
                                 "Algo entre 5 % e 20 % da corda é o usual."))
        if attr in STALL_PAGES and perf.analysis3d.alpha_max < 14.0:
            out.append(Issue(WARNING, f"A faixa de α da aeronave vai só até {perf.analysis3d.alpha_max:g}°: o estol "
                                      "pode não aparecer e o CLmax sai subestimado.", "Use α máximo de 16° a 20°."))
        if attr in RUNWAY_PAGES and perf.mission.usable_runway_m <= 0:
            out.append(Issue(ERROR, "A pista útil é zero.", "Informe a pista na Missão."))

    if attr == "pareto_tab":
        cfg = perf.configuration_optimizer
        try:
            from aircraft.optimize import build_variables

            nvar = max(1, len(build_variables(aircraft, cfg))) if plane_ok else 6
        except Exception:  # noqa: BLE001
            nvar = 6
        evals = int(cfg.max_iterations) * int(cfg.population) * nvar
        per = 2.5 * (2 if perf.aircraft.ground_effect else 1) / max(1, int(getattr(cfg, "workers", 0) or 0) or _workers(config))
        if getattr(cfg, "surrogate", True) and cfg.algorithm == "nsga2":
            per *= 0.8  # medido: cerca de 20 % dos candidatos descartados
        minutes = evals * per / 60.0
        if minutes > 30:
            out.append(Issue(WARNING, f"A busca deve fazer ≈ {evals} avaliações (≈ {minutes / 60:.1f} h, estimativa grosseira).",
                             "Reduza gerações ou população, ou use o preset Rápido para testar."))

    prop = perf.propulsion
    for name in ("apc_file", "blade_file"):
        p = str(getattr(prop, name, "") or "")
        if p and not Path(p).is_file():
            out.append(Issue(ERROR, f"O arquivo da hélice não existe: {p}.", "Escolha o arquivo na Propulsão."))
    return out


def _workers(config: Any) -> int:
    try:
        return int(config.runtime.resolved_workers())
    except Exception:  # noqa: BLE001
        return 1


def summary(issues: List[Issue]) -> str:
    n_err = sum(1 for i in issues if i.level == ERROR)
    n_warn = len(issues) - n_err
    parts = []
    if n_err:
        parts.append(f"{n_err} erro" + ("s" if n_err > 1 else ""))
    if n_warn:
        parts.append(f"{n_warn} aviso" + ("s" if n_warn > 1 else ""))
    return " · ".join(parts)

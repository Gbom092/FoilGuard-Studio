"""Linhas de resumo e figuras dos resultados, comuns às duas interfaces.

Funções puras (sem tkinter nem Qt): recebem o resultado de uma análise e
devolvem ``[(grandeza, valor)]`` ou os arquivos de figura a mostrar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List

def aircraft_plots(*stems: str) -> Callable[[Any], List[Path]]:
    """Figuras da análise completa (``outputs['plots']``) com estes nomes de arquivo."""

    def pick(result: Any) -> List[Path]:
        plots = [Path(p) for p in ((getattr(result, "outputs", {}) or {}).get("plots") or [])]
        return [p for s in stems for p in plots if p.stem == s]

    return pick


def structure_rows(result) -> List[tuple]:
    st = getattr(result, "structure", None)
    if st is None:
        return []
    spar = st.spar
    rows = [("Longarina", spar.section.label), ("Flecha na ponta [mm]", f"{spar.tip_deflection * 1000:.1f}"),
            ("Massa vazia estimada [kg]", f"{st.empty_mass_kg:.3f}")]
    rows += [("atenção", w) for w in st.warnings]
    return rows


def takeoff_rows(result) -> List[tuple]:
    pl = getattr(result, "payload", None)
    rows = []
    if pl is not None:
        rows += [("Carga útil [kg]", f"{pl.payload_kg:.3f}"), ("Critério limitante", str(pl.limiting))]
    cw = getattr(result, "crosswind", None)
    if cw is not None:
        rows.append(("Derrapagem por vento de través [°]", f"{cw.beta_deg:.1f}"))
        rows += [("atenção", w) for w in cw.warnings()]
    return rows


def static_rows(result) -> List[tuple]:
    """Estabilidade estática da última análise completa."""
    polar = getattr(result, "polar", None)
    if polar is None:
        return []
    rows = [("Margem estática [% CMA]", f"{100 * polar.static_margin:.1f}"),
            ("Ponto neutro x [m]", f"{polar.neutral_point:.4f}"),
            ("α de equilíbrio [°]", f"{polar.trim_alpha:.2f}"),
            ("CL de equilíbrio", f"{polar.trim_cl:.3f}")]
    pts = [p for p in polar.points if not p.stalled]
    if len(pts) >= 2:
        import numpy as np

        cma = float(np.polyfit([p.alpha for p in pts], [p.cm_neutral if p.cm_neutral == p.cm_neutral else p.cm
                                                         for p in pts], 1)[0])
        rows.append(("Cmα [/°] (comando fixo)", f"{cma:+.4f}"))
    lat = getattr(result, "lateral", None)
    if lat is not None:
        rows += [("Cnβ [/rad] (positivo = estável)", f"{lat.cn_beta:+.4f}"),
                 ("Clβ [/rad] (negativo = estável)", f"{lat.cl_beta:+.4f}"),
                 ("Cyβ [/rad]", f"{lat.cy_beta:+.4f}")]
        rows += [("atenção", w) for w in lat.warnings()]
    return rows


def vn_rows(result) -> List[tuple]:
    """Diagrama V-n da última análise de voo."""
    perf = getattr(result, "performance", None)
    vn = getattr(perf, "vn", None)
    if vn is None:
        return []
    rows = [(r["ponto"], f"V {r['V_ms']:.1f} m/s · n {r['n']:+.2f}") for r in vn.corner_rows()]
    rows += [("n de projeto positivo", f"{vn.n_design_pos:.2f}"), ("n de projeto negativo", f"{vn.n_design_neg:.2f}")]
    return rows


FIGURE_GROUPS = {
    "desempenho": ("desempenho_empuxo_potencia", "desempenho_subida_teto_curva", "diagrama_vn"),
    "vn": ("diagrama_vn",),
    "peso": ("peso_balanceamento",),
    "dinamica": ("dinamica_modos",),
    "controle": ("controle_rotacao_trimagem",),
}


def flight_figures(result, group: str) -> List[Path]:
    folder = getattr(result, "figure_dir", None)
    if folder is None:
        return []
    return [Path(folder) / f"{n}.png" for n in FIGURE_GROUPS[group] if (Path(folder) / f"{n}.png").is_file()]


def wb_rows(result) -> List[tuple]:
    wb = getattr(result, "weight_balance", None)
    if wb is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in wb.summary().items()]
    rows += [(f"  {c.name}", f"{c.mass_kg:.2f} kg, CG {c.cg_x:.4f} m, ME {100 * c.static_margin:.1f} %")
             for c in wb.cases]
    return rows + [("atenção", w) for w in wb.warnings]


def dyn_rows(result) -> List[tuple]:
    d = getattr(result, "dynamics", None)
    if d is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in d.summary().items()]
    rows += [(f"  {m.name}: {m.criterion}", m.to_row()["atende"]) for m in d.modes if m.criterion]
    rows += [(k, f"{v:+.4f}") for k, v in list(d.longitudinal.items()) + list(d.lateral.items())]
    return rows + [("atenção", w) for w in d.warnings]


def ctrl_rows(result) -> List[tuple]:
    c = getattr(result, "control", None)
    if c is None:
        return []
    rows = [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in c.summary().items()]
    return rows + [("atenção", w) for w in c.warnings]


def crosswind_rows(result) -> List[tuple]:
    rows = []
    lat = getattr(result, "lateral", None)
    if lat is not None:
        rows += [("Cnβ [/rad] (positivo = estável)", f"{lat.cn_beta:+.4f}"),
                 ("Clβ [/rad] (negativo = estável)", f"{lat.cl_beta:+.4f}"),
                 ("Cyβ [/rad]", f"{lat.cy_beta:+.4f}")]
        rows += [("atenção", w) for w in lat.warnings()]
    cw = getattr(result, "crosswind", None)
    if cw is not None:
        rows.append(("Derrapagem por vento de través [°]", f"{cw.beta_deg:.1f}"))
        rows += [("atenção", w) for w in cw.warnings()]
    return rows

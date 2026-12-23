"""Relatório completo de uma polar do OpenFOAM (HTML autocontido + PDF).

Reúne tudo o que garante a qualidade do resultado de CFD:

1. configuração do caso (física, condições de contorno, esquemas, solvers,
   relaxação, critérios de parada);
2. domínio e malha (parâmetros, nº de elementos, figuras gerais e de zonas
   críticas, métricas de qualidade com limites, ``checkMesh``);
3. y⁺ (altura da 1ª célula calculada e y⁺ obtido em cada ângulo);
4. turbulência no escoamento livre (Tu na entrada, esperada e medida no
   bordo de ataque);
5. convergência (resíduos escalados, monitores CL/CD/CM e sua estabilidade,
   Courant no URANS);
6. resultados (polar, Cp, Cf, transição e bolhas, comparação com o XFOIL);
7. independência de malha (GCI), se o estudo tiver sido rodado;
8. campos e limitações.

Entrada: a pasta exportada da polar (``outputs/openfoam/<perfil>_Re<Re>``).
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure

from flow import cfd_post as post
from flow.openfoam import (CaseSettings, GOOD_STATUS, effective_status, MeshSettings, decay_compensated_inlet,
                           first_cell_height, freestream_decay, latest_time_dir, mesh_quality,
                           read_json)
from plots.style import PALETTE

C = PALETTE  # Okabe-Ito
_FIELD_COLORS = {"p": C[0], "Ux": C[1], "Uy": C[2], "k": C[3], "omega": C[4],
                 "ReThetat": C[5], "gammaInt": C[7]}
_REFS = [
    "Celik, I. B. et al. (2008). Procedure for estimation and reporting of uncertainty due to "
    "discretization in CFD applications. J. Fluids Eng. 130(7), 078001.",
    "Roache, P. J. (1998). Verification and Validation in Computational Science and Engineering. Hermosa.",
    "Langtry, R. B.; Menter, F. R. (2009). Correlation-based transition modeling for unstructured "
    "parallelized CFD codes. AIAA J. 47(12), 2894–2906.",
    "Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering "
    "applications. AIAA J. 32(8), 1598–1605.",
    "Spalart, P. R.; Rumsey, C. L. (2007). Effective inflow conditions for turbulence models in "
    "aerodynamic calculations. AIAA J. 45(10), 2544–2553.",
    "Mack, L. M. (1977). Transition and laminar instability. JPL Publication 77-15.",
    "Drela, M. (1989). XFOIL: An analysis and design system for low Reynolds number airfoils. "
    "Low Reynolds Number Aerodynamics, Springer.",
]


def mack_ncrit(tu: float) -> float:
    """Ncrit do e^N equivalente à Tu (Mack, 1977), limitado a [1, 14]."""
    return float(min(max(-8.43 - 2.4 * math.log(max(tu, 1e-5)), 1.0), 14.0))


def _fig(w: float, h: float) -> Figure:
    fig = Figure(figsize=(w, h), dpi=130, layout="constrained")
    return fig


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    return path


def _fmt(v: Any, nd: int = 4) -> Any:
    """Número como texto com ``nd`` algarismos significativos (tabelas do relatório)."""
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            return "—"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.3e}"
        if abs(v) >= 10 ** nd:
            return f"{v:.0f}"
        return f"{v:.{nd}g}"
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


# --------------------------------------------------------------------------- #
# Leitura da polar exportada
# --------------------------------------------------------------------------- #


def load_polar_dir(polar_dir: Path) -> Dict[str, Any]:
    """Junta ajustes, malha e os casos de uma polar exportada."""
    polar_dir = Path(polar_dir)
    run = read_json(polar_dir / "run_info.json")
    mesh = read_json(polar_dir / "_malha" / "mesh_info.json")
    cases = []
    descent = []
    for d in sorted(polar_dir.glob("a*")):
        if not d.is_dir():
            continue
        try:
            alpha = float(d.name[1:].split("_")[0])
        except ValueError:
            continue
        info = read_json(d / "case_info.json")
        (descent if d.name.endswith("_d") else cases).append({"alpha": alpha, "dir": d, "info": info})
    cases.sort(key=lambda c: c["alpha"])
    descent.sort(key=lambda c: c["alpha"])
    gci_path = polar_dir.parent / (polar_dir.name + "_gci") / "gci.json"
    return {"dir": polar_dir, "run": run, "mesh": mesh, "cases": cases, "descent": descent,
            "gci": read_json(gci_path) if gci_path.is_file() else {}}


def case_results(case: Dict[str, Any], reynolds: float) -> Dict[str, Any]:
    """Distribuições, transição, y⁺, resíduos e monitores de um ângulo."""
    d = case["dir"]
    info = case["info"]
    out: Dict[str, Any] = {"alpha": case["alpha"], "info": info}
    urans = (d / "urans_wall_mean.npz").is_file() and info.get("status") == "URANS"
    try:
        if urans:
            z = dict(np.load(d / "urans_wall_mean.npz"))
            dist = post.wall_distribution(d, reynolds, arrays=z, gamma=z.get("gamma"))
        else:
            z = dict(np.load(d / "wall_mean.npz")) if (d / "wall_mean.npz").is_file() else post.mean_wall_arrays(d)
            if z is not None:
                dist = post.wall_distribution(d, reynolds, arrays=z, gamma=z.get("gamma"))
                out["n_avg"] = int(np.asarray(z["n"]))
            else:
                dist = post.wall_distribution(d, reynolds, time_dir=latest_time_dir(d))
        out["dist"] = dist
        out["trans"] = post.transition_and_bubbles(dist)
        out["yplus"] = post.yplus_summary(dist)
    except Exception as exc:  # noqa: BLE001 - ângulo sem campos
        out["error"] = str(exc)
    steady_log = d / ("log.simpleFoam.steady" if (d / "log.simpleFoam.steady").is_file() else "log.simpleFoam")
    out["residuals"] = post.residual_history(steady_log)
    out["monitors"] = post.read_monitors(d / "monitors.csv")
    if (d / "log.pimpleFoam").is_file():
        out["urans_residuals"] = post.residual_history(d / "log.pimpleFoam")
        out["courant"] = post.courant_history(d / "log.pimpleFoam")
        out["urans_monitors"] = post.read_monitors(d / "urans_monitors.csv")
    return out


# --------------------------------------------------------------------------- #
# XFOIL de referência
# --------------------------------------------------------------------------- #


def xfoil_reference(airfoil, alphas: Sequence[float], reynolds: float, tu: float,
                    xfoil_config=None, runtime=None,
                    message: Callable[[str], None] = lambda _m: None,
                    boundary_layer: bool = True) -> Dict[str, Any]:
    """Polar e camada limite do XFOIL nos mesmos ângulos (Ncrit pela Tu, Mack)."""
    from dataclasses import replace

    from core.config import AnalysisConfig, XfoilConfig
    from xfoil.runner import AnalysisRequest, XfoilRunner

    ncrit = mack_ncrit(tu)
    cfg = replace(xfoil_config or XfoilConfig(), reynolds=float(reynolds), ncrit=ncrit,
                  xtr_top=1.0, xtr_bottom=1.0)
    out: Dict[str, Any] = {"ncrit": ncrit, "polar": None, "bl": {}}
    try:
        runner = XfoilRunner(cfg, runtime)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"XFOIL indisponível ({exc})"
        message(out["error"])
        return out
    a = sorted(float(v) for v in alphas)
    step = min(np.diff(a)) if len(a) > 1 else 1.0
    try:
        an = AnalysisConfig(alpha_min=min(a[0], 0.0), alpha_max=a[-1] + 0.01, alpha_step=min(step, 0.5),
                            alpha_ref_min=a[0], alpha_ref_max=a[-1])
        polar = runner.run(AnalysisRequest(airfoil=airfoil, xfoil=cfg, analysis=an))
        if polar.status != "failed":
            out["polar"] = polar
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"polar do XFOIL falhou ({exc})"
    for al in (a if boundary_layer else []):
        try:
            bl = runner.boundary_layer(airfoil, cfg, al)
        except Exception:  # noqa: BLE001
            bl = None
        if bl is not None:
            out["bl"][al] = bl
    return out


def xfoil_at(ref: Dict[str, Any], alpha: float) -> Dict[str, float]:
    """CL, CD, CM e transição (Top_Xtr, Bot_Xtr) do XFOIL no ângulo mais perto."""
    return _xfoil_at(ref, alpha)


def _xfoil_at(ref: Dict[str, Any], alpha: float) -> Dict[str, float]:
    pol = ref.get("polar")
    if pol is None:
        return {}
    al = np.asarray(pol.alpha)
    k = int(np.argmin(np.abs(al - alpha)))
    if abs(al[k] - alpha) > 0.26:
        return {}
    d = pol.data
    get = lambda key: float(np.asarray(d[key])[k]) if key in d else float("nan")  # noqa: E731
    return {"cl": get("CL"), "cd": get("CD"), "cm": get("CM"),
            "xtr_top": get("Top_Xtr"), "xtr_bot": get("Bot_Xtr")}


def _xfoil_sides(bl: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """DUMP do XFOIL dividido em extradorso e intradorso (BA → BF)."""
    x, y, s = bl["x"], bl["y"], bl["s"]
    i_le = int(np.argmin(x))
    up = {k: v[: i_le + 1][::-1] for k, v in bl.items()}
    lo = {k: v[i_le:] for k, v in bl.items()}
    for side in (up, lo):
        side["cp"] = 1.0 - side["ue"] ** 2
    return up, lo


# --------------------------------------------------------------------------- #
# Figuras da malha
# --------------------------------------------------------------------------- #


def _grid_lines(nodes: np.ndarray, stride_i: int = 1, stride_j: int = 1) -> List[np.ndarray]:
    segs = [nodes[i, :, :] for i in range(0, nodes.shape[0], stride_i)]
    segs += [nodes[:, j, :] for j in range(0, nodes.shape[1], stride_j)]
    return segs


def mesh_figures(mesh_dir: Path, out: Path, ms: Dict[str, Any]) -> List[Tuple[Path, str]]:
    """Malha inteira e zonas críticas, mapas e histogramas de qualidade."""
    geo = np.load(Path(mesh_dir) / "constant" / "wall_geometry.npz")
    nodes = geo["nodes"]
    n_lw, i_te_up = int(geo["n_lw"]), int(geo["i_te_up"])
    wall = nodes[n_lw:i_te_up + 1, 0]
    figs: List[Tuple[Path, str]] = []
    lw = 0.25
    R = float(ms.get("radius", 30.0))

    fig = _fig(11, 5.0)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.add_collection(LineCollection(_grid_lines(nodes, 2, 2), colors="#333333", linewidths=0.15,
                                      rasterized=True))
    ax1.set_xlim(1 - R * 1.05, 1 + R * 1.05)
    ax1.set_ylim(-R * 1.05, R * 1.05)
    ax1.set_title(f"Domínio inteiro (raio {R:g} c; 1 a cada 2 linhas)")
    ax2.add_collection(LineCollection(_grid_lines(nodes), colors="#333333", linewidths=lw, rasterized=True))
    ax2.fill(wall[:, 0], wall[:, 1], color=C[0], zorder=3)
    ax2.set_xlim(-0.4, 2.0)
    ax2.set_ylim(-0.7, 0.7)
    ax2.set_title("Campo próximo")
    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.set_xlabel("x/c")
        ax.grid(False)
    ax1.set_ylabel("y/c")
    figs.append((_save(fig, out / "malha_geral.png"),
                 "Malha em C: domínio inteiro e campo próximo do perfil."))

    x0, x1 = float(ms.get("refine_x0", 0.05)), float(ms.get("refine_x1", 0.8))
    up = wall[wall[:, 0].argsort()]
    i_mid = n_lw + int(np.argmin(np.abs(nodes[n_lw:i_te_up, 0, 0] - 0.5 * (x0 + x1))
                                 + (nodes[n_lw:i_te_up, 0, 1] < 0) * 9))
    xm, ym = nodes[i_mid, 0]
    zooms = [
        ("Bordo de ataque", (-0.02, 0.05, -0.035, 0.035)),
        ("Bordo de fuga", (0.96, 1.04, -0.03, 0.03)),
        (f"Região de transição/bolha (x/c = {xm:.2f}, extradorso)", (xm - 0.02, xm + 0.02, ym - 0.004, ym + 0.012)),
        ("Camada limite junto à parede (escala vertical ampliada)", (xm - 0.012, xm + 0.012, ym - 0.0004, ym + 0.004)),
        ("Esteira próxima", (0.9, 1.9, -0.25, 0.25)),
        ("Esteira distante", (1.0, 1.0 + 0.5 * R, -0.25 * R, 0.25 * R)),
    ]
    fig = _fig(11, 9.0)
    axes = fig.subplots(3, 2).ravel()
    for ax, (title, (a, b, c, d)) in zip(axes, zooms):
        sel = np.any((nodes[..., 0] > a - (b - a)) & (nodes[..., 0] < b + (b - a))
                     & (nodes[..., 1] > c - (d - c)) & (nodes[..., 1] < d + (d - c)), axis=1)
        ii = np.where(sel)[0]
        if len(ii):
            lo_i, hi_i = max(ii.min() - 2, 0), min(ii.max() + 3, nodes.shape[0])
            # O corte da esteira tem os dois lados: usa os índices selecionados
            # mais vizinhos, sem juntar faixas distantes numa linha só.
            runs = np.split(ii, np.where(np.diff(ii) > 1)[0] + 1)
            subs = [nodes[max(r[0] - 2, 0):min(r[-1] + 3, nodes.shape[0])] for r in runs]
        else:
            subs = [nodes]
        segs = [seg for sub in subs for seg in _grid_lines(sub)]
        ax.add_collection(LineCollection(segs, colors="#333333", linewidths=0.35, rasterized=True))
        ax.fill(wall[:, 0], wall[:, 1], color=C[0], zorder=3, alpha=0.85)
        ax.set_xlim(a, b)
        ax.set_ylim(c, d)
        ax.set_aspect("auto" if "ampliada" in title or (b - a) / (d - c) >= 6 else "equal")
        ax.set_title(title, fontsize=9)
        ax.grid(False)
        ax.tick_params(labelsize=7)
    figs.append((_save(fig, out / "malha_zonas.png"),
                 "Zonas críticas: bordo de ataque, bordo de fuga, região de transição e bolha "
                 "laminar (refinada), células junto à parede, esteira próxima e distante."))

    q = mesh_quality(nodes)
    lim = {"non_ortho": ms.get("max_non_orthogonality", 70.0), "skewness": ms.get("max_skewness", 0.85),
           "aspect": ms.get("max_aspect_ratio", 5e4), "growth": ms.get("max_growth", 1.3)}
    names = {"non_ortho": "Não ortogonalidade [°]", "skewness": "Assimetria equiangular",
             "aspect": "Razão de aspecto", "growth": "Razão de crescimento"}
    fig = _fig(11, 6.0)
    axes = fig.subplots(2, 2).ravel()
    for ax, (key, col) in zip(axes, zip(names, (C[0], C[1], C[2], C[3]))):
        v = q[key].ravel()
        v = v[np.isfinite(v)]
        logx = key == "aspect"
        bins = np.logspace(0, math.log10(max(v.max(), 10)), 50) if logx else 50
        ax.hist(v, bins=bins, color=col, alpha=0.85)
        ax.axvline(lim[key], color="#000000", ls="--", lw=1.2, label=f"limite {lim[key]:g}")
        ax.axvline(v.max(), color=C[4], lw=1.2, label=f"máx. {v.max():.3g}")
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(names[key], fontsize=10)
        ax.set_ylabel("células")
        ax.legend(fontsize=8)
    figs.append((_save(fig, out / "malha_qualidade_hist.png"),
                 "Distribuição das métricas de qualidade por célula, com o limite escolhido."))

    fig = _fig(11, 3.3)
    axes = fig.subplots(1, 2)
    quads = np.stack([nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]], axis=2)
    quads = np.transpose(quads, (1, 0, 2, 3)).reshape(-1, 4, 2)
    cen = quads.mean(axis=1)
    near = (cen[:, 0] > -0.6) & (cen[:, 0] < 2.2) & (np.abs(cen[:, 1]) < 0.9)
    for ax, key, cmap in ((axes[0], "non_ortho", "cividis"), (axes[1], "growth", "viridis")):
        vals = q[key].ravel()[near]
        pc = PolyCollection(quads[near], array=vals, cmap=cmap, edgecolors="face", linewidths=0.3,
                            rasterized=True)
        ax.add_collection(pc)
        ax.fill(wall[:, 0], wall[:, 1], color="#888888", zorder=3)
        ax.set_xlim(-0.5, 2.0)
        ax.set_ylim(-0.6, 0.6)
        ax.set_aspect("equal")
        ax.set_title(names[key], fontsize=10)
        ax.grid(False)
        fig.colorbar(pc, ax=ax, shrink=0.8)
    figs.append((_save(fig, out / "malha_qualidade_mapa.png"),
                 "Mapas de não ortogonalidade e de razão de crescimento no campo próximo."))

    # Distribuição de pontos na superfície (refino da transição).
    fig = _fig(11, 3.0)
    ax = fig.subplots()
    xs = nodes[n_lw:i_te_up + 1, 0, 0]
    upper = nodes[n_lw:i_te_up + 1, 0, 1] >= 0
    for m, lab, col in ((upper, "extradorso", C[0]), (~upper, "intradorso", C[1])):
        xx = np.sort(xs[m])
        ax.plot(0.5 * (xx[1:] + xx[:-1]), np.diff(xx), color=col, label=lab, marker=".", ms=3)
    ax.axvspan(x0, x1, color=C[2], alpha=0.15, label=f"faixa refinada {x0:g}–{x1:g} c")
    ax.set_yscale("log")
    ax.set_xlabel("x/c")
    ax.set_ylabel("Δx/c")
    ax.legend(fontsize=8)
    ax.set_title("Espaçamento das células na superfície")
    figs.append((_save(fig, out / "malha_superficie.png"),
                 "Espaçamento ao longo da corda; a faixa refinada concentra pontos onde a "
                 "transição e a bolha laminar costumam ocorrer."))
    return figs


# --------------------------------------------------------------------------- #
# Figuras dos resultados
# --------------------------------------------------------------------------- #


def _grid(n: int, cols: int = 3) -> Tuple[int, int]:
    cols = min(cols, max(n, 1))
    return int(math.ceil(n / cols)), cols


def residual_figure(res: List[Dict[str, Any]], targets: Dict[str, float], out: Path,
                    key: str = "residuals", title: str = "Resíduos escalados (iniciais)",
                    xlabel: str = "iteração") -> Optional[Path]:
    items = [r for r in res if r.get(key)]
    if not items:
        return None
    nr, nc = _grid(len(items))
    fig = _fig(11, 2.6 * nr + 0.4)
    axes = np.atleast_1d(fig.subplots(nr, nc)).ravel()
    for ax, r in zip(axes, items):
        h = r[key]
        t = h["Time"]
        for f, v in h.items():
            if f == "Time":
                continue
            col = _FIELD_COLORS.get(f, C[6])
            ax.semilogy(t, v, color=col, lw=0.8, label=f)
            if f in targets and key == "residuals":
                ax.axhline(targets[f], color=col, lw=0.6, ls=":")
        ax.set_title(f"α = {r['alpha']:+.1f}°", fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(items):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 7), fontsize=8)
    fig.suptitle(title + ("; pontilhado = alvo do residualControl" if key == "residuals" else ""), fontsize=10)
    return _save(fig, out)


def monitor_figure(res: List[Dict[str, Any]], window: int, out: Path) -> Optional[Path]:
    items = [r for r in res if r.get("monitors")]
    if not items:
        return None
    nr, nc = _grid(len(items))
    fig = _fig(11, 2.6 * nr + 0.4)
    axes = np.atleast_1d(fig.subplots(nr, nc)).ravel()
    for ax, r in zip(axes, items):
        m = r["monitors"]
        it = m["iteracao"]
        ax.plot(it, m["CL"], color=C[0], lw=1.0, label="CL")
        ax2 = ax.twinx()
        ax2.plot(it, m["CD"], color=C[1], lw=1.0, label="CD")
        ax2.plot(it, m["CM"], color=C[2], lw=1.0, label="CM")
        if len(it) > 2:
            ax.axvspan(max(it[-1] - window, it[0]), it[-1], color=C[4], alpha=0.15)
        ax.set_title(f"α = {r['alpha']:+.1f}°", fontsize=9)
        ax.set_xlabel("iteração", fontsize=8)
        ax.set_ylabel("CL", color=C[0], fontsize=8)
        ax2.set_ylabel("CD, CM", fontsize=8)
        ax.tick_params(labelsize=7)
        ax2.tick_params(labelsize=7)
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
    for ax in axes[len(items):]:
        ax.set_visible(False)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=C[0], label="CL (eixo esquerdo)"),
               Line2D([], [], color=C[1], label="CD"), Line2D([], [], color=C[2], label="CM¼")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle("Monitores físicos por iteração gravada (faixa = janela da média)", fontsize=10)
    return _save(fig, out)


def _case_cl(info: Dict[str, Any]) -> float:
    src = info.get("urans") if info.get("status") == "URANS" else info.get("steady", {})
    try:
        return float((src or {}).get("cl", np.nan))
    except (TypeError, ValueError):
        return float("nan")


def hysteresis_rows(data: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tabela dos dois ramos nos ângulos do ramo de descida."""
    up = {round(r["alpha"], 4): r for r in rows}
    out = []
    for c in data.get("descent", []):
        a = round(c["alpha"], 4)
        cl_d = _case_cl(c["info"])
        cl_u = float(up[a]["cl"]) if a in up else float("nan")
        out.append({"α [°]": c["alpha"], "CL subida": _fmt(cl_u), "CL descida": _fmt(cl_d),
                    "ΔCL": _fmt(cl_d - cl_u), "status descida": c["info"].get("status", "—")})
    return out


def hysteresis_figure(rows: List[Dict[str, Any]], descent: List[Dict[str, Any]], out: Path) -> Optional[Path]:
    if not descent:
        return None
    fig = _fig(6.5, 3.8)
    ax = fig.add_subplot(111)
    a = np.array([r["alpha"] for r in rows])
    cl = np.array([r["cl"] for r in rows])
    ok = np.array([r["ok"] for r in rows])
    ax.plot(a[ok], cl[ok], color=C[0], marker="o", ms=4, label="subida")
    ad = np.array([c["alpha"] for c in descent])
    cd = np.array([_case_cl(c["info"]) for c in descent])
    m = np.isfinite(cd)
    ax.plot(ad[m], cd[m], color=C[1], marker="v", ms=5, ls="--", label="descida")
    ax.set_xlabel("α [°]")
    ax.set_ylabel("CL")
    ax.legend()
    return _save(fig, out)


def polar_figure(rows: List[Dict[str, Any]], xf: Dict[str, Any], out: Path) -> Path:
    fig = _fig(11, 3.6)
    a1, a2, a3 = fig.subplots(1, 3)
    a = np.array([r["alpha"] for r in rows])
    cl = np.array([r["cl"] for r in rows])
    cd = np.array([r["cd"] for r in rows])
    cm = np.array([r["cm"] for r in rows])
    std = np.array([r.get("cl_std", 0.0) for r in rows])
    ok = np.array([r["ok"] for r in rows])
    ur = np.array([r.get("urans", False) for r in rows])
    pol = xf.get("polar") if xf else None
    if pol is not None:
        a1.plot(pol.alpha, pol.cl, color=C[1], lw=1.4, label=f"XFOIL (Ncrit {xf['ncrit']:.1f})")
        a2.plot(pol.cd, pol.cl, color=C[1], lw=1.4)
        a3.plot(pol.alpha, pol.cm, color=C[1], lw=1.4)
    a1.errorbar(a[ok], cl[ok], yerr=std[ok], color=C[0], marker="o", ms=4, capsize=2, label="RANS")
    a2.plot(cd[ok], cl[ok], color=C[0], marker="o", ms=4)
    a3.plot(a[ok], cm[ok], color=C[0], marker="o", ms=4)
    if np.any(ur):
        a1.plot(a[ur], cl[ur], ls="none", marker="s", mfc="none", mec=C[3], ms=9, label="URANS")
    if np.any(~ok):
        a1.plot(a[~ok], cl[~ok], ls="none", marker="x", color=C[3], ms=7, label="não convergido")
    a1.set_xlabel("α [°]")
    a1.set_ylabel("CL")
    a2.set_xlabel("CD")
    a2.set_ylabel("CL")
    a3.set_xlabel("α [°]")
    a3.set_ylabel("CM¼")
    a1.legend(fontsize=8)
    fig.suptitle("Polar RANS γ-Reθ × XFOIL (barras: desvio padrão na janela da média)", fontsize=10)
    return _save(fig, out)


def distributions_figure(res: List[Dict[str, Any]], xf: Dict[str, Any], key: str, out: Path) -> Optional[Path]:
    items = [r for r in res if "dist" in r]
    if not items:
        return None
    nr, nc = _grid(len(items))
    fig = _fig(11, 2.8 * nr + 0.5)
    axes = np.atleast_1d(fig.subplots(nr, nc)).ravel()
    for ax, r in zip(axes, items):
        d = r["dist"]
        for up, col, lab in ((True, C[0], "RANS extradorso"), (False, C[2], "RANS intradorso")):
            s = post._side(d, up)
            ax.plot(s["x"], s[key], color=col, lw=1.1, label=lab)
        bl = (xf or {}).get("bl", {}).get(r["alpha"])
        if bl is not None:
            xu, xl = _xfoil_sides(bl)
            for side, col, lab in ((xu, C[1], "XFOIL extradorso"), (xl, C[4], "XFOIL intradorso")):
                ax.plot(side["x"], side[key], color=col, lw=1.0, ls="--", label=lab)
        if key == "cp":
            ax.invert_yaxis()
            ax.set_ylabel("Cp", fontsize=8)
        else:
            ax.axhline(0, color="#000000", lw=0.6)
            ax.set_ylabel("Cf", fontsize=8)
            lo, hi = np.nanpercentile(d["cf"], [1, 99])
            ax.set_ylim(min(lo, -0.002) * 1.3, hi * 1.3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(f"α = {r['alpha']:+.1f}°", fontsize=9)
        ax.set_xlabel("x/c", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(items):]:
        ax.set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(("Coeficiente de pressão" if key == "cp" else
                  "Coeficiente de atrito (negativo = recirculação)") + " na superfície", fontsize=10)
    return _save(fig, out)


def yplus_figure(res: List[Dict[str, Any]], out: Path) -> Optional[Path]:
    items = [r for r in res if "dist" in r]
    if not items:
        return None
    fig = _fig(11, 3.4)
    ax1, ax2 = fig.subplots(1, 2)
    cols = [C[i % len(C)] for i in (0, 1, 2, 3, 4, 5, 7)]
    for k, r in enumerate(items):
        col = cols[k % len(cols)]
        for ax, up in ((ax1, True), (ax2, False)):
            s = post._side(r["dist"], up)
            ax.plot(s["x"], s["yplus"], color=col, lw=1.0, label=f"α {r['alpha']:+.0f}°")
    for ax, t in ((ax1, "Extradorso"), (ax2, "Intradorso")):
        ax.axhline(1.0, color="#000000", ls="--", lw=1.0)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("x/c")
        ax.set_ylabel("y⁺ (centro da 1ª célula)")
    ax1.legend(fontsize=7, ncol=2)
    return _save(fig, out)


def turbulence_figure(run: Dict[str, Any], measured: List[Tuple[float, Dict[str, np.ndarray]]],
                      out: Path) -> Path:
    t = run.get("turbulence", {})
    dist = float(t.get("distance", 29.0))
    s = np.linspace(0.0, dist, 200)
    fig = _fig(8, 3.4)
    ax = fig.subplots()
    tu_expected = freestream_decay(t.get("k_in", 0.0), t.get("omega_in", 1.0), s) * 100
    ax.plot(dist - s, tu_expected, color=C[0], lw=1.6, label="decaimento teórico (k-ω SST)")
    cols = [C[1], C[2], C[3], C[4], C[5]]
    for k, (alpha, m) in enumerate(measured[:5]):
        ax.plot(m["distance"], m["tu"] * 100, ls="none", marker="o", ms=3.5, color=cols[k],
                label=f"medido na linha de estagnação, α {alpha:+.0f}°")
    ax.axhline(t.get("tu_le", 0.0) * 100, color="#000000", ls="--", lw=1.0, label="alvo no bordo de ataque")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("distância até o bordo de ataque [c]")
    ax.set_ylabel("Tu [%]")
    ax.legend(fontsize=8)
    ax.set_title("Turbulência do escoamento livre, da entrada ao perfil", fontsize=10)
    return _save(fig, out)


def transition_figure(rows: List[Dict[str, Any]], out: Path) -> Optional[Path]:
    if not rows:
        return None
    fig = _fig(11, 3.4)
    ax1, ax2 = fig.subplots(1, 2)
    a = np.array([r["alpha"] for r in rows])
    for ax, side, col_r, col_x, key in ((ax1, "extradorso", C[0], C[1], "xtr_top"),
                                        (ax2, "intradorso", C[2], C[4], "xtr_bot")):
        ax.plot(a, [r[f"xtr_{side}"] for r in rows], color=col_r, marker="o", ms=4, label="RANS (Cf mín.)")
        ax.plot(a, [r[f"xg_{side}"] for r in rows], color=col_r, marker="o", ms=5, mfc="none", ls=":",
                label="RANS (γ > 0,5)")
        ax.plot(a, [r.get(f"xfoil_{key}", np.nan) for r in rows], color=col_x, marker="s", ms=4,
                ls="--", label="XFOIL e^N")
        for r in rows:
            for xs, xr in r.get(f"bubbles_{side}", []):
                ax.plot([r["alpha"], r["alpha"]], [xs, xr if math.isfinite(xr) else 1.0],
                        color=C[3], lw=5, alpha=0.6, solid_capstyle="butt")
        ax.plot([], [], color=C[3], lw=5, alpha=0.6, label="bolha (Cf < 0)")
        ax.set_title(side.capitalize(), fontsize=10)
        ax.set_xlabel("α [°]")
        ax.set_ylabel("x/c")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8)
    fig.suptitle("Transição e bolhas de separação laminar × XFOIL", fontsize=10)
    return _save(fig, out)


def urans_figure(res: List[Dict[str, Any]], out: Path) -> Optional[Path]:
    items = [r for r in res if r.get("urans_monitors")]
    if not items:
        return None
    fig = _fig(11, 2.8 * len(items) + 0.4)
    axes = np.atleast_2d(fig.subplots(len(items), 2))
    for (a1, a2), r in zip(axes, items):
        m = r["urans_monitors"]
        t = m["tempo"]
        u = r["info"].get("urans", {})
        a1.plot(t, m["CL"], color=C[0], lw=0.9, label="CL")
        a1.axvspan(u.get("t_avg_start", t[len(t) // 2]), t[-1], color=C[4], alpha=0.15)
        a1.axhline(u.get("cl", np.nan), color=C[0], ls="--", lw=0.8)
        a1b = a1.twinx()
        a1b.plot(t, m["CD"], color=C[1], lw=0.9, label="CD")
        a1b.grid(False)
        a1.set_title(f"α = {r['alpha']:+.1f}°: CL e CD no tempo (faixa = média)", fontsize=9)
        a1.set_xlabel("t·U/c", fontsize=8)
        a1.set_ylabel("CL", color=C[0])
        a1b.set_ylabel("CD", color=C[1])
        co = r.get("courant") or {}
        if co:
            a2.plot(co["max"], color=C[3], lw=0.7, label="Courant máx.")
            a2.plot(co["mean"], color=C[2], lw=0.7, label="Courant médio")
            a2.set_yscale("log")
            a2.legend(fontsize=7)
        a2.set_title("Número de Courant por passo", fontsize=9)
        a2.set_xlabel("passo de tempo", fontsize=8)
    return _save(fig, out)


def gci_figure(gci: Dict[str, Any], out: Path) -> Optional[Path]:
    if not gci:
        return None
    h = np.asarray(gci["h"])
    fig = _fig(11, 3.2)
    axes = fig.subplots(1, 3)
    labels = {"cl": "CL", "cd": "CD", "cm": "CM"}
    for ax, (q, col) in zip(axes, (("cl", C[0]), ("cd", C[1]), ("cm", C[2]))):
        g = gci["gci"][q]
        phi = [g["phi1"], g["phi2"], g["phi3"]]
        ax.plot(h / h[0], phi, color=col, marker="o", label="malhas (fina, média, grossa)")
        if math.isfinite(g.get("phi_ext", np.nan)):
            ax.plot([0], [g["phi_ext"]], marker="*", ms=12, color=C[3], ls="none", label="Richardson (h → 0)")
            hh = np.linspace(0, h[-1] / h[0], 50)
            p = g["p"]
            ax.plot(hh, g["phi_ext"] + (phi[0] - g["phi_ext"]) * hh ** p, color=C[3], lw=0.8, ls=":")
            band = abs(g["gci21"] * phi[0])
            ax.errorbar([1.0], [phi[0]], yerr=[band], color="#000000", capsize=4, lw=1.2,
                        label=f"GCI fino {100 * g['gci21']:.2f}%")
        ax.set_xlabel("h / h_fina")
        ax.set_ylabel(labels[q])
        ax.set_title(f"{labels[q]}: p = {g.get('p', float('nan')):.2f}, {g.get('convergence', '')}", fontsize=9)
        ax.legend(fontsize=7)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #


_TEX_SUBS = {"⁺": "$^+$", "α": "$\\alpha$", "Δ": "$\\Delta$", "σ": "$\\sigma$", "φ": "$\\phi$",
             "°": "$^\\circ$", "¼": "$_{1/4}$", "½": "$^{1/2}$", "γ": "$\\gamma$", "θ": "$\\theta$",
             "ν": "$\\nu$", "ω": "$\\omega$", "×": "$\\times$", "≈": "$\\approx$", "–": "--",
             "%": "\\%", "&": "\\&", "_": "\\_", "#": "\\#", "^": "\\^{}", "~": "\\~{}",
             "²": "$^2$", "³": "$^3$", "μ": "$\\mu$", "≤": "$\\leq$", "≥": "$\\geq$", "≲": "$\\leq$",
             "−": "-", "—": "--", "→": "$\\rightarrow$", "β": "$\\beta$", "ρ": "$\\rho$", "τ": "$\\tau$",
             "Γ": "$\\Gamma$", "∞": "$\\infty$", "·": "$\\cdot$", "±": "$\\pm$", "₁": "$_1$", "₂": "$_2$"}


def _tex(text: Any) -> str:
    t = str(text)
    out = []
    for ch in t:
        out.append(_TEX_SUBS.get(ch, ch))
    return "".join(out)


def write_latex_tables(tables, path: Path) -> Path:
    """Grava as tabelas principais em LaTeX (booktabs), prontas para o relatório técnico."""
    lines = ["% Tabelas geradas pelo FoilGuard Studio (relatório de CFD).",
             "% Requer \\usepackage{booktabs} e \\usepackage[utf8]{inputenc}.", ""]
    for caption, label, rows, cols in tables:
        if not rows:
            continue
        lines += ["\\begin{table}[htbp]", "\\centering", "\\small",
                  f"\\caption{{{_tex(caption)}}}", f"\\label{{{label}}}",
                  "\\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}", "\\toprule",
                  " & ".join(_tex(c) for c in cols) + " \\\\", "\\midrule"]
        for r in rows:
            vals = [r.get(c, "") for c in cols]
            lines.append(" & ".join(_tex(_fmt(v) if isinstance(v, float) else v) for v in vals) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def build_cfd_report(polar_dir: Path | str, out_dir: Optional[Path | str] = None, airfoil=None,
                     xfoil_config=None, runtime=None, chord_m: Optional[float] = None,
                     message: Callable[[str], None] = lambda _m: None) -> Dict[str, Optional[Path]]:
    """Monta o relatório da polar exportada em ``polar_dir``.

    Returns:
        ``{"html": caminho, "pdf": caminho ou None}``.
    """
    from iolayer.report import ReportBuilder

    data = load_polar_dir(Path(polar_dir))
    run, mesh = data["run"], data["mesh"]
    if not run:
        raise FileNotFoundError(f"{polar_dir}: sem run_info.json (rode a polar com esta versão)")
    cs = run.get("case", {})
    ms = run.get("mesh", {})
    re = float(cs.get("reynolds", 2e5))
    name = run.get("name", Path(polar_dir).name)
    out = Path(out_dir) if out_dir else Path(polar_dir) / "relatorio"
    figs = out / "figuras"
    figs.mkdir(parents=True, exist_ok=True)
    message("Relatório: lendo os casos…")
    res = [case_results(c, re) for c in data["cases"]]
    turb = run.get("turbulence", {})
    xf: Dict[str, Any] = {}
    if airfoil is None and run.get("coords"):
        try:
            from xfoil.geometry import Airfoil

            airfoil = Airfoil(str(name), np.column_stack([run["coords"]["x"], run["coords"]["y"]]))
        except Exception:  # noqa: BLE001
            airfoil = None
    if airfoil is not None:
        message("Relatório: rodando o XFOIL nos mesmos ângulos para comparação…")
        xf = xfoil_reference(airfoil, [c["alpha"] for c in data["cases"]], re,
                             float(turb.get("tu_le", cs.get("turbulence_intensity", 0.001))),
                             xfoil_config, runtime, message)

    tex: List[Tuple[str, str, List[Dict[str, Any]], List[str]]] = []
    rb = ReportBuilder(f"Relatório de CFD: {name}",
                       f"OpenFOAM {cs.get('model', 'kOmegaSSTLM')} · Re = {re:,.0f} · "
                       f"{len(res)} ângulos".replace(",", "."),
                       footer="Relatório gerado pelo FoilGuard Studio a partir dos arquivos do "
                              "OpenFOAM (simpleFoam/pimpleFoam). Escoamento 2D incompressível; "
                              "a comparação com o XFOIL usa Ncrit equivalente à Tu (Mack, 1977).")

    # --------------------------------------------------------------- resumo
    rows = []
    for r in res:
        info = r["info"]
        st = info.get("status", "falhou")
        src = info.get("urans") if st == "URANS" else info.get("steady", {})
        src = src or {}
        from flow.openfoam import _saved_drift

        st = effective_status(st, float(src.get("cl", np.nan)), float(src.get("cl_std", np.nan)),
                              _saved_drift(data["cases"][res.index(r)]["dir"], info))
        rows.append({"alpha": r["alpha"], "cl": src.get("cl", np.nan), "cd": src.get("cd", np.nan),
                     "cm": src.get("cm", np.nan), "cl_std": src.get("cl_std", np.nan),
                     "status": st, "ok": st in GOOD_STATUS, "urans": st == "URANS",
                     "scheme": info.get("scheme", "")})
    good = [r for r in rows if r["ok"] and math.isfinite(r["cl"])]
    ld = [r["cl"] / r["cd"] for r in good if r["cd"] > 0]
    info_m = mesh.get("info", {})
    q = mesh.get("quality", {})
    yps = [r["yplus"]["max"] for r in res if "yplus" in r]
    cards = {
        "células": int(mesh.get("stats", {}).get("cells", 0)),
        "1ª célula [c]": info_m.get("first_cell", np.nan),
        "y⁺ máx. obtido": max(yps) if yps else np.nan,
        "ângulos válidos": f"{len(good)}/{len(rows)}",
        "CLmáx": max((r["cl"] for r in good), default=np.nan),
        "(CL/CD)máx": max(ld) if ld else np.nan,
        "Tu no BA [%]": 100 * float(turb.get("tu_le", np.nan)),
    }
    g = data.get("gci", {})
    if g:
        cards["GCI CL (fina)"] = f"{100 * g['gci']['cl'].get('gci21', np.nan):.2f}%"
    rb.heading("Resumo")
    rb.cards({k: _fmt(v) for k, v in cards.items()})
    issues = list(mesh.get("issues", []))
    bad_y = [r for r in res if "yplus" in r and r["yplus"]["max"] > 1.0 * 2]
    if bad_y:
        issues.append("y⁺ máximo acima de 2 em " + ", ".join(f"{r['alpha']:+.0f}°" for r in bad_y)
                      + ": o modelo γ-Reθ pede y⁺ ≲ 1 em toda a superfície.")
    nc = [r for r in rows if not r["ok"]]
    if nc:
        issues.append("Ângulos sem resultado convergido: " + ", ".join(f"{r['alpha']:+.1f}° ({r['status']})" for r in nc))
    if issues:
        rb.note("<b>Pontos de atenção</b><br>" + "<br>".join(html.escape(i) for i in issues), "fail")
    else:
        rb.note("Malha dentro dos limites de qualidade, y⁺ ≲ 1 e todos os ângulos com resultado válido.")

    # --------------------------------------------------------- configuração
    rb.heading("1. Configuração do caso")
    k_le, w_le = turb.get("k_le", np.nan), turb.get("omega_le", np.nan)
    rb.key_values({
        "Solver": "simpleFoam (SIMPLE, permanente) · pimpleFoam (PIMPLE, URANS nos ângulos oscilantes)",
        "Modelo de turbulência": cs.get("model") + (" (k-ω SST + transição γ-Reθ de Langtry-Menter)"
                                                    if cs.get("model") == "kOmegaSSTLM" else ""),
        "Escoamento": "incompressível, 2D (1 célula em z, faces empty), adimensional: U∞ = 1, c = 1",
        "Reynolds (corda)": f"{re:,.0f}".replace(",", "."),
        "ν = 1/Re": 1.0 / re,
        "Tu pedida no bordo de ataque [%]": 100 * float(cs.get("turbulence_intensity", np.nan)),
        "Compensação do decaimento": "sim" if cs.get("tu_at_leading_edge", True) else "não",
        "Tu na entrada [%]": 100 * float(turb.get("tu_in", np.nan)),
        "k na entrada": turb.get("k_in"), "ω na entrada": turb.get("omega_in"),
        "k esperado no BA": k_le, "ω esperado no BA": w_le,
        "Razão de viscosidade νt/ν no BA": turb.get("viscosity_ratio_le"),
        "Reθt no escoamento livre": run.get("retheta_t"),
        "Iterações máximas (permanente)": cs.get("iterations"),
        "Janela da média": f"{cs.get('average_window')} iterações",
        "Gravação/amostragem": f"a cada {cs.get('write_interval')} iterações",
        "Parada automática": ("médias de CL (±{:.1f}%), CD (±{:.1f}%) e CM (±{:.1f}%) entre duas "
                              "janelas, mínimo {} iterações").format(100 * cs.get("stop_tol_cl", 0),
                                                                     100 * cs.get("stop_tol_cd", 0),
                                                                     100 * cs.get("stop_tol_cm", 0),
                                                                     cs.get("min_iterations"))
        if cs.get("auto_stop") else "não",
        "Inicialização": "escoamento potencial (potentialFoam), com volta ao campo uniforme se divergir"
        if cs.get("potential_init") else "campo uniforme",
    }, "Física e controle")
    rb.heading("Condições de contorno", 3)
    rb.table([
        {"patch": "airfoil (parede)", "U": "noSlip", "p": "zeroGradient", "k": "fixedValue 1e-14",
         "ω": "omegaWallFunction", "νt": "nutLowReWallFunction", "Reθt, γ": "zeroGradient"},
        {"patch": "farfield", "U": "freestreamVelocity", "p": "freestreamPressure",
         "k": "inletOutlet", "ω": "inletOutlet", "νt": "calculated", "Reθt, γ": "inletOutlet"},
        {"patch": "frontAndBack", "U": "empty", "p": "empty", "k": "empty", "ω": "empty",
         "νt": "empty", "Reθt, γ": "empty"},
    ])
    second = cs.get("turbulence_schemes", "second") == "second"
    rb.heading("Esquemas numéricos", 3)
    rb.table([
        {"termo": "tempo", "esquema": "steadyState (permanente) · Euler (URANS)"},
        {"termo": "gradiente", "esquema": "Gauss linear; U, k, ω: cellLimited Gauss linear 1"},
        {"termo": "convecção de U", "esquema": "bounded Gauss linearUpwind (2ª ordem)"},
        {"termo": "convecção de k, ω", "esquema": "bounded Gauss linearUpwind (2ª ordem)" if second else "bounded Gauss upwind (1ª ordem)"},
        {"termo": "convecção de Reθt, γ", "esquema": "bounded Gauss limitedLinear 1 (TVD, 2ª ordem)" if second else "bounded Gauss upwind (1ª ordem)"},
        {"termo": "difusão", "esquema": "Gauss linear corrected"},
        {"termo": "distância à parede", "esquema": "meshWave"},
    ])
    tg = run.get("residual_targets", {})
    algo = str(cs.get("algorithm", "auto")).lower()
    classic = algo == "simple"
    rb.heading("Solvers lineares, relaxação e resíduos-alvo", 3)
    rb.table([
        {"campo": "p", "solver": "GAMG (GaussSeidel), tol 1e-8, relTol 0,05",
         "relaxação": cs.get("relax_p", 0.3) if classic else "implícita (SIMPLEC consistent)", "alvo": tg.get("p")},
        {"campo": "U", "solver": "smoothSolver symGaussSeidel, tol 1e-9, relTol 0,1",
         "relaxação": cs.get("relax_u", 0.8), "alvo": tg.get("U")},
        {"campo": "k, ω", "solver": "smoothSolver symGaussSeidel, tol 1e-9, relTol 0,1",
         "relaxação": cs.get("relax_turbulence", 0.6), "alvo": tg.get("k")},
        {"campo": "Reθt, γ", "solver": "smoothSolver symGaussSeidel, tol 1e-9, relTol 0,1",
         "relaxação": cs.get("relax_transition", 0.6), "alvo": tg.get("ReThetat", tg.get("k"))},
    ])
    rb.paragraph("Algoritmo: " + {"simple": "SIMPLE clássico (p relaxado)", "simplec": "SIMPLEC",
                                  "auto": "SIMPLEC, com recuo automático para o SIMPLE clássico se divergir"}
                 .get(algo, algo) + ".")
    ramp_n = int(cs.get("ramp_iterations") or 0)
    rr = list(cs.get("ramp_relax") or (0.55, 0.25, 0.5, 0.45))
    init_rows = {
        "Continuação (partida a quente)": (
            f"ligada: cada ângulo parte do último instante convergido do vizinho mais próximo (até "
            f"{cs.get('warm_max_gap', 4)}°) na mesma malha, com U, p, k, ω, Reθt, γ e νt; só a direção do "
            f"escoamento livre no contorno muda. 1º ângulo: o mais perto de {cs.get('start_alpha', 3)}° na faixa "
            "de +2° a +5°" if cs.get("continuation") else "desligada (cada ângulo parte do zero)"),
        "Arranque suave (partida do zero)": (
            f"{ramp_n} iterações em 1ª ordem (upwind em todas as equações), SIMPLE clássico com U {rr[0]:g}, "
            f"p {rr[1]:g}, k/ω {rr[2]:g}, Reθt/γ {rr[3]:g}; depois os esquemas e fatores acima, trocados com o "
            "solver rodando" if ramp_n else "desligado"),
        "Ciclo oscilatório": (
            f"interrompido depois de {cs.get('oscillation_check', 1500)} iterações após o arranque, se forte, "
            "e repetido uma vez a partir do vizinho com sub-relaxação menor" if cs.get("oscillation_abort")
            else "sem interrupção"),
    }
    rb.key_values(init_rows, "Inicialização")
    rb.paragraph("Os resíduos são os <i>initial residuals</i> do OpenFOAM, já escalados pela "
                 "magnitude da solução (norma L1 normalizada). Com SIMPLE consistent "
                 "(SIMPLEC) não há fator de relaxação em p e nNonOrthogonalCorrectors = 0 "
                 "basta com a não ortogonalidade da malha.")
    if any(r["urans"] for r in rows):
        n_out = int(cs.get("urans_outer_correctors") or 1)
        rb.key_values({"Esquema temporal": cs.get("urans_time_scheme", "Euler"),
                       "Courant máximo": cs.get("urans_max_courant"),
                       "Δt máx. [c/U]": cs.get("urans_dt"), "Tempo máximo [c/U]": cs.get("urans_flow_throughs"),
                       "Média": ("duas últimas janelas de max(2 c/U, 3 períodos) quando estabiliza "
                                 f"(ΔCL ≤ {cs.get('urans_stop_tol_cl')}, ΔCD ≤ "
                                 f"{100 * float(cs.get('urans_stop_tol_cd') or 0):g} %, t ≥ "
                                 f"{cs.get('urans_min_time')} c/U); senão 2ª metade"
                                 if cs.get("urans_auto_stop") else "2ª metade do tempo simulado"),
                       "Correctores PIMPLE (externos × pressão)": f"{n_out} × {3 if n_out == 1 else 2}",
                       "Amostragem": f"a cada {cs.get('urans_sample')} c/U"}, "URANS")

    # ----------------------------------------------------------------- malha
    rb.heading("2. Domínio e malha")
    nodes_n = (info_m.get("ni", 0) + 1) * (info_m.get("nj", 0) + 1)
    h1 = info_m.get("first_cell", np.nan)
    mesh_params = {
        "Topologia": "estruturada em C, 2D, hexaedros de 1 célula em z",
        "Elementos (células)": int(mesh.get("stats", {}).get("cells", 0)),
        "Nós (no plano)": int(nodes_n),
        "Faces": int(mesh.get("stats", {}).get("faces", 0)),
        "Células na superfície (por face)": info_m.get("n_surface"),
        "Células ao longo da esteira (por lado)": info_m.get("n_wake"),
        "Células na normal": info_m.get("n_normal"),
        "Raio do domínio [c]": info_m.get("radius"),
        "Comprimento da esteira [c]": info_m.get("wake_length"),
        "y⁺ alvo": info_m.get("y_plus"),
        "Altura da 1ª célula [c]": h1,
        **({"Altura da 1ª célula [mm]": h1 * chord_m * 1000} if chord_m else {}),
        "Razão de crescimento na normal": ms.get("growth_rate"),
        "Razão de crescimento na esteira": round(float(info_m.get("wake_growth", np.nan)), 4),
        "Faixa refinada (transição/bolha) [x/c]": f"{ms.get('refine_x0')}–{ms.get('refine_x1')}, "
                                                  f"{ms.get('refine_factor')}× mais pontos",
        "Suavização longe da parede": f"{ms.get('smoothing_iterations')} iterações a partir de {ms.get('smoothing_start')} c",
    }
    rb.key_values(mesh_params, "Parâmetros")
    tex.append(("Parâmetros da malha", "tab:cfd_malha",
                [{"Parâmetro": k, "Valor": _fmt(v) if isinstance(v, float) else v} for k, v in mesh_params.items()],
                ["Parâmetro", "Valor"]))
    rb.paragraph(
        "Altura da 1ª célula para o y⁺ alvo: Cf ≈ 0,026·Re<sup>−1/7</sup> (placa plana "
        "turbulenta), u<sub>τ</sub> = U∞·√(Cf/2), Δy = y⁺·ν/u<sub>τ</sub>. "
        "Com Re = " + f"{re:,.0f}".replace(",", ".") + f": Cf = {0.026 / re ** (1 / 7):.5f}, Δy = {h1:.3e} c."
        + " O y⁺ que o OpenFOAM informa é o do centro da célula, cerca de metade do da altura.")
    mesh_dir = Path(polar_dir) / "_malha"
    if (mesh_dir / "constant" / "wall_geometry.npz").is_file():
        message("Relatório: figuras da malha…")
        for p, cap in mesh_figures(mesh_dir, figs, {**ms, **info_m}):
            rb.image(p, cap)
    rb.heading("Qualidade da malha", 3)
    lim = {"non_ortho": ms.get("max_non_orthogonality"), "skewness": ms.get("max_skewness"),
           "aspect": ms.get("max_aspect_ratio"), "growth": ms.get("max_growth")}
    lab = {"non_ortho": "Não ortogonalidade [°]", "skewness": "Assimetria equiangular",
           "aspect": "Razão de aspecto", "growth": "Razão de crescimento"}
    qrows = []
    for k2, nm in lab.items():
        v = q.get(k2, {})
        qrows.append({"métrica": nm, "máximo": _fmt(v.get("max")), "média": _fmt(v.get("mean")),
                      "percentil 99": _fmt(v.get("p99")), "limite": lim[k2],
                      "situação": "ok" if v.get("max", 0) <= (lim[k2] or np.inf) else "acima"})
    rb.table(qrows)
    tex.append(("Qualidade da malha", "tab:cfd_qualidade", qrows, list(qrows[0].keys())))
    cm = mesh.get("checkmesh") or {}
    if cm:
        rb.key_values({
            "checkMesh": "Mesh OK" if cm.get("ok") and not cm.get("aspect_only") else
            ("OK; avisa só razão de aspecto > 1000, esperado com y⁺ ≈ 1" if cm.get("aspect_only") else
             "com falhas: " + "; ".join(cm.get("failures") or [str(cm.get("error", ""))])),
            "células (checkMesh)": cm.get("cells"),
            "não ortogonalidade máx./média [°]": f"{_fmt(cm.get('max_non_ortho'))} / {_fmt(cm.get('avg_non_ortho'))}",
            "skewness máx. (definição do OpenFOAM)": cm.get("max_skewness"),
            "razão de aspecto máx.": cm.get("max_aspect_ratio"),
            "volume mínimo": cm.get("min_volume"),
        }, "checkMesh (OpenFOAM)")
    rb.paragraph("Limites usuais: não ortogonalidade < 70° (acima disso o OpenFOAM pede correções "
                 "não ortogonais), assimetria equiangular < 0,85, crescimento entre células "
                 "vizinhas ≤ 1,2–1,3 e, na camada limite com y⁺ ≈ 1, razões de aspecto de 10³ a 10⁴ "
                 "são normais porque os gradientes são quase só na normal à parede.")

    # ------------------------------------------------------------------ y+
    rb.heading("3. y⁺ obtido")
    yrows = []
    for r in res:
        if "yplus" not in r:
            continue
        y = r["yplus"]
        yrows.append({"α [°]": r["alpha"], "y⁺ máx.": _fmt(y["max"], 3), "x/c do máx.": _fmt(y["x_max"], 3),
                      "y⁺ médio": _fmt(y["mean"], 3), "percentil 95": _fmt(y["p95"], 3),
                      "faces com y⁺ > 1 [%]": round(100 * y.get("frac_above_1", 0), 1)})
    rb.table(yrows)
    if yrows:
        tex.append(("y⁺ da primeira célula por ângulo", "tab:cfd_yplus", yrows, list(yrows[0].keys())))
    p = yplus_figure(res, figs / "yplus.png")
    if p:
        rb.image(p, "y⁺ do centro da 1ª célula ao longo da corda.")

    # --------------------------------------------------------- turbulência
    rb.heading("4. Turbulência que chega ao perfil")
    measured = []
    trows = []
    for r in res:
        d = data["cases"][res.index(r)]["dir"]
        td = d / "steady" if (d / "steady").is_dir() else latest_time_dir(d)
        if td is None or not (Path(td) / "k").is_file():
            continue
        try:
            m = post.stagnation_line_tu(d, Path(td), r["alpha"], float(info_m.get("radius", 30.0)))
        except Exception:  # noqa: BLE001
            continue
        measured.append((r["alpha"], m))
        k_near = m["tu"][np.argmin(np.abs(m["distance"] - 0.5))]
        trows.append({"α [°]": r["alpha"], "Tu entrada [%]": _fmt(100 * turb.get("tu_in", np.nan), 4),
                      "Tu esperada no BA [%]": _fmt(100 * turb.get("tu_le", np.nan), 4),
                      "Tu medida a 0,5 c do BA [%]": _fmt(100 * float(k_near), 4)})
    rb.table(trows)
    rb.image(turbulence_figure(run, measured, figs / "turbulencia.png"),
             "Sem fonte, a turbulência do k-ω SST decai do contorno até o perfil; a entrada recebe "
             "k e ω maiores para que a Tu pedida chegue ao bordo de ataque (Spalart & Rumsey, 2007).")

    # ---------------------------------------------------------- convergência
    rb.heading("5. Convergência")
    crows = []
    window = int(cs.get("average_window", 400))
    for r in res:
        info = r["info"]
        stab = info.get("stability", {})
        fr = info.get("final_residuals", {})
        worst = max(fr, key=lambda f: fr[f] / max(tg.get(f, 1e-6), 1e-30)) if fr else ""
        crows.append({
            "α [°]": r["alpha"], "status": info.get("status", "—"), "esquema": info.get("scheme", ""),
            "partida": (f"de {Path(info['warm_start_from']).name}" if info.get("warm_start_from") else
                        ("do zero, arranque suave" if info.get("ramp_iterations") else "do zero"))
                       + (" · ciclo interrompido e repetido" if info.get("oscillation_retry") else ""),
            "iterações": info.get("iterations"),
            "resíduo p final": _fmt(fr.get("p")), "resíduo U final": _fmt(max(fr.get("Ux", 0), fr.get("Uy", 0))),
            "pior/alvo": f"{worst} {fr.get(worst, np.nan) / max(tg.get(worst, 1e-6), 1e-30):.0f}×" if worst else "—",
            "ΔCL médio [%]": _fmt(100 * stab.get("CL", {}).get("delta_rel", np.nan), 3),
            "ΔCD médio [%]": _fmt(100 * stab.get("CD", {}).get("delta_rel", np.nan), 3),
            "ΔCM médio [%]": _fmt(100 * stab.get("CM", {}).get("delta_rel", np.nan), 3),
            "σ(CL)": _fmt(stab.get("CL", {}).get("std", np.nan)),
        })
    rb.table(crows)
    if crows:
        tex.append(("Convergência por ângulo", "tab:cfd_convergencia", crows,
                    ["α [°]", "status", "iterações", "resíduo p final", "resíduo U final",
                     "ΔCL médio [%]", "ΔCD médio [%]", "ΔCM médio [%]"]))
    rb.paragraph("ΔX médio: variação da média do monitor entre as duas últimas janelas de "
                 f"{window} iterações; σ(CL): desvio padrão na última janela. Uma solução "
                 "permanente aceitável tem resíduos caindo 3 a 4 ordens e monitores estáveis; "
                 "oscilação persistente indica escoamento de fato não permanente (bolha laminar "
                 "que desprende, estol), tratado com URANS.")
    p = residual_figure(res, tg, figs / "residuos.png")
    if p:
        rb.image(p, "Histórico dos resíduos escalados por campo.")
    p = monitor_figure(res, window, figs / "monitores.png")
    if p:
        rb.image(p, "Monitores físicos (CL, CD e CM¼) integrados na parede a cada gravação.")
    urows = []
    for r in res:
        u = r["info"].get("urans")
        if not u:
            continue
        urows.append({"α [°]": r["alpha"], "CL perm.": _fmt(r["info"]["steady"]["cl"]),
                      "CL URANS": _fmt(u["cl"]), "σ(CL)": _fmt(u["cl_std"]), "CD URANS": _fmt(u["cd"]),
                      "f·c/U": _fmt(u.get("strouhal"), 3), "Courant máx.": _fmt(u.get("courant_max"), 2),
                      "Courant médio": _fmt(u.get("courant_mean"), 3),
                      "tempo [c/U]": _fmt(u.get("t_end"), 2),
                      "parada": ("estatística" if u.get("auto_stopped") else
                                 ("tempo máx." if u.get("complete") else "interrompido"))})
    if urows:
        rb.heading("URANS e número de Courant", 3)
        rb.table(urows)
        p = urans_figure(res, figs / "urans.png")
        if p:
            rb.image(p, "Histórico temporal e número de Courant do URANS.")
        p = residual_figure(res, tg, figs / "residuos_urans.png", key="urans_residuals",
                            title="Resíduos do URANS (maior corrector por passo)", xlabel="t·U/c")
        if p:
            rb.image(p, "Resíduos por passo de tempo do pimpleFoam.")
    else:
        rb.paragraph("Número de Courant: não se aplica ao SIMPLE permanente (pseudotempo, Δt = 1). "
                     "Nenhum ângulo precisou de URANS.")

    # ------------------------------------------------------------ resultados
    rb.heading("6. Resultados")
    prow = []
    trans_rows = []
    for r, row in zip(res, rows):
        xr = _xfoil_at(xf, r["alpha"]) if xf else {}
        tr = r.get("trans", {})
        top, bot = tr.get("extradorso", {}), tr.get("intradorso", {})
        prow.append({"α [°]": r["alpha"], "CL": _fmt(row["cl"]), "CD": _fmt(row["cd"], 5),
                     "CM¼": _fmt(row["cm"]), "CL/CD": _fmt(row["cl"] / row["cd"] if row["cd"] else np.nan, 2),
                     "σ(CL)": _fmt(row["cl_std"]), "status": row["status"],
                     "CL XFOIL": _fmt(xr.get("cl", np.nan)), "CD XFOIL": _fmt(xr.get("cd", np.nan), 5),
                     "ΔCL [%]": _fmt(100 * (row["cl"] - xr["cl"]) / xr["cl"], 2) if xr.get("cl") else "—",
                     "ΔCD [%]": _fmt(100 * (row["cd"] - xr["cd"]) / xr["cd"], 2) if xr.get("cd") else "—"})
        if tr:
            def fmt_b(b):
                return "; ".join(f"{a:.3f}–{(c if math.isfinite(c) else 1.0):.3f}" + ("" if math.isfinite(c) else " (não recola)")
                                 for a, c in b) or "—"
            trans_rows.append({"alpha": r["alpha"],
                               "xtr_extradorso": top.get("xtr_cf", np.nan),
                               "xtr_intradorso": bot.get("xtr_cf", np.nan),
                               "xg_extradorso": top.get("xtr_gamma", np.nan),
                               "xg_intradorso": bot.get("xtr_gamma", np.nan),
                               "xfoil_xtr_top": xr.get("xtr_top", np.nan), "xfoil_xtr_bot": xr.get("xtr_bot", np.nan),
                               "bubbles_extradorso": top.get("separations", []),
                               "bubbles_intradorso": bot.get("separations", []),
                               "_bt": fmt_b(top.get("separations", [])), "_bb": fmt_b(bot.get("separations", []))})
    rb.table(prow)
    if prow:
        tex.append(("Coeficientes aerodinâmicos: RANS e XFOIL", "tab:cfd_polar", prow,
                    ["α [°]", "CL", "CD", "CM¼", "CL/CD", "CL XFOIL", "CD XFOIL", "ΔCL [%]", "ΔCD [%]"]))
    rb.image(polar_figure(rows, xf, figs / "polar.png"), "Polar RANS e XFOIL nos mesmos ângulos.")
    hyst = hysteresis_rows(data, rows)
    if hyst:
        rb.heading("Histerese do estol", 3)
        rb.paragraph("Ramo de descida: depois da subida, cada ângulo parte do anterior, começando pelo mais alto "
                     "calculado (escoamento já separado). Diferença entre os ramos indica histerese: a bolha ou a "
                     "separação não recola na mesma condição em que se formou.")
        rb.table(hyst)
        tex.append(("Histerese: ramos de subida e de descida", "tab:cfd_histerese", hyst, list(hyst[0].keys())))
        p = hysteresis_figure(rows, data["descent"], figs / "histerese.png")
        if p:
            rb.image(p, "CL × α nos ramos de subida e de descida.")
    for key, fname, cap in (("cp", "cp.png", "Cp na superfície, RANS × XFOIL (Cp = 1 − Ue² no XFOIL)."),
                            ("cf", "cf.png", "Cf com sinal: negativo marca recirculação (bolha laminar ou separação).")):
        p = distributions_figure(res, xf, key, figs / fname)
        if p:
            rb.image(p, cap)
    if trans_rows:
        rb.heading("Transição e separação", 3)
        rb.table([{"α [°]": t["alpha"], "xtr extradorso (Cf)": _fmt(t["xtr_extradorso"], 3),
                   "(γ)": _fmt(t["xg_extradorso"], 3),
                   "XFOIL": _fmt(t["xfoil_xtr_top"], 3),
                   "bolhas extradorso (sep.–recol.)": t["_bt"],
                   "xtr intradorso (Cf)": _fmt(t["xtr_intradorso"], 3),
                   "(γ) ": _fmt(t["xg_intradorso"], 3),
                   "XFOIL ": _fmt(t["xfoil_xtr_bot"], 3),
                   "bolhas intradorso": t["_bb"]} for t in trans_rows])
        rb.paragraph("Transição no RANS (Cf): mínimo do atrito antes da subida turbulenta; numa "
                     "bolha laminar fica perto do recolamento, onde o e^N do XFOIL também marca a "
                     "transição. (γ): primeira posição, depois do trecho laminar, em que a "
                     "intermitência junto à parede (até 0,004 c) passa de 0,5; dentro de bolhas o "
                     "γ-Reθ usa a intermitência de separação, então esse critério tende a atrasar. "
                     "Separação e recolamento: trocas de sinal do atrito médio na parede.")
        p = transition_figure(trans_rows, figs / "transicao.png")
        if p:
            rb.image(p, "Posição da transição e extensão das bolhas por ângulo.")

    # ------------------------------------------------------------------ GCI
    rb.heading("7. Independência de malha (GCI)")
    if g:
        subs = list((g.get("studies") or {"": g}).values())
        if len(subs) > 1:
            rb.paragraph("Estudo em " + ", ".join(f"α = {x['alpha']:+.1f}°" for x in subs) + ": o erro de "
                         "discretização costuma crescer perto do estol, onde a bolha e a esteira dependem mais "
                         "da malha.")
        for k_gs, gs in enumerate(subs):
            if len(subs) > 1:
                rb.heading(f"α = {gs['alpha']:+.1f}°", 3)
            mrows = []
            for lvl, hh in zip(("fina", "média", "grossa"), gs["h"]):
                m = gs["meshes"][lvl]
                mrows.append({"malha": lvl, "células": m["cells"], "h = (A/N)½": _fmt(hh, 5),
                              "1ª célula [c]": _fmt(m["first_cell"]), "superfície": m.get("n_surface"),
                              "esteira": m.get("n_wake"), "normal": m.get("n_normal"),
                              "CL": _fmt(m["cl"]), "CD": _fmt(m["cd"], 5), "CM": _fmt(m["cm"]), "status": m["status"],
                              "numérica": m.get("scheme", "")})
            rb.paragraph(f"α = {gs['alpha']:+.1f}°, razão de refinamento r = {gs['ratio']:g} em cada direção "
                         "(e na altura da 1ª célula), procedimento de Celik et al. (2008).")
            rb.table(mrows)
            if gs.get("warnings"):
                rb.note("<br>".join(html.escape(w) for w in gs["warnings"]), "fail")
            tex.append(("Malhas do estudo de independência" + (f" (α = {gs['alpha']:+.1f}°)" if len(subs) > 1 else ""),
                        "tab:cfd_gci_malhas" + (f"_{k_gs}" if len(subs) > 1 else ""), mrows,
                        ["malha", "células", "h = (A/N)½", "1ª célula [c]", "CL", "CD", "CM"]))
            grows = []
            for qn, gg in gs["gci"].items():
                grows.append({"grandeza": qn.upper(), "φ1 (fina)": _fmt(gg["phi1"], 5), "φ2": _fmt(gg["phi2"], 5),
                              "φ3 (grossa)": _fmt(gg["phi3"], 5), "r21": _fmt(gg["r21"], 3), "r32": _fmt(gg["r32"], 3),
                              "p aparente": _fmt(gg.get("p"), 3), "φ extrapolado": _fmt(gg.get("phi_ext"), 5),
                              "e_a21 [%]": _fmt(100 * gg.get("e_a21", np.nan), 3),
                              "e_ext21 [%]": _fmt(100 * gg.get("e_ext21", np.nan), 3),
                              "GCI fino [%]": _fmt(100 * gg.get("gci21", np.nan), 3),
                              "assintótico": _fmt(gg.get("asymptotic"), 3), "convergência": gg.get("convergence")})
            rb.table(grows)
            tex.append(("Índice de convergência de malha (GCI" + (f", α = {gs['alpha']:+.1f}°" if len(subs) > 1 else "")
                        + ")", "tab:cfd_gci" + (f"_{k_gs}" if len(subs) > 1 else ""), grows,
                        ["grandeza", "φ1 (fina)", "φ2", "φ3 (grossa)", "p aparente", "φ extrapolado",
                         "GCI fino [%]", "assintótico"]))
            rb.paragraph("GCI<sub>fino</sub> = 1,25·e<sub>a21</sub>/(r<sub>21</sub><sup>p</sup> − 1); "
                         "a razão GCI<sub>32</sub>/(r<sub>21</sub><sup>p</sup>·GCI<sub>21</sub>) perto de 1 "
                         "indica faixa assintótica. Convergência oscilatória ou p fora de 0,5–3 tornam a "
                         "estimativa menos confiável.")
            p = gci_figure(gs, figs / ("gci.png" if len(subs) == 1 else f"gci_{k_gs}.png"))
            if p:
                rb.image(p, "Resultado das três malhas, extrapolação de Richardson e banda do GCI.")
    else:
        rb.paragraph("Estudo de malha não rodado para esta polar (botão “Estudo de malha (GCI)” na aba OpenFOAM).")

    # ---------------------------------------------------------------- campos
    imgs = [(c["dir"] / "campos.png", f"α = {c['alpha']:+.1f}°: |U|, Cp e vorticidade.")
            for c in data["cases"] if (c["dir"] / "campos.png").is_file()]
    if imgs:
        rb.heading("8. Campos")
        for pth, cap in imgs:
            rb.image(pth, cap)

    rb.heading("Limitações")
    rb.paragraph("Escoamento 2D: sem efeitos de envergadura, de ponta de asa ou de transição "
                 "transversal. O γ-Reθ responde à Tu do escoamento livre e à rugosidade nula da "
                 "parede; a Tu real de voo e as imperfeições de construção mudam a transição. "
                 "Perto do estol a solução permanente pode não existir; o URANS 2D não reproduz "
                 "a tridimensionalidade do descolamento.")
    rb.heading("Referências")
    rb.paragraph("<br>".join(html.escape(r) for r in _REFS))

    html_path = rb.save(out / f"relatorio_cfd_{Path(polar_dir).name}.html")
    try:
        write_latex_tables(tex, out / f"tabelas_cfd_{Path(polar_dir).name}.tex")
    except Exception as exc:  # noqa: BLE001 - o LaTeX é extra
        message(f"Tabelas LaTeX não gravadas: {exc}")
    pdf_path = rb.save_pdf(out / f"relatorio_cfd_{Path(polar_dir).name}.pdf")
    message(f"Relatório gravado em {html_path}" + (f" e {pdf_path.name}" if pdf_path else ""))
    return {"html": html_path, "pdf": pdf_path}

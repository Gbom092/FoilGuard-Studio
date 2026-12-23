"""Estudo de independência de malha pelo GCI (Celik et al., 2008; Roache, 1998).

Três malhas com refinamento sistemático (``r`` igual nas duas direções e
na altura da 1ª célula). Para cada grandeza φ:

* ``h_i = (A/N_i)^{1/2}`` (2D), ``r21 = h2/h1``, ``r32 = h3/h2``;
* ordem aparente ``p`` pela iteração de ponto fixo
  ``p = |ln|ε32/ε21| + q(p)| / ln r21``, ``q = ln((r21^p − s)/(r32^p − s))``,
  ``s = sinal(ε32/ε21)``;
* extrapolação de Richardson ``φ_ext = (r21^p φ1 − φ2)/(r21^p − 1)``;
* ``GCI_fino = 1,25·e_a21/(r21^p − 1)`` com ``e_a21 = |(φ1 − φ2)/φ1|``;
* faixa assintótica: ``GCI32 / (r21^p·GCI21) ≈ 1``.

Índice 1 = malha fina, 3 = grossa (convenção do artigo).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

#: Fator de segurança para três malhas (Roache).
SAFETY = 1.25


def apparent_order(phi: Sequence[float], h: Sequence[float], max_iter: int = 200) -> Dict[str, float]:
    """GCI de uma grandeza; ``phi`` e ``h`` em ordem fina → grossa."""
    f1, f2, f3 = (float(v) for v in phi)
    h1, h2, h3 = (float(v) for v in h)
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    out: Dict[str, float] = {"phi1": f1, "phi2": f2, "phi3": f3, "r21": r21, "r32": r32,
                             "eps21": e21, "eps32": e32}
    if e21 == 0.0 or e32 == 0.0 or not all(map(math.isfinite, (f1, f2, f3))):
        out.update(p=float("nan"), phi_ext=float("nan"), e_a21=abs(e21 / f1) if f1 else float("nan"),
                   e_ext21=float("nan"), gci21=float("nan"), gci32=float("nan"),
                   asymptotic=float("nan"), convergence="indefinida")
        return out
    ratio = e32 / e21
    s = 1.0 if ratio > 0 else -1.0
    p = abs(math.log(abs(ratio))) / math.log(r21)
    for _ in range(max_iter):
        try:
            q = math.log((r21 ** p - s) / (r32 ** p - s))
        except (ValueError, ZeroDivisionError):
            break
        p_new = abs(math.log(abs(ratio)) + q) / math.log(r21)
        if abs(p_new - p) < 1e-10:
            p = p_new
            break
        p = p_new
    rp = r21 ** p
    phi_ext = (rp * f1 - f2) / (rp - 1.0) if rp != 1.0 else float("nan")
    e_a21 = abs(e21 / f1) if f1 else float("nan")
    e_a32 = abs(e32 / f2) if f2 else float("nan")
    e_ext21 = abs((phi_ext - f1) / phi_ext) if phi_ext else float("nan")
    gci21 = SAFETY * e_a21 / (rp - 1.0) if rp != 1.0 else float("nan")
    gci32 = SAFETY * e_a32 / (rp - 1.0) if rp != 1.0 else float("nan")
    R = e21 / e32                      # razão de convergência (fina/grossa)
    if 0.0 < R < 1.0:
        kind = "monotônica"
    elif R < 0:
        kind = "oscilatória"
    else:
        kind = "divergente"
    if kind == "divergente":
        # Diferenças crescendo com o refino: Richardson não se aplica.
        phi_ext = e_ext21 = gci21 = gci32 = float("nan")
    out.update(p=p, phi_ext=phi_ext, e_a21=e_a21, e_a32=e_a32, e_ext21=e_ext21,
               gci21=gci21, gci32=gci32,
               asymptotic=gci32 / (rp * gci21) if gci21 else float("nan"),
               convergence=kind, R=R)
    return out


def characteristic_sizes(cells: Sequence[int], area: float = 1.0) -> List[float]:
    """``h = (A/N)^{1/2}`` (2D)."""
    return [math.sqrt(area / max(int(n), 1)) for n in cells]


def run_gci_study(x: np.ndarray, y: np.ndarray, name: str, alpha, workdir: Path | str,
                  case_settings, mesh_settings, ratio: float = 1.4, workers: int = 3,
                  launcher: str = "auto", bashrc: Optional[str] = None,
                  message: Callable[[str], None] = lambda _m: None,
                  cancelled: Callable[[], bool] = lambda: False,
                  progress=None, export_dir: Optional[Path | str] = None) -> Dict[str, object]:
    """Roda os mesmos ângulos nas malhas grossa, média (a escolhida) e fina.

    ``alpha`` é um ângulo ou uma lista (por exemplo um colado e um perto do
    estol): em cada malha os ângulos rodam em sequência, o 2º partindo do 1º.
    A média é ``mesh_settings``; a fina é ``×ratio`` e a grossa ``÷ratio`` em
    cada direção (e a 1ª célula escala junto). Grava ``gci.json`` em
    ``<workdir>/<perfil>_Re<Re>_gci``: no topo o estudo do 1º ângulo (como
    antes) e em ``studies`` o de cada ângulo.
    """
    from flow.openfoam import _safe, case_directory, mesh_counts, read_json, resolve_launcher, run_polar, write_json

    alphas = [float(a) for a in (alpha if isinstance(alpha, (list, tuple, np.ndarray)) else [alpha])]
    if ratio < 1.3:
        message(f"Razão de refinamento {ratio:g} < 1,3: Celik et al. (2008) recomendam r > 1,3.")
    levels = {"fina": mesh_settings.scaled(ratio), "média": mesh_settings,
              "grossa": mesh_settings.scaled(1.0 / ratio)}
    root_base = f"{_safe(name)}_Re{int(round(case_settings.reynolds))}_gci"
    for lvl, ms in levels.items():
        c = mesh_counts(ms, case_settings.reynolds)
        n_cells = f"{c['cells']:,}".replace(",", ".")
        message(f"GCI, malha {lvl}: {n_cells} células; 1ª célula {c['first_cell']:.2e} c")

    # Pasta resolvida uma vez só: as três rodadas em paralelo precisam cair no
    # mesmo lugar para o estudo achar as malhas depois.
    launcher_r = resolve_launcher(launcher)
    workdir_r = case_directory(workdir, launcher_r, message)

    def one(item):
        lvl, ms = item
        pts = run_polar(x, y, name, alphas, workdir_r, case_settings, ms, workers=1, launcher=launcher,
                        bashrc=bashrc, message=lambda m: message(f"[{lvl}] {m}"), cancelled=cancelled,
                        progress=(lambda a, info: progress(lvl, dict(info, alpha=a))) if progress else None,
                        export_dir=export_dir, root_name=f"{root_base}/{lvl}")
        return lvl, {round(p.alpha, 4): p for p in pts if not p.branch}

    with ThreadPoolExecutor(max_workers=max(min(int(workers), 3), 1)) as pool:
        res = dict(pool.map(one, list(levels.items())))
    base = Path(workdir_r) / root_base
    studies: Dict[str, Dict[str, object]] = {}
    for a in alphas:
        meshes = {}
        for lvl in ("fina", "média", "grossa"):
            info = read_json(base / lvl / "_malha" / "mesh_info.json")
            pt = res[lvl].get(round(a, 4))
            meshes[lvl] = {"cells": int(info.get("stats", {}).get("cells", 0)),
                           "first_cell": info.get("info", {}).get("first_cell"),
                           "n_surface": info.get("info", {}).get("n_surface"),
                           "n_wake": info.get("info", {}).get("n_wake"),
                           "n_normal": info.get("info", {}).get("n_normal"),
                           "y_plus": info.get("info", {}).get("y_plus"),
                           "cl": getattr(pt, "cl", float("nan")), "cd": getattr(pt, "cd", float("nan")),
                           "cm": getattr(pt, "cm", float("nan")), "status": getattr(pt, "status", "falhou"),
                           "cl_std": getattr(pt, "cl_std", float("nan")), "case_dir": getattr(pt, "case_dir", ""),
                           "scheme": getattr(pt, "scheme", "")}
        studies[f"{a:g}"] = _study(a, ratio, meshes)
    out = dict(studies[f"{alphas[0]:g}"])
    out["alphas"] = alphas
    out["studies"] = studies
    base.mkdir(parents=True, exist_ok=True)
    write_json(base / "gci.json", out)
    if export_dir is not None:
        dest = Path(export_dir) / root_base
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "gci.json", out)
    out["path"] = str(base / "gci.json")
    return out


def _study(alpha: float, ratio: float, meshes: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """GCI (Celik et al., 2008) de um ângulo a partir das três malhas."""
    cells = [meshes[k]["cells"] for k in ("fina", "média", "grossa")]
    h = characteristic_sizes(cells)
    table = {}
    for q in ("cl", "cd", "cm"):
        table[q] = apparent_order([meshes[k][q] for k in ("fina", "média", "grossa")], h)
    warnings = []
    schemes = {m["scheme"].split(", partida")[0] for m in meshes.values()}
    if len(schemes) > 1:
        warnings.append("As malhas não rodaram com a mesma numérica (" + "; ".join(
            f"{k}: {m['scheme']}" for k, m in meshes.items()) + "): a diferença entre elas mistura "
            "erro de discretização e de método.")
    bad = [k for k, m in meshes.items() if m["status"] not in ("convergiu", "média estável", "limite de iterações")]
    if bad:
        warnings.append("Sem convergência permanente em: " + ", ".join(
            f"{k} ({meshes[k]['status']})" for k in bad) + "; o GCI fica contaminado pela oscilação.")
    for q, g in table.items():
        if g.get("convergence") in ("divergente", "oscilatória"):
            warnings.append(f"{q.upper()}: convergência {g['convergence']} (Celik et al. pedem "
                            "convergência monotônica para a extrapolação valer).")
    return {"alpha": alpha, "ratio": ratio, "meshes": meshes, "h": h, "gci": table, "warnings": warnings,
            "reference": "Celik, I. B. et al. (2008), J. Fluids Eng. 130(7), 078001; Roache (1998)",
            "safety_factor": SAFETY}


def gci_summary_lines(study: Dict[str, object]) -> List[str]:
    """Linhas curtas para o log da interface (todos os ângulos do estudo)."""
    if study.get("studies") and len(study["studies"]) > 1:
        out: List[str] = []
        for key, sub in study["studies"].items():
            out += [f"α = {float(key):+.1f}°: {ln}" for ln in gci_summary_lines(sub)]
        return out
    lines = list(study.get("warnings", []))
    names = {"cl": "CL", "cd": "CD", "cm": "CM"}
    for q, g in study["gci"].items():
        if not math.isfinite(g.get("p", float("nan"))):
            lines.append(f"{names[q]}: GCI indefinido ({g.get('convergence')}).")
            continue
        lines.append(f"{names[q]}: p = {g['p']:.2f}, extrapolado {g['phi_ext']:.5f}, "
                     f"GCI fino {100 * g['gci21']:.2f}%, convergência {g['convergence']}, "
                     f"razão assintótica {g['asymptotic']:.3f}")
    return lines

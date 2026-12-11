"""CFD RANS com transição pelo OpenFOAM: polares a Reynolds de projeto.

Gera, roda e lê casos 2D do ``simpleFoam`` com o modelo k-ω SST γ-Reθ
(``kOmegaSSTLM``, Langtry-Menter), que modela a transição e a bolha de
separação laminar: o fenômeno que domina perfis a Re ~ 10⁵ e que o LBM 2D
não resolve.

Fluxo
-----

1. :func:`c_grid` gera uma malha estruturada em C em torno do perfil, com a
   primeira célula dimensionada para y⁺ ≈ 1 no Reynolds pedido, e
   :func:`write_polymesh` a grava direto no formato ``constant/polyMesh`` (não
   precisa do ``blockMesh``).
2. :func:`write_case` escreve ``0/``, ``constant/`` e ``system/`` para um
   ângulo de ataque (o vento gira; a malha não muda).
3. :func:`run_polar` roda os ângulos em paralelo (um processo por ângulo),
   lê ``postProcessing/forceCoeffs`` e devolve uma polar; :func:`save_polar`
   grava ``coef_<perfil>_Re<Re>.txt``, que a seleção importa direto.

Execução
--------

No Linux o OpenFOAM roda nativo. No Windows roda pelo WSL: os comandos são
chamados com ``wsl bash -lc`` e os caminhos convertidos para ``/mnt/c/...``.
O ambiente do OpenFOAM é carregado do ``bashrc`` encontrado automaticamente
(ou do indicado em ``flow.openfoam_bashrc``).

Simplificações assumidas
------------------------

* O bordo de fuga é fechado no ponto médio dos dois lados (prática usual em
  malhas C); um bordo de fuga espesso é afinado em ~1% da corda.
* Escoamento incompressível, adimensional (corda 1, U 1, ν = 1/Re).
* Em estol profundo o RANS estacionário não converge de verdade: a polar marca
  esses pontos como ``oscilante`` e mostra o desvio-padrão do CL.
"""

from __future__ import annotations

import math
import platform
import os
import shutil
import tempfile
import atexit
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Locais onde o ``bashrc`` do OpenFOAM costuma estar (Linux e WSL).
BASHRC_CANDIDATES = (
    "/usr/lib/openfoam/openfoam*/etc/bashrc",
    "/opt/openfoam*/etc/bashrc",
    "/opt/OpenFOAM-*/etc/bashrc",
    "$HOME/OpenFOAM/OpenFOAM-*/etc/bashrc",
    "/usr/share/openfoam/etc/bashrc",
)


# --------------------------------------------------------------------------- #
# Malha
# --------------------------------------------------------------------------- #


@dataclass
class MeshSettings:
    """Parâmetros da malha em C.

    Attributes:
        n_surface: Células em cada face do perfil (bordo de ataque → fuga).
        n_wake: Células ao longo da esteira, de cada lado do corte.
        n_normal: Células na direção normal.
        radius: Raio do domínio em cordas (centro no bordo de fuga).
        wake_length: Comprimento da esteira após o bordo de fuga [cordas].
        y_plus: y⁺ alvo da primeira célula.
    """

    n_surface: int = 140
    n_wake: int = 60
    n_normal: int = 110
    radius: float = 15.0
    wake_length: float = 15.0
    y_plus: float = 1.0
    #: Módulo da tangente normal na parede nas curvas de Hermite [cordas].
    wall_tangent: float = 3.0


def first_cell_height(reynolds: float, y_plus: float = 1.0) -> float:
    """Altura da primeira célula [cordas] para o y⁺ pedido (placa plana turbulenta)."""
    cf = 0.026 / reynolds ** (1.0 / 7.0)
    return y_plus / (reynolds * math.sqrt(cf / 2.0))


def _geometric_ratio(first: float, total: float, n: int) -> float:
    """Razão ``r`` com ``first·(rⁿ - 1)/(r - 1) = total``."""
    if first * n >= total:
        return 1.0
    lo, hi = 1.0 + 1e-9, 2.0
    while first * (hi ** n - 1) / (hi - 1) < total:
        hi *= 1.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if first * (mid ** n - 1) / (mid - 1) < total:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _surfaces(x: np.ndarray, y: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extradorso e intradorso reamostrados (BA → BF), com bordo de fuga fechado."""
    from flow.panel import _clean_contour

    x, y = _clean_contour(x, y)
    span = x.max() - x.min()
    x = (x - x.min()) / span
    y = y / span
    i_le = int(np.argmin(x))
    upper = np.column_stack([x[: i_le + 1], y[: i_le + 1]])[::-1]
    lower = np.column_stack([x[i_le:], y[i_le:]])
    t = np.linspace(0.0, 1.0, n + 1)
    # Cosseno (refina bordo de ataque e de fuga) misturado com uniforme: no
    # bordo de fuga o cosseno puro dá células de 10⁻⁴ c, e as linhas normais
    # dos dois lados se cruzam logo acima da parede.
    xs = 0.8 * 0.5 * (1.0 - np.cos(np.pi * t)) + 0.2 * t

    def on(side: np.ndarray) -> np.ndarray:
        order = np.argsort(side[:, 0], kind="stable")
        sx, idx = np.unique(side[order, 0], return_index=True)
        return np.interp(xs, sx, side[order, 1][idx])

    yu, yl = on(upper), on(lower)
    # Fecha o bordo de fuga no ponto médio, distribuindo a correção no último 1%.
    gap = yu[-1] - yl[-1]
    blend = np.clip((xs - 0.99) / 0.01, 0.0, 1.0)
    yu = yu - 0.5 * gap * blend
    yl = yl + 0.5 * gap * blend
    return xs, yu, yl


def c_grid(
    x: np.ndarray, y: np.ndarray, reynolds: float, settings: Optional[MeshSettings] = None
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Malha estruturada em C, ``(Ni+1, Nj+1, 2)`` nós.

    O índice ``i`` percorre: saída inferior → corte da esteira → bordo de
    fuga → intradorso → bordo de ataque → extradorso → bordo de fuga → corte
    → saída superior. O índice ``j`` vai da parede (ou do corte) ao contorno
    externo, com crescimento geométrico a partir da altura de y⁺ ≈ 1.
    Perto da parede as linhas ``j`` saem na normal; longe, tendem à reta até o
    contorno externo (mistura suave entre extrusão normal e interpolação).

    Returns:
        ``(nós, info)`` com ``info`` contendo os índices das faixas.
    """
    s = settings or MeshSettings()
    xs, yu, yl = _surfaces(x, y, s.n_surface)
    te = np.array([1.0, yu[-1]])
    h1 = first_cell_height(reynolds, s.y_plus)

    # Esteira: primeiro espaçamento igual ao último do perfil, crescendo.
    dx0 = xs[-1] - xs[-2]
    r_w = _geometric_ratio(dx0, s.wake_length, s.n_wake)
    steps = dx0 * r_w ** np.arange(s.n_wake)
    xw = 1.0 + np.cumsum(steps)
    xw *= (1.0 + s.wake_length) / xw[-1]
    xw = np.concatenate([[1.0], xw])                      # inclui o BF
    wake_y = te[1] * np.exp(-(xw - 1.0) * 3.0)             # leve alinhamento com a esteira

    lower_surf = np.column_stack([xs[::-1], yl[::-1]])     # BF → BA
    upper_surf = np.column_stack([xs[1:], yu[1:]])         # BA(excl.) → BF
    lower_wake = np.column_stack([xw[::-1], wake_y[::-1]])[:-1]   # saída → BF(excl.)
    upper_wake = np.column_stack([xw[1:], wake_y[1:]])            # BF(excl.) → saída
    inner = np.vstack([lower_wake, lower_surf, upper_surf, upper_wake])
    n_lw = lower_wake.shape[0]
    n_ls = lower_surf.shape[0]
    n_us = upper_surf.shape[0]
    ni = inner.shape[0] - 1

    # Normais externas. O contorno interno percorre o perfil no sentido
    # horário (intradorso para a esquerda, extradorso para a direita), então a
    # normal externa é a da esquerda do sentido de percurso.
    tang = np.gradient(inner, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]])
    # Na esteira e nos dois nós do bordo de fuga a normal é vertical.
    i_te_low = n_lw
    i_te_up = n_lw + n_ls + n_us - 1
    normal[: i_te_low + 1] = (0.0, -1.0)
    normal[i_te_up:] = (0.0, 1.0)
    # Suaviza o ângulo das normais ao longo do contorno: no bordo de fuga a
    # normal salta da vertical (esteira) para a inclinação da superfície, e as
    # linhas extrudadas de nós vizinhos se cruzariam.
    ang = np.unwrap(np.arctan2(normal[:, 1], normal[:, 0]))
    fixed = np.zeros(len(ang), dtype=bool)
    fixed[:max(i_te_low - 25, 1)] = True
    fixed[min(i_te_up + 25, len(ang) - 1):] = True
    for _ in range(300):
        smooth = ang.copy()
        smooth[1:-1] = 0.5 * ang[1:-1] + 0.25 * (ang[:-2] + ang[2:])
        ang = np.where(fixed, ang, smooth)
    normal = np.column_stack([np.cos(ang), np.sin(ang)])

    # Contorno externo.
    R = s.radius
    outer = np.empty_like(inner)
    # No contorno externo os nós não precisam do refinamento da parede:
    # distribuição uniforme ao longo da esteira e, no arco, metade pelo
    # comprimento de arco do perfil e metade pelo índice. Sem isso, os nós
    # externos perto do bordo de fuga ficariam a 10⁻³ c uns dos outros a 15
    # cordas de distância, e as linhas vizinhas se cruzariam.
    xo = 1.0 + s.wake_length * np.arange(1, s.n_wake + 1) / s.n_wake
    outer[:n_lw] = np.column_stack([xo[::-1], np.full(n_lw, -R)])
    outer[i_te_up + 1:] = np.column_stack([xo, np.full(len(upper_wake), R)])
    seg = np.linalg.norm(np.diff(inner[i_te_low:i_te_up + 1], axis=0), axis=1)
    phi_arc = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()
    phi = 0.5 * phi_arc + 0.5 * np.linspace(0.0, 1.0, len(phi_arc))
    theta = -0.5 * np.pi - np.pi * phi
    outer[i_te_low:i_te_up + 1] = np.column_stack([1.0 + R * np.cos(theta), R * np.sin(theta)])

    # Curvas de Hermite cúbicas de cada nó interno ao externo: saem na normal
    # da parede e chegam na direção radial do contorno externo. A tangente na
    # parede tem módulo fixo M (cordas): perto da parede P ≈ X + s·M·n, então
    # a distribuição geométrica em s começa em h1/M para a primeira célula ter
    # a altura de y⁺ ≈ 1. Um M da ordem do raio faria as curvas vizinhas do
    # bordo de fuga, de normais levemente diferentes, se cruzarem longe.
    M = s.wall_tangent
    r_n = _geometric_ratio(h1 / M, 1.0, s.n_normal)
    d = np.concatenate([[0.0], np.cumsum((h1 / M) * r_n ** np.arange(s.n_normal))])
    frac = d / d[-1]
    L = np.linalg.norm(outer - inner, axis=1)[:, None]
    t_out = np.empty_like(outer)
    t_out[:n_lw] = (0.0, -1.0)
    t_out[i_te_up + 1:] = (0.0, 1.0)
    rad = outer[i_te_low:i_te_up + 1] - np.array([1.0, 0.0])
    t_out[i_te_low:i_te_up + 1] = rad / np.linalg.norm(rad, axis=1, keepdims=True)
    k_out = 1.0
    nodes = np.empty((ni + 1, s.n_normal + 1, 2))
    for j in range(s.n_normal + 1):
        t = frac[j]
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h01 = -2 * t ** 3 + 3 * t ** 2
        h10 = t ** 3 - 2 * t ** 2 + t
        h11 = t ** 3 - t ** 2
        nodes[:, j, :] = (h00 * inner + h01 * outer + h10 * M * normal
                          + h11 * k_out * L * t_out)
    info = {
        "ni": ni, "nj": s.n_normal, "i_te_low": i_te_low, "i_te_up": i_te_up,
        "n_lower_wake": n_lw, "first_cell": h1, "growth": r_n,
    }
    return nodes, info


def _foam_header(cls: str, obj: str, location: str = "constant/polyMesh") -> str:
    return (
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        f"    class       {cls};\n    location    \"{location}\";\n    object      {obj};\n}}\n\n"
    )


def write_polymesh(nodes: np.ndarray, info: Dict[str, object], case: Path, depth: float = 1.0) -> Dict[str, int]:
    """Grava a malha em C como ``constant/polyMesh`` (2D, uma célula de espessura).

    Os nós do corte da esteira (e o do bordo de fuga) são compartilhados pelos
    dois lados, e as faces do corte viram faces internas.

    Returns:
        Contagens de pontos, faces e células.
    """
    ni, nj = int(info["ni"]), int(info["nj"])
    n_lw = int(info["n_lower_wake"])
    i_te_up = int(info["i_te_up"])

    # --- numeração 2D com fusão do corte ---------------------------------- #
    pid = -np.ones((ni + 1, nj + 1), dtype=np.int64)
    coords: List[np.ndarray] = []
    for i in range(ni + 1):
        for j in range(nj + 1):
            if j == 0 and i > i_te_up:          # lado superior do corte
                mirror = ni - i
                pid[i, j] = pid[mirror, 0]
                continue
            if j == 0 and i == i_te_up:          # BF superior = BF inferior
                pid[i, j] = pid[n_lw, 0]
                continue
            pid[i, j] = len(coords)
            coords.append(nodes[i, j])
    pts2 = np.asarray(coords)
    n2 = pts2.shape[0]
    points = np.vstack([np.column_stack([pts2, np.zeros(n2)]),
                        np.column_stack([pts2, np.full(n2, depth)])])

    def cell(i: int, j: int) -> int:
        return j * ni + i

    n_cells = ni * nj
    # Centroides para orientar as faces.
    cen = np.zeros((n_cells, 3))
    for j in range(nj):
        for i in range(ni):
            quad = pts2[[pid[i, j], pid[i + 1, j], pid[i + 1, j + 1], pid[i, j + 1]]]
            cen[cell(i, j), :2] = quad.mean(axis=0)
    cen[:, 2] = 0.5 * depth

    def quad_face(a: int, b: int) -> List[int]:
        """Face lateral entre os nós 2D ``a`` e ``b`` (extrudada em z)."""
        return [a, b, b + n2, a + n2]

    def orient(face: List[int], owner: int, neighbour: Optional[int]) -> List[int]:
        p = points[face]
        normal = np.cross(p[1] - p[0], p[3] - p[0])
        ref = (cen[neighbour] - cen[owner]) if neighbour is not None else (p.mean(axis=0) - cen[owner])
        return face if np.dot(normal, ref) > 0 else face[::-1]

    internal: List[Tuple[int, int, List[int]]] = []
    wall: List[Tuple[int, List[int]]] = []
    far: List[Tuple[int, List[int]]] = []
    # Faces de i constante.
    for j in range(nj):
        for i in range(ni + 1):
            face = quad_face(int(pid[i, j]), int(pid[i, j + 1]))
            if 0 < i < ni:
                o, n = cell(i - 1, j), cell(i, j)
                internal.append((o, n, orient(face, o, n)))
            else:
                o = cell(0 if i == 0 else ni - 1, j)
                far.append((o, orient(face, o, None)))
    # Faces de j constante.
    for j in range(nj + 1):
        for i in range(ni):
            face = quad_face(int(pid[i, j]), int(pid[i + 1, j]))
            if 0 < j < nj:
                o, n = cell(i, j - 1), cell(i, j)
                internal.append((o, n, orient(face, o, n)))
            elif j == nj:
                o = cell(i, nj - 1)
                far.append((o, orient(face, o, None)))
            else:
                if i < n_lw:                       # corte, lado inferior
                    a, b = cell(i, 0), cell(ni - 1 - i, 0)
                    o, n = min(a, b), max(a, b)
                    internal.append((o, n, orient(face, o, n)))
                elif i >= i_te_up:                 # corte, lado superior (já contado)
                    continue
                else:
                    o = cell(i, 0)
                    wall.append((o, orient(face, o, None)))
    internal.sort(key=lambda t: (t[0], t[1]))
    empty: List[Tuple[int, List[int]]] = []
    for j in range(nj):
        for i in range(ni):
            c = cell(i, j)
            a, b = int(pid[i, j]), int(pid[i + 1, j])
            cc, d = int(pid[i + 1, j + 1]), int(pid[i, j + 1])
            back = [a, d, cc, b]
            front = [a + n2, b + n2, cc + n2, d + n2]
            empty.append((c, back if np.cross(points[d] - points[a], points[b] - points[a])[2] < 0 else back[::-1]))
            empty.append((c, front if np.cross(points[b + n2] - points[a + n2], points[d + n2] - points[a + n2])[2] > 0 else front[::-1]))

    faces = [f for _, _, f in internal] + [f for _, f in wall] + [f for _, f in far] + [f for _, f in empty]
    owners = [o for o, _, _ in internal] + [o for o, _ in wall] + [o for o, _ in far] + [o for o, _ in empty]
    neighbours = [n for _, n, _ in internal]

    mesh = Path(case) / "constant" / "polyMesh"
    mesh.mkdir(parents=True, exist_ok=True)
    note = f"note \"nPoints:{len(points)} nCells:{n_cells} nFaces:{len(faces)} nInternalFaces:{len(internal)}\";\n"
    with open(mesh / "points", "w") as fh:
        fh.write(_foam_header("vectorField", "points"))
        fh.write(f"{len(points)}\n(\n")
        fh.writelines(f"({p[0]:.10g} {p[1]:.10g} {p[2]:.10g})\n" for p in points)
        fh.write(")\n")
    with open(mesh / "faces", "w") as fh:
        fh.write(_foam_header("faceList", "faces"))
        fh.write(f"{len(faces)}\n(\n")
        fh.writelines(f"4({f[0]} {f[1]} {f[2]} {f[3]})\n" for f in faces)
        fh.write(")\n")
    for name, data in (("owner", owners), ("neighbour", neighbours)):
        with open(mesh / name, "w") as fh:
            hdr = _foam_header("labelList", name).replace("}\n\n", f"    {note}}}\n\n")
            fh.write(hdr)
            fh.write(f"{len(data)}\n(\n")
            fh.writelines(f"{v}\n" for v in data)
            fh.write(")\n")
    start = len(internal)
    patches = [("airfoil", "wall", len(wall)), ("farfield", "patch", len(far)),
               ("frontAndBack", "empty", len(empty))]
    with open(mesh / "boundary", "w") as fh:
        fh.write(_foam_header("polyBoundaryMesh", "boundary"))
        fh.write(f"{len(patches)}\n(\n")
        for name, kind, n in patches:
            fh.write(f"    {name}\n    {{\n        type {kind};\n")
            if kind == "wall":
                fh.write("        inGroups List<word> 1(wall);\n")
            fh.write(f"        nFaces {n};\n        startFace {start};\n    }}\n")
            start += n
        fh.write(")\n")
    # Geometria da parede, para integrar as forças direto dos campos.
    wi = np.arange(n_lw, i_te_up)
    a2, b2 = nodes[wi, 0], nodes[wi + 1, 0]
    quad_c = 0.25 * (nodes[wi, 0] + nodes[wi + 1, 0] + nodes[wi + 1, 1] + nodes[wi, 1])
    edge = b2 - a2
    nrm = np.column_stack([edge[:, 1], -edge[:, 0]])
    mid = 0.5 * (a2 + b2)
    nrm *= np.where(np.sum((mid - quad_c) * nrm, axis=1) < 0, -1.0, 1.0)[:, None]
    np.savez(Path(case) / "constant" / "wall_geometry.npz", cell=wi.astype(np.int64),
             mid=mid, normal=nrm * depth, centre=quad_c, depth=depth,
             nodes=np.asarray(nodes, float), ni=ni, nj=nj, n_lw=n_lw, i_te_up=i_te_up)
    return {"points": len(points), "faces": len(faces), "cells": n_cells,
            "internal_faces": len(internal), "wall_faces": len(wall)}


# --------------------------------------------------------------------------- #
# Caso
# --------------------------------------------------------------------------- #


@dataclass
class CaseSettings:
    """Parâmetros físicos e numéricos do caso RANS."""

    reynolds: float = 200_000.0
    turbulence_intensity: float = 0.001     # 0,1% (túnel de baixa turbulência)
    viscosity_ratio: float = 1.0
    model: str = "kOmegaSSTLM"              # ou kOmegaSST (sem transição)
    iterations: int = 4000
    average_window: int = 400               # iterações finais promediadas
    write_interval: int = 100               # campos gravados a cada N iterações
    #: Parar o ângulo quando a média de CL e CD estabilizar: compara a média
    #: das últimas ``average_window`` iterações com a da janela anterior.
    auto_stop: bool = True
    min_iterations: int = 800
    stop_tol_cl: float = 0.015              # variação relativa máx. da média de CL
    stop_tol_cd: float = 0.03               # idem para CD
    #: Começar do escoamento potencial (``potentialFoam``) em vez do campo
    #: uniforme: tira o transitório inicial, que é a parte mais longa.
    potential_init: bool = True
    #: Usar o function object ``forceCoeffs``. Desligado por padrão: algumas
    #: compilações do OpenFOAM (ex.: o pacote Debian/Ubuntu v1912) abortam ao
    #: iniciar qualquer function object. As forças são integradas pelo
    #: próprio programa a partir de ``p`` e ``U`` na parede.
    function_objects: bool = False


def retheta_t(tu: float) -> float:
    """Reθt do escoamento livre (correlação de Langtry-Menter, Tu em fração)."""
    tu_pct = max(tu * 100.0, 0.027)
    if tu_pct <= 1.3:
        return 1173.51 - 589.428 * tu_pct + 0.2196 / tu_pct ** 2
    return 331.5 * (tu_pct - 0.5658) ** -0.671


def _field(name: str, cls: str, dims: str, internal: str, boundaries: Dict[str, str]) -> str:
    body = _foam_header(cls, name, "0") + f"dimensions      {dims};\n\ninternalField   {internal};\n\nboundaryField\n{{\n"
    for patch, bc in boundaries.items():
        body += f"    {patch}\n    {{\n{bc}    }}\n"
    return body + "}\n"


def write_case(case: Path, alpha_deg: float, settings: CaseSettings) -> None:
    """Escreve ``0/``, ``constant/`` e ``system/`` para um ângulo (a malha já existe)."""
    case = Path(case)
    for sub in ("0", "system", "constant"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    a = math.radians(alpha_deg)
    U = f"({math.cos(a):.10f} {math.sin(a):.10f} 0)"
    nu = 1.0 / settings.reynolds
    tu = settings.turbulence_intensity
    k = 1.5 * tu ** 2
    omega = k / (nu * settings.viscosity_ratio)
    rt = retheta_t(tu)
    empty = "        type empty;\n"

    def inout(v: str) -> str:
        return f"        type inletOutlet;\n        inletValue {v};\n        value {v};\n"

    fields = {
        "U": _field("U", "volVectorField", "[0 1 -1 0 0 0 0]", f"uniform {U}", {
            "airfoil": "        type noSlip;\n",
            "farfield": f"        type freestreamVelocity;\n        freestreamValue uniform {U};\n        value uniform {U};\n",
            "frontAndBack": empty}),
        "p": _field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "uniform 0", {
            "airfoil": "        type zeroGradient;\n",
            "farfield": "        type freestreamPressure;\n        freestreamValue uniform 0;\n        value uniform 0;\n",
            "frontAndBack": empty}),
        "k": _field("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {k:.6g}", {
            "airfoil": "        type fixedValue;\n        value uniform 1e-14;\n",
            "farfield": inout(f"uniform {k:.6g}"), "frontAndBack": empty}),
        "omega": _field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"uniform {omega:.6g}", {
            "airfoil": f"        type omegaWallFunction;\n        value uniform {omega:.6g};\n",
            "farfield": inout(f"uniform {omega:.6g}"), "frontAndBack": empty}),
        "nut": _field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0", {
            "airfoil": "        type nutLowReWallFunction;\n        value uniform 0;\n",
            "farfield": "        type calculated;\n        value uniform 0;\n", "frontAndBack": empty}),
    }
    if settings.model == "kOmegaSSTLM":
        fields["ReThetat"] = _field("ReThetat", "volScalarField", "[0 0 0 0 0 0 0]", f"uniform {rt:.6g}", {
            "airfoil": "        type zeroGradient;\n", "farfield": inout(f"uniform {rt:.6g}"),
            "frontAndBack": empty})
        fields["gammaInt"] = _field("gammaInt", "volScalarField", "[0 0 0 0 0 0 0]", "uniform 1", {
            "airfoil": "        type zeroGradient;\n", "farfield": inout("uniform 1"),
            "frontAndBack": empty})
    for name, text in fields.items():
        (case / "0" / name).write_text(text)

    (case / "constant" / "transportProperties").write_text(
        _foam_header("dictionary", "transportProperties", "constant")
        + f"transportModel  Newtonian;\n\nnu              {nu:.10g};\n")
    (case / "constant" / "turbulenceProperties").write_text(
        _foam_header("dictionary", "turbulenceProperties", "constant")
        + f"simulationType RAS;\n\nRAS\n{{\n    RASModel        {settings.model};\n"
          "    turbulence      on;\n    printCoeffs     on;\n}\n")

    lift = f"({-math.sin(a):.10f} {math.cos(a):.10f} 0)"
    drag = f"({math.cos(a):.10f} {math.sin(a):.10f} 0)"
    wi = max(min(int(settings.write_interval), int(settings.iterations)), 1)
    # O OpenFOAM só grava campos nos múltiplos do intervalo: o fim precisa cair
    # num deles, senão a última iteração não é gravada.
    n = int(math.ceil(int(settings.iterations) / wi) * wi)
    keep = max(int(math.ceil(settings.average_window / wi)) + 1, 2)
    functions = "functions {}\n"
    if settings.function_objects:
        functions = (
            "functions\n{\n    forceCoeffs\n    {\n        type            forceCoeffs;\n"
            "        libs            (\"libforces.so\");\n        writeControl    timeStep;\n"
            "        writeInterval   1;\n        patches         (airfoil);\n        rho             rhoInf;\n"
            "        rhoInf          1;\n"
            f"        liftDir         {lift};\n        dragDir         {drag};\n"
            "        CofR            (0.25 0 0);\n        pitchAxis       (0 0 1);\n"
            "        magUInf         1;\n        lRef            1;\n        Aref            1;\n    }\n}\n")
    (case / "system" / "controlDict").write_text(
        _foam_header("dictionary", "controlDict", "system") +
        f"application     simpleFoam;\nstartFrom       startTime;\nstartTime       0;\n"
        f"stopAt          endTime;\nendTime         {n};\ndeltaT          1;\n"
        f"writeControl    timeStep;\nwriteInterval   {wi};\npurgeWrite      {keep};\n"
        "writeFormat     ascii;\nwritePrecision  8;\nwriteCompression off;\n"
        # runTimeModifiable: o programa troca stopAt para writeNow quando a
        # média estabiliza (parada automática).
        "timeFormat      general;\ntimePrecision   6;\nrunTimeModifiable true;\n\n"
        + functions)
    (case / "system" / "fvSchemes").write_text(
        _foam_header("dictionary", "fvSchemes", "system") +
        "ddtSchemes { default steadyState; }\n"
        "gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }\n"
        "divSchemes\n{\n    default none;\n    div(phi,U) bounded Gauss linearUpwind grad(U);\n"
        "    div(div(phi,U)) Gauss linear;\n"
        "    div(phi,k) bounded Gauss upwind;\n    div(phi,omega) bounded Gauss upwind;\n"
        "    div(phi,ReThetat) bounded Gauss upwind;\n    div(phi,gammaInt) bounded Gauss upwind;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n"
        "laplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; }\n"
        "snGradSchemes { default corrected; }\n"
        "wallDist { method meshWave; }\n")
    (case / "system" / "fvSolution").write_text(
        _foam_header("dictionary", "fvSolution", "system") +
        "solvers\n{\n    p\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n"
        "        tolerance 1e-8;\n        relTol 0.05;\n    }\n"
        "    Phi\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n"
        "        tolerance 1e-6;\n        relTol 0.01;\n    }\n"
        "    \"(U|k|omega|ReThetat|gammaInt)\"\n    {\n        solver smoothSolver;\n"
        "        smoother symGaussSeidel;\n        tolerance 1e-9;\n        relTol 0.1;\n    }\n}\n\n"
        "potentialFlow\n{\n    nNonOrthogonalCorrectors 3;\n}\n\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n    consistent yes;\n"
        "    residualControl\n    {\n        p 1e-6;\n        U 1e-7;\n"
        "        \"(k|omega|ReThetat|gammaInt)\" 1e-6;\n    }\n}\n\n"
        "relaxationFactors\n{\n    equations\n    {\n        U 0.8;\n        \".*\" 0.6;\n    }\n}\n")


#: Resíduos-alvo do ``residualControl`` (o SIMPLE para quando todos chegam lá).
RESIDUAL_TARGETS: Dict[str, float] = {"p": 1e-6, "U": 1e-7, "Ux": 1e-7, "Uy": 1e-7,
                                      "k": 1e-6, "omega": 1e-6, "ReThetat": 1e-6,
                                      "gammaInt": 1e-6}

# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #


def is_windows() -> bool:
    return platform.system() == "Windows"


def to_wsl_path(path: Path | str) -> str:
    """``C:\\Users\\x`` → ``/mnt/c/Users/x``."""
    raw = str(path)
    low = raw.replace("/", "\\").lower()
    for prefix in ("\\\\wsl.localhost\\", "\\\\wsl$\\"):
        if low.startswith(prefix):
            rest = raw.replace("/", "\\")[len(prefix):]
            parts = rest.split("\\")[1:]  # tira o nome da distribuição
            return "/" + "/".join(p for p in parts if p)
    if not (len(raw) > 2 and raw[1] == ":" and raw[2] in "\\/"):
        raw = str(Path(path).resolve())
    if len(raw) > 1 and raw[1] == ":":
        return "/mnt/" + raw[0].lower() + raw[2:].replace("\\", "/")
    return raw.replace("\\", "/")


def _shell(command: str, launcher: str) -> List[str]:
    # ``wsl -e``: executa o bash direto, sem passar o comando pelo shell padrão
    # do WSL. Sem o ``-e`` o wsl.exe junta os argumentos numa linha e o shell
    # externo expande ``$VAR`` e interpreta ``;`` antes do bash interno.
    if launcher == "wsl":
        return ["wsl", "-e", "bash", "-lc", command]
    return ["bash", "-lc", command]


#: Sem janela de console piscando a cada chamada (interface no Windows).
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(args: List[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, timeout=timeout, text=True,
                          encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)


def resolve_launcher(launcher: str = "auto") -> str:
    if launcher != "auto":
        return launcher
    return "wsl" if is_windows() else "native"


def find_bashrc(launcher: str = "auto", explicit: Optional[str] = None) -> str:
    """Localiza o ``bashrc`` do OpenFOAM (no WSL, quando for o caso)."""
    launcher = resolve_launcher(launcher)
    if explicit:
        return explicit
    probe = " ".join(f"ls -d {c} 2>/dev/null;" for c in BASHRC_CANDIDATES)
    try:
        out = _run(_shell(probe, launcher), 90)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FileNotFoundError(f"não foi possível consultar o {'WSL' if launcher == 'wsl' else 'shell'}: {exc}")
    found = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not found:
        raise FileNotFoundError(
            "OpenFOAM não encontrado"
            + (" no WSL" if launcher == "wsl" else "")
            + ". Instale (ex.: sudo apt install openfoam) ou informe o caminho do etc/bashrc."
        )
    return sorted(found)[-1]


def check_openfoam(launcher: str = "auto", bashrc: Optional[str] = None) -> Tuple[bool, str]:
    """Verifica se o ``simpleFoam`` roda."""
    try:
        rc = find_bashrc(launcher, bashrc)
        launcher = resolve_launcher(launcher)
        out = _run(_shell(f"test -f '{rc}' || {{ echo 'arquivo inexistente: {rc}' >&2; exit 3; }}; "
                          f"source '{rc}' >/dev/null 2>&1; "
                          "test -n \"$WM_PROJECT_VERSION\" && which simpleFoam && "
                          "echo $WM_PROJECT_VERSION", launcher), 120)
        lines = [l for l in out.stdout.splitlines() if l.strip()]
        if out.returncode != 0 or not lines:
            err = out.stderr.strip().splitlines()[-3:]
            return False, (f"simpleFoam não encontrado após carregar {rc}"
                           + (f" ({' | '.join(err)})" if err else ""))
        return True, f"OpenFOAM {lines[-1]} ({lines[0]})"
    except FileNotFoundError as exc:
        return False, str(exc)


def log_status(case: Path, tail_bytes: int = 96_000) -> Dict[str, object]:
    """Estado do ``simpleFoam`` lido do fim do ``log.simpleFoam``.

    Returns:
        ``iteration`` (último ``Time =``), ``residuals`` (resíduo inicial de
        cada campo nessa iteração), ``exec_time`` [s], ``converged`` e
        ``error`` (primeira linha do ``FOAM FATAL``, se houver).
    """
    out: Dict[str, object] = {"iteration": 0, "residuals": {}, "exec_time": float("nan"),
                              "converged": False, "error": ""}
    log = Path(case) / "log.simpleFoam"
    try:
        with open(log, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(size - tail_bytes, 0))
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return out
    lines = text.splitlines()
    last_time = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("Time = "):
            last_time = i
            break
    if last_time is not None:
        try:
            out["iteration"] = int(float(lines[last_time].split("=")[1]))
        except (IndexError, ValueError):
            pass
        res: Dict[str, float] = {}
        # Resíduos da iteração anterior completa (a última pode estar pela metade).
        prev = None
        for i in range(last_time - 1, -1, -1):
            if lines[i].startswith("Time = "):
                prev = i
                break
        block = lines[(prev if prev is not None else 0):last_time] if prev is not None else lines[last_time:]
        for line in block:
            if "Solving for" in line and "Initial residual" in line:
                try:
                    field = line.split("Solving for")[1].split(",")[0].strip()
                    r = float(line.split("Initial residual =")[1].split(",")[0])
                    res[field] = max(res.get(field, 0.0), r)
                except (IndexError, ValueError):
                    continue
        out["residuals"] = res
    for line in reversed(lines):
        if line.startswith("ExecutionTime"):
            try:
                out["exec_time"] = float(line.split("=")[1].split()[0])
            except (IndexError, ValueError):
                pass
            break
    out["converged"] = "SIMPLE solution converged" in text
    if "FOAM FATAL" in text:
        k = text.index("FOAM FATAL")
        detail = [ln.strip() for ln in text[k:].splitlines()[1:6] if ln.strip()]
        out["error"] = (detail[0] if detail else "FOAM FATAL ERROR")[:160]
    return out


def latest_written_cl(case: Path, alpha_deg: float, reynolds: float) -> Tuple[float, float, int]:
    """``(CL, CD, instante)`` do último instante gravado (``nan`` se nenhum)."""
    best = None
    for d in Path(case).iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if t > 0 and (d / "p").is_file() and (d / "U").is_file() and (best is None or t > best[0]):
            best = (t, d)
    if best is None:
        return float("nan"), float("nan"), 0
    try:
        cl, cd, _ = wall_coefficients(case, best[1], alpha_deg, reynolds)
    except Exception:  # noqa: BLE001 - arquivo ainda sendo escrito
        return float("nan"), float("nan"), int(best[0])
    return cl, cd, int(best[0])


#: Casos com solver rodando neste processo (pasta -> launcher), para encerrar
#: o ``simpleFoam`` dentro do WSL quando o programa cancela ou fecha. Matar só
#: o ``wsl.exe`` deixa o processo Linux órfão, rodando e disputando a CPU.
_ACTIVE: Dict[str, str] = {}
_ACTIVE_LOCK = threading.Lock()


def _case_path(case: Path, launcher: str) -> str:
    return to_wsl_path(case) if launcher == "wsl" else str(Path(case).resolve())


def stop_solver(case: Path, launcher: str) -> None:
    """Encerra o solver do caso (pid gravado em ``solver.pid``)."""
    path = _case_path(case, launcher)
    cmd = (f"cd '{path}' 2>/dev/null || exit 0; p=$(cat solver.pid 2>/dev/null); "
           "[ -n \"$p\" ] || exit 0; pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; "
           "sleep 2; pkill -KILL -P $p 2>/dev/null; kill -KILL $p 2>/dev/null; exit 0")
    try:
        _run(_shell(cmd, launcher), 30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Não foi possível encerrar o solver em %s: %s", case, exc)


def stop_all_solvers() -> None:
    """Encerra todos os solvers iniciados por este processo."""
    with _ACTIVE_LOCK:
        items = list(_ACTIVE.items())
        _ACTIVE.clear()
    for case, launcher in items:
        stop_solver(Path(case), launcher)


atexit.register(stop_all_solvers)

#: Pastas de casos do programa (para achar órfãos de execuções anteriores).
_ORPHAN_PATTERN = "*foilguard_openfoam*|*FoilGuardStudio*|*/outputs/openfoam/*"


def stop_orphans(launcher: str = "auto", under: Optional[Path | str] = None) -> int:
    """Encerra ``simpleFoam``/``potentialFoam`` deixados por execuções anteriores.

    Com ``under``, só os que rodam dentro dessa pasta; sem, todos os que rodam
    em pastas de casos do programa. Retorna quantos foram encerrados.
    """
    launcher = resolve_launcher(launcher)
    if under is not None:
        pattern = "'" + _case_path(Path(under), launcher).rstrip("/") + "'/*"
    else:
        pattern = _ORPHAN_PATTERN
    cmd = ("for p in $(pgrep -x simpleFoam) $(pgrep -x potentialFoam); do "
           "d=$(readlink /proc/$p/cwd 2>/dev/null); "
           f"case \"$d\" in {pattern}) kill -KILL $p 2>/dev/null && echo $p;; esac; done; exit 0")
    with _ACTIVE_LOCK:
        mine = set(_ACTIVE)
    if mine and under is None:
        return 0  # não mexe enquanto este processo tem casos rodando
    try:
        out = _run(_shell(cmd, launcher), 60)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return len([ln for ln in out.stdout.split() if ln.strip().isdigit()])


def request_stop(case: Path) -> bool:
    """Pede ao ``simpleFoam`` para gravar e parar (``stopAt writeNow``)."""
    cd = Path(case) / "system" / "controlDict"
    try:
        text = cd.read_text()
        if "stopAt          writeNow;" in text:
            return True
        cd.write_text(text.replace("stopAt          endTime;", "stopAt          writeNow;"))
        return True
    except OSError:
        return False


def run_solver(case: Path, launcher: str, bashrc: str, timeout: float = 7200.0,
               cancelled: Callable[[], bool] = lambda: False,
               on_poll: Optional[Callable[[float], None]] = None,
               potential_init: bool = False,
               soft_stop: Callable[[], bool] = lambda: False) -> int:
    """Roda o ``simpleFoam`` no caso (log em ``log.simpleFoam``).

    ``on_poll(segundos)`` é chamado a cada ~1 s enquanto o solver roda. Com
    ``potential_init`` roda antes o ``potentialFoam``. ``soft_stop()`` verdadeiro
    indica que já se pediu ``writeNow``: se o solver não parar em 3 min, é
    encerrado. Cancelamento, tempo esgotado ou erro encerram o processo dentro
    do WSL, não só o ``wsl.exe``.
    """
    path = _case_path(case, launcher)
    pre = "potentialFoam > log.potentialFoam 2>&1 || true; rm -f 0/phi; " if potential_init else ""
    # ``exec``: o pid gravado passa a ser o do próprio simpleFoam.
    cmd = (f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' || exit 11; "
           f"touch log.simpleFoam || exit 12; echo $$ > solver.pid; "
           f"{pre}exec simpleFoam > log.simpleFoam 2>&1")
    # Saída do próprio bash/WSL (antes do simpleFoam) fica num arquivo gravado
    # pelo Windows: se o WSL não conseguir entrar ou escrever na pasta, o
    # motivo aparece aqui.
    err_file = open(Path(case) / "run_stderr.txt", "w", encoding="utf-8", errors="replace")
    key = str(case)
    with _ACTIVE_LOCK:
        _ACTIVE[key] = launcher
    proc = subprocess.Popen(_shell(cmd, launcher), stdout=err_file, stderr=subprocess.STDOUT,
                            creationflags=_NO_WINDOW)
    t0 = time.time()
    soft_t: Optional[float] = None
    finished = False
    try:
        while proc.poll() is None:
            now = time.time()
            if soft_t is None and soft_stop():
                soft_t = now
            if cancelled() or now - t0 > timeout or (soft_t is not None and now - soft_t > 180):
                return -1
            if on_poll is not None:
                try:
                    on_poll(now - t0)
                except Exception:  # noqa: BLE001 - o monitor não derruba o solver
                    pass
            time.sleep(1.0)
        finished = True
        return proc.returncode
    finally:
        if not finished:
            stop_solver(case, launcher)
            try:
                proc.kill()
            except OSError:
                pass
        err_file.close()
        with _ACTIVE_LOCK:
            _ACTIVE.pop(key, None)


def launch_error(case: Path, code: int) -> str:
    """Motivo de uma falha antes do ``simpleFoam`` começar (vazio se nenhum)."""
    msg = {11: "o WSL não conseguiu entrar na pasta do caso",
           12: "o WSL não conseguiu escrever na pasta do caso"}.get(code, "")
    try:
        extra = (Path(case) / "run_stderr.txt").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        extra = ""
    if extra:
        extra = " | ".join(extra.splitlines()[-3:])[:220]
    return "; ".join(x for x in (msg, extra) if x)


def read_force_coeffs(case: Path) -> Dict[str, np.ndarray]:
    """Histórico de ``Cd``, ``Cl`` e ``Cm`` gravado pelo ``forceCoeffs``."""
    base = Path(case) / "postProcessing" / "forceCoeffs"
    files = sorted(base.glob("*/coefficient.dat")) + sorted(base.glob("*/forceCoeffs.dat"))
    if not files:
        raise FileNotFoundError(f"sem forceCoeffs em {base}")
    header: List[str] = []
    rows: List[List[float]] = []
    for line in files[-1].read_text().splitlines():
        if line.startswith("#"):
            tokens = line[1:].split()
            if tokens and tokens[0] == "Time":
                header = tokens
            continue
        parts = line.split()
        if parts:
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue
    if not header or not rows:
        raise ValueError(f"forceCoeffs vazio em {files[-1]}")
    data = np.asarray(rows)
    return {h: data[:, k] for k, h in enumerate(header) if k < data.shape[1]}


def _read_internal_field(path: Path) -> np.ndarray:
    """``internalField`` de um campo ASCII do OpenFOAM (escalar ou vetor)."""
    text = path.read_text()
    key = text.index("internalField")
    head = text[key:key + 200]
    if "uniform" in head.split("\n")[0] and "nonuniform" not in head.split("\n")[0]:
        raise ValueError(f"{path.name}: campo uniforme (o caso não iterou)")
    start = text.index("(", key)
    count = int(text[key:start].split()[-1])
    if "List<vector>" in head:
        vals = []
        body = text[start + 1:]
        lines = body.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line == ")":
                break
            vals.append([float(v) for v in line.strip("()").split()])
            if len(vals) == count:
                break
        return np.asarray(vals)
    stop = text.index(")", start)
    return np.asarray(text[start + 1:stop].split(), dtype=float)


def wall_coefficients(case: Path, time_dir: Path, alpha_deg: float, reynolds: float) -> Tuple[float, float, float]:
    """``(CL, CD, CM¼)`` integrando pressão e atrito na parede.

    Pressão: ``p`` da célula adjacente (gradiente nulo na parede). Atrito:
    ``ν·u_t/d`` com a velocidade tangencial da célula adjacente e a distância
    do centro dela à face; com y⁺ ≈ 1 a célula está na subcamada viscosa e o
    perfil de velocidade é linear. Densidade 1, U 1, corda 1.
    """
    geo = np.load(Path(case) / "constant" / "wall_geometry.npz")
    cell, mid, nrm, centre = geo["cell"], geo["mid"], geo["normal"], geo["centre"]
    p = _read_internal_field(time_dir / "p")
    U = _read_internal_field(time_dir / "U")[:, :2]
    area = np.linalg.norm(nrm, axis=1)
    n_hat = nrm / area[:, None]
    p_c = p[cell]
    u_c = U[cell]
    u_t = u_c - np.sum(u_c * n_hat, axis=1)[:, None] * n_hat
    dist = np.abs(np.sum((centre - mid) * n_hat, axis=1))
    tau = (1.0 / reynolds) * u_t / dist[:, None]
    force = (p_c[:, None] * n_hat + tau) * area[:, None]
    F = force.sum(axis=0)
    a = math.radians(alpha_deg)
    cl = (-F[0] * math.sin(a) + F[1] * math.cos(a)) / 0.5
    cd = (F[0] * math.cos(a) + F[1] * math.sin(a)) / 0.5
    r = mid - np.array([0.25, 0.0])
    mz = np.sum(r[:, 0] * force[:, 1] - r[:, 1] * force[:, 0])
    cm = -mz / 0.5
    return float(cl), float(cd), float(cm)


def field_history(case: Path, alpha_deg: float, reynolds: float) -> Dict[str, np.ndarray]:
    """Coeficientes de cada instante gravado (``Time``, ``Cl``, ``Cd``, ``Cm``)."""
    times = []
    for d in Path(case).iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if t > 0 and (d / "p").is_file() and (d / "U").is_file():
            times.append((t, d))
    times.sort()
    rows = []
    for t, d in times:
        try:
            rows.append((t, *wall_coefficients(case, d, alpha_deg, reynolds)))
        except (ValueError, OSError):
            continue
    if not rows:
        raise FileNotFoundError(f"nenhum instante gravado em {case}")
    arr = np.asarray(rows)
    return {"Time": arr[:, 0], "Cl": arr[:, 1], "Cd": arr[:, 2], "Cm": arr[:, 3]}


def solver_converged(case: Path) -> Optional[int]:
    """Iteração em que o SIMPLE atingiu os resíduos (``None`` se não atingiu)."""
    log = Path(case) / "log.simpleFoam"
    if not log.is_file():
        return None
    for line in log.read_text(errors="replace").splitlines()[::-1]:
        if "SIMPLE solution converged in" in line:
            try:
                return int(line.split("converged in")[1].split()[0])
            except (IndexError, ValueError):
                return 0
    return None


@dataclass
class PolarPoint:
    alpha: float
    cl: float = float("nan")
    cd: float = float("nan")
    cm: float = float("nan")
    cl_std: float = float("nan")
    iterations: int = 0
    status: str = "falhou"
    #: Pasta do cenário salvo (``case.foam`` + ``campos.png``).
    case_dir: str = ""


def summarize(coeffs: Dict[str, np.ndarray], window: int) -> Tuple[float, float, float, float, int]:
    cl, cd, cm = coeffs["Cl"], coeffs["Cd"], coeffs.get("CmPitch", coeffs.get("Cm"))
    tail = slice(max(len(cl) - window, 0), None)
    return (float(np.mean(cl[tail])), float(np.mean(cd[tail])),
            float(np.mean(cm[tail])) if cm is not None else float("nan"),
            float(np.std(cl[tail])), len(cl))


def run_polar(
    x: np.ndarray, y: np.ndarray, name: str, alphas: Sequence[float], workdir: Path | str,
    case_settings: Optional[CaseSettings] = None, mesh_settings: Optional[MeshSettings] = None,
    workers: int = 2, launcher: str = "auto", bashrc: Optional[str] = None,
    message: Callable[[str], None] = lambda _m: None,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Optional[Callable[[float, Dict[str, object]], None]] = None,
    export_dir: Optional[Path | str] = None,
) -> List[PolarPoint]:
    """Roda a polar RANS: uma malha, um caso por ângulo, ``workers`` em paralelo.

    ``progress(alpha, estado)`` recebe, por ângulo: ``state`` (``na fila``,
    ``preparando``, ``rodando`` ou o status final), ``iteration``,
    ``max_iterations``, ``residuals``, ``residual_targets``, ``elapsed``,
    ``eta`` [s], ``cl``/``cd`` do último instante gravado e, no fim, ``point``.
    """
    def report(alpha: float, **info) -> None:
        if progress is not None:
            try:
                progress(float(alpha), info)
            except Exception:  # noqa: BLE001
                pass

    cs = case_settings or CaseSettings()
    ms = mesh_settings or MeshSettings()
    launcher = resolve_launcher(launcher)
    rc = find_bashrc(launcher, bashrc)
    base = case_directory(workdir, launcher, message)
    root = base / f"{_safe(name)}_Re{int(round(cs.reynolds))}"
    root.mkdir(parents=True, exist_ok=True)
    # Solvers de uma execução anterior desta mesma polar (cancelada ou com o
    # programa fechado à força) ainda rodando: as pastas vão ser recriadas.
    killed = stop_orphans(launcher, under=root)
    if killed:
        message(f"{killed} simpleFoam de uma execução anterior desta polar encerrado(s).")
    nodes, info = c_grid(x, y, cs.reynolds, ms)
    mesh_case = root / "_malha"
    stats = write_polymesh(nodes, info, mesh_case)
    message(f"Malha em C: {stats['cells']:,} células, 1ª célula {info['first_cell']:.2e} c "
            f"(y⁺≈{ms.y_plus:g}), crescimento {info['growth']:.3f}.")

    def one(alpha: float) -> PolarPoint:
        point = PolarPoint(alpha=float(alpha))
        if cancelled():
            point.status = "cancelado"
            report(alpha, state="cancelado", point=point)
            return point
        report(alpha, state="preparando", max_iterations=cs.iterations)
        case = root / f"a{alpha:+06.2f}"

        def prepare() -> None:
            if case.exists():
                shutil.rmtree(case, ignore_errors=True)
            shutil.copytree(mesh_case / "constant" / "polyMesh", case / "constant" / "polyMesh")
            shutil.copy2(mesh_case / "constant" / "wall_geometry.npz",
                         case / "constant" / "wall_geometry.npz")
            write_case(case, alpha, cs)

        prepare()
        message(f"α = {alpha:+.1f}°: simpleFoam ({cs.model}, {cs.iterations} iterações máx.)…")
        monitor = {"last_cl_t": -1, "cl": float("nan"), "cd": float("nan"), "last": 0.0,
                   "hist": [], "stopped_at": 0, "diverged": False}
        wi_m = max(min(int(cs.write_interval), int(cs.iterations)), 1)
        n_win = max(int(math.ceil(cs.average_window / wi_m)), 3)

        def stable() -> bool:
            h = monitor["hist"]
            if len(h) < 2 * n_win or h[-1][0] < cs.min_iterations:
                return False
            new = np.array([r[1:] for r in h[-n_win:]])
            old = np.array([r[1:] for r in h[-2 * n_win:-n_win]])
            m_new, m_old = new.mean(axis=0), old.mean(axis=0)
            d_cl = abs(m_new[0] - m_old[0]) <= max(cs.stop_tol_cl * abs(m_new[0]), 0.005)
            d_cd = abs(m_new[1] - m_old[1]) <= max(cs.stop_tol_cd * abs(m_new[1]), 0.0005)
            return bool(d_cl and d_cd)

        def poll(elapsed: float) -> None:
            if elapsed - monitor["last"] < 2.0:
                return
            monitor["last"] = elapsed
            st = log_status(case)
            it = int(st["iteration"])
            # CL do último instante gravado (a cada write_interval iterações).
            newest = (it // max(cs.write_interval, 1)) * max(cs.write_interval, 1)
            if newest > monitor["last_cl_t"] and newest > 0:
                cl_w, cd_w, t_w = latest_written_cl(case, alpha, cs.reynolds)
                if t_w > monitor["last_cl_t"] and not (abs(cl_w) < 50 and abs(cd_w) < 50):
                    monitor["diverged"] = True
                if t_w > monitor["last_cl_t"] and np.isfinite(cl_w) and np.isfinite(cd_w):
                    monitor.update(cl=cl_w, cd=cd_w, last_cl_t=t_w)
                    monitor["hist"].append((t_w, cl_w, cd_w))
                    if (cs.auto_stop and not monitor["stopped_at"] and t_w < cs.iterations
                            and stable() and request_stop(case)):
                        monitor["stopped_at"] = t_w
                        message(f"α = {alpha:+.1f}°: média de CL e CD estável em {t_w} iterações, "
                                "parando.")
            rate = it / elapsed if elapsed > 0 and it > 0 else 0.0
            report(alpha, state="rodando", iteration=it, max_iterations=cs.iterations,
                   residuals=st["residuals"], residual_targets=RESIDUAL_TARGETS,
                   elapsed=elapsed, eta=(cs.iterations - it) / rate if rate else float("nan"),
                   cl=monitor["cl"], cd=monitor["cd"], cl_iteration=monitor["last_cl_t"],
                   error=st["error"], stopping=bool(monitor["stopped_at"]))

        report(alpha, state="rodando", iteration=0, max_iterations=cs.iterations)
        def solve(potential: bool) -> int:
            return run_solver(case, launcher, rc, cancelled=lambda: cancelled() or monitor["diverged"],
                              on_poll=poll, potential_init=potential,
                              soft_stop=lambda: bool(monitor["stopped_at"]))

        code = solve(cs.potential_init)
        if cs.potential_init and not cancelled() and (
                monitor["diverged"] or code != 0 or log_status(case)["error"]):
            # Partir do escoamento potencial às vezes faz o SIMPLE divergir
            # (malha grosseira, bordo de fuga): repete do campo uniforme.
            message(f"α = {alpha:+.1f}°: divergiu partindo do escoamento potencial; "
                    "repetindo do campo uniforme.")
            monitor.update(last_cl_t=-1, cl=float("nan"), cd=float("nan"), last=0.0,
                           hist=[], stopped_at=0, diverged=False)
            prepare()
            report(alpha, state="rodando", iteration=0, max_iterations=cs.iterations)
            code = solve(False)
        if cancelled():
            point.status = "cancelado"
            report(alpha, state="cancelado", point=point)
            return point
        try:
            if cs.function_objects:
                coeffs = read_force_coeffs(case)
                cl, cd, cm, std, n = summarize(coeffs, cs.average_window)
            else:
                coeffs = field_history(case, alpha, cs.reynolds)
                wi = max(min(cs.write_interval, cs.iterations), 1)
                k = max(int(math.ceil(cs.average_window / wi)), 1)
                cl = float(np.mean(coeffs["Cl"][-k:]))
                cd = float(np.mean(coeffs["Cd"][-k:]))
                cm = float(np.mean(coeffs["Cm"][-k:]))
                std = float(np.std(coeffs["Cl"][-k:])) if len(coeffs["Cl"]) > 1 else 0.0
                n = int(coeffs["Time"][-1])
        except (FileNotFoundError, ValueError) as exc:
            point.status = f"falhou (código {code}): {exc}"
            st = log_status(case)
            if st["error"]:
                point.status += f" [{st['error']}]"
            else:
                why = launch_error(case, code)
                if why:
                    st["error"] = why
                    point.status += f" [{why}]"
            message(f"α = {alpha:+.1f}°: {point.status}. Veja {case / 'log.simpleFoam'}")
            report(alpha, state="falhou", point=point, error=st["error"] or str(exc),
                   iteration=st["iteration"], max_iterations=cs.iterations)
            return point
        point.cl, point.cd, point.cm, point.cl_std, point.iterations = cl, cd, cm, std, n
        converged_at = solver_converged(case)
        if not np.isfinite(cl):
            point.status = "falhou"
        elif monitor["stopped_at"]:
            point.status = "média estável"
        elif std > max(0.005, 0.02 * abs(cl)):
            point.status = "oscilante"
        elif converged_at is not None or n < cs.iterations:
            point.status = "convergiu"
        else:
            point.status = "limite de iterações"
        message(f"α = {alpha:+.1f}°: CL = {cl:.4f}, CD = {cd:.5f}, CM = {cm:.4f} ({point.status})")
        if export_dir is not None:
            try:
                point.case_dir = str(export_case(case, Path(export_dir) / root.name / case.name,
                                                 alpha, f"{name} · Re = {cs.reynolds:,.0f}"))
            except Exception as exc:  # noqa: BLE001
                message(f"α = {alpha:+.1f}°: não deu para salvar o cenário ({exc}).")
                point.case_dir = str(case)
        else:
            point.case_dir = str(case)
        st = log_status(case)
        report(alpha, state=point.status, point=point, iteration=n, max_iterations=cs.iterations,
               residuals=st["residuals"], residual_targets=RESIDUAL_TARGETS,
               elapsed=st["exec_time"], cl=cl, cd=cd)
        return point

    for a in alphas:
        report(a, state="na fila", max_iterations=cs.iterations)
    with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as pool:
        results = list(pool.map(one, list(alphas)))
    return sorted(results, key=lambda p: p.alpha)


#: Caracteres que o OpenFOAM recusa num caminho (fileName::valid): espaços e
#: aspas, entre outros. Acentos também são evitados por segurança.
_FOAM_BAD = set(" \t\n\r\"';{}#$`")


def foam_path_ok(path: Path | str) -> bool:
    """``True`` se o caminho pode ser usado como caso do OpenFOAM."""
    text = to_wsl_path(path) if is_windows() else str(Path(path).resolve())
    return text.isascii() and not any(ch in _FOAM_BAD for ch in text)


def wsl_home_unc(launcher: str = "wsl") -> Optional[Path]:
    """Pasta pessoal do Linux do WSL vista pelo Windows (``\\\\wsl.localhost\\…``)."""
    if launcher != "wsl":
        return None
    try:
        out = _run(_shell("wslpath -w ~", launcher), 60)
    except Exception:  # noqa: BLE001
        return None
    text = out.stdout.strip().splitlines()
    return Path(text[-1].strip()) if out.returncode == 0 and text else None


def wsl_can_write(path: Path, launcher: str) -> Tuple[bool, str]:
    """Cria uma subpasta pelo Windows e testa, pelo WSL, se dá para escrever nela.

    É exatamente o que a polar faz (pasta criada pelo Python, log escrito pelo
    WSL); em algumas pastas do Windows, como ``AppData``, o WSL entra na pasta
    mas não consegue criar arquivos nela.
    """
    probe = Path(path) / f"_teste_{os.getpid()}"
    try:
        probe.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"não deu para criar {probe}: {exc}"
    if launcher != "wsl":
        shutil.rmtree(probe, ignore_errors=True)
        return True, ""
    cmd = f"cd '{to_wsl_path(probe)}' && touch log.teste && echo OK"
    try:
        out = _run(_shell(cmd, launcher), 60)
        ok = out.returncode == 0 and "OK" in out.stdout
        why = (out.stdout + out.stderr).strip()[-200:]
    except Exception as exc:  # noqa: BLE001
        ok, why = False, str(exc)
    shutil.rmtree(probe, ignore_errors=True)
    return ok, "" if ok else why


def case_directory(workdir: Path | str, launcher: str = "native",
                   message: Callable[[str], None] = lambda _m: None) -> Path:
    """Pasta dos casos que o OpenFOAM aceita e onde o WSL consegue escrever.

    Ordem: ``workdir``; no Windows, a pasta pessoal do Linux do WSL
    (``~/foilguard_openfoam``, que também é mais rápida para o OpenFOAM);
    ``C:/FoilGuardStudio/openfoam``; a pasta local de dados do usuário; a
    pasta pessoal; a pasta temporária. Cada uma é testada antes de ser usada.
    """
    wanted = Path(workdir)
    candidates: List[Path] = [wanted.resolve() if not str(wanted).startswith("\\\\") else wanted]
    if is_windows():
        home = wsl_home_unc(launcher)
        if home is not None:
            candidates.append(home / "foilguard_openfoam")
        candidates.append(Path("C:/FoilGuardStudio/openfoam"))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "FoilGuardStudio" / "openfoam")
    candidates.append(Path.home() / "foilguard_openfoam")
    candidates.append(Path(tempfile.gettempdir()) / "foilguard_openfoam")
    for i, cand in enumerate(candidates):
        if not foam_path_ok(cand):
            if i == 0:
                message(f"A pasta {cand} tem espaço ou caractere que o OpenFOAM não aceita "
                        "no caminho.")
            continue
        ok, why = wsl_can_write(cand, launcher)
        if ok:
            if i > 0:
                message(f"Casos do OpenFOAM em {cand}.")
            return cand
        message(f"O OpenFOAM não consegue escrever em {cand} ({why}); tentando outra pasta.")
    raise RuntimeError("Nenhuma pasta utilizável para os casos do OpenFOAM; defina "
                       "flow.openfoam_workdir com um caminho sem espaços (ex.: C:/openfoam_casos).")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)[:80] or "perfil"


def save_polar(points: Sequence[PolarPoint], name: str, reynolds: float, folder: Path | str,
               model: str = "kOmegaSSTLM", include_unconverged: bool = False) -> Optional[Path]:
    """Grava ``coef_<perfil>_Re<Re>.txt`` no formato que a seleção importa.

    Devolve ``None`` (e não grava nada) se nenhum ângulo deu resultado utilizável.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"coef_{_safe(name)}_Re{int(round(reynolds))}.txt"
    ok = [p for p in points if np.isfinite(p.cl) and (include_unconverged or p.status in ("convergiu", "média estável", "limite de iterações"))]
    if not ok:
        return None
    lines = [
        f"# OpenFOAM simpleFoam {model}, Re = {reynolds:.0f}, perfil {name}",
        "# status: " + "; ".join(f"{p.alpha:g}:{p.status}" for p in points),
        "alpha CL CD CDp CM CL_std",
    ]
    lines += [f"{p.alpha:.3f} {p.cl:.6f} {p.cd:.6f} nan {p.cm:.6f} {p.cl_std:.6f}" for p in ok]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Campos e exportação do cenário
# --------------------------------------------------------------------------- #


def latest_time_dir(case: Path) -> Optional[Path]:
    """Último instante gravado com ``p`` e ``U``."""
    best = None
    for d in Path(case).iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if t > 0 and (d / "p").is_file() and (d / "U").is_file() and (best is None or t > best[0]):
            best = (t, d)
    return best[1] if best else None


def rans_fields(case: Path, time_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Campos do caso na malha estruturada: nós ``X``, ``Y`` ``(nj+1, ni+1)`` e
    ``speed`` (|U|/U∞), ``cp`` e ``vorticity`` (ω·c/U∞) por célula ``(nj, ni)``,
    mais o contorno do perfil (``wall_x``, ``wall_y``)."""
    case = Path(case)
    geo = np.load(case / "constant" / "wall_geometry.npz")
    if "nodes" not in geo.files:
        raise ValueError("malha gerada por uma versão anterior (sem os nós); rode a polar de novo")
    nodes = geo["nodes"]
    ni, nj = int(geo["ni"]), int(geo["nj"])
    time_dir = time_dir or latest_time_dir(case)
    if time_dir is None:
        raise FileNotFoundError(f"nenhum instante gravado em {case}")
    U = _read_internal_field(time_dir / "U")[:, :2].reshape(nj, ni, 2)
    p = _read_internal_field(time_dir / "p").reshape(nj, ni)
    X, Y = nodes[..., 0].T, nodes[..., 1].T
    xc = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:] + X[1:, 1:])
    yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:])
    # Gradiente em coordenadas curvilíneas (eixo 0 = η/j, eixo 1 = ξ/i).
    x_e, x_x = np.gradient(xc)
    y_e, y_x = np.gradient(yc)
    jac = x_x * y_e - x_e * y_x
    jac = np.where(np.abs(jac) < 1e-14, 1e-14, jac)

    def ddx(f):
        f_e, f_x = np.gradient(f)
        return (f_x * y_e - f_e * y_x) / jac

    def ddy(f):
        f_e, f_x = np.gradient(f)
        return (-f_x * x_e + f_e * x_x) / jac

    u, v = U[..., 0], U[..., 1]
    n_lw, i_te = int(geo["n_lw"]), int(geo["i_te_up"])
    wall = nodes[n_lw:i_te + 1, 0]
    return {"X": X, "Y": Y, "speed": np.hypot(u, v), "cp": 2.0 * p,
            "vorticity": ddx(v) - ddy(u), "wall_x": wall[:, 0], "wall_y": wall[:, 1],
            "time": float(time_dir.name)}


def build_rans_fields_figure(case: Path, alpha: float, title: str = "",
                             window=(-0.6, 1.9, -0.75, 0.75)):
    """Figura com |U|/U∞, Cp e vorticidade de um ângulo (matplotlib ``Figure``)."""
    from matplotlib.figure import Figure

    f = rans_fields(case)
    fig = Figure(figsize=(15, 4.0), dpi=100)
    axes = fig.subplots(1, 3)
    vort = f["vorticity"]
    X, Y = f["X"], f["Y"]
    inside = ((X[:-1, :-1] > window[0]) & (X[:-1, :-1] < window[1])
              & (Y[:-1, :-1] > window[2]) & (Y[:-1, :-1] < window[3]))
    # Escala fixa: a camada limite chega a |ω| ~ 10², e um limite por
    # percentil escondia a esteira e a camada cisalhante.
    vlim = 20.0
    cp = f["cp"]
    cplo = float(np.nanpercentile(cp[inside], 1)) if inside.any() else -3.0
    cphi = float(np.nanmax(cp[inside])) if inside.any() else 1.0
    panels = (
        ("|U| / U∞", f["speed"], "cividis", 0.0, float(np.nanpercentile(f["speed"][inside], 99.5))
         if inside.any() else 2.0),
        ("Cp", cp, "PuOr_r", cplo, cphi),
        ("vorticidade ω·c/U∞", vort, "BrBG", -vlim, vlim),
    )
    from matplotlib.colors import TwoSlopeNorm

    for k, (ax, (label, data, cmap, lo, hi)) in enumerate(zip(axes, panels)):
        if k == 1 and lo < 0 < hi:
            norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)   # Cp = 0 no branco
            im = ax.pcolormesh(X, Y, data, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        else:
            im = ax.pcolormesh(X, Y, data, cmap=cmap, vmin=lo, vmax=hi, shading="flat",
                               rasterized=True)
        ax.fill(f["wall_x"], f["wall_y"], color="#444444", zorder=3)
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[2], window[3])
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("x/c")
        fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02, extend="both" if k == 2 else "neither")
    axes[0].set_ylabel("y/c")
    fig.suptitle(f"{title}  α = {alpha:+.1f}°  (iteração {int(f['time'])}; escoamento entrando "
                 f"a {alpha:+.1f}° em relação à corda)", fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12, wspace=0.18)
    return fig


def export_case(case: Path, dest: Path, alpha: float, title: str = "") -> Path:
    """Guarda o cenário de um ângulo para análise: malha, ajustes, ``0`` e o
    último instante, o log, um ``case.foam`` (para abrir no ParaView) e
    ``campos.png`` com velocidade, pressão e vorticidade."""
    case, dest = Path(case), Path(dest)
    if case.resolve() != dest.resolve():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(case / "constant", dest / "constant")
        shutil.copytree(case / "system", dest / "system")
        if (case / "0").is_dir():
            shutil.copytree(case / "0", dest / "0")
        last = latest_time_dir(case)
        if last is not None:
            shutil.copytree(last, dest / last.name)
        for name in ("log.simpleFoam",):
            if (case / name).is_file():
                shutil.copy2(case / name, dest / name)
    (dest / "case.foam").write_text("", encoding="utf-8")
    try:
        fig = build_rans_fields_figure(dest, alpha, title)
        fig.savefig(dest / "campos.png", dpi=130)
    except Exception as exc:  # noqa: BLE001 - a figura não invalida o ponto
        (dest / "campos_erro.txt").write_text(str(exc), encoding="utf-8")
    return dest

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
import shutil
import subprocess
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
             mid=mid, normal=nrm * depth, centre=quad_c, depth=depth)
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
    write_interval: int = 200               # campos gravados a cada N iterações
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
        "timeFormat      general;\ntimePrecision   6;\nrunTimeModifiable false;\n\n"
        + functions)
    (case / "system" / "fvSchemes").write_text(
        _foam_header("dictionary", "fvSchemes", "system") +
        "ddtSchemes { default steadyState; }\n"
        "gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }\n"
        "divSchemes\n{\n    default none;\n    div(phi,U) bounded Gauss linearUpwind grad(U);\n"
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
        "    \"(U|k|omega|ReThetat|gammaInt)\"\n    {\n        solver smoothSolver;\n"
        "        smoother symGaussSeidel;\n        tolerance 1e-9;\n        relTol 0.1;\n    }\n}\n\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent yes;\n"
        "    residualControl\n    {\n        p 1e-6;\n        U 1e-7;\n"
        "        \"(k|omega|ReThetat|gammaInt)\" 1e-6;\n    }\n}\n\n"
        "relaxationFactors\n{\n    equations\n    {\n        U 0.8;\n        \".*\" 0.6;\n    }\n}\n")


# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #


def is_windows() -> bool:
    return platform.system() == "Windows"


def to_wsl_path(path: Path | str) -> str:
    """``C:\\Users\\x`` → ``/mnt/c/Users/x``."""
    raw = str(path)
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


def run_solver(case: Path, launcher: str, bashrc: str, timeout: float = 7200.0,
               cancelled: Callable[[], bool] = lambda: False) -> int:
    """Roda o ``simpleFoam`` no caso (log em ``log.simpleFoam``)."""
    path = to_wsl_path(case) if launcher == "wsl" else str(Path(case).resolve())
    cmd = f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' && simpleFoam > log.simpleFoam 2>&1"
    proc = subprocess.Popen(_shell(cmd, launcher), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    t0 = time.time()
    while proc.poll() is None:
        if cancelled() or time.time() - t0 > timeout:
            proc.kill()
            return -1
        time.sleep(1.0)
    return proc.returncode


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
) -> List[PolarPoint]:
    """Roda a polar RANS: uma malha, um caso por ângulo, ``workers`` em paralelo."""
    cs = case_settings or CaseSettings()
    ms = mesh_settings or MeshSettings()
    launcher = resolve_launcher(launcher)
    rc = find_bashrc(launcher, bashrc)
    root = Path(workdir) / f"{_safe(name)}_Re{int(round(cs.reynolds))}"
    root.mkdir(parents=True, exist_ok=True)
    nodes, info = c_grid(x, y, cs.reynolds, ms)
    mesh_case = root / "_malha"
    stats = write_polymesh(nodes, info, mesh_case)
    message(f"Malha em C: {stats['cells']:,} células, 1ª célula {info['first_cell']:.2e} c "
            f"(y⁺≈{ms.y_plus:g}), crescimento {info['growth']:.3f}.")

    def one(alpha: float) -> PolarPoint:
        point = PolarPoint(alpha=float(alpha))
        if cancelled():
            point.status = "cancelado"
            return point
        case = root / f"a{alpha:+06.2f}"
        if case.exists():
            shutil.rmtree(case, ignore_errors=True)
        shutil.copytree(mesh_case / "constant" / "polyMesh", case / "constant" / "polyMesh")
        shutil.copy2(mesh_case / "constant" / "wall_geometry.npz", case / "constant" / "wall_geometry.npz")
        write_case(case, alpha, cs)
        message(f"α = {alpha:+.1f}°: simpleFoam ({cs.model}, {cs.iterations} iterações máx.)…")
        code = run_solver(case, launcher, rc, cancelled=cancelled)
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
            message(f"α = {alpha:+.1f}°: {point.status}. Veja {case / 'log.simpleFoam'}")
            return point
        point.cl, point.cd, point.cm, point.cl_std, point.iterations = cl, cd, cm, std, n
        converged_at = solver_converged(case)
        if not np.isfinite(cl):
            point.status = "falhou"
        elif std > max(0.005, 0.02 * abs(cl)):
            point.status = "oscilante"
        elif converged_at is not None or n < cs.iterations:
            point.status = "convergiu"
        else:
            point.status = "limite de iterações"
        message(f"α = {alpha:+.1f}°: CL = {cl:.4f}, CD = {cd:.5f}, CM = {cm:.4f} ({point.status})")
        return point

    with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as pool:
        results = list(pool.map(one, list(alphas)))
    return sorted(results, key=lambda p: p.alpha)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)[:80] or "perfil"


def save_polar(points: Sequence[PolarPoint], name: str, reynolds: float, folder: Path | str,
               model: str = "kOmegaSSTLM", include_unconverged: bool = False) -> Path:
    """Grava ``coef_<perfil>_Re<Re>.txt`` no formato que a seleção importa."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"coef_{_safe(name)}_Re{int(round(reynolds))}.txt"
    ok = [p for p in points if np.isfinite(p.cl) and (include_unconverged or p.status in ("convergiu", "limite de iterações"))]
    lines = [
        f"# OpenFOAM simpleFoam {model}, Re = {reynolds:.0f}, perfil {name}",
        "# status: " + "; ".join(f"{p.alpha:g}:{p.status}" for p in points),
        "alpha CL CD CDp CM CL_std",
    ]
    lines += [f"{p.alpha:.3f} {p.cl:.6f} {p.cd:.6f} nan {p.cm:.6f} {p.cl_std:.6f}" for p in ok]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

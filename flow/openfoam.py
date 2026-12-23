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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
        n_wake: Células ao longo da esteira, de cada lado do corte (0 = pela
            taxa de crescimento ``wake_growth``).
        n_normal: Células na direção normal (0 = pela taxa de crescimento
            ``growth_rate``).
        radius: Raio do domínio em cordas (centro no bordo de fuga).
        wake_length: Comprimento da esteira após o bordo de fuga [cordas]
            (0 = igual ao raio).
        y_plus: y⁺ alvo da primeira célula.
        growth_rate: Razão entre células vizinhas na direção normal, a partir
            da parede.
        wake_growth: Razão entre células vizinhas ao longo da esteira.
        refine_x0, refine_x1, refine_factor: Região da corda (x/c) onde a
            transição e a bolha laminar costumam ficar, com ``refine_factor``
            vezes mais pontos por comprimento que o resto da superfície.
    """

    n_surface: int = 160
    n_wake: int = 0
    n_normal: int = 0
    radius: float = 30.0
    wake_length: float = 0.0
    y_plus: float = 1.0
    growth_rate: float = 1.08
    wake_growth: float = 1.08
    #: Suavização do crescimento ao longo da esteira: a razão entre células
    #: vizinhas sobe de 1 (junto ao bordo de fuga, com o espaçamento da
    #: superfície) até ``wake_growth`` ao longo desta fração das células da
    #: esteira, em vez de começar já em ``wake_growth``. Sem saltos de
    #: tamanho onde a esteira e o descolamento do bordo de fuga são
    #: resolvidos (perfis muito arqueados, como S1223 e FX 63-137, divergiam
    #: ali). 0 = crescimento geométrico constante (versões anteriores).
    wake_ramp: float = 0.35
    refine_x0: float = 0.05
    refine_x1: float = 0.80
    refine_factor: float = 2.0
    #: Módulo da tangente normal na parede nas curvas de Hermite [cordas].
    wall_tangent: float = 3.0
    #: Crescimento da 1ª célula ao longo do corte da esteira (por corda de
    #: distância ao bordo de fuga). 0 = y⁺ da parede no corte inteiro.
    wake_cell_spread: float = 0.0
    #: Suavização longe da parede (iterações; 0 desliga) e a partir de quantas
    #: cordas da parede ela começa.
    smoothing_iterations: int = 300
    smoothing_start: float = 0.15
    #: Limites de qualidade (o caso é marcado como reprovado acima deles).
    max_non_orthogonality: float = 70.0      # graus
    max_skewness: float = 0.85               # assimetria equiangular (0 = ideal)
    #: Na camada limite com y⁺ ≈ 1 e ao longo do corte da esteira razões de
    #: 10³–10⁴ são normais (gradientes só na normal); o limite pega exageros.
    max_aspect_ratio: float = 50000.0
    max_growth: float = 1.30                 # razão entre células vizinhas
    #: Não roda a polar se a malha reprovar nos limites acima.
    block_on_quality: bool = False

    def scaled(self, r: float) -> "MeshSettings":
        """Malha refinada por ``r`` em cada direção (estudo de convergência).

        Número de células ×r em cada direção e primeira célula ÷r, como pede o
        refinamento sistemático (Celik et al., 2008).
        """
        from dataclasses import replace as _replace

        base = resolve_counts(self)
        return _replace(self, n_surface=max(int(round(base["n_surface"] * r)), 10),
                        n_wake=max(int(round(base["n_wake"] * r)), 5),
                        n_normal=max(int(round(base["n_normal"] * r)), 10),
                        y_plus=self.y_plus / r)


#: Reynolds de referência das contagens automáticas (resolve_counts).
_REF_RE = 200_000.0


def resolve_counts(s: "MeshSettings", reynolds: float = _REF_RE) -> Dict[str, int]:
    """Números de células efetivos (os automáticos calculados pelas taxas)."""
    h1 = first_cell_height(reynolds, s.y_plus)
    n_normal = int(s.n_normal) or normal_cells_for_growth(h1, s.growth_rate, s.wall_tangent)
    L = s.wake_length or s.radius
    if int(s.n_wake):
        n_wake = int(s.n_wake)
    else:
        n_wake = wake_cells_for_growth(_surface_te_spacing(s.n_surface), L, s.wake_growth,
                                       getattr(s, "wake_ramp", 0.0))
    return {"n_surface": int(s.n_surface), "n_wake": max(n_wake, 5), "n_normal": max(n_normal, 10)}


def _wake_ratios(n: int, g: float, ramp: float) -> np.ndarray:
    """Razões entre células vizinhas da esteira: sobem de 1 a ``g`` (curva
    suave, sem quina) ao longo de ``ramp·n`` células e ficam em ``g``."""
    k = np.arange(n, dtype=float)
    m = max(ramp * n, 1e-9)
    t = np.clip(k / m, 0.0, 1.0) if ramp > 0 else np.ones(n)
    return 1.0 + (g - 1.0) * t * t * (3.0 - 2.0 * t)


def wake_steps(dx0: float, length: float, n: int, ramp: float = 0.0) -> np.ndarray:
    """Tamanhos das ``n`` células da esteira, a 1ª ``dx0``, somando ``length``."""
    n = max(int(n), 1)
    if dx0 * n >= length:
        return np.full(n, length / n)

    def total(g: float) -> float:
        return float(dx0 * np.cumprod(np.concatenate([[1.0], _wake_ratios(n - 1, g, ramp)])).sum())

    lo, hi = 1.0, 1.5
    while total(hi) < length:
        hi = 1.0 + 2.0 * (hi - 1.0)
        if hi > 50:
            break
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if total(mid) < length:
            lo = mid
        else:
            hi = mid
    g = 0.5 * (lo + hi)
    steps = dx0 * np.cumprod(np.concatenate([[1.0], _wake_ratios(n - 1, g, ramp)]))
    return steps * (length / steps.sum())


def wake_cells_for_growth(dx0: float, length: float, growth: float, ramp: float = 0.0) -> int:
    """Células da esteira para chegar a ``length`` com razão máxima ``growth``."""
    g = max(float(growth), 1.0001)
    n = int(math.ceil(math.log(1.0 + (g - 1.0) * length / dx0) / math.log(g)))
    if ramp <= 0:
        return n
    # A rampa gasta células com razão < g: acrescenta até a soma alcançar o comprimento.
    for _ in range(2000):
        steps = dx0 * np.cumprod(np.concatenate([[1.0], _wake_ratios(n - 1, g, ramp)]))
        if steps.sum() >= length:
            return n
        n += 1
    return n


def normal_cells_for_growth(h1: float, growth: float, wall_tangent: float = 3.0) -> int:
    """Células na normal para crescer de ``h1`` até o contorno externo à razão dada."""
    g = max(float(growth), 1.0001)
    first = h1 / wall_tangent
    return int(math.ceil(math.log(1.0 + (g - 1.0) / first) / math.log(g)))


def _surface_te_spacing(n: int) -> float:
    """Espaçamento no bordo de fuga (em corda) para estimar a esteira."""
    sig = surface_distribution(n)
    return float(sig[-1] - sig[-2]) * 1.02


def _invert_growth(count_fn: Callable[[float], int], target: int) -> float:
    """Razão de crescimento que dá ``target`` células (``count_fn`` decrescente)."""
    lo, hi = 1.0005, 1.6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if count_fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def settings_for_cells(base: "MeshSettings", target_cells: int, reynolds: float) -> "MeshSettings":
    """Malha com nº de elementos perto de ``target_cells``.

    Mantém y⁺, domínio, refino e limites de ``base`` e escala as três direções
    na mesma proporção (superfície, esteira e normal ×r): a forma das células
    fica parecida e só a resolução muda. O resultado sai como células na
    superfície + razões de crescimento (normal e esteira), os campos da tela.
    """
    from dataclasses import replace as _replace

    ref = resolve_counts(base, reynolds)
    h1 = first_cell_height(reynolds, base.y_plus)
    L = base.wake_length or base.radius

    def build(r: float) -> "MeshSettings":
        ns = max(int(round(ref["n_surface"] * r)), 20)
        nn = max(int(round(ref["n_normal"] * r)), 20)
        nw = max(int(round(ref["n_wake"] * r)), 8)
        g_n = _invert_growth(lambda g: normal_cells_for_growth(h1, g, base.wall_tangent), nn)
        dx0 = _surface_te_spacing(ns)
        g_w = _invert_growth(lambda g: wake_cells_for_growth(dx0, L, g, base.wake_ramp), nw)
        return _replace(base, n_surface=ns, n_normal=0, n_wake=0, growth_rate=g_n, wake_growth=g_w)

    lo, hi = 0.2, 5.0
    best = build(1.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cand = build(mid)
        c = mesh_counts(cand, reynolds)["cells"]
        best = cand if abs(c - target_cells) < abs(mesh_counts(best, reynolds)["cells"] - target_cells) else best
        if c < target_cells:
            lo = mid
        else:
            hi = mid
    return best


def mesh_counts(settings: "MeshSettings", reynolds: float) -> Dict[str, float]:
    """Resumo rápido para a interface: células, 1ª célula e contagens."""
    c = resolve_counts(settings, reynolds)
    ni = 2 * c["n_surface"] + 2 * c["n_wake"]
    return {**c, "cells": ni * c["n_normal"], "first_cell": first_cell_height(reynolds, settings.y_plus)}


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


#: Espaçamento relativo no bordo de ataque e no de fuga (1 = o do meio da corda).
_LE_SPACING = 0.10
_TE_SPACING = 0.40


def _spacing_weight(sig: np.ndarray) -> np.ndarray:
    """Tamanho relativo das células ao longo do arco (0 = BA, 1 = BF), suave."""
    return (1.0 - (1.0 - _LE_SPACING) * np.cos(0.5 * np.pi * sig) ** 4
            - (1.0 - _TE_SPACING) * np.sin(0.5 * np.pi * sig) ** 8)


def surface_distribution(n: int, x0: float = 0.05, x1: float = 0.8, factor: float = 1.0,
                         x_of_sigma: Optional[np.ndarray] = None) -> np.ndarray:
    """Frações de comprimento de arco (n+1 pontos, BA → BF) de uma face.

    O tamanho das células segue :func:`_spacing_weight` (pequeno no bordo de
    ataque, médio no de fuga, sem saltos) e, na faixa ``x/c`` em ``[x0, x1]``,
    é dividido por ``factor`` com bordas suaves: é onde a transição e a bolha
    laminar costumam ficar. ``x_of_sigma`` dá x/c ao longo de uma malha fina
    de arco uniforme (padrão: x = fração de arco).
    """
    sf = np.linspace(0.0, 1.0, 4001)
    xf = sf if x_of_sigma is None else np.interp(sf, np.linspace(0.0, 1.0, len(x_of_sigma)), x_of_sigma)
    dens = 1.0 / _spacing_weight(sf)
    if factor > 1.0 and x1 > x0:
        # Bordas suaves (≈ 0,1 c): uma troca brusca de densidade vira um salto
        # de tamanho entre células vizinhas na superfície.
        w = 0.1
        box = (1.0 / (1.0 + np.exp(-(xf - x0) / (0.25 * w)))) * (1.0 / (1.0 + np.exp((xf - x1) / (0.25 * w))))
        dens = dens * (1.0 + (factor - 1.0) * box)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(sf))])
    cdf /= cdf[-1]
    out = np.interp(np.linspace(0.0, 1.0, n + 1), cdf, sf)
    out[0], out[-1] = 0.0, 1.0
    return out


def _surfaces(x: np.ndarray, y: np.ndarray, n: int,
              settings: Optional["MeshSettings"] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Extradorso e intradorso reamostrados (BA → BF, ``(n+1, 2)`` cada), com
    bordo de fuga fechado.

    O contorno vira uma interpolação de Akima paramétrica (no comprimento de corda
    acumulado) e cada face é distribuída pelo comprimento de arco dessa
    spline. Assim o espaçamento é suave mesmo quando o arquivo tem poucos
    pontos ou um salto perto do bordo de ataque (antes, um .dat com 0,018 c
    entre dois pontos do BA virava uma célula 4,7× maior que a vizinha).
    """
    from scipy.interpolate import Akima1DInterpolator

    from flow.panel import _clean_contour

    x, y = _clean_contour(x, y)
    span = x.max() - x.min()
    x = (x - x.min()) / span
    y = y / span
    pts = np.column_stack([x, y])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    pts = pts[keep]
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    # Akima: suave como a cúbica, mas local, sem oscilar quando o arquivo tem
    # um ponto torto (a spline cúbica global criava ondas de 0,005 c).
    sx, sy = Akima1DInterpolator(t, pts[:, 0]), Akima1DInterpolator(t, pts[:, 1])
    tf = np.linspace(0.0, t[-1], 40001)
    fx, fy = sx(tf), sy(tf)
    k_le = int(np.argmin(fx))
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(fx), np.diff(fy)))])
    s = settings

    def side(idx: np.ndarray) -> np.ndarray:
        a = arc[idx] - arc[idx[0]]
        a = np.abs(a)
        L = a[-1]
        sig_f = np.linspace(0.0, 1.0, 2001)
        xs_f = np.interp(sig_f * L, a, fx[idx])
        xs_f = np.clip((xs_f - fx[k_le]) / max(1.0 - fx[k_le], 1e-9), 0.0, 1.0)
        sig = (surface_distribution(n, s.refine_x0, s.refine_x1, s.refine_factor, xs_f) if s
               else surface_distribution(n, x_of_sigma=xs_f))
        return np.column_stack([np.interp(sig * L, a, fx[idx]), np.interp(sig * L, a, fy[idx])])

    # O contorno vai do BF superior ao BA e volta pelo intradorso.
    up = side(np.arange(k_le, -1, -1))
    lo = side(np.arange(k_le, len(tf)))
    up[0] = lo[0] = (fx[k_le], fy[k_le])
    # Normaliza de novo: BA em x = 0, BF em x = 1.
    x_le = fx[k_le]
    sc = 1.0 / max(max(up[-1, 0], lo[-1, 0]) - x_le, 1e-9)
    for arr in (up, lo):
        arr[:, 0] = (arr[:, 0] - x_le) * sc
        arr[:, 1] *= sc
    up[-1, 0] = lo[-1, 0] = 1.0
    # Fecha o bordo de fuga no ponto médio, distribuindo a correção no último 1%.
    gap = up[-1, 1] - lo[-1, 1]
    up[:, 1] -= 0.5 * gap * np.clip((up[:, 0] - 0.99) / 0.01, 0.0, 1.0)
    lo[:, 1] += 0.5 * gap * np.clip((lo[:, 0] - 0.99) / 0.01, 0.0, 1.0)
    return up, lo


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
    from dataclasses import replace as _replace

    s0 = settings or MeshSettings()
    counts = resolve_counts(s0, reynolds)
    wake_len = float(s0.wake_length or s0.radius)
    s = _replace(s0, n_wake=counts["n_wake"], n_normal=counts["n_normal"], wake_length=wake_len)
    up_s, lo_s = _surfaces(x, y, s.n_surface, s)
    te = np.array([1.0, up_s[-1, 1]])
    h1 = first_cell_height(reynolds, s.y_plus)

    # Esteira: primeiro espaçamento igual ao último do perfil, crescendo.
    dx0 = 0.5 * (float(np.linalg.norm(up_s[-1] - up_s[-2])) + float(np.linalg.norm(lo_s[-1] - lo_s[-2])))
    steps = wake_steps(dx0, s.wake_length, s.n_wake, s.wake_ramp)
    r_w = float(np.max(steps[1:] / steps[:-1])) if len(steps) > 1 else 1.0
    xw = 1.0 + np.cumsum(steps)
    xw = np.concatenate([[1.0], xw])                      # inclui o BF
    wake_y = te[1] * np.exp(-(xw - 1.0) * 3.0)             # leve alinhamento com a esteira

    lower_surf = lo_s[::-1]                                # BF → BA
    upper_surf = up_s[1:]                                  # BA(excl.) → BF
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
    seg = np.linalg.norm(np.diff(inner[i_te_low:i_te_up + 1], axis=0), axis=1)
    phi_arc = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()
    phi = 0.5 * phi_arc + 0.5 * np.linspace(0.0, 1.0, len(phi_arc))
    # Esteira externa: começa com o espaçamento do arco junto ao corte e
    # cresce geometricamente (uniforme dava um salto de ~2× nesse canto).
    d_arc = R * np.pi * float(phi[1] - phi[0])
    r_o = _geometric_ratio(min(d_arc, s.wake_length / s.n_wake), s.wake_length, s.n_wake)
    xo = 1.0 + np.cumsum(min(d_arc, s.wake_length / s.n_wake) * r_o ** np.arange(s.n_wake))
    xo *= (1.0 + s.wake_length) / xo[-1]
    outer[:n_lw] = np.column_stack([xo[::-1], np.full(n_lw, -R)])
    outer[i_te_up + 1:] = np.column_stack([xo, np.full(len(upper_wake), R)])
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

    def distribution(h: float) -> np.ndarray:
        r = _geometric_ratio(h / M, 1.0, s.n_normal)
        d = np.concatenate([[0.0], np.cumsum((h / M) * r ** np.arange(s.n_normal))])
        return d / d[-1]

    # A mesma distribuição em todas as linhas (inclusive no corte da esteira):
    # fazer a 1ª célula crescer ao longo do corte baixava a razão de aspecto,
    # mas o SIMPLE divergia nas primeiras 100 iterações.
    frac_i = np.tile(distribution(h1), (len(inner), 1))
    if s.wake_cell_spread > 0:
        # 1ª célula crescendo ao longo do corte da esteira (sem parede ali):
        # h = h1·(1 + k·d), d = distância ao BF, com transição suave.
        dist_te = np.clip(inner[:, 0] - 1.0, 0.0, None)
        in_wake = np.zeros(len(inner), bool)
        in_wake[:i_te_low] = True
        in_wake[i_te_up + 1:] = True
        cache: Dict[float, np.ndarray] = {}
        for i in np.where(in_wake)[0]:
            h = h1 * (1.0 + s.wake_cell_spread * dist_te[i])
            key = round(float(h), 12)
            if key not in cache:
                cache[key] = distribution(float(h))
            frac_i[i] = cache[key]
    L = np.linalg.norm(outer - inner, axis=1)[:, None]
    t_out = np.empty_like(outer)
    t_out[:n_lw] = (0.0, -1.0)
    t_out[i_te_up + 1:] = (0.0, 1.0)
    rad = outer[i_te_low:i_te_up + 1] - np.array([1.0, 0.0])
    t_out[i_te_low:i_te_up + 1] = rad / np.linalg.norm(rad, axis=1, keepdims=True)
    k_out = 1.0
    nodes = np.empty((ni + 1, s.n_normal + 1, 2))
    for j in range(s.n_normal + 1):
        t = frac_i[:, j][:, None]
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h01 = -2 * t ** 3 + 3 * t ** 2
        h10 = t ** 3 - 2 * t ** 2 + t
        h11 = t ** 3 - t ** 2
        nodes[:, j, :] = (h00 * inner + h01 * outer + h10 * M * normal
                          + h11 * k_out * L * t_out)
    if s.smoothing_iterations > 0:
        nodes = _smooth_far_field(nodes, s.smoothing_iterations, s.smoothing_start,
                                  (max(i_te_low - 40, 1), min(i_te_up + 40, ni - 1)))
    info = {
        "ni": ni, "nj": s.n_normal, "i_te_low": i_te_low, "i_te_up": i_te_up,
        "n_lower_wake": n_lw, "first_cell": h1, "growth": r_n,
        "n_surface": s.n_surface, "n_wake": s.n_wake, "n_normal": s.n_normal,
        "radius": s.radius, "wake_length": s.wake_length, "y_plus": s.y_plus,
        "wake_growth": r_w, "cells": ni * s.n_normal,
    }
    return nodes, info


def _smooth_far_field(nodes: np.ndarray, iterations: int, start: float,
                      band: Tuple[int, int]) -> np.ndarray:
    """Suavização laplaciana ao longo de ``i`` longe da parede.

    As curvas de Hermite do perfil e as retas da esteira crescem em ritmos
    diferentes e criam um degrau de tamanho de célula sobre a linha do bordo
    de fuga, longe da parede. O peso vai de 0 (até ``start`` cordas da parede,
    onde a ortogonalidade da camada limite manda) a 0,5 no contorno externo;
    parede, corte, contorno externo e saídas ficam fixos. Só as colunas da
    faixa ``band`` (em volta do perfil, com bordas suaves) são mexidas: na
    esteira o espaçamento cresce geometricamente e a média simples o
    estragaria.
    """
    P = nodes.copy()
    dist = np.linalg.norm(P - P[:, :1], axis=2).mean(axis=0)          # por j
    w = np.clip((dist - start) / max(dist[-1] - start, 1e-9), 0.0, 1.0)
    i0, i1 = band
    ii = np.arange(P.shape[0])
    edge = 20.0
    wi = np.clip(np.minimum(ii - i0, i1 - ii) / edge, 0.0, 1.0)
    wi = 0.5 - 0.5 * np.cos(np.pi * wi)
    w = 0.5 * (wi[1:-1, None] * (3 * w ** 2 - 2 * w ** 3)[None, 1:-1])[..., None]
    for _ in range(int(iterations)):
        avg = 0.5 * (P[:-2, 1:-1] + P[2:, 1:-1])
        P[1:-1, 1:-1] += w * (avg - P[1:-1, 1:-1])
    return P


def mesh_quality(nodes: np.ndarray, info: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Métricas de qualidade por célula da malha estruturada.

    * razão de aspecto: maior aresta / menor aresta;
    * assimetria equiangular: ``max((θmax−90)/90, (90−θmin)/90)``, 0 = quadrado;
    * não ortogonalidade [°]: ângulo entre a normal de cada face interna e o
      segmento que liga os centros das duas células (como no ``checkMesh``);
    * crescimento: razão entre os tamanhos de células vizinhas, em cada
      direção (sempre ≥ 1).

    Returns:
        ``{"aspect", "skewness", "non_ortho", "growth"}`` como matrizes
        ``(nj, ni)`` e ``"summary"`` com máximo, média e percentil 99 de cada.
    """
    P = np.asarray(nodes, float)                     # (ni+1, nj+1, 2)
    p00, p10, p11, p01 = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    e_b, e_r, e_t, e_l = p10 - p00, p11 - p10, p01 - p11, p00 - p01
    lens = np.stack([np.linalg.norm(e, axis=-1) for e in (e_b, e_r, e_t, e_l)])
    aspect = lens.max(axis=0) / np.maximum(lens.min(axis=0), 1e-300)

    def angle(u, v):
        c = np.sum(u * v, axis=-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-300)
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

    angs = np.stack([angle(-e_l, e_b), angle(-e_b, e_r), angle(-e_r, e_t), angle(-e_t, e_l)])
    skew = np.maximum((angs.max(axis=0) - 90.0) / 90.0, (90.0 - angs.min(axis=0)) / 90.0)

    cen = 0.25 * (p00 + p10 + p11 + p01)              # (ni, nj, 2)
    non = np.zeros(cen.shape[:2])
    # Faces na direção i (entre as células i e i+1).
    face = p11[:-1] - p10[:-1]
    nrm = np.stack([face[..., 1], -face[..., 0]], axis=-1)
    d = cen[1:] - cen[:-1]
    th = angle(nrm, d)
    th = np.minimum(th, 180.0 - th)
    non[:-1] = np.maximum(non[:-1], th)
    non[1:] = np.maximum(non[1:], th)
    # Faces na direção j.
    face = p11[:, :-1] - p01[:, :-1]
    nrm = np.stack([face[..., 1], -face[..., 0]], axis=-1)
    d = cen[:, 1:] - cen[:, :-1]
    th = angle(nrm, d)
    th = np.minimum(th, 180.0 - th)
    non[:, :-1] = np.maximum(non[:, :-1], th)
    non[:, 1:] = np.maximum(non[:, 1:], th)

    hi = 0.5 * (lens[0] + lens[2])                   # tamanho na direção i
    hj = 0.5 * (lens[1] + lens[3])                   # tamanho na direção j
    grow = np.ones(cen.shape[:2])
    ri = hi[1:] / np.maximum(hi[:-1], 1e-300)
    ri = np.maximum(ri, 1.0 / np.maximum(ri, 1e-300))
    grow[:-1] = np.maximum(grow[:-1], ri)
    rj = hj[:, 1:] / np.maximum(hj[:, :-1], 1e-300)
    rj = np.maximum(rj, 1.0 / np.maximum(rj, 1e-300))
    grow[:, :-1] = np.maximum(grow[:, :-1], rj)

    out = {"aspect": aspect.T, "skewness": skew.T, "non_ortho": non.T, "growth": grow.T}
    cen_t = np.transpose(cen, (1, 0, 2))
    summary = {}
    for k, v in out.items():
        vv = np.where(np.isfinite(v), v, -np.inf)
        j, i = np.unravel_index(int(np.argmax(vv)), v.shape)
        f = v[np.isfinite(v)]
        summary[k] = {"max": float(f.max()), "mean": float(f.mean()),
                      "p99": float(np.percentile(f, 99)),
                      "at": [float(cen_t[j, i, 0]), float(cen_t[j, i, 1])], "cell": [int(i), int(j)]}
    out["summary"] = summary
    return out


def quality_verdict(summary: Dict[str, Dict[str, float]], s: "MeshSettings") -> List[str]:
    """Problemas da malha em relação aos limites de ``MeshSettings``."""
    issues = []
    checks = (("non_ortho", s.max_non_orthogonality, "não ortogonalidade máx. {v:.1f}° > {lim:g}°"),
              ("skewness", s.max_skewness, "assimetria máx. {v:.3f} > {lim:g}"),
              ("aspect", s.max_aspect_ratio, "razão de aspecto máx. {v:.0f} > {lim:g}"),
              ("growth", s.max_growth, "crescimento máx. {v:.3f} > {lim:g}"))
    for key, lim, text in checks:
        v = summary.get(key, {}).get("max", 0.0)
        if v > lim:
            msg = text.format(v=v, lim=lim)
            at = summary[key].get("at")
            cell = summary[key].get("cell")
            if at:
                where = ""
                if cell and cell[1] == 0 and -0.05 < at[0] < 1.05:
                    where = ", junto à parede"
                msg += f" (em x/c = {at[0]:.3f}, y/c = {at[1]:.3f}{where})"
            issues.append(msg)
    if issues:
        issues.append("Se o problema está junto à parede, o .dat provavelmente tem um ponto torto "
                      "ou muito espaçado ali (veja em Ver malha e qualidade…); senão, aumente as "
                      "células ou suavize o crescimento.")
    return issues


def run_checkmesh(case: Path, launcher: str, bashrc: str, timeout: float = 600.0) -> Dict[str, object]:
    """Roda o ``checkMesh`` do OpenFOAM e lê os números principais."""
    path = _case_path(case, launcher)
    cmd = f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' && checkMesh > log.checkMesh 2>&1; exit 0"
    out: Dict[str, object] = {"ok": False}
    try:
        _run(_shell(cmd, launcher), timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        out["error"] = str(exc)
        return out
    log = Path(case) / "log.checkMesh"
    if not log.is_file():
        out["error"] = "checkMesh não gerou log"
        return out
    text = log.read_text(errors="replace")
    import re as _re

    def grab(pattern, cast=float):
        m = _re.search(pattern, text)
        if not m:
            return None
        try:
            return cast(m.group(1).rstrip("."))
        except ValueError:
            return None

    out.update({
        "cells": grab(r"cells:\s+(\d+)", int),
        "max_non_ortho": grab(r"Mesh non-orthogonality Max:\s*([-\d.eE+]+)"),
        "avg_non_ortho": grab(r"Mesh non-orthogonality Max:\s*[-\d.eE+]+\s+average:\s*([-\d.eE+]+)"),
        "max_skewness": grab(r"Max skewness =\s*([-\d.eE+]+)"),
        "max_aspect_ratio": grab(r"Max aspect ratio =\s*([-\d.eE+]+)"),
        "min_volume": grab(r"Min volume =\s*([-\d.eE+]+)"),
        "failed_checks": grab(r"Failed\s+(\d+)\s+mesh checks", int) or 0,
        "ok": "Mesh OK" in text,
    })
    # O checkMesh acusa razão de aspecto > 1000, que é normal com y⁺ ≈ 1:
    # se essa é a única falha, a malha é considerada aprovada (com aviso).
    failures = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("***")]
    out["failures"] = failures
    out["aspect_only"] = bool(failures) and all("aspect ratio" in f for f in failures)
    if out["aspect_only"]:
        out["ok"] = True
    return out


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
    iterations: int = 6000
    average_window: int = 1000              # iterações finais promediadas
    write_interval: int = 50                # campos gravados (e CL/CD/CM amostrados) a cada N iterações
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
    #: ``None`` = automático: ligado quando a instalação suporta (v2012 ou mais
    #: nova da openfoam.com), com CL, CD e CM a cada iteração.
    function_objects: Optional[bool] = None
    #: Núcleos por ângulo (MPI: decomposePar + mpirun). 1 = serial.
    procs: int = 1
    #: ``turbulence_intensity`` é o valor que deve chegar ao bordo de ataque:
    #: a entrada recebe k e ω maiores, calculados pelo decaimento do k-ω SST
    #: no escoamento livre (sem isso a Tu cai para uma fração do pedido).
    tu_at_leading_edge: bool = True
    #: Esquemas de convecção de k, ω, Reθt e γ: ``"second"`` (linearUpwind /
    #: limitedLinear) ou ``"first"`` (upwind). Se a 2ª ordem divergir, o
    #: ângulo é repetido em 1ª ordem.
    turbulence_schemes: str = "second"
    #: Resíduos-alvo (escalados, iniciais) do ``residualControl``.
    residual_p: float = 1e-6
    residual_u: float = 1e-7
    residual_turbulence: float = 1e-6
    #: Tolerância da média de CM na parada automática (relativa).
    stop_tol_cm: float = 0.05
    #: URANS (pimpleFoam) nos ângulos que terminarem oscilantes: parte da
    #: solução permanente e promedia a 2ª metade do tempo simulado.
    #: Desligado por padrão: com y⁺ ≈ 1 o Courant obriga a Δt ~10⁻³ c/U e o
    #: URANS de um ângulo leva horas num PC; use nos poucos ângulos perto do estol.
    urans_on_oscillation: bool = False
    urans_dt: float = 0.005                 # passo de tempo máximo [c/U]
    urans_flow_throughs: float = 15.0       # tempo total [c/U]
    urans_sample: float = 0.1               # amostragem de CL/CD [c/U]
    #: Correctores externos do PIMPLE por passo. 1 = modo PISO (sem
    #: relaxação), estável só com Courant ≲ 1; mais de 1 permite Courant maior,
    #: mas cada passo custa proporcionalmente mais.
    urans_outer_correctors: int = 1
    #: Courant máximo: o passo de tempo se ajusta para não passar dele.
    urans_max_courant: float = 1.0
    #: Em que ângulos rodar o URANS: ``""`` segue ``urans_on_oscillation``
    #: (compatibilidade); ``off``; ``oscilantes``; ``listados`` (os de
    #: ``urans_alphas``); ``todos``.
    urans_mode: str = ""
    urans_alphas: Tuple[float, ...] = ()
    #: Esquema temporal: ``backward`` (2ª ordem, padrão) ou ``Euler`` (1ª).
    urans_time_scheme: str = "backward"
    #: Parada estatística: para quando as médias de CL e CD nas duas últimas
    #: janelas (max(2 c/U, 3 períodos)) diferirem menos que as tolerâncias.
    urans_auto_stop: bool = True
    urans_min_time: float = 6.0             # tempo mínimo antes de parar [c/U]
    urans_stop_tol_cl: float = 0.005        # |ΔCL| absoluto entre janelas
    urans_stop_tol_cd: float = 0.02         # |ΔCD|/CD entre janelas
    #: Algoritmo do permanente: ``auto`` (SIMPLEC; se divergir, SIMPLE clássico;
    #: malhas acima de ~90 mil elementos já começam no clássico), ``simplec``
    #: ou ``simple`` (clássico, com p relaxado).
    algorithm: str = "auto"
    #: Fatores de sub-relaxação (0 a 1; menor = mais amortecido e mais lento).
    #: ``relax_p`` só vale no SIMPLE clássico: no SIMPLEC a pressão não é relaxada.
    relax_p: float = 0.3
    relax_u: float = 0.8
    relax_turbulence: float = 0.6           # k e ω
    relax_transition: float = 0.6           # Reθt e γ (modelo kOmegaSSTLM)
    #: Arranque suave de um ângulo que parte do zero (potencial ou campo
    #: uniforme): nas primeiras ``ramp_iterations`` iterações tudo em upwind
    #: (1ª ordem, inclusive U) e SIMPLE clássico com ``ramp_relax`` (U, p,
    #: k/ω, Reθt/γ); depois o programa troca, com o solver rodando, para os
    #: esquemas de 2ª ordem e os fatores escolhidos. 0 desliga.
    ramp_iterations: int = 500
    ramp_relax: Tuple[float, float, float, float] = (0.55, 0.25, 0.5, 0.45)
    #: Idem para um ângulo que parte da solução de um vizinho (normalmente 0:
    #: o campo já está assentado).
    warm_ramp_iterations: int = 0
    #: Continuação: cada ângulo parte dos campos convergidos (U, p, k, ω,
    #: Reθt, γ, νt) do vizinho mais próximo, mudando só a direção do
    #: escoamento livre no contorno. O 1º ângulo (o mais perto de
    #: ``start_alpha``, de preferência entre +2° e +5°, onde o escoamento é
    #: colado) parte do zero com o arranque suave; a fila anda dele para cima
    #: e para baixo. Também vale para ângulos acrescentados depois: partem do
    #: vizinho já convergido na mesma malha.
    continuation: bool = True
    start_alpha: float = 3.0
    #: Distância máxima [°] até o vizinho usado como partida.
    warm_max_gap: float = 4.0
    #: Interromper cedo um ângulo que entrou num ciclo oscilatório forte
    #: (depois do arranque e de ``oscillation_check`` iterações) e tentar uma
    #: vez de novo, partindo do vizinho convergido com sub-relaxação menor.
    oscillation_abort: bool = True
    oscillation_check: int = 1500
    #: Passo adaptativo (com a continuação): acrescenta ângulos até
    #: ``adaptive_min_step`` em volta do CLmax e onde dCL/dα cai, e deixa de
    #: subir quando o CL já caiu ``stall_drop`` abaixo do máximo.
    adaptive: bool = True
    adaptive_min_step: float = 0.5
    stall_drop: float = 0.08
    #: Histerese: depois da subida, desce de novo pela faixa do estol partindo
    #: do ângulo mais alto (ramo de descida, casos ``aXX_d``).
    hysteresis: bool = False

    def relaxation(self, classic: bool, automatic_fallback: bool) -> Dict[str, float]:
        """Fatores efetivos de uma tentativa.

        No SIMPLE clássico usado como **recuo automático** (o SIMPLEC divergiu),
        os fatores das equações ficam limitados a 0,7 (U) e 0,5 (turbulência e
        transição), que é o que estabiliza o transitório inicial. Escolhido
        pelo usuário, o clássico usa os valores pedidos sem limite.
        """
        u, t, g = float(self.relax_u), float(self.relax_turbulence), float(self.relax_transition)
        if classic and automatic_fallback:
            u, t, g = min(u, 0.7), min(t, 0.5), min(g, 0.5)
        return {"p": float(self.relax_p) if classic else 1.0, "U": u, "turbulence": t, "transition": g}

    def urans_wanted(self, alpha: float, status: str) -> bool:
        """Se o ângulo ``alpha``, com o permanente em ``status``, vai para o URANS."""
        mode = (self.urans_mode or ("oscilantes" if self.urans_on_oscillation else "off")).lower()
        if mode == "todos":
            return True
        if mode == "listados":
            return any(abs(float(a) - float(alpha)) < 1e-6 for a in self.urans_alphas)
        if mode == "oscilantes":
            return status == "oscilante"
        return False


#: Presets de sub-relaxação do permanente.
RELAX_PRESETS: Dict[str, Dict[str, Any]] = {
    "padrão": {"algorithm": "auto", "relax_p": 0.3, "relax_u": 0.8, "relax_turbulence": 0.6,
               "relax_transition": 0.6},
    # Para CL que oscila em α baixo com o kOmegaSSTLM (bolha laminar e
    # transição "andando" entre iterações): SIMPLE clássico e fatores menores.
    "amortecido": {"algorithm": "simple", "relax_p": 0.2, "relax_u": 0.6, "relax_turbulence": 0.5,
                   "relax_transition": 0.4},
    # Perfis muito arqueados (S1223, FX 63-137): SIMPLE clássico com fatores
    # intermediários, rápido o bastante para varrer a recirculação inicial
    # sem explodir (use com a continuação e o arranque suave).
    "alta curvatura": {"algorithm": "simple", "relax_p": 0.25, "relax_u": 0.6, "relax_turbulence": 0.5,
                       "relax_transition": 0.45},
    # Para casos que já convergem bem e só demoram.
    "rápido": {"algorithm": "simplec", "relax_p": 0.3, "relax_u": 0.9, "relax_turbulence": 0.7,
               "relax_transition": 0.7},
}


#: Presets de velocidade do URANS: Courant máximo e correctores externos.
URANS_PRESETS: Dict[str, Dict[str, float]] = {
    "preciso": {"urans_max_courant": 1.0, "urans_outer_correctors": 1},
    "rápido": {"urans_max_courant": 4.0, "urans_outer_correctors": 3},
}


def urans_statistics(hist: Sequence[Tuple[float, float, float, float]], cs: "CaseSettings"
                     ) -> Dict[str, float]:
    """Janela estatística do URANS e se as médias já estabilizaram.

    A janela é ``max(2 c/U, 3/St)``: pelo menos três períodos da oscilação
    dominante (Strouhal na corda, da FFT do CL), para a média de uma janela não
    depender da fase em que ela começa e termina. Estável quando as médias das
    duas últimas janelas diferem menos que ``urans_stop_tol_cl`` (CL, absoluto)
    e ``urans_stop_tol_cd`` (CD, relativo), depois de ``urans_min_time``.
    """
    from flow.cfd_post import strouhal

    out = {"stable": False, "window": float("nan"), "strouhal": float("nan"),
           "d_cl": float("nan"), "d_cd": float("nan")}
    if len(hist) < 8:
        return out
    arr = np.asarray(sorted(hist), float)
    t = arr[:, 0]
    half = arr[t >= 0.5 * t[-1]]
    st = strouhal(half[:, 0], half[:, 1]) if len(half) >= 16 else float("nan")
    window = 2.0
    if math.isfinite(st) and st > 1e-3:
        window = max(window, 3.0 / st)
    out.update(window=window, strouhal=st)
    if t[-1] - t[0] < 2.0 * window:
        return out
    last = arr[t > t[-1] - window]
    prev = arr[(t > t[-1] - 2 * window) & (t <= t[-1] - window)]
    if len(last) < 3 or len(prev) < 3:
        return out
    d_cl = abs(last[:, 1].mean() - prev[:, 1].mean())
    cd_ref = max(abs(last[:, 2].mean()), 1e-6)
    d_cd = abs(last[:, 2].mean() - prev[:, 2].mean()) / cd_ref
    out.update(d_cl=float(d_cl), d_cd=float(d_cd))
    out["stable"] = bool(t[-1] >= cs.urans_min_time and d_cl <= cs.urans_stop_tol_cl
                         and d_cd <= cs.urans_stop_tol_cd)
    return out


def decay_compensated_inlet(tu_le: float, viscosity_ratio: float, reynolds: float,
                            distance: float) -> Dict[str, float]:
    """Valores de entrada para que a turbulência chegue ao bordo de ataque.

    No escoamento livre uniforme o k-ω SST decai como
    ``ω(t) = ω0/(1+βω0t)`` e ``k(t) = k0·(1+βω0t)^(−β*/β)`` (β = 0,0828,
    β* = 0,09; Spalart & Rumsey, 2007), com ``t = distância/U``. Inverte-se
    para ``k0`` e ``ω0`` que dão ``Tu`` e a razão de viscosidade pedidas no
    bordo de ataque. Se nenhum ω0 finito der isso (decaimento rápido demais),
    a razão de viscosidade é aumentada até ``βω_BA·t = 0,5``.

    Returns:
        ``k_in, omega_in, tu_in, k_le, omega_le, tu_le, viscosity_ratio_le``.
    """
    beta, beta_star = 0.0828, 0.09
    nu = 1.0 / reynolds
    t = max(float(distance), 0.0)
    k_le = 1.5 * tu_le ** 2
    mu_r = float(viscosity_ratio)
    w_le = k_le / (nu * mu_r)
    if beta * w_le * t >= 0.9:
        w_le = 0.5 / (beta * t)
        mu_r = k_le / (nu * w_le)
    w0 = w_le / (1.0 - beta * w_le * t)
    k0 = k_le * (1.0 + beta * w0 * t) ** (beta_star / beta)
    return {"k_in": k0, "omega_in": w0, "tu_in": math.sqrt(k0 / 1.5),
            "k_le": k_le, "omega_le": w_le, "tu_le": tu_le, "viscosity_ratio_le": mu_r}


def freestream_decay(k0: float, w0: float, distance: np.ndarray) -> np.ndarray:
    """Tu ao longo do escoamento livre a partir dos valores de entrada."""
    beta, beta_star = 0.0828, 0.09
    t = np.asarray(distance, float)
    k = k0 * (1.0 + beta * w0 * t) ** (-beta_star / beta)
    return np.sqrt(k / 1.5)


def inlet_turbulence(settings: "CaseSettings", radius: float) -> Dict[str, float]:
    """k, ω e Tu na entrada e no bordo de ataque para o caso."""
    tu = settings.turbulence_intensity
    nu = 1.0 / settings.reynolds
    dist = max(float(radius) - 1.0, 0.0)   # entrada → bordo de ataque (centro no BF)
    if settings.tu_at_leading_edge:
        out = decay_compensated_inlet(tu, settings.viscosity_ratio, settings.reynolds, dist)
    else:
        k = 1.5 * tu ** 2
        w = k / (nu * settings.viscosity_ratio)
        tu_le = float(freestream_decay(k, w, np.array([dist]))[0])
        out = {"k_in": k, "omega_in": w, "tu_in": tu, "k_le": 1.5 * tu_le ** 2,
               "omega_le": w / (1.0 + 0.0828 * w * dist), "tu_le": tu_le,
               "viscosity_ratio_le": float("nan")}
    out["distance"] = dist
    return out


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


def write_case(case: Path, alpha_deg: float, settings: CaseSettings, radius: float = 30.0,
               transient: bool = False, first_order: bool = False, relaxed: bool = False,
               ramp: Optional[Dict[str, float]] = None) -> None:
    """Escreve ``0/``, ``constant/`` e ``system/`` para um ângulo (a malha já existe).

    ``transient`` grava o caso do pimpleFoam (URANS) sem tocar em ``0/``.
    ``first_order`` força upwind nas equações da turbulência.
    """
    case = Path(case)
    for sub in ("0", "system", "constant"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    a = math.radians(alpha_deg)
    U = f"({math.cos(a):.10f} {math.sin(a):.10f} 0)"
    nu = 1.0 / settings.reynolds
    tu = settings.turbulence_intensity
    turb = inlet_turbulence(settings, radius)
    k = turb["k_in"]
    omega = turb["omega_in"]
    # Reθt do escoamento livre pela Tu no bordo de ataque (a correlação usa a
    # Tu local; a equação de transporte só a advecta no escoamento livre).
    rt = retheta_t(turb["tu_le"])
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
    if not transient:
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
    if settings.function_objects and not transient:
        functions = (
            "functions\n{\n    forceCoeffs\n    {\n        type            forceCoeffs;\n"
            "        libs            (\"libforces.so\");\n        writeControl    timeStep;\n"
            "        writeInterval   1;\n        patches         (airfoil);\n        rho             rhoInf;\n"
            "        rhoInf          1;\n"
            f"        liftDir         {lift};\n        dragDir         {drag};\n"
            "        CofR            (0.25 0 0);\n        pitchAxis       (0 0 -1);\n"
            "        magUInf         1;\n        lRef            1;\n        Aref            1;\n    }\n"
            "    yPlus\n    {\n        type            yPlus;\n        libs            (\"libfieldFunctionObjects.so\");\n"
            "        writeControl    writeTime;\n    }\n}\n")
    if transient:
        dt = float(settings.urans_dt)
        end = float(settings.urans_flow_throughs)
        ws = max(int(round(settings.urans_sample / dt)), 1)
        control = (f"application     pimpleFoam;\nstartFrom       latestTime;\nstartTime       0;\n"
                   f"stopAt          endTime;\nendTime         {end:g};\ndeltaT          {min(dt, 1e-4):g};\n"
                   f"adjustTimeStep  yes;\nmaxCo           {settings.urans_max_courant:g};\n"
                   f"maxDeltaT       {dt:g};\n"
                   f"writeControl    adjustableRunTime;\nwriteInterval   {settings.urans_sample:g};\n"
                   f"purgeWrite      6;\n")
    else:
        control = (f"application     simpleFoam;\nstartFrom       startTime;\nstartTime       0;\n"
                   f"stopAt          endTime;\nendTime         {n};\ndeltaT          1;\n"
                   f"writeControl    timeStep;\nwriteInterval   {wi};\npurgeWrite      {keep};\n")
    (case / "system" / "controlDict").write_text(
        _foam_header("dictionary", "controlDict", "system") + control +
        "writeFormat     ascii;\nwritePrecision  8;\nwriteCompression off;\n"
        # runTimeModifiable: o programa troca stopAt para writeNow quando a
        # média estabiliza (parada automática).
        "timeFormat      general;\ntimePrecision   6;\nrunTimeModifiable true;\n\n"
        + functions)
    if int(settings.procs) > 1:
        (case / "system" / "decomposeParDict").write_text(
            _foam_header("dictionary", "decomposeParDict", "system")
            + f"numberOfSubdomains {int(settings.procs)};\n\nmethod          scotch;\n")
    write_numerics(case, settings, transient=transient, first_order=first_order, relaxed=relaxed, ramp=ramp)


def write_numerics(case: Path, settings: CaseSettings, transient: bool = False, first_order: bool = False,
                   relaxed: bool = False, ramp: Optional[Dict[str, float]] = None) -> None:
    """Grava ``system/fvSchemes`` e ``system/fvSolution``.

    ``ramp`` (fatores ``U``, ``p``, ``turbulence``, ``transition``) grava o
    arranque suave: upwind em todas as equações e SIMPLE clássico com esses
    fatores. Com ``runTimeModifiable`` o solver relê os dois arquivos, então o
    programa troca para os esquemas e fatores definitivos sem reiniciar.
    """
    case = Path(case)
    second = settings.turbulence_schemes == "second" and not first_order and ramp is None
    bounded = "" if transient else "bounded "
    # Arranque suave: tudo em upwind (inclusive U) até a solução assentar.
    u_div = "Gauss upwind" if ramp is not None else "Gauss linearUpwind grad(U)"
    if second:
        turb_div = (f"    div(phi,k) {bounded}Gauss linearUpwind grad(k);\n"
                    f"    div(phi,omega) {bounded}Gauss linearUpwind grad(omega);\n"
                    f"    div(phi,ReThetat) {bounded}Gauss limitedLinear 1;\n"
                    f"    div(phi,gammaInt) {bounded}Gauss limitedLinear 1;\n")
    else:
        turb_div = "".join(f"    div(phi,{f}) {bounded}Gauss upwind;\n"
                           for f in ("k", "omega", "ReThetat", "gammaInt"))
    ddt = (("backward" if str(settings.urans_time_scheme).lower() == "backward" else "Euler")
           if transient else "steadyState")
    (case / "system" / "fvSchemes").write_text(
        _foam_header("dictionary", "fvSchemes", "system") +
        f"ddtSchemes {{ default {ddt}; }}\n"
        "gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; "
        "grad(k) cellLimited Gauss linear 1; grad(omega) cellLimited Gauss linear 1; }\n"
        f"divSchemes\n{{\n    default none;\n    div(phi,U) {bounded}{u_div};\n"
        "    div(div(phi,U)) Gauss linear;\n" + turb_div +
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n"
        "laplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; }\n"
        "snGradSchemes { default corrected; }\n"
        "wallDist { method meshWave; }\n")
    n_outer = max(int(settings.urans_outer_correctors), 1)
    pimple_block = (
        "PIMPLE\n{\n    nOuterCorrectors " + str(n_outer) + ";\n"
        f"    nCorrectors {3 if n_outer == 1 else 2};\n    nNonOrthogonalCorrectors 0;\n"
        "    momentumPredictor yes;\n"
        + ("    outerCorrectorResidualControl\n    {\n        p { tolerance 1e-3; relTol 0; }\n"
           "        U { tolerance 1e-4; relTol 0; }\n    }\n" if n_outer > 1 else "")
        + "}\n\n"
        + ("relaxationFactors\n{\n    fields { p 0.3; pFinal 1; }\n"
           "    equations { U 0.7; UFinal 1; \".*\" 0.7; \".*Final\" 1; }\n}\n" if n_outer > 1 else
           "relaxationFactors\n{\n    equations { \".*\" 1; }\n}\n"))
    solvers_final = ("    \"(U|k|omega|ReThetat|gammaInt)Final\"\n    {\n        solver smoothSolver;\n"
                     "        smoother symGaussSeidel;\n        tolerance 1e-9;\n        relTol 0;\n    }\n"
                     "    pFinal\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n"
                     "        tolerance 1e-7;\n        relTol 0;\n    }\n") if transient else ""
    if ramp is not None:
        relaxed = True
        rf = {"p": float(ramp.get("p", 0.25)), "U": float(ramp.get("U", 0.55)),
              "turbulence": float(ramp.get("turbulence", 0.5)), "transition": float(ramp.get("transition", 0.45))}
    else:
        rf = settings.relaxation(classic=relaxed,
                                 automatic_fallback=relaxed and str(settings.algorithm).lower() != "simple")
    eq_relax = (f"        U {rf['U']:g};\n        \"(k|omega)\" {rf['turbulence']:g};\n"
                f"        \"(ReThetat|gammaInt)\" {rf['transition']:g};\n")
    (case / "system" / "fvSolution").write_text(
        _foam_header("dictionary", "fvSolution", "system") +
        "solvers\n{\n    p\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n"
        "        tolerance 1e-8;\n        relTol 0.05;\n    }\n"
        "    Phi\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n"
        "        tolerance 1e-6;\n        relTol 0.01;\n    }\n"
        "    \"(U|k|omega|ReThetat|gammaInt)\"\n    {\n        solver smoothSolver;\n"
        "        smoother symGaussSeidel;\n        tolerance 1e-9;\n        relTol 0.1;\n    }\n"
        + solvers_final + "}\n\n"
        "potentialFlow\n{\n    nNonOrthogonalCorrectors 3;\n}\n\n"
        + (pimple_block if transient else
           "SIMPLE\n{\n    nNonOrthogonalCorrectors 0;\n"
           f"    consistent {'no' if relaxed else 'yes'};\n"
           f"    residualControl\n    {{\n        p {settings.residual_p:g};\n        U {settings.residual_u:g};\n"
           f"        \"(k|omega|ReThetat|gammaInt)\" {settings.residual_turbulence:g};\n    }}\n}}\n\n"
           "relaxationFactors\n{\n" + (f"    fields {{ p {rf['p']:g}; }}\n" if relaxed else "")
           + "    equations\n    {\n" + eq_relax + "    }\n}\n"))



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
    return sorted(found, key=_bashrc_version)[-1]


def _bashrc_version(path: str) -> int:
    """Versão de um ``etc/bashrc`` pelo caminho (o Debian/Ubuntu v1912 fica em
    ``/usr/share/openfoam``); usada para preferir a instalação mais nova."""
    import re as _re

    m = _re.search(r"(?:openfoam|OpenFOAM-v?)(\d{4})", path)
    if m:
        return int(m.group(1))
    return 1912 if "/usr/share/openfoam" in path else 0


_VERSION_CACHE: Dict[Tuple[str, str], str] = {}


def openfoam_version(launcher: str, bashrc: str) -> str:
    """``$WM_PROJECT_VERSION`` da instalação (ex.: ``v1912``, ``v2406``)."""
    key = (launcher, bashrc)
    if key not in _VERSION_CACHE:
        try:
            out = _run(_shell(f"source '{bashrc}' >/dev/null 2>&1; echo $WM_PROJECT_VERSION", launcher), 120)
            _VERSION_CACHE[key] = (out.stdout.strip().splitlines() or [""])[-1]
        except (OSError, subprocess.TimeoutExpired):
            _VERSION_CACHE[key] = ""
    return _VERSION_CACHE[key]


def version_number(version: str) -> int:
    import re as _re

    m = _re.search(r"(\d{4})", version or "")
    return int(m.group(1)) if m else 0


def function_objects_ok(version: str, bashrc: str) -> bool:
    """Function objects funcionam? Não no pacote Debian/Ubuntu v1912 (aborta
    ao iniciar qualquer um); sim nas versões da openfoam.com a partir da v2012."""
    return version_number(version) >= 2012 and "/usr/share/openfoam" not in bashrc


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


def log_status(case: Path, tail_bytes: int = 96_000, application: str = "simpleFoam") -> Dict[str, object]:
    """Estado do ``simpleFoam`` lido do fim do ``log.simpleFoam``.

    Returns:
        ``iteration`` (último ``Time =``), ``residuals`` (resíduo inicial de
        cada campo nessa iteração), ``exec_time`` [s], ``converged`` e
        ``error`` (primeira linha do ``FOAM FATAL``, se houver).
    """
    out: Dict[str, object] = {"iteration": 0, "residuals": {}, "exec_time": float("nan"),
                              "converged": False, "error": ""}
    log = Path(case) / f"log.{application}"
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
    co = [ln for ln in lines if ln.startswith("Courant Number mean:")]
    if co:
        try:
            out["courant_max"] = float(co[-1].split("max:")[1].split()[0])
        except (IndexError, ValueError):
            pass
    if "FOAM FATAL" in text:
        k = text.index("FOAM FATAL")
        detail = [ln.strip() for ln in text[k:].splitlines()[1:6] if ln.strip()]
        out["error"] = (detail[0] if detail else "FOAM FATAL ERROR")[:160]
    return out


def latest_written_coeffs(case: Path, alpha_deg: float, reynolds: float) -> Tuple[float, float, float, float]:
    """``(CL, CD, CM, instante)`` do último instante gravado (``nan`` se nenhum)."""
    times = written_times(case)
    if not times:
        return float("nan"), float("nan"), float("nan"), 0.0
    best = (times[-1][0], Path(case) / times[-1][1])
    try:
        cl, cd, cm = wall_coefficients(case, best[1], alpha_deg, reynolds)
    except Exception:  # noqa: BLE001 - arquivo ainda sendo escrito
        return float("nan"), float("nan"), float("nan"), best[0]
    return cl, cd, cm, best[0]


def latest_written_cl(case: Path, alpha_deg: float, reynolds: float) -> Tuple[float, float, int]:
    """``(CL, CD, instante)`` do último instante gravado (``nan`` se nenhum)."""
    cl, cd, _cm, t = latest_written_coeffs(case, alpha_deg, reynolds)
    return cl, cd, int(t)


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
    cmd = (f"cd '{path}' 2>/dev/null || exit 0; here=$(pwd -P); p=$(cat solver.pid 2>/dev/null); "
           "if [ -n \"$p\" ]; then pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; fi; "
           # Processos MPI (e qualquer solver) rodando nesta pasta.
           "for q in $(pgrep -x simpleFoam) $(pgrep -x pimpleFoam) $(pgrep -x potentialFoam) "
           "$(pgrep -x mpirun) $(pgrep -x orterun); do "
           "[ \"$(readlink /proc/$q/cwd 2>/dev/null)\" = \"$here\" ] && kill -TERM $q 2>/dev/null; done; "
           "sleep 2; [ -n \"$p\" ] && { pkill -KILL -P $p 2>/dev/null; kill -KILL $p 2>/dev/null; }; "
           "for q in $(pgrep -x simpleFoam) $(pgrep -x pimpleFoam) $(pgrep -x mpirun) $(pgrep -x orterun); do "
           "[ \"$(readlink /proc/$q/cwd 2>/dev/null)\" = \"$here\" ] && kill -KILL $q 2>/dev/null; done; exit 0")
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
    cmd = ("for p in $(pgrep -x simpleFoam) $(pgrep -x potentialFoam) $(pgrep -x pimpleFoam) "
           "$(pgrep -x mpirun) $(pgrep -x orterun); do "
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
               soft_stop: Callable[[], bool] = lambda: False,
               application: str = "simpleFoam", procs: int = 1) -> int:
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
    if int(procs) > 1:
        # Decompõe (scotch; se faltar, simple) e roda em MPI. O pid gravado é o
        # do mpirun; stop_solver também mata os processos com cwd no caso.
        run = (f"rm -rf processor*; (decomposePar -force > log.decomposePar 2>&1 || "
               f"(sed -i 's/^method .*/method          simple;\\nsimpleCoeffs {{ n ({int(procs)} 1 1); }}/' "
               f"system/decomposeParDict && decomposePar -force > log.decomposePar 2>&1)) || exit 13; "
               # Root só acontece em contêineres; no WSL o usuário é comum.
               f"export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; "
               f"exec mpirun --oversubscribe -np {int(procs)} {application} -parallel > log.{application} 2>&1")
    else:
        run = f"exec {application} > log.{application} 2>&1"
    cmd = (f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' || exit 11; "
           f"touch log.{application} || exit 12; echo $$ > solver.pid; "
           f"{pre}{run}")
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
           12: "o WSL não conseguiu escrever na pasta do caso",
           13: "o decomposePar falhou (veja log.decomposePar)"}.get(code, "")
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


_ADDR_CACHE: Dict[str, List[Tuple[Path, np.ndarray]]] = {}


def _read_label_list(path: Path) -> np.ndarray:
    text = Path(path).read_text()
    body = text[text.index("}") + 1:] if "FoamFile" in text else text
    start = body.index("(")
    count = int(body[:start].split()[-1])
    return np.asarray(body[start + 1:body.index(")", start)].split()[:count], dtype=np.int64)


def processor_dirs(case: Path) -> List[Path]:
    """``processor0``, ``processor1``, … do caso decomposto (vazio se serial)."""
    out = [d for d in Path(case).glob("processor*") if d.is_dir() and d.name[9:].isdigit()]
    return sorted(out, key=lambda d: int(d.name[9:]))


def written_times(case: Path) -> List[Tuple[float, str]]:
    """Instantes gravados (> 0) com ``p`` e ``U``: na pasta do caso ou, num
    caso rodando em MPI, em ``processor0``."""
    out = []
    for base in (Path(case), Path(case) / "processor0"):
        if not base.is_dir():
            continue
        for d in base.iterdir():
            try:
                t = float(d.name)
            except ValueError:
                continue
            if t > 0 and (d / "p").is_file() and (d / "U").is_file():
                out.append((t, d.name))
        if out:
            break
    return sorted(out)


def cell_field(case: Path, time_name: str, field: str) -> np.ndarray:
    """Campo por célula num instante, juntando os ``processor*`` se preciso
    (via ``cellProcAddressing``)."""
    case = Path(case)
    direct = case / time_name / field
    if direct.is_file():
        return _read_internal_field(direct)
    procs = processor_dirs(case)
    if not procs:
        raise FileNotFoundError(f"{direct} não existe")
    key = str(case.resolve())
    if key not in _ADDR_CACHE or len(_ADDR_CACHE[key]) != len(procs):
        _ADDR_CACHE[key] = [(pd, _read_label_list(pd / "constant" / "polyMesh" / "cellProcAddressing"))
                            for pd in procs]
    parts = _ADDR_CACHE[key]
    n = int(sum(len(a) for _pd, a in parts))
    out = None
    for pd, addr in parts:
        vals = _read_internal_field(pd / time_name / field)
        if out is None:
            out = np.zeros((n,) + vals.shape[1:])
        out[addr] = vals
    return out


def reconstruct(case: Path, launcher: str, bashrc: str, timeout: float = 1800.0) -> bool:
    """Junta os ``processor*`` na pasta do caso (``reconstructPar``) e os apaga."""
    if not processor_dirs(case):
        return True
    path = _case_path(case, launcher)
    cmd = (f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' || exit 11; "
           "reconstructPar > log.reconstructPar 2>&1 && rm -rf processor*")
    try:
        out = _run(_shell(cmd, launcher), timeout)
        _ADDR_CACHE.pop(str(Path(case).resolve()), None)
        return out.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def wall_coefficients(case: Path, time_dir: Path, alpha_deg: float, reynolds: float) -> Tuple[float, float, float]:
    """``(CL, CD, CM¼)`` integrando pressão e atrito na parede.

    Pressão: ``p`` da célula adjacente (gradiente nulo na parede). Atrito:
    ``ν·u_t/d`` com a velocidade tangencial da célula adjacente e a distância
    do centro dela à face; com y⁺ ≈ 1 a célula está na subcamada viscosa e o
    perfil de velocidade é linear. Densidade 1, U 1, corda 1.
    """
    geo = np.load(Path(case) / "constant" / "wall_geometry.npz")
    cell, mid, nrm, centre = geo["cell"], geo["mid"], geo["normal"], geo["centre"]
    p = cell_field(case, Path(time_dir).name, "p")
    U = cell_field(case, Path(time_dir).name, "U")[:, :2]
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
    cd_std: float = float("nan")
    cm_std: float = float("nan")
    #: Esquema usado na turbulência ("2ª ordem", "1ª ordem" ou "1ª ordem (2ª divergiu)").
    scheme: str = ""
    #: Rodou URANS (pimpleFoam) depois do permanente oscilar.
    urans: bool = False
    courant_max: float = float("nan")
    #: Frequência reduzida f·c/U da oscilação de CL no URANS.
    strouhal: float = float("nan")
    #: CL e CD do permanente (antes do URANS).
    steady_cl: float = float("nan")
    steady_cd: float = float("nan")
    #: "" = polar normal (subida); "descida" = ramo de descida da histerese.
    branch: str = ""
    #: y⁺ máximo obtido (centro da 1ª célula) e transição pelo γ (x/c) em
    #: cada face, calculados ao fim do ângulo.
    yplus_max: float = float("nan")
    xtr_top: float = float("nan")
    xtr_bot: float = float("nan")


_FO_CACHE: Dict[str, Dict[str, object]] = {}


def fo_history(case: Path) -> List[Tuple[float, float, float, float]]:
    """``(iteração, CL, CD, CM)`` do ``forceCoeffs`` (vazio se não houver).

    Lê só o que foi acrescentado desde a última chamada: no Windows o caso fica
    dentro do WSL e reler o arquivo inteiro a cada 2 s, em vários ângulos,
    deixava a interface lenta.
    """
    base = Path(case) / "postProcessing" / "forceCoeffs"
    files = sorted(base.glob("*/coefficient.dat")) + sorted(base.glob("*/forceCoeffs.dat"))
    if not files:
        return []
    path = files[-1]
    key = str(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    c = _FO_CACHE.get(key)
    if c is None or size < int(c["pos"]):
        c = {"pos": 0, "header": [], "rows": [], "idx": None}
        _FO_CACHE[key] = c
    if size > int(c["pos"]):
        try:
            with open(path, "rb") as fh:
                fh.seek(int(c["pos"]))
                chunk = fh.read(size - int(c["pos"]))
        except OSError:
            return list(c["rows"])
        end = chunk.rfind(b"\n")
        if end >= 0:
            c["pos"] = int(c["pos"]) + end + 1
            for line in chunk[:end].decode(errors="replace").splitlines():
                if line.startswith("#"):
                    tokens = line[1:].split()
                    if tokens and tokens[0] == "Time":
                        c["header"] = tokens
                        h = tokens
                        cm = "CmPitch" if "CmPitch" in h else ("Cm" if "Cm" in h else None)
                        c["idx"] = (h.index("Time"), h.index("Cl"), h.index("Cd"), h.index(cm)) \
                            if cm and "Cl" in h and "Cd" in h else None
                    continue
                if c["idx"] is None:
                    continue
                parts = line.split()
                try:
                    c["rows"].append(tuple(float(parts[i]) for i in c["idx"]))
                except (ValueError, IndexError):
                    continue
    return list(c["rows"])


def summarize(coeffs: Dict[str, np.ndarray], window: int) -> Tuple[float, float, float, float, int]:
    cl, cd, cm = coeffs["Cl"], coeffs["Cd"], coeffs.get("CmPitch", coeffs.get("Cm"))
    tail = slice(max(len(cl) - window, 0), None)
    return (float(np.mean(cl[tail])), float(np.mean(cd[tail])),
            float(np.mean(cm[tail])) if cm is not None else float("nan"),
            float(np.std(cl[tail])), len(cl))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def write_json(path: Path, data: Dict[str, object]) -> None:
    import json

    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_json_default),
                          encoding="utf-8")


def read_json(path: Path) -> Dict[str, object]:
    import json

    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def prepare_mesh(x: np.ndarray, y: np.ndarray, mesh_case: Path, reynolds: float,
                 ms: MeshSettings, cs: Optional[CaseSettings] = None,
                 launcher: Optional[str] = None, bashrc: Optional[str] = None,
                 message: Callable[[str], None] = lambda _m: None) -> Dict[str, object]:
    """Gera a malha, mede a qualidade (própria e ``checkMesh``) e grava
    ``mesh_info.json`` na pasta da malha."""
    from dataclasses import asdict

    nodes, info = c_grid(x, y, reynolds, ms)
    stats = write_polymesh(nodes, info, mesh_case)
    q = mesh_quality(nodes, info)
    issues = quality_verdict(q["summary"], ms)
    data: Dict[str, object] = {"info": info, "stats": stats, "quality": q["summary"],
                               "issues": issues, "settings": asdict(ms), "reynolds": reynolds}
    if launcher and bashrc:
        try:
            write_case(mesh_case, 0.0, cs or CaseSettings(reynolds=reynolds), radius=ms.radius)
            data["checkmesh"] = run_checkmesh(mesh_case, launcher, bashrc)
        except Exception as exc:  # noqa: BLE001 - checkMesh é só conferência
            data["checkmesh"] = {"ok": False, "error": str(exc)}
    write_json(Path(mesh_case) / "mesh_info.json", data)
    cm = data.get("checkmesh") or {}
    message(f"Malha em C: {stats['cells']:,} células ({info['n_surface']}×2 na superfície, "
            f"{info['n_wake']}×2 na esteira, {info['n_normal']} na normal), domínio de "
            f"{ms.radius:g} cordas, 1ª célula {info['first_cell']:.2e} c (y⁺≈{ms.y_plus:.3g}), "
            f"crescimento {info['growth']:.3f}. Qualidade: não ortog. máx. "
            f"{q['summary']['non_ortho']['max']:.1f}°, assimetria máx. "
            f"{q['summary']['skewness']['max']:.2f}, razão de aspecto máx. "
            f"{q['summary']['aspect']['max']:.0f}, crescimento máx. {q['summary']['growth']['max']:.2f}"
            + (f"; checkMesh: {('OK (avisa só razão de aspecto, normal com y⁺≈1)' if cm.get('aspect_only') else 'OK') if cm.get('ok') else 'com falhas: ' + '; '.join(cm.get('failures') or [cm.get('error', '?')])}" if cm else "") + ".")
    for msg in issues:
        message("Malha fora do limite: " + msg)
    return data


def run_urans(case: Path, alpha: float, cs: CaseSettings, radius: float, launcher: str, rc: str,
              cancelled: Callable[[], bool] = lambda: False,
              message: Callable[[str], None] = lambda _m: None,
              report: Optional[Callable[..., None]] = None) -> Dict[str, object]:
    """URANS (pimpleFoam) a partir da solução permanente do caso.

    Os campos do último instante viram a condição inicial; CL, CD, CM, ``p`` e
    atrito na parede são amostrados a cada ``urans_sample`` (c/U) e a média
    da 2ª metade do tempo simulado é o resultado.
    """
    from flow.cfd_post import near_wall_max, strouhal, wall_arrays, write_monitors

    case = Path(case)
    last = latest_time_dir(case)
    if last is None:
        raise FileNotFoundError("sem solução permanente para iniciar o URANS")
    steady_dir = case / "steady"
    if steady_dir.exists():
        shutil.rmtree(steady_dir, ignore_errors=True)
    shutil.copytree(last, steady_dir)
    if (case / "log.simpleFoam").is_file():
        shutil.copy2(case / "log.simpleFoam", case / "log.simpleFoam.steady")
    zero = case / "0"
    for f in last.iterdir():
        if f.is_file():
            text = f.read_text(errors="replace")
            # O instante gravado como "2500" vira o 0 do transiente.
            zero.joinpath(f.name).write_text(text)
    for d in list(case.iterdir()):
        try:
            if float(d.name) > 0 and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
        except ValueError:
            continue
    write_case(case, alpha, cs, radius=radius, transient=True)
    end = float(cs.urans_flow_throughs)
    n_steps = int(round(end / cs.urans_dt))
    hist: List[Tuple[float, float, float, float]] = []
    done: set = set()
    acc = {"n": 0, "p": None, "ut": None, "gamma": None, "t0": 0.5 * end}

    def sample() -> None:
        times = [(t, case / name) for t, name in written_times(case) if name not in done]
        for t, d in sorted(times):
            try:
                cl, cd, cm = wall_coefficients(case, d, alpha, cs.reynolds)
                arr = wall_arrays(case, d) if t >= acc["t0"] else None
                try:
                    gam = near_wall_max(case, cell_field(case, d.name, "gammaInt")) if arr is not None else None
                except (FileNotFoundError, OSError, ValueError):
                    gam = None
            except Exception:  # noqa: BLE001 - instante ainda sendo gravado
                continue
            done.add(d.name)
            hist.append((t, cl, cd, cm))
            if arr is not None:
                if acc["n"] == 0:
                    acc["p"], acc["ut"] = arr["p"].copy(), arr["ut"].copy()
                    acc["dist"] = arr["dist"]
                    acc["gamma"] = gam.copy() if gam is not None else None
                else:
                    acc["p"] += arr["p"]
                    acc["ut"] += arr["ut"]
                    if gam is not None and acc["gamma"] is not None:
                        acc["gamma"] += gam
                acc["n"] += 1

    state: Dict[str, object] = {"last": 0.0, "stopped": False, "stats": {}}

    def poll(elapsed: float) -> None:
        if elapsed - state["last"] < 2.0:
            return
        state["last"] = elapsed
        sample()
        if cs.urans_auto_stop and not state["stopped"] and hist:
            stats = urans_statistics(hist, cs)
            state["stats"] = stats
            if stats["stable"] and request_stop(case):
                state["stopped"] = True
                message(f"α = {alpha:+.1f}°: médias do URANS estáveis em t = {hist[-1][0]:.1f} c/U "
                        f"(ΔCL {stats['d_cl']:.4f}, ΔCD {100 * stats['d_cd']:.1f} %, janela "
                        f"{stats['window']:.1f} c/U); parando.")
        if report is not None:
            st = log_status(case, application="pimpleFoam")
            t_now = hist[-1][0] if hist else 0.0
            eta = elapsed * (end - t_now) / t_now if t_now > 0 else float("nan")
            if t_now > 0 and not state.get("warned") and elapsed > 120:
                state["warned"] = True
                message(f"α = {alpha:+.1f}°: URANS a {t_now / max(elapsed, 1e-9) * 3600:.2f} c/U por "
                        f"hora; previsão de {eta / 3600:.1f} h para {end:g} c/U.")
            report(alpha, state="URANS", iteration=int(round(1000 * t_now / end)),
                   max_iterations=1000, t=t_now, t_end=end, eta=eta, residuals=st["residuals"], elapsed=elapsed,
                   cl=hist[-1][1] if hist else float("nan"), courant=st.get("courant_max"))

    message(f"α = {alpha:+.1f}°: URANS (pimpleFoam, {cs.urans_time_scheme}, Courant ≤ "
            f"{cs.urans_max_courant:g}, {max(int(cs.urans_outer_correctors), 1)} corrector(es) externo(s), "
            f"Δt ≤ {cs.urans_dt:g} c/U, até {end:g} c/U"
            + (", parada estatística" if cs.urans_auto_stop else ", média da 2ª metade") + ")…")
    code = run_solver(case, launcher, rc, timeout=4 * 3600.0, cancelled=cancelled, on_poll=poll,
                      application="pimpleFoam", procs=cs.procs,
                      soft_stop=lambda: bool(state["stopped"]))
    sample()
    if int(cs.procs) > 1:
        reconstruct(case, launcher, rc)
    out: Dict[str, object] = {"code": code, "n_samples": len(hist)}
    if not hist:
        st = log_status(case, application="pimpleFoam")
        raise RuntimeError(f"URANS sem amostras (código {code}) {st.get('error', '')}")
    arr = np.asarray(sorted(hist))
    write_monitors(case / "urans_monitors.csv", arr.tolist(), ("tempo", "CL", "CD", "CM"))
    stats = urans_statistics(hist, cs)
    if state["stopped"] and math.isfinite(stats["window"]):
        # Parada estatística: a média é a das duas últimas janelas estáveis.
        second = arr[arr[:, 0] > arr[-1, 0] - 2.0 * stats["window"]]
    else:
        second = arr[arr[:, 0] >= 0.5 * arr[-1, 0]]
    if len(second) < 3:
        second = arr[len(arr) // 2:]
    out.update({
        "cl": float(second[:, 1].mean()), "cd": float(second[:, 2].mean()),
        "cm": float(second[:, 3].mean()), "cl_std": float(second[:, 1].std()),
        "cd_std": float(second[:, 2].std()), "cm_std": float(second[:, 3].std()),
        "t_end": float(arr[-1, 0]), "t_avg_start": float(second[0, 0]),
        "strouhal": strouhal(second[:, 0], second[:, 1]),
        "complete": bool(state["stopped"] or arr[-1, 0] >= end - 1.5 * cs.urans_sample),
        "auto_stopped": bool(state["stopped"]),
        "window": float(stats["window"]), "d_cl_windows": float(stats["d_cl"]),
        "d_cd_windows": float(stats["d_cd"]),
        "time_scheme": str(cs.urans_time_scheme), "max_courant_set": float(cs.urans_max_courant),
        "outer_correctors": int(max(int(cs.urans_outer_correctors), 1)),
    })
    from flow.cfd_post import courant_history

    co = courant_history(case / "log.pimpleFoam")
    if co:
        out["courant_max"] = float(np.max(co["max"]))
        out["courant_mean_of_max"] = float(np.mean(co["max"]))
        out["courant_mean"] = float(np.mean(co["mean"]))
    if acc["n"]:
        np.savez(case / "urans_wall_mean.npz", p=acc["p"] / acc["n"], ut=acc["ut"] / acc["n"],
                 dist=acc["dist"], n=acc["n"],
                 **({"gamma": acc["gamma"] / acc["n"]} if acc["gamma"] is not None else {}))
    return out


#: Campos copiados do vizinho na continuação (os que existirem no caso).
WARM_FIELDS = ("U", "p", "k", "omega", "nut", "ReThetat", "gammaInt")
#: Estados que servem de partida para o vizinho (solução permanente assentada).
WARM_OK_STATUS = ("convergiu", "média estável", "limite de iterações")


def mesh_signature(x: np.ndarray, y: np.ndarray, reynolds: float, ms: "MeshSettings") -> str:
    """Impressão digital da malha (perfil, Reynolds e ajustes): casos com a
    mesma assinatura têm a mesma malha, e um pode partir dos campos do outro."""
    import hashlib
    import json as _json
    from dataclasses import asdict

    payload = _json.dumps({"x": np.round(np.asarray(x, float), 9).tolist(),
                           "y": np.round(np.asarray(y, float), 9).tolist(),
                           "re": round(float(reynolds), 3), "mesh": asdict(ms)}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


_INTERNAL_RE = None


def _internal_field_block(text: str) -> Optional[str]:
    """Trecho ``internalField ...;`` de um arquivo de campo ASCII do OpenFOAM."""
    import re

    global _INTERNAL_RE
    if _INTERNAL_RE is None:
        _INTERNAL_RE = re.compile(r"internalField\s+(?:uniform[^;]*;|nonuniform\s+List<\w+>\s*\d+\s*\(.*?\)\s*;)",
                                  re.S)
    m = _INTERNAL_RE.search(text)
    return m.group(0) if m else None


def warm_start_fields(case: Path, source: Path) -> List[str]:
    """Copia o campo interno do último instante de ``source`` para ``case/0``.

    Os contornos continuam os de ``case`` (escritos para o novo ângulo): só a
    direção do escoamento livre muda, e a solução do vizinho vira a condição
    inicial (sem o choque de partida do campo uniforme). Devolve os campos
    copiados; vazio se ``source`` não tem um instante gravado com U e p.
    """
    src = latest_time_dir(Path(source))
    if src is None:
        return []
    copied: List[str] = []
    for name in WARM_FIELDS:
        target, origin = Path(case) / "0" / name, src / name
        if not target.is_file() or not origin.is_file():
            continue
        block = _internal_field_block(origin.read_text(encoding="utf-8", errors="replace"))
        text = target.read_text(encoding="utf-8")
        old = _internal_field_block(text)
        if not block or not old:
            continue
        target.write_text(text.replace(old, block, 1), encoding="utf-8")
        copied.append(name)
    return copied if {"U", "p"} <= set(copied) else []


def warm_sources(folders: Sequence[Path], signature: str) -> Dict[float, Path]:
    """Ângulos já resolvidos nesta malha (``case_info.json`` com a mesma
    assinatura e estado assentado) que podem servir de partida."""
    out: Dict[float, Path] = {}
    for folder in folders:
        if folder is None or not Path(folder).is_dir():
            continue
        for d in Path(folder).glob("a*"):
            info = read_json(d / "case_info.json")
            if (not info or info.get("mesh_signature") != signature or info.get("branch")
                    or str(info.get("status", "")) not in WARM_OK_STATUS):
                continue
            if latest_time_dir(d) is None:
                continue
            out.setdefault(round(float(info["alpha"]), 4), d)
    return out


def continuation_order(alphas: Sequence[float], start: float = 3.0) -> float:
    """Ângulo de partida da continuação: o mais perto de ``start``, preferindo
    a faixa de escoamento colado (+2° a +5°)."""
    pool = [a for a in alphas if 2.0 - 1e-9 <= a <= 5.0 + 1e-9] or list(alphas)
    return min(pool, key=lambda a: (abs(a - start), a))


SKIPPED_STATUS = "pulado (pós-estol)"


def adaptive_plan(points: Dict[float, Tuple[float, bool]], planned: Sequence[float], min_step: float = 0.5,
                  stall_drop: float = 0.08) -> Tuple[List[float], List[float]]:
    """Ângulos a acrescentar perto do estol e a deixar de rodar depois dele.

    ``points``: α → (CL, assentado?) do que já terminou; ``planned``: o que já
    está na fila ou rodando. Acrescenta o meio dos intervalos (até ``min_step``)
    em volta do CLmax e onde a inclinação cai abaixo de 60 % da linear; pula os
    ângulos acima de um ponto que já caiu ``stall_drop`` abaixo do CLmax (ou de
    dois seguidos sem solução permanente acima do CLmax).
    """
    ok = sorted((a, c) for a, (c, good) in points.items() if good and math.isfinite(c))
    add: List[float] = []
    drop: List[float] = []
    if len(ok) < 3:
        return add, drop
    a = np.array([p[0] for p in ok])
    c = np.array([p[1] for p in ok])
    k = int(np.argmax(c))
    a_max, c_max = float(a[k]), float(c[k])
    slopes = np.diff(c) / np.maximum(np.diff(a), 1e-9)
    lin = slopes[a[1:] <= a_max - 1.5]
    ref = float(np.median(lin)) if lin.size else float(slopes[0])
    taken = {round(float(x), 4) for x in list(points) + list(planned)}
    for i in range(len(a) - 1):
        lo, hi = float(a[i]), float(a[i + 1])
        if hi - lo < 1.5 * min_step - 1e-9 or hi <= 0.0:
            continue
        # Só um máximo de verdade (com ponto depois dele), não o fim da faixa.
        near_max = (i == k - 1 or i == k) and c_max > 0 and k < len(a) - 1
        weak = ref > 0 and slopes[i] < 0.6 * ref and lo >= a_max - 4.0
        if not (near_max or weak):
            continue
        mid = round(round(0.5 * (lo + hi) / min_step) * min_step, 4)
        if lo + 1e-6 < mid < hi - 1e-6 and mid not in taken:
            add.append(mid)
            taken.add(mid)
    # Depois do estol: um ponto bem abaixo do CLmax já mostra a queda.
    after = [(x, cl) for x, cl in ok if x > a_max + 1e-9 and cl < (1.0 - stall_drop) * c_max]
    cut = min((x for x, _ in after), default=None)
    bad = sorted(x for x, (cl, good) in points.items() if not good and x > a_max + 1e-9)
    for x1, x2 in zip(bad, bad[1:]):
        between = [x for x, _ in ok if x1 < x < x2]
        if not between:
            cut = x2 if cut is None else min(cut, x2)
            break
    if cut is not None:
        drop = [x for x in planned if x > cut + 1e-9]
    return sorted(add), sorted(drop)


def _run_chained(alphas: List[float], one: Callable[..., PolarPoint], good: Dict[float, Path],
                 lock: threading.Lock, nearest_source: Callable[..., Optional[Path]], cs: CaseSettings,
                 workers: int, cancelled: Callable[[], bool], message: Callable[[str], None],
                 report: Callable[..., None] = lambda *_a, **_k: None,
                 known_cl: Optional[Dict[float, float]] = None) -> List[PolarPoint]:
    """Fila da continuação: roda primeiro os ângulos vizinhos de um já
    convergido (partindo dele); sem nenhum, começa do zero pelo ângulo de
    partida. Duas frentes (para cima e para baixo) andam em paralelo; com 3
    ou mais processos abre uma 2ª semente na parte alta da faixa colada
    (perto de α de partida + 7°). Com ``cs.adaptive`` acrescenta ângulos perto
    do estol e pula os de depois dele."""
    from concurrent.futures import FIRST_COMPLETED, wait

    pending = sorted({round(float(a), 4) for a in alphas})
    all_known = sorted(set(pending) | set(good))
    steps = np.diff(all_known) if len(all_known) > 1 else np.array([2.0])
    step = float(np.min(steps[steps > 1e-6])) if np.any(steps > 1e-6) else 2.0
    near = min(max(1.6 * step, 0.6), float(cs.warm_max_gap))
    results: Dict[float, PolarPoint] = {}
    finished: Dict[float, Tuple[float, bool]] = {a: (cl, True) for a, cl in (known_cl or {}).items()}
    running: Dict[Any, float] = {}
    seeds: List[float] = []
    max_seeds = 2 if workers >= 3 else 1
    if workers > 4:
        message(f"Continuação: até 4 ângulos por vez (duas sementes, cada uma com uma frente para cima e outra "
                f"para baixo); os outros {workers - 4} processo(s) ficam livres. Use núcleos por ângulo (MPI) "
                "para aproveitá-los.")

    def pick() -> Optional[Tuple[float, Optional[Path]]]:
        with lock:
            known = dict(good)
        busy = set(running.values())
        ready = []
        for a in pending:
            if a in busy:
                continue
            cands = [(abs(a - k), k) for k in known if 1e-6 < abs(a - k) <= near + 1e-9]
            if cands:
                d, k = min(cands)
                ready.append((d, abs(a - cs.start_alpha), a, known[k]))
        if ready:
            _d, _s, a, src = min(ready)
            return a, src
        anchors = list(known) + list(busy) + seeds
        if running and len(seeds) < max_seeds:
            # 2ª semente: longe de tudo que já existe, na parte alta da faixa colada.
            free = [a for a in pending if -1.0 <= a <= cs.start_alpha + 8.0
                    and all(abs(a - x) > 2.0 * cs.warm_max_gap - 1e-9 for x in anchors)]
            if free:
                a = min(free, key=lambda x: (abs(x - (cs.start_alpha + 7.0)), x))
                seeds.append(a)
                message(f"Continuação: 2ª semente em α = {a:+.1f}° (do zero) para usar os processos livres.")
                return a, None
        if running:
            return None
        far = [(abs(a - k), a, known[k]) for a in pending for k in known
               if 1e-6 < abs(a - k) <= cs.warm_max_gap + 1e-9]
        if far:
            _d, a, src = min(far)
            return a, src
        a = continuation_order(pending, cs.start_alpha)
        seeds.append(a)
        message(f"Continuação: começando por α = {a:+.1f}° do zero; os vizinhos partem dele.")
        return a, None

    def adapt() -> None:
        if not getattr(cs, "adaptive", False):
            return
        planned = list(pending) + list(running.values())
        add, drop = adaptive_plan(finished, planned, cs.adaptive_min_step, cs.stall_drop)
        drop = [a for a in drop if a in pending]
        for a in drop:
            pending.remove(a)
            pt = PolarPoint(alpha=a, status=SKIPPED_STATUS)
            results[a] = pt
            report(a, state=SKIPPED_STATUS, point=pt)
        if drop:
            message("Estol já passou: pulando " + ", ".join(f"{a:+.1f}°" for a in drop) + ".")
        lo, hi = (min(alphas), max(alphas)) if alphas else (-90.0, 90.0)
        add = [a for a in add if lo - 1e-9 <= a <= hi + 1e-9 and a not in results]
        for a in add:
            pending.append(a)
            report(a, state="na fila", max_iterations=cs.iterations, added=True)
        if add:
            pending.sort()
            message("Refinando perto do estol: acrescentando " + ", ".join(f"{a:+.2g}°" for a in add) + ".")

    cap = min(workers, 2 * max_seeds)
    with ThreadPoolExecutor(max_workers=max(cap, 1)) as pool:
        while pending or running:
            while pending and len(running) < cap and not cancelled():
                choice = pick()
                if choice is None:
                    break
                a, src = choice
                pending.remove(a)
                running[pool.submit(one, a, src)] = a
            if not running:
                break
            done, _ = wait(list(running), timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done:
                a = running.pop(fut)
                try:
                    pt = fut.result()
                except Exception as exc:  # noqa: BLE001
                    pt = PolarPoint(alpha=a, status=f"falhou: {exc}")
                results[a] = pt
                finished[a] = (pt.cl, pt.status in WARM_OK_STATUS)
            if done and not cancelled():
                adapt()
    for a in pending:  # cancelados antes de começar
        results[a] = one(a)
    return [results[a] for a in sorted(results)]


def _run_descent(results: Sequence[PolarPoint], good: Dict[float, Path], root: Path,
                 one: Callable[..., PolarPoint], cs: CaseSettings,
                 message: Callable[[str], None]) -> List[PolarPoint]:
    """Ramo de descida da histerese: parte do ângulo mais alto já calculado
    depois do CLmax e desce, cada ângulo a partir do anterior, até 2 passos
    abaixo do CLmax (casos ``aXX_d``)."""
    main = [p for p in results if not p.branch and p.status not in ("cancelado", SKIPPED_STATUS)
            and not str(p.status).startswith("falhou")]
    ok = [p for p in main if p.status in WARM_OK_STATUS and math.isfinite(p.cl)]
    if len(ok) < 3:
        message("Histerese: poucos ângulos assentados na subida; ramo de descida não rodado.")
        return []
    pmax = max(ok, key=lambda p: p.cl)
    above = [p for p in main if p.alpha > pmax.alpha + 1e-9 and latest_time_dir(root / f"a{p.alpha:+06.2f}")]
    if not above:
        message("Histerese: a subida não passou do CLmax; ramo de descida não rodado (aumente o α final).")
        return []
    top = max(above, key=lambda p: p.alpha)
    alphas = sorted({p.alpha for p in main}, reverse=True)
    steps = np.diff(sorted(alphas))
    step = float(np.median(steps)) if steps.size else 1.0
    desc = [a for a in alphas if pmax.alpha - 2.0 * step - 1e-9 <= a < top.alpha - 1e-9]
    message(f"Histerese: descendo de {top.alpha:+.1f}° até {min(desc, default=top.alpha):+.1f}°, cada ângulo a "
            "partir do anterior (ramo de descida).")
    src: Optional[Path] = root / f"a{top.alpha:+06.2f}"
    out: List[PolarPoint] = []
    for a in desc:
        pt = one(a, src, branch="d")
        out.append(pt)
        case = root / f"a{a:+06.2f}_d"
        if pt.status == "cancelado":
            break
        if latest_time_dir(case) is not None and not str(pt.status).startswith("falhou"):
            src = case
    return out


def surface_post(case: Path, reynolds: float, point: "PolarPoint", info: Dict[str, object],
                 message: Callable[[str], None] = lambda _m: None) -> None:
    """y⁺ obtido, transição (γ e mínimo de Cf) e bolhas ao fim de um ângulo.

    Usa a média da janela (``wall_mean.npz``) quando existe. Grava
    ``superficie.npz`` (x, Cp, Cf, y⁺, γ por face) e o resumo em ``info``;
    avisa quando o y⁺ passa de 2 (o γ-Reθ pede y⁺ ≲ 1 em toda a superfície).
    """
    from flow import cfd_post

    try:
        case = Path(case)
        z = dict(np.load(case / "wall_mean.npz")) if (case / "wall_mean.npz").is_file() else None
        if z is not None:
            dist = cfd_post.wall_distribution(case, reynolds, arrays=z, gamma=z.get("gamma"))
        else:
            dist = cfd_post.wall_distribution(case, reynolds, time_dir=latest_time_dir(case))
        last = latest_time_dir(case)
        if "gamma" not in dist and last is not None and (last / "gammaInt").is_file():
            dist["gamma"] = cfd_post.near_wall_max(case, cfd_post._internal(last / "gammaInt"))
        yp = cfd_post.yplus_summary(dist)
        tr = cfd_post.transition_and_bubbles(dist)
        np.savez(case / "superficie.npz", **{k: np.asarray(v) for k, v in dist.items()})
        info["yplus"] = yp
        info["transition"] = {side: {"xtr_gamma": t.get("xtr_gamma"), "xtr_cf": t.get("xtr_cf"),
                                     "separations": [list(map(float, b)) for b in t.get("separations", [])]}
                              for side, t in tr.items()}
        point.yplus_max = float(yp.get("max", float("nan")))
        point.xtr_top = float(tr.get("extradorso", {}).get("xtr_gamma", float("nan")))
        point.xtr_bot = float(tr.get("intradorso", {}).get("xtr_gamma", float("nan")))
        if math.isfinite(point.yplus_max) and point.yplus_max > 2.0:
            message(f"α = {point.alpha:+.1f}°: y⁺ máximo {point.yplus_max:.1f} em x/c = {yp.get('x_max', 0):.2f} "
                    f"({100 * yp.get('frac_above_1', 0):.0f}% da superfície acima de 1); o γ-Reθ pede y⁺ ≲ 1: "
                    "diminua o y⁺ alvo da malha.")
    except Exception as exc:  # noqa: BLE001 - ângulo sem campos
        info["surface_error"] = str(exc)


def run_polar(
    x: np.ndarray, y: np.ndarray, name: str, alphas: Sequence[float], workdir: Path | str,
    case_settings: Optional[CaseSettings] = None, mesh_settings: Optional[MeshSettings] = None,
    workers: int = 2, launcher: str = "auto", bashrc: Optional[str] = None,
    message: Callable[[str], None] = lambda _m: None,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Optional[Callable[[float, Dict[str, object]], None]] = None,
    export_dir: Optional[Path | str] = None,
    root_name: Optional[str] = None,
) -> List[PolarPoint]:
    """Roda a polar RANS: uma malha, um caso por ângulo, ``workers`` em paralelo.

    ``progress(alpha, estado)`` recebe, por ângulo: ``state`` (``na fila``,
    ``preparando``, ``rodando``, ``URANS`` ou o status final), ``iteration``,
    ``max_iterations``, ``residuals``, ``residual_targets``, ``elapsed``,
    ``eta`` [s], ``cl``/``cd`` do último instante gravado e, no fim, ``point``.

    Na pasta da polar ficam ``_malha/mesh_info.json`` (malha e qualidade) e
    ``run_info.json`` (ajustes e turbulência); em cada ângulo,
    ``monitors.csv`` (CL, CD, CM por iteração gravada) e ``case_info.json``.
    """
    from dataclasses import asdict

    from flow.cfd_post import monitor_stability, write_monitors

    def report(alpha: float, **info) -> None:
        if progress is not None:
            try:
                progress(float(alpha), info)
            except Exception:  # noqa: BLE001
                pass

    from dataclasses import replace as _replace

    cs = case_settings or CaseSettings()
    ms = mesh_settings or MeshSettings()
    launcher = resolve_launcher(launcher)
    rc = find_bashrc(launcher, bashrc)
    version = openfoam_version(launcher, rc)
    if cs.function_objects is None:
        cs = _replace(cs, function_objects=function_objects_ok(version, rc))
    message(f"OpenFOAM {version or '?'} ({rc}); CL/CD/CM "
            + ("a cada iteração (forceCoeffs)" if cs.function_objects else
               f"integrados pelo programa a cada {cs.write_interval} iterações")
            + (f"; {cs.procs} núcleos por ângulo (MPI)" if cs.procs > 1 else "") + ".")
    base = case_directory(workdir, launcher, message)
    rel_root = root_name or f"{_safe(name)}_Re{int(round(cs.reynolds))}"
    root = base / rel_root
    root.mkdir(parents=True, exist_ok=True)
    # Solvers de uma execução anterior desta mesma polar (cancelada ou com o
    # programa fechado à força) ainda rodando: as pastas vão ser recriadas.
    killed = stop_orphans(launcher, under=root)
    if killed:
        message(f"{killed} simpleFoam de uma execução anterior desta polar encerrado(s).")
    mesh_case = root / "_malha"
    signature = mesh_signature(x, y, cs.reynolds, ms)
    old_mesh = read_json(mesh_case / "mesh_info.json") if mesh_case.is_dir() else {}
    if (old_mesh.get("signature") == signature
            and (mesh_case / "constant" / "polyMesh" / "points").is_file()
            and (mesh_case / "constant" / "wall_geometry.npz").is_file()):
        # Mesma malha da rodada anterior: reaproveita (e os ângulos novos podem
        # partir dos campos dos já resolvidos).
        mesh = old_mesh
        message(f"Malha da rodada anterior reaproveitada ({int(mesh['stats']['cells']):,} células).")
    else:
        if mesh_case.exists():
            shutil.rmtree(mesh_case, ignore_errors=True)
        mesh = prepare_mesh(x, y, mesh_case, cs.reynolds, ms, cs, launcher, rc, message)
        mesh["signature"] = signature
        write_json(mesh_case / "mesh_info.json", mesh)
        if old_mesh:
            message("Malha diferente da rodada anterior desta polar: os ângulos novos partem do zero, e os "
                    "antigos que ficarem na polar foram calculados na outra malha.")
    if ms.block_on_quality and mesh["issues"]:
        raise RuntimeError("Malha reprovada nos limites de qualidade: " + "; ".join(mesh["issues"]))
    turb = inlet_turbulence(cs, ms.radius)
    targets = {"p": cs.residual_p, "U": cs.residual_u, "Ux": cs.residual_u, "Uy": cs.residual_u,
               "k": cs.residual_turbulence, "omega": cs.residual_turbulence,
               "ReThetat": cs.residual_turbulence, "gammaInt": cs.residual_turbulence}
    prev_run = read_json(root / "run_info.json")
    all_alphas = sorted({round(float(a), 4) for a in alphas}
                        | ({round(float(a), 4) for a in prev_run.get("alphas", [])}
                           if prev_run.get("mesh_signature") == signature else set()))
    write_json(root / "run_info.json", {
        "name": name, "alphas": all_alphas, "mesh_signature": signature, "case": asdict(cs), "mesh": asdict(ms),
        "coords": {"x": [float(v) for v in x], "y": [float(v) for v in y]},
        "turbulence": turb, "retheta_t": retheta_t(turb["tu_le"]), "residual_targets": targets,
        "launcher": launcher, "openfoam_version": version, "bashrc": rc,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    if turb.get("viscosity_ratio_le", 1.0) and math.isfinite(turb.get("viscosity_ratio_le", float("nan"))) \
            and turb["viscosity_ratio_le"] > cs.viscosity_ratio * 1.01:
        message(f"Turbulência: para Tu = {cs.turbulence_intensity * 100:.2f}% chegar ao bordo de "
                f"ataque a razão de viscosidade foi elevada para {turb['viscosity_ratio_le']:.1f}.")
    message(f"Turbulência: Tu na entrada {turb['tu_in'] * 100:.3f}% → {turb['tu_le'] * 100:.3f}% "
            f"esperado no bordo de ataque ({turb['distance']:.0f} cordas).")

    rr = tuple(cs.ramp_relax) + (0.55, 0.25, 0.5, 0.45)[len(tuple(cs.ramp_relax)):]
    ramp_relax = {"U": float(rr[0]), "p": float(rr[1]), "turbulence": float(rr[2]), "transition": float(rr[3])}
    run_set = {round(float(a), 4) for a in alphas}
    export_root = Path(export_dir) / rel_root if export_dir is not None else None
    good_lock = threading.Lock()
    # Ângulos já resolvidos nesta malha (rodadas anteriores) que não vão ser
    # refeitos agora: partidas possíveis para os novos.
    # (Sem a continuação, só servem para repetir um ângulo que entrou em ciclo oscilatório.)
    good: Dict[float, Path] = {a: d for a, d in warm_sources([root], signature).items() if a not in run_set}

    def nearest_source(alpha: float, max_gap: Optional[float] = None) -> Optional[Path]:
        gap = float(cs.warm_max_gap if max_gap is None else max_gap)
        with good_lock:
            cands = [(abs(a - alpha), a, d) for a, d in good.items() if 1e-6 < abs(a - alpha) <= gap + 1e-9]
        return min(cands)[2] if cands else None

    def one(alpha: float, source: Optional[Path] = None, branch: str = "") -> PolarPoint:
        """Um ângulo. ``branch="d"``: ramo de descida da histerese (caso ``aXX_d``)."""

        def rep_(a: float, **info) -> None:
            if branch:
                info["branch"] = "descida"
            report(a, **info)

        point = PolarPoint(alpha=float(alpha), branch="descida" if branch else "")
        if cancelled():
            point.status = "cancelado"
            rep_(alpha, state="cancelado", point=point)
            return point
        rep_(alpha, state="preparando", max_iterations=cs.iterations)
        case = root / (f"a{alpha:+06.2f}" + (f"_{branch}" if branch else ""))

        def prepare(first_order: bool, relaxed: bool = False, warm: Optional[Path] = None,
                    settings: Optional[CaseSettings] = None, ramp_its: int = 0) -> bool:
            """Escreve o caso; com ``warm``, parte dos campos do vizinho. Devolve
            se a partida a quente deu certo."""
            if case.exists():
                shutil.rmtree(case, ignore_errors=True)
            shutil.copytree(mesh_case / "constant" / "polyMesh", case / "constant" / "polyMesh")
            shutil.copy2(mesh_case / "constant" / "wall_geometry.npz",
                         case / "constant" / "wall_geometry.npz")
            st_ = _replace(settings or cs, function_objects=cur["fo"])
            write_case(case, alpha, st_, radius=ms.radius, first_order=first_order, relaxed=relaxed,
                       ramp=ramp_relax if ramp_its > 0 else None)
            monitor["ramp_until"] = int(ramp_its)
            monitor["ramp_final"] = (st_, first_order, relaxed)
            if warm is not None:
                copied = warm_start_fields(case, warm)
                if copied:
                    return True
                message(f"α = {alpha:+.1f}°: não deu para ler os campos de {Path(warm).name}; partindo do zero.")
            return False

        message(f"α = {alpha:+.1f}°: simpleFoam ({cs.model}, {cs.iterations} iterações máx.)…")
        monitor: Dict[str, object] = {}
        cur = {"fo": bool(cs.function_objects)}
        wi_m = max(min(int(cs.write_interval), int(cs.iterations)), 1)

        def n_win() -> int:
            step = 1 if cur["fo"] else wi_m
            return max(int(math.ceil(cs.average_window / step)), 3)

        def reset() -> None:
            monitor.update(last_cl_t=-1, cl=float("nan"), cd=float("nan"), last=0.0,
                           hist=[], stopped_at=0, diverged=False, ramp_until=0, ramp_done=False,
                           osc_abort=0, checked=0)

        def settled() -> List:
            """Histórico depois do arranque suave (o que vale para médias e parada)."""
            r_end = int(monitor.get("ramp_until") or 0)
            return [r for r in monitor["hist"] if r[0] > r_end] if r_end else monitor["hist"]

        def ramp_check(it: int) -> None:
            r_end = int(monitor.get("ramp_until") or 0)
            if r_end and not monitor["ramp_done"] and it >= r_end:
                st_, fo_, rx_ = monitor["ramp_final"]
                write_numerics(case, st_, first_order=fo_, relaxed=rx_)
                monitor["ramp_done"] = True
                message(f"α = {alpha:+.1f}°: arranque suave concluído em {it} iterações; seguindo com "
                        + ("2ª ordem" if st_.turbulence_schemes == "second" and not fo_ else "1ª ordem")
                        + (" e SIMPLE clássico." if rx_ else " e SIMPLEC."))

        def oscillating() -> bool:
            """Ciclo oscilatório forte já depois do arranque: não vai virar
            solução permanente, e esperar o fim só gasta horas."""
            if not cs.oscillation_abort or monitor["stopped_at"]:
                return False
            h = settled()
            nw = n_win()
            if len(h) < 2 * nw or h[-1][0] - h[0][0] < cs.oscillation_check:
                return False
            last = np.array([r[1] for r in h[-nw:]])
            return oscillation_level(float(last.mean()), float(last.std())) == "forte"

        def stable() -> bool:
            h = settled()
            nw = n_win()
            if len(h) < 2 * nw or h[-1][0] < cs.min_iterations + int(monitor.get("ramp_until") or 0):
                return False
            new = np.array([r[1:] for r in h[-nw:]])
            old = np.array([r[1:] for r in h[-2 * nw:-nw]])
            m_new, m_old = new.mean(axis=0), old.mean(axis=0)
            d_cl = abs(m_new[0] - m_old[0]) <= max(cs.stop_tol_cl * abs(m_new[0]), 0.005)
            d_cd = abs(m_new[1] - m_old[1]) <= max(cs.stop_tol_cd * abs(m_new[1]), 0.0005)
            d_cm = abs(m_new[2] - m_old[2]) <= max(cs.stop_tol_cm * abs(m_new[2]), 0.002)
            return bool(d_cl and d_cd and d_cm)

        def poll(elapsed: float) -> None:
            if elapsed - monitor["last"] < 2.0:
                return
            monitor["last"] = elapsed
            st = log_status(case)
            it = int(st["iteration"])
            ramp_check(it)
            if cur["fo"]:
                h = fo_history(case)
                if h:
                    monitor["hist"] = h
                    t_w, cl_w, cd_w = int(h[-1][0]), h[-1][1], h[-1][2]
                    monitor.update(cl=cl_w, cd=cd_w, last_cl_t=t_w)
                    # |CL| de 10⁴ não acontece nem no transitório inicial: é a
                    # solução explodindo, e esperar o sigFpe só perde tempo.
                    big = max(abs(cl_w), abs(cd_w))
                    if not np.isfinite(big) or big > 1e4 or (t_w >= 300 and big > 1e3):
                        monitor["diverged"] = True
                    if (cs.auto_stop and not monitor["stopped_at"] and t_w < cs.iterations
                            and t_w - monitor.get("checked", 0) >= 25):
                        monitor["checked"] = t_w
                        if stable() and request_stop(case):
                            monitor["stopped_at"] = t_w
                            message(f"α = {alpha:+.1f}°: médias de CL, CD e CM estáveis em {t_w} "
                                    "iterações, parando.")
                        elif oscillating() and request_stop(case):
                            monitor["stopped_at"] = monitor["osc_abort"] = t_w
                            message(f"α = {alpha:+.1f}°: ciclo oscilatório forte em {t_w} iterações; "
                                    "interrompendo.")
            # CL do último instante gravado (a cada write_interval iterações).
            newest = (it // max(cs.write_interval, 1)) * max(cs.write_interval, 1)
            if not cur["fo"] and newest > monitor["last_cl_t"] and newest > 0:
                cl_w, cd_w, cm_w, t_w = latest_written_coeffs(case, alpha, cs.reynolds)
                t_w = int(t_w)
                # No começo do transitório CL passa de 50 (até centenas) sem a solução estar
                # divergindo (malhas finas, campo uniforme): só vale depois de
                # 300 iterações. Divergência de verdade derruba o solver (sigFpe).
                big = max(abs(cl_w), abs(cd_w)) if np.isfinite(cl_w) and np.isfinite(cd_w) else float("inf")
                if t_w > monitor["last_cl_t"] and (big > 1e4 or (t_w >= 300 and big > 1e3)):
                    monitor["diverged"] = True
                if t_w > monitor["last_cl_t"] and np.isfinite(cl_w) and np.isfinite(cd_w):
                    monitor.update(cl=cl_w, cd=cd_w, last_cl_t=t_w)
                    monitor["hist"].append((t_w, cl_w, cd_w, cm_w))
                    if (cs.auto_stop and not monitor["stopped_at"] and t_w < cs.iterations
                            and stable() and request_stop(case)):
                        monitor["stopped_at"] = t_w
                        message(f"α = {alpha:+.1f}°: médias de CL, CD e CM estáveis em {t_w} "
                                "iterações, parando.")
                    elif (not monitor["stopped_at"] and t_w < cs.iterations and oscillating()
                          and request_stop(case)):
                        monitor["stopped_at"] = monitor["osc_abort"] = t_w
                        message(f"α = {alpha:+.1f}°: ciclo oscilatório forte em {t_w} iterações; "
                                "interrompendo.")
            rate = it / elapsed if elapsed > 0 and it > 0 else 0.0
            rep_(alpha, state="rodando", iteration=it, max_iterations=cs.iterations,
                   residuals=st["residuals"], residual_targets=targets,
                   elapsed=elapsed, eta=(cs.iterations - it) / rate if rate else float("nan"),
                   cl=monitor["cl"], cd=monitor["cd"], cl_iteration=monitor["last_cl_t"],
                   ramp_until=int(monitor.get("ramp_until") or 0),
                   error=st["error"], stopping=bool(monitor["stopped_at"]))

        def solve(att: Dict[str, Any]) -> int:
            reset()
            warm_ok = prepare(att["fo"], att["rx"], warm=att.get("warm"), settings=att.get("settings"),
                              ramp_its=att["ramp"] if not att.get("warm") else cs.warm_ramp_iterations)
            if att.get("warm") is not None and not warm_ok:
                # Sem os campos do vizinho: do zero, com o arranque suave.
                att["warm"] = None
                prepare(att["fo"], att["rx"], settings=att.get("settings"), ramp_its=att["ramp"])
            att["warm_used"] = att.get("warm") if warm_ok else None
            rep_(alpha, state="rodando", iteration=0, max_iterations=cs.iterations, restart=True,
                 warm_from=Path(att["warm_used"]).name if att.get("warm_used") else "",
                 ramp_until=int(monitor.get("ramp_until") or 0))
            code = run_solver(case, launcher, rc, cancelled=lambda: cancelled() or monitor["diverged"],
                              on_poll=poll, potential_init=att["pot"] and not warm_ok,
                              soft_stop=lambda: bool(monitor["stopped_at"]), procs=cs.procs)
            if int(cs.procs) > 1 and not cancelled():
                reconstruct(case, launcher, rc)
            if cur["fo"]:
                h = fo_history(case)
                if h:
                    monitor["hist"] = h
                elif log_status(case)["iteration"] < 5:
                    # A instalação não aceitou o function object: segue sem.
                    message(f"α = {alpha:+.1f}°: function objects falharam; seguindo com CL/CD "
                            "integrados pelo programa.")
                    cur["fo"] = False
            return code

        def failed(code: int) -> bool:
            return bool(monitor["diverged"] or code != 0 or log_status(case)["error"])

        second = cs.turbulence_schemes == "second"
        ramp = max(int(cs.ramp_iterations), 0)
        # SIMPLE clássico (não consistente, p relaxado a 0,3): mais lento,
        # mas estável onde o SIMPLEC explode no transitório inicial. Em malhas
        # finas (≳ 90 mil elementos, domínio grande) o SIMPLEC explodiu em
        # todos os testes, então já começa pelo clássico.
        fine = int(mesh["stats"]["cells"]) > 90_000
        algorithm = str(getattr(cs, "algorithm", "auto")).lower()
        if algorithm == "simple" or (algorithm == "auto" and fine):
            cold = [(cs.potential_init, False, True)] if algorithm == "simple" else [(False, False, True)]
            if algorithm == "simple" and cs.potential_init:
                cold.append((False, False, True))
        else:
            cold = [(cs.potential_init, False, False)]
            if cs.potential_init:
                cold.append((False, False, False))
            if algorithm == "auto":
                cold.append((False, False, True))
        if second:
            cold.append((False, True, True))
        attempts: List[Dict[str, Any]] = []
        rx0 = cold[0][2]
        if source is not None:
            attempts.append({"warm": Path(source), "pot": False, "fo": False, "rx": rx0, "ramp": ramp})
        attempts += [{"warm": None, "pot": pot, "fo": fo, "rx": rx, "ramp": ramp} for pot, fo, rx in cold]
        damped = _replace(cs, algorithm="simple", relax_u=min(cs.relax_u, 0.5), relax_p=min(cs.relax_p, 0.2),
                          relax_turbulence=min(cs.relax_turbulence, 0.4),
                          relax_transition=min(cs.relax_transition, 0.35))
        code = 0
        used_first = not second
        relaxed_used = False
        retried_osc = False
        k = 0
        last_att: Dict[str, Any] = attempts[0]
        while k < len(attempts):
            att = attempts[k]
            if k and not att.get("osc_retry"):
                prev = attempts[k - 1]
                why = ("partindo do vizinho" if prev.get("warm_used") else
                       "partindo do escoamento potencial" if prev["pot"] else
                       ("com SIMPLE clássico" if prev["rx"] else "com SIMPLEC"))
                nxt = ("do zero" + (" (arranque suave)" if att["ramp"] else "")
                       + (f" com SIMPLE clássico (p relaxado a {cs.relax_p:g})" if att["rx"] else "")
                       + (" e 1ª ordem na turbulência" if att["fo"] and second else ""))
                message(f"α = {alpha:+.1f}°: divergiu {why}; repetindo {nxt}.")
            elif att.get("warm") is not None and not att.get("osc_retry"):
                message(f"α = {alpha:+.1f}°: partindo dos campos convergidos de {Path(att['warm']).name} "
                        "(só a direção do escoamento livre muda).")
            elif not att.get("osc_retry") and att["ramp"]:
                message(f"α = {alpha:+.1f}°: do zero, com arranque suave ({att['ramp']} iterações em 1ª ordem, "
                        f"SIMPLE clássico, U {ramp_relax['U']:g}, p {ramp_relax['p']:g}, k/ω "
                        f"{ramp_relax['turbulence']:g}, Reθt/γ {ramp_relax['transition']:g}).")
            used_first = att["fo"] or not second
            relaxed_used = att["rx"] or att.get("settings") is not None
            last_att = att
            code = solve(att)
            if cancelled():
                break
            if monitor["osc_abort"] and not retried_osc:
                retried_osc = True
                src_now = (nearest_source(alpha) if nearest_source is not None and not branch else None) or att.get("warm_used")
                message(f"α = {alpha:+.1f}°: repetindo uma vez "
                        + (f"a partir de {Path(src_now).name}" if src_now else "do zero (arranque mais longo)")
                        + " com SIMPLE clássico e sub-relaxação menor (U 0,5, p 0,2, k/ω 0,4, Reθt/γ 0,35).")
                attempts.insert(k + 1, {"warm": src_now, "pot": cs.potential_init and not src_now, "fo": att["fo"],
                                        "rx": True, "ramp": ramp * 2 if not src_now else ramp,
                                        "settings": damped, "osc_retry": True})
                k += 1
                continue
            if not failed(code):
                break
            k += 1
        point.scheme = ("1ª ordem" if not second else
                        ("1ª ordem (2ª divergiu)" if used_first else "2ª ordem"))
        if relaxed_used:
            point.scheme += ", SIMPLE clássico"
        if last_att.get("warm_used"):
            point.scheme += f", partida de {Path(last_att['warm_used']).name}"
        elif last_att["ramp"]:
            point.scheme += ", arranque suave"
        if cancelled():
            point.status = "cancelado"
            rep_(alpha, state="cancelado", point=point)
            return point
        try:
            if monitor["hist"]:
                write_monitors(case / "monitors.csv", monitor["hist"])
            if monitor["diverged"] or failed(code):
                raise ValueError("divergiu em todas as tentativas")
            wi = max(min(cs.write_interval, cs.iterations), 1)
            fo_rows = fo_history(case) if cur["fo"] else []
            wall_check = None
            if fo_rows:
                arr = np.asarray(fo_rows)
                tail = arr[arr[:, 0] > arr[-1, 0] - cs.average_window]
                cl, cd, cm = (float(tail[:, c].mean()) for c in (1, 2, 3))
                std = float(tail[:, 1].std())
                point.cd_std, point.cm_std = float(tail[:, 2].std()), float(tail[:, 3].std())
                n = int(arr[-1, 0])
                try:
                    fh = field_history(case, alpha, cs.reynolds)
                    wall_check = {"cl": float(np.mean(fh["Cl"])), "cd": float(np.mean(fh["Cd"])),
                                  "cm": float(np.mean(fh["Cm"]))}
                except (FileNotFoundError, ValueError):
                    pass
            else:
                coeffs = field_history(case, alpha, cs.reynolds)
                k = max(int(math.ceil(cs.average_window / wi)), 1)
                cl = float(np.mean(coeffs["Cl"][-k:]))
                cd = float(np.mean(coeffs["Cd"][-k:]))
                cm = float(np.mean(coeffs["Cm"][-k:]))
                many = len(coeffs["Cl"]) > 1
                std = float(np.std(coeffs["Cl"][-k:])) if many else 0.0
                point.cd_std = float(np.std(coeffs["Cd"][-k:])) if many else 0.0
                point.cm_std = float(np.std(coeffs["Cm"][-k:])) if many else 0.0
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
            rep_(alpha, state="falhou", point=point, error=st["error"] or str(exc),
                   iteration=st["iteration"], max_iterations=cs.iterations)
            write_json(case / "case_info.json", {"alpha": alpha, "status": point.status,
                                                 "scheme": point.scheme})
            return point
        point.cl, point.cd, point.cm, point.cl_std, point.iterations = cl, cd, cm, std, n
        point.steady_cl, point.steady_cd = cl, cd
        converged_at = solver_converged(case)
        osc = oscillation_level(cl, std)
        drift = window_drift(monitor["hist"], cs.average_window)
        if osc != "forte" and np.isfinite(drift) and drift > max(0.02, 0.05 * abs(cl)):
            # A média muda de uma janela para outra: o SIMPLE está vagando
            # entre estados (bolha que estoura e se refaz), e o valor final
            # depende de onde a janela caiu.
            osc = "forte"
            message(f"α = {alpha:+.1f}°: a média de CL varia {drift:.3f} entre as 3 últimas janelas; "
                    "sem solução permanente (use URANS ou Tu maior nesse ângulo).")
        if not np.isfinite(cl):
            point.status = "falhou"
        elif osc == "forte":
            # Média estável não basta: com CL oscilando ±30% (pós-estol) a média
            # de uma janela não representa nada físico.
            point.status = "oscilante"
        elif osc == "moderada":
            point.status = "média (oscila)"
        elif monitor["stopped_at"]:
            point.status = "média estável"
        elif std > max(0.005, 0.02 * abs(cl)):
            point.status = "média (oscila)"
        elif converged_at is not None or n < cs.iterations:
            point.status = "convergiu"
        else:
            point.status = "limite de iterações"
        hist = np.asarray(monitor["hist"]) if monitor["hist"] else None
        win = max(int(math.ceil(cs.average_window / (1 if fo_rows else wi))), 2)
        info: Dict[str, object] = {
            "alpha": alpha, "scheme": point.scheme, "steady_status": point.status,
            "iterations": n, "converged_at": converged_at, "stopped_at": monitor["stopped_at"],
            "steady": {"cl": cl, "cd": cd, "cm": cm, "cl_std": std, "cd_std": point.cd_std,
                       "cm_std": point.cm_std},
            "final_residuals": log_status(case)["residuals"],
            "function_objects": bool(fo_rows), "procs": int(cs.procs),
            "mesh_signature": signature, "branch": "descida" if branch else "",
            "warm_start_from": str(last_att.get("warm_used") or ""),
            "ramp_iterations": int(monitor.get("ramp_until") or 0),
            "oscillation_abort": int(monitor.get("osc_abort") or 0),
            "oscillation_retry": bool(retried_osc),
            "window_drift_cl": drift,
            "wall_integration_check": wall_check,
            "stability": ({nm: monitor_stability(hist[:, c], win)
                           for nm, c in (("CL", 1), ("CD", 2), ("CM", 3))} if hist is not None else {}),
        }
        message(f"α = {alpha:+.1f}°: CL = {cl:.4f}, CD = {cd:.5f}, CM = {cm:.4f} ({point.status})")
        try:
            # Campos médios da janela (os instantes guardados): o SIMPLE com
            # bolha laminar oscila, e um instante isolado mostra vórtices que
            # não estão na média.
            tw = written_times(case)
            if tw:
                Us = [cell_field(case, nm, "U") for _t, nm in tw]
                ps = [cell_field(case, nm, "p") for _t, nm in tw]
                np.savez(case / "campos_media.npz", U=np.mean(Us, axis=0), p=np.mean(ps, axis=0),
                         t0=tw[0][0], t1=tw[-1][0], n=len(tw))
        except Exception as exc:  # noqa: BLE001
            info["mean_fields_error"] = str(exc)
        try:
            from flow.cfd_post import mean_wall_arrays

            z = mean_wall_arrays(case)
            if z is not None:
                np.savez(case / "wall_mean.npz", **{k: v for k, v in z.items() if k != "times"},
                         times=np.asarray(z["times"], dtype=float))
                info["wall_mean_samples"] = int(z["n"])
        except Exception as exc:  # noqa: BLE001 - só o relatório usa
            info["wall_mean_error"] = str(exc)
        surface_post(case, cs.reynolds, point, info, message)
        if cs.urans_wanted(alpha, point.status) and not cancelled():
            try:
                u = run_urans(case, alpha, cs, ms.radius, launcher, rc, cancelled, message, rep_)
                info["urans"] = u
                if not cancelled() and np.isfinite(u["cl"]):
                    point.cl, point.cd, point.cm = u["cl"], u["cd"], u["cm"]
                    point.cl_std, point.cd_std, point.cm_std = u["cl_std"], u["cd_std"], u["cm_std"]
                    point.urans, point.status = True, "URANS"
                    point.courant_max = float(u.get("courant_max", float("nan")))
                    point.strouhal = float(u.get("strouhal", float("nan")))
                    message(f"α = {alpha:+.1f}°: URANS CL = {point.cl:.4f} ± {point.cl_std:.4f}, "
                            f"CD = {point.cd:.5f}, f·c/U = {point.strouhal:.2f}, "
                            f"Courant máx. {point.courant_max:.1f}")
            except Exception as exc:  # noqa: BLE001 - fica o resultado permanente
                info["urans_error"] = str(exc)
                message(f"α = {alpha:+.1f}°: URANS falhou ({exc}); fica o permanente ({point.status}).")
        info["status"] = point.status
        write_json(case / "case_info.json", info)
        if export_dir is not None:
            try:
                point.case_dir = str(export_case(case, Path(export_dir) / rel_root / case.name,
                                                 alpha, f"{name} · Re = {cs.reynolds:,.0f}"))
            except Exception as exc:  # noqa: BLE001
                message(f"α = {alpha:+.1f}°: não deu para salvar o cenário ({exc}).")
                point.case_dir = str(case)
        else:
            point.case_dir = str(case)
        if not branch and point.status in WARM_OK_STATUS and latest_time_dir(case) is not None:
            with good_lock:
                good[round(float(alpha), 4)] = case
        st = log_status(case)
        rep_(alpha, state=point.status, point=point, iteration=n, max_iterations=cs.iterations,
               residuals=st["residuals"], residual_targets=targets,
               elapsed=st["exec_time"], cl=point.cl, cd=point.cd)
        return point

    for a in alphas:
        report(a, state="na fila", max_iterations=cs.iterations)
    if cs.continuation:
        known_cl = {}
        for a_k, d_k in good.items():
            info_k = read_json(Path(d_k) / "case_info.json")
            cl_k = float((info_k.get("steady") or {}).get("cl", float("nan")))
            if math.isfinite(cl_k):
                known_cl[a_k] = cl_k
        results = _run_chained(list(alphas), one, good, good_lock, nearest_source, cs, max(int(workers), 1),
                               cancelled, message, report=report, known_cl=known_cl)
    else:
        with ThreadPoolExecutor(max_workers=max(int(workers), 1)) as pool:
            results = list(pool.map(one, list(alphas)))
    if cs.hysteresis and not cancelled():
        results = list(results) + _run_descent(results, good, root, one, cs, message)
    # Ângulos acrescentados pelo passo adaptativo entram na lista da polar; os pulados, não.
    run_info = read_json(root / "run_info.json")
    ran = {round(p.alpha, 4) for p in results if p.status not in ("cancelado", SKIPPED_STATUS) and not p.branch}
    skipped = {round(p.alpha, 4) for p in results if p.status == SKIPPED_STATUS}
    desc = sorted({round(p.alpha, 4) for p in results if p.branch and p.status != "cancelado"})
    if desc:
        run_info["descent_alphas"] = sorted(set(run_info.get("descent_alphas", [])) | set(desc))
    run_info["alphas"] = sorted((set(run_info.get("alphas", [])) - skipped) | ran)
    write_json(root / "run_info.json", run_info)
    if export_dir is not None:
        dest = Path(export_dir) / rel_root
        try:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copytree(mesh_case / "constant", dest / "_malha" / "constant", dirs_exist_ok=True)
            for f in ("mesh_info.json", "log.checkMesh"):
                if (mesh_case / f).is_file():
                    shutil.copy2(mesh_case / f, dest / "_malha" / f)
            shutil.copy2(root / "run_info.json", dest / "run_info.json")
        except OSError as exc:
            message(f"Não deu para copiar a malha para {dest} ({exc}).")
    return sorted(results, key=lambda p: (p.branch, p.alpha))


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
    probe = Path(path) / f"_teste_{os.getpid()}_{threading.get_ident()}"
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


#: Status de ângulos cujo resultado entra na polar.
GOOD_STATUS = ("convergiu", "média estável", "limite de iterações", "URANS", "média (oscila)")


def oscillation_level(cl: float, cl_std: float) -> str:
    """``"forte"`` (σ(CL) > máx(0,1; 15% de CL): fora da polar), ``"moderada"``
    (σ > máx(0,02; 5%): a média entra, marcada) ou ``""``."""
    if not (np.isfinite(cl) and np.isfinite(cl_std)):
        return ""
    if cl_std > max(0.1, 0.15 * abs(cl)):
        return "forte"
    if cl_std > max(0.02, 0.05 * abs(cl)):
        return "moderada"
    return ""


def window_drift(hist: Sequence[Sequence[float]], window: int, n_windows: int = 3) -> float:
    """Faixa (máx. − mín.) das médias de CL nas últimas janelas de ``window``
    iterações, até ``n_windows`` e só dentro da 2ª metade da rodada (``nan``
    se não houver histórico suficiente)."""
    h = np.asarray(hist if hist is not None else [], float)
    if h.ndim != 2 or len(h) == 0:
        return float("nan")
    t_end = h[-1, 0]
    means = []
    # Só janelas da 2ª metade da rodada: a 1ª é o transitório inicial.
    n_windows = max(min(n_windows, int((0.5 * t_end) // max(window, 1))), 2)
    for k in range(n_windows):
        sel = (h[:, 0] > t_end - (k + 1) * window) & (h[:, 0] <= t_end - k * window)
        if sel.sum() < 3:
            return float("nan") if len(means) < 2 else float(max(means) - min(means))
        means.append(float(h[sel, 1].mean()))
    return float(max(means) - min(means))


def effective_status(status: str, cl: float, cl_std: float, drift: Optional[float] = None) -> str:
    """Status reavaliado pela oscilação e pela deriva da média entre janelas
    (casos salvos por versões anteriores marcavam "média estável" mesmo com o
    CL oscilando muito)."""
    if status in ("média estável", "convergiu", "limite de iterações", "média (oscila)"):
        if drift is not None and np.isfinite(drift) and np.isfinite(cl) and drift > max(0.02, 0.05 * abs(cl)):
            return "oscilante"
        lvl = oscillation_level(cl, cl_std)
        if lvl == "forte":
            return "oscilante"
        if lvl == "moderada":
            return "média (oscila)"
    return status


def save_polar(points: Sequence[PolarPoint], name: str, reynolds: float, folder: Path | str,
               model: str = "kOmegaSSTLM", include_unconverged: bool = False) -> Optional[Path]:
    """Grava ``coef_<perfil>_Re<Re>.txt`` no formato que a seleção importa.

    Devolve ``None`` (e não grava nada) se nenhum ângulo deu resultado utilizável.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"coef_{_safe(name)}_Re{int(round(reynolds))}.txt"
    ok = [p for p in points if np.isfinite(p.cl) and (include_unconverged or p.status in GOOD_STATUS)]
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


def _saved_drift(case: Path, info: Dict[str, object]) -> Optional[float]:
    """Deriva da média de CL entre janelas de um caso salvo (do ``case_info``
    ou recalculada do ``monitors.csv``)."""
    d = info.get("window_drift_cl")
    if d is not None:
        return float(d)
    try:
        from flow.cfd_post import read_monitors

        m = read_monitors(Path(case) / "monitors.csv")
        win = int((read_json(Path(case).parent / "run_info.json").get("case") or {}).get("average_window", 1000))
        if m:
            return window_drift(np.column_stack([m["iteracao"], m["CL"]]), win)
    except Exception:  # noqa: BLE001
        pass
    return None


def saved_points(polar_dir: Path | str, branch: str = "") -> List[PolarPoint]:
    """Ângulos já salvos numa pasta de polar exportada (``case_info.json``).
    ``branch="descida"``: o ramo de descida da histerese."""
    pts = []
    for d in sorted(Path(polar_dir).glob("a*")):
        info = read_json(d / "case_info.json")
        if not info or "alpha" not in info or str(info.get("branch", "") or "") != branch:
            continue
        st = str(info.get("status", ""))
        src = info.get("urans") if st == "URANS" else info.get("steady", {})
        src = src or {}
        st = effective_status(st, float(src.get("cl", float("nan"))), float(src.get("cl_std", float("nan"))),
                              _saved_drift(d, info))
        pts.append(PolarPoint(alpha=float(info["alpha"]), cl=float(src.get("cl", float("nan"))),
                              cd=float(src.get("cd", float("nan"))), cm=float(src.get("cm", float("nan"))),
                              cl_std=float(src.get("cl_std", float("nan"))),
                              iterations=int(info.get("iterations") or 0), status=st, case_dir=str(d),
                              scheme=str(info.get("scheme", "")), branch=branch,
                              yplus_max=float((info.get("yplus") or {}).get("max", float("nan"))),
                              xtr_top=float(((info.get("transition") or {}).get("extradorso") or {})
                                            .get("xtr_gamma", float("nan")) or float("nan")),
                              xtr_bot=float(((info.get("transition") or {}).get("intradorso") or {})
                                            .get("xtr_gamma", float("nan")) or float("nan"))))
    return sorted(pts, key=lambda p: p.alpha)


def save_polar_merged(points: Sequence[PolarPoint], polar_dir: Optional[Path | str], name: str,
                      reynolds: float, folder: Path | str, model: str = "kOmegaSSTLM") -> Optional[Path]:
    """Polar com os ângulos desta rodada mais os já salvos na mesma pasta
    (rodadas anteriores do mesmo perfil e Reynolds). Os desta rodada valem
    quando o ângulo se repete."""
    merged: Dict[float, PolarPoint] = {}
    if polar_dir is not None and Path(polar_dir).is_dir():
        for p in saved_points(polar_dir):
            merged[round(p.alpha, 4)] = p
    for p in points:
        if p.branch:
            continue
        if p.status not in ("cancelado", SKIPPED_STATUS) and not (str(p.status).startswith("falhou")
                                                                 and round(p.alpha, 4) in merged):
            merged[round(p.alpha, 4)] = p
    return save_polar(sorted(merged.values(), key=lambda p: p.alpha), name, reynolds, folder, model=model)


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
    mean_file = case / "campos_media.npz"
    label = ""
    if time_dir is None and mean_file.is_file():
        z = np.load(mean_file)
        U = z["U"][:, :2].reshape(nj, ni, 2)
        p = z["p"].reshape(nj, ni)
        t_value = float(z["t1"])
        label = (f"média de {int(z['n'])} instantes, iterações {int(z['t0'])}–{int(z['t1'])}"
                 if int(z["n"]) > 1 else f"iteração {int(z['t1'])}")
    else:
        time_dir = time_dir or latest_time_dir(case)
        if time_dir is None:
            raise FileNotFoundError(f"nenhum instante gravado em {case}")
        U = _read_internal_field(time_dir / "U")[:, :2].reshape(nj, ni, 2)
        p = _read_internal_field(time_dir / "p").reshape(nj, ni)
        t_value = float(time_dir.name)
        label = f"instantâneo, iteração {t_value:g}"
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
            "time": t_value, "label": label}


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
    fig.suptitle(f"{title}  α = {alpha:+.1f}°  ({f['label']}; escoamento entrando "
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
        if (case / "steady").is_dir():
            shutil.copytree(case / "steady", dest / "steady")
        last = latest_time_dir(case)
        if last is not None:
            shutil.copytree(last, dest / last.name)
        for name in ("log.simpleFoam", "log.pimpleFoam", "log.potentialFoam", "monitors.csv",
                     "urans_monitors.csv", "urans_wall_mean.npz", "wall_mean.npz", "case_info.json",
                     "campos_media.npz"):
            if (case / name).is_file():
                shutil.copy2(case / name, dest / name)
    (dest / "case.foam").write_text("", encoding="utf-8")
    try:
        fig = build_rans_fields_figure(dest, alpha, title)
        fig.savefig(dest / "campos.png", dpi=130)
    except Exception as exc:  # noqa: BLE001 - a figura não invalida o ponto
        (dest / "campos_erro.txt").write_text(str(exc), encoding="utf-8")
    return dest

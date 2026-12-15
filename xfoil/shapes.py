"""Operações geométricas sobre perfis: flape, edição e verificações de fabricação.

Tudo trabalha sobre :class:`xfoil.geometry.Airfoil` normalizado (corda 1,
bordo de ataque em 0, ordem Selig) e devolve um perfil novo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from xfoil.geometry import Airfoil


def _cosine(n: int) -> np.ndarray:
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n)))


def _interp(surface: np.ndarray, xs: np.ndarray) -> np.ndarray:
    order = np.argsort(surface[:, 0])
    return np.interp(xs, surface[order, 0], surface[order, 1])


def decompose(airfoil: Airfoil, n: int = 161) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x, espessura, arqueamento)`` numa malha cosseno."""
    upper, lower = airfoil.surfaces()
    xs = _cosine(n)
    yu, yl = _interp(upper, xs), _interp(lower, xs)
    return xs, yu - yl, 0.5 * (yu + yl)


def compose(name: str, xs: np.ndarray, thickness: np.ndarray, camber: np.ndarray) -> Airfoil:
    """Perfil a partir de espessura e arqueamento (espessura perpendicular a x)."""
    thickness = np.array(thickness, dtype=float, copy=True)
    thickness[0] = 0.0          # bordo de ataque fechado num ponto só
    yu = camber + 0.5 * thickness
    yl = camber - 0.5 * thickness
    coords = np.vstack([np.column_stack([xs, yu])[::-1], np.column_stack([xs, yl])[1:]])
    return Airfoil(name, coords)


# --------------------------------------------------------------------------- #
# Editor
# --------------------------------------------------------------------------- #

def scale(airfoil: Airfoil, thickness: float = 1.0, camber: float = 1.0, name: str = "") -> Airfoil:
    """Escala a espessura e o arqueamento (fatores multiplicativos)."""
    xs, t, c = decompose(airfoil)
    return compose(name or f"{airfoil.name}_t{thickness:g}_c{camber:g}", xs, t * thickness, c * camber)


def set_max_thickness(airfoil: Airfoil, t_max: float, name: str = "") -> Airfoil:
    xs, t, c = decompose(airfoil)
    return compose(name or f"{airfoil.name}_t{100 * t_max:.1f}", xs, t * t_max / max(float(t.max()), 1e-9), c)


def set_max_camber(airfoil: Airfoil, c_max: float, name: str = "") -> Airfoil:
    xs, t, c = decompose(airfoil)
    peak = float(c[int(np.argmax(np.abs(c)))])
    if abs(peak) < 1e-9:
        raise ValueError("Perfil simétrico: não há arqueamento para escalar.")
    return compose(name or f"{airfoil.name}_c{100 * c_max:.1f}", xs, t, c * c_max / peak)


def blend(a: Airfoil, b: Airfoil, weight: float, name: str = "") -> Airfoil:
    """Mistura ``(1 − w)·a + w·b`` em espessura e arqueamento."""
    w = float(np.clip(weight, 0.0, 1.0))
    xs, ta, ca = decompose(a)
    _, tb, cb = decompose(b)
    return compose(name or f"{a.name}_{b.name}_{w:.2f}", xs, (1 - w) * ta + w * tb, (1 - w) * ca + w * cb)


def scale_le_radius(airfoil: Airfoil, factor: float, extent: float = 0.25, name: str = "") -> Airfoil:
    r"""Muda o raio do bordo de ataque por ``factor``.

    Perto do BA a espessura vai com :math:`\sqrt{x}` e o raio com o quadrado
    do coeficiente: multiplicar a espessura por :math:`\sqrt{f}` em ``x → 0``
    e voltar suavemente a 1 até ``extent`` muda o raio por ``f`` sem mexer no
    resto do perfil.
    """
    xs, t, c = decompose(airfoil)
    g = math.sqrt(max(factor, 1e-6))
    w = np.clip(1.0 - xs / extent, 0.0, 1.0) ** 2
    return compose(name or f"{airfoil.name}_rBA{factor:g}", xs, t * (1.0 + (g - 1.0) * w), c)


def set_te_thickness(airfoil: Airfoil, te: float, blend_from: float = 0.6, name: str = "") -> Airfoil:
    """Espessura do bordo de fuga ``te`` (fração da corda), misturada linearmente desde ``blend_from``."""
    xs, t, c = decompose(airfoil)
    w = np.clip((xs - blend_from) / max(1.0 - blend_from, 1e-6), 0.0, 1.0)
    return compose(name or f"{airfoil.name}_BF{1000 * te:.1f}", xs, t + w * (te - t[-1]), c)


# --------------------------------------------------------------------------- #
# Flape
# --------------------------------------------------------------------------- #

def _segments_intersection(p: np.ndarray, q: np.ndarray) -> Optional[Tuple[int, int, np.ndarray]]:
    """Primeira interseção entre as polilinhas ``p`` (de trás para a frente) e ``q``."""
    for i in range(len(p) - 1, 0, -1):
        a0, a1 = p[i - 1], p[i]
        for j in range(len(q) - 1):
            b0, b1 = q[j], q[j + 1]
            d = (a1[0] - a0[0]) * (b1[1] - b0[1]) - (a1[1] - a0[1]) * (b1[0] - b0[0])
            if abs(d) < 1e-14:
                continue
            t = ((b0[0] - a0[0]) * (b1[1] - b0[1]) - (b0[1] - a0[1]) * (b1[0] - b0[0])) / d
            u = ((b0[0] - a0[0]) * (a1[1] - a0[1]) - (b0[1] - a0[1]) * (a1[0] - a0[0])) / d
            if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                return i, j, a0 + t * (a1 - a0)
    return None


def flapped(airfoil: Airfoil, x_hinge: float, delta_deg: float, y_frac: float = 0.5,
            name: str = "", n: int = 161) -> Airfoil:
    """Perfil com flape simples defletido (bordo de fuga para baixo = positivo).

    A parte atrás de ``x_hinge`` gira em torno da dobradiça, em ``y_frac`` da
    espessura local (0 = intradorso, 1 = extradorso). Do lado que abre, a
    superfície é fechada por um arco em torno da dobradiça; do lado que fecha,
    as duas partes são cortadas na interseção — o mesmo tratamento do comando
    ``GDES › FLAP`` do XFOIL.
    """
    if not 0.05 < x_hinge < 0.98:
        raise ValueError("Dobradiça deve ficar entre 5 % e 98 % da corda.")
    base = airfoil.resample(n)
    if abs(delta_deg) < 1e-9:
        return base.copy(name or airfoil.name)
    upper, lower = base.surfaces()
    yu = float(_interp(upper, np.array([x_hinge]))[0])
    yl = float(_interp(lower, np.array([x_hinge]))[0])
    hinge = np.array([x_hinge, yl + y_frac * (yu - yl)])
    th = -math.radians(delta_deg)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    def build(surface: np.ndarray, y_h: float) -> np.ndarray:
        fixed = surface[surface[:, 0] < x_hinge]
        moving = surface[surface[:, 0] > x_hinge]
        p_h = np.array([x_hinge, y_h])
        fixed = np.vstack([fixed, p_h])
        moving = np.vstack([p_h, moving])
        moved = (moving - hinge) @ rot.T + hinge
        hit = _segments_intersection(fixed, moved)
        if hit is not None and not np.allclose(hit[2], p_h, atol=1e-9):
            i, j, pt = hit
            return np.vstack([fixed[:i], pt, moved[j + 1:]])
        # Lado que abre: arco em torno da dobradiça.
        r_vec = p_h - hinge
        radius = float(np.hypot(*r_vec))
        a0 = math.atan2(r_vec[1], r_vec[0])
        k = max(3, int(abs(delta_deg) / 3) + 2)
        arc = [hinge + radius * np.array([math.cos(a0 + s * th), math.sin(a0 + s * th)])
               for s in np.linspace(0, 1, k)[1:-1]]
        return np.vstack([fixed] + ([np.array(arc)] if arc else []) + [moved])

    up = build(upper, yu)
    lo = build(lower, yl)
    coords = np.vstack([up[::-1], lo[1:]])
    # Remove pontos repetidos consecutivos.
    keep = np.ones(len(coords), bool)
    keep[1:] = np.hypot(*(np.diff(coords, axis=0).T)) > 1e-9
    return Airfoil(name or f"{airfoil.name}_flape{delta_deg:+g}", coords[keep])


# --------------------------------------------------------------------------- #
# Fabricação
# --------------------------------------------------------------------------- #

@dataclass
class ManufacturingLimits:
    """Restrições práticas de construção (tudo em fração da corda, exceto onde indicado).

    Attributes:
        spar_x: Posição da longarina (x/c); zero desliga a verificação.
        spar_min_thickness: Espessura mínima na longarina.
        max_curvature: Curvatura máxima da superfície fora dos primeiros 5 %
            da corda (1/c); zero desliga.
        no_reflex: Proíbe linha média com reflexo (subindo no bordo de fuga).
        min_te_thickness: Espessura mínima do bordo de fuga.
        min_thickness_at: ``{x: t}`` espessuras mínimas em estações extras.
    """

    spar_x: float = 0.0
    spar_min_thickness: float = 0.0
    max_curvature: float = 0.0
    no_reflex: bool = False
    min_te_thickness: float = 0.0
    min_thickness_at: Dict[float, float] = field(default_factory=dict)

    def active(self) -> bool:
        return bool(self.spar_x > 0 or self.max_curvature > 0 or self.no_reflex or self.min_te_thickness > 0
                    or self.min_thickness_at)


def set_te_gap(airfoil: Airfoil, gap: float, blend: float = 0.8, name: str = "") -> Airfoil:
    """Abre (ou fecha) o bordo de fuga até ``gap`` [corda], como o ``GDES › TGAP`` do XFOIL.

    A diferença de espessura é distribuída metade para cada superfície, com o
    mesmo fator de mistura do XFOIL, x·exp(−(1−x)(1/d−1)), que vale
    1 no bordo de fuga e some em direção ao bordo de ataque ao longo de
    ``blend`` (``d``, fração da corda). A forma da frente do perfil fica
    intacta.
    """
    coords = np.asarray(airfoil.coords, float).copy()
    le = int(np.argmin(coords[:, 0]))
    x_le = float(coords[le, 0])
    chord = float(max(coords[0, 0], coords[-1, 0]) - x_le) or 1.0
    current = float(coords[0, 1] - coords[-1, 1])        # extradorso − intradorso no BF
    delta = float(gap) - current
    if abs(delta) < 1e-12:
        return airfoil.copy(name or airfoil.name)
    d = float(np.clip(blend, 1e-3, 1.0))
    xoc = np.clip((coords[:, 0] - x_le) / chord, 0.0, 1.0)
    if d >= 1.0:
        tfac = np.ones_like(xoc)
    else:
        tfac = np.exp(-np.minimum((1.0 - xoc) * (1.0 / d - 1.0), 15.0))
    shift = 0.5 * delta * xoc * tfac
    upper = np.arange(len(coords)) <= le
    coords[upper, 1] += shift[upper]
    coords[~upper, 1] -= shift[~upper]
    coords[le, 1] = airfoil.coords[le, 1]
    return Airfoil(name or airfoil.name, coords, airfoil.source)


def surface_curvature(airfoil: Airfoil, x_from: float = 0.05) -> float:
    """Maior curvatura |κ| das duas superfícies para ``x > x_from`` [1/c]."""
    worst = 0.0
    for surf in airfoil.surfaces():
        s = surf[surf[:, 0] > x_from]
        if len(s) < 5:
            continue
        xs = _cosine(200)
        xs = xs[(xs > x_from) & (xs < 0.995)]
        y = _interp(s, xs)
        d1 = np.gradient(y, xs)
        d2 = np.gradient(d1, xs)
        k = np.abs(d2) / (1 + d1 ** 2) ** 1.5
        worst = max(worst, float(np.max(k)))
    return worst


def has_reflex(airfoil: Airfoil, x_from: float = 0.7, tol: float = 1e-4) -> bool:
    """A linha média volta a subir perto do bordo de fuga (perfil refletido)."""
    xs, _, c = decompose(airfoil)
    sel = xs >= x_from
    return bool(np.any(np.diff(c[sel]) > tol))


def thickness_at(airfoil: Airfoil, x: float) -> float:
    xs, t, _ = decompose(airfoil, 301)
    return float(np.interp(x, xs, t))


def check_manufacturing(airfoil: Airfoil, limits: ManufacturingLimits) -> List[str]:
    """Violações das restrições de fabricação (lista vazia = aprovado)."""
    out = []
    if limits.spar_x > 0 and limits.spar_min_thickness > 0:
        t = thickness_at(airfoil, limits.spar_x)
        if t < limits.spar_min_thickness - 1e-9:
            out.append(f"espessura na longarina {100 * t:.2f} % < {100 * limits.spar_min_thickness:.2f} %")
    for x, tmin in (limits.min_thickness_at or {}).items():
        t = thickness_at(airfoil, float(x))
        if t < float(tmin) - 1e-9:
            out.append(f"espessura em x/c = {float(x):.2f}: {100 * t:.2f} % < {100 * float(tmin):.2f} %")
    if limits.max_curvature > 0:
        k = surface_curvature(airfoil)
        if k > limits.max_curvature:
            out.append(f"curvatura {k:.1f}/c > {limits.max_curvature:.1f}/c")
    if limits.no_reflex and has_reflex(airfoil):
        out.append("linha média com reflexo no bordo de fuga")
    if limits.min_te_thickness > 0 and airfoil.trailing_edge_thickness() < limits.min_te_thickness - 1e-9:
        out.append(f"bordo de fuga {100 * airfoil.trailing_edge_thickness():.2f} % < "
                   f"{100 * limits.min_te_thickness:.2f} %")
    return out


def manufacturing_penalty(airfoil: Airfoil, limits: ManufacturingLimits) -> float:
    """Violação total normalizada (0 = aprovado), para restrição suave no otimizador."""
    p = 0.0
    if limits.spar_x > 0 and limits.spar_min_thickness > 0:
        p += max(0.0, limits.spar_min_thickness - thickness_at(airfoil, limits.spar_x)) / limits.spar_min_thickness
    for x, tmin in (limits.min_thickness_at or {}).items():
        p += max(0.0, float(tmin) - thickness_at(airfoil, float(x))) / max(float(tmin), 1e-6)
    if limits.max_curvature > 0:
        p += max(0.0, surface_curvature(airfoil) - limits.max_curvature) / limits.max_curvature
    if limits.no_reflex and has_reflex(airfoil):
        xs, _, c = decompose(airfoil)
        sel = xs >= 0.7
        p += float(np.sum(np.clip(np.diff(c[sel]), 0, None))) * 100
    if limits.min_te_thickness > 0:
        p += max(0.0, limits.min_te_thickness - airfoil.trailing_edge_thickness()) / limits.min_te_thickness
    return float(p)

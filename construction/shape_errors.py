r"""Imperfeições de forma: espessura, arqueamento, degrau/junta e calombo.

Complementam os quatro modelos originais (rugosidade, ondulação entre nervuras,
defeito no bordo de ataque e folga no bordo de fuga) com erros que aparecem em
molde, fresa, impressão 3D e montagem:

* **Espessura** e **arqueamento** fora do nominal. O perfil é decomposto em
  linha média :math:`y_c` e semiespessura :math:`y_t`, e cada parte é alterada
  sem mexer na outra. A espessura é escalada (:math:`y_t \cdot (1 + \Delta t/t)`),
  o que preserva a forma da distribuição; o arqueamento é escalado do mesmo
  jeito quando o perfil é arqueado, ou recebe uma parábola
  :math:`4x(1-x)\,\Delta c` quando é simétrico (empenamento).
* **Degrau ou junta**: faixa da superfície deslocada de :math:`h` entre
  :math:`x_s` e :math:`x_s + L`, como a emenda do chapeamento, uma fita ou a
  borda de uma peça colada. As rampas usam *smoothstep* de largura ``ramp``:
  um degrau vertical seria um artefato para o método de painéis, e a rampa
  curta (poucos painéis) é como o XFOIL "enxerga" um degrau real.
* **Calombo de Hicks-Henne**, usado no mapa ao longo da corda:

.. math::

    b(x) = \sin^{t}\!\left(\pi\, x^{\ln 0{,}5 / \ln x_p}\right)

com pico em :math:`x_p` e largura controlada por :math:`t` (maior = mais
estreito). É nulo nos bordos de ataque e de fuga.

Todas as funções devolvem um :class:`~xfoil.geometry.Airfoil` novo, com os
mesmos pontos (só ``y`` muda), e com intensidade zero devolvem uma cópia exata.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from xfoil.geometry import Airfoil


def _rebuild(airfoil: Airfoil, upper: np.ndarray, lower: np.ndarray, suffix: str) -> Airfoil:
    coords = np.vstack([upper[::-1], lower[1:]])
    return Airfoil(f"{airfoil.name}{suffix}", coords, airfoil.source)


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def camber_thickness(airfoil: Airfoil) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linha média e semiespessura avaliadas nos pontos de cada superfície.

    Returns:
        ``(yc_upper, yt_upper, yc_lower, yt_lower)``.
    """
    upper, lower = airfoil.surfaces()
    ou, ol = np.argsort(upper[:, 0]), np.argsort(lower[:, 0])
    yl_at_u = np.interp(upper[:, 0], lower[ol, 0], lower[ol, 1])
    yu_at_l = np.interp(lower[:, 0], upper[ou, 0], upper[ou, 1])
    yc_u, yt_u = 0.5 * (upper[:, 1] + yl_at_u), 0.5 * (upper[:, 1] - yl_at_u)
    yc_l, yt_l = 0.5 * (yu_at_l + lower[:, 1]), 0.5 * (yu_at_l - lower[:, 1])
    return yc_u, yt_u, yc_l, yt_l


def max_thickness(airfoil: Airfoil) -> float:
    _, yt_u, _, _ = camber_thickness(airfoil)
    return float(2.0 * np.max(yt_u))


def max_camber(airfoil: Airfoil) -> float:
    yc_u, _, _, _ = camber_thickness(airfoil)
    return float(yc_u[np.argmax(np.abs(yc_u))]) if yc_u.size else 0.0


def apply_thickness_error(airfoil: Airfoil, delta: float, suffix: str = "") -> Airfoil:
    """Muda a espessura máxima em ``delta`` (fração da corda), mesma forma."""
    if abs(delta) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{suffix}")
    t = max_thickness(airfoil)
    factor = 1.0 + delta / max(t, 1e-6)
    upper, lower = airfoil.surfaces()
    yc_u, yt_u, yc_l, yt_l = camber_thickness(airfoil)
    up, lo = upper.copy(), lower.copy()
    up[:, 1] = yc_u + factor * yt_u
    lo[:, 1] = yc_l - factor * yt_l
    return _rebuild(airfoil, up, lo, suffix)


#: Abaixo disso o perfil é tratado como simétrico (arqueamento aditivo).
SYMMETRIC_CAMBER = 0.005


def apply_camber_error(airfoil: Airfoil, delta: float, suffix: str = "") -> Airfoil:
    """Muda o arqueamento máximo em ``delta`` (fração da corda)."""
    if abs(delta) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{suffix}")
    upper, lower = airfoil.surfaces()
    yc_u, yt_u, yc_l, yt_l = camber_thickness(airfoil)
    c = max_camber(airfoil)
    up, lo = upper.copy(), lower.copy()
    if abs(c) >= SYMMETRIC_CAMBER:
        factor = 1.0 + delta / c
        up[:, 1] = factor * yc_u + yt_u
        lo[:, 1] = factor * yc_l - yt_l
    else:
        xu, xl = np.clip(upper[:, 0], 0, 1), np.clip(lower[:, 0], 0, 1)
        up[:, 1] += delta * 4.0 * xu * (1.0 - xu)
        lo[:, 1] += delta * 4.0 * xl * (1.0 - xl)
    return _rebuild(airfoil, up, lo, suffix)


def step_shape(x: np.ndarray, position: float, length: float, ramp: float) -> np.ndarray:
    """Faixa unitária entre ``position`` e ``position + length`` com rampas suaves."""
    r = max(float(ramp), 1e-4)
    x = np.asarray(x, float)
    rise = smoothstep((x - position) / r)
    fall = 1.0 - smoothstep((x - (position + max(length, r))) / r)
    return rise * fall


def apply_step(airfoil: Airfoil, height: float, position: float, length: float,
               ramp: float, surface: str = "upper", suffix: str = "") -> Airfoil:
    """Degrau/junta de altura ``height`` (fração da corda, + para fora)."""
    if abs(height) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{suffix}")
    upper, lower = airfoil.surfaces()
    up, lo = upper.copy(), lower.copy()
    if surface in ("upper", "both"):
        up[:, 1] += height * step_shape(up[:, 0], position, length, ramp)
    if surface in ("lower", "both"):
        lo[:, 1] -= height * step_shape(lo[:, 0], position, length, ramp)
    return _rebuild(airfoil, up, lo, suffix)


def hicks_henne(x: np.ndarray, peak: float, width: float = 3.0) -> np.ndarray:
    """Calombo de Hicks-Henne com pico em ``peak`` (0 < peak < 1)."""
    p = float(np.clip(peak, 1e-3, 1 - 1e-3))
    xs = np.clip(np.asarray(x, float), 0.0, 1.0)
    e = math.log(0.5) / math.log(p)
    return np.sin(np.pi * xs ** e) ** max(float(width), 1.0)


def apply_bump(airfoil: Airfoil, amplitude: float, peak: float, width: float = 3.0,
               surface: str = "upper", suffix: str = "") -> Airfoil:
    """Calombo de Hicks-Henne (+ para fora da superfície)."""
    if abs(amplitude) < 1e-12:
        return airfoil.copy(f"{airfoil.name}{suffix}")
    upper, lower = airfoil.surfaces()
    up, lo = upper.copy(), lower.copy()
    if surface in ("upper", "both"):
        up[:, 1] += amplitude * hicks_henne(up[:, 0], peak, width)
    if surface in ("lower", "both"):
        lo[:, 1] -= amplitude * hicks_henne(lo[:, 0], peak, width)
    return _rebuild(airfoil, up, lo, suffix)


def signed_levels(values, enabled: bool = True) -> List[float]:
    """Níveis com sinal, sem zero, ordenados do mais negativo ao mais positivo."""
    if not enabled:
        return []
    return sorted({float(v) for v in values if abs(float(v)) > 0})


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Amostra de hipercubo latino em ``[0, 1)^d`` (``n`` linhas).

    Cada coluna tem exatamente uma amostra em cada uma das ``n`` faixas
    equiprováveis, em ordem embaralhada independente por coluna. Com isso o
    envelope de tolerâncias é coberto de forma uniforme com muito menos
    amostras do que o sorteio puro.
    """
    if n < 1 or d < 1:
        return np.zeros((max(n, 0), max(d, 0)))
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def normal_deviation(nominal: Airfoil, deformed: Airfoil) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Desvio normal à superfície, positivo para fora.

    Supõe os mesmos pontos nas duas geometrias (todas as funções deste módulo
    e dos outros modelos de defeito mudam só ``y``).

    Returns:
        ``(x_upper, dn_upper, x_lower, dn_lower)`` em fração da corda.
    """
    out = []
    for s0, s1, sign in zip(nominal.surfaces(), deformed.surfaces(), (+1.0, -1.0)):
        if s0.shape != s1.shape:
            o0, o1 = np.argsort(s0[:, 0]), np.argsort(s1[:, 0])
            y1 = np.interp(s0[:, 0], s1[o1, 0], s1[o1, 1])
        else:
            y1 = s1[:, 1]
        dy = y1 - s0[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (np.gradient(s0[:, 1], s0[:, 0], edge_order=1) if len(s0) > 2
                     else np.zeros(len(s0)))
        slope = np.where(np.isfinite(slope), slope, 0.0)
        cos = 1.0 / np.sqrt(1.0 + slope ** 2)
        out.extend([s0[:, 0], sign * dy * cos])
    return tuple(out)  # type: ignore[return-value]

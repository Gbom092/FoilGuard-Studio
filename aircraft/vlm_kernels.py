"""Núcleos compilados (numba) da velocidade induzida pelas ferraduras.

A matriz de influência do VLM é o passo caro da análise: ``m × n`` pares
ponto–ferradura, cada um com até cinco filamentos. Em numpy ela cria vários
arrays temporários ``(m, n, 3)``; com numba o laço é direto, paralelo nas
linhas, sem temporários. A física é a mesma de :func:`aircraft.vlm.horseshoe_velocity`
(mesmo núcleo, mesmo limiar ``CORE_RADIUS``) e o teste compara as duas.

Sem numba instalado, :data:`HAS_NUMBA` é falso e o VLM usa o numpy.
"""

from __future__ import annotations

import math
import os

import numpy as np

try:  # pragma: no cover - depende do ambiente
    if os.environ.get("AERO_NO_NUMBA"):
        raise ImportError("numba desligado por AERO_NO_NUMBA")
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

CORE_RADIUS = 1e-9

if HAS_NUMBA:

    @njit(cache=True, fastmath=False, inline="always")
    def _segment(px, py, pz, ax, ay, az, bx, by, bz, core, out):
        r1x, r1y, r1z = px - ax, py - ay, pz - az
        r2x, r2y, r2z = px - bx, py - by, pz - bz
        r0x, r0y, r0z = bx - ax, by - ay, bz - az
        cx = r1y * r2z - r1z * r2y
        cy = r1z * r2x - r1x * r2z
        cz = r1x * r2y - r1y * r2x
        length2 = r0x * r0x + r0y * r0y + r0z * r0z
        den = cx * cx + cy * cy + cz * cz + core * core * length2
        n1 = math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
        n2 = math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
        if den <= CORE_RADIUS or n1 == 0.0 or n2 == 0.0:
            return
        f = ((r0x * r1x + r0y * r1y + r0z * r1z) / n1
             - (r0x * r2x + r0y * r2y + r0z * r2z) / n2) / den
        if math.isfinite(f):
            out[0] += cx * f
            out[1] += cy * f
            out[2] += cz * f

    @njit(cache=True, fastmath=False, inline="always")
    def _semi(px, py, pz, ox, oy, oz, ux, uy, uz, sign, core, out):
        rx, ry, rz = px - ox, py - oy, pz - oz
        nrm = math.sqrt(rx * rx + ry * ry + rz * rz)
        cx = uy * rz - uz * ry
        cy = uz * rx - ux * rz
        cz = ux * ry - uy * rx
        den = cx * cx + cy * cy + cz * cz + core * core
        if den <= CORE_RADIUS or nrm == 0.0:
            return
        f = sign * (1.0 + (rx * ux + ry * uy + rz * uz) / nrm) / den
        if math.isfinite(f):
            out[0] += cx * f
            out[1] += cy * f
            out[2] += cz * f

    @njit(cache=True, parallel=True, fastmath=False)
    def horseshoe_velocity_numba(points, a, b, ta, tb, u, core, trailed):  # pragma: no cover - JIT
        m = points.shape[0]
        n = a.shape[0]
        res = np.zeros((m, n, 3))
        inv = 1.0 / (4.0 * math.pi)
        for i in prange(m):
            px, py, pz = points[i, 0], points[i, 1], points[i, 2]
            acc = np.zeros(3)
            for j in range(n):
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                c = core[j]
                if trailed:
                    _semi(px, py, pz, ta[j, 0], ta[j, 1], ta[j, 2], u[0], u[1], u[2], -1.0, c, acc)
                    _segment(px, py, pz, ta[j, 0], ta[j, 1], ta[j, 2], a[j, 0], a[j, 1], a[j, 2], c, acc)
                    _segment(px, py, pz, a[j, 0], a[j, 1], a[j, 2], b[j, 0], b[j, 1], b[j, 2], c, acc)
                    _segment(px, py, pz, b[j, 0], b[j, 1], b[j, 2], tb[j, 0], tb[j, 1], tb[j, 2], c, acc)
                    _semi(px, py, pz, tb[j, 0], tb[j, 1], tb[j, 2], u[0], u[1], u[2], 1.0, c, acc)
                else:
                    _semi(px, py, pz, a[j, 0], a[j, 1], a[j, 2], u[0], u[1], u[2], -1.0, c, acc)
                    _segment(px, py, pz, a[j, 0], a[j, 1], a[j, 2], b[j, 0], b[j, 1], b[j, 2], c, acc)
                    _semi(px, py, pz, b[j, 0], b[j, 1], b[j, 2], u[0], u[1], u[2], 1.0, c, acc)
                res[i, j, 0] = acc[0] * inv
                res[i, j, 1] = acc[1] * inv
                res[i, j, 2] = acc[2] * inv
        return res


def horseshoe_velocity_fast(points, vortex_a, vortex_b, wake_direction, core_radius=0.0,
                            trail_a=None, trail_b=None):
    """Mesma interface de :func:`aircraft.vlm.horseshoe_velocity`, via numba.

    Retorna ``None`` sem numba (quem chama usa o numpy).
    """
    if not HAS_NUMBA:
        return None
    p = np.ascontiguousarray(points, dtype=np.float64)
    a = np.ascontiguousarray(vortex_a, dtype=np.float64)
    b = np.ascontiguousarray(vortex_b, dtype=np.float64)
    u = np.asarray(wake_direction, dtype=np.float64)
    u = np.ascontiguousarray(u / np.linalg.norm(u))
    core = np.maximum(np.asarray(core_radius, dtype=np.float64), 0.0)
    core = np.ascontiguousarray(np.broadcast_to(core, (a.shape[0],)), dtype=np.float64)
    trailed = trail_a is not None and trail_b is not None
    ta = np.ascontiguousarray(trail_a if trailed else a, dtype=np.float64)
    tb = np.ascontiguousarray(trail_b if trailed else b, dtype=np.float64)
    return horseshoe_velocity_numba(p, a, b, ta, tb, u, core, trailed)

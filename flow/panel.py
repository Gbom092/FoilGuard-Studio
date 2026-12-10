"""Método de painéis de Hess-Smith: escoamento potencial em torno do perfil.

Herdado do FoilGuard e reescrito de forma vetorizada. Cada painel carrega uma
fonte de intensidade constante própria; um vórtice de intensidade uniforme,
comum a todos os painéis, fornece a circulação. A condição de Kutta impõe
velocidades tangenciais iguais em módulo nos dois painéis do bordo de fuga.

O que o método entrega
----------------------

* distribuição de ``Cp`` na superfície (escoamento invíscido);
* ``CL`` e ``CM`` em torno de ``c/4`` por integração de pressão, e ``CL``
  também por Kutta-Joukowski (as duas devem concordar: é a verificação
  interna do resultado);
* o campo de velocidade em qualquer ponto, para linhas de corrente.

O que ele **não** entrega: arrasto viscoso, estol, bolha laminar. Para isso
existe o XFOIL. O valor deste módulo é ser instantâneo e mostrar onde o
escoamento acelera e onde está o pico de sucção.

Convenções: coordenadas normalizadas pela corda, ordem Selig (bordo de fuga →
extradorso → bordo de ataque → intradorso → bordo de fuga, sentido
anti-horário), escoamento livre unitário inclinado de ``alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

TWO_PI = 2.0 * np.pi


@dataclass
class PanelSolution:
    """Resultado do método de painéis para um ângulo de ataque.

    Attributes:
        alpha: Ângulo de ataque [graus].
        xc, yc: Pontos de controle (meio dos painéis).
        cp: Coeficiente de pressão em cada painel.
        vt: Velocidade tangencial adimensional em cada painel.
        cl: Sustentação por integração de pressão.
        cl_kj: Sustentação por Kutta-Joukowski.
        cm_c4: Momento de arfagem em torno de ``c/4`` (positivo cabrando).
        cd_p: Arrasto de pressão invíscido (deve ser ~0; mede o erro).
        gamma: Intensidade do vórtice uniforme.
    """

    alpha: float
    xc: np.ndarray
    yc: np.ndarray
    cp: np.ndarray
    vt: np.ndarray
    cl: float
    cl_kj: float
    cm_c4: float
    cd_p: float
    gamma: float
    upper: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


def _clean_contour(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove pontos repetidos e garante ordem anti-horária (Selig)."""
    pts = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = np.vstack([pts[0], pts[1:][step > 1e-9]])
    if pts.shape[0] < 6:
        raise ValueError("contorno com menos de 6 pontos distintos")
    # Área com sinal (shoelace): positiva = anti-horário.
    area = 0.5 * np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1])
    if area < 0:
        pts = pts[::-1]
    return pts[:, 0], pts[:, 1]


class HessSmith:
    """Solver de Hess-Smith para um contorno fechado ou de bordo de fuga aberto.

    Args:
        x, y: Coordenadas do contorno, corda unitária.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        x, y = _clean_contour(x, y)
        self.x, self.y = x, y
        self.xb, self.yb = x[:-1], y[:-1]
        self.xe, self.ye = x[1:], y[1:]
        self.xc = 0.5 * (self.xb + self.xe)
        self.yc = 0.5 * (self.yb + self.ye)
        dx, dy = self.xe - self.xb, self.ye - self.yb
        self.length = np.maximum(np.hypot(dx, dy), 1e-12)
        self.cos_t = dx / self.length
        self.sin_t = dy / self.length
        # Normal externa de um contorno anti-horário: à direita do sentido de
        # percurso.
        self.nx, self.ny = self.sin_t, -self.cos_t
        self.n = self.xc.size
        self.chord = float(np.max(x) - np.min(x)) or 1.0
        i_le = int(np.argmin(self.xc))
        self.upper = np.arange(self.n) < i_le
        self._matrix: Optional[Tuple[np.ndarray, ...]] = None

    # ------------------------------------------------------------------ #
    def _unit_velocities(
        self, px: np.ndarray, py: np.ndarray, on_surface: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Velocidades induzidas por fonte e vórtice unitários de cada painel.

        Args:
            px, py: Pontos de avaliação, formato ``(M,)``.
            on_surface: ``True`` quando ``px, py`` são os pontos de controle
                (trata a singularidade da auto-influência).

        Returns:
            ``(us, vs, uv, vv)``, cada um ``(M, N)``.
        """
        px = np.asarray(px, float)[:, None]
        py = np.asarray(py, float)[:, None]
        dx = px - self.xb[None, :]
        dy = py - self.yb[None, :]
        c, s, L = self.cos_t[None, :], self.sin_t[None, :], self.length[None, :]
        xl = dx * c + dy * s
        yl = -dx * s + dy * c
        r1 = np.maximum(xl ** 2 + yl ** 2, 1e-20)
        r2 = np.maximum((xl - L) ** 2 + yl ** 2, 1e-20)
        log_term = 0.5 * np.log(r1 / r2)            # ln(r1/r2)
        beta = np.arctan2(yl, xl - L) - np.arctan2(yl, xl)
        # Ângulo subentendido em (-pi, pi]: corrige o salto do arctan2.
        beta = (beta + np.pi) % TWO_PI - np.pi
        if on_surface:
            idx = np.arange(self.n)
            log_term[idx, idx] = 0.0
            # Ponto de controle visto de fora: o lado externo de um contorno
            # anti-horário é o lado y_local < 0, onde o ângulo tende a -pi.
            beta[idx, idx] = -np.pi
        # Fonte unitária (coordenadas locais) e rotação para o global.
        us_l = log_term / TWO_PI
        vs_l = beta / TWO_PI
        us = us_l * c - vs_l * s
        vs = us_l * s + vs_l * c
        # Vórtice unitário horário: campo da fonte girado de -90°.
        uv_l = vs_l
        vv_l = -us_l
        uv = uv_l * c - vv_l * s
        vv = uv_l * s + vv_l * c
        return us, vs, uv, vv

    def _influence(self) -> Tuple[np.ndarray, ...]:
        if self._matrix is None:
            self._matrix = self._unit_velocities(self.xc, self.yc, on_surface=True)
        return self._matrix

    # ------------------------------------------------------------------ #
    def solve(self, alpha_deg: float) -> PanelSolution:
        """Resolve o escoamento para um ângulo de ataque.

        Args:
            alpha_deg: Ângulo de ataque [graus].

        Returns:
            :class:`PanelSolution`.
        """
        a = np.radians(alpha_deg)
        u_inf, v_inf = np.cos(a), np.sin(a)
        us, vs, uv, vv = self._influence()
        nx, ny = self.nx[:, None], self.ny[:, None]
        tx, ty = self.cos_t[:, None], self.sin_t[:, None]
        N = self.n

        A = np.zeros((N + 1, N + 1))
        b = np.zeros(N + 1)
        A[:N, :N] = us * nx + vs * ny
        A[:N, N] = np.sum(uv * nx + vv * ny, axis=1)
        b[:N] = -(u_inf * self.nx + v_inf * self.ny)

        # Kutta: Vt(1) + Vt(N) = 0 (os painéis do bordo de fuga percorrem
        # sentidos opostos, então velocidades de mesmo módulo somam zero).
        Ts = us * tx + vs * ty
        Tv = uv * tx + vv * ty
        A[N, :N] = Ts[0] + Ts[-1]
        A[N, N] = np.sum(Tv[0] + Tv[-1])
        b[N] = -((u_inf * self.cos_t[0] + v_inf * self.sin_t[0])
                 + (u_inf * self.cos_t[-1] + v_inf * self.sin_t[-1]))

        sol = np.linalg.solve(A, b)
        q, gamma = sol[:N], sol[N]

        vt = Ts @ q + gamma * np.sum(Tv, axis=1) + (u_inf * self.cos_t + v_inf * self.sin_t)
        cp = 1.0 - vt ** 2

        # Forças por integração de pressão: dF = -Cp n dS.
        fx = -np.sum(cp * self.nx * self.length)
        fy = -np.sum(cp * self.ny * self.length)
        cl = (fy * np.cos(a) - fx * np.sin(a)) / self.chord
        cd_p = (fx * np.cos(a) + fy * np.sin(a)) / self.chord
        x_ref = np.min(self.x) + 0.25 * self.chord
        y_ref = 0.0
        # Momento positivo cabrando (nariz para cima): M = -(r x F)_z.
        mz = np.sum((self.xc - x_ref) * (-cp * self.ny * self.length)
                    - (self.yc - y_ref) * (-cp * self.nx * self.length))
        cm = -mz / self.chord ** 2
        # Vórtice horário de intensidade gamma em todo o perímetro: circulação
        # horária total = gamma * perímetro -> CL = 2*Gamma/(V c).
        cl_kj = 2.0 * gamma * float(np.sum(self.length)) / self.chord

        self._last = (alpha_deg, q, gamma)
        return PanelSolution(
            alpha=float(alpha_deg), xc=self.xc, yc=self.yc, cp=cp, vt=vt,
            cl=float(cl), cl_kj=float(cl_kj), cm_c4=float(cm), cd_p=float(cd_p),
            gamma=float(gamma), upper=self.upper,
        )

    def velocity_field(
        self, gx: np.ndarray, gy: np.ndarray, solution: PanelSolution,
        chunk: int = 20000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Campo de velocidade ``(u, v)`` adimensional numa malha arbitrária.

        Pontos dentro do perfil recebem ``nan``.
        """
        a = np.radians(solution.alpha)
        alpha, q, gamma = self._last if getattr(self, "_last", None) else (None, None, None)
        if alpha != solution.alpha:
            self.solve(solution.alpha)
            alpha, q, gamma = self._last
        px = np.asarray(gx, float).ravel()
        py = np.asarray(gy, float).ravel()
        u = np.full(px.shape, np.cos(a))
        v = np.full(px.shape, np.sin(a))
        for start in range(0, px.size, chunk):
            sl = slice(start, start + chunk)
            us, vs, uv, vv = self._unit_velocities(px[sl], py[sl])
            u[sl] += us @ q + gamma * uv.sum(axis=1)
            v[sl] += vs @ q + gamma * vv.sum(axis=1)
        inside = self.contains(px, py)
        u[inside] = np.nan
        v[inside] = np.nan
        return u.reshape(np.shape(gx)), v.reshape(np.shape(gy))

    def contains(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Máscara dos pontos internos ao contorno."""
        from matplotlib.path import Path as MplPath

        path = MplPath(np.column_stack([self.x, self.y]))
        pts = np.column_stack([np.ravel(px), np.ravel(py)])
        return path.contains_points(pts).reshape(np.shape(px))

    def polar(self, alphas: np.ndarray) -> dict:
        """Curvas invíscidas ``CL(alpha)`` e ``CM(alpha)``."""
        sols = [self.solve(float(a)) for a in alphas]
        return {
            "alpha": np.asarray(alphas, float),
            "CL": np.array([s.cl for s in sols]),
            "CM": np.array([s.cm_c4 for s in sols]),
        }


def resample_for_panels(x: np.ndarray, y: np.ndarray, n_panels: int = 160) -> Tuple[np.ndarray, np.ndarray]:
    """Repaineliza o contorno com distribuição cosseno (mais pontos nos bordos).

    Mantém o bordo de ataque como ponto da malha e devolve ``n_panels + 1``
    pontos em ordem Selig.
    """
    x, y = _clean_contour(x, y)
    i_le = int(np.argmin(x))
    upper = np.column_stack([x[: i_le + 1], y[: i_le + 1]])[::-1]   # LE -> TE
    lower = np.column_stack([x[i_le:], y[i_le:]])                  # LE -> TE
    n_side = max(n_panels // 2, 8)
    beta = np.linspace(0.0, np.pi, n_side + 1)
    xs = 0.5 * (1.0 - np.cos(beta))
    x0, x1 = x[i_le], max(upper[-1, 0], lower[-1, 0])
    xs = x0 + xs * (x1 - x0)

    def interp(side: np.ndarray) -> np.ndarray:
        order = np.argsort(side[:, 0], kind="stable")
        sx, sy = side[order, 0], side[order, 1]
        sx, idx = np.unique(sx, return_index=True)
        return np.interp(xs, sx, sy[idx])

    yu = interp(upper)
    yl = interp(lower)
    xr = np.concatenate([xs[::-1], xs[1:]])
    yr = np.concatenate([yu[::-1], yl[1:]])
    return xr, yr

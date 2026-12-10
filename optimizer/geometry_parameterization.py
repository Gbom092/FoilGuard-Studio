r"""Parametrização geométrica para a otimização de perfis.

Duas famílias são oferecidas, ambas capazes de representar o perfil de partida
com fidelidade e de gerar apenas formas suaves.

CST — *Class-Shape Transformation* (Kulfan, 2008) — **padrão**
---------------------------------------------------------------

Cada superfície é escrita como

.. math::

    y(\psi) = C(\psi)\,S(\psi) + \psi\, \Delta z_{TE},
    \qquad \psi = x/c

com a **função de classe**

.. math:: C(\psi) = \psi^{N_1}\,(1-\psi)^{N_2}, \qquad N_1 = 0.5,\; N_2 = 1.0

que impõe automaticamente o **nariz arredondado** (:math:`\sqrt{\psi}`) e o
**bordo de fuga afilado**, e a **função de forma** como polinômio de Bernstein

.. math::

    S(\psi) = \sum_{i=0}^{n} A_i \binom{n}{i} \psi^{i} (1-\psi)^{n-i}

Por que CST é a escolha adequada aqui:

* **suavidade garantida por construção** — polinômios de Bernstein não oscilam
  entre pontos de controle, então nenhum vetor de projeto produz ondulações
  espúrias, ao contrário de splines livres;
* **poucos parâmetros para muita fidelidade** — ordem 6 a 8 por superfície
  reproduz perfis de baixo Reynolds com erro RMS abaixo de :math:`10^{-4}c`;
* **coeficientes com significado físico** — :math:`A_0` controla o raio do
  bordo de ataque (:math:`r_{LE} = A_0^2/2`) e :math:`A_n` o ângulo do bordo
  de fuga, o que permite impor restrições diretamente nos parâmetros;
* **espaço de projeto conexo** — qualquer combinação dentro dos limites gera
  uma curva válida, o que é essencial para algoritmos populacionais.

Hicks-Henne
-----------

Superpõe funções-bolha à geometria de partida:

.. math::

    y(\psi) = y_0(\psi) + \sum_k a_k \,
              \sin^{t_k}\!\bigl(\pi\, \psi^{\,\ln 0.5/\ln h_k}\bigr)

Preserva o perfil original como referência exata (todos :math:`a_k = 0`
reproduzem a semente), mas explora um espaço menor. Útil para refinamento local
a partir de um perfil já bom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import comb

from core.logging_setup import get_logger
from xfoil.geometry import Airfoil, GeometryError, _interp_surface

logger = get_logger(__name__)

#: Expoentes da função de classe para um perfil convencional.
CLASS_N1 = 0.5
CLASS_N2 = 1.0


class ParameterizationError(ValueError):
    """Erro na parametrização ou no ajuste."""


def bernstein_matrix(psi: np.ndarray, order: int) -> np.ndarray:
    """Matriz de Bernstein ``(len(psi), order + 1)``.

    Args:
        psi: Coordenadas normalizadas em ``[0, 1]``.
        order: Grau do polinômio (``n``); gera ``n + 1`` termos.

    Returns:
        Matriz cujas colunas são :math:`\\binom{n}{i}\\psi^i(1-\\psi)^{n-i}`.
    """
    psi = np.clip(np.asarray(psi, dtype=float), 0.0, 1.0)
    return np.column_stack(
        [
            comb(order, i) * psi**i * (1.0 - psi) ** (order - i)
            for i in range(order + 1)
        ]
    )


def class_function(psi: np.ndarray, n1: float = CLASS_N1, n2: float = CLASS_N2) -> np.ndarray:
    """Função de classe :math:`C(\\psi) = \\psi^{N_1}(1-\\psi)^{N_2}`."""
    psi = np.clip(np.asarray(psi, dtype=float), 0.0, 1.0)
    return psi**n1 * (1.0 - psi) ** n2


@dataclass
class CSTParameters:
    """Coeficientes CST de um perfil.

    Attributes:
        upper: Coeficientes do extradorso ``(order + 1,)``.
        lower: Coeficientes do intradorso ``(order + 1,)``.
        te_thickness: Espessura do bordo de fuga (fração da corda).
        order: Grau do polinômio de Bernstein.
    """

    upper: np.ndarray
    lower: np.ndarray
    te_thickness: float = 0.0
    order: int = 6

    def to_vector(self) -> np.ndarray:
        """Vetor de projeto concatenado ``[upper, lower]``."""
        return np.concatenate([self.upper, self.lower])

    @classmethod
    def from_vector(
        cls, vector: Sequence[float], order: int, te_thickness: float = 0.0
    ) -> "CSTParameters":
        """Reconstrói os coeficientes a partir do vetor de projeto."""
        v = np.asarray(vector, dtype=float)
        n = order + 1
        if len(v) != 2 * n:
            raise ParameterizationError(
                f"Vetor com {len(v)} elementos; esperado {2 * n} para ordem {order}."
            )
        return cls(upper=v[:n], lower=v[n:], te_thickness=te_thickness, order=order)

    @property
    def n_parameters(self) -> int:
        """Dimensão do vetor de projeto."""
        return 2 * (self.order + 1)

    def leading_edge_radius(self) -> float:
        r"""Raio do bordo de ataque implícito, :math:`r_{LE} = A_0^2/2`.

        Usa a média dos módulos dos primeiros coeficientes das duas superfícies.
        """
        a0 = 0.5 * (abs(float(self.upper[0])) + abs(float(self.lower[0])))
        return 0.5 * a0**2


class CSTParameterization:
    """Conversão entre geometria e coeficientes CST.

    Args:
        order: Grau do polinômio de Bernstein por superfície.
        n_points: Pontos por superfície na geometria gerada.
    """

    def __init__(self, order: int = 6, n_points: int = 120) -> None:
        if order < 2:
            raise ParameterizationError("Ordem CST mínima é 2.")
        self.order = int(order)
        self.n_points = int(n_points)
        # Distribuição cosseno: refina bordo de ataque e bordo de fuga.
        self._psi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, self.n_points)))

    # ------------------------------------------------------------------ #
    def fit(self, airfoil: Airfoil) -> Tuple[CSTParameters, float]:
        """Ajusta coeficientes CST a uma geometria existente.

        O ajuste é um problema linear de mínimos quadrados: com
        :math:`y = C(\\psi)\\,B(\\psi)\\,A + \\psi\\,\\Delta z_{TE}`, os
        coeficientes :math:`A` entram linearmente, e a solução é obtida por
        ``lstsq`` — exata, sem iteração e sem risco de mínimo local.

        Args:
            airfoil: Perfil normalizado.

        Returns:
            Tupla ``(parâmetros, erro_rms)`` com o erro em frações da corda.

        Raises:
            ParameterizationError: Se o ajuste for numericamente impossível.
        """
        upper, lower = airfoil.surfaces()
        te_upper = float(upper[-1, 1])
        te_lower = float(lower[-1, 1])
        te_thickness = te_upper - te_lower

        coeff_u, err_u = self._fit_surface(upper, te_upper)
        coeff_l, err_l = self._fit_surface(lower, te_lower)
        rms = float(math.sqrt(0.5 * (err_u**2 + err_l**2)))

        if rms > 5e-3:
            logger.warning(
                "%s: ajuste CST de ordem %d com erro RMS %.2e c — considere "
                "aumentar 'optimizer.cst_order'.",
                airfoil.name, self.order, rms,
            )
        else:
            logger.debug("%s: ajuste CST erro RMS %.2e c.", airfoil.name, rms)

        return (
            CSTParameters(coeff_u, coeff_l, te_thickness, self.order),
            rms,
        )

    def _fit_surface(
        self, surface: np.ndarray, te_offset: float
    ) -> Tuple[np.ndarray, float]:
        """Mínimos quadrados de uma superfície."""
        psi = np.clip(surface[:, 0], 0.0, 1.0)
        y = surface[:, 1]
        # Remove o ponto exato do bordo de ataque: C(0) = 0 não traz informação.
        mask = psi > 1e-6
        psi, y = psi[mask], y[mask]
        if len(psi) < self.order + 2:
            raise ParameterizationError(
                "Pontos insuficientes na superfície para o ajuste CST."
            )
        design = class_function(psi)[:, None] * bernstein_matrix(psi, self.order)
        target = y - psi * te_offset
        try:
            coeff, *_ = np.linalg.lstsq(design, target, rcond=None)
        except np.linalg.LinAlgError as exc:  # pragma: no cover
            raise ParameterizationError(f"Ajuste CST falhou: {exc}") from exc
        residual = design @ coeff - target
        return coeff, float(np.sqrt(np.mean(residual**2)))

    # ------------------------------------------------------------------ #
    def to_airfoil(self, params: CSTParameters, name: str = "cst") -> Airfoil:
        """Gera a geometria a partir dos coeficientes CST.

        Args:
            params: Coeficientes.
            name: Nome atribuído ao perfil gerado.

        Returns:
            Perfil em ordem Selig, com bordo de fuga de espessura
            ``params.te_thickness`` distribuída simetricamente.
        """
        psi = self._psi
        classes = class_function(psi)
        bern = bernstein_matrix(psi, params.order)

        half_te = 0.5 * params.te_thickness
        yu = classes * (bern @ params.upper) + psi * half_te
        yl = classes * (bern @ params.lower) - psi * half_te

        coords = np.vstack(
            [
                np.column_stack([psi, yu])[::-1],
                np.column_stack([psi, yl])[1:],
            ]
        )
        return Airfoil(name=name, coords=coords)

    def bounds(
        self,
        params: CSTParameters,
        amplitude: float = 0.35,
        absolute_floor: float = 0.03,
        leading_edge_factor: float = 0.55,
        trailing_edge_factor: float = 1.60,
    ) -> List[Tuple[float, float]]:
        r"""Limites de busca em torno dos coeficientes de partida.

        Cada coeficiente varia em
        :math:`A_i^0 \pm \rho_i\,\max(|A_i^0|\,\alpha,\ \epsilon)`,
        onde :math:`\rho_i` é um **fator regional**.

        Bandas por região
        -----------------

        Os coeficientes de Bernstein não têm todos o mesmo efeito, e tratá-los
        de forma uniforme desperdiça orçamento de busca:

        * **Bordo de ataque** (:math:`A_0`, :math:`A_1`) — controlam o raio do
          nariz, de onde depende o pico de sucção e a bolha de separação. São
          extremamente sensíveis: variação livre ali produz muitos candidatos
          que o XFOIL nem consegue convergir. Recebem banda **reduzida**
          (``leading_edge_factor``, padrão 0,55).

        * **Bordo de fuga** (dois últimos coeficientes) — controlam o *reflex*
          e, por consequência, o momento de arfagem. É a região onde o
          otimizador precisa de mais liberdade, sobretudo em asa voadora, onde
          o ``CM`` é restrição ativa. Recebem banda **ampliada**
          (``trailing_edge_factor``, padrão 1,60).

        * **Região central** — banda nominal.

        A transição entre as três regiões é suave (interpolação em cosseno), de
        modo que não haja descontinuidade no espaço de projeto.

        O piso absoluto ``absolute_floor`` garante que coeficientes próximos de
        zero (típicos das ordens altas) ainda tenham espaço de busca útil, sem o
        qual o otimizador ficaria preso à semente.

        Args:
            params: Coeficientes de partida.
            amplitude: Variação relativa nominal :math:`\alpha`.
            absolute_floor: Variação absoluta mínima :math:`\epsilon`.
            leading_edge_factor: Fator aplicado junto ao bordo de ataque.
            trailing_edge_factor: Fator aplicado junto ao bordo de fuga.

        Returns:
            Lista de tuplas ``(mínimo, máximo)`` na ordem do vetor de projeto.
        """
        base = params.to_vector()
        n = params.order + 1
        regional = regional_band_factors(n, leading_edge_factor, trailing_edge_factor)
        # O vetor concatena extradorso e intradorso: o padrão regional se repete.
        factors = np.concatenate([regional, regional])

        spans = np.maximum(np.abs(base) * amplitude, absolute_floor) * factors
        return [(float(b - s), float(b + s)) for b, s in zip(base, spans)]


def regional_band_factors(
    n_coefficients: int,
    leading_edge_factor: float = 0.55,
    trailing_edge_factor: float = 1.60,
) -> np.ndarray:
    r"""Fatores de banda por posição do coeficiente de Bernstein.

    Constrói um perfil suave que vale ``leading_edge_factor`` no primeiro
    coeficiente, ``1.0`` no meio e ``trailing_edge_factor`` no último, usando
    interpolação em cosseno (derivada nula nos extremos e no ponto central).

    Args:
        n_coefficients: Número de coeficientes por superfície.
        leading_edge_factor: Fator no bordo de ataque.
        trailing_edge_factor: Fator no bordo de fuga.

    Returns:
        Vetor ``(n_coefficients,)`` de fatores positivos.
    """
    if n_coefficients < 2:
        return np.ones(max(n_coefficients, 1))

    t = np.linspace(0.0, 1.0, n_coefficients)
    smooth = 0.5 * (1.0 - np.cos(np.pi * t))  # 0 -> 1, suave nas pontas

    first_half = t <= 0.5
    factors = np.empty(n_coefficients)
    # Bordo de ataque -> centro
    factors[first_half] = leading_edge_factor + (1.0 - leading_edge_factor) * (
        smooth[first_half] / max(smooth[first_half][-1], 1e-9)
    )
    # Centro -> bordo de fuga
    if np.any(~first_half):
        tail = smooth[~first_half]
        span = max(tail[-1] - tail[0], 1e-9)
        factors[~first_half] = 1.0 + (trailing_edge_factor - 1.0) * (tail - tail[0]) / span
    return np.clip(factors, 1e-3, None)


# --------------------------------------------------------------------------- #
# Hicks-Henne
# --------------------------------------------------------------------------- #


class HicksHenneParameterization:
    """Perturbação da geometria de partida por funções-bolha de Hicks-Henne.

    Args:
        n_bumps: Número de bolhas por superfície.
        amplitude: Amplitude máxima de cada bolha [corda].
        width_exponent: Expoente :math:`t` que controla a largura das bolhas.
        n_points: Pontos por superfície na geometria gerada.
    """

    def __init__(
        self,
        n_bumps: int = 8,
        amplitude: float = 0.01,
        width_exponent: float = 3.0,
        n_points: int = 120,
    ) -> None:
        if n_bumps < 1:
            raise ParameterizationError("n_bumps deve ser >= 1.")
        self.n_bumps = int(n_bumps)
        self.amplitude = float(amplitude)
        self.width_exponent = float(width_exponent)
        self.n_points = int(n_points)
        self._psi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, self.n_points)))
        # Centros distribuídos de forma a concentrar bolhas no terço dianteiro,
        # onde a curvatura tem maior efeito sobre a distribuição de pressão.
        t = np.linspace(0.0, 1.0, self.n_bumps + 2)[1:-1]
        self._centers = t**1.4

    @property
    def n_parameters(self) -> int:
        """Dimensão do vetor de projeto (bolhas no extradorso e intradorso)."""
        return 2 * self.n_bumps

    def _bump_matrix(self, psi: np.ndarray) -> np.ndarray:
        """Matriz ``(len(psi), n_bumps)`` com as funções-bolha."""
        columns = []
        safe = np.clip(psi, 1e-9, 1.0)
        for center in self._centers:
            exponent = math.log(0.5) / math.log(max(center, 1e-6))
            columns.append(np.sin(np.pi * safe**exponent) ** self.width_exponent)
        return np.column_stack(columns)

    def to_airfoil(
        self, base: Airfoil, vector: Sequence[float], name: str = "hh"
    ) -> Airfoil:
        """Aplica as perturbações ao perfil de partida.

        Args:
            base: Perfil semente.
            vector: Amplitudes ``[extradorso..., intradorso...]``.
            name: Nome do perfil resultante.

        Returns:
            Novo perfil perturbado.
        """
        v = np.asarray(vector, dtype=float)
        if len(v) != self.n_parameters:
            raise ParameterizationError(
                f"Vetor com {len(v)} elementos; esperado {self.n_parameters}."
            )
        upper, lower = base.surfaces()
        psi = self._psi
        bumps = self._bump_matrix(psi)

        yu = _interp_surface(upper, psi) + bumps @ v[: self.n_bumps]
        yl = _interp_surface(lower, psi) + bumps @ v[self.n_bumps :]

        coords = np.vstack(
            [
                np.column_stack([psi, yu])[::-1],
                np.column_stack([psi, yl])[1:],
            ]
        )
        return Airfoil(name=name, coords=coords)

    def bounds(self) -> List[Tuple[float, float]]:
        """Limites simétricos de amplitude para todas as bolhas."""
        return [(-self.amplitude, self.amplitude)] * self.n_parameters

    def seed_vector(self) -> np.ndarray:
        """Vetor nulo, que reproduz exatamente o perfil de partida."""
        return np.zeros(self.n_parameters)

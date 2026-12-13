r"""Acoplamento viscoso: da circulação do VLM ao arrasto real de cada faixa.

O que o VLM não sabe
--------------------

O VLM resolve escoamento potencial. Ele acerta a **distribuição** de
sustentação e o arrasto induzido, mas não tem viscosidade: não conhece arrasto
de perfil, não conhece estol, e daria sustentação crescendo indefinidamente com
o ângulo de ataque.

A informação que falta está nas polares do XFOIL. A ponte entre os dois é a
teoria de faixas: cada faixa da envergadura é tratada como se fosse um perfil
bidimensional operando no seu :math:`c_l` local, e a polar da seção diz qual o
arrasto e a que distância do estol ela está.

.. math::

    C_{D_{visc}} = \frac{1}{S}\sum_s c_d\bigl(c_{l,s},\,Re_s\bigr)\,S_s

Reynolds local
--------------

O Reynolds de uma faixa depende da **corda local**, e numa asa afilada a ponta
pode operar com metade do Reynolds da raiz. Como o arrasto de perfil em baixo
Reynolds é sensível — a bolha laminar aparece e some nessa faixa —, usar um
Reynolds único para a asa inteira introduz erro justamente onde o estol começa.

O módulo roda cada perfil em alguns Reynolds distintos e interpola em
:math:`\log Re`, que é a variável na qual as curvas de arrasto são mais
próximas de retas.

Mistura entre seções
--------------------

Uma faixa entre duas seções de perfis diferentes recebe a média ponderada das
duas polares, com o mesmo peso usado para interpolar a geometria. É o
tratamento do XFLR5, e corresponde ao que a asa real faz: a nervura
intermediária é uma transição entre as duas.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AnalysisConfig, XfoilConfig
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil
from xfoil.polar import Polar, compute_metrics
from xfoil.runner import AnalysisRequest, XfoilRunner

logger = get_logger(__name__)

#: Reynolds mínimo aceito antes de avisar que o XFOIL não é confiável.
MIN_TRUSTED_REYNOLDS = 40_000.0


class StripError(ValueError):
    """Falta de dados viscosos para uma faixa."""


@dataclass
class SectionPolar:
    """Polar viscosa de um perfil em um Reynolds.

    Attributes:
        airfoil: Nome do perfil.
        reynolds: Reynolds da polar.
        cl: Sustentação, no ramo anterior ao estol.
        cd: Arrasto correspondente.
        cm: Momento correspondente.
        cl_max: Sustentação máxima detectada pelo critério de estol.
        cl_min: Sustentação mínima (estol negativo).
        alpha: Ângulos correspondentes ao trecho utilizável [graus].
    """

    airfoil: str
    reynolds: float
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    cl_max: float
    cl_min: float
    alpha: np.ndarray = field(default_factory=lambda: np.empty(0))

    @classmethod
    def from_polar(
        cls, polar: Polar, analysis: AnalysisConfig, reynolds: float
    ) -> "SectionPolar":
        """Extrai da polar do XFOIL o que a teoria de faixas precisa."""
        metrics = compute_metrics(polar, analysis)
        order = np.argsort(polar.alpha)
        alpha = np.asarray(polar.alpha, float)[order]
        cl = np.asarray(polar.cl, float)[order]
        cd = np.asarray(polar.cd, float)[order]
        cm = np.asarray(polar.cm, float)[order]

        peak = int(np.argmax(cl))
        trough = int(np.argmin(cl))
        low = min(trough, peak)

        # Só o trecho monotônico entre o estol negativo e o positivo é
        # utilizável: fora dele o mesmo cl corresponde a dois estados
        # diferentes, e interpolar misturaria os dois.
        usable = slice(low, peak + 1)
        return cls(
            airfoil=polar.name,
            reynolds=float(reynolds),
            cl=cl[usable],
            cd=cd[usable],
            cm=cm[usable],
            cl_max=float(metrics.get("CLmax", cl[peak])),
            cl_min=float(metrics.get("CLmin", cl[trough])),
            alpha=alpha[usable],
        )

    @property
    def zero_lift_angle(self) -> float:
        r"""Ângulo de sustentação nula medido na polar [graus].

        É a curvatura do perfil vista pelo XFOIL, camada limite inclusa — e
        por isso um pouco menor, em módulo, que a da teoria de perfil fino.
        É o número que o método de vórtices precisa para saber que a seção
        sustenta a ângulo de ataque nulo.

        Devolve zero quando a polar não cruza ``cl = 0``, que é o caso de uma
        varredura só no ramo positivo: sem o cruzamento, qualquer valor seria
        extrapolação.
        """
        if self.alpha.size < 2 or self.cl.size != self.alpha.size:
            return 0.0
        if float(np.min(self.cl)) > 0.0 or float(np.max(self.cl)) < 0.0:
            return 0.0
        return float(np.interp(0.0, self.cl, self.alpha))

    def cl_at_alpha(self, alpha_deg: float) -> float:
        """``cl`` no ângulo pedido [graus], no trecho convergido da polar.

        Fora dele fica no valor da extremidade (``clmax`` depois do estol,
        ``clmin`` antes do estol negativo): a polar do XFOIL não diz o que
        acontece além, e um patamar é a hipótese menos arbitrária.
        """
        if self.alpha.size < 2:
            return float("nan")
        return float(np.interp(alpha_deg, self.alpha, self.cl))

    @property
    def alpha_cl_max(self) -> float:
        """Ângulo do ``clmax`` [graus] (fim do trecho utilizável)."""
        return float(self.alpha[-1]) if self.alpha.size else float("nan")

    def drag_at(self, cl_value: float) -> float:
        """Arrasto de perfil no ``cl`` pedido.

        Fora da faixa convergida devolve o valor da extremidade — nunca
        extrapola, o que produziria arrasto negativo perto do estol negativo.
        """
        if self.cl.size == 0:
            return float("nan")
        return float(np.interp(cl_value, self.cl, self.cd))

    def moment_at(self, cl_value: float) -> float:
        """Momento de perfil no ``cl`` pedido."""
        if self.cm.size == 0:
            return 0.0
        return float(np.interp(cl_value, self.cl, self.cm))


@dataclass
class SectionData:
    """Conjunto de polares de um perfil em vários Reynolds.

    Attributes:
        airfoil: Nome do perfil.
        polars: Polares, ordenadas por Reynolds crescente.
    """

    airfoil: str
    polars: List[SectionPolar] = field(default_factory=list)

    def _weights(self, reynolds: float) -> Tuple[int, int, float]:
        """Índices vizinhos e peso da interpolação em ``log Re``."""
        values = np.array([p.reynolds for p in self.polars], dtype=float)
        if values.size == 1:
            return 0, 0, 0.0
        target = math.log(max(reynolds, 1.0))
        logs = np.log(np.maximum(values, 1.0))
        if target <= logs[0]:
            return 0, 0, 0.0
        if target >= logs[-1]:
            last = len(values) - 1
            return last, last, 0.0
        upper = int(np.searchsorted(logs, target))
        lower = upper - 1
        weight = (target - logs[lower]) / (logs[upper] - logs[lower])
        return lower, upper, float(weight)

    def drag_at(self, cl_value: float, reynolds: float) -> float:
        """Arrasto de perfil no ``cl`` e Reynolds pedidos."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a = self.polars[lower].drag_at(cl_value)
        b = self.polars[upper].drag_at(cl_value)
        return float(a + weight * (b - a))

    def moment_at(self, cl_value: float, reynolds: float) -> float:
        """Momento de perfil no ``cl`` e Reynolds pedidos."""
        if not self.polars:
            return 0.0
        lower, upper, weight = self._weights(reynolds)
        a = self.polars[lower].moment_at(cl_value)
        b = self.polars[upper].moment_at(cl_value)
        return float(a + weight * (b - a))

    def cl_at_alpha(self, alpha_deg: float, reynolds: float) -> float:
        """``cl`` no ângulo e Reynolds pedidos."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a = self.polars[lower].cl_at_alpha(alpha_deg)
        b = self.polars[upper].cl_at_alpha(alpha_deg)
        return float(a + weight * (b - a))

    def alpha_cl_max_at(self, reynolds: float) -> float:
        """Ângulo do ``clmax`` no Reynolds pedido [graus]."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a, b = self.polars[lower].alpha_cl_max, self.polars[upper].alpha_cl_max
        return float(a + weight * (b - a))

    def cl_max_at(self, reynolds: float) -> float:
        """``clmax`` interpolado no Reynolds pedido."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a, b = self.polars[lower].cl_max, self.polars[upper].cl_max
        return float(a + weight * (b - a))

    def zero_lift_at(self, reynolds: float) -> float:
        """Ângulo de sustentação nula interpolado no Reynolds pedido."""
        if not self.polars:
            return 0.0
        lower, upper, weight = self._weights(reynolds)
        a = self.polars[lower].zero_lift_angle
        b = self.polars[upper].zero_lift_angle
        return float(a + weight * (b - a))

    def cl_min_at(self, reynolds: float) -> float:
        """``clmin`` interpolado no Reynolds pedido."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a, b = self.polars[lower].cl_min, self.polars[upper].cl_min
        return float(a + weight * (b - a))


# --------------------------------------------------------------------------- #
# Banco de polares
# --------------------------------------------------------------------------- #


class SectionPolarBank:
    """Polares viscosas de todos os perfis da aeronave.

    Args:
        data: Mapa ``nome do perfil -> SectionData``.
    """

    def __init__(self, data: Optional[Dict[str, SectionData]] = None) -> None:
        self.data: Dict[str, SectionData] = dict(data or {})

    def __contains__(self, name: str) -> bool:
        return name in self.data

    def names(self) -> List[str]:
        """Perfis disponíveis."""
        return sorted(self.data)

    def blended(
        self, inner: str, outer: str, fraction: float
    ) -> Tuple[Optional[SectionData], Optional[SectionData], float]:
        """Par de perfis que envolve a faixa e o peso da mistura."""
        a = self.data.get(inner)
        b = self.data.get(outer)
        if a is None and b is None:
            return None, None, 0.0
        if a is None:
            return b, b, 0.0
        if b is None:
            return a, a, 0.0
        return a, b, float(np.clip(fraction, 0.0, 1.0))

    def zero_lift(
        self, inner: str, outer: str, fraction: float, reynolds: float
    ) -> float:
        """Ângulo de sustentação nula da faixa, misturando os dois perfis."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return 0.0
        first = a.zero_lift_at(reynolds)
        second = b.zero_lift_at(reynolds)
        return float(first + weight * (second - first))

    def drag(
        self, inner: str, outer: str, fraction: float, cl_value: float, reynolds: float
    ) -> float:
        """Arrasto de perfil da faixa, já misturando os dois perfis vizinhos."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.drag_at(cl_value, reynolds)
        second = b.drag_at(cl_value, reynolds)
        return float(first + weight * (second - first))

    def moment(
        self, inner: str, outer: str, fraction: float, cl_value: float, reynolds: float
    ) -> float:
        """Momento de perfil da faixa."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return 0.0
        first = a.moment_at(cl_value, reynolds)
        second = b.moment_at(cl_value, reynolds)
        return float(first + weight * (second - first))

    def cl_max(
        self, inner: str, outer: str, fraction: float, reynolds: float
    ) -> float:
        """``clmax`` local da faixa."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cl_max_at(reynolds)
        second = b.cl_max_at(reynolds)
        return float(first + weight * (second - first))

    def cl_at_alpha(
        self, inner: str, outer: str, fraction: float, alpha_deg: float, reynolds: float
    ) -> float:
        """``cl`` viscoso da faixa no ângulo de seção pedido [graus]."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cl_at_alpha(alpha_deg, reynolds)
        second = b.cl_at_alpha(alpha_deg, reynolds)
        return float(first + weight * (second - first))

    def alpha_cl_max(
        self, inner: str, outer: str, fraction: float, reynolds: float
    ) -> float:
        """Ângulo de seção do ``clmax`` da faixa [graus]."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.alpha_cl_max_at(reynolds)
        second = b.alpha_cl_max_at(reynolds)
        return float(first + weight * (second - first))

    def cl_min(
        self, inner: str, outer: str, fraction: float, reynolds: float
    ) -> float:
        """``clmin`` local da faixa."""
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cl_min_at(reynolds)
        second = b.cl_min_at(reynolds)
        return float(first + weight * (second - first))


def reynolds_levels(
    chords: Sequence[float], velocity: float, kinematic_viscosity: float, count: int = 3
) -> List[float]:
    """Reynolds representativos das cordas presentes na aeronave.

    Distribuídos geometricamente entre o menor e o maior Reynolds local, porque
    é em escala logarítmica que a variação do arrasto com o Reynolds é mais
    próxima de linear — o que torna a interpolação posterior mais fiel.

    Args:
        chords: Cordas locais [m].
        velocity: Velocidade de referência [m/s].
        kinematic_viscosity: Viscosidade cinemática [m²/s].
        count: Número de níveis.

    Returns:
        Lista de Reynolds, do menor para o maior.
    """
    values = np.asarray([c for c in chords if c > 0], dtype=float)
    if values.size == 0 or velocity <= 0 or kinematic_viscosity <= 0:
        return []
    low = float(values.min() * velocity / kinematic_viscosity)
    high = float(values.max() * velocity / kinematic_viscosity)
    if count <= 1 or high <= low * 1.05:
        return [0.5 * (low + high)]
    return list(np.geomspace(low, high, count))


def build_polar_bank(
    runner: XfoilRunner,
    airfoils: Dict[str, Airfoil],
    reynolds_values: Sequence[float],
    xfoil: XfoilConfig,
    analysis: AnalysisConfig,
    n_workers: Optional[int] = None,
    progress=None,
) -> Tuple[SectionPolarBank, List[Tuple[str, str]]]:
    """Roda o XFOIL para cada perfil em cada Reynolds pedido.

    Args:
        runner: Executor do XFOIL.
        airfoils: Perfis, por nome.
        reynolds_values: Reynolds a analisar.
        xfoil: Parâmetros do solver.
        analysis: Faixa de alpha e critérios.
        n_workers: Processos paralelos.
        progress: Callback de progresso.

    Returns:
        Tupla ``(banco, falhas)``.
    """
    requests: List[AnalysisRequest] = []
    keys: Dict[str, Tuple[str, float]] = {}

    for name, airfoil in airfoils.items():
        for reynolds in reynolds_values:
            config = copy.deepcopy(xfoil)
            config.reynolds = float(reynolds)
            label = f"{name}__Re{int(round(reynolds)):d}"
            requests.append(
                AnalysisRequest(
                    airfoil=airfoil, xfoil=config, analysis=analysis,
                    label=label, tag="aircraft",
                )
            )
            keys[label] = (name, float(reynolds))
            if reynolds < MIN_TRUSTED_REYNOLDS:
                logger.warning(
                    "%s: Reynolds local de %.0f está abaixo da faixa em que o "
                    "XFOIL é confiável.", name, reynolds,
                )

    polars = runner.run_batch(requests, n_workers=n_workers, progress=progress)

    bank = SectionPolarBank()
    failures: List[Tuple[str, str]] = []

    for label, polar in polars.items():
        name, reynolds = keys.get(label, (label, 0.0))
        if polar.status == "failed":
            failures.append((label, "; ".join(polar.messages) or "XFOIL falhou"))
            continue
        try:
            section = SectionPolar.from_polar(polar, analysis, reynolds)
        except (ValueError, IndexError) as error:
            failures.append((label, f"polar inutilizável: {error}"))
            continue
        bank.data.setdefault(name, SectionData(airfoil=name)).polars.append(section)

    for data in bank.data.values():
        data.polars.sort(key=lambda p: p.reynolds)

    return bank, failures

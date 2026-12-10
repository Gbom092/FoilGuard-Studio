r"""Conjunto de polares em várias alturas do solo.

Por que uma altura só não basta
-------------------------------

O efeito solo depende de :math:`h/b`, e :math:`h` **muda durante a decolagem**.
Na rolagem o avião está a 20 ou 30 cm do chão e o ganho é grande; ao transpor o
obstáculo de 90 cm ele já perdeu boa parte desse ganho; a 2 m não sobra quase
nada.

Resolver a aeronave numa altura fixa e usar o resultado o tempo todo erra nos
dois sentidos ao mesmo tempo: superestima a sustentação no trecho de subida —
justamente o que decide se o obstáculo é transposto — e subestima o ganho na
rolagem, se a altura escolhida for a do obstáculo.

Como funciona
-------------

A aeronave é resolvida em algumas alturas e, durante a integração da
trajetória, os coeficientes vêm de uma interpolação pela altura instantânea. A
polar de ar livre entra como âncora superior: acima da maior altura calculada, o
resultado converge para ela em vez de extrapolar.

A interpolação é feita em :math:`\log h`, e não em :math:`h`. O efeito solo varia
rápido perto do chão e devagar longe dele; interpolar linearmente em :math:`h`
entre 0,2 m e 0,8 m daria um erro grande no meio do intervalo, que é onde o
avião passa a maior parte do tempo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.analysis import AircraftAnalyzer, AircraftPolar
from aircraft.geometry import Aircraft
from aircraft.strip import SectionPolarBank
from core.config import Analysis3DConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Altura, em múltiplos da envergadura, tratada como ar livre.
FREE_AIR_SPAN_FACTOR = 3.0


@dataclass
class GroundPolarSet:
    """Polares da aeronave em várias alturas, prontas para interpolação.

    Attributes:
        heights: Alturas resolvidas [m], crescentes. A última é a de ar livre.
        polars: Polar correspondente a cada altura.
        span: Envergadura de referência [m].
    """

    heights: List[float] = field(default_factory=list)
    polars: List[AircraftPolar] = field(default_factory=list)
    span: float = 1.0

    # ------------------------------------------------------------------ #
    @property
    def free_air(self) -> AircraftPolar:
        """Polar de ar livre (a de maior altura)."""
        return self.polars[-1]

    def at_ground(self) -> AircraftPolar:
        """Polar na menor altura resolvida."""
        return self.polars[0]

    # ------------------------------------------------------------------ #
    def _weights(self, height: float) -> Tuple[int, int, float]:
        """Índices vizinhos e peso da interpolação em ``log h``."""
        values = np.asarray(self.heights, dtype=float)
        if values.size == 1:
            return 0, 0, 0.0

        target = math.log(max(height, 1e-4))
        logs = np.log(np.maximum(values, 1e-4))

        if target <= logs[0]:
            return 0, 0, 0.0
        if target >= logs[-1]:
            last = len(values) - 1
            return last, last, 0.0

        upper = int(np.searchsorted(logs, target))
        lower = upper - 1
        weight = (target - logs[lower]) / (logs[upper] - logs[lower])
        return lower, upper, float(weight)

    # ------------------------------------------------------------------ #
    def coefficients(self, alpha_deg: float, height: float) -> Tuple[float, float]:
        """Coeficientes da aeronave no ângulo e na altura indicados.

        Args:
            alpha_deg: Ângulo de ataque [graus].
            height: Altura em relação ao solo [m].

        Returns:
            Tupla ``(CL, CD)``.
        """
        lower, upper, weight = self._weights(height)
        cl_low, cd_low = _interpolate_polar(self.polars[lower], alpha_deg)
        if lower == upper or weight <= 0.0:
            return cl_low, cd_low
        cl_high, cd_high = _interpolate_polar(self.polars[upper], alpha_deg)
        return (
            float(cl_low + weight * (cl_high - cl_low)),
            float(cd_low + weight * (cd_high - cd_low)),
        )

    def cl_max(self, height: float) -> float:
        """``CLmax`` utilizável na altura indicada."""
        lower, upper, weight = self._weights(height)
        low = self.polars[lower].cl_max
        if lower == upper or weight <= 0.0:
            return float(low)
        high = self.polars[upper].cl_max
        return float(low + weight * (high - low))

    def describe(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Alturas resolvidas [m]": ", ".join(f"{h:.2f}" for h in self.heights[:-1])
            or "—",
            "Altura tratada como ar livre [m]": f"{self.heights[-1]:.2f}",
            "CLmax junto ao solo": f"{self.polars[0].cl_max:.3f}",
            "CLmax em ar livre": f"{self.free_air.cl_max:.3f}",
        }


def _interpolate_polar(polar: AircraftPolar, alpha_deg: float) -> Tuple[float, float]:
    """``(CL, CD)`` de uma polar no ângulo pedido, sem extrapolar.

    Fora da faixa calculada os valores das extremidades são mantidos. Uma polar
    extrapolada para além do estol produziria sustentação crescendo sem limite,
    e a trajetória "decolaria" com qualquer carga.
    """
    if not polar.points:
        return float("nan"), float("nan")
    alpha = polar.alpha
    return (
        float(np.interp(alpha_deg, alpha, polar.cl)),
        float(np.interp(alpha_deg, alpha, polar.cd)),
    )


def build_ground_set(
    aircraft: Aircraft,
    bank: Optional[SectionPolarBank],
    config: Analysis3DConfig,
    wing_height_m: float,
    parasite_cd: float = 0.0,
    free_air_polar: Optional[AircraftPolar] = None,
    progress=None,
    cancelled=None,
) -> GroundPolarSet:
    """Resolve a aeronave nas alturas configuradas e monta o conjunto.

    Args:
        aircraft: Geometria validada.
        bank: Polares viscosas das seções.
        config: Parâmetros da análise 3D.
        wing_height_m: Altura de referência da asa [m].
        parasite_cd: Arrasto parasita adicional.
        free_air_polar: Polar de ar livre já calculada, para reaproveitar.
        progress: Callback ``(feito, total, rótulo, detalhe)``.
        cancelled: Consultado entre as alturas; interrompe o conjunto.

    Returns:
        :class:`GroundPolarSet` com as alturas em ordem crescente.
    """
    factors = sorted({float(f) for f in config.ground_height_factors if f > 0})
    heights = [wing_height_m * factor for factor in factors]

    free_height = max(
        FREE_AIR_SPAN_FACTOR * aircraft.reference_span, (heights[-1] if heights else 1.0) * 2.0
    )

    polars: List[AircraftPolar] = []
    total = len(heights) + 1

    for index, height in enumerate(heights, start=1):
        if progress is not None:
            progress(index, total, "efeito solo", f"altura {height:.2f} m")
        analyzer = AircraftAnalyzer(
            aircraft, bank, config, parasite_cd=parasite_cd,
            ground_height=height, trim_control=config.trim_control,
            cancelled=cancelled,
        )
        polars.append(analyzer.run())

    if free_air_polar is None:
        if progress is not None:
            progress(total, total, "efeito solo", "ar livre")
        free_air_polar = AircraftAnalyzer(
            aircraft, bank, config, parasite_cd=parasite_cd,
            trim_control=config.trim_control, cancelled=cancelled,
        ).run()

    heights.append(free_height)
    polars.append(free_air_polar)

    logger.info(
        "Efeito solo resolvido em %d altura(s): %s m; CLmax de %.3f junto ao "
        "solo contra %.3f em ar livre.",
        len(heights) - 1,
        ", ".join(f"{h:.2f}" for h in heights[:-1]),
        polars[0].cl_max, polars[-1].cl_max,
    )
    return GroundPolarSet(heights=heights, polars=polars, span=aircraft.reference_span)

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


def viterna(alpha_deg: float, alpha_s_deg: float, cl_s: float, cd_s: float, cd_max: float) -> Tuple[float, float]:
    r"""Extrapolação pós-estol de Viterna e Corrigan (NASA CP-2230, 1982).

    A partir do último ponto convergido :math:`(\alpha_s, c_{l,s}, c_{d,s})`
    até 90°, com :math:`C_{D,max} = 1{,}11 + 0{,}018\,AR`:

    .. math::
        c_l = \tfrac{C_{D,max}}{2}\sin 2\alpha + A_2\frac{\cos^2\alpha}{\sin\alpha},\qquad
        c_d = C_{D,max}\sin^2\alpha + B_2\cos\alpha

    com :math:`A_2 = (c_{l,s} - C_{D,max}\sin\alpha_s\cos\alpha_s)\sin\alpha_s/\cos^2\alpha_s`
    e :math:`B_2 = (c_{d,s} - C_{D,max}\sin^2\alpha_s)/\cos\alpha_s`; as duas
    curvas partem exatamente do último ponto da polar.
    """
    a = math.radians(min(max(alpha_deg, alpha_s_deg), 90.0))
    a_s = math.radians(alpha_s_deg)
    if a_s <= 1e-6:
        return cl_s, cd_s
    a2 = (cl_s - cd_max * math.sin(a_s) * math.cos(a_s)) * math.sin(a_s) / math.cos(a_s) ** 2
    b2 = (cd_s - cd_max * math.sin(a_s) ** 2) / math.cos(a_s)
    cl = 0.5 * cd_max * math.sin(2 * a) + a2 * math.cos(a) ** 2 / max(math.sin(a), 1e-9)
    cd = cd_max * math.sin(a) ** 2 + b2 * math.cos(a)
    return float(cl), float(max(cd, cd_s))


#: Faixa de transição [graus] entre o último ponto da polar e a curva de
#: Viterna. A extrapolação pura muda a inclinação de zero para cerca de
#: −4/rad de uma vez; a mistura suave (smoothstep) evita esse degrau, que não
#: existe num estol de bordo de fuga e atrapalha a convergência do VLM.
VITERNA_BLEND_DEG = 5.0


def viterna_blended(alpha_deg: float, alpha_s_deg: float, cl_s: float, cd_s: float,
                    cd_max: float) -> Tuple[float, float]:
    """Viterna com transição suave a partir do último ponto da polar."""
    cl_v, cd_v = viterna(alpha_deg, alpha_s_deg, cl_s, cd_s, cd_max)
    x = min(max((alpha_deg - alpha_s_deg) / VITERNA_BLEND_DEG, 0.0), 1.0)
    f = x * x * (3.0 - 2.0 * x)
    return cl_s + f * (cl_v - cl_s), cd_s + f * (cd_v - cd_s)


def viterna_cd_max(aspect_ratio: float) -> float:
    """CDmax de placa plana da extrapolação, limitado a AR ≤ 50."""
    return 1.11 + 0.018 * min(max(aspect_ratio, 0.0), 50.0)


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
        cd_max: ``CDmax`` da extrapolação pós-estol de Viterna; ``nan``
            desliga a extrapolação (patamar no clmax, como antes).
    """

    airfoil: str
    reynolds: float
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    cl_max: float
    cl_min: float
    alpha: np.ndarray = field(default_factory=lambda: np.empty(0))
    cd_max: float = float("nan")

    @property
    def post_stall(self) -> bool:
        return math.isfinite(self.cd_max) and self.alpha.size >= 2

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
        if self.post_stall:
            if alpha_deg > self.alpha[-1]:
                return viterna_blended(alpha_deg, float(self.alpha[-1]), float(self.cl[-1]), float(self.cd[-1]),
                               self.cd_max)[0]
            if alpha_deg < self.alpha[0] and self.alpha[0] < 0:
                # Lado negativo: o mesmo modelo, espelhado.
                return -viterna_blended(-alpha_deg, -float(self.alpha[0]), -float(self.cl[0]), float(self.cd[0]),
                                self.cd_max)[0]
        return float(np.interp(alpha_deg, self.alpha, self.cl))

    def cd_at_alpha(self, alpha_deg: float) -> float:
        """Arrasto no ângulo pedido; além do estol, pela extrapolação de Viterna."""
        if self.alpha.size < 2:
            return float("nan")
        if self.post_stall:
            if alpha_deg > self.alpha[-1]:
                return viterna_blended(alpha_deg, float(self.alpha[-1]), float(self.cl[-1]), float(self.cd[-1]),
                               self.cd_max)[1]
            if alpha_deg < self.alpha[0] and self.alpha[0] < 0:
                return viterna_blended(-alpha_deg, -float(self.alpha[0]), -float(self.cl[0]), float(self.cd[0]),
                               self.cd_max)[1]
        return float(np.interp(alpha_deg, self.alpha, self.cd))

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

    def cd_at_alpha(self, alpha_deg: float, reynolds: float) -> float:
        """Arrasto no ângulo e Reynolds pedidos (com o pós-estol, se ligado)."""
        if not self.polars:
            return float("nan")
        lower, upper, weight = self._weights(reynolds)
        a = self.polars[lower].cd_at_alpha(alpha_deg)
        b = self.polars[upper].cd_at_alpha(alpha_deg)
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
        #: Polares do perfil com o comando defletido:
        #: ``(perfil, dobradiça x/c) -> {deflexão [°]: nome no banco}``.
        self.flap_variants: Dict[Tuple[str, float], Dict[float, str]] = {}

    @staticmethod
    def flap_name(name: str, hinge: float, delta: float) -> str:
        return f"{name}~flap{delta:+g}@{hinge:.2f}"

    def add_flap_variant(self, name: str, hinge: float, delta: float, variant: str) -> None:
        key = (name, round(float(hinge), 3))
        self.flap_variants.setdefault(key, {0.0: name})[float(delta)] = variant

    def has_flaps(self) -> bool:
        return bool(self.flap_variants)

    def _flap_pairs(self, inner: str, outer: str, flap) -> List[Tuple[str, str, float]]:
        """Pares (interno, externo, peso) que interpolam a deflexão pedida.

        Sem polares defletidas dos perfis da faixa, devolve o par original: o
        comando entra só pelo VLM (como um ângulo equivalente).
        """
        if not flap:
            return [(inner, outer, 1.0)]
        hinge, delta = flap
        if abs(delta) < 1e-6:
            return [(inner, outer, 1.0)]
        h = round(float(hinge), 3)
        vi = self.flap_variants.get((inner, h))
        vo = self.flap_variants.get((outer, h))
        if inner not in self.data:
            vi = None
        if outer not in self.data:
            vo = None
        if vi is None and vo is None:
            return [(inner, outer, 1.0)]
        # Perfil sem variantes (ou ausente do banco): fica sem deflexão.
        vi = vi or {}
        vo = vo or {}
        deltas = sorted((set(vi) & set(vo)) if (vi and vo) else (set(vi) | set(vo)))
        if len(deltas) < 2:
            return [(inner, outer, 1.0)]
        d = float(np.clip(delta, deltas[0], deltas[-1]))
        k = min(max(int(np.searchsorted(deltas, d)), 1), len(deltas) - 1)
        d0, d1 = deltas[k - 1], deltas[k]
        w = 0.0 if d1 == d0 else (d - d0) / (d1 - d0)
        return [(vi.get(d0, inner), vo.get(d0, outer), 1.0 - w),
                (vi.get(d1, inner), vo.get(d1, outer), w)]

    def _mix(self, method, inner: str, outer: str, flap, *args) -> float:
        pairs = self._flap_pairs(inner, outer, flap)
        if len(pairs) == 1:
            return method(inner, outer, *args)
        total = 0.0
        for a, b, w in pairs:
            if w <= 0.0:
                continue
            value = method(a, b, *args)
            if not math.isfinite(value):
                return method(inner, outer, *args)
            total += w * value
        return float(total)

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
        self, inner: str, outer: str, fraction: float, reynolds: float, flap=None
    ) -> float:
        """Ângulo de sustentação nula da faixa, misturando os dois perfis."""
        if flap:
            return self._mix(lambda a, b, *x: self.zero_lift(a, b, *x), inner, outer, flap, fraction, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return 0.0
        first = a.zero_lift_at(reynolds)
        second = b.zero_lift_at(reynolds)
        return float(first + weight * (second - first))

    def drag(
        self, inner: str, outer: str, fraction: float, cl_value: float, reynolds: float, flap=None
    ) -> float:
        """Arrasto de perfil da faixa, já misturando os dois perfis vizinhos."""
        if flap:
            return self._mix(lambda a, b, *x: self.drag(a, b, *x), inner, outer, flap, fraction, cl_value, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.drag_at(cl_value, reynolds)
        second = b.drag_at(cl_value, reynolds)
        return float(first + weight * (second - first))

    def set_post_stall(self, aspect_ratio: Optional[float]) -> None:
        """Liga (``aspect_ratio``) ou desliga (``None``) a extrapolação de Viterna."""
        cd_max = viterna_cd_max(aspect_ratio) if aspect_ratio is not None else float("nan")
        for section in self.data.values():
            for polar in section.polars:
                polar.cd_max = cd_max

    def drag_at_alpha(
        self, inner: str, outer: str, fraction: float, alpha_deg: float, reynolds: float, flap=None
    ) -> float:
        """Arrasto de perfil da faixa no ângulo efetivo (usado depois do estol)."""
        if flap:
            return self._mix(lambda a, b, *x: self.drag_at_alpha(a, b, *x), inner, outer, flap, fraction, alpha_deg, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cd_at_alpha(alpha_deg, reynolds)
        second = b.cd_at_alpha(alpha_deg, reynolds)
        return float(first + weight * (second - first))

    def moment(
        self, inner: str, outer: str, fraction: float, cl_value: float, reynolds: float, flap=None
    ) -> float:
        """Momento de perfil da faixa."""
        if flap:
            return self._mix(lambda a, b, *x: self.moment(a, b, *x), inner, outer, flap, fraction, cl_value, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return 0.0
        first = a.moment_at(cl_value, reynolds)
        second = b.moment_at(cl_value, reynolds)
        return float(first + weight * (second - first))

    def cl_max(
        self, inner: str, outer: str, fraction: float, reynolds: float, flap=None
    ) -> float:
        """``clmax`` local da faixa."""
        if flap:
            return self._mix(lambda a, b, *x: self.cl_max(a, b, *x), inner, outer, flap, fraction, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cl_max_at(reynolds)
        second = b.cl_max_at(reynolds)
        return float(first + weight * (second - first))

    def cl_at_alpha(
        self, inner: str, outer: str, fraction: float, alpha_deg: float, reynolds: float, flap=None
    ) -> float:
        """``cl`` viscoso da faixa no ângulo de seção pedido [graus]."""
        if flap:
            return self._mix(lambda a, b, *x: self.cl_at_alpha(a, b, *x), inner, outer, flap, fraction, alpha_deg, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.cl_at_alpha(alpha_deg, reynolds)
        second = b.cl_at_alpha(alpha_deg, reynolds)
        return float(first + weight * (second - first))

    def alpha_cl_max(
        self, inner: str, outer: str, fraction: float, reynolds: float, flap=None
    ) -> float:
        """Ângulo de seção do ``clmax`` da faixa [graus]."""
        if flap:
            return self._mix(lambda a, b, *x: self.alpha_cl_max(a, b, *x), inner, outer, flap, fraction, reynolds)
        a, b, weight = self.blended(inner, outer, fraction)
        if a is None:
            return float("nan")
        first = a.alpha_cl_max_at(reynolds)
        second = b.alpha_cl_max_at(reynolds)
        return float(first + weight * (second - first))

    def cl_min(
        self, inner: str, outer: str, fraction: float, reynolds: float, flap=None
    ) -> float:
        """``clmin`` local da faixa."""
        if flap:
            return self._mix(lambda a, b, *x: self.cl_min(a, b, *x), inner, outer, flap, fraction, reynolds)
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
        return [snap_reynolds(0.5 * (low + high))]
    raw = np.geomspace(low, high, count)
    # Níveis numa grade fixa: uma mudança pequena de corda, velocidade ou
    # esteira da hélice não muda os Reynolds pedidos, e as polares saem do
    # cache em vez de rodar o XFOIL de novo. As pontas vão para fora (piso e
    # teto da grade), então a faixa real continua coberta.
    out = [snap_reynolds(raw[0], "down")]
    out += [snap_reynolds(r) for r in raw[1:-1]]
    out.append(snap_reynolds(raw[-1], "up"))
    return sorted(set(out))


#: Passos da grade de Reynolds por década (40 ⇒ ~5,9 % entre vizinhos).
RE_GRID_PER_DECADE = 40


def snap_reynolds(value: float, mode: str = "nearest") -> float:
    """Leva um Reynolds à grade logarítmica fixa (arredondado a 1000).

    ``mode``: ``nearest``, ``down`` (piso) ou ``up`` (teto).
    """
    if value <= 0:
        return float(value)
    x = np.log10(float(value)) * RE_GRID_PER_DECADE
    k = {"down": np.floor, "up": np.ceil}.get(mode, np.round)(x + (1e-9 if mode == "down" else
                                                                    -1e-9 if mode == "up" else 0.0))
    return float(round(10.0 ** (k / RE_GRID_PER_DECADE), -3))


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
    from aircraft.clmax_correction import clmax_factor, corrected
    from aircraft.drag_correction import corrected as drag_corrected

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
        if getattr(analysis, "drag_correction", False):
            section = drag_corrected(section, reynolds)
        section = corrected(section, clmax_factor(analysis, airfoils[name]))
        bank.data.setdefault(name, SectionData(airfoil=name)).polars.append(section)

    for data in bank.data.values():
        data.polars.sort(key=lambda p: p.reynolds)

    return bank, failures


#: Deflexões [°] das polares com o comando defletido (bordo de fuga para baixo
#: positivo). Cobrem o curso usual de trimagem; fora delas o banco satura.
FLAP_POLAR_DELTAS: Tuple[float, ...] = (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0)


def add_flap_polars(
    bank: SectionPolarBank,
    runner: XfoilRunner,
    airfoils: Dict[str, Airfoil],
    hinges: Dict[str, Sequence[float]],
    reynolds_values: Sequence[float],
    xfoil: XfoilConfig,
    analysis: AnalysisConfig,
    deltas: Sequence[float] = FLAP_POLAR_DELTAS,
    n_workers: Optional[int] = None,
    progress=None,
) -> List[Tuple[str, str]]:
    """Acrescenta ao banco as polares dos perfis com o comando defletido.

    Para cada perfil que tem comando (``hinges``: perfil -> dobradiças x/c),
    gera o perfil com o flape simples defletido em cada ``deltas`` (mesmo
    tratamento do ``GDES › FLAP`` do XFOIL) e roda as polares. Na análise, a
    faixa com o comando defletido interpola entre essas polares: o ``clmax`` e
    o ângulo do pico passam a seguir a deflexão.

    Returns:
        Falhas ``(rótulo, motivo)``; uma deflexão que falha fica de fora e a
        interpolação usa as vizinhas.
    """
    from xfoil.shapes import flapped

    variants: Dict[str, Airfoil] = {}
    owners: Dict[str, Tuple[str, float, float]] = {}
    for name, hinge_list in hinges.items():
        base = airfoils.get(name)
        if base is None or name not in bank.data:
            continue
        for hinge in sorted({round(float(h), 3) for h in hinge_list}):
            if not 0.05 < hinge < 0.98:
                continue
            for delta in deltas:
                if abs(delta) < 1e-9:
                    continue
                vname = SectionPolarBank.flap_name(name, hinge, delta)
                try:
                    variants[vname] = flapped(base, hinge, float(delta), name=vname)
                except ValueError as error:
                    logger.warning("%s: flape de %+g° em x/c = %.2f não gerado (%s).", name, delta, hinge, error)
                    continue
                owners[vname] = (name, hinge, float(delta))
    if not variants:
        return []
    extra, failures = build_polar_bank(runner, variants, reynolds_values, xfoil, analysis,
                                       n_workers=n_workers, progress=progress)
    for vname, data in extra.data.items():
        if vname not in owners or not data.polars:
            continue
        bank.data[vname] = data
        name, hinge, delta = owners[vname]
        bank.add_flap_variant(name, hinge, delta, vname)
    return failures


def flap_hinges(aircraft) -> Dict[str, List[float]]:
    """Perfis das seções cobertas por comando e as dobradiças (x/c) deles."""
    out: Dict[str, List[float]] = {}
    for surface in aircraft.surfaces:
        if not surface.controls:
            continue
        sections = sorted(surface.sections, key=lambda sec: sec.y)
        for item in surface.controls:
            y0, y1 = float(item.y_start), float(item.y_end)
            for k, sec in enumerate(sections):
                nxt = sections[k + 1] if k + 1 < len(sections) else sec
                lo, hi = min(sec.y, nxt.y), max(sec.y, nxt.y)
                if hi >= y0 and lo <= y1 or (sec is nxt and y0 <= sec.y <= y1):
                    for foil in (sec.airfoil, nxt.airfoil):
                        if foil:
                            out.setdefault(foil, [])
                            if item.hinge_chord not in out[foil]:
                                out[foil].append(float(item.hinge_chord))
    return out


def maybe_add_flap_polars(bank, runner, airfoils, aircraft, levels, settings, xfoil, analysis,
                          n_workers=None, progress=None, message=None) -> List[Tuple[str, str]]:
    """Acrescenta as polares defletidas quando a aeronave tem comandos e a opção está ligada.

    Usa no máximo três níveis de Reynolds (pontas e meio) para limitar o
    custo; entre eles a interpolação em Reynolds é a mesma das polares base.
    """
    if not getattr(settings, "flap_polars", True) or not getattr(settings, "viscous", True):
        return []
    hinges = {n: h for n, h in flap_hinges(aircraft).items() if n in airfoils}
    if not hinges:
        return []
    lv = sorted(levels)
    if len(lv) > 3:
        lv = [lv[0], lv[len(lv) // 2], lv[-1]]
    if message is not None:
        n = sum(len(set(h)) for h in hinges.values()) * len(FLAP_POLAR_DELTAS) * len(lv)
        message(f"Polares com o comando defletido: {', '.join(sorted(hinges))}; "
                f"{', '.join(f'{d:+g}' for d in FLAP_POLAR_DELTAS)}° em {len(lv)} Reynolds ({n} polares).")
    return add_flap_polars(bank, runner, airfoils, hinges, lv, xfoil, analysis,
                           n_workers=n_workers, progress=progress)


def thin_flap_tau(hinge: float) -> float:
    r"""Eficácia do flape na teoria de perfil fino: :math:`\tau = 1 - (\theta_h - \sin\theta_h)/\pi`.

    Com :math:`\cos\theta_h = 1 - 2 x_h` (dobradiça em :math:`x_h` da corda);
    :math:`\Delta c_l = 2\pi\,\tau\,\delta`. Para 25 % de corda, τ ≈ 0,61.
    """
    theta = math.acos(float(np.clip(1.0 - 2.0 * hinge, -1.0, 1.0)))
    return 1.0 - (theta - math.sin(theta)) / math.pi


class ControlEffectiveness:
    """Fator viscoso da eficácia de cada comando: Δcl do XFOIL / Δcl do perfil fino.

    O VLM põe o comando como curvatura de perfil fino, que superestima o
    efeito de um flape simples (a camada limite na dobradiça e no bordo de
    fuga come parte dele, mais ainda em deflexões grandes). Com as polares
    defletidas no banco, o fator sai delas, num α de referência e no
    Reynolds do meio; o VLM passa a receber ``fator × deflexão``.
    """

    #: α de referência da seção [°] (trecho linear da polar).
    ALPHA_REF = 2.0

    def __init__(self, bank: "SectionPolarBank", aircraft, reynolds: float) -> None:
        self.bank = bank
        self.reynolds = float(reynolds)
        self._cache: Dict[Tuple[str, float], float] = {}
        self.members: Dict[str, List[Tuple[str, float]]] = {}
        for surface in aircraft.surfaces:
            sections = sorted(surface.sections, key=lambda sec: sec.y)
            for item in surface.controls:
                key = item.name.strip().lower()
                for k, sec in enumerate(sections):
                    nxt = sections[k + 1] if k + 1 < len(sections) else sec
                    lo, hi = min(sec.y, nxt.y), max(sec.y, nxt.y)
                    if hi >= item.y_start and lo <= item.y_end:
                        for foil in (sec.airfoil, nxt.airfoil):
                            pair = (foil, round(float(item.hinge_chord), 3))
                            if foil and pair not in self.members.setdefault(key, []):
                                self.members[key].append(pair)

    def available(self, name: str) -> bool:
        return any((foil, h) in self.bank.flap_variants for foil, h in self.members.get(name.strip().lower(), []))

    def factor(self, name: str, delta: float) -> float:
        """Fator em [0,2; 1,1]; 1 sem polares defletidas ou com deflexão nula."""
        if abs(delta) < 0.5:
            delta = math.copysign(0.5, delta if delta else 1.0)
        key = (name.strip().lower(), round(float(delta), 1))
        if key in self._cache:
            return self._cache[key]
        values = []
        for foil, hinge in self.members.get(key[0], []):
            table = self.bank.flap_variants.get((foil, hinge))
            if not table:
                continue
            # Além da maior deflexão calculada, o fator fica o da ponta da
            # tabela (o banco satura; o fator, não).
            d = float(np.clip(delta, min(table), max(table)))
            if abs(d) < 0.5:
                d = math.copysign(0.5, delta)
            base = self.bank.cl_at_alpha(foil, foil, 0.0, self.ALPHA_REF, self.reynolds)
            flapped = self.bank.cl_at_alpha(foil, foil, 0.0, self.ALPHA_REF, self.reynolds, flap=(hinge, d))
            thin = 2.0 * math.pi * thin_flap_tau(hinge) * math.radians(d)
            if math.isfinite(base) and math.isfinite(flapped) and abs(thin) > 1e-9:
                values.append((flapped - base) / thin)
        value = float(np.clip(np.mean(values), 0.2, 1.1)) if values else 1.0
        self._cache[key] = value
        return value

    def scale(self, deflections: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if not deflections:
            return deflections
        return {k: float(v) * self.factor(k, float(v)) for k, v in deflections.items()}


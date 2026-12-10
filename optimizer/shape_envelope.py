r"""Envelope de coerência de forma em relação ao perfil de partida.

Por que um desvio máximo escalar não basta
------------------------------------------

Limitar apenas o desvio máximo em relação à semente (``max_shape_deviation``)
controla *quanto* a geometria muda, mas não *onde* nem *de que maneira*. Duas
consequências indesejáveis:

1. **Perda de família.** Um perfil de asa voadora tem *reflex* — curvatura
   negativa junto ao bordo de fuga, que é o que lhe dá ``Cm`` próximo de zero.
   Um otimizador livre pode removê-lo em troca de mais sustentação, produzindo
   um perfil que só satisfaz a restrição de momento por acidente numérico e que
   deixa de ser aproveitável no projeto.

2. **Deriva concentrada.** O desvio máximo pode ficar dentro do limite enquanto
   toda a mudança se acumula numa única região — tipicamente o bordo de ataque,
   onde pequenas alterações têm efeito desproporcional e onde a fabricação é
   menos precisa.

O envelope
----------

A partir da semente registram-se descritores que caracterizam a **família** do
perfil, e não apenas a sua posição:

* distribuições de espessura e de curvatura em ``n`` estações da corda;
* RMS da linha de curvatura média (quanto o perfil é arqueado, no todo);
* espessura média junto ao bordo de ataque (primeiros 5 % da corda);
* presença de *reflex* — curvatura positiva no meio e negativa junto ao bordo
  de fuga.

Cada candidato é comparado contra todos eles, com tolerâncias independentes. A
violação mais severa determina a penalização, e o **reflex é tratado como
propriedade categórica**: se a semente tem, o candidato precisa ter.

A ideia vem do conceito de "DNA" do otimizador de referência analisado; aqui ela
foi generalizada para qualquer configuração (asa, empenagem, asa voadora), em
vez de ficar presa ao caso da asa voadora.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)

#: Estações de comparação ao longo da corda.
DEFAULT_STATIONS = 20

#: Faixas usadas na detecção de reflex.
REFLEX_MID = (0.20, 0.50)
REFLEX_TAIL = (0.75, 0.95)
#: Curvatura mínima, em frações da corda, para considerar reflex presente.
REFLEX_THRESHOLD = 1e-3


@dataclass
class ShapeToleranceConfig:
    """Tolerâncias do envelope de forma, em frações da corda.

    Attributes:
        camber_station: Desvio máximo da curvatura em qualquer estação.
        thickness_station: Desvio máximo da espessura em qualquer estação.
        camber_rms: Desvio máximo do RMS da linha de curvatura média.
        le_thickness: Desvio máximo da espessura junto ao bordo de ataque.
        enforce_reflex: Exige que o candidato preserve o reflex da semente.
        enabled: Liga ou desliga o envelope por completo.
    """

    camber_station: float = 0.028
    thickness_station: float = 0.028
    camber_rms: float = 0.022
    le_thickness: float = 0.032
    enforce_reflex: bool = True
    enabled: bool = True


@dataclass
class ShapeViolation:
    """Uma violação do envelope.

    Attributes:
        descriptor: Descritor violado.
        excess: Excesso além da tolerância, em frações da corda.
        detail: Descrição legível.
    """

    descriptor: str
    excess: float
    detail: str


@dataclass
class ShapeEnvelope:
    """Assinatura de forma da semente e tolerâncias associadas.

    Attributes:
        stations: Estações ``x/c`` de comparação.
        camber: Curvatura da semente por estação.
        thickness: Espessura da semente por estação.
        camber_rms: RMS da curvatura da semente.
        le_thickness: Espessura média da semente em ``x < 0.05``.
        has_reflex: ``True`` se a semente tem reflex.
        tolerances: Tolerâncias aplicadas.
        seed_name: Nome do perfil de partida.
    """

    stations: np.ndarray
    camber: np.ndarray
    thickness: np.ndarray
    camber_rms: float
    le_thickness: float
    has_reflex: bool
    tolerances: ShapeToleranceConfig = field(default_factory=ShapeToleranceConfig)
    seed_name: str = ""

    # ------------------------------------------------------------------ #
    @classmethod
    def from_airfoil(
        cls,
        airfoil: Airfoil,
        tolerances: Optional[ShapeToleranceConfig] = None,
        n_stations: int = DEFAULT_STATIONS,
    ) -> "ShapeEnvelope":
        """Constrói o envelope a partir do perfil de partida.

        Args:
            airfoil: Perfil semente, já normalizado.
            tolerances: Tolerâncias; usa as padrão se omitido.
            n_stations: Número de estações de comparação.

        Returns:
            :class:`ShapeEnvelope`.
        """
        stations = np.linspace(0.02, 0.98, n_stations)
        camber, thickness = _sample(airfoil, stations)

        envelope = cls(
            stations=stations,
            camber=camber,
            thickness=thickness,
            camber_rms=float(np.sqrt(np.mean(camber**2))),
            le_thickness=_leading_edge_thickness(airfoil),
            has_reflex=detect_reflex(airfoil),
            tolerances=tolerances or ShapeToleranceConfig(),
            seed_name=airfoil.name,
        )
        logger.info(
            "Envelope de forma de %s: camber RMS %.4f, espessura no BA %.4f, "
            "reflex %s.",
            airfoil.name, envelope.camber_rms, envelope.le_thickness,
            "presente" if envelope.has_reflex else "ausente",
        )
        return envelope

    # ------------------------------------------------------------------ #
    def check(self, candidate: Airfoil) -> List[ShapeViolation]:
        """Verifica um candidato contra o envelope.

        Args:
            candidate: Geometria candidata.

        Returns:
            Lista de violações; vazia se o candidato é coerente com a semente.
        """
        if not self.tolerances.enabled:
            return []

        violations: List[ShapeViolation] = []
        tol = self.tolerances
        camber, thickness = _sample(candidate, self.stations)

        camber_error = np.abs(camber - self.camber)
        worst = int(np.argmax(camber_error))
        if camber_error[worst] > tol.camber_station:
            violations.append(
                ShapeViolation(
                    "camber_station",
                    float(camber_error[worst] - tol.camber_station),
                    f"curvatura difere {camber_error[worst]:.4f}c da semente em "
                    f"x/c = {self.stations[worst]:.2f} (limite {tol.camber_station:.4f})",
                )
            )

        thickness_error = np.abs(thickness - self.thickness)
        worst = int(np.argmax(thickness_error))
        if thickness_error[worst] > tol.thickness_station:
            violations.append(
                ShapeViolation(
                    "thickness_station",
                    float(thickness_error[worst] - tol.thickness_station),
                    f"espessura difere {thickness_error[worst]:.4f}c da semente em "
                    f"x/c = {self.stations[worst]:.2f} (limite {tol.thickness_station:.4f})",
                )
            )

        rms = float(np.sqrt(np.mean(camber**2)))
        rms_error = abs(rms - self.camber_rms)
        if rms_error > tol.camber_rms:
            violations.append(
                ShapeViolation(
                    "camber_rms",
                    float(rms_error - tol.camber_rms),
                    f"arqueamento global difere {rms_error:.4f}c da semente "
                    f"(limite {tol.camber_rms:.4f})",
                )
            )

        le = _leading_edge_thickness(candidate)
        le_error = abs(le - self.le_thickness)
        if le_error > tol.le_thickness:
            violations.append(
                ShapeViolation(
                    "le_thickness",
                    float(le_error - tol.le_thickness),
                    f"espessura no bordo de ataque difere {le_error:.4f}c "
                    f"(limite {tol.le_thickness:.4f})",
                )
            )

        if tol.enforce_reflex and self.has_reflex and not detect_reflex(candidate):
            violations.append(
                ShapeViolation(
                    "reflex",
                    tol.camber_station,  # excesso nominal: trata como violação cheia
                    "reflex do bordo de fuga foi perdido — o perfil deixaria de "
                    "servir à configuração de partida",
                )
            )

        return violations

    def penalty(self, candidate: Airfoil) -> Tuple[float, List[str]]:
        """Penalização adimensional pelas violações do envelope.

        A penalização é quadrática no excesso relativo, na mesma forma usada
        pelas demais restrições, de modo que os multiplicadores da função
        objetivo continuem tendo significado uniforme.

        Args:
            candidate: Geometria candidata.

        Returns:
            Tupla ``(penalização, descrições das violações)``.
        """
        violations = self.check(candidate)
        if not violations:
            return 0.0, []

        scale = max(self.tolerances.camber_station, 1e-6)
        total = sum((v.excess / scale) ** 2 for v in violations)
        return float(total), [v.detail for v in violations]

    def describe(self) -> Dict[str, object]:
        """Resumo serializável do envelope (vai para o JSON de saída)."""
        return {
            "seed": self.seed_name,
            "n_stations": int(len(self.stations)),
            "camber_rms": self.camber_rms,
            "le_thickness": self.le_thickness,
            "has_reflex": self.has_reflex,
            "tolerances": {
                "camber_station": self.tolerances.camber_station,
                "thickness_station": self.tolerances.thickness_station,
                "camber_rms": self.tolerances.camber_rms,
                "le_thickness": self.tolerances.le_thickness,
                "enforce_reflex": self.tolerances.enforce_reflex,
            },
        }


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #


def _sample(airfoil: Airfoil, stations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Amostra curvatura e espessura nas estações indicadas."""
    xs, thickness, camber = airfoil.thickness_distribution(200)
    return (
        np.interp(stations, xs, camber),
        np.interp(stations, xs, thickness),
    )


def _leading_edge_thickness(airfoil: Airfoil, limit: float = 0.05) -> float:
    """Espessura média nos primeiros ``limit`` da corda."""
    xs, thickness, _ = airfoil.thickness_distribution(200)
    mask = xs <= limit
    if not np.any(mask):
        return float(thickness[0])
    return float(np.mean(thickness[mask]))


def detect_reflex(airfoil: Airfoil) -> bool:
    """Detecta *reflex*: curvatura positiva no meio e negativa junto ao bordo de fuga.

    É a assinatura geométrica dos perfis auto-estáveis, usados em asa voadora.
    Preservá-la é o que impede o otimizador de transformar um perfil de asa
    voadora num perfil convencional.

    Args:
        airfoil: Perfil a inspecionar.

    Returns:
        ``True`` se o reflex está presente.
    """
    xs, _, camber = airfoil.thickness_distribution(200)
    mid = camber[(xs >= REFLEX_MID[0]) & (xs <= REFLEX_MID[1])]
    tail = camber[(xs >= REFLEX_TAIL[0]) & (xs <= REFLEX_TAIL[1])]
    if mid.size == 0 or tail.size == 0:
        return False
    return bool(np.mean(mid) > REFLEX_THRESHOLD and np.mean(tail) < -REFLEX_THRESHOLD)

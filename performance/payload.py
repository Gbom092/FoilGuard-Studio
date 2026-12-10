r"""Carga útil máxima: a métrica que a competição realmente pontua.

O problema
----------

Dada a aeronave, a pista e a polar do perfil, qual a maior massa de carga que
ainda decola? A resposta é a raiz de um problema de viabilidade:

.. math::

    m^{*} = \max\;\{\,m \;:\; s_{TO}(m) \le L_{pista}
            \;\wedge\; RC(m) \ge RC_{\min}\,\}

Por que bisseção resolve
------------------------

As duas condições são **monotônicas** em :math:`m`: acrescentar carga só piora
a distância de decolagem e só reduz a razão de subida. Peso maior significa
velocidade de estol maior (rotação mais tarde), atrito maior e sustentação
necessária maior. Logo o conjunto viável é um intervalo :math:`[0, m^{*}]`, e a
bisseção converge para :math:`m^{*}` com garantia — sem risco de cair num
mínimo local, que é o que aconteceria com uma busca por otimização.

A convergência é logarítmica: 0,005 kg de precisão em 25 kg de faixa custa
cerca de 12 avaliações, e cada avaliação é uma integração de algumas centenas
de pontos. O custo total é desprezível perto de uma única chamada ao XFOIL —
motivo pelo qual o módulo pode varrer dezenas de perfis em segundos, desde que
as polares já existam.

O critério limitante
--------------------

Tão importante quanto o número é **qual das duas restrições travou**. Se a
pista limita, o caminho é aumentar o ``CLmax`` ou reduzir o arrasto de
rolagem. Se a subida limita, o problema é tração, e mexer no perfil vai render
pouco. O resultado carrega essa informação explicitamente.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.config import AircraftConfig, MissionConfig
from core.logging_setup import get_logger
from performance.aerodynamics import AircraftAerodynamics
from performance.propulsion import ThrustModel
from performance.providers import CeilingProvider, CoefficientProvider
from performance.takeoff import ClimbResult, climb_rate
from performance.trajectory import TrajectoryResult, simulate_takeoff

logger = get_logger(__name__)

#: Rótulos do critério que limitou a carga útil.
LIMIT_RUNWAY = "pista"
LIMIT_CLIMB = "subida"
LIMIT_SEARCH_BOUND = "limite da busca"
LIMIT_NONE = "inviável sem carga"


@dataclass
class PayloadResult:
    """Carga útil máxima e o estado da aeronave nesse ponto.

    Attributes:
        profile: Nome do perfil avaliado.
        payload_kg: Carga útil máxima [kg]. Zero quando o avião não decola nem
            vazio.
        total_mass_kg: Massa total no ponto ótimo.
        feasible: ``True`` se existe alguma carga viável (inclusive zero).
        limiting: Critério que travou a carga.
        takeoff: Trajetória de decolagem na carga máxima.
        climb: Resultado da subida na carga máxima.
        stall_speed_ms: Velocidade de estol na carga máxima.
        cl_max_wing: ``CLmax`` da asa usado no cálculo.
        density: Densidade do ar considerada.
        margin_m: Pista sobrando na carga máxima [m].
        sweep: Pares ``massa -> distância`` avaliados, para o gráfico.
        notes: Observações relevantes para o relatório.
    """

    profile: str
    payload_kg: float
    total_mass_kg: float
    feasible: bool
    limiting: str
    takeoff: Optional[TrajectoryResult] = None
    climb: Optional[ClimbResult] = None
    stall_speed_ms: float = float("nan")
    cl_max_wing: float = float("nan")
    density: float = float("nan")
    margin_m: float = float("nan")
    sweep: List[Dict[str, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_row(self) -> Dict[str, object]:
        """Linha de tabela para CSV/relatório."""
        return {
            "perfil": self.profile,
            "carga_util_kg": self.payload_kg,
            "massa_total_kg": self.total_mass_kg,
            "distancia_decolagem_m": (
                self.takeoff.distance_m if self.takeoff else float("nan")
            ),
            "rolagem_m": (
                self.takeoff.ground_roll_m if self.takeoff else float("nan")
            ),
            "margem_pista_m": self.margin_m,
            "V_estol_ms": self.stall_speed_ms,
            "V_rotacao_ms": (
                self.takeoff.rotation_speed_ms if self.takeoff else float("nan")
            ),
            "V_decolagem_ms": (
                self.takeoff.liftoff_speed_ms if self.takeoff else float("nan")
            ),
            "razao_subida_ms": (
                self.climb.climb_rate_ms if self.climb else float("nan")
            ),
            "CLmax_asa": self.cl_max_wing,
            "criterio_limitante": self.limiting,
            "viavel": self.feasible,
        }


def evaluate_mass(
    coefficients: CoefficientProvider,
    ceiling: CeilingProvider,
    aero_free: AircraftAerodynamics,
    thrust: ThrustModel,
    aircraft: AircraftConfig,
    mission: MissionConfig,
    total_mass_kg: float,
    density: float,
):
    """Avalia decolagem e subida para uma massa total dada.

    A decolagem é julgada pela **trajetória completa**: a massa só é aceita se
    a aeronave alcançar a altura do obstáculo dentro da pista. Com
    ``obstacle_height_m = 0`` o critério recai sobre a rotação, que é o
    comportamento antigo.

    Returns:
        Tupla ``(trajetória, subida, viável, limitante)``. ``limitante`` é
        vazio quando a massa é viável.
    """
    run = simulate_takeoff(
        coefficients, ceiling, lambda v: thrust.thrust(v),
        aircraft, mission, total_mass_kg, density,
    )
    climb = climb_rate(
        aero_free, thrust, aircraft, mission, total_mass_kg, density,
        stall_speed_ms=run.stall_speed_ms,
    )

    if not run.cleared:
        return run, climb, False, LIMIT_RUNWAY
    if climb.climb_rate_ms < mission.min_climb_rate_ms:
        return run, climb, False, LIMIT_CLIMB
    return run, climb, True, ""


def maximum_payload(
    coefficients: CoefficientProvider,
    ceiling: CeilingProvider,
    aero_free: AircraftAerodynamics,
    thrust: ThrustModel,
    aircraft: AircraftConfig,
    mission: MissionConfig,
    density: float,
    profile_name: str = "",
    sweep_points: int = 12,
) -> PayloadResult:
    """Busca a carga útil máxima por bisseção.

    Args:
        coefficients: Fonte de ``(CL, CD)`` por ângulo e altura.
        ceiling: Fonte de ``CLmax`` por altura.
        aero_free: Aerodinâmica sem efeito solo, usada na subida.
        thrust: Modelo de tração.
        aircraft: Configuração da aeronave.
        mission: Pista, atmosfera e critérios.
        density: Densidade do ar [kg/m³].
        profile_name: Nome do perfil, para rastreabilidade.
        sweep_points: Número de pontos da varredura carga × distância
            devolvida para o gráfico. Zero desativa.

    Returns:
        :class:`PayloadResult`.
    """
    empty = aircraft.empty_mass_kg
    name = profile_name or aero_free.profile

    # --- o avião decola vazio? ------------------------------------------- #
    run0, climb0, ok0, limit0 = evaluate_mass(
        coefficients, ceiling, aero_free, thrust, aircraft, mission, empty,
        density,
    )
    if not ok0:
        if limit0 == LIMIT_RUNWAY:
            reason = run0.reason or (
                f"distância de {run0.distance_m:.1f} m excede a pista de "
                f"{mission.usable_runway_m:.0f} m"
            )
        else:
            reason = (
                f"razão de subida de {climb0.climb_rate_ms:.2f} m/s abaixo do "
                f"mínimo de {mission.min_climb_rate_ms:.2f} m/s"
            )
        logger.warning("%s: não decola nem vazio — %s", name, reason)
        return PayloadResult(
            profile=name,
            payload_kg=0.0,
            total_mass_kg=empty,
            feasible=False,
            limiting=LIMIT_NONE,
            takeoff=run0,
            climb=climb0,
            stall_speed_ms=run0.stall_speed_ms,
            cl_max_wing=ceiling(aircraft.wing_height_m),
            density=density,
            margin_m=mission.usable_runway_m - run0.distance_m,
            notes=[f"Inviável mesmo sem carga: {reason}."],
        )

    # --- o limite da busca já é viável? ----------------------------------- #
    high = mission.max_payload_kg
    run_high, climb_high, ok_high, _ = evaluate_mass(
        coefficients, ceiling, aero_free, thrust, aircraft, mission,
        empty + high, density,
    )
    if ok_high:
        logger.warning(
            "%s: carga viável no teto da busca (%.1f kg); aumente "
            "mission.max_payload_kg para achar o valor real.", name, high,
        )
        return _build_result(
            name, high, empty, run_high, climb_high, LIMIT_SEARCH_BOUND,
            aero_free, mission, density,
            notes=[
                f"A carga máxima atingiu o teto da busca ({high:.1f} kg). "
                "O valor real é maior; aumente 'max_payload_kg'."
            ],
            sweep=_sweep(
                coefficients, ceiling, aero_free, thrust, aircraft, mission,
                density, high, sweep_points,
            ),
        )

    # --- bisseção ---------------------------------------------------------- #
    low = 0.0
    best_run, best_climb, best_limit = run0, climb0, LIMIT_RUNWAY
    iterations = 0
    while high - low > mission.payload_tolerance_kg:
        middle = 0.5 * (low + high)
        run, climb, ok, limit = evaluate_mass(
            coefficients, ceiling, aero_free, thrust, aircraft, mission,
            empty + middle, density,
        )
        iterations += 1
        if ok:
            low = middle
            best_run, best_climb = run, climb
        else:
            high = middle
            best_limit = limit
        if iterations > 200:  # trava de segurança; nunca deve ser atingida
            break

    logger.info(
        "%s: carga útil máxima de %.3f kg em %d iterações (limitado por %s).",
        name, low, iterations, best_limit,
    )

    return _build_result(
        name, low, empty, best_run, best_climb, best_limit,
        aero_free, mission, density,
        sweep=_sweep(
            coefficients, ceiling, aero_free, thrust, aircraft, mission,
            density, low, sweep_points,
        ),
    )


def _build_result(
    name: str,
    payload: float,
    empty: float,
    run: TrajectoryResult,
    climb: ClimbResult,
    limiting: str,
    aero: AircraftAerodynamics,
    mission: MissionConfig,
    density: float,
    notes: Optional[List[str]] = None,
    sweep: Optional[List[Dict[str, float]]] = None,
) -> PayloadResult:
    """Empacota o resultado da busca."""
    distance = run.distance_m if run and math.isfinite(run.distance_m) else math.nan
    return PayloadResult(
        profile=name,
        payload_kg=float(payload),
        total_mass_kg=float(empty + payload),
        feasible=True,
        limiting=limiting,
        takeoff=run,
        climb=climb,
        stall_speed_ms=run.stall_speed_ms if run else math.nan,
        cl_max_wing=aero.cl_max_wing,
        density=density,
        margin_m=float(mission.usable_runway_m - distance),
        sweep=sweep or [],
        notes=notes or [],
    )


def _sweep(
    coefficients: CoefficientProvider,
    ceiling: CeilingProvider,
    aero_free: AircraftAerodynamics,
    thrust: ThrustModel,
    aircraft: AircraftConfig,
    mission: MissionConfig,
    density: float,
    payload_max: float,
    points: int,
) -> List[Dict[str, float]]:
    """Varredura carga × distância, para o gráfico do relatório.

    A curva vai um pouco além da carga máxima, de propósito: o valor de projeto
    é mais fácil de julgar quando se vê **com que inclinação** a distância
    cresce logo depois dele. Uma curva quase vertical significa que 100 g a
    mais custam a decolagem; uma curva suave significa margem real.
    """
    if points <= 1:
        return []

    rows: List[Dict[str, float]] = []
    # Nome distinto do parâmetro ``ceiling``: aqui é o teto da varredura de
    # carga, não a fonte de CLmax.
    top_payload = max(payload_max * 1.25, payload_max + 0.5)
    step = top_payload / (points - 1)

    for i in range(points):
        payload = i * step
        run, climb, ok, _ = evaluate_mass(
            coefficients, ceiling, aero_free, thrust, aircraft, mission,
            aircraft.empty_mass_kg + payload, density,
        )
        rows.append(
            {
                "carga_kg": float(payload),
                "distancia_m": float(run.distance_m),
                "altura_no_fim_m": float(run.height_at_runway_end_m),
                "razao_subida_ms": float(climb.climb_rate_ms),
                "viavel": bool(ok),
            }
        )
    return rows

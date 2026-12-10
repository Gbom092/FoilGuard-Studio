r"""Otimização automática da configuração da aeronave.

O que se otimiza
----------------

Não o perfil — isso é o módulo 2 — e sim **como a asa é montada**: a torção de
cada seção, as cordas, a envergadura e a incidência do profundor. São as
variáveis que governam a distribuição de sustentação ao longo da envergadura, e
com ela três coisas ao mesmo tempo:

* o **arrasto induzido**, mínimo quando a distribuição é elíptica;
* **onde o estol começa**, que depende de qual faixa alcança primeiro o próprio
  :math:`c_{l\max}`;
* a **trimagem**, que consome sustentação da asa para equilibrar a aeronave.

Essas três coisas puxam em direções diferentes. A distribuição elíptica, que é
ótima em arrasto, tende a carregar a ponta e deixar o estol começar lá — o pior
lugar. Aumentar o washout resolve o estol e piora o induzido. Não existe escolha
obviamente certa, e é justamente por isso que vale otimizar em vez de arbitrar.

A função objetivo
-----------------

Por padrão, a **carga útil máxima** — a mesma grandeza do módulo 4, agora com a
aerodinâmica real da aeronave. É o objetivo que reúne tudo: uma configuração
com estol precoce perde ``CLmax`` e decola mais longe; uma com muito arrasto
induzido acelera menos e sobe pior. Ambas aparecem em quilogramas.

Restrições
----------

Tratadas por penalidade exterior quadrática, e não descartando o candidato:
uma configuração ligeiramente inviável ainda informa a direção da busca, o que
descartá-la não faria.

* envergadura e área máximas, que costumam vir do regulamento;
* margem estática dentro de uma faixa utilizável;
* **início do estol na metade interna da semienvergadura**, para preservar o
  aileron.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import differential_evolution

from aircraft.analysis import AircraftAnalyzer, AircraftPolar
from aircraft.geometry import SURFACE_HTAIL, SURFACE_WING, Aircraft
from aircraft.ground_set import build_ground_set
from aircraft.performance_link import Polar3DAerodynamics, sync_performance_config
from aircraft.strip import SectionPolarBank
from core.config import (
    Analysis3DConfig,
    ConfigurationOptimizerConfig,
    MissionConfig,
    PerformanceConfig,
)
from core.logging_setup import get_logger
from performance.aerodynamics import AerodynamicsError
from performance.atmosphere import isa_conditions
from performance.payload import maximum_payload
from performance.propulsion import ThrustModel
from performance.providers import from_ground_set, from_section_polar

logger = get_logger(__name__)

#: Valor atribuído a uma configuração que não pôde ser avaliada.
FAILURE_SCORE = 1e6


@dataclass
class DesignVariable:
    """Uma variável de projeto da configuração.

    Attributes:
        name: Rótulo legível.
        kind: ``twist``, ``chord``, ``span`` ou ``elevator``.
        surface: Índice da superfície afetada.
        section: Índice da seção afetada (ignorado em ``span``/``elevator``).
        low: Limite inferior.
        high: Limite superior.
        initial: Valor da aeronave de partida.
    """

    name: str
    kind: str
    surface: int
    section: int
    low: float
    high: float
    initial: float


@dataclass
class OptimizationOutcome:
    """Resultado da otimização de configuração.

    Attributes:
        aircraft: Melhor configuração encontrada.
        polar: Polar dessa configuração, recalculada com a malha fina.
        payload_kg: Carga útil da melhor configuração.
        baseline_payload_kg: Carga útil da configuração de partida.
        variables: Variáveis de projeto usadas.
        best_vector: Valores ótimos, na ordem de ``variables``.
        history: Evolução do melhor valor ao longo da busca.
        evaluations: Número de configurações avaliadas.
        elapsed: Tempo de busca [s].
        messages: Observações relevantes.
        violations: Restrições ainda violadas pela configuração final.
    """

    aircraft: Optional[Aircraft] = None
    polar: Optional[AircraftPolar] = None
    payload_kg: float = float("nan")
    baseline_payload_kg: float = float("nan")
    variables: List[DesignVariable] = field(default_factory=list)
    best_vector: List[float] = field(default_factory=list)
    history: List[float] = field(default_factory=list)
    evaluations: int = 0
    elapsed: float = 0.0
    messages: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)

    def comparison_rows(self) -> List[Dict[str, object]]:
        """Tabela antes × depois das variáveis de projeto."""
        rows: List[Dict[str, object]] = []
        for variable, value in zip(self.variables, self.best_vector):
            rows.append(
                {
                    "variavel": variable.name,
                    "tipo": variable.kind,
                    "inicial": round(variable.initial, 4),
                    "otimizado": round(value, 4),
                    "variacao": round(value - variable.initial, 4),
                }
            )
        return rows


# --------------------------------------------------------------------------- #
# Variáveis de projeto
# --------------------------------------------------------------------------- #


def build_variables(
    aircraft: Aircraft, config: ConfigurationOptimizerConfig
) -> List[DesignVariable]:
    """Monta a lista de variáveis de projeto ativas.

    A torção da seção de raiz é deliberadamente deixada de fora: ela e a
    incidência da asa fazem exatamente a mesma coisa, e otimizar as duas
    juntas cria uma direção plana na função objetivo — a busca gasta orçamento
    andando por ela sem melhorar nada.
    """
    variables: List[DesignVariable] = []

    for index, surface in enumerate(aircraft.surfaces):
        if surface.kind == SURFACE_WING:
            for position, section in enumerate(surface.sections):
                if config.optimize_twist and position > 0:
                    variables.append(
                        DesignVariable(
                            name=f"torção y={section.y:.2f} m",
                            kind="twist", surface=index, section=position,
                            low=float(config.twist_range[0]),
                            high=float(config.twist_range[1]),
                            initial=float(section.twist),
                        )
                    )
                if config.optimize_chord:
                    variables.append(
                        DesignVariable(
                            name=f"corda y={section.y:.2f} m",
                            kind="chord", surface=index, section=position,
                            low=float(section.chord * config.chord_scale_range[0]),
                            high=float(section.chord * config.chord_scale_range[1]),
                            initial=float(section.chord),
                        )
                    )
            if config.optimize_span:
                variables.append(
                    DesignVariable(
                        name="escala da envergadura", kind="span",
                        surface=index, section=-1,
                        low=float(config.span_scale_range[0]),
                        high=float(config.span_scale_range[1]),
                        initial=1.0,
                    )
                )
        elif surface.kind == SURFACE_HTAIL and config.optimize_elevator:
            variables.append(
                DesignVariable(
                    name="incidência do profundor", kind="elevator",
                    surface=index, section=-1,
                    low=-8.0, high=4.0,
                    initial=float(surface.incidence),
                )
            )

    return variables


def apply_variables(
    aircraft: Aircraft, variables: Sequence[DesignVariable], values: Sequence[float]
) -> Aircraft:
    """Devolve uma cópia da aeronave com as variáveis aplicadas."""
    candidate = copy.deepcopy(aircraft)

    for variable, value in zip(variables, values):
        surface = candidate.surfaces[variable.surface]
        if variable.kind == "twist":
            surface.sections[variable.section].twist = float(value)
        elif variable.kind == "chord":
            surface.sections[variable.section].chord = float(max(1e-3, value))
        elif variable.kind == "elevator":
            surface.incidence = float(value)
        elif variable.kind == "span":
            scale = float(max(1e-3, value))
            for section in surface.sections:
                section.y *= scale
                section.offset *= scale

    return candidate


# --------------------------------------------------------------------------- #
# Otimizador
# --------------------------------------------------------------------------- #


class ConfigurationOptimizer:
    """Busca a configuração de maior carga útil (ou eficiência).

    Args:
        aircraft: Aeronave de partida.
        bank: Polares viscosas das seções — reaproveitadas em toda a busca,
            porque os perfis não mudam, só a geometria que os distribui.
        performance: Bloco de desempenho (aeronave, propulsão, missão).
        thrust: Modelo de tração já construído.
        config: Parâmetros da otimização.
        progress: Callback ``(avaliação, total, rótulo, detalhe)``.
        cancelled: Função que indica cancelamento pelo usuário.
    """

    def __init__(
        self,
        aircraft: Aircraft,
        bank: Optional[SectionPolarBank],
        performance: PerformanceConfig,
        thrust: ThrustModel,
        config: ConfigurationOptimizerConfig,
        progress: Optional[Callable[[int, int, str, str], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.aircraft = aircraft
        self.bank = bank
        self.performance = performance
        self.thrust = thrust
        self.config = config
        self.progress = progress
        self.cancelled = cancelled or (lambda: False)

        self.variables = build_variables(aircraft, config)
        self._evaluations = 0
        self._history: List[float] = []
        self._best = FAILURE_SCORE
        self._best_merit = float("nan")
        self._best_penalty = float("nan")
        self._search_settings = self._coarse_settings()

        _, _, self.density = isa_conditions(
            performance.mission.altitude_m, performance.mission.temperature_offset_c
        )

    # ------------------------------------------------------------------ #
    def _coarse_settings(self) -> Analysis3DConfig:
        """Configuração de análise usada durante a busca.

        Passo angular maior: cada avaliação resolve a aeronave inteira em toda
        a faixa de ângulos, e o custo da busca é dominado por isso. O vencedor
        é reavaliado depois com a malha e o passo originais.
        """
        settings = copy.deepcopy(self.performance.analysis3d)
        settings.alpha_step = float(self.config.alpha_step)
        return settings

    # ------------------------------------------------------------------ #
    def evaluate(self, aircraft: Aircraft, settings: Optional[Analysis3DConfig] = None):
        """Resolve uma configuração e devolve ``(polar, carga útil, penalidade)``.

        Quando o efeito solo está ligado, cada candidato é resolvido **duas
        vezes**: em ar livre e com o plano de solo. Dobra o custo da busca, e é
        deliberado — otimizar contra uma aproximação e reportar o resultado com
        o método exato permitiria que a ordem entre duas configurações se
        invertesse entre a busca e o relatório.
        """
        used = settings or self._search_settings
        parasite = (
            aircraft.fuselage.parasite_cd(aircraft.reference_area)
            if aircraft.fuselage is not None else 0.0
        )
        analyzer = AircraftAnalyzer(
            aircraft, self.bank, used, parasite_cd=parasite,
            trim_control=used.trim_control, cancelled=self.cancelled,
        )
        polar = analyzer.run()

        ground_set = None
        if self.performance.aircraft.ground_effect:
            ground_set = build_ground_set(
                aircraft, self.bank, used,
                self.performance.aircraft.wing_height_m,
                parasite_cd=parasite, free_air_polar=polar,
                cancelled=self.cancelled,
            )

        penalty = self._penalty(aircraft, polar)
        payload = float("nan")

        if math.isfinite(polar.cl_max) and polar.cl_max > 0:
            try:
                payload = self._payload(aircraft, polar, ground_set)
            except (AerodynamicsError, ValueError) as error:
                logger.debug("configuração descartada: %s", error)

        return polar, payload, penalty

    # ------------------------------------------------------------------ #
    def _payload(
        self,
        aircraft: Aircraft,
        polar: AircraftPolar,
        ground_set=None,
    ) -> float:
        """Carga útil de uma configuração."""
        settings = copy.deepcopy(self.performance.aircraft)
        sync_performance_config(settings, aircraft, polar)

        free = Polar3DAerodynamics.from_aircraft_polar(polar, aircraft)
        if ground_set is not None:
            coefficients, ceiling = from_ground_set(ground_set)
        else:
            coefficients, ceiling = from_section_polar(free, settings)

        result = maximum_payload(
            coefficients, ceiling, free, self.thrust, settings,
            self.performance.mission, self.density,
            profile_name=aircraft.name, sweep_points=0,
        )
        return float(result.payload_kg)

    # ------------------------------------------------------------------ #
    def _penalty(self, aircraft: Aircraft, polar: AircraftPolar) -> float:
        r"""Penalidade exterior quadrática das restrições violadas.

        Cada violação entra como :math:`(g/g_{ref})^2`, normalizada pela
        própria escala, de modo que restrições de grandezas diferentes —
        metros, coeficientes adimensionais, posições relativas — pesem de
        forma comparável.
        """
        config = self.config
        penalty = 0.0

        if config.max_span_m > 0:
            excess = aircraft.reference_span - config.max_span_m
            if excess > 0:
                penalty += (excess / config.max_span_m) ** 2

        if config.max_area_m2 > 0:
            excess = aircraft.reference_area - config.max_area_m2
            if excess > 0:
                penalty += (excess / config.max_area_m2) ** 2

        margin = polar.static_margin
        if math.isfinite(margin):
            if margin < config.min_static_margin:
                penalty += ((config.min_static_margin - margin) / 0.05) ** 2
            elif margin > config.max_static_margin:
                penalty += ((margin - config.max_static_margin) / 0.05) ** 2
        else:
            penalty += 1.0

        position = polar.stall_relative
        if math.isfinite(position):
            if position > config.max_stall_position:
                penalty += ((position - config.max_stall_position) / 0.10) ** 2
        else:
            # Estol não encontrado: a configuração não pode ser julgada.
            penalty += 4.0

        return float(penalty)

    def violated_constraints(
        self, aircraft: Aircraft, polar: AircraftPolar
    ) -> List[str]:
        """Restrições violadas por uma configuração, em texto.

        Serve para o relatório e para o log: uma penalidade alta sem dizer
        **qual** limite foi estourado deixa o usuário sem ação possível.
        """
        config = self.config
        problems: List[str] = []

        if config.max_span_m > 0 and aircraft.reference_span > config.max_span_m:
            problems.append(
                f"envergadura de {aircraft.reference_span:.3f} m acima do "
                f"limite de {config.max_span_m:.3f} m"
            )
        if config.max_area_m2 > 0 and aircraft.reference_area > config.max_area_m2:
            problems.append(
                f"área de {aircraft.reference_area:.4f} m² acima do limite de "
                f"{config.max_area_m2:.4f} m²"
            )

        margin = polar.static_margin
        if not math.isfinite(margin):
            problems.append("margem estática não determinada")
        elif margin < config.min_static_margin:
            problems.append(
                f"margem estática de {margin:.3f} abaixo do mínimo de "
                f"{config.min_static_margin:.3f}"
            )
        elif margin > config.max_static_margin:
            problems.append(
                f"margem estática de {margin:.3f} acima do máximo de "
                f"{config.max_static_margin:.3f}"
            )

        position = polar.stall_relative
        if not math.isfinite(position):
            problems.append(
                "estol não encontrado na varredura de alpha, então a posição "
                "de início não pôde ser verificada"
            )
        elif position > config.max_stall_position:
            problems.append(
                f"estol começa a {position:.0%} da semienvergadura, além do "
                f"limite de {config.max_stall_position:.0%}"
            )

        return problems

    # ------------------------------------------------------------------ #
    def _objective(self, vector: np.ndarray) -> float:
        """Função objetivo minimizada pela evolução diferencial."""
        if self.cancelled():
            return FAILURE_SCORE

        candidate = apply_variables(self.aircraft, self.variables, vector)
        try:
            candidate.validate()
        except Exception:  # noqa: BLE001 - geometria inválida é só um candidato ruim
            return FAILURE_SCORE

        try:
            polar, payload, penalty = self.evaluate(candidate)
        except Exception as error:  # noqa: BLE001
            logger.debug("avaliação falhou: %s", error)
            return FAILURE_SCORE

        if self.config.objective == "efficiency":
            best = polar.best_efficiency()
            merit = best.efficiency if best else float("nan")
        else:
            merit = payload

        if not math.isfinite(merit):
            score = FAILURE_SCORE
        else:
            score = -merit + 10.0 * penalty

        self._evaluations += 1
        if score < self._best:
            self._best = score
            self._best_merit = float(merit)
            self._best_penalty = float(penalty)
        self._history.append(-self._best)

        if self.progress is not None and self._evaluations % 5 == 0:
            self.progress(
                self._evaluations, self._budget(), "otimizando configuração",
                self._progress_text(),
            )
        return float(score)

    def _progress_text(self) -> str:
        """Descrição legível do melhor candidato até o momento.

        Mostrar apenas o valor da função objetivo seria críptico: ela é
        ``mérito − 10 × penalidade``, e um número negativo diz que a melhor
        configuração encontrada até ali ainda viola alguma restrição — o que é
        uma informação útil, mas ilegível se vier como um número solto.
        """
        unit = "kg" if self.config.objective == "payload" else "CL/CD"
        if not math.isfinite(self._best_merit):
            return "ainda sem candidato viável"

        text = f"melhor: {self._best_merit:.3f} {unit}"
        if self._best_penalty > 1e-6:
            text += f" (viola restrições, penalidade {self._best_penalty:.2f})"
        return text

    def _budget(self) -> int:
        """Estimativa do número total de avaliações."""
        return int(
            self.config.max_iterations
            * self.config.population
            * max(1, len(self.variables))
        )

    # ------------------------------------------------------------------ #
    def run(self) -> OptimizationOutcome:
        """Executa a busca e devolve a melhor configuração.

        Returns:
            :class:`OptimizationOutcome` com a aeronave otimizada e a
            comparação com o ponto de partida.
        """
        outcome = OptimizationOutcome(variables=list(self.variables))

        if not self.variables:
            outcome.messages.append(
                "Nenhuma variável de projeto ativa: verifique o bloco de "
                "otimização de configuração."
            )
            outcome.aircraft = copy.deepcopy(self.aircraft)
            return outcome

        base_polar, base_payload, base_penalty = self.evaluate(self.aircraft)
        outcome.baseline_payload_kg = base_payload

        bounds = [(v.low, v.high) for v in self.variables]
        initial = np.array(
            [float(np.clip(v.initial, v.low, v.high)) for v in self.variables]
        )

        started = time.time()
        result = differential_evolution(
            self._objective,
            bounds=bounds,
            maxiter=self.config.max_iterations,
            popsize=self.config.population,
            seed=self.config.seed,
            polish=False,
            init="sobol",
            tol=0.01,
            mutation=(0.4, 1.0),
            recombination=0.85,
        )
        outcome.elapsed = time.time() - started
        outcome.evaluations = self._evaluations
        outcome.history = list(self._history)

        # O ponto de partida disputa em pé de igualdade: se a busca não o
        # superou, é ele que sai como resultado — nunca se entrega uma
        # configuração pior do que a que o usuário já tinha.
        best_vector = np.asarray(result.x, dtype=float)
        best_score = float(result.fun)
        baseline_score = (
            -base_payload + 10.0 * base_penalty
            if math.isfinite(base_payload) else FAILURE_SCORE
        )
        if baseline_score <= best_score:
            best_vector = initial
            outcome.messages.append(
                "A busca não superou a configuração de partida; ela foi mantida."
            )

        best_aircraft = apply_variables(self.aircraft, self.variables, best_vector)
        best_aircraft.name = f"{self.aircraft.name}_otimizada"

        # Reavaliação final com o passo angular completo.
        polar, payload, penalty = self.evaluate(
            best_aircraft, self.performance.analysis3d
        )
        outcome.aircraft = best_aircraft
        outcome.polar = polar
        outcome.payload_kg = payload
        outcome.best_vector = [float(v) for v in best_vector]

        if penalty > 1e-6:
            problems = self.violated_constraints(best_aircraft, polar)
            detail = "; ".join(problems) if problems else "verifique os limites"
            outcome.messages.append(
                f"A configuração final ainda viola restrições: {detail}."
            )
            outcome.violations = problems
        if math.isfinite(base_payload) and math.isfinite(payload):
            gain = payload - base_payload
            outcome.messages.append(
                f"Carga útil: {base_payload:.3f} kg → {payload:.3f} kg "
                f"({gain:+.3f} kg)."
            )

        logger.info(
            "Otimização de configuração: %d avaliações em %.1f s.",
            outcome.evaluations, outcome.elapsed,
        )
        return outcome

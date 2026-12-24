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
  aileron;
* **rotação na decolagem**: com a carga que o candidato leva, o profundor todo
  a cabrar tem de levantar o nariz em V_R (:mod:`aircraft.rotation`). Sem
  isso a busca pode escolher uma aeronave que não sai do chão.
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
from aircraft.geometry import SURFACE_HTAIL, SURFACE_VTAIL, SURFACE_WING, Aircraft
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
        kind: ``twist``, ``chord``, ``span``, ``elevator``, ``washout``,
            ``sweep``, ``cg`` ou ``elevon``.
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
    #: Todas as avaliações: variáveis, carga útil, margem, envergadura, ...
    archive: List[Dict[str, float]] = field(default_factory=list)
    #: Índices de ``archive`` na frente de Pareto (não dominados).
    pareto: List[int] = field(default_factory=list)
    objective: str = "payload"
    merit: float = float("nan")
    baseline_merit: float = float("nan")
    #: θ̈ em V_R com o profundor no curso [°/s²] da configuração final.
    rotation_accel: float = float("nan")

    def pareto_rows(self) -> List[Dict[str, object]]:
        """Pontos da frente de Pareto, em carga útil decrescente."""
        rows = [self.archive[i] for i in self.pareto]
        rows = sorted(rows, key=lambda r: -float(r.get("carga", 0.0)))
        return [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]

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
            if surface is aircraft.wing:
                variables += _whole_wing_variables(aircraft, index, config)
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


def _whole_wing_variables(aircraft: Aircraft, index: int, config) -> List[DesignVariable]:
    """Torção linear, enflechamento, CG e início do comando de rolamento."""
    wing, out = aircraft.surfaces[index], []

    def add(name, kind, low, high, initial=0.0, section=-1):
        out.append(DesignVariable(name, kind, index, section, float(low), float(high), float(initial)))

    if getattr(config, "optimize_washout", False) and not config.optimize_twist:
        add("torção a mais na ponta [°]", "washout", *config.washout_range)
    if getattr(config, "optimize_sweep", False):
        add("enflechamento a mais [°]", "sweep", -config.sweep_change_deg, config.sweep_change_deg)
    if getattr(config, "optimize_cg", False):
        add("posição do CG em x [m]", "cg", aircraft.cg_x - config.cg_shift_m, aircraft.cg_x + config.cg_shift_m,
            aircraft.cg_x)
    if getattr(config, "optimize_elevon", False):
        moving = [c for c in wing.controls if c.antisymmetric]
        if moving:
            c = max(moving, key=lambda k: k.y_end - k.y_start)
            tip = wing.sections[-1].y
            low, high = (f * tip for f in config.elevon_start_range)
            high = min(high, c.y_end - 0.10 * tip)
            if high > low:
                add("elevon ou aileron começa em y [m]", "elevon", low, high, c.y_start)
    return out


def _move_tip_fins(aircraft: Aircraft, index: int, before: Tuple[float, float]) -> None:
    """Endplates e winglets acompanham a ponta da asa que mudou de lugar."""
    wing = aircraft.surfaces[index]
    tip = wing.sections[-1]
    for s in aircraft.surfaces:
        x, y, z = s.position
        if s.kind == SURFACE_VTAIL and abs(abs(y) - wing.position[1] - before[0]) < 0.03 * max(before[0], 1e-9):
            s.position = (x + tip.offset - before[1], math.copysign(abs(y) + tip.y - before[0], y), z)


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
            before = (surface.sections[-1].y, surface.sections[-1].offset)
            for section in surface.sections:
                section.y *= scale
                section.offset *= scale
            for item in surface.controls:
                item.y_start, item.y_end = item.y_start * scale, item.y_end * scale
            _move_tip_fins(candidate, variable.surface, before)
        elif variable.kind == "washout":
            y0, y1 = surface.sections[0].y, surface.sections[-1].y
            for section in surface.sections:
                section.twist += float(value) * (section.y - y0) / max(y1 - y0, 1e-9)
        elif variable.kind == "sweep":
            before = (surface.sections[-1].y, surface.sections[-1].offset)
            y0, k = surface.sections[0].y, math.tan(math.radians(float(value)))
            for section in surface.sections:
                section.offset += k * (section.y - y0)
            _move_tip_fins(candidate, variable.surface, before)
        elif variable.kind == "cg":
            candidate.cg_x = float(value)
        elif variable.kind == "elevon":
            moving = [c for c in surface.controls if c.antisymmetric]
            old = max(moving, key=lambda k: k.y_end - k.y_start).y_start
            # O elevon são dois comandos no mesmo trecho: mudam juntos.
            for item in surface.controls:
                if abs(item.y_start - old) < 1e-6:
                    item.y_start = float(value)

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
        workers: int = 1,
        mass_budget=None,
        spar_kg_per_m: float = 0.0,
    ) -> None:
        from core.config import MassBudgetConfig

        self.mass_budget = mass_budget or MassBudgetConfig()
        self.spar_kg_per_m = float(spar_kg_per_m)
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
        self._feasible: List[Tuple[float, np.ndarray]] = []
        self.archive: List[Dict[str, float]] = []
        self._best = FAILURE_SCORE
        self._best_merit = float("nan")
        self._best_penalty = float("nan")
        self._search_settings = self._coarse_settings()
        # Avaliação em lote: processos em paralelo e pré-triagem por substituto.
        self.workers = max(1, int(workers or 1))
        self.use_surrogate = bool(getattr(config, "surrogate", True))
        self._pool = None
        self._sx: List[np.ndarray] = []
        self._sy: List[float] = []
        self.screened = 0
        self.fast = bool(getattr(config, "fast_search", False))
        self._screen_rng = np.random.default_rng(int(getattr(config, "seed", 0)) + 1)

        _, _, self.density = isa_conditions(
            performance.mission.altitude_m, performance.mission.temperature_offset_c
        )

        from aircraft.rotation import case_from_config, elevator

        #: Condição de rotação, ou ``None`` (desligada ou sem profundor).
        self.rotation = None
        self._rotation_note = ""
        if getattr(config, "check_rotation", True):
            if elevator(aircraft) is None:
                self._rotation_note = ("A rotação na decolagem não foi verificada: a aeronave não tem profundor "
                                       "declarado na Geometria.")
            else:
                self.rotation = case_from_config(aircraft, performance, thrust, self.density)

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
    def evaluate(self, aircraft: Aircraft, settings: Optional[Analysis3DConfig] = None, fast: bool = False):
        """Resolve uma configuração e devolve ``(polar, carga útil, penalidade)``.

        Quando o efeito solo está ligado, cada candidato é resolvido **duas
        vezes**: em ar livre e com o plano de solo. Dobra o custo da busca, e é
        deliberado — otimizar contra uma aproximação e reportar o resultado com
        o método exato permitiria que a ordem entre duas configurações se
        invertesse entre a busca e o relatório.
        """
        used = settings or self._search_settings
        if fast:
            from aircraft.stall_fix import draft

            aircraft = draft(aircraft)
        from aircraft.drag_buildup import parasite_for_analysis

        parasite = parasite_for_analysis(aircraft, self.performance)
        analyzer = AircraftAnalyzer(
            aircraft, self.bank, used, parasite_cd=parasite,
            trim_control=self._trim_name(used), cancelled=self.cancelled,
        )
        polar = analyzer.run()

        ground_set = None
        if self.performance.aircraft.ground_effect and not fast:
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

        if self.rotation is not None:
            accel = self.rotation_of(aircraft, polar, payload)
            if math.isfinite(accel) and accel < self.rotation.required:
                penalty += ((self.rotation.required - accel) / 40.0) ** 2
        if getattr(self.config, "require_roll", False):
            t30, goal = self.roll_time_of(aircraft, polar, payload), self.performance.flight.roll_time_30_s
            if t30 > goal:
                penalty += min(((t30 - goal) / goal) / 0.2, 10.0) ** 2
        return polar, payload, penalty

    def roll_time_of(self, aircraft: Aircraft, polar: AircraftPolar, payload: float) -> float:
        """Tempo para 30° [s] com a carga útil do próprio candidato."""
        from aircraft.control_sizing import aircraft_roll_time

        extra = max(float(payload), 0.0) if math.isfinite(payload) else 0.0
        try:
            return aircraft_roll_time(aircraft, polar, aircraft.empty_mass_kg + extra, self.performance.flight,
                                      self.density)
        except Exception as error:  # noqa: BLE001
            logger.debug("rolamento não calculado: %s", error)
            return math.inf

    def candidate(self, vector) -> Aircraft:
        """Aeronave do vetor, com a massa que a geometria dela pede.

        O CG só acompanha a massa quando não é variável da busca."""
        plane = apply_variables(self.aircraft, self.variables, vector)
        if not getattr(self.config, "update_mass", False):
            return plane
        from structure.mass_change import with_mass

        return with_mass(self.aircraft, plane, self.mass_budget, not any(v.kind == "cg" for v in self.variables),
                         self.spar_kg_per_m)[0]

    def _trim_name(self, settings: Analysis3DConfig) -> str:
        """Comando de trimagem: exigir equilíbrio liga o automático."""
        return settings.trim_control or ("auto" if getattr(self.config, "require_trim", False) else "")

    @staticmethod
    def untrimmed(polar: AircraftPolar) -> float:
        """Fração da faixa de voo (CL de 0,2 até o estol) em que o comando não equilibra."""
        flying = [p for p in polar.usable() if p.cl > 0.2]
        return sum(1 for p in flying if p.trim_clamped) / len(flying) if flying else 1.0

    def rotation_of(self, aircraft: Aircraft, polar: AircraftPolar, payload: float) -> float:
        """θ̈ [°/s²] em V_R com a carga útil do próprio candidato."""
        from aircraft.rotation import rotation_acceleration

        if self.rotation is None:
            return math.nan
        extra = float(payload) if math.isfinite(payload) else 0.0
        try:
            return rotation_acceleration(aircraft, polar, aircraft.empty_mass_kg + max(extra, 0.0), self.rotation)
        except Exception as error:  # noqa: BLE001 - malha que não resolve com o solo
            logger.debug("rotação não calculada: %s", error)
            return math.nan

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

        if getattr(config, "require_trim", False):
            penalty += 4.0 * self.untrimmed(polar)

        return float(penalty)

    def violated_constraints(
        self, aircraft: Aircraft, polar: AircraftPolar, payload: float = math.nan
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

        if getattr(config, "require_trim", False) and self.untrimmed(polar) > 0:
            problems.append(f"o comando não equilibra a aeronave em {100 * self.untrimmed(polar):.0f} % da faixa de voo "
                            "até o estol")

        if getattr(config, "require_roll", False):
            t30, goal = self.roll_time_of(aircraft, polar, payload), self.performance.flight.roll_time_30_s
            if t30 > goal:
                problems.append("sem aileron ou elevon que role a aeronave" if not math.isfinite(t30) else
                                f"rola devagar: {t30:.2f} s para 30° na aproximação, contra o máximo de {goal:.1f} s")

        accel = self.rotation_of(aircraft, polar, payload)
        if math.isfinite(accel) and accel < self.rotation.required:
            problems.append(
                f"não roda na decolagem: {accel:.0f}°/s² em V_R com o profundor no curso, contra o mínimo de "
                f"{self.rotation.required:.0f}°/s². Aumente o profundor, recue o CG ou aproxime o trem dele"
            )

        return problems

    # ------------------------------------------------------------------ #
    def evaluate_vector(self, vector: np.ndarray) -> Dict[str, object]:
        """Avalia um vetor de projeto (roda também dentro dos processos filhos).

        Devolve ``score`` (minimizado), ``merit``, ``penalty`` e ``row`` (as
        grandezas do arquivo de Pareto); ``counted`` é falso quando a geometria
        nem chegou a ser resolvida.
        """
        vector = np.asarray(vector, float)
        try:
            candidate = self.candidate(vector)
            candidate.validate()
        except Exception:  # noqa: BLE001 - geometria inválida é só um candidato ruim
            return {"score": FAILURE_SCORE, "counted": False}
        try:
            polar, payload, penalty = self.evaluate(candidate, fast=self.fast)
        except Exception as error:  # noqa: BLE001
            logger.debug("avaliação falhou: %s", error)
            return {"score": FAILURE_SCORE, "counted": False}
        merit = self.merit(candidate, polar, payload)
        row = None
        if self.config.pareto or getattr(self.config, "algorithm", "de") == "nsga2":
            row = {v.name: float(x) for v, x in zip(self.variables, vector)}
            row.update(score_variables(candidate, polar, payload, self.density))
            row.update(merito=float(merit), penalidade=float(penalty))
        score = FAILURE_SCORE if not math.isfinite(merit) else -merit + 10.0 * penalty
        return {"score": float(score), "merit": float(merit), "penalty": float(penalty), "row": row,
                "counted": True}

    def _account(self, vector: np.ndarray, out: Dict[str, object]) -> float:
        """Registra uma avaliação feita (aqui ou num processo filho)."""
        score = float(out.get("score", FAILURE_SCORE))
        if not out.get("counted"):
            return score
        if out.get("row") is not None:
            self.archive.append(dict(out["row"]))
        if score < FAILURE_SCORE:
            self._sx.append(self._normalized(vector))
            self._sy.append(score)
        merit = float(out.get("merit", float("nan")))
        self._evaluations += 1
        if math.isfinite(merit) and float(out.get("penalty", 1.0)) <= 1e-6:
            # Os melhores que cumprem tudo: a penalidade é suave e, sozinha,
            # deixaria ganhar quem viola um limite por pouco.
            self._feasible.append((merit, np.array(vector, float)))
            self._feasible.sort(key=lambda k: -k[0])
            del self._feasible[6:]
        if score < self._best:
            self._best = score
            self._best_merit = merit
            self._best_penalty = float(out.get("penalty", float("nan")))
        self._history.append(-self._best)

        if self.progress is not None:
            # Toda avaliação avisa (cada uma pode levar segundos) e com a
            # estimativa do tempo que falta, pela média até aqui.
            now = time.time()
            t0 = getattr(self, "_t_start", None)
            if t0 is None:
                self._t_start = t0 = now
            done = self._evaluations
            total = max(self._budget() - self.screened, done)
            eta = ""
            if done >= 3:
                left = (now - t0) / done * (total - done)
                eta = (f" · faltam ≈ {left / 3600:.1f} h" if left > 5400 else
                       f" · faltam ≈ {max(1, round(left / 60))} min")
            extra = f" · {self.screened} descartados pelo substituto" if self.screened else ""
            self.progress(done, total, "otimizando configuração", self._progress_text() + extra + eta)
        return score

    def _objective(self, vector: np.ndarray) -> float:
        """Função objetivo minimizada pela evolução diferencial (um vetor)."""
        if self.cancelled():
            return FAILURE_SCORE
        return self._account(np.asarray(vector, float), self.evaluate_vector(vector))

    # -- lote: paralelo + substituto -------------------------------------- #
    def _normalized(self, vector) -> np.ndarray:
        lo = np.array([v.low for v in self.variables], float)
        hi = np.array([v.high for v in self.variables], float)
        return (np.asarray(vector, float) - lo) / np.where(hi > lo, hi - lo, 1.0)

    def _screen(self, vectors: List[np.ndarray]) -> Dict[int, float]:
        """Candidatos que o substituto descarta, com o escore estimado.

        Um RBF (thin-plate spline) ajustado às avaliações feitas prevê o escore
        de cada candidato; o erro dele sai de uma validação com 20 % dos
        pontos. Só se descarta quem fica pior que a mediana do que já se viu
        mesmo com duas vezes esse erro a favor; ao menos 30 % do lote e uma
        fração aleatória são sempre avaliados de verdade.
        """
        n = len(vectors)
        need = max(12, 2 * len(self.variables) + 4)
        if not self.use_surrogate or n < 3 or len(self._sy) < need:
            return {}
        try:
            from scipy.interpolate import RBFInterpolator

            X = np.array(self._sx[-400:])
            y = np.array(self._sy[-400:])
            # Escala robusta: penalidades grandes não dominam o ajuste.
            y = np.minimum(y, np.quantile(y, 0.9))
            idx = self._screen_rng.permutation(len(y))
            k = max(3, len(y) // 5)
            test, train = idx[:k], idx[k:]
            smooth = 1e-6 * len(y)
            m = RBFInterpolator(X[train], y[train], kernel="thin_plate_spline", smoothing=smooth)
            sigma = float(np.sqrt(np.mean((m(X[test]) - y[test]) ** 2)))
            model = RBFInterpolator(X, y, kernel="thin_plate_spline", smoothing=smooth)
            pred = model(np.array([self._normalized(v) for v in vectors]))
        except Exception as error:  # noqa: BLE001 - sem substituto, avalia tudo
            logger.debug("substituto indisponível: %s", error)
            return {}
        threshold = float(np.quantile(y, 0.5))
        skip = pred - 2.0 * sigma > threshold
        keep_min = int(math.ceil(0.3 * n))
        if (~skip).sum() < keep_min:
            for i in np.argsort(pred)[:keep_min]:
                skip[i] = False
        skip &= self._screen_rng.random(n) > 0.10
        out = {int(i): float(max(pred[i], threshold) + 2.0 * sigma) for i in np.flatnonzero(skip)}
        self.screened += len(out)
        return out

    def evaluate_batch(self, vectors) -> List[float]:
        """Avalia um lote (paralelo quando há processos; com pré-triagem)."""
        vectors = [np.asarray(v, float) for v in vectors]
        n = len(vectors)
        if self.cancelled():
            return [FAILURE_SCORE] * n
        scores: List[Optional[float]] = [None] * n
        for i, s in self._screen(vectors).items():
            scores[i] = s
        todo = [i for i in range(n) if scores[i] is None]
        if self._pool is not None and len(todo) > 1:
            from concurrent.futures import FIRST_COMPLETED, wait

            futures = {self._pool.submit(_worker_eval, vectors[i]): i for i in todo}
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done:
                    i = futures[f]
                    try:
                        out = f.result()
                    except Exception as error:  # noqa: BLE001
                        logger.debug("avaliação paralela falhou: %s", error)
                        out = {"score": FAILURE_SCORE, "counted": False}
                    scores[i] = self._account(vectors[i], out)
                if self.cancelled():
                    for f in pending:
                        f.cancel()
                    break
        else:
            for i in todo:
                if self.cancelled():
                    break
                scores[i] = self._account(vectors[i], self.evaluate_vector(vectors[i]))
        return [FAILURE_SCORE if s is None else float(s) for s in scores]

    def _map(self, func, iterable):  # noqa: ARG002 - assinatura do ``workers`` do SciPy
        return self.evaluate_batch(list(iterable))

    def _start_pool(self) -> None:
        if self.workers <= 1 or self._budget() < 3 * self.workers:
            return
        try:
            from concurrent.futures import ProcessPoolExecutor

            state = dict(aircraft=self.aircraft, bank=self.bank, performance=self.performance, thrust=self.thrust,
                         config=self.config, mass_budget=self.mass_budget, spar_kg_per_m=self.spar_kg_per_m)
            import multiprocessing

            # "spawn": o VLM usa OpenMP (numba), e um fork depois disso aborta o filho.
            self._pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_worker_init, initargs=(state,),
                                             mp_context=multiprocessing.get_context("spawn"))
            logger.info("Otimização com %d processos em paralelo.", self.workers)
        except Exception as error:  # noqa: BLE001
            logger.warning("Sem processos em paralelo (%s); avaliando um por vez.", error)
            self._pool = None

    def _stop_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def merit(self, aircraft: Aircraft, polar: AircraftPolar, payload: float) -> float:
        """Mérito maximizado pela busca (carga útil, CL/CD ou pontuação)."""
        if self.config.objective == "efficiency":
            best = polar.best_efficiency()
            return best.efficiency if best else float("nan")
        if self.config.objective == "score":
            from core.score_expr import evaluate_expression

            try:
                return float(evaluate_expression(self.config.score_expression,
                                                 score_variables(aircraft, polar, payload, self.density)))
            except (ArithmeticError, ValueError):
                return float("nan")
        return payload

    def _remember(self, vector, aircraft, polar, payload, penalty, merit) -> None:
        if not self.config.pareto and getattr(self.config, "algorithm", "de") != "nsga2":
            return
        row = {v.name: float(x) for v, x in zip(self.variables, vector)}
        row.update(score_variables(aircraft, polar, payload, self.density))
        row.update(merito=float(merit), penalidade=float(penalty))
        self.archive.append(row)

    def _progress_text(self) -> str:
        """Descrição legível do melhor candidato até o momento.

        Mostrar apenas o valor da função objetivo seria críptico: ela é
        ``mérito − 10 × penalidade``, e um número negativo diz que a melhor
        configuração encontrada até ali ainda viola alguma restrição — o que é
        uma informação útil, mas ilegível se vier como um número solto.
        """
        unit = {"payload": "kg", "efficiency": "CL/CD"}.get(self.config.objective, "pts")
        if not math.isfinite(self._best_merit):
            return "ainda sem candidato viável"

        text = f"melhor: {self._best_merit:.3f} {unit}"
        if self._best_penalty > 1e-6:
            text += f" (viola restrições, penalidade {self._best_penalty:.2f})"
        return text

    def _run_nsga2(self, bounds, initial: np.ndarray):
        """NSGA-II nos três objetivos da frente de Pareto, com a penalidade
        como violação de restrição (dominância restrita de Deb). Devolve o
        vetor de melhor mérito (o escalar da configuração) e o escore dele."""
        cache: Dict[tuple, tuple] = {}

        def convert(x, score):
            row = self.archive[-1] if self.archive and self._last_vector_is(x) else None
            if row is None:
                row = next((r for r in reversed(self.archive) if self._row_is(r, x)), None)
            if row is None or not math.isfinite(score) or score >= FAILURE_SCORE:
                return ((1e9, 1e9, 1e9), 1e9, score)
            return ((-float(row.get("carga", float("nan")) if math.isfinite(row.get("carga", float("nan")))
                     else 0.0),
                     -float(row.get("margem", 0.0)), float(row.get("envergadura", 0.0))),
                    float(row.get("penalidade", 0.0)), score)

        def evaluate_many(xs):
            keys = [tuple(np.round(x, 9)) for x in xs]
            new = [i for i, k in enumerate(keys) if k not in cache]
            if new:
                scores = self.evaluate_batch([xs[i] for i in new])
                for i, sc in zip(new, scores):
                    cache[keys[i]] = convert(xs[i], sc)
            return [cache[k] for k in keys]

        def evaluate(x):
            return evaluate_many([np.asarray(x, float)])[0]

        pop_n = max(8, int(self.config.population) * max(1, len(self.variables)))
        pop_n += pop_n % 2
        result = nsga2(evaluate, bounds, pop_n, int(self.config.max_iterations), int(self.config.seed),
                       initial=initial, cancelled=self.cancelled, evaluate_many=evaluate_many)
        # Melhor mérito escalar entre todas as avaliações (a frente final é a
        # que vai para o arquivo de Pareto).
        scored = [(v[2], np.array(k)) for k, v in cache.items()] or [(v[2], x) for x, v in result]
        best_score, best_vector = min(scored, key=lambda t: t[0]) if scored else (FAILURE_SCORE, initial)
        return np.asarray(best_vector, float), float(best_score)

    def _last_vector_is(self, x) -> bool:
        if not self.archive:
            return False
        return self._row_is(self.archive[-1], x)

    def _row_is(self, row, x) -> bool:
        return all(abs(float(row.get(v.name, math.nan)) - float(xi)) < 1e-9 for v, xi in zip(self.variables, x))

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

        # Na busca rápida a partida é julgada como o vencedor será: na análise
        # completa. Senão a malha leve decidiria a comparação do relatório.
        base_polar, base_payload, base_penalty = self.evaluate(
            self.aircraft, self.performance.analysis3d if self.fast else None)
        outcome.baseline_payload_kg = base_payload
        base_merit = self.merit(self.aircraft, base_polar, base_payload)
        outcome.baseline_merit = base_merit
        outcome.objective = self.config.objective

        bounds = [(v.low, v.high) for v in self.variables]
        initial = np.array(
            [float(np.clip(v.initial, v.low, v.high)) for v in self.variables]
        )

        started = time.time()
        batched = self.use_surrogate or self.workers > 1
        self._start_pool()
        try:
            if getattr(self.config, "algorithm", "de") == "nsga2":
                best_vector, best_score = self._run_nsga2(bounds, initial)
            else:
                extra = dict(workers=self._map, updating="deferred") if batched else {}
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
                    **extra,
                )
                best_vector = np.asarray(result.x, dtype=float)
                best_score = float(result.fun)
        finally:
            self._stop_pool()
        if self.screened:
            outcome.messages.append(
                f"O modelo substituto descartou {self.screened} candidato(s) claramente piores sem rodar o VLM "
                f"({self._evaluations} avaliações completas).")
        outcome.elapsed = time.time() - started
        outcome.evaluations = self._evaluations
        outcome.history = list(self._history)

        # O ponto de partida disputa em pé de igualdade: se a busca não o
        # superou, é ele que sai como resultado — nunca se entrega uma
        # configuração pior do que a que o usuário já tinha.
        baseline_score = (
            -base_merit + 10.0 * base_penalty
            if math.isfinite(base_merit) else FAILURE_SCORE
        )
        if not self.fast and baseline_score <= best_score:
            best_vector = initial
            outcome.messages.append(
                "A busca não superou a configuração de partida; ela foi mantida."
            )

        best_aircraft = self.candidate(best_vector)
        best_aircraft.name = f"{self.aircraft.name}_otimizada"

        # Reavaliação final com o passo angular completo.
        polar, payload, penalty = self.evaluate(
            best_aircraft, self.performance.analysis3d
        )
        if self.fast and penalty > 1e-6:
            # O vencedor viola algo na análise completa: tenta os melhores que
            # cumpriram tudo na busca.
            for _merit, vector in self._feasible[:3]:
                if self.cancelled():
                    break
                if np.allclose(vector, best_vector):
                    continue
                other = self.candidate(vector)
                other.name = best_aircraft.name
                trial = self.evaluate(other, self.performance.analysis3d)
                if trial[2] < penalty:
                    best_vector, best_aircraft = vector, other
                    polar, payload, penalty = trial
                if penalty <= 1e-6:
                    break
        if self.fast:
            merit = self.merit(best_aircraft, polar, payload)
            score = -merit + 10.0 * penalty if math.isfinite(merit) else FAILURE_SCORE
            if baseline_score <= score:
                best_vector, best_aircraft = initial, copy.deepcopy(self.aircraft)
                polar, payload, penalty = base_polar, base_payload, base_penalty
                outcome.messages.append("Na análise completa a busca não superou a configuração de partida; ela foi "
                                        "mantida.")
        outcome.aircraft = best_aircraft
        outcome.polar = polar
        outcome.payload_kg = payload
        outcome.merit = self.merit(best_aircraft, polar, payload)
        outcome.archive = list(self.archive)
        outcome.pareto = pareto_front(self.archive)
        outcome.best_vector = [float(v) for v in best_vector]

        if base_penalty > 1e-6:
            wrong = self.violated_constraints(self.aircraft, base_polar, base_payload)
            if wrong:
                outcome.messages.append(f"A configuração de partida não cumpre: {'; '.join(wrong)}.")
        if getattr(self.config, "require_roll", False):
            t0, t1 = (self.roll_time_of(*k) for k in ((self.aircraft, base_polar, base_payload),
                                                      (best_aircraft, polar, payload)))
            outcome.messages.append(f"Tempo para 30° na aproximação: {t0:.2f} → {t1:.2f} s (máximo "
                                    f"{self.performance.flight.roll_time_30_s:.1f}).")
        elif any(v.kind == "elevon" for v in self.variables):
            outcome.messages.append("O rolamento não entra nesta busca: depois de aplicar, confira o tempo para 30° em "
                                    "Dimensionar comandos.")
        if penalty > 1e-6:
            problems = self.violated_constraints(best_aircraft, polar, payload)
            detail = "; ".join(problems) if problems else "verifique os limites"
            outcome.messages.append(
                f"A configuração final ainda viola restrições: {detail}."
            )
            outcome.violations = problems
        if self.rotation is not None:
            before = self.rotation_of(self.aircraft, base_polar, base_payload)
            outcome.rotation_accel = self.rotation_of(best_aircraft, polar, payload)
            outcome.messages.append(
                f"Rotação em V_R com o profundor no curso: {before:.0f} → {outcome.rotation_accel:.0f}°/s² "
                f"(mínimo {self.rotation.required:.0f}).")
        elif self._rotation_note:
            outcome.messages.append(self._rotation_note)
        if abs(best_aircraft.empty_mass_kg - self.aircraft.empty_mass_kg) > 5e-4:
            outcome.messages.append(f"Massa vazia: {self.aircraft.empty_mass_kg:.3f} → "
                                    f"{best_aircraft.empty_mass_kg:.3f} kg, pela geometria nova.")
        if any(v.kind == "cg" for v in self.variables):
            outcome.messages.append(f"O CG de x = {best_aircraft.cg_x:.3f} m é a posição pedida pela busca: arrume bateria "
                                    "e carga para chegar nela.")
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


def score_variables(aircraft: Aircraft, polar: AircraftPolar, payload: float,
                    density: float = 1.225) -> Dict[str, float]:
    """Grandezas de uma configuração disponíveis na expressão de pontuação."""
    best = polar.best_efficiency()
    empty = float(aircraft.empty_mass_kg)
    pay = float(payload) if math.isfinite(payload) else float("nan")
    total = empty + (pay if math.isfinite(pay) else 0.0)
    clmax = float(polar.cl_max)
    area = float(aircraft.reference_area)
    v_stall = (math.sqrt(2.0 * total * 9.80665 / (density * area * clmax))
               if clmax > 0 and area > 0 and math.isfinite(clmax) else float("nan"))
    return {
        "carga": pay, "vazia": empty, "total": total,
        "envergadura": float(aircraft.reference_span), "area": area,
        "margem": float(polar.static_margin), "clmax": clmax,
        "ld": float(best.efficiency) if best else float("nan"),
        "estol": float(polar.stall_relative), "v_estol": v_stall,
    }


def pareto_front(rows: List[Dict[str, float]], penalty_limit: float = 1e-6) -> List[int]:
    """Não dominados em (carga útil ↑, margem estática ↑, envergadura ↓).

    Só entram candidatos viáveis (sem penalidade). Margem acima da máxima
    admitida já vem penalizada, então "mais margem" aqui é sempre dentro
    da faixa aceitável.
    """
    keys = []
    for i, r in enumerate(rows):
        vals = (r.get("carga"), r.get("margem"), r.get("envergadura"))
        if r.get("penalidade", 0.0) > penalty_limit or not all(
                isinstance(v, float) and math.isfinite(v) for v in vals):
            continue
        keys.append((i, (vals[0], vals[1], -vals[2])))
    front = []
    for i, a in keys:
        dominated = False
        for j, b in keys:
            if j != i and all(bb >= aa for aa, bb in zip(a, b)) and any(bb > aa for aa, bb in zip(a, b)):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


# --------------------------------------------------------------------------- #
# NSGA-II (Deb et al., 2002)
# --------------------------------------------------------------------------- #
def _dominates(a, b) -> bool:
    """Dominância restrita: ``a = (objetivos, violação)``."""
    (fa, va), (fb, vb) = a, b
    if va <= 1e-9 and vb > 1e-9:
        return True
    if va > 1e-9 and vb > 1e-9:
        return va < vb
    if va > 1e-9:
        return False
    return all(x <= y for x, y in zip(fa, fb)) and any(x < y for x, y in zip(fa, fb))


def fast_nondominated_sort(items) -> List[List[int]]:
    n = len(items)
    dominated_by = [[] for _ in range(n)]
    count = [0] * n
    fronts: List[List[int]] = [[]]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(items[i], items[j]):
                dominated_by[i].append(j)
            elif _dominates(items[j], items[i]):
                count[i] += 1
        if count[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in dominated_by[i]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs: np.ndarray) -> np.ndarray:
    n, m = objs.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(objs[:, k])
        span = objs[order[-1], k] - objs[order[0], k]
        d[order[0]] = d[order[-1]] = np.inf
        if span <= 0:
            continue
        d[order[1:-1]] += (objs[order[2:], k] - objs[order[:-2], k]) / span
    return d


def nsga2(evaluate: Callable, bounds, pop_size: int = 24, generations: int = 20, seed: int = 0,
          initial: Optional[np.ndarray] = None, eta_c: float = 15.0, eta_m: float = 20.0,
          cancelled: Callable[[], bool] = lambda: False, evaluate_many: Optional[Callable] = None):
    """NSGA-II com SBX e mutação polinomial. ``evaluate(x)`` devolve
    ``(objetivos a minimizar, violação ≥ 0, extra)``. Retorna a primeira
    frente final como lista de ``(x, (objetivos, violação, extra))``."""
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    dim = len(bounds)
    pop = lo + rng.random((pop_size, dim)) * (hi - lo)
    if initial is not None:
        pop[0] = np.clip(initial, lo, hi)
    many = evaluate_many or (lambda xs: [evaluate(x) for x in xs])
    vals = list(many(list(pop)))

    def rank_and_crowd(P, V):
        items = [(v[0], v[1]) for v in V]
        fronts = fast_nondominated_sort(items)
        rank = np.zeros(len(P), int)
        crowd = np.zeros(len(P))
        for r, f in enumerate(fronts):
            rank[f] = r
            crowd[f] = crowding_distance(np.array([V[i][0] for i in f], float))
        return rank, crowd, fronts

    rank, crowd, _ = rank_and_crowd(pop, vals)
    for _gen in range(int(generations)):
        if cancelled():
            break
        # Seleção por torneio binário (rank, depois crowding).
        def pick():
            i, j = rng.integers(0, len(pop), 2)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] >= crowd[j] else j

        children = []
        while len(children) < pop_size:
            p1, p2 = pop[pick()], pop[pick()]
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < 0.9:
                for k in range(dim):
                    if rng.random() > 0.5 or abs(p1[k] - p2[k]) < 1e-14:
                        continue
                    u = rng.random()
                    beta = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                    c1[k] = 0.5 * ((1 + beta) * p1[k] + (1 - beta) * p2[k])
                    c2[k] = 0.5 * ((1 - beta) * p1[k] + (1 + beta) * p2[k])
            for c in (c1, c2):
                for k in range(dim):
                    if rng.random() < 1.0 / max(dim, 1):
                        u = rng.random()
                        delta = (2 * u) ** (1 / (eta_m + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                        c[k] += delta * (hi[k] - lo[k])
                children.append(np.clip(c, lo, hi))
        children = np.array(children[:pop_size])
        child_vals = list(many(list(children)))
        allp = np.vstack([pop, children])
        allv = vals + child_vals
        r_all, c_all, fronts = rank_and_crowd(allp, allv)
        keep: List[int] = []
        for f in fronts:
            if len(keep) + len(f) <= pop_size:
                keep.extend(f)
            else:
                f_sorted = sorted(f, key=lambda i: -c_all[i])
                keep.extend(f_sorted[: pop_size - len(keep)])
                break
        pop = allp[keep]
        vals = [allv[i] for i in keep]
        rank, crowd = r_all[keep], c_all[keep]
    first = [i for i in range(len(pop)) if rank[i] == 0]
    return [(pop[i], vals[i]) for i in first]


# --------------------------------------------------------------------------- #
# Processos filhos da busca em paralelo
# --------------------------------------------------------------------------- #
_WORKER: Optional[ConfigurationOptimizer] = None


def _worker_init(state: Dict[str, object]) -> None:
    global _WORKER
    # Uma thread por processo: o paralelismo já vem dos processos.
    try:
        import numba

        import aircraft.vlm_kernels  # noqa: F401 - carrega os núcleos antes de fixar as threads

        numba.set_num_threads(1)
    except Exception:  # noqa: BLE001 - sem numba o VLM roda em NumPy
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except Exception:  # noqa: BLE001 - opcional
        pass
    _WORKER = ConfigurationOptimizer(**state)


def _worker_eval(vector) -> Dict[str, object]:
    assert _WORKER is not None
    return _WORKER.evaluate_vector(np.asarray(vector, float))

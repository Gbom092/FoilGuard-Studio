"""Modelo de configuração do ``aero_profile_tool``.

Toda a configuração da aplicação é descrita por dataclasses tipadas que podem
ser serializadas para YAML/JSON e editadas pela GUI. O objetivo é que nenhuma
constante numérica relevante para engenharia fique escondida no código: o
usuário deve poder auditar e alterar cada valor.

Hierarquia::

    AppConfig
    ├── XfoilConfig       parâmetros do solver (Re, Ncrit, painéis, iterações)
    ├── AnalysisConfig    faixa de alpha, intervalo de referência, critério de estol
    ├── TopsisConfig      configuração aerodinâmica, métricas, pesos
    ├── OptimizerConfig   parametrização, objetivos, restrições, critérios de parada
    ├── ConstructionConfig defeitos construtivos e pesos do índice de sensibilidade
    └── RuntimeConfig     paralelismo, cache, caminhos, nível de log
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# --------------------------------------------------------------------------- #
# Constantes de domínio
# --------------------------------------------------------------------------- #

#: Direções possíveis de um critério no TOPSIS.
CRITERION_BENEFIT = "benefit"
CRITERION_COST = "cost"
CRITERION_TARGET = "target"
CRITERION_MIN_BOUND = "min_bound"   # quanto maior melhor, mas com piso obrigatório
CRITERION_MAX_BOUND = "max_bound"   # quanto menor melhor, mas com teto obrigatório

VALID_CRITERIA = (
    CRITERION_BENEFIT,
    CRITERION_COST,
    CRITERION_TARGET,
    CRITERION_MIN_BOUND,
    CRITERION_MAX_BOUND,
)

#: Configurações aerodinâmicas suportadas pela GUI.
CONFIG_WING = "wing"
CONFIG_FLYING_WING = "flying_wing"
CONFIG_HTAIL = "horizontal_tail"
CONFIG_HTAIL_INVERTED = "horizontal_tail_inverted"
CONFIG_VTAIL = "vertical_tail"
CONFIG_CUSTOM = "custom"

#: Avaliadores aerodinâmicos 2D disponíveis.
EVALUATORS = ("xfoil", "neuralfoil")

VALID_CONFIGURATIONS = (
    CONFIG_WING,
    CONFIG_FLYING_WING,
    CONFIG_HTAIL,
    CONFIG_HTAIL_INVERTED,
    CONFIG_VTAIL,
    CONFIG_CUSTOM,
)


class ConfigError(ValueError):
    """Erro de validação de configuração."""


# --------------------------------------------------------------------------- #
# Blocos de configuração
# --------------------------------------------------------------------------- #


@dataclass
class XfoilConfig:
    """Parâmetros do solver XFOIL.

    Os campos estão agrupados conforme os três blocos exigidos pelo projeto:

    * ``XFOIL_GEOMETRY_SETUP``  -> ``panels``, ``te_le_density_ratio``,
      ``refined_le``, ``cvpar``, ``cterat``
    * ``XFOIL_SOLVER_SETUP``    -> ``ncrit``, ``xtr_top``, ``xtr_bottom``,
      ``vaccel``, ``max_iterations``
    * ``XFOIL_ANALYSIS_SETUP``  -> ``reynolds``, ``mach``

    Attributes:
        executable: Caminho do binário do XFOIL. ``None`` aciona autodetecção.
        reynolds: Número de Reynolds baseado na corda.
        mach: Número de Mach (0.0 para escoamento incompressível).
        ncrit: Parâmetro N do método e^N de transição.
        panels: Número de painéis do PANE/PPAR.
        te_le_density_ratio: Razão de densidade de painéis entre bordo de fuga e
            bordo de ataque (``CTE/CLE`` do menu PPAR). O valor 1.15 exigido no
            enunciado corresponde ao parâmetro ``CTRRAT``/``CTE`` do XFOIL.
        cvpar: Parâmetro de concentração por curvatura (PPAR ``P``).
        cterat: Razão de tamanho de painel no bordo de fuga (PPAR ``T``).
        max_iterations: Iterações do solver viscoso (``ITER``).
        retry_iterations: Iterações usadas na re-tentativa automática.
        timeout: Timeout em segundos por invocação do XFOIL.
        xtr_top: Posição forçada de transição no extradorso (1.0 = livre).
        xtr_bottom: Posição forçada de transição no intradorso.
        vaccel: Parâmetro de aceleração de Newton (``VACC``).
        max_retries: Número de re-tentativas automáticas em caso de falha.
    """

    executable: Optional[str] = None
    reynolds: float = 500_000.0
    mach: float = 0.0
    ncrit: float = 9.0
    panels: int = 220
    te_le_density_ratio: float = 1.15
    cvpar: float = 1.0
    cterat: float = 0.15
    max_iterations: int = 500
    retry_iterations: int = 1200
    timeout: float = 180.0
    xtr_top: float = 1.0
    xtr_bottom: float = 1.0
    vaccel: float = 0.01
    max_retries: int = 2

    def validate(self) -> None:
        if self.reynolds <= 0:
            raise ConfigError("xfoil.reynolds deve ser positivo.")
        if not 0.0 <= self.mach < 1.0:
            raise ConfigError("xfoil.mach deve estar em [0, 1).")
        if self.ncrit <= 0:
            raise ConfigError("xfoil.ncrit deve ser positivo.")
        if not 40 <= self.panels <= 500:
            raise ConfigError("xfoil.panels deve estar entre 40 e 500.")
        if self.max_iterations < 10:
            raise ConfigError("xfoil.max_iterations muito baixo (< 10).")
        if self.timeout <= 0:
            raise ConfigError("xfoil.timeout deve ser positivo.")
        if not 0.0 < self.xtr_top <= 1.0 or not 0.0 < self.xtr_bottom <= 1.0:
            raise ConfigError("xfoil.xtr_* deve estar em (0, 1].")


@dataclass
class TrimConfig:
    """Empenagem de referência para o arrasto de trimagem dos perfis de asa.

    Usada pelas métricas ``CD_trim`` e ``CL_CD_trim``. A empenagem equilibra o
    momento da asa em torno do CG:

    ``CM_ac + CL·(h_cg - h_ac) - eta·V_H·CL_t = 0``

    e o arrasto que isso custa é o induzido da empenagem, referido à área da
    asa: ``CD_trim = eta·(S_h/S)·CL_t² / (pi·AR_t·e_t)``. A sustentação líquida
    passa a ser ``CL + eta·(S_h/S)·CL_t`` (negativa quando a cauda empurra
    para baixo).

    Attributes:
        tail_volume: Volume de cauda horizontal ``V_H = S_h·l_t/(S·c)``.
        tail_area_ratio: ``S_h/S``.
        tail_aspect_ratio: Alongamento da empenagem horizontal.
        tail_oswald: Fator de Oswald da empenagem.
        tail_efficiency: Razão de pressão dinâmica na cauda ``eta``.
        cg_offset: ``h_cg - h_ac`` em frações da corda (positivo = CG atrás
            do centro aerodinâmico).
        tail_cl_max: |CL| máximo do perfil da cauda; acima disso a métrica
            registra que a cauda não trima o perfil.
    """

    tail_volume: float = 0.50
    tail_area_ratio: float = 0.18
    tail_aspect_ratio: float = 4.0
    tail_oswald: float = 0.80
    tail_efficiency: float = 0.90
    cg_offset: float = 0.05
    tail_cl_max: float = 0.90

    def validate(self) -> None:
        for name in ("tail_volume", "tail_area_ratio", "tail_aspect_ratio",
                     "tail_oswald", "tail_efficiency", "tail_cl_max"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"analysis.trim.{name} deve ser positivo.")


@dataclass
class AnalysisConfig:
    """Faixa de varredura de alpha, intervalo de referência e critério de estol.

    Attributes:
        alpha_min: Ângulo inicial da varredura [graus].
        alpha_max: Ângulo final da varredura [graus].
        alpha_step: Passo angular [graus].
        alpha_ref_min: Início do intervalo de referência (métricas ``*ref``).
        alpha_ref_max: Fim do intervalo de referência.
        ref_statistic: Estatística usada no intervalo de referência
            (``mean``, ``max``, ``min`` ou ``at_alpha``).
        ref_alpha_point: Alpha usado quando ``ref_statistic == "at_alpha"``.
        stall_criterion: ``cl_max``, ``dcl_dalpha`` ou ``hybrid``.
        stall_cl_drop: Queda relativa de CL após o pico usada para confirmar o
            estol no critério ``cl_max`` (0.02 = 2 %).
        stall_slope_fraction: Fração da inclinação linear ``dCL/dalpha`` abaixo
            da qual se considera início de estol (critério ``dcl_dalpha``).
        smoothing_window: Janela (em pontos) da média móvel aplicada à curva de
            CL antes da detecção de estol. Deve ser ímpar; 1 desativa.
        bidirectional_sweep: Se ``True``, executa a varredura em dois ramos
            (de alpha=0 para cima e para baixo), o que melhora sensivelmente a
            convergência do XFOIL em ângulos altos.
        drop_nonconverged: Remove pontos não convergidos da polar.
    """

    alpha_min: float = -10.0
    alpha_max: float = 25.0
    alpha_step: float = 0.25
    alpha_ref_min: float = 0.0
    alpha_ref_max: float = 8.0
    ref_statistic: str = "mean"
    ref_alpha_point: float = 5.0
    stall_criterion: str = "hybrid"
    stall_cl_drop: float = 0.02
    stall_slope_fraction: float = 0.30
    smoothing_window: int = 5
    bidirectional_sweep: bool = True
    drop_nonconverged: bool = True
    #: Graus além do pico de CL que a varredura precisa cobrir para medir a
    #: docilidade. Quando o pico cai no fim da faixa, a seleção reroda o
    #: XFOIL com ``alpha_max`` estendido. Zero desativa.
    extend_past_stall: float = 4.0
    #: Correção do ``clmax`` das seções na aeronave completa: ``""`` (como sai
    #: do solver), ``ensaios`` (fator por espessura calibrado com túnel, ver
    #: :mod:`aircraft.clmax_correction`) ou ``manual`` (``clmax_factor``).
    clmax_correction: str = ""
    clmax_factor: float = 0.93
    #: Arrasto de perfil calibrado com ensaios (:mod:`aircraft.drag_correction`).
    drag_correction: bool = False
    trim: TrimConfig = field(default_factory=TrimConfig)

    def validate(self) -> None:
        self.trim.validate()
        if self.extend_past_stall < 0:
            raise ConfigError("analysis.extend_past_stall não pode ser negativo.")
        if self.clmax_correction not in ("", "ensaios", "manual"):
            raise ConfigError("analysis.clmax_correction deve ser vazio, 'ensaios' ou 'manual'.")
        if not 0.5 <= self.clmax_factor <= 1.2:
            raise ConfigError("analysis.clmax_factor fora da faixa 0,5 a 1,2.")
        if self.alpha_max <= self.alpha_min:
            raise ConfigError("analysis.alpha_max deve ser maior que alpha_min.")
        if self.alpha_step <= 0:
            raise ConfigError("analysis.alpha_step deve ser positivo.")
        if (self.alpha_max - self.alpha_min) / self.alpha_step > 5000:
            raise ConfigError("analysis: passo de alpha gera pontos demais (>5000).")
        if self.alpha_ref_max < self.alpha_ref_min:
            raise ConfigError("analysis.alpha_ref_max < alpha_ref_min.")
        if self.ref_statistic not in ("mean", "max", "min", "at_alpha"):
            raise ConfigError("analysis.ref_statistic inválido.")
        if self.stall_criterion not in ("cl_max", "dcl_dalpha", "hybrid"):
            raise ConfigError("analysis.stall_criterion inválido.")
        if self.smoothing_window < 1 or self.smoothing_window % 2 == 0:
            raise ConfigError("analysis.smoothing_window deve ser ímpar e >= 1.")


@dataclass
class MetricSpec:
    """Especificação de uma métrica dentro do TOPSIS.

    Attributes:
        criterion: Um de :data:`VALID_CRITERIA`.
        weight: Peso do especialista (renormalizado internamente).
        target: Valor-alvo, usado quando ``criterion == "target"``.
        bound: Limite, usado em ``min_bound``/``max_bound``.
        violation_policy: ``penalize`` (aplica fator de penalização) ou
            ``infeasible`` (remove a alternativa do ranking).
        penalty_factor: Multiplicador aplicado ao score quando o limite é
            violado e a política é ``penalize`` (0 < f <= 1).
        enabled: Se a métrica participa da decisão.
    """

    criterion: str = CRITERION_BENEFIT
    weight: float = 1.0
    target: Optional[float] = None
    bound: Optional[float] = None
    violation_policy: str = "penalize"
    penalty_factor: float = 0.5
    enabled: bool = True

    def validate(self, name: str = "") -> None:
        if self.criterion not in VALID_CRITERIA:
            raise ConfigError(f"Métrica {name}: critério '{self.criterion}' inválido.")
        if self.weight < 0:
            raise ConfigError(f"Métrica {name}: peso negativo.")
        if self.criterion == CRITERION_TARGET and self.target is None:
            raise ConfigError(f"Métrica {name}: critério 'target' exige 'target'.")
        if self.criterion in (CRITERION_MIN_BOUND, CRITERION_MAX_BOUND) and self.bound is None:
            raise ConfigError(f"Métrica {name}: critério '{self.criterion}' exige 'bound'.")
        if self.violation_policy not in ("penalize", "infeasible"):
            raise ConfigError(f"Métrica {name}: violation_policy inválida.")
        if not 0.0 < self.penalty_factor <= 1.0:
            raise ConfigError(f"Métrica {name}: penalty_factor deve estar em (0, 1].")


@dataclass
class FlightPhase:
    """Uma fase de voo para as métricas ponderadas da seleção."""

    name: str = "cruzeiro"
    reynolds: float = 400000.0
    weight: float = 1.0


@dataclass
class FlightPhasesConfig:
    """Métricas do TOPSIS como média ponderada de vários Reynolds (fases de voo).

    Ligado, cada perfil roda o XFOIL em cada Reynolds e cada métrica vira a
    média ponderada pelos pesos das fases (renormalizados). Desligado, vale
    o Reynolds do projeto.
    """

    enabled: bool = False
    phases: List[FlightPhase] = field(default_factory=lambda: [
        FlightPhase("decolagem", 200000.0, 0.4),
        FlightPhase("subida", 300000.0, 0.2),
        FlightPhase("cruzeiro", 400000.0, 0.4),
    ])

    def validate(self) -> None:
        if self.enabled:
            phases = [p if isinstance(p, FlightPhase) else FlightPhase(**p) for p in self.phases]
            if not phases:
                raise ConfigError("topsis.flight_phases: nenhuma fase.")
            if any(p.reynolds <= 0 or p.weight < 0 for p in phases) or sum(p.weight for p in phases) <= 0:
                raise ConfigError("topsis.flight_phases: Reynolds positivo e pesos não negativos (soma > 0).")


@dataclass
class RankingUncertaintyConfig:
    """Ranking com incerteza (Monte Carlo nos pesos e nas métricas, tipo SMAA).

    Attributes:
        samples: Sorteios.
        weight_spread: Dispersão relativa dos pesos (desvio do log-normal).
        metric_noise_pct: Ruído relativo das métricas [%] (incerteza do XFOIL).
    """

    enabled: bool = False
    samples: int = 400
    weight_spread: float = 0.25
    metric_noise_pct: float = 3.0
    seed: int = 7

    def validate(self) -> None:
        if self.enabled and self.samples < 20:
            raise ConfigError("topsis.uncertainty.samples deve ser >= 20.")
        if self.weight_spread < 0 or self.metric_noise_pct < 0:
            raise ConfigError("topsis.uncertainty: dispersões não podem ser negativas.")


@dataclass
class SelectionFiltersConfig:
    """Restrições práticas aplicadas antes do TOPSIS (perfil reprovado sai da decisão).

    Zero (ou falso) desliga cada filtro. Espessuras em fração da corda.
    """

    spar_x: float = 0.0
    spar_min_thickness: float = 0.0
    cm_abs_max: float = 0.0
    min_te_thickness: float = 0.0
    no_reflex: bool = False
    max_curvature: float = 0.0

    def active(self) -> bool:
        return bool(self.spar_x > 0 or self.cm_abs_max > 0 or self.min_te_thickness > 0 or self.no_reflex
                    or self.max_curvature > 0)


@dataclass
class WeightSensitivityConfig:
    """Configuração da análise de sensibilidade dos pesos."""

    enabled: bool = True
    weight_min: float = 0.05
    weight_max: float = 0.50
    weight_step: float = 0.05
    #: ``grid`` = varredura sistemática de um peso por vez com renormalização
    #: proporcional dos demais; ``dirichlet`` = amostragem aleatória no simplex.
    mode: str = "grid"
    n_samples: int = 2000
    random_seed: int = 12345
    optimize_weights: bool = False
    #: Gerações da evolução diferencial que busca pesos robustos.
    optimize_iterations: int = 60
    #: Tempo máximo da busca [s]. A busca devolve o melhor encontrado até ali,
    #: em vez de rodar até o fim: com centenas de perfis, o custo cresce com o
    #: tamanho do lote e uma espera sem previsão é pior que um resultado
    #: ligeiramente sub-ótimo.
    optimize_max_seconds: float = 180.0
    #: Perturbações usadas para medir a estabilidade de cada candidato.
    optimize_perturbations: int = 60

    def validate(self) -> None:
        if not 0.0 < self.weight_min < self.weight_max <= 1.0:
            raise ConfigError("weight_sensitivity: exige 0 < min < max <= 1.")
        if self.weight_step <= 0:
            raise ConfigError("weight_sensitivity.weight_step deve ser positivo.")
        if self.mode not in ("grid", "dirichlet"):
            raise ConfigError("weight_sensitivity.mode inválido.")
        if self.optimize_iterations < 1:
            raise ConfigError("weight_sensitivity.optimize_iterations deve ser >= 1.")
        if self.optimize_max_seconds <= 0:
            raise ConfigError("weight_sensitivity.optimize_max_seconds deve ser > 0.")
        if self.optimize_perturbations < 5:
            raise ConfigError("weight_sensitivity.optimize_perturbations deve ser >= 5.")


@dataclass
class TopsisConfig:
    """Configuração da decisão multicritério."""

    #: Sustentação mínima admissível no intervalo de referência.
    #:
    #: Um perfil que produz sustentação negativa na faixa de operação não é
    #: candidato a asa — mas, sem esta barreira, ele ainda pode vencer o
    #: ranking por ser extremo em **outro** critério, já que o TOPSIS compara
    #: distâncias e não impõe viabilidade física. ``None`` desativa; os presets
    #: de asa e de asa voadora definem zero, e o de empenagem invertida
    #: deliberadamente não define, porque ali a sustentação negativa é o objetivo.
    min_reference_lift: Optional[float] = None

    configuration: str = CONFIG_WING
    #: ``vector`` (padrão clássico), ``linear_max``, ``minmax`` ou ``zscore``.
    normalization: str = "vector"
    #: ``expert``, ``entropy``, ``critic`` ou ``hybrid``.
    weighting_method: str = "expert"
    #: Peso do componente de especialista na combinação híbrida.
    hybrid_expert_share: float = 0.6
    #: Distância usada no cálculo (2 = euclidiana).
    distance_p: float = 2.0
    top_n_winners: int = 5
    #: Fração máxima de perfis sem valor num critério. Acima dela o critério é
    #: retirado do TOPSIS (com aviso), em vez de decidir o ranking por
    #: imputação. 1 desativa.
    max_missing_fraction: float = 0.5
    #: Com a métrica ``robustness`` no TOPSIS: quantos perfis, pré-classificados
    #: sem ela, passam pela análise de defeitos (0 = todos).
    robustness_top_k: int = 15
    metrics: Dict[str, MetricSpec] = field(default_factory=dict)
    weight_sensitivity: WeightSensitivityConfig = field(
        default_factory=WeightSensitivityConfig
    )
    flight_phases: FlightPhasesConfig = field(default_factory=FlightPhasesConfig)
    uncertainty: RankingUncertaintyConfig = field(default_factory=RankingUncertaintyConfig)
    filters: SelectionFiltersConfig = field(default_factory=SelectionFiltersConfig)
    #: Só os perfis da frente de Pareto (não dominados nos critérios ativos)
    #: entram no TOPSIS.
    pareto_only: bool = False
    #: Quem calcula as polares da seleção: ``xfoil`` ou ``neuralfoil`` (rede
    #: neural treinada sobre o XFOIL; ~1000× mais rápida, erro de poucos %).
    evaluator: str = "xfoil"

    def validate(self) -> None:
        self.flight_phases.validate()
        self.uncertainty.validate()
        if self.evaluator not in EVALUATORS:
            raise ConfigError(f"topsis.evaluator deve ser um de {EVALUATORS}.")
        if self.configuration not in VALID_CONFIGURATIONS:
            raise ConfigError(f"topsis.configuration '{self.configuration}' inválida.")
        if self.normalization not in ("vector", "linear_max", "minmax", "zscore"):
            raise ConfigError("topsis.normalization inválida.")
        if self.weighting_method not in ("expert", "entropy", "critic", "hybrid"):
            raise ConfigError("topsis.weighting_method inválido.")
        if not 0.0 <= self.hybrid_expert_share <= 1.0:
            raise ConfigError("topsis.hybrid_expert_share deve estar em [0, 1].")
        if self.distance_p < 1.0:
            raise ConfigError("topsis.distance_p deve ser >= 1.")
        if self.top_n_winners < 1:
            raise ConfigError("topsis.top_n_winners deve ser >= 1.")
        if not 0.0 < self.max_missing_fraction <= 1.0:
            raise ConfigError("topsis.max_missing_fraction deve estar em (0, 1].")
        if self.robustness_top_k < 0:
            raise ConfigError("topsis.robustness_top_k deve ser >= 0.")
        enabled = [n for n, m in self.metrics.items() if m.enabled]
        if not enabled:
            raise ConfigError("topsis: nenhuma métrica habilitada.")
        for name, spec in self.metrics.items():
            spec.validate(name)

    def enabled_metrics(self) -> Dict[str, MetricSpec]:
        """Retorna apenas as métricas habilitadas, preservando a ordem."""
        return {n: s for n, s in self.metrics.items() if s.enabled}


@dataclass
class GeometryConstraints:
    """Restrições geométricas aplicadas ao otimizador."""

    thickness_min: float = 0.06
    thickness_max: float = 0.22
    camber_min: float = -0.02
    camber_max: float = 0.10
    max_thickness_pos_min: float = 0.15
    max_thickness_pos_max: float = 0.55
    le_radius_min: float = 0.002
    te_thickness_max: float = 0.005
    #: Deslocamento máximo permitido em relação à geometria de partida [corda].
    max_shape_deviation: float = 0.05

    def validate(self) -> None:
        if self.thickness_min <= 0 or self.thickness_max <= self.thickness_min:
            raise ConfigError("geometry: thickness_min/max inconsistentes.")
        if self.camber_max < self.camber_min:
            raise ConfigError("geometry: camber_max < camber_min.")
        if not 0.0 < self.max_thickness_pos_min < self.max_thickness_pos_max < 1.0:
            raise ConfigError("geometry: posições de espessura máxima inconsistentes.")


@dataclass
class AeroConstraint:
    """Restrição aerodinâmica genérica ``métrica <op> valor``.

    Attributes:
        metric: Nome da métrica (ver :mod:`topsis.metrics`).
        operator: ``>=``, ``<=`` ou ``==`` (com ``tolerance``).
        value: Valor limite.
        tolerance: Tolerância para o operador ``==``.
        weight: Multiplicador da penalização desta restrição.
    """

    metric: str
    operator: str
    value: float
    tolerance: float = 0.005
    weight: float = 1.0

    def validate(self) -> None:
        if self.operator not in (">=", "<=", "=="):
            raise ConfigError(f"Restrição {self.metric}: operador inválido.")


@dataclass
class ObjectiveTerm:
    """Termo da função objetivo composta do otimizador.

    Attributes:
        metric: Nome da métrica.
        sense: ``maximize``, ``minimize`` ou ``target``.
        weight: Peso relativo do termo (renormalizado para somar 1).
        target: Valor desejado quando ``sense == "target"``.
    """

    metric: str
    sense: str = "maximize"
    weight: float = 1.0
    target: Optional[float] = None

    def validate(self) -> None:
        if self.sense not in ("maximize", "minimize", "target"):
            raise ConfigError(f"Objetivo {self.metric}: sense inválido.")
        if self.sense == "target" and self.target is None:
            raise ConfigError(f"Objetivo {self.metric}: 'target' exige valor alvo.")


@dataclass
class PrefilterConfig:
    """Pré-filtro por modelo substituto (NeuralFoil), aplicado antes do XFOIL.

    Attributes:
        enabled: Liga a peneira. Sem o pacote ``neuralfoil`` instalado, é
            ignorada silenciosamente e todos os candidatos vão ao XFOIL.
        model_size: ``xsmall``, ``small``, ``medium``, ``large`` ou ``xlarge``.
        margin: Folga relativa aplicada aos limites, para cobrir o erro do
            modelo. Mais alto = peneira mais permissiva e mais segura.
        alpha_step: Passo da varredura de triagem [graus].
    """

    enabled: bool = True
    model_size: str = "medium"
    margin: float = 0.35
    alpha_step: float = 2.0

    def validate(self) -> None:
        valid = ("xsmall", "small", "medium", "large", "xlarge")
        if self.model_size not in valid:
            raise ConfigError(f"prefilter.model_size deve ser um de {valid}.")
        if not 0.0 <= self.margin <= 2.0:
            raise ConfigError("prefilter.margin deve estar em [0, 2].")
        if self.alpha_step <= 0:
            raise ConfigError("prefilter.alpha_step deve ser positivo.")


@dataclass
class ShapeCoherenceConfig:
    """Coerência de forma entre o candidato e o perfil de partida.

    Impede que a otimização mude a **família** do perfil — por exemplo,
    removendo o reflex de um perfil de asa voadora em troca de sustentação.

    Attributes:
        enabled: Liga a verificação.
        camber_station: Desvio máximo de curvatura por estação [corda].
        thickness_station: Desvio máximo de espessura por estação [corda].
        camber_rms: Desvio máximo do arqueamento global [corda].
        le_thickness: Desvio máximo da espessura junto ao bordo de ataque.
        enforce_reflex: Exige preservar o reflex quando a semente o tem.
        n_stations: Número de estações de comparação.
    """

    enabled: bool = True
    camber_station: float = 0.028
    thickness_station: float = 0.028
    camber_rms: float = 0.022
    le_thickness: float = 0.032
    enforce_reflex: bool = True
    n_stations: int = 20

    def validate(self) -> None:
        for name in ("camber_station", "thickness_station", "camber_rms", "le_thickness"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"shape_coherence.{name} deve ser positivo.")
        if self.n_stations < 5:
            raise ConfigError("shape_coherence.n_stations deve ser >= 5.")


@dataclass
class RobustOptimizationConfig:
    """Otimização robusta: o candidato é julgado também sob defeitos de fabricação.

    Attributes:
        rough_xtr: Transição forçada do caso rugoso (entelagem, fita, poeira)
            [x/c]; 0 desliga o caso.
        te_thickness: Bordo de fuga engrossado [fração da corda]; 0 desliga.
        mode: ``pior`` (minimiza o pior J entre liso e defeitos) ou ``media``
            ((1 − w)·J_liso + w·média dos defeitos).
        weight: ``w`` do modo ``media``.
    """

    enabled: bool = False
    rough_xtr: float = 0.05
    te_thickness: float = 0.004
    mode: str = "pior"
    weight: float = 0.5

    def validate(self) -> None:
        if self.mode not in ("pior", "media"):
            raise ConfigError("optimizer.robust.mode deve ser 'pior' ou 'media'.")
        if not 0 <= self.rough_xtr < 1 or self.te_thickness < 0 or not 0 <= self.weight <= 1:
            raise ConfigError("optimizer.robust: valores fora da faixa.")
        if self.enabled and self.rough_xtr <= 0 and self.te_thickness <= 0:
            raise ConfigError("optimizer.robust ligado sem nenhum defeito (rugosidade ou bordo de fuga).")


@dataclass
class MultipointConfig:
    """Vários pontos de projeto (Reynolds), com J = média ponderada dos pontos."""

    enabled: bool = False
    points: List[FlightPhase] = field(default_factory=lambda: [
        FlightPhase("decolagem", 200000.0, 0.5),
        FlightPhase("cruzeiro", 400000.0, 0.5),
    ])

    def validate(self) -> None:
        if self.enabled:
            pts = [p if isinstance(p, FlightPhase) else FlightPhase(**p) for p in self.points]
            if not pts or any(p.reynolds <= 0 or p.weight < 0 for p in pts) or sum(p.weight for p in pts) <= 0:
                raise ConfigError("optimizer.multipoint: pontos com Reynolds positivo e pesos válidos.")


@dataclass
class ManufacturingConstraintsConfig:
    """Restrições de fabricação do otimizador (0/falso desliga cada uma)."""

    spar_x: float = 0.0
    spar_min_thickness: float = 0.0
    max_curvature: float = 0.0
    no_reflex: bool = False
    min_te_thickness: float = 0.0
    #: Espessuras mínimas em estações da corda: ``[[x/c, t/c], ...]``.
    thickness_stations: List[List[float]] = field(default_factory=list)
    #: Abertura fixa do bordo de fuga [corda] aplicada a todo candidato e ao
    #: perfil final (TGAP do XFOIL); zero deixa o bordo de fuga como a forma dá.
    te_gap: float = 0.0
    #: Distância de mistura do TGAP [corda] (0,8 é o padrão do XFOIL).
    te_gap_blend: float = 0.8

    def stations(self) -> Dict[float, float]:
        out: Dict[float, float] = {}
        for item in self.thickness_stations or []:
            try:
                x, t = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            if 0.0 < x < 1.0 and t > 0:
                out[x] = t
        return out

    def validate(self) -> None:
        for item in self.thickness_stations or []:
            try:
                x, t = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError):
                raise ConfigError("optimizer.manufacturing.thickness_stations: use pares [x/c, t/c].")
            if not 0.0 < x < 1.0 or not 0.0 < t < 0.5:
                raise ConfigError(f"optimizer.manufacturing.thickness_stations: [{x}, {t}] fora da faixa "
                                  "(0 < x/c < 1, 0 < t/c < 0,5).")
        if not 0.0 <= self.te_gap < 0.05:
            raise ConfigError("optimizer.manufacturing.te_gap deve ficar em [0; 0,05) da corda.")
        if not 0.0 < self.te_gap_blend <= 1.0:
            raise ConfigError("optimizer.manufacturing.te_gap_blend deve ficar em (0; 1].")

    def limits(self):
        from xfoil.shapes import ManufacturingLimits

        return ManufacturingLimits(spar_x=self.spar_x, spar_min_thickness=self.spar_min_thickness,
                                   max_curvature=self.max_curvature, no_reflex=self.no_reflex,
                                   min_te_thickness=self.min_te_thickness,
                                   min_thickness_at=self.stations())


@dataclass
class OptimizerConfig:
    """Configuração do módulo de otimização."""

    #: ``cst`` (padrão) ou ``hicks_henne``.
    parameterization: str = "cst"
    cst_order: int = 6
    #: Amplitude máxima de variação relativa dos coeficientes CST em torno do
    #: perfil de partida (bounds = c0 * (1 ± amplitude) com piso absoluto).
    cst_bound_amplitude: float = 0.35
    cst_bound_absolute_floor: float = 0.03
    hicks_henne_bumps: int = 8
    hicks_henne_amplitude: float = 0.01
    #: ``differential_evolution``, ``nsga2`` ou ``nelder_mead``.
    algorithm: str = "differential_evolution"
    population_size: int = 6
    max_iterations: int = 60
    stall_generations: int = 15
    tolerance: float = 1e-4
    max_time_seconds: float = 3600.0
    #: Fator multiplicativo da penalização exterior por restrição violada.
    penalty_scale: float = 10.0
    #: Penalização adicional aplicada quando o XFOIL não converge.
    failure_penalty: float = 1e3
    #: Preserva o perfil original entre os candidatos iniciais.
    seed_with_original: bool = True
    random_seed: int = 42
    workers: int = 1
    objectives: List[ObjectiveTerm] = field(default_factory=list)
    aero_constraints: List[AeroConstraint] = field(default_factory=list)
    geometry: GeometryConstraints = field(default_factory=GeometryConstraints)
    #: ``absolute``, ``relative_gain`` ou ``hybrid`` para o TOPSIS final.
    final_ranking_mode: str = "hybrid"
    #: Fator de banda de busca junto ao bordo de ataque (região sensível).
    cst_leading_edge_factor: float = 0.55
    #: Fator de banda de busca junto ao bordo de fuga (reflex, controle de CM).
    cst_trailing_edge_factor: float = 1.60
    #: Fração da busca durante a qual as restrições são progressivamente
    #: apertadas. 0 desativa a rampa (limites duros desde o início).
    constraint_ramp_fraction: float = 0.45
    #: Folga relativa dos limites no início da rampa.
    constraint_initial_slack: float = 1.0
    #: Peso da penalização de dCD/dalpha (separação progressiva).
    drag_slope_weight: float = 0.30
    #: Inclinação de arrasto tolerada sem penalização [1/grau].
    drag_slope_limit: float = 0.0015
    prefilter: PrefilterConfig = field(default_factory=PrefilterConfig)
    robust: RobustOptimizationConfig = field(default_factory=RobustOptimizationConfig)
    multipoint: MultipointConfig = field(default_factory=MultipointConfig)
    manufacturing: ManufacturingConstraintsConfig = field(default_factory=ManufacturingConstraintsConfig)
    shape_coherence: ShapeCoherenceConfig = field(
        default_factory=ShapeCoherenceConfig
    )
    #: Quem avalia os candidatos: ``xfoil`` (com o pré-filtro opcional) ou
    #: ``neuralfoil`` como avaliador único (sem XFOIL em nenhum momento).
    evaluator: str = "xfoil"

    def validate(self) -> None:
        self.robust.validate()
        self.multipoint.validate()
        self.manufacturing.validate()
        if self.evaluator not in EVALUATORS:
            raise ConfigError(f"optimizer.evaluator deve ser um de {EVALUATORS}.")
        if self.parameterization not in ("cst", "hicks_henne"):
            raise ConfigError("optimizer.parameterization inválida.")
        if self.algorithm not in ("differential_evolution", "nsga2", "nelder_mead"):
            raise ConfigError("optimizer.algorithm inválido.")
        if self.cst_order < 2 or self.cst_order > 12:
            raise ConfigError("optimizer.cst_order deve estar entre 2 e 12.")
        if self.max_iterations < 1:
            raise ConfigError("optimizer.max_iterations deve ser >= 1.")
        if self.final_ranking_mode not in ("absolute", "relative_gain", "hybrid"):
            raise ConfigError("optimizer.final_ranking_mode inválido.")
        if not self.objectives:
            raise ConfigError("optimizer: nenhum objetivo definido.")
        for obj in self.objectives:
            obj.validate()
        for con in self.aero_constraints:
            con.validate()
        self.geometry.validate()
        self.prefilter.validate()
        self.shape_coherence.validate()
        if not 0.0 <= self.constraint_ramp_fraction <= 1.0:
            raise ConfigError("optimizer.constraint_ramp_fraction deve estar em [0, 1].")
        if self.cst_leading_edge_factor <= 0 or self.cst_trailing_edge_factor <= 0:
            raise ConfigError("optimizer.cst_*_factor devem ser positivos.")


@dataclass
class RoughnessConfig:
    """Modelo de rugosidade de superfície.

    A rugosidade é representada de duas formas complementares:

    1. **Geométrica** — ruído de banda limitada superposto à superfície, com
       amplitude RMS ``k_rms`` (em fração da corda).
    2. **Transição forçada** — a rugosidade antecipa a transição laminar-
       turbulenta; o modelo desloca ``xtr`` para montante em função da altura
       de rugosidade adimensional. Isto é fisicamente mais representativo do
       que apenas deformar a superfície, pois o XFOIL trata a transição
       explicitamente.
    """

    enabled: bool = True
    k_min: float = 0.0001
    k_max: float = 0.0015
    n_levels: int = 3
    #: Comprimento de onda característico do ruído [corda].
    wavelength: float = 0.01
    #: Se ``True``, também desloca a transição forçada.
    force_transition: bool = True
    #: Constante do modelo de transição: xtr = clamp(xtr_ref - c * k/k_ref).
    transition_sensitivity: float = 400.0
    xtr_min: float = 0.02
    random_seed: int = 2024
    #: ``critical``: transição onde Re_k = u_k·k/ν passa de ``critical_reynolds``,
    #: com u_k tirado da camada limite calculada pelo XFOIL (critério de
    #: rugosidade crítica, Braslow & Knox / von Doenhoff & Horton).
    #: ``empirical``: modelo exponencial antigo, ``transition_sensitivity``.
    transition_model: str = "critical"
    critical_reynolds: float = 600.0
    #: Faixas de α em que a transição da rugosidade é recalculada (camada
    #: limite em cada faixa). 1 = uma camada limite só, no meio do intervalo
    #: de referência (comportamento antigo).
    alpha_bands: int = 3


@dataclass
class WavinessConfig:
    """Abaulamento (waviness) da região entre nervuras.

    A região chapeada padrão é 0–15 % (bordo de ataque) e 85–100 % (bordo de
    fuga); apenas a faixa intermediária pode abaular.
    """

    enabled: bool = True
    le_sheeting_end: float = 0.15
    te_sheeting_start: float = 0.85
    amplitudes: List[float] = field(default_factory=lambda: [0.005, 0.010, 0.020])
    #: Fator aplicado ao intradorso em relação ao extradorso (1.0 = simétrico,
    #: 0.0 = apenas extradorso, negativo = abaulamento oposto).
    lower_surface_factor: float = 1.0
    #: Fator do extradorso (1.0 = para fora, como o filme estufado; negativo =
    #: para dentro, como o filme puxado para a cavidade entre as nervuras;
    #: 0.0 = só o intradorso).
    upper_surface_factor: float = 1.0
    #: Número de meias-ondas, usado apenas quando a geometria real (corda e
    #: espaçamento de nervuras) não é informada.
    n_half_waves: int = 1
    #: Corda local em milímetros. Junto com ``rib_spacing_mm``, faz o número de
    #: bolhas sair da geometria real em vez de ``n_half_waves``.
    chord_mm: float = 0.0
    #: Espaçamento entre nervuras em milímetros (meça na sua asa).
    rib_spacing_mm: float = 0.0
    #: Coeficiente de variação da amplitude entre vãos. 0 = todos idênticos.
    #: Usado pelas realizações de Monte Carlo.
    bay_amplitude_cv: float = 0.35
    #: Nas realizações, sortear extradorso e intradorso separadamente (peças
    #: entelhadas ou moldadas em duas metades não saem iguais dos dois lados).
    independent_surfaces: bool = True


@dataclass
class LeadingEdgeConfig:
    """Protuberância/deformação local no bordo de ataque."""

    enabled: bool = True
    position: float = 0.02
    amplitudes: List[float] = field(default_factory=lambda: [0.002, 0.005])
    width: float = 0.02
    #: ``upper``, ``lower`` ou ``both``.
    surface: str = "upper"
    #: Sinal: +1 protuberância, -1 amassado.
    sign: float = 1.0


@dataclass
class TrailingGapConfig:
    """Folga ou degrau no fechamento do bordo de fuga.

    Numa asa entelada, extradorso e intradorso são colados um ao outro no bordo
    de fuga. Um fechamento imperfeito deixa um degrau ou uma pequena abertura,
    que engrossa a esteira e altera a circulação — afetando ``CM`` e o arrasto
    de base de forma distinta dos demais defeitos.

    Attributes:
        enabled: Liga a simulação deste defeito.
        gaps: Meia-abertura extra no bordo de fuga, em frações da corda.
        ramp_length: Extensão, a partir do bordo de fuga, ao longo da qual o
            degrau é rampeado até zero. Rampear é essencial: um degrau abrupto
            seria uma descontinuidade geométrica, não um defeito de colagem.
    """

    enabled: bool = True
    gaps: List[float] = field(default_factory=lambda: [0.0006, 0.0015])
    ramp_length: float = 0.10


@dataclass
class ThicknessErrorConfig:
    """Espessura máxima fora do nominal (molde, fresa, lixamento).

    Attributes:
        deltas: Variação da espessura máxima, em fração da corda, com sinal
            (negativo = mais fino). A forma da distribuição é mantida.
    """

    enabled: bool = True
    deltas: List[float] = field(default_factory=lambda: [-0.004, 0.004])


@dataclass
class CamberErrorConfig:
    """Arqueamento máximo fora do nominal (empenamento, contração de molde).

    Attributes:
        deltas: Variação do arqueamento máximo, em fração da corda, com sinal.
            Em perfil simétrico vira uma parábola 4x(1-x) de amplitude delta.
    """

    enabled: bool = True
    deltas: List[float] = field(default_factory=lambda: [-0.004, 0.004])


@dataclass
class StepConfig:
    """Degrau ou junta: faixa da superfície deslocada (emenda, fita, borda).

    Attributes:
        heights: Altura do degrau em fração da corda, com sinal (+ para fora).
        position: Início da faixa [x/c] (fim do chapeamento do bordo de ataque,
            por padrão).
        length: Largura da faixa [c].
        ramp: Largura das rampas de subida e descida [c].
        surface: ``upper``, ``lower`` ou ``both``.
    """

    enabled: bool = True
    heights: List[float] = field(default_factory=lambda: [-0.0008, 0.0008])
    position: float = 0.15
    length: float = 0.05
    ramp: float = 0.01
    surface: str = "upper"


@dataclass
class ChordwiseConfig:
    """Mapa de sensibilidade ao longo da corda.

    Um calombo de Hicks-Henne é passeado de ``x_min`` a ``x_max`` e a variação
    de CL e CD é registrada em cada ângulo: mostra as zonas críticas do perfil.
    Custa ``n_positions`` polares a mais por perfil.
    """

    enabled: bool = True
    n_positions: int = 12
    x_min: float = 0.02
    x_max: float = 0.95
    amplitude: float = 0.002
    #: Expoente de Hicks-Henne: maior = calombo mais estreito.
    width: float = 3.0
    surface: str = "upper"


@dataclass
class MonteCarloConfig:
    """Realizações aleatórias por caso de defeito.

    A construção real é variável: dois vãos entre nervuras nunca saem iguais.
    Rodar várias realizações converte o resultado de um número único numa
    **distribuição**, com média e desvio — o que permite dizer se a diferença
    entre dois perfis é maior que a própria variabilidade de fabricação.

    Attributes:
        enabled: Liga as realizações múltiplas.
        n_realizations: Número de realizações por caso de defeito. Multiplica
            diretamente o custo em execuções do XFOIL.
        random_seed: Semente base, para reprodutibilidade.
    """

    enabled: bool = False
    n_realizations: int = 10
    random_seed: int = 4242
    #: ``lhs`` (hipercubo latino) ou ``random`` (sorteio puro).
    sampling: str = "lhs"
    #: Perfis de um lote fabricado: cada amostra sorteia todos os defeitos ao
    #: mesmo tempo, dentro das faixas configuradas (LHS). Alimenta a envoltória
    #: das polares e a taxa de aprovação. 0 desliga.
    lot_samples: int = 30
    #: Distribuição medida de cada defeito no lote, no lugar da faixa uniforme:
    #: ``{parâmetro: {mean: ..., std: ...}}`` em fração da corda. Parâmetros:
    #: roughness_k, waviness_amplitude, le_amplitude, trailing_gap,
    #: thickness_delta, camber_delta, step_height.
    distributions: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.n_realizations < 1:
            raise ConfigError("monte_carlo.n_realizations deve ser >= 1.")
        if self.sampling not in ("lhs", "random"):
            raise ConfigError("monte_carlo.sampling deve ser lhs ou random.")
        if self.lot_samples < 0:
            raise ConfigError("monte_carlo.lot_samples não pode ser negativo.")


@dataclass
class ConstructionConfig:
    """Configuração completa do módulo de sensibilidade construtiva."""

    roughness: RoughnessConfig = field(default_factory=RoughnessConfig)
    waviness: WavinessConfig = field(default_factory=WavinessConfig)
    leading_edge: LeadingEdgeConfig = field(default_factory=LeadingEdgeConfig)
    trailing_gap: TrailingGapConfig = field(default_factory=TrailingGapConfig)
    thickness: ThicknessErrorConfig = field(default_factory=ThicknessErrorConfig)
    camber: CamberErrorConfig = field(default_factory=CamberErrorConfig)
    step: StepConfig = field(default_factory=StepConfig)
    chordwise: ChordwiseConfig = field(default_factory=ChordwiseConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    include_combined: bool = True
    #: Pesos do índice de sensibilidade. Chaves = nomes de métricas.
    sensitivity_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "CLmax": 0.25,
            "CLref": 0.20,
            "CDref": 0.20,
            "CL_CDref": 0.20,
            "CMref": 0.05,
            "alpha_stall": 0.10,
        }
    )
    #: Se ``True``, o índice agrega os defeitos pelo pior caso; senão, pela média.
    aggregate_worst_case: bool = False
    #: Perda [%] que define a tolerância de fabricação de cada defeito: a maior
    #: intensidade com perda menor que esta em cada métrica.
    tolerance_loss_percent: float = 2.0
    #: Antecipação de estol [°] e perda absoluta de CLmax admitidas na
    #: tolerância de fabricação ligada ao estol.
    tolerance_stall_deg: float = 1.0
    tolerance_clmax: float = 0.05
    #: Requisito padrão da taxa de aprovação do lote: cada métrica pode piorar
    #: até esta porcentagem em relação ao perfil ideal.
    #: Calcula a carga útil máxima (módulo 4) de cada caso e de cada amostra
    #: do lote, com a aeronave e a missão configuradas.
    payload_metric: bool = True
    #: Casos que não convergem são refeitos uma vez com passo de α pela metade,
    #: varredura nos dois sentidos e 50 % mais iterações.
    retry_failed: bool = True
    #: Reamostragens do bootstrap (intervalos de confiança da aprovação do
    #: lote e dos índices de Sobol). 0 desliga.
    bootstrap: int = 300
    #: Roda o perfil ideal com painelamentos diferentes para medir o ruído
    #: numérico do XFOIL; efeitos menores que ele são marcados.
    noise_check: bool = True
    #: Reynolds adicionais: perfil ideal, maior nível de cada defeito e o caso
    #: combinado são recalculados em cada um (ex.: decolagem e cruzeiro).
    extra_reynolds: List[float] = field(default_factory=list)
    yield_loss_percent: float = 5.0
    #: Requisitos absolutos (substituem o padrão): ``CLmax`` e ``CL_CDmax``
    #: mínimos, ``CDmin`` máximo. Vazio = usar ``yield_loss_percent``.
    requirements: Dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        w = self.waviness
        if not 0.0 <= w.le_sheeting_end < w.te_sheeting_start <= 1.0:
            raise ConfigError("construction.waviness: regiões chapeadas inconsistentes.")
        if self.roughness.n_levels < 1:
            raise ConfigError("construction.roughness.n_levels deve ser >= 1.")
        if self.leading_edge.surface not in ("upper", "lower", "both"):
            raise ConfigError("construction.leading_edge.surface inválido.")
        if not 0.0 < self.trailing_gap.ramp_length <= 0.5:
            raise ConfigError("construction.trailing_gap.ramp_length deve estar em (0, 0.5].")
        if self.waviness.bay_amplitude_cv < 0:
            raise ConfigError("construction.waviness.bay_amplitude_cv não pode ser negativo.")
        self.monte_carlo.validate()
        if self.step.surface not in ("upper", "lower", "both"):
            raise ConfigError("construction.step.surface inválido.")
        if self.chordwise.surface not in ("upper", "lower", "both"):
            raise ConfigError("construction.chordwise.surface inválido.")
        if not 0.0 < self.chordwise.x_min < self.chordwise.x_max < 1.0:
            raise ConfigError("construction.chordwise: x_min e x_max devem estar em (0, 1).")
        if not self.sensitivity_weights:
            raise ConfigError("construction: sensitivity_weights vazio.")


@dataclass
class RuntimeConfig:
    """Paralelismo, cache, caminhos e logging."""

    #: 0 = automático (``os.cpu_count() - 1``).
    n_workers: int = 0
    use_cache: bool = True
    cache_dir: str = "outputs/cache"
    inputs_dir: str = "inputs"
    outputs_dir: str = "outputs"
    log_level: str = "INFO"
    keep_temp_dirs: bool = False
    #: Move para uma subpasta os arquivos que falharam, para que a próxima
    #: execução não gaste tempo tentando analisá-los de novo.
    quarantine_failed: bool = True
    #: Subpasta de quarentena, criada dentro da própria pasta de entrada.
    quarantine_dirname: str = "_com_erro"
    #: Subpasta para onde vão as cópias duplicadas.
    duplicates_dirname: str = "_duplicados"

    def resolved_workers(self) -> int:
        """Número efetivo de processos paralelos."""
        if self.n_workers > 0:
            return self.n_workers
        return max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------------- #
# Desempenho de missão (decolagem e carga útil)
# --------------------------------------------------------------------------- #


@dataclass
class MotorConfig:
    r"""Motor elétrico *brushless*, pelo modelo de três constantes.

    O modelo clássico do motor de ímãs permanentes precisa de três números que
    todo fabricante publica e que qualquer bancada mede:

    .. math::

        I = \frac{V - \omega/K_v}{R_i}, \qquad
        Q = \frac{I - I_0}{K_v}

    A primeira equação diz que a corrente é o que sobra da tensão depois de
    descontar a força contraeletromotriz; a segunda, que o torque é
    proporcional à corrente útil. Juntas, elas fazem o motor **responder à
    carga**: hélice mais pesada derruba a rotação, sobe a corrente e sobe o
    torque, até o equilíbrio.

    Attributes:
        kv: Constante de velocidade [RPM/V].
        internal_resistance_ohm: Resistência interna do enrolamento.
        no_load_current_a: Corrente a vazio (perdas mecânicas e de ferro).
        power_limit_w: Limite de potência elétrica de entrada [W]. É a
            restrição de regulamento do AeroDesign; zero desativa.
        gear_ratio: Redução entre motor e hélice (1 = acionamento direto).
    """

    kv: float = 500.0
    internal_resistance_ohm: float = 0.045
    no_load_current_a: float = 1.5
    power_limit_w: float = 600.0
    gear_ratio: float = 1.0

    @property
    def kv_rad(self) -> float:
        """Constante de velocidade em rad/(s·V)."""
        return self.kv * 2.0 * math.pi / 60.0

    def validate(self) -> None:
        if self.kv <= 0:
            raise ConfigError("motor.kv deve ser positivo.")
        if self.internal_resistance_ohm <= 0:
            raise ConfigError("motor.internal_resistance_ohm deve ser positivo.")
        if self.no_load_current_a < 0:
            raise ConfigError("motor.no_load_current_a não pode ser negativa.")
        if self.gear_ratio <= 0:
            raise ConfigError("motor.gear_ratio deve ser positivo.")


@dataclass
class PropellerConfig:
    r"""Hélice de passo fixo, por coeficientes adimensionais.

    .. math::

        T = C_T\,\rho\,n^{2}D^{4}, \qquad P = C_P\,\rho\,n^{3}D^{5}

    com :math:`C_T` e :math:`C_P` caindo com a razão de avanço
    :math:`J = V/(nD)`. A forma da queda é a de uma hélice de passo fixo: o
    empuxo se anula quando a velocidade de voo alcança o passo geométrico
    multiplicado pela rotação.

    O **nível** dos coeficientes não é adivinhado: quando a tração estática
    medida em bancada é informada, :math:`C_{T0}` é calibrado para reproduzi-la
    exatamente no ponto de operação correspondente. O modelo fica com a forma
    da teoria e o nível da sua medição.

    Attributes:
        diameter_m: Diâmetro [m].
        pitch_m: Passo geométrico [m].
        ct_static: :math:`C_T` em :math:`J = 0`. Recalculado quando há tração
            estática medida.
        cp_static: :math:`C_P` em :math:`J = 0`.
        thrust_advance_factor: Razão entre o :math:`J` de empuxo nulo e o passo
            adimensional :math:`p/D`. Acima de 1 porque a pá continua tracionando
            um pouco além do passo geométrico.
        power_advance_factor: O mesmo para a potência.
        static_thrust_n: Tração estática medida [N], da hélice **isolada** na
            bancada. Zero desativa a calibração.
        static_rpm: Rotação medida junto com a tração estática. Quando
            informada, calibra também o :math:`C_P`.
        installed_efficiency: Fração da tração da hélice isolada que sobra
            depois de instalada no avião. A hélice na bancada trabalha em ar
            limpo; montada, ela sopra contra a fuselagem, a asa e a empenagem,
            e parte do que ela produz vira arrasto dessas superfícies em vez de
            empuxo líquido. Também há a distorção do escoamento que chega ao
            disco. Valores usuais: 0,85 a 0,92 em tratora; menos em propulsora,
            que engole a esteira da asa. Use 1,0 se a sua tração estática foi
            medida com a hélice **já montada** no avião — nesse caso a perda já
            está dentro da medida.
    """

    diameter_m: float = 0.5588
    pitch_m: float = 0.254
    ct_static: float = 0.105
    cp_static: float = 0.045
    thrust_advance_factor: float = 1.15
    power_advance_factor: float = 1.30
    static_thrust_n: float = 0.0
    static_rpm: float = 0.0
    installed_efficiency: float = 0.88
    #: Forma das curvas CT(J), CP(J): ``linear`` (padrão), ``bemt`` (elemento
    #: de pá) ou ``apc`` (tabela PER3 da APC em ``apc_file``).
    coefficients: str = "linear"
    blades: int = 2
    chord_scale: float = 1.0
    apc_file: str = ""
    #: Tabela da pá para a BEMT (``r/R, c/R, β [°]``); vazio = pá genérica.
    blade_file: str = ""
    #: Perfil da pá (nome NACA, .dat da pasta ou caminho) para as polares.
    blade_airfoil: str = ""
    #: Polares das seções na BEMT: ``generic``, ``neuralfoil`` ou ``xfoil``.
    section_polars: str = "generic"

    def validate(self) -> None:
        if self.section_polars not in ("generic", "neuralfoil", "xfoil"):
            raise ConfigError("propeller.section_polars deve ser generic, neuralfoil ou xfoil.")
        if self.coefficients not in ("linear", "bemt", "apc"):
            raise ConfigError("propeller.coefficients deve ser linear, bemt ou apc.")
        if self.coefficients == "apc" and not self.apc_file:
            raise ConfigError("propeller: escolha o arquivo PER3 da APC (ou outra forma das curvas).")
        if not 1 <= int(self.blades) <= 6:
            raise ConfigError("propeller.blades fora de 1 a 6.")
        if self.diameter_m <= 0:
            raise ConfigError("propeller.diameter_m deve ser positivo.")
        if self.pitch_m <= 0:
            raise ConfigError("propeller.pitch_m deve ser positivo.")
        if self.ct_static <= 0 or self.cp_static <= 0:
            raise ConfigError("propeller: coeficientes estáticos devem ser positivos.")
        if not 0 < self.installed_efficiency <= 1.5:
            raise ConfigError("propeller.installed_efficiency fora de (0, 1.5].")


@dataclass
class BatteryConfig:
    """Bateria de lítio-polímero.

    A tensão de uma LiPo cai ao longo da descarga, e com ela cai a rotação, a
    tração e a aceleração. Numa corrida de decolagem de poucos segundos o efeito
    é pequeno; numa missão inteira, não é — e ignorá-lo superestima o
    desempenho no fim do voo, que costuma ser onde ele importa.

    Attributes:
        cells: Número de células em série.
        capacity_mah: Capacidade nominal [mAh].
        internal_resistance_ohm: Resistência interna do pacote.
        initial_soc: Estado de carga inicial [%].
        voltage_curve: Pares ``[SOC %, tensão por célula]``, do vazio ao cheio.
            A curva padrão é a de uma LiPo típica a 25 °C.
    """

    cells: int = 6
    capacity_mah: float = 1500.0
    internal_resistance_ohm: float = 0.012
    initial_soc: float = 100.0
    voltage_curve: List[List[float]] = field(
        default_factory=lambda: [
            [0.0, 3.30], [10.0, 3.55], [20.0, 3.65], [30.0, 3.72],
            [40.0, 3.78], [50.0, 3.83], [60.0, 3.88], [70.0, 3.94],
            [80.0, 4.01], [90.0, 4.10], [100.0, 4.20],
        ]
    )

    @property
    def capacity_as(self) -> float:
        """Capacidade em ampère-segundo."""
        return self.capacity_mah * 3.6

    def validate(self) -> None:
        if self.cells < 1:
            raise ConfigError("battery.cells deve ser >= 1.")
        if self.capacity_mah <= 0:
            raise ConfigError("battery.capacity_mah deve ser positivo.")
        if self.internal_resistance_ohm < 0:
            raise ConfigError("battery.internal_resistance_ohm não pode ser negativa.")
        if not 0 < self.initial_soc <= 100:
            raise ConfigError("battery.initial_soc fora de (0, 100].")
        if len(self.voltage_curve) < 2:
            raise ConfigError("battery.voltage_curve precisa de ao menos dois pontos.")


@dataclass
class PropulsionConfig:
    """Conjunto motor-hélice.

    A tração cai com a velocidade porque a hélice perde ângulo de ataque
    efetivo à medida que o avião acelera. Ignorar essa queda superestima a
    aceleração no fim da corrida — justamente o trecho que mais contribui para
    a distância — e infla a carga útil calculada.

    Attributes:
        static_thrust_n: Tração estática :math:`T_0` [N], medida em bancada
            com o avião parado.
        zero_thrust_speed_ms: Velocidade em que a tração se anula [m/s].
            Corresponde aproximadamente ao passo geométrico da hélice
            multiplicado pela rotação.
        thrust_curve_csv: Caminho de um CSV com colunas ``V`` [m/s] e ``T``
            [N] medidas em bancada. Quando informado, tem precedência sobre o
            modelo quadrático.
        installed_efficiency: Fator sobre a tração para representar perdas de
            instalação (bloqueio da fuselagem, esteira sobre a asa).
    """

    static_thrust_n: float = 32.0
    zero_thrust_speed_ms: float = 28.0
    thrust_curve_csv: str = ""
    installed_efficiency: float = 1.0
    #: Tração real / prevista, medida em voo (Voo real); vale para todo modelo.
    flight_factor: float = 1.0
    #: ``quadratic``, ``table`` ou ``electric``.
    model: str = "quadratic"
    motor: MotorConfig = field(default_factory=MotorConfig)
    propeller: PropellerConfig = field(default_factory=PropellerConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)

    def validate(self) -> None:
        if not 0.2 <= self.flight_factor <= 2.0:
            raise ConfigError("propulsion.flight_factor fora de 0,2 a 2.")
        if self.model not in ("quadratic", "table", "electric"):
            raise ConfigError("propulsion.model inválido.")
        if self.model == "electric":
            self.motor.validate()
            self.propeller.validate()
            self.battery.validate()
        if self.static_thrust_n <= 0:
            raise ConfigError("propulsion.static_thrust_n deve ser positivo.")
        if self.zero_thrust_speed_ms <= 0:
            raise ConfigError("propulsion.zero_thrust_speed_ms deve ser positivo.")
        if not 0 < self.installed_efficiency <= 1.5:
            raise ConfigError("propulsion.installed_efficiency fora de (0, 1.5].")


@dataclass
class AircraftConfig:
    r"""Geometria, massa e arrasto da aeronave completa.

    O perfil analisado pelo XFOIL descreve **uma seção** da asa. Para chegar à
    aeronave é preciso somar três coisas que o cálculo 2D não tem: a perda de
    sustentação da asa finita, o arrasto induzido e o arrasto de tudo que não é
    asa (fuselagem, empenagem, trem de pouso, interferência).

    Attributes:
        wing_area_m2: Área alar de referência :math:`S` [m²].
        wing_span_m: Envergadura :math:`b` [m].
        empty_mass_kg: Massa do avião vazio, sem carga útil [kg].
        oswald_efficiency: Fator de Oswald :math:`e` do arrasto induzido.
        cd0_extra: Arrasto parasita de tudo exceto a asa, referido a ``S``.
        cl_3d_factor: Razão :math:`C_{L\max,\text{asa}} / c_{l\max,\text{perfil}}`.
            A asa finita nunca atinge o CLmax do perfil: a distribuição de
            sustentação não é uniforme e a seção mais carregada estola antes
            das demais. Valores típicos: 0,85–0,92.
        ground_alpha_deg: Ângulo de ataque da asa durante a corrida, fixado
            pela geometria do trem de pouso.
        rolling_friction: Coeficiente de atrito de rolamento :math:`\mu`.
            Grama alta 0,08; grama baixa 0,05; asfalto 0,03.
        wing_height_m: Altura da asa em relação ao solo durante a corrida [m],
            usada no efeito solo.
        ground_effect: Ativa o tratamento do efeito solo.
        max_pitch_deg: Atitude máxima admitida na rotação [graus]. Limita o
            ângulo de ataque efetivo e evita que a simulação "puxe" o avião para
            além do que ele aguenta.
        pitch_rate_deg_s: Taxa com que a atitude é levantada após a velocidade
            de rotação.
    """

    wing_area_m2: float = 0.90
    wing_span_m: float = 2.20
    empty_mass_kg: float = 3.00
    oswald_efficiency: float = 0.85
    cd0_extra: float = 0.030
    cl_3d_factor: float = 0.90
    ground_alpha_deg: float = 2.0
    rolling_friction: float = 0.05
    wing_height_m: float = 0.20
    ground_effect: bool = True
    #: Atitude máxima de arfagem durante a rotação [graus].
    max_pitch_deg: float = 12.0
    #: Velocidade com que o piloto levanta o nariz [graus/s].
    pitch_rate_deg_s: float = 8.0

    @property
    def aspect_ratio(self) -> float:
        """Alongamento :math:`AR = b^2 / S`."""
        return (self.wing_span_m ** 2) / self.wing_area_m2

    def validate(self) -> None:
        if self.wing_area_m2 <= 0:
            raise ConfigError("aircraft.wing_area_m2 deve ser positivo.")
        if self.wing_span_m <= 0:
            raise ConfigError("aircraft.wing_span_m deve ser positivo.")
        if self.empty_mass_kg <= 0:
            raise ConfigError("aircraft.empty_mass_kg deve ser positivo.")
        if not 0 < self.oswald_efficiency <= 1.0:
            raise ConfigError("aircraft.oswald_efficiency fora de (0, 1].")
        if self.cd0_extra < 0:
            raise ConfigError("aircraft.cd0_extra não pode ser negativo.")
        if not 0.5 <= self.cl_3d_factor <= 1.0:
            raise ConfigError("aircraft.cl_3d_factor fora de [0.5, 1.0].")
        if not 0 <= self.rolling_friction < 0.5:
            raise ConfigError("aircraft.rolling_friction fora de [0, 0.5).")
        if self.wing_height_m <= 0:
            raise ConfigError("aircraft.wing_height_m deve ser positivo.")
        if not 0 < self.max_pitch_deg <= 30:
            raise ConfigError("aircraft.max_pitch_deg fora de (0, 30].")
        if self.pitch_rate_deg_s <= 0:
            raise ConfigError("aircraft.pitch_rate_deg_s deve ser positivo.")


@dataclass
class MissionConfig:
    """Pista, atmosfera e critérios de aceitação da decolagem.

    Attributes:
        runway_length_m: Comprimento de pista disponível [m].
        safety_margin_m: Margem descontada da pista antes do cálculo.
        obstacle_height_m: Altura que a aeronave precisa alcançar **dentro** da
            pista [m]. É o critério de decolagem do AeroDesign, e é bem mais
            exigente que apenas rotacionar: uma carga que levanta o nariz no fim
            da pista e não sobe o obstáculo não decolou.
        time_step_s: Passo de tempo da integração da trajetória.
        altitude_m: Altitude-pressão do campo [m]. Entra pela densidade: a
            mesma aeronave decola bem mais longe em altitude.
        temperature_offset_c: Desvio da temperatura em relação à ISA [°C].
        headwind_ms: Componente de vento de proa [m/s].
        crosswind_ms: Componente de vento perpendicular à pista [m/s]. Em voo
            livre um vento constante não produz derrapagem — a aeronave apenas
            deriva em relação ao solo. Na corrida, sim: as rodas prendem a
            trajetória à pista e o vento lateral vira derrapagem de verdade.
        rotation_margin: Razão :math:`V_{LO}/V_{stall}`. Rotacionar exatamente
            na velocidade de estol não é voo; a margem usual é 1,10–1,20.
        climb_speed_factor: Razão :math:`V_2/V_{stall}` no segmento de subida.
        min_climb_rate_ms: Razão de subida mínima aceitável [m/s]. Impede que
            uma carga que decola dentro da pista, mas não sobe, seja aceita.
        max_payload_kg: Limite superior da busca de carga útil.
        payload_tolerance_kg: Precisão da bisseção.
        integration_steps: Número de passos da integração da corrida.
    """

    runway_length_m: float = 60.0
    safety_margin_m: float = 0.0
    #: Altura a transpor dentro da pista [m]. Zero exige apenas a rotação.
    obstacle_height_m: float = 0.9
    #: Passo de tempo da integração da trajetória [s].
    time_step_s: float = 0.01
    altitude_m: float = 600.0
    temperature_offset_c: float = 0.0
    headwind_ms: float = 0.0
    crosswind_ms: float = 0.0
    rotation_margin: float = 1.10
    climb_speed_factor: float = 1.20
    min_climb_rate_ms: float = 1.0
    max_payload_kg: float = 25.0
    payload_tolerance_kg: float = 0.005
    integration_steps: int = 400

    @property
    def usable_runway_m(self) -> float:
        """Pista efetivamente utilizável, já descontada a margem."""
        return max(0.0, self.runway_length_m - self.safety_margin_m)

    def validate(self) -> None:
        if self.runway_length_m <= 0:
            raise ConfigError("mission.runway_length_m deve ser positivo.")
        if self.usable_runway_m <= 0:
            raise ConfigError("mission.safety_margin_m consome toda a pista.")
        if self.rotation_margin < 1.0:
            raise ConfigError("mission.rotation_margin deve ser >= 1.0.")
        if self.climb_speed_factor < self.rotation_margin:
            raise ConfigError(
                "mission.climb_speed_factor deve ser >= rotation_margin."
            )
        if self.max_payload_kg <= 0:
            raise ConfigError("mission.max_payload_kg deve ser positivo.")
        if self.payload_tolerance_kg <= 0:
            raise ConfigError("mission.payload_tolerance_kg deve ser positivo.")
        if self.integration_steps < 20:
            raise ConfigError("mission.integration_steps deve ser >= 20.")
        if self.obstacle_height_m < 0:
            raise ConfigError("mission.obstacle_height_m não pode ser negativa.")
        if not 1e-4 <= self.time_step_s <= 0.1:
            raise ConfigError("mission.time_step_s fora de [1e-4, 0.1].")


@dataclass
class Analysis3DConfig:
    """Análise aerodinâmica da aeronave completa.

    Attributes:
        alpha_min: Início da varredura de ângulo de ataque [graus].
        alpha_max: Fim da varredura.
        alpha_step: Passo angular.
        velocity_ms: Velocidade de referência usada para o Reynolds local.
        kinematic_viscosity: Viscosidade cinemática do ar [m²/s].
        n_reynolds: Número de Reynolds distintos por perfil. Mais níveis
            captam melhor a variação ao longo da envergadura, ao custo de mais
            execuções do XFOIL.
        viscous: Acopla as polares do XFOIL faixa a faixa. Desativar deixa
            apenas o VLM, útil para conferência rápida da geometria.
        stall_margin: Fração do ``clmax`` local a partir da qual a faixa é
            considerada em risco de estol (0.05 = a 5 % do limite).
        elevator_min: Menor incidência do profundor admitida na trimagem [°].
        elevator_max: Maior incidência admitida [°].
        camber_correction: Dá ao método de vórtices a curvatura dos perfis,
            entrando como torção efetiva de ``-alpha_L0`` em cada faixa. Sem
            ela toda seção é tratada como placa plana e o CL de uma asa
            cambada sai baixo — 24 % baixo numa asa voadora de perfil
            refletido, num caso real conferido contra o XFLR5. Desligar só
            faz sentido para comparar com resultados antigos.
        trim_control: Comando que equilibra a aeronave em cada ângulo da
            polar. ``auto`` escolhe o de maior momento de arfagem, um nome
            escolhe aquele comando, e vazio deixa os comandos neutros. Com ele
            ligado a polar inteira passa a ser de **voo equilibrado**: CL,
            arrasto e distribuição já incluem a deflexão que o equilíbrio
            exige — o que muda de verdade o CLmax de uma asa voadora.
        beta_max_deg: Maior derrapagem da varredura látero-direcional [°].
            Zero desliga a varredura e deixa só as derivadas.
        beta_step_deg: Passo da varredura em derrapagem [°].
    """

    alpha_min: float = -4.0
    alpha_max: float = 16.0
    alpha_step: float = 1.0
    velocity_ms: float = 14.0
    kinematic_viscosity: float = 1.5e-5
    n_reynolds: int = 3
    viscous: bool = True
    #: Alturas em que a polar em efeito solo é resolvida, em múltiplos da
    #: altura da asa. A polar de ar livre completa o conjunto.
    ground_height_factors: List[float] = field(
        default_factory=lambda: [1.0, 2.0, 4.0]
    )
    stall_margin: float = 0.05
    elevator_min: float = -8.0
    elevator_max: float = 4.0
    camber_correction: bool = True
    #: Sustentação não linear: a torção de cada faixa é corrigida até o cl do
    #: VLM igualar o cl viscoso da polar no ângulo efetivo da seção (método
    #: de correção de ângulo de van Dam). Dá a curva de CL curvando perto do
    #: estol e o CLmax da asa com o estol se espalhando; desligado, o VLM é
    #: linear como o VLM2 do XFLR5.
    nonlinear_lift: bool = True
    #: Pós-estol das seções na sustentação não linear: ``viterna`` estende a
    #: polar do XFOIL além do clmax (Viterna e Corrigan), e a sustentação da
    #: seção cai depois do estol; ``patamar`` mantém o clmax (otimista).
    post_stall: str = "viterna"
    trim_control: str = ""
    #: Polares do XFOIL com o comando defletido (flape simples na dobradiça do
    #: comando) para as faixas com elevon, aileron ou flape: o clmax e o
    #: ângulo do pico seguem a deflexão de trimagem. Desligado, o comando
    #: entra só pelo VLM, como um ângulo equivalente.
    flap_polars: bool = True
    #: Etapas da análise completa que podem ser desligadas (Polar e
    #: estabilidade › Calculado junto com esta análise).
    lateral_derivatives: bool = True
    tail_wake: bool = True
    control_analysis: bool = True
    crosswind_check: bool = True
    beta_max_deg: float = 15.0
    beta_step_deg: float = 2.5
    #: Fuselagem no VLM: linha de dipolos de corpo esbelto que dá o upwash na
    #: raiz da asa e o sidewash na deriva (além do momento de Munk).
    fuselage_vlm: bool = False
    #: Iterações de alinhamento da esteira com o escoamento local (0 = esteira
    #: rígida na direção do escoamento livre, como no VLM2 do XFLR5).
    wake_relax: int = 0

    def alphas(self) -> List[float]:
        """Ângulos da varredura."""
        count = int(round((self.alpha_max - self.alpha_min) / self.alpha_step)) + 1
        return [self.alpha_min + i * self.alpha_step for i in range(max(2, count))]

    def validate(self) -> None:
        if self.alpha_max <= self.alpha_min:
            raise ConfigError("analysis3d.alpha_max deve ser maior que alpha_min.")
        if self.alpha_step <= 0:
            raise ConfigError("analysis3d.alpha_step deve ser positivo.")
        if (self.alpha_max - self.alpha_min) / self.alpha_step > 400:
            raise ConfigError("analysis3d: passo de alpha gera pontos demais.")
        if self.velocity_ms <= 0:
            raise ConfigError("analysis3d.velocity_ms deve ser positivo.")
        if self.kinematic_viscosity <= 0:
            raise ConfigError("analysis3d.kinematic_viscosity deve ser positivo.")
        if self.n_reynolds < 1:
            raise ConfigError("analysis3d.n_reynolds deve ser >= 1.")
        if not 0.0 <= self.stall_margin < 0.5:
            raise ConfigError("analysis3d.stall_margin fora de [0, 0.5).")
        if self.elevator_max <= self.elevator_min:
            raise ConfigError("analysis3d.elevator_max deve ser maior que elevator_min.")
        if self.post_stall not in ("viterna", "patamar"):
            raise ConfigError("analysis3d.post_stall deve ser 'viterna' ou 'patamar'.")
        if self.beta_max_deg < 0:
            raise ConfigError("analysis3d.beta_max_deg não pode ser negativo.")
        if self.beta_max_deg > 45:
            raise ConfigError(
                "analysis3d.beta_max_deg acima de 45° não descreve nada: o "
                "modelo é potencial e a deriva real já estolou muito antes."
            )
        if self.beta_step_deg <= 0:
            raise ConfigError("analysis3d.beta_step_deg deve ser positivo.")
        if not 0 <= int(self.wake_relax) <= 5:
            raise ConfigError("analysis3d.wake_relax deve estar entre 0 e 5.")


@dataclass
class ConfigurationOptimizerConfig:
    """Otimização automática da configuração da aeronave.

    O que se otimiza aqui não é o perfil — isso é o módulo 2 — e sim **como a
    asa é montada**: torções, cordas, envergadura e a incidência do profundor.
    São as variáveis que decidem a distribuição de sustentação e, com ela, o
    arrasto induzido e onde o estol começa.

    Attributes:
        enabled: Liga a otimização.
        optimize_twist: Inclui a torção de cada seção (exceto a raiz).
        optimize_chord: Inclui a corda de cada seção.
        optimize_span: Inclui um fator de escala da envergadura.
        optimize_elevator: Inclui a incidência do profundor.
        twist_range: Faixa de torção admitida [graus].
        chord_scale_range: Faixa do fator multiplicativo da corda.
        span_scale_range: Faixa do fator de escala da envergadura.
        max_span_m: Envergadura máxima permitida [m]. Zero desativa.
        max_area_m2: Área alar máxima permitida [m²]. Zero desativa.
        min_static_margin: Margem estática mínima aceitável.
        max_static_margin: Margem estática máxima aceitável.
        max_stall_position: Posição relativa máxima do início do estol
            (0 = raiz, 1 = ponta). O padrão exige que comece na metade
            interna da semienvergadura.
        objective: ``payload`` ou ``efficiency``.
        max_iterations: Gerações da evolução diferencial.
        population: Multiplicador do tamanho da população.
        alpha_step: Passo angular usado **durante** a busca. Maior que o da
            análise final, porque cada avaliação resolve a aeronave inteira.
        seed: Semente do gerador aleatório.
    """

    enabled: bool = False
    optimize_twist: bool = True
    optimize_chord: bool = True
    optimize_span: bool = False
    optimize_elevator: bool = True
    #: Variáveis da asa inteira: torção linear até a ponta (uma variável só),
    #: enflechamento, posição do CG e onde o elevon ou aileron começa.
    optimize_washout: bool = False
    optimize_sweep: bool = False
    optimize_cg: bool = False
    optimize_elevon: bool = False
    washout_range: List[float] = field(default_factory=lambda: [-5.0, 2.0])
    sweep_change_deg: float = 10.0
    cg_shift_m: float = 0.05
    elevon_start_range: List[float] = field(default_factory=lambda: [0.10, 0.70])
    #: Exige que o comando de trimagem equilibre a aeronave até o estol.
    require_trim: bool = False
    #: Exige o tempo para 30° de inclinação de Desempenho em voo.
    require_roll: bool = False
    #: Cada candidato leva a massa (e o CG) que a geometria dele pede.
    update_mass: bool = False
    #: Busca em malha leve e sem efeito solo; o vencedor e a aeronave de
    #: partida são comparados depois na análise completa.
    fast_search: bool = False

    twist_range: List[float] = field(default_factory=lambda: [-6.0, 2.0])
    chord_scale_range: List[float] = field(default_factory=lambda: [0.75, 1.30])
    span_scale_range: List[float] = field(default_factory=lambda: [0.90, 1.10])

    max_span_m: float = 2.50
    max_area_m2: float = 0.0
    min_static_margin: float = 0.05
    max_static_margin: float = 0.25
    max_stall_position: float = 0.55
    #: Exige que a aeronave rode na decolagem com a carga que leva. O mínimo é
    #: ``flight.rotation_accel_deg_s2``.
    check_rotation: bool = True

    objective: str = "payload"
    max_iterations: int = 25
    population: int = 8
    alpha_step: float = 2.0
    seed: int = 20260818
    #: Pontuação da competição (objetivo ``score``). Variáveis: ``carga``
    #: [kg], ``vazia`` [kg], ``total`` [kg], ``envergadura`` [m], ``area``
    #: [m²], ``margem``, ``clmax``, ``ld`` (CL/CD máx.), ``estol`` (posição
    #: relativa) e ``v_estol`` [m/s]. Funções: min, max, abs, sqrt, log, exp.
    score_expression: str = "carga"
    #: Guarda todas as avaliações e monta a frente de Pareto carga útil ×
    #: margem estática × envergadura.
    pareto: bool = True
    #: ``de``: evolução diferencial no mérito escalar; ``nsga2``: NSGA-II
    #: multiobjetivo (carga útil ↑, margem ↑, envergadura ↓) com dominância
    #: restrita; o melhor mérito viável da frente final sai como resultado.
    algorithm: str = "de"
    #: Pré-triagem por modelo substituto (RBF sobre as avaliações já feitas):
    #: candidatos claramente piores que a mediana não rodam o VLM.
    surrogate: bool = True
    #: Processos em paralelo na busca (0 = os da execução, ``runtime.n_workers``).
    workers: int = 0

    def validate(self) -> None:
        if self.workers < 0:
            raise ConfigError("configuration_optimizer.workers não pode ser negativo.")
        if self.algorithm not in ("de", "nsga2"):
            raise ConfigError("configuration_optimizer.algorithm deve ser de ou nsga2.")
        if self.objective == "score":
            from core.score_expr import check_expression

            check_expression(self.score_expression)
        if self.objective not in ("payload", "efficiency", "score"):
            raise ConfigError("configuration_optimizer.objective inválido.")
        if len(self.twist_range) != 2 or self.twist_range[0] >= self.twist_range[1]:
            raise ConfigError("configuration_optimizer.twist_range inválido.")
        if (
            len(self.chord_scale_range) != 2
            or self.chord_scale_range[0] <= 0
            or self.chord_scale_range[0] >= self.chord_scale_range[1]
        ):
            raise ConfigError("configuration_optimizer.chord_scale_range inválido.")
        if len(self.washout_range) != 2 or self.washout_range[0] >= self.washout_range[1]:
            raise ConfigError("configuration_optimizer.washout_range inválido.")
        if not 0 < self.sweep_change_deg <= 40 or not 0 < self.cg_shift_m <= 1:
            raise ConfigError("configuration_optimizer: mudança de enflechamento (até 40°) ou de CG (até 1 m) inválida.")
        if len(self.elevon_start_range) != 2 or not 0 <= self.elevon_start_range[0] < self.elevon_start_range[1] <= 0.9:
            raise ConfigError("configuration_optimizer.elevon_start_range inválido.")
        if self.max_static_margin <= self.min_static_margin:
            raise ConfigError(
                "configuration_optimizer.max_static_margin deve superar o mínimo."
            )
        if not 0.0 < self.max_stall_position <= 1.0:
            raise ConfigError(
                "configuration_optimizer.max_stall_position fora de (0, 1]."
            )
        if self.max_iterations < 1 or self.population < 1:
            raise ConfigError("configuration_optimizer: orçamento de busca inválido.")
        if self.alpha_step <= 0:
            raise ConfigError("configuration_optimizer.alpha_step deve ser positivo.")


@dataclass
class WingletConfig:
    """Otimizador e gerador de winglets e endplates (módulo 5).

    Attributes:
        objective: ``cdi`` (menor arrasto induzido no CL de projeto), ``cl``
            (maior CL no α de projeto), ``cl_cd`` (maior CL/CD no CL de
            projeto), ``cn_beta`` (maior estabilidade direcional), ``cl_beta``
            (maior efeito diedro, Cl_beta mais negativo), ``cy_beta`` (maior
            força lateral com a derrapagem) ou ``lateral`` (soma ponderada dos
            três últimos).
        lateral_weights: Pesos de Cn_beta, Cl_beta e Cy_beta no objetivo
            ``lateral``.
        layouts: Configurações testadas: ``up`` (acima da asa), ``down``
            (abaixo) e ``both`` (as duas).
        families: ``winglet`` (inclinação para fora livre, ``cant_range``) e/ou
            ``endplate`` (perpendicular ao plano da asa na ponta).
        design_cl: CL de projeto onde arrasto e CL/CD são comparados.
        design_alpha: α de projeto para o objetivo ``cl`` [graus].
        airfoil: Perfil do winglet (NACA de 4 dígitos é gerado se não houver
            arquivo).
        height_range: Altura do winglet superior, ao longo dele [m].
        lower_ratio_range: Altura do inferior / superior, no ``both``.
        root_chord_range: Corda na base / corda da ponta da asa.
        taper_range: Corda do topo / corda da base do winglet.
        sweep_range: Enflechamento do bordo de ataque [graus].
        cant_range: Inclinação para fora a partir da vertical [graus].
        toe_range: Ângulo de *toe-out* (bordo de ataque para fora) [graus].
        x_position_range: Posição da base na corda da ponta: 0 alinha os bordos
            de ataque, 1 alinha os bordos de fuga.
        max_span_m: Envergadura total máxima, contando o winglet inclinado [m].
            Zero desativa.
        max_height_up_m: Altura vertical máxima acima da ponta [m]. Zero desativa.
        max_height_down_m: Altura vertical máxima abaixo da ponta [m]. Zero desativa.
        max_cd_increase: Aumento máximo de CD no CL de projeto nos objetivos
            que não são de arrasto (fração). Zero desativa.
        max_rbm_increase: Aumento máximo do momento fletor na raiz (fração).
            Zero desativa.
        min_cn_beta: Cn_beta mínimo nos objetivos laterais [1/rad]. O padrão
            (zero) exige estabilidade direcional; −1 ou menos desativa.
        max_cl_beta: Cl_beta máximo nos objetivos laterais [1/rad]. O padrão
            (zero) exige efeito diedro estável; 1 ou mais desativa.
        samples: Formatos sorteados (hipercubo latino).
        refine_iterations: Avaliações da busca local em cada um dos melhores.
        refine_top: Quantos dos melhores sorteados são refinados.
        n_span: Faixas do winglet.
        seed: Semente.
    """

    objective: str = "cdi"
    lateral_weights: List[float] = field(default_factory=lambda: [1.0, 1.0, 0.5])
    layouts: List[str] = field(default_factory=lambda: ["up", "down", "both"])
    families: List[str] = field(default_factory=lambda: ["winglet"])
    design_cl: float = 0.8
    design_alpha: float = 6.0
    airfoil: str = "NACA0009"
    height_range: List[float] = field(default_factory=lambda: [0.04, 0.20])
    lower_ratio_range: List[float] = field(default_factory=lambda: [0.3, 1.0])
    root_chord_range: List[float] = field(default_factory=lambda: [0.4, 1.0])
    taper_range: List[float] = field(default_factory=lambda: [0.3, 1.0])
    sweep_range: List[float] = field(default_factory=lambda: [0.0, 40.0])
    cant_range: List[float] = field(default_factory=lambda: [0.0, 45.0])
    toe_range: List[float] = field(default_factory=lambda: [-4.0, 4.0])
    x_position_range: List[float] = field(default_factory=lambda: [0.0, 1.0])
    max_span_m: float = 0.0
    max_height_up_m: float = 0.0
    max_height_down_m: float = 0.0
    max_cd_increase: float = 0.03
    max_rbm_increase: float = 0.0
    min_cn_beta: float = 0.0
    max_cl_beta: float = 0.0
    samples: int = 250
    refine_iterations: int = 40
    refine_top: int = 3
    n_span: int = 6
    seed: int = 20261213

    OBJECTIVES = ("cdi", "cl", "cl_cd", "cn_beta", "cl_beta", "cy_beta", "lateral")

    def validate(self) -> None:
        if self.objective not in self.OBJECTIVES:
            raise ConfigError(f"winglet.objective inválido ({self.objective}).")
        if not self.layouts or any(x not in ("up", "down", "both") for x in self.layouts):
            raise ConfigError("winglet.layouts deve conter up, down e/ou both.")
        if not self.families or any(x not in ("winglet", "endplate") for x in self.families):
            raise ConfigError("winglet.families deve conter winglet e/ou endplate.")
        for name in ("height_range", "lower_ratio_range", "root_chord_range", "taper_range",
                     "sweep_range", "cant_range", "toe_range", "x_position_range"):
            value = getattr(self, name)
            if len(value) != 2 or value[0] > value[1]:
                raise ConfigError(f"winglet.{name} inválido.")
        if self.height_range[0] <= 0 or self.root_chord_range[0] <= 0 or self.taper_range[0] <= 0:
            raise ConfigError("winglet: altura e cordas devem ser positivas.")
        if not 0.0 <= self.x_position_range[0] <= self.x_position_range[1] <= 1.0:
            raise ConfigError("winglet.x_position_range deve ficar em [0, 1].")
        if self.cant_range[0] < -30 or self.cant_range[1] > 80:
            raise ConfigError("winglet.cant_range deve ficar em [-30°, 80°].")
        if len(self.lateral_weights) != 3 or min(self.lateral_weights) < 0:
            raise ConfigError("winglet.lateral_weights: três pesos não negativos.")
        if self.samples < 1 or self.refine_iterations < 0 or self.refine_top < 0 or self.n_span < 2:
            raise ConfigError("winglet: orçamento de busca inválido.")


@dataclass
class SlipstreamConfig:
    """Esteira da hélice sobre a aeronave (disco atuador).

    Attributes:
        enabled: Inclui a esteira na polar 3D (Polar e estabilidade e tudo
            que a usa).
        x_m, y_m, z_m: Centro do disco [m] (x negativo = à frente do bordo
            de ataque da raiz, na origem da aeronave).
        diameter_m: Diâmetro [m]; zero usa o da hélice do modelo elétrico.
        thrust_n: Tração por hélice [N] na velocidade da análise; zero usa o
            modelo de propulsão.
        speed_ms: Velocidade da condição analisada na aba da hélice [m/s]; a
            polar usa a velocidade de referência da análise 3D.
        rpm: Rotação [rpm] para o swirl; zero usa o modelo elétrico, se houver.
        rotation: ``horário`` ou ``anti-horário``, visto de trás.
        swirl: Considera a rotação da esteira.
        count: 1 (hélice única) ou 2 (bimotor espelhado em y).
        counter_rotating: No bimotor, hélices girando em sentidos opostos.
        model: ``disco`` (disco atuador uniforme) ou ``bemt`` (velocidade
            induzida e swirl com a distribuição radial da BEMT da hélice).
    """

    enabled: bool = False
    x_m: float = -0.20
    y_m: float = 0.0
    z_m: float = 0.0
    diameter_m: float = 0.0
    thrust_n: float = 0.0
    speed_ms: float = 10.0
    rpm: float = 0.0
    rotation: str = "horário"
    swirl: bool = True
    count: int = 1
    counter_rotating: bool = False
    model: str = "disco"
    #: Eixo da esteira curvando com α/β e descendo com o downwash da asa.
    curved: bool = True
    #: Força normal da hélice em α e β (soma em CL e desestabiliza Cm/Cn).
    normal_force: bool = True

    def validate(self) -> None:
        if self.model not in ("disco", "bemt"):
            raise ConfigError("slipstream.model deve ser 'disco' ou 'bemt'.")
        if self.rotation not in ("horário", "anti-horário"):
            raise ConfigError("slipstream.rotation deve ser 'horário' ou 'anti-horário'.")
        if self.count not in (1, 2):
            raise ConfigError("slipstream.count deve ser 1 ou 2.")
        if self.diameter_m < 0 or self.thrust_n < 0 or self.rpm < 0:
            raise ConfigError("slipstream: diâmetro, tração e rpm não podem ser negativos.")
        if self.speed_ms <= 0:
            raise ConfigError("slipstream.speed_ms deve ser positivo.")


@dataclass
class DragItemConfig:
    """Um componente do arrasto parasita.

    ``kind``: ``roda`` (a = diâmetro, b = largura), ``perna`` (trem: a =
    comprimento, b = espessura frontal), ``cilindro`` (a = comprimento, b =
    diâmetro, eixo perpendicular ao escoamento), ``carenagem`` (a = comprimento,
    b = diâmetro, corpo alinhado), ``placa`` (a × b frontal) ou ``livre``
    (``cd_area`` em m² direto). ``cd`` > 0 substitui o coeficiente típico.
    """

    name: str = "item"
    kind: str = "livre"
    a_m: float = 0.0
    b_m: float = 0.0
    count: int = 1
    cd: float = 0.0
    cd_area_m2: float = 0.0


@dataclass
class DragConfig:
    """Arrasto parasita por componentes (build-up).

    Attributes:
        enabled: Usa o build-up no lugar do arrasto parasita da fuselagem
            (``skin_friction`` + ``extra_cd0``) na polar 3D.
        transition: Fração laminar do comprimento da fuselagem (0 = toda
            turbulenta).
        roughness_um: Rugosidade equivalente da superfície [µm] (Raymer:
            tinta lisa 10, compensado/entelado 20–30).
        fuselage_interference: Fator de interferência da fuselagem (Q).
        interference_pct: Interferência e frestas sobre a soma [%].
        protuberance_pct: Protuberâncias não listadas (chifres, pushrods,
            parafusos) sobre a soma [%].
        items: Componentes (trem, rodas, motor, etc.).
        include_fuselage: Conta o arrasto parasita da fuselagem. Desligado,
            a polar 3D fica sem ele: sem build-up, o CD0 parasita é zero (asa e
            empenagem só com induzido e arrasto de perfil); com build-up, entram
            só os componentes da lista.
    """

    enabled: bool = False
    include_fuselage: bool = True
    #: CD0 a mais (ou a menos) medido em voo real, somado ao parasita.
    flight_cd0: float = 0.0
    transition: float = 0.1
    roughness_um: float = 20.0
    fuselage_interference: float = 1.0
    interference_pct: float = 5.0
    protuberance_pct: float = 5.0
    items: List[DragItemConfig] = field(default_factory=lambda: [
        DragItemConfig("roda do trem principal", "roda", 0.065, 0.025, 2),
        DragItemConfig("perna do trem principal", "perna", 0.15, 0.004, 2),
        DragItemConfig("bequilha", "roda", 0.045, 0.018, 1),
        DragItemConfig("motor e spinner expostos", "livre", cd_area_m2=0.0006),
    ])

    def validate(self) -> None:
        if not -0.05 <= self.flight_cd0 <= 0.2:
            raise ConfigError("drag.flight_cd0 fora de −0,05 a 0,2.")
        if not 0 <= self.transition <= 1:
            raise ConfigError("drag.transition fora de [0, 1].")
        if self.roughness_um < 0 or self.interference_pct < 0 or self.protuberance_pct < 0:
            raise ConfigError("drag: rugosidade e porcentagens não podem ser negativas.")
        if self.fuselage_interference <= 0:
            raise ConfigError("drag.fuselage_interference deve ser positivo.")
        kinds = ("roda", "perna", "cilindro", "carenagem", "placa", "livre")
        for item in self.items:
            kind = item["kind"] if isinstance(item, dict) else item.kind
            if kind not in kinds:
                raise ConfigError(f"drag.items: tipo '{kind}' inválido ({', '.join(kinds)}).")


@dataclass
class HingeConfig:
    """Momento de charneira e torque de servo.

    Attributes:
        speed_ms: Velocidade de dimensionamento [m/s]; zero usa VD da aba
            Desempenho em voo (ou 1,25 × a de referência).
        alpha_min_deg, alpha_max_deg: Faixa de ângulo de ataque varrida.
        viscous_factor: Fator sobre o Ch do VLM (potencial). 1 é conservador;
            medições em perfis finos a baixo Reynolds ficam em 0,6–0,9.
        safety_factor: Fator de segurança do torque do servo.
        linkage_ratio: Braço do servo / braço do horn (1 = iguais).
    """

    speed_ms: float = 0.0
    alpha_min_deg: float = -4.0
    alpha_max_deg: float = 14.0
    viscous_factor: float = 1.0
    safety_factor: float = 1.5
    linkage_ratio: float = 1.0

    def validate(self) -> None:
        if self.alpha_max_deg <= self.alpha_min_deg:
            raise ConfigError("hinge: alpha_max deve ser maior que alpha_min.")
        if self.viscous_factor <= 0 or self.safety_factor <= 0 or self.linkage_ratio <= 0:
            raise ConfigError("hinge: fatores devem ser positivos.")
        if self.speed_ms < 0:
            raise ConfigError("hinge.speed_ms não pode ser negativo.")


@dataclass
class StallConfig:
    """Progressão do estol pelo método da seção crítica (aba 9).

    Attributes:
        velocity_ms: Velocidade do Reynolds local [m/s]. Zero usa a da aba 5.
            O estol acontece em velocidade baixa: usar a de estol/decolagem
            dá clmax mais realistas.
        clmax_factor: Fator sobre o clmax 2D da seção (1 = o do XFOIL).
        include_tail: Analisa também o profundor.
        ground_effect: Resolve em efeito solo.
        ground_height_m: Altura da origem da aeronave ao solo [m].
        nonlinear: Faz a progressão não linear depois do início.
        sweep_start_deg: Início da varredura não linear [°].
        sweep_beyond_deg: Quantos graus além do início linear varrer.
        sweep_step_deg: Passo [°].
        washout_study: Roda o estudo de washout.
        washout_max_deg: Maior torção na ponta estudada [°] (negativa).
        washout_step_deg: Passo [°].
        target_aileron_margin_deg: Quanto depois do início o aileron deve
            estolar para o washout ser sugerido [°].
    """

    velocity_ms: float = 0.0
    clmax_factor: float = 1.0
    include_tail: bool = False
    ground_effect: bool = False
    ground_height_m: float = 0.2
    nonlinear: bool = True
    sweep_start_deg: float = 0.0
    sweep_beyond_deg: float = 8.0
    sweep_step_deg: float = 0.5
    washout_study: bool = True
    washout_max_deg: float = -6.0
    washout_step_deg: float = 1.0
    target_aileron_margin_deg: float = 2.0
    #: Resolve o estol com a aeronave trimada pelo comando da análise completa
    #: (essencial em asa voadora: o elevon de trimagem muda a carga e o clmax).
    trimmed: bool = True

    def validate(self) -> None:
        if self.velocity_ms < 0:
            raise ConfigError("stall.velocity_ms não pode ser negativa.")
        if not 0.3 <= self.clmax_factor <= 1.2:
            raise ConfigError("stall.clmax_factor deve ficar em [0,3; 1,2].")
        if self.sweep_step_deg <= 0 or self.sweep_beyond_deg <= 0:
            raise ConfigError("stall: passo e alcance da varredura devem ser positivos.")
        if self.washout_step_deg <= 0:
            raise ConfigError("stall.washout_step_deg deve ser positivo.")
        if self.ground_effect and self.ground_height_m <= 0:
            raise ConfigError("stall.ground_height_m deve ser positiva.")


@dataclass
class MassItemConfig:
    """Um item da planilha de massas.

    Attributes:
        name: Nome do item.
        mass_kg: Massa [kg].
        x_m: Posição longitudinal do CG do item, no eixo da aeronave [m].
        z_m: Posição vertical [m].
        payload: Faz parte da carga útil (entra só na condição carregada).
    """

    name: str = "item"
    mass_kg: float = 0.0
    x_m: float = 0.0
    z_m: float = 0.0
    payload: bool = False


@dataclass
class FlightConfig:
    """Desempenho em voo, diagrama V-n, estabilidade dinâmica, controle e
    peso e balanceamento (Aeronave 3D › Desempenho e as subabas que dependem dela).

    Attributes:
        items: Planilha de massas. Vazia usa a massa vazia da aeronave no CG
            dela e a carga útil em ``payload_x_m``.
        payload_kg: Carga útil da condição carregada [kg]. Zero usa a máxima
            calculada na análise completa, quando houver.
        payload_x_m: Posição da carga útil quando ``items`` não a define [m].
            Zero usa o CG da aeronave.
        payload_z_m: Altura da carga útil [m].
        inertia_kgm2: Ixx, Iyy, Izz [kg·m²]; zero estima pelos raios de giração.
        gyration_radii: Raios de giração adimensionais (Rx, Ry, Rz) de Roskam:
            Ixx = m (b·Rx/2)², Iyy = m (L·Ry/2)², Izz = m ((b+L)/2·Rz/2)².
        fuselage_length_m: Comprimento total L para as inércias; zero estima
            pela posição da cauda.
        min_static_margin: Margem estática mínima (limite traseiro do CG).
        cruise_speed_ms: Velocidade de cruzeiro (dinâmica, V-n); zero usa a de
            máxima eficiência, no mínimo 1,3 Vs.
        n_max: Fator de carga limite positivo.
        n_min: Fator de carga limite negativo.
        vd_factor: VD = fator × VC.
        gust_vc_ms: Rajada de projeto em VC [m/s] (FAR 23: 15,24).
        gust_vd_ms: Rajada de projeto em VD [m/s] (FAR 23: 7,62).
        cl_min: CL mínimo (voo invertido); zero usa −0,6 CLmax.
        ceiling_max_m: Maior altitude da busca de teto [m].
        service_climb_ms: Razão de subida que define o teto de serviço [m/s].
        landing_friction: Atrito na corrida de pouso (sem freio ≈ 0,05–0,1).
        approach_factor: V de aproximação / Vs.
        touchdown_factor: V de toque / Vs.
        landing_obstacle_m: Obstáculo a livrar na aproximação [m].
        main_gear_x_m: Posição x do contato do trem principal [m]; zero usa
            o CG + 0,15 corda média.
        thrust_line_z_m: Altura da linha de tração [m].
        rotation_accel_deg_s2: Aceleração angular mínima na rotação [°/s²].
        roll_time_30_s: Tempo máximo para inclinar 30° [s] (MIL-F-8785C
            classe I, nível 1: 1,3 s).
    """

    items: List[MassItemConfig] = field(default_factory=list)
    payload_kg: float = 0.0
    payload_x_m: float = 0.0
    payload_z_m: float = 0.0
    inertia_kgm2: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gyration_radii: List[float] = field(default_factory=lambda: [0.25, 0.38, 0.39])
    fuselage_length_m: float = 0.0
    min_static_margin: float = 0.05
    cruise_speed_ms: float = 0.0
    n_max: float = 2.5
    n_min: float = -1.0
    vd_factor: float = 1.25
    gust_vc_ms: float = 15.24
    gust_vd_ms: float = 7.62
    cl_min: float = 0.0
    ceiling_max_m: float = 4000.0
    service_climb_ms: float = 0.5
    landing_friction: float = 0.08
    approach_factor: float = 1.3
    touchdown_factor: float = 1.15
    landing_obstacle_m: float = 0.0
    main_gear_x_m: float = 0.0
    thrust_line_z_m: float = 0.0
    rotation_accel_deg_s2: float = 10.0
    roll_time_30_s: float = 1.3

    def validate(self) -> None:
        if self.n_max <= 1.0 or self.n_min > 0:
            raise ConfigError("flight: n_max deve ser > 1 e n_min ≤ 0.")
        if self.vd_factor < 1.0:
            raise ConfigError("flight.vd_factor deve ser ≥ 1.")
        if len(self.inertia_kgm2) != 3 or len(self.gyration_radii) != 3:
            raise ConfigError("flight: inércias e raios de giração têm três valores.")
        if min(self.gyration_radii) <= 0:
            raise ConfigError("flight.gyration_radii devem ser positivos.")
        if self.approach_factor <= 1.0 or self.touchdown_factor <= 1.0:
            raise ConfigError("flight: fatores de aproximação e toque devem ser > 1.")
        for it in self.items:
            get = it.get if isinstance(it, dict) else (lambda k, d=None, it=it: getattr(it, k, d))
            if float(get("mass_kg", 0.0)) < 0:
                raise ConfigError(f"flight.items: massa negativa em '{get('name', 'item')}'.")


@dataclass
class Studies3DConfig:
    """Estudos sobre a aeronave 3D (convergência do VLM, aeroelasticidade,
    robustez, vista 3D/exportação e CFD 3D)."""

    vlm_alpha: float = 4.0
    vlm_ratio: float = 2.0
    #: Polares do XFLR5 (ou tabelas alpha/CL/CD/Cm) sobrepostas à polar 3D.
    xflr_files: List[str] = field(default_factory=list)
    ae_speed_ms: float = 0.0              # 0 = velocidade de cruzeiro (Voo) ou a da análise 3D
    ae_load_factor: float = 1.0
    ae_mass_kg: float = 0.0               # 0 = vazia + carga útil da última análise
    ae_ei_root: float = 0.0               # 0 = da longarina dimensionada (Estrutura)
    ae_gj_root: float = 0.0
    ae_elastic_axis: float = 0.30
    ae_section_cm: float = -0.05
    ae_exponent: float = 3.0
    ae_wing_mass_kg: float = 0.0
    #: Flutter flexão-torção (p-k) junto da aeroelasticidade estática.
    fl_enabled: bool = True
    fl_cg_chord: float = 0.40            # CG da seção da asa [fração da corda]
    fl_gyration: float = 0.5             # raio de giração em torno do eixo elástico [semicordas]
    fl_v_max: float = 0.0                # 0 = 2,5×VD
    fl_n_bending: int = 3                # modos de flexão da viga (EF)
    fl_n_torsion: int = 2                # modos de torção da viga (EF)
    mc_samples: int = 200
    mc_sigma_cg: float = 0.005
    mc_sigma_mass: float = 0.10
    mc_sigma_cd0: float = 0.003
    mc_sigma_cl: float = 0.04
    mc_payload: bool = True
    mc_target_kg: float = 0.0
    mc_seed: int = 7
    mc_vlm: bool = True                  # trim pelo VLM em cada amostra (profundor, carga na EH, CD trimado)
    mc_sigma_tail_inc: float = 0.0       # σ da incidência de montagem do profundor [°]
    view_alpha: float = 4.0
    view_wake: bool = True
    view_color: str = "dcp"               # dcp | cl | nenhum
    dxf_ribs: int = 0
    dxf_spar_x: float = 0.25
    dxf_spar_w_mm: float = 10.0
    dxf_spar_h_mm: float = 0.0
    stl_fuselage: bool = True
    cfd3d_speed_ms: float = 0.0           # 0 = velocidade da análise 3D
    cfd3d_alphas: List[float] = field(default_factory=lambda: [0.0, 4.0, 8.0])
    cfd3d_cells_per_chord: float = 2.0
    cfd3d_level_min: int = 3
    cfd3d_level_max: int = 4
    cfd3d_layers: int = 3
    cfd3d_iterations: int = 1500
    cfd3d_procs: int = 1
    cfd3d_beta: float = 0.0                # derrapagem [°] (≠ 0: modelo inteiro)
    cfd3d_target_yplus: float = 30.0       # 0 = camadas por espessura relativa
    cfd3d_wake_level: int = 3
    cfd3d_ramp: int = 300
    cfd3d_continuation: bool = True
    cfd3d_start_alpha: float = 2.0
    cfd3d_retry: bool = True
    cfd3d_sample_cp: bool = True
    cfd3d_compare_panels: bool = True
    cfd3d_gci: bool = False
    cfd3d_gci_alpha: float = 4.0
    #: Método de painéis 3D com espessura.
    pan_alphas: List[float] = field(default_factory=lambda: [0.0, 4.0, 8.0])
    pan_chord: int = 12                    # painéis por face na corda
    pan_span_factor: float = 1.0           # × faixas da superfície na envergadura
    pan_fuselage: bool = False
    pan_viscous: bool = True               # acoplamento com as polares 2D (perfil, estol)
    #: Simulação 6-DOF de decolagem e pouso.
    sim_mode: str = "decolagem"            # decolagem | pouso | ambos
    sim_payload_kg: float = -1.0           # < 0 = a carga útil da última análise
    sim_vr_factor: float = 1.10
    sim_theta_rotation_deg: float = 10.0
    sim_rotation_rate_deg_s: float = 12.0
    sim_theta_climb_deg: float = 8.0
    sim_target_height_m: float = 5.0
    sim_crosswind_ms: float = 0.0
    sim_gust_ms: float = 0.0
    sim_gust_start_s: float = 2.0
    sim_gust_length_s: float = 1.0
    sim_gear: str = "triciclo"
    sim_pilot: str = "adaptativo"       # adaptativo (inversão dinâmica) | fixo (PID)
    sim_gear_height_m: float = 0.12
    sim_gear_track_m: float = 0.0
    sim_third_wheel_x_m: float = 0.0       # 0 = estimado
    sim_approach_height_m: float = 10.0
    sim_glide_deg: float = 4.0
    sim_flare_height_m: float = 0.8

    def validate(self) -> None:
        if self.vlm_ratio <= 1.05:
            raise ConfigError("studies3d.vlm_ratio deve ser maior que 1.")
        if self.ae_load_factor <= 0:
            raise ConfigError("studies3d.ae_load_factor deve ser positivo.")
        if not 0.0 < self.ae_elastic_axis < 1.0:
            raise ConfigError("studies3d.ae_elastic_axis fora de (0, 1).")
        if self.mc_samples < 10 or self.mc_samples > 20000:
            raise ConfigError("studies3d.mc_samples fora de 10 a 20000.")
        if min(self.mc_sigma_cg, self.mc_sigma_mass, self.mc_sigma_cd0, self.mc_sigma_cl) < 0:
            raise ConfigError("studies3d: incertezas não podem ser negativas.")
        if self.sim_mode not in ("decolagem", "pouso", "ambos"):
            raise ConfigError("studies3d.sim_mode deve ser decolagem, pouso ou ambos.")
        if self.sim_pilot not in ("adaptativo", "fixo"):
            raise ConfigError("studies3d.sim_pilot deve ser adaptativo ou fixo.")
        if self.sim_gear not in ("triciclo", "convencional"):
            raise ConfigError("studies3d.sim_gear deve ser triciclo ou convencional.")
        if self.sim_gear_height_m <= 0:
            raise ConfigError("studies3d.sim_gear_height_m deve ser positivo.")
        if self.cfd3d_level_max < self.cfd3d_level_min:
            raise ConfigError("studies3d: nível de refino máximo menor que o mínimo.")


@dataclass
class ControlSizingConfig:
    """Dimensionamento das superfícies de comando.

    Attributes:
        aileron, elevator, rudder: Quais comandos dimensionar.
        pitch_roll: Quem arfa e rola: vazio escolhe pela aeronave (elevon sem
            empenagem horizontal), ``separados`` ou ``elevon``.
        elevon_y0_min, elevon_y0_max: Onde o elevon pode começar (fração da
            semienvergadura); ele termina na mesma faixa do aileron.
        flap_min, flap_max: Faixa da corda móvel (fração da corda).
        deflection_min, deflection_max: Faixa do curso [°].
        aileron_y0_min, aileron_y0_max: Onde o aileron pode começar (fração
            da semienvergadura).
        aileron_y1_min, aileron_y1_max: Onde ele pode terminar.
        tail_free_span: Deixa profundor e leme não ocuparem a envergadura
            inteira da empenagem.
        resize_tail: Deixa mudar a área da empenagem quando o comando sozinho
            não cumpre os requisitos.
        tail_area_min, tail_area_max: Faixa da área, em fração da atual.
        cn_beta_min: Estabilidade direcional mínima [/rad]; zero não exige.
        roll_helix: Ângulo de hélice pb/2V mínimo.
        crosswind_ms: Vento de través na rotação [m/s]; zero usa o da missão
            (ou 3 m/s, se ela não tiver).
        stall_reach: ``alcanca`` exige que o profundor leve a aeronave ao
            CLmax; ``evita``, que o curso acabe 1° antes; vazio não exige.
        max_usage: Fração do curso que trimagem e través podem consumir.
        servo_kgfcm: Torque do servo disponível [kgf·cm]; zero não limita.
        weight_area, weight_torque, weight_deflection: Pesos do objetivo.
    """

    aileron: bool = True
    elevator: bool = True
    rudder: bool = True
    #: "" (automático), "separados" (aileron e profundor) ou "elevon".
    pitch_roll: str = ""
    #: Curso para picar só do tamanho que a trimagem pede (cabrar é outro).
    split_travel: bool = False
    #: Leme nos endplates: usa os que a aeronave tem ou cria um par na ponta da
    #: asa, com a menor altura que limita a derrapagem ao rolar.
    endplate_rudder: bool = False
    endplate_side: str = "auto"
    endplate_cn_beta_min: float = 0.02
    endplate_height_min_m: float = 0.08
    endplate_height_max_m: float = 0.30
    sideslip_max_deg: float = 12.0
    elevon_y0_min: float = 0.10
    elevon_y0_max: float = 0.75
    flap_min: float = 0.18
    flap_max: float = 0.42
    deflection_min: float = 12.0
    deflection_max: float = 25.0
    aileron_y0_min: float = 0.40
    aileron_y0_max: float = 0.85
    aileron_y1_min: float = 0.88
    aileron_y1_max: float = 0.97
    tail_free_span: bool = False
    resize_tail: bool = True
    tail_area_min: float = 0.7
    tail_area_max: float = 1.6
    cn_beta_min: float = 0.05
    roll_helix: float = 0.07
    #: Profundor e estol: "" (não exige), "alcanca" ou "evita".
    stall_reach: str = ""
    crosswind_ms: float = 0.0
    max_usage: float = 0.75
    servo_kgfcm: float = 0.0
    weight_area: float = 1.0
    weight_torque: float = 0.5
    weight_deflection: float = 0.15

    def uses_elevon(self, aircraft) -> bool:
        """Elevon no lugar de aileron e profundor, nesta aeronave?"""
        if not (self.aileron or self.elevator):
            return False
        return self.pitch_roll == "elevon" or (not self.pitch_roll and aircraft.horizontal_tail is None)

    def validate(self) -> None:
        if not 0.10 <= self.flap_min < self.flap_max <= 0.50:
            raise ConfigError("control_sizing: corda móvel fora de 10 a 50 % ou faixa invertida.")
        if not 3.0 <= self.deflection_min < self.deflection_max <= 35.0:
            raise ConfigError("control_sizing: curso fora de 3 a 35° ou faixa invertida.")
        if not 0.0 <= self.aileron_y0_min <= self.aileron_y0_max < self.aileron_y1_min <= self.aileron_y1_max <= 1.0:
            raise ConfigError("control_sizing: faixas do aileron na envergadura inconsistentes (o começo tem de "
                              "ficar antes do fim, entre 0 e 1).")
        if self.pitch_roll not in ("", "separados", "elevon"):
            raise ConfigError("control_sizing.pitch_roll deve ser vazio, separados ou elevon.")
        if not 0.0 <= self.elevon_y0_min <= self.elevon_y0_max < self.aileron_y1_min:
            raise ConfigError("control_sizing: faixa do começo do elevon inconsistente (tem de ficar antes do fim).")
        if not 0.4 <= self.tail_area_min <= 1.0 <= self.tail_area_max <= 3.0:
            raise ConfigError("control_sizing: a área da empenagem vai de 40 a 100 % (mínima) e de 100 a 300 % "
                              "(máxima) da atual.")
        if self.endplate_side not in ("auto", "both", "up", "down"):
            raise ConfigError("control_sizing.endplate_side deve ser auto, both, up ou down.")
        if self.endplate_cn_beta_min < 0:
            raise ConfigError("control_sizing.endplate_cn_beta_min não pode ser negativo.")
        if not 0.02 <= self.endplate_height_min_m < self.endplate_height_max_m <= 1.0:
            raise ConfigError("control_sizing: altura do endplate fora de 0,02 a 1 m ou faixa invertida.")
        if not 0.5 <= self.sideslip_max_deg <= 30.0:
            raise ConfigError("control_sizing.sideslip_max_deg fora de 0,5 a 30°.")
        if self.stall_reach not in ("", "alcanca", "evita"):
            raise ConfigError("control_sizing.stall_reach deve ser vazio, alcanca ou evita.")
        if self.cn_beta_min < 0:
            raise ConfigError("control_sizing.cn_beta_min não pode ser negativo.")
        if not 0.1 <= self.max_usage <= 1.0:
            raise ConfigError("control_sizing.max_usage fora de 10 a 100 %.")
        if min(self.roll_helix, self.crosswind_ms, self.servo_kgfcm, self.weight_area, self.weight_torque,
               self.weight_deflection) < 0:
            raise ConfigError("control_sizing: valores não podem ser negativos.")


@dataclass
class FlightShowConfig:
    """Voo simulado em 3D: capítulos e hipóteses."""

    speed_ms: float = 0.0                  # 0 = cruzeiro de Desempenho, ou máx. L/D (mín. 1,3 Vs)
    propwash: bool = True                  # jato da hélice sobre profundor e leme
    coordinated_roll: bool = False         # leme segura a derrapagem no capítulo Rolamento
    takeoff: bool = True
    modes: bool = True
    wakes: bool = True
    stall: bool = True
    stall_asymmetry_deg: float = 0.5       # diferença de incidência entre as semiasas no estol
    stall_hold_s: float = 3.6              # tempo mantendo o estol para testar o aileron
    stall_bank_deg: float = 15.0           # inclinação pedida para cada lado no estol
    gust: bool = True
    gust_up_ms: float = 3.0                # rajada vertical 1−cos (positiva = para cima)
    gust_side_ms: float = 3.0              # rajada lateral 1−cos (positiva = da direita)
    gust_length_s: float = 0.6
    landing: bool = True

    def validate(self) -> None:
        if self.speed_ms < 0:
            raise ConfigError("flight_show.speed_ms não pode ser negativo.")
        if abs(self.stall_asymmetry_deg) > 5:
            raise ConfigError("flight_show.stall_asymmetry_deg fora de −5 a 5°.")
        if not (0.2 <= self.stall_hold_s <= 10 and 0 <= self.stall_bank_deg <= 45):
            raise ConfigError("flight_show: estol mantido de 0,2 a 10 s e inclinação de 0 a 45°.")
        if not 0.1 <= self.gust_length_s <= 5 or max(abs(self.gust_up_ms), abs(self.gust_side_ms)) > 20:
            raise ConfigError("flight_show: rajada de 0,1 a 5 s e de até 20 m/s.")
        if not (self.takeoff or self.modes or self.wakes or self.stall or self.gust or self.landing):
            raise ConfigError("flight_show: escolha ao menos um capítulo.")


@dataclass
class FlightLogConfig:
    """Calibração com o registro de um voo real."""

    file: str = ""
    speed_kind: str = "indicada"           # indicada (pitot) ou verdadeira
    motor: str = "registro"                # registro (coluna da manete), cheio ou desligado
    mass_kg: float = 0.0                   # massa total no voo; 0 = vazia + carga da análise
    smooth_s: float = 1.0                  # janela do filtro
    t_start_s: float = 0.0
    t_end_s: float = 0.0                   # 0 = até o fim
    stalled: bool = False                  # o voo chegou ao estol

    def validate(self) -> None:
        if self.speed_kind not in ("indicada", "verdadeira"):
            raise ConfigError("flight_log.speed_kind deve ser indicada ou verdadeira.")
        if self.motor not in ("registro", "cheio", "desligado"):
            raise ConfigError("flight_log.motor deve ser registro, cheio ou desligado.")
        if self.mass_kg < 0 or not 0.3 <= self.smooth_s <= 5:
            raise ConfigError("flight_log: massa negativa ou filtro fora de 0,3 a 5 s.")


@dataclass
class StallFixConfig:
    """Correção automática do estol: limites das mudanças na asa."""

    twist: bool = True
    twist_max_deg: float = 6.0             # maior torção extra na ponta
    taper: bool = True
    tip_ratio_max: float = 1.0             # maior corda da ponta / corda da raiz
    tip_airfoil: str = ""                  # perfil a testar na ponta (vazio = não testa)

    def validate(self) -> None:
        if not 0.5 <= self.twist_max_deg <= 12:
            raise ConfigError("stall_fix.twist_max_deg fora de 0,5 a 12°.")
        if not 0.2 <= self.tip_ratio_max <= 1.0:
            raise ConfigError("stall_fix.tip_ratio_max fora de 20 a 100 %.")
        if not (self.twist or self.taper or self.tip_airfoil.strip()):
            raise ConfigError("stall_fix: escolha ao menos uma mudança.")


@dataclass
class PerformanceConfig:
    """Configuração completa do módulo de desempenho de missão."""

    aircraft: AircraftConfig = field(default_factory=AircraftConfig)
    propulsion: PropulsionConfig = field(default_factory=PropulsionConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    analysis3d: Analysis3DConfig = field(default_factory=Analysis3DConfig)
    configuration_optimizer: ConfigurationOptimizerConfig = field(
        default_factory=ConfigurationOptimizerConfig
    )
    winglet: WingletConfig = field(default_factory=WingletConfig)
    stall: StallConfig = field(default_factory=StallConfig)
    flight: FlightConfig = field(default_factory=FlightConfig)
    slipstream: SlipstreamConfig = field(default_factory=SlipstreamConfig)
    drag: DragConfig = field(default_factory=DragConfig)
    hinge: HingeConfig = field(default_factory=HingeConfig)
    studies3d: Studies3DConfig = field(default_factory=Studies3DConfig)
    control_sizing: ControlSizingConfig = field(default_factory=ControlSizingConfig)
    flight_show: FlightShowConfig = field(default_factory=FlightShowConfig)
    stall_fix: StallFixConfig = field(default_factory=StallFixConfig)
    flight_log: FlightLogConfig = field(default_factory=FlightLogConfig)
    #: Arquivo YAML da aeronave usada pelo módulo 5.
    aircraft_file: str = "config/aeronave.yaml"

    def validate(self) -> None:
        self.aircraft.validate()
        self.propulsion.validate()
        self.mission.validate()
        self.analysis3d.validate()
        self.configuration_optimizer.validate()
        self.winglet.validate()
        self.stall.validate()
        self.flight.validate()
        self.slipstream.validate()
        self.drag.validate()
        self.hinge.validate()
        self.studies3d.validate()
        self.control_sizing.validate()
        self.flight_show.validate()
        self.flight_log.validate()


@dataclass
class SparCatalogConfig:
    """Catálogo de seções candidatas para a longarina.

    O dimensionamento é uma escolha dentro de um catálogo, não uma otimização
    contínua: de nada adianta apontar um tubo de 17,3 mm se o que existe para
    comprar é 16 ou 18. Liste aqui o que a equipe consegue de fato obter.

    Attributes:
        kinds: Famílias consideradas: ``tube``, ``elliptic``, ``box``, ``rod``.
            Mais de uma pode ser listada, e a busca escolhe a mais leve entre
            todas.
        material: Material principal (tubo, mesas ou barra).
        web_material: Material da alma nas seções em caixa e C.
        diameters_mm: Diâmetros externos de tubo disponíveis.
        walls_mm: Espessuras de parede disponíveis.
        widths_mm: Larguras para seção elíptica, caixa e barra.
        heights_mm: Alturas para seção elíptica, caixa e barra.
        cap_thicknesses_mm: Espessuras de mesa da seção em caixa.
        web_thicknesses_mm: Espessuras de alma da seção em caixa.
        web_count: 2 para caixa fechada, 1 para perfil C ou I.
    """

    kinds: List[str] = field(default_factory=lambda: ["tube"])
    material: str = "carbono_tecido"
    web_material: str = "balsa"
    diameters_mm: List[float] = field(
        default_factory=lambda: [8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32]
    )
    walls_mm: List[float] = field(
        default_factory=lambda: [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    )
    widths_mm: List[float] = field(
        default_factory=lambda: [8, 10, 12, 15, 20, 25, 30]
    )
    heights_mm: List[float] = field(
        default_factory=lambda: [10, 15, 20, 25, 30, 35, 40]
    )
    cap_thicknesses_mm: List[float] = field(
        default_factory=lambda: [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    )
    web_thicknesses_mm: List[float] = field(
        default_factory=lambda: [1.5, 3.0, 5.0]
    )
    web_count: int = 2

    #: Famílias reconhecidas.
    KINDS = ("tube", "elliptic", "box", "rod")

    def validate(self) -> None:
        if not self.kinds:
            raise ConfigError(
                "structure.spar.kinds: escolha ao menos uma família de seção "
                f"entre {', '.join(self.KINDS)}."
            )
        for kind in self.kinds:
            if kind not in self.KINDS:
                raise ConfigError(
                    f"structure.spar.kinds: '{kind}' não é reconhecido. "
                    f"Use um entre {', '.join(self.KINDS)}."
                )
        if self.web_count not in (1, 2):
            raise ConfigError("structure.spar.web_count deve ser 1 ou 2.")
        for name in (
            "diameters_mm", "walls_mm", "widths_mm", "heights_mm",
            "cap_thicknesses_mm", "web_thicknesses_mm",
        ):
            values = getattr(self, name)
            if any(float(v) <= 0 for v in values):
                raise ConfigError(f"structure.spar.{name}: valores devem ser positivos.")


@dataclass
class SparCriteriaConfig:
    """Limites que a longarina precisa respeitar.

    Attributes:
        max_tip_deflection_fraction: Flecha máxima da ponta, em frações da
            semi-envergadura.
        max_tip_twist_deg: Torção máxima da ponta [graus].
        thickness_ratio: Espessura relativa do perfil onde a longarina passa.
        usable_thickness: Fração dessa espessura realmente disponível.
        min_margin: Margem mínima exigida em resistência.
    """

    max_tip_deflection_fraction: float = 0.05
    max_tip_twist_deg: float = 3.0
    thickness_ratio: float = 0.12
    usable_thickness: float = 0.80
    min_margin: float = 0.0

    def validate(self) -> None:
        if not 0 < self.max_tip_deflection_fraction < 1:
            raise ConfigError(
                "structure.criteria.max_tip_deflection_fraction deve estar "
                "entre 0 e 1."
            )
        if self.max_tip_twist_deg <= 0:
            raise ConfigError(
                "structure.criteria.max_tip_twist_deg deve ser positivo."
            )
        if not 0 < self.thickness_ratio < 1:
            raise ConfigError(
                "structure.criteria.thickness_ratio deve estar entre 0 e 1."
            )
        if not 0 < self.usable_thickness <= 1:
            raise ConfigError(
                "structure.criteria.usable_thickness deve estar entre 0 e 1."
            )
        if self.min_margin < 0:
            raise ConfigError("structure.criteria.min_margin não pode ser negativo.")


@dataclass
class MassBudgetConfig:
    """Massas específicas para o orçamento de massa.

    Os padrões correspondem a uma asa de núcleo de espuma com revestimento
    leve. Substitua pelos números da própria equipe assim que houver: pesar um
    pedaço de 10 × 10 cm do revestimento e uma nervura pronta melhora esta
    estimativa mais do que qualquer refinamento de modelo.

    Attributes:
        skin_mass_per_area: Massa por m² molhado do revestimento.
        rib_mass_per_area: Massa por m² de material de nervura.
        ribs_per_meter: Nervuras por metro de envergadura.
        tail_mass_per_area: Massa por m² de superfície de empenagem.
        fuselage_mass_per_length: Massa por metro de fuselagem.
        contingency: Fração de margem sobre a soma dos itens.
        fixed_items: Itens pesados na balança, ``nome -> kg``.
    """

    skin_mass_per_area: float = 0.25
    rib_mass_per_area: float = 0.9
    ribs_per_meter: float = 6.0
    tail_mass_per_area: float = 0.9
    fuselage_mass_per_length: float = 0.35
    contingency: float = 0.10
    #: Atualiza massa vazia e CG quando uma página aplica uma geometria nova.
    auto_update: bool = True
    fixed_items: Dict[str, float] = field(
        default_factory=lambda: {
            "motor": 0.20,
            "ESC": 0.06,
            "bateria": 0.30,
            "servos e receptor": 0.12,
            "trem de pouso": 0.25,
        }
    )

    def validate(self) -> None:
        for name in (
            "skin_mass_per_area", "rib_mass_per_area", "ribs_per_meter",
            "tail_mass_per_area", "fuselage_mass_per_length",
        ):
            if getattr(self, name) < 0:
                raise ConfigError(f"structure.mass.{name} não pode ser negativo.")
        if not 0 <= self.contingency < 1:
            raise ConfigError("structure.mass.contingency deve estar em [0, 1).")
        for name, value in (self.fixed_items or {}).items():
            if float(value) < 0:
                raise ConfigError(
                    f"structure.mass.fixed_items['{name}'] não pode ser negativo."
                )


@dataclass
class StructureConfig:
    """Análise estrutural: cargas, longarina e massa vazia.

    Attributes:
        enabled: Liga a análise estrutural na aba da aeronave.
        load_factor: Fator de carga :math:`n` do caso de projeto.
        safety_factor: Fator de segurança aplicado aos esforços.
        design_velocity_ms: Velocidade do caso de projeto; ``0`` usa a da
            análise 3D.
        target_cl: Sustentação do ponto que dimensiona; ``0`` usa o de maior
            CL utilizável.
        elastic_axis: Posição do eixo elástico em frações da corda.
        section_cm: Momento de perfil em torno de ``c/4``, para a torção.
        inertial_relief: Desconta o peso da própria asa da flexão.
        use_estimated_mass: Substitui a massa vazia informada pela estimada a
            partir da geometria no cálculo de carga útil e na otimização.
        spar: Catálogo de seções.
        criteria: Limites de projeto.
        mass: Massas específicas do orçamento.
        custom_materials: Materiais próprios, ``chave -> propriedades``. Cada
            um precisa declarar ``young_modulus``, ``shear_modulus``,
            ``tensile_allowable``, ``shear_allowable`` e ``density``, em
            unidades do SI (Pa e kg/m³). Um material com a mesma chave de um
            do catálogo padrão o substitui — quem ensaiou o próprio material
            quer que o número dele valha em todo lugar.
    """

    enabled: bool = False
    load_factor: float = 2.5
    safety_factor: float = 1.5
    design_velocity_ms: float = 0.0
    target_cl: float = 0.0
    elastic_axis: float = 0.25
    section_cm: float = -0.05
    inertial_relief: bool = True
    use_estimated_mass: bool = False
    spar: SparCatalogConfig = field(default_factory=SparCatalogConfig)
    criteria: SparCriteriaConfig = field(default_factory=SparCriteriaConfig)
    mass: MassBudgetConfig = field(default_factory=MassBudgetConfig)
    custom_materials: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.load_factor <= 0:
            raise ConfigError("structure.load_factor deve ser positivo.")
        if self.safety_factor < 1.0:
            raise ConfigError(
                "structure.safety_factor menor que 1 significa dimensionar "
                "abaixo da carga de projeto."
            )
        if self.design_velocity_ms < 0:
            raise ConfigError("structure.design_velocity_ms não pode ser negativo.")
        if not 0 <= self.elastic_axis <= 1:
            raise ConfigError("structure.elastic_axis deve estar entre 0 e 1.")
        self.spar.validate()
        self.criteria.validate()
        self.mass.validate()

        # Importado aqui, e não no topo, para que o módulo de configuração não
        # dependa do de estrutura: quem carrega a configuração nem sempre vai
        # rodar análise estrutural.
        from structure.materials import resolve_catalog

        try:
            catalog = resolve_catalog(self.custom_materials)
        except ValueError as error:
            raise ConfigError(f"structure.custom_materials: {error}") from error
        for label, key in (
            ("material", self.spar.material),
            ("web_material", self.spar.web_material),
        ):
            if str(key).strip().lower() not in catalog:
                raise ConfigError(
                    f"structure.spar.{label}: '{key}' não existe. Use um do "
                    f"catálogo ({', '.join(sorted(catalog))}) ou declare-o em "
                    "structure.custom_materials."
                )


@dataclass
class FlowConfig:
    """Figuras de escoamento 2D no relatório da seleção.

    Attributes:
        report_mode: ``none``, ``panel`` (Cp e linhas de corrente, instantâneo)
            ou ``panel_lbm`` (também o túnel de vento LBM-LES, segundos por
            perfil com numba, minutos sem ele).
        report_top_n: Quantos vencedores ganham figuras.
        report_alpha: Ângulo das figuras [graus]; ``None`` = meio do intervalo
            de referência.
        lbm_reynolds: Reynolds do túnel de vento.
        lbm_nx: Células na direção do escoamento.
        lbm_max_flow_times: Limite de travessias da corda por perfil.
        lbm_tolerance: Tolerância relativa da convergência da média periódica.
    """

    report_mode: str = "panel"
    report_top_n: int = 5
    report_alpha: Optional[float] = None
    lbm_reynolds: float = 3000.0
    lbm_nx: int = 240
    lbm_max_flow_times: float = 25.0
    lbm_tolerance: float = 0.03
    #: ``uniforme`` (usa ``lbm_nx``) ou ``rapida``/``media``/``fina``
    #: (malha refinada; ver :data:`flow.lbm.REFINEMENT_PRESETS`).
    lbm_mesh: str = "uniforme"
    #: ``auto``, ``numba``, ``numpy`` ou ``cupy`` (GPU NVIDIA).
    lbm_backend: str = "auto"
    lbm_collision: str = "bgk"
    lbm_sgs: str = "auto"
    # --- OpenFOAM (RANS com transição) ---------------------------------- #
    openfoam_launcher: str = "auto"
    openfoam_bashrc: Optional[str] = None
    openfoam_workers: int = 2
    openfoam_iterations: int = 6000
    openfoam_procs: int = 1              # núcleos por ângulo (MPI)
    openfoam_auto_stop: bool = True
    openfoam_model: str = "kOmegaSSTLM"
    openfoam_turbulence: float = 0.001
    openfoam_workdir: str = "outputs/openfoam"
    #: URANS: ``off``, ``oscilantes``, ``listados`` ou ``todos``.
    openfoam_urans_mode: str = "off"
    openfoam_urans_alphas: List[float] = field(default_factory=list)
    openfoam_urans_scheme: str = "backward"     # ou Euler
    openfoam_urans_preset: str = "preciso"      # ou rápido (Courant 4, 3 correctors)
    openfoam_urans_auto_stop: bool = True
    openfoam_urans_dt: float = 0.005            # Δt máximo [c/U]
    openfoam_urans_time: float = 15.0           # tempo máximo [c/U]
    #: Sub-relaxação do permanente: preset (``padrão``, ``amortecido``,
    #: ``rápido`` ou ``personalizado``), algoritmo e fatores.
    openfoam_relax_preset: str = "padrão"
    openfoam_algorithm: str = "auto"            # auto | simplec | simple
    openfoam_relax_p: float = 0.3
    openfoam_relax_u: float = 0.8
    openfoam_relax_turbulence: float = 0.6
    openfoam_relax_transition: float = 0.6
    #: Continuação (cada ângulo parte do vizinho convergido), ângulo de
    #: partida, arranque suave do ângulo que parte do zero (iterações em 1ª
    #: ordem e fatores U, p, k/ω, Reθt/γ) e interrupção de ciclo oscilatório.
    openfoam_continuation: bool = True
    openfoam_start_alpha: float = 3.0
    openfoam_ramp_iterations: int = 500
    openfoam_ramp_relax: List[float] = field(default_factory=lambda: [0.55, 0.25, 0.5, 0.45])
    openfoam_oscillation_abort: bool = True
    #: Passo adaptativo (refina perto do estol e para depois dele) e ramo de
    #: descida da histerese.
    openfoam_adaptive: bool = True
    openfoam_hysteresis: bool = False

    def validate(self) -> None:
        if len(self.openfoam_ramp_relax) != 4 or not all(0.05 <= float(v) <= 1.0 for v in self.openfoam_ramp_relax):
            raise ConfigError("flow.openfoam_ramp_relax: quatro fatores (U, p, k/ω, Reθt/γ) entre 0,05 e 1.")
        if self.openfoam_ramp_iterations < 0:
            raise ConfigError("flow.openfoam_ramp_iterations não pode ser negativo.")
        for name in ("openfoam_relax_p", "openfoam_relax_u", "openfoam_relax_turbulence",
                     "openfoam_relax_transition"):
            if not 0.05 <= float(getattr(self, name)) <= 1.0:
                raise ConfigError(f"flow.{name} deve ficar entre 0,05 e 1.")
        if self.openfoam_algorithm not in ("auto", "simplec", "simple"):
            raise ConfigError("flow.openfoam_algorithm deve ser auto, simplec ou simple.")
        if self.lbm_mesh not in ("uniforme", "rapida", "media", "fina"):
            raise ConfigError("flow.lbm_mesh deve ser uniforme, rapida, media ou fina.")
        if self.lbm_backend not in ("auto", "numba", "numpy", "cupy"):
            raise ConfigError("flow.lbm_backend deve ser auto, numba, numpy ou cupy.")
        if self.lbm_collision not in ("bgk", "regularized"):
            raise ConfigError("flow.lbm_collision deve ser bgk ou regularized.")
        if self.lbm_sgs not in ("auto", "none", "smagorinsky", "vreman"):
            raise ConfigError("flow.lbm_sgs inválido.")
        if self.openfoam_launcher not in ("auto", "wsl", "native"):
            raise ConfigError("flow.openfoam_launcher deve ser auto, wsl ou native.")
        if self.openfoam_urans_mode not in ("off", "oscilantes", "listados", "todos"):
            raise ConfigError("flow.openfoam_urans_mode deve ser off, oscilantes, listados ou todos.")
        if self.openfoam_urans_scheme not in ("backward", "Euler"):
            raise ConfigError("flow.openfoam_urans_scheme deve ser backward ou Euler.")
        if self.openfoam_urans_preset not in ("preciso", "rápido"):
            raise ConfigError("flow.openfoam_urans_preset deve ser preciso ou rápido.")
        if self.openfoam_urans_dt <= 0 or self.openfoam_urans_time <= 0:
            raise ConfigError("flow.openfoam_urans_dt e openfoam_urans_time devem ser positivos.")
        if self.openfoam_model not in ("kOmegaSSTLM", "kOmegaSST"):
            raise ConfigError("flow.openfoam_model deve ser kOmegaSSTLM ou kOmegaSST.")
        if self.report_mode not in ("none", "panel", "panel_lbm"):
            raise ConfigError("flow.report_mode deve ser none, panel ou panel_lbm.")
        if self.report_top_n < 0:
            raise ConfigError("flow.report_top_n não pode ser negativo.")
        if self.lbm_nx < 80:
            raise ConfigError("flow.lbm_nx deve ser >= 80.")
        if self.lbm_reynolds <= 0 or self.lbm_max_flow_times <= 0 or self.lbm_tolerance <= 0:
            raise ConfigError("flow: Reynolds, travessias e tolerância devem ser positivos.")


@dataclass
class NeuralFoilConfig:
    """Avaliador NeuralFoil (usado quando ``topsis.evaluator`` ou
    ``optimizer.evaluator`` é ``neuralfoil``).

    Attributes:
        model_size: Tamanho da rede: ``xxsmall`` … ``xxxlarge``. ``xlarge`` é
            o padrão do pacote; os maiores erram menos e são um pouco mais lentos.
    """

    model_size: str = "xlarge"

    def validate(self) -> None:
        if self.model_size not in ("xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge",
                                   "xxxlarge"):
            raise ConfigError("neuralfoil.model_size inválido.")


@dataclass
class FiguresConfig:
    """Padrão das figuras gravadas em arquivo.

    Attributes:
        report_style: Liga o padrão de relatório: largura fixa, mesma fonte e
            tamanhos em todas as figuras, rótulos em notação matemática
            (``C_L``, ``α``…) e cópia vetorial.
        width_cm: Largura da figura no documento [cm]; as fontes ficam no
            tamanho real quando a figura entra com essa largura.
        font_family: ``serif`` (combina com LaTeX) ou ``sans-serif``.
        font_size: Tamanho base [pt] dos rótulos dos eixos; títulos +1, marcas
            e legenda −1.
        formats: Formatos gravados: ``png``, ``pdf``, ``svg`` (o primeiro do
            nome do arquivo é sempre gravado).
        dpi: Resolução do PNG no padrão de relatório.
        math_labels: Troca CL, CD, CM, Cp, alpha… por notação matemática.
    """

    report_style: bool = False
    width_cm: float = 15.0
    font_family: str = "serif"
    font_size: float = 10.0
    formats: List[str] = field(default_factory=lambda: ["png", "pdf"])
    dpi: int = 300
    math_labels: bool = True

    def validate(self) -> None:
        if not 4.0 <= self.width_cm <= 40.0:
            raise ConfigError("figures.width_cm deve ficar entre 4 e 40 cm.")
        if self.font_family not in ("serif", "sans-serif"):
            raise ConfigError("figures.font_family deve ser serif ou sans-serif.")
        if not 6.0 <= self.font_size <= 16.0:
            raise ConfigError("figures.font_size deve ficar entre 6 e 16 pt.")
        bad = [f for f in self.formats if f not in ("png", "pdf", "svg", "eps")]
        if bad:
            raise ConfigError(f"figures.formats com formato desconhecido: {bad}")


@dataclass
class ProjectConfig:
    """Identidade do projeto e o perfil ativo, que todas as abas usam.

    Attributes:
        name: Nome do projeto (aparece no título da janela).
        active_airfoil: Perfil ativo: nome NACA de 4 dígitos ou caminho de um ``.dat``.
        active_source: De onde veio o perfil ativo (seleção, otimização, editor…).
        preset: Rótulo do assistente/preset usado na criação, só informativo.
        notes: Anotações livres.
        aircraft: Geometria da aeronave (o mesmo conteúdo do YAML da
            aeronave), guardada **dentro** do projeto. Tem prioridade sobre
            ``performance.aircraft_file`` ao abrir; vazio usa o arquivo.
        solver: Solver principal das polares 2D: ``xfoil`` ou ``neuralfoil``.
            Vale para todas as análises que calculam polares (aeronave 3D,
            estol, voo, missão, sensibilidade, winglet, hélice…), menos a
            seleção e a otimização (que têm a escolha na aba) e a comparação
            com o túnel e a validação do CFD (sempre contra o XFOIL).
    """

    name: str = ""
    active_airfoil: str = ""
    active_source: str = ""
    preset: str = ""
    notes: str = ""
    aircraft: Dict[str, Any] = field(default_factory=dict)
    solver: str = "xfoil"


SOLVERS = ("xfoil", "neuralfoil")


@dataclass
class AppConfig:
    """Configuração raiz da aplicação."""

    xfoil: XfoilConfig = field(default_factory=XfoilConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    topsis: TopsisConfig = field(default_factory=TopsisConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    construction: ConstructionConfig = field(default_factory=ConstructionConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    #: Campos da aba de pré-dimensionamento (nome do campo -> valor).
    design: Dict[str, Any] = field(default_factory=dict)
    project: ProjectConfig = field(default_factory=ProjectConfig)
    neuralfoil: NeuralFoilConfig = field(default_factory=NeuralFoilConfig)
    figures: FiguresConfig = field(default_factory=FiguresConfig)

    # -- validação ---------------------------------------------------------- #
    def validate(self) -> None:
        """Valida todos os blocos, propagando :class:`ConfigError`."""
        self.xfoil.validate()
        self.analysis.validate()
        self.topsis.validate()
        self.construction.validate()
        self.performance.validate()
        self.structure.validate()
        self.flow.validate()
        self.neuralfoil.validate()
        self.figures.validate()
        if self.project.solver not in SOLVERS:
            raise ConfigError(f"project.solver deve ser um de {SOLVERS}.")
        # O otimizador só é validado quando efetivamente usado, pois um projeto
        # de seleção pura não precisa declarar objetivos.

    # -- serialização ------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        """Converte a configuração para dicionário puro (YAML/JSON-friendly)."""
        return _to_plain(self)

    def save(self, path: os.PathLike | str) -> Path:
        """Salva a configuração em YAML ou JSON, conforme a extensão."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if path.suffix.lower() in (".json",):
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
        else:
            path.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True), "utf-8"
            )
        return path

    def copy(self) -> "AppConfig":
        """Cópia profunda independente."""
        return copy.deepcopy(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        """Reconstrói a configuração a partir de um dicionário."""
        return _from_plain(cls, data or {})

    @classmethod
    def load(cls, path: os.PathLike | str) -> "AppConfig":
        """Carrega YAML/JSON do disco."""
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Arquivo de configuração não encontrado: {path}")
        text = path.read_text("utf-8")
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        return cls.from_dict(data or {})


# --------------------------------------------------------------------------- #
# Conversão genérica dataclass <-> dict
# --------------------------------------------------------------------------- #


def _to_plain(obj: Any) -> Any:
    """Serializa recursivamente dataclasses, dicts e listas."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _from_plain(cls: Any, data: Any) -> Any:
    """Desserializa recursivamente respeitando as anotações da dataclass.

    Campos ausentes mantêm o valor padrão; campos desconhecidos são ignorados
    silenciosamente para que arquivos de versões futuras não quebrem o carregamento.
    """
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        return cls()

    kwargs: Dict[str, Any] = {}
    type_hints = {f.name: f.type for f in fields(cls)}
    for name, hint in type_hints.items():
        if name not in data:
            continue
        value = data[name]
        kwargs[name] = _coerce(hint, value)
    return cls(**kwargs)


#: Mapa nome-de-tipo -> classe, usado porque as anotações são strings
#: (``from __future__ import annotations``).
_DATACLASS_REGISTRY: Dict[str, Any] = {}


def _coerce(hint: Any, value: Any) -> Any:
    """Converte ``value`` conforme a anotação textual ``hint``."""
    text = hint if isinstance(hint, str) else getattr(hint, "__name__", str(hint))

    # Dict[str, MetricSpec] e Dict[str, float]
    if text.startswith("Dict[str, MetricSpec]"):
        return {k: _from_plain(MetricSpec, v) for k, v in (value or {}).items()}
    if text.startswith("List[ObjectiveTerm]"):
        return [_from_plain(ObjectiveTerm, v) for v in (value or [])]
    if text.startswith("List[FlightPhase]") or text.startswith('List["FlightPhase"]'):
        return [_from_plain(FlightPhase, v) if isinstance(v, dict) else v for v in (value or [])]
    if text.startswith("List[DragItemConfig]"):
        return [_from_plain(DragItemConfig, v) if isinstance(v, dict) else v for v in (value or [])]
    if text.startswith("List[AeroConstraint]"):
        return [_from_plain(AeroConstraint, v) for v in (value or [])]

    for name, klass in _DATACLASS_REGISTRY.items():
        if text == name:
            return _from_plain(klass, value)
    return value


for _klass in (
    PrefilterConfig,
    ShapeCoherenceConfig,
    XfoilConfig,
    AnalysisConfig,
    TopsisConfig,
    MetricSpec,
    WeightSensitivityConfig,
    OptimizerConfig,
    GeometryConstraints,
    ObjectiveTerm,
    AeroConstraint,
    ConstructionConfig,
    RoughnessConfig,
    WavinessConfig,
    LeadingEdgeConfig,
    TrailingGapConfig,
    ThicknessErrorConfig,
    CamberErrorConfig,
    StepConfig,
    ChordwiseConfig,
    MonteCarloConfig,
    PerformanceConfig,
    Analysis3DConfig,
    ConfigurationOptimizerConfig,
    WingletConfig,
    StallConfig,
    FlightConfig,
    MassItemConfig,
    FlightPhase,
    FlightPhasesConfig,
    RobustOptimizationConfig,
    MultipointConfig,
    ManufacturingConstraintsConfig,
    RankingUncertaintyConfig,
    SelectionFiltersConfig,
    SlipstreamConfig,
    DragItemConfig,
    DragConfig,
    HingeConfig,
    Studies3DConfig,
    ControlSizingConfig,
    FlightShowConfig,
    StallFixConfig,
    FlightLogConfig,
    AircraftConfig,
    PropulsionConfig,
    MissionConfig,
    MotorConfig,
    PropellerConfig,
    BatteryConfig,
    RuntimeConfig,
    StructureConfig,
    SparCatalogConfig,
    SparCriteriaConfig,
    MassBudgetConfig,
    TrimConfig,
    FlowConfig,
    ProjectConfig,
    NeuralFoilConfig,
    FiguresConfig,
):
    _DATACLASS_REGISTRY[_klass.__name__] = _klass


# --------------------------------------------------------------------------- #
# Carregamento com defaults do pacote
# --------------------------------------------------------------------------- #

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "default_config.yaml"
MISSIONS_PATH = PACKAGE_ROOT / "config" / "missions.yaml"


def load_config(path: Optional[os.PathLike | str] = None) -> AppConfig:
    """Carrega a configuração do caminho indicado ou o default do pacote.

    Args:
        path: Caminho opcional para YAML/JSON.

    Returns:
        Instância validada de :class:`AppConfig`.
    """
    target = Path(path) if path else DEFAULT_CONFIG_PATH
    if not target.is_file():
        cfg = AppConfig()
        from .presets import apply_configuration_preset  # import tardio

        apply_configuration_preset(cfg, CONFIG_WING)
        return cfg
    cfg = AppConfig.load(target)
    if not cfg.topsis.metrics:
        from .presets import apply_configuration_preset

        apply_configuration_preset(cfg, cfg.topsis.configuration)
    return cfg

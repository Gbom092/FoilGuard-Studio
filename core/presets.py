"""Perfis de peso e conjuntos de métricas por configuração aerodinâmica.

Os pesos abaixo são **sugestões iniciais tecnicamente justificadas**, nunca
valores impostos: a GUI e o arquivo de configuração permitem alterar tudo.
A justificativa de cada conjunto está documentada em :data:`PRESET_RATIONALE`
e é reproduzida no relatório final, de modo que a escolha fique rastreável.

Racional resumido
-----------------

**Asa (``wing``)** — Em AeroDesign a função-objetivo da aeronave é a carga
paga, limitada pela decolagem em pista curta. A distância de decolagem escala
aproximadamente com ``W/(rho*S*CLmax)``, logo ``CLmax`` e o ``CL`` na faixa de
rotação (``CLref``) dominam. A eficiência ``CL/CD`` importa para a subida e
para o cumprimento do circuito, e ``alpha_stall`` alto dá margem de segurança
na rotação. O arrasto puro entra com peso menor porque, nesse regime, o
excedente de sustentação vale mais do que o excedente de arrasto.

**Asa voadora (``flying_wing``)** — Sem empenagem horizontal, a estabilidade
longitudinal exige ``Cm0 >= 0`` ou um ``Cm`` muito próximo de zero. Por isso
``CMref``/``CMmin`` passam a ser restrições fortes (``min_bound``), e não meros
critérios de benefício. ``CLmax`` continua relevante, mas subordinado.

**Empenagem horizontal (``horizontal_tail``)** — A empenagem opera em CL baixo
na maior parte do envelope; o que se paga é arrasto parasita e o que se exige é
autoridade de controle em ambos os sentidos. Logo prioriza-se ``CDmin``/``CDref``,
simetria de comportamento (``CMref`` próximo de zero) e ``alpha_stall`` alto para
evitar estol do estabilizador antes da asa.

**Empenagem invertida (``horizontal_tail_inverted``)** — Perfil montado com
curvatura para baixo, gerando carga negativa. O alvo de ``CM`` deixa de ser zero
e passa a ser um valor definido pelo usuário; a proximidade desse alvo recebe
peso dominante.

**Empenagem vertical (``vertical_tail``)** — Perfil simétrico, operação em torno
de ``alpha = 0``; arrasto mínimo e faixa linear ampla são o que importa.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .config import (
    CONFIG_CUSTOM,
    CONFIG_FLYING_WING,
    CONFIG_HTAIL,
    CONFIG_HTAIL_INVERTED,
    CONFIG_VTAIL,
    CONFIG_WING,
    CRITERION_BENEFIT,
    CRITERION_COST,
    CRITERION_MIN_BOUND,
    CRITERION_TARGET,
    AppConfig,
    MetricSpec,
    ObjectiveTerm,
)

#: Piso de sustentação de referência por configuração. ``None`` desativa.
LIFT_FLOORS: Dict[str, Optional[float]] = {
    CONFIG_WING: 0.0,
    CONFIG_FLYING_WING: 0.0,
    CONFIG_HTAIL: None,
    CONFIG_HTAIL_INVERTED: None,
    CONFIG_VTAIL: None,
}

#: Pesos e critérios sugeridos por configuração.
PRESETS: Dict[str, Dict[str, MetricSpec]] = {
    CONFIG_WING: {
        "CLref": MetricSpec(CRITERION_BENEFIT, 0.30),
        "CLmax": MetricSpec(CRITERION_BENEFIT, 0.25),
        "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.20),
        "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.15),
        "CDref": MetricSpec(CRITERION_COST, 0.10),
    },
    CONFIG_FLYING_WING: {
        # Alvo, e não piso. Numa asa voadora o momento precisa ser **levemente**
        # positivo para trimar sem empenagem; "quanto mais positivo, melhor"
        # premia o extremo, e o extremo é um perfil invertido que não sustenta.
        # Um Cm de +0,2 exigiria torção enorme para equilibrar e consumiria toda
        # a sustentação útil.
        "CMref": MetricSpec(CRITERION_TARGET, 0.30, target=0.03),
        "CLmax": MetricSpec(CRITERION_BENEFIT, 0.22),
        "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.20),
        "CLref": MetricSpec(CRITERION_BENEFIT, 0.15),
        "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.13),
    },
    CONFIG_HTAIL: {
        "CDmin": MetricSpec(CRITERION_COST, 0.28),
        "CMref": MetricSpec(CRITERION_TARGET, 0.25, target=0.0),
        "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.20),
        "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.15),
        "CDref": MetricSpec(CRITERION_COST, 0.12),
    },
    CONFIG_HTAIL_INVERTED: {
        "CMref": MetricSpec(CRITERION_TARGET, 0.35, target=-0.08),
        "CDmin": MetricSpec(CRITERION_COST, 0.22),
        "CLmin": MetricSpec(CRITERION_COST, 0.18),
        "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.15),
        "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.10),
    },
    CONFIG_VTAIL: {
        "CDmin": MetricSpec(CRITERION_COST, 0.35),
        "CL_alpha": MetricSpec(CRITERION_BENEFIT, 0.25),
        "CDref": MetricSpec(CRITERION_COST, 0.20),
        "alpha_stall": MetricSpec(CRITERION_BENEFIT, 0.20),
    },
    CONFIG_CUSTOM: {
        "CLmax": MetricSpec(CRITERION_BENEFIT, 0.25),
        "CLref": MetricSpec(CRITERION_BENEFIT, 0.25),
        "CL_CDref": MetricSpec(CRITERION_BENEFIT, 0.25),
        "CDref": MetricSpec(CRITERION_COST, 0.25),
    },
}

PRESET_RATIONALE: Dict[str, str] = {
    CONFIG_WING: (
        "Decolagem em pista curta domina o projeto: prioriza CLmax e CL na faixa "
        "de rotação; eficiência e margem de estol em seguida; arrasto com peso menor."
    ),
    CONFIG_FLYING_WING: (
        "Sem empenagem, a estabilidade longitudinal exige CM controlado — tratado "
        "como restrição de piso (min_bound), não como simples benefício."
    ),
    CONFIG_HTAIL: (
        "Superfície de controle opera em CL baixo: arrasto parasita e simetria de "
        "CM em torno de zero são prioritários; estol tardio evita perda de autoridade."
    ),
    CONFIG_HTAIL_INVERTED: (
        "Carga negativa por projeto: o alvo de CM é diferente de zero e a proximidade "
        "desse alvo domina os pesos."
    ),
    CONFIG_VTAIL: (
        "Perfil simétrico em torno de alpha=0: arrasto mínimo e inclinação de "
        "sustentação (autoridade direcional) definem a escolha."
    ),
    CONFIG_CUSTOM: "Conjunto neutro; o usuário define métricas e pesos.",
}

#: Objetivos padrão do otimizador por configuração.
OPTIMIZER_PRESETS: Dict[str, List[ObjectiveTerm]] = {
    CONFIG_WING: [
        ObjectiveTerm("CLmax", "maximize", 0.40),
        ObjectiveTerm("CLref", "maximize", 0.30),
        ObjectiveTerm("alpha_stall", "maximize", 0.20),
        ObjectiveTerm("CL_CDref", "maximize", 0.10),
    ],
    CONFIG_FLYING_WING: [
        ObjectiveTerm("CL_CDref", "maximize", 0.45),
        ObjectiveTerm("CLmax", "maximize", 0.35),
        ObjectiveTerm("CMref", "target", 0.20, target=0.0),
    ],
    CONFIG_HTAIL: [
        ObjectiveTerm("CDref", "minimize", 0.50),
        ObjectiveTerm("alpha_stall", "maximize", 0.30),
        ObjectiveTerm("CMref", "target", 0.20, target=0.0),
    ],
    CONFIG_HTAIL_INVERTED: [
        ObjectiveTerm("CMref", "target", 0.45, target=-0.08),
        ObjectiveTerm("CDref", "minimize", 0.35),
        ObjectiveTerm("CL_CDref", "maximize", 0.20),
    ],
    CONFIG_VTAIL: [
        ObjectiveTerm("CDmin", "minimize", 0.60),
        ObjectiveTerm("alpha_stall", "maximize", 0.40),
    ],
    CONFIG_CUSTOM: [
        ObjectiveTerm("CL_CDref", "maximize", 1.0),
    ],
}


def apply_configuration_preset(config: AppConfig, configuration: str) -> AppConfig:
    """Aplica o preset de métricas/pesos correspondente à configuração.

    Args:
        config: Configuração a ser modificada **in place**.
        configuration: Uma das constantes ``CONFIG_*``.

    Returns:
        A mesma instância de ``config``, para encadeamento.
    """
    preset = PRESETS.get(configuration, PRESETS[CONFIG_CUSTOM])
    config.topsis.configuration = configuration
    # Cópia profunda para que edições na GUI não contaminem o preset global.
    config.topsis.metrics = {
        name: MetricSpec(
            criterion=spec.criterion,
            weight=spec.weight,
            target=spec.target,
            bound=spec.bound,
            violation_policy=spec.violation_policy,
            penalty_factor=spec.penalty_factor,
            enabled=spec.enabled,
        )
        for name, spec in preset.items()
    }
    config.optimizer.objectives = [
        ObjectiveTerm(o.metric, o.sense, o.weight, o.target)
        for o in OPTIMIZER_PRESETS.get(configuration, OPTIMIZER_PRESETS[CONFIG_CUSTOM])
    ]
    # Onde a intenção é sustentar, um perfil que não sustenta não é candidato.
    # Na empenagem invertida a sustentação negativa é o objetivo, então a
    # barreira fica desligada.
    config.topsis.min_reference_lift = LIFT_FLOORS.get(configuration)
    return config


def preset_rationale(configuration: str) -> str:
    """Texto de justificativa técnica do preset."""
    return PRESET_RATIONALE.get(configuration, PRESET_RATIONALE[CONFIG_CUSTOM])

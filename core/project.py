"""Projetos com nome, presets de qualidade e o assistente de novo projeto.

Um *projeto* é o próprio arquivo de configuração (YAML) com o bloco
``project`` preenchido: nome, perfil ativo e de onde ele veio. Abrir um
projeto é carregar a configuração; salvar é gravá-la. Assim um projeto
continua legível e editável à mão, e qualquer configuração antiga abre como
projeto sem nome.

Presets de qualidade
--------------------

Os três presets mexem **só** no custo das análises (painéis, passo de α,
tamanho das buscas e das amostras), nunca nos critérios de decisão:

========== ======================================================
Rápido     triagem e testes de configuração; números menos finos
Equilibrado o padrão do programa
Preciso    relatório final; 2 a 4× o tempo do equilibrado
========== ======================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.config import AppConfig, FlightPhase

#: Valores por preset: caminho do campo -> (rápido, equilibrado, preciso).
QUALITY_FIELDS: Dict[str, Tuple[Any, Any, Any]] = {
    "xfoil.panels": (160, 220, 300),
    "xfoil.max_iterations": (250, 500, 600),
    "analysis.alpha_step": (0.5, 0.25, 0.25),
    "optimizer.population_size": (4, 6, 10),
    "optimizer.max_iterations": (30, 60, 100),
    "optimizer.stall_generations": (8, 15, 25),
    "construction.monte_carlo.n_realizations": (5, 10, 20),
    "construction.monte_carlo.lot_samples": (15, 30, 60),
    "construction.bootstrap": (100, 300, 1000),
    "topsis.uncertainty.samples": (200, 400, 1000),
    "topsis.weight_sensitivity.n_samples": (500, 2000, 5000),
    "performance.analysis3d.alpha_step": (2.0, 1.0, 0.5),
}

QUALITY_LEVELS = ("Rápido", "Equilibrado", "Preciso")

QUALITY_TEXT = {
    "Rápido": "Triagem e testes. Menos painéis, passo de α 0,5° e buscas curtas: uns 3× mais rápido.",
    "Equilibrado": "O padrão do programa. Bom para o dia a dia do projeto.",
    "Preciso": "Para o relatório final. Mais painéis, buscas e amostras maiores: 2 a 4× mais lento.",
}


def _set_path(config: AppConfig, path: str, value: Any) -> None:
    obj = config
    parts = path.split(".")
    for key in parts[:-1]:
        obj = getattr(obj, key)
    setattr(obj, parts[-1], value)


def _get_path(config: AppConfig, path: str) -> Any:
    obj = config
    for key in path.split("."):
        obj = getattr(obj, key)
    return obj


def apply_quality(config: AppConfig, level: str) -> AppConfig:
    """Aplica um preset de qualidade (``Rápido``, ``Equilibrado`` ou ``Preciso``)."""
    if level not in QUALITY_LEVELS:
        raise ValueError(f"Preset desconhecido: {level}")
    k = QUALITY_LEVELS.index(level)
    for path, values in QUALITY_FIELDS.items():
        try:
            _set_path(config, path, values[k])
        except AttributeError:
            continue
    return config


def detect_quality(config: AppConfig) -> str:
    """Preset cujos valores batem com a configuração, ou ``"personalizado"``."""
    for k, level in enumerate(QUALITY_LEVELS):
        try:
            if all(_get_path(config, p) == v[k] for p, v in QUALITY_FIELDS.items()):
                return level
        except AttributeError:
            continue
    return "personalizado"


@dataclass
class WizardAnswers:
    """Respostas do assistente de novo projeto.

    Attributes:
        name: Nome do projeto.
        mission: Missão do catálogo (``config/missions.yaml``).
        re_min: Reynolds mais baixo do voo (decolagem).
        re_max: Reynolds mais alto do voo (cruzeiro).
        runway_m: Pista disponível [m].
        quality: ``Rápido``, ``Equilibrado`` ou ``Preciso``.
        use_phases: Ponderar as métricas da seleção pelas fases de voo.
    """

    name: str = "Novo projeto"
    mission: str = "carga_maxima"
    re_min: float = 200_000.0
    re_max: float = 450_000.0
    runway_m: float = 60.0
    quality: str = "Equilibrado"
    use_phases: bool = True
    notes: List[str] = field(default_factory=list)


def reynolds(velocity: float, chord: float, nu: float = 1.5e-5) -> float:
    """Reynolds de corda: ``V·c/ν`` (ν do ar a ~20 °C ao nível do mar)."""
    return velocity * chord / nu


def apply_wizard(base: AppConfig, answers: WizardAnswers) -> AppConfig:
    """Monta a configuração de um projeto novo a partir das respostas.

    A missão define métricas e pesos; o Reynolds do XFOIL fica na média
    geométrica da faixa, que é onde o perfil passa mais tempo; as fases de
    voo usam as pontas e o meio da faixa; a pista vai para a missão.
    """
    from core.missions import apply_mission

    if answers.re_min <= 0 or answers.re_max <= 0:
        raise ValueError("Os Reynolds devem ser positivos.")
    re_lo, re_hi = sorted((float(answers.re_min), float(answers.re_max)))
    config = apply_mission(base.copy(), answers.mission)
    re_mid = (re_lo * re_hi) ** 0.5
    config.xfoil.reynolds = round(re_mid, -3)
    phases = config.topsis.flight_phases
    phases.enabled = bool(answers.use_phases) and re_hi / re_lo > 1.15
    phases.phases = [FlightPhase("decolagem", round(re_lo, -3), 0.4),
                     FlightPhase("subida", round(re_mid, -3), 0.2),
                     FlightPhase("cruzeiro", round(re_hi, -3), 0.4)]
    config.optimizer.multipoint.points = [FlightPhase("decolagem", round(re_lo, -3), 0.5),
                                          FlightPhase("cruzeiro", round(re_hi, -3), 0.5)]
    if answers.runway_m > 0:
        config.performance.mission.runway_length_m = float(answers.runway_m)
    apply_quality(config, answers.quality)
    config.project.name = answers.name.strip() or "Novo projeto"
    config.project.preset = f"{answers.mission} · {answers.quality}"
    config.project.active_airfoil = ""
    config.project.active_source = ""
    config.validate()
    return config


def project_title(config: AppConfig, path: Optional[Path] = None) -> str:
    name = (config.project.name or "").strip()
    if not name and path is not None:
        name = Path(path).stem
    return name or "sem nome"

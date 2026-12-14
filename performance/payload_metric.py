"""Carga útil de um perfil como métrica de decisão (seleção e otimização).

Usa o mesmo caminho da subaba Missão › Carga útil: a polar 2D do perfil vira
a aerodinâmica da asa finita (``performance.aircraft``: área, envergadura,
Oswald, CD0 extra, fator de CLmax 3D) e a carga útil máxima sai da corrida de
decolagem com a propulsão e a pista de ``performance.mission``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)


class PayloadEvaluator:
    """Calcula a carga útil [kg] de cada perfil a partir da polar (atmosfera e tração em cache)."""

    def __init__(self, performance, base_dir: Optional[Path] = None) -> None:
        from performance.atmosphere import isa_conditions
        from performance.propulsion import build_thrust_model

        self.performance = performance
        m = performance.mission
        _t, _p, self.density = isa_conditions(m.altitude_m, m.temperature_offset_c)
        self.thrust = build_thrust_model(performance.propulsion, base_dir, self.density)

    def __call__(self, polar, metrics: Mapping[str, float]) -> float:
        from pipelines.mission import _evaluate_profile

        try:
            res = _evaluate_profile(polar, dict(metrics), self.performance, self.thrust, self.density)
            value = float(res.payload_kg)
            return value if math.isfinite(value) else float("nan")
        except Exception as exc:  # noqa: BLE001 - um perfil sem carga útil não derruba a seleção
            logger.warning("Carga útil de %s não calculada: %s", getattr(polar, "name", "?"), exc)
            return float("nan")

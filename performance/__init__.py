"""Desempenho de missão: da polar do perfil à carga útil em quilogramas.

O módulo fecha a distância entre o que o XFOIL calcula e o que a competição
pontua. Um ranking em ``CL/CD`` responde "qual perfil é mais eficiente"; a
pergunta que decide o projeto é **quantos quilos o avião levanta dentro da
pista disponível**. São perguntas diferentes, e nem sempre têm a mesma
resposta: um perfil com ``CL/CD`` alto e ``CLmax`` modesto perde para um perfil
mais arrastado e mais sustentador, porque a corrida de decolagem é governada
pelo ``CLmax`` (que fixa a velocidade de rotação) muito mais do que pela
eficiência em cruzeiro.

Cadeia de cálculo::

    POLAR 2D -> ASA FINITA (CL, CD induzido) -> AERONAVE (+CD0 extra)
    -> CORRIDA DE DECOLAGEM -> SUBIDA -> CARGA ÚTIL MÁXIMA
"""

from __future__ import annotations

from performance.aerodynamics import AircraftAerodynamics
from performance.atmosphere import air_density, isa_conditions
from performance.payload import PayloadResult, maximum_payload
from performance.propulsion import ThrustModel
from performance.takeoff import ClimbResult, TakeoffResult, climb_rate, takeoff_run

__all__ = [
    "AircraftAerodynamics",
    "ClimbResult",
    "PayloadResult",
    "TakeoffResult",
    "ThrustModel",
    "air_density",
    "climb_rate",
    "isa_conditions",
    "maximum_payload",
    "takeoff_run",
]

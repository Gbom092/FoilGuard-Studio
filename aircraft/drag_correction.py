r"""Correção do arrasto de perfil das seções, calibrada com ensaio de túnel.

XFOIL e NeuralFoil dão arrasto de perfil baixo no trecho colado. Contra ensaio:

* Eppler 387, NASA TM-4062, CL de 0,25 a 0,9: 10 % abaixo a Re 200 mil e 11 %
  a Re 300 mil (os dois solvers);
* as asas do NACA TN 1270, Re 3 a 4 milhões: CDmin 18 % abaixo.

Vira um fator que cresce com o Reynolds, com reta em :math:`\\log Re` entre os
dois grupos. Não há ensaio aqui entre 300 mil e 3 milhões: nessa faixa o fator é
interpolado. Perto do estol os solvers já não erram para baixo, então o fator
volta a 1 até o ``clmax``.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

#: ``(Reynolds, fator)``; constante fora da faixa.
FACTORS = ((2.5e5, 1.11), (4.0e6, 1.22))
#: Fração do ``clmax`` em que o fator começa a voltar a 1.
FADE = 0.75


def factor_for(reynolds: float) -> float:
    x = [math.log(p[0]) for p in FACTORS]
    return float(np.interp(math.log(max(float(reynolds), 1.0)), x, [p[1] for p in FACTORS]))


def corrected(section, reynolds: float):
    """Cópia da :class:`~aircraft.strip.SectionPolar` com o arrasto corrigido."""
    if section.cl.size < 3:
        return section
    k = factor_for(reynolds)
    peak = np.where(section.cl >= 0, max(section.cl_max, 1e-6), min(section.cl_min, -1e-6))
    use = section.cl / peak                 # fração do clmax (ou do clmin)
    w = np.clip((1.0 - use) / (1.0 - FADE), 0.0, 1.0)
    return dataclasses.replace(section, cd=section.cd * (1.0 + (k - 1.0) * w))

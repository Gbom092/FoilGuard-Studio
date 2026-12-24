r"""Correção do :math:`c_{l\max}` das seções, calibrada com ensaio de túnel.

O XFOIL e o NeuralFoil erram o ``clmax`` para cima: o método integral de camada
limite segura a separação turbulenta mais do que o túnel mostra. O erro cresce
com a espessura do perfil. Aqui ele vira um fator por espessura,

.. math:: c_{l\max}^{corr} = k(t/c)\; c_{l\max},

ajustado para que o CLmax das sete asas do NACA TN 1270 (raiz de 14,7 % a 24 %,
Re 3 a 4 milhões) saia sem viés, e ancorado em perfis finos a Re baixo: Eppler
387 (9 %) no LTPT da NASA, TM-4062 (ensaio / XFOIL = 0,92 a 0,94), e S1223
(12 %) em Guglielmo e Selig, 1997 (0,96).

A curva só muda perto do estol. Até ``KNEE`` do ``clmax`` a seção fica igual;
dali em diante o excesso é comprimido até o pico cair no valor corrigido, no
mesmo ângulo. Assim a inclinação, o arrasto por ângulo e o ângulo do pico não
mudam, e a asa inteira (carga das faixas, trimagem, V de estol, decolagem) segue
da mesma tabela, sem correção por fora do CLmax da aeronave.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, Tuple

import numpy as np

#: Fração do ``clmax`` abaixo da qual a seção não muda.
KNEE = 0.70
#: ``(espessura [% da corda], fator)``; reta entre os pontos, constante fora
#: deles. XFOIL e NeuralFoil dão o mesmo ``clmax`` (diferença de 1 % nos NACA
#: 44xx a Re 4 milhões), então a tabela vale para os dois.
FACTORS: Tuple[Tuple[float, float], ...] = ((12.0, 0.95), (15.0, 0.89), (24.0, 0.78))
#: Desvio que sobra depois da correção [fração do CLmax]; nas sete asas o maior
#: foi 3,5 %.
SPREAD = 0.05


def factor_for(thickness: float) -> float:
    """Fator de ``clmax`` para a espessura ``t/c`` (fração da corda)."""
    return float(np.interp(100.0 * float(thickness), [p[0] for p in FACTORS], [p[1] for p in FACTORS]))


def thickness_of(airfoil) -> float:
    """Espessura máxima ``t/c`` do perfil."""
    xy = np.asarray(airfoil.coords, float)
    k = int(np.argmin(xy[:, 0]))
    up, lo = xy[: k + 1][::-1], xy[k:]
    if up.shape[0] < 3 or lo.shape[0] < 3:
        return 0.12
    chord = max(float(np.ptp(xy[:, 0])), 1e-9)
    x = np.linspace(xy[k, 0], xy[k, 0] + 0.98 * chord, 120)
    t = np.abs(np.interp(x, up[:, 0], up[:, 1]) - np.interp(x, lo[:, 0], lo[:, 1]))
    return float(t.max() / chord)


def clmax_factor(analysis, airfoil) -> float:
    """Fator pedido na configuração; 1 com a correção desligada."""
    mode = getattr(analysis, "clmax_correction", "")
    if mode == "manual":
        return float(analysis.clmax_factor)
    if mode == "ensaios":
        return factor_for(thickness_of(airfoil))
    return 1.0


def _squeeze(cl: np.ndarray, peak: float, k: float) -> np.ndarray:
    """Comprime ``cl`` acima de ``KNEE·peak`` até o pico valer ``k·peak``."""
    if not math.isfinite(peak) or peak <= 0:
        return cl
    # Fator baixo: o joelho desce junto, para a curva continuar crescente.
    knee = min(KNEE, k - 0.10) * peak
    top = peak - knee
    x = np.clip((cl - knee) / top, 0.0, None)
    # y(0)=0, y'(0)=1, y(1)=r: sai da reta sem quina e continua crescente.
    r = (k * peak - knee) / top
    n = 1.0 / max(r, 1e-3)
    y = np.where(x <= 1.0, (1.0 - (1.0 - np.minimum(x, 1.0)) ** n) / n, x * r)
    return np.where(cl > knee, knee + top * y, cl)


def corrected(section, k: float):
    """Cópia da :class:`~aircraft.strip.SectionPolar` com o ``clmax`` × ``k``."""
    if abs(k - 1.0) < 1e-6 or section.cl.size < 3:
        return section
    if k > 1.0:  # fator manual acima de 1: esticar, sem quina a cuidar
        knee = KNEE * section.cl_max
        g = (k * section.cl_max - knee) / max(section.cl_max - knee, 1e-9)
        cl = np.where(section.cl > knee, knee + (section.cl - knee) * g, section.cl)
        return dataclasses.replace(section, cl=cl, cl_max=k * section.cl_max)
    cl = _squeeze(section.cl, section.cl_max, k)
    # Lado negativo: o mesmo erro, com o pico em módulo.
    cl = np.where(section.cl < 0, -_squeeze(-section.cl, abs(section.cl_min), k) if section.cl_min < 0 else cl, cl)
    # Estritamente crescente: as buscas por ``cl`` interpolam nesta curva.
    cl = np.maximum.accumulate(cl + 1e-9 * np.arange(cl.size))
    return dataclasses.replace(section, cl=cl, cl_max=k * section.cl_max,
                               cl_min=k * section.cl_min if section.cl_min < 0 else section.cl_min)


def band(cl_max: float, mode: str, thickness: float = 0.12) -> Tuple[float, float]:
    """Faixa em que o CLmax real deve cair, dado o calculado."""
    if mode:
        return cl_max * (1 - SPREAD), cl_max * (1 + SPREAD)
    k = factor_for(thickness)
    return cl_max * (k - SPREAD), cl_max * min(1.0, k + SPREAD)


def key_of(config) -> Tuple:
    """Identifica as correções da polar, para saber se uma análise ainda vale."""
    extra = round(float(getattr(config.performance.drag, "flight_cd0", 0.0)), 6)
    drag = ("arrasto",) if getattr(config.analysis, "drag_correction", False) else ()
    return _clmax_key(config.analysis) + drag + ((extra,) if extra else ())


def _clmax_key(analysis) -> Tuple:
    mode = str(getattr(analysis, "clmax_correction", "") or "")
    return (mode, round(float(analysis.clmax_factor), 4)) if mode == "manual" else (mode,)


def describe(analysis, cl_max: float, airfoils) -> Dict[str, str]:
    """Linhas do resumo: a correção aplicada e a faixa provável do CLmax."""
    if not math.isfinite(cl_max):
        return {}
    mode = str(getattr(analysis, "clmax_correction", "") or "")
    t = float(np.mean([thickness_of(a) for a in airfoils])) if airfoils else 0.12
    lo, hi = band(cl_max, mode, t)
    text = {"": "nenhuma (valor direto do solver)",
            "ensaios": f"calibrada com ensaios, × {factor_for(t):.2f} nas seções da asa",
            "manual": f"manual, × {float(getattr(analysis, 'clmax_factor', 1.0)):.2f} nas seções"}[mode]
    drag = ({"Correção do arrasto de perfil": "calibrada com ensaios"}
            if getattr(analysis, "drag_correction", False) else {})
    return {**drag, "Correção do CLmax": text.replace(".", ","),
            "CLmax provável em voo": f"{lo:.2f} a {hi:.2f}".replace(".", ",")}

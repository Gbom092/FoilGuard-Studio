r"""Simulação de imprecisões construtivas e índice de sensibilidade.

Este módulo articula os três modelos de defeito (:mod:`construction.roughness`,
:mod:`construction.waviness`, :mod:`construction.leading_edge`), executa as
análises 2D no XFOIL e quantifica a degradação.

Três grandezas distintas — e é essencial não confundi-las
----------------------------------------------------------

**Desempenho absoluto**
    As métricas do perfil ideal (``CLmax``, ``CL/CD``…). Responde: *este perfil
    é bom?*

**Degradação relativa**
    A variação percentual de cada métrica quando o defeito é introduzido.
    Responde: *quanto este perfil piora com esse defeito?*

**Robustez construtiva**
    O inverso do índice agregado de degradação. Responde: *quanto o desempenho
    deste perfil depende da qualidade da construção?*

Um perfil pode ter desempenho absoluto excelente e robustez péssima — típico de
perfis muito arqueados e finos, de alta sustentação, cuja bolha laminar é
sensível a qualquer perturbação. Para uma equipe com processo de fabricação
limitado, o segundo colocado robusto costuma render mais pontos que o primeiro
colocado frágil.

Índice de sensibilidade
-----------------------

Para o perfil :math:`i`, o defeito :math:`d` e a métrica :math:`k`, define-se a
degradação normalizada (sempre :math:`\ge 0`, 0 = sem perda):

.. math::

    g_{ikd} = \max\left(0,\; -\,u_{ikd}\right), \qquad
    u_{ikd} = \frac{f_{ikd} - f_{ik}^{0}}{|f_{ik}^{0}| + \epsilon}\,\sigma_k

com :math:`\sigma_k = +1` para métricas de benefício e :math:`-1` para métricas
de custo. O índice do perfil é

.. math::

    S_i = \sum_k \omega_k \,\Phi_d\bigl(g_{ikd}\bigr)

onde :math:`\Phi_d` agrega os defeitos pela **média** (exposição típica) ou pelo
**pior caso** (projeto conservador), conforme ``aggregate_worst_case``.

**Menor** :math:`S_i` **significa maior robustez construtiva.**
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.config import AppConfig, ConstructionConfig
from core.logging_setup import get_logger
from construction.leading_edge import apply_leading_edge_defect, leading_edge_levels
from construction.roughness import (
    RoughnessLevel,
    apply_roughness,
    roughness_levels,
)
from construction.roughness import transition_position
from construction.shape_errors import (
    apply_bump,
    apply_camber_error,
    apply_step,
    apply_thickness_error,
    latin_hypercube,
    signed_levels,
)
from construction.trailing_edge import apply_trailing_gap, trailing_gap_levels
from construction.waviness import (
    apply_waviness,
    bay_count,
    lhs_bay_amplitudes,
    waviness_levels,
)
from xfoil.geometry import Airfoil
from xfoil.polar import Polar, compute_metrics
from xfoil.runner import AnalysisRequest, XfoilRunner

logger = get_logger(__name__)

EPS = 1e-9

#: Direção de cada métrica para o cálculo da degradação.
#: ``+1`` = quanto maior melhor; ``-1`` = quanto menor melhor.
METRIC_SENSE: Dict[str, int] = {
    "CLmax": +1,
    "CLref": +1,
    "CLmean": +1,
    "CL_CDref": +1,
    "CL_CDmax": +1,
    "alpha_stall": +1,
    "CL_alpha": +1,
    "CDmin": -1,
    "CDref": -1,
    "CDmax": -1,
    "CD_at_CLmax": -1,
    "stall_sharpness": -1,
    "CD_slope_ref": -1,
    "alpha_CLmax": +1,
    # Momento: mais negativo = mais carga de trimagem na empenagem = pior.
    "CMref": +1,
    "CMmin": +1,
    "CMmean": +1,
    "payload_kg": +1,
}

#: Piso do denominador da variação relativa. Métricas que podem estar perto de
#: zero (momento, CL de referência de perfis simétricos) teriam variação
#: relativa explosiva: um CM de -0,002 que vai a -0,012 viraria "-500%". O
#: piso converte a variação em fração de uma escala física típica.
METRIC_FLOOR: Dict[str, float] = {
    "CMref": 0.05,
    "CMmin": 0.05,
    "CMmean": 0.05,
    "CLref": 0.10,
    "CLmean": 0.10,
    "payload_kg": 1.0,
}

#: Parâmetro que mede a intensidade de cada família de defeito (fração da corda).
INTENSITY_KEY: Dict[str, str] = {
    "roughness": "k",
    "waviness": "amplitude",
    "leading_edge": "amplitude",
    "trailing_gap": "gap",
    "thickness": "delta",
    "camber": "delta",
    "step": "height",
}

#: Famílias com nível de sinal (para mais e para menos do nominal).
SIGNED_FAMILIES = ("thickness", "camber", "step")

#: Nome legível e grandeza da intensidade de cada família.
FAMILY_LABELS: Dict[str, str] = {
    "roughness": "Rugosidade (k/c)",
    "waviness": "Ondulação entre nervuras (amplitude/c)",
    "leading_edge": "Defeito no bordo de ataque (amplitude/c)",
    "trailing_gap": "Folga no bordo de fuga (gap/c)",
    "thickness": "Espessura máxima (Δt/c)",
    "camber": "Arqueamento máximo (Δf/c)",
    "step": "Degrau/junta (altura/c)",
    "combined": "Todos combinados (severidade máxima)",
}


def defect_intensity(case: "DefectCase") -> float:
    """Intensidade do defeito em fração da corda (``nan`` para o combinado)."""
    key = INTENSITY_KEY.get(case.family)
    if key is None:
        return float("nan")
    return abs(float(case.parameters.get(key, float("nan"))))


def signed_intensity(case: "DefectCase") -> float:
    """Intensidade com sinal nas famílias de nível ±; módulo nas demais."""
    if case.family in SIGNED_FAMILIES:
        return float(case.parameters.get(INTENSITY_KEY[case.family], float("nan")))
    return defect_intensity(case)


@dataclass
class DefectCase:
    """Um caso de defeito a simular.

    Attributes:
        label: Identificador legível (usado em arquivos e gráficos).
        family: ``baseline``, ``roughness``, ``waviness``, ``leading_edge`` ou
            ``combined``.
        airfoil: Geometria já deformada.
        xtr_top: Transição forçada no extradorso (efeito da rugosidade).
        xtr_bottom: Transição forçada no intradorso.
        parameters: Parâmetros que geraram o caso (vão para o relatório).
    """

    label: str
    family: str
    airfoil: Airfoil
    xtr_top: Optional[float] = None
    xtr_bottom: Optional[float] = None
    parameters: Dict[str, float] = field(default_factory=dict)
    #: Índice da realização de Monte Carlo (0 quando determinístico).
    realization: int = 0
    #: Rótulo do caso sem o sufixo de realização, usado para agregar.
    base_label: str = ""

    def __post_init__(self) -> None:
        if not self.base_label:
            self.base_label = self.label


@dataclass
class DefectOutcome:
    """Resultado da análise de um caso de defeito.

    Attributes:
        case: Caso simulado.
        polar: Polar obtida (``status`` indica falha).
        metrics: Métricas calculadas.
        degradation: Degradação normalizada por métrica (>= 0).
        deltas: Variação absoluta por métrica.
        percent: Variação percentual com sinal (negativo = piora).
    """

    case: DefectCase
    polar: Polar
    metrics: Dict[str, float] = field(default_factory=dict)
    degradation: Dict[str, float] = field(default_factory=dict)
    deltas: Dict[str, float] = field(default_factory=dict)
    percent: Dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` se a análise convergiu."""
        return self.polar.status != "failed" and bool(self.metrics)


@dataclass
class ProfileSensitivity:
    """Sensibilidade construtiva de um perfil.

    Attributes:
        profile: Nome do perfil.
        baseline_metrics: Métricas do perfil ideal (desempenho absoluto).
        outcomes: Resultados por caso de defeito.
        sensitivity_index: Índice agregado :math:`S_i` (menor = mais robusto).
        by_family: Índice parcial por família de defeito.
        per_metric: Degradação média por métrica.
        failed_cases: Casos que não convergiram.
    """

    profile: str
    baseline_metrics: Dict[str, float]
    outcomes: List[DefectOutcome] = field(default_factory=list)
    sensitivity_index: float = float("nan")
    #: Desvio-padrão do índice entre realizações de Monte Carlo (0 sem MC).
    sensitivity_std: float = 0.0
    #: Número de realizações por caso de defeito.
    n_realizations: int = 1
    by_family: Dict[str, float] = field(default_factory=dict)
    per_metric: Dict[str, float] = field(default_factory=dict)
    failed_cases: List[str] = field(default_factory=list)
    #: Amostras de lote (todos os defeitos sorteados juntos, LHS). Não entram
    #: no índice: servem à envoltória das polares e à taxa de aprovação.
    lot: List["DefectOutcome"] = field(default_factory=list)
    #: Calombo varrido ao longo da corda (mapa de zonas críticas).
    chordwise: List["DefectOutcome"] = field(default_factory=list)
    #: Modelo de transição da rugosidade usado (``critical`` ou ``empirical``).
    roughness_model: str = ""
    #: Ruído numérico: maior variação [%] de cada métrica do perfil ideal só
    #: por mudar o painelamento do XFOIL.
    noise_percent: Dict[str, float] = field(default_factory=dict)
    #: Reynolds adicionais: ``{Re: {"baseline": métricas, "<família>": % por métrica}}``.
    by_reynolds: Dict[float, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    #: Transição da rugosidade por faixa de α: ``[(α0, α1, α da camada limite)]``.
    transition_bands: List[Tuple[float, float, float]] = field(default_factory=list)
    #: Casos refeitos (``rótulo -> "convergiu" | "falhou de novo"``).
    retried: Dict[str, str] = field(default_factory=dict)

    @property
    def robustness(self) -> float:
        """Robustez construtiva = ``1 / (1 + S_i)``, em ``(0, 1]``."""
        if not math.isfinite(self.sensitivity_index):
            return float("nan")
        return float(1.0 / (1.0 + max(0.0, self.sensitivity_index)))

    def summary_row(self) -> Dict[str, object]:
        """Linha da tabela de ranking de robustez."""
        row: Dict[str, object] = {
            "profile": self.profile,
            "sensitivity_index": self.sensitivity_index,
            "sensitivity_std": self.sensitivity_std,
            "robustness": self.robustness,
            "n_cases": len(self.outcomes),
            "n_realizations": self.n_realizations,
            "n_failed": len(self.failed_cases),
        }
        for metric, value in self.baseline_metrics.items():
            row[f"baseline_{metric}"] = value
        for family, value in self.by_family.items():
            row[f"sensitivity_{family}"] = value
        for metric, value in self.per_metric.items():
            row[f"degradation_{metric}"] = value
        return row


# --------------------------------------------------------------------------- #
# Geração dos casos
# --------------------------------------------------------------------------- #


def generate_defect_cases(
    airfoil: Airfoil,
    config: ConstructionConfig,
    baseline_xtr: Tuple[float, float] = (1.0, 1.0),
    transition=None,
) -> List[DefectCase]:
    """Gera todos os casos de defeito para um perfil.

    Produz, nesta ordem: o perfil ideal, um caso por nível de rugosidade, um por
    amplitude de abaulamento, um por amplitude de protuberância no bordo de
    ataque e, se habilitado, o caso combinado com a severidade máxima de cada
    família.

    Args:
        airfoil: Perfil ideal, já validado.
        config: Configuração dos defeitos.
        baseline_xtr: Transição do perfil liso ``(extradorso, intradorso)``.

    Returns:
        Lista de :class:`DefectCase`.
    """
    cases: List[DefectCase] = [
        DefectCase(label="baseline", family="baseline", airfoil=airfoil.copy())
    ]

    rough_levels: List[RoughnessLevel] = roughness_levels(
        config.roughness, baseline_xtr[0], baseline_xtr[1], transition
    )
    for level in rough_levels:
        cases.append(
            DefectCase(
                label=level.label,
                family="roughness",
                airfoil=apply_roughness(
                    airfoil, level.k, config.roughness, f"__{level.label}"
                ),
                xtr_top=level.xtr_top,
                xtr_bottom=level.xtr_bottom,
                parameters={"k": level.k, "xtr_top": level.xtr_top,
                            "xtr_bottom": level.xtr_bottom},
            )
        )

    monte_carlo = config.monte_carlo
    n_realizations = (
        max(1, monte_carlo.n_realizations) if monte_carlo.enabled else 1
    )
    n_bays = bay_count(config.waviness, config.waviness.chord_mm or None)
    use_lhs = n_realizations > 1 and monte_carlo.sampling == "lhs"

    for amplitude in waviness_levels(config.waviness):
        base_label = f"waviness_a{amplitude:+.4f}"
        lhs = (
            lhs_bay_amplitudes(
                n_realizations, n_bays, config.waviness,
                np.random.default_rng(monte_carlo.random_seed + int(amplitude * 1e6)),
            )
            if use_lhs else None
        )
        for realization in range(n_realizations):
            # A semente combina caso e realização: reprodutível, mas distinta
            # entre amplitudes — do contrário todos os níveis compartilhariam
            # exatamente o mesmo padrão de vãos, subestimando a variabilidade.
            seed = (
                None
                if n_realizations == 1
                else monte_carlo.random_seed + realization * 977 + int(amplitude * 1e6)
            )
            label = (
                base_label if n_realizations == 1 else f"{base_label}_r{realization:02d}"
            )
            cases.append(
                DefectCase(
                    label=label,
                    base_label=base_label,
                    family="waviness",
                    realization=realization,
                    airfoil=apply_waviness(
                        airfoil, amplitude, config.waviness, f"__{label}",
                        chord_mm=config.waviness.chord_mm or None,
                        seed=seed,
                        bay_values=lhs[realization] if lhs is not None else None,
                    ),
                    parameters={"amplitude": amplitude, "n_bays": float(n_bays)},
                )
            )

    for amplitude in leading_edge_levels(config.leading_edge):
        label = f"le_defect_a{amplitude:+.4f}"
        cases.append(
            DefectCase(
                label=label,
                family="leading_edge",
                airfoil=apply_leading_edge_defect(
                    airfoil, amplitude, config.leading_edge, f"__{label}"
                ),
                parameters={
                    "amplitude": amplitude,
                    "position": config.leading_edge.position,
                    "width": config.leading_edge.width,
                },
            )
        )

    for gap in trailing_gap_levels(config.trailing_gap):
        label = f"trailing_gap_g{gap:+.4f}"
        cases.append(
            DefectCase(
                label=label,
                base_label=label,
                family="trailing_gap",
                airfoil=apply_trailing_gap(
                    airfoil, gap, config.trailing_gap, f"__{label}"
                ),
                parameters={"gap": gap, "ramp": config.trailing_gap.ramp_length},
            )
        )

    for delta in signed_levels(config.thickness.deltas, config.thickness.enabled):
        label = f"thickness_d{delta:+.4f}"
        cases.append(DefectCase(
            label=label, family="thickness",
            airfoil=apply_thickness_error(airfoil, delta, f"__{label}"),
            parameters={"delta": delta},
        ))

    for delta in signed_levels(config.camber.deltas, config.camber.enabled):
        label = f"camber_d{delta:+.4f}"
        cases.append(DefectCase(
            label=label, family="camber",
            airfoil=apply_camber_error(airfoil, delta, f"__{label}"),
            parameters={"delta": delta},
        ))

    st = config.step
    for height in signed_levels(st.heights, st.enabled):
        label = f"step_h{height:+.5f}"
        cases.append(DefectCase(
            label=label, family="step",
            airfoil=apply_step(airfoil, height, st.position, st.length, st.ramp,
                               st.surface, f"__{label}"),
            parameters={"height": height, "position": st.position, "length": st.length},
        ))

    if config.include_combined:
        combined = _build_combined_case(airfoil, config, rough_levels)
        if combined is not None:
            cases.append(combined)

    logger.info("%s: %d caso(s) de defeito gerado(s).", airfoil.name, len(cases))
    return cases


def _build_combined_case(
    airfoil: Airfoil,
    config: ConstructionConfig,
    rough_levels: Sequence[RoughnessLevel],
) -> Optional[DefectCase]:
    """Combina a severidade máxima de cada família habilitada."""
    current = airfoil
    parameters: Dict[str, float] = {}
    xtr_top = xtr_bottom = None
    applied = False

    wav = waviness_levels(config.waviness)
    if wav:
        amplitude = wav[-1]
        current = apply_waviness(current, amplitude, config.waviness, "")
        parameters["waviness_amplitude"] = amplitude
        applied = True

    le = leading_edge_levels(config.leading_edge)
    if le:
        amplitude = le[-1]
        current = apply_leading_edge_defect(
            current, amplitude, config.leading_edge, ""
        )
        parameters["le_amplitude"] = amplitude
        applied = True

    gaps = trailing_gap_levels(config.trailing_gap)
    if gaps:
        gap = gaps[-1]
        current = apply_trailing_gap(current, gap, config.trailing_gap, "")
        parameters["trailing_gap"] = gap
        applied = True

    def largest(values):
        return max(values, key=abs) if values else None

    d = largest(signed_levels(config.thickness.deltas, config.thickness.enabled))
    if d is not None:
        current = apply_thickness_error(current, d)
        parameters["thickness_delta"] = d
        applied = True
    d = largest(signed_levels(config.camber.deltas, config.camber.enabled))
    if d is not None:
        current = apply_camber_error(current, d)
        parameters["camber_delta"] = d
        applied = True
    st = config.step
    h = largest(signed_levels(st.heights, st.enabled))
    if h is not None:
        current = apply_step(current, h, st.position, st.length, st.ramp, st.surface)
        parameters["step_height"] = h
        applied = True

    if rough_levels:
        level = rough_levels[-1]
        current = apply_roughness(current, level.k, config.roughness, "")
        xtr_top, xtr_bottom = level.xtr_top, level.xtr_bottom
        parameters["roughness_k"] = level.k
        applied = True

    if not applied:
        return None

    return DefectCase(
        label="combined_all",
        family="combined",
        airfoil=Airfoil(f"{airfoil.name}__combined_all", current.coords, airfoil.source),
        xtr_top=xtr_top,
        xtr_bottom=xtr_bottom,
        parameters=parameters,
    )


#: Nome curto de cada parâmetro sorteado no lote (e do caso combinado).
LOT_PARAM_LABELS: Dict[str, str] = {
    "roughness_k": "rugosidade",
    "waviness_amplitude": "ondulação",
    "le_amplitude": "bordo de ataque",
    "trailing_gap": "folga no BF",
    "thickness_delta": "espessura",
    "camber_delta": "arqueamento",
    "step_height": "degrau",
}


def describe_case(case: "DefectCase", config: Optional[ConstructionConfig] = None) -> str:
    """Imperfeições de um caso em texto, para tabelas de falhas.

    No lote e no caso combinado lista cada defeito com o valor em % da corda
    e, com ``config``, a posição dentro da faixa sorteada (100% = extremo),
    do mais extremo para o menos: o primeiro é o suspeito mais provável de
    uma falha de convergência.
    """
    p = case.parameters
    if case.family in ("lot", "combined"):
        ranges = lot_ranges(config) if config is not None else {}
        items = []
        for key, label in LOT_PARAM_LABELS.items():
            if key not in p:
                continue
            v = float(p[key])
            frac = None
            if key in ranges:
                lo, hi = ranges[key]
                edge = hi if v >= 0 else lo
                frac = abs(v / edge) if edge else None
            items.append((frac if frac is not None else -1.0, label, v, frac))
        items.sort(key=lambda t: -t[0])
        parts = []
        for _, label, v, frac in items:
            txt = f"{label} {100 * v:+.3g}%c" if key_signed(label) else f"{label} {100 * v:.3g}%c"
            if frac is not None:
                txt += f" ({100 * frac:.0f}% da faixa)"
            parts.append(txt)
        return "; ".join(parts)
    if case.family == "chordwise":
        return f"calombo de {100 * float(p.get('amplitude', 0)):.2g}%c em x/c = {float(p.get('x', 0)):.2f}"
    x = signed_intensity(case)
    label = FAMILY_LABELS.get(case.family, case.family).split(" (")[0]
    if math.isfinite(x):
        return f"{label} {100 * x:+.3g}%c" if case.family in SIGNED_FAMILIES else f"{label} {100 * x:.3g}%c"
    return label


def key_signed(label: str) -> bool:
    return label in ("espessura", "arqueamento", "degrau")


def lot_ranges(config: ConstructionConfig) -> Dict[str, Tuple[float, float]]:
    """Faixa de cada defeito habilitado no lote: ``{parâmetro: (mín, máx)}``.

    Famílias de nível positivo vão de 0 ao maior nível; as de nível ± vão do
    menor ao maior nível configurado.
    """
    out: Dict[str, Tuple[float, float]] = {}
    r = config.roughness
    if r.enabled:
        out["roughness_k"] = (0.0, float(r.k_max))
    w = waviness_levels(config.waviness)
    if w:
        out["waviness_amplitude"] = (0.0, float(w[-1]))
    le = leading_edge_levels(config.leading_edge)
    if le:
        out["le_amplitude"] = (0.0, float(le[-1]))
    g = trailing_gap_levels(config.trailing_gap)
    if g:
        out["trailing_gap"] = (0.0, float(g[-1]))
    for key, values, on in (
        ("thickness_delta", config.thickness.deltas, config.thickness.enabled),
        ("camber_delta", config.camber.deltas, config.camber.enabled),
        ("step_height", config.step.heights, config.step.enabled),
    ):
        lv = signed_levels(values, on)
        if lv:
            lo, hi = min(lv), max(lv)
            out[key] = (min(lo, 0.0), max(hi, 0.0))
    return out


def generate_lot_cases(
    airfoil: Airfoil,
    config: ConstructionConfig,
    baseline_xtr: Tuple[float, float] = (1.0, 1.0),
    transition=None,
) -> List[DefectCase]:
    """Amostras de um lote fabricado: todos os defeitos ao mesmo tempo.

    Cada amostra sorteia, por hipercubo latino (ou sorteio puro, conforme
    ``monte_carlo.sampling``), um valor de cada defeito dentro da sua faixa
    (:func:`lot_ranges`), mais a variação entre vãos da ondulação.
    """
    mc = config.monte_carlo
    n = int(mc.lot_samples) if mc.enabled else 0
    ranges = lot_ranges(config)
    if n <= 0 or not ranges:
        return []
    rng = np.random.default_rng(mc.random_seed + 7919)
    keys = list(ranges)
    u = (latin_hypercube(n, len(keys), rng) if mc.sampling == "lhs"
         else rng.random((n, len(keys))))
    n_bays = bay_count(config.waviness, config.waviness.chord_mm or None)
    bays = (lhs_bay_amplitudes(n, n_bays, config.waviness, rng)
            if mc.sampling == "lhs" else [None] * n)
    cases: List[DefectCase] = []
    for i in range(n):
        p: Dict[str, float] = {}
        for j, k in enumerate(keys):
            dist = (mc.distributions or {}).get(k)
            if dist and float(dist.get("std", 0)) > 0:
                from scipy.stats import norm

                v = float(dist.get("mean", 0.0)) + float(dist["std"]) * float(
                    norm.ppf(min(max(u[i, j], 1e-6), 1 - 1e-6)))
                if ranges[k][0] >= 0:
                    v = max(v, 0.0)  # defeitos sem sinal não ficam negativos
                p[k] = v
            else:
                p[k] = ranges[k][0] + u[i, j] * (ranges[k][1] - ranges[k][0])
        cur = airfoil
        if p.get("thickness_delta"):
            cur = apply_thickness_error(cur, p["thickness_delta"])
        if p.get("camber_delta"):
            cur = apply_camber_error(cur, p["camber_delta"])
        if p.get("waviness_amplitude"):
            cur = apply_waviness(
                cur, p["waviness_amplitude"], config.waviness, "",
                chord_mm=config.waviness.chord_mm or None,
                seed=None if bays[i] is not None else mc.random_seed + 31 * i + 1,
                bay_values=bays[i],
            )
        if p.get("le_amplitude"):
            cur = apply_leading_edge_defect(cur, p["le_amplitude"], config.leading_edge, "")
        if p.get("step_height"):
            st = config.step
            cur = apply_step(cur, p["step_height"], st.position, st.length, st.ramp, st.surface)
        if p.get("trailing_gap"):
            cur = apply_trailing_gap(cur, p["trailing_gap"], config.trailing_gap, "")
        xtr_top = xtr_bottom = None
        if p.get("roughness_k"):
            cur = apply_roughness(cur, p["roughness_k"], config.roughness, "")
            if config.roughness.force_transition:
                if transition is not None:
                    xtr_top, xtr_bottom = transition(p["roughness_k"])
                else:
                    xtr_top = transition_position(p["roughness_k"], config.roughness, baseline_xtr[0])
                    xtr_bottom = transition_position(p["roughness_k"], config.roughness, baseline_xtr[1])
        label = f"lot_s{i:03d}"
        cases.append(DefectCase(
            label=label, family="lot", realization=i,
            airfoil=Airfoil(f"{airfoil.name}__{label}", cur.coords, airfoil.source),
            xtr_top=xtr_top, xtr_bottom=xtr_bottom, parameters={k: float(v) for k, v in p.items()},
        ))
    return cases


def generate_chordwise_cases(airfoil: Airfoil, config: ConstructionConfig) -> List[DefectCase]:
    """Calombo de Hicks-Henne em ``n_positions`` posições ao longo da corda."""
    cw = config.chordwise
    if not cw.enabled or cw.n_positions < 1 or abs(cw.amplitude) <= 0:
        return []
    cases = []
    for xp in np.linspace(cw.x_min, cw.x_max, int(cw.n_positions)):
        label = f"chordwise_x{xp:.3f}"
        cases.append(DefectCase(
            label=label, family="chordwise",
            airfoil=apply_bump(airfoil, cw.amplitude, float(xp), cw.width, cw.surface, f"__{label}"),
            parameters={"x": float(xp), "amplitude": float(cw.amplitude)},
        ))
    return cases


# --------------------------------------------------------------------------- #
# Degradação e índice
# --------------------------------------------------------------------------- #


def compute_degradation(
    baseline: Mapping[str, float],
    perturbed: Mapping[str, float],
    metrics: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Calcula degradação normalizada, variação absoluta e percentual.

    Args:
        baseline: Métricas do perfil ideal.
        perturbed: Métricas do perfil com defeito.
        metrics: Métricas a considerar; ``None`` usa todas as comuns.

    Returns:
        Tupla ``(degradação, deltas, percentual)``. A degradação é sempre
        não negativa: 0 significa "não piorou" (melhoras não são creditadas,
        pois o objetivo é medir risco construtivo, não ganho).
    """
    names = list(metrics) if metrics else [
        k for k in baseline if k in perturbed and k in METRIC_SENSE
    ]
    degradation: Dict[str, float] = {}
    deltas: Dict[str, float] = {}
    percent: Dict[str, float] = {}

    for name in names:
        base = float(baseline.get(name, float("nan")))
        value = float(perturbed.get(name, float("nan")))
        if not (math.isfinite(base) and math.isfinite(value)):
            continue
        sense = METRIC_SENSE.get(name, +1)
        deltas[name] = value - base
        scale = max(abs(base), METRIC_FLOOR.get(name, 0.0)) + EPS
        relative = (value - base) / scale * sense
        percent[name] = relative * 100.0
        degradation[name] = max(0.0, -relative)

    return degradation, deltas, percent


def aggregate_sensitivity(
    outcomes: Sequence[DefectOutcome],
    weights: Mapping[str, float],
    worst_case: bool = False,
) -> Tuple[float, Dict[str, float], Dict[str, float], float]:
    """Agrega a degradação em um índice de sensibilidade.

    Agregação em dois níveis
    ------------------------

    Quando há realizações de Monte Carlo, a agregação é **hierárquica**:

    1. As realizações do mesmo caso de defeito são combinadas pela média — é o
       valor esperado daquele defeito, dada a variabilidade de fabricação.
    2. Os casos são então agregados entre si, pela média (exposição típica) ou
       pelo pior caso (projeto conservador).

    A ordem importa. Agregar tudo de uma vez daria peso maior aos defeitos com
    mais realizações, o que não tem significado físico. E aplicar o "pior caso"
    diretamente sobre as realizações escolheria o sorteio mais infeliz, não o
    defeito mais severo — confundindo variabilidade com severidade.

    Args:
        outcomes: Resultados dos casos de defeito (o ideal é ignorado).
        weights: Pesos por métrica; renormalizados internamente.
        worst_case: Agrega os casos pelo pior em vez da média.

    Returns:
        Tupla ``(índice, índice_por_família, degradação_por_métrica, desvio)``.
        O desvio é o desvio-padrão do índice entre realizações, agregado sobre
        os casos; vale ``0`` quando não há Monte Carlo.
    """
    relevant = [o for o in outcomes if o.ok and o.case.family != "baseline"]
    if not relevant:
        return float("nan"), {}, {}, 0.0

    total_weight = sum(max(0.0, w) for w in weights.values())
    if total_weight <= 0:
        raise ValueError("Pesos do índice de sensibilidade somam zero.")
    normalized = {k: max(0.0, v) / total_weight for k, v in weights.items()}

    # --- nível 1: score de cada realização ------------------------------- #
    by_case: Dict[str, List[float]] = {}
    case_family: Dict[str, str] = {}
    per_metric_values: Dict[str, List[float]] = {}

    for outcome in relevant:
        score = 0.0
        for metric, weight in normalized.items():
            value = outcome.degradation.get(metric)
            if value is None:
                continue
            score += weight * value
            per_metric_values.setdefault(metric, []).append(value)
        key = outcome.case.base_label or outcome.case.label
        by_case.setdefault(key, []).append(score)
        case_family[key] = outcome.case.family

    if not by_case:
        return float("nan"), {}, {}, 0.0

    # --- nível 2: média das realizações de cada caso --------------------- #
    case_means = {k: float(np.mean(v)) for k, v in by_case.items()}
    case_stds = {
        k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        for k, v in by_case.items()
    }

    # --- nível 3: agregação entre casos ---------------------------------- #
    # Primeiro dentro de cada família, depois entre famílias: na média, cada
    # família pesa igual, qualquer que seja o número de níveis configurado
    # (antes, 4 níveis de rugosidade pesavam o dobro de 2 níveis de bordo de
    # ataque). No pior caso o resultado é o mesmo de antes.
    fam_cases: Dict[str, List[float]] = {}
    for key, mean in case_means.items():
        fam_cases.setdefault(case_family[key], []).append(mean)
    fam_values = [float(np.max(v) if worst_case else np.mean(v)) for v in fam_cases.values()]
    aggregate = float(np.max(fam_values) if worst_case else np.mean(fam_values))

    if worst_case:
        # A incerteza relevante é a do caso que definiu o índice.
        worst_key = max(case_means, key=lambda k: case_means[k])
        dispersion = case_stds[worst_key]
    else:
        # Média de variáveis independentes: o desvio da média é a raiz da média
        # dos quadrados dos desvios, dividida pela raiz do número de casos.
        stds = np.array(list(case_stds.values()))
        dispersion = float(np.sqrt(np.mean(stds**2)) / max(np.sqrt(len(stds)), 1.0))

    per_family: Dict[str, List[float]] = {}
    for key, mean in case_means.items():
        per_family.setdefault(case_family[key], []).append(mean)
    by_family = {
        family: float(np.max(v) if worst_case else np.mean(v))
        for family, v in per_family.items()
    }

    per_metric = {
        metric: float(np.mean(v)) for metric, v in per_metric_values.items()
    }
    return aggregate, by_family, per_metric, float(dispersion)


# --------------------------------------------------------------------------- #
# Simulador
# --------------------------------------------------------------------------- #


class ConstructionSensitivitySimulator:
    """Executa a análise de sensibilidade construtiva de um conjunto de perfis.

    Args:
        config: Configuração completa da aplicação.
        runner: Executor do XFOIL.
        progress: Callback ``(concluídos, total, rótulo, status)``.
    """

    def __init__(
        self,
        config: AppConfig,
        runner: XfoilRunner,
        progress: Optional[Callable[[int, int, str, str], None]] = None,
        payload_fn: Optional[Callable[[Polar, Dict[str, float]], float]] = None,
    ) -> None:
        self.config = config
        self.runner = runner
        self.progress = progress
        #: ``(polar, métricas) -> carga útil [kg]``; ``None`` desliga a métrica.
        self.payload_fn = payload_fn

    def analyze_profile(self, airfoil: Airfoil) -> ProfileSensitivity:
        """Analisa um perfil com todos os casos de defeito configurados.

        Args:
            airfoil: Perfil ideal, já validado.

        Returns:
            :class:`ProfileSensitivity`. Casos que não convergem são registrados
            em ``failed_cases`` sem interromper a análise.
        """
        construction = self.config.construction
        baseline_xtr = (self.config.xfoil.xtr_top, self.config.xfoil.xtr_bottom)
        transition = self._transition_model(airfoil, baseline_xtr)
        cases = generate_defect_cases(airfoil, construction, baseline_xtr, transition)
        lot_cases = generate_lot_cases(airfoil, construction, baseline_xtr, transition)
        chord_cases = generate_chordwise_cases(airfoil, construction)
        all_cases = cases + lot_cases + chord_cases

        requests = [
            AnalysisRequest(
                airfoil=case.airfoil,
                xfoil=self.config.xfoil,
                analysis=self.config.analysis,
                xtr_top=case.xtr_top,
                xtr_bottom=case.xtr_bottom,
                label=f"{airfoil.name}__{case.label}",
                tag=f"sensitivity:{case.family}",
            )
            for case in all_cases
        ]
        noise_labels = []
        if construction.noise_check:
            from dataclasses import replace as _replace

            xf = self.config.xfoil
            for tag, cfg in (
                ("noise_pmenos", _replace(xf, panels=max(int(xf.panels) - 30, 60))),
                ("noise_pmais", _replace(xf, panels=int(xf.panels) + 30)),
                ("noise_razao", _replace(xf, te_le_density_ratio=float(xf.te_le_density_ratio) * 0.85)),
            ):
                label = f"{airfoil.name}__{tag}"
                noise_labels.append(label)
                requests.append(AnalysisRequest(airfoil=airfoil, xfoil=cfg,
                                                analysis=self.config.analysis,
                                                label=label, tag="sensitivity:noise"))
        re_cases = self._reynolds_requests(airfoil, cases, baseline_xtr)
        requests += [r for _, _, r in re_cases]

        # Transição da rugosidade por faixa de α: cada caso com rugosidade vira
        # uma polar por faixa, com a transição tirada da camada limite daquela
        # faixa, e as partes são costuradas depois.
        banded = self._banded_requests(airfoil, all_cases, requests, baseline_xtr)

        polars = self.runner.run_batch(
            requests,
            n_workers=self.config.runtime.resolved_workers(),
            progress=self.progress,
        )
        if banded:
            polars = dict(polars)
            for label, parts in banded.items():
                polars[label] = _stitch([polars.get(r.name()) for r in parts], label)
        polars = self._retry_failed(requests, dict(polars), banded)

        baseline_polar = polars.get(f"{airfoil.name}__baseline")
        if baseline_polar is None or baseline_polar.status == "failed":
            logger.error(
                "[ERROR] %s: perfil ideal não convergiu; sensibilidade não calculada.",
                airfoil.name,
            )
            return ProfileSensitivity(
                profile=airfoil.name,
                baseline_metrics={},
                failed_cases=["baseline"],
            )

        baseline_metrics = compute_metrics(baseline_polar, self.config.analysis)
        self._add_payload(baseline_polar, baseline_metrics)
        result = ProfileSensitivity(
            profile=airfoil.name, baseline_metrics=baseline_metrics
        )
        result.roughness_model = getattr(transition, "model", "")
        result.transition_bands = list(getattr(self, "_bands", []) or [])
        result.retried = dict(getattr(self, "_retried", {}) or {})

        for case in cases:
            polar = polars.get(f"{airfoil.name}__{case.label}")
            if polar is None or polar.status == "failed":
                result.failed_cases.append(case.label)
                logger.warning(
                    "%s / %s: caso de defeito não convergiu.", airfoil.name, case.label
                )
                if polar is not None:
                    result.outcomes.append(DefectOutcome(case=case, polar=polar))
                continue

            metrics = compute_metrics(polar, self.config.analysis)
            self._add_payload(polar, metrics)
            degradation, deltas, percent = compute_degradation(
                baseline_metrics, metrics
            )
            result.outcomes.append(
                DefectOutcome(
                    case=case,
                    polar=polar,
                    metrics=metrics,
                    degradation=degradation,
                    deltas=deltas,
                    percent=percent,
                )
            )

        for extra, target in ((lot_cases, result.lot), (chord_cases, result.chordwise)):
            for case in extra:
                polar = polars.get(f"{airfoil.name}__{case.label}")
                failed_polar = Polar(name=case.label, data={}, status="failed")
                if polar is None or polar.status == "failed":
                    result.failed_cases.append(case.label)
                    # Fica na lista (sem métricas) para o relatório dizer
                    # quais defeitos essa amostra tinha.
                    target.append(DefectOutcome(case=case, polar=polar or failed_polar))
                    continue
                try:
                    metrics = compute_metrics(polar, self.config.analysis)
                except Exception:  # noqa: BLE001 - polar curta demais
                    result.failed_cases.append(case.label)
                    target.append(DefectOutcome(case=case, polar=failed_polar))
                    continue
                if case.family == "lot":
                    self._add_payload(polar, metrics)
                degradation, deltas, percent = compute_degradation(baseline_metrics, metrics)
                target.append(DefectOutcome(case=case, polar=polar, metrics=metrics,
                                            degradation=degradation, deltas=deltas,
                                            percent=percent))

        result.noise_percent = self._noise(polars, noise_labels, baseline_metrics)
        result.by_reynolds = self._reynolds_results(polars, re_cases)

        index, by_family, per_metric, dispersion = aggregate_sensitivity(
            result.outcomes,
            construction.sensitivity_weights,
            construction.aggregate_worst_case,
        )
        result.sensitivity_index = index
        result.sensitivity_std = dispersion
        result.by_family = by_family
        result.per_metric = per_metric
        result.n_realizations = (
            max(1, construction.monte_carlo.n_realizations)
            if construction.monte_carlo.enabled
            else 1
        )

        logger.info(
            "%s: índice de sensibilidade construtiva = %.4f ± %.4f "
            "(robustez %.3f, %d caso(s) com falha).",
            airfoil.name, index, dispersion, result.robustness,
            len(result.failed_cases),
        )
        return result

    def _add_payload(self, polar: Polar, metrics: Dict[str, float]) -> None:
        if self.payload_fn is None or not self.config.construction.payload_metric:
            return
        try:
            metrics["payload_kg"] = float(self.payload_fn(polar, metrics))
        except Exception as exc:  # noqa: BLE001 - desempenho é complemento
            logger.debug("Carga útil não calculada para %s: %s", polar.name, exc)

    def _noise(self, polars, labels, baseline_metrics) -> Dict[str, float]:
        """Maior variação [%] de cada métrica só por mudar o painelamento."""
        spread: Dict[str, float] = {}
        for label in labels:
            polar = polars.get(label)
            if polar is None or polar.status == "failed":
                continue
            try:
                m = compute_metrics(polar, self.config.analysis)
            except Exception:  # noqa: BLE001
                continue
            self._add_payload(polar, m)
            _, _, pc = compute_degradation(baseline_metrics, m)
            for k, v in pc.items():
                if math.isfinite(v):
                    spread[k] = max(spread.get(k, 0.0), abs(v))
        return spread

    def _reynolds_requests(self, airfoil: Airfoil, cases, baseline_xtr):
        """Pedidos dos Reynolds extras: ideal, maior nível de cada família, combinado."""
        from dataclasses import replace as _replace

        from construction.roughness import make_transition_fn

        extra = [float(r) for r in (self.config.construction.extra_reynolds or [])
                 if float(r) > 0 and abs(float(r) - self.config.xfoil.reynolds) > 1]
        if not extra:
            return []
        chosen: Dict[str, DefectCase] = {}
        for c in cases:
            if c.realization:
                continue
            if c.family in ("baseline", "combined"):
                chosen[c.family] = c
            elif c.family in INTENSITY_KEY:
                cur = chosen.get(c.family)
                if cur is None or defect_intensity(c) > defect_intensity(cur):
                    chosen[c.family] = c
        out = []
        rc = self.config.construction.roughness
        for re in extra:
            xf = _replace(self.config.xfoil, reynolds=re)
            # A transição da rugosidade depende do Reynolds: recalculada.
            bl = None
            if rc.enabled and rc.transition_model == "critical" and hasattr(self.runner, "boundary_layer"):
                an = self.config.analysis
                bl = self.runner.boundary_layer(airfoil, xf, 0.5 * (an.alpha_ref_min + an.alpha_ref_max))
            tfn = make_transition_fn(rc, bl, re, baseline_xtr)
            for fam, c in chosen.items():
                xt, xb = c.xtr_top, c.xtr_bottom
                k = c.parameters.get("k", c.parameters.get("roughness_k"))
                if k and xt is not None:
                    xt, xb = tfn(float(k))
                out.append((re, fam, AnalysisRequest(
                    airfoil=c.airfoil, xfoil=xf, analysis=self.config.analysis,
                    xtr_top=xt, xtr_bottom=xb,
                    label=f"{airfoil.name}__Re{int(re)}__{c.label}", tag="sensitivity:reynolds")))
        return out

    def _reynolds_results(self, polars, re_cases):
        out: Dict[float, Dict[str, Dict[str, float]]] = {}
        base: Dict[float, Dict[str, float]] = {}
        for re, fam, req in re_cases:
            if fam != "baseline":
                continue
            polar = polars.get(req.label)
            if polar is not None and polar.status != "failed":
                try:
                    base[re] = compute_metrics(polar, self.config.analysis)
                    self._add_payload(polar, base[re])
                except Exception:  # noqa: BLE001
                    pass
        for re, fam, req in re_cases:
            if re not in base:
                continue
            out.setdefault(re, {"baseline": base[re]})
            if fam == "baseline":
                continue
            polar = polars.get(req.label)
            if polar is None or polar.status == "failed":
                out[re][fam] = {}
                continue
            try:
                m = compute_metrics(polar, self.config.analysis)
            except Exception:  # noqa: BLE001
                out[re][fam] = {}
                continue
            self._add_payload(polar, m)
            out[re][fam] = compute_degradation(base[re], m)[2]
        return out

    def _banded_requests(self, airfoil: Airfoil, cases, requests: List[AnalysisRequest], baseline_xtr):
        """Troca as requisições dos casos com rugosidade por uma por faixa de α."""
        import copy as _copy

        from construction.roughness import make_transition_fn

        self._bands = []
        rc = self.config.construction.roughness
        n = int(getattr(rc, "alpha_bands", 1) or 1)
        rough = [c for c in cases if float(c.parameters.get("roughness_k", c.parameters.get("k", 0.0)) or 0.0) > 0]
        if (n <= 1 or not rough or not rc.enabled or not rc.force_transition or rc.transition_model != "critical"
                or not hasattr(self.runner, "boundary_layer")):
            return {}
        an = self.config.analysis
        edges = np.linspace(an.alpha_min, an.alpha_max, n + 1)
        fns = []
        for i in range(n):
            centre = float(np.clip(0.5 * (edges[i] + edges[i + 1]), an.alpha_min, an.alpha_max))
            bl = self.runner.boundary_layer(airfoil, self.config.xfoil, centre)
            if bl is None:
                logger.warning("%s: camada limite sem convergir em α = %.1f°; a faixa usa a transição única.",
                               airfoil.name, centre)
                fns.append(None)
            else:
                fns.append(make_transition_fn(rc, bl, self.config.xfoil.reynolds, baseline_xtr))
            self._bands.append((float(edges[i]), float(edges[i + 1]), centre))
        if all(f is None for f in fns):
            self._bands = []
            return {}
        by_label = {r.name(): r for r in requests}
        banded: Dict[str, List[AnalysisRequest]] = {}
        for case in rough:
            label = f"{airfoil.name}__{case.label}"
            req = by_label.get(label)
            if req is None:
                continue
            k = float(case.parameters.get("roughness_k", case.parameters.get("k", 0.0)))
            parts = []
            for i, fn in enumerate(fns):
                band = _copy.copy(an)
                band.alpha_min, band.alpha_max = float(edges[i]), float(edges[i + 1])
                xt, xb = fn(k) if fn is not None else (req.xtr_top, req.xtr_bottom)
                parts.append(AnalysisRequest(airfoil=req.airfoil, xfoil=req.xfoil, analysis=band, xtr_top=xt,
                                             xtr_bottom=xb, label=f"{label}__faixa{i + 1}", tag=req.tag))
            banded[label] = parts
            requests.remove(req)
            requests.extend(parts)
        return banded

    def _retry_failed(self, requests: List[AnalysisRequest], polars: Dict[str, Polar], banded) -> Dict[str, Polar]:
        """Refaz uma vez os casos que não convergiram, com passo menor e mais iterações."""
        import copy as _copy

        self._retried = {}
        if not getattr(self.config.construction, "retry_failed", True):
            return polars
        failed = [r for r in requests if polars.get(r.name()) is None or polars[r.name()].status == "failed"]
        if not failed:
            return polars
        retry = []
        for r in failed:
            an = _copy.copy(r.analysis)
            an.alpha_step = max(0.25 * float(r.analysis.alpha_step), float(r.analysis.alpha_step) * 0.5)
            an.bidirectional_sweep = True
            xf = _copy.copy(r.xfoil)
            xf.max_iterations = int(float(xf.max_iterations) * 1.5)
            retry.append(AnalysisRequest(airfoil=r.airfoil, xfoil=xf, analysis=an, xtr_top=r.xtr_top,
                                         xtr_bottom=r.xtr_bottom, label=r.name(), tag=r.tag))
        logger.info("Refazendo %d caso(s) que não convergiram (passo de α pela metade, mais iterações).",
                    len(retry))
        again = self.runner.run_batch(retry, n_workers=self.config.runtime.resolved_workers(), progress=self.progress)
        for r in retry:
            pol = again.get(r.name())
            ok = pol is not None and pol.status != "failed"
            self._retried[r.name().split("__", 1)[-1]] = "convergiu" if ok else "falhou de novo"
            if ok:
                polars[r.name()] = pol
        for label, parts in (banded or {}).items():
            polars[label] = _stitch([polars.get(p.name()) for p in parts], label)
        return polars

    def _transition_model(self, airfoil: Airfoil, baseline_xtr):
        """Modelo de transição da rugosidade para este perfil.

        No modelo crítico, a camada limite do perfil liso é calculada uma vez,
        no meio do intervalo de referência de α, e a transição de cada altura
        de rugosidade sai do critério de Re_k.
        """
        from construction.roughness import make_transition_fn

        rc = self.config.construction.roughness
        bl = None
        self.last_bl = None
        if rc.enabled and rc.transition_model == "critical" and hasattr(self.runner, "boundary_layer"):
            an = self.config.analysis
            alpha = 0.5 * (an.alpha_ref_min + an.alpha_ref_max)
            bl = self.runner.boundary_layer(airfoil, self.config.xfoil, alpha)
            if bl is None:
                logger.warning("%s: camada limite não convergiu em α = %.1f°; rugosidade "
                               "pelo modelo empírico.", airfoil.name, alpha)
            self.last_bl = (bl, alpha)
        return make_transition_fn(rc, bl, self.config.xfoil.reynolds, baseline_xtr)

    def analyze_batch(self, airfoils: Sequence[Airfoil]) -> List[ProfileSensitivity]:
        """Analisa vários perfis, isolando falhas individuais."""
        results: List[ProfileSensitivity] = []
        for airfoil in airfoils:
            try:
                results.append(self.analyze_profile(airfoil))
            except Exception as exc:  # pragma: no cover - proteção do lote
                logger.error(
                    "[ERROR] Falha inesperada na sensibilidade de %s: %s",
                    airfoil.name, exc,
                )
                results.append(
                    ProfileSensitivity(
                        profile=airfoil.name,
                        baseline_metrics={},
                        failed_cases=[f"erro: {exc}"],
                    )
                )
        return results


def _stitch(parts: Sequence[Optional[Polar]], name: str) -> Polar:
    """Junta as polares de cada faixa de α numa só (ordem de α, sem repetir as bordas)."""
    good = [p for p in parts if p is not None and p.status != "failed" and p.data]
    if not good:
        return Polar(name=name, data={}, status="failed", messages=["nenhuma faixa de α convergiu"])
    keys = set(good[0].data)
    for p in good[1:]:
        keys &= set(p.data)
    alpha = np.concatenate([np.asarray(p.data["alpha"], float) for p in good])
    order = np.argsort(alpha, kind="stable")
    keep = np.ones(len(order), bool)
    keep[1:] = np.diff(alpha[order]) > 1e-9
    idx = order[keep]
    data = {k: np.concatenate([np.asarray(p.data[k], float) for p in good])[idx] for k in keys}
    meta = dict(good[0].metadata)
    meta["alpha_bands"] = len(parts)
    status = "ok" if len(good) == len(parts) else "partial"
    msgs = [] if status == "ok" else [f"{len(parts) - len(good)} faixa(s) de α sem convergir"]
    return Polar(name=name, data=data, metadata=meta, status=status, messages=msgs)


def distinguishable(a: ProfileSensitivity, b: ProfileSensitivity) -> bool:
    r"""Diz se dois perfis são distinguíveis acima da variabilidade construtiva.

    Sem Monte Carlo não há incerteza estimada e a resposta é sempre ``True``.
    Com Monte Carlo, aplica-se o critério usual de separação de duas médias com
    incertezas independentes:

    .. math:: |S_a - S_b| > \sqrt{\sigma_a^2 + \sigma_b^2}

    A pergunta que isso responde é de projeto, não de estatística: *se a minha
    própria construção varia mais do que a diferença entre estes dois perfis,
    escolher um ou outro por esse critério é ilusão de precisão.*

    Args:
        a: Primeiro perfil.
        b: Segundo perfil.

    Returns:
        ``True`` se a diferença de índice excede a incerteza combinada.
    """
    if not (math.isfinite(a.sensitivity_index) and math.isfinite(b.sensitivity_index)):
        return False
    combined = math.sqrt(a.sensitivity_std**2 + b.sensitivity_std**2)
    if combined <= 0:
        return True
    return abs(a.sensitivity_index - b.sensitivity_index) > combined


def build_robustness_rankings(
    results: Sequence[ProfileSensitivity],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Constrói os rankings de robustez e de sensibilidade.

    Args:
        results: Resultados por perfil.

    Returns:
        Tupla ``(mais_robustos, mais_sensíveis)``. Perfis sem índice válido são
        listados por último em ambos.
    """
    valid = [r for r in results if math.isfinite(r.sensitivity_index)]
    invalid = [r for r in results if not math.isfinite(r.sensitivity_index)]

    robust = sorted(valid, key=lambda r: r.sensitivity_index)
    sensitive = sorted(valid, key=lambda r: -r.sensitivity_index)

    def rows(items: Sequence[ProfileSensitivity]) -> List[Dict[str, object]]:
        out = []
        for position, item in enumerate(items, start=1):
            row = item.summary_row()
            row["rank"] = position
            out.append(row)
        for item in invalid:
            row = item.summary_row()
            row["rank"] = -1
            row["note"] = "índice não calculado (análise falhou)"
            out.append(row)
        return out

    return rows(robust), rows(sensitive)


# --------------------------------------------------------------------------- #
# Resposta à intensidade do defeito e tolerâncias de fabricação
# --------------------------------------------------------------------------- #


def family_response(
    result: ProfileSensitivity, metrics: Sequence[str], absolute: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Variação de cada métrica em função da intensidade, por família.

    Args:
        absolute: ``True`` devolve a variação absoluta com sinal físico
            (ΔCLmax em CL, Δα_estol em graus; negativo = menor); ``False``, a
            variação orientada em % (negativo = piora).

    Returns:
        ``{família: {"intensity": [0, i1, i2…], "<métrica>": média [%],
        "<métrica>_std": desvio entre realizações [%]}}``. A intensidade 0 é o
        perfil ideal (variação nula). Variação positiva = melhor, negativa = pior.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    groups: Dict[str, Dict[float, List[DefectOutcome]]] = {}
    for o in result.outcomes:
        if not o.ok or o.case.family not in INTENSITY_KEY:
            continue
        x = signed_intensity(o.case)
        if not math.isfinite(x):
            continue
        groups.setdefault(o.case.family, {}).setdefault(round(x, 10), []).append(o)
    for family, by_x in groups.items():
        # Famílias de nível ±: o ideal (0) fica no meio da curva.
        xs = sorted(set(by_x) | {0.0})
        entry: Dict[str, np.ndarray] = {"intensity": np.array(xs)}
        for m in metrics:
            mean, std = [], []
            for x in xs:
                if x == 0.0:
                    mean.append(0.0)
                    std.append(0.0)
                    continue
                v = [(o.deltas if absolute else o.percent).get(m, np.nan) for o in by_x[x]]
                v = np.array([a for a in v if np.isfinite(a)])
                mean.append(float(v.mean()) if v.size else np.nan)
                std.append(float(v.std(ddof=1)) if v.size > 1 else 0.0)
            entry[m] = np.array(mean)
            entry[f"{m}_std"] = np.array(std)
        out[family] = entry
    return out


def _lim_text(v: object) -> str:
    return f"{v:g}" if isinstance(v, float) else f"({v})"


def _branch_limit(x: np.ndarray, y: np.ndarray, allowed_loss: float) -> object:
    """Tolerância num ramo crescente em módulo, que começa no ideal (x = 0)."""
    if len(x) < 2:
        return "—"
    for i in range(1, len(x)):
        if np.isfinite(y[i]) and y[i] <= -allowed_loss:
            y0 = y[i - 1] if np.isfinite(y[i - 1]) else 0.0
            frac = (-allowed_loss - y0) / (y[i] - y0) if y[i] != y0 else 1.0
            return round(float(100 * (x[i - 1] + frac * (x[i] - x[i - 1]))), 4)
    return f"> {100 * x[-1]:.3g}"


def tolerance_limits(
    result: ProfileSensitivity,
    metrics: Sequence[str],
    allowed_loss: float = 2.0,
    absolute: bool = False,
    suffix: str = "",
) -> List[Dict[str, object]]:
    """Maior intensidade de cada defeito que mantém a perda abaixo do limite.

    Interpola linearmente a curva de resposta (incluindo o ponto ideal, com
    variação nula) até a perda cruzar ``allowed_loss`` por cento. É a
    tolerância de fabricação: "a ondulação pode chegar a X% da corda antes de
    o CLmax cair 2%".

    Returns:
        Uma linha por família, com a tolerância por métrica em % da corda:
        ``"> máx."`` se a perda não chegou ao limite na faixa simulada. Com
        ``absolute``, o limite é uma queda absoluta (ex.: 1° de estol, 0,05 de
        CLmax) em vez de percentual.
    """
    rows: List[Dict[str, object]] = []
    for family, data in family_response(result, metrics, absolute).items():
        x = data["intensity"]
        row: Dict[str, object] = {"defeito": FAMILY_LABELS.get(family, family)}
        pos = x >= 0
        neg = x <= 0
        for m in metrics:
            y = data[m]
            lim_p = _branch_limit(x[pos], y[pos], allowed_loss)
            if family in SIGNED_FAMILIES and np.count_nonzero(neg) > 1:
                xn, yn = -x[neg][::-1], y[neg][::-1]
                lim_n = _branch_limit(xn, yn, allowed_loss)
                both = np.count_nonzero(pos) > 1
                if (both and isinstance(lim_n, str) and isinstance(lim_p, str)
                        and lim_n.startswith(">") and lim_n == lim_p):
                    limit: object = f"> ±{lim_n[2:]}"
                elif both:
                    limit = f"−{_lim_text(lim_n)} / +{_lim_text(lim_p)}"
                else:
                    limit = f"−{_lim_text(lim_n)}"
            else:
                limit = lim_p
            row[f"{m}{suffix} [%c]"] = limit
        rows.append(row)
    return rows


def stall_table(result: ProfileSensitivity) -> List[Dict[str, object]]:
    """Antecipação do estol e perda de CLmax por caso (médias das realizações)."""
    base = result.baseline_metrics
    groups: Dict[str, List[DefectOutcome]] = {}
    for o in result.outcomes:
        if o.ok and o.case.family != "baseline":
            groups.setdefault(o.case.base_label or o.case.label, []).append(o)

    def mean(outs, key, field="metrics"):
        v = np.array([getattr(o, field).get(key, np.nan) for o in outs], float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    rows = []
    for label, outs in groups.items():
        case = outs[0].case
        x = signed_intensity(case)
        rows.append({
            "defeito": FAMILY_LABELS.get(case.family, case.family).split(" (")[0],
            "intensidade [%c]": round(100 * x, 4) if math.isfinite(x) else "máx. de todos",
            "α estol ideal [°]": base.get("alpha_stall", float("nan")),
            "α estol [°]": mean(outs, "alpha_stall"),
            "Δα estol [°]": mean(outs, "alpha_stall", "deltas"),
            "Δα do CLmax [°]": mean(outs, "alpha_CLmax", "deltas"),
            "CLmax ideal": base.get("CLmax", float("nan")),
            "CLmax": mean(outs, "CLmax"),
            "ΔCLmax": mean(outs, "CLmax", "deltas"),
            "ΔCLmax [%]": mean(outs, "CLmax", "percent"),
        })
    rows.sort(key=lambda r: r["ΔCLmax"] if math.isfinite(r["ΔCLmax"]) else 0.0)
    return rows

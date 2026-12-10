"""Representação da polar e extração das métricas aerodinâmicas.

Este módulo concentra toda a interpretação física dos resultados do XFOIL:

* a classe :class:`Polar`, que guarda os arrays e os metadados da análise;
* a detecção robusta do ângulo de estol;
* o cálculo das métricas usadas pelo TOPSIS, pelo otimizador e pela análise de
  sensibilidade construtiva.

Detecção de estol
-----------------

O ângulo de estol **não** é assumido a priori. Três critérios são oferecidos:

``cl_max``
    ``alpha_stall`` é o alpha do máximo de ``CL`` suavizado, confirmado por uma
    queda relativa mínima ``stall_cl_drop`` em algum ponto posterior. A
    confirmação evita que um pico causado por oscilação numérica seja tomado
    como estol.

``dcl_dalpha``
    Ajusta-se a inclinação linear ``a0 = dCL/dalpha`` na região de baixo ângulo
    (por regressão robusta na faixa onde a curva é mais linear) e procura-se o
    primeiro alpha, após o trecho linear, em que a inclinação local cai abaixo
    de ``stall_slope_fraction * a0``. Esse critério captura o "joelho" da curva
    mesmo quando o XFOIL não converge além do pico.

``hybrid`` (padrão)
    Aplica os dois e adota o **menor** dos dois ângulos, isto é, o início do
    estol e não o seu pico. Fisicamente conservador: o projeto de aeromodelo se
    beneficia de saber onde a sustentação deixa de crescer linearmente.

Em todos os casos a curva de ``CL`` é previamente suavizada por média móvel de
janela ímpar (``smoothing_window``), o que elimina o ruído ponto a ponto sem
deslocar o pico (filtro de fase zero).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from core.config import AnalysisConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Valor de CL/CD acima do qual o resultado é considerado não físico para o
#: regime de Reynolds típico de aeromodelo (10^5 - 10^6).
MAX_PLAUSIBLE_LD = 400.0

#: Fração do piso de arrasto laminar abaixo da qual o ponto é descartado.
#:
#: O piso é o de uma placa plana com escoamento **inteiramente laminar nas duas
#: faces** — a menor resistência que qualquer superfície pode oferecer a um dado
#: Reynolds. Nenhum perfil real chega perto disso: a espessura acrescenta
#: arrasto de pressão, e a camada limite transiciona antes do bordo de fuga. Um
#: ponto abaixo desse piso não é um perfil excepcional, é o XFOIL devolvendo
#: lixo depois de não convergir.
#: Margem de segurança sobre o piso: só é descartado o que está claramente
#: abaixo dele. Em Reynolds baixo o piso de Blasius chega perto do arrasto
#: real de perfis muito finos, e rejeitar por pouco criaria falso positivo.
DRAG_FLOOR_TOLERANCE = 0.8

#: Nomes canônicos de todas as métricas produzidas por :func:`compute_metrics`.
METRIC_NAMES: List[str] = [
    "CLmax",
    "CLmin",
    "CLref",
    "CLmean",
    "CDmin",
    "CDref",
    "CDmax",
    "CMref",
    "CMmin",
    "CMmax",
    "CMmean",
    "CL_CDref",
    "CL_CDmax",
    "alpha_stall",
    "alpha_CLmax",
    "alpha_CL_CDmax",
    "alpha_zero_lift",
    "CL_alpha",
    "CD_at_CLmax",
    "CL_at_CDmin",
    "stall_sharpness",
    "CD_slope_ref",
    "docility",
    "CD_trim",
    "CL_CD_trim",
    "CLt_trim",
    "n_points",
]

#: Descrições legíveis, usadas na GUI e nos relatórios.
METRIC_DESCRIPTIONS: Dict[str, str] = {
    "CLmax": "Coeficiente de sustentação máximo da polar",
    "CLmin": "Coeficiente de sustentação mínimo da polar",
    "CLref": "CL no intervalo de referência (estatística configurável)",
    "CLmean": "CL médio em toda a faixa analisada",
    "CDmin": "Arrasto mínimo (fundo da polar de arrasto)",
    "CDref": "Arrasto médio no intervalo de referência",
    "CDmax": "Arrasto máximo na faixa analisada",
    "CMref": "Momento de arfagem no intervalo de referência",
    "CMmin": "Momento de arfagem mínimo (mais negativo)",
    "CMmax": "Momento de arfagem máximo",
    "CMmean": "Momento de arfagem médio na faixa analisada",
    "CL_CDref": "Eficiência aerodinâmica média no intervalo de referência",
    "CL_CDmax": "Eficiência aerodinâmica máxima",
    "alpha_stall": "Ângulo de estol estimado pelo critério configurado [graus]",
    "alpha_CLmax": "Ângulo do CL máximo [graus]",
    "alpha_CL_CDmax": "Ângulo de máxima eficiência [graus]",
    "alpha_zero_lift": "Ângulo de sustentação nula [graus]",
    "CL_alpha": "Inclinação da curva de sustentação [1/grau]",
    "CD_at_CLmax": "Arrasto no ponto de CL máximo",
    "CL_at_CDmin": "Sustentação no ponto de arrasto mínimo",
    "stall_sharpness": "Severidade do estol: queda de CL por grau após o pico",
    "CD_slope_ref": (
        "Taxa de crescimento do arrasto no intervalo de referência, dCD/dalpha "
        "[1/grau]. Detecta separação progressiva"
    ),
    "docility": (
        "Docilidade do estol (0 a 1): 1 = perda de CL até 5% nos 3° após o "
        "pico; 0 = perda de 35% ou mais. Herdada do FoilGuard"
    ),
    "CD_trim": (
        "Arrasto induzido da empenagem para trimar o perfil (referido à área da "
        "asa), pelo equilíbrio de momentos com a empenagem de analysis.trim"
    ),
    "CL_CD_trim": (
        "Eficiência trimada: sustentação líquida (asa + cauda) sobre "
        "CDref + CD_trim"
    ),
    "CLt_trim": (
        "CL que a empenagem precisa gerar para trimar (negativo = para baixo). "
        "|CLt| acima do CLmax da cauda significa que ela não trima o perfil"
    ),
    "n_points": "Número de pontos convergidos na polar",
}

#: Janela pós-pico usada na docilidade do estol [graus].
DOCILITY_WINDOW_DEG = 3.0
#: Queda relativa de CL considerada segura / fatal na docilidade.
DOCILITY_SAFE_DROP = 0.05
DOCILITY_FATAL_DROP = 0.35

#: Métricas cuja escala natural é positiva e que, portanto, admitem ganho
#: percentual simples. As demais recebem tratamento especial em ``gains``.
POSITIVE_SCALE_METRICS = {
    "CLmax",
    "CLref",
    "CLmean",
    "CDmin",
    "CDref",
    "CDmax",
    "CL_CDref",
    "CL_CDmax",
    "CL_alpha",
    "CL_CD_trim",
}


class PolarError(ValueError):
    """Polar inconsistente ou insuficiente para extrair métricas."""


@dataclass
class Polar:
    """Polar de um perfil com os metadados da análise que a produziu.

    Attributes:
        name: Nome do perfil.
        data: Dicionário coluna -> array (``alpha``, ``CL``, ``CD``, ``CM``, ...).
        metadata: Parâmetros da análise (Re, Ncrit, painéis, data/hora, etc.).
        status: ``ok``, ``partial`` ou ``failed``.
        messages: Avisos e erros acumulados.
    """

    name: str
    data: Dict[str, np.ndarray]
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    messages: List[str] = field(default_factory=list)

    # -- acesso ------------------------------------------------------------- #
    @property
    def alpha(self) -> np.ndarray:
        """Ângulos de ataque [graus]."""
        return self.data["alpha"]

    @property
    def cl(self) -> np.ndarray:
        """Coeficiente de sustentação."""
        return self.data["CL"]

    @property
    def cd(self) -> np.ndarray:
        """Coeficiente de arrasto."""
        return self.data["CD"]

    @property
    def cm(self) -> np.ndarray:
        """Coeficiente de momento."""
        return self.data.get("CM", np.full_like(self.data["alpha"], np.nan))

    @property
    def cl_cd(self) -> np.ndarray:
        """Eficiência aerodinâmica ``CL/CD``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(self.cd > 1e-12, self.cl / self.cd, np.nan)
        return ratio

    @property
    def n_points(self) -> int:
        """Número de pontos convergidos."""
        return int(len(self.data["alpha"]))

    def as_table(self) -> Dict[str, np.ndarray]:
        """Tabela completa incluindo a coluna derivada ``CL_CD``."""
        table = dict(self.data)
        table["CL_CD"] = self.cl_cd
        return table

    # -- validação ---------------------------------------------------------- #
    def validate(self, min_points: int = 5) -> List[str]:
        """Verifica plausibilidade física e completude da polar.

        Args:
            min_points: Número mínimo de pontos convergidos exigido.

        Returns:
            Lista de problemas encontrados (vazia se tudo estiver correto).
        """
        problems: List[str] = []
        if self.n_points < min_points:
            problems.append(f"apenas {self.n_points} ponto(s) convergido(s)")
        if np.any(~np.isfinite(self.cl)):
            problems.append("valores não finitos em CL")
        if np.any(self.cd <= 0):
            problems.append("CD não positivo")
        finite_ld = self.cl_cd[np.isfinite(self.cl_cd)]
        if finite_ld.size and float(np.max(np.abs(finite_ld))) > MAX_PLAUSIBLE_LD:
            problems.append(
                f"CL/CD máximo {np.max(np.abs(finite_ld)):.0f} fisicamente implausível"
            )
        if np.all(~np.isfinite(self.cm)):
            problems.append("CM ausente em toda a polar")
        span = float(self.alpha.max() - self.alpha.min()) if self.n_points else 0.0
        if span < 5.0:
            problems.append(f"faixa de alpha muito estreita ({span:.1f}°)")
        return problems


# --------------------------------------------------------------------------- #
# Suavização e detecção de estol
# --------------------------------------------------------------------------- #


def laminar_drag_floor(reynolds: float) -> float:
    r"""Menor arrasto fisicamente possível a um dado Reynolds.

    Placa plana com camada limite laminar nas duas faces, pela solução de
    Blasius:

    .. math:: C_D^{\min} = 2\,\frac{1{,}328}{\sqrt{Re}}

    É um limite **inferior generoso**: um perfil de verdade tem espessura, tem
    arrasto de pressão e transiciona antes do bordo de fuga, então opera bem
    acima disso. Serve exatamente por ser inatingível — o que fica abaixo dele
    não pode ser resultado, só pode ser falha numérica.

    Args:
        reynolds: Número de Reynolds da análise.

    Returns:
        Arrasto mínimo admissível.
    """
    if not reynolds or reynolds <= 0:
        return 0.0
    return float(2.0 * 1.328 / math.sqrt(reynolds))


def sanitize_polar(polar: Polar) -> int:
    """Remove da polar os pontos com arrasto fisicamente impossível.

    O XFOIL, quando não converge, às vezes não avisa: devolve um ponto com
    arrasto praticamente nulo em vez de recusar. O ponto entra na polar com
    aparência normal e produz uma eficiência de milhares — que domina qualquer
    normalização e leva o perfil ao topo de um ranking por um defeito numérico,
    não por mérito.

    Descartar o ponto é melhor que descartar o perfil: o restante da polar
    costuma estar correto, e é assim que o XFOIL trata os pontos que ele
    próprio marca como não convergidos.

    Args:
        polar: Polar a limpar, modificada no lugar.

    Returns:
        Número de pontos removidos.
    """
    if polar.n_points == 0:
        return 0

    reynolds = float(polar.metadata.get("reynolds", 0.0) or 0.0)
    floor = laminar_drag_floor(reynolds) * DRAG_FLOOR_TOLERANCE
    if floor <= 0:
        return 0

    keep = np.isfinite(polar.cd) & (polar.cd >= floor)
    removed = int((~keep).sum())
    if removed == 0:
        return 0

    worst = float(np.min(polar.cd[~keep]))
    for key, values in polar.data.items():
        array = np.asarray(values)
        if array.shape[0] == keep.shape[0]:
            polar.data[key] = array[keep]

    polar.metadata["nonphysical_points"] = removed
    polar.messages.append(
        f"{removed} ponto(s) descartado(s) com CD abaixo do piso físico "
        f"({worst:.6f} < {floor:.5f})"
    )
    logger.warning(
        "%s: %d ponto(s) com arrasto impossível (mínimo %.6f, piso %.5f) "
        "foram descartados.", polar.name, removed, worst, floor,
    )
    return removed


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Média móvel centrada de fase zero, com bordas tratadas por reflexão.

    Args:
        values: Série a suavizar.
        window: Tamanho ímpar da janela; ``<= 1`` retorna a série intacta.

    Returns:
        Série suavizada com o mesmo comprimento da original.
    """
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(np.asarray(values, float), pad, mode="reflect", reflect_type="odd")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def lift_curve_slope(
    alpha: np.ndarray, cl: np.ndarray, alpha_window: float = 6.0
) -> tuple[float, float]:
    """Estima ``dCL/dalpha`` e ``alpha_0`` na região linear da curva.

    A região linear é identificada em torno do ponto de sustentação nula, numa
    janela de ``±alpha_window`` graus, o que é mais robusto do que ancorar em
    ``alpha = 0`` para perfis muito arqueados.

    Args:
        alpha: Ângulos [graus].
        cl: Coeficientes de sustentação.
        alpha_window: Meia-largura da janela de ajuste [graus].

    Returns:
        Tupla ``(dCL/dalpha [1/grau], alpha_zero_lift [graus])``. Retorna
        ``(nan, nan)`` se o ajuste não for possível.
    """
    if len(alpha) < 4:
        return float("nan"), float("nan")

    # Primeira estimativa de alpha_0 por interpolação do cruzamento CL = 0.
    alpha_zero = float("nan")
    sign_change = np.where(np.diff(np.signbit(cl)))[0]
    if sign_change.size:
        i = int(sign_change[0])
        dcl = cl[i + 1] - cl[i]
        if abs(dcl) > 1e-12:
            alpha_zero = float(alpha[i] - cl[i] * (alpha[i + 1] - alpha[i]) / dcl)
    center = alpha_zero if math.isfinite(alpha_zero) else 0.0

    mask = np.abs(alpha - center) <= alpha_window
    if mask.sum() < 4:
        # Fallback: usa o terço inferior da faixa analisada.
        cut = alpha.min() + 0.4 * (alpha.max() - alpha.min())
        mask = alpha <= cut
    if mask.sum() < 3:
        return float("nan"), alpha_zero

    slope, intercept = np.polyfit(alpha[mask], cl[mask], 1)
    if abs(slope) > 1e-12:
        alpha_zero = float(-intercept / slope)
    return float(slope), alpha_zero


def detect_stall(
    alpha: np.ndarray,
    cl: np.ndarray,
    config: AnalysisConfig,
) -> Dict[str, float]:
    """Estima o ângulo de estol pelo critério configurado.

    Args:
        alpha: Ângulos de ataque [graus], ordenados de forma crescente.
        cl: Coeficientes de sustentação correspondentes.
        config: Configuração de análise (critério, tolerâncias, suavização).

    Returns:
        Dicionário com ``alpha_stall``, ``alpha_CLmax``, ``CLmax``,
        ``stall_sharpness`` e ``stall_method`` (critério que definiu o valor).

    Notes:
        Quando a polar termina antes do estol (o XFOIL deixou de convergir),
        ``alpha_stall`` recebe o último alpha convergido e ``stall_method``
        indica ``truncated``, sinalizando que o valor é um limite inferior.
    """
    result: Dict[str, float] = {
        "alpha_stall": float("nan"),
        "alpha_CLmax": float("nan"),
        "CLmax": float("nan"),
        "stall_sharpness": float("nan"),
    }
    if len(alpha) < 3:
        return result

    order = np.argsort(alpha)
    alpha, cl = np.asarray(alpha)[order], np.asarray(cl)[order]
    cl_smooth = moving_average(cl, config.smoothing_window)

    i_peak = int(np.argmax(cl_smooth))
    result["CLmax"] = float(np.max(cl))
    result["alpha_CLmax"] = float(alpha[int(np.argmax(cl))])

    # --- severidade do estol: queda média de CL por grau após o pico ------- #
    if i_peak < len(alpha) - 2:
        post_alpha = alpha[i_peak:]
        post_cl = cl_smooth[i_peak:]
        span = float(post_alpha[-1] - post_alpha[0])
        if span > 1e-6:
            result["stall_sharpness"] = float(
                (post_cl[0] - float(np.min(post_cl))) / span
            )
        else:
            result["stall_sharpness"] = 0.0
    else:
        result["stall_sharpness"] = 0.0

    # --- critério 1: pico de CL confirmado por queda relativa -------------- #
    alpha_clmax_criterion = float("nan")
    if i_peak < len(alpha) - 1:
        peak = cl_smooth[i_peak]
        after = cl_smooth[i_peak + 1 :]
        if peak > 1e-9 and after.size:
            relative_drop = (peak - float(np.min(after))) / abs(peak)
            if relative_drop >= config.stall_cl_drop:
                alpha_clmax_criterion = float(alpha[i_peak])

    # --- critério 2: colapso da inclinação local --------------------------- #
    alpha_slope_criterion = float("nan")
    slope0, _ = lift_curve_slope(alpha, cl_smooth)
    if math.isfinite(slope0) and slope0 > 1e-6:
        threshold = config.stall_slope_fraction * slope0
        local = np.gradient(cl_smooth, alpha)
        # Só procura acima do trecho linear (evita a região de bolha laminar
        # em alpha negativo, onde a inclinação também pode cair).
        start = max(int(np.argmax(alpha >= 0.0)), 2)
        for i in range(start, len(alpha)):
            if local[i] < threshold:
                # Interpolação linear do cruzamento para precisão sub-passo.
                if i > 0 and local[i - 1] > threshold:
                    frac = (local[i - 1] - threshold) / (local[i - 1] - local[i])
                    alpha_slope_criterion = float(
                        alpha[i - 1] + frac * (alpha[i] - alpha[i - 1])
                    )
                else:
                    alpha_slope_criterion = float(alpha[i])
                break

    criterion = config.stall_criterion
    method = criterion
    if criterion == "cl_max":
        stall = alpha_clmax_criterion
    elif criterion == "dcl_dalpha":
        stall = alpha_slope_criterion
    else:  # hybrid
        candidates = [
            v for v in (alpha_clmax_criterion, alpha_slope_criterion) if math.isfinite(v)
        ]
        stall = min(candidates) if candidates else float("nan")
        if math.isfinite(stall):
            method = (
                "dcl_dalpha"
                if stall == alpha_slope_criterion
                else "cl_max"
            )

    if not math.isfinite(stall):
        # Polar truncada: o estol não foi capturado dentro da faixa analisada.
        stall = float(alpha[-1])
        method = "truncated"
        logger.debug(
            "Estol não identificado na faixa analisada; usando último alpha "
            "convergido (%.2f°) como limite inferior.",
            stall,
        )

    result["alpha_stall"] = stall
    result["stall_method"] = method  # type: ignore[assignment]
    return result


# --------------------------------------------------------------------------- #
# Estatísticas no intervalo de referência
# --------------------------------------------------------------------------- #


def _reference_statistic(
    alpha: np.ndarray,
    values: np.ndarray,
    config: AnalysisConfig,
) -> float:
    """Aplica a estatística de referência configurada a uma série.

    A média é calculada por **integração trapezoidal dividida pela largura do
    intervalo** (valor médio verdadeiro), e não pela média aritmética dos
    pontos. Isso torna o resultado independente da densidade de pontos, que
    pode variar quando alguns alphas não convergem.

    Args:
        alpha: Ângulos [graus].
        values: Série correspondente.
        config: Configuração com o intervalo e a estatística.

    Returns:
        Valor de referência, ou ``nan`` se o intervalo estiver vazio.
    """
    finite = np.isfinite(values)
    a, v = alpha[finite], values[finite]
    if a.size == 0:
        return float("nan")

    if config.ref_statistic == "at_alpha":
        return float(np.interp(config.ref_alpha_point, a, v))

    mask = (a >= config.alpha_ref_min - 1e-9) & (a <= config.alpha_ref_max + 1e-9)
    if not np.any(mask):
        # Interpolar no ponto médio parecia inofensivo, mas mascara o caso em
        # que o intervalo ficou vazio porque os pontos foram descartados: o
        # perfil segue com uma métrica de referência inventada a partir de
        # outra faixa de alpha.
        raise ValueError(
            f"intervalo de referência [{config.alpha_ref_min:.2f}, "
            f"{config.alpha_ref_max:.2f}]° não tem nenhum ponto convergido"
        )

    sel_a, sel_v = a[mask], v[mask]
    if config.ref_statistic == "max":
        return float(np.max(sel_v))
    if config.ref_statistic == "min":
        return float(np.min(sel_v))
    if sel_a.size == 1:
        return float(sel_v[0])
    width = float(sel_a[-1] - sel_a[0])
    if width < 1e-9:
        return float(np.mean(sel_v))
    return float(np.trapezoid(sel_v, sel_a) / width)


def reference_drag_slope(
    alpha: np.ndarray, cd: np.ndarray, config: AnalysisConfig
) -> float:
    r"""Inclinação :math:`dC_D/d\alpha` no intervalo de referência.

    Ajusta uma reta por mínimos quadrados a :math:`C_D(\alpha)` dentro da faixa
    de referência. É uma medida de **separação progressiva**: um perfil pode ter
    arrasto médio aceitável e ainda assim degradar rapidamente ao longo da
    janela operacional, o que a média sozinha não revela.

    Distinguir as duas coisas importa porque elas têm causas diferentes.
    Arrasto médio alto costuma ser atrito e espessura; arrasto que **cresce
    rápido** indica bolha de separação se expandindo — um comportamento muito
    mais sensível a Reynolds e a imperfeições de fabricação.

    Args:
        alpha: Ângulos de ataque [graus].
        cd: Coeficientes de arrasto.
        config: Configuração com o intervalo de referência.

    Returns:
        Inclinação em ``1/grau``, ou ``nan`` se houver menos de três pontos no
        intervalo.
    """
    finite = np.isfinite(alpha) & np.isfinite(cd)
    a, d = np.asarray(alpha)[finite], np.asarray(cd)[finite]
    mask = (a >= config.alpha_ref_min - 1e-9) & (a <= config.alpha_ref_max + 1e-9)
    if int(np.count_nonzero(mask)) < 3:
        return float("nan")
    slope, _ = np.polyfit(a[mask], d[mask], 1)
    return float(slope)


def reference_point_count(polar: Polar, config: AnalysisConfig) -> int:
    """Quantos pontos convergidos existem no intervalo de referência."""
    alpha = polar.alpha
    if alpha.size == 0:
        return 0
    mask = (
        (alpha >= config.alpha_ref_min - 1e-9)
        & (alpha <= config.alpha_ref_max + 1e-9)
        & np.isfinite(polar.cd)
    )
    return int(mask.sum())


def compute_metrics(polar: Polar, config: AnalysisConfig) -> Dict[str, float]:
    """Calcula todas as métricas aerodinâmicas a partir de uma polar.

    Args:
        polar: Polar convergida.
        config: Configuração de análise (intervalo de referência, estol).

    Returns:
        Dicionário com as chaves de :data:`METRIC_NAMES`. Métricas que não
        puderem ser calculadas recebem ``nan`` — nunca um valor arbitrário.

    Raises:
        PolarError: Se a polar tiver menos de três pontos.
    """
    if polar.n_points < 3:
        raise PolarError(
            f"{polar.name}: polar com {polar.n_points} ponto(s); mínimo 3."
        )

    # Um perfil cujo intervalo de referência perdeu quase todos os pontos não
    # tem métrica de referência: teria uma extrapolação com cara de medida.
    in_reference = reference_point_count(polar, config)
    if in_reference < 2:
        raise PolarError(
            f"{polar.name}: apenas {in_reference} ponto(s) convergido(s) no "
            f"intervalo de referência [{config.alpha_ref_min:.1f}, "
            f"{config.alpha_ref_max:.1f}]°; métricas de referência não são "
            "confiáveis."
        )
    polar.metadata["reference_points"] = in_reference

    alpha, cl, cd, cm = polar.alpha, polar.cl, polar.cd, polar.cm
    ld = polar.cl_cd

    metrics: Dict[str, float] = {name: float("nan") for name in METRIC_NAMES}

    metrics["CLmax"] = float(np.nanmax(cl))
    metrics["CLmin"] = float(np.nanmin(cl))
    metrics["CLmean"] = float(np.nanmean(cl))
    metrics["CDmin"] = float(np.nanmin(cd))
    metrics["CDmax"] = float(np.nanmax(cd))

    if np.any(np.isfinite(cm)):
        metrics["CMmin"] = float(np.nanmin(cm))
        metrics["CMmax"] = float(np.nanmax(cm))
        metrics["CMmean"] = float(np.nanmean(cm))
        metrics["CMref"] = _reference_statistic(alpha, cm, config)

    metrics["CLref"] = _reference_statistic(alpha, cl, config)
    metrics["CDref"] = _reference_statistic(alpha, cd, config)
    metrics["CL_CDref"] = _reference_statistic(alpha, ld, config)

    finite_ld = np.isfinite(ld)
    if np.any(finite_ld):
        i_ld = int(np.nanargmax(np.where(finite_ld, ld, -np.inf)))
        metrics["CL_CDmax"] = float(ld[i_ld])
        metrics["alpha_CL_CDmax"] = float(alpha[i_ld])

    i_clmax = int(np.nanargmax(cl))
    metrics["CD_at_CLmax"] = float(cd[i_clmax])
    i_cdmin = int(np.nanargmin(cd))
    metrics["CL_at_CDmin"] = float(cl[i_cdmin])

    slope, alpha_zero = lift_curve_slope(alpha, cl)
    metrics["CL_alpha"] = slope
    metrics["alpha_zero_lift"] = alpha_zero

    metrics["CD_slope_ref"] = reference_drag_slope(alpha, cd, config)

    stall = detect_stall(alpha, cl, config)
    metrics["alpha_stall"] = stall["alpha_stall"]
    metrics["alpha_CLmax"] = stall["alpha_CLmax"]
    metrics["stall_sharpness"] = stall["stall_sharpness"]
    metrics["docility"] = stall_docility(alpha, cl)
    trim = trim_balance(metrics["CLref"], metrics["CMref"], metrics["CDref"], config.trim)
    metrics.update(trim)
    metrics["n_points"] = float(polar.n_points)

    polar.metadata.setdefault("stall_method", stall.get("stall_method", "unknown"))
    return metrics


def trim_balance(cl: float, cm: float, cd: float, trim: Any) -> Dict[str, float]:
    """Carga de trimagem na empenagem e o arrasto que ela custa.

    Equilíbrio de momentos em torno do CG (coeficientes na corda da asa)::

        CM_ac + CL·(h_cg - h_ac) - eta·V_H·CL_t = 0

    O arrasto é o induzido da empenagem, referido à área da asa::

        CD_trim = eta·(S_h/S)·CL_t² / (pi·AR_t·e_t)

    e a sustentação líquida do conjunto é ``CL + eta·(S_h/S)·CL_t``. O arrasto
    de perfil da cauda existe com ou sem trimagem e por isso não entra.

    Args:
        cl, cm, cd: CL, CM¼ e CD do perfil no ponto de referência.
        trim: :class:`core.config.TrimConfig`.

    Returns:
        ``CLt_trim``, ``CD_trim`` e ``CL_CD_trim`` (``nan`` se faltar CM).
    """
    out = {"CLt_trim": float("nan"), "CD_trim": float("nan"), "CL_CD_trim": float("nan")}
    if not (np.isfinite(cl) and np.isfinite(cm) and np.isfinite(cd)):
        return out
    eta = trim.tail_efficiency
    # Momento positivo cabrando: a sustentação da asa, aplicada no CA à frente
    # do CG, cabra; a da cauda, atrás do CG, pica.
    cl_t = (cm + cl * trim.cg_offset) / (eta * trim.tail_volume)
    cd_trim = eta * trim.tail_area_ratio * cl_t ** 2 / (
        np.pi * trim.tail_aspect_ratio * trim.tail_oswald
    )
    net = cl + eta * trim.tail_area_ratio * cl_t
    out["CLt_trim"] = float(cl_t)
    out["CD_trim"] = float(cd_trim)
    if cd + cd_trim > 1e-12:
        out["CL_CD_trim"] = float(net / (cd + cd_trim))
    return out


def stall_docility(
    alpha: np.ndarray,
    cl: np.ndarray,
    window: float = DOCILITY_WINDOW_DEG,
    safe_drop: float = DOCILITY_SAFE_DROP,
    fatal_drop: float = DOCILITY_FATAL_DROP,
) -> float:
    """Docilidade do estol: quão suave é a perda de sustentação após o pico.

    Mede a queda relativa de ``CL`` entre o máximo e o menor valor nos
    ``window`` graus seguintes e a converte linearmente em ``[0, 1]``. Um
    estol de bordo de fuga, progressivo, dá margem ao piloto; um estol de
    bordo de ataque derruba ``CL`` de uma vez.

    Quando a polar termina no pico (o XFOIL não convergiu depois dele), não há
    como medir: devolve ``nan`` em vez de um palpite. O FoilGuard original
    devolvia 0,5 nesse caso, o que premiava ou punia o perfil sem evidência.

    Args:
        alpha: Ângulos [graus].
        cl: Coeficientes de sustentação.
        window: Janela pós-pico [graus].
        safe_drop: Queda relativa considerada inofensiva (nota 1).
        fatal_drop: Queda relativa considerada perigosa (nota 0).

    Returns:
        Docilidade em ``[0, 1]`` ou ``nan``.
    """
    alpha = np.asarray(alpha, dtype=float)
    cl = np.asarray(cl, dtype=float)
    finite = np.isfinite(alpha) & np.isfinite(cl)
    alpha, cl = alpha[finite], cl[finite]
    if alpha.size < 3:
        return float("nan")
    order = np.argsort(alpha)
    alpha, cl = alpha[order], cl[order]
    i_max = int(np.argmax(cl))
    cl_max = float(cl[i_max])
    if cl_max <= 0:
        return float("nan")
    post = (alpha > alpha[i_max]) & (alpha <= alpha[i_max] + window + 1e-9)
    if not np.any(post):
        return float("nan")
    drop = (cl_max - float(np.min(cl[post]))) / cl_max
    if drop <= safe_drop:
        return 1.0
    if drop >= fatal_drop:
        return 0.0
    return float(1.0 - (drop - safe_drop) / (fatal_drop - safe_drop))


def relative_gain(
    original: float,
    optimized: float,
    metric: str,
    sense: str = "maximize",
    target: Optional[float] = None,
) -> float:
    """Ganho percentual de uma métrica, com o sinal correto para cada objetivo.

    Convenção: **valores positivos sempre significam melhora**.

    * ``maximize``: ``(otim - orig) / |orig| * 100``
    * ``minimize``: ``(orig - otim) / |orig| * 100``
    * ``target``: redução percentual do erro absoluto em relação ao alvo,
      ``(|orig - alvo| - |otim - alvo|) / |orig - alvo| * 100``

    Args:
        original: Valor do perfil de partida.
        optimized: Valor do perfil otimizado.
        metric: Nome da métrica (usado apenas em log).
        sense: ``maximize``, ``minimize`` ou ``target``.
        target: Alvo, obrigatório quando ``sense == "target"``.

    Returns:
        Ganho percentual, ou ``nan`` quando indefinido (referência nula).
    """
    if not (math.isfinite(original) and math.isfinite(optimized)):
        return float("nan")

    if sense == "target":
        if target is None:
            return float("nan")
        err0, err1 = abs(original - target), abs(optimized - target)
        if err0 < 1e-12:
            return 0.0 if err1 < 1e-12 else -100.0
        return float((err0 - err1) / err0 * 100.0)

    if abs(original) < 1e-12:
        logger.debug("Ganho de %s indefinido: valor original nulo.", metric)
        return float("nan")

    delta = optimized - original
    if sense == "minimize":
        delta = -delta
    return float(delta / abs(original) * 100.0)

r"""Pré-filtro por modelo substituto: descarta candidatos ruins antes do XFOIL.

Motivação
---------

Numa otimização típica, a maior parte dos candidatos avaliados é claramente
ruim — viola o momento exigido, estola cedo demais, arrasta muito. Cada um
desses custa uma execução completa do XFOIL (segundos), e o custo se repete
centenas ou milhares de vezes.

Um **modelo substituto** (*surrogate*) barato permite rejeitar esses candidatos
em milissegundos. A economia é proporcional à taxa de rejeição: com 80% dos
candidatos descartados na peneira, o tempo total cai por um fator próximo de 5.

NeuralFoil
----------

`NeuralFoil <https://github.com/peterdsharpe/NeuralFoil>`_ é uma rede neural
treinada sobre milhões de execuções do XFOIL. Devolve ``CL``, ``CD`` e ``CM``
com erro típico de poucos por cento, em cerca de 1 ms — três ordens de grandeza
mais rápido que o XFOIL.

O modelo é **incompressível** — não recebe número de Mach. No regime de
aeromodelo (Mach abaixo de 0,1) isso é irrelevante, e de todo modo a peneira
só precisa distinguir "claramente ruim" de "talvez bom".

A dependência é **opcional**: se o pacote não estiver instalado, o pré-filtro se
degrada para os critérios puramente geométricos, e a otimização continua
funcionando (apenas mais devagar). Nada quebra.

Filosofia da peneira: **errar para o lado de aceitar**
-------------------------------------------------------

Um substituto que rejeita um bom candidato causa um dano permanente — aquela
região do espaço de projeto nunca será explorada. Já aceitar um candidato ruim
custa apenas uma execução do XFOIL, que é o que se faria de qualquer forma.

Por isso os limites do pré-filtro são deliberadamente **mais frouxos** que os
do problema real, por uma margem que cobre o erro do modelo. O gate rigoroso é
sempre aplicado depois, sobre o resultado do XFOIL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.config import AeroConstraint
from core.logging_setup import get_logger
from xfoil.geometry import Airfoil

logger = get_logger(__name__)

#: Disponibilidade do NeuralFoil, checada uma vez na importação.
try:  # pragma: no cover - depende do ambiente
    import neuralfoil as _neuralfoil

    HAS_NEURALFOIL = hasattr(_neuralfoil, "get_aero_from_coordinates")
except ImportError:  # pragma: no cover
    _neuralfoil = None
    HAS_NEURALFOIL = False

#: Margem de tolerância aplicada aos limites no pré-filtro, para cobrir o erro
#: do modelo substituto. 0.35 = os limites são afrouxados em 35%.
SURROGATE_MARGIN = 0.35

#: Modelo do NeuralFoil. "xlarge" é o mais preciso; "medium" é ~3x mais rápido.
#: Como o pré-filtro só precisa separar "claramente ruim" de "talvez bom",
#: "medium" é o compromisso adequado.
DEFAULT_MODEL_SIZE = "medium"


@dataclass
class PrefilterVerdict:
    """Resultado da peneira aplicada a um candidato.

    Attributes:
        accepted: ``True`` se o candidato deve seguir para o XFOIL.
        reason: Motivo da rejeição (vazio quando aceito).
        metrics: Métricas estimadas pelo substituto, quando disponíveis.
        evaluated: ``True`` se o modelo substituto chegou a ser executado.
    """

    accepted: bool = True
    reason: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    evaluated: bool = False


@dataclass
class PrefilterStats:
    """Contabilidade do pré-filtro, para relatório e diagnóstico.

    Attributes:
        evaluated: Candidatos submetidos à peneira.
        rejected: Candidatos rejeitados antes do XFOIL.
        reasons: Contagem por motivo de rejeição.
        seconds: Tempo total gasto no substituto.
    """

    evaluated: int = 0
    rejected: int = 0
    reasons: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def rejection_rate(self) -> float:
        """Fração de candidatos descartados."""
        return self.rejected / self.evaluated if self.evaluated else 0.0

    def record(self, verdict: PrefilterVerdict, elapsed: float) -> None:
        """Contabiliza um veredito."""
        self.evaluated += 1
        self.seconds += elapsed
        if not verdict.accepted:
            self.rejected += 1
            key = verdict.reason.split(":")[0].split("(")[0].strip() or "desconhecido"
            self.reasons[key] = self.reasons.get(key, 0) + 1

    def summary(self) -> str:
        """Resumo legível para o log e o relatório."""
        if not self.evaluated:
            return "pré-filtro não utilizado"
        top = sorted(self.reasons.items(), key=lambda kv: -kv[1])[:3]
        detail = ", ".join(f"{k} ({n})" for k, n in top)
        return (
            f"{self.rejected}/{self.evaluated} candidatos descartados "
            f"({self.rejection_rate * 100:.0f}%) em {self.seconds:.1f}s"
            + (f" — principais motivos: {detail}" if detail else "")
        )


class SurrogatePrefilter:
    """Peneira candidatos usando um modelo aerodinâmico rápido.

    Args:
        constraints: Restrições aerodinâmicas do problema. São afrouxadas por
            :data:`SURROGATE_MARGIN` antes de serem aplicadas aqui.
        alpha_min: Início da varredura de triagem [graus].
        alpha_max: Fim da varredura de triagem [graus].
        alpha_step: Passo da varredura de triagem. Mais grosseiro que o do
            XFOIL: a peneira não precisa de resolução, só de ordem de grandeza.
        reynolds: Número de Reynolds.
        ncrit: Parâmetro N do método e^N (mesmo do XFOIL).
        model_size: Tamanho do modelo NeuralFoil.
        enabled: Permite desligar a peneira sem alterar o restante do código.
    """

    def __init__(
        self,
        constraints: Sequence[AeroConstraint] = (),
        alpha_min: float = -4.0,
        alpha_max: float = 18.0,
        alpha_step: float = 2.0,
        reynolds: float = 500_000.0,
        ncrit: float = 9.0,
        model_size: str = DEFAULT_MODEL_SIZE,
        enabled: bool = True,
    ) -> None:
        self.constraints = list(constraints)
        self.alphas = np.arange(alpha_min, alpha_max + 1e-9, alpha_step)
        self.reynolds = float(reynolds)
        self.ncrit = float(ncrit)
        self.model_size = model_size
        self.enabled = bool(enabled) and HAS_NEURALFOIL
        self.stats = PrefilterStats()

        if enabled and not HAS_NEURALFOIL:
            logger.info(
                "NeuralFoil não instalado: o pré-filtro aerodinâmico fica "
                "desativado e todos os candidatos irão ao XFOIL. Para acelerar "
                "a otimização, instale com 'pip install neuralfoil'."
            )
        elif self.enabled:
            logger.info(
                "Pré-filtro NeuralFoil ativo (modelo '%s', %d ângulos de triagem).",
                self.model_size, len(self.alphas),
            )

    # ------------------------------------------------------------------ #
    def evaluate(self, airfoil: Airfoil) -> PrefilterVerdict:
        """Aplica a peneira a um candidato.

        Args:
            airfoil: Geometria candidata (já aprovada nas checagens geométricas).

        Returns:
            :class:`PrefilterVerdict`. Quando o substituto não está disponível
            ou falha, o veredito é **aceitar** — a peneira nunca é motivo para
            perder um candidato.
        """
        if not self.enabled:
            return PrefilterVerdict(accepted=True)

        import time

        started = time.perf_counter()
        try:
            metrics = self._predict(airfoil)
        except Exception as exc:  # pragma: no cover - proteção do laço
            logger.debug("Pré-filtro falhou em %s (%s); candidato aceito.", airfoil.name, exc)
            return PrefilterVerdict(accepted=True, reason="", evaluated=False)

        verdict = self._judge(metrics)
        verdict.evaluated = True
        self.stats.record(verdict, time.perf_counter() - started)
        return verdict

    # ------------------------------------------------------------------ #
    def _predict(self, airfoil: Airfoil) -> Dict[str, float]:
        """Executa o modelo substituto e resume a polar estimada."""
        coords = airfoil.resample(80).coords
        result = _neuralfoil.get_aero_from_coordinates(
            coordinates=coords,
            alpha=self.alphas,
            Re=self.reynolds,
            n_crit=self.ncrit,
            model_size=self.model_size,
        )

        cl = np.asarray(result["CL"], dtype=float)
        cd = np.asarray(result["CD"], dtype=float)
        cm = np.asarray(result["CM"], dtype=float)
        # 'analysis_confidence' indica quando a rede está extrapolando: valores
        # baixos significam que a estimativa não é confiável e o candidato deve
        # seguir para o XFOIL em vez de ser descartado.
        confidence = float(
            np.min(np.asarray(result.get("analysis_confidence", [1.0]), dtype=float))
        )

        finite = np.isfinite(cl) & np.isfinite(cd) & (cd > 0)
        if not np.any(finite):
            raise ValueError("modelo substituto não produziu pontos válidos")

        alpha = self.alphas[finite]
        cl, cd, cm = cl[finite], cd[finite], cm[finite]
        efficiency = cl / cd

        i_peak = int(np.argmax(cl))
        return {
            "CLmax": float(np.max(cl)),
            "CLmin": float(np.min(cl)),
            "CDmin": float(np.min(cd)),
            "CDmax": float(np.max(cd)),
            "CMmin": float(np.min(cm)),
            "CMmax": float(np.max(cm)),
            "CMref": float(np.mean(cm)),
            "CL_CDmax": float(np.max(efficiency)),
            "alpha_stall": float(alpha[i_peak]),
            "confidence": confidence,
        }

    # ------------------------------------------------------------------ #
    def _judge(self, metrics: Dict[str, float]) -> PrefilterVerdict:
        """Compara as métricas estimadas com os limites afrouxados."""
        confidence = metrics.get("confidence", 1.0)
        if confidence < 0.5:
            # A rede está extrapolando: não é seguro descartar por essa
            # estimativa. Deixa o XFOIL decidir.
            return PrefilterVerdict(accepted=True, metrics=metrics)

        for constraint in self.constraints:
            value = metrics.get(constraint.metric)
            if value is None or not math.isfinite(value):
                continue
            limit = _relaxed_limit(constraint)
            if constraint.operator == ">=" and value < limit:
                return PrefilterVerdict(
                    accepted=False,
                    reason=f"{constraint.metric} ≈ {value:.4f} < {limit:.4f} (limite frouxo)",
                    metrics=metrics,
                )
            if constraint.operator == "<=" and value > limit:
                return PrefilterVerdict(
                    accepted=False,
                    reason=f"{constraint.metric} ≈ {value:.4f} > {limit:.4f} (limite frouxo)",
                    metrics=metrics,
                )

        return PrefilterVerdict(accepted=True, metrics=metrics)


def _relaxed_limit(constraint: AeroConstraint) -> float:
    """Afrouxa um limite pela margem de erro do modelo substituto.

    O afrouxamento é proporcional à magnitude do limite, com um piso absoluto
    para limites próximos de zero — caso típico de ``CM >= 0`` em asa voadora,
    onde um afrouxamento proporcional seria nulo e a peneira ficaria tão rígida
    quanto o gate final.

    Args:
        constraint: Restrição original.

    Returns:
        Limite afrouxado no sentido correto do operador.
    """
    magnitude = max(abs(constraint.value), 0.05)
    slack = magnitude * SURROGATE_MARGIN
    if constraint.operator == ">=":
        return constraint.value - slack
    if constraint.operator == "<=":
        return constraint.value + slack
    return constraint.value


def surrogate_available() -> Tuple[bool, str]:
    """Informa se o modelo substituto está disponível.

    Returns:
        Tupla ``(disponível, mensagem)`` para exibição na interface.
    """
    if HAS_NEURALFOIL:
        version = getattr(_neuralfoil, "__version__", "?")
        return True, f"NeuralFoil {version} disponível — pré-filtro pode ser usado."
    return False, (
        "NeuralFoil não instalado. A otimização funciona sem ele, apenas mais "
        "devagar. Para acelerar: pip install neuralfoil"
    )

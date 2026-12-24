r"""Polar 3D da aeronave, trimagem, margem estática e início do estol.

Como o estol é determinado
--------------------------

Pelo **método da seção crítica**. O VLM entrega o :math:`c_l` de cada faixa; a
polar viscosa da seção diz qual é o :math:`c_{l\max}` daquela faixa naquele
Reynolds. O estol da aeronave começa no ângulo em que a primeira faixa alcança
o próprio limite.

O valor de projeto não é só *quando* isso acontece, mas **onde**. Se a faixa
crítica está na raiz, o estol começa no centro, a aeronave avisa com tremor e
os ailerons continuam funcionando. Se está na ponta, o aileron entra na região
estolada e o avião rola justamente no momento em que o piloto tem menos
autoridade. É a diferença entre um estol dócil e uma queda de asa — e é uma
informação que nenhuma análise 2D pode dar, porque depende da distribuição de
sustentação, que só existe em 3D.

Limites do método
-----------------

O acoplamento é **fraco**: o VLM não é reresolvido com a sustentação da faixa
estolada removida. Isso significa que a polar é confiável até o início do
estol e não descreve o pós-estol. É a mesma limitação do VLM do XFLR5, e a
razão de o relatório marcar explicitamente o ponto a partir do qual a curva
deixa de ter significado físico.

Trimagem e estabilidade
-----------------------

O momento é calculado em torno do CG e inclui a asa, o profundor, o momento de
perfil de cada faixa e a contribuição desestabilizante da fuselagem. O ângulo
de equilíbrio é aquele em que :math:`C_m = 0`, e a margem estática sai da
inclinação da curva:

.. math:: SM = -\frac{dC_m}{dC_L}

Positiva significa estável: um aumento de sustentação gera momento de picar,
que reduz o ângulo de ataque e devolve a aeronave ao equilíbrio.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import Aircraft
from aircraft.mesh import PanelMesh, build_mesh
from aircraft.strip import SectionPolarBank
from aircraft.vlm import VLMError, VLMSolution, VLMSolver
from core.config import Analysis3DConfig
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Passo em que as polares das seções são lidas na iteração não linear [°].
CL_STEP = 0.05


@dataclass
class StripState:
    """Estado de uma faixa em um ponto da polar.

    Attributes:
        y: Posição na envergadura [m].
        chord: Corda local [m].
        area: Área da faixa [m²].
        cl: Sustentação local.
        cl_max: Sustentação máxima da seção no Reynolds local.
        cd: Arrasto de perfil local.
        reynolds: Reynolds local.
        margin: ``cl_max - cl``. Negativo indica faixa estolada.
        surface: Índice da superfície.
    """

    y: float
    chord: float
    area: float
    cl: float
    cl_max: float
    cd: float
    reynolds: float
    margin: float
    surface: int
    #: Pressão dinâmica local / livre (esteira da hélice); 1 fora dela.
    q_ratio: float = 1.0


@dataclass
class AeroPoint:
    """Um ponto da polar da aeronave.

    Attributes:
        alpha: Ângulo de ataque [graus].
        cl: Sustentação da aeronave.
        cd: Arrasto total.
        cd_induced: Parcela induzida.
        cd_viscous: Parcela viscosa das superfícies.
        cd_parasite: Parcela da fuselagem e demais itens.
        cm: Momento de arfagem em torno do CG.
        oswald: Fator de eficiência de envergadura.
        stalled: Alguma faixa alcançou o próprio ``clmax``.
        critical_strip: Índice da faixa de menor margem.
        min_margin: Menor margem para o estol entre as faixas.
        deflection: Deflexão do comando de arfagem neste ponto [graus]. Zero
            quando a polar não é trimada por comando.
        cm_neutral: Momento com o comando neutro. É dele que sai a margem
            estática, porque a margem é definida com o comando **fixo**; na
            polar trimada o ``cm`` vale zero por construção e não serviria.
        trim_clamped: O equilíbrio pediu mais curso do que existe.
        strips: Estado de cada faixa.
    """

    alpha: float
    cl: float
    cd: float
    cd_induced: float
    cd_viscous: float
    cd_parasite: float
    cm: float
    oswald: float
    stalled: bool
    critical_strip: int
    min_margin: float
    deflection: float = 0.0
    cm_neutral: float = float("nan")
    trim_clamped: bool = False
    strips: List[StripState] = field(default_factory=list)

    @property
    def efficiency(self) -> float:
        """Razão ``CL/CD``."""
        return float(self.cl / self.cd) if self.cd > 0 else float("nan")

    def to_row(self) -> Dict[str, object]:
        """Linha de tabela para exportação."""
        return {
            "alpha": self.alpha,
            "CL": self.cl,
            "CD": self.cd,
            "CD_induzido": self.cd_induced,
            "CD_viscoso": self.cd_viscous,
            "CD_parasita": self.cd_parasite,
            "CL_CD": self.efficiency,
            "Cm": self.cm,
            "e": self.oswald,
            "margem_estol": self.min_margin,
            "estolado": self.stalled,
            "deflexao_trim": self.deflection,
        }


@dataclass
class AircraftPolar:
    """Polar completa da aeronave.

    Attributes:
        aircraft: Nome da aeronave.
        points: Pontos da varredura, em alpha crescente.
        stall_alpha: Ângulo em que a primeira faixa estola [graus].
        stall_cl: Sustentação nesse ângulo.
        stall_y: Posição na envergadura onde o estol começa [m].
        stall_relative: Posição relativa ``|y|/(b/2)``: 0 = raiz, 1 = ponta.
        trim_alpha: Ângulo de equilíbrio [graus].
        trim_cl: Sustentação no equilíbrio.
        static_margin: Margem estática, em frações da corda média.
        neutral_point: Posição do ponto neutro em ``x`` [m].
        ground_height: Altura usada no efeito solo; ``None`` em ar livre.
        warnings: Observações relevantes.
    """

    aircraft: str
    points: List[AeroPoint] = field(default_factory=list)
    stall_alpha: float = float("nan")
    stall_cl: float = float("nan")
    stall_y: float = float("nan")
    stall_relative: float = float("nan")
    trim_alpha: float = float("nan")
    trim_cl: float = float("nan")
    static_margin: float = float("nan")
    neutral_point: float = float("nan")
    ground_height: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    #: Correção do CLmax usada e faixa provável, para o resumo.
    clmax_info: Dict[str, str] = field(default_factory=dict)

    # -- consultas ---------------------------------------------------------- #
    @property
    def alpha(self) -> np.ndarray:
        """Ângulos de ataque."""
        return np.array([p.alpha for p in self.points], dtype=float)

    @property
    def cl(self) -> np.ndarray:
        """Sustentação."""
        return np.array([p.cl for p in self.points], dtype=float)

    @property
    def cd(self) -> np.ndarray:
        """Arrasto."""
        return np.array([p.cd for p in self.points], dtype=float)

    @property
    def cm(self) -> np.ndarray:
        """Momento."""
        return np.array([p.cm for p in self.points], dtype=float)

    @property
    def cl_max(self) -> float:
        """Sustentação máxima utilizável (no início do estol)."""
        if math.isfinite(self.stall_cl):
            return float(self.stall_cl)
        return float(np.max(self.cl)) if self.points else float("nan")

    def usable(self) -> List[AeroPoint]:
        """Pontos anteriores ao início do estol."""
        if not math.isfinite(self.stall_alpha):
            return list(self.points)
        return [p for p in self.points if p.alpha <= self.stall_alpha + 1e-9]

    def best_efficiency(self) -> Optional[AeroPoint]:
        """Ponto de maior ``CL/CD`` dentro da faixa utilizável."""
        candidates = [p for p in self.usable() if p.cd > 0 and p.cl > 0]
        return max(candidates, key=lambda p: p.efficiency) if candidates else None

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        best = self.best_efficiency()
        return {
            "CLmax utilizável": round(self.cl_max, 4),
            **getattr(self, "clmax_info", {}),
            "Alpha de estol [°]": (round(self.stall_alpha, 2) if math.isfinite(self.stall_alpha) else
                                   "não atingido na faixa de α"),
            "Estol começa em |y|/(b/2)": (round(self.stall_relative, 3) if math.isfinite(self.stall_relative)
                                          else "—"),
            "Melhor CL/CD": round(best.efficiency, 2) if best else float("nan"),
            "Alpha do melhor CL/CD [°]": round(best.alpha, 2) if best else float("nan"),
            "Em efeito solo": (
                "não" if self.ground_height is None
                else f"sim, a {self.ground_height:.2f} m"
            ),
            "Alpha de equilíbrio [°]": round(self.trim_alpha, 2),
            "CL de equilíbrio": round(self.trim_cl, 4),
            "Margem estática": round(self.static_margin, 4),
            "Ponto neutro em x [m]": round(self.neutral_point, 4),
            **(
                {
                    "Deflexão de equilíbrio [°]": (
                        f"{min(p.deflection for p in self.points):+.1f} a "
                        f"{max(p.deflection for p in self.points):+.1f}"
                    )
                }
                if self.points and any(
                    abs(p.deflection) > 1e-9 for p in self.points
                ) else {}
            ),
        }


# --------------------------------------------------------------------------- #
# Analisador
# --------------------------------------------------------------------------- #


class AircraftAnalyzer:
    """Resolve a aeronave em toda a faixa de ângulos de ataque.

    Args:
        aircraft: Geometria validada.
        bank: Polares viscosas das seções. ``None`` roda o VLM puro.
        config: Parâmetros da análise 3D.
        parasite_cd: Arrasto parasita adicional referido à área alar.
        ground_height: Altura da origem da aeronave em relação ao solo [m].
            ``None`` resolve em ar livre; um valor positivo liga o método das
            imagens e a polar inteira passa a ser a **em efeito solo**.
        airfoils: Geometrias dos perfis, ``nome -> Airfoil``. Usadas para
            estimar o ângulo de sustentação nula quando não há polar — a
            polar, quando existe, tem preferência por incluir o efeito da
            camada limite.
        trim_control: Nome do comando de arfagem que equilibra a aeronave em
            cada ângulo. ``"auto"`` escolhe sozinho o comando de maior
            momento de arfagem; vazio desliga e a polar sai com os comandos
            neutros. Com ele ligado, **cada ponto da polar é um ponto
            trimado**: CL, arrasto e distribuição já incluem a deflexão que o
            equilíbrio exige — o que muda de verdade o CLmax de uma asa
            voadora, onde o elevon defletido descarrega a ponta.
        cancelled: Consultado a cada ângulo; interrompe a varredura.
        propellers: Hélices (:class:`aircraft.slipstream.Propeller`) cuja
            esteira sopra a aeronave. Os coeficientes continuam referidos à
            pressão dinâmica do escoamento livre; o ``cl`` de cada faixa que
            entra na polar viscosa é o local (pela pressão dinâmica dentro da
            esteira).
    """

    def __init__(
        self,
        aircraft: Aircraft,
        bank: Optional[SectionPolarBank],
        config: Analysis3DConfig,
        parasite_cd: float = 0.0,
        ground_height: Optional[float] = None,
        trim_control: str = "",
        airfoils: Optional[Mapping[str, Any]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
        propellers: Optional[Sequence[Any]] = None,
    ) -> None:
        self.aircraft = aircraft
        self.bank = bank
        self.config = config
        self.parasite_cd = float(parasite_cd)
        if bank is not None and hasattr(bank, "set_post_stall"):
            # CDmax da extrapolação pelo alongamento da asa (ou patamar).
            if self._post_stall:
                try:
                    bank.set_post_stall(aircraft.wing.aspect_ratio)
                except Exception:  # noqa: BLE001 - aeronave sem asa: placa plana de AR 10
                    bank.set_post_stall(10.0)
            else:
                bank.set_post_stall(None)
        self.ground_height = ground_height
        self.cancelled = cancelled or (lambda: False)
        # Correção não linear: torção extra do ângulo anterior (partida
        # quente da varredura) e o registro dos ângulos que não convergiram,
        # resumidos num aviso só ao fim de ``run``.
        self._warm_twist: Optional[np.ndarray] = None
        self._warm_alpha = float("nan")
        self._nl_log: Optional[List[Tuple[float, float, bool, str]]] = None

        # A malha depende do Reynolds das faixas (para escolher a polar de
        # onde sai o alpha_L0), e o Reynolds depende da malha. O laço se
        # rompe com uma malha preliminar, sem curvatura, que serve só para
        # medir as cordas.
        self.mesh: PanelMesh = build_mesh(aircraft)
        self._reynolds = self._strip_reynolds()
        self.mesh = build_mesh(
            aircraft,
            self._zero_lift_angles(airfoils)
            if getattr(config, "camber_correction", True) else None,
        )
        self.solver = VLMSolver(
            self.mesh,
            aircraft.reference_area,
            aircraft.reference_chord,
            aircraft.reference_span,
            cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
            ground_height=ground_height,
        )
        # Esteira de hélice: o Reynolds das faixas sopradas sobe com a
        # velocidade local (avaliada na linha de tração, α = 0).
        if propellers is None:
            propellers = getattr(config, "runtime_propellers", None)
        self.propellers = list(propellers or [])
        self.solver.set_slipstream(self.propellers)
        configure_solver(self.solver, aircraft, config)
        if self.propellers:
            bound = np.array([1.0, 0.0, 0.0]) + self.solver.slip_bound
            self._q0 = self.solver.strip_q_ratio(bound)
            self._reynolds = self._reynolds * np.sqrt(self._q0)
        else:
            self._q0 = np.ones(self.mesh.n_strips)
        self.trim_control = self._resolve_trim_control(trim_control)
        self.trim_limit = (
            float(self.mesh.control_limits.get(self.trim_control, 25.0))
            if self.trim_control else 0.0
        )
        self.trim_limit_up = (
            float(self.mesh.control_limits_up.get(self.trim_control, self.trim_limit))
            if self.trim_control else 0.0
        )

    # ------------------------------------------------------------------ #
    def _zero_lift_angles(
        self, airfoils: Optional[Mapping[str, Any]]
    ) -> Dict[str, float]:
        r"""Ângulo de sustentação nula de cada perfil da aeronave [graus].

        Preferência para o valor **medido na polar** do XFOIL, que já inclui o
        efeito da camada limite; a teoria de perfil fino sobre as coordenadas
        entra quando não há polar, e zero quando não há nem geometria.

        Sem esta correção o método de vórtices trata todo perfil como placa
        plana. O erro não é pequeno: na asa voadora de perfil refletido de um
        caso real, o CL saiu 24 % abaixo do de referência, e o arrasto
        induzido — que vai com o quadrado do CL — 41 % abaixo.
        """
        angles: Dict[str, float] = {}
        reference_reynolds = (
            float(np.median(self._reynolds)) if self._reynolds.size else 3e5
        )

        for name in self.aircraft.airfoil_names():
            value = 0.0
            source = "nenhuma"
            if self.bank is not None and name in self.bank:
                data = self.bank.data.get(name)
                if data is not None:
                    value = data.zero_lift_at(reference_reynolds)
                    source = "polar"
            if abs(value) < 1e-9 and airfoils and name in airfoils:
                geometry = airfoils[name]
                getter = getattr(geometry, "zero_lift_angle", None)
                if callable(getter):
                    value = float(getter())
                    source = "geometria"
            angles[name] = float(value)
            if abs(value) > 1e-9:
                logger.debug(
                    "Perfil '%s': alpha_L0 = %+.2f° (%s).", name, value, source
                )
        return angles

    # ------------------------------------------------------------------ #
    def _strip_reynolds(self) -> np.ndarray:
        """Reynolds local de cada faixa, pela corda local."""
        velocity = self.config.velocity_ms
        viscosity = self.config.kinematic_viscosity
        return self.mesh.strip_chord * velocity / viscosity

    # ------------------------------------------------------------------ #
    #: Passo em deflexão para descobrir a eficácia do comando de arfagem.
    TRIM_STEP_DEG = 2.0

    #: Correções de Newton na busca da deflexão de equilíbrio.
    TRIM_ITERATIONS = 4

    #: Abaixo desta correção o ponto já está equilibrado [graus].
    TRIM_TOLERANCE_DEG = 1e-4

    #: Com a correção não linear (cada solve custa segundos), 0,01° basta: o
    #: Cm que sobra é da ordem de 1e-4, abaixo da incerteza da própria polar.
    TRIM_TOLERANCE_NONLINEAR_DEG = 0.01

    def _resolve_trim_control(self, requested: str) -> str:
        """Descobre qual comando equilibra a aeronave.

        ``auto`` escolhe o comando de maior momento de arfagem — que numa asa
        voadora é o elevon e num convencional é o profundor, sem precisar que
        o usuário diga qual é qual. Um nome inexistente vira aviso, não erro:
        rodar a polar com os comandos neutros é melhor do que não rodar nada.
        """
        name = str(requested or "").strip()
        if not name:
            return ""
        available = list(self.mesh.control_names)
        if not available:
            logger.warning(
                "Trimagem por comando pedida, mas a aeronave não declara "
                "comando nenhum; a polar sai com os comandos neutros."
            )
            return ""
        if name.lower() != "auto":
            index = self.mesh.control_index(name)
            if index < 0:
                logger.warning(
                    "Comando de trimagem '%s' não existe; disponíveis: %s.",
                    name, ", ".join(available),
                )
                return ""
            return available[index]

        best, best_power = "", 0.0
        for candidate in available:
            power = abs(self._pitch_power(0.0, candidate))
            if power > best_power:
                best, best_power = candidate, power
        if not best:
            logger.warning(
                "Nenhum comando produz momento de arfagem mensurável; a polar "
                "sai com os comandos neutros."
            )
        return best

    def _pitch_power(self, alpha_deg: float, control: str) -> float:
        """Eficácia em arfagem de um comando, por radiano (com o fator viscoso, se houver)."""
        step = self.TRIM_STEP_DEG
        effect = self._effectiveness()
        k = effect.factor(control, -step) if effect is not None else 1.0
        plus = self.solver.solve(alpha_deg, deflections={control: +step * k})
        minus = self.solver.solve(alpha_deg, deflections={control: -step * k})
        return (plus.cm - minus.cm) / (2.0 * math.radians(step))

    def _effectiveness(self):
        """Fator viscoso dos comandos, quando o banco tem polares defletidas."""
        if getattr(self, "_effect_ready", False):
            return self._effect
        self._effect_ready = True
        self._effect = None
        bank = self.bank
        if (bank is not None and getattr(bank, "has_flaps", lambda: False)() and self.config.viscous
                and getattr(self.config, "flap_polars", True)):
            from aircraft.strip import ControlEffectiveness

            re = float(np.median(self._reynolds)) if np.size(self._reynolds) else 3e5
            self._effect = ControlEffectiveness(bank, self.aircraft, re)
        return self._effect

    # ------------------------------------------------------------------ #
    #: Acima deste ``cl`` local a solução não descreve nenhum escoamento real.
    IMPLAUSIBLE_CL = 4.0

    def evaluate(self, alpha_deg: float) -> AeroPoint:
        """Resolve um ângulo de ataque e monta o ponto da polar.

        Sem comando de trimagem, resolve o ângulo como está. Com ele, resolve
        **duas vezes**: uma com o comando neutro, para saber de quanto momento
        é preciso dar conta e para preservar a margem estática com comando
        fixo, e outra já com a deflexão de equilíbrio. É essa segunda que vira
        o ponto da polar.

        Raises:
            VLMError: Solução singular ou fisicamente implausível.
        """
        last = getattr(self, "_last_trim", None)
        if (self.trim_control and self._nonlinear_enabled() and last is not None and len(last) > 3
                and abs(alpha_deg - last[0]) <= self.WARM_START_SPAN):
            # Varredura trimada com a correção não linear: o ponto neutro (um
            # solve não linear inteiro) é dispensável. Parte-se da deflexão
            # prevista pela tendência e o Cm com o comando fixo sai da
            # eficácia medida entre os dois solves (secante).
            point, deflection, clamped, cm_neutral = self._trim_point(alpha_deg, None)
            point.deflection = float(deflection)
            point.cm_neutral = float(cm_neutral)
            point.trim_clamped = bool(clamped)
            return point

        neutral = self._solve(alpha_deg)
        self.last_neutral = neutral
        self._check_solution(neutral, alpha_deg)
        neutral_point = self._assemble(neutral)
        if not self.trim_control:
            return neutral_point

        point, deflection, clamped, _cm0 = self._trim_point(alpha_deg, neutral_point)
        point.deflection = float(deflection)
        point.cm_neutral = float(neutral_point.cm)
        point.trim_clamped = bool(clamped)
        return point

    def _trim_point(
        self, alpha_deg: float, neutral: Optional[AeroPoint]
    ) -> Tuple[AeroPoint, float, bool, float]:
        r"""Ponto equilibrado, a deflexão, se o curso saturou e o Cm com o comando neutro.

        O alvo é o momento **total** do ponto — não o do VLM. Ele inclui ainda
        o momento de perfil das faixas e o de Munk da fuselagem, que não
        dependem da deflexão mas deslocam o ponto de equilíbrio: mirar só no
        termo potencial deixaria um resíduo que cresce com o ângulo de ataque,
        e a polar não seria de voo equilibrado coisa nenhuma.

        A primeira deflexão vem da tendência da varredura (ou da eficácia do
        comando no VLM linear); as correções seguintes usam a secante dos dois
        últimos solves, que já carrega a eficácia viscosa. Sem ``neutral``, o
        Cm com o comando fixo é estimado pela mesma secante.
        """
        power = self._pitch_power(alpha_deg, self.trim_control)
        if abs(power) < 1e-9:
            if neutral is None:
                neutral = self._assemble(self._solve(alpha_deg))
            return neutral, 0.0, False, neutral.cm

        clamped = False
        history: List[Tuple[float, float, AeroPoint]] = []
        if neutral is not None:
            history.append((0.0, neutral.cm, neutral))
        last = getattr(self, "_last_trim", None)
        near = last is not None and abs(alpha_deg - last[0]) <= self.WARM_START_SPAN
        guess = last[1] + last[2] * (alpha_deg - last[0]) if near else None
        known_slope = last[3] if (near and len(last) > 3 and last[3] * power > 0) else power
        if guess is not None:
            deflection = guess
        elif neutral is not None:
            deflection = math.degrees(-neutral.cm / power)
        else:
            deflection = 0.0
        point = neutral
        slope = known_slope
        for _ in range(self.TRIM_ITERATIONS):
            limit = self.trim_limit_up if deflection < 0 else self.trim_limit
            if limit > 0 and abs(deflection) > limit:
                deflection = math.copysign(limit, deflection)
                clamped = True
            solution = self._solve(alpha_deg, {self.trim_control: deflection})
            self._check_solution(solution, alpha_deg)
            point = self._assemble(solution)
            history.append((deflection, point.cm, point))
            if clamped:
                break
            d1, c1, _ = history[-1]
            if len(history) >= 2:
                d0, c0, _ = history[-2]
                if abs(d1 - d0) > 1e-6:
                    secant = (c1 - c0) / math.radians(d1 - d0)
                    if secant * power > 0 and abs(power) / 3.0 <= abs(secant) <= 3.0 * abs(power):
                        slope = secant
            correction = math.degrees(-c1 / slope)
            tolerance = (self.TRIM_TOLERANCE_NONLINEAR_DEG if self._nonlinear_enabled()
                         else self.TRIM_TOLERANCE_DEG)
            if abs(correction) < tolerance:
                break
            deflection = d1 + correction
        # O ponto devolvido é o último resolvido, com a deflexão dele.
        deflection, cm_final, point = history[-1]
        cm_neutral = neutral.cm if neutral is not None else cm_final - slope * math.radians(deflection)
        if not clamped:
            rate = last[2] if near else 0.0
            if near and abs(alpha_deg - last[0]) > 1e-9:
                rate = (deflection - last[1]) / (alpha_deg - last[0])
            self._last_trim = (float(alpha_deg), float(deflection), float(rate), float(slope))
        return point, deflection, clamped, float(cm_neutral)

    #: Iterações máximas da correção não linear por ponto.
    NONLINEAR_ITERATIONS = 60

    #: Tolerância em ``cl`` local da correção não linear.
    NONLINEAR_TOLERANCE = 2e-4

    #: Coeficiente da viscosidade artificial do pós-estol.
    ARTIFICIAL_VISCOSITY = 0.25
    MAX_TWIST_STEP = math.radians(5.0)
    MAX_TWIST = math.radians(30.0)
    JAC_REFRESH = 3

    #: Para a correção não linear de um ângulo quando o melhor resíduo não cai
    #: mais de 2 % em tantas iterações seguidas (o resíduo que sobra depois do
    #: estol não diminui com mais iterações, só custa tempo).
    NONLINEAR_STAGNATION = 8

    #: Tempo máximo da correção não linear por ângulo [s]; passado, fica a
    #: melhor solução encontrada.
    NONLINEAR_TIME_LIMIT = 20.0

    #: Distância máxima em α [°] para reaproveitar a torção do ângulo anterior.
    WARM_START_SPAN = 3.0

    def _span_laplacian(self, values: np.ndarray) -> np.ndarray:
        """Diferença segunda de ``values`` entre faixas vizinhas da mesma superfície e lado."""
        if getattr(self, "_neighbors", None) is None:
            mesh = self.mesh
            left = np.arange(mesh.n_strips)
            right = np.arange(mesh.n_strips)
            for surf in np.unique(mesh.strip_surface):
                for side in (1, -1):
                    idx = [i for i in range(mesh.n_strips) if mesh.strip_surface[i] == surf
                           and (mesh.strip_y[i] >= 0) == (side > 0) and not mesh.strip_vertical[i]]
                    idx.sort(key=lambda i: abs(mesh.strip_y[i]))
                    for k, i in enumerate(idx):
                        left[i] = idx[k - 1] if k > 0 else i
                        right[i] = idx[k + 1] if k + 1 < len(idx) else i
            self._neighbors = (left, right)
        left, right = self._neighbors
        return values[left] - 2.0 * values + values[right]

    def _span_laplacian_matrix(self) -> np.ndarray:
        n = self.mesh.n_strips
        self._span_laplacian(np.zeros(n))
        left, right = self._neighbors
        m = -2.0 * np.eye(n)
        m[np.arange(n), left] += 1.0
        m[np.arange(n), right] += 1.0
        return m

    def _twist_jacobian(self, alpha_deg, deflections, twist, base_cl=None) -> np.ndarray:
        """Matriz dcl_i/dθ_j do VLM (linearizada, uma fatoração)."""
        return self.solver.twist_jacobian(alpha_deg, deflections=deflections, strip_twist=twist)

    @property
    def _post_stall(self) -> bool:
        return bool(self._nonlinear_enabled() and getattr(self.config, "post_stall", "viterna") == "viterna")

    def _nonlinear_enabled(self) -> bool:
        return bool(self.bank is not None and self.config.viscous
                    and getattr(self.config, "nonlinear_lift", False))

    def _section_data(self, flaps: Optional[List[Any]] = None) -> Dict[str, np.ndarray]:
        """Ângulo de sustentação nula e do clmax de cada faixa [graus].

        Com ``flaps`` (por faixa: ``(dobradiça, deflexão)`` ou ``None``), as
        faixas com comando defletido usam a polar do perfil defletido.
        """
        if getattr(self, "_sections", None) is None:
            mesh = self.mesh
            n = mesh.n_strips
            zero = np.zeros(n)
            amax = np.full(n, np.nan)
            ok = np.zeros(n, bool)
            for i in range(n):
                if mesh.strip_vertical[i]:
                    continue
                inner, outer, blend = mesh.strip_airfoils[i]
                if self.bank.blended(inner, outer, blend)[0] is None:
                    continue
                re = float(self._reynolds[i])
                zero[i] = self.bank.zero_lift(inner, outer, blend, re)
                amax[i] = self.bank.alpha_cl_max(inner, outer, blend, re)
                ok[i] = True
            self._sections = {"zero": zero, "alpha_max": amax, "ok": ok}
            self._flap_sections: Dict[Tuple, Dict[str, np.ndarray]] = {}
        base = self._sections
        if not flaps or not any(flaps):
            return base
        key = tuple((round(f[0], 3), round(f[1], 4)) if f else None for f in flaps)
        cached = self._flap_sections.get(key)
        if cached is not None:
            return cached
        zero, amax = base["zero"].copy(), base["alpha_max"].copy()
        for i, flap in enumerate(flaps):
            if not flap or not base["ok"][i]:
                continue
            inner, outer, blend = self.mesh.strip_airfoils[i]
            re = float(self._reynolds[i])
            zero[i] = self.bank.zero_lift(inner, outer, blend, re, flap=flap)
            amax[i] = self.bank.alpha_cl_max(inner, outer, blend, re, flap=flap)
        out = {"zero": zero, "alpha_max": amax, "ok": base["ok"]}
        if len(self._flap_sections) > 64:
            self._flap_sections.clear()
        self._flap_sections[key] = out
        return out

    def _flap_layout(self) -> List[Any]:
        """Por faixa: ``(dobradiça x/c, [(comando, sinal)])`` ou ``None``."""
        if getattr(self, "_flaps_layout", None) is None:
            mesh = self.mesh
            layout: List[Any] = [None] * mesh.n_strips
            hinge_of: Dict[str, float] = {}
            for surf in self.aircraft.surfaces:
                for item in surf.controls:
                    hinge_of.setdefault(item.name.strip().lower(), float(item.hinge_chord))
            for k, name in enumerate(mesh.control_names):
                mask = np.asarray(mesh.control_masks[k], bool)
                signs = np.asarray(mesh.control_signs[k], float)
                for strip_index in mesh.control_strip_area[k]:
                    panels = np.where((mesh.strip == strip_index) & mask)[0]
                    if panels.size == 0:
                        continue
                    sign = float(signs[panels[0]])
                    if sign == 0.0:
                        continue
                    entry = layout[strip_index] or (hinge_of.get(name.strip().lower(), 0.75), [])
                    entry[1].append((name, sign))
                    layout[strip_index] = entry
            self._flaps_layout = layout
        return self._flaps_layout

    def _strip_flaps(self, deflections: Optional[Mapping[str, float]]) -> Optional[List[Any]]:
        """``(dobradiça, deflexão)`` de cada faixa para estas deflexões (``None`` sem deflexão)."""
        if not deflections or self.bank is None or not getattr(self.bank, "has_flaps", lambda: False)():
            return None
        wanted = {str(k).strip().lower(): float(v) for k, v in deflections.items()}
        out: List[Any] = []
        any_flap = False
        for entry in self._flap_layout():
            if entry is None:
                out.append(None)
                continue
            hinge, items = entry
            delta = sum(sign * wanted.get(name.strip().lower(), 0.0) for name, sign in items)
            if abs(delta) < 1e-6:
                out.append(None)
            else:
                out.append((hinge, delta))
                any_flap = True
        return out if any_flap else None

    def _solve(self, alpha_deg: float, deflections: Optional[Mapping[str, float]] = None) -> VLMSolution:
        r"""VLM, com a correção não linear quando ligada.

        Correção de ângulo (van Dam): o ângulo efetivo de cada faixa é
        :math:`\alpha_e = c_{l,VLM}/2\pi - \Delta\theta + \alpha_{L0}`; a
        polar dá :math:`c_{l,visc}(\alpha_e)` e a torção extra é corrigida em
        :math:`(c_{l,visc} - c_{l,VLM})/2\pi` até os dois baterem. No trecho
        linear da polar isso só ajusta a inclinação à do perfil viscoso; perto
        do clmax a seção satura e a carga passa para as vizinhas, que é como o
        estol se espalha numa asa real. Depois do clmax a polar do XFOIL não
        tem dados: com ``post_stall = "viterna"`` a polar é estendida pela
        extrapolação de Viterna e Corrigan e a seção perde sustentação depois
        do estol; com ``"patamar"`` ela fica no clmax (otimista).
        """
        flaps = self._strip_flaps(deflections)
        # O VLM recebe a deflexão corrigida pela eficácia viscosa do comando
        # (polares defletidas); as polares das faixas usam a deflexão real.
        effect = self._effectiveness()
        deflections_vlm = effect.scale(dict(deflections)) if (effect is not None and deflections) else deflections
        if not self._nonlinear_enabled():
            linear = self.solver.solve(alpha_deg, deflections=deflections_vlm)
            linear.strip_flaps = flaps
            return linear
        mesh = self.mesh
        data = self._section_data(flaps)
        ok = data["ok"]
        two_pi = 2.0 * math.pi
        post = self._post_stall

        memo = getattr(self, "_cl_memo", None)
        if memo is None:
            memo = self._cl_memo = {}

        def evaluate(twist: np.ndarray):
            sol = self.solver.solve(alpha_deg, deflections=deflections_vlm,
                                    strip_twist=twist if np.any(twist) else None)
            qr = sol.strip_q_ratio if sol.strip_q_ratio is not None else 1.0
            # ``cl`` local: dentro da esteira da hélice a faixa vê pressão
            # dinâmica maior, e é com ela que a polar da seção se compara.
            cl_vlm = sol.strip_cl / qr
            alpha_e = np.degrees(cl_vlm / two_pi - twist) + data["zero"]
            target = cl_vlm.copy()
            slope = np.full(mesh.n_strips, two_pi)
            for i in np.where(ok)[0]:
                inner, outer, blend = mesh.strip_airfoils[i]
                re_i = float(self._reynolds[i])
                fl = flaps[i] if flaps else None
                # Lê a polar em passos de 0,05° e guarda: a iteração volta
                # muitas vezes aos mesmos ângulos de cada faixa.
                key = (inner, outer, blend, re_i, fl)
                store = memo.get(key)
                if store is None:
                    store = memo[key] = {}
                pos = float(alpha_e[i]) / CL_STEP
                if not math.isfinite(pos):
                    continue
                k = math.floor(pos)
                part = pos - k
                near = []
                for n in range(k - 1, k + 3) if post else (k, k + 1):
                    v = store.get(n)
                    if v is None:
                        v = store[n] = float(self.bank.cl_at_alpha(inner, outer, blend, n * CL_STEP, re_i, flap=fl))
                    near.append(v)
                mid = near[1:3] if post else near
                value = mid[0] + part * (mid[1] - mid[0])
                if math.isfinite(value):
                    target[i] = value
                    if post:
                        ahead = near[2] + part * (near[3] - near[2])
                        behind = near[0] + part * (near[1] - near[0])
                        if math.isfinite(ahead) and math.isfinite(behind):
                            slope[i] = (ahead - behind) / math.radians(2 * CL_STEP)
            residual = target - cl_vlm
            if post and np.any(slope < 0):
                # Viscosidade artificial nas faixas além do estol (Gallay e
                # Laurendeau, AIAA J. 2015): no ramo descendente da polar o
                # problema tem várias soluções (células de estol); a difusão do
                # cl ao longo da envergadura escolhe a mais suave.
                residual = residual + self.ARTIFICIAL_VISCOSITY * self._span_laplacian(cl_vlm) * (slope < 0)
            err = float(np.max(np.abs(residual[ok]))) if np.any(ok) else 0.0
            norm = float(np.sqrt(np.mean(residual[ok] ** 2))) if np.any(ok) else 0.0
            return {"sol": sol, "alpha_e": alpha_e, "slope": slope, "res": residual, "err": err,
                    "norm": norm, "twist": twist}

        state = evaluate(np.zeros(mesh.n_strips))
        warm = self._warm_twist
        if (warm is not None and warm.shape == (mesh.n_strips,) and math.isfinite(self._warm_alpha)
                and abs(alpha_deg - self._warm_alpha) <= self.WARM_START_SPAN and state["err"] > self.NONLINEAR_TOLERANCE):
            # Partida quente: a torção que equilibrou o ângulo anterior é um
            # chute muito melhor que zero perto do estol, e mantém a varredura
            # no mesmo ramo de solução (o pós-estol tem várias).
            trial = evaluate(np.clip(warm, -self.MAX_TWIST, self.MAX_TWIST))
            if trial["norm"] < state["norm"]:
                state = trial
        a_3d = None
        if post:
            # Resposta do cl de cada faixa a uma torção uniforme de 1°: a
            # "inclinação 3D" usada no passo de Newton diagonal.
            probe = self.solver.solve(alpha_deg, deflections=deflections_vlm,
                                      strip_twist=np.full(mesh.n_strips, math.radians(1.0)))
            qr0 = probe.strip_q_ratio if probe.strip_q_ratio is not None else 1.0
            a_3d = np.maximum((probe.strip_cl - state["sol"].strip_cl) / qr0 / math.radians(1.0), 0.5)
        best = state
        jac, jac_it = None, 0
        lm = 1e-3
        relax = 1.0
        iterations = 0
        t_start = time.perf_counter()
        best_mark, mark_it = best["err"], 0
        stop_reason = ""
        for iterations in range(1, self.NONLINEAR_ITERATIONS + 1):
            if state["err"] < self.NONLINEAR_TOLERANCE:
                break
            if best["err"] < 0.98 * best_mark:
                best_mark, mark_it = best["err"], iterations
            elif iterations - mark_it >= self.NONLINEAR_STAGNATION:
                stop_reason = f"resíduo parado há {self.NONLINEAR_STAGNATION} iterações"
                break
            if time.perf_counter() - t_start > self.NONLINEAR_TIME_LIMIT:
                stop_reason = f"limite de {self.NONLINEAR_TIME_LIMIT:.0f} s por ângulo"
                break
            res, slope, twist = state["res"], state["slope"], state["twist"]
            if not post:
                if iterations > 20:
                    relax = 0.5
                state = evaluate(twist + relax * res / two_pi)
            else:
                if (iterations >= 6 and state["err"] > 20 * self.NONLINEAR_TOLERANCE
                        and (jac is None or iterations - jac_it >= self.JAC_REFRESH)) \
                        or (jac is None and jac_it < 0):
                    # Convergência lenta (faixas além do estol acopladas):
                    # matriz dcl/dθ do VLM para o Newton completo, refeita se o
                    # resíduo ainda não caiu dez iterações depois.
                    jac = self._twist_jacobian(alpha_deg, deflections_vlm, twist, state["sol"].strip_cl)
                    q_j = state["sol"].strip_q_ratio
                    if q_j is not None:
                        jac = jac / q_j[:, None]
                    jac_it = iterations
                if jac is not None:
                    # Levenberg–Marquardt no resíduo das faixas: depois do pico
                    # a Jacobiana pode ser indefinida (várias soluções) e o
                    # Newton puro nem sempre desce; (JᵀJ + λI)δ = −JᵀR desce
                    # sempre em ‖R‖² e vira Newton quando λ → 0.
                    n = mesh.n_strips
                    d_res = (slope[:, None] * (jac / two_pi - np.eye(n)) - jac
                             + self.ARTIFICIAL_VISCOSITY * (slope < 0).astype(float)[:, None]
                             * (self._span_laplacian_matrix() @ jac))
                    sel = np.where(ok)[0]
                    jr = d_res[np.ix_(sel, sel)]
                    jtj, jtr = jr.T @ jr, jr.T @ res[sel]
                    scale = float(np.mean(np.diag(jtj))) or 1.0
                    accepted = False
                    for _ in range(8):
                        step = np.zeros(n)
                        try:
                            step[sel] = -np.linalg.solve(jtj + lm * scale * np.eye(len(sel)), jtr)
                        except np.linalg.LinAlgError:
                            lm *= 10.0
                            continue
                        step = np.clip(np.nan_to_num(step), -self.MAX_TWIST_STEP, self.MAX_TWIST_STEP)
                        trial = evaluate(np.clip(twist + step, -self.MAX_TWIST, self.MAX_TWIST))
                        if trial["norm"] < state["norm"]:
                            state, accepted = trial, True
                            lm = max(lm / 3.0, 1e-8)
                            break
                        lm *= 4.0
                    if not accepted:
                        jac = None  # refaz a Jacobiana na próxima iteração
                        jac_it = -10 ** 6
                else:
                    # Newton por faixa: dR/dθ = s·(a/2π − 1) − a. No trecho
                    # linear (s = a = 2π) é o passo R/2π de sempre.
                    denom = np.maximum(a_3d + slope * (1.0 - a_3d / two_pi), 0.3 * a_3d)
                    step = np.clip(np.nan_to_num(res / denom), -self.MAX_TWIST_STEP, self.MAX_TWIST_STEP)
                    lam, trial = 1.0, None
                    for _ in range(6):
                        trial = evaluate(np.clip(twist + lam * step, -self.MAX_TWIST, self.MAX_TWIST))
                        if trial["norm"] < state["norm"]:
                            break
                        lam *= 0.5
                    state = trial
            if state["err"] < best["err"]:
                best = state
        if state["err"] > best["err"]:
            state = best
        solution, error, last_alpha_e = state["sol"], state["err"], state["alpha_e"]
        solution.nonlinear_iterations = iterations
        solution.nonlinear_error = error
        solution.strip_alpha_effective = last_alpha_e
        solution.strip_flaps = flaps
        # Guarda também a dos solves com comando: na trimagem o mesmo α é
        # resolvido várias vezes com deflexões vizinhas.
        self._warm_twist = np.array(state["twist"], dtype=float)
        self._warm_alpha = float(alpha_deg)
        stalled_now = post and bool(np.any(state["slope"][ok] < 0))
        if error > 0.01:
            accepted = stalled_now and error < 0.05
            if self._nl_log is not None:
                self._nl_log.append((float(alpha_deg), error, accepted, stop_reason))
            elif accepted:
                # Depois do pico a solução não é única (células de estol): o
                # resíduo que sobra é pequeno e o CL integrado é estável.
                logger.info("%sα = %.1f°: pós-estol, correção não linear com resíduo de cl %.3f.",
                            self._where(), alpha_deg, error)
            else:
                logger.warning("%sα = %.1f°: correção não linear não convergiu (resíduo de cl %.3f%s).",
                               self._where(), alpha_deg, error, f"; {stop_reason}" if stop_reason else "")
        return solution

    def _where(self) -> str:
        return f"[solo {self.ground_height:.2f} m] " if self.ground_height else ""

    def _flush_nonlinear_log(self, polar: "AircraftPolar") -> None:
        """Um aviso por varredura, em vez de uma linha por ângulo."""
        raw, self._nl_log = self._nl_log or [], None
        if not raw:
            return
        # Com trimagem cada ângulo é resolvido várias vezes (comando neutro e
        # deflexões de teste): fica um registro por ângulo, o do último solve,
        # que é o ponto da polar.
        by_alpha: Dict[float, Tuple[float, float, bool, str]] = {}
        for item in raw:
            by_alpha[round(item[0], 6)] = item
        log = [by_alpha[k] for k in sorted(by_alpha)]
        bad = [(a, e) for a, e, ok_, _r in log if not ok_]
        post = [a for a, _e, ok_, _r in log if ok_]
        where = self._where()
        if post:
            logger.info("%sPós-estol em %d ângulo(s) (%s°): resíduo pequeno, aceito (a solução depois do pico "
                        "não é única).", where, len(post), _ranges(post))
        if bad:
            worst = max(e for _a, e in bad)
            after = math.isfinite(polar.stall_alpha) and min(a for a, _e in bad) >= polar.stall_alpha - 0.5
            text = (f"{where}Correção não linear sem convergir em {len(bad)} ângulo(s) ({_ranges([a for a, _e in bad])}°; "
                    f"pior resíduo de cl {worst:.3f})")
            if after:
                text += ": todos depois do início do estol, onde o CL é só indicativo."
                logger.info(text)
            else:
                text += ". Os pontos antes do estol com resíduo alto merecem desconfiança."
                logger.warning(text)
                polar.warnings.append(text.replace(where, "").strip())

    def _check_solution(self, solution: VLMSolution, alpha_deg: float) -> None:
        """Rejeita soluções que não descrevem escoamento nenhum.

        Um ``cl`` local de várias unidades não é um resultado ruim: é sinal de
        que a discretização quebrou em algum ponto — tipicamente uma junção
        entre superfícies com painéis quase coincidentes. Entregar esse número
        adiante contaminaria a polar inteira em silêncio, e o usuário só
        perceberia pelo absurdo na carga útil.
        """
        local = solution.strip_cl
        if solution.strip_q_ratio is not None:
            local = local / solution.strip_q_ratio
        peak = float(np.max(np.abs(local))) if local.size else 0.0
        if peak > self.IMPLAUSIBLE_CL:
            index = int(np.argmax(np.abs(local)))
            raise VLMError(
                f"A {alpha_deg:.1f}° o cálculo produziu cl local de {peak:.1f} "
                f"na faixa em y = {self.mesh.strip_y[index]:+.3f} m, o que não "
                "corresponde a escoamento nenhum. A causa usual é uma junção "
                "entre superfícies com painéis quase coincidentes — a raiz de "
                "um winglet ou de uma deriva encostada na asa. Afaste "
                "levemente a superfície ou reduza 'n_span' dela."
            )

    def _assemble(self, solution: VLMSolution) -> AeroPoint:
        """Aplica a correção viscosa e monta o ponto."""
        mesh = self.mesh
        area = self.aircraft.reference_area
        chord_ref = self.aircraft.reference_chord

        strips: List[StripState] = []
        viscous_drag = 0.0
        viscous_moment = 0.0
        margins: List[float] = []

        q_ratio = (solution.strip_q_ratio if solution.strip_q_ratio is not None
                   else np.ones(mesh.n_strips))
        flaps = getattr(solution, "strip_flaps", None)
        for index in range(mesh.n_strips):
            qr = float(q_ratio[index])
            cl_local = float(solution.strip_cl[index]) / qr
            reynolds = float(self._reynolds[index])
            inner, outer, blend = mesh.strip_airfoils[index]
            fl = flaps[index] if flaps else None

            cd_local = float("nan")
            cl_max_local = float("nan")
            if self.bank is not None and self.config.viscous:
                cd_local = self.bank.drag(inner, outer, blend, cl_local, reynolds, flap=fl)
                alpha_e = getattr(solution, "strip_alpha_effective", None)
                if self._post_stall and alpha_e is not None and index < len(alpha_e):
                    # Depois do estol o cl volta a cair: pelo cl, a polar
                    # devolveria o arrasto de antes do estol. No pós-estol o
                    # arrasto sai do ângulo efetivo da seção.
                    a_max = self.bank.alpha_cl_max(inner, outer, blend, reynolds, flap=fl)
                    if math.isfinite(a_max) and alpha_e[index] > a_max:
                        cd_post = self.bank.drag_at_alpha(inner, outer, blend, float(alpha_e[index]), reynolds,
                                                          flap=fl)
                        if math.isfinite(cd_post):
                            cd_local = cd_post
                cl_max_local = self.bank.cl_max(inner, outer, blend, reynolds, flap=fl)
                # Momento do perfil sem deflexão: o do comando já sai do VLM
                # (painéis defletidos); somar o da polar defletida contaria
                # o mesmo momento duas vezes.
                cm_local = self.bank.moment(inner, outer, blend, cl_local, reynolds)
                if math.isfinite(cd_local):
                    viscous_drag += cd_local * mesh.strip_area[index] * qr
                if math.isfinite(cm_local):
                    # Momento de perfil da faixa, referido à corda média.
                    viscous_moment += (
                        cm_local * mesh.strip_area[index] * mesh.strip_chord[index] * qr
                    )

            margin = (
                cl_max_local - cl_local
                if math.isfinite(cl_max_local) else float("inf")
            )
            alpha_e = getattr(solution, "strip_alpha_effective", None)
            if alpha_e is not None and math.isfinite(cl_max_local):
                # Não linear: o cl da faixa satura no clmax, então a margem
                # passa a ser medida em ângulo (convertida em cl por 2π/rad):
                # é negativa quando a seção passou do ângulo do clmax.
                sec = self._section_data(flaps)
                if sec["ok"][index] and math.isfinite(sec["alpha_max"][index]):
                    margin = math.radians(sec["alpha_max"][index] - float(alpha_e[index])) * 2.0 * math.pi
            margins.append(margin)
            strips.append(
                StripState(
                    y=float(mesh.strip_y[index]),
                    chord=float(mesh.strip_chord[index]),
                    area=float(mesh.strip_area[index]),
                    cl=cl_local,
                    cl_max=cl_max_local,
                    cd=cd_local,
                    reynolds=reynolds,
                    margin=float(margin),
                    surface=int(mesh.strip_surface[index]),
                    q_ratio=qr,
                )
            )

        cd_viscous = viscous_drag / area if area > 0 else 0.0
        cm_viscous = (
            viscous_moment / (area * chord_ref) if area > 0 and chord_ref > 0 else 0.0
        )

        cm_fuselage = 0.0
        if self.aircraft.fuselage is not None:
            slope = self.aircraft.fuselage.pitching_moment_slope(area, chord_ref)
            cm_fuselage = slope * math.radians(solution.alpha_deg)

        cd_total = solution.cdi + cd_viscous + self.parasite_cd
        cm_total = solution.cm + cm_viscous + cm_fuselage

        finite = [m for m in margins if math.isfinite(m)]
        min_margin = min(finite) if finite else float("inf")
        critical = int(np.argmin([m if math.isfinite(m) else 1e9 for m in margins]))

        return AeroPoint(
            alpha=float(solution.alpha_deg),
            cl=float(solution.cl),
            cd=float(cd_total),
            cd_induced=float(solution.cdi),
            cd_viscous=float(cd_viscous),
            cd_parasite=float(self.parasite_cd),
            cm=float(cm_total),
            oswald=float(solution.oswald),
            stalled=bool(min_margin <= 0.0),
            critical_strip=critical,
            min_margin=float(min_margin),
            strips=strips,
        )

    # ------------------------------------------------------------------ #
    def run(self, alphas: Optional[Sequence[float]] = None) -> AircraftPolar:
        """Varre a faixa de ângulos e monta a polar completa.

        Args:
            alphas: Ângulos a resolver; padrão vem da configuração.

        Returns:
            :class:`AircraftPolar` com estol, trimagem e margem estática.
        """
        angles = list(alphas) if alphas is not None else self.config.alphas()
        angles = sorted(angles)
        interrupted = False
        self._warm_twist, self._warm_alpha = None, float("nan")
        self._last_trim = None
        self._nl_log = []
        polar = AircraftPolar(
            aircraft=self.aircraft.name, ground_height=self.ground_height
        )

        for alpha in angles:
            # Verificação por ângulo: a varredura inteira leva segundos, e sem
            # isso um cancelamento esperaria por ela.
            if self.cancelled():
                interrupted = True
                break
            polar.points.append(self.evaluate(alpha))

        if interrupted:
            polar.warnings.append(
                "Varredura interrompida pelo usuário: a polar está incompleta."
            )

        polar.points.sort(key=lambda p: p.alpha)
        self._detect_stall(polar)
        self._flush_nonlinear_log(polar)
        self._solve_trim(polar)
        self._check_consistency(polar)
        return polar

    # ------------------------------------------------------------------ #
    def _detect_stall(self, polar: AircraftPolar) -> None:
        """Localiza o início do estol pela seção crítica.

        O ângulo é obtido por interpolação linear da margem entre os dois
        pontos que a cruzam, o que dá resolução melhor que o passo da
        varredura sem custar nenhuma solução adicional.
        """
        if not polar.points:
            return

        half_span = max(self.aircraft.reference_span / 2.0, 1e-9)
        previous: Optional[AeroPoint] = None

        for point in polar.points:
            if point.stalled and math.isfinite(point.min_margin):
                if previous is not None and previous.min_margin > 0:
                    span = previous.min_margin - point.min_margin
                    weight = previous.min_margin / span if span > 0 else 0.0
                    polar.stall_alpha = float(
                        previous.alpha + weight * (point.alpha - previous.alpha)
                    )
                    polar.stall_cl = float(
                        previous.cl + weight * (point.cl - previous.cl)
                    )
                else:
                    polar.stall_alpha = point.alpha
                    polar.stall_cl = point.cl

                strip = point.strips[point.critical_strip]
                polar.stall_y = strip.y
                polar.stall_relative = float(abs(strip.y) / half_span)
                return
            previous = point

        polar.warnings.append(
            "Nenhuma faixa alcançou o clmax dentro da varredura: aumente "
            "'alpha_max' para encontrar o estol."
        )

    # ------------------------------------------------------------------ #
    def _solve_trim(self, polar: AircraftPolar) -> None:
        """Ângulo de equilíbrio, margem estática e ponto neutro.

        Com a polar trimada por comando, ``cm`` vale zero em todo ponto por
        construção — e uma regressão sobre zeros daria margem estática nula.
        A margem é, por definição, medida com o **comando fixo**, então é o
        ``cm`` neutro que entra na conta. O ângulo de equilíbrio também muda
        de significado: passa a ser aquele em que o comando fica neutro, que é
        a atitude para a qual a aeronave foi ajustada.
        """
        if len(polar.points) < 2:
            return

        usable = polar.usable()
        points = usable if len(usable) >= 2 else polar.points
        alpha = np.array([p.alpha for p in points])
        cl = np.array([p.cl for p in points])
        trimmed = bool(self.trim_control)
        cm = np.array(
            [
                p.cm_neutral if trimmed and math.isfinite(p.cm_neutral) else p.cm
                for p in points
            ]
        )

        if trimmed:
            deflection = np.array([p.deflection for p in points])
            self._interpolate_zero(polar, alpha, cl, deflection)
            clamped = [p for p in points if p.trim_clamped]
            if clamped:
                worst = max(clamped, key=lambda p: abs(p.alpha))
                polar.warnings.append(
                    f"O comando '{self.trim_control}' satura antes de "
                    f"equilibrar a partir de {min(p.alpha for p in clamped):.1f}° "
                    f"(até {worst.alpha:.1f}°): o curso de "
                    f"{abs(worst.deflection):.0f}° não é suficiente. Nessa faixa a "
                    "polar não é de voo equilibrado."
                )
        else:
            self._interpolate_zero(polar, alpha, cl, cm)
            if not math.isfinite(polar.trim_alpha):
                polar.warnings.append(
                    "A aeronave não trima na faixa analisada: ajuste a "
                    "incidência do profundor ou a posição do CG."
                )

        if np.ptp(cl) > 1e-6 and np.ptp(cm) > 1e-12:
            slope = float(np.polyfit(cl, cm, 1)[0])
            polar.static_margin = -slope
            polar.neutral_point = float(
                self.aircraft.cg_x - slope * self.aircraft.reference_chord
            )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _interpolate_zero(
        polar: AircraftPolar,
        alpha: np.ndarray,
        cl: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Preenche ``trim_alpha`` e ``trim_cl`` na primeira troca de sinal."""
        for i in range(len(values) - 1):
            if values[i] == 0.0 or values[i] * values[i + 1] < 0:
                weight = (
                    0.0 if values[i] == 0.0
                    else values[i] / (values[i] - values[i + 1])
                )
                polar.trim_alpha = float(
                    alpha[i] + weight * (alpha[i + 1] - alpha[i])
                )
                polar.trim_cl = float(cl[i] + weight * (cl[i + 1] - cl[i]))
                return

    # ------------------------------------------------------------------ #
    def _check_consistency(self, polar: AircraftPolar) -> None:
        """Avisos que separam um resultado utilizável de um enganoso."""
        if math.isfinite(polar.static_margin):
            if polar.static_margin < 0:
                polar.warnings.append(
                    f"Margem estática negativa ({polar.static_margin:.3f}): a "
                    "aeronave é instável em arfagem. Avance o CG."
                )
            elif polar.static_margin < 0.05:
                polar.warnings.append(
                    f"Margem estática de apenas {polar.static_margin:.3f}: "
                    "estável, mas com pouca folga para erro de CG."
                )
            elif polar.static_margin > 0.30:
                polar.warnings.append(
                    f"Margem estática de {polar.static_margin:.3f}: muito "
                    "estável, o que custa arrasto de trimagem e resposta lenta."
                )

        if math.isfinite(polar.stall_relative) and polar.stall_relative > 0.70:
            polar.warnings.append(
                f"O estol começa a {polar.stall_relative:.0%} da semienvergadura "
                "— região de aileron. Considere mais washout ou um perfil de "
                "ponta com clmax maior."
            )

        if self.ground_height is not None:
            polar.warnings.append(
                f"Polar calculada **em efeito solo**, com a aeronave a "
                f"{self.ground_height:.2f} m do chão. Ela vale para a corrida "
                "de decolagem, não para voo livre."
            )

        if self.bank is None or not self.config.viscous:
            polar.warnings.append(
                "Análise sem acoplamento viscoso: o arrasto não inclui a "
                "parcela de perfil e não há detecção de estol."
            )


def _ranges(values: Sequence[float]) -> str:
    """``[7, 8, 9, 12]`` → ``"7–9, 12"`` (passos de até 1,5×o menor intervalo)."""
    vals = sorted(values)
    if not vals:
        return ""
    gaps = [b - a for a, b in zip(vals, vals[1:]) if b > a]
    step = min(gaps) if gaps else 1.0
    out, start, prev = [], vals[0], vals[0]
    for v in vals[1:]:
        if v - prev > 1.5 * step:
            out.append(f"{start:g}" if start == prev else f"{start:g}–{prev:g}")
            start = v
        prev = v
    out.append(f"{start:g}" if start == prev else f"{start:g}–{prev:g}")
    return ", ".join(out)


def configure_solver(solver: VLMSolver, aircraft: Aircraft, config: Any) -> None:
    """Fuselagem no VLM e esteira alinhada, conforme a configuração 3D."""
    solver.relax_wake = int(getattr(config, "wake_relax", 0) or 0)
    try:
        solver.wing_surface = aircraft.surfaces.index(aircraft.wing)
    except Exception:  # noqa: BLE001
        solver.wing_surface = 0
    fus = getattr(aircraft, "fuselage", None)
    if getattr(config, "fuselage_vlm", False) and fus is not None:
        try:
            root_x = float(aircraft.wing.position[0])
        except Exception:  # noqa: BLE001 - sem asa
            root_x = 0.0
        x, r = fus.radius_distribution(root_x)
        solver.set_body(x, r, fus.z_axis)
    else:
        solver.body = None


def spanwise_table(point: AeroPoint) -> List[Dict[str, object]]:
    """Distribuição ao longo da envergadura, em formato de tabela."""
    return [
        {
            "y": s.y,
            "corda": s.chord,
            "cl_local": s.cl,
            "clmax_local": s.cl_max,
            "margem": s.margin,
            "cd_local": s.cd,
            "Reynolds": s.reynolds,
            "carga_local": s.cl * s.chord,
            "superficie": s.surface,
        }
        for s in sorted(point.strips, key=lambda s: s.y)
    ]

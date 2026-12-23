r"""Estabilidade látero-direcional a partir do VLM.

O que este módulo responde
--------------------------

A análise de arfagem diz se a aeronave volta ao ângulo de ataque de equilíbrio.
Ela não diz nada sobre o que acontece quando o vento pega a aeronave de lado —
e é aí que uma asa voadora costuma ser fraca, porque não tem braço de cauda
para dar autoridade à deriva.

As três derivadas que importam:

``Cn_beta``
    **Estabilidade direcional**, ou efeito cata-vento. Positiva significa que
    uma derrapagem à direita gera guinada que aponta o nariz de volta para o
    vento. É a deriva (ou os *endplates*) que a produz; a fuselagem à frente do
    CG trabalha contra.

``Cl_beta``
    **Efeito diedro**. Negativa significa que derrapar para a direita gera
    rolamento para a esquerda, nivelando a aeronave. Vem do diedro, do enflechamento
    e da posição vertical da asa.

``Cy_beta``
    Força lateral, sempre negativa. Entra nos modos dinâmicos, não é um
    critério por si só.

E os modos que elas governam:

*Espiral*: com :math:`C_{l\beta} C_{nr} - C_{n\beta} C_{lr} > 0` a aeronave sai
de uma inclinação sozinha. Com o critério violado ela entra numa espiral lenta
e divergente — recuperável, mas cansativa para o piloto.

*Dutch roll*: a aproximação usual é a estabilidade direcional dinâmica,
:math:`C_{n\beta,\text{din}} = C_{n\beta}\cos\alpha -
\frac{I_z}{I_x} C_{l\beta}\sin\alpha`, que precisa ser positiva. Note que um
efeito diedro **forte demais** piora o dutch roll: é um caso raro em que mais
estabilidade estática dá um modo dinâmico pior.

Método
------

Tudo sai de diferenças centradas sobre o próprio VLM: resolve-se em
:math:`\pm\beta` e em :math:`\pm\hat p`, :math:`\pm\hat r`, e a derivada é a
inclinação. Como o solver é linear no ângulo, a diferença centrada é exata
dentro do modelo — o passo só precisa ser pequeno o bastante para não sair da
faixa em que a geometria da esteira fixa faz sentido.

A fuselagem, se a aeronave tem uma, entra no momento de guinada pela mesma
fórmula de Munk usada na arfagem: um corpo alongado desestabiliza nos dois
eixos, e sem ela a deriva parece maior do que é.

Limitações honestas: o VLM é potencial, então nada aqui inclui o arrasto da
deriva estolada, o efeito da hélice, nem o bloqueio da fuselagem sobre a
deriva. Para uma asa voadora com *endplates* — sem fuselagem longa e sem
hélice na frente da deriva — a estimativa é razoável.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from aircraft.geometry import Aircraft
from aircraft.mesh import PanelMesh, build_mesh
from aircraft.vlm import VLMSolver
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Passo em derrapagem para a diferença centrada [graus].
BETA_STEP_DEG = 2.0

#: Passo nas taxas angulares adimensionais.
RATE_STEP = 0.02

#: Abaixo disto a estabilidade direcional é fraca demais para ser confortável.
#: Não é um limite físico: é a faixa em que aeromodelos desta classe voam bem.
WEAK_CN_BETA = 0.03

#: Acima disto o efeito diedro tende a piorar o dutch roll.
STRONG_CL_BETA = -0.15

#: Desvio da reta tangente a partir do qual a derivada deixa de descrever a
#: curva. Cinco por cento é a folga usual de engenharia para dizer "ainda é
#: linear aqui".
LINEARITY_TOLERANCE = 0.05


@dataclass
class SurfaceShare:
    """Quanto uma superfície contribui para as derivadas.

    Attributes:
        name: Nome da superfície.
        cy_beta: Parcela da força lateral.
        cn_beta: Parcela da estabilidade direcional.
        cl_beta: Parcela do efeito diedro.
    """

    name: str
    cy_beta: float
    cn_beta: float
    cl_beta: float


@dataclass
class LateralDerivatives:
    r"""Derivadas látero-direcionais em um ângulo de ataque.

    Todas por radiano, referidas a :math:`S`, :math:`b` e ao CG informado.

    Attributes:
        alpha: Ângulo de ataque em que foram avaliadas [graus].
        cy_beta: Força lateral por derrapagem.
        cn_beta: Momento de guinada por derrapagem (positivo = estável).
        cl_beta: Momento de rolamento por derrapagem (negativo = estável).
        cy_p: Força lateral por taxa de rolamento.
        cl_p: Amortecimento em rolamento (negativo = amortecido).
        cn_p: Guinada por taxa de rolamento (guinada adversa quando negativa).
        cy_r: Força lateral por taxa de guinada.
        cl_r: Rolamento por taxa de guinada.
        cn_r: Amortecimento em guinada (negativo = amortecido).
        shares: Contribuição de cada superfície.
    """

    alpha: float
    cy_beta: float
    cn_beta: float
    cl_beta: float
    cy_p: float
    cl_p: float
    cn_p: float
    cy_r: float
    cl_r: float
    cn_r: float
    shares: List[SurfaceShare] = field(default_factory=list)

    # -- critérios ---------------------------------------------------------- #
    @property
    def directionally_stable(self) -> bool:
        """``Cn_beta > 0``: a aeronave aponta o nariz para o vento."""
        return self.cn_beta > 0.0

    @property
    def dihedral_stable(self) -> bool:
        """``Cl_beta < 0``: derrapar nivela as asas."""
        return self.cl_beta < 0.0

    @property
    def spiral_criterion(self) -> float:
        r""":math:`C_{l\beta}C_{nr} - C_{n\beta}C_{lr}`; positivo é estável."""
        return self.cl_beta * self.cn_r - self.cn_beta * self.cl_r

    def dynamic_cn_beta(self, inertia_ratio: float) -> float:
        r"""Estabilidade direcional dinâmica, com :math:`I_z/I_x` informado."""
        alpha = math.radians(self.alpha)
        return (
            self.cn_beta * math.cos(alpha)
            - inertia_ratio * self.cl_beta * math.sin(alpha)
        )

    # -- saída -------------------------------------------------------------- #
    def summary(self, inertia_ratio: float = 1.0) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Alpha avaliado [°]": round(self.alpha, 2),
            "Cy_beta [1/rad]": round(self.cy_beta, 5),
            "Cn_beta [1/rad]": round(self.cn_beta, 5),
            "Cl_beta [1/rad]": round(self.cl_beta, 5),
            "Cl_p [1/rad]": round(self.cl_p, 5),
            "Cn_p [1/rad]": round(self.cn_p, 5),
            "Cl_r [1/rad]": round(self.cl_r, 5),
            "Cn_r [1/rad]": round(self.cn_r, 5),
            "Estável em direção": "sim" if self.directionally_stable else "não",
            "Efeito diedro estável": "sim" if self.dihedral_stable else "não",
            "Critério espiral": round(self.spiral_criterion, 6),
            "Espiral estável": "sim" if self.spiral_criterion > 0 else "não",
            "Cn_beta dinâmico": round(self.dynamic_cn_beta(inertia_ratio), 5),
        }

    def to_row(self) -> Dict[str, object]:
        """Linha de tabela para exportação."""
        return {
            "alpha": self.alpha,
            "Cy_beta": self.cy_beta,
            "Cn_beta": self.cn_beta,
            "Cl_beta": self.cl_beta,
            "Cy_p": self.cy_p,
            "Cl_p": self.cl_p,
            "Cn_p": self.cn_p,
            "Cy_r": self.cy_r,
            "Cl_r": self.cl_r,
            "Cn_r": self.cn_r,
            "criterio_espiral": self.spiral_criterion,
        }

    def warnings(self, inertia_ratio: float = 1.0) -> List[str]:
        """Observações que merecem aparecer no relatório."""
        notes: List[str] = []
        if not self.directionally_stable:
            notes.append(
                f"Cn_beta = {self.cn_beta:+.4f} /rad: a aeronave é "
                "direcionalmente instável — uma derrapagem tende a aumentar "
                "sozinha. Aumente a área das derivas ou o braço até o CG."
            )
        elif self.cn_beta < WEAK_CN_BETA:
            notes.append(
                f"Cn_beta = {self.cn_beta:+.4f} /rad é estável, porém fraco "
                f"(referência confortável: acima de {WEAK_CN_BETA:.2f}). "
                "Espere sensibilidade a rajada de través."
            )
        if not self.dihedral_stable:
            notes.append(
                f"Cl_beta = {self.cl_beta:+.4f} /rad: sem efeito diedro. "
                "Derrapar aprofunda a inclinação em vez de nivelar."
            )
        elif self.cl_beta < STRONG_CL_BETA:
            notes.append(
                f"Cl_beta = {self.cl_beta:+.4f} /rad é um efeito diedro forte. "
                "Ele ajuda a espiral e atrapalha o dutch roll; confira o "
                "Cn_beta dinâmico antes de aumentar o diedro."
            )
        if self.spiral_criterion <= 0:
            notes.append(
                "Critério espiral violado: a aeronave não sai sozinha de uma "
                "inclinação. Não é perigoso, mas exige correção constante do "
                "piloto. Mais diedro ou menos deriva melhoram."
            )
        dynamic = self.dynamic_cn_beta(inertia_ratio)
        if dynamic <= 0:
            notes.append(
                f"Cn_beta dinâmico = {dynamic:+.4f} com Iz/Ix = "
                f"{inertia_ratio:.1f}: dutch roll divergente na atitude "
                "analisada."
            )
        if self.cl_p >= 0:
            notes.append(
                f"Cl_p = {self.cl_p:+.4f} /rad: sem amortecimento em "
                "rolamento. Confira a malha — em asa sadia este valor é "
                "sempre negativo."
            )
        return notes


@dataclass
class BetaSweep:
    r"""Varredura em derrapagem, para ver onde a derivada ainda vale.

    A derivada é a inclinação da curva na origem. Ela descreve bem a aeronave
    enquanto a curva for reta — e ela deixa de ser reta, no modelo, pelo fator
    :math:`\cos\beta` do escoamento. Na aeronave real a curva entorta antes,
    quando a deriva estola; o VLM não captura isso, e é por isso que o limite
    reportado aqui é otimista.

    Attributes:
        alpha: Ângulo de ataque da varredura [graus].
        beta: Ângulos de derrapagem [graus].
        cy: Força lateral em cada ângulo.
        cn: Momento de guinada em cada ângulo.
        croll: Momento de rolamento em cada ângulo.
        derivatives: Derivadas na origem, ou seja, a tangente da curva.
        linear_limit_deg: Maior derrapagem em que a tangente ainda descreve a
            curva dentro da tolerância.
        tolerance: Tolerância usada.
    """

    alpha: float
    beta: np.ndarray
    cy: np.ndarray
    cn: np.ndarray
    croll: np.ndarray
    derivatives: "LateralDerivatives"
    linear_limit_deg: float
    tolerance: float = LINEARITY_TOLERANCE

    def rows(self) -> List[Dict[str, object]]:
        """Tabela para exportação, com a tangente ao lado da curva."""
        slope = self.derivatives.cn_beta
        return [
            {
                "beta": float(self.beta[i]),
                "Cy": float(self.cy[i]),
                "Cn": float(self.cn[i]),
                "Cl": float(self.croll[i]),
                "Cn_pela_tangente": float(slope * math.radians(self.beta[i])),
            }
            for i in range(self.beta.size)
        ]

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Varredura até [°]": round(float(self.beta[-1]), 1),
            "Linear até [°]": round(self.linear_limit_deg, 1),
            "Tolerância adotada": f"{self.tolerance * 100:.0f} %",
        }


@dataclass
class CrosswindCase:
    """Derrapagem imposta por vento de través na corrida de decolagem.

    Em voo livre um vento constante de través **não** produz derrapagem: a
    aeronave voa em relação à massa de ar e apenas deriva em relação ao solo.
    Na corrida, não: as rodas prendem a trajetória à pista, o nariz aponta na
    direção dela, e o vento lateral vira derrapagem de verdade. É por isso que
    este caso é avaliado na velocidade de rotação.

    Attributes:
        crosswind_ms: Componente de vento perpendicular à pista [m/s].
        speed_ms: Velocidade aerodinâmica considerada [m/s].
        beta_deg: Derrapagem resultante [graus].
        cy: Coeficiente de força lateral.
        cn: Coeficiente de guinada.
        croll: Coeficiente de rolamento.
        side_force_n: Força lateral [N].
        yaw_moment_nm: Momento de guinada a ser equilibrado [N·m].
        roll_moment_nm: Momento de rolamento a ser equilibrado [N·m].
        within_linear: A derrapagem cai dentro da faixa linear da varredura.
    """

    crosswind_ms: float
    speed_ms: float
    beta_deg: float
    cy: float
    cn: float
    croll: float
    side_force_n: float
    yaw_moment_nm: float
    roll_moment_nm: float
    within_linear: bool = True

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Vento de través [m/s]": round(self.crosswind_ms, 2),
            "Velocidade considerada [m/s]": round(self.speed_ms, 2),
            "Derrapagem resultante [°]": round(self.beta_deg, 2),
            "Força lateral [N]": round(self.side_force_n, 2),
            "Momento de guinada a equilibrar [N·m]": round(self.yaw_moment_nm, 3),
            "Momento de rolamento a equilibrar [N·m]": round(
                self.roll_moment_nm, 3
            ),
            "Dentro da faixa linear": "sim" if self.within_linear else "não",
        }

    def warnings(self) -> List[str]:
        """Observações que merecem aparecer no relatório."""
        notes: List[str] = []
        if not self.within_linear:
            notes.append(
                f"O vento de través impõe {self.beta_deg:.1f}° de derrapagem, "
                "fora da faixa em que a derivada descreve a curva. Leia os "
                "momentos da varredura, não da derivada."
            )
        if self.beta_deg > 15.0:
            notes.append(
                f"Derrapagem de {self.beta_deg:.1f}° na rotação é muita: a "
                "deriva real provavelmente já estolou, e o modelo potencial "
                "superestima a força lateral que ela produz."
            )
        if self.cn < 0:
            notes.append(
                "Com este vento a aeronave guina **para longe** do vento em "
                "vez de contra ele: a derrapagem cresce sozinha na corrida."
            )
        return notes


class LateralAnalyzer:
    """Extrai as derivadas látero-direcionais de uma geometria.

    Args:
        aircraft: Geometria validada.
        ground_height: Altura do solo, se a análise for em efeito solo.
        beta_step: Passo em derrapagem [graus].
        rate_step: Passo nas taxas angulares adimensionais.
    """

    def __init__(
        self,
        aircraft: Aircraft,
        ground_height: Optional[float] = None,
        beta_step: float = BETA_STEP_DEG,
        rate_step: float = RATE_STEP,
        mesh: Optional[PanelMesh] = None,
    ) -> None:
        self.aircraft = aircraft
        self.beta_step = float(beta_step)
        self.rate_step = float(rate_step)
        self.mesh = mesh if mesh is not None else build_mesh(aircraft)
        self.solver = VLMSolver(
            self.mesh,
            aircraft.reference_area,
            aircraft.reference_chord,
            aircraft.reference_span,
            cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
            ground_height=ground_height,
        )
        #: Parcela instável da fuselagem em Cn_beta [1/rad] (positiva).
        self.body_cn = body_yaw_slope(aircraft)

    # ------------------------------------------------------------------ #
    def evaluate(self, alpha_deg: float) -> LateralDerivatives:
        """Deriva tudo em um ângulo de ataque."""
        step = self.beta_step
        plus = self.solver.solve(alpha_deg, +step)
        minus = self.solver.solve(alpha_deg, -step)
        denominator = 2.0 * math.radians(step)

        # Conversão para a convenção aeronáutica padrão. O solver usa o eixo
        # ``x`` apontando **para jusante**; a convenção dos livros usa ``x``
        # para a frente. As duas se relacionam por uma rotação de 180° em
        # torno de ``y``, que inverte o sentido de ``beta``, de ``p`` e de
        # ``r``, e também o de ``Cl`` e ``Cn``. Numa derivada de momento os
        # dois sinais se cancelam; numa derivada de força lateral sobra um.
        # Daí a regra: ``Cy`` troca de sinal, ``Cl`` e ``Cn`` não.
        #
        # No fim, os sinais são os que qualquer relatório de projeto espera:
        # ``Cn_beta > 0`` e ``Cl_beta < 0`` são estáveis, ``Cy_beta < 0``.
        cy_beta = -(plus.cy - minus.cy) / denominator
        cn_beta = (plus.cn - minus.cn) / denominator - self.body_cn
        cl_beta = (plus.croll - minus.croll) / denominator

        cy_p, cl_p, cn_p = self._rate_derivatives(alpha_deg, axis=0)
        cy_r, cl_r, cn_r = self._rate_derivatives(alpha_deg, axis=2)

        return LateralDerivatives(
            alpha=float(alpha_deg),
            cy_beta=float(cy_beta),
            cn_beta=float(cn_beta),
            cl_beta=float(cl_beta),
            cy_p=float(cy_p),
            cl_p=float(cl_p),
            cn_p=float(cn_p),
            cy_r=float(cy_r),
            cl_r=float(cl_r),
            cn_r=float(cn_r),
            shares=self._surface_shares(plus, minus, denominator),
        )

    # ------------------------------------------------------------------ #
    def sweep(
        self,
        alpha_deg: float,
        beta_max: float = 15.0,
        beta_step: float = 2.5,
        derivatives: Optional[LateralDerivatives] = None,
        tolerance: float = LINEARITY_TOLERANCE,
    ) -> BetaSweep:
        """Varre a derrapagem e diz até onde a derivada descreve a curva.

        Args:
            alpha_deg: Ângulo de ataque.
            beta_max: Maior derrapagem da varredura [graus].
            beta_step: Passo [graus].
            derivatives: Derivadas já calculadas; recalcula se omitido.
            tolerance: Desvio relativo aceito entre curva e tangente.

        Returns:
            :class:`BetaSweep`.
        """
        derivatives = derivatives or self.evaluate(alpha_deg)
        count = max(2, int(round(abs(beta_max) / max(beta_step, 1e-6))) + 1)
        betas = np.linspace(0.0, abs(beta_max), count)

        cy, cn, croll = [], [], []
        for beta in betas:
            # A varredura é feita e publicada na convenção aeronáutica. Como a
            # resposta é ímpar em beta, resolver no valor positivo do solver e
            # inverter apenas ``Cy`` dá exatamente a curva certa — a mesma
            # regra das derivadas.
            solution = self.solver.solve(alpha_deg, float(beta))
            cy.append(-solution.cy)
            cn.append(solution.cn - self._body_cn_at(float(beta)))
            croll.append(solution.croll)

        cn_array = np.asarray(cn, float)
        limit = _linear_limit(betas, cn_array, derivatives.cn_beta, tolerance)

        return BetaSweep(
            alpha=float(alpha_deg),
            beta=betas,
            cy=np.asarray(cy, float),
            cn=cn_array,
            croll=np.asarray(croll, float),
            derivatives=derivatives,
            linear_limit_deg=limit,
            tolerance=float(tolerance),
        )

    # ------------------------------------------------------------------ #
    def crosswind(
        self,
        alpha_deg: float,
        crosswind_ms: float,
        speed_ms: float,
        density: float = 1.225,
        linear_limit_deg: float = 90.0,
    ) -> CrosswindCase:
        r"""Avalia a derrapagem que um vento de través impõe na corrida.

        A derrapagem é geométrica: :math:`\beta = \arctan(V_{través}/V)`. O
        resultado sai em momentos dimensionais, porque é assim que se decide se
        o leme (ou o elevon) dá conta.

        Args:
            alpha_deg: Ângulo de ataque na condição.
            crosswind_ms: Componente perpendicular à pista [m/s].
            speed_ms: Velocidade aerodinâmica, tipicamente a de rotação [m/s].
            density: Massa específica do ar [kg/m³].
            linear_limit_deg: Limite da faixa linear, para o aviso.

        Raises:
            ValueError: Se a velocidade não for positiva.
        """
        if speed_ms <= 0:
            raise ValueError(
                "A velocidade do caso de vento de través precisa ser positiva."
            )
        beta = math.degrees(math.atan2(abs(crosswind_ms), speed_ms))
        solution = self.solver.solve(alpha_deg, beta)

        cn = float(solution.cn) - self._body_cn_at(beta)
        total_speed = math.hypot(speed_ms, crosswind_ms)
        pressure = 0.5 * density * total_speed**2
        area = self.aircraft.reference_area
        span = self.aircraft.reference_span

        cy = -solution.cy
        return CrosswindCase(
            crosswind_ms=float(crosswind_ms),
            speed_ms=float(speed_ms),
            beta_deg=float(beta),
            cy=float(cy),
            cn=cn,
            croll=float(solution.croll),
            side_force_n=float(cy * pressure * area),
            yaw_moment_nm=float(cn * pressure * area * span),
            roll_moment_nm=float(solution.croll * pressure * area * span),
            within_linear=bool(beta <= linear_limit_deg + 1e-9),
        )

    # ------------------------------------------------------------------ #
    def _body_cn_at(self, beta_deg: float) -> float:
        """Momento de Munk da fuselagem: ∝ sen β · cos β."""
        return self.body_cn * 0.5 * math.sin(2.0 * math.radians(beta_deg))

    def _rate_derivatives(
        self, alpha_deg: float, axis: int
    ) -> Tuple[float, float, float]:
        """Derivadas em relação a ``p̂`` (``axis=0``) ou ``r̂`` (``axis=2``)."""
        step = self.rate_step
        forward: List[float] = [0.0, 0.0, 0.0]
        backward: List[float] = [0.0, 0.0, 0.0]
        forward[axis] = +step
        backward[axis] = -step

        plus = self.solver.solve(alpha_deg, 0.0, tuple(forward))
        minus = self.solver.solve(alpha_deg, 0.0, tuple(backward))
        denominator = 2.0 * step
        return (
            -(plus.cy - minus.cy) / denominator,
            (plus.croll - minus.croll) / denominator,
            (plus.cn - minus.cn) / denominator,
        )

    # ------------------------------------------------------------------ #
    def _surface_shares(
        self, plus, minus, denominator: float
    ) -> List[SurfaceShare]:
        """Separa as derivadas por superfície.

        Sem isto, um ``Cn_beta`` baixo não diz o que fazer. Com a separação
        fica visível se a deriva contribui pouco por ser pequena ou se a asa
        está anulando o que ela produz.
        """
        if plus.panel_force is None or minus.panel_force is None:
            return []

        mesh = self.mesh
        cg = np.asarray([self.aircraft.cg_x, 0.0, self.aircraft.cg_z], float)
        arm = 0.5 * (mesh.vortex_a + mesh.vortex_b) - cg
        area = self.aircraft.reference_area
        span = max(self.aircraft.reference_span, 1e-9)

        delta_force = plus.panel_force - minus.panel_force
        delta_moment = np.cross(arm, delta_force)

        shares: List[SurfaceShare] = []
        for index, surface in enumerate(self.aircraft.surfaces):
            panels = np.asarray(
                [mesh.strip_surface[s] == index for s in mesh.strip], bool
            )
            if not panels.any():
                continue
            side = -float(np.sum(delta_force[panels, 1]))
            roll = float(np.sum(delta_moment[panels, 0]))
            yaw = float(np.sum(delta_moment[panels, 2]))
            shares.append(
                SurfaceShare(
                    name=surface.name,
                    cy_beta=side / (0.5 * area) / denominator,
                    cl_beta=roll / (0.5 * area * span) / denominator,
                    cn_beta=yaw / (0.5 * area * span) / denominator,
                )
            )
        if self.body_cn > 0:
            shares.append(SurfaceShare("fuselagem", 0.0, -self.body_cn, 0.0))
        return shares


def body_yaw_slope(aircraft: Aircraft) -> float:
    """Parcela da fuselagem em Cn_beta [1/rad], positiva = desestabiliza."""
    fus = aircraft.fuselage
    if fus is None:
        return 0.0
    return float(fus.pitching_moment_slope(aircraft.reference_area, aircraft.reference_span))


def _linear_limit(
    betas: np.ndarray,
    values: np.ndarray,
    slope: float,
    tolerance: float,
) -> float:
    """Maior derrapagem em que a tangente ainda descreve a curva.

    Percorre do menor ângulo para o maior e para no **primeiro** que estoura a
    tolerância: uma curva que volta a se aproximar da reta depois de se afastar
    não recupera a validade da derivada no meio do caminho.
    """
    limit = 0.0
    for beta, value in zip(betas, values):
        if beta <= 0.0:
            continue
        reference = slope * math.radians(float(beta))
        if abs(reference) < 1e-12:
            continue
        if abs(float(value) - reference) > tolerance * abs(reference):
            break
        limit = float(beta)
    return limit


def analyze_lateral(
    aircraft: Aircraft,
    alpha_deg: float,
    ground_height: Optional[float] = None,
) -> LateralDerivatives:
    """Atalho: derivadas látero-direcionais em um ângulo de ataque."""
    return LateralAnalyzer(aircraft, ground_height=ground_height).evaluate(alpha_deg)

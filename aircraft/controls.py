r"""Superfícies de controle: eficácia, trimagem e autoridade.

O que este módulo responde
--------------------------

As análises anteriores dizem o que a aeronave **faz**. Esta diz se o piloto
consegue **mandar** nela:

* Quanto de profundor é preciso para trimar em cada ângulo de ataque — e se
  isso cabe no curso disponível.
* Que taxa de rolamento o aileron entrega, em graus por segundo.
* Quanto de leme o vento de través exige na corrida de decolagem, e se sobra.
* Se o comando de arfagem tem autoridade para rotacionar dentro da pista.

O último item é o que mais reprova projeto de AeroDesign na prática: a
aeronave tem sustentação de sobra e não levanta o nariz, porque o CG está à
frente demais ou o profundor é pequeno demais.

Convenção de sinais
-------------------

As deflexões seguem a convenção da geometria: positivo é **bordo de fuga para
baixo** numa superfície horizontal e **para a direita** numa vertical. Os
momentos saem na convenção aeronáutica padrão — ``x`` para a frente, ``y`` para
a direita, ``z`` para baixo:

===========  ================================================
``Cm_delta`` negativo: profundor para baixo abaixa o nariz
``Cl_delta`` negativo: aileron positivo rola para a esquerda
``Cn_delta`` positivo: leme positivo aponta o nariz à direita
===========  ================================================

Onde o modelo é confiável e onde não é
--------------------------------------

A eficácia em **sustentação e momento** (``CL_delta``, ``Cm_delta``,
``Cl_delta``) é o ponto forte do método: sai da mesma solução potencial que já
foi validada contra resultados analíticos, e o erro típico é a superestimação
por não haver folga na articulação nem separação.

Já o **momento de guinada do aileron** (``Cn_delta``) sai do campo próximo, e
campo próximo é justamente onde um VLM erra o arrasto induzido. O sinal pode
sair invertido em relação à guinada adversa que a aeronave real apresenta.
O módulo avisa disso em vez de deixar o número passar como se fosse confiável.

Deflexões acima de uns 15° também saem da faixa em que girar a normal
representa a física: a superfície real começa a separar e a eficácia satura,
enquanto o modelo continua linear. Os avisos apontam quando isso acontece.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from aircraft.geometry import Aircraft
from aircraft.mesh import PanelMesh, build_mesh
from aircraft.vlm import VLMError, VLMSolver
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Passo de deflexão da diferença centrada [graus].
DEFLECTION_STEP_DEG = 2.0

#: Acima disto o tratamento linearizado exagera a eficácia.
LINEAR_DEFLECTION_LIMIT = 15.0

#: Fração do curso a partir da qual convém avisar que sobra pouco.
TIGHT_AUTHORITY = 0.80

#: Ângulo de hélice de rolamento considerado bom para aeromodelo desta classe.
GOOD_HELIX_ANGLE = 0.07

#: Resíduo de momento acima do qual a trimagem não fechou.
RESIDUAL_TOLERANCE = 1e-4

#: Correções de Newton na busca da deflexão de equilíbrio.
TRIM_ITERATIONS = 4

#: Abaixo desta correção o ponto já está equilibrado [graus].
TRIM_TOLERANCE_DEG = 1e-4


@dataclass
class ControlDerivatives:
    """Eficácia de um comando, por radiano e por grau.

    Attributes:
        name: Nome do comando.
        alpha: Ângulo de ataque em que foi avaliado [graus].
        cl_delta: Sustentação por deflexão.
        cm_delta: Momento de arfagem por deflexão.
        croll_delta: Momento de rolamento por deflexão.
        cn_delta: Momento de guinada por deflexão.
        cy_delta: Força lateral por deflexão.
        max_deflection: Curso máximo declarado [graus].
        panels: Painéis que o comando move.
    """

    name: str
    alpha: float
    cl_delta: float
    cm_delta: float
    croll_delta: float
    cn_delta: float
    cy_delta: float
    max_deflection: float = 25.0
    panels: int = 0
    up_deflection: float = 0.0

    def limit(self, sign: float) -> float:
        """Curso no sentido de ``sign`` (positivo: bordo de fuga desce)."""
        return self.up_deflection if sign < 0 and self.up_deflection > 0 else self.max_deflection

    @property
    def per_degree(self) -> Dict[str, float]:
        """As mesmas derivadas por grau, que é como se pensa no hangar."""
        factor = math.radians(1.0)
        return {
            "CL_delta": self.cl_delta * factor,
            "Cm_delta": self.cm_delta * factor,
            "Cl_delta": self.croll_delta * factor,
            "Cn_delta": self.cn_delta * factor,
            "Cy_delta": self.cy_delta * factor,
        }

    @property
    def dominant_axis(self) -> str:
        """Eixo em que o comando age com mais força."""
        options = {
            "arfagem": abs(self.cm_delta),
            "rolamento": abs(self.croll_delta),
            "guinada": abs(self.cn_delta),
        }
        return max(options, key=lambda key: options[key])

    def to_row(self) -> Dict[str, object]:
        """Linha de tabela para exportação."""
        row: Dict[str, object] = {
            "comando": self.name,
            "alpha": self.alpha,
            "CL_delta_rad": self.cl_delta,
            "Cm_delta_rad": self.cm_delta,
            "Cl_delta_rad": self.croll_delta,
            "Cn_delta_rad": self.cn_delta,
            "Cy_delta_rad": self.cy_delta,
            "eixo_dominante": self.dominant_axis,
            "curso_maximo": self.max_deflection,
        }
        row.update({f"{k}_grau": v for k, v in self.per_degree.items()})
        return row

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório, por grau."""
        degree = self.per_degree
        return {
            "Comando": self.name,
            "Eixo dominante": self.dominant_axis,
            "CL por grau": round(degree["CL_delta"], 5),
            "Cm por grau": round(degree["Cm_delta"], 5),
            "Cl por grau": round(degree["Cl_delta"], 5),
            "Cn por grau": round(degree["Cn_delta"], 5),
            "Curso máximo [°]": (round(self.max_deflection, 1) if self.limit(-1) == self.max_deflection else
                                 f"{self.max_deflection:.1f} para baixo, {self.limit(-1):.1f} para cima"),
            "Painéis movidos": self.panels,
        }


@dataclass
class TrimSolution:
    """Deflexão necessária para anular um momento.

    Attributes:
        control: Comando usado.
        alpha: Ângulo de ataque [graus].
        deflection: Deflexão necessária [graus].
        residual: Coeficiente de momento que sobra depois da deflexão.
        within_limit: A deflexão cabe no curso disponível.
        usage: Fração do curso consumida.
        cl: Sustentação resultante.
    """

    control: str
    alpha: float
    deflection: float
    residual: float
    within_limit: bool
    usage: float
    cl: float = float("nan")

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Comando": self.control,
            "Alpha [°]": round(self.alpha, 2),
            "Deflexão necessária [°]": round(self.deflection, 2),
            "Fração do curso": round(self.usage, 3),
            "Cabe no curso": "sim" if self.within_limit else "não",
            "CL resultante": round(self.cl, 4),
        }


@dataclass
class RollPerformance:
    r"""Rolamento em regime permanente.

    Em rolamento estabelecido o momento do aileron equilibra o amortecimento,
    :math:`C_{l\delta}\,\delta + C_{lp}\,\hat p = 0`, de onde sai a taxa. O
    número que se compara entre projetos é o **ângulo de hélice**
    :math:`pb/2V`, que é adimensional e não depende da velocidade.

    Attributes:
        control: Comando usado.
        deflection: Deflexão aplicada [graus].
        speed_ms: Velocidade de voo [m/s].
        helix_angle: :math:`pb/2V`, adimensional.
        rate_deg_s: Taxa de rolamento [°/s].
        time_to_45_s: Tempo para inclinar 45° [s].
    """

    control: str
    deflection: float
    speed_ms: float
    helix_angle: float
    rate_deg_s: float
    time_to_45_s: float

    def summary(self) -> Dict[str, object]:
        """Resumo para o relatório."""
        return {
            "Comando": self.control,
            "Deflexão [°]": round(self.deflection, 1),
            "Velocidade [m/s]": round(self.speed_ms, 1),
            "Ângulo de hélice pb/2V": round(self.helix_angle, 4),
            "Taxa de rolamento [°/s]": round(self.rate_deg_s, 1),
            "Tempo para 45° [s]": round(self.time_to_45_s, 2),
        }

    def warnings(self) -> List[str]:
        """Observações sobre a resposta em rolamento."""
        notes: List[str] = []
        if abs(self.helix_angle) < GOOD_HELIX_ANGLE:
            notes.append(
                f"Ângulo de hélice de {self.helix_angle:.3f} está abaixo de "
                f"{GOOD_HELIX_ANGLE:.2f}, a referência confortável para "
                "aeromodelo desta classe. A aeronave vai parecer preguiçosa "
                "no rolamento, principalmente com vento de través."
            )
        return notes


class ControlAnalyzer:
    """Extrai eficácia e autoridade dos comandos de uma aeronave.

    Args:
        aircraft: Geometria validada, com comandos declarados.
        mesh: Malha já construída, para reaproveitar.
        ground_height: Altura do solo, quando a análise for em efeito solo.
        step_deg: Passo da diferença centrada em deflexão.
    """

    def __init__(
        self,
        aircraft: Aircraft,
        mesh: Optional[PanelMesh] = None,
        ground_height: Optional[float] = None,
        step_deg: float = DEFLECTION_STEP_DEG,
    ) -> None:
        self.aircraft = aircraft
        self.step_deg = float(step_deg)
        self.mesh = mesh if mesh is not None else build_mesh(aircraft)
        self.solver = VLMSolver(
            self.mesh,
            aircraft.reference_area,
            aircraft.reference_chord,
            aircraft.reference_span,
            cg=(aircraft.cg_x, 0.0, aircraft.cg_z),
            ground_height=ground_height,
        )

    # ------------------------------------------------------------------ #
    @property
    def names(self) -> List[str]:
        """Comandos declarados na aeronave."""
        return list(self.mesh.control_names)

    def has_controls(self) -> bool:
        """Indica se há algum comando para analisar."""
        return bool(self.mesh.control_names)

    # ------------------------------------------------------------------ #
    def derivatives(
        self, alpha_deg: float, beta_deg: float = 0.0
    ) -> List[ControlDerivatives]:
        """Eficácia de todos os comandos em um ângulo de ataque."""
        return [
            self.derivative(name, alpha_deg, beta_deg) for name in self.names
        ]

    def derivative(
        self, name: str, alpha_deg: float, beta_deg: float = 0.0
    ) -> ControlDerivatives:
        """Eficácia de um comando, por diferença centrada."""
        step = self.step_deg
        plus = self.solver.solve(alpha_deg, beta_deg, deflections={name: +step})
        minus = self.solver.solve(alpha_deg, beta_deg, deflections={name: -step})
        denominator = 2.0 * math.radians(step)

        # Conversão para a convenção padrão: o solver usa ``x`` para jusante,
        # então os momentos em torno de ``x`` e ``z`` trocam de sinal. Aqui,
        # diferente das derivadas em derrapagem, não há um segundo sinal para
        # cancelar — a deflexão tem o mesmo sentido nos dois referenciais.
        return ControlDerivatives(
            name=name,
            alpha=float(alpha_deg),
            cl_delta=float((plus.cl - minus.cl) / denominator),
            cm_delta=float((plus.cm - minus.cm) / denominator),
            croll_delta=float(-(plus.croll - minus.croll) / denominator),
            cn_delta=float(-(plus.cn - minus.cn) / denominator),
            cy_delta=float((plus.cy - minus.cy) / denominator),
            max_deflection=float(self.mesh.control_limits.get(name, 25.0)),
            panels=int(np.count_nonzero(self.mesh.control_panels(name))),
            up_deflection=float(self.mesh.control_limits_up.get(name, 0.0)),
        )

    # ------------------------------------------------------------------ #
    def trim(
        self,
        alpha_deg: float,
        control: str,
        target_cm: float = 0.0,
        extra: Optional[Mapping[str, float]] = None,
    ) -> TrimSolution:
        r"""Deflexão que leva o momento de arfagem ao alvo.

        A solução é direta porque o modelo é linear na deflexão:
        :math:`\delta = (C_{m,alvo} - C_{m,0}) / C_{m\delta}`. Ainda assim o
        resultado é **verificado** resolvendo de novo com a deflexão obtida —
        se o resíduo não for desprezível, alguma hipótese de linearidade
        quebrou e é melhor saber.

        Args:
            alpha_deg: Ângulo de ataque.
            control: Comando de arfagem.
            target_cm: Momento desejado; zero é o equilíbrio.
            extra: Outros comandos mantidos defletidos durante a trimagem.

        Raises:
            VLMError: Se o comando não produzir momento de arfagem.
        """
        deflections = dict(extra or {})
        base = self.solver.solve(alpha_deg, deflections=deflections or None)
        derivative = self.derivative(control, alpha_deg)
        if abs(derivative.cm_delta) < 1e-9:
            raise VLMError(
                f"O comando '{control}' não produz momento de arfagem "
                "mensurável; não dá para trimar com ele."
            )

        # Uma passada linear erra um pouco em deflexão grande, porque girar a
        # normal é trigonométrico e não linear. Duas correções de Newton com a
        # mesma inclinação fecham a conta — e sem elas o resíduo aparece como
        # "não está linear" em toda a faixa, o que é ruído, não informação.
        needed = 0.0
        check = base
        for _ in range(TRIM_ITERATIONS):
            correction = math.degrees(
                (target_cm - check.cm) / derivative.cm_delta
            )
            if abs(correction) < TRIM_TOLERANCE_DEG:
                break
            needed += correction
            deflections[control] = needed
            check = self.solver.solve(alpha_deg, deflections=deflections)

        limit = derivative.limit(needed)
        return TrimSolution(
            control=control,
            alpha=float(alpha_deg),
            deflection=float(needed),
            residual=float(check.cm - target_cm),
            within_limit=bool(abs(needed) <= limit + 1e-9),
            usage=float(abs(needed) / limit) if limit > 0 else float("inf"),
            cl=float(check.cl),
        )

    # ------------------------------------------------------------------ #
    def balance_yaw(
        self,
        alpha_deg: float,
        beta_deg: float,
        control: str,
    ) -> TrimSolution:
        """Deflexão de leme que anula a guinada de uma derrapagem.

        É o fecho do caso de vento de través: a análise látero-direcional diz
        quanto momento aparece, e esta diz se o leme dá conta dele.
        """
        base = self.solver.solve(alpha_deg, beta_deg)
        derivative = self.derivative(control, alpha_deg, beta_deg)
        if abs(derivative.cn_delta) < 1e-9:
            raise VLMError(
                f"O comando '{control}' não produz guinada mensurável; não "
                "serve para equilibrar a derrapagem."
            )

        # Momentos na convenção padrão nos dois lados da conta.
        needed = 0.0
        check = base
        for _ in range(TRIM_ITERATIONS):
            # Momentos na convenção padrão nos dois lados da conta.
            correction = math.degrees(check.cn / derivative.cn_delta)
            if abs(correction) < TRIM_TOLERANCE_DEG:
                break
            needed += correction
            check = self.solver.solve(
                alpha_deg, beta_deg, deflections={control: needed}
            )

        limit = derivative.max_deflection
        return TrimSolution(
            control=control,
            alpha=float(alpha_deg),
            deflection=float(needed),
            residual=float(-check.cn),
            within_limit=bool(abs(needed) <= limit + 1e-9),
            usage=float(abs(needed) / limit) if limit > 0 else float("inf"),
            cl=float(check.cl),
        )

    # ------------------------------------------------------------------ #
    def roll_rate(
        self,
        alpha_deg: float,
        control: str,
        deflection: Optional[float] = None,
        speed_ms: float = 14.0,
        roll_damping: Optional[float] = None,
    ) -> RollPerformance:
        r"""Rolamento em regime permanente com o aileron defletido.

        Args:
            alpha_deg: Ângulo de ataque.
            control: Comando de rolamento.
            deflection: Deflexão aplicada; usa o curso máximo se omitida.
            speed_ms: Velocidade de voo.
            roll_damping: ``Cl_p`` já calculado, para reaproveitar.

        Raises:
            VLMError: Se não houver amortecimento em rolamento — sinal de
                malha quebrada, porque numa asa sadia ele nunca é nulo.
        """
        derivative = self.derivative(control, alpha_deg)
        applied = (
            derivative.max_deflection if deflection is None else float(deflection)
        )

        damping = roll_damping
        if damping is None:
            from aircraft.lateral import LateralAnalyzer

            damping = LateralAnalyzer(
                self.aircraft, mesh=self.mesh
            ).evaluate(alpha_deg).cl_p
        if abs(damping) < 1e-9:
            raise VLMError(
                "Amortecimento em rolamento nulo: a taxa de rolamento seria "
                "infinita. Confira a malha."
            )

        # Cl_delta * delta + Cl_p * p̂ = 0
        helix = -derivative.croll_delta * math.radians(applied) / damping
        span = max(self.aircraft.reference_span, 1e-9)
        rate = helix * 2.0 * speed_ms / span
        rate_deg = math.degrees(rate)

        return RollPerformance(
            control=control,
            deflection=float(applied),
            speed_ms=float(speed_ms),
            helix_angle=float(helix),
            rate_deg_s=float(rate_deg),
            time_to_45_s=(
                float(45.0 / abs(rate_deg)) if abs(rate_deg) > 1e-9 else float("inf")
            ),
        )


@dataclass
class ControlAssessment:
    """Tudo o que se apurou sobre os comandos, para o relatório.

    Attributes:
        derivatives: Eficácia de cada comando.
        trims: Deflexão de equilíbrio ao longo da faixa de ângulos.
        roll: Desempenho em rolamento, se houver comando de rolamento.
        rudder: Leme necessário para a derrapagem do vento de través.
        pitch_control: Comando identificado como o de arfagem.
        roll_control: Comando identificado como o de rolamento.
        yaw_control: Comando identificado como o de guinada.
        warnings: Observações relevantes.
    """

    derivatives: List[ControlDerivatives] = field(default_factory=list)
    trims: List[TrimSolution] = field(default_factory=list)
    roll: Optional[RollPerformance] = None
    rudder: Optional[TrimSolution] = None
    pitch_control: str = ""
    roll_control: str = ""
    yaw_control: str = ""
    warnings: List[str] = field(default_factory=list)

    def trim_rows(self) -> List[Dict[str, object]]:
        """Curva de trimagem em tabela."""
        return [
            {
                "alpha": trim.alpha,
                "deflexao": trim.deflection,
                "fracao_do_curso": trim.usage,
                "cabe": trim.within_limit,
                "CL": trim.cl,
            }
            for trim in self.trims
        ]

    def summary(self) -> Dict[str, object]:
        """Resumo curto para o painel e o relatório."""
        data: Dict[str, object] = {
            "Comandos": ", ".join(d.name for d in self.derivatives) or "—",
            "Arfagem": self.pitch_control or "—",
            "Rolamento": self.roll_control or "—",
            "Guinada": self.yaw_control or "—",
        }
        if self.trims:
            worst = max(self.trims, key=lambda t: t.usage)
            data["Maior deflexão de equilíbrio [°]"] = round(worst.deflection, 2)
            data["Maior fração do curso"] = round(worst.usage, 3)
            data["Trima em toda a faixa"] = (
                "sim" if all(t.within_limit for t in self.trims) else "não"
            )
        if self.roll is not None:
            data["Ângulo de hélice pb/2V"] = round(self.roll.helix_angle, 4)
            data["Taxa de rolamento [°/s]"] = round(self.roll.rate_deg_s, 1)
        if self.rudder is not None:
            data["Leme para o vento de través [°]"] = round(
                self.rudder.deflection, 2
            )
            data["Leme cabe no curso"] = (
                "sim" if self.rudder.within_limit else "não"
            )
        return data


def classify_controls(
    derivatives: List[ControlDerivatives],
) -> Dict[str, str]:
    """Descobre qual comando é de arfagem, de rolamento e de guinada.

    Pelo eixo em que cada um age com mais força, e não pelo nome: um elevon
    aparece como comando de arfagem ou de rolamento conforme o modo em que é
    usado, e chamá-lo pelo nome não resolveria. Havendo mais de um candidato
    no mesmo eixo, vence o mais eficaz.
    """
    roles: Dict[str, str] = {}
    for axis, key in (
        ("arfagem", "pitch"), ("rolamento", "roll"), ("guinada", "yaw")
    ):
        candidates = [d for d in derivatives if d.dominant_axis == axis]
        if not candidates:
            continue
        strength = {
            "arfagem": lambda d: abs(d.cm_delta),
            "rolamento": lambda d: abs(d.croll_delta),
            "guinada": lambda d: abs(d.cn_delta),
        }[axis]
        roles[key] = max(candidates, key=strength).name
    if "yaw" not in roles and "roll" in roles:
        # Leme num endplate de um lado só da asa: a força lateral fica longe do
        # eixo e rola mais do que guina. Ainda é o leme: guina, em relação ao
        # que rola, muito mais do que um aileron (0,5 contra 0,1).
        rest = [d for d in derivatives if d.name not in roles.values() and d.dominant_axis == "rolamento"
                and abs(d.cn_delta) > 0.3 * abs(d.croll_delta)]
        if rest:
            roles["yaw"] = max(rest, key=lambda d: abs(d.cn_delta)).name
    return roles


# --------------------------------------------------------------------------- #
# Avisos
# --------------------------------------------------------------------------- #


def deflection_warnings(
    derivatives: List[ControlDerivatives],
    trims: Optional[List[TrimSolution]] = None,
    applied: Optional[Mapping[str, float]] = None,
) -> List[str]:
    """Observações sobre eficácia e autoridade, para o relatório.

    Os avisos saem do que a aeronave **precisa**, não do que ela permite: um
    curso declarado de 25° não é problema nenhum se o voo usa 6°. Só quando
    uma deflexão calculada passa da faixa linear é que o número entregue fica
    otimista, e é aí que convém avisar.

    Args:
        derivatives: Eficácia dos comandos.
        trims: Trimagens e equilíbrios calculados.
        applied: Outras deflexões efetivamente usadas, ``nome -> graus``.
    """
    notes: List[str] = []

    # Maior deflexão que cada comando precisou entregar.
    used: Dict[str, float] = {
        str(name): abs(float(value)) for name, value in (applied or {}).items()
    }
    for trim in trims or []:
        used[trim.control] = max(
            used.get(trim.control, 0.0), abs(trim.deflection)
        )

    for item in derivatives:
        if item.panels == 0:
            notes.append(
                f"O comando '{item.name}' não move painel nenhum. Confira o "
                "trecho de envergadura e a posição da dobradiça."
            )
            continue
        demand = used.get(item.name, 0.0)
        if demand > LINEAR_DEFLECTION_LIMIT:
            notes.append(
                f"O comando '{item.name}' precisa de {demand:.1f}°, além dos "
                f"{LINEAR_DEFLECTION_LIMIT:.0f}° em que girar a normal "
                "representa a física. Nessa deflexão a superfície real já "
                "separa e a eficácia calculada é otimista — o comando "
                "provavelmente não entrega o que a conta promete."
            )
        if item.dominant_axis == "rolamento" and abs(item.cn_delta) > 0:
            notes.append(
                f"A guinada de '{item.name}' (Cn_delta = {item.cn_delta:+.4f} "
                "/rad) vem do campo próximo, que é onde um método de vórtices "
                "erra o arrasto induzido. O sinal pode sair invertido em "
                "relação à guinada adversa real — use como ordem de grandeza, "
                "não como previsão."
            )

    # Um aviso por assunto, e não um por ângulo: a mesma frase repetida vinte
    # vezes afoga o relatório e esconde os avisos que são de fato distintos.
    lista = list(trims or [])
    estouradas = [t for t in lista if not t.within_limit]
    if estouradas:
        pior = max(estouradas, key=lambda t: abs(t.deflection))
        faixa = (
            f"de {min(t.alpha for t in estouradas):.1f}° a "
            f"{max(t.alpha for t in estouradas):.1f}°"
        )
        notes.append(
            f"O comando '{pior.control}' não equilibra a aeronave {faixa}: o "
            f"pior caso pede {pior.deflection:+.1f}°, além do curso "
            "disponível. Recue o CG ou aumente a superfície de arfagem."
        )

    apertadas = [
        t for t in lista if t.within_limit and t.usage > TIGHT_AUTHORITY
    ]
    if apertadas:
        pior = max(apertadas, key=lambda t: t.usage)
        notes.append(
            f"A {pior.alpha:.1f}° o equilíbrio já consome "
            f"{pior.usage * 100:.0f} % do curso de '{pior.control}'. Sobra "
            "pouca margem para manobrar ou corrigir rajada."
        )

    residuais = [t for t in lista if abs(t.residual) > RESIDUAL_TOLERANCE]
    if residuais:
        pior = max(residuais, key=lambda t: abs(t.residual))
        notes.append(
            f"A trimagem de '{pior.control}' não fechou em "
            f"{len(residuais)} ângulo(s); o pior resíduo é "
            f"{pior.residual:+.5f} em Cm, a {pior.alpha:.1f}°. Deflexão "
            "grande o bastante para a resposta ao comando deixar de ser "
            "linear."
        )
    return notes

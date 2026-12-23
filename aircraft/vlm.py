r"""Método dos vórtices em ferradura (*vortex lattice*).

O que o método resolve
----------------------

O escoamento é tratado como potencial e a superfície sustentadora é
representada por uma malha de vórtices em ferradura. Impondo escoamento
tangente em cada ponto de controle chega-se a um sistema linear

.. math:: \mathbf{A}\,\boldsymbol{\Gamma} = -\,\mathbf{V}_\infty\cdot\mathbf{n}

cuja solução dá a circulação de cada painel. Dela saem a sustentação, o
momento e a distribuição de carga ao longo da envergadura.

O que o método **não** resolve: viscosidade. Um VLM puro não sabe o que é
arrasto de perfil nem o que é estol — daria sustentação crescendo para sempre
com o ângulo de ataque. É por isso que este módulo é acoplado às polares do
XFOIL faixa a faixa (:mod:`aircraft.strip`): o VLM entrega a distribuição de
circulação, e a polar viscosa de cada seção diz o que acontece com ela.

Forças
------

A sustentação vem do teorema de Kutta-Joukowski aplicado a cada vórtice
ligado, usando **apenas** a velocidade do escoamento não perturbado:

.. math:: \mathbf{F}_i = \rho\,\Gamma_i\,\bigl(\mathbf{V}_\infty \times
          \boldsymbol{\ell}_i\bigr)

Essa força é, por construção, perpendicular a :math:`\mathbf{V}_\infty` — ou
seja, é sustentação pura, sem contaminação de arrasto.

O arrasto induzido é calculado à parte, no **plano de Trefftz**, longe da
aeronave, onde só resta a esteira:

.. math:: D_i = -\frac{\rho}{2}\sum_s \Gamma_s\,w_s\,\Delta y_s

Efeito solo
-----------

Quando um plano de solo é declarado, ele entra pelo **método das imagens**: a
aeronave inteira é espelhada abaixo do plano, e o sistema-imagem é resolvido
junto. A condição de parede — velocidade normal nula sobre o plano — passa a ser
satisfeita exatamente, sem nenhum coeficiente empírico.

A regra de reflexão da vorticidade num plano de normal :math:`\hat{z}` é:
componentes **tangenciais invertidas**, componente **normal preservada**. Para um
filamento, isso equivale a espelhar as extremidades e inverter a circulação — e
os dois efeitos combinados dão exatamente :math:`(-\omega_x, -\omega_y,
+\omega_z)`, que é o que a condição de parede exige.

Diferente da correção empírica de Wieselsberger, que só reduz o arrasto
induzido, o método das imagens muda **tudo ao mesmo tempo**: a sustentação
cresce para o mesmo ângulo, a distribuição na envergadura se altera, o momento
de arfagem muda e o ponto de início do estol se desloca. São efeitos reais na
decolagem, e nenhum deles aparece num fator multiplicativo.

A separação não é capricho de organização. Calcular o arrasto induzido pela
componente das forças na direção do escoamento (o chamado *near-field*) exige
cancelamento entre parcelas grandes e é notoriamente impreciso em malhas
grosseiras; no plano de Trefftz o mesmo resultado sai de uma integral bem
condicionada. É a razão de o AVL e o XFLR5 fazerem igual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, List, Optional, Tuple

import numpy as np

from aircraft.mesh import PanelMesh
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Distância abaixo da qual um ponto é considerado sobre o filamento.
CORE_RADIUS = 1e-9
#: A partir de quantos pares ponto–ferradura vale usar o núcleo numba.
NUMBA_MIN_PAIRS = 4096

#: Raio do núcleo dos filamentos, em frações da corda de referência.
#:
#: Um filamento de vórtice ideal induz velocidade proporcional a :math:`1/d`, o
#: que diverge quando um ponto de controle passa muito perto dele. Isso não é
#: hipótese: acontece em toda junção entre superfícies — a raiz de um *winglet*
#: fica a poucos milímetros dos painéis da ponta da asa, e o ramo livre da
#: ferradura desce exatamente por ali. Sem regularização, o coeficiente de
#: influência explode, a circulação da superfície menor dispara e contamina a
#: asa inteira.
#:
#: A correção padrão (usada pelo AVL, entre outros) é dar ao filamento um
#: núcleo de raio finito, dentro do qual a velocidade deixa de crescer. Fora do
#: núcleo o resultado é o do vórtice ideal, e o valor abaixo é pequeno o
#: bastante para não alterar as aferições contra asa elíptica e limite 2D.
VORTEX_CORE_FRACTION = 0.01
VORTEX_CORE_PANEL_FRACTION = 0.05
#: Fração da perturbação de parede da fuselagem aplicada aos painéis da asa
#: dentro do corpo (ver ``VLMSolver._body_velocity``).
BODY_CARRYOVER_FACTOR = 0.0


@dataclass
class VLMSolution:
    """Solução do VLM para um ângulo de ataque.

    Attributes:
        alpha_deg: Ângulo de ataque [graus].
        gamma: Circulação de cada painel.
        cl: Coeficiente de sustentação da aeronave.
        cdi: Coeficiente de arrasto induzido.
        cm: Coeficiente de momento de arfagem em torno do CG.
        strip_gamma: Circulação total de cada faixa.
        strip_cl: Coeficiente de sustentação local de cada faixa.
        strip_lift: Sustentação de cada faixa por pressão dinâmica unitária.
        strip_alpha_induced: Ângulo induzido de cada faixa [graus].
        oswald: Fator de eficiência de envergadura :math:`e`.
        ground_height: Altura em relação ao solo [m]; ``None`` em ar livre.
        beta_deg: Ângulo de derrapagem [graus].
        cy: Coeficiente de força lateral.
        cn: Coeficiente de momento de guinada em torno do CG.
        croll: Coeficiente de momento de rolamento em torno do CG.
        panel_force: Força de cada painel por pressão dinâmica unitária,
            usada para separar a contribuição de cada superfície.
    """

    alpha_deg: float
    gamma: np.ndarray
    cl: float
    cdi: float
    cm: float
    strip_gamma: np.ndarray
    strip_cl: np.ndarray
    strip_lift: np.ndarray
    strip_alpha_induced: np.ndarray
    oswald: float = float("nan")
    ground_height: Optional[float] = None
    beta_deg: float = 0.0
    cy: float = 0.0
    cn: float = 0.0
    croll: float = 0.0
    panel_force: Optional[np.ndarray] = None
    #: Razão entre a pressão dinâmica local de cada faixa e a do escoamento
    #: livre (``None`` sem esteira de hélice).
    strip_q_ratio: Optional[np.ndarray] = None


class VLMError(RuntimeError):
    """A solução do VLM não pôde ser obtida ou não é fisicamente utilizável."""


class VLMSolver:
    """Resolve o escoamento potencial sobre a malha da aeronave.

    A matriz de influência depende apenas da geometria e da direção da
    esteira. Como a esteira é fixada na direção do escoamento, a matriz muda
    com o ângulo de ataque — mas a mudança é pequena, e fatorá-la a cada alpha
    custa pouco perto de uma única chamada ao XFOIL.

    Args:
        mesh: Malha de painéis.
        reference_area: Área de referência [m²].
        reference_chord: Corda de referência [m].
        reference_span: Envergadura de referência [m].
        cg: Ponto em torno do qual o momento é calculado ``(x, y, z)``.
        core_radius: Raio do núcleo dos filamentos; ``None`` usa uma fração da
            corda de referência.
        ground_height: Altura da origem da aeronave em relação ao solo [m].
            ``None`` resolve em ar livre. Quando informada, o plano de solo
            fica em :math:`z = -h` e a aeronave-imagem é resolvida junto.
    """

    def __init__(
        self,
        mesh: PanelMesh,
        reference_area: float,
        reference_chord: float,
        reference_span: float,
        cg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        core_radius: Optional[float] = None,
        ground_height: Optional[float] = None,
    ) -> None:
        self.mesh = mesh
        self.reference_area = float(reference_area)
        self.reference_chord = float(reference_chord)
        self.reference_span = float(reference_span)
        self.cg = np.asarray(cg, dtype=float)

        if self.reference_area <= 0:
            raise ValueError("Área de referência deve ser positiva.")

        if core_radius is not None:
            self.core_radius = core_radius if np.ndim(core_radius) else float(core_radius)
        else:
            # Núcleo de cada ferradura proporcional à largura dela (5 %), sem
            # passar do antigo 1 % da corda. Um núcleo fixo, ao refinar a
            # malha, fica do tamanho da distância entre o ponto de controle e
            # os ramos da própria faixa: reduz o downwash e o CL sobe sem
            # convergir (asa retangular AR 6: +4 % de 20 para 80 faixas).
            width = np.linalg.norm(mesh.vortex_b - mesh.vortex_a, axis=1)
            self.core_radius = np.minimum(VORTEX_CORE_PANEL_FRACTION * width,
                                          VORTEX_CORE_FRACTION * max(self.reference_chord, 1e-6))

        self.ground_height = (
            float(ground_height)
            if ground_height is not None and ground_height > 0 else None
        )
        #: Cota do plano de solo. ``None`` em ar livre.
        self.ground_z = -self.ground_height if self.ground_height else None
        #: Esteira de hélice nos pontos de controle e vórtices ligados.
        self.slip_control: Optional[np.ndarray] = None
        self.slip_bound: Optional[np.ndarray] = None
        self.propellers: list = []
        #: Fuselagem como linha de dipolos de escoamento cruzado
        #: (:meth:`set_body`); ``None`` deixa o corpo fora do VLM.
        self.body: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        #: Iterações de alinhamento da esteira (0 = esteira fixa, rígida).
        self.relax_wake: int = 0
        #: Extremidades do trecho alinhado da esteira ``(e_a, e_b)``.
        self._wake_ext: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # ------------------------------------------------------------------ #
    def solve(
        self,
        alpha_deg: float,
        beta_deg: float = 0.0,
        rates: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        deflections: Optional[Mapping[str, float]] = None,
        strip_twist: Optional[np.ndarray] = None,
    ) -> VLMSolution:
        r"""Resolve para um ângulo de ataque e, opcionalmente, de derrapagem.

        ``strip_twist`` (radianos, um por faixa) soma torção aos painéis da
        faixa, girando as normais em torno do eixo do vórtice ligado: é por
        onde entra a correção não linear do acoplamento viscoso.

        Com ``beta_deg`` não nulo o escoamento deixa de ser simétrico e as
        duas metades da aeronave passam a carregar diferente. É daí que saem
        a força lateral, a guinada e o rolamento — e, portanto, as derivadas
        látero-direcionais. A malha já contém as duas metades explicitamente,
        então nada aqui precisa mudar além do vetor do escoamento.

        Args:
            alpha_deg: Ângulo de ataque [graus].
            beta_deg: Ângulo de derrapagem [graus]. Positivo com o escoamento
                vindo da direita.
            deflections: Deflexões dos comandos, ``nome -> graus``. Comandos
                omitidos ficam neutros.
            rates: Velocidades angulares adimensionais ``(p̂, q̂, r̂)``, com
                :math:`\hat p = pb/2V`, :math:`\hat q = q\bar c/2V` e
                :math:`\hat r = rb/2V`. São elas que produzem o amortecimento
                em rolamento e as derivadas cruzadas de que os critérios
                espiral e de dutch-roll precisam.

        Returns:
            :class:`VLMSolution` com circulações, coeficientes e distribuição.
        """
        mesh = self.mesh
        alpha = math.radians(alpha_deg)
        beta = math.radians(beta_deg)
        freestream = np.array([
            math.cos(alpha) * math.cos(beta),
            math.sin(beta),
            math.sin(alpha) * math.cos(beta),
        ])
        self._update_slipstream(alpha_deg, beta_deg)

        # A esteira segue o escoamento **projetado no plano x-z**, sem a
        # componente de derrapagem. Não é simplificação: alinhar a esteira com
        # o escoamento derrapado faz os filamentos livres de um painel
        # passarem de raspão pelos pontos de controle dos painéis de trás,
        # e o resultado passa a depender do refino da malha em vez de
        # convergir. É a mesma escolha do AVL e do XFLR5 — a derrapagem entra
        # pela condição de contorno e pela força, não pela geometria da
        # esteira.
        wake = np.array([math.cos(alpha), 0.0, math.sin(alpha)])

        normals = self._deflected_normals(deflections)
        if strip_twist is not None and np.any(np.asarray(strip_twist) != 0.0):
            fast = self._twist_system(alpha_deg, beta_deg, rates, deflections, wake, normals, freestream)
            if fast is not None:
                gamma = fast.gamma(np.asarray(strip_twist, float)[mesh.strip])
                if gamma is not None:
                    return self._finish(gamma, wake, freestream, rates, alpha_deg, beta_deg)
            twist = np.asarray(strip_twist, float)[mesh.strip]
            axis = mesh.vortex_b - mesh.vortex_a
            axis = axis / np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
            moved = twist != 0.0
            normals = np.array(normals, dtype=float, copy=True)
            normals[moved] = _rotate_about_axis(normals[moved], axis[moved], twist[moved])
        self._wake_ext = None
        influence = self._influence_matrix(wake, normals)
        onset = self._onset_velocity(mesh.control, freestream, rates)
        if self.slip_control is not None:
            onset = onset + self.slip_control
        rhs = -np.sum(normals * onset, axis=1)

        try:
            gamma = np.linalg.solve(influence, rhs)
            if self._refine_slip_downwash(gamma, wake, alpha_deg, beta_deg):
                # Esteira da hélice refeita com o downwash do próprio VLM.
                onset = self._onset_velocity(mesh.control, freestream, rates)
                if self.slip_control is not None:
                    onset = onset + self.slip_control
                rhs = -np.sum(normals * onset, axis=1)
                gamma = np.linalg.solve(influence, rhs)
            for _ in range(max(0, int(self.relax_wake))):
                # Esteira alinhada: o primeiro trecho de cada filamento livre
                # segue o escoamento local no bordo de fuga (livre + induzido
                # pela solução anterior) até passar da última superfície; daí
                # em diante, o escoamento livre. Desce com o downwash e passa
                # onde de fato passa em relação à empenagem.
                self._wake_ext = self._aligned_wake(gamma, wake, freestream)
                influence = self._influence_matrix(wake, normals)
                gamma = np.linalg.solve(influence, rhs)
        except np.linalg.LinAlgError as error:
            raise VLMError(
                "A matriz de influência do VLM é singular. Isso quase sempre "
                "significa painéis coincidentes. Causas comuns: duas "
                "superfícies na mesma posição; uma deriva marcada como "
                "simétrica sobre a linha de centro, que geraria duas cópias "
                "sobrepostas; ou seções repetidas na mesma estação. Confira a "
                "planta e as posições das superfícies."
            ) from error
        return self._finish(gamma, wake, freestream, rates, alpha_deg, beta_deg)

    def _twist_system(self, alpha_deg, beta_deg, rates, deflections, wake, normals, freestream):
        """Sistema já fatorado para variar só a torção das faixas, ou ``None``.

        A correção não linear resolve o mesmo α e as mesmas deflexões dezenas
        de vezes. A partir da segunda torção vale a pena inverter a matriz sem
        torção e corrigir (:class:`_TwistSystem`). Esteira alinhada ou jato
        curvo mudam a matriz junto e ficam no caminho direto.
        """
        if self.relax_wake or any(getattr(p, "curved", False) for p in self.propellers or ()):
            return None
        key = (float(alpha_deg), float(beta_deg), tuple(rates),
               tuple(sorted((k, float(v)) for k, v in (deflections or {}).items())),
               id(self.mesh), id(self.slip_control), id(self.body), self.ground_height,
               np.asarray(self.cg, float).tobytes())
        seen = getattr(self, "_twist_cache", None)
        if seen is None or seen[0] != key:
            self._twist_cache = (key, None)
            return None
        if seen[1] is None:
            mesh = self.mesh
            self._wake_ext = None
            axis = mesh.vortex_b - mesh.vortex_a
            axis = axis / np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
            along = axis * np.sum(axis * normals, axis=1)[:, None]
            onset = self._onset_velocity(mesh.control, freestream, rates)
            if self.slip_control is not None:
                onset = onset + self.slip_control
            parts = [(self._influence_matrix(wake, n), -np.sum(n * onset, axis=1))
                     for n in (normals, np.cross(axis, normals))]
            if np.max(np.abs(along)) > 1e-9:
                parts.append((self._influence_matrix(wake, along), -np.sum(along * onset, axis=1)))
            try:
                system = _TwistSystem(parts)
            except np.linalg.LinAlgError:
                return None
            self._twist_cache = seen = (key, system)
        return seen[1]

    def _finish(self, gamma, wake, freestream, rates, alpha_deg: float, beta_deg: float) -> VLMSolution:
        """Forças e distribuição a partir da circulação."""
        mesh = self.mesh
        bound_onset = self._onset_velocity(
            0.5 * (mesh.vortex_a + mesh.vortex_b), freestream, rates
        )
        if self.slip_bound is None:
            return self._forces(gamma, bound_onset, alpha_deg, beta_deg)
        bound_onset = bound_onset + self.slip_bound
        solution = self._forces(gamma, bound_onset, alpha_deg, beta_deg)
        solution.strip_q_ratio = self.strip_q_ratio(bound_onset)
        # Com esteira de hélice o plano de Trefftz não vale (a esteira carrega
        # a quantidade de movimento da hélice): arrasto induzido pelo campo
        # próximo, Kutta–Joukowski com a velocidade induzida nos vórtices
        # ligados mais a da esteira. Sem hélice os dois métodos batem em ~1 %.
        cdi = self._near_field_cdi(gamma, wake, freestream, self.slip_bound)
        solution.cdi = cdi
        ar = self.reference_span ** 2 / self.reference_area if self.reference_area > 0 else 0.0
        solution.oswald = (solution.cl ** 2 / (math.pi * ar * cdi)
                           if cdi > 1e-12 and ar > 0 else float("nan"))
        self._add_propeller_normal_force(solution)
        return solution

    def _update_slipstream(self, alpha_deg: float, beta_deg: float) -> None:
        """Recalcula a esteira nos pontos quando o eixo dela curva com α/β."""
        props = self.propellers
        if not props or not any(getattr(p, "curved", False) for p in props):
            return
        key = (round(float(alpha_deg), 6), round(float(beta_deg), 6))
        cache = getattr(self, "_slip_cache", None)
        if cache is None or cache.get("_props") is not props:
            cache = {"_props": props}
            self._slip_cache = cache
        ek = ("eps",) + key
        if ek in cache:
            # Já refinado com o downwash do VLM neste α.
            for p in props:
                p.alpha_deg, p.beta_deg = key
            for p, prof in zip([p for p in props if getattr(p, "curved", False)], cache[ek][2]):
                p.eps_profile = prof
            self.slip_control, self.slip_bound = cache[ek][0], cache[ek][1]
            return
        if key not in cache:
            from aircraft.slipstream import slipstream_velocity

            for p in props:
                p.alpha_deg, p.beta_deg = key
                p.eps_profile = None
            mesh = self.mesh
            cache[key] = (slipstream_velocity(props, mesh.control),
                          slipstream_velocity(props, 0.5 * (mesh.vortex_a + mesh.vortex_b)))
            if len(cache) > 64:
                for k in [k for k in cache if k != "_props"][:16]:
                    cache.pop(k)
        for p in props:
            p.alpha_deg, p.beta_deg = key
            p.eps_profile = None
        self.slip_control, self.slip_bound = cache[key]

    def _refine_slip_downwash(self, gamma, wake, alpha_deg: float, beta_deg: float) -> bool:
        """Põe no eixo curvo da esteira o ângulo induzido pelo VLM (upwash à
        frente da asa, downwash atrás) e recalcula a esteira nos pontos."""
        props = [p for p in self.propellers if getattr(p, "curved", False)]
        if not props:
            return False
        key = ("eps", round(float(alpha_deg), 6), round(float(beta_deg), 6))
        cache = getattr(self, "_slip_cache", None)
        if cache is not None and key in cache:
            for p, prof in zip(props, cache[key][2]):
                p.eps_profile = prof
            self.slip_control, self.slip_bound = cache[key][0], cache[key][1]
            return True
        mesh = self.mesh
        # Só a asa induz (as ferraduras da empenagem fariam picos perto dela),
        # e o ângulo vale a partir do bordo de fuga da asa; à frente dele o
        # jato segue a estimativa de jato livre (o upwash junto ao vórtice
        # ligado é singular e o jato carrega a própria quantidade de movimento).
        w_idx = int(getattr(self, "wing_surface", 0))
        sel = np.asarray(mesh.surface_index) == w_idx
        if not np.any(sel):
            return False
        wa, wb = mesh.vortex_a[sel], mesh.vortex_b[sel]
        ta, tb = mesh.trail_a[sel], mesh.trail_b[sel]
        core = self.core_radius[sel] if np.ndim(self.core_radius) else self.core_radius
        x_te = float(np.max(np.maximum(ta[:, 0], tb[:, 0])))
        x_end = float(np.max(mesh.trail_a[:, 0])) + 2.0 * self.reference_chord
        profiles = []
        saved = self._wake_ext
        for p in props:
            xs = np.linspace(x_te, max(x_end, x_te + 0.1), 50)
            eps = np.zeros_like(xs)
            # Média de dois pontos afastados ±R/4 do eixo (a linha de centro
            # da asa tem os ramos internos das duas semiasas).
            for dy in (-0.25 * p.radius, 0.25 * p.radius):
                pts = np.column_stack([xs, np.full_like(xs, p.y + dy), np.full_like(xs, p.z)])
                vel = np.einsum("ijk,j->ik", _horseshoes(pts, wa, wb, wake, core, ta, tb, None), gamma[sel])
                eps += -0.5 * vel[:, 2]
            xs = np.concatenate([[p.x - 1.0, x_te - 1e-6], xs])
            eps = np.concatenate([[0.0, 0.0], eps])
            profiles.append((xs, eps))
        self._wake_ext = saved
        from aircraft.slipstream import slipstream_velocity

        for p, prof in zip(props, profiles):
            p.eps_profile = prof
            p.alpha_deg, p.beta_deg = float(alpha_deg), float(beta_deg)
        sc = slipstream_velocity(self.propellers, mesh.control)
        sb = slipstream_velocity(self.propellers, 0.5 * (mesh.vortex_a + mesh.vortex_b))
        self.slip_control, self.slip_bound = sc, sb
        if cache is not None:
            cache[key] = (sc, sb, profiles)
        return True

    def _add_propeller_normal_force(self, solution) -> None:
        if not self.propellers:
            return
        total = {"cl": 0.0, "cd": 0.0, "cm": 0.0, "cy": 0.0, "cn": 0.0}
        for p in self.propellers:
            if not getattr(p, "normal_force", False):
                continue
            p.alpha_deg, p.beta_deg = float(solution.alpha_deg), float(solution.beta_deg or 0.0)
            d = p.normal_force_coefficients(self.reference_area, self.reference_chord, self.reference_span,
                                            self.cg)
            for k in total:
                total[k] += d[k]
        if not any(total.values()):
            return
        solution.cl += total["cl"]
        solution.cm += total["cm"]
        solution.cy += total["cy"]
        solution.cn += total["cn"]
        solution.propeller_normal = total

    def _near_field_cdi(self, gamma: np.ndarray, wake: np.ndarray, freestream: np.ndarray,
                        extra: Optional[np.ndarray] = None) -> float:
        """Arrasto induzido pelo campo próximo (forças nos vórtices ligados)."""
        mesh = self.mesh
        key = tuple(np.round(np.asarray(wake, float), 12))
        cache = getattr(self, "_mid_cache", None)
        mid = 0.5 * (mesh.vortex_a + mesh.vortex_b)
        if self._wake_ext is not None:
            velocity = self._field_velocity(mid, wake)
        elif cache is not None and cache[0] == key:
            velocity = cache[1]
        else:
            velocity = self._field_velocity(mid, wake)
            self._mid_cache = (key, velocity)
        w = np.einsum("ijk,j->ik", velocity, gamma)
        if extra is not None:
            w = w + extra
        span = mesh.vortex_b - mesh.vortex_a
        force = gamma[:, None] * np.cross(w, span)
        u = np.asarray(freestream, float) / max(float(np.linalg.norm(freestream)), 1e-12)
        return float(np.sum(force @ u) / (0.5 * self.reference_area))

    # ------------------------------------------------------------------ #
    def set_slipstream(self, props) -> None:
        """Liga a esteira de hélice (lista de :class:`aircraft.slipstream.Propeller`).

        A velocidade da esteira não depende do ângulo de ataque (o eixo é a
        linha de tração): fica calculada nos pontos de controle e nos vórtices
        ligados, e entra somada ao escoamento incidente nos dois.
        """
        if not props:
            self.slip_control = self.slip_bound = None
            self.propellers = []
            return
        from aircraft.slipstream import slipstream_velocity

        mesh = self.mesh
        self.propellers = list(props)
        self.slip_control = slipstream_velocity(props, mesh.control)
        self.slip_bound = slipstream_velocity(props, 0.5 * (mesh.vortex_a + mesh.vortex_b))

    def strip_q_ratio(self, bound_onset: np.ndarray) -> np.ndarray:
        """Pressão dinâmica local / livre de cada faixa (média pela área dos painéis)."""
        mesh = self.mesh
        q = np.sum(np.broadcast_to(bound_onset, mesh.vortex_a.shape) ** 2, axis=1)
        num = np.zeros(mesh.n_strips)
        den = np.zeros(mesh.n_strips)
        np.add.at(num, mesh.strip, q * mesh.area)
        np.add.at(den, mesh.strip, mesh.area)
        return np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)

    # ------------------------------------------------------------------ #
    def twist_jacobian(
        self,
        alpha_deg: float,
        deflections: Optional[Mapping[str, float]] = None,
        strip_twist: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Matriz ``d cl_i / d θ_j`` (por radiano) da torção das faixas.

        O sistema é linear em Γ: ``A(θ) Γ = b(θ)``. Girar as normais da faixa
        *j* muda as linhas dos painéis dela; o resíduo muda de
        ``-(dn·V)``, com ``V`` a velocidade no ponto de controle. Toma-se ``V``
        pelo escoamento incidente (a velocidade induzida é uma perturbação), o
        que dá uma Jacobiana quase exata com uma fatoração LU e uma solução de
        lado direito múltiplo, em vez de um VLM inteiro por faixa.
        """
        mesh = self.mesh
        alpha = math.radians(alpha_deg)
        freestream = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
        wake = freestream.copy()
        normals = self._deflected_normals(deflections)
        axis = mesh.vortex_b - mesh.vortex_a
        axis = axis / np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
        if strip_twist is not None and np.any(np.asarray(strip_twist) != 0.0):
            twist = np.asarray(strip_twist, float)[mesh.strip]
            moved = twist != 0.0
            normals = np.array(normals, dtype=float, copy=True)
            normals[moved] = _rotate_about_axis(normals[moved], axis[moved], twist[moved])
        self._update_slipstream(alpha_deg, 0.0)
        fast = getattr(self, "_twist_cache", None)
        zero = (0.0, 0.0, 0.0)
        system = self._twist_system(alpha_deg, 0.0, zero, deflections, wake, self._deflected_normals(deflections),
                                    freestream) if fast is not None and fast[1] is not None else None
        influence = self._influence_matrix(wake, normals) if system is None else None
        onset = self._onset_velocity(mesh.control, freestream, (0.0, 0.0, 0.0))
        if self.slip_control is not None:
            onset = onset + self.slip_control
        d_normal = np.cross(axis, normals)
        d_rhs = -np.sum(d_normal * onset, axis=1)
        span_vector = mesh.vortex_b - mesh.vortex_a
        lift_direction = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
        bound = np.broadcast_to(freestream, span_vector.shape)
        if self.slip_bound is not None:
            bound = bound + self.slip_bound
        factor = np.cross(bound, span_vector) @ lift_direction
        if system is not None and np.bincount(mesh.strip, minlength=mesh.n_strips).min() > 0:
            angles = np.zeros(len(mesh.strip)) if strip_twist is None else np.asarray(strip_twist, float)[mesh.strip]
            jac = system.response(angles, np.asarray(mesh.strip), d_rhs, factor, mesh.n_strips)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(mesh.strip_area[:, None] > 0, jac / (0.5 * mesh.strip_area[:, None]), 0.0)
        if influence is None:
            influence = self._influence_matrix(wake, normals)
        n_panels, n_strips = len(mesh.strip), mesh.n_strips
        rhs = np.zeros((n_panels, n_strips))
        rhs[np.arange(n_panels), mesh.strip] = d_rhs
        d_gamma = np.linalg.solve(influence, rhs)
        jac = np.zeros((n_strips, n_strips))
        np.add.at(jac, mesh.strip, factor[:, None] * d_gamma)
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(mesh.strip_area[:, None] > 0, jac / (0.5 * mesh.strip_area[:, None]), 0.0)
        return jac

    # ------------------------------------------------------------------ #
    def _deflected_normals(
        self, deflections: Optional[Mapping[str, float]]
    ) -> np.ndarray:
        r"""Normais dos painéis, já com os comandos defletidos.

        A deflexão não move painel nenhum: gira a **normal** dos painéis atrás
        da dobradiça em torno do eixo dela, pela fórmula de Rodrigues

        .. math::
            \mathbf{n}' = \mathbf{n}\cos\delta
            + (\mathbf{a} \times \mathbf{n})\sin\delta
            + \mathbf{a}\,(\mathbf{a}\cdot\mathbf{n})(1 - \cos\delta)

        É o tratamento linearizado clássico, o mesmo do AVL. A vantagem prática
        é que a geometria da esteira não muda, então o método continua válido e
        a solução permanece uma resolução linear só.
        """
        mesh = self.mesh
        if not deflections or not mesh.control_names:
            return mesh.normal

        normals = np.array(mesh.normal, dtype=float, copy=True)
        for name, degrees in deflections.items():
            index = mesh.control_index(name)
            if index < 0:
                raise VLMError(
                    f"Comando '{name}' não existe nesta aeronave. "
                    f"Disponíveis: {', '.join(mesh.control_names) or '(nenhum)'}."
                )
            if abs(float(degrees)) < 1e-12:
                continue
            panels = mesh.control_masks[index]
            if not panels.any():
                continue
            # Comandos aplicados em sequência: um painel que obedece a dois —
            # o elevon em arfagem e em rolamento — recebe as duas rotações, e
            # é assim que a mistura de comandos se compõe.
            angle = (
                math.radians(float(degrees)) * mesh.control_signs[index][panels]
            )
            normals[panels] = _rotate_about_axis(
                normals[panels], mesh.control_hinges[index][panels], angle
            )
        return normals

    # ------------------------------------------------------------------ #
    def _onset_velocity(
        self,
        points: np.ndarray,
        freestream: np.ndarray,
        rates: Tuple[float, float, float],
    ) -> np.ndarray:
        r"""Velocidade incidente em cada ponto de controle.

        Sem rotação é simplesmente o escoamento não perturbado, igual em todo
        ponto. Com ela, cada ponto vê ainda :math:`\boldsymbol\omega \times
        (\mathbf{x} - \mathbf{x}_{cg})` — é essa variação ao longo da
        envergadura que amortece o rolamento e acopla guinada e rolamento.

        As taxas entram adimensionalizadas pela meia-envergadura e pela meia
        corda, na convenção usual :math:`\hat p = pb/2V`.
        """
        base = self._rotating_onset(points, freestream, rates)
        if self.body is not None:
            base = base + self._body_velocity(points, freestream)
        return base

    def _rotating_onset(self, points, freestream, rates) -> np.ndarray:
        p_hat, q_hat, r_hat = (float(v) for v in rates)
        if p_hat == 0.0 and q_hat == 0.0 and r_hat == 0.0:
            return np.broadcast_to(freestream, points.shape)

        span = max(self.reference_span, 1e-9)
        chord = max(self.reference_chord, 1e-9)
        omega = np.array([
            2.0 * p_hat / span,
            2.0 * q_hat / chord,
            2.0 * r_hat / span,
        ])
        # Sinal negativo: ``omega x r`` é a velocidade **do ponto do corpo**.
        # O que o painel enxerga é o ar em relação a ele, que é o oposto —
        # trocar isto inverte o amortecimento em rolamento, que passaria a
        # aparecer como divergência.
        arm = np.asarray(points, float) - self.cg
        return freestream - np.cross(np.broadcast_to(omega, arm.shape), arm)

    # ------------------------------------------------------------------ #
    def _influence_matrix(
        self,
        wake_direction: np.ndarray,
        normals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Velocidade normal induzida em cada ponto de controle por cada ferradura.

        O tensor de velocidades só depende da direção da esteira: fica em
        cache, e a iteração não linear (que muda só as normais) e a trimagem
        refazem apenas o produto com as normais.
        """
        mesh = self.mesh
        key = tuple(np.round(np.asarray(wake_direction, float), 12))
        cache = getattr(self, "_velocity_cache", None)
        if self._wake_ext is not None:
            velocity = self._field_velocity(mesh.control, wake_direction)
        elif cache is not None and cache[0] == key:
            velocity = cache[1]
        else:
            velocity = self._field_velocity(mesh.control, wake_direction)
            self._velocity_cache = (key, velocity)
        # (i, j, 3) · (i, 3) -> (i, j)
        normals = mesh.normal if normals is None else normals
        return np.einsum("ijk,ik->ij", velocity, normals)

    def _image_velocity(
        self, points: np.ndarray, wake_direction: np.ndarray
    ) -> np.ndarray:
        """Velocidade induzida pelo sistema-imagem sob o plano de solo.

        A imagem tem as extremidades espelhadas em ``z`` e a esteira igualmente
        espelhada. O sinal negativo com que ela entra na matriz completa a
        regra de reflexão: espelhar a geometria inverte a componente normal da
        vorticidade, e inverter a circulação inverte as três — sobrando
        tangenciais invertidas e normal preservada, que é a condição de parede.
        """
        mesh = self.mesh
        z = self.ground_z
        ext = None
        if self._wake_ext is not None:
            ext = (_mirror(self._wake_ext[0], z), _mirror(self._wake_ext[1], z))
        return _horseshoes(
            points,
            _mirror(mesh.vortex_a, z),
            _mirror(mesh.vortex_b, z),
            np.array([wake_direction[0], wake_direction[1], -wake_direction[2]]),
            self.core_radius,
            _mirror(mesh.trail_a, z),
            _mirror(mesh.trail_b, z),
            ext,
        )

    def _field_velocity(self, points: np.ndarray, wake_direction: np.ndarray) -> np.ndarray:
        """Tensor ``(m, n, 3)`` das ferraduras (com a imagem do solo e a
        esteira alinhada, quando houver)."""
        mesh = self.mesh
        velocity = _horseshoes(points, mesh.vortex_a, mesh.vortex_b, wake_direction,
                               self.core_radius, mesh.trail_a, mesh.trail_b, self._wake_ext)
        if self.ground_z is not None:
            velocity = velocity - self._image_velocity(points, wake_direction)
        return velocity

    def _aligned_wake(self, gamma: np.ndarray, wake: np.ndarray,
                      freestream: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extremidades do trecho alinhado da esteira, a partir de ``gamma``."""
        mesh = self.mesh
        saved = self._wake_ext
        self._wake_ext = None
        pts = np.vstack([mesh.trail_a, mesh.trail_b])
        vel = np.einsum("ijk,j->ik", self._field_velocity(pts, wake), gamma)
        self._wake_ext = saved
        local = np.asarray(freestream, float)[None, :] + vel
        if self.propellers:
            from aircraft.slipstream import slipstream_velocity

            local = local + slipstream_velocity(self.propellers, pts)
        local = local / np.maximum(np.linalg.norm(local, axis=1), 1e-12)[:, None]
        # O trecho vai até ~uma corda depois da última superfície.
        x_end = float(np.max(pts[:, 0])) + max(self.reference_chord, 1e-3)
        length = np.maximum(x_end - pts[:, 0], 0.25 * self.reference_chord)
        ends = pts + local * (length / np.maximum(local[:, 0], 0.2))[:, None]
        n = len(mesh.trail_a)
        return ends[:n], ends[n:]

    # ------------------------------------------------------------------ #
    def set_body(self, stations: np.ndarray, radii: np.ndarray, z_axis: float = 0.0) -> None:
        r"""Liga a fuselagem como linha de dipolos de escoamento cruzado.

        Corpo esbelto: cada fatia de raio :math:`R(x)` num escoamento cruzado
        :math:`V_\perp` é um dipolo 2D de intensidade :math:`2\pi R^2 V_\perp`.
        A linha de dipolos 3D com essa densidade reproduz o cilindro perto do
        corpo e decai longe dele: dá o *upwash* que a fuselagem joga na raiz
        da asa (com α) e o *sidewash* na deriva (com β). O próprio corpo não
        sustenta (corpo fechado); o momento dele continua pela fórmula de Munk.
        """
        x = np.asarray(stations, float)
        r = np.asarray(radii, float)
        self.body = (x, r, float(z_axis)) if x.size >= 2 else None
        self._velocity_cache = None
        self._mid_cache = None

    def _body_velocity(self, points: np.ndarray, freestream: np.ndarray) -> np.ndarray:
        """Perturbação da fuselagem nos pontos (linear em V_z e V_y)."""
        x, r, z0 = self.body
        dx = np.gradient(x)
        pts = np.asarray(points, float)
        out = np.zeros(pts.shape)
        r_at = np.interp(pts[:, 0], x, r, left=0.0, right=0.0)
        origin = np.stack([x, np.zeros_like(x), np.full_like(x, z0)], 1)[None]
        for axis in (2, 1):
            comp = float(freestream[axis])
            if abs(comp) < 1e-14:
                continue
            d = np.zeros(3)
            d[axis] = 1.0
            mu = 2.0 * math.pi * r ** 2 * comp * dx
            rel = pts[:, None, :] - origin
            rho2 = rel[..., 1] ** 2 + rel[..., 2] ** 2
            # Dentro do corpo vale o valor da parede: a malha da asa ali
            # representa o carry-over, não um ponto do escoamento.
            floor = np.maximum(r_at, 1e-6)[:, None] ** 2
            scale = np.where(rho2 < floor, np.sqrt(floor / np.maximum(rho2, 1e-30)), 1.0)
            rel[..., 1] *= scale
            rel[..., 2] *= scale
            dist = np.maximum(np.linalg.norm(rel, axis=2), 1e-6)
            dot = rel[..., axis] / dist
            vel = (d - 3.0 * dot[..., None] * rel / dist[..., None]) / dist[..., None] ** 3
            add = np.einsum("mkj,k->mj", vel, mu) / (4.0 * math.pi)
            # Dentro do corpo (carry-over) a perturbação é a da parede vezes
            # BODY_CARRYOVER_FACTOR. Com 1 (valor da parede, 2 V⊥) o VLM dava
            # +8 % de CLα no avião de exemplo; com 0 (carry-over só com o
            # escoamento livre, upwash da parede só fora do corpo) dá +2 %,
            # entre a junção costurada dos painéis (−4 %) e a teoria de corpo
            # esbelto (+5 %, K_W(B)+K_B(W) ≈ (1+d/b)², Pitts–Nielsen–Kaattari).
            inner = (rho2.min(axis=1) < floor[:, 0]) if rho2.ndim == 2 else np.zeros(len(pts), bool)
            add[inner] *= BODY_CARRYOVER_FACTOR
            out += add
        return out

    # ------------------------------------------------------------------ #
    def _forces(
        self,
        gamma: np.ndarray,
        freestream: np.ndarray,
        alpha_deg: float,
        beta_deg: float = 0.0,
    ) -> VLMSolution:
        """Integra forças e momentos a partir da circulação.

        ``freestream`` pode ser um único vetor ou um por painel, quando há
        rotação.
        """
        mesh = self.mesh
        alpha = math.radians(alpha_deg)

        span_vector = mesh.vortex_b - mesh.vortex_a
        # Kutta-Joukowski com a velocidade incidente — não perturbada, mas
        # incluindo a rotação. Sem o termo de rotação a asa que avança numa
        # guinada não veria pressão dinâmica maior que a que recua, e ``Cl_r``
        # sairia exatamente zero numa asa sem torção.
        force = gamma[:, None] * np.cross(
            np.broadcast_to(freestream, span_vector.shape), span_vector
        )

        lift_direction = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
        lift = float(np.sum(force @ lift_direction))

        midpoint = 0.5 * (mesh.vortex_a + mesh.vortex_b)
        arm = midpoint - self.cg
        moment = np.cross(arm, force).sum(axis=0)
        pitching = float(moment[1])

        cl = lift / (0.5 * self.reference_area)
        cm = pitching / (0.5 * self.reference_area * self.reference_chord)

        # Força lateral e momentos em torno de x e z: nulos por simetria sem
        # derrapagem, e a matéria-prima das derivadas látero-direcionais com
        # ela.
        side = float(np.sum(force[:, 1]))
        cy = side / (0.5 * self.reference_area)
        span_ref = max(self.reference_span, 1e-9)
        croll = float(moment[0]) / (0.5 * self.reference_area * span_ref)
        cn = float(moment[2]) / (0.5 * self.reference_area * span_ref)

        # --- por faixa -------------------------------------------------- #
        n_strips = mesh.n_strips
        strip_gamma = np.zeros(n_strips)
        strip_lift = np.zeros(n_strips)
        np.add.at(strip_gamma, mesh.strip, gamma)
        np.add.at(strip_lift, mesh.strip, force @ lift_direction)

        with np.errstate(divide="ignore", invalid="ignore"):
            strip_cl = np.where(
                mesh.strip_area > 0,
                strip_lift / (0.5 * mesh.strip_area),
                0.0,
            )

        cdi, downwash = self._trefftz_drag(strip_gamma, alpha)
        with np.errstate(divide="ignore", invalid="ignore"):
            induced_angle = np.degrees(np.arctan2(-downwash, 1.0))

        aspect_ratio = (
            self.reference_span**2 / self.reference_area
            if self.reference_area > 0 else 0.0
        )
        oswald = (
            cl**2 / (math.pi * aspect_ratio * cdi)
            if cdi > 1e-12 and aspect_ratio > 0 else float("nan")
        )

        return VLMSolution(
            alpha_deg=float(alpha_deg),
            gamma=gamma,
            cl=float(cl),
            cdi=float(cdi),
            cm=float(cm),
            strip_gamma=strip_gamma,
            strip_cl=strip_cl,
            strip_lift=strip_lift,
            strip_alpha_induced=induced_angle,
            oswald=float(oswald),
            ground_height=self.ground_height,
            beta_deg=float(beta_deg),
            panel_force=force,
            cy=float(cy),
            cn=float(cn),
            croll=float(croll),
        )

    # ------------------------------------------------------------------ #
    def _trefftz_drag(self, strip_gamma: np.ndarray, alpha: float = 0.0) -> Tuple[float, np.ndarray]:
        r"""Arrasto induzido no plano de Trefftz.

        .. math:: D_i = -\frac{\rho}{2}\sum_s \Gamma_s\,(\mathbf{v}_s\cdot\mathbf{n}_s)\,\ell_s

        Cada faixa deixa na esteira dois vórtices livres, nas suas bordas, com
        a circulação total dela (é a mesma ferradura do VLM vista de longe).
        A velocidade normal é medida no centro de cada faixa, no plano
        perpendicular à esteira, somando os vórtices de todas as superfícies
        (e da imagem, com solo).

        É a forma clássica (Katz & Plotkin; a do XFLR5), coerente com a malha
        de ferraduras. A versão anterior, com folha de esteira linear por
        trechos que ia a zero meia faixa além da última, subestimava o
        arrasto induzido em malhas usuais: fator de Oswald de 1,08 numa asa
        retangular AR 6 com 16 faixas (impossível, o máximo é 1) contra 0,99
        agora, convergindo para ~0,94 com a malha.

        Os vórtices têm núcleo do mesmo raio dos filamentos 3D: a esteira do
        profundor passa junto da da asa, e um vórtice pontual a milímetros do
        centro de uma faixa criaria arrasto espúrio.

        Returns:
            Tupla ``(CDi, velocidade normal induzida por faixa)``.
        """
        mesh = self.mesh
        if mesh.n_strips == 0:
            return 0.0, np.empty(0)

        a3, b3 = self._strip_edges()
        project = lambda p: _trefftz_project(p, alpha)  # noqa: E731
        a, b = project(a3), project(b3)
        centers = 0.5 * (a + b)
        edge = b - a
        arcs = np.linalg.norm(edge, axis=1)
        safe = np.maximum(arcs, 1e-12)
        # Normal da folha coerente com o sentido do vórtice ligado: ``t × n``
        # aponta para jusante (filamento em +y e normal +z na asa).
        normals = np.column_stack([-edge[:, 1], edge[:, 0]]) / safe[:, None]

        # Núcleo pequeno (o dos filamentos 3D), exceto quando um vórtice de
        # outra superfície cai *dentro* da faixa-alvo (a menos de meia largura
        # do centro, nas duas direções): aí o núcleo vira meia largura. Isso
        # acontece com um *endplate* que cruza o plano da asa, em que o vórtice
        # de ponta da asa fica no meio de uma faixa do endplate; fisicamente a
        # circulação da asa continua no endplate, e o vórtice pontual ali é só
        # artefato da discretização. Vórtices nas bordas (junções) não mudam.
        t_hat = edge / safe[:, None]
        half = 0.5 * arcs
        # Núcleo-base bem menor que o das faixas mais estreitas: o vórtice da
        # própria borda fica a meia largura, e um núcleo comparável a isso
        # subestimaria a velocidade justamente na ponta (asa retangular AR 6
        # com 16 faixas: Oswald 1,009 com núcleo de 1% da corda, 0,986 sem).
        base_core2 = min(float(np.min(self.core_radius)), 0.02 * float(np.min(arcs[arcs > 0])) if np.any(arcs > 0) else 0.0) ** 2
        sources = [(a, -strip_gamma), (b, strip_gamma)]
        if self.ground_z is not None:
            # Imagem: extremidades espelhadas e circulação invertida.
            sources.append((project(_mirror(a3, self.ground_z)), strip_gamma))
            sources.append((project(_mirror(b3, self.ground_z)), -strip_gamma))

        velocity = np.zeros((mesh.n_strips, 2))
        for points, strength in sources:
            d = centers[:, None, :] - points[None, :, :]          # (alvo, vórtice, 2)
            xi = np.abs(np.einsum("tvk,tk->tv", d, t_hat))
            eta = np.abs(np.einsum("tvk,tk->tv", d, normals))
            inside = (xi < 0.999 * half[:, None]) & (eta < half[:, None])
            r2 = np.sum(d * d, axis=-1) + np.where(inside, half[:, None] ** 2, base_core2)
            factor = strength[None, :] / (2.0 * math.pi * r2)
            velocity[:, 0] += np.sum(-d[..., 1] * factor, axis=1)
            velocity[:, 1] += np.sum(d[..., 0] * factor, axis=1)

        normal_velocity = np.sum(velocity * normals, axis=1)
        drag = -0.5 * float(np.sum(strip_gamma * normal_velocity * arcs))
        cdi = drag / (0.5 * self.reference_area)
        return float(cdi), normal_velocity

    def _strip_edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Pontos de onde a esteira de cada faixa sai: o bordo de fuga, nas
        estações interna e externa (todos os painéis da faixa saem dali)."""
        mesh = self.mesh
        last = np.full(mesh.n_strips, -1)
        for k, s in enumerate(mesh.strip):
            last[s] = k
        if getattr(mesh, "trail_a", None) is not None and len(mesh.trail_a):
            return mesh.trail_a[last], mesh.trail_b[last]
        return mesh.vortex_a[last], mesh.vortex_b[last]

    # ------------------------------------------------------------------ #
    def _strip_geometry(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Centro, normal e comprimento de arco de cada faixa no plano ``y-z``."""
        mesh = self.mesh
        midpoint = 0.5 * (mesh.vortex_a + mesh.vortex_b)

        counts = np.zeros(mesh.n_strips)
        y = np.zeros(mesh.n_strips)
        z = np.zeros(mesh.n_strips)
        np.add.at(counts, mesh.strip, 1.0)
        np.add.at(y, mesh.strip, midpoint[:, 1])
        np.add.at(z, mesh.strip, midpoint[:, 2])
        counts = np.maximum(counts, 1.0)
        centers = np.column_stack([y / counts, z / counts])

        side = mesh.strip_side if mesh.strip_side.size else np.ones(mesh.n_strips)
        dihedral = np.radians(mesh.strip_dihedral) * np.where(side < 0, -1.0, 1.0)
        normals = np.column_stack([-np.sin(dihedral), np.cos(dihedral)])
        arcs = mesh.strip_width / np.maximum(np.cos(dihedral), 1e-6)

        # Superfície vertical: a folha de esteira é vertical, logo a normal é
        # horizontal. Usar a normal das superfícies horizontais aqui mediria a
        # velocidade na direção errada e o *endplate* apareceria como se não
        # gerasse arrasto induzido nenhum.
        vertical = (
            mesh.strip_vertical if mesh.strip_vertical.size
            else np.zeros(mesh.n_strips, dtype=bool)
        )
        if np.any(vertical):
            # A normal usada aqui não é a normal aerodinâmica do painel: é a da
            # folha de esteira, e precisa ser coerente com o **sentido** do
            # vórtice ligado. Para a asa, filamento em ``+y`` e normal ``+z``
            # satisfazem ``t × n = x̂`` (jusante). Nas superfícies verticais o
            # filamento corre em ``+z`` nas duas metades, então a normal da
            # folha é ``+y`` nas duas — inclusive na espelhada. Espelhá-la
            # junto com a geometria inverteria o sinal de uma das metades, e as
            # contribuições dos dois *endplates* se subtrairiam em vez de somar.
            count = int(vertical.sum())
            normals[vertical] = np.column_stack(
                [np.ones(count), np.zeros(count)]
            )
            arcs[vertical] = mesh.strip_width[vertical]

        return centers, normals, arcs

    # ------------------------------------------------------------------ #
    def _wake_sheet(
        self, centers: np.ndarray, strip_gamma: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Monta a folha de esteira: nós e intensidade de cada trecho.

        Cada superfície contribui com uma linha própria, ordenada ao longo da
        envergadura e terminada em circulação nula nas duas pontas. Superfícies
        distintas não são costuradas entre si: a esteira da asa e a do
        profundor são folhas separadas, e é assim que o arrasto induzido de uma
        aparece na outra.
        """
        mesh = self.mesh
        nodes: List[np.ndarray] = []
        strengths: List[float] = []

        # Uma superfície horizontal simétrica forma **uma** linha contínua
        # atravessando a raiz; um par de superfícies verticais (endplates nas
        # pontas) forma duas linhas separadas. Agrupar tudo por superfície
        # costuraria os dois endplates numa folha só, saltando de uma ponta à
        # outra da asa.
        groups = sorted(
            {
                (
                    int(surface),
                    float(mesh.strip_side[i]) if mesh.strip_vertical.size
                    and mesh.strip_vertical[i] else 0.0,
                )
                for i, surface in enumerate(mesh.strip_surface)
            }
        )

        for surface_index, group_side in groups:
            indices = [
                i for i, s in enumerate(mesh.strip_surface)
                if s == surface_index
                and (
                    group_side == 0.0
                    or float(mesh.strip_side[i]) == group_side
                )
            ]
            if not indices:
                continue
            # Ordena pela coordenada dominante: ``y`` nas superfícies
            # horizontais, ``z`` na deriva.
            spread_y = float(np.ptp(centers[indices, 0]))
            spread_z = float(np.ptp(centers[indices, 1]))
            column = 1 if spread_z > spread_y else 0
            indices.sort(key=lambda i: centers[i, column])

            points = centers[indices]
            gammas = strip_gamma[indices]

            # Extremidades: prolonga meia largura além do centro da faixa
            # externa, onde a circulação é nula.
            first = points[0] - 0.5 * (points[1] - points[0]) if len(points) > 1 else points[0]
            last = points[-1] + 0.5 * (points[-1] - points[-2]) if len(points) > 1 else points[-1]

            line = np.vstack([first, points, last])
            values = np.concatenate([[0.0], gammas, [0.0]])

            for a, b, ga, gb in zip(line[:-1], line[1:], values[:-1], values[1:]):
                length = float(np.linalg.norm(b - a))
                if length < 1e-12:
                    continue
                nodes.append(a)
                strengths.append(-(gb - ga) / length)
            nodes.append(line[-1])
            # Marca o fim da linha desta superfície com um trecho nulo, para
            # que o laço externo não costure a última folha com a primeira da
            # superfície seguinte.
            strengths.append(0.0)

        return np.asarray(nodes, float), np.asarray(strengths, float)


class _TwistSystem:
    r"""VLM com a torção das faixas como única variável.

    Girar a normal do painel *i* de :math:`\theta_i` (Rodrigues) dá a linha
    :math:`\cos\theta\,A_0 + \sin\theta\,B + (1-\cos\theta)\,C`, com ``B``
    pela normal girada de 90° e ``C`` pela componente no eixo (quase sempre
    zero). Com :math:`A_0^{-1}` pronta, o sistema torcido é resolvido por GMRES
    pré-condicionado: cada passo custa dois produtos matriz-vetor, em vez de
    uma fatoração inteira. A tolerância é 1e-8; sem convergir, devolve
    ``None`` e o chamador resolve direto.
    """

    TOLERANCE = 1e-8
    MAX_STEPS = 40

    def __init__(self, parts) -> None:
        self.parts = parts
        self.inverse = np.linalg.inv(parts[0][0])
        self.last: Optional[np.ndarray] = None

    def _weights(self, twist: np.ndarray):
        c, s = np.cos(twist), np.sin(twist)
        return (c, s, 1.0 - c)[: len(self.parts)]

    def gamma(self, twist: np.ndarray) -> Optional[np.ndarray]:
        w = self._weights(twist)
        # Dividido por cos θ, a parte principal é a própria A0.
        w = [k / w[0] for k in w]
        rhs = self.parts[0][1] + sum(k * b for k, (_a, b) in zip(w[1:], self.parts[1:]))

        def apply(x):
            extra = sum(k * (a @ x) for k, (a, _b) in zip(w[1:], self.parts[1:]))
            return x + self.inverse @ extra

        target = self.inverse @ rhs
        size = float(np.linalg.norm(target)) or 1.0
        x = target if self.last is None else self.last
        r = target - apply(x)
        beta = float(np.linalg.norm(r))
        if beta > self.TOLERANCE * size:
            basis, hess = [r / beta], np.zeros((self.MAX_STEPS + 1, self.MAX_STEPS))
            for k in range(self.MAX_STEPS):
                v = apply(basis[k])
                for _ in range(2):                  # Gram-Schmidt repetido, estável
                    for j, q in enumerate(basis):
                        h = float(q @ v)
                        hess[j, k] += h
                        v = v - h * q
                hess[k + 1, k] = np.linalg.norm(v)
                e = np.zeros(k + 2)
                e[0] = beta
                y, *_ = np.linalg.lstsq(hess[:k + 2, :k + 1], e, rcond=None)
                if np.linalg.norm(hess[:k + 2, :k + 1] @ y - e) <= self.TOLERANCE * size:
                    break
                if hess[k + 1, k] < 1e-14:
                    return None
                basis.append(v / hess[k + 1, k])
            else:
                return None
            x = x + sum(c * q for c, q in zip(y, basis))
        if not np.all(np.isfinite(x)):
            return None
        self.last = x
        return x

    def response(self, twist: np.ndarray, strip: np.ndarray, d_rhs: np.ndarray, factor: np.ndarray,
                 n_strips: int) -> np.ndarray:
        """``Σ_faixa factor·dΓ/dθ_j``, corrigido na torção até 1ª ordem.

        Sem formar ``dΓ`` por faixa: ``F·A(θ)⁻¹`` sai de produtos com a
        inversa pronta.
        """
        w = self._weights(twist)
        c = w[0]
        order = np.argsort(strip, kind="stable")
        starts = np.searchsorted(strip[order], np.arange(n_strips))
        left = np.add.reduceat(factor[order][:, None] * self.inverse[order], starts, axis=0)
        step = np.zeros_like(left)
        for k, (a, _b) in zip(w[1:], self.parts[1:]):
            step -= (left * (k / c)) @ a
        total = left + step @ self.inverse
        weighted = total * (d_rhs / c)
        return np.add.reduceat(weighted[:, order], starts, axis=1)


def _rotate_about_axis(
    vectors: np.ndarray, axes: np.ndarray, angles: np.ndarray
) -> np.ndarray:
    """Rotação de Rodrigues, vetor a vetor, com eixo e ângulo próprios."""
    cosine = np.cos(angles)[:, None]
    sine = np.sin(angles)[:, None]
    dot = np.sum(axes * vectors, axis=1)[:, None]
    return (
        vectors * cosine
        + np.cross(axes, vectors) * sine
        + axes * dot * (1.0 - cosine)
    )


def _mirror(points: np.ndarray, ground_z: float) -> np.ndarray:
    """Espelha pontos ``(n, 3)`` no plano ``z = ground_z``."""
    mirrored = np.array(points, dtype=float, copy=True)
    mirrored[:, 2] = 2.0 * ground_z - mirrored[:, 2]
    return mirrored


def _trefftz_project(points: np.ndarray, alpha: float) -> np.ndarray:
    """Coordenadas ``(y, ζ)`` no plano perpendicular à esteira (inclinada de α)."""
    p = np.asarray(points, float)
    return np.column_stack([p[:, 1], -p[:, 0] * math.sin(alpha) + p[:, 2] * math.cos(alpha)])


def _mirror_2d(point: np.ndarray, ground_z: float) -> np.ndarray:
    """Espelha um ponto ``(y, z)`` do plano de Trefftz."""
    return np.array([point[0], 2.0 * ground_z - point[1]], dtype=float)


def _sheet_velocity(
    points: np.ndarray, start: np.ndarray, end: np.ndarray, strength: float
) -> np.ndarray:
    r"""Velocidade induzida por uma folha de vórtices 2D de intensidade constante.

    No referencial local do trecho, com :math:`\xi` ao longo dele e
    :math:`\eta` normal:

    .. math::

        u_\xi = -\frac{\gamma}{2\pi}\left[
            \arctan\frac{\xi}{\eta} - \arctan\frac{\xi - L}{\eta}\right],
        \qquad
        u_\eta = \frac{\gamma}{4\pi}\,
            \ln\frac{\xi^{2} + \eta^{2}}{(\xi - L)^{2} + \eta^{2}}

    Sobre a própria folha (:math:`\eta = 0`) a componente tangencial é
    descontínua e o valor principal é nulo; a normal é finita e se anula no
    centro do trecho, que é o que elimina a singularidade de autoindução.

    Args:
        points: Pontos de avaliação ``(n, 2)`` no plano ``y-z``.
        start: Início do trecho ``(2,)``.
        end: Fim do trecho ``(2,)``.
        strength: Vorticidade por unidade de comprimento.

    Returns:
        Velocidades ``(n, 2)`` no plano ``y-z``.
    """
    segment = np.asarray(end, float) - np.asarray(start, float)
    length = float(np.linalg.norm(segment))
    if length < 1e-12 or abs(strength) < 1e-300:
        return np.zeros((np.asarray(points).shape[0], 2))

    tangent = segment / length
    normal = np.array([-tangent[1], tangent[0]])

    relative = np.asarray(points, float) - np.asarray(start, float)
    xi = relative @ tangent
    eta = relative @ normal

    on_sheet = np.abs(eta) < 1e-10

    # Ângulo subtendido pelo trecho, visto do ponto de avaliação. Escrever
    # isto como a diferença de dois ``arctan2`` parece equivalente, mas não é:
    # quando o ponto está do lado negativo da normal (``eta < 0``) e o trecho
    # o "cruza" (``xi`` e ``xi - L`` de sinais opostos), os dois arcos caem em
    # lados opostos do corte de ramo em :math:`\pm\pi` e a diferença sai
    # com um :math:`2\pi` sobrando — um trecho distante e inofensivo passa a
    # induzir uma velocidade enorme. É a forma robusta, com o ângulo entre os
    # dois vetores, que mantém o resultado em :math:`(-\pi, \pi)`.
    cross = eta * length
    dot = xi * (xi - length) + eta**2
    subtended = np.arctan2(cross, dot)

    tangential = -(strength / (2.0 * math.pi)) * subtended
    tangential = np.where(on_sheet, 0.0, tangential)

    numerator = xi**2 + eta**2
    denominator = (xi - length) ** 2 + eta**2
    ratio = np.where(
        (numerator > 1e-20) & (denominator > 1e-20),
        numerator / np.maximum(denominator, 1e-20),
        1.0,
    )
    perpendicular = (strength / (4.0 * math.pi)) * np.log(np.maximum(ratio, 1e-300))

    return tangential[:, None] * tangent[None, :] + perpendicular[:, None] * normal[None, :]


# --------------------------------------------------------------------------- #
# Biot-Savart
# --------------------------------------------------------------------------- #


def horseshoe_velocity(
    points: np.ndarray,
    vortex_a: np.ndarray,
    vortex_b: np.ndarray,
    wake_direction: np.ndarray,
    core_radius: float = 0.0,
    trail_a: Optional[np.ndarray] = None,
    trail_b: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Velocidade induzida por ferraduras de circulação unitária.

    Sem ``trail_a``/``trail_b``: ferradura clássica, com os ramos livres
    saindo de ``a`` e ``b`` direto na direção da esteira. Com eles, os ramos
    correm **sobre a superfície** até o bordo de fuga (``a → t_a`` e
    ``b → t_b``) e só então seguem a esteira. É o modelo do XFLR5: com os
    ramos saindo inclinados de α já a 1/4 do painel, eles se afastam dos
    pontos de controle dos painéis de trás conforme α cresce, e a inclinação
    da curva de sustentação aumentava ~3 % entre 2° e 8° numa asa plana,
    o que não existe na teoria linear.

    Args:
        points: Pontos de avaliação, ``(m, 3)``.
        vortex_a: Extremidades internas, ``(n, 3)``.
        vortex_b: Extremidades externas, ``(n, 3)``.
        wake_direction: Direção unitária da esteira, ``(3,)``.
        core_radius: Raio do núcleo dos filamentos. Zero recupera o vórtice
            ideal.
        trail_a, trail_b: Pontos do bordo de fuga nas mesmas estações.

    Returns:
        Array ``(m, n, 3)`` com a velocidade induzida por unidade de
        circulação.
    """
    if np.asarray(points).shape[0] * np.asarray(vortex_a).shape[0] >= NUMBA_MIN_PAIRS:
        from aircraft.vlm_kernels import horseshoe_velocity_fast

        fast = horseshoe_velocity_fast(points, vortex_a, vortex_b, wake_direction,
                                       core_radius, trail_a, trail_b)
        if fast is not None:
            return fast
    return _horseshoe_velocity_numpy(points, vortex_a, vortex_b, wake_direction,
                                     core_radius, trail_a, trail_b)


def _horseshoes(points, vortex_a, vortex_b, wake_direction, core_radius, trail_a, trail_b,
                ext=None) -> np.ndarray:
    """Ferraduras com, opcionalmente, um trecho alinhado da esteira.

    ``ext = (e_a, e_b)``: os filamentos livres vão do bordo de fuga até
    ``e_a``/``e_b`` (trecho reto na direção local) e só então seguem
    ``wake_direction`` ao infinito: ∞ → e_a → t_a → a → b → t_b → e_b → ∞.
    """
    base = horseshoe_velocity(points, vortex_a, vortex_b, wake_direction,
                              core_radius=core_radius, trail_a=trail_a, trail_b=trail_b)
    if ext is None:
        return base
    p = np.asarray(points, float)[:, None, :]
    u = np.asarray(wake_direction, float)
    u = u / np.linalg.norm(u)
    core = np.maximum(np.asarray(core_radius, float), 0.0)
    ta = np.asarray(trail_a, float)[None]
    tb = np.asarray(trail_b, float)[None]
    ea = np.asarray(ext[0], float)[None]
    eb = np.asarray(ext[1], float)[None]
    corr = (
        - _semi_infinite(p, ta, u, incoming=True, core=core)
        - _semi_infinite(p, tb, u, incoming=False, core=core)
        + _semi_infinite(p, ea, u, incoming=True, core=core)
        + _finite_segment(p, ea, ta, core=core)
        + _finite_segment(p, tb, eb, core=core)
        + _semi_infinite(p, eb, u, incoming=False, core=core)
    ) / (4.0 * math.pi)
    return base + corr


def _horseshoe_velocity_numpy(points, vortex_a, vortex_b, wake_direction, core_radius=0.0,
                              trail_a=None, trail_b=None) -> np.ndarray:
    """Implementação em numpy de :func:`horseshoe_velocity` (referência)."""
    p = np.asarray(points, float)[:, None, :]
    a = np.asarray(vortex_a, float)[None, :, :]
    b = np.asarray(vortex_b, float)[None, :, :]
    u = np.asarray(wake_direction, float)
    u = u / np.linalg.norm(u)

    # Núcleo por ferradura (array ``(1, n)``) ou único.
    core = np.maximum(np.asarray(core_radius, float), 0.0)
    if core.ndim == 1:
        core = core[None, :]
    if trail_a is None or trail_b is None:
        return (
            _semi_infinite(p, a, u, incoming=True, core=core)
            + _finite_segment(p, a, b, core=core)
            + _semi_infinite(p, b, u, incoming=False, core=core)
        ) / (4.0 * math.pi)
    ta = np.asarray(trail_a, float)[None, :, :]
    tb = np.asarray(trail_b, float)[None, :, :]
    return (
        _semi_infinite(p, ta, u, incoming=True, core=core)
        + _finite_segment(p, ta, a, core=core)
        + _finite_segment(p, a, b, core=core)
        + _finite_segment(p, b, tb, core=core)
        + _semi_infinite(p, tb, u, incoming=False, core=core)
    ) / (4.0 * math.pi)


def _finite_segment(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, core: float = 0.0
) -> np.ndarray:
    """Velocidade de um filamento reto de ``a`` a ``b``, circulação unitária.

    O núcleo entra somado ao denominador, o que limita a velocidade induzida
    perto do filamento sem alterar o campo longe dele.
    """
    r1 = p - a
    r2 = p - b
    r0 = b - a

    cross = np.cross(r1, r2)
    length = np.linalg.norm(r0, axis=-1)
    denominator = np.sum(cross * cross, axis=-1) + (core * length) ** 2

    norm1 = np.linalg.norm(r1, axis=-1)
    norm2 = np.linalg.norm(r2, axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        bracket = (
            np.sum(r0 * r1, axis=-1) / norm1 - np.sum(r0 * r2, axis=-1) / norm2
        )
        factor = np.where(denominator > CORE_RADIUS, bracket / denominator, 0.0)

    result = cross * factor[..., None]
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def _semi_infinite(
    p: np.ndarray, origin: np.ndarray, u: np.ndarray, incoming: bool,
    core: float = 0.0,
) -> np.ndarray:
    """Velocidade de um filamento semi-infinito alinhado com ``u``.

    Os dois ramos livres da ferradura são o **mesmo** filamento geométrico,
    percorrido em sentidos opostos: a linha de vórtice vem do infinito até
    ``a``, atravessa o vórtice ligado e volta ao infinito a partir de ``b``.
    O ramo que chega é, portanto, um filamento de circulação invertida — daí o
    sinal negativo. Tratar os dois com o mesmo sinal quebraria a antissimetria
    da esteira e produziria uma solução assimétrica mesmo numa asa simétrica.

    Args:
        p: Pontos de avaliação.
        origin: Ponto finito do filamento.
        u: Direção unitária da esteira.
        incoming: ``True`` para o ramo que **chega** ao ponto (vindo do
            infinito); ``False`` para o que **sai** dele.
    """
    r = p - origin
    norm = np.linalg.norm(r, axis=-1)
    cross = np.cross(np.broadcast_to(u, r.shape), r)
    denominator = np.sum(cross * cross, axis=-1) + core**2

    with np.errstate(divide="ignore", invalid="ignore"):
        projection = np.sum(r * u, axis=-1) / norm
        bracket = 1.0 + projection
        factor = np.where(denominator > CORE_RADIUS, bracket / denominator, 0.0)

    result = cross * factor[..., None]
    if incoming:
        result = -result
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

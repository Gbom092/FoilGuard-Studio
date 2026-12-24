r"""Malha de painéis da aeronave.

Cada painel guarda o que o solver precisa: os dois pontos do vórtice ligado (a
1/4 da corda do painel), o ponto de controle (a 3/4), a normal, a área e a
faixa da envergadura à qual pertence.

Por que 1/4 e 3/4
-----------------

É a condição de Pistolesi: com o vórtice ligado no quarto de corda e o ponto de
controle a três quartos, um único painel reproduz **exatamente** a inclinação
:math:`2\pi` da placa plana e põe o centro de pressão no lugar certo. Nenhuma
outra combinação faz as duas coisas ao mesmo tempo, e é por isso que todo VLM
usa essa, do XFLR5 ao AVL.

Normais e torção
----------------

A normal de cada painel carrega a torção geométrica local, a incidência da
superfície e o diedro. É por aí que o washout entra no problema: uma seção com
torção negativa tem a normal girada, vê menos ângulo de ataque e produz menos
circulação — exatamente o efeito físico que se busca ao torcer a ponta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_VTAIL, Aircraft, LiftingSurface
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Razão máxima entre o comprimento de um painel na corda e sua largura na
#: envergadura. Painéis muito alongados na corda têm vórtice ligado curto
#: demais em relação à distância até o ponto de controle: a autoinfluência
#: enfraquece, a circulação precisa crescer muito para satisfazer a condição de
#: contorno e a solução deixa de ser confiável. É o caso típico de um
#: *endplate* baixo com muitas faixas.
MAX_PANEL_ASPECT = 6.0
#: Teto de painéis na corda que a malha automática pode usar para preservar
#: as faixas pedidas antes de começar a reduzir a envergadura.
MAX_AUTO_CHORD = 16


@dataclass
class PanelMesh:
    """Malha de painéis de uma aeronave inteira.

    Attributes:
        vortex_a: Extremidade interna do vórtice ligado, ``(n, 3)``.
        vortex_b: Extremidade externa do vórtice ligado, ``(n, 3)``.
        control: Pontos de controle, ``(n, 3)``.
        trail_a: Ponto do bordo de fuga na estação interna de cada painel,
            ``(n, 3)``. É por ele que o filamento livre passa antes de deixar
            a superfície.
        trail_b: Idem na estação externa.
        normal: Normais unitárias, ``(n, 3)``.
        area: Área de cada painel, ``(n,)``.
        chord: Corda local da faixa de cada painel, ``(n,)``.
        strip: Índice da faixa de envergadura de cada painel, ``(n,)``.
        surface_index: Índice da superfície de cada painel, ``(n,)``.
        strip_surface: Superfície de cada faixa.
        strip_y: Posição na envergadura de cada faixa (com sinal).
        strip_chord: Corda de cada faixa.
        strip_area: Área de cada faixa.
        strip_width: Largura de cada faixa.
        strip_twist: Torção total (seção + incidência) de cada faixa [graus].
        strip_airfoils: ``(perfil_interno, perfil_externo, fração)`` por faixa.
        strip_dihedral: Diedro de cada faixa [graus].
        strip_side: ``+1`` para a metade direita, ``-1`` para a espelhada.
        strip_vertical: Indica faixas de superfície vertical.
        control_names: Nome de cada comando.
        control_masks: Painéis que cada comando move.
        control_signs: Sinal e ganho de cada painel, por comando. Um painel
            pode obedecer a **mais de um** comando — é assim que um elevon
            responde ao mesmo tempo à arfagem e ao rolamento.
        control_hinges: Eixo unitário da dobradiça de cada painel, por comando.
        control_limits: Deflexão máxima de cada comando, para baixo [graus].
    """

    vortex_a: np.ndarray
    vortex_b: np.ndarray
    control: np.ndarray
    trail_a: np.ndarray
    trail_b: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    chord: np.ndarray
    strip: np.ndarray
    surface_index: np.ndarray

    strip_surface: List[int] = field(default_factory=list)
    strip_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_chord: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_area: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_width: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_twist: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_airfoils: List[Tuple[str, str, float]] = field(default_factory=list)
    strip_dihedral: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_le: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_side: np.ndarray = field(default_factory=lambda: np.empty(0))
    strip_vertical: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))

    control_names: List[str] = field(default_factory=list)
    control_masks: List[np.ndarray] = field(default_factory=list)
    control_signs: List[np.ndarray] = field(default_factory=list)
    control_hinges: List[np.ndarray] = field(default_factory=list)
    control_limits: Dict[str, float] = field(default_factory=dict)
    #: Curso com o bordo de fuga para cima [graus] (igual ao outro se simétrico).
    control_limits_up: Dict[str, float] = field(default_factory=dict)
    #: Ponto da linha de articulação na estação média da faixa, por painel.
    control_hinge_points: List[np.ndarray] = field(default_factory=list)
    #: Área da superfície móvel em cada faixa coberta (faixa -> m²), por comando.
    control_strip_area: List[Dict[int, float]] = field(default_factory=list)
    #: Cantos de cada painel ``(n, 4, 3)`` (BA-in, BA-out, BF-out, BF-in), para
    #: desenho e exportação.
    corners: Optional[np.ndarray] = None

    @property
    def n_panels(self) -> int:
        """Número de painéis."""
        return int(self.vortex_a.shape[0])

    @property
    def n_strips(self) -> int:
        """Número de faixas de envergadura."""
        return int(self.strip_y.size)

    def control_index(self, name: str) -> int:
        """Índice de um comando pelo nome, ou ``-1`` se não existir."""
        key = str(name).strip().lower()
        for index, existing in enumerate(self.control_names):
            if existing.strip().lower() == key:
                return index
        return -1

    def control_panels(self, name: str) -> np.ndarray:
        """Máscara dos painéis que obedecem a um comando."""
        index = self.control_index(name)
        if index < 0:
            return np.zeros(self.n_panels, dtype=bool)
        return self.control_masks[index]

    def control_sign(self, name: str) -> np.ndarray:
        """Sinal e ganho de cada painel movido por um comando."""
        index = self.control_index(name)
        if index < 0:
            return np.zeros(self.n_panels)
        return self.control_signs[index]

    def control_hinge(self, name: str) -> np.ndarray:
        """Eixo da dobradiça de cada painel movido por um comando."""
        index = self.control_index(name)
        if index < 0:
            return np.zeros((self.n_panels, 3))
        return self.control_hinges[index]


def hinge_share(hinge: float, j: int, n: int) -> float:
    r"""Fração da deflexão que o ponto de controle do painel ``j`` sente.

    No vortex lattice de Lan o ponto de controle fica na borda de trás do
    painel, em :math:`\theta = (j+1)\pi/N`, e representa a célula de largura
    :math:`\pi/N` centrada nele (meia célula no bordo de fuga). A inclinação de
    um flape é um degrau na dobradiça; ligar ou desligar o painel inteiro
    deixa a corda móvel efetiva presa à malha e a eficácia do comando 15 a
    35 % baixa com poucos painéis. Com a fração da célula atrás da dobradiça a
    resposta fica contínua na posição dela e converge para a do perfil fino,
    :math:`\tau = 1 - (\theta_h - \sin\theta_h)/\pi`.
    """
    step = math.pi / n
    theta_h = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * hinge)))
    centre = (j + 1) * step
    lo, hi = centre - 0.5 * step, min(centre + 0.5 * step, math.pi)
    return float(max(0.0, min(1.0, (hi - max(lo, theta_h)) / (hi - lo))))


def build_mesh(
    aircraft: Aircraft,
    zero_lift_angles: Optional[Mapping[str, float]] = None,
) -> PanelMesh:
    r"""Discretiza a aeronave inteira em painéis.

    Args:
        aircraft: Aeronave validada.
        zero_lift_angles: Ângulo de sustentação nula de cada perfil [graus],
            ``nome -> alpha_L0``. Entram como **torção efetiva**: a faixa é
            inclinada de :math:`-\alpha_{L0}`, que é o quanto a curvatura do
            perfil vale em incidência.

            Sem isso, uma malha de painéis planos não sabe que a seção
            sustenta a ângulo de ataque nulo, e o CL de qualquer asa cambada
            sai baixo — numa asa voadora real de perfil refletido, 24 % baixo.

    Returns:
        :class:`PanelMesh` com painéis e faixas de todas as superfícies.
    """
    camber = dict(zero_lift_angles or {})
    vortex_a: List[np.ndarray] = []
    vortex_b: List[np.ndarray] = []
    control: List[np.ndarray] = []
    trail_a: List[np.ndarray] = []
    trail_b: List[np.ndarray] = []
    corners: List[tuple] = []
    normal: List[np.ndarray] = []
    area: List[float] = []
    chord: List[float] = []
    strip_of_panel: List[int] = []
    surface_of_panel: List[int] = []

    strip_surface: List[int] = []
    strip_y: List[float] = []
    strip_chord: List[float] = []
    strip_area: List[float] = []
    strip_width: List[float] = []
    strip_twist: List[float] = []
    strip_airfoils: List[Tuple[str, str, float]] = []
    strip_dihedral: List[float] = []
    strip_le: List[float] = []
    strip_side: List[float] = []
    strip_vertical: List[bool] = []

    # Cada comando tem a sua própria lista de sinal e de eixo por painel,
    # porque um painel pode obedecer a mais de um comando ao mesmo tempo.
    panel_signs: Dict[str, List[float]] = {}
    panel_hinges: Dict[str, List[np.ndarray]] = {}
    panel_hinge_points: Dict[str, List[np.ndarray]] = {}
    strip_flap_area: Dict[str, Dict[int, float]] = {}

    # Comandos de mesmo nome, ainda que em superfícies diferentes, são o
    # **mesmo** comando: é assim que um elevon presente nas duas semiasas, ou
    # um leme repartido entre dois endplates, defletem juntos.
    control_names: List[str] = []
    control_limits: Dict[str, float] = {}
    control_limits_up: Dict[str, float] = {}
    for surface in aircraft.surfaces:
        for item in surface.controls:
            key = item.name.strip()
            if mesh_control_index(control_names, key) < 0:
                control_names.append(key)
            limit = control_limits.get(key)
            control_limits[key] = (
                item.max_deflection if limit is None
                else min(limit, item.max_deflection)
            )
            control_limits_up[key] = min(control_limits_up.get(key, math.inf), item.limit(-1.0))
    for name in control_names:
        panel_signs[name] = []
        panel_hinges[name] = []
        panel_hinge_points[name] = []
        strip_flap_area[name] = {}

    strip_counter = 0

    for surface_index, surface in enumerate(aircraft.surfaces):
        n_span, n_chord = _limited_span_panels(surface)
        mirrors = (1.0, -1.0) if surface.symmetric else (1.0,)
        if surface.kind == SURFACE_VTAIL and abs(surface.position[1]) < 1e-9:
            # Deriva na linha de centro: espelhar produziria duas cópias no
            # mesmo lugar. Uma deriva central é única por definição.
            mirrors = (1.0,)
        stations = surface.span_stations(n_span)
        chord_fractions = surface.chord_stations(n_chord)

        for mirror in mirrors:
            for i in range(n_span):
                y_in, y_out = stations[i], stations[i + 1]
                y_mid = 0.5 * (y_in + y_out)
                width = y_out - y_in

                c_in, off_in, _, _, _, _ = surface.interpolate(y_in)
                c_out, off_out, _, _, _, _ = surface.interpolate(y_out)
                c_mid, off_mid, twist, foil_in, foil_out, blend = surface.interpolate(y_mid)

                # A curvatura do perfil entra como incidência: é a mistura
                # dos dois perfis que envolvem a faixa, na mesma proporção em
                # que a geometria é interpolada.
                inner_zero = camber.get(foil_in, 0.0)
                outer_zero = camber.get(foil_out, 0.0)
                zero_lift = inner_zero + blend * (outer_zero - inner_zero)
                total_twist = twist + surface.incidence - zero_lift
                dihedral = _dihedral_at(surface, y_mid)

                strip_surface.append(surface_index)
                # Numa superfície vertical a coordenada da seção corre em
                # ``z``; a posição na envergadura da aeronave é a da própria
                # superfície. Guardar a coordenada da seção aqui faria um
                # *endplate* na ponta parecer estar junto à raiz.
                if surface.kind == SURFACE_VTAIL:
                    lean = math.sin(math.radians(surface.tilt))
                    strip_y.append(float(mirror * (surface.position[1] + y_mid * lean)))
                else:
                    strip_y.append(float(mirror * y_mid))
                strip_chord.append(float(c_mid))
                strip_area.append(float(0.5 * (c_in + c_out) * width))
                strip_width.append(float(width))
                strip_twist.append(float(total_twist))
                strip_airfoils.append((foil_in, foil_out, float(blend)))
                strip_dihedral.append(float(dihedral))
                strip_le.append(float(surface.position[0] + off_mid))
                strip_side.append(float(mirror))
                strip_vertical.append(surface.kind == SURFACE_VTAIL)

                # Um comando cobre a faixa inteira ou nenhuma parte dela: a
                # faixa é a menor unidade da envergadura, e partir uma faixa
                # ao meio criaria um painel que obedece pela metade. Mais de
                # um comando pode cobrir a mesma faixa — é o caso do elevon.
                active = [c for c in surface.controls if c.covers(y_mid)]
                hinge_axes = {
                    item.name: _hinge_axis(
                        surface, y_in, y_out, c_in, c_out, off_in, off_out,
                        item.hinge_chord, mirror,
                    )
                    for item in active
                }
                hinge_points = {
                    item.name: np.asarray(_point(surface, y_mid, c_mid, off_mid, item.hinge_chord, mirror), float)
                    for item in active
                }
                flap_area = {
                    item.name: float((1.0 - item.hinge_chord) * 0.5 * (c_in + c_out) * width)
                    for item in active
                }
                signs = {}
                for item in active:
                    sign = item.gain
                    if item.antisymmetric and mirror < 0:
                        sign = -sign
                    signs[item.name] = sign

                for j in range(n_chord):
                    f0, f1 = chord_fractions[j], chord_fractions[j + 1]
                    # Vortex lattice quase contínuo de Lan (1974): com as
                    # bordas dos painéis em cosseno (θ = jπ/N), o vórtice vai
                    # no meio do painel em θ e o ponto de controle na borda de
                    # trás. A regra 1/4–3/4 com espaçamento em cosseno faz o
                    # CL crescer ~3 % de 4 a 48 painéis na corda; assim ele já
                    # é exato na placa plana 2D com qualquer N.
                    th0 = j * math.pi / n_chord
                    th1 = (j + 1) * math.pi / n_chord
                    f_vortex = 0.5 * (1.0 - math.cos(0.5 * (th0 + th1)))
                    f_control = f1

                    p_in = _point(surface, y_in, c_in, off_in, f_vortex, mirror)
                    p_out = _point(surface, y_out, c_out, off_out, f_vortex, mirror)
                    p_ctrl = _point(surface, y_mid, c_mid, off_mid, f_control, mirror)
                    # Bordo de fuga nas mesmas estações: o filamento livre
                    # corre por cima da superfície até aqui antes de seguir na
                    # direção da esteira.
                    t_in = _point(surface, y_in, c_in, off_in, 1.0, mirror)
                    t_out = _point(surface, y_out, c_out, off_out, 1.0, mirror)

                    # Todas as ferraduras são orientadas no mesmo sentido (y
                    # crescente). Espelhar a semiasa invertendo o sentido do
                    # vórtice ligado resolveria o escoamento igual, mas com
                    # circulação de sinal trocado — e a integral de Trefftz,
                    # que multiplica circulação por velocidade induzida,
                    # cancelaria as duas metades em vez de somá-las.
                    if mirror < 0 and surface.kind != SURFACE_VTAIL:
                        p_in, p_out = p_out, p_in
                        t_in, t_out = t_out, t_in

                    vortex_a.append(p_in)
                    vortex_b.append(p_out)
                    trail_a.append(t_in)
                    trail_b.append(t_out)
                    control.append(p_ctrl)
                    corners.append((
                        _point(surface, y_in, c_in, off_in, f0, mirror),
                        _point(surface, y_out, c_out, off_out, f0, mirror),
                        _point(surface, y_out, c_out, off_out, f1, mirror),
                        _point(surface, y_in, c_in, off_in, f1, mirror),
                    ))
                    normal.append(
                        _panel_normal(surface, total_twist, dihedral, mirror)
                    )
                    area.append(float((f1 - f0) * 0.5 * (c_in + c_out) * width))
                    chord.append(float(c_mid))
                    strip_of_panel.append(strip_counter)
                    surface_of_panel.append(surface_index)

                    # Cada ponto de controle recebe a fração da deflexão que
                    # corresponde à parte da célula dele atrás da dobradiça.
                    for name in control_names:
                        # ``item``, e não ``control``: ``control`` é a lista de
                        # pontos de controle dos painéis, e sombreá-la aqui
                        # apagaria a malha inteira.
                        item = next(
                            (c for c in active if c.name.strip() == name), None
                        )
                        share = hinge_share(item.hinge_chord, j, n_chord) if item is not None else 0.0
                        behind = share > 1e-9
                        panel_signs[name].append(
                            signs[item.name] * share if behind else 0.0
                        )
                        panel_hinges[name].append(
                            hinge_axes[item.name] if behind else np.zeros(3)
                        )
                        panel_hinge_points[name].append(
                            hinge_points[item.name] if behind else np.zeros(3)
                        )
                        if item is not None and j == 0:
                            strip_flap_area[name][strip_counter] = flap_area[item.name]

                strip_counter += 1

    return PanelMesh(
        vortex_a=np.asarray(vortex_a, float),
        vortex_b=np.asarray(vortex_b, float),
        control=np.asarray(control, float),
        trail_a=np.asarray(trail_a, float),
        trail_b=np.asarray(trail_b, float),
        normal=np.asarray(normal, float),
        area=np.asarray(area, float),
        chord=np.asarray(chord, float),
        strip=np.asarray(strip_of_panel, int),
        surface_index=np.asarray(surface_of_panel, int),
        strip_surface=strip_surface,
        strip_y=np.asarray(strip_y, float),
        strip_chord=np.asarray(strip_chord, float),
        strip_area=np.asarray(strip_area, float),
        strip_width=np.asarray(strip_width, float),
        strip_twist=np.asarray(strip_twist, float),
        strip_airfoils=strip_airfoils,
        strip_dihedral=np.asarray(strip_dihedral, float),
        strip_le=np.asarray(strip_le, float),
        strip_side=np.asarray(strip_side, float),
        strip_vertical=np.asarray(strip_vertical, bool),
        control_names=control_names,
        control_masks=[
            np.asarray(panel_signs[name], float) != 0.0
            for name in control_names
        ],
        control_signs=[
            np.asarray(panel_signs[name], float) for name in control_names
        ],
        control_hinges=[
            np.asarray(panel_hinges[name], float) for name in control_names
        ],
        control_limits=control_limits,
        control_limits_up=control_limits_up,
        control_hinge_points=[
            np.asarray(panel_hinge_points[name], float).reshape(-1, 3) for name in control_names
        ],
        control_strip_area=[dict(strip_flap_area[name]) for name in control_names],
        corners=np.asarray(corners, float).reshape(-1, 4, 3),
    )


def mesh_control_index(names: Sequence[str], name: str) -> int:
    """Índice de um comando numa lista de nomes, sem distinção de caixa."""
    key = str(name).strip().lower()
    for index, existing in enumerate(names):
        if str(existing).strip().lower() == key:
            return index
    return -1


def _hinge_axis(
    surface: LiftingSurface,
    y_in: float,
    y_out: float,
    c_in: float,
    c_out: float,
    off_in: float,
    off_out: float,
    hinge_chord: float,
    mirror: float,
) -> np.ndarray:
    r"""Eixo unitário da dobradiça de uma faixa.

    Sai dos dois pontos reais da linha de articulação, de modo que enflechamento
    e diedro entram sozinhos — a dobradiça de uma asa enflechada não é paralela
    a ``y``, e tratá-la como se fosse erraria a direção da força que a deflexão
    produz.

    O sentido é fixado no referencial **global**, e não no da semiasa: para
    superfície horizontal, componente ``y`` positiva; para vertical, componente
    ``z`` positiva. Sem essa normalização, a metade espelhada giraria ao
    contrário e um profundor inteiro se comportaria como aileron.
    """
    inner = _point(surface, y_in, c_in, off_in, hinge_chord, mirror)
    outer = _point(surface, y_out, c_out, off_out, hinge_chord, mirror)
    axis = np.asarray(outer, float) - np.asarray(inner, float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.zeros(3)
    axis = axis / norm

    reference = 2 if surface.kind == SURFACE_VTAIL else 1
    if axis[reference] < 0:
        axis = -axis
    return axis


def _limited_span_panels(surface: LiftingSurface) -> Tuple[int, int]:
    """Faixas e painéis na corda efetivos, limitados pela proporção dos painéis.

    Um painel muito mais longo na corda do que largo na envergadura tem o
    vórtice ligado curto em relação à distância até o ponto de controle. A
    autoinfluência cai, a circulação necessária dispara e a solução passa a
    oscilar — numa superfície vertical baixa com muitas faixas, o resultado é
    uma carga absurda que contamina a asa inteira.

    A verificação usa a **faixa mais estreita**, não a média. Com distribuição
    cossenoidal a largura mínima é várias vezes menor que a média, e é
    exatamente essa faixa que estraga a solução.

    Para manter a resolução na envergadura pedida, primeiro se aumenta o
    número de painéis na corda (até :data:`MAX_AUTO_CHORD`); só se isso não
    bastar as faixas são reduzidas.

    Returns:
        ``(n_span, n_chord)`` a usar; ``n_span`` sempre >= 2.
    """
    n_chord = max(1, int(surface.n_chord))
    extent = surface.sections[-1].y - surface.sections[0].y
    mean_chord = float(np.mean([section.chord for section in surface.sections]))
    if extent <= 0 or mean_chord <= 0:
        return int(surface.n_span), n_chord

    requested = int(surface.n_span)
    narrowest_req = float(np.min(np.diff(surface.span_stations(requested))))
    if narrowest_req > 0:
        needed = int(math.ceil(mean_chord / (MAX_PANEL_ASPECT * narrowest_req) - 1e-9))
        auto_chord = min(max(n_chord, needed), max(n_chord, MAX_AUTO_CHORD))
        if requested * auto_chord > 4000:
            auto_chord = max(n_chord, 4000 // requested)
        if auto_chord > n_chord:
            logger.info(
                "'%s': painéis na corda aumentados de %d para %d para manter %d "
                "faixas com painéis de proporção aceitável.",
                surface.name, n_chord, auto_chord, requested,
            )
            n_chord = auto_chord

    panel_length = mean_chord / n_chord

    for count in range(requested, 1, -1):
        stations = surface.span_stations(count)
        narrowest = float(np.min(np.diff(stations)))
        if narrowest <= 0:
            continue
        if panel_length / narrowest <= MAX_PANEL_ASPECT:
            if count < requested:
                logger.warning(
                    "'%s': mesmo com %d painéis na corda, %d faixas deixariam o "
                    "painel mais estreito %.1f× mais longo na corda do que "
                    "largo. Usando %d faixas.",
                    surface.name, n_chord, requested,
                    panel_length / narrowest_req if narrowest_req > 0 else float("inf"),
                    count,
                )
            return count, n_chord

    logger.warning(
        "'%s': a superfície é curta demais em relação à corda para a malha "
        "pedida; usando 2 faixas.", surface.name,
    )
    return 2, n_chord


def _dihedral_at(surface: LiftingSurface, y: float) -> float:
    """Diedro do painel que contém a estação ``y`` [graus]."""
    for a, b in zip(surface.sections, surface.sections[1:]):
        if a.y <= y <= b.y:
            return float(a.dihedral)
    return float(surface.sections[-2].dihedral)


def _point(
    surface: LiftingSurface,
    y: float,
    chord: float,
    offset: float,
    fraction: float,
    mirror: float,
) -> np.ndarray:
    """Ponto na superfície, em coordenadas da aeronave.

    A deriva é tratada girando o plano da superfície 90°: a "envergadura" dela
    cresce em ``z`` em vez de ``y``. Isso permite usar a mesma estrutura de
    seções para as três superfícies.
    """
    x0, y0, z0 = surface.position
    x = x0 + offset + fraction * chord

    if surface.kind == SURFACE_VTAIL:
        # Superfície vertical: a "envergadura" cresce em ``z``. O espelhamento
        # atua na **posição** em ``y``, e não na coordenada da seção — é assim
        # que um par de *endplates* nas pontas da asa é descrito por uma única
        # superfície simétrica. Ignorar o espelhamento aqui geraria duas cópias
        # exatamente sobrepostas, com pontos de controle coincidentes e matriz
        # de influência singular.
        # ``tilt`` gira a envergadura em torno de x: (0, ±sen t, cos t).
        t = math.radians(surface.tilt)
        return np.array(
            [x, mirror * (y0 + y * math.sin(t)), z0 + y * math.cos(t)], dtype=float
        )

    z = z0 + surface.dihedral_height(y)
    return np.array([x, y0 + mirror * y, z], dtype=float)


def _panel_normal(
    surface: LiftingSurface, twist_deg: float, dihedral_deg: float, mirror: float
) -> np.ndarray:
    """Normal unitária do painel.

    A torção gira a normal no plano ``x-z``; o diedro a gira no plano ``y-z``.
    Na deriva a normal é horizontal, o que faz dela uma superfície que só
    responde a derrapagem — e, num cálculo puramente simétrico, não carrega.
    """
    twist = math.radians(twist_deg)

    if surface.kind == SURFACE_VTAIL:
        # A normal de uma superfície vertical é horizontal; ao espelhar, ela
        # aponta para o outro lado.
        # Com ``tilt`` a normal gira junto com a envergadura (continua
        # perpendicular a ela): t = 0 recupera a deriva vertical.
        t = math.radians(surface.tilt)
        return np.array(
            [
                math.sin(twist),
                mirror * math.cos(twist) * math.cos(t),
                -math.cos(twist) * math.sin(t),
            ],
            dtype=float,
        )

    dihedral = math.radians(dihedral_deg) * mirror
    # Normal da placa com torção, depois girada pelo diedro em torno de x.
    #
    # O sinal de ``nx`` é o que faz a torção significar a coisa certa. Com
    # ``n = (sin θ, 0, cos θ)`` a condição de contorno vira
    # ``-n·V∞ = -sen(α + θ)``: torção positiva soma ângulo de ataque local e
    # negativa (*washout*) subtrai. Com o sinal trocado o washout **aumentaria**
    # a carga da ponta em vez de aliviá-la — e o recurso clássico contra o
    # estol de ponta passaria a piorá-lo no cálculo.
    nx, nz = math.sin(twist), math.cos(twist)
    ny = -nz * math.sin(dihedral)
    nz = nz * math.cos(dihedral)
    normal = np.array([nx, ny, nz], dtype=float)
    return normal / np.linalg.norm(normal)

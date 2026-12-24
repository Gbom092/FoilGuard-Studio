r"""Geometria de uma aeronave completa: seções, superfícies e fuselagem.

Modelo de superfície
--------------------

Uma superfície sustentadora é definida por uma lista de **seções**, cada uma
com posição na envergadura, corda, recuo do bordo de ataque, torção geométrica,
diedro e um perfil aerodinâmico. Entre duas seções consecutivas a geometria é
interpolada linearmente — o mesmo modelo do XFLR5, e o mesmo de qualquer asa
construída com nervuras entre duas nervuras-mestre.

A escolha de interpolar linearmente não é só conveniência: é o que a construção
faz. Uma asa afilada entre duas nervuras é uma superfície regrada, e o perfil de
uma nervura intermediária é a mistura das duas vizinhas.

Sistema de coordenadas
----------------------

* :math:`x` para trás (sentido do escoamento);
* :math:`y` para a direita, ao longo da envergadura;
* :math:`z` para cima.

A origem fica no bordo de ataque da raiz da asa principal. É a convenção do
XFLR5, o que torna a importação direta e a conferência visual imediata.

Discretização
-------------

Cada superfície vira uma malha de painéis: ``n_span`` faixas ao longo da
envergadura e ``n_chord`` painéis ao longo da corda. A distribuição na
envergadura pode ser uniforme ou **cossenoidal**, que concentra painéis na
ponta — onde o gradiente de circulação é maior e onde um espaçamento uniforme
erra mais. Na corda usa-se distribuição cossenoidal por padrão, pelo mesmo
motivo junto ao bordo de ataque.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Tipos de superfície reconhecidos.
SURFACE_WING = "wing"
SURFACE_HTAIL = "htail"
SURFACE_VTAIL = "vtail"
SURFACE_KINDS = (SURFACE_WING, SURFACE_HTAIL, SURFACE_VTAIL)

#: Peso do adensamento cossenoidal na distribuição de faixas (0 = uniforme).
CLUSTERING = 0.75


class GeometryError(ValueError):
    """Definição geométrica inconsistente."""


# --------------------------------------------------------------------------- #
# Seção
# --------------------------------------------------------------------------- #


@dataclass
class Section:
    """Uma estação da superfície, na convenção do XFLR5.

    Attributes:
        y: Posição ao longo da envergadura [m], medida a partir da raiz. Para
            superfícies simétricas define-se apenas a semiasa direita.
        chord: Corda [m].
        offset: Recuo do bordo de ataque em relação à raiz [m]. Positivo
            desloca para trás e é o que produz enflechamento.
        twist: Torção geométrica [graus]. Negativa (washout) reduz o ângulo de
            ataque local e é o recurso clássico para o estol começar na raiz.
        dihedral: Diedro do painel que **começa** nesta seção [graus].
        airfoil: Nome do arquivo de perfil (sem extensão) usado nesta estação.
    """

    y: float
    chord: float
    offset: float = 0.0
    twist: float = 0.0
    dihedral: float = 0.0
    airfoil: str = ""

    def validate(self) -> None:
        if self.chord <= 0:
            raise GeometryError(f"Seção em y={self.y}: corda deve ser positiva.")
        if self.y < 0:
            raise GeometryError("Seção com y negativo; defina só a semiasa direita.")
        if abs(self.twist) > 30:
            raise GeometryError(f"Seção em y={self.y}: torção implausível ({self.twist}°).")
        if abs(self.dihedral) > 60:
            raise GeometryError(f"Seção em y={self.y}: diedro implausível ({self.dihedral}°).")


# --------------------------------------------------------------------------- #
# Superfície sustentadora
# --------------------------------------------------------------------------- #


@dataclass
class ControlSurface:
    r"""Superfície de controle articulada numa superfície sustentadora.

    Modela profundor, aileron, elevon, leme ou flape. A superfície não é uma
    peça separada: é o **trecho atrás da linha de articulação**, entre duas
    estações da envergadura da própria superfície.

    Como a deflexão entra na conta
    ------------------------------

    Não movendo painéis, e sim **girando a normal** dos painéis atrás da
    dobradiça em torno do eixo dela. É o tratamento linearizado clássico — o
    mesmo do AVL — e vale enquanto a deflexão for moderada. A geometria da
    esteira fica intacta, o que mantém a matriz de influência válida.

    Acima de uns 15° o modelo passa a exagerar a eficácia: a superfície real
    começa a separar o escoamento no lado de sucção e o incremento de
    sustentação satura. O programa avisa quando a deflexão pedida ultrapassa
    esse limite.

    Convenção de sinal
    ------------------

    Deflexão positiva é **bordo de fuga para baixo** numa superfície
    horizontal, e bordo de fuga **para a direita** numa vertical. Em comandos
    antissimétricos (aileron, elevon em rolamento) o lado espelhado recebe a
    deflexão oposta.

    Attributes:
        name: Nome do comando. Comandos de superfícies diferentes que
            compartilham o nome deflectem **juntos** — é assim que se modela
            um elevon, presente nas duas semiasas, ou um leme dividido entre
            dois *endplates*.
        hinge_chord: Posição da dobradiça em frações da corda local. 0,75
            significa que o quarto de trás da corda articula.
        y_start: Início do trecho, na coordenada de envergadura da superfície.
        y_end: Fim do trecho.
        antisymmetric: A metade espelhada deflete ao contrário. Verdadeiro
            para aileron, falso para profundor e flape.
        gain: Multiplicador da deflexão. Permite que um mesmo comando mova
            duas superfícies com amplitudes diferentes, ou inverta o sentido
            de uma delas com valor negativo.
        max_deflection: Maior deflexão admitida [graus], usada nos avisos e
            nos limites de trimagem. Com ``up_deflection``, vale só para baixo.
        up_deflection: Curso para cima (bordo de fuga sobe) [graus]; zero usa
            ``max_deflection`` nos dois sentidos. Não se aplica a comando
            antissimétrico, em que um lado sobe e o outro desce.
        deflection: Deflexão atual [graus]. É o estado guardado na geometria;
            as análises normalmente informam a deflexão que querem.
    """

    name: str = "comando"
    hinge_chord: float = 0.75
    y_start: float = 0.0
    y_end: float = 1.0
    antisymmetric: bool = False
    gain: float = 1.0
    max_deflection: float = 25.0
    deflection: float = 0.0
    up_deflection: float = 0.0

    def limit(self, sign: float) -> float:
        """Curso no sentido de ``sign``: positivo desce o bordo de fuga."""
        if sign < 0 and self.up_deflection > 0 and not self.antisymmetric:
            return float(self.up_deflection)
        return float(self.max_deflection)

    def validate(self, surface_span: float) -> None:
        """Confere a coerência do comando dentro da superfície.

        Args:
            surface_span: Coordenada da última seção da superfície.

        Raises:
            GeometryError: Se a dobradiça ou o trecho não fizerem sentido.
        """
        if not self.name.strip():
            raise GeometryError("Comando sem nome.")
        if not 0.0 < self.hinge_chord < 1.0:
            raise GeometryError(
                f"Comando '{self.name}': hinge_chord deve estar entre 0 e 1 "
                f"(recebido {self.hinge_chord})."
            )
        if self.y_end <= self.y_start:
            raise GeometryError(
                f"Comando '{self.name}': y_end deve ser maior que y_start."
            )
        if self.y_start < -1e-9 or self.y_end > surface_span + 1e-9:
            raise GeometryError(
                f"Comando '{self.name}': o trecho [{self.y_start}, "
                f"{self.y_end}] sai da superfície, que vai de 0 a "
                f"{surface_span:.3f} m."
            )
        if self.max_deflection <= 0:
            raise GeometryError(
                f"Comando '{self.name}': max_deflection deve ser positivo."
            )
        if self.up_deflection < 0:
            raise GeometryError(f"Comando '{self.name}': o curso para cima não pode ser negativo (0 = igual ao de baixo).")

    def covers(self, y: float) -> bool:
        """Indica se a estação ``y`` está dentro do trecho articulado."""
        return self.y_start - 1e-9 <= abs(y) <= self.y_end + 1e-9

    def to_dict(self) -> Dict[str, object]:
        """Serialização para YAML."""
        return {
            "name": self.name,
            "hinge_chord": self.hinge_chord,
            "y_start": self.y_start,
            "y_end": self.y_end,
            "antisymmetric": self.antisymmetric,
            "gain": self.gain,
            "max_deflection": self.max_deflection,
            "deflection": self.deflection,
            "up_deflection": self.up_deflection,
        }


@dataclass
class LiftingSurface:
    """Asa, profundor ou deriva.

    Attributes:
        name: Nome legível.
        kind: ``wing``, ``htail`` ou ``vtail``.
        sections: Estações, em ``y`` crescente. Mínimo de duas.
        position: Posição do bordo de ataque da raiz no referencial da
            aeronave ``(x, y, z)`` [m].
        incidence: Incidência da superfície inteira [graus], somada à torção
            de cada seção. No profundor é a variável de trimagem.
        symmetric: Espelha a superfície em ``y < 0``. Verdadeiro para asa e
            profundor, falso para a deriva.
        n_span: Faixas por semiasa.
        n_chord: Painéis ao longo da corda.
        span_distribution: ``cosine`` (concentra na ponta) ou ``uniform``.
        controls: Comandos articulados nesta superfície.
        tilt: Só em superfícies verticais: rotação em torno de ``x`` [graus].
            0 = vertical para cima; positivo inclina o topo para fora (para o
            lado da própria metade); 180 = vertical para baixo. É assim que se
            descreve um winglet com *cant* ou um endplate inferior.
    """

    name: str
    kind: str = SURFACE_WING
    sections: List[Section] = field(default_factory=list)
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    incidence: float = 0.0
    symmetric: bool = True
    n_span: int = 16
    n_chord: int = 6
    span_distribution: str = "cosine"
    controls: List[ControlSurface] = field(default_factory=list)
    tilt: float = 0.0

    # -- validação ---------------------------------------------------------- #
    def validate(self) -> None:
        if self.kind not in SURFACE_KINDS:
            raise GeometryError(f"'{self.name}': tipo de superfície inválido ({self.kind}).")
        if len(self.sections) < 2:
            raise GeometryError(f"'{self.name}': são necessárias ao menos duas seções.")
        ys = [s.y for s in self.sections]
        if any(b <= a for a, b in zip(ys, ys[1:])):
            raise GeometryError(f"'{self.name}': seções devem ter y estritamente crescente.")
        if self.n_span < 2 or self.n_chord < 1:
            raise GeometryError(f"'{self.name}': malha pequena demais.")
        if self.n_span * self.n_chord > 4000:
            raise GeometryError(f"'{self.name}': malha grande demais (>4000 painéis).")
        if self.kind != SURFACE_VTAIL and abs(self.tilt) > 1e-9:
            raise GeometryError(f"'{self.name}': inclinação (tilt) só vale para superfícies verticais.")
        if not -180.0 <= self.tilt <= 180.0:
            raise GeometryError(f"'{self.name}': tilt fora de [-180°, 180°].")
        if self.span_distribution not in ("cosine", "uniform"):
            raise GeometryError(f"'{self.name}': distribuição '{self.span_distribution}' inválida.")
        for section in self.sections:
            section.validate()

    # -- propriedades ------------------------------------------------------- #

        span = self.sections[-1].y
        seen: set = set()
        for control in self.controls:
            control.validate(span)
            key = control.name.strip().lower()
            if key in seen:
                raise GeometryError(
                    f"Superfície '{self.name}': o comando '{control.name}' "
                    "aparece duas vezes. Para mover dois trechos com o mesmo "
                    "comando, declare-os em superfícies diferentes."
                )
            seen.add(key)
        # Comandos **podem** se sobrepor na envergadura, e é justamente disso
        # que um elevon precisa: o mesmo trecho responde ao comando de arfagem
        # (simétrico) e ao de rolamento (antissimétrico) ao mesmo tempo. As
        # deflexões se somam no painel, que é o que a mistura de comandos faz
        # numa aeronave real.

    @property
    def half_span(self) -> float:
        """Semienvergadura [m]."""
        return float(self.sections[-1].y - self.sections[0].y)

    @property
    def span(self) -> float:
        """Envergadura total [m], contando o espelhamento."""
        return self.half_span * (2.0 if self.symmetric else 1.0)

    @property
    def area(self) -> float:
        """Área em planta [m²], contando o espelhamento.

        Integra a corda ao longo da envergadura por trapézios, que é exato
        para a interpolação linear usada entre seções.
        """
        total = 0.0
        for a, b in zip(self.sections, self.sections[1:]):
            total += 0.5 * (a.chord + b.chord) * (b.y - a.y)
        return total * (2.0 if self.symmetric else 1.0)

    @property
    def mean_aerodynamic_chord(self) -> float:
        r"""Corda média aerodinâmica [m].

        .. math:: \bar{c} = \frac{2}{S}\int_0^{b/2} c(y)^2\,dy

        A integral de :math:`c^2` sobre um trecho de corda linear tem forma
        fechada, então não há erro de quadratura aqui.
        """
        numerator = 0.0
        for a, b in zip(self.sections, self.sections[1:]):
            span = b.y - a.y
            # ∫(c1 + (c2-c1)t)² dt de 0 a 1, multiplicado pelo trecho.
            numerator += span * (a.chord**2 + a.chord * b.chord + b.chord**2) / 3.0
        half_area = self.area / (2.0 if self.symmetric else 1.0)
        return float(numerator / half_area) if half_area > 0 else 0.0

    @property
    def aspect_ratio(self) -> float:
        """Alongamento :math:`b^2/S`."""
        return float(self.span**2 / self.area) if self.area > 0 else 0.0

    @property
    def taper_ratio(self) -> float:
        """Afilamento: corda da ponta sobre corda da raiz."""
        root = self.sections[0].chord
        return float(self.sections[-1].chord / root) if root > 0 else 0.0

    def airfoil_names(self) -> List[str]:
        """Perfis distintos usados pela superfície, na ordem de aparição."""
        names: List[str] = []
        for section in self.sections:
            if section.airfoil and section.airfoil not in names:
                names.append(section.airfoil)
        return names

    # -- interpolação ------------------------------------------------------- #
    def interpolate(self, y: float) -> Tuple[float, float, float, str, str, float]:
        """Geometria interpolada na estação ``y``.

        Args:
            y: Posição na envergadura [m], entre a raiz e a ponta.

        Returns:
            Tupla ``(corda, offset, torção, perfil_interno, perfil_externo,
            fração)``. A fração é a distância relativa entre as duas seções que
            envolvem ``y``, e serve para misturar as polares dos dois perfis.
        """
        y = float(np.clip(y, self.sections[0].y, self.sections[-1].y))
        for a, b in zip(self.sections, self.sections[1:]):
            if a.y <= y <= b.y:
                span = b.y - a.y
                t = 0.0 if span <= 0 else (y - a.y) / span
                chord = a.chord + t * (b.chord - a.chord)
                offset = a.offset + t * (b.offset - a.offset)
                twist = a.twist + t * (b.twist - a.twist)
                return chord, offset, twist, a.airfoil, b.airfoil, t
        last = self.sections[-1]
        return last.chord, last.offset, last.twist, last.airfoil, last.airfoil, 1.0

    def dihedral_height(self, y: float) -> float:
        """Altura acumulada pelo diedro até a estação ``y`` [m].

        O diedro de cada painel é declarado na seção onde o painel começa, e a
        altura é a soma dos trechos percorridos — que é o que a construção faz
        quando cada painel da asa é montado com seu próprio ângulo.
        """
        height = 0.0
        for a, b in zip(self.sections, self.sections[1:]):
            if y <= a.y:
                break
            reach = min(y, b.y)
            height += (reach - a.y) * math.tan(math.radians(a.dihedral))
        return float(height)

    # -- malha -------------------------------------------------------------- #
    def span_stations(self, n_span: Optional[int] = None) -> np.ndarray:
        """Fronteiras das faixas ao longo da semienvergadura.

        A distribuição cossenoidal concentra estações na ponta, onde a
        circulação varia mais rápido. Com espaçamento uniforme, a mesma malha
        subestima o gradiente perto da ponta e contamina o arrasto induzido.

        Args:
            n_span: Número de faixas; ``None`` usa o da superfície.
        """
        count = int(n_span or self.n_span)
        root, tip = self.sections[0].y, self.sections[-1].y
        uniform = np.linspace(0.0, 1.0, count + 1)
        if self.span_distribution == "uniform":
            return self._snap_to_sections(root + (tip - root) * uniform)

        # Cosseno **misturado** com uniforme. O cosseno puro faz a largura do
        # painel de ponta cair com 1/n², de modo que refinar a malha colapsa a
        # razão de aspecto do painel e a matriz de influência fica malcondi-
        # cionada — a circulação passa a oscilar perto da ponta em vez de
        # convergir. A mistura preserva o adensamento onde ele importa e
        # mantém a largura mínima caindo apenas com 1/n.
        clustered = np.sin(uniform * math.pi / 2.0)
        blended = CLUSTERING * clustered + (1.0 - CLUSTERING) * uniform
        return self._snap_to_sections(root + (tip - root) * blended)

    def _snap_to_sections(self, stations: np.ndarray) -> np.ndarray:
        """Põe uma estação em cada seção intermediária (quebra de diedro,
        enflechamento ou afilamento). Sem isso a faixa que atravessa a quebra
        vira um painel plano "dobrado", e a posição dela muda com o refino: o
        CL anda aos saltos em vez de convergir."""
        st = np.array(stations, float)
        if len(st) < 3:
            return st
        pins = {0: float(st[0]), len(st) - 1: float(st[-1])}
        for sec in self.sections[1:-1]:
            free = [i for i in range(1, len(st) - 1) if i not in pins]
            if not free:
                break
            i = min(free, key=lambda k: abs(st[k] - sec.y))
            pins[i] = float(sec.y)
        idx = sorted(pins)
        out = st.copy()
        for a, b in zip(idx, idx[1:]):
            ya, yb = pins[a], pins[b]
            sa, sb = st[a], st[b]
            for j in range(a, b + 1):
                # Mantém o espaçamento relativo dentro de cada trecho (sem
                # criar uma faixa estreita ao lado da quebra).
                out[j] = ya + (st[j] - sa) / (sb - sa) * (yb - ya) if sb > sa else ya
        return out

    def chord_stations(self, count: Optional[int] = None) -> np.ndarray:
        """Fronteiras dos painéis ao longo da corda, em fração de corda."""
        theta = np.linspace(0.0, math.pi, int(count or self.n_chord) + 1)
        return (1.0 - np.cos(theta)) / 2.0


# --------------------------------------------------------------------------- #
# Fuselagem
# --------------------------------------------------------------------------- #


@dataclass
class LandingGear:
    """Trem de pouso (usado na simulação 6-DOF de decolagem e pouso).

    Posições em coordenadas da geometria; ``nan`` (ou zero na bitola e na
    altura) deixa o simulador estimar. ``static_deflection_m`` define a
    rigidez de cada roda pela carga estática dela.
    """

    kind: str = "triciclo"                    # triciclo | convencional
    main_x: float = float("nan")              # x do trem principal [m]
    third_x: float = float("nan")             # bequilha / bequilha de cauda [m]
    track: float = 0.0                        # bitola [m] (0 = 15 % da envergadura)
    cg_height: float = 0.0                    # altura do CG acima do contato [m] (0 = do estudo)
    tail_bumper_x: float = float("nan")       # ponto de toque da cauda [m]
    static_deflection_m: float = 0.02
    damping_ratio: float = 0.6

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {"kind": self.kind, "track": self.track, "cg_height": self.cg_height,
                                  "static_deflection_m": self.static_deflection_m,
                                  "damping_ratio": self.damping_ratio}
        for k in ("main_x", "third_x", "tail_bumper_x"):
            v = getattr(self, k)
            if math.isfinite(v):
                out[k] = v
        return out

    def validate(self) -> None:
        if self.kind not in ("triciclo", "convencional"):
            raise GeometryError("Trem de pouso: tipo deve ser triciclo ou convencional.")
        if self.static_deflection_m <= 0:
            raise GeometryError("Trem de pouso: deflexão estática deve ser positiva.")


@dataclass
class Fuselage:
    """Contribuição da fuselagem, tratada por coeficientes.

    Modelar a fuselagem com painéis daria trabalho e pouca precisão a este
    Reynolds. O que ela de fato faz no balanço da aeronave é somar arrasto
    parasita e **desestabilizar** em arfagem — um corpo alongado num escoamento
    gera um momento que cresce com o ângulo de ataque. Os dois efeitos entram
    por coeficientes, com o momento estimado pela fórmula de Munk.

    Attributes:
        length: Comprimento [m].
        max_width: Largura máxima [m].
        wetted_area: Área molhada [m²]. Zero estima a partir de comprimento e
            largura, tratando a fuselagem como um cilindro equivalente.
        skin_friction: Coeficiente de atrito de placa plana.
        extra_cd0: Arrasto de trem de pouso, interferência e antenas, já
            referido à área alar.
        munk_factor: Fator empírico do momento de Munk. Zero desativa.
        x_nose: Posição do nariz em ``x`` [m]. ``nan`` estima a 30 % do
            comprimento à frente do bordo de ataque da raiz da asa.
        z_axis: Altura do eixo da fuselagem [m].
    """

    length: float = 1.0
    max_width: float = 0.12
    wetted_area: float = 0.0
    skin_friction: float = 0.008
    extra_cd0: float = 0.015
    munk_factor: float = 1.0
    x_nose: float = float("nan")
    z_axis: float = 0.0

    def nose_x(self, wing_root_x: float = 0.0) -> float:
        """Nariz em ``x`` [m] (estimado se não informado)."""
        if math.isfinite(self.x_nose):
            return float(self.x_nose)
        return float(wing_root_x - 0.30 * self.length)

    def radius_distribution(self, wing_root_x: float = 0.0, n: int = 41):
        """Estações ``x`` e raios ``R(x)`` de um corpo de revolução equivalente
        (forma de Sears–Haack de largura máxima ``max_width``)."""
        import numpy as np

        xi = np.linspace(0.0, 1.0, n)
        r = 0.5 * self.max_width * np.clip(4.0 * xi * (1.0 - xi), 0.0, 1.0) ** 0.75
        return self.nose_x(wing_root_x) + xi * self.length, r

    def effective_wetted_area(self) -> float:
        """Área molhada, medida ou estimada [m²]."""
        if self.wetted_area > 0:
            return float(self.wetted_area)
        return float(math.pi * self.max_width * self.length * 0.8)

    def parasite_cd(self, wing_area: float) -> float:
        """Arrasto parasita da fuselagem referido à área alar."""
        if wing_area <= 0:
            return 0.0
        friction = self.skin_friction * self.effective_wetted_area() / wing_area
        return float(friction + self.extra_cd0)

    def pitching_moment_slope(self, wing_area: float, mac: float) -> float:
        r"""Contribuição instável de arfagem, :math:`dC_m/d\alpha` por radiano.

        Fórmula de Munk para um corpo esbelto:

        .. math:: \frac{dC_m}{d\alpha} = \frac{2\,V_{fus}}{S\,\bar{c}}

        com o volume aproximado por um elipsoide. O sinal é **positivo**, isto
        é, desestabilizante: é a razão de o profundor precisar ser maior do que
        o equilíbrio da asa isolada sugeriria.
        """
        if wing_area <= 0 or mac <= 0 or self.munk_factor <= 0:
            return 0.0
        volume = math.pi / 6.0 * self.max_width**2 * self.length
        return float(self.munk_factor * 2.0 * volume / (wing_area * mac))

    def validate(self) -> None:
        if self.length <= 0 or self.max_width <= 0:
            raise GeometryError("Fuselagem: comprimento e largura devem ser positivos.")
        if self.skin_friction < 0 or self.extra_cd0 < 0:
            raise GeometryError("Fuselagem: coeficientes de arrasto não podem ser negativos.")


# --------------------------------------------------------------------------- #
# Aeronave
# --------------------------------------------------------------------------- #


@dataclass
class Aircraft:
    """Aeronave completa.

    Attributes:
        name: Nome do projeto.
        surfaces: Superfícies sustentadoras. A primeira do tipo ``wing`` é a
            asa de referência para áreas e coeficientes.
        fuselage: Fuselagem, ou ``None``.
        cg_x: Posição do centro de gravidade em ``x`` [m].
        cg_z: Posição do CG em ``z`` [m].
        empty_mass_kg: Massa vazia, sem carga útil [kg].
    """

    name: str = "aeronave"
    surfaces: List[LiftingSurface] = field(default_factory=list)
    fuselage: Optional[Fuselage] = None
    cg_x: float = 0.10
    cg_z: float = 0.0
    empty_mass_kg: float = 3.0
    landing_gear: Optional[LandingGear] = None

    # -- acesso -------------------------------------------------------------- #
    @property
    def wing(self) -> LiftingSurface:
        """Asa principal (primeira superfície do tipo ``wing``)."""
        for surface in self.surfaces:
            if surface.kind == SURFACE_WING:
                return surface
        raise GeometryError("A aeronave não tem nenhuma superfície do tipo 'wing'.")

    @property
    def horizontal_tail(self) -> Optional[LiftingSurface]:
        """Profundor, se houver."""
        return next((s for s in self.surfaces if s.kind == SURFACE_HTAIL), None)

    @property
    def vertical_tail(self) -> Optional[LiftingSurface]:
        """Deriva, se houver."""
        return next((s for s in self.surfaces if s.kind == SURFACE_VTAIL), None)

    @property
    def reference_area(self) -> float:
        """Área alar de referência [m²]."""
        return self.wing.area

    @property
    def reference_chord(self) -> float:
        """Corda média aerodinâmica da asa [m]."""
        return self.wing.mean_aerodynamic_chord

    @property
    def reference_span(self) -> float:
        """Envergadura da asa [m]."""
        return self.wing.span

    def tail_volume(self) -> float:
        """Volume de cauda horizontal :math:`V_H`.

        .. math:: V_H = \\frac{S_h\\,l_h}{S\\,\\bar{c}}

        Entre 0,4 e 0,7 costuma indicar um profundor de tamanho razoável para
        um aeromodelo convencional; abaixo de 0,3 a trimagem fica no limite.
        """
        tail = self.horizontal_tail
        if tail is None or self.reference_area <= 0 or self.reference_chord <= 0:
            return 0.0
        arm = tail.position[0] - self.cg_x
        return float(tail.area * arm / (self.reference_area * self.reference_chord))

    def airfoil_names(self) -> List[str]:
        """Todos os perfis usados pela aeronave, sem repetição."""
        names: List[str] = []
        for surface in self.surfaces:
            for name in surface.airfoil_names():
                if name not in names:
                    names.append(name)
        return names

    def validate(self) -> None:
        """Valida a aeronave inteira, propagando :class:`GeometryError`."""
        if not self.surfaces:
            raise GeometryError("A aeronave não tem nenhuma superfície.")
        for surface in self.surfaces:
            surface.validate()
        self.wing  # dispara erro se não houver asa
        if self.fuselage is not None:
            self.fuselage.validate()
        if self.landing_gear is not None:
            self.landing_gear.validate()
        if self.empty_mass_kg <= 0:
            raise GeometryError("Massa vazia deve ser positiva.")

    def describe(self) -> Dict[str, object]:
        """Resumo geométrico para o relatório."""
        wing = self.wing
        tail = self.horizontal_tail
        return {
            "Nome": self.name,
            "Área alar [m²]": round(wing.area, 4),
            "Envergadura [m]": round(wing.span, 3),
            "Alongamento": round(wing.aspect_ratio, 2),
            "Afilamento": round(wing.taper_ratio, 3),
            "Corda média aerodinâmica [m]": round(wing.mean_aerodynamic_chord, 4),
            "Seções da asa": len(wing.sections),
            "Perfis": ", ".join(self.airfoil_names()) or "—",
            "Área do profundor [m²]": round(tail.area, 4) if tail else 0.0,
            "Volume de cauda": round(self.tail_volume(), 3),
            "CG em x [m]": self.cg_x,
            "Massa vazia [kg]": self.empty_mass_kg,
        }

    # -- serialização -------------------------------------------------------- #
    def to_dict(self) -> Dict[str, object]:
        """Converte para dicionário puro (YAML-friendly)."""
        return {
            "name": self.name,
            "cg_x": self.cg_x,
            "cg_z": self.cg_z,
            "empty_mass_kg": self.empty_mass_kg,
            "fuselage": (
                None if self.fuselage is None else {
                    "length": self.fuselage.length,
                    "max_width": self.fuselage.max_width,
                    "wetted_area": self.fuselage.wetted_area,
                    "skin_friction": self.fuselage.skin_friction,
                    "extra_cd0": self.fuselage.extra_cd0,
                    "munk_factor": self.fuselage.munk_factor,
                    **({"x_nose": self.fuselage.x_nose} if math.isfinite(self.fuselage.x_nose) else {}),
                    **({"z_axis": self.fuselage.z_axis} if self.fuselage.z_axis else {}),
                }
            ),
            **({"landing_gear": self.landing_gear.to_dict()} if self.landing_gear is not None else {}),
            "surfaces": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "position": list(s.position),
                    "incidence": s.incidence,
                    "symmetric": s.symmetric,
                    "n_span": s.n_span,
                    "n_chord": s.n_chord,
                    "span_distribution": s.span_distribution,
                    **({"tilt": s.tilt} if s.tilt else {}),
                    **(
                        {"controls": [c.to_dict() for c in s.controls]}
                        if s.controls else {}
                    ),
                    "sections": [
                        {
                            "y": c.y, "chord": c.chord, "offset": c.offset,
                            "twist": c.twist, "dihedral": c.dihedral,
                            "airfoil": c.airfoil,
                        }
                        for c in s.sections
                    ],
                }
                for s in self.surfaces
            ],
        }

    def save(self, path: Path | str) -> Path:
        """Grava a aeronave em YAML."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Aircraft":
        """Reconstrói a aeronave a partir de um dicionário."""
        data = data or {}
        fuselage_data = data.get("fuselage")
        fuselage = None
        if isinstance(fuselage_data, dict):
            fuselage = Fuselage(
                **{k: v for k, v in fuselage_data.items()
                   if k in Fuselage.__dataclass_fields__}
            )

        gear = None
        if isinstance(data.get("landing_gear"), dict):
            gear = LandingGear(**{k: (float(v) if k != "kind" else str(v))
                                  for k, v in data["landing_gear"].items()
                                  if k in LandingGear.__dataclass_fields__})
        surfaces: List[LiftingSurface] = []
        for raw in data.get("surfaces", []) or []:
            sections = [
                Section(
                    **{k: v for k, v in (item or {}).items()
                       if k in Section.__dataclass_fields__}
                )
                for item in raw.get("sections", []) or []
            ]
            controls = [
                ControlSurface(
                    **{k: v for k, v in (item or {}).items()
                       if k in ControlSurface.__dataclass_fields__}
                )
                for item in raw.get("controls", []) or []
            ]
            position = tuple(raw.get("position", (0.0, 0.0, 0.0)))
            surfaces.append(
                LiftingSurface(
                    name=str(raw.get("name", "superfície")),
                    kind=str(raw.get("kind", SURFACE_WING)),
                    sections=sections,
                    position=(float(position[0]), float(position[1]), float(position[2])),
                    incidence=float(raw.get("incidence", 0.0)),
                    symmetric=bool(raw.get("symmetric", True)),
                    n_span=int(raw.get("n_span", 16)),
                    n_chord=int(raw.get("n_chord", 6)),
                    span_distribution=str(raw.get("span_distribution", "cosine")),
                    controls=controls,
                    tilt=float(raw.get("tilt", 0.0)),
                )
            )

        return cls(
            name=str(data.get("name", "aeronave")),
            surfaces=surfaces,
            fuselage=fuselage,
            cg_x=float(data.get("cg_x", 0.10)),
            cg_z=float(data.get("cg_z", 0.0)),
            empty_mass_kg=float(data.get("empty_mass_kg", 3.0)),
            landing_gear=gear,
        )

    @classmethod
    def load(cls, path: Path | str) -> "Aircraft":
        """Lê a aeronave de um YAML."""
        file = Path(path)
        if not file.is_file():
            raise GeometryError(f"Arquivo de aeronave não encontrado: {file}")
        aircraft = cls.from_dict(yaml.safe_load(file.read_text("utf-8")) or {})
        aircraft.validate()
        return aircraft


# --------------------------------------------------------------------------- #
# Aeronave de exemplo
# --------------------------------------------------------------------------- #


def example_aircraft(airfoil: str = "NACA4412", tip_airfoil: str = "") -> Aircraft:
    """Aeronave convencional de AeroDesign, para demonstração e testes.

    Asa retangular com ponta afilada e washout, profundor e deriva
    convencionais. Serve de ponto de partida editável na interface.
    """
    tip = tip_airfoil or airfoil
    wing = LiftingSurface(
        name="asa",
        kind=SURFACE_WING,
        sections=[
            Section(y=0.00, chord=0.32, twist=0.0, dihedral=2.0, airfoil=airfoil),
            Section(y=0.70, chord=0.32, twist=0.0, dihedral=2.0, airfoil=airfoil),
            Section(y=1.10, chord=0.22, offset=0.05, twist=-2.0, airfoil=tip),
        ],
        position=(0.0, 0.0, 0.0),
        n_span=18,
        n_chord=6,
    )
    htail = LiftingSurface(
        name="profundor",
        kind=SURFACE_HTAIL,
        sections=[
            Section(y=0.00, chord=0.18, airfoil="NACA0009"),
            Section(y=0.32, chord=0.14, offset=0.02, airfoil="NACA0009"),
        ],
        position=(0.75, 0.0, 0.02),
        incidence=-1.5,
        n_span=8,
        n_chord=4,
    )
    vtail = LiftingSurface(
        name="deriva",
        kind=SURFACE_VTAIL,
        sections=[
            Section(y=0.00, chord=0.18, airfoil="NACA0009"),
            Section(y=0.22, chord=0.12, offset=0.06, airfoil="NACA0009"),
        ],
        position=(0.75, 0.0, 0.02),
        symmetric=False,
        n_span=6,
        n_chord=3,
    )
    return Aircraft(
        name="exemplo",
        surfaces=[wing, htail, vtail],
        fuselage=Fuselage(length=1.0, max_width=0.12),
        cg_x=0.085,
        empty_mass_kg=3.0,
    )

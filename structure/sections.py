r"""Seções de longarina.

Cada seção sabe responder cinco perguntas, e é só disso que o dimensionamento
precisa:

``bending_stiffness`` (:math:`EI`)
    Governa a flecha. Numa seção de material único é :math:`E \cdot I`; numa
    seção mista — mesas de carbono com alma de balsa — é a soma de
    :math:`E_i I_i` de cada parte, que é a seção transformada dos livros de
    resistência dos materiais escrita de outro jeito.

``allowable_moment``
    O momento fletor que leva a fibra mais solicitada exatamente à sua tensão
    admissível. Numa seção mista não basta olhar a fibra mais distante: a
    tensão em cada material vale :math:`\sigma_i = E_i \, y \, M / (EI)`, então
    o material crítico pode ser o interno, se for muito mais rígido.

``allowable_shear``
    A força cortante que satura o cisalhamento. Em tubo de parede fina o
    máximo vale aproximadamente :math:`2V/A`; numa longarina em caixa, quem
    resiste ao cortante é a alma, com :math:`V/(h\,t_{alma})`.

``mass_per_length``
    Soma de :math:`\rho_i A_i`. É o que a longarina custa em massa.

``height``
    Altura total, para conferir se cabe dentro do perfil naquela estação.

Convenção de eixos: a flexão de interesse é a que a sustentação provoca, ou
seja, em torno do eixo **horizontal** da seção. ``height`` é medido na direção
vertical, perpendicular à corda.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from structure.materials import Material


class SparSection(ABC):
    """Interface comum a todas as seções de longarina."""

    #: Rótulo curto para relatório e tabela.
    label: str = "seção"

    # -- propriedades exigidas ------------------------------------------- #
    @property
    @abstractmethod
    def bending_stiffness(self) -> float:
        """Rigidez à flexão :math:`EI` [N·m²]."""

    @property
    @abstractmethod
    def torsional_stiffness(self) -> float:
        """Rigidez à torção :math:`GJ` [N·m²]."""

    @property
    @abstractmethod
    def allowable_moment(self) -> float:
        """Momento fletor admissível [N·m]."""

    @property
    @abstractmethod
    def allowable_shear(self) -> float:
        """Força cortante admissível [N]."""

    @property
    @abstractmethod
    def mass_per_length(self) -> float:
        """Massa por metro [kg/m]."""

    @property
    @abstractmethod
    def height(self) -> float:
        """Altura total da seção [m]."""

    @property
    @abstractmethod
    def area(self) -> float:
        """Área de material da seção [m²]."""

    # -- utilidades ------------------------------------------------------ #
    def materials(self) -> List[Tuple[str, Material]]:
        """Materiais que compõem a seção, com o papel de cada um.

        Uma seção em caixa tem mesas e alma de materiais diferentes, e saber
        qual é qual é o que permite conferir de onde veio o limite: com
        frequência é a alma de balsa, não a mesa de carbono, que satura
        primeiro.
        """
        return []

    def describe(self) -> Dict[str, object]:
        """Resumo para relatório."""
        return {
            "seção": self.label,
            "altura [mm]": round(self.height * 1000.0, 2),
            "área [mm²]": round(self.area * 1e6, 2),
            "EI [N·m²]": round(self.bending_stiffness, 2),
            "GJ [N·m²]": round(self.torsional_stiffness, 2),
            "momento admissível [N·m]": round(self.allowable_moment, 2),
            "cortante admissível [N]": round(self.allowable_shear, 1),
            "massa linear [g/m]": round(self.mass_per_length * 1000.0, 1),
        }

    def __repr__(self) -> str:  # pragma: no cover - conveniência
        return f"<{type(self).__name__} {self.label}>"


# --------------------------------------------------------------------------- #
# Tubos
# --------------------------------------------------------------------------- #


@dataclass
class TubeSection(SparSection):
    """Tubo circular de parede uniforme.

    Args:
        outer_diameter: Diâmetro externo [m].
        wall_thickness: Espessura da parede [m]. Igual ou maior que o raio
            resulta em barra maciça.
        material: Material do tubo.
    """

    outer_diameter: float
    wall_thickness: float
    material: Material

    def __post_init__(self) -> None:
        if self.outer_diameter <= 0:
            raise ValueError("Diâmetro externo deve ser positivo.")
        if self.wall_thickness <= 0:
            raise ValueError("Espessura deve ser positiva.")
        self.wall_thickness = min(self.wall_thickness, self.outer_diameter / 2.0)
        self.label = (
            f"tubo {self.outer_diameter * 1000:.0f}×"
            f"{self.wall_thickness * 1000:.1f} mm de "
            f"{self.material.name.lower()}"
        )

    @property
    def _inner_diameter(self) -> float:
        return max(self.outer_diameter - 2.0 * self.wall_thickness, 0.0)

    @property
    def inertia(self) -> float:
        """Momento de inércia de área [m⁴]."""
        return (
            math.pi / 64.0
            * (self.outer_diameter**4 - self._inner_diameter**4)
        )

    @property
    def area(self) -> float:
        return (
            math.pi / 4.0
            * (self.outer_diameter**2 - self._inner_diameter**2)
        )

    @property
    def height(self) -> float:
        return self.outer_diameter

    @property
    def bending_stiffness(self) -> float:
        return self.material.young_modulus * self.inertia

    @property
    def torsional_stiffness(self) -> float:
        # Seção fechada de revolução: J = 2 I, exato.
        return self.material.shear_modulus * 2.0 * self.inertia

    @property
    def buckling_stress(self) -> float:
        r"""Tensão de flambagem local da parede em compressão [Pa].

        Um tubo de parede muito fina não falha por ruptura do material: a
        parede comprimida enruga antes. A tensão crítica clássica de um
        cilindro é :math:`\sigma_{cr} = 0.6\,E\,t/R`, e a prática manda
        aplicar um fator de redução por imperfeição — usa-se aqui 0.5, que
        leva ao valor conservador :math:`0.3\,E\,t/R`.

        Sem esta verificação o dimensionamento escolheria sempre o tubo mais
        largo e mais fino do catálogo, porque é o que dá mais inércia por
        grama. Só que essa peça amassa na mão.
        """
        radius = max(self.outer_diameter / 2.0, 1e-9)
        return 0.3 * self.material.young_modulus * self.wall_thickness / radius

    @property
    def allowable_stress(self) -> float:
        """Menor entre a resistência do material e a flambagem da parede."""
        return min(self.material.tensile_allowable, self.buckling_stress)

    @property
    def allowable_moment(self) -> float:
        return self.allowable_stress * self.inertia / (self.outer_diameter / 2.0)

    @property
    def allowable_shear(self) -> float:
        # Tubo de parede fina: tau_max ~ 2V/A. Para barra maciça o fator
        # correto é 4/3; usar 2 nos dois casos é conservador.
        return self.material.shear_allowable * self.area / 2.0

    def materials(self) -> List[Tuple[str, Material]]:
        return [("tubo", self.material)]

    @property
    def mass_per_length(self) -> float:
        return self.material.density * self.area


@dataclass
class EllipticTubeSection(SparSection):
    """Tubo de seção elíptica, mais alto que largo.

    Útil quando o perfil é fino: para a mesma massa, concentrar altura na
    direção da flexão rende muito mais :math:`I` do que um tubo circular.

    Args:
        width: Largura externa, na direção da corda [m].
        height_outer: Altura externa, na direção da flexão [m].
        wall_thickness: Espessura da parede [m].
        material: Material.
    """

    width: float
    height_outer: float
    wall_thickness: float
    material: Material

    def __post_init__(self) -> None:
        if min(self.width, self.height_outer) <= 0:
            raise ValueError("Dimensões da elipse devem ser positivas.")
        if self.wall_thickness <= 0:
            raise ValueError("Espessura deve ser positiva.")
        self.wall_thickness = min(
            self.wall_thickness, min(self.width, self.height_outer) / 2.0
        )
        self.label = (
            f"tubo elíptico {self.width * 1000:.0f}×"
            f"{self.height_outer * 1000:.0f}×"
            f"{self.wall_thickness * 1000:.1f} mm de "
            f"{self.material.name.lower()}"
        )

    @property
    def _inner(self) -> tuple:
        return (
            max(self.width - 2.0 * self.wall_thickness, 0.0),
            max(self.height_outer - 2.0 * self.wall_thickness, 0.0),
        )

    @property
    def inertia(self) -> float:
        """Inércia em torno do eixo horizontal [m⁴]."""
        inner_w, inner_h = self._inner
        return (math.pi / 64.0) * (
            self.width * self.height_outer**3 - inner_w * inner_h**3
        )

    @property
    def area(self) -> float:
        inner_w, inner_h = self._inner
        return (math.pi / 4.0) * (
            self.width * self.height_outer - inner_w * inner_h
        )

    @property
    def height(self) -> float:
        return self.height_outer

    @property
    def bending_stiffness(self) -> float:
        return self.material.young_modulus * self.inertia

    @property
    def torsional_stiffness(self) -> float:
        # Bredt para seção fechada de parede fina: J = 4 A_m^2 t / perímetro.
        semi_a = 0.5 * (self.width - self.wall_thickness)
        semi_b = 0.5 * (self.height_outer - self.wall_thickness)
        enclosed = math.pi * semi_a * semi_b
        perimeter = math.pi * (
            3.0 * (semi_a + semi_b)
            - math.sqrt((3.0 * semi_a + semi_b) * (semi_a + 3.0 * semi_b))
        )
        constant = (
            4.0 * enclosed**2 * self.wall_thickness / perimeter
            if perimeter > 0 else 0.0
        )
        return self.material.shear_modulus * constant

    @property
    def allowable_moment(self) -> float:
        return self.material.tensile_allowable * self.inertia / (
            self.height_outer / 2.0
        )

    @property
    def allowable_shear(self) -> float:
        return self.material.shear_allowable * self.area / 2.0

    def materials(self) -> List[Tuple[str, Material]]:
        return [("tubo", self.material)]

    @property
    def mass_per_length(self) -> float:
        return self.material.density * self.area


# --------------------------------------------------------------------------- #
# Seções em caixa, C e I
# --------------------------------------------------------------------------- #


@dataclass
class BoxSection(SparSection):
    r"""Longarina em caixa, C ou I: duas mesas e uma ou duas almas.

    A mesa resiste à flexão, a alma ao cortante. É a seção mais eficiente
    quando o perfil é fino, porque toda a área de material fica o mais longe
    possível da linha neutra.

    A seção é **mista**: mesas e alma podem ser de materiais diferentes, o que
    é o caso normal (mesas de carbono, alma de balsa). O cálculo usa a rigidez
    :math:`EI = \sum E_i I_i` e verifica a tensão de cada material separadamente.

    Args:
        width: Largura das mesas [m].
        total_height: Altura total da seção [m].
        cap_thickness: Espessura de cada mesa [m].
        web_thickness: Espessura de **cada** alma [m].
        cap_material: Material das mesas.
        web_material: Material da alma; ``None`` usa o mesmo das mesas.
        web_count: 1 para perfil C ou I, 2 para caixa fechada.
    """

    width: float
    total_height: float
    cap_thickness: float
    web_thickness: float
    cap_material: Material
    web_material: Material = None  # type: ignore[assignment]
    web_count: int = 2

    def __post_init__(self) -> None:
        if min(self.width, self.total_height) <= 0:
            raise ValueError("Largura e altura devem ser positivas.")
        if self.cap_thickness <= 0 or self.web_thickness <= 0:
            raise ValueError("Espessuras devem ser positivas.")
        if 2.0 * self.cap_thickness >= self.total_height:
            raise ValueError(
                "As duas mesas não cabem na altura informada; "
                "reduza 'cap_thickness' ou aumente 'total_height'."
            )
        if self.web_count not in (1, 2):
            raise ValueError("web_count deve ser 1 (perfil C/I) ou 2 (caixa).")
        if self.web_material is None:
            self.web_material = self.cap_material
        kind = "caixa" if self.web_count == 2 else "perfil C"
        self.label = (
            f"{kind} {self.width * 1000:.0f}×{self.total_height * 1000:.0f} mm, "
            f"mesa {self.cap_thickness * 1000:.1f} mm de "
            f"{self.cap_material.name.lower()}, alma "
            f"{self.web_thickness * 1000:.1f} mm de "
            f"{self.web_material.name.lower()}"
        )

    # -- geometria ------------------------------------------------------- #
    @property
    def web_height(self) -> float:
        """Altura livre da alma, entre as mesas [m]."""
        return self.total_height - 2.0 * self.cap_thickness

    @property
    def cap_area(self) -> float:
        """Área de **uma** mesa [m²]."""
        return self.width * self.cap_thickness

    @property
    def web_area(self) -> float:
        """Área total de alma [m²]."""
        return self.web_count * self.web_thickness * self.web_height

    @property
    def area(self) -> float:
        return 2.0 * self.cap_area + self.web_area

    @property
    def height(self) -> float:
        return self.total_height

    # -- rigidez --------------------------------------------------------- #
    @property
    def _cap_inertia(self) -> float:
        """Inércia das duas mesas, com o termo de Steiner."""
        arm = 0.5 * (self.total_height - self.cap_thickness)
        own = self.width * self.cap_thickness**3 / 12.0
        return 2.0 * (own + self.cap_area * arm**2)

    @property
    def _web_inertia(self) -> float:
        return (
            self.web_count
            * self.web_thickness
            * self.web_height**3
            / 12.0
        )

    @property
    def bending_stiffness(self) -> float:
        return (
            self.cap_material.young_modulus * self._cap_inertia
            + self.web_material.young_modulus * self._web_inertia
        )

    @property
    def torsional_stiffness(self) -> float:
        if self.web_count == 2:
            # Bredt: seção fechada.
            enclosed = (
                (self.width - self.web_thickness)
                * (self.total_height - self.cap_thickness)
            )
            path = (
                2.0 * (self.width - self.web_thickness) / self.cap_thickness
                + 2.0 * (self.total_height - self.cap_thickness)
                / self.web_thickness
            )
            constant = 4.0 * enclosed**2 / path if path > 0 else 0.0
            return self.web_material.shear_modulus * constant
        # Seção aberta: soma de retângulos finos, muito menos rígida.
        constant = (
            2.0 * self.width * self.cap_thickness**3
            + self.web_height * self.web_thickness**3
        ) / 3.0
        return self.web_material.shear_modulus * constant

    # -- resistência ----------------------------------------------------- #
    @property
    def allowable_moment(self) -> float:
        r"""Menor momento que satura mesa ou alma.

        Numa seção mista a tensão em cada material vale
        :math:`\sigma_i = E_i\,y\,M/(EI)`. Basta inverter para cada um e ficar
        com o menor — o material crítico não é necessariamente o da fibra mais
        distante.
        """
        stiffness = self.bending_stiffness
        candidates: List[float] = []
        cap_y = self.total_height / 2.0
        candidates.append(
            self.cap_material.tensile_allowable
            * stiffness
            / (self.cap_material.young_modulus * cap_y)
        )
        web_y = self.web_height / 2.0
        if web_y > 0:
            candidates.append(
                self.web_material.tensile_allowable
                * stiffness
                / (self.web_material.young_modulus * web_y)
            )
        return min(candidates)

    @property
    def allowable_shear(self) -> float:
        """Cortante que satura a alma.

        Numa viga de mesas e alma o cortante é praticamente todo da alma, com
        distribuição quase uniforme: :math:`\\tau \\approx V/(h\\,t)`.
        """
        return self.web_material.shear_allowable * self.web_area

    def materials(self) -> List[Tuple[str, Material]]:
        role = "alma" if self.web_count == 2 else "alma (perfil aberto)"
        return [("mesas", self.cap_material), (role, self.web_material)]

    @property
    def mass_per_length(self) -> float:
        return (
            self.cap_material.density * 2.0 * self.cap_area
            + self.web_material.density * self.web_area
        )


@dataclass
class SolidRodSection(SparSection):
    """Barra maciça de seção retangular — típico de longarina de madeira.

    Args:
        width: Largura [m].
        rod_height: Altura [m].
        material: Material.
    """

    width: float
    rod_height: float
    material: Material

    def __post_init__(self) -> None:
        if min(self.width, self.rod_height) <= 0:
            raise ValueError("Dimensões da barra devem ser positivas.")
        self.label = (
            f"barra {self.width * 1000:.0f}×{self.rod_height * 1000:.0f} mm de "
            f"{self.material.name.lower()}"
        )

    @property
    def inertia(self) -> float:
        """Inércia de área [m⁴]."""
        return self.width * self.rod_height**3 / 12.0

    @property
    def area(self) -> float:
        return self.width * self.rod_height

    @property
    def height(self) -> float:
        return self.rod_height

    @property
    def bending_stiffness(self) -> float:
        return self.material.young_modulus * self.inertia

    @property
    def torsional_stiffness(self) -> float:
        # Seção retangular maciça, aproximação de Saint-Venant.
        long_side = max(self.width, self.rod_height)
        short_side = min(self.width, self.rod_height)
        ratio = short_side / long_side
        beta = 1.0 / 3.0 - 0.21 * ratio * (1.0 - ratio**4 / 12.0)
        constant = beta * long_side * short_side**3
        return self.material.shear_modulus * constant

    @property
    def allowable_moment(self) -> float:
        return self.material.tensile_allowable * self.inertia / (
            self.rod_height / 2.0
        )

    @property
    def allowable_shear(self) -> float:
        # Retângulo: tau_max = 1.5 V / A.
        return self.material.shear_allowable * self.area / 1.5

    def materials(self) -> List[Tuple[str, Material]]:
        return [("barra", self.material)]

    @property
    def mass_per_length(self) -> float:
        return self.material.density * self.area


# --------------------------------------------------------------------------- #
# Famílias de candidatos para o dimensionamento
# --------------------------------------------------------------------------- #


def tube_family(
    material: Material,
    diameters_mm: Sequence[float],
    walls_mm: Sequence[float],
) -> List[SparSection]:
    """Todos os tubos de um catálogo de diâmetros e espessuras."""
    sections: List[SparSection] = []
    for diameter in diameters_mm:
        for wall in walls_mm:
            if wall >= diameter / 2.0:
                continue
            sections.append(
                TubeSection(diameter / 1000.0, wall / 1000.0, material)
            )
    return sections


def elliptic_family(
    material: Material,
    widths_mm: Sequence[float],
    heights_mm: Sequence[float],
    walls_mm: Sequence[float],
) -> List[SparSection]:
    """Tubos elípticos de um catálogo."""
    sections: List[SparSection] = []
    for width in widths_mm:
        for height in heights_mm:
            for wall in walls_mm:
                if wall >= min(width, height) / 2.0:
                    continue
                sections.append(
                    EllipticTubeSection(
                        width / 1000.0, height / 1000.0, wall / 1000.0, material
                    )
                )
    return sections


def box_family(
    cap_material: Material,
    web_material: Material,
    widths_mm: Sequence[float],
    heights_mm: Sequence[float],
    cap_thicknesses_mm: Sequence[float],
    web_thicknesses_mm: Sequence[float],
    web_count: int = 2,
) -> List[SparSection]:
    """Longarinas em caixa ou C de um catálogo de dimensões."""
    sections: List[SparSection] = []
    for width in widths_mm:
        for height in heights_mm:
            for cap in cap_thicknesses_mm:
                if 2.0 * cap >= height:
                    continue
                for web in web_thicknesses_mm:
                    sections.append(
                        BoxSection(
                            width / 1000.0, height / 1000.0,
                            cap / 1000.0, web / 1000.0,
                            cap_material, web_material, web_count,
                        )
                    )
    return sections


def rod_family(
    material: Material,
    widths_mm: Sequence[float],
    heights_mm: Sequence[float],
) -> List[SparSection]:
    """Barras maciças de um catálogo."""
    return [
        SolidRodSection(width / 1000.0, height / 1000.0, material)
        for width in widths_mm
        for height in heights_mm
    ]


def sorted_by_mass(sections: Iterable[SparSection]) -> List[SparSection]:
    """Ordena candidatos do mais leve ao mais pesado."""
    return sorted(sections, key=lambda s: s.mass_per_length)

r"""Materiais estruturais e suas propriedades de projeto.

Os valores aqui são **admissíveis de projeto**, não resistências últimas de
catálogo. A diferença importa: a tensão de ruptura de um laminado
unidirecional de carbono passa de 1500 MPa em corpo de prova, e usar esse
número para dimensionar uma longarina construída à mão, com fibra que não está
perfeitamente alinhada e com resina que não curou em autoclave, produz uma peça
que quebra. Os valores abaixo já embutem essa realidade e ainda assim devem ser
usados junto com o fator de segurança da configuração.

Quem tiver ensaio do próprio material deve substituir estes números: a
configuração aceita materiais definidos pelo usuário, e um ensaio de flexão em
três pontos da própria longarina vale mais do que qualquer tabela.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional


@dataclass(frozen=True)
class Material:
    """Propriedades de um material estrutural.

    Attributes:
        name: Nome legível.
        young_modulus: Módulo de elasticidade :math:`E` [Pa].
        shear_modulus: Módulo de cisalhamento :math:`G` [Pa].
        tensile_allowable: Tensão normal admissível [Pa].
        shear_allowable: Tensão cisalhante admissível [Pa].
        density: Massa específica [kg/m³].
    """

    name: str
    young_modulus: float
    shear_modulus: float
    tensile_allowable: float
    shear_allowable: float
    density: float

    def validate(self) -> None:
        """Confere que nenhuma propriedade é absurda."""
        for field_name in (
            "young_modulus", "shear_modulus",
            "tensile_allowable", "shear_allowable", "density",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(
                    f"Material '{self.name}': {field_name} deve ser positivo."
                )

    def to_dict(self) -> Dict[str, object]:
        """Serialização para YAML."""
        return {
            "name": self.name,
            "young_modulus": self.young_modulus,
            "shear_modulus": self.shear_modulus,
            "tensile_allowable": self.tensile_allowable,
            "shear_allowable": self.shear_allowable,
            "density": self.density,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Material":
        """Lê um material do YAML."""
        return cls(
            name=str(data.get("name", "material")),
            young_modulus=float(data["young_modulus"]),
            shear_modulus=float(data["shear_modulus"]),
            tensile_allowable=float(data["tensile_allowable"]),
            shear_allowable=float(data["shear_allowable"]),
            density=float(data["density"]),
        )


#: Catálogo padrão. Chaves em minúsculas e sem acento, para uso na configuração.
MATERIALS: Dict[str, Material] = {
    # Laminado unidirecional, fibra alinhada com a envergadura. É o material
    # das mesas de uma longarina em caixa e dos tubos pultrudados.
    "carbono_unidirecional": Material(
        "Carbono unidirecional", 130e9, 5e9, 700e6, 45e6, 1600.0
    ),
    # Tubo enrolado com tecido: menos rígido na direção axial que o
    # unidirecional, porém muito melhor em torção e em esmagamento.
    "carbono_tecido": Material(
        "Carbono tecido", 70e9, 5e9, 450e6, 60e6, 1550.0
    ),
    "fibra_de_vidro": Material(
        "Fibra de vidro", 25e9, 4e9, 250e6, 40e6, 1900.0
    ),
    "aluminio_6061t6": Material(
        "Alumínio 6061-T6", 68.9e9, 26e9, 200e6, 120e6, 2700.0
    ),
    "balsa": Material("Balsa", 3.5e9, 0.2e9, 15e6, 2.0e6, 160.0),
    "pinho": Material("Pinho", 10e9, 0.7e9, 55e6, 6.0e6, 480.0),
    "spruce": Material("Spruce", 11e9, 0.75e9, 60e6, 6.5e6, 430.0),
    "compensado": Material("Compensado aeronáutico", 7e9, 0.6e9, 35e6, 5.0e6, 600.0),
    "depron": Material("Depron / espuma", 0.02e9, 0.008e9, 0.4e6, 0.2e6, 40.0),
}


#: Campos que um material customizado precisa declarar.
REQUIRED_FIELDS = (
    "young_modulus",
    "shear_modulus",
    "tensile_allowable",
    "shear_allowable",
    "density",
)


def describe(material: Material) -> Dict[str, str]:
    """Propriedades em unidades de bancada, para mostrar ao usuário.

    Pascal e kg/m³ são as unidades certas para calcular e as erradas para ler:
    ninguém reconhece 1.3e11 Pa como carbono. Em GPa, MPa e g/cm³ o projetista
    bate o olho e sabe se o número faz sentido.
    """
    return {
        "E [GPa]": f"{material.young_modulus / 1e9:.1f}",
        "G [GPa]": f"{material.shear_modulus / 1e9:.2f}",
        "σ admissível [MPa]": f"{material.tensile_allowable / 1e6:.0f}",
        "τ admissível [MPa]": f"{material.shear_allowable / 1e6:.1f}",
        "densidade [g/cm³]": f"{material.density / 1000.0:.2f}",
    }


def summary_line(material: Material) -> str:
    """Uma linha com as propriedades, para caber ao lado de um seletor."""
    return "  ·  ".join(f"{k} {v}" for k, v in describe(material).items())


def normalize_key(key: str) -> str:
    """Chave canônica de um material: minúscula, sem espaços nas pontas."""
    return str(key).strip().lower()


def resolve_catalog(
    custom: Optional[Mapping[str, Mapping[str, object]]] = None
) -> Dict[str, Material]:
    """Catálogo padrão acrescido dos materiais do usuário.

    Um material customizado com o mesmo nome-chave de um padrão **substitui** o
    padrão. É o comportamento desejado: quem ensaiou o próprio carbono quer que
    o número dele valha em todo lugar, não que conviva com o da tabela.

    Args:
        custom: Materiais do usuário, ``chave -> propriedades``.

    Returns:
        Dicionário novo; o catálogo padrão não é modificado.

    Raises:
        ValueError: Se um material do usuário estiver incompleto ou inválido.
    """
    catalog = dict(MATERIALS)
    for key, data in (custom or {}).items():
        normalized = normalize_key(key)
        if not normalized:
            raise ValueError("Material customizado sem nome.")
        missing = [f for f in REQUIRED_FIELDS if f not in (data or {})]
        if missing:
            raise ValueError(
                f"Material customizado '{key}': faltam as propriedades "
                + ", ".join(missing)
                + "."
            )
        material = Material(
            name=str((data or {}).get("name") or key),
            young_modulus=float(data["young_modulus"]),
            shear_modulus=float(data["shear_modulus"]),
            tensile_allowable=float(data["tensile_allowable"]),
            shear_allowable=float(data["shear_allowable"]),
            density=float(data["density"]),
        )
        material.validate()
        catalog[normalized] = material
    return catalog


def get_material(
    key: str, catalog: Optional[Mapping[str, Material]] = None
) -> Material:
    """Busca um material pelo nome-chave.

    Args:
        key: Nome-chave, sem distinção de maiúsculas.
        catalog: Catálogo a consultar; ``None`` usa só o padrão. Passe o
            resultado de :func:`resolve_catalog` para enxergar os materiais
            do usuário.

    Raises:
        KeyError: Se o material não existir, com a lista do que existe.
    """
    source = catalog if catalog is not None else MATERIALS
    normalized = normalize_key(key)
    if normalized not in source:
        available = ", ".join(sorted(source))
        raise KeyError(
            f"Material '{key}' não está no catálogo. Disponíveis: {available}."
        )
    return source[normalized]

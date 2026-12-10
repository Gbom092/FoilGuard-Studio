"""Importação de planos do XFLR5 (``.xml``).

O XFLR5 grava a aeronave num XML com uma estrutura próxima da usada aqui: cada
superfície é um ``<wing>`` com uma lista de ``<Section>``, e cada seção traz
posição, corda, recuo, diedro, torção e o nome do perfil de cada lado.

Duas diferenças precisam de tradução e são a fonte usual de erro em conversões
feitas na mão:

**Unidades.** O bloco ``<Units>`` declara o fator de conversão para metro, e
projetos de aeromodelo costumam estar em milímetros. Ignorar isso produz uma
aeronave mil vezes maior, o que passa despercebido nos coeficientes — que são
adimensionais — e só aparece como absurdo na carga útil.

**Perfis por lado.** O XFLR5 permite perfis diferentes à esquerda e à direita
da mesma seção. Este modelo assume simetria, então usa o perfil do lado direito
e avisa quando os dois diferem, em vez de escolher em silêncio.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aircraft.geometry import (
    SURFACE_HTAIL,
    SURFACE_VTAIL,
    SURFACE_WING,
    Aircraft,
    Fuselage,
    GeometryError,
    LiftingSurface,
    Section,
)
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Tradução dos tipos de superfície do XFLR5.
TYPE_MAP = {
    "MAINWING": SURFACE_WING,
    "MAINWING2": SURFACE_WING,
    "SECONDWING": SURFACE_WING,
    "ELEVATOR": SURFACE_HTAIL,
    "FIN": SURFACE_VTAIL,
}


class XflrImportError(ValueError):
    """Arquivo do XFLR5 ausente, ilegível ou sem superfícies."""


def import_plane(path: Path | str) -> Tuple[Aircraft, List[str]]:
    """Lê um plano do XFLR5.

    Args:
        path: Caminho do ``.xml`` exportado pelo XFLR5.

    Returns:
        Tupla ``(aeronave, avisos)``.

    Raises:
        XflrImportError: Arquivo inválido ou sem nenhuma superfície.
    """
    file = Path(path)
    if not file.is_file():
        raise XflrImportError(f"Arquivo do XFLR5 não encontrado: {file}")

    try:
        root = ElementTree.parse(file).getroot()
    except ElementTree.ParseError as error:
        raise XflrImportError(f"XML inválido em {file}: {error}") from error

    warnings: List[str] = []
    scale = _length_scale(root, warnings)

    plane = _first(root, "Plane") or root
    name = (_text(plane, "Name") or file.stem).strip()

    surfaces: List[LiftingSurface] = []
    for element in plane.iter():
        if _tag(element) != "wing":
            continue
        surface = _read_surface(element, scale, warnings)
        if surface is not None:
            surfaces.append(surface)

    if not surfaces:
        raise XflrImportError(
            f"Nenhuma superfície encontrada em {file}. O arquivo é um plano "
            "exportado pelo XFLR5?"
        )
    if not any(s.kind == SURFACE_WING for s in surfaces):
        surfaces[0].kind = SURFACE_WING
        warnings.append(
            f"Nenhuma superfície marcada como asa principal; '{surfaces[0].name}' "
            "foi adotada como tal."
        )

    aircraft = Aircraft(name=name, surfaces=surfaces)

    mass = _float(plane, "Mass")
    if mass and mass > 0:
        aircraft.empty_mass_kg = float(mass)

    cg = _read_cg(plane, scale)
    if cg is not None:
        aircraft.cg_x, aircraft.cg_z = cg
    else:
        # Sem CG declarado, adota-se 25 % da corda média — a posição de projeto
        # usual, e um ponto de partida honesto que o usuário deve conferir.
        aircraft.cg_x = 0.25 * aircraft.reference_chord
        warnings.append(
            "O arquivo não traz o CG; adotados 25 % da corda média. Confira "
            "antes de confiar na margem estática."
        )

    if _has_body(plane):
        aircraft.fuselage = Fuselage(
            length=max(0.3, 2.0 * aircraft.reference_chord),
            max_width=max(0.05, 0.4 * aircraft.reference_chord),
        )
        warnings.append(
            "A fuselagem do XFLR5 não é importada em detalhe: foi criada uma "
            "equivalente por coeficientes, com dimensões estimadas. Ajuste-a."
        )

    aircraft.validate()
    return aircraft, warnings


# --------------------------------------------------------------------------- #
# Leitura de superfícies
# --------------------------------------------------------------------------- #


def _read_surface(
    element: ElementTree.Element, scale: float, warnings: List[str]
) -> Optional[LiftingSurface]:
    """Converte um ``<wing>`` do XFLR5 em superfície interna."""
    name = (_text(element, "Name") or "superfície").strip()
    raw_type = (_text(element, "Type") or "").strip().upper()
    kind = TYPE_MAP.get(raw_type, SURFACE_WING)

    is_fin = _bool(element, "isFin")
    if is_fin:
        kind = SURFACE_VTAIL

    symmetric = _bool(element, "Symetric", default=True)

    if kind == SURFACE_VTAIL:
        # O XFLR5 distingue uma deriva única de um **par** de derivas pelos
        # marcadores próprios, e não pelo ``<Symetric>`` — que numa deriva
        # descreve outra coisa (a simetria do perfil em torno do plano dela).
        # Tratar ``Symetric=true`` como espelhamento em ``y`` transformaria
        # duas fins de ponta já declaradas separadamente em quatro; e uma fin
        # única na ponta, em duas sobrepostas.
        double = _bool(element, "isDoubleFin", default=False)
        symmetric_fin = _bool(element, "isSymFin", default=False)
        symmetric = bool(double or symmetric_fin)

    position = _read_vector(element, "Position", scale) or (0.0, 0.0, 0.0)
    tilt = _float(element, "Tilt_angle") or _float(element, "Tilt") or 0.0

    sections: List[Section] = []
    n_chord = 0
    for node in element.iter():
        if _tag(node) != "section":
            continue
        y = (_float(node, "y_position") or 0.0) * scale
        chord = (_float(node, "Chord") or 0.0) * scale
        offset = (_float(node, "xOffset") or 0.0) * scale
        twist = _float(node, "Twist") or 0.0
        dihedral = _float(node, "Dihedral") or 0.0

        left = (_text(node, "Left_Side_FoilName") or "").strip()
        right = (_text(node, "Right_Side_FoilName") or "").strip()
        if left and right and left != right:
            warnings.append(
                f"'{name}', seção y={y:.3f}: perfis diferentes nos dois lados "
                f"('{left}' e '{right}'); adotado o direito."
            )
        airfoil = right or left

        n_chord = max(n_chord, int(_float(node, "x_number_of_panels") or 0))
        sections.append(
            Section(
                y=float(y), chord=float(chord), offset=float(offset),
                twist=float(twist), dihedral=float(dihedral),
                airfoil=_clean_airfoil(airfoil),
            )
        )

    sections = _clean_sections(sections, name, warnings)
    if len(sections) < 2:
        warnings.append(f"'{name}' foi ignorada: menos de duas seções válidas.")
        return None

    n_span = sum(
        int(_float(node, "y_number_of_panels") or 0)
        for node in element.iter()
        if _tag(node) == "section"
    )

    return LiftingSurface(
        name=name,
        kind=kind,
        sections=sections,
        position=position,
        incidence=float(tilt),
        symmetric=bool(symmetric),
        n_span=int(min(60, max(6, n_span or 16))),
        n_chord=int(min(12, max(3, n_chord or 6))),
    )


def _clean_sections(
    sections: List[Section], name: str, warnings: List[str]
) -> List[Section]:
    """Remove seções repetidas e ordena por ``y`` crescente."""
    sections.sort(key=lambda s: s.y)
    cleaned: List[Section] = []
    for section in sections:
        if section.chord <= 0:
            warnings.append(
                f"'{name}': seção em y={section.y:.3f} com corda nula foi descartada."
            )
            continue
        if cleaned and abs(section.y - cleaned[-1].y) < 1e-9:
            warnings.append(
                f"'{name}': duas seções em y={section.y:.3f}; a segunda foi descartada."
            )
            continue
        cleaned.append(section)
    return cleaned


def _clean_airfoil(raw: str) -> str:
    """Normaliza o nome do perfil vindo do XFLR5.

    O XFLR5 guarda nomes como ``NACA 4412`` ou ``E423 (smoothed)``. O programa
    procura o arquivo ``.dat`` correspondente, então o nome é reduzido a algo
    que sobreviva a um sistema de arquivos.
    """
    text = raw.strip()
    for suffix in (".dat", ".DAT"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.strip()


# --------------------------------------------------------------------------- #
# Utilidades de XML
# --------------------------------------------------------------------------- #


def _tag(element: ElementTree.Element) -> str:
    """Nome da etiqueta, sem espaço de nomes e em minúsculas."""
    return element.tag.split("}")[-1].strip().lower()


def _first(root: ElementTree.Element, name: str) -> Optional[ElementTree.Element]:
    """Primeiro descendente com a etiqueta pedida."""
    target = name.lower()
    return next((e for e in root.iter() if _tag(e) == target), None)


def _text(element: ElementTree.Element, name: str) -> Optional[str]:
    """Texto do primeiro filho direto com a etiqueta pedida."""
    target = name.lower()
    for child in element:
        if _tag(child) == target and child.text is not None:
            return child.text
    return None


def _float(element: ElementTree.Element, name: str) -> Optional[float]:
    """Valor numérico de um filho direto."""
    text = _text(element, name)
    if text is None:
        return None
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        return None


def _bool(
    element: ElementTree.Element, name: str, default: Optional[bool] = None
) -> Optional[bool]:
    """Valor booleano de um filho direto."""
    text = _text(element, name)
    if text is None:
        return default
    return text.strip().lower() in ("true", "1", "yes")


def _read_vector(
    element: ElementTree.Element, name: str, scale: float
) -> Optional[Tuple[float, float, float]]:
    """Vetor de três componentes, gravado como ``x, y, z``."""
    text = _text(element, name)
    if text is None:
        return None
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    try:
        values = [float(p.strip()) * scale for p in parts[:3]]
    except ValueError:
        return None
    while len(values) < 3:
        values.append(0.0)
    return float(values[0]), float(values[1]), float(values[2])


def _read_cg(plane: ElementTree.Element, scale: float) -> Optional[Tuple[float, float]]:
    """Posição do CG declarada no bloco de inércia."""
    inertia = _first(plane, "Inertia")
    if inertia is None:
        return None
    x = _float(inertia, "CoG_x")
    z = _float(inertia, "CoG_z")
    if x is None:
        return None
    return float(x) * scale, float(z or 0.0) * scale


def _has_body(plane: ElementTree.Element) -> bool:
    """Indica se o plano declara fuselagem."""
    return bool(_bool(plane, "has_body", default=False))


def _length_scale(root: ElementTree.Element, warnings: List[str]) -> float:
    """Fator de conversão do comprimento para metro.

    O XFLR5 grava o fator no bloco ``<Units>``. Quando ele falta, adota-se
    metro e o usuário é avisado — um projeto em milímetros lido como metros
    passaria silenciosamente pelos coeficientes e só apareceria na carga útil.
    """
    units = _first(root, "Units")
    if units is not None:
        scale = _float(units, "length_unit_to_meter")
        if scale and scale > 0:
            return float(scale)
    warnings.append(
        "O arquivo não declara a unidade de comprimento; assumido metro. "
        "Confira a envergadura no resumo antes de seguir."
    )
    return 1.0

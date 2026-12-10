"""Polares prontas: arquivos de coeficientes usados sem rodar o XFOIL.

Herdado do FoilGuard, cujo fluxo principal era ranquear polares já calculadas
(``coef_<perfil>.txt``). Aqui elas entram no mesmo pipeline de seleção que os
``.dat``: a pasta de seleção pode misturar geometrias e polares, e cada polar
pronta vira uma alternativa do TOPSIS sem custo de XFOIL.

Formatos aceitos
----------------

* Saída do ``PACC`` do XFOIL (cabeçalho com ``alpha CL CD ...``).
* Tabela com cabeçalho ``alpha CL CD [CDp] [CM] ...`` separada por espaço,
  tabulação, vírgula ou ponto e vírgula (os ``coef_*.txt`` do FoilGuard e os
  CSV exportados por esta própria ferramenta em ``outputs/coefficients``).

Um arquivo só é tratado como polar quando o cabeçalho é reconhecido. Um
``.txt`` com coordenadas continua sendo lido como geometria.

O Reynolds de uma polar importada é desconhecido, a não ser que esteja no
nome (``..._Re300000``, ``..._re3e5``) ou no cabeçalho do XFOIL. Sem ele, o
piso físico de arrasto não pode ser aplicado e só os pontos com ``CD <= 0``
são descartados.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger
from xfoil.parser import PolarParseError, parse_polar_text
from xfoil.polar import Polar, sanitize_polar

logger = get_logger(__name__)

#: Extensões examinadas à procura de polares.
POLAR_PATTERNS: Tuple[str, ...] = ("*.txt", "*.csv", "*.pol", "*.polar")

#: Prefixos e sufixos removidos do nome do arquivo para obter o nome do perfil.
_NAME_PREFIXES = ("coef_", "polar_", "coeficientes_")
_NAME_SUFFIXES = ("_coef", "_polar", "_coeficientes")

_RE_IN_NAME = re.compile(r"[_\-\s]re[_\-]?(\d+(?:\.\d+)?(?:e\d+)?)", re.IGNORECASE)
_RE_IN_HEADER = re.compile(
    r"Re\s*=\s*([\d.]+)\s*e\s*([+-]?\d+)", re.IGNORECASE
)

#: Linhas examinadas no início do arquivo para reconhecer o cabeçalho.
_SNIFF_LINES = 60


def profile_name_from_file(path: Path | str) -> str:
    """Nome do perfil a partir do nome do arquivo (sem prefixos de polar)."""
    stem = Path(path).stem
    low = stem.lower()
    for prefix in _NAME_PREFIXES:
        if low.startswith(prefix):
            stem = stem[len(prefix):]
            low = stem.lower()
            break
    for suffix in _NAME_SUFFIXES:
        if low.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem or Path(path).stem


def _normalize_separators(text: str) -> str:
    """Troca vírgula/ponto e vírgula por espaço quando são separadores."""
    lines = text.splitlines()
    head = "\n".join(lines[:_SNIFF_LINES])
    if ";" in head:
        # ``;`` como separador implica vírgula decimal (padrão brasileiro).
        return "\n".join(l.replace(",", ".").replace(";", " ") for l in lines)
    if "," in head and "\t" not in head:
        return "\n".join(l.replace(",", " ") for l in lines)
    return text


def looks_like_polar(path: Path | str) -> bool:
    """``True`` se o arquivo tem um cabeçalho de polar reconhecível."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            head = [next(handle, "") for _ in range(_SNIFF_LINES)]
    except OSError:
        return False
    for line in head:
        tokens = re.split(r"[\s,;]+", line.strip().lower())
        if "alpha" in tokens and "cl" in tokens and "cd" in tokens:
            return True
    return False


def _reynolds_hint(path: Path, text: str) -> Optional[float]:
    """Reynolds declarado no nome do arquivo ou no cabeçalho do XFOIL."""
    match = _RE_IN_HEADER.search(text[:4000])
    if match:
        try:
            return float(match.group(1)) * 10 ** int(match.group(2))
        except ValueError:
            pass
    match = _RE_IN_NAME.search(path.stem)
    if match:
        try:
            value = float(match.group(1))
            return value if value > 1000 else None
        except ValueError:
            pass
    return None


def load_polar_file(path: Path | str, name: Optional[str] = None) -> Polar:
    """Lê uma polar pronta e devolve um :class:`Polar` utilizável pelo pipeline.

    A polar é ordenada por ``alpha``; de ``alpha`` repetidos fica o primeiro
    ponto (mesma regra das polares do XFOIL), e pontos com ``CD <= 0`` são
    descartados.

    Args:
        path: Arquivo da polar.
        name: Nome do perfil; padrão derivado do nome do arquivo.

    Returns:
        Polar com ``metadata["source"] = "importada"``.

    Raises:
        PolarParseError: Se o arquivo não tiver uma polar reconhecível.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    data = parse_polar_text(_normalize_separators(text), origin=str(path))

    merged = {k: np.asarray(v, dtype=float) for k, v in data.items()}
    reynolds = _reynolds_hint(path, text)
    polar = Polar(
        name=name or profile_name_from_file(path),
        data=merged,
        metadata={
            "source": "importada",
            "file": str(path),
            "reynolds": reynolds if reynolds else 0.0,
        },
    )
    if reynolds:
        sanitize_polar(polar)
    if polar.n_points < 3:
        polar.status = "failed"
        polar.messages.append("menos de 3 pontos válidos na polar importada")
    elif polar.validate():
        polar.status = "partial"
    return polar


def split_polar_files(
    folder: Path | str, patterns: Sequence[str] = POLAR_PATTERNS
) -> List[Path]:
    """Arquivos da pasta que são polares (e não geometrias)."""
    folder = Path(folder)
    found: List[Path] = []
    seen: set = set()
    for pattern in patterns:
        for path in sorted(folder.glob(pattern)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if looks_like_polar(path):
                found.append(path)
    return found


def load_polar_folder(
    folder: Path | str,
    taken_names: Sequence[str] = (),
) -> Tuple[Dict[str, Polar], List[Tuple[str, str]]]:
    """Carrega todas as polares prontas de uma pasta.

    Args:
        folder: Pasta de entrada.
        taken_names: Nomes já ocupados por geometrias; uma polar com o mesmo
            nome recebe o sufixo ``(polar)`` para não ser confundida com a
            análise XFOIL do ``.dat`` homônimo.

    Returns:
        Tupla ``(polares por nome, falhas)``.
    """
    taken = {n.lower() for n in taken_names}
    polars: Dict[str, Polar] = {}
    failures: List[Tuple[str, str]] = []
    for path in split_polar_files(folder):
        name = profile_name_from_file(path)
        if name.lower() in taken or name in polars:
            name = f"{name} (polar)"
        try:
            polar = load_polar_file(path, name=name)
        except (PolarParseError, OSError, ValueError, KeyError) as exc:
            failures.append((path.name, f"polar importada ilegível: {exc}"))
            logger.error("Polar %s ilegível: %s", path.name, exc)
            continue
        if polar.status == "failed":
            failures.append((path.name, "; ".join(polar.messages)))
            continue
        polars[name] = polar
        taken.add(name.lower())
    if polars:
        logger.info("%d polar(es) pronta(s) importada(s) de %s", len(polars), Path(folder).name)
    return polars, failures

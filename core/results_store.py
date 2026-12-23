"""Resultados das análises salvos junto com o projeto.

Ao salvar ``projeto.yaml`` o programa grava ``projeto_analises.fgres`` ao lado:
o último resultado de cada aba (o mesmo objeto que a aba mostra), a hora em
que foi calculado, quanto tempo levou e as figuras que a galeria mostrava. Ao
abrir o projeto as abas voltam como estavam depois da execução, sem rodar de
novo.

O arquivo é um ``pickle`` comprimido: só abra arquivos ``.fgres`` seus, como
qualquer arquivo de projeto. Tudo vai num ``pickle`` só para que objetos
compartilhados entre abas (a análise completa que a análise de voo também
usa) voltem como o mesmo objeto. Se algum resultado não puder ser gravado, os
outros são gravados assim mesmo e o nome dele volta em ``skipped``.
"""

from __future__ import annotations

import gzip
import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FORMAT = "foilguard-analises"
VERSION = 1
SUFFIX = ".fgres"


@dataclass
class Entry:
    """Uma análise salva."""

    result: Any
    when: float
    seconds: float = 0.0
    figures: List[str] = field(default_factory=list)
    failures: int = 0
    #: Figuras vivas da interface nova (caminho do PNG → figura serializada).
    live_figures: Dict[str, bytes] = field(default_factory=dict)


def results_path(project_path: Path) -> Path:
    """``pasta/projeto.yaml`` → ``pasta/projeto_analises.fgres``."""
    project_path = Path(project_path)
    return project_path.with_name(project_path.stem + "_analises" + SUFFIX)


def _try_pickle(obj: Any) -> Optional[bytes]:
    try:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # noqa: BLE001 - qualquer objeto que não serializa
        logger.debug("não serializável: %s", exc)
        return None


def save(path: Path, entries: Dict[str, Entry]) -> Tuple[int, List[str]]:
    """Grava as análises; devolve ``(quantas gravadas, abas que não puderam)``."""
    skipped: List[str] = []
    ok = dict(entries)
    payload = {"format": FORMAT, "version": VERSION, "saved_at": time.time(), "entries": ok}
    blob = _try_pickle(payload)
    if blob is None:
        # Descobre qual atrapalha e grava as outras.
        ok = {}
        for attr, entry in entries.items():
            if _try_pickle(entry) is None:
                skipped.append(attr)
            else:
                ok[attr] = entry
        payload["entries"] = ok
        blob = _try_pickle(payload)
        if blob is None:
            return 0, sorted(entries)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as fh:
        fh.write(blob)
    tmp.replace(path)
    return len(ok), skipped


def load(path: Path) -> Dict[str, Entry]:
    """Análises salvas (vazio se o arquivo não existe ou é de outra versão)."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        with gzip.open(path, "rb") as fh:
            payload = pickle.loads(fh.read())
    except Exception as exc:  # noqa: BLE001 - arquivo antigo, de outra versão do código etc.
        logger.warning("Análises salvas não puderam ser lidas (%s): %s", path.name, exc)
        return {}
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        return {}
    entries = payload.get("entries") or {}
    return {k: v for k, v in entries.items() if isinstance(v, Entry)}

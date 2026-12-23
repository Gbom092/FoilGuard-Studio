"""Preferências da interface que valem entre sessões.

Ficam no mesmo arquivo do modo noturno (``~/.foilguard_studio.json``):
tamanho da janela, última aba, últimas pastas, modo avançado, projetos
recentes e se a checagem de ambiente já foi mostrada.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

#: Arquivo das preferências (o mesmo do tema da interface clássica).
PREFS_FILE = Path.home() / ".foilguard_studio.json"


def _read() -> dict:
    try:
        return json.loads(PREFS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def get(key: str, default: Any = None) -> Any:
    return _read().get(key, default)


def set(key: str, value: Any) -> None:  # noqa: A001 - nome curto de propósito
    data = _read()
    data[key] = value
    try:
        PREFS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def remember_folder(kind: str, path: str | Path) -> None:
    """Guarda a última pasta usada num tipo de diálogo (``perfis``, ``projeto``…)."""
    folders = dict(get("folders", {}) or {})
    folders[kind] = str(path)
    set("folders", folders)


def last_folder(kind: str, default: str = "") -> str:
    path = (get("folders", {}) or {}).get(kind, "")
    return path if path and Path(path).exists() else default


def add_recent_project(path: str | Path, limit: int = 8) -> List[str]:
    items = [str(path)] + [p for p in (get("recent_projects", []) or []) if p != str(path)]
    items = [p for p in items if Path(p).is_file()][:limit]
    set("recent_projects", items)
    return items


def recent_projects() -> List[str]:
    return [p for p in (get("recent_projects", []) or []) if Path(p).is_file()]

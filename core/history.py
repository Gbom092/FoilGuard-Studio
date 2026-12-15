"""Histórico de execuções: o que rodou, com que configuração e o que saiu.

Cada execução bem-sucedida grava em ``outputs/historico/``:

* ``<carimbo>_<aba>.json`` com aba, hora, duração, perfil ativo, resumo em
  linguagem simples, números-chave e caminho do relatório;
* ``<carimbo>_<aba>.yaml`` com a configuração usada, para restaurar ou
  comparar.

O histórico é só leitura para o programa: apagar a pasta não quebra nada.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import AppConfig


@dataclass
class RunRecord:
    tab: str
    title: str
    started: float
    seconds: float
    summary: str
    numbers: Dict[str, float] = field(default_factory=dict)
    active_airfoil: str = ""
    project: str = ""
    report: str = ""
    config_file: str = ""
    path: str = ""
    #: Cópias das tabelas (CSV) desta execução, para comparar curvas depois.
    tables: List[str] = field(default_factory=list)

    @property
    def when(self) -> str:
        return time.strftime("%d/%m %H:%M", time.localtime(self.started))


def folder(outputs_dir: str | Path) -> Path:
    return Path(outputs_dir) / "historico"


def record(config: AppConfig, tab: str, title: str, started: float, seconds: float, summary: str,
           numbers: Dict[str, float], report: Optional[str | Path] = None,
           tables: Optional[List[str | Path]] = None) -> Optional[RunRecord]:
    """Grava uma execução. Falhas de disco não interrompem nada (devolve ``None``)."""
    root = folder(config.runtime.outputs_dir)
    try:
        root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started))
        base = root / f"{stamp}_{tab}"
        k = 1
        while base.with_suffix(".json").exists():
            base = root / f"{stamp}_{tab}_{k}"
            k += 1
        cfg_path = config.save(base.with_suffix(".yaml"))
        # As tabelas são regravadas a cada execução com o mesmo nome: guarda
        # uma cópia, senão duas execuções comparariam o mesmo arquivo.
        kept: List[str] = []
        csvs = [Path(t) for t in (tables or []) if str(t).lower().endswith(".csv")]
        if csvs:
            import shutil

            tdir = Path(str(base) + "_tabelas")
            tdir.mkdir(parents=True, exist_ok=True)
            for src in csvs[:12]:
                try:
                    if src.is_file() and src.stat().st_size < 5_000_000:
                        dst = tdir / src.name
                        shutil.copy2(src, dst)
                        kept.append(str(dst))
                except OSError:
                    continue
        rec = RunRecord(tab=tab, title=title, started=started, seconds=seconds, summary=summary,
                        numbers={k: float(v) for k, v in numbers.items()},
                        active_airfoil=config.project.active_airfoil, project=config.project.name,
                        report=str(report or ""), config_file=str(cfg_path),
                        path=str(base.with_suffix(".json")), tables=kept)
        Path(rec.path).write_text(json.dumps(asdict(rec), indent=2, ensure_ascii=False, allow_nan=True),
                                  encoding="utf-8")
        return rec
    except (OSError, ValueError, TypeError):
        return None


def load_all(outputs_dir: str | Path) -> List[RunRecord]:
    """Execuções gravadas, da mais recente para a mais antiga."""
    out = []
    for path in folder(outputs_dir).glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["path"] = str(path)
            out.append(RunRecord(**{k: v for k, v in data.items() if k in RunRecord.__dataclass_fields__}))
        except (OSError, ValueError, TypeError):
            continue
    out.sort(key=lambda r: r.started, reverse=True)
    return out


def config_diff(a: AppConfig, b: AppConfig, limit: int = 60) -> List[tuple]:
    """Campos que diferem entre duas configurações: ``[(caminho, valor A, valor B)]``."""
    rows: List[tuple] = []

    def walk(x: Any, y: Any, prefix: str) -> None:
        if len(rows) >= limit:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y), key=str):
                walk(x.get(key), y.get(key), f"{prefix}.{key}" if prefix else str(key))
        elif x != y:
            rows.append((prefix, x, y))

    walk(a.to_dict(), b.to_dict(), "")
    return [r for r in rows if not r[0].startswith(("project.notes",))]

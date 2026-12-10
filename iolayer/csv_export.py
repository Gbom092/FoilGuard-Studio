"""Exportação de tabelas para CSV e Excel, com metadados preservados.

Todos os arquivos de coeficientes carregam um bloco de metadados em linhas de
comentário (``#``) no CSV e em uma aba própria no XLSX, para que qualquer
resultado possa ser rastreado até os parâmetros exatos que o geraram.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from core.logging_setup import get_logger
from iolayer.file_manager import safe_filename
from xfoil.polar import Polar

logger = get_logger(__name__)

#: Ordem preferencial das colunas nos arquivos de coeficientes.
COEFFICIENT_COLUMN_ORDER = [
    "alpha", "CL", "CD", "CDp", "CM", "CL_CD", "Top_Xtr", "Bot_Xtr",
]


def polar_to_dataframe(polar: Polar) -> pd.DataFrame:
    """Converte uma polar em ``DataFrame`` com as colunas ordenadas."""
    table = polar.as_table()
    frame = pd.DataFrame({k: np.asarray(v) for k, v in table.items()})
    ordered = [c for c in COEFFICIENT_COLUMN_ORDER if c in frame.columns]
    remaining = [c for c in frame.columns if c not in ordered]
    return frame[ordered + remaining]


def save_coefficients(
    polar: Polar,
    destination: Path | str,
    fmt: str = "csv",
    suffix: str = "_coef",
) -> Path:
    """Grava os coeficientes de um perfil com os metadados da análise.

    Args:
        polar: Polar a exportar.
        destination: Pasta de destino.
        fmt: ``csv``, ``xlsx`` ou ``both``.
        suffix: Sufixo do nome (``perfil_coef.csv`` por padrão).

    Returns:
        Caminho do arquivo principal escrito.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{safe_filename(polar.name)}{suffix}"
    frame = polar_to_dataframe(polar)
    metadata = _metadata_with_status(polar)

    primary: Optional[Path] = None

    if fmt in ("csv", "both"):
        path = folder / f"{stem}.csv"
        lines = [f"# {key}: {value}" for key, value in metadata.items()]
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("\n".join(lines) + "\n")
            frame.to_csv(handle, index=False, float_format="%.8g")
        primary = primary or path

    if fmt in ("xlsx", "both"):
        path = folder / f"{stem}.xlsx"
        meta_frame = pd.DataFrame(
            {"parametro": list(metadata.keys()), "valor": [str(v) for v in metadata.values()]}
        )
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            frame.to_excel(writer, sheet_name="coeficientes", index=False)
            meta_frame.to_excel(writer, sheet_name="metadados", index=False)
        primary = primary or path

    if primary is None:
        raise ValueError(f"Formato de exportação desconhecido: {fmt}")

    logger.debug("Coeficientes de %s salvos em %s.", polar.name, primary.name)
    return primary


def _metadata_with_status(polar: Polar) -> Dict[str, Any]:
    """Metadados completos, incluindo o estado da análise."""
    metadata: Dict[str, Any] = dict(polar.metadata)
    metadata.setdefault("profile", polar.name)
    metadata["status"] = polar.status
    metadata["n_points"] = polar.n_points
    metadata["exported_at"] = datetime.now().isoformat(timespec="seconds")
    if polar.messages:
        metadata["messages"] = " | ".join(polar.messages)
    return metadata


def save_table(
    rows: Sequence[Mapping[str, Any]],
    destination: Path | str,
    stem: str,
    formats: Sequence[str] = ("csv", "xlsx"),
    extra_sheets: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
) -> List[Path]:
    """Grava uma tabela genérica em CSV e/ou Excel.

    Args:
        rows: Registros a exportar.
        destination: Pasta de destino.
        stem: Nome do arquivo, sem extensão.
        formats: Formatos desejados.
        extra_sheets: Abas adicionais no XLSX (``nome -> registros``).

    Returns:
        Lista de arquivos escritos.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    written: List[Path] = []

    if "csv" in formats:
        path = folder / f"{stem}.csv"
        frame.to_csv(path, index=False, float_format="%.8g")
        written.append(path)

    if "xlsx" in formats:
        path = folder / f"{stem}.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            frame.to_excel(writer, sheet_name="principal", index=False)
            for name, sheet_rows in (extra_sheets or {}).items():
                pd.DataFrame(list(sheet_rows)).to_excel(
                    writer, sheet_name=str(name)[:31], index=False
                )
        written.append(path)

    logger.info("Tabela '%s' exportada (%d linhas).", stem, len(frame))
    return written


def save_comparison_table(
    metrics_by_profile: Mapping[str, Mapping[str, float]],
    profiles: Sequence[str],
    metrics: Sequence[str],
    destination: Path | str,
    stem: str = "comparison",
    scores: Optional[Mapping[str, float]] = None,
) -> List[Path]:
    """Exporta a tabela de comparação direta entre perfis selecionados.

    O layout é **transposto** em relação às demais tabelas — métricas nas linhas
    e perfis nas colunas — reproduzindo o formato de comparação pedido.

    Args:
        metrics_by_profile: Métricas de todos os perfis.
        profiles: Perfis a comparar (colunas).
        metrics: Métricas a exibir (linhas).
        destination: Pasta de destino.
        stem: Nome do arquivo.
        scores: Scores TOPSIS opcionais, acrescentados como última linha.

    Returns:
        Arquivos escritos.
    """
    data: Dict[str, List[float]] = {}
    for profile in profiles:
        source = metrics_by_profile.get(profile, {})
        data[profile] = [float(source.get(m, float("nan"))) for m in metrics]

    frame = pd.DataFrame(data, index=list(metrics))
    if scores:
        frame.loc["TOPSIS"] = [float(scores.get(p, float("nan"))) for p in profiles]
    frame.index.name = "metrica"

    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    written = [folder / f"{stem}.csv"]
    frame.to_csv(written[0], float_format="%.6g")

    path = folder / f"{stem}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="comparacao")
    written.append(path)
    return written


def format_comparison_text(
    metrics_by_profile: Mapping[str, Mapping[str, float]],
    profiles: Sequence[str],
    metrics: Sequence[str],
    scores: Optional[Mapping[str, float]] = None,
    width: int = 12,
) -> str:
    """Renderiza a comparação como texto alinhado (usado na GUI).

    Args:
        metrics_by_profile: Métricas dos perfis.
        profiles: Perfis a comparar.
        metrics: Métricas a exibir.
        scores: Scores TOPSIS opcionais.
        width: Largura de cada coluna.

    Returns:
        Texto formatado em colunas.
    """
    header = " " * 18 + "".join(f"{p[:width - 1]:>{width}}" for p in profiles)
    lines = [header]
    for metric in metrics:
        row = f"{metric:<18}"
        for profile in profiles:
            value = metrics_by_profile.get(profile, {}).get(metric, float("nan"))
            row += f"{value:>{width}.4g}" if np.isfinite(value) else f"{'n/d':>{width}}"
        lines.append(row)
    if scores:
        row = f"{'TOPSIS':<18}"
        for profile in profiles:
            row += f"{scores.get(profile, float('nan')):>{width}.4f}"
        lines.append(row)
    return "\n".join(lines)

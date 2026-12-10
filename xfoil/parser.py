"""Leitura dos arquivos de polar produzidos pelo XFOIL e diagnóstico do stdout.

O XFOIL grava a polar com um cabeçalho fixo terminado por uma linha de traços;
as colunas usuais no modo viscoso são::

    alpha  CL  CD  CDp  CM  Top_Xtr  Bot_Xtr

Alguns builds acrescentam ``Top_Itr``/``Bot_Itr``. O parser aqui é posicional
com base na linha de nomes, e não em índices fixos, para tolerar essas variações.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Mapeia os nomes de coluna do XFOIL para os nomes canônicos internos.
_COLUMN_ALIASES: Dict[str, str] = {
    "alpha": "alpha",
    "a": "alpha",
    "cl": "CL",
    "cd": "CD",
    "cdp": "CDp",
    "cm": "CM",
    "top_xtr": "Top_Xtr",
    "bot_xtr": "Bot_Xtr",
    "top_itr": "Top_Itr",
    "bot_itr": "Bot_Itr",
}

#: Padrões que indicam falha explícita no stdout do XFOIL.
_FAILURE_PATTERNS = (
    (re.compile(r"VISCAL:\s+Convergence failed", re.I), "convergência viscosa falhou"),
    (re.compile(r"MRCHUE:\s+Inverse mode", re.I), "separação forte (MRCHUE inverso)"),
    (re.compile(r"Type\s+return\s+to\s+continue", re.I), "XFOIL aguardando interação"),
    (re.compile(r"ERROR", re.I), "erro reportado pelo XFOIL"),
    (re.compile(r"Cannot open", re.I), "arquivo não pôde ser aberto"),
)

_NOT_CONVERGED = re.compile(r"Convergence failed|VISCAL:\s+Convergence failed", re.I)


class PolarParseError(ValueError):
    """Falha ao interpretar um arquivo de polar."""


@dataclass
class XfoilDiagnostics:
    """Diagnóstico extraído do stdout do XFOIL.

    Attributes:
        converged_points: Número de pontos que convergiram.
        failed_points: Número de pontos que não convergiram.
        messages: Mensagens de erro/aviso reconhecidas.
        raw_tail: Últimas linhas do stdout (para o log individual).
    """

    converged_points: int = 0
    failed_points: int = 0
    messages: List[str] = field(default_factory=list)
    raw_tail: str = ""

    @property
    def has_errors(self) -> bool:
        """``True`` se alguma mensagem de erro foi reconhecida."""
        return bool(self.messages)


def diagnose_stdout(stdout: str, tail_lines: int = 60) -> XfoilDiagnostics:
    """Analisa o stdout do XFOIL em busca de erros e falhas de convergência.

    Args:
        stdout: Texto completo capturado do processo.
        tail_lines: Quantidade de linhas finais preservadas em ``raw_tail``.

    Returns:
        :class:`XfoilDiagnostics`.
    """
    diag = XfoilDiagnostics()
    if not stdout:
        diag.messages.append("stdout vazio: XFOIL pode não ter executado")
        return diag

    diag.failed_points = len(_NOT_CONVERGED.findall(stdout))
    for pattern, message in _FAILURE_PATTERNS:
        if pattern.search(stdout) and message not in diag.messages:
            # 'convergência viscosa falhou' é contabilizada por ponto, não é
            # um erro fatal: só vira mensagem se ocorrer.
            diag.messages.append(message)

    lines = stdout.splitlines()
    diag.raw_tail = "\n".join(lines[-tail_lines:])
    return diag


def parse_polar_file(path: Path | str) -> Dict[str, np.ndarray]:
    """Lê um arquivo de polar do XFOIL.

    Args:
        path: Caminho do arquivo gerado por ``PACC``.

    Returns:
        Dicionário coluna canônica -> array numpy.

    Raises:
        PolarParseError: Arquivo ausente, sem cabeçalho reconhecível ou sem dados.
    """
    path = Path(path)
    if not path.is_file():
        raise PolarParseError(f"Arquivo de polar não encontrado: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_polar_text(text, origin=str(path))


def parse_polar_text(text: str, origin: str = "<memória>") -> Dict[str, np.ndarray]:
    """Interpreta o conteúdo textual de uma polar do XFOIL.

    Args:
        text: Conteúdo do arquivo.
        origin: Identificação usada nas mensagens de erro.

    Returns:
        Dicionário coluna -> array.

    Raises:
        PolarParseError: Se nenhuma linha numérica válida for encontrada.
    """
    lines = text.splitlines()
    header_idx: Optional[int] = None
    columns: List[str] = []

    for i, line in enumerate(lines):
        low = line.lower()
        if "alpha" in low and "cl" in low and "cd" in low:
            tokens = re.split(r"\s{1,}", line.strip())
            mapped = [
                _COLUMN_ALIASES.get(tok.strip().lower().replace(".", ""), None)
                for tok in tokens
            ]
            if mapped.count("alpha") == 1 and "CL" in mapped and "CD" in mapped:
                columns = [m if m else f"col{j}" for j, m in enumerate(mapped)]
                header_idx = i
                break

    if header_idx is None:
        raise PolarParseError(f"{origin}: cabeçalho de polar não reconhecido.")

    rows: List[List[float]] = []
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped or set(stripped) <= set("- "):
            continue
        parts = stripped.split()
        try:
            values = [float(p) for p in parts]
        except ValueError:
            continue
        if len(values) >= 3:
            rows.append(values)

    if not rows:
        raise PolarParseError(f"{origin}: nenhuma linha de dados válida.")

    width = min(len(columns), min(len(r) for r in rows))
    array = np.array([r[:width] for r in rows], dtype=float)
    data: Dict[str, np.ndarray] = {}
    for j in range(width):
        name = columns[j]
        if name.startswith("col"):
            continue
        data[name] = array[:, j]

    if "alpha" not in data or "CL" not in data or "CD" not in data:
        raise PolarParseError(f"{origin}: colunas alpha/CL/CD ausentes.")

    # Sanitização: remove linhas com NaN ou CD não físico.
    mask = np.isfinite(data["alpha"]) & np.isfinite(data["CL"]) & np.isfinite(data["CD"])
    mask &= data["CD"] > 0.0
    n_dropped = int((~mask).sum())
    if n_dropped:
        logger.debug("%s: %d ponto(s) descartado(s) na sanitização.", origin, n_dropped)
    for key in list(data):
        data[key] = data[key][mask]

    if len(data["alpha"]) == 0:
        raise PolarParseError(f"{origin}: todos os pontos foram descartados.")

    # Ordena por alpha e remove duplicatas (varredura bidirecional pode repetir).
    order = np.argsort(data["alpha"], kind="stable")
    for key in list(data):
        data[key] = data[key][order]
    _, unique_idx = np.unique(np.round(data["alpha"], 6), return_index=True)
    for key in list(data):
        data[key] = data[key][np.sort(unique_idx)]

    if "CM" not in data:
        logger.warning("%s: coluna CM ausente; preenchida com NaN.", origin)
        data["CM"] = np.full_like(data["alpha"], np.nan)

    return data

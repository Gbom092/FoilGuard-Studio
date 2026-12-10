"""Configuração central de logging.

Fornece:

* um logger raiz ``aero`` com saída para console e arquivo rotativo;
* :func:`get_logger` para os módulos;
* :class:`ListHandler`, usado pela GUI para exibir o log em tempo real sem
  acoplar a interface ao sistema de logging.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Callable, List, Optional

ROOT_LOGGER_NAME = "aero"

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


class CallbackHandler(logging.Handler):
    """Handler que encaminha registros formatados para um callable.

    Usado pela GUI para alimentar a caixa de log e a barra de progresso.
    """

    def __init__(self, callback: Callable[[str, str], None], level: int = logging.INFO):
        super().__init__(level)
        self._callback = callback
        self.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        try:
            self._callback(record.levelname, self.format(record))
        except Exception:  # pragma: no cover - a GUI nunca deve derrubar o log
            self.handleError(record)


class ListHandler(logging.Handler):
    """Acumula mensagens em memória (útil em testes e relatórios)."""

    def __init__(self, level: int = logging.INFO):
        super().__init__(level)
        self.records: List[str] = []
        self.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        self.records.append(self.format(record))


def setup_logging(
    log_dir: Optional[Path | str] = None,
    level: str = "INFO",
    filename: str = "aero_profile_tool.log",
    console: bool = True,
) -> logging.Logger:
    """Inicializa o logger raiz da aplicação (idempotente).

    Args:
        log_dir: Diretório onde gravar o arquivo de log. ``None`` desativa o
            handler de arquivo.
        level: Nível textual (``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``).
        filename: Nome do arquivo de log.
        console: Se ``True``, adiciona saída para ``stderr``.

    Returns:
        O logger raiz configurado.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    logger.setLevel(numeric)
    logger.propagate = False

    # Remove handlers antigos para permitir reconfiguração (GUI, testes).
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        stream.setLevel(numeric)
        logger.addHandler(stream)

    if log_dir is not None:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            path / filename, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger filho do logger raiz da aplicação."""
    if name.startswith(ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def write_profile_log(log_dir: Path | str, profile: str, content: str) -> Path:
    """Grava o log individual de um perfil (stdout bruto do XFOIL, por exemplo).

    Args:
        log_dir: Diretório de destino.
        profile: Nome do perfil (usado no nome do arquivo).
        content: Conteúdo textual.

    Returns:
        Caminho do arquivo escrito.
    """
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in profile)
    path = directory / f"{safe}.log"
    path.write_text(content, encoding="utf-8", errors="replace")
    return path

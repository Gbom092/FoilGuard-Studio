"""Execução das análises em segundo plano para a interface PySide6.

O cálculo roda numa ``threading.Thread`` (como na interface Tkinter); os
eventos voltam por uma fila drenada por um ``QTimer`` na thread da interface,
porque widgets Qt só podem ser tocados nela. Os sinais dão o mesmo que o
``BaseTab`` do Tkinter: log, etapa, progresso, fim, cancelado e erro.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QTimer, Signal

from core.config import AppConfig
from core.logging_setup import ROOT_LOGGER_NAME, CallbackHandler
from pipelines.context import PipelineCancelled, ProgressReporter, RunContext, build_context


class Job(QObject):
    log = Signal(str, str)                 # nível, mensagem
    stage = Signal(str)
    progress = Signal(int, int, str, str)  # feitos, total, item, estado
    elapsed = Signal(float)
    done = Signal(object)
    cancelled = Signal(str)
    failed = Signal(str, str)              # mensagem, traceback
    finished = Signal()                    # sempre, depois de done/cancelled/failed

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._started = 0.0
        #: Opcional: ``observer(evento, dados)`` chamado na thread do cálculo
        #: (a otimização usa para mostrar o perfil e os gráficos ao vivo).
        self.observer: Optional[Callable[[str, dict], None]] = None
        #: Figuras da última execução (caminho do PNG → figura serializada).
        self.figures: dict = {}
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, config: AppConfig, evaluator: str, execute: Callable[[RunContext], Any]) -> None:
        if self.running:
            raise RuntimeError("Já existe uma execução em andamento.")
        self._cancel.clear()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._worker, args=(config, evaluator, execute), daemon=True,
                                        name="pipeline-qt")
        self._thread.start()
        self.timer.start()

    def cancel(self) -> None:
        self._cancel.set()
        self._queue.put(("log", "WARNING", "Cancelamento solicitado: encerrando as análises em andamento."))

    def _worker(self, config: AppConfig, evaluator: str, execute: Callable[[RunContext], Any]) -> None:
        handler = CallbackHandler(lambda level, message: self._queue.put(("log", level, message)))
        root = logging.getLogger(ROOT_LOGGER_NAME)
        root.addHandler(handler)
        try:
            reporter = ProgressReporter(
                on_stage=lambda name: self._queue.put(("stage", name)),
                on_progress=lambda d, t, i, s: self._queue.put(("progress", d, t, i, s)),
                on_message=lambda text: self._queue.put(("log", "INFO", text)),
                should_cancel=self._cancel.is_set,
            )
            if self.observer is not None:
                reporter.observe = self.observer
            context = build_context(config, reporter, evaluator=evaluator)
            from gui_qt.live_figures import capture

            # Figuras salvas pela análise ficam vivas para a tela.
            with capture() as figures:
                result = execute(context)
            self.figures = dict(figures)
            self._queue.put(("done", result))
        except PipelineCancelled as exc:
            self._queue.put(("cancelled", str(exc)))
        except Exception as exc:  # noqa: BLE001 - a interface nunca deve morrer
            self._queue.put(("error", str(exc), traceback.format_exc()))
        finally:
            root.removeHandler(handler)

    def _poll(self) -> None:
        try:
            while True:
                event = self._queue.get_nowait()
                kind = event[0]
                if kind == "log":
                    self.log.emit(event[1], event[2])
                elif kind == "stage":
                    self.stage.emit(event[1])
                elif kind == "progress":
                    self.progress.emit(int(event[1] or 0), int(event[2] or 0), str(event[3] or ""),
                                       str(event[4] or ""))
                elif kind in ("done", "cancelled", "error"):
                    self.timer.stop()
                    if kind == "done":
                        self.done.emit(event[1])
                    elif kind == "cancelled":
                        self.cancelled.emit(event[1])
                    else:
                        self.failed.emit(event[1], event[2])
                    self.finished.emit()
                    return
        except queue.Empty:
            pass
        if self.running:
            self.elapsed.emit(time.perf_counter() - self._started)

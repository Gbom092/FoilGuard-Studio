"""Abertura: o vídeo do logo como tela de carregamento.

Enquanto o vídeo passa, os módulos pesados (matplotlib, pipelines, a janela
principal) são importados numa thread. Quando ele acaba, o último quadro fica
parado na tela com uma barra que segue o que já carregou: os módulos e depois
cada página da janela principal. Clique ou Esc pulam o vídeo. Sem suporte a
vídeo no computador, mostra só o último quadro com a barra.
"""

from __future__ import annotations

import importlib
import sys
import threading
from typing import Callable, Optional

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QStackedLayout, QWidget

from gui_qt.theme import ASSETS

INTRO = ASSETS / "intro.mp4"
#: Último quadro do vídeo (refaça se trocar o vídeo).
LAST_FRAME = ASSETS / "intro_end.png"
HEAVY_MODULES = ("numpy", "matplotlib", "matplotlib.backends.backend_qtagg", "pandas", "scipy.optimize",
                 "aircraft.analysis", "pipelines.selection", "pipelines.aircraft", "gui_qt.pages.selection",
                 "gui_qt.pages.openfoam", "gui_qt.main_window")
#: Fração da barra gasta com os módulos; o resto são as páginas da janela.
MODULES_SHARE = 0.45


class LastFrame(QWidget):
    """O último quadro do vídeo, com a barra de carregamento embaixo."""

    def __init__(self) -> None:
        super().__init__()
        self.pix = QPixmap(str(LAST_FRAME if LAST_FRAME.is_file() else ASSETS / "logo_full_color.png"))
        self.value = 0.0
        self.text = "Carregando…"

    def paintEvent(self, _event) -> None:  # noqa: N802 - nome do Qt
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        if not self.pix.isNull():
            k = min(w / self.pix.width(), h / self.pix.height())
            pw, ph = self.pix.width() * k, self.pix.height() * k
            p.drawPixmap(QRectF((w - pw) / 2, (h - ph) / 2, pw, ph), self.pix, QRectF(self.pix.rect()))
        bw, bh = 0.46 * w, max(5.0, 0.011 * h)
        x, y = (w - bw) / 2, 0.86 * h
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#DDE3EA"))
        p.drawRoundedRect(QRectF(x, y, bw, bh), bh / 2, bh / 2)
        p.setBrush(QColor("#111827"))
        p.drawRoundedRect(QRectF(x, y, max(bw * self.value, bh), bh), bh / 2, bh / 2)
        f = QFont(self.font())
        f.setPixelSize(max(int(0.026 * h), 11))
        p.setFont(f)
        p.setPen(QColor("#4B5563"))
        p.drawText(QRectF(x, y + bh + 0.012 * h, bw, 0.06 * h), Qt.AlignLeft | Qt.AlignTop, self.text)
        p.drawText(QRectF(x, y + bh + 0.012 * h, bw, 0.06 * h), Qt.AlignRight | Qt.AlignTop, f"{100 * self.value:.0f} %")


class Splash(QWidget):
    def __init__(self, on_ready: Callable[..., None], sound: bool = True) -> None:
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
        self.on_ready = on_ready
        self.setStyleSheet("background: #FFFFFF;")
        self.setCursor(Qt.PointingHandCursor)
        screen = QGuiApplication.primaryScreen().availableGeometry()
        width = min(1024, int(screen.width() * 0.55))
        self.resize(QSize(width, int(width * 9 / 16)))
        self.move(screen.center() - self.rect().center())
        self._video_over = False
        self._loaded = False
        self._closed = False
        self.error: Optional[BaseException] = None
        self.player = None

        stack = QStackedLayout(self)
        stack.setContentsMargins(0, 0, 0, 0)
        self.still = LastFrame()
        self._modules = 0
        stack.addWidget(self.still)
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget

            if not INTRO.is_file():
                raise FileNotFoundError(INTRO)
            self.video = QVideoWidget()
            self.video.setAspectRatioMode(Qt.KeepAspectRatio)
            self.video.setStyleSheet("background: #FFFFFF;")
            stack.addWidget(self.video)
            stack.setCurrentWidget(self.video)
            self.audio = QAudioOutput(self)
            self.audio.setVolume(0.6 if sound else 0.0)
            self.audio.setMuted(not sound)
            self.player = QMediaPlayer(self)
            self.player.setAudioOutput(self.audio)
            self.player.setVideoOutput(self.video)
            self.player.setSource(QUrl.fromLocalFile(str(INTRO)))
            self.player.mediaStatusChanged.connect(self._status)
            self.player.errorOccurred.connect(lambda *_: self._still_for(600))
        except Exception:  # noqa: BLE001 - sem multimídia: logo parado
            self.player = None
        # Garantia: nunca fica presa na abertura.
        QTimer.singleShot(12000, self._freeze)

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self.show()
        threading.Thread(target=self._load, daemon=True, name="carga").start()
        if self.player is not None:
            self.player.play()
        else:
            self._still_for(600)
        self._watch = QTimer(self)
        self._watch.timeout.connect(self._check)
        self._watch.start(20)

    def _load(self) -> None:
        try:
            for name in HEAVY_MODULES:
                importlib.import_module(name)
                self._modules += 1
        except BaseException as exc:  # noqa: BLE001 - o erro aparece ao abrir a janela
            self.error = exc
        self._loaded = True

    def _status(self, status) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        if status == QMediaPlayer.EndOfMedia:
            self._freeze()
        elif status == QMediaPlayer.InvalidMedia:
            self._still_for(600)

    def _still_for(self, ms: int) -> None:
        self.layout().setCurrentWidget(self.still)
        QTimer.singleShot(ms, self._freeze)

    def _freeze(self) -> None:
        """Troca o vídeo pelo último quadro parado (o player apaga a imagem ao terminar)."""
        self.layout().setCurrentWidget(self.still)
        self._video_over = True

    def _check(self) -> None:
        if self._closed:
            return
        if not self._video_over and self.player is not None:
            # Um pouco antes do fim: depois dele a tela do vídeo já está preta.
            length = self.player.duration()
            if length > 0 and self.player.position() >= length - 120:
                self._freeze()
        goal = MODULES_SHARE * self._modules / len(HEAVY_MODULES)
        if goal > self.still.value:
            self.still.value = min(goal, self.still.value + 0.02)
            self.still.update()
        if self._video_over and self._loaded:
            self._finish()

    def progress(self, done: int, total: int, text: str) -> None:
        """Páginas prontas. A montagem da janela ocupa a thread da interface, então
        a barra é desenhada na hora, sem passar pelo laço de eventos."""
        self.still.value = MODULES_SHARE + (1.0 - MODULES_SHARE) * done / max(total, 1)
        self.still.text = f"Abrindo: {text}" if text else "Pronto"
        self.still.repaint()
        if sys.platform.startswith("win"):
            try:  # sem isto o Windows marca a tela como "não respondendo"
                import ctypes
                from ctypes import wintypes

                ctypes.windll.user32.PeekMessageW(ctypes.byref(wintypes.MSG()), None, 0, 0, 0)
            except Exception:  # noqa: BLE001
                pass

    def skip(self) -> None:
        if self.player is not None:
            self.player.stop()
        self._freeze()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - nome do Qt
        self.skip()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key_Escape, Qt.Key_Space, Qt.Key_Return):
            self.skip()

    def _finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._watch.stop()
        if self.player is not None:
            self.player.stop()
        try:
            self.on_ready(self.progress)
        finally:
            self.close()

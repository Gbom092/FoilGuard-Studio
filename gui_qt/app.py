"""Ponto de entrada da interface PySide6: abertura em vídeo e janela principal."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None, config_path: Optional[Path | str] = None) -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from gui import prefs
    from gui_qt.theme import ASSETS

    if sys.platform.startswith("win"):
        try:  # ícone próprio na barra de tarefas do Windows (não o do Python)
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FoilGuard.Studio")
        except Exception:  # noqa: BLE001
            pass
    # O Qt despeja os detalhes do vídeo da abertura no terminal; ficam só os erros.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false")
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(list(argv or sys.argv))
    app.setApplicationName("FoilGuard Studio")
    app.setOrganizationName("FoilGuard")
    app.setWindowIcon(QIcon(str(ASSETS / "icon.ico" if sys.platform.startswith("win") else ASSETS / "icon.png")))
    app.setStyle("Fusion")
    holder = {}

    def open_main(progress=None) -> None:
        from gui_qt.main_window import MainWindow

        window = MainWindow(config_path, progress=progress)
        holder["window"] = window
        window.showMaximized()

    if prefs.get("qt_intro", True):
        from gui_qt.splash import Splash

        splash = Splash(open_main, sound=bool(prefs.get("qt_intro_sound", True)))
        holder["splash"] = splash
        splash.start()
    else:
        open_main()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

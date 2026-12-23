"""Gráficos "de verdade" na interface: as figuras das análises, vivas.

As análises desenham com o matplotlib e salvam PNG para o relatório. Enquanto
uma análise roda pela interface nova, cada figura salva também é guardada
(serializada, antes de ser fechada); a página as reabre como figuras do
matplotlib, com as cores do tema, nítidas em qualquer tamanho e com zoom.
Assim os gráficos da tela são gerados na hora pelo mesmo código do relatório,
sem cada página precisar saber como cada figura é feita.

Só a thread da análise que pediu a captura é observada; o resto do programa
salva figuras normalmente.
"""

from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Dict, Optional

_local = threading.local()
_installed = False
_lock = threading.Lock()


def _install() -> None:
    global _installed
    with _lock:
        if _installed:
            return
        from matplotlib.figure import Figure

        original = Figure.savefig

        def savefig(self, fname, *args, **kwargs):
            store: Optional[Dict[str, bytes]] = getattr(_local, "store", None)
            if store is not None and isinstance(fname, (str, Path)):
                try:
                    store[str(Path(fname).resolve())] = pickle.dumps(self)
                except Exception:  # noqa: BLE001 - figura que não serializa fica só como PNG
                    pass
            return original(self, fname, *args, **kwargs)

        Figure.savefig = savefig
        _installed = True


class capture:
    """``with capture() as figs:`` guarda as figuras salvas nesta thread."""

    def __enter__(self) -> Dict[str, bytes]:
        _install()
        self.store: Dict[str, bytes] = {}
        _local.store = self.store
        return self.store

    def __exit__(self, *exc) -> None:
        _local.store = None


def find(store: Dict[str, bytes], path) -> Optional[bytes]:
    """A figura salva em ``path`` (pelo caminho ou, na falta, pelo nome do arquivo)."""
    if not store:
        return None
    key = str(Path(path).resolve())
    if key in store:
        return store[key]
    name = Path(path).name
    for k, v in store.items():
        if Path(k).name == name:
            return v
    return None


def load(blob: bytes):
    """Reabre a figura (sem janela do pyplot)."""
    fig = pickle.loads(blob)
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception:  # noqa: BLE001
        pass
    return fig

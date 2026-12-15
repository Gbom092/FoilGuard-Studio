"""Tela de alta resolução: interface nítida no Windows com escala de 125–200 %.

Sem avisar o Windows de que o programa sabe lidar com a escala, o sistema
desenha a janela em 96 dpi e a estica: tudo fica borrado. Com o aviso, o Tk
passa a desenhar na resolução real, e a escala do Tk (pontos por pixel) é
acertada pela densidade da tela para as fontes manterem o tamanho.
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk


def enable_dpi_awareness() -> bool:
    """Chamar **antes** de criar a janela. ``True`` se o Windows aceitou."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)      # por monitor
            return True
        except (AttributeError, OSError):
            return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:  # noqa: BLE001 - nunca impede a abertura
        return False


def scale_factor(root: tk.Misc) -> float:
    """Escala da tela em relação a 96 dpi (1,0 = 100 %, 1,5 = 150 %)."""
    try:
        return max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
    except tk.TclError:
        return 1.0


def apply_scaling(root: tk.Misc) -> float:
    """Acerta a escala do Tk e a altura das linhas das tabelas; devolve o fator."""
    factor = scale_factor(root)
    try:
        dpi = float(root.winfo_fpixels("1i"))
        root.tk.call("tk", "scaling", dpi / 72.0)
    except tk.TclError:
        pass
    fix_row_heights(root)
    return factor


def fix_row_heights(root: tk.Misc) -> None:
    """Linhas das tabelas na altura da fonte (em pixels fixos elas cortam o texto em 150 %)."""
    try:
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")
    except tk.TclError:
        return
    style = ttk.Style(root)
    height = int(round(line * 1.35)) + 2
    for name in ("Treeview", "Nav.Treeview"):
        try:
            style.configure(name, rowheight=height)
        except tk.TclError:
            continue

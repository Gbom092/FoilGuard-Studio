"""Modo noturno da interface.

Liga e desliga em tempo de execução (menu Exibir → Modo noturno, ou Ctrl+D) e
lembra a escolha entre sessões, num arquivo pequeno na pasta do usuário.

Como funciona
-------------
* **Widgets ttk**: no modo noturno o tema passa a ser o ``clam`` (o tema nativo
  do Windows ignora cores) com a paleta escura; no modo claro volta o tema
  nativo, intocado.
* **Widgets tk e cores fixas no código** (rótulos coloridos, logs, telas):
  cada widget é recolorido quando aparece na tela. Cinzas e brancos são
  invertidos; cores de destaque ficam, só clareadas quando escuras demais para o
  fundo escuro. As cores originais ficam guardadas para voltar ao modo claro.
* **Gráficos do Matplotlib na tela**: antes de cada desenho o fundo, os eixos,
  os textos e as linhas em tons de cinza são trocados pela versão escura. Mapas
  de cor e cores das séries não mudam. As figuras gravadas em arquivo
  (relatórios) continuam claras.
"""

from __future__ import annotations

import colorsys
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any, Dict, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

from gui.prefs import PREFS_FILE  # noqa: E402 - um só arquivo de preferências

DARK = {
    "bg": "#1E1F22",        # fundo das janelas
    "panel": "#2B2D31",     # quadros, abas, cabeçalhos
    "field": "#313338",     # campos de texto e listas
    "fg": "#E3E5E8",        # texto
    "muted": "#A4A8AE",     # texto secundário
    "border": "#46494F",
    "select": "#3D6FA8",    # seleção
    "accent": "#5AA9E6",
    "disabled": "#6C7077",
}

_state: Dict[str, Any] = {"dark": False, "native_theme": None, "root": None}


# --------------------------------------------------------------------------- #
# Preferência
# --------------------------------------------------------------------------- #

def load_preference() -> bool:
    try:
        return bool(json.loads(PREFS_FILE.read_text(encoding="utf-8")).get("dark_mode", False))
    except (OSError, ValueError):
        return False


def save_preference(dark: bool) -> None:
    try:
        data = {}
        if PREFS_FILE.is_file():
            data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        data["dark_mode"] = bool(dark)
        PREFS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except (OSError, ValueError) as exc:
        logger.debug("Preferência de tema não gravada: %s", exc)


def is_dark() -> bool:
    return bool(_state["dark"])


# --------------------------------------------------------------------------- #
# Conversão de cores
# --------------------------------------------------------------------------- #

def _rgb(widget: tk.Misc, value: Any) -> Optional[tuple]:
    if value is None or value == "":
        return None
    try:
        r, g, b = widget.winfo_rgb(str(value))
    except tk.TclError:
        return None
    return r / 65535.0, g / 65535.0, b / 65535.0


def _hex(rgb: tuple) -> str:
    return "#%02x%02x%02x" % tuple(int(round(max(0.0, min(1.0, c)) * 255)) for c in rgb)


def dark_rgb(rgb: tuple) -> tuple:
    """Versão escura de uma cor: cinzas invertidos, cores escuras clareadas."""
    h, l, s = colorsys.rgb_to_hls(*rgb[:3])
    if s < 0.18 or l > 0.93 or l < 0.06:
        # Tons de cinza: branco vira o fundo escuro, preto vira o texto claro.
        nl = 0.12 + (1.0 - l) * 0.78
        return colorsys.hls_to_rgb(h, nl, s * 0.5)
    if l < 0.5:
        # Cores de destaque escuras (azul, vinho…) ficariam apagadas no fundo escuro.
        return colorsys.hls_to_rgb(h, 0.62, min(1.0, s))
    if l > 0.85:
        # Fundos claros coloridos (avisos): versão escura do mesmo matiz.
        return colorsys.hls_to_rgb(h, 0.22, s * 0.6)
    return rgb[:3]


def dark_color(widget: tk.Misc, value: Any) -> Optional[str]:
    rgb = _rgb(widget, value)
    return None if rgb is None else _hex(dark_rgb(rgb))


# --------------------------------------------------------------------------- #
# ttk
# --------------------------------------------------------------------------- #

def _style_ttk(root: tk.Misc, dark: bool) -> None:
    style = ttk.Style(root)
    if _state["native_theme"] is None:
        _state["native_theme"] = style.theme_use()
    if not dark:
        style.theme_use(_state["native_theme"])
        return
    style.theme_use("clam")
    c = DARK
    style.configure(".", background=c["bg"], foreground=c["fg"], fieldbackground=c["field"],
                    bordercolor=c["border"], darkcolor=c["panel"], lightcolor=c["panel"],
                    troughcolor=c["panel"], selectbackground=c["select"],
                    selectforeground="#FFFFFF", insertcolor=c["fg"], focuscolor=c["accent"])
    style.map(".", foreground=[("disabled", c["disabled"])],
              background=[("disabled", c["bg"])])
    style.configure("TFrame", background=c["bg"])
    style.configure("TLabel", background=c["bg"], foreground=c["fg"])
    style.configure("TLabelframe", background=c["bg"], bordercolor=c["border"])
    style.configure("TLabelframe.Label", background=c["bg"], foreground=c["accent"])
    style.configure("TButton", background=c["panel"], foreground=c["fg"], bordercolor=c["border"],
                    padding=(8, 3))
    style.map("TButton", background=[("pressed", c["select"]), ("active", "#3A3D43"),
                                     ("disabled", c["bg"])],
              foreground=[("disabled", c["disabled"])])
    for name in ("TCheckbutton", "TRadiobutton"):
        style.configure(name, background=c["bg"], foreground=c["fg"],
                        indicatorbackground=c["field"], indicatorforeground=c["fg"])
        style.map(name, background=[("active", c["bg"])],
                  indicatorbackground=[("selected", c["select"]), ("pressed", c["select"])])
    for name in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(name, fieldbackground=c["field"], foreground=c["fg"],
                        background=c["panel"], arrowcolor=c["fg"], bordercolor=c["border"],
                        insertcolor=c["fg"])
        style.map(name, fieldbackground=[("readonly", c["field"]), ("disabled", c["bg"])],
                  foreground=[("disabled", c["disabled"])],
                  selectbackground=[("focus", c["select"])])
    style.configure("TNotebook", background=c["bg"], bordercolor=c["border"])
    style.configure("TNotebook.Tab", background=c["panel"], foreground=c["muted"],
                    bordercolor=c["border"], padding=(4, 3))
    style.map("TNotebook.Tab", background=[("selected", c["bg"]), ("active", "#35373C")],
              foreground=[("selected", c["fg"]), ("active", c["fg"])])
    style.configure("Treeview", background=c["field"], fieldbackground=c["field"],
                    foreground=c["fg"], bordercolor=c["border"])
    style.map("Treeview", background=[("selected", c["select"])],
              foreground=[("selected", "#FFFFFF")])
    style.configure("Treeview.Heading", background=c["panel"], foreground=c["fg"],
                    bordercolor=c["border"])
    style.map("Treeview.Heading", background=[("active", "#3A3D43")])
    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background=c["panel"], troughcolor=c["bg"],
                        bordercolor=c["bg"], arrowcolor=c["muted"])
        style.map(f"{orient}.TScrollbar", background=[("active", "#3A3D43")])
    style.configure("TProgressbar", background=c["accent"], troughcolor=c["field"],
                    bordercolor=c["border"])
    for orient in ("Horizontal", "Vertical"):
        style.configure(f"{orient}.TProgressbar", background=c["accent"], troughcolor=c["field"])
    style.configure("TPanedwindow", background=c["bg"])
    style.configure("Sash", sashthickness=6, gripcount=0, background=c["panel"])
    style.configure("TSeparator", background=c["border"])
    style.configure("TScale", background=c["panel"], troughcolor=c["field"])
    # Barra de menus própria (a nativa do Windows não aceita cores).
    style.configure("Menubar.TFrame", background=c["panel"])
    style.layout("Menubar.TMenubutton", [
        ("Menubutton.border", {"sticky": "nswe", "children": [
            ("Menubutton.padding", {"sticky": "nswe", "children": [
                ("Menubutton.label", {"sticky": "nswe"})]})]})])
    style.configure("Menubar.TMenubutton", background=c["panel"], foreground=c["fg"],
                    padding=(9, 3), borderwidth=0, relief="flat")
    style.map("Menubar.TMenubutton", background=[("active", "#3A3D43"), ("pressed", c["select"])])

    # Listas suspensas dos Combobox e menus são widgets tk: opções padrão.
    root.option_add("*TCombobox*Listbox.background", c["field"])
    root.option_add("*TCombobox*Listbox.foreground", c["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["select"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")


# --------------------------------------------------------------------------- #
# Widgets tk e opções explícitas
# --------------------------------------------------------------------------- #

_COLOR_OPTIONS = ("background", "foreground", "activebackground", "activeforeground",
                  "selectbackground", "selectforeground", "insertbackground",
                  "highlightbackground", "highlightcolor", "disabledforeground",
                  "readonlybackground", "troughcolor", "selectcolor")

_ORIGINALS: Dict[str, Dict[str, Any]] = {}


def _widget_options(widget: tk.Misc):
    if isinstance(widget, ttk.Widget):
        # Em ttk só mexe em cores passadas explicitamente (ex.: foreground de um Label).
        for opt in ("foreground", "background"):
            try:
                value = widget.cget(opt)
            except tk.TclError:
                continue
            if str(value):
                yield opt, value
        return
    for opt in _COLOR_OPTIONS:
        try:
            yield opt, widget.cget(opt)
        except tk.TclError:
            continue


def _recolor(widget: tk.Misc, dark: bool) -> None:
    key = str(widget)
    if dark:
        if key in _ORIGINALS:
            return
        saved: Dict[str, Any] = {}
        changes: Dict[str, Any] = {}
        for opt, value in _widget_options(widget):
            new = dark_color(widget, value)
            if new is None:
                continue
            saved[opt] = value
            if opt in ("background", "highlightbackground", "readonlybackground",
                       "troughcolor") and not isinstance(widget, ttk.Widget):
                # Fundos de tk: sempre a paleta escura (o mapeamento genérico
                # deixaria tons de cinza diferentes entre widgets vizinhos).
                rgb = _rgb(widget, value)
                h, l, s = colorsys.rgb_to_hls(*rgb) if rgb else (0, 1, 0)
                if s < 0.18:
                    new = DARK["field"] if widget.winfo_class() in (
                        "Text", "Listbox", "Entry", "Spinbox") else DARK["bg"]
            changes[opt] = new
        if isinstance(widget, (tk.Text, tk.Entry, tk.Spinbox)):
            changes.setdefault("insertbackground", DARK["fg"])
        try:
            widget.configure(**changes)
        except tk.TclError:
            pass
        _ORIGINALS[key] = saved
        _fix_toolbar(widget, True)
    else:
        saved = _ORIGINALS.pop(key, None)
        if saved:
            try:
                widget.configure(**saved)
            except tk.TclError:
                pass
        _fix_toolbar(widget, False)


def _fix_toolbar(widget: tk.Misc, dark: bool) -> None:
    """Ícones da barra do Matplotlib: claros no fundo escuro."""
    try:
        from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    except ImportError:
        return
    if isinstance(widget, NavigationToolbar2Tk):
        for button in getattr(widget, "_buttons", {}).values():
            try:
                _recolor(button, dark)
                widget._set_image_for_button(button)
            except Exception:  # noqa: BLE001
                pass


def recolor_tree(widget: tk.Misc, dark: bool) -> None:
    _recolor(widget, dark)
    for child in widget.winfo_children():
        recolor_tree(child, dark)


def _on_map(event: Any) -> None:
    widget = event.widget
    if isinstance(widget, str):
        return
    if isinstance(widget, (tk.Tk, tk.Toplevel)):
        windows_titlebar(widget, _state["dark"])
    if not _state["dark"]:
        return
    try:
        _recolor(widget, True)
        # Filhos criados antes do mapeamento do pai.
        for child in widget.winfo_children():
            if str(child) not in _ORIGINALS:
                _recolor(child, True)
    except tk.TclError:
        pass


# --------------------------------------------------------------------------- #
# Windows: barra de título e menus nativos
# --------------------------------------------------------------------------- #

def windows_titlebar(window: tk.Misc, dark: bool) -> None:
    """Barra de título escura no Windows 10 (1809+) e 11, via DWM."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        window.update_idletasks()
        hwnd = int(window.wm_frame(), 16) or ctypes.windll.user32.GetParent(window.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        dwm = ctypes.windll.dwmapi
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE; 19 nas versões do Windows 10 antes da 20H1.
        for attr in (20, 19):
            if dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(attr),
                                         ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
        # Força o redesenho da moldura (sem isso o Windows 10 só troca a cor
        # quando a janela perde e ganha o foco).
        flags = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020
        ctypes.windll.user32.SetWindowPos(wintypes.HWND(hwnd), None, 0, 0, 0, 0, flags)
        if window.winfo_viewable():
            alpha = window.wm_attributes("-alpha")
            window.wm_attributes("-alpha", 0.99)
            window.wm_attributes("-alpha", alpha)
    except Exception as exc:  # noqa: BLE001 - versão antiga do Windows: fica clara
        logger.debug("Barra de título escura indisponível: %s", exc)


def windows_menus(dark: bool) -> None:
    """Menus suspensos nativos escuros (Windows 10 1903+ e 11)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        uxtheme = ctypes.windll.uxtheme
        set_mode = uxtheme[135]      # SetPreferredAppMode: 2 = escuro, 3 = claro
        set_mode.argtypes = [ctypes.c_int]
        set_mode(2 if dark else 3)
        uxtheme[136]()               # FlushMenuThemes
    except Exception as exc:  # noqa: BLE001
        logger.debug("Menus escuros indisponíveis: %s", exc)


# --------------------------------------------------------------------------- #
# Matplotlib
# --------------------------------------------------------------------------- #

def _mpl_dark(color: Any) -> Any:
    from matplotlib.colors import to_rgba

    try:
        rgba = to_rgba(color)
    except (ValueError, TypeError):
        return color
    if rgba[3] == 0:
        return color
    return (*dark_rgb(rgba[:3]), rgba[3])


def theme_figure(fig: Any, dark: bool) -> bool:
    """Aplica ou desfaz o tema escuro numa figura. Retorna se algo mudou."""
    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    changed = False
    # A própria figura fica de fora: o fundo dela é fig.patch, tratado como
    # qualquer retângulo (mapear os dois inverteria a cor duas vezes).
    for obj in fig.findobj(include_self=False):
        saved = getattr(obj, "_fg_theme", None)
        if dark and saved is None:
            saved = {}
            try:
                if isinstance(obj, Text):
                    saved["color"] = obj.get_color()
                    obj.set_color(_mpl_dark(saved["color"]))
                    box = obj.get_bbox_patch()
                    if box is not None:
                        saved["bbox_fc"] = box.get_facecolor()
                        box.set_facecolor(_mpl_dark(saved["bbox_fc"]))
                elif isinstance(obj, Line2D):
                    saved["color"] = obj.get_color()
                    saved["mfc"] = obj.get_markerfacecolor()
                    saved["mec"] = obj.get_markeredgecolor()
                    obj.set_color(_mpl_dark(saved["color"]))
                    obj.set_markerfacecolor(_mpl_dark(saved["mfc"]))
                    obj.set_markeredgecolor(_mpl_dark(saved["mec"]))
                elif isinstance(obj, Patch):
                    saved["fc"] = obj.get_facecolor()
                    saved["ec"] = obj.get_edgecolor()
                    obj.set_facecolor(_mpl_dark(saved["fc"]))
                    obj.set_edgecolor(_mpl_dark(saved["ec"]))
                elif isinstance(obj, AxesImage):
                    pass
                elif isinstance(obj, Collection):
                    if obj.get_array() is None:
                        fc, ec = obj.get_facecolor(), obj.get_edgecolor()
                        saved["fc"], saved["ec"] = np.array(fc), np.array(ec)
                        if len(fc):
                            obj.set_facecolor([_mpl_dark(c) for c in fc])
                        if len(ec):
                            obj.set_edgecolor([_mpl_dark(c) for c in ec])
                    else:
                        ec = obj.get_edgecolor()
                        saved["ec"] = np.array(ec)
                        if len(ec):
                            obj.set_edgecolor([_mpl_dark(c) for c in ec])
            except Exception:  # noqa: BLE001 - artista exótico: deixa como está
                pass
            obj._fg_theme = saved
            changed = True
        elif not dark and saved is not None:
            try:
                if isinstance(obj, Text):
                    obj.set_color(saved["color"])
                    if "bbox_fc" in saved and obj.get_bbox_patch() is not None:
                        obj.get_bbox_patch().set_facecolor(saved["bbox_fc"])
                elif isinstance(obj, Line2D):
                    obj.set_color(saved["color"])
                    obj.set_markerfacecolor(saved["mfc"])
                    obj.set_markeredgecolor(saved["mec"])
                elif isinstance(obj, Patch):
                    obj.set_facecolor(saved["fc"])
                    obj.set_edgecolor(saved["ec"])
                elif isinstance(obj, Collection):
                    if "fc" in saved:
                        obj.set_facecolor(saved["fc"])
                    if "ec" in saved:
                        obj.set_edgecolor(saved["ec"])
            except Exception:  # noqa: BLE001
                pass
            obj._fg_theme = None
            changed = True
    return changed


def _patch_canvas() -> None:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    if getattr(FigureCanvasTkAgg, "_fg_patched", False):
        return
    original = FigureCanvasTkAgg.draw

    def draw(self):  # type: ignore[no-untyped-def]
        theme_figure(self.figure, _state["dark"])
        original(self)
        # Marcas e textos criados durante o desenho (ticks novos) entram agora.
        if _state["dark"] and theme_figure(self.figure, True):
            original(self)

    FigureCanvasTkAgg.draw = draw
    FigureCanvasTkAgg._fg_patched = True


def _redraw_all_canvases(widget: tk.Misc) -> None:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    for child in widget.winfo_children():
        canvas = getattr(child, "_fg_mpl_canvas", None)
        if canvas is not None:
            canvas.draw_idle()
        _redraw_all_canvases(child)


# --------------------------------------------------------------------------- #
# Entrada
# --------------------------------------------------------------------------- #

def init(root: tk.Tk, dark: Optional[bool] = None) -> None:
    """Prepara o tema; chamar logo depois de criar a janela principal."""
    _state["root"] = root
    _patch_canvas()
    _register_canvas_widgets()
    root.bind_all("<Map>", _on_map, add="+")
    set_dark(root, load_preference() if dark is None else dark, save=False)


def _register_canvas_widgets() -> None:
    """Liga o widget tk de cada FigureCanvasTkAgg ao canvas, para redesenhar."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    if getattr(FigureCanvasTkAgg, "_fg_registered", False):
        return
    original = FigureCanvasTkAgg.__init__

    def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        original(self, *args, **kwargs)
        try:
            self.get_tk_widget()._fg_mpl_canvas = self
        except Exception:  # noqa: BLE001
            pass

    FigureCanvasTkAgg.__init__ = __init__
    FigureCanvasTkAgg._fg_registered = True


def set_dark(root: tk.Misc, dark: bool, save: bool = True) -> None:
    """Liga ou desliga o modo noturno na janela e em todas as abertas."""
    _state["dark"] = bool(dark)
    _style_ttk(root, dark)
    # Trocar de tema refaz os layouts: as abas escondidas da navegação lateral voltam.
    from gui.sidebar import hide_tab_strips

    hide_tab_strips(ttk.Style(root))
    from gui.hidpi import fix_row_heights

    fix_row_heights(root)
    windows_menus(dark)
    for top in [root] + [w for w in _all_toplevels(root)]:
        recolor_tree(top, dark)
        windows_titlebar(top, dark)
    if dark:
        root.configure(background=DARK["bg"])
    _redraw_all_canvases(root)
    if save:
        save_preference(dark)


def _all_toplevels(root: tk.Misc):
    for child in root.winfo_children():
        if isinstance(child, tk.Toplevel):
            yield child

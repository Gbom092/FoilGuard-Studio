"""Galeria de gráficos dentro da própria aba.

Mostra as figuras (PNG) que a última execução gravou, uma por vez, ajustadas à
largura do painel, com uma lista no topo para trocar de gráfico. Sem precisar
abrir o relatório.
"""

from __future__ import annotations

import os
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk
from typing import Any, Iterable, List, Optional

#: Nomes amigáveis de figuras conhecidas (o resto vem do nome do arquivo).
NAMES = {"esteira_downwash": "Downwash", "esteira_posicao": "Posição da esteira",
         "esteira_vista": "Envergadura e vista lateral", "esteira_estudo_posicao": "Estudo de posição"}

#: Limite de figuras na lista (uma seleção grande pode gravar centenas).
MAX_FIGURES = 200


def nice_name(path: Path) -> str:
    return NAMES.get(path.stem, path.stem.replace("_", " "))


def _unique_existing(paths: Iterable[Any]) -> List[Path]:
    seen, out = set(), []
    for p in paths:
        try:
            p = Path(p)
        except TypeError:
            continue
        if p.suffix.lower() != ".png" or not p.is_file():
            continue
        key = p.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def recent_pngs(folder: Path, since: float, limit: int = MAX_FIGURES) -> List[Path]:
    """PNGs gravados em ``folder`` (recursivo) a partir de ``since`` (tempo do relógio)."""
    found = []
    stack = [Path(folder)]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif e.name.lower().endswith(".png"):
                    m = e.stat().st_mtime
                    if m >= since - 1.0:
                        found.append((m, Path(e.path)))
            except OSError:
                continue
    found.sort(key=lambda t: t[0])
    # Mesma figura gravada em duas pastas (ex.: cópia no padrão de relatório): fica a primeira.
    out, stems = [], set()
    for _m, p in found:
        if p.stem in stems:
            continue
        stems.add(p.stem)
        out.append(p)
    return out[:limit]


def figures_of(result: Any, outputs_dir: Optional[Path] = None, since: float = 0.0) -> List[Path]:
    """Figuras de um resultado: ``result.figures``, ``outputs['plots']`` ou os PNGs novos da pasta."""
    explicit: List[Any] = []
    explicit += list(getattr(result, "figures", None) or [])
    outputs = getattr(result, "outputs", None) or {}
    for key in ("plots", "figures"):
        explicit += list(outputs.get(key) or [])
    found = _unique_existing(explicit)
    if outputs_dir is not None and since:
        extra = [p for p in recent_pngs(outputs_dir, since) if p.stem not in {q.stem for q in found}]
        found += extra
    return found[:MAX_FIGURES]


class FigureGallery(ttk.Frame):
    """Lista de figuras no topo e a figura escolhida, ajustada ao espaço."""

    def __init__(self, master: tk.Misc, empty_text: str = "Os gráficos aparecem aqui depois de rodar.") -> None:
        super().__init__(master)
        self._paths: List[Path] = []
        self._photo = None
        self._current: Optional[Path] = None
        self._resize_job = None
        self._cache = {}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew", pady=(2, 4))
        bar.columnconfigure(2, weight=1)
        ttk.Button(bar, text="◀", width=3, command=lambda: self._step(-1)).grid(row=0, column=0)
        ttk.Button(bar, text="▶", width=3, command=lambda: self._step(1)).grid(row=0, column=1, padx=(2, 6))
        self.choice = tk.StringVar(value="")
        self.combo = ttk.Combobox(bar, textvariable=self.choice, state="readonly", width=28)
        self.combo.grid(row=0, column=2, sticky="ew")
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._select(self.combo.current()))
        self.caption = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.caption, foreground="#666666").grid(row=0, column=3, padx=6)
        self.live = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Interativo", variable=self.live,
                        command=lambda: self._render(force=True)).grid(row=0, column=4, padx=(0, 6))
        ttk.Button(bar, text="Abrir", command=self._open).grid(row=0, column=5)

        self.canvas = tk.Canvas(self, highlightthickness=0, background="white")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._schedule_render())
        # Figura viva (matplotlib com barra de zoom/arrasto e leitura de valores).
        self.live_frame = ttk.Frame(self)
        self.live_frame.rowconfigure(0, weight=1)
        self.live_frame.columnconfigure(0, weight=1)
        # A figura fica centrada aqui com o tamanho da figura original reduzido por igual
        # (como a imagem): muda a resolução, não as polegadas, para as letras não se amontoarem.
        self.live_host = tk.Frame(self.live_frame, background="white")
        self.live_host.grid(row=0, column=0, sticky="nsew")
        self.live_host.bind("<Configure>", lambda _e: self._schedule_fit())
        self._fit_job = None
        self._live_inches = (6.4, 4.8)
        self._live_path = None
        self._live_widgets = None
        self._empty_text = empty_text
        self._show_empty()

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return len(self._paths)

    def set_figures(self, paths: List[Path]) -> None:
        current = self._current
        self._paths = list(paths)
        self._cache.clear()
        self.combo.configure(values=[nice_name(p) for p in self._paths])
        if not self._paths:
            self._current = None
            self._show_empty()
            return
        index = 0
        if current is not None:
            for k, p in enumerate(self._paths):
                if p.stem == current.stem:
                    index = k
                    break
        self._select(index)

    def _select(self, index: int) -> None:
        if not self._paths:
            return
        index = max(0, min(index, len(self._paths) - 1))
        self.combo.current(index)
        self._current = self._paths[index]
        self.caption.set(f"{index + 1}/{len(self._paths)}")
        self._render()

    def _step(self, delta: int) -> None:
        if not self._paths:
            return
        k = max(self.combo.current(), 0)
        self._select((k + delta) % len(self._paths))

    def _open(self) -> None:
        if self._current is not None and self._current.is_file():
            webbrowser.open(self._current.resolve().as_uri())

    # ------------------------------------------------------------------ #
    def _show_empty(self) -> None:
        self.canvas.delete("all")
        self.caption.set("")
        self.choice.set("")
        w = max(self.canvas.winfo_width(), 200)
        self.canvas.create_text(w // 2, 40, text=self._empty_text, fill="#666666", width=w - 20)

    def _schedule_render(self) -> None:
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except tk.TclError:
                pass
        self._resize_job = self.after(120, self._render)

    def _live_file(self, path: Path):
        from plots.style import live_path

        lp = live_path(path)
        return lp if lp.is_file() and lp.stat().st_mtime >= path.stat().st_mtime - 5 else None

    def _show_live(self, path: Path) -> bool:
        """Mostra a figura viva; ``False`` se não houver (ou não abrir)."""
        lp = self._live_file(path) if self.live.get() else None
        if lp is None:
            return False
        if self._live_path == lp and self._live_widgets is not None:
            return True
        try:
            import pickle

            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

            with open(lp, "rb") as fh:
                fig = pickle.load(fh)
        except Exception:  # noqa: BLE001 - versão diferente do matplotlib etc.: fica o PNG
            return False
        self._drop_live()
        # Figura gravada pelo pyplot volta com uma janela própria (escondida): fecha.
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:  # noqa: BLE001
            pass
        self._live_inches = tuple(float(v) for v in fig.get_size_inches())
        canvas = FigureCanvasTkAgg(fig, master=self.live_host)
        widget = canvas.get_tk_widget()
        widget.configure(highlightthickness=0, borderwidth=0)
        # No Windows com escala de tela o matplotlib troca a resolução ao mostrar: reencaixa.
        widget.bind("<Configure>", lambda _e: self._check_fit(), add="+")
        toolbar = NavigationToolbar2Tk(canvas, self.live_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.grid(row=1, column=0, sticky="ew")
        self._live_path = lp
        self._live_widgets = (canvas, toolbar, fig)
        self.after_idle(self._fit_live)
        return True

    def _schedule_fit(self) -> None:
        if self._fit_job is not None:
            try:
                self.after_cancel(self._fit_job)
            except tk.TclError:
                pass
        self._fit_job = self.after(80, self._fit_live)

    def _check_fit(self) -> None:
        if self._live_widgets is None:
            return
        w, h = self._live_widgets[2].get_size_inches()
        ow, oh = self._live_inches
        if abs(w - ow) > 0.02 * ow or abs(h - oh) > 0.02 * oh:
            self._schedule_fit()

    def _fit_live(self) -> None:
        """Encaixa a figura viva no espaço mantendo o desenho igual ao do PNG."""
        self._fit_job = None
        if self._live_widgets is None:
            return
        canvas, _toolbar, fig = self._live_widgets
        W, H = self.live_host.winfo_width(), self.live_host.winfo_height()
        if W < 20 or H < 20:
            return
        ow, oh = self._live_inches
        dpi = max(8.0, min(W / ow, H / oh))
        w, h = max(1, int(ow * dpi)), max(1, int(oh * dpi))
        fig.set_dpi(dpi)
        widget = canvas.get_tk_widget()
        widget.place(relx=0.5, rely=0.5, anchor="center", width=w, height=h)
        # O redimensionamento do Tk calcula polegadas = pixels / dpi: confere e redesenha.
        fig.set_size_inches(ow, oh, forward=False)
        canvas.draw_idle()

    def _drop_live(self) -> None:
        if self._live_widgets is not None:
            canvas, toolbar, fig = self._live_widgets
            for w in (canvas.get_tk_widget(), toolbar):  # noqa: B007
                try:
                    w.destroy()
                except tk.TclError:
                    pass
            try:
                import matplotlib.pyplot as plt

                plt.close(fig)
            except Exception:  # noqa: BLE001
                pass
        self._live_widgets = None
        self._live_path = None

    def _render(self, force: bool = False) -> None:
        self._resize_job = None
        if self._current is None:
            self._drop_live()
            self.live_frame.grid_remove()
            self.canvas.grid()
            self._show_empty()
            return
        if force:
            self._drop_live()
        if self._show_live(self._current):
            self.canvas.grid_remove()
            self.live_frame.grid(row=1, column=0, sticky="nsew")
            return
        self._drop_live()
        self.live_frame.grid_remove()
        self.canvas.grid()
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 20 or h < 20:
            return
        self.canvas.delete("all")
        try:
            self._photo = self._scaled(self._current, w, h)
        except Exception as exc:  # noqa: BLE001 - arquivo apagado ou corrompido
            self.canvas.create_text(10, 10, anchor="nw", text=f"Não foi possível abrir a figura: {exc}",
                                    fill="#B35400", width=w - 20)
            return
        self.canvas.create_image(w // 2, h // 2, image=self._photo, anchor="center")

    def _scaled(self, path: Path, w: int, h: int):
        key = (str(path), w, h)
        if key in self._cache:
            return self._cache[key]
        try:
            from PIL import Image, ImageTk

            img = Image.open(path)
            img.load()
            scale = min(w / img.width, h / img.height)
            size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            photo = ImageTk.PhotoImage(img.resize(size, Image.LANCZOS), master=self.canvas)
        except ImportError:
            photo = tk.PhotoImage(file=str(path), master=self.canvas)
            factor = max(1, int(max(photo.width() / w, photo.height() / h) + 0.999))
            if factor > 1:
                photo = photo.subsample(factor, factor)
        self._cache.clear()
        self._cache[key] = photo
        return photo


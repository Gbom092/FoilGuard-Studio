"""Galeria de gráficos e formulários que não cortam campos."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def _png(path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)
    return path


def test_figures_of_declared_and_new_files(tmp_path):
    from gui.figure_gallery import figures_of

    old = _png(tmp_path / "out" / "antigo.png")
    past = time.time() - 3600
    os.utime(old, (past, past))
    start = time.time()
    declared = _png(tmp_path / "out" / "plots" / "polar_3d.png")
    new = _png(tmp_path / "out" / "figuras" / "vn.png")
    _png(tmp_path / "out" / "relatorio" / "vn.png")  # cópia com o mesmo nome
    result = SimpleNamespace(outputs={"plots": [declared, tmp_path / "nao_existe.png"]})
    found = figures_of(result, tmp_path / "out", start)
    assert found[0] == declared
    assert [p.stem for p in found].count("vn") == 1
    assert new.stem in {p.stem for p in found}
    assert old not in found


def test_figures_of_result_attribute(tmp_path):
    from gui.figure_gallery import figures_of

    a = _png(tmp_path / "a.png")
    assert figures_of(SimpleNamespace(figures=[a, a]), None, 0.0) == [a]


@pytest.fixture()
def root():
    tk = pytest.importorskip("tkinter")
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("sem display")
    r.geometry("500x400")
    yield r
    r.destroy()


def test_scrollable_form_never_clips(root):
    from tkinter import ttk

    from gui.widgets import LabeledEntry, ScrollableFrame

    sf = ScrollableFrame(root)
    sf.pack(fill="both", expand=True)
    box = ttk.LabelFrame(sf.inner, text="Campos")
    box.pack(fill="x", padx=6, pady=6)
    ttk.Label(box, text="Um texto de ajuda bem comprido " * 6, wraplength=700).grid(
        row=0, column=0, columnspan=3, sticky="w")
    for i in range(6):
        LabeledEntry(box, f"Campo de nome longo número {i} [unid]", 1.0).grid(row=1 + i // 3, column=i % 3)
    root.update()
    sf._reflow_width = -1
    sf._reflow()
    root.update()
    assert sf.inner.winfo_reqwidth() <= sf.canvas.winfo_width()
    # Janela larga de novo: as colunas originais voltam.
    root.geometry("1900x400")
    root.update()
    sf._reflow_width = -1
    sf._reflow()
    root.update()
    assert not getattr(box, "_stacked", False)


def test_gallery_shows_and_steps(root, tmp_path):
    from gui.figure_gallery import FigureGallery

    g = FigureGallery(root)
    g.pack(fill="both", expand=True)
    paths = [_png(tmp_path / f"f{k}.png") for k in range(3)]
    g.set_figures(paths)
    root.update()
    assert g.count() == 3 and g.combo.current() == 0
    g._step(1)
    assert g._current == paths[1]
    g._step(-2)
    assert g._current == paths[2]
    g.set_figures([])
    assert g._current is None

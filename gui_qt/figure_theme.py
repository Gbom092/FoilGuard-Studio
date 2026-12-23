"""Leva para o tema da interface uma figura pronta dos módulos de gráficos.

Os gráficos de ``plots/`` são feitos para o relatório (fundo branco, tinta
preta). Na interface eles são reaproveitados como estão, e só as cores
"de papel" mudam: fundo, eixos, textos, grade e legendas vão para o tema, e
traços pretos ou quase pretos viram a cor do texto. As cores dos dados (a
paleta de séries, mapas de cor, faixas coloridas) ficam como estão, para o
gráfico continuar dizendo a mesma coisa que no relatório.
"""

from __future__ import annotations

from typing import Any

from matplotlib.colors import to_rgba


def _lum(c) -> float:
    r, g, b, _a = to_rgba(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _is_inkish(c) -> bool:
    """Preto, cinza-escuro: a "tinta" do papel."""
    try:
        r, g, b, a = to_rgba(c)
    except ValueError:
        return False
    return a > 0 and _lum(c) < 0.33 and max(r, g, b) - min(r, g, b) < 0.12


def _is_paperish(c) -> bool:
    """Branco e quase branco: o "papel"."""
    try:
        r, g, b, a = to_rgba(c)
    except ValueError:
        return False
    return a > 0 and _lum(c) > 0.93


def themify(fig, p: Any) -> None:
    """Recolore a figura ``fig`` para a paleta ``p`` da interface (in place)."""
    from matplotlib.collections import Collection, QuadMesh
    from matplotlib.image import AxesImage
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    dark = _lum(p.card) < 0.5
    fig.patch.set_facecolor(p.card)

    def fix_text(t: Text, inside_map: bool = False) -> None:
        if inside_map:
            return
        if _is_inkish(t.get_color()) or (dark and _lum(t.get_color()) < 0.45):
            t.set_color(p.text)
        bbox = t.get_bbox_patch()
        if bbox is not None:
            if _is_paperish(bbox.get_facecolor()):
                bbox.set_facecolor(p.card)
            if _is_inkish(bbox.get_edgecolor()):
                bbox.set_edgecolor(p.card_border)

    for t in fig.texts:
        fix_text(t)
    if getattr(fig, "_suptitle", None) is not None:
        fix_text(fig._suptitle)

    for ax in fig.axes:
        has_map = any(isinstance(a, (AxesImage, QuadMesh)) for a in ax.get_children())
        fc = ax.get_facecolor()
        if _is_paperish(fc) or to_rgba(fc)[3] == 0:
            ax.set_facecolor(p.card)
        for s in ax.spines.values():
            s.set_edgecolor(p.muted)
        ax.tick_params(colors=p.muted, which="both")
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_color(p.muted)
        ax.xaxis.label.set_color(p.text)
        ax.yaxis.label.set_color(p.text)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_color(p.text)
        for gl in ax.get_xgridlines() + ax.get_ygridlines():
            gl.set_color(p.grid)
        for t in ax.texts:
            # Números escritos sobre um mapa de cores: a cor foi escolhida
            # para o fundo da célula; não mexe.
            fix_text(t, inside_map=has_map)
        for line in ax.get_lines():
            if not isinstance(line, Line2D):
                continue
            if _is_inkish(line.get_color()):
                line.set_color(p.text)
            mfc, mec = line.get_markerfacecolor(), line.get_markeredgecolor()
            if isinstance(mfc, str) or mfc is not None:
                if _is_paperish(mfc):
                    line.set_markerfacecolor(p.card)
                elif _is_inkish(mfc):
                    line.set_markerfacecolor(p.text)
            if mec is not None and _is_inkish(mec):
                line.set_markeredgecolor(p.text)
        for coll in ax.collections:
            if isinstance(coll, QuadMesh):
                continue
            if isinstance(coll, Collection):
                try:
                    ec = coll.get_edgecolor()
                    if len(ec) and all(_is_inkish(c) for c in ec):
                        coll.set_edgecolor(p.text)
                    elif len(ec) and dark and all(_is_paperish(c) for c in ec):
                        coll.set_edgecolor(p.card)
                    fcs = coll.get_facecolor()
                    if len(fcs) and all(_is_inkish(c) for c in fcs):
                        coll.set_facecolor(p.text)
                except Exception:  # noqa: BLE001 - coleção exótica: deixa como está
                    pass
        for patch in ax.patches:
            if not isinstance(patch, Patch):
                continue
            fcol = patch.get_facecolor()
            if _is_paperish(fcol):
                patch.set_facecolor(p.card if dark else fcol)
            elif dark and _lum(fcol) > 0.82 and to_rgba(fcol)[3] > 0.5:
                # Faixas pastel (tolerância, zonas): no escuro ficam translúcidas.
                patch.set_alpha(0.22)
            if _is_inkish(patch.get_edgecolor()):
                patch.set_edgecolor(p.text)
        leg = ax.get_legend()
        if leg is not None:
            _fix_legend(leg, p)
    for leg in getattr(fig, "legends", []):
        _fix_legend(leg, p)


def _fix_legend(leg, p) -> None:
    frame = leg.get_frame()
    frame.set_facecolor(p.card)
    frame.set_edgecolor(p.card_border)
    for t in leg.get_texts():
        t.set_color(p.text)
    title = leg.get_title()
    if title is not None:
        title.set_color(p.text)
    for h in getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", []) or []:
        try:
            if hasattr(h, "get_color") and _is_inkish(h.get_color()):
                h.set_color(p.text)
        except Exception:  # noqa: BLE001
            pass

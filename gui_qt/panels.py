"""Um quadro por vez nas figuras com vários gráficos.

As figuras do relatório juntam até quatro gráficos. Numa tela de notebook cada
um fica pequeno; aqui a figura viva é reaberta só com o quadro escolhido,
ocupando o espaço todo (os outros ficam escondidos).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

#: Polegadas da figura com um quadro só: letra grande em tela pequena.
SOLO_SIZE = (7.6, 4.6)


def _parents(ax) -> list:
    """Gráficos a que uma barra de cores pertence."""
    bar = getattr(ax, "_colorbar", None)
    if bar is None:
        return []
    info = getattr(ax, "_colorbar_info", None) or {}
    return list(info.get("parents", [])) or [getattr(getattr(bar, "mappable", None), "axes", None)]


def panels(fig) -> List[Tuple[str, list]]:
    """``[(título, eixos)]`` de cada quadro: eixos gêmeos e barras de cores
    ficam com o gráfico deles. Figura sem grade de quadros devolve ``[]``."""
    groups: Dict[tuple, list] = {}
    bars = []
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None:
            bars.append(ax)
            continue
        spec = ax.get_subplotspec()
        if spec is None or not ax.get_visible():
            if ax.get_visible() and ax.axison:
                return []                   # posição livre: não dá para isolar
            continue
        if not ax.axison and not ax.has_data() and not ax.texts:
            continue                        # célula vazia da grade
        groups.setdefault((id(spec.get_gridspec()), spec.num1, spec.num2), []).append(ax)
    out = []
    # Quadros empilhados costumam ter um título só, que é o da figura: aí o nome
    # de cada um é o eixo y dele.
    titled = all(any(a.get_title() or a.get_title("left") for a in axes) for axes in groups.values())
    for i, axes in enumerate(groups.values()):
        axes = axes + [b for b in bars if any(p in axes for p in _parents(b))]
        title = next((t for a in axes for t in (a.get_title(), a.get_title("left")) if t and titled), "") or next(
            (a.get_ylabel() for a in axes if a.get_ylabel()), "") or f"Quadro {i + 1}"
        title = title.replace("$", "").replace("{", "").replace("}", "").replace("_", "")
        out.append((" ".join(title.split()), axes))
    return out if len(out) > 1 else []


def solo(fig, index: int, resize: bool = True) -> None:
    """Deixa só o quadro ``index`` visível, na figura inteira."""
    from matplotlib.gridspec import GridSpec

    found = panels(fig)
    if not 0 <= index < len(found):
        return
    keep = found[index][1]
    # Quadros empilhados só mostram o eixo x no de baixo.
    for ax in keep:
        if not ax.get_xlabel() and ax.get_shared_x_axes().get_siblings(ax):
            label = next((s.get_xlabel() for s in ax.get_shared_x_axes().get_siblings(ax) if s.get_xlabel()), "")
            if label and ax is keep[0]:
                ax.set_xlabel(label)
                ax.tick_params(axis="x", labelbottom=True)
    cell = GridSpec(1, 1, figure=fig)[0]
    for ax in list(fig.axes):
        if ax not in keep:
            fig.delaxes(ax)
        elif getattr(ax, "_colorbar", None) is None:
            ax.set_subplotspec(cell)
    top = getattr(fig, "_suptitle", None)
    if top is not None:
        top.set_text("")
    if resize:
        fig.set_size_inches(*SOLO_SIZE, forward=False)
        fig._fg_solo = True                 # a área da tela decide a proporção
    fig.set_layout_engine("constrained")

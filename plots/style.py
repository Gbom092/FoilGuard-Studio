"""Estilo comum e utilidades dos gráficos.

O backend ``Agg`` é forçado porque toda a geração de figuras ocorre fora da
thread principal (worker da GUI ou processo de lote): backends interativos não
são *thread-safe* e travariam a interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from core.logging_setup import get_logger  # noqa: E402

logger = get_logger(__name__)

#: Paleta qualitativa segura para daltonismo (Okabe-Ito).
PALETTE: List[str] = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#000000",
]

#: Resolução padrão das figuras salvas.
DPI = 140

BASE_RC = {
    "figure.dpi": 110,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "figure.autolayout": False,
}


def apply_style() -> None:
    """Aplica o estilo global (idempotente)."""
    plt.rcParams.update(BASE_RC)


def color(index: int) -> str:
    """Cor da paleta pelo índice, com repetição cíclica."""
    return PALETTE[index % len(PALETTE)]


def save_figure(figure: Figure, path: Path | str, close: bool = True) -> Path:
    """Salva uma figura criando o diretório se necessário.

    Args:
        figure: Figura do matplotlib.
        path: Caminho de destino (a extensão define o formato).
        close: Fecha a figura após salvar (evita vazamento de memória em lote).

    Returns:
        O caminho escrito.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, bbox_inches="tight")
    if close:
        plt.close(figure)
    logger.debug("Gráfico salvo: %s", target.name)
    return target


def truncate(labels: Sequence[str], length: int = 18) -> List[str]:
    """Encurta rótulos longos para caberem nos eixos."""
    return [
        label if len(label) <= length else label[: length - 1] + "…" for label in labels
    ]


# --------------------------------------------------------------------------- #
# Padrão de relatório
# --------------------------------------------------------------------------- #
#
# Com ``figures.report_style`` ligado, **toda** figura gravada em arquivo pelo
# programa (por qualquer módulo, via ``Figure.savefig``) sai no mesmo padrão:
# largura fixa no documento, uma fonte só, tamanhos em três níveis, rótulos em
# notação matemática e cópias nos formatos pedidos (PDF vetorial para o
# LaTeX). A figura é ajustada só durante a gravação e volta ao que era
# depois, então figuras mostradas na tela não mudam.

import re  # noqa: E402
import threading  # noqa: E402
from contextlib import contextmanager  # noqa: E402

from matplotlib.text import Text  # noqa: E402

_FIG_STATE = {"cfg": None, "installed": False}
_LOCAL = threading.local()
_ORIGINAL_SAVEFIG = Figure.savefig

SERIF = ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"]
SANS = ["DejaVu Sans", "Arial", "Helvetica"]

#: Trocas de rótulos para notação matemática, aplicadas fora de ``$…$``.
_MATH_RULES = [
    (re.compile(r"\bC([LDM])ᵢ"), lambda m: f"$C_{{{m.group(1)},i}}$"),
    (re.compile(r"ᵢ"), r"$_i$"),
    (re.compile(r"\bC[Ll]\s*/\s*C[Dd]\b|\bCL_CD\b"), r"$C_L/C_D$"),
    (re.compile(r"\bC([LDM])(max|min)\b"), lambda m: f"$C_{{{m.group(1)},\\{m.group(2)}}}$"),
    (re.compile(r"\bC([LDM])(ref|0|i|p)\b"), lambda m: f"$C_{{{m.group(1)},\\mathrm{{{m.group(2)}}}}}$"),
    (re.compile(r"\bC([LDM])\b"), lambda m: f"$C_{m.group(1)}$"),
    (re.compile(r"\bC([ldm])\b"), lambda m: f"$c_{m.group(1)}$"),
    (re.compile(r"\bC([ph])\b"), lambda m: f"$C_{m.group(1)}$"),
    (re.compile(r"\balpha\b|α"), r"$\\alpha$"),
    (re.compile(r"δ"), r"$\\delta$"),
    (re.compile(r"\b([xyz])/c\b"), lambda m: f"${m.group(1)}/c$"),
]


def configure_figures(cfg) -> None:
    """Liga/desliga o padrão de relatório (``cfg`` é um ``FiguresConfig``)."""
    _FIG_STATE["cfg"] = cfg
    if not _FIG_STATE["installed"]:
        Figure.savefig = _savefig
        _FIG_STATE["installed"] = True


def report_style_on() -> bool:
    cfg = _FIG_STATE["cfg"]
    return bool(cfg is not None and getattr(cfg, "report_style", False))


def to_math(text: str) -> str:
    """Troca rótulos como ``CLmax``, ``CD``, ``alpha`` por notação matemática."""
    if not text or "$" in text:
        return text
    out = text
    for pattern, repl in _MATH_RULES:
        out = pattern.sub(repl, out)
    return out.replace("$$", "")


def _tiered_texts(fig: Figure, base: float):
    """``[(Text, tamanho)]`` com os três níveis de fonte."""
    tiers = []
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None:
        tiers.append((suptitle, base + 1))
    for ax in fig.axes:
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            if t is not None:
                tiers.append((t, base + 1))
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is None:
                continue
            tiers.append((axis.label, base))
            for t in axis.get_ticklabels(which="both"):
                tiers.append((t, base - 1))
            tiers.append((axis.get_offset_text(), base - 1))
        legend = ax.get_legend()
        if legend is not None:
            for t in legend.get_texts():
                tiers.append((t, base - 1))
            tiers.append((legend.get_title(), base - 1))
    for legend in getattr(fig, "legends", []):
        for t in legend.get_texts():
            tiers.append((t, base - 1))
    return tiers


@contextmanager
def _report_look(fig: Figure, cfg):
    """Ajusta a figura ao padrão durante a gravação e desfaz tudo ao sair."""
    import warnings

    size = fig.get_size_inches().copy()
    positions = [(ax, ax.get_position(original=True)) for ax in fig.axes]
    texts = fig.findobj(Text)
    saved = [(t, t.get_fontsize(), t.get_fontfamily(), t.get_text(), t.get_fontproperties().get_math_fontfamily())
             for t in texts]
    family = "serif" if cfg.font_family == "serif" else "sans-serif"
    base = float(cfg.font_size)
    try:
        width = float(cfg.width_cm) / 2.54
        w, h = size
        if w > 0:
            fig.set_size_inches(width, max(1.2, h * width / w), forward=False)
        tiered = {id(t): s for t, s in _tiered_texts(fig, base)}
        math_family = "stix" if family == "serif" else "dejavusans"
        for t in texts:
            t.set_fontfamily(family)
            t.set_math_fontfamily(math_family)
            if id(t) in tiered:
                t.set_fontsize(max(6.0, tiered[id(t)]))
            else:  # anotações e textos soltos: nunca maiores que as marcas
                t.set_fontsize(min(max(t.get_fontsize(), base - 3), base - 1))
            if cfg.math_labels and id(t) in tiered:
                t.set_text(to_math(t.get_text()))
        if fig.get_layout_engine() is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fig.tight_layout()
                except Exception:  # noqa: BLE001 - layout é cosmético
                    pass
        rc = {"font.serif": SERIF, "font.sans-serif": SANS,
              "mathtext.fontset": "stix" if family == "serif" else "dejavusans",
              "pdf.fonttype": 42, "svg.fonttype": "none"}
        with plt.rc_context(rc):
            yield
    finally:
        fig.set_size_inches(size, forward=False)
        for ax, pos in positions:
            try:
                ax.set_position(pos)
            except Exception:  # noqa: BLE001
                pass
        for t, fs, ff, txt, mf in saved:
            t.set_fontsize(fs)
            t.set_fontfamily(ff)
            t.set_text(txt)
            t.set_math_fontfamily(mf)


#: Sufixo da cópia "viva" da figura, aberta interativa na aba (zoom, valores).
LIVE_SUFFIX = ".fig.pickle"


def live_path(png: Path | str) -> Path:
    """Cópia viva numa subpasta ``_interativo`` (não polui a pasta das figuras)."""
    p = Path(png)
    return p.parent / "_interativo" / (p.stem + LIVE_SUFFIX)


def _save_live(fig: Figure, fname) -> None:
    """Grava a figura serializada junto do PNG, para a aba mostrá-la interativa."""
    if getattr(_LOCAL, "busy", False) or not isinstance(fname, (str, Path)):
        return
    path = Path(fname)
    if path.suffix.lower() != ".png":
        return
    try:
        import pickle

        target = live_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as fh:
            pickle.dump(fig, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # noqa: BLE001 - figura com algo não serializável: fica só o PNG
        logger.debug("Figura %s sem cópia interativa: %s", path.name, exc)
        try:
            live_path(path).unlink(missing_ok=True)
        except OSError:
            pass


def _savefig(self: Figure, fname, *args, **kwargs):
    result = _savefig_formats(self, fname, *args, **kwargs)
    _save_live(self, fname)
    return result


def _savefig_formats(self: Figure, fname, *args, **kwargs):
    cfg = _FIG_STATE["cfg"]
    if (cfg is None or not getattr(cfg, "report_style", False) or getattr(_LOCAL, "busy", False)
            or not isinstance(fname, (str, Path))):
        return _ORIGINAL_SAVEFIG(self, fname, *args, **kwargs)
    path = Path(fname)
    _LOCAL.busy = True
    try:
        with _report_look(self, cfg):
            kwargs.setdefault("bbox_inches", "tight")
            kwargs.pop("format", None)
            first = dict(kwargs)
            if path.suffix.lower() == ".png":
                first["dpi"] = cfg.dpi
            result = _ORIGINAL_SAVEFIG(self, path, *args, **first)
            for ext in cfg.formats:
                ext = ext.lower().lstrip(".")
                if ("." + ext) == path.suffix.lower():
                    continue
                extra = dict(kwargs)
                if ext == "png":
                    extra["dpi"] = cfg.dpi
                else:
                    extra.pop("dpi", None)
                try:
                    _ORIGINAL_SAVEFIG(self, path.with_suffix("." + ext), *args, **extra)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Cópia %s de %s falhou: %s", ext, path.name, exc)
        return result
    finally:
        _LOCAL.busy = False

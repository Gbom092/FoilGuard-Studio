"""Páginas montadas a partir de uma lista de campos (interface PySide6).

* :class:`SpecPage`: parâmetros (``sections``) + rodar uma análise própria +
  resultados (tabela de grandezas e gráficos).
* :class:`LinkedPage`: parâmetros que entram na análise de *outra* página
  (``source``); o botão roda aquela análise e o resultado dela aparece aqui.
  É o caso de Estrutura, Decolagem e Estabilidade, que são parte da análise
  completa da aeronave, e de Peso, V-n, Dinâmica e Controle, da análise de voo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QLabel, QTableWidgetItem, QVBoxLayout

from gui_qt.forms import Form, S
from gui_qt.pages.base import BasePage
from gui_qt.widgets import Card, ChartDeck, hint, table

Rows = List[Tuple[str, Any]]


def image_painter(path: Path) -> Callable[[Any], Any]:
    """Mostra um PNG salvo pela análise (o mesmo do relatório) sem deformar."""

    def paint(_fig):
        import matplotlib.image as mpimg
        from matplotlib.figure import Figure

        img = mpimg.imread(str(path))
        h, w = img.shape[:2]
        fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.set_axis_off()
        fig.patch.set_facecolor("white")
        return fig

    return paint


def _nice(v) -> str:
    """Valor para a tabela de resultados: ``nan`` vira "—" (não ocorreu na
    faixa analisada) em vez de aparecer como número."""
    import math as _m

    if isinstance(v, float):
        if not _m.isfinite(v):
            return "—"
        return "0" if abs(v) < 1e-9 else f"{v:.4g}"
    text = str(v)
    return "—" if text.strip().lower() in ("nan", "inf", "-inf") else text


class ResultsMixin:
    """Tabela de grandezas + gráficos, usada pelas duas páginas."""

    results_title = "Resultado"
    figures_note = "Mesmas figuras do relatório."

    def build_results(self, results: QVBoxLayout) -> None:
        self.deck = ChartDeck("Gráficos")
        self.deck.available = True
        self.deck.set_views("Gráficos", [])
        results.addWidget(self.deck, 3)
        card = Card(self.results_title)
        self.summary = table(["Grandeza", "Valor"])
        self.summary.setSelectionMode(QAbstractItemView.NoSelection)
        self.summary.setMinimumHeight(140)
        card.add(self.summary)
        self.summary_note = hint("")
        card.add(self.summary_note)
        results.addWidget(card, 2)

    def set_palette(self, palette) -> None:  # noqa: D401
        super().set_palette(palette)
        self.deck.set_palette(palette)

    def show_rows(self, rows: Rows) -> None:
        pal = getattr(self.app, "palette", None)
        warn = QColor(getattr(pal, "warn", "#F0A030"))
        self.summary.setRowCount(0)
        for k, v in rows:
            r = self.summary.rowCount()
            self.summary.insertRow(r)
            a, b = QTableWidgetItem(str(k)), QTableWidgetItem(_nice(v))
            if str(k).lower().startswith("atenção"):
                a.setForeground(warn)
                b.setForeground(warn)
                b.setToolTip(str(v))
            self.summary.setItem(r, 0, a)
            self.summary.setItem(r, 1, b)
        self.summary.resizeColumnToContents(0)
        self.summary_note.setText("" if rows else "Rode a análise para ver o resultado.")

    def figures_of(self, paths, page=None) -> List[Tuple[str, Callable, str]]:
        """Figuras dos caminhos, vivas se a análise (desta página ou de ``page``) rodou aqui."""
        owner = page if page is not None else self
        return png_figures(paths, live=getattr(owner, "live_figures", None),
                           palette=lambda: getattr(self.app, "palette", None))

    def show_figures(self, figures: Sequence[Tuple[str, Callable, str]]) -> None:
        self.deck.set_views("Gráficos", list(figures))

    # -- o que cada página fornece -------------------------------------- #
    def rows(self, result) -> Rows:
        return []

    def figures(self, result) -> List[Tuple[str, Callable, str]]:
        return []

    def show_result(self, result) -> None:
        try:
            self.show_rows(self.rows(result) if result is not None else [])
        except Exception as exc:  # noqa: BLE001
            self.show_rows([("atenção", f"resumo indisponível: {exc}")])
        try:
            self.show_figures(self.figures(result) if result is not None else [])
        except Exception as exc:  # noqa: BLE001
            self.show_figures([])
            self.log.append_line("WARNING", f"Gráficos indisponíveis: {exc}")


def live_painter(blob: bytes, fallback: Optional[Path] = None) -> Callable[[Any], Any]:
    """A figura da análise, reaberta viva e posta nas cores do tema."""
    cache: dict = {}

    def paint(_fig):
        from gui_qt.figure_theme import themify
        from gui_qt.live_figures import load

        fn = getattr(paint, "palette_fn", None)
        pal = fn() if fn else None
        key = getattr(pal, "name", "")
        if key not in cache:
            try:
                fig = load(blob)
            except Exception:  # noqa: BLE001 - versão diferente do matplotlib etc.
                if fallback is not None and Path(fallback).is_file():
                    return image_painter(Path(fallback))(_fig)
                raise
            if pal is not None:
                themify(fig, pal)
            cache.clear()
            cache[key] = fig
        return cache[key]

    return paint


def png_figures(paths: Sequence[Path], names: Optional[dict] = None, live: Optional[dict] = None,
                palette: Any = None) -> List[Tuple[str, Callable, str]]:
    """Figuras de uma análise: vivas (desenhadas na hora, no tema) quando a
    análise rodou nesta interface; senão, o PNG do relatório."""
    from gui_qt.live_figures import find

    out = []
    for p in paths:
        p = Path(p)
        label = (names or {}).get(p.stem, p.stem.replace("_", " "))
        blob = find(live or {}, p)
        if blob is not None:
            painter = live_painter(blob, p)
            painter.palette_fn = palette if callable(palette) else (lambda pal=palette: pal)
            out.append((label, painter, "Gerado na hora pela análise (zoom e cores do tema)."))
        elif p.is_file():
            out.append((label, image_painter(p), f"Imagem salva do relatório: {p.name} (rode de novo para ver o "
                                                 "gráfico vivo)."))
    return out


class SpecPage(ResultsMixin, BasePage):
    """Parâmetros declarados em ``sections`` + análise própria."""

    sections: Sequence[S] = ()
    uses_folder = True

    def build_form(self, form: QVBoxLayout) -> None:
        self.extra_form_top(form)
        self.form_spec = Form(self.sections)
        self.form_spec.build(form)
        self.extra_form(form)

    def _build_folder_card(self) -> None:
        if self.uses_folder:
            super()._build_folder_card()
        else:
            from PySide6.QtWidgets import QLineEdit

            # Campos que a base espera, sem cartão (a página não lê pasta).
            self.folder = QLineEdit()
            self.filter = QLineEdit()
            self.folder_info = QLabel("")

    def extra_form_top(self, form: QVBoxLayout) -> None:
        pass

    def extra_form(self, form: QVBoxLayout) -> None:
        pass

    def load_from_config(self, config) -> None:
        if self.uses_folder:
            super().load_from_config(config)
        self.form_spec.load(config)

    def apply_to_config(self, config) -> None:
        self.form_spec.apply(config)

    def on_success(self, result) -> None:
        self.show_result(result)

    def clear_result(self) -> None:
        super().clear_result()
        self.show_result(None)


class LinkedPage(ResultsMixin, BasePage):
    """Parâmetros de outra análise (``source``), com o resultado dela."""

    sections: Sequence[S] = ()
    source = "aircraft_tab"
    uses_folder = False
    #: Opção (caminho da config, booleana) sem a qual esta página não tem o que
    #: mostrar: rodar daqui liga a opção em vez de devolver um resultado vazio.
    main_switch = ""

    def _build_outputs_card(self) -> None:
        # As saídas (gráficos, relatório) são as da análise de origem.
        from PySide6.QtWidgets import QCheckBox

        self.generate_plots = QCheckBox()
        self.generate_report = QCheckBox()

    def build_form(self, form: QVBoxLayout) -> None:
        self.extra_form_top(form)
        self.form_spec = Form(self.sections)
        self.form_spec.build(form)
        self.extra_form(form)

    def _build_folder_card(self) -> None:
        from PySide6.QtWidgets import QLineEdit

        self.folder = QLineEdit()
        self.filter = QLineEdit()
        self.folder_info = QLabel("")

    def extra_form_top(self, form: QVBoxLayout) -> None:
        pass

    def extra_form(self, form: QVBoxLayout) -> None:
        pass

    def load_from_config(self, config) -> None:
        self.form_spec.load(config)

    def apply_to_config(self, config) -> None:
        self.form_spec.apply(config)

    # -- rodar = rodar a análise da página de origem -------------------- #
    def _source_page(self):
        return getattr(self.app, "pages", {}).get(self.source)

    def start(self) -> None:
        src = self._source_page()
        if src is None:
            return
        switched_on = False
        if self.main_switch:
            try:
                box = self.form_spec.widget(self.main_switch)
                if not box.isChecked():
                    box.setChecked(True)
                    self.apply_to_config(self.app.app_config)
                    switched_on = True
            except Exception:  # noqa: BLE001
                pass
        if not getattr(self, "_wired", False):
            job = src.job
            job.log.connect(self._on_log)
            job.stage.connect(lambda s: self.progress.set_stage(s))
            job.progress.connect(self._on_progress)
            job.elapsed.connect(lambda t: self.progress.set_elapsed(t))
            job.finished.connect(self._on_finished)
            job.failed.connect(self._on_failed)
            job.cancelled.connect(self._on_cancelled)
            self._wired = True
        self.log.clear()
        try:
            for issue in self.preflight(self.app.build_config_for(self)):
                self.log.append_line("ERROR" if issue.level == "erro" else "WARNING",
                                     "Antes de rodar · " + issue.line())
        except Exception:  # noqa: BLE001
            pass
        if switched_on:
            self.log.append_line("WARNING", f"Liguei a opção principal desta página ({self.title}): sem ela a análise "
                                     "roda mas não calcula o que esta página mostra.")
        self.progress.reset()
        self.tabs.setCurrentWidget(self.progress)
        src.start()
        if src.job.running:
            self.run_button.setEnabled(False)
            self.cancel_button.setEnabled(True)

    def cancel(self) -> None:
        src = self._source_page()
        if src is not None:
            src.cancel()

    def source_result(self):
        return getattr(self._source_page(), "last_result", None)

    def source_changed(self) -> None:
        """Chamado pela janela quando a página de origem tem resultado novo."""
        result = self.source_result()
        self.show_result(result)
        if result is not None:
            self.progress.finish("Resultado da última análise")

    def showEvent(self, event) -> None:  # noqa: N802 - API do Qt
        super().showEvent(event)
        if self.summary.rowCount() == 0 and self.source_result() is not None:
            self.source_changed()

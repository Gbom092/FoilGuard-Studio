"""Componentes da interface PySide6: cartões, campos, log, progresso e gráficos."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStyle, QStyleOptionComboBox, QStylePainter, QTableWidget,
    QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)


def _num(text: str, default: Any) -> Any:
    text = (text or "").strip().replace(",", ".")
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# Estrutura
# --------------------------------------------------------------------------- #

class Card(QFrame):
    """Cartão com título; ``collapsible`` mostra ▸/▾ e começa fechado se ``open=False``."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None, collapsible: bool = False,
                 open: bool = True) -> None:  # noqa: A002 - nome natural aqui
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        self._title = title
        self.toggle: Optional[QPushButton] = None
        if title and collapsible:
            self.toggle = QPushButton()
            self.toggle.setObjectName("CardToggle")
            self.toggle.setCursor(Qt.PointingHandCursor)
            self.toggle.clicked.connect(lambda: self.set_open(not self.body.isVisible()))
            outer.addWidget(self.toggle)
        elif title:
            label = QLabel(title)
            label.setObjectName("CardTitle")
            outer.addWidget(label)
        self.body = QWidget()
        self.body.setObjectName("CardBody")
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(8)
        outer.addWidget(self.body)
        if self.toggle is not None:
            self.set_open(open)

    def set_open(self, value: bool) -> None:
        self.body.setVisible(value)
        if self.toggle is not None:
            self.toggle.setText(("▾  " if value else "▸  ") + self._title)

    def add(self, widget: QWidget) -> QWidget:
        self.layout_.addWidget(widget)
        return widget

    def add_layout(self, layout) -> None:
        self.layout_.addLayout(layout)


class FormScroll(QScrollArea):
    """Coluna do formulário: rola na vertical e nunca fica mais estreita do que
    os campos, então nada passa por baixo da coluna ao lado."""

    LIMIT = 640

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    def setWidget(self, widget: QWidget) -> None:  # noqa: N802 - API do Qt
        super().setWidget(widget)
        widget.installEventFilter(self)
        self._fit()

    def _fit(self) -> None:
        w = self.widget()
        if w is None:
            return
        need = w.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()
        need = min(max(need, 430), self.LIMIT)
        if need != self.minimumWidth():
            self.setMinimumWidth(need)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - API do Qt
        if obj is self.widget() and event.type() in (QEvent.LayoutRequest, QEvent.Show, QEvent.StyleChange,
                                                     QEvent.FontChange):
            self._fit()
        return super().eventFilter(obj, event)


class ResultScroll(QScrollArea):
    """Coluna dos resultados: numa tela pequena rola, em vez de empurrar a janela
    para fora da tela ou cobrir o formulário."""

    def __init__(self, widget: QWidget) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setWidget(widget)
        self.setMinimumSize(320, 200)


def hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Hint")
    label.setWordWrap(True)
    return label


def rule() -> QFrame:
    line = QFrame()
    line.setObjectName("Rule")
    return line


def pill(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Pill")
    return label


def keep_units(label: str) -> str:
    """Impede a quebra de linha dentro da unidade: ``[m/s]`` não vira ``[m/`` e ``s]``."""
    return re.sub(r"\[[^\]]{1,14}\]", lambda m: m.group(0).replace(" ", "\u00a0").replace("/", "/\u2060"), label)


class ComboBox(QComboBox):
    """Combobox que termina o texto em reticências quando ele não cabe, com o
    texto inteiro na dica (o do Qt corta a letra no meio)."""

    def paintEvent(self, _event) -> None:  # noqa: N802 - API do Qt
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        painter.drawComplexControl(QStyle.CC_ComboBox, opt)
        room = self.style().subControlRect(QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self).width() - 4
        full = opt.currentText
        opt.currentText = opt.fontMetrics.elidedText(full, Qt.ElideRight, room)
        self._cut = opt.currentText != full
        painter.drawControl(QStyle.CE_ComboBoxLabel, opt)

    def event(self, event) -> bool:
        if event.type() == QEvent.ToolTip and getattr(self, "_cut", False):
            tip = self.currentText() + ("\n" + self.toolTip() if self.toolTip() else "")
            QToolTip.showText(event.globalPos(), tip, self)
            return True
        return super().event(event)


class Grid(QGridLayout):
    """Grade de rótulo + campo, com quantas colunas couberem (``columns`` pares rótulo/campo)."""

    def __init__(self, columns: int = 2) -> None:
        super().__init__()
        self.columns = columns
        self.setHorizontalSpacing(10)
        self.setVerticalSpacing(7)
        self._n = 0
        for k in range(columns):
            self.setColumnStretch(2 * k + 1, 1)

    def add(self, label: str, widget: QWidget, tooltip: str = "") -> QWidget:
        row, col = divmod(self._n, self.columns)
        lab = QLabel(keep_units(label))
        lab.setWordWrap(True)
        if tooltip:
            lab.setToolTip(tooltip)
            widget.setToolTip(tooltip)
        self.addWidget(lab, row, 2 * col)
        self.addWidget(widget, row, 2 * col + 1)
        self._n += 1
        return widget

    def add_wide(self, widget: QWidget) -> QWidget:
        row = (self._n + self.columns - 1) // self.columns
        self.addWidget(widget, row, 0, 1, 2 * self.columns)
        self._n = (row + 1) * self.columns
        return widget


# --------------------------------------------------------------------------- #
# Campos com leitura tolerante (vírgula decimal, vazio = padrão)
# --------------------------------------------------------------------------- #

class NumField(QLineEdit):
    def __init__(self, value: Any = "", kind: str = "float", width: int = 90) -> None:
        super().__init__()
        self.kind = kind
        self.setMaximumWidth(width)
        self.setMinimumWidth(min(width, 50))
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.set(value)

    def set(self, value: Any) -> None:
        if value is None or value == "":
            self.setText("")
        elif self.kind == "int":
            self.setText(str(int(round(float(value)))))
        else:
            self.setText(f"{float(value):g}")

    def get(self, default: Any = None) -> Any:
        v = _num(self.text(), default)
        if v is None or v is default:
            return default
        return int(round(v)) if self.kind == "int" else float(v)


class TextField(QLineEdit):
    def __init__(self, value: str = "", width: int = 0) -> None:
        super().__init__(str(value or ""))
        if width:
            self.setMinimumWidth(width)

    def set(self, value: Any) -> None:
        self.setText("" if value is None else str(value))

    def get(self, default: Any = "") -> str:
        return self.text().strip() or default


class Choice(ComboBox):
    """Combobox com rótulos legíveis e valores internos."""

    def __init__(self, options: Mapping[str, str] | Sequence[str]) -> None:
        super().__init__()
        # Não deixa o texto mais longo da lista ditar a largura mínima da coluna,
        # mas ocupa o espaço que houver.
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        items = options.items() if isinstance(options, Mapping) else [(o, o) for o in options]
        for value, label in items:
            self.addItem(label, value)

    def set(self, value: Any) -> None:
        i = self.findData(value)
        if i < 0:
            i = self.findText(str(value))
        if i >= 0:
            self.setCurrentIndex(i)

    def get(self) -> Any:
        return self.currentData()


# --------------------------------------------------------------------------- #
# Tabela de métricas do TOPSIS
# --------------------------------------------------------------------------- #

CRITERIA = {"benefit": "benefício", "cost": "custo", "target": "alvo",
            "min_bound": "piso obrigatório", "max_bound": "teto obrigatório"}


class MetricsTable(QTableWidget):
    """Usar · Métrica · Tipo · Peso · Alvo · Limite (mesma semântica da tabela do Tkinter)."""

    changed = Signal()

    def __init__(self, available: Mapping[str, str]) -> None:
        super().__init__(len(available), 6)
        self.available = dict(available)
        self.setHorizontalHeaderLabels(["", "Métrica", "Tipo", "Peso", "Alvo", "Limite"])
        self.verticalHeader().setVisible(False)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QTableWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        head = self.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.Interactive)
        head.setSectionResizeMode(1, QHeaderView.Stretch)
        head.setMinimumSectionSize(30)
        for c, w in ((0, 34), (2, 118), (3, 58), (4, 58), (5, 58)):
            self.setColumnWidth(c, w)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.rows: Dict[str, Dict[str, Any]] = {}
        for r, (name, description) in enumerate(self.available.items()):
            box = QCheckBox()
            box.stateChanged.connect(self._toggled)
            holder = QWidget()
            lay = QHBoxLayout(holder)
            lay.setContentsMargins(6, 0, 0, 0)
            lay.addWidget(box)
            self.setCellWidget(r, 0, holder)
            item = QTableWidgetItem(name)
            item.setFlags(Qt.ItemIsEnabled)
            item.setToolTip(f"{name}: {description}")
            self.setItem(r, 1, item)
            crit = Choice(CRITERIA)
            crit.currentIndexChanged.connect(lambda *_: self.changed.emit())
            self.setCellWidget(r, 2, crit)
            fields = {}
            for c, key in ((3, "weight"), (4, "target"), (5, "bound")):
                f = NumField("", width=58)
                f.setFrame(False)
                f.textEdited.connect(lambda *_: self.changed.emit())
                self.setCellWidget(r, c, f)
                fields[key] = f
            self.rows[name] = {"enabled": box, "criterion": crit, **fields}
        self.resizeRowsToContents()

    def _toggled(self, *_):
        self._shade()
        self.changed.emit()

    def _shade(self) -> None:
        for name, row in self.rows.items():
            on = row["enabled"].isChecked()
            for key in ("criterion", "weight", "target", "bound"):
                row[key].setEnabled(on)

    def load(self, metrics: Mapping[str, Any]) -> None:
        for name, row in self.rows.items():
            spec = metrics.get(name)
            row["enabled"].blockSignals(True)
            row["enabled"].setChecked(spec is not None and getattr(spec, "enabled", True))
            row["enabled"].blockSignals(False)
            row["criterion"].set(getattr(spec, "criterion", "benefit") if spec is not None else "benefit")
            row["weight"].set(getattr(spec, "weight", 0.10) if spec is not None else 0.10)
            row["target"].set(getattr(spec, "target", None) if spec is not None else None)
            row["bound"].set(getattr(spec, "bound", None) if spec is not None else None)
        self._shade()
        self.changed.emit()

    def collect(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for name, row in self.rows.items():
            if not row["enabled"].isChecked():
                continue
            out[name] = {"criterion": row["criterion"].get(), "weight": row["weight"].get(0.1),
                         "target": row["target"].get(None), "bound": row["bound"].get(None)}
        return out

    def weight_sum(self) -> float:
        return sum((spec["weight"] or 0.0) for spec in self.collect().values())

    def normalize_weights(self) -> None:
        enabled = [r for r in self.rows.values() if r["enabled"].isChecked()]
        total = sum(r["weight"].get(0.0) or 0.0 for r in enabled)
        if total <= 0:
            return
        for r in enabled:
            r["weight"].setText(f"{(r['weight'].get(0.0) or 0.0) / total:.4f}")
        self.changed.emit()


# --------------------------------------------------------------------------- #
# Log e progresso
# --------------------------------------------------------------------------- #

class LogView(QPlainTextEdit):
    """Log com hora e cor por nível."""

    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPointSizeF(9)
        self.setFont(font)
        self.colors = {"WARNING": "#F0A030", "ERROR": "#E36FA8", "CRITICAL": "#E36FA8"}

    def set_colors(self, warn: str, error: str) -> None:
        self.colors = {"WARNING": warn, "ERROR": error, "CRITICAL": error}

    def append_line(self, level: str, message: str) -> None:
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.End)
        fmt = QTextCharFormat()
        color = self.colors.get(level)
        if color:
            fmt.setForeground(QColor(color))
        stamp = time.strftime("%H:%M:%S")
        tag = "" if level == "INFO" else f" [{level}]"
        cursor.insertText(f"[{stamp}]{tag} {message}\n", fmt)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()


class RunBar(QWidget):
    """Barra fixa em cima do botão de rodar: porcentagem, tempo decorrido e o que
    falta, estimado pelas últimas execuções desta página (:mod:`core.eta`)."""

    STORE = "run_times"

    def __init__(self, key: str) -> None:
        super().__init__()
        self.key = key
        self.clock = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 0, 8, 0)
        lay.setSpacing(3)
        top = QHBoxLayout()
        self.left = QLabel("")
        self.right = QLabel("")
        self.right.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.left)
        top.addWidget(self.right, 1)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        lay.addWidget(self.bar)
        self.detail = QLabel("")
        self.detail.setObjectName("Hint")
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.detail)
        self._stage = self._item = ""
        self.idle()

    def _history(self) -> list:
        from gui import prefs

        return (prefs.get(self.STORE, {}) or {}).get(self.key) or []

    def idle(self) -> None:
        from core import eta

        t = eta.expected_total(self._history())
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.left.setText("Pronto para rodar")
        self.right.setText(f"costuma levar ≈ {eta.rough(t)}" if t == t else "")
        self.detail.setText("")

    # -- eventos (os mesmos do ProgressStrip) ------------------------------ #
    def begin(self) -> None:
        from core import eta

        self.clock = eta.RunClock(self._history())
        self._stage, self._item = "preparando", ""
        self.bar.setRange(0, 0)
        self._render()

    def stage(self, name: str) -> None:
        self._stage, self._item = name, ""
        if self.clock is not None:
            self.clock.stage(name)
        self._render()

    def items(self, done: int, total: int, item: str) -> None:
        self._item = item
        if self.clock is not None:
            self.clock.progress(done, total)
        self._render()

    def tick(self, seconds: float) -> None:
        if self.clock is not None:
            self.clock.tick(seconds)
            self._render()

    def save(self) -> None:
        """Guarda os tempos desta execução (só das que terminaram bem)."""
        if self.clock is None or self.clock.now < 0.5:
            return
        from core import eta
        from gui import prefs

        prefs.set(self.STORE, eta.remember(prefs.get(self.STORE, {}) or {}, self.key, self.clock.finished()))

    def end(self, text: str) -> None:
        from core import eta

        took = self.clock.now if self.clock is not None else 0.0
        self.clock = None
        good = text.startswith(("Concluído", "Resultado")) and took > 0
        if not good and not took:
            self.idle()
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000 if good else 0)
        self.left.setText("100 %  ·  Concluído" if good else text)
        self.right.setText(f"levou {eta.clock(took)}" if good else f"parou depois de {eta.clock(took)}")
        self.detail.setText("")

    def _render(self) -> None:
        from core import eta

        if self.clock is None:
            return
        e = self.clock.estimate()
        known = e.fraction == e.fraction
        if known:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * e.fraction))
        else:
            self.bar.setRange(0, 0)               # vaivém: ainda não há como estimar
        percent = f"{100 * e.fraction:.0f} %" + ("" if e.whole else " da etapa") + "  ·  " if known else ""
        self.left.setText(f"{percent}{eta.clock(e.elapsed)}")
        if e.remaining == e.remaining:
            left = "terminando…" if e.remaining < 3 and e.whole else f"faltam ≈ {eta.rough(e.remaining)}"
            self.right.setText(left + ("" if e.whole else " nesta etapa"))
        else:
            self.right.setText("calculando o tempo…")
        tip = "" if e.whole else "Primeira vez nesta página: a estimativa do total aparece a partir da próxima."
        self.setToolTip(tip or "Estimado pelas últimas execuções desta página neste computador.")
        count = f"  ·  {self.clock.done}/{self.clock.total}" if self.clock.total else ""
        text = f"{self._stage}{count}" + (f"  ·  {self._item}" if self._item else "")
        self.detail.setText(self.detail.fontMetrics().elidedText(text, Qt.ElideRight, max(self.detail.width(), 200)))


class ProgressStrip(QWidget):
    """• etapa · n/total · item · tempo, com a barra embaixo.

    ``mirror`` é a :class:`RunBar` da página, que recebe os mesmos eventos."""

    mirror: Optional[RunBar] = None

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        self.line = QLabel("Pronto.")
        self.line.setWordWrap(True)
        self.item = QLabel("")
        self.item.setObjectName("Muted")
        self.item.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        lay.addWidget(self.line)
        lay.addWidget(self.bar)
        lay.addWidget(self.item)
        lay.addStretch(1)
        self.stage = ""
        self.done = 0
        self.total = 0
        self.failures = 0
        self.elapsed = 0.0

    def reset(self) -> None:
        self.stage, self.done, self.total, self.failures, self.elapsed = "preparando", 0, 0, 0, 0.0
        self.bar.setRange(0, 0)  # indeterminada até o primeiro progresso
        if self.mirror is not None:
            self.mirror.begin()
        self.item.setText("")
        self._render()

    def set_stage(self, name: str) -> None:
        self.stage = name
        if self.mirror is not None:
            self.mirror.stage(name)
        self._render()

    def set_progress(self, done: int, total: int, item: str, status: str) -> None:
        self.done, self.total = done, total
        if self.mirror is not None:
            self.mirror.items(done, total, item)
        if str(status).startswith("failed"):
            self.failures += 1
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        if item:
            self.item.setText(f"Item atual: {item}" + (f" ({status})" if status and status != "ok" else ""))
        self._render()

    def set_elapsed(self, seconds: float) -> None:
        self.elapsed = seconds
        if self.mirror is not None:
            self.mirror.tick(seconds)
        self._render()

    def finish(self, text: str) -> None:
        self.stage = text
        if self.mirror is not None:
            self.mirror.end(text)
        if self.total:
            # Terminou: a contagem fecha (as etapas finais, como gráficos e
            # relatório, nem sempre avisam o último passo).
            self.done = max(self.done, self.total - self.failures)
        self.item.setText("")
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        self._render()

    def _render(self) -> None:
        parts = [self.stage or "Pronto."]
        if self.total:
            parts.append(f"{self.done}/{self.total} concluídos")
        if self.failures:
            parts.append(f"{self.failures} falha(s)")
        if self.elapsed:
            m, s = divmod(int(self.elapsed), 60)
            parts.append(f"{m}m{s:02d}s" if m else f"{s}s")
        self.line.setText("●  " + "  •  ".join(parts))


# --------------------------------------------------------------------------- #
# Gráfico matplotlib embutido, nas cores do tema
# --------------------------------------------------------------------------- #

class Chart(Card):
    """Cartão com um gráfico; ``draw(fn)`` redesenha com o tema atual."""

    def __init__(self, title: str, empty_text: str = "Rode a análise para ver o gráfico.") -> None:
        super().__init__(title)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.figure = Figure(figsize=(4.6, 3.0), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(220)
        self.add(self.canvas)
        self.empty_text = empty_text
        self._painter: Optional[Callable[[Any], None]] = None
        self.palette = None

    def set_palette(self, palette) -> None:
        self.palette = palette
        self.redraw()

    def draw(self, painter: Optional[Callable[[Any], None]]) -> None:
        self._painter = painter
        self.redraw()

    def redraw(self) -> None:
        import matplotlib

        from gui_qt.theme import mpl_style

        if self.palette is None:
            return
        with matplotlib.rc_context(mpl_style(self.palette)):
            self.figure.clear()
            self.figure.set_facecolor(self.palette.card)
            ax = self.figure.add_subplot(111)
            if self._painter is None:
                ax.set_axis_off()
                ax.text(0.5, 0.5, self.empty_text, ha="center", va="center", color=self.palette.muted,
                        transform=ax.transAxes)
            else:
                try:
                    self._painter(ax)
                except Exception as exc:  # noqa: BLE001 - gráfico nunca derruba a interface
                    ax.clear()
                    ax.set_axis_off()
                    ax.text(0.5, 0.5, f"Gráfico indisponível: {exc}", ha="center", va="center",
                            color=self.palette.muted, transform=ax.transAxes, wrap=True)
            self.canvas.draw_idle()


def table(headers: Iterable[str]) -> QTableWidget:
    t = QTableWidget(0, len(list(headers)))
    t.setHorizontalHeaderLabels(list(headers))
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectRows)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def fill_table(t: QTableWidget, rows: List[List[Any]], numeric_from: int = 2) -> None:
    t.setRowCount(0)
    for values in rows:
        r = t.rowCount()
        t.insertRow(r)
        for c, v in enumerate(values):
            item = QTableWidgetItem(str(v))
            if c >= numeric_from and c < len(values) - 1:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            t.setItem(r, c, item)
    t.resizeColumnsToContents()
    t.horizontalHeader().setStretchLastSection(True)


class _FitArea(QWidget):
    """Mostra uma figura pronta (dos módulos de relatório) sem deformar.

    O tamanho em polegadas da figura fica fixo; ao redimensionar muda só a
    resolução, como um zoom, e a figura fica centralizada (como o ``ZoomFigure``
    da interface clássica).
    """

    MAX_WIDTH_IN = 12.0
    READABLE_DPI = 85.0
    MIN_SHRINK = 0.75

    def __init__(self) -> None:
        super().__init__()
        self.canvas = None
        self.fig = None
        self.w_in = self.h_in = 1.0

    def set_figure(self, fig, background: str) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        if self.canvas is not None:
            self.canvas.setParent(None)
            self.canvas.deleteLater()
        self.fig = fig
        w0, h0 = (float(v) for v in fig.get_size_inches())
        k = min(1.0, self.MAX_WIDTH_IN / w0)
        self.full = (w0 * k, h0 * k)
        self.w_in, self.h_in = self.full
        fig.set_size_inches(self.w_in, self.h_in, forward=False)
        self.canvas = FigureCanvasQTAgg(fig)
        self.canvas.setParent(self)
        self.setStyleSheet(f"background: {background};")
        self.canvas.show()
        self._fit()

    def _wrap_titles(self) -> None:
        """Quebra o título do gráfico que não cabe na coluna dele (senão um cobre o outro)."""
        import textwrap

        top = getattr(self.fig, "_suptitle", None)
        if top is not None and top.get_text():
            if not hasattr(top, "_fg_text"):
                top._fg_text = top.get_text()
            top.set_text("\n".join(textwrap.wrap(top._fg_text, max(20, int(
                0.96 * self.w_in * 72 / (0.56 * top.get_fontsize()))))))
        for ax in self.fig.axes:
            spec = ax.get_subplotspec()
            title = ax.title
            if not hasattr(title, "_fg_text"):
                title._fg_text = title.get_text()
            if spec is None or not title._fg_text or "$" in title._fg_text:
                continue
            share = len(spec.colspan) / spec.get_gridspec().ncols
            chars = max(12, int(0.92 * share * self.w_in * 72 / (0.56 * title.get_fontsize())))
            title.set_text("\n".join(textwrap.wrap(title._fg_text, chars)))

    def resizeEvent(self, event) -> None:  # noqa: N802 - API do Qt
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self.canvas is None or self.width() < 20 or self.height() < 20:
            return
        # Painel estreito: a figura do relatório (até 12 pol) encolhida deixava a
        # letra ilegível. Com layout automático dá para usar menos polegadas.
        from matplotlib.layout_engine import ConstrainedLayoutEngine

        if self.fig.get_layout_engine() is None and self.fig.axes and \
                all(ax.get_subplotspec() is not None for ax in self.fig.axes):
            self.fig.set_layout_engine("constrained")   # margens fixas cortavam título e nomes longos
        if isinstance(self.fig.get_layout_engine(), ConstrainedLayoutEngine):
            w, h = self.full
            k = min(max(min(self.width() / w, self.height() / h) / self.READABLE_DPI, self.MIN_SHRINK), 1.0)
            self.w_in, self.h_in = w * k, h * k
            # Sobra altura: usa, porque aumenta os gráficos sem mexer na letra.
            self.h_in = max(self.h_in, min(self.w_in * self.height() / self.width(), 1.35 * self.h_in))
            if getattr(self.fig, "_fg_solo", False):
                self.h_in = 3.4
                self.w_in = self.h_in * min(max(self.width() / self.height(), 1.2), 2.6)
            self._wrap_titles()
        dpi = max(30.0, 0.985 * min(self.width() / self.w_in, self.height() / self.h_in))
        ratio = float(self.canvas.devicePixelRatioF() or 1.0)
        self.fig._original_dpi = dpi
        self.fig._set_dpi(dpi * ratio, forward=False)
        w, h = int(round(self.w_in * dpi)), int(round(self.h_in * dpi))
        self.canvas.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, w, h)
        self.fig.set_size_inches(self.w_in, self.h_in, forward=False)
        self.canvas.draw_idle()


class PlotCanvas(QWidget):
    """Gráfico do tema atual.

    ``painter(fig)`` desenha na figura da área. Se ``painter`` devolver uma
    ``Figure`` pronta (os gráficos do relatório), ela é mostrada no lugar, com
    a cor do tema e sem deformar.
    """

    def __init__(self, empty_text: str = "Rode a análise para ver o gráfico.") -> None:
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from PySide6.QtWidgets import QStackedLayout

        self.figure = Figure(figsize=(6.0, 3.4), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(240)
        self.fit = _FitArea()
        self.fit.setMinimumHeight(240)
        self.stack = QStackedLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(self.canvas)
        self.stack.addWidget(self.fit)
        self.empty_text = empty_text
        self.palette = None
        self._painter: Optional[Callable[[Any], Any]] = None
        from PySide6.QtCore import QTimer

        # Ao redimensionar, refaz o desenho (gráficos que se arrumam conforme a
        # largura, como a lista ao lado do perfil, precisam do tamanho novo).
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(180)
        self._resize_timer.timeout.connect(self._resized)
        self._last_size = None
        #: Quadro mostrado (−1 = todos) e os títulos dos quadros da figura.
        self.panel = -1
        self.panel_titles: list = []
        self.setMinimumHeight(240)

    def _isolate(self, fig, ready: bool):
        """A figura só com o quadro escolhido; ``ready``: figura pronta, que o
        desenhista guarda para a próxima vez, então o corte é feito numa cópia."""
        import pickle

        from gui_qt.live_figures import load
        from gui_qt.panels import panels, solo

        try:
            self.panel_titles = [t for t, _a in panels(fig)]
            if 0 <= self.panel < len(self.panel_titles):
                fig = load(pickle.dumps(fig)) if ready else fig
                solo(fig, self.panel, ready)
        except Exception:  # noqa: BLE001 - figura fora do padrão aparece inteira
            self.panel_titles = []
        return fig

    def resizeEvent(self, event) -> None:  # noqa: N802 - API do Qt
        super().resizeEvent(event)
        if self._painter is not None and self.stack.currentWidget() is self.canvas:
            self._resize_timer.start()

    def _resized(self) -> None:
        size = (self.width(), self.height())
        if size != self._last_size:
            self._last_size = size
            self.redraw()

    def set_palette(self, palette) -> None:
        self.palette = palette

    def draw(self, painter: Optional[Callable[[Any], Any]]) -> None:
        self._painter = painter
        self.redraw()

    def redraw(self) -> None:
        import matplotlib
        from matplotlib.figure import Figure

        from gui_qt.theme import mpl_style

        if self.palette is None:
            return
        out = None
        self.panel_titles = []
        with matplotlib.rc_context(mpl_style(self.palette)):
            self.figure.clear()
            self.figure.set_layout_engine("constrained")
            self.figure.set_facecolor(self.palette.card)
            if self._painter is None:
                ax = self.figure.add_subplot(111)
                ax.set_axis_off()
                ax.text(0.5, 0.5, self.empty_text, ha="center", va="center", color=self.palette.muted,
                        transform=ax.transAxes)
            else:
                try:
                    out = self._painter(self.figure)
                except Exception as exc:  # noqa: BLE001 - gráfico nunca derruba a interface
                    out = None
                    self.figure.clear()
                    ax = self.figure.add_subplot(111)
                    ax.set_axis_off()
                    ax.text(0.5, 0.5, f"Gráfico indisponível: {exc}", ha="center", va="center",
                            color=self.palette.muted, transform=ax.transAxes, wrap=True)
        if self._painter is not None:
            ready = isinstance(out, Figure)
            fig = self._isolate(out if ready else self.figure, ready)
            out = fig if ready else out
        if isinstance(out, Figure):
            self.fit.set_figure(out, self.palette.card)
            self.stack.setCurrentWidget(self.fit)
            return
        self.stack.setCurrentWidget(self.canvas)
        self.canvas.draw_idle()


class ChartDeck(Card):
    """Cartão com abas de grupos de gráficos e, em cada aba, um seletor de gráfico.

    ``add_view(grupo, rótulo, painter, explicação, controles)``: ``painter(fig)``
    desenha o gráfico. Só a aba visível é redesenhada; as outras ficam marcadas e
    redesenham quando abertas.
    """

    def __init__(self, title: str) -> None:
        super().__init__(title)
        from PySide6.QtWidgets import QStackedWidget, QTabWidget

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setElideMode(Qt.ElideNone)
        self.tabs.currentChanged.connect(lambda _i: self._refresh_current())
        self.add(self.tabs)
        self.groups: Dict[str, Dict[str, Any]] = {}
        self.available = False
        self.palette = None

    def corner(self, widget: QWidget) -> None:
        self.tabs.setCornerWidget(widget, Qt.TopRightCorner)

    def _group(self, name: str) -> Dict[str, Any]:
        if name in self.groups:
            return self.groups[name]
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(6)
        row = QHBoxLayout()
        row.addWidget(QLabel("Gráfico:"))
        combo = ComboBox()
        # Mostra o nome inteiro quando há espaço, mas não alarga a coluna por ele.
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.setMinimumWidth(150)
        combo.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        row.addWidget(combo, 100)
        inline = QHBoxLayout()
        inline.setContentsMargins(0, 0, 0, 0)
        row.addLayout(inline)
        row.addStretch(1)
        big = QPushButton("⤢  Abrir em janela")
        big.setToolTip("Mostra este gráfico numa janela própria, maior (dá para maximizar).")
        big.clicked.connect(self.open_window)
        row.addWidget(big)
        lay.addLayout(row)
        # Controles largos (vários campos) vão numa linha própria, embaixo.
        wide = QWidget()
        wide_lay = QHBoxLayout(wide)
        wide_lay.setContentsMargins(0, 0, 0, 0)
        wide.setVisible(False)
        lay.addWidget(wide)
        canvas = PlotCanvas()
        canvas.set_palette(self.palette)
        # Figura com vários gráficos: uma aba para cada quadro, no tamanho cheio.
        from PySide6.QtWidgets import QTabBar

        bar = QTabBar()
        bar.setDrawBase(False)
        bar.setElideMode(Qt.ElideNone)
        bar.setUsesScrollButtons(True)
        bar.setExpanding(False)
        bar.setVisible(False)
        bar.currentChanged.connect(lambda i, n=name: self._panel_changed(n, i))
        lay.addWidget(bar)
        lay.addWidget(canvas, 1)
        note = QLabel("")
        note.setObjectName("Hint")
        note.setWordWrap(True)
        lay.addWidget(note)
        g = {"combo": combo, "bar": bar, "panel": {}, "inline": inline, "wide": wide, "wide_lay": wide_lay, "controls": [], "canvas": canvas, "note": note, "views": [], "dirty": True,
             "index": self.tabs.addTab(page, name)}
        combo.currentIndexChanged.connect(lambda _i, n=name: self._view_changed(n))
        self.groups[name] = g
        return g

    def set_views(self, group: str, views: Sequence[tuple]) -> None:
        """Troca os gráficos de um grupo: ``[(rótulo, painter, explicação)]``."""
        g = self._group(group)
        current = g["combo"].currentText()
        for w in g["controls"]:
            if w is not None:
                w.setParent(None)
        g["controls"] = []
        g["views"] = []
        g["combo"].blockSignals(True)
        g["combo"].clear()
        g["combo"].blockSignals(False)
        for view in views:
            label, painter, note = view[:3]
            controls = view[3] if len(view) > 3 else None
            g["views"].append((label, painter, note))
            if controls is not None:
                lay = g["wide_lay"] if controls.sizeHint().width() > 260 else g["inline"]
                lay.addWidget(controls)
                controls.setVisible(False)
            g["controls"].append(controls)
            g["combo"].blockSignals(True)
            g["combo"].addItem(label)
            g["combo"].blockSignals(False)
        if not views:
            g["views"].append(("(sem gráficos)", None, "Os gráficos aparecem aqui depois de rodar."))
            g["controls"].append(None)
            g["combo"].addItem("(sem gráficos)")
        i = g["combo"].findText(current)
        g["combo"].setCurrentIndex(max(i, 0))
        self._view_changed(group)

    def add_view(self, group: str, label: str, painter: Callable[[Any], None], note: str = "",
                 controls: Optional[QWidget] = None) -> None:
        g = self._group(group)
        if controls is not None:
            if controls.sizeHint().width() > 260:
                g["wide_lay"].addWidget(controls)
                g["wide_lay"].addStretch(0)
            else:
                g["inline"].addWidget(controls)
            controls.setVisible(False)
        g["controls"].append(controls)
        g["views"].append((label, painter, note))
        g["combo"].blockSignals(True)
        g["combo"].addItem(label)
        g["combo"].blockSignals(False)
        if len(g["views"]) == 1:
            self._view_changed(group)

    def open_window(self) -> None:
        """Abre o gráfico atual numa janela própria (maior, maximizável)."""
        from PySide6.QtWidgets import QDialog

        name = self.tabs.tabText(self.tabs.currentIndex())
        g = self.groups.get(name)
        if g is None:
            return
        label, painter, note = g["views"][max(g["combo"].currentIndex(), 0)]
        dlg = QDialog(self.window())
        dlg.setWindowTitle(label)
        dlg.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        lay = QVBoxLayout(dlg)
        canvas = PlotCanvas()
        canvas.set_palette(self.palette)
        canvas.panel = g["canvas"].panel        # a janela abre no quadro escolhido
        lay.addWidget(canvas, 1)
        if note:
            lab = QLabel(note)
            lab.setObjectName("Hint")
            lab.setWordWrap(True)
            lay.addWidget(lab)
        dlg.resize(1400, 860)
        canvas.draw(painter if self.available else None)
        # Barra do matplotlib (zoom, arrastar, salvar) para o gráfico da janela.
        try:
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

            live = canvas.fit.canvas if canvas.stack.currentWidget() is canvas.fit else canvas.canvas
            if live is not None:
                lay.insertWidget(0, NavigationToolbar2QT(live, dlg))
        except Exception:  # noqa: BLE001
            pass
        # Figuras prontas trocam de tela: ao fechar, a aba volta a mostrá-la.
        dlg.finished.connect(lambda *_: self.refresh())
        dlg.show()

    def select(self, group: str, label: str) -> None:
        g = self.groups[group]
        self.tabs.setCurrentIndex(g["index"])
        g["combo"].setCurrentIndex([v[0] for v in g["views"]].index(label))

    def current(self) -> tuple:
        name = self.tabs.tabText(self.tabs.currentIndex())
        g = self.groups[name]
        return name, g["views"][g["combo"].currentIndex()][0]

    @staticmethod
    def _fit_note(g) -> None:
        """Reserva a altura da explicação já quebrada em linhas. A aba não repassa
        isso ao cartão, e a segunda linha cobria o pé do gráfico."""
        note = g["note"]
        width = note.width() if note.isVisible() else g["canvas"].width()
        note.setMinimumHeight(note.heightForWidth(width) if note.text() and width > 60 else 0)

    def resizeEvent(self, event) -> None:  # noqa: N802 - API do Qt
        super().resizeEvent(event)
        for g in self.groups.values():
            self._fit_note(g)

    def _view_changed(self, group: str) -> None:
        g = self.groups[group]
        k = max(g["combo"].currentIndex(), 0)
        # Só o controle do gráfico escolhido aparece (os escondidos não contam
        # no tamanho da janela).
        wide_on = False
        for i, w in enumerate(g["controls"]):
            if w is None:
                continue
            w.setVisible(i == k)
            if i == k and w.parent() is g["wide"]:
                wide_on = True
        g["wide"].setVisible(wide_on)
        g["note"].setText(g["views"][k][2])
        self._fit_note(g)
        g["dirty"] = True
        if self.tabs.currentIndex() == g["index"]:
            self._refresh_current()

    def _panel_changed(self, group: str, index: int) -> None:
        g = self.groups.get(group)
        if g is None or index < 0:
            return
        g["panel"][g["combo"].currentText()] = index - 1
        g["canvas"].panel = index - 1
        g["canvas"].redraw()

    @staticmethod
    def _load_bar(g) -> None:
        """Abas dos quadros da figura que acabou de ser desenhada."""
        bar, titles = g["bar"], g["canvas"].panel_titles
        bar.blockSignals(True)
        while bar.count():
            bar.removeTab(0)
        if titles:
            bar.addTab("Todos")
            for t in titles:
                bar.setTabToolTip(bar.addTab(t if len(t) <= 26 else t[:25] + "…"), t)
            bar.setCurrentIndex(min(max(g["canvas"].panel + 1, 0), len(titles)))
        bar.setVisible(bool(titles))
        bar.blockSignals(False)

    def set_palette(self, palette) -> None:
        self.palette = palette
        for g in self.groups.values():
            g["canvas"].set_palette(palette)
        self.refresh()

    def set_available(self, value: bool) -> None:
        self.available = value
        self.refresh()

    def refresh(self) -> None:
        """Marca tudo para redesenhar e redesenha a aba visível."""
        for g in self.groups.values():
            g["dirty"] = True
        self._refresh_current()

    def _refresh_current(self) -> None:
        if not self.groups:
            return
        name = self.tabs.tabText(self.tabs.currentIndex())
        g = self.groups.get(name)
        if g is None or not g["dirty"]:
            return
        g["dirty"] = False
        if not self.available:
            g["canvas"].draw(None)
            self._load_bar(g)
            return
        g["canvas"].panel = g["panel"].get(g["combo"].currentText(), -1)
        painter = g["views"][max(g["combo"].currentIndex(), 0)][1]
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            g["canvas"].draw(painter)
        finally:
            QApplication.restoreOverrideCursor()
        self._load_bar(g)


class RecordTable(QWidget):
    """Lista de registros editável direto na tabela (+ adicionar / − remover).

    ``columns``: ``[(chave, título, tipo, padrão)]``; tipo ``text``, ``float``,
    ``int`` ou um dicionário de opções (valor → rótulo) para uma caixa de escolha.
    """

    changed = Signal()

    def __init__(self, columns, default_row: Optional[dict] = None, height: int = 170) -> None:
        super().__init__()
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QStyledItemDelegate, QTableWidget

        self.columns = list(columns)
        self.default_row = dict(default_row or {k: d for k, _h, _t, d in self.columns})
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels([h for _k, h, _t, _d in self.columns])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hdr = self.table.horizontalHeader()
        # Colunas de texto (nomes) esticam; números e escolhas ficam no tamanho
        # do conteúdo, para os nomes não saírem cortados ("roda do ...").
        has_text = any(kind == "text" for _k, _h, kind, _d in self.columns)
        for c, (_k, _h, kind, _d) in enumerate(self.columns):
            hdr.setSectionResizeMode(c, QHeaderView.Stretch if (kind == "text" or not has_text)
                                     else QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(height)
        lay.addWidget(self.table)

        outer = self

        class _ChoiceDelegate(QStyledItemDelegate):
            def __init__(self, options, parent=None):
                super().__init__(parent)
                self.options = options

            def createEditor(self, parent, option, index):  # noqa: N802
                box = QComboBox(parent)
                for v, lab in self.options.items():
                    box.addItem(lab, v)
                return box

            def setEditorData(self, editor, index):  # noqa: N802
                i = editor.findText(index.data() or "")
                editor.setCurrentIndex(max(i, 0))

            def setModelData(self, editor, model, index):  # noqa: N802
                model.setData(index, editor.currentText())

        for c, (_k, _h, kind, _d) in enumerate(self.columns):
            if isinstance(kind, dict):
                self.table.setItemDelegateForColumn(c, _ChoiceDelegate(kind, self.table))
        self.table.itemChanged.connect(lambda *_: outer.changed.emit())
        row = QHBoxLayout()
        add, rem = QPushButton("+ adicionar"), QPushButton("− remover")
        add.clicked.connect(self.add_row)
        rem.clicked.connect(self.remove_row)
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        lay.addLayout(row)

    def _text(self, kind, value) -> str:
        if isinstance(kind, dict):
            return str(kind.get(value, value))
        if kind in ("float", "int"):
            try:
                return f"{float(value):g}"
            except (TypeError, ValueError):
                return "0"
        return str(value)

    def _value(self, kind, text):
        text = (text or "").strip()
        if isinstance(kind, dict):
            inv = {lab: v for v, lab in kind.items()}
            return inv.get(text, text)
        if kind == "float":
            try:
                return float(text.replace(",", "."))
            except ValueError:
                return 0.0
        if kind == "int":
            try:
                return int(float(text.replace(",", ".")))
            except ValueError:
                return 0
        return text

    def set(self, rows) -> None:
        from PySide6.QtWidgets import QTableWidgetItem

        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for rec in rows or []:
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, (k, _h, kind, d) in enumerate(self.columns):
                v = rec.get(k, d) if isinstance(rec, dict) else getattr(rec, k, d)
                self.table.setItem(r, c, QTableWidgetItem(self._text(kind, v)))
        self.table.blockSignals(False)

    def get(self) -> list:
        out = []
        for r in range(self.table.rowCount()):
            rec = {}
            for c, (k, _h, kind, d) in enumerate(self.columns):
                it = self.table.item(r, c)
                rec[k] = self._value(kind, it.text() if it else self._text(kind, d))
            out.append(rec)
        return out

    def add_row(self) -> None:
        self.set(self.get() + [dict(self.default_row)])
        self.changed.emit()

    def remove_row(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        data = self.get()
        del data[rows[0]]
        self.set(data)
        self.changed.emit()

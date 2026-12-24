"""Painel inicial do projeto e comparação entre duas versões."""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, List, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.dashboard import BAD, GOOD, NEUTRAL, WARN, Metric
from gui_qt.widgets import ComboBox, Card, ResultScroll, hint, pill

#: Cor e símbolo por estado (o símbolo garante a leitura sem depender da cor).
STATUS_STYLE = {GOOD: ("#3B82F6", "✓"), WARN: ("#E8A33D", "⚠"), BAD: ("#E5484D", "✕"), NEUTRAL: ("#8C8C8C", "")}


def table(columns: List[str]) -> QTableWidget:
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    h = t.horizontalHeader()
    h.setSectionResizeMode(0, QHeaderView.Stretch)
    for i in range(1, len(columns)):
        h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
    return t


def fill(t: QTableWidget, rows: List[dict]) -> None:
    cols = [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())]
    t.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, key in enumerate(cols):
            v = row.get(key, "")
            if isinstance(v, float):
                text = "—" if v != v else f"{v:+.4g}" if key.startswith("Δ") else f"{v:.4g}"
            else:
                text = str(v)
            item = QTableWidgetItem(text)
            if c:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            t.setItem(r, c, item)


class Tile(QFrame):
    def __init__(self, metric: Metric) -> None:
        super().__init__()
        self.setObjectName("Card")
        color, mark = STATUS_STYLE.get(metric.status, STATUS_STYLE[NEUTRAL])
        self.setStyleSheet(f"#Card {{ border-left: 4px solid {color}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        name = QLabel(metric.name)
        name.setObjectName("Hint")
        lay.addWidget(name)
        value = QLabel(metric.text())
        f = value.font()
        f.setPointSizeF(f.pointSizeF() + 6)
        f.setBold(True)
        value.setFont(f)
        lay.addWidget(value)
        status = (f"{mark} {metric.status}" if mark else "") + (f" · {metric.note}" if metric.note else "")
        if status:
            s = QLabel(status.strip(" ·"))
            s.setStyleSheet(f"color: {color};")
            s.setWordWrap(True)
            lay.addWidget(s)
        self.data = metric


class _Bridge(QObject):
    ready = Signal(object)


class _NoRun:
    """O que o resto da janela espera de uma página (sem rodar análises)."""

    last_result: Any = None
    last_success_at: Optional[float] = None
    live_figures: dict = {}

    def load_from_config(self, config) -> None:
        pass

    def apply_to_config(self, config) -> None:
        pass

    def clear_result(self) -> None:
        pass

    def set_palette(self, palette) -> None:
        pass


# --------------------------------------------------------------------------- #
class HomePage(_NoRun, QWidget):
    attr = "home_page"
    title = "Painel do projeto"

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app = app
        self.metrics: List[Metric] = []
        self.issues: list = []
        self._bridge = _Bridge()
        self._bridge.ready.connect(self._show)
        self._token = 0  # só o pedido mais novo aparece
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        head = QHBoxLayout()
        t = QLabel(self.title)
        t.setObjectName("PageTitle")
        head.addWidget(t)
        head.addWidget(pill("resumo da aeronave"))
        head.addWidget(pill("checagem antes de rodar"))
        head.addStretch(1)
        b = QPushButton("Atualizar")
        b.clicked.connect(self.refresh)
        head.addWidget(b)
        root.addLayout(head)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self.body = QVBoxLayout(body)
        self.body.setSpacing(12)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self.subtitle = hint("")
        self.body.addWidget(self.subtitle)
        self.verdict_card = Card("Situação do projeto")
        self.verdict_head = QLabel("")
        self.verdict_card.add(self.verdict_head)
        self.verdict_host = QWidget()
        self.verdict_grid = QGridLayout(self.verdict_host)
        self.verdict_grid.setContentsMargins(0, 0, 0, 0)
        self.verdict_grid.setVerticalSpacing(4)
        self.verdict_grid.setHorizontalSpacing(12)
        self.verdict_grid.setColumnStretch(2, 1)
        self.verdict_card.add(self.verdict_host)
        self.verdict_card.add(hint("Lê os resultados já calculados, sem rodar nada. Se a geometria mudou depois, o item "
                                   "pede para rodar de novo."))
        self.body.addWidget(self.verdict_card)
        self.verdicts: list = []

        self.tiles_card = Card("Números da aeronave")
        self.tiles_host = QWidget()
        self.tiles = QGridLayout(self.tiles_host)
        self.tiles.setSpacing(10)
        self.tiles_card.add(self.tiles_host)
        self.source = hint("")
        self.tiles_card.add(self.source)
        self.body.addWidget(self.tiles_card)

        self.checks_card = Card("Antes de rodar")
        self.checks_label = QLabel("")
        self.checks_label.setWordWrap(True)
        self.checks_label.setTextFormat(Qt.RichText)
        self.checks_card.add(self.checks_label)
        self.body.addWidget(self.checks_card)

        go = Card("Atalhos")
        row = QHBoxLayout()
        for text, slot in (("Geometria", lambda: app.goto("geometry_page")),
                           ("Rodar a análise completa", self._run_full),
                           ("Comparar versões", lambda: app.goto("compare_page")),
                           ("Validar o solver", lambda: app.goto("validation_tab"))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        go.add_layout(row)
        self.body.addWidget(go)
        self.body.addStretch(1)

    # ------------------------------------------------------------------ #
    def on_enter(self) -> None:
        self.refresh()

    def _run_full(self) -> None:
        self.app.goto("aircraft_tab")
        page = self.app.pages.get("aircraft_tab")
        if page is not None:
            page.start()

    def refresh(self, wait: bool = False) -> None:
        """Recalcula o painel (VLM e checagem numa linha de execução à parte)."""
        app = self.app
        try:
            config = app.collect_config()
        except Exception:  # noqa: BLE001
            config = app.app_config
        plane = copy.deepcopy(getattr(app.plane, "aircraft", None))
        src = app.pages.get("aircraft_tab")
        result = getattr(src, "last_result", None)
        name = (config.project.name or "").strip() or (app.project_path.stem if app.project_path else "sem nome")
        self.subtitle.setText(f"Projeto: {name}   ·   Aeronave: {getattr(plane, 'name', '—') or '—'}")
        self._token += 1
        token = self._token
        self._show_verdict(config, plane)

        def work():
            from core import dashboard, preflight

            sm = float("nan")
            try:
                if plane is not None:
                    sm = preflight.static_margin(plane, float(config.performance.analysis3d.velocity_ms))
            except Exception:  # noqa: BLE001
                pass
            metrics = dashboard.analysis_metrics(result, config)
            have = {m.name for m in metrics}
            geo = [m for m in dashboard.geometry_metrics(plane, config, sm)
                   if not (m.name.startswith("Margem estática") and "Margem estática" in have)]
            try:
                issues = preflight.check("home_page", config, plane, with_vlm=True)
            except Exception:  # noqa: BLE001
                issues = []
            try:
                self._bridge.ready.emit((token, metrics + geo, issues, result is not None))
            except RuntimeError:  # janela fechada no meio do cálculo
                pass

        if wait:
            work()
        else:
            threading.Thread(target=work, daemon=True).start()

    def _show_verdict(self, config, plane) -> None:
        from core.verdict import headline, project_verdict

        found = {k: getattr(p, "last_result", None) for k, p in self.app.pages.items()}
        try:
            self.verdicts = project_verdict(found, config, plane)
        except Exception as exc:  # noqa: BLE001
            self.verdicts = []
            self.verdict_head.setText(f"Não deu para montar a situação do projeto: {exc}")
        while self.verdict_grid.count():
            w = self.verdict_grid.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        if not self.verdicts:
            return
        self.verdict_head.setText(headline(self.verdicts))
        labels = {GOOD: "passa", WARN: "atenção", BAD: "falha", NEUTRAL: "sem cálculo"}
        for i, v in enumerate(self.verdicts):
            color, mark = STATUS_STYLE[v.status]
            state = QLabel(f"{mark or '○'} {labels[v.status]}")
            state.setStyleSheet(f"color: {color}; font-weight: 600;")
            text = QLabel(v.text)
            text.setWordWrap(True)
            go = QPushButton(v.action)
            go.clicked.connect(lambda _=False, p=v.page: self.app.goto(p))
            for c, w in enumerate((state, QLabel(v.name), text, go)):
                self.verdict_grid.addWidget(w, i, c)

    def _show(self, payload) -> None:
        token, metrics, issues, full = payload
        if token != self._token:
            return
        self.metrics, self.issues = metrics, issues
        while self.tiles.count():
            w = self.tiles.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, m in enumerate(metrics):
            self.tiles.addWidget(Tile(m), i // 4, i % 4)
        self.source.setText("Da última análise completa (Polar e estabilidade) e da geometria atual." if full else
                            "Só a geometria e o VLM linear: rode a análise completa para ver carga útil, decolagem "
                            "e CLmax.")
        if not issues:
            self.checks_label.setText("✓ Nada a corrigir antes de rodar.")
        else:
            lines = []
            for i in issues:
                color, mark = STATUS_STYLE[BAD if i.level == "erro" else WARN]
                lines.append(f"<p><span style='color:{color}'>{'✕' if i.level == 'erro' else mark} "
                             f"{i.level.capitalize()}</span>: {i.text} <i>{i.fix}</i></p>")
            self.checks_label.setText("".join(lines))


# --------------------------------------------------------------------------- #
class ComparePage(_NoRun, QWidget):
    attr = "compare_page"
    title = "Comparar versões"

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app = app
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        head = QHBoxLayout()
        t = QLabel(self.title)
        t.setObjectName("PageTitle")
        head.addWidget(t)
        head.addWidget(pill("parâmetros que mudaram"))
        head.addWidget(pill("resultados lado a lado"))
        head.addStretch(1)
        root.addLayout(head)
        c = Card("Versões")
        c.add(hint("Compare o projeto aberto com outra versão salva (.yaml ou .fgproj), ou duas versões salvas. "
                   "Aparecem só os parâmetros que mudaram e, quando as duas têm a análise completa salva, os "
                   "resultados lado a lado."))
        self.a_kind = ComboBox()
        self.a_kind.addItems(["Projeto aberto", "Arquivo"])
        self.a_path, self.b_path = QLineEdit(), QLineEdit()
        for label, kind, edit in (("A", self.a_kind, self.a_path), ("B", None, self.b_path)):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            if kind is not None:
                row.addWidget(kind)
            row.addWidget(edit, 1)
            b = QPushButton("Escolher…")
            b.clicked.connect(lambda _=False, e=edit, k=kind: self._browse(e, k))
            row.addWidget(b)
            c.add_layout(row)
        go = QPushButton("▶   Comparar")
        go.setObjectName("Primary")
        go.clicked.connect(self.compare)
        c.add(go)
        root.addWidget(c)
        body = QWidget()
        lower = QVBoxLayout(body)
        lower.setContentsMargins(0, 0, 0, 0)
        root.addWidget(ResultScroll(body), 1)
        r = Card("Resultados")
        self.res_table = table(["grandeza", "A", "B", "Δ"])
        self.res_table.setMinimumHeight(180)
        r.add(self.res_table)
        self.res_hint = hint("")
        r.add(self.res_hint)
        lower.addWidget(r)
        p = Card("Parâmetros que mudaram")
        self.diff_table = table(["parâmetro", "A", "B", "Δ", "Δ %"])
        self.diff_table.setMinimumHeight(240)
        p.add(self.diff_table)
        self.count = hint("")
        p.add(self.count)
        lower.addWidget(p, 1)

    def _browse(self, edit: QLineEdit, kind: Optional[QComboBox]) -> None:
        start = str(self.app.project_path.parent if self.app.project_path else Path.cwd())
        path, _ = QFileDialog.getOpenFileName(self, "Versão do projeto", start, "Projeto (*.yaml *.yml *.fgproj)")
        if path:
            edit.setText(path)
            if kind is not None:
                kind.setCurrentIndex(1)

    def _load(self, path: str):
        from core.dashboard import load_version

        p = Path(path)
        trust = True
        if p.suffix.lower() == ".fgproj" and getattr(self.app, "ask_preflight", True):
            trust = QMessageBox.question(
                self, "Análises salvas", f"Carregar as análises salvas em {p.name}? Só faça isso com arquivos de "
                                         "confiança.", QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes
        return load_version(p, trust)

    def compare(self) -> bool:
        from core import dashboard

        try:
            if self.a_kind.currentIndex() == 0:
                ca = self.app.collect_config()
                ra = getattr(self.app.pages.get("aircraft_tab"), "last_result", None)
            else:
                ca, ra = self._load(self.a_path.text().strip())
            if not self.b_path.text().strip():
                raise ValueError("Escolha o arquivo da versão B.")
            cb, rb = self._load(self.b_path.text().strip())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, self.title, str(exc)) if getattr(self.app, "ask_preflight", True) else None
            self.count.setText(f"Não deu para comparar: {exc}")
            return False
        rows = dashboard.diff(ca.to_dict(), cb.to_dict())
        fill(self.diff_table, rows)
        self.count.setText(f"{len(rows)} parâmetro(s) diferente(s)." if rows else "As duas versões têm os mesmos "
                                                                                    "parâmetros.")
        ma, mb = dashboard.analysis_metrics(ra, ca), dashboard.analysis_metrics(rb, cb)
        self.result_rows = dashboard.compare_metrics(ma, mb)
        fill(self.res_table, self.result_rows)
        missing = [n for n, r in (("A", ra), ("B", rb)) if r is None]
        self.res_hint.setText("" if not missing else
                              f"Sem análise completa salva em {' e '.join(missing)}: rode Polar e estabilidade e "
                              "salve o projeto para comparar os resultados.")
        self.diff_rows = rows
        return True

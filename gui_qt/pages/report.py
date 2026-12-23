"""Painel do relatório de aerodinâmica (PySide6).

Cada etapa do fluxo do relatório com o estado, como roda, se está ligada e
os parâmetros que determinam o resultado (lidos dos campos no momento), as
seções que entram no LaTeX exportado e a exportação.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.navigation import REPORT_NAVIGATION
from gui_qt.widgets import Card, ResultScroll, hint, pill


class ReportPage(QWidget):
    attr = "report_page"
    title = "Painel do relatório de aerodinâmica"

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app = app
        self.last_result = None
        self.last_success_at = None
        self._rows: List[tuple] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        root.setSpacing(10)
        head = QHBoxLayout()
        t = QLabel(self.title)
        t.setObjectName("PageTitle")
        head.addWidget(t)
        for text in ("estado de cada etapa", "exporta em LaTeX"):
            head.addWidget(pill(text))
        head.addStretch(1)
        root.addLayout(head)
        bar = QHBoxLayout()
        b = QPushButton("Atualizar")
        b.clicked.connect(self.refresh)
        bar.addWidget(b)
        self.export_button = QPushButton("Exportar relatório (LaTeX)…")
        self.export_button.setObjectName("Primary")
        self.export_button.clicked.connect(self.export_latex)
        bar.addWidget(self.export_button)
        b = QPushButton("Ir para a análise completa ›")
        b.clicked.connect(lambda: self.app.goto("aircraft_tab"))
        bar.addWidget(b)
        self.stamp = hint("")
        bar.addWidget(self.stamp)
        bar.addStretch(1)
        root.addLayout(bar)

        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        root.addWidget(ResultScroll(split), 1)
        steps = Card("Etapas do relatório")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Etapa", "Estado", "Como roda", "Ligada",
                                              "Parâmetros que determinam o resultado", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setWordWrap(True)
        h = self.table.horizontalHeader()
        for i, mode in enumerate((QHeaderView.Interactive, QHeaderView.ResizeToContents,
                                  QHeaderView.ResizeToContents, QHeaderView.ResizeToContents, QHeaderView.Stretch,
                                  QHeaderView.ResizeToContents)):
            h.setSectionResizeMode(i, mode)
        self.table.setColumnWidth(0, 260)
        self.table.setMinimumHeight(230)
        steps.add(self.table)
        split.addWidget(steps)
        self.picker = Card("Seções do relatório exportado (LaTeX)")
        self.picker.add(hint("Cada análise guarda as suas seções ao terminar, com as condições daquele momento; o "
                             "relatório junta o último resultado de cada uma, mesmo de sessões anteriores. "
                             "○ = ainda sem resultado guardado."))
        self.sec_grid = QGridLayout()
        self.picker.add_layout(self.sec_grid)
        row = QHBoxLayout()
        for text, fn in (("Padrão", self._defaults), ("Só as que têm resultado", self._only_ready)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        self.picker.add_layout(row)
        split.addWidget(self.picker)
        split.setSizes([620, 260])
        self._build_steps()
        self._build_sections()
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._states)
        self._timer.start()

    # -- interface que a janela espera ------------------------------------ #
    def load_from_config(self, _config) -> None:
        pass

    def clear_result(self) -> None:
        pass

    def set_palette(self, palette) -> None:
        self.palette = palette
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(30, self.refresh)

    # -- etapas -------------------------------------------------------------- #
    def _build_steps(self) -> None:
        from core.report_params import STEPS

        bold = QFont()
        bold.setBold(True)
        n = 0
        for group, nodes in REPORT_NAVIGATION:
            r = self.table.rowCount()
            self.table.insertRow(r)
            it = QTableWidgetItem(group)
            big = QFont()
            big.setBold(True)
            big.setPointSizeF(big.pointSizeF() + 1)
            it.setFont(big)
            self.table.setItem(r, 0, it)
            self.table.setSpan(r, 0, 1, 6)
            for label, attr in nodes:
                if attr == "report_page":
                    continue
                n += 1
                info = STEPS.get(attr, {})
                r = self.table.rowCount()
                self.table.insertRow(r)
                name = QTableWidgetItem(f"{n}. {label}\n{info.get('what', '')}")
                name.setFont(bold)
                name.setToolTip(info.get("what", ""))
                self.table.setItem(r, 0, name)
                for c in (1, 3, 4):
                    self.table.setItem(r, c, QTableWidgetItem(""))
                self.table.setItem(r, 2, QTableWidgetItem(info.get("how", "")))
                b = QPushButton("Abrir ›")
                b.clicked.connect(lambda _=False, a=attr: self.app.goto(a))
                self.table.setCellWidget(r, 5, b)
                self._rows.append((attr, r))

    def _color(self, role: str) -> QColor:
        pal = getattr(self.app, "palette", None)
        return QColor(getattr(pal, role, None) or {"ok": "#5FB3F2", "warn": "#F0A030", "muted": "#8FA3BF",
                                                  "text": "#E6EDF7"}[role])

    def _states(self, force: bool = False) -> None:
        if not force and not self.isVisible():
            return
        from core.report_params import STEPS, step_active
        from gui_qt.report_adapter import ReportApp, step_state

        rapp = ReportApp(self.app)
        for attr, r in self._rows:
            st = step_state(self.app, attr) or ""
            item = self.table.item(r, 1)
            item.setText(st)
            item.setForeground(self._color("ok" if st.startswith("✓") else "warn" if st.startswith("⚠")
                                           else "muted"))
            try:
                on = step_active(rapp, attr)
            except Exception:  # noqa: BLE001
                on = None
            how = STEPS.get(attr, {}).get("how", "")
            if on is None and how in ("própria aba", "entrada"):
                text, role = "— ao rodar", "muted"
            elif on is None:
                text, role = "● sempre", "ok"
            else:
                text, role = ("● ligado", "ok") if on else ("○ desligado", "muted")
            a = self.table.item(r, 3)
            a.setText(text)
            a.setForeground(self._color(role))

    def refresh(self) -> None:
        from core.report_params import step_params
        from gui_qt.report_adapter import ReportApp

        rapp = ReportApp(self.app)
        for attr, r in self._rows:
            lines = step_params(rapp, attr, rapp.app_config)
            self.table.item(r, 4).setText("\n".join("• " + p for p in lines))
        self._states(force=True)
        self.table.resizeRowsToContents()
        self._refresh_sections(rapp)
        self.stamp.setText("lido às " + time.strftime("%H:%M:%S"))

    # -- seções do LaTeX ----------------------------------------------------- #
    def _build_sections(self) -> None:
        from gui_qt.report_adapter import chosen_sections
        from iolayer.report_sections import SPECS

        chosen = set(chosen_sections())
        self.sec_boxes: Dict[str, QCheckBox] = {}
        self.sec_states: Dict[str, QLabel] = {}
        per_col = (len(SPECS) + 2) // 3
        for i, spec in enumerate(SPECS):
            col, r = divmod(i, per_col)
            cell = QWidget()
            lay = QHBoxLayout(cell)
            lay.setContentsMargins(1, 2, 0, 2)
            box = QCheckBox(spec.title)
            box.setMinimumHeight(19)
            box.setChecked(spec.key in chosen)
            box.toggled.connect(lambda *_: self._save_sections())
            lay.addWidget(box)
            st = QLabel("")
            st.setObjectName("Hint")
            lay.addWidget(st)
            lay.addStretch(1)
            self.sec_grid.addWidget(cell, r, col)
            self.sec_boxes[spec.key] = box
            self.sec_states[spec.key] = st

    def _save_sections(self) -> None:
        from gui_qt.report_adapter import remember_sections

        remember_sections([k for k, b in self.sec_boxes.items() if b.isChecked()])

    def _set_checks(self, keys) -> None:
        for k, b in self.sec_boxes.items():
            b.blockSignals(True)
            b.setChecked(k in keys)
            b.blockSignals(False)
        self._save_sections()

    def _defaults(self) -> None:
        from iolayer.report_sections import default_keys

        self._set_checks(set(default_keys()))

    def _only_ready(self) -> None:
        from gui_qt.report_adapter import ReportApp
        from iolayer.report_sections import section_states

        states = section_states(ReportApp(self.app))
        self._set_checks({k for k, b in self.sec_boxes.items() if b.isChecked()
                          and states.get(k, "").startswith("✓")})

    def _refresh_sections(self, rapp) -> None:
        from iolayer.report_sections import section_states

        try:
            states = section_states(rapp)
        except Exception:  # noqa: BLE001
            return
        for k, lab in self.sec_states.items():
            text = states.get(k, "")
            lab.setText(text)
            role = ("warn" if "⚠" in text else "ok") if text.startswith("✓") else "muted"
            lab.setStyleSheet(f"color: {self._color(role).name()};")

    # -- exportar -------------------------------------------------------------- #
    def export_latex(self, folder: str = "") -> None:
        from core.project import project_title
        from gui import prefs
        from gui_qt.report_adapter import chosen_sections
        from gui_qt.report_adapter import ReportApp
        from iolayer import project_report

        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Pasta do relatório consolidado",
                                                      prefs.last_folder("relatorio", str(Path.cwd())))
            if not folder:
                return
            prefs.remember_folder("relatorio", folder)
        rapp = ReportApp(self.app)
        try:
            sections = project_report.collect(rapp, chosen_sections())
            if len(sections) <= 1:
                QMessageBox.information(self, "Relatório", "Nenhuma análise guardada ainda para as seções "
                                                           "escolhidas. Rode as etapas do fluxo do relatório (cada "
                                                           "execução fica guardada) e exporte de novo.")
                return None
            main = project_report.write_project(
                sections, Path(folder), title=f"Relatório de aerodinâmica: {project_title(rapp.app_config)}")
            try:  # figuras e tabelas soltas, para colar no template da equipe
                project_report.write_package(sections, Path(folder))
            except Exception:  # noqa: BLE001 - o relatório principal já saiu
                pass
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Relatório", str(exc))
            return None
        self.app.set_status(f"Relatório consolidado: {main} (figuras e tabelas soltas em pacote/). Compilando o PDF, "
                            "se houver LaTeX instalado…")
        self.last_export = Path(main)
        self.export_button.setEnabled(False)
        import threading

        holder: dict = {}

        def work():
            holder["pdf"] = project_report.compile_pdf(main)

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def check():
            if th.is_alive():
                QTimer.singleShot(500, check)
                return
            self.export_button.setEnabled(True)
            pdf = holder.get("pdf")
            self.app.set_status(f"Relatório: {pdf}" if pdf else f"Relatório em LaTeX: {main} (sem LaTeX "
                                                                  "instalado para gerar o PDF).")
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(pdf or main).parent)))

        QTimer.singleShot(500, check)
        return main

"""Esqueleto das páginas de análise na interface PySide6.

Título com etiquetas; à esquerda os cartões do formulário (com rolagem) e o
botão de rodar fixo embaixo; à direita os resultados da página e, embaixo, as
abas Progresso e Log (e as que a página acrescentar). Mesmo contrato do
``BaseTab`` do Tkinter: ``load_from_config``, ``apply_to_config``,
``evaluator_for``, ``execute`` e ``on_success``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from core.config import AppConfig
from gui_qt.runner import Job
from gui_qt.widgets import Card, FormScroll, LogView, ProgressStrip, ResultScroll, RunBar, hint, pill


class BasePage(QWidget):
    #: Atributo da página (o mesmo nome da aba no Tkinter: selection_tab…).
    attr = ""
    title = ""
    pills: Sequence[str] = ()
    run_text = "Rodar"
    input_subfolder = ""

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app = app
        self.last_result: Any = None
        self.last_success_at: Optional[float] = None
        self.job = Job(self)
        self.job.log.connect(self._on_log)
        self.job.stage.connect(lambda s: self.progress.set_stage(s))
        self.job.progress.connect(self._on_progress)
        self.job.elapsed.connect(lambda t: self.progress.set_elapsed(t))
        self.job.done.connect(self._on_done)
        self.job.cancelled.connect(self._on_cancelled)
        self.job.failed.connect(self._on_failed)
        self.job.finished.connect(self._on_finished)
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        root.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel(self.title)
        title.setObjectName("PageTitle")
        head.addWidget(title)
        for text in self.pills:
            head.addWidget(pill(text))
        head.addStretch(1)
        self.check_badge = QPushButton("")
        self.check_badge.setObjectName("CheckBadge")
        self.check_badge.setFlat(True)
        self.check_badge.setCursor(Qt.PointingHandCursor)
        self.check_badge.setVisible(False)
        self.check_badge.clicked.connect(self._show_checks)
        head.addWidget(self.check_badge)
        helpb = QPushButton("?  Manual")
        helpb.setToolTip("Abre no navegador a seção do manual sobre esta página (F1).")
        helpb.setCursor(Qt.PointingHandCursor)
        helpb.clicked.connect(lambda: getattr(self.app, "open_manual", lambda *_: None)(self.attr))
        head.addWidget(helpb)
        root.addLayout(head)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        # Coluna do formulário
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)
        scroll = FormScroll()
        form = QWidget()
        self.form = QVBoxLayout(form)
        self.form.setContentsMargins(0, 0, 8, 0)
        self.form.setSpacing(10)
        self._build_folder_card()
        self.build_form(self.form)
        self._build_outputs_card()
        self.form.addStretch(1)
        scroll.setWidget(form)
        left_lay.addWidget(scroll, 1)
        foot = QHBoxLayout()
        self.run_button = QPushButton("▶   " + self.run_text)
        self.run_button.setObjectName("Primary")
        self.run_button.setCursor(Qt.PointingHandCursor)
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("■  Cancelar")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        foot.addWidget(self.run_button, 1)
        foot.addWidget(self.cancel_button)
        #: Progresso com tempo decorrido e estimado, sempre à vista.
        self.run_bar = RunBar(getattr(self, "source", "") or self.attr)
        left_lay.addWidget(self.run_bar)
        left_lay.addLayout(foot)
        split.addWidget(left)

        # Coluna dos resultados
        right = QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        results = QWidget()
        self.results = QVBoxLayout(results)
        self.results.setContentsMargins(6, 0, 0, 0)
        self.results.setSpacing(10)
        self.build_results(self.results)
        right.addWidget(results)
        self.tabs = QTabWidget()
        self.progress = ProgressStrip()
        self.progress.mirror = self.run_bar
        self.log = LogView()
        self.tabs.addTab(self.progress, "Progresso")
        self.tabs.addTab(self.log, "Log")
        self.build_extra_tabs(self.tabs)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(6, 0, 0, 0)
        bl.addWidget(self.tabs)
        right.addWidget(bottom)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        split.addWidget(ResultScroll(right))
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([560, 860])

    def _build_folder_card(self) -> None:
        card = Card("Perfis")
        row = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setReadOnly(True)
        self.folder.setMinimumWidth(60)
        self.folder.textChanged.connect(self._count_profiles)
        browse = QPushButton("Alterar pasta…")
        browse.clicked.connect(self._choose_folder)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        card.add_layout(row)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("Filtrar:"))
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("vazio = todos · nomes separados por vírgula")
        frow.addWidget(self.filter, 1)
        card.add_layout(frow)
        self.folder_info = hint("")
        card.add(self.folder_info)
        self.form.addWidget(card)

    def _build_outputs_card(self) -> None:
        card = Card("Saídas", collapsible=True, open=False)
        self.generate_plots = QCheckBox("Gerar gráficos")
        self.generate_plots.setChecked(True)
        self.generate_report = QCheckBox("Gerar relatório (HTML/planilha)")
        self.generate_report.setChecked(True)
        card.add(self.generate_plots)
        card.add(self.generate_report)
        self.form.addWidget(card)

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Pasta de perfis", self.folder.text() or str(Path.cwd()))
        if path:
            self.folder.setText(path)

    def _count_profiles(self, text: str) -> None:
        p = Path(text)
        n = len([f for f in p.glob("*.dat")]) if p.is_dir() else 0
        self.folder_info.setText(f"{p.name or text} · {n} perfil(is)" if p.is_dir() else "Pasta não encontrada.")

    # ------------------------------------------------------------------ #
    # Para as subclasses
    # ------------------------------------------------------------------ #
    def build_form(self, form: QVBoxLayout) -> None:
        pass

    def build_results(self, results: QVBoxLayout) -> None:
        pass

    def build_extra_tabs(self, tabs: QTabWidget) -> None:
        pass

    def load_from_config(self, config: AppConfig) -> None:
        if not self.folder.text():
            self.folder.setText(str(Path(config.runtime.inputs_dir).resolve() / self.input_subfolder))

    def apply_to_config(self, config: AppConfig) -> None:
        pass

    def evaluator_for(self, config: AppConfig) -> str:
        solver = getattr(config.project, "solver", "xfoil")
        return solver if solver in ("xfoil", "neuralfoil") else "xfoil"

    def execute(self, context) -> Any:
        raise NotImplementedError

    def on_success(self, result: Any) -> None:
        pass

    def set_palette(self, palette) -> None:
        self.log.set_colors(palette.warn, palette.error)

    def profile_filter(self) -> Optional[List[str]]:
        text = self.filter.text().strip()
        return [t.strip() for t in text.split(",") if t.strip()] or None

    # ------------------------------------------------------------------ #
    # Execução
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self.job.running:
            return
        try:
            config = self.app.build_config_for(self)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Configuração inválida", str(exc))
            return
        issues = self.preflight(config)
        if any(i.level == "erro" for i in issues) and getattr(self.app, "ask_preflight", True):
            text = "\n\n".join(i.line() for i in issues)
            ans = QMessageBox.question(self, "Antes de rodar", text + "\n\nRodar mesmo assim?",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        self.log.clear()
        for issue in issues:
            self.log.append_line("ERROR" if issue.level == "erro" else "WARNING", "Antes de rodar · " + issue.line())
        self.progress.reset()
        self.tabs.setCurrentWidget(self.progress)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("■  Cancelar")
        self._started = time.time()
        self.app.set_status(f"{self.title}: rodando…")
        self.job.start(config, self.evaluator_for(config), self.execute)

    # ------------------------------------------------------------------ #
    # Checagem antes de rodar
    # ------------------------------------------------------------------ #
    def preflight(self, config: AppConfig, with_vlm: bool = True) -> list:
        """Incoerências previsíveis (``core.preflight``); nunca derruba a página."""
        try:
            from core.preflight import check

            folder = self.folder.text().strip() if self.input_subfolder and hasattr(self, "folder") else None
            plane = getattr(getattr(self.app, "plane", None), "aircraft", None)
            issues = check(self.attr, config, plane, folder, with_vlm=with_vlm)
        except Exception:  # noqa: BLE001
            issues = []
        self._set_badge(issues)
        return issues

    def _set_badge(self, issues: list) -> None:
        from core.preflight import summary

        self._issues = list(issues)
        if not issues:
            self.check_badge.setVisible(False)
            return
        err = any(i.level == "erro" for i in issues)
        self.check_badge.setText(("⛔  " if err else "⚠  ") + summary(issues))
        self.check_badge.setToolTip("\n".join(i.line() for i in issues) + "\n\nClique para ver.")
        self.check_badge.setStyleSheet("color: %s; font-weight: 600;" % ("#E5484D" if err else "#E8A33D"))
        self.check_badge.setVisible(True)

    def refresh_checks(self) -> None:
        """Atualiza o selo de avisos sem rodar nada (chamado ao abrir a página)."""
        import sys

        try:
            config = self.app.build_config_for(self)
        except Exception:  # noqa: BLE001
            return
        # A margem pelo VLM só quando o VLM já foi carregado (a primeira carga
        # leva segundos e travaria a troca de página); ao rodar ela sempre entra.
        self.preflight(config, with_vlm="aircraft.vlm_kernels" in sys.modules)

    def _show_checks(self) -> None:
        issues = getattr(self, "_issues", [])
        if issues:
            QMessageBox.information(self, "Antes de rodar", "\n\n".join(i.line() for i in issues))

    def cancel(self) -> None:
        self.job.cancel()
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("■  Cancelando…")
        self.progress.set_stage("cancelando…")

    def _on_log(self, level: str, message: str) -> None:
        self.log.append_line(level, message)

    def _on_progress(self, done: int, total: int, item: str, status: str) -> None:
        self.progress.set_progress(done, total, item, status)

    def _on_done(self, result: Any) -> None:
        self.last_result = result
        self.last_success_at = time.time()
        self.live_figures = dict(getattr(self.job, "figures", {}) or {})
        try:
            self.on_success(result)
        except Exception as exc:  # noqa: BLE001
            self.log.append_line("ERROR", f"Falha ao mostrar o resultado: {exc}")
        seconds = time.time() - getattr(self, "_started", time.time())
        self.run_bar.tick(seconds)
        self.run_bar.save()
        self.progress.finish(f"Concluído em {seconds:.0f} s")
        self.app.set_status(f"{self.title}: concluída em {seconds:.0f} s.")
        self.app.result_changed(self)

    def _on_cancelled(self, message: str) -> None:
        self.progress.finish("Cancelado")
        self.log.append_line("WARNING", message or "Execução cancelada.")
        self.app.set_status(f"{self.title}: cancelada.")

    def _on_failed(self, message: str, trace: str) -> None:
        self.progress.finish("Falhou")
        self.log.append_line("ERROR", message)
        self.log.append_line("ERROR", trace)
        self.tabs.setCurrentWidget(self.log)
        self.app.set_status(f"{self.title}: falhou ({message}).")

    def _on_finished(self) -> None:
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("■  Cancelar")

    # ------------------------------------------------------------------ #
    # Resultado salvo com o projeto
    # ------------------------------------------------------------------ #
    def restore(self, entry) -> None:
        self.last_result = entry.result
        self.last_success_at = entry.when
        self.live_figures = dict(getattr(entry, "live_figures", None) or {})
        try:
            self.on_success(entry.result)
        except Exception as exc:  # noqa: BLE001
            self.log.append_line("WARNING", f"Resultado salvo não pôde ser mostrado: {exc}")
            return
        day = time.strftime("%d/%m/%Y %H:%M", time.localtime(entry.when))
        self.progress.finish(f"Salvo com o projeto · calculado em {day}")

    def clear_result(self) -> None:
        self.last_result = None
        self.last_success_at = None
        self.live_figures = {}

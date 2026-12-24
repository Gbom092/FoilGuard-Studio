"""Janela principal da interface PySide6.

Cabeçalho (logo, solver, aeronave, pasta de perfis 3D, parâmetros do projeto,
tema), barra com "Ver:" e ações, barra lateral com as etapas e as páginas.
As páginas já migradas rodam aqui; as outras mostram um aviso e abrem a
interface clássica (Tkinter) no mesmo projeto. O projeto é o mesmo arquivo
YAML e as análises salvas são o mesmo ``*_analises.fgres`` da interface
clássica (os resultados de abas que só existem lá são preservados ao salvar).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QRadioButton, QSizePolicy, QStackedWidget, QToolButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from core.logging_setup import get_logger, setup_logging
from core.missions import apply_mission
from core.navigation import MODE_LABELS, MODE_PROJECT, MODE_REPORT, QT_NAVIGATION as NAVIGATION, labels
from core.navigation import QT_REPORT_NAVIGATION as REPORT_NAVIGATION
from gui import prefs
from gui_qt import icons, theme
from gui_qt.aircraft_state import PlaneState
from gui_qt.pages.aero_extras import DragPage, HingePage, SlipstreamPage, StallPage, TailWakePage, WingletPage
from gui_qt.pages.aircraft import AircraftPage, CrosswindPage, StaticPage, StructurePage, TakeoffPage
from gui_qt.pages.aircraft_studies import STUDY_PAGES
from gui_qt.pages.flight_log import LOG_PAGES
from gui_qt.pages.flight_show import CONTROL_PAGES
from gui_qt.pages.flight import ControlPage, DynamicsPage, FlightPage, VnPage, WeightBalancePage
from gui_qt.pages.geometry import GeometryPage
from gui_qt.pages.openfoam import OpenFoamPage
from gui_qt.pages.optimization import OptimizationPage
from gui_qt.pages.report import ReportPage
from gui_qt.pages.airfoil_tools import EditorPage, FlapPage, TunnelPage, ValidationPage, WingValidationPage
from gui_qt.pages.home import ComparePage, HomePage
from gui_qt.pages.design import DesignPage
from gui_qt.pages.flow import FlowPage
from gui_qt.pages.mission import MissionPage
from gui_qt.pages.selection import SelectionPage
from gui_qt.pages.sensitivity import SensitivityPage
from gui_qt.widgets import ComboBox, Card, Grid, NumField, hint
from iolayer.file_manager import prepare_workspace

logger = get_logger(__name__)
ROOT = Path(__file__).resolve().parent.parent

#: Páginas da interface PySide6 (a clássica continua disponível no menu).
PAGES = (SelectionPage, OptimizationPage, SensitivityPage, GeometryPage, AircraftPage, StructurePage, TakeoffPage,
         StaticPage, CrosswindPage, DragPage, SlipstreamPage, WingletPage, StallPage, TailWakePage, HingePage, FlightPage, WeightBalancePage, VnPage, DynamicsPage, ControlPage,
         OpenFoamPage, ReportPage, EditorPage, FlapPage, TunnelPage, FlowPage, DesignPage, MissionPage,
         ValidationPage, WingValidationPage, HomePage, ComparePage) + STUDY_PAGES + CONTROL_PAGES + LOG_PAGES


class PendingPage(QWidget):
    """Página que ainda está só na interface clássica."""

    def __init__(self, app: "MainWindow", attr: str, label: str) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 12)
        title = QLabel(label)
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        card = Card("Esta etapa ainda está na interface clássica")
        card.add(hint("A interface nova está sendo feita aos poucos. Enquanto isso, esta etapa abre na interface "
                      "clássica, no mesmo projeto: os resultados vão para o mesmo arquivo de análises."))
        btn = QPushButton("Abrir na interface clássica")
        btn.setObjectName("Primary")
        btn.clicked.connect(lambda: app.open_classic(attr))
        row = QHBoxLayout()
        row.addWidget(btn)
        row.addStretch(1)
        card.add_layout(row)
        lay.addWidget(card)
        lay.addStretch(1)


class ProjectDialog(QDialog):
    """Parâmetros do projeto (valem para todas as etapas)."""

    def __init__(self, parent: "MainWindow") -> None:
        super().__init__(parent)
        self.setWindowTitle("Parâmetros do projeto")
        self.setMinimumWidth(560)
        c = parent.app_config
        lay = QVBoxLayout(self)
        sv = Card("Solver principal das polares 2D")
        self.xfoil = QRadioButton("XFOIL")
        self.neural = QRadioButton("NeuralFoil (rede treinada no XFOIL, ~100× mais rápida)")
        group = QButtonGroup(self)
        group.addButton(self.xfoil)
        group.addButton(self.neural)
        (self.neural if c.project.solver == "neuralfoil" else self.xfoil).setChecked(True)
        sv.add(self.xfoil)
        sv.add(self.neural)
        row = QHBoxLayout()
        row.addWidget(QLabel("Tamanho da rede:"))
        self.size = ComboBox()
        self.size.addItems(["xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge"])
        self.size.setCurrentText(c.neuralfoil.model_size or "xlarge")
        row.addWidget(self.size)
        row.addStretch(1)
        sv.add_layout(row)
        sv.add(hint("Vale para a aeronave 3D, estol, voo, missão, sensibilidade, winglet, hélice, esteira, charneira e "
                    "flape. A seleção e a otimização acompanham e podem ser trocadas na própria aba."))
        lay.addWidget(sv)
        xf = Card("XFOIL e faixa de α")
        g = Grid(2)
        self.re = g.add("Reynolds (análise 2D)", NumField(c.xfoil.reynolds, width=110))
        self.ncrit = g.add("Ncrit", NumField(c.xfoil.ncrit))
        self.panels = g.add("Painéis", NumField(c.xfoil.panels, "int"))
        self.iters = g.add("Iterações", NumField(c.xfoil.max_iterations, "int"))
        self.mach = g.add("Mach", NumField(c.xfoil.mach))
        self.timeout = g.add("Timeout [s]", NumField(c.xfoil.timeout))
        self.a0 = g.add("α inicial [°]", NumField(c.analysis.alpha_min))
        self.a1 = g.add("α final [°]", NumField(c.analysis.alpha_max))
        self.da = g.add("Passo [°]", NumField(c.analysis.alpha_step))
        self.workers = g.add("Processos paralelos", NumField(c.runtime.n_workers, "int"), "0 = automático")
        xf.add_layout(g)
        self.cache = QCheckBox("Reaproveitar análises idênticas (cache)")
        self.cache.setChecked(bool(c.runtime.use_cache))
        xf.add(self.cache)
        lay.addWidget(xf)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def apply(self, c: AppConfig) -> None:
        c.project.solver = "neuralfoil" if self.neural.isChecked() else "xfoil"
        c.neuralfoil.model_size = self.size.currentText()
        c.xfoil.reynolds = self.re.get(c.xfoil.reynolds)
        c.xfoil.ncrit = self.ncrit.get(c.xfoil.ncrit)
        c.xfoil.panels = self.panels.get(c.xfoil.panels)
        c.xfoil.max_iterations = self.iters.get(c.xfoil.max_iterations)
        c.xfoil.mach = self.mach.get(c.xfoil.mach)
        c.xfoil.timeout = self.timeout.get(c.xfoil.timeout)
        c.analysis.alpha_min = self.a0.get(c.analysis.alpha_min)
        c.analysis.alpha_max = self.a1.get(c.analysis.alpha_max)
        c.analysis.alpha_step = self.da.get(c.analysis.alpha_step)
        c.runtime.n_workers = self.workers.get(c.runtime.n_workers)
        c.runtime.use_cache = self.cache.isChecked()


class MainWindow(QMainWindow):
    def __init__(self, config_path: Optional[Path | str] = None, progress=None) -> None:
        """``progress(feitas, total, texto)`` acompanha a montagem das páginas (abertura)."""
        super().__init__()
        self._progress = progress or (lambda *_a: None)
        self.project_path: Optional[Path] = Path(config_path) if config_path else None
        self.bundle_path: Optional[Path] = None
        if self.project_path is not None and self.project_path.suffix.lower() == ".fgproj":
            from core.project_bundle import unpack

            try:
                yaml_path, _ = unpack(self.project_path)
                self.bundle_path, self.project_path = self.project_path, yaml_path
            except Exception as exc:  # noqa: BLE001
                logger.error("Projeto %s não abriu: %s", self.project_path, exc)
                self.project_path = None
        self.app_config = self._load(self.project_path or DEFAULT_CONFIG_PATH)
        prepare_workspace(self.app_config)
        setup_logging(Path(self.app_config.runtime.outputs_dir) / "logs", self.app_config.runtime.log_level)
        self._app_theme = ""
        self.palette = theme.THEMES.get(prefs.get("qt_theme", "escuro"), theme.DARK)
        self.mode = prefs.get("nav_mode", MODE_PROJECT)
        self.pages: Dict[str, QWidget] = {}
        # Erros da checagem antes de rodar perguntam se roda mesmo assim
        # (sem diálogos em modo sem tela, como nos testes).
        self.ask_preflight = QApplication.platformName() not in ("offscreen", "minimal")
        self.live_checks = True
        # A aeronave em uso (a Geometria edita; as análises 3D usam).
        self.plane = PlaneState()
        self.plane.load_from_config(self.app_config)
        self.setWindowIcon(QPixmap(str(theme.ASSETS / "icon.png")))
        self.resize(1500, 920)
        self._build_menu()
        self._build()
        self.apply_theme(self.palette.name)
        self._load_pages()
        if self.project_path is not None:
            self._progress(len(PAGES), len(PAGES) + 1, "resultados do projeto")
            self._restore_results(self.project_path)
        self._update_title()
        self.goto("home_page")
        self._progress(1, 1, "")

    # ------------------------------------------------------------------ #
    def resizeEvent(self, event) -> None:  # noqa: N802 - API do Qt
        """Em telas estreitas (1366 px) a barra lateral cede espaço às páginas."""
        super().resizeEvent(event)
        width = 300 if self.width() >= 1500 else 256
        if self.side.width() != width:
            self.side.setFixedWidth(width)

    def _load(self, path: Path) -> AppConfig:
        try:
            return load_config(path)
        except (ConfigError, OSError) as exc:
            logger.error("Falha ao carregar %s: %s", path, exc)
            from core.presets import apply_configuration_preset

            config = AppConfig()
            apply_configuration_preset(config, "wing")
            return config

    def _build_menu(self) -> None:
        bar = self.menuBar()
        m = bar.addMenu("&Arquivo")
        for text, slot, key in (("Novo projeto", self.new_project, "Ctrl+N"),
                                ("Abrir projeto…", self.open_project_dialog, "Ctrl+O"),
                                ("Salvar projeto", self.save_project, "Ctrl+S"),
                                ("Salvar projeto como…", self.save_project_as, "Ctrl+Shift+S"),
                                ("Exportar projeto completo (.fgproj)…", self.export_bundle, "Ctrl+E")):
            a = QAction(text, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(slot)
            m.addAction(a)
        m.addSeparator()
        a = QAction("Abrir a interface clássica", self)
        a.triggered.connect(lambda: self.open_classic(""))
        m.addAction(a)
        m.addSeparator()
        a = QAction("Sair", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        m = bar.addMenu("&Ferramentas")
        a = QAction("Parâmetros do projeto…", self)
        a.triggered.connect(self.edit_project)
        m.addAction(a)
        m = bar.addMenu("&Exibir")
        self.dark_action = QAction("Tema escuro", self, checkable=True)
        self.dark_action.triggered.connect(lambda on: self.apply_theme("escuro" if on else "claro"))
        m.addAction(self.dark_action)
        self.intro_action = QAction("Mostrar a abertura", self, checkable=True)
        self.intro_action.setChecked(bool(prefs.get("qt_intro", True)))
        self.intro_action.triggered.connect(lambda on: prefs.set("qt_intro", bool(on)))
        m.addAction(self.intro_action)
        self.sound_action = QAction("Som da abertura", self, checkable=True)
        self.sound_action.setChecked(bool(prefs.get("qt_intro_sound", True)))
        self.sound_action.triggered.connect(lambda on: prefs.set("qt_intro_sound", bool(on)))
        m.addAction(self.sound_action)
        m = bar.addMenu("A&juda")
        a = QAction("Manual desta página", self)
        a.setShortcut("F1")
        a.triggered.connect(lambda: self.open_manual(self.current_attr()))
        m.addAction(a)
        a = QAction("Manual completo", self)
        a.triggered.connect(lambda: self.open_manual(""))
        m.addAction(a)
        m.addSeparator()
        a = QAction("Sobre o FoilGuard Studio", self)
        a.triggered.connect(lambda: QMessageBox.about(
            self, "FoilGuard Studio", "FoilGuard Studio\nAerodinâmica de ponta a ponta: seleção, "
                                      "otimização e análise de perfis e aeronaves.\n\nF1 abre o manual da página "
                                      "atual."))
        m.addAction(a)

    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("Header")
        self.header = header
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 8, 12, 8)
        self.logo = QLabel()
        hl.addWidget(self.logo)
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setObjectName("Rule")
        sep.setFixedWidth(1)
        hl.addSpacing(10)
        hl.addWidget(sep)
        hl.addSpacing(10)
        self.header_info = QLabel("")
        self.header_info.setObjectName("HeaderInfo")
        hl.addWidget(self.header_info, 1)
        self.params_btn = QPushButton("  Parâmetros do projeto")
        self.params_btn.clicked.connect(self.edit_project)
        hl.addWidget(self.params_btn)
        self.theme_btn = QToolButton()
        self.theme_btn.setObjectName("Icon")
        self.theme_btn.setToolTip("Tema claro / escuro")
        self.theme_btn.clicked.connect(lambda: self.apply_theme("claro" if self.palette is theme.DARK else "escuro"))
        hl.addWidget(self.theme_btn)
        root.addWidget(header)

        tools = QFrame()
        tools.setObjectName("Toolbar")
        self.toolbar = tools
        tl = QHBoxLayout(tools)
        tl.setContentsMargins(12, 6, 12, 6)
        tl.addWidget(QLabel("Ver:"))
        self.view_combo = ComboBox()
        for key, text in MODE_LABELS.items():
            self.view_combo.addItem(text, key)
        self.view_combo.setMinimumWidth(240)
        self.view_combo.setCurrentIndex(max(0, self.view_combo.findData(self.mode)))
        self.view_combo.currentIndexChanged.connect(lambda *_: self.set_mode(self.view_combo.currentData()))
        tl.addWidget(self.view_combo)
        tl.addSpacing(8)
        self.tool_buttons = {}
        for name, tip, slot in (("save", "Salvar projeto (Ctrl+S)", self.save_project),
                                ("export", "Exportar o relatório LaTeX", self.export_latex),
                                ("refresh", "Atualizar estados", self.refresh_nav),
                                ("window", "Abrir a interface clássica", lambda: self.open_classic(""))):
            b = QToolButton()
            b.setObjectName("Icon")
            b.setToolTip(tip)
            b.clicked.connect(slot)
            tl.addWidget(b)
            self.tool_buttons[name] = b
        tl.addStretch(1)
        for bar in (self.header, tools):     # páginas altas não espremem as barras
            bar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        root.addWidget(tools)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(300)
        self.side = side
        sl = QVBoxLayout(side)
        sl.setContentsMargins(10, 10, 6, 10)
        self.side_title = QLabel("")
        self.side_title.setObjectName("SidebarTitle")
        sl.addWidget(self.side_title)
        self.nav = QTreeWidget()
        self.nav.setObjectName("Nav")
        self.nav.setHeaderHidden(True)
        self.nav.setIndentation(10)
        self.nav.itemClicked.connect(self._nav_clicked)
        sl.addWidget(self.nav, 1)
        # O modo relatório esconde páginas: o botão diz quantas e mostra todas.
        self.show_all = QPushButton("")
        self.show_all.clicked.connect(self.show_all_pages)
        sl.addWidget(self.show_all)
        body.addWidget(side)
        self.stack = QStackedWidget()
        self.stack.currentChanged.connect(lambda i: self._dress(self.stack.widget(i)))
        body.addWidget(self.stack, 1)
        holder = QWidget()
        holder.setLayout(body)
        root.addWidget(holder, 1)
        self.setCentralWidget(central)
        self.status_label = QLabel("Pronto.")
        self.statusBar().addWidget(self.status_label, 1)
        self._labels = labels()
        self._fill_nav()

    # ------------------------------------------------------------------ #
    # Navegação
    # ------------------------------------------------------------------ #
    def _fill_nav(self) -> None:
        self.nav.clear()
        self._items: Dict[str, QTreeWidgetItem] = {}
        nav = REPORT_NAVIGATION if self.mode == MODE_REPORT else NAVIGATION
        self.side_title.setText(MODE_LABELS.get(self.mode, ""))
        bold = self.nav.font()
        bold.setBold(True)
        bold.setPointSizeF(bold.pointSizeF() + 1)

        def add(parent, nodes):
            for label, item in nodes:
                if isinstance(item, str):
                    node = QTreeWidgetItem(parent, [label])
                    node.setToolTip(0, label)
                    node.setData(0, Qt.UserRole, item)
                    node.setData(0, Qt.UserRole + 1, label)
                    self._items[item] = node
                else:
                    node = QTreeWidgetItem(parent, [label])
                    node.setToolTip(0, label)
                    node.setFlags(Qt.ItemIsEnabled)
                    f = node.font(0)
                    f.setItalic(True)
                    node.setFont(0, f)
                    add(node, item)
                    node.setExpanded(True)

        for k, (group, nodes) in enumerate(nav, start=1):
            top = QTreeWidgetItem(self.nav, [f"{k}  •  {group}"])
            top.setFlags(Qt.ItemIsEnabled)
            top.setFont(0, bold)
            add(top, nodes)
            top.setExpanded(True)
        hidden = len(self._pages_of(NAVIGATION) - set(self._items)) if self.mode == MODE_REPORT else 0
        self.show_all.setText(f"Mostrar todas as páginas (+{hidden})")
        self.show_all.setToolTip('Troca "Ver:" para "Projeto completo".')
        self.show_all.setVisible(hidden > 0)
        self.refresh_nav()

    @staticmethod
    def _pages_of(nodes) -> set:
        out: set = set()
        for _label, item in nodes:
            out |= {item} if isinstance(item, str) else MainWindow._pages_of(item)
        return out

    def show_all_pages(self) -> None:
        """Vai para o projeto completo sem sair da página aberta."""
        attr = self.current_attr()
        self.set_mode(MODE_PROJECT)
        if attr in self._items:
            self.goto(attr)

    def refresh_nav(self) -> None:
        current = self.stack.currentWidget()
        for attr, node in self._items.items():
            page = self.pages.get(attr)
            base = self._labels.get(attr, attr)
            if page is not None and not isinstance(page, PendingPage):
                done = getattr(page, "last_success_at", None)
                src = self.pages.get(getattr(page, "source", "") or "")
                if src is not None:
                    done = getattr(src, "last_success_at", None)
                if attr == "geometry_page":
                    done = not self.plane.error
                mark = "→" if page is current else ("✓" if done else "○")
                node.setToolTip(0, str(node.data(0, Qt.UserRole + 1) or base))
            else:
                mark = "·"
                node.setToolTip(0, "Ainda na interface clássica")
            node.setText(0, f"{mark}   {node.data(0, Qt.UserRole + 1) or base}")

    def _nav_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        attr = item.data(0, Qt.UserRole)
        if attr:
            self.goto(attr)

    def set_mode(self, mode: str) -> None:
        if mode not in MODE_LABELS:
            return
        self.mode = mode
        prefs.set("nav_mode", mode)
        i = self.view_combo.findData(mode)
        if i >= 0 and self.view_combo.currentIndex() != i:
            self.view_combo.blockSignals(True)
            self.view_combo.setCurrentIndex(i)
            self.view_combo.blockSignals(False)
        self._fill_nav()
        self.goto("selection_tab")

    def current_attr(self) -> str:
        page = self.stack.currentWidget()
        for attr, p in self.pages.items():
            if p is page:
                return attr
        return ""

    def open_manual(self, attr: str = "") -> None:
        """Manual (README em HTML) no navegador, na seção da página."""
        import webbrowser

        from core.help_doc import manual_url

        try:
            webbrowser.open(manual_url(self.app_config.runtime.outputs_dir, attr or ""))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Manual", f"Não consegui abrir o manual: {exc}")

    def goto(self, attr: str) -> None:
        page = self.pages.get(attr)
        if page is None:
            page = PendingPage(self, attr, self._labels.get(attr, attr))
            self.pages[attr] = page
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(page)
        hook = getattr(page, "on_enter", None)
        if callable(hook):
            hook()
        checks = getattr(page, "refresh_checks", None)
        if callable(checks) and getattr(self, "live_checks", True):
            QTimer.singleShot(0, checks)
        node = self._items.get(attr)
        if node is not None:
            self.nav.setCurrentItem(node)
            up = node.parent()
            if up is not None and up.indexOfChild(node) == 0:   # mostra também o título do grupo
                self.nav.scrollToItem(up.parent() or up)
                self.nav.scrollToItem(node)
        else:                               # página fora deste modo: nenhum item fica marcado
            self.nav.clearSelection()
            self.nav.setCurrentItem(None)
        self.refresh_nav()

    # ------------------------------------------------------------------ #
    # Tema
    # ------------------------------------------------------------------ #
    def apply_theme(self, name: str) -> None:
        self.palette = theme.THEMES.get(name, theme.DARK)
        prefs.set("qt_theme", self.palette.name)
        theme.write_check_icon()
        theme.register_assets()
        # A folha do aplicativo entra uma vez, com as páginas ainda vazias. Trocá-la
        # depois refaz o estilo de todos os widgets (~9000, vários segundos com a
        # janela travada); por isso a troca veste só o que está na tela, e cada
        # página muda quando for aberta (``_dress``).
        if not self.pages:
            self._app_theme = self.palette.name
            QApplication.instance().setStyleSheet(theme.stylesheet(self.palette))
        shown = [self.menuBar(), self.header, self.toolbar, self.side, self.statusBar(), self.stack.currentWidget()]
        shown += [w for w in QApplication.topLevelWidgets() if w.isVisible() and w.parent() is self]
        self.setUpdatesEnabled(False)
        try:
            for w in shown:
                self._dress(w)
        finally:
            self.setUpdatesEnabled(True)
        pix = QPixmap(str(theme.ASSETS / self.palette.logo))
        self.logo.setPixmap(pix.scaledToHeight(38, Qt.SmoothTransformation))
        dark = self.palette is theme.DARK
        self.dark_action.setChecked(dark)
        color = self.palette.text
        self.theme_btn.setIcon(icons.icon("sun" if dark else "moon", color))
        self.params_btn.setIcon(icons.icon("gear", color))
        for name_, b in self.tool_buttons.items():
            b.setIcon(icons.icon(name_, color))

    def _dress(self, widget) -> None:
        """Põe um pedaço da janela no tema atual, se ainda não estiver."""
        name = self.palette.name
        if widget is None or (widget.property("fgTheme") or self._app_theme) == name:
            return
        widget.setProperty("fgTheme", name)
        widget.setAttribute(Qt.WA_StyledBackground, True)  # sem isto o fundo continua o da janela
        widget.setStyleSheet("" if name == self._app_theme else theme.stylesheet(self.palette))
        if hasattr(widget, "set_palette"):
            widget.set_palette(self.palette)

    def childEvent(self, event) -> None:  # noqa: N802 - API do Qt
        """Diálogos abertos pela janela nascem no tema atual."""
        super().childEvent(event)
        child = event.child()
        if event.type() == QEvent.ChildPolished and child.isWidgetType() and child.isWindow():
            self._dress(child)

    # ------------------------------------------------------------------ #
    # Páginas e configuração
    # ------------------------------------------------------------------ #
    def _load_pages(self) -> None:
        for k, cls in enumerate(PAGES):
            self._progress(k, len(PAGES) + 1, self._labels.get(cls.attr, "") or "janela principal")
            page = cls(self)
            self.pages[cls.attr] = page
            self.stack.addWidget(page)
            page.load_from_config(self.app_config)
            page.set_palette(self.palette)
            form = getattr(page, "form_spec", None)
            if form is not None:
                form.watch(self._field_changed)

    # -- campos compartilhados ------------------------------------------- #
    def _field_changed(self, form, path: str) -> None:
        """Um campo mudou numa página: vai para a configuração e para as outras
        páginas que mostram o mesmo campo (ex.: vento de través)."""
        try:
            form.apply_path(self.app_config, path)
        except Exception:  # noqa: BLE001 - valor no meio da digitação
            return
        self.sync_path(path, form)

    def sync_path(self, path: str, origin) -> None:
        for page in self.pages.values():
            form = getattr(page, "form_spec", None)
            if form is None or form is origin:
                continue
            if hasattr(page, "load_path"):
                page.load_path(self.app_config, path)
            elif path in form.widgets:
                form.load_path(self.app_config, path)

    def _notify_linked(self, source_attr: str) -> None:
        for page in self.pages.values():
            if getattr(page, "source", None) == source_attr and hasattr(page, "source_changed"):
                page.source_changed()
        geo = self.pages.get("geometry_page")
        if geo is not None and source_attr == "aircraft_tab":
            geo._redraw.start()

    def _real_pages(self):
        return [p for p in self.pages.values() if not isinstance(p, PendingPage) and hasattr(p, "apply_to_config")]

    def build_config_for(self, page) -> AppConfig:
        config = self.app_config.copy()
        # Campos de outras páginas que entram nesta análise.
        for attr in getattr(page, "linked_pages", ()):
            other = self.pages.get(attr)
            if other is not None and not isinstance(other, PendingPage) and hasattr(other, "apply_to_config"):
                try:
                    other.apply_to_config(config)
                except ValueError as exc:
                    logger.warning("%s: %s", attr, exc)
        self.plane.apply_to_config(config)
        page.apply_to_config(config)
        config.validate()
        self.app_config = config
        return config.copy()

    def collect_config(self) -> AppConfig:
        config = self.app_config.copy()
        self.plane.apply_to_config(config)
        for page in self._real_pages():
            try:
                page.apply_to_config(config)
            except ValueError as exc:
                logger.warning("%s: %s", getattr(page, "title", ""), exc)
        return config

    def apply_mission(self, name: str) -> AppConfig:
        self.app_config = apply_mission(self.app_config, name)
        return self.app_config

    def closeEvent(self, event) -> None:  # noqa: N802 - API do Qt
        # Análises externas (OpenFOAM no WSL) não ficam rodando sem a janela.
        for page in self.pages.values():
            stop = getattr(page, "shutdown", None)
            if callable(stop):
                try:
                    stop()
                except Exception:  # noqa: BLE001
                    logger.exception("encerrando %s", getattr(page, "attr", page))
        super().closeEvent(event)

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def export_latex(self) -> None:
        self.goto("report_page")
        self.pages["report_page"].export_latex()

    def result_changed(self, page) -> None:
        # Cada execução guarda as suas seções do relatório (como na interface clássica).
        try:
            from gui_qt.report_adapter import store_run

            store_run(self, page)
        except Exception:  # noqa: BLE001 - o relatório nunca derruba a execução
            logger.debug("seções do relatório", exc_info=True)
        if page.attr == "selection_tab":
            # O vencedor vira o "último perfil" das ferramentas de um perfil.
            try:
                from gui_qt.pages.airfoil_tools import remember_airfoil, winner_file

                path = winner_file(page.last_result)
                if path:
                    remember_airfoil(self, path, "seleção")
            except Exception:  # noqa: BLE001
                logger.debug("último perfil", exc_info=True)
        self._notify_linked(page.attr)
        self.refresh_nav()
        self._update_title()

    def _update_title(self) -> None:
        name = self.project_path.name if self.project_path else "sem nome (não salvo)"
        if getattr(self, "bundle_path", None) is not None:
            name = self.bundle_path.name
        self.setWindowTitle(f"FoilGuard Studio - {name}")
        c = self.app_config
        solver = "NeuralFoil" if c.project.solver == "neuralfoil" else "XFOIL"
        plane_file = Path(c.performance.aircraft_file).name if c.performance.aircraft_file else ""
        plane_name = (c.project.aircraft or {}).get("name") if isinstance(c.project.aircraft, dict) else None
        plane = (plane_name or plane_file or "—") + (f" ({plane_file})" if plane_name and plane_file else "")
        sel = self.pages.get("selection_tab")
        winner = None
        res = getattr(sel, "last_result", None)
        if res is not None and getattr(res, "winners", None):
            winner = res.winners[0]
        parts = [f"Solver: {solver}", f"Aeronave: {plane}"]
        if winner:
            parts.append(f"Perfil escolhido: {winner}")
        self.header_info.setText("   •   ".join(parts))
        home = self.pages.get("home_page")
        if home is not None and self.stack.currentWidget() is home:
            home.refresh()  # projeto aberto, salvo ou análise nova com o painel na tela

    # ------------------------------------------------------------------ #
    # Projeto
    # ------------------------------------------------------------------ #
    def edit_project(self) -> None:
        dlg = ProjectDialog(self)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply(self.app_config)
            sel = self.pages.get("selection_tab")
            if sel is not None:  # a seleção acompanha o solver principal
                (sel.ev_neural if self.app_config.project.solver == "neuralfoil" else sel.ev_xfoil).setChecked(True)
                sel.ev_size.set(self.app_config.neuralfoil.model_size)
            self._update_title()
            self.set_status("Parâmetros do projeto atualizados.")

    def new_project(self) -> None:
        self.app_config = self._load(DEFAULT_CONFIG_PATH)
        self.project_path = None
        self.bundle_path = None
        self.plane.load_from_config(self.app_config)
        for page in self._real_pages():
            page.clear_result()
            page.load_from_config(self.app_config)
        self._update_title()
        self.refresh_nav()

    def open_project_dialog(self) -> None:
        start = str(self.project_path.parent if self.project_path else Path.cwd())
        path, _ = QFileDialog.getOpenFileName(self, "Abrir projeto", start,
                                              "Projeto (*.fgproj *.yaml *.yml *.json);;Projeto completo (*.fgproj)")
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path) -> bool:
        path = Path(path)
        bundle = None
        trust = True
        if path.suffix.lower() == ".fgproj":
            from core.project_bundle import unpack

            try:
                yaml_path, manifest = unpack(path)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Abrir projeto", f"Não foi possível abrir {path.name}:\n{exc}")
                return False
            bundle, path = path, yaml_path
            if manifest.get("analises") and self.ask_preflight:
                trust = QMessageBox.question(
                    self, "Análises salvas",
                    "Este projeto traz análises já calculadas. Carregue só se o arquivo veio de alguém de "
                    "confiança (o arquivo de análises pode executar código ao abrir).\n\nCarregar as análises?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes
        try:
            config = load_config(path)
        except (ConfigError, OSError) as exc:
            QMessageBox.warning(self, "Abrir projeto", f"Não foi possível abrir {path}:\n{exc}")
            return False
        self.app_config = config
        self.project_path = Path(path)
        self.plane.load_from_config(config)
        prefs.add_recent_project(str(path))
        for page in self._real_pages():
            page.clear_result()
            page.load_from_config(config)
        self.bundle_path = bundle
        n = self._restore_results(Path(path)) if trust else 0
        self._update_title()
        self.refresh_nav()
        self.set_status(f"Projeto aberto: {Path(path).name}." + (f" {n} análise(s) restaurada(s)." if n else ""))
        return True

    def _restore_results(self, path: Path) -> int:
        from core.results_store import load, results_path

        entries = load(results_path(path))
        n = 0
        for attr, entry in entries.items():
            page = self.pages.get(attr)
            if page is not None and hasattr(page, "restore"):
                page.restore(entry)
                n += 1
                self._notify_linked(attr)
        self.refresh_nav()
        return n

    def save_project(self) -> None:
        if self.project_path is None:
            self.save_project_as()
        else:
            self._save_to(self.project_path)

    def save_project_as(self) -> None:
        start = str(self.project_path or (Path.cwd() / "projeto.yaml"))
        path, flt = QFileDialog.getSaveFileName(self, "Salvar projeto", start,
                                                "Projeto (*.yaml);;Projeto completo, um arquivo só (*.fgproj)")
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() == ".fgproj" or "fgproj" in (flt or ""):
            from core.project_bundle import CONFIG_NAME, default_folder

            bundle = path.with_suffix(".fgproj")
            self.bundle_path = bundle
            self._save_to(default_folder(bundle) / CONFIG_NAME)
        else:
            self.bundle_path = None
            self._save_to(path)

    def export_bundle(self, dest: Optional[Path] = None) -> Optional[Path]:
        """Grava o projeto inteiro (configuração, perfis, análises) num ``.fgproj``."""
        if dest is None:
            stem = self.project_path.stem if self.project_path else (self.app_config.project.name or "projeto")
            start = str((self.project_path.parent if self.project_path else Path.cwd()) / f"{stem}.fgproj")
            name, _ = QFileDialog.getSaveFileName(self, "Exportar projeto completo", start,
                                                  "Projeto completo (*.fgproj)")
            if not name:
                return None
            dest = Path(name)
        from core.project_bundle import pack
        from core.results_store import results_path

        if self.project_path is not None:
            self._save_to(self.project_path, bundle=False)
        config = self.collect_config()
        results = results_path(self.project_path) if self.project_path else None
        out = pack(config, dest, results if results and results.is_file() else None)
        self.set_status(f"Projeto completo exportado em {out.name}.")
        return out

    def _save_to(self, path: Path, bundle: bool = True) -> None:
        from core.results_store import Entry, load, results_path, save

        config = self.collect_config()
        config.save(path)
        self.app_config = config
        self.project_path = path
        prefs.add_recent_project(str(path))
        # Análises: as desta interface substituem as suas; as das abas que só
        # existem na interface clássica ficam como estavam no arquivo.
        target = results_path(path)
        entries = load(target)
        for page in self._real_pages():
            if getattr(page, "last_result", None) is not None and page.last_success_at:
                entries[page.attr] = Entry(page.last_result, float(page.last_success_at),
                                           live_figures=dict(getattr(page, "live_figures", {}) or {}))
        saved = ""
        if entries:
            n, skipped = save(target, entries)
            saved = f" {n} análise(s) salva(s) junto."
        target_bundle = getattr(self, "bundle_path", None)
        if bundle and target_bundle is not None:
            from core.project_bundle import pack

            try:
                pack(config, target_bundle, target if target.is_file() else None)
                saved += f" Atualizado também {target_bundle.name}."
            except Exception as exc:  # noqa: BLE001
                logger.warning("Projeto completo não atualizado: %s", exc)
        self._update_title()
        self.set_status(f"Projeto salvo em {path.name}.{saved}")

    def open_classic(self, attr: str) -> None:
        """Abre a interface Tkinter no mesmo projeto (salva antes, se houver arquivo)."""
        if self.project_path is not None:
            self._save_to(self.project_path)
        args = [sys.executable, str(ROOT / "main.py")]
        if self.project_path is not None:
            args += ["--config", str(self.project_path)]
        args += ["gui", "--classica"]
        if attr:
            prefs.set("last_tab", attr)
        subprocess.Popen(args, cwd=str(ROOT))
        self.set_status("Interface clássica aberta" + (" no mesmo projeto." if self.project_path else "."))

"""Ferramentas de um perfil (PySide6): editor, flape e túnel × XFOIL.

Mesmos cálculos e caminhos das abas clássicas (``gui/airfoil_tools.py``).
O "último perfil" é o de ``project.active_airfoil``, salvo com o projeto.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from gui_qt.pages.spec import SpecPage, png_figures
from gui_qt.widgets import Card, Choice, Grid, NumField, TextField, hint


def floats(text: str) -> List[float]:
    out = []
    for tok in str(text or "").replace(";", " ").replace(",", " ").split():
        try:
            out.append(float(tok))
        except ValueError:
            continue
    return out


def winner_file(result: Any) -> Optional[str]:
    """``.dat`` do vencedor de uma seleção (grava um temporário se preciso)."""
    winners = list(getattr(result, "winners", []) or [])
    if not winners:
        return None
    foil = (getattr(result, "airfoils", {}) or {}).get(winners[0])
    src = getattr(foil, "source", None)
    if src and Path(src).is_file():
        return str(src)
    for p in (getattr(result, "outputs", {}) or {}).get("winners", []) or []:
        if Path(p).suffix.lower() == ".dat" and Path(p).is_file():
            return str(p)
    if foil is not None:
        return str(foil.to_dat(Path(tempfile.gettempdir()) / f"{foil.name}.dat"))
    return None


def remember_airfoil(app: Any, spec: str, source: str = "") -> None:
    """Guarda o último perfil usado ou gerado (valor inicial das ferramentas de um perfil)."""
    spec = str(spec or "").strip()
    if spec:
        app.app_config.project.active_airfoil = spec
        app.app_config.project.active_source = source


class AirfoilPicker(QWidget):
    """Arquivo ``.dat`` ou NACA de 4 dígitos, com atalhos para o vencedor e o último perfil."""

    def __init__(self, app: Any, label: str = "Perfil", default: str = "NACA2412") -> None:
        super().__init__()
        self.app = app
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        self.edit = QLineEdit(default)
        self.edit.setPlaceholderText("arquivo .dat ou NACA 4 dígitos (ex.: 2412)")
        row.addWidget(self.edit, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        for text, fn in (("Abrir…", self._browse), ("Vencedor da seleção", self._winner),
                         ("Último perfil", self._last)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        spec = (getattr(app.app_config.project, "active_airfoil", "") or "").strip()
        if spec:
            self.edit.setText(spec)

    def text(self) -> str:
        return self.edit.text().strip()

    def set(self, text: str) -> None:
        self.edit.setText(str(text))

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Perfil", "", "Perfis (*.dat *.txt);;Todos (*.*)")
        if path:
            self.edit.setText(path)

    def _winner(self) -> None:
        res = getattr(self.app.pages.get("selection_tab"), "last_result", None)
        path = winner_file(res)
        if path:
            self.edit.setText(path)
        else:
            QMessageBox.information(self, "Perfil", "Rode a Seleção (TOPSIS) antes, ou escolha o arquivo.")

    def _last(self) -> None:
        spec = (self.app.app_config.project.active_airfoil or "").strip()
        if not spec:
            QMessageBox.information(self, "Perfil", "Ainda não há último perfil: rode a Seleção ou a Otimização, "
                                                    "ou salve um perfil no Editor.")
            return
        self.edit.setText(spec)

    def load(self):
        from pipelines.airfoil_tools import load_airfoil

        return load_airfoil(self.text())


class _ToolPage(SpecPage):
    uses_folder = False
    figure_names: dict = {}

    def summary_rows(self, result):
        r = getattr(result, "result", None)
        if r is None:
            return []
        rows = [(k, f"{v:.4g}" if isinstance(v, float) else str(v)) for k, v in r.summary().items()]
        return rows + [("atenção", w) for w in getattr(result, "warnings", [])]

    def rows(self, result):
        return self.summary_rows(result)

    def figures(self, result):
        return png_figures(getattr(result, "figures", []) or [], names=self.figure_names, live=getattr(self, "live_figures", None),
                           palette=lambda: getattr(self.app, "palette", None))

    def start(self) -> None:
        try:
            self.capture()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, self.title, str(exc))
            return
        super().start()


class FlapPage(_ToolPage):
    figure_names = {"flape_polares": "Polares por deflexão", "flape_eficacia": "Eficácia τ e charneira"}
    attr = "flap_tab"
    title = "Perfil com flape"
    pills = ("GDES › FLAP", "eficácia τ · charneira 2D")
    run_text = "Rodar as polares com flape"

    def extra_form_top(self, form: QVBoxLayout) -> None:
        c = Card("Flape")
        c.add(hint("Gira a parte atrás da dobradiça (como o GDES › FLAP do XFOIL) e roda uma polar por deflexão, "
                   "com o Reynolds e a faixa de α do projeto. Saem CLmax, αL0, cm0 e a eficácia τ por deflexão, "
                   "comparada à teoria de perfil fino, e o momento de charneira 2D pelo Cp. Os perfis defletidos "
                   "ficam gravados em .dat para usar nas seções da aeronave (flape 3D)."))
        self.picker = AirfoilPicker(self.app)
        c.add(self.picker)
        g = Grid(1)
        self.hinge = g.add("Dobradiça x/c", NumField(0.75))
        self.yfrac = g.add("Altura da dobradiça (0 = intradorso, 1 = extradorso)", NumField(0.5))
        self.deltas = g.add("Deflexões [°]", TextField("-10 5 10 15 20 30"),
                            "Positivo = bordo de fuga para baixo. A deflexão 0 entra sempre.")
        self.ch_alphas = g.add("α do momento de charneira [°]", TextField("0 4 8"))
        c.add_layout(g)
        form.addWidget(c)

    def capture(self) -> None:
        self._params = dict(airfoil=self.picker.load(), hinge=self.hinge.get(0.75), yfrac=self.yfrac.get(0.5),
                            deltas=floats(self.deltas.text()) or [10.0], ch=floats(self.ch_alphas.text()))

    def execute(self, context):
        from pipelines.airfoil_tools import run_flap

        p = self._params
        return run_flap(context, p["airfoil"], p["hinge"], p["deltas"], p["yfrac"], p["ch"],
                        generate_report=self.generate_report.isChecked())


class TunnelPage(_ToolPage):
    figure_names = {"tunel_xfoil": "Túnel × XFOIL liso e rugoso"}
    attr = "tunnel_tab"
    title = "Túnel de vento × XFOIL"
    pills = ("liso × rugoso", "erro na faixa comum")
    run_text = "Comparar com o XFOIL"

    def extra_form_top(self, form: QVBoxLayout) -> None:
        c = Card("Dados")
        c.add(hint("Carrega uma polar medida (UIUC/Selig, CSV ou texto com colunas α, CL, CD, CM; o cabeçalho com "
                   "os nomes é reconhecido) e compara com o XFOIL liso (transição livre) e rugoso (transição "
                   "forçada perto do bordo de ataque) no mesmo Reynolds."))
        self.picker = AirfoilPicker(self.app)
        c.add(self.picker)
        row = QHBoxLayout()
        row.addWidget(QLabel("Polar do túnel"))
        self.tunnel = QLineEdit()
        row.addWidget(self.tunnel, 1)
        b = QPushButton("Abrir…")
        b.clicked.connect(self._browse)
        row.addWidget(b)
        c.add_layout(row)
        g = Grid(1)
        self.re = g.add("Reynolds do ensaio (0 = o do projeto)", NumField(0.0, width=110))
        self.xtr = g.add("Transição forçada no caso rugoso (x/c)", NumField(0.05),
                         "Rugosidade de entelagem ou fita de transição: 0,02 a 0,1.")
        c.add_layout(g)
        c.add(hint("Esta comparação usa sempre o XFOIL (a rede do NeuralFoil não tem transição forçada)."))
        form.addWidget(c)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Polar do túnel", "", "Polares (*.txt *.dat *.csv *.pol);;"
                                                                          "Todos (*.*)")
        if path:
            self.tunnel.setText(path)

    def evaluator_for(self, config) -> str:
        return "xfoil"

    def capture(self) -> None:
        path = self.tunnel.text().strip()
        if not path or not Path(path).is_file():
            raise ValueError("Escolha o arquivo da polar do túnel.")
        self._params = dict(airfoil=self.picker.load(), tunnel=path, re=self.re.get(0.0) or 0.0,
                            xtr=self.xtr.get(0.05))

    def execute(self, context):
        from pipelines.airfoil_tools import run_tunnel_compare

        p = self._params
        return run_tunnel_compare(context, p["airfoil"], p["tunnel"], p["re"], p["xtr"],
                                  generate_report=self.generate_report.isChecked())


# --------------------------------------------------------------------------- #
class ValidationPage(_ToolPage):
    """Solver 2D contra ensaios de túnel publicados (Eppler 387 na NASA LTPT e
    os casos do usuário em ``inputs/validacao``), com tolerâncias."""

    figure_names: dict = {}
    attr = "validation_tab"
    title = "Validação contra ensaios"
    pills = ("XFOIL ou NeuralFoil × túnel", "tolerâncias")
    run_text = "Validar o solver"

    def extra_form_top(self, form: QVBoxLayout) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QListWidget, QListWidgetItem

        c = Card("Casos de referência")
        c.add(hint("Roda o solver no mesmo perfil e Reynolds de ensaios publicados e mede o erro. Os casos que "
                   "vêm com o programa são do Eppler 387 no túnel de baixa turbulência da NASA Langley (TM-4062). "
                   "Para acrescentar os seus, ponha um CSV em inputs/validacao com as linhas '# perfil: arquivo.dat' "
                   "e '# reynolds: 200000' no topo e as colunas alpha, cl, cd, cm."))
        self.cases = QListWidget()
        self.cases.setMinimumHeight(120)
        c.add(self.cases)
        row = QHBoxLayout()
        b = QPushButton("Recarregar casos")
        b.clicked.connect(self.reload_cases)
        row.addWidget(b)
        b = QPushButton("Abrir a pasta dos meus casos")
        b.clicked.connect(self._open_user_dir)
        row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        g = Grid(1)
        self.solver = g.add("Solver", Choice({"xfoil": "XFOIL", "neuralfoil": "NeuralFoil"}))
        c.add_layout(g)
        form.addWidget(c)
        t = Card("Tolerâncias")
        g = Grid(2)
        from pipelines.validation import DEFAULT_TOLERANCES as tol

        self.t_cl = g.add("RMS de ΔCL (linear)", NumField(tol["cl_rms"]))
        self.t_cd = g.add("Erro médio de CD [%]", NumField(tol["cd_err_pct"]))
        self.t_clmax = g.add("|ΔCLmax|", NumField(tol["clmax_abs"]),
                             "O XFOIL costuma superestimar o CLmax em perfis finos a baixo Reynolds.")
        self.t_cm = g.add("RMS de ΔCm", NumField(tol["cm_rms"]))
        t.add_layout(g)
        form.addWidget(t)
        self._Qt, self._Item = Qt, QListWidgetItem
        self.reload_cases()

    def user_dir(self) -> Path:
        return Path(self.app.app_config.runtime.inputs_dir).resolve() / "validacao"

    def _open_user_dir(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        d = self.user_dir()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def reload_cases(self) -> None:
        from pipelines.validation import list_references

        self._refs = list_references(self.user_dir())
        self.cases.clear()
        for ref in self._refs:
            item = self._Item(f"{ref.label}  ·  {ref.source or ref.path.name}")
            item.setFlags(item.flags() | self._Qt.ItemIsUserCheckable)
            item.setCheckState(self._Qt.Checked)
            item.setToolTip(str(ref.path) + (f"\n{ref.note}" if ref.note else ""))
            self.cases.addItem(item)

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self.solver.set(config.project.solver)

    def evaluator_for(self, config) -> str:
        return self.solver.get() or "xfoil"

    def capture(self) -> None:
        chosen = [r for i, r in enumerate(self._refs) if self.cases.item(i).checkState() == self._Qt.Checked]
        if not chosen:
            raise ValueError("Marque pelo menos um caso de referência.")
        self._params = dict(cases=chosen, tol={"cl_rms": self.t_cl.get(0.06), "cd_err_pct": self.t_cd.get(20.0),
                                               "clmax_abs": self.t_clmax.get(0.15), "cm_rms": self.t_cm.get(0.02)})

    def execute(self, context):
        from pipelines.validation import run_validation

        p = self._params
        return run_validation(context, p["cases"], p["tol"], generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = getattr(result, "result", None)
        if r is None:
            return []
        rows = [(k, f"{v:.4g}" if isinstance(v, float) else str(v)) for k, v in r.summary().items()]
        for row in r.rows():
            name = row.pop("caso")
            verdict = row.pop("resultado")
            rows.append((name, verdict + "  ·  " + "  ·  ".join(f"{k} {v}" for k, v in row.items())))
        return rows + [("atenção", w) for w in getattr(result, "warnings", [])]

    def figures(self, result):
        names = {Path(p).stem: Path(p).stem.replace("validacao_", "").replace("_", " ")
                 for p in getattr(result, "figures", []) or []}
        return png_figures(getattr(result, "figures", []) or [], names=names,
                           live=getattr(self, "live_figures", None), palette=lambda: getattr(self.app, "palette", None))


# --------------------------------------------------------------------------- #
class WingValidationPage(_ToolPage):
    """Análise 3D contra asas ensaiadas em túnel (NACA TN 1270)."""

    figure_names: dict = {}
    attr = "validation3d_tab"
    title = "Validação da asa 3D"
    pills = ("VLM + polares × túnel", "7 asas da NACA")
    run_text = "Validar a análise 3D"

    def extra_form_top(self, form: QVBoxLayout) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QListWidget, QListWidgetItem

        from pipelines.validation3d import load_cases

        self._Qt = Qt
        self._cases = load_cases()
        c = Card("Asas ensaiadas")
        c.add(hint("Monta cada asa com a geometria do relatório e roda a mesma análise de Polar e estabilidade, no "
                   "Reynolds do ensaio. São asas afiladas NACA 44 de alongamento 8 a 12 (NACA TN 1270, 1947), a "
                   "3 a 4 milhões de Reynolds: conferem o método 3D. Para o perfil a Reynolds de aeromodelo, use "
                   "Ensaios de túnel."))
        self.cases = QListWidget()
        self.cases.setMinimumHeight(170)
        for w in self._cases:
            item = QListWidgetItem(w.label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setToolTip(w.source)
            self.cases.addItem(item)
        c.add(self.cases)
        g = Grid(1)
        self.solver = g.add("Solver das seções", Choice({"xfoil": "XFOIL", "neuralfoil": "NeuralFoil"}))
        c.add_layout(g)
        form.addWidget(c)

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self.solver.set(config.project.solver)

    def evaluator_for(self, config) -> str:
        return self.solver.get() or "xfoil"

    def capture(self) -> None:
        self._chosen = [w for i, w in enumerate(self._cases) if self.cases.item(i).checkState() == self._Qt.Checked]
        if not self._chosen:
            raise ValueError("Marque pelo menos uma asa.")

    def execute(self, context):
        from pipelines.validation3d import run_validation3d

        return run_validation3d(context, self._chosen, generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = getattr(result, "result", None)
        if r is None:
            return []
        rows = [(k, str(v)) for k, v in r.summary().items()]
        for row in r.rows():
            name = row.pop("asa")
            rows.append((name, "calculado / ensaio:  " + "  ·  ".join(f"{k} {v}" for k, v in row.items())))
        return rows + [("atenção", w) for w in r.warnings]

    def figures(self, result):
        return png_figures(getattr(result, "figures", []) or [], names={"validacao_asas": "Calculado × ensaio"},
                           live=getattr(self, "live_figures", None), palette=lambda: getattr(self.app, "palette", None))


# --------------------------------------------------------------------------- #
class EditorPage(SpecPage):
    """Edição geométrica de um perfil, com .dat e nervuras em DXF (sem cálculo demorado)."""

    attr = "editor_tab"
    title = "Editor de perfil"
    pills = ("mistura · espessura · arqueamento", "nervuras em DXF")
    run_text = "Aplicar a edição"
    uses_folder = False

    def __init__(self, app: Any) -> None:
        self.base = self.other = self.current = None
        super().__init__(app)
        self.cancel_button.hide()
        self.run_bar.hide()                   # resposta na hora: não há o que acompanhar

    def _build_outputs_card(self) -> None:
        self.generate_plots, self.generate_report = QCheckBox(), QCheckBox()

    def extra_form_top(self, form: QVBoxLayout) -> None:
        c = Card("Perfis")
        self.picker = AirfoilPicker(self.app, "Base")
        self.picker2 = AirfoilPicker(self.app, "Mistura com", default="NACA0012")
        self.picker2.set("NACA0012")
        c.add(self.picker)
        c.add(self.picker2)
        b = QPushButton("Carregar")
        b.clicked.connect(self._load)
        c.add(b)
        form.addWidget(c)
        c = Card("Edição (aplicada nesta ordem)")
        g = Grid(1)
        self.blend_w = g.add("Mistura (0 = base, 1 = segundo)", NumField(0.0))
        self.t_max = g.add("Espessura máxima [%] (0 = manter)", NumField(0.0))
        self.c_max = g.add("Arqueamento máximo [%] (vazio = manter)", NumField(""))
        self.le = g.add("Fator do raio do bordo de ataque", NumField(1.0))
        self.te = g.add("Espessura do bordo de fuga [%] (vazio = manter)", NumField(""))
        self.flap_x = g.add("Flape: dobradiça x/c", NumField(0.75))
        self.flap_d = g.add("Flape: deflexão [°] (0 = sem)", NumField(0.0))
        self.new_name = g.add("Nome do perfil novo", TextField(""))
        c.add_layout(g)
        row = QHBoxLayout()
        for text, fn in (("Salvar .dat…", self._save), ("Enviar para a seleção", self._send)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        self.info = hint("Carregue um perfil.")
        c.add(self.info)
        form.addWidget(c)
        c = Card("Nervuras em DXF (perfil editado)", collapsible=True, open=False)
        g = Grid(1)
        self.rib_chords = g.add("Cordas [mm] (lista ou raiz ponta nº)", TextField("300 250 5"),
                                "'300 250 280' = essas cordas; 'raiz ponta nº' com o último número inteiro gera "
                                "cordas lineares: '300 250 5'.")
        self.rib_spar_x = g.add("Longarina x/c", NumField(0.25))
        self.rib_shape = g.add("Seção da longarina", Choice({"circulo": "círculo", "retangulo": "retângulo",
                                                            "nenhum": "nenhuma"}))
        self.rib_w = g.add("Diâmetro / largura [mm]", NumField(10.0))
        self.rib_h = g.add("Altura [mm] (retângulo)", NumField(10.0))
        self.rib_skin = g.add("Chapeamento a descontar [mm]", NumField(0.0),
                              "Entelagem ~0,1; balsa 1,5; compensado 0,8.")
        self.rib_te = g.add("Espessura mínima no BF [mm]", NumField(1.0))
        c.add_layout(g)
        self.rib_list = QCheckBox("Cordas da lista (não interpolar)")
        c.add(self.rib_list)
        b = QPushButton("Exportar DXF…")
        b.clicked.connect(self._export_dxf)
        c.add(b)
        form.addWidget(c)
        for w in (self.blend_w, self.t_max, self.c_max, self.le, self.te, self.flap_x, self.flap_d):
            w.editingFinished.connect(self._live_apply)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt
        # Abre já com o perfil base desenhado (sem esperar o "Carregar").
        super().showEvent(event)
        self.on_enter()

    def on_enter(self) -> None:
        """Chamado ao abrir a página (pela navegação ou ao ficar visível)."""
        if self.base is None and self.picker.text():
            try:
                self.base = self.picker.load()
                self.other = self.picker2.load() if self.picker2.text() else None
                self.current = self.base
                self._draw()
            except Exception:  # noqa: BLE001 - perfil inválido: fica para o usuário carregar
                self.base = None

    # Rodar = aplicar a edição (instantâneo, sem thread).
    def start(self) -> None:
        if self.base is None and not self._load():
            return
        self._apply(show_errors=True)

    def _live_apply(self) -> None:
        if self.base is not None:
            self._apply(show_errors=False)

    def _load(self) -> bool:
        try:
            self.base = self.picker.load()
            self.other = self.picker2.load() if self.picker2.text() else None
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Perfil", str(exc))
            return False
        self.current = self.base
        self._draw()
        return True

    def edited(self):
        from xfoil import shapes

        foil = self.base
        w = self.blend_w.get(0.0) or 0.0
        if w > 0 and self.other is not None:
            foil = shapes.blend(foil, self.other, w)
        t = self.t_max.get(0.0) or 0.0
        if t > 0:
            foil = shapes.set_max_thickness(foil, t / 100.0)
        c = self.c_max.get(None)
        if c is not None:
            foil = shapes.set_max_camber(foil, c / 100.0)
        f = self.le.get(1.0) or 1.0
        if abs(f - 1.0) > 1e-9:
            foil = shapes.scale_le_radius(foil, f)
        te = self.te.get(None)
        if te is not None:
            foil = shapes.set_te_thickness(foil, te / 100.0)
        d = self.flap_d.get(0.0) or 0.0
        if abs(d) > 1e-9:
            foil = shapes.flapped(foil, self.flap_x.get(0.75), d)
        if foil is self.base:
            import copy

            foil = copy.deepcopy(foil)
        foil.name = self.new_name.text().strip() or f"{self.base.name}_editado"
        if foil.has_self_intersection():
            raise ValueError("A edição criou um perfil que se cruza; reduza as mudanças.")
        return foil

    def _apply(self, show_errors: bool = True) -> None:
        if self.base is None and not self._load():
            return
        try:
            self.current = self.edited()
        except Exception as exc:  # noqa: BLE001
            if show_errors:
                QMessageBox.warning(self, "Edição", str(exc))
            else:
                self.info.setText(f"⚠ {exc}")
            return
        self._draw()

    def _draw(self) -> None:
        self.deck.set_views("Gráficos", [
            ("Geometria e distribuições", self._paint, "Cinza: perfil base; cor: editado (na escala real)."),
            ("Só a geometria", lambda fig: self._paint(fig, only_geo=True), "")])
        f = self.current
        if f is not None:
            self.info.setText(f"{f.name}: espessura {100 * f.max_thickness():.2f} % em "
                              f"{f.max_thickness_position():.2f}c; arqueamento {100 * f.max_camber():.2f} % em "
                              f"{f.max_camber_position():.2f}c; raio do BA {100 * f.leading_edge_radius():.2f} %; "
                              f"BF {100 * f.trailing_edge_thickness():.2f} %.")
            rows = [("perfil", f.name), ("espessura máx. [%]", f"{100 * f.max_thickness():.2f}"),
                    ("posição da espessura [x/c]", f"{f.max_thickness_position():.3f}"),
                    ("arqueamento máx. [%]", f"{100 * f.max_camber():.2f}"),
                    ("posição do arqueamento [x/c]", f"{f.max_camber_position():.3f}"),
                    ("raio do BA [%]", f"{100 * f.leading_edge_radius():.2f}"),
                    ("BF [%]", f"{100 * f.trailing_edge_thickness():.2f}")]
            self.show_rows(rows)

    def _paint(self, fig, only_geo: bool = False) -> None:
        from xfoil.shapes import decompose

        pal = getattr(self.app, "palette", None)
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73"))
        muted = getattr(pal, "muted", "#999999")
        if only_geo:
            ax_geo, ax_tc = fig.add_subplot(111), None
        else:
            ax_geo, ax_tc = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.3, 1]})
        for foil, col, lab in ((self.base, muted, "base"), (self.current, series[1 % len(series)], "editado")):
            if foil is None:
                continue
            ax_geo.plot(foil.x, foil.y, color=col, lw=1.4, label=f"{lab}: {foil.name}")
            if ax_tc is not None:
                xs, t, c = decompose(foil)
                ax_tc.plot(xs, t, color=col, lw=1.2, label=f"espessura ({lab})")
                ax_tc.plot(xs, c, color=col, lw=1.2, ls="--", label=f"arqueamento ({lab})")
        ax_geo.set_aspect("equal")
        # Acima do gráfico: dentro, a legenda cobria o perfil.
        above = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1, frameon=False)
        ax_geo.legend(fontsize=8, ncol=2, **above)
        if ax_tc is not None:
            ax_tc.set_xlabel("x/c")
            ax_tc.legend(fontsize=7, ncol=4, columnspacing=1.0, handlelength=1.6, **above)

    def _save(self) -> Optional[Path]:
        if self.current is None:
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Salvar perfil", f"{self.current.name}.dat", "Perfil (*.dat)")
        if path:
            self.current.to_dat(path)
            remember_airfoil(self.app, path, "edição")
            return Path(path)
        return None

    def _send(self) -> None:
        if self.current is None:
            return
        folder = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        folder.mkdir(parents=True, exist_ok=True)
        path = self.current.to_dat(folder / f"{self.current.name}.dat")
        remember_airfoil(self.app, str(path), "edição")
        self.app.set_status(f"Gravado em {path}: entra na próxima Seleção (TOPSIS).")

    def chord_list(self) -> List[float]:
        from construction.ribs import tapered_chords

        vals = floats(self.rib_chords.text())
        if (not self.rib_list.isChecked() and len(vals) == 3 and float(vals[2]).is_integer() and 2 <= vals[2] < 100):
            return tapered_chords(vals[0], vals[1], int(vals[2]))
        return [v for v in vals if v > 0]

    def write_dxf(self, path: Path) -> List[str]:
        from construction.ribs import RibSpec, check_rib, write_ribs_dxf

        foil = self.current or self.base
        chords = self.chord_list()
        if not chords:
            raise ValueError("Informe as cordas em mm.")
        specs = [RibSpec(c, label=f"N{k + 1} {foil.name} c={c:.0f}", spar_x=self.rib_spar_x.get(0.25),
                         spar_shape=self.rib_shape.get() or "circulo", spar_width_mm=self.rib_w.get(10.0),
                         spar_height_mm=self.rib_h.get(10.0), skin_mm=self.rib_skin.get(0.0) or 0.0,
                         min_te_mm=self.rib_te.get(1.0)) for k, c in enumerate(chords)]
        warnings = [w for sp in specs for w in check_rib(foil, sp)]
        write_ribs_dxf(foil, specs, path)
        return [f"{len(specs)} nervura(s) gravada(s) em {path} (mm)."] + warnings

    def _export_dxf(self) -> None:
        if self.current is None and self.base is None and not self._load():
            return
        foil = self.current or self.base
        path, _ = QFileDialog.getSaveFileName(self, "Salvar nervuras", f"{foil.name}_nervuras.dxf", "DXF (*.dxf)")
        if not path:
            return
        try:
            lines = self.write_dxf(Path(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Nervuras", str(exc))
            return
        for i, ln in enumerate(lines):
            self.log.append_line("INFO" if i == 0 else "WARNING", ln)
        self.app.set_status(lines[0] + (f" {len(lines) - 1} aviso(s) no Log." if len(lines) > 1 else ""))

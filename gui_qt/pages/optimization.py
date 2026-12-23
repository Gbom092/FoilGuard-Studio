"""Otimização de perfis (interface PySide6).

Mesmos campos e a mesma configuração da aba do Tkinter
(``gui/optimization_interface``): roda ``pipelines.optimization.run_optimization``
e o resultado vai para o mesmo arquivo de análises do projeto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QRadioButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.config import AeroConstraint, AppConfig, ConfigError, FlightPhase, ObjectiveTerm
from gui_qt.optimization_views import VIEWS, OptViewData, gain_metrics, plot_cp
from gui_qt.pages.base import BasePage
from gui_qt.widgets import ComboBox, Card, ChartDeck, Choice, Grid, NumField, TextField, fill_table, hint, rule, table

#: Objetivos oferecidos, com o sentido padrão (igual à aba do Tkinter).
OBJECTIVE_OPTIONS = [
    ("CLmax", "maximize", "CL máximo"),
    ("CLref", "maximize", "CL no intervalo de referência"),
    ("alpha_stall", "maximize", "Ângulo de estol"),
    ("CL_CDref", "maximize", "Eficiência no intervalo"),
    ("CL_CDmax", "maximize", "Eficiência máxima"),
    ("CDref", "minimize", "Arrasto no intervalo"),
    ("CDmax", "minimize", "Arrasto máximo"),
    ("CDmin", "minimize", "Arrasto mínimo"),
    ("CMref", "target", "CM no intervalo"),
    ("CMmin", "target", "CM mínimo"),
    ("payload_kg", "maximize", "Carga útil (Missão › Carga útil)"),
]
SENSES = {"maximize": "maximizar", "minimize": "minimizar", "target": "alvo"}
DEFAULT_CONSTRAINTS = [("CMmin", ">=", -0.05), ("CMref", ">=", -0.15), ("CDref", "<=", 0.03),
                       ("alpha_stall", ">=", 12.0), ("CLmax", ">=", 1.2)]
ALGORITHMS = {"differential_evolution": "Evolução diferencial", "nsga2": "NSGA-II (Pareto)",
              "nelder_mead": "Nelder-Mead (refino local)"}
PARAMS = {"cst": "CST (Kulfan)", "hicks_henne": "Hicks-Henne (bolhas)"}
RANKING = {"absolute": "Valores absolutos: qual otimizado é o melhor",
           "relative_gain": "Ganhos relativos: qual respondeu melhor",
           "hybrid": "Híbrido: desempenho final e ganho"}
SIZES = ("xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge")
ALGO_NOTES = {
    "differential_evolution": "Populacional, sem gradiente, robusta ao ruído do XFOIL e capaz de escapar de mínimos "
                              "locais. Escolha padrão para este problema.",
    "nsga2": "Gera a fronteira de Pareto em vez de uma solução só. Use quando os objetivos brigam entre si e você "
             "quer ver o custo de cada troca. Pede mais avaliações.",
    "nelder_mead": "Busca local por simplex. Só para refinar uma solução que já é boa: frágil em muitas dimensões "
                   "e não escapa de mínimos locais.",
}


def _cell_check(table: QTableWidget, row: int) -> QCheckBox:
    box = QCheckBox()
    holder = QWidget()
    lay = QHBoxLayout(holder)
    lay.setContentsMargins(6, 0, 0, 0)
    lay.addWidget(box)
    table.setCellWidget(row, 0, holder)
    return box


def _grid_table(headers: List[str], rows: int, widths: Dict[int, int], stretch: int) -> QTableWidget:
    t = QTableWidget(rows, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setSelectionMode(QTableWidget.NoSelection)
    t.setFocusPolicy(Qt.NoFocus)
    head = t.horizontalHeader()
    head.setSectionResizeMode(QHeaderView.Interactive)
    head.setSectionResizeMode(stretch, QHeaderView.Stretch)
    for c, w in widths.items():
        t.setColumnWidth(c, w)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    return t


def _fit_height(t: QTableWidget) -> None:
    t.resizeRowsToContents()
    h = t.horizontalHeader().height() + sum(t.rowHeight(r) for r in range(t.rowCount())) + 4
    t.setFixedHeight(h)


class ObjectivesTable:
    """Usar · Objetivo · Sentido · Peso · Alvo."""

    def __init__(self) -> None:
        t = _grid_table(["", "Objetivo", "Sentido", "Peso", "Alvo"], len(OBJECTIVE_OPTIONS),
                        {0: 34, 2: 104, 3: 58, 4: 58}, 1)
        self.table = t
        self.rows: List[Dict[str, Any]] = []
        for r, (metric, sense, label) in enumerate(OBJECTIVE_OPTIONS):
            box = _cell_check(t, r)
            item = QTableWidgetItem(label)
            item.setFlags(Qt.ItemIsEnabled)
            item.setToolTip(metric)
            t.setItem(r, 1, item)
            sense_box = Choice(SENSES)
            sense_box.set(sense)
            t.setCellWidget(r, 2, sense_box)
            w = NumField(0.25, width=58)
            tg = NumField(0.0 if sense == "target" else "", width=58)
            for f in (w, tg):
                f.setFrame(False)
            t.setCellWidget(r, 3, w)
            t.setCellWidget(r, 4, tg)
            row = {"metric": metric, "enabled": box, "sense": sense_box, "weight": w, "target": tg}
            box.stateChanged.connect(lambda *_: self._shade())
            sense_box.currentIndexChanged.connect(lambda *_: self._shade())
            self.rows.append(row)
        _fit_height(t)
        self._shade()

    def _shade(self) -> None:
        for row in self.rows:
            on = row["enabled"].isChecked()
            row["sense"].setEnabled(on)
            row["weight"].setEnabled(on)
            row["target"].setEnabled(on and row["sense"].get() == "target")

    def load(self, objectives) -> None:
        by = {o.metric: o for o in objectives}
        for row in self.rows:
            term = by.get(row["metric"])
            row["enabled"].setChecked(term is not None)
            if term is not None:
                row["sense"].set(term.sense)
                row["weight"].set(term.weight)
                row["target"].set(term.target)
        self._shade()

    def collect(self) -> List[ObjectiveTerm]:
        out = []
        for row in self.rows:
            if not row["enabled"].isChecked():
                continue
            sense = row["sense"].get()
            target = row["target"].get(None)
            if sense == "target" and target is None:
                raise ValueError(f"O objetivo '{row['metric']}' está no modo alvo, mas sem valor-alvo.")
            out.append(ObjectiveTerm(metric=row["metric"], sense=sense, weight=row["weight"].get(1.0),
                                     target=target if sense == "target" else None))
        if not out:
            raise ValueError("Selecione ao menos um objetivo para a otimização.")
        return out


class ConstraintsTable:
    """Usar · Métrica · Operador · Valor, com as restrições do projeto além das padrão."""

    def __init__(self) -> None:
        from xfoil.polar import METRIC_NAMES

        self.metric_names = list(METRIC_NAMES)
        self.table = _grid_table(["", "Métrica", "Operador", "Valor"], 0, {0: 34, 2: 80, 3: 80}, 1)
        self.rows: List[Dict[str, Any]] = []
        for metric, op, value in DEFAULT_CONSTRAINTS:
            self._add(metric, op, value, False)
        _fit_height(self.table)

    def _add(self, metric: str, op: str, value: float, enabled: bool) -> None:
        t = self.table
        r = t.rowCount()
        t.insertRow(r)
        box = _cell_check(t, r)
        box.setChecked(enabled)
        m = Choice(self.metric_names)
        m.set(metric)
        o = Choice([">=", "<=", "=="])
        o.set(op)
        v = NumField(value, width=80)
        v.setFrame(False)
        t.setCellWidget(r, 1, m)
        t.setCellWidget(r, 2, o)
        t.setCellWidget(r, 3, v)
        self.rows.append({"enabled": box, "metric": m, "operator": o, "value": v})

    def load(self, constraints) -> None:
        by = {c.metric: c for c in constraints}
        used = set()
        for row in self.rows:
            c = by.get(row["metric"].get())
            row["enabled"].setChecked(c is not None)
            if c is not None:
                row["operator"].set(c.operator)
                row["value"].set(c.value)
                used.add(c.metric)
        for c in constraints:
            if c.metric not in used:
                self._add(c.metric, c.operator, c.value, True)
                used.add(c.metric)
        _fit_height(self.table)

    def collect(self) -> List[AeroConstraint]:
        return [AeroConstraint(metric=row["metric"].get(), operator=row["operator"].get(),
                               value=row["value"].get(0.0))
                for row in self.rows if row["enabled"].isChecked()]


class OptimizationPage(BasePage):
    attr = "optimization_tab"
    title = "Otimização de perfis"
    pills = ("CST / Hicks-Henne", "evolução diferencial · NSGA-II")
    run_text = "Rodar otimização"
    input_subfolder = "profiles_optimization"

    def __init__(self, app: Any) -> None:
        from PySide6.QtCore import QTimer

        from gui_qt.live import LiveOptimization

        super().__init__(app)
        self.folder.textChanged.connect(lambda *_: self._folder_changed())
        self.filter.editingFinished.connect(self._folder_changed)
        # Ao vivo: o otimizador avisa cada candidato; a tela redesenha o gráfico
        # visível no ritmo que a máquina aguenta (mín. 4 quadros/s).
        self.live = LiveOptimization()
        self._live_version = -1
        self.live_timer = QTimer(self)
        self.live_timer.setSingleShot(True)
        self.live_timer.timeout.connect(self._live_tick)
        self.job.finished.connect(self._live_finished)

    # ------------------------------------------------------------------ #
    # Ao vivo
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self.job.running:
            return
        self.live.reset()
        self._live_version = -1
        self.job.observer = self.live.push
        super().start()
        if self.job.running:
            self.live_timer.start(250)

    def _live_tick(self) -> None:
        import time as _t

        version, snap = self.live.snapshot()
        if version != self._live_version and snap.results:
            self._live_version = version
            t0 = _t.perf_counter()
            self._data.result = snap
            current = self.live.current_profile()
            names = [r.profile for r in snap.results]
            if [self.profile_box.itemData(i) for i in range(self.profile_box.count())][:len(names)] != names:
                self._refresh_profiles(prefer=current if self.follow.isChecked() else None)
            if self.follow.isChecked() and current and self._data.profile != current:
                i = self.profile_box.findData(current)
                if i >= 0:
                    self.profile_box.blockSignals(True)
                    self.profile_box.setCurrentIndex(i)
                    self.profile_box.blockSignals(False)
                self._data.profile = current
            self.deck.refresh()
            spent = _t.perf_counter() - t0
            interval = int(max(250, 1500 * spent))  # não passa de ~40 % do tempo desenhando
        else:
            interval = 250
        if self.job.running:
            self.live_timer.start(interval)

    def _live_finished(self) -> None:
        self.live_timer.stop()
        self.job.observer = None

    def _folder_changed(self) -> None:
        self._data.preview.clear()
        self._refresh_profiles()

    # ------------------------------------------------------------------ #
    def build_form(self, form: QVBoxLayout) -> None:
        from optimizer.surrogate import surrogate_available

        # Origem
        src = Card("Vindo da seleção")
        row = QHBoxLayout()
        self.from_selection = QPushButton("Usar os vencedores da seleção")
        self.from_selection.clicked.connect(self.use_selection_winners)
        row.addWidget(self.from_selection)
        row.addStretch(1)
        src.add_layout(row)
        self.from_selection_note = hint("Aponta a pasta e o filtro para os perfis que venceram o TOPSIS.")
        src.add(self.from_selection_note)
        form.addWidget(src)

        # Avaliador
        ev = Card("Avaliador dos candidatos")
        self.ev_xfoil = QRadioButton("XFOIL (com o pré-filtro NeuralFoil opcional)")
        self.ev_neural = QRadioButton("NeuralFoil como avaliador único")
        group = QButtonGroup(self)
        group.addButton(self.ev_xfoil)
        group.addButton(self.ev_neural)
        self.ev_xfoil.setChecked(True)
        ev.add(self.ev_xfoil)
        row = QHBoxLayout()
        row.addWidget(self.ev_neural)
        row.addStretch(1)
        row.addWidget(QLabel("Rede:"))
        self.ev_size = Choice(SIZES)
        self.ev_size.set("xlarge")
        row.addWidget(self.ev_size)
        ev.add_layout(row)
        available, status = surrogate_available()
        self._prefilter_available = available
        self.prefilter = QCheckBox("Pré-filtro NeuralFoil (descarta candidatos ruins antes do XFOIL)")
        self.prefilter.setEnabled(available)
        ev.add(self.prefilter)
        self.prefilter_status = hint(("✓ " if available else "✗ ") + status)
        ev.add(self.prefilter_status)
        ev.add(hint("Com o NeuralFoil cada candidato custa milissegundos: dá para usar população e gerações bem "
                    "maiores. O ótimo é o da rede (erra alguns %, menos certa perto do estol): confira o perfil "
                    "final no XFOIL antes de construir."))
        self.ev_neural.toggled.connect(self._evaluator_changed)
        form.addWidget(ev)

        # Algoritmo
        alg = Card("Algoritmo e parametrização")
        g = Grid(1)
        self.algorithm = g.add("Algoritmo", Choice(ALGORITHMS))
        self.parameterization = g.add("Parametrização", Choice(PARAMS))
        alg.add_layout(g)
        g2 = Grid(2)
        self.cst_order = g2.add("Ordem CST", NumField(6, "int", 70))
        self.cst_amplitude = g2.add("Amplitude", NumField(0.35, width=70),
                                    "Variação relativa permitida nos coeficientes CST.")
        self.hh_bumps = g2.add("Bolhas", NumField(8, "int", 70), "Hicks-Henne: bolhas por superfície.")
        self.hh_amplitude = g2.add("Amplitude [c]", NumField(0.01, width=70), "Hicks-Henne: amplitude máxima.")
        alg.add_layout(g2)
        self.algorithm_note = hint(ALGO_NOTES["differential_evolution"])
        alg.add(self.algorithm_note)
        self.algorithm.currentIndexChanged.connect(self._algorithm_changed)
        self.parameterization.currentIndexChanged.connect(self._param_changed)
        form.addWidget(alg)

        # Objetivos
        obj = Card("Objetivos")
        self.objectives = ObjectivesTable()
        obj.add(self.objectives.table)
        obj.add(hint("Os pesos são renormalizados para somar 1. Cada termo é medido como melhoria relativa ao "
                     "perfil de partida, para comparar grandezas de escalas diferentes de forma justa."))
        form.addWidget(obj)

        # Restrições aerodinâmicas
        con = Card("Restrições aerodinâmicas")
        self.constraints = ConstraintsTable()
        con.add(self.constraints.table)
        form.addWidget(con)

        # Geometria
        geo = Card("Restrições geométricas")
        g = Grid(2)
        self.thickness_min = g.add("Espessura mín. [c]", NumField(0.06, width=70))
        self.thickness_max = g.add("Espessura máx. [c]", NumField(0.22, width=70))
        self.camber_min = g.add("Arqueamento mín. [c]", NumField(-0.02, width=70))
        self.camber_max = g.add("Arqueamento máx. [c]", NumField(0.10, width=70))
        self.le_radius_min = g.add("Raio BA mín. [c]", NumField(0.002, width=70))
        self.te_thickness_max = g.add("Espessura BF máx. [c]", NumField(0.005, width=70))
        geo.add_layout(g)
        form.addWidget(geo)

        # Robustez e fabricação
        rob = Card("Robustez, pontos de projeto e fabricação", collapsible=True, open=False)
        self.robust_on = QCheckBox("Otimização robusta (julgar também com defeitos de fabricação)")
        rob.add(self.robust_on)
        g = Grid(2)
        self.robust_xtr = g.add("Rugoso: transição x/c", NumField(0.05, width=70), "0 = sem o caso rugoso.")
        self.robust_te = g.add("BF grosso [%]", NumField(0.4, width=70), "0 = sem o caso de bordo de fuga grosso.")
        self.robust_mode = g.add("Combinação", Choice({"pior": "pior caso", "media": "média"}))
        self.robust_w = g.add("Peso dos defeitos", NumField(0.5, width=70), "Só no modo média.")
        rob.add_layout(g)
        rob.add(rule())
        self.mp_on = QCheckBox("Vários pontos de projeto (Reynolds)")
        rob.add(self.mp_on)
        g = Grid(1)
        self.mp_points = g.add("Pontos", TextField("decolagem 200000 0.5; cruzeiro 400000 0.5"),
                               "nome Re peso; nome Re peso; …")
        rob.add_layout(g)
        rob.add(rule())
        rob.add(hint("Fabricação (0 = desligada):"))
        g = Grid(2)
        self.mf_spar_x = g.add("Longarina x/c", NumField(0.0, width=70))
        self.mf_spar_t = g.add("t mín. na longarina [%]", NumField(0.0, width=70))
        self.mf_curv = g.add("Curvatura máx. [1/c]", NumField(0.0, width=70))
        self.mf_te = g.add("BF mín. [%]", NumField(0.0, width=70))
        self.mf_gap = g.add("TGAP [%]", NumField(0.0, width=70),
                            "Abertura fixa do bordo de fuga aplicada à partida, aos candidatos e ao resultado "
                            "(como o GDES › TGAP do XFOIL). 0 = como a forma der.")
        self.mf_gap_blend = g.add("Mistura do TGAP [c]", NumField(0.8, width=70))
        rob.add_layout(g)
        g = Grid(1)
        self.mf_stations = g.add("t mín. em estações", TextField(""),
                                 "x/c: t %; …  ex.: 0,6: 6; 0,75: 4; 0,9: 2. Segura a parte de trás do perfil.")
        rob.add_layout(g)
        self.mf_reflex = QCheckBox("Sem reflexo no bordo de fuga")
        rob.add(self.mf_reflex)
        rob.add(hint("Cada caso extra é uma polar a mais por candidato: robusta com os dois defeitos em dois "
                     "pontos são 6 polares por candidato."))
        form.addWidget(rob)

        # Parada
        stop = Card("Critérios de parada e ranking final")
        g = Grid(2)
        self.population = g.add("População", NumField(6, "int", 70),
                                "Evolução diferencial: indivíduos por geração = população × nº de variáveis "
                                "(CST ordem 6: 14 variáveis, população 6 = 84). NSGA-II: 2×.")
        self.max_iterations = g.add("Máx. gerações", NumField(60, "int", 70))
        self.stall_generations = g.add("Sem melhoria", NumField(15, "int", 70), "Gerações sem melhoria para parar.")
        self.tolerance = g.add("Tolerância", NumField(1e-4, width=70), "Melhoria mínima de J (1e-4 = 0,01%).")
        self.max_time = g.add("Tempo máx. [s]", NumField(3600, width=70), "Por perfil.")
        stop.add_layout(g)
        self.eval_estimate = hint("")
        stop.add(self.eval_estimate)
        stop.add(rule())
        self.ranking_mode = {}
        group = QButtonGroup(self)
        for key, label in RANKING.items():
            rb = QRadioButton(label)
            group.addButton(rb)
            stop.add(rb)
            self.ranking_mode[key] = rb
        self.ranking_mode["hybrid"].setChecked(True)
        for f in (self.population, self.max_iterations, self.cst_order):
            f.textChanged.connect(self._estimate)
        form.addWidget(stop)
        self._param_changed()

    # ------------------------------------------------------------------ #
    def build_results(self, results: QVBoxLayout) -> None:
        self._data = OptViewData()
        self.deck = ChartDeck("Gráficos da otimização")
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 0, 4)
        cl.addWidget(QLabel("Perfil"))
        self.profile_box = ComboBox()
        self.profile_box.setMinimumWidth(110)
        self.profile_box.currentIndexChanged.connect(self._profile_changed)
        cl.addWidget(self.profile_box)
        self.follow = QCheckBox("Ao vivo")
        self.follow.setChecked(True)
        self.follow.setToolTip("Durante a otimização, acompanha o perfil que está sendo otimizado e redesenha "
                               "o gráfico aberto a cada novo candidato.")
        cl.addWidget(self.follow)
        self.deck.corner(corner)
        self.alpha_cp = QDoubleSpinBox()
        self.alpha_cp.setRange(-10.0, 20.0)
        self.alpha_cp.setDecimals(1)
        self.alpha_cp.setValue(4.0)
        self.alpha_cp.setSuffix(" °")
        self.alpha_cp.valueChanged.connect(self._alpha_changed)
        for group, label, fn, note in VIEWS:
            controls = None
            if fn is plot_cp:
                controls = QWidget()
                hl = QHBoxLayout(controls)
                hl.setContentsMargins(8, 0, 0, 0)
                hl.addWidget(QLabel("α"))
                hl.addWidget(self.alpha_cp)
            self.deck.add_view(group, label, self._painter(fn), note, controls)
        self.deck.available = True
        results.addWidget(self.deck, 5)

        card = Card("Resultado por perfil")
        self.table = table(["Rank", "Perfil", "C*", "Status"])
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setMinimumHeight(140)
        self.table.itemSelectionChanged.connect(self._row_selected)
        card.add(self.table)
        row = QHBoxLayout()
        b1 = QPushButton("Copiar selecionados para perfis 3D")
        b1.clicked.connect(self._copy_to_aircraft)
        b2 = QPushButton("Abrir pasta dos .dat")
        b2.clicked.connect(self._open_output_folder)
        b3 = QPushButton("Sensibilidade dos otimizados")
        b3.setToolTip("Leva partida e otimizado para a Sensibilidade construtiva, para comparar a robustez.")
        b3.clicked.connect(self._to_sensitivity)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        card.add_layout(row)
        row = QHBoxLayout()
        row.addWidget(b3)
        self.table_note = QLabel("")
        self.table_note.setObjectName("Hint")
        self.table_note.setWordWrap(True)
        row.addWidget(self.table_note, 1)
        card.add_layout(row)
        results.addWidget(card, 3)

    def set_palette(self, palette) -> None:
        super().set_palette(palette)
        self._data.palette = palette
        self.deck.set_palette(palette)

    def palette_or_none(self):
        return getattr(self.app, "palette", None)

    def _painter(self, fn):
        return lambda fig: fn(fig, self._data)

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        opt = config.optimizer
        (self.ev_neural if opt.evaluator == "neuralfoil" else self.ev_xfoil).setChecked(True)
        self.ev_size.set(config.neuralfoil.model_size or "xlarge")
        self.algorithm.set(opt.algorithm)
        self.parameterization.set(opt.parameterization)
        self.cst_order.set(opt.cst_order)
        self.cst_amplitude.set(opt.cst_bound_amplitude)
        self.hh_bumps.set(opt.hicks_henne_bumps)
        self.hh_amplitude.set(opt.hicks_henne_amplitude)
        self.population.set(opt.population_size)
        self.max_iterations.set(opt.max_iterations)
        self.stall_generations.set(opt.stall_generations)
        self.tolerance.set(opt.tolerance)
        self.max_time.set(opt.max_time_seconds)
        self.ranking_mode.get(opt.final_ranking_mode, self.ranking_mode["hybrid"]).setChecked(True)
        self.prefilter.setChecked(bool(opt.prefilter.enabled) and self._prefilter_available)
        r = opt.robust
        self.robust_on.setChecked(r.enabled)
        self.robust_xtr.set(r.rough_xtr)
        self.robust_te.set(100 * r.te_thickness)
        self.robust_mode.set("pior" if r.mode == "pior" else "media")
        self.robust_w.set(r.weight)
        self.mp_on.setChecked(opt.multipoint.enabled)
        self.mp_points.set("; ".join(f"{getattr(p, 'name', '')} {getattr(p, 'reynolds', 0):g} {getattr(p, 'weight', 0):g}"
                                     for p in opt.multipoint.points))
        mf = opt.manufacturing
        self.mf_spar_x.set(mf.spar_x)
        self.mf_spar_t.set(100 * mf.spar_min_thickness)
        self.mf_curv.set(mf.max_curvature)
        self.mf_te.set(100 * mf.min_te_thickness)
        self.mf_reflex.setChecked(mf.no_reflex)
        self.mf_stations.set(format_stations(getattr(mf, "thickness_stations", []) or []))
        self.mf_gap.set(100 * getattr(mf, "te_gap", 0.0))
        self.mf_gap_blend.set(getattr(mf, "te_gap_blend", 0.8))
        gc = opt.geometry
        self.thickness_min.set(gc.thickness_min)
        self.thickness_max.set(gc.thickness_max)
        self.camber_min.set(gc.camber_min)
        self.camber_max.set(gc.camber_max)
        self.le_radius_min.set(gc.le_radius_min)
        self.te_thickness_max.set(gc.te_thickness_max)
        self.objectives.load(opt.objectives)
        self.constraints.load(opt.aero_constraints)
        self._evaluator_changed()
        self._algorithm_changed()
        self._param_changed()
        self._refresh_profiles()

    def apply_to_config(self, config: AppConfig) -> None:
        opt = config.optimizer
        opt.evaluator = "neuralfoil" if self.ev_neural.isChecked() else "xfoil"
        if opt.evaluator == "neuralfoil":
            config.neuralfoil.model_size = self.ev_size.get()
        opt.algorithm = self.algorithm.get()
        opt.parameterization = self.parameterization.get()
        opt.cst_order = self.cst_order.get(opt.cst_order)
        opt.cst_bound_amplitude = self.cst_amplitude.get(opt.cst_bound_amplitude)
        opt.hicks_henne_bumps = self.hh_bumps.get(opt.hicks_henne_bumps)
        opt.hicks_henne_amplitude = self.hh_amplitude.get(opt.hicks_henne_amplitude)
        opt.population_size = self.population.get(opt.population_size)
        opt.max_iterations = self.max_iterations.get(opt.max_iterations)
        opt.stall_generations = self.stall_generations.get(opt.stall_generations)
        opt.tolerance = self.tolerance.get(opt.tolerance)
        opt.max_time_seconds = self.max_time.get(opt.max_time_seconds)
        opt.final_ranking_mode = next(k for k, rb in self.ranking_mode.items() if rb.isChecked())
        if self._prefilter_available:
            opt.prefilter.enabled = self.prefilter.isChecked()
        r = opt.robust
        r.enabled = self.robust_on.isChecked()
        r.rough_xtr = self.robust_xtr.get(0.05)
        r.te_thickness = self.robust_te.get(0.4) / 100.0
        r.mode = self.robust_mode.get()
        r.weight = self.robust_w.get(0.5)
        opt.multipoint.enabled = self.mp_on.isChecked()
        pts = []
        for chunk in self.mp_points.get("").split(";"):
            parts = chunk.split()
            if len(parts) >= 3:
                try:
                    pts.append(FlightPhase(" ".join(parts[:-2]), float(parts[-2].replace(",", ".")),
                                           float(parts[-1].replace(",", "."))))
                except ValueError:
                    raise ValueError(f"Ponto de projeto inválido: '{chunk.strip()}' (use: nome Re peso).")
        if pts:
            opt.multipoint.points = pts
        mf = opt.manufacturing
        mf.spar_x = self.mf_spar_x.get(0.0)
        mf.spar_min_thickness = self.mf_spar_t.get(0.0) / 100.0
        mf.max_curvature = self.mf_curv.get(0.0)
        mf.min_te_thickness = self.mf_te.get(0.0) / 100.0
        mf.no_reflex = self.mf_reflex.isChecked()
        mf.thickness_stations = parse_stations(self.mf_stations.get(""))
        mf.te_gap = self.mf_gap.get(0.0) / 100.0
        mf.te_gap_blend = self.mf_gap_blend.get(0.8)
        gc = opt.geometry
        gc.thickness_min = self.thickness_min.get(gc.thickness_min)
        gc.thickness_max = self.thickness_max.get(gc.thickness_max)
        gc.camber_min = self.camber_min.get(gc.camber_min)
        gc.camber_max = self.camber_max.get(gc.camber_max)
        gc.le_radius_min = self.le_radius_min.get(gc.le_radius_min)
        gc.te_thickness_max = self.te_thickness_max.get(gc.te_thickness_max)
        opt.objectives = self.objectives.collect()
        opt.aero_constraints = self.constraints.collect()
        opt.validate()

    def evaluator_for(self, config: AppConfig) -> str:
        return config.optimizer.evaluator

    def execute(self, context):
        from pipelines.optimization import run_optimization

        return run_optimization(context, input_folder=self.folder.text() or None,
                                profile_filter=self.profile_filter(),
                                generate_plots=self.generate_plots.isChecked(),
                                generate_report=self.generate_report.isChecked())

    # ------------------------------------------------------------------ #
    # Resultado
    # ------------------------------------------------------------------ #
    def on_success(self, result) -> None:
        self._data.result = result
        self._data.objective_labels = [o.metric for o in self.app.app_config.optimizer.objectives] \
            if getattr(self.app, "app_config", None) else []
        items = self._data.ordered()
        metrics = gain_metrics(items, 4)
        headers = ["Rank", "Perfil", "C*", "Status"] + [f"Δ{m} %" for m in metrics] + ["J partida → fim", "Aval."]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        topsis = getattr(result, "topsis", None)
        rows = []
        tips: Dict[str, str] = {}
        for k, r in enumerate(items, start=1):
            score = topsis.score_of(r.profile) if topsis is not None else float("nan")
            rep = getattr(r, "constraint_report", None)
            if not getattr(r, "succeeded", True):
                status = "Sem melhora"
            elif rep is not None and not rep.feasible:
                status = "Viola " + ", ".join(dict.fromkeys(v.split()[0] for v in rep.violations if v.split()))
                tips[r.profile] = "\n".join(rep.violations)
            else:
                status = "OK"
            rows.append([k, r.profile, "—" if score != score else f"{score:.3f}", status]
                        + [_pct(r.gains.get(m)) for m in metrics]
                        + [f"{r.initial_objective:.3f} → {r.best_objective:.3f}", r.n_evaluations])
        for name, reason in getattr(result, "failures", []) or []:
            rows.append(["—", name, "—", f"Falhou: {reason}"] + [""] * len(metrics) + ["", ""])
        fill_table(self.table, rows)
        warn = getattr(self.palette_or_none(), "warn", "#F0A030")
        from PySide6.QtGui import QColor

        for k in range(self.table.rowCount()):
            it = self.table.item(k, 3)
            if it is None:
                continue
            it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            if it.text() != "OK":
                it.setForeground(QColor(warn))
                name = self.table.item(k, 1).text()
                it.setToolTip(tips.get(name, it.text()))
        ok = sum(1 for r in items if getattr(r, "succeeded", True))
        self.table_note.setText(f"{len(items)} perfil(is) · {ok} melhorado(s)")
        self._refresh_profiles(prefer=items[0].profile if items else None)

    def clear_result(self) -> None:
        super().clear_result()
        self._data.result = None
        self.table.setRowCount(0)
        self.table_note.setText("")
        self._refresh_profiles()

    # ------------------------------------------------------------------ #
    # Perfis do seletor dos gráficos
    # ------------------------------------------------------------------ #
    def _refresh_profiles(self, prefer: Optional[str] = None) -> None:
        names = [r.profile for r in self._data.ordered()]
        for n in self._folder_profiles():
            if n not in names:
                names.append(n)
        current = prefer or self.profile_box.currentData() or (names[0] if names else "")
        done = {r.profile for r in self._data.items()}
        self.profile_box.blockSignals(True)
        self.profile_box.clear()
        for n in names:
            self.profile_box.addItem(("✓ " if n in done else "") + n, n)
        i = self.profile_box.findData(current)
        self.profile_box.setCurrentIndex(max(i, 0))
        self.profile_box.blockSignals(False)
        self._profile_changed()

    def _folder_profiles(self) -> List[str]:
        folder = Path(self.folder.text() or ".")
        if not folder.is_dir():
            return []
        wanted = {w.lower() for w in (self.profile_filter() or [])}
        return [p.stem for p in sorted(folder.glob("*.dat")) if not wanted or p.stem.lower() in wanted]

    def _profile_changed(self, *_):
        self._data.profile = self.profile_box.currentData() or ""
        if self._data.profile and self._data.current() is None and self._data.profile not in self._data.preview:
            self._load_preview(self._data.profile)
        self.deck.refresh()

    def _load_preview(self, name: str) -> None:
        from optimizer.optimizer import describe_parameterization
        from xfoil.geometry import Airfoil

        path = Path(self.folder.text() or ".") / f"{name}.dat"
        try:
            foil = Airfoil.from_file(path)
            config = self.app.app_config.copy()
            try:
                self.apply_to_config(config)
            except Exception:  # noqa: BLE001 - prévia usa o que der da configuração
                pass
            self._data.preview[name] = (foil, describe_parameterization(foil, config.optimizer))
        except Exception as exc:  # noqa: BLE001
            self.log.append_line("WARNING", f"Prévia da parametrização de {name}: {exc}")

    def _row_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        item = self.table.item(rows[0], 1)
        if item is None:
            return
        i = self.profile_box.findData(item.text())
        if i >= 0:
            self.profile_box.setCurrentIndex(i)

    def _alpha_changed(self, value: float) -> None:
        self._data.alpha_cp = float(value)
        self.deck.refresh()

    # ------------------------------------------------------------------ #
    # Ações
    # ------------------------------------------------------------------ #
    def use_selection_winners(self) -> None:
        sel = getattr(self.app, "pages", {}).get("selection_tab")
        result = getattr(sel, "last_result", None)
        winners = list(getattr(result, "winners", None) or [])
        if sel is None or not winners:
            QMessageBox.information(self, "Otimização", "Rode a seleção de perfis primeiro.")
            return
        self.prepare(sel.folder.text(), winners)

    def prepare(self, folder: str, names: List[str]) -> None:
        self.folder.setText(folder)
        self.filter.setText(", ".join(names))
        self._data.preview.clear()
        self._refresh_profiles()
        self.from_selection_note.setText(f"Preparado para {', '.join(names)}. Confira os ajustes e rode.")
        self.app.set_status(f"Otimização preparada para {', '.join(names)}.")

    def _selected_profiles(self) -> List[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        names = [self.table.item(r, 1).text() for r in rows if self.table.item(r, 1)]
        return names or [r.profile for r in self._data.ordered() if getattr(r, "succeeded", True)][:1]

    def _optimized_files(self, names: List[str]) -> List[Path]:
        from iolayer.file_manager import safe_filename

        root = Path(self.app.app_config.runtime.outputs_dir)
        out = []
        for n in names:
            hits = sorted(root.rglob(f"{safe_filename(n)}_optimized.dat"), key=lambda p: p.stat().st_mtime,
                          reverse=True)
            if hits:
                out.append(hits[0])
        return out

    def _copy_to_aircraft(self) -> None:
        import shutil

        files = self._optimized_files(self._selected_profiles())
        if not files:
            QMessageBox.information(self, "Perfis 3D", "Nenhum .dat otimizado encontrado para os selecionados.")
            return
        dest = Path(self.app.app_config.runtime.inputs_dir) / "profiles_aircraft"
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.resolve() != (dest / f.name).resolve():
                shutil.copy2(f, dest / f.name)
        QMessageBox.information(self, "Perfis 3D", f"Copiado(s) para {dest}:\n" + "\n".join(f.stem for f in files))

    def _to_sensitivity(self) -> None:
        page = getattr(self.app, "pages", {}).get("sensitivity_tab")
        if page is None:
            return
        page.use_optimized()
        self.app.goto("sensitivity_tab")

    def _open_output_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        files = self._optimized_files(self._selected_profiles())
        folder = files[0].parent if files else Path(self.app.app_config.runtime.outputs_dir)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ #
    def _evaluator_changed(self, *_):
        neural = self.ev_neural.isChecked()
        self.ev_size.setEnabled(neural)
        self.prefilter.setEnabled(self._prefilter_available)
        # Com o NeuralFoil como avaliador único o pré-filtro seria redundante.
        self.prefilter.setVisible(not neural)
        self.prefilter_status.setVisible(not neural)

    def _algorithm_changed(self, *_):
        self.algorithm_note.setText(ALGO_NOTES.get(self.algorithm.get(), ""))

    def _param_changed(self, *_):
        cst = self.parameterization.get() == "cst"
        for f in (self.cst_order, self.cst_amplitude):
            f.setEnabled(cst)
        for f in (self.hh_bumps, self.hh_amplitude):
            f.setEnabled(not cst)
        if hasattr(self, "_data"):
            self._data.preview.clear()
        self._estimate()
        if hasattr(self, "deck"):
            self._profile_changed()

    def _estimate(self, *_):
        cst = self.parameterization.get() == "cst"
        n_var = 2 * (self.cst_order.get(6) + 1) if cst else 2 * self.hh_bumps.get(8)
        pop = self.population.get(6) * n_var
        if self.algorithm.get() == "nsga2":
            pop *= 2
        gens = self.max_iterations.get(60)
        self.eval_estimate.setText(f"{n_var} variáveis · {pop} candidatos por geração · até ≈ {pop * gens:,} "
                                   f"avaliações por perfil".replace(",", "."))


def _pct(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if v != v else f"{v:+.1f}"


def parse_stations(text: str) -> list:
    """``"0,75: 4; 0,9: 2"`` → ``[[0.75, 0.04], [0.9, 0.02]]`` (espessura em % → fração)."""
    out = []
    for chunk in (text or "").replace("|", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ConfigError(f"Estação '{chunk}': use x/c: espessura %, ex.: 0,75: 4.")
        a, b = chunk.split(":", 1)
        try:
            out.append([float(a.strip().replace(",", ".")), float(b.strip().replace("%", "").replace(",", ".")) / 100])
        except ValueError:
            raise ConfigError(f"Estação '{chunk}': números inválidos.") from None
    return out


def format_stations(items) -> str:
    parts = []
    for item in items:
        try:
            parts.append(f"{float(item[0]):g}: {100 * float(item[1]):g}".replace(".", ","))
        except (TypeError, ValueError, IndexError):
            continue
    return "; ".join(parts)

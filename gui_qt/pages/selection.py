"""Seleção de perfis por TOPSIS (interface PySide6).

Mesmos campos e a mesma configuração da aba do Tkinter (``gui/selection_interface``):
o resultado é o mesmo objeto ``SelectionResult`` e vai para o mesmo arquivo de
análises do projeto.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QDoubleSpinBox, QHBoxLayout, QSpinBox, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QRadioButton,
    QTabWidget, QVBoxLayout, QWidget,
)

from core.config import (
    CONFIG_CUSTOM, CONFIG_FLYING_WING, CONFIG_HTAIL, CONFIG_HTAIL_INVERTED, CONFIG_VTAIL, CONFIG_WING, AppConfig,
    FlightPhase, MetricSpec,
)
from core.missions import mission_description, mission_names
from core.presets import apply_configuration_preset, preset_rationale
from gui_qt.pages.base import BasePage
from gui_qt.selection_views import VIEWS, ViewData, plot_cp
from gui_qt.widgets import Card, ChartDeck, Choice, Grid, MetricsTable, NumField, TextField, fill_table, hint, rule, table

CONFIG_LABELS = {
    CONFIG_WING: "Asa", CONFIG_FLYING_WING: "Asa voadora", CONFIG_HTAIL: "Empenagem horizontal",
    CONFIG_HTAIL_INVERTED: "Empenagem horizontal (perfil invertido)", CONFIG_VTAIL: "Empenagem vertical",
    CONFIG_CUSTOM: "Personalizada",
}
FLOW_LABELS = {"none": "Nenhum", "panel": "Painéis (Cp, instantâneo)", "panel_lbm": "Painéis + túnel LBM-LES (lento)"}
NORMALIZATION = {"vector": "vetorial (euclidiana)", "linear_max": "linear pelo máximo", "minmax": "mín-máx",
                 "zscore": "z-score"}
WEIGHTING = {"expert": "especialista (tabela)", "entropy": "entropia", "critic": "CRITIC", "hybrid": "híbrido"}
SIZES = ("xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge")


class SelectionPage(BasePage):
    attr = "selection_tab"
    title = "Seleção de perfis (TOPSIS)"
    pills = ("TOPSIS · multicritério",)
    run_text = "Rodar seleção (TOPSIS)"
    input_subfolder = "profiles_selection"

    # ------------------------------------------------------------------ #
    def build_form(self, form: QVBoxLayout) -> None:
        from topsis.metrics import available_metrics

        # Avaliador
        ev = Card("Avaliador das polares")
        self.ev_group = QButtonGroup(self)
        self.ev_xfoil = QRadioButton("XFOIL (referência; segundos por polar)")
        self.ev_neural = QRadioButton("NeuralFoil (~10 ms por polar)")
        self.ev_group.addButton(self.ev_xfoil)
        self.ev_group.addButton(self.ev_neural)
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
        ev.add(hint("O NeuralFoil é uma rede treinada sobre o XFOIL: erro típico de poucos % em CL e CD, menos certo "
                    "perto do estol. Bom para triar muitos perfis; confirme o topo do ranking no XFOIL."))
        self.ev_neural.toggled.connect(lambda on: self.ev_size.setEnabled(on))
        self.ev_size.setEnabled(False)
        form.addWidget(ev)

        # Configuração e missão
        cfg = Card("Configuração e missão")
        g = Grid(1)
        self.configuration = Choice(CONFIG_LABELS)
        self.configuration.activated.connect(lambda *_: self._apply_preset())
        g.add("Configuração", self.configuration)
        self.mission = Choice(["(nenhuma)"] + mission_names())
        self.mission.currentIndexChanged.connect(lambda *_: self._mission_changed())
        g.add("Missão", self.mission)
        cfg.add_layout(g)
        self.rationale = hint("")
        cfg.add(self.rationale)
        self.mission_text = hint("")
        cfg.add(self.mission_text)
        row = QHBoxLayout()
        b1 = QPushButton("Restaurar pesos sugeridos")
        b1.clicked.connect(self._apply_preset)
        b2 = QPushButton("Aplicar missão")
        b2.clicked.connect(self._apply_mission)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        cfg.add_layout(row)
        form.addWidget(cfg)

        # Pesos
        w = Card("Pesos dos critérios TOPSIS")
        self.metrics = MetricsTable(available_metrics())
        self.metrics.setMinimumHeight(260)
        self.metrics.changed.connect(self._weights_changed)
        w.add(self.metrics)
        row = QHBoxLayout()
        norm = QPushButton("Normalizar (soma = 1)")
        norm.clicked.connect(self.metrics.normalize_weights)
        row.addWidget(norm)
        self.weight_sum = QLabel("")
        self.weight_sum.setObjectName("Hint")
        row.addWidget(self.weight_sum, 1)
        w.add_layout(row)
        w.add(hint("'Alvo' vale para o tipo alvo; 'Limite' para piso e teto obrigatórios."))
        form.addWidget(w)

        # Método
        m = Card("Método de decisão")
        g = Grid(1)
        self.normalization = Choice(NORMALIZATION)
        g.add("Normalização", self.normalization)
        self.weighting = Choice(WEIGHTING)
        g.add("Pesos", self.weighting)
        self.top_n = NumField(5, "int", 70)
        g.add("Nº de vencedores", self.top_n)
        m.add_layout(g)
        form.addWidget(m)

        # Empenagem de referência
        t = Card("Empenagem de referência (CD_trim, CL_CD_trim, CLt_trim)", collapsible=True, open=False)
        g = Grid(2)
        self.trim_vh = g.add("V_H", NumField(0.5))
        self.trim_sh = g.add("S_h/S", NumField(0.18))
        self.trim_ar = g.add("AR cauda", NumField(4.0))
        self.trim_cg = g.add("h_cg − h_ac", NumField(0.05), "CG atrás do centro aerodinâmico, em frações da corda.")
        self.extend_stall = g.add("Estender além do estol [°]", NumField(4.0),
                                  "Se o CL ainda sobe no fim da faixa, o XFOIL roda de novo com α maior. 0 desliga.")
        t.add_layout(g)
        form.addWidget(t)

        # Escoamento 2D
        f = Card("Escoamento 2D no relatório", collapsible=True, open=False)
        g = Grid(1)
        self.flow_mode = Choice(FLOW_LABELS)
        g.add("Modo", self.flow_mode)
        self.flow_top = g.add("Vencedores com figuras", NumField(5, "int", 70))
        self.flow_re = g.add("Reynolds do LBM", NumField(3000))
        f.add_layout(g)
        form.addWidget(f)

        # Fases, Pareto, incerteza
        d = Card("Fases de voo, Pareto e incerteza", collapsible=True, open=False)
        d.add(hint("A carga útil (payload_kg) é uma métrica da tabela de pesos; usa a asa, a propulsão e a pista de "
                   "Missão › Carga útil."))
        self.phases_on = QCheckBox("Métricas ponderadas por fase de voo (vários Reynolds)")
        d.add(self.phases_on)
        self.phases = TextField("decolagem 200000 0.4; subida 300000 0.2; cruzeiro 400000 0.4")
        self.phases.setToolTip("nome Re peso; … Cada perfil roda em cada Reynolds; as métricas viram a média "
                               "ponderada.")
        d.add(self.phases)
        self.pareto_only = QCheckBox("Só a frente de Pareto entra no TOPSIS")
        d.add(self.pareto_only)
        self.unc_on = QCheckBox("Ranking com incerteza (Monte Carlo nos pesos e nas métricas)")
        d.add(self.unc_on)
        g = Grid(2)
        self.unc_n = g.add("Sorteios", NumField(400, "int", 70))
        self.unc_w = g.add("Dispersão dos pesos [%]", NumField(25.0))
        self.unc_m = g.add("Ruído das métricas [%]", NumField(3.0), "Incerteza típica do XFOIL: 2 a 5 % em CL e CD.")
        d.add_layout(g)
        form.addWidget(d)

        # Filtros
        fl = Card("Filtros práticos (0 = desligado)", collapsible=True, open=False)
        g = Grid(2)
        self.f_spar_x = g.add("Longarina x/c", NumField(0.0))
        self.f_spar_t = g.add("Espessura na longarina [%]", NumField(0.0))
        self.f_cm = g.add("|CMref| máximo", NumField(0.0))
        self.f_te = g.add("Bordo de fuga mín. [%]", NumField(0.0))
        self.f_curv = g.add("Curvatura máx. [1/c]", NumField(0.0),
                            "Fora dos primeiros 5 % da corda. Entelagem e balsa: ~10 a 20.")
        fl.add_layout(g)
        self.f_reflex = QCheckBox("Sem reflexo no bordo de fuga")
        fl.add(self.f_reflex)
        fl.add(hint("Quem reprova num filtro sai da decisão."))
        form.addWidget(fl)

        # Sensibilidade dos pesos
        s = Card("Sensibilidade dos pesos", collapsible=True, open=False)
        self.sens_on = QCheckBox("Testar a estabilidade do ranking")
        self.sens_on.setChecked(True)
        s.add(self.sens_on)
        g = Grid(3)
        self.w_min = g.add("Mín.", NumField(0.05, width=70))
        self.w_max = g.add("Máx.", NumField(0.5, width=70))
        self.w_step = g.add("Passo", NumField(0.05, width=70))
        s.add_layout(g)
        self.opt_weights = QCheckBox("Otimizar pesos automaticamente (ranking robusto)")
        s.add(self.opt_weights)
        s.add(hint("Evolução diferencial maximizando a estabilidade do ranking e a entropia dos pesos, ancorada nos "
                   "pesos do especialista."))
        form.addWidget(s)

    # ------------------------------------------------------------------ #
    def build_results(self, results: QVBoxLayout) -> None:
        self._view_data = None
        self.deck = ChartDeck("Gráficos da seleção")
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 0, 4)
        cl.addWidget(QLabel("Top"))
        self.top_k = QSpinBox()
        self.top_k.setRange(2, 10)
        self.top_k.setToolTip("Quantos perfis destacar nos gráficos.")
        self.top_k.setValue(5)
        self.top_k.valueChanged.connect(self._views_changed)
        cl.addWidget(self.top_k)
        self.deck.corner(corner)
        self.alpha_cp = QDoubleSpinBox()
        self.alpha_cp.setRange(-10.0, 20.0)
        self.alpha_cp.setSingleStep(1.0)
        self.alpha_cp.setDecimals(1)
        self.alpha_cp.setValue(4.0)
        self.alpha_cp.setSuffix(" °")
        self.alpha_cp.valueChanged.connect(self._views_changed)
        for group, label, fn, note in VIEWS:
            controls = None
            if fn is plot_cp:
                controls = QWidget()
                hl = QHBoxLayout(controls)
                hl.setContentsMargins(8, 0, 0, 0)
                hl.addWidget(QLabel("α"))
                hl.addWidget(self.alpha_cp)
            self.deck.add_view(group, label, self._painter(fn), note, controls)
        results.addWidget(self.deck, 5)
        card = Card("Ranking TOPSIS")
        self.ranking = table(["Rank", "Perfil", "C*", "Status"])
        self.ranking.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.ranking.setMinimumHeight(170)
        card.add(self.ranking)
        row = QHBoxLayout()
        cmp_btn = QPushButton("Comparar selecionados")
        cmp_btn.clicked.connect(self._compare_selected)
        row.addWidget(cmp_btn)
        opt_btn = QPushButton("Otimizar os vencedores")
        opt_btn.clicked.connect(self._optimize_winners)
        row.addWidget(opt_btn)
        row.addStretch(1)
        self.ranking_note = QLabel("")
        self.ranking_note.setObjectName("Hint")
        row.addWidget(self.ranking_note)
        card.add_layout(row)
        results.addWidget(card, 3)

    def build_extra_tabs(self, tabs: QTabWidget) -> None:
        from PySide6.QtGui import QFont

        self.comparison = QPlainTextEdit()
        self.comparison.setReadOnly(True)
        self.comparison.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPointSizeF(9)
        self.comparison.setFont(font)
        tabs.addTab(self.comparison, "Comparação")

    def set_palette(self, palette) -> None:
        super().set_palette(palette)
        if self._view_data is not None:
            self._view_data.palette = palette
        self.deck.set_palette(palette)

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        t = config.topsis
        (self.ev_neural if t.evaluator == "neuralfoil" else self.ev_xfoil).setChecked(True)
        self.ev_size.set(config.neuralfoil.model_size or "xlarge")
        self.configuration.set(t.configuration)
        self.rationale.setText(preset_rationale(t.configuration))
        self.normalization.set(t.normalization)
        self.weighting.set(t.weighting_method)
        self.top_n.set(t.top_n_winners)
        self.metrics.load(t.metrics)
        trim = config.analysis.trim
        self.trim_vh.set(trim.tail_volume)
        self.trim_sh.set(trim.tail_area_ratio)
        self.trim_ar.set(trim.tail_aspect_ratio)
        self.trim_cg.set(trim.cg_offset)
        self.extend_stall.set(config.analysis.extend_past_stall)
        self.flow_mode.set(config.flow.report_mode)
        self.flow_top.set(config.flow.report_top_n)
        self.flow_re.set(config.flow.lbm_reynolds)
        self.phases_on.setChecked(t.flight_phases.enabled)
        self.phases.set("; ".join(f"{p.name} {p.reynolds:g} {p.weight:g}" for p in t.flight_phases.phases))
        self.pareto_only.setChecked(t.pareto_only)
        self.unc_on.setChecked(t.uncertainty.enabled)
        self.unc_n.set(t.uncertainty.samples)
        self.unc_w.set(100 * t.uncertainty.weight_spread)
        self.unc_m.set(t.uncertainty.metric_noise_pct)
        f = t.filters
        self.f_spar_x.set(f.spar_x)
        self.f_spar_t.set(100 * f.spar_min_thickness)
        self.f_cm.set(f.cm_abs_max)
        self.f_te.set(100 * f.min_te_thickness)
        self.f_curv.set(f.max_curvature)
        self.f_reflex.setChecked(f.no_reflex)
        sens = t.weight_sensitivity
        self.sens_on.setChecked(sens.enabled)
        self.w_min.set(sens.weight_min)
        self.w_max.set(sens.weight_max)
        self.w_step.set(sens.weight_step)
        self.opt_weights.setChecked(sens.optimize_weights)

    def apply_to_config(self, config: AppConfig) -> None:
        t = config.topsis
        t.evaluator = "neuralfoil" if self.ev_neural.isChecked() else "xfoil"
        if t.evaluator == "neuralfoil":
            config.neuralfoil.model_size = self.ev_size.get()
        t.configuration = self.configuration.get()
        t.normalization = self.normalization.get()
        t.weighting_method = self.weighting.get()
        t.top_n_winners = self.top_n.get(5)
        collected = self.metrics.collect()
        if not collected:
            raise ValueError("Marque ao menos uma métrica para o TOPSIS.")
        t.metrics = {name: MetricSpec(criterion=s["criterion"], weight=float(s["weight"] or 0.0), target=s["target"],
                                      bound=s["bound"], enabled=True) for name, s in collected.items()}
        t.flight_phases.enabled = self.phases_on.isChecked()
        phases = []
        for chunk in self.phases.get("").split(";"):
            parts = chunk.split()
            if len(parts) >= 3:
                try:
                    phases.append(FlightPhase(" ".join(parts[:-2]), float(parts[-2]), float(parts[-1])))
                except ValueError:
                    raise ValueError(f"Fase de voo inválida: '{chunk.strip()}' (use: nome Re peso).")
        if phases:
            t.flight_phases.phases = phases
        t.pareto_only = self.pareto_only.isChecked()
        t.uncertainty.enabled = self.unc_on.isChecked()
        t.uncertainty.samples = max(20, self.unc_n.get(400))
        t.uncertainty.weight_spread = self.unc_w.get(25.0) / 100.0
        t.uncertainty.metric_noise_pct = self.unc_m.get(3.0)
        f = t.filters
        f.spar_x = self.f_spar_x.get(0.0)
        f.spar_min_thickness = self.f_spar_t.get(0.0) / 100.0
        f.cm_abs_max = self.f_cm.get(0.0)
        f.min_te_thickness = self.f_te.get(0.0) / 100.0
        f.max_curvature = self.f_curv.get(0.0)
        f.no_reflex = self.f_reflex.isChecked()
        trim = config.analysis.trim
        trim.tail_volume = self.trim_vh.get(trim.tail_volume)
        trim.tail_area_ratio = self.trim_sh.get(trim.tail_area_ratio)
        trim.tail_aspect_ratio = self.trim_ar.get(trim.tail_aspect_ratio)
        trim.cg_offset = self.trim_cg.get(trim.cg_offset)
        config.analysis.extend_past_stall = self.extend_stall.get(config.analysis.extend_past_stall)
        config.flow.report_mode = self.flow_mode.get()
        config.flow.report_top_n = self.flow_top.get(config.flow.report_top_n)
        config.flow.lbm_reynolds = self.flow_re.get(config.flow.lbm_reynolds)
        sens = t.weight_sensitivity
        sens.enabled = self.sens_on.isChecked()
        sens.weight_min = self.w_min.get(sens.weight_min)
        sens.weight_max = self.w_max.get(sens.weight_max)
        sens.weight_step = self.w_step.get(sens.weight_step)
        sens.optimize_weights = self.opt_weights.isChecked()

    def evaluator_for(self, config: AppConfig) -> str:
        return config.topsis.evaluator

    def execute(self, context):
        from pipelines.selection import run_selection

        return run_selection(context, input_folder=self.folder.text() or None, profile_filter=self.profile_filter(),
                             generate_plots=self.generate_plots.isChecked(),
                             generate_report=self.generate_report.isChecked())

    # ------------------------------------------------------------------ #
    # Resultado
    # ------------------------------------------------------------------ #
    def on_success(self, result) -> None:
        topsis = getattr(result, "topsis", None)
        if topsis is None:
            self.ranking.setRowCount(0)
            self._view_data = None
            self.deck.set_available(False)
            return
        criteria = list(topsis.criteria)
        weights = np.asarray(topsis.weights, float)
        shown = [criteria[i] for i in np.argsort(-weights)[:4]]
        winners = set(result.winners or [])
        suspicious = set(getattr(result, "suspicious", []) or [])
        headers = ["Rank", "Perfil", "C*"] + shown + ["Status"]
        self.ranking.setColumnCount(len(headers))
        self.ranking.setHorizontalHeaderLabels(headers)
        rows: List[List[Any]] = []
        for r in topsis.ranking():
            name = r["profile"]
            status = ("Vencedor" if name in winners else "Viável") if r.get("feasible", True) else "Reprovado"
            if name in suspicious:
                status += " (pontos descartados)"
            rows.append([r["rank"], name, f"{r['topsis_score']:.3f}"] + [_fmt(r.get(c)) for c in shown] + [status])
        fill_table(self.ranking, rows)
        self.ranking_note.setText(f"{len(rows)} perfis · {len(winners)} vencedor(es)")
        config = getattr(self.app, "app_config", None)
        self._view_data = ViewData(
            result=result, distance_p=float(getattr(getattr(config, "topsis", None), "distance_p", 2.0) or 2.0),
            top_k=self.top_k.value(), alpha_cp=self.alpha_cp.value(), palette=self.palette_or_none(),
            model_size=getattr(getattr(config, "neuralfoil", None), "model_size", None) or "large")
        self.deck.set_available(True)
        if result.winners:
            self._show_comparison(result, list(result.winners))

    def _painter(self, fn):
        def paint(fig):
            if self._view_data is None:
                raise RuntimeError("rode a seleção")
            fn(fig, self._view_data)
        return paint

    def _views_changed(self) -> None:
        if self._view_data is None:
            return
        self._view_data.top_k = self.top_k.value()
        self._view_data.alpha_cp = self.alpha_cp.value()
        self.deck.refresh()

    def clear_result(self) -> None:
        super().clear_result()
        self._view_data = None
        self.ranking.setRowCount(0)
        self.deck.set_available(False)

    def palette_or_none(self):
        return getattr(self.app, "palette", None)

    # ------------------------------------------------------------------ #
    def _weights_changed(self) -> None:
        total = self.metrics.weight_sum()
        self.weight_sum.setText(f"Soma dos pesos = {total:.2f}" + ("" if abs(total - 1) < 0.005 else
                                                                    "  (o TOPSIS normaliza)"))

    def _apply_preset(self) -> None:
        key = self.configuration.get()
        config = self.app.app_config.copy()
        apply_configuration_preset(config, key)
        self.metrics.load(config.topsis.metrics)
        self.rationale.setText(preset_rationale(key))
        self.log.append_line("INFO", f"Pesos sugeridos para '{CONFIG_LABELS.get(key, key)}' aplicados.")

    def _mission_changed(self) -> None:
        name = self.mission.get()
        self.mission_text.setText("" if name == "(nenhuma)" else mission_description(name))

    def _apply_mission(self) -> None:
        name = self.mission.get()
        if name == "(nenhuma)":
            return
        try:
            self.apply_to_config(self.app.app_config)
            config = self.app.apply_mission(name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Missão", str(exc))
            return
        self.load_from_config(config)
        self.log.append_line("INFO", f"Missão '{name}' aplicada.")

    def _compare_selected(self) -> None:
        result = self.last_result
        if result is None:
            QMessageBox.information(self, "Comparação", "Rode a seleção primeiro.")
            return
        rows = sorted({i.row() for i in self.ranking.selectedIndexes()})
        names = [self.ranking.item(r, 1).text() for r in rows]
        if not names:
            QMessageBox.information(self, "Comparação", "Selecione perfis no ranking (Ctrl para vários).")
            return
        self._show_comparison(result, names)

    def _optimize_winners(self) -> None:
        result = self.last_result
        winners = list(getattr(result, "winners", None) or [])
        page = getattr(self.app, "pages", {}).get("optimization_tab")
        if not winners or page is None:
            QMessageBox.information(self, "Otimização", "Rode a seleção primeiro.")
            return
        page.prepare(self.folder.text(), winners)
        self.app.goto("optimization_tab")

    def _show_comparison(self, result, profiles: List[str]) -> None:
        from iolayer.csv_export import format_comparison_text

        if not result.topsis:
            return
        text = format_comparison_text(result.metrics, profiles, list(result.topsis.criteria),
                                      scores={p: result.topsis.score_of(p) for p in profiles})
        self.comparison.setPlainText(text)


def _fmt(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v or "")
    if f != f:
        return "—"
    a = abs(f)
    return f"{f:.4f}" if a < 0.1 else f"{f:.3f}" if a < 10 else f"{f:.1f}"

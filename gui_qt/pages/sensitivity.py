"""Sensibilidade a imprecisões construtivas (interface PySide6).

Mesmos campos e a mesma configuração da aba do Tkinter
(``gui/sensitivity_interface``); roda ``pipelines.sensitivity.run_sensitivity``.
Os gráficos por perfil são os mesmos do relatório (``plots.sensitivity_plots``),
mostrados com as cores do tema e sem deformar; a visão do lote de perfis é
desenhada aqui.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from core.config import AppConfig
from gui_qt.pages.base import BasePage
from gui_qt.selection_views import _empty
from gui_qt.widgets import ComboBox, Card, ChartDeck, Choice, Grid, NumField, TextField, fill_table, hint, rule, table

INDEX_METRICS = ("CLmax", "CLref", "CDref", "CL_CDref", "CMref", "alpha_stall")
SURFACES = {"upper": "extradorso", "lower": "intradorso", "both": "os dois"}

#: (grupo, chave, título, como ler) — mesmas páginas da janela de gráficos clássica.
PROFILE_VIEWS = (
    ("Visão geral", "tornado", "Quais defeitos mais pesam",
     "Um defeito por vez. Barra para a esquerda = piora. O de cima é onde vale mais a pena caprichar."),
    ("Visão geral", "sobol", "Peso de cada defeito no lote (Sobol)",
     "Com todos os defeitos variando juntos, quanto da variação de cada métrica vem de cada defeito (escuro: "
     "sozinho; claro: com interações). Q² abaixo de 0,5 = pouco confiável: aumente as amostras do lote."),
    ("Visão geral", "map", "Mapa das imperfeições",
     "Cada ponto é um caso de defeito. A cruz é o perfil sem defeito; mais para baixo e para a esquerda, pior. "
     "O tamanho do ponto é a intensidade."),
    ("No voo", "envelope", "Envoltória das polares",
     "Linha clara: perfil nominal. Faixas: como as polares variam entre as amostras do lote (escura = ±1σ, "
     "clara = mínimo a máximo)."),
    ("No voo", "stall", "Estol e perda de CL",
     "Esquerda: CL × α do ideal e do nível mais forte de cada defeito. Direita: quanto cada defeito antecipa o "
     "estol e tira de CLmax; a faixa é a tolerância."),
    ("No voo", "reynolds", "Outros Reynolds",
     "O maior nível de cada defeito recalculado em cada Reynolds. Inofensivo em cruzeiro pode pesar na decolagem."),
    ("Onde piora", "chordwise", "Zonas críticas ao longo da corda",
     "Um calombo pequeno em cada posição marcada. A cor diz quanto CL (em cima) e CD (embaixo) mudam em cada α."),
    ("Onde piora", "response", "Resposta à intensidade",
     "Como cada métrica piora conforme o defeito aumenta. A linha pontilhada é a perda admitida; onde a curva a "
     "cruza é a tolerância de fabricação."),
    ("Onde piora", "normal", "Erro na superfície",
     "Em cima, o desvio da superfície ampliado; embaixo, o desvio ao longo da corda. Escolha o caso no seletor."),
    ("Aprovação", "yield", "Aprovação do lote",
     "Perfis fabricados com todos os defeitos sorteados juntos. Ajuste os requisitos e clique em Recalcular."),
    ("Aprovação", "montecarlo", "Variação entre asas",
     "Quanto a ondulação varia de uma asa para outra no mesmo nível. A última figura mostra se as realizações "
     "já bastam."),
)


def _parse_list(text: str, fallback: List[float]) -> List[float]:
    values: List[float] = []
    for token in (text or "").replace(";", " ").replace(", ", " ").split():
        token = token.strip().strip(",").replace(",", ".")
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values or list(fallback)


def _fmt_list(values) -> str:
    return ", ".join(f"{v:g}" for v in values)


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if not math.isfinite(v) else f"{v:.{digits}f}"


class SensitivityPage(BasePage):
    attr = "sensitivity_tab"
    title = "Sensibilidade construtiva"
    pills = ("rugosidade · ondulação · bordos", "Monte Carlo · Sobol")
    run_text = "Rodar sensibilidade"
    input_subfolder = "profiles_sensitivity"

    def __init__(self, app: Any) -> None:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication

        from gui_qt.sensitivity_preview import PreviewData

        self._figures: Dict[tuple, Any] = {}
        self._preview = PreviewData()
        self._folder_airfoils: Dict[str, Any] = {}
        self._folder_key = None
        super().__init__(app)
        # Prévia das imperfeições: refeita (com pausa curta) a cada mudança no
        # formulário; o campo em que o usuário está escolhe a imperfeição.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._update_preview)
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(1600)
        self._highlight_timer.timeout.connect(self._clear_highlight)
        self._watch_form()
        QApplication.instance().focusChanged.connect(self._focus_changed)
        self.folder.textChanged.connect(lambda *_: self._folder_changed())
        self.filter.editingFinished.connect(self._folder_changed)
        self._folder_changed()

    # ------------------------------------------------------------------ #
    def build_form(self, form: QVBoxLayout) -> None:
        # Origem
        src = Card("Vindo das etapas anteriores")
        row = QHBoxLayout()
        b1 = QPushButton("Usar os otimizados")
        b1.setToolTip("Copia os .dat otimizados para a pasta da sensibilidade e filtra por eles.")
        b1.clicked.connect(self.use_optimized)
        b2 = QPushButton("Usar os vencedores da seleção")
        b2.clicked.connect(self.use_selection_winners)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        src.add_layout(row)
        self.src_note = hint("Compare o perfil de partida com o otimizado: o otimizado costuma ganhar desempenho "
                             "e às vezes perder robustez.")
        src.add(self.src_note)
        form.addWidget(src)

        # Rugosidade
        c = Card("Rugosidade de superfície")
        self.roughness_on = QCheckBox("Simular rugosidade")
        c.add(self.roughness_on)
        g = Grid(2)
        self.k_min = g.add("k mín. [c]", NumField(0.0001, width=80))
        self.k_max = g.add("k máx. [c]", NumField(0.0015, width=80))
        self.k_levels = g.add("Níveis", NumField(3, "int", 80))
        self.rek_crit = g.add("Re_k crítico", NumField(600, width=80),
                              "Transição quando u_k·k/ν passa deste valor (rugosidade distribuída: ~600).")
        self.rough_model = g.add("Modelo", Choice({"critical": "crítico (Re_k)", "empirical": "empírico"}))
        self.alpha_bands = g.add("Faixas de α", NumField(3, "int", 80),
                                 "A transição é recalculada com a camada limite de cada faixa (1 = uma só).")
        c.add_layout(g)
        self.force_transition = QCheckBox("Antecipar a transição laminar-turbulenta (efeito dominante)")
        c.add(self.force_transition)
        c.add(hint("Ruído geométrico na superfície e deslocamento da transição. No modelo crítico a transição sai da "
                   "camada limite do XFOIL, onde Re_k passa do crítico; em baixo Reynolds é o que mais pesa no arrasto."))
        form.addWidget(c)

        # Abaulamento
        c = Card("Abaulamento entre nervuras")
        self.waviness_on = QCheckBox("Simular abaulamento")
        c.add(self.waviness_on)
        g = Grid(2)
        self.le_sheeting = g.add("Chapeamento BA até [c]", NumField(0.15, width=80))
        self.te_sheeting = g.add("Chapeamento BF desde [c]", NumField(0.85, width=80))
        self.upper_factor = g.add("Fator extradorso", NumField(1.0, width=80),
                                  "1 = estufa para fora · negativo = afunda para dentro · 0 = liso")
        self.lower_factor = g.add("Fator intradorso", NumField(1.0, width=80),
                                  "1 = estufa para fora · negativo = afunda para dentro · 0 = liso")
        c.add_layout(g)
        g = Grid(1)
        self.waviness_amplitudes = g.add("Amplitudes [c]", TextField("0.005, 0.010, 0.020"))
        c.add_layout(g)
        c.add(rule())
        g = Grid(2)
        self.chord_mm = g.add("Corda local [mm]", NumField(0.0, width=80))
        self.rib_spacing_mm = g.add("Espaço nervuras [mm]", NumField(0.0, width=80))
        self.bay_cv = g.add("Variação entre vãos", NumField(0.35, width=80), "0 = vãos idênticos; 0,35 = ±35 %")
        c.add_layout(g)
        self.bay_info = hint("")
        c.add(self.bay_info)
        for f in (self.chord_mm, self.rib_spacing_mm, self.le_sheeting, self.te_sheeting):
            f.textChanged.connect(self._update_bay_info)
        c.add(hint("Só a região entre os chapeamentos abaula, indo suavemente a zero nas bordas. Com corda e espaço "
                   "de nervuras preenchidos, o número de bolhas sai da geometria real (uma por vão)."))
        form.addWidget(c)

        # Bordos
        c = Card("Bordo de fuga e bordo de ataque")
        self.gap_on = QCheckBox("Fechamento imperfeito do bordo de fuga")
        c.add(self.gap_on)
        g = Grid(2)
        self.gap_values = g.add("Aberturas [c]", TextField("0.0006, 0.0015"))
        self.gap_ramp = g.add("Rampa [c]", NumField(0.10, width=80))
        c.add_layout(g)
        c.add(hint("Altera a condição de Kutta: engrossa a esteira e desloca o CM."))
        c.add(rule())
        self.le_on = QCheckBox("Protuberância ou amassado no bordo de ataque")
        c.add(self.le_on)
        g = Grid(2)
        self.le_position = g.add("Posição [c]", NumField(0.02, width=80))
        self.le_width = g.add("Largura [c]", NumField(0.02, width=80))
        self.le_surface = g.add("Superfície", Choice(SURFACES))
        self.le_sign = g.add("Tipo", Choice({"1": "protuberância", "-1": "amassado"}))
        c.add_layout(g)
        g = Grid(1)
        self.le_amplitudes = g.add("Amplitudes [c]", TextField("0.002, 0.005"))
        c.add_layout(g)
        form.addWidget(c)

        # Forma
        c = Card("Espessura, arqueamento e degrau/junta")
        g = Grid(1)
        self.thickness_on = QCheckBox("Espessura máx. fora do nominal [c]")
        self.thickness_deltas = TextField("-0.004, 0.004")
        self.camber_on = QCheckBox("Arqueamento máx. fora do nominal [c]")
        self.camber_deltas = TextField("-0.004, 0.004")
        self.step_on = QCheckBox("Degrau/junta: alturas [c]")
        self.step_heights = TextField("-0.0008, 0.0008")
        for box, field in ((self.thickness_on, self.thickness_deltas), (self.camber_on, self.camber_deltas),
                           (self.step_on, self.step_heights)):
            r = QHBoxLayout()
            r.addWidget(box)
            r.addWidget(field, 1)
            c.add_layout(r)
        g = Grid(2)
        self.step_position = g.add("Início do degrau [c]", NumField(0.15, width=80))
        self.step_length = g.add("Largura da faixa [c]", NumField(0.05, width=80))
        self.step_ramp = g.add("Rampa [c]", NumField(0.01, width=80))
        self.step_surface = g.add("Superfície", Choice(SURFACES))
        c.add_layout(g)
        c.add(hint("Com sinal: negativo = mais fino, menos arqueado ou degrau para dentro."))
        form.addWidget(c)

        # Corda
        c = Card("Mapa ao longo da corda")
        self.cw_on = QCheckBox("Passear um calombo de Hicks-Henne pela corda")
        c.add(self.cw_on)
        g = Grid(2)
        self.cw_n = g.add("Posições", NumField(12, "int", 80))
        self.cw_amp = g.add("Altura [c]", NumField(0.002, width=80))
        c.add_layout(g)
        c.add(hint("Mostra onde a superfície mais pesa em CL e CD, em cada α. Uma polar a mais por posição."))
        form.addWidget(c)

        # Monte Carlo
        c = Card("Realizações (Monte Carlo) e lote")
        self.mc_on = QCheckBox("Várias realizações por caso de defeito")
        c.add(self.mc_on)
        g = Grid(2)
        self.mc_n = g.add("Realizações", NumField(10, "int", 80))
        self.mc_lot = g.add("Amostras do lote", NumField(30, "int", 80),
                            "Perfis fabricados com todos os defeitos sorteados juntos: envoltória e aprovação. "
                            "0 desliga.")
        self.mc_sampling = g.add("Amostragem", Choice({"lhs": "hipercubo latino", "random": "sorteio puro"}))
        self.yield_loss = g.add("Piora admitida [%]", NumField(5.0, width=80),
                                "Requisito padrão da aprovação: CLmax e (CL/CD)max até X % abaixo do nominal, "
                                "CDmin até X % acima.")
        c.add_layout(g)
        self.mc_independent = QCheckBox("Extradorso e intradorso sorteados separadamente")
        c.add(self.mc_independent)
        self.cost = hint("")
        c.add(self.cost)
        for w in (self.mc_n, self.mc_lot, self.cw_n):
            w.textChanged.connect(self._update_cost)
        for w in (self.mc_on, self.cw_on):
            w.toggled.connect(self._update_cost)
        form.addWidget(c)

        # Confiabilidade
        c = Card("Confiabilidade e efeito no voo", collapsible=True, open=False)
        self.payload_on = QCheckBox("Carga útil (Missão › Carga útil) de cada caso e do lote")
        self.noise_on = QCheckBox("Medir o ruído numérico do XFOIL (3 polares a mais)")
        self.retry_on = QCheckBox("Refazer casos sem convergir (passo menor, mais iterações)")
        for w in (self.payload_on, self.noise_on, self.retry_on):
            c.add(w)
        g = Grid(1)
        self.extra_re = g.add("Reynolds extras", TextField(""), "Ex.: 200000, 350000 (decolagem, subida…)")
        self.bootstrap = g.add("Bootstrap (IC 95 %)", NumField(300, "int", 80), "Reamostragens; 0 desliga.")
        c.add_layout(g)
        form.addWidget(c)

        # Índice
        c = Card("Índice de sensibilidade")
        self.include_combined = QCheckBox("Incluir o caso com todos os defeitos combinados")
        self.worst_case = QCheckBox("Agregar pelo pior caso (em vez da média)")
        c.add(self.include_combined)
        c.add(self.worst_case)
        c.add(hint("Pesos das métricas no índice:"))
        g = Grid(3)
        self.weights: Dict[str, NumField] = {}
        for m in INDEX_METRICS:
            self.weights[m] = g.add(m, NumField(0.0, width=60))
        c.add_layout(g)
        self.save_geometries = QCheckBox("Salvar as geometrias deformadas em .dat")
        c.add(self.save_geometries)
        form.addWidget(c)

    # ------------------------------------------------------------------ #
    def build_results(self, results: QVBoxLayout) -> None:
        self.deck = ChartDeck("Gráficos da sensibilidade")
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 0, 4)
        cl.addWidget(QLabel("Perfil"))
        self.profile_box = ComboBox()
        self.profile_box.setMinimumWidth(110)
        self.profile_box.currentIndexChanged.connect(self._profile_switched)
        cl.addWidget(self.profile_box)
        self.deck.corner(corner)

        from gui_qt.sensitivity_preview import LABELS, plot_defects

        self.show_defect = ComboBox()
        for key in ("all", "roughness", "waviness", "leading_edge", "trailing_gap", "thickness", "camber", "step",
                    "chordwise", "combined"):
            self.show_defect.addItem(LABELS[key], key)
        self.show_defect.currentIndexChanged.connect(self._show_defect_changed)
        show_ctl = QWidget()
        sl = QHBoxLayout(show_ctl)
        sl.setContentsMargins(8, 0, 0, 0)
        sl.addWidget(QLabel("Mostrar"))
        sl.addWidget(self.show_defect)
        self.deck.add_view("Perfil", "Imperfeições no perfil", lambda fig: plot_defects(fig, self._preview),
                           "Em Todas, ligar ou desligar uma imperfeição põe ou tira do desenho (a recém-ligada pisca "
                           "em destaque). Clicar num campo de valor mostra só aquela, com todos os níveis, ampliada. "
                           "Muda na hora com os valores; depois de rodar, traz o efeito do nível mais forte.", show_ctl)
        self.deck.add_view("Comparar", "Ranking de robustez", self._paint_ranking,
                           "Índice de sensibilidade de cada perfil (menor = mais robusto), com ±1σ das realizações "
                           "de Monte Carlo quando ligadas.")
        self.deck.add_view("Comparar", "Desempenho × robustez", self._paint_tradeoff,
                           "Desempenho do perfil ideal contra o índice: o canto superior esquerdo é bom e robusto.")
        self.deck.add_view("Comparar", "Quem pesa em cada perfil", self._paint_families,
                           "Índice parcial por família de defeito em cada perfil.")
        # controles dos gráficos com escolha
        self.normal_case = ComboBox()
        self.normal_case.setMinimumWidth(220)
        self.normal_case.currentIndexChanged.connect(lambda *_: self.deck.refresh())
        self.normal_scale = QSpinBox()
        self.normal_scale.setRange(0, 500)
        self.normal_scale.setSingleStep(5)
        self.normal_scale.setSpecialValueText("auto")
        self.normal_scale.valueChanged.connect(lambda *_: self.deck.refresh())
        normal_ctl = QWidget()
        nl = QHBoxLayout(normal_ctl)
        nl.setContentsMargins(8, 0, 0, 0)
        nl.addWidget(QLabel("Caso"))
        nl.addWidget(self.normal_case)
        nl.addWidget(QLabel("Ampliação"))
        nl.addWidget(self.normal_scale)
        from plots.sensitivity_plots import YIELD_METRICS

        from PySide6.QtWidgets import QGridLayout

        yield_ctl = QWidget()
        yl = QGridLayout(yield_ctl)
        yl.setContentsMargins(0, 0, 0, 0)
        yl.setHorizontalSpacing(8)
        yl.setVerticalSpacing(4)
        self.req_fields: Dict[str, NumField] = {}
        for i, (key, name, sense) in enumerate(YIELD_METRICS):
            r, c = divmod(i, 2)
            yl.addWidget(QLabel(f"{name} {'≥' if sense == '>=' else '≤'}"), r, 2 * c)
            f = NumField("", width=70)
            self.req_fields[key] = f
            yl.addWidget(f, r, 2 * c + 1)
        recalc = QPushButton("Recalcular")
        recalc.clicked.connect(self._recalc_yield)
        yl.addWidget(recalc, 0, 4, 2, 1)
        for group, key, title, note in PROFILE_VIEWS:
            ctl = normal_ctl if key == "normal" else yield_ctl if key == "yield" else None
            self.deck.add_view(group, title, self._profile_painter(key), note, ctl)
        self.deck.available = True
        results.addWidget(self.deck, 7)

        card = Card("Ranking de robustez (menor índice = mais robusto)")
        self.table = table(["#", "Perfil", "Índice", "± desvio", "Robustez", "Falhas"])
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(120)
        self.table.itemSelectionChanged.connect(self._row_selected)
        card.add(self.table)
        results.addWidget(card, 2)

    def build_extra_tabs(self, tabs: QTabWidget) -> None:
        self.tolerances = QTextBrowser()
        self.tolerances.setOpenExternalLinks(False)
        tabs.addTab(self.tolerances, "Tolerâncias")

    def set_palette(self, palette) -> None:
        super().set_palette(palette)
        if hasattr(self, "_preview"):
            self._preview.palette = palette
        self.deck.set_palette(palette)
        self._fill_tolerances()

    def palette_or_none(self):
        return getattr(self.app, "palette", None)

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def load_from_config(self, config: AppConfig) -> None:
        super().load_from_config(config)
        k = config.construction
        r, w, le, tg = k.roughness, k.waviness, k.leading_edge, k.trailing_gap
        self.roughness_on.setChecked(r.enabled)
        self.k_min.set(r.k_min)
        self.k_max.set(r.k_max)
        self.k_levels.set(r.n_levels)
        self.force_transition.setChecked(r.force_transition)
        self.rough_model.set("critical" if r.transition_model == "critical" else "empirical")
        self.rek_crit.set(r.critical_reynolds)
        self.alpha_bands.set(getattr(r, "alpha_bands", 3))
        self.waviness_on.setChecked(w.enabled)
        self.le_sheeting.set(w.le_sheeting_end)
        self.te_sheeting.set(w.te_sheeting_start)
        self.waviness_amplitudes.set(_fmt_list(w.amplitudes))
        self.upper_factor.set(w.upper_surface_factor)
        self.lower_factor.set(w.lower_surface_factor)
        self.chord_mm.set(w.chord_mm)
        self.rib_spacing_mm.set(w.rib_spacing_mm)
        self.bay_cv.set(w.bay_amplitude_cv)
        self.mc_independent.setChecked(w.independent_surfaces)
        self.le_on.setChecked(le.enabled)
        self.le_position.set(le.position)
        self.le_width.set(le.width)
        self.le_amplitudes.set(_fmt_list(le.amplitudes))
        self.le_surface.set(le.surface)
        self.le_sign.set("1" if le.sign >= 0 else "-1")
        self.gap_on.setChecked(tg.enabled)
        self.gap_values.set(_fmt_list(tg.gaps))
        self.gap_ramp.set(tg.ramp_length)
        self.thickness_on.setChecked(k.thickness.enabled)
        self.thickness_deltas.set(_fmt_list(k.thickness.deltas))
        self.camber_on.setChecked(k.camber.enabled)
        self.camber_deltas.set(_fmt_list(k.camber.deltas))
        st = k.step
        self.step_on.setChecked(st.enabled)
        self.step_heights.set(_fmt_list(st.heights))
        self.step_position.set(st.position)
        self.step_length.set(st.length)
        self.step_ramp.set(st.ramp)
        self.step_surface.set(st.surface)
        self.cw_on.setChecked(k.chordwise.enabled)
        self.cw_n.set(k.chordwise.n_positions)
        self.cw_amp.set(k.chordwise.amplitude)
        mc = k.monte_carlo
        self.mc_on.setChecked(mc.enabled)
        self.mc_n.set(mc.n_realizations)
        self.mc_lot.set(mc.lot_samples)
        self.mc_sampling.set("lhs" if mc.sampling == "lhs" else "random")
        self.yield_loss.set(k.yield_loss_percent)
        self.payload_on.setChecked(k.payload_metric)
        self.noise_on.setChecked(k.noise_check)
        self.retry_on.setChecked(getattr(k, "retry_failed", True))
        self.bootstrap.set(getattr(k, "bootstrap", 300))
        self.extra_re.set(_fmt_list(k.extra_reynolds))
        self.include_combined.setChecked(k.include_combined)
        self.worst_case.setChecked(k.aggregate_worst_case)
        for m, f in self.weights.items():
            f.set(k.sensitivity_weights.get(m, 0.0))
        self._update_bay_info()
        self._update_cost()

    def apply_to_config(self, config: AppConfig) -> None:
        k = config.construction
        r, w, le, tg = k.roughness, k.waviness, k.leading_edge, k.trailing_gap
        r.enabled = self.roughness_on.isChecked()
        r.k_min = self.k_min.get(r.k_min)
        r.k_max = self.k_max.get(r.k_max)
        r.n_levels = self.k_levels.get(r.n_levels)
        r.force_transition = self.force_transition.isChecked()
        r.transition_model = self.rough_model.get()
        r.critical_reynolds = self.rek_crit.get(r.critical_reynolds)
        r.alpha_bands = max(1, self.alpha_bands.get(3))
        w.enabled = self.waviness_on.isChecked()
        w.le_sheeting_end = self.le_sheeting.get(w.le_sheeting_end)
        w.te_sheeting_start = self.te_sheeting.get(w.te_sheeting_start)
        w.amplitudes = _parse_list(self.waviness_amplitudes.get(), w.amplitudes)
        w.upper_surface_factor = self.upper_factor.get(w.upper_surface_factor)
        w.lower_surface_factor = self.lower_factor.get(w.lower_surface_factor)
        w.chord_mm = self.chord_mm.get(0.0) or 0.0
        w.rib_spacing_mm = self.rib_spacing_mm.get(0.0) or 0.0
        w.bay_amplitude_cv = self.bay_cv.get(w.bay_amplitude_cv)
        w.independent_surfaces = self.mc_independent.isChecked()
        le.enabled = self.le_on.isChecked()
        le.position = self.le_position.get(le.position)
        le.width = self.le_width.get(le.width)
        le.amplitudes = _parse_list(self.le_amplitudes.get(), le.amplitudes)
        le.surface = self.le_surface.get()
        le.sign = float(self.le_sign.get())
        tg.enabled = self.gap_on.isChecked()
        tg.gaps = _parse_list(self.gap_values.get(), tg.gaps)
        tg.ramp_length = self.gap_ramp.get(tg.ramp_length)
        k.thickness.enabled = self.thickness_on.isChecked()
        k.thickness.deltas = _parse_list(self.thickness_deltas.get(), k.thickness.deltas)
        k.camber.enabled = self.camber_on.isChecked()
        k.camber.deltas = _parse_list(self.camber_deltas.get(), k.camber.deltas)
        st = k.step
        st.enabled = self.step_on.isChecked()
        st.heights = _parse_list(self.step_heights.get(), st.heights)
        st.position = self.step_position.get(st.position)
        st.length = self.step_length.get(st.length)
        st.ramp = self.step_ramp.get(st.ramp)
        st.surface = self.step_surface.get()
        k.chordwise.enabled = self.cw_on.isChecked()
        k.chordwise.n_positions = max(1, self.cw_n.get(k.chordwise.n_positions))
        k.chordwise.amplitude = self.cw_amp.get(k.chordwise.amplitude)
        mc = k.monte_carlo
        mc.enabled = self.mc_on.isChecked()
        mc.n_realizations = max(1, self.mc_n.get(mc.n_realizations))
        mc.lot_samples = max(0, self.mc_lot.get(mc.lot_samples))
        mc.sampling = self.mc_sampling.get()
        k.yield_loss_percent = self.yield_loss.get(k.yield_loss_percent)
        k.payload_metric = self.payload_on.isChecked()
        k.noise_check = self.noise_on.isChecked()
        k.retry_failed = self.retry_on.isChecked()
        k.bootstrap = max(0, self.bootstrap.get(300))
        k.extra_reynolds = [x for x in _parse_list(self.extra_re.get(), []) if x > 0]
        k.include_combined = self.include_combined.isChecked()
        k.aggregate_worst_case = self.worst_case.isChecked()
        weights = {m: f.get(0.0) for m, f in self.weights.items() if (f.get(0.0) or 0) > 0}
        if not weights:
            raise ValueError("Defina ao menos um peso positivo para o índice de sensibilidade.")
        k.sensitivity_weights = weights

    def execute(self, context):
        from pipelines.sensitivity import run_sensitivity

        return run_sensitivity(context, input_folder=self.folder.text() or None,
                               profile_filter=self.profile_filter(),
                               save_defect_geometries=self.save_geometries.isChecked(),
                               generate_plots=self.generate_plots.isChecked(),
                               generate_report=self.generate_report.isChecked())

    # ------------------------------------------------------------------ #
    # Resultado
    # ------------------------------------------------------------------ #
    def on_success(self, result) -> None:
        self._figures.clear()
        rows = []
        for r in result.robust_ranking:
            rows.append([r.get("rank"), r.get("profile"), _fmt(r.get("sensitivity_index")),
                         _fmt(r.get("sensitivity_std")), _fmt(r.get("robustness")), r.get("n_failed", 0)])
        for name, reason in getattr(result, "failures", []) or []:
            rows.append(["—", name, "—", "—", "—", reason])
        fill_table(self.table, rows)
        names = [str(r.get("profile")) for r in result.robust_ranking]
        names += [p.profile for p in result.results if p.profile not in names]
        self.profile_box.blockSignals(True)
        self.profile_box.clear()
        for n in names:
            self.profile_box.addItem(n, n)
        self.profile_box.blockSignals(False)
        self._profile_loaded()
        self._update_preview()

    def clear_result(self) -> None:
        super().clear_result()
        self._figures.clear()
        self.table.setRowCount(0)
        self.tolerances.clear()
        self._folder_changed()

    def _profile(self):
        result = self.last_result
        name = self.profile_box.currentData()
        for p in getattr(result, "results", None) or []:
            if p.profile == name:
                return p
        return (getattr(result, "results", None) or [None])[0]

    def _row_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if rows and self.table.item(rows[0], 1):
            i = self.profile_box.findData(self.table.item(rows[0], 1).text())
            if i >= 0:
                self.profile_box.setCurrentIndex(i)

    def _profile_loaded(self) -> None:
        """Preenche os controles que dependem do perfil (casos, requisitos) e as tolerâncias."""
        from plots.sensitivity_plots import lot_requirements, normal_error_cases

        p = self._profile()
        self.normal_case.blockSignals(True)
        self.normal_case.clear()
        if p is not None:
            for case in normal_error_cases(p):
                self.normal_case.addItem(case, case)
        self.normal_case.blockSignals(False)
        cfg = self.app.app_config.construction
        if p is not None:
            req = lot_requirements(p, float(cfg.yield_loss_percent or 5.0), getattr(cfg, "requirements", None))
            for key, f in self.req_fields.items():
                v = req.get(key, float("nan"))
                f.setText("" if v != v else f"{v:.4g}")
        self._fill_tolerances()

    # ------------------------------------------------------------------ #
    # Gráficos do lote (desenhados no tema)
    # ------------------------------------------------------------------ #
    def _colors(self):
        p = self.palette_or_none()
        series = tuple(getattr(p, "series", ()) or ("#1F6FB5", "#F0A030", "#7ED3A6", "#E36FA8"))
        return p, series

    def _paint_ranking(self, fig):
        result = self.last_result
        if result is None or not result.robust_ranking:
            _empty(fig, "Rode a análise para ver o ranking de robustez.", _Ink(self.palette_or_none()))
            return None
        p, series = self._colors()
        rows = result.robust_ranking
        ax = fig.add_subplot(111)
        names = [str(r["profile"]) for r in rows]
        idx = np.array([float(r.get("sensitivity_index", np.nan)) for r in rows])
        std = np.array([float(r.get("sensitivity_std", 0.0) or 0.0) for r in rows])
        y = np.arange(len(rows))
        cur = self.profile_box.currentData()
        ax.barh(y, idx, xerr=std if np.any(std > 0) else None, height=0.6 if len(rows) > 3 else 0.35,
                color=[getattr(p, "accent", series[1]) if n == cur else series[1] for n in names],
                error_kw=dict(ecolor=getattr(p, "text", "#222"), capsize=3, lw=1))
        for k, v in enumerate(idx):
            ax.text(v + std[k], k, f"  {v:.4f}" + (f" ± {std[k]:.4f}" if std[k] > 0 else ""), va="center", fontsize=8,
                    color=getattr(p, "text", "#222"))
        ax.set_yticks(y, names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, float(np.nanmax(idx + std)) * 1.35 if np.isfinite(np.nanmax(idx + std)) else 1)
        ax.set_xlabel("índice de sensibilidade S (menor = mais robusto)")
        ax.grid(axis="y", visible=False)
        return None

    def _paint_tradeoff(self, fig):
        result = self.last_result
        if result is None or not result.results:
            _empty(fig, "Rode a análise para ver desempenho × robustez.", _Ink(self.palette_or_none()))
            return None
        p, series = self._colors()
        ax = fig.add_subplot(111)
        metric = "CL_CDref" if any("CL_CDref" in r.baseline_metrics for r in result.results) else "CLmax"
        xs = [float(r.sensitivity_index) for r in result.results]
        ys = [float(r.baseline_metrics.get(metric, np.nan)) for r in result.results]
        ax.scatter(xs, ys, s=60, color=series[1], zorder=3)
        for r, x, yv in zip(result.results, xs, ys):
            ax.annotate(r.profile, (x, yv), xytext=(6, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel("índice de sensibilidade (← mais robusto)")
        ax.set_ylabel(f"{metric} do perfil ideal (↑ melhor)")
        return None

    def _paint_families(self, fig):
        result = self.last_result
        if result is None or not result.results:
            _empty(fig, "Rode a análise para ver o peso de cada família.", _Ink(self.palette_or_none()))
            return None
        p, series = self._colors()
        fams = sorted({f for r in result.results for f in (r.by_family or {})})
        if not fams:
            _empty(fig, "Sem índices por família.", _Ink(p))
            return None
        ax = fig.add_subplot(111)
        names = [r.profile for r in result.results]
        x = np.arange(len(fams))
        wdt = 0.8 / len(names)
        for k, r in enumerate(result.results):
            vals = [float((r.by_family or {}).get(f, np.nan)) for f in fams]
            ax.bar(x + (k - (len(names) - 1) / 2) * wdt, vals, wdt * 0.92, color=series[(k + 1) % len(series)],
                   label=r.profile)
        ax.set_xticks(x, [_family_name(f) for f in fams], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("índice parcial (menor = mais robusto)")
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
        return None

    # ------------------------------------------------------------------ #
    # Gráficos por perfil (os do relatório, no tema)
    # ------------------------------------------------------------------ #
    def _profile_painter(self, key: str):
        def paint(fig):
            p = self._profile()
            pal = self.palette_or_none()
            if p is None:
                _empty(fig, "Rode a análise para ver este gráfico.", _Ink(pal))
                return None
            reason = self._unavailable(p, key)
            if reason:
                _empty(fig, reason, _Ink(pal))
                return None
            extra: tuple = ()
            if key == "normal":
                extra = (self.normal_case.currentData(), self.normal_scale.value())
            elif key == "yield":
                extra = tuple(sorted(self._requirements().items()))
            cache_key = (p.profile, key, getattr(pal, "name", ""), extra)
            fig_out = self._figures.get(cache_key)
            if fig_out is None:
                fig_out = self._build_figure(p, key)
                from gui_qt.figure_theme import themify

                themify(fig_out, pal)
                self._figures[cache_key] = fig_out
            return fig_out
        return paint

    def _unavailable(self, p, key: str) -> str:
        from plots import sensitivity_plots as sp

        if key == "chordwise" and not p.chordwise:
            return "Ligue o Mapa ao longo da corda e rode de novo."
        if key == "yield" and not p.lot:
            return "Ponha amostras do lote em Monte Carlo e lote, ligue as realizações e rode de novo."
        if key == "montecarlo" and not sp.monte_carlo_groups(p):
            return "Ligue as realizações de Monte Carlo e rode de novo."
        if key == "sobol" and len([o for o in p.lot if o.ok]) < 8:
            return "O Sobol precisa de 8 amostras do lote ou mais."
        if key == "reynolds" and not getattr(p, "by_reynolds", None):
            return "Ponha Reynolds extras em Confiabilidade e efeito no voo e rode de novo."
        if key == "normal" and self.normal_case.count() == 0:
            return "Sem casos para mostrar."
        return ""

    def _requirements(self) -> Dict[str, float]:
        out = {}
        for key, f in self.req_fields.items():
            v = f.get(None)
            if v is not None:
                out[key] = float(v)
        return out

    def _build_figure(self, p, key: str):
        import matplotlib
        import matplotlib.pyplot as plt

        from plots import sensitivity_plots as sp

        cfg = self.app.app_config.construction
        loss = float(getattr(cfg, "tolerance_loss_percent", 5.0) or 5.0)
        stall = float(getattr(cfg, "tolerance_stall_deg", 1.0) or 1.0)
        clmax = float(getattr(cfg, "tolerance_clmax", 0.05) or 0.05)
        builders = {
            "schematic": lambda: sp.build_defect_schematic(p),
            "tornado": lambda: sp.build_tornado(p),
            "map": lambda: sp.build_sensitivity_map(p),
            "envelope": lambda: sp.build_polar_envelope(p),
            "stall": lambda: sp.build_stall_figure(p, stall, clmax),
            "chordwise": lambda: sp.build_chordwise_map(p),
            "response": lambda: sp.build_dose_response(p, allowed_loss=loss),
            "montecarlo": lambda: sp.build_monte_carlo_figure(p),
            "sobol": lambda: sp.build_sobol_figure(p),
            "reynolds": lambda: sp.build_reynolds_figure(p),
            "normal": lambda: sp.build_normal_error(p, self.normal_case.currentData(),
                                                    float(self.normal_scale.value()) or None,
                                                    float(getattr(cfg.waviness, "chord_mm", 0.0) or 0.0)),
            "yield": lambda: sp.build_yield_figure(p, self._requirements()),
        }
        # Os módulos de gráficos mexem no estilo global (apply_style): isola.
        with matplotlib.rc_context():
            fig = builders[key]()
        plt.close(fig)  # tira do pyplot; a figura continua viva na interface
        return fig

    def _recalc_yield(self) -> None:
        self.deck.refresh()

    # ------------------------------------------------------------------ #
    # Tolerâncias (tabelas)
    # ------------------------------------------------------------------ #
    def _fill_tolerances(self) -> None:
        p = self._profile()
        pal = self.palette_or_none()
        if p is None or pal is None:
            self.tolerances.setHtml("")
            return
        from construction.simulator import stall_table, tolerance_limits
        from plots.sensitivity_plots import RESPONSE_METRICS

        cfg = self.app.app_config.construction
        loss = float(getattr(cfg, "tolerance_loss_percent", 5.0) or 5.0)
        stall = float(getattr(cfg, "tolerance_stall_deg", 1.0) or 1.0)
        clmax = float(getattr(cfg, "tolerance_clmax", 0.05) or 0.05)
        parts = [f"<style>body{{color:{pal.text}; font-size:9pt}} h3{{margin:10px 0 2px 0}} "
                 f"p{{color:{pal.muted}; margin:0 0 4px 0}} table{{border-collapse:collapse}} "
                 f"th{{background:{pal.header_row}; padding:3px 8px; text-align:left}} "
                 f"td{{padding:3px 8px; border-bottom:1px solid {pal.card_border}}}</style>",
                 f"<h3>{p.profile}: perda de até {loss:g} % em cada métrica</h3>",
                 "<p>Maior intensidade do defeito, em % da corda. \"&gt; x\": nem o nível mais forte chegou a essa "
                 "perda. Com sinal: \"−a / +b\" para baixo e para cima do nominal.</p>",
                 _html_table(tolerance_limits(p, RESPONSE_METRICS, loss))]
        ta = tolerance_limits(p, ["alpha_stall"], stall, absolute=True)
        tc = {r["defeito"]: r for r in tolerance_limits(p, ["CLmax"], clmax, absolute=True)}
        parts += [f"<h3>Estol antecipado até {stall:g}° e perda de CLmax até {clmax:g}</h3>",
                  _html_table([{"defeito": r["defeito"], f"estol ≤ {stall:g}° [%c]": r["alpha_stall [%c]"],
                                f"CLmax ≤ {clmax:g} [%c]": tc.get(r["defeito"], {}).get("CLmax [%c]", "—")}
                               for r in ta])]
        keep = ("defeito", "intensidade [%c]", "Δα estol [°]", "ΔCLmax", "ΔCLmax [%]")
        parts += ["<h3>Efeito de cada caso no estol</h3>",
                  "<p>Δα estol &lt; 0: o estol chega antes. ΔCLmax &lt; 0: perde CL máximo.</p>",
                  _html_table([{k: r[k] for k in keep} for r in stall_table(p)])]
        noise = getattr(p, "noise_percent", {}) or {}
        if noise:
            parts += ["<h3>Ruído numérico do XFOIL</h3>",
                      "<p>Efeitos menores que isso não se distinguem do ruído.</p>",
                      _html_table([{"métrica": k, "ruído [%]": round(v, 3)} for k, v in sorted(noise.items())])]
        self.tolerances.setHtml("".join(parts))

    # ------------------------------------------------------------------ #
    # Origem dos perfis
    # ------------------------------------------------------------------ #
    def use_selection_winners(self) -> None:
        sel = getattr(self.app, "pages", {}).get("selection_tab")
        winners = list(getattr(getattr(sel, "last_result", None), "winners", None) or [])
        if not winners:
            QMessageBox.information(self, "Sensibilidade", "Rode a seleção de perfis primeiro.")
            return
        self.folder.setText(sel.folder.text())
        self.filter.setText(", ".join(winners))
        self.src_note.setText(f"Preparado para os vencedores da seleção: {', '.join(winners)}.")

    def use_optimized(self) -> None:
        page = getattr(self.app, "pages", {}).get("optimization_tab")
        result = getattr(page, "last_result", None)
        items = [r for r in (getattr(result, "results", None) or []) if getattr(r, "succeeded", True)]
        if not items:
            QMessageBox.information(self, "Sensibilidade", "Rode a otimização primeiro.")
            return
        files = page._optimized_files([r.profile for r in items])
        if not files:
            QMessageBox.information(self, "Sensibilidade", "Não achei os .dat otimizados na pasta de saída.")
            return
        dest = Path(self.app.app_config.runtime.inputs_dir).resolve() / self.input_subfolder
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.resolve() != (dest / f.name).resolve():
                shutil.copy2(f, dest / f.name)
        # Partida e otimizado juntos: dá para comparar a robustez dos dois.
        originals = []
        src_folder = Path(page.folder.text() or ".")
        for r in items:
            orig = src_folder / f"{r.profile}.dat"
            if orig.is_file():
                if orig.resolve() != (dest / orig.name).resolve():
                    shutil.copy2(orig, dest / orig.name)
                originals.append(orig.stem)
        names = [f.stem for f in files] + originals
        self.folder.setText(str(dest))
        self.filter.setText(", ".join(names))
        self.src_note.setText(f"Copiados para {dest}: {', '.join(names)} (partida e otimizado, para comparar).")

    # ------------------------------------------------------------------ #
    def _update_bay_info(self, *_):
        from construction.waviness import bay_count
        from core.config import WavinessConfig

        chord = self.chord_mm.get(0.0) or 0.0
        spacing = self.rib_spacing_mm.get(0.0) or 0.0
        if chord <= 0 or spacing <= 0:
            self.bay_info.setText("Modo simplificado (sem geometria real).")
            return
        cfg = WavinessConfig(le_sheeting_end=self.le_sheeting.get(0.15), te_sheeting_start=self.te_sheeting.get(0.85),
                             chord_mm=chord, rib_spacing_mm=spacing)
        self.bay_info.setText(f"→ {bay_count(cfg)} vão(s) entre nervuras")

    def _update_cost(self, *_):
        parts = []
        if self.mc_on.isChecked():
            parts.append(f"ondulação ×{max(1, self.mc_n.get(10) or 10)}")
            lot = max(0, self.mc_lot.get(0) or 0)
            if lot:
                parts.append(f"+{lot} do lote")
        if self.cw_on.isChecked():
            parts.append(f"+{max(1, self.cw_n.get(12) or 12)} do mapa na corda")
        self.cost.setText(("Polares por perfil: " + ", ".join(parts)) if parts else "")

    def _profile_switched(self, *_):
        self._profile_loaded()
        self._update_preview()

    # ------------------------------------------------------------------ #
    # Prévia das imperfeições sobre o perfil
    # ------------------------------------------------------------------ #
    def _family_widgets(self) -> Dict[str, List[QWidget]]:
        return {
            "roughness": [self.roughness_on, self.k_min, self.k_max, self.k_levels, self.rek_crit, self.rough_model,
                          self.alpha_bands, self.force_transition],
            "waviness": [self.waviness_on, self.le_sheeting, self.te_sheeting, self.upper_factor, self.lower_factor,
                         self.waviness_amplitudes, self.chord_mm, self.rib_spacing_mm, self.bay_cv],
            "trailing_gap": [self.gap_on, self.gap_values, self.gap_ramp],
            "leading_edge": [self.le_on, self.le_position, self.le_width, self.le_surface, self.le_sign,
                             self.le_amplitudes],
            "thickness": [self.thickness_on, self.thickness_deltas],
            "camber": [self.camber_on, self.camber_deltas],
            "step": [self.step_on, self.step_heights, self.step_position, self.step_length, self.step_ramp,
                     self.step_surface],
            "chordwise": [self.cw_on, self.cw_n, self.cw_amp],
            "combined": [self.include_combined],
        }

    def _watch_form(self) -> None:
        from PySide6.QtWidgets import QComboBox as _Combo
        from PySide6.QtWidgets import QLineEdit

        self._widget_family: Dict[int, str] = {}
        for fam, widgets in self._family_widgets().items():
            for w in widgets:
                self._widget_family[id(w)] = fam
                if isinstance(w, QCheckBox):
                    # clicked = só o usuário (load_from_config não troca a imperfeição mostrada)
                    w.clicked.connect(lambda on, f=fam: self._checkbox_clicked(f, on))
                    w.toggled.connect(lambda *_: self._preview_timer.start())
                elif isinstance(w, QLineEdit):
                    w.textChanged.connect(lambda *_: self._preview_timer.start())
                elif isinstance(w, _Combo):
                    w.currentIndexChanged.connect(lambda *_: self._preview_timer.start())

    def _defect_touched(self, fam: str) -> None:
        self._select_family(fam)
        self._preview_timer.start()

    def _checkbox_clicked(self, fam: str, on: bool) -> None:
        """Ligar/desligar: em "Todas", só acrescenta ou tira do desenho (e
        destaca a recém-ligada); numa imperfeição só, passa a mostrar esta."""
        if (self.show_defect.currentData() or "all") == "all":
            if self.deck.tabs.tabText(self.deck.tabs.currentIndex()) != "Perfil":
                self.deck.select("Perfil", "Imperfeições no perfil")
            self._preview.highlight = fam if on else ""
            self._highlight_timer.start()
        else:
            self._select_family(fam)
        self._preview_timer.start()

    def _clear_highlight(self) -> None:
        if self._preview.highlight:
            self._preview.highlight = ""
            self.deck.refresh()

    def _focus_changed(self, _old, new) -> None:
        if isinstance(new, QCheckBox):
            return  # caixas de marcar são tratadas no clique
        w = new
        while w is not None and w is not self:
            fam = self._widget_family.get(id(w))
            if fam:
                self._select_family(fam)
                return
            w = w.parentWidget()

    def _select_family(self, fam: str) -> None:
        i = self.show_defect.findData(fam)
        if i >= 0 and i != self.show_defect.currentIndex():
            self.show_defect.setCurrentIndex(i)
        if self.deck.tabs.tabText(self.deck.tabs.currentIndex()) != "Perfil":
            self.deck.select("Perfil", "Imperfeições no perfil")

    def _show_defect_changed(self, *_):
        self._preview.focus = self.show_defect.currentData() or "all"
        self.deck.refresh()

    def _folder_changed(self) -> None:
        """Perfis da pasta (para a prévia antes de rodar)."""
        from xfoil.geometry import load_airfoil_folder

        if not self.folder.text():
            return
        folder = Path(self.folder.text())
        key = (str(folder), folder.stat().st_mtime if folder.is_dir() else 0)
        if key != self._folder_key:
            self._folder_key = key
            self._folder_airfoils = {}
            if folder.is_dir():
                try:
                    loaded, _ = load_airfoil_folder(folder)
                    self._folder_airfoils = {a.name: a for a in loaded}
                except Exception as exc:  # noqa: BLE001
                    self.log.append_line("WARNING", f"Prévia: não foi possível ler a pasta ({exc}).")
        if self.last_result is not None and getattr(self.last_result, "results", None):
            self._update_preview()
            return
        wanted = {w.lower() for w in (self.profile_filter() or [])}
        names = [n for n in self._folder_airfoils if not wanted or n.lower() in wanted]
        current = self.profile_box.currentData()
        self.profile_box.blockSignals(True)
        self.profile_box.clear()
        for n in names:
            self.profile_box.addItem(n, n)
        i = self.profile_box.findData(current)
        self.profile_box.setCurrentIndex(max(i, 0))
        self.profile_box.blockSignals(False)
        self._update_preview()

    def _update_preview(self) -> None:
        from gui_qt.sensitivity_preview import build_cases

        d = self._preview
        d.palette = self.palette_or_none()
        name = self.profile_box.currentData() or ""
        foil = self._folder_airfoils.get(name)
        if foil is None:
            base = next((o.case.airfoil for p in (getattr(self.last_result, "results", None) or [])
                         if p.profile == name for o in p.outcomes if o.case.family == "baseline"), None)
            foil = base
        d.profile = name
        d.airfoil = foil
        d.result = self._profile() if (self._profile() is not None and self._profile().profile == name) else None
        if foil is None:
            d.cases, d.message = {}, "Nenhum perfil na pasta. Escolha a pasta ou use os botões acima."
        else:
            config = self.app.app_config.copy()
            try:
                # Os pesos do índice são validados no fim; as imperfeições já
                # estão na configuração quando isso falha, e só elas importam aqui.
                self.apply_to_config(config)
            except Exception:  # noqa: BLE001
                pass
            try:
                d.cases = build_cases(foil, config.construction)
                d.config = config.construction
                d.message = ""
            except Exception as exc:  # noqa: BLE001 - valor no meio da digitação
                d.message = f"Valor inválido no formulário: {exc}"
        if self.deck.tabs.tabText(self.deck.tabs.currentIndex()) == "Perfil":
            self.deck.refresh()
        else:
            for g in self.deck.groups.values():
                g["dirty"] = True


class _Ink:
    """Só o que ``_empty`` precisa (cor apagada) a partir da paleta."""

    def __init__(self, palette) -> None:
        self.palette = palette

    def muted(self) -> str:
        return getattr(self.palette, "muted", "#888888")


FAMILY_NAMES = {"roughness": "rugosidade", "waviness": "ondulação", "leading_edge": "bordo de ataque",
                "trailing_gap": "folga no BF", "thickness": "espessura", "camber": "arqueamento",
                "step": "degrau/junta", "combined": "combinados"}


def _family_name(f: str) -> str:
    return FAMILY_NAMES.get(f, f)


def _html_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "<p>—</p>"
    cols = list(rows[0].keys())

    def cell(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return "—" if not math.isfinite(v) else f"{v:.4g}"
        return str(v)

    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{cell(r.get(c, ''))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"

"""Aeronave (3D): polar de arrasto, esteira da hélice, winglet, esteira ×
profundor, estol e charneira (interface PySide6).

Mesmos campos e caminhos de configuração das abas clássicas
(``gui/aero_extra_tabs.py``, ``gui/aircraft3d_tabs.py``, ``gui/stall_interface.py``).
Os gráficos são gerados na hora pelas próprias análises.
"""

from __future__ import annotations

import copy
import textwrap
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget

from core.config import DragItemConfig
from gui_qt.forms import F, S
from gui_qt.pages.aircraft import PlaneInfoMixin
from gui_qt.pages.spec import SpecPage
from gui_qt.widgets import Card, RecordTable, hint


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if v == v and abs(v) != float("inf") else "—"
    return str(v)


class AircraftToolPage(PlaneInfoMixin, SpecPage):
    """Análise sobre a aeronave da Geometria (e a última análise completa)."""

    input_subfolder = "profiles_aircraft"
    note = ""

    def extra_form_top(self, form: QVBoxLayout) -> None:
        self.plane_card(form, self.note)

    def start(self) -> None:
        try:
            self._plane = self.app.plane.copy()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Geometria inválida", str(exc))
            return
        air = self.app.pages.get("aircraft_tab")
        self._base = getattr(air, "last_result", None)
        self._folder = self.folder.text() or (air.folder.text() if air is not None else "") or None
        self.capture_params()
        super().start()

    def capture_params(self) -> None:
        """Lê da tela o que a análise precisa (roda na thread da interface)."""

    def summary_rows(self, result) -> List[Tuple[str, Any]]:
        r = getattr(result, "result", None)
        return [(k, _fmt(v)) for k, v in r.summary().items()] if r is not None else []

    def rows(self, result):
        rows = self.summary_rows(result)
        rows += [("atenção", w) for w in getattr(result, "warnings", []) or []]
        rows += [(f"falha: {a}", m) for a, m in getattr(result, "failures", []) or []]
        return rows

    figure_names: dict = {}

    def figures(self, result):
        from gui_qt.pages.spec import png_figures

        return png_figures(getattr(result, "figures", None) or [], names=self.figure_names,
                           live=getattr(self, "live_figures", None),
                           palette=lambda: getattr(self.app, "palette", None))

    def on_success(self, result) -> None:
        super().on_success(result)
        base = getattr(result, "base", None)
        air = self.app.pages.get("aircraft_tab")
        if air is not None and base is not None and air.last_result is not base:
            # A análise recalculou a aeronave completa: vale para as outras páginas.
            air.last_result = base
            air.show_result(base)
            self.app._notify_linked("aircraft_tab")


# --------------------------------------------------------------------------- #

DRAG_KINDS = {k: k for k in ("roda", "perna", "cilindro", "carenagem", "placa", "livre")}


class DragPage(AircraftToolPage):
    attr = "drag_tab"
    title = "Polar de arrasto"
    pills = ("build-up de Raymer", "CD = CD0 + k·CL²")
    run_text = "Rodar a polar de arrasto"
    figure_names = {"polar_arrasto": "Polar de arrasto", "composicao_arrasto": "Composição do arrasto",
                    "arrasto_velocidade": "Arrasto × velocidade"}
    note = ("Parte da polar 3D da última análise completa (roda uma se a geometria mudou): induzido do VLM, perfil "
            "do XFOIL faixa a faixa e parasita pelo build-up abaixo.")
    sections = (
        S("Build-up do arrasto parasita", [
            F("performance.drag.enabled", "Usar o build-up na polar 3D (no lugar do parasita da fuselagem)", "bool"),
            F("performance.drag.include_fuselage", "Incluir o arrasto parasita da fuselagem", "bool"),
            F("performance.drag.flight_cd0", "CD0 a mais medido em voo", wide=True,
              tip="Preenchido pela página Voo real. Soma ao parasita em todas as análises da aeronave."),
            F("performance.drag.transition", "Fração laminar da fuselagem",
              tip="0 = toda turbulenta. Fuselagem lisa de balsa/fibra: 0,1 a 0,3."),
            F("performance.drag.roughness_um", "Rugosidade [µm]", tip="Raymer: pintura lisa 10; entelado 20 a 30."),
            F("performance.drag.fuselage_interference", "Interferência da fuselagem Q",
              tip="1,0 para fuselagem; até 1,3 com junção mal carenada."),
            F("performance.drag.interference_pct", "Interferência e frestas [%]"),
            F("performance.drag.protuberance_pct", "Protuberâncias não listadas [%]",
              tip="Chifres, pushrods, parafusos, antenas."),
        ], note="Desmarcado: a polar 3D fica sem CD0 parasita do build-up; marcado, entram só os componentes da "
                "lista. Vale para todas as análises 3D."),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        from gui_qt.widgets import Grid, NumField

        c = Card("Componentes (além da fuselagem da Geometria)")
        self.items = RecordTable([("name", "item", "text", "item"), ("kind", "tipo", DRAG_KINDS, "roda"),
                                  ("a_m", "a [m]", "float", 0.0), ("b_m", "b [m]", "float", 0.0),
                                  ("count", "n", "int", 1), ("cd", "CD (0 = típico)", "float", 0.0),
                                  ("cd_area_m2", "CD·A [m²]", "float", 0.0)])
        self.items.changed.connect(self._items_changed)
        c.add(self.items)
        c.add(hint("roda: a = diâmetro, b = largura · perna: a = comprimento, b = espessura de frente · cilindro "
                   "transversal: a = comprimento, b = diâmetro · carenagem: a = comprimento, b = diâmetro · placa: "
                   "a × b de frente · livre: CD·A direto. CD frontal típico (Hoerner): roda 0,25, perna 1,2, "
                   "cilindro 1,1, placa 1,17."))
        g = Grid(1)
        self.mass = g.add("Massa [kg] (0 = vazia + carga útil)", NumField(0.0, width=80))
        c.add_layout(g)
        form.addWidget(c)

    def _items_changed(self) -> None:
        try:
            self.app.app_config.performance.drag.items = [DragItemConfig(**it) for it in self.items.get()]
        except Exception:  # noqa: BLE001 - linha incompleta
            pass

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self.items.set([it if isinstance(it, dict) else it.__dict__ for it in config.performance.drag.items])

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        config.performance.drag.items = [DragItemConfig(**it) for it in self.items.get()]

    def capture_params(self) -> None:
        self._mass = self.mass.get(0.0) or 0.0

    def execute(self, context):
        from pipelines.aero_extras import run_drag_polar

        return run_drag_polar(context, self._plane, self._folder, base=self._base, mass_kg=self._mass,
                              generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = result.result
        rows = [(k, _fmt(v)) for k, v in r.summary().items()]
        rows += [(f"  {k}", _fmt(v)) for k, v in r.breakdown.items()]
        return rows


class SlipstreamPage(AircraftToolPage):
    attr = "slipstream_tab"
    title = "Esteira da hélice"
    pills = ("disco atuador", "com × sem esteira")
    run_text = "Comparar com e sem a esteira"
    note = ("Disco atuador: a esteira acelera e gira o ar atrás da hélice; asa e empenagem sopradas sentem a pressão "
            "dinâmica maior. Compara a aeronave com e sem a esteira na velocidade escolhida.")
    uses_folder = False
    figure_names = {"helice_polar": "Com × sem esteira", "helice_carga": "Carga na envergadura",
                    "helice_perfil": "Perfil radial", "helice_eixo": "Eixo da esteira"}
    sections = (
        S("Hélice", [
            F("performance.slipstream.enabled", "Incluir a esteira na análise completa (polar 3D)", "bool"),
            F("performance.slipstream.model", "Modelo da esteira", "choice",
              options={"disco": "disco atuador uniforme", "bemt": "distribuição radial (BEMT)"},
              tip="BEMT: velocidade induzida e swirl variam com o raio (pouco no cubo, pico entre 0,5 e 0,8 R, zero "
                  "na ponta), com a geometria da hélice de Desempenho › Hélice. Tração e torque totais iguais."),
            F("performance.slipstream.swirl", "Swirl (giro da esteira)", "bool"),
            F("performance.slipstream.curved", "Eixo da esteira curvo (α, β e downwash)", "bool",
              tip="O jato sai na linha de tração e se alinha com o escoamento livre; atrás da asa desce com o "
                  "downwash. Desligado: tubo reto na linha de tração (superestima a empenagem soprada em α alto)."),
            F("performance.slipstream.normal_force", "Força normal da hélice", "bool",
              tip="N = 0,6·ρA(V+vi)V·sen α no disco: soma em CL e, com a hélice à frente do CG, reduz a "
                  "estabilidade em arfagem e em guinada."),
            F("performance.slipstream.counter_rotating", "Contrarrotativas (bimotor)", "bool"),
            F("performance.slipstream.x_m", "x do disco [m]", tip="x para trás a partir do BA da raiz; "
                                                                  "negativo = à frente."),
            F("performance.slipstream.y_m", "y do disco [m]"),
            F("performance.slipstream.z_m", "z do disco [m]"),
            F("performance.slipstream.diameter_m", "Diâmetro [m] (0 = da propulsão)"),
            F("performance.slipstream.thrust_n", "Tração por hélice [N] (0 = modelo)",
              tip="Zero usa o modelo de Decolagem na velocidade da condição."),
            F("performance.slipstream.rpm", "Rotação [rpm] (0 = modelo elétrico)",
              tip="Só para o swirl. Sem rpm e sem modelo elétrico, o swirl fica desligado."),
            F("performance.slipstream.speed_ms", "Velocidade da condição [m/s]"),
            F("performance.slipstream.rotation", "Giro visto de trás", "choice",
              options={"horário": "horário", "anti-horário": "anti-horário"}),
            F("performance.slipstream.count", "Hélices", "choice", options={1: "uma", 2: "duas (espelhadas em y)"}),
        ], note="O eixo curvo desce com o downwash calculado pelo próprio VLM atrás da asa. Limitações: metade do "
                "swirl é dada como recuperada pela asa; sem as polares da última análise completa o estudo é linear."),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        from gui_qt.widgets import Grid, NumField

        c = Card("Comparação")
        g = Grid(1)
        self.alpha_ref = g.add("α da comparação [°]", NumField(4.0, width=80))
        c.add_layout(g)
        form.addWidget(c)

    def capture_params(self) -> None:
        self._alpha = self.alpha_ref.get(4.0)

    def execute(self, context):
        from pipelines.aero_extras import run_slipstream

        return run_slipstream(context, self._plane, base=self._base, reference_alpha=self._alpha,
                              generate_report=self.generate_report.isChecked())


class HingePage(AircraftToolPage):
    attr = "hinge_tab"
    title = "Momento de charneira e servos"
    pills = ("VLM com malha fina", "torque do servo")
    run_text = "Calcular charneira e servos"
    figure_names = {"charneira": "Momento de charneira"}
    uses_folder = False
    note = ("A carga dos painéis atrás da dobradiça dá o Ch de cada comando contra α e δ; o momento na velocidade de "
            "dimensionamento dá o torque do servo. Roda em segundos, sem XFOIL.")
    sections = (
        S("Dimensionamento", [
            F("performance.hinge.speed_ms", "Velocidade [m/s] (0 = VD)",
              tip="VD = (VD/VC) × V de cruzeiro, de Desempenho em voo."),
            F("performance.hinge.alpha_min_deg", "α mínimo [°]"),
            F("performance.hinge.alpha_max_deg", "α máximo [°]"),
            F("performance.hinge.viscous_factor", "Fator viscoso sobre o Ch",
              tip="1 é conservador; perfis finos a baixo Reynolds medem 0,6 a 0,9 do Ch potencial."),
            F("performance.hinge.safety_factor", "Fator de segurança"),
            F("performance.hinge.linkage_ratio", "Braço do servo / braço do horn",
              tip="Horn mais longo que o braço do servo (razão < 1) reduz o torque e o curso."),
        ]),
    )

    def execute(self, context):
        from pipelines.aero_extras import run_hinge

        return run_hinge(context, self._plane, generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = result.result
        rows = [(k, _fmt(v)) for k, v in r.summary().items()]
        for c in r.controls:
            row = c.to_row()
            rows.append((f"  {c.name}: Chα / Chδ [/°]", f"{row['Chα [/°]']:+.4f} / {row['Chδ [/°]']:+.4f}"))
            rows.append((f"  {c.name}: |H| máx [N·cm]", f"{row['|H| máx [N·cm]']:.2f} (α {row['em α [°]']:g}°, "
                                                         f"δ {row['em δ [°]']:+g}°)"))
        return rows


class _TailWakeOutcome:
    def __init__(self, result, figures, outputs) -> None:
        self.result = result
        self.figures = figures
        self.outputs = outputs
        self.warnings = list(getattr(result, "warnings", []) or [])
        self.failures: list = []


class TailWakePage(AircraftToolPage):
    attr = "tail_wake_tab"
    title = "Downwash no profundor (esteira da asa)"
    pills = ("só VLM", "dε/dα · eficiência")
    run_text = "Analisar a esteira no profundor"
    uses_folder = False
    note = ("Downwash ε e dε/dα no profundor, ângulo efetivo, eficiência instalada, onde passa a esteira e a perda de "
            "pressão dinâmica ao atravessá-la. A análise completa também inclui isto, com a correção viscosa.")
    sections = ()

    def extra_form(self, form: QVBoxLayout) -> None:
        from PySide6.QtWidgets import QCheckBox

        from gui_qt.widgets import Grid, NumField

        c = Card("Varredura")
        g = Grid(2)
        self.a0 = g.add("α inicial [°]", NumField(-4.0, width=80))
        self.a1 = g.add("α final [°]", NumField(14.0, width=80))
        self.da = g.add("Passo [°]", NumField(1.0, width=80))
        self.aref = g.add("α de referência [°]", NumField(4.0, width=80),
                          "Ângulo dos números do resumo (use o de cruzeiro ou de equilíbrio).")
        c.add_layout(g)
        self.position = QCheckBox("Estudo de posição (altura e braço do profundor)")
        self.position.setChecked(True)
        c.add(self.position)
        form.addWidget(c)

    def capture_params(self) -> None:
        a0, a1, da = self.a0.get(-4.0), self.a1.get(14.0), max(self.da.get(1.0), 0.1)
        if a1 <= a0:
            raise ValueError("α final deve ser maior que o inicial.")
        self._alphas = [a0 + k * da for k in range(int((a1 - a0) / da + 1e-9) + 1)]
        self._ref = self.aref.get(4.0)
        self._position = self.position.isChecked()

    def start(self) -> None:
        try:
            self.capture_params()
        except ValueError as exc:
            QMessageBox.warning(self, self.title, str(exc))
            return
        super().start()

    def execute(self, context):
        from aircraft.tail_wake import analyze_tail_wake, save_report

        plane = self._plane
        if plane.horizontal_tail is None:
            raise ValueError("A aeronave não tem profundor.")
        context.reporter.stage("Esteira × profundor")
        res = analyze_tail_wake(plane, self._alphas, reference_alpha=self._ref, position_study=self._position,
                                message=context.reporter.message)
        context.reporter.stage("Relatório")
        out = context.workspace.aircraft / "esteira_profundor"
        files = save_report(res, plane, out)
        figs = sorted((out / "figuras").glob("esteira_*.png"))
        return _TailWakeOutcome(res, figs, {"report": [p for p in (files.get("html"), files.get("pdf")) if p]})

    NAMES = {"esteira_downwash": "Downwash", "esteira_posicao": "Posição da esteira",
             "esteira_vista": "Envergadura e vista lateral", "esteira_estudo_posicao": "Estudo de posição"}

    def figures(self, result):
        from gui_qt.pages.spec import png_figures

        return png_figures(getattr(result, "figures", []), names=self.NAMES, live=getattr(self, "live_figures", {}),
                           palette=lambda: getattr(self.app, "palette", None))


# --------------------------------------------------------------------------- #

WINGLET_LAYOUTS = {"up": "acima da asa", "down": "abaixo", "both": "acima e abaixo"}
WINGLET_FAMILIES = {"winglet": "Winglet", "endplate": "Endplate"}


def _objectives():
    from aircraft.winglet import OBJECTIVE_LABEL

    return dict(OBJECTIVE_LABEL)


class WingletPage(AircraftToolPage):
    attr = "winglet_tab"
    title = "Winglet / endplate"
    pills = ("otimizador", "aplica na geometria")
    run_text = "Otimizar o winglet"
    note = "Usa os perfis da pasta e as polares do XFOIL (asa e winglet); compara no mesmo CL, com a área da asa."
    W = "performance.winglet."
    sections = (
        S("Objetivo e tipo", [
            F(W + "objective", "Objetivo", "choice", options=_objectives(), wide=True),
            F(W + "families", "Tipo", "multi", options=WINGLET_FAMILIES,
              tip="Winglet: inclinação para fora livre. Endplate: placa perpendicular à asa."),
            F(W + "layouts", "Posição", "multi", options=WINGLET_LAYOUTS),
            F(W + "design_cl", "CL de projeto"),
            F(W + "design_alpha", "α de projeto (obj. CL) [°]"),
            F(W + "airfoil", "Perfil do winglet", "text"),
            F(W + "lateral_weights", "Pesos Cn_β, Cl_β, Cy_β", "list"),
        ]),
        S("Faixa de cada variável", [
            F(W + "height_range", "Altura (ao longo dele) [m]", "range"),
            F(W + "lower_ratio_range", "Inferior / superior (acima e abaixo)", "range"),
            F(W + "root_chord_range", "Corda na base / corda da ponta", "range"),
            F(W + "taper_range", "Afilamento (topo / base)", "range"),
            F(W + "sweep_range", "Enflechamento do BA [°]", "range"),
            F(W + "cant_range", "Inclinação para fora, só winglet [°]", "range"),
            F(W + "toe_range", "Toe-out (BA para fora) [°]", "range"),
            F(W + "x_position_range", "Posição na corda (0 = BA, 1 = BF)", "range"),
        ]),
        S("Restrições (0 desativa)", [
            F(W + "max_span_m", "Envergadura total máx. [m]"),
            F(W + "max_cd_increase", "Aumento máx. de CD [%]", scale=100.0),
            F(W + "max_height_up_m", "Altura máx. acima da ponta [m]"),
            F(W + "max_rbm_increase", "Aumento máx. do fletor na raiz [%]", scale=100.0),
            F(W + "max_height_down_m", "Altura máx. abaixo da ponta [m]"),
            F(W + "min_cn_beta", "Cn_β mínimo (−1 desativa)"),
            F(W + "max_cl_beta", "Cl_β máximo (1 desativa)"),
        ]),
        S("Busca", [
            F(W + "samples", "Formatos sorteados", "int", minimum=1),
            F(W + "refine_iterations", "Refinos por candidato", "int", minimum=0),
            F(W + "refine_top", "Candidatos refinados", "int", minimum=1),
            F(W + "n_span", "Faixas no winglet", "int", minimum=2),
        ]),
    )

    def build_results(self, results: QVBoxLayout) -> None:
        super().build_results(results)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Aplicar o melhor à geometria")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply_best)
        self.remove_btn = QPushButton("Tirar o winglet da geometria")
        self.remove_btn.clicked.connect(self._remove)
        row.addWidget(self.apply_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        self.geo_state = QLabel("")
        self.geo_state.setObjectName("Hint")
        self.geo_state.setWordWrap(True)
        box = Card("Geometria")
        box.add_layout(row)
        box.add(self.geo_state)
        results.addWidget(box)
        self.app.plane.changed.connect(self._geo_state)
        self._geo_state()

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        config.performance.winglet.validate()

    def execute(self, context):
        from pipelines.winglet import run_winglet

        return run_winglet(context, self._plane, profiles_folder=self._folder,
                           generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        study = getattr(result, "study", None)
        if study is None:
            return []
        rows = [(k, _fmt(v)) for k, v in study.summary().items()]
        rows += [("atenção", w) for w in study.warnings]
        return rows

    def figures(self, result):
        from aircraft.winglet import alpha_figure, beta_figure, geometry_figure

        study = getattr(result, "study", None)
        if study is None or study.best is None:
            return []
        out = [("Na ponta da asa", lambda fig: self._tip_views(fig, result, study.best.design),
                "O winglet escolhido na ponta da asa: vista de frente, de cima e de lado, em escala real."),
               ("Formato (relatório)", self._built(lambda: geometry_figure(result.aircraft, study.best.design)),
                "Figura do relatório: perspectiva, vistas e dimensões.")]
        if any(v.get("polar") is not None for v in result.comparison.values()):
            out.append(("CL, CD, Cm × α", self._built(lambda: alpha_figure(result.comparison)),
                        "Sem e com o winglet escolhido."))
        if any(v.get("sweep") is not None for v in result.comparison.values()):
            out.append(("Cy, Cn, Cl × β", self._built(lambda: beta_figure(result.comparison)),
                        "Derivadas laterais sem e com o winglet."))
        return out

    def _built(self, builder):
        cache: dict = {}

        def paint(_fig):
            import matplotlib
            import matplotlib.pyplot as plt

            from gui_qt.figure_theme import themify

            pal = getattr(self.app, "palette", None)
            key = getattr(pal, "name", "")
            if key not in cache:
                with matplotlib.rc_context():
                    fig = builder()
                plt.close(fig)
                themify(fig, pal)
                cache.clear()
                cache[key] = fig
            return cache[key]
        return paint

    def _tip_views(self, fig, result, design) -> None:
        from aircraft.winglet import WINGLET_NAMES, attach_winglets
        from gui_qt.aircraft_views import outline

        pal = getattr(self.app, "palette", None)
        text, muted = getattr(pal, "text", "#222"), getattr(pal, "muted", "#888")
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00"))
        n_span = int(self.app.app_config.performance.winglet.n_span)
        plane = attach_winglets(result.aircraft, design, n_span)
        wing = next(s for s in plane.surfaces if s.kind == "wing")
        tip = wing.sections[-1].y
        lets = [s for s in plane.surfaces if s.name in WINGLET_NAMES]
        y0 = 0.55 * tip
        axes = fig.subplots(1, 3)
        views = ((1, 2, "De frente (y, z)"), (1, 0, "De cima (y, x)"), (0, 2, "De lado (x, z)"))
        for ax, (i, j, title) in zip(axes, views):
            for surf, color, fill in [(wing, muted, 0.15)] + [(s, series[1 % len(series)], 0.45) for s in lets]:
                pts = outline(surf, 1.0, n=12)
                if i == 1 and j == 2 and surf is wing:
                    # Asa de frente: o contorno vira uma linha; mostra o BA e o BF.
                    ax.plot(pts[:, 1], pts[:, 2], color=color, lw=2)
                elif i == 0 and surf is wing:
                    # De lado: o perfil da ponta, onde o winglet encosta.
                    tip_foil = self._tip_section(wing, tip)
                    ax.fill(tip_foil[:, 0], tip_foil[:, 2], color=color, alpha=0.45, lw=0, zorder=3)
                    ax.plot(tip_foil[:, 0], tip_foil[:, 2], color=color, lw=1.4, zorder=3)
                else:
                    ax.fill(pts[:, i], pts[:, j], color=color, alpha=fill, lw=0)
                    ax.plot(pts[:, i], pts[:, j], color=color, lw=1.4)
            ax.set_title(title, color=text)
            ax.set_aspect("equal", adjustable="datalim")
            if i == 1:
                ax.set_xlim(left=y0)
            ax.set_xlabel("xyz"[i] + " [m]")
            ax.set_ylabel("z [m]" if j == 2 else "x [m]")
            if j == 0:
                ax.invert_yaxis()
        # O painel é estreito: o nome do formato quebra em linhas em vez de ser cortado.
        chars = max(30, int(fig.get_figwidth() * fig.dpi / (0.60 * 9 * fig.dpi / 72)))
        fig.suptitle("\n".join(textwrap.wrap(design.label(), chars)), color=text, fontsize=9)

    def _tip_section(self, wing, y: float):
        """Contorno do perfil da ponta, na posição e na torção dele."""
        from aircraft.export3d import airfoil_resolver
        from aircraft.scene3d import _blend_foil, _place

        folder = self.folder.text().strip() or None
        return _place(wing, y, 1.0, _blend_foil(wing, airfoil_resolver(folder), y))

    def on_success(self, result) -> None:
        super().on_success(result)
        study = getattr(result, "study", None)
        self.apply_btn.setEnabled(study is not None and study.best is not None)

    def _geo_state(self) -> None:
        from aircraft.winglet import WINGLET_NAMES

        names = ", ".join(s.name for s in self.app.plane.aircraft.surfaces if s.name in WINGLET_NAMES)
        self.geo_state.setText(f"Na geometria agora: {names}." if names else "A geometria atual não tem winglet.")
        self.remove_btn.setEnabled(bool(names))

    def _apply_best(self) -> None:
        from aircraft.winglet import attach_winglets

        study = getattr(self.last_result, "study", None)
        if study is None or study.best is None:
            return
        design = study.best.design
        if QMessageBox.question(self, "Winglet na geometria",
                                f"Colocar na geometria atual:\n\n{design.label()}\n\nSubstitui um winglet que já "
                                "esteja lá. Depois rode a análise completa de novo.") != QMessageBox.Yes:
            return
        try:
            n_span = int(self.app.app_config.performance.winglet.n_span)
            note = self.app.plane.apply_design(attach_winglets(self.app.plane.aircraft, design, n_span),
                                               self.app.app_config)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Winglet na geometria", f"Não foi possível montar o winglet: {exc}")
            return
        self.app.set_status(f"Winglet na geometria: {design.label()}. {note} Rode a análise completa de novo.")
        self.app.goto("geometry_page")

    def _remove(self) -> None:
        from aircraft.winglet import strip_winglets

        if QMessageBox.question(self, "Winglet na geometria", "Tirar o winglet da geometria?") != QMessageBox.Yes:
            return
        note = self.app.plane.apply_design(strip_winglets(self.app.plane.aircraft), self.app.app_config)
        self.app.set_status(f"Winglet retirado da geometria. {note} Rode a análise completa de novo.")


# --------------------------------------------------------------------------- #

class StallPage(AircraftToolPage):
    attr = "stall_tab"
    title = "Estol: onde começa e como se espalha"
    pills = ("faixa a faixa", "washout para o aileron")
    run_text = "Analisar o estol"
    note = "Os ailerons são os comandos antissimétricos da asa."
    T = "performance.stall."
    sections = (
        S("Condição", [
            F(T + "include_tail", "Analisar também o profundor", "bool"),
            F(T + "ground_effect", "Efeito solo", "bool"),
            F(T + "trimmed", "Aeronave trimada (comando de Polar e estabilidade)", "bool"),
            F(T + "velocity_ms", "Velocidade [m/s] (0 = da análise completa)",
              tip="Define o Reynolds de cada faixa; use a de estol ou de decolagem."),
            F(T + "clmax_factor", "Fator sobre o clmax 2D", tip="0,9 dá margem para rugosidade e efeitos 3D."),
            F(T + "ground_height_m", "Altura da asa ao solo [m]"),
        ]),
        S("Progressão depois do início (não linear)", [
            F(T + "nonlinear", "Calcular a progressão", "bool"),
            F(T + "sweep_start_deg", "Início [°]"),
            F(T + "sweep_beyond_deg", "Graus além do início"),
            F(T + "sweep_step_deg", "Passo [°]"),
        ], switch=T + "nonlinear"),
        S("Estudo de washout (torção linear, 0 na raiz)", [
            F(T + "washout_study", "Rodar o estudo", "bool"),
            F(T + "washout_max_deg", "Torção máxima na ponta [°]"),
            F(T + "washout_step_deg", "Passo [°]"),
            F(T + "target_aileron_margin_deg", "Margem desejada do aileron [°]",
              tip="O washout sugerido é o menor que faz o trecho do aileron estolar pelo menos isso depois do início."),
        ], switch=T + "washout_study"),
    )

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        st = config.performance.stall
        st.washout_max_deg = -abs(st.washout_max_deg)
        st.washout_step_deg = abs(st.washout_step_deg)

    def execute(self, context):
        from pipelines.stall import run_stall

        return run_stall(context, self._plane, self._folder, generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = result.result
        if r is None:
            return []
        rows = [(k, f"{v:.3f}" if isinstance(v, float) else str(v)) for k, v in r.summary().items()]
        rows += [("atenção", w) for w in r.warnings]
        return rows

    def build_results(self, results: QVBoxLayout) -> None:
        super().build_results(results)
        # Progressão interativa: controle de α (e animação) sob o gráfico.
        self.alpha_ctl = QWidget()
        row = QHBoxLayout(self.alpha_ctl)
        row.setContentsMargins(0, 0, 0, 0)
        self.play = QPushButton("▶")
        self.play.setMinimumWidth(40)
        self.play.setStyleSheet("padding: 5px 4px;")
        self.play.clicked.connect(self._toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimumWidth(240)     # largo o bastante para ir na linha própria do gráfico
        self.slider.valueChanged.connect(lambda *_: self.deck.refresh())
        self.alpha_label = QLabel("")
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        row.addWidget(self.alpha_label)
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._step)

    def figures(self, result):
        from aircraft.stall import classic_figure, lift_figure, map_figure, planform_figure, washout_figure

        res = getattr(result, "result", None)
        if res is None:
            return []
        out = []
        if res.alphas.size:
            self.slider.blockSignals(True)
            self.slider.setRange(0, len(res.alphas) - 1)
            self.slider.setValue(int(np.argmin(abs(res.alphas - res.alpha_onset))))
            self.slider.blockSignals(False)
            out.append(("Progressão (α)", lambda fig: self._progression(fig, res),
                        "Arraste o controle (ou ▶) para ver o estol se espalhar pela asa conforme α sobe; "
                        "hachurado = estolado.", self.alpha_ctl))
        w = WingletPage._built
        out.append(("Seção crítica", w(self, lambda: classic_figure(res)), "Método clássico: onde cl toca clmax."))
        out.append(("Ordem do estol", w(self, lambda: map_figure(res)), "α em que cada faixa estola."))
        out.append(("Planta", w(self, lambda: planform_figure(res)), "Margem de cada faixa no início do estol."))
        out.append(("CL e área estolada", w(self, lambda: lift_figure(res)), "CL linear × não linear."))
        if res.washout:
            out.append(("Washout", w(self, lambda: washout_figure(res)), "Margem do aileron × torção na ponta."))
        return out

    def _progression(self, fig, res) -> None:
        from matplotlib.collections import PolyCollection

        pal = getattr(self.app, "palette", None)
        text, muted = getattr(pal, "text", "#222"), getattr(pal, "muted", "#888")
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#E69F00"))
        k = max(0, min(self.slider.value(), len(res.alphas) - 1))
        a = res.alphas[k]
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
        ax_plan = fig.add_subplot(grid[0, :])
        ax_cl = fig.add_subplot(grid[1, 0])
        ax_CL = fig.add_subplot(grid[1, 1])
        polys = []
        for s in res.strips:
            p = s.polygon
            polys.append(np.column_stack([p[:, 1], p[:, 0]]))
            polys.append(np.column_stack([-p[:, 1], p[:, 0]]))
        ratio = np.repeat(np.nan_to_num(res.strip_ratio[k], nan=0.0), 2)
        coll = PolyCollection(polys, cmap="viridis", edgecolors=muted, linewidths=0.3)
        coll.set_array(np.clip(ratio, 0, 1.2))
        coll.set_clim(0, 1)
        ax_plan.add_collection(coll)
        stalled = np.repeat(res.strip_stalled[k], 2)
        ax_plan.add_collection(PolyCollection([p for p, s in zip(polys, stalled) if s], facecolor="none",
                                              edgecolors=series[2] if len(series) > 2 else "#D55E00",
                                              linewidths=1.5, hatch="///"))
        fig.colorbar(coll, ax=ax_plan, label="cl / clmax", shrink=0.8)
        ax_plan.autoscale()
        ax_plan.set_aspect("equal")
        ax_plan.invert_yaxis()
        ax_plan.set_axis_off()              # a planta dispensa eixos e ganha altura
        ax_plan.set_title(f"α = {a:.1f}°   CL = {res.cl_nonlinear[k]:.3f}   área estolada "
                          f"{100 * res.stalled_fraction[k]:.0f} %", fontsize=10)
        names = [s.surface for s in res.strips]
        wing = names[0] if names else ""
        cols = [j for j, s in enumerate(res.strips) if s.surface == wing]
        y = np.array([res.strips[j].y_rel for j in cols])
        ax_cl.plot(y, [res.strips[j].cl_max for j in cols], color=series[2 % len(series)], lw=2, label="clmax(y)")
        ax_cl.plot(y, res.strip_cl[k, cols], color=series[1 % len(series)], marker="o", ms=3, label="cl(y)")
        for lo, hi in res.aileron_span:
            ax_cl.axvspan(lo, hi, color=series[3 % len(series)], alpha=0.15, lw=0)
        top = max(np.nanmax(res.strip_cl[:, cols]), max(s.cl_max for s in res.strips)) * 1.1
        above = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1, frameon=False,
                     columnspacing=1.0, handlelength=1.5)
        ax_cl.set_xlim(0, 1)
        ax_cl.set_ylim(min(0.0, np.nanmin(res.strip_cl[:, cols])), top)
        ax_cl.set_xlabel("|y| / (b/2)")
        ax_cl.set_ylabel("cl local")
        ax_cl.legend(fontsize=7, ncol=2, **above)
        ax_CL.plot(res.alphas, res.cl_linear_curve, color=muted, ls="--", label="CL linear")
        ax_CL.plot(res.alphas, res.cl_nonlinear, color=series[1 % len(series)], label="CL não linear")
        tw = ax_CL.twinx()
        (area,) = tw.plot(res.alphas, 100 * res.stalled_fraction, color=series[3 % len(series)], ls="-.",
                          label="área estolada")
        tw.set_ylim(0, 100)
        tw.set_ylabel("área [%]")
        tw.grid(False)
        ax_CL.axvline(a, color=text, lw=1.5)
        ax_CL.axvline(res.alpha_onset, color=muted, ls=":", lw=1)
        ax_CL.set_xlabel("α [°]")
        ax_CL.set_ylabel("CL")
        h, lab = ax_CL.get_legend_handles_labels()
        ax_CL.legend(h + [area], ["linear", "não linear", "área"], fontsize=7, ncol=3, **above)
        self.alpha_label.setText(f"α = {a:.1f}° · início {res.alpha_onset:.1f}°")

    def _toggle_play(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self.play.setText("▶")
        else:
            self._timer.start()
            self.play.setText("❚❚")

    def _step(self) -> None:
        k = self.slider.value() + 1
        self.slider.setValue(0 if k > self.slider.maximum() else k)

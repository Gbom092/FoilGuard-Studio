"""Desempenho em voo e as análises que saem dele: peso e balanceamento,
diagrama V-n, estabilidade dinâmica e autoridade de controle (PySide6).

Mesmos caminhos de configuração da aba clássica (``gui/flight_tabs.py``):
a página de desempenho roda ``run_flight``; as outras quatro mostram o
resultado dela e guardam os próprios parâmetros, que entram na mesma análise.
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QPushButton, QVBoxLayout

from core.config import MassItemConfig
from core.result_rows import ctrl_rows, dyn_rows, flight_figures, vn_rows, wb_rows
from gui_qt.forms import F, S
from gui_qt.pages.aero_extras import AircraftToolPage, _fmt
from gui_qt.pages.aircraft import PlaneInfoMixin
from gui_qt.pages.spec import LinkedPage
from gui_qt.widgets import Card, RecordTable, hint

FL = "performance.flight."

FIGURE_NAMES = {"desempenho_empuxo_potencia": "Tração e potência", "desempenho_subida_teto_curva":
                "Subida, teto e curva", "diagrama_vn": "Diagrama V-n", "peso_balanceamento": "Passeio do CG",
                "dinamica_modos": "Modos dinâmicos", "controle_rotacao_trimagem": "Rotação e trimagem"}


def _figures(page, result, group: str):
    from gui_qt.pages.spec import png_figures

    owner = page if not isinstance(page, LinkedPage) else page._source_page()
    return png_figures(flight_figures(result, group) if result is not None else [], names=FIGURE_NAMES,
                       live=getattr(owner, "live_figures", None),
                       palette=lambda: getattr(page.app, "palette", None))


class FlightPage(AircraftToolPage):
    attr = "flight_tab"
    title = "Desempenho em voo"
    pills = ("cruzeiro · subida · teto", "pouso · V-n")
    run_text = "Rodar a análise de voo"
    note = ("Usa a polar 3D da última análise completa (roda uma se a geometria mudou), a propulsão e a missão de "
            "Decolagem e a planilha de Peso e balanceamento. Calcula também o V-n, a estabilidade dinâmica e a "
            "autoridade de controle, que aparecem nas páginas delas.")
    linked_pages = ("wb_page", "vn_page", "dynamics_page", "control_page")
    sections = (
        S("Condição", [
            F(FL + "cruise_speed_ms", "V de cruzeiro [m/s] (0 = máx. L/D)"),
            F(FL + "payload_kg", "Carga útil [kg] (0 = máxima calculada)"),
        ]),
        S("Teto e pouso", [
            F(FL + "ceiling_max_m", "Altitude máxima da busca [m]"),
            F(FL + "service_climb_ms", "RC do teto de serviço [m/s]"),
            F(FL + "landing_friction", "Atrito no pouso", tip="Sem freio ≈ 0,05 a 0,1; com freio ≈ 0,3 a 0,5."),
            F(FL + "approach_factor", "V aproximação / Vs"),
            F(FL + "touchdown_factor", "V toque / Vs"),
            F(FL + "landing_obstacle_m", "Obstáculo no pouso [m]"),
        ]),
    )

    def execute(self, context):
        from pipelines.flight import run_flight

        return run_flight(context, self._plane, self._folder, base=self._base,
                          generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        perf = getattr(result, "performance", None)
        return [(k, _fmt(v)) for k, v in perf.summary().items()] if perf is not None else []

    def figures(self, result):
        return _figures(self, result, "desempenho")


class _FlightLinked(PlaneInfoMixin, LinkedPage):
    source = "flight_tab"
    run_text = "Rodar a análise de voo"
    group = ""
    note = ("Calculado pela análise de voo (Desempenho em voo), que usa a polar 3D da análise completa. O botão "
            "roda a análise de voo.")

    def extra_form_top(self, form: QVBoxLayout) -> None:
        self.plane_card(form, self.note)

    def figures(self, result):
        return _figures(self, result, self.group)


class WeightBalancePage(_FlightLinked):
    attr = "wb_page"
    title = "Peso e balanceamento"
    pills = ("passeio do CG", "inércias")
    group = "peso"
    rows = staticmethod(wb_rows)
    sections = (
        S("Carga útil, margem e inércias", [
            F(FL + "payload_x_m", "x da carga útil [m] (0 = CG)"),
            F(FL + "payload_z_m", "z da carga útil [m]"),
            F(FL + "min_static_margin", "Margem estática mínima [%]", scale=100.0),
            F(FL + "fuselage_length_m", "Comprimento total [m] (0 = estimado)"),
            F(FL + "inertia_kgm2", "Ixx, Iyy, Izz [kg·m²] (0 = estimar)", "list",
              tip="Medidas por pêndulo bifilar substituem a estimativa."),
            F(FL + "gyration_radii", "Raios de giração Rx, Ry, Rz", "list"),
        ]),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Planilha de massas")
        self.items = RecordTable([("name", "item", "text", "item"), ("mass_kg", "massa [kg]", "float", 0.0),
                                  ("x_m", "x [m]", "float", 0.0), ("z_m", "z [m]", "float", 0.0),
                                  ("payload", "carga útil", {False: "não", True: "sim"}, False)], height=200)
        self.items.changed.connect(self._items_changed)
        c.add(self.items)
        row = QHBoxLayout()
        seed = QPushButton("Começar pela aeronave")
        seed.setToolTip("Uma linha com a massa vazia no CG da Geometria; depois separe os componentes.")
        seed.clicked.connect(self._seed)
        row.addWidget(seed)
        row.addStretch(1)
        c.add_layout(row)
        c.add(hint("x e z nos eixos da aeronave (x para trás a partir do BA da raiz). Vazia: massa vazia no CG da "
                   "Geometria e carga útil no ponto abaixo."))
        form.addWidget(c)

    def _items_changed(self) -> None:
        try:
            self.app.app_config.performance.flight.items = [MassItemConfig(**it) for it in self.items.get()]
        except Exception:  # noqa: BLE001
            pass

    def _seed(self) -> None:
        p = self.app.plane.aircraft
        self.items.set([{"name": "estrutura e sistemas (massa vazia)", "mass_kg": float(p.empty_mass_kg),
                         "x_m": float(p.cg_x), "z_m": float(getattr(p, "cg_z", 0.0)), "payload": False}])
        self._items_changed()
        self.app.set_status("Planilha iniciada com a massa vazia no CG da Geometria. Separe os componentes "
                            "(motor, bateria, receptor, servos...) para o passeio real.")

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        rows = []
        for it in config.performance.flight.items:
            src = it if isinstance(it, dict) else it.__dict__
            rows.append({k: src.get(k) for k in ("name", "mass_kg", "x_m", "z_m", "payload")})
        self.items.set(rows)

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        config.performance.flight.items = [MassItemConfig(**it) for it in self.items.get()]


class VnPage(_FlightLinked):
    attr = "vn_page"
    title = "Diagrama V-n"
    pills = ("manobra + rajada", "FAR 23 · Pratt")
    group = "vn"
    rows = staticmethod(vn_rows)
    note = _FlightLinked.note + " Envelope de manobra e de rajada (FAR 23, rajadas de Pratt)."
    sections = (
        S("Parâmetros do diagrama V-n", [
            F(FL + "n_max", "n máximo"),
            F(FL + "n_min", "n mínimo"),
            F(FL + "vd_factor", "VD / VC"),
            F(FL + "cl_min", "CL mínimo (0 = −0,6 CLmax)"),
            F(FL + "gust_vc_ms", "Rajada em VC [m/s]",
              tip="FAR 23: 15,24 m/s (50 ft/s). Para aeromodelo, avalie valores menores."),
            F(FL + "gust_vd_ms", "Rajada em VD [m/s]"),
        ]),
    )


class DynamicsPage(_FlightLinked):
    attr = "dynamics_page"
    title = "Estabilidade dinâmica"
    pills = ("5 modos", "MIL-F-8785C")
    group = "dinamica"
    rows = staticmethod(dyn_rows)
    note = (_FlightLinked.note + " Modos: período curto, fugoide, dutch roll, espiral e rolamento. As derivadas "
            "vêm do VLM no CG carregado; as inércias, de Peso e balanceamento; a velocidade, do cruzeiro.")
    sections = (
        S("Inércias (as mesmas de Peso e balanceamento)", [
            F(FL + "inertia_kgm2", "Ixx, Iyy, Izz [kg·m²] (0 = estimar)", "list"),
            F(FL + "gyration_radii", "Raios de giração Rx, Ry, Rz", "list"),
            F(FL + "cruise_speed_ms", "V de cruzeiro [m/s] (0 = máx. L/D)"),
        ]),
    )


class ControlPage(_FlightLinked):
    attr = "control_page"
    title = "Autoridade de controle"
    pills = ("rotação", "trimagem · rolamento")
    group = "controle"
    rows = staticmethod(ctrl_rows)
    sections = (
        S("Rotação na decolagem e metas", [
            F(FL + "main_gear_x_m", "x do trem principal [m] (0 = CG + 0,15 CMA)",
              tip="Se o trem estiver definido em Geometria › Trem de pouso, o x de lá vale no lugar deste."),
            F(FL + "thrust_line_z_m", "z da linha de tração [m]"),
            F(FL + "rotation_accel_deg_s2", "Aceleração de rotação mínima [°/s²]",
              tip="Sadraey sugere 7 a 15 °/s² para aviões pequenos."),
            F(FL + "roll_time_30_s", "Tempo máximo para 30° de inclinação [s]"),
        ], note="Os comandos (profundor, aileron, leme) são reconhecidos pelo efeito de cada um na Geometria; o "
                "vento de través vem de Decolagem."),
    )

"""Carga útil por perfil (PySide6): o modelo rápido de missão da pasta de perfis.

Mesmos campos e caminhos da aba clássica (``gui/mission_interface.py``).
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtWidgets import QAbstractItemView, QVBoxLayout

from gui_qt.forms import F, S
from gui_qt.pages.spec import SpecPage, png_figures
from gui_qt.widgets import Card, fill_table, hint, table

A = "performance.aircraft."
P = "performance.propulsion."
M = "performance.mission."


def _fmt(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/d"
    return "n/d" if not math.isfinite(number) else f"{number:.{digits}f}"


class MissionPage(SpecPage):
    attr = "mission_tab"
    title = "Carga útil por perfil"
    pills = ("decolagem com obstáculo", "ranking por carga")
    run_text = "Calcular a carga útil de cada perfil"
    input_subfolder = "profiles_selection"
    results_title = "Resumo"
    sections = (
        S("Aeronave", [
            F(A + "wing_area_m2", "Área alar [m²]"),
            F(A + "wing_span_m", "Envergadura [m]"),
            F(A + "empty_mass_kg", "Massa vazia [kg]"),
            F(A + "cd0_extra", "CD0 do restante", tip="Fuselagem, empenagem, trem de pouso e interferência."),
            F(A + "oswald_efficiency", "Fator de Oswald"),
            F(A + "cl_3d_factor", "CLmax asa / perfil", tip="A asa finita não atinge o CLmax da seção: 0,85–0,92."),
            F(A + "ground_alpha_deg", "Atitude na corrida [°]", tip="Ângulo de ataque imposto pelo trem de pouso."),
            F(A + "rolling_friction", "Atrito de rolamento", tip="Grama alta 0,08 · grama baixa 0,05 · asfalto 0,03."),
            F(A + "wing_height_m", "Altura da asa [m]"),
            F(A + "ground_effect", "Considerar efeito solo", "bool"),
        ], note="A polar 2D descreve uma seção de envergadura infinita; aqui ela vira aeronave: perda de CLmax da "
                "asa finita, arrasto induzido e arrasto de tudo que não é asa."),
        S("Conjunto motor-hélice", [
            F(P + "static_thrust_n", "Tração estática [N]"),
            F(P + "zero_thrust_speed_ms", "Velocidade de tração nula [m/s]",
              tip="Aproximadamente o passo geométrico vezes a rotação."),
            F(P + "installed_efficiency", "Fator de instalação",
              tip="Perdas por bloqueio da fuselagem e esteira sobre a asa."),
            F(P + "thrust_curve_csv", "Curva de bancada (CSV com V, T)", "file",
              file_filter="CSV (*.csv);;Texto (*.txt);;Todos (*.*)"),
        ], note="Com a tabela, a tração vem do ensaio; sem ela, do modelo T(V) = T0·[1 − (V/V₀)²]. O modelo "
                "eletromecânico completo fica em Decolagem (análise completa)."),
        S("Pista e atmosfera", [
            F(M + "runway_length_m", "Pista disponível [m]"),
            F(M + "safety_margin_m", "Margem descontada [m]"),
            F(M + "altitude_m", "Altitude [m]"),
            F(M + "temperature_offset_c", "Desvio de temperatura [°C]",
              tip="Dia quente reduz a densidade e alonga a corrida."),
            F(M + "headwind_ms", "Vento de proa [m/s]"),
            F(M + "obstacle_height_m", "Obstáculo a transpor [m]", minimum=0.0,
              tip="A aeronave precisa alcançar esta altura dentro da pista. Zero exige apenas a rotação."),
        ]),
        S("Critérios de aceitação", [
            F(M + "rotation_margin", "V_rotação / V_estol", tip="Usual: 1,10–1,20."),
            F(M + "climb_speed_factor", "V_subida / V_estol"),
            F(M + "min_climb_rate_ms", "Razão de subida mínima [m/s]"),
            F(M + "max_payload_kg", "Teto da busca [kg]"),
            F(A + "max_pitch_deg", "Atitude máxima na rotação [°]"),
            F(A + "pitch_rate_deg_s", "Taxa de rotação [°/s]"),
        ], note="A carga máxima é a maior massa que transpõe o obstáculo dentro da pista e sobe acima da razão "
                "mínima."),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        from PySide6.QtWidgets import QPushButton

        self.derived = hint("")
        c = Card("Derivados")
        b = QPushButton("Copiar área, envergadura e massa da Geometria")
        b.setToolTip("Este modelo rápido tem os próprios números da aeronave; o botão traz os da Geometria "
                     "(área de referência, envergadura e massa vazia).")
        b.clicked.connect(self._from_geometry)
        c.add(b)
        c.add(self.derived)
        form.addWidget(c)
        self.form_spec.watch(lambda *_: self._derived())

    def _from_geometry(self) -> None:
        try:
            ac = self.app.plane.aircraft
            values = {A + "wing_area_m2": round(float(ac.reference_area), 4),
                      A + "wing_span_m": round(float(ac.reference_span), 4),
                      A + "empty_mass_kg": round(float(ac.empty_mass_kg), 3)}
        except Exception:  # noqa: BLE001
            return
        for path, v in values.items():
            w = self.form_spec.widget(path)
            if w is not None:
                w.set(v)
        self._derived()

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self._derived()

    def _derived(self, *_a) -> None:
        from performance.atmosphere import air_density

        cfg = self.app.app_config.copy()
        try:
            self.form_spec.apply(cfg)
        except Exception:  # noqa: BLE001
            return
        a, m = cfg.performance.aircraft, cfg.performance.mission
        parts = []
        if a.wing_area_m2 > 0 and a.wing_span_m > 0:
            parts.append(f"alongamento AR = {a.wing_span_m ** 2 / a.wing_area_m2:.2f}")
        try:
            rho = air_density(m.altitude_m, m.temperature_offset_c)
            parts.append(f"ρ = {rho:.4f} kg/m³ ({(1 - rho / 1.225) * 100:+.1f} % vs. ISA ao nível do mar)")
        except ValueError:
            parts.append("altitude fora da faixa")
        self.derived.setText(" · ".join(parts))

    def build_results(self, results: QVBoxLayout) -> None:
        super().build_results(results)
        card = Card("Carga útil máxima por perfil")
        self.ranking = table(["#", "Perfil", "Carga [kg]", "Dist. [m]", "Margem [m]", "V_estol", "RC [m/s]",
                              "Limitado por"])
        self.ranking.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ranking.setMinimumHeight(180)
        card.add(self.ranking)
        results.insertWidget(1, card, 2)

    def execute(self, context):
        from pipelines.mission import run_mission

        return run_mission(context, input_folder=self.folder.text() or None, profile_filter=self.profile_filter(),
                           generate_plots=True, generate_report=self.generate_report.isChecked())

    def rows(self, result):
        res = list(getattr(result, "results", []) or [])
        rows = [("perfis avaliados", str(len(res))), ("densidade do ar [kg/m³]", _fmt(getattr(result, "density",
                                                                                              float("nan")), 4))]
        if res:
            rows.append(("melhor perfil", f"{res[0].profile} ({_fmt(res[0].payload_kg)} kg)"))
        rows += [(f"falha: {a}", m) for a, m in getattr(result, "failures", []) or []]
        return rows

    def figures(self, result):
        names = {"ranking_carga_util": "Ranking de carga útil", "carga_vs_distancia": "Carga × distância",
                 "carga_vs_aerodinamica": "Carga × aerodinâmica"}
        paths = (getattr(result, "outputs", {}) or {}).get("plots", []) or []
        out = png_figures(paths, names=names, live=getattr(self, "live_figures", None),
                          palette=lambda: getattr(self.app, "palette", None))
        return [(lab.replace(" corrida", ": corrida"), p, n) for lab, p, n in out]

    def show_result(self, result) -> None:
        super().show_result(result)
        rows = []
        for k, item in enumerate(list(getattr(result, "results", []) or []), start=1):
            dist = item.takeoff.distance_m if item.takeoff else float("nan")
            climb = item.climb.climb_rate_ms if item.climb else float("nan")
            rows.append([k, item.profile, _fmt(item.payload_kg), _fmt(dist, 1), _fmt(item.margin_m, 1),
                         _fmt(item.stall_speed_ms, 1), _fmt(climb, 2), item.limiting])
        fill_table(self.ranking, rows)

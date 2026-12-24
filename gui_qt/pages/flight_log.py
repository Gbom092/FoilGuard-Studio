"""Página Voo real: compara um registro de voo com a previsão e calibra."""

from __future__ import annotations

import csv

from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QMessageBox, QPushButton, QVBoxLayout

from gui_qt.forms import F, S
from gui_qt.pages.aircraft_studies import _Study
from gui_qt.widgets import Card, hint

LG = "performance.flight_log."


class FlightLogPage(_Study):
    attr = "flight_log_tab"
    title = "Voo real"
    pills = ("registro de telemetria", "calibra arrasto, tração e CLmax")
    run_text = "Comparar com a previsão"
    note = ("Lê velocidade e altitude de um voo e compara a energia que a aeronave ganhou e perdeu com a que a polar e a "
            "tração previam. O que sobra vira um arrasto a mais e um fator de tração.")
    figure_names = {"voo_real": "Voo × previsão"}
    sections = (
        S("Registro do voo", [
            F(LG + "file", "Arquivo (.csv, .txt ou .log de texto)", "file", wide=True,
              file_filter="Registro de voo (*.csv *.txt *.log);;Todos (*.*)"),
            F(LG + "speed_kind", "Velocidade gravada", "choice",
              options={"indicada": "Indicada (pitot)", "verdadeira": "Verdadeira"},
              tip="Se o arquivo só tiver a do GPS, ela é usada e o vento entra como erro."),
            F(LG + "motor", "Motor", "choice",
              options={"registro": "Manete do registro", "cheio": "Cheio o tempo todo", "desligado": "Desligado (planeio)"}),
            F(LG + "mass_kg", "Massa total no voo [kg] (0 = vazia + carga)"),
            F(LG + "t_start_s", "Usar a partir de [s]"),
            F(LG + "t_end_s", "Usar até [s] (0 = fim)"),
            F(LG + "smooth_s", "Janela do filtro [s]"),
            F(LG + "stalled", "O voo chegou ao estol: medir o CLmax", "bool",
              tip="Marque só se a aeronave estolou de verdade em voo lento. O maior CL sustentado por 0,3 s vira o CLmax."),
        ], note="Colunas: tempo, velocidade (airspeed) e altitude. Melhor ainda com inclinação (roll) e manete "
                "(throttle). Lê telemetria do EdgeTX/OpenTX e o .log de texto do ArduPilot. Para separar arrasto de tração, "
                "voe uns 10 s de planeio com motor desligado e umas subidas com motor cheio, em ar calmo."),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Calibrar o programa com este voo")
        row = QHBoxLayout()
        self.pick = {}
        for key, text in (("cd0", "Arrasto"), ("thrust", "Tração"), ("clmax", "CLmax")):
            b = QCheckBox(text)
            b.setEnabled(False)
            self.pick[key] = b
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Aplicar calibração")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply)
        self.reset_btn = QPushButton("Voltar ao original")
        self.reset_btn.setToolTip("Tira o arrasto a mais e o fator de tração medidos em voo.")
        self.reset_btn.clicked.connect(self._reset)
        self.model_btn = QPushButton("Salvar modelo de CSV…")
        self.model_btn.clicked.connect(self._model)
        for b in (self.apply_btn, self.reset_btn, self.model_btn):
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        self.apply_note = hint("Rode a comparação para habilitar.")
        c.add(self.apply_note)
        form.addWidget(c)

    def execute(self, context):
        from pipelines.flight_log import run_flight_log

        return run_flight_log(context, self._plane, self._folder, base=self._base,
                              generate_report=self.generate_report.isChecked())

    def show_result(self, result) -> None:
        super().show_result(result)
        todo = getattr(getattr(result, "result", None), "apply", {}) or {}
        for key, b in self.pick.items():
            b.setEnabled(key in todo)
            b.setChecked(key in todo)
        self.apply_btn.setEnabled(bool(todo))
        names = {"cd0": "ΔCD0 total {:+.4f}", "thrust": "tração × {:.2f}", "clmax": "clmax × {:.2f}"}
        self.apply_note.setText("Valores a aplicar: " + ", ".join(
            names[k].format(v) for k, v in todo.items()).replace(".", ",") + "." if todo else "Nada a calibrar.")

    def _write(self, cd0=None, thrust=None, clmax=None) -> None:
        cfg = self.app.app_config
        if cd0 is not None:
            cfg.performance.drag.flight_cd0 = float(cd0)
        if thrust is not None:
            cfg.performance.propulsion.flight_factor = float(thrust)
        if clmax is not None:
            cfg.analysis.clmax_correction, cfg.analysis.clmax_factor = "manual", round(float(clmax), 3)
        for path in ("analysis.clmax_correction", "analysis.clmax_factor", "performance.drag.flight_cd0",
                     "performance.propulsion.flight_factor"):
            self.app.sync_path(path, None)

    def _apply(self) -> None:
        todo = getattr(getattr(self.last_result, "result", None), "apply", {}) or {}
        chosen = {k: v for k, v in todo.items() if self.pick[k].isChecked()}
        if not chosen:
            return
        self._write(**chosen)
        # O mesmo voo já foi descontado: aplicar duas vezes contaria em dobro.
        self.apply_btn.setEnabled(False)
        self.apply_note.setText("Calibração aplicada. Rode de novo Polar e estabilidade e as páginas que dependem dela; "
                                "a comparação deste voo tem de cair para perto de zero.")
        self.app.set_status("Calibração com voo real aplicada.")

    def _reset(self) -> None:
        self._write(cd0=0.0, thrust=1.0)
        self.apply_note.setText("Arrasto e tração voltaram à previsão original. A correção do CLmax fica em Polar e "
                                "estabilidade.")

    def _model(self) -> None:
        from performance.flight_log import template_rows

        path, _ = QFileDialog.getSaveFileName(self, "Modelo de CSV", "voo_modelo.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(template_rows())
        except OSError as exc:
            QMessageBox.warning(self, "Modelo de CSV", str(exc))
            return
        self.app.set_status(f"Modelo salvo em {path}.")


LOG_PAGES = (FlightLogPage,)

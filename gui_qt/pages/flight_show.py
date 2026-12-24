"""Dimensionamento das superfícies de comando e voo simulado em 3D (PySide6)."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)

from gui_qt.forms import F, S
from gui_qt.pages.aircraft_studies import _Study
from gui_qt.widgets import ComboBox, Card, ChartDeck, hint, table

CS = "performance.control_sizing."
FS = "performance.flight_show."
FL = "performance.flight."
ST = "performance.studies3d."
STALL_REACH = {"": "Não exigir", "alcanca": "Tem de alcançar o estol", "evita": "Não pode alcançar o estol"}
SX = "performance.stall_fix."
ROLE_NAMES = (("roll", "Aileron"), ("pitch", "Profundor"), ("elevon", "Elevon"), ("yaw", "Leme"))
PITCH_ROLL = {"": "Automático", "separados": "Aileron e profundor", "elevon": "Elevon (asa voadora)"}


class ControlSizingPage(_Study):
    attr = "control_sizing_tab"
    title = "Dimensionar superfícies de comando"
    pills = ("aileron · profundor · leme · elevon", "menor área e menor servo")
    run_text = "Dimensionar"
    note = ("Procura a menor superfície móvel (e o menor servo) que ainda roda a aeronave, trima em todo o envelope, "
            "rola no tempo pedido e segura o vento de través. Muda a corda móvel, o trecho da envergadura e o curso; "
            "a área da empenagem só muda se isso não bastar. Massa, CG, inércias e trem são os da Simulação 6-DOF.")
    figure_names = {"comandos_planta": "Planta: antes e depois", "comandos_requisitos": "Requisitos",
                    "comandos_empenagem": "Tamanho da empenagem",
                    "comandos_espaco_projeto": "Espaço de projeto"}
    sections = (
        S("O que dimensionar", [
            F(CS + "pitch_roll", "Arfagem e rolamento", "choice", options=PITCH_ROLL,
              tip="Automático: elevon quando a aeronave não tem empenagem horizontal. O elevon é uma superfície só na "
                  "asa que arfa e rola; o curso é dividido entre os dois."),
            F(CS + "aileron", "Aileron", "bool"),
            F(CS + "elevator", "Profundor", "bool"),
            F(CS + "rudder", "Leme", "bool"),
            F(CS + "split_travel", "Curso diferente para cabrar e para picar", "bool",
              tip="Profundor ou elevon. Rotação, aproximação e estol definem o curso para cabrar; para picar fica só o "
                  "que a trimagem pede (no mínimo 5°)."),
        ]),
        S("Leme nos endplates", [
            F(CS + "endplate_rudder", "Pôr leme nos endplates", "bool",
              tip="Usa os endplates da Geometria. Se a aeronave não tem nenhuma superfície vertical, cria um par na ponta "
                  "da asa com a menor altura que cumpre os requisitos."),
            F(CS + "sideslip_max_deg", "Derrapagem ao rolar, máxima [°]",
              tip="Rolando até 45° com o aileron ou elevon no curso todo, na aproximação, com o leme ajudando."),
            F(CS + "endplate_side", "Endplate novo", "choice", options={"auto": "O que resolver com menos altura", "both": "Centrado na asa", "up": "Para cima", "down": "Para baixo"},
              tip="Para cima dá bem menos estabilidade em guinada com a asa sustentando; para baixo dá mais, mas tira "
                  "altura do solo."),
            F(CS + "endplate_cn_beta_min", "Estabilidade direcional Cnβ, mínima [/rad]",
              tip="Asa voadora costuma ter menos que avião com cauda. Zero ou negativo é instável em guinada."),
            F(CS + "endplate_height_min_m", "Altura mínima [mm]", scale=1000.0),
            F(CS + "endplate_height_max_m", "Altura máxima [mm]", scale=1000.0),
        ], note="Opcional. Serve para asa voadora, que sem leme derrapa ao rolar. O vento de través só entra se "
                "você informar um em Requisitos ou na missão.", collapsible=True, open=False),
        S("Requisitos", [
            F(FL + "rotation_accel_deg_s2", "Aceleração na rotação, mínima [°/s²]",
              tip="Em torno do trem principal, em V_R, com o profundor no curso. Sadraey sugere 7 a 15 °/s²."),
            F(FL + "roll_time_30_s", "Tempo para 30° de inclinação, máximo [s]"),
            F(CS + "stall_reach", "Profundor e o estol", "choice", options=STALL_REACH,
              tip="Alcançar: o profundor no curso leva a aeronave ao CLmax, o que dá a menor V de pouso. Evitar: o curso "
                  "acaba 1° antes, e o piloto não consegue estolar em voo lento e reto (rajada e manobra ainda podem)."),
            F(CS + "roll_helix", "Ângulo de hélice pb/2V, mínimo", tip="0,07 é a referência usual de boa resposta."),
            F(CS + "crosswind_ms", "Vento de través [m/s] (0 = o da missão, ou 3)"),
            F(CS + "max_usage", "Curso que trimagem e través podem usar [%]", scale=100.0,
              tip="O resto fica para manobrar e corrigir rajada."),
            F(CS + "servo_kgfcm", "Torque do servo disponível [kgf·cm] (0 = sem limite)"),
        ]),
        S("Tamanho da empenagem", [
            F(CS + "resize_tail", "Mudar a área quando o comando não basta", "bool",
              tip="Só entra se nenhum profundor ou leme cumprir os requisitos. A forma e o braço de cauda não mudam."),
            F(CS + "tail_area_min", "Área mínima [% da atual]", scale=100.0),
            F(CS + "tail_area_max", "Área máxima [% da atual]", scale=100.0),
            F(CS + "cn_beta_min", "Estabilidade direcional Cnβ, mínima [/rad] (0 = não exige)",
              tip="Impede que a deriva encolha demais. 0,001 por grau (0,057 por radiano) é uma referência comum em "
                  "aviação leve. O valor calculado já desconta a fuselagem."),
        ], note="Empenagem horizontal maior ajuda a rodar e a trimar. Deriva maior dá estabilidade, mas piora o "
                "través: aponta mais para o vento do que o leme ganha."),
        S("Limites da busca", [
            F(CS + "flap_min", "Corda móvel mínima [% da corda]", scale=100.0),
            F(CS + "flap_max", "Corda móvel máxima [% da corda]", scale=100.0),
            F(CS + "deflection_min", "Curso mínimo [°]"),
            F(CS + "deflection_max", "Curso máximo [°]"),
            F(CS + "aileron_y0_min", "Aileron começa a partir de [% de b/2]", scale=100.0),
            F(CS + "aileron_y0_max", "e no máximo em [% de b/2]", scale=100.0),
            F(CS + "elevon_y0_min", "Elevon começa a partir de [% de b/2]", scale=100.0),
            F(CS + "elevon_y0_max", "e no máximo em [% de b/2]", scale=100.0),
            F(CS + "aileron_y1_min", "Aileron ou elevon termina a partir de [% de b/2]", scale=100.0),
            F(CS + "aileron_y1_max", "e no máximo em [% de b/2]", scale=100.0),
            F(CS + "tail_free_span", "Profundor e leme podem não ocupar a envergadura toda", "bool"),
        ]),
        S("Pesos do objetivo", [
            F(CS + "weight_area", "Área móvel"),
            F(CS + "weight_torque", "Torque de charneira"),
            F(CS + "weight_deflection", "Curso"),
        ], collapsible=True, open=False),
        S("Condição (a mesma da Simulação 6-DOF)", [
            F(ST + "sim_payload_kg", "Carga útil [kg] (−1 = a da análise)"),
            F(ST + "sim_vr_factor", "V_R / V_estol"),
            F(FL + "approach_factor", "V de aproximação / V_estol"),
        ], collapsible=True, open=False),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Aplicar na aeronave ativa")
        row = QHBoxLayout()
        self.pick = {}
        for role, name in ROLE_NAMES:
            b = QCheckBox(name)
            b.setChecked(True)
            b.setEnabled(False)
            b.toggled.connect(lambda _v: self._buttons())
            self.pick[role] = b
            b.setVisible(role != "elevon")  # aparece quando o resultado tiver um
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Aplicar na Geometria")
        self.apply_btn.setToolTip("Troca os comandos marcados na aeronave ativa.")
        self.apply_btn.clicked.connect(self._apply)
        self.undo_btn = QPushButton("Desfazer")
        self.undo_btn.clicked.connect(self._undo)
        self.fly_btn = QPushButton("Ver no voo simulado")
        self.fly_btn.setToolTip("Aplica e roda o voo simulado em 3D com os comandos novos.")
        self.fly_btn.clicked.connect(self._fly)
        for b in (self.apply_btn, self.undo_btn, self.fly_btn):
            b.setEnabled(False)
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        self.apply_note = hint("Rode o dimensionamento para habilitar.")
        c.add(self.apply_note)
        form.addWidget(c)
        self._previous = None

    def execute(self, context):
        from pipelines.flight_show import run_control_sizing

        return run_control_sizing(context, self._plane, self._folder, base=self._base,
                                  generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        r = result.result
        rows = super().summary_rows(result)
        rows.append(("eficácia dos flapes", r.eff_source))
        rows += [(f"mapa × VLM completo, {v['comando']}", f"{v['diferença [%]']:+.1f} % em {v['derivada']}".replace(
            ".", ",")) for v in r.verification]
        return rows

    def show_result(self, result) -> None:
        super().show_result(result)
        r = getattr(result, "result", None)
        for role, b in self.pick.items():
            b.setEnabled(r is not None and role in r.designs)
            if r is not None:               # elevon ou aileron e profundor, nunca os três
                b.setVisible(role == "yaw" or role in r.designs)
        if r is not None:
            self.apply_note.setText("Todos os requisitos cumpridos." if r.feasible else
                                    "Há requisito não cumprido: veja as observações em Resultado antes de aplicar.")
        self._buttons()

    def _buttons(self) -> None:
        r = getattr(getattr(self, "last_result", None), "result", None)
        on = r is not None and any(b.isEnabled() and b.isChecked() for b in self.pick.values())
        self.apply_btn.setEnabled(on)
        self.fly_btn.setEnabled(on)
        self.undo_btn.setEnabled(self._previous is not None)

    def _apply(self) -> bool:
        from aircraft.control_sizing import apply_designs

        r = getattr(getattr(self, "last_result", None), "result", None)
        if r is None:
            return False
        chosen = {k: d for k, d in r.designs.items() if self.pick[k].isChecked()}
        current = self.app.plane.aircraft
        try:
            plane = apply_designs(current, r.maps, chosen, r.tail, getattr(r, "added", ()))
        except Exception as exc:  # noqa: BLE001 - geometria trocada depois do dimensionamento
            QMessageBox.warning(self, "Aplicar comandos", str(exc))
            return False
        self._previous = current
        note = self.app.plane.apply_design(plane, self.app.app_config, getattr(self.last_result, "base", None))
        names = ", ".join([n.lower() for k, n in ROLE_NAMES if k in chosen]
                          + [f"{t.label} ({100 * (t.factor - 1):+.0f} % de área)" for k, t in r.tail.items()
                             if k in chosen and t.factor != 1.0]
                          + (["endplates novos"] if getattr(r, "added", None) and "yaw" in chosen else []))
        self.apply_note.setText(f"Aplicado na aeronave ativa: {names}. {note} As análises em cache são de antes da "
                                "troca; rode de novo as que dependem dos comandos.")
        self.app.set_status(f"Comandos novos na aeronave ativa: {names}.")
        self._buttons()
        return True

    def _undo(self) -> None:
        if self._previous is None:
            return
        self.app.plane.set(self._previous)
        self._previous = None
        self.apply_note.setText("Comandos anteriores de volta na aeronave ativa.")
        self._buttons()

    def _fly(self) -> None:
        if self._apply():
            self.app.goto("flight_show_tab")
            show = self.app.pages["flight_show_tab"]
            show.folder.setText(self.folder.text())     # os mesmos perfis do dimensionamento
            show.filter.setText(self.filter.text())
            show.start()


# --------------------------------------------------------------------------- #
class FlightShowPage(_Study):
    attr = "flight_show_tab"
    title = "Voo simulado em 3D"
    pills = ("decolagem · rajada · estol · pouso", "quadro a quadro")
    run_text = "Simular o voo"
    note = ("Decolagem e pouso no 6-DOF com trem, vento e efeito solo, resposta a cada comando, modos de estabilidade, "
            "rajada, esteiras na empenagem e estol, com a aeronave da Geometria. Cada capítulo sai das mesmas análises das outras páginas; "
            "a perda de comando no estol é calculada pelo VLM com as polares das seções.")
    figure_names = {"voo_estol_esteiras": "Estol, esteiras e jato", "voo_decolagem": "Decolagem",
                    "voo_curto": "Período curto", "voo_rolamento": "Rolamento", "voo_dutch": "Dutch roll",
                    "voo_fugoide": "Fugoide", "voo_espiral": "Espiral", "voo_rajada": "Rajada", "voo_pouso": "Pouso", "voo_esteiras": "Esteiras",
                    "voo_progressao": "Progressão do estol", "voo_estol": "Estol em voo"}
    sections = (
        S("Capítulos", [
            F(FS + "takeoff", "Decolagem", "bool"),
            F(FS + "modes", "Comandos e modos de estabilidade", "bool"),
            F(FS + "wakes", "Esteiras da asa e da hélice", "bool"),
            F(FS + "gust", "Rajada em voo", "bool"),
            F(FS + "stall", "Estol", "bool"),
            F(FS + "landing", "Pouso", "bool"),
        ]),
        S("Vento", [
            F(ST + "sim_crosswind_ms", "Través constante na pista [m/s] (+ da direita)",
              tip="Vale na decolagem e no pouso. No pouso o piloto vem em caranguejo e alinha no arredondamento."),
            F(ST + "sim_gust_ms", "Rajada lateral na pista, 1−cos [m/s]"),
            F(ST + "sim_gust_start_s", "Início da rajada na pista [s]"),
            F(ST + "sim_gust_length_s", "Duração da rajada na pista [s]"),
            F(FS + "gust_up_ms", "Rajada vertical em voo [m/s] (+ para cima)"),
            F(FS + "gust_side_ms", "Rajada lateral em voo [m/s] (+ da direita)"),
            F(FS + "gust_length_s", "Duração da rajada em voo [s]"),
        ]),
        S("Teste de controle no estol", [
            F(FS + "stall_asymmetry_deg", "Diferença de incidência entre as asas [°]",
              tip="Erro de construção. Positivo: a asa direita tem mais incidência e estola antes. Se a geometria "
                  "tiver tendência de cair de asa, isso basta para ela cair."),
            F(FS + "stall_hold_s", "Tempo mantendo o estol [s]"),
            F(FS + "stall_bank_deg", "Inclinação pedida no estol, para cada lado [°]",
              tip="Teste de controle: com o estol na raiz o aileron ainda responde; com o estol na ponta a aeronave "
                  "não obedece e cai de asa."),
        ]),
        S("Condição", [
            F(FS + "speed_ms", "V nos capítulos em voo [m/s] (0 = cruzeiro)"),
            F(ST + "sim_payload_kg", "Carga útil [kg] (−1 = a da análise)"),
            F(FS + "coordinated_roll", "Usar o leme para coordenar o rolamento", "bool",
              tip="No capítulo Rolamento, o leme segura a derrapagem. Desligado, mostra a derrapagem que o aileron causa."),
            F(FS + "propwash", "Jato da hélice sobre profundor e leme", "bool",
              tip="Multiplica a eficácia pela razão com/sem jato do VLM, conforme a velocidade e a manete. A posição da "
                  "hélice é a da página Hélice (esteira)."),
        ]),
        S("Decolagem", [
            F(ST + "sim_vr_factor", "V_R / V_estol"),
            F(ST + "sim_theta_rotation_deg", "Atitude de rotação [°]"),
            F(ST + "sim_rotation_rate_deg_s", "Taxa de rotação [°/s]"),
            F(ST + "sim_theta_climb_deg", "Atitude de subida [°]"),
            F(ST + "sim_target_height_m", "Altura alvo [m]"),
        ], note="Os mesmos campos da Simulação 6-DOF. O trem definido em Geometria vale no lugar do estimado."),
        S("Pouso", [
            F(FL + "approach_factor", "V de aproximação / V_estol"),
            F(ST + "sim_glide_deg", "Ângulo da rampa [°]"),
            F(ST + "sim_approach_height_m", "Altura inicial [m]"),
            F(ST + "sim_flare_height_m", "Altura do arredondamento [m]"),
        ], collapsible=True, open=False),
        S("Inércias e linha de tração", [
            F(FL + "inertia_kgm2", "Ixx, Iyy, Izz [kg·m²] (0 = estimar)", "list"),
            F(FL + "thrust_line_z_m", "z da linha de tração [m]"),
        ], collapsible=True, open=False),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        self._kept = None                     # (FlightShow, nome) guardado para comparar
        c = Card("Comparar duas aeronaves")
        c.add(hint("Guarde o voo de agora, mude a aeronave na Geometria e simule de novo: as duas voam lado a lado, no "
                   "mesmo capítulo e no mesmo instante. Ou escolha o arquivo de outra aeronave; ela é analisada junto."))
        row = QHBoxLayout()
        self.keep_btn = QPushButton("Guardar este voo")
        self.keep_btn.setEnabled(False)
        self.keep_btn.clicked.connect(self._keep)
        row.addWidget(self.keep_btn)
        b = QPushButton("Outra aeronave…")
        b.setToolTip("Abre um arquivo de aeronave (.yaml) e simula as duas.")
        b.clicked.connect(self._pick_other)
        row.addWidget(b)
        self.drop_btn = QPushButton("Limpar")
        self.drop_btn.setEnabled(False)
        self.drop_btn.clicked.connect(self._drop)
        row.addWidget(self.drop_btn)
        row.addStretch(1)
        c.add_layout(row)
        self.side = QCheckBox("Voar lado a lado")
        self.side.setChecked(True)
        self.side.toggled.connect(lambda _v: self._refresh_view())
        c.add(self.side)
        self.other_note = hint("Nada guardado.")
        c.add(self.other_note)
        form.addWidget(c)
        self._other_file = None

    # -- comparação --------------------------------------------------------- #
    def _current_show(self):
        return getattr(getattr(self, "last_result", None), "result", None)

    def _keep(self) -> None:
        show = self._current_show()
        if show is None:
            return
        self._kept, self._other_file = (show, show.aircraft.name), None
        self.other_note.setText(f"Guardado: {show.aircraft.name}, {show.mass:.1f} kg. Mude a aeronave e simule de "
                                "novo.".replace(".", ",", 1))
        self.drop_btn.setEnabled(True)

    def _pick_other(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Aeronave para comparar", "", "Aeronave (*.yaml *.yml)")
        if path:
            self.use_other(path)

    def use_other(self, path) -> None:
        from aircraft.geometry import Aircraft

        try:
            name = Aircraft.load(path).name
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Comparar", f"Não foi possível abrir a aeronave: {exc}")
            return
        self._other_file, self._kept = str(path), None
        self.other_note.setText(f"Escolhida: {name}. Ela será simulada junto na próxima vez.")
        self.drop_btn.setEnabled(True)

    def _drop(self) -> None:
        self._kept = self._other_file = None
        r = getattr(self, "last_result", None)
        if r is not None:
            r.compare = None
        self.other_note.setText("Nada guardado.")
        self.drop_btn.setEnabled(False)
        self._refresh_view()

    def _refresh_view(self) -> None:
        r = getattr(self, "last_result", None)
        show, pair = self._current_show(), getattr(r, "compare", None)
        try:
            if show is not None and pair is not None and self.side.isChecked():
                other, name = pair
                mine = show.aircraft.name
                self.player.set_show(show, other, (f"A · {mine}", f"B · {name}"))
            else:
                self.player.set_show(show)
        except Exception as exc:  # noqa: BLE001
            self.player.set_show(None)
            self.log.append_line("ERROR", f"Vista 3D indisponível: {exc}")

    def build_results(self, results: QVBoxLayout) -> None:
        from gui_qt.flight3d import FlightPlayer

        self.views = QTabWidget()
        self.player = FlightPlayer()
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.addWidget(self.player)
        self.views.addTab(page, "Simulação 3D")
        self.deck = ChartDeck("Gráficos")
        self.deck.available = True
        self.deck.set_views("Gráficos", [])
        self.views.addTab(self.deck, "Gráficos")
        card = Card(self.results_title)
        self.summary = table(["Grandeza", "Valor"])
        self.summary.setSelectionMode(QAbstractItemView.NoSelection)
        card.add(self.summary)
        self.summary_note = hint("")
        card.add(self.summary_note)
        self.views.addTab(card, "Resultado")
        results.addWidget(self.views, 1)

    def execute(self, context):
        from pipelines.flight_show import run_flight_show

        out = run_flight_show(context, self._plane, self._folder, base=self._base,
                              generate_report=self.generate_report.isChecked())
        if self._other_file:
            from aircraft.geometry import Aircraft

            other = Aircraft.load(self._other_file)
            context.reporter.stage(f"Segunda aeronave: {other.name}")
            twin = run_flight_show(context, other, str(Path(self._other_file).parent) if self._folder is None else
                                   self._folder, generate_report=False)
            out.compare = (twin.result, other.name)
        elif self._kept is not None:
            out.compare = self._kept
        return out

    def summary_rows(self, result):
        rows = super().summary_rows(result)
        pair = getattr(result, "compare", None)
        if pair is not None:
            b = pair[0].summary()
            rows += [(f"B · {k}", f"{v:.4g}".replace(".", ",") if isinstance(v, float) else str(v)) for k, v in b.items()]
        return rows

    def show_result(self, result) -> None:
        super().show_result(result)
        self.keep_btn.setEnabled(getattr(result, "result", None) is not None)
        self._refresh_view()


# --------------------------------------------------------------------------- #
class StallFixPage(FlightShowPage):
    """Procura a menor mudança na asa que deixa a aeronave obediente no estol."""

    attr = "stall_fix_tab"
    title = "Corrigir o estol"
    pills = ("torção · afilamento · perfil da ponta", "antes e depois em 3D")
    run_text = "Procurar a correção"
    note = ("Faz o ensaio de estol do Voo simulado com a aeronave da Geometria. Se ela não obedece ao aileron, procura a "
            "menor mudança na asa que resolve e mostra quanto cada uma custa em carga, L/D e velocidade de estol. "
            "Também testa limitar o curso para cabrar, sem mexer na asa.")
    figure_names = {"correcao_estol": "Opções lado a lado"}
    sections = (
        S("O que pode mudar", [
            F(SX + "twist", "Torção (ponta com menos incidência)", "bool"),
            F(SX + "twist_max_deg", "Torção extra máxima [°]"),
            F(SX + "taper", "Afilamento (ponta mais larga, mesma área)", "bool"),
            F(SX + "tip_ratio_max", "Corda da ponta, máxima [% da raiz]", scale=100.0),
            F(SX + "tip_airfoil", "Testar este perfil na ponta (vazio = não testar)", "text",
              tip="Nome de um .dat da pasta de perfis da aeronave. Entra do começo do aileron até a ponta."),
        ]),
        S("Ensaio de estol (o mesmo do Voo simulado)", [
            F(FS + "stall_asymmetry_deg", "Diferença de incidência entre as asas [°]"),
            F(FS + "stall_bank_deg", "Inclinação pedida, para cada lado [°]"),
            F(FS + "stall_hold_s", "Tempo mantendo o estol [s]"),
            F(ST + "sim_payload_kg", "Carga útil [kg] (−1 = a da análise)"),
        ]),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Aplicar na aeronave ativa")
        self.choice = ComboBox()
        self.choice.setEnabled(False)
        self.choice.currentIndexChanged.connect(lambda _i: self._refresh_view())
        c.add(self.choice)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Aplicar na Geometria")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply)
        self.undo_btn = QPushButton("Desfazer")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self._undo)
        row.addWidget(self.apply_btn)
        row.addWidget(self.undo_btn)
        row.addStretch(1)
        c.add_layout(row)
        self.apply_note = hint("Rode a busca para habilitar.")
        c.add(self.apply_note)
        form.addWidget(c)
        self._previous = None

    def execute(self, context):
        from pipelines.stall_fix import run_stall_fix

        return run_stall_fix(context, self._plane, self._folder, base=self._base,
                             generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        return _Study.summary_rows(self, result)

    def show_result(self, result) -> None:
        _Study.show_result(self, result)
        r = getattr(result, "result", None)
        self.choice.blockSignals(True)
        self.choice.clear()
        for o in getattr(r, "options", []) or []:
            self.choice.addItem(f"{o.label}{' (recomendada)' if o is r.best else ' (não use assim)' if getattr(o, 'blocked', None) else ''}: {o.change}", o)
        if r is not None and r.best is not None:
            self.choice.setCurrentIndex(r.options.index(r.best))
        self.choice.blockSignals(False)
        on = self.choice.count() > 0
        self.choice.setEnabled(on)
        self.apply_btn.setEnabled(on)
        self.apply_note.setText("A vista 3D mostra a atual (A) e a opção escolhida (B)." if on else
                                (r.warnings[0] if r is not None and r.warnings else "Nada a aplicar."))
        self._refresh_view()

    def _refresh_view(self) -> None:
        r = getattr(getattr(self, "last_result", None), "result", None)
        try:
            if r is None:
                self.player.set_show(None)
                return
            o = self.choice.currentData()
            if o is None:
                self.player.set_show(r.current.show)
            else:
                self.player.set_show(r.current.show, o.show, ("A · atual", f"B · {o.label.lower()}"))
            self.player.go_to("estol")
        except Exception as exc:  # noqa: BLE001
            self.player.set_show(None)
            self.log.append_line("ERROR", f"Vista 3D indisponível: {exc}")

    def _apply(self) -> None:
        o = self.choice.currentData()
        r = getattr(getattr(self, "last_result", None), "result", None)
        if o is None or r is None:
            return
        from pipelines.flight import same_geometry

        current = self.app.plane.aircraft
        if not same_geometry(current, r.current.aircraft):
            QMessageBox.warning(self, "Corrigir o estol", "A aeronave da Geometria mudou depois desta busca. Rode de novo.")
            return
        self._previous = copy.deepcopy(current)
        note = self.app.plane.apply_design(copy.deepcopy(o.aircraft), self.app.app_config,
                                           getattr(self.last_result, "base", None))
        self.undo_btn.setEnabled(True)
        self.apply_note.setText(f"Aplicado na aeronave ativa: {o.change}. {note}")
        self.app.set_status("Asa corrigida na aeronave ativa.")

    def _undo(self) -> None:
        if self._previous is None:
            return
        self.app.plane.set(self._previous)
        self._previous = None
        self.undo_btn.setEnabled(False)
        self.apply_note.setText("Asa anterior de volta na aeronave ativa.")



CONTROL_PAGES = (ControlSizingPage, FlightShowPage, StallFixPage)

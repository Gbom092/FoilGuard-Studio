"""Análise completa da aeronave e as páginas que fazem parte dela (PySide6).

* :class:`AircraftPage` ("Polar e estabilidade" / "Análise completa"): roda
  ``run_aircraft`` com a aeronave da Geometria.
* :class:`StructurePage`, :class:`TakeoffPage`, :class:`StaticPage` e
  :class:`CrosswindPage`: parâmetros que entram nessa mesma análise e o
  resultado dela visto por cada assunto.

Os caminhos na configuração são os da aba clássica
(``gui/aircraft_interface.py``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.result_rows import aircraft_plots, crosswind_rows, static_rows, structure_rows, takeoff_rows
from gui_qt.aircraft_state import describe
from gui_qt.forms import F, S
from gui_qt.pages.spec import LinkedPage, SpecPage, png_figures
from gui_qt.widgets import Card, Choice, Grid, hint

POST_STALL = {"viterna": "Viterna (cl cai)", "patamar": "patamar (cl fixo)"}


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if v == v and abs(v) != float("inf") else "—"
    return str(v)


class PlaneInfoMixin:
    """Cartão "Aeronave em uso" com atalho para a Geometria."""

    def plane_card(self, form: QVBoxLayout, note: str = "") -> None:
        c = Card("Aeronave (da Geometria)")
        self._plane_text = QLabel("")
        self._plane_text.setWordWrap(True)
        c.add(self._plane_text)
        row = QHBoxLayout()
        b = QPushButton("Editar geometria…")
        b.clicked.connect(lambda: self.app.goto("geometry_page"))
        row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        if note:
            c.add(hint(note))
        form.addWidget(c)
        self.app.plane.changed.connect(self._plane_changed)
        self._plane_changed()

    def _plane_changed(self) -> None:
        st = self.app.plane
        self._plane_text.setText(describe(st.aircraft) + (f"\n⚠ {st.error}" if st.error else ""))


# --------------------------------------------------------------------------- #
# Análise completa
# --------------------------------------------------------------------------- #

class AircraftPage(PlaneInfoMixin, SpecPage):
    attr = "aircraft_tab"
    title = "Polar e estabilidade (análise completa)"
    pills = ("VLM + polares 2D", "estabilidade · carga útil")
    run_text = "Rodar a análise da aeronave"
    input_subfolder = "profiles_aircraft"
    results_title = "Resultado da análise"

    sections = (
        S("Análise 3D", [
            F("performance.analysis3d.velocity_ms", "Velocidade de referência [m/s]",
              tip="Define o Reynolds local de cada faixa, pela corda local."),
            F("performance.analysis3d.n_reynolds", "Níveis de Reynolds", "int", minimum=1),
            F("performance.analysis3d.alpha_min", "α inicial [°]"),
            F("performance.analysis3d.alpha_max", "α final [°]"),
            F("performance.analysis3d.alpha_step", "Passo de α [°]"),
            F("performance.analysis3d.beta_max_deg", "Derrapagem máxima [°]",
              tip="Varredura látero-direcional; zero deixa só as derivadas."),
            F("performance.analysis3d.beta_step_deg", "Passo de β [°]"),
            F("performance.analysis3d.post_stall", "Pós-estol", "choice", options=POST_STALL,
              tip="Viterna: o cl cai até placa plana e a curva 3D tem pico; patamar: o cl fica no último valor."),
            F("analysis.clmax_correction", "Correção do CLmax", "choice",
              options={"": "Nenhuma (direto do solver)", "ensaios": "Calibrada com ensaios", "manual": "Fator manual"},
              tip="XFOIL e NeuralFoil dão CLmax alto demais, e mais ainda em perfil grosso. Calibrada: baixa o clmax de "
                  "cada seção pela espessura, com o fator que acerta as 7 asas do túnel da NACA (TN 1270). Vale para "
                  "polar, estol, decolagem, carga útil e voo simulado."),
            F("analysis.clmax_factor", "Fator manual do clmax", minimum=0.5,
              tip="Só com Fator manual. Use o que saiu da página Voo real ou de um ensaio seu. 1 = sem correção."),
            F("analysis.drag_correction", "Corrigir o arrasto de perfil pelos ensaios", "bool",
              tip="XFOIL e NeuralFoil dão arrasto baixo no trecho colado: 11 % a Re 250 mil e 18 % a 4 milhões, contra "
                  "túnel. Se você já aplicou uma calibração de Voo real, rode o Voo real de novo depois de ligar, "
                  "senão parte do arrasto conta duas vezes."),
            F("performance.analysis3d.viscous", "Acoplar as polares do XFOIL faixa a faixa", "bool"),
            F("performance.analysis3d.nonlinear_lift", "Sustentação não linear (estol se espalhando)", "bool",
              tip="Corrige a torção de cada faixa até o cl do VLM bater com o viscoso (van Dam). Desligue para "
                  "comparar com o VLM2 do XFLR5, que é linear."),
            F("performance.analysis3d.flap_polars", "Polares com o comando defletido (elevon, aileron, flape)",
              "bool", tip="Flape simples defletido de −15 a +15° na dobradiça de cada comando."),
        ], note="Sem acoplamento viscoso a análise é quase instantânea, mas sem arrasto de perfil nem estol: "
                "serve para conferir a geometria."),
        S("Modelo do VLM", [
            F("performance.analysis3d.fuselage_vlm", "Fuselagem no VLM (corpo esbelto: upwash na raiz e sidewash "
              "na deriva)", "bool",
              tip="Linha de dipolos de escoamento cruzado com o raio da fuselagem da Geometria. Sem ela a fuselagem "
                  "entra só pelo arrasto parasita e pelo momento de Munk."),
            F("performance.analysis3d.wake_relax", "Alinhamento da esteira [iterações]", "int", minimum=0,
              tip="0 = esteira rígida na direção do escoamento livre (VLM2 do XFLR5). 1 a 3 alinha o primeiro trecho "
                  "com o escoamento local, descendo com o downwash até passar da empenagem."),
        ], collapsible=True, open=False),
        S("Otimização da configuração", [
            F("performance.configuration_optimizer.enabled", "Otimizar torções, cordas e profundor depois da "
              "análise", "bool"),
            F("performance.configuration_optimizer.max_iterations", "Gerações da busca", "int", minimum=1),
        ], collapsible=True, open=False),
    )

    #: Páginas cujos campos entram nesta análise (configuração compartilhada).
    linked_pages = ("structure_page", "takeoff_page", "crosswind_page", "static_page", "drag_tab",
                    "slipstream_tab")

    def extra_form_top(self, form: QVBoxLayout) -> None:
        self.plane_card(form, "A análise usa a aeronave da Geometria como está na hora de rodar.")
        # O que é calculado junto, com atalho para onde se configura.
        c = Card("Calculado junto com esta análise")
        c.add(hint("Marque o que entra. Abrir › leva à página onde o item é configurado e onde o resultado "
                   "aparece."))
        self.payload = QCheckBox("Carga útil na decolagem")
        self.payload.setChecked(True)
        self._linked: List[Tuple[QCheckBox, str, str]] = []
        items = (
            ("Derivadas látero-direcionais (β)", "performance.analysis3d.lateral_derivatives", "static_page"),
            ("Esteira da asa no profundor (dε/dα)", "performance.analysis3d.tail_wake", "tail_wake_tab"),
            ("Autoridade e trimagem dos comandos", "performance.analysis3d.control_analysis", "control_page"),
            ("Vento de través na decolagem", "performance.analysis3d.crosswind_check", "crosswind_page"),
            ("Efeito solo na corrida", "performance.aircraft.ground_effect", "takeoff_page"),
            ("Estrutura: cargas, longarina e massa", "structure.enabled", "structure_page"),
            ("Esteira da hélice", "performance.slipstream.enabled", "slipstream_tab"),
            ("Arrasto parasita da fuselagem", "performance.drag.include_fuselage", "drag_tab"),
            ("Arrasto parasita por componente", "performance.drag.enabled", "drag_tab"),
        )
        grid = Grid(1)
        rows = QVBoxLayout()
        for label, path, target in [("Carga útil na decolagem", "", "takeoff_page")] + list(items):
            row = QHBoxLayout()
            box = self.payload if not path else QCheckBox(label)
            row.addWidget(box, 1)
            go = QPushButton("Abrir ›")
            go.clicked.connect(lambda _=False, t=target: self.app.goto(t))
            row.addWidget(go)
            rows.addLayout(row)
            if path:
                self._linked.append((box, path, target))
                box.toggled.connect(lambda on, p=path: self._linked_toggled(p, on))
        c.add_layout(rows)
        del grid
        form.addWidget(c)

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Trimagem")
        g = Grid(1)
        self.trim = g.add("Trimar a polar com", Choice({"": "(nenhum)", "auto": "(automático)"}))
        c.add_layout(g)
        c.add(hint("Cada ponto da polar sai equilibrado, com a deflexão que o equilíbrio exige já incluída no CL e "
                   "no arrasto."))
        form.addWidget(c)
        self.app.plane.changed.connect(self._trim_options)
        self._trim_options()

    def _trim_options(self) -> None:
        current = self.trim.get() or getattr(self, "_trim_wanted", "")
        names = sorted({c.name for s in self.app.plane.aircraft.surfaces for c in s.controls})
        self.trim.blockSignals(True)
        self.trim.clear()
        for value, label in [("", "(nenhum)"), ("auto", "(automático)")] + [(n, n) for n in names]:
            self.trim.addItem(label, value)
        self.trim.set(current if current in ["", "auto"] + names else "")
        self.trim.blockSignals(False)

    def _linked_toggled(self, path: str, on: bool) -> None:
        from gui_qt.forms import set_path

        if getattr(self, "_loading_links", False):
            return
        set_path(self.app.app_config, path, bool(on))
        self.app.sync_path(path, None)

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        from gui_qt.forms import get_path

        self._loading_links = True
        try:
            for box, path, _t in self._linked:
                box.setChecked(bool(get_path(config, path)))
        finally:
            self._loading_links = False
        self._trim_wanted = str(config.performance.analysis3d.trim_control or "")
        self._trim_options()
        self.trim.set(self._trim_wanted if self._trim_wanted.lower() != "auto" else "auto")

    def load_path(self, config, path: str) -> None:
        """Outra página mudou um campo compartilhado (ex.: estrutura ligada)."""
        from gui_qt.forms import get_path

        self.form_spec.load_path(config, path)
        for box, p, _t in self._linked:
            if p == path:
                self._loading_links = True
                try:
                    box.setChecked(bool(get_path(config, path)))
                finally:
                    self._loading_links = False

    def apply_to_config(self, config) -> None:
        from gui_qt.forms import set_path

        super().apply_to_config(config)
        # As caixas de "calculado junto" já gravam na configuração ao clicar
        # (e as páginas donas dos campos acompanham); não sobrescreve aqui.
        config.performance.analysis3d.trim_control = self.trim.get() or ""
        self.app.plane.apply_to_config(config)

    # -- execução -------------------------------------------------------- #
    def start(self) -> None:
        try:
            self._plane = self.app.plane.copy()
        except Exception as exc:  # noqa: BLE001
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Geometria inválida", str(exc))
            return
        self._with_payload = self.payload.isChecked()
        super().start()

    def execute(self, context):
        from pipelines.aircraft import run_aircraft

        result = run_aircraft(context, aircraft=self._plane, profiles_folder=self.folder.text() or None,
                              compute_payload=self._with_payload, generate_plots=self.generate_plots.isChecked(),
                              generate_report=self.generate_report.isChecked())
        if context.config.performance.configuration_optimizer.enabled:
            from pipelines.aircraft_optimization import run_configuration_optimization

            result = run_configuration_optimization(context, result, generate_plots=self.generate_plots.isChecked(),
                                                    generate_report=self.generate_report.isChecked())
        return result

    def rows(self, result):
        rows: List[Tuple[str, Any]] = []
        polar = getattr(result, "polar", None)
        if polar is None:
            return rows
        rows += [(k, _fmt(v)) for k, v in polar.summary().items()]
        rows += takeoff_rows(result)
        rows += [r for r in static_rows(result) if r[0].startswith(("Cn", "Cl", "Cy"))]
        tw = getattr(result, "tail_wake", None)
        if tw is not None:
            rows += [("dε/dα no profundor", f"{tw.depsilon:.3f}"), ("Eficiência do profundor", f"{tw.efficiency:.2f}")]
            rows += [("atenção", w) for w in tw.warnings]
        rows += structure_rows(result)
        rows += [("atenção", w) for w in polar.warnings]
        return rows

    def figures(self, result):
        plots = (getattr(result, "outputs", {}) or {}).get("plots") or []
        return self.figures_of(plots)


# --------------------------------------------------------------------------- #
# Páginas da análise completa
# --------------------------------------------------------------------------- #

class _AircraftLinked(PlaneInfoMixin, LinkedPage):
    source = "aircraft_tab"
    run_text = "Rodar a análise da aeronave"
    plots: Tuple[str, ...] = ()
    note = ""

    def extra_form_top(self, form: QVBoxLayout) -> None:
        self.plane_card(form, self.note)

    def figures(self, result):
        if not self.plots:
            return []
        return self.figures_of(aircraft_plots(*self.plots)(result), self._source_page())


class StructurePage(_AircraftLinked):
    attr = "structure_page"
    main_switch = "structure.enabled"
    title = "Estrutura: cargas, longarina e massa"
    pills = ("entra na análise completa",)
    plots = ("esforcos_estruturais",)
    note = ("Estes parâmetros entram na análise completa da aeronave (Polar e estabilidade). O botão roda essa "
            "análise; o resultado dela aparece aqui.")
    rows = staticmethod(structure_rows)

    sections = (
        S("Caso de projeto", [
            F("structure.enabled", "Dimensionar a longarina e estimar a massa vazia", "bool"),
            F("structure.load_factor", "Fator de carga n", tip="Quantas vezes o peso a estrutura precisa aguentar."),
            F("structure.safety_factor", "Fator de segurança"),
            F("structure.design_velocity_ms", "Velocidade de projeto [m/s]",
              tip="Zero usa a velocidade de referência da análise 3D."),
            F("structure.inertial_relief", "Descontar o peso da própria asa da flexão", "bool"),
            F("structure.use_estimated_mass", "Usar a massa estimada na carga útil, no lugar da informada", "bool"),
        ], switch="structure.enabled"),
        S("Dimensões disponíveis [mm]", [
            F("structure.spar.diameters_mm", "Diâmetros de tubo", "list"),
            F("structure.spar.walls_mm", "Espessuras de parede", "list"),
            F("structure.spar.widths_mm", "Larguras (elíptico, caixa, barra)", "list"),
            F("structure.spar.heights_mm", "Alturas (elíptico, caixa, barra)", "list"),
            F("structure.spar.cap_thicknesses_mm", "Espessuras de mesa (caixa)", "list"),
            F("structure.spar.web_thicknesses_mm", "Espessuras de alma (caixa)", "list"),
        ], note="O que a equipe consegue comprar ou laminar, separado por vírgula. A busca só considera estas "
                "combinações."),
        S("Limites de projeto", [
            F("structure.criteria.max_tip_deflection_fraction", "Flecha máxima / (b/2)",
              tip="0,05 = a ponta pode subir 5 % da semi-envergadura."),
            F("structure.criteria.max_tip_twist_deg", "Torção máxima da ponta [°]"),
            F("structure.criteria.min_margin", "Margem mínima", tip="0,2 exige 20 % de folga na resistência."),
            F("structure.criteria.thickness_ratio", "Espessura do perfil t/c"),
            F("structure.criteria.usable_thickness", "Fração da espessura utilizável"),
        ]),
        S("Revestimento, nervuras e demais itens: só massa", [
            F("structure.mass.skin_mass_per_area", "Revestimento [kg/m² molhado]"),
            F("structure.mass.ribs_per_meter", "Nervuras por metro"),
            F("structure.mass.rib_mass_per_area", "Material de nervura [kg/m²]"),
            F("structure.mass.tail_mass_per_area", "Empenagens [kg/m²]"),
            F("structure.mass.fuselage_mass_per_length", "Fuselagem [kg/m]"),
            F("structure.mass.contingency", "Contingência", tip="Margem sobre o total: cola, fita, reforço local."),
        ], note="Nada aqui é dimensionado: são massas por área ou por metro, só para somar a massa vazia. Itens "
                "pesados (motor, bateria, servos, trem) ficam em structure.mass.fixed_items no projeto."),
    )

    SPAR_KINDS = {"tube": "Tubo circular", "elliptic": "Tubo elíptico", "box": "Caixa / perfil C",
                  "rod": "Barra maciça"}

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Longarina: seções e materiais")
        c.add(hint("A viga que segura a flexão. O programa escolhe a peça mais leve do catálogo que aguenta as "
                   "cargas e informa as margens."))
        row = QHBoxLayout()
        self.kinds: Dict[str, QCheckBox] = {}
        for key, label in self.SPAR_KINDS.items():
            box = QCheckBox(label)
            box.toggled.connect(self._kinds_changed)
            self.kinds[key] = box
            row.addWidget(box)
        row.addStretch(1)
        c.add_layout(row)
        g = Grid(1)
        self.material = g.add("Material principal", Choice({}))
        self.web_material = g.add("Material da alma", Choice({}))
        c.add_layout(g)
        self.material_info = hint("")
        c.add(self.material_info)
        self.material.currentIndexChanged.connect(self._material_info)
        self.web_material.currentIndexChanged.connect(self._material_info)
        form.insertWidget(form.indexOf(self.form_spec.cards[0]) + 1, c)

    def _catalog(self):
        from structure.materials import MATERIALS, resolve_catalog

        try:
            return resolve_catalog(self.app.app_config.structure.custom_materials)
        except ValueError:
            return dict(MATERIALS)

    def _material_info(self, *_):
        from structure.materials import get_material, summary_line

        cat = self._catalog()
        lines = []
        for label, box in (("principal", self.material), ("alma", self.web_material)):
            try:
                m = get_material(box.get(), cat)
                lines.append(f"{label}: {m.name}: {summary_line(m)}")
            except KeyError:
                pass
        self.material_info.setText("\n".join(lines))

    def _kinds_changed(self, *_):
        chosen = {k for k, b in self.kinds.items() if b.isChecked()}
        used = {"structure.spar.diameters_mm": "tube" in chosen,
                "structure.spar.walls_mm": bool(chosen & {"tube", "elliptic"}),
                "structure.spar.widths_mm": bool(chosen & {"elliptic", "box", "rod"}),
                "structure.spar.heights_mm": bool(chosen & {"elliptic", "box", "rod"}),
                "structure.spar.cap_thicknesses_mm": "box" in chosen,
                "structure.spar.web_thicknesses_mm": "box" in chosen}
        for path, on in used.items():
            self.form_spec.widget(path).setEnabled(on)
        self.web_material.setEnabled("box" in chosen)

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        names = sorted(self._catalog())
        for box, value in ((self.material, config.structure.spar.material),
                           (self.web_material, config.structure.spar.web_material)):
            box.blockSignals(True)
            box.clear()
            for n in names:
                box.addItem(n, n)
            box.set(value)
            box.blockSignals(False)
        for k, b in self.kinds.items():
            b.blockSignals(True)
            b.setChecked(k in config.structure.spar.kinds)
            b.blockSignals(False)
        self._kinds_changed()
        self._material_info()

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        chosen = [k for k, b in self.kinds.items() if b.isChecked()]
        if chosen:
            config.structure.spar.kinds = chosen
        if self.material.get():
            config.structure.spar.material = self.material.get()
        if self.web_material.get():
            config.structure.spar.web_material = self.web_material.get()


PROPULSION = {"quadratic": "1 · quadrático (só a tração estática)", "table": "2 · tabela medida em bancada",
              "electric": "3 · eletromecânico (motor, hélice e bateria)"}


class TakeoffPage(_AircraftLinked):
    attr = "takeoff_page"
    title = "Decolagem: pista, atmosfera e propulsão"
    pills = ("entra na análise completa", "mesmos campos de Carga útil")
    note = ("Estes parâmetros entram na análise completa (com 'Carga útil na decolagem' marcada) e são os mesmos "
            "de Missão › Carga útil.")
    rows = staticmethod(takeoff_rows)
    plots = ("decolagem_corrida",)
    INCH = 1.0 / 0.0254

    def start(self) -> None:
        # Sem 'Carga útil na decolagem' a análise completa não simula a decolagem.
        src = self._source_page()
        box = getattr(src, "payload", None)
        if box is not None and not box.isChecked():
            box.setChecked(True)
        super().start()

    sections = (
        S("Pista e atmosfera", [
            F("performance.mission.runway_length_m", "Pista disponível [m]"),
            F("performance.mission.safety_margin_m", "Margem descontada [m]"),
            F("performance.mission.altitude_m", "Altitude [m]"),
            F("performance.mission.temperature_offset_c", "Desvio de temperatura [°C]",
              tip="Dia quente reduz a densidade e alonga a corrida."),
            F("performance.mission.headwind_ms", "Vento de proa [m/s]"),
            F("performance.mission.crosswind_ms", "Vento de través [m/s]",
              tip="Perpendicular à pista: vira derrapagem na corrida. Zero desliga."),
            F("performance.mission.obstacle_height_m", "Obstáculo a transpor [m]", minimum=0.0,
              tip="Altura a alcançar dentro da pista. Zero exige só a rotação."),
            F("performance.aircraft.rolling_friction", "Atrito de rolamento",
              tip="Grama alta 0,08 · grama baixa 0,05 · asfalto 0,03."),
            F("performance.aircraft.wing_height_m", "Altura da asa no solo [m]"),
            F("performance.aircraft.ground_alpha_deg", "Atitude na corrida [°]"),
            F("performance.aircraft.max_pitch_deg", "Atitude máxima na rotação [°]"),
            F("performance.aircraft.pitch_rate_deg_s", "Taxa de rotação [°/s]"),
            F("performance.aircraft.ground_effect", "Resolver a aeronave em efeito solo (método das imagens)", "bool"),
        ], note="Com efeito solo, a aeronave é espelhada abaixo do chão e resolvida junto: mais sustentação para o "
                "mesmo ângulo. Custa uma segunda varredura de α."),
        S("Conjunto motor-hélice", [
            F("performance.propulsion.model", "Como a tração é calculada", "choice", options=PROPULSION),
            F("performance.propulsion.installed_efficiency", "Fator de instalação (modelos 1 e 2)"),
            F("performance.propulsion.flight_factor", "Tração real / prevista, medida em voo",
              tip="Preenchido pela página Voo real. Multiplica a tração de qualquer modelo; 1 = sem calibração."),
        ]),
        S("1 · Quadrático", [
            F("performance.propulsion.static_thrust_n", "Tração estática T₀ [N]"),
            F("performance.propulsion.zero_thrust_speed_ms", "Velocidade de tração nula [m/s]",
              tip="Onde a hélice deixa de tracionar: ~ passo × rotação."),
        ], note="T(V) = T₀·[1 − (V/V₀)²]. O mais simples e o menos fiel."),
        S("2 · Tabela de bancada", [
            F("performance.propulsion.thrust_curve_csv", "CSV com colunas V e T", "file",
              file_filter="CSV (*.csv *.txt)"),
        ], note="Fora da faixa medida o valor da extremidade é mantido, nunca extrapolado."),
        S("3 · Eletromecânico", [
            F("performance.propulsion.motor.kv", "Kv [RPM/V]"),
            F("performance.propulsion.motor.internal_resistance_ohm", "Resistência do motor [Ω]"),
            F("performance.propulsion.motor.no_load_current_a", "Corrente a vazio [A]"),
            F("performance.propulsion.motor.power_limit_w", "Limite de potência [W]",
              tip="Restrição de regulamento; zero desativa."),
            F("performance.propulsion.propeller.diameter_m", "Diâmetro da hélice [pol]", scale=1.0 / 0.0254),
            F("performance.propulsion.propeller.pitch_m", "Passo da hélice [pol]", scale=1.0 / 0.0254),
            F("performance.propulsion.propeller.static_thrust_n", "Tração medida na bancada [N]",
              tip="Da hélice isolada; calibra o modelo. Zero desativa."),
            F("performance.propulsion.propeller.static_rpm", "Rotação medida junto [RPM]"),
            F("performance.propulsion.propeller.installed_efficiency", "Fator de instalação da hélice"),
            F("performance.propulsion.propeller.coefficients", "Curvas CT/CP da hélice", "choice",
              options={"linear": "linear", "bemt": "BEMT (elemento de pá)", "apc": "tabela PER3 da APC"},
              tip="Detalhes e comparação em Desempenho › Hélice (BEMT / APC)."),
            F("performance.propulsion.propeller.apc_file", "Arquivo PER3 da APC", "file",
              file_filter="APC PER3 (*.dat *.txt);;Todos (*.*)"),
            F("performance.propulsion.battery.cells", "Células (S)", "int", minimum=1),
            F("performance.propulsion.battery.capacity_mah", "Capacidade [mAh]"),
            F("performance.propulsion.battery.internal_resistance_ohm", "Resistência da bateria [Ω]"),
        ], note="A rotação sai do cruzamento dos torques do motor e da hélice. O limite de potência age como "
                "acelerador; é o único modelo que o respeita."),
        S("Critérios de decolagem", [
            F("performance.mission.rotation_margin", "V_rotação / V_estol"),
            F("performance.mission.climb_speed_factor", "V_subida / V_estol"),
            F("performance.mission.min_climb_rate_ms", "Razão de subida mínima [m/s]"),
            F("performance.mission.max_payload_kg", "Teto da busca [kg]"),
        ], note="Área, envergadura, massa vazia e CLmax saem da aeronave modelada."),
    )

    def extra_form(self, form: QVBoxLayout) -> None:
        self.air = hint("")
        form.addWidget(self.air)
        w = self.form_spec.widget("performance.propulsion.model")
        w.currentIndexChanged.connect(self._model_changed)
        for p in ("performance.mission.altitude_m", "performance.mission.temperature_offset_c",
                  "performance.aircraft.wing_height_m"):
            self.form_spec.widget(p).editingFinished.connect(self._air_info)
        self.form_spec.widget("performance.aircraft.ground_effect").toggled.connect(self._air_info)

    def _model_changed(self, *_):
        model = self.form_spec.widget("performance.propulsion.model").get()
        titles = {"quadratic": "1 · Quadrático", "table": "2 · Tabela de bancada", "electric": "3 · Eletromecânico"}
        for card in self.form_spec.cards:
            for key, title in titles.items():
                if card._title == title:
                    card.body.setEnabled(model == key)
        self.form_spec.widget("performance.propulsion.installed_efficiency").setEnabled(model in ("quadratic",
                                                                                                    "table"))

    def _air_info(self, *_):
        from performance.atmosphere import air_density

        alt = self.form_spec.widget("performance.mission.altitude_m").get(0.0) or 0.0
        dt = self.form_spec.widget("performance.mission.temperature_offset_c").get(0.0) or 0.0
        try:
            rho = air_density(alt, dt)
        except ValueError:
            self.air.setText("Altitude fora da faixa modelada.")
            return
        text = f"ρ = {rho:.4f} kg/m³ ({(rho / 1.225 - 1) * 100:+.1f} % do ISA ao nível do mar)"
        h = self.form_spec.widget("performance.aircraft.wing_height_m").get(0.0) or 0.0
        try:
            b = self.app.plane.aircraft.reference_span
            if h > 0 and b > 0 and self.form_spec.widget("performance.aircraft.ground_effect").isChecked():
                text += f" · h/b = {h / b:.3f}"
        except Exception:  # noqa: BLE001
            pass
        self.air.setText(text)

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self._model_changed()
        self._air_info()


class StaticPage(_AircraftLinked):
    attr = "static_page"
    title = "Estabilidade estática"
    pills = ("sai da análise completa",)
    plots = ("polar_3d", "derrapagem", "trimagem")
    note = ("Calculado pela análise completa: margem estática, ponto neutro, equilíbrio e derivadas "
            "látero-direcionais.")
    rows = staticmethod(static_rows)
    sections = (
        S("O que entra", [
            F("performance.analysis3d.lateral_derivatives", "Derivadas látero-direcionais (varredura em β)", "bool"),
            F("performance.analysis3d.beta_max_deg", "β máximo [°]"),
            F("performance.analysis3d.beta_step_deg", "Passo em β [°]"),
        ], note="A margem estática sai da própria polar. O CG é o da Geometria."),
    )


class CrosswindPage(_AircraftLinked):
    attr = "crosswind_page"
    main_switch = "performance.analysis3d.crosswind_check"
    title = "Ventos laterais"
    pills = ("sai da análise completa",)
    plots = ("derrapagem",)
    note = ("Derivadas em β (Cnβ, Clβ, Cyβ) e a derrapagem na corrida com o vento de través. Os campos são os "
            "mesmos de Decolagem e de Polar e estabilidade.")
    rows = staticmethod(crosswind_rows)
    sections = (
        S("Vento lateral", [
            F("performance.analysis3d.lateral_derivatives", "Derivadas látero-direcionais (varredura em β)", "bool"),
            F("performance.analysis3d.crosswind_check", "Derrapagem com vento de través na decolagem", "bool"),
            F("performance.mission.crosswind_ms", "Vento de través [m/s]"),
            F("performance.analysis3d.beta_max_deg", "β máximo [°]"),
            F("performance.analysis3d.beta_step_deg", "Passo em β [°]"),
        ]),
    )

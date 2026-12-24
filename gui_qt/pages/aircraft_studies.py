"""Estudos da aeronave 3D (interface PySide6): convergência do VLM, XFLR5/AVL,
aeroelasticidade, hélice (BEMT/APC), otimização com Pareto, robustez e CG,
vista 3D com exportação e CFD 3D.

Todas usam a aeronave da Geometria e, quando precisam, a última análise
completa (Polar e estabilidade), que é rodada antes se a geometria mudou.
"""

from __future__ import annotations

import math
from typing import Any, List, Tuple

import numpy as np
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from gui_qt.forms import F, S
from gui_qt.pages.aero_extras import AircraftToolPage, _fmt
from gui_qt.widgets import Card, TextField, hint

ST = "performance.studies3d."
OPT = "performance.configuration_optimizer."


class _Study(AircraftToolPage):
    """Base: resumo + observações + falhas, figuras ao vivo."""

    def summary_rows(self, result) -> List[Tuple[str, Any]]:
        r = getattr(result, "result", None)
        if r is None:
            return []
        rows = [(k, _fmt(v)) for k, v in r.summary().items()]
        for key in ("report", "exports"):
            for p in (getattr(result, "outputs", {}) or {}).get(key, []) or []:
                rows.append((f"arquivo ({key})", str(p)))
        return rows


# --------------------------------------------------------------------------- #
class VLMConvergencePage(_Study):
    attr = "vlm_conv_tab"
    title = "Convergência de malha do VLM"
    pills = ("3 densidades de painéis", "GCI de Roache")
    run_text = "Rodar a convergência"
    uses_folder = False
    note = ("Resolve a aeronave com a malha atual dividida e multiplicada pela razão de refino (painéis na "
            "envergadura e na corda) e mostra quanto CL, CDi, Cm, CLα e o ponto neutro ainda mudam, com o GCI "
            "da malha fina. É o VLM linear: a parte viscosa vem das polares 2D e não depende do refino.")
    figure_names = {"vlm_convergencia": "Convergência"}
    sections = (
        S("Estudo", [
            F(ST + "vlm_alpha", "α de referência [°]"),
            F(ST + "vlm_ratio", "Razão de refino", tip="2 = metade, atual e o dobro dos painéis em cada direção."),
            F("performance.analysis3d.fuselage_vlm", "Fuselagem no VLM", "bool"),
            F("performance.analysis3d.wake_relax", "Alinhamento da esteira [iterações]", "int", minimum=0),
        ]),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_vlm_convergence

        return run_vlm_convergence(context, self._plane, generate_report=self.generate_report.isChecked())

    def summary_rows(self, result):
        rows = super().summary_rows(result)
        rows += [(f"malha {r['malha']}", f"{r['painéis']} painéis · CL {r['CL']} · CDi {r['CDi']} · Cm {r['Cm']}")
                 for r in result.result.rows()]
        return rows


# --------------------------------------------------------------------------- #
class XflrPage(_Study):
    attr = "xflr_tab"
    title = "XFLR5 e AVL"
    pills = ("polar do XFLR5 sobreposta", "exporta .avl e .xml")
    run_text = "Comparar e exportar"
    note = ("Sobrepõe à polar 3D do programa as polares de avião exportadas pelo XFLR5 (Polars › Export, .txt ou "
            ".csv) e grava a geometria em .avl (AVL) e .xml (plano do XFLR5) para conferir nos dois.")
    figure_names = {"comparacao_xflr5": "Programa × XFLR5"}

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Polares do XFLR5")
        self.files = TextField("")
        self.files.setPlaceholderText("arquivos separados por ;")
        c.add(self.files)
        row = QHBoxLayout()
        add = QPushButton("Adicionar…")
        add.clicked.connect(self._add)
        clear = QPushButton("Limpar")
        clear.clicked.connect(lambda: self.files.set(""))
        row.addWidget(add)
        row.addWidget(clear)
        row.addStretch(1)
        c.add_layout(row)
        c.add(hint("Qualquer tabela com cabeçalho alpha … CL … CD … Cm serve (XFLR5, AVL, túnel)."))
        form.addWidget(c)

    def _add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Polares do XFLR5", "", "Polares (*.txt *.csv *.dat);;Todos (*.*)")
        if paths:
            cur = [p for p in self.files.get("").split(";") if p.strip()]
            self.files.set(";".join(cur + paths))

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self.files.set(";".join(config.performance.studies3d.xflr_files))

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        config.performance.studies3d.xflr_files = [p.strip() for p in self.files.get("").split(";") if p.strip()]

    def capture_params(self) -> None:
        self._files = [p.strip() for p in self.files.get("").split(";") if p.strip()]

    def execute(self, context):
        from pipelines.aircraft_studies import run_xflr5_compare

        return run_xflr5_compare(context, self._plane, self._files, self._folder, base=self._base,
                                 generate_report=self.generate_report.isChecked())


# --------------------------------------------------------------------------- #
class AeroelasticPage(_Study):
    attr = "aeroelastic_tab"
    title = "Aeroelasticidade e flutter"
    pills = ("VLM ↔ viga (flexão e torção)", "divergência torcional")
    run_text = "Rodar o laço aeroelástico"
    note = ("A carga do VLM flexiona e torce a asa (viga engastada); a torção elástica e a flexão de um eixo "
            "enflechado mudam o ângulo de cada faixa, e o VLM roda de novo até parar de mudar, com o CL total "
            "mantido em n·W. A divergência torcional sai do autovalor do sistema linear. O flutter usa os modos "
            "de flexão e torção da mesma viga com a aerodinâmica não estacionária de Theodorsen (método p-k).")
    figure_names = {"aeroelasticidade": "Carga, torção e flecha", "flutter": "Flutter (V-g, V-f)"}
    sections = (
        S("Condição", [
            F(ST + "ae_speed_ms", "Velocidade [m/s] (0 = cruzeiro)"),
            F(ST + "ae_load_factor", "Fator de carga n"),
            F(ST + "ae_mass_kg", "Massa [kg] (0 = vazia + carga útil)"),
        ]),
        S("Rigidez da asa", [
            F(ST + "ae_ei_root", "EI na raiz [N·m²] (0 = Estrutura)",
              tip="Zero usa a longarina dimensionada na página Estrutura (ou o candidato médio do catálogo)."),
            F(ST + "ae_gj_root", "GJ na raiz [N·m²] (0 = Estrutura)"),
            F(ST + "ae_exponent", "Expoente com a corda", tip="EI, GJ ∝ (c/c_raiz)^expoente. 3: seção que "
                                                                 "escala com a espessura do perfil. Com a "
                                                                 "longarina da Estrutura vale 0 (seção prismática)."),
            F(ST + "ae_elastic_axis", "Eixo elástico [fração da corda]",
              tip="Atrás de 1/4 da corda a sustentação torce a asa a cabrar (wash-in) e pode divergir."),
            F(ST + "ae_section_cm", "Cm0 do perfil"),
            F(ST + "ae_wing_mass_kg", "Massa da asa [kg] (0 = 15 % da vazia no flutter)"),
        ]),
        S("Flutter (flexão-torção)", [
            F(ST + "fl_enabled", "Calcular o flutter (p-k, Theodorsen)", "bool"),
            F(ST + "fl_cg_chord", "CG da seção [fração da corda]",
              tip="Atrás do eixo elástico, flexão e torção se acoplam e aparece o flutter. Massa no bordo de ataque "
                  "adianta o CG e afasta o flutter."),
            F(ST + "fl_gyration", "Raio de giração [semicordas]", tip="Em torno do eixo elástico; 0,5 é típico."),
            F(ST + "fl_v_max", "Velocidade máxima da varredura [m/s] (0 = 2,5×VD)"),
            F(ST + "fl_n_bending", "Modos de flexão (viga por elementos finitos)", "int", minimum=1),
            F(ST + "fl_n_torsion", "Modos de torção", "int", minimum=1),
        ], collapsible=True, open=True),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_aeroelastic

        return run_aeroelastic(context, self._plane, self._folder, base=self._base,
                               generate_report=self.generate_report.isChecked())


# --------------------------------------------------------------------------- #
COEFFS = {"linear": "linear", "bemt": "BEMT", "apc": "APC (PER3)"}
SECTION_POLARS = {"generic": "perfil genérico (com Reynolds)", "neuralfoil": "NeuralFoil", "xfoil": "XFOIL"}


class PropellerPage(_Study):
    attr = "propeller_tab"
    title = "Hélice: BEMT e dados da APC"
    pills = ("CT, CP, η × J", "tração e torque")
    run_text = "Calcular a hélice"
    uses_folder = False
    note = ("Elemento de pá com quantidade de movimento e perdas de Prandtl, na pá genérica de hélice elétrica "
            "ou na tabela da pá, com polares do perfil por Reynolds (NeuralFoil/XFOIL), comparada à forma linear e, se houver, à tabela PER3 da APC. A forma escolhida "
            "entra no modelo eletromecânico (Decolagem › 3) e daí na corrida, na esteira da hélice e no torque.")
    figure_names = {"helice_coeficientes": "Coeficientes", "helice_tracao_torque": "Tração e torque",
                    "helice_pa": "Ao longo da pá"}
    sections = (
        S("Hélice", [
            F("performance.propulsion.propeller.diameter_m", "Diâmetro [pol]", scale=1.0 / 0.0254),
            F("performance.propulsion.propeller.pitch_m", "Passo [pol]", scale=1.0 / 0.0254),
            F("performance.propulsion.propeller.blades", "Pás", "int", minimum=1),
            F("performance.propulsion.propeller.chord_scale", "Fator de corda da pá (BEMT)"),
            F("performance.propulsion.propeller.static_rpm", "Rotação de referência [RPM] (0 = 8000)"),
            F("performance.propulsion.propeller.coefficients", "Forma das curvas no modelo eletromecânico", "choice",
              options=COEFFS),
            F("performance.propulsion.propeller.apc_file", "Arquivo PER3 da APC", "file",
              file_filter="APC PER3 (*.dat *.txt);;Todos (*.*)"),
        ], note="A APC publica os PER3_*.dat de cada hélice no site dela. O nível continua calibrado pela tração "
                "de bancada, se informada."),
        S("Pá e perfil (BEMT detalhada)", [
            F("performance.propulsion.propeller.blade_file", "Tabela da pá (r/R, c/R, β°)", "file",
              file_filter="Tabela (*.txt *.csv *.dat);;Todos (*.*)",
              tip="Três colunas; r e c dimensionais também servem (divididos pelo raio da ponta). "
                  "Com a tabela, o passo e o fator de corda acima não entram na BEMT detalhada."),
            F("performance.propulsion.propeller.blade_airfoil", "Perfil da pá (NACA ou .dat)", "text",
              tip="Ex.: 4412, ou o nome/caminho de um .dat."),
            F("performance.propulsion.propeller.section_polars", "Polares das seções", "choice",
              options=SECTION_POLARS),
        ], note="Cada elemento usa as polares no Reynolds dele (4 Reynolds em volta do de 75 % do raio). "
                "A curva detalhada aparece junto da genérica; a escolhida em 'Forma das curvas' usa a detalhada."),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_propeller

        return run_propeller(context, generate_report=self.generate_report.isChecked())

    def start(self) -> None:
        self._plane = None
        self._base = None
        self._folder = None
        self.capture_params()
        from gui_qt.pages.spec import SpecPage

        SpecPage.start(self)


# --------------------------------------------------------------------------- #
OBJECTIVES = {"payload": "carga útil", "efficiency": "CL/CD máximo", "score": "pontuação (expressão)"}


class ParetoPage(_Study):
    attr = "pareto_tab"
    title = "Otimização: pontuação e frente de Pareto"
    pills = ("evolução diferencial · NSGA-II", "carga × margem × envergadura")
    run_text = "Otimizar a configuração"
    note = ("Busca torções, cordas, envergadura e incidência do profundor, ou a asa inteira de uma vez: torção, "
            "enflechamento, CG e elevon juntos. O objetivo pode ser a carga útil, o "
            "CL/CD ou a pontuação da competição escrita como expressão; todas as avaliações ficam guardadas e "
            "formam a frente de Pareto carga útil × margem estática × envergadura.")
    figure_names = {"pareto": "Busca e frente de Pareto"}
    sections = (
        S("Objetivo", [
            F(OPT + "objective", "Maximizar", "choice", options=OBJECTIVES),
            F(OPT + "score_expression", "Pontuação", "text", wide=True,
              tip="Variáveis: carga, vazia, total, envergadura, area, margem, clmax, ld, estol, v_estol. "
                  "Ex.: 10*carga + 5*carga/vazia - (3 if envergadura > 2.5 else 0)."),
            F(OPT + "pareto", "Guardar as avaliações e montar a frente de Pareto", "bool"),
            F(OPT + "algorithm", "Algoritmo", "choice",
              options={"de": "evolução diferencial", "nsga2": "NSGA-II (multiobjetivo)"},
              tip="O NSGA-II espalha a população pela frente de Pareto em vez de convergir num ponto só; o "
                  "resultado entregue continua sendo o de melhor mérito viável."),
        ]),
        S("Variáveis e restrições", [
            F(OPT + "optimize_twist", "Torções", "bool"),
            F(OPT + "optimize_chord", "Cordas", "bool"),
            F(OPT + "optimize_span", "Envergadura", "bool"),
            F(OPT + "optimize_elevator", "Incidência do profundor", "bool"),
            F(OPT + "optimize_washout", "Torção linear até a ponta (com Torções desligado)", "bool"),
            F(OPT + "optimize_sweep", "Enflechamento", "bool"),
            F(OPT + "optimize_cg", "Posição do CG", "bool"),
            F(OPT + "optimize_elevon", "Onde o elevon ou aileron começa", "bool"),
            F(OPT + "washout_range", "Torção a mais na ponta, de e até [°]", "list"),
            F(OPT + "sweep_change_deg", "Enflechamento: mudança máxima, ± [°]"),
            F(OPT + "cg_shift_m", "CG: mudança máxima, ± [mm]", scale=1000.0),
            F(OPT + "max_span_m", "Envergadura máxima [m]"),
            F(OPT + "max_area_m2", "Área máxima [m²] (0 = livre)"),
            F(OPT + "min_static_margin", "Margem estática mínima"),
            F(OPT + "max_static_margin", "Margem estática máxima"),
            F(OPT + "max_stall_position", "Início do estol até [fração de b/2]"),
            F(OPT + "require_trim", "Exigir trimagem até o estol", "bool",
              tip="Cada candidato voa equilibrado pelo profundor ou elevon; quem fica sem curso antes do estol perde."),
            F(OPT + "require_roll", "Exigir rolamento", "bool",
              tip="Tempo para 30° na aproximação, com a carga do candidato, até o máximo de Desempenho em voo."),
            F(OPT + "update_mass", "Pesar cada candidato", "bool",
              tip="Massa vazia (e CG, se ele não for variável) mudam com a área e a forma, pelas massas por m² de "
                  "Estrutura. Desligado, asa maior sai de graça."),
            F(OPT + "check_rotation", "Exigir que rode na decolagem", "bool",
              tip="Com a carga útil do candidato e o profundor no curso, a aceleração em arfagem em V_R tem de "
                  "passar do mínimo (o mesmo do dimensionamento dos comandos)."),
        ]),
        S("Busca", [
            F(OPT + "max_iterations", "Gerações", "int", minimum=1),
            F(OPT + "population", "Multiplicador da população", "int", minimum=1),
            F(OPT + "alpha_step", "Passo de α na busca [°]"),
            F(OPT + "fast_search", "Busca rápida", "bool",
              tip="Malha leve e sem efeito solo durante a busca. O vencedor e a aeronave atual são comparados no fim com a "
                  "análise completa."),
            F(OPT + "surrogate", "Pré-triagem por modelo substituto", "bool",
              tip="Um RBF ajustado às avaliações já feitas descarta, sem rodar o VLM, os candidatos que ficam "
                  "claramente piores que a mediana mesmo com o erro do modelo a favor."),
            F(OPT + "workers", "Processos em paralelo (0 = automático)", "int", minimum=0,
              tip="Cada candidato roda num processo; 0 usa o número de núcleos menos um."),
        ], collapsible=True, open=False),
    )

    def extra_form_top(self, form: QVBoxLayout) -> None:
        super().extra_form_top(form)
        c = Card("Asa voadora")
        c.add(hint("Marca de uma vez torção, enflechamento, CG e elevon, exige trimagem, rotação, rolamento e estol bom, e liga a "
                   "busca rápida. Confira os limites abaixo antes de rodar."))
        row = QHBoxLayout()
        b = QPushButton("Preparar: asa inteira de uma vez")
        b.clicked.connect(self._whole_wing)
        row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        form.addWidget(c)

    def _whole_wing(self) -> None:
        cfg = self.app.app_config
        self.apply_to_config(cfg)
        o = cfg.performance.configuration_optimizer
        o.optimize_twist = o.optimize_chord = o.optimize_span = o.optimize_elevator = False
        o.optimize_washout = o.optimize_sweep = o.optimize_cg = o.optimize_elevon = True
        o.require_trim = o.check_rotation = o.require_roll = o.update_mass = True
        o.fast_search = o.surrogate = True
        o.max_iterations, o.population = 12, 6
        self.load_from_config(cfg)
        self.app.set_status("Otimização preparada para a asa inteira: confira os limites e rode.")

    def extra_form(self, form: QVBoxLayout) -> None:
        c = Card("Resultado")
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Levar a configuração otimizada para a Geometria")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply)
        row.addWidget(self.apply_btn)
        row.addStretch(1)
        c.add_layout(row)
        form.addWidget(c)

    def execute(self, context):
        from pipelines.aircraft_studies import run_pareto

        return run_pareto(context, self._plane, self._folder, base=self._base,
                          generate_report=self.generate_report.isChecked())

    def on_success(self, result) -> None:
        super().on_success(result)
        self.apply_btn.setEnabled(getattr(getattr(result, "result", None), "outcome", None) is not None
                                  and result.result.outcome.aircraft is not None)

    def _apply(self) -> None:
        r = getattr(self, "last_result", None)
        plane = getattr(getattr(getattr(r, "result", None), "outcome", None), "aircraft", None)
        if plane is None:
            return
        plane = plane.__class__.from_dict(plane.to_dict())
        kinds = {v.kind for v in r.result.outcome.variables}
        if getattr(r.result, "mass_updated", False):
            self.app.plane.set(plane)       # a busca já pesou a geometria nova
            note = f"Massa vazia {plane.empty_mass_kg:.3f} kg, CG x {1000 * plane.cg_x:.1f} mm.".replace(".", ",", 2)
        else:
            note = self.app.plane.apply_design(plane, self.app.app_config, getattr(r, "base", None), "cg" not in kinds)
        self.app.set_status(f"Configuração otimizada na Geometria. {note}")

    def summary_rows(self, result):
        rows = super().summary_rows(result)
        o = result.result.outcome
        rows += [(f"  {r['variavel']}", f"{r['inicial']} → {r['otimizado']}") for r in o.comparison_rows()]
        for k, r in enumerate(o.pareto_rows()[:12]):
            rows.append((f"Pareto {k + 1}", f"carga {r.get('carga'):.3f} kg · margem {100 * r.get('margem'):.1f} % · "
                                            f"b {r.get('envergadura'):.3f} m · mérito {r.get('merito'):.4g}"))
        return rows


# --------------------------------------------------------------------------- #
class RobustPage(_Study):
    attr = "robust_tab"
    title = "Robustez e limites do CG"
    pills = ("Monte Carlo", "diagrama de CG")
    run_text = "Rodar Monte Carlo e limites"
    note = ("Sorteia CG, massa vazia, CD0 e o CL dos perfis e mostra a dispersão da margem estática, da carga "
            "útil, do estol e do CL/CD. O diagrama junta o limite dianteiro (autoridade do profundor na rotação, "
            "de Desempenho em voo), o traseiro (margem mínima) e o passeio do CG do Peso e balanceamento.")
    figure_names = {"robustez_monte_carlo": "Monte Carlo", "limites_cg": "Limites do CG"}
    sections = (
        S("Incertezas (1σ)", [
            F(ST + "mc_sigma_cg", "CG [mm]", scale=1000.0),
            F(ST + "mc_sigma_mass", "Massa vazia [g]", scale=1000.0),
            F(ST + "mc_sigma_cd0", "CD0"),
            F(ST + "mc_sigma_cl", "CL dos perfis [%]", scale=100.0),
        ]),
        S("Amostragem", [
            F(ST + "mc_samples", "Amostras", "int", minimum=10),
            F(ST + "mc_payload", "Recalcular a carga útil em cada amostra", "bool",
              tip="A mesma corrida de decolagem da análise completa (alguns segundos por 100 amostras)."),
            F(ST + "mc_target_kg", "Carga útil alvo [kg] (0 = sem)"),
            F(ST + "mc_seed", "Semente", "int"),
            F(ST + "mc_vlm", "Trim pelo VLM em cada amostra", "bool",
              tip="α e profundor de trim no CG e na massa da amostra, carga na empenagem horizontal e CL/CD "
                  "trimado (na velocidade do VLM, em Polar e estabilidade)."),
            F(ST + "mc_sigma_tail_inc", "σ incidência do profundor [°]",
              tip="Erro de montagem; entra como deflexão fixa do profundor no trim."),
            F("performance.flight.min_static_margin", "Margem estática mínima"),
        ]),
    )

    def capture_params(self) -> None:
        fl = self.app.pages.get("flight_tab")
        self._flight = getattr(fl, "last_result", None)

    def execute(self, context):
        from pipelines.aircraft_studies import run_robustness
        from pipelines.flight import same_geometry

        flight = self._flight if self._flight is not None and same_geometry(self._plane, getattr(
            self._flight, "aircraft", None)) else None
        return run_robustness(context, self._plane, self._folder, base=self._base, flight=flight,
                              generate_report=self.generate_report.isChecked())


# --------------------------------------------------------------------------- #
COLORS = {"dcp": "ΔCp dos painéis", "cl": "cl local da faixa", "nenhum": "só a geometria"}


def place_3d(fig, ax, mappable, label: str) -> None:
    """Vista 3D na área toda. O layout automático reservava a margem dos rótulos
    como num gráfico 2D: a aeronave ficava pequena, à direita, com "x [m]" cortado."""
    fig.set_layout_engine("none")
    ax.set_position([0.02, 0.09, 0.84 if mappable is not None else 0.96, 0.81])
    if mappable is not None:
        fig.colorbar(mappable, cax=fig.add_axes([0.90, 0.20, 0.018, 0.55]), label=label)


class View3DPage(_Study):
    attr = "view3d_tab"
    title = "Vista 3D e exportação"
    pills = ("painéis coloridos · CG · PN · esteira", "STL · DXF · AVL")
    run_text = "Montar a vista e exportar"
    note = ("Vista 3D girável (arraste com o mouse) dos painéis do VLM coloridos pela carga, com CG, ponto "
            "neutro e a esteira alinhada. Exporta STL (perfis reais, em mm) e DXF com a planta e as nervuras "
            "(com o furo da longarina) para corte.")
    sections = (
        S("Vista", [
            F(ST + "view_alpha", "α [°]"),
            F(ST + "view_color", "Cor", "choice", options=COLORS),
            F(ST + "view_wake", "Mostrar a esteira (alinhada)", "bool"),
        ]),
        S("Exportação", [
            F(ST + "stl_fuselage", "STL com a fuselagem equivalente", "bool"),
            F(ST + "dxf_ribs", "Nervuras por superfície (0 = só as seções)", "int", minimum=0),
            F(ST + "dxf_spar_x", "Longarina na corda [fração]"),
            F(ST + "dxf_spar_w_mm", "Largura do furo [mm]"),
            F(ST + "dxf_spar_h_mm", "Altura do furo [mm] (0 = sem furo)"),
        ], note="Perfis lidos da pasta de perfis (nome do perfil da seção + .dat); NACA de 4 dígitos é gerado."),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_view3d

        return run_view3d(context, self._plane, self._folder, base=self._base)

    def figures(self, result):
        v = getattr(result, "result", None)
        if v is None:
            return super().figures(result)
        page = self

        def paint(fig):
            from aircraft.export3d import draw_3d

            ax = fig.add_subplot(111, projection="3d")
            sm = draw_3d(ax, v.aircraft, v.mesh, v.values, neutral_point=v.neutral_point, wake=v.wake,
                         label=v.label)
            view = getattr(page, "_view_angles", None)
            if view:
                ax.view_init(*view)
            if sm is not None:
                place_3d(fig, ax, sm, v.label)
            ax.set_title(f"{v.aircraft.name}: {v.label or 'geometria'} a α = {v.alpha:g}°", fontsize=9)

            def remember(_evt=None, a=ax):
                page._view_angles = (a.elev, a.azim)

            fig.canvas.mpl_connect("button_release_event", remember)

        return [("Vista 3D", paint, "Arraste para girar; a roda do mouse aproxima.")]


# --------------------------------------------------------------------------- #
class CFD3DPage(_Study):
    attr = "cfd3d_tab"
    title = "CFD 3D da aeronave (OpenFOAM)"
    pills = ("snappyHexMesh + simpleFoam", "patch por superfície · y⁺ · Cp")
    run_text = "Rodar o CFD 3D"
    note = ("Um STL por superfície (forças, y⁺ e Cp separados), refino na superfície, nas arestas, em volta da "
            "aeronave e na esteira da asa, e camadas com a primeira altura pelo y⁺ alvo. Arranque suave, "
            "continuação entre ângulos e retomada se o CL oscilar, como no CFD 2D. Meio modelo com simetria "
            "(modelo inteiro com derrapagem). Usa o mesmo OpenFOAM do CFD 2D (WSL no Windows).")
    figure_names = {"cfd3d_polar": "CFD 3D × VLM", "cfd3d_partes": "Por superfície",
                    "cfd3d_convergencia": "Convergência", "cfd3d_cp": "Cp nas seções", "cfd3d_gci": "GCI"}
    sections = (
        S("Escoamento", [
            F(ST + "cfd3d_speed_ms", "Velocidade [m/s] (0 = a da análise 3D)"),
            F(ST + "cfd3d_alphas", "Ângulos [°]", "list"),
            F(ST + "cfd3d_beta", "Derrapagem β [°] (≠ 0 usa o modelo inteiro)"),
            F(ST + "cfd3d_iterations", "Iterações por ângulo", "int", minimum=50),
            F(ST + "cfd3d_procs", "Processos (MPI)", "int", minimum=1),
        ]),
        S("Malha", [
            F(ST + "cfd3d_cells_per_chord", "Células de fundo por corda média"),
            F(ST + "cfd3d_level_min", "Refino na superfície: mínimo", "int", minimum=0),
            F(ST + "cfd3d_level_max", "Refino na superfície: máximo", "int", minimum=0),
            F(ST + "cfd3d_wake_level", "Refino na esteira da asa", "int", minimum=0),
            F(ST + "cfd3d_layers", "Camadas prismáticas", "int", minimum=0),
            F(ST + "cfd3d_target_yplus", "y⁺ alvo da 1ª camada (0 = relativa)",
              tip="30 a 100 com função de parede (padrão); ~1 resolve a camada limite e pede muitas camadas."),
        ], note="Cada nível divide a célula por 2 em cada direção. Nível 4 com 2 células por corda dá ~1/32 da "
                "corda na superfície; malhas de 1 a 5 milhões de células são o usual."),
        S("Estratégia", [
            F(ST + "cfd3d_ramp", "Arranque suave [iterações] (upwind, relaxação baixa)", "int", minimum=0),
            F(ST + "cfd3d_continuation", "Continuação (cada α parte do vizinho)", "bool"),
            F(ST + "cfd3d_start_alpha", "α de partida [°]"),
            F(ST + "cfd3d_retry", "Retomar com relaxação menor se o CL oscilar", "bool"),
            F(ST + "cfd3d_sample_cp", "Cp nas seções da asa", "bool"),
            F(ST + "cfd3d_compare_panels", "Comparar o Cp com o método de painéis", "bool"),
            F(ST + "cfd3d_gci", "GCI: mesmo α em três malhas de fundo", "bool"),
            F(ST + "cfd3d_gci_alpha", "α do GCI [°]"),
        ], collapsible=True, open=False),
    )

    def __init__(self, app) -> None:
        import queue

        from PySide6.QtCore import QTimer

        super().__init__(app)
        self._live_q = queue.Queue()
        self._live_state: dict = {}
        self._live_hist: dict = {}
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(1500)
        self._live_timer.timeout.connect(self._poll_live)

    def start(self) -> None:
        self._live_state, self._live_hist = {}, {}
        self.deck.set_views("Ao vivo", [("Resíduos e CL", self._paint_live,
                                         "Do ângulo em andamento (atualiza a cada poucos segundos).")])
        self._live_timer.start()
        super().start()

    def execute(self, context):
        from pipelines.aircraft_studies import run_cfd3d_case

        return run_cfd3d_case(context, self._plane, self._folder, base=self._base,
                              generate_report=self.generate_report.isChecked(), live=self._live_q.put)

    def _poll_live(self) -> None:
        import queue

        got = False
        try:
            while True:
                st = self._live_q.get_nowait()
                got = True
                self._live_state = st
                a = st.get("alpha")
                res = st.get("residuals") or {}
                it = int(st.get("iteration") or 0)
                if a is not None and res and it:
                    hist = self._live_hist.setdefault(a, [])
                    if not hist or it > hist[-1][0]:
                        hist.append((it, dict(res)))
        except queue.Empty:
            pass
        if got:
            g = self.deck.groups.get("Ao vivo")
            if g is not None and self.deck.tabs.currentIndex() == g["index"]:
                self.deck.refresh()
        if not self.job.running and self._live_q.empty():
            self._live_timer.stop()

    def _paint_live(self, fig):
        st = self._live_state
        a1, a2 = fig.subplots(1, 2)
        a = st.get("alpha")
        hist = self._live_hist.get(a, [])
        if hist:
            its = [h[0] for h in hist]
            for name in sorted({k for h in hist for k in h[1]}):
                a1.semilogy(its, [h[1].get(name, float("nan")) for h in hist], label=name)
            a1.legend(fontsize=7)
        a1.set_xlabel("iteração")
        a1.set_ylabel("resíduo inicial")
        a1.set_title(f"Resíduos, α = {a:g}°" if a is not None else "Resíduos (aguardando o solver)", fontsize=9)
        if st.get("cl_hist"):
            a2.plot(st.get("it_hist", range(len(st["cl_hist"]))), st["cl_hist"])
        a2.set_xlabel("iteração")
        a2.set_ylabel("CL")
        a2.set_title("CL", fontsize=9)
        for ax in (a1, a2):
            ax.grid(alpha=0.3)


# --------------------------------------------------------------------------- #
class Sim6DOFPage(_Study):
    attr = "sim6dof_tab"
    title = "Simulação 6-DOF: decolagem e pouso"
    pills = ("corpo rígido + trem", "efeito solo · rajada lateral")
    run_text = "Simular"
    note = ("Integra no tempo a aeronave com o trem de pouso (molas e atrito), a polar não linear da análise "
            "completa, o efeito solo variando com a altura e as derivadas e comandos do VLM. O piloto roda na "
            "V_R até a atitude pedida e segura o eixo da pista com o leme; no pouso, rampa, arredondamento e "
            "freio. Vento de través e rajada 1−cos.")
    figure_names = {"sim6dof_decolagem_longitudinal": "Decolagem: longitudinal",
                    "sim6dof_decolagem_lateral": "Decolagem: lateral",
                    "sim6dof_pouso_longitudinal": "Pouso: longitudinal",
                    "sim6dof_pouso_lateral": "Pouso: lateral"}
    sections = (
        S("Manobra", [
            F(ST + "sim_mode", "Simular", "choice",
              options={"decolagem": "decolagem", "pouso": "pouso", "ambos": "decolagem e pouso"}),
            F(ST + "sim_payload_kg", "Carga útil [kg] (−1 = a da análise)"),
            F(ST + "sim_vr_factor", "V_R / V_estol"),
            F(ST + "sim_theta_rotation_deg", "Atitude de rotação [°]"),
            F(ST + "sim_rotation_rate_deg_s", "Taxa de rotação [°/s]"),
            F(ST + "sim_theta_climb_deg", "Atitude de subida [°]"),
            F(ST + "sim_target_height_m", "Altura alvo [m]"),
            F(ST + "sim_pilot", "Piloto", "choice",
              options={"adaptativo": "adaptativo", "fixo": "PID fixo"},
              tip="Adaptativo: inversão dinâmica (cancela o momento previsto), banda programada com a velocidade "
                  "e proteção de α e de toque da cauda. PID fixo: ganhos constantes."),
        ]),
        S("Vento", [
            F(ST + "sim_crosswind_ms", "Través constante [m/s] (+ da direita)"),
            F(ST + "sim_gust_ms", "Rajada lateral 1−cos [m/s]"),
            F(ST + "sim_gust_start_s", "Início da rajada [s]"),
            F(ST + "sim_gust_length_s", "Duração da rajada [s]"),
        ]),
        S("Trem de pouso", [
            F(ST + "sim_gear", "Tipo", "choice", options={"triciclo": "triciclo", "convencional": "convencional"}),
            F(ST + "sim_gear_height_m", "Altura do CG sobre o contato [m]"),
            F(ST + "sim_gear_track_m", "Bitola [m] (0 = 15 % de b)"),
            F("performance.flight.main_gear_x_m", "x do trem principal [m] (0 = estimado)"),
            F(ST + "sim_third_wheel_x_m", "x da bequilha [m] (0 = estimado)"),
        ], note="Se o trem estiver definido em Geometria › Trem de pouso, aqueles valores valem no lugar destes.",
            collapsible=True, open=False),
        S("Pouso", [
            F(ST + "sim_approach_height_m", "Altura inicial [m]"),
            F(ST + "sim_glide_deg", "Rampa [°]"),
            F(ST + "sim_flare_height_m", "Altura do arredondamento [m]"),
            F("performance.flight.landing_friction", "Atrito com freio"),
        ], collapsible=True, open=False),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_sim6dof

        return run_sim6dof(context, self._plane, self._folder, base=self._base,
                           generate_report=self.generate_report.isChecked())


# --------------------------------------------------------------------------- #
class Panel3DPage(_Study):
    attr = "panel3d_tab"
    title = "Método de painéis 3D (com espessura)"
    pills = ("fontes + dipolos (Dirichlet)", "Cp nas duas faces")
    run_text = "Rodar os painéis"
    note = ("Painéis no extradorso e no intradorso com os perfis de verdade (como o método 3D do XFLR5): dá a "
            "distribuição de pressão real, o efeito da espessura no CLα e no Cm e, com a fuselagem ligada, um corpo "
            "de verdade em vez da linha de dipolos. Invíscido: compare com o VLM, não com a polar viscosa.")
    figure_names = {"paineis3d_polar": "Painéis × VLM", "paineis3d_cp": "Cp nas seções"}
    sections = (
        S("Estudo", [
            F(ST + "pan_alphas", "Ângulos [°]", "list"),
            F(ST + "pan_chord", "Painéis por face na corda", "int", minimum=4),
            F(ST + "pan_span_factor", "Fator de faixas na envergadura"),
            F(ST + "pan_fuselage", "Incluir a fuselagem (corpo de revolução)", "bool",
              tip="Junção asa–corpo costurada: a raiz encosta na parede e o furo do corpo fecha no laço dela."),
            F(ST + "pan_viscous", "Acoplar às polares 2D (arrasto de perfil e estol)", "bool",
              tip="Usa o banco de polares da análise completa (Polar e estabilidade); roda ela antes se preciso."),
        ], note="Perfis lidos da pasta de perfis (nome da seção + .dat); NACA de 4 dígitos é gerado. Uns 1500 a "
                "2000 painéis resolvem em poucos segundos."),
    )

    def execute(self, context):
        from pipelines.aircraft_studies import run_panel3d

        return run_panel3d(context, self._plane, self._folder, generate_report=self.generate_report.isChecked(),
                           base=self._base)

    def figures(self, result):
        views = list(super().figures(result))
        r = getattr(result, "result", None)
        if r is None or r.ref is None:
            return views
        page = self

        def paint(fig):
            import matplotlib
            from matplotlib.colors import Normalize
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            m = r.model
            ax = fig.add_subplot(111, projection="3d")
            cp = np.where(m.hidden, np.nan, r.ref.cp)
            lo, hi = np.nanpercentile(cp, 2), np.nanpercentile(cp, 98)
            norm = Normalize(lo, hi if hi > lo else lo + 1e-6)
            cols = matplotlib.colormaps["coolwarm_r"](norm(np.nan_to_num(cp, nan=hi)))
            cols[m.hidden, 3] = 0.0
            ax.add_collection3d(Poly3DCollection(m.panels.corners, facecolors=cols, edgecolors=(0, 0, 0, 0.08),
                                                 linewidths=0.2))
            pts = m.panels.corners.reshape(-1, 3)
            lo3, hi3 = pts.min(0), pts.max(0)
            ext = np.maximum(hi3 - lo3, 1e-3)
            ax.set_xlim(lo3[0], hi3[0])
            ax.set_ylim(lo3[1], hi3[1])
            zc, zh = 0.5 * (lo3[2] + hi3[2]), max(0.5 * ext[2], 0.12 * ext.max())
            ax.set_zlim(zc - zh, zc + zh)
            ax.set_box_aspect((ext[0], ext[1], 2 * zh), zoom=1.25)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((0, 0, 0, 0))
            ax.invert_xaxis()
            view = getattr(page, "_view_angles", None)
            ax.view_init(*(view or (28, -128)))
            sm = matplotlib.cm.ScalarMappable(norm=norm, cmap="coolwarm_r")
            place_3d(fig, ax, sm, "Cp")
            ax.set_title(f"Cp a α = {r.ref.alpha:g}° (extradorso de cima)", fontsize=9)
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")

            def remember(_evt=None, a=ax):
                page._view_angles = (a.elev, a.azim)

            fig.canvas.mpl_connect("button_release_event", remember)

        return views + [("Cp 3D", paint, "Arraste para girar.")]


STUDY_PAGES = (VLMConvergencePage, XflrPage, AeroelasticPage, PropellerPage, ParetoPage, RobustPage, View3DPage,
               CFD3DPage, Sim6DOFPage, Panel3DPage)

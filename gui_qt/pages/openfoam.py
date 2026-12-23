"""CFD 2D com o OpenFOAM (k-ω SST γ-Reθ) na interface PySide6.

Mesmos ajustes e caminhos de configuração da aba clássica
(``gui/openfoam_interface.py``). A polar aparece enquanto roda: cada ângulo
que termina entra no gráfico na hora, e a tabela de ângulos mostra o estado,
as iterações, o resíduo e o CL de cada um.
"""

from __future__ import annotations

import math
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gui_qt.forms import F, Form, S
from gui_qt.pages.spec import SpecPage, image_painter
from gui_qt.widgets import ComboBox, Card, Choice, ChartDeck, Grid, NumField, TextField, hint

MESH_PRESETS = {
    "Grossa": {"n_surface": 120, "growth": 1.12, "y_plus": 1.0, "refine": 2.0},
    "Normal": {"n_surface": 160, "growth": 1.08, "y_plus": 1.0, "refine": 2.0},
    "Fina": {"n_surface": 250, "growth": 1.05, "y_plus": 0.5, "refine": 2.5},
}
URANS_MODES = {"off": "desligado", "oscilantes": "nos oscilantes", "listados": "nos ângulos listados",
               "todos": "em todos"}
URANS_SCHEMES = {"backward": "backward (2ª ordem)", "Euler": "Euler (1ª ordem)"}
URANS_SPEED = {"preciso": "preciso (Co ≤ 1)", "rápido": "rápido (Co ≤ 4)"}
RELAX_LABELS = {"padrão": "padrão", "amortecido": "amortecido (CL oscila em α baixo)",
                "alta curvatura": "alta curvatura (S1223, FX 63-137)",
                "rápido": "rápido (já converge bem)", "personalizado": "personalizado"}
ALGORITHMS = {"auto": "automático (SIMPLEC → SIMPLE)", "simplec": "SIMPLEC", "simple": "SIMPLE clássico"}
STATE_COLORS = {"na fila": "muted", "preparando": "text", "rodando": "text", "convergiu": "ok",
                "média estável": "ok", "limite de iterações": "warn", "oscilante": "warn", "falhou": "error",
                "cancelado": "muted", "URANS": "warn", "média (oscila)": "ok", "pulado (pós-estol)": "muted"}
FINAL_STATES = ("convergiu", "média estável", "limite de iterações", "oscilante", "URANS", "média (oscila)",
                "cancelado", "pulado (pós-estol)")
FL = "flow."
#: Linhas do ramo de descida da histerese: chave = DESC + α.
DESC = 10000.0


def row_key(alpha: float, branch: str = "") -> float:
    return round(float(alpha) + (DESC if branch else 0.0), 4)


def key_alpha(key: float) -> Tuple[float, bool]:
    return (round(key - DESC, 4), True) if key >= DESC / 2 else (float(key), False)


def key_label(key: float) -> str:
    a, desc = key_alpha(key)
    return f"{a:+.1f}" + (" ↓" if desc else "")


def _fmt_time(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(sec):
        return "—"
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def read_json_safe(path: Path) -> dict:
    try:
        import json

        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


@dataclass
class CfdResult:
    kind: str                                   # polar | gci | report | mesh
    name: str = ""
    reynolds: float = 0.0
    points: list = field(default_factory=list)
    polar_file: Optional[Path] = None
    export_dir: Optional[Path] = None
    gci: Optional[dict] = None
    report: Optional[dict] = None
    mesh: Optional[dict] = None
    #: Ramo de descida da histerese e referência do XFOIL (α → CL, transição).
    descent: list = field(default_factory=list)
    xfoil: Optional[dict] = None


class OpenFoamPage(SpecPage):
    attr = "openfoam_tab"
    title = "CFD 2D (OpenFOAM, k-ω SST γ-Reθ)"
    pills = ("RANS com transição", "polar ao vivo")
    run_text = "Rodar a polar no OpenFOAM"
    uses_folder = False
    sections = (
        S("Caso", [
            F(FL + "openfoam_model", "Modelo", "choice",
              options={"kOmegaSSTLM": "k-ω SST γ-Reθ (transição)", "kOmegaSST": "k-ω SST (turbulento)"}),
            F(FL + "openfoam_turbulence", "Turbulência no BA [%]", scale=100.0,
              tip="Túnel de vento ~0,05–0,1%; ar livre com rajada ~0,5–1%."),
            F(FL + "openfoam_iterations", "Iterações máx.", "int", minimum=1),
            F(FL + "openfoam_workers", "Ângulos em paralelo", "int", minimum=1),
            F(FL + "openfoam_procs", "Núcleos por ângulo (MPI)", "int", minimum=1,
              tip="Total = ângulos em paralelo × núcleos por ângulo; deixe 1–2 núcleos livres."),
            F(FL + "openfoam_auto_stop", "Parar quando as médias estabilizarem", "bool",
              tip="Compara a média dos monitores nas duas últimas janelas. Iterações máx. vira só o teto."),
        ]),
    )

    # ------------------------------------------------------------------ #
    def __init__(self, app: Any) -> None:
        self.airfoil = None
        self.mode = "polar"
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._rows: Dict[float, int] = {}
        self._live: Dict[float, Any] = {}
        self._live_d: Dict[float, Any] = {}       # ramo de descida (histerese)
        self._res: Dict[float, list] = {}         # resíduos e CL ao vivo por linha
        self._ramp: Dict[float, int] = {}
        self._last_key: Optional[float] = None
        self._xfoil: Optional[dict] = None
        self._cases: Dict[str, Path] = {}
        self._relax_lock = False
        super().__init__(app)
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._polar_dirty = False

    # -- formulário ------------------------------------------------------ #
    def extra_form_top(self, form: QVBoxLayout) -> None:
        c = Card("Perfil")
        self.foil_combo = ComboBox()
        self.foil_combo.currentTextChanged.connect(self._pick)
        c.add(self.foil_combo)
        row = QHBoxLayout()
        for text, fn in (("Perfis da seleção", self._from_selection), ("Abrir .dat…", self._open_dat)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        self.foil_info = hint("Nenhum perfil.")
        c.add(self.foil_info)
        form.addWidget(c)

        c = Card("Condição")
        g = Grid(2)
        self.re = g.add("Reynolds", NumField(200000, width=110))
        self.a0 = g.add("α inicial [°]", NumField(-2))
        self.a1 = g.add("α final [°]", NumField(14))
        self.da = g.add("Passo [°]", NumField(2))
        c.add_layout(g)
        self.tu_le = QCheckBox("Compensar o decaimento da Tu até o perfil")
        self.tu_le.setChecked(True)
        self.tu_le.setToolTip("Sem fonte, a turbulência do k-ω SST decai da entrada até o perfil. Ligado, a "
                              "entrada recebe k e ω maiores para a Tu pedida chegar ao bordo de ataque.")
        c.add(self.tu_le)
        self.alpha_info = hint("")
        c.add(self.alpha_info)
        g = Grid(1)
        self.extra = g.add("Ângulos a acrescentar [°]", TextField(""),
                           "Ex.: 11 11,5 12,5. Rodam somando à polar já calculada deste perfil e Reynolds: os "
                           "outros ângulos ficam no gráfico e no relatório.")
        c.add_layout(g)
        row = QHBoxLayout()
        for text, tip, fn in (
                ("Rodar estes ângulos", "Só os ângulos acima, partindo dos vizinhos já convergidos.",
                 self.run_extra),
                ("Refinar perto do estol", "Passo de 0,5° de 2° antes a 2° depois do CLmax da polar atual.",
                 self.refine_stall)):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        form.addWidget(c)
        for w in (self.a0, self.a1, self.da):
            w.textChanged.connect(self._alpha_text)
        self._alpha_text()

    def extra_form(self, form: QVBoxLayout) -> None:
        # ------------------------------------------------------------ malha
        c = Card("Malha (C, estruturada)")
        row = QHBoxLayout()
        row.addWidget(QLabel("Partir de:"))
        for nm in MESH_PRESETS:
            b = QPushButton(nm)
            b.clicked.connect(lambda _=False, n=nm: self._preset(n))
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Elementos desejados"))
        self.target = NumField(110000, "int", width=100)
        row.addWidget(self.target)
        b = QPushButton("Ajustar")
        b.setToolTip("Ajusta células na superfície e crescimentos na mesma proporção, mantendo y⁺, domínio e "
                     "refino, para chegar perto desse número.")
        b.clicked.connect(self._fit_cells)
        row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        g = Grid(2)
        self.yplus = g.add("y⁺ alvo", NumField(1.0))
        self.chord = g.add("Corda [mm] (só p/ mostrar)", NumField(300))
        self.radius = g.add("Domínio [cordas]", NumField(30), "Raio da malha em C a partir do bordo de fuga.")
        self.n_surface = g.add("Células na superfície", NumField(160, "int"))
        self.growth = g.add("Crescimento na normal", NumField(1.08), "≤ 1,1 para transição.")
        self.wake_growth = g.add("Crescimento na esteira", NumField(1.08), "Razão máxima entre células vizinhas.")
        self.wake_ramp = g.add("Suavização da esteira", NumField(0.35),
                               "Fração das células da esteira em que a razão sobe de 1 (junto ao bordo de fuga) "
                               "até o crescimento acima, sem saltos. 0 = crescimento constante desde o BF.")
        self.ref_x0 = g.add("Refino de x/c", NumField(0.05))
        self.ref_x1 = g.add("até x/c", NumField(0.80))
        self.ref_f = g.add("Fator de refino", NumField(2.0),
                           "Pontos por comprimento na faixa da transição e da bolha laminar.")
        c.add_layout(g)
        self.mesh_info = QLabel("")
        self.mesh_info.setObjectName("Accent")
        self.mesh_info.setWordWrap(True)
        c.add(self.mesh_info)
        q = Card("Limites de qualidade", collapsible=True)
        q.set_open(False)
        g = Grid(2)
        self.lim_non = g.add("Não ortogonalidade [°]", NumField(70))
        self.lim_skew = g.add("Assimetria", NumField(0.85))
        self.lim_ar = g.add("Razão de aspecto", NumField(50000, width=90))
        self.lim_gr = g.add("Crescimento", NumField(1.3))
        q.add_layout(g)
        self.block_q = QCheckBox("Não rodar se a malha reprovar")
        q.add(self.block_q)
        c.add(q)
        b = QPushButton("Ver malha e qualidade")
        b.clicked.connect(self.show_mesh)
        c.add(b)
        form.addWidget(c)
        for w in (self.re, self.yplus, self.chord, self.radius, self.n_surface, self.growth, self.wake_growth):
            w.textChanged.connect(lambda *_: self._mesh_text())

        # ------------------------------------------------------------ solver
        c = Card("Solver e convergência", collapsible=True)
        c.set_open(False)
        g = Grid(2)
        self.schemes = g.add("Convecção de k, ω, Reθ, γ", Choice({"second": "2ª ordem", "first": "1ª ordem"}))
        self.res_p = g.add("Resíduo alvo p", NumField(1e-6))
        self.res_u = g.add("Resíduo alvo U", NumField(1e-7))
        self.res_t = g.add("Resíduo alvo turb.", NumField(1e-6))
        self.tol_cl = g.add("Tolerância CL [%]", NumField(1.5))
        self.tol_cd = g.add("Tolerância CD [%]", NumField(3.0))
        self.tol_cm = g.add("Tolerância CM [%]", NumField(5.0))
        self.window = g.add("Janela da média [it]", NumField(1000, "int"))
        self.min_it = g.add("Mínimo de iterações", NumField(800, "int"))
        c.add_layout(g)
        c.add(QLabel("Sub-relaxação (permanente)"))
        g = Grid(1)
        self.relax_preset = g.add("Preset", Choice(RELAX_LABELS))
        self.algorithm = g.add("Algoritmo", Choice(ALGORITHMS))
        c.add_layout(g)
        g = Grid(2)
        self.relax_u = g.add("U", NumField(0.8), "SIMPLEC: 0,7 a 0,9; SIMPLE: 0,5 a 0,7.")
        self.relax_p = g.add("p (SIMPLE)", NumField(0.3), "No SIMPLEC a pressão não é relaxada.")
        self.relax_t = g.add("k e ω", NumField(0.6))
        self.relax_g = g.add("Reθt e γ", NumField(0.6), "CL oscilando em α baixo: 0,3 a 0,5 amortece.")
        c.add_layout(g)
        c.add(hint("No automático, se o SIMPLEC divergir o ângulo é repetido no SIMPLE clássico com U ≤ 0,7 e "
                   "turbulência/transição ≤ 0,5. Se a oscilação for física (bolha que desprende), o que vale é "
                   "a média."))
        form.addWidget(c)
        self.relax_preset.currentIndexChanged.connect(lambda *_: self._relax_preset_chosen())
        self.algorithm.currentIndexChanged.connect(lambda *_: self._relax_edited())
        for w in (self.relax_u, self.relax_p, self.relax_t, self.relax_g):
            w.textChanged.connect(lambda *_: self._relax_edited())

        # ------------------------------------------------------------ estratégia
        self.strategy_form = Form((
            S("Partida e encadeamento dos ângulos", [
                F(FL + "openfoam_continuation", "Encadear: cada ângulo parte do vizinho convergido", "bool",
                  tip="Copia U, p, k, ω, Reθt, γ e νt do último instante do vizinho e muda só a direção do "
                      "escoamento livre: sem o choque da partida uniforme, sem vórtices não físicos e em bem "
                      "menos iterações. A fila anda do ângulo de partida para cima e para baixo (até 2 ângulos "
                      "por vez)."),
                F(FL + "openfoam_start_alpha", "Ângulo de partida [°]",
                  tip="O primeiro ângulo (do zero) é o mais perto deste na faixa colada, +2° a +5°."),
                F(FL + "openfoam_ramp_iterations", "Arranque suave [iterações]", "int", minimum=0,
                  tip="Só no ângulo que parte do zero: 1ª ordem (upwind) em tudo e SIMPLE clássico com os "
                      "fatores abaixo; depois troca para 2ª ordem com o solver rodando. 0 desliga."),
                F(FL + "openfoam_ramp_relax", "Fatores do arranque: U, p, k/ω, Reθt/γ", "list",
                  tip="Intermediários (0,55; 0,25; 0,5; 0,45) varrem a recirculação inicial sem explodir."),
                F(FL + "openfoam_adaptive", "Passo adaptativo perto do estol", "bool",
                  tip="Acrescenta ângulos (até 0,5°) em volta do CLmax e onde dCL/dα cai, e deixa de subir "
                      "quando o CL já caiu 8% abaixo do máximo (não gasta horas depois do estol)."),
                F(FL + "openfoam_hysteresis", "Histerese: descer de novo pela faixa do estol", "bool",
                  tip="Depois da subida, parte do ângulo mais alto e desce, cada ângulo a partir do anterior, "
                      "até 2 passos abaixo do CLmax. Mostra o ramo de descida (o estol pode ter dois ramos)."),
                F(FL + "openfoam_oscillation_abort", "Interromper ciclo oscilatório e repetir do vizinho", "bool",
                  tip="Um ângulo que entra num ciclo forte depois do arranque é interrompido (em vez de rodar "
                      "até o limite) e repetido uma vez a partir do vizinho convergido, com sub-relaxação menor."),
            ], note="Para perfis muito arqueados (S1223, FX 63-137): encadeamento ligado, sub-relaxação 'alta "
                    "curvatura' e 1 ou 2 ângulos por vez.", collapsible=True, open=True),
        ))
        self.strategy_form.build(form)

        # ------------------------------------------------------------ URANS
        self.urans_form = Form((
            S("Transiente (URANS, pimpleFoam)", [
                F(FL + "openfoam_urans_mode", "Rodar URANS", "choice", options=URANS_MODES,
                  tip="Parte da solução permanente de cada ângulo escolhido. 'Nos oscilantes': só onde o "
                      "permanente não estabilizou."),
                F(FL + "openfoam_urans_alphas", "Ângulos do URANS [°]", "list",
                  tip="Só no modo 'nos ângulos listados'. Ex.: 12, 14, 16."),
                F(FL + "openfoam_urans_scheme", "Esquema temporal", "choice", options=URANS_SCHEMES),
                F(FL + "openfoam_urans_preset", "Velocidade", "choice", options=URANS_SPEED),
                F(FL + "openfoam_urans_auto_stop", "Parar quando a média estabilizar", "bool"),
                F(FL + "openfoam_urans_dt", "Δt máx. [c/U]"),
                F(FL + "openfoam_urans_time", "Tempo máx. [c/U]"),
            ], collapsible=True, open=False),
        ))
        self.urans_form.build(form)

        # ------------------------------------------------------------ GCI e relatório
        c = Card("Estudo de malha (GCI) e relatório")
        g = Grid(2)
        self.gci_alpha = g.add("α do estudo [°]", TextField("4"),
                               "Um ou mais ângulos, ex.: 4 12 (um colado e um perto do estol); em cada malha o "
                               "2º parte do 1º.")
        self.gci_r = g.add("Razão r", NumField(1.4), "Celik et al. (2008): r > 1,3.")
        c.add_layout(g)
        self.gci_info = hint("")
        c.add(self.gci_info)
        row = QHBoxLayout()
        self.gci_button = QPushButton("Rodar o estudo de malha (GCI)")
        self.gci_button.clicked.connect(self.start_gci)
        row.addWidget(self.gci_button)
        b = QPushButton("Relatório completo da simulação")
        b.clicked.connect(self.start_report)
        row.addWidget(b)
        c.add_layout(row)
        row = QHBoxLayout()
        for text, fn in (("Abrir relatório", self._open_report), ("Pasta do relatório", self._open_report_folder)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        self.gci_r.textChanged.connect(lambda *_: self._mesh_text())
        form.addWidget(c)

        # ------------------------------------------------------------ OpenFOAM
        self.of_form = Form((
            S("OpenFOAM", [
                F(FL + "openfoam_launcher", "Execução", "choice",
                  options={"auto": "automático", "wsl": "WSL (Windows)", "native": "nativo (Linux)"}),
                F(FL + "openfoam_bashrc", "etc/bashrc (opcional)", "text"),
            ], note="Windows: instale o WSL (wsl --install) e, dentro dele, o OpenFOAM. Recomendado v2406 "
                    "(openfoam2406-default, do repositório da openfoam.com); o v1912 do apt também funciona. "
                    "Com as duas, usa a mais nova.", collapsible=True, open=False),
        ))
        self.of_form.build(form)
        c = Card("")
        row = QHBoxLayout()
        b = QPushButton("Verificar instalação")
        b.clicked.connect(self._check)
        row.addWidget(b)
        b = QPushButton("Encerrar solvers esquecidos")
        b.setToolTip("Encerra simpleFoam/potentialFoam que ficaram rodando no WSL.")
        b.clicked.connect(self._kill_orphans)
        row.addWidget(b)
        c.add_layout(row)
        self.of_status = hint("")
        c.add(self.of_status)
        self.to_sel = QPushButton("Enviar a polar para a pasta da seleção")
        self.to_sel.setEnabled(False)
        self.to_sel.clicked.connect(self.to_selection)
        c.add(self.to_sel)
        form.addWidget(c)
        QTimer.singleShot(0, self._mesh_text)

    # -- resultados ------------------------------------------------------ #
    def build_results(self, results: QVBoxLayout) -> None:
        self.deck = ChartDeck("Gráficos")
        self.deck.available = True
        self.deck.set_views("Polar", [])
        results.addWidget(self.deck, 3)
        c = Card("Ângulos")
        self.prog_summary = QLabel("Nenhuma polar rodando.")
        c.add(self.prog_summary)
        self.angles = QTableWidget(0, 6)
        self.angles.setHorizontalHeaderLabels(["α [°]", "estado", "it", "CL", "CD", "detalhes"])
        self.angles.verticalHeader().setVisible(False)
        self.angles.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.angles.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.angles.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.angles.itemSelectionChanged.connect(self._selection_changed)
        h = self.angles.horizontalHeader()
        for i in range(5):
            h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(5, QHeaderView.Stretch)
        self.angles.setMinimumHeight(150)
        c.add(self.angles)
        row = QHBoxLayout()
        self.rerun_button = QPushButton("Rerodar os ângulos selecionados")
        self.rerun_button.setToolTip("Os outros continuam no gráfico; os selecionados partem do vizinho convergido.")
        self.rerun_button.clicked.connect(self.rerun_selected)
        row.addWidget(self.rerun_button)
        row.addStretch(1)
        c.add_layout(row)
        results.addWidget(c, 2)
        # Campos de cada ângulo salvo.
        self._fields_ctl = QWidget()
        row = QHBoxLayout(self._fields_ctl)
        row.setContentsMargins(0, 0, 0, 0)
        self.case_combo = ComboBox()
        self.case_combo.setMinimumContentsLength(28)
        self.case_combo.currentTextChanged.connect(lambda *_: self.deck.refresh())
        row.addWidget(QLabel("Caso:"))
        row.addWidget(self.case_combo, 1)
        for text, fn in (("Atualizar", self._scan_cases), ("Pasta do caso", self._open_case_folder)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        self._fields_ctl.setMinimumWidth(480)
        self.summary = self.angles  # compatibilidade com a base
        QTimer.singleShot(400, self._scan_cases)

    def show_rows(self, rows) -> None:  # a tabela é a dos ângulos
        pass

    def set_palette(self, palette) -> None:
        super().set_palette(palette)
        for a, r in self._rows.items():
            st = self.angles.item(r, 1)
            if st is not None:
                self._color_state(st, st.text())

    # -- ajustes ----------------------------------------------------------- #
    def _alpha_text(self) -> None:
        try:
            n = len(self._alphas())
            self.alpha_info.setText(f"{n} ângulo(s).")
        except ValueError as exc:
            self.alpha_info.setText(str(exc))

    def _alphas(self) -> List[float]:
        a0, a1, da = self.a0.get(None), self.a1.get(None), self.da.get(None)
        if None in (a0, a1, da) or da <= 0 or a1 < a0:
            raise ValueError("Confira α inicial, final e o passo.")
        return [float(v) for v in np.round(np.arange(a0, a1 + 0.5 * da, da), 4)]

    def _preset(self, name: str) -> None:
        pr = MESH_PRESETS[name]
        self.n_surface.set(pr["n_surface"])
        self.growth.set(pr["growth"])
        self.wake_growth.set(pr["growth"])
        self.yplus.set(pr["y_plus"])
        self.ref_f.set(pr["refine"])

    def mesh_settings(self):
        from flow.openfoam import MeshSettings

        return MeshSettings(
            n_surface=int(self.n_surface.get(160)), radius=float(self.radius.get(30.0)),
            y_plus=float(self.yplus.get(1.0)), growth_rate=float(self.growth.get(1.08)),
            wake_growth=float(self.wake_growth.get(1.08)), wake_ramp=max(float(self.wake_ramp.get(0.35) or 0.0), 0.0),
            refine_x0=float(self.ref_x0.get(0.05)),
            refine_x1=float(self.ref_x1.get(0.8)), refine_factor=float(self.ref_f.get(2.0)),
            max_non_orthogonality=float(self.lim_non.get(70.0)), max_skewness=float(self.lim_skew.get(0.85)),
            max_aspect_ratio=float(self.lim_ar.get(5e4)), max_growth=float(self.lim_gr.get(1.3)),
            block_on_quality=self.block_q.isChecked())

    def case_settings(self, config):
        from flow.openfoam import URANS_PRESETS, CaseSettings

        fl = config.flow
        return CaseSettings(
            reynolds=float(self.re.get(200000)), model=fl.openfoam_model,
            turbulence_intensity=float(fl.openfoam_turbulence), iterations=int(fl.openfoam_iterations),
            auto_stop=bool(fl.openfoam_auto_stop), tu_at_leading_edge=self.tu_le.isChecked(),
            turbulence_schemes=self.schemes.get() or "second",
            residual_p=float(self.res_p.get(1e-6)), residual_u=float(self.res_u.get(1e-7)),
            residual_turbulence=float(self.res_t.get(1e-6)),
            stop_tol_cl=float(self.tol_cl.get(1.5)) / 100, stop_tol_cd=float(self.tol_cd.get(3.0)) / 100,
            stop_tol_cm=float(self.tol_cm.get(5.0)) / 100, average_window=int(self.window.get(1000)),
            min_iterations=int(self.min_it.get(800)), procs=max(int(fl.openfoam_procs or 1), 1),
            urans_dt=float(fl.openfoam_urans_dt), urans_flow_throughs=float(fl.openfoam_urans_time),
            urans_mode=fl.openfoam_urans_mode, urans_alphas=tuple(fl.openfoam_urans_alphas or ()),
            urans_time_scheme=fl.openfoam_urans_scheme, urans_auto_stop=bool(fl.openfoam_urans_auto_stop),
            algorithm=fl.openfoam_algorithm, relax_u=fl.openfoam_relax_u, relax_p=fl.openfoam_relax_p,
            relax_turbulence=fl.openfoam_relax_turbulence, relax_transition=fl.openfoam_relax_transition,
            continuation=bool(fl.openfoam_continuation), start_alpha=float(fl.openfoam_start_alpha),
            ramp_iterations=int(fl.openfoam_ramp_iterations), ramp_relax=tuple(fl.openfoam_ramp_relax),
            oscillation_abort=bool(fl.openfoam_oscillation_abort), adaptive=bool(fl.openfoam_adaptive),
            hysteresis=bool(fl.openfoam_hysteresis),
            **URANS_PRESETS.get(fl.openfoam_urans_preset, URANS_PRESETS["preciso"]))

    def _fit_cells(self) -> None:
        from flow.openfoam import mesh_counts, settings_for_cells

        try:
            target = int(self.target.get(110000))
            re = float(self.re.get(200000))
            ms = settings_for_cells(self.mesh_settings(), target, re)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            QMessageBox.warning(self, "Malha", f"Valores inválidos ({exc}).")
            return
        self.n_surface.set(ms.n_surface)
        self.growth.set(ms.growth_rate)
        self.wake_growth.set(ms.wake_growth)
        c = mesh_counts(ms, re)
        self.log.append_line("INFO", f"Malha ajustada para {c['cells']:,} elementos (pedido {target:,}): "
                                     f"{ms.n_surface} por face, crescimento {ms.growth_rate:g} na normal e "
                                     f"{ms.wake_growth:g} na esteira.".replace(",", "."))
        if ms.growth_rate > 1.1:
            self.log.append_line("WARNING", "Crescimento na normal acima de 1,1; para transição o recomendado é "
                                            "≤ 1,1.")

    def _mesh_text(self) -> None:
        from flow.openfoam import mesh_counts

        try:
            ms, re = self.mesh_settings(), float(self.re.get(None))
            c = mesh_counts(ms, re)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            self.mesh_info.setText("")
            return
        chord = self.chord.get(None)
        mm = f" = {c['first_cell'] * float(chord):.4f} mm" if chord else ""
        th = lambda v: f"{v:,.0f}".replace(",", ".")  # noqa: E731
        self.mesh_info.setText(
            f"1ª célula para y⁺ = {ms.y_plus:g} em Re = {th(re)}: {c['first_cell']:.2e} c{mm}\n"
            f"{th(c['cells'])} elementos ({c['n_surface']}×2 superfície, {c['n_wake']}×2 esteira, "
            f"{c['n_normal']} na normal)")
        try:
            r = float(self.gci_r.get(1.4))
            f, g = mesh_counts(ms.scaled(r), re), mesh_counts(ms.scaled(1 / r), re)
            self.gci_info.setText(f"Malhas do GCI: grossa {th(g['cells'])} · média {th(c['cells'])} · "
                                  f"fina {th(f['cells'])} elementos")
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    def _relax_preset_chosen(self) -> None:
        from flow.openfoam import RELAX_PRESETS

        values = RELAX_PRESETS.get(self.relax_preset.get())
        if not values:
            return
        self._relax_lock = True
        try:
            self.algorithm.set(values["algorithm"])
            self.relax_u.set(values["relax_u"])
            self.relax_p.set(values["relax_p"])
            self.relax_t.set(values["relax_turbulence"])
            self.relax_g.set(values["relax_transition"])
        finally:
            self._relax_lock = False

    def _relax_values(self) -> Dict[str, Any]:
        return {"algorithm": self.algorithm.get() or "auto", "relax_u": float(self.relax_u.get(0.8) or 0.8),
                "relax_p": float(self.relax_p.get(0.3) or 0.3),
                "relax_turbulence": float(self.relax_t.get(0.6) or 0.6),
                "relax_transition": float(self.relax_g.get(0.6) or 0.6)}

    def _relax_edited(self) -> None:
        from flow.openfoam import RELAX_PRESETS

        if self._relax_lock:
            return
        cur = self._relax_values()
        for key, values in RELAX_PRESETS.items():
            if all((values[k] == cur[k]) if k == "algorithm" else abs(float(values[k]) - float(cur[k])) < 1e-9
                   for k in values):
                self._set_preset(key)
                return
        self._set_preset("personalizado")

    def _set_preset(self, key: str) -> None:
        self.relax_preset.blockSignals(True)
        self.relax_preset.set(key)
        self.relax_preset.blockSignals(False)

    # -- configuração ------------------------------------------------------ #
    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        self.urans_form.load(config)
        self.of_form.load(config)
        self.strategy_form.load(config)
        fl = config.flow
        self._relax_lock = True
        try:
            self.algorithm.set(fl.openfoam_algorithm)
            self.relax_u.set(fl.openfoam_relax_u)
            self.relax_p.set(fl.openfoam_relax_p)
            self.relax_t.set(fl.openfoam_relax_turbulence)
            self.relax_g.set(fl.openfoam_relax_transition)
            self._set_preset(fl.openfoam_relax_preset if fl.openfoam_relax_preset in RELAX_LABELS
                             else "personalizado")
        finally:
            self._relax_lock = False

    def apply_to_config(self, config) -> None:
        super().apply_to_config(config)
        self.urans_form.apply(config)
        self.of_form.apply(config)
        self.strategy_form.apply(config)
        fl = config.flow
        fl.openfoam_bashrc = fl.openfoam_bashrc or None
        rv = self._relax_values()
        fl.openfoam_relax_preset = self.relax_preset.get() or "personalizado"
        fl.openfoam_algorithm = rv["algorithm"]
        clamp = lambda v: min(max(float(v), 0.05), 1.0)  # noqa: E731
        fl.openfoam_relax_u = clamp(rv["relax_u"])
        fl.openfoam_relax_p = clamp(rv["relax_p"])
        fl.openfoam_relax_turbulence = clamp(rv["relax_turbulence"])
        fl.openfoam_relax_transition = clamp(rv["relax_transition"])

    # -- perfil ------------------------------------------------------------- #
    def _selection_airfoils(self) -> Dict[str, Any]:
        sel = self.app.pages.get("selection_tab")
        return dict(getattr(getattr(sel, "last_result", None), "airfoils", {}) or {})

    def _from_selection(self) -> None:
        foils = self._selection_airfoils()
        winners = list(getattr(getattr(self.app.pages.get("selection_tab"), "last_result", None), "winners", [])
                       or [])
        names = [n for n in winners if n in foils] + sorted(n for n in foils if n not in winners)
        if not names:
            QMessageBox.information(self, "Perfis", "Rode a Seleção (Perfil 2D) ou abra um .dat.")
            return
        self._extra = getattr(self, "_extra", {})
        self.foil_combo.blockSignals(True)
        self.foil_combo.clear()
        self.foil_combo.addItems(names + [n for n in self._extra if n not in names])
        self.foil_combo.blockSignals(False)
        self._pick(names[0])

    def _open_dat(self) -> None:
        from xfoil.geometry import Airfoil, GeometryError

        path, _ = QFileDialog.getOpenFileName(self, "Perfil", "", "Perfis (*.dat *.txt);;Todos (*.*)")
        if not path:
            return
        try:
            foil = Airfoil.from_file(path)
            foil.validate(repair=True)
        except (GeometryError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Perfil", str(exc))
            return
        self.set_airfoil(foil)

    def set_airfoil(self, foil) -> None:
        self._extra = getattr(self, "_extra", {})
        self._extra[foil.name] = foil
        if self.foil_combo.findText(foil.name) < 0:
            self.foil_combo.addItem(foil.name)
        self.foil_combo.setCurrentText(foil.name)
        self._pick(foil.name)

    def _pick(self, name: str) -> None:
        foil = getattr(self, "_extra", {}).get(name) or self._selection_airfoils().get(name)
        if foil is None:
            return
        self.airfoil = foil
        t = float(np.max(foil.y) - np.min(foil.y)) if len(foil.y) else 0.0
        self.foil_info.setText(f"{foil.name} · {len(foil.x)} pontos · espessura ≈ {100 * t:.1f} %")
        if self.foil_combo.currentText() != name:
            self.foil_combo.blockSignals(True)
            self.foil_combo.setCurrentText(name)
            self.foil_combo.blockSignals(False)
        if not self._live:
            self.deck.set_views("Perfil", [("Perfil", self._paint_foil, "Geometria que vai para a malha.")])

    def _paint_foil(self, fig) -> None:
        pal = getattr(self.app, "palette", None)
        ax = fig.add_subplot(111)
        ax.plot(self.airfoil.x, self.airfoil.y, color=getattr(pal, "series", ("#0072B2",) * 2)[1], lw=1.6)
        ax.set_aspect("equal")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.set_title(self.airfoil.name)

    # -- rodar ---------------------------------------------------------------- #
    def start(self) -> None:
        self._begin("polar")

    def start_gci(self) -> None:
        r = self.gci_r.get(1.4)
        if r is not None and r < 1.3 and QMessageBox.question(
                self, "GCI", f"r = {r:g} < 1,3. Celik et al. (2008) recomendam r > 1,3. Rodar assim mesmo?") \
                != QMessageBox.Yes:
            return
        self._begin("gci")

    def start_report(self) -> None:
        root = self._cases_root()
        last = getattr(self.last_result, "export_dir", None)
        folder = None
        if last is not None and Path(last).is_dir():
            ans = QMessageBox.question(self, "Relatório", f"Gerar o relatório da última polar?\n{last}\n\n"
                                                          "Não = escolher outra pasta.")
            folder = Path(last) if ans == QMessageBox.Yes else None
        if folder is None:
            chosen = QFileDialog.getExistingDirectory(self, "Pasta da polar (outputs/openfoam/<perfil>_Re<Re>)",
                                                      str(root) if root.is_dir() else "")
            if not chosen:
                return
            folder = Path(chosen)
        if not (folder / "run_info.json").is_file():
            QMessageBox.warning(self, "Relatório", f"{folder} não tem run_info.json: escolha a pasta de uma polar "
                                                   "rodada com esta versão.")
            return
        self._report_dir = folder
        self._begin("report")

    def show_mesh(self) -> None:
        self._begin("mesh")

    def run_extra(self) -> None:
        from gui_qt.pages.airfoil_tools import floats

        vals = sorted({round(v, 4) for v in floats(self.extra.text())})
        if not vals:
            QMessageBox.information(self, "OpenFOAM", "Escreva os ângulos a acrescentar (ex.: 11 11,5 12,5).")
            return
        self._begin("polar", alphas=vals)

    def refine_stall(self) -> None:
        from flow.openfoam import GOOD_STATUS

        good = [p for p in self._live.values() if p.status in GOOD_STATUS and math.isfinite(p.cl)]
        if len(good) < 3:
            QMessageBox.information(self, "OpenFOAM", "Rode a polar antes: o refinamento usa o CLmax dela.")
            return
        a_max = max(good, key=lambda p: p.cl).alpha
        done = {round(a, 4) for a in self._live}
        vals = [round(a, 4) for a in np.arange(a_max - 2.0, a_max + 2.0 + 1e-9, 0.5) if round(a, 4) not in done]
        if not vals:
            QMessageBox.information(self, "OpenFOAM", f"Já há ângulos de 0,5 em 0,5° em torno de α = {a_max:g}°.")
            return
        self.extra.setText(" ".join(f"{v:g}" for v in vals))
        self._begin("polar", alphas=vals)

    def rerun_selected(self) -> None:
        rows = {i.row() for i in self.angles.selectedIndexes()}
        vals = sorted(a for a, r in self._rows.items() if r in rows)
        if not vals:
            QMessageBox.information(self, "OpenFOAM", "Selecione na tabela os ângulos a rerodar.")
            return
        self._begin("polar", alphas=vals)

    def _begin(self, mode: str, alphas: Optional[List[float]] = None) -> None:
        if self.job.running:
            return
        if mode != "report" and self.airfoil is None:
            QMessageBox.information(self, "OpenFOAM", "Escolha um perfil (Perfis da seleção ou Abrir .dat…).")
            return
        try:
            self._ms = self.mesh_settings()
            if alphas is None:
                alphas = self._alphas() if mode == "polar" else []
            from gui_qt.pages.airfoil_tools import floats

            self._gci = (floats(self.gci_alpha.text()) or [4.0], float(self.gci_r.get(1.4)))
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "OpenFOAM", f"Valores inválidos ({exc}).")
            return
        self.mode = mode
        self._foil = self.airfoil
        self._alpha_list = alphas
        self._chord = self.chord.get(None)
        self.run_text_mode = mode
        if mode == "polar":
            same = (self._live and getattr(self, "_name", None) == self.airfoil.name
                    and abs(float(getattr(self, "_re", 0) or 0) - float(self.re.get(0) or 0)) < 0.5)
            if same:
                # Mesma polar (perfil e Reynolds): os outros ângulos ficam no gráfico e na tabela.
                for a in alphas:
                    self._live.pop(float(a), None)
                self._merge_rows(alphas)
            else:
                self._reset_angles([(a, f"{a:+.1f}") for a in alphas])
                self._live = {}
                self._live_d = {}
                self._res = {}
                self._ramp = {}
                self._xfoil = None
            self._name, self._re = self.airfoil.name, float(self.re.get(0) or 0)
            self._run_alphas = {float(a) for a in alphas}
        elif mode == "gci":
            items = [(1000.0 * i + a, f"{lvl} · α {a:+.1f}") for i, lvl in enumerate(("fina", "média", "grossa"))
                     for a in self._gci[0]]
            self._reset_angles(items)
            self._run_alphas = {k for k, _l in items}
        super().start()

    def execute(self, context):
        config = context.config
        rep = context.reporter
        fl = config.flow
        outputs = Path(config.runtime.outputs_dir)
        export_dir = outputs / "openfoam"
        put = lambda a, info: self._q.put(("prog", float(a), dict(info)))  # noqa: E731
        if self.mode == "mesh":
            return self._build_mesh(float(self.re.get(200000)), rep)
        if self.mode == "report":
            from flow.cfd_report import build_cfd_report

            rep.stage("Relatório da simulação")
            out = build_cfd_report(self._report_dir, airfoil=None, xfoil_config=config.xfoil, runtime=config.runtime,
                                   chord_m=float(self._chord) / 1000 if self._chord else None, message=rep.message)
            return CfdResult("report", name=self._report_dir.name, report=out, export_dir=self._report_dir)
        cs = self.case_settings(config)
        foil = self._foil
        if self.mode == "gci":
            from flow.cfd_gci import run_gci_study

            alphas_g, r = self._gci
            rep.stage("Estudo de malha (GCI) a " + ", ".join(f"α = {a:+.1f}°" for a in alphas_g))
            levels = ["fina", "média", "grossa"]
            study = run_gci_study(foil.x, foil.y, foil.name, alphas_g, fl.openfoam_workdir, cs, self._ms, ratio=r,
                                  workers=int(fl.openfoam_workers or 2), launcher=fl.openfoam_launcher,
                                  bashrc=fl.openfoam_bashrc or None, message=rep.message, cancelled=rep.cancelled,
                                  progress=lambda lvl, info: put(1000.0 * (levels.index(lvl) if lvl in levels else 0)
                                                                 + float(info.get("alpha", alphas_g[0])), info),
                                  export_dir=export_dir)
            return CfdResult("gci", name=foil.name, reynolds=cs.reynolds, gci=study)
        from dataclasses import replace

        from flow.openfoam import GOOD_STATUS, run_polar, save_polar_merged, saved_points

        rep.stage(f"{foil.name}: {len(self._alpha_list)} ângulos, Re = {cs.reynolds:,.0f}".replace(",", "."))
        pts = run_polar(foil.x, foil.y, foil.name, self._alpha_list, fl.openfoam_workdir, cs, self._ms,
                        workers=int(fl.openfoam_workers or 2), launcher=fl.openfoam_launcher,
                        bashrc=fl.openfoam_bashrc or None, message=rep.message, cancelled=rep.cancelled,
                        progress=put, export_dir=export_dir)
        saved = [p for p in pts if p.case_dir]
        polar_dir = Path(saved[0].case_dir).parent if saved else None
        path = save_polar_merged(pts, polar_dir, foil.name, cs.reynolds, outputs / "coefficients", model=cs.model)
        if path is None:
            rep.message("Nenhum ângulo deu resultado: polar não gravada. Veja o log.simpleFoam indicado acima.")
        # A polar inteira (esta rodada e as anteriores do mesmo perfil e Reynolds): é ela que fica no
        # gráfico e no relatório.
        main = [p for p in pts if not p.branch]
        desc = [p for p in pts if p.branch and p.status != "cancelado"]
        merged = {round(p.alpha, 4): p for p in (saved_points(polar_dir) if polar_dir is not None else [])}
        for p in main:
            if p.status not in ("cancelado", "pulado (pós-estol)") and not (
                    str(p.status).startswith("falhou") and round(p.alpha, 4) in merged):
                merged[round(p.alpha, 4)] = p
        if polar_dir is not None:
            dmerged = {round(p.alpha, 4): p for p in saved_points(polar_dir, branch="descida")}
            dmerged.update({round(p.alpha, 4): p for p in desc})
            desc = [dmerged[a] for a in sorted(dmerged)]
        if desc:
            from flow.openfoam import save_polar

            save_polar([replace(p, branch="") for p in desc if p.status in GOOD_STATUS] or
                       [replace(p, branch="") for p in desc], f"{foil.name}_descida", cs.reynolds,
                       outputs / "coefficients", include_unconverged=True)
        xf = None
        good_alphas = sorted(a for a, p in merged.items() if p.status in GOOD_STATUS)
        if good_alphas and not rep.cancelled():
            try:
                from flow.cfd_report import xfoil_at, xfoil_reference

                rep.stage("XFOIL de referência (transição)")
                ref = xfoil_reference(foil, good_alphas, cs.reynolds, cs.turbulence_intensity, config.xfoil,
                                      config.runtime, message=rep.message, boundary_layer=False)
                xf = {a: xfoil_at(ref, a) for a in good_alphas}
                xf = {a: v for a, v in xf.items() if v} or None
            except Exception as exc:  # noqa: BLE001 - referência opcional
                rep.message(f"XFOIL de referência indisponível ({exc}).")
        return CfdResult("polar", name=foil.name, reynolds=cs.reynolds,
                         points=[merged[a] for a in sorted(merged)] or main,
                         polar_file=Path(path) if path else None, export_dir=polar_dir, descent=desc, xfoil=xf)

    def _build_mesh(self, re: float, rep) -> CfdResult:
        import tempfile
        from dataclasses import asdict

        from flow.cfd_report import mesh_figures
        from flow.openfoam import c_grid, mesh_quality, quality_verdict

        rep.stage("Malha")
        foil, ms = self._foil, self._ms
        nodes, info = c_grid(foil.x, foil.y, re, ms)
        tmp = Path(tempfile.mkdtemp(prefix="fg_malha_"))
        (tmp / "constant").mkdir()
        np.savez(tmp / "constant" / "wall_geometry.npz", nodes=nodes, n_lw=info["n_lower_wake"],
                 i_te_up=info["i_te_up"])
        q = mesh_quality(nodes)
        rep.stage("Figuras da malha")
        figs = mesh_figures(tmp, tmp / "fig", {**asdict(ms), **info})
        return CfdResult("mesh", name=foil.name, reynolds=re,
                         mesh={"info": info, "summary": q["summary"], "issues": quality_verdict(q["summary"], ms),
                               "figures": figs})

    def on_success(self, result) -> None:
        self._poll()  # o que a thread mandou antes de terminar
        if not isinstance(result, CfdResult):
            return
        if result.kind == "polar":
            self._polar_result = result
        else:
            # Malha, GCI e relatório não substituem a polar (é ela que vai para o projeto).
            self.last_result = getattr(self, "_polar_result", None)
        if result.kind == "mesh":
            self._show_mesh_result(result.mesh)
            return
        if result.kind == "report":
            self._last_report = Path(result.report["html"])
            self.log.append_line("INFO", f"Relatório: {result.report['html']}")
            self._open_path(self._last_report)
            return
        if result.kind == "gci":
            from flow.cfd_gci import gci_summary_lines

            for line in gci_summary_lines(result.gci):
                self.log.append_line("INFO", "GCI " + line)
            self.log.append_line("INFO", f"Estudo gravado em {result.gci.get('path')}; entra no relatório da "
                                         "polar com o mesmo perfil e Reynolds.")
            return
        self.show_result(result)

    def show_result(self, result) -> None:
        if result is None or getattr(result, "kind", "") != "polar":
            return
        for p in result.points:
            self._live[float(p.alpha)] = p
        for p in getattr(result, "descent", None) or []:
            self._live_d[float(p.alpha)] = p
        if getattr(result, "xfoil", None):
            self._xfoil = result.xfoil
        self._name, self._re = result.name, result.reynolds
        self.to_sel.setEnabled(result.polar_file is not None)
        if result.polar_file is not None:
            self.log.append_line("INFO", f"Polar gravada em {result.polar_file}")
        if not self._rows or any(float(p.alpha) not in self._rows for p in result.points):
            self._reset_angles([(float(p.alpha), f"{p.alpha:+.1f}") for p in result.points])
        for p in result.points:
            self._final_row(float(p.alpha), p.status, p)
        for p in getattr(result, "descent", None) or []:
            k = row_key(p.alpha, "d")
            if k not in self._rows:
                self._merge_rows([k])
            self._final_row(k, p.status, p)
        self._draw_polar()
        self._analysis_views()
        if result.export_dir is not None:
            self._scan_cases(select=Path(result.points[0].case_dir) if result.points and
                             result.points[0].case_dir else None)

    def clear_result(self) -> None:
        super().clear_result()
        self._live = {}
        self.angles.setRowCount(0)
        self._rows = {}
        self.prog_summary.setText("Nenhuma polar rodando.")

    # -- progresso por ângulo (vem da thread do cálculo) -------------------- #
    def _merge_rows(self, alphas) -> None:
        """Acrescenta ``alphas`` à tabela (em ordem) e os marca como na fila, sem
        apagar o que os outros ângulos já mostram."""
        keep = {a: [self.angles.item(r, c).text() if self.angles.item(r, c) else "" for c in range(6)]
                for a, r in self._rows.items()}
        for a in alphas:
            keep[float(a)] = [key_label(float(a)), "na fila", "", "", "", ""]
        self.angles.setRowCount(0)
        self._rows = {}
        for a in sorted(keep):
            r = self.angles.rowCount()
            self.angles.insertRow(r)
            for c, text in enumerate(keep[a]):
                self.angles.setItem(r, c, QTableWidgetItem(text))
            self._color_state(self.angles.item(r, 1), keep[a][1])
            self._rows[a] = r
        self._t0 = time.time()
        self._update_summary()

    def _reset_angles(self, items) -> None:
        self.angles.setRowCount(0)
        self._rows = {}
        self._t0 = time.time()
        for a, label in items:
            r = self.angles.rowCount()
            self.angles.insertRow(r)
            self.angles.setItem(r, 0, QTableWidgetItem(label))
            st = QTableWidgetItem("na fila")
            self._color_state(st, "na fila")
            self.angles.setItem(r, 1, st)
            for c in range(2, 6):
                self.angles.setItem(r, c, QTableWidgetItem(""))
            self._rows[float(a)] = r
        self._update_summary()

    def _color_state(self, item: QTableWidgetItem, state: str) -> None:
        pal = getattr(self.app, "palette", None)
        key = "falhou" if state.startswith("falhou") else state
        role = STATE_COLORS.get(key, "text")
        fallback = {"muted": "#888888", "ok": "#5FB3F2", "warn": "#F0A030", "error": "#E36FA8", "text": "#CCCCCC"}
        color = getattr(pal, role, None) or fallback[role]
        font = item.font()
        font.setBold(role in ("text", "warn", "error") and key not in ("na fila", "cancelado"))
        item.setFont(font)
        item.setForeground(QColor(color))

    def _poll(self) -> None:
        n = 0
        try:
            while n < 400:
                kind, a, info = self._q.get_nowait()
                n += 1
                if kind == "prog":
                    self._on_angle(a, info)
        except queue.Empty:
            pass
        if self._polar_dirty:
            self._polar_dirty = False
            self._draw_polar()
        if getattr(self, "_conv_dirty", False) and time.time() - getattr(self, "_conv_t", 0.0) > 2.0:
            self._conv_dirty = False
            self._conv_t = time.time()
            g = self.deck.groups.get("Convergência")
            if g is not None and self.deck.tabs.currentIndex() == g["index"]:
                self.deck.refresh()

    # -- resíduos ao vivo e análises do ângulo selecionado ------------------------ #
    def _color_for(self, role: str) -> QColor:
        pal = getattr(self.app, "palette", None)
        fallback = {"muted": "#888888", "ok": "#5FB3F2", "warn": "#F0A030", "error": "#E36FA8", "text": "#CCCCCC"}
        return QColor(getattr(pal, role, None) or fallback[role])

    def _selection_changed(self) -> None:
        name = self.deck.tabs.tabText(self.deck.tabs.currentIndex())
        if name in ("Convergência", "Superfície"):
            self.deck.refresh()

    def _track(self, key: float, info: Dict[str, Any]) -> None:
        if info.get("restart"):
            self._res[key] = []
        if "ramp_until" in info:
            self._ramp[key] = int(info.get("ramp_until") or 0)
        res = info.get("residuals") or {}
        it = int(info.get("iteration") or 0)
        if info.get("state") == "rodando" and res and it:
            hist = self._res.setdefault(key, [])
            if not hist or it > hist[-1][0]:
                cl = info.get("cl")
                hist.append((it, dict(res), float(cl) if cl is not None else float("nan")))
            self._last_key = key
            self._conv_dirty = True

    def _selected_key(self) -> Optional[float]:
        rows = sorted({i.row() for i in self.angles.selectedIndexes()})
        if rows:
            for k, r in self._rows.items():
                if r == rows[0]:
                    return k
        return self._last_key if self._last_key is not None else (min(self._rows) if self._rows else None)

    def _point_of(self, key: Optional[float]):
        if key is None:
            return None
        a, desc = key_alpha(key)
        return (self._live_d if desc else self._live).get(a)

    def _paint_convergence(self, fig) -> None:
        from flow import cfd_post

        key = self._selected_key()
        if key is None:
            return
        pal = getattr(self.app, "palette", None)
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"))
        hist = self._res.get(key) or []
        res: Dict[str, np.ndarray] = {}
        it_cl, cl = np.array([]), np.array([])
        if hist:
            its = np.array([h[0] for h in hist], float)
            names = sorted({n for h in hist for n in h[1]})
            for n in names:
                res[n] = (its, np.array([h[1].get(n, np.nan) for h in hist], float))
            it_cl, cl = its, np.array([h[2] for h in hist], float)
        else:
            p = self._point_of(key)
            case = Path(p.case_dir) if p is not None and getattr(p, "case_dir", "") else None
            if case is not None and case.is_dir():
                log = case / ("log.simpleFoam.steady" if (case / "log.simpleFoam.steady").is_file()
                              else "log.simpleFoam")
                rh = cfd_post.residual_history(log)
                t = rh.get("Time", rh.get("iteration"))
                for n, v in rh.items():
                    if n not in ("Time", "iteration") and t is not None and len(v) == len(t):
                        res[n] = (np.asarray(t, float), np.asarray(v, float))
                mon = cfd_post.read_monitors(case / "monitors.csv")
                if mon and "Cl" in mon:
                    it_cl, cl = np.asarray(mon.get("Time", []), float), np.asarray(mon["Cl"], float)
                if not self._ramp.get(key):
                    self._ramp[key] = int(read_json_safe(case / "case_info.json").get("ramp_iterations") or 0)
        ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
        for k, (n, (t, v)) in enumerate(sorted(res.items())):
            m = np.isfinite(v) & (v > 0)
            if m.any():
                ax1.semilogy(t[m], v[m], color=series[k % len(series)], lw=1.2, label=n)
        ax1.set_ylabel("resíduo inicial")
        if res:
            ax1.legend(fontsize=7, ncol=4)
        m = np.isfinite(cl)
        if m.any():
            ax2.plot(it_cl[m], cl[m], color=series[1 % len(series)], lw=1.4)
        ax2.set_xlabel("iteração")
        ax2.set_ylabel("CL")
        ramp = self._ramp.get(key, 0)
        for ax in (ax1, ax2):
            if ramp:
                ax.axvline(ramp, color=getattr(pal, "muted", "#888888"), ls="--", lw=1.0)
        if ramp:
            ax1.text(ramp, ax1.get_ylim()[1], " fim do arranque suave", va="top", fontsize=8,
                     color=getattr(pal, "muted", "#888888"))
        ax1.set_title(f"α = {key_label(key)}°" + (" · ao vivo" if self.job.running and hist else ""))

    def _paint_surface(self, fig) -> None:
        key = self._selected_key()
        p = self._point_of(key)
        case = Path(p.case_dir) if p is not None and getattr(p, "case_dir", "") else None
        f = case / "superficie.npz" if case is not None else None
        if f is None or not f.is_file():
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Selecione na tabela um ângulo já calculado (com esta versão).", ha="center",
                    va="center", transform=ax.transAxes)
            ax.set_axis_off()
            return
        d = np.load(f)
        pal = getattr(self.app, "palette", None)
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73"))
        up = d["upper"].astype(bool)
        ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True)
        for mask, col, lab in ((up, series[1 % len(series)], "extradorso"), (~up, series[2 % len(series)],
                                                                             "intradorso")):
            o = np.argsort(d["x"][mask])
            x = d["x"][mask][o]
            ax1.plot(x, -d["cp"][mask][o], color=col, lw=1.3, label=lab)
            ax2.plot(x, d["cf"][mask][o], color=col, lw=1.2)
            ax3.plot(x, d["yplus"][mask][o], color=col, lw=1.2)
        for ax, xt, col in ((ax2, p.xtr_top, series[1 % len(series)]), (ax2, p.xtr_bot, series[2 % len(series)])):
            if math.isfinite(xt):
                for a_ in (ax1, ax2, ax3):
                    a_.axvline(xt, color=col, ls=":", lw=1.0)
        ax2.axhline(0, color=getattr(pal, "muted", "#888888"), lw=0.8)
        ax3.axhline(1.0, color=getattr(pal, "warn", "#E0A030"), ls="--", lw=1.0)
        ax1.set_ylabel("−Cp")
        ax2.set_ylabel("Cf")
        ax3.set_ylabel("y⁺")
        ax3.set_xlabel("x/c")
        ax1.legend(fontsize=8)
        ax1.set_title(f"α = {key_label(key)}° · pontilhado: transição (γ) · tracejado: y⁺ = 1")

    def _paint_transition(self, fig) -> None:
        pal = getattr(self.app, "palette", None)
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73", "#CC79A7"))
        pts = [self._live[a] for a in sorted(self._live)]
        a = np.array([p.alpha for p in pts], float)
        ax1, ax2 = fig.subplots(1, 2, sharey=True)
        xf = self._xfoil or {}
        for ax, attr, key, name in ((ax1, "xtr_top", "xtr_top", "Extradorso"), (ax2, "xtr_bot", "xtr_bot",
                                                                                   "Intradorso")):
            v = np.array([getattr(p, attr, float("nan")) for p in pts], float)
            m = np.isfinite(v)
            if m.any():
                ax.plot(a[m], v[m], color=series[1 % len(series)], marker="o", ms=4, label="RANS (γ)")
            if xf:
                ka = sorted(xf)
                ax.plot(ka, [xf[k].get(key, float("nan")) for k in ka], color=series[3 % len(series)],
                        marker="s", ms=4, ls="--", label="XFOIL (eᴺ)")
            ax.set_title(name)
            ax.set_xlabel("α [°]")
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)
        ax1.set_ylabel("x/c da transição")

    def _analysis_views(self) -> None:
        self.deck.set_views("Convergência", [
            ("Resíduos e CL", self._paint_convergence,
             "Do ângulo selecionado na tabela (ou do último que mudou); ao vivo durante a rodada.")])
        self.deck.set_views("Superfície", [
            ("Cp, Cf e y⁺", self._paint_surface, "Do ângulo selecionado: média da janela ao fim do ângulo.")])
        if any(math.isfinite(getattr(p, "xtr_top", float("nan"))) for p in self._live.values()) or self._xfoil:
            self.deck.set_views("Transição", [("Transição × α", self._paint_transition,
                                               "Pelo γ do RANS e pelo eᴺ do XFOIL no mesmo Reynolds.")])

    def _on_angle(self, alpha: float, info: Dict[str, Any]) -> None:
        if self.mode == "polar":
            alpha = row_key(alpha, info.get("branch", ""))
            if alpha not in self._rows:
                # Ângulo acrescentado pelo passo adaptativo ou ramo de descida.
                self._merge_rows([alpha])
                self._run_alphas = set(getattr(self, "_run_alphas", set())) | {alpha}
        r = self._rows.get(float(alpha))
        if r is None:
            return
        self._track(alpha, info)
        state = str(info.get("state", ""))
        key = "falhou" if state.startswith("falhou") else state
        it = int(info.get("iteration") or 0)
        mx = int(info.get("max_iterations") or 0)
        st = self.angles.item(r, 1)
        st.setText(state[:24])
        self._color_state(st, state)
        self.angles.item(r, 2).setText(f"{it}/{mx}" if mx and key in ("rodando", "URANS") else (str(it) if it else ""))
        cl = info.get("cl")
        parts = []
        if key in ("convergiu", "média estável", "limite de iterações", "oscilante", "URANS", "média (oscila)") \
                and info.get("point") is not None:
            self._final_row(alpha, state, info["point"], info.get("elapsed"))
            return
        if key == "pulado (pós-estol)":
            for c in (2, 3, 4):
                self.angles.item(r, c).setText("")
            self.angles.item(r, 5).setText("o CL já caiu depois do CLmax: não precisa rodar")
            self._update_summary()
            return
        if key == "URANS":
            parts.append(f"t = {float(info.get('t') or 0):.2f}/{float(info.get('t_end') or 0):g} c/U")
            co = info.get("courant")
            if co is not None:
                parts.append(f"Courant máx. {float(co):.1f}")
        elif key == "rodando":
            eta = info.get("eta")
            if eta is not None and math.isfinite(float(eta)):
                parts.append(f"faltam ≤{_fmt_time(eta)}")
            res = info.get("residuals") or {}
            if res:
                worst = max(res, key=res.get)
                target = (info.get("residual_targets") or {}).get(worst)
                parts.append(f"resíduo {res[worst]:.1e} ({worst}" + (f", alvo {target:.0e})" if target else ")"))
            if info.get("stopping"):
                parts.append("média estável, gravando")
            ramp = int(info.get("ramp_until") or 0)
            if ramp and it < ramp:
                parts.append(f"arranque suave até {ramp}")
            if info.get("warm_from"):
                parts.append(f"partindo de {info['warm_from']}")
        elif key in ("falhou", "cancelado"):
            parts.append(str(info.get("error") or "veja o Log")[:120])
        if info.get("elapsed") is not None:
            parts.append(_fmt_time(info.get("elapsed")))
        if cl is not None and math.isfinite(float(cl)):
            c = float(cl)
            self.angles.item(r, 3).setText(f"{c:.4f}" if abs(c) < 1e3 else "explodindo")
        cd = info.get("cd")
        if cd is not None and math.isfinite(float(cd)):
            self.angles.item(r, 4).setText(f"{float(cd):.5f}")
        self.angles.item(r, 5).setText("  ·  ".join(parts))
        self._update_summary()

    def _final_row(self, alpha: float, state: str, p, elapsed=None) -> None:
        r = self._rows.get(float(alpha))
        if r is None:
            return
        st = self.angles.item(r, 1)
        st.setText(state[:24])
        self._color_state(st, state)
        self.angles.item(r, 2).setText(str(int(getattr(p, "iterations", 0) or 0)))
        self.angles.item(r, 3).setText(f"{p.cl:.4f}" if math.isfinite(p.cl) else "—")
        self.angles.item(r, 4).setText(f"{p.cd:.5f}" if math.isfinite(p.cd) else "—")
        parts = [f"CM {p.cm:.4f}" if math.isfinite(p.cm) else ""]
        if math.isfinite(getattr(p, "cl_std", float("nan"))) and state in ("oscilante", "média estável", "URANS",
                                                                             "média (oscila)"):
            parts.append(f"σ(CL) {p.cl_std:.3f}")
        if getattr(p, "scheme", ""):
            parts.append(p.scheme)
        yp = getattr(p, "yplus_max", float("nan"))
        if math.isfinite(yp):
            parts.append(("⚠ " if yp > 2.0 else "") + f"y⁺ máx {yp:.1f}")
        xt = getattr(p, "xtr_top", float("nan"))
        if math.isfinite(xt):
            parts.append(f"transição ext. {xt:.2f}c")
        if elapsed is not None:
            parts.append(_fmt_time(elapsed))
        self.angles.item(r, 5).setText("  ·  ".join(x for x in parts if x))
        if math.isfinite(yp) and yp > 2.0:
            self.angles.item(r, 5).setForeground(self._color_for("warn"))
        a_, desc = key_alpha(alpha)
        if self.mode == "polar" and self.job.running and desc:
            self._live_d[a_] = p
            self._polar_dirty = True
        elif self.mode == "polar" and self.job.running:
            self._live[float(alpha)] = p
            self._name = self._foil.name
            self._re = float(self.re.get(0) or 0)
            self._polar_dirty = True
        self._update_summary()

    def _update_summary(self) -> None:
        if not self._rows:
            return
        run = getattr(self, "_run_alphas", None) or set(self._rows)
        states = [self.angles.item(r, 1).text() for a, r in self._rows.items() if a in run]
        final = FINAL_STATES
        done = sum(1 for s in states if s in final or s.startswith("falhou"))
        running = sum(1 for s in states if s in ("rodando", "preparando", "URANS") and s not in final)
        queued = sum(1 for s in states if s == "na fila")
        self.progress.set_progress(done, len(states), "", "")
        self.prog_summary.setText(f"{done}/{len(states)} concluídos · {running} rodando · {queued} na fila · "
                                  f"{_fmt_time(time.time() - getattr(self, '_t0', time.time()))}")

    # -- gráficos ---------------------------------------------------------- #
    def _draw_polar(self) -> None:
        if not self._live:
            return
        label = "AO VIVO · " if self.job.running else ""
        views = [("CL × α", lambda fig: self._plot(fig, "alpha", "cl"), label + "Cada ângulo entra quando termina."),
                 ("CL × CD", lambda fig: self._plot(fig, "cd", "cl"), "Polar de arrasto."),
                 ("CD × α", lambda fig: self._plot(fig, "alpha", "cd"), ""),
                 ("CM × α", lambda fig: self._plot(fig, "alpha", "cm"), "Momento em c/4."),
                 ("CL/CD × α", lambda fig: self._plot(fig, "alpha", "ld"), "")]
        self.deck.set_views("Polar", views)
        if "Convergência" not in self.deck.groups or "Transição" not in self.deck.groups:
            self._analysis_views()
        if self.deck.tabs.currentIndex() != self.deck.groups["Polar"]["index"] and self.job.running \
                and self.deck.tabs.tabText(self.deck.tabs.currentIndex()) not in ("Convergência", "Superfície"):
            self.deck.tabs.setCurrentIndex(self.deck.groups["Polar"]["index"])

    def _plot(self, fig, xk: str, yk: str) -> None:
        from flow.openfoam import GOOD_STATUS

        pal = getattr(self.app, "palette", None)
        series = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73"))
        pts = [self._live[a] for a in sorted(self._live)]

        def val(p, k):
            if k == "alpha":
                return p.alpha
            if k == "ld":
                return p.cl / p.cd if p.cd and math.isfinite(p.cd) and p.cd > 0 else float("nan")
            return getattr(p, k)

        x = np.array([val(p, xk) for p in pts], float)
        y = np.array([val(p, yk) for p in pts], float)
        ok = np.array([p.status in GOOD_STATUS for p in pts])
        ax = fig.add_subplot(111)
        if ok.any():
            ax.plot(x[ok], y[ok], color=series[1 % len(series)], marker="o", ms=5, lw=1.8, label="convergido")
        if (~ok).any():
            ax.plot(x[~ok], y[~ok], color=series[2 % len(series)], marker="x", ls="none", ms=8,
                    label="oscilante / não convergido")
        if yk == "cl" and xk == "alpha":
            err = np.array([getattr(p, "cl_std", float("nan")) for p in pts], float)
            m = ok & np.isfinite(err)
            if m.any():
                ax.errorbar(x[m], y[m], yerr=err[m], fmt="none", ecolor=series[1 % len(series)], alpha=0.5,
                            capsize=3)
        dpts = [self._live_d[a] for a in sorted(self._live_d) if math.isfinite(self._live_d[a].cl)]
        if dpts:
            xd = np.array([val(p, xk) for p in dpts], float)
            yd = np.array([val(p, yk) for p in dpts], float)
            ax.plot(xd, yd, color=series[3 % len(series)], marker="v", ms=6, lw=1.4, ls="--",
                    label="descida (histerese)")
        xf = self._xfoil or {}
        if xf and yk in ("cl", "cd", "cm") and xk in ("alpha", "cd"):
            ax_ = sorted(xf)
            xs = [a if xk == "alpha" else xf[a].get("cd", float("nan")) for a in ax_]
            ys = [xf[a].get(yk, float("nan")) for a in ax_]
            ax.plot(xs, ys, color=getattr(getattr(self.app, "palette", None), "muted", "#888888"), lw=1.2, ls=":",
                    label="XFOIL (mesmo Re, Ncrit pela Tu)")
        names = {"alpha": "α [°]", "cl": "CL", "cd": "CD", "cm": "CM", "ld": "CL/CD"}
        ax.set_xlabel(names[xk])
        ax.set_ylabel(names[yk])
        ax.legend(fontsize=8)
        n = len(self._rows) or len(pts)
        tag = f"  ·  ao vivo: {len(pts)}/{n} ângulos" if self.job.running else ""
        ax.set_title(f"{getattr(self, '_name', '')} · Re = {getattr(self, '_re', 0):,.0f} · RANS".replace(",", ".")
                     + tag)

    def _show_mesh_result(self, mesh: dict) -> None:
        info, summary, issues = mesh["info"], mesh["summary"], mesh["issues"]
        names = {"non_ortho": "Não ortogonalidade [°]", "skewness": "Assimetria equiangular",
                 "aspect": "Razão de aspecto", "growth": "Crescimento"}
        lines = [f"Elementos: {info['cells']:,}".replace(",", "."),
                 f"Superfície: {info['n_surface']} por face · esteira {info['n_wake']} por lado · normal "
                 f"{info['n_normal']}",
                 f"1ª célula {info['first_cell']:.3e} c (y⁺ alvo {info['y_plus']:g}) · domínio {info['radius']:g} c"]
        for k, nm in names.items():
            v = summary[k]
            lines.append(f"{nm}: máx. {v['max']:.4g} · média {v['mean']:.4g} · p99 {v['p99']:.4g}")
        lines.append("Dentro dos limites." if not issues else "Fora dos limites: " + "; ".join(issues))
        for ln in lines:
            self.log.append_line("WARNING" if issues and ln.startswith("Fora") else "INFO", ln)
        views = [(Path(p).stem.replace("malha_", "").replace("_", " ").capitalize(), image_painter(Path(p)), cap)
                 for p, cap in mesh["figures"]]
        self.deck.set_views("Malha", views)
        self.deck.tabs.setCurrentIndex(self.deck.groups["Malha"]["index"])
        self.mesh_info.setText(self.mesh_info.text().split("\n✔")[0].split("\n✘")[0] +
                               ("\n✔ malha dentro dos limites" if not issues else "\n✘ " + "; ".join(issues)))

    # -- campos dos ângulos salvos ------------------------------------------- #
    def _cases_root(self) -> Path:
        return Path(self.app.app_config.runtime.outputs_dir) / "openfoam"

    @staticmethod
    def _alpha_of(case: Path) -> float:
        try:
            return float(case.name[1:])
        except ValueError:
            return 0.0

    def _scan_cases(self, select: Optional[Path] = None) -> None:
        cases: Dict[str, Path] = {}
        root = self._cases_root()
        if root.is_dir():
            polars = [d for d in root.iterdir() if d.is_dir() and any(d.glob("a*/case.foam"))]

            def stamp(d: Path) -> float:
                return max((f.stat().st_mtime for f in d.glob("a*/case.foam")), default=0.0)

            for polar in sorted(polars, key=stamp, reverse=True):
                for foam in sorted(polar.glob("a*/case.foam"), key=lambda f: self._alpha_of(f.parent)):
                    cases[f"{polar.name} / {foam.parent.name}"] = foam.parent
        self._cases = cases
        current = self.case_combo.currentText()
        self.case_combo.blockSignals(True)
        self.case_combo.clear()
        self.case_combo.addItems(list(cases))
        key = None
        if select is not None:
            key = next((k for k, v in cases.items() if Path(v).resolve() == Path(select).resolve()), None)
        key = key or (current if current in cases else (next(iter(cases), None)))
        if key:
            self.case_combo.setCurrentText(key)
        self.case_combo.blockSignals(False)
        if cases:
            self.deck.set_views("Campos", [("Campos do ângulo", self._paint_fields,
                                            "Último instante salvo do caso: abra o case.foam da pasta no ParaView "
                                            "para linhas de corrente e cortes.", self._fields_ctl)])

    def _paint_fields(self, _fig):
        from flow.openfoam import build_rans_fields_figure

        case = self._cases.get(self.case_combo.currentText())
        if case is None:
            return None
        fig = build_rans_fields_figure(case, self._alpha_of(case), case.parent.name)
        from gui_qt.figure_theme import themify

        themify(fig, getattr(self.app, "palette", None))
        return fig

    # -- utilidades ----------------------------------------------------------- #
    @staticmethod
    def _open_path(path: Path) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _find_report(self) -> Optional[Path]:
        last = getattr(self, "_last_report", None)
        if last is not None and Path(last).is_file():
            return Path(last)
        root = self._cases_root()
        found = [f for d in (root.glob("*/relatorio") if root.is_dir() else []) for f in d.glob("relatorio_cfd_*.html")]
        return max(found, key=lambda f: f.stat().st_mtime) if found else None

    def _open_report(self) -> None:
        rep = self._find_report()
        if rep is None:
            QMessageBox.information(self, "Relatório", "Nenhum relatório gerado ainda: use “Relatório completo da "
                                                       "simulação”.")
            return
        pdf = rep.with_suffix(".pdf")
        self._open_path(pdf if pdf.is_file() else rep)

    def _open_report_folder(self) -> None:
        rep = self._find_report()
        folder = rep.parent if rep is not None else self._cases_root()
        if folder.is_dir():
            self._open_path(folder)

    def _open_case_folder(self) -> None:
        case = self._cases.get(self.case_combo.currentText())
        if case is not None:
            self._open_path(case)

    def _check(self) -> None:
        from flow.openfoam import check_openfoam

        cfg = self.app.app_config.copy()
        self.of_form.apply(cfg)
        self.of_status.setText("Verificando…")
        self.of_status.repaint()
        ok, msg = check_openfoam(cfg.flow.openfoam_launcher, cfg.flow.openfoam_bashrc or None)
        self.of_status.setText(("✔ " if ok else "✘ ") + msg)

    def _kill_orphans(self) -> None:
        from flow.openfoam import stop_orphans

        if self.job.running:
            QMessageBox.information(self, "OpenFOAM", "Há uma polar rodando: cancele antes.")
            return
        try:
            n = stop_orphans(self.app.app_config.flow.openfoam_launcher)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "OpenFOAM", str(exc))
            return
        msg = (f"{n} processo(s) simpleFoam/potentialFoam encerrado(s)." if n
               else "Nenhum simpleFoam esquecido rodando.")
        self.log.append_line("INFO", msg)
        self.of_status.setText(msg)

    def to_selection(self) -> None:
        path = getattr(self.last_result, "polar_file", None)
        if path is None:
            return
        target = Path(self.app.app_config.runtime.inputs_dir) / "profiles_selection"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / Path(path).name)
        self.app.set_status(f"Polar copiada para {target}: entra na próxima seleção.")

    def shutdown(self) -> None:
        from flow.openfoam import stop_all_solvers

        if self.job.running:
            self.job.cancel()
        stop_all_solvers()

"""Geometria da aeronave (interface PySide6).

Editor da aeronave usada por todas as análises 3D: arquivo, massa e CG,
superfícies, seções (editadas direto na tabela) e comandos, com a planta, as
vistas e o 3D atualizados a cada mudança.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QSplitter, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from aircraft.geometry import (
    SURFACE_HTAIL, SURFACE_VTAIL, SURFACE_WING, ControlSurface, LiftingSurface, Section, example_aircraft,
)
from gui_qt.aircraft_views import draw_view, plane_summary
from gui_qt.widgets import ComboBox, Card, ChartDeck, Choice, FormScroll, Grid, NumField, ResultScroll, TextField, hint, pill

KINDS = {SURFACE_WING: "asa", SURFACE_HTAIL: "empenagem horizontal", SURFACE_VTAIL: "vertical (deriva, endplate)"}
SECTION_COLS = [("y", "y [m]"), ("chord", "corda [m]"), ("offset", "recuo [m]"), ("twist", "torção [°]"),
                ("dihedral", "diedro [°]"), ("airfoil", "perfil")]
CONTROL_COLS = [("name", "comando"), ("hinge_chord", "dobradiça x/c"), ("y_start", "y inicial [m]"),
                ("y_end", "y final [m]"), ("antisymmetric", "antissim."), ("gain", "ganho"),
                ("max_deflection", "curso [°]"), ("up_deflection", "curso p/ cima [°]")]


def _num(text: str) -> Optional[float]:
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        return None


class _AirfoilDelegate(QStyledItemDelegate):
    """Coluna do perfil: caixa editável com os perfis da pasta."""

    def __init__(self, names_fn, parent=None) -> None:
        super().__init__(parent)
        self.names_fn = names_fn

    def createEditor(self, parent, option, index):  # noqa: N802 - API do Qt
        box = QComboBox(parent)
        box.setEditable(True)
        box.addItems(self.names_fn())
        return box

    def setEditorData(self, editor, index):  # noqa: N802
        editor.setCurrentText(index.data() or "")

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentText().strip())


class GeometryPage(QWidget):
    attr = "geometry_page"
    title = "Geometria da aeronave"

    def __init__(self, app: Any) -> None:
        super().__init__()
        self.app = app
        self.state = app.plane
        self.last_result = None
        self.surface_index = 0
        self._loading = False
        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(200)
        self._redraw.timeout.connect(self._refresh_views)
        self._build()
        self.state.changed.connect(self._state_changed)
        self._state_changed()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        head = QHBoxLayout()
        t = QLabel(self.title)
        t.setObjectName("PageTitle")
        head.addWidget(t)
        head.addWidget(pill("usada por todas as análises 3D"))
        head.addStretch(1)
        root.addLayout(head)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        scroll = FormScroll()
        holder = QWidget()
        form = QVBoxLayout(holder)
        form.setContentsMargins(0, 0, 8, 0)
        form.setSpacing(10)
        scroll.setWidget(holder)
        split.addWidget(scroll)

        # Arquivo
        c = Card("Aeronave")
        self.file = TextField("")
        c.add(self.file)
        row = QHBoxLayout()
        for text, fn in (("Abrir…", self._open), ("Salvar", self._save), ("Salvar como…", self._save_as),
                         ("Importar do XFLR5…", self._import_xflr5), ("Exemplo", self._example)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        g = Grid(2)
        self.name = g.add("Nome", TextField(""))
        self.name.setMinimumWidth(80)
        self.cg_x = g.add("CG x [m]", NumField(0.1, width=80))
        self.cg_z = g.add("CG z [m]", NumField(0.0, width=80))
        self.empty_mass = g.add("Massa vazia [kg]", NumField(3.0, width=80))
        c.add_layout(g)
        self.auto_mass = QCheckBox("Atualizar massa e CG quando outra página aplicar uma mudança")
        self.auto_mass.setToolTip("Endplate, winglet, empenagem ou asa nova: soma só a diferença, com as massas por m² de "
                                  "Estrutura. Editar as tabelas aqui à mão não muda a massa.")
        self.auto_mass.setChecked(True)
        self.auto_mass.toggled.connect(self._auto_mass)
        c.add(self.auto_mass)
        for w in (self.name, self.cg_x, self.cg_z, self.empty_mass):
            w.editingFinished.connect(self._plane_fields_changed)
        form.addWidget(c)

        # Fuselagem
        c = Card("Fuselagem")
        self.fus_on = QCheckBox("A aeronave tem fuselagem")
        self.fus_on.toggled.connect(self._fuselage_changed)
        c.add(self.fus_on)
        g = Grid(2)
        self.fus_len = g.add("Comprimento [m]", NumField(1.0, width=80))
        self.fus_w = g.add("Largura máxima [m]", NumField(0.12, width=80))
        self.fus_x = g.add("x do nariz [m] (vazio = estimado)", NumField("", width=80))
        self.fus_z = g.add("z do eixo [m]", NumField(0.0, width=80))
        self.fus_cd0 = g.add("CD0 extra (trem, frestas)", NumField(0.015, width=80))
        self.fus_munk = g.add("Fator de Munk", NumField(1.0, width=80))
        c.add_layout(g)
        c.add(hint("Posição e raio entram na vista 3D, na exportação STL e, com a opção ligada em Polar e "
                   "estabilidade › Modelo do VLM, no próprio VLM (upwash na raiz, sidewash na deriva)."))
        for w in (self.fus_len, self.fus_w, self.fus_x, self.fus_z, self.fus_cd0, self.fus_munk):
            w.editingFinished.connect(self._fuselage_changed)
        form.addWidget(c)

        # Trem de pouso
        c = Card("Trem de pouso")
        self.gear_on = QCheckBox("Definir o trem de pouso (usado na simulação 6-DOF)")
        self.gear_on.toggled.connect(self._gear_changed)
        c.add(self.gear_on)
        g = Grid(2)
        self.gear_kind = g.add("Tipo", Choice({"triciclo": "triciclo", "convencional": "convencional"}))
        self.gear_main = g.add("x do trem principal [m] (vazio = estimado)", NumField("", width=80))
        self.gear_third = g.add("x da bequilha [m] (vazio = estimado)", NumField("", width=80))
        self.gear_track = g.add("Bitola [m] (0 = 15 % de b)", NumField(0.0, width=80))
        self.gear_h = g.add("Altura do CG sobre o contato [m] (0 = do estudo)", NumField(0.0, width=80))
        self.gear_bumper = g.add("x do toque da cauda [m] (vazio = estimado)", NumField("", width=80))
        self.gear_defl = g.add("Deflexão estática das rodas [m]", NumField(0.02, width=80))
        self.gear_zeta = g.add("Amortecimento (ζ)", NumField(0.6, width=80))
        c.add_layout(g)
        c.add(hint("Com o trem definido aqui, Simulação 6-DOF usa estes valores no lugar dos do estudo."))
        self._gear_fields = (self.gear_kind, self.gear_main, self.gear_third, self.gear_track, self.gear_h,
                             self.gear_bumper, self.gear_defl, self.gear_zeta)
        for w in self._gear_fields:
            sig = getattr(w, "editingFinished", None) or getattr(w, "currentIndexChanged", None)
            if sig is not None:
                sig.connect(self._gear_changed)
        form.addWidget(c)

        # Superfície
        c = Card("Superfícies")
        row = QHBoxLayout()
        self.surface_box = ComboBox()
        self.surface_box.currentIndexChanged.connect(self._surface_selected)
        row.addWidget(self.surface_box, 1)
        for text, fn in (("+ superfície", self._add_surface), ("− superfície", self._remove_surface),
                         ("Duplicar", self._duplicate_surface)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        c.add_layout(row)
        g = Grid(2)
        self.s_name = g.add("Nome", TextField(""))
        self.s_kind = g.add("Tipo", Choice(KINDS))
        self.s_x = g.add("Posição x [m]", NumField(0.0, width=80))
        self.s_y = g.add("Posição y [m]", NumField(0.0, width=80))
        self.s_z = g.add("Posição z [m]", NumField(0.0, width=80))
        self.s_inc = g.add("Incidência [°]", NumField(0.0, width=80))
        self.s_nspan = g.add("Faixas na envergadura", NumField(16, "int", 80))
        self.s_nchord = g.add("Painéis na corda", NumField(6, "int", 80))
        self.s_tilt = g.add("Inclinação (vertical) [°]", NumField(0.0, width=80),
                            "Só em superfícies verticais: 0 = para cima, + = topo para fora, 180 = para baixo.")
        self.s_dist = g.add("Distribuição", Choice({"cosine": "cosseno (concentra na ponta)",
                                                     "uniform": "uniforme"}))
        c.add_layout(g)
        self.s_sym = QCheckBox("Simétrica (espelhada em y)")
        c.add(self.s_sym)
        for w in (self.s_name, self.s_x, self.s_y, self.s_z, self.s_inc, self.s_nspan, self.s_nchord, self.s_tilt):
            w.editingFinished.connect(self._surface_fields_changed)
        for w in (self.s_kind, self.s_dist):
            w.currentIndexChanged.connect(self._surface_fields_changed)
        self.s_sym.toggled.connect(self._surface_fields_changed)
        form.addWidget(c)

        # Seções
        c = Card("Seções da superfície")
        self.sections = self._table([h for _k, h in SECTION_COLS])
        self.sections.setItemDelegateForColumn(5, _AirfoilDelegate(self._airfoil_names, self.sections))
        self.sections.itemChanged.connect(self._sections_edited)
        c.add(self.sections)
        row = QHBoxLayout()
        for text, fn in (("+ seção", self._add_section), ("− seção", self._remove_section)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        c.add(hint("Clique duas vezes numa célula para editar. Entre duas seções a geometria é interpolada "
                   "linearmente e o perfil de uma nervura intermediária é a mistura dos vizinhos."))
        form.addWidget(c)

        # Comandos
        c = Card("Comandos da superfície")
        self.controls = self._table([h for _k, h in CONTROL_COLS])
        self.controls.itemChanged.connect(self._controls_edited)
        c.add(self.controls)
        row = QHBoxLayout()
        for text, fn in (("+ comando", self._add_control), ("− comando", self._remove_control)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        c.add_layout(row)
        c.add(hint("Comandos com o mesmo nome defletem juntos, mesmo em superfícies diferentes (elevon nas duas "
                   "semiasas, leme repartido). Positivo = bordo de fuga para baixo (horizontal) ou para a direita "
                   "(vertical). Ganho negativo inverte o sentido nesta superfície. Curso p/ cima só se for diferente "
                   "do curso para baixo; 0 = igual."))
        form.addWidget(c)
        form.addStretch(1)

        # Direita: vistas + resumo
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        self.deck = ChartDeck("Vistas")
        self.deck.available = True
        for key, label in (("top", "Planta (de cima)"), ("front", "Frente"), ("side", "Lado"), ("3d", "3D")):
            self.deck.add_view("Vistas", label, self._painter(key),
                               "Desenhado da geometria em uso; muda a cada edição. A superfície escolhida aparece "
                               "com traço mais grosso; o hachurado laranja é o trecho de cada comando.")
        rl.addWidget(self.deck, 4)
        card = Card("Resumo")
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        card.add(self.summary)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setObjectName("ErrorText")
        card.add(self.error)
        rl.addWidget(card, 0)
        split.addWidget(ResultScroll(right))
        split.setSizes([700, 740])

    def _table(self, headers: List[str]) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.setAlternatingRowColors(True)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                          | QAbstractItemView.AnyKeyPressed)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.setMinimumHeight(150)
        return t

    def set_palette(self, palette) -> None:
        self.palette = palette
        self.deck.set_palette(palette)
        self.error.setStyleSheet(f"color: {palette.error};")

    # ------------------------------------------------------------------ #
    # Estado ↔ tela
    # ------------------------------------------------------------------ #
    @property
    def plane(self):
        return self.state.aircraft

    def _surface(self) -> Optional[LiftingSurface]:
        if not self.plane.surfaces:
            return None
        return self.plane.surfaces[min(self.surface_index, len(self.plane.surfaces) - 1)]

    def _state_changed(self) -> None:
        self._loading = True
        try:
            p = self.plane
            self.file.set(self.state.file)
            self.name.set(p.name)
            self.cg_x.set(p.cg_x)
            self.cg_z.set(p.cg_z)
            self.empty_mass.set(p.empty_mass_kg)
            self.auto_mass.setChecked(bool(self.app.app_config.structure.mass.auto_update))
            self._fill_fuselage()
            self._fill_gear()
            self.surface_index = min(self.surface_index, max(len(p.surfaces) - 1, 0))
            self.surface_box.clear()
            for s in p.surfaces:
                self.surface_box.addItem(f"{s.name}  ·  {KINDS.get(s.kind, s.kind)}")
            self.surface_box.setCurrentIndex(self.surface_index)
            self._fill_surface()
        finally:
            self._loading = False
        self._after_edit(commit=False)

    def _fill_surface(self) -> None:
        s = self._surface()
        if s is None:
            return
        self.s_name.set(s.name)
        self.s_kind.set(s.kind)
        self.s_x.set(s.position[0])
        self.s_y.set(s.position[1])
        self.s_z.set(s.position[2])
        self.s_inc.set(s.incidence)
        self.s_nspan.set(s.n_span)
        self.s_nchord.set(s.n_chord)
        self.s_tilt.set(s.tilt)
        self.s_tilt.setEnabled(s.kind == SURFACE_VTAIL)
        self.s_dist.set(s.span_distribution)
        self.s_sym.setChecked(s.symmetric)
        self.sections.blockSignals(True)
        self.sections.setRowCount(0)
        for sec in s.sections:
            r = self.sections.rowCount()
            self.sections.insertRow(r)
            for c, (key, _h) in enumerate(SECTION_COLS):
                v = getattr(sec, key)
                self.sections.setItem(r, c, QTableWidgetItem(v if key == "airfoil" else f"{v:g}"))
        self.sections.blockSignals(False)
        self.controls.blockSignals(True)
        self.controls.setRowCount(0)
        for ctl in s.controls:
            r = self.controls.rowCount()
            self.controls.insertRow(r)
            for c, (key, _h) in enumerate(CONTROL_COLS):
                v = getattr(ctl, key)
                if key == "antisymmetric":
                    it = QTableWidgetItem("")
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                    it.setCheckState(Qt.Checked if v else Qt.Unchecked)
                else:
                    it = QTableWidgetItem(v if key == "name" else f"{v:g}")
                self.controls.setItem(r, c, it)
        self.controls.blockSignals(False)

    def _auto_mass(self, on: bool) -> None:
        self.app.app_config.structure.mass.auto_update = bool(on)

    def _after_edit(self, commit: bool = True) -> None:
        if commit:
            self.state.validate()
        self.summary.setText(plane_summary(self.plane) + f"  ·  {len(self.plane.surfaces)} superfície(s)")
        self.error.setText(("Geometria inválida: " + self.state.error) if self.state.error else "")
        self._redraw.start()
        if commit:
            # avisa as outras páginas sem recarregar esta
            self.state.changed.disconnect(self._state_changed)
            try:
                self.state.changed.emit()
            finally:
                self.state.changed.connect(self._state_changed)

    def _refresh_views(self) -> None:
        self.deck.refresh()

    def _painter(self, view: str):
        def paint(fig):
            pal = getattr(self, "palette", None)
            markers = {"CG": (self.plane.cg_x, "o", getattr(pal, "error", "#E36FA8"))}
            polar = getattr(getattr(self.app.pages.get("aircraft_tab"), "last_result", None), "polar", None)
            np_x = getattr(polar, "neutral_point", None)
            if np_x is not None and view != "3d":
                markers["ponto neutro (última análise)"] = (float(np_x), "^", getattr(pal, "accent", "#1F6FB5"))
            draw_view(fig, self.plane, pal, view, markers, highlight=self.surface_index)
        return paint

    # ------------------------------------------------------------------ #
    # Edição
    # ------------------------------------------------------------------ #
    def _plane_fields_changed(self) -> None:
        if self._loading:
            return
        p = self.plane
        p.name = self.name.get("") or p.name
        p.cg_x = self.cg_x.get(p.cg_x)
        p.cg_z = self.cg_z.get(p.cg_z)
        p.empty_mass_kg = self.empty_mass.get(p.empty_mass_kg)
        self._after_edit()

    def _fuselage_changed(self, *_):
        if self._loading:
            return
        from aircraft.geometry import Fuselage

        p = self.plane
        if not self.fus_on.isChecked():
            p.fuselage = None
        else:
            f = p.fuselage or Fuselage()
            f.length = max(self.fus_len.get(f.length) or f.length, 1e-3)
            f.max_width = max(self.fus_w.get(f.max_width) or f.max_width, 1e-3)
            x = self.fus_x.get(None)
            f.x_nose = float("nan") if x is None else float(x)
            f.z_axis = self.fus_z.get(f.z_axis)
            f.extra_cd0 = max(self.fus_cd0.get(f.extra_cd0), 0.0)
            f.munk_factor = max(self.fus_munk.get(f.munk_factor), 0.0)
            p.fuselage = f
        self._fill_fuselage()
        self._after_edit()

    def _gear_changed(self, *_):
        if self._loading:
            return
        import math

        from aircraft.geometry import LandingGear

        p = self.plane
        if not self.gear_on.isChecked():
            p.landing_gear = None
        else:
            g = p.landing_gear or LandingGear()
            g.kind = self.gear_kind.get() or g.kind

            def opt(field):
                v = field.get(None)
                return float("nan") if v is None else float(v)

            g.main_x, g.third_x, g.tail_bumper_x = opt(self.gear_main), opt(self.gear_third), opt(self.gear_bumper)
            g.track = max(self.gear_track.get(0.0) or 0.0, 0.0)
            g.cg_height = max(self.gear_h.get(0.0) or 0.0, 0.0)
            g.static_deflection_m = max(self.gear_defl.get(g.static_deflection_m) or g.static_deflection_m, 1e-3)
            g.damping_ratio = max(self.gear_zeta.get(g.damping_ratio) or 0.0, 0.0)
            p.landing_gear = g
            _ = math
        self._fill_gear()
        self._after_edit()

    def _fill_gear(self) -> None:
        import math

        old, self._loading = self._loading, True
        try:
            g = self.plane.landing_gear
            self.gear_on.setChecked(g is not None)
            for w in self._gear_fields:
                w.setEnabled(g is not None)
            if g is not None:
                self.gear_kind.set(g.kind)
                for w, v in ((self.gear_main, g.main_x), (self.gear_third, g.third_x),
                             (self.gear_bumper, g.tail_bumper_x)):
                    w.set("" if not math.isfinite(v) else v)
                self.gear_track.set(g.track)
                self.gear_h.set(g.cg_height)
                self.gear_defl.set(g.static_deflection_m)
                self.gear_zeta.set(g.damping_ratio)
        finally:
            self._loading = old

    def _fill_fuselage(self) -> None:
        import math

        old, self._loading = self._loading, True
        try:
            f = self.plane.fuselage
            self.fus_on.setChecked(f is not None)
            for w in (self.fus_len, self.fus_w, self.fus_x, self.fus_z, self.fus_cd0, self.fus_munk):
                w.setEnabled(f is not None)
            if f is not None:
                self.fus_len.set(f.length)
                self.fus_w.set(f.max_width)
                self.fus_x.set("" if not math.isfinite(f.x_nose) else f.x_nose)
                self.fus_z.set(f.z_axis)
                self.fus_cd0.set(f.extra_cd0)
                self.fus_munk.set(f.munk_factor)
        finally:
            self._loading = old

    def _surface_selected(self, index: int) -> None:
        if self._loading or index < 0:
            return
        self.surface_index = index
        self._loading = True
        try:
            self._fill_surface()
        finally:
            self._loading = False
        self._redraw.start()

    def _surface_fields_changed(self, *_):
        if self._loading:
            return
        s = self._surface()
        if s is None:
            return
        s.name = self.s_name.get("") or s.name
        s.kind = self.s_kind.get()
        s.position = (self.s_x.get(s.position[0]), self.s_y.get(s.position[1]), self.s_z.get(s.position[2]))
        s.incidence = self.s_inc.get(s.incidence)
        s.n_span = max(2, self.s_nspan.get(s.n_span))
        s.n_chord = max(1, self.s_nchord.get(s.n_chord))
        s.tilt = self.s_tilt.get(s.tilt) if s.kind == SURFACE_VTAIL else 0.0
        self.s_tilt.setEnabled(s.kind == SURFACE_VTAIL)
        s.span_distribution = self.s_dist.get()
        s.symmetric = self.s_sym.isChecked()
        self._loading = True
        try:
            self.surface_box.setItemText(self.surface_index, f"{s.name}  ·  {KINDS.get(s.kind, s.kind)}")
        finally:
            self._loading = False
        self._after_edit()

    def _sections_edited(self, item: QTableWidgetItem) -> None:
        s = self._surface()
        if s is None or self._loading:
            return
        r, c = item.row(), item.column()
        key = SECTION_COLS[c][0]
        if r >= len(s.sections):
            return
        sec = s.sections[r]
        if key == "airfoil":
            sec.airfoil = item.text().strip()
        else:
            v = _num(item.text())
            if v is None:
                self.sections.blockSignals(True)
                item.setText(f"{getattr(sec, key):g}")
                self.sections.blockSignals(False)
                return
            setattr(sec, key, v)
        if key == "y":
            s.sections.sort(key=lambda x: x.y)
            self._loading = True
            try:
                self._fill_surface()
            finally:
                self._loading = False
        self._after_edit()

    def _controls_edited(self, item: QTableWidgetItem) -> None:
        s = self._surface()
        if s is None or self._loading:
            return
        r, c = item.row(), item.column()
        if r >= len(s.controls):
            return
        ctl = s.controls[r]
        key = CONTROL_COLS[c][0]
        if key == "antisymmetric":
            ctl.antisymmetric = item.checkState() == Qt.Checked
        elif key == "name":
            ctl.name = item.text().strip() or ctl.name
        else:
            v = _num(item.text())
            if v is None:
                self.controls.blockSignals(True)
                item.setText(f"{getattr(ctl, key):g}")
                self.controls.blockSignals(False)
                return
            setattr(ctl, key, v)
        self._after_edit()

    def _add_surface(self) -> None:
        self.plane.surfaces.append(LiftingSurface(
            name=f"superfície {len(self.plane.surfaces) + 1}", kind=SURFACE_HTAIL,
            sections=[Section(y=0.0, chord=0.15), Section(y=0.25, chord=0.12)], position=(0.7, 0.0, 0.0),
            n_span=8, n_chord=4))
        self.surface_index = len(self.plane.surfaces) - 1
        self.state.touch()

    def _duplicate_surface(self) -> None:
        s = self._surface()
        if s is None:
            return
        twin = copy.deepcopy(s)
        twin.name = f"{s.name} (cópia)"
        self.plane.surfaces.append(twin)
        self.surface_index = len(self.plane.surfaces) - 1
        self.state.touch()

    def _remove_surface(self) -> None:
        s = self._surface()
        if s is None:
            return
        if s.kind == SURFACE_WING and sum(1 for x in self.plane.surfaces if x.kind == SURFACE_WING) <= 1:
            QMessageBox.warning(self, "Aeronave", "A aeronave precisa de ao menos uma asa principal.")
            return
        self.plane.surfaces.remove(s)
        self.surface_index = 0
        self.state.touch()

    def _add_section(self) -> None:
        s = self._surface()
        if s is None:
            return
        last = s.sections[-1]
        s.sections.append(Section(y=last.y + 0.20, chord=last.chord * 0.85, offset=last.offset, twist=last.twist,
                                  dihedral=last.dihedral, airfoil=last.airfoil))
        self._reload_surface()

    def _remove_section(self) -> None:
        s = self._surface()
        rows = sorted({i.row() for i in self.sections.selectedIndexes()})
        if s is None or not rows:
            QMessageBox.information(self, "Seções", "Selecione a seção na tabela.")
            return
        if len(s.sections) <= 2:
            QMessageBox.warning(self, "Seções", "Uma superfície precisa de ao menos duas seções.")
            return
        del s.sections[rows[0]]
        self._reload_surface()

    def _add_control(self) -> None:
        s = self._surface()
        if s is None:
            return
        name = {SURFACE_HTAIL: "profundor", SURFACE_VTAIL: "leme"}.get(s.kind, "aileron")
        s.controls.append(ControlSurface(name=name, hinge_chord=0.75, y_start=0.0 if s.kind != SURFACE_WING
                                         else 0.6 * s.sections[-1].y, y_end=s.sections[-1].y,
                                         antisymmetric=s.kind == SURFACE_WING, max_deflection=20.0))
        self._reload_surface()

    def _remove_control(self) -> None:
        s = self._surface()
        rows = sorted({i.row() for i in self.controls.selectedIndexes()})
        if s is None or not rows:
            QMessageBox.information(self, "Comandos", "Selecione o comando na tabela.")
            return
        del s.controls[rows[0]]
        self._reload_surface()

    def _reload_surface(self) -> None:
        self._loading = True
        try:
            self._fill_surface()
        finally:
            self._loading = False
        self._after_edit()

    def _airfoil_names(self) -> List[str]:
        names = set()
        cfg = self.app.app_config
        for sub in ("profiles_aircraft", "profiles_selection"):
            folder = Path(cfg.runtime.inputs_dir) / sub
            if folder.is_dir():
                names |= {p.stem for p in folder.iterdir() if p.suffix.lower() in (".dat", ".txt")}
        names |= set(self.plane.airfoil_names())
        return sorted(n for n in names if n)

    # ------------------------------------------------------------------ #
    # Arquivo
    # ------------------------------------------------------------------ #
    def _open(self) -> None:
        from aircraft.geometry import Aircraft

        path, _ = QFileDialog.getOpenFileName(self, "Aeronave", self.file.get("") or "", "YAML (*.yaml *.yml)")
        if not path:
            return
        try:
            plane = Aircraft.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Aeronave", f"Não foi possível ler o arquivo:\n{exc}")
            return
        self.surface_index = 0
        self.state.set(plane, path)

    def _save(self, path: Optional[str] = None) -> None:
        target = path or self.file.get("").strip() or "config/aeronave.yaml"
        try:
            self.plane.validate()
            out = self.plane.save(target)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Aeronave", f"Não foi possível salvar:\n{exc}")
            return
        self.state.file = str(target)
        self.file.set(str(target))
        self.app.set_status(f"Aeronave gravada em {out}.")

    def _save_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Salvar aeronave", self.file.get("") or "aeronave.yaml",
                                              "YAML (*.yaml)")
        if path:
            self._save(path)

    def _import_xflr5(self) -> None:
        from aircraft.xflr5 import import_plane

        path, _ = QFileDialog.getOpenFileName(self, "Plano do XFLR5", "", "XML (*.xml)")
        if not path:
            return
        try:
            plane, warnings = import_plane(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "XFLR5", f"Não foi possível importar:\n{exc}")
            return
        self.surface_index = 0
        self.state.set(plane)
        if warnings:
            QMessageBox.warning(self, "XFLR5", "\n\n".join(warnings[:6]))

    def _example(self) -> None:
        self.surface_index = 0
        self.state.set(example_aircraft())

    # contrato mínimo com a janela
    def load_from_config(self, config) -> None:
        pass

    def clear_result(self) -> None:
        pass

    def apply_to_config(self, config) -> None:
        self.state.apply_to_config(config)

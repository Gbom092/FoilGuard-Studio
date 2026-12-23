"""Formulários declarativos ligados à configuração (interface PySide6).

Cada campo diz *onde* mora na configuração (``"performance.mission.runway_length_m"``)
e como mostrar; o formulário monta os cartões, carrega da configuração e
devolve para ela. Assim as páginas que são "parâmetros + rodar" ficam numa
lista de campos, e o caminho na configuração é o mesmo da interface clássica.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from gui_qt.widgets import Card, Choice, Grid, NumField, TextField, hint


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    return obj


def set_path(obj: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    if isinstance(obj, dict):
        obj[parts[-1]] = value
    else:
        setattr(obj, parts[-1], value)


def parse_floats(text: str) -> List[float]:
    out: List[float] = []
    for token in (text or "").replace(";", " ").replace(", ", " ").split():
        token = token.strip().strip(",").replace(",", ".")
        if not token:
            continue
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


class RangeField(QWidget):
    """Par mínimo–máximo."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.lo, self.hi = NumField("", width=70), NumField("", width=70)
        row.addWidget(self.lo)
        row.addWidget(QLabel("a"))
        row.addWidget(self.hi)
        row.addStretch(1)
        for f in (self.lo, self.hi):
            f.editingFinished.connect(self.changed.emit)

    def get(self, scale: float = 1.0):
        a, b = self.lo.get(None), self.hi.get(None)
        return None if a is None or b is None else [a / scale, b / scale]

    def set(self, value, scale: float = 1.0) -> None:
        a, b = (list(value) + [None, None])[:2] if value is not None else (None, None)
        self.lo.set(None if a is None else a * scale)
        self.hi.set(None if b is None else b * scale)


class MultiField(QWidget):
    """Várias opções marcáveis; o valor é a lista das marcadas."""

    changed = Signal()

    def __init__(self, options: Mapping[Any, str]) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.boxes = {}
        for key, label in options.items():
            box = QCheckBox(label)
            box.toggled.connect(lambda *_: self.changed.emit())
            row.addWidget(box)
            self.boxes[key] = box
        row.addStretch(1)

    def get(self):
        return [k for k, b in self.boxes.items() if b.isChecked()]

    def set(self, value) -> None:
        chosen = set(value or [])
        for k, b in self.boxes.items():
            b.blockSignals(True)
            b.setChecked(k in chosen)
            b.blockSignals(False)


@dataclass
class F:
    """Um campo: caminho na configuração, rótulo e tipo.

    ``kind``: ``float``, ``int``, ``bool``, ``choice`` (``options`` = valor→rótulo),
    ``text``, ``list`` (números separados por vírgula) ou ``file``.
    ``scale``: valor mostrado = valor guardado × ``scale`` (ex.: m → pol).
    ``wide``: ocupa a linha toda. ``minimum``: piso aplicado ao salvar.
    """

    path: str
    label: str
    kind: str = "float"
    tip: str = ""
    options: Optional[Mapping[Any, str]] = None
    scale: float = 1.0
    wide: bool = False
    minimum: Optional[float] = None
    keep_if_empty: bool = True
    file_filter: str = "Todos (*.*)"


@dataclass
class S:
    """Um cartão do formulário."""

    title: str
    fields: Sequence[F] = ()
    note: str = ""
    collapsible: bool = False
    open: bool = True
    columns: int = 2
    #: Caminho de um booleano que liga/desliga os campos do cartão (o
    #: próprio campo bool deve estar em ``fields``).
    switch: str = ""


class Form:
    """Monta cartões a partir de :class:`S` e liga os campos à configuração."""

    def __init__(self, sections: Sequence[S]) -> None:
        self.sections = list(sections)
        self.widgets: Dict[str, Any] = {}
        self.specs: Dict[str, F] = {}
        self.cards: List[Card] = []
        self._switches: List[Tuple[QCheckBox, List[QWidget]]] = []

    # ------------------------------------------------------------------ #
    def build(self, layout: QVBoxLayout) -> None:
        for sec in self.sections:
            card = Card(sec.title, collapsible=sec.collapsible, open=sec.open)
            body: List[QWidget] = []
            bools = [f for f in sec.fields if f.kind == "bool"]
            others = [f for f in sec.fields if f.kind != "bool"]
            switch_box = None
            for f in bools:
                box = QCheckBox(f.label)
                if f.tip:
                    box.setToolTip(f.tip)
                self._register(f, box)
                card.add(box)
                if sec.switch and f.path == sec.switch:
                    switch_box = box
                else:
                    body.append(box)
            grid = Grid(sec.columns)
            wide_rows: List[F] = []
            for f in others:
                if f.wide or f.kind in ("text", "list", "file", "range", "multi"):
                    wide_rows.append(f)
                    continue
                w = self._make(f)
                grid.add(f.label, w, f.tip)
                body.append(w)
            if grid.count():
                card.add_layout(grid)
            if wide_rows:
                g1 = Grid(1)
                for f in wide_rows:
                    w = self._make(f)
                    g1.add(f.label, w, f.tip)
                    body.append(w)
                card.add_layout(g1)
            if sec.note:
                card.add(hint(sec.note))
            if switch_box is not None:
                self._switches.append((switch_box, body))
                switch_box.toggled.connect(lambda on, ws=body: [w.setEnabled(on) for w in ws])
            layout.addWidget(card)
            self.cards.append(card)

    def _register(self, f: F, w: Any) -> None:
        self.widgets[f.path] = w
        self.specs[f.path] = f

    def _make(self, f: F) -> QWidget:
        if f.kind == "choice":
            w = Choice(dict(f.options or {}))
        elif f.kind == "range":
            w = RangeField()
        elif f.kind == "multi":
            w = MultiField(dict(f.options or {}))
        elif f.kind in ("text", "list"):
            w = TextField("")
        elif f.kind == "file":
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            edit = TextField("")
            btn = QPushButton("Procurar…")
            btn.clicked.connect(lambda _=False, e=edit, flt=f.file_filter: _browse(e, flt))
            row.addWidget(edit, 1)
            row.addWidget(btn)
            self._register(f, edit)
            return holder
        else:
            w = NumField("", "int" if f.kind == "int" else "float", 80)
        self._register(f, w)
        return w

    # ------------------------------------------------------------------ #
    def load(self, config: Any) -> None:
        quiet, self._quiet = self._quiet, True
        try:
            self._load(config)
        finally:
            self._quiet = quiet

    def _load(self, config: Any) -> None:
        for path, w in self.widgets.items():
            f = self.specs[path]
            try:
                value = get_path(config, path)
            except (AttributeError, KeyError):
                continue
            if f.kind == "bool":
                w.setChecked(bool(value))
            elif f.kind == "range":
                w.set(value, f.scale)
            elif f.kind in ("choice", "multi"):
                w.set(value)
            elif f.kind == "list":
                w.set(", ".join(f"{v * f.scale:g}" for v in (value or [])))
            elif f.kind in ("text", "file"):
                w.set(value or "")
            else:
                w.set(None if value is None else value * f.scale)
        for box, body in self._switches:
            for w in body:
                w.setEnabled(box.isChecked())

    def apply(self, config: Any) -> None:
        for path in self.widgets:
            self.apply_path(config, path)

    # -- campos compartilhados entre páginas ----------------------------- #
    def watch(self, callback: Callable[["Form", str], None]) -> None:
        """``callback(form, caminho)`` a cada mudança feita pelo usuário."""
        for path, w in self.widgets.items():
            fire = (lambda *_a, p=path: None if self._quiet else callback(self, p))
            if isinstance(w, (RangeField, MultiField)):
                w.changed.connect(fire)
            elif isinstance(w, QCheckBox):
                w.toggled.connect(fire)
            elif isinstance(w, Choice):
                w.currentIndexChanged.connect(fire)
            else:
                w.editingFinished.connect(fire)

    _quiet = False

    def load_path(self, config: Any, path: str) -> None:
        if path not in self.widgets:
            return
        self._quiet = True
        try:
            sub = Form([])
            sub.widgets = {path: self.widgets[path]}
            sub.specs = {path: self.specs[path]}
            sub._load(config)
        finally:
            self._quiet = False
        for box, body in self._switches:
            for w in body:
                w.setEnabled(box.isChecked())

    def apply_path(self, config: Any, path: str) -> None:
        w = self.widgets[path]
        f = self.specs[path]
        try:
            get_path(config, path)
        except (AttributeError, KeyError):
            return
        if f.kind == "bool":
            value = w.isChecked()
        elif f.kind == "range":
            value = w.get(f.scale)
            if value is None:
                return
        elif f.kind == "multi":
            value = w.get()
            if not value and f.keep_if_empty:
                return
        elif f.kind == "choice":
            value = w.get()
        elif f.kind == "list":
            value = [v / f.scale for v in parse_floats(w.get(""))]
            if not value and f.keep_if_empty:
                return
        elif f.kind in ("text", "file"):
            value = (w.get("") or "").strip()
        else:
            shown = w.get(None)
            if shown is None:
                return
            value = shown / f.scale
            if f.kind == "int":
                value = int(round(value))
            if f.minimum is not None:
                value = max(f.minimum, value)
        set_path(config, path, value)

    def widget(self, path: str) -> Any:
        return self.widgets[path]


def _browse(edit: TextField, file_filter: str) -> None:
    path, _ = QFileDialog.getOpenFileName(edit, "Escolher arquivo", edit.get("") or "", file_filter)
    if path:
        edit.set(path)

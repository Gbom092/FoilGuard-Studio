"""A aeronave em uso, compartilhada por todas as páginas da interface PySide6.

Na interface clássica a aeronave mora na aba "Polar e estabilidade"; aqui ela
mora na janela (``app.plane``), a Geometria edita e as análises leem uma
cópia validada. Ao salvar o projeto ela vai junto (``project.aircraft``), como
na clássica.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QObject, Signal

from aircraft.geometry import Aircraft, example_aircraft
from core.logging_setup import get_logger

logger = get_logger(__name__)


class PlaneState(QObject):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.aircraft: Aircraft = example_aircraft()
        self.file: str = "config/aeronave.yaml"
        self.error: str = ""

    # ------------------------------------------------------------------ #
    def load_from_config(self, config: Any) -> None:
        embedded = getattr(getattr(config, "project", None), "aircraft", None) or {}
        self.file = str(getattr(config.performance, "aircraft_file", "") or self.file)
        loaded = False
        if embedded:
            try:
                plane = Aircraft.from_dict(embedded)
                plane.validate()
                self.aircraft = plane
                loaded = True
            except Exception as error:  # noqa: BLE001
                logger.warning("Geometria guardada no projeto não carregou (%s); usando o arquivo.", error)
        if not loaded and Path(self.file).is_file():
            try:
                self.aircraft = Aircraft.load(self.file)
            except Exception as error:  # noqa: BLE001
                logger.warning("Aeronave não carregada: %s", error)
        self.validate()
        self.changed.emit()

    def apply_to_config(self, config: Any) -> None:
        config.performance.aircraft_file = self.file
        try:
            config.project.aircraft = self.aircraft.to_dict()
        except Exception as error:  # noqa: BLE001
            logger.warning("Geometria não incluída no projeto: %s", error)

    # ------------------------------------------------------------------ #
    def set(self, aircraft: Aircraft, file: Optional[str] = None) -> None:
        self.aircraft = aircraft
        if file is not None:
            self.file = file
        self.validate()
        self.changed.emit()

    def apply_design(self, new: Aircraft, config: Any, analysis: Any = None, move_cg: bool = True) -> str:
        """Põe na Geometria uma aeronave mudada por uma análise.

        Com a opção ligada, massa vazia e CG acompanham as superfícies que
        mudaram. Devolve o que dizer ao usuário."""
        from structure.mass_change import spar_per_metre, with_mass

        old, note = self.aircraft, "Massa e CG não mudam."
        if not config.structure.mass.auto_update:
            note = "Massa e CG não foram recalculados (a opção está desligada na Geometria)."
        else:
            try:
                plane, change = with_mass(old, new, config.structure.mass, move_cg, spar_per_metre(analysis))
                if change.matters:
                    plane.empty_mass_kg = round(plane.empty_mass_kg, 4)     # 0,1 g e 0,1 mm bastam
                    plane.cg_x, plane.cg_z = round(plane.cg_x, 4), round(plane.cg_z, 4)
                    new = plane
                    note = f"Atualizado: {change.text(move_cg)}."
                    if config.performance.flight.items:
                        note += " A planilha de Peso e balanceamento não muda sozinha: ajuste os itens lá."
            except Exception as error:  # noqa: BLE001 - a geometria vale mesmo sem a conta de massa
                logger.warning("Massa e CG não recalculados: %s", error)
                note = f"Massa e CG não foram recalculados: {error}."
        self.set(new)
        return note

    def touch(self) -> None:
        """A geometria foi editada no lugar."""
        self.validate()
        self.changed.emit()

    def validate(self) -> bool:
        try:
            self.aircraft.validate()
            self.error = ""
            return True
        except Exception as error:  # noqa: BLE001
            self.error = str(error)
            return False

    def copy(self) -> Aircraft:
        """Cópia validada para uma análise (levanta erro se a geometria for inválida)."""
        plane = copy.deepcopy(self.aircraft)
        plane.validate()
        return plane


def describe(plane: Aircraft) -> str:
    try:
        wing = plane.wing
        foils = sorted({s.airfoil for s in wing.sections if s.airfoil})
        controls = [c.name for s in plane.surfaces for c in s.controls]
        text = (f"envergadura {plane.reference_span:.3f} m, área {plane.reference_area:.4f} m², "
                f"AR {wing.aspect_ratio:.2f}, CMA {plane.reference_chord:.3f} m; perfis {', '.join(foils) or '—'}; "
                f"superfícies: {', '.join(s.name for s in plane.surfaces)}; comandos: "
                f"{', '.join(controls) if controls else 'nenhum'}; CG x = {plane.cg_x:.3f} m, "
                f"massa vazia {plane.empty_mass_kg:.2f} kg.")
        # Vírgula decimal só entre algarismos; nomes de perfil ficam como estão.
        return f"{plane.name}: " + re.sub(r"(?<= )(\d+)\.(\d+)(?= (?:m²|m\b|kg\b)|[,;])", r"\1,\2", text)
    except Exception as exc:  # noqa: BLE001
        return f"Aeronave inválida: {exc}"

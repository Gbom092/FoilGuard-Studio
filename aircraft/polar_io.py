"""Troca de dados com o XFLR5 e o AVL.

* :func:`read_xflr5_polar`: polar de avião exportada pelo XFLR5 (``.txt`` ou
  ``.csv``), para sobrepor à polar 3D do programa.
* :func:`write_avl`: arquivo ``.avl`` (geometria) para conferir no AVL.
* :func:`write_xflr5_plane`: plano ``.xml`` que o XFLR5 importa (e que
  :func:`aircraft.xflr5.import_plane` lê de volta).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from xml.sax.saxutils import escape

import numpy as np

from aircraft.geometry import SURFACE_HTAIL, SURFACE_VTAIL, SURFACE_WING, Aircraft, LiftingSurface

ALIASES = {"alpha": ("alpha", "aoa", "a"), "cl": ("cl",), "cd": ("cd", "cdtot"), "cdi": ("cdi",),
           "cm": ("cm", "cmy"), "cdv": ("cdv",)}


@dataclass
class ExternalPolar:
    name: str
    columns: Dict[str, np.ndarray] = field(default_factory=dict)
    source: str = ""

    def get(self, key: str) -> np.ndarray:
        return self.columns.get(key, np.empty(0))

    @property
    def alpha(self) -> np.ndarray:
        return self.get("alpha")


def read_xflr5_polar(path: Path | str) -> ExternalPolar:
    """Lê a polar de avião exportada pelo XFLR5 (ou qualquer tabela com
    cabeçalho ``alpha … CL … CD … Cm``).

    O XFLR5 grava algumas linhas de cabeçalho livre, depois uma linha com os
    nomes das colunas e os valores separados por espaços (``.txt``) ou
    vírgulas (``.csv``).
    """
    file = Path(path)
    text = file.read_text(encoding="utf-8", errors="replace").splitlines()
    header: Optional[List[str]] = None
    rows: List[List[float]] = []
    for line in text:
        raw = line.strip()
        if not raw:
            continue
        parts = [p for p in re.split(r"[,;\s]+", raw) if p]
        if header is None:
            low = [p.lower() for p in parts]
            if any(p in ("alpha", "aoa") for p in low) and "cl" in low:
                header = low
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            if rows:
                break
            continue
        if len(vals) >= 2:
            rows.append(vals)
    if header is None or not rows:
        raise ValueError(f"{file.name}: não achei a tabela (linha com 'alpha' e 'CL' seguida de números).")
    width = min(len(header), min(len(r) for r in rows))
    data = np.array([r[:width] for r in rows], float)
    cols: Dict[str, np.ndarray] = {}
    for key, names in ALIASES.items():
        for i, h in enumerate(header[:width]):
            if h in names and key not in cols:
                cols[key] = data[:, i]
    if "alpha" not in cols or "cl" not in cols:
        raise ValueError(f"{file.name}: colunas alpha e CL não encontradas.")
    if "cd" not in cols and "cdi" in cols:
        cols["cd"] = cols["cdi"] + cols.get("cdv", 0.0)
    order = np.argsort(cols["alpha"])
    cols = {k: v[order] for k, v in cols.items()}
    return ExternalPolar(file.stem, cols, str(file))


def compare_rows(polar, ext: ExternalPolar) -> List[Dict[str, object]]:
    """Diferenças ponto a ponto (interpolando a polar externa nos α do programa)."""
    rows = []
    a = ext.alpha
    for p in polar.points:
        if a.size < 2 or not (a[0] - 1e-9 <= p.alpha <= a[-1] + 1e-9):
            continue
        row = {"α [°]": round(p.alpha, 3), "CL": round(p.cl, 4)}
        for key, val in (("cl", p.cl), ("cd", p.cd), ("cm", p.cm)):
            col = ext.get(key)
            if col.size:
                other = float(np.interp(p.alpha, a, col))
                row[f"{key.upper()} {ext.name}"] = round(other, 5)
                row[f"Δ{key.upper()}"] = round(val - other, 5)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
def _sections(surface: LiftingSurface):
    """``(x_le, y_le, z_le, corda, incidência+torção, perfil)`` de cada seção,
    em coordenadas da aeronave (lado direito)."""
    from aircraft.mesh import _point

    out = []
    for s in surface.sections:
        p = _point(surface, s.y, s.chord, s.offset, 0.0, 1.0)
        out.append((float(p[0]), float(p[1]), float(p[2]), float(s.chord), float(surface.incidence + s.twist),
                    s.airfoil or ""))
    return out


def _airfoil_line(name: str) -> List[str]:
    m = re.fullmatch(r"(?i)(?:naca\s*)?(\d{4})", (name or "").strip())
    if m:
        return ["NACA", m.group(1)]
    if name:
        return ["AFILE", f"{name}.dat"]
    return []


def write_avl(aircraft: Aircraft, path: Path | str, mach: float = 0.0) -> Path:
    """Geometria no formato do AVL (Drela). Os perfis entram como ``AFILE``
    (``<nome>.dat`` na mesma pasta) ou ``NACA``; comandos como ``CONTROL``."""
    a = aircraft
    lines = [a.name, "#Mach", f"{mach:g}", "#IYsym IZsym Zsym", "0 0 0.0", "#Sref Cref Bref",
             f"{a.reference_area:.6f} {a.reference_chord:.6f} {a.reference_span:.6f}", "#Xref Yref Zref",
             f"{a.cg_x:.6f} 0.0 {a.cg_z:.6f}", "#CDp", "0.0", ""]
    for s in a.surfaces:
        lines += ["#" + "=" * 60, "SURFACE", s.name, "#Nchord Cspace Nspan Sspace",
                  f"{max(1, s.n_chord)} 1.0 {max(2, s.n_span)} {'-2.0' if s.span_distribution == 'cosine' else '1.0'}"]
        if s.symmetric and not (s.kind == SURFACE_VTAIL and abs(s.position[1]) < 1e-9):
            lines += ["YDUPLICATE", "0.0"]
        lines += ["ANGLE", "0.0", ""]
        half = s.sections[-1].y if s.sections else 1.0
        for (x, y, z, c, ainc, foil), sec in zip(_sections(s), s.sections):
            lines += ["SECTION", "#Xle Yle Zle Chord Ainc", f"{x:.6f} {y:.6f} {z:.6f} {c:.6f} {ainc:.4f}"]
            af = _airfoil_line(foil)
            if af:
                lines += af
            for ctl in s.controls:
                frac = sec.y / half if half > 0 else 0.0
                if ctl.y_start - 1e-6 <= frac <= ctl.y_end + 1e-6:
                    sgn = -1.0 if ctl.antisymmetric else 1.0
                    lines += ["CONTROL", "#name gain Xhinge XYZhvec SgnDup",
                              f"{ctl.name.replace(' ', '_')} {ctl.gain:.3f} {ctl.hinge_chord:.3f} 0 0 0 {sgn:g}"]
            lines.append("")
    if a.fuselage is not None:
        lines += ["#" + "=" * 60, "# Fuselagem: comprimento "
                  f"{a.fuselage.length:g} m, largura {a.fuselage.max_width:g} m (não modelada no .avl)"]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


_KIND_XML = {SURFACE_WING: "MAINWING", SURFACE_HTAIL: "ELEVATOR", SURFACE_VTAIL: "FIN"}


def write_xflr5_plane(aircraft: Aircraft, path: Path | str) -> Path:
    """Plano ``.xml`` do XFLR5 (formato v1 de importação de planos)."""
    a = aircraft
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<!DOCTYPE explane>", '<explane version="1.0">',
           "    <Units>", "        <length_unit_to_meter>1</length_unit_to_meter>",
           "        <mass_unit_to_kg>1</mass_unit_to_kg>", "    </Units>", "    <Plane>",
           f"        <Name>{escape(a.name)}</Name>", "        <Description>FoilGuard Studio</Description>",
           "        <Inertia>", f"            <CoG_x>{a.cg_x:.6f}</CoG_x>", f"            <CoG_z>{a.cg_z:.6f}</CoG_z>",
           "        </Inertia>", f"        <has_body>{'true' if a.fuselage is not None else 'false'}</has_body>"]
    first_wing = True
    for s in a.surfaces:
        kind = _KIND_XML.get(s.kind, "MAINWING")
        if kind == "MAINWING" and not first_wing:
            kind = "SECONDWING"
        if s.kind == SURFACE_WING:
            first_wing = False
        fin = s.kind == SURFACE_VTAIL
        out += ["        <wing>", f"            <Name>{escape(s.name)}</Name>", f"            <Type>{kind}</Type>",
                f"            <Position>{s.position[0]:.6f}, {s.position[1]:.6f}, {s.position[2]:.6f}</Position>",
                f"            <Tilt_angle>{s.incidence:.4f}</Tilt_angle>",
                f"            <Symetric>{'true' if s.symmetric and not fin else 'false'}</Symetric>",
                f"            <isFin>{'true' if fin else 'false'}</isFin>",
                f"            <isDoubleFin>{'true' if fin and s.symmetric else 'false'}</isDoubleFin>",
                "            <isSymFin>false</isSymFin>", "            <Sections>"]
        n = max(1, len(s.sections) - 1)
        for sec in s.sections:
            foil = escape(sec.airfoil or "")
            out += ["                <Section>", f"                    <y_position>{sec.y:.6f}</y_position>",
                    f"                    <Chord>{sec.chord:.6f}</Chord>",
                    f"                    <xOffset>{sec.offset:.6f}</xOffset>",
                    f"                    <Dihedral>{sec.dihedral:.4f}</Dihedral>",
                    f"                    <Twist>{sec.twist:.4f}</Twist>",
                    f"                    <x_number_of_panels>{s.n_chord}</x_number_of_panels>",
                    "                    <x_panel_distribution>COSINE</x_panel_distribution>",
                    f"                    <y_number_of_panels>{max(1, s.n_span // n)}</y_number_of_panels>",
                    "                    <y_panel_distribution>UNIFORM</y_panel_distribution>",
                    f"                    <Left_Side_FoilName>{foil}</Left_Side_FoilName>",
                    f"                    <Right_Side_FoilName>{foil}</Right_Side_FoilName>",
                    "                </Section>"]
        out += ["            </Sections>", "        </wing>"]
    out += ["    </Plane>", "</explane>"]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(out) + "\n", encoding="utf-8")
    return target


def polar_overlay_figure(polar, externals: List[ExternalPolar], out_dir, name: str = "comparacao_xflr5") -> Path:
    from matplotlib.figure import Figure

    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    al = np.array([p.alpha for p in polar.points])
    cl = np.array([p.cl for p in polar.points])
    cd = np.array([p.cd for p in polar.points])
    cm = np.array([p.cm for p in polar.points])
    a1.plot(al, cl, "o-", ms=3, color=colors[0], label="FoilGuard (VLM + 2D)")
    a2.plot(cd, cl, "o-", ms=3, color=colors[0])
    a3.plot(al, cm, "o-", ms=3, color=colors[0])
    for ext, col in zip(externals, colors[1:]):
        a1.plot(ext.alpha, ext.get("cl"), "s--", ms=3, color=col, label=ext.name)
        if ext.get("cd").size:
            a2.plot(ext.get("cd"), ext.get("cl"), "s--", ms=3, color=col)
        if ext.get("cm").size:
            a3.plot(ext.alpha, ext.get("cm"), "s--", ms=3, color=col)
    for ax, (xl, yl) in zip((a1, a2, a3), (("α [°]", "CL"), ("CD", "CL"), ("α [°]", "Cm (CG)"))):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7)
    a1.set_title("Sustentação", fontsize=10)
    a2.set_title("Polar de arrasto", fontsize=10)
    a3.set_title("Momento de arfagem", fontsize=10)
    p = out / f"{name}.png"
    fig.savefig(p)
    return p


def _deg(v: float) -> float:
    return math.degrees(v)

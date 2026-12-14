"""Nervuras em DXF: contorno descontado do chapeamento, furo da longarina e linha de referência.

Cada nervura é o perfil na corda pedida (mm), com o contorno deslocado para
dentro pela espessura do chapeamento (entelagem, balsa, compensado), para que
a asa montada tenha o perfil externo certo. O bordo de fuga é cortado onde a
nervura ficaria mais fina que ``min_te_mm``. A longarina entra como furo
circular ou retangular centrado na linha média em ``spar_x``.

O DXF é R12 (ENTITIES com POLYLINE, CIRCLE, LINE e TEXT), aberto por
LibreCAD, AutoCAD, Fusion, Inkscape e pelos softwares de corte a laser.
Camadas: ``NERVURA`` (corte), ``LONGARINA`` (furo), ``REFERENCIA`` (linha da
corda, gravação) e ``TEXTO``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from xfoil.geometry import Airfoil


@dataclass
class RibSpec:
    chord_mm: float
    label: str = ""
    spar_x: float = 0.25
    spar_shape: str = "circulo"          # circulo | retangulo | nenhum
    spar_width_mm: float = 10.0          # diâmetro do círculo ou largura do retângulo
    spar_height_mm: float = 10.0
    skin_mm: float = 0.0
    min_te_mm: float = 1.0
    reference_line: bool = True


def _closed_offset(coords: np.ndarray, d: float) -> np.ndarray:
    """Desloca o contorno fechado ``d`` para dentro (normal média nos vértices)."""
    from matplotlib.path import Path as MPath

    pts = coords
    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    t = nxt - prev
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    # Escolhe o lado de dentro num ponto do extradorso.
    k = int(np.argmax(pts[:, 1]))
    probe = pts[k] + n[k] * 1e-3 * max(np.ptp(pts[:, 0]), 1e-9)
    if not MPath(pts).contains_point(probe):
        n = -n
    return pts + d * n


def rib_outline(airfoil: Airfoil, spec: RibSpec, n: int = 200) -> np.ndarray:
    """Contorno da nervura [mm], fechado, sem o chapeamento e com o bordo de fuga cortado."""
    c = float(spec.chord_mm)
    foil = airfoil.resample(n)
    pts = foil.coords * c
    # Remove o ponto repetido do bordo de fuga (contorno fechado).
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if spec.skin_mm > 0:
        pts = _closed_offset(pts, spec.skin_mm)
    i_le = int(np.argmin(pts[:, 0]))
    upper = pts[: i_le + 1][::-1]          # BA → BF
    lower = pts[i_le:]
    xs = np.linspace(pts[i_le, 0], min(upper[:, 0].max(), lower[:, 0].max()), 600)
    yu = np.interp(xs, upper[:, 0], upper[:, 1])
    yl = np.interp(xs, lower[:, 0], lower[:, 1])
    gap = yu - yl
    ok = gap >= max(spec.min_te_mm, 0.0)
    # Primeiro x, a partir do meio da corda, em que a nervura fica fina demais.
    start = int(np.searchsorted(xs, 0.5 * c))
    bad = np.where(~ok[start:])[0]
    x_cut = xs[start + bad[0] - 1] if bad.size else xs[-1]
    up = upper[upper[:, 0] <= x_cut]
    lo = lower[lower[:, 0] <= x_cut]
    yu_c = float(np.interp(x_cut, upper[:, 0], upper[:, 1]))
    yl_c = float(np.interp(x_cut, lower[:, 0], lower[:, 1]))
    outline = np.vstack([[x_cut, yu_c], up[::-1], lo[1:], [x_cut, yl_c]])
    return np.vstack([outline, outline[:1]])


def spar_center(airfoil: Airfoil, spec: RibSpec) -> Tuple[float, float]:
    upper, lower = airfoil.surfaces()
    x = spec.spar_x
    yu = float(np.interp(x, upper[:, 0], upper[:, 1]))
    yl = float(np.interp(x, lower[:, 0], lower[:, 1]))
    return x * spec.chord_mm, 0.5 * (yu + yl) * spec.chord_mm


def check_rib(airfoil: Airfoil, spec: RibSpec) -> List[str]:
    """Avisos de fabricação: furo da longarina maior que a espessura disponível etc."""
    out = []
    upper, lower = airfoil.surfaces()
    t = (float(np.interp(spec.spar_x, upper[:, 0], upper[:, 1]))
         - float(np.interp(spec.spar_x, lower[:, 0], lower[:, 1]))) * spec.chord_mm - 2 * spec.skin_mm
    need = spec.spar_width_mm if spec.spar_shape == "circulo" else spec.spar_height_mm
    if spec.spar_shape != "nenhum" and need >= t - 1.0:
        out.append(f"{spec.label or f'corda {spec.chord_mm:g} mm'}: longarina de {need:g} mm em {t:.1f} mm de "
                   "espessura útil (sobra menos de 0,5 mm por lado).")
    return out


# --------------------------------------------------------------------------- #
# DXF R12
# --------------------------------------------------------------------------- #

class _Dxf:
    def __init__(self) -> None:
        self.lines: List[str] = []

    def _g(self, code: int, value) -> None:
        self.lines += [str(code), str(value)]

    def polyline(self, pts: np.ndarray, layer: str, closed: bool = True) -> None:
        self._g(0, "POLYLINE")
        self._g(8, layer)
        self._g(66, 1)
        self._g(70, 1 if closed else 0)
        for x, y in pts:
            self._g(0, "VERTEX")
            self._g(8, layer)
            self._g(10, f"{x:.4f}")
            self._g(20, f"{y:.4f}")
        self._g(0, "SEQEND")
        self._g(8, layer)

    def circle(self, x: float, y: float, r: float, layer: str) -> None:
        self._g(0, "CIRCLE")
        self._g(8, layer)
        self._g(10, f"{x:.4f}")
        self._g(20, f"{y:.4f}")
        self._g(40, f"{r:.4f}")

    def line(self, x0, y0, x1, y1, layer: str) -> None:
        self._g(0, "LINE")
        self._g(8, layer)
        self._g(10, f"{x0:.4f}")
        self._g(20, f"{y0:.4f}")
        self._g(11, f"{x1:.4f}")
        self._g(21, f"{y1:.4f}")

    def text(self, x, y, h, s: str, layer: str) -> None:
        self._g(0, "TEXT")
        self._g(8, layer)
        self._g(10, f"{x:.4f}")
        self._g(20, f"{y:.4f}")
        self._g(40, f"{h:.4f}")
        self._g(1, s.encode("ascii", "replace").decode())

    def render(self) -> str:
        head = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "9", "$INSUNITS", "70", "4",
                "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
        return "\n".join(head + self.lines + ["0", "ENDSEC", "0", "EOF"]) + "\n"


def write_ribs_dxf(airfoil: Airfoil, specs: Sequence[RibSpec], path: Path | str, gap_mm: float = 10.0) -> Path:
    """Grava as nervuras empilhadas (uma abaixo da outra) num DXF em mm."""
    dxf = _Dxf()
    y_off = 0.0
    for spec in specs:
        outline = rib_outline(airfoil, spec)
        top = float(outline[:, 1].max())
        bottom = float(outline[:, 1].min())
        dy = y_off - top
        pts = outline + np.array([0.0, dy])
        dxf.polyline(pts, "NERVURA")
        if spec.spar_shape != "nenhum":
            cx, cy = spar_center(airfoil, spec)
            if spec.spar_shape == "circulo":
                dxf.circle(cx, cy + dy, 0.5 * spec.spar_width_mm, "LONGARINA")
            else:
                w, h = 0.5 * spec.spar_width_mm, 0.5 * spec.spar_height_mm
                rect = np.array([[cx - w, cy - h], [cx + w, cy - h], [cx + w, cy + h], [cx - w, cy + h],
                                 [cx - w, cy - h]]) + np.array([0.0, dy])
                dxf.polyline(rect, "LONGARINA")
        if spec.reference_line:
            x_end = float(outline[:, 0].max())
            dxf.line(spec.skin_mm + 2.0, dy, x_end - 2.0, dy, "REFERENCIA")
        label = spec.label or f"{airfoil.name} c={spec.chord_mm:g}"
        dxf.text(0.35 * spec.chord_mm, dy + 0.25 * bottom, max(2.0, 0.025 * spec.chord_mm), label, "TEXTO")
        y_off += (bottom - top) - gap_mm
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dxf.render(), encoding="ascii")
    return path


def tapered_chords(root_mm: float, tip_mm: float, n: int) -> List[float]:
    """``n`` cordas lineares da raiz à ponta."""
    if n <= 1:
        return [float(root_mm)]
    return [float(root_mm + (tip_mm - root_mm) * k / (n - 1)) for k in range(n)]

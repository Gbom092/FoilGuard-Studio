"""Geometria 3D da aeronave: vista de painéis, STL e DXF.

* :func:`panel_quads`: os quatro cantos de cada painel do VLM (para a vista
  3D colorida pela carga / ΔCp).
* :func:`write_stl`: superfícies sustentadoras com os perfis de verdade (e a
  fuselagem de revolução equivalente), em milímetros.
* :func:`write_dxf`: planta de cada superfície e as nervuras (contorno do
  perfil na corda e torção locais) para corte, em milímetros.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_VTAIL, Aircraft, LiftingSurface

N_FOIL = 61                      # pontos por face no contorno reamostrado


# --------------------------------------------------------------------------- #
def panel_quads(mesh) -> np.ndarray:
    """``(n, 4, 3)``: BA-a, BA-b, BF-b, BF-a de cada painel.

    Reconstruídos dos pontos do VLM: vórtice ligado a 1/4 e ponto de controle
    a 3/4 do painel, então o vetor de corda do painel é ``2·(controle −
    meio do vórtice)``.
    """
    if getattr(mesh, "corners", None) is not None and len(mesh.corners) == mesh.n_panels:
        return np.asarray(mesh.corners, float)
    mid = 0.5 * (mesh.vortex_a + mesh.vortex_b)
    d = 2.0 * (mesh.control - mid)
    a, b = mesh.vortex_a, mesh.vortex_b
    return np.stack([a - 0.25 * d, b - 0.25 * d, b + 0.75 * d, a + 0.75 * d], axis=1)


def panel_delta_cp(solution, mesh) -> np.ndarray:
    """ΔCp de cada painel. ``panel_force`` é ρΓ(V×l) com ρ = V = 1, então a
    força por pressão dinâmica é o dobro dela."""
    force = getattr(solution, "panel_force", None)
    if force is None:
        return np.zeros(mesh.n_panels)
    fn = np.sum(np.asarray(force) * mesh.normal, axis=1)
    return 2.0 * fn / np.maximum(mesh.area, 1e-12)


# --------------------------------------------------------------------------- #
def airfoil_resolver(folder: Optional[Path | str] = None) -> Callable[[str], np.ndarray]:
    """Função ``nome -> coordenadas (N, 2)`` (Selig, corda 1)."""
    from xfoil.geometry import Airfoil

    cache: Dict[str, np.ndarray] = {}
    base = Path(folder) if folder else None

    def get(name: str) -> np.ndarray:
        key = (name or "").strip()
        if key in cache:
            return cache[key]
        coords = None
        m = re.fullmatch(r"(?i)(?:naca\s*)?(\d{4})", key)
        if m:
            coords = Airfoil.naca4(m.group(1)).coords
        elif key and base is not None:
            for cand in (base / f"{key}.dat", base / key, *base.glob(f"**/{key}.dat")):
                if Path(cand).is_file():
                    try:
                        coords = Airfoil.from_file(Path(cand)).coords
                        break
                    except Exception:  # noqa: BLE001 - arquivo ruim: tenta o próximo
                        continue
        if coords is None:
            coords = Airfoil.naca4("0012").coords
        cache[key] = _resample(np.asarray(coords, float))
        return cache[key]

    return get


def _resample(coords: np.ndarray, n: int = N_FOIL) -> np.ndarray:
    """Contorno Selig reamostrado com ``2n-1`` pontos (cosseno), BF → BA → BF."""
    x, y = coords[:, 0], coords[:, 1]
    le = int(np.argmin(x))
    upper = coords[: le + 1][::-1]          # BA → BF (extradorso)
    lower = coords[le:]                     # BA → BF (intradorso)
    t = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))

    def interp(part):
        xs, idx = np.unique(part[:, 0], return_index=True)
        return np.interp(t, xs, part[idx, 1])

    yu, yl = interp(upper), interp(lower)
    return np.vstack([np.column_stack([t[::-1], yu[::-1]]), np.column_stack([t[1:], yl[1:]])])


def _frame(surface: LiftingSurface, twist_deg: float, dihedral_deg: float, mirror: float):
    from aircraft.mesh import _panel_normal

    n = _panel_normal(surface, twist_deg, dihedral_deg, mirror)
    n = n / max(np.linalg.norm(n), 1e-12)
    c = np.array([1.0, 0.0, 0.0]) - n[0] * n
    c = c / max(np.linalg.norm(c), 1e-12)
    if surface.kind == SURFACE_VTAIL:
        # Espessura da deriva no lado "positivo" da normal, para os dois lados.
        n = n * mirror
    return c, n


def section_loops(surface: LiftingSurface, resolve: Callable[[str], np.ndarray], mirror: float = 1.0,
                  stations: Optional[Sequence[float]] = None) -> List[np.ndarray]:
    """Contornos 3D ``(2n-1, 3)`` nas seções (ou nas estações ``y`` pedidas)."""
    from aircraft.mesh import _dihedral_at, _point

    secs = surface.sections
    ys = [s.y for s in secs] if stations is None else list(stations)
    loops = []
    for y in ys:
        chord, offset, twist, a_in, a_out, frac = _interp(surface, y)
        foil = (1 - frac) * resolve(a_in) + frac * resolve(a_out)
        le = _point(surface, y, chord, offset, 0.0, mirror)
        cdir, ndir = _frame(surface, surface.incidence + twist, _dihedral_at(surface, y), mirror)
        pts = le[None, :] + chord * (foil[:, 0:1] * cdir[None, :] + foil[:, 1:2] * ndir[None, :])
        loops.append(pts)
    return loops


def _interp(surface: LiftingSurface, y: float):
    secs = surface.sections
    for a, b in zip(secs, secs[1:]):
        if a.y - 1e-12 <= y <= b.y + 1e-12:
            f = (y - a.y) / (b.y - a.y) if b.y > a.y else 0.0
            return (a.chord + f * (b.chord - a.chord), a.offset + f * (b.offset - a.offset),
                    a.twist + f * (b.twist - a.twist), a.airfoil or b.airfoil, b.airfoil or a.airfoil, f)
    s = secs[-1] if y > secs[-1].y else secs[0]
    return s.chord, s.offset, s.twist, s.airfoil, s.airfoil, 0.0


def _sides(surface: LiftingSurface) -> List[float]:
    if surface.symmetric and not (surface.kind == SURFACE_VTAIL and abs(surface.position[1]) < 1e-9):
        return [1.0, -1.0]
    return [1.0]


def surface_triangles(surface: LiftingSurface, resolve, stations_per_panel: int = 4) -> np.ndarray:
    """Triângulos ``(m, 3, 3)`` da superfície (com as pontas fechadas)."""
    ys = []
    secs = surface.sections
    for a, b in zip(secs, secs[1:]):
        ys += list(np.linspace(a.y, b.y, stations_per_panel + 1)[:-1])
    ys.append(secs[-1].y)
    tris = []
    for side in _sides(surface):
        loops = section_loops(surface, resolve, side, ys)
        flip = side < 0
        for l0, l1 in zip(loops, loops[1:]):
            for k in range(len(l0) - 1):
                t1 = (l0[k], l1[k], l1[k + 1])
                t2 = (l0[k], l1[k + 1], l0[k + 1])
                for t in (t1, t2):
                    tris.append(t[::-1] if flip else t)
        for loop, rev in ((loops[0], not flip), (loops[-1], flip)):
            c = loop.mean(axis=0)
            for k in range(len(loop) - 1):
                t = (c, loop[k], loop[k + 1])
                tris.append(t[::-1] if rev else t)
    return np.asarray(tris, float)


def fuselage_triangles(aircraft: Aircraft, segments: int = 24) -> np.ndarray:
    fus = aircraft.fuselage
    if fus is None:
        return np.empty((0, 3, 3))
    try:
        root_x = float(aircraft.wing.position[0])
    except Exception:  # noqa: BLE001
        root_x = 0.0
    x, r = fus.radius_distribution(root_x, n=31)
    th = np.linspace(0, 2 * math.pi, segments + 1)
    rings = [np.column_stack([np.full_like(th, xi), ri * np.cos(th), fus.z_axis + ri * np.sin(th)])
             for xi, ri in zip(x, r)]
    tris = []
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(segments):
            tris.append((r0[k], r1[k], r1[k + 1]))
            tris.append((r0[k], r1[k + 1], r0[k + 1]))
    return np.asarray(tris, float)


def aircraft_triangles(aircraft: Aircraft, folder=None, include_fuselage: bool = True) -> np.ndarray:
    resolve = airfoil_resolver(folder)
    parts = [surface_triangles(s, resolve) for s in aircraft.surfaces]
    if include_fuselage:
        parts.append(fuselage_triangles(aircraft))
    parts = [p for p in parts if p.size]
    return np.concatenate(parts) if parts else np.empty((0, 3, 3))


def write_stl(aircraft: Aircraft, path: Path | str, folder=None, scale: float = 1000.0,
              include_fuselage: bool = True, binary: bool = True) -> Path:
    """STL da aeronave (padrão em mm). Binário por padrão."""
    tris = aircraft_triangles(aircraft, folder, include_fuselage) * scale
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    v1, v2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nrm = np.cross(v1, v2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    if binary:
        import struct

        with open(target, "wb") as fh:
            head = f"FoilGuard Studio {aircraft.name}".encode("ascii", "replace")[:80]
            fh.write(head.ljust(80, b" "))
            fh.write(struct.pack("<I", len(tris)))
            rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            rec["n"] = nrm
            rec["v"] = tris
            fh.write(rec.tobytes())
    else:
        lines = [f"solid {aircraft.name}"]
        for n, t in zip(nrm, tris):
            lines.append(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop")
            lines += [f"   vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}" for p in t]
            lines.append("  endloop\n endfacet")
        lines.append(f"endsolid {aircraft.name}")
        target.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return target


def read_stl_triangles(path: Path | str) -> np.ndarray:
    """Lê um STL binário (usado nos testes e na vista do CFD 3D)."""
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        return np.array(nums, float).reshape(-1, 3, 3)
    count = int(np.frombuffer(data[80:84], "<u4")[0])
    rec = np.frombuffer(data[84:84 + 50 * count], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return rec["v"].astype(float)


# --------------------------------------------------------------------------- #
class _Dxf:
    """Escritor DXF R12 mínimo (LINE e POLYLINE), que qualquer CAD lê."""

    def __init__(self) -> None:
        self.ents: List[str] = []
        self.layers: Dict[str, int] = {}

    def layer(self, name: str, color: int) -> None:
        self.layers[name] = color

    def polyline(self, pts, layer: str, closed: bool = False) -> None:
        e = ["0", "POLYLINE", "8", layer, "66", "1", "70", "1" if closed else "0"]
        for x, y in pts:
            e += ["0", "VERTEX", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0"]
        e += ["0", "SEQEND", "8", layer]
        self.ents += e

    def text(self, x: float, y: float, h: float, s: str, layer: str) -> None:
        self.ents += ["0", "TEXT", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0", "40", f"{h:.3f}",
                      "1", s.encode("ascii", "replace").decode()]

    def save(self, path: Path) -> Path:
        tab = ["0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", str(len(self.layers))]
        for name, col in self.layers.items():
            tab += ["0", "LAYER", "2", name, "70", "0", "62", str(col), "6", "CONTINUOUS"]
        tab += ["0", "ENDTAB", "0", "ENDSEC"]
        body = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", "4", "0", "ENDSEC"] + tab
        body += ["0", "SECTION", "2", "ENTITIES"] + self.ents + ["0", "ENDSEC", "0", "EOF"]
        path.write_text("\n".join(body) + "\n", encoding="ascii", errors="replace")
        return path


def write_dxf(aircraft: Aircraft, path: Path | str, folder=None, ribs_per_surface: int = 0,
              scale: float = 1000.0, spar: Optional[Tuple[float, float, float]] = None) -> Path:
    """Plantas (vista de cima) e nervuras em mm.

    ``ribs_per_surface`` > 0 distribui esse número de nervuras uniformes na
    semienvergadura (perfil e corda interpolados); 0 usa só as seções.
    ``spar = (posição na corda, largura [m], altura [m])`` desenha o furo
    retangular da longarina em cada nervura.
    """
    resolve = airfoil_resolver(folder)
    dxf = _Dxf()
    dxf.layer("PLANTA", 5)
    dxf.layer("NERVURAS", 1)
    dxf.layer("LONGARINA", 3)
    dxf.layer("TEXTO", 7)
    y_cursor = 0.0
    from aircraft.mesh import _point

    for s in aircraft.surfaces:
        # Planta: contorno BA → BF da metade direita, ancorada no BA da raiz.
        le = [_point(s, sec.y, sec.chord, sec.offset, 0.0, 1.0) for sec in s.sections]
        te = [_point(s, sec.y, sec.chord, sec.offset, 1.0, 1.0) for sec in s.sections]
        span_ax = 2 if s.kind == SURFACE_VTAIL else 1
        pts = [(p[0], p[span_ax]) for p in le] + [(p[0], p[span_ax]) for p in te[::-1]]
        x0 = min(p[0] for p in pts)
        pts = [((x - x0) * scale, y * scale + y_cursor) for x, y in pts]
        dxf.polyline(pts, "PLANTA", closed=True)
        dxf.text(0.0, y_cursor - 12.0, 6.0, f"{s.name} (planta)", "TEXTO")
        height = max(p[1] for p in pts) - y_cursor
        y_cursor += height + 40.0
        # Nervuras.
        if ribs_per_surface > 0:
            stations = list(np.linspace(s.sections[0].y, s.sections[-1].y, ribs_per_surface))
        else:
            stations = [sec.y for sec in s.sections]
        x_cursor = 0.0
        row_h = 0.0
        for k, y in enumerate(stations):
            chord, _off, twist, a_in, a_out, frac = _interp(s, y)
            foil = (1 - frac) * resolve(a_in) + frac * resolve(a_out)
            t = math.radians(-(s.incidence + twist))
            xy = chord * foil
            rot = np.column_stack([xy[:, 0] * math.cos(t) - xy[:, 1] * math.sin(t),
                                   xy[:, 0] * math.sin(t) + xy[:, 1] * math.cos(t)]) * scale
            rot[:, 0] -= rot[:, 0].min()
            rot[:, 1] -= rot[:, 1].min()
            w, h = rot[:, 0].max(), rot[:, 1].max()
            if x_cursor + w > 1200.0 and x_cursor > 0:
                x_cursor = 0.0
                y_cursor += row_h + 30.0
                row_h = 0.0
            off = np.array([x_cursor, y_cursor])
            dxf.polyline([tuple(p) for p in rot + off], "NERVURAS", closed=True)
            if spar is not None:
                frac_c, sw, sh = spar
                xc = frac_c * chord
                up = np.interp(frac_c, foil[:N_FOIL][::-1, 0], foil[:N_FOIL][::-1, 1]) * chord
                lo = np.interp(frac_c, foil[N_FOIL - 1:, 0], foil[N_FOIL - 1:, 1]) * chord
                yc = 0.5 * (up + lo)
                rect = np.array([[xc - sw / 2, yc - sh / 2], [xc + sw / 2, yc - sh / 2],
                                 [xc + sw / 2, yc + sh / 2], [xc - sw / 2, yc + sh / 2]])
                rect = np.column_stack([rect[:, 0] * math.cos(t) - rect[:, 1] * math.sin(t),
                                        rect[:, 0] * math.sin(t) + rect[:, 1] * math.cos(t)]) * scale
                rect -= np.array([(chord * foil[:, 0] * math.cos(t) - chord * foil[:, 1] * math.sin(t)).min(),
                                  (chord * foil[:, 0] * math.sin(t) + chord * foil[:, 1] * math.cos(t)).min()]) * scale
                dxf.polyline([tuple(p) for p in rect + off], "LONGARINA", closed=True)
            dxf.text(x_cursor, y_cursor - 8.0, 4.0, f"{s.name} N{k + 1} y={1000 * y:.0f} c={1000 * chord:.0f}",
                     "TEXTO")
            x_cursor += w + 20.0
            row_h = max(row_h, h)
        y_cursor += row_h + 60.0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return dxf.save(target)


# --------------------------------------------------------------------------- #
def draw_3d(ax, aircraft: Aircraft, mesh=None, values: Optional[np.ndarray] = None, cmap: str = "viridis",
            neutral_point: float = float("nan"), wake: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            label: str = "ΔCp", show_body: bool = True):
    """Desenha a aeronave num eixo 3D do matplotlib (painéis coloridos)."""
    from matplotlib import cm as mcm
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    from aircraft.mesh import build_mesh

    mesh = mesh if mesh is not None else build_mesh(aircraft)
    quads = panel_quads(mesh)
    if values is not None and np.size(values) == len(quads) and np.any(np.isfinite(values)):
        v = np.asarray(values, float)
        lo, hi = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
        norm = Normalize(lo, hi if hi > lo else lo + 1e-9)
        import matplotlib

        colors = matplotlib.colormaps[cmap](norm(v))
        sm = mcm.ScalarMappable(norm=norm, cmap=cmap)
    else:
        colors = np.tile(np.array([[0.55, 0.65, 0.8, 1.0]]), (len(quads), 1))
        sm = None
    ax.add_collection3d(Poly3DCollection(quads, facecolors=colors, edgecolors=(0, 0, 0, 0.25), linewidths=0.3))
    if show_body and aircraft.fuselage is not None:
        tris = fuselage_triangles(aircraft, 16)
        if tris.size:
            ax.add_collection3d(Poly3DCollection(tris, facecolors=(0.62, 0.62, 0.66, 0.55), edgecolors="none"))
    if wake is not None:
        q = quads.reshape(-1, 3)
        x_cut = q[:, 0].max() + 0.25 * float(q[:, 0].max() - q[:, 0].min())
        segs = []
        for a, b in zip(*wake):
            d = b - a
            t = min(1.0, (x_cut - a[0]) / d[0]) if d[0] > 1e-9 else 1.0
            segs.append(np.vstack([a, a + max(t, 0.0) * d]))
        ax.add_collection3d(Line3DCollection(segs, colors=(0.55, 0.55, 0.6, 0.35), linewidths=0.5))
    ax.scatter([aircraft.cg_x], [0.0], [aircraft.cg_z], color="#D55E00", s=40, depthshade=False, label="CG")
    if math.isfinite(neutral_point):
        ax.scatter([neutral_point], [0.0], [aircraft.cg_z], color="#009E73", marker="^", s=40, depthshade=False,
                   label="ponto neutro")
    pts = quads.reshape(-1, 3)
    if show_body and aircraft.fuselage is not None:
        tris = fuselage_triangles(aircraft, 8)
        if tris.size:
            pts = np.vstack([pts, tris.reshape(-1, 3)])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-3)
    pad = 0.04 * float(np.max(ext))
    ax.set_xlim(lo[0] - pad, hi[0] + pad + (0.25 * ext[0] if wake is not None else 0.0))
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    zc = 0.5 * (lo[2] + hi[2])
    zh = max(0.5 * ext[2], 0.12 * float(np.max(ext))) + pad
    ax.set_zlim(zc - zh, zc + zh)
    try:
        ax.set_box_aspect((ext[0] + 2 * pad + (0.25 * ext[0] if wake is not None else 0.0), ext[1] + 2 * pad, 2 * zh),
                          zoom=1.25)
    except Exception:  # noqa: BLE001 - matplotlib antigo
        pass
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
    ax.invert_xaxis()
    ax.view_init(elev=24, azim=-128)
    ax.legend(fontsize=7, loc="upper left")
    return sm

"""Desenho da aeronave (planta, frente, lado e 3D) a partir de ``aircraft.geometry``.

Os pontos seguem a mesma convenção da malha do VLM (``aircraft.mesh``): x para
trás a partir do bordo de ataque da raiz, y para a direita, z para cima;
superfícies verticais crescem em z e o ``tilt`` gira a envergadura em torno
de x.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np

KIND_LABEL = {"wing": "asa", "htail": "profundor", "vtail": "deriva/endplate"}


def _point(surface, y: float, x: float, mirror: float) -> np.ndarray:
    x0, y0, z0 = surface.position
    if surface.kind == "vtail":
        t = math.radians(surface.tilt)
        return np.array([x0 + x, mirror * (y0 + y * math.sin(t)), z0 + y * math.cos(t)])
    return np.array([x0 + x, y0 + mirror * y, z0 + surface.dihedral_height(y)])


def outline(surface, mirror: float = 1.0, n: int = 0) -> np.ndarray:
    """Contorno fechado (BA da raiz à ponta, BF da ponta à raiz), em 3D."""
    secs = surface.sections
    ys = [s.y for s in secs]
    if n:
        ys = sorted(set(ys) | set(np.linspace(ys[0], ys[-1], n).tolist()))
    le, te = [], []
    for y in ys:
        chord, offset = surface.interpolate(y)[:2]
        le.append(_point(surface, y, offset, mirror))
        te.append(_point(surface, y, offset + chord, mirror))
    return np.array(le + te[::-1] + [le[0]])


def mirrors(surface) -> Tuple[float, ...]:
    return (1.0, -1.0) if surface.symmetric else (1.0,)


def control_patches(surface, mirror: float) -> List[Tuple[str, np.ndarray]]:
    out = []
    y_lo, y_hi = surface.sections[0].y, surface.sections[-1].y
    for c in surface.controls:
        y0, y1 = max(c.y_start, y_lo), min(c.y_end, y_hi)
        if y1 <= y0:
            continue
        ys = np.linspace(y0, y1, 9)
        hinge, trail = [], []
        for y in ys:
            chord, offset = surface.interpolate(y)[:2]
            hinge.append(_point(surface, y, offset + c.hinge_chord * chord, mirror))
            trail.append(_point(surface, y, offset + chord, mirror))
        out.append((c.name, np.array(hinge + trail[::-1] + [hinge[0]])))
    return out


def _colors(palette) -> Tuple[str, ...]:
    series = tuple(getattr(palette, "series", ()) or ())
    return series[1:] + series[:1] if len(series) > 2 else ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


def draw_view(fig, plane, palette, view: str = "top", markers: Optional[dict] = None,
              highlight: int = -1) -> None:
    """``view``: ``top`` (planta), ``front``, ``side`` ou ``3d``."""
    text = getattr(palette, "text", "#222")
    muted = getattr(palette, "muted", "#888")
    warn = getattr(palette, "warn", "#F0A030")
    cols = _colors(palette)
    if view == "3d":
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(getattr(palette, "card", "white"))
    else:
        ax = fig.add_subplot(111)
    axes_of = {"top": (1, 0), "front": (1, 2), "side": (0, 2)}
    all_pts = []
    for i, s in enumerate(plane.surfaces):
        col = cols[i % len(cols)]
        lw = 2.4 if i == highlight else 1.4
        alpha_fill = 0.30 if i == highlight else 0.16
        for m in mirrors(s):
            pts = outline(s, m, n=24)
            all_pts.append(pts)
            if view == "3d":
                ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=lw)
                for name, poly in control_patches(s, m):
                    ax.plot(poly[:, 0], poly[:, 1], poly[:, 2], color=warn, lw=1.0)
            else:
                a, b = axes_of[view]
                ax.fill(pts[:, a], pts[:, b], color=col, alpha=alpha_fill, lw=0)
                ax.plot(pts[:, a], pts[:, b], color=col, lw=lw,
                        label=(s.name if KIND_LABEL.get(s.kind, s.kind).startswith(s.name.lower())
                               else f"{s.name} ({KIND_LABEL.get(s.kind, s.kind)})") if m == 1.0 else None)
                if view == "top":
                    for name, poly in control_patches(s, m):
                        ax.fill(poly[:, a], poly[:, b], color=warn, alpha=0.45, lw=0, hatch="///")
                        if m == 1.0:
                            c = poly[:-1].mean(axis=0)
                            ax.text(c[a], c[b], name, fontsize=7, color=warn, ha="center", va="center")
    fus = getattr(plane, "fuselage", None)
    if fus is not None and view != "3d" and plane.surfaces:
        try:
            root_x = float(plane.wing.position[0])
        except Exception:  # noqa: BLE001
            root_x = 0.0
        fx, fr = fus.radius_distribution(root_x, n=41)
        if view == "top":
            ring = np.column_stack([np.r_[fr, -fr[::-1]], np.r_[fx, fx[::-1]]])
        elif view == "side":
            ring = np.column_stack([np.r_[fx, fx[::-1]], fus.z_axis + np.r_[fr, -fr[::-1]]])
        else:
            th = np.linspace(0, 2 * np.pi, 61)
            ring = np.column_stack([fr.max() * np.cos(th), fus.z_axis + fr.max() * np.sin(th)])
        ax.fill(ring[:, 0], ring[:, 1], color=muted, alpha=0.18, lw=0)
        ax.plot(ring[:, 0], ring[:, 1], color=muted, lw=1.0, ls="--", label="fuselagem")
        all_pts.append(np.column_stack([fx, np.zeros_like(fx), np.full_like(fx, fus.z_axis)]))
    if not all_pts:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Aeronave sem superfícies.", ha="center", va="center", color=muted,
                transform=ax.transAxes)
        return
    P = np.vstack(all_pts)
    if view == "3d":
        mid = (P.max(0) + P.min(0)) / 2
        r = (P.max(0) - P.min(0)).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        ax.set_zlim(mid[2] - r, mid[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.invert_xaxis()
        ax.view_init(elev=22, azim=-128)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0, 0, 0, 0))
            axis.label.set_color(text)
        ax.tick_params(colors=muted, labelsize=7)
        if markers and "CG" in markers:
            ax.scatter([markers["CG"][0]], [0], [plane.cg_z], color=markers["CG"][2], s=40)
        return
    a, b = axes_of[view]
    ax.set_aspect("equal", adjustable="datalim")
    names = {0: "x [m]", 1: "y [m]", 2: "z [m]"}
    if view == "top":
        # planta: envergadura na horizontal, x para baixo (nariz em cima)
        ax.invert_yaxis()
    ax.set_xlabel(names[a])
    ax.set_ylabel(names[b])
    for key, (x, sym, col) in (markers or {}).items():
        if view == "top":
            ax.plot([0], [x], marker=sym, ms=9, color=col, ls="none", label=key, zorder=6)
        elif view == "side":
            ax.plot([x], [plane.cg_z if key == "CG" else 0.0], marker=sym, ms=9, color=col, ls="none",
                    label=key, zorder=6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plane_summary(plane) -> str:
    try:
        w = plane.wing
        return (f"S = {w.area:.4f} m²  ·  b = {w.span:.3f} m  ·  AR = {w.aspect_ratio:.2f}  ·  "
                f"CMA = {w.mean_aerodynamic_chord:.4f} m  ·  λ = {w.taper_ratio:.2f}  ·  "
                f"V_H = {plane.tail_volume():.2f}")
    except Exception as exc:  # noqa: BLE001
        return f"aeronave sem asa principal válida ({exc})"

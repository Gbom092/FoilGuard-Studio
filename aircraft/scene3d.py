r"""Geometria da vista 3D do voo simulado (NumPy puro, sem interface).

Monta a aeronave em peças (superfícies, comandos articulados, fuselagem,
rodas) com normais suaves e, a cada quadro, os efeitos: jato da hélice,
esteira e vórtices de ponta, tufos de lã no extradorso, forças.

Eixos: a geometria usa x para trás, y para a direita, z para cima; o mundo da
vista usa x para a frente da pista, y para a esquerda e z para cima.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import SURFACE_VTAIL, SURFACE_WING, Aircraft

N_LOAD = 40              # estações de carga por semiasa


@dataclass
class Part:
    """Uma malha rígida: triângulos soltos com normal por vértice."""

    name: str
    pos: np.ndarray                          # (n, 3) eixos da geometria
    nrm: np.ndarray
    color: Tuple[float, float, float]
    load: Optional[np.ndarray] = None        # índice contínuo em 2·N_LOAD estações, ou None
    control: str = ""                        # papel do comando (roll | pitch | yaw)
    hinge: Optional[np.ndarray] = None       # ponto da dobradiça
    axis: Optional[np.ndarray] = None        # eixo: rotação positiva = deflexão positiva
    gain: float = 1.0                        # sinal do lado × ganho
    more: Sequence[Tuple[str, float]] = ()   # outros comandos na mesma peça (elevon): (papel, ganho)


# --------------------------------------------------------------------------- #
def _surface_grid(loops: np.ndarray, closed: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Triângulos e normais suaves de uma grade ``(estações, pontos, 3)``."""
    du = np.gradient(loops, axis=0) if loops.shape[0] > 1 else np.zeros_like(loops)
    if closed:
        dv = np.roll(loops, -1, axis=1) - np.roll(loops, 1, axis=1)
    else:
        dv = np.gradient(loops, axis=1)
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    a, b, c, d = (slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)), \
        (slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None))
    pos = np.stack([loops[a], loops[b], loops[c], loops[a], loops[c], loops[d]], axis=2).reshape(-1, 3)
    nrm = np.stack([n[a], n[b], n[c], n[a], n[c], n[d]], axis=2).reshape(-1, 3)
    return pos, nrm


def _cap(loop: np.ndarray, direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = loop.mean(axis=0)
    tri = np.stack([np.broadcast_to(c, loop[:-1].shape), loop[:-1], loop[1:]], axis=1).reshape(-1, 3)
    return tri, np.broadcast_to(direction, tri.shape).copy()


def _foil_split(coords: np.ndarray, h0: float, h1: float, n: int = 15) -> np.ndarray:
    """Contorno (x, z) do trecho ``[h0, h1]`` do perfil, BF → frente → BF.

    ``h0 > 0`` fecha a frente com um nariz arredondado (o da parte móvel);
    ``h1 < 1`` termina reto (o recorte da parte fixa).
    """
    le = int(np.argmin(coords[:, 0]))
    up, lo = coords[:le + 1][::-1], coords[le:]

    def z(part, x):
        xs, idx = np.unique(part[:, 0], return_index=True)
        return np.interp(x, xs, part[idx, 1])

    t = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n))) if h0 <= 0 else np.linspace(0, 1, n)
    x = h0 + (h1 - h0) * t
    zu, zl = z(up, x), z(lo, x)
    front: np.ndarray = np.zeros((0, 2))
    if h0 > 0:
        r, m = 0.5 * (zu[0] - zl[0]), 0.5 * (zu[0] + zl[0])
        a = np.linspace(math.pi / 2, 3 * math.pi / 2, 7)[1:-1]
        front = np.column_stack([h0 + r * np.cos(a), m + r * np.sin(a)])
    pts = np.vstack([np.column_stack([x[::-1], zu[::-1]]), front, np.column_stack([x, zl])[(1 if h0 <= 0 else 0):]])
    if h1 < 1:
        pts = np.vstack([pts, pts[:1]])
    return pts


def _place(surface, y: float, mirror: float, contour: np.ndarray) -> np.ndarray:
    """Põe um contorno (x/c, z/c) na estação ``y``."""
    from aircraft.export3d import _frame
    from aircraft.mesh import _dihedral_at, _point

    chord, offset, twist = surface.interpolate(y)[:3]
    le = _point(surface, y, chord, offset, 0.0, mirror)
    cdir, ndir = _frame(surface, surface.incidence + twist, _dihedral_at(surface, y), mirror)
    return le[None, :] + chord * (contour[:, :1] * cdir[None, :] + contour[:, 1:2] * ndir[None, :])


def _blend_foil(surface, resolve, y: float) -> np.ndarray:
    a_in, a_out, f = surface.interpolate(y)[3:6]
    return (1 - f) * resolve(a_in or a_out) + f * resolve(a_out or a_in)


def surface_parts(surface, resolve, roles: Dict[str, str], color, control_color) -> List[Part]:
    """Partes fixa e móveis de uma superfície, dos dois lados."""
    from aircraft.export3d import _sides

    parts: List[Part] = []
    ys = [s.y for s in surface.sections]
    cuts = sorted({*ys, *(y for c in surface.controls for y in (c.y_start, c.y_end) if ys[0] <= y <= ys[-1])})
    span = max(ys[-1], 1e-9)
    wing = surface.kind == SURFACE_WING
    for side in _sides(surface):
        fixed_p, fixed_n, fixed_y = [], [], []
        moving: Dict[int, list] = {}
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 1e-6:
                continue
            k = max(2, int(math.ceil((b - a) / span * 14)) + 1)
            st = np.linspace(a, b, k)
            ctrl = next(((i, c) for i, c in enumerate(surface.controls) if c.covers(0.5 * (a + b))), None)
            h = ctrl[1].hinge_chord if ctrl else 1.0
            loops = np.array([_place(surface, y, side, _foil_split(_blend_foil(surface, resolve, y), 0.0, h))
                              for y in st])
            out = loops[-1].mean(0) - loops[0].mean(0)
            out /= max(np.linalg.norm(out), 1e-12)
            for p, n, yy in ((*_surface_grid(loops), np.repeat(np.stack([st[:-1], st[1:], st[1:], st[:-1], st[1:],
                                                                      st[:-1]], 1), loops.shape[1] - 1, 0).ravel()),
                             (*_cap(loops[0], -out), None), (*_cap(loops[-1], out), None)):
                fixed_p.append(p)
                fixed_n.append(n)
                fixed_y.append(yy if yy is not None else np.full(len(p), a if n is not None and n[0] @ out < 0 else b))
            if ctrl:
                i, c = ctrl
                fl = np.array([_place(surface, y, side, _foil_split(_blend_foil(surface, resolve, y), h + 0.012, 1.0,
                                                                    7)) for y in st])
                moving.setdefault(i, []).append((fl, st, out))
        pos, nrm, yy = np.concatenate(fixed_p), np.concatenate(fixed_n), np.concatenate(fixed_y)
        parts.append(Part(surface.name, pos, _outward(pos, nrm), color,
                          _load_index(yy, span, side) if wing else None))
        for i, chunks in moving.items():
            c = surface.controls[i]
            p, n, y_ = [], [], []
            for fl, st, out in chunks:
                gp, gn = _surface_grid(fl)
                p += [gp]
                n += [gn]
                y_ += [np.repeat(np.stack([st[:-1], st[1:], st[1:], st[:-1], st[1:], st[:-1]], 1), fl.shape[1] - 1,
                                 0).ravel()]
                for loop, d, yv in ((fl[0], -out, st[0]), (fl[-1], out, st[-1])):
                    cp, cn = _cap(loop, d)
                    p.append(cp)
                    n.append(cn)
                    y_.append(np.full(len(cp), yv))
            pos, nrm, yy = np.concatenate(p), np.concatenate(n), np.concatenate(y_)
            foil0, foil1 = (_blend_foil(surface, resolve, v) for v in (c.y_start, c.y_end))
            hp = []
            for v, foil in ((c.y_start, foil0), (c.y_end, foil1)):
                ct = _foil_split(foil, c.hinge_chord, 1.0, 3)
                hp.append(_place(surface, v, side, np.array([[c.hinge_chord, float(np.mean(ct[2:-3, 1]))]]))[0])
            axis = hp[1] - hp[0]
            axis = axis / max(np.linalg.norm(axis), 1e-12)
            # Positivo: bordo de fuga para baixo (horizontal) ou para a direita (vertical).
            te = _place(surface, 0.5 * (c.y_start + c.y_end), side, np.array([[1.0, 0.0]]))[0]
            move = np.cross(axis, te - hp[0])
            want = np.array([0.0, 1.0, 0.0]) if surface.kind == SURFACE_VTAIL else np.array([0.0, 0.0, -1.0])
            if move @ want < 0:
                axis = -axis
            gain = c.gain * (-1.0 if c.antisymmetric and side < 0 else 1.0)
            # Elevon: outro comando na mesma peça; as duas deflexões somam.
            more = [(roles.get(o.name, ""), o.gain * (-1.0 if o.antisymmetric and side < 0 else 1.0))
                    for o in surface.controls if o is not c and o.covers(0.5 * (c.y_start + c.y_end))
                    and abs(o.hinge_chord - c.hinge_chord) < 1e-6]
            parts.append(Part(c.name, pos, _outward(pos, nrm), control_color,
                              _load_index(yy, span, side) if wing else None, roles.get(c.name, ""), hp[0], axis, gain,
                              more))
    return parts


def _outward(pos: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    return nrm


def _load_index(y: np.ndarray, span: float, side: float) -> np.ndarray:
    k = np.clip(np.abs(y) / span, 0, 1) * (N_LOAD - 1)
    return k + (0 if side > 0 else N_LOAD)


def _revolve(x: np.ndarray, r: np.ndarray, z0: float, seg: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0, 2 * math.pi, seg + 1)
    loops = np.stack([np.stack([np.full_like(th, a), b * np.cos(th), z0 + b * np.sin(th)], 1) for a, b in zip(x, r)])
    pos, nrm = _surface_grid(loops)
    ctr = pos.copy()
    ctr[:, 1], ctr[:, 2] = 0.0, z0
    flip = np.sum(nrm * (pos - ctr), 1) < 0
    nrm[flip] *= -1
    return pos, nrm


def _wheel(center: np.ndarray, radius: float, width: float, seg: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0, 2 * math.pi, seg + 1)
    ring = lambda y, r: np.stack([center[0] + r * np.cos(th), np.full_like(th, center[1] + y),
                                  center[2] + r * np.sin(th)], 1)
    w = width / 2
    return _surface_grid(np.stack([ring(-w, 0.0), ring(-w, 0.82 * radius), ring(-0.7 * w, radius),
                                   ring(0.7 * w, radius), ring(w, 0.82 * radius), ring(w, 0.0)]))


def _strut(a: np.ndarray, b: np.ndarray, r: float) -> Tuple[np.ndarray, np.ndarray]:
    d = b - a
    d = d / max(np.linalg.norm(d), 1e-12)
    u = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    th = np.linspace(0, 2 * math.pi, 9)
    ring = lambda p: p + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    return _surface_grid(np.stack([ring(a), ring(b)]))


def build_parts(aircraft: Aircraft, wheels: np.ndarray, roles: Dict[str, str], folder=None) -> List[Part]:
    """Todas as peças da aeronave. ``roles``: papel -> nome do comando."""
    from aircraft.export3d import airfoil_resolver

    resolve = airfoil_resolver(folder)
    by_name = {v: k for k, v in roles.items()}
    parts: List[Part] = []
    for s in aircraft.surfaces:
        parts += surface_parts(s, resolve, by_name, (0.80, 0.86, 0.94), (0.98, 0.62, 0.16))
    fus = aircraft.fuselage
    z_f, r_f = 0.0, 0.03
    if fus is not None:
        x, r = fus.radius_distribution(float(aircraft.wing.position[0]), n=36)
        z_f, r_f = fus.z_axis, 0.5 * fus.max_width
        parts.append(Part("fuselagem", *_revolve(x, r, z_f), (0.52, 0.60, 0.72)))
    if len(wheels):
        rad = float(np.clip(0.35 * (aircraft.cg_z - wheels[0, 2]), 0.025, 0.06))
        pos, nrm, ps, ns = [], [], [], []
        for w in wheels:
            c = w + np.array([0.0, 0.0, rad])
            p, n = _wheel(c, rad, 0.45 * rad)
            pos.append(p)
            nrm.append(n)
            top = np.array([w[0], 0.35 * w[1], z_f - 0.6 * r_f])
            p, n = _strut(top, c, 0.006)
            ps.append(p)
            ns.append(n)
        parts.append(Part("rodas", np.concatenate(pos), np.concatenate(nrm), (0.16, 0.18, 0.22)))
        parts.append(Part("pernas", np.concatenate(ps), np.concatenate(ns), (0.62, 0.66, 0.72)))
    return parts


# --------------------------------------------------------------------------- #
# Transformações
# --------------------------------------------------------------------------- #
def model_matrix(frame: Dict[str, float], cg: Sequence[float]) -> np.ndarray:
    """Geometria → mundo da vista (4×4)."""
    f, t, p = (math.radians(frame[k]) for k in ("phi", "theta", "psi"))
    cf, sf, ct, st, cp, sp = math.cos(f), math.sin(f), math.cos(t), math.sin(t), math.cos(p), math.sin(p)
    r = np.array([[ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
                  [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
                  [-st, sf * ct, cf * ct]])
    body = np.diag([-1.0, 1.0, -1.0])              # geometria → corpo
    world = np.diag([1.0, -1.0, -1.0])             # NED → vista
    m = np.eye(4)
    m[:3, :3] = world @ r @ body
    m[:3, 3] = np.array([frame["x"], -frame["y"], frame["h"]]) - m[:3, :3] @ np.asarray(cg, float)
    return m


def part_deflection(part: Part, defl: Dict[str, float]) -> float:
    """Deflexão da peça [°], antes do ganho dela, somando os comandos que a movem."""
    total = defl.get(part.control, 0.0) * part.gain + sum(defl.get(r, 0.0) * g for r, g in part.more)
    return total / part.gain if part.gain else 0.0


def hinge_matrix(part: Part, deflection_deg: float) -> np.ndarray:
    """Rotação da peça móvel em torno da dobradiça."""
    m = np.eye(4)
    if part.hinge is None:
        return m
    a = math.radians(deflection_deg * part.gain)
    x, y, z = part.axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    r = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)
    m[:3, :3] = r
    m[:3, 3] = part.hinge - r @ part.hinge
    return m


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= max(np.linalg.norm(f), 1e-12)
    s = np.cross(f, up)
    s /= max(np.linalg.norm(s), 1e-9)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ np.asarray(eye, float)
    return m


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


# --------------------------------------------------------------------------- #
# Estado da asa
# --------------------------------------------------------------------------- #
def strip_state(tables, frame: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Carga e estol nas ``2·N_LOAD`` estações.

    Devolve ``(cl/clmax, severidade 0–1)``. Com taxa de rolamento, a semiasa
    que desce voa num α local maior (``p·y/V``) e estola antes.
    """
    y = np.linspace(0, 1, N_LOAD) * float(tables.strip_y[-1])
    out_r, out_s = [], []
    for side in (1.0, -1.0):
        a = frame["alpha"] + side * 0.5 * frame.get("asym", 0.0) + np.degrees(math.radians(frame["p"]) * side * y / max(frame["v"], 1.0))
        k = np.clip(np.interp(a, tables.alpha, np.arange(len(tables.alpha))), 0, len(tables.alpha) - 1.001)
        i = k.astype(int)
        w = k - i
        col = np.interp(y, tables.strip_y, np.arange(len(tables.strip_y)))
        j = np.minimum(col.astype(int), len(tables.strip_y) - 2)
        g = col - j
        tab = np.nan_to_num(tables.strip_ratio)
        r = ((1 - w) * ((1 - g) * tab[i, j] + g * tab[i, j + 1]) + w * ((1 - g) * tab[i + 1, j] + g * tab[i + 1, j + 1]))
        st = np.interp(y, tables.strip_y, np.where(np.isfinite(tables.strip_alpha_stall), tables.strip_alpha_stall, 60))
        out_r.append(r)
        out_s.append(np.clip((a - st) / 1.5 + 0.35, 0.0, 1.0) * (a > st))
    return np.concatenate(out_r), np.concatenate(out_s)


# --------------------------------------------------------------------------- #
# Efeitos
# --------------------------------------------------------------------------- #
@dataclass
class Batch:
    """Triângulos coloridos ``(pos, rgba)``; ``additive`` soma luz."""

    pos: np.ndarray
    rgba: np.ndarray
    additive: bool = False


class Effects:
    """Desenha os efeitos nos eixos da geometria."""

    def __init__(self, show) -> None:
        self.show = show
        self.plane = show.aircraft
        self.tab = show.tables
        w = self.plane.wing
        self.half = float(w.sections[-1].y)
        self.y_te = np.linspace(-1, 1, 41) * self.half
        self.te = np.array([self._wing_point(y, 1.0) for y in self.y_te])
        t = self.plane.horizontal_tail
        self.tail_x = float(t.position[0] + t.sections[0].offset + 0.25 * t.sections[0].chord) if t else \
            float(self.te[:, 0].max() + 3 * w.mean_aerodynamic_chord)
        self.tail_z = float(t.position[2]) if t else 0.0
        self.tail_half = float(t.sections[-1].y) if t else 0.3
        rng = np.random.default_rng(4)
        tufts = []
        for side in (1.0, -1.0):
            for y in (np.arange(15) + 0.5) / 15 * self.half * 0.985:
                for f in (0.18, 0.38, 0.58, 0.78):
                    tufts.append((side, y, f, rng.uniform(0, 6.28), rng.uniform(5, 9)))
        self.tufts = np.array(tufts)
        self.tuft_p, self.tuft_n, self.tuft_c = self._tuft_frames()

    # -- geometria de apoio ---------------------------------------------- #
    def _wing_point(self, y: float, f: float) -> np.ndarray:
        from aircraft.mesh import _point

        w = self.plane.wing
        c, off = w.interpolate(abs(y))[:2]
        return _point(w, abs(y), c, off, f, 1.0 if y >= 0 else -1.0)

    def _tuft_frames(self):
        from aircraft.export3d import airfoil_resolver

        w = self.plane.wing
        res = airfoil_resolver(self.show.folder)
        p, n, c = [], [], []
        for side, y, f, _ph, _w in self.tufts:
            foil = _blend_foil(w, res, y)
            le = int(np.argmin(foil[:, 0]))
            up = foil[:le + 1][::-1]
            xs, idx = np.unique(up[:, 0], return_index=True)
            z = np.interp([f, f + 0.04], xs, up[idx, 1])
            q = _place(w, y, side, np.array([[f, z[0] + 0.004], [f + 0.04, z[1] + 0.004]]))
            t = q[1] - q[0]
            t /= np.linalg.norm(t)
            nn = np.cross(t, [0, 1.0, 0])
            p.append(q[0])
            n.append(nn if nn[2] > 0 else -nn)
            c.append(t)
        return np.array(p), np.array(n), np.array(c)

    # -- faixas voltadas para a câmera ------------------------------------ #
    @staticmethod
    def ribbon(paths: np.ndarray, width, rgba: np.ndarray, eye: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``paths (m, k, 3)`` em faixas; ``rgba (m, k, 4)``; ``width`` escalar ou (m, k)."""
        d = np.gradient(paths, axis=1)
        side = np.cross(d, eye - paths)
        side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-12)
        # Perto da câmera a faixa afina, para uma linha continuar parecendo linha.
        near = np.clip(np.linalg.norm(eye - paths, axis=2, keepdims=True) / 2.2, 0.12, 1.6)
        w = np.broadcast_to(np.asarray(width, float), paths.shape[:2])[..., None] * 0.5 * near
        a, b = paths - side * w, paths + side * w
        pos = np.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, :-1], b[:, 1:], a[:, 1:]], axis=2).reshape(-1, 3)
        c0, c1 = rgba[:, :-1], rgba[:, 1:]
        col = np.stack([c0, c0, c1, c0, c1, c1], axis=2).reshape(-1, 4)
        return pos, col

    # -- esteira da asa ---------------------------------------------------- #
    def wing_wake(self, f: Dict[str, float], t: float, eye: np.ndarray) -> List[Batch]:
        """Folha de vórtices descendo com o downwash, vórtices de ponta e a
        espessura da esteira viscosa na altura da empenagem."""
        tab = self.tab
        a = f["alpha"]
        eps = tab.at(tab.eps, a)
        cl = max(tab.at(tab.cl, a), 0.0)
        strength = float(np.clip(cl / max(tab.cl_max, 0.3), 0.0, 1.0))
        if f["v"] < 2.0:
            return []
        x1 = self.tail_x + 0.55 * (self.tail_x - self.te[:, 0].min()) + 0.3
        s = np.linspace(0, 1, 26)
        ang = math.radians(a - eps)
        side = -math.tan(math.radians(f["beta"]))
        n = len(self.te)
        path = np.zeros((n, len(s), 3))
        for i, p in enumerate(self.te):
            dx = (x1 - p[0]) * s
            path[i] = np.column_stack([p[0] + dx, p[1] * (1 - 0.06 * strength * s) + side * dx,
                                       p[2] + dx * math.tan(ang)])
        # Enrolamento: as pontas da folha sobem em volta do vórtice.
        rel = np.abs(self.y_te) / self.half
        roll = np.clip((rel - 0.86) / 0.14, 0, 1)[:, None] * (s[None, :] ** 0.8) * 0.05 * self.half * strength
        path[:, :, 2] += roll
        out: List[Batch] = []
        # Folha translúcida, com linhas que andam para trás.
        q = path
        pos = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, :-1], q[1:, 1:], q[:-1, 1:]], 2).reshape(-1, 3)
        fade = (1 - s) ** 0.7
        stall = np.interp(np.abs(self.y_te), tab.strip_y, (tab.strip_alpha_stall <= a).astype(float))
        base = np.array([0.36, 0.70, 1.0])[None, :] * (1 - stall[:, None]) + np.array([1.0, 0.55, 0.2])[None, :] * \
            stall[:, None]
        al = (0.05 + 0.13 * strength) * fade[None, :] * (0.6 + 0.4 * np.sin(38 * (s[None, :] - t * 0.6)) ** 2)
        c = np.concatenate([np.repeat(base[:, None, :], len(s), 1), np.broadcast_to(al[..., None], (n, len(s), 1))], 2)
        col = np.stack([c[:-1, :-1], c[1:, :-1], c[1:, 1:], c[:-1, :-1], c[1:, 1:], c[:-1, 1:]], 2).reshape(-1, 4)
        out.append(Batch(pos, col))
        pick = slice(2, n - 2, 4)
        al = (0.10 + 0.55 * strength) * fade[None, :] * np.ones((n, 1))
        c = np.concatenate([np.repeat(base[:, None, :], len(s), 1), al[..., None]], 2)
        out.append(Batch(*self.ribbon(path[pick], 0.004, c[pick], eye)))
        # Vórtices de ponta: hélices que crescem com o CL.
        k = 150
        u = np.linspace(0, 1, k)
        helix = []
        for i, sgn in ((n - 1, -1.0), (0, 1.0)):
            core = np.stack([np.interp(u, s, path[i, :, j]) for j in range(3)], 1)
            for ph in (0.0, math.pi):
                r = (0.006 + 0.030 * self.half * strength * np.sqrt(u))
                th = sgn * (u * 34 - t * 9.0) + ph
                helix.append(core + np.column_stack([np.zeros(k), r * np.cos(th), r * np.sin(th)]))
        hp = np.array(helix)
        c = np.zeros((4, k, 4))
        c[..., :3] = (0.75, 0.92, 1.0)
        c[..., 3] = (0.15 + 0.85 * strength) * (1 - u) ** 0.6 * np.clip(u * 20, 0, 1)
        out.append(Batch(*self.ribbon(hp, 0.0065, c, eye)))
        # Esteira viscosa (Silverstein e Katzoff) até a empenagem.
        half = tab.at(tab.wake_half, a)
        if half > 1e-4:
            m = 16
            u = np.linspace(0, 1, m)
            x0 = float(self.te[len(self.te) // 2, 0])
            z0 = float(self.te[len(self.te) // 2, 2])
            xx = x0 + (self.tail_x + 0.12 - x0) * u
            zz = z0 + (xx - x0) * math.tan(ang)
            hh = half * np.sqrt((u + 0.08) / 1.08)
            tris, cols = [], []
            for yv in (-self.tail_half, self.tail_half):
                lo = np.column_stack([xx, np.full(m, yv), zz - hh])
                hi = np.column_stack([xx, np.full(m, yv), zz + hh])
                tris.append(np.stack([lo[:-1], hi[:-1], hi[1:], lo[:-1], hi[1:], lo[1:]], 1).reshape(-1, 3))
                cols.append(np.tile([0.95, 0.55, 0.85, 0.06], (6 * (m - 1), 1)))
            for sg in (-1, 1):
                l_, r_ = (np.column_stack([xx, np.full(m, yv), zz + sg * hh]) for yv in
                          (-self.tail_half, self.tail_half))
                tris.append(np.stack([l_[:-1], r_[:-1], r_[1:], l_[:-1], r_[1:], l_[1:]], 1).reshape(-1, 3))
                cols.append(np.tile([0.95, 0.55, 0.85, 0.09], (6 * (m - 1), 1)))
            out.append(Batch(np.concatenate(tris), np.concatenate(cols)))
            edge = np.array([np.column_stack([xx, np.full(m, yv), zz + sg * hh]) for yv in
                             (-self.tail_half, self.tail_half) for sg in (-1, 1)])
            out.append(Batch(*self.ribbon(edge, 0.004, np.tile([0.98, 0.62, 0.90, 0.55], (4, m, 1)), eye)))
        # Downwash: setas na frente da empenagem, comprimento ∝ ε.
        if eps > 0.05:
            ys = np.linspace(-0.8, 0.8, 5) * self.tail_half
            arrows = []
            for y in ys:
                bob = 0.02 * math.sin(6 * t + 9 * y)
                p0 = np.array([self.tail_x - 0.16, y, self.tail_z + 0.10 + bob])
                arrows.append(np.stack([p0, p0 - [0, 0, 0.028 * eps]]))
            out += self.arrows(np.array(arrows), (0.55, 0.85, 1.0, 0.95), 0.007, eye)
        return out

    # -- jato da hélice ---------------------------------------------------- #
    def propwash(self, f: Dict[str, float], t: float, eye: np.ndarray) -> List[Batch]:
        """Tubo contraído do disco atuador, com hélices que giram e avançam."""
        from aircraft.slipstream import Propeller

        pr = self.tab.prop
        if not pr or f["throttle"] < 0.02:
            return []
        thrust = f["throttle"] * self.tab.thrust(f["v"]) / max(pr["count"], 1)
        if thrust <= 0:
            return []
        out: List[Batch] = []
        v = max(f["v"], 0.5)
        x_te = float(self.te[len(self.te) // 2, 0])
        length = self.tail_x + 0.55 - pr["x"]
        s = np.linspace(0, 1, 70)
        dx = length * s
        lin = (self.tab.alpha >= 0) & (self.tab.alpha <= 8)
        grad = float(np.polyfit(self.tab.alpha[lin], self.tab.eps[lin], 1)[0]) if lin.sum() > 1 else 0.3
        for k in range(pr["count"]):
            sign = 1.0 if k == 0 else -1.0
            p = Propeller(pr["x"], sign * pr["y"], pr["z"], pr["diameter"], thrust, v, self.show.density,
                          recovery_x=x_te, curved=True, alpha_deg=f["alpha"], beta_deg=-f["beta"],
                          eps_gradient=max(grad, 0.0))
            vi = p.induced_velocity()
            yc, zc, _ty, _tz = p.axis_path(dx)
            du = vi * (1 + dx / np.sqrt(dx * dx + p.radius ** 2))
            r = p.radius * np.sqrt((v + vi) / (v + du))
            gain = float(np.clip(du[-1] / v, 0.05, 2.0))
            spin = 1.0 if pr["clockwise"] == (k == 0) else -1.0
            paths = []
            for j in range(6):
                for scale in (1.0, 0.6):
                    th = spin * (2 * math.pi * (j / 6 + 1.15 * s / (1 + 0.6 * min(v / 20, 1.5))) - 7.0 * t)
                    paths.append(np.column_stack([pr["x"] + dx, yc + scale * r * np.sin(th),
                                                  zc + scale * r * np.cos(th)]))
            paths = np.array(paths)
            c = np.zeros((len(paths), len(s), 4))
            c[..., :3] = (0.25, 0.95, 0.80)
            pulse = 0.55 + 0.45 * np.sin(2 * math.pi * (s * 5 - 2.2 * t)) ** 2
            c[..., 3] = np.clip(0.20 + 0.45 * gain, 0, 0.8) * (1 - s) ** 0.45 * pulse * np.clip(s * 25, 0, 1)
            out.append(Batch(*self.ribbon(paths, 0.0045, c, eye), additive=False))
            th = np.linspace(0, 2 * math.pi, 41)
            rings, rc = [], []
            for j in range(5):
                u = ((j / 5 + 0.55 * t) % 1.0)
                rr, yy, zz = (np.interp(u, s, q) for q in (r, yc, zc))
                rings.append(np.column_stack([np.full_like(th, pr["x"] + u * length), yy + rr * np.sin(th),
                                              zz + rr * np.cos(th)]))
                rc.append(np.tile([0.45, 1.0, 0.88, 0.5 * (1 - u) * min(1.0, u * 8)], (len(th), 1)))
            out.append(Batch(*self.ribbon(np.array(rings), 0.004, np.array(rc), eye)))
        return out

    def propeller(self, f: Dict[str, float], t: float) -> List[Batch]:
        """Pás e disco translúcido."""
        pr = self.tab.prop
        if not pr:
            return []
        out = []
        r = 0.5 * pr["diameter"]
        for k in range(pr["count"]):
            y = pr["y"] * (1 if k == 0 else -1)
            c = np.array([pr["x"], y, pr["z"]])
            on = f["throttle"]
            th = np.linspace(0, 2 * math.pi, 49)
            ring = c + np.column_stack([np.zeros_like(th), r * np.cos(th), r * np.sin(th)])
            tri = np.stack([np.broadcast_to(c, (48, 3)), ring[:-1], ring[1:]], 1).reshape(-1, 3)
            col = np.tile([[0.7, 0.85, 1, 0.03], [0.7, 0.85, 1, 0.16], [0.7, 0.85, 1, 0.16]], (48, 1))
            col[:, 3] *= 0.3 + 0.7 * on
            blades = []
            for b in range(2):
                a = t * (4 + 31 * on) + b * math.pi
                d = np.array([0, math.cos(a), math.sin(a)])
                e = np.array([0.35, -math.sin(a) * 0.9, math.cos(a) * 0.9])
                w = 0.055 * r / 0.5
                p0, p1, p2 = c + 0.06 * r * d, c + 0.55 * r * d, c + r * d
                quad = [p0 - e * w * 0.5, p1 - e * w, p1 + e * w, p0 - e * w * 0.5, p1 + e * w, p0 + e * w * 0.5,
                        p1 - e * w, p2 - e * w * 0.3, p2 + e * w * 0.3, p1 - e * w, p2 + e * w * 0.3, p1 + e * w]
                blades += quad
            out.append(Batch(np.array(blades), np.tile([0.18, 0.20, 0.25, 0.92 - 0.35 * on], (len(blades), 1))))
            out.append(Batch(tri, col))
        return out

    # -- tufos de lã -------------------------------------------------------- #
    def wool(self, f: Dict[str, float], t: float, severity: np.ndarray, eye: np.ndarray) -> List[Batch]:
        """Fios colados no extradorso: retos com o escoamento preso, batendo
        e virando para a frente onde a faixa estolou."""
        side, y, ph, w = self.tufts[:, 0], self.tufts[:, 1], self.tufts[:, 3], self.tufts[:, 4]
        idx = y / self.half * (N_LOAD - 1)
        sev = np.where(side > 0, np.interp(idx, np.arange(N_LOAD), severity[:N_LOAD]),
                       np.interp(idx, np.arange(N_LOAD), severity[N_LOAD:]))
        n = 7
        s = np.linspace(0, 1, n)
        length = 0.045 * self.half
        lat = np.cross(self.tuft_n, self.tuft_c)
        lift = sev[:, None] * (0.55 + 0.45 * np.sin(w[:, None] * t * 1.7 + ph[:, None] + 2.5 * s))
        swing = sev[:, None] * 1.5 * np.sin(w[:, None] * t + ph[:, None] + 3.0 * s) \
            + 0.05 * np.sin(18 * t + ph[:, None] + 4 * s)
        along = 1 - 1.35 * sev[:, None] * (0.5 + 0.5 * np.sin(w[:, None] * 0.8 * t + 2 * ph[:, None]))
        paths = (self.tuft_p[:, None, :] + length * s[None, :, None] * (
            along[..., None] * self.tuft_c[:, None, :] + swing[..., None] * lat[:, None, :]
            + 0.9 * lift[..., None] * self.tuft_n[:, None, :]))
        good, bad = np.array([0.05, 0.16, 0.34, 0.95]), np.array([1.0, 0.95, 0.25, 1.0])
        c = good[None, None, :] * (1 - np.minimum(1, 2 * sev))[:, None, None] + bad[None, None, :] * \
            np.minimum(1, 2 * sev)[:, None, None]
        c = np.broadcast_to(c, (len(sev), n, 4))
        return [Batch(*self.ribbon(paths, 0.0050 + 0.003 * sev[:, None] * np.ones(n), c, eye))]

    def separation(self, f: Dict[str, float], t: float, severity: np.ndarray, eye: np.ndarray) -> List[Batch]:
        """Bolhas de recirculação saindo das faixas estoladas."""
        if not np.any(severity > 0.02):
            return []
        rng = np.random.default_rng(11)
        m = 90
        yk = rng.uniform(0, 2 * N_LOAD, m)
        phase, rate, size = rng.uniform(0, 1, m), rng.uniform(0.5, 0.9, m), rng.uniform(0.35, 1.0, m)
        sev = severity[np.minimum(yk.astype(int), 2 * N_LOAD - 1)]
        keep = sev > 0.02
        yk, phase, rate, size, sev = (v[keep] for v in (yk, phase, rate, size, sev))
        a = math.radians(f["alpha"])
        th = np.linspace(0, 2 * math.pi * 0.85, 12)
        paths, cols = [], []
        for k, ph, rt, sz, sv in zip(yk, phase, rate, size, sev):
            left = k >= N_LOAD
            y = (k - (N_LOAD if left else 0)) / (N_LOAD - 1) * self.half
            y = min(y, self.half) * (-1 if left else 1)
            u = (ph + rt * t) % 1.0
            chord = self.plane.wing.interpolate(abs(y))[0]
            p = self._wing_point(y, 0.25 + 0.75 * min(u * 1.6, 1.0))
            back = max(u * 1.6 - 1.0, 0.0) * 1.2 * chord
            p = p + np.array([back * math.cos(a), 0, back * math.sin(a) + chord * (0.09 + 0.13 * u) * (0.5 + sv)])
            r = chord * 0.10 * sz * (0.4 + u)
            q = th - 7 * t * (0.6 + sz)
            paths.append(p + np.column_stack([r * np.cos(q), 0.15 * r * np.sin(2 * q), r * 0.7 * np.sin(q)]))
            c = np.tile([1.0, 0.62, 0.22, 0.75 * sv * math.sin(math.pi * u) ** 0.7], (len(th), 1))
            c[:, 3] *= np.linspace(0.1, 1, len(th))
            cols.append(c)
        return [Batch(*self.ribbon(np.array(paths), 0.006, np.array(cols), eye))]

    # -- forças ------------------------------------------------------------- #
    def windsock(self, f: Dict[str, float], t: float, eye: np.ndarray, at: float = 0.0) -> List[Batch]:
        """Birutas ao lado da pista, em eixos do mundo: apontam para onde o vento
        sopra e levantam com ele (na horizontal a partir de 6 m/s)."""
        wind = float(f.get("wind", 0.0))
        out = []
        x0 = 25.0 * math.floor(f["x"] / 25.0)
        lift = min(abs(wind) / 6.0, 1.0)
        side = at or (3.2 if eye[1] < 0 else -3.2)
        for x in (x0, x0 + 25.0, x0 + 50.0):
            top = np.array([x, side, 1.15])
            pole = np.array([[[x, side, 0.0], top]])
            pos, col = self.ribbon(pole, 0.035, np.full((1, 2, 4), (0.85, 0.88, 0.95, 1.0)), eye)
            out.append(Batch(pos, col))
            sway = 0.10 * math.sin(5.0 * t + x)
            d = np.array([sway, math.copysign(1.0, wind) * lift, -(1.0 - lift) - 0.05])
            d /= np.linalg.norm(d)
            a, b = np.cross(d, [1.0, 0, 0]), np.array([1.0, 0, 0])
            a = a / max(np.linalg.norm(a), 1e-9)
            b = np.cross(d, a)
            th = np.linspace(0, 2 * math.pi, 13)
            rings = [top + d * s * 0.75 + (0.11 - 0.05 * s) * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)
                     for s in np.linspace(0, 1, 6)]
            for k in range(5):
                p, q = rings[k], rings[k + 1]
                tri = np.stack([p[:-1], p[1:], q[1:], p[:-1], q[1:], q[:-1]], axis=1).reshape(-1, 3)
                color = (1.0, 0.55, 0.10, 1.0) if k % 2 == 0 else (0.96, 0.96, 0.98, 1.0)
                out.append(Batch(tri, np.tile(color, (len(tri), 1))))
        return out

    def arrows(self, seg: np.ndarray, rgba, width: float, eye: np.ndarray) -> List[Batch]:
        """Setas ``(m, 2, 3)`` voltadas para a câmera."""
        rgba = np.broadcast_to(np.asarray(rgba, float), (len(seg), 4))
        d = seg[:, 1] - seg[:, 0]
        length = np.linalg.norm(d, axis=1, keepdims=True)
        ok = length[:, 0] > 1e-4
        if not ok.any():
            return []
        seg, rgba, d, length = seg[ok], rgba[ok], d[ok], length[ok]
        u = d / length
        head = np.minimum(length, 5 * width)
        neck = seg[:, 1] - u * head
        side = np.cross(u, eye - seg[:, 1])
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        w = width * 0.5
        a, b = seg[:, 0], neck
        pos = np.stack([a - side * w, a + side * w, b + side * w, a - side * w, b + side * w, b - side * w,
                        neck - side * 3.2 * w, neck + side * 3.2 * w, seg[:, 1]], 1).reshape(-1, 3)
        return [Batch(pos, np.repeat(rgba, 9, 0))]

    def forces(self, f: Dict[str, float], m: np.ndarray, eye: np.ndarray) -> Tuple[List[Batch], List[tuple]]:
        """Sustentação, arrasto, tração, peso e carga da empenagem, na mesma
        escala. Também devolve os rótulos ``(texto, ponto, cor)``."""
        tab, sh = self.tab, self.show
        q = 0.5 * sh.density * f["v"] ** 2 * tab.s
        a, w = f["alpha"], sh.mass * 9.80665
        scale = 0.55 / w
        ar = math.radians(a)
        cg = np.array([self.plane.cg_x, 0.0, self.plane.cg_z])
        up = m[:3, :3].T @ np.array([0, 0, 1.0])
        lift_dir = np.array([-math.sin(ar), 0, math.cos(ar)])
        drag_dir = np.array([math.cos(ar), 0, math.sin(ar)])
        x_ac = float(np.clip(cg[0] - tab.at(tab.cm, a) / max(tab.at(tab.cl, a), 0.15) * tab.c, cg[0] - tab.c,
                             cg[0] + 2 * tab.c))
        lift = tab.at(tab.cl, a) * q
        de = math.radians(f["de"])
        tail = tab.at(tab.cl_de, a) * tab.at(tab.q_tail, a) * tab.prop_gain("pitch", f["v"], f["throttle"]) * de * q
        items = [("L", np.array([x_ac, 0, cg[2]]), lift_dir * lift, (0.40, 0.72, 1.0, 0.95), lift),
                 ("W", cg, -up * w, (0.93, 0.93, 0.97, 0.95), w),
                 ("D", cg + [0.02, 0, 0], drag_dir * tab.at(tab.cd, a) * q, (0.95, 0.45, 0.85, 0.95),
                  tab.at(tab.cd, a) * q)]
        pr = tab.prop
        thr = f["throttle"] * tab.thrust(f["v"])
        nose = np.array([pr["x"], 0, pr["z"]]) if pr else cg - [0.35, 0, 0]
        items.append(("T", nose, np.array([-1.0, 0, 0]) * thr, (0.25, 0.95, 0.80, 0.95), thr))
        if self.plane.horizontal_tail is not None:
            items.append(("ΔL prof.", np.array([self.tail_x, 0, self.tail_z]), lift_dir * tail, (1.0, 0.70, 0.2, 0.95),
                          tail))
        seg = np.array([[p, p + v * scale] for _n, p, v, _c, _f in items])
        lab = [(f"{n} {val:.0f} N", s[1], c[:3]) for (n, _p, _v, c, val), s in zip(items, seg) if abs(val) > 0.5]
        return self.arrows(seg, [c for _n, _p, _v, c, _f in items], 0.014, eye), lab

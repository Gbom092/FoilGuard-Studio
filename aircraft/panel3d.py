r"""Método de painéis 3D de baixa ordem com espessura (fontes + dipolos).

Formulação de Dirichlet de Morino (Katz & Plotkin, *Low-Speed
Aerodynamics*, cap. 12; a mesma família do método 3D do XFLR5 e do VSAERO):

* cada painel quadrilátero plano tem fonte :math:`\sigma` e dipolo :math:`\mu`
  constantes; :math:`\sigma = -\mathbf n\cdot\mathbf V_\infty` (sem
  penetração) e :math:`\mu` é o potencial de perturbação na superfície;
* a condição é potencial de perturbação nulo **dentro** dos corpos, imposta no
  centróide de cada painel (lado de dentro: autoinfluência :math:`-\tfrac12`);
* esteira de dipolos de cada faixa do bordo de fuga com
  :math:`\mu_w = \mu_{extradorso} - \mu_{intradorso}` (Kutta), primeiro ao
  longo do eixo x do corpo até depois da última superfície (para não atravessar
  a empenagem) e daí na direção do escoamento livre;
* velocidade tangencial = :math:`\mathbf V_{\infty,t} + \nabla_t\mu`
  (diferenças na malha estruturada de cada superfície),
  :math:`C_p = 1 - |\mathbf V_t|^2/V_\infty^2`, e as forças por integração da
  pressão.

As influências usam as fórmulas exatas do painel plano: o dipolo é o ângulo
sólido (forma robusta de van Oosterom & Strackee, por triângulos) e a fonte,
os termos de aresta mais :math:`-|z|\,\Omega`.

Ao contrário do VLM, a espessura do perfil entra: dá a distribuição de
pressão real nas duas faces (pico de sucção, recuperação), o efeito da
espessura no CLα e, com a fuselagem ligada, a interferência asa–corpo por um
corpo de verdade. É invíscido: sem arrasto de atrito nem estol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FOUR_PI = 4.0 * math.pi


# --------------------------------------------------------------------------- #
# Influências do painel plano
# --------------------------------------------------------------------------- #
@dataclass
class PanelSet:
    corners: np.ndarray            # (n, 4, 3)
    center: np.ndarray             # (n, 3)
    normal: np.ndarray             # (n, 3)
    e1: np.ndarray
    e2: np.ndarray
    area: np.ndarray
    local: np.ndarray              # (n, 4, 2) cantos no plano do painel

    @classmethod
    def from_corners(cls, corners: np.ndarray) -> "PanelSet":
        c = np.asarray(corners, float)
        center = c.mean(axis=1)
        d1 = c[:, 2] - c[:, 0]
        d2 = c[:, 3] - c[:, 1]
        nrm = np.cross(d1, d2)
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        normal = nrm / np.maximum(2 * area, 1e-30)[:, None]
        e1 = d1 - np.sum(d1 * normal, axis=1)[:, None] * normal
        e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-30)[:, None]
        e2 = np.cross(normal, e1)
        rel = c - center[:, None, :]
        local = np.stack([np.einsum("nkj,nj->nk", rel, e1), np.einsum("nkj,nj->nk", rel, e2)], axis=2)
        return cls(c, center, normal, e1, e2, area, local)

    def __len__(self) -> int:
        return len(self.center)


def influence(points: np.ndarray, panels: PanelSet, inside_self: Optional[np.ndarray] = None,
              chunk: int = 256, core: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    r"""Matrizes ``(m, n)`` de potencial por dipolo unitário (:math:`\Omega/4\pi`)
    e por fonte unitária (:math:`-\frac1{4\pi}\iint dA/r`).

    ``inside_self[i] = j`` diz que o ponto ``i`` é o centróide do painel ``j``
    visto de dentro: o dipolo vale :math:`-1/2` e a fonte, só os termos de
    aresta. ``core`` > 0 suaviza o salto do dipolo a menos de ``core`` do plano
    do painel (esteira que passa rente à empenagem), como o núcleo do vórtice
    no VLM.
    """
    P = np.asarray(points, float)
    m, n = len(P), len(panels)
    D = np.empty((m, n))
    S = np.empty((m, n))
    loc = panels.local
    xk = loc[:, :, 0]
    yk = loc[:, :, 1]
    xk1 = np.roll(xk, -1, axis=1)
    yk1 = np.roll(yk, -1, axis=1)
    dk = np.hypot(xk1 - xk, yk1 - yk)                       # (n, 4)
    for a in range(0, m, chunk):
        b = min(m, a + chunk)
        rel = P[a:b, None, :] - panels.center[None, :, :]
        x = np.einsum("mnj,nj->mn", rel, panels.e1)
        y = np.einsum("mnj,nj->mn", rel, panels.e2)
        z = np.einsum("mnj,nj->mn", rel, panels.normal)
        if inside_self is not None:
            own = inside_self[a:b]
            rows = np.where(own >= 0)[0]
            z[rows, own[rows]] = 0.0
        # Vetores do ponto aos cantos (no referencial do painel).
        R = np.stack([xk[None] - x[..., None], yk[None] - y[..., None], np.broadcast_to(-z[..., None], x.shape + (4,))],
                     axis=-1)                                 # (mb, n, 4, 3)
        r = np.linalg.norm(R, axis=-1)                        # (mb, n, 4)
        # Ângulo sólido (dois triângulos 0-1-2 e 0-2-3), positivo do lado da normal.
        omega = np.zeros(x.shape)
        for i1, i2 in ((1, 2), (2, 3)):
            R0, R1, R2 = R[..., 0, :], R[..., i1, :], R[..., i2, :]
            r0, r1, r2 = r[..., 0], r[..., i1], r[..., i2]
            num = np.einsum("...j,...j->...", R0, np.cross(R1, R2))
            den = (r0 * r1 * r2 + np.einsum("...j,...j->...", R0, R1) * r2
                   + np.einsum("...j,...j->...", R0, R2) * r1 + np.einsum("...j,...j->...", R1, R2) * r0)
            omega += 2.0 * np.arctan2(num, den)
        omega = -omega
        # Termos de aresta da fonte.
        rk1 = np.roll(r, -1, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            qk = ((x[..., None] - xk[None]) * (yk1 - yk)[None] - (y[..., None] - yk[None]) * (xk1 - xk)[None]) \
                / np.where(dk > 1e-14, dk, 1.0)[None]
            num = r + rk1 + dk[None]
            den = r + rk1 - dk[None]
            lk = np.where((dk[None] > 1e-14) & (den > 1e-14), np.log(np.maximum(num, 1e-300) / np.maximum(den, 1e-300)),
                          0.0)
        line = np.sum(np.where(dk[None] > 1e-14, qk * lk, 0.0), axis=-1)
        if inside_self is not None:
            rows = np.where(own >= 0)[0]
            omega[rows, own[rows]] = -2.0 * math.pi
        if core > 0:
            omega = omega * (1.0 - np.exp(-(z / core) ** 2))
        D[a:b] = omega / FOUR_PI
        # q_k é negativo dentro do polígono (vértices anti-horários vistos da normal).
        S[a:b] = (line + np.abs(z) * np.abs(omega)) / FOUR_PI
    return D, S


# --------------------------------------------------------------------------- #
@dataclass
class Grid:
    """Painéis de uma superfície (malha estruturada ``(nj, nk)``)."""

    name: str
    kind: str                      # wing | body | cap
    start: int
    shape: Tuple[int, int]         # (estações-1, pontos de corda-1)
    lifting: bool = False
    hidden: Optional[np.ndarray] = None


@dataclass
class PanelModel:
    panels: PanelSet
    grids: List[Grid]
    te_upper: np.ndarray
    te_lower: np.ndarray
    wake_te: np.ndarray            # (nw, 2, 3) pontos do bordo de fuga de cada faixa
    wake_normal_ref: np.ndarray    # (nw, 3) normal do painel de extradorso no BF
    sref: float
    cref: float
    bref: float
    cg: np.ndarray
    hidden: np.ndarray             # painéis fora da integração das forças

    @property
    def n(self) -> int:
        return len(self.panels)


def _surface_grid(surface, resolve, n_chord: int, n_span: Optional[int] = None):
    """Pontos ``(nj, nk, 3)`` de ponta a ponta (superfícies simétricas)."""
    from aircraft.export3d import _resample, section_loops

    secs = surface.sections
    ns = max(2, int(n_span or surface.n_span))
    ys = 0.5 * (1 - np.cos(np.linspace(0, math.pi, ns + 1)))
    ys = secs[0].y + ys * (secs[-1].y - secs[0].y)
    for sec in secs:                                  # estações das seções sempre presentes
        ys = np.append(ys, sec.y)
    ys = np.unique(np.round(ys, 9))

    def loops(side):
        raw = section_loops(surface, resolve, side, ys)
        out = []
        for L in raw:
            out.append(L)
        return out

    def res(L):
        return L

    from aircraft.export3d import N_FOIL

    sel = np.unique(np.round(np.r_[np.linspace(0, N_FOIL - 1, n_chord + 1),
                                   np.linspace(N_FOIL - 1, 2 * N_FOIL - 2, n_chord + 1)])).astype(int)
    right = np.array([L[sel] for L in loops(1.0)])
    symmetric = surface.symmetric and not (surface.kind == "vtail" and abs(surface.position[1]) < 1e-9)
    # Só emenda as metades que se encontram no plano de simetria: um par de
    # winglets também começa em y = 0 da própria superfície, mas longe dele.
    if symmetric and abs(secs[0].y) < 1e-9 and abs(right[0][:, 1].mean()) < 0.05 * secs[0].chord:
        left = np.array([L[sel] for L in loops(-1.0)])[::-1]
        pts = np.concatenate([left[:-1], right], axis=0)
        return [pts]
    grids = [right]
    if symmetric:
        grids.append(np.array([L[sel] for L in loops(-1.0)])[::-1])
    return grids


def _unused_inside_other(aircraft, surf, loop: np.ndarray) -> bool:
    """A seção ``loop`` (raiz) fica dentro da espessura de outra superfície?"""
    c = loop.mean(axis=0)
    for other in aircraft.surfaces:
        if other is surf or other.kind == "vtail":
            continue
        x0 = other.position[0] + other.sections[0].offset
        c0 = other.sections[0].chord
        span = other.sections[-1].y
        if (x0 - 0.05 * c0 <= c[0] <= x0 + 1.05 * c0 and abs(c[1]) <= span
                and abs(c[2] - other.position[2]) <= 0.08 * c0):
            return True
    return False


def _clip_buried_root(aircraft, surf, resolve):
    """Deriva com a raiz dentro do profundor: começa a malha na face de cima
    dele. Corpos que se sobrepõem quebram a formulação de Dirichlet (o
    potencial interno de um vale para os painéis do outro); encostados, não."""
    import copy as _copy

    from aircraft.export3d import _interp
    from aircraft.geometry import Section

    if surf.kind != "vtail":
        return surf
    root = surf.sections[0]
    pt = np.array([surf.position[0] + root.offset + 0.5 * root.chord, surf.position[1], surf.position[2]])
    for other in aircraft.surfaces:
        if other is surf or other.kind == "vtail":
            continue
        x0 = other.position[0] + other.sections[0].offset
        c0 = other.sections[0].chord
        if not (x0 - 0.05 * c0 <= pt[0] <= x0 + 1.05 * c0 and abs(pt[1]) <= other.sections[-1].y):
            continue
        coords = resolve(other.sections[0].airfoil)
        half = 0.5 * float(np.max(coords[:, 1]) - np.min(coords[:, 1])) * c0
        dz = other.position[2] - surf.position[2]
        if abs(dz) > half + 1e-9:
            continue
        shift = dz + half + 0.02 * c0
        if shift <= root.y or shift >= surf.sections[-1].y:
            continue
        chord, offset, twist, a_in, a_out, frac = _interp(surf, shift)
        new = _copy.deepcopy(surf)
        keep = [sec for sec in new.sections if sec.y > shift + 1e-9]
        first = _copy.deepcopy(new.sections[0])
        first.y, first.chord, first.offset, first.twist = shift, chord, offset, twist
        new.sections = [first] + keep
        return new
    return surf


def _beside_tip(aircraft, surf, resolve):
    """Winglet ou endplate preso na ponta de outra superfície: vai para fora
    até a face interna dele encostar na tampa da ponta (folga de 1 % da
    corda), para os dois corpos não se sobreporem. Um par em cima e embaixo
    ganha a mesma folga entre as raízes. Devolve ``None`` se não é o caso."""
    import copy as _copy

    if surf.kind != "vtail" or not surf.symmetric or abs(surf.position[1]) < 1e-9:
        return None
    root = surf.sections[0]
    for other in aircraft.surfaces:
        if other is surf or other.kind == "vtail":
            continue
        tip = other.sections[-1]
        gap = 0.01 * tip.chord
        z_tip = other.position[2] + other.dihedral_height(tip.y)
        if abs(abs(surf.position[1]) - other.position[1] - tip.y) > 0.05 * tip.chord or \
                abs(surf.position[2] - z_tip) > 0.10 * tip.chord:
            continue
        coords = resolve(root.airfoil)
        half = 0.5 * float(np.max(coords[:, 1]) - np.min(coords[:, 1])) * root.chord
        toe = 0.5 * root.chord * abs(math.sin(math.radians(root.twist + surf.incidence)))
        new = _copy.deepcopy(surf)
        x, y, z = surf.position
        new.position = (x, y + math.copysign(half + toe + gap, y), z)
        twin = any(o is not surf and o.kind == "vtail" and np.allclose(o.position, surf.position, atol=1e-6)
                   for o in aircraft.surfaces)
        if twin and new.sections[1].y > 3 * gap:
            new.sections[0].y += gap
        return new
    return None


def _junction_mask(aircraft, panels: PanelSet, grids: List[Grid], resolve, stations: int) -> np.ndarray:
    """Painéis que saem do sistema na junção asa–corpo: os das superfícies
    que ficam dentro da fuselagem e os da fuselagem que ficam dentro da
    espessura de uma superfície. A união vira uma superfície fechada (com a
    junção em degraus de um painel), sem corpos sobrepostos."""
    from aircraft.export3d import _interp

    fus = aircraft.fuselage
    xs, rs = fus.radius_distribution(float(aircraft.wing.position[0]), n=stations + 1)
    c = panels.center
    out = np.zeros(len(panels), bool)
    body = next(g for g in grids if g.kind == "body")
    is_body = np.zeros(len(panels), bool)
    is_body[body.start: body.start + body.shape[0] * body.shape[1]] = True
    rad = np.interp(c[:, 0], xs, rs, left=0.0, right=0.0)
    dist = np.hypot(c[:, 1], c[:, 2] - fus.z_axis)
    out |= (~is_body) & (dist < rad)
    for surf in aircraft.surfaces:
        if surf.kind == "vtail":
            continue
        span = surf.sections[-1].y
        for i in np.where(is_body)[0]:
            y = abs(c[i, 1])
            if y > span:
                continue
            chord, offset, twist, a_in, a_out, frac = _interp(surf, y)
            x0 = surf.position[0] + offset
            u = (c[i, 0] - x0) / max(chord, 1e-9)
            if not (-0.02 <= u <= 1.02):
                continue
            foil = (1 - frac) * resolve(a_in) + frac * resolve(a_out)
            le = int(np.argmin(foil[:, 0]))
            up = np.interp(u, foil[: le + 1][::-1, 0], foil[: le + 1][::-1, 1])
            lo = np.interp(u, foil[le:, 0], foil[le:, 1])
            z_loc = (c[i, 2] - surf.position[2]) / chord + math.radians(surf.incidence + twist) * (u - 0.25)
            pad = 0.5 * (body.shape and (rs.max() * 2 * math.pi / max(body.shape[1], 1))) / chord
            if lo - pad <= z_loc <= up + pad:
                out[i] = True
    return out


def _stitch_junction(aircraft, corners: np.ndarray, grids: List[Grid], roots) -> Tuple[np.ndarray, np.ndarray]:
    """Costura asa–corpo: os painéis do corpo cobertos pela raiz saem do
    sistema e os vértices da borda do furo (e os que caem dentro do perfil da
    raiz) vão para o ponto mais próximo do laço da raiz. A união fica fechada
    a menos de cordas de um painel do laço (antes: degraus de um painel)."""
    from matplotlib.path import Path as _Path

    body = next(g for g in grids if g.kind == "body")
    n_body = body.shape[0] * body.shape[1]
    sl = slice(body.start, body.start + n_body)
    bc = corners[sl].copy()                          # (n, 4, 3)
    hidden = np.zeros(len(corners), bool)
    hid_body = np.zeros(n_body, bool)
    snap = np.zeros(bc.shape[:2], bool)
    dense_loops = []
    for loop, _, _ in roots:
        y0 = float(loop[:, 1].mean())
        closed = np.vstack([loop, loop[:1]])
        t = np.linspace(0, 1, len(closed))
        tt = np.linspace(0, 1, 40 * len(closed))
        dense = np.column_stack([np.interp(tt, t, closed[:, k]) for k in range(3)])
        dense_loops.append(dense)
        poly = _Path(closed[:, [0, 2]])
        side = np.sign(bc[..., 1]) == np.sign(y0)
        inside = poly.contains_points(bc.reshape(-1, 3)[:, [0, 2]]).reshape(bc.shape[:2]) & side
        cen = bc.mean(axis=1)
        hid_body |= poly.contains_points(cen[:, [0, 2]]) & (np.sign(cen[:, 1]) == np.sign(y0))
        snap |= inside
    # Vértices compartilhados entre painel escondido e visível também vão
    # para o laço (fecham o furo).
    key = np.round(bc, 9).reshape(-1, 3)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(bc.shape[:2])
    in_hid = np.zeros(len(uniq), bool)
    in_vis = np.zeros(len(uniq), bool)
    in_hid[inv[hid_body].ravel()] = True
    in_vis[inv[~hid_body].ravel()] = True
    snap |= (in_hid & in_vis)[inv]
    snap |= (np.zeros(len(uniq), bool) | np.isin(np.arange(len(uniq)), inv[snap]))[inv]
    targets = uniq.copy()
    for u in np.unique(inv[snap]):
        p = uniq[u]
        best, dmin = None, np.inf
        for dense in dense_loops:
            if np.sign(dense[0, 1]) != np.sign(p[1]) and abs(p[1]) > 1e-9:
                continue
            d = np.linalg.norm(dense - p, axis=1)
            k = int(np.argmin(d))
            if d[k] < dmin:
                best, dmin = dense[k], d[k]
        if best is not None:
            targets[u] = best
    bc = targets[inv]
    corners = corners.copy()
    corners[sl] = bc
    hidden[sl] = hid_body
    # Painéis do corpo que colapsaram (área ~0) também saem.
    ps = PanelSet.from_corners(bc)
    tiny = ps.area < 1e-4 * np.median(ps.area[ps.area > 0])
    hidden[sl] |= tiny
    return corners, hidden


def _clip_at_body(aircraft, surf, gap: float = 0.02):
    """Superfície que atravessa a fuselagem: cada semiasa começa na parede do
    corpo (folga ``gap`` × corda; zero na junção costurada)."""
    import copy as _copy

    from aircraft.export3d import _interp

    if surf.kind == "vtail" or not surf.symmetric:
        return surf
    fus = aircraft.fuselage
    root = surf.sections[0]
    xs, rs = fus.radius_distribution(float(aircraft.wing.position[0]), n=61)
    x_mid = surf.position[0] + root.offset + 0.5 * root.chord
    rad = float(np.interp(x_mid, xs, rs, left=0.0, right=0.0))
    if rad <= root.y or abs(surf.position[2] - fus.z_axis) > rad:
        return surf
    shift = math.sqrt(max(rad ** 2 - (surf.position[2] - fus.z_axis) ** 2, 0.0)) + gap * root.chord
    if shift >= surf.sections[-1].y:
        return surf
    chord, offset, twist, *_ = _interp(surf, shift)
    new = _copy.deepcopy(surf)
    keep = [sec for sec in new.sections if sec.y > shift + 1e-9]
    first = _copy.deepcopy(new.sections[0])
    first.y, first.chord, first.offset, first.twist = shift, chord, offset, twist
    new.sections = [first] + keep
    return new


def build_model(aircraft, folder=None, n_chord: int = 12, span_factor: float = 1.0, fuselage: bool = False,
                fuselage_stations: int = 24, fuselage_sides: int = 16) -> PanelModel:
    from aircraft.export3d import airfoil_resolver

    resolve = airfoil_resolver(folder)
    corners: List[np.ndarray] = []
    grids: List[Grid] = []
    te_up, te_lo, wake_te, wake_ref = [], [], [], []
    count = 0
    stitch = bool(fuselage and aircraft.fuselage is not None)
    roots: List[Tuple[np.ndarray, int, np.ndarray]] = []   # (laço da raiz, faixa do BF, normal ref.)
    for surf in aircraft.surfaces:
        surf = _beside_tip(aircraft, surf, resolve) or _clip_buried_root(aircraft, surf, resolve)
        clipped = False
        if stitch:
            new_surf = _clip_at_body(aircraft, surf, gap=0.0)
            clipped = new_surf is not surf
            surf = new_surf
        for pts in _surface_grid(surf, resolve, n_chord, max(2, int(round(surf.n_span * span_factor)))):
            nj, nk = pts.shape[0], pts.shape[1]
            quads = np.stack([pts[:-1, :-1], pts[:-1, 1:], pts[1:, 1:], pts[1:, :-1]], axis=2)  # (nj-1, nk-1, 4, 3)
            q = quads.reshape(-1, 4, 3)
            ps = PanelSet.from_corners(q)
            # Normais para fora: cada painel aponta para longe do centro da seção
            # dele. Vale para qualquer posição da superfície (o teste pela
            # direção do extradorso errava em winglets e endplates).
            ring = 0.5 * (pts[:-1].mean(axis=1) + pts[1:].mean(axis=1))
            up_dot = np.sum(ps.normal * ps.area[:, None] * (ps.center - np.repeat(ring, nk - 1, axis=0)), axis=1)
            if np.mean(up_dot) < 0:
                q = q[:, ::-1]
            corners.append(q)
            grids.append(Grid(surf.name, "wing", count, (nj - 1, nk - 1), True))
            for j in range(nj - 1):
                iu = count + j * (nk - 1)
                il = count + j * (nk - 1) + (nk - 2)
                te_up.append(iu)
                te_lo.append(il)
                wake_te.append(np.array([pts[j, 0], pts[j + 1, 0]]))
                wake_ref.append(PanelSet.from_corners(q[j * (nk - 1): j * (nk - 1) + 1]).normal[0])
            if clipped:
                # Raiz encostada na parede: a estação mais perto do corpo.
                jr = 0 if abs(pts[0, :, 1].mean()) < abs(pts[-1, :, 1].mean()) else nj - 1
                strip = len(te_up) - (nj - 1) + (0 if jr == 0 else nj - 2)
                roots.append((pts[jr].copy(), strip, wake_ref[strip].copy()))
            count += len(q)
            # Tampas das pontas (leque de triângulos degenerados em quadriláteros).
            for jj, flip in ((0, True), (nj - 1, False)):
                loop = pts[jj]
                yabs = abs(loop[:, 1].mean())
                if surf.symmetric and jj == 0 and surf.kind != "vtail" and yabs < 1e-6:
                    continue
                if clipped and roots and loop is not None and np.allclose(loop, roots[-1][0]):
                    continue                    # raiz costurada na fuselagem: sem tampa
                cen = loop.mean(axis=0)
                caps = np.array([[cen, loop[k], loop[k + 1], loop[k + 1]] for k in range(nk - 1)])
                cps = PanelSet.from_corners(caps)
                out_dir = cen - pts[nj // 2].mean(axis=0)
                if np.mean(np.sum(cps.normal * out_dir, axis=1)) < 0:
                    caps = caps[:, ::-1]
                corners.append(caps)
                grids.append(Grid(surf.name + " (ponta)", "cap", count, (1, nk - 1)))
                count += len(caps)
    hidden_list: List[int] = []
    if fuselage and aircraft.fuselage is not None:
        fus = aircraft.fuselage
        x, r = fus.radius_distribution(float(aircraft.wing.position[0]), n=fuselage_stations + 1)
        if roots:
            # Anéis extras ao longo das cordas de raiz (a costura precisa de
            # vértices do corpo perto de cada ponto do laço da raiz).
            extra = np.concatenate([np.linspace(L[:, 0].min(), L[:, 0].max(), n_chord + 1) for L, _, _ in roots])
            xn = np.unique(np.round(np.concatenate([x, extra]), 9))
            xn = xn[(xn > x[0]) & (xn < x[-1])]
            xi = (np.concatenate([[x[0]], xn, [x[-1]]]) - x[0]) / (x[-1] - x[0])
            r = 0.5 * fus.max_width * np.clip(4.0 * xi * (1.0 - xi), 0.0, 1.0) ** 0.75
            x = x[0] + xi * (x[-1] - x[0])
            fuselage_stations = len(x) - 1
        th = np.linspace(0, 2 * math.pi, fuselage_sides + 1)
        rings = np.array([[(xi, ri * math.cos(t), fus.z_axis + ri * math.sin(t)) for t in th] for xi, ri in zip(x, r)])
        quads = np.stack([rings[:-1, :-1], rings[1:, :-1], rings[1:, 1:], rings[:-1, 1:]], axis=2).reshape(-1, 4, 3)
        ps = PanelSet.from_corners(quads)
        axis_pt = np.column_stack([ps.center[:, 0], np.zeros(len(ps)), np.full(len(ps), fus.z_axis)])
        if np.mean(np.sum(ps.normal * (ps.center - axis_pt), axis=1)) < 0:
            quads = quads[:, ::-1]
        corners.append(quads)
        grids.append(Grid("fuselagem", "body", count, (fuselage_stations, fuselage_sides)))
        count += len(quads)
    allc = np.concatenate(corners, axis=0)
    panels = PanelSet.from_corners(allc)
    hidden = np.zeros(len(panels), bool)
    te_up_a, te_lo_a = np.array(te_up), np.array(te_lo)
    if stitch and roots:
        allc, hidden = _stitch_junction(aircraft, allc, grids, roots)
        panels = PanelSet.from_corners(allc)
        # Esteira de transporte: atrás do corpo, entre as duas raízes, leva a
        # circulação da raiz do mesmo lado (sustentação transportada pelo
        # corpo). Sai da cauda do corpo, não de dentro dele.
        fus = aircraft.fuselage
        x_tail = fus.nose_x(float(aircraft.wing.position[0])) + fus.length + 0.01 * aircraft.reference_chord
        te_up_l, te_lo_l = list(te_up_a), list(te_lo_a)
        for loop, strip, ref in roots:
            y0 = float(loop[:, 1].mean())
            z_te = float(wake_te[strip][:, 2].mean())
            a = np.array([max(x_tail, float(wake_te[strip][:, 0].max())), y0, z_te])
            b = np.array([a[0], 0.0, z_te])
            wake_te.append(np.array([a, b]) if y0 < 0 else np.array([b, a]))
            wake_ref.append(ref)
            te_up_l.append(te_up_a[strip])
            te_lo_l.append(te_lo_a[strip])
        te_up_a, te_lo_a = np.array(te_up_l), np.array(te_lo_l)
    elif fuselage and aircraft.fuselage is not None:
        hidden = _junction_mask(aircraft, panels, grids, resolve, fuselage_stations)
        # Faixas do bordo de fuga dentro do corpo: a esteira atrás da fuselagem
        # leva a circulação da raiz visível mais próxima (sustentação
        # transportada pelo corpo, como no VLM).
        wte = np.array(wake_te)
        ymid = np.abs(0.5 * (wte[:, 0, 1] + wte[:, 1, 1]))
        vis = ~(hidden[te_up_a] | hidden[te_lo_a])
        for k in np.where(~vis)[0]:
            same = np.where(vis & (np.abs(wte[:, 0, 0] - wte[k, 0, 0]) < 2 * aircraft.reference_chord))[0]
            if same.size:
                j = same[np.argmin(np.abs(ymid[same] - ymid[k]) + 10 * (np.sign(wte[same, 0, 1] + 1e-12)
                                                                         != np.sign(wte[k, 0, 1] + 1e-12)))]
                te_up_a[k], te_lo_a[k] = te_up_a[j], te_lo_a[j]
            # E sai de trás do corpo, não de dentro dele (não atravessa a parede).
            x_tail = aircraft.fuselage.nose_x(float(aircraft.wing.position[0])) + aircraft.fuselage.length
            wake_te[k] = wake_te[k].copy()
            wake_te[k][:, 0] = max(float(wake_te[k][0, 0]), x_tail + 0.01 * aircraft.reference_chord)
    return PanelModel(panels, grids, te_up_a, te_lo_a, np.array(wake_te), np.array(wake_ref),
                      aircraft.reference_area, aircraft.reference_chord, aircraft.reference_span,
                      np.array([aircraft.cg_x, 0.0, aircraft.cg_z]), hidden)


# --------------------------------------------------------------------------- #
@dataclass
class PanelSolution:
    alpha: float
    cl: float
    cd: float
    cm: float
    cp: np.ndarray
    mu: np.ndarray
    cy: float = 0.0
    force: Optional[np.ndarray] = None
    # Acoplamento viscoso (polares 2D):
    cd_profile: float = float("nan")
    strip_cl: Optional[np.ndarray] = None
    strip_alpha_eff: Optional[np.ndarray] = None
    stalled: int = 0
    iterations: int = 0
    converged: bool = True


@dataclass
class StripMap:
    """Faixas das superfícies (exceto deriva) para o acoplamento viscoso."""

    panels: List[np.ndarray]
    chord: np.ndarray
    width: np.ndarray
    y: np.ndarray
    inner: List[str]
    outer: List[str]
    frac: np.ndarray
    zero_lift: np.ndarray            # α_L0 da faixa [°]


def strip_map(model: "PanelModel", aircraft, zero_lift: Dict[str, float]) -> StripMap:
    out = StripMap([], [], [], [], [], [], [], [])
    by_name = {s.name: s for s in aircraft.surfaces}
    corners = model.panels.corners
    for g in model.grids:
        if g.kind != "wing":
            continue
        surf = by_name.get(g.name)
        if surf is None or surf.kind == "vtail":
            continue
        nj, nk = g.shape
        sy = np.array([sec.y for sec in surf.sections])
        for j in range(nj):
            idx = np.arange(g.start + j * nk, g.start + (j + 1) * nk)
            c = corners[idx]
            ys = c[..., 1]
            yabs = abs(float(ys.mean()))
            k = int(np.clip(np.searchsorted(sy, yabs) - 1, 0, max(len(sy) - 2, 0)))
            k1 = min(k + 1, len(sy) - 1)
            frac = 0.0 if k1 == k else float(np.clip((yabs - sy[k]) / max(sy[k1] - sy[k], 1e-12), 0, 1))
            a_in, a_out = surf.sections[k].airfoil, surf.sections[k1].airfoil
            out.panels.append(idx)
            out.chord.append(float(c[..., 0].max() - c[..., 0].min()))
            out.width.append(float(ys.max() - ys.min()))
            out.y.append(float(ys.mean()))
            out.inner.append(a_in)
            out.outer.append(a_out)
            out.frac.append(frac)
            out.zero_lift.append((1 - frac) * zero_lift.get(a_in, 0.0) + frac * zero_lift.get(a_out, 0.0))
    for k in ("chord", "width", "y", "frac", "zero_lift"):
        setattr(out, k, np.asarray(getattr(out, k), float))
    return out


def solve_viscous(solver: "PanelSolver", smap: StripMap, alpha: float, bank, speed: float, nu: float = 1.5e-5,
                  relax: float = 0.6, iterations: int = 40, tol: float = 2e-3) -> PanelSolution:
    """Acoplamento com polares 2D (decambering de faixas, como no VLM não
    linear): cada faixa ganha uma torção virtual Δα (transpiração) até que
    o cl dos painéis dela iguale o cl viscoso no ângulo efetivo
    α_ef = α_L0 + cl/(2π) − Δα. Dá a perda de sustentação e o estol pela
    polar, e o arrasto de perfil ∫cd·c·dy/S."""
    m = solver.model
    n_s = len(smap.panels)
    a_rad = math.radians(alpha)
    lift_dir = np.array([-math.sin(a_rad), 0.0, math.cos(a_rad)])
    re = np.maximum(speed * smap.chord / max(nu, 1e-9), 1e3)
    dal = np.zeros(n_s)
    pan = np.zeros(m.n)
    a0 = 2 * math.pi
    sol = None
    converged = False
    it = 0
    cl_strip = np.zeros(n_s)
    a_eff = np.zeros(n_s)
    cl_v = np.zeros(n_s)
    for it in range(1, iterations + 1):
        for k, idx in enumerate(smap.panels):
            pan[idx] = dal[k]
        sol = solver.solve(alpha, dalpha=pan)
        f = sol.force
        for k, idx in enumerate(smap.panels):
            cl_strip[k] = float(np.sum(f[idx] @ lift_dir)) / max(smap.chord[k] * smap.width[k], 1e-12)
        a_eff = smap.zero_lift + np.degrees(cl_strip / a0 - dal)
        for k in range(n_s):
            v = bank.cl_at_alpha(smap.inner[k], smap.outer[k], smap.frac[k], float(a_eff[k]), float(re[k]))
            cl_v[k] = v if math.isfinite(v) else cl_strip[k]
        err = cl_v - cl_strip
        if np.max(np.abs(err)) < tol:
            converged = True
            break
        dal = dal + relax * err / a0
    cd = np.array([bank.drag_at_alpha(smap.inner[k], smap.outer[k], smap.frac[k], float(a_eff[k]), float(re[k]))
                   for k in range(n_s)])
    cd = np.where(np.isfinite(cd), cd, 0.0)
    sol.cd_profile = float(np.sum(cd * smap.chord * smap.width) / m.sref)
    sol.strip_cl = cl_strip.copy()
    sol.strip_alpha_eff = a_eff.copy()
    stall = np.array([bank.alpha_cl_max(smap.inner[k], smap.outer[k], smap.frac[k], float(re[k]))
                      for k in range(n_s)])
    sol.stalled = int(np.sum(np.isfinite(stall) & (a_eff > stall)))
    sol.iterations = it
    sol.converged = converged
    return sol


class PanelSolver:
    """Monta a matriz uma vez por direção de esteira e resolve por α."""

    def __init__(self, model: PanelModel, wake_length: float = 0.0) -> None:
        self.model = model
        self.wake_length = wake_length or 30.0 * max(model.bref, model.cref)
        p = model.panels
        own = np.arange(len(p))
        self.Dmat, self.Smat = influence(p.center, p, inside_self=own)
        self._wake_cache: Dict[float, np.ndarray] = {}

    def _wake_matrix(self, alpha: float) -> np.ndarray:
        """Esteira de cada faixa: primeiro ao longo do eixo x do corpo até
        passar uma corda da última superfície (assim a esteira da asa não
        atravessa a empenagem, que é o que torna a matriz quase singular), e
        daí na direção do escoamento livre."""
        key = round(alpha, 6)
        if key in self._wake_cache:
            return self._wake_cache[key]
        m = self.model
        a = math.radians(alpha)
        te = m.wake_te
        x_end = float(np.max(m.panels.corners[..., 0])) + m.cref
        mid_a = te[:, 0].copy()
        mid_b = te[:, 1].copy()
        mid_a[:, 0] = np.maximum(x_end, mid_a[:, 0] + 0.25 * m.cref)
        mid_b[:, 0] = np.maximum(x_end, mid_b[:, 0] + 0.25 * m.cref)
        d = np.array([math.cos(a), 0.0, math.sin(a)]) * self.wake_length
        parts = [np.stack([te[:, 0], mid_a, mid_b, te[:, 1]], axis=1),
                 np.stack([mid_a, mid_a + d, mid_b + d, mid_b], axis=1)]
        Dw = np.zeros((m.n, len(te)))
        for corners in parts:
            ws = PanelSet.from_corners(corners)
            flip = np.sum(ws.normal * m.wake_normal_ref, axis=1) < 0
            corners[flip] = corners[flip][:, ::-1]
            ws = PanelSet.from_corners(corners)
            Dp, _ = influence(m.panels.center, ws)
            Dw += Dp
        self._wake_cache = {key: Dw}
        return Dw

    def _lu(self, alpha: float):
        """Fatoração LU do sistema (ativos) para esse α (a esteira depende de α)."""
        from scipy.linalg import lu_factor

        key = round(alpha, 6)
        cache = getattr(self, "_lu_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        m = self.model
        Dw = self._wake_matrix(alpha)
        A = self.Dmat.copy()
        np.add.at(A, (slice(None), m.te_upper), Dw)
        np.subtract.at(A.T, m.te_lower, Dw.T)
        act = ~m.hidden
        lu = lu_factor(A[np.ix_(act, act)])
        self._lu_cache = (key, lu)
        return lu

    def solve(self, alpha: float, beta: float = 0.0, dalpha: Optional[np.ndarray] = None) -> PanelSolution:
        """Solução invíscida. ``dalpha`` [rad] por painel gira o escoamento
        incidente local (transpiração), usado no acoplamento viscoso."""
        from scipy.linalg import lu_solve

        m = self.model
        p = m.panels
        a, b = math.radians(alpha), math.radians(beta)
        vinf = np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])
        if dalpha is None:
            vloc = np.broadcast_to(vinf, (len(p), 3))
        else:
            al = a + np.asarray(dalpha, float)
            vloc = np.column_stack([np.cos(al) * math.cos(b), np.full(len(p), math.sin(b)), np.sin(al) * math.cos(b)])
        sigma = -np.sum(p.normal * vloc, axis=1)
        act = ~m.hidden
        sigma = np.where(act, sigma, 0.0)
        rhs = -self.Smat @ sigma
        mu = np.zeros(len(p))
        mu[act] = lu_solve(self._lu(alpha), rhs[act])
        vt = self._surface_velocity(mu, vloc)
        cp = 1.0 - np.sum(vt * vt, axis=1)
        force = -(cp * p.area)[:, None] * p.normal
        force[m.hidden] = 0.0
        tot = force.sum(axis=0)
        lift_dir = np.array([-math.sin(a), 0.0, math.cos(a)])
        drag_dir = vinf
        cl = float(tot @ lift_dir / m.sref)
        cd = float(tot @ drag_dir / m.sref)
        mom = np.cross(p.center - m.cg, force).sum(axis=0)
        cm = float(mom[1] / (m.sref * m.cref))
        sol = PanelSolution(alpha, cl, cd, cm, cp, mu, float(tot[1] / m.sref))
        sol.force = force
        return sol

    def _surface_velocity(self, mu: np.ndarray, vinf: np.ndarray) -> np.ndarray:
        p = self.model.panels
        vt = np.zeros((len(p), 3))
        for g in self.model.grids:
            nj, nk = g.shape
            idx = np.arange(g.start, g.start + nj * nk).reshape(nj, nk)
            vinf_g = np.asarray(vinf)
            vinf_g = vinf_g[idx] if vinf_g.ndim == 2 else np.broadcast_to(vinf_g, idx.shape + (3,))
            if g.kind == "cap":
                ii = idx.ravel()
                vv = vinf_g.reshape(-1, 3)
                vt[ii] = vv - np.sum(p.normal[ii] * vv, axis=1)[:, None] * p.normal[ii]
                continue
            c = p.center[idx]
            M = mu[idx]
            periodic = g.kind == "body"
            # Derivadas ao longo dos dois índices da malha.
            def diff(arr, axis, wrap):
                if wrap:
                    return 0.5 * (np.roll(arr, -1, axis) - np.roll(arr, 1, axis))
                return np.gradient(arr, axis=axis)
            dck = diff(c, 1, periodic)
            dmk = diff(M, 1, periodic)
            dcj = diff(c, 0, False)
            dmj = diff(M, 0, False)
            # Resolve ∇μ no plano do painel: ∇μ·dc_k = dμ_k, ∇μ·dc_j = dμ_j.
            n = p.normal[idx]
            G11 = np.sum(dck * dck, -1)
            G12 = np.sum(dck * dcj, -1)
            G22 = np.sum(dcj * dcj, -1)
            det = G11 * G22 - G12 ** 2
            det = np.where(np.abs(det) > 1e-30, det, 1e-30)
            ak = (G22 * dmk - G12 * dmj) / det
            aj = (G11 * dmj - G12 * dmk) / det
            grad = ak[..., None] * dck + aj[..., None] * dcj
            vin = vinf_g - np.sum(n * vinf_g, -1)[..., None] * n
            vt[idx] = vin + grad
        return vt


# --------------------------------------------------------------------------- #
@dataclass
class PanelStudy:
    alphas: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    vlm_cl: np.ndarray
    vlm_cdi: np.ndarray
    vlm_cm: np.ndarray
    n_panels: int
    model: Optional[PanelModel] = None
    ref: Optional[PanelSolution] = None
    sections: List[Tuple[str, float, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    cl_visc: np.ndarray = field(default_factory=lambda: np.empty(0))
    cd_profile: np.ndarray = field(default_factory=lambda: np.empty(0))
    stalled: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def viscous(self) -> bool:
        return self.cl_visc.size == self.alphas.size and self.cl_visc.size > 0

    def summary(self) -> Dict[str, object]:
        def slope(a, v):
            ok = np.isfinite(v)
            return float(np.polyfit(a[ok], v[ok], 1)[0]) if ok.sum() >= 2 else float("nan")

        out: Dict[str, object] = {"Painéis": self.n_panels, "Tempo [s]": round(self.seconds, 1),
                                  "CLα painéis / VLM [/°]": f"{slope(self.alphas, self.cl):.4f} / "
                                                            f"{slope(self.alphas, self.vlm_cl):.4f}",
                                  "Cmα painéis / VLM [/°]": f"{slope(self.alphas, self.cm):.4f} / "
                                                            f"{slope(self.alphas, self.vlm_cm):.4f}"}
        for i, (a, cl, cd, cm) in enumerate(zip(self.alphas, self.cl, self.cd, self.cm)):
            text = f"CL {cl:.4f} · CD (pressão) {cd:.5f} · Cm {cm:+.4f}"
            if self.viscous:
                text += (f" · viscoso: CL {self.cl_visc[i]:.4f}, CD perfil {self.cd_profile[i]:.5f}"
                         + (f", {int(self.stalled[i])} faixas estoladas" if self.stalled[i] else ""))
            out[f"α = {a:g}°"] = text
        return out

    def rows(self) -> List[Dict[str, object]]:
        rows = [{"α [°]": a, "CL painéis": round(c, 5), "CL VLM": round(v, 5), "CD pressão": round(d, 6),
                 "CDi VLM": round(vd, 6), "Cm painéis": round(m, 5), "Cm VLM": round(vm, 5)}
                for a, c, v, d, vd, m, vm in zip(self.alphas, self.cl, self.vlm_cl, self.cd, self.vlm_cdi, self.cm,
                                                self.vlm_cm)]
        if self.viscous:
            for r, cv, cp, ns in zip(rows, self.cl_visc, self.cd_profile, self.stalled):
                r.update({"CL viscoso": round(float(cv), 5), "CD perfil": round(float(cp), 6),
                          "CD total (pressão + perfil)": round(r["CD pressão"] + float(cp), 6),
                          "faixas estoladas": int(ns)})
        return rows


def section_cp(model: PanelModel, sol: PanelSolution, grid_index: int, fraction: float):
    """``(x/c, Cp, extradorso?)`` da faixa mais próxima de ``fraction`` (0 = ponta
    esquerda, 0,5 = raiz em superfícies simétricas, 1 = ponta direita)."""
    g = model.grids[grid_index]
    nj, nk = g.shape
    j = int(round(fraction * (nj - 1)))
    idx = np.arange(g.start + j * nk, g.start + (j + 1) * nk)
    c = model.panels.center[idx]
    x = c[:, 0]
    xc = (x - x.min()) / max(x.max() - x.min(), 1e-9)
    upper = np.arange(nk) < nk // 2
    return xc, sol.cp[idx], upper, float(np.mean(c[:, 1]))


def zero_lift_angles(aircraft, folder=None) -> Dict[str, float]:
    """α_L0 de cada perfil pela teoria de perfil fino sobre as mesmas
    coordenadas usadas nos painéis (a comparação com o VLM fica justa: os dois
    veem a mesma curvatura)."""
    from aircraft.export3d import airfoil_resolver
    from xfoil.geometry import Airfoil

    resolve = airfoil_resolver(folder)
    out: Dict[str, float] = {}
    for name in aircraft.airfoil_names():
        try:
            c = np.asarray(resolve(name), float)
            out[name] = float(Airfoil.from_arrays(name, c[:, 0], c[:, 1]).zero_lift_angle())
        except Exception:  # noqa: BLE001
            out[name] = 0.0
    return out


def run_panel_study(aircraft, alphas: Sequence[float], folder=None, n_chord: int = 12, span_factor: float = 1.0,
                    fuselage: bool = False, config=None, bank=None, speed: float = 0.0,
                    nu: float = 1.5e-5) -> PanelStudy:
    import time

    from aircraft.studies3d import _solver

    t0 = time.time()
    model = build_model(aircraft, folder, n_chord, span_factor, fuselage)
    solver = PanelSolver(model)
    zl = zero_lift_angles(aircraft, folder)
    vlm = _solver(aircraft, config, zl)
    smap = None
    if bank is not None and speed > 0:
        # α_L0 das faixas pela polar (é o que a polar usa); geometria onde faltar.
        zl_v = dict(zl)
        for name in zl:
            if name in bank:
                try:
                    zl_v[name] = float(bank.data[name].zero_lift_at(speed * aircraft.reference_chord / nu))
                except Exception:  # noqa: BLE001
                    pass
        smap = strip_map(model, aircraft, zl_v)
    visc = {"cl": [], "cdp": [], "st": []}
    al = np.array(sorted(alphas), float)
    out = {k: [] for k in ("cl", "cd", "cm", "vcl", "vcd", "vcm")}
    ref = None
    a_ref = float(al[np.argmin(np.abs(al - 4.0))])
    for a in al:
        s = solver.solve(a)
        v = vlm.solve(a)
        out["cl"].append(s.cl)
        out["cd"].append(s.cd)
        out["cm"].append(s.cm)
        out["vcl"].append(v.cl)
        out["vcd"].append(v.cdi)
        out["vcm"].append(v.cm)
        if smap is not None:
            sv = solve_viscous(solver, smap, float(a), bank, speed, nu)
            visc["cl"].append(sv.cl)
            visc["cdp"].append(sv.cd_profile)
            visc["st"].append(sv.stalled)
        if a == a_ref:
            ref = s
    res = PanelStudy(al, np.array(out["cl"]), np.array(out["cd"]), np.array(out["cm"]), np.array(out["vcl"]),
                     np.array(out["vcd"]), np.array(out["vcm"]), model.n, model, ref, seconds=time.time() - t0)
    if smap is not None:
        res.cl_visc, res.cd_profile, res.stalled = (np.array(visc["cl"]), np.array(visc["cdp"]),
                                                    np.array(visc["st"]))
    wing_grid = next(i for i, g in enumerate(model.grids) if g.kind == "wing")
    if ref is not None:
        for frac, name in ((0.5, "raiz"), (0.75, "meia semienvergadura"), (0.95, "perto da ponta")):
            xc, cp, up, y = section_cp(model, ref, wing_grid, frac)
            res.sections.append((name, y, xc, cp, up))
    if fuselage and aircraft.fuselage is not None:
        res.warnings.append("Fuselagem no método de painéis: junção asa–corpo costurada (raiz na parede, "
                            "vértices do furo levados ao laço da raiz); atrás do corpo a esteira leva a circulação "
                            "da raiz. O Cp a menos de um painel da junção ainda é aproximado.")
    d = np.abs(res.cl - res.vlm_cl)
    if np.nanmax(d) > 0.15 * max(np.nanmax(np.abs(res.vlm_cl)), 0.1):
        res.warnings.append("CL dos painéis difere do VLM em mais de 15 %: confira o refino (corda/envergadura) "
                            "e se os perfis foram achados na pasta (sem o .dat, usa NACA 0012).")
    return res


def figures(res: PanelStudy, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ("#0072B2", "#D55E00", "#009E73")
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(res.alphas, res.cl, "o-", color=cols[1], label="painéis 3D (espessura)")
    a1.plot(res.alphas, res.vlm_cl, "s--", color=cols[0], label="VLM")
    if res.viscous:
        a1.plot(res.alphas, res.cl_visc, "^-", color=cols[2], label="painéis + polares 2D")
        a2.plot(res.alphas, res.cd + res.cd_profile, "^-", color=cols[2], label="pressão + perfil (polares)")
    a2.plot(res.alphas, res.cd, "o-", color=cols[1], label="CD de pressão (painéis)")
    a2.plot(res.alphas, res.vlm_cdi, "s--", color=cols[0], label="CDi (VLM)")
    a3.plot(res.alphas, res.cm, "o-", color=cols[1])
    a3.plot(res.alphas, res.vlm_cm, "s--", color=cols[0])
    for ax, yl in zip((a1, a2, a3), ("CL", "CD", "Cm (CG)")):
        ax.set_xlabel("α [°]")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    fig.suptitle("Método de painéis 3D × VLM" + (" (com acoplamento viscoso)" if res.viscous else " (invíscidos)"),
                 fontsize=11)
    p1 = out / "paineis3d_polar.png"
    fig.savefig(p1)
    paths = [p1]
    if res.sections:
        fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
        axes = fig.subplots(1, len(res.sections))
        for ax, (name, y, xc, cp, up) in zip(np.atleast_1d(axes), res.sections):
            ax.plot(xc[up], cp[up], "-", color=cols[0], label="extradorso")
            ax.plot(xc[~up], cp[~up], "-", color=cols[1], label="intradorso")
            ax.invert_yaxis()
            ax.set_xlabel("x/c")
            ax.set_ylabel("Cp")
            ax.set_title(f"Asa, {name} (y = {y:.3f} m), α = {res.ref.alpha:g}°", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        p2 = out / "paineis3d_cp.png"
        fig.savefig(p2)
        paths.append(p2)
    return paths

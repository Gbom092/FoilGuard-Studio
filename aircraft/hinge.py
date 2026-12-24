r"""Momento de charneira dos comandos e torque de servo.

A força de cada painel do VLM (Kutta–Joukowski no vórtice ligado, a 1/4 do
painel) atrás da dobradiça faz momento em torno da linha de articulação:

.. math::
   H = 2q \sum_k \sigma_k\,[(\mathbf r_k - \mathbf h_k)\times\mathbf F_k]\cdot\mathbf e_k,
   \qquad C_h = \frac{H}{q\,S_c\,\bar c_c}

com :math:`\mathbf F_k` a força do painel por pressão dinâmica (a mesma que
integra o CL), :math:`\mathbf h_k` o ponto da dobradiça na estação do painel,
:math:`\mathbf e_k` o eixo da dobradiça e :math:`\sigma_k` o sinal do comando
no painel. Positivo = tende a defletir a superfície com o bordo de fuga para
baixo (horizontal) ou para a direita (vertical); o δ das tabelas é o da
própria superfície, oposto ao do comando no lado espelhado do aileron.

O VLM é potencial: a camada limite reduz o :math:`C_h` real (perfis finos a
baixo Reynolds medem 60–90 % do valor teórico). O ``viscous_factor`` permite
corrigir; 1 é conservador para dimensionar servo. Com a esteira da hélice
ligada, o profundor soprado sente a pressão dinâmica maior automaticamente.

O torque do servo é :math:`T = |H|_{max}\cdot r\cdot FS`, com :math:`r` =
braço do servo / braço do horn (articulação de 4 barras com braços paralelos)
e :math:`FS` o fator de segurança.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

#: Painéis na corda usados no cálculo de charneira (no mínimo).
MIN_CHORD_PANELS = 12
#: 1 N·m em kgf·cm (unidade das folhas de dados de servo).
NM_TO_KGFCM = 100.0 / 9.80665


@dataclass
class HingeSide:
    """Um lado (semienvergadura) de um comando."""

    side: str
    area: float           # S_c [m²]
    chord: float          # corda média da parte móvel [m]
    ch0: float = float("nan")
    ch_alpha: float = float("nan")   # por grau
    ch_delta: float = float("nan")   # por grau
    h_max: float = float("nan")      # |H| máximo na faixa varrida [N·m]
    worst_alpha: float = float("nan")
    worst_delta: float = float("nan")
    table: List[dict] = field(default_factory=list)


@dataclass
class HingeControl:
    name: str
    surface: str
    max_deflection: float
    sides: List[HingeSide] = field(default_factory=list)
    servo_torque_nm: float = float("nan")

    @property
    def servo_torque_kgfcm(self) -> float:
        return self.servo_torque_nm * NM_TO_KGFCM

    def to_row(self) -> dict:
        s = max(self.sides, key=lambda x: x.h_max if math.isfinite(x.h_max) else -1) if self.sides else None
        return {
            "comando": self.name, "superfície": self.surface, "δ máx [°]": self.max_deflection,
            "lado crítico": s.side if s else "", "S móvel [cm²]": 1e4 * s.area if s else float("nan"),
            "corda móvel [mm]": 1e3 * s.chord if s else float("nan"),
            "Ch0": s.ch0 if s else float("nan"), "Chα [/°]": s.ch_alpha if s else float("nan"),
            "Chδ [/°]": s.ch_delta if s else float("nan"),
            "|H| máx [N·cm]": 100 * s.h_max if s else float("nan"),
            "em α [°]": s.worst_alpha if s else float("nan"), "em δ [°]": s.worst_delta if s else float("nan"),
            "torque do servo [kgf·cm]": self.servo_torque_kgfcm,
        }


@dataclass
class HingeResult:
    speed: float
    density: float
    viscous_factor: float
    safety_factor: float
    linkage_ratio: float
    controls: List[HingeControl] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"velocidade de dimensionamento [m/s]": self.speed,
                                  "pressão dinâmica [Pa]": 0.5 * self.density * self.speed ** 2}
        for c in self.controls:
            out[f"{c.name}: torque do servo [kgf·cm]"] = c.servo_torque_kgfcm
        return out


def _side_label(side: float, vertical: bool) -> str:
    if vertical:
        return "único"
    return "direito" if side > 0 else "esquerdo"


def analyze_hinge(aircraft, settings, cfg, speed: float, density: float = 1.225,
                  propellers: Optional[Sequence] = None, alphas: Optional[Sequence[float]] = None
                  ) -> HingeResult:
    """Ch e momento de charneira de cada comando, varrendo α e δ.

    Args:
        aircraft: Geometria com comandos.
        settings: :class:`~core.config.Analysis3DConfig` (malha e VLM).
        cfg: :class:`~core.config.HingeConfig`.
        speed: Velocidade de dimensionamento [m/s].
        density: ρ [kg/m³].
        propellers: Esteira de hélice (opcional).
    """
    from aircraft.analysis import AircraftAnalyzer
    from aircraft.geometry import SURFACE_VTAIL

    import copy

    # Malha mais fina na corda: o momento depende de onde a carga cai em
    # relação à dobradiça, e com poucos painéis um deles atravessa a linha.
    plane = copy.deepcopy(aircraft)
    for surf in plane.surfaces:
        if surf.controls:
            surf.n_chord = max(int(surf.n_chord), MIN_CHORD_PANELS)
    aircraft = plane
    analyzer = AircraftAnalyzer(aircraft, None, settings, propellers=propellers or [])
    mesh, solver = analyzer.mesh, analyzer.solver
    q = 0.5 * density * speed ** 2
    res = HingeResult(speed=float(speed), density=float(density), viscous_factor=float(cfg.viscous_factor),
                      safety_factor=float(cfg.safety_factor), linkage_ratio=float(cfg.linkage_ratio))
    if not mesh.control_names:
        res.warnings.append("A aeronave não tem comandos definidos.")
        return res
    if alphas is None:
        n = int(round((cfg.alpha_max_deg - cfg.alpha_min_deg) / 2.0)) + 1
        alphas = list(np.linspace(cfg.alpha_min_deg, cfg.alpha_max_deg, max(n, 2)))
    mid = 0.5 * (mesh.vortex_a + mesh.vortex_b)
    # Elevon: o servo move arfagem e rolamento juntos. O par vira um comando só,
    # com a soma dos cursos, que é o batente dele.
    pairs, skip = {}, set()
    for surf in aircraft.surfaces:
        for a in surf.controls:
            for b in surf.controls:
                if not a.antisymmetric and b.antisymmetric and a.name not in pairs and max(
                        abs(a.y_start - b.y_start), abs(a.y_end - b.y_end), abs(a.hinge_chord - b.hinge_chord)) < 1e-6:
                    pairs[a.name] = b
                    skip.add(b.name)
    for ci, name in enumerate(mesh.control_names):
        if name in skip:
            continue
        mask = mesh.control_masks[ci]
        if not np.any(mask):
            continue
        sign = np.sign(mesh.control_signs[ci])
        axis = mesh.control_hinges[ci]
        hpts = mesh.control_hinge_points[ci]
        areas = mesh.control_strip_area[ci]
        surf_idx = int(np.bincount(mesh.surface_index[mask]).argmax())
        surface = aircraft.surfaces[surf_idx]
        vertical = surface.kind == SURFACE_VTAIL
        limit = float(mesh.control_limits.get(name, 20.0))
        up = float(mesh.control_limits_up.get(name, limit))
        label = name
        if name in pairs:
            limit += float(pairs[name].max_deflection)
            up += float(pairs[name].max_deflection)
            label = f"{name} + {pairs[name].name}"
        deltas = [-up, -0.5 * up, 0.0, 0.5 * limit, limit]
        ctrl = HingeControl(name=label, surface=surface.name, max_deflection=max(limit, up))
        strip_side = mesh.strip_side[mesh.strip]
        sides = sorted({float(strip_side[k]) for k in np.where(mask)[0]}, reverse=True)
        side_data = {}
        for sd in sides:
            sel = mask & (strip_side == sd)
            strips = sorted({int(mesh.strip[k]) for k in np.where(sel)[0]})
            s_c = sum(areas.get(i, 0.0) for i in strips)
            span = sum(float(mesh.strip_width[i]) for i in strips)
            side_data[sd] = (sel, HingeSide(_side_label(sd, vertical), s_c, s_c / span if span > 0 else 0.0))
        # Painel que atravessa a dobradiça: só a parte de trás dele conta, com
        # a força proporcional a ela e aplicada no meio dessa parte.
        chord_dir = mesh.control - mid
        seg = np.linalg.norm(chord_dir, axis=1)
        d_unit = chord_dir / np.maximum(seg, 1e-12)[:, None]
        length = 2.0 * seg
        te = mid + 0.75 * length[:, None] * d_unit
        behind = np.einsum("ij,ij->i", te - hpts, d_unit)
        frac = np.clip(behind / np.maximum(length, 1e-12), 0.0, 1.0)
        point = np.where((frac < 1.0)[:, None], hpts + 0.5 * behind[:, None] * d_unit, mid)
        x_vortex = np.einsum("ij,ij->i", mid - hpts, d_unit)
        frac = np.where(x_vortex >= 0, 1.0, frac)
        point = np.where((x_vortex >= 0)[:, None], mid, point)
        rows = {sd: [] for sd in sides}
        side_sign = {sd: (1.0 if float(np.mean(sign[side_data[sd][0]])) >= 0 else -1.0) for sd in sides}
        for a in alphas:
            for d in deltas:
                sol = solver.solve(float(a), deflections={name: d} if d else None)
                force = sol.panel_force * frac[:, None]
                arm = point - hpts
                # Ch na convenção da própria superfície (bordo de fuga para
                # baixo/direita positivo); o δ da tabela é o local, que no lado
                # espelhado de um comando antissimétrico é o oposto do comando.
                moment = np.einsum("ij,ij->i", np.cross(arm, force), axis)
                for sd, (sel, side) in side_data.items():
                    if side.area <= 0 or side.chord <= 0:
                        continue
                    ch = 2.0 * float(np.sum(moment[sel])) / (side.area * side.chord) * cfg.viscous_factor
                    h = ch * q * side.area * side.chord
                    rows[sd].append({"alpha": float(a), "delta": float(d) * side_sign[sd], "Ch": ch,
                                     "H [N·m]": h})
        torque = 0.0
        for sd, (sel, side) in side_data.items():
            tab = rows[sd]
            if not tab:
                continue
            side.table = tab
            A = np.array([[1.0, r["alpha"], r["delta"]] for r in tab])
            b = np.array([r["Ch"] for r in tab])
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            side.ch0, side.ch_alpha, side.ch_delta = (float(x) for x in coef)
            worst = max(tab, key=lambda r: abs(r["H [N·m]"]))
            side.h_max = abs(worst["H [N·m]"])
            side.worst_alpha, side.worst_delta = worst["alpha"], worst["delta"]
            torque = max(torque, side.h_max)
            ctrl.sides.append(side)
        ctrl.servo_torque_nm = torque * cfg.linkage_ratio * cfg.safety_factor
        if ctrl.sides and any(s.ch_delta > 0 for s in ctrl.sides):
            res.warnings.append(f"'{name}': Chδ positivo (comando superbalanceado ou dobradiça muito atrás); "
                                "confira a geometria.")
        res.controls.append(ctrl)
    if propellers:
        res.warnings.append("Esteira da hélice incluída: o profundor/leme soprados sentem a pressão "
                            "dinâmica maior.")
    return res


def figures(res: HingeResult, out: Path) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
    if not res.controls:
        return paths
    n = len(res.controls)
    fig = Figure(figsize=(5.0 * n, 4.0), dpi=130, layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    for ax, c in zip(axes, res.controls):
        side = max(c.sides, key=lambda s: s.h_max)
        deltas = sorted({r["delta"] for r in side.table})
        for i, d in enumerate(deltas):
            pts = sorted((r["alpha"], 100 * r["H [N·m]"]) for r in side.table if r["delta"] == d)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colors[i % len(colors)],
                    marker="o", ms=3, label=f"δ = {d:+.0f}°")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"{c.name} (lado {side.side}): servo ≥ {c.servo_torque_kgfcm:.1f} kgf·cm", fontsize=9)
        ax.set_xlabel("α [°]")
        ax.set_ylabel("momento de charneira H [N·cm]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Momento de charneira a {res.speed:.1f} m/s (positivo = bordo de fuga para baixo/direita)",
                 fontsize=10)
    p = out / "charneira.png"
    fig.savefig(p)
    paths.append(p)
    return paths

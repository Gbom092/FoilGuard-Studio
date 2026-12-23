"""Estudos sobre a aeronave 3D: convergência de malha do VLM, aeroelasticidade
estática, robustez (Monte Carlo) e limites do CG.

Todos partem da geometria (``Aircraft``) e, quando faz sentido, da polar da
última análise completa. Cada estudo devolve um resultado com ``summary()``,
``warnings`` e tabelas, e tem a sua função de figuras (PNG, capturados ao vivo
pela interface).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import Aircraft
from aircraft.mesh import build_mesh
from aircraft.vlm import VLMSolver

GRAVITY = 9.80665
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8C8C8C")


def _solver(aircraft: Aircraft, config=None, zero_lift=None) -> VLMSolver:
    from aircraft.analysis import configure_solver

    s = VLMSolver(build_mesh(aircraft, zero_lift), aircraft.reference_area, aircraft.reference_chord,
                  aircraft.reference_span, cg=(aircraft.cg_x, 0.0, aircraft.cg_z))
    if config is not None:
        configure_solver(s, aircraft, config)
    return s


# =========================================================================== #
# 1. Convergência de malha do VLM
# =========================================================================== #
@dataclass
class MeshLevel:
    name: str
    factor: float
    panels: int
    cl: float
    cdi: float
    cm: float
    cl_alpha: float
    neutral_point: float
    seconds: float = 0.0

    def to_row(self) -> Dict[str, object]:
        return {"malha": self.name, "fator": round(self.factor, 3), "painéis": self.panels,
                "CL": round(self.cl, 5), "CDi": round(self.cdi, 6), "Cm": round(self.cm, 5),
                "CLα [/rad]": round(self.cl_alpha, 4), "ponto neutro [m]": round(self.neutral_point, 5),
                "tempo [s]": round(self.seconds, 2)}


QUANTITIES = (("cl", "CL"), ("cdi", "CDi"), ("cm", "Cm"), ("cl_alpha", "CLα"), ("neutral_point", "x_PN"))


@dataclass
class VLMConvergence:
    alpha: float
    levels: List[MeshLevel]
    gci: Dict[str, Dict[str, float]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"α de referência [°]": self.alpha,
                                  "malhas [painéis]": " / ".join(str(l.panels) for l in self.levels)}
        for key, label in QUANTITIES:
            g = self.gci.get(key, {})
            gci = g.get("gci21", float("nan"))
            ext = g.get("phi_ext", float("nan"))
            fine = getattr(self.levels[-1], key)
            text = f"{fine:.5g}"
            if math.isfinite(gci):
                text += f"  (GCI fina {100 * gci:.2f} %, extrapolado {ext:.5g}, p = {g.get('p', float('nan')):.2f})"
            else:
                text += f"  ({g.get('convergence', 'indefinida')})"
            out[label] = text
        return out

    def rows(self) -> List[Dict[str, object]]:
        return [l.to_row() for l in self.levels]

    def gci_rows(self) -> List[Dict[str, object]]:
        rows = []
        for key, label in QUANTITIES:
            g = self.gci.get(key, {})
            rows.append({"grandeza": label, "fina": g.get("phi1"), "média": g.get("phi2"), "grossa": g.get("phi3"),
                         "ordem p": g.get("p"), "extrapolado": g.get("phi_ext"),
                         "GCI fina [%]": 100 * g.get("gci21", float("nan")),
                         "convergência": g.get("convergence", "")})
        return rows


def refined(aircraft: Aircraft, factor: float) -> Aircraft:
    """Cópia com painéis na envergadura e na corda multiplicados por ``factor``."""
    plane = copy.deepcopy(aircraft)
    for s in plane.surfaces:
        s.n_span = max(2, int(round(s.n_span * factor)))
        s.n_chord = max(1, int(round(s.n_chord * factor)))
    return plane


def vlm_convergence(aircraft: Aircraft, alpha: float = 4.0, ratio: float = 2.0, config=None,
                    factors: Optional[Sequence[float]] = None,
                    cancelled: Callable[[], bool] = lambda: False) -> VLMConvergence:
    """Três (ou mais) densidades de painéis; GCI de Roache nas três mais finas.

    O VLM aqui é o linear (sem acoplamento viscoso), que é o que a malha
    discretiza: a parte viscosa vem das polares 2D e não depende do refino.
    """
    import time

    from flow.cfd_gci import apparent_order

    factors = sorted(factors or (1.0 / ratio, 1.0, ratio))
    levels: List[MeshLevel] = []
    names = {0: "grossa", len(factors) - 1: "fina"}
    for i, f in enumerate(factors):
        if cancelled():
            break
        plane = refined(aircraft, f)
        t0 = time.time()
        solver = _solver(plane, config)
        a = solver.solve(alpha)
        p = solver.solve(alpha + 1.0)
        m = solver.solve(alpha - 1.0)
        cla = (p.cl - m.cl) / math.radians(2.0)
        cma = (p.cm - m.cm) / math.radians(2.0)
        x_np = plane.cg_x - cma / cla * plane.reference_chord if abs(cla) > 1e-9 else float("nan")
        levels.append(MeshLevel(names.get(i, "média" if len(factors) == 3 else f"nível {i + 1}"), f,
                                solver.mesh.n_panels, a.cl, a.cdi, a.cm, cla, x_np, time.time() - t0))
    res = VLMConvergence(alpha, levels)
    if len(levels) >= 3:
        trio = levels[-3:][::-1]                         # fina → grossa
        h = [1.0 / math.sqrt(max(l.panels, 1)) for l in trio]
        for key, _label in QUANTITIES:
            res.gci[key] = apparent_order([getattr(l, key) for l in trio], h)
        for key, label in QUANTITIES:
            g = res.gci[key]
            if g.get("convergence") == "divergente":
                res.warnings.append(f"{label}: diferenças crescendo com o refino (malha fora da faixa "
                                    "assintótica); aumente os painéis.")
            elif g.get("convergence") == "oscilatória":
                res.warnings.append(f"{label}: convergência oscilatória entre as malhas; o GCI é só indicativo "
                                    "(com a esteira alinhada ou a fuselagem, a esteira passa perto da empenagem e "
                                    "o resultado fica sensível ao refino).")
            elif math.isfinite(g.get("gci21", float("nan"))) and g["gci21"] > 0.02:
                res.warnings.append(f"{label}: GCI da malha fina {100 * g['gci21']:.1f} % (> 2 %); a malha "
                                    "atual ainda influi no resultado.")
    else:
        res.warnings.append("Menos de três malhas resolvidas: sem GCI.")
    return res


def convergence_figures(res: VLMConvergence, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    axes = fig.subplots(1, 4)
    n = np.array([l.panels for l in res.levels], float)
    for ax, (key, label), col in zip(axes, (QUANTITIES[0], QUANTITIES[1], QUANTITIES[2], QUANTITIES[4]), COLORS):
        y = np.array([getattr(l, key) for l in res.levels])
        ax.plot(n, y, "o-", color=col, label="VLM")
        ext = res.gci.get(key, {}).get("phi_ext", float("nan"))
        if math.isfinite(ext):
            ax.axhline(ext, color="#777777", ls="--", lw=1, label="extrapolado (Richardson)")
        ax.set_xscale("log")
        ax.set_xticks(n, [f"{v:.0f}" for v in n])   # as próprias malhas; as marcas do log se sobrepunham
        ax.set_xticks([], minor=True)
        ax.set_xlabel("painéis")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Convergência de malha do VLM (α = {res.alpha:g}°)", fontsize=11)
    p = out / "vlm_convergencia.png"
    fig.savefig(p)
    return [p]


# =========================================================================== #
# 2. Aeroelasticidade estática (flexão + torção da asa)
# =========================================================================== #
@dataclass
class AeroelasticResult:
    y: np.ndarray
    chord: np.ndarray
    cl_rigid: np.ndarray
    cl_flex: np.ndarray
    lift_rigid: np.ndarray            # N/m
    lift_flex: np.ndarray
    twist_deg: np.ndarray             # torção elástica efetiva (torção − flexão·tanΛ)
    torsion_deg: np.ndarray
    deflection: np.ndarray            # m
    alpha_rigid: float
    alpha_flex: float
    speed: float
    load_factor: float
    iterations: int
    converged: bool
    q_divergence: float = float("nan")
    v_divergence: float = float("nan")
    ei_root: float = float("nan")
    gj_root: float = float("nan")
    stiffness_source: str = ""
    warnings: List[str] = field(default_factory=list)
    flutter: Optional[object] = None

    def summary(self) -> Dict[str, object]:
        out = self._static_summary()
        if self.flutter is not None:
            out.update(self.flutter.summary())
        return out

    def _static_summary(self) -> Dict[str, object]:
        out = {
            "Condição": f"V = {self.speed:.1f} m/s, n = {self.load_factor:.2f}",
            "EI / GJ na raiz [N·m²]": f"{self.ei_root:.4g} / {self.gj_root:.4g} ({self.stiffness_source})",
            "α rígido → flexível [°]": f"{self.alpha_rigid:.3f} → {self.alpha_flex:.3f}",
            "Flecha da ponta [mm]": 1000 * float(self.deflection[-1]) if self.deflection.size else float("nan"),
            "Torção elástica da ponta [°]": float(self.twist_deg[-1]) if self.twist_deg.size else float("nan"),
            "Centro de pressão na envergadura rígido → flexível [% b/2]":
                f"{100 * _centroid(self.y, self.lift_rigid):.1f} → {100 * _centroid(self.y, self.lift_flex):.1f}",
            "Iterações": f"{self.iterations} ({'convergiu' if self.converged else 'não convergiu'})",
        }
        if math.isfinite(self.v_divergence):
            out["Velocidade de divergência torcional [m/s]"] = self.v_divergence
        else:
            out["Divergência torcional"] = "não ocorre (eixo elástico à frente do centro aerodinâmico)"
        return out

    def rows(self) -> List[Dict[str, object]]:
        return [{"y [m]": round(float(a), 4), "corda [m]": round(float(c), 4), "cl rígido": round(float(r), 4),
                 "cl flexível": round(float(f), 4), "torção [°]": round(float(t), 4), "flecha [mm]": round(1000 * float(w), 2)}
                for a, c, r, f, t, w in zip(self.y, self.chord, self.cl_rigid, self.cl_flex, self.twist_deg,
                                            self.deflection)]


def _centroid(y, load) -> float:
    s = float(np.sum(load))
    return float(np.sum(y * load) / s / max(np.max(y), 1e-9)) if s else float("nan")


def _cumulative(values: np.ndarray, y: np.ndarray) -> np.ndarray:
    """∫_0^y values dy (trapézios, com ``values`` nas estações ``y``)."""
    yy = np.concatenate([[0.0], y])
    vv = np.concatenate([[values[0]], values])
    return np.concatenate([[0.0], np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(yy))])[1:]


def aeroelastic_loop(aircraft: Aircraft, speed: float, density: float, mass_kg: float,
                     ei_root: float, gj_root: float, load_factor: float = 1.0,
                     elastic_axis: float = 0.30, section_cm: float = -0.05, stiffness_exponent: float = 3.0,
                     wing_mass_kg: float = 0.0, relax: float = 0.7, tol_deg: float = 1e-3, max_iter: int = 40,
                     config=None, stiffness_source: str = "informado") -> AeroelasticResult:
    """Laço VLM ↔ viga: cargas → flexão e torção → nova torção → VLM, até parar.

    A asa é uma viga engastada na raiz. A torção elástica vem do momento das
    cargas em torno do eixo elástico (sustentação a 1/4 da corda e o cm da
    seção); a flexão de uma asa com enflechamento do eixo elástico também gira
    as seções (Δα = −θ·tanΛ). O CL total fica fixo em ``n·W`` (o ângulo de
    ataque é reajustado a cada passo), que é como a asa voa de fato.
    A divergência torcional sai do autovalor de ``q · C · E · J``: C é a
    flexibilidade torcional, E o braço do cl até o eixo elástico e J a
    Jacobiana ∂cl/∂θ do VLM.
    """
    solver = _solver(aircraft, config)
    mesh = solver.mesh
    wing = aircraft.wing
    w_idx = aircraft.surfaces.index(wing)
    strips = np.where(np.asarray(mesh.strip_surface) == w_idx)[0]
    right = strips[mesh.strip_y[strips] > 0]
    if right.size < 2:
        right = strips
    order = right[np.argsort(np.abs(mesh.strip_y[right]))]
    y = np.abs(mesh.strip_y[order])
    c = mesh.strip_chord[order]
    width = mesh.strip_width[order]
    # Enflechamento do eixo elástico (pelo recuo das seções).
    sy = np.array([s.y for s in wing.sections])
    sx = np.array([s.offset + elastic_axis * s.chord for s in wing.sections])
    tan_sweep = np.interp(y, 0.5 * (sy[1:] + sy[:-1]), np.diff(sx) / np.maximum(np.diff(sy), 1e-9)) \
        if sy.size >= 2 else np.zeros_like(y)
    c_root = float(wing.sections[0].chord)
    scale = np.clip(c / max(c_root, 1e-9), 0.05, 10.0) ** stiffness_exponent
    ei = ei_root * scale
    gj = gj_root * scale
    q = 0.5 * density * speed ** 2
    s_ref = aircraft.reference_area
    cl_target = load_factor * mass_kg * GRAVITY / (q * s_ref)
    # Faixa do lado esquerdo correspondente (torção simétrica).
    left = strips[mesh.strip_y[strips] < 0]
    mirror = {}
    for i in order:
        if left.size:
            j = left[np.argmin(np.abs(mesh.strip_y[left] + mesh.strip_y[i]))]
            mirror[i] = j
    m_strip = wing_mass_kg * 0.5 * c * width / max(float(np.sum(c * width)), 1e-12)

    def twist_vector(theta: np.ndarray) -> np.ndarray:
        full = np.zeros(mesh.n_strips)
        full[order] = theta
        for i, j in mirror.items():
            full[j] = full[i]
        return full

    def trimmed(theta_rad: np.ndarray, alpha0: float):
        tw = twist_vector(theta_rad)
        alpha = alpha0
        for _ in range(4):
            sol = solver.solve(alpha, strip_twist=tw)
            hi = solver.solve(alpha + 1.0, strip_twist=tw)
            slope = hi.cl - sol.cl
            if abs(slope) < 1e-9:
                break
            step = (cl_target - sol.cl) / slope
            alpha += step
            if abs(step) < 1e-5:
                break
        sol = solver.solve(alpha, strip_twist=tw)
        return alpha, sol

    def structure(sol) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lift = q * sol.strip_lift[order]                          # N por faixa
        lift = lift - load_factor * m_strip * GRAVITY
        torque = lift * (elastic_axis - 0.25) * c + q * c ** 2 * width * section_cm
        # Esforços nas estações (somando de fora para dentro).
        moment = np.array([np.sum(lift[k:] * (y[k:] - y[k])) for k in range(y.size)])
        tors = np.array([np.sum(torque[k:]) for k in range(y.size)])
        slope_b = _cumulative(moment / ei, y)
        w = _cumulative(slope_b, y)
        phi = _cumulative(tors / gj, y)
        return phi, slope_b, w

    alpha_r, sol_r = trimmed(np.zeros(y.size), 4.0)
    theta = np.zeros(y.size)
    alpha = alpha_r
    sol = sol_r
    converged = False
    it = 0
    phi = slope_b = w = np.zeros(y.size)
    for it in range(1, max_iter + 1):
        phi, slope_b, w = structure(sol)
        new = phi - slope_b * tan_sweep
        if not np.all(np.isfinite(new)) or np.max(np.abs(new)) > math.radians(45):
            break
        change = float(np.max(np.abs(new - theta)))
        theta = theta + relax * (new - theta)
        alpha, sol = trimmed(theta, alpha)
        if math.degrees(change) < tol_deg:
            converged = True
            break
    res = AeroelasticResult(
        y=y, chord=c, cl_rigid=sol_r.strip_cl[order], cl_flex=sol.strip_cl[order],
        lift_rigid=q * sol_r.strip_lift[order] / width, lift_flex=q * sol.strip_lift[order] / width,
        twist_deg=np.degrees(theta), torsion_deg=np.degrees(phi), deflection=w,
        alpha_rigid=alpha_r, alpha_flex=alpha, speed=speed, load_factor=load_factor, iterations=it,
        converged=converged, ei_root=ei_root, gj_root=gj_root, stiffness_source=stiffness_source)
    # Divergência torcional.
    try:
        jac = solver.twist_jacobian(alpha, strip_twist=twist_vector(theta))
        jr = jac[np.ix_(order, order)].copy()
        for k, i in enumerate(order):
            if i in mirror:
                jr[:, k] += jac[order, mirror[i]]
        comp = np.array([[_cumulative(1.0 / gj, y)[min(a, b)] for b in range(y.size)] for a in range(y.size)])
        arm = c * width * (elastic_axis - 0.25) * c
        lam = np.linalg.eigvals(comp @ np.diag(arm) @ jr)
        lam_pos = [v.real for v in lam if v.real > 1e-12 and abs(v.imag) < 1e-6 * max(abs(v.real), 1e-12)]
        if lam_pos:
            res.q_divergence = 1.0 / max(lam_pos)
            res.v_divergence = math.sqrt(2.0 * res.q_divergence / density)
    except Exception as exc:  # noqa: BLE001
        res.warnings.append(f"Divergência não calculada: {exc}")
    if alpha_r > 14.0:
        res.warnings.append(f"O CL pedido ({cl_target:.2f}) exige α = {alpha_r:.1f}° no VLM linear: acima do que a "
                            "asa sustenta. Aumente a velocidade ou reduza n/massa; as cargas ficam irreais.")
    if not converged:
        res.warnings.append("O laço aeroelástico não convergiu: a asa está perto (ou além) da divergência "
                            "torcional nesta velocidade, ou a rigidez informada é baixa demais.")
    if math.isfinite(res.v_divergence) and res.v_divergence < 1.3 * speed:
        res.warnings.append(f"Divergência torcional a {res.v_divergence:.1f} m/s: menos de 30 % acima da "
                            "velocidade analisada. Recue o eixo elástico para perto de 1/4 da corda ou "
                            "aumente a rigidez torcional (caixão de torção).")
    span = 2 * float(y[-1]) if y.size else 1.0
    if w.size and w[-1] > 0.1 * span / 2:
        res.warnings.append(f"Flecha da ponta de {1000 * w[-1]:.0f} mm (> 10 % da semienvergadura): a teoria "
                            "linear de viga já começa a perder validade.")
    return res


def aeroelastic_figures(res: AeroelasticResult, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(res.y, res.lift_rigid, color=COLORS[0], label="rígida")
    a1.plot(res.y, res.lift_flex, color=COLORS[1], label="flexível")
    a1.set_xlabel("y [m]")
    a1.set_ylabel("sustentação [N/m]")
    a1.set_title("Carga na envergadura (mesmo CL total)", fontsize=10)
    a2.plot(res.y, res.twist_deg, color=COLORS[2], label="efetiva (torção − flexão·tanΛ)")
    a2.plot(res.y, res.torsion_deg, color=COLORS[3], ls="--", label="só torção")
    a2.set_xlabel("y [m]")
    a2.set_ylabel("torção elástica [°]")
    a2.set_title("Torção elástica", fontsize=10)
    a3.plot(res.y, 1000 * res.deflection, color=COLORS[4])
    a3.set_xlabel("y [m]")
    a3.set_ylabel("flecha [mm]")
    a3.set_title("Flecha", fontsize=10)
    for ax in (a1, a2, a3):
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    p = out / "aeroelasticidade.png"
    fig.savefig(p)
    return [p]


# =========================================================================== #
# 3. Robustez (Monte Carlo) e limites do CG
# =========================================================================== #
@dataclass
class MonteCarloResult:
    samples: Dict[str, np.ndarray]
    nominal: Dict[str, float]
    sigmas: Dict[str, float]
    min_margin: float
    target_payload: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def stats(self, key: str) -> Tuple[float, float, float, float]:
        v = self.samples[key]
        v = v[np.isfinite(v)]
        if not v.size:
            return (float("nan"),) * 4
        return float(np.mean(v)), float(np.std(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))

    def summary(self) -> Dict[str, object]:
        n = len(next(iter(self.samples.values()))) if self.samples else 0
        out: Dict[str, object] = {"Amostras": n,
                                  "Incertezas (1σ)": ", ".join(f"{k} {v:g}" for k, v in self.sigmas.items())}
        labels = {"margem": ("Margem estática", 100, "%"), "carga": ("Carga útil", 1, "kg"),
                  "v_estol": ("Velocidade de estol", 1, "m/s"), "ld": ("CL/CD máx.", 1, ""),
                  "alpha_trim": ("α de trim (VLM)", 1, "°"), "de_trim": ("Profundor de trim (VLM)", 1, "°"),
                  "cauda_N": ("Carga na empenagem horizontal", 1, "N"), "cdi_trim": ("CDi trimado", 1, ""),
                  "ld_trim": ("CL/CD trimado no cruzeiro", 1, "")}
        for key, (lab, k, unit) in labels.items():
            if key not in self.samples:
                continue
            mu, sd, p5, p95 = self.stats(key)
            out[f"{lab} [{unit}]" if unit else lab] = (f"{k * mu:.3g} ± {k * sd:.2g} (5–95 %: {k * p5:.3g} … "
                                                       f"{k * p95:.3g}; nominal {k * self.nominal.get(key, float('nan')):.3g})")
        sm = self.samples.get("margem")
        if sm is not None:
            out["P(margem < mínima)"] = f"{100 * float(np.mean(sm < self.min_margin)):.1f} %"
        pl = self.samples.get("carga")
        if pl is not None and self.target_payload > 0:
            out[f"P(carga útil < {self.target_payload:g} kg)"] = f"{100 * float(np.nanmean(pl < self.target_payload)):.1f} %"
        return out


def monte_carlo(aircraft: Aircraft, polar, n: int = 200, sigma_cg: float = 0.005, sigma_mass: float = 0.10,
                sigma_cd0: float = 0.003, sigma_cl: float = 0.04, min_margin: float = 0.05, density: float = 1.225,
                payload_fn: Optional[Callable] = None, target_payload: float = 0.0, seed: int = 7,
                cancelled: Callable[[], bool] = lambda: False,
                progress: Optional[Callable[[int, int], None]] = None,
                vlm_trim: Optional[Dict[str, object]] = None, sigma_tail_inc: float = 0.0) -> MonteCarloResult:
    """Sorteia CG [m], massa vazia [kg], CD0 e um fator do CL dos perfis.

    A margem estática sai do ponto neutro da polar; a carga útil, de
    ``payload_fn(polar_perturbada)`` (a mesma corrida de decolagem da análise
    completa), menos a massa vazia sorteada acima da nominal.
    """
    rng = np.random.default_rng(seed)
    d_cg = rng.normal(0.0, sigma_cg, n)
    d_m = rng.normal(0.0, sigma_mass, n)
    d_cd = rng.normal(0.0, sigma_cd0, n)
    d_cl = rng.normal(0.0, sigma_cl, n)
    d_ti = rng.normal(0.0, sigma_tail_inc, n) if sigma_tail_inc > 0 else np.zeros(n)
    trim = _VLMTrim(aircraft, **vlm_trim) if vlm_trim else None
    mac = aircraft.reference_chord
    x_np = float(polar.neutral_point)
    area = aircraft.reference_area
    clmax0 = float(polar.cl_max)
    best = polar.best_efficiency()
    nominal_pay = float(payload_fn(polar)) if payload_fn else float("nan")
    total0 = aircraft.empty_mass_kg + (nominal_pay if math.isfinite(nominal_pay) else 0.0)
    keys = ["margem", "carga", "v_estol", "ld", "clmax", "cg", "massa"]
    if trim is not None:
        keys += ["alpha_trim", "de_trim", "cauda_N", "cdi_trim", "ld_trim"]
    out = {k: np.full(n, np.nan) for k in keys}
    for i in range(n):
        if cancelled():
            out = {k: v[:i] for k, v in out.items()}
            break
        cg = aircraft.cg_x + d_cg[i]
        out["cg"][i] = cg
        out["massa"][i] = aircraft.empty_mass_kg + d_m[i]
        out["margem"][i] = (x_np - cg) / mac if mac > 0 else np.nan
        clmax = clmax0 * (1.0 + d_cl[i])
        out["clmax"][i] = clmax
        out["v_estol"][i] = math.sqrt(2 * (total0 + d_m[i]) * GRAVITY / (density * area * clmax)) if clmax > 0 else np.nan
        if best is not None:
            cl_b = best.cl * (1.0 + d_cl[i])
            out["ld"][i] = cl_b / max(best.cd + d_cd[i], 1e-4)
        if trim is not None:
            tot = total0 + d_m[i]
            r = trim.trim(cg, tot, d_ti[i])
            if r is not None:
                out["alpha_trim"][i], out["de_trim"][i], out["cauda_N"][i], out["cdi_trim"][i], cl_t = r
                out["margem"][i] = r_margin = trim.static_margin(cg)
                _ = r_margin
                out["ld_trim"][i] = cl_t / max(trim.cd0 + d_cd[i] + out["cdi_trim"][i], 1e-4)
        if payload_fn is not None:
            pert = perturbed_polar(polar, d_cl[i], d_cd[i])
            try:
                out["carga"][i] = float(payload_fn(pert)) - d_m[i]
            except Exception:  # noqa: BLE001 - amostra sem decolagem possível
                out["carga"][i] = np.nan
        if progress is not None and (i + 1) % 10 == 0:
            progress(i + 1, n)
    if payload_fn is None:
        out.pop("carga")
    nominal = {"margem": (x_np - aircraft.cg_x) / mac if mac > 0 else float("nan"), "carga": nominal_pay,
               "v_estol": math.sqrt(2 * total0 * GRAVITY / (density * area * clmax0)) if clmax0 > 0 else float("nan"),
               "ld": best.efficiency if best is not None else float("nan")}
    sig = {"CG [m]": sigma_cg, "massa [kg]": sigma_mass, "CD0": sigma_cd0, "CL dos perfis": sigma_cl}
    if trim is not None:
        r0 = trim.trim(aircraft.cg_x, total0, 0.0)
        if r0 is not None:
            nominal.update({"alpha_trim": r0[0], "de_trim": r0[1], "cauda_N": r0[2], "cdi_trim": r0[3],
                            "ld_trim": r0[4] / max(trim.cd0 + r0[3], 1e-4)})
        nominal["margem"] = trim.static_margin(aircraft.cg_x)
        if sigma_tail_inc > 0:
            sig["incidência do profundor [°]"] = sigma_tail_inc
    res = MonteCarloResult(out, nominal, sig, min_margin, target_payload)
    if trim is not None and trim.control is None:
        res.warnings.append("Sem comando de arfagem na geometria: o trim do VLM usou só o ângulo de ataque.")
    sm = out["margem"]
    if sm.size and float(np.mean(sm < min_margin)) > 0.05:
        res.warnings.append(f"{100 * float(np.mean(sm < min_margin)):.0f} % das amostras ficam com margem abaixo da "
                            f"mínima ({100 * min_margin:.0f} %): o CG nominal está perto demais do limite traseiro.")
    return res


class _VLMTrim:
    """Trim pelo VLM em cada amostra (CG e massa sorteados): α e profundor
    que dão CL = W/(qS) e Cm = 0 no CG da amostra, carga na empenagem e CDi
    trimado. A matriz do VLM é a mesma (geometria fixa); o 2×2 linear dá o
    ponto e uma solução completa nele dá o arrasto e as cargas."""

    def __init__(self, aircraft, speed: float, density: float = 1.225, config=None, cd0: float = 0.03):
        self.aircraft = aircraft
        self.solver = _solver(aircraft, config)
        self.q = 0.5 * density * speed ** 2
        self.cd0 = float(cd0)
        mesh = self.solver.mesh
        s0 = self.solver.solve(0.0)
        s1 = self.solver.solve(1.0)
        self.control = None
        best = 0.0
        for name in list(getattr(mesh, "control_names", []) or []):
            sd = self.solver.solve(0.0, deflections={name: 1.0})
            dcm, droll = abs(sd.cm - s0.cm), abs(sd.croll - s0.croll)
            if dcm > best and droll < 0.2 * dcm:
                best, self.control, self._sd = dcm, name, sd
        self._s0, self._s1 = s0, s1
        tail = aircraft.horizontal_tail
        self.tail_idx = aircraft.surfaces.index(tail) if tail is not None else -1
        self.cref = aircraft.reference_chord
        self.cg0 = float(aircraft.cg_x)

    def _cm_at(self, sol, cg_x: float) -> float:
        # Transferência do momento: Cm(x) = Cm(x0) + (x − x0)/c · CN (CN ≈ CL).
        return float(sol.cm + (cg_x - self.cg0) / self.cref * sol.cl)

    def static_margin(self, cg_x: float) -> float:
        dcl = self._s1.cl - self._s0.cl
        dcm = self._cm_at(self._s1, cg_x) - self._cm_at(self._s0, cg_x)
        return float(-dcm / dcl) if dcl else float("nan")

    def trim(self, cg_x: float, mass: float, tail_inc: float = 0.0):
        s0, s1 = self._s0, self._s1
        cl_t = mass * GRAVITY / (self.q * self.aircraft.reference_area)
        a = np.array([[s1.cl - s0.cl, 0.0], [self._cm_at(s1, cg_x) - self._cm_at(s0, cg_x), 0.0]])
        b = np.array([cl_t - s0.cl, -self._cm_at(s0, cg_x)])
        if self.control is not None:
            sd = self._sd
            a[:, 1] = [sd.cl - s0.cl, self._cm_at(sd, cg_x) - self._cm_at(s0, cg_x)]
            # Erro de incidência do profundor = deflexão equivalente fixa.
            b = b - a[:, 1] * tail_inc
            try:
                x = np.linalg.solve(a, b)
            except np.linalg.LinAlgError:
                return None
            alpha, de = float(x[0]), float(x[1])
        else:
            alpha, de = float(b[0] / a[0, 0]) if a[0, 0] else float("nan"), 0.0
        if not (math.isfinite(alpha) and abs(alpha) < 25 and abs(de) < 40):
            return None
        defl = {self.control: de + tail_inc} if self.control is not None else None
        sol = self.solver.solve(alpha, deflections=defl)
        mesh = self.solver.mesh
        tail_n = float("nan")
        if self.tail_idx >= 0:
            sel = np.asarray(mesh.strip_surface) == self.tail_idx
            tail_n = float(np.sum(np.asarray(sol.strip_lift)[sel]) * self.q)
        return alpha, de, tail_n, float(sol.cdi), float(sol.cl)


def perturbed_polar(polar, d_cl: float, d_cd0: float):
    """Cópia rasa da polar com CL × (1 + d_cl) e CD + d_cd0."""
    p = copy.copy(polar)
    pts = []
    for pt in polar.points:
        q = copy.copy(pt)
        q.cl = pt.cl * (1.0 + d_cl)
        q.cd = pt.cd + d_cd0
        q.cd_parasite = pt.cd_parasite + d_cd0
        pts.append(q)
    p.points = pts
    if math.isfinite(getattr(polar, "stall_cl", float("nan"))):
        p.stall_cl = polar.stall_cl * (1.0 + d_cl)
    return p


@dataclass
class CGLimits:
    mac: float
    le_mac: float
    neutral_point: float
    aft_limit: float
    forward_limit: float
    cases: List[Tuple[str, float, float]]          # (nome, massa, cg_x)
    min_margin: float
    forward_source: str = ""
    warnings: List[str] = field(default_factory=list)

    def pct(self, x: float) -> float:
        return 100 * (x - self.le_mac) / self.mac if self.mac > 0 else float("nan")

    def summary(self) -> Dict[str, object]:
        out = {
            "Ponto neutro [m] (% CMA)": f"{self.neutral_point:.4f} ({self.pct(self.neutral_point):.1f} %)",
            f"Limite traseiro (margem {100 * self.min_margin:.0f} %) [m]":
                f"{self.aft_limit:.4f} ({self.pct(self.aft_limit):.1f} %)",
            "Limite dianteiro [m]": (f"{self.forward_limit:.4f} ({self.pct(self.forward_limit):.1f} %, "
                                     f"{self.forward_source})" if math.isfinite(self.forward_limit)
                                    else "não calculado (rode Desempenho em voo › autoridade de controle)"),
        }
        if self.cases:
            xs = [c[2] for c in self.cases]
            out["Passeio do CG [m]"] = f"{min(xs):.4f} … {max(xs):.4f} ({1000 * (max(xs) - min(xs)):.1f} mm)"
            if math.isfinite(self.forward_limit):
                out["Janela disponível [mm]"] = 1000 * (self.aft_limit - self.forward_limit)
        return out


def cg_limits(aircraft: Aircraft, polar, wb=None, control=None, min_margin: float = 0.05) -> CGLimits:
    """Diagrama de limites do CG: dianteiro pela autoridade do profundor
    (rotação/trimagem), traseiro pela margem mínima e o passeio pelo peso e
    balanceamento."""
    from performance.weight_balance import _le_mac

    mac = aircraft.reference_chord
    x_np = float(polar.neutral_point)
    fwd = float("nan")
    source = ""
    if control is not None and math.isfinite(getattr(control, "forward_cg_limit", float("nan"))):
        fwd, source = float(control.forward_cg_limit), "autoridade do profundor na rotação"
    elif wb is not None and math.isfinite(getattr(wb, "forward_limit", float("nan"))):
        fwd, source = float(wb.forward_limit), "peso e balanceamento"
    cases = []
    if wb is not None:
        cases = [(c.name, c.mass_kg, c.cg_x) for c in wb.cases]
    else:
        cases = [("atual", aircraft.empty_mass_kg, aircraft.cg_x)]
    res = CGLimits(mac, _le_mac(aircraft), x_np, x_np - min_margin * mac, fwd, cases, min_margin, source)
    for name, _m, x in cases:
        if x > res.aft_limit:
            res.warnings.append(f"Condição '{name}': CG em {x:.4f} m, atrás do limite traseiro.")
        if math.isfinite(fwd) and x < fwd:
            res.warnings.append(f"Condição '{name}': CG em {x:.4f} m, à frente do limite dianteiro (o profundor "
                                "não roda a aeronave na decolagem).")
    if math.isfinite(fwd) and fwd > res.aft_limit:
        res.warnings.append("Limite dianteiro atrás do traseiro: não há CG que atenda os dois; aumente o "
                            "profundor ou o curso dele.")
    return res


def robustness_figures(mc: Optional[MonteCarloResult], lim: Optional[CGLimits], out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    if mc is not None and mc.samples:
        keys = [k for k in ("margem", "carga", "v_estol", "ld", "de_trim", "cauda_N", "ld_trim")
                if k in mc.samples and np.isfinite(mc.samples[k]).any()]
        cols_n = min(len(keys), 4)
        rows_n = int(math.ceil(len(keys) / cols_n))
        fig = Figure(figsize=(3.2 * cols_n, 3.4 * rows_n), dpi=130, layout="constrained")
        axes = np.atleast_1d(fig.subplots(rows_n, cols_n)).ravel()
        for ax in axes[len(keys):]:
            ax.set_visible(False)
        labels = {"margem": "margem estática [%]", "carga": "carga útil [kg]", "v_estol": "V de estol [m/s]",
                  "ld": "CL/CD máx.", "de_trim": "profundor de trim [°]", "cauda_N": "carga na EH [N]",
                  "ld_trim": "CL/CD trimado"}
        for ax, k, col in zip(axes, keys, COLORS):
            v = mc.samples[k][np.isfinite(mc.samples[k])] * (100 if k == "margem" else 1)
            if v.size:
                ax.hist(v, bins=25, color=col, alpha=0.8)
            nom = mc.nominal.get(k, float("nan")) * (100 if k == "margem" else 1)
            if math.isfinite(nom):
                ax.axvline(nom, color="#000000", lw=1, ls="--", label="nominal")
            if k == "margem":
                ax.axvline(100 * mc.min_margin, color=COLORS[1], lw=1.2, label="mínima")
            ax.set_xlabel(labels[k])
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
        fig.suptitle("Robustez: distribuição por Monte Carlo", fontsize=11)
        p = out / "robustez_monte_carlo.png"
        fig.savefig(p)
        paths.append(p)
    if lim is not None:
        fig = Figure(figsize=(9, 3.8), dpi=130, layout="constrained")
        ax = fig.subplots()
        xs = [c[2] for c in lim.cases]
        ms = [c[1] for c in lim.cases]
        lo = min(xs + [lim.aft_limit, lim.neutral_point] + ([lim.forward_limit] if math.isfinite(lim.forward_limit) else []))
        hi = max(xs + [lim.aft_limit, lim.neutral_point])
        if math.isfinite(lim.forward_limit):
            ax.axvspan(lim.forward_limit, lim.aft_limit, color=COLORS[2], alpha=0.12, label="janela permitida")
            ax.axvline(lim.forward_limit, color=COLORS[2], ls="--", lw=1.2, label="limite dianteiro")
        ax.axvline(lim.aft_limit, color=COLORS[1], ls="--", lw=1.2, label=f"limite traseiro ({100 * lim.min_margin:.0f} %)")
        ax.axvline(lim.neutral_point, color="#000000", lw=1, label="ponto neutro")
        ax.plot(xs, ms, "o-", color=COLORS[0], label="passeio do CG (carregamentos)")
        for name, m, x in lim.cases:
            ax.annotate(name, (x, m), textcoords="offset points", xytext=(4, 4), fontsize=7)
        pad = 0.15 * max(hi - lo, 0.01)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel("x do CG [m]")
        ax.set_ylabel("massa [kg]")
        ax.set_title("Diagrama de limites do CG", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        # Eixo gêmeo em vez de ``secondary_xaxis``: as funções dele impedem copiar
        # a figura, e a interface mostrava a imagem branca do relatório.
        sec = ax.twiny()
        sec.set_xlim(*(100 * (x - lim.le_mac) / lim.mac for x in ax.get_xlim()))
        sec.grid(False)
        sec.set_xlabel("% da CMA")
        p = out / "limites_cg.png"
        fig.savefig(p)
        paths.append(p)
    return paths

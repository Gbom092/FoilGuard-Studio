r"""Flutter flexão-torção da asa (método p-k com a função de Theodorsen).

Modelo de dois graus de liberdade generalizados, o clássico de Wright &
Cooper (*Introduction to Aircraft Aeroelasticity and Loads*, cap. 10–11):

* flexão :math:`h(y,t) = (y/s)^2\,q_b(t)` (positiva para baixo) e torção
  :math:`\theta(y,t) = (y/s)\,q_t(t)` (a cabrar) em torno do eixo elástico;
* massa por comprimento proporcional à corda, CG da seção a
  :math:`x_{cg}` da corda e raio de giração :math:`r_\alpha` (em semicordas,
  em torno do eixo elástico);
* rigidez generalizada :math:`K_b = \int EI\,(h'')^2 dy`,
  :math:`K_t = \int GJ\,(\theta')^2 dy`, com EI e GJ da aeroelasticidade
  estática;
* aerodinâmica de faixas não estacionária de Theodorsen (forma de Fung), com a
  parte circulatória escalada pela inclinação de sustentação local do VLM
  (efeito 3D), e :math:`C(k) = H_1^{(2)}/(H_1^{(2)} + i H_0^{(2)})`.

O método p-k resolve, para cada velocidade, :math:`(p^2 M + K - Q_R -
p\,Q_I/\omega)\,q = 0` iterando :math:`\omega = \operatorname{Im} p` em cada
modo. O flutter é a velocidade em que o amortecimento
:math:`g = 2\operatorname{Re}p/\operatorname{Im}p` de um modo passa de negativo
para positivo; a divergência, a em que :math:`K - Q(0)` fica singular.
O amortecimento estrutural (tipicamente 1 a 3 %) é margem a favor, não entra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def theodorsen(k: float) -> complex:
    """Função de Theodorsen :math:`C(k)`."""
    if k < 1e-6:
        return 1.0 + 0.0j
    from scipy.special import hankel2

    h1, h0 = hankel2(1, k), hankel2(0, k)
    return complex(h1 / (h1 + 1j * h0))


def beam_modes(span: float, ei, gj, mass, inertia, n_bending: int = 3, n_torsion: int = 2, n_elements: int = 40):
    """Modos de uma viga engastada (Euler–Bernoulli em flexão, Saint-Venant
    em torção) por elementos finitos. ``ei``, ``gj``, ``mass`` (kg/m) e
    ``inertia`` (kg·m²/m) são funções de ``y``.

    Devolve ``(y_nós, ω_flexão, W, ω_torção, Θ)``; as formas são
    normalizadas pela massa modal (∫m w² = 1, ∫I θ² = 1)."""
    from scipy.linalg import eigh

    ne = int(n_elements)
    yn = np.linspace(0.0, span, ne + 1)
    le = span / ne
    ym = 0.5 * (yn[1:] + yn[:-1])
    # Flexão: 2 gdl por nó (w, w').
    nb = 2 * (ne + 1)
    Kb = np.zeros((nb, nb))
    Mb = np.zeros((nb, nb))
    L = le
    kloc = np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                     [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]]) / L ** 3
    mloc = np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                     [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L * L, -22 * L, 4 * L * L]]) * L / 420
    kt = np.array([[1, -1], [-1, 1]]) / L
    mt = np.array([[2, 1], [1, 2]]) * L / 6
    Kt = np.zeros((ne + 1, ne + 1))
    Mt = np.zeros((ne + 1, ne + 1))
    for e in range(ne):
        idx = np.arange(2 * e, 2 * e + 4)
        Kb[np.ix_(idx, idx)] += float(ei(ym[e])) * kloc
        Mb[np.ix_(idx, idx)] += float(mass(ym[e])) * mloc
        it = np.array([e, e + 1])
        Kt[np.ix_(it, it)] += float(gj(ym[e])) * kt
        Mt[np.ix_(it, it)] += float(inertia(ym[e])) * mt
    wb, vb = eigh(Kb[2:, 2:], Mb[2:, 2:])
    wt, vt = eigh(Kt[1:, 1:], Mt[1:, 1:])
    nbm = min(n_bending, len(wb))
    ntm = min(n_torsion, len(wt))
    W = np.zeros((nbm, ne + 1))
    W[:, 1:] = vb[0::2, :nbm].T
    T = np.zeros((ntm, ne + 1))
    T[:, 1:] = vt[:, :ntm].T
    for arr in (W, T):
        for k in range(arr.shape[0]):
            if arr[k, -1] < 0:
                arr[k] *= -1.0
    return (yn, np.sqrt(np.maximum(wb[:nbm], 0.0)), W, np.sqrt(np.maximum(wt[:ntm], 0.0)), T)


def control_derivatives(hinge_chord: float) -> tuple:
    """Teoria de perfil fino (Glauert): ``(∂cl/∂δ, ∂cm_c/4/∂δ, ∂ch/∂δ)``
    de um flape simples com charneira em ``x_h = hinge_chord``."""
    xh = float(np.clip(hinge_chord, 0.05, 0.98))
    th = math.acos(1.0 - 2.0 * xh)
    cl_d = 2.0 * (math.pi - th + math.sin(th))
    cm_d = -0.5 * math.sin(th) * (1.0 - math.cos(th))
    return cl_d, cm_d


@dataclass
class FlutterResult:
    speeds: np.ndarray
    damping: np.ndarray                 # (n_v, n_modos) g de cada modo
    frequency: np.ndarray               # (n_v, n_modos) Hz
    natural_hz: tuple
    flutter_speed: float = float("nan")
    flutter_hz: float = float("nan")
    flutter_mode: str = ""
    divergence_speed: float = float("nan")
    reference_speed: float = float("nan")    # VD
    wing_mass_kg: float = float("nan")
    warnings: List[str] = field(default_factory=list)
    mode_names: List[str] = field(default_factory=lambda: ["flexão", "torção"])
    mode_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    mode_shapes: List[np.ndarray] = field(default_factory=list)
    reversal_speed: float = float("nan")
    reversal_speeds: np.ndarray = field(default_factory=lambda: np.empty(0))
    roll_effectiveness: np.ndarray = field(default_factory=lambda: np.empty(0))
    stiffness_note: str = ""

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "Frequências naturais [Hz]": " · ".join(f"{n} {f:.2f}" for n, f in zip(self.mode_names,
                                                                                   self.natural_hz)),
            "Massa da asa no modelo [kg]": self.wing_mass_kg,
        }
        if self.stiffness_note:
            out["Rigidez ao longo da envergadura"] = self.stiffness_note
        if math.isfinite(self.flutter_speed):
            margin = (f" ({self.flutter_speed / self.reference_speed:.2f}×VD)"
                      if math.isfinite(self.reference_speed) and self.reference_speed > 0 else "")
            out["Velocidade de flutter [m/s]"] = f"{self.flutter_speed:.1f}{margin}, {self.flutter_hz:.2f} Hz, " \
                                                 f"modo de {self.flutter_mode}"
        else:
            out["Flutter"] = f"não ocorre até {self.speeds[-1]:.0f} m/s"
        if math.isfinite(self.divergence_speed):
            out["Divergência (modelo dinâmico) [m/s]"] = self.divergence_speed
        if self.roll_effectiveness.size:
            if math.isfinite(self.reversal_speed):
                out["Reversão de aileron [m/s]"] = self.reversal_speed
            else:
                out["Reversão de aileron"] = (f"não ocorre até {self.reversal_speeds[-1]:.0f} m/s "
                                              f"(eficácia {self.roll_effectiveness[-1]:.2f} lá)")
        return out


def _aileron_span(aircraft) -> Optional[tuple]:
    """``(y0, y1, corda da charneira)`` do aileron da asa (lado direito)."""
    wing = aircraft.wing
    items = list(getattr(wing, "controls", []) or [])
    pick = [i for i in items if getattr(i, "antisymmetric", False)]
    pick += [i for i in items if "ail" in str(getattr(i, "name", "")).lower() and i not in pick]
    if pick:
        item = pick[0]
        return (float(item.y_start), float(item.y_end), float(item.hinge_chord))
    return None


def flutter_analysis(aircraft, ei_root: float, gj_root: float, density: float = 1.225, elastic_axis: float = 0.30,
                     cg_chord: float = 0.40, gyration: float = 0.5, wing_mass_kg: float = 0.0,
                     stiffness_exponent: float = 3.0, v_max: float = 60.0, n_speeds: int = 120,
                     reference_speed: float = float("nan"), config=None,
                     lift_slope_ratio: Optional[float] = None, n_bending: int = 3, n_torsion: int = 2,
                     spar_mass_kg: float = 0.0) -> FlutterResult:
    """Curvas V-g e V-f (p-k, Theodorsen em faixas) com os modos de viga da
    asa por elementos finitos (``n_bending`` de flexão e ``n_torsion`` de
    torção, acoplados pela inércia do CG da seção fora do eixo elástico), a
    divergência e a reversão de aileron.

    ``stiffness_exponent`` = 0 é a longarina prismática da Estrutura (EI e GJ
    constantes); > 0 escala com (c/c_raiz)^n (asa de casca/rígidez
    distribuída). ``spar_mass_kg`` (as duas semiasas) entra uniforme; o resto
    da massa da asa vai com a corda."""
    from aircraft.studies3d import _solver

    solver = _solver(aircraft, config)
    mesh = solver.mesh
    w_idx = aircraft.surfaces.index(aircraft.wing)
    strips = np.where(np.asarray(mesh.strip_surface) == w_idx)[0]
    right = strips[mesh.strip_y[strips] > 0]
    if right.size < 2:
        right = strips
    order = right[np.argsort(np.abs(mesh.strip_y[right]))]
    y = np.abs(mesh.strip_y[order])
    c = mesh.strip_chord[order]
    dy = mesh.strip_width[order]
    s = float(aircraft.wing.sections[-1].y) or float(y[-1] + 0.5 * dy[-1])
    # Inclinação local do VLM / 2π (efeito 3D na parte circulatória).
    lo, hi = solver.solve(0.0), solver.solve(2.0)
    ratio = (hi.strip_cl[order] - lo.strip_cl[order]) / math.radians(2.0) / (2 * math.pi)
    ratio = np.clip(ratio, 0.05, 1.2)
    if lift_slope_ratio is not None:
        ratio = np.full_like(ratio, float(lift_slope_ratio))
    b = 0.5 * c
    a = 2.0 * elastic_axis - 1.0
    x_alpha = (2.0 * cg_chord - 1.0) - a
    if wing_mass_kg <= 0:
        wing_mass_kg = 0.15 * aircraft.empty_mass_kg
    spar_mass_kg = float(np.clip(spar_mass_kg, 0.0, wing_mass_kg))
    area_half = max(float(np.sum(c * dy)), 1e-12)
    m_l = 0.5 * (wing_mass_kg - spar_mass_kg) * c / area_half + 0.5 * spar_mass_kg / s
    s_l = m_l * x_alpha * b
    i_l = m_l * (gyration * b) ** 2
    c_root = float(aircraft.wing.sections[0].chord)
    scale = np.clip(c / max(c_root, 1e-9), 0.05, 10.0) ** stiffness_exponent

    def _f(values):
        return lambda yy: float(np.interp(yy, y, values))

    # Inércia em torno do eixo elástico (o FE de torção é desacoplado; o
    # acoplamento entra pela matriz de massa modal abaixo).
    i_ea = i_l                                    # r_α é em torno do eixo elástico (Theodorsen)
    yn, wbend, W, wtors, T = beam_modes(s, _f(ei_root * scale), _f(gj_root * scale), _f(m_l), _f(i_ea),
                                        n_bending, n_torsion)
    H = np.array([np.interp(y, yn, w) for w in W] + [np.zeros_like(y)] * len(T))
    A_ = np.array([np.zeros_like(y)] * len(W) + [np.interp(y, yn, t) for t in T])
    names = ([f"{k + 1}ª flexão" for k in range(len(W))] + [f"{k + 1}ª torção" for k in range(len(T))])
    nm = len(names)
    # Massa modal com o acoplamento inercial (h para baixo, α nariz acima).
    M = ((H * (m_l * dy)) @ H.T + (H * (s_l * dy)) @ A_.T + (A_ * (s_l * dy)) @ H.T
         + (A_ * (i_ea * dy)) @ A_.T)
    omega_unc = np.concatenate([wbend, wtors])
    # Rigidez modal: ω² × massa modal desacoplada medida com as mesmas faixas.
    m_diag = np.diag((H * (m_l * dy)) @ H.T + (A_ * (i_ea * dy)) @ A_.T)
    K = np.diag(omega_unc ** 2 * m_diag)
    rho = density

    def Q(omega: float, v: float) -> np.ndarray:
        k = omega * b / max(v, 1e-9)
        C = np.array([theodorsen(float(ki)) for ki in k]) * ratio
        w = 1j * omega
        Lh = math.pi * rho * b ** 2 * (w * w) + 2 * math.pi * rho * v * b * C * w
        La = (math.pi * rho * b ** 2 * (v * w - b * a * w * w)
              + 2 * math.pi * rho * v * b * C * (v + b * (0.5 - a) * w))
        Mh = math.pi * rho * b ** 2 * (b * a * w * w) + 2 * math.pi * rho * v * b ** 2 * (a + 0.5) * C * w
        Ma = (math.pi * rho * b ** 2 * (-v * b * (0.5 - a) * w - b ** 2 * (1 / 8 + a * a) * w * w)
              + 2 * math.pi * rho * v * b ** 2 * (a + 0.5) * C * (v + b * (0.5 - a) * w))
        return ((H * (-Lh * dy)) @ H.T + (H * (-La * dy)) @ A_.T + (A_ * (Mh * dy)) @ H.T
                + (A_ * (Ma * dy)) @ A_.T)

    speeds = np.linspace(max(1.0, 0.02 * v_max), v_max, n_speeds)
    g = np.full((n_speeds, nm), np.nan)
    f = np.full((n_speeds, nm), np.nan)
    guess = [float(x) for x in omega_unc]
    minv = np.linalg.inv(M)
    Z = np.zeros((nm, nm))
    I_ = np.eye(nm)
    for iv, v in enumerate(speeds):
        for mode in range(nm):
            omega = max(guess[mode], 1e-2)
            p_sel = None
            for _ in range(40):
                q = Q(omega, v)
                A = np.block([[Z, I_], [-minv @ (K - q.real), minv @ (q.imag / omega)]])
                eig = np.linalg.eigvals(A)
                cand = [e for e in eig if e.imag > 1e-6]
                if not cand:
                    break
                p_sel = min(cand, key=lambda e: abs(e.imag - omega))
                new = float(p_sel.imag)
                if abs(new - omega) < 1e-5 * max(omega, 1.0):
                    omega = new
                    break
                omega = 0.5 * (omega + new)
            if p_sel is not None:
                g[iv, mode] = 2.0 * p_sel.real / max(p_sel.imag, 1e-9)
                f[iv, mode] = p_sel.imag / (2 * math.pi)
                guess[mode] = float(p_sel.imag)
    res = FlutterResult(speeds, g, f, tuple(float(x / (2 * math.pi)) for x in omega_unc),
                        reference_speed=reference_speed, wing_mass_kg=wing_mass_kg, mode_names=names,
                        mode_y=yn, mode_shapes=[w for w in W] + [t for t in T],
                        stiffness_note=("EI e GJ constantes (longarina prismática)" if stiffness_exponent == 0
                                        else f"EI, GJ ∝ (c/c_raiz)^{stiffness_exponent:g}"))
    for mode in range(nm):
        gm = g[:, mode]
        for i in range(1, n_speeds):
            if np.isfinite(gm[i - 1]) and np.isfinite(gm[i]) and gm[i - 1] < 0 <= gm[i]:
                t = gm[i - 1] / (gm[i - 1] - gm[i])
                vf = speeds[i - 1] + t * (speeds[i] - speeds[i - 1])
                if not math.isfinite(res.flutter_speed) or vf < res.flutter_speed:
                    res.flutter_speed = float(vf)
                    res.flutter_hz = float(f[i - 1, mode] + t * (f[i, mode] - f[i - 1, mode]))
                    res.flutter_mode = names[mode]
                break
    # Divergência: K − V²·Q0/V² singular (Q em ω → 0 é proporcional a V²).
    q0 = Q(1e-6, 1.0).real
    try:
        lam = np.linalg.eigvals(np.linalg.solve(K, q0))
        pos = [l.real for l in lam if l.real > 1e-12 and abs(l.imag) < 1e-9 * max(1, abs(l.real))]
        if pos:
            res.divergence_speed = float(1.0 / math.sqrt(max(pos)))
    except np.linalg.LinAlgError:
        pass
    # Reversão de aileron (estática, modos de torção): o momento de arfagem
    # do aileron torce a asa nariz abaixo e tira sustentação da ponta; a
    # eficácia é p(V)/p_rígido do momento de rolamento por grau de aileron.
    ail = _aileron_span(aircraft)
    if ail is not None and len(T):
        y0, y1, hinge = ail
        on = ((y >= y0 - 1e-9) & (y <= y1 + 1e-9)).astype(float)
        cl_d, cm_d = control_derivatives(hinge)
        cla = 2 * math.pi * ratio
        e_arm = (elastic_axis - 0.25) * c                 # c/4 à frente do eixo elástico
        Tt = A_[len(W):]
        Kt = K[len(W):, len(W):]
        vs = np.linspace(max(1.0, 0.02 * v_max), v_max, 60)
        eff = []
        for v in vs:
            qd = 0.5 * rho * v * v
            # Torque por unidade de envergadura em torno do eixo elástico:
            # q c (e cl + c cm); cl = cla θ + cl_d δ on; cm = cm_d δ on.
            Ka = (Tt * (qd * c * e_arm * cla * dy)) @ Tt.T
            f_d = Tt @ (qd * c * (e_arm * cl_d + c * cm_d) * on * dy)
            try:
                eta = np.linalg.solve(Kt - Ka, f_d)
            except np.linalg.LinAlgError:
                eff.append(float("nan"))
                continue
            theta = eta @ Tt
            roll_flex = np.sum(qd * c * (cla * theta + cl_d * on) * y * dy)
            roll_rigid = np.sum(qd * c * cl_d * on * y * dy)
            eff.append(float(roll_flex / roll_rigid) if roll_rigid else float("nan"))
        eff = np.array(eff)
        res.reversal_speeds, res.roll_effectiveness = vs, eff
        cross = np.where((eff[:-1] > 0) & (eff[1:] <= 0))[0]
        if cross.size:
            i = int(cross[0])
            t = eff[i] / (eff[i] - eff[i + 1])
            res.reversal_speed = float(vs[i] + t * (vs[i + 1] - vs[i]))
            if math.isfinite(reference_speed) and res.reversal_speed < 1.2 * reference_speed:
                res.warnings.append(f"Reversão de aileron a {res.reversal_speed:.1f} m/s (< 1,2×VD): aumente o GJ "
                                    "da asa ou leve o aileron para dentro.")
    vd = reference_speed
    if math.isfinite(res.flutter_speed) and math.isfinite(vd) and res.flutter_speed < 1.2 * vd:
        res.warnings.append(f"Flutter a {res.flutter_speed:.1f} m/s, menos de 1,2×VD ({1.2 * vd:.1f} m/s, margem "
                            "usual de certificação). Leve o CG da seção para a frente do eixo elástico (massa no "
                            "bordo de ataque) ou aumente a rigidez torcional.")
    if x_alpha > 0:
        res.warnings.append(f"CG da seção {x_alpha:.2f} semicorda atrás do eixo elástico: acopla flexão e torção "
                            "(é o que provoca o flutter clássico).")
    return res


def flutter_figure(res: FlutterResult, out_dir) -> Path:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extra = int(bool(res.mode_shapes)) + int(res.roll_effectiveness.size > 0)
    fig = Figure(figsize=(6 * (2 + extra) / 1.0 * 0.5 + 6, 3.8), dpi=130, layout="constrained")
    axes = fig.subplots(1, 2 + extra)
    a1, a2 = axes[0], axes[1]
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
    for mode, name in enumerate(res.mode_names):
        col = palette[mode % len(palette)]
        ls = "-" if "flex" in name else "--"
        a1.plot(res.speeds, res.damping[:, mode], color=col, ls=ls, label=name)
        a2.plot(res.speeds, res.frequency[:, mode], color=col, ls=ls, label=name)
    k = 2
    if res.mode_shapes:
        ax = axes[k]
        k += 1
        for mode, (name, shp) in enumerate(zip(res.mode_names, res.mode_shapes)):
            ref = max(np.max(np.abs(shp)), 1e-12)
            ax.plot(res.mode_y, shp / ref, color=palette[mode % len(palette)],
                    ls="-" if "flex" in name else "--", label=f"{name} ({res.natural_hz[mode]:.1f} Hz)")
        ax.set_xlabel("y [m]")
        ax.set_ylabel("forma normalizada")
        ax.set_title("Modos da viga (EF)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    if res.roll_effectiveness.size:
        ax = axes[k]
        ax.plot(res.reversal_speeds, res.roll_effectiveness, color="#0072B2")
        ax.axhline(0.0, color="#000000", lw=0.8)
        # Perto da divergência a razão explode (±centenas) e achataria a curva.
        ax.set_ylim(-1.5, 1.8)
        if math.isfinite(res.reversal_speed):
            ax.axvline(res.reversal_speed, color="#D55E00", ls="--", label=f"reversão {res.reversal_speed:.0f} m/s")
            ax.legend(fontsize=7)
        ax.set_xlabel("V [m/s]")
        ax.set_ylabel("eficácia do aileron (flex./rígido)")
        ax.set_title("Reversão de aileron", fontsize=10)
        ax.grid(alpha=0.3)
    a1.axhline(0.0, color="#000000", lw=0.8)
    for ax in (a1, a2):
        if math.isfinite(res.flutter_speed):
            ax.axvline(res.flutter_speed, color="#CC79A7", ls="--", lw=1.2, label="flutter")
        if math.isfinite(res.reference_speed):
            ax.axvline(res.reference_speed, color="#009E73", ls=":", lw=1.2, label="VD")
        ax.set_xlabel("V [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    a1.set_ylabel("amortecimento g")
    a2.set_ylabel("frequência [Hz]")
    a1.set_title("Diagrama V-g (p-k, Theodorsen)", fontsize=10)
    a2.set_title("Diagrama V-f", fontsize=10)
    p = out / "flutter.png"
    fig.savefig(p)
    return p

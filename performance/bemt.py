r"""Hélice por elemento de pá (BEMT) e leitura dos dados PER3 da APC.

As curvas :math:`C_T(J)` e :math:`C_P(J)` saem de três fontes:

* ``linear``: a forma linear do modelo eletromecânico (padrão antigo);
* ``bemt``: teoria do elemento de pá com quantidade de movimento, perda de
  ponta e de cubo de Prandtl. A pá é a genérica de hélice elétrica de passo
  constante (escalável pelo fator de corda) ou a tabela medida da pá
  (``r/R, c/R, β``); as seções usam o perfil genérico ou polares do perfil da
  pá pelo XFOIL/NeuralFoil em vários Reynolds (cada elemento interpola no
  Reynolds dele);
* ``apc``: tabela ``PER3_*.dat`` publicada pela APC para a hélice exata.

O nível continua calibrável pela bancada no modelo eletromecânico: a curva dá a
forma, a medida dá o nível.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PropellerCurve:
    """Coeficientes de uma hélice em função da razão de avanço."""

    j: np.ndarray
    ct: np.ndarray
    cp: np.ndarray
    source: str = ""
    rpm: float = float("nan")
    #: Blocos de RPM disponíveis (APC), ``rpm -> (J, CT, CP)``.
    blocks: Dict[float, tuple] = field(default_factory=dict)

    def ct_at(self, j: float) -> float:
        return float(np.interp(j, self.j, self.ct))

    def cp_at(self, j: float) -> float:
        return float(np.interp(j, self.j, self.cp))

    @property
    def efficiency(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = np.where(self.cp > 1e-9, self.j * self.ct / self.cp, 0.0)
        return np.clip(eta, 0.0, 1.0)

    @property
    def j_zero_thrust(self) -> float:
        neg = np.where(self.ct <= 0)[0]
        if not neg.size:
            return float(self.j[-1])
        k = int(neg[0])
        if k == 0:
            return 0.0
        j0, j1, c0, c1 = self.j[k - 1], self.j[k], self.ct[k - 1], self.ct[k]
        return float(j0 + (j1 - j0) * c0 / (c0 - c1))


# --------------------------------------------------------------------------- #
def blade_chord(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Corda / raio de uma pá típica de hélice elétrica (APC E: pico ~0,15 R a
    40 %, ~0,12 R a 75 %)."""
    return scale * (0.04 + 0.48 * x * (1.0 - x) ** 1.1)


AIR_VISCOSITY = 1.81e-5      # μ do ar a 15 °C [Pa·s]


@dataclass
class BladeGeometry:
    """Pá medida: estações ``r/R``, corda ``c/R`` e ângulo de passo ``β`` [°]
    (ângulo da corda com o plano do disco)."""

    x: np.ndarray
    chord: np.ndarray
    beta_deg: np.ndarray
    name: str = "pá medida"

    def at(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (np.interp(x, self.x, self.chord),
                np.radians(np.interp(x, self.x, self.beta_deg)))

    def pitch_at_75(self, diameter: float) -> float:
        """Passo geométrico equivalente a 75 % do raio [m]."""
        _, b = self.at(np.array([0.75]))
        return float(math.pi * 0.75 * diameter * math.tan(b[0]))


def read_blade_table(path: Path | str) -> BladeGeometry:
    """Lê a tabela da pá (texto ou CSV): colunas ``r/R``, ``c/R``, ``β [°]``.

    Linhas que não começam com número são ignoradas (cabeçalho). Se a
    primeira coluna passar de 1, ela é o raio dimensional e as cordas estão
    na mesma unidade: as duas são divididas pelo maior raio (ponta).
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        toks = re.split(r"[;,\s\t]+", line.strip())
        try:
            vals = [float(t.replace(",", ".")) for t in toks[:3]]
        except ValueError:
            continue
        if len(vals) == 3 and all(math.isfinite(v) for v in vals):
            rows.append(vals)
    if len(rows) < 3:
        raise ValueError(f"{Path(path).name}: a tabela da pá precisa de pelo menos 3 linhas r/R, c/R, β.")
    a = np.array(sorted(rows))
    if a[-1, 0] > 1.0 + 1e-6:
        r_tip = a[-1, 0]
        a[:, 0] /= r_tip
        a[:, 1] /= r_tip
    if np.any(a[:, 1] <= 0):
        raise ValueError(f"{Path(path).name}: corda não positiva na tabela da pá.")
    return BladeGeometry(a[:, 0], a[:, 1], a[:, 2], Path(path).stem)


#: Seção: ``(α [rad], Reynolds) -> (cl, cd)``.
SectionModel = Callable[[float, float], Tuple[float, float]]


def generic_section(alpha: float, reynolds: float = 1e5) -> Tuple[float, float]:
    """Perfil genérico com efeito de Reynolds: cd₀ ∝ Re^-0,2 (camada limite
    laminar/transição) e cl_max subindo devagar com Re."""
    f = float(np.clip((max(reynolds, 1e4) / 1e5) ** -0.2, 0.6, 1.8))
    cl, cd = _section(np.array([alpha]), f, clmax=1.25 * float(np.clip((max(reynolds, 1e4) / 1e5) ** 0.06, 0.85, 1.15)))
    return float(cl[0]), float(cd[0])


@dataclass
class TableSection:
    """Polares do perfil da pá em vários Reynolds (α em graus).

    Dentro da tabela interpola em α e em log(Re); fora da faixa de α medida
    vai para a placa plana (pós-estol de hélice: cl → 0,9 sen 2α,
    cd → 1,2 sen² α), com transição de 8°.
    """

    reynolds: List[float]
    alpha: List[np.ndarray]
    cl: List[np.ndarray]
    cd: List[np.ndarray]
    source: str = "tabela"

    def _one(self, k: int, a_deg: float) -> Tuple[float, float]:
        al, cl, cd = self.alpha[k], self.cl[k], self.cd[k]
        a = math.radians(a_deg)
        flat_cl, flat_cd = 0.9 * math.sin(2 * a), 1.2 * math.sin(a) ** 2 + 0.02
        if al[0] <= a_deg <= al[-1]:
            return float(np.interp(a_deg, al, cl)), float(np.interp(a_deg, al, cd))
        edge = 0 if a_deg < al[0] else -1
        w = min(1.0, abs(a_deg - al[edge]) / 8.0)
        return ((1 - w) * float(cl[edge]) + w * flat_cl,
                max(float(cd[edge]), (1 - w) * float(cd[edge]) + w * flat_cd))

    def __call__(self, alpha: float, reynolds: float) -> Tuple[float, float]:
        a_deg = math.degrees(alpha)
        res = np.log(np.asarray(self.reynolds, float))
        lr = math.log(max(reynolds, 1.0))
        if len(res) == 1 or lr <= res[0]:
            return self._one(0, a_deg)
        if lr >= res[-1]:
            return self._one(len(res) - 1, a_deg)
        k = int(np.searchsorted(res, lr)) - 1
        t = (lr - res[k]) / (res[k + 1] - res[k])
        c0, d0 = self._one(k, a_deg)
        c1, d1 = self._one(k + 1, a_deg)
        return (1 - t) * c0 + t * c1, (1 - t) * d0 + t * d1


def section_polars(coords: np.ndarray, reynolds: Sequence[float], evaluator: str = "neuralfoil",
                   name: str = "perfil da pá", xfoil_config=None, runtime=None) -> TableSection:
    """Polares do perfil da pá pelo XFOIL ou NeuralFoil nos Reynolds dados."""
    import copy as _copy

    from core.config import AnalysisConfig, RuntimeConfig, XfoilConfig
    from xfoil.geometry import Airfoil
    from xfoil.neuralfoil_runner import make_runner
    from xfoil.runner import AnalysisRequest

    c = np.asarray(coords, float)
    foil = Airfoil.from_arrays(name, c[:, 0], c[:, 1])
    base = _copy.deepcopy(xfoil_config) if xfoil_config is not None else XfoilConfig()
    runtime = runtime or RuntimeConfig()
    an = AnalysisConfig()
    an.alpha_min, an.alpha_max, an.alpha_step = -8.0, 18.0, 1.0
    out = TableSection([], [], [], [], evaluator)
    for re_ in sorted(float(r) for r in reynolds):
        cfg = _copy.deepcopy(base)
        cfg.reynolds = re_
        cfg.mach = 0.0
        runner = make_runner(evaluator, cfg, runtime)
        polar = runner.run(AnalysisRequest(foil, cfg, an))
        if polar.status == "failed" or polar.n_points < 5:
            continue
        al = np.asarray(polar.data["alpha"], float)
        order = np.argsort(al)
        out.reynolds.append(re_)
        out.alpha.append(al[order])
        out.cl.append(np.asarray(polar.data["CL"], float)[order])
        out.cd.append(np.asarray(polar.data["CD"], float)[order])
    if not out.reynolds:
        raise RuntimeError(f"{evaluator}: nenhuma polar do perfil da pá convergiu.")
    return out


def _section(alpha: np.ndarray, re_factor: float = 1.0, clmax: float = 1.25):
    """Perfil genérico de hélice (cl linear até o estol, cd parabólico)."""
    a0 = math.radians(-3.0)
    cla = 0.9 * 2.0 * math.pi
    clmin = -0.6
    cl_lin = cla * (alpha - a0)
    cl = np.clip(cl_lin, clmin, clmax)
    stalled = (cl_lin > clmax) | (cl_lin < clmin)
    cd = (0.018 * re_factor) + 0.02 * (cl - 0.4) ** 2
    # Pós-estol: placa plana (Viterna simplificado).
    cl = np.where(stalled, np.where(cl_lin > 0, 1.0, -1.0) * np.maximum(np.abs(np.sin(2 * alpha)), 0.3 * clmax)
                  .clip(max=clmax), cl)
    cd = np.where(stalled, np.maximum(cd, 1.2 * np.sin(alpha) ** 2 + 0.02), cd)
    return cl, cd


def bemt_point(diameter: float, pitch: float, blades: int, rpm: float, speed: float, density: float = 1.225,
               chord_scale: float = 1.0, n_elements: int = 30, hub: float = 0.15,
               elements: bool = False, blade: Optional[BladeGeometry] = None,
               section: Optional[SectionModel] = None) -> Dict[str, object]:
    """Tração [N], torque [N·m] e potência [W] num ponto de operação.

    Para cada elemento resolve-se a velocidade induzida axial ``w`` igualando a
    tração do elemento de pá à da quantidade de movimento (com o fator de
    Prandtl), por bisseção — robusto também em J = 0 e no molinete.
    """
    r_tip = 0.5 * diameter
    n = rpm / 60.0
    omega = 2.0 * math.pi * n
    if blade is not None:
        hub = max(hub, float(blade.x[0]))
    x = np.linspace(hub, 0.99, n_elements)
    r = x * r_tip
    dr = np.gradient(r)
    if blade is not None:
        cx, beta = blade.at(x)
        c = cx * r_tip
    else:
        c = blade_chord(x, chord_scale) * r_tip
        beta = np.arctan(pitch / (2.0 * math.pi * r))
    sec = section or generic_section
    thrust = torque = 0.0
    el_w, el_t, el_q, el_re, el_a = [], [], [], [], []
    for ri, ci, bi, dri in zip(r, c, beta, dr):
        ut = omega * ri

        def parts(w):
            ua = speed + w
            phi = math.atan2(ua, ut)
            w2 = ua * ua + ut * ut
            re_el = density * math.sqrt(w2) * ci / AIR_VISCOSITY
            cl, cd = sec(bi - phi, re_el)
            cn = cl * math.cos(phi) - cd * math.sin(phi)
            ctan = cl * math.sin(phi) + cd * math.cos(phi)
            s = max(abs(math.sin(phi)), 1e-4)
            f_tip = blades / 2.0 * (r_tip - ri) / (ri * s)
            f_hub = blades / 2.0 * (ri - hub * r_tip) / (ri * s)
            F = (2 / math.pi) ** 2 * math.acos(min(1.0, math.exp(-f_tip))) * math.acos(min(1.0, math.exp(-max(f_hub, 0))))
            F = max(F, 1e-3)
            be = 0.5 * density * w2 * blades * ci * cn
            mom = 4.0 * math.pi * ri * density * ua * w * F
            return be - mom, be, 0.5 * density * w2 * blades * ci * ctan * ri

        lo, hi = 0.0, 2.0 * ut + abs(speed)
        f0 = parts(0.0)[0]
        if f0 < 0:
            lo, hi = -0.45 * max(speed, 1e-6), 0.0
        flo = parts(lo)[0]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            fm = parts(mid)[0]
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
            if hi - lo < 1e-5:
                break
        w_el = 0.5 * (lo + hi)
        _res, dT, dQ = parts(w_el)
        thrust += dT * dri
        torque += dQ * dri
        el_w.append(w_el)
        el_t.append(dT)
        el_q.append(dQ)
        ua_el = speed + w_el
        el_re.append(density * math.hypot(ua_el, ut) * ci / AIR_VISCOSITY)
        el_a.append(math.degrees(bi - math.atan2(ua_el, ut)))
    power = torque * omega
    extra: Dict[str, object] = {}
    if elements:
        extra = {"x": x, "w": np.array(el_w), "dT_dr": np.array(el_t), "dQ_dr": np.array(el_q),
                 "reynolds": np.array(el_re), "alpha_deg": np.array(el_a), "chord": c, "beta_deg": np.degrees(beta)}
    return {**extra, "thrust": thrust, "torque": torque, "power": power,
            "ct": thrust / (density * n ** 2 * diameter ** 4) if n > 0 else float("nan"),
            "cp": power / (density * n ** 3 * diameter ** 5) if n > 0 else float("nan"),
            "j": speed / (n * diameter) if n > 0 else float("nan")}


def radial_profile(diameter: float, pitch: float, blades: int, rpm: float, speed: float,
                   density: float = 1.225, chord_scale: float = 1.0, n: int = 30,
                   blade: Optional[BladeGeometry] = None, section: Optional[SectionModel] = None):
    r"""Formas radiais da esteira pela BEMT, normalizadas.

    Devolve ``(x, g, h)`` com ``x = r/R``:

    * ``g``: velocidade induzida axial relativa à média do disco
      (:math:`\int_0^1 2x\,g\,dx = 1`; o disco uniforme é ``g = 1``);
    * ``h``: forma do swirl, com :math:`v_\theta = C\,h(x)/R` e
      :math:`\int_0^1 2x^2 h\,dx = 1`, de modo que o torque continua
      :math:`Q = \rho (V+v_i)\pi R^2 C` (o uniforme é ``h = 1/x``).

    O swirl de cada anel sai do torque do elemento:
    :math:`dQ = \rho (V+w)\,2\pi r\,dr\; r\,v_\theta`.
    """
    p = bemt_point(diameter, pitch, blades, rpm, speed, density, chord_scale, n_elements=n, elements=True,
                   blade=blade, section=section)
    x = np.asarray(p["x"], float)
    dq = np.maximum(np.asarray(p["dQ_dr"], float), 0.0)
    dt = np.maximum(np.asarray(p["dT_dr"], float), 0.0)
    r_tip = 0.5 * diameter
    r = x * r_tip
    # Velocidade induzida média de cada anel pela tração dele (sem o fator de
    # Prandtl, que é local às pás e dispara perto do cubo):
    # dT = 4π r ρ (V + w) w dr.
    v0 = max(speed, 0.0)
    w = 0.5 * (-v0 + np.sqrt(v0 * v0 + dt / (math.pi * r * density)))
    # Cubo (sem pá) e ponta: zero, para fechar as integrais em [0, 1].
    vt = dq / np.maximum(density * (speed + w) * 2.0 * math.pi * r ** 2, 1e-12)
    # Grade fina em [0, 1] e suavização gaussiana (σ = 0,06 R): a esteira
    # mistura os anéis vizinhos, e o estol das seções internas da pá genérica
    # cria degraus que não sobrevivem até a asa.
    xs = np.linspace(0.0, 1.0, 201)
    ws = np.interp(xs, x, w, left=0.0, right=0.0)
    hs = np.interp(xs, x, vt, left=0.0, right=0.0)
    ws[xs >= 0.999] = 0.0
    hs[xs >= 0.999] = 0.0
    kx = np.arange(-24, 25) * (xs[1] - xs[0])
    ker = np.exp(-0.5 * (kx / 0.06) ** 2)
    ker /= ker.sum()
    ws = np.convolve(ws, ker, mode="same")
    hs = np.convolve(hs, ker, mode="same")
    ws[0] = hs[0] = ws[-1] = hs[-1] = 0.0
    mean_g = float(np.trapezoid(2.0 * xs * ws, xs)) if hasattr(np, "trapezoid") else float(np.trapz(2.0 * xs * ws, xs))
    g = ws / mean_g if mean_g > 0 else np.ones_like(xs)
    norm_h = float(np.trapezoid(2.0 * xs ** 2 * hs, xs)) if hasattr(np, "trapezoid") else float(np.trapz(2.0 * xs ** 2 * hs, xs))
    h = hs / norm_h if norm_h > 0 else np.where(xs > 0, 1.0 / np.maximum(xs, 1e-3), 0.0)
    return xs, g, h


def bemt_curve(diameter: float, pitch: float, blades: int = 2, rpm: float = 8000.0, density: float = 1.225,
               chord_scale: float = 1.0, j_max: Optional[float] = None, points: int = 24,
               blade: Optional[BladeGeometry] = None, section: Optional[SectionModel] = None) -> PropellerCurve:
    """Curvas CT, CP × J pela BEMT, numa rotação de referência."""
    if blade is not None:
        pitch = blade.pitch_at_75(diameter)
    j_max = j_max or 1.35 * pitch / diameter
    n = rpm / 60.0
    js = np.linspace(0.0, j_max, points)
    ct, cp = [], []
    for j in js:
        p = bemt_point(diameter, pitch, blades, rpm, j * n * diameter, density, chord_scale,
                       blade=blade, section=section)
        ct.append(p["ct"])
        cp.append(p["cp"])
    what = [f"{blades} pás", f"{rpm:.0f} RPM de referência"]
    if blade is not None:
        what.append(blade.name)
    if isinstance(section, TableSection):
        what.append(f"polares {section.source}")
    return PropellerCurve(js, np.array(ct), np.maximum(np.array(cp), 1e-5), f"BEMT ({', '.join(what)})", rpm)


_SECTION_CACHE: Dict[tuple, TableSection] = {}


def _blade_coords(foil: str, base_dir=None) -> np.ndarray:
    """Coordenadas do perfil da pá: NACA de 4 dígitos, caminho de um .dat ou
    nome de um .dat da pasta (busca recursiva). Erro claro se não achar."""
    from xfoil.geometry import Airfoil

    key = foil.strip()
    m = re.fullmatch(r"(?i)(?:naca\s*)?(\d{4})", key)
    if m:
        return Airfoil.naca4(m.group(1)).coords
    p = Path(key)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    cands = [p, p.with_suffix(".dat")]
    if base_dir is not None:
        cands += list(Path(base_dir).glob(f"**/{Path(key).stem}.dat"))
    for c in cands:
        if c.is_file():
            return Airfoil.from_file(c).coords
    raise FileNotFoundError(f"perfil da pá '{foil}' não encontrado (NACA 4 dígitos ou .dat)")


def blade_setup(propeller, density: float = 1.225, base_dir=None, rpm: float = 0.0) -> Dict[str, object]:
    """``blade`` e ``section`` da BEMT a partir da configuração da hélice.

    * ``blade_file``: tabela da pá (``r/R, c/R, β``); vazio = pá genérica;
    * ``section_polars``: ``generic`` (perfil genérico com Reynolds),
      ``neuralfoil`` ou ``xfoil`` sobre ``blade_airfoil`` (nome NACA, nome de
      um .dat da pasta ou caminho), em Reynolds em volta do de 75 % do raio.
    Falhas viram aviso no log e caem no genérico (nunca derrubam a análise).
    """
    import logging

    log = logging.getLogger(__name__)
    out: Dict[str, object] = {"blade": None, "section": None}

    def _path(name):
        p = Path(name)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return p

    bf = str(getattr(propeller, "blade_file", "") or "")
    if bf:
        try:
            out["blade"] = read_blade_table(_path(bf))
        except Exception as exc:  # noqa: BLE001
            log.warning("Tabela da pá não lida (%s); usando a pá genérica.", exc)
    kind = str(getattr(propeller, "section_polars", "generic") or "generic")
    foil = str(getattr(propeller, "blade_airfoil", "") or "")
    if kind in ("neuralfoil", "xfoil") and foil:
        d = float(propeller.diameter_m)
        n = rpm or float(getattr(propeller, "static_rpm", 0.0) or 0.0) or 8000.0
        blade = out["blade"]
        c75 = (blade.at(np.array([0.75]))[0][0] if blade is not None
               else float(blade_chord(np.array([0.75]), float(getattr(propeller, "chord_scale", 1.0) or 1.0))[0]))
        re75 = density * (2 * math.pi * n / 60.0) * 0.375 * d * c75 * 0.5 * d / AIR_VISCOSITY
        grid = tuple(round(max(2e4, re75 * f), -3) for f in (0.3, 0.6, 1.0, 1.6))
        key = (kind, foil, grid)
        try:
            if key not in _SECTION_CACHE:
                coords = _blade_coords(foil, base_dir)
                _SECTION_CACHE[key] = section_polars(coords, grid, kind, foil)
            out["section"] = _SECTION_CACHE[key]
        except Exception as exc:  # noqa: BLE001
            log.warning("Polares do perfil da pá (%s) falharam (%s); usando o perfil genérico.", kind, exc)
    return out


# --------------------------------------------------------------------------- #
def read_apc_per3(path: Path | str, rpm: float = 0.0) -> PropellerCurve:
    """Lê um ``PER3_*.dat`` da APC (blocos ``PROP RPM = …``).

    Colunas usadas: J, Ct e Cp (2ª, 4ª e 5ª). Escolhe o bloco de rotação mais
    próxima de ``rpm`` (zero = o do meio da tabela).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: Dict[float, List[List[float]]] = {}
    current = None
    for line in text:
        m = re.search(r"PROP\s+RPM\s*=\s*([\d.]+)", line, re.I)
        if m:
            current = float(m.group(1))
            blocks[current] = []
            continue
        if current is None:
            continue
        toks = line.split()
        if len(toks) < 5:
            continue
        try:
            vals = [float(t) for t in toks[:5]]
        except ValueError:
            continue
        if all(math.isfinite(v) for v in vals):
            blocks[current].append(vals)
    blocks = {k: v for k, v in blocks.items() if len(v) >= 3}
    if not blocks:
        raise ValueError(f"{Path(path).name}: nenhum bloco 'PROP RPM =' com dados (é um PER3 da APC?).")
    parsed = {}
    for k, rows in blocks.items():
        a = np.array(rows)
        order = np.argsort(a[:, 1])
        parsed[k] = (a[order, 1], a[order, 3], np.maximum(a[order, 4], 1e-5))
    keys = sorted(parsed)
    pick = min(keys, key=lambda k: abs(k - rpm)) if rpm > 0 else keys[len(keys) // 2]
    j, ct, cp = parsed[pick]
    return PropellerCurve(j, ct, cp, f"APC {Path(path).name} ({pick:.0f} RPM)", pick, parsed)


def curve_for(propeller, density: float = 1.225, base_dir=None) -> Optional[PropellerCurve]:
    """Curva escolhida em ``PropellerConfig.coefficients`` (``None`` = linear)."""
    kind = getattr(propeller, "coefficients", "linear") or "linear"
    if kind == "bemt":
        rpm = propeller.static_rpm if propeller.static_rpm > 0 else 8000.0
        return bemt_curve(propeller.diameter_m, propeller.pitch_m, int(getattr(propeller, "blades", 2) or 2), rpm,
                          density, float(getattr(propeller, "chord_scale", 1.0) or 1.0),
                          **blade_setup(propeller, density, base_dir, rpm))
    if kind == "apc" and getattr(propeller, "apc_file", ""):
        p = Path(propeller.apc_file)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        return read_apc_per3(p, propeller.static_rpm)
    return None


def linear_curve(propeller, j_max: Optional[float] = None, points: int = 24) -> PropellerCurve:
    """A forma linear do modelo eletromecânico, para comparação."""
    pd = propeller.pitch_m / propeller.diameter_m
    j_max = j_max or 1.35 * pd
    js = np.linspace(0.0, j_max, points)
    ct = propeller.ct_static * np.maximum(0.0, 1.0 - js / (pd * propeller.thrust_advance_factor))
    cp = propeller.cp_static * np.maximum(0.2, 1.0 - js / (pd * propeller.power_advance_factor))
    return PropellerCurve(js, ct, cp, "linear (modelo eletromecânico)")

"""Verificação cruzada das geometrias: método de painéis × XFOIL invíscido.

Os dois resolvem o mesmo problema potencial com discretizações diferentes. Para
uma geometria limpa concordam em ~2% no CL e em centésimos no CM; quando
discordam, quase sempre o problema está no arquivo ``.dat``: pontos com ruído,
quinas, bordo de fuga cruzado, superfícies trocadas. Encontrar isso antes do
ranking evita que um perfil vença (ou perca) por defeito de digitalização.

Além da comparação, cada geometria passa por três verificações locais:

* **quinas** — ângulo entre painéis consecutivos acima de 20° fora do bordo de
  ataque;
* **ruído de coordenadas** — resíduo de um ajuste cúbico local (7 pontos) ao
  longo de cada superfície; uma superfície lisa deixa resíduo de 10⁻⁶ a 10⁻⁵
  da corda (arredondamento), coordenadas digitalizadas à mão passam de 10⁻⁴;
* **consistência interna do método de painéis** — CL por pressão contra
  Kutta-Joukowski e ponto de estagnação (Cp máximo deve ser 1).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from core.logging_setup import get_logger
from flow.panel import HessSmith, resample_for_panels
from xfoil.geometry import Airfoil
from xfoil.parser import PolarParseError, parse_polar_file

logger = get_logger(__name__)

#: Ângulos comparados [graus].
CHECK_ALPHAS = (-2.0, 0.0, 2.0, 4.0, 6.0)

#: Limites de alerta.
MAX_CL_RMS = 0.06
MAX_SLOPE_DEVIATION = 0.08
MAX_CM_DIFF = 0.03
MAX_KJ_MISMATCH = 0.05
MAX_KINK_DEG = 20.0
MAX_NOISE = 8e-5


@dataclass
class CrossCheck:
    """Resultado da verificação de um perfil."""

    name: str
    panel_cl: List[float] = field(default_factory=list)
    xfoil_cl: List[float] = field(default_factory=list)
    panel_cm: List[float] = field(default_factory=list)
    xfoil_cm: List[float] = field(default_factory=list)
    alphas: List[float] = field(default_factory=list)
    cl_rms: float = float("nan")
    slope_ratio: float = float("nan")
    cm_diff: float = float("nan")
    kj_mismatch: float = float("nan")
    max_kink_deg: float = float("nan")
    noise: float = float("nan")
    issues: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def row(self) -> Dict[str, object]:
        return {
            "perfil": self.name,
            "situação": "OK" if self.ok else "VERIFICAR",
            "ΔCL rms": self.cl_rms,
            "razão dCL/dα (XFOIL/painéis)": self.slope_ratio,
            "ΔCM máx": self.cm_diff,
            "erro K-J": self.kj_mismatch,
            "quina máx [°]": self.max_kink_deg,
            "ruído [corda]": self.noise,
            "problemas": "; ".join(self.issues),
        }


def geometry_flags(foil: Airfoil) -> Dict[str, float]:
    """Quina máxima fora do bordo de ataque e ruído das coordenadas."""
    x, y = np.asarray(foil.x, float), np.asarray(foil.y, float)
    d = np.diff(np.column_stack([x, y]), axis=0)
    keep = np.hypot(d[:, 0], d[:, 1]) > 1e-9
    d = d[keep]
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees(np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi))
    xm = x[1:-1][keep[1:] & keep[:-1]] if turn.size else np.zeros(0)
    n = min(turn.size, xm.size)
    away = xm[:n] > 0.05
    max_kink = float(turn[:n][away].max()) if np.any(away) else 0.0

    residuals: List[float] = []
    i_le = int(np.argmin(x))
    half = 3
    for side in (slice(0, i_le + 1), slice(i_le, None)):
        xs, ys = x[side], y[side]
        order = np.argsort(xs, kind="stable")
        xs, ys = xs[order], ys[order]
        for k in range(half, xs.size - half):
            if not 0.03 < xs[k] < 0.97:
                continue
            xx = xs[k - half:k + half + 1]
            yy = ys[k - half:k + half + 1]
            if np.ptp(xx) < 1e-9:
                continue
            coef = np.polyfit(xx - xs[k], yy, 3)
            residuals.append(float(yy[half] - coef[-1]))
    noise = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0
    return {"max_kink_deg": max_kink, "noise": noise}


def run_xfoil_inviscid(
    foil: Airfoil, executable: Path | str, alphas: Sequence[float] = CHECK_ALPHAS,
    panels: int = 160, timeout: float = 30.0,
) -> Dict[str, np.ndarray]:
    """Polar invíscida do XFOIL (sem ``VISC``) nos ângulos pedidos."""
    work = Path(tempfile.mkdtemp(prefix="xfinv_"))
    try:
        foil.to_dat(work / "perfil.dat")
        a0, a1 = min(alphas), max(alphas)
        step = np.min(np.diff(sorted(set(alphas)))) if len(set(alphas)) > 1 else 1.0
        script = "\n".join([
            "PLOP", "G F", "", "LOAD perfil.dat", "", "PANE", "PPAR", f"N {int(panels)}", "", "",
            "OPER", "PACC", "polar.txt", "", f"ASEQ {a0:.3f} {a1:.3f} {step:.3f}", "PACC",
            "", "QUIT",
        ]) + "\n"
        subprocess.run([str(executable)], input=script, text=True, capture_output=True,
                       cwd=work, timeout=timeout)
        return parse_polar_file(work / "polar.txt")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def crosscheck_airfoil(
    foil: Airfoil, executable: Optional[Path | str] = None,
    alphas: Sequence[float] = CHECK_ALPHAS,
) -> CrossCheck:
    """Verifica um perfil (com XFOIL se ``executable`` for dado)."""
    res = CrossCheck(name=foil.name)
    flags = geometry_flags(foil)
    res.max_kink_deg = flags["max_kink_deg"]
    res.noise = flags["noise"]
    if res.max_kink_deg > MAX_KINK_DEG:
        res.issues.append(f"quina de {res.max_kink_deg:.0f}° fora do bordo de ataque")
    if res.noise > MAX_NOISE:
        res.issues.append(
            f"coordenadas com ruído ({res.noise:.1e} da corda; suavize o .dat)"
        )

    try:
        x, y = resample_for_panels(foil.x, foil.y, 160)
        solver = HessSmith(x, y)
        sols = [solver.solve(a) for a in alphas]
    except (ValueError, np.linalg.LinAlgError) as exc:
        res.issues.append(f"método de painéis falhou: {exc}")
        return res
    res.alphas = list(alphas)
    res.panel_cl = [s.cl for s in sols]
    res.panel_cm = [s.cm_c4 for s in sols]
    kj = [abs(s.cl - s.cl_kj) / max(abs(s.cl), 0.2) for s in sols]
    res.kj_mismatch = float(max(kj))
    if res.kj_mismatch > MAX_KJ_MISMATCH:
        res.issues.append(
            f"painéis inconsistentes (pressão × Kutta-Joukowski: {res.kj_mismatch * 100:.0f}%)"
        )
    if any(abs(s.cp.max() - 1.0) > 0.05 for s in sols):
        res.issues.append("ponto de estagnação mal resolvido (Cp máx longe de 1)")

    if executable is None:
        return res
    try:
        data = run_xfoil_inviscid(foil, executable, alphas)
    except (PolarParseError, OSError, subprocess.TimeoutExpired) as exc:
        res.issues.append(f"XFOIL invíscido não rodou: {exc}")
        return res
    xa = np.asarray(data["alpha"], float)
    pairs = [(i, int(np.argmin(np.abs(xa - a)))) for i, a in enumerate(alphas)
             if np.min(np.abs(xa - a)) < 1e-3] if xa.size else []
    if len(pairs) < 2:
        res.issues.append("XFOIL invíscido não convergiu nos ângulos de verificação")
        return res
    pi_ = np.array([p[0] for p in pairs])
    xi_ = np.array([p[1] for p in pairs])
    a = np.asarray(alphas, float)[pi_]
    pcl = np.asarray(res.panel_cl)[pi_]
    xcl = np.asarray(data["CL"], float)[xi_]
    pcm = np.asarray(res.panel_cm)[pi_]
    xcm = np.asarray(data["CM"], float)[xi_]
    res.xfoil_cl = xcl.tolist()
    res.xfoil_cm = xcm.tolist()
    res.cl_rms = float(np.sqrt(np.mean((pcl - xcl) ** 2)))
    sp = np.polyfit(a, pcl, 1)[0]
    sx = np.polyfit(a, xcl, 1)[0]
    res.slope_ratio = float(sx / sp) if abs(sp) > 1e-9 else float("nan")
    finite_cm = np.isfinite(xcm)
    res.cm_diff = float(np.max(np.abs(pcm[finite_cm] - xcm[finite_cm]))) if finite_cm.any() else float("nan")
    if res.cl_rms > MAX_CL_RMS:
        res.issues.append(f"CL difere do XFOIL invíscido (rms {res.cl_rms:.3f})")
    if np.isfinite(res.slope_ratio) and abs(res.slope_ratio - 1) > MAX_SLOPE_DEVIATION:
        res.issues.append(f"dCL/dα difere {abs(res.slope_ratio - 1) * 100:.0f}% do XFOIL")
    if np.isfinite(res.cm_diff) and res.cm_diff > MAX_CM_DIFF:
        res.issues.append(f"CM difere do XFOIL em até {res.cm_diff:.3f}")
    return res


def crosscheck_folder(
    airfoils: Sequence[Airfoil], executable: Optional[Path | str] = None,
    progress: Callable[[int, int, str], None] = lambda *_: None,
) -> List[CrossCheck]:
    """Verifica uma lista de perfis; os com problema vêm primeiro."""
    out: List[CrossCheck] = []
    for k, foil in enumerate(airfoils, start=1):
        out.append(crosscheck_airfoil(foil, executable))
        progress(k, len(airfoils), foil.name)
    out.sort(key=lambda r: (r.ok, r.name))
    return out

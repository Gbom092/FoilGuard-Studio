"""Pós-processamento dos casos do OpenFOAM para o relatório de CFD.

Tudo é lido dos arquivos do caso (campos ASCII, ``wall_geometry.npz`` e
logs), sem function objects, que abortam no OpenFOAM v1912 do Ubuntu:

* distribuições na parede: Cp, Cf (com sinal), y⁺ e intermitência;
* transição (intermitência γ) e bolha de separação laminar (sinal de Cf);
* histórico de resíduos e do número de Courant lidos do log;
* Tu medida no escoamento livre, na linha de estagnação a montante.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Geometria
# --------------------------------------------------------------------------- #


def load_geometry(case: Path) -> Dict[str, np.ndarray]:
    """``wall_geometry.npz`` do caso mais os centros de todas as células."""
    geo = dict(np.load(Path(case) / "constant" / "wall_geometry.npz"))
    nodes = geo["nodes"]
    c = 0.25 * (nodes[:-1, :-1] + nodes[1:, :-1] + nodes[1:, 1:] + nodes[:-1, 1:])
    # Células numeradas j*ni + i (j da parede para fora).
    geo["cell_centres"] = np.transpose(c, (1, 0, 2)).reshape(-1, 2)
    return geo


def _internal(path: Path) -> np.ndarray:
    from flow.openfoam import _read_internal_field

    return _read_internal_field(path)


# --------------------------------------------------------------------------- #
# Distribuições na parede
# --------------------------------------------------------------------------- #


def wall_arrays(case: Path, time_dir: Path) -> Dict[str, np.ndarray]:
    """``p`` e tensão de cisalhamento (vetor) nas faces da parede num instante."""
    geo = np.load(Path(case) / "constant" / "wall_geometry.npz")
    cell, mid, nrm, centre = geo["cell"], geo["mid"], geo["normal"], geo["centre"]
    from flow.openfoam import cell_field

    p = cell_field(case, Path(time_dir).name, "p")
    U = cell_field(case, Path(time_dir).name, "U")[:, :2]
    area = np.linalg.norm(nrm, axis=1)
    n_hat = nrm / area[:, None]
    u_c = U[cell]
    u_t = u_c - np.sum(u_c * n_hat, axis=1)[:, None] * n_hat
    dist = np.abs(np.sum((centre - mid) * n_hat, axis=1))
    return {"p": p[cell], "ut": u_t, "dist": dist}


def time_dirs(case: Path) -> List[Path]:
    """Instantes gravados (> 0) com ``p`` e ``U``, em ordem."""
    out = []
    for d in Path(case).iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if t > 0 and (d / "p").is_file() and (d / "U").is_file():
            out.append((t, d))
    return [d for _t, d in sorted(out)]


def mean_wall_arrays(case: Path) -> Optional[Dict[str, np.ndarray]]:
    """Média de ``p``, atrito e γ junto à parede nos instantes guardados.

    No permanente o OpenFOAM guarda os instantes da janela da média
    (``purgeWrite``); a média deles tira a oscilação residual do SIMPLE das
    distribuições, como a média de CL e CD tira dos coeficientes.
    """
    dirs = time_dirs(case)
    acc: Optional[Dict[str, np.ndarray]] = None
    n = 0
    for d in dirs:
        try:
            arr = wall_arrays(case, d)
            if (d / "gammaInt").is_file():
                arr["gamma"] = near_wall_max(case, _internal(d / "gammaInt"))
        except (ValueError, OSError):
            continue
        if acc is None:
            acc = {k: v.astype(float).copy() for k, v in arr.items()}
        else:
            if set(arr) != set(acc):
                continue
            for k in acc:
                acc[k] += arr[k]
        n += 1
    if acc is None:
        return None
    out = {k: v / n for k, v in acc.items()}
    out["n"] = n
    out["times"] = [d.name for d in dirs]
    return out


def wall_distribution(case: Path, reynolds: float, time_dir: Optional[Path] = None,
                      arrays: Optional[Dict[str, np.ndarray]] = None,
                      gamma: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Cp, Cf, y⁺ e intermitência ao longo do perfil.

    ``Cf`` tem sinal: positivo quando o atrito aponta do bordo de ataque para
    o de fuga em cada face (escoamento colado), negativo na recirculação.
    ``y⁺`` é o do centro da 1ª célula (convenção do OpenFOAM).

    Returns:
        Arrays por face da parede (ordem: BF inferior → BA → BF superior) e
        ``upper`` (máscara do extradorso).
    """
    case = Path(case)
    geo = np.load(case / "constant" / "wall_geometry.npz")
    mid, nrm = geo["mid"], geo["normal"]
    if arrays is None:
        if time_dir is None:
            from flow.openfoam import latest_time_dir

            time_dir = latest_time_dir(case)
        arrays = wall_arrays(case, time_dir)
    nu = 1.0 / reynolds
    n_hat = nrm / np.linalg.norm(nrm, axis=1)[:, None]
    tau = nu * arrays["ut"] / arrays["dist"][:, None]
    # Tangente unitária do BA para o BF em cada face.
    i_le = int(np.argmin(mid[:, 0]))
    t_hat = np.column_stack([-n_hat[:, 1], n_hat[:, 0]])       # sentido do percurso (BF inf → BA → BF sup)
    upper = np.zeros(len(mid), bool)
    upper[i_le:] = True
    t_hat[~upper] *= -1.0                                       # no intradorso o percurso vai BF → BA
    tau_s = np.sum(tau * t_hat, axis=1)
    u_tau = np.sqrt(np.linalg.norm(tau, axis=1))
    yplus = u_tau * arrays["dist"] / nu
    out = {"x": mid[:, 0], "y": mid[:, 1], "cp": 2.0 * arrays["p"], "cf": 2.0 * tau_s,
           "yplus": yplus, "upper": upper}
    if gamma is not None:
        out["gamma"] = gamma
    elif time_dir is not None and (Path(time_dir) / "gammaInt").is_file():
        try:
            out["gamma"] = near_wall_max(case, _internal(Path(time_dir) / "gammaInt"))
        except (ValueError, OSError):
            pass
    return out


def near_wall_max(case: Path, field: np.ndarray, height: float = 0.004) -> np.ndarray:
    """Máximo de um campo nas células até ``height`` cordas da parede, por face."""
    geo = np.load(Path(case) / "constant" / "wall_geometry.npz")
    nodes = geo["nodes"]
    ni = int(geo["ni"])
    n_lw, i_te_up = int(geo["n_lw"]), int(geo["i_te_up"])
    cols = np.arange(n_lw, i_te_up)
    # Distância na normal à face da parede (a distância até o nó do canto
    # passava de ``height`` já na 1ª célula em malhas com células longas).
    mid = 0.5 * (nodes[cols, 0] + nodes[cols + 1, 0])
    edge = nodes[cols + 1, 0] - nodes[cols, 0]
    n_hat = np.column_stack([edge[:, 1], -edge[:, 0]])
    n_hat /= np.maximum(np.linalg.norm(n_hat, axis=1), 1e-30)[:, None]
    out = np.zeros(len(cols))
    nj = nodes.shape[1] - 1
    for j in range(nj):
        cen = 0.25 * (nodes[cols, j] + nodes[cols + 1, j] + nodes[cols, j + 1] + nodes[cols + 1, j + 1])
        d = np.abs(np.sum((cen - mid) * n_hat, axis=1))
        inside = d <= height
        if not np.any(inside):
            break
        vals = field[j * ni + cols]
        out = np.where(inside, np.maximum(out, vals), out)
    return out


def _side(dist: Dict[str, np.ndarray], upper: bool) -> Dict[str, np.ndarray]:
    m = dist["upper"] if upper else ~dist["upper"]
    order = np.argsort(dist["x"][m])
    return {k: np.asarray(v)[m][order] for k, v in dist.items() if k != "upper"}


def transition_and_bubbles(dist: Dict[str, np.ndarray], gamma_threshold: float = 0.5,
                           x_min: float = 0.005) -> Dict[str, Dict[str, object]]:
    """Transição e bolhas de separação em cada face.

    * ``xtr_gamma``: primeira posição (a partir de ``x_min``) em que a
      intermitência junto à parede passa de ``gamma_threshold``;
    * ``separations``: pares ``(x_sep, x_reat)`` onde ``Cf`` troca de sinal
      (``x_reat`` = nan se não recola antes do bordo de fuga);
    * ``xtr_cf``: mínimo de Cf antes da subida (início físico da transição
      quando não há bolha).
    """
    out: Dict[str, Dict[str, object]] = {}
    for name, up in (("extradorso", True), ("intradorso", False)):
        s = _side(dist, up)
        x, cf = s["x"], s["cf"]
        info: Dict[str, object] = {"xtr_gamma": float("nan"), "separations": [],
                                   "xtr_cf": float("nan"), "bubble_length": 0.0}
        if "gamma" in s:
            g = s["gamma"]
            ok = np.where((x > x_min) & (g > gamma_threshold))[0]
            # Ignora o γ = 1 de fora da camada limite logo no bordo de ataque:
            # exige que antes tenha havido trecho laminar (γ baixo).
            low = np.where((x > x_min) & (g < 0.5 * gamma_threshold))[0]
            if len(low):
                ok = ok[ok > low[0]]
                if len(ok):
                    info["xtr_gamma"] = float(x[ok[0]])
        sign = np.sign(cf)
        seps: List[Tuple[float, float]] = []
        k = 0
        valid = x > x_min
        while k < len(x) - 1:
            if valid[k] and sign[k] > 0 and sign[k + 1] < 0:
                xs = _zero(x[k], x[k + 1], cf[k], cf[k + 1])
                r = k + 1
                while r < len(x) - 1 and not (sign[r] < 0 and sign[r + 1] > 0):
                    r += 1
                xr = _zero(x[r], x[r + 1], cf[r], cf[r + 1]) if r < len(x) - 1 else float("nan")
                if not math.isfinite(xr) or xr - xs > 0.002:
                    seps.append((xs, xr))
                k = r + 1
            else:
                k += 1
        info["separations"] = seps
        info["bubble_length"] = float(sum((b - a) for a, b in seps if math.isfinite(b)))
        # Transição pelo atrito: mínimo de Cf (suavizado) seguido da subida
        # turbulenta, que numa bolha laminar fica perto do recolamento e
        # coincide com a transição do e^N do XFOIL.
        rise = np.where(valid & (x < 0.98))[0]
        if len(rise) > 7:
            k = 5
            sm = np.convolve(cf[rise], np.ones(k) / k, mode="same")
            j = int(np.argmin(sm[k:-k])) + k
            after = sm[j:]
            if len(after) > 3 and after.max() - sm[j] > 0.3 * max(abs(sm[k:j + 1]).max(), 1e-6):
                info["xtr_cf"] = float(x[rise[j]])
        out[name] = info
    return out


def _zero(x0: float, x1: float, f0: float, f1: float) -> float:
    if f1 == f0:
        return float(0.5 * (x0 + x1))
    return float(x0 - f0 * (x1 - x0) / (f1 - f0))


def yplus_summary(dist: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Máximo, média e percentil 95 do y⁺ (centro da 1ª célula)."""
    y = np.asarray(dist["yplus"])
    y = y[np.isfinite(y)]
    if not len(y):
        return {"max": float("nan"), "mean": float("nan"), "p95": float("nan"), "x_max": float("nan")}
    k = int(np.nanargmax(dist["yplus"]))
    return {"max": float(y.max()), "mean": float(y.mean()), "p95": float(np.percentile(y, 95)),
            "x_max": float(dist["x"][k]), "frac_above_1": float(np.mean(y > 1.0))}


# --------------------------------------------------------------------------- #
# Logs: resíduos e Courant
# --------------------------------------------------------------------------- #

_RES = re.compile(r"Solving for (\w+), Initial residual = ([-\d.eE+]+)")
_CO = re.compile(r"Courant Number mean: ([-\d.eE+]+) max: ([-\d.eE+]+)")


def residual_history(log: Path) -> Dict[str, np.ndarray]:
    """Resíduo inicial escalado de cada campo por iteração (ou passo de tempo).

    O OpenFOAM normaliza o resíduo pela magnitude da solução, então esses
    valores já são os resíduos escalados. No PIMPLE fica o maior dos
    correctores do passo.
    """
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        return {}
    times: List[float] = []
    rows: List[Dict[str, float]] = []
    cur: Optional[Dict[str, float]] = None
    for line in text.splitlines():
        if line.startswith("Time = "):
            try:
                times.append(float(line.split("=")[1]))
            except ValueError:
                continue
            cur = {}
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = _RES.search(line)
        if m:
            try:
                v = float(m.group(2))
            except ValueError:
                continue
            f = m.group(1)
            cur[f] = max(cur.get(f, 0.0), v)
    if not rows:
        return {}
    # A última iteração pode estar pela metade.
    if len(rows) > 1 and len(rows[-1]) < len(rows[-2]):
        rows, times = rows[:-1], times[:-1]
    fields = sorted({f for r in rows for f in r})
    out = {"Time": np.asarray(times)}
    for f in fields:
        out[f] = np.asarray([r.get(f, np.nan) for r in rows])
    return out


def courant_history(log: Path) -> Dict[str, np.ndarray]:
    """``Courant Number mean/max`` por passo de tempo (só no pimpleFoam)."""
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        return {}
    vals = [(float(a), float(b)) for a, b in _CO.findall(text)]
    if not vals:
        return {}
    arr = np.asarray(vals)
    return {"mean": arr[:, 0], "max": arr[:, 1]}


# --------------------------------------------------------------------------- #
# Turbulência no escoamento livre
# --------------------------------------------------------------------------- #


def stagnation_line_tu(case: Path, time_dir: Path, alpha_deg: float,
                       radius: float) -> Dict[str, np.ndarray]:
    """Tu ao longo da linha de estagnação, da entrada até o bordo de ataque.

    Pega a célula mais próxima de pontos sobre a reta que chega ao bordo de
    ataque na direção do escoamento livre.
    """
    geo = load_geometry(case)
    cen = geo["cell_centres"]
    k = _internal(Path(time_dir) / "k")
    a = math.radians(alpha_deg)
    d = np.array([math.cos(a), math.sin(a)])
    s = np.concatenate([np.geomspace(radius - 1.0, 0.5, 30), [0.25, 0.1]])
    pts = -s[:, None] * d[None, :]                     # pontos a montante do BA
    from scipy.spatial import cKDTree

    tree = cKDTree(cen)
    _, idx = tree.query(pts)
    tu = np.sqrt(np.maximum(k[idx], 0.0) / 1.5)
    return {"distance": s, "tu": tu}


# --------------------------------------------------------------------------- #
# Monitores
# --------------------------------------------------------------------------- #


def write_monitors(path: Path, rows: Sequence[Sequence[float]],
                   header: Sequence[str] = ("iteracao", "CL", "CD", "CM")) -> None:
    """Grava o histórico dos monitores físicos em CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.8g}" for v in r])


def read_monitors(path: Path) -> Dict[str, np.ndarray]:
    """Lê um CSV de monitores (vazio se não existir)."""
    try:
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
    except OSError:
        return {}
    if len(rows) < 2:
        return {}
    head = rows[0]
    data = np.asarray([[float(v) for v in r] for r in rows[1:] if r], float)
    return {h: data[:, i] for i, h in enumerate(head)}


def monitor_stability(values: np.ndarray, window: int) -> Dict[str, float]:
    """Variação da média entre as duas últimas janelas e oscilação na última.

    Returns:
        ``mean``, ``std`` (última janela), ``delta_rel`` (|média nova − antiga|
        / |média nova|) e ``amplitude`` (pico a pico / 2 na última janela).
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"mean": float(v[-1]) if len(v) else float("nan"), "std": float("nan"),
                "delta_rel": float("nan"), "amplitude": float("nan")}
    w = max(min(int(window), len(v) // 2), 1)
    new, old = v[-w:], v[-2 * w:-w]
    m = float(new.mean())
    return {"mean": m, "std": float(new.std()),
            "delta_rel": float(abs(m - old.mean()) / max(abs(m), 1e-12)) if len(old) else float("nan"),
            "amplitude": float(0.5 * (new.max() - new.min()))}


def strouhal(time: np.ndarray, signal: np.ndarray) -> float:
    """Frequência reduzida da oscilação dominante, ``f·c/U`` (Strouhal na corda)."""
    t = np.asarray(time, float)
    y = np.asarray(signal, float)
    if len(t) < 16:
        return float("nan")
    tt = np.linspace(t[0], t[-1], len(t))
    yy = np.interp(tt, t, y) - np.mean(y)
    spec = np.abs(np.fft.rfft(yy * np.hanning(len(yy))))
    freq = np.fft.rfftfreq(len(yy), tt[1] - tt[0])
    if len(spec) < 3:
        return float("nan")
    k = 1 + int(np.argmax(spec[1:]))
    return float(freq[k])

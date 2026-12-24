r"""Calibração da previsão com o registro de um voo real.

O que o registro mede
---------------------

A cada instante o voo dá a energia que a aeronave ganha ou perde:

.. math:: \frac{T - D}{W} = \frac{\dot h}{V} + \frac{\dot V}{g}

Com a polar e a tração previstas, sobram dois erros a achar: um arrasto a mais
:math:`\Delta C_{D0}` e um fator de tração :math:`k_T`. São lineares na equação

.. math:: W\left(\frac{\dot h}{V} + \frac{\dot V}{g}\right) + q S\, C_D(C_L)
          = k_T\, \tau\, T(V) - q S\, \Delta C_{D0}

e saem por mínimos quadrados robustos sobre o voo inteiro. O trecho sem motor
mede o arrasto; o trecho com motor mede a tração. Sem um dos dois, só o outro é
ajustado (os dois juntos seriam uma conta indeterminada).

O :math:`C_L` de cada instante vem da força que sustenta a trajetória,
:math:`L = W(\cos\gamma + V\dot\gamma/g)/\cos\phi`.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

G = 9.80665


class FlightLogError(ValueError):
    """Registro ilegível ou sem as colunas necessárias."""


#: Nomes aceitos por grandeza, já sem acento, espaço nem unidade.
ALIASES: Dict[str, Tuple[str, ...]] = {
    "t": ("t", "tempo", "time", "timestamp", "timeus", "timems", "segundos", "elapsed", "flighttime"),
    "v": ("airspeed", "aspd", "ias", "tas", "velocidade", "velocidadedoar", "velar", "arspd", "v", "speed"),
    "gs": ("gspd", "groundspeed", "gpsspeed", "gspeed", "velocidadegps", "spd"),
    "h": ("altitude", "alt", "h", "altura", "baroalt", "relalt", "altitudebaro", "galt"),
    "pitch": ("pitch", "ptch", "theta", "arfagem"),
    "roll": ("roll", "phi", "rolamento", "inclinacao", "bank"),
    "throttle": ("throttle", "thr", "manete", "throttlepct", "motor", "gas", "thrpct", "tho"),
}
_ACCENTS = str.maketrans("áàâãéêíóôõúç", "aaaaeeiooouc")


@dataclass
class FlightLog:
    """Registro num relógio uniforme, em SI e graus."""

    t: np.ndarray
    v: np.ndarray
    h: np.ndarray
    roll: Optional[np.ndarray] = None
    pitch: Optional[np.ndarray] = None
    throttle: Optional[np.ndarray] = None      # 0 a 1
    ground_speed: bool = False
    source: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])


# --------------------------------------------------------------------------- #
# Leitura
# --------------------------------------------------------------------------- #


def _split_unit(name: str) -> Tuple[str, str]:
    """``'ASpd(kmh)'`` -> ``('aspd', 'kmh')``."""
    text = name.strip().strip('"').lower().translate(_ACCENTS)
    unit = ""
    m = re.search(r"[\(\[]([^\)\]]*)[\)\]]", text)
    if m:
        unit, text = m.group(1).strip(), text[: m.start()] + text[m.end():]
    else:
        m = re.search(r"_(kmh|km/h|ms|m/s|kts|knots|rad|deg|ft|us|s|m|pct)$", text)
        if m:
            unit, text = m.group(1), text[: m.start()]
    return re.sub(r"[^a-z0-9]", "", text), unit.replace(" ", "").replace("²", "2")


def _to_si(kind: str, unit: str, x: np.ndarray, name: str) -> np.ndarray:
    if kind in ("v", "gs"):
        return x * {"kmh": 1 / 3.6, "km/h": 1 / 3.6, "kts": 0.514444, "kn": 0.514444, "knots": 0.514444,
                    "mph": 0.44704}.get(unit, 1.0)
    if kind == "h":
        return x * {"ft": 0.3048, "cm": 0.01, "mm": 0.001}.get(unit, 1.0)
    if kind in ("pitch", "roll"):
        return np.degrees(x) if unit == "rad" else x
    if kind == "t":
        if unit == "us" or name == "timeus":
            return x * 1e-6
        return x * 1e-3 if unit == "ms" or name == "timems" else x
    return x


def _clock(text: str) -> float:
    """``hh:mm:ss.sss`` em segundos."""
    parts = [float(p) for p in text.strip().split(":")]
    return sum(p * 60 ** k for k, p in enumerate(reversed(parts)))


def _number(text: str, comma: bool) -> float:
    s = text.strip().strip('"')
    if not s:
        return math.nan
    try:
        if ":" in s:
            return _clock(s)
        return float(s.replace(",", ".") if comma else s)
    except ValueError:
        return math.nan


def read_table(path: Path | str) -> Dict[str, np.ndarray]:
    """CSV com cabeçalho: OpenTX/EdgeTX, planilha ou qualquer telemetria."""
    raw = Path(path).read_text("utf-8-sig", errors="replace")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 5:
        raise FlightLogError(f"{Path(path).name}: arquivo sem dados.")
    delim = max(";\t,", key=lambda d: (lines[0].count(d), d == ";"))
    rows = list(csv.reader(lines, delimiter=delim))
    comma = delim != ","
    found: Dict[str, Tuple[int, int, str, str]] = {}
    for j, head in enumerate(rows[0]):
        name, unit = _split_unit(head)
        for kind, names in ALIASES.items():
            if name in names and (kind not in found or names.index(name) < found[kind][1]):
                found[kind] = (j, names.index(name), unit, name)
    if "t" not in found:
        raise FlightLogError(f"{Path(path).name}: não achei a coluna de tempo. Colunas: {', '.join(rows[0])}.")
    out = {}
    for kind, (j, _rank, unit, name) in found.items():
        x = np.array([_number(r[j], comma) if j < len(r) else math.nan for r in rows[1:]], float)
        out[kind] = _to_si(kind, unit, x, name)
    return out


def read_ardupilot(path: Path | str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """``.log`` de texto do ArduPilot (DataFlash): ``{grandeza: (t, valor)}``."""
    want = {("ARSP", "airspeed"): "v", ("CTUN", "aspd"): "v2", ("GPS", "spd"): "gs", ("BARO", "alt"): "h",
            ("ATT", "roll"): "roll", ("ATT", "pitch"): "pitch", ("CTUN", "tho"): "throttle",
            ("CTUN", "throut"): "throttle"}
    fmt: Dict[str, List[str]] = {}
    data: Dict[str, list] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = [q.strip() for q in line.split(",")]
            if p[0] == "FMT" and len(p) > 5:
                fmt[p[3]] = [q.lower() for q in p[5:]]
                continue
            cols = fmt.get(p[0])
            if not cols or "timeus" not in cols or len(p) < len(cols) + 1:
                continue
            for k, c in enumerate(cols):
                key = want.get((p[0], c))
                if key is None:
                    continue
                try:
                    data.setdefault(key, []).append((float(p[1 + cols.index("timeus")]) * 1e-6, float(p[1 + k])))
                except ValueError:
                    continue
    out = {k: (np.array(v)[:, 0], np.array(v)[:, 1]) for k, v in data.items() if len(v) > 4}
    if "v" not in out and "v2" in out:
        out["v"] = out["v2"]
    out.pop("v2", None)
    return out


def load_log(path: Path | str, dt: float = 0.1) -> FlightLog:
    """Lê o registro e o põe num relógio uniforme de passo ``dt``."""
    path = Path(path)
    if not path.is_file():
        raise FlightLogError(f"Arquivo não encontrado: {path}")
    if path.suffix.lower() in (".bin", ".tlog", ".ulg"):
        raise FlightLogError(f"{path.suffix} é binário. Converta antes: no Mission Planner, DataFlash Logs › Convert .Bin "
                             "to .Log.")
    head = path.open("rb").read(4000)
    if b"FMT," in head:
        series = read_ardupilot(path)
    else:
        table = read_table(path)
        t = table.pop("t")
        series = {k: (t, x) for k, x in table.items()}
    notes: List[str] = []
    speed = "v" if "v" in series else "gs" if "gs" in series else ""
    if not speed or "h" not in series:
        raise FlightLogError(f"{path.name}: preciso de velocidade e altitude. Achei só: {', '.join(series) or 'nada'}.")
    if speed == "gs":
        notes.append("Só há velocidade do GPS: o vento entra como erro. Voe em dia calmo ou nos dois sentidos.")

    def clean(k):
        t, x = series[k]
        ok = np.isfinite(t) & np.isfinite(x)
        t, x = t[ok], x[ok]
        order = np.argsort(t, kind="stable")
        t, x = t[order], x[order]
        keep = np.r_[True, np.diff(t) > 1e-9] if t.size else np.zeros(0, bool)
        return t[keep], x[keep]

    tv, v = clean(speed)
    th, h = clean("h")
    if tv.size < 10 or th.size < 10:
        raise FlightLogError(f"{path.name}: poucos pontos válidos de velocidade ou altitude.")
    t0, t1 = max(tv[0], th[0]), min(tv[-1], th[-1])
    if t1 - t0 < 5:
        raise FlightLogError(f"{path.name}: o registro tem menos de 5 s com velocidade e altitude.")
    t = np.arange(t0, t1, dt)
    rate = np.median(np.diff(tv))
    if rate > 0.6:
        notes.append(f"A velocidade foi gravada a cada {rate:.1f} s: aumente a taxa da telemetria para uma calibração "
                     "melhor.")

    def on(k):
        if k not in series:
            return None
        tk, x = clean(k)
        return np.interp(t, tk, x) if tk.size > 4 else None

    thr = on("throttle")
    if thr is not None:
        top = float(np.nanmax(np.abs(thr)))
        if top > 900:                       # PWM [µs]
            thr = (thr - 1000.0) / 1000.0
        elif np.nanmin(thr) < -20 and top > 100:  # canal do rádio, −1024 a 1024
            thr = (thr + 1024.0) / 2048.0
        elif top > 1.5:                     # por cento
            thr = thr / 100.0
        thr = np.clip(thr, 0.0, 1.0)
    return FlightLog(t - t0, np.interp(t, tv, v), np.interp(t, th, h), on("roll"), on("pitch"), thr, speed == "gs",
                     path.name, notes)


# --------------------------------------------------------------------------- #
# Ajuste
# --------------------------------------------------------------------------- #


def smooth(x: np.ndarray, dt: float, window_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(valor, derivada)`` por Savitzky-Golay de 2ª ordem."""
    from scipy.signal import savgol_filter

    n = max(int(round(window_s / dt)) | 1, 5)
    n = min(n, (x.size - 1) | 1 if x.size % 2 else x.size - 1)
    return savgol_filter(x, n, 2), savgol_filter(x, n, 2, deriv=1, delta=dt)


@dataclass
class FlightFit:
    """Resultado da calibração."""

    t: np.ndarray
    v: np.ndarray
    h: np.ndarray
    cl: np.ndarray
    cd: np.ndarray                      # CD medido (com a tração ajustada)
    cd_pred: np.ndarray
    used: np.ndarray
    excess: np.ndarray                  # (T − D)/W medido
    excess_pred: np.ndarray             # com a previsão
    excess_fit: np.ndarray              # com a previsão calibrada
    power: np.ndarray                   # manete usada
    dcd0: float = 0.0
    dcd0_sigma: float = math.nan
    k_thrust: float = 1.0
    k_sigma: float = math.nan
    fitted: Tuple[str, ...] = ()
    cl_top: float = math.nan            # maior CL sustentado por 0,3 s
    cl_max_pred: float = math.nan
    stalled: bool = False
    mass: float = 0.0
    errors: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    source: str = ""

    def summary(self) -> Dict[str, object]:
        def c(s):
            return s.replace(".", ",")

        out: Dict[str, object] = {"Registro": self.source, "Massa usada [kg]": round(self.mass, 3),
                                  "Tempo aproveitado [s]": round(float(np.sum(self.used)) * (self.t[1] - self.t[0]), 1)}
        if "cd0" in self.fitted:
            out["Arrasto a mais que o previsto (ΔCD0)"] = c(
                f"{self.dcd0:+.4f} ± {self.dcd0_sigma:.4f} ({100 * self.errors['arrasto']:+.0f} % do CD médio do voo)")
        else:
            out["Arrasto"] = "não ajustado: o registro não tem trecho sem motor"
        if "thrust" in self.fitted:
            out["Tração real / prevista"] = c(f"{self.k_thrust:.2f} ± {self.k_sigma:.2f}")
        else:
            out["Tração"] = "não ajustada: o registro não tem trecho com motor"
        rms = lambda e: float(np.sqrt(np.mean((e - self.excess)[self.used] ** 2)))  # noqa: E731
        out["Erro da subida prevista, V·(T−D)/W [m/s]"] = c(
            f"{rms(self.excess_pred) * float(np.mean(self.v[self.used])):.2f} antes, "
            f"{rms(self.excess_fit) * float(np.mean(self.v[self.used])):.2f} depois de calibrar")
        out["Maior CL sustentado no voo"] = c(f"{self.cl_top:.2f}" + (
            f" (CLmax previsto {self.cl_max_pred:.2f})" if math.isfinite(self.cl_max_pred) else ""))
        return out


def fit_flight(log: FlightLog, mass: float, area: float, density: Callable[[np.ndarray], np.ndarray],
               cd_of: Callable[[np.ndarray], np.ndarray], thrust: Optional[Callable[[np.ndarray], np.ndarray]],
               cl_max: float = math.nan, indicated: bool = True, motor: str = "registro", window_s: float = 1.0,
               v_min: float = 0.0, t_range: Tuple[float, float] = (0.0, 0.0), stalled: bool = False) -> FlightFit:
    """Ajusta ``ΔCD0`` e ``k_T`` ao registro.

    Args:
        density: ``altura acima do início [m] -> ρ``.
        cd_of: CD previsto em função do CL.
        thrust: Tração prevista com manete cheia, ``V -> N``.
        indicated: A velocidade é a indicada (pitot); falso para verdadeira.
        motor: ``registro`` (coluna de manete), ``cheio`` ou ``desligado``.
        t_range: Trecho do registro a usar [s]; zeros usam tudo.
    """
    dt, w = log.dt, mass * G
    h, hd = smooth(log.h, dt, window_s)
    rho = np.asarray(density(h - float(np.min(h))), float)
    raw = np.asarray(log.v, float)
    if indicated and not log.ground_speed:
        raw = raw * np.sqrt(1.225 / rho)
    v, vd = smooth(raw, dt, window_s)
    v = np.maximum(v, 0.1)
    gamma = np.arcsin(np.clip(hd / v, -0.95, 0.95))
    _g, gd = smooth(gamma, dt, window_s)
    phi = np.radians(smooth(log.roll, dt, window_s)[0]) if log.roll is not None else np.zeros_like(v)
    q = 0.5 * rho * v * v
    cl = w * (np.cos(gamma) + v * gd / G) / np.maximum(np.cos(phi), 0.2) / (q * area)
    warnings = list(log.notes)
    if log.roll is None:
        warnings.append("Sem a inclinação (roll) no registro, curvas contam como voo reto: prefira trechos retos.")

    if motor == "desligado":
        tau = np.zeros_like(v)
    elif motor == "cheio" or log.throttle is None:
        tau = np.ones_like(v)
        if motor == "registro":
            warnings.append("O registro não tem a manete: tomei motor cheio o tempo todo. Se houve planeio, separe o "
                            "trecho e diga que o motor estava desligado.")
    else:
        tau = smooth(log.throttle, dt, window_s)[0].clip(0.0, 1.0)
    avail = np.asarray(thrust(v), float) if thrust is not None else np.zeros_like(v)

    # Em voo, longe do solo e do estol, e sem manobra brusca.
    floor = float(np.min(h)) + max(2.0, 0.05 * float(np.ptp(h)))
    top = cl_max if math.isfinite(cl_max) else 3.0
    used = (v > max(v_min, 3.0)) & (h > floor) & (np.abs(np.degrees(phi)) < 50) & (cl > 0.05) & (cl < 0.95 * top)
    used &= np.abs(vd) < 4.0
    if t_range[1] > t_range[0]:
        used &= (log.t >= t_range[0]) & (log.t <= t_range[1])
    edge = int(round(0.5 * window_s / dt))
    used[:edge] = used[-edge or None:] = False
    if np.sum(used) * dt < 4.0:
        raise FlightLogError("Sobraram menos de 4 s de voo aproveitáveis. Confira as unidades, a massa e o trecho escolhido.")

    excess = hd / v + vd / G
    cd_pred = np.asarray(cd_of(np.clip(cl, 0.0, top)), float)
    y = (w * excess + q * area * cd_pred)[used]
    cols, names = [], []
    on, off = used & (tau > 0.2), used & (tau < 0.08)
    if np.sum(off) * dt >= 3.0 or (np.sum(on) * dt >= 3.0 and np.ptp(tau[used]) > 0.35):
        cols.append(-(q * area)[used])
        names.append("cd0")
    if thrust is not None and np.sum(on) * dt >= 3.0:
        cols.append((tau * avail)[used])
        names.append("thrust")
    if names == ["thrust"]:
        warnings.append("Todo o voo foi com motor: dá para corrigir a tração, supondo o arrasto previsto certo. Um planeio "
                        "com motor desligado de uns 10 s separa os dois.")
    elif names == ["cd0"]:
        warnings.append("Todo o voo foi sem motor: o arrasto foi medido, a tração não.")
    elif not names:
        raise FlightLogError("O registro não separa arrasto de tração. Inclua um planeio com motor desligado de uns 10 s.")
    if "thrust" not in names:
        y = y - (tau * avail)[used]

    def solve(rows, weight):
        A = np.column_stack([c[rows] for c in cols]) * weight[:, None]
        return np.linalg.lstsq(A, y[rows] * weight, rcond=None)[0]

    every = np.arange(y.size)
    weight = np.ones(y.size)
    x = solve(every, weight)
    for _ in range(15):                     # Huber: rajada e telemetria falha pesam menos
        r = y - np.column_stack(cols) @ x
        s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-9
        weight = np.sqrt(np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-12)))
        x = solve(every, weight)
    # Incerteza por reamostragem em blocos de 2 s (amostras vizinhas não são independentes).
    size = max(int(round(2.0 / dt)), 1)
    blocks = [every[i:i + size] for i in range(0, y.size, size)]
    rng = np.random.default_rng(7)
    boot = []
    for _ in range(200):
        rows = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        boot.append(solve(rows, weight[rows]))
    sigma = np.std(np.array(boot), axis=0)
    val = dict(zip(names, x))
    err = dict(zip(names, sigma))
    dcd0, k = float(val.get("cd0", 0.0)), float(val.get("thrust", 1.0))
    if "cd0" in err and err["cd0"] > 0.01:
        warnings.append(f"O arrasto ficou com incerteza de ±{err['cd0']:.3f}: junte mais planeios antes de aplicar.")
    if "thrust" in val and not 0.5 <= k <= 1.4:
        warnings.append(f"Tração real / prevista de {k:.2f} é um desvio grande: confira massa, manete e o motor "
                        "configurado em Decolagem.")
    drag = k * tau * avail - w * excess
    cd = drag / (q * area)
    n = max(int(round(0.3 / dt)), 1)
    flying = (h > floor) & (v > 3.0)
    held = np.array([np.min(cl[i:i + n]) if np.all(flying[i:i + n]) else -9.0 for i in range(cl.size - n)])
    cl_top = float(np.max(held)) if held.size else math.nan
    mean_cd = float(np.mean((cd_pred)[used]))
    errors = {}
    if "cd0" in names:
        errors["arrasto"] = dcd0 / mean_cd
    if "thrust" in names:
        errors["tração"] = k - 1.0
    if stalled and math.isfinite(cl_max):
        errors["CLmax"] = cl_top / cl_max - 1.0
    elif math.isfinite(cl_max) and cl_top > 1.03 * cl_max:
        warnings.append(f"O voo sustentou CL de {cl_top:.2f}, acima do CLmax previsto ({cl_max:.2f}): a massa, a velocidade "
                        "ou a correção do CLmax está errada.")
    fit = (k * tau * avail - q * area * (cd_pred + dcd0)) / w
    pred = (tau * avail - q * area * cd_pred) / w
    return FlightFit(log.t, v, h, cl, cd, cd_pred, used, excess, pred, fit, tau, dcd0, float(err.get("cd0", math.nan)), k,
                     float(err.get("thrust", math.nan)), tuple(names), cl_top, cl_max, stalled, mass, errors, warnings,
                     log.source)


def figures(fit: FlightFit, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 7), dpi=130, layout="constrained")
    ax = fig.subplots(2, 2)
    u = fit.used
    a = ax[0, 0]
    a.plot(fit.t, fit.v, color="#0072B2", label="V verdadeira [m/s]")
    a.fill_between(fit.t, 0, fit.v, where=u, color="#0072B2", alpha=0.12, label="trecho usado")
    b = a.twinx()
    b.plot(fit.t, fit.h, color="#D55E00", label="altitude [m]")
    a.set(xlabel="tempo [s]", ylabel="V [m/s]")
    b.set_ylabel("altitude [m]")
    a.set_title("O voo", fontsize=10)
    lines = a.get_legend_handles_labels()
    more = b.get_legend_handles_labels()
    a.legend(lines[0] + more[0], lines[1] + more[1], fontsize=7)
    a = ax[0, 1]
    glide = u & (fit.power < 0.08)
    powered = u & ~glide
    a.plot(fit.cd[powered], fit.cl[powered], ".", ms=3, color="#E69F00", alpha=0.5, label="voo, com motor")
    a.plot(fit.cd[glide], fit.cl[glide], ".", ms=3, color="#0072B2", alpha=0.6, label="voo, planeio")
    o = np.argsort(fit.cl[u])
    a.plot(fit.cd_pred[u][o], fit.cl[u][o], color="#222222", lw=1.6, label="previsto")
    if "cd0" in fit.fitted:
        a.plot(fit.cd_pred[u][o] + fit.dcd0, fit.cl[u][o], color="#CC79A7", lw=1.6, ls="--", label="calibrado")
    lo, hi = np.percentile(fit.cd[u], [2, 98])
    a.set_xlim(max(0.0, lo - 0.3 * (hi - lo)), hi + 0.3 * (hi - lo))
    a.set(xlabel="CD", ylabel="CL")
    a.set_title("Polar de arrasto", fontsize=10)
    a.legend(fontsize=7)
    a = ax[1, 0]
    nan = np.where(u, 1.0, np.nan)
    a.plot(fit.t, fit.excess * fit.v * nan, color="#0072B2", lw=1.6, label="medida")
    a.plot(fit.t, fit.excess_pred * fit.v * nan, color="#222222", lw=1.1, ls=":", label="prevista")
    a.plot(fit.t, fit.excess_fit * fit.v * nan, color="#D55E00", lw=1.2, ls="--", label="calibrada")
    a.set(xlabel="tempo [s]", ylabel="V·(T−D)/W [m/s]")
    a.set_title("Razão de subida pela energia", fontsize=10)
    a.legend(fontsize=7)
    a = ax[1, 1]
    a.plot(fit.t, np.where((fit.v > 3) & (fit.cl < 4), fit.cl, np.nan), color="#009E73", label="CL no voo")
    if math.isfinite(fit.cl_max_pred):
        a.axhline(fit.cl_max_pred, color="#D55E00", ls="--", label="CLmax previsto")
        a.set_ylim(0, 1.4 * fit.cl_max_pred)
    a.set(xlabel="tempo [s]", ylabel="CL")
    a.set_title("CL sustentado", fontsize=10)
    a.legend(fontsize=7)
    for k in ax.flat:
        k.grid(alpha=0.3)
    p = out / "voo_real.png"
    fig.savefig(p)
    return [p]


def template_rows() -> List[Sequence[str]]:
    """Modelo de CSV com as colunas que o programa lê."""
    return [("tempo (s)", "airspeed (m/s)", "altitude (m)", "roll (deg)", "pitch (deg)", "throttle (%)"),
            ("0.0", "0.0", "0.0", "0", "0", "100"), ("0.1", "0.8", "0.0", "0", "0", "100")]

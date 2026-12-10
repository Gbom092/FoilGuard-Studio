"""Varredura de ângulo de ataque no túnel LBM, um processo por dispositivo.

Cada GPU (ou a CPU) roda um α inteiro por vez, sem dividir a simulação entre
placas: os dados ficam na memória de cada placa e só CL, CD e o progresso
voltam ao processo principal. Por isso placas ligadas por PCIe x1 rendem
quase o mesmo que em x16.

Os ângulos ficam numa fila única: o dispositivo que termina pega o próximo.
A placa mais rápida faz mais pontos e a polar não espera a mais lenta.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

#: Malha padrão da varredura (mesmas chaves de ``LBMSolver``/aba 6).
DEFAULT_SPEC: Dict[str, Any] = {
    "mesh": "rapida", "nx": 320, "collision": "bgk", "sgs": "auto", "interpolated": True,
}


@dataclass
class SweepPoint:
    """Resultado de um ângulo."""

    alpha: float
    device: str = ""
    cl: float = float("nan")
    cd: float = float("nan")
    cl_amplitude: float = float("nan")
    strouhal: float = float("nan")
    converged: bool = False
    periodic: bool = False
    flow_times: float = 0.0
    seconds: float = 0.0
    status: str = "pendente"
    message: str = ""
    snapshot: Optional[str] = None
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.status in ("convergiu", "não convergiu") and np.isfinite(self.cl)


# --------------------------------------------------------------------------- #
# Dispositivos
# --------------------------------------------------------------------------- #


def gpu_count() -> int:
    """Número de GPUs que o CuPy enxerga (0 sem CuPy ou sem placa)."""
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount())
    except Exception:  # noqa: BLE001
        return 0


def gpu_names() -> List[str]:
    """Nome de cada GPU, na ordem do CuPy."""
    out = []
    try:
        import cupy

        for i in range(cupy.cuda.runtime.getDeviceCount()):
            name = cupy.cuda.runtime.getDeviceProperties(i)["name"]
            out.append(name.decode() if isinstance(name, bytes) else str(name))
    except Exception:  # noqa: BLE001
        pass
    return out


def parse_devices(text: str | Sequence[str] | None) -> List[str]:
    """``"0,1,2"`` → ``["gpu:0", "gpu:1", "gpu:2"]``.

    Aceita números de GPU, ``cpu`` e ``todas``/``all`` (todas as GPUs; sem
    GPU, a CPU). Vazio equivale a ``todas``.
    """
    if text is None:
        items: List[str] = []
    elif isinstance(text, str):
        items = [t.strip().lower() for t in text.replace(";", ",").split(",") if t.strip()]
    else:
        items = [str(t).strip().lower() for t in text]
    n = gpu_count()
    if not items or any(t in ("todas", "all", "auto") for t in items):
        return [f"gpu:{i}" for i in range(n)] or ["cpu:0"]
    out: List[str] = []
    for t in items:
        t = t.removeprefix("gpu:").removeprefix("gpu")
        if t == "cpu" or t.startswith("cpu:"):
            dev = f"cpu:{sum(d.startswith('cpu') for d in out)}"
        else:
            try:
                i = int(t)
            except ValueError:
                raise ValueError(f"dispositivo inválido: {t!r} (use números de GPU ou 'cpu')")
            if i < 0 or i >= n:
                raise ValueError(f"GPU {i} não existe (o CuPy enxerga {n})")
            dev = f"gpu:{i}"
        if dev not in out:
            out.append(dev)
    return out


def device_label(dev: str) -> str:
    i = int(dev.split(":")[1])
    if dev.startswith("cpu"):
        return "CPU" if i == 0 else f"CPU {i}"
    names = gpu_names()
    return f"GPU {i}" + (f" ({names[i]})" if i < len(names) else "")


# --------------------------------------------------------------------------- #
# Processo de cada dispositivo
# --------------------------------------------------------------------------- #


def make_solver(x, y, alpha: float, reynolds: float, spec: Dict[str, Any], backend: str):
    """Túnel conforme ``spec`` (mesmas opções da aba 6)."""
    from flow.lbm import REFINEMENT_PRESETS, LBMSolver, LBMWindTunnel

    common = dict(alpha_deg=alpha, reynolds=reynolds, backend=backend,
                  collision=spec.get("collision", "bgk"), sgs=spec.get("sgs", "auto"),
                  interpolated=bool(spec.get("interpolated", True)))
    if spec.get("mesh") == "uniforme":
        nx = int(spec.get("nx", 320))
        return LBMWindTunnel(x, y, nx=nx, ny=nx // 2, **common)
    chord, levels = REFINEMENT_PRESETS[spec.get("mesh", "rapida")]
    return LBMSolver(x, y, chord_cells=chord, n_levels=levels, **common)


def _worker(dev: str, x, y, reynolds: float, spec: Dict[str, Any], max_flow_times: float,
            tolerance: float, snapshot_dir: Optional[str], name: str, cpu_threads: int,
            tasks, results, cancel) -> None:
    """Pega ângulos da fila até ela acabar (``None``) ou a varredura ser cancelada."""
    try:
        if dev.startswith("gpu"):
            import cupy

            cupy.cuda.Device(int(dev.split(":")[1])).use()
            backend = "cupy"
        else:
            from flow.lbm import HAS_NUMBA

            backend = "numba" if HAS_NUMBA else "numpy"
            if HAS_NUMBA and cpu_threads > 0:
                import numba

                numba.set_num_threads(max(1, min(cpu_threads, numba.config.NUMBA_NUM_THREADS)))
    except Exception as exc:  # noqa: BLE001
        results.put(("fatal", dev, None, f"{type(exc).__name__}: {exc}"))
        return

    while not cancel.is_set():
        try:
            alpha = tasks.get(timeout=0.5)
        except queue.Empty:
            continue
        if alpha is None:
            break
        results.put(("start", dev, alpha, ""))
        t0 = time.time()
        last = [0.0]
        try:
            solver = make_solver(x, y, alpha, reynolds, spec, backend)
            desc = solver.describe()

            def progress(done: float, total: float) -> None:
                now = time.time()
                if now - last[0] >= 2.0:
                    last[0] = now
                    h = solver.history[-1] if solver.history else (0.0, float("nan"), float("nan"))
                    results.put(("progress", dev, alpha, (done, total, float(h[1]), float(h[2]))))

            stats = solver.run_until_converged(max_flow_times=max_flow_times, tolerance=tolerance,
                                               progress=progress, cancelled=cancel.is_set)
            snap = None
            if snapshot_dir:
                try:
                    import matplotlib

                    matplotlib.use("Agg")
                    from plots.flow_plots import plot_lbm_snapshot

                    path = Path(snapshot_dir) / f"{name}_lbm_a{alpha:+.1f}.png"
                    plot_lbm_snapshot(solver, f"{name} α={alpha:.1f}°", path, stats)
                    snap = str(path)
                except Exception:  # noqa: BLE001 - a figura não invalida o ponto
                    snap = None
            stats = {k: float(v) for k, v in stats.items()}
            results.put(("done", dev, alpha, {"stats": stats, "seconds": time.time() - t0,
                                              "describe": desc, "snapshot": snap,
                                              "cancelled": cancel.is_set()}))
        except FloatingPointError as exc:
            results.put(("diverged", dev, alpha, str(exc)))
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()
            results.put(("error", dev, alpha, f"{type(exc).__name__}: {exc} [{tb[-3] if len(tb) > 2 else ''}]"))


# --------------------------------------------------------------------------- #
# Varredura
# --------------------------------------------------------------------------- #


def alpha_range(a0: float, a1: float, da: float) -> List[float]:
    if da <= 0:
        raise ValueError("passo de α deve ser positivo")
    n = int(np.floor((a1 - a0) / da + 1e-9)) + 1
    return [round(a0 + k * da, 6) for k in range(max(n, 1))]


def run_sweep(
    x, y, alphas: Sequence[float], reynolds: float,
    spec: Optional[Dict[str, Any]] = None,
    devices: str | Sequence[str] | None = None,
    max_flow_times: float = 20.0,
    tolerance: float = 0.03,
    name: str = "perfil",
    snapshot_dir: Optional[Path | str] = None,
    progress: Optional[Callable[[str, str, float, Any], None]] = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> List[SweepPoint]:
    """Roda todos os ângulos, distribuídos sob demanda entre os dispositivos.

    Args:
        x, y: Coordenadas do perfil.
        alphas: Ângulos [graus].
        reynolds: Reynolds da corda.
        spec: Malha e modelos (``mesh``, ``nx``, ``collision``, ``sgs``,
            ``interpolated``); padrão :data:`DEFAULT_SPEC`.
        devices: ``"0,1,2"``, ``["gpu:0", "cpu"]``, ``"todas"``…
        max_flow_times: Travessias da corda máximas por ângulo.
        tolerance: Critério da média periódica.
        name: Nome do perfil (figuras).
        snapshot_dir: Se dado, salva a figura do campo de cada ângulo.
        progress: ``progress(evento, dispositivo, alpha, dados)``; eventos
            ``start``, ``progress`` (``(feito, total, cl, cd)``), ``done``
            (:class:`SweepPoint`), ``diverged``, ``error``, ``fatal``.
        cancelled: Consultado a cada 0,2 s.

    Returns:
        Um :class:`SweepPoint` por ângulo, em ordem crescente de α.
    """
    spec = {**DEFAULT_SPEC, **(spec or {})}
    devs = parse_devices(devices)
    alphas = sorted(float(a) for a in alphas)
    if not alphas:
        return []
    devs = devs[:len(alphas)]
    n_cpu = sum(d.startswith("cpu") for d in devs)
    cpu_threads = max((os.cpu_count() or 1) // max(n_cpu, 1), 1) if n_cpu else 0
    if snapshot_dir:
        Path(snapshot_dir).mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    tasks = ctx.Queue()
    results = ctx.Queue()
    cancel = ctx.Event()
    for a in alphas:
        tasks.put(a)
    for _ in devs:
        tasks.put(None)

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    procs = {}
    for dev in devs:
        p = ctx.Process(target=_worker, daemon=True, args=(
            dev, x, y, float(reynolds), spec, float(max_flow_times), float(tolerance),
            str(snapshot_dir) if snapshot_dir else None, name, cpu_threads, tasks, results, cancel))
        p.start()
        procs[dev] = p

    points = {a: SweepPoint(alpha=a) for a in alphas}
    running: Dict[str, float] = {}
    finished = set()

    def notify(event: str, dev: str, alpha, data) -> None:
        if progress is not None:
            try:
                progress(event, dev, alpha, data)
            except Exception:  # noqa: BLE001 - a interface não derruba a varredura
                pass

    def handle(msg) -> None:
        event, dev, alpha, data = msg
        if event == "start":
            running[dev] = alpha
            points[alpha].device = dev
            points[alpha].status = "rodando"
        elif event == "progress":
            pass
        elif event == "done":
            running.pop(dev, None)
            st = data["stats"]
            pt = points[alpha]
            pt.cl, pt.cd = st.get("cl", np.nan), st.get("cd", np.nan)
            pt.cl_amplitude, pt.strouhal = st.get("cl_amplitude", np.nan), st.get("strouhal", np.nan)
            pt.converged, pt.periodic = bool(st.get("converged")), bool(st.get("periodic"))
            pt.flow_times, pt.seconds = st.get("flow_times", 0.0), data["seconds"]
            pt.snapshot = data.get("snapshot")
            pt.message = data.get("describe", "")
            pt.status = ("cancelado" if data.get("cancelled") and not pt.converged
                         else "convergiu" if pt.converged else "não convergiu")
            pt.extra = st
            finished.add(alpha)
            data = pt
        elif event in ("diverged", "error"):
            running.pop(dev, None)
            pt = points[alpha]
            pt.status = "divergiu" if event == "diverged" else "erro"
            pt.message = str(data)
            finished.add(alpha)
            data = pt
        elif event == "fatal":
            running.pop(dev, None)
        notify(event, dev, alpha, data)

    try:
        while len(finished) < len(alphas):
            if cancelled() and not cancel.is_set():
                cancel.set()
            try:
                handle(results.get(timeout=0.2))
                continue
            except queue.Empty:
                pass
            alive = [d for d, p in procs.items() if p.is_alive()]
            for dev in list(running):
                if dev not in alive:  # processo caiu no meio de um ângulo
                    a = running.pop(dev)
                    points[a].status = "erro"
                    points[a].message = f"o processo de {dev} terminou inesperadamente"
                    finished.add(a)
                    notify("error", dev, a, points[a])
            if not alive:
                # Esvazia mensagens pendentes e encerra.
                while True:
                    try:
                        handle(results.get(timeout=0.5))
                    except queue.Empty:
                        break
                break
    finally:
        cancel.set()
        for p in procs.values():
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
    for a in alphas:
        if points[a].status in ("pendente", "rodando"):
            points[a].status = "cancelado" if cancelled() else "não rodado"
            if not cancelled():
                points[a].message = "os processos terminaram sem rodar este ângulo"
    return [points[a] for a in alphas]


def save_sweep(points: Sequence[SweepPoint], name: str, reynolds: float, folder: Path | str) -> Path:
    """Polar no formato das outras (``alpha CL CD ...``), só pontos utilizáveis."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"coef_{name}_LBM_Re{int(round(reynolds))}.txt"
    lines = [f"# {name} LBM-LES 2D Re={reynolds:.0f}",
             "# convergiu=1: média periódica estável; 0: média das últimas travessias",
             "alpha CL CD CL_amp St convergiu"]
    for p in points:
        if p.usable:
            lines.append(f"{p.alpha:.3f} {p.cl:.5f} {p.cd:.5f} {p.cl_amplitude:.5f} "
                         f"{p.strouhal:.4f} {int(p.converged)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

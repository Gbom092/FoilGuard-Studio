"""Diagnóstico da GPU no LBM. Rode na pasta FoilGuard_Studio: py diag_gpu.py"""
import sys
import time

sys.path.insert(0, ".")
import cupy  # noqa: E402

print("CuPy", cupy.__version__, "| CUDA runtime", cupy.cuda.runtime.runtimeGetVersion(),
      "| driver", cupy.cuda.runtime.driverGetVersion())
try:
    from cupy_backends.cuda.libs import nvrtc
    print("NVRTC", nvrtc.getVersion())
except Exception as e:  # noqa: BLE001
    print("NVRTC indisponível:", e)
p = cupy.cuda.runtime.getDeviceProperties(0)
print("GPU 0:", p["name"].decode(), "sm", cupy.cuda.Device(0).compute_capability)

import flow.lbm as l  # noqa: E402

k = l._cuda_kernels()
print("Núcleos compilaram:", k is not None, l.CUDA_ERROR)
print("Colisão confere:", l.verify_cuda_kernels())
print("Passo fundido confere:", l.verify_fused_gpu())

import numpy as np  # noqa: E402

t = np.linspace(0, np.pi, 61)
x = (1 + np.cos(t)) / 2
yt = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
X, Y = np.r_[x, x[::-1][1:]], np.r_[yt, -yt[::-1][1:]]
chord, levels = l.REFINEMENT_PRESETS["fina"]
s = l.LBMSolver(X, Y, 4.0, 2e5, chord_cells=chord, n_levels=levels, backend="cupy")
print(s.describe())
s.step(2)
cupy.cuda.Device().synchronize()
t0 = time.time()
s.step(20)
cupy.cuda.Device().synchronize()
dt = time.time() - t0
rate = 20 * s.work_per_step / dt
per_ft = s.work_per_step * s.chord_cells / s.u_in / s.fine_steps_per_step
print(f"{rate / 1e6:.0f} M atualizações/s -> {per_ft / rate / 60:.1f} min por travessia da corda (malha fina)")

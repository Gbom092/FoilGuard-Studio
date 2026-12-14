"""XFOIL que dá NaN desde o primeiro ângulo: encerrado na hora e repetido com outro repanelamento."""

from __future__ import annotations

import sys
import time

import pytest

from xfoil.runner import AnalysisRequest, XfoilRunner

NAN_WRAPPER = r'''#!{python}
import subprocess, sys, time
script = sys.stdin.read()
if "\nN 160\n" in script:                  # painéis originais: NaN para sempre
    while True:
        print(" a =  0.000      CL =     NaN", flush=True)
        print("  17   rms:        NaN   max: 0.0000E+00", flush=True)
        time.sleep(0.01)
proc = subprocess.run([r"{fake}"], input=script, text=True, capture_output=True)
sys.stdout.write(proc.stdout)
'''


@pytest.mark.skipif(sys.platform.startswith("win"), reason="duplo de teste em shell POSIX")
def test_nan_desde_o_inicio_encerra_e_repete_com_outros_paineis(config, naca2412, fake_xfoil, tmp_path):
    wrapper = tmp_path / "xfoil_nan"
    wrapper.write_text(NAN_WRAPPER.format(python=sys.executable, fake=fake_xfoil), encoding="utf-8")
    wrapper.chmod(0o755)
    config.xfoil.executable = str(wrapper)
    config.xfoil.timeout = 60.0
    config.runtime.use_cache = False
    runner = XfoilRunner(config.xfoil, config.runtime)
    t0 = time.perf_counter()
    polar = runner.run(AnalysisRequest(naca2412, config.xfoil, config.analysis), use_cache=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 20                           # não esperou o tempo limite de 60 s
    assert polar.status in ("ok", "partial") and polar.n_points > 10
    assert polar.metadata["attempts"] == 2

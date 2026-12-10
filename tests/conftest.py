"""Fixtures compartilhadas e um XFOIL falso para testes de integração.

O XFOIL real não pode ser exigido na suíte automatizada: ele é um binário
Fortran externo, sujeito a licença e nem sempre presente no ambiente. Os testes
de integração usam um **duplo de teste** (``fake_xfoil``) que reproduz o
protocolo de interação real: lê comandos do ``stdin``, lê o arquivo ``.dat`` do
diretório de trabalho e grava um arquivo de polar no formato exato do XFOIL.

Isso testa tudo o que o software controla — montagem do script de comandos,
isolamento de diretórios, parsing, cache, tratamento de falhas — sem depender
do binário. Os testes que exigem o XFOIL verdadeiro são marcados com
``@pytest.mark.xfoil`` e pulam automaticamente quando ele não está disponível.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import AnalysisConfig, AppConfig, RuntimeConfig, XfoilConfig  # noqa: E402
from core.presets import apply_configuration_preset  # noqa: E402
from xfoil.geometry import Airfoil  # noqa: E402
from xfoil.polar import Polar  # noqa: E402

# --------------------------------------------------------------------------- #
# Duplo de teste do XFOIL
# --------------------------------------------------------------------------- #

FAKE_XFOIL_SOURCE = r'''#!/usr/bin/env python3
"""XFOIL falso: reproduz o protocolo de comandos e gera uma polar plausível.

O modelo aerodinâmico é uma aproximação analítica simples calibrada pela
geometria lida (espessura e curvatura), suficiente para que os testes
verifiquem o encadeamento completo do software.
"""
import math
import re
import sys
from pathlib import Path

print(" XFOIL Version 6.99 (duplo de teste)")

script = sys.stdin.read()
lines = [line.strip() for line in script.splitlines()]

reynolds = 5e5
polar_file = None
sequences = []
dat_file = None
fail_mode = Path("FAIL").exists()

for index, line in enumerate(lines):
    upper = line.upper()
    if upper.startswith("LOAD"):
        parts = line.split(None, 1)
        if len(parts) > 1:
            dat_file = parts[1].strip()
    elif upper.startswith("VISC"):
        try:
            reynolds = float(line.split()[1])
        except (IndexError, ValueError):
            pass
    elif upper == "PACC" and polar_file is None:
        for candidate in lines[index + 1:]:
            if candidate:
                polar_file = candidate
                break
    elif upper.startswith("ASEQ"):
        parts = line.split()
        if len(parts) >= 4:
            sequences.append((float(parts[1]), float(parts[2]), float(parts[3])))

if dat_file is None or not Path(dat_file).is_file():
    print(" LOAD: Cannot open file")
    sys.exit(0)

if fail_mode:
    print(" VISCAL:  Convergence failed")
    sys.exit(0)

# --- lê a geometria e extrai espessura/curvatura --------------------------- #
points = []
for raw in Path(dat_file).read_text().splitlines():
    parts = raw.replace(",", " ").split()
    if len(parts) < 2:
        continue
    try:
        points.append((float(parts[0]), float(parts[1])))
    except ValueError:
        continue

if len(points) < 10:
    print(" Insufficient points")
    sys.exit(0)

xs = [p[0] for p in points]
ys = [p[1] for p in points]
i_le = xs.index(min(xs))
upper = list(reversed(points[:i_le + 1]))
lower = points[i_le:]


def interp(surface, x):
    for k in range(len(surface) - 1):
        x0, y0 = surface[k]
        x1, y1 = surface[k + 1]
        if x0 <= x <= x1 and abs(x1 - x0) > 1e-12:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return surface[-1][1]


stations = [0.05 * k for k in range(1, 20)]
thickness = max(interp(upper, x) - interp(lower, x) for x in stations)
camber = max(
    (0.5 * (interp(upper, x) + interp(lower, x)) for x in stations),
    key=abs,
)

# --- modelo analítico ------------------------------------------------------- #
a0 = 0.1 * (1.0 + 0.6 * thickness)          # dCL/dalpha [1/grau]
alpha0 = -90.0 * camber                     # ângulo de sustentação nula
cl_max = 1.05 + 9.0 * camber + 2.2 * thickness
alpha_stall = alpha0 + cl_max / a0
cd0 = 0.0055 + 0.075 * thickness + 0.03 * abs(camber)
cd0 *= (5e5 / max(reynolds, 1e4)) ** 0.18
cm0 = -0.9 * camber

rows = []
seen = set()
for start, end, step in sequences:
    step = abs(step) * (1 if end >= start else -1)
    n = int(round((end - start) / step)) if abs(step) > 1e-12 else 0
    for k in range(n + 1):
        alpha = start + k * step
        key = round(alpha, 4)
        if key in seen:
            continue
        seen.add(key)

        linear = a0 * (alpha - alpha0)
        if linear <= cl_max:
            cl = linear
        else:
            excess = linear - cl_max
            cl = cl_max - 0.55 * excess ** 1.35
            if excess > 3.0:
                continue  # não converge muito além do estol

        if alpha < alpha0 - 12.0:
            continue

        cd = cd0 + 0.020 * (cl - 0.35 * (1 + 8 * camber)) ** 2
        if linear > cl_max:
            cd += 0.055 * (linear - cl_max) ** 1.6
        cm = cm0 - 0.004 * (alpha - alpha0)
        rows.append((alpha, cl, cd, 0.55 * cd, cm))

rows.sort(key=lambda r: r[0])

header = """
       XFOIL         Version 6.99

 Calculated polar for: TESTE

 1 1 Reynolds number fixed          Mach number fixed

 xtrf =   1.000 (top)        1.000 (bottom)
 Mach =   0.000     Re = %10.3f e 6     Ncrit =   9.000

   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr
  ------- -------- --------- --------- -------- ------- -------
""" % (reynolds / 1e6)

body = "".join(
    "%8.3f %8.4f %9.5f %9.5f %8.4f %7.4f %7.4f\n"
    % (a, cl, cd, cdp, cm, 0.9, 0.9)
    for a, cl, cd, cdp, cm in rows
)

if polar_file:
    Path(polar_file).write_text(header + body)

print(" Polar written")
print(" XFOIL exit")
'''


@pytest.fixture(scope="session")
def fake_xfoil(tmp_path_factory) -> Path:
    """Cria o executável do XFOIL falso e devolve seu caminho."""
    folder = tmp_path_factory.mktemp("fake_xfoil")
    if sys.platform.startswith("win"):
        # Em Windows, um .py não é executável por subprocess sem shell; usa .bat.
        script = folder / "fake_xfoil.py"
        script.write_text(FAKE_XFOIL_SOURCE, encoding="utf-8")
        launcher = folder / "xfoil.bat"
        launcher.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n')
        return launcher

    script = folder / "xfoil"
    script.write_text(
        FAKE_XFOIL_SOURCE.replace("#!/usr/bin/env python3", f"#!{sys.executable}"),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


@pytest.fixture
def config(fake_xfoil: Path, tmp_path: Path) -> AppConfig:
    """Configuração de teste, apontando para o XFOIL falso e pastas temporárias."""
    cfg = AppConfig()
    apply_configuration_preset(cfg, "wing")
    cfg.xfoil = XfoilConfig(
        executable=str(fake_xfoil),
        reynolds=300_000.0,
        panels=160,
        max_iterations=100,
        timeout=60.0,
        max_retries=1,
    )
    cfg.analysis = AnalysisConfig(
        alpha_min=-6.0, alpha_max=18.0, alpha_step=0.5,
        alpha_ref_min=0.0, alpha_ref_max=8.0,
    )
    cfg.runtime = RuntimeConfig(
        n_workers=1,
        use_cache=True,
        cache_dir=str(tmp_path / "cache"),
        inputs_dir=str(tmp_path / "inputs"),
        outputs_dir=str(tmp_path / "outputs"),
        log_level="WARNING",
    )
    cfg.topsis.weight_sensitivity.enabled = False
    return cfg


@pytest.fixture
def naca2412() -> Airfoil:
    """Perfil NACA 2412 normalizado."""
    return Airfoil.naca4("2412").normalize()


@pytest.fixture
def airfoil_set() -> list:
    """Conjunto de perfis NACA com desempenhos distintos."""
    return [Airfoil.naca4(d).normalize() for d in ("2412", "4412", "6412", "0012")]


@pytest.fixture
def profiles_folder(tmp_path: Path, airfoil_set: list) -> Path:
    """Pasta temporária com um conjunto de perfis ``.dat``."""
    folder = tmp_path / "perfis"
    folder.mkdir()
    for airfoil in airfoil_set:
        airfoil.to_dat(folder / f"{airfoil.name}.dat")
    return folder


def make_polar(
    name: str = "teste",
    alpha_max: float = 16.0,
    cl_max: float = 1.5,
    cd0: float = 0.008,
    cm: float = -0.05,
) -> Polar:
    """Constrói uma polar sintética para testes unitários.

    Args:
        name: Nome do perfil.
        alpha_max: Ângulo final.
        cl_max: CL máximo do modelo.
        cd0: Arrasto de base.
        cm: Momento constante.

    Returns:
        :class:`~xfoil.polar.Polar` com estol bem definido.
    """
    alpha = np.arange(-6.0, alpha_max + 0.001, 0.5)
    a0 = 0.11
    linear = a0 * (alpha + 2.0)
    excess = np.maximum(linear - cl_max, 0.0)
    cl = np.where(linear <= cl_max, linear, cl_max - 0.5 * excess ** 1.4)
    cd = cd0 + 0.02 * (cl - 0.3) ** 2 + 0.05 * excess ** 1.5
    return Polar(
        name=name,
        data={
            "alpha": alpha,
            "CL": cl,
            "CD": cd,
            "CM": np.full_like(alpha, cm),
        },
        metadata={"profile": name, "reynolds": 300000.0},
    )

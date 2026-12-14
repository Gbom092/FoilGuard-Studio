"""Checagem do ambiente: o que está instalado e o que cada falta impede."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, List, Optional

from core.config import AppConfig


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    needed_for: str
    required: bool
    fix: str = ""


def _module(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        return False, f"não instalado ({type(exc).__name__})"
    return True, f"versão {getattr(mod, '__version__', '?')}"


PACKAGES = [
    ("numpy", "tudo", True, "pip install numpy"),
    ("scipy", "otimização, pós-estol e estatística", True, "pip install scipy"),
    ("matplotlib", "todos os gráficos", True, "pip install matplotlib"),
    ("yaml", "abrir e salvar projetos", True, "pip install PyYAML"),
    ("openpyxl", "planilhas .xlsx dos rankings", False, "pip install openpyxl"),
    ("pandas", "tabelas dos relatórios", False, "pip install pandas"),
    ("reportlab", "relatórios em PDF (o HTML sai sem ele)", False, "pip install reportlab"),
    ("numba", "VLM e túnel LBM ~10× mais rápidos", False, "pip install numba"),
    ("neuralfoil", "avaliador NeuralFoil (seleção e otimização) e pré-filtro", False, "pip install neuralfoil"),
]


def run_checks(config: AppConfig, with_openfoam: bool = True,
               progress: Optional[Callable[[str], None]] = None) -> List[Check]:
    from xfoil.runner import check_xfoil

    out: List[Check] = []
    if progress:
        progress("XFOIL")
    ok, msg = check_xfoil(config.xfoil.executable)
    out.append(Check("XFOIL", ok, msg, "todas as análises 2D, seleção e otimização", True,
                     "Ferramentas › Definir caminho do XFOIL… e aponte o executável (xfoil.exe)."))
    for name, use, required, fix in PACKAGES:
        if progress:
            progress(name)
        ok, msg = _module(name)
        out.append(Check(name, ok, msg, use, required, fix))
    if with_openfoam:
        if progress:
            progress("OpenFOAM")
        try:
            from flow.openfoam import check_openfoam

            flow = config.flow
            ok, msg = check_openfoam(getattr(flow, "openfoam_launcher", "auto") or "auto",
                                     getattr(flow, "openfoam_bashrc", None) or None)
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, str(exc)
        out.append(Check("OpenFOAM", ok, msg, "só a aba Validação › CFD", False,
                         "Siga a seção 1.1 do README (WSL + OpenFOAM); o resto do programa funciona sem ele."))
    return out


def summary(checks: List[Check]) -> str:
    bad_req = [c.name for c in checks if c.required and not c.ok]
    bad_opt = [c.name for c in checks if not c.required and not c.ok]
    if bad_req:
        return "Falta o essencial: " + ", ".join(bad_req) + "."
    if bad_opt:
        return "Tudo o essencial está ok. Opcionais ausentes: " + ", ".join(bad_opt) + "."
    return "Tudo instalado."

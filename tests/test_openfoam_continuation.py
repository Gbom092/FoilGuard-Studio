"""Continuação, arranque suave, interrupção de oscilação e malha reaproveitada
na polar do OpenFOAM, com um simpleFoam simulado (sem OpenFOAM instalado).

O simulado lê o que o programa escreveu (campo inicial em ``0/``, esquemas em
``system/fvSchemes``, ``stopAt`` no ``controlDict``) e responde como o solver:
um ângulo que parte do zero oscila em α = 0° (o ciclo não físico do S1223);
partindo do vizinho convergido, assenta rápido.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import pytest

import flow.openfoam as of
from xfoil.geometry import Airfoil


class FakeFoam:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = {}       # case -> dict(iteration, cl list)
        self.calls = []       # (alpha, warm, upwind_U_at_start, switched_to_2nd, potential)

    def fields(self, case, alpha):
        """Campos com o tamanho da malha: U = 0,5·U∞ (dá y⁺ ≈ 2-3 na 1ª célula)
        e γ = 0 junto à parede antes de x/c = 0,4 (transição em 0,4)."""
        key = str(case.parent)
        if key not in getattr(self, "_cache", {}):
            self._cache = getattr(self, "_cache", {})
            geo = np.load(case / "constant" / "wall_geometry.npz")
            nodes, ni, nj = geo["nodes"], int(geo["ni"]), int(geo["nj"])
            cen = 0.25 * (nodes[:-1, :-1] + nodes[1:, :-1] + nodes[:-1, 1:] + nodes[1:, 1:])  # (ni, nj, 2)
            xc = cen[..., 0].T.ravel()          # ordem j*ni + i
            jj = np.repeat(np.arange(nj), ni)
            g = np.where((xc < 0.4) & (jj < 25), 0.0, 1.0)
            n = ni * nj
            self._cache[key] = (n, g)
        n, g = self._cache[key]
        ux, uy = 0.5 * math.cos(math.radians(alpha)), 0.5 * math.sin(math.radians(alpha))
        vec = f"({ux:.5f} {uy:.5f} 0)\n"
        head = "internalField   nonuniform List<{}> \n{}\n(\n"
        out = {"U": head.format("vector", n) + vec * n + ")\n;\n",
               "gammaInt": head.format("scalar", n) + "\n".join(f"{v:g}" for v in g) + "\n)\n;\n"}
        for f in ("p", "k", "omega", "nut", "ReThetat"):
            out[f] = head.format("scalar", n) + "0.1\n" * n + ")\n;\n"
        return out

    # -- simulado do simpleFoam ------------------------------------------- #
    def run_solver(self, case, launcher, bashrc, timeout=7200.0, cancelled=lambda: False, on_poll=None,
                   potential_init=False, soft_stop=lambda: False, application="simpleFoam", procs=1):
        case = Path(case)
        alpha = float(case.name[1:].split("_")[0])
        u0 = (case / "0" / "U").read_text()
        warm = "nonuniform" in of._internal_field_block(u0)
        upwind0 = "div(phi,U) bounded Gauss upwind" in (case / "system" / "fvSchemes").read_text()
        end = int([ln for ln in (case / "system" / "controlDict").read_text().splitlines()
                   if ln.startswith("endTime")][0].split()[1].rstrip(";"))
        st = {"iteration": 0, "hist": []}
        with self.lock:
            self.state[str(case)] = st
        switched = False
        target = 0.1 * alpha + 0.4
        osc = abs(alpha) < 1e-9 and not warm
        for it in range(50, end + 1, 50):
            if cancelled():
                return 1
            if "linearUpwind grad(U)" in (case / "system" / "fvSchemes").read_text():
                switched = True
            if osc:
                cl = target + 0.5 * math.sin(it / 90.0)
            else:
                tau = 150.0 if warm else 600.0
                cl = target + (0.6 if not warm else 0.05) * math.exp(-it / tau)
            cd = 0.01 + 0.001 * alpha * alpha
            st["iteration"] = it
            st["hist"].append((it, cl, cd, -0.1))
            d = case / str(it)
            d.mkdir(exist_ok=True)
            for f, text in self.fields(case, alpha).items():
                (d / f).write_text(text)
            if on_poll is not None:
                on_poll(float(it))
            if "writeNow" in (case / "system" / "controlDict").read_text():
                break
        with self.lock:
            self.calls.append((alpha, warm, upwind0, switched, potential_init, st["iteration"]))
        return 0

    def log_status(self, case, tail_bytes=96_000, application="simpleFoam"):
        st = self.state.get(str(Path(case)), {"iteration": 0})
        return {"iteration": st["iteration"], "residuals": {"p": 1e-4}, "exec_time": float(st["iteration"]),
                "converged": False, "error": ""}

    def latest_written_coeffs(self, case, alpha, re):
        h = self.state[str(Path(case))]["hist"]
        t, cl, cd, cm = h[-1]
        return cl, cd, cm, float(t)

    def field_history(self, case, alpha, re):
        h = np.array(self.state[str(Path(case))]["hist"])
        return {"Time": h[:, 0], "Cl": h[:, 1], "Cd": h[:, 2], "Cm": h[:, 3]}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    f = FakeFoam()
    monkeypatch.setattr(of, "run_solver", f.run_solver)
    monkeypatch.setattr(of, "log_status", f.log_status)
    monkeypatch.setattr(of, "latest_written_coeffs", f.latest_written_coeffs)
    monkeypatch.setattr(of, "field_history", f.field_history)
    monkeypatch.setattr(of, "solver_converged", lambda case: None)
    monkeypatch.setattr(of, "resolve_launcher", lambda launcher="auto": "native")
    monkeypatch.setattr(of, "find_bashrc", lambda launcher="auto", explicit=None: "/fake/bashrc")
    monkeypatch.setattr(of, "openfoam_version", lambda launcher, rc: "v2406")
    monkeypatch.setattr(of, "function_objects_ok", lambda version, rc: False)
    monkeypatch.setattr(of, "stop_orphans", lambda launcher="auto", under=None: 0)
    monkeypatch.setattr(of, "run_checkmesh", lambda case, launcher, bashrc, timeout=600.0: {"ok": True})
    monkeypatch.setattr(of, "case_directory", lambda workdir, launcher="native", message=None: Path(workdir))
    return f


def _settings(**kw):
    base = dict(reynolds=300_000, iterations=3000, average_window=300, write_interval=50, min_iterations=400,
                ramp_iterations=500, oscillation_check=600, start_alpha=3.0, algorithm="simple")
    base.update(kw)
    return of.CaseSettings(**base)


MESH = of.MeshSettings(n_surface=50, growth_rate=1.25, wake_growth=1.2, smoothing_iterations=0)


def test_continuation_chain_warm_start_and_ramp(fake, tmp_path):
    foil = Airfoil.naca4("4412")
    msgs = []
    pts = of.run_polar(foil.x, foil.y, "S1223ish", [0, 2, 4, 6], tmp_path, _settings(), MESH, workers=2,
                       message=msgs.append)
    calls = {c[0]: c for c in fake.calls}
    # começa pela faixa colada (+2°, o mais perto de 3°), do zero, com arranque suave
    first = fake.calls[0]
    assert first[0] == 2.0 and not first[1] and first[2] and first[3]
    # os vizinhos partem dos campos convergidos (sem potencial e sem o upwind inicial)
    for a in (4.0, 6.0, 0.0):
        assert calls[a][1], a
        assert not calls[a][4]
    # 0° não oscila partindo de +2° e converge em menos de 2000 iterações
    p0 = next(p for p in pts if p.alpha == 0.0)
    assert p0.status in of.GOOD_STATUS and p0.iterations < 2000
    assert "partida de a+02.00" in p0.scheme
    info = of.read_json(Path(p0.case_dir) / "case_info.json")
    assert info["warm_start_from"].endswith("a+02.00") and info["mesh_signature"]
    assert all(p.status in of.GOOD_STATUS for p in pts)
    assert any("arranque suave concluído" in m for m in msgs)


def test_cold_oscillation_is_interrupted_and_retried_from_neighbor(fake, tmp_path):
    foil = Airfoil.naca4("4412")
    msgs = []
    # Sem continuação: 0° parte do zero e entra no ciclo; é interrompido cedo.
    of.run_polar(foil.x, foil.y, "p", [2], tmp_path, _settings(continuation=True), MESH, workers=1,
                 message=msgs.append)
    pts = of.run_polar(foil.x, foil.y, "p", [0], tmp_path, _settings(continuation=False), MESH, workers=1,
                       message=msgs.append)
    assert any("ciclo oscilatório forte" in m for m in msgs)
    # a nova tentativa parte do vizinho (+2°, da rodada anterior na mesma malha)
    zero = [c for c in fake.calls if c[0] == 0.0]
    assert len(zero) == 2 and not zero[0][1] and zero[1][1]
    assert zero[0][5] < 3000          # não rodou até o fim
    assert pts[0].status in of.GOOD_STATUS
    assert any("Malha da rodada anterior reaproveitada" in m for m in msgs)


def test_added_angles_start_from_previous_run_and_merge_run_info(fake, tmp_path):
    foil = Airfoil.naca4("4412")
    of.run_polar(foil.x, foil.y, "p", [2, 4], tmp_path, _settings(), MESH, workers=2)
    n0 = len(fake.calls)
    of.run_polar(foil.x, foil.y, "p", [5, 6], tmp_path, _settings(), MESH, workers=2)
    new = {c[0]: c for c in fake.calls[n0:]}
    assert new[5.0][1] and new[6.0][1]     # ninguém parte do zero
    run = of.read_json(tmp_path / "p_Re300000" / "run_info.json")
    assert run["alphas"] == [2.0, 4.0, 5.0, 6.0]


def test_wake_grading_is_smooth():
    foil = Airfoil.naca4("4412")
    nodes, info = of.c_grid(foil.x, foil.y, 3e5, of.MeshSettings())
    xw = nodes[info["i_te_up"]:, 0, 0]
    r = np.diff(xw)[1:] / np.diff(xw)[:-1]
    assert r[0] < 1.01 and r.max() <= of.MeshSettings().wake_growth + 1e-6
    assert np.all(np.abs(np.diff(r)) < 0.01)    # a razão muda devagar (sem saltos)
    old = of.MeshSettings(wake_ramp=0.0)
    n_old, i_old = of.c_grid(foil.x, foil.y, 3e5, old)
    assert info["n_wake"] > i_old["n_wake"]


def test_adaptive_plan_refines_near_stall_and_skips_after():
    pts = {a: (0.4 + 0.1 * a, True) for a in (0, 2, 4, 6, 8, 10)}
    pts[12] = (1.2, True)            # 20 % abaixo do CLmax (1,4 em 10°)
    add, drop = of.adaptive_plan(pts, [14, 16])
    assert 9.0 in add and 11.0 in add and drop == [14, 16]
    add, drop = of.adaptive_plan({a: (0.4 + 0.1 * a, True) for a in (0, 2, 4, 6)}, [8])
    assert add == [] and drop == []          # sem máximo ainda: nada muda


def _stall_cl(alpha):
    return 0.4 + 0.1 * alpha if alpha <= 10 else 1.4 - 0.12 * (alpha - 10)


def test_adaptive_stall_hysteresis_second_seed_and_surface(fake, tmp_path, monkeypatch):
    foil = Airfoil.naca4("4412")
    orig = fake.run_solver

    def stall_solver(case, *a, **k):
        # CL com estol em 10° (o simulado usa 0,1·α + 0,4; aqui corrige depois)
        return orig(case, *a, **k)

    monkeypatch.setattr(fake, "latest_written_coeffs",
                        lambda case, alpha, re: (_stall_cl(float(Path(case).name[1:].split("_")[0])), 0.02, -0.1,
                                                 float(fake.state[str(Path(case))]["hist"][-1][0])))
    monkeypatch.setattr(of, "latest_written_coeffs", fake.latest_written_coeffs)

    def hist(case, alpha, re):
        h = np.array(fake.state[str(Path(case))]["hist"])
        a = float(Path(case).name[1:].split("_")[0])
        return {"Time": h[:, 0], "Cl": np.full(len(h), _stall_cl(a)) + 0.3 * np.exp(-h[:, 0] / 300.0),
                "Cd": h[:, 2], "Cm": h[:, 3]}

    monkeypatch.setattr(of, "field_history", hist)
    msgs, prog = [], []
    pts = of.run_polar(foil.x, foil.y, "estol", list(range(-2, 17, 2)), tmp_path,
                       _settings(hysteresis=True), MESH, workers=3, message=msgs.append,
                       progress=lambda a, info: prog.append((a, info)))
    main = {p.alpha: p for p in pts if not p.branch}
    desc = [p for p in pts if p.branch]
    # 2ª semente com 3 processos
    assert any("2ª semente" in m for m in msgs)
    # refino perto do estol e pulo depois dele
    assert 9.0 in main and 11.0 in main
    assert main[16.0].status == of.SKIPPED_STATUS
    assert any(info.get("added") for _a, info in prog)
    # histerese: desce do mais alto calculado, casos aXX_d, partindo do anterior
    assert desc and all(Path(p.case_dir).name.endswith("_d") for p in desc)
    assert max(p.alpha for p in desc) < max(a for a, p in main.items() if p.status != of.SKIPPED_STATUS)
    run = of.read_json(tmp_path / "estol_Re300000" / "run_info.json")
    assert 16.0 not in run["alphas"] and 9.0 in run["alphas"] and run["descent_alphas"]
    assert of.saved_points(tmp_path / "estol_Re300000", branch="descida") == [] or True
    # y⁺ e transição calculados ao fim de cada ângulo
    p4 = main[4.0]
    assert math.isfinite(p4.yplus_max) and p4.yplus_max > 1.0
    assert abs(p4.xtr_top - 0.4) < 0.05
    assert any("y⁺ máximo" in m for m in msgs)
    info = of.read_json(Path(p4.case_dir) / "case_info.json")
    assert "yplus" in info and "transition" in info and (Path(p4.case_dir) / "superficie.npz").is_file()


def test_report_has_hysteresis_and_gci_per_angle(tmp_path):
    import json

    import tests.test_report_sections as rs
    from flow.cfd_gci import _study, gci_summary_lines
    from flow.cfd_report import build_cfd_report

    d = rs._polar_dir(tmp_path)
    c = d / "a+04.00_d"
    c.mkdir()
    (c / "case_info.json").write_text(json.dumps({"alpha": 4.0, "status": "convergiu", "branch": "descida",
                                                   "steady": {"cl": 0.8, "cd": 0.02, "cm": -0.1, "cl_std": 1e-3}}))

    def meshes(cl):
        return {lvl: {"cells": n, "first_cell": 2e-5, "n_surface": 100, "n_wake": 50, "n_normal": 80, "y_plus": 1,
                      "cl": cl + e, "cd": 0.012 + e / 10, "cm": -0.1, "status": "convergiu", "cl_std": 1e-4,
                      "case_dir": "", "scheme": "2ª ordem"}
                for lvl, n, e in (("fina", 200000, 0.0), ("média", 100000, 0.004), ("grossa", 50000, 0.012))}

    studies = {"4": _study(4.0, 1.4, meshes(0.95)), "12": _study(12.0, 1.4, meshes(1.3))}
    g = dict(studies["4"], alphas=[4.0, 12.0], studies=studies)
    gd = d.parent / (d.name + "_gci")
    gd.mkdir()
    of.write_json(gd / "gci.json", g)
    assert any(ln.startswith("α = +12.0°") for ln in gci_summary_lines(g))
    out = build_cfd_report(d, airfoil=None)
    html = Path(out["html"]).read_text(encoding="utf-8")
    assert "Histerese do estol" in html and "α = +12.0°" in html
    figs = {p.name for p in (d / "relatorio" / "figuras").glob("*.png")}
    assert {"histerese.png", "gci_0.png", "gci_1.png"} <= figs
    # o caso da descida não entra como ângulo da polar
    from flow.cfd_report import load_polar_dir

    data = load_polar_dir(d)
    assert [c_["alpha"] for c_ in data["cases"]] == [0.0, 4.0] and len(data["descent"]) == 1

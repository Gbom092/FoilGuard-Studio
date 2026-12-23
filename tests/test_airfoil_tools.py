"""Ferramentas de perfil 2D: geometria (flape, edição, fabricação), flape e túnel."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flow.panel import HessSmith
from pipelines.airfoil_tools import load_airfoil, read_tunnel_polar, run_flap, run_tunnel_compare
from pipelines.context import build_context
from xfoil import shapes
from xfoil.flap_study import hinge_moment, tau_theory
from xfoil.geometry import Airfoil


@pytest.fixture
def context(config, tmp_path):
    return build_context(config, root=tmp_path)


def test_flape_gira_so_a_parte_de_tras():
    a = Airfoil.naca4("2412")
    f = shapes.flapped(a, 0.7, 20.0)
    assert not f.has_self_intersection()
    xs = np.linspace(0.05, 0.6, 12)
    xa, ta, ca = shapes.decompose(a)
    xf, tf, cf = shapes.decompose(f)
    assert np.allclose(np.interp(xs, xa, ta), np.interp(xs, xf, tf), atol=2e-3)
    # Bordo de fuga desce cerca de (1 − xh)·sen δ.
    te = f.coords[0]
    assert te[1] == pytest.approx(-0.3 * math.sin(math.radians(20)), abs=0.02)
    up = shapes.flapped(a, 0.7, -10.0)
    assert up.coords[0][1] > 0.03


def test_eficacia_do_flape_no_metodo_de_paineis():
    a = Airfoil.naca4("0006")
    cl = {d: HessSmith(*shapes.flapped(a, 0.75, d).coords.T).solve(0.0).cl for d in (0.0, 5.0)}
    cla = HessSmith(*a.coords.T).solve(4.0).cl / 4.0
    tau = (cl[5.0] - cl[0.0]) / 5.0 / cla
    assert tau == pytest.approx(tau_theory(0.75), rel=0.05)
    assert tau_theory(0.75) == pytest.approx(0.609, abs=0.002)


def test_momento_de_charneira_2d_restaurador():
    a = Airfoil.naca4("0006")
    vals = {}
    for d in (0.0, 10.0):
        f = shapes.flapped(a, 0.75, d)
        s = HessSmith(*f.coords.T).solve(4.0)
        vals[d] = hinge_moment({"x": s.xc, "y": s.yc, "cp": s.cp}, np.array([0.75, 0.0]), 0.75, 0.25)
    assert vals[0.0] < 0 and vals[10.0] < vals[0.0]
    assert -0.03 < (vals[10.0] - vals[0.0]) / 10.0 < -0.005


def test_edicoes_de_geometria():
    a = Airfoil.naca4("2412")
    assert shapes.set_max_thickness(a, 0.15).max_thickness() == pytest.approx(0.15, rel=1e-3)
    assert shapes.set_max_camber(a, 0.04).max_camber() == pytest.approx(0.04, rel=2e-2)
    assert shapes.scale(a, 1.0, 0.0).max_camber() == pytest.approx(0.0, abs=1e-9)
    b = Airfoil.naca4("0018")
    mid = shapes.blend(a, b, 0.5)
    assert mid.max_thickness() == pytest.approx(0.15, abs=2e-3)
    r0 = a.leading_edge_radius()
    assert shapes.scale_le_radius(a, 2.0).leading_edge_radius() == pytest.approx(2 * r0, rel=0.25)
    assert shapes.set_te_thickness(a, 0.01).trailing_edge_thickness() == pytest.approx(0.01, abs=1e-4)
    with pytest.raises(ValueError):
        shapes.set_max_camber(Airfoil.naca4("0012"), 0.02)


def test_restricoes_de_fabricacao():
    a = Airfoil.naca4("2412")
    lim = shapes.ManufacturingLimits(spar_x=0.25, spar_min_thickness=0.13, min_te_thickness=0.005, no_reflex=True)
    msgs = shapes.check_manufacturing(a, lim)
    assert any("longarina" in m for m in msgs) and any("bordo de fuga" in m for m in msgs)
    assert shapes.manufacturing_penalty(a, lim) > 0
    ok = shapes.ManufacturingLimits(spar_x=0.25, spar_min_thickness=0.10)
    assert shapes.check_manufacturing(a, ok) == [] and shapes.manufacturing_penalty(a, ok) == 0
    reflex = shapes.flapped(a, 0.8, -12.0)
    assert shapes.has_reflex(reflex) and not shapes.has_reflex(a)


def test_flape_no_pipeline(context):
    res = run_flap(context, Airfoil.naca4("2412"), 0.75, [10.0], ch_alphas=(), generate_report=False)
    study = res.result
    assert [c.delta for c in study.cases] == [0.0, 10.0]
    assert all(c.ok for c in study.cases)
    assert res.outputs["dat"] and res.figures


def test_leitura_e_comparacao_com_tunel(context, tmp_path):
    p = tmp_path / "s1223_re300k.txt"
    p.write_text("UIUC LSATs\n alpha   cl     cd      cm\n" + "\n".join(
        f"{a:.1f} {0.4 + 0.1 * a:.3f} {0.012 + 0.0004 * a * a:.4f} -0.08" for a in range(-4, 13)))
    t = read_tunnel_polar(p)
    assert t["alpha"][0] == -4 and t["CL"][4] == pytest.approx(0.4)
    q = tmp_path / "sem_cabecalho.csv"
    q.write_text("\n".join(f"{a},{0.1 * a},{0.01}" for a in range(5)))
    assert set(read_tunnel_polar(q)) == {"alpha", "CL", "CD"}
    res = run_tunnel_compare(context, Airfoil.naca4("2412"), p, 300000, generate_report=False)
    assert "liso" in res.result.metrics and "ΔCLmax" in res.result.metrics["liso"]
    assert load_airfoil("naca 4412").name.endswith("4412")


def test_nervuras_dxf(tmp_path):
    from matplotlib.path import Path as MPath

    from construction.ribs import RibSpec, check_rib, rib_outline, tapered_chords, write_ribs_dxf

    a = Airfoil.naca4("4412")
    spec = RibSpec(300.0, "N1", skin_mm=1.5, spar_width_mm=12.0)
    o = rib_outline(a, spec)
    outer = MPath(a.resample(200).coords * 300.0)
    assert all(outer.contains_point(p) for p in o[::7])
    assert o[:, 0].min() == pytest.approx(1.5, abs=0.2)          # BA recuado do chapeamento
    assert o[:, 0].max() < 300.0
    assert check_rib(a, RibSpec(150.0, spar_width_mm=20.0, skin_mm=1.0))
    assert tapered_chords(300, 200, 3) == [300.0, 250.0, 200.0]
    p = write_ribs_dxf(a, [spec, RibSpec(250.0, spar_shape="retangulo")], tmp_path / "n.dxf")
    text = p.read_text()
    assert text.count("POLYLINE") >= 3 and "CIRCLE" in text and text.rstrip().endswith("EOF")
    try:
        import ezdxf
    except ImportError:
        return
    doc = ezdxf.readfile(p)
    assert {e.dxftype() for e in doc.modelspace()} >= {"POLYLINE", "CIRCLE", "LINE", "TEXT"}


def test_costura_de_faixas_e_bootstrap():
    from construction.simulator import _stitch
    from plots.sensitivity_plots import bootstrap_ci
    from xfoil.polar import Polar

    a = Polar("x", {"alpha": np.array([-2.0, 0.0, 2.0]), "CL": np.array([0.1, 0.3, 0.5]), "CD": np.full(3, 0.01)})
    b = Polar("x", {"alpha": np.array([2.0, 4.0, 6.0]), "CL": np.array([0.5, 0.7, 0.9]), "CD": np.full(3, 0.012)})
    s = _stitch([a, b], "x")
    assert list(s.data["alpha"]) == [-2.0, 0.0, 2.0, 4.0, 6.0] and s.status == "ok"
    assert _stitch([a, None], "x").status == "partial"
    assert _stitch([None], "x").status == "failed"
    lo, hi = bootstrap_ci(np.array([True] * 24 + [False] * 6), n_boot=500)
    assert lo < 0.8 < hi and hi - lo > 0.15


def test_casos_sem_convergir_sao_refeitos(config):
    from construction.simulator import ConstructionSensitivitySimulator
    from xfoil.polar import Polar
    from xfoil.runner import AnalysisRequest

    class Stub:
        def __init__(self):
            self.calls = []

        def run_batch(self, requests, n_workers=1, progress=None):
            self.calls.append(requests)
            out = {}
            for r in requests:
                ok = r.analysis.alpha_step < 1.0
                out[r.name()] = Polar(r.name(), {"alpha": np.array([0.0, 1.0]), "CL": np.array([0.2, 0.3]),
                                                 "CD": np.array([0.01, 0.01])} if ok else {},
                                      status="ok" if ok else "failed")
            return out

    config.analysis.alpha_step = 1.0
    sim = ConstructionSensitivitySimulator.__new__(ConstructionSensitivitySimulator)
    sim.config, sim.runner, sim.progress = config, Stub(), None
    req = [AnalysisRequest(Airfoil.naca4("2412"), config.xfoil, config.analysis, label="p__rug")]
    pol = sim._retry_failed(req, {"p__rug": Polar("p__rug", {}, status="failed")}, {})
    assert pol["p__rug"].status == "ok" and sim._retried == {"rug": "convergiu"}
    assert sim.runner.calls[0][0].analysis.alpha_step == 0.5


def test_flape_sem_polar_avisa_e_nao_finge_sucesso(context, monkeypatch):
    """XFOIL sem convergir em nenhuma deflexão: erro claro, não τ = nan."""
    from xfoil import flap_study

    real = flap_study.run_flap_study

    def broken(*a, **k):
        st = real(*a, **k)
        for c in st.cases:
            c.ok = False
        return st

    monkeypatch.setattr(flap_study, "run_flap_study", broken)
    with pytest.raises(RuntimeError, match="nenhuma deflexão"):
        run_flap(context, Airfoil.naca4("2412"), 0.75, [10.0], ch_alphas=(), generate_report=False)

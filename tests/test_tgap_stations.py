"""TGAP e espessura mínima por estação na otimização."""

import numpy as np
import pytest

from core.config import ConfigError, ManufacturingConstraintsConfig
from xfoil.geometry import Airfoil
from xfoil.shapes import check_manufacturing, set_te_gap, thickness_at


def _naca():
    return Airfoil.naca4("4412", 160)


@pytest.mark.parametrize("gap", [0.0, 0.004, 0.01])
def test_tgap_da_a_abertura_pedida(gap):
    base = _naca()
    out = set_te_gap(base, gap)
    assert out.trailing_edge_thickness() == pytest.approx(gap, abs=1e-9)
    # A frente não muda; a espessura a 30 % quase não muda.
    le = base.le_index()
    assert out.coords[le, 1] == pytest.approx(base.coords[le, 1])
    assert abs(thickness_at(out, 0.3) - thickness_at(base, 0.3)) < 0.3 * gap + 1e-9
    assert np.all(np.diff(out.coords[: le + 1, 0]) <= 1e-12)        # x intocado


def test_tgap_mistura_menor_concentra_no_bordo_de_fuga():
    base = _naca()
    wide = set_te_gap(base, 0.01, blend=0.8)
    narrow = set_te_gap(base, 0.01, blend=0.2)
    assert thickness_at(narrow, 0.7) - thickness_at(base, 0.7) < thickness_at(wide, 0.7) - thickness_at(base, 0.7)


def test_estacoes_entram_nas_restricoes():
    cfg = ManufacturingConstraintsConfig(thickness_stations=[[0.75, 0.30], [0.9, 0.001]])
    cfg.validate()
    msgs = check_manufacturing(_naca(), cfg.limits())
    assert any("x/c = 0.75" in m for m in msgs)
    assert not any("x/c = 0.90" in m for m in msgs)


def test_validacao():
    with pytest.raises(ConfigError):
        ManufacturingConstraintsConfig(thickness_stations=[[1.2, 0.02]]).validate()
    with pytest.raises(ConfigError):
        ManufacturingConstraintsConfig(te_gap=0.2).validate()


def test_texto_das_estacoes():
    tk = pytest.importorskip("tkinter")  # noqa: F841 - o módulo da aba importa tkinter
    from gui.optimization_interface import format_stations, parse_stations

    items = parse_stations("0,6: 6; 0,75: 4 %; 0.9:2")
    assert items == [[0.6, 0.06], [0.75, 0.04], [0.9, 0.02]]
    assert format_stations(items) == "0,6: 6; 0,75: 4; 0,9: 2"
    with pytest.raises(ConfigError):
        parse_stations("0,75 4")


def test_otimizacao_entrega_o_tgap():
    """Fluxo completo com um avaliador falso: partida e resultado com a abertura pedida."""
    from core.config import AppConfig
    from optimizer.optimizer import ProfileOptimizer
    from xfoil.polar import Polar

    class FakeRunner:
        def __init__(self):
            self.seen = []

        def run(self, request, use_cache=True):
            foil = request.airfoil
            self.seen.append(foil.trailing_edge_thickness())
            a = np.arange(-4.0, 16.01, 0.5)
            a0 = -100 * foil.max_camber() * 1.0
            cl = np.minimum(0.105 * (a - a0), 1.2 + 4 * foil.max_camber() - 0.01 * np.maximum(a - 12, 0) ** 2)
            cd = 0.008 + 0.01 * cl ** 2 + 0.3 * foil.trailing_edge_thickness()
            data = {"alpha": a, "CL": cl, "CD": cd, "CDp": cd * 0.5, "CM": np.full_like(a, -0.08),
                    "Top_Xtr": np.full_like(a, 0.5), "Bot_Xtr": np.full_like(a, 0.9)}
            return Polar(name=request.label, data=data, metadata={}, status="ok")

    from core.config import ObjectiveTerm

    cfg = AppConfig()
    cfg.optimizer.objectives = [ObjectiveTerm("CLmax", "maximize", 1.0)]
    cfg.optimizer.max_iterations = 3
    cfg.optimizer.population_size = 4
    cfg.optimizer.prefilter.enabled = False
    cfg.optimizer.manufacturing.te_gap = 0.005
    runner = FakeRunner()
    res = ProfileOptimizer(cfg, runner).optimize(_naca())
    assert res.optimized.trailing_edge_thickness() == pytest.approx(0.005, abs=1e-6)
    assert res.original.trailing_edge_thickness() == pytest.approx(0.005, abs=1e-6)
    assert runner.seen and all(abs(t - 0.005) < 1e-6 for t in runner.seen)

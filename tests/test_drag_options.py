"""Arrasto parasita da fuselagem opcional na polar 3D."""

from __future__ import annotations

import pytest

from aircraft.drag_buildup import parasite_buildup, parasite_for_analysis
from aircraft.geometry import example_aircraft
from core.config import AppConfig


def test_sem_fuselagem_zera_o_parasita_antigo():
    plane = example_aircraft()
    perf = AppConfig().performance
    com = parasite_for_analysis(plane, perf)
    assert com == pytest.approx(plane.fuselage.parasite_cd(plane.reference_area)) and com > 0
    perf.drag.include_fuselage = False
    assert parasite_for_analysis(plane, perf) == 0.0


def test_build_up_sem_fuselagem_mantem_os_componentes():
    plane = example_aircraft()
    perf = AppConfig().performance
    perf.drag.enabled = True
    total = parasite_for_analysis(plane, perf)
    perf.drag.include_fuselage = False
    sem = parasite_for_analysis(plane, perf)
    comps = parasite_buildup(plane, perf.drag, perf.analysis3d.velocity_ms).components
    assert 0 < sem < total
    assert all(c.kind != "fuselagem" for c in comps)


def test_configuracao_salva_a_opcao(tmp_path):
    c = AppConfig()
    c.performance.drag.include_fuselage = False
    d = AppConfig.load(c.save(tmp_path / "p.yaml"))
    assert d.performance.drag.include_fuselage is False


def test_estol_sem_clmax_da_erro_claro(monkeypatch):
    import math

    from aircraft import stall as st

    class P:
        def __init__(self, cl):
            self.cl = cl
            self.strips = [type("S", (), {"cl": 0.3, "cl_max": math.nan, "surface": 0})()]

    class L:
        mesh = type("M", (), {"strip_y": [0.1]})()

    an = st.StallAnalyzer.__new__(st.StallAnalyzer)
    an.cfg = type("C", (), {"clmax_factor": 0.9})()
    monkeypatch.setattr(an, "_linear", lambda plane: (L(), [0], P(0.3), P(0.9)), raising=False)
    plane = type("A", (), {"reference_span": 2.0, "surfaces": [type("S", (), {"name": "asa"})()]})()
    with pytest.raises(ValueError, match="Nenhuma faixa tem clmax"):
        an._onset(plane)

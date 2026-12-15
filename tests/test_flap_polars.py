"""Polares com o comando defletido: interpolação no banco e uso na análise trimada."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraft.analysis import AircraftAnalyzer
from aircraft.geometry import Aircraft, ControlSurface, LiftingSurface, Section, SURFACE_WING
from aircraft.strip import SectionData, SectionPolar, SectionPolarBank, flap_hinges
from core.config import Analysis3DConfig


def _polar(name, a0, clmax, astall=None):
    astall = astall if astall is not None else a0 + clmax / 0.105
    al = np.arange(-10.0, astall + 0.01, 0.5)
    lin = 0.105 * (al - a0)
    cl = np.array([min(l, clmax - 0.006 * (astall - a) ** 2) if a > astall - 6 else l for a, l in zip(al, lin)])
    cd = 0.01 + 0.01 * (cl - 0.4) ** 2
    return SectionData(name, [SectionPolar(name, 2e5, cl, cd, np.full_like(cl, -0.05),
                                           float(cl.max()), float(cl.min()), al)])


def _bank(with_flaps=True):
    bank = SectionPolarBank({"BASE": _polar("BASE", -3.0, 1.40)})
    if with_flaps:
        # Bordo de fuga para cima (negativo): menos curvatura, clmax menor.
        for delta, da0, dcl in ((-10.0, 4.0, -0.30), (10.0, -4.0, 0.30)):
            vname = SectionPolarBank.flap_name("BASE", 0.75, delta)
            bank.data[vname] = _polar(vname, -3.0 + da0, 1.40 + dcl)
            bank.add_flap_variant("BASE", 0.75, delta, vname)
    return bank


def test_interpolacao_pela_deflexao():
    bank = _bank()
    base = bank.cl_max("BASE", "BASE", 0.0, 2e5)
    up = bank.cl_max("BASE", "BASE", 0.0, 2e5, flap=(0.75, -10.0))
    half = bank.cl_max("BASE", "BASE", 0.0, 2e5, flap=(0.75, -5.0))
    assert up < base - 0.2
    assert half == pytest.approx(0.5 * (base + up), abs=1e-6)
    # Fora da faixa satura na deflexão extrema; dobradiça sem variantes = base.
    assert bank.cl_max("BASE", "BASE", 0.0, 2e5, flap=(0.75, -20.0)) == pytest.approx(up)
    assert bank.cl_max("BASE", "BASE", 0.0, 2e5, flap=(0.60, -10.0)) == pytest.approx(base)
    assert bank.zero_lift("BASE", "BASE", 0.0, 2e5, flap=(0.75, -10.0)) > bank.zero_lift("BASE", "BASE", 0.0, 2e5)


def _flying_wing():
    elevon = ControlSurface(name="elevon", hinge_chord=0.75, y_start=0.1, y_end=1.0)
    wing = LiftingSurface("asa", SURFACE_WING, [Section(0.0, 0.40, airfoil="BASE"),
                                                Section(1.0, 0.40, airfoil="BASE")],
                          n_span=16, n_chord=8, controls=[elevon])
    return Aircraft(name="voadora", surfaces=[wing], cg_x=0.06)


def test_flap_hinges_encontra_perfis_com_comando():
    assert flap_hinges(_flying_wing()) == {"BASE": [0.75]}


def test_trimada_usa_o_clmax_do_perfil_defletido():
    cfg = Analysis3DConfig(alpha_min=2, alpha_max=6, alpha_step=2, nonlinear_lift=True)
    plane = _flying_wing()
    without = AircraftAnalyzer(plane, _bank(False), cfg, trim_control="elevon").evaluate(6.0)
    with_f = AircraftAnalyzer(plane, _bank(True), cfg, trim_control="elevon").evaluate(6.0)
    assert with_f.deflection < -1.0                      # trima com o elevon para cima
    covered = [k for k, s in enumerate(with_f.strips) if 0.15 < abs(s.y) < 0.95]
    free = [k for k, s in enumerate(with_f.strips) if abs(s.y) < 0.08]
    assert covered
    # Nas faixas com elevon o clmax cai com a deflexão; fora delas não muda.
    for k in covered:
        assert with_f.strips[k].cl_max < without.strips[k].cl_max - 0.02
    for k in free:
        assert with_f.strips[k].cl_max == pytest.approx(without.strips[k].cl_max, abs=1e-9)
    # E a margem até o estol fica menor.
    assert with_f.min_margin < without.min_margin
    assert math.isfinite(with_f.cl)


def test_sem_variantes_nada_muda():
    cfg = Analysis3DConfig(alpha_min=2, alpha_max=6, alpha_step=2, nonlinear_lift=True)
    plane = _flying_wing()
    a = AircraftAnalyzer(plane, _bank(False), cfg, trim_control="elevon").evaluate(4.0)
    b = AircraftAnalyzer(plane, _bank(False), cfg, trim_control="elevon").evaluate(4.0)
    assert a.cl == pytest.approx(b.cl)


def test_eficacia_viscosa_do_comando():
    from aircraft.strip import ControlEffectiveness, thin_flap_tau

    assert thin_flap_tau(0.75) == pytest.approx(0.609, abs=0.002)
    eff = ControlEffectiveness(_bank(), _flying_wing(), 2e5)
    k = eff.factor("elevon", -10.0)
    # Banco sintético: Δα0 de 4° para 10° de flape → Δcl 0,42 contra 0,67 do perfil fino.
    assert k == pytest.approx(0.105 * 4.0 / (2 * math.pi * thin_flap_tau(0.75) * math.radians(10.0)), rel=0.05)
    assert eff.scale({"elevon": -10.0})["elevon"] == pytest.approx(-10.0 * k)
    assert ControlEffectiveness(_bank(False), _flying_wing(), 2e5).factor("elevon", -10.0) == 1.0


def test_trimagem_usa_a_eficacia_viscosa():
    cfg = Analysis3DConfig(alpha_min=2, alpha_max=6, alpha_step=2, nonlinear_lift=True)
    plane = _flying_wing()
    thin = AircraftAnalyzer(plane, _bank(False), cfg, trim_control="elevon").evaluate(6.0)
    visc = AircraftAnalyzer(plane, _bank(True), cfg, trim_control="elevon").evaluate(6.0)
    # Comando menos eficaz: precisa de mais deflexão para o mesmo equilíbrio.
    assert abs(visc.deflection) > abs(thin.deflection) * 1.2
    assert abs(visc.cm) < 2e-3

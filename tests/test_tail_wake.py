"""Esteira da asa no profundor: downwash, eficiência e posição."""

from __future__ import annotations

import math

import pytest

from aircraft.tail_wake import analyze_tail_wake, save_report, viscous_wake
from tests.test_controls import plane_with_controls


@pytest.fixture(scope="module")
def result():
    return analyze_tail_wake(plane_with_controls(), list(range(-4, 13, 2)), reference_alpha=4.0)


def test_downwash_matches_classic_estimate(result):
    # Profundor quase no plano da asa e a ~2 cordas: 2CLα/πA é uma boa referência.
    assert 0.35 < result.depsilon < 0.65
    assert abs(result.depsilon / result.depsilon_classic - 1) < 0.25


def test_efficiency_is_one_minus_depsilon(result):
    assert result.efficiency == pytest.approx(1 - result.depsilon, abs=0.05)
    assert result.cla_tail_installed < result.cla_tail_isolated


def test_symmetric_plane_has_no_downwash_at_zero(result):
    zero = next(p for p in result.points if p.alpha == 0)
    assert abs(zero.epsilon) < 1e-3
    assert zero.alpha_tail == pytest.approx(0.0, abs=1e-3)


def test_spanwise_downwash_is_smooth(result):
    ref = result.reference_point()
    assert ref.epsilon_strips.max() - ref.epsilon_strips.min() < 0.3 * abs(ref.epsilon)


def test_tail_crosses_wake_as_alpha_grows(result):
    clear = [p.clearance for p in result.points]
    assert all(b < a for a, b in zip(clear, clear[1:]))
    assert any(p.in_wake for p in result.points)
    assert min(p.q_ratio for p in result.points) < 0.95
    assert result.warnings


def test_raising_tail_reduces_downwash_and_increases_margin(result):
    base = {c.arm_factor: c for c in result.positions if c.dz == 0}
    high = {c.arm_factor: c for c in result.positions if c.dz == max(result.position_dz)}
    assert high[1.0].depsilon < base[1.0].depsilon
    assert high[1.0].static_margin > base[1.0].static_margin
    # Braço maior: mais margem.
    assert base[1.2].static_margin > base[1.0].static_margin > base[0.8].static_margin


def test_viscous_wake_grows_and_decays():
    h1, l1 = viscous_wake(0.012, 0.2, 0.25)
    h2, l2 = viscous_wake(0.012, 1.0, 0.25)
    assert h2 > h1 and l2 < l1
    assert viscous_wake(0.0, 1.0, 0.25) == (0.0, 0.0)


def test_report(tmp_path, result):
    files = save_report(result, plane_with_controls(), tmp_path)
    assert files["html"].is_file()
    assert (tmp_path / "figuras" / "esteira_downwash.png").is_file()
    assert math.isfinite(result.np_shift) and result.np_shift > 0

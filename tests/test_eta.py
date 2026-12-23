"""Estimativa de tempo das análises (core/eta.py)."""

import math

import pytest

from core.eta import RunClock, clock, expected_total, normal, remember, rough


def _play(clk, plan, speed=1.0, upto=1e9, items=None):
    """Roda ``plan`` (etapa, segundos) devolvendo as estimativas a cada segundo."""
    t, out = 0.0, []
    total = sum(s for _n, s in plan) * speed
    for name, secs in plan:
        clk.stage(name)
        end = t + secs * speed
        k = 0
        while t < end - 1e-9 and t < upto:
            t += 1.0
            k += 1
            clk.tick(t)
            if items and name in items:
                clk.progress(int(items[name] * k / (secs * speed)), items[name])
            out.append((t, clk.estimate(), total - t))
    return out


PLAN = [("Polares", 20), ("VLM", 60), ("Figuras", 10), ("Relatório", 5)]


def test_first_run_only_promises_the_counted_stage():
    c = RunClock()
    c.stage("Polares")
    c.tick(4.0)
    e = c.estimate()
    assert math.isnan(e.remaining) and math.isnan(e.fraction)
    c.progress(0, 10)
    for k in range(1, 6):
        c.tick(4.0 + 2 * k)
        c.progress(k, 10)
    e = c.estimate()
    assert not e.whole and e.remaining == pytest.approx(10.0, abs=0.5) and e.fraction == pytest.approx(0.5)


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_second_run_estimates_the_whole_and_follows_the_pace(speed):
    first = RunClock()
    _play(first, PLAN)
    c = RunClock([first.finished()])
    seen = _play(c, PLAN, speed)
    fr = [e.fraction for _t, e, _r in seen]
    assert all(e.whole for _t, e, _r in seen) and fr == sorted(fr) and fr[-1] <= 0.99
    # Depois da primeira etapa a conta já corrigiu o ritmo.
    for t, e, real in seen:
        if t > 22 * speed and real > 5:
            assert e.remaining == pytest.approx(real, rel=0.45, abs=6)


def test_more_items_stretch_the_estimate():
    first = RunClock()
    _play(first, PLAN, items={"Polares": 10})
    c = RunClock([first.finished()])
    c.stage("Polares")
    c.tick(1.0)
    small = c.estimate().remaining
    c.progress(0, 30)                              # agora são 30 perfis
    assert c.estimate().remaining > small + 25


def test_skipped_and_repeated_stages():
    long = [["início", 0, 0], ["análise completa", 100, 0], ["vlm", 20, 0], ["figuras", 5, 0]]
    c = RunClock([long])
    c.stage("VLM")                                 # a análise completa já estava pronta
    c.tick(1.0)
    assert c.estimate().remaining < 40
    short = [["início", 0, 0], ["vlm", 20, 0], ["figuras", 5, 0]]
    assert RunClock([long, short])._reference()[0] is not None
    d = RunClock([long, short])
    d.stage("VLM")
    assert d._reference()[0] == [[n, float(t), k] for n, t, k in short]


def test_overrun_never_says_zero_and_store_is_bounded():
    c = RunClock([[["início", 0, 0], ["vlm", 10, 0]]])
    c.stage("VLM")
    c.tick(60.0)
    e = c.estimate()
    assert e.remaining > 3 and e.fraction <= 0.99
    store = {}
    for k in range(7):
        store = remember(store, "p", [["a", float(k), 0]])
    assert len(store["p"]) == 4 and store["p"][0][0][1] == 6.0 and expected_total(store["p"]) == 5.0
    assert math.isnan(expected_total([]))


def test_texts():
    assert clock(45) == "45 s" and clock(125) == "2 min 05 s" and clock(4320) == "1 h 12 min"
    assert rough(123) == "2 min 00 s" and rough(47) == "45 s"
    assert normal("α = 12,5°") == normal("α = -3°")

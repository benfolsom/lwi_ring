"""Return-line longitudinal map of the stored electrons (recirc.py). One test, guarding the sign of the map."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from lwi_ring.driver import RECYCLE_DEFAULTS
from lwi_ring.recirc import ReturnLine


def _line(**kw):
    cfg = SimpleNamespace(seed=1, **dict(RECYCLE_DEFAULTS, recirc_long=True, **kw))
    return ReturnLine(cfg)


def test_uncorrected_bunch_stretches_and_ideal_correction_is_exact():
    """Catches a sign error in the free-space force or the slip (the bunch would compress, or the head would be braked): with the
    force uncorrected the head must gain energy and run ahead, the line must lengthen, and the charge factor must deviate from 1;
    with an ideal waveform every slice must stay exactly on its proton, so the charge factor is exactly 1 (the stand-in limit)."""
    g = 1 + 400 / 938.272
    beta = np.sqrt(1 - 1 / g**2)
    u = np.sort(np.random.default_rng(2).normal(0, 72.0, 20000))
    pop, fb = np.full(len(u), 7.76e14 / len(u)), np.ones(len(u))
    bad = _line(recirc_gain_error=1.0, recirc_kernel_m=8.0)
    bad.create("a", len(u))
    bad.run_pass("a", 0, u, pop, fb, g, beta)
    head = u > 100
    assert bad.d["a"][0][head].mean() > 1e3 / 511e3 and bad.d["a"][0][u < -100].mean() < -1e3 / 511e3
    assert bad.s["a"][0][head].mean() > 0 > bad.s["a"][0][u < -100].mean()
    assert bad.last["a"]["length_ratio"] > 1.05 and bad.last["a"]["line_error_rms"] > 0.05
    ideal = _line(recirc_kernel_m=8.0)
    ideal.create("a", len(u))
    for _ in range(3):
        ideal.run_pass("a", 0, u, pop, fb, g, beta)
    assert not ideal.s["a"].any() and not ideal.d["a"].any() and (ideal.c["a"] == 1.0).all()

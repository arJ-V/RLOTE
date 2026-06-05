"""Unit tests for the price process and impact model (no RL, no env)."""

from __future__ import annotations

import numpy as np

from env.impact_model import LinearImpactModel
from env.price_process import ABMPriceProcess, SignalPriceProcess


def test_temporary_penalty_signs_and_noop():
    m = LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01, tau=1.0)
    assert m.temporary_penalty(0.0) == 0.0
    # selling incurs a positive concession (you receive less than mid)
    assert m.temporary_penalty(10_000) > 0.0
    assert m.execution_price(100.0, 10_000) < 100.0
    # symmetric for buys (negative n) -> negative penalty, pay above mid
    assert m.temporary_penalty(-10_000) < 0.0


def test_expected_cost_matches_independent_hand_formula():
    X, N = 1_000_000.0, 50
    m = LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01, tau=1.0)
    twap = np.full(N, X / N)

    permanent = 0.5 * m.gamma * X**2
    fixed = m.epsilon * X
    temporary = (m.eta / m.tau - 0.5 * m.gamma) * np.sum(twap**2)
    expected = permanent + fixed + temporary

    assert np.isclose(m.expected_cost(twap, X), expected, rtol=1e-12)


def test_eta_tilde_positive_for_default_params():
    m = LinearImpactModel()
    assert m.eta_tilde > 0.0


def test_abm_increment_std_matches_sigma():
    proc = ABMPriceProcess(s0=100.0, sigma_per_step=0.1)
    rng = np.random.default_rng(0)
    state = proc.reset(rng)
    deltas = []
    for _ in range(200_000):
        d, state = proc.increment(state, rng)
        deltas.append(d)
    deltas = np.asarray(deltas)
    assert abs(deltas.mean()) < 5e-3          # zero drift
    assert np.isclose(deltas.std(), 0.1, rtol=0.02)
    assert not proc.has_signal
    assert proc.observe_signal(state) == 0.0


def test_signal_process_is_ar1_and_predicts_next_move():
    proc = SignalPriceProcess(
        s0=100.0, sigma_per_step=0.1, phi=0.5, signal_sigma=1.0, beta=0.05
    )
    rng = np.random.default_rng(1)
    state = proc.reset(rng)

    signals, deltas = [], []
    for _ in range(300_000):
        signals.append(proc.observe_signal(state))   # I_{k-1}, observed now
        d, state = proc.increment(state, rng)         # delta driven by I_{k-1}
        deltas.append(d)

    signals = np.asarray(signals)
    deltas = np.asarray(deltas)

    # stationary std of the AR(1) imbalance ~ signal_sigma
    assert np.isclose(signals.std(), 1.0, rtol=0.05)
    # the observed signal positively predicts the upcoming mid move
    corr = np.corrcoef(signals, deltas)[0, 1]
    assert corr > 0.02
    # ... but the signal is weak: it explains only a small slice of variance
    assert corr < 0.5
    assert proc.has_signal


def test_signal_drift_sign_follows_imbalance():
    """A large positive imbalance should, on average, push the mid up."""
    proc = SignalPriceProcess(sigma_per_step=0.1, phi=0.5, signal_sigma=1.0, beta=0.05)
    rng = np.random.default_rng(2)
    pos = [proc.increment({"signal": 3.0}, rng)[0] for _ in range(50_000)]
    neg = [proc.increment({"signal": -3.0}, rng)[0] for _ in range(50_000)]
    assert np.mean(pos) > np.mean(neg)

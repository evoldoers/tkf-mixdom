"""Statistical consistency test: Holmes-Rubin expected sufficient statistics.

Validates that the analytic Holmes-Rubin formulas (expected dwell times and
transition counts for endpoint-conditioned CTMCs) agree with Monte Carlo
simulation of CTMC paths.

Test 1: Dwell times sum to t.
Test 2: Simulated path statistics converge to analytic expectations.
Test 3: Multiple parameter regimes (short/long times, different models).
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import (
    rate_matrix_jc69, transition_matrix,
    holmes_rubin_expected_stats,
)


def simulate_ctmc_path(rng_seed, Q, t, start_state):
    """Simulate a CTMC path from start_state for time t.

    Returns:
        dwell_times: (n,) time spent in each state
        transition_counts: (n, n) number of transitions between states
    """
    n = Q.shape[0]
    Q_np = np.array(Q)
    rng = np.random.RandomState(rng_seed)

    dwell_times = np.zeros(n)
    trans_counts = np.zeros((n, n))

    current = start_state
    elapsed = 0.0

    while elapsed < t:
        rate = -Q_np[current, current]
        if rate < 1e-30:
            dwell_times[current] += t - elapsed
            break
        wait = rng.exponential(1.0 / rate)
        if elapsed + wait >= t:
            dwell_times[current] += t - elapsed
            break
        dwell_times[current] += wait
        elapsed += wait

        # Choose next state
        probs = Q_np[current].copy()
        probs[current] = 0
        probs = probs / probs.sum()
        next_state = rng.choice(n, p=probs)
        trans_counts[current, next_state] += 1
        current = next_state

    return dwell_times, trans_counts, current


def monte_carlo_expected_stats(Q, t, a, b, n_samples=50000):
    """Monte Carlo estimate of expected dwell times and transition counts
    for paths from a to b in time t.

    Uses rejection sampling: simulate paths from a, keep only those ending in b.
    """
    n = Q.shape[0]
    Q_np = np.array(Q)
    M = np.array(transition_matrix(Q, t))

    total_dwell = np.zeros(n)
    total_trans = np.zeros((n, n))
    accepted = 0

    for seed in range(n_samples):
        dwell, trans, end_state = simulate_ctmc_path(seed, Q_np, t, a)
        if end_state == b:
            total_dwell += dwell
            total_trans += trans
            accepted += 1

    if accepted == 0:
        return None, None, 0

    return total_dwell / accepted, total_trans / accepted, accepted


# --- Tests ---

PARAM_REGIMES = [
    (4, 0.5, 0, 0, "JC69_short_same"),
    (4, 0.5, 0, 1, "JC69_short_diff"),
    (4, 2.0, 0, 0, "JC69_long_same"),
    (4, 2.0, 0, 1, "JC69_long_diff"),
    (4, 1.0, 0, 0, "JC69_mid_same"),
]


@pytest.mark.parametrize("alphabet,t,a,b,name", PARAM_REGIMES)
def test_dwell_times_sum_to_t(alphabet, t, a, b, name):
    """Analytic dwell times should sum to t."""
    Q, pi = rate_matrix_jc69(alphabet)
    w_hat, _ = holmes_rubin_expected_stats(Q, pi, t, a, b)
    assert jnp.isclose(w_hat.sum(), t, atol=1e-4), \
        f"{name}: dwell sum={w_hat.sum()}, expected {t}"


@pytest.mark.parametrize("alphabet,t,a,b,name", PARAM_REGIMES[:3])
def test_analytic_vs_monte_carlo(alphabet, t, a, b, name):
    """Analytic should match Monte Carlo within sampling error."""
    Q, pi = rate_matrix_jc69(alphabet)
    w_analytic, u_analytic = holmes_rubin_expected_stats(Q, pi, t, a, b)

    w_mc, u_mc, n_accepted = monte_carlo_expected_stats(Q, t, a, b, n_samples=30000)
    if n_accepted < 100:
        pytest.skip(f"Too few accepted samples ({n_accepted})")

    # Relative tolerance scales with 1/sqrt(n_accepted); use generous multiplier
    tol = 10.0 / np.sqrt(n_accepted)
    for i in range(alphabet):
        if w_analytic[i] > 0.02:
            rel_err = abs(float(w_mc[i] - w_analytic[i])) / float(w_analytic[i])
            assert rel_err < tol, \
                f"{name}: dwell[{i}] analytic={w_analytic[i]:.4f} mc={w_mc[i]:.4f} rel_err={rel_err:.4f}"

    # Transition counts
    for i in range(alphabet):
        for j in range(alphabet):
            if i == j:
                continue
            if u_analytic[i, j] > 0.02:
                rel_err = abs(float(u_mc[i, j] - u_analytic[i, j])) / float(u_analytic[i, j])
                assert rel_err < tol, \
                    f"{name}: u[{i},{j}] analytic={u_analytic[i,j]:.4f} mc={u_mc[i,j]:.4f}"

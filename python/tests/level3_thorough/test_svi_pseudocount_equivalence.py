"""Verify the pseudocount-space SVI update is numerically identical to
the data-only EMA + prior-at-M-step formulation used in train_svi_bw.

This is the complement of tests/test_svi_ema_prior_equivalence.py: that
test verifies equivalence for one parameter group at a time with manually
written formulas; this test exercises the ``pseudocounts.py`` module's
generic dict-based update against the code's inline EMA logic.

Math reference: tkf/svb-convergence.tex §Pseudocount representation,
equation (eq:ema-pseudocount).
"""
from __future__ import annotations

import numpy as np

from tkfmixdom.jax.train.pseudocounts import (
    ema_update_pseudocount, ema_weight_history, ess_from_weights,
    lift_to_pseudocount, log_J_dirichlet, log_J_gamma_pair,
    lower_to_running,
)


def _ema_data(prev: dict, batch: dict, scale: float, eta: float) -> dict:
    """Code-form EMA: running = (1-η) prev + η * scale * batch.
    Matches train_pfam.py::train_svi_bw at lines 4663-4685."""
    out = {}
    for k, b in batch.items():
        if k in prev:
            out[k] = (1 - eta) * np.asarray(prev[k], dtype=float) \
                     + eta * scale * np.asarray(b, dtype=float)
        else:
            # First appearance of key: equivalent to η_0 = 1
            out[k] = scale * np.asarray(b, dtype=float)
    for k, v in prev.items():
        if k not in out:
            out[k] = np.asarray(v, dtype=float).copy()
    return out


def test_pseudocount_ema_equivalent_to_data_ema_plus_prior():
    """α̃ updated in pseudocount space == (data running + prior) at every iter.

    Simulates a stream of 20 batches over a flat-dict of suff stats with
    multiple array keys, Dirichlet-like priors, and a realistic SVB step
    size schedule. Asserts the two representations agree to 1e-12 at
    every iter."""
    rng = np.random.default_rng(42)
    N = 1137844  # d3f1c10 pfam scale
    B = 50
    scale = N / B
    tau, kappa = 10.0, 0.7
    p_true_A = np.array([0.1, 0.2, 0.3, 0.4])
    p_true_B = np.array([0.5, 0.3, 0.2])

    prior = {
        'A': np.array([1.0, 1.5, 0.5, 2.0]),   # Dirichlet pseudocounts
        'B': np.array([2.0, 2.0, 2.0]),
        'scalar': 3.5,
    }

    # State: code-form (data-only EMA) and paper-form (α̃ EMA):
    running = {}            # code: s_k
    alpha_tilde = {}        # paper: α̃_k

    # Match the first-iter branch: both start from just "scale * batch_1"
    # in the corresponding representation.
    for k_iter in range(20):
        eta = (k_iter + tau) ** (-kappa)
        batch = {
            'A': rng.multinomial(B, p_true_A).astype(float),
            'B': rng.multinomial(B, p_true_B).astype(float),
            'scalar': float(rng.uniform(0, 5)),
        }

        running = _ema_data(running, batch, scale, eta)
        alpha_tilde = ema_update_pseudocount(
            alpha_tilde, prior, batch, scale, eta)

        # For iter 0 (first batch), the code-form convention is
        #   running = scale * batch         (eta_0 effectively = 1)
        # while the paper-form, using the same eta_0, gives
        #   α̃ = α_prior + scale * batch.
        # So at every iter, the invariant α̃ == running + prior holds iff
        # both branches used matching initialisations. Our
        # ema_update_pseudocount initialises missing keys as
        # α_prior + scale · batch, which matches running + prior at iter 0.
        for key in batch:
            lhs = np.asarray(alpha_tilde[key], dtype=float)
            rhs = np.asarray(running[key], dtype=float) + \
                  np.asarray(prior[key], dtype=float)
            assert np.allclose(lhs, rhs, atol=1e-12), (
                f"iter {k_iter}, key {key}: α̃={lhs} running+prior={rhs}")


def test_lift_lower_roundtrip():
    """lift_to_pseudocount and lower_to_running are inverses."""
    rng = np.random.default_rng(0)
    running = {
        'x': rng.normal(size=(3, 4)),
        'y': [rng.normal(size=5) for _ in range(3)],
    }
    prior = {
        'x': rng.uniform(size=(3, 4)),
        'y': [rng.uniform(size=5) for _ in range(3)],
    }
    lifted = lift_to_pseudocount(running, prior)
    restored = lower_to_running(lifted, prior)
    for k in running:
        a = running[k]
        b = restored[k]
        if isinstance(a, list):
            for x, y in zip(a, b):
                assert np.allclose(x, y, atol=1e-12)
        else:
            assert np.allclose(a, b, atol=1e-12)


def test_ema_weight_history_sums_to_less_than_one():
    """Σ w_{j,K} = 1 − Π(1 − η_i) ≤ 1 with equality iff some η_i = 1."""
    etas = [(k + 10.0) ** (-0.7) for k in range(50)]
    w = ema_weight_history(etas)
    s = sum(w)
    prod = np.prod([1.0 - e for e in etas])
    assert abs(s - (1.0 - prod)) < 1e-12
    # For this κ = 0.7 schedule, ~99% of mass accumulated by iter 50:
    assert s > 0.99


def test_ess_monotone_increasing_with_k():
    """For a decaying step-size schedule, ESS_K is non-decreasing in K."""
    etas = [(k + 10.0) ** (-0.7) for k in range(50)]
    ess_vals = []
    for K in range(1, 51):
        w = ema_weight_history(etas[:K])
        ess_vals.append(ess_from_weights(w))
    for i in range(1, len(ess_vals)):
        # Allow small numerical noise
        assert ess_vals[i] >= ess_vals[i - 1] - 1e-9, (
            f"ESS decreased from iter {i-1} to {i}: "
            f"{ess_vals[i-1]} → {ess_vals[i]}")


def test_ess_matches_theorist_table_for_d3f1c10():
    """ESS values at iters 5, 10, 15, 20 should roughly match the table
    produced by the svb-theorist agent for τ=10, κ=0.7, B=50:
        iter 5  → ESS ≈ 4.84 batches
        iter 10 → ESS ≈ 9.06
        iter 15 → ESS ≈ 12.65
        iter 20 → ESS ≈ 15.77
    (Theorist note ref: memory/bias_diagnosis_d3f1c10.md)"""
    etas = [(k + 10.0) ** (-0.7) for k in range(50)]
    targets = {5: 4.84, 10: 9.06, 15: 12.65, 20: 15.77}
    for K, expected in targets.items():
        w = ema_weight_history(etas[:K])
        ess = ess_from_weights(w)
        assert abs(ess - expected) < 0.5, (
            f"iter {K}: ESS {ess:.2f} differs from theorist {expected} "
            f"by > 0.5 (tolerance for rounding in theorist table)")


def test_log_J_dirichlet_matches_dirichlet_density():
    """log_J_dirichlet(α̃, θ) = Σ (α̃_i − 1) log θ_i matches the Dirichlet
    kernel on a simplex."""
    rng = np.random.default_rng(7)
    alpha_tilde = rng.uniform(1.0, 10.0, size=5)
    theta = rng.dirichlet(np.ones(5))
    direct = np.sum((alpha_tilde - 1.0) * np.log(theta))
    assert abs(log_J_dirichlet(alpha_tilde, theta) - float(direct)) < 1e-12


def test_log_J_gamma_pair_matches_bdi_joint():
    """log_J_gamma_pair matches the BDI joint MAP objective used to
    derive eq:kappa-quadratic in tkf.tex."""
    import math
    alpha_B, alpha_D, alpha_S = 3.0, 5.0, 10.0
    L, M, T = 7.0, 2.0, 1.5
    lam, mu = 0.15, 0.20
    kappa = lam / mu
    expected = ((alpha_B - 1.0) * math.log(lam)
                + (alpha_D - 1.0) * math.log(mu)
                - lam * (alpha_S + T) - mu * alpha_S
                + L * math.log(kappa) + M * math.log(1.0 - kappa))
    got = log_J_gamma_pair(alpha_B, alpha_D, alpha_S, L, M, T, lam, mu)
    assert abs(got - expected) < 1e-12

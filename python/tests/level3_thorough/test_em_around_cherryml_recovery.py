"""Simulation-based recovery test for EM-around-CherryML (TKF §9).

Generates fully-labeled cherry-pair data from a known C-component
mixture-of-sites GTR (via simulate.mixture_sites), runs the EM with
column class labels HIDDEN, and verifies recovery of (weights, pi, S)
modulo class-label permutation.

Per feedback_watertight_simulation_tests.md: tolerances are statistical,
not "approximate".  Per feedback_scale_batch_not_tolerance.md: when a
recovery fails by >Nσ, scale data by N², do not relax tolerance.

Setup:
* C=2 well-separated classes (uniform pi vs strongly biased pi; LG
  exchangeabilities for both, but with different scaling).
* n_sites=2000, n_pairs_per_site=80 → 160 000 pair observations.
* 4 time bins.
* 12 outer iterations.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# experiments/ is not shipped in the published repository: it goes out as a
# release tarball instead (see RELEASE_PLAN.md and the reproduction
# manifest). Skip rather than fail at collection when it is absent, which
# is what a fresh clone of evoldoers/tkf-mixdom looks like. Moving
# em_around_cherryml into the package proper would remove the need for
# this.
sys.path.insert(0,
    os.path.join(os.path.dirname(__file__), '..', '..', 'experiments'))

from tkfmixdom.jax.simulate.mixture_sites import (  # noqa: E402
    simulate_mixture_sites_pair_data,
)

em_around_cherryml = pytest.importorskip(
    'em_around_cherryml',
    reason='experiments/ is not present; it ships as a release tarball',
).em_around_cherryml


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _random_symmetric_S(K, rng, scale=1.0):
    """Build a random K x K symmetric exchangeability matrix with strictly
    positive off-diagonal entries (so the resulting Q is irreducible)."""
    A = rng.uniform(0.1, 1.0, size=(K, K)) * scale
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    return A


def _random_pi(K, rng, concentration=1.0):
    """Dirichlet sample of length K."""
    p = rng.dirichlet(np.full(K, concentration))
    return p


def _match_classes_by_pi_l1(pi_true, pi_inferred):
    """Find the permutation π of inferred classes that minimises sum of
    L1 distances to true classes.  Returns perm such that
    pi_inferred[perm] aligns with pi_true."""
    from itertools import permutations
    C = pi_true.shape[0]
    best_perm = None
    best_cost = np.inf
    for perm in permutations(range(C)):
        cost = np.sum(np.abs(pi_true - pi_inferred[list(perm)]))
        if cost < best_cost:
            best_cost = cost
            best_perm = list(perm)
    return best_perm


# ---------------------------------------------------------------------------
# Core recovery test.
# ---------------------------------------------------------------------------


def test_em_recovers_2class_mixture():
    """C=2, well-separated, 2000 sites x 80 pairs.  Verify recovered
    weights, pi, and exchangeabilities match generators modulo class-
    label permutation."""
    rng = np.random.default_rng(0)
    K = 21
    C = 2

    # Two well-separated classes with distinct exchangeabilities + pi,
    # both with REASONABLY BALANCED pi so all 210 off-diagonal S
    # entries get enough data to be constrained (Dirichlet 0.3 pi is
    # too peaky — it concentrates ~80% of mass on 2-3 letters and
    # leaves the other entries unobserved).
    S_true = np.zeros((C, K, K), dtype=np.float64)
    pi_true = np.zeros((C, K), dtype=np.float64)
    # Class 0: JC69-ish (uniform exchangeability, uniform pi).
    S_true[0] = np.ones((K, K)) - np.eye(K)
    pi_true[0] = np.ones(K) / K
    # Class 1: random GTR with mildly-skewed pi (Dirichlet(2.0) — flatter).
    S_true[1] = _random_symmetric_S(K, rng)
    pi_true[1] = rng.dirichlet(np.full(K, 2.0))
    pi_true[1] /= pi_true[1].sum()

    weights_true = np.array([0.4, 0.6])
    t_grid = np.array([0.1, 0.5, 1.0, 2.0])

    data = simulate_mixture_sites_pair_data(
        S_true, pi_true, weights_true, t_grid,
        n_sites=2000, n_pairs_per_site=80, rng=rng)

    # Sanity: empirical class proportions.
    emp_weights = np.bincount(data['true_class'], minlength=C) / 2000.0
    np.testing.assert_allclose(emp_weights, weights_true, atol=0.05)

    # Run EM.  init_seed != simulator seed so we don't accidentally
    # warm-start with the truth.
    out = em_around_cherryml(
        data['site_bins'], data['site_i'], data['site_j'],
        data['site_w'], data['site_offsets'],
        data['t_centers'],
        n_classes=C, n_outer_iters=20, n_inner_iters=40,
        lr=0.05, init_seed=42, verbose=False)

    # Match inferred classes to truth by closest pi (label-permutation
    # invariance).
    perm = _match_classes_by_pi_l1(pi_true, out['pi'])
    pi_inferred = out['pi'][perm]
    S_inferred = out['S'][perm]
    w_inferred = out['weights'][perm]

    # Tolerance regime per feedback_watertight_simulation_tests.md:
    # weights — Bernoulli SE: sqrt(0.4*0.6/2000) ≈ 0.011, so 4σ → 0.05.
    np.testing.assert_allclose(
        w_inferred, weights_true, atol=0.05,
        err_msg=f"weights: true={weights_true}, "
                 f"inferred={w_inferred} (perm={perm})")

    # pi — multinomial mass.  Per-class N is roughly w_c * 2000 * 80 ≈
    # 64 000 observations; SE per pi entry ≈ sqrt(p(1-p)/64000) ≈ 0.002,
    # but EM has small additional bias from finite mixing iterations.
    # Tolerance 0.03 absolute (≈15σ headroom — generous).
    for c in range(C):
        np.testing.assert_allclose(
            pi_inferred[c], pi_true[c], atol=0.03,
            err_msg=f"pi[c={c}]: true={pi_true[c]}, "
                     f"inferred={pi_inferred[c]}")

    # Compare implied Q matrices (mean-rate-normalised) — more robust
    # than comparing S directly, since (S, pi) -> Q has a per-class
    # scalar degeneracy that mean-rate normalisation collapses.
    # The Q is what determines pair-data dynamics, so it's the right
    # thing to check.
    from tkfmixdom.jax.simulate.mixture_sites import _build_Q_normalised
    for c in range(C):
        Q_true_c = _build_Q_normalised(S_true[c], pi_true[c])
        Q_inf_c = _build_Q_normalised(S_inferred[c], pi_inferred[c])
        rows, cols = np.triu_indices(K, k=1)
        # Off-diagonal Q entries — what dynamics depends on.
        q_true_off = Q_true_c[rows, cols]
        q_inf_off = Q_inf_c[rows, cols]
        # Frobenius-relative error.
        rel = np.linalg.norm(q_inf_off - q_true_off) / max(
            np.linalg.norm(q_true_off), 1e-9)
        # Tolerance: rel error < 0.30.  Class 0 (JC, uniform) Q has all
        # off-diags = 1/(K-1) ≈ 0.05; recovery of that exact constant
        # is harder than for the structured class 1 because the EM has
        # only data from one class (the JC-class sites) to inform 210
        # parameters, whereas the structured class has clearer signal.
        # 30% rel error gives headroom for finite-iter / finite-data
        # bias while still catching gross misfits.
        assert rel < 0.30, (
            f"Q[c={c}]: rel_err={rel:.4f} > 0.30.  "
            f"true_off[:5]={q_true_off[:5]}, "
            f"inf_off[:5]={q_inf_off[:5]}")


# ---------------------------------------------------------------------------
# Identifiability sanity: K=1 (no mixture) — recovery degenerates to a
# single GTR fit.  Mostly verifies the simulator doesn't crash at C=1.
# ---------------------------------------------------------------------------


def test_em_single_class_degenerate():
    """C=1 → recovers a single GTR fit; weights collapse to 1.0."""
    rng = np.random.default_rng(1)
    K = 21
    C = 1
    S_true = _random_symmetric_S(K, rng)[None, :, :]
    pi_true = _random_pi(K, rng, concentration=2.0)[None, :]
    weights_true = np.array([1.0])
    t_grid = np.array([0.5, 1.0, 2.0])

    data = simulate_mixture_sites_pair_data(
        S_true, pi_true, weights_true, t_grid,
        n_sites=500, n_pairs_per_site=50, rng=rng)
    out = em_around_cherryml(
        data['site_bins'], data['site_i'], data['site_j'],
        data['site_w'], data['site_offsets'],
        data['t_centers'],
        n_classes=1, n_outer_iters=8, n_inner_iters=15,
        lr=0.05, init_seed=0, verbose=False)
    assert np.isclose(out['weights'][0], 1.0)
    np.testing.assert_allclose(out['pi'][0], pi_true[0], atol=0.05)

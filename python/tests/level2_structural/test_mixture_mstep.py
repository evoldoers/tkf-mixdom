"""Tests for the per-class gamma_c + shared S_exch M-step (substitution-mstep.tex sec:mstep-mixture).

Verifies the closed-form alternating updates from Holmes-Rubin per-class
sufficient statistics against synthetic data with known parameters.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import (
    holmes_rubin_expected_stats,
    transition_matrix,
)


AA = 20
SEED = 0


def _build_lg_S_pi():
    from tkfmixdom.jax.distill.maraschino import get_lg08
    S, pi = get_lg08()
    S = np.array(S)
    pi = np.array(pi)
    pi = pi / pi.sum()
    np.fill_diagonal(S, 0.0)
    S = (S + S.T) / 2.0
    return S, pi


def _build_class_Q(gamma, S, pi):
    Q = gamma * S * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    Q[np.diag_indices(AA)] = -Q.sum(axis=1)
    return Q


def _simulate_match_counts(gamma_true, S, pi_c, t, n_pairs, rng):
    """Simulate match-count table cm[a,b] for a single class."""
    Q = _build_class_Q(gamma_true, S, pi_c)
    P = np.array(transition_matrix(jnp.array(Q), t))
    # Joint p(a,b) = pi_c[a] * P[a,b]
    joint = pi_c[:, None] * P
    joint = joint / joint.sum()
    flat = joint.reshape(-1)
    samples = rng.multinomial(n_pairs, flat)
    return samples.reshape(AA, AA).astype(float)


def _gamma_mstep(cm_per_class, pi_per_class, S_shared, gamma_old, t):
    """Apply the F81-style gamma_c update from eq:mix-gamma-update.

    Returns: gamma_new (un-normalized).
    """
    n_cls = cm_per_class.shape[0]
    S_off = S_shared * (1.0 - np.eye(AA))
    gamma_new = np.zeros(n_cls)
    for cc in range(n_cls):
        Q_c = _build_class_Q(gamma_old[cc], S_shared, pi_per_class[cc])
        Wc = np.zeros(AA)
        Ub = 0.0
        for a in range(AA):
            for b in range(AA):
                w = cm_per_class[cc, a, b]
                if w < 1e-12:
                    continue
                w_hat, u_hat = holmes_rubin_expected_stats(
                    jnp.array(Q_c), jnp.array(pi_per_class[cc]), t, a, b)
                Wc += w * np.array(w_hat)
                Ub += w * float(np.array(u_hat).sum())
        denom = float(Wc @ (S_off @ pi_per_class[cc]))
        gamma_new[cc] = Ub / max(denom, 1e-12)
    return gamma_new


def test_gamma_mstep_fixed_point_at_truth():
    """When the M-step is evaluated at the TRUE gamma, it should reproduce it
    (up to finite-sample noise). This confirms the closed form is correct."""
    rng = np.random.default_rng(SEED)
    S, pi = _build_lg_S_pi()
    gamma_true = np.array([1.0])
    cm = np.zeros((1, AA, AA))
    cm[0] = _simulate_match_counts(gamma_true[0], S, pi, t=1.0,
                                   n_pairs=200_000, rng=rng)
    pi_per_class = pi[None, :]
    gamma_new = _gamma_mstep(cm, pi_per_class, S, gamma_true.copy(), t=1.0)
    assert abs(gamma_new[0] - 1.0) < 0.02, (
        f"M-step at truth not a fixed point: {gamma_new[0]:.4f}")


def test_gamma_mstep_iterated_recovers_two_class_ratio():
    """Iterated M-step starting at uninformed (1,1) recovers true 3:1 ratio."""
    rng = np.random.default_rng(SEED + 1)
    S, pi = _build_lg_S_pi()
    gamma_true = np.array([3.0, 1.0])
    cm = np.zeros((2, AA, AA))
    for c, g in enumerate(gamma_true):
        cm[c] = _simulate_match_counts(g, S, pi, t=0.5,
                                       n_pairs=300_000, rng=rng)
    pi_per_class = np.tile(pi, (2, 1))
    gamma = np.array([1.0, 1.0])
    for _ in range(15):
        gamma = _gamma_mstep(cm, pi_per_class, S, gamma, t=0.5)
    ratio = gamma[0] / gamma[1]
    assert abs(ratio - 3.0) / 3.0 < 0.05, (
        f"iterated M-step ratio off: {ratio:.4f}, gamma={gamma}")


def test_gamma_mstep_iteration_converges():
    """Iterated M-step starting far from truth converges to the right value."""
    rng = np.random.default_rng(SEED + 2)
    S, pi = _build_lg_S_pi()
    gamma_true = np.array([2.5])
    cm = np.zeros((1, AA, AA))
    cm[0] = _simulate_match_counts(gamma_true[0], S, pi, t=0.4,
                                   n_pairs=400_000, rng=rng)
    pi_per_class = pi[None, :]
    gamma = np.array([0.1])  # start very far below truth
    for _ in range(8):
        gamma = _gamma_mstep(cm, pi_per_class, S, gamma, t=0.4)
    assert abs(gamma[0] - 2.5) / 2.5 < 0.05, (
        f"expected gamma -> 2.5 after iteration, got {gamma[0]:.4f}")


def test_pi_empirical_estimator_unbiased():
    """V'_i / sum V'_j recovers true pi_c when match counts are simulated from it."""
    rng = np.random.default_rng(SEED + 3)
    S, pi = _build_lg_S_pi()
    # Distort pi away from LG to make it distinguishable
    pi_true = pi * np.linspace(0.5, 1.5, AA)
    pi_true = pi_true / pi_true.sum()
    cm = _simulate_match_counts(1.0, S, pi_true, t=0.5,
                                n_pairs=500_000, rng=rng)
    # V'_i = sum_b cm[b, i] (descendant column-sum) + insert counts (none here)
    v_prime = cm.sum(axis=0)
    pi_est = v_prime / v_prime.sum()
    err = np.max(np.abs(pi_est - pi_true))
    assert err < 0.005, (
        f"pi estimator off by {err:.4f}; pi_true={pi_true[:5]}, "
        f"pi_est={pi_est[:5]}")


def _ell2(cm, pi_per_class, S, gamma, t):
    """Complete-data log-likelihood (sum over classes) of mixture model.

    ell_2^(c) = sum_{a,b} cm[c,a,b] * log[ pi_c[a] * P_c(t)[a,b] ]
    where P_c(t) = exp(gamma_c * S * diag(pi_c) * t) (via transition_matrix).
    """
    n_cls = cm.shape[0]
    total = 0.0
    for c in range(n_cls):
        Q_c = _build_class_Q(gamma[c], S, pi_per_class[c])
        P_c = np.array(transition_matrix(jnp.array(Q_c), t))
        joint = pi_per_class[c][:, None] * P_c
        logj = np.log(np.maximum(joint, 1e-300))
        total += float((cm[c] * logj).sum())
    return total


# ============================================================
# BEFORE-FIX REGRESSION: rescaling is non-monotonic on ell_2
# ============================================================
# The current code (before task #42) computes
#     gamma_new = U_bullet_c / denom     (F81 MLE at fixed S, pi)
# and then rescales
#     gamma_new <- gamma_new / Z,  Z = sum_c w_c gamma_new
# to enforce identifiability. This test demonstrates that the rescaling
# strictly DECREASES ell_2 unless Z=1. The fix replaces this with a Gamma
# prior that picks a unique MAP on the invariance ridge, preserving
# per-block monotonicity.

def test_gamma_rescaling_decreases_ell2_unless_Z_equals_one():
    """Post-MLE rescaling gamma -> gamma/Z strictly decreases ell_2 when Z != 1."""
    rng = np.random.default_rng(SEED + 10)
    S, pi = _build_lg_S_pi()
    # Choose true gammas whose weighted mean is NOT 1, so MLE has Z != 1.
    gamma_true = np.array([2.0, 0.5])
    cm = np.zeros((2, AA, AA))
    for c, g in enumerate(gamma_true):
        cm[c] = _simulate_match_counts(g, S, pi, t=0.5,
                                       n_pairs=300_000, rng=rng)
    pi_per_class = np.tile(pi, (2, 1))

    # Compute the F81 MLE (iterated)
    gamma = np.array([1.0, 1.0])
    for _ in range(10):
        gamma = _gamma_mstep(cm, pi_per_class, S, gamma, t=0.5)

    ell2_mle = _ell2(cm, pi_per_class, S, gamma, t=0.5)

    # Rescale by Z = uniform weighted mean (matches current code's w_c)
    Z = gamma.mean()
    assert abs(Z - 1.0) > 0.1, f"test needs Z != 1; got Z={Z:.3f}"
    gamma_rescaled = gamma / Z
    ell2_rescaled = _ell2(cm, pi_per_class, S, gamma_rescaled, t=0.5)

    # The rescaling must decrease ell_2 (off-MLE)
    assert ell2_rescaled < ell2_mle - 1.0, (
        f"rescaling did not decrease ell_2 enough: "
        f"mle={ell2_mle:.2f}, rescaled={ell2_rescaled:.2f}, Z={Z:.3f}")


# ============================================================
# AFTER-FIX: Gamma prior makes the MAP unique and monotone
# ============================================================

def _gamma_mstep_map(cm_per_class, pi_per_class, S_shared, gamma_old, t,
                     a_gamma, b_gamma):
    """Augmented F81-style MAP update: gamma_c = (U_bullet + a-1) / (denom + b)."""
    n_cls = cm_per_class.shape[0]
    S_off = S_shared * (1.0 - np.eye(AA))
    gamma_new = np.zeros(n_cls)
    for cc in range(n_cls):
        Q_c = _build_class_Q(gamma_old[cc], S_shared, pi_per_class[cc])
        Wc = np.zeros(AA)
        Ub = 0.0
        for a in range(AA):
            for b in range(AA):
                w = cm_per_class[cc, a, b]
                if w < 1e-12:
                    continue
                w_hat, u_hat = holmes_rubin_expected_stats(
                    jnp.array(Q_c), jnp.array(pi_per_class[cc]), t, a, b)
                Wc += w * np.array(w_hat)
                Ub += w * float(np.array(u_hat).sum())
        denom = float(Wc @ (S_off @ pi_per_class[cc]))
        gamma_new[cc] = (Ub + a_gamma - 1.0) / max(denom + b_gamma, 1e-12)
    return gamma_new


def test_gamma_prior_identifies_unique_map():
    """Gamma prior on gamma_c gives the same fixed point from any init.

    Without a prior, (gamma, S) is identified only up to
    (gamma, S) ~ (lambda*gamma, S/lambda); different initialisations
    converge to different points on the invariance ridge.
    With Gamma(a, b) prior on gamma_c, the MAP is unique.
    """
    rng = np.random.default_rng(SEED + 20)
    S, pi = _build_lg_S_pi()
    gamma_true = np.array([2.0, 0.5])
    cm = np.zeros((2, AA, AA))
    for c, g in enumerate(gamma_true):
        cm[c] = _simulate_match_counts(g, S, pi, t=0.5,
                                       n_pairs=300_000, rng=rng)
    pi_per_class = np.tile(pi, (2, 1))

    a_gamma = 10.0
    b_gamma = 10.0  # Gamma(10,10): mean 1, strength 10

    # Two far-apart starts
    g1 = np.array([0.05, 0.05])
    g2 = np.array([20.0, 20.0])
    for _ in range(30):
        g1 = _gamma_mstep_map(cm, pi_per_class, S, g1, 0.5, a_gamma, b_gamma)
        g2 = _gamma_mstep_map(cm, pi_per_class, S, g2, 0.5, a_gamma, b_gamma)

    assert np.allclose(g1, g2, rtol=0.01), (
        f"MAP not unique: g1={g1}, g2={g2}")
    # Ratio should still be ~4 (2.0 / 0.5)
    ratio = g1[0] / g1[1]
    assert 3.0 < ratio < 5.0, f"ratio off: {ratio}, gamma_map={g1}"


def test_gamma_map_step_monotone_on_log_posterior():
    """MAP M-step on gamma_c strictly increases log-posterior per iter."""
    rng = np.random.default_rng(SEED + 21)
    S, pi = _build_lg_S_pi()
    gamma_true = np.array([1.5, 0.8])
    cm = np.zeros((2, AA, AA))
    for c, g in enumerate(gamma_true):
        cm[c] = _simulate_match_counts(g, S, pi, t=0.5,
                                       n_pairs=200_000, rng=rng)
    pi_per_class = np.tile(pi, (2, 1))
    a_gamma, b_gamma = 20.0, 20.0

    def log_post(gamma):
        ell2 = _ell2(cm, pi_per_class, S, gamma, t=0.5)
        lp = float(((a_gamma - 1.0) * np.log(gamma) - b_gamma * gamma).sum())
        return ell2 + lp

    gamma = np.array([0.1, 5.0])
    lp_seq = [log_post(gamma)]
    for _ in range(15):
        gamma = _gamma_mstep_map(cm, pi_per_class, S, gamma, 0.5,
                                 a_gamma, b_gamma)
        lp_seq.append(log_post(gamma))

    diffs = np.diff(lp_seq)
    # Each step increases, modulo tiny numerical noise.
    assert (diffs > -1e-3).all(), (
        f"log-posterior not monotone: diffs={diffs}")
    # And we should make meaningful progress
    assert lp_seq[-1] - lp_seq[0] > 1.0, (
        f"no progress: start={lp_seq[0]}, end={lp_seq[-1]}")


def test_sexch_mstep_with_two_classes():
    """Update of shared S_exch using pooled per-class counts converges to truth."""
    rng = np.random.default_rng(SEED + 4)
    S_true, pi = _build_lg_S_pi()
    # Make sure both classes contribute substantially
    gamma_true = np.array([1.5, 0.7])
    pi_per_class = np.tile(pi, (2, 1))
    cm = np.zeros((2, AA, AA))
    for c, g in enumerate(gamma_true):
        cm[c] = _simulate_match_counts(g, S_true, pi_per_class[c], t=0.5,
                                       n_pairs=400_000, rng=rng)

    # Compute pooled num/den for the GTR-style S update with fixed gamma, pi.
    S_off = S_true * (1.0 - np.eye(AA))
    num = np.zeros((AA, AA))
    den = np.zeros((AA, AA))
    for c in range(2):
        g = gamma_true[c]
        Q_c = _build_class_Q(g, S_true, pi_per_class[c])
        Up = np.zeros((AA, AA))
        Wc = np.zeros(AA)
        for a in range(AA):
            for b in range(AA):
                w = cm[c, a, b]
                if w < 1e-12:
                    continue
                w_hat, u_hat = holmes_rubin_expected_stats(
                    jnp.array(Q_c), jnp.array(pi_per_class[c]), 0.5, a, b)
                Up += w * np.array(u_hat)
                Wc += w * np.array(w_hat)
        num += Up + Up.T
        outer = np.outer(Wc, pi_per_class[c])
        den += g * (outer + outer.T)

    S_est = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    np.fill_diagonal(S_est, 0.0)
    S_est = (S_est + S_est.T) / 2.0

    # Compare on entries where S_true is non-trivially large
    mask = S_off > np.percentile(S_off[S_off > 0], 50)
    rel = np.abs(S_est[mask] - S_off[mask]) / S_off[mask]
    assert np.median(rel) < 0.10, (
        f"median rel error {np.median(rel):.3f} too large; "
        f"max={rel.max():.3f}")

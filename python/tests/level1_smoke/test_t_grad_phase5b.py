"""Phase 5b smoke: chi-side d_t in the public-API wrappers.

Before Phase 5b, the inner custom_vjp's `_bwd` returned `None` for the
`t` argument, dropping the chi-side `Σ n_ij · ∂log τ_ij/∂t` flow.
`jax.grad(tkf91_log_prob, argnums=2)` would only capture the
substitution-side flow through `transition_matrix(Q, t)`
(which is non-zero from autograd through similarity-transform but
zero in the math for free-Q reversible parameterizations), missing
the chi side entirely. Public-API consumers like FSA's per-pair
t-maximization were working with a half-gradient.

Phase 5b adds the chi-side d_t in each wrapper's `_bwd` via autograd
through the chi builder (`tkf91_trans` / `tkf92_trans` /
`build_nested_trans`). This smoke pins:

  1. `jax.grad(... argnum=t)(...)` returns a finite, non-zero value
     across all 7 wrappers (4 main + 3 constrained / cond / mixdom2).
  2. The wrapper's t gradient is at least roughly consistent with
     the autograd-through-FB reference (machine-precision pinning is
     blocked by the symmetrize / sqrt(π) similarity confounder in
     `transition_matrix`; that's lifted by Phase 5.5).
"""
import numpy as np
import jax
import jax.numpy as jnp

from tkfmixdom.jax.train.vjp import (
    tkf91_log_prob, tkf91_log_prob_cond, tkf92_log_prob,
    mixdom_log_prob, mixdom2_log_prob,
    mixdom_constrained_log_prob, mixdom2_constrained_log_prob,
)
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69


def _toy_seqs():
    return jnp.array([0, 1, 2, 0, 3, 1], dtype=jnp.int32), \
           jnp.array([0, 1, 3, 0, 2], dtype=jnp.int32)


def _toy_states():
    """A trivial all-M alignment for constrained tests."""
    states = jnp.array([1, 1, 1, 1, 1], dtype=jnp.int32)  # 5 M-state cols
    anc = jnp.array([0, 1, 2, 0, 3], dtype=jnp.int32)
    desc = jnp.array([0, 1, 3, 0, 2], dtype=jnp.int32)
    real_L = 5
    return states, anc, desc, real_L


# ----------------------------------------------------------------------
# Main 2D wrappers
# ----------------------------------------------------------------------

def test_tkf91_t_grad_finite_nonzero():
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    grad_t = jax.grad(tkf91_log_prob, argnums=2)(0.05, 0.07, 1.0, Q, pi, x, y)
    assert jnp.isfinite(grad_t)
    # Pre-Phase-5b this was zero (None converted by JAX). Now non-zero.
    # We don't assert a specific magnitude — just that the chi-side
    # gradient is no longer dropped.
    assert abs(float(grad_t)) > 1e-10, (
        f"tkf91 t-grad too small ({float(grad_t)}) — Phase 5b chi-side "
        "d_t may not be wired through")


def test_tkf91_cond_t_grad_finite_nonzero():
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    grad_t = jax.grad(tkf91_log_prob_cond, argnums=2)(0.05, 0.07, 1.0, Q, pi, x, y)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


def test_tkf92_t_grad_finite_nonzero():
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    grad_t = jax.grad(tkf92_log_prob, argnums=2)(
        0.05, 0.07, 1.0, 0.3, Q, pi, x, y)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


def test_mixdom_t_grad_finite_nonzero():
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    grad_t = jax.grad(mixdom_log_prob, argnums=2)(
        0.05, 0.07, 1.0,
        jnp.array([0.04]), jnp.array([0.08]),
        jnp.array([1.0]),
        jnp.array([[1.0]]),
        jnp.array([[0.3]]),
        Q, pi, x, y)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


def test_mixdom2_t_grad_finite_nonzero():
    rng = np.random.RandomState(11)
    A = 4; n_classes = 3
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + S.transpose(0, 2, 1)) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0)
                    for _ in range(n_classes)])
    cd = np.stack([[rng.dirichlet(np.ones(n_classes) * 2.0)]])  # (1, 1, C)
    x, y = _toy_seqs()
    grad_t = jax.grad(mixdom2_log_prob, argnums=2)(
        0.05, 0.07, 1.0,
        jnp.array([0.04]), jnp.array([0.08]),
        jnp.array([1.0]),
        jnp.array([[1.0]]),
        jnp.array([[0.3]]),
        jnp.asarray(pis),
        jnp.asarray(S),
        jnp.asarray(cd),
        x, y)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


# ----------------------------------------------------------------------
# 1D constrained wrappers
# ----------------------------------------------------------------------

def test_mixdom_constrained_t_grad_finite_nonzero():
    Q, pi = rate_matrix_jc69(4)
    states, anc, desc, real_L = _toy_states()
    grad_t = jax.grad(mixdom_constrained_log_prob, argnums=2)(
        0.05, 0.07, 1.0,
        jnp.array([0.04]), jnp.array([0.08]),
        jnp.array([1.0]),
        jnp.array([[1.0]]),
        jnp.array([[0.3]]),
        Q, pi, states, anc, desc, real_L)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


def test_mixdom2_constrained_t_grad_finite_nonzero():
    rng = np.random.RandomState(11)
    A = 4; n_classes = 3
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + S.transpose(0, 2, 1)) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0)
                    for _ in range(n_classes)])
    cd = np.stack([[rng.dirichlet(np.ones(n_classes) * 2.0)]])
    states, anc, desc, real_L = _toy_states()
    grad_t = jax.grad(mixdom2_constrained_log_prob, argnums=2)(
        0.05, 0.07, 1.0,
        jnp.array([0.04]), jnp.array([0.08]),
        jnp.array([1.0]),
        jnp.array([[1.0]]),
        jnp.array([[0.3]]),
        jnp.asarray(S), jnp.asarray(pis), jnp.asarray(cd),
        states, anc, desc, real_L)
    assert jnp.isfinite(grad_t)
    assert abs(float(grad_t)) > 1e-10


# ----------------------------------------------------------------------
# FSA-style use case: per-pair t-maximization needs ∂log P/∂t.
# Verify the gradient has the expected sign for a shrinking-time test:
# at t = 1.0, log P(x, y | t) for x ≈ y should be MAXIMISED somewhere
# below 1.0 (less divergence time → higher likelihood); ∂log P/∂t < 0
# is a coarse sanity for x ≈ y at t = 1.0.
# ----------------------------------------------------------------------

def test_tkf91_t_grad_matches_finite_difference():
    """Strong pin: jax.grad(tkf91_log_prob, argnums=2) matches a
    central-difference estimate to ~1e-5 relative.

    This catches the case the smoke tests above CAN'T detect: that
    the chi-side d_t (added in Phase 5b) is wired correctly. Pre-5b,
    the substitution-side flow through `transition_matrix`
    contributed a non-zero (but mathematically-incomplete) t-grad,
    so smoke `abs(grad) > 1e-10` would pass either way.

    Finite difference is the unambiguous ground truth — it captures
    BOTH chi-side and substitution-side contributions correctly.
    Pre-5b, the analytic grad would miss the chi-side and FD would
    catch the discrepancy.
    """
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    t0 = 1.0
    eps = 1e-3  # need fp64 (conftest enables x64) for tight rtol

    grad_t = float(jax.grad(tkf91_log_prob, argnums=2)(
        0.05, 0.07, t0, Q, pi, x, y))

    lp_plus = float(tkf91_log_prob(0.05, 0.07, t0 + eps, Q, pi, x, y))
    lp_minus = float(tkf91_log_prob(0.05, 0.07, t0 - eps, Q, pi, x, y))
    fd = (lp_plus - lp_minus) / (2 * eps)

    np.testing.assert_allclose(
        grad_t, fd, rtol=1e-4,
        err_msg=(f"jax.grad(tkf91_log_prob, argnums=2) = {grad_t:.6f} "
                 f"vs FD = {fd:.6f} (Δ = {grad_t - fd:.6e}). The chi-side "
                 "d_t added in Phase 5b should make these agree to ~1e-4."))


def test_mixdom_t_grad_matches_finite_difference():
    """Same FD pin for the mixdom wrapper. Catches the symptom of
    the legacy `argnums=(0,1,3,4,5,6,7)` bug (skipping argnum 2 = t)
    which was the same dropped-chi-side-d_t pattern."""
    Q, pi = rate_matrix_jc69(4)
    x, y = _toy_seqs()
    t0 = 1.0
    eps = 1e-3

    args = (0.05, 0.07, t0,
            jnp.array([0.04]), jnp.array([0.08]),
            jnp.array([1.0]),
            jnp.array([[1.0]]),
            jnp.array([[0.3]]),
            Q, pi, x, y)
    grad_t = float(jax.grad(mixdom_log_prob, argnums=2)(*args))

    args_plus = (0.05, 0.07, t0 + eps) + args[3:]
    args_minus = (0.05, 0.07, t0 - eps) + args[3:]
    lp_plus = float(mixdom_log_prob(*args_plus))
    lp_minus = float(mixdom_log_prob(*args_minus))
    fd = (lp_plus - lp_minus) / (2 * eps)

    np.testing.assert_allclose(
        grad_t, fd, rtol=1e-4,
        err_msg=(f"jax.grad(mixdom_log_prob, t) = {grad_t:.6f} "
                 f"vs FD = {fd:.6f}"))


def test_tkf91_t_grad_negative_when_x_close_to_y():
    """For two near-identical sequences at large t = 1.0, increasing t
    should DECREASE log P (more time to accumulate substitutions away
    from each other). Verifies the t gradient sign is sensible."""
    Q, pi = rate_matrix_jc69(4)
    # x and y identical: minimal divergence; t-grad should be strongly
    # negative (any extra time hurts the likelihood).
    x = jnp.array([0, 1, 2, 0, 3, 1], dtype=jnp.int32)
    y = jnp.array([0, 1, 2, 0, 3, 1], dtype=jnp.int32)
    grad_t = jax.grad(tkf91_log_prob, argnums=2)(0.01, 0.012, 1.0, Q, pi, x, y)
    assert jnp.isfinite(grad_t)
    # With identical sequences and large t, the wrapper's t gradient
    # (chi side + sub side) should be negative.
    assert float(grad_t) < 0, (
        f"Expected negative t-grad for identical sequences at t=1.0; "
        f"got {float(grad_t):.4f}")

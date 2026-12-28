"""Phase 5.5 step 1 (revised): pin `build_Q_from_S_pi` (the GTR-form
helper added to `core/ctmc.py`) and the standard composition

    Q = build_Q_from_S_pi(S_exch, π)
    M = transition_matrix(Q, t)

against finite differences and against legacy invariants. The
empirical finding from the Phase 5.5 step 1 audit (and re-verified
here): JAX's `eigh` VJP handles symmetrization correctly for the
similarity-transformed symmetric input, so ∂M/∂S_exch via this
composition matches finite differences at machine precision (1e-9
typical at fp64). There is NO "symmetrize confounder" for symmetric
S_exch input — the test_em_score_identity.py Q/π skip arose from the
public-API wrappers taking Q (asymmetric leaf), not from a math issue
in `transition_matrix` itself.

Phase 5.5's wrapper migration (taking S instead of Q) is therefore
expected to lift the skip cleanly via the same JAX `eigh` VJP — no
new ctmc primitive needed.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import (
    transition_matrix, build_Q_from_S_pi,
)


def _toy_S_pi(A=4, seed=11):
    rng = np.random.RandomState(seed)
    S = rng.gamma(2.0, 1.0, (A, A))
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    pi = rng.dirichlet(np.ones(A) * 2.0)
    return jnp.asarray(S), jnp.asarray(pi)


# ----------------------------------------------------------------------
# build_Q_from_S_pi: rate-matrix invariants.
# ----------------------------------------------------------------------

def test_build_Q_rows_sum_to_zero():
    S, pi = _toy_S_pi()
    Q = build_Q_from_S_pi(S, pi)
    np.testing.assert_allclose(jnp.asarray(Q).sum(axis=-1), 0.0,
                                 atol=1e-12)


def test_build_Q_off_diag_matches_S_times_pi():
    S, pi = _toy_S_pi()
    Q = np.asarray(build_Q_from_S_pi(S, pi))
    # Off-diag vectorised check.
    A = pi.shape[0]
    eye = np.eye(A)
    np.testing.assert_allclose(
        Q * (1 - eye), np.asarray(S * pi[None, :]) * (1 - eye),
        rtol=1e-12, atol=1e-12)


def test_build_Q_satisfies_detailed_balance():
    """π[a] · Q[a, b] = π[b] · Q[b, a] for all a ≠ b."""
    S, pi = _toy_S_pi()
    Q = np.asarray(build_Q_from_S_pi(S, pi))
    pi_np = np.asarray(pi)
    A = pi_np.shape[0]
    db_lhs = pi_np[:, None] * Q
    db_rhs = pi_np[None, :] * Q.T
    np.testing.assert_allclose(
        db_lhs * (1 - np.eye(A)), db_rhs * (1 - np.eye(A)),
        rtol=1e-12, atol=1e-12)


def test_build_Q_zero_diagonal_S_invariant():
    """Non-zero S_exch[a,a] is silently masked (GTR convention).

    Both `build_Q_from_S_pi` and the downstream chain through
    `transition_matrix` should be invariant to perturbations
    on the diagonal of S_exch.
    """
    S, pi = _toy_S_pi()
    A = pi.shape[0]
    Q1 = build_Q_from_S_pi(S, pi)
    # Add arbitrary noise to S's diagonal.
    rng = np.random.RandomState(0)
    S_with_diag = jnp.asarray(np.asarray(S) + np.diag(rng.normal(size=A)))
    Q2 = build_Q_from_S_pi(S_with_diag, pi)
    np.testing.assert_allclose(
        np.asarray(Q1), np.asarray(Q2), rtol=1e-12, atol=1e-12,
        err_msg="build_Q_from_S_pi should mask S diagonal")


# ----------------------------------------------------------------------
# Composition (build_Q + transition_matrix): M-value sanity.
# ----------------------------------------------------------------------

@pytest.mark.parametrize("seed", [7, 11, 13, 17, 23])
def test_M_rows_sum_to_one(seed):
    S, pi = _toy_S_pi(seed=seed)
    Q = build_Q_from_S_pi(S, pi)
    for t in [0.1, 1.0, 10.0]:
        M = transition_matrix(Q, t)
        np.testing.assert_allclose(
            np.asarray(M).sum(axis=-1), 1.0, rtol=1e-9, atol=1e-12)


def test_M_at_t_zero_is_identity():
    S, pi = _toy_S_pi()
    Q = build_Q_from_S_pi(S, pi)
    M0 = transition_matrix(Q, 0.0)
    A = pi.shape[0]
    np.testing.assert_allclose(
        np.asarray(M0), np.eye(A), rtol=1e-9, atol=1e-12)


def test_M_at_large_t_approaches_stationary():
    S, pi = _toy_S_pi()
    Q = build_Q_from_S_pi(S, pi)
    M = np.asarray(transition_matrix(Q, 1e3))
    pi_np = np.asarray(pi)
    A = pi_np.shape[0]
    for a in range(A):
        np.testing.assert_allclose(
            M[a, :], pi_np, rtol=1e-3, atol=1e-3)


# ----------------------------------------------------------------------
# Gradient: ∂M/∂S_exch via the standard composition matches
# finite differences (independent ground truth).
# ----------------------------------------------------------------------

@pytest.mark.parametrize("seed", [7, 11, 13])
def test_grad_S_matches_finite_difference(seed):
    """The empirical-truth pin for Phase 5.5: composing
    `build_Q_from_S_pi` with `transition_matrix` and taking
    `jax.grad` w.r.t. S_exch matches a finite-difference estimate at
    fp64 precision.

    This pins a stronger claim than the previous (deleted, misleading)
    "gradient-difference witness": that the standard composition's
    ∂M/∂S_exch is the math truth — JAX's `eigh` VJP handles
    symmetrization correctly, so no separate `transition_matrix_from_S_pi`
    primitive is needed. This is the empirical finding from the
    Phase 5.5 step 1 audit re-pinned at fp64 across seeds.
    """
    S, pi = _toy_S_pi(seed=seed)
    A = pi.shape[0]
    t0 = 1.0
    eps = 1e-6

    def loss(S_):
        Q = build_Q_from_S_pi(S_, pi)
        M = transition_matrix(Q, t0)
        return jnp.sum(jnp.log(jnp.maximum(M, 1e-30)))

    g_auto = np.asarray(jax.grad(loss)(S))

    # Finite differences over the off-diagonal of S only (diagonal is
    # masked by `build_Q_from_S_pi` so its gradient is 0 by construction).
    g_fd = np.zeros_like(g_auto)
    S_np = np.asarray(S)
    for a in range(A):
        for b in range(A):
            if a == b:
                continue
            Sp = S_np.copy(); Sp[a, b] += eps
            Sm = S_np.copy(); Sm[a, b] -= eps
            g_fd[a, b] = (float(loss(jnp.asarray(Sp)))
                           - float(loss(jnp.asarray(Sm)))) / (2 * eps)

    np.testing.assert_allclose(
        g_auto * (1 - np.eye(A)), g_fd * (1 - np.eye(A)),
        rtol=1e-5, atol=1e-7,
        err_msg=("∂M/∂S_exch via build_Q_from_S_pi composition does NOT "
                 "match FD — JAX's eigh VJP may not be handling "
                 "symmetrization as expected"))

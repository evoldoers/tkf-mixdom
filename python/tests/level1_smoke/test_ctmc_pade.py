"""Phase 5.6 Sub-phase A: low-level Padé `transition_matrix` tests.

Pins for the Padé matrix exponential that replaced the eigh chain in
`tkfmixdom/jax/core/ctmc.py:transition_matrix`. The eigh chain silently
symmetrised Q via `(S + S.T)/2` before exponentiating; its autograd
VJP returned a symmetrised tangent that disagreed with finite differences
on asymmetric Q perturbations. Padé has no symmetrise step, so the FD
agreement is exact.

Five tests:
1. ∂M/∂Q at asymmetric Q matches FD (the artifact-removal pin).
2. ∂M/∂Q at symmetric Q matches FD (sanity, on detailed-balance
   manifold — both Padé and the legacy eigh-with-similarity should
   give the same gradient here).
3. M values agree with the legacy eigh-with-similarity path on the
   detailed-balance manifold.
4. ∂M/∂t at asymmetric Q matches FD.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import transition_matrix


def _eigh_expm_with_pi(Q, pi, t):
    """Reference: legacy eigh-with-similarity-transform expm. Used to
    cross-check that Padé gives the SAME M values on the
    detailed-balance manifold (where the legacy path was correct in
    value, even though its VJP had the symmetrise artifact)."""
    sqrt_pi = jnp.sqrt(pi)
    S = Q * (sqrt_pi[:, None] / sqrt_pi[None, :])
    S = (S + S.T) / 2
    eigenvalues, eigenvectors = jnp.linalg.eigh(S)
    exp_diag = jnp.exp(eigenvalues * t)
    M = (eigenvectors * exp_diag[None, :]) @ eigenvectors.T
    M = M * (sqrt_pi[None, :] / sqrt_pi[:, None])
    return M


def _toy_reversible_Q(A=4, seed=11):
    """Build a reversible rate matrix Q with stationary π."""
    rng = np.random.RandomState(seed)
    pi = rng.dirichlet(np.ones(A) * 2.0)
    S = rng.gamma(2.0, 1.0, (A, A))
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    Q = S * pi[None, :]
    Q = Q - np.diag(Q.sum(axis=1))
    return jnp.asarray(Q), jnp.asarray(pi)


def _toy_asymmetric_Q(A=4, seed=11):
    """Build an asymmetric (non-reversible) rate matrix Q."""
    rng = np.random.RandomState(seed)
    Q = rng.gamma(2.0, 1.0, (A, A))
    np.fill_diagonal(Q, 0.0)
    Q = Q - np.diag(Q.sum(axis=1))
    return jnp.asarray(Q)


def _fd_grad_Q(loss, Q_np, eps=1e-6):
    """Free-Q FD gradient (no row-sum-zero re-imposition).

    Autograd of `expm(t*Q)` w.r.t. Q treats every entry independently —
    diagonal included. To match, FD perturbs each entry independently
    without re-imposing row-sum-zero. The Q in question may not be a
    valid rate matrix at the perturbed point, but `expm` doesn't care.
    """
    A = Q_np.shape[0]
    g_fd = np.zeros_like(Q_np)
    for a in range(A):
        for b in range(A):
            Qp = Q_np.copy(); Qp[a, b] += eps
            Qm = Q_np.copy(); Qm[a, b] -= eps
            lp = float(loss(jnp.asarray(Qp)))
            lm = float(loss(jnp.asarray(Qm)))
            g_fd[a, b] = (lp - lm) / (2 * eps)
    return g_fd


def test_pade_grad_asymmetric_Q_matches_FD():
    """Gradient-artifact removal pin.

    The eigh chain's VJP symmetrised the tangent of asymmetric Q —
    wrong off the detailed-balance manifold. Padé has no symmetrise
    step, so ∂M/∂Q matches FD entry-for-entry on asymmetric input.
    Compares the FULL 16-entry gradient (diagonal included) — the
    eigh path symmetrised the off-diagonal tangents, which Padé
    doesn't."""
    Q = _toy_asymmetric_Q(A=4, seed=11)
    t = 1.0

    def loss(Q_):
        M = transition_matrix(Q_, t)
        return jnp.sum(jnp.log(jnp.maximum(M, 1e-30)))

    g_auto = np.asarray(jax.grad(loss)(Q))
    g_fd = _fd_grad_Q(loss, np.asarray(Q))

    np.testing.assert_allclose(
        g_auto, g_fd,
        rtol=1e-4, atol=1e-7,
        err_msg=("∂M/∂Q via Padé does NOT match FD on asymmetric Q — "
                 "gradient artifact regression"))


def test_pade_grad_symmetric_Q_matches_FD():
    """Sanity check: Padé matches FD on a Q that's in detailed balance
    with some π (the regime where the legacy eigh-with-similarity
    path also matched FD)."""
    Q, pi = _toy_reversible_Q(A=4, seed=11)
    t = 1.0

    def loss(Q_):
        M = transition_matrix(Q_, t)
        return jnp.sum(jnp.log(jnp.maximum(M, 1e-30)))

    g_auto = np.asarray(jax.grad(loss)(Q))
    g_fd = _fd_grad_Q(loss, np.asarray(Q))

    np.testing.assert_allclose(
        g_auto, g_fd,
        rtol=1e-4, atol=1e-7)


def test_pade_value_equivalence_eigh_on_balance():
    """Padé and legacy eigh-with-similarity produce the same M values
    on the detailed-balance manifold (sanity: Padé doesn't change
    forward semantics, only the gradient artifact)."""
    Q, pi = _toy_reversible_Q(A=4, seed=11)
    for t in [0.1, 1.0, 5.0]:
        M_pade = np.asarray(transition_matrix(Q, t))
        M_eigh = np.asarray(_eigh_expm_with_pi(Q, pi, t))
        np.testing.assert_allclose(
            M_pade, M_eigh, rtol=1e-9, atol=1e-12,
            err_msg=f"Padé != eigh on detailed-balance Q at t={t}")


def test_pade_grad_t_matches_FD():
    """∂M/∂t = QM regardless of expm implementation. Pin that Padé's
    VJP gives the canonical answer."""
    Q = _toy_asymmetric_Q(A=4, seed=11)
    t0 = 1.0
    eps = 1e-6

    def loss(t_):
        M = transition_matrix(Q, t_)
        return jnp.sum(jnp.log(jnp.maximum(M, 1e-30)))

    g_auto = float(jax.grad(loss)(t0))
    g_fd = (float(loss(t0 + eps)) - float(loss(t0 - eps))) / (2 * eps)

    np.testing.assert_allclose(
        g_auto, g_fd, rtol=1e-5, atol=1e-7,
        err_msg="∂M/∂t via Padé does NOT match FD")

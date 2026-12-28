"""Tests for substitution model and Holmes-Rubin integrals."""

import numpy as np
import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.ctmc import (
    rate_matrix_jc69, transition_matrix, ensure_rate_matrix,
    holmes_rubin_integrals, holmes_rubin_expected_stats,
    class_responsibilities, class_responsibilities_singlet,
)


def test_jc69_rate_matrix():
    """JC69 rate matrix should have rows summing to 0 and mean rate 1."""
    Q, pi = rate_matrix_jc69(4)
    assert jnp.allclose(Q.sum(axis=1), 0.0, atol=1e-10)
    mean_rate = -jnp.sum(pi * jnp.diag(Q))
    assert jnp.isclose(mean_rate, 1.0, atol=1e-10)


def test_transition_matrix_rows_sum_to_one():
    """exp(Qt) rows should sum to 1."""
    Q, pi = rate_matrix_jc69(4)
    for t in [0.01, 0.1, 1.0, 5.0]:
        M = transition_matrix(Q, t)
        assert jnp.allclose(M.sum(axis=1), 1.0, atol=1e-6), f"t={t}"


def test_transition_matrix_identity_at_zero():
    """exp(Q*0) should be identity."""
    Q, pi = rate_matrix_jc69(4)
    M = transition_matrix(Q, 0.0)
    assert jnp.allclose(M, jnp.eye(4), atol=1e-10)


def test_transition_matrix_approaches_pi():
    """exp(Qt) rows should approach pi as t -> infinity."""
    Q, pi = rate_matrix_jc69(4)
    M = transition_matrix(Q, 100.0)
    for i in range(4):
        assert jnp.allclose(M[i], pi, atol=1e-6)


def test_ensure_rate_matrix_rows_sum_to_zero():
    """ensure_rate_matrix should set diagonals so rows sum to 0."""
    Q = jnp.array([[0.0, 0.3, 0.2], [0.1, 0.0, 0.4], [0.2, 0.3, 0.0]])
    Q2 = ensure_rate_matrix(Q)
    assert jnp.allclose(Q2.sum(axis=1), 0.0, atol=1e-10)
    assert jnp.allclose(jnp.diag(Q2), jnp.array([-0.5, -0.5, -0.5]), atol=1e-10)


def test_ensure_rate_matrix_clears_old_diagonal():
    """ensure_rate_matrix should work even if diagonal is already set."""
    Q = jnp.array([[-0.5, 0.3, 0.2], [0.1, -0.5, 0.4], [0.2, 0.3, -0.5]])
    Q2 = ensure_rate_matrix(Q)
    assert jnp.allclose(Q2.sum(axis=1), 0.0, atol=1e-10)


def test_ensure_rate_matrix_preserves_off_diag():
    """Off-diagonal entries should be preserved."""
    Q = jnp.array([[999.0, 0.3, 0.2], [0.1, 999.0, 0.4], [0.2, 0.3, 999.0]])
    Q2 = ensure_rate_matrix(Q)
    assert jnp.isclose(Q2[0, 1], 0.3)
    assert jnp.isclose(Q2[1, 0], 0.1)


def test_holmes_rubin_dwell_times_positive():
    """Expected dwell times should be positive."""
    Q, pi = rate_matrix_jc69(4)
    w_hat, u_hat = holmes_rubin_expected_stats(Q, pi, 1.0, 0, 0)
    assert jnp.all(w_hat >= 0)
    assert jnp.all(u_hat >= -1e-10)


def test_holmes_rubin_dwell_times_sum():
    """Dwell times should sum to t."""
    Q, pi = rate_matrix_jc69(4)
    t = 1.5
    w_hat, _ = holmes_rubin_expected_stats(Q, pi, t, 0, 0)
    assert jnp.isclose(w_hat.sum(), t, atol=1e-4), f"Dwell times sum to {w_hat.sum()}, expected {t}"


class TestClassResponsibilities:
    """Tests for per-class emission posterior responsibilities (γ_{fc})."""

    def test_single_class_gives_ones(self):
        """With C=1, all responsibility goes to the single class."""
        Q, pi = rate_matrix_jc69(4)
        P = transition_matrix(Q, 1.0)
        weights = jnp.array([1.0])
        pis = pi[None, :]  # (1, 4)
        Ps = P[None, :, :]  # (1, 4, 4)
        gamma = class_responsibilities(weights, pis, Ps, 0, 1)
        np.testing.assert_allclose(gamma, [1.0], atol=1e-10)

    def test_responsibilities_sum_to_one(self):
        """γ_c(a,b) must sum to 1 over classes."""
        Q1, pi1 = rate_matrix_jc69(4)
        Q2 = Q1 * 2.0  # faster-evolving class
        Q2 = Q2 - jnp.diag(jnp.diag(Q2))
        Q2 = Q2 - jnp.diag(Q2.sum(axis=1))
        pi2 = pi1
        P1 = transition_matrix(Q1, 1.0)
        P2 = transition_matrix(Q2, 1.0)
        weights = jnp.array([0.7, 0.3])
        pis = jnp.stack([pi1, pi2])
        Ps = jnp.stack([P1, P2])
        for a in range(4):
            for b in range(4):
                gamma = class_responsibilities(weights, pis, Ps, a, b)
                np.testing.assert_allclose(float(jnp.sum(gamma)), 1.0, atol=1e-10,
                                           err_msg=f"γ({a},{b}) doesn't sum to 1")
                assert jnp.all(gamma >= 0), f"γ({a},{b}) has negative entries"

    def test_singlet_responsibilities_sum_to_one(self):
        """Singlet γ^I_c(x) must sum to 1."""
        pi1 = jnp.array([0.3, 0.2, 0.3, 0.2])
        pi2 = jnp.array([0.1, 0.4, 0.1, 0.4])
        weights = jnp.array([0.6, 0.4])
        pis = jnp.stack([pi1, pi2])
        for x in range(4):
            gamma = class_responsibilities_singlet(weights, pis, x)
            np.testing.assert_allclose(float(jnp.sum(gamma)), 1.0, atol=1e-10)
            assert jnp.all(gamma >= 0)

    def test_fast_class_gets_more_weight_for_substitution(self):
        """A faster-evolving class should get more responsibility for a→b (a≠b)."""
        Q_slow, pi = rate_matrix_jc69(4)
        Q_fast = Q_slow * 5.0
        Q_fast = Q_fast - jnp.diag(jnp.diag(Q_fast))
        Q_fast = Q_fast - jnp.diag(Q_fast.sum(axis=1))
        P_slow = transition_matrix(Q_slow, 1.0)
        P_fast = transition_matrix(Q_fast, 1.0)
        weights = jnp.array([0.5, 0.5])
        pis = jnp.stack([pi, pi])
        Ps = jnp.stack([P_slow, P_fast])
        # For a substitution (0→1), the fast class should have higher P[0,1]
        gamma = class_responsibilities(weights, pis, Ps, 0, 1)
        assert float(gamma[1]) > float(gamma[0]), \
            f"Fast class should dominate for substitution: γ={gamma}"

    def test_slow_class_gets_more_weight_for_identity(self):
        """A slower-evolving class should get more responsibility for a→a."""
        Q_slow, pi = rate_matrix_jc69(4)
        Q_fast = Q_slow * 5.0
        Q_fast = Q_fast - jnp.diag(jnp.diag(Q_fast))
        Q_fast = Q_fast - jnp.diag(Q_fast.sum(axis=1))
        P_slow = transition_matrix(Q_slow, 1.0)
        P_fast = transition_matrix(Q_fast, 1.0)
        weights = jnp.array([0.5, 0.5])
        pis = jnp.stack([pi, pi])
        Ps = jnp.stack([P_slow, P_fast])
        gamma = class_responsibilities(weights, pis, Ps, 0, 0)
        assert float(gamma[0]) > float(gamma[1]), \
            f"Slow class should dominate for identity: γ={gamma}"


def test_holmes_rubin_symmetry():
    """For JC69, expected stats should respect the model's symmetry."""
    Q, pi = rate_matrix_jc69(4)
    t = 1.0
    # Same start/end: dwell in start state should be highest
    w_hat, u_hat = holmes_rubin_expected_stats(Q, pi, t, 0, 0)
    assert w_hat[0] > w_hat[1], "Should spend more time in start state"
    # Different start/end
    w_hat2, u_hat2 = holmes_rubin_expected_stats(Q, pi, t, 0, 1)
    assert w_hat2[0] > 0 and w_hat2[1] > 0
    # Transition counts from 0->1 should be positive
    assert u_hat2[0, 1] > 0


# --- J of the Holmes-Rubin integral where two eigenvalues nearly coincide ---
#
# The integral used to be formed as the difference quotient
# (exp(x_k t) - exp(x_l t)) / (x_k - x_l), switching to the limit below a gap of
# 1e-10. Its relative error goes as eps/(gap t), so it was wrong well above the
# switch: a gap of 1.5e-10 at t = 1e-7 put the expected substitution counts out
# by a third. Found in frameup (mstep.bridge_J), where the same code lived.

def _close_pair_Q(eps):
    """Jukes-Cantor with one exchangeability moved by eps: a triple eigenvalue
    split, leaving a gap of order eps."""
    pi = np.full(4, 0.25)
    S = np.ones((4, 4))
    S[0, 1] = S[1, 0] = 1.0 + eps
    Q = S * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q, pi


def _integrals_by_quadrature(Q, t, n=24):
    """I[a,b,i,j] = int_0^t M_ai(s) M_jb(t-s) ds by Gauss-Legendre over expm:
    neither J nor the eigendecomposition."""
    from scipy.linalg import expm
    x, w = np.polynomial.legendre.leggauss(n)
    s, w = (x + 1) * t / 2, w * t / 2
    I = np.zeros((4, 4, 4, 4))
    for wk, sk in zip(w, s):
        F, B = expm(Q * sk), expm(Q * (t - sk))
        I += wk * np.einsum('ai,jb->abij', F, B)
    return I


def test_bridge_J_against_high_precision():
    """J itself, against 420-digit arithmetic (the quotient needs one digit per
    decade of gap * t, 331 for a subnormal gap at t = 1e-7), at gaps down to a
    subnormal."""
    # mpmath is an optional check dependency (the dev group, and named
    # explicitly in CI). Skip rather than fail where it is absent.
    mpmath = pytest.importorskip('mpmath')
    from tkfmixdom.jax.core.ctmc import bridge_J
    xi = np.array([0.0, 5e-324, 3e-17, -0.5, -0.5 - 1.01e-10, -0.5 - 1.41e-10,
                   -0.5 - 1e-7, -0.501, -1.5, -40.0])
    worst = 0.0
    for t in (1e-7, 3.35e-6, 0.1, 1.0, 30.0):
        J = np.asarray(bridge_J(jnp.asarray(xi), t))
        with mpmath.workdps(420):
            for k, a in enumerate(xi):
                for l, b in enumerate(xi):
                    A, Bm, T = mpmath.mpf(float(a)), mpmath.mpf(float(b)), mpmath.mpf(t)
                    ref = T * mpmath.exp(A * T) if A == Bm else \
                        (mpmath.exp(A * T) - mpmath.exp(Bm * T)) / (A - Bm)
                    ref = float(ref)
                    if abs(ref) > 1e-290:
                        worst = max(worst, abs(J[k, l] / ref - 1.0))
                    else:            # underflows in double, as it should
                        assert abs(J[k, l]) <= 1e-290
    assert worst < 1e-12, worst


@pytest.mark.parametrize("eps", [3e-10, 1e-6])
@pytest.mark.parametrize("t,tol", [(1e-7, 1e-6), (1e-3, 1e-10), (0.5, 1e-12)])
def test_holmes_rubin_integrals_near_degenerate(eps, t, tol):
    """The integrals where two eigenvalues are 1e-10 to 1e-6 apart. The tolerance
    grows as t falls because the eigenbasis itself rounds there. The old J failed
    the first case by 0.3."""
    Q, pi = _close_pair_Q(eps)
    I, _M = holmes_rubin_integrals(jnp.asarray(Q), jnp.asarray(pi), t)
    Iq = _integrals_by_quadrature(Q, t)
    err = np.abs(np.asarray(I) - Iq).max() / np.abs(Iq).max()
    assert err < tol, err

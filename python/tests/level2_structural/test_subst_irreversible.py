"""Tests for irreversible substitution model functions."""

import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import (
    rate_matrix_jc69, transition_matrix, holmes_rubin_expected_stats
)
from tkfmixdom.jax.core.ctmc_irreversible import (
    stationary_distribution,
    transition_matrix_general,
    transition_matrix_expm,
    holmes_rubin_integrals_general,
    holmes_rubin_expected_stats_general,
)


def make_irreversible_Q():
    """A 4x4 irreversible rate matrix (rows sum to 0, off-diags >= 0)."""
    Q = jnp.array([[-2.0, 1.5, 0.5, 0.0],
                    [0.3, -1.0, 0.5, 0.2],
                    [0.1, 0.2, -0.8, 0.5],
                    [0.4, 0.1, 0.3, -0.8]])
    return Q


class TestStationaryDistribution:
    def test_jc69_uniform(self):
        Q, pi = rate_matrix_jc69(4)
        pi_est = stationary_distribution(Q)
        assert jnp.allclose(pi_est, pi, atol=1e-5)

    def test_sums_to_one(self):
        Q = make_irreversible_Q()
        pi = stationary_distribution(Q)
        assert abs(float(jnp.sum(pi)) - 1.0) < 1e-10

    def test_nonnegative(self):
        Q = make_irreversible_Q()
        pi = stationary_distribution(Q)
        assert float(jnp.min(pi)) >= 0.0

    def test_is_stationary(self):
        """pi @ Q should be approximately zero."""
        Q = make_irreversible_Q()
        pi = stationary_distribution(Q)
        residual = pi @ Q
        assert float(jnp.max(jnp.abs(residual))) < 1e-5


class TestTransitionMatrixGeneral:
    def test_matches_reversible_for_jc69(self):
        Q, pi = rate_matrix_jc69(4)
        t = 0.5
        M_rev = transition_matrix(Q, t)
        M_gen = transition_matrix_general(Q, t)
        assert jnp.allclose(M_rev, M_gen, atol=1e-5)

    def test_rows_sum_to_one(self):
        Q = make_irreversible_Q()
        M = transition_matrix_general(Q, 0.5)
        row_sums = M.sum(axis=1)
        assert jnp.allclose(row_sums, 1.0, atol=1e-5)

    def test_nonnegative(self):
        Q = make_irreversible_Q()
        M = transition_matrix_general(Q, 0.5)
        assert float(jnp.min(M)) >= -1e-7

    def test_identity_at_t_zero(self):
        Q = make_irreversible_Q()
        M = transition_matrix_general(Q, 0.0)
        assert jnp.allclose(M, jnp.eye(4), atol=1e-5)


class TestTransitionMatrixExpm:
    def test_matches_general(self):
        Q = make_irreversible_Q()
        t = 0.5
        M_gen = transition_matrix_general(Q, t)
        M_expm = transition_matrix_expm(Q, t)
        assert jnp.allclose(M_gen, M_expm, atol=1e-5)

    def test_rows_sum_to_one(self):
        Q = make_irreversible_Q()
        M = transition_matrix_expm(Q, 0.5)
        row_sums = M.sum(axis=1)
        assert jnp.allclose(row_sums, 1.0, atol=1e-5)


class TestHolmesRubinGeneral:
    def test_integrals_shape(self):
        Q = make_irreversible_Q()
        I, M = holmes_rubin_integrals_general(Q, 0.5)
        assert I.shape == (4, 4, 4, 4)
        assert M.shape == (4, 4)

    def test_integrals_nonnegative_diagonal(self):
        """Diagonal integrals I[a,b,i,i] should be non-negative."""
        Q = make_irreversible_Q()
        I, M = holmes_rubin_integrals_general(Q, 0.5)
        for a in range(4):
            for b in range(4):
                for i in range(4):
                    assert float(I[a, b, i, i]) >= -1e-7

    def test_expected_stats_dwell_nonneg(self):
        Q = make_irreversible_Q()
        w, u = holmes_rubin_expected_stats_general(Q, 0.5, 0, 2)
        assert float(jnp.min(w)) >= -1e-7

    def test_expected_stats_counts_nonneg(self):
        Q = make_irreversible_Q()
        w, u = holmes_rubin_expected_stats_general(Q, 0.5, 0, 2)
        assert float(jnp.min(u)) >= -1e-7

    def test_expected_stats_diagonal_zero(self):
        Q = make_irreversible_Q()
        w, u = holmes_rubin_expected_stats_general(Q, 0.5, 0, 2)
        assert jnp.allclose(jnp.diag(u), 0.0, atol=1e-10)


class TestMStepIrreversible:
    def test_m_step_returns_tuple(self):
        """When reversible=False, m_step_substitution returns (Q, pi)."""
        from tkfmixdom.jax.core.ctmc import m_step_substitution
        Q = make_irreversible_Q()
        pi = stationary_distribution(Q)
        match_pairs = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 0, 2.0)]
        result = m_step_substitution(match_pairs, Q, pi, 0.5,
                                     alphabet_size=4, reversible=False)
        assert isinstance(result, tuple)
        Q_new, pi_new = result
        assert Q_new.shape == (4, 4)
        assert pi_new.shape == (4,)
        assert abs(float(jnp.sum(pi_new)) - 1.0) < 1e-10

    def test_m_step_reversible_unchanged(self):
        """When reversible=True (default), returns Q only."""
        from tkfmixdom.jax.core.ctmc import m_step_substitution
        Q, pi = rate_matrix_jc69(4)
        match_pairs = [(0, 1, 1.0), (1, 2, 1.0)]
        result = m_step_substitution(match_pairs, Q, pi, 0.5, alphabet_size=4)
        assert not isinstance(result, tuple)
        assert result.shape == (4, 4)


# --- J where two eigenvalues nearly coincide (ported from frameup's bridge_J) ---

def _near_degenerate_irreversible_Q(eps, delta):
    """Jukes-Cantor with one exchangeability moved by eps and a cyclic flow of
    size delta: the triple eigenvalue splits into close, complex ones."""
    import numpy as np
    Q = np.full((4, 4), 0.25)
    Q[0, 1] = Q[1, 0] = 0.25 * (1 + eps)
    for i in range(4):
        Q[i, (i + 1) % 4] += delta
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


@pytest.mark.parametrize("eps,delta", [(3e-10, 2e-10), (1e-6, 5e-7)])
@pytest.mark.parametrize("t,tol", [(1e-7, 1e-6), (1e-3, 1e-9), (0.5, 1e-11)])
def test_integrals_general_near_degenerate(eps, delta, t, tol):
    """The thresholded difference quotient lost about eps/(gap t); the
    tolerance grows as t falls because the eigenbasis rounds there."""
    import numpy as np
    from scipy.linalg import expm
    Q = _near_degenerate_irreversible_Q(eps, delta)
    ev = np.linalg.eigvals(Q)
    gaps = np.abs(np.subtract.outer(ev, ev))
    assert gaps[gaps > 1e-14].min() < 1e-5, 'no near-degenerate pair to test'
    I, _M = holmes_rubin_integrals_general(jnp.asarray(Q), t)
    x, w = np.polynomial.legendre.leggauss(24)
    s, w = (x + 1) * t / 2, w * t / 2
    Iq = sum(wk * np.einsum('ai,jb->abij', expm(Q * sk), expm(Q * (t - sk)))
             for wk, sk in zip(w, s))
    err = np.abs(np.asarray(I) - Iq).max() / np.abs(Iq).max()
    assert err < tol, err

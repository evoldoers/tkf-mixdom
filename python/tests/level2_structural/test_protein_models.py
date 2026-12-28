"""Tests for protein substitution models (WAG, LG)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.protein import rate_matrix_wag, rate_matrix_lg, AA_ORDER
from tkfmixdom.jax.core.ctmc import transition_matrix


def test_wag_shape():
    Q, pi = rate_matrix_wag()
    assert Q.shape == (20, 20)
    assert pi.shape == (20,)


def test_lg_shape():
    Q, pi = rate_matrix_lg()
    assert Q.shape == (20, 20)
    assert pi.shape == (20,)


def test_wag_rows_sum_to_zero():
    Q, _ = rate_matrix_wag()
    row_sums = Q.sum(axis=1)
    assert jnp.allclose(row_sums, 0.0, atol=1e-6)


def test_lg_rows_sum_to_zero():
    Q, _ = rate_matrix_lg()
    row_sums = Q.sum(axis=1)
    assert jnp.allclose(row_sums, 0.0, atol=1e-6)


def test_wag_pi_sums_to_one():
    _, pi = rate_matrix_wag()
    assert jnp.isclose(pi.sum(), 1.0, atol=1e-6)


def test_lg_pi_sums_to_one():
    _, pi = rate_matrix_lg()
    assert jnp.isclose(pi.sum(), 1.0, atol=1e-6)


def test_wag_normalized():
    """Mean substitution rate should be 1.0."""
    Q, pi = rate_matrix_wag()
    mean_rate = -float(jnp.sum(pi * jnp.diag(Q)))
    assert abs(mean_rate - 1.0) < 1e-4


def test_lg_normalized():
    Q, pi = rate_matrix_lg()
    mean_rate = -float(jnp.sum(pi * jnp.diag(Q)))
    assert abs(mean_rate - 1.0) < 1e-4


def test_wag_reversible():
    """Q should satisfy detailed balance: pi_i Q_ij = pi_j Q_ji."""
    Q, pi = rate_matrix_wag()
    flux = pi[:, None] * Q
    assert jnp.allclose(flux, flux.T, atol=1e-5)


def test_lg_reversible():
    Q, pi = rate_matrix_lg()
    flux = pi[:, None] * Q
    assert jnp.allclose(flux, flux.T, atol=1e-5)


def test_wag_transition_matrix_rows_sum():
    """exp(Qt) rows should sum to 1."""
    Q, pi = rate_matrix_wag()
    P = transition_matrix(Q, 1.0)
    row_sums = P.sum(axis=1)
    assert jnp.allclose(row_sums, 1.0, atol=1e-4)


def test_lg_transition_matrix_identity_at_zero():
    """exp(Q*0) should be identity."""
    Q, pi = rate_matrix_lg()
    P = transition_matrix(Q, 0.001)
    assert jnp.allclose(P, jnp.eye(20), atol=0.02)


def test_wag_approaches_equilibrium():
    """For large t, rows of exp(Qt) should approach pi."""
    Q, pi = rate_matrix_wag()
    P = transition_matrix(Q, 100.0)
    for i in range(20):
        assert jnp.allclose(P[i], pi, atol=0.01)


def test_aa_order():
    assert len(AA_ORDER) == 20
    assert len(set(AA_ORDER)) == 20


def test_wag_alphabetical_ordering():
    """WAG Q and pi should be in alphabetical AA order matching io.AMINO_ACIDS."""
    from tkfmixdom.jax.util.io import AMINO_ACIDS, AA_TO_INT
    Q, pi = rate_matrix_wag()
    # Known WAG pi values (PAML order): A=0.0866, R=0.0440, C=0.0193, ...
    known_pi = {'A': 0.0866, 'C': 0.0193, 'R': 0.0440, 'W': 0.0144, 'V': 0.0709}
    for aa, expected in known_pi.items():
        idx = AA_TO_INT[aa]
        assert abs(float(pi[idx]) - expected) < 0.001, \
            f"pi[{aa}={idx}]={float(pi[idx]):.4f}, expected ~{expected}"


def test_lg_alphabetical_ordering():
    """LG Q and pi should be in alphabetical AA order matching io.AMINO_ACIDS."""
    from tkfmixdom.jax.util.io import AA_TO_INT
    Q, pi = rate_matrix_lg()
    # Known LG pi: A=0.079066, C=0.012937
    assert abs(float(pi[AA_TO_INT['A']]) - 0.0791) < 0.001
    assert abs(float(pi[AA_TO_INT['C']]) - 0.0129) < 0.001

"""Tests for TKF parameter computations."""

import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.params import (
    tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
    tkf91_trans, tkf92_trans,
)
from tkfmixdom.jax.core.bdi import score_derivatives


def test_alpha_basic():
    assert jnp.isclose(tkf_alpha(0.2, 0.0), 1.0)
    assert jnp.isclose(tkf_alpha(0.2, 1.0), jnp.exp(-0.2))


def test_beta_zero_time():
    assert jnp.isclose(tkf_beta(0.1, 0.2, 0.0), 0.0, atol=1e-6)


def test_kappa():
    assert jnp.isclose(tkf_kappa(0.1, 0.2), 0.5)


def test_tkf91_rows_sum_to_one():
    tau = tkf91_trans(0.1, 0.2, 1.0)
    for i in range(4):  # S, M, I, D (not E)
        assert jnp.isclose(tau[i].sum(), 1.0, atol=1e-6), f"Row {i} sums to {tau[i].sum()}"
    assert jnp.isclose(tau[4].sum(), 0.0, atol=1e-6)  # E row


def test_tkf92_rows_sum_to_one():
    tau = tkf92_trans(0.1, 0.2, 1.0, 0.3)
    for i in range(4):
        assert jnp.isclose(tau[i].sum(), 1.0, atol=1e-6), f"Row {i} sums to {tau[i].sum()}"


def test_tkf92_reduces_to_tkf91():
    """With ext=0, TKF92 should equal TKF91."""
    tau91 = tkf91_trans(0.1, 0.2, 1.0)
    tau92 = tkf92_trans(0.1, 0.2, 1.0, 0.0)
    assert jnp.allclose(tau91, tau92, atol=1e-6)


def test_transition_probability_sums():
    """BDI transition probability should sum to 1."""
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    alpha = tkf_alpha(del_rate, t)
    beta = tkf_beta(ins_rate, del_rate, t)
    gamma = tkf_gamma(ins_rate, del_rate, t)

    # P(n|1) = alpha(1-beta)beta^{n-1} + (1-alpha)((1-gamma)delta_{n=0} + gamma(1-beta)beta^{n-1})
    # Sum for n=0: (1-alpha)(1-gamma)
    # Sum for n>=1: (alpha + (1-alpha)*gamma) * 1 (geometric sum)
    total = (1 - alpha) * (1 - gamma) + (alpha + (1 - alpha) * gamma)
    assert jnp.isclose(total, 1.0, atol=1e-6)


def test_score_derivatives_finite_diff():
    """Check score derivatives against finite differences."""
    ins_rate, del_rate, t = 0.15, 0.25, 1.5
    eps = 1e-5

    derivs = score_derivatives(ins_rate, del_rate, t)

    # Check d(log beta)/d(lambda) by finite diff
    beta_plus = tkf_beta(ins_rate + eps, del_rate, t)
    beta_minus = tkf_beta(ins_rate - eps, del_rate, t)
    fd = (jnp.log(beta_plus) - jnp.log(beta_minus)) / (2 * eps)
    analytic = derivs['log_beta'][0]
    assert jnp.isclose(fd, analytic, rtol=1e-3), f"d(log beta)/d(lambda): fd={fd}, analytic={analytic}"

    # Check d(log beta)/d(mu) by finite diff
    beta_plus = tkf_beta(ins_rate, del_rate + eps, t)
    beta_minus = tkf_beta(ins_rate, del_rate - eps, t)
    fd = (jnp.log(beta_plus) - jnp.log(beta_minus)) / (2 * eps)
    analytic = derivs['log_beta'][1]
    assert jnp.isclose(fd, analytic, rtol=1e-3), f"d(log beta)/d(mu): fd={fd}, analytic={analytic}"


def test_conservation_law():
    """E[B] - E[D] should equal j - i via bdi_stats_from_counts."""
    from tkfmixdom.jax.core.bdi import bdi_stats_from_counts
    from tkfmixdom.jax.core.params import S, M, I, D, E as EE
    import numpy as np

    ins_rate, del_rate, t = 0.1, 0.2, 1.0

    # Synthetic transition counts for a 1->1 alignment (j-i = 0)
    n_trans = np.zeros((5, 5))
    n_trans[S, M] = 1.0   # S -> M (start)
    n_trans[M, EE] = 1.0  # M -> E (end)

    T = t * 1.0  # one mortal link
    E_B, E_D, E_S = bdi_stats_from_counts(
        jnp.array(n_trans), ins_rate, del_rate, t, T=T)

    assert jnp.isclose(E_B - E_D, 0.0, atol=1e-4), f"E[B]-E[D]={E_B - E_D}, expected 0"
    assert E_S > 0, "E[S] should be positive"

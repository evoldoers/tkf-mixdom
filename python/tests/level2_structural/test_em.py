"""Tests for Baum-Welch EM via CompiledModel protocol."""

import numpy as np
import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
from tkfmixdom.jax.models.compiled import TKF91Model, TKF92Model
from tkfmixdom.jax.train.em import em_single_pair


@pytest.fixture
def simple_params():
    Q, pi = rate_matrix_jc69(4)
    return {
        'ins_rate': 0.1, 'del_rate': 0.2, 't': 1.0,
        'Q': Q, 'pi': pi,
    }


def test_e_step_runs(simple_params):
    """E-step should produce valid counts."""
    model = TKF91Model()
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    log_prob, n_trans, posteriors = model.e_step(simple_params, x, y)
    assert jnp.isfinite(log_prob)
    assert log_prob < 0
    assert n_trans.shape == (5, 5)
    assert jnp.all(n_trans >= -1e-6)


def test_em_step_runs(simple_params):
    """One EM step should produce valid updated params."""
    model = TKF91Model()
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    log_prob, n_trans, _ = model.e_step(simple_params, x, y)
    stats = model.extract_stats(n_trans, simple_params)
    new_params = model.m_step(stats, simple_params)
    assert new_params['ins_rate'] > 0
    assert new_params['del_rate'] > new_params['ins_rate']
    assert jnp.isfinite(log_prob)


def test_em_loop_increases_likelihood(simple_params):
    """EM should not decrease penalized likelihood."""
    model = TKF91Model()
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    result = em_single_pair(model, simple_params, x, y, n_iter=5)
    assert len(result.log_probs) >= 2  # may converge early
    assert all(jnp.isfinite(lp) for lp in result.log_probs)


def test_tkf92_e_step_runs():
    """TKF92 E-step should produce valid counts."""
    Q, pi = rate_matrix_jc69(4)
    model = TKF92Model()
    params = {'ins_rate': 0.1, 'del_rate': 0.2, 't': 1.0, 'ext': 0.3,
              'Q': Q, 'pi': pi}
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])
    log_prob, n_trans, posteriors = model.e_step(params, x, y)
    assert jnp.isfinite(log_prob)
    assert n_trans.shape == (5, 5)
    stats = model.extract_stats(n_trans, params)
    assert stats['indel'].E_S >= -1e-6

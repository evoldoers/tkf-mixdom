"""Tests for pairwise fitting pipeline."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_descendant
from tkfmixdom.jax.train.fit import (
    fit_pairwise, score_pairwise, align_pairwise,
    fit_branch_length, fit_all_pairs,
)
from tkfmixdom.jax.core.params import M


@pytest.fixture
def jc69_model():
    Q, pi = rate_matrix_jc69(4)
    return Q, pi


@pytest.fixture
def simulated_pair(jc69_model):
    Q, pi = jc69_model
    t = 1.0
    sub_matrix = transition_matrix(Q, t)
    rng = jr.PRNGKey(42)
    r1, r2 = jr.split(rng)
    anc = jr.choice(r1, 4, shape=(10,), p=pi)
    desc, aln = simulate_descendant(r2, anc, 0.1, 0.2, t, sub_matrix, pi)
    return anc, desc, t


def test_fit_pairwise_runs(jc69_model, simulated_pair):
    Q, pi = jc69_model
    anc, desc, t = simulated_pair
    if len(desc) < 2:
        pytest.skip("Descendant too short")
    result = fit_pairwise(anc, desc, Q, pi, n_iter=5)
    assert "ins_rate" in result
    assert "del_rate" in result
    assert result["ins_rate"] > 0
    assert result["del_rate"] > result["ins_rate"]
    assert np.isfinite(result["final_log_prob"])


def test_fit_pairwise_improves_likelihood(jc69_model, simulated_pair):
    Q, pi = jc69_model
    anc, desc, t = simulated_pair
    if len(desc) < 2:
        pytest.skip("Descendant too short")
    result = fit_pairwise(anc, desc, Q, pi, n_iter=10)
    # Final should be at least as good as initial (modulo small Viterbi EM dips)
    assert result["log_probs"][-1] >= result["log_probs"][0] - 1.0


def test_score_pairwise(jc69_model, simulated_pair):
    Q, pi = jc69_model
    anc, desc, t = simulated_pair
    if len(desc) < 2:
        pytest.skip("Descendant too short")
    lp = score_pairwise(anc, desc, 0.1, 0.2, t, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0  # log-prob should be negative


def test_align_pairwise(jc69_model, simulated_pair):
    Q, pi = jc69_model
    anc, desc, t = simulated_pair
    if len(desc) < 2:
        pytest.skip("Descendant too short")
    lp, path, alignment = align_pairwise(anc, desc, 0.1, 0.2, t, Q, pi)
    assert np.isfinite(lp)
    assert len(alignment) > 0
    # Check alignment covers all of desc
    desc_chars = [d for _, d in alignment if d is not None]
    assert len(desc_chars) == len(desc)


def test_align_identical():
    """Identical sequences should produce all-match alignment."""
    Q, pi = rate_matrix_jc69(4)
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    lp, path, alignment = align_pairwise(x, y, 0.01, 0.05, 0.1, Q, pi)
    for a, d in alignment:
        assert a is not None and d is not None  # all matches


def test_fit_branch_length(jc69_model, simulated_pair):
    Q, pi = jc69_model
    anc, desc, true_t = simulated_pair
    if len(desc) < 2:
        pytest.skip("Descendant too short")
    result = fit_branch_length(anc, desc, 0.1, 0.2, Q, pi)
    assert result["best_t"] > 0
    # Best t should be finite
    assert np.isfinite(result["best_t"])


def test_fit_all_pairs(jc69_model):
    Q, pi = jc69_model
    seqs = {
        "A": jnp.array([0, 1, 2, 3]),
        "B": jnp.array([0, 1, 2, 3]),
        "C": jnp.array([1, 2, 3, 0]),
    }
    results = fit_all_pairs(seqs, Q, pi, n_iter=3)
    assert len(results) == 3  # AB, AC, BC
    for key, result in results.items():
        assert np.isfinite(result["final_log_prob"])

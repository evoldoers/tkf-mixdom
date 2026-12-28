"""Tests for MSA likelihood computation."""

import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.dp.hmm import safe_log
from tkfmixdom.jax.simulate.msa import alignment_to_states, pairwise_log_likelihood


@pytest.fixture
def simple_model():
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])
    return log_trans, state_types, sub_matrix, pi


def test_alignment_to_states_match():
    """All matches."""
    anc = jnp.array([0, 1, 2])
    desc = jnp.array([0, 1, 2])
    states, ac, dc = alignment_to_states(anc, desc)
    assert states == [M, M, M]
    assert ac == [0, 1, 2]
    assert dc == [0, 1, 2]


def test_alignment_to_states_mixed():
    """Mix of M, I, D."""
    anc = jnp.array([0, -1, 1, 2, -1])
    desc = jnp.array([0, 3, 1, -1, 2])
    states, ac, dc = alignment_to_states(anc, desc)
    assert states == [M, I, M, D, I]


def test_pairwise_likelihood_finite(simple_model):
    """Pairwise likelihood should be finite and negative."""
    log_trans, state_types, sub_matrix, pi = simple_model
    states = [M, M, M]
    anc_chars = [0, 1, 2]
    desc_chars = [0, 1, 2]
    lp = pairwise_log_likelihood(log_trans, state_types, states, anc_chars, desc_chars,
                                  sub_matrix, pi)
    assert jnp.isfinite(lp)
    assert lp < 0


def test_pairwise_vs_forward(simple_model):
    """Fixed alignment likelihood should be <= forward (which sums all alignments)."""
    from tkfmixdom.jax.dp.hmm import forward_2d, safe_log
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])

    # Forward: sum over all alignments
    log_prob_fwd, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    # Fixed all-match alignment
    states = [M, M, M]
    log_prob_fixed = pairwise_log_likelihood(log_trans, state_types, states,
                                              [0, 1, 2], [0, 1, 2], sub_matrix, pi)

    assert log_prob_fwd >= log_prob_fixed - 1e-6

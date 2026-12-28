"""Tests for JAX-parallelized grammar DP algorithms."""

import numpy as np
import pytest

from tkfmixdom.jax.grammar.scfg import inside_logprob, build_grammar
from tkfmixdom.jax.grammar.scfg_dp import inside_jax, inside_logprob_jax
from tkfmixdom.jax.models.tkf_grammar import (
    build_tkf91_singlet_grammar, build_tkf91_pair_grammar,
    encode_pair_sequence,
)
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- 1D Inside: JAX vs numpy ---

def test_inside_jax_matches_numpy_singlet():
    """JAX Inside should match numpy Inside for TKF91 singlet grammar."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    seq = np.array([0, 1, 2])

    np_lp = inside_logprob(grammar, seq)
    jax_lp = inside_logprob_jax(grammar, seq)

    assert np.isclose(np_lp, jax_lp, atol=1e-6), \
        f"numpy: {np_lp:.6f}, JAX: {jax_lp:.6f}"


def test_inside_jax_matches_numpy_pair(jc69):
    """JAX Inside should match numpy Inside for pair grammar."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, 4)

    np_lp = inside_logprob(grammar, pair_seq)
    jax_lp = inside_logprob_jax(grammar, pair_seq)

    assert np.isclose(np_lp, jax_lp, atol=1e-6), \
        f"numpy: {np_lp:.6f}, JAX: {jax_lp:.6f}"


def test_inside_jax_empty_sequence():
    """JAX Inside handles empty sequence (epsilon-only)."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    seq = np.array([], dtype=np.int32)

    np_lp = inside_logprob(grammar, seq)
    jax_lp = inside_logprob_jax(grammar, seq)

    assert np.isclose(np_lp, jax_lp, atol=1e-6)


def test_inside_jax_simple_binary():
    """JAX Inside matches for a simple binary grammar."""
    nts = ['S', 'A', 'B']
    rules = [
        ('S', [('A', 'N'), ('B', 'N')], 1.0),
        ('A', [(0, 'T')], 1.0),
        ('B', [(1, 'T')], 1.0),
    ]
    grammar = build_grammar(nts, 2, rules, start='S')
    seq = np.array([0, 1])

    np_lp = inside_logprob(grammar, seq)
    jax_lp = inside_logprob_jax(grammar, seq)

    assert np.isclose(np_lp, jax_lp, atol=1e-6)


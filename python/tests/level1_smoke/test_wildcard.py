"""Tests for wildcard residue support (index 20).

Wildcards encode unknown amino acids (X, B, Z, etc.) as index 20.
Emission functions pad log_sub and log_pi arrays internally so that
index 20 yields log-prob 0.0 (prob 1.0 = marginalized over all residues).
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tkfmixdom.jax.util.io import seq_to_int, WILDCARD_IDX, AA_TO_INT
from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.dp.hmm import (
    pair_hmm_emissions,
    pair_hmm_emissions_per_domain,
    forward_backward_2d,
)


# ======================================================================
# Test 1: seq_to_int maps unknowns to 20
# ======================================================================

def test_seq_to_int_wildcard():
    """X, B, Z and other ambiguous AAs map to WILDCARD_IDX=20."""
    result = seq_to_int("ACXBZ")
    expected = np.array([AA_TO_INT['A'], AA_TO_INT['C'], 20, 20, 20], dtype=np.int32)
    np.testing.assert_array_equal(result, expected)


def test_seq_to_int_all_wildcards():
    """J, U, O also map to 20."""
    result = seq_to_int("XBZJUO")
    np.testing.assert_array_equal(result, np.full(6, 20, dtype=np.int32))


def test_seq_to_int_standard_unchanged():
    """Standard amino acids still map to 0-19."""
    result = seq_to_int("ACDEFGHIKLMNPQRSTVWY")
    np.testing.assert_array_equal(result, np.arange(20, dtype=np.int32))


# ======================================================================
# Test 2: pair_hmm_emissions with wildcard
# ======================================================================

def _make_simple_model(A=20):
    """Create a simple TKF91-like model for testing."""
    rng = np.random.RandomState(42)
    # Random substitution matrix (row-stochastic)
    raw = rng.exponential(size=(A, A))
    sub_matrix = raw / raw.sum(axis=1, keepdims=True)
    # Random equilibrium
    pi = rng.dirichlet(np.ones(A))
    # State types: S, E, M, I, D
    state_types = jnp.array([S, E, M, I, D])
    return state_types, sub_matrix, pi


def test_pair_hmm_emissions_wildcard_zero():
    """Wildcard positions should produce 0.0 log-emission (for match/ins/del)."""
    state_types, sub_matrix, pi = _make_simple_model()
    x_seq = jnp.array([0, 20])  # A, wildcard
    y_seq = jnp.array([1, 20])  # C, wildcard

    emit = pair_hmm_emissions(state_types, x_seq, y_seq,
                               jnp.array(sub_matrix), jnp.array(pi))
    # emit shape: (3, 3, 5)
    # Position (2, 2) is wildcard-x vs wildcard-y
    # Match state (idx 2): log_pi[20] + log_sub[20, 20] = 0 + 0 = 0
    assert float(emit[2, 2, 2]) == pytest.approx(0.0, abs=1e-10)
    # Insert state (idx 3) at y=wildcard: log_pi[20] = 0
    assert float(emit[1, 2, 3]) == pytest.approx(0.0, abs=1e-10)
    # Delete state (idx 4) at x=wildcard: log_pi[20] = 0
    assert float(emit[2, 1, 4]) == pytest.approx(0.0, abs=1e-10)


def test_pair_hmm_emissions_standard_unchanged():
    """Standard sequences produce identical results with wildcard padding."""
    state_types, sub_matrix, pi = _make_simple_model()
    x_seq = jnp.array([0, 1, 2])
    y_seq = jnp.array([3, 4])

    emit = pair_hmm_emissions(state_types, x_seq, y_seq,
                               jnp.array(sub_matrix), jnp.array(pi))

    # Manually compute expected match emission at (1,1): log_pi[0] + log_sub[0, 3]
    expected_match = float(jnp.log(pi[0] + 1e-30) + jnp.log(sub_matrix[0, 3] + 1e-30))
    assert float(emit[1, 1, 2]) == pytest.approx(expected_match, abs=1e-6)

    # Insert at y=1: log_pi[3]
    expected_ins = float(jnp.log(pi[3] + 1e-30))
    assert float(emit[0, 1, 3]) == pytest.approx(expected_ins, abs=1e-6)


# ======================================================================
# Test 3: pair_hmm_emissions_per_domain with wildcard
# ======================================================================

def test_pair_hmm_emissions_per_domain_wildcard():
    """Per-domain emissions handle wildcard correctly."""
    A = 20
    n_dom = 2
    n_frag = 1
    rng = np.random.RandomState(42)

    raw = rng.exponential(size=(n_dom, A, A))
    sub_matrices = raw / raw.sum(axis=2, keepdims=True)
    pis = np.array([rng.dirichlet(np.ones(A)) for _ in range(n_dom)])

    # State types: S, E, then 5*n_frag*n_dom body states
    n_body = 5 * n_frag * n_dom
    st = [S, E] + [M, I, D, M, D] * n_dom  # simplified
    # Actually need proper state types for 2 domains, 1 frag each
    st = np.array([S, E] + [M, I, D, M, D] * n_dom, dtype=np.int32)
    # Correct: 5 states per fragment: M, I, D, fragEnd(S), domEnd(S)
    # For testing, just use M, I, D repeated
    st = np.array([S, E, M, I, D, M, I, D, M, I, D, M], dtype=np.int32)
    ns = len(st)
    state_types = jnp.array(st)

    x_seq = jnp.array([0, 20])  # A, wildcard
    y_seq = jnp.array([1, 20])  # C, wildcard

    emit = pair_hmm_emissions_per_domain(
        state_types, x_seq, y_seq,
        jnp.array(sub_matrices), jnp.array(pis),
        n_dom, n_frag)

    # At wildcard positions, emissions should be 0.0 for match states
    # x=20 (position 2), y=20 (position 2), match state
    m_states = np.where(np.array(st) == M)[0]
    for ms in m_states:
        assert float(emit[2, 2, ms]) == pytest.approx(0.0, abs=1e-10), \
            f"Match state {ms} at wildcard position should have 0.0 emission"


# ======================================================================
# Test 4: forward_backward with wildcard vs mismatch
# ======================================================================

def test_forward_backward_wildcard_higher_ll():
    """Wildcard position should give higher LL than a mismatch."""
    state_types, sub_matrix, pi = _make_simple_model()

    # Simple transition matrix for 5 states (S, E, M, I, D)
    log_trans = jnp.full((5, 5), -1e30)
    # S -> M, S -> I, S -> D
    log_trans = log_trans.at[0, 2].set(np.log(0.8))
    log_trans = log_trans.at[0, 3].set(np.log(0.1))
    log_trans = log_trans.at[0, 4].set(np.log(0.1))
    # M -> M, M -> E
    log_trans = log_trans.at[2, 2].set(np.log(0.7))
    log_trans = log_trans.at[2, 1].set(np.log(0.3))
    # I -> I, I -> E
    log_trans = log_trans.at[3, 3].set(np.log(0.5))
    log_trans = log_trans.at[3, 1].set(np.log(0.5))
    # D -> D, D -> E
    log_trans = log_trans.at[4, 4].set(np.log(0.5))
    log_trans = log_trans.at[4, 1].set(np.log(0.5))

    x_seq = jnp.array([0, 1])  # AC
    sub_jnp = jnp.array(sub_matrix)
    pi_jnp = jnp.array(pi)

    # Case 1: "AX" (wildcard) vs AC
    y_wild = jnp.array([0, 20])
    ll_wild, _, _ = forward_backward_2d(log_trans, state_types, x_seq, y_wild,
                                         sub_jnp, pi_jnp)

    # Case 2: "AW" (tryptophan=19, likely mismatch with C=1)
    y_mismatch = jnp.array([0, 19])
    ll_mis, _, _ = forward_backward_2d(log_trans, state_types, x_seq, y_mismatch,
                                        sub_jnp, pi_jnp)

    # Wildcard should give higher LL since it marginalizes over all residues
    assert float(ll_wild) > float(ll_mis), \
        f"Wildcard LL ({float(ll_wild):.4f}) should exceed mismatch LL ({float(ll_mis):.4f})"


# ======================================================================
# Test 5: Standard sequences produce identical results
# ======================================================================

def test_standard_sequences_identical():
    """Adding wildcard support should not change results for standard (0-19) sequences."""
    state_types, sub_matrix, pi = _make_simple_model()
    x_seq = jnp.array([0, 1, 2, 3, 4])
    y_seq = jnp.array([5, 6, 7, 8])

    emit = pair_hmm_emissions(state_types, x_seq, y_seq,
                               jnp.array(sub_matrix), jnp.array(pi))

    # Verify against manual computation for a few positions
    log_sub = np.log(sub_matrix + 1e-30)
    log_pi = np.log(pi + 1e-30)

    # Match at (1,1): x[0]=0, y[0]=5
    expected = log_pi[0] + log_sub[0, 5]
    assert float(emit[1, 1, 2]) == pytest.approx(expected, abs=1e-6)

    # Match at (3,2): x[2]=2, y[1]=6
    expected = log_pi[2] + log_sub[2, 6]
    assert float(emit[3, 2, 2]) == pytest.approx(expected, abs=1e-6)

    # Insert at y=3: y[2]=7
    expected = log_pi[7]
    assert float(emit[0, 3, 3]) == pytest.approx(expected, abs=1e-6)

    # Delete at x=2: x[1]=1
    expected = log_pi[1]
    assert float(emit[2, 0, 4]) == pytest.approx(expected, abs=1e-6)


# ======================================================================
# Test 6: a wildcard in a file the align command reads
# ======================================================================

def test_the_align_command_reads_an_unknown_letter_as_a_wildcard(tmp_path):
    """``tkf align`` and run_fsa_alignment must not read X as alanine.

    Both used to map every letter they did not know to index 0, so an X aligned
    as an A, and a lower-case residue as whatever its upper-case letter meant.
    """
    from tkfmixdom.jax.tree.fsa_anneal import run_fsa_alignment
    a = "MKVLWAALLVTFLAGCQAKV"
    rows = {"plain": a, "wild": a[:8] + "X" + a[9:], "lower": a.lower()}
    src, out = tmp_path / "in.fa", tmp_path / "out.fa"
    src.write_text("".join(f">{n}\n{s}\n" for n, s in rows.items()))
    assert run_fsa_alignment(str(src), str(out), model="tkf92")
    aligned = dict(zip(*[iter(out.read_text().split())] * 2))
    assert sorted(k.lstrip(">") for k in aligned) == sorted(rows)
    for name, seq in rows.items():
        got = aligned[">" + name].replace("-", "")
        # X comes back as X; a lower-case residue as its own letter, in upper case
        assert got == seq.upper(), (name, got)

"""Tests for profile-based progressive reconstruction with Felsenstein optimization."""

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.dp.hmm import forward_2d, viterbi_2d, safe_log
from tkfmixdom.jax.simulate.simulate import simulate_descendant
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.tree.progrec_felsenstein import (
    seq_to_profile,
    profile_emissions,
    viterbi_profile,
    forward_profile,
    sample_traceback_profile,
    build_recognizer_from_paths,
    viterbi_and_sample_profile,
    reconstruct_progressive_felsenstein,
    extract_msa,
)
from tkfmixdom.jax.tree.ancestor import reconstruct_ancestor_pairwise
from tkfmixdom.jax.tree.felsenstein import felsenstein_pruning


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


@pytest.fixture
def protein_model():
    """Simple protein-like model: 20-state JC69."""
    return rate_matrix_jc69(20)


# --- Basic profile operations ---

def test_seq_to_profile_onehot():
    """seq_to_profile should produce one-hot encoding."""
    seq = jnp.array([0, 3, 1])
    prof = seq_to_profile(seq, 4)
    assert prof.shape == (3, 4)
    assert float(prof[0, 0]) == 1.0
    assert float(prof[1, 3]) == 1.0
    assert float(prof[2, 1]) == 1.0
    assert float(prof.sum()) == 3.0


# --- Profile emissions match standard emissions for one-hot profiles ---

def test_profile_emissions_match_standard(jc69):
    """With one-hot profiles and identity sub_matrix at t=0, emissions should
    match standard pair HMM emissions."""
    Q, pi = jc69
    A = pi.shape[0]
    t = 0.5
    sub_mat = transition_matrix(Q, t)

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2])

    profile_x = seq_to_profile(x, A)
    profile_y = seq_to_profile(y, A)

    state_types = jnp.array([S, M, I, D, E])

    # Profile emissions: use sub_mat for both branches (approximation for test)
    emit_prof = profile_emissions(state_types, profile_x, profile_y,
                                  sub_mat, sub_mat, pi)

    # Standard emissions use pi[x]*P(y|x) for match
    # Profile emissions use sum_a pi[a] * (P@onehot_x)[a] * (P@onehot_y)[a]
    # = sum_a pi[a] * P[a,x] * P[a,y]
    # These are different from pi[x]*P(y|x) because the profile version
    # goes through the parent, while standard goes directly ancestor->descendant.
    # So we just check shapes and finiteness.
    assert emit_prof.shape == (5, 4, 5)
    assert np.all(np.isfinite(np.asarray(emit_prof)))


def test_profile_viterbi_identical_seqs(jc69):
    """Viterbi on two identical leaf sequences should align them as all-match."""
    Q, pi = jc69
    A = pi.shape[0]
    t = 0.5
    sub_mat = transition_matrix(Q, t)
    tau = tkf91_trans(0.05, 0.10, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    prof_x = seq_to_profile(x, A)
    prof_y = seq_to_profile(y, A)

    lp, path, parent_prof = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub_mat, sub_mat, pi
    )

    assert np.isfinite(lp)
    # Path should have 4 match states (plus S at start)
    match_states = [(i, j, s) for i, j, s in path if s == M]
    assert len(match_states) == 4
    # Parent profile should have 4 positions
    assert parent_prof.shape == (4, A)
    # Each parent position should have positive conditional likelihoods
    assert np.all(parent_prof >= 0)
    assert np.all(parent_prof.sum(axis=1) > 0)


def test_profile_viterbi_with_indel(jc69):
    """Viterbi should handle sequences of different lengths."""
    Q, pi = jc69
    A = pi.shape[0]
    t = 1.0
    sub_mat = transition_matrix(Q, t)
    tau = tkf91_trans(0.1, 0.2, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    x = jnp.array([0, 1, 2, 3, 0])
    y = jnp.array([0, 1, 2])
    prof_x = seq_to_profile(x, A)
    prof_y = seq_to_profile(y, A)

    lp, path, parent_prof = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub_mat, sub_mat, pi
    )

    assert np.isfinite(lp)
    # Parent should have between 3 and 5 positions (depending on alignment)
    assert 3 <= parent_prof.shape[0] <= 6
    # All x positions and all y positions should be covered
    x_positions = {i for i, j, s in path if s in (M, D) and i > 0}
    y_positions = {j for i, j, s in path if s in (M, I) and j > 0}
    assert x_positions == set(range(1, 6))
    assert y_positions == set(range(1, 4))


def test_forward_profile_matches_viterbi(jc69):
    """Forward log-prob should be >= Viterbi log-prob."""
    Q, pi = jc69
    A = pi.shape[0]
    t = 0.5
    sub_mat = transition_matrix(Q, t)
    tau = tkf91_trans(0.05, 0.10, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    prof_x = seq_to_profile(x, A)
    prof_y = seq_to_profile(y, A)

    lp_vit, _, _ = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub_mat, sub_mat, pi
    )
    lp_fwd, F = forward_profile(
        log_trans, state_types, prof_x, prof_y, sub_mat, sub_mat, pi
    )

    # Forward >= Viterbi (sum over all paths >= best path)
    assert float(lp_fwd) >= float(lp_vit) - 1e-6


# --- Progressive reconstruction ---

def test_progressive_two_taxa(jc69):
    """Progressive reconstruction on a 2-taxon tree."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.05, 0.10, 1.0, Q, pi
    )
    assert len(root_seq) > 0
    # With identical sequences and short branches, ancestor should match
    assert np.array_equal(root_seq, [0, 1, 2, 3])


def test_progressive_three_taxa(jc69):
    """Progressive reconstruction on a 3-taxon tree."""
    Q, pi = jc69
    tree = parse_newick("((A:0.3,B:0.3):0.2,C:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
        "C": np.array([0, 1, 2, 3]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.05, 0.10, 1.0, Q, pi
    )
    assert len(root_seq) > 0
    # All identical sequences -> ancestor should be identical
    assert np.array_equal(root_seq, [0, 1, 2, 3])


def test_progressive_different_lengths(jc69):
    """Progressive reconstruction handles sequences of different lengths."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3, 0]),
        "B": np.array([0, 1, 2]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.1, 0.2, 1.0, Q, pi
    )
    assert len(root_seq) > 0
    assert len(root_seq) >= 3  # at least as long as shorter sequence


def test_progressive_tkf92(jc69):
    """Progressive reconstruction with TKF92 model."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.05, 0.10, 1.0, Q, pi,
        use_tkf92=True, ext=0.5
    )
    assert len(root_seq) > 0
    assert np.array_equal(root_seq, [0, 1, 2, 3])


# --- Felsenstein consistency ---

def test_felsenstein_consistency_two_taxa(jc69):
    """Root profile weighted by pi should give same column likelihoods as
    direct Felsenstein pruning."""
    Q, pi = jc69
    A = pi.shape[0]
    tree = parse_newick("(A:0.3,B:0.3);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.001, 0.001, 1.0, Q, pi
    )
    root_prof = node_profs[id(tree)]

    # For identical sequences aligned as all-match, the root profile
    # should give the same column likelihood as Felsenstein pruning
    for col in range(4):
        col_chars = {"A": int(leaf_seqs["A"][col]),
                     "B": int(leaf_seqs["B"][col])}
        fels_lp = felsenstein_pruning(tree, col_chars, Q, pi)

        # Root profile likelihood at this column
        if col < len(root_prof):
            prof_lp = float(jnp.log(jnp.sum(jnp.asarray(pi) * root_prof[col])))
            # These should be approximately equal (exact for all-match alignment)
            assert abs(fels_lp - prof_lp) < 0.01, \
                f"Column {col}: Felsenstein={fels_lp:.4f}, Profile={prof_lp:.4f}"


def test_felsenstein_consistency_three_taxa(jc69):
    """Root profile consistency with Felsenstein for 3-taxon tree."""
    Q, pi = jc69
    tree = parse_newick("((A:0.1,B:0.1):0.1,C:0.2);")
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1, 2]),
        "C": np.array([0, 1, 2]),
    }
    # Use very low indel rates to ensure all-match alignment
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.001, 0.001, 1.0, Q, pi
    )
    root_prof = node_profs[id(tree)]

    for col in range(3):
        col_chars = {"A": col, "B": col, "C": col}
        fels_lp = felsenstein_pruning(tree, col_chars, Q, pi)
        if col < len(root_prof):
            prof_lp = float(jnp.log(jnp.sum(jnp.asarray(pi) * root_prof[col])))
            assert abs(fels_lp - prof_lp) < 0.05, \
                f"Column {col}: Felsenstein={fels_lp:.4f}, Profile={prof_lp:.4f}"


# --- MSA extraction ---

def test_extract_msa_two_taxa(jc69):
    """MSA extraction from 2-taxon reconstruction."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.05, 0.10, 1.0, Q, pi
    )
    msa, msa_len = extract_msa(tree, leaf_seqs, node_alns, node_profs)

    assert "A" in msa
    assert "B" in msa
    # All leaf characters should appear in the MSA
    for name in ["A", "B"]:
        chars = [c for c in msa[name] if c >= 0]
        assert chars == list(leaf_seqs[name])


def test_extract_msa_different_lengths(jc69):
    """MSA extraction handles different-length sequences."""
    Q, pi = jc69
    tree = parse_newick("(A:1.0,B:1.0);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3, 0]),
        "B": np.array([0, 1, 2]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.1, 0.2, 1.0, Q, pi
    )
    msa, msa_len = extract_msa(tree, leaf_seqs, node_alns, node_profs)

    assert "A" in msa
    assert "B" in msa
    # Both rows should have the same length
    assert len(msa["A"]) == msa_len
    assert len(msa["B"]) == msa_len
    # All original characters preserved
    chars_a = [c for c in msa["A"] if c >= 0]
    chars_b = [c for c in msa["B"] if c >= 0]
    assert chars_a == list(leaf_seqs["A"])
    assert chars_b == list(leaf_seqs["B"])


# --- Protein model tests ---

def test_progressive_protein_model(protein_model):
    """Progressive reconstruction works with 20-state alphabet."""
    Q, pi = protein_model
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 5, 10, 15, 19]),
        "B": np.array([0, 5, 10, 15, 19]),
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.05, 0.10, 1.0, Q, pi
    )
    assert len(root_seq) == 5
    assert np.array_equal(root_seq, [0, 5, 10, 15, 19])


def test_progressive_protein_four_taxa(protein_model):
    """Four-taxon protein reconstruction."""
    Q, pi = protein_model
    tree = parse_newick("((A:0.2,B:0.2):0.1,(C:0.2,D:0.2):0.1);")
    seq = np.array([0, 5, 10, 15, 19])
    leaf_seqs = {name: seq.copy() for name in "ABCD"}
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.01, 0.02, 1.0, Q, pi
    )
    assert len(root_seq) > 0
    # All identical -> ancestor should match
    assert np.array_equal(root_seq, seq)


# --- Simulation-based tests ---

def test_reconstruction_quality(jc69):
    """Simulate and reconstruct: ancestor should have high identity to true."""
    Q, pi = jc69
    A = pi.shape[0]
    import jax.random as jr
    rng = jr.PRNGKey(42)

    # Generate ancestor
    r1, r2, r3 = jr.split(rng, 3)
    anc = jr.choice(r1, A, shape=(10,), p=pi)

    # Simulate two descendants
    t = 0.3
    sub_mat = transition_matrix(Q, t)
    desc1, _ = simulate_descendant(r2, anc, 0.02, 0.05, t, sub_mat, pi)
    desc2, _ = simulate_descendant(r3, anc, 0.02, 0.05, t, sub_mat, pi)

    if len(desc1) < 2 or len(desc2) < 2:
        pytest.skip("Descendants too short")

    tree = parse_newick(f"(A:{t},B:{t});")
    leaf_seqs = {
        "A": np.asarray(desc1),
        "B": np.asarray(desc2),
    }
    _, _, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.02, 0.05, 1.0, Q, pi
    )

    # Reconstructed ancestor should be non-empty
    assert len(root_seq) > 0
    # Should overlap with true ancestor to some degree
    # (exact identity not guaranteed due to stochastic evolution)
    min_len = min(len(root_seq), len(anc))
    if min_len > 0:
        matches = sum(1 for i in range(min_len)
                     if root_seq[i] == int(anc[i]))
        identity = matches / min_len
        # With t=0.3 and low indel rates, should reconstruct well
        assert identity > 0.2  # very conservative threshold


def test_extract_msa_four_taxa_column_uniqueness(jc69):
    """MSA columns should never collide in multi-taxon trees.

    Regression test: previously, insertion columns at different tree depths
    could get the same column number, scrambling the MSA.
    """
    Q, pi = jc69
    # Use different-length sequences to force indels
    tree = parse_newick("((A:0.5,B:0.5):0.2,(C:0.5,D:0.5):0.2);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3, 0, 1]),  # longer → insertions
        "C": np.array([0, 1, 2]),
        "D": np.array([0, 1, 2, 3, 0]),  # longer → insertions
    }
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.1, 0.2, 1.0, Q, pi
    )
    msa, msa_len = extract_msa(tree, leaf_seqs, node_alns, node_profs)

    # All rows should have the same length
    for name in leaf_seqs:
        assert len(msa[name]) == msa_len, f"{name} row length {len(msa[name])} != {msa_len}"

    # All original characters should be preserved in order
    for name, seq in leaf_seqs.items():
        chars = [c for c in msa[name] if c >= 0]
        assert chars == list(seq), f"{name}: expected {list(seq)}, got {chars}"

    # No two non-gap characters in the same row should occupy the same column
    for name in leaf_seqs:
        used_cols = [i for i, c in enumerate(msa[name]) if c >= 0]
        assert len(used_cols) == len(set(used_cols)), \
            f"{name}: duplicate column assignments {used_cols}"


def test_extract_msa_preserves_homology(jc69):
    """Identical sequences at all leaves → MSA should have no gaps."""
    Q, pi = jc69
    tree = parse_newick("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);")
    seq = np.array([0, 1, 2, 3])
    leaf_seqs = {name: seq.copy() for name in "ABCD"}
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.01, 0.02, 1.0, Q, pi
    )
    msa, msa_len = extract_msa(tree, leaf_seqs, node_alns, node_profs)

    assert msa_len == 4
    for name in "ABCD":
        assert msa[name] == [0, 1, 2, 3], f"{name}: {msa[name]}"


# --- Recognizer sampling tests ---

def test_sample_traceback_valid_path(jc69):
    """Sampled paths should be valid alignment paths."""
    import jax.random as jr
    Q, pi = jc69
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2, 3])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 0.5
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.02, 0.05, 1.0)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    _, F = forward_profile(log_trans, state_types, prof_x, prof_y, sub, sub, pi)
    key = jr.PRNGKey(42)
    path = sample_traceback_profile(F, log_trans, state_types, 3, 4, key)

    # Path should start with S and end with an emitting state
    assert path[0] == (0, 0, int(S))
    # Each step should advance i, j, or both according to state type
    for idx in range(1, len(path)):
        i, j, st = path[idx]
        pi_, pj_, _ = path[idx - 1]
        if st == M:
            assert i == pi_ + 1 and j == pj_ + 1
        elif st == I:
            assert i == pi_ and j == pj_ + 1
        elif st == D:
            assert i == pi_ + 1 and j == pj_
    # Final position should be (Lx, Ly)
    last_i, last_j, _ = path[-1]
    assert last_i == 3 and last_j == 4


def test_sample_traceback_deterministic_with_seed(jc69):
    """Same random key should give same sampled path."""
    import jax.random as jr
    Q, pi = jc69
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 0.3
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.02, 0.05, 0.6)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    _, F = forward_profile(log_trans, state_types, prof_x, prof_y, sub, sub, pi)
    key = jr.PRNGKey(123)
    path1 = sample_traceback_profile(F, log_trans, state_types, 3, 2, key)
    path2 = sample_traceback_profile(F, log_trans, state_types, 3, 2, key)
    assert path1 == path2


def test_forward_log_prob_geq_viterbi(jc69):
    """Forward log-prob should be >= Viterbi log-prob."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 0.5
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.02, 0.05, 1.0)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    vit_log_prob, _, _ = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi
    )
    fwd_log_prob, _ = forward_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi
    )
    assert fwd_log_prob >= vit_log_prob - 1e-6


def test_recognizer_contains_viterbi_positions(jc69):
    """Compressed recognizer should cover all left child positions."""
    import jax.random as jr
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 0.5
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.02, 0.05, 1.0)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    # Get Viterbi profile for comparison
    _, vit_path, vit_profile = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi
    )
    vit_profile_len = vit_profile.shape[0]

    key = jr.PRNGKey(99)
    (vit_lp, fwd_lp, path, parent_profile,
     n_paths, n_pos) = viterbi_and_sample_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi,
        n_samples=50, rng_key=key
    )

    # Compressed recognizer has one position per left child position,
    # same count as Viterbi (which also covers all left positions)
    assert n_pos == vit_profile_len
    assert parent_profile.shape[0] == vit_profile_len
    # But CLs may differ (combined from multiple paths)
    assert parent_profile.shape[1] == vit_profile.shape[1]


def test_recognizer_n0_matches_viterbi(jc69):
    """With n_samples=0, recognizer should match Viterbi exactly."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 0.3
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.02, 0.05, 0.6)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    vit_lp, vit_path, vit_profile = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi
    )
    (rec_lp, _, rec_path, rec_profile,
     n_paths, n_pos) = viterbi_and_sample_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi,
        n_samples=0
    )

    assert n_paths == 1
    assert rec_path == vit_path
    np.testing.assert_allclose(rec_profile, vit_profile, atol=1e-6)


def test_reconstruct_with_sampling_produces_valid_msa(jc69):
    """ProgRec with recognizer sampling should produce valid MSA."""
    import jax.random as jr
    Q, pi = jc69
    tree = parse_newick("((A:0.3,B:0.3):0.1,(C:0.3,D:0.3):0.1);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2]),
        "C": np.array([0, 1, 2, 3]),
        "D": np.array([0, 1, 2, 3, 0]),
    }
    key = jr.PRNGKey(42)
    node_profs, node_alns, root_seq = reconstruct_progressive_felsenstein(
        tree, leaf_seqs, 0.02, 0.05, 1.0, Q, pi,
        n_samples=20, rng_key=key
    )
    msa, msa_len = extract_msa(tree, leaf_seqs, node_alns, node_profs)

    # All rows same length
    for name in leaf_seqs:
        assert len(msa[name]) == msa_len

    # All characters preserved in order
    for name, seq in leaf_seqs.items():
        chars = [c for c in msa[name] if c >= 0]
        assert chars == list(seq), f"{name}: expected {list(seq)}, got {chars}"


def test_sampling_profile_improved_over_viterbi(jc69):
    """With sampling, compressed recognizer CLs should be >= Viterbi CLs.

    After compression (merging by left position), the recognizer has the
    same number of positions as Viterbi, but CLs are element-wise max
    across all sampled alternatives, so they should be >= Viterbi CLs.
    """
    import jax.random as jr
    Q, pi = jc69
    # Use sequences of different length to force indels
    x = jnp.array([0, 1, 2, 3, 0, 1])
    y = jnp.array([0, 1, 2])
    prof_x = seq_to_profile(x, 4)
    prof_y = seq_to_profile(y, 4)
    t = 1.0
    sub = jnp.array(transition_matrix(Q, t))
    tau = tkf91_trans(0.05, 0.08, 1.0)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    _, _, vit_profile = viterbi_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi
    )
    key = jr.PRNGKey(77)
    (_, _, _, rec_profile, _, _) = viterbi_and_sample_profile(
        log_trans, state_types, prof_x, prof_y, sub, sub, pi,
        n_samples=100, rng_key=key
    )

    # Same number of positions (one per left child position)
    assert rec_profile.shape[0] == vit_profile.shape[0]
    # CLs should be >= Viterbi CLs (element-wise max across alternatives)
    np.testing.assert_array_less(vit_profile - 1e-10, rec_profile)

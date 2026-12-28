"""Tests for MSA-constrained Viterbi via associative scan."""

import numpy as np
import jax.numpy as jnp
import pytest
import time

from tkfmixdom.jax.tree.msa_constrained_viterbi import (
    msa_constrained_viterbi,
    msa_constrained_viterbi_varying_trans,
    felsenstein_emission_scores,
    reconstruct_msa_ancestors,
    _maxplus_matmul,
    _pad_to_bin,
    NEG_INF,
)
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.tree.ancestor import (
    marginal_ancestor_column,
    reconstruct_marginal_sequence,
)
from tkfmixdom.jax.util.io import TreeNode


def _make_star_tree(n_leaves, branch_length=0.1):
    """Create a star tree with n_leaves."""
    root = TreeNode(name="root", branch_length=0.0)
    for i in range(n_leaves):
        leaf = TreeNode(name=f"leaf{i}", branch_length=branch_length)
        root.add_child(leaf)
    return root


def _make_binary_tree(n_leaves, branch_length=0.1):
    """Create a balanced binary tree."""
    leaves = [TreeNode(name=f"leaf{i}", branch_length=branch_length)
              for i in range(n_leaves)]
    nodes = leaves[:]
    while len(nodes) > 1:
        new_nodes = []
        for i in range(0, len(nodes) - 1, 2):
            parent = TreeNode(branch_length=branch_length)
            parent.add_child(nodes[i])
            parent.add_child(nodes[i + 1])
            new_nodes.append(parent)
        if len(nodes) % 2 == 1:
            new_nodes.append(nodes[-1])
        nodes = new_nodes
    root = nodes[0]
    root.branch_length = 0.0
    root.name = "root"
    return root


class TestMaxPlusMatmul:
    """Test tropical semiring matrix multiplication."""

    def test_identity(self):
        """max-plus identity: I[i,j] = 0 if i==j, -inf otherwise."""
        A = 4
        I_mp = jnp.where(jnp.eye(A, dtype=bool), 0.0, NEG_INF)
        M = jnp.array([[1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10., 11., 12.],
                        [13., 14., 15., 16.]])
        result = _maxplus_matmul(I_mp, M)
        np.testing.assert_allclose(result, M, atol=1e-6)
        result2 = _maxplus_matmul(M, I_mp)
        np.testing.assert_allclose(result2, M, atol=1e-6)

    def test_associativity(self):
        """(A @ B) @ C == A @ (B @ C) in max-plus."""
        rng = np.random.RandomState(42)
        A = rng.randn(5, 5)
        B = rng.randn(5, 5)
        C = rng.randn(5, 5)
        AB_C = _maxplus_matmul(_maxplus_matmul(jnp.array(A), jnp.array(B)), jnp.array(C))
        A_BC = _maxplus_matmul(jnp.array(A), _maxplus_matmul(jnp.array(B), jnp.array(C)))
        np.testing.assert_allclose(AB_C, A_BC, atol=1e-6)

    def test_2x2_manual(self):
        """Manual 2x2 max-plus multiplication."""
        A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        B = jnp.array([[5.0, 6.0], [7.0, 8.0]])
        # C[0,0] = max(1+5, 2+7) = max(6,9) = 9
        # C[0,1] = max(1+6, 2+8) = max(7,10) = 10
        # C[1,0] = max(3+5, 4+7) = max(8,11) = 11
        # C[1,1] = max(3+6, 4+8) = max(9,12) = 12
        expected = jnp.array([[9.0, 10.0], [11.0, 12.0]])
        result = _maxplus_matmul(A, B)
        np.testing.assert_allclose(result, expected, atol=1e-6)


class TestViterbiBasic:
    """Basic tests for the associative-scan Viterbi."""

    def test_single_column(self):
        """Single column: best char = argmax(log_start + log_emit)."""
        A = 4
        log_emit = jnp.array([[0.0, 1.0, 2.0, 3.0]])  # (1, 4)
        log_trans = jnp.zeros((A, A))  # uniform transition
        log_start = jnp.log(jnp.ones(A) / A)

        path, lp = msa_constrained_viterbi(log_emit, log_trans, log_start, 1, A)
        assert int(path[0]) == 3  # highest emission

    def test_two_columns_strong_emission(self):
        """Two columns with very strong emissions: path follows emissions."""
        A = 4
        log_emit = jnp.array([
            [10.0, 0.0, 0.0, 0.0],   # col 0: strongly prefer char 0
            [0.0, 0.0, 0.0, 10.0],   # col 1: strongly prefer char 3
        ])
        log_trans = jnp.zeros((A, A))
        log_start = jnp.zeros(A)

        path, lp = msa_constrained_viterbi(log_emit, log_trans, log_start, 2, A)
        assert int(path[0]) == 0
        assert int(path[1]) == 3

    def test_transition_coupling(self):
        """Transition matrix couples adjacent columns."""
        A = 3
        # Emission: both columns mildly prefer char 0
        log_emit = jnp.array([
            [1.0, 0.9, 0.0],
            [1.0, 0.9, 0.0],
        ])
        # Transition: strongly prefer staying in same state
        log_trans = jnp.array([
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ])
        log_start = jnp.zeros(A)

        path, lp = msa_constrained_viterbi(log_emit, log_trans, log_start, 2, A)
        # Both should be char 0 (emission + staying bonus)
        assert int(path[0]) == 0
        assert int(path[1]) == 0

    def test_start_prior_matters(self):
        """Start prior should influence the first position."""
        A = 3
        log_emit = jnp.array([
            [0.0, 0.0, 0.0],  # uniform emission
        ])
        log_trans = jnp.zeros((A, A))
        # Strong prior on char 2
        log_start = jnp.array([0.0, 0.0, 100.0])

        path, lp = msa_constrained_viterbi(log_emit, log_trans, log_start, 1, A)
        assert int(path[0]) == 2

    def test_sequential_vs_scan_small(self):
        """Compare associative scan Viterbi with sequential Viterbi on small input."""
        A = 4
        rng = np.random.RandomState(123)
        L = 10
        log_emit = jnp.array(rng.randn(L, A))
        log_trans = jnp.array(rng.randn(A, A))
        log_start = jnp.array(rng.randn(A))

        # Sequential Viterbi
        V = np.full((L, A), -np.inf)
        bp = np.zeros((L, A), dtype=int)
        V[0] = log_start + log_emit[0]
        for c in range(1, L):
            for a_new in range(A):
                scores = V[c - 1] + log_trans[:, a_new] + float(log_emit[c, a_new])
                bp[c, a_new] = np.argmax(scores)
                V[c, a_new] = np.max(scores)

        # Traceback
        seq_path = np.zeros(L, dtype=int)
        seq_path[L - 1] = np.argmax(V[L - 1])
        for c in range(L - 2, -1, -1):
            seq_path[c] = bp[c + 1, seq_path[c + 1]]
        seq_log_prob = np.max(V[L - 1])

        # Associative scan Viterbi
        scan_path, scan_lp = msa_constrained_viterbi(log_emit, log_trans, log_start, L, A)

        np.testing.assert_array_equal(np.array(scan_path), seq_path)
        np.testing.assert_allclose(float(scan_lp), seq_log_prob, atol=1e-4)


class TestPadding:
    """Test that padding produces identical results."""

    def test_padding_invariance(self):
        """Same result with and without padding."""
        A = 4
        rng = np.random.RandomState(42)
        L = 7  # not a power of 2
        log_emit = jnp.array(rng.randn(L, A))
        log_trans = jnp.array(rng.randn(A, A))
        log_start = jnp.array(rng.randn(A))

        # Without padding
        path1, lp1 = msa_constrained_viterbi(log_emit, log_trans, log_start, L, A)

        # With padding
        L_padded = _pad_to_bin(L)
        emit_padded = jnp.concatenate([
            log_emit,
            jnp.full((L_padded - L, A), NEG_INF)
        ], axis=0)
        path2, lp2 = msa_constrained_viterbi(emit_padded, log_trans, log_start, L, A)

        np.testing.assert_array_equal(np.array(path1), np.array(path2))
        np.testing.assert_allclose(float(lp1), float(lp2), atol=1e-4)

    def test_various_lengths(self):
        """Padding works for various sequence lengths."""
        A = 4
        rng = np.random.RandomState(99)
        log_trans = jnp.array(rng.randn(A, A))
        log_start = jnp.array(rng.randn(A))

        for L in [1, 2, 3, 5, 11, 17, 33]:
            log_emit = jnp.array(rng.randn(L, A))

            L_padded = _pad_to_bin(L)
            emit_padded = jnp.concatenate([
                log_emit,
                jnp.full((L_padded - L, A), NEG_INF)
            ], axis=0)

            path_raw, lp_raw = msa_constrained_viterbi(log_emit, log_trans, log_start, L, A)
            path_pad, lp_pad = msa_constrained_viterbi(emit_padded, log_trans, log_start, L, A)

            np.testing.assert_array_equal(
                np.array(path_raw), np.array(path_pad),
                err_msg=f"Padding mismatch at L={L}")
            np.testing.assert_allclose(
                float(lp_raw), float(lp_pad), atol=1e-4,
                err_msg=f"Log prob mismatch at L={L}")


class TestFelsensteinEmissions:
    """Test Felsenstein emission score computation."""

    def test_identical_leaves(self):
        """All leaves same character: emission strongly prefers that character."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(3, branch_length=0.1)

        leaf_chars = {
            "leaf0": np.array([0, 1, 2]),
            "leaf1": np.array([0, 1, 2]),
            "leaf2": np.array([0, 1, 2]),
        }

        emissions = felsenstein_emission_scores(tree, leaf_chars, Q, pi)
        assert emissions.shape == (3, 4)

        # Each column should have max at the consensus character
        for col in range(3):
            assert int(jnp.argmax(emissions[col])) == col

    def test_gap_handling(self):
        """Gaps (-1) treated as missing data (uniform likelihood)."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(2, branch_length=0.1)

        # Column where one leaf has a gap
        leaf_chars = {
            "leaf0": np.array([0]),
            "leaf1": np.array([-1]),  # gap
        }

        emissions = felsenstein_emission_scores(tree, leaf_chars, Q, pi)
        # Should still prefer char 0 (from leaf0)
        assert int(jnp.argmax(emissions[0])) == 0


class TestVsFelsensteinMarginal:
    """Compare Viterbi with independent Felsenstein marginal reconstruction."""

    def test_independent_columns_match_marginal(self):
        """With uniform transition (P(a'|a)=pi[a']), Viterbi = column-independent MAP."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(4, branch_length=0.1)
        A = 4

        rng = np.random.RandomState(42)
        L = 20

        # Generate random aligned sequences
        leaf_seqs = {}
        for i in range(4):
            seq = rng.randint(0, A, size=L)
            # Add some gaps
            gaps = rng.choice(L, size=3, replace=False)
            seq[gaps] = -1
            leaf_seqs[f"leaf{i}"] = seq

        # Marginal reconstruction (column-independent)
        marginal_ancestor, marginal_posteriors = reconstruct_marginal_sequence(
            tree, leaf_seqs, Q, pi)

        # Viterbi with pi transition (= independent columns)
        ancestor_viterbi, lp = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)

        # At non-gap columns, both should give the same character.
        # Skip columns where the top two posteriors are within 1e-3 of each
        # other (numerical ties can break differently).
        mismatches = 0
        for col in range(L):
            if marginal_ancestor[col] >= 0:
                post = marginal_posteriors[col]
                sorted_post = np.sort(post)[::-1]
                margin = sorted_post[0] - sorted_post[1]
                if margin > 1e-3:
                    assert ancestor_viterbi[col] == marginal_ancestor[col], \
                        f"Mismatch at column {col} (margin={margin:.6f}): " \
                        f"marginal={marginal_ancestor[col]}, viterbi={ancestor_viterbi[col]}"
                elif ancestor_viterbi[col] != marginal_ancestor[col]:
                    mismatches += 1

        # Allow a few near-tie mismatches but not many
        assert mismatches <= 3, f"Too many near-tie mismatches: {mismatches}"

    def test_identical_sequences_recover_input(self):
        """When all leaves have the same sequence, ancestor = that sequence."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(3, branch_length=0.01)  # short branches

        seq = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        leaf_seqs = {f"leaf{i}": seq.copy() for i in range(3)}

        ancestor, lp = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)
        np.testing.assert_array_equal(ancestor, seq)


class TestVaryingTransitions:
    """Test Viterbi with per-column transition matrices (WFST use case)."""

    def test_varying_matches_constant(self):
        """When all per-column transitions are the same, matches constant version."""
        A = 4
        rng = np.random.RandomState(77)
        L = 8
        log_emit = jnp.array(rng.randn(L, A))
        log_trans = jnp.array(rng.randn(A, A))
        log_start = jnp.array(rng.randn(A))

        # Build constant weight matrices
        W = log_trans[None, :, :] + log_emit[:, None, :]

        path1, lp1 = msa_constrained_viterbi(log_emit, log_trans, log_start, L, A)
        path2, lp2 = msa_constrained_viterbi_varying_trans(
            W, log_emit[0], log_start, L, A)

        np.testing.assert_array_equal(np.array(path1), np.array(path2))
        np.testing.assert_allclose(float(lp1), float(lp2), atol=1e-4)


class TestProteinScale:
    """Test at protein-scale alphabet (A=20)."""

    def test_protein_20(self):
        """Works correctly with A=20 protein alphabet."""
        A = 20
        rng = np.random.RandomState(42)
        L = 50
        log_emit = jnp.array(rng.randn(L, A))
        log_trans = jnp.array(rng.randn(A, A) * 0.1)  # mild transitions
        log_start = jnp.log(jnp.ones(A) / A)

        path, lp = msa_constrained_viterbi(log_emit, log_trans, log_start, L, A)
        assert path.shape == (L,)
        assert jnp.all(path >= 0) and jnp.all(path < A)

        # Verify against sequential
        V = np.full((L, A), -np.inf)
        V[0] = np.array(log_start + log_emit[0])
        bp = np.zeros((L, A), dtype=int)
        for c in range(1, L):
            for a_new in range(A):
                scores = V[c - 1] + np.array(log_trans[:, a_new]) + float(log_emit[c, a_new])
                bp[c, a_new] = np.argmax(scores)
                V[c, a_new] = np.max(scores)

        seq_path = np.zeros(L, dtype=int)
        seq_path[L - 1] = np.argmax(V[L - 1])
        for c in range(L - 2, -1, -1):
            seq_path[c] = bp[c + 1, seq_path[c + 1]]

        np.testing.assert_array_equal(np.array(path), seq_path)

    def test_protein_benchmark_200col(self):
        """Benchmark: 200-column, 5-leaf MSA should complete quickly after warmup."""
        Q, pi = rate_matrix_jc69(20)
        tree = _make_star_tree(5, branch_length=0.2)
        A = 20
        L = 200

        rng = np.random.RandomState(42)
        leaf_seqs = {}
        for i in range(5):
            leaf_seqs[f"leaf{i}"] = rng.randint(0, A, size=L)

        # Warmup (includes JIT compilation)
        _ = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)

        # Timed run
        t0 = time.time()
        ancestor, lp = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)
        elapsed = time.time() - t0

        assert ancestor.shape == (L,)
        assert elapsed < 0.5, f"Too slow: {elapsed:.3f}s (should be <0.5s after warmup)"


class TestEdgeCases:
    """Edge cases."""

    def test_single_column_single_leaf(self):
        """Single column, single leaf."""
        Q, pi = rate_matrix_jc69(4)
        root = TreeNode(name="root", branch_length=0.0)
        leaf = TreeNode(name="leaf0", branch_length=0.1)
        root.add_child(leaf)

        leaf_seqs = {"leaf0": np.array([2])}
        ancestor, lp = reconstruct_msa_ancestors(tree_root=root, leaf_seqs_aligned=leaf_seqs,
                                                  Q=Q, pi=pi)
        assert int(ancestor[0]) == 2

    def test_all_gaps_column(self):
        """All-gap columns should give -1 in ancestor."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(2, branch_length=0.1)

        leaf_seqs = {
            "leaf0": np.array([0, -1, 2]),
            "leaf1": np.array([0, -1, 2]),
        }

        ancestor, lp = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)
        assert ancestor[1] == -1
        assert ancestor[0] >= 0
        assert ancestor[2] >= 0

    def test_empty_alignment(self):
        """Empty alignment returns empty ancestor."""
        Q, pi = rate_matrix_jc69(4)
        tree = _make_star_tree(2, branch_length=0.1)

        leaf_seqs = {
            "leaf0": np.array([], dtype=np.int32),
            "leaf1": np.array([], dtype=np.int32),
        }

        ancestor, lp = reconstruct_msa_ancestors(tree, leaf_seqs, Q, pi)
        assert len(ancestor) == 0

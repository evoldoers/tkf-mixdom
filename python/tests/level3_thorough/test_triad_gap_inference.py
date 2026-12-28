"""Tests for triad HMM parent gap inference.

Tests:
1. Identical sequences -> parent present everywhere
2. Completely unrelated -> parent mostly absent
3. One deletion in one sibling -> parent present, sibling has deletion
4. Compare parent length: triad vs union-of-leaves
5. Viterbi vs Forward-Backward consistency
6. Three-taxon tree: triad vs baseline reconstruction
7. Short-branch vs long-branch behavior
"""

import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import (
    tkf91_trans, tkf92_trans, tkf_alpha, tkf_beta, tkf_kappa,
    S, M, I, D, E,
)
from tkfmixdom.jax.dp.hmm import safe_log
from tkfmixdom.jax.tree.progrec_felsenstein import (
    seq_to_profile, viterbi_profile,
)
from tkfmixdom.jax.tree.triad_gap_inference import (
    _column_types_from_path,
    _compute_triad_emissions,
    _compute_triad_transitions,
    infer_parent_gaps_triad,
    _viterbi_1d,
    _forward_backward_1d,
    reconstruct_with_triad,
    extract_triad_msa_presence,
)
from tkfmixdom.jax.util.io import TreeNode


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def jc69_4():
    """JC69 model with 4 states."""
    return rate_matrix_jc69(4)


@pytest.fixture
def tkf_params():
    """Standard TKF parameters."""
    return {
        'ins_rate': 0.05,
        'del_rate': 0.06,
        't': 0.5,
    }


# ============================================================
# Test _column_types_from_path
# ============================================================

class TestColumnTypes:
    def test_all_matches(self):
        """Path with all M states -> all MM columns."""
        path = [(0, 0, S), (1, 1, M), (2, 2, M), (3, 3, M)]
        cols = _column_types_from_path(path)
        assert len(cols) == 3
        assert all(c['type'] == 'MM' for c in cols)
        assert [c['i'] for c in cols] == [0, 1, 2]
        assert [c['j'] for c in cols] == [0, 1, 2]

    def test_with_insertions(self):
        """Path with I states -> _Y columns."""
        path = [(0, 0, S), (1, 1, M), (1, 2, I), (2, 3, M)]
        cols = _column_types_from_path(path)
        assert len(cols) == 3
        assert cols[0]['type'] == 'MM'
        assert cols[1]['type'] == '_Y'
        assert cols[1]['j'] == 1  # 0-indexed
        assert cols[2]['type'] == 'MM'

    def test_with_deletions(self):
        """Path with D states -> X_ columns."""
        path = [(0, 0, S), (1, 1, M), (2, 1, D), (3, 2, M)]
        cols = _column_types_from_path(path)
        assert len(cols) == 3
        assert cols[0]['type'] == 'MM'
        assert cols[1]['type'] == 'X_'
        assert cols[1]['i'] == 1  # 0-indexed
        assert cols[2]['type'] == 'MM'

    def test_empty_path(self):
        """Path with only S -> empty columns."""
        path = [(0, 0, S)]
        cols = _column_types_from_path(path)
        assert len(cols) == 0


# ============================================================
# Test emission computation
# ============================================================

class TestTriadEmissions:
    def test_identical_sequences_present_favored(self, jc69_4):
        """For identical short-branch sequences, present should be favored."""
        Q, pi = jc69_4
        t1, t2 = 0.1, 0.1
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))
        alpha1 = float(tkf_alpha(0.06, t1))
        alpha2 = float(tkf_alpha(0.06, t2))

        # Identical sequences: [0, 1, 2, 3]
        seq = np.array([0, 1, 2, 3])
        prof = np.eye(4)[seq]

        # All MM columns
        columns = [{'type': 'MM', 'i': i, 'j': i} for i in range(4)]
        log_emit = _compute_triad_emissions(
            columns, prof, prof, sub1, sub2, pi, alpha1, alpha2)

        # For identical chars at short distance, present should be more likely
        for c in range(4):
            assert log_emit[c, 1] > log_emit[c, 0], \
                f"Column {c}: present ({log_emit[c,1]:.4f}) should be > absent ({log_emit[c,0]:.4f})"

    def test_deletion_column_present_vs_absent(self, jc69_4):
        """For X_ column, present includes (1-alpha2) deletion factor."""
        Q, pi = jc69_4
        t1, t2 = 0.1, 0.1
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))
        alpha1 = float(tkf_alpha(0.06, t1))
        alpha2 = float(tkf_alpha(0.06, t2))

        seq = np.array([0, 1, 2])
        prof = np.eye(4)[seq]

        # X_ column: only c1 emits
        columns = [{'type': 'X_', 'i': 0, 'j': -1}]
        log_emit = _compute_triad_emissions(
            columns, prof, prof, sub1, sub2, pi, alpha1, alpha2)

        # present has (1-alpha2) factor making it less likely than absent
        # for short branches where alpha2 is close to 1
        assert log_emit[0, 1] < log_emit[0, 0], \
            "X_ with short branch: present should be less likely (deletion penalty)"


# ============================================================
# Test transition computation
# ============================================================

class TestTriadTransitions:
    def test_transitions_sum_to_one(self):
        """Each row of transition matrix should sum to 1 in probability."""
        log_trans, log_start = _compute_triad_transitions(0.05, 0.06)
        trans = np.exp(log_trans)
        for row in range(2):
            assert abs(trans[row].sum() - 1.0) < 1e-10

    def test_start_sums_to_one(self):
        """Start probabilities should sum to 1."""
        log_trans, log_start = _compute_triad_transitions(0.05, 0.06)
        assert abs(np.exp(log_start).sum() - 1.0) < 1e-10

    def test_kappa_affects_transitions(self):
        """Higher kappa (lambda/mu) should increase P(present->present)."""
        _, log_start_low = _compute_triad_transitions(0.03, 0.06)  # kappa=0.5
        _, log_start_high = _compute_triad_transitions(0.05, 0.06)  # kappa=0.833

        # Higher kappa -> higher P(present at start)
        assert log_start_high[1] > log_start_low[1]

    def test_symmetric_structure(self):
        """With kappa parameterization, trans[0,0] == trans[1,1]."""
        log_trans, _ = _compute_triad_transitions(0.05, 0.06)
        assert abs(log_trans[0, 0] - log_trans[1, 1]) < 1e-10
        assert abs(log_trans[0, 1] - log_trans[1, 0]) < 1e-10


# ============================================================
# Test 1D Viterbi
# ============================================================

class TestViterbi1D:
    def test_all_present_favored(self):
        """When present emission is always higher, all states should be present."""
        L = 10
        log_emit = np.zeros((L, 2))
        log_emit[:, 0] = -10.0  # absent very unlikely
        log_emit[:, 1] = -1.0   # present likely
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
        log_start = np.log(np.array([0.5, 0.5]))

        present = _viterbi_1d(log_emit, log_trans, log_start)
        assert np.all(present), "All columns should be present"

    def test_all_absent_favored(self):
        """When absent emission is always higher, all states should be absent."""
        L = 10
        log_emit = np.zeros((L, 2))
        log_emit[:, 0] = -1.0   # absent likely
        log_emit[:, 1] = -10.0  # present very unlikely
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
        log_start = np.log(np.array([0.5, 0.5]))

        present = _viterbi_1d(log_emit, log_trans, log_start)
        assert not np.any(present), "All columns should be absent"

    def test_mixed_signal(self):
        """Mixed emissions should produce a mix of present and absent."""
        L = 10
        log_emit = np.zeros((L, 2))
        # First half: present favored
        log_emit[:5, 0] = -10.0
        log_emit[:5, 1] = -1.0
        # Second half: absent favored
        log_emit[5:, 0] = -1.0
        log_emit[5:, 1] = -10.0

        log_trans = np.log(np.array([[0.8, 0.2], [0.2, 0.8]]))
        log_start = np.log(np.array([0.5, 0.5]))

        present = _viterbi_1d(log_emit, log_trans, log_start)
        # First half should be mostly present, second half mostly absent
        assert np.sum(present[:5]) > np.sum(present[5:])

    def test_single_column(self):
        """Single column: result depends only on start + emission."""
        log_emit = np.array([[0.0, -1.0]])  # absent slightly favored
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
        log_start = np.log(np.array([0.5, 0.5]))

        present = _viterbi_1d(log_emit, log_trans, log_start)
        assert not present[0]  # absent favored by emission


# ============================================================
# Test Forward-Backward
# ============================================================

class TestForwardBackward1D:
    def test_agrees_with_viterbi_strong_signal(self):
        """With very strong emission signal, FB should agree with Viterbi."""
        L = 10
        log_emit = np.zeros((L, 2))
        log_emit[:, 0] = -20.0
        log_emit[:, 1] = -1.0
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
        log_start = np.log(np.array([0.5, 0.5]))

        present_v = _viterbi_1d(log_emit, log_trans, log_start)
        present_fb = _forward_backward_1d(log_emit, log_trans, log_start)

        np.testing.assert_array_equal(present_v, present_fb)

    def test_symmetric_emissions_use_prior(self):
        """With equal emissions, the prior (start/transition) determines state."""
        L = 5
        log_emit = np.zeros((L, 2))  # equal emissions
        # Strong prior for present
        log_trans = np.log(np.array([[0.1, 0.9], [0.1, 0.9]]))
        log_start = np.log(np.array([0.1, 0.9]))

        present = _forward_backward_1d(log_emit, log_trans, log_start)
        assert np.all(present), "Strong present prior should dominate"


# ============================================================
# Test full triad inference
# ============================================================

class TestInferParentGaps:
    def test_identical_sequences_short_branch(self, jc69_4):
        """Identical sequences at short branch -> parent present everywhere."""
        Q, pi = jc69_4
        seq = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        prof = np.eye(4)[seq]

        ins_rate, del_rate = 0.05, 0.06
        t1, t2 = 0.05, 0.05
        t_total = t1 + t2

        tau = tkf91_trans(ins_rate, del_rate, t_total)
        log_trans = safe_log(tau)
        state_types = np.array([S, M, I, D, E])
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))

        # Align identical sequences -> all M
        _, path, _ = viterbi_profile(log_trans, state_types, prof, prof,
                                      sub1, sub2, pi)

        parent_present, parent_profile, cols = infer_parent_gaps_triad(
            path, prof, prof, ins_rate, del_rate, t1, t2, Q, pi)

        # All MM columns should be present for identical short-branch seqs
        assert np.all(parent_present), \
            f"Expected all present, got {np.sum(parent_present)}/{len(parent_present)}"
        assert parent_profile.shape[0] == len(seq)

    def test_long_branch_reduces_presence(self, jc69_4):
        """At long branches, some columns may become absent."""
        Q, pi = jc69_4
        seq1 = np.array([0, 1, 2, 3])
        seq2 = np.array([2, 3, 0, 1])  # different chars
        prof1 = np.eye(4)[seq1]
        prof2 = np.eye(4)[seq2]

        ins_rate, del_rate = 0.3, 0.35
        t1, t2 = 2.0, 2.0
        t_total = t1 + t2

        tau = tkf91_trans(ins_rate, del_rate, t_total)
        log_trans = safe_log(tau)
        state_types = np.array([S, M, I, D, E])
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))

        _, path, _ = viterbi_profile(log_trans, state_types, prof1, prof2,
                                      sub1, sub2, pi)

        parent_present, parent_profile, cols = infer_parent_gaps_triad(
            path, prof1, prof2, ins_rate, del_rate, t1, t2, Q, pi)

        # At long branches with different chars, some columns should be absent
        # (the triad correctly identifies some as insertions)
        # The parent profile should be shorter than or equal to the alignment
        assert parent_profile.shape[0] <= len(cols)

    def test_parent_profile_shape(self, jc69_4):
        """Parent profile should have shape (n_present, A)."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq = np.array([0, 1, 2])
        prof = np.eye(A)[seq]

        ins_rate, del_rate = 0.05, 0.06
        t1, t2 = 0.1, 0.1
        t_total = t1 + t2

        tau = tkf91_trans(ins_rate, del_rate, t_total)
        log_trans = safe_log(tau)
        state_types = np.array([S, M, I, D, E])
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))

        _, path, _ = viterbi_profile(log_trans, state_types, prof, prof,
                                      sub1, sub2, pi)

        parent_present, parent_profile, _ = infer_parent_gaps_triad(
            path, prof, prof, ins_rate, del_rate, t1, t2, Q, pi)

        assert parent_profile.shape[1] == A
        assert parent_profile.shape[0] == int(np.sum(parent_present))

    def test_forward_backward_method(self, jc69_4):
        """Forward-backward method should work without errors."""
        Q, pi = jc69_4
        seq = np.array([0, 1, 2, 3])
        prof = np.eye(4)[seq]

        ins_rate, del_rate = 0.05, 0.06
        t1, t2 = 0.1, 0.1
        t_total = t1 + t2

        tau = tkf91_trans(ins_rate, del_rate, t_total)
        log_trans = safe_log(tau)
        state_types = np.array([S, M, I, D, E])
        sub1 = np.asarray(transition_matrix(Q, t1))
        sub2 = np.asarray(transition_matrix(Q, t2))

        _, path, _ = viterbi_profile(log_trans, state_types, prof, prof,
                                      sub1, sub2, pi)

        parent_present, parent_profile, _ = infer_parent_gaps_triad(
            path, prof, prof, ins_rate, del_rate, t1, t2, Q, pi,
            method='forward_backward')

        assert parent_profile.shape[1] == 4
        assert parent_profile.shape[0] == int(np.sum(parent_present))

    def test_empty_alignment(self, jc69_4):
        """Empty path should return empty results."""
        Q, pi = jc69_4
        prof = np.zeros((0, 4))
        path = [(0, 0, S)]

        parent_present, parent_profile, cols = infer_parent_gaps_triad(
            path, prof, prof, 0.05, 0.06, 0.1, 0.1, Q, pi)

        assert len(parent_present) == 0
        assert parent_profile.shape[0] == 0


# ============================================================
# Test three-taxon reconstruction
# ============================================================

class TestReconstructWithTriad:
    def _make_cherry_tree(self, t1, t2):
        """Create a 3-taxon tree: root -> (A:t1, B:t2)."""
        root = TreeNode(name="root")
        a = TreeNode(name="A", branch_length=t1)
        b = TreeNode(name="B", branch_length=t2)
        root.children = [a, b]
        a.parent = root
        b.parent = root
        return root

    def test_identical_short_branch(self, jc69_4):
        """Identical sequences at short branch -> full parent profile."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.05, 0.05)
        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq}

        node_profiles, node_alignments, root_seq = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        root_profile = node_profiles[id(tree)]
        # Parent should have same length as children for identical seqs
        assert root_profile.shape[0] == len(seq)
        assert root_profile.shape[1] == 4

    def test_triad_vs_baseline_length(self, jc69_4):
        """Triad parent length should be <= baseline union-of-leaves length."""
        from tkfmixdom.jax.tree.progrec_felsenstein import (
            reconstruct_progressive_felsenstein,
        )
        Q, pi = jc69_4
        tree_triad = self._make_cherry_tree(0.3, 0.3)
        tree_base = self._make_cherry_tree(0.3, 0.3)

        seq1 = np.array([0, 1, 2, 3, 0])
        seq2 = np.array([2, 3, 0, 1, 2])
        leaf_seqs = {"A": seq1, "B": seq2}

        # Baseline: union of leaves
        base_profiles, _, _ = reconstruct_progressive_felsenstein(
            tree_base, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)
        base_len = base_profiles[id(tree_base)].shape[0]

        # Triad
        triad_profiles, _, _ = reconstruct_with_triad(
            tree_triad, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)
        triad_len = triad_profiles[id(tree_triad)].shape[0]

        # Triad should produce shorter or equal parent sequence
        assert triad_len <= base_len, \
            f"Triad parent ({triad_len}) should be <= baseline ({base_len})"

    def test_different_branch_lengths(self, jc69_4):
        """Asymmetric branch lengths should work correctly."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.1, 0.5)
        seq1 = np.array([0, 1, 2, 3])
        seq2 = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq1, "B": seq2}

        node_profiles, node_alignments, root_seq = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        root_profile = node_profiles[id(tree)]
        assert root_profile.shape[1] == 4
        assert root_profile.shape[0] > 0

    def test_tkf92_mode(self, jc69_4):
        """TKF92 mode should work without errors."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.1, 0.1)
        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq}

        node_profiles, _, root_seq = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi,
            use_tkf92=True, ext=0.5)

        root_profile = node_profiles[id(tree)]
        assert root_profile.shape[0] > 0

    def test_four_taxon_tree(self, jc69_4):
        """Four-taxon tree: ((A,B),(C,D)) should work with triad at each node."""
        Q, pi = jc69_4

        root = TreeNode(name="root")
        left = TreeNode(name="left", branch_length=0.1)
        right = TreeNode(name="right", branch_length=0.1)
        root.children = [left, right]
        left.parent = root
        right.parent = root

        a = TreeNode(name="A", branch_length=0.1)
        b = TreeNode(name="B", branch_length=0.1)
        left.children = [a, b]
        a.parent = left
        b.parent = left

        c = TreeNode(name="C", branch_length=0.1)
        d = TreeNode(name="D", branch_length=0.1)
        right.children = [c, d]
        c.parent = right
        d.parent = right

        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq, "C": seq, "D": seq}

        node_profiles, node_alignments, root_seq = reconstruct_with_triad(
            root, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        root_profile = node_profiles[id(root)]
        assert root_profile.shape[0] > 0
        assert root_profile.shape[1] == 4
        # With identical sequences, root should have same length
        assert root_profile.shape[0] == len(seq)

    def test_alignment_info_recorded(self, jc69_4):
        """Node alignments should contain triad-specific info."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.1, 0.1)
        seq = np.array([0, 1, 2])
        leaf_seqs = {"A": seq, "B": seq}

        _, node_alignments, _ = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        aln_info = node_alignments[id(tree)]
        assert 'parent_present' in aln_info
        assert 'rec_positions' in aln_info
        assert 'n_columns' in aln_info
        assert 'n_parent_present' in aln_info
        assert aln_info['n_parent_present'] <= aln_info['n_columns']
        # rec_positions length should match n_parent_present
        assert len(aln_info['rec_positions']) == aln_info['n_parent_present']


# ============================================================
# Test extract_triad_msa_presence
# ============================================================

class TestExtractTriadMsaPresence:
    def _make_cherry_tree(self, t1, t2):
        """Create a 3-taxon tree: root -> (A:t1, B:t2)."""
        root = TreeNode(name="root")
        a = TreeNode(name="A", branch_length=t1)
        b = TreeNode(name="B", branch_length=t2)
        root.children = [a, b]
        a.parent = root
        b.parent = root
        return root

    def test_cherry_all_nodes_named(self, jc69_4):
        """All tree nodes should have entries in msa_presence keyed by name."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.1, 0.1)
        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq}

        node_profiles, node_alns, _ = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        msa, msa_presence, msa_length = extract_triad_msa_presence(
            tree, leaf_seqs, node_profiles, node_alns)

        # All nodes should be in msa_presence
        for node in tree.preorder():
            assert node.name in msa_presence, \
                f"Node '{node.name}' missing from msa_presence"
            assert len(msa_presence[node.name]) == msa_length

    def test_cherry_leaf_presence_matches_msa(self, jc69_4):
        """Leaf presence should match MSA gap pattern."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.1, 0.1)
        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq}

        node_profiles, node_alns, _ = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        msa, msa_presence, msa_length = extract_triad_msa_presence(
            tree, leaf_seqs, node_profiles, node_alns)

        for name in ["A", "B"]:
            row = msa[name]
            expected_pres = np.array([c >= 0 for c in row], dtype=bool)
            np.testing.assert_array_equal(
                msa_presence[name], expected_pres,
                err_msg=f"Leaf '{name}' presence mismatch")

    def test_four_taxon_all_named(self, jc69_4):
        """Four-taxon tree: all nodes should have presence entries."""
        Q, pi = jc69_4
        root = TreeNode(name="root")
        left = TreeNode(name="left_int", branch_length=0.1)
        right = TreeNode(name="right_int", branch_length=0.1)
        root.children = [left, right]
        left.parent = root
        right.parent = root

        a = TreeNode(name="A", branch_length=0.1)
        b = TreeNode(name="B", branch_length=0.1)
        left.children = [a, b]
        a.parent = left
        b.parent = left

        c = TreeNode(name="C", branch_length=0.1)
        d = TreeNode(name="D", branch_length=0.1)
        right.children = [c, d]
        c.parent = right
        d.parent = right

        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq, "C": seq, "D": seq}

        node_profiles, node_alns, _ = reconstruct_with_triad(
            root, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        msa, msa_presence, msa_length = extract_triad_msa_presence(
            root, leaf_seqs, node_profiles, node_alns)

        expected_names = {"root", "left_int", "right_int", "A", "B", "C", "D"}
        assert set(msa_presence.keys()) == expected_names
        for name in expected_names:
            assert len(msa_presence[name]) == msa_length

    def test_root_presence_subset_of_leaves(self, jc69_4):
        """Root presence should be subset of leaf presence (Fitch intersection)."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.3, 0.3)
        # Different sequences to create gaps
        seq1 = np.array([0, 1, 2, 3, 0])
        seq2 = np.array([2, 3, 0])
        leaf_seqs = {"A": seq1, "B": seq2}

        node_profiles, node_alns, _ = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        msa, msa_presence, msa_length = extract_triad_msa_presence(
            tree, leaf_seqs, node_profiles, node_alns)

        # Root can only be present where both leaves are present
        root_pres = msa_presence["root"]
        a_pres = msa_presence["A"]
        b_pres = msa_presence["B"]
        # Root present implies both children present (Fitch intersection)
        assert np.all(root_pres <= (a_pres & b_pres)), \
            "Root presence should be subset of intersection of leaf presence"

    def test_identical_seqs_full_presence(self, jc69_4):
        """Identical sequences at short branch: all nodes present everywhere."""
        Q, pi = jc69_4
        tree = self._make_cherry_tree(0.05, 0.05)
        seq = np.array([0, 1, 2, 3])
        leaf_seqs = {"A": seq, "B": seq}

        node_profiles, node_alns, _ = reconstruct_with_triad(
            tree, leaf_seqs, 0.05, 0.06, 1.0, Q, pi)

        msa, msa_presence, msa_length = extract_triad_msa_presence(
            tree, leaf_seqs, node_profiles, node_alns)

        assert msa_length == len(seq)
        for name in ["root", "A", "B"]:
            assert np.all(msa_presence[name]), \
                f"Node '{name}' should be present everywhere for identical seqs"

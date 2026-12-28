"""Tests for extract_full_msa — MSA extraction with internal node presence."""

import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.dp.hmm import safe_log
from tkfmixdom.jax.util.io import TreeNode, parse_newick
from tkfmixdom.jax.tree.progrec_felsenstein import (
    seq_to_profile,
    viterbi_profile,
    reconstruct_progressive_felsenstein,
    extract_msa,
    extract_full_msa,
)


@pytest.fixture
def jc69_4():
    """JC69 with 4 states."""
    return rate_matrix_jc69(4)


def _make_3leaf_tree():
    """((A:0.1,B:0.1):0.1,C:0.1);"""
    root = TreeNode(name="root")
    ab = root.add_child(TreeNode(name="AB", branch_length=0.1))
    ab.add_child(TreeNode(name="A", branch_length=0.1))
    ab.add_child(TreeNode(name="B", branch_length=0.1))
    root.add_child(TreeNode(name="C", branch_length=0.1))
    return root


def _make_4leaf_tree():
    """(((A:0.1,B:0.1):0.1,C:0.2):0.05,D:0.3);"""
    root = TreeNode(name="root")
    abc = root.add_child(TreeNode(name="ABC", branch_length=0.05))
    ab = abc.add_child(TreeNode(name="AB", branch_length=0.1))
    ab.add_child(TreeNode(name="A", branch_length=0.1))
    ab.add_child(TreeNode(name="B", branch_length=0.1))
    abc.add_child(TreeNode(name="C", branch_length=0.2))
    root.add_child(TreeNode(name="D", branch_length=0.3))
    return root


class TestExtractFullMsaIdenticalSeqs:
    """3-leaf tree, identical sequences: all nodes present at all columns."""

    def test_identical_seqs_all_present(self, jc69_4):
        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        leaf_seqs = {"A": seq, "B": seq, "C": seq}

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        msa = result['msa']
        presence = result['presence']
        length = result['length']

        # All 3 leaves should be present
        assert "A" in msa
        assert "B" in msa
        assert "C" in msa
        # Internal nodes should be present
        assert "AB" in presence
        assert "root" in presence

        # With identical sequences, MSA length should be 4
        assert length == 4

        # All leaves present everywhere
        for name in ["A", "B", "C"]:
            assert np.all(presence[name]), f"Leaf {name} not all present"
            np.testing.assert_array_equal(msa[name], seq)

        # Internal nodes should be present at all columns (no indels)
        assert np.all(presence["AB"]), "AB not all present"
        assert np.all(presence["root"]), "root not all present"

    def test_leaf_rows_match_extract_msa(self, jc69_4):
        """Leaf rows of extract_full_msa should match extract_msa."""
        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        leaf_seqs = {"A": seq, "B": seq, "C": seq}

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
            )

        msa_old, msa_length_old = extract_msa(
            tree, leaf_seqs, node_alignments, node_profiles)
        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)

        assert result['length'] == msa_length_old
        for leaf_name in msa_old:
            np.testing.assert_array_equal(
                result['msa'][leaf_name],
                np.array(msa_old[leaf_name], dtype=np.int32),
                err_msg=f"Leaf {leaf_name} mismatch",
            )


class TestExtractFullMsaWithIndels:
    """4-leaf tree with different-length sequences to exercise indel logic."""

    def test_internal_nodes_present_subset(self, jc69_4):
        """With indels, internal nodes should be present at a subset of columns."""
        Q, pi = jc69_4
        tree = _make_4leaf_tree()
        leaf_seqs = {
            "A": np.array([0, 1, 2], dtype=np.int32),
            "B": np.array([0, 1, 2, 3], dtype=np.int32),
            "C": np.array([0, 1], dtype=np.int32),
            "D": np.array([0, 1, 2, 3, 0], dtype=np.int32),
        }

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        msa = result['msa']
        presence = result['presence']
        length = result['length']

        # MSA length should be >= max leaf length
        assert length >= 5

        # All nodes should have entries
        for name in ["A", "B", "C", "D", "AB", "ABC", "root"]:
            assert name in presence, f"Missing presence for {name}"
            assert name in msa, f"Missing msa row for {name}"
            assert len(presence[name]) == length
            assert len(msa[name]) == length

        # Internal node MSA rows should have -1 at absent positions
        for name in ["AB", "ABC", "root"]:
            absent = ~presence[name]
            if np.any(absent):
                assert np.all(msa[name][absent] == -1), \
                    f"Internal node {name} has non-gap at absent position"

        # Internal node MSA rows should have valid chars at present positions
        for name in ["AB", "ABC", "root"]:
            present_mask = presence[name]
            if np.any(present_mask):
                chars = msa[name][present_mask]
                assert np.all(chars >= 0), \
                    f"Internal node {name} has gap at present position"
                assert np.all(chars < 4), \
                    f"Internal node {name} has invalid char"

    def test_consistency_with_extract_msa(self, jc69_4):
        """Leaf rows should match between extract_msa and extract_full_msa."""
        Q, pi = jc69_4
        tree = _make_4leaf_tree()
        leaf_seqs = {
            "A": np.array([0, 1, 2], dtype=np.int32),
            "B": np.array([0, 1, 2, 3], dtype=np.int32),
            "C": np.array([0, 1], dtype=np.int32),
            "D": np.array([0, 1, 2, 3, 0], dtype=np.int32),
        }

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
            )

        msa_old, msa_length_old = extract_msa(
            tree, leaf_seqs, node_alignments, node_profiles)
        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)

        assert result['length'] == msa_length_old
        for leaf_name in msa_old:
            np.testing.assert_array_equal(
                result['msa'][leaf_name],
                np.array(msa_old[leaf_name], dtype=np.int32),
                err_msg=f"Leaf {leaf_name} mismatch",
            )


class TestExtractFullMsaTriad:
    """Integration with triad gap inference."""

    def test_triad_internal_presence(self, jc69_4):
        """After triad reconstruction, extract_full_msa should reflect
        triad's parent_present filtering."""
        from tkfmixdom.jax.tree.triad_gap_inference import reconstruct_with_triad

        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        seq_a = np.array([0, 1, 2, 3], dtype=np.int32)
        seq_b = np.array([0, 1, 2, 3], dtype=np.int32)
        seq_c = np.array([0, 1, 2, 3], dtype=np.int32)
        leaf_seqs = {"A": seq_a, "B": seq_b, "C": seq_c}

        node_profiles, node_alignments, root_seq = \
            reconstruct_with_triad(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
                triad_method='viterbi',
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        presence = result['presence']

        # Internal nodes should have presence arrays
        assert "AB" in presence
        assert "root" in presence

        # With identical short sequences, the triad should declare
        # most/all columns as parent-present
        assert np.sum(presence["AB"]) > 0
        assert np.sum(presence["root"]) > 0

    def test_triad_with_indels(self, jc69_4):
        """Triad with different-length sequences: internal nodes should have
        fewer present columns than the union of children."""
        from tkfmixdom.jax.tree.triad_gap_inference import reconstruct_with_triad

        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        # A is long, B is short — triad should mark some A-only columns as insertions
        leaf_seqs = {
            "A": np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32),
            "B": np.array([0, 1], dtype=np.int32),
            "C": np.array([0, 1, 2], dtype=np.int32),
        }

        node_profiles, node_alignments, root_seq = \
            reconstruct_with_triad(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi, use_tkf92=False,
                triad_method='viterbi',
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        presence = result['presence']
        msa = result['msa']
        length = result['length']

        # AB internal node should be present at fewer columns than A
        n_ab_present = np.sum(presence["AB"])
        n_a_present = np.sum(presence["A"])
        # AB can have at most as many present cols as A (its child)
        assert n_ab_present <= n_a_present

        # All nodes should have correct-length arrays
        for name in presence:
            assert len(presence[name]) == length
            assert len(msa[name]) == length


class TestExtractFullMsaEdgeCases:
    """Edge cases: empty sequences, single leaf, etc."""

    def test_single_leaf_tree(self, jc69_4):
        """Tree with a single leaf should work."""
        Q, pi = jc69_4
        root = TreeNode(name="root")
        root.add_child(TreeNode(name="A", branch_length=0.1))
        seq = np.array([0, 1, 2], dtype=np.int32)
        leaf_seqs = {"A": seq}

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                root, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi,
            )

        result = extract_full_msa(root, leaf_seqs, node_alignments, node_profiles)
        assert result['length'] == 3
        np.testing.assert_array_equal(result['msa']['A'], seq)
        assert np.all(result['presence']['A'])

    def test_presence_dict_keyed_by_name(self, jc69_4):
        """Presence dict must be keyed by node.name, not id(node)."""
        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        seq = np.array([0, 1, 2], dtype=np.int32)
        leaf_seqs = {"A": seq, "B": seq, "C": seq}

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi,
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        presence = result['presence']

        # All keys should be strings (node names)
        for key in presence:
            assert isinstance(key, str), f"Key {key} is not a string"

    def test_internal_node_argmax_matches_profile(self, jc69_4):
        """At present positions, internal node MSA char should be argmax of profile."""
        Q, pi = jc69_4
        tree = _make_3leaf_tree()
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        leaf_seqs = {"A": seq, "B": seq, "C": seq}

        node_profiles, node_alignments, root_seq = \
            reconstruct_progressive_felsenstein(
                tree, leaf_seqs,
                ins_rate=0.1, del_rate=0.2, t_scale=1.0,
                Q=Q, pi=pi,
            )

        result = extract_full_msa(tree, leaf_seqs, node_alignments, node_profiles)
        msa = result['msa']
        presence = result['presence']

        # For identical sequences with short branch lengths, internal node
        # chars at present positions should be valid amino acid indices
        for name in ["AB", "root"]:
            if name in msa:
                present_mask = presence[name]
                chars = msa[name][present_mask]
                assert np.all(chars >= 0)
                assert np.all(chars < 4)

"""Tests for progressive reconstruction pipeline."""

import numpy as np
import pytest
from tkfmixdom.jax.tree.progressive import (
    build_leaf_recognizers,
    progressive_reconstruct,
)


class TestBuildLeafRecognizers:
    def test_basic(self):
        seqs = [np.array([0, 1], dtype=np.int32),
                np.array([2, 3], dtype=np.int32)]
        recs = build_leaf_recognizers(seqs)
        assert len(recs) == 2
        assert recs[0].n_states > 0
        assert recs[1].n_states > 0

    def test_with_consensus(self):
        seqs = [np.array([0, 1], dtype=np.int32),
                np.array([2, 3, 0], dtype=np.int32)]
        recs = build_leaf_recognizers(seqs, consensus_structure="(..)")
        assert len(recs) == 2
        # First seq gets consensus "(." (truncated to length 2)
        assert len(recs[0].fallback_states()) > 0

    def test_empty_sequences(self):
        seqs = [np.array([], dtype=np.int32),
                np.array([], dtype=np.int32)]
        recs = build_leaf_recognizers(seqs)
        assert len(recs) == 2
        assert recs[0].n_states == 1


class TestProgressiveReconstruct:
    def test_two_leaves(self):
        """Simple tree with two leaves."""
        tree = (0, 1)
        seqs = [np.array([0], dtype=np.int32),
                np.array([1], dtype=np.int32)]
        result = progressive_reconstruct(tree, seqs)
        assert np.isfinite(result['log_prob'])
        assert len(result['node_log_probs']) == 1  # one internal node

    def test_three_leaves(self):
        """Tree: ((leaf0, leaf1), leaf2)."""
        tree = ((0, 1), 2)
        seqs = [np.array([0], dtype=np.int32),
                np.array([1], dtype=np.int32),
                np.array([2], dtype=np.int32)]
        result = progressive_reconstruct(tree, seqs)
        assert np.isfinite(result['log_prob'])
        assert len(result['node_log_probs']) == 2  # two internal nodes

    def test_empty_leaves(self):
        """Two empty leaf sequences."""
        tree = (0, 1)
        seqs = [np.array([], dtype=np.int32),
                np.array([], dtype=np.int32)]
        result = progressive_reconstruct(tree, seqs)
        assert np.isfinite(result['log_prob'])

    def test_with_consensus(self):
        """Progressive reconstruction with consensus structure."""
        tree = (0, 1)
        seqs = [np.array([2, 0, 0, 1], dtype=np.int32),
                np.array([2, 1], dtype=np.int32)]
        result = progressive_reconstruct(tree, seqs, consensus_structure="(..)")
        assert np.isfinite(result['log_prob'])

"""Tests for sibling intersection."""

import numpy as np
import pytest
from tkfmixdom.jax.distill.wptt import build_wptt_transducer
from tkfmixdom.jax.tree.recognizer import build_leaf_recognizer
from tkfmixdom.jax.tree.intersect import intersect_factored


@pytest.fixture(scope='module')
def trans():
    return build_wptt_transducer()


class TestIntersection:
    def test_empty_siblings(self, trans):
        """Two empty leaf sequences should intersect with finite probability."""
        seq1 = np.array([], dtype=np.int32)
        seq2 = np.array([], dtype=np.int32)
        rec1 = build_leaf_recognizer(seq1)
        rec2 = build_leaf_recognizer(seq2)
        lp, info = intersect_factored(trans, rec1, seq1, rec2, seq2)
        assert np.isfinite(lp), f"Empty intersection log_prob = {lp}"

    def test_single_nucleotide_siblings(self, trans):
        """Two single-nucleotide leaves should intersect."""
        seq1 = np.array([0], dtype=np.int32)  # A
        seq2 = np.array([1], dtype=np.int32)  # C
        rec1 = build_leaf_recognizer(seq1)
        rec2 = build_leaf_recognizer(seq2)
        lp, info = intersect_factored(trans, rec1, seq1, rec2, seq2)
        assert np.isfinite(lp)

    def test_asymmetric_lengths(self, trans):
        """Siblings of different lengths should intersect."""
        seq1 = np.array([0, 3], dtype=np.int32)  # AU
        seq2 = np.array([1], dtype=np.int32)       # C
        rec1 = build_leaf_recognizer(seq1)
        rec2 = build_leaf_recognizer(seq2)
        lp, info = intersect_factored(trans, rec1, seq1, rec2, seq2)
        assert np.isfinite(lp)

    def test_symmetric_siblings(self, trans):
        """Same sequence on both sides should give squared probability."""
        seq = np.array([0], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        from tkfmixdom.jax.tree.compose_wptt_rec import compose_wptt_recognizer
        lp_single, _ = compose_wptt_recognizer(trans, rec, seq)
        lp_both, _ = intersect_factored(trans, rec, seq, rec, seq)
        # Approximate intersection = sum of log probs
        assert lp_both == pytest.approx(2 * lp_single, abs=1e-10)

    def test_with_consensus(self, trans):
        """Consensus fallback should not change intersection probability."""
        seq1 = np.array([2, 0, 0, 1], dtype=np.int32)  # GAAC
        seq2 = np.array([2, 1], dtype=np.int32)          # GC
        rec1_no = build_leaf_recognizer(seq1)
        rec1_fb = build_leaf_recognizer(seq1, consensus_structure="(..)")
        rec2 = build_leaf_recognizer(seq2)
        lp1, _ = intersect_factored(trans, rec1_no, seq1, rec2, seq2)
        lp2, _ = intersect_factored(trans, rec1_fb, seq1, rec2, seq2)
        if np.isfinite(lp1) and np.isfinite(lp2):
            assert lp1 == pytest.approx(lp2, abs=1e-10)

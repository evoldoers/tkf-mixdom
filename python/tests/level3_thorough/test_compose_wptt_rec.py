"""Tests for WPTT × Recognizer factored composition."""

import numpy as np
import pytest
from tkfmixdom.jax.distill.wptt import build_wptt_transducer
from tkfmixdom.jax.tree.recognizer import build_leaf_recognizer
from tkfmixdom.jax.tree.compose_wptt_rec import compose_wptt_recognizer
from tkfmixdom.jax.models.rna_grammar import N_NUC


@pytest.fixture(scope='module')
def trans():
    return build_wptt_transducer()


class TestComposeWPTTRecBasic:
    def test_empty_sequence(self, trans):
        """Empty leaf: WPTT × Recognizer should have finite probability."""
        seq = np.array([], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        lp, log_I = compose_wptt_recognizer(trans, rec, seq)
        assert np.isfinite(lp), f"Empty seq log_prob = {lp}"
        assert lp < 0

    def test_single_nucleotide(self, trans):
        """Single nucleotide: should have finite probability."""
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            rec = build_leaf_recognizer(seq)
            lp, log_I = compose_wptt_recognizer(trans, rec, seq)
            assert np.isfinite(lp), f"Single nuc {nuc} log_prob = {lp}"

    def test_two_nucleotides(self, trans):
        """Two nucleotides: should have finite probability."""
        seq = np.array([0, 3], dtype=np.int32)  # A, U
        rec = build_leaf_recognizer(seq)
        lp, log_I = compose_wptt_recognizer(trans, rec, seq)
        assert np.isfinite(lp), f"Two-nuc log_prob = {lp}"

    def test_three_nucleotides(self, trans):
        """Three nucleotides."""
        seq = np.array([1, 0, 2], dtype=np.int32)  # C, A, G
        rec = build_leaf_recognizer(seq)
        lp, log_I = compose_wptt_recognizer(trans, rec, seq)
        assert np.isfinite(lp), f"Three-nuc log_prob = {lp}"


class TestComposeWPTTRecProperties:
    def test_symmetry(self, trans):
        """With uniform weights, different nucleotides should give same prob."""
        probs = []
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            rec = build_leaf_recognizer(seq)
            lp, _ = compose_wptt_recognizer(trans, rec, seq)
            probs.append(lp)
        if all(np.isfinite(p) for p in probs):
            for p in probs[1:]:
                assert p == pytest.approx(probs[0], abs=1e-10)

    def test_table_entries_nonpositive(self, trans):
        """All log probabilities should be <= 0."""
        seq = np.array([0, 3], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        _, log_I = compose_wptt_recognizer(trans, rec, seq)
        for key, val in log_I.items():
            assert val <= 1e-10, f"Entry {key} has positive log prob {val}"

    def test_with_consensus(self, trans):
        """Consensus fallback path should not affect probability (all paths included)."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G, A, A, C
        rec_no_cons = build_leaf_recognizer(seq)
        rec_cons = build_leaf_recognizer(seq, consensus_structure="(..)")
        lp1, _ = compose_wptt_recognizer(trans, rec_no_cons, seq)
        lp2, _ = compose_wptt_recognizer(trans, rec_cons, seq)
        # Same probability since consensus just marks states, doesn't change weights
        if np.isfinite(lp1) and np.isfinite(lp2):
            assert lp1 == pytest.approx(lp2, abs=1e-10)

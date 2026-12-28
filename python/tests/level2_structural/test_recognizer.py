"""Tests for the leaf recognizer."""

import numpy as np
import pytest
from tkfmixdom.jax.tree.recognizer import (
    build_leaf_recognizer, recognizer_state_count, banded_state_count,
    compute_allowed_spans, parse_dot_bracket, Recognizer,
)
from tkfmixdom.jax.models.rna_grammar import (
    left_terminal, right_terminal, pair_terminal, N_NUC,
)


class TestRecognizerStructure:
    def test_empty_sequence(self):
        """Empty sequence recognizer has 1 state (span [0,0))."""
        rec = build_leaf_recognizer(np.array([], dtype=np.int32))
        assert rec.n_states == 1
        assert len(rec.rules) == 1  # just epsilon

    def test_single_nucleotide(self):
        """Single nucleotide: 3 states (spans [0,0), [0,1), [1,1))."""
        rec = build_leaf_recognizer(np.array([0], dtype=np.int32))
        assert rec.n_states == recognizer_state_count(1)
        assert rec.n_states == 3

    def test_two_nucleotides(self):
        """Two nucleotides: 6 states."""
        rec = build_leaf_recognizer(np.array([0, 3], dtype=np.int32))
        assert rec.n_states == recognizer_state_count(2)
        assert rec.n_states == 6

    def test_state_count_formula(self):
        for L in range(8):
            assert recognizer_state_count(L) == (L + 1) * (L + 2) // 2

    def test_all_states_ready(self):
        """All recognizer states should be ready."""
        rec = build_leaf_recognizer(np.array([0, 1, 2], dtype=np.int32))
        for s in rec.states:
            assert s.is_ready

    def test_has_epsilon_rules(self):
        rec = build_leaf_recognizer(np.array([0, 1], dtype=np.int32))
        eps = [r for r in rec.rules if r.rule_type == 'epsilon']
        assert len(eps) == 3  # spans [0,0), [1,1), [2,2)

    def test_has_match_rules(self):
        rec = build_leaf_recognizer(np.array([0, 1], dtype=np.int32))
        matches = [r for r in rec.rules if r.rule_type == 'match']
        # L-input: 2 spans of size 1, 1 span of size 2 = 3
        # R-input: 2 spans of size 1, 1 span of size 2 = 3
        # LR-input: 1 span of size 2 = 1
        assert len(matches) == 7

    def test_has_bifurcation_rules(self):
        rec = build_leaf_recognizer(np.array([0, 1], dtype=np.int32))
        bifs = [r for r in rec.rules if r.rule_type == 'bifurcation']
        # Only span [0,2) can bifurcate at k=1
        assert len(bifs) == 1

    def test_match_tokens_correct(self):
        """Match tokens should correspond to the leaf sequence."""
        seq = np.array([0, 3], dtype=np.int32)  # A, U
        rec = build_leaf_recognizer(seq)
        matches = [r for r in rec.rules if r.rule_type == 'match']
        tokens = {r.input_token for r in matches}
        assert left_terminal(0) in tokens   # L(A)
        assert left_terminal(3) in tokens   # L(U)
        assert right_terminal(0) in tokens  # R(A)
        assert right_terminal(3) in tokens  # R(U)
        assert pair_terminal(0, 3) in tokens  # LR(A,U)

    def test_start_state_is_full_span(self):
        """Start state should correspond to the full span [0, L)."""
        seq = np.array([0, 1, 2], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        start_state = rec.states[rec.start]
        assert start_state.span == (0, 3)

    def test_span_to_state_mapping(self):
        """span_to_state should map all spans to their state indices."""
        seq = np.array([0, 1], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        assert (0, 0) in rec.span_to_state
        assert (0, 1) in rec.span_to_state
        assert (0, 2) in rec.span_to_state
        assert (1, 1) in rec.span_to_state
        assert (1, 2) in rec.span_to_state
        assert (2, 2) in rec.span_to_state


class TestConsensusFallback:
    def test_no_consensus(self):
        """Without consensus, no states are fallback."""
        rec = build_leaf_recognizer(np.array([0, 1, 2, 3], dtype=np.int32))
        assert len(rec.fallback_states()) == 0
        assert len(rec.fallback_rules()) == 0

    def test_with_consensus_structure(self):
        """With consensus structure, fallback states should be marked."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G, A, A, C
        rec = build_leaf_recognizer(seq, consensus_structure="(..)")
        fb = rec.fallback_states()
        assert len(fb) > 0

    def test_consensus_full_span_is_fallback(self):
        """The full span [0, L) should be on the fallback path."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)
        rec = build_leaf_recognizer(seq, consensus_structure="(..)")
        start_state = rec.states[rec.start]
        assert start_state.is_fallback

    def test_consensus_empty_spans_fallback(self):
        """Empty spans should be fallback (epsilon reachable)."""
        seq = np.array([2, 1], dtype=np.int32)
        rec = build_leaf_recognizer(seq, consensus_structure="()")
        fb_spans = {rec.states[i].span for i in rec.fallback_states()}
        assert (0, 0) in fb_spans
        assert (1, 1) in fb_spans

    def test_fallback_rules_exist(self):
        """Should have fallback rules when consensus is provided."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)
        rec = build_leaf_recognizer(seq, consensus_structure="(..)")
        fb_rules = rec.fallback_rules()
        assert len(fb_rules) > 0

    def test_consensus_pair_inner_span(self):
        """Inner span of a consensus pair should be fallback."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G A A C
        rec = build_leaf_recognizer(seq, consensus_structure="(..)")
        fb_spans = {rec.states[i].span for i in rec.fallback_states()}
        # Consensus pair: pos 0 and 3. Inner span [1, 3)
        assert (1, 3) in fb_spans

    def test_multiple_consensus_structures(self):
        """Multiple consensus structures should all create fallback paths."""
        seq = np.array([2, 0, 0, 1, 0, 1], dtype=np.int32)
        rec = build_leaf_recognizer(seq, consensus_structures=["(..)()", "(....)"])
        fb_spans = {rec.states[i].span for i in rec.fallback_states()}
        # Both structures should mark their spans as fallback
        assert (0, 6) in fb_spans  # full span
        assert (1, 3) in fb_spans  # inner of (.. from first structure


class TestBanding:
    def test_unbanded_has_all_spans(self):
        """Without banding, all O(L^2) spans should be present."""
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        rec = build_leaf_recognizer(seq)
        assert rec.n_states == recognizer_state_count(4)  # 15

    def test_banded_fewer_states(self):
        """Banding should produce fewer states than unbanded."""
        seq = np.array(list(range(4)) * 3, dtype=np.int32)  # length 12
        rec_full = build_leaf_recognizer(seq)
        rec_band = build_leaf_recognizer(seq, band_width=4)
        assert rec_band.n_states < rec_full.n_states

    def test_band_width_1(self):
        """Band width 1: only adjacent spans and empty spans."""
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        rec = build_leaf_recognizer(seq, band_width=1)
        spans = {s.span for s in rec.states}
        # Should have: empty spans [0,0)..[4,4), width-1 spans, and [0,4)
        for i in range(5):
            assert (i, i) in spans  # empty spans always included
        for i in range(4):
            assert (i, i + 1) in spans  # width-1 spans
        assert (0, 4) in spans  # full span always included

    def test_banded_still_has_start(self):
        """Banded recognizer should still have the full span as start."""
        seq = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
        rec = build_leaf_recognizer(seq, band_width=3)
        start_state = rec.states[rec.start]
        assert start_state.span == (0, 8)

    def test_banded_preserves_fallback(self):
        """Banding should preserve all fallback spans."""
        seq = np.array([2, 0, 0, 0, 0, 1], dtype=np.int32)  # G A A A A C
        rec = build_leaf_recognizer(
            seq, consensus_structure="(....)", band_width=2)
        fb_spans = {rec.states[i].span for i in rec.fallback_states()}
        # Full span and inner span should be fallback even with tight banding
        assert (0, 6) in fb_spans
        assert (1, 5) in fb_spans

    def test_guide_pairs_included(self):
        """Guide pair spans should be included even outside band."""
        L = 20
        seq = np.array([0] * L, dtype=np.int32)
        guide = {2: 17, 17: 2, 5: 14, 14: 5}  # two pairs far apart
        rec = build_leaf_recognizer(seq, band_width=3, guide_pairs=guide)
        spans = {s.span for s in rec.states}
        # Guide pair (2, 17) -> span [2, 18) should be included
        assert (2, 18) in spans
        # Guide pair (5, 14) -> span [5, 15) should be included
        assert (5, 15) in spans

    def test_banding_reduces_rules(self):
        """Banding should also reduce the number of rules."""
        seq = np.array(list(range(4)) * 3, dtype=np.int32)  # length 12
        rec_full = build_leaf_recognizer(seq)
        rec_band = build_leaf_recognizer(seq, band_width=4)
        assert len(rec_band.rules) < len(rec_full.rules)

    def test_compute_allowed_spans_no_band(self):
        """Without band_width, all spans should be allowed."""
        allowed = compute_allowed_spans(4)
        assert len(allowed) == recognizer_state_count(4)

    def test_compute_allowed_spans_with_band(self):
        allowed = compute_allowed_spans(10, band_width=3)
        # Should include empty spans (11) + width 1-3 + full span
        assert (0, 0) in allowed
        assert (0, 10) in allowed
        assert (0, 3) in allowed
        # Should not include span wider than 3 (except full span)
        assert (0, 5) not in allowed

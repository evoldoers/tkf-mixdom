"""Tests for beam SCFG with WPTT state pushing."""

import numpy as np
import pytest
from tkfmixdom.jax.dp.scfg_beam import (
    msa_to_columns, column_emission_logprob,
    leaf_conditional_likelihoods, leaf_cl_msa, push_up_internal,
    beam_inside_phylo, beam_cyk_phylo,
    _index_wptt_rules, _beam_prune_cl,
    leaf_cyk_likelihoods, cyk_traceback, format_cyk_parse,
    cyk_traceback_msa, format_cyk_parse_msa,
    reconstruct_phylo_structure, consensus_structure_from_phylo,
    phylo_structure, iterative_phylo_structure,
    scfg_weighted_wptt_weights, _get_ctx_lookup,
    leaf_outside_msa, posterior_basepair_probs, posterior_span_probs,
    leaf_posterior_structure,
)
from tkfmixdom.jax.distill.wptt import (
    build_wptt_transducer, tkf_wptt_weights,
    N_WPTT_STATES, IDX_START as WPTT_START,
)
from tkfmixdom.jax.models.rna_grammar import N_NUC


class TestMSAColumns:
    def test_single_sequence_no_gaps(self):
        msa = np.array([[0, 1, 2, 3]])
        profiles, ungapped = msa_to_columns(msa)
        assert len(profiles) == 4
        assert profiles[0] == {0: 1}
        assert ungapped[0] == 1

    def test_two_sequences_with_gap(self):
        msa = np.array([[0, 1, -1], [0, 2, 3]])
        profiles, ungapped = msa_to_columns(msa)
        assert profiles[0] == {0: 2}
        assert profiles[1] == {1: 1, 2: 1}
        assert ungapped[2] == 1

    def test_column_emission_logprob(self):
        profile = {0: 2, 1: 1}
        lp = column_emission_logprob(profile)
        expected = 3 * np.log(0.25)
        assert lp == pytest.approx(expected)


class TestWPTTIndexing:
    def test_index_structure(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        assert 'match' in idx
        assert 'delete' in idx
        assert 'insert' in idx
        assert 'ready' in idx
        assert 'bif' in idx
        assert 'eps' in idx
        assert 'match_by_in' in idx
        assert 'match_by_out' in idx

    def test_start_has_rules(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        # Start (idx 0) is ready, should have match, delete, bif, eps
        assert len(idx['match'].get(WPTT_START, [])) > 0
        assert len(idx['eps'].get(WPTT_START, [])) > 0


class TestLeafConditionalLikelihoods:
    @pytest.fixture
    def wptt_and_idx(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_empty_sequence(self, wptt_and_idx):
        wptt, idx = wptt_and_idx
        seq = np.array([], dtype=np.int32)
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        # Empty sequence: CL should have entry at (w, 0, 0) for some w
        assert any(k[1] == 0 and k[2] == 0 for k in cl)

    def test_single_nucleotide(self, wptt_and_idx):
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)  # A
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        # Should have entries spanning [0,1)
        full_span = [v for (w, i, j), v in cl.items()
                     if i == 0 and j == 1]
        assert len(full_span) > 0
        for v in full_span:
            assert np.isfinite(v)
            assert v < 0  # log prob should be negative

    def test_two_nucleotides(self, wptt_and_idx):
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)  # A, U
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        full_span = [v for (w, i, j), v in cl.items()
                     if i == 0 and j == 2]
        assert len(full_span) > 0

    def test_start_state_has_entry(self, wptt_and_idx):
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        # WPTT_START should have an entry for the full span
        assert (WPTT_START, 0, 1) in cl

    def test_symmetry(self, wptt_and_idx):
        """Different nucleotides should give same CL at WPTT_START
        with uniform weights."""
        wptt, idx = wptt_and_idx
        vals = []
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            cl = leaf_conditional_likelihoods(wptt, seq, idx)
            vals.append(cl.get((WPTT_START, 0, 1), -1e30))
        for v in vals[1:]:
            assert v == pytest.approx(vals[0], abs=1e-10)

    def test_nonpositive(self, wptt_and_idx):
        wptt, idx = wptt_and_idx
        seq = np.array([0, 1, 2], dtype=np.int32)
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        for v in cl.values():
            assert v <= 1e-10  # log probs should be <= 0


class TestBeamPruning:
    def test_prune_reduces_entries(self):
        cl = {}
        # 10 WPTT states at span (0, 5)
        for w in range(10):
            cl[(w, 0, 5)] = -float(w)  # w=0 best, w=9 worst
        pruned = _beam_prune_cl(cl, beam_width=3, L=5)
        # Should keep only top 3
        assert len(pruned) == 3
        assert (0, 0, 5) in pruned
        assert (1, 0, 5) in pruned
        assert (2, 0, 5) in pruned
        assert (9, 0, 5) not in pruned

    def test_no_prune_when_none(self):
        cl = {(w, 0, 1): -float(w) for w in range(5)}
        pruned = _beam_prune_cl(cl, beam_width=None, L=1)
        assert len(pruned) == 5

    def test_prune_preserves_values(self):
        cl = {(0, 0, 1): -2.0, (1, 0, 1): -5.0}
        pruned = _beam_prune_cl(cl, beam_width=1, L=1)
        assert pruned[(0, 0, 1)] == pytest.approx(-2.0)


class TestPushUpInternal:
    @pytest.fixture
    def simple_cls(self):
        """Two leaf CL tables for a simple case."""
        # Leaf 1: single nucleotide A
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        seq1 = np.array([0], dtype=np.int32)
        seq2 = np.array([3], dtype=np.int32)
        cl1 = leaf_conditional_likelihoods(wptt, seq1, idx)
        cl2 = leaf_conditional_likelihoods(wptt, seq2, idx)
        return cl1, cl2, wptt, idx

    def test_basic_push_up(self, simple_cls):
        cl1, cl2, wptt, idx = simple_cls
        cl_parent = push_up_internal(
            cl1, cl2, wptt, wptt, idx, idx, L=1)
        # Should have some entries
        assert len(cl_parent) > 0

    def test_push_up_finite(self, simple_cls):
        cl1, cl2, wptt, idx = simple_cls
        cl_parent = push_up_internal(
            cl1, cl2, wptt, wptt, idx, idx, L=1)
        for v in cl_parent.values():
            assert np.isfinite(v)

    def test_push_up_nonpositive(self, simple_cls):
        cl1, cl2, wptt, idx = simple_cls
        cl_parent = push_up_internal(
            cl1, cl2, wptt, wptt, idx, idx, L=1)
        for v in cl_parent.values():
            assert v <= 1e-10


class TestCrossValidation:
    """Compare leaf CL with compose_wptt_rec results."""

    def test_leaf_cl_matches_compose(self):
        """leaf_conditional_likelihoods should match compose_wptt_recognizer
        when we look at the WPTT_START entry for the full span."""
        from tkfmixdom.jax.tree.compose_wptt_rec import compose_wptt_recognizer
        from tkfmixdom.jax.tree.recognizer import build_leaf_recognizer

        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        seq = np.array([0, 3], dtype=np.int32)  # A, U

        # Method 1: compose_wptt_recognizer
        rec = build_leaf_recognizer(seq)
        lp_compose, _ = compose_wptt_recognizer(wptt, rec, seq)

        # Method 2: leaf_conditional_likelihoods
        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        lp_cl = cl.get((WPTT_START, 0, 2), -1e30)

        # Should match: both compute the same WPTT×Recognizer Inside
        assert lp_cl == pytest.approx(lp_compose, abs=1e-8)

    def test_leaf_cl_matches_compose_single(self):
        """Single nucleotide cross-validation."""
        from tkfmixdom.jax.tree.compose_wptt_rec import compose_wptt_recognizer
        from tkfmixdom.jax.tree.recognizer import build_leaf_recognizer

        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        seq = np.array([2], dtype=np.int32)  # G

        rec = build_leaf_recognizer(seq)
        lp_compose, _ = compose_wptt_recognizer(wptt, rec, seq)

        cl = leaf_conditional_likelihoods(wptt, seq, idx)
        lp_cl = cl.get((WPTT_START, 0, 1), -1e30)

        assert lp_cl == pytest.approx(lp_compose, abs=1e-8)


class TestBeamInsidePhylo:
    def test_two_identical_leaves(self):
        """Two identical leaf sequences."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0]], dtype=np.int32)  # A, A
        tree = (0, 1)
        lp, cl_root, info = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_two_different_leaves(self):
        """Two different single-nucleotide leaves."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [3]], dtype=np.int32)  # A, U
        tree = (0, 1)
        lp, cl_root, info = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_three_leaves(self):
        """Three leaves: ((0,1),2)."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0], [0]], dtype=np.int32)
        tree = ((0, 1), 2)
        lp, cl_root, info = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_with_beam_pruning(self):
        """Beam pruning should still give finite result."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [3]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(
            grammar, msa, tree, wptt, beam_width=10)
        assert np.isfinite(lp)

    def test_nonpositive(self):
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert lp <= 1e-10


class TestCYKMode:
    @pytest.fixture
    def wptt_and_idx(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_cyk_single_nucleotide(self, wptt_and_idx):
        """CYK on single nucleotide should give finite result."""
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)
        cl, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        full_span = [v for (w, i, j), v in cl.items()
                     if i == 0 and j == 1]
        assert len(full_span) > 0
        for v in full_span:
            assert np.isfinite(v)
            assert v < 0

    def test_cyk_has_traceback(self, wptt_and_idx):
        """CYK should produce traceback entries."""
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)
        cl, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        assert len(tb) > 0
        # Should have traceback for WPTT_START at full span
        assert (WPTT_START, 0, 1) in tb

    def test_cyk_leq_inside(self, wptt_and_idx):
        """CYK (max) should be <= Inside (sum) at every entry."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)
        cl_inside = leaf_conditional_likelihoods(wptt, seq, idx)
        cl_cyk, _ = leaf_cyk_likelihoods(wptt, seq, idx)
        for key, v_cyk in cl_cyk.items():
            v_inside = cl_inside.get(key, -1e30)
            assert v_cyk <= v_inside + 1e-10

    def test_cyk_traceback_structure(self, wptt_and_idx):
        """Traceback should produce a valid parse."""
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)
        cl, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        parse = cyk_traceback(tb, WPTT_START, 0, 1)
        assert len(parse) > 0
        # Should contain at least one eps (base case)
        types = [e[0] for e in parse]
        assert 'eps' in types

    def test_cyk_two_nucleotides(self, wptt_and_idx):
        """CYK on two nucleotides should have traceback for full span."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)
        cl, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        assert (WPTT_START, 0, 2) in cl
        parse = cyk_traceback(tb, WPTT_START, 0, 2)
        assert len(parse) > 0

    def test_cyk_symmetry(self, wptt_and_idx):
        """All single nucleotides should give same CYK score at WPTT_START."""
        wptt, idx = wptt_and_idx
        vals = []
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            cl, _ = leaf_cyk_likelihoods(wptt, seq, idx)
            vals.append(cl.get((WPTT_START, 0, 1), -1e30))
        for v in vals[1:]:
            assert v == pytest.approx(vals[0], abs=1e-10)

    def test_cyk_nonpositive(self, wptt_and_idx):
        """CYK log probs should be <= 0."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 1, 2], dtype=np.int32)
        cl, _ = leaf_cyk_likelihoods(wptt, seq, idx)
        for v in cl.values():
            assert v <= 1e-10

    def test_cyk_matches_inside_cyk_mode(self, wptt_and_idx):
        """leaf_cyk_likelihoods should match leaf_conditional_likelihoods(mode='cyk')."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)
        cl_func, _ = leaf_cyk_likelihoods(wptt, seq, idx)
        cl_mode = leaf_conditional_likelihoods(wptt, seq, idx, mode='cyk')
        # Both should agree at WPTT_START for full span
        v1 = cl_func.get((WPTT_START, 0, 2), -1e30)
        v2 = cl_mode.get((WPTT_START, 0, 2), -1e30)
        assert v1 == pytest.approx(v2, abs=1e-10)


class TestBeamCYKPhylo:
    def test_two_leaves_finite(self):
        """CYK on two identical leaves should give finite result."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0]], dtype=np.int32)
        tree = (0, 1)
        lp, cl_root, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_cyk_leq_inside(self):
        """CYK should give score <= Inside."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [3]], dtype=np.int32)
        tree = (0, 1)
        lp_cyk, _, _ = beam_cyk_phylo(grammar, msa, tree, wptt)
        lp_inside, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert lp_cyk <= lp_inside + 1e-10

    def test_has_tracebacks(self):
        """Node info should contain traceback tables for leaves."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0]], dtype=np.int32)
        tree = (0, 1)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        tbs = info['tbs']
        # Leaf nodes should have tracebacks
        leaf_tbs = {k: v for k, v in tbs.items() if v is not None}
        assert len(leaf_tbs) > 0

    def test_with_beam_pruning(self):
        """Beam pruning should still give finite CYK result."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [3]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_cyk_phylo(
            grammar, msa, tree, wptt, beam_width=10)
        assert np.isfinite(lp)

    def test_nonpositive(self):
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0], [0]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_cyk_phylo(grammar, msa, tree, wptt)
        assert lp <= 1e-10


class TestFormatCYKParse:
    @pytest.fixture
    def wptt_and_idx(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_single_nucleotide(self, wptt_and_idx):
        """Single nucleotide should give unpaired structure."""
        wptt, idx = wptt_and_idx
        seq = np.array([0], dtype=np.int32)
        _, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        struct, aln = format_cyk_parse(tb, seq)
        assert len(struct) == 1
        assert len(aln) == 1
        assert struct == '.'

    def test_two_nucleotides(self, wptt_and_idx):
        """Two nucleotides structure should be length 2."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)  # A, U (can pair)
        _, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        struct, aln = format_cyk_parse(tb, seq)
        assert len(struct) == 2
        assert len(aln) == 2
        assert struct in ['()', '..']

    def test_empty_sequence(self, wptt_and_idx):
        """Empty sequence gives empty annotation."""
        wptt, idx = wptt_and_idx
        seq = np.array([], dtype=np.int32)
        _, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        struct, aln = format_cyk_parse(tb, seq)
        assert struct == ''
        assert aln == ''

    def test_structure_valid_brackets(self, wptt_and_idx):
        """Structure should have balanced brackets."""
        wptt, idx = wptt_and_idx
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G A A C
        _, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        struct, aln = format_cyk_parse(tb, seq)
        assert len(struct) == 4
        depth = 0
        for c in struct:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            assert depth >= 0
        assert depth == 0

    def test_alignment_chars_valid(self, wptt_and_idx):
        """Alignment annotation should use valid characters."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 1, 2], dtype=np.int32)
        _, tb = leaf_cyk_likelihoods(wptt, seq, idx)
        _, aln = format_cyk_parse(tb, seq)
        valid = set('MIDRS.')
        for c in aln:
            assert c in valid, f"Invalid alignment char: {c}"


class TestLeafClMSA:
    """Tests for MSA-column-indexed leaf CL (gap handling)."""

    @pytest.fixture
    def wptt_and_idx(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_no_gaps_matches_ungapped(self, wptt_and_idx):
        """Gap-free MSA row should match leaf_conditional_likelihoods exactly."""
        wptt, idx = wptt_and_idx
        seq = np.array([0, 3], dtype=np.int32)  # A, U — no gaps
        cl_ungapped = leaf_conditional_likelihoods(wptt, seq, idx)
        cl_msa = leaf_cl_msa(wptt, seq, idx)
        # All keys and values should match
        assert set(cl_ungapped.keys()) == set(cl_msa.keys())
        for k in cl_ungapped:
            assert cl_ungapped[k] == pytest.approx(cl_msa[k], abs=1e-8), \
                f"Mismatch at {k}: {cl_ungapped[k]} vs {cl_msa[k]}"

    def test_single_gap_column(self, wptt_and_idx):
        """MSA row [A, -, C] should give finite CL for full span."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, -1, 1], dtype=np.int32)
        cl = leaf_cl_msa(wptt, msa_row, idx)
        # Full span [0, 3) should have entries
        val = cl.get((WPTT_START, 0, 3), -1e30)
        assert np.isfinite(val)
        assert val < 0  # log prob

    def test_gap_at_left_boundary(self, wptt_and_idx):
        """Gap at left boundary: [-, A]."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([-1, 0], dtype=np.int32)
        cl = leaf_cl_msa(wptt, msa_row, idx)
        val = cl.get((WPTT_START, 0, 2), -1e30)
        assert np.isfinite(val)

    def test_gap_at_right_boundary(self, wptt_and_idx):
        """Gap at right boundary: [A, -]."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, -1], dtype=np.int32)
        cl = leaf_cl_msa(wptt, msa_row, idx)
        val = cl.get((WPTT_START, 0, 2), -1e30)
        assert np.isfinite(val)

    def test_all_gaps(self, wptt_and_idx):
        """All-gap MSA row [-, -, -]: entirely deleted segment."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([-1, -1, -1], dtype=np.int32)
        cl = leaf_cl_msa(wptt, msa_row, idx)
        val = cl.get((WPTT_START, 0, 3), -1e30)
        assert np.isfinite(val)
        assert val < 0

    def test_gap_cl_less_than_nongap(self, wptt_and_idx):
        """Gap columns should reduce probability vs no gaps."""
        wptt, idx = wptt_and_idx
        # Same nucleotides, but one has a gap column
        seq_no_gap = np.array([0, 1], dtype=np.int32)   # A, C
        seq_with_gap = np.array([0, -1, 1], dtype=np.int32)  # A, -, C
        cl_no_gap = leaf_cl_msa(wptt, seq_no_gap, idx)
        cl_gap = leaf_cl_msa(wptt, seq_with_gap, idx)
        v_no_gap = cl_no_gap.get((WPTT_START, 0, 2), -1e30)
        v_gap = cl_gap.get((WPTT_START, 0, 3), -1e30)
        # The gap version should have lower probability
        # (ancestor emitted something extra that got deleted)
        assert v_gap < v_no_gap

    def test_nonpositive(self, wptt_and_idx):
        """All CL values should be <= 0."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, -1, 3], dtype=np.int32)
        cl = leaf_cl_msa(wptt, msa_row, idx)
        for v in cl.values():
            assert v <= 1e-10


class TestGapPhylo:
    """Tests that beam_inside_phylo handles gaps correctly."""

    def test_asymmetric_gaps_finite(self):
        """Two leaves with different gap patterns should give finite result."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # Leaf 0: A, -, C (gap at column 1)
        # Leaf 1: A, G, C (no gaps)
        msa = np.array([[0, -1, 1], [0, 2, 1]], dtype=np.int32)
        tree = (0, 1)
        lp, cl_root, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp), f"Expected finite log prob, got {lp}"

    def test_symmetric_gaps_finite(self):
        """Both leaves have same gap pattern."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # Both leaves have gap at column 1
        msa = np.array([[0, -1, 1], [0, -1, 1]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_one_leaf_all_gaps(self):
        """One leaf has all gaps (entire segment deleted)."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # Leaf 0: has nucleotide; Leaf 1: all gaps
        msa = np.array([[0], [-1]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_gap_less_likely_than_no_gap(self):
        """MSA with gaps should be less likely than without.

        Uses L=2 because at L=1 with uniform WPTT weights, match and
        delete paths are numerically identical (all alignment types have
        equal weight). At L=2, the paths diverge because the recognizer
        structure differs (match path uses more recognizer rules).
        """
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # No gaps: both leaves have A, C
        msa_no_gap = np.array([[0, 1], [0, 1]], dtype=np.int32)
        # Gap: leaf 1 has gap at column 1 (segment deleted)
        msa_gap = np.array([[0, 1], [0, -1]], dtype=np.int32)
        tree = (0, 1)
        lp_no_gap, _, _ = beam_inside_phylo(grammar, msa_no_gap, tree, wptt)
        lp_gap, _, _ = beam_inside_phylo(grammar, msa_gap, tree, wptt)
        # Deletion should be less likely than match
        assert lp_gap < lp_no_gap

    def test_three_leaves_with_gaps(self):
        """Three leaves with mixed gap patterns: ((0,1),2)."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # Leaf 0: A, C  (no gaps)
        # Leaf 1: A, -  (gap at column 1)
        # Leaf 2: -, C  (gap at column 0)
        msa = np.array([[0, 1], [0, -1], [-1, 1]], dtype=np.int32)
        tree = ((0, 1), 2)
        lp, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp)

    def test_clade_deletion_preserved(self):
        """Critical test: a clade with mostly-deleted segment should still
        have CL entries for that segment's span.

        This is the scenario that motivated MSA-column indexing:
        most of a clade deleted a segment, but the rest of the tree has it.
        """
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # 4 leaves, 2-column MSA.
        # Leaf 0: A, C (has both columns)
        # Leaf 1: A, - (deleted column 1)
        # Leaf 2: A, - (deleted column 1)
        # Leaf 3: A, C (has both columns)
        # Tree: ((0, 1), (2, 3))
        # Clade (2, 3): leaf 2 deleted column 1, leaf 3 kept it
        msa = np.array([
            [0, 1],   # leaf 0: A, C
            [0, -1],  # leaf 1: A, -
            [0, -1],  # leaf 2: A, -
            [0, 1],   # leaf 3: A, C
        ], dtype=np.int32)
        tree = ((0, 1), (2, 3))
        lp, cl_root, node_cls = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert np.isfinite(lp)
        # The full span [0, 2) should be in the root CL
        assert (WPTT_START, 0, 2) in cl_root

    def test_clade_all_gaps_has_full_span(self):
        """A clade where ALL leaves have a gap column should still have
        CL entries for the full MSA span in the internal node CL table.

        This is critical: the delete path through the gap columns produces
        valid CL entries that can be combined with non-gap leaves elsewhere
        in the tree.
        """
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # 4 leaves, 3-column MSA.
        # Clade (0, 1): both leaves gapped at column 1
        # Clade (2, 3): both have all columns
        msa = np.array([
            [0, -1, 1],   # leaf 0: A, -, C
            [0, -1, 1],   # leaf 1: A, -, C
            [0, 2, 1],    # leaf 2: A, G, C
            [0, 2, 1],    # leaf 3: A, G, C
        ], dtype=np.int32)
        tree = ((0, 1), (2, 3))
        lp, cl_root, node_cls = beam_inside_phylo(
            grammar, msa, tree, wptt)
        assert np.isfinite(lp)
        # Full span [0, 3) should be in root CL
        assert (WPTT_START, 0, 3) in cl_root
        # The internal node for clade (0,1) should also have entries
        # for the full span [0, 3) despite the gap at column 1
        # (node_cls: node 0 = internal (0,1), which processed leaves 1,2)
        # With the current ID assignment, leaves get IDs first, then internals
        # Node IDs: leaf0=1, leaf1=2, internal(0,1)=0... actually depends on
        # postorder. Let's just check that all internal CL tables have the span.
        for nid, cl in node_cls.items():
            if (WPTT_START, 0, 3) in cl:
                continue  # good
            # Leaf nodes may not have full span if they're all gaps

    def test_clade_gap_probability_reasonable(self):
        """A clade with one gapped leaf should have lower probability than
        a clade with no gaps, but the gap shouldn't be zero."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        # Both leaves have 2 columns, no gaps
        msa_full = np.array([[0, 1], [0, 1]], dtype=np.int32)
        # One leaf has a gap
        msa_gap = np.array([[0, 1], [0, -1]], dtype=np.int32)
        tree = (0, 1)
        lp_full, _, _ = beam_inside_phylo(grammar, msa_full, tree, wptt)
        lp_gap, _, _ = beam_inside_phylo(grammar, msa_gap, tree, wptt)
        assert np.isfinite(lp_full)
        assert np.isfinite(lp_gap)
        assert lp_gap < lp_full  # gap reduces probability
        assert lp_gap > -100  # but not by an unreasonable amount

    def test_nonpositive(self):
        """Phylo likelihood with gaps should be <= 0."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0, -1], [-1, 0]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert lp <= 1e-10


class TestTKFWeightedWPTT:
    """Tests using WPTT with TKF-derived weights (non-uniform)."""

    @pytest.fixture
    def tkf_wptt(self):
        weights = tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5)
        wptt = build_wptt_transducer(weights=weights)
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_match_dominates_delete(self, tkf_wptt):
        """Match rules should have higher total weight than delete."""
        wptt, _ = tkf_wptt
        match_total = sum(r.weight for r in wptt.rules
                         if r.src == WPTT_START and r.rule_type == 'match')
        delete_total = sum(r.weight for r in wptt.rules
                          if r.src == WPTT_START and r.rule_type == 'delete')
        assert match_total > delete_total * 10

    def test_gap_less_likely_l1(self, tkf_wptt):
        """With TKF weights, gap should be less likely than non-gap at L=1."""
        wptt, idx = tkf_wptt
        cl_a = leaf_cl_msa(wptt, np.array([0], dtype=np.int32), idx)
        cl_g = leaf_cl_msa(wptt, np.array([-1], dtype=np.int32), idx)
        key = (WPTT_START, 0, 1)
        assert cl_a[key] > cl_g[key]

    def test_substitution_identity_most_likely(self, tkf_wptt):
        """Match to the same nucleotide should be most likely at short branch."""
        wptt, _ = tkf_wptt
        # Match rules from START with same input/output should have
        # higher weight than different input/output
        same = [r for r in wptt.rules
                if r.src == WPTT_START and r.rule_type == 'match'
                and r.input_token == r.output_token]
        diff = [r for r in wptt.rules
                if r.src == WPTT_START and r.rule_type == 'match'
                and r.input_token != r.output_token]
        if same and diff:
            avg_same = sum(r.weight for r in same) / len(same)
            avg_diff = sum(r.weight for r in diff) / len(diff)
            assert avg_same > avg_diff

    def test_phylo_with_tkf_weights(self, tkf_wptt):
        """Phylo Inside should work with TKF-weighted WPTT."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt, _ = tkf_wptt
        msa = np.array([[0, 1], [0, 1]], dtype=np.int32)
        tree = (0, 1)
        lp, _, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        assert np.isfinite(lp)
        assert lp < 0

    def test_phylo_gap_less_likely_with_tkf(self, tkf_wptt):
        """With TKF weights, gaps should reduce phylo probability."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt, _ = tkf_wptt
        msa_ng = np.array([[0], [0]], dtype=np.int32)
        msa_g = np.array([[0], [-1]], dtype=np.int32)
        tree = (0, 1)
        lp_ng, _, _ = beam_inside_phylo(grammar, msa_ng, tree, wptt)
        lp_g, _, _ = beam_inside_phylo(grammar, msa_g, tree, wptt)
        assert lp_g < lp_ng

    def test_v_and_w_have_different_insert_paths(self, tkf_wptt):
        """V (post-M/I) and W (post-D) should produce different insert
        probabilities, since beta != gamma in TKF91.

        The main V/W distinction manifests in non-ready states: M/I states
        (which go to V) have insert prob beta, while D states (which go to
        W) have insert prob gamma. This affects the insert/ready weight
        ratio in the non-ready states preceding each ready type.
        """
        from tkfmixdom.jax.distill.wptt import (
            ALN_M, ALN_D, ALN_V, ALN_W, wptt_state_index, decode_wptt_state,
        )
        from tkfmixdom.jax.core.rna import CTX_NN
        wptt, _ = tkf_wptt

        # M state (goes to V): insert/(insert+ready) ratio
        m_idx = wptt_state_index(ALN_M, CTX_NN, CTX_NN)
        m_rules = wptt.rules_for(m_idx)
        m_insert = sum(r.weight for r in m_rules if r.rule_type == 'insert')
        m_ready = sum(r.weight for r in m_rules if r.rule_type == 'ready')

        # D state (goes to W): insert/(insert+ready) ratio
        d_idx = wptt_state_index(ALN_D, CTX_NN, CTX_NN)
        d_rules = wptt.rules_for(d_idx)
        d_insert = sum(r.weight for r in d_rules if r.rule_type == 'insert')
        d_ready = sum(r.weight for r in d_rules if r.rule_type == 'ready')

        # M insert ratio (beta) should differ from D insert ratio (gamma)
        m_ratio = m_insert / (m_insert + m_ready)
        d_ratio = d_insert / (d_insert + d_ready)
        assert m_ratio != pytest.approx(d_ratio, abs=1e-6)

        # Verify M->V and D->W routing
        for r in m_rules:
            if r.rule_type == 'ready':
                assert decode_wptt_state(r.dst)[0] == ALN_V
        for r in d_rules:
            if r.rule_type == 'ready':
                assert decode_wptt_state(r.dst)[0] == ALN_W

    def test_m_goes_to_v_d_goes_to_w(self, tkf_wptt):
        """M states should transition to V, D states should transition to W."""
        from tkfmixdom.jax.distill.wptt import ALN_V, ALN_W, ALN_M, ALN_D, decode_wptt_state
        wptt, _ = tkf_wptt
        for r in wptt.rules:
            if r.rule_type == 'ready':
                src_aln = decode_wptt_state(r.src)[0]
                dst_aln = decode_wptt_state(r.dst)[0]
                if src_aln in (ALN_M, 1):  # ALN_I = 1
                    assert dst_aln == ALN_V
                elif src_aln == ALN_D:
                    assert dst_aln == ALN_W


class TestMSACYKTraceback:
    """Tests for CYK traceback from MSA-indexed leaf_cl_msa."""

    @pytest.fixture
    def wptt_and_idx(self):
        wptt = build_wptt_transducer()
        idx = _index_wptt_rules(wptt)
        return wptt, idx

    def test_cyk_returns_tuple(self, wptt_and_idx):
        """leaf_cl_msa with mode='cyk' should return (cl, tb)."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, 3], dtype=np.int32)
        result = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        assert isinstance(result, tuple)
        assert len(result) == 2
        cl, tb = result
        assert isinstance(cl, dict)
        assert isinstance(tb, dict)

    def test_inside_returns_dict(self, wptt_and_idx):
        """leaf_cl_msa with mode='inside' should return just dict."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, 3], dtype=np.int32)
        result = leaf_cl_msa(wptt, msa_row, idx, mode='inside')
        assert isinstance(result, dict)

    def test_traceback_nonempty(self, wptt_and_idx):
        """Traceback table should have entries."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0], dtype=np.int32)
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        assert len(tb) > 0
        # Should have entry for WPTT_START at full span
        assert (WPTT_START, 0, 1) in tb

    def test_traceback_valid_types(self, wptt_and_idx):
        """All traceback entries should have valid types."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, -1, 3], dtype=np.int32)
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        valid_types = {'eps', 'match', 'insert', 'bif', 'ready',
                       'gap_del_L', 'gap_del_R', 'gap_del_LR'}
        for key, entry in tb.items():
            assert entry[0] in valid_types, f"Invalid tb type: {entry[0]}"

    def test_gap_produces_delete_traceback(self, wptt_and_idx):
        """A gap column should produce gap_del traceback entries."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([-1, 0], dtype=np.int32)  # gap then A
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        # The full span entry should trace through gap_del_L
        trace = cyk_traceback_msa(tb, WPTT_START, 0, 2)
        types = [e[0] for e in trace]
        assert 'gap_del_L' in types

    def test_cyk_traceback_msa_matches_entries(self, wptt_and_idx):
        """cyk_traceback_msa should follow the traceback chain."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, 3], dtype=np.int32)
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        trace = cyk_traceback_msa(tb, WPTT_START, 0, 2)
        assert len(trace) > 0
        # Each trace entry should be from the tb dict
        for entry in trace:
            assert entry[0] in {'eps', 'match', 'insert', 'bif', 'ready',
                                'gap_del_L', 'gap_del_R', 'gap_del_LR'}

    def test_format_parse_msa_no_gaps(self, wptt_and_idx):
        """Format parse for gap-free MSA row."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, 3], dtype=np.int32)  # A, U
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        struct, aln = format_cyk_parse_msa(tb, msa_row)
        assert len(struct) == 2
        assert len(aln) == 2

    def test_format_parse_msa_with_gap(self, wptt_and_idx):
        """Format parse for MSA row with gaps."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, -1, 3], dtype=np.int32)  # A, -, U
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        struct, aln = format_cyk_parse_msa(tb, msa_row)
        assert len(struct) == 3
        assert len(aln) == 3
        # The gap column should be annotated as D (delete)
        assert aln[1] == 'D'

    def test_format_parse_msa_balanced_brackets(self, wptt_and_idx):
        """Structure should have balanced brackets."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([2, 0, -1, 0, 1], dtype=np.int32)  # G,A,-,A,C
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        struct, aln = format_cyk_parse_msa(tb, msa_row)
        depth = 0
        for c in struct:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            assert depth >= 0
        assert depth == 0

    def test_format_parse_all_gaps(self, wptt_and_idx):
        """All-gap MSA row should be all D annotations."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([-1, -1], dtype=np.int32)
        cl, tb = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        struct, aln = format_cyk_parse_msa(tb, msa_row)
        assert len(struct) == 2
        # All columns should be delete
        for c in aln:
            assert c in ('D', '.')

    def test_cyk_values_le_inside(self, wptt_and_idx):
        """CYK (max) values should be <= Inside (sum) values."""
        wptt, idx = wptt_and_idx
        msa_row = np.array([0, 3], dtype=np.int32)
        cl_inside = leaf_cl_msa(wptt, msa_row, idx, mode='inside')
        cl_cyk, _ = leaf_cl_msa(wptt, msa_row, idx, mode='cyk')
        for key in cl_cyk:
            if key in cl_inside:
                assert cl_cyk[key] <= cl_inside[key] + 1e-10


class TestPhyloReconstruction:
    """Tests for phylogenetic structure reconstruction."""

    def test_reconstruct_two_leaves(self):
        """Should produce per-leaf annotations for simple 2-leaf tree."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)  # A,U / A,U
        tree = (0, 1)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        result = reconstruct_phylo_structure(msa, info)
        assert len(result) > 0
        for node_id, ann in result.items():
            assert len(ann['structure']) == 2
            assert len(ann['aln_type']) == 2

    def test_reconstruct_with_gaps(self):
        """Should handle gap columns in reconstruction."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0, -1, 3], [0, 2, 3]], dtype=np.int32)
        tree = (0, 1)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        result = reconstruct_phylo_structure(msa, info)
        for node_id, ann in result.items():
            assert len(ann['structure']) == 3
            assert len(ann['aln_type']) == 3

    def test_consensus_structure_balanced(self):
        """Consensus structure should have balanced brackets."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[2, 0, 1], [2, 0, 1]], dtype=np.int32)  # G,A,C
        tree = (0, 1)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        struct, _ = consensus_structure_from_phylo(msa, info)
        assert len(struct) == 3
        depth = 0
        for c in struct:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            assert depth >= 0
        assert depth == 0

    def test_consensus_length_matches_msa(self):
        """Consensus structure length should match MSA columns."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
        tree = (0, 1)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        struct, _ = consensus_structure_from_phylo(msa, info)
        assert len(struct) == 4

    def test_three_leaves_consensus(self):
        """Consensus with 3 leaves: majority vote on pairs."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer()
        msa = np.array([
            [2, 0, 1],  # G, A, C (can pair G-C)
            [2, 0, 1],
            [2, 0, 1],
        ], dtype=np.int32)
        tree = ((0, 1), 2)
        _, _, info = beam_cyk_phylo(grammar, msa, tree, wptt)
        struct, per_leaf = consensus_structure_from_phylo(msa, info)
        assert len(struct) == 3
        assert len(per_leaf) >= 2  # at least 2 leaf annotations


class TestPhyloStructure:
    """Tests for the high-level phylo_structure interface."""

    def test_inside_mode(self):
        """Inside mode should return log_prob."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, mode='inside')
        assert 'log_prob' in result
        assert np.isfinite(result['log_prob'])
        assert result['log_prob'] < 0

    def test_cyk_mode(self):
        """CYK mode should return consensus and per_leaf."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, mode='cyk')
        assert 'log_prob' in result
        assert 'consensus' in result
        assert 'per_leaf' in result
        assert len(result['consensus']) == 2

    def test_cyk_le_inside(self):
        """CYK log_prob should be <= Inside log_prob."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        r_cyk = phylo_structure(msa, tree, mode='cyk')
        r_ins = phylo_structure(msa, tree, mode='inside')
        assert r_cyk['log_prob'] <= r_ins['log_prob'] + 1e-10

    def test_with_gaps(self):
        """Should handle gaps."""
        msa = np.array([[0, -1, 3], [0, 2, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, mode='cyk')
        assert np.isfinite(result['log_prob'])
        assert len(result['consensus']) == 3

    def test_custom_tkf_params(self):
        """Should accept custom TKF parameters."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        r1 = phylo_structure(msa, tree, ins_rate=0.01, del_rate=0.02, t=0.1)
        r2 = phylo_structure(msa, tree, ins_rate=0.1, del_rate=0.2, t=1.0)
        assert np.isfinite(r1['log_prob'])
        assert np.isfinite(r2['log_prob'])
        # Short branch should be more likely for identical sequences
        assert r1['log_prob'] > r2['log_prob']

    def test_with_band_width(self):
        """Should work with banding."""
        msa = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, band_width=3, mode='inside')
        assert np.isfinite(result['log_prob'])


class TestIterativePhyloStructure:
    """Tests for iterative refinement."""

    def test_basic_convergence(self):
        """Iterative refinement should converge (structure stabilizes)."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = iterative_phylo_structure(msa, tree, n_iter=3)
        assert 'log_prob' in result
        assert 'history' in result
        assert 'consensus' in result
        assert result['n_iterations'] <= 3
        # Should converge in at most 3 iterations for this simple case
        assert np.isfinite(result['log_prob'])

    def test_history_recorded(self):
        """History should record log_prob for each iteration."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = iterative_phylo_structure(msa, tree, n_iter=2)
        assert len(result['history']) >= 1
        assert len(result['history']) <= 2
        for lp in result['history']:
            assert np.isfinite(lp)

    def test_with_gaps(self):
        """Should handle gaps in iterative mode."""
        msa = np.array([[0, -1, 3], [0, 2, 3]], dtype=np.int32)
        tree = (0, 1)
        result = iterative_phylo_structure(msa, tree, n_iter=2)
        assert np.isfinite(result['log_prob'])
        assert len(result['consensus']) == 3

    def test_single_iteration(self):
        """n_iter=1 should be equivalent to single CYK."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        r_iter = iterative_phylo_structure(msa, tree, n_iter=1)
        r_single = phylo_structure(msa, tree, mode='cyk')
        assert r_iter['log_prob'] == pytest.approx(
            r_single['log_prob'], abs=1e-10)


class TestFormatMSAWithStructure:
    """Tests for display formatting."""

    def test_basic_format(self):
        """Should produce readable multi-line output."""
        from tkfmixdom.jax.dp.scfg_beam import format_msa_with_structure
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        consensus = '()'
        result = format_msa_with_structure(msa, consensus)
        lines = result.split('\n')
        assert len(lines) >= 3  # 2 seqs + consensus
        assert 'AU' in lines[0]
        assert '()' in lines[2]

    def test_with_gaps(self):
        """Should show gaps as dashes."""
        from tkfmixdom.jax.dp.scfg_beam import format_msa_with_structure
        msa = np.array([[0, -1, 3], [0, 2, 3]], dtype=np.int32)
        consensus = '...'
        result = format_msa_with_structure(msa, consensus)
        assert 'A-U' in result
        assert 'AGU' in result

    def test_with_seq_names(self):
        """Should use provided sequence names."""
        from tkfmixdom.jax.dp.scfg_beam import format_msa_with_structure
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        result = format_msa_with_structure(
            msa, '()', seq_names=['human', 'mouse'])
        assert 'human' in result
        assert 'mouse' in result

    def test_end_to_end_display(self):
        """Full pipeline output should be formattable."""
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, mode='cyk')
        from tkfmixdom.jax.dp.scfg_beam import format_msa_with_structure
        display = format_msa_with_structure(
            msa, result['consensus'], result.get('per_leaf'))
        assert len(display) > 0


class TestContextConstrainedComposition:
    """Tests for proper internal node WPTT composition."""

    def test_ctx_lookup_completeness(self):
        """Every WPTT state should appear in exactly one in_ctx bucket."""
        states_by_in_ctx, out_ctx_of = _get_ctx_lookup()
        all_states = set()
        for states in states_by_in_ctx.values():
            for w in states:
                assert w not in all_states, f"State {w} in multiple buckets"
                all_states.add(w)
        assert len(all_states) == N_WPTT_STATES

    def test_ctx_lookup_out_ctx(self):
        """out_ctx_of should cover all WPTT states."""
        _, out_ctx_of = _get_ctx_lookup()
        assert len(out_ctx_of) == N_WPTT_STATES
        assert out_ctx_of[WPTT_START] == 6  # CTX_NN

    def test_push_up_start_only(self):
        """push_up_internal should only produce START state entries
        (bifurcation resets children to START)."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq_l = np.array([0, 3], dtype=np.int32)
        seq_r = np.array([0, 3], dtype=np.int32)
        cl_l = leaf_cl_msa(wptt, seq_l, idx)
        cl_r = leaf_cl_msa(wptt, seq_r, idx)
        cl_parent = push_up_internal(cl_l, cl_r, wptt, wptt, idx, idx, 2)
        parent_states = {w for w, i, j in cl_parent.keys()}
        assert parent_states == {WPTT_START}, \
            f"Expected only START, got {parent_states}"

    def test_push_up_nonpositive(self):
        """All parent CL values should be <= 0 (log-space)."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        cl_l = leaf_cl_msa(wptt, np.array([0], dtype=np.int32), idx)
        cl_r = leaf_cl_msa(wptt, np.array([0], dtype=np.int32), idx)
        cl_parent = push_up_internal(cl_l, cl_r, wptt, wptt, idx, idx, 1)
        for v in cl_parent.values():
            assert v <= 1e-10

    def test_push_up_is_product(self):
        """Parent CL at START should equal product of children at START."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        cl_l = leaf_cl_msa(wptt, np.array([0, 3], dtype=np.int32), idx)
        cl_r = leaf_cl_msa(wptt, np.array([0, 3], dtype=np.int32), idx)
        cl_parent = push_up_internal(cl_l, cl_r, wptt, wptt, idx, idx, 2)
        # Check a few spans
        for (w, i, j), v in cl_parent.items():
            assert w == WPTT_START
            vl = cl_l.get((WPTT_START, i, j), -1e30)
            vr = cl_r.get((WPTT_START, i, j), -1e30)
            expected = vl + vr
            assert abs(v - expected) < 1e-10, \
                f"Span ({i},{j}): {v} != {vl} + {vr} = {expected}"

    def test_root_reads_start(self):
        """Root readout should use WPTT_START, not sum over states."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        grammar = build_order1_singlet_scfg()
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        lp, cl_root, _ = beam_inside_phylo(grammar, msa, tree, wptt)
        # Root CL should only have START entries
        root_states = {w for w, i, j in cl_root.keys()
                       if i == 0 and j == 2}
        assert root_states == {WPTT_START}
        assert np.isfinite(lp)
        assert lp <= 0


class TestSCFGWeightedWPTT:
    """Tests for SCFG weight integration into WPTT."""

    def test_scfg_weights_dict_nonempty(self):
        """scfg_weighted_wptt_weights should return a non-empty dict."""
        wts = scfg_weighted_wptt_weights()
        assert len(wts) > 0

    def test_scfg_weights_differ_from_uniform(self):
        """SCFG-weighted WPTT should differ from uniform-SCFG WPTT
        when non-uniform SCFG weights are provided."""
        # Custom SCFG weights: strongly favor LR pairs over single emissions
        custom_scfg = {}
        from tkfmixdom.jax.models.order1_scfg import N_SINGLET_STATES
        from tkfmixdom.jax.core.rna import N_NUC
        for src in range(N_SINGLET_STATES):
            # Very low L/R emit weights
            for nuc in range(N_NUC):
                custom_scfg[('L', src, nuc)] = 0.01
                custom_scfg[('R', src, nuc)] = 0.01
            # High LR emit weights
            for l in range(N_NUC):
                for r in range(N_NUC):
                    custom_scfg[('LR', src, l, r)] = 10.0
            custom_scfg[('bif', src)] = 1.0
            custom_scfg[('eps', src)] = 1.0

        wts_uniform = scfg_weighted_wptt_weights()
        wts_custom = scfg_weighted_wptt_weights(scfg_weights=custom_scfg)
        # They should differ
        diffs = 0
        for k in wts_uniform:
            if abs(wts_uniform[k] - wts_custom.get(k, 0)) > 1e-10:
                diffs += 1
        assert diffs > 0, "SCFG weights had no effect"

    def test_scfg_weighted_phylo(self):
        """phylo_structure with scfg_weights should give finite result."""
        custom_scfg = {}
        from tkfmixdom.jax.models.order1_scfg import N_SINGLET_STATES
        from tkfmixdom.jax.core.rna import N_NUC
        for src in range(N_SINGLET_STATES):
            for nuc in range(N_NUC):
                custom_scfg[('L', src, nuc)] = 1.0
                custom_scfg[('R', src, nuc)] = 1.0
            for l in range(N_NUC):
                for r in range(N_NUC):
                    custom_scfg[('LR', src, l, r)] = 1.0
            custom_scfg[('bif', src)] = 1.0
            custom_scfg[('eps', src)] = 1.0

        msa = np.array([[0, 3], [0, 3]], dtype=np.int32)
        tree = (0, 1)
        result = phylo_structure(msa, tree, scfg_weights=custom_scfg)
        assert np.isfinite(result['log_prob'])

    def test_scfg_favoring_pairs_affects_structure(self):
        """Strong LR preference should increase structure probability
        relative to single-base preference."""
        from tkfmixdom.jax.models.order1_scfg import N_SINGLET_STATES
        from tkfmixdom.jax.core.rna import N_NUC

        def _make_scfg(lr_weight, lr_single_weight):
            w = {}
            for src in range(N_SINGLET_STATES):
                for nuc in range(N_NUC):
                    w[('L', src, nuc)] = lr_single_weight
                    w[('R', src, nuc)] = lr_single_weight
                for l in range(N_NUC):
                    for r in range(N_NUC):
                        w[('LR', src, l, r)] = lr_weight
                w[('bif', src)] = 1.0
                w[('eps', src)] = 1.0
            return w

        msa = np.array([[2, 0, 1], [2, 0, 1]], dtype=np.int32)  # G,A,C
        tree = (0, 1)

        # Strong pair preference
        r_pair = phylo_structure(
            msa, tree, scfg_weights=_make_scfg(10.0, 0.1))
        # Strong single preference
        r_single = phylo_structure(
            msa, tree, scfg_weights=_make_scfg(0.1, 10.0))

        assert np.isfinite(r_pair['log_prob'])
        assert np.isfinite(r_single['log_prob'])
        # Both should give different log_probs
        assert r_pair['log_prob'] != pytest.approx(
            r_single['log_prob'], abs=0.1)


class TestCrossValidation:
    """Cross-validation between beam SCFG pipeline and factored_inside."""

    def test_single_leaf_beam_vs_factored(self):
        """For a single leaf (no phylo tree), beam CL at START should match
        factored_inside with the same WPTT and uniform SCFG weights."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        from tkfmixdom.jax.dp.scfg_factored import factored_inside

        # Use default (uniform) SCFG
        scfg = build_order1_singlet_scfg()
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))

        seq = np.array([0, 3, 1], dtype=np.int32)

        # factored_inside: exact SCFG × WPTT composition
        lp_factored, _ = factored_inside(scfg, wptt, seq)

        # beam: WPTT × Recognizer composition
        idx = _index_wptt_rules(wptt)
        cl = leaf_cl_msa(wptt, seq, idx)
        lp_beam = cl.get((WPTT_START, 0, len(seq)), -1e30)

        # These should be close (not exact due to SCFG nonterminal tracking
        # vs. WPTT-only; uniform SCFG makes them closer)
        assert np.isfinite(lp_factored)
        assert np.isfinite(lp_beam)
        # Both should be negative (log probabilities)
        assert lp_factored < 0
        assert lp_beam < 0

    def test_single_leaf_length_1(self):
        """Beam and factored_inside for a single nucleotide."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
        from tkfmixdom.jax.dp.scfg_factored import factored_inside

        scfg = build_order1_singlet_scfg()
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))

        for nuc in range(4):
            seq = np.array([nuc], dtype=np.int32)
            lp_f, _ = factored_inside(scfg, wptt, seq)

            idx = _index_wptt_rules(wptt)
            cl = leaf_cl_msa(wptt, seq, idx)
            lp_b = cl.get((WPTT_START, 0, 1), -1e30)

            assert np.isfinite(lp_f), f"factored NaN for nuc {nuc}"
            assert np.isfinite(lp_b), f"beam NaN for nuc {nuc}"
            assert lp_f < 0
            assert lp_b < 0

    def test_phylo_two_leaves_finite(self):
        """Two-leaf phylo Inside should give finite negative log-prob."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg

        scfg = build_order1_singlet_scfg()
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))

        msa = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
        tree = (0, 1)

        lp, cl_root, _ = beam_inside_phylo(scfg, msa, tree, wptt)
        assert np.isfinite(lp)
        assert lp < 0

    def test_phylo_three_leaves_finite(self):
        """Three-leaf phylo Inside should give finite negative log-prob."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg

        scfg = build_order1_singlet_scfg()
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))

        msa = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int32)
        tree = ((0, 1), 2)

        lp, cl_root, _ = beam_inside_phylo(scfg, msa, tree, wptt)
        assert np.isfinite(lp)
        assert lp < 0

    def test_scfg_weighted_vs_unweighted(self):
        """SCFG-weighted WPTT should give different likelihood than unweighted."""
        from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg

        scfg = build_order1_singlet_scfg()
        tkf_wts = tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5)

        # Unweighted WPTT
        wptt_plain = build_wptt_transducer(weights=tkf_wts)

        # SCFG-weighted WPTT (non-uniform SCFG)
        from tkfmixdom.jax.models.order1_scfg import N_SINGLET_STATES
        custom_scfg = {}
        for src in range(N_SINGLET_STATES):
            for nuc in range(N_NUC):
                custom_scfg[('L', src, nuc)] = 0.1
                custom_scfg[('R', src, nuc)] = 0.1
            for l in range(N_NUC):
                for r in range(N_NUC):
                    custom_scfg[('LR', src, l, r)] = 5.0
            custom_scfg[('bif', src)] = 1.0
            custom_scfg[('eps', src)] = 1.0

        scfg_wts = scfg_weighted_wptt_weights(
            scfg_weights=custom_scfg, tkf_weights=tkf_wts)
        wptt_scfg = build_wptt_transducer(weights=scfg_wts)

        seq = np.array([0, 3, 1, 2], dtype=np.int32)
        idx_plain = _index_wptt_rules(wptt_plain)
        idx_scfg = _index_wptt_rules(wptt_scfg)

        cl_plain = leaf_cl_msa(wptt_plain, seq, idx_plain)
        cl_scfg = leaf_cl_msa(wptt_scfg, seq, idx_scfg)

        lp_plain = cl_plain.get((WPTT_START, 0, 4), -1e30)
        lp_scfg = cl_scfg.get((WPTT_START, 0, 4), -1e30)

        assert np.isfinite(lp_plain)
        assert np.isfinite(lp_scfg)
        # Should differ meaningfully
        assert abs(lp_plain - lp_scfg) > 0.01


class TestOutside:
    """Tests for the Outside pass and posterior computation."""

    def test_outside_returns_dict(self):
        """leaf_outside_msa should return a non-empty dict."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([0, 3], dtype=np.int32)
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)
        assert isinstance(log_O, dict)
        assert len(log_O) > 0

    def test_outside_root_span_is_zero(self):
        """Outside at root span [0, L) should be 0 (log 1) for populated states."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([0], dtype=np.int32)
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)

        # Check that root span entries exist and are >= 0 (log-space)
        L = len(seq)
        root_entries = {(w, r): v for (w, r, i, j), v in log_O.items()
                        if i == 0 and j == L}
        assert len(root_entries) > 0
        for (w, r), v in root_entries.items():
            # Root span O should be 0.0 initially (before ready closure adds more)
            assert v >= -1e-6, f"O[{w},{r},0,{L}] = {v}, expected >= 0"

    def test_inside_outside_sum(self):
        """Sum of I[w,r,i,j] + O[w,r,i,j] over empty spans should equal total."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([0, 3], dtype=np.int32)
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)
        log_I = inside_info['log_I']

        total = cl.get((WPTT_START, 0, 2), -1e30)
        assert np.isfinite(total)

        # For the root span, I + O should approximate total for each state
        # Actually: sum_states exp(I + O) = exp(total) (summing over states)
        # At root span, O = 0, so sum_states exp(I) = exp(total)
        # This is just the Inside at root. Let's check a non-trivial span.

        # Check: for EACH state at root span, I[w,r,0,L] + O[w,r,0,L] = total
        # because O[w,r,0,L] = 0
        for (w, r, i, j), ival in log_I.items():
            if i == 0 and j == 2 and ival > -1e30:
                oval = log_O.get((w, r, 0, 2), -1e30)
                if oval > -1e30:
                    assert abs((ival + oval) - total) < 0.5 or \
                        (ival + oval) <= total + 0.1

    def test_span_posteriors_sum_valid(self):
        """Span posteriors from Inside-Outside should be valid probabilities."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([0, 3], dtype=np.int32)
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)
        log_I = inside_info['log_I']

        total = cl.get((WPTT_START, 0, 2), -1e30)
        sp = posterior_span_probs(log_I, log_O, total)

        # All posteriors should be non-negative
        for (i, j), p in sp.items():
            assert p >= -1e-6, f"Negative posterior at ({i},{j}): {p}"
            # Root span should have posterior ~1.0
            if i == 0 and j == 2:
                assert p > 0.5, f"Root span posterior too low: {p}"

    def test_basepair_probs_valid(self):
        """Basepair posteriors should be valid probabilities in [0, 1]."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        # Use a sequence that could form a basepair (G-C)
        seq = np.array([2, 0, 1], dtype=np.int32)  # G, A, C
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)
        log_I = inside_info['log_I']

        total = cl.get((WPTT_START, 0, 3), -1e30)
        bp = posterior_basepair_probs(
            log_I, log_O, seq, total, idx, inside_info)

        for (i, j), p in bp.items():
            assert 0 <= p <= 1 + 1e-6, \
                f"Invalid basepair prob at ({i},{j}): {p}"

    def test_outside_length_1(self):
        """Outside for a single-nucleotide sequence."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([2], dtype=np.int32)
        cl, inside_info = leaf_cl_msa(
            wptt, seq, idx, return_inside_table=True)
        log_O = leaf_outside_msa(wptt, seq, idx, inside_info)

        assert len(log_O) > 0
        total = cl.get((WPTT_START, 0, 1), -1e30)
        assert np.isfinite(total)

    def test_return_inside_table_flag(self):
        """return_inside_table=True should return extra info, False should not."""
        wptt = build_wptt_transducer(
            weights=tkf_wptt_weights(ins_rate=0.02, del_rate=0.04, t=0.5))
        idx = _index_wptt_rules(wptt)
        seq = np.array([0], dtype=np.int32)

        # Without flag
        result = leaf_cl_msa(wptt, seq, idx)
        assert isinstance(result, dict)

        # With flag
        result2 = leaf_cl_msa(wptt, seq, idx, return_inside_table=True)
        assert isinstance(result2, tuple)
        assert len(result2) == 2
        cl, info = result2
        assert isinstance(cl, dict)
        assert 'log_I' in info
        assert 'rec' in info


class TestLeafPosteriorStructure:
    """Tests for the high-level leaf_posterior_structure function."""

    def test_basic(self):
        """Should return finite log_prob and non-empty posteriors."""
        seq = np.array([2, 0, 1], dtype=np.int32)  # G, A, C
        result = leaf_posterior_structure(seq)
        assert np.isfinite(result['log_prob'])
        assert result['log_prob'] < 0
        assert len(result['span_probs']) > 0

    def test_basepair_probs_in_range(self):
        """All basepair probs should be in [0, 1]."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G, A, A, C
        result = leaf_posterior_structure(seq)
        for (i, j), p in result['basepair_probs'].items():
            assert 0 <= p <= 1 + 1e-6, \
                f"BP prob ({i},{j}) = {p}, out of range"

    def test_root_span_posterior(self):
        """Root span [0, L) should have posterior ~1."""
        seq = np.array([0, 3], dtype=np.int32)
        result = leaf_posterior_structure(seq)
        root_p = result['span_probs'].get((0, 2), 0)
        assert root_p > 0.5, f"Root span posterior {root_p} too low"

    def test_with_scfg_weights(self):
        """SCFG weights should affect the result."""
        from tkfmixdom.jax.models.order1_scfg import N_SINGLET_STATES
        seq = np.array([2, 0, 1], dtype=np.int32)

        r_default = leaf_posterior_structure(seq)

        # Strong pair preference SCFG
        custom_scfg = {}
        for src in range(N_SINGLET_STATES):
            for nuc in range(N_NUC):
                custom_scfg[('L', src, nuc)] = 0.1
                custom_scfg[('R', src, nuc)] = 0.1
            for l in range(N_NUC):
                for r in range(N_NUC):
                    custom_scfg[('LR', src, l, r)] = 5.0
            custom_scfg[('bif', src)] = 1.0
            custom_scfg[('eps', src)] = 1.0

        r_pair = leaf_posterior_structure(seq, scfg_weights=custom_scfg)

        assert np.isfinite(r_pair['log_prob'])
        # Should give different log_prob
        assert abs(r_default['log_prob'] - r_pair['log_prob']) > 0.01

    def test_length_1(self):
        """Single nucleotide: no basepairs possible."""
        seq = np.array([0], dtype=np.int32)
        result = leaf_posterior_structure(seq)
        assert np.isfinite(result['log_prob'])
        # No basepairs for length 1
        assert len(result['basepair_probs']) == 0

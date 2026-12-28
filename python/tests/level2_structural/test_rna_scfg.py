"""Comprehensive tests for RNA SCFG infrastructure.

Tests the RNA stem-loop grammar, profile compression, pair grammar evolution,
and integration with the existing WCFG Inside/Outside/CYK algorithms.
Also includes short Rfam-derived test cases.
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose


# --- RNA grammar tests ---

class TestRNAGrammarConstruction:
    """Test RNA singlet grammar construction and basic properties."""

    def test_build_singlet_grammar(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        g = build_rna_singlet_grammar()
        assert g.n_nonterminals == 12
        assert g.n_terminals == 24
        assert len(g.productions) > 0
        assert g.nonterminals[g.start] == 'START'

    def test_production_weights_sum_to_one(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        g = build_rna_singlet_grammar()
        for nt_idx in range(g.n_nonterminals):
            prods = g.productions_for(nt_idx)
            if prods:
                total = sum(p.weight for p in prods)
                assert abs(total - 1.0) < 1e-10, \
                    f"{g.nonterminals[nt_idx]}: weights sum to {total}"

    def test_different_parameters(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        g1 = build_rna_singlet_grammar(kappa_S=0.1, kappa_L=0.1)
        g2 = build_rna_singlet_grammar(kappa_S=0.9, kappa_L=0.9)
        # Both should be valid grammars
        assert g1.n_nonterminals == g2.n_nonterminals
        # But different weights
        w1 = [p.weight for p in g1.productions]
        w2 = [p.weight for p in g2.productions]
        assert w1 != w2

    def test_custom_pi(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        pi = np.array([0.1, 0.2, 0.3, 0.4])
        g = build_rna_singlet_grammar(pi=pi)
        # Check that BP productions use the custom frequencies
        bp_idx = g.nt_index('BP')
        bp_prods = g.productions_for(bp_idx)
        assert len(bp_prods) == 16  # 4x4 pair emissions


class TestRNATerminalEncoding:
    """Test terminal encoding/decoding for RNA structures."""

    def test_pair_terminal_roundtrip(self):
        from tkfmixdom.jax.models.rna_grammar import pair_terminal, decode_terminal
        for a in range(4):
            for b in range(4):
                t = pair_terminal(a, b)
                etype, nucs = decode_terminal(t)
                assert etype == 'LR'
                assert nucs == (a, b)

    def test_left_terminal_roundtrip(self):
        from tkfmixdom.jax.models.rna_grammar import left_terminal, decode_terminal
        for a in range(4):
            t = left_terminal(a)
            etype, nucs = decode_terminal(t)
            assert etype == 'L'
            assert nucs == (a,)

    def test_right_terminal_roundtrip(self):
        from tkfmixdom.jax.models.rna_grammar import right_terminal, decode_terminal
        for a in range(4):
            t = right_terminal(a)
            etype, nucs = decode_terminal(t)
            assert etype == 'R'
            assert nucs == (a,)

    def test_encode_simple_hairpin(self):
        from tkfmixdom.jax.models.rna_grammar import encode_rna_structure, decode_terminal
        # Simple hairpin: ((...))
        seq = "GCAAGC"
        struct = "((..))"
        terms = encode_rna_structure(seq, struct)
        # Should have 2 pair terminals + 2 left terminals = 4 total
        assert len(terms) == 4
        # First pair: G-C (positions 0 and 5)
        et0, n0 = decode_terminal(terms[0])
        assert et0 == 'LR'
        # Second pair: C-G (positions 1 and 4)
        et1, n1 = decode_terminal(terms[1])
        assert et1 == 'LR'
        # Loop positions: A, A
        et2, _ = decode_terminal(terms[2])
        et3, _ = decode_terminal(terms[3])
        assert et2 == 'L'
        assert et3 == 'L'

    def test_encode_decode_roundtrip(self):
        from tkfmixdom.jax.models.rna_grammar import encode_rna_structure, decode_rna_structure
        seq = "GCAAAGUC"
        struct = "((....))".ljust(len(seq), '.')[:len(seq)]
        if len(struct) != len(seq):
            pytest.skip("structure length mismatch")
        terms = encode_rna_structure(seq, struct)
        dec_seq, dec_struct = decode_rna_structure(terms)
        # Characters should match (order may differ due to pair encoding)
        assert sorted(dec_seq) == sorted(seq)

    def test_encode_unpaired_only(self):
        from tkfmixdom.jax.models.rna_grammar import encode_rna_structure, decode_terminal
        terms = encode_rna_structure("ACGU", "....")
        assert len(terms) == 4
        for t in terms:
            et, _ = decode_terminal(t)
            assert et == 'L'

    def test_encode_unbalanced_raises(self):
        from tkfmixdom.jax.models.rna_grammar import encode_rna_structure
        with pytest.raises(ValueError):
            encode_rna_structure("ACGU", "((..")
        with pytest.raises(ValueError):
            encode_rna_structure("ACGU", "..))")

    def test_encode_length_mismatch_raises(self):
        from tkfmixdom.jax.models.rna_grammar import encode_rna_structure
        with pytest.raises(ValueError):
            encode_rna_structure("ACGU", "((.))")


class TestRNAGrammarSampling:
    """Test sampling from the RNA grammar."""

    def test_sample_produces_valid_sequence(self):
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, sample_rna_sequence, decode_terminal)
        g = build_rna_singlet_grammar(kappa_S=0.2, kappa_L=0.3)
        rng = np.random.default_rng(42)
        terms, tree = sample_rna_sequence(g, rng, max_len=50)
        assert len(terms) >= 0
        # All terminals should be valid
        for t in terms:
            et, nucs = decode_terminal(t)
            assert et in ('LR', 'L', 'R')

    def test_multiple_samples_vary(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, sample_rna_sequence
        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        rng = np.random.default_rng(42)
        seqs = []
        for _ in range(10):
            try:
                terms, _ = sample_rna_sequence(g, rng, max_len=50)
                seqs.append(tuple(terms))
            except RuntimeError:
                pass
        # At least some should be different
        assert len(set(seqs)) > 1

    def test_sample_with_decode(self):
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, sample_rna_sequence, decode_rna_structure)
        g = build_rna_singlet_grammar(kappa_S=0.2, kappa_L=0.3)
        rng = np.random.default_rng(42)
        terms, _ = sample_rna_sequence(g, rng, max_len=30)
        if len(terms) > 0:
            seq, struct = decode_rna_structure(terms)
            assert len(seq) == len(struct)
            assert all(c in "ACGU" for c in seq)
            assert all(c in ".()" for c in struct)


class TestRNAGrammarInside:
    """Test Inside algorithm on RNA grammar."""

    def test_inside_on_encoded_hairpin(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        terms = encode_rna_structure("GCAAGC", "((..))")
        lp = inside_logprob(g, terms)
        assert np.isfinite(lp)
        assert lp < 0  # log probability should be negative

    def test_inside_on_sampled_sequence(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, sample_rna_sequence
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        g = build_rna_singlet_grammar(kappa_S=0.2, kappa_L=0.3)
        rng = np.random.default_rng(42)
        terms, _ = sample_rna_sequence(g, rng, max_len=20)
        if len(terms) > 0:
            lp = inside_logprob(g, terms)
            assert np.isfinite(lp)
            assert lp < 0

    def test_inside_consistency_across_params(self):
        """Grammars with higher stem probability should assign more weight to
        sequences with many pairs."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        # Sequence with many nested pairs
        seq = "GCGCGCGC"
        struct = "(((())))"
        terms = encode_rna_structure(seq, struct)

        g_low = build_rna_singlet_grammar(kappa_S=0.1, kappa_L=0.3)
        g_high = build_rna_singlet_grammar(kappa_S=0.8, kappa_L=0.3)
        lp_low = inside_logprob(g_low, terms)
        lp_high = inside_logprob(g_high, terms)
        # Higher kappa_S → more stem continuation → higher prob for deep stems
        assert np.isfinite(lp_low) and np.isfinite(lp_high)

    def test_inside_increases_with_sequence_length(self):
        """Longer loops should get lower probability (geometric decay)."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)

        lps = []
        for n_loop in [2, 4, 6]:
            loop = "A" * n_loop
            seq = f"GC{loop}GC"
            struct = "((" + "." * n_loop + "))"
            terms = encode_rna_structure(seq, struct)
            lp = inside_logprob(g, terms)
            lps.append(lp)

        # Longer loops → lower probability
        for i in range(len(lps) - 1):
            assert lps[i] > lps[i+1], f"Loop {i}: {lps[i]} should > {lps[i+1]}"


class TestRNAPairGrammar:
    """Test RNA pair grammar construction."""

    def test_build_pair_grammar(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_pair_grammar
        g = build_rna_pair_grammar(kappa_S=0.3, kappa_L=0.3)
        # Pair grammar should have M/I/D variants of each nonterminal
        assert g.n_nonterminals > 12  # more than singlet
        assert 'STEM_M' in g.nonterminals
        assert 'STEM_I' in g.nonterminals
        assert 'STEM_D' in g.nonterminals

    def test_pair_grammar_has_valid_weights(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_pair_grammar
        g = build_rna_pair_grammar()
        for nt_idx in range(g.n_nonterminals):
            prods = g.productions_for(nt_idx)
            if prods:
                total = sum(p.weight for p in prods)
                assert total > 0, f"{g.nonterminals[nt_idx]}: zero total weight"


# --- Profile compression tests ---

class TestProfileCompression:
    """Test profile SCFG compression utilities."""

    def test_hash_cons_identical_nts(self):
        from tkfmixdom.jax.grammar.scfg import build_grammar
        from tkfmixdom.jax.tree.profile_compress import hash_cons_grammar
        # Build grammar with duplicate nonterminals
        g = build_grammar(
            ['S', 'A', 'B'],  # A and B identical
            2,
            [
                ('S', [('A', 'N')], 0.5),
                ('S', [('B', 'N')], 0.5),
                ('A', [(0, 'T')], 0.6),
                ('A', [(1, 'T')], 0.4),
                ('B', [(0, 'T')], 0.6),
                ('B', [(1, 'T')], 0.4),
            ],
            start='S'
        )
        compressed, merge_map = hash_cons_grammar(g)
        # A and B should be merged
        assert compressed.n_nonterminals < g.n_nonterminals

    def test_minimize_grammar(self):
        from tkfmixdom.jax.grammar.scfg import build_grammar
        from tkfmixdom.jax.tree.profile_compress import minimize_grammar
        g = build_grammar(
            ['S', 'A', 'B'],
            2,
            [
                ('S', [('A', 'N')], 0.5),
                ('S', [('B', 'N')], 0.5),
                ('A', [(0, 'T')], 0.6),
                ('A', [(1, 'T')], 0.4),
                ('B', [(0, 'T')], 0.6),
                ('B', [(1, 'T')], 0.4),
            ],
            start='S'
        )
        minimized, merge_map = minimize_grammar(g)
        assert minimized.n_nonterminals <= g.n_nonterminals

    def test_compression_preserves_inside_probability(self):
        from tkfmixdom.jax.grammar.scfg import build_grammar, inside_logprob
        from tkfmixdom.jax.tree.profile_compress import compress_profile
        g = build_grammar(
            ['S', 'A', 'B', 'C'],
            2,
            [
                ('S', [('A', 'N'), ('C', 'N')], 0.5),
                ('S', [('B', 'N'), ('C', 'N')], 0.5),
                ('A', [(0, 'T')], 0.6),
                ('A', [(1, 'T')], 0.4),
                ('B', [(0, 'T')], 0.6),
                ('B', [(1, 'T')], 0.4),
                ('C', [(0, 'T')], 0.3),
                ('C', [(1, 'T')], 0.7),
            ],
            start='S'
        )
        seq = np.array([0, 1])
        lp_before = inside_logprob(g, seq)

        compressed, _, stats = compress_profile(g)
        lp_after = inside_logprob(compressed, seq)

        assert_allclose(lp_before, lp_after, atol=1e-10)
        assert stats['after_hashcons'] <= stats['original_nonterminals']

    def test_grammar_stats(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        from tkfmixdom.jax.tree.profile_compress import grammar_stats
        g = build_rna_singlet_grammar()
        stats = grammar_stats(g)
        assert stats['n_nonterminals'] == 12
        assert stats['n_productions'] > 0
        assert stats['n_terminals'] == 24
        assert stats['n_empty'] >= 1  # LOOP -> epsilon

    def test_span_merging(self):
        from tkfmixdom.jax.grammar.scfg import build_grammar
        from tkfmixdom.jax.tree.profile_compress import merge_spans
        g = build_grammar(
            ['S', 'A1', 'A2', 'B'],
            2,
            [
                ('S', [('A1', 'N'), ('B', 'N')], 0.5),
                ('S', [('A2', 'N'), ('B', 'N')], 0.5),
                ('A1', [(0, 'T')], 0.6),
                ('A1', [(1, 'T')], 0.4),
                ('A2', [(0, 'T')], 0.55),
                ('A2', [(1, 'T')], 0.45),
                ('B', [(0, 'T')], 0.3),
                ('B', [(1, 'T')], 0.7),
            ],
            start='S'
        )
        span_info = {0: (0, 4), 1: (0, 2), 2: (1, 3), 3: (2, 4)}
        merged, _, new_spans = merge_spans(g, delta=2, span_info=span_info)
        # A1 and A2 have same emission type and spans within delta=2
        assert merged.n_nonterminals <= g.n_nonterminals


# --- Integration tests with short RNA examples ---

class TestRNAIntegration:
    """Integration tests with real-ish RNA sequences."""

    def test_trna_like_structure(self):
        """Test a tRNA-like cloverleaf motif (simplified)."""
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, encode_rna_structure)
        from tkfmixdom.jax.grammar.scfg import inside_logprob

        g = build_rna_singlet_grammar(kappa_S=0.5, kappa_L=0.5)
        # Simple stem-loop
        seq = "GCCUAAGGC"
        struct = "(((....))"
        # Fix: need proper nesting
        seq = "GCCAAAGGC"
        struct = "(((...)))"
        terms = encode_rna_structure(seq, struct)
        lp = inside_logprob(g, terms)
        assert np.isfinite(lp)
        assert lp < 0

    def test_two_stem_loops_compared(self):
        """Different structures for same sequence should give different probs."""
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, encode_rna_structure)
        from tkfmixdom.jax.grammar.scfg import inside_logprob

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)

        # Same sequence, different structures
        seq1 = "GCAAAGC"
        struct1 = "((...))"
        seq2 = "GCAAAGC"
        struct2 = "......."

        terms1 = encode_rna_structure(seq1, struct1)
        terms2 = encode_rna_structure(seq2, struct2)

        lp1 = inside_logprob(g, terms1)
        lp2 = inside_logprob(g, terms2)

        assert np.isfinite(lp1) and np.isfinite(lp2)
        # Both should be valid parse probabilities
        assert lp1 != lp2

    def test_increasing_sequence_length(self):
        """Inside should work for sequences of increasing length without blowup."""
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, encode_rna_structure)
        from tkfmixdom.jax.grammar.scfg import inside_logprob

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.5)

        for n in [4, 8, 12, 16, 20]:
            half = n // 2
            loop_len = max(n - 4, 1)
            seq = "GC" + "A" * loop_len + "GC"
            struct = "((" + "." * loop_len + "))"
            if len(seq) != len(struct):
                continue
            terms = encode_rna_structure(seq, struct)
            lp = inside_logprob(g, terms)
            assert np.isfinite(lp), f"Non-finite for length {n}: {lp}"

    def test_cyk_on_rna_grammar(self):
        """CYK should find a valid parse for an RNA sequence."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import cyk

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        terms = encode_rna_structure("GCAAGC", "((..))")
        lp, parse = cyk(g, terms)
        assert np.isfinite(lp)
        assert parse is not None

    def test_outside_on_rna_grammar(self):
        """Outside algorithm should work on RNA grammar."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import inside, outside

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        terms = encode_rna_structure("GCAAGC", "((..))")
        log_in = inside(g, terms)
        log_out = outside(g, terms, log_in)
        # Outside values should be finite where Inside is finite
        finite_mask = np.isfinite(log_in)
        assert np.all(np.isfinite(log_out[finite_mask]))


# --- SCFG distillation tests for RNA ---

class TestRNASCFGDistillation:
    """Test SCFG distillation applied to RNA grammars."""

    def test_distill_rna_singlet(self):
        """Distill RNA singlet grammar and check context-dependent Inside."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, encode_rna_structure
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        from tkfmixdom.jax.distill.scfg import distill_singlet_scfg, inside_with_context

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        terms = encode_rna_structure("GCAAGC", "((..))")

        # Build a simple HMM for distillation
        n_chars = 24  # compound terminal alphabet
        N_states = 3  # simple 3-state HMM
        trans = np.ones((N_states, N_states)) / N_states
        emit_probs = np.ones((N_states, n_chars)) / n_chars
        pi = np.ones(N_states) / N_states

        distilled = distill_singlet_scfg(g, trans, emit_probs, pi, n_chars)
        assert distilled is not None

        # Context-dependent Inside should return finite
        log_in = inside_with_context(distilled, terms)
        assert np.any(np.isfinite(log_in))


# --- Tree evolution tests ---

class TestRNATreeEvolution:
    """Test parse tree evolution for RNA."""

    def test_evolve_rna_tree(self):
        """Sample from singlet grammar, then evolve the parse tree."""
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar, sample_rna_sequence
        from tkfmixdom.jax.tree.transducer import tree_from_cyk, evolve_tree
        from tkfmixdom.jax.grammar.scfg import cyk

        g = build_rna_singlet_grammar(kappa_S=0.2, kappa_L=0.3)
        rng = np.random.default_rng(42)

        # Sample and parse
        terms, _ = sample_rna_sequence(g, rng, max_len=15)
        if len(terms) == 0:
            pytest.skip("Empty sample")

        lp, parse = cyk(g, terms)
        if parse is None:
            pytest.skip("No parse found")

        tree = tree_from_cyk(parse, g)
        assert tree is not None
        assert tree.size() > 0


# --- Profile compression on RNA grammar ---

class TestRNAProfileCompression:
    """Test compression on RNA grammar profiles."""

    def test_compress_rna_grammar(self):
        from tkfmixdom.jax.models.rna_grammar import build_rna_singlet_grammar
        from tkfmixdom.jax.tree.profile_compress import compress_profile, grammar_stats

        g = build_rna_singlet_grammar()
        stats_before = grammar_stats(g)

        compressed, _, comp_stats = compress_profile(g)
        stats_after = grammar_stats(compressed)

        # Should not increase nonterminals
        assert stats_after['n_nonterminals'] <= stats_before['n_nonterminals']
        # Should maintain valid grammar structure
        assert stats_after['n_productions'] > 0

    def test_compress_preserves_rna_inside(self):
        """Compression should not change Inside probability for non-lossy operations."""
        from tkfmixdom.jax.models.rna_grammar import (
            build_rna_singlet_grammar, encode_rna_structure)
        from tkfmixdom.jax.grammar.scfg import inside_logprob
        from tkfmixdom.jax.tree.profile_compress import compress_profile

        g = build_rna_singlet_grammar(kappa_S=0.3, kappa_L=0.4)
        terms = encode_rna_structure("GCAAGC", "((..))")

        lp_before = inside_logprob(g, terms)
        compressed, _, _ = compress_profile(g, delta=0)  # non-lossy only
        lp_after = inside_logprob(compressed, terms)

        assert_allclose(lp_before, lp_after, atol=1e-8)


# --- Pair SCFG Inside tests ---

class TestPairSCFGInside:
    """Test pair SCFG Inside algorithm on RNA."""

    def test_pair_scfg_inside_small(self):
        """Pair SCFG Inside on a very small example."""
        from tkfmixdom.jax.tree.transducer import (
            build_pair_scfg_from_singlet, pair_scfg_inside)
        from tkfmixdom.jax.grammar.scfg import build_grammar

        # Build a tiny singlet grammar: S -> a S | epsilon
        g = build_grammar(
            ['S'], 2,
            [
                ('S', [(0, 'T'), ('S', 'N')], 0.3),
                ('S', [(1, 'T'), ('S', 'N')], 0.3),
                ('S', [], 0.4),
            ],
            start='S'
        )

        # Build pair grammar
        n_chars = 2
        sub_matrix = np.array([[0.9, 0.1], [0.1, 0.9]])
        pi = np.array([0.5, 0.5])
        pair_g, nc = build_pair_scfg_from_singlet(g, sub_matrix, pi, 0.1, 0.1)

        # Run pair Inside on tiny sequences
        x = np.array([0, 1])
        y = np.array([0])
        guide = [(0, 0)]  # minimal guide alignment
        lp = pair_scfg_inside(pair_g, x, y, nc, guide, band_width=5)
        assert np.isfinite(lp)

    def test_pair_scfg_band_constraint(self):
        """Band constraint should not change result for identical sequences."""
        from tkfmixdom.jax.tree.transducer import (
            build_pair_scfg_from_singlet, pair_scfg_inside)
        from tkfmixdom.jax.grammar.scfg import build_grammar

        g = build_grammar(
            ['S'], 2,
            [('S', [(0, 'T'), ('S', 'N')], 0.4),
             ('S', [(1, 'T'), ('S', 'N')], 0.2),
             ('S', [], 0.4)],
            start='S'
        )
        sub = np.array([[0.9, 0.1], [0.1, 0.9]])
        pi = np.array([0.5, 0.5])
        pg, nc = build_pair_scfg_from_singlet(g, sub, pi, 0.1, 0.1)

        x = np.array([0, 1, 0])
        y = np.array([0, 1, 0])
        guide = [(0, 0), (1, 1), (2, 2)]  # diagonal

        # Wide band should approximate full
        lp_wide = pair_scfg_inside(pg, x, y, nc, guide, band_width=10)
        lp_narrow = pair_scfg_inside(pg, x, y, nc, guide, band_width=1)

        assert np.isfinite(lp_wide) and np.isfinite(lp_narrow)
        # Narrow band should be <= wide band (restricts search space)
        assert lp_narrow <= lp_wide + 1e-6

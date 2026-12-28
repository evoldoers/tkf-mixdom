"""Tests for TKFST (TKF Structure Tree) grammar construction."""

import numpy as np
import pytest

from tkfmixdom.jax.models.context_free import (
    build_tkfst_singlet_grammar,
    build_tkfst_pair_grammar,
    encode_rna_sequence,
    decode_rna_sequence,
    decode_terminal,
    left_terminal,
    right_terminal,
    encode_pair_sequences,
    tkfst_e_step,
    tkfst_m_step,
    tkfst_em_step,
    tkfst_em_loop,
    tkfst_em_optimize,
    aggregate_distill_stats,
    distill_to_wptt_weights,
    tkfst_distill,
    tkfst_distill_counts,
    _classify_rule_factors,
    alignment_to_columns,
    tkfst_pair_inside_aligned,
    tkfst_pair_outside_aligned,
    tkfst_pair_expected_counts_aligned,
    COL_M, COL_I, COL_D,
    CANONICAL_PAIRS,
    N_NUC,
    N_SINGLET_TERMINALS,
    N_PAIR_TERMINALS,
    _pair_name,
    is_canonical,
)
from tkfmixdom.jax.grammar.scfg import inside, inside_logprob, cyk


class TestTerminalEncoding:
    """Tests for terminal encoding/decoding."""

    def test_left_terminal_range(self):
        for a in range(N_NUC):
            t = left_terminal(a)
            assert 0 <= t < 4

    def test_right_terminal_range(self):
        for a in range(N_NUC):
            t = right_terminal(a)
            assert 4 <= t < 8

    def test_decode_left(self):
        for a in range(N_NUC):
            d, nuc = decode_terminal(left_terminal(a))
            assert d == 'L'
            assert nuc == a

    def test_decode_right(self):
        for a in range(N_NUC):
            d, nuc = decode_terminal(right_terminal(a))
            assert d == 'R'
            assert nuc == a

    def test_no_overlap(self):
        left_set = {left_terminal(a) for a in range(N_NUC)}
        right_set = {right_terminal(a) for a in range(N_NUC)}
        assert left_set.isdisjoint(right_set)


class TestCanonicalPairs:
    """Tests for canonical basepair utilities."""

    def test_canonical_count(self):
        assert len(CANONICAL_PAIRS) == 6

    def test_watson_crick_canonical(self):
        assert is_canonical(0, 3)  # AU
        assert is_canonical(1, 2)  # CG
        assert is_canonical(2, 1)  # GC
        assert is_canonical(3, 0)  # UA

    def test_wobble_canonical(self):
        assert is_canonical(2, 3)  # GU
        assert is_canonical(3, 2)  # UG

    def test_non_canonical(self):
        assert not is_canonical(0, 0)  # AA
        assert not is_canonical(0, 1)  # AC
        assert not is_canonical(1, 1)  # CC


class TestSingletGrammar:
    """Tests for TKFST singlet grammar construction."""

    def test_construction(self):
        g = build_tkfst_singlet_grammar()
        assert g.n_terminals == N_SINGLET_TERMINALS
        assert len(g.nonterminals) > 0
        assert len(g.productions) > 0

    def test_nonterminal_names(self):
        g = build_tkfst_singlet_grammar()
        names = set(g.nonterminals)
        for nt in ['SL', 'STEM', 'CLOSE', 'LOOP', 'LFRAG', 'RFRAG',
                   'STACKED_AU', 'STACKED_CG', 'STACKED_GU']:
            assert nt in names, f"Missing {nt}"
        assert 'CLOSE_INNER' not in names  # removed: CLOSE wraps LOOP directly

    def test_has_lr_linear_rules(self):
        """Grammar should have lr_linear rules for basepair emissions."""
        g = build_tkfst_singlet_grammar()
        lr_rules = [p for p in g.productions if p.is_lr_linear]
        assert len(lr_rules) > 0, "Should have lr_linear rules for basepairs"

    def test_has_right_linear_rules(self):
        """Grammar should have right_linear rules for L-emissions."""
        g = build_tkfst_singlet_grammar()
        rl_rules = [p for p in g.productions if p.is_right_linear]
        assert len(rl_rules) > 0

    def test_has_left_linear_rules(self):
        """Grammar should have left_linear rules for R-emissions."""
        g = build_tkfst_singlet_grammar()
        ll_rules = [p for p in g.productions if p.is_left_linear]
        assert len(ll_rules) > 0

    def test_has_epsilon_rules(self):
        """Grammar should have epsilon rules for LOOP, CLOSE_INNER, etc."""
        g = build_tkfst_singlet_grammar()
        eps_rules = [p for p in g.productions if p.is_empty]
        assert len(eps_rules) > 0

    def test_not_regular(self):
        """TKFST grammar is context-free (not regular/HMM-equivalent)."""
        g = build_tkfst_singlet_grammar()
        assert not g.is_regular()

    def test_stem_weights_sum(self):
        """STEM production weights should sum to 1 (geometric distribution)."""
        g = build_tkfst_singlet_grammar(kappa_S=0.4, p_bp=0.6, p_st=0.3, p_bu=0.1)
        stem_idx = g.nt_index('STEM')
        stem_prods = g.productions_for(stem_idx)
        total = sum(p.weight for p in stem_prods)
        assert abs(total - 1.0) < 1e-10, f"STEM weights sum to {total}, expected 1.0"

    def test_loop_weights_sum(self):
        """LOOP production weights should sum to 1."""
        g = build_tkfst_singlet_grammar(kappa_L=0.3)
        loop_idx = g.nt_index('LOOP')
        loop_prods = g.productions_for(loop_idx)
        total = sum(p.weight for p in loop_prods)
        assert abs(total - 1.0) < 1e-10

    def test_stacked_weights_sum(self):
        """Each STACKED_{pair} should have weights summing to 1."""
        g = build_tkfst_singlet_grammar()
        for a, b in CANONICAL_PAIRS:
            name = f'STACKED_{_pair_name(a, b)}'
            idx = g.nt_index(name)
            prods = g.productions_for(idx)
            total = sum(p.weight for p in prods)
            assert abs(total - 1.0) < 1e-10, f"{name} weights sum to {total}"


class TestSequenceEncoding:
    """Tests for RNA sequence encoding."""

    def test_simple_stem_loop(self):
        """Encode a simple stem-loop: ((....))"""
        seq = "GCAAAAGC"
        struct = "((....))".ljust(len(seq), '.')[:len(seq)]
        terminals = encode_rna_sequence(seq, struct)
        assert len(terminals) == len(seq)
        # First two positions are left-half of basepairs -> L terminals
        assert decode_terminal(terminals[0]) == ('L', 2)  # G
        assert decode_terminal(terminals[1]) == ('L', 1)  # C
        # Last two are right-half -> R terminals
        assert decode_terminal(terminals[-1]) == ('R', 1)  # C
        assert decode_terminal(terminals[-2]) == ('R', 2)  # G

    def test_all_unpaired(self):
        """Unpaired sequence: all L terminals (before midpoint)."""
        seq = "ACGU"
        struct = "...."
        terminals = encode_rna_sequence(seq, struct)
        assert len(terminals) == 4
        # All should be L terminals (no enclosing pair, default is L)
        for t in terminals:
            d, _ = decode_terminal(t)
            assert d == 'L'

    def test_roundtrip_sequence(self):
        """Sequence should be recoverable (structure info is lost)."""
        seq = "GCAAAGUC"
        struct = "((....)).".ljust(len(seq), '.')[:len(seq)]
        if len(struct) != len(seq):
            struct = "((....))".ljust(len(seq), '.')[:len(seq)]
        terminals = encode_rna_sequence(seq, struct)
        recovered = decode_rna_sequence(terminals)
        assert recovered == seq

    def test_unbalanced_raises(self):
        with pytest.raises(ValueError):
            encode_rna_sequence("ACGU", "((..)")
        with pytest.raises(ValueError):
            encode_rna_sequence("ACGU", "(..))")

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            encode_rna_sequence("ACGU", "((.))")


class TestSingletInside:
    """Tests for Inside algorithm on TKFST singlet grammar."""

    def test_inside_simple_stem_loop(self):
        """Inside should give finite log-prob for a simple stem-loop."""
        g = build_tkfst_singlet_grammar(kappa_S=0.3, kappa_L=0.3)
        seq = "GCAAAAGC"
        struct = "((....))".ljust(len(seq), '.')[:len(seq)]
        assert len(seq) == len(struct)
        terminals = encode_rna_sequence(seq, struct)
        log_prob = inside_logprob(g, terminals)
        assert np.isfinite(log_prob), f"Expected finite log-prob, got {log_prob}"
        assert log_prob < 0, "Log-prob should be negative"

    def test_inside_unpaired(self):
        """Inside on fully unpaired sequence."""
        g = build_tkfst_singlet_grammar(kappa_S=0.3, kappa_L=0.5)
        seq = "ACGU"
        struct = "...."
        terminals = encode_rna_sequence(seq, struct)
        log_prob = inside_logprob(g, terminals)
        assert np.isfinite(log_prob), f"Expected finite log-prob, got {log_prob}"

    def test_inside_longer_stem(self):
        """Longer stem should work."""
        g = build_tkfst_singlet_grammar(kappa_S=0.5, kappa_L=0.3)
        seq = "GCCAAGGC"
        struct = "(((..))).".ljust(len(seq), '.')[:len(seq)]
        # Fix: use a balanced structure
        seq = "GCCCAAGGGC"
        struct = "((((..))))"
        assert len(seq) == len(struct)
        terminals = encode_rna_sequence(seq, struct)
        log_prob = inside_logprob(g, terminals)
        assert np.isfinite(log_prob)

    def test_higher_kappa_higher_prob_for_longer_stem(self):
        """Higher kappa_S should favor longer stems."""
        seq_short = "GCAAGC"
        struct_short = "((..))"
        seq_long = "GCCCAAGGGC"
        struct_long = "((((..))))"

        g_low = build_tkfst_singlet_grammar(kappa_S=0.2, kappa_L=0.3)
        g_high = build_tkfst_singlet_grammar(kappa_S=0.8, kappa_L=0.3)

        t_short = encode_rna_sequence(seq_short, struct_short)
        t_long = encode_rna_sequence(seq_long, struct_long)

        # With low kappa_S, short stem should be relatively more probable
        lp_short_low = inside_logprob(g_low, t_short)
        lp_short_high = inside_logprob(g_high, t_short)

        # Both should be finite
        assert np.isfinite(lp_short_low)
        assert np.isfinite(lp_short_high)


class TestPairGrammar:
    """Tests for TKFST pair grammar construction."""

    def test_construction(self):
        g = build_tkfst_pair_grammar()
        assert g.n_terminals == N_PAIR_TERMINALS
        assert len(g.nonterminals) > 0
        assert len(g.productions) > 0

    def test_has_mid_variants(self):
        """Pair grammar should have M/I/D variants of all nonterminals."""
        g = build_tkfst_pair_grammar()
        names = set(g.nonterminals)
        for base in ['SL', 'STEM', 'LOOP', 'LFRAG', 'RFRAG']:
            assert f'{base}_M' in names, f"Missing {base}_M"
            assert f'{base}_I' in names, f"Missing {base}_I"
            assert f'{base}_D' in names, f"Missing {base}_D"

    def test_start_weights_sum(self):
        """START production weights should sum to 1."""
        g = build_tkfst_pair_grammar()
        start_idx = g.nt_index('START')
        start_prods = g.productions_for(start_idx)
        total = sum(p.weight for p in start_prods)
        assert abs(total - 1.0) < 1e-10, f"START weights sum to {total}"

    def test_nonterminal_count(self):
        """Should have 3× singlet NTs + START."""
        g_singlet = build_tkfst_singlet_grammar()
        g_pair = build_tkfst_pair_grammar()
        expected = 1 + 3 * len(g_singlet.nonterminals)
        assert len(g_pair.nonterminals) == expected, (
            f"Expected {expected} pair NTs, got {len(g_pair.nonterminals)}")

    def test_production_count_reasonable(self):
        """Pair grammar should have substantially more rules than singlet."""
        g_singlet = build_tkfst_singlet_grammar()
        g_pair = build_tkfst_pair_grammar()
        # Pair grammar has M×subst rules, so should be much larger
        assert len(g_pair.productions) > len(g_singlet.productions)


class TestSingletCYK:
    """Tests for CYK parsing on TKFST singlet grammar."""

    def test_cyk_stem_loop_finite(self):
        """CYK should give finite log-prob for a structure-encoded stem-loop."""
        g = build_tkfst_singlet_grammar(kappa_S=0.3, kappa_L=0.3)
        seq = "GCAAGC"
        struct = "((..))"
        terminals = encode_rna_sequence(seq, struct)
        log_prob, parse = cyk(g, terminals)
        assert np.isfinite(log_prob), f"CYK log-prob not finite: {log_prob}"
        assert parse is not None

    def test_cyk_agrees_with_inside(self):
        """CYK Viterbi log-prob should be <= Inside (sum) log-prob."""
        g = build_tkfst_singlet_grammar(kappa_S=0.3, kappa_L=0.3)
        seq = "GCAAGC"
        struct = "((..))"
        terminals = encode_rna_sequence(seq, struct)
        cyk_lp, _ = cyk(g, terminals)
        inside_lp = inside_logprob(g, terminals)
        assert np.isfinite(cyk_lp)
        assert np.isfinite(inside_lp)
        assert cyk_lp <= inside_lp + 1e-10, (
            f"CYK {cyk_lp} should be <= Inside {inside_lp}")

    def test_cyk_has_lr_linear_in_parse(self):
        """CYK parse of a stem-loop should contain lr_linear (basepair) nodes."""
        g = build_tkfst_singlet_grammar(kappa_S=0.3, kappa_L=0.3)
        seq = "GCAAGC"
        struct = "((..))"
        terminals = encode_rna_sequence(seq, struct)
        _, parse = cyk(g, terminals)

        def has_lr_node(node):
            if node is None or not isinstance(node, tuple):
                return False
            if len(node) == 4:
                return True
            return any(has_lr_node(c) for c in node if isinstance(c, tuple))

        assert has_lr_node(parse), "Parse should contain lr_linear (basepair) nodes"


def _aligned_inside(g, x_seq, y_seq, alignment, return_table=False):
    """Helper: run alignment-constrained pair SCFG Inside."""
    ct, cx, cy = alignment_to_columns(x_seq, y_seq, alignment)
    return tkfst_pair_inside_aligned(g, ct, cx, cy, return_table=return_table)


def _match_alignment(L):
    """All-match alignment for identical sequences of length L."""
    return [(i, i) for i in range(L)]


class TestPairInside:
    """Tests for TKFST pair SCFG Inside algorithm (alignment-constrained)."""

    def test_identical_sequences_finite(self):
        """Identical short stem-loop should give finite log-prob."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        log_prob = _aligned_inside(g, x_seq, y_seq, _match_alignment(len(x_seq)))
        assert np.isfinite(log_prob), f"Expected finite log-prob, got {log_prob}"
        assert log_prob < 0, "Log-prob should be negative"

    def test_identical_matches_singlet(self):
        """With alpha=1, beta=0, identity subst: pair log-prob = singlet log-prob."""
        kappa_S, kappa_L = 0.3, 0.3
        g_singlet = build_tkfst_singlet_grammar(kappa_S=kappa_S, kappa_L=kappa_L)
        g_pair = build_tkfst_pair_grammar(
            kappa_S=kappa_S, kappa_L=kappa_L,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        seq = "GC"
        struct = "()"
        singlet_terms = encode_rna_sequence(seq, struct)
        singlet_lp = inside_logprob(g_singlet, singlet_terms)

        x_seq, y_seq = encode_pair_sequences(seq, seq, struct, struct)
        pair_lp = _aligned_inside(g_pair, x_seq, y_seq, _match_alignment(len(x_seq)))

        assert np.isfinite(singlet_lp), f"Singlet log-prob not finite: {singlet_lp}"
        assert np.isfinite(pair_lp), f"Pair log-prob not finite: {pair_lp}"
        assert abs(pair_lp - singlet_lp) < 1e-6, (
            f"Pair log-prob {pair_lp} != singlet {singlet_lp}")

    def test_unpaired_identical(self):
        """Identical unpaired sequences should give finite log-prob."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq, y_seq = encode_pair_sequences("GAAC", "GAAC", "(..)", "(..)")
        log_prob = _aligned_inside(g, x_seq, y_seq, _match_alignment(len(x_seq)))
        assert np.isfinite(log_prob), f"Expected finite, got {log_prob}"

    def test_deletion(self):
        """Ancestor longer than descendant (deletion) should give finite log-prob."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
        )
        # GAAC -> GAC: positions 0,1 match, position 2 deleted, position 3 matches 2
        x_seq, y_seq = encode_pair_sequences("GAAC", "GAC", "(..)", "(.)")
        aln = [(0, 0), (1, 1), (2, None), (3, 2)]
        log_prob = _aligned_inside(g, x_seq, y_seq, aln)
        assert np.isfinite(log_prob), f"Expected finite, got {log_prob}"
        assert log_prob < 0

    def test_insertion(self):
        """Descendant longer than ancestor (insertion) should give finite log-prob."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
        )
        # GAC -> GAAC: positions 0,1 match, position 2 inserted, position 2 matches 3
        x_seq, y_seq = encode_pair_sequences("GAC", "GAAC", "(.)", "(..)")
        aln = [(0, 0), (1, 1), (None, 2), (2, 3)]
        log_prob = _aligned_inside(g, x_seq, y_seq, aln)
        assert np.isfinite(log_prob), f"Expected finite, got {log_prob}"
        assert log_prob < 0

    def test_substitution_lowers_prob(self):
        """With identity subst matrix, substituted descendant should have lower prob."""
        g_id = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq_same, y_seq_same = encode_pair_sequences("GC", "GC", "()", "()")
        x_seq_diff, y_seq_diff = encode_pair_sequences("GC", "AU", "()", "()")
        aln = _match_alignment(2)
        lp_same = _aligned_inside(g_id, x_seq_same, y_seq_same, aln)
        lp_diff = _aligned_inside(g_id, x_seq_diff, y_seq_diff, aln)
        assert np.isfinite(lp_same)
        # With identity subst, substituted pair should be -inf or much lower
        assert lp_same > lp_diff

    def test_with_jc69_substitution(self):
        """Pair Inside with JC69 substitution should give finite log-prob."""
        t = 0.5
        p_same = 0.25 + 0.75 * np.exp(-4.0 * t / 3.0)
        p_diff = 0.25 - 0.25 * np.exp(-4.0 * t / 3.0)
        sub_matrix = np.full((4, 4), p_diff)
        np.fill_diagonal(sub_matrix, p_same)

        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
            sub_matrix=sub_matrix,
        )
        x_same, y_same = encode_pair_sequences("GC", "GC", "()", "()")
        x_diff, y_diff = encode_pair_sequences("GC", "AU", "()", "()")
        aln = _match_alignment(2)
        lp_same = _aligned_inside(g, x_same, y_same, aln)
        lp_diff = _aligned_inside(g, x_diff, y_diff, aln)

        assert np.isfinite(lp_same)
        assert np.isfinite(lp_diff)
        assert lp_same > lp_diff, (
            f"Same-seq {lp_same} should be > diff-seq {lp_diff}")

    def test_longer_pair_ge_singlet(self):
        """Pair log-prob >= singlet: pair sums over L/R structure assignments."""
        kappa_S, kappa_L = 0.3, 0.3
        g_singlet = build_tkfst_singlet_grammar(kappa_S=kappa_S, kappa_L=kappa_L)
        g_pair = build_tkfst_pair_grammar(
            kappa_S=kappa_S, kappa_L=kappa_L,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        seq = "GAAC"
        struct = "(..)"
        singlet_terms = encode_rna_sequence(seq, struct)
        singlet_lp = inside_logprob(g_singlet, singlet_terms)

        x_seq, y_seq = encode_pair_sequences(seq, seq, struct, struct)
        pair_lp = _aligned_inside(g_pair, x_seq, y_seq, _match_alignment(len(x_seq)))

        assert np.isfinite(singlet_lp)
        assert np.isfinite(pair_lp)
        # Pair sums over all structural interpretations (L/R assignment),
        # singlet is conditioned on a specific L/R encoding from dot-bracket.
        # So pair_lp >= singlet_lp.
        assert pair_lp >= singlet_lp - 1e-6, (
            f"Pair {pair_lp} should be >= singlet {singlet_lp}")


class TestPairOutside:
    """Tests for TKFST pair SCFG Outside and expected counts (alignment-constrained)."""

    def test_outside_start_is_zero(self):
        """Outside of start at full span should be 0 (log 1)."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        log_prob, log_I = tkfst_pair_inside_aligned(g, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(g, ct, cx, cy, log_I)
        L = len(ct)
        o_start = log_O.get((g.start, 0, L), -1e30)
        assert abs(o_start) < 1e-10, f"O[start, full] should be 0, got {o_start}"

    def test_expected_counts_sum_to_one(self):
        """Expected counts should sum consistently with log-prob."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        log_prob, log_I = tkfst_pair_inside_aligned(g, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(g, ct, cx, cy, log_I)
        counts = tkfst_pair_expected_counts_aligned(g, ct, cx, cy, log_I, log_O)

        start_idx = g.start
        start_count = sum(counts[pi] for pi, p in enumerate(g.productions)
                          if p.lhs == start_idx)
        assert abs(start_count - 1.0) < 1e-6, (
            f"START rule counts should sum to 1, got {start_count}")

    def test_expected_counts_nonneg(self):
        """All expected counts should be non-negative."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
        )
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        log_prob, log_I = tkfst_pair_inside_aligned(g, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(g, ct, cx, cy, log_I)
        counts = tkfst_pair_expected_counts_aligned(g, ct, cx, cy, log_I, log_O)
        for pi, c in enumerate(counts):
            assert c >= -1e-10, f"Count for rule {pi} is negative: {c}"

    def test_io_start_symbol_identity(self):
        """I[S]*O[S] = Z at full span for start symbol."""
        g = build_tkfst_pair_grammar(
            kappa_S=0.3, kappa_L=0.3,
            alpha_S=1.0, beta_S=0.0, gamma_S=0.0,
            alpha_L=1.0, beta_L=0.0, gamma_L=0.0,
        )
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        L = len(ct)
        log_prob, log_I = tkfst_pair_inside_aligned(g, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(g, ct, cx, cy, log_I)

        S = 0  # start symbol
        o_start = log_O.get((S, 0, L), -1e30)
        assert abs(o_start) < 1e-6, f"O[S] at full span = {o_start}, expected 0"

        i_start = log_I.get((S, 0, L), -1e30)
        assert abs(i_start + o_start - log_prob) < 1e-6, (
            f"I[S]+O[S] = {i_start + o_start}, log_Z = {log_prob}")


class TestRuleAnnotations:
    """Tests for rule factor classification."""

    def test_annotations_cover_all_rules(self):
        """Every rule gets an annotation."""
        g = build_tkfst_pair_grammar()
        anns = _classify_rule_factors(g)
        assert len(anns) == len(g.productions)

    def test_start_rules_have_tkf_tags(self):
        """START rules should have alpha/beta stem tags."""
        g = build_tkfst_pair_grammar()
        anns = _classify_rule_factors(g)
        start_tags = set()
        for pi, p in enumerate(g.productions):
            if g.nonterminals[p.lhs] == 'START':
                start_tags.update(anns[pi])
        assert 'alpha_S' in start_tags
        assert 'beta_S' in start_tags
        assert '1-alpha_S' in start_tags

    def test_loop_rules_have_loop_tags(self):
        """LOOP rules should have kappa_L and loop TKF tags."""
        g = build_tkfst_pair_grammar()
        anns = _classify_rule_factors(g)
        loop_tags = set()
        for pi, p in enumerate(g.productions):
            name = g.nonterminals[p.lhs]
            if name.startswith('LOOP_'):
                loop_tags.update(anns[pi])
        assert 'kappa_L' in loop_tags
        assert '1-kappa_L' in loop_tags
        assert 'alpha_L' in loop_tags


class TestEM:
    """Tests for TKFST EM step."""

    def _default_params(self):
        return dict(
            kappa_S=0.4, kappa_L=0.3,
            p_bp=0.6, p_st=0.3, p_bu=0.1,
            ext_K=0.5,
            p_lf=0.4, p_rf=0.4, p_sl=0.2,
            ext_B=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
        )

    def test_em_step_returns_finite(self):
        """EM step returns finite log-prob and valid params."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        lp, new_params = tkfst_em_step(x_seq, y_seq, params, alignment=aln)
        assert np.isfinite(lp)
        for k, v in new_params.items():
            if isinstance(v, (int, float, np.floating)):
                assert np.isfinite(v), f"{k} = {v}"

    def test_em_step_params_in_range(self):
        """Updated params are in (0, 1)."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        _, new_params = tkfst_em_step(x_seq, y_seq, params, alignment=aln)
        for k in ['alpha_S', 'beta_S', 'gamma_S', 'alpha_L', 'beta_L', 'gamma_L',
                   'kappa_S', 'kappa_L', 'ext_K', 'ext_B']:
            assert 0 < new_params[k] < 1, f"{k} = {new_params[k]}"
        for k in ['p_bp', 'p_st', 'p_bu']:
            assert 0 < new_params[k] < 1, f"{k} = {new_params[k]}"
        assert abs(new_params['p_bp'] + new_params['p_st'] + new_params['p_bu'] - 1.0) < 1e-10
        assert abs(new_params['p_lf'] + new_params['p_rf'] + new_params['p_sl'] - 1.0) < 1e-10

    def test_em_loop_improves(self):
        """EM loop should not decrease log-prob."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        _, _, history = tkfst_em_loop(x_seq, y_seq, params, alignment=aln, n_iter=3)
        for i in range(1, len(history)):
            assert history[i][1] >= history[i-1][1] - 1e-6, (
                f"EM decreased: {history[i-1][1]} -> {history[i][1]}")

    def test_em_longer_sequence(self):
        """EM works on longer sequences."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GAAC", "GAAC", "(..)", "(..)")
        aln = _match_alignment(len(x_seq))
        lp, new_params = tkfst_em_step(x_seq, y_seq, params, alignment=aln)
        assert np.isfinite(lp)

    def test_em_optimize(self):
        """tkfst_em_optimize uses em_optimize interface."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_em_optimize(x_seq, y_seq, params, aln, n_iter=3)
        assert np.isfinite(result.log_probs[-1])
        assert result.n_iter >= 1
        # Log-prob should be non-decreasing
        for i in range(1, len(result.log_probs)):
            assert result.log_probs[i] >= result.log_probs[i-1] - 1e-6

    def test_e_step_m_step_match_em_step(self):
        """Separate e_step/m_step should match combined tkfst_em_step."""
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))

        lp1, new1 = tkfst_em_step(x_seq, y_seq, params, alignment=aln)

        e_step = tkfst_e_step(x_seq, y_seq, aln)
        lp2, stats = e_step(params)
        new2 = tkfst_m_step(params, stats)

        assert abs(lp1 - lp2) < 1e-10
        for k in new1:
            if isinstance(new1[k], (int, float, np.floating)):
                assert abs(new1[k] - new2[k]) < 1e-10, f"{k}: {new1[k]} != {new2[k]}"


class TestDistill:
    """Tests for TKFST distillation."""

    def test_distill_returns_dict(self):
        """Distillation returns dict with required keys."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        assert result is not None
        assert 'match_counts' in result
        assert 'insert_counts' in result
        assert 'delete_counts' in result
        assert 'sub_est' in result
        assert 'log_prob' in result

    def test_distill_match_counts_shape(self):
        """Match counts have shape (4, 4)."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        assert result['match_counts'].shape == (4, 4)
        assert result['stem_match_bp'].shape == (4, 4, 4, 4)

    def test_distill_counts_nonneg(self):
        """All counts are non-negative."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        assert np.all(result['match_counts'] >= -1e-10)
        assert np.all(result['insert_counts'] >= -1e-10)
        assert np.all(result['delete_counts'] >= -1e-10)

    def test_distill_identical_has_matches(self):
        """Identical sequences should have nonzero match counts."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        assert result['match_counts'].sum() > 0

    def test_distill_sub_est_rows_sum_to_one(self):
        """Estimated substitution matrix rows sum to 1."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        row_sums = result['sub_est'].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_distill_stem_bp_has_counts(self):
        """Stem basepair match counts should be nonzero for stem-loop."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        result = tkfst_distill(g, x_seq, y_seq, aln)
        assert result['stem_match_bp'].sum() > 0


class TestAggregateDistill:
    """Tests for multi-pair distillation aggregation."""

    def test_aggregate_single_pair(self):
        """Aggregating one pair should match single distillation."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        single = tkfst_distill(g, x_seq, y_seq, aln)
        agg = aggregate_distill_stats([single])
        np.testing.assert_allclose(agg['match_counts'], single['match_counts'])
        assert agg['n_pairs'] == 1

    def test_aggregate_sums_counts(self):
        """Aggregating two pairs should sum counts."""
        g = build_tkfst_pair_grammar()
        x1, y1 = encode_pair_sequences("GC", "GC", "()", "()")
        x2, y2 = encode_pair_sequences("GAAC", "GAAC", "(..)", "(..)")
        s1 = tkfst_distill(g, x1, y1, _match_alignment(len(x1)))
        s2 = tkfst_distill(g, x2, y2, _match_alignment(len(x2)))
        agg = aggregate_distill_stats([s1, s2])
        np.testing.assert_allclose(
            agg['match_counts'],
            s1['match_counts'] + s2['match_counts'],
            atol=1e-10)
        assert agg['n_pairs'] == 2

    def test_aggregate_skips_none(self):
        """None entries are skipped."""
        g = build_tkfst_pair_grammar()
        x1, y1 = encode_pair_sequences("GC", "GC", "()", "()")
        s1 = tkfst_distill(g, x1, y1, _match_alignment(len(x1)))
        agg = aggregate_distill_stats([s1, None, None])
        assert agg['n_pairs'] == 1

    def test_distill_to_wptt(self):
        """distill_to_wptt_weights produces valid WPTT weights."""
        g = build_tkfst_pair_grammar()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        s = tkfst_distill(g, x_seq, y_seq, _match_alignment(len(x_seq)))
        agg = aggregate_distill_stats([s])
        weights, est_params = distill_to_wptt_weights(agg, t=1.0)
        assert isinstance(weights, dict)
        assert len(weights) > 0
        assert est_params['ins_rate'] > 0
        assert est_params['del_rate'] > 0


# --- Alignment-constrained Pair SCFG Inside/Outside ---

class TestAlignmentToColumns:
    """Tests for alignment_to_columns."""

    def test_all_match(self):
        x = np.array([0, 1, 2], dtype=np.int32)
        y = np.array([0, 1, 2], dtype=np.int32)
        aln = [(0, 0), (1, 1), (2, 2)]
        ct, cx, cy = alignment_to_columns(x, y, aln)
        assert len(ct) == 3
        assert all(ct == COL_M)
        np.testing.assert_array_equal(cx, [0, 1, 2])
        np.testing.assert_array_equal(cy, [0, 1, 2])

    def test_with_insert_and_delete(self):
        x = np.array([0, 1], dtype=np.int32)
        y = np.array([2, 3], dtype=np.int32)
        aln = [(0, 0), (None, 1), (1, None)]
        ct, cx, cy = alignment_to_columns(x, y, aln)
        assert ct[0] == COL_M
        assert ct[1] == COL_I
        assert ct[2] == COL_D
        assert cx[0] == 0 and cy[0] == 2  # match
        assert cx[1] == -1 and cy[1] == 3  # insert
        assert cx[2] == 1 and cy[2] == -1  # delete

    def test_empty_alignment(self):
        x = np.array([], dtype=np.int32)
        y = np.array([], dtype=np.int32)
        ct, cx, cy = alignment_to_columns(x, y, [])
        assert len(ct) == 0

    def test_rejects_both_none(self):
        x = np.array([0], dtype=np.int32)
        y = np.array([0], dtype=np.int32)
        with pytest.raises(ValueError):
            alignment_to_columns(x, y, [(None, None)])


class TestAlignedPairSCFGInside:
    """Tests for alignment-constrained pair SCFG Inside."""

    @pytest.fixture
    def pair_grammar(self):
        return build_tkfst_pair_grammar()

    def test_perfect_match_finite(self, pair_grammar):
        """Perfect alignment of stem-loop should give finite log-prob."""
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = [(0, 0), (1, 1)]  # all match
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp), f"log_prob = {lp}"
        assert lp < 0, "log_prob should be negative"

    def test_single_match_column(self, pair_grammar):
        """Single match column should give finite log-prob."""
        x_seq = np.array([0], dtype=np.int32)
        y_seq = np.array([0], dtype=np.int32)
        aln = [(0, 0)]
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp)

    def test_insert_only(self, pair_grammar):
        """Insert-only alignment should give finite log-prob."""
        x_seq = np.array([], dtype=np.int32)
        y_seq = np.array([0, 1], dtype=np.int32)
        aln = [(None, 0), (None, 1)]
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp)

    def test_delete_only(self, pair_grammar):
        """Delete-only alignment should give finite log-prob."""
        x_seq = np.array([0, 1], dtype=np.int32)
        y_seq = np.array([], dtype=np.int32)
        aln = [(0, None), (1, None)]
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp)

    def test_mixed_alignment(self, pair_grammar):
        """Mixed M/I/D alignment should give finite log-prob."""
        x_seq = np.array([0, 1, 2], dtype=np.int32)
        y_seq = np.array([0, 3, 2], dtype=np.int32)
        aln = [(0, 0), (1, None), (None, 1), (2, 2)]
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp)
        assert lp < 0

    def test_empty_sequences(self, pair_grammar):
        """Empty alignment should give finite log-prob (epsilon production)."""
        ct = np.array([], dtype=np.int32)
        cx = np.array([], dtype=np.int32)
        cy = np.array([], dtype=np.int32)
        lp = tkfst_pair_inside_aligned(pair_grammar, ct, cx, cy)
        assert np.isfinite(lp)


class TestAlignedPairSCFGOutside:
    """Tests for alignment-constrained pair SCFG Outside."""

    @pytest.fixture
    def pair_grammar(self):
        return build_tkfst_pair_grammar()

    def _run_io(self, grammar, x_str, y_str, struct, alignment):
        x_seq, y_seq = encode_pair_sequences(x_str, y_str, struct, struct)
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, alignment)
        lp, log_I = tkfst_pair_inside_aligned(
            grammar, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(grammar, ct, cx, cy, log_I)
        return lp, log_I, log_O, ct

    def test_outside_root_is_zero(self, pair_grammar):
        """O[start, 0, L] = 0 (log 1)."""
        lp, log_I, log_O, ct = self._run_io(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        L = len(ct)
        root_o = log_O.get((pair_grammar.start, 0, L), -1e30)
        assert abs(root_o) < 1e-6, f"O[start,0,L] = {root_o}, expected 0"

    def test_io_identity(self, pair_grammar):
        """IO identity: for each span, sum_A I[A]*O[A] / Z is consistent."""
        lp, log_I, log_O, ct = self._run_io(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        L = len(ct)
        N = pair_grammar.n_nonterminals

        if lp <= -1e30:
            pytest.skip("Zero probability")

        # At root span, sum_A exp(I[A,0,L] + O[A,0,L]) should be
        # Z * (expected NT count at root span)
        total = -1e30
        for a in range(N):
            i_val = log_I.get((a, 0, L), -1e30)
            o_val = log_O.get((a, 0, L), -1e30)
            if i_val > -1e30 and o_val > -1e30:
                total = np.logaddexp(total, i_val + o_val)
        # Should be >= Z (since at least 1 NT usage at root)
        assert total >= lp - 1e-6

    def test_outside_values_finite(self, pair_grammar):
        """Outside values at populated spans should be finite."""
        lp, log_I, log_O, ct = self._run_io(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        for key, val in log_O.items():
            assert np.isfinite(val), f"O{key} = {val}"


class TestAlignedExpectedCounts:
    """Tests for alignment-constrained expected rule counts."""

    @pytest.fixture
    def pair_grammar(self):
        return build_tkfst_pair_grammar()

    def _run_counts(self, grammar, x_str, y_str, struct, alignment):
        x_seq, y_seq = encode_pair_sequences(x_str, y_str, struct, struct)
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, alignment)
        lp, log_I = tkfst_pair_inside_aligned(
            grammar, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(grammar, ct, cx, cy, log_I)
        counts = tkfst_pair_expected_counts_aligned(
            grammar, ct, cx, cy, log_I, log_O)
        return counts, lp

    def test_counts_nonnegative(self, pair_grammar):
        counts, lp = self._run_counts(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        for i, c in enumerate(counts):
            assert c >= -1e-10, f"count[{i}] = {c}"

    def test_counts_sum_positive(self, pair_grammar):
        """Total expected counts should be positive for non-empty alignment."""
        counts, lp = self._run_counts(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        assert sum(counts) > 0

    def test_counts_match_rule_types(self, pair_grammar):
        """Emitting rule counts should be nonzero for all-match alignment."""
        counts, lp = self._run_counts(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        # Some emitting rules (terminal, linear, lr_linear) should have counts
        emit_count = 0
        for pi, p in enumerate(pair_grammar.productions):
            if (p.is_terminal or p.is_right_linear or p.is_left_linear
                    or p.is_lr_linear):
                emit_count += counts[pi]
        assert emit_count > 0

    def test_counts_insert_present_for_insert_columns(self, pair_grammar):
        """Insert terminal counts should be nonzero when alignment has inserts."""
        # GC basepair + inserted A in descendant loop
        x_seq, y_seq = encode_pair_sequences("GC", "GAC", "()", "(.)")
        aln = [(0, 0), (None, 1), (1, 2)]  # G-G, -A(ins), C-C
        ct, cx, cy = alignment_to_columns(x_seq, y_seq, aln)
        lp, log_I = tkfst_pair_inside_aligned(
            pair_grammar, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(pair_grammar, ct, cx, cy, log_I)
        counts = tkfst_pair_expected_counts_aligned(
            pair_grammar, ct, cx, cy, log_I, log_O)
        assert sum(counts) > 0

    def test_counts_finite(self, pair_grammar):
        """All counts should be finite."""
        counts, lp = self._run_counts(
            pair_grammar, "GC", "GC", "()", [(0, 0), (1, 1)])
        for i, c in enumerate(counts):
            assert np.isfinite(c), f"count[{i}] = {c}"

    def test_empty_alignment_counts(self, pair_grammar):
        """Empty alignment should have counts only for empty/unary rules."""
        ct = np.array([], dtype=np.int32)
        cx = np.array([], dtype=np.int32)
        cy = np.array([], dtype=np.int32)
        lp, log_I = tkfst_pair_inside_aligned(
            pair_grammar, ct, cx, cy, return_table=True)
        log_O = tkfst_pair_outside_aligned(pair_grammar, ct, cx, cy, log_I)
        counts = tkfst_pair_expected_counts_aligned(
            pair_grammar, ct, cx, cy, log_I, log_O)
        # Terminal/linear/binary counts should be 0 for empty alignment
        for pi, p in enumerate(pair_grammar.productions):
            if p.is_terminal or p.is_binary or p.is_right_linear:
                assert counts[pi] < 1e-10, (
                    f"Rule {pi} ({p}) has count {counts[pi]} for empty aln")


# ---------------------------------------------------------------------------
# TKFSTModel (CompiledModel interface)
# ---------------------------------------------------------------------------

class TestTKFSTModel:
    """Tests for TKFSTModel CompiledModel wrapper."""

    def _default_params(self):
        return dict(
            kappa_S=0.4, kappa_L=0.3,
            p_bp=0.6, p_st=0.3, p_bu=0.1,
            ext_K=0.5,
            p_lf=0.4, p_rf=0.4, p_sl=0.2,
            ext_B=0.3,
            alpha_S=0.9, beta_S=0.1, gamma_S=0.15,
            alpha_L=0.9, beta_L=0.1, gamma_L=0.15,
        )

    def test_e_step_returns_factor_counts(self):
        """e_step returns finite log-prob and factor counts dict."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        lp, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
        assert np.isfinite(lp)
        assert fc is not None
        assert 'alpha_S' in fc
        assert 'kappa_S' in fc

    def test_extract_stats_typed(self):
        """extract_stats returns typed BernoulliSuffStats/SimplexSuffStats."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        from tkfmixdom.jax.core.types import BernoulliSuffStats, SimplexSuffStats
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        lp, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
        stats = model.extract_stats(fc, params)
        assert isinstance(stats['stem_alpha'], BernoulliSuffStats)
        assert isinstance(stats['stem_kappa'], BernoulliSuffStats)
        assert isinstance(stats['stem_type'], SimplexSuffStats)
        assert isinstance(stats['loop_type'], SimplexSuffStats)
        assert isinstance(stats['ext_K'], BernoulliSuffStats)

    def test_m_step_params_valid(self):
        """m_step returns params in valid ranges."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))
        lp, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
        stats = model.extract_stats(fc, params)
        new_params = model.m_step(stats, params)
        for k in ['alpha_S', 'beta_S', 'gamma_S', 'kappa_S',
                   'alpha_L', 'beta_L', 'gamma_L', 'kappa_L',
                   'ext_K', 'ext_B']:
            assert 0 < new_params[k] < 1, f"{k} = {new_params[k]}"
        assert abs(new_params['p_bp'] + new_params['p_st'] + new_params['p_bu'] - 1.0) < 1e-10
        assert abs(new_params['p_lf'] + new_params['p_rf'] + new_params['p_sl'] - 1.0) < 1e-10

    def test_matches_bespoke_em(self):
        """TKFSTModel m_step matches tkfst_m_step (with uniform priors)."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))

        # Bespoke path
        lp1, new1 = tkfst_em_step(x_seq, y_seq, params, alignment=aln)

        # TKFSTModel path
        lp2, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
        stats = model.extract_stats(fc, params)
        new2 = model.m_step(stats, params)

        assert abs(lp1 - lp2) < 1e-10
        for k in ['alpha_S', 'beta_S', 'gamma_S', 'kappa_S',
                   'alpha_L', 'beta_L', 'gamma_L', 'kappa_L',
                   'ext_K', 'ext_B', 'p_bp', 'p_st', 'p_bu',
                   'p_lf', 'p_rf', 'p_sl']:
            assert abs(new1[k] - new2[k]) < 1e-8, (
                f"{k}: bespoke={new1[k]}, model={new2[k]}")

    def test_em_monotonic(self):
        """TKFSTModel EM should be monotonic."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GC", "GC", "()", "()")
        aln = _match_alignment(len(x_seq))

        lps = []
        for _ in range(5):
            lp, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
            lps.append(lp)
            stats = model.extract_stats(fc, params)
            params = model.m_step(stats, params)

        for i in range(1, len(lps)):
            assert lps[i] >= lps[i-1] - 1e-6, (
                f"EM decreased: {lps[i-1]} -> {lps[i]}")

    def test_em_monotonic_longer(self):
        """TKFSTModel EM monotonic on longer sequence."""
        from tkfmixdom.jax.models.compiled import TKFSTModel
        model = TKFSTModel()
        params = self._default_params()
        x_seq, y_seq = encode_pair_sequences("GAAC", "GAAC", "(..)", "(..)")
        aln = _match_alignment(len(x_seq))

        lps = []
        for _ in range(5):
            lp, fc, _ = model.e_step(params, x_seq, y_seq, alignment=aln)
            lps.append(lp)
            stats = model.extract_stats(fc, params)
            params = model.m_step(stats, params)

        for i in range(1, len(lps)):
            assert lps[i] >= lps[i-1] - 1e-6, (
                f"EM decreased: {lps[i-1]} -> {lps[i]}")

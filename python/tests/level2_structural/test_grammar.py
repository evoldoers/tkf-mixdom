"""Tests for WCFG framework: grammar construction, Inside/Outside, CYK, nullability."""

import numpy as np
import pytest

from tkfmixdom.jax.grammar.scfg import (
    WCFG, Production, build_grammar,
    compute_nullability, compute_null_counts, eliminate_epsilon,
    inside, inside_logprob, outside, expected_counts, cyk,
)


# --- Simple test grammars ---

def _palindrome_grammar():
    """Grammar for palindromes over {0, 1}:
    S -> 0 S 0 | 1 S 1 | 0 | 1 | epsilon

    In CNF-ish form:
    S -> A S' | B S'' | a | b
    S' -> S A   (where A generates terminal 0, B generates terminal 1)
    S'' -> S B
    A -> 0
    B -> 1
    But this is complex. Let's use a simpler grammar.
    """
    pass


def _simple_grammar():
    """Simple grammar: S -> A B, A -> 0 | 1, B -> 0 | 1.
    Generates all 2-character strings over {0, 1}."""
    return build_grammar(
        nonterminals=['S', 'A', 'B'],
        n_terminals=2,
        rules=[
            ('S', [('A', 'N'), ('B', 'N')], 1.0),
            ('A', [(0, 'T')], 0.5),
            ('A', [(1, 'T')], 0.5),
            ('B', [(0, 'T')], 0.5),
            ('B', [(1, 'T')], 0.5),
        ],
        start='S'
    )


def _ambiguous_grammar():
    """Ambiguous grammar: S -> S S | 0 | 1.
    Multiple parses for strings of length > 1."""
    return build_grammar(
        nonterminals=['S'],
        n_terminals=2,
        rules=[
            ('S', [('S', 'N'), ('S', 'N')], 0.5),
            ('S', [(0, 'T')], 0.25),
            ('S', [(1, 'T')], 0.25),
        ],
        start='S'
    )


def _nullable_grammar():
    """Grammar with nullable nonterminal:
    S -> A B, A -> 0, B -> 1 | epsilon."""
    return build_grammar(
        nonterminals=['S', 'A', 'B'],
        n_terminals=2,
        rules=[
            ('S', [('A', 'N'), ('B', 'N')], 1.0),
            ('A', [(0, 'T')], 1.0),
            ('B', [(1, 'T')], 0.7),
            ('B', [], 0.3),  # epsilon production
        ],
        start='S'
    )


def _unary_grammar():
    """Grammar with unary chain: S -> A, A -> B, B -> 0."""
    return build_grammar(
        nonterminals=['S', 'A', 'B'],
        n_terminals=1,
        rules=[
            ('S', [('A', 'N')], 1.0),
            ('A', [('B', 'N')], 1.0),
            ('B', [(0, 'T')], 1.0),
        ],
        start='S'
    )


# --- Grammar construction tests ---

def test_build_grammar():
    g = _simple_grammar()
    assert g.n_nonterminals == 3
    assert g.n_terminals == 2
    assert len(g.productions) == 5
    assert g.start == 0


def test_production_types():
    g = _simple_grammar()
    assert g.productions[0].is_binary  # S -> A B
    assert g.productions[1].is_terminal  # A -> 0
    assert not g.productions[0].is_terminal

    g2 = _nullable_grammar()
    eps_prods = [p for p in g2.productions if p.is_empty]
    assert len(eps_prods) == 1  # B -> epsilon


def test_is_regular():
    g = _simple_grammar()
    assert not g.is_regular()  # has binary production

    g2 = _unary_grammar()
    assert g2.is_regular()  # all unary/terminal


# --- Nullability tests ---

def test_nullability_simple():
    g = _simple_grammar()
    null = compute_nullability(g)
    assert np.allclose(null, 0.0)  # nothing is nullable


def test_nullability_with_epsilon():
    g = _nullable_grammar()
    null = compute_nullability(g)
    assert null[g.nt_index('B')] == pytest.approx(0.3, abs=1e-6)
    assert null[g.nt_index('A')] == pytest.approx(0.0)
    # S is nullable if both A and B are nullable; A is not, so S is not
    assert null[g.nt_index('S')] == pytest.approx(0.0)


def test_null_counts():
    g = _nullable_grammar()
    null = compute_nullability(g)
    counts = compute_null_counts(g, null)
    # The epsilon production (B -> epsilon) should have count 0.3
    eps_idx = next(i for i, p in enumerate(g.productions) if p.is_empty)
    assert counts[eps_idx] == pytest.approx(0.3, abs=1e-6)


# --- Epsilon elimination tests ---

def test_eliminate_epsilon():
    g = _nullable_grammar()
    null = compute_nullability(g)
    counts = compute_null_counts(g, null)
    new_g, count_map = eliminate_epsilon(g, null, counts)

    # New grammar should have no epsilon productions
    eps_prods = [p for p in new_g.productions if p.is_empty]
    assert len(eps_prods) == 0

    # Should have added unary S -> A (from S -> A B with B nullable)
    unary_s = [p for p in new_g.productions if p.lhs == new_g.nt_index('S') and p.is_unary]
    assert len(unary_s) >= 1


# --- Inside algorithm tests ---

def test_inside_simple():
    g = _simple_grammar()
    seq = np.array([0, 1])
    log_prob = inside_logprob(g, seq)
    # P(01) = 1.0 * 0.5 * 0.5 = 0.25
    assert np.isclose(log_prob, np.log(0.25), atol=1e-6)


def test_inside_all_strings():
    """All 4 two-character strings should have equal probability."""
    g = _simple_grammar()
    probs = []
    for s in [[0, 0], [0, 1], [1, 0], [1, 1]]:
        lp = inside_logprob(g, np.array(s))
        probs.append(np.exp(lp))
    assert np.allclose(probs, 0.25, atol=1e-6)


def test_inside_wrong_length():
    """A string of wrong length should have zero probability."""
    g = _simple_grammar()
    seq = np.array([0, 1, 0])  # length 3, grammar generates length 2
    lp = inside_logprob(g, seq)
    assert lp < -1e20  # effectively -inf


def test_inside_ambiguous():
    """Ambiguous grammar should sum over all parses."""
    g = _ambiguous_grammar()
    seq = np.array([0, 1])
    lp = inside_logprob(g, seq)
    # P(01) = 0.5 * 0.25 * 0.25 = 0.03125  (one parse: S->SS, S->0, S->1)
    assert np.isfinite(lp)
    assert lp > -10  # should have positive probability


def test_inside_unary_chain():
    """Unary chain grammar should still work."""
    g = _unary_grammar()
    seq = np.array([0])
    lp = inside_logprob(g, seq)
    assert np.isclose(lp, 0.0, atol=1e-6)  # P(0) = 1.0


# --- Outside algorithm tests ---

def test_outside_simple():
    g = _simple_grammar()
    seq = np.array([0, 1])
    log_I = inside(g, seq)
    log_O = outside(g, seq, log_I)

    # Outside of start at full span should be 0 (log 1)
    assert np.isclose(log_O[g.start, 0, 2], 0.0, atol=1e-6)

    # All outside values should be finite or -inf
    for a in range(g.n_nonterminals):
        for i in range(3):
            for j in range(i, 3):
                assert np.isfinite(log_O[a, i, j]) or log_O[a, i, j] < -1e20


# --- Expected counts tests ---

def test_expected_counts_simple():
    g = _simple_grammar()
    seq = np.array([0, 1])
    log_I = inside(g, seq)
    log_O = outside(g, seq, log_I)
    counts = expected_counts(g, seq, log_I, log_O)

    # S -> A B should have count 1 (only one parse)
    assert np.isclose(counts[0], 1.0, atol=1e-4)
    # A -> 0 should have count 1 (A generates 0)
    assert np.isclose(counts[1], 1.0, atol=1e-4)
    # A -> 1 should have count 0
    assert np.isclose(counts[2], 0.0, atol=1e-4)
    # B -> 1 should have count 1
    assert np.isclose(counts[4], 1.0, atol=1e-4)


def test_expected_counts_sum():
    """Total count per nonterminal should equal number of times it's used."""
    g = _simple_grammar()
    seq = np.array([0, 1])
    log_I = inside(g, seq)
    log_O = outside(g, seq, log_I)
    counts = expected_counts(g, seq, log_I, log_O)

    # S is used once (root)
    s_count = sum(counts[i] for i, p in enumerate(g.productions) if p.lhs == 0)
    assert np.isclose(s_count, 1.0, atol=1e-4)

    # A is used once
    a_count = sum(counts[i] for i, p in enumerate(g.productions) if p.lhs == 1)
    assert np.isclose(a_count, 1.0, atol=1e-4)


# --- CYK tests ---

def test_cyk_simple():
    g = _simple_grammar()
    seq = np.array([0, 1])
    log_prob, parse = cyk(g, seq)
    assert np.isclose(log_prob, np.log(0.25), atol=1e-6)
    assert parse is not None


def test_cyk_best_parse():
    """CYK should find the best parse in an ambiguous grammar."""
    g = _ambiguous_grammar()
    seq = np.array([0])
    log_prob, parse = cyk(g, seq)
    # Only one parse for length 1: S -> 0
    assert np.isclose(log_prob, np.log(0.25), atol=1e-6)


def test_cyk_viterbi_leq_inside():
    """CYK log-prob should be <= Inside log-prob."""
    g = _ambiguous_grammar()
    seq = np.array([0, 1, 0])
    vit_lp, _ = cyk(g, seq)
    ins_lp = inside_logprob(g, seq)
    assert vit_lp <= ins_lp + 1e-6


# --- Nullable grammar round-trip ---

def test_nullable_grammar_epsilon_elimination_roundtrip():
    """Epsilon-eliminated grammar should give same Inside probability."""
    g = _nullable_grammar()
    null = compute_nullability(g)
    counts = compute_null_counts(g, null)
    new_g, count_map = eliminate_epsilon(g, null, counts)

    # Sequence "0 1" should work with both grammars
    seq = np.array([0, 1])
    lp_orig = inside_logprob(g, seq)
    lp_new = inside_logprob(new_g, seq)
    assert np.isclose(lp_orig, lp_new, atol=1e-4), \
        f"Original={lp_orig:.4f}, eliminated={lp_new:.4f}"

    # Sequence "0" should also work (B derives epsilon)
    seq1 = np.array([0])
    lp_orig1 = inside_logprob(g, seq1)
    lp_new1 = inside_logprob(new_g, seq1)
    # Original grammar: S -> A B, A -> 0, B -> eps => P(0) = 1.0 * 1.0 * 0.3 = 0.3
    assert np.isclose(np.exp(lp_orig1), 0.3, atol=1e-4)
    assert np.isclose(lp_orig1, lp_new1, atol=1e-4)

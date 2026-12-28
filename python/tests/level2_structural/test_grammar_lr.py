"""Tests for left-linear and LR-linear production types in grammar.py."""

import numpy as np
import pytest
from tkfmixdom.jax.grammar.scfg import (
    Production, WCFG, build_grammar, inside, inside_logprob,
    outside, expected_counts, cyk,
)


class TestProductionTypes:
    def test_left_linear(self):
        p = Production(0, (1, 5), 0.5, ('N', 'T'))
        assert p.is_left_linear
        assert not p.is_right_linear
        assert not p.is_lr_linear
        assert not p.is_binary

    def test_lr_linear(self):
        p = Production(0, (3, 1, 4), 0.5, ('T', 'N', 'T'))
        assert p.is_lr_linear
        assert not p.is_left_linear
        assert not p.is_right_linear
        assert not p.is_binary

    def test_right_linear_unchanged(self):
        p = Production(0, (3, 1), 0.5, ('T', 'N'))
        assert p.is_right_linear
        assert not p.is_left_linear
        assert not p.is_lr_linear


class TestLeftLinearInside:
    """Test Inside algorithm with A -> B a (left-linear) productions."""

    def _build_left_linear_grammar(self):
        """Grammar: S -> A 0, A -> 1 (terminal 1)."""
        nts = ['S', 'A']
        rules = [
            ('S', [('A', 'N'), (0, 'T')], 1.0),   # S -> A 0
            ('A', [(1, 'T')], 1.0),                 # A -> 1
        ]
        return build_grammar(nts, 2, rules, start='S')

    def test_accepts_correct_sequence(self):
        g = self._build_left_linear_grammar()
        seq = np.array([1, 0])  # A derives "1", then S appends "0"
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)
        assert lp == pytest.approx(0.0)  # weight 1.0 everywhere

    def test_rejects_wrong_sequence(self):
        g = self._build_left_linear_grammar()
        seq = np.array([0, 1])  # wrong order
        lp = inside_logprob(g, seq)
        assert lp < -1e20

    def test_rejects_wrong_length(self):
        g = self._build_left_linear_grammar()
        seq = np.array([1])
        lp = inside_logprob(g, seq)
        assert lp < -1e20


class TestLRLinearInside:
    """Test Inside algorithm with A -> a B b (LR-linear) productions."""

    def _build_lr_grammar(self):
        """Grammar for palindrome-like structure:
        S -> 0 S 0 | 1 S 1 | epsilon
        """
        nts = ['S']
        rules = [
            ('S', [(0, 'T'), ('S', 'N'), (0, 'T')], 0.3),  # S -> 0 S 0
            ('S', [(1, 'T'), ('S', 'N'), (1, 'T')], 0.3),  # S -> 1 S 1
            ('S', [], 0.4),                                   # S -> epsilon
        ]
        return build_grammar(nts, 2, rules, start='S')

    def test_accepts_palindrome(self):
        g = self._build_lr_grammar()
        seq = np.array([0, 1, 1, 0])  # 0 (1 () 1) 0
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)
        # Weight: 0.3 * 0.3 * 0.4 = 0.036
        assert lp == pytest.approx(np.log(0.036))

    def test_rejects_non_palindrome(self):
        g = self._build_lr_grammar()
        seq = np.array([0, 1, 0, 1])
        lp = inside_logprob(g, seq)
        assert lp < -1e20

    def test_empty_sequence(self):
        g = self._build_lr_grammar()
        seq = np.array([], dtype=np.int32)
        lp = inside_logprob(g, seq)
        assert lp == pytest.approx(np.log(0.4))

    def test_length_two(self):
        g = self._build_lr_grammar()
        seq = np.array([1, 1])  # 1 () 1
        lp = inside_logprob(g, seq)
        assert lp == pytest.approx(np.log(0.3 * 0.4))


class TestLRLinearCYK:
    """Test CYK with LR-linear productions."""

    def _build_lr_grammar(self):
        nts = ['S']
        rules = [
            ('S', [(0, 'T'), ('S', 'N'), (0, 'T')], 0.3),
            ('S', [(1, 'T'), ('S', 'N'), (1, 'T')], 0.3),
            ('S', [], 0.4),
        ]
        return build_grammar(nts, 2, rules, start='S')

    def test_cyk_palindrome(self):
        g = self._build_lr_grammar()
        seq = np.array([0, 1, 1, 0])
        lp, parse = cyk(g, seq)
        assert np.isfinite(lp)
        assert parse is not None

    def test_cyk_empty(self):
        g = self._build_lr_grammar()
        seq = np.array([], dtype=np.int32)
        lp, parse = cyk(g, seq)
        assert np.isfinite(lp)


class TestLRLinearOutside:
    """Test Outside algorithm with LR-linear productions."""

    def _build_lr_grammar(self):
        nts = ['S']
        rules = [
            ('S', [(0, 'T'), ('S', 'N'), (0, 'T')], 0.3),
            ('S', [(1, 'T'), ('S', 'N'), (1, 'T')], 0.3),
            ('S', [], 0.4),
        ]
        return build_grammar(nts, 2, rules, start='S')

    def test_outside_consistency(self):
        """Expected counts from Inside-Outside should be non-negative
        and the total probability should be consistent."""
        g = self._build_lr_grammar()
        seq = np.array([0, 1, 1, 0])
        log_I = inside(g, seq)
        log_O = outside(g, seq, log_I)
        log_total = log_I[g.start, 0, len(seq)]
        assert np.isfinite(log_total)

        # The full-span outside should be 0 (log(1))
        assert log_O[g.start, 0, len(seq)] == pytest.approx(0.0)

        # Expected counts should be computable without error
        counts = expected_counts(g, seq, log_I, log_O)
        assert all(c >= -1e-10 for c in counts)


class TestLRExpectedCounts:
    """Test expected_counts with LR-linear productions."""

    def _build_lr_grammar(self):
        nts = ['S']
        rules = [
            ('S', [(0, 'T'), ('S', 'N'), (0, 'T')], 0.3),
            ('S', [(1, 'T'), ('S', 'N'), (1, 'T')], 0.3),
            ('S', [], 0.4),
        ]
        return build_grammar(nts, 2, rules, start='S')

    def test_counts_sum(self):
        """Expected counts should be non-negative."""
        g = self._build_lr_grammar()
        seq = np.array([0, 1, 1, 0])
        log_I = inside(g, seq)
        log_O = outside(g, seq, log_I)
        counts = expected_counts(g, seq, log_I, log_O)
        assert all(c >= -1e-10 for c in counts)
        # For this sequence, the LR rule S->0 S 0 should fire once
        assert counts[0] == pytest.approx(1.0, abs=1e-6)
        # The LR rule S->1 S 1 should fire once
        assert counts[1] == pytest.approx(1.0, abs=1e-6)
        # The epsilon rule should fire once (at the center)
        assert counts[2] == pytest.approx(1.0, abs=1e-6)


class TestMixedProductionTypes:
    """Test grammars using a mix of left-linear, right-linear, LR-linear."""

    def test_mixed_grammar_inside(self):
        """S -> 0 A (right-linear), A -> B 1 (left-linear), B -> epsilon."""
        nts = ['S', 'A', 'B']
        rules = [
            ('S', [(0, 'T'), ('A', 'N')], 1.0),   # S -> 0 A
            ('A', [('B', 'N'), (1, 'T')], 1.0),   # A -> B 1
            ('B', [], 1.0),                          # B -> epsilon
        ]
        g = build_grammar(nts, 2, rules, start='S')
        seq = np.array([0, 1])
        lp = inside_logprob(g, seq)
        assert lp == pytest.approx(0.0)

    def test_rna_like_grammar(self):
        """A simplified RNA-like grammar with LR for basepairs and L for loop.
        S -> 0 INNER 3  (LR, AU pair terminal=0*4+3=3)
        INNER -> 1 INNER | epsilon  (right-linear loop)
        Uses terminals 0,1,2,3 for A,C,G,U and compound terminal indices.
        """
        nts = ['S', 'INNER']
        # For simplicity, use raw nucleotide indices as terminals
        rules = [
            # S -> A INNER U  (basepair wrap)
            ('S', [(0, 'T'), ('INNER', 'N'), (3, 'T')], 1.0),
            # INNER -> C INNER (extend loop)
            ('INNER', [(1, 'T'), ('INNER', 'N')], 0.5),
            # INNER -> epsilon
            ('INNER', [], 0.5),
        ]
        g = build_grammar(nts, 4, rules, start='S')
        # Sequence: A C U = [0, 1, 3]
        seq = np.array([0, 1, 3])
        lp = inside_logprob(g, seq)
        # Weight: 1.0 * 0.5 * 0.5 = 0.25
        assert lp == pytest.approx(np.log(0.25))

        # Sequence: A U = [0, 3], no loop
        seq2 = np.array([0, 3])
        lp2 = inside_logprob(g, seq2)
        assert lp2 == pytest.approx(np.log(0.5))

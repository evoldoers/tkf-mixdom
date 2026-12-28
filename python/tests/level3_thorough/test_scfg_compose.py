"""Tests for SCFG x WPTT composition."""

import numpy as np
import pytest
from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg, N_SINGLET_STATES
from tkfmixdom.jax.distill.wptt import build_wptt_transducer, N_WPTT_STATES
from tkfmixdom.jax.tree.compose import compose_generator_transducer
from tkfmixdom.jax.grammar.scfg import inside_logprob
from tkfmixdom.jax.models.rna_grammar import left_terminal, right_terminal


class TestComposition:
    @pytest.fixture
    def composed(self):
        gen = build_order1_singlet_scfg()
        trans = build_wptt_transducer()
        return compose_generator_transducer(gen, trans)

    def test_composition_succeeds(self, composed):
        assert composed is not None
        assert len(composed.productions) > 0

    def test_nonterminal_count(self, composed):
        """Composite should have gen * trans nonterminals."""
        assert composed.n_nonterminals == N_SINGLET_STATES * N_WPTT_STATES

    def test_has_epsilon_rules(self, composed):
        """Should have epsilon rules (from simultaneous epsilon)."""
        eps_rules = [p for p in composed.productions if p.is_empty]
        assert len(eps_rules) > 0

    def test_has_binary_rules(self, composed):
        """Should have binary rules (from simultaneous bifurcation)."""
        bin_rules = [p for p in composed.productions if p.is_binary]
        assert len(bin_rules) > 0

    @pytest.mark.slow
    def test_empty_sequence_finite(self, composed):
        """Empty sequence should have finite probability.
        Slow due to large composed grammar (183K rules, 1970 NTs)."""
        seq = np.array([], dtype=np.int32)
        lp = inside_logprob(composed, seq)
        assert np.isfinite(lp)

    @pytest.mark.slow
    def test_single_left_token(self, composed):
        """Single L output token should have finite probability.
        Slow due to large composed grammar."""
        seq = np.array([left_terminal(0)])  # output L-A
        lp = inside_logprob(composed, seq)
        assert np.isfinite(lp)

    def test_output_tokens_only(self, composed):
        """Composed grammar should only use output tokens (0-23)."""
        for p in composed.productions:
            for sym, typ in zip(p.rhs, p.rhs_types):
                if typ == 'T':
                    assert 0 <= sym < 24, f"Terminal {sym} out of range"

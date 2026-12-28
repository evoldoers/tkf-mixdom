"""Tests for the order-1 singlet SCFG."""

import numpy as np
import pytest
from tkfmixdom.jax.models.order1_scfg import (
    build_order1_singlet_scfg, singlet_scfg_rule_index, count_rules,
    N_SINGLET_STATES, IDX_START, IDX_L, IDX_R, IDX_LR_BASE,
    _NT_NAMES,
)
from tkfmixdom.jax.grammar.scfg import inside_logprob, inside, outside, expected_counts, cyk
from tkfmixdom.jax.models.rna_grammar import (
    left_terminal, right_terminal, pair_terminal, N_TOTAL_TERMINALS,
)
from tkfmixdom.jax.core.rna import N_CONTEXT, CTX_AU, CTX_NN, classify_basepair

A, C, G, U = 0, 1, 2, 3


class TestOrder1SCFGStructure:
    def test_nonterminal_count(self):
        g = build_order1_singlet_scfg()
        assert g.n_nonterminals == 10

    def test_terminal_count(self):
        g = build_order1_singlet_scfg()
        assert g.n_terminals == N_TOTAL_TERMINALS  # 24

    def test_production_count(self):
        g = build_order1_singlet_scfg()
        assert len(g.productions) == count_rules()  # 260

    def test_start_symbol(self):
        g = build_order1_singlet_scfg()
        assert g.start == IDX_START
        assert g.nonterminals[g.start] == 'Start'

    def test_weights_normalize(self):
        """Weights for each nonterminal should sum to 1."""
        g = build_order1_singlet_scfg()
        for nt in range(g.n_nonterminals):
            prods = g.productions_for(nt)
            total = sum(p.weight for p in prods)
            assert total == pytest.approx(1.0, abs=1e-10), \
                f"NT {g.nonterminals[nt]}: weights sum to {total}"

    def test_rule_types_present(self):
        """Grammar should have right-linear, left-linear, lr-linear,
        binary, and empty productions."""
        g = build_order1_singlet_scfg()
        types = set()
        for p in g.productions:
            if p.is_right_linear:
                types.add('right_linear')
            elif p.is_left_linear:
                types.add('left_linear')
            elif p.is_lr_linear:
                types.add('lr_linear')
            elif p.is_binary:
                types.add('binary')
            elif p.is_empty:
                types.add('empty')
        assert types == {'right_linear', 'left_linear', 'lr_linear', 'binary', 'empty'}

    def test_not_regular(self):
        """Grammar has binary and lr-linear rules, so not regular."""
        g = build_order1_singlet_scfg()
        assert not g.is_regular()


class TestOrder1SCFGRuleIndex:
    def test_index_covers_all_productions(self):
        g = build_order1_singlet_scfg()
        idx = singlet_scfg_rule_index(g)
        assert len(idx) == len(g.productions)

    def test_index_values_unique(self):
        idx = singlet_scfg_rule_index(build_order1_singlet_scfg())
        values = list(idx.values())
        assert len(values) == len(set(values))


class TestOrder1SCFGInside:
    def test_empty_sequence(self):
        """Empty sequence accepted via epsilon production."""
        g = build_order1_singlet_scfg()
        seq = np.array([], dtype=np.int32)
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)
        assert lp < 0  # not weight 1

    def test_single_left_emit(self):
        """Sequence with one L-emitted nucleotide."""
        g = build_order1_singlet_scfg()
        seq = np.array([left_terminal(A)])  # L-emit A
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)

    def test_single_right_emit(self):
        """Sequence with one R-emitted nucleotide."""
        g = build_order1_singlet_scfg()
        seq = np.array([right_terminal(G)])  # R-emit G
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)

    def test_lr_pair(self):
        """Sequence with one LR basepair (span 2)."""
        g = build_order1_singlet_scfg()
        # LR-emit: left_terminal(A) then right_terminal(U) wrapping epsilon
        seq = np.array([left_terminal(A), right_terminal(U)])
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)

    def test_nested_pairs(self):
        """Nested LR pairs: A(C()G)U."""
        g = build_order1_singlet_scfg()
        seq = np.array([
            left_terminal(A),   # outer left
            left_terminal(C),   # inner left
            right_terminal(G),  # inner right
            right_terminal(U),  # outer right
        ])
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)

    def test_probability_sums_less_than_1(self):
        """Total probability over all sequences of length 2 should be <= 1."""
        g = build_order1_singlet_scfg()
        total = 0.0
        for t1 in range(N_TOTAL_TERMINALS):
            for t2 in range(N_TOTAL_TERMINALS):
                seq = np.array([t1, t2])
                lp = inside_logprob(g, seq)
                if lp > -1e20:
                    total += np.exp(lp)
        assert total <= 1.0 + 1e-10

    def test_cyk_returns_parse(self):
        """CYK should return a valid parse tree."""
        g = build_order1_singlet_scfg()
        seq = np.array([left_terminal(A), right_terminal(U)])
        lp, parse = cyk(g, seq)
        assert np.isfinite(lp)
        assert parse is not None

    def test_longer_sequence_no_blowup(self):
        """Longer sequence should still give finite probability."""
        g = build_order1_singlet_scfg()
        # Build a valid sequence: nested stems with loop
        # A ( G ( C C C ) C ) U
        seq = np.array([
            left_terminal(A),
            left_terminal(G),
            left_terminal(C),
            left_terminal(C),
            left_terminal(C),
            right_terminal(C),
            right_terminal(U),
        ])
        lp = inside_logprob(g, seq)
        assert np.isfinite(lp)


class TestOrder1SCFGCustomWeights:
    def test_custom_weights(self):
        """Custom weights should be used and normalized."""
        weights = {
            ('LR', 0, A, U): 10.0,  # Strongly prefer AU pairs from Start
        }
        g = build_order1_singlet_scfg(weights=weights)
        # Verify the AU pair from Start has higher weight than others
        idx = singlet_scfg_rule_index(g)
        au_prod = g.productions[idx[('LR', 0, A, U)]]
        cc_prod = g.productions[idx[('LR', 0, C, C)]]
        assert au_prod.weight > cc_prod.weight

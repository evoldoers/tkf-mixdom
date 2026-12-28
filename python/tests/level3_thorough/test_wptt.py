"""Tests for the Weighted Parse-tree Pair Transducer (WPTT)."""

import numpy as np
import pytest
from tkfmixdom.jax.distill.wptt import (
    build_wptt_transducer, wptt_state_index, decode_wptt_state,
    is_ready_state, wptt_state_name, wptt_rule_counts,
    N_WPTT_STATES, IDX_START, ALN_M, ALN_I, ALN_D, ALN_V, ALN_W,
    N_ALN, N_WPTT_TERMINALS,
)
from tkfmixdom.jax.core.rna import N_CONTEXT, CTX_NN, CTX_AU
from tkfmixdom.jax.models.rna_grammar import N_TOTAL_TERMINALS


class TestWPTTStateSpace:
    def test_state_count(self):
        assert N_WPTT_STATES == 246  # 1 + 5*7*7

    def test_state_index_bijective(self):
        """All state indices should be unique and in range."""
        indices = set()
        indices.add(IDX_START)
        for aln in range(N_ALN):
            for in_ctx in range(N_CONTEXT):
                for out_ctx in range(N_CONTEXT):
                    idx = wptt_state_index(aln, in_ctx, out_ctx)
                    assert idx not in indices, f"Duplicate index {idx}"
                    assert 0 < idx < N_WPTT_STATES
                    indices.add(idx)
        assert len(indices) == N_WPTT_STATES

    def test_decode_roundtrip(self):
        """Encoding then decoding should roundtrip."""
        for aln in range(N_ALN):
            for in_ctx in range(N_CONTEXT):
                for out_ctx in range(N_CONTEXT):
                    idx = wptt_state_index(aln, in_ctx, out_ctx)
                    a2, i2, o2 = decode_wptt_state(idx)
                    assert (a2, i2, o2) == (aln, in_ctx, out_ctx)

    def test_decode_start(self):
        assert decode_wptt_state(IDX_START) is None

    def test_state_names_unique(self):
        wptt = build_wptt_transducer()
        assert len(set(wptt.state_names)) == N_WPTT_STATES


class TestWPTTReadyStates:
    def test_start_is_ready(self):
        assert is_ready_state(IDX_START)

    def test_ready_states_v(self):
        """V-alignment states (post-M/I) should be ready."""
        for in_ctx in range(N_CONTEXT):
            for out_ctx in range(N_CONTEXT):
                idx = wptt_state_index(ALN_V, in_ctx, out_ctx)
                assert is_ready_state(idx)

    def test_ready_states_w(self):
        """W-alignment states (post-D) should be ready."""
        for in_ctx in range(N_CONTEXT):
            for out_ctx in range(N_CONTEXT):
                idx = wptt_state_index(ALN_W, in_ctx, out_ctx)
                assert is_ready_state(idx)

    def test_non_ready_states(self):
        """M, I, D states should not be ready."""
        for aln in [ALN_M, ALN_I, ALN_D]:
            for in_ctx in range(N_CONTEXT):
                for out_ctx in range(N_CONTEXT):
                    idx = wptt_state_index(aln, in_ctx, out_ctx)
                    assert not is_ready_state(idx)

    def test_ready_state_count(self):
        wptt = build_wptt_transducer()
        n_ready = len(wptt.ready_states())
        # Start + 7*7 V-states + 7*7 W-states = 99
        assert n_ready == 1 + 2 * N_CONTEXT * N_CONTEXT


class TestWPTTRules:
    def test_build_succeeds(self):
        wptt = build_wptt_transducer()
        assert wptt.n_states == N_WPTT_STATES
        assert len(wptt.rules) > 0

    def test_rule_types(self):
        """All expected rule types should be present."""
        wptt = build_wptt_transducer()
        counts = wptt_rule_counts(wptt)
        assert 'match' in counts
        assert 'insert' in counts
        assert 'delete' in counts
        assert 'ready' in counts
        assert 'bifurcation' in counts
        assert 'epsilon' in counts

    def test_ready_state_rule_constraints(self):
        """Ready states should only have match, delete, bifurcation, epsilon rules."""
        wptt = build_wptt_transducer()
        ready = wptt.ready_states()
        for src in ready:
            for r in wptt.rules_for(src):
                assert r.rule_type in ('match', 'delete', 'bifurcation', 'epsilon'), \
                    f"Ready state {src} has rule type {r.rule_type}"

    def test_non_ready_state_rule_constraints(self):
        """Non-ready states should only have insert and ready rules."""
        wptt = build_wptt_transducer()
        ready = wptt.ready_states()
        for src in range(N_WPTT_STATES):
            if src in ready:
                continue
            for r in wptt.rules_for(src):
                assert r.rule_type in ('insert', 'ready'), \
                    f"Non-ready state {src} has rule type {r.rule_type}"

    def test_weights_normalize(self):
        """Weights from each source state should sum to 1."""
        wptt = build_wptt_transducer()
        for src in range(N_WPTT_STATES):
            rules = wptt.rules_for(src)
            if not rules:
                continue
            total = sum(r.weight for r in rules)
            assert total == pytest.approx(1.0, abs=1e-10), \
                f"State {src} ({wptt.state_names[src]}): weights sum to {total}"

    def test_match_preserves_emit_type(self):
        """Match rules should pair input/output tokens of the same emit type."""
        wptt = build_wptt_transducer()
        from tkfmixdom.jax.models.rna_grammar import decode_terminal
        for r in wptt.rules:
            if r.rule_type == 'match':
                in_type, _ = decode_terminal(r.input_token)
                out_type, _ = decode_terminal(r.output_token)
                assert in_type == out_type, \
                    f"Match rule has mismatched types: {in_type} vs {out_type}"

    def test_rule_count_ballpark(self):
        """Rule count should be in the right ballpark (~60K)."""
        wptt = build_wptt_transducer()
        n = len(wptt.rules)
        # Ready states: 50 states * (288 match + 24 delete + 1 bif + 1 eps) = ~15700
        # Non-ready states: 147 states * (24 insert + 1 ready) = ~3675
        # Total ~19000-20000 (the 60K estimate in the doc assumed more match combos)
        assert n > 10000
        assert n < 100000

    def test_match_destination_is_M(self):
        """Match rules should go to M-alignment states."""
        wptt = build_wptt_transducer()
        for r in wptt.rules:
            if r.rule_type == 'match':
                info = decode_wptt_state(r.dst)
                assert info[0] == ALN_M

    def test_insert_destination_is_I(self):
        """Insert rules should go to I-alignment states."""
        wptt = build_wptt_transducer()
        for r in wptt.rules:
            if r.rule_type == 'insert':
                info = decode_wptt_state(r.dst)
                assert info[0] == ALN_I

    def test_delete_destination_is_D(self):
        """Delete rules should go to D-alignment states."""
        wptt = build_wptt_transducer()
        for r in wptt.rules:
            if r.rule_type == 'delete':
                info = decode_wptt_state(r.dst)
                assert info[0] == ALN_D

    def test_ready_destination_is_V_or_W(self):
        """Ready rules should go to V (post-M/I) or W (post-D) states."""
        wptt = build_wptt_transducer()
        for r in wptt.rules:
            if r.rule_type == 'ready':
                src_info = decode_wptt_state(r.src)
                dst_info = decode_wptt_state(r.dst)
                src_aln = src_info[0]
                if src_aln in (ALN_M, ALN_I):
                    assert dst_info[0] == ALN_V, \
                        f"M/I state {r.src} should go to V, got {dst_info}"
                elif src_aln == ALN_D:
                    assert dst_info[0] == ALN_W, \
                        f"D state {r.src} should go to W, got {dst_info}"

    def test_bifurcation_goes_to_start(self):
        """Bifurcation rules should send both children to Start."""
        wptt = build_wptt_transducer()
        for r in wptt.rules:
            if r.rule_type == 'bifurcation':
                assert r.dst_left == IDX_START
                assert r.dst_right == IDX_START

    def test_context_update_on_match(self):
        """Match with LR AU input and LR CG output should update contexts."""
        wptt = build_wptt_transducer()
        from tkfmixdom.jax.models.rna_grammar import pair_terminal
        from tkfmixdom.jax.core.rna import CTX_AU, CTX_CG
        A, U, C, G = 0, 3, 1, 2
        in_tok = pair_terminal(A, U)  # AU pair -> CTX_AU
        out_tok = pair_terminal(C, G)  # CG pair -> CTX_CG
        # Find a match rule from Start with these tokens
        for r in wptt.rules_for(IDX_START):
            if (r.rule_type == 'match' and
                    r.input_token == in_tok and r.output_token == out_tok):
                info = decode_wptt_state(r.dst)
                assert info[0] == ALN_M
                assert info[1] == CTX_AU   # input context
                assert info[2] == CTX_CG   # output context
                break
        else:
            pytest.fail("Expected match rule not found")

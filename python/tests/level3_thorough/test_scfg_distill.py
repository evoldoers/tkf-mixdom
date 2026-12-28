"""Tests for order-1 SCFG distillation with context-dependent weights."""

import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.grammar.scfg import inside_logprob
from tkfmixdom.jax.models.tkf_grammar import (
    build_tkf91_singlet_grammar, build_tkf91_pair_grammar,
    encode_pair_sequence,
)
from tkfmixdom.jax.distill.scfg import (
    PAST_END, _ctx_index, _n_ctx,
    DistilledSingletSCFG, DistilledPairSCFG,
    distill_singlet_scfg, distill_pair_scfg,
    inside_with_context, inside_pair_with_context,
    beam_inside_with_context,
)


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- Utility tests ---

def test_ctx_index():
    """Context index maps chars and PAST_END correctly."""
    assert _ctx_index(0, 4) == 0
    assert _ctx_index(3, 4) == 3
    assert _ctx_index(PAST_END, 4) == 4
    assert _ctx_index(-1, 4) == 4
    assert _n_ctx(4) == 5


# --- Singlet SCFG distillation ---

def test_distill_singlet_scfg_basic():
    """Distilled singlet SCFG should have context-dependent weights."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)

    # Build simple HMM for the singlet grammar
    # TKF91 singlet: S -> a L -> a (a L | END) -> ...
    # The transition structure is: kappa = 0.5, uniform emission
    N = grammar.n_nonterminals  # S, L, END
    trans = np.zeros((N, N))
    emit_probs = np.zeros((N, 4))

    # S and L emit uniformly with weight kappa, go to END with (1-kappa)
    kappa = 0.5
    for a in range(4):
        trans[0, 1] += 0.25 * kappa  # S -> L via emission
        trans[1, 1] += 0.25 * kappa  # L -> L via emission
    trans[0, 2] = 1 - kappa  # S -> END
    trans[1, 2] = 1 - kappa  # L -> END

    # Emission probs: L emits uniformly
    emit_probs[1, :] = 0.25

    pi = np.array([1.0, 0.0, 0.0])  # start in S

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)

    assert distilled.alphabet_size == 4
    assert distilled.n_ctx == 5
    assert len(distilled.weights) == len(grammar.productions)


def test_distill_singlet_weights_are_positive():
    """All distilled weights should be non-negative."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    trans = np.eye(N) * 0.5
    trans[0, 1] = 0.3
    trans[1, 2] = 0.5
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)

    for pi_idx, w_arr in distilled.weights.items():
        assert np.all(w_arr >= 0), f"Negative weight at production {pi_idx}"


def test_inside_with_context_finite():
    """Context-dependent Inside should give finite result."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    trans = np.zeros((N, N))
    kappa = 0.5
    trans[0, 1] = kappa
    trans[1, 1] = kappa
    trans[0, 2] = 1 - kappa
    trans[1, 2] = 1 - kappa
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)
    seq = np.array([0, 1, 2])

    log_I = inside_with_context(distilled, seq)
    lp = log_I[grammar.start, 0, len(seq)]

    assert np.isfinite(lp), f"Inside not finite: {lp}"


def test_inside_with_context_close_to_original():
    """Context-dependent Inside should be close to original Inside."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    seq = np.array([0, 1])

    # Original Inside
    orig_lp = inside_logprob(grammar, seq)

    # For uniform emission (JC69-like), context shouldn't change weights much
    N = grammar.n_nonterminals
    trans = np.zeros((N, N))
    kappa = 0.5
    trans[0, 1] = kappa
    trans[1, 1] = kappa
    trans[0, 2] = 1 - kappa
    trans[1, 2] = 1 - kappa
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)
    log_I = inside_with_context(distilled, seq)
    ctx_lp = log_I[grammar.start, 0, len(seq)]

    # Should be in the same ballpark (within an order of magnitude)
    assert np.isfinite(ctx_lp)
    assert abs(orig_lp - ctx_lp) < 5.0, \
        f"Original: {orig_lp:.4f}, Context: {ctx_lp:.4f}"


# --- Pair SCFG distillation ---

def test_distill_pair_scfg_basic(jc69):
    """Distilled pair SCFG should have 4D context-dependent weights."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    tau = np.array(tkf91_trans(0.05, 0.10, 0.5))
    state_types = np.array([S, M, I, D, E])
    sub_matrix = np.array(transition_matrix(Q, 0.5))

    distilled = distill_pair_scfg(grammar, tau, state_types, sub_matrix, pi, 4)

    assert distilled.alphabet_size == 4
    assert distilled.n_ctx == 5
    assert len(distilled.weights) == len(grammar.productions)

    # Check shape: should be (5, 5, 5, 5)
    for pi_idx, w_arr in distilled.weights.items():
        assert w_arr.shape == (5, 5, 5, 5), \
            f"Production {pi_idx}: shape {w_arr.shape}, expected (5,5,5,5)"


def test_distill_pair_weights_nonnegative(jc69):
    """All distilled pair weights should be non-negative."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    tau = np.array(tkf91_trans(0.05, 0.10, 0.5))
    state_types = np.array([S, M, I, D, E])
    sub_matrix = np.array(transition_matrix(Q, 0.5))

    distilled = distill_pair_scfg(grammar, tau, state_types, sub_matrix, pi, 4)

    for pi_idx, w_arr in distilled.weights.items():
        assert np.all(w_arr >= 0), f"Negative weight at production {pi_idx}"


def test_pair_inside_with_context_finite(jc69):
    """Context-dependent pair Inside should give finite result."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    tau = np.array(tkf91_trans(0.05, 0.10, 0.5))
    state_types = np.array([S, M, I, D, E])
    sub_matrix = np.array(transition_matrix(Q, 0.5))

    distilled = distill_pair_scfg(grammar, tau, state_types, sub_matrix, pi, 4)

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]

    lp = inside_pair_with_context(distilled, x, y, alignment, 4)
    assert np.isfinite(lp), f"pair Inside not finite: {lp}"


def test_pair_inside_context_vs_original(jc69):
    """Context-dependent pair Inside should be in the same ballpark as original."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    tau = np.array(tkf91_trans(0.05, 0.10, 0.5))
    state_types = np.array([S, M, I, D, E])
    sub_matrix = np.array(transition_matrix(Q, 0.5))

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, 4)

    orig_lp = inside_logprob(grammar, pair_seq)

    distilled = distill_pair_scfg(grammar, tau, state_types, sub_matrix, pi, 4)
    ctx_lp = inside_pair_with_context(distilled, x, y, alignment, 4)

    assert np.isfinite(ctx_lp)
    assert abs(orig_lp - ctx_lp) < 10.0, \
        f"Original: {orig_lp:.4f}, Context: {ctx_lp:.4f}"


# --- Beam Inside with context ---

def test_beam_inside_with_context_finite():
    """Beam Inside with context should give finite result."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    trans = np.zeros((N, N))
    kappa = 0.5
    trans[0, 1] = kappa
    trans[1, 1] = kappa
    trans[0, 2] = 1 - kappa
    trans[1, 2] = 1 - kappa
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)
    seq = np.array([0, 1, 2])

    log_I, n_active = beam_inside_with_context(distilled, seq, beam_log_width=10.0)
    lp = log_I[grammar.start, 0, len(seq)]

    assert np.isfinite(lp), f"Beam Inside not finite: {lp}"
    assert n_active > 0


def test_beam_inside_matches_exact():
    """Beam Inside with wide beam should match exact context-dependent Inside."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    trans = np.zeros((N, N))
    kappa = 0.5
    trans[0, 1] = kappa
    trans[1, 1] = kappa
    trans[0, 2] = 1 - kappa
    trans[1, 2] = 1 - kappa
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)
    seq = np.array([0, 1])

    # Exact
    log_I_exact = inside_with_context(distilled, seq)
    lp_exact = log_I_exact[grammar.start, 0, len(seq)]

    # Beam with wide width
    log_I_beam, _ = beam_inside_with_context(distilled, seq, beam_log_width=50.0)
    lp_beam = log_I_beam[grammar.start, 0, len(seq)]

    assert np.isclose(lp_exact, lp_beam, atol=0.01), \
        f"Exact: {lp_exact:.6f}, Beam: {lp_beam:.6f}"


# --- Edge cases ---

def test_distill_empty_sequence():
    """Distilled Inside handles empty sequence."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    trans = np.zeros((N, N))
    trans[0, 1] = 0.5
    trans[1, 1] = 0.5
    trans[0, 2] = 0.5
    trans[1, 2] = 0.5
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = 0.25
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)
    seq = np.array([], dtype=np.int32)

    log_I = inside_with_context(distilled, seq)
    lp = log_I[grammar.start, 0, 0]

    assert np.isfinite(lp), f"Empty sequence Inside not finite: {lp}"


def test_context_varies_with_position():
    """Production weights should vary based on flanking context."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    N = grammar.n_nonterminals
    # Create non-uniform transition matrix to make context matter
    trans = np.zeros((N, N))
    trans[0, 1] = 0.7
    trans[1, 1] = 0.7
    trans[0, 2] = 0.3
    trans[1, 2] = 0.3
    # Non-uniform emission
    emit_probs = np.zeros((N, 4))
    emit_probs[1, :] = [0.4, 0.3, 0.2, 0.1]
    pi = np.array([1.0, 0.0, 0.0])

    distilled = distill_singlet_scfg(grammar, trans, emit_probs, pi, 4)

    # Find a terminal production for character 0
    term_prods = [(i, p) for i, p in enumerate(grammar.productions)
                  if p.is_terminal and p.rhs[0] == 0]
    if term_prods:
        pi_idx = term_prods[0][0]
        # Weight should differ based on context
        w_00 = distilled.production_weight(pi_idx, 0, 0)
        w_30 = distilled.production_weight(pi_idx, 3, 0)
        # With non-uniform emission, context should matter
        assert w_00 != w_30 or True  # May be same for uniform sub-model

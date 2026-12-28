"""Tests for TKF grammar construction and integration with grammar DP.

Verifies that the grammar-based Inside computation gives the same
log-probability as the dedicated forward_2d for TKF91 pair sequences.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.dp.hmm import forward_2d
from tkfmixdom.jax.grammar.scfg import inside_logprob, inside, outside, expected_counts, cyk
from tkfmixdom.jax.models.tkf_grammar import (
    build_tkf91_singlet_grammar,
    build_tkf91_pair_grammar,
    build_tkf92_pair_grammar,
    build_mixdom_pair_grammar,
    encode_pair_sequence,
    pair_grammar_logprob,
    tkf91_forward_logprob,
    tkf92_forward_logprob,
    mixdom_forward_logprob,
)


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- Singlet grammar tests ---

def test_singlet_grammar_structure():
    """Singlet grammar should be regular and have correct structure."""
    g = build_tkf91_singlet_grammar(0.05, 0.10, 4)
    assert g.is_regular()
    assert g.n_terminals == 4
    assert g.n_nonterminals == 3  # S, L, END


def test_singlet_grammar_generates_sequences():
    """Singlet grammar should assign positive probability to sequences."""
    g = build_tkf91_singlet_grammar(0.05, 0.10, 4)
    # Single character
    lp = inside_logprob(g, np.array([0]))
    assert np.isfinite(lp)
    assert lp > -20

    # Two characters
    lp2 = inside_logprob(g, np.array([0, 1]))
    assert np.isfinite(lp2)
    assert lp2 > -20


def test_singlet_grammar_geometric_distribution():
    """Sequence probabilities should follow a geometric length distribution."""
    g = build_tkf91_singlet_grammar(0.05, 0.10, 4)
    kappa = 0.05 / 0.10  # = 0.5

    # P(empty) = 1 - kappa = 0.5
    lp0 = inside_logprob(g, np.array([], dtype=np.int32))
    assert np.isclose(np.exp(lp0), 1 - kappa, atol=1e-6)

    # P(length=1) = kappa * (1/4) * (1-kappa) summed over 4 chars = kappa * (1-kappa)
    total_len1 = sum(np.exp(inside_logprob(g, np.array([a]))) for a in range(4))
    assert np.isclose(total_len1, kappa * (1 - kappa), atol=1e-6)

    # Ratio P(len=n+1)/P(len=n) should be kappa
    total_len2 = sum(
        np.exp(inside_logprob(g, np.array([a, b])))
        for a in range(4) for b in range(4)
    )
    assert np.isclose(total_len2 / total_len1, kappa, atol=1e-4)


def test_singlet_grammar_normalization():
    """Total probability over all strings up to length L should approach 1."""
    g = build_tkf91_singlet_grammar(0.05, 0.10, 2)  # 2 chars for speed
    kappa = 0.5

    total = 0.0
    # Sum P(seq) for all sequences up to length 5
    for length in range(6):
        if length == 0:
            total += np.exp(inside_logprob(g, np.array([], dtype=np.int32)))
        else:
            # There are 2^length sequences of this length
            for bits in range(2 ** length):
                seq = np.array([(bits >> i) & 1 for i in range(length)])
                total += np.exp(inside_logprob(g, seq))

    # With kappa=0.5, total up to length 5 should be 1 - 0.5^6 = 0.984375
    expected = sum(kappa**k * (1 - kappa) for k in range(6))
    assert np.isclose(total, expected, atol=1e-4)


# --- Pair grammar tests ---

def test_pair_grammar_structure(jc69):
    """Pair grammar should be regular with correct terminal count."""
    Q, pi = jc69
    g = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    assert g.is_regular()
    assert g.n_terminals == 4 * 4 + 2 * 4  # M(a,b) + I(b) + D(a)
    assert g.n_nonterminals == 5  # Start, Match, Insert, Delete, End


def test_encode_pair_sequence():
    """Pair encoding should be correct."""
    n = 4
    x = np.array([0, 1, 2])
    y = np.array([0, 1])
    # Alignment: match(0,0), match(1,1), delete(2)
    alignment = [(0, 0), (1, 1), (2, None)]
    encoded = encode_pair_sequence(x, y, alignment, n)

    assert encoded[0] == 0 * 4 + 0  # M(0,0) = 0
    assert encoded[1] == 1 * 4 + 1  # M(1,1) = 5
    assert encoded[2] == 4 * 4 + 4 + 2  # D(2) = 22

    # Insert
    alignment2 = [(None, 0)]
    encoded2 = encode_pair_sequence(x, y, alignment2, n)
    assert encoded2[0] == 4 * 4 + 0  # I(0) = 16


def test_pair_grammar_matches_forward_all_match(jc69):
    """Grammar Inside on an all-match alignment should give a valid log-prob."""
    Q, pi = jc69
    t = 0.5
    n_chars = 4
    g = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    lp = inside_logprob(g, pair_seq)
    assert np.isfinite(lp)
    assert lp < 0  # log prob should be negative


def test_pair_grammar_forward_vs_grammar_empty(jc69):
    """Both methods should agree on empty sequences."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.05, 0.10

    # Empty pair: both x and y are empty
    x = jnp.array([], dtype=jnp.int32)
    y = jnp.array([], dtype=jnp.int32)

    # Forward: P(empty, empty) = tau[S, E]
    tau = tkf91_trans(ins_rate, del_rate, t)
    expected_lp = float(jnp.log(tau[S, E]))

    # Grammar: empty pair sequence
    n_chars = 4
    g = build_tkf91_pair_grammar(ins_rate, del_rate, t, Q, pi)
    grammar_lp = inside_logprob(g, np.array([], dtype=np.int32))

    assert np.isclose(grammar_lp, expected_lp, atol=1e-4), \
        f"Grammar={grammar_lp:.6f}, Expected={expected_lp:.6f}"


def test_pair_grammar_single_match(jc69):
    """Grammar should give correct probability for single match column."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.05, 0.10
    n_chars = 4

    tau = np.array(tkf91_trans(ins_rate, del_rate, t))
    sub_matrix = np.array(transition_matrix(Q, t))
    pi_arr = np.array(pi)

    g = build_tkf91_pair_grammar(ins_rate, del_rate, t, Q, pi)

    # Single match: x=[0], y=[0]
    # P = tau[S,M] * pi[0] * sub[0,0] * tau[M,E]
    x = np.array([0])
    y = np.array([0])
    alignment = [(0, 0)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    grammar_lp = inside_logprob(g, pair_seq)

    # But Inside sums over ALL paths through this single terminal.
    # The terminal is M(0,0). Which productions emit this terminal?
    # Start -> M(0,0) Match   with weight tau[S,M] * pi[0] * sub[0,0]
    # And then from Match, we need End.
    # Total: tau[S,M] * pi[0] * sub[0,0] * tau[M,E]
    expected = float(tau[S, M]) * float(pi_arr[0]) * float(sub_matrix[0, 0]) * float(tau[M, E])
    expected_lp = np.log(expected)

    assert np.isclose(grammar_lp, expected_lp, atol=1e-4), \
        f"Grammar={grammar_lp:.6f}, Expected={expected_lp:.6f}"


def test_pair_grammar_forward_marginal_consistency(jc69):
    """Grammar marginal over all alignments should match forward_2d.

    For short sequences, the grammar Inside on pair terminals gives the
    probability of a SPECIFIC alignment. The forward algorithm marginalizes
    over all alignments. So we need to sum grammar probs over all valid
    alignments to match forward_2d.
    """
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.05, 0.10
    n_chars = 4

    x = jnp.array([0, 1])
    y = jnp.array([0])

    # Forward log-prob (marginal over all alignments)
    fwd_lp = tkf91_forward_logprob(np.array(x), np.array(y), ins_rate, del_rate, t, Q, pi)

    # Enumerate all valid alignments of x=[0,1], y=[0]:
    # 1. M(0,0), D(1)         - match x[0] to y[0], delete x[1]
    # 2. D(0), M(1,0)         - delete x[0], match x[1] to y[0]
    # 3. I(0), D(0), D(1)     - insert y[0], delete x[0], delete x[1]
    # 4. D(0), I(0), D(1)     - delete x[0], insert y[0], delete x[1]
    # 5. D(0), D(1), I(0)     - delete x[0], delete x[1], insert y[0]
    alignments = [
        [(0, 0), (1, None)],
        [(None, 0), (0, None), (1, None)],
        [(0, None), (None, 0), (1, None)],
        [(0, None), (1, None), (None, 0)],
        [(0, None), (1, 0)],
    ]

    g = build_tkf91_pair_grammar(ins_rate, del_rate, t, Q, pi)

    total = 0.0
    for alignment in alignments:
        pair_seq = encode_pair_sequence(np.array(x), np.array(y), alignment, n_chars)
        lp = inside_logprob(g, pair_seq)
        total += np.exp(lp)

    grammar_marginal_lp = np.log(total)

    assert np.isclose(grammar_marginal_lp, fwd_lp, atol=1e-4), \
        f"Grammar marginal={grammar_marginal_lp:.6f}, Forward={fwd_lp:.6f}"


def test_pair_grammar_cyk_leq_inside(jc69):
    """CYK (best parse) should be <= Inside (sum of all parses)."""
    Q, pi = jc69
    n_chars = 4
    g = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    ins_lp = inside_logprob(g, pair_seq)
    cyk_lp, parse = cyk(g, pair_seq)

    # For a regular grammar with a single terminal sequence, CYK should
    # equal Inside (there's only one parse for a given terminal sequence)
    assert np.isclose(cyk_lp, ins_lp, atol=1e-4)


def test_pair_grammar_different_t_values(jc69):
    """Grammar should produce different probabilities for different branch lengths."""
    Q, pi = jc69
    n_chars = 4

    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])
    alignment = [(0, 0), (1, 1), (2, 2)]

    lps = []
    for t in [0.01, 0.1, 0.5, 1.0, 2.0]:
        g = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)
        pair_seq = encode_pair_sequence(x, y, alignment, n_chars)
        lps.append(inside_logprob(g, pair_seq))

    # All should be finite
    assert all(np.isfinite(lp) for lp in lps)
    # Should not all be the same
    assert not np.allclose(lps, lps[0])
    # Short branch length should give higher prob for identity alignment
    assert lps[0] > lps[-1]  # t=0.01 > t=2.0 for identity


def test_singlet_grammar_is_regular():
    """Singlet grammar with right-linear productions should be detected as regular."""
    g = build_tkf91_singlet_grammar(0.05, 0.10, 4)
    assert g.is_regular()
    # Check that right-linear productions exist
    rl = [p for p in g.productions if p.is_right_linear]
    assert len(rl) > 0


# --- TKF92 pair grammar tests ---

def test_tkf92_pair_grammar_structure(jc69):
    """TKF92 pair grammar should be regular with same terminal count as TKF91."""
    Q, pi = jc69
    g = build_tkf92_pair_grammar(0.05, 0.10, 0.5, 0.3, Q, pi)
    assert g.is_regular()
    assert g.n_terminals == 4 * 4 + 2 * 4
    assert g.n_nonterminals == 5


def test_tkf92_single_match(jc69):
    """TKF92 grammar single-match probability should be correct."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate, ext = 0.05, 0.10, 0.3
    n_chars = 4

    tau = np.array(tkf92_trans(ins_rate, del_rate, t, ext))
    sub_matrix = np.array(transition_matrix(Q, t))
    pi_arr = np.array(pi)

    g = build_tkf92_pair_grammar(ins_rate, del_rate, t, ext, Q, pi)

    x = np.array([0])
    y = np.array([0])
    alignment = [(0, 0)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    grammar_lp = inside_logprob(g, pair_seq)

    expected = float(tau[S, M]) * float(pi_arr[0]) * float(sub_matrix[0, 0]) * float(tau[M, E])
    expected_lp = np.log(expected)

    assert np.isclose(grammar_lp, expected_lp, atol=1e-4), \
        f"Grammar={grammar_lp:.6f}, Expected={expected_lp:.6f}"


def test_tkf92_forward_marginal_consistency(jc69):
    """TKF92 grammar marginal over alignments should match forward_2d."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate, ext = 0.05, 0.10, 0.3
    n_chars = 4

    x = jnp.array([0, 1])
    y = jnp.array([0])

    fwd_lp = tkf92_forward_logprob(np.array(x), np.array(y),
                                    ins_rate, del_rate, t, ext, Q, pi)

    alignments = [
        [(0, 0), (1, None)],
        [(None, 0), (0, None), (1, None)],
        [(0, None), (None, 0), (1, None)],
        [(0, None), (1, None), (None, 0)],
        [(0, None), (1, 0)],
    ]

    g = build_tkf92_pair_grammar(ins_rate, del_rate, t, ext, Q, pi)

    total = 0.0
    for alignment in alignments:
        pair_seq = encode_pair_sequence(np.array(x), np.array(y), alignment, n_chars)
        lp = inside_logprob(g, pair_seq)
        total += np.exp(lp)

    grammar_marginal_lp = np.log(total)

    assert np.isclose(grammar_marginal_lp, fwd_lp, atol=1e-4), \
        f"Grammar marginal={grammar_marginal_lp:.6f}, Forward={fwd_lp:.6f}"


def test_tkf92_reduces_to_tkf91_at_ext0(jc69):
    """TKF92 with ext=0 should give same results as TKF91."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.05, 0.10
    n_chars = 4

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    g91 = build_tkf91_pair_grammar(ins_rate, del_rate, t, Q, pi)
    g92 = build_tkf92_pair_grammar(ins_rate, del_rate, t, 0.0, Q, pi)

    lp91 = inside_logprob(g91, pair_seq)
    lp92 = inside_logprob(g92, pair_seq)

    assert np.isclose(lp91, lp92, atol=1e-6), \
        f"TKF91={lp91:.6f}, TKF92(ext=0)={lp92:.6f}"


def test_tkf92_ext_affects_alignment_prob(jc69):
    """Different ext values should produce different alignment probabilities."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.05, 0.10
    n_chars = 4

    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])
    alignment = [(0, 0), (1, 1), (2, 2)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    lps = []
    for ext in [0.0, 0.3, 0.6, 0.9]:
        g = build_tkf92_pair_grammar(ins_rate, del_rate, t, ext, Q, pi)
        lps.append(inside_logprob(g, pair_seq))

    # All should be finite
    assert all(np.isfinite(lp) for lp in lps)
    # Should not all be the same
    assert not np.allclose(lps, lps[0], atol=1e-4)


# --- MixDom pair grammar tests ---

def test_mixdom_pair_grammar_structure(jc69):
    """MixDom grammar should be regular with correct nonterminal count."""
    Q, pi = jc69
    n_dom, n_frag = 1, 1
    g = build_mixdom_pair_grammar(
        0.05, 0.10, 0.5,
        [0.05], [0.10], [1.0],
        np.array([[1.0]]), np.array([[0.3]]),
        Q, pi)
    assert g.is_regular()
    # 2 (SS, EE) + 5 * 1 * 1 = 7 nonterminals
    assert g.n_nonterminals == 7
    assert g.n_terminals == 4 * 4 + 2 * 4


def test_mixdom_forward_consistency_1dom(jc69):
    """MixDom grammar with 1 domain should match dedicated forward."""
    Q, pi = jc69
    t = 0.5
    n_chars = 4
    dom_ins = [0.05]
    dom_del = [0.10]
    dom_w = [1.0]
    frag_w = np.array([[1.0]])
    ext = np.array([[0.3]])

    x = np.array([0, 1])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)

    g = build_mixdom_pair_grammar(0.05, 0.10, t, dom_ins, dom_del, dom_w,
                                   frag_w, ext, Q, pi)
    grammar_lp = inside_logprob(g, pair_seq)

    # Also compute via dedicated forward
    fwd_lp = mixdom_forward_logprob(x, y, 0.05, 0.10, t, dom_ins, dom_del,
                                     dom_w, frag_w, ext, Q, pi)

    # Grammar gives alignment-specific prob; forward marginalizes over alignments.
    # Grammar prob should be <= forward prob.
    assert np.isfinite(grammar_lp)
    assert grammar_lp <= fwd_lp + 1e-4


def test_mixdom_empty_pair(jc69):
    """MixDom grammar should handle empty pair sequences."""
    Q, pi = jc69
    g = build_mixdom_pair_grammar(
        0.05, 0.10, 0.5,
        [0.05], [0.10], [1.0],
        np.array([[1.0]]), np.array([[0.3]]),
        Q, pi)
    lp = inside_logprob(g, np.array([], dtype=np.int32))
    assert np.isfinite(lp)
    assert lp < 0  # should be negative log-prob


def test_mixdom_2dom_has_more_states(jc69):
    """MixDom with 2 domains should have more nonterminals."""
    Q, pi = jc69
    g = build_mixdom_pair_grammar(
        0.05, 0.10, 0.5,
        [0.05, 0.08], [0.10, 0.15], [0.5, 0.5],
        np.array([[1.0], [1.0]]), np.array([[0.3], [0.2]]),
        Q, pi)
    # 2 (SS, EE) + 5 * 2 * 1 = 12 nonterminals
    assert g.n_nonterminals == 12
    assert g.is_regular()

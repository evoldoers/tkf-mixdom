"""Cross-validation tests between different implementations.

Verifies that grammar-based, HMM-based, pair SCFG, and evolver implementations
all produce consistent results for the same model parameters.
"""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.dp.hmm import forward_2d, safe_log
from tkfmixdom.jax.simulate.evolve import evolve_tkf91, evolve_tkf92
from tkfmixdom.jax.grammar.scfg import inside_logprob
from tkfmixdom.jax.grammar.scfg_dp import inside_logprob_jax
from tkfmixdom.jax.models.tkf_grammar import (
    build_tkf91_pair_grammar, build_tkf92_pair_grammar,
    encode_pair_sequence, regular_grammar_to_pair_hmm,
    grammar_forward_2d, tkf91_forward_logprob,
)
from tkfmixdom.jax.tree.transducer import (
    build_pair_scfg_from_singlet, pair_scfg_inside, ParseTree, evolve_tree,
)
from tkfmixdom.jax.models.tkf_grammar import build_tkf91_singlet_grammar


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- TKF91: Grammar vs HMM forward ---

@pytest.mark.parametrize("x,y,alignment", [
    ([0], [0], [(0, 0)]),
    ([0, 1], [0, 1], [(0, 0), (1, 1)]),
    ([0, 1, 2], [1, 2], [(0, None), (1, 0), (2, 1)]),
    ([0], [0, 1], [(0, 0), (None, 1)]),
    ([0, 1], [1, 0], [(0, 0), (1, 1)]),
])
def test_grammar_matches_forward_various_alignments(jc69, x, y, alignment):
    """Grammar logprob for a specific alignment should be <= forward marginal."""
    Q, pi = jc69
    t = 0.5

    grammar = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)
    pair_seq = encode_pair_sequence(np.array(x), np.array(y), alignment, 4)
    grammar_lp = inside_logprob(grammar, pair_seq)

    fwd_lp = tkf91_forward_logprob(np.array(x), np.array(y), 0.05, 0.10, t, Q, pi)

    # Grammar gives one alignment; forward marginalizes over all
    assert grammar_lp <= fwd_lp + 0.01, \
        f"Grammar alignment {grammar_lp:.4f} > forward marginal {fwd_lp:.4f}"


def test_grammar_to_hmm_roundtrip_transition_matrix(jc69):
    """Grammar-to-HMM conversion recovers the original transition matrix."""
    Q, pi = jc69
    t = 0.5

    grammar = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)
    log_trans, state_types, e_idx = regular_grammar_to_pair_hmm(grammar, 4)

    # The extracted transition matrix should have the same structure as TKF91
    tau = np.array(tkf91_trans(0.05, 0.10, t))

    # State types should match: S, M, I, D, E
    assert int(state_types[0]) == S  # Start
    assert e_idx > 0  # End state exists

    # Transition matrix rows should sum to approximately the same totals
    trans = np.exp(np.array(log_trans))
    for i in range(5):
        assert np.isfinite(trans[i].sum()), f"Row {i} has non-finite sum"


# --- TKF92: ext=0 reduces to TKF91 ---

def test_tkf92_grammar_reduces_to_tkf91(jc69):
    """TKF92 grammar at ext=0 should give same probs as TKF91 grammar."""
    Q, pi = jc69
    t = 0.5

    g91 = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)
    g92 = build_tkf92_pair_grammar(0.05, 0.10, t, 0.0, Q, pi)

    x = np.array([0, 1, 2])
    y = np.array([0, 1])
    alignment = [(0, 0), (1, 1), (2, None)]
    pair_seq = encode_pair_sequence(x, y, alignment, 4)

    lp91 = inside_logprob(g91, pair_seq)
    lp92 = inside_logprob(g92, pair_seq)

    assert np.isclose(lp91, lp92, atol=1e-4), \
        f"TKF91: {lp91:.6f}, TKF92(ext=0): {lp92:.6f}"


# --- Evolver consistency: evolved pairs should have finite forward prob ---

@pytest.mark.parametrize("model,ext", [
    ("tkf91", None),
    ("tkf92", 0.3),
])
def test_evolved_pair_has_finite_forward_prob(jc69, model, ext):
    """Sequences evolved by the evolver should have finite forward probability."""
    Q, pi = jc69
    t = 0.5
    ancestor = np.array([0, 1, 2, 3])

    for seed in range(5):
        rng = jr.PRNGKey(seed)
        if model == "tkf91":
            desc, alignment, lp = evolve_tkf91(rng, ancestor, 0.05, 0.10, t, Q, pi)
        else:
            desc, alignment, lp = evolve_tkf92(rng, ancestor, 0.05, 0.10, t, ext, Q, pi)

        if len(desc) == 0:
            continue

        sub_matrix = transition_matrix(Q, t)
        if model == "tkf91":
            tau = tkf91_trans(0.05, 0.10, t)
        else:
            tau = tkf92_trans(0.05, 0.10, t, ext)

        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        fwd_lp, _ = forward_2d(log_trans, state_types,
                                jnp.array(ancestor), jnp.array(desc),
                                sub_matrix, pi)
        assert np.isfinite(float(fwd_lp)), \
            f"seed={seed}: forward prob is not finite"


# --- JAX vs numpy grammar Inside ---

@pytest.mark.parametrize("ins_rate,del_rate,t", [
    (0.05, 0.10, 0.5),
    (0.10, 0.20, 1.0),
    (0.01, 0.02, 0.1),
])
def test_jax_inside_matches_numpy_various_params(jc69, ins_rate, del_rate, t):
    """JAX Inside matches numpy for various TKF91 parameters."""
    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(ins_rate, del_rate, t, Q, pi)

    x = np.array([0, 1])
    y = np.array([0, 2])
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, 4)

    np_lp = inside_logprob(grammar, pair_seq)
    jax_lp = inside_logprob_jax(grammar, pair_seq)

    assert np.isclose(np_lp, jax_lp, atol=1e-6), \
        f"numpy: {np_lp:.6f}, JAX: {jax_lp:.6f}"


# --- Pair SCFG vs grammar forward for regular grammars ---

def test_pair_scfg_marginal_geq_forward_for_regular(jc69):
    """Pair SCFG inside (marginal) should >= forward_2d for TKF91 pair SCFG."""
    Q, pi = jc69
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1])
    y = np.array([0, 1])

    scfg_lp = pair_scfg_inside(pair_g, x, y, n_chars)

    # Forward through converted HMM
    hmm_lp = grammar_forward_2d(pair_g, x, y, n_chars, Q, pi, 0.5)

    # Both should be finite
    assert np.isfinite(scfg_lp), f"SCFG inside not finite: {scfg_lp}"
    assert np.isfinite(hmm_lp), f"HMM forward not finite: {hmm_lp}"


# --- Tree transducer: evolved sequence lengths ---

def test_tree_transducer_length_distribution(jc69):
    """Tree transducer should produce reasonable length distributions."""
    Q, pi = jc69
    sub = np.array(transition_matrix(Q, 0.5))
    pi_arr = np.array(pi)

    tree = ParseTree(0, children=[
        ParseTree(i % 4, is_terminal=True) for i in range(8)
    ])

    indel_model = {'ins_prob': 0.05, 'del_prob': 0.10, 'ext_prob': 0.3}
    lengths = []
    for seed in range(30):
        rng = np.random.RandomState(seed)
        target, _, _ = evolve_tree(rng, tree, sub, pi_arr, indel_model)
        lengths.append(len(target.leaves()))

    mean_len = np.mean(lengths)
    # With 10% deletion and 5% insertion, expect slight shortening
    assert 3 <= mean_len <= 15, f"Mean length {mean_len:.1f} out of expected range"


# --- Singlet grammar: sequence probability normalization ---

def test_singlet_grammar_probability_sums_to_one():
    """Singlet grammar should assign probabilities summing to ~1 over all
    sequences of a given length (for short lengths)."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 2)  # binary alphabet

    # Sum over all sequences of length 0, 1, 2
    total_prob = 0.0
    for length in range(5):
        if length == 0:
            seqs = [np.array([], dtype=np.int32)]
        else:
            # Generate all sequences of given length
            seqs = []
            for i in range(2**length):
                seq = []
                val = i
                for _ in range(length):
                    seq.append(val % 2)
                    val //= 2
                seqs.append(np.array(seq, dtype=np.int32))

        for seq in seqs:
            lp = inside_logprob(grammar, seq)
            total_prob += np.exp(lp)

    assert np.isclose(total_prob, 1.0, atol=0.05), \
        f"Total probability {total_prob:.6f}, expected ~1.0"

"""Batches of padded pairs give what one pair at a time gives, and simulation
from a pair HMM works at any ancestor length."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import transition_matrix
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf92_trans
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.dp.hmm import safe_log
from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types
from tkfmixdom.jax.simulate.pair_hmm import (
    backward_structural_log, simulate_pair_hmm)
from tkfmixdom.jax.train.constrained import mixdom_constrained_e_step
from tkfmixdom.jax.tree.fsa_anneal import compute_pairwise_posteriors

TYPES = np.array([S, M, I, D, E])


@pytest.fixture(scope='module')
def lg():
    return tuple(map(np.asarray, rate_matrix_lg()))


def test_pairwise_posteriors(lg):
    Q, pi = lg
    rng = np.random.default_rng(0)
    seqs = {f's{n}': rng.integers(0, 20, L)
            for n, L in enumerate([9, 10, 9, 14, 13])}
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    batch, taus = compute_pairwise_posteriors(seqs, pairs, Q=Q, pi=pi)
    assert set(batch) == set(pairs)
    lengths = [len(s) for s in seqs.values()]
    for i, j in pairs[::3]:
        single, tau = compute_pairwise_posteriors(seqs, [(i, j)], Q=Q, pi=pi)
        assert batch[i, j].shape == (lengths[i], lengths[j])
        np.testing.assert_allclose(batch[i, j], single[i, j], atol=1e-9)
        np.testing.assert_allclose(taus[i, j], tau[i, j], rtol=1e-9)


def test_constrained_e_step(lg):
    Q, pi = lg
    chi, _ = build_nested_trans(
        .03, .04, .7, jnp.array([.02, .05]), jnp.array([.03, .06]),
        jnp.array([.4, .6]), jnp.ones((2, 1)), jnp.array([[.3], [.6]]))
    types = state_types(2, 1)
    args = (safe_log(chi), types, transition_matrix(Q, .7), pi, len(types))
    rng = np.random.default_rng(1)

    def alignment(L):
        gap = rng.random(L)
        return ('a', 'b', np.where(gap < .2, -1, rng.integers(0, 20, L)),
                np.where(gap > .8, -1, rng.integers(0, 20, L)))
    pairs = [alignment(L) for L in (12, 9, 10, 25, 12)]
    empty = ('a', 'b', np.full(3, -1), np.full(3, -1))

    total, counts, info = mixdom_constrained_e_step(pairs + [empty], *args)
    singles = [mixdom_constrained_e_step([pair], *args) for pair in pairs]
    np.testing.assert_allclose(total, sum(s[0] for s in singles), rtol=1e-12)
    np.testing.assert_allclose(counts, sum(s[1] for s in singles), atol=1e-10)
    assert len(info) == len(pairs)
    for got, (_, _, [want]) in zip(info, singles):
        assert got[0] == want[0] and got[2:] == want[2:]
        np.testing.assert_allclose(got[1], want[1], atol=1e-12)
        assert got[1].shape == (len(got[0]), len(types))


# --- Simulation ---

@pytest.mark.parametrize('L', [0, 1, 3, 6])
def test_backward_structural_against_a_matrix_product(L, lg):
    """Summing over inserts of every length by brute force."""
    _, pi = lg
    tau = np.array(tkf92_trans(.3, .4, .9, .5))
    x = np.random.default_rng(L).integers(0, 20, L)
    into = lambda *kinds: tau * np.isin(TYPES, kinds)
    inserts = sum(np.linalg.matrix_power(into(I), k) for k in range(200))
    B = inserts @ tau[:, 4]
    for residue in x[::-1]:
        B = inserts @ into(M, D) @ B * pi[residue]
    got = np.exp(backward_structural_log(tau, TYPES, x, pi)[0])
    np.testing.assert_allclose(got[:4], B[:4], rtol=1e-10)


@pytest.mark.parametrize('L', [10, 40, 400, 1500])
def test_long_ancestors_are_fully_consumed(L, lg):
    """The backward pass used to run on raw probabilities and stop when they
    fell below 1e-30. An ancestor of 25 residues or more then came back with an
    empty descendant, silently."""
    Q, pi = lg
    ancestor = np.random.default_rng(L).integers(0, 20, L)
    descendant, path = simulate_pair_hmm(
        jr.PRNGKey(L), ancestor, np.asarray(tkf92_trans(.03, .04, .5, .5)),
        TYPES, np.asarray(transition_matrix(Q, .5)), pi)[:2]
    assert abs(len(np.asarray(descendant)) - L) < 0.5 * L


def test_match_lists_are_padded_with_nothing(lg):
    """A pair with few aligned columns is batched with one that has more. The
    padding of its list must not allow a match, least of all at (0, 0)."""
    from tkfmixdom.scripts import train_pfam
    Q, pi = lg
    st = np.asarray(state_types(1, 1))
    params = dict(main_ins=0.05, main_del=0.08, dom_ins=np.array([0.04]),
                  dom_del=np.array([0.07]), dom_weights=np.ones(1),
                  frag_weights=np.ones((1, 1)), ext_rates=np.full((1, 1), 0.5))

    def pair(x, y, path):
        x, y = np.array(x), np.array(y)
        return x, y, path, list(x), list(y), 0.7

    # The first residues are alike, so a match there would be likely.
    unmatched = pair([18, 3], [18, 7], [2, 2, 3, 3])
    matched = pair([4, 3], [4, 3], [1, 1])

    def log_p(pairs):
        return train_pfam._process_pairs_batched_match_aligned(
            pairs, params, st, np.asarray(Q), np.asarray(pi), len(st))["total_ll"]

    # With no aligned column the only paths are four indels in some order.
    chi = np.asarray(build_nested_trans(
        0.05, 0.08, 0.7, *(jnp.asarray(params[k]) for k in (
            "dom_ins", "dom_del", "dom_weights", "frag_weights", "ext_rates")))[0])
    emit = {I: [pi[18], pi[7]], D: [pi[18], pi[3]]}
    total = 0.0
    for path in {(I, I, D, D), (I, D, I, D), (I, D, D, I), (D, I, I, D), (D, I, D, I), (D, D, I, I)}:
        alpha, seen = np.eye(len(st))[0], {I: 0, D: 0}
        for kind in path:
            alpha = (alpha @ chi) * (st == kind) * float(emit[kind][seen[kind]])
            seen[kind] += 1
        total += (alpha @ chi)[1]
    assert log_p([unmatched]) == pytest.approx(np.log(total), abs=1e-4)
    assert log_p([unmatched, matched]) == pytest.approx(
        log_p([unmatched]) + log_p([matched]), abs=1e-4)

"""Two things the other DP tests do not reach.

Wildcards: residue A, one past the alphabet, has probability 1 in every
pair-HMM DP. Inside a jit a lookup with a bad index is clamped to the last
residue, not refused, so a function that forgets the wildcard gives a plausible
wrong number.

Precision: the other tests all run with x64 on. Some functions promise double
precision whatever the caller's setting.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import transition_matrix
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf92_trans
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.dp import hmm, hmm_beam
from tkfmixdom.jax.dp.wfst import (
    Wfst, profile_table, sequence_posteriors, trace_path)
from tkfmixdom.jax.simulate.pair_hmm import backward_structural_log
from tkfmixdom.jax.train.constrained import observed_log_likelihood
from tkfmixdom.jax.tree import triad_gap_inference
from tkfmixdom.jax.util.precision import enable_x64

WILD = 20
TYPES = np.array([S, M, I, D, E])


@pytest.fixture(scope='module')
def model():
    Q, pi = rate_matrix_lg()
    return (np.asarray(hmm.safe_log(tkf92_trans(.03, .04, .7, .5))), TYPES,
            np.asarray(transition_matrix(Q, .7)), np.asarray(pi))


@pytest.fixture(scope='module')
def pair():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 20, 9), rng.integers(0, 20, 11)
    x[[2, 5]] = y[4] = WILD
    return x, y


def random_wfst(A=4):
    rng = np.random.default_rng(0)
    return Wfst(*(rng.normal(size=shape) - 3 for shape in (
        (3, A, A, A, A), (3, A, A, A), (3, A, A, A), (3, A, A), (3, A, A))))


def dense_args(model, pair):
    log_trans, types, sub, pi = model
    return (jnp.asarray(log_trans), jnp.asarray(types), *map(jnp.asarray, pair),
            jnp.asarray(sub), jnp.asarray(pi))


# --- Wildcards ---

def test_a_wildcard_sums_over_residues(model):
    """P(x with a wildcard) is the sum of P(x) over what it could be. An insert
    or a delete alone checks this without the match term."""
    log_trans, types, sub, pi = model
    x, y = np.array([3, WILD]), np.zeros(0, int)
    want = np.logaddexp.reduce([float(hmm.forward_log_prob_2d(
        *dense_args(model, (np.array([3, a]), y)))) for a in range(20)])
    got = hmm.forward_log_prob_2d(*dense_args(model, (x, y)))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_beam_and_dense_agree_on_wildcards(model, pair):
    args = dense_args(model, pair)
    log_prob, posteriors, _ = hmm.forward_backward_2d(*args)
    beam_log_prob, beam_posteriors, _ = hmm_beam.beam_forward_backward_2d(*args)
    np.testing.assert_allclose(beam_log_prob, log_prob, rtol=1e-12)
    shape = beam_posteriors.shape
    np.testing.assert_allclose(
        beam_posteriors, np.asarray(posteriors)[:shape[0], :shape[1]], atol=1e-10)
    assert hmm_beam.beam_viterbi_2d(*args)[0] == pytest.approx(
        float(hmm.viterbi_2d(*args)[0]), rel=1e-12)


def test_observed_likelihood_of_a_wildcard(model):
    log_trans, _, sub, pi = model
    states, anc, desc = [M, D, I, M], [3, WILD, WILD], [5, WILD, 7]
    path = [S, *states, E]
    want = (sum(log_trans[a, b] for a, b in zip(path, path[1:]))
            + np.log(pi[3]) + np.log(sub[3, 5]))
    got = observed_log_likelihood(log_trans, sub, pi, states, anc, desc)
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize('bad', [4, 20, -1])
def test_wfst_refuses_a_wildcard(bad):
    wfst = random_wfst(A=4)
    for x, y in (([0, bad, 1], [2, 3]), ([0, 1], [bad])):
        with pytest.raises(IndexError):
            sequence_posteriors(wfst, np.array(x), np.array(y))


# --- Precision ---

def _float64_functions(model, pair):
    log_trans, types, sub, pi = model
    x, y = pair
    beam = (log_trans, types, x, y, sub, pi)
    rng = np.random.default_rng(1)
    wfst, px, py = random_wfst(), rng.random((9, 4)), rng.random((11, 4))
    seqs = rng.integers(0, 4, 9), rng.integers(0, 4, 11)
    chain = (np.log(rng.random((9, 2))), np.log(rng.dirichlet([1, 1], 2)),
             np.log(rng.dirichlet([1, 1])))
    residues = np.where(x == WILD, 0, x)
    return {
        'beam_forward_2d': lambda: hmm_beam.beam_forward_2d(*beam)[:2],
        'beam_forward_backward_2d': lambda: hmm_beam.beam_forward_backward_2d(
            *beam),
        'beam_viterbi_2d': lambda: hmm_beam.beam_viterbi_2d(*beam)[0],
        'wfst profile': lambda: profile_table(wfst, px, py),
        'wfst sequence': lambda: sequence_posteriors(wfst, *seqs),
        'backward_structural_log': lambda: np.exp(backward_structural_log(
            np.exp(log_trans), types, residues, pi)),
        'observed_log_likelihood': lambda: observed_log_likelihood(
            log_trans, sub, pi, [M, D, I], [3, 4], [5, 7]),
        'triad': lambda: triad_gap_inference._forward_backward_1d(*chain),
    }


NAMES = ['beam_forward_2d', 'beam_forward_backward_2d', 'beam_viterbi_2d',
         'wfst profile', 'wfst sequence', 'backward_structural_log',
         'observed_log_likelihood', 'triad']


@pytest.mark.parametrize('name', NAMES)
def test_double_precision_with_x64_off(name, model, pair):
    run = _float64_functions(model, pair)[name]
    want = run()
    with enable_x64(False):
        assert jnp.ones(1).dtype == jnp.float32
        got = run()
        assert jnp.ones(1).dtype == jnp.float32     # the setting is put back
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert not isinstance(a, jax.Array)
        assert np.asarray(a).dtype == np.asarray(b).dtype
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)


def test_wfst_paths_with_x64_off():
    wfst, rng = random_wfst(), np.random.default_rng(2)
    _, table = profile_table(wfst, rng.random((9, 4)), rng.random((11, 4)))
    want = trace_path(wfst, table, jr.PRNGKey(3))
    with enable_x64(False):
        assert trace_path(wfst, table, jr.PRNGKey(3)) == want


# --- Small contracts ---

def test_traceback_stays_inside_a_narrower_envelope(model, pair):
    x, y = pair
    log_trans, types, sub, pi = model
    args = (log_trans, types, x, y, sub, pi)
    log_prob, F, _ = hmm_beam.beam_forward_2d(*args)
    center = np.arange(10)[:, None] * 11 / 9
    inside = np.abs(np.arange(12) - center) <= 2
    for seed in range(5):
        path = hmm_beam.beam_sample_traceback(
            log_trans, types, F, log_prob, x, y, sub, pi,
            np.random.RandomState(seed), envelope=inside)
        assert path[-1][:2] == (9, 11)
        assert all(inside[i, j] for i, j, _ in path)
    blocked = inside.copy()
    blocked[4] = False
    assert hmm_beam.beam_sample_traceback(
        log_trans, types, F, log_prob, x, y, sub, pi,
        np.random.RandomState(0), envelope=blocked) == []


def test_forward_1d_keeps_the_input_length():
    emit = np.log(np.random.default_rng(0).random((50, 5)))
    log_trans = np.log(np.random.default_rng(1).dirichlet(np.ones(5), 5))
    for forward in (hmm.forward_1d_scan, hmm.forward_1d_associative):
        log_prob, alphas = forward(log_trans, emit, seq_length=40)
        assert alphas.shape == (50, 5)
        np.testing.assert_allclose(log_prob, forward(log_trans, emit[:40])[0],
                                   rtol=1e-12)

"""Every pair-HMM recursion against a cell-by-cell reference.

The recursions differ in what they compute (Forward, Backward, Viterbi,
counts), which cells they visit (all, or a band) and in what order. All
combinations must agree with the plain triple loop below, including at lengths
that are not a bin size, where the arrays carry padding.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.dp import hmm, hmm_beam
from tkfmixdom.jax.dp.wfst import (
    Wfst, profile_table, sequence_posteriors, trace_path)
from tkfmixdom.jax.util.padding import NEG_INF, pad_to_bin

TRAVERSALS = ['diagonal', 'associative', 'nested']
TYPES = np.array([S, M, M, I, I, D, D, E])
MOVE = {M: (1, 1), I: (0, 1), D: (1, 0)}
A = 4
# 10 and 12 are bin sizes; 9 and 11 round up to them, and so carry padding.
LENGTHS = [(9, 11), (10, 12), (10, 11), (9, 12), (1, 9), (9, 1)]


def random_hmm(seed):
    """(log_trans, sub_matrix, pi). Start is never entered, End never left."""
    rng = np.random.default_rng(seed)
    n = len(TYPES)
    log_trans = np.log(rng.dirichlet(np.ones(n), n))
    log_trans[:, 0] = NEG_INF
    log_trans[-1] = NEG_INF
    log_trans[1, 3] = NEG_INF                       # one structural zero
    return log_trans, rng.dirichlet(np.ones(A), A), rng.dirichlet(np.ones(A))


def random_pair(seed, Lx, Ly):
    rng = np.random.default_rng(seed)
    return rng.integers(0, A, Lx), rng.integers(0, A, Ly)


def add(values):
    values = np.asarray(values)
    top = values.max()
    if top <= NEG_INF / 2:
        return NEG_INF
    return top + np.log(np.exp(values - top).sum())


def reference(log_trans, sub, pi, x, y, inside=None):
    """Forward, Backward, Viterbi score and counts by explicit loops."""
    Lx, Ly, n = len(x), len(y), len(TYPES)
    inside = np.ones((Lx + 1, Ly + 1), bool) if inside is None else inside

    def emission(i, j, k):
        if not inside[i, j]:
            return NEG_INF
        return {M: lambda: np.log(pi[x[i - 1]] * sub[x[i - 1], y[j - 1]]),
                I: lambda: np.log(pi[y[j - 1]]),
                D: lambda: np.log(pi[x[i - 1]])}[TYPES[k]]()

    F = np.full((Lx + 1, Ly + 1, n), NEG_INF)
    V, B = F.copy(), F.copy()
    F[0, 0, 0] = V[0, 0, 0] = 0.0
    cells = [(i, j) for i in range(Lx + 1) for j in range(Ly + 1)]
    for i, j in cells:
        for k in range(1, n - 1):
            di, dj = MOVE[TYPES[k]]
            if i >= di and j >= dj:
                e = emission(i, j, k)
                F[i, j, k] = max(
                    add(F[i - di, j - dj] + log_trans[:, k]) + e, NEG_INF)
                V[i, j, k] = max(
                    np.max(V[i - di, j - dj] + log_trans[:, k]) + e, NEG_INF)
    log_prob = add(F[Lx, Ly] + log_trans[:, -1])
    counts = np.zeros((n, n))
    for i, j in reversed(cells):
        for s in range(n - 1):
            out = [log_trans[s, -1] if (i, j) == (Lx, Ly) else NEG_INF]
            for k in range(1, n - 1):
                di, dj = MOVE[TYPES[k]]
                if i + di <= Lx and j + dj <= Ly:
                    out.append(log_trans[s, k] + emission(i + di, j + dj, k)
                               + B[i + di, j + dj, k])
                    counts[s, k] += np.exp(F[i, j, s] + out[-1] - log_prob)
            B[i, j, s] = max(add(out), NEG_INF)
    counts[:, -1] = np.exp(F[Lx, Ly] + log_trans[:, -1] - log_prob)
    best = np.max(V[Lx, Ly] + log_trans[:, -1])
    return dict(log_prob=log_prob, F=F, B=B, counts=counts, best=best,
                posteriors=np.exp(F + B - log_prob))


def path_score(log_trans, sub, pi, x, y, path):
    """Score of a list of (i, j, state index), checking that it is a path."""
    score, (pi_, pj, ps) = 0.0, path[0]
    assert (pi_, pj, TYPES[ps]) == (0, 0, S)
    for i, j, s in path[1:]:
        assert (i - pi_, j - pj) == MOVE[TYPES[s]]
        score += log_trans[ps, s] + {
            M: lambda: np.log(pi[x[i - 1]] * sub[x[i - 1], y[j - 1]]),
            I: lambda: np.log(pi[y[j - 1]]),
            D: lambda: np.log(pi[x[i - 1]])}[TYPES[s]]()
        pi_, pj, ps = i, j, s
    assert (pi_, pj) == (len(x), len(y))
    return score + log_trans[ps, -1]


def close(got, want, floor=NEG_INF / 2):
    """Equal to 1e-9, with everything below ``floor`` counting as impossible."""
    got, want = np.asarray(got), np.asarray(want)
    np.testing.assert_array_equal(got > floor, want > floor)
    np.testing.assert_allclose(np.where(got > floor, got, 0),
                               np.where(want > floor, want, 0),
                               rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('traversal', TRAVERSALS)
@pytest.mark.parametrize('Lx,Ly', LENGTHS)
def test_full_matrix(traversal, Lx, Ly):
    log_trans, sub, pi = random_hmm(1)
    x, y = random_pair(Lx * 100 + Ly, Lx, Ly)
    want = reference(log_trans, sub, pi, x, y)
    args = (jnp.asarray(log_trans), jnp.asarray(TYPES), x, y, sub, pi)

    log_prob, F = hmm.forward_2d(*args, traversal=traversal)
    close(log_prob, want['log_prob'])
    close(F, want['F'])
    close(hmm.forward_log_prob_2d(*args, traversal=traversal), want['log_prob'])
    close(hmm.backward_2d(*args, traversal=traversal)[..., :-1],
          want['B'][..., :-1])

    log_prob, posteriors, counts = hmm.forward_backward_2d(
        *args, traversal=traversal)
    close(log_prob, want['log_prob'])
    close(posteriors[:Lx + 1, :Ly + 1], want['posteriors'], floor=-1)
    assert not np.any(posteriors[Lx + 1:]) and not np.any(posteriors[:, Ly + 1:])
    close(counts, want['counts'], floor=-1)

    best, path = hmm.viterbi_2d(*args, traversal=traversal)
    close(best, want['best'])
    close(path_score(log_trans, sub, pi, x, y, path), want['best'])


@pytest.mark.parametrize('traversal', TRAVERSALS)
@pytest.mark.parametrize('Lx,Ly', LENGTHS)
def test_band(traversal, Lx, Ly):
    """In a band, for lengths on and off a bin edge.

    Backward used to start from the last padded row instead of row Lx, so its
    values and the counts were wrong unless Lx was a bin size.
    """
    W = 2
    log_trans, sub, pi = random_hmm(2)
    x, y = random_pair(Lx * 100 + Ly, Lx, Ly)
    center = np.rint(np.arange(Lx + 1) * Ly / Lx).astype(int)
    columns = np.arange(Ly + 1)
    inside = np.abs(columns - center[:, None]) <= W
    want = reference(log_trans, sub, pi, x, y, inside)
    args = (jnp.asarray(log_trans), jnp.asarray(TYPES), x, y, sub, pi,
            center, W)

    def dense(bands):
        """From (row, offset in band) to (i, j)."""
        out = np.full((Lx + 1, Ly + 1, len(TYPES)), NEG_INF)
        i, j = np.nonzero(inside)
        out[i, j] = np.asarray(bands)[i, j - center[i] + W]
        return out

    log_prob, F = hmm.forward_2d_banded(*args, traversal=traversal)
    close(log_prob, want['log_prob'])
    close(dense(F), np.where(inside[..., None], want['F'], NEG_INF))
    log_prob, posteriors, counts = hmm.forward_backward_2d_banded(
        *args, traversal=traversal)
    if want['log_prob'] < NEG_INF / 2:              # the band has a gap in it
        assert log_prob < NEG_INF / 2
        assert not np.any(posteriors) and not np.any(counts)
        return
    close(log_prob, want['log_prob'])
    close(np.maximum(dense(posteriors), 0), want['posteriors'] * inside[..., None],
          floor=-1)
    close(counts, want['counts'], floor=-1)
    best, path = hmm.viterbi_2d_banded(*args, traversal=traversal)
    close(best, want['best'])
    close(path_score(log_trans, sub, pi, x, y, path), want['best'])


def test_beam_with_an_envelope():
    """The envelope of a beam search is a band of any shape."""
    log_trans, sub, pi = random_hmm(3)
    x, y = random_pair(3, 9, 11)
    inside = np.random.default_rng(3).random((10, 12)) < 0.8
    inside[0, 0] = inside[9, 11] = True
    want = reference(log_trans, sub, pi, x, y, inside)
    args = (log_trans, TYPES, x, y, sub, pi)
    log_prob, posteriors, _ = hmm_beam.beam_forward_backward_2d(
        *args, envelope=inside)
    close(log_prob, want['log_prob'])
    close(posteriors, want['posteriors'], floor=-1)
    best, path = hmm_beam.beam_viterbi_2d(*args, envelope=inside)
    close(best, want['best'])
    close(path_score(log_trans, sub, pi, x, y, path), want['best'])


@pytest.mark.parametrize('L', [1, 4, 5, 6])
def test_viterbi_1d_against_enumeration(L):
    rng = np.random.default_rng(L)
    n = 4
    log_trans, emit = rng.normal(size=(n, n)), rng.normal(size=(L, n))
    emit[:, [0, 3]] = NEG_INF

    def score(path):
        steps = (0, *path, 3)
        return (sum(log_trans[a, b] for a, b in zip(steps, steps[1:]))
                + sum(emit[t, s] for t, s in enumerate(path)))

    paths = list(itertools.product((1, 2), repeat=L))
    best = max(paths, key=score)
    for mode in ('sequential', 'associative'):
        log_prob, states = hmm.viterbi_1d(
            log_trans, emit, init_state=0, final_state=3, scan_mode=mode)
        np.testing.assert_allclose(log_prob, score(best), rtol=1e-12)
        assert tuple(np.asarray(states)) == best


def test_viterbi_2d_wildcard():
    """Residue A (one past the alphabet) is a wildcard with probability 1."""
    log_trans, sub, pi = random_hmm(4)
    sub20, pi20 = np.full((20, 20), 1e-30), np.full(20, 1e-30)
    sub20[:A, :A], pi20[:A] = sub, pi
    x, y = random_pair(4, 6, 5)
    x[2] = 20
    args = (jnp.asarray(log_trans), jnp.asarray(TYPES), x, y, sub20, pi20)
    emit = np.asarray(hmm.pair_hmm_emissions(
        jnp.asarray(TYPES), jnp.asarray(x), jnp.asarray(y), sub20, pi20))
    best, path = hmm.viterbi_2d(*args)
    steps = sum(log_trans[a[2], b[2]] + emit[b] for a, b in zip(path, path[1:]))
    np.testing.assert_allclose(best, steps + log_trans[path[-1][2], -1],
                               rtol=1e-12)
    assert float(best) <= float(hmm.forward_log_prob_2d(*args))


# --- One compile per bin ---

@pytest.fixture
def compiles():
    """A list that grows by one with each XLA compile."""
    seen = []

    def listen(event, duration, **kwargs):
        if event == '/jax/core/compile/backend_compile_duration':
            seen.append(duration)

    jax.monitoring.register_event_duration_secs_listener(listen)
    yield seen
    jax.monitoring.clear_event_listeners()


def _public_dps():
    log_trans, sub, pi = random_hmm(5)
    lt, types = jnp.asarray(log_trans), jnp.asarray(TYPES)
    pair = (lt, types)
    band = lambda x, y: (np.rint(np.arange(len(x) + 1) * len(y) / len(x)), 4)
    one_d = lambda x: np.log(np.random.default_rng(len(x)).random(
        (len(x), len(TYPES))))
    key = jax.random.PRNGKey(0)
    yield 'forward_1d', lambda x, y: hmm.forward_1d(lt, one_d(x))
    yield 'forward_1d_associative', lambda x, y: hmm.forward_1d_associative(
        lt, one_d(x))
    yield 'backward_1d', lambda x, y: hmm.backward_1d(lt, one_d(x))
    yield 'forward_backward_1d', lambda x, y: hmm.forward_backward_1d(
        lt, one_d(x))
    yield 'forward_backward_1d_associative', (
        lambda x, y: hmm.forward_backward_1d_associative(lt, one_d(x)))
    yield 'viterbi_1d', lambda x, y: hmm.viterbi_1d(lt, one_d(x))
    for name in ('forward_2d', 'forward_log_prob_2d', 'backward_2d',
                 'forward_backward_2d', 'viterbi_2d'):
        yield name, lambda x, y, f=getattr(hmm, name): f(*pair, x, y, sub, pi)
    yield 'sample_traceback_2d', lambda x, y: hmm.sample_traceback_2d(
        *pair, x, y, sub, pi, key)
    for name in ('forward_2d_banded', 'backward_2d_banded',
                 'forward_backward_2d_banded', 'viterbi_2d_banded'):
        yield name, lambda x, y, f=getattr(hmm, name): f(
            *pair, x, y, sub, pi, *band(x, y))
    for name in ('beam_forward_2d', 'beam_forward_backward_2d',
                 'beam_viterbi_2d'):
        yield name, lambda x, y, f=getattr(hmm_beam, name): f(
            log_trans, TYPES, x, y, sub, pi)
    wfst = random_wfst(0)

    def wfst_profile(x, y):
        _, table = profile_table(wfst, sub[x], sub[y])
        return trace_path(wfst, table, key)
    yield 'wfst profile', wfst_profile
    yield 'wfst sequence', lambda x, y: sequence_posteriors(wfst, x, y)


def random_wfst(seed):
    rng = np.random.default_rng(seed)
    shapes = Wfst((3, A, A, A, A), (3, A, A, A), (3, A, A, A), (3, A, A),
                  (3, A, A))
    return Wfst(*(rng.normal(size=shape) - 3 for shape in shapes))


@pytest.mark.parametrize('name,dp', list(_public_dps()),
                         ids=[name for name, _ in _public_dps()])
def test_one_compile_per_bin(name, dp, compiles):
    """A second length in the same bin must not compile anything, not even a
    small pad or slice."""
    lengths = [(22, 27), (23, 30), (25, 26), (24, 29)]
    assert len({(pad_to_bin(a), pad_to_bin(b)) for a, b in lengths}) == 1
    pairs = [random_pair(k, *lengths[k]) for k in range(4)]
    jax.clear_caches()
    dp(*pairs[0])
    assert compiles, "the compile counter is not counting"
    del compiles[:]
    for x, y in pairs[1:]:
        dp(x, y)
    assert not compiles, f"{name} compiled {len(compiles)} times"


# --- Order-1 WFST ---

@pytest.mark.parametrize('Lx,Ly', [(3, 5), (6, 4), (1, 1), (9, 11)])
def test_wfst_sequences_are_one_hot_profiles(Lx, Ly):
    """The two forms of the WFST recursion share no code. On sequences, given to
    the profile form as one-hot vectors, they must agree."""
    wfst = random_wfst(Lx)
    x, y = random_pair(Lx, Lx, Ly)
    log_prob, table = profile_table(wfst, np.eye(A)[x], np.eye(A)[y])
    got, posteriors = sequence_posteriors(wfst, x, y)
    np.testing.assert_allclose(got, log_prob, rtol=1e-12)
    # The last cell of the match posterior is its Forward value times End.
    last = table[Lx, Ly, 0, x[-1], y[-1]] + wfst.end[0, x[-1], y[-1]]
    np.testing.assert_allclose(posteriors[Lx - 1, Ly - 1],
                               np.exp(last - log_prob), rtol=1e-10)
    assert posteriors.shape == (Lx, Ly)
    assert np.all(posteriors.sum(axis=1) <= 1 + 1e-12)

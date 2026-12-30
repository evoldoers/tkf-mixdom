"""Pair DP for the order-1 WFST, whose states remember a pair of residues.

Distilling MixDom to order 1 gives transitions that depend on context, so a
state is (s, a, b): s is M, I or D, and (a, b) are the latest ancestor and
descendant residues. A match renews both, an insert renews b and passes a
through, and a delete renews a and passes b through. The transition tensors
hold joint transition and emission probabilities.

Two forms of the recursion:

* on two **profiles** (conditional likelihoods per position), where every
  context is possible: ``profile_table``, and ``trace_paths`` for the best path
  or sampled ones;
* on two **sequences**, where a cell's own residues fix most of its context:
  ``sequence_posteriors``.

As in ``dp.pair_kernels``, everything takes inputs padded to a bin with the
real lengths alongside, and compiles once per bin.
"""

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.params import S, M, I, D
from ..util.padding import NEG_INF, pad_array, pad_pair, pad_to_bin
from ..util.precision import float64, in_float64
from .pair_kernels import SUM, zero_if_no_mass

# Order of the s axis in the tables and tensors below.
_TYPES = np.array([M, I, D])

# Each match cell adds a (3, A, A) table to a (3, A, A, A, A) tensor, 4 MB for
# 20 residues, so a row is done this many cells at a time.
_MATCH_BATCH = 16


class Wfst(NamedTuple):
    """Log transition tensors, stacked over the source state s."""
    to_M: Any   # (3, A, A, A, A): from (s, a, b) to M(a', b')
    to_I: Any   # (3, A, A, A): from (s, a, b) to I(a, b')
    to_D: Any   # (3, A, A, A): from (s, a, b) to D(a', b)
    start: Any  # (3, A, A): from Start to (s, a, b)
    end: Any    # (3, A, A): from (s, a, b) to End


def stack_wfst(log_p):
    """Build a ``Wfst`` from ``log_p('mm')``, ``log_p('mi')`` and so on."""
    def stack(*names):
        return np.stack([float64(log_p(n)) for n in names])
    return Wfst(stack('mm', 'im', 'dm'), stack('mi', 'ii', 'di'),
                stack('md', 'id', 'dd'), stack('sm', 'si', 'sd'),
                stack('me', 'ie', 'de'))


# --- Profiles ---

@partial(jax.jit, static_argnames=('semiring',))
def _profile_table(wfst, log_x, log_y, semiring):
    Ly = log_y.shape[0]
    A = log_x.shape[1]
    blank = jnp.full((A, A), NEG_INF)

    def into_M(cell):
        return semiring.reduce(cell[..., None, None] + wfst.to_M, axis=(0, 1, 2))

    def into_I(cell):
        return semiring.reduce(cell[..., None] + wfst.to_I, axis=(0, 2))

    def into_D(cell):
        return semiring.reduce(cell[..., None] + wfst.to_D, axis=(0, 1)).T

    def row(above, i):
        # Position i consumes residue i-1. Row 0 consumes none.
        emit_x = log_x[jnp.maximum(i - 1, 0)][:, None]
        match = jax.lax.map(into_M, above[:-1], batch_size=_MATCH_BATCH)
        match = match.at[0].set(semiring.plus(
            match[0], jnp.where(i == 1, wfst.start[0], NEG_INF)))
        match = jnp.concatenate(
            [blank[None], match + emit_x + log_y[:, None, :]])
        delete = jax.vmap(into_D)(above)
        delete = delete.at[0].set(semiring.plus(
            delete[0], jnp.where(i == 1, wfst.start[2], NEG_INF))) + emit_x
        match, delete = (jnp.where(i > 0, t, NEG_INF) for t in (match, delete))

        def insert(left, inputs):
            j, match_j, delete_j = inputs
            here = into_I(left)
            here = semiring.plus(here, jnp.where(
                (i == 0) & (j == 1), wfst.start[1], NEG_INF))
            here = here + log_y[jnp.maximum(j - 1, 0)]
            cell = jnp.stack([match_j, jnp.where(j > 0, here, NEG_INF), delete_j])
            return cell, cell

        nothing = jnp.stack([blank] * 3)
        _, cells = jax.lax.scan(
            insert, nothing, (jnp.arange(Ly + 1), match, delete))
        return cells, cells

    first = jnp.full((Ly + 1, 3, A, A), NEG_INF)
    _, table = jax.lax.scan(row, first, jnp.arange(log_x.shape[0] + 1))
    return table


@in_float64
def profile_table(wfst, profile_x, profile_y, semiring=SUM):
    """Forward (or, with ``MAX``, Viterbi) scores of two profiles.

    Args:
        wfst: a ``Wfst``
        profile_x, profile_y: (Lx, A), (Ly, A) conditional likelihoods, at
            least one of them non-empty

    Returns:
        score: log-probability of all paths (or of the best one)
        table: (Lx+1, Ly+1, 3, A, A) numpy array over (i, j, s, a, b). Start is
            not in it, so its cell (0, 0) is empty.
    """
    def log_padded(profile):
        log = np.log(np.maximum(float64(profile), 1e-300))
        return pad_array(log, (pad_to_bin(len(log), capped=False),))

    Lx, Ly = len(profile_x), len(profile_y)
    table = np.asarray(_profile_table(
        wfst, log_padded(profile_x), log_padded(profile_y),
        semiring))[:Lx + 1, :Ly + 1]
    score = float(semiring.reduce(jnp.asarray(table[Lx, Ly] + wfst.end),
                                  axis=(0, 1, 2)))
    return score, table


@partial(jax.jit, static_argnames=('sample',))
def _trace(wfst, table, Lx, Ly, key, sample):
    """Walk back from (Lx, Ly). Returns (i, j, s, active) for each step."""
    A = table.shape[-1]
    n = 3 * A * A                                   # index n stands for Start

    def pick(key, scores):
        if not sample:
            return jnp.argmax(scores)
        probs = jnp.exp(scores - jax.nn.logsumexp(scores))
        return jax.random.choice(key, scores.shape[0], p=probs)

    key, subkey = jax.random.split(key)
    last = pick(subkey, (table[Lx, Ly] + wfst.end).ravel())

    def step(carry, _):
        i, j, state, active, key = carry
        active = active & ((i > 0) | (j > 0))
        s, a, b = jnp.unravel_index(jnp.minimum(state, n - 1), (3, A, A))
        di, dj = (s != 1).astype(i.dtype), (s != 2).astype(j.dtype)
        i2, j2 = jnp.maximum(i - di, 0), jnp.maximum(j - dj, 0)
        residues = jnp.arange(A)
        trans = jnp.select(
            [s == 0, s == 1],
            [wfst.to_M[:, :, :, a, b],
             jnp.where(residues[:, None] == a, wfst.to_I[:, :, :, b], NEG_INF)],
            jnp.where(residues[None, :] == b, wfst.to_D[:, :, :, a], NEG_INF))
        from_start = jnp.where((i == di) & (j == dj), wfst.start[s, a, b],
                               NEG_INF)
        scores = jnp.append((table[i2, j2] + trans).ravel(), from_start)
        key, subkey = jax.random.split(key)
        return (i2, j2, pick(subkey, scores), active, key), (i, j, s, active)

    n_steps = table.shape[0] + table.shape[1]
    _, steps = jax.lax.scan(
        step, (jnp.asarray(Lx), jnp.asarray(Ly), last, True, key), None,
        length=n_steps)
    return steps


@in_float64
def trace_path(wfst, table, rng_key=None):
    """The best path from a Viterbi table, or with a key one sampled from a
    Forward table. Ties go to M, then I, then D, then Start, and within a state
    to the lowest context.

    Returns:
        path: list of (i, j, state type) tuples, from (0, 0, S)
    """
    Lx, Ly = table.shape[0] - 1, table.shape[1] - 1
    padded = pad_array(float64(table), [
        pad_to_bin(L, capped=False) + 1 for L in (Lx, Ly)], NEG_INF)
    key = jax.random.PRNGKey(0) if rng_key is None else rng_key
    i, j, s, active = jax.device_get(_trace(
        wfst, padded, np.int32(Lx), np.int32(Ly), key, rng_key is not None))
    steps = np.stack([i, j, _TYPES[s]], axis=-1)[active]
    return [(0, 0, int(S))] + [tuple(t) for t in steps[::-1].tolist()]


# --- Sequences ---
#
# At cell (i, j) of two known sequences a match state has context (x_i, y_j), an
# insert has (a, y_j) for any a, and a delete has (x_i, b) for any b. So a cell
# holds 1 + 2A values: the match, the inserts by a, and the deletes by b.

def _wavefront(cell, Lx_pad, Ly_pad, width, backward=False):
    """Fill an (Lx_pad+1, Ly_pad+1, width) table by anti-diagonals.

    ``cell(i, j, diagonal, along_x, along_y)`` returns the ``width`` values of a
    cell from its neighbours: (i-1, j-1), (i-1, j) and (i, j-1), or the same
    with +1 if ``backward``. A neighbour off the table is NEG_INF.
    """
    i = jnp.arange(Lx_pad + 1)
    edge = jnp.full((1, width), NEG_INF)

    def shift(cells):
        return (jnp.concatenate([cells[1:], edge]) if backward
                else jnp.concatenate([edge, cells[:-1]]))

    def step(carry, d):
        two_back, one_back = carry
        j = d - i
        cells = jax.vmap(cell)(i, j, shift(two_back), shift(one_back), one_back)
        cells = jnp.where(((j >= 0) & (j <= Ly_pad))[:, None], cells, NEG_INF)
        return (one_back, cells), cells

    empty = jnp.full((Lx_pad + 1, width), NEG_INF)
    _, diagonals = jax.lax.scan(step, (empty, empty),
                                jnp.arange(Lx_pad + Ly_pad + 1), reverse=backward)
    return diagonals[i[:, None] + jnp.arange(Ly_pad + 1), i[:, None]]


@in_float64
def sequence_posteriors(wfst, x, y):
    """Forward-Backward on two sequences, at least one of them non-empty.

    Args:
        wfst: a ``Wfst``
        x, y: (Lx,), (Ly,) integer sequences. A wildcard is an error, because
            the transitions out of a cell depend on its residues.

    Returns:
        log_prob: log P(x, y)
        match_posteriors: (Lx, Ly) P(x_i aligned to y_j)
    """
    A = wfst.end.shape[-1]
    for seq in (x, y):
        # A lookup in a jitted function clamps a bad index instead of raising.
        if len(seq) and not 0 <= np.min(seq) <= np.max(seq) < A:
            raise IndexError(f"the order-1 WFST needs residues in 0..{A - 1}, "
                             f"got {np.min(seq)}..{np.max(seq)}")
    log_prob, posteriors = _sequence_posteriors(
        wfst, *pad_pair(np.asarray(x), np.asarray(y)))
    return float(log_prob), np.asarray(posteriors)[:len(x), :len(y)]


@jax.jit
def _sequence_posteriors(wfst, x, y, Lx, Ly):
    A = wfst.end.shape[-1]
    residues = jnp.arange(A)
    x_at = jnp.concatenate([jnp.zeros(1, x.dtype), x, jnp.zeros(1, x.dtype)])
    y_at = jnp.concatenate([jnp.zeros(1, y.dtype), y, jnp.zeros(1, y.dtype)])
    total = jax.nn.logsumexp

    def split(cell):
        return cell[0], cell[1:1 + A], cell[1 + A:]

    def join(m, ins, dele):
        return jnp.concatenate([m[None], ins, dele])

    def only(residue, value):
        return jnp.where(residues == residue, value, NEG_INF)

    def forward(i, j, diagonal, along_x, along_y):
        a, b = x_at[i], y_at[jnp.clip(j, 0)]
        a0, b0 = x_at[jnp.maximum(i - 1, 0)], y_at[jnp.clip(j - 1, 0)]
        m, ins, dele = split(diagonal)
        to = wfst.to_M[:, :, :, a, b]
        match = total(jnp.concatenate([
            jnp.stack([m + to[0, a0, b0],
                       jnp.where((i == 1) & (j == 1), wfst.start[0, a, b], NEG_INF)]),
            ins + to[1, :, b0], dele + to[2, a0, :]]))

        m, ins, dele = split(along_y)               # from (i, j-1), a passes
        to = wfst.to_I[:, :, :, b]
        insert = total(jnp.stack([
            only(a, m + to[0, a, b0]), ins + to[1, :, b0],
            only(a, total(dele + to[2, a, :])),
            jnp.where((i == 0) & (j == 1), wfst.start[1, :, b], NEG_INF)]), axis=0)

        m, ins, dele = split(along_x)               # from (i-1, j), b passes
        to = wfst.to_D[:, :, :, a]
        delete = total(jnp.stack([
            only(b, m + to[0, a0, b]), only(b, total(ins + to[1, :, b])),
            dele + to[2, a0, :],
            jnp.where((i == 1) & (j == 0), wfst.start[2, a, :], NEG_INF)]), axis=0)
        return join(jnp.where((i > 0) & (j > 0), match, NEG_INF),
                    jnp.where(j > 0, insert, NEG_INF),
                    jnp.where(i > 0, delete, NEG_INF))

    def backward(i, j, diagonal, along_x, along_y):
        a, b = x_at[i], y_at[jnp.clip(j, 0)]
        a1, b1 = x_at[i + 1], y_at[jnp.clip(j + 1, 0)]
        after_M = split(diagonal)[0]
        after_I = split(along_y)[1]                 # by the a passed through
        after_D = split(along_x)[2]                 # by the b passed through

        def leave(s, context_a, context_b):
            return total(jnp.stack(jnp.broadcast_arrays(
                wfst.to_M[s, context_a, context_b, a1, b1] + after_M,
                wfst.to_I[s, context_a, context_b, b1] + after_I[context_a],
                wfst.to_D[s, context_a, context_b, a1] + after_D[context_b],
                jnp.where((i == Lx) & (j == Ly),
                          wfst.end[s, context_a, context_b], NEG_INF))), axis=0)

        cell = join(leave(0, a, b), leave(1, residues, b), leave(2, a, residues))
        return jnp.where((i <= Lx) & (j <= Ly), cell, NEG_INF)

    Lx_pad, Ly_pad = x.shape[0], y.shape[0]
    F = _wavefront(forward, Lx_pad, Ly_pad, 1 + 2 * A)
    B = _wavefront(backward, Lx_pad, Ly_pad, 1 + 2 * A, backward=True)
    a, b = x_at[Lx], y_at[Ly]
    log_prob = total(F[Lx, Ly] + join(
        wfst.end[0, a, b], wfst.end[1, :, b], wfst.end[2, a, :]))
    posteriors = jnp.exp(F[1:, 1:, 0] + B[1:, 1:, 0] - log_prob)
    return (log_prob, *zero_if_no_mass(log_prob, posteriors))

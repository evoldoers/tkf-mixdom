"""The pair-HMM recursion, once per traversal order.

A pair-HMM DP is one recursion with three independent choices:

* **semiring**: sum over paths (``SUM``: Forward, Backward) or take the best
  one (``MAX``: Viterbi);
* **window**: which cells are computed, the full matrix or a band around a
  guide alignment;
* **traversal**: the order cells are visited in.

=============  ==========================================  ==================
traversal      parallel over                               sequential depth
=============  ==========================================  ==================
diagonal       the cells of an anti-diagonal               Lx + Ly
associative    a whole row, whose insert recursion is an   Lx * log(width)
               associative scan of (ns, ns) operators
nested         a row's match and delete terms; its insert  Lx * width
               recursion is a plain scan
=============  ==========================================  ==================

All of them return the same numbers up to rounding. ``diagonal`` is the default.
``associative`` does ns times more arithmetic than ``nested`` for its shorter
depth.

A full matrix is the widest window, so banded DP is not separate code. Tables
are returned **by row**: ``table[i, b]`` is the cell ``(i, window.lo[i] + b)``.
For the full window ``lo`` is 0 and that is the ordinary ``table[i, j]``.

Everything here is traceable, takes emissions that are already padded and
masked (see ``util.padding``), and is meant to be called from a jitted kernel.
The public functions are in ``dp.hmm``.
"""

import dataclasses
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.params import S, M, I, D, E
from ..util.padding import NEG_INF, pad_to_bin

TRAVERSALS = ('diagonal', 'associative', 'nested')


class Semiring(NamedTuple):
    reduce: Callable
    plus: Callable


SUM = Semiring(jax.nn.logsumexp, jnp.logaddexp)
MAX = Semiring(jnp.max, jnp.maximum)


def pick_traversal(traversal):
    """Resolve 'auto', and check the name otherwise.

    'auto' is the diagonal order. It was the fastest, or within 10% of the
    fastest, for 5 to 502 states on both CPU and GPU.
    """
    if traversal == 'auto':
        return 'diagonal'
    if traversal not in TRAVERSALS:
        raise ValueError(f"traversal must be 'auto' or one of {TRAVERSALS}, "
                         f"got {traversal!r}")
    return traversal


# --- Windows ---

@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Window:
    """The cells a DP computes, indexed by row and by anti-diagonal.

    Row i holds columns ``lo[i] .. lo[i] + width - 1``. Diagonal d = i + j holds
    rows ``diag_lo[d] .. diag_lo[d] + diag_width - 1``. Cells that fall off the
    matrix, or outside the row window, are masked. The widths are static.
    """
    lo: Any
    diag_lo: Any
    width: int = dataclasses.field(metadata={'static': True})
    diag_width: int = dataclasses.field(metadata={'static': True})


def full_window(Lx_pad, Ly_pad):
    """Every cell of an (Lx_pad+1, Ly_pad+1) matrix."""
    # Two diagonals past the end: Backward looks up d + 2.
    d = np.arange(Lx_pad + Ly_pad + 3)
    return Window(np.zeros(Lx_pad + 1, np.int32),
                  np.maximum(0, d - Ly_pad).astype(np.int32),
                  Ly_pad + 1, min(Lx_pad, Ly_pad) + 1)


def band_window(band_center, half_width, Lx, Ly, Lx_pad, Ly_pad):
    """Columns within ``half_width`` of ``band_center[i]``, for each row i.

    Runs on the host: ``diag_width`` is a shape, and depends on the band.
    """
    width = 2 * half_width + 1
    center = np.asarray(band_center).astype(np.int64)[:Lx + 1]
    lo = np.concatenate([center, np.full(Lx_pad - Lx, center[-1])]) - half_width

    rows = np.repeat(np.arange(Lx + 1), width)
    cols = (lo[:Lx + 1, None] + np.arange(width)).ravel()
    keep = (cols >= 0) & (cols <= Ly)
    rows, diags = rows[keep], (rows + cols)[keep]
    n = Lx_pad + Ly_pad + 3
    first, last = np.full(n, Lx_pad + 1), np.full(n, -1)
    np.minimum.at(first, diags, rows)
    np.maximum.at(last, diags, rows)
    # An empty diagonal holds no cell, so any in-range offset will do.
    diag_lo = np.where(last >= 0, first, 0)
    # A diagonal holds about half_width cells where the center has slope 1, and at
    # most ``width`` if it never steps back. Two sizes cover both.
    needed = int(np.max(last - first)) + 1
    sizes = half_width + half_width // 2 + 1, width
    diag_width = next((n for n in sizes if needed <= n), pad_to_bin(needed))
    return Window(lo.astype(np.int32), diag_lo.astype(np.int32),
                  width, min(diag_width, Lx_pad + 1))


# --- Shared pieces ---

def _split_by_type(log_trans, state_types):
    """log_trans restricted to transitions into M, I and D states."""
    return tuple(jnp.where((state_types == t)[None, :], log_trans, NEG_INF)
                 for t in (M, I, D))


def _by_type(state_types, m, i, d):
    """Pick, along the last axis, the array that matches each state's type."""
    return jnp.where(state_types == M, m,
                     jnp.where(state_types == I, i,
                               jnp.where(state_types == D, d, NEG_INF)))


def _take(cells, index):
    """cells[index], with NEG_INF wherever index is out of range."""
    n = cells.shape[0]
    ok = (index >= 0) & (index < n)
    return jnp.where(ok[:, None], cells[jnp.clip(index, 0, n - 1)], NEG_INF)


def _prune(cells, beam):
    """Drop states more than ``beam`` below the best state of their cell."""
    if beam is None:
        return cells
    best = jnp.max(cells, axis=-1, keepdims=True)
    return jnp.where(cells >= best - beam, cells, NEG_INF)


def compose_affine(g, f, semiring=SUM):
    """f after g, for semiring-affine maps v -> b + v A held as (A, b).

    Batched over leading axes, as ``associative_scan`` needs. NEG_INF is finite,
    so two of them add up to -2e30; the clamp puts such entries back.
    """
    (A_g, b_g), (A_f, b_f) = g, f
    A = semiring.reduce(A_g[..., :, :, None] + A_f[..., None, :, :], axis=-2)
    b = semiring.plus(b_f, semiring.reduce(b_g[..., :, None] + A_f, axis=-2))
    return jnp.maximum(A, NEG_INF), jnp.maximum(b, NEG_INF)


def _solve_inserts(free, steps, semiring, associative, beam=None):
    """Solve cell[b] = free[b] + cell[b-1] steps[b] along a row, cell[-1] = 0.

    Args:
        free: (width, ns) contributions from other rows.
        steps: (width, ns, ns) log-weights from cell b-1 to cell b.
    """
    if associative:
        if beam is not None:
            raise ValueError("beam pruning is not associative: use the "
                             "'diagonal' or 'nested' traversal")
        return jax.lax.associative_scan(
            lambda g, f: compose_affine(g, f, semiring), (steps, free))[1]

    def step(prev, inputs):
        free_b, step_b = inputs
        cell = _prune(semiring.plus(
            free_b, semiring.reduce(prev[:, None] + step_b, axis=0)), beam)
        return cell, cell

    return jax.lax.scan(step, jnp.full_like(free[0], NEG_INF), (free, steps))[1]


def _row_emissions(emit, i, columns):
    on = (columns >= 0) & (columns < emit.shape[1])
    return jnp.where(on[:, None],
                     emit[i, jnp.clip(columns, 0, emit.shape[1] - 1)], NEG_INF)


# --- Row traversals ---

def _forward_rows(log_trans, state_types, emit, window, semiring, associative,
                  beam, collect, end=None):
    """``collect`` is 'cells', 'sources' or None; ``end`` = (Lx, Ly) also
    returns that cell, which without ``collect`` takes linear memory."""
    ns = log_trans.shape[0]
    T_M, T_I, T_D = _split_by_type(log_trans, state_types)
    bs = jnp.arange(window.width)
    lo = jnp.asarray(window.lo)
    dtype = jnp.result_type(log_trans, emit)
    start = jnp.where(jnp.arange(ns) == S, 0.0, NEG_INF).astype(dtype)

    def row(carry, inputs):
        above, lo_above, last = carry
        i, lo_i = inputs
        cols = lo_i + bs
        e = _row_emissions(emit, i, cols)
        from_M = _take(above, cols - 1 - lo_above)
        from_D = _take(above, cols - lo_above)
        free = semiring.plus(
            semiring.reduce(from_M[:, :, None] + T_M, axis=1),
            semiring.reduce(from_D[:, :, None] + T_D, axis=1)) + e
        at_start = ((i == 0) & (cols == 0))[:, None]
        free = jnp.where(at_start, start, free)
        cells = _solve_inserts(free, T_I + e[:, None, :], semiring,
                               associative, beam)
        cells = _prune(cells, beam)
        if end is not None:
            at_end = _take(cells, (end[1] - lo_i)[None])[0]
            last = jnp.where(i == end[0], at_end, last)
        if collect == 'cells':
            out = cells
        elif collect == 'sources':
            out = _best_source(log_trans, state_types, from_M,
                               _take(cells, bs - 1), from_D)
        else:
            out = None
        return (cells, lo_i, last), out

    blank = jnp.full((window.width, ns), NEG_INF, dtype)
    (_, _, last), rows = jax.lax.scan(row, (blank, lo[0], blank[0]),
                                      (jnp.arange(emit.shape[0]), lo))
    return last, rows


def _backward_rows(log_trans, state_types, emit, window, Lx, Ly, semiring,
                   associative):
    ns = log_trans.shape[0]
    T_M, T_I, T_D = _split_by_type(log_trans, state_types)
    to_end = log_trans[:, jnp.argmax(state_types == E)]
    bs = jnp.arange(window.width)
    lo = jnp.asarray(window.lo)

    def row(carry, inputs):
        # ``below`` is emission plus Backward value, for row i + 1.
        below, lo_below = carry
        i, lo_i = inputs
        cols = lo_i + bs
        to_M = _take(below, cols + 1 - lo_below)
        to_D = _take(below, cols - lo_below)
        free = semiring.plus(
            semiring.reduce(T_M + to_M[:, None, :], axis=2),
            semiring.reduce(T_D + to_D[:, None, :], axis=2))
        at_end = ((i == Lx) & (cols == Ly))[:, None]
        free = jnp.where(at_end, to_end, free)
        e = _row_emissions(emit, i, cols)
        # The insert recursion runs right to left, and its steps are transposed.
        e_right = _take(e, bs + 1)
        steps = jnp.swapaxes(T_I + e_right[:, None, :], 1, 2)
        cells = _solve_inserts(free[::-1], steps[::-1], semiring,
                               associative)[::-1]
        return (e + cells, lo_i), cells

    blank = jnp.full((window.width, ns), NEG_INF,
                     jnp.result_type(log_trans, emit))
    n_rows = emit.shape[0]
    _, rows = jax.lax.scan(row, (blank, lo[-1]), (jnp.arange(n_rows), lo),
                           reverse=True)
    return rows


# --- Diagonal traversal ---

def _diagonal_cells(window, d, Lx_pad, Ly_pad):
    """Rows, columns and validity of the cells on diagonal d."""
    i = jnp.asarray(window.diag_lo)[d] + jnp.arange(window.diag_width)
    j = d - i
    b = j - jnp.asarray(window.lo)[jnp.clip(i, 0, Lx_pad)]
    ok = (i <= Lx_pad) & (j >= 0) & (j <= Ly_pad) & (b >= 0) & (b < window.width)
    return i, j, ok


def _diagonals_to_rows(diagonals, window, Lx_pad, Ly_pad, fill):
    """Re-index (d, k) storage as (i, b), in one gather."""
    i = jnp.arange(Lx_pad + 1)[:, None]
    j = jnp.asarray(window.lo)[:, None] + jnp.arange(window.width)
    ok = (j >= 0) & (j <= Ly_pad)
    d = jnp.where(ok, i + j, 0)
    k = i - jnp.asarray(window.diag_lo)[d]
    ok = ok & (k >= 0) & (k < window.diag_width)
    cells = diagonals[d, jnp.clip(k, 0, window.diag_width - 1)]
    return jnp.where(ok[:, :, None], cells, fill)


def _best_source(log_trans, state_types, from_M, from_I, from_D):
    """Best predecessor state of every state of every cell. Ties go to the
    lowest state index."""
    source = _by_type(state_types, from_M[:, :, None], from_I[:, :, None],
                      from_D[:, :, None])
    return jnp.argmax(source + log_trans, axis=1).astype(jnp.int16)


def _forward_diagonals(log_trans, state_types, emit, window, semiring, beam,
                       collect, end=None):
    """Arguments and returns as ``_forward_rows``."""
    ns = log_trans.shape[0]
    Lx_pad, Ly_pad = emit.shape[0] - 1, emit.shape[1] - 1
    diag_lo = jnp.asarray(window.diag_lo)
    dtype = jnp.result_type(log_trans, emit)
    blank = jnp.full((window.diag_width, ns), NEG_INF, dtype)
    start = jnp.where(jnp.arange(ns) == S, 0.0, NEG_INF).astype(dtype)
    emitting = (state_types == M) | (state_types == I) | (state_types == D)
    if end is not None:
        d_end = end[0] + end[1]
        k_end = end[0] - diag_lo[d_end]

    def step(carry, d):
        prev, prev2, last = carry
        i, j, ok = _diagonal_cells(window, d, Lx_pad, Ly_pad)
        lo1 = diag_lo[jnp.maximum(d - 1, 0)]
        lo2 = diag_lo[jnp.maximum(d - 2, 0)]
        from_M = _take(prev2, i - 1 - lo2)
        from_I = _take(prev, i - lo1)
        from_D = _take(prev, i - 1 - lo1)
        source = _by_type(state_types, from_M[:, :, None], from_I[:, :, None],
                          from_D[:, :, None])
        scores = source + log_trans
        e = emit[jnp.clip(i, 0, Lx_pad), jnp.clip(j, 0, Ly_pad)]
        cells = jnp.where(ok[:, None] & emitting,
                          semiring.reduce(scores, axis=1) + e, NEG_INF)
        cells = jnp.where(((d == 0) & (i == 0))[:, None], start, cells)
        cells = _prune(cells, beam)
        if end is not None:
            last = jnp.where(d == d_end, cells[k_end], last)
        if collect == 'cells':
            out = cells
        elif collect == 'sources':
            out = jnp.argmax(scores, axis=1).astype(jnp.int16)
        else:
            out = None
        return (cells, prev, last), out

    (_, _, last), diagonals = jax.lax.scan(
        step, (blank, blank, blank[0]), jnp.arange(Lx_pad + Ly_pad + 1))
    if collect is None:
        return last, None
    return last, _diagonals_to_rows(
        diagonals, window, Lx_pad, Ly_pad, NEG_INF if collect == 'cells' else 0)


def _backward_diagonals(log_trans, state_types, emit, window, Lx, Ly, semiring):
    ns = log_trans.shape[0]
    Lx_pad, Ly_pad = emit.shape[0] - 1, emit.shape[1] - 1
    diag_lo = jnp.asarray(window.diag_lo)
    to_end = log_trans[:, jnp.argmax(state_types == E)]
    blank = jnp.full((window.diag_width, ns), NEG_INF,
                     jnp.result_type(log_trans, emit))

    def step(carry, d):
        # Emission plus Backward value, on diagonals d + 1 and d + 2.
        next1, next2 = carry
        i, j, ok = _diagonal_cells(window, d, Lx_pad, Ly_pad)
        lo1, lo2 = diag_lo[d + 1], diag_lo[d + 2]
        target = _by_type(state_types, _take(next2, i + 1 - lo2),
                          _take(next1, i - lo1), _take(next1, i + 1 - lo1))
        cells = semiring.reduce(log_trans + target[:, None, :], axis=2)
        cells = jnp.where(((i == Lx) & (j == Ly))[:, None], to_end, cells)
        cells = jnp.where(ok[:, None], cells, NEG_INF)
        e = emit[jnp.clip(i, 0, Lx_pad), jnp.clip(j, 0, Ly_pad)]
        return (e + cells, next1), cells

    _, diagonals = jax.lax.scan(
        step, (blank, blank), jnp.arange(Lx_pad + Ly_pad + 1), reverse=True)
    return _diagonals_to_rows(diagonals, window, Lx_pad, Ly_pad, NEG_INF)


# --- What the DPs call ---

def _window_for(emit, window):
    return (full_window(emit.shape[0] - 1, emit.shape[1] - 1)
            if window is None else window)


def cell_at(table, window, i, j):
    """table's cell (i, j), or NEG_INF if the window does not hold it."""
    b = j - jnp.asarray(window.lo)[i]
    ok = (b >= 0) & (b < window.width)
    return jnp.where(ok, table[i, jnp.clip(b, 0, window.width - 1)], NEG_INF)


def _forward(log_trans, state_types, emit, window, traversal, semiring, beam,
             collect, end=None):
    traversal = pick_traversal(traversal)
    if traversal == 'diagonal':
        return _forward_diagonals(log_trans, state_types, emit, window,
                                  semiring, beam, collect, end)
    return _forward_rows(log_trans, state_types, emit, window, semiring,
                         traversal == 'associative', beam, collect, end)


def forward_table(log_trans, state_types, emit, window=None, traversal='auto',
                  semiring=SUM, beam=None):
    """Forward (or, with ``MAX``, Viterbi) table, by row."""
    return _forward(log_trans, state_types, emit, _window_for(emit, window),
                    traversal, semiring, beam, 'cells')[1]


def backward_table(log_trans, state_types, emit, Lx, Ly, window=None,
                   traversal='auto', semiring=SUM):
    """Backward table, by row, for real lengths Lx and Ly."""
    window = _window_for(emit, window)
    traversal = pick_traversal(traversal)
    if traversal == 'diagonal':
        return _backward_diagonals(log_trans, state_types, emit, window, Lx, Ly,
                                   semiring)
    return _backward_rows(log_trans, state_types, emit, window, Lx, Ly,
                          semiring, traversal == 'associative')


def score_at_end(log_trans, state_types, end_cell, semiring=SUM):
    """Total (or best) log-probability, given the cell (Lx, Ly)."""
    to_end = log_trans[:, jnp.argmax(state_types == E)]
    return semiring.reduce(end_cell + to_end, axis=0)


def forward_score(log_trans, state_types, emit, Lx, Ly, window=None,
                  traversal='auto', semiring=SUM):
    """log P(x, y) alone. Keeps no table, only the current row or diagonals."""
    end_cell, _ = _forward(log_trans, state_types, emit,
                           _window_for(emit, window), traversal, semiring,
                           None, None, end=(Lx, Ly))
    return score_at_end(log_trans, state_types, end_cell, semiring)


def viterbi_sources(log_trans, state_types, emit, Lx, Ly, window=None,
                    traversal='auto'):
    """Best score, last state, and each cell's best predecessor states.

    Returns:
        score: log-probability of the best path.
        last_state: its last state before End.
        sources: int16, by row; ``sources[i, b, k]`` is the best predecessor of
            state k at cell (i, lo[i] + b).
    """
    end_cell, sources = _forward(log_trans, state_types, emit,
                                 _window_for(emit, window), traversal, MAX,
                                 None, 'sources', end=(Lx, Ly))
    final = end_cell + log_trans[:, jnp.argmax(state_types == E)]
    return jnp.max(final), jnp.argmax(final), sources


def zero_if_no_mass(log_prob, *outputs):
    """Zero ``outputs`` when the model gives the pair no probability.

    Whatever subtracts ``log_prob`` from a Forward or Backward term must end
    with this. With no probability mass, ``log_prob`` is the NEG_INF sentinel
    and so are the terms, so the subtraction is sentinel minus sentinel: the
    cancellation gives exp(0) = 1, and the DP returns a posterior of exactly
    1.0 at blocked cells plus a full set of expected transition counts. Those
    counts are finite and in range, so nothing downstream can tell them from
    real sufficient statistics, and the closed-form M-steps would consume them
    as such.

    Two ordinary parameter values reach this. t = 0 is a zero-length branch.
    ext -> 1 is the fragment-never-ends boundary, which r <- F/(F+E) hits
    exactly whenever E is zero. Measured on a 10x7 pair with trained TKF92
    parameters: ext=1.0 produced 25 expected transitions and t=0.0 produced
    127, both against log_prob = -1e30.

    The sentinel is not the cause and must not be replaced. Under -inf these
    same cases give NaN instead, and -inf also makes d(log_prob)/d(lambda)
    NaN, since logsumexp over a fully masked cell set has no finite derivative.

    The 0.5 is only a margin: log_prob comes from the Forward chart, which
    clamps. Real log-probabilities in this repository are a few thousand nats
    at most, so the test cannot fire on one.
    """
    has_mass = log_prob > 0.5 * NEG_INF
    return tuple(jnp.where(has_mass, out, jnp.zeros_like(out))
                 for out in outputs)


def expected_transitions(log_trans, state_types, emit, F, B, log_prob, Lx, Ly,
                         window=None):
    """Expected number of uses of each transition, from by-row tables.

    The caller must pass the result through ``zero_if_no_mass``.
    """
    window = _window_for(emit, window)
    Lx_pad, Ly_pad = emit.shape[0] - 1, emit.shape[1] - 1
    lo = jnp.asarray(window.lo)
    i = jnp.arange(Lx_pad + 1)[:, None]
    j = lo[:, None] + jnp.arange(window.width)

    def after(di, dj):
        """Emission plus Backward value at (i + di, j + dj)."""
        i2, j2 = i + di, j + dj
        row = jnp.clip(i2, 0, Lx_pad)
        b = j2 - lo[row]
        ok = ((i2 <= Lx_pad) & (j2 >= 0) & (j2 <= Ly_pad)
              & (b >= 0) & (b < window.width))
        value = (emit[row, jnp.clip(j2, 0, Ly_pad)]
                 + B[row, jnp.clip(b, 0, window.width - 1)])
        return jnp.where(ok[:, :, None], value, NEG_INF)

    target = _by_type(state_types, after(1, 1), after(0, 1), after(1, 0))
    log_n = F[:, :, :, None] + log_trans + target[:, :, None, :] - log_prob
    counts = jnp.exp(log_n).sum(axis=(0, 1))
    e_idx = jnp.argmax(state_types == E)
    last = cell_at(F, window, Lx, Ly) + log_trans[:, e_idx] - log_prob
    return counts.at[:, e_idx].add(jnp.exp(last))

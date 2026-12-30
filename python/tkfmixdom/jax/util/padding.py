"""Geometric-bin padding, and indexing of padded arrays, for every DP.

A jitted function is compiled once per input *shape*, so a DP called on raw
sequences recompiles for every new length. All DPs therefore run at a small set
of padded sizes. This module is the only place that decides what those sizes
are, pads to them, masks what was added, and cuts results back down.

The pattern for a DP::

    @jax.jit
    def _kernel(params, pair):                     # pair.Lx, pair.Ly are traced
        emit = mask_grid(emissions(pair.x, pair.y), pair.Lx, pair.Ly)
        ...
        return score, table

    def public(params, x, y):
        pair = pad_pair(x, y)                      # outside the jit
        score, table = _kernel(params, pair)
        return score, crop(table, pair.Lx + 1, pair.Ly + 1)

Two mistakes this is here to prevent:

* **Padding inside the jit.** The cache is keyed on the shape at the call, so a
  function that pads its own arguments still compiles once per raw length.
* **Padding or cropping a concrete array with jax.numpy.** Each distinct length
  compiles its own little pad or slice. Concrete arrays go through numpy here.

Under an outer ``jit``, ``vmap`` or ``grad`` the arrays are tracers and their
shapes are the outer caller's business; the same calls then pad with
``jax.numpy``, and a caller that has already padded passes the real lengths.
"""

import os
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# The log-probability of an impossible or padded cell. Finite on purpose: -inf
# makes the gradient of a logsumexp over masked cells NaN.
NEG_INF = -1e30


# --- Bins ---
#
# Every integer up to 4, then b_k = round(BIN_BASE * BIN_MULTIPLIER^k). The
# multiplier trades padding against compiles: at 1.2 a pair costs at most 1.44
# times its own cells. Where a kernel is expensive to compile, ask for every
# other bin (``stride=2``, a factor of 1.44 per axis) and not for a second list
# of sizes: a coarse bin is also a fine bin, so a DP that pads again inside
# leaves it alone, whereas two unrelated lists pad twice.
BIN_BASE = 4
BIN_MAX = 4096
BIN_MULTIPLIER = 1.2


def make_geom_bins(base=BIN_BASE, max_bin=BIN_MAX, multiplier=BIN_MULTIPLIER):
    """Strictly increasing, nearest-int-rounded geometric bins."""
    bins = [int(base)]
    val = float(base)
    while val < max_bin:
        val *= multiplier
        b = int(round(val))
        if b > bins[-1]:
            bins.append(b)
    if bins[-1] < max_bin:
        bins.append(int(max_bin))
    return bins


GEOM_BINS = [0, 1, 2, 3] + make_geom_bins()

# Doubling ladders for tree-shaped inputs, whose kernels are slow to compile.
LEAF_BINS = [4 * 2 ** k for k in range(11)]
COLUMN_BINS = [16 * 2 ** k for k in range(10)]

# The sizes of the batches that train_pfam makes: factors of 1.33 and 1.5, and
# half as many as GEOM_BINS. Training runs are tuned to fit in memory at these
# sizes. With every other GEOM_BINS entry instead, a length of 500 would go from
# 512 to 659, and a 2D table for it would be 1.7 times as large.
TRAINING_BINS = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
                 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]


def round_up(n, bins):
    """The smallest member of ``bins`` that is >= n; past the end, the next
    power of two."""
    n = max(int(n), 1)
    for b in bins:
        if b >= n:
            return int(b)
    return int(2 ** np.ceil(np.log2(n)))


def pad_to_training_bin(n):
    """Round a length up to its bin in ``TRAINING_BINS``. A length past the end
    is left as it is."""
    return next((b for b in TRAINING_BINS if b >= n), n)


def pad_to_bin(n, stride=1, capped=True):
    """Round a length up to its geometric bin. Never returns 0.

    Args:
        n: the real length.
        stride: use every ``stride``-th bin from ``BIN_BASE`` up.
        capped: obey ``TKFMIXDOM_MAX_PAD``.

    Setting ``TKFMIXDOM_MAX_PAD`` caps the result and rounds to multiples of 32
    below the cap. That fits large families on a small GPU at the price of more
    compiles. It is about the axes of a 2D pair-HMM matrix, and a longer
    sequence is an error.
    """
    n = max(int(n), 1)
    cap = os.environ.get('TKFMIXDOM_MAX_PAD') if capped else None
    if cap is not None:
        cap = int(cap)
        if n > cap:
            raise ValueError(
                f"pad_to_bin: n={n} exceeds TKFMIXDOM_MAX_PAD={cap}")
        return max(min(((n + 31) // 32) * 32, cap), 1)
    fine = round_up(n, GEOM_BINS)
    if stride <= 1:
        return fine
    for i, b in enumerate(GEOM_BINS):
        if b >= max(fine, BIN_BASE) and i % stride == 0:
            return b
    return fine


# --- Padding ---

def is_traced(*arrays):
    """True if any argument is a tracer, i.e. we are inside jit, vmap or grad."""
    return any(isinstance(a, jax.core.Tracer) for a in arrays)


def pad_array(arr, shape, fill=0):
    """Pad the leading axes of ``arr`` at the end, up to ``shape``.

    Concrete arrays are padded by numpy, so nothing is compiled.
    """
    widths = [(0, n - m) for n, m in zip(shape, arr.shape)]
    widths += [(0, 0)] * (arr.ndim - len(widths))
    if all(w == (0, 0) for w in widths):
        return arr
    if any(after < 0 for _, after in widths):
        raise ValueError(f"cannot pad shape {arr.shape} to {tuple(shape)}")
    xp = jnp if is_traced(arr) else np
    return xp.pad(arr if xp is jnp else np.asarray(arr), widths,
                  constant_values=fill)


def pad_seq(seq, target_len):
    """Pad a sequence to ``target_len`` with residue 0.

    Residue 0 is a real residue, so padded positions carry real emission
    probabilities until ``mask_grid`` or ``length_mask`` removes them.
    """
    if seq.shape[0] >= target_len:
        return seq
    return pad_array(seq, (target_len,))


class PaddedPair(NamedTuple):
    """Two sequences at bin sizes, with their real lengths (traced in a jit)."""
    x: Any
    y: Any
    Lx: Any
    Ly: Any


def _as_index(n):
    return n if is_traced(n) else np.int32(n)


def _as_sequence(seq):
    # One dtype, or int32 and int64 callers would each compile a kernel.
    return seq if is_traced(seq) else np.asarray(seq).astype(np.int32)


def pad_pair(x_seq, y_seq, real_Lx=None, real_Ly=None, stride=1):
    """Pad two sequences to their bins and record the real lengths.

    ``real_Lx`` and ``real_Ly`` are for a caller that has already padded.
    """
    if isinstance(x_seq, (list, tuple)):
        x_seq = np.asarray(x_seq)
    if isinstance(y_seq, (list, tuple)):
        y_seq = np.asarray(y_seq)
    Lx, Ly = x_seq.shape[0], y_seq.shape[0]
    return PaddedPair(
        pad_seq(_as_sequence(x_seq), pad_to_bin(Lx, stride)),
        pad_seq(_as_sequence(y_seq), pad_to_bin(Ly, stride)),
        _as_index(Lx if real_Lx is None else real_Lx),
        _as_index(Ly if real_Ly is None else real_Ly))


def pad_grid(table, pair, fill=NEG_INF):
    """Pad an (Lx+1, Ly+1, ...) table to the grid of a ``PaddedPair``."""
    return pad_array(table, (pair.x.shape[0] + 1, pair.y.shape[0] + 1), fill)


def pad_rows(table, fill=NEG_INF, stride=1):
    """Pad an (L, ...) table along its first axis. Returns (padded, L)."""
    L = table.shape[0]
    return (pad_array(table, (pad_to_bin(L, stride, capped=False),), fill),
            _as_index(L))


# --- Masking and indexing ---

def length_mask(padded_len, L):
    """(padded_len,) bools, True at real positions."""
    return jnp.arange(padded_len) < L


def grid_mask(Lx, Ly, Lx_pad, Ly_pad):
    """(Lx_pad+1, Ly_pad+1) bools, True where i <= Lx and j <= Ly."""
    return ((jnp.arange(Lx_pad + 1) <= Lx)[:, None]
            & (jnp.arange(Ly_pad + 1) <= Ly)[None, :])


def mask_grid(table, Lx, Ly, fill=NEG_INF):
    """Set every cell of an (Lx_pad+1, Ly_pad+1, ns) table outside the real
    (Lx, Ly) region to ``fill``."""
    keep = grid_mask(Lx, Ly, table.shape[0] - 1, table.shape[1] - 1)
    return jnp.where(keep[:, :, None], table, fill)


def crop(table, *sizes):
    """Cut the leading axes of a padded result down to ``sizes``.

    A concrete array is cut on the host, since a jax slice compiles once per
    size.
    """
    if all(int(n) == m for n, m in zip(sizes, table.shape)):
        return table
    cut = tuple(slice(0, int(n)) for n in sizes)
    if is_traced(table):
        return table[cut]
    # Not jnp.asarray, which compiles a copy for each new shape.
    return jax.device_put(np.ascontiguousarray(np.asarray(table)[cut]))


# --- Batches ---

def _batches(members, max_batch):
    """Cut a list into batches. Yields (batch, batch filled to a fixed size).

    The size is a power of two no larger than needed, so that a bucket of 3 and
    a bucket of 4 share a kernel and a bucket of 1 does not pay for 32.
    """
    size = min(max_batch,
               round_up(len(members), [2 ** k for k in range(20)]))
    for start in range(0, len(members), size):
        batch = members[start:start + size]
        yield batch, batch + [batch[-1]] * (size - len(batch))


def batch_rows(tables, max_batch, fill=NEG_INF, stride=1):
    """Group (L, ...) tables into padded batches. As ``batch_pairs``.

    Yields:
        (indices, (batch, L_pad, ...) array, (batch,) real lengths)
    """
    buckets = {}
    for n, table in enumerate(tables):
        size = pad_to_bin(len(table), stride, capped=False)
        buckets.setdefault(size, []).append(n)
    for _, members in sorted(buckets.items()):
        for batch, filled in _batches(members, max_batch):
            padded, lengths = zip(*(pad_rows(np.asarray(tables[n]), fill, stride)
                                    for n in filled))
            yield batch, np.stack(padded), np.stack(lengths)


def batch_pairs(pairs, max_batch, max_cells=None, stride=1):
    """Group pairs of sequences into padded batches of a few fixed shapes.

    Args:
        pairs: list of (x, y) integer sequences.
        max_batch: most pairs in a batch.
        max_cells: most padded cells (batch * Lx_pad * Ly_pad) in a batch.
        stride: passed to ``pad_to_bin``.

    Yields:
        (indices, PaddedPair) with a leading batch axis on every field.
        ``indices`` are positions in ``pairs``. The batch axis is a shape too,
        so a short batch is filled by repeating its last pair: use only the
        first ``len(indices)`` results.
    """
    buckets = {}
    for n, (x, y) in enumerate(pairs):
        key = (pad_to_bin(len(x), stride), pad_to_bin(len(y), stride))
        buckets.setdefault(key, []).append(n)
    for (Lx_pad, Ly_pad), members in sorted(buckets.items()):
        size = max_batch
        if max_cells is not None:
            size = min(size, max(1, max_cells // (Lx_pad * Ly_pad)))
        for batch, filled in _batches(members, size):
            padded = [pad_pair(np.asarray(pairs[n][0]), np.asarray(pairs[n][1]),
                               stride=stride) for n in filled]
            yield batch, PaddedPair(*(np.stack(f) for f in zip(*padded)))

"""Beam-pruned forward/backward algorithms for Pair HMMs.

Implements the beam Inside algorithm from the paper (Section 5) specialized
to regular grammars (Pair HMMs), where it reduces to beam Forward/Backward.

Features:
- Beam pruning: retain only states within log(Delta) of the max at each cell
- MSA envelope constraints: restrict DP to cells near a guide alignment
- Iterative envelope refinement: use output of one round as guide for next

When beam_width=inf and no envelope, reduces to exact forward_2d. The recursions
are those of ``dp.pair_kernels``: an envelope blocks the emissions of the cells
outside it.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import binary_dilation

from ..util.padding import (
    NEG_INF, crop, mask_grid, pad_array, pad_pair)
from ..util.precision import float64, in_float64
from . import pair_kernels as pk
from .hmm import pair_hmm_emissions, sample_path, viterbi_2d

# Below this a score means "no path". Scores of real paths are far above it.
_NO_PATH = NEG_INF + 100


def msa_to_envelope(x_len, y_len, msa_x_row, msa_y_row, band_width, gap_token=-1):
    """Convert an MSA guide alignment to a DP envelope.

    Given two rows of a guide MSA, extract the implied pairwise alignment
    and compute the set of (i, j) cells within band_width of the alignment
    diagonal.

    Args:
        x_len: length of sequence x (ungapped)
        y_len: length of sequence y (ungapped)
        msa_x_row: (L_msa,) aligned row for x (gap_token for gaps)
        msa_y_row: (L_msa,) aligned row for y (gap_token for gaps)
        band_width: half-width of band around guide alignment
        gap_token: gap character value

    Returns:
        envelope: (x_len+1, y_len+1) boolean array, True for allowed cells
    """
    msa_x_row = np.asarray(msa_x_row)
    msa_y_row = np.asarray(msa_y_row)
    L_msa = len(msa_x_row)

    # Cells (gi, gj) on the guide path, one per MSA column boundary.
    gi = np.append(np.cumsum(np.append(0, msa_x_row != gap_token)), x_len)
    gj = np.append(np.cumsum(np.append(0, msa_y_row != gap_token)), y_len)

    # Row i allows the columns within band_width of any guide cell whose row is
    # within band_width of i.
    near = np.abs(gi - np.arange(x_len + 1)[:, None]) <= band_width
    lo = np.where(near, gj, y_len).min(axis=1) - band_width
    hi = np.where(near, gj, 0).max(axis=1) + band_width
    columns = np.arange(y_len + 1)
    envelope = (columns >= lo[:, None]) & (columns <= hi[:, None])

    # Always include (0,0) and (x_len, y_len)
    envelope[0, 0] = True
    envelope[x_len, y_len] = True

    return envelope


def _inside(envelope, x_seq, y_seq):
    """(Lx+1, Ly+1) bools: the cells a path may use."""
    shape = (len(x_seq) + 1, len(y_seq) + 1)
    if envelope is None:
        return np.ones(shape, dtype=bool)
    envelope = np.asarray(envelope, dtype=bool)
    # Every path starts at (0, 0).
    return envelope if envelope[0, 0] else np.zeros(shape, dtype=bool)


@jax.jit
def _emissions(state_types, pair, sub_matrix, pi, inside):
    emit = pair_hmm_emissions(state_types, pair.x, pair.y, sub_matrix, pi)
    emit = mask_grid(emit, pair.Lx, pair.Ly)
    return jnp.where(inside[:, :, None], emit, NEG_INF)


@jax.jit
def _forward_kernel(log_trans, state_types, pair, sub_matrix, pi, inside, beam):
    emit = _emissions(state_types, pair, sub_matrix, pi, inside)
    F = pk.forward_table(log_trans, state_types, emit, beam=beam)
    log_prob = pk.score_at_end(log_trans, state_types, F[pair.Lx, pair.Ly])
    no_path = log_prob <= _NO_PATH
    return (jnp.where(no_path, NEG_INF, log_prob),
            jnp.where(F <= _NO_PATH, NEG_INF, F))


@jax.jit
def _posterior_kernel(log_trans, state_types, pair, sub_matrix, pi, inside, F,
                      log_prob):
    # Backward visits only the cells that survived the forward beam.
    active = jnp.any(F > _NO_PATH, axis=2)
    emit = _emissions(state_types, pair, sub_matrix, pi, inside & active)
    B = pk.backward_table(log_trans, state_types, emit, pair.Lx, pair.Ly)
    posteriors = jnp.exp(jnp.minimum(F + B - log_prob, 0))
    posteriors = jnp.where(F > _NO_PATH, posteriors, 0.0)
    return pk.zero_if_no_mass(log_prob, posteriors)[0]


def _beam_arguments(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                    envelope):
    pair = pad_pair(np.asarray(x_seq), np.asarray(y_seq))
    inside = _inside(envelope, x_seq, y_seq)
    padded = pad_array(inside, (pair.x.shape[0] + 1, pair.y.shape[0] + 1), False)
    return inside, (float64(log_trans), jnp.asarray(state_types), pair,
                    float64(sub_matrix), float64(pi), padded)


@in_float64
def beam_forward_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                    beam_log_width=np.inf, envelope=None):
    """Beam-pruned forward algorithm for a Pair HMM.

    Like forward_2d but with two optimizations:
    1. Beam pruning: at each cell, only retains states within beam_log_width
       of the maximum forward probability
    2. Envelope constraint: only computes cells where envelope[i,j] is True

    When beam_log_width=inf and envelope=None, equivalent to forward_2d.

    Args:
        log_trans: (n_states, n_states) log transition matrix
        state_types: (n_states,) state type codes
        x_seq: (Lx,) ancestor sequence
        y_seq: (Ly,) descendant sequence
        sub_matrix: (A, A) substitution probability matrix
        pi: (A,) equilibrium distribution
        beam_log_width: log beam width (prune states below max - beam_log_width)
        envelope: optional (Lx+1, Ly+1) boolean array

    Returns:
        log_prob: total log probability
        F: (Lx+1, Ly+1, n_states) forward table
        n_cells_computed: number of cells actually computed
    """
    inside, args = _beam_arguments(log_trans, state_types, x_seq, y_seq,
                                   sub_matrix, pi, envelope)
    log_prob, F = _forward_kernel(*args, float(beam_log_width))
    n_cells = int(inside.sum()) - int(inside[0, 0])
    return (float(log_prob),
            np.array(crop(F, len(x_seq) + 1, len(y_seq) + 1)), n_cells)


@in_float64
def beam_forward_backward_2d(log_trans, state_types, x_seq, y_seq,
                              sub_matrix, pi,
                              beam_log_width=np.inf, envelope=None):
    """Beam-pruned forward-backward for a Pair HMM.

    Runs beam forward, then backward restricted to cells that survived
    the forward beam. Returns posterior state probabilities.

    Args:
        Same as beam_forward_2d

    Returns:
        log_prob: total log probability
        posteriors: (Lx+1, Ly+1, n_states) posterior probabilities
        F: forward table
    """
    _, args = _beam_arguments(log_trans, state_types, x_seq, y_seq, sub_matrix,
                              pi, envelope)
    log_prob, F = _forward_kernel(*args, float(beam_log_width))
    posteriors = _posterior_kernel(*args, F, log_prob)
    shape = (len(x_seq) + 1, len(y_seq) + 1)
    return (float(log_prob), np.array(crop(posteriors, *shape)),
            np.array(crop(F, *shape)))


def iterative_beam_refinement(log_trans, state_types, x_seq, y_seq,
                               sub_matrix, pi,
                               beam_log_width=10.0, initial_band=5,
                               n_iterations=3, band_shrink=0.7):
    """Iterative beam refinement with tightening envelope.

    Starts with a wide band, runs beam forward to find the high-probability
    region, then uses the result to construct a tighter envelope for the
    next iteration.

    Args:
        log_trans, state_types, x_seq, y_seq, sub_matrix, pi: HMM params
        beam_log_width: log beam width for pruning
        initial_band: initial band width around the diagonal
        n_iterations: number of refinement iterations
        band_shrink: factor to shrink band each iteration

    Returns:
        log_prob: final log probability
        F: final forward table
        envelope: final envelope used
    """
    Lx = len(x_seq)
    Ly = len(y_seq)

    def diagonal_band(half_width):
        center = np.rint(np.arange(Lx + 1) * Ly / max(Lx, 1))
        return np.abs(np.arange(Ly + 1) - center[:, None]) <= half_width

    band = initial_band
    envelope = diagonal_band(band)
    log_prob = NEG_INF
    F = None

    for iteration in range(n_iterations):
        log_prob, F, _ = beam_forward_2d(
            log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
            beam_log_width, envelope)

        if log_prob <= _NO_PATH:
            # Expand envelope and retry
            band = int(band * 2)
            envelope = diagonal_band(band)
        elif iteration < n_iterations - 1:
            # New envelope: a box around every active cell
            band = max(2, int(band * band_shrink))
            envelope = binary_dilation(
                np.any(F > _NO_PATH, axis=2),
                structure=np.ones((2 * band + 1, 2 * band + 1), dtype=bool))

    return log_prob, F, envelope


@in_float64
def beam_viterbi_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                    envelope=None):
    """Band-constrained Viterbi for a Pair HMM.

    Like viterbi_2d but restricted to cells within the envelope.

    Args:
        log_trans, state_types, x_seq, y_seq, sub_matrix, pi: HMM params
        envelope: optional (Lx+1, Ly+1) boolean constraint

    Returns:
        log_prob: log probability of best path
        path: list of (i, j, state) tuples
    """
    _, args = _beam_arguments(log_trans, state_types, x_seq, y_seq, sub_matrix,
                              pi, envelope)
    log_trans, state_types = args[:2]
    log_prob, path = viterbi_2d(
        log_trans, state_types, x_seq, y_seq, None, None,
        log_emit_table=crop(_emissions(*args[1:]), len(x_seq) + 1,
                            len(y_seq) + 1))
    return float(log_prob), path


@in_float64
def beam_sample_traceback(log_trans, state_types, F, log_prob, x_seq, y_seq,
                          sub_matrix, pi, rng, envelope=None):
    """Stochastic traceback from a beam-pruned forward table.

    Samples an alignment path proportional to its posterior probability,
    restricted to cells that are active in the forward table.

    Args:
        log_trans: (n_states, n_states) log transition matrix
        state_types: (n_states,) state type codes
        F: (Lx+1, Ly+1, n_states) forward table from beam_forward_2d
        log_prob: total log probability
        x_seq, y_seq: sequences
        sub_matrix, pi: emission parameters
        rng: numpy RandomState for sampling
        envelope: optional (Lx+1, Ly+1) boolean constraint

    Returns:
        path: list of (i, j, state) tuples from start to end
    """
    if log_prob <= _NO_PATH:
        return []
    key = jax.random.PRNGKey(rng.randint(2 ** 31))
    inside = _inside(envelope, x_seq, y_seq)
    F = np.where(inside[:, :, None], float64(F), NEG_INF)
    path = sample_path(float64(log_trans), jnp.asarray(state_types), F,
                       len(x_seq), len(y_seq), key)
    # An envelope narrower than the one F was made with may allow no path.
    return path if all(inside[i, j] for i, j, _ in path) else []

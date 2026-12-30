"""Dynamic programming for Pair HMMs, in log space.

Every public DP here pads to geometric bins and calls one jitted kernel, so a
new sequence length inside a bin already seen compiles nothing. Padding, masks
and cropping are in ``util.padding``; the pair-HMM recursion is in
``dp.pair_kernels``.

====================  ==============================  =========================
                      1D (alignment given)            2D (full Pair HMM)
====================  ==============================  =========================
Forward               forward_1d,                     forward_2d,
                      forward_1d_associative          forward_log_prob_2d,
                                                      forward_2d_banded
Backward              backward_1d,                    backward_2d,
                      backward_1d_associative         backward_2d_banded
Forward-Backward      forward_backward_1d,            forward_backward_2d,
                      forward_backward_1d_associative forward_backward_2d_banded
Viterbi               viterbi_1d                      viterbi_2d,
                                                      viterbi_2d_banded
Sampling                                              sample_traceback_2d
====================  ==============================  =========================

The 1D functions scan along the alignment ('sequential') or use
``associative_scan`` ('associative': O(log L) depth, O(L n^2) memory). The 2D
functions take ``traversal=``: 'diagonal', 'associative', 'nested' or 'auto'.

All of them may also be called inside ``jit``, ``vmap`` or ``grad``. A caller
that batches should pad the sequences itself (``util.padding.batch_pairs``) and
pass the real lengths.
"""

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from ..core.params import S, M, I, D, E
from ..util.padding import (
    NEG_INF, crop, grid_mask, is_traced, length_mask, mask_grid, pad_array,
    pad_grid, pad_pair, pad_rows, pad_to_bin)
from ..util.padding import GEOM_BINS as _GEOM_BINS  # noqa: F401
from ..util.padding import pad_seq as _pad_seq  # noqa: F401
from . import pair_kernels as pk

# The names this module had for these before util.padding owned them.
_pad_to_bin = pad_to_bin


def _emit_mask(Lx, Ly, Lx_pad, Ly_pad, ns):
    """(Lx_pad+1, Ly_pad+1, ns) bools, True for real positions."""
    return jnp.broadcast_to(grid_mask(Lx, Ly, Lx_pad, Ly_pad)[:, :, None],
                            (Lx_pad + 1, Ly_pad + 1, ns))


def _find_e_idx(state_types):
    """Find the column index of the End state in the transition matrix.

    For TKF91/TKF92 (5 states), E is at index 4 (= E constant).
    For MixDom (22+ states), E is at index 1.
    """
    return jnp.argmax(state_types == E)


# --- Log-space utilities ---

def logsumexp_pair(a, b):
    """Stable log(exp(a) + exp(b))."""
    return jnp.logaddexp(a, b)


def safe_log(x):
    """Log that maps exact zeros to NEG_INF instead of -inf or log(1e-30)≈-69.

    Use this instead of jnp.log(jnp.maximum(x, 1e-30)) to get true NEG_INF
    for structurally-zero entries. This matters for padded Forward-Backward
    where NEG_INF emissions must fully block probability flow.

    JAX evaluates both branches of jnp.where, so the inner maximum(x, 1e-300)
    prevents domain errors in jnp.log without affecting the output (the where
    selects NEG_INF for those entries).
    """
    return jnp.where(x > 0, jnp.log(jnp.maximum(x, 1e-300)), NEG_INF)


# --- 1D: Pair HMM along a fixed alignment ---
#
# init_state and final_state do not emit: init_state leads into the first
# position, and final_state is reached after the last.
#
#   alpha_t[k] = log P(o_0, ..., o_t, s_t = k)
#   beta_t[k]  = log P(o_{t+1}, ..., o_{L-1}, end | s_t = k)
#   beta_{L-1}[k] = log_trans[k, final_state]
#
# The cores take emissions of shape (L_pad, n) with a traced real length L.

def _matmul(A, B, semiring):
    return semiring.reduce(A[..., :, :, None] + B[..., None, :, :], axis=-2)


def _start_1d(log_trans, log_emissions, init_state):
    dtype = jnp.result_type(log_trans, log_emissions)
    return jnp.full(log_trans.shape[0], NEG_INF, dtype).at[init_state].set(0.0)


def _forward_1d_core(log_trans, log_emissions, L, init_state, final_state,
                     scan_mode, semiring=pk.SUM):
    start = _start_1d(log_trans, log_emissions, init_state)
    if scan_mode == 'associative':
        transfers = log_trans[None, :, :] + log_emissions[:, None, :]
        prefix = jax.lax.associative_scan(
            lambda a, b: _matmul(a, b, semiring), transfers, axis=0)
        alphas = semiring.reduce(prefix + start[None, :, None], axis=1)
    elif scan_mode == 'sequential':
        def step(alpha, log_emit):
            alpha = semiring.reduce(alpha[:, None] + log_trans, axis=0) + log_emit
            return alpha, alpha
        _, alphas = jax.lax.scan(step, start, log_emissions)
    else:
        raise ValueError(f"unknown scan_mode {scan_mode!r}")
    log_prob = semiring.reduce(alphas[L - 1] + log_trans[:, final_state], axis=0)
    # An empty path goes straight from init_state to final_state.
    log_prob = jnp.where(L == 0, log_trans[init_state, final_state], log_prob)
    return log_prob, alphas


def _backward_1d_core(log_trans, log_emissions, L, final_state, scan_mode):
    n_states = log_trans.shape[0]
    to_end = log_trans[:, final_state].astype(
        jnp.result_type(log_trans, log_emissions))
    padded = ~length_mask(log_emissions.shape[0], L)
    if log_emissions.shape[0] == 1:
        return to_end[None, :]
    if scan_mode == 'associative':
        # Padded positions carry the identity, so a suffix product runs through
        # them unchanged.
        transfers = log_trans[None, :, :] + log_emissions[:, None, :]
        identity = jnp.where(jnp.eye(n_states, dtype=bool), 0.0, NEG_INF)
        transfers = jnp.where(padded[:, None, None], identity, transfers)
        suffix = jax.lax.associative_scan(
            lambda a, b: _matmul(b, a, pk.SUM), transfers[1:][::-1], axis=0)[::-1]
        betas = jax.nn.logsumexp(suffix + to_end[None, None, :], axis=2)
        return jnp.concatenate([betas, to_end[None, :]], axis=0)
    if scan_mode != 'sequential':
        raise ValueError(f"unknown scan_mode {scan_mode!r}")

    def step(beta, inputs):
        # log_emit and is_padded belong to position t + 1.
        log_emit, is_padded = inputs
        new = jax.nn.logsumexp(
            log_trans + log_emit[None, :] + beta[None, :], axis=1)
        new = jnp.where(is_padded, to_end, new)
        return new, new

    _, betas = jax.lax.scan(step, to_end, (log_emissions[1:], padded[1:]),
                            reverse=True)
    return jnp.concatenate([betas, to_end[None, :]], axis=0)


@partial(jax.jit, static_argnames=('scan_mode',))
def _forward_1d_kernel(log_trans, log_emissions, L, init_state, final_state,
                       scan_mode):
    return _forward_1d_core(log_trans, log_emissions, L, init_state,
                            final_state, scan_mode)


@partial(jax.jit, static_argnames=('scan_mode',))
def _backward_1d_kernel(log_trans, log_emissions, L, final_state, scan_mode):
    return _backward_1d_core(log_trans, log_emissions, L, final_state, scan_mode)


def _forward_1d(log_trans, log_emissions, init_state, final_state, scan_mode,
                seq_length=None):
    padded, L = pad_rows(log_emissions)
    if seq_length is not None:
        L = seq_length
    log_prob, alphas = _forward_1d_kernel(
        log_trans, padded, L, init_state, final_state, scan_mode)
    return log_prob, crop(alphas, log_emissions.shape[0])


def _backward_1d(log_trans, log_emissions, final_state, scan_mode):
    padded, L = pad_rows(log_emissions)
    betas = _backward_1d_kernel(log_trans, padded, L, final_state, scan_mode)
    return crop(betas, log_emissions.shape[0])


def forward_1d(log_trans, log_emissions, init_state=S, final_state=E):
    """Forward algorithm along a fixed alignment path.

    Args:
        log_trans: (n_states, n_states) log transition matrix
        log_emissions: (L, n_states) log emission probabilities at each position
        init_state: start state index (non-emitting)
        final_state: end state index (non-emitting)

    Returns:
        log_prob: total log probability
        alphas: (L, n_states) forward log probabilities
    """
    return _forward_1d(log_trans, log_emissions, init_state, final_state,
                       'sequential')


def forward_1d_associative(log_trans, log_emissions, init_state=S, final_state=E,
                           seq_length=None):
    """``forward_1d`` in O(log L) parallel depth and O(L n^2) memory.

    Args:
        seq_length: the real length, for emissions the caller has already
            padded. ``alphas`` then keeps the padded length.
    """
    return _forward_1d(log_trans, log_emissions, init_state, final_state,
                       'associative', seq_length)


def forward_1d_scan(log_trans, log_emissions, init_state=S, final_state=E,
                    seq_length=None):
    """``forward_1d_associative``, scanning: O(L) depth, O(L n + n^2) memory.

    For large state spaces the associative path's (L, n, n) products dominate
    memory under vmap (d3f3, n=47, L=1024).
    """
    return _forward_1d(log_trans, log_emissions, init_state, final_state,
                       'sequential', seq_length)


def backward_1d(log_trans, log_emissions, final_state=E):
    """Backward algorithm along a fixed alignment path.

    Returns:
        betas: (L, n_states) backward log probabilities
    """
    return _backward_1d(log_trans, log_emissions, final_state, 'sequential')


def backward_1d_associative(log_trans, log_emissions, final_state=E):
    """``backward_1d`` in O(log L) parallel depth and O(L n^2) memory."""
    return _backward_1d(log_trans, log_emissions, final_state, 'associative')


backward_1d_scan = backward_1d


@partial(jax.jit, static_argnames=('forward_only', 'scan_mode'))
def forward_backward_1d_padded(log_trans, log_emissions, seq_length,
                               init_state=S, final_state=E,
                               forward_only=False,
                               scan_mode='associative'):
    """Forward-Backward on emissions the caller has already padded.

    This is the kernel behind the other 1D Forward-Backward functions, and the
    one to vmap over a batch of pairs.

    Args:
        log_emissions: (L_pad, n_states), with NEG_INF at padded positions
        seq_length: the real length, which may be traced and may be 0
        forward_only: return log_prob alone
        scan_mode: 'associative' has O(log L) depth but holds (L, n, n)
            products per pair; 'sequential' has O(L) depth and O(L n + n^2)
            memory. Use 'sequential' when n is large: d3f3 (n=47, L=1024) over
            a batch of 200 spends about 1.8 GiB on the products alone.

    Returns:
        log_prob: total log probability
        posteriors: (L_pad, n_states) state probabilities, 0 where padded
        expected_trans: (n_states, n_states) expected transition counts
    """
    L_pad, n_states = log_emissions.shape
    L = seq_length
    log_prob, alphas = _forward_1d_core(
        log_trans, log_emissions, L, init_state, final_state, scan_mode)
    if forward_only:
        return log_prob
    betas = _backward_1d_core(log_trans, log_emissions, L, final_state, scan_mode)
    real = length_mask(L_pad, L)
    posteriors = jnp.where(real[:, None],
                           jnp.exp(alphas + betas - log_prob), 0.0)

    def uses_between(t):
        """P(s_t = i, s_{t+1} = j | data)."""
        log_n = (alphas[t][:, None] + log_trans + log_emissions[t + 1][None, :]
                 + betas[t + 1][None, :] - log_prob)
        return jnp.where(t + 1 < L, jnp.exp(log_n), 0.0)

    steps = jnp.arange(L_pad - 1)
    if scan_mode == 'sequential':
        # Accumulate, so as not to hold (L, n, n) here either.
        counts, _ = jax.lax.scan(
            lambda total, t: (total + uses_between(t), None),
            jnp.zeros((n_states, n_states), alphas.dtype), steps)
    else:
        counts = jnp.sum(jax.vmap(uses_between)(steps), axis=0)

    start = _start_1d(log_trans, log_emissions, init_state)
    counts = counts + jnp.exp(start[:, None] + log_trans + log_emissions[0][None, :]
                              + betas[0][None, :] - log_prob)
    counts = counts.at[:, final_state].add(
        jnp.exp(alphas[L - 1] + log_trans[:, final_state] - log_prob))

    empty = jnp.zeros_like(counts).at[init_state, final_state].set(1.0)
    counts = jnp.where(L == 0, empty, counts)
    return (log_prob, *pk.zero_if_no_mass(log_prob, posteriors, counts))


def _forward_backward_1d(log_trans, log_emissions, init_state, final_state,
                         scan_mode):
    padded, L = pad_rows(log_emissions)
    log_prob, posteriors, counts = forward_backward_1d_padded(
        log_trans, padded, L, init_state, final_state, scan_mode=scan_mode)
    return log_prob, crop(posteriors, log_emissions.shape[0]), counts


def forward_backward_1d(log_trans, log_emissions, init_state=S, final_state=E):
    """Forward-Backward along a fixed alignment path.

    When the state path itself is known, count its transitions directly instead.

    Returns:
        log_prob: total log probability
        posteriors: (L, n_states) posterior state probabilities
        expected_trans: (n_states, n_states) expected transition counts
    """
    return _forward_backward_1d(log_trans, log_emissions, init_state,
                                final_state, 'sequential')


def forward_backward_1d_associative(log_trans, log_emissions,
                                    init_state=S, final_state=E):
    """``forward_backward_1d`` in O(log L) parallel depth and O(L n^2) memory."""
    return _forward_backward_1d(log_trans, log_emissions, init_state,
                                final_state, 'associative')


@partial(jax.jit, static_argnames=('scan_mode',))
def viterbi_1d_padded(log_trans, log_emissions, seq_length, init_state=S,
                      final_state=E, scan_mode='sequential'):
    """Viterbi on emissions the caller has already padded.

    Returns:
        log_prob: log probability of the best path
        states: (L_pad,) its states, -1 where padded
    """
    L_pad, L = log_emissions.shape[0], seq_length
    log_prob, scores = _forward_1d_core(
        log_trans, log_emissions, L, init_state, final_state, scan_mode, pk.MAX)
    last = jnp.argmax(scores[L - 1] + log_trans[:, final_state])

    def step(state, t):
        # state is the one at position t + 1, or None yet if t + 1 >= L.
        state = jnp.where(t == L - 1, last,
                          jnp.argmax(scores[t] + log_trans[:, state]))
        return state, jnp.where(t < L, state, -1)

    _, states = jax.lax.scan(step, last, jnp.arange(L_pad), reverse=True)
    return log_prob, states


def viterbi_1d(log_trans, log_emissions, init_state=S, final_state=E,
               scan_mode='sequential'):
    """Best state path along a fixed alignment.

    Ties go to the lowest state index.

    Returns:
        log_prob: log probability of the best path
        states: (L,) its states
    """
    padded, L = pad_rows(log_emissions)
    log_prob, states = viterbi_1d_padded(log_trans, padded, L, init_state,
                                         final_state, scan_mode)
    return log_prob, crop(states, log_emissions.shape[0])


# --- 2D Pair HMM Forward-Backward ---
#
# Generic implementation for arbitrary Pair HMMs with M (match), I (insert),
# D (delete) state types. Takes precomputed emission log-probabilities.
# Works for TKF91, TKF92, MixDom, etc.


def _pair_hmm_emission(state_type, xi, yj, log_sub, log_pi):
    """Log emission probability for state_type at position (xi, yj)."""
    log_match = log_pi[xi] + log_sub[xi, yj]
    log_insert = log_pi[yj]
    log_delete = log_pi[xi]
    return jnp.where(
        state_type == M, log_match,
        jnp.where(state_type == I, log_insert,
                  jnp.where(state_type == D, log_delete, 0.0)))


def pair_hmm_emissions(state_types, x_seq, y_seq, sub_matrix, pi):
    """Precompute emission log-probabilities for a Pair HMM.

    Args:
        state_types: (ns,) state type codes (M=1, I=2, D=3)
        x_seq: (Lx,) ancestor sequence
        y_seq: (Ly,) descendant sequence
        sub_matrix: (A, A) substitution probability matrix
        pi: (A,) equilibrium distribution

    Returns:
        emit: (Lx+1, Ly+1, ns) log emission for each state at each grid position.
              Position (0,*) and (*,0) use dummy emissions (index 0).
    """
    ns = state_types.shape[0]
    log_sub = jnp.log(sub_matrix + 1e-30)
    log_pi = jnp.log(pi + 1e-30)

    # Pad to size 21 for wildcard support: index 20 gets log-prob 0 (prob 1)
    log_sub = jnp.pad(log_sub, ((0, 1), (0, 1)), constant_values=0.0)  # (21, 21)
    log_pi = jnp.pad(log_pi, (0, 1), constant_values=0.0)              # (21,)

    x_pad = jnp.concatenate([jnp.array([0]), x_seq])
    y_pad = jnp.concatenate([jnp.array([0]), y_seq])

    match_emit = log_pi[x_pad[:, None]] + log_sub[x_pad[:, None], y_pad[None, :]]  # (Lx+1, Ly+1)
    ins_emit = log_pi[y_pad]   # (Ly+1,)
    del_emit = log_pi[x_pad]   # (Lx+1,)

    # Build (Lx+1, Ly+1, ns) emission table
    is_M = (state_types == M)  # (ns,)
    is_I = (state_types == I)
    is_D = (state_types == D)

    emit = (is_M[None, None, :] * match_emit[:, :, None] +
            is_I[None, None, :] * ins_emit[None, :, None] +
            is_D[None, None, :] * del_emit[:, None, None])

    # Non-emitting states (S, E) get 0 emission
    is_emit = is_M | is_I | is_D
    emit = jnp.where(is_emit[None, None, :], emit, 0.0)

    return emit


def pair_hmm_emissions_per_class(state_types, x_seq, y_seq,
                                  class_sub_matrices, class_pis, class_dist,
                                  n_dom, n_frag):
    """Precompute emission log-probabilities with per-fragment class mixture.

    Each (domain d, fragment f) location's emissions are a log-mixture
    over per-fragment site classes:

        M[i, j, s] = log sum_c classdist[d, f, c] * class_pi[c, x[i]] *
                              class_P[c, x[i], y[j]]
        I[i, j, s] = log sum_c classdist[d, f, c] * class_pi[c, y[j]]
        D[i, j, s] = log sum_c classdist[d, f, c] * class_pi[c, x[i]]

    where d, f are derived from state s via the MixDom2 state layout
    (body_idx = s - 2, d = body_idx // (5 * n_frag),
     f = (body_idx % (5 * n_frag)) % n_frag).

    Args:
        state_types: (ns,) state type codes (M=1, I=2, D=3).
        x_seq, y_seq: (Lx,), (Ly,) integer sequences.
        class_sub_matrices: (C, A, A) per-class P(t) at the relevant t.
        class_pis: (C, A) per-class equilibrium.
        class_dist: (D, F, C) per-(domain, fragment) class distribution.
        n_dom, n_frag: model dimensions.

    Returns:
        emit: (Lx+1, Ly+1, ns) log emission for each state at each grid position.
    """
    ns = state_types.shape[0]
    A = class_sub_matrices.shape[-1]

    log_csubs = jnp.log(jnp.maximum(class_sub_matrices, 1e-30))  # (C, A, A)
    log_cpis = jnp.log(jnp.maximum(class_pis, 1e-30))            # (C, A)
    log_cd = jnp.where(class_dist > 0,
                       jnp.log(jnp.maximum(class_dist, 1e-300)),
                       NEG_INF)  # (D, F, C)

    # Pad to size 21 for wildcard support.
    log_csubs = jnp.pad(log_csubs, ((0, 0), (0, 1), (0, 1)),
                        constant_values=0.0)  # (C, 21, 21)
    log_cpis = jnp.pad(log_cpis, ((0, 0), (0, 1)),
                       constant_values=0.0)  # (C, 21)

    x_pad = jnp.concatenate([jnp.array([0]), x_seq])  # (Lx+1,)
    y_pad = jnp.concatenate([jnp.array([0]), y_seq])  # (Ly+1,)

    # Per-state (dom, frag) lookups → (ns,).
    dom_idx = jnp.zeros(ns, dtype=jnp.int32)
    frag_idx = jnp.zeros(ns, dtype=jnp.int32)
    body = jnp.arange(ns - 2)
    dom_idx = dom_idx.at[2:].set(body // (5 * n_frag))
    within_dom = body % (5 * n_frag)
    frag_idx = frag_idx.at[2:].set(within_dom % n_frag)

    # Per-state log w[s, c]: shape (ns, C). For S/E states the lookup
    # uses (0, 0) which is fine because is_emit masks them.
    state_log_w = log_cd[dom_idx, frag_idx, :]  # (ns, C)

    # Build per-class match emission table at each (i, j): log_cpis[c, x[i]]
    # + log_csubs[c, x[i], y[j]]. Shape (C, Lx+1, Ly+1).
    log_cpi_x = log_cpis[:, x_pad]                       # (C, Lx+1)
    log_csub_xy = log_csubs[:, x_pad][:, :, y_pad]       # (C, Lx+1, Ly+1)
    match_per_class = log_cpi_x[:, :, None] + log_csub_xy  # (C, Lx+1, Ly+1)
    log_cpi_y = log_cpis[:, y_pad]                       # (C, Ly+1)

    # logsumexp over c axis, computed via scan to avoid materialising the
    # (Lx+1, Ly+1, ns, C) intermediate tensor that the naïve broadcast
    # would build (108-class Annabel + 600x600 BAliBASE pair → 14.7 GiB,
    # OOMs an 11 GiB GPU). Scan reduces peak memory to O(Lx·Ly·ns).
    Lx_p = x_pad.shape[0]
    Ly_p = y_pad.shape[0]
    state_log_w_t = state_log_w.T  # (C, ns)

    def _scan_match(carry, inputs):
        match_c, log_w_c = inputs  # (Lx+1, Ly+1), (ns,)
        contrib = match_c[:, :, None] + log_w_c[None, None, :]  # (Lx+1, Ly+1, ns)
        return jnp.logaddexp(carry, contrib), None

    match_init = jnp.full((Lx_p, Ly_p, ns), NEG_INF, dtype=match_per_class.dtype)
    match_emit, _ = jax.lax.scan(
        _scan_match, match_init,
        (match_per_class, state_log_w_t))                # (Lx+1, Ly+1, ns)

    def _scan_ins(carry, inputs):
        cpi_y_c, log_w_c = inputs  # (Ly+1,), (ns,)
        contrib = cpi_y_c[:, None] + log_w_c[None, :]  # (Ly+1, ns)
        return jnp.logaddexp(carry, contrib), None

    ins_init = jnp.full((Ly_p, ns), NEG_INF, dtype=match_per_class.dtype)
    ins_emit, _ = jax.lax.scan(
        _scan_ins, ins_init, (log_cpi_y, state_log_w_t))  # (Ly+1, ns)

    def _scan_del(carry, inputs):
        cpi_x_c, log_w_c = inputs  # (Lx+1,), (ns,)
        contrib = cpi_x_c[:, None] + log_w_c[None, :]  # (Lx+1, ns)
        return jnp.logaddexp(carry, contrib), None

    del_init = jnp.full((Lx_p, ns), NEG_INF, dtype=match_per_class.dtype)
    del_emit, _ = jax.lax.scan(
        _scan_del, del_init, (log_cpi_x, state_log_w_t))  # (Lx+1, ns)

    is_M = (state_types == M)
    is_I = (state_types == I)
    is_D = (state_types == D)

    emit = (is_M[None, None, :] * match_emit +
            is_I[None, None, :] * ins_emit[None, :, :] +
            is_D[None, None, :] * del_emit[:, None, :])
    is_emit = is_M | is_I | is_D
    emit = jnp.where(is_emit[None, None, :], emit, 0.0)
    return emit


def pair_hmm_emissions_per_domain(state_types, x_seq, y_seq,
                                   sub_matrices, pis, n_dom, n_frag):
    """Precompute emission log-probabilities with per-domain substitution.

    Each domain d uses its own substitution matrix sub_matrices[d] and
    equilibrium distribution pis[d]. States are assigned to domains by
    position in the state vector: body state s has domain (s-2) // (5*n_frag).

    Args:
        state_types: (ns,) state type codes (M=1, I=2, D=3)
        x_seq: (Lx,) ancestor sequence
        y_seq: (Ly,) descendant sequence
        sub_matrices: (n_dom, A, A) per-domain substitution probability matrices
        pis: (n_dom, A) per-domain equilibrium distributions
        n_dom: number of domains
        n_frag: number of fragments per domain

    Returns:
        emit: (Lx+1, Ly+1, ns) log emission for each state at each grid position.
    """
    ns = state_types.shape[0]
    A = sub_matrices.shape[-1]

    log_subs = jnp.log(jnp.maximum(sub_matrices, 1e-30))  # (n_dom, A, A)
    log_pis = jnp.log(jnp.maximum(pis, 1e-30))           # (n_dom, A)

    # Pad to size 21 for wildcard support: index 20 gets log-prob 0 (prob 1)
    log_subs = jnp.pad(log_subs, ((0, 0), (0, 1), (0, 1)), constant_values=0.0)  # (n_dom, 21, 21)
    log_pis = jnp.pad(log_pis, ((0, 0), (0, 1)), constant_values=0.0)             # (n_dom, 21)

    x_pad = jnp.concatenate([jnp.array([0]), x_seq])
    y_pad = jnp.concatenate([jnp.array([0]), y_seq])

    # Domain index for each state: SS=0, EE=0, body state s → (s-2)//(5*n_frag)
    dom_idx = jnp.zeros(ns, dtype=jnp.int32)
    body = jnp.arange(ns - 2)
    dom_idx = dom_idx.at[2:].set(body // (5 * n_frag))

    # Per-state log_pi and log_sub via domain lookup
    state_log_pi = log_pis[dom_idx]      # (ns, A)
    state_log_sub = log_subs[dom_idx]    # (ns, A, A)

    # Match: log_pi[dom, x[i]] + log_sub[dom, x[i], y[j]]
    # = state_log_pi[s, x[i]] + state_log_sub[s, x[i], y[j]]
    match_emit = (state_log_pi[:, x_pad][:, :, None] +
                  state_log_sub[:, x_pad][:, :, y_pad])  # (ns, Lx+1, Ly+1)
    match_emit = match_emit.transpose(1, 2, 0)  # (Lx+1, Ly+1, ns)

    # Insert: log_pi[dom, y[j]]
    ins_emit = state_log_pi[:, y_pad].T  # (Ly+1, ns)

    # Delete: log_pi[dom, x[i]]
    del_emit = state_log_pi[:, x_pad].T  # (Lx+1, ns)

    is_M = (state_types == M)
    is_I = (state_types == I)
    is_D = (state_types == D)

    emit = (is_M[None, None, :] * match_emit +
            is_I[None, None, :] * ins_emit[None, :, :] +
            is_D[None, None, :] * del_emit[:, None, :])

    is_emit = is_M | is_I | is_D
    emit = jnp.where(is_emit[None, None, :], emit, 0.0)

    return emit


def pair_hmm_emissions_per_fragtype(state_types, x_seq, y_seq, sub_matrices, pis):
    """Emission log-probabilities for a MixFrag pair HMM with one substitution model per fragtype.

    State order is that of ``make_mixfrag_pair_hmm``: S, M_1..M_F, I_1..I_F, D_1..D_F, E (F = sub_matrices.shape[0]).
    M_f emits (x_i, y_j) with probability pi_f[x_i] * sub_f[x_i, y_j]; I_f emits y_j with pi_f[y_j]; D_f emits x_i
    with pi_f[x_i]; S and E are silent. Residue index A (wildcard) emits with probability 1, as in
    ``pair_hmm_emissions_per_domain``.

    Args:
        state_types: (3F+2,) state type codes
        x_seq, y_seq: (Lx,), (Ly,) integer sequences
        sub_matrices: (F, A, A) per-fragtype substitution probability matrices P_f(t)
        pis: (F, A) per-fragtype equilibrium distributions
    Returns:
        emit: (Lx+1, Ly+1, 3F+2) log emission for each state at each grid position.
    """
    ns = state_types.shape[0]
    F = sub_matrices.shape[0]
    log_subs = jnp.log(jnp.maximum(sub_matrices, 1e-30))
    log_pis = jnp.log(jnp.maximum(pis, 1e-30))
    log_subs = jnp.pad(log_subs, ((0, 0), (0, 1), (0, 1)), constant_values=0.0)   # (F, A+1, A+1)
    log_pis = jnp.pad(log_pis, ((0, 0), (0, 1)), constant_values=0.0)             # (F, A+1)
    x_pad = jnp.concatenate([jnp.array([0]), x_seq])
    y_pad = jnp.concatenate([jnp.array([0]), y_seq])
    # fragtype of each state: S -> 0, M_f/I_f/D_f -> f, E -> 0
    frag_idx = jnp.zeros(ns, dtype=jnp.int32)
    # Explicit int32 cast: under x64 the arange is int64 and the scatter into
    # the int32 frag_idx raised a FutureWarning (incompatible scatter types).
    frag_idx = frag_idx.at[1:ns - 1].set((jnp.arange(ns - 2) % F).astype(jnp.int32))
    state_log_pi = log_pis[frag_idx]      # (ns, A+1)
    state_log_sub = log_subs[frag_idx]    # (ns, A+1, A+1)
    match_emit = (state_log_pi[:, x_pad][:, :, None] + state_log_sub[:, x_pad][:, :, y_pad]).transpose(1, 2, 0)
    ins_emit = state_log_pi[:, y_pad].T   # (Ly+1, ns)
    del_emit = state_log_pi[:, x_pad].T   # (Lx+1, ns)
    is_M = (state_types == M); is_I = (state_types == I); is_D = (state_types == D)
    emit = (is_M[None, None, :] * match_emit + is_I[None, None, :] * ins_emit[None, :, :] + is_D[None, None, :] * del_emit[:, None, :])
    return jnp.where((is_M | is_I | is_D)[None, None, :], emit, 0.0)


def pair_hmm_emissions_constrained_per_domain(state_types, state_seq,
                                                anc_chars, desc_chars,
                                                sub_matrices, pis,
                                                n_dom, n_frag):
    """JAX-native 1D constrained per-domain emissions for the alignment-
    aware (MSA-guided) DP.

    The alignment fixes per-column state type (M=1, I=2, D=3); only states
    of matching type get non-NEG_INF emissions at each column. This is the
    JAX-jittable, autograd-friendly counterpart to
    `mixdom_constrained_emissions_vectorized` (NumPy) in the train.constrained
    module — it yields the same per-(column, state) log-prob table but
    runs inside @jax.jit and supports custom_vjp.

    Inputs are filled-length: anc_chars[ℓ] is meaningful at columns where
    state_seq[ℓ] ∈ {M, D}; desc_chars[ℓ] at columns where state_seq[ℓ] ∈
    {M, I}. At the other type's positions the array entry is ignored (still
    indexed safely; the type mask zeroes its contribution).

    Args:
        state_types: (ns,) MixDom state type codes (M=1, I=2, D=3)
        state_seq: (L,) per-column state-type code (M=1, I=2, D=3)
        anc_chars: (L,) ancestor char per column (valid at M / D)
        desc_chars: (L,) descendant char per column (valid at M / I)
        sub_matrices: (n_dom, A, A) per-domain substitution probability matrices
        pis: (n_dom, A) per-domain equilibrium distributions
        n_dom: number of domains
        n_frag: fragments per domain

    Returns:
        log_emit: (L, ns) per-column-per-state log emission probability,
                  with NEG_INF at type-mismatched (column-state) entries.
    """
    ns = state_types.shape[0]

    log_subs = jnp.log(jnp.maximum(sub_matrices, 1e-30))   # (n_dom, A, A)
    log_pis = jnp.log(jnp.maximum(pis, 1e-30))             # (n_dom, A)

    # Wildcard padding (index 20 → log-prob 0 = prob 1) for parity with the
    # 2D path.
    log_subs = jnp.pad(log_subs, ((0, 0), (0, 1), (0, 1)),
                        constant_values=0.0)               # (n_dom, 21, 21)
    log_pis = jnp.pad(log_pis, ((0, 0), (0, 1)),
                       constant_values=0.0)                # (n_dom, 21)

    # Per-state domain lookup. SS=0, EE=0; body s → (s-2)//(5*n_frag).
    dom_idx = jnp.zeros(ns, dtype=jnp.int32)
    body = jnp.arange(ns - 2)
    dom_idx = dom_idx.at[2:].set(body // (5 * n_frag))

    state_log_pi = log_pis[dom_idx]                        # (ns, A_pad)
    state_log_sub = log_subs[dom_idx]                      # (ns, A_pad, A_pad)

    # Index into anc/desc per-column. Out-of-domain chars are clamped via the
    # subsequent type mask, so we don't need to filter here.
    anc_int = jnp.asarray(anc_chars, dtype=jnp.int32)
    desc_int = jnp.asarray(desc_chars, dtype=jnp.int32)

    # match_emit[ℓ, s] = log_pi[dom(s), anc[ℓ]] + log_sub[dom(s), anc[ℓ], desc[ℓ]].
    # Direct fancy indexing avoids the (ns, L, L) intermediate that the
    # naive cross-product would build.
    match_pi = state_log_pi[:, anc_int]                     # (ns, L)
    match_sub_diag = state_log_sub[:, anc_int, desc_int]    # (ns, L)
    match_emit = (match_pi + match_sub_diag).T              # (L, ns)

    # Insert: log_pi[dom(s), desc[ℓ]] at I-type columns.
    ins_emit = state_log_pi[:, desc_int].T                  # (L, ns)

    # Delete: log_pi[dom(s), anc[ℓ]] at D-type columns.
    del_emit = state_log_pi[:, anc_int].T                   # (L, ns)

    is_M_state = (state_types == M)                         # (ns,)
    is_I_state = (state_types == I)
    is_D_state = (state_types == D)

    is_M_col = (state_seq == M)                             # (L,)
    is_I_col = (state_seq == I)
    is_D_col = (state_seq == D)

    # (state, column) match: column type == state type.
    M_mask = is_M_col[:, None] & is_M_state[None, :]        # (L, ns)
    I_mask = is_I_col[:, None] & is_I_state[None, :]
    D_mask = is_D_col[:, None] & is_D_state[None, :]

    log_emit = jnp.where(M_mask, match_emit, NEG_INF)
    log_emit = jnp.where(I_mask, ins_emit, log_emit)
    log_emit = jnp.where(D_mask, del_emit, log_emit)

    return log_emit


def pair_hmm_emissions_constrained(state_types, state_seq,
                                     anc_chars, desc_chars,
                                     sub_matrices, pis, n_dom, n_frag,
                                     classdist=None,
                                     class_sub_matrices=None,
                                     class_pis=None):
    """Unified JAX 1D constrained emission builder. Dispatches between
    `pair_hmm_emissions_constrained_per_domain` (MixDom1) and
    `pair_hmm_emissions_constrained_per_class` (MixDom2 with site-class
    mixture) based on whether the classdist + per-class arguments are
    provided. Same role as `mixdom_constrained_emissions_vectorized` in
    `train.constrained` but JAX-native (jit + grad compatible).

    Args:
        state_types, state_seq, anc_chars, desc_chars, n_dom, n_frag:
            see pair_hmm_emissions_constrained_per_domain.
        sub_matrices, pis: per-domain (n_dom, A, A) / (n_dom, A) — used
            when classdist is None.
        classdist: optional (n_dom, n_frag, C). When provided, the
            per-class arguments must also be provided; the per-domain
            arguments are ignored.
        class_sub_matrices: (C, A, A).
        class_pis: (C, A).

    Returns:
        log_emit: (L, ns).
    """
    if classdist is not None and class_sub_matrices is not None and class_pis is not None:
        return pair_hmm_emissions_constrained_per_class(
            state_types, state_seq, anc_chars, desc_chars,
            class_sub_matrices, class_pis, classdist, n_dom, n_frag)
    return pair_hmm_emissions_constrained_per_domain(
        state_types, state_seq, anc_chars, desc_chars,
        sub_matrices, pis, n_dom, n_frag)


def pair_hmm_emissions_constrained_per_class(state_types, state_seq,
                                               anc_chars, desc_chars,
                                               class_sub_matrices, class_pis,
                                               class_dist, n_dom, n_frag):
    """JAX-native 1D constrained per-fragment-per-class emissions for the
    MixDom2 alignment-aware DP.

    Same I/O shape as `pair_hmm_emissions_constrained_per_domain` but
    each (domain, fragment) location's emissions are a log-mixture over
    per-fragment site classes:

        M[ℓ, s] = logsumexp_c(log classdist[d, f, c] +
                               log class_pis[c, anc[ℓ]] +
                               log class_subs[c, anc[ℓ], desc[ℓ]])
        I[ℓ, s] = logsumexp_c(log classdist[d, f, c] +
                               log class_pis[c, desc[ℓ]])
        D[ℓ, s] = logsumexp_c(log classdist[d, f, c] +
                               log class_pis[c, anc[ℓ]])

    where (d, f) are derived from state s via the MixDom2 state layout.

    Args:
        state_types: (ns,) state type codes (M=1, I=2, D=3)
        state_seq:   (L,) per-column state-type code (M=1, I=2, D=3)
        anc_chars:   (L,) ancestor char per column (valid at M / D)
        desc_chars:  (L,) descendant char per column (valid at M / I)
        class_sub_matrices: (C, A, A) per-class P(t)
        class_pis:   (C, A) per-class equilibrium
        class_dist:  (n_dom, n_frag, C) per-(domain, fragment) class distribution
        n_dom, n_frag: model dimensions

    Returns:
        log_emit: (L, ns)
    """
    ns = state_types.shape[0]
    n_cls = class_pis.shape[0]
    A = class_sub_matrices.shape[-1]

    log_csubs = jnp.log(jnp.maximum(class_sub_matrices, 1e-30))    # (C, A, A)
    log_cpis = jnp.log(jnp.maximum(class_pis, 1e-30))              # (C, A)
    log_cd = jnp.where(class_dist > 0,
                        jnp.log(jnp.maximum(class_dist, 1e-300)),
                        NEG_INF)                                    # (D, F, C)

    log_csubs = jnp.pad(log_csubs, ((0, 0), (0, 1), (0, 1)),
                         constant_values=0.0)                       # (C, 21, 21)
    log_cpis = jnp.pad(log_cpis, ((0, 0), (0, 1)),
                        constant_values=0.0)                        # (C, 21)

    # Per-state (dom, frag) lookup
    dom_idx = jnp.zeros(ns, dtype=jnp.int32)
    frag_idx = jnp.zeros(ns, dtype=jnp.int32)
    body = jnp.arange(ns - 2)
    dom_idx = dom_idx.at[2:].set(body // (5 * n_frag))
    within_dom = body % (5 * n_frag)
    frag_idx = frag_idx.at[2:].set(within_dom % n_frag)

    state_log_w = log_cd[dom_idx, frag_idx, :]                     # (ns, C)

    anc_int = jnp.asarray(anc_chars, dtype=jnp.int32)
    desc_int = jnp.asarray(desc_chars, dtype=jnp.int32)

    # Per-class per-column log-prob (vectorised fancy indexing).
    cls_match_emit = (log_cpis[:, anc_int]
                      + log_csubs[:, anc_int, desc_int])           # (C, L)
    cls_ins_emit = log_cpis[:, desc_int]                            # (C, L)
    cls_del_emit = log_cpis[:, anc_int]                             # (C, L)

    def _logsumexp_c(class_emit):
        """logsumexp over c of (state_log_w[s, c] + class_emit[c, ℓ]).

        Builds a (ns, C, L) combined-log tensor and reduces over c using
        the standard subtract-max trick. For ns·C·L ≈ 47·27·1024 = 1.3 M
        entries × 4 bytes = 5 MB this is small; the only concern would
        be unusually huge ns·C·L which is not a regime we care about
        for Pfam.
        """
        combined = (state_log_w[:, :, None]
                    + class_emit[None, :, :])                      # (ns, C, L)
        cmax = jnp.max(combined, axis=1, keepdims=True)            # (ns, 1, L)
        shifted = combined - cmax
        return cmax[:, 0, :] + jnp.log(jnp.sum(jnp.exp(shifted), axis=1))

    match_emit = _logsumexp_c(cls_match_emit).T                    # (L, ns)
    ins_emit = _logsumexp_c(cls_ins_emit).T
    del_emit = _logsumexp_c(cls_del_emit).T

    is_M_state = (state_types == M)
    is_I_state = (state_types == I)
    is_D_state = (state_types == D)
    is_M_col = (state_seq == M)
    is_I_col = (state_seq == I)
    is_D_col = (state_seq == D)

    M_mask = is_M_col[:, None] & is_M_state[None, :]
    I_mask = is_I_col[:, None] & is_I_state[None, :]
    D_mask = is_D_col[:, None] & is_D_state[None, :]

    log_emit = jnp.where(M_mask, match_emit, NEG_INF)
    log_emit = jnp.where(I_mask, ins_emit, log_emit)
    log_emit = jnp.where(D_mask, del_emit, log_emit)
    return log_emit


def mask_emissions_match_aligned(emit, state_types, match_positions_i, match_positions_j):
    """Mask 2D emission table to constrain matches to training alignment positions.

    For match-aligned training: match states can only fire at (i,j) positions
    from the training alignment. Insert/delete states are unconstrained.

    Args:
        emit: (Lx+1, Ly+1, ns) log emission table (already computed)
        state_types: (ns,) state type array (S=0, M=1, I=2, D=3, E=4)
        match_positions_i: (n_matches,) int array of x-sequence positions (0-indexed)
        match_positions_j: (n_matches,) int array of y-sequence positions (0-indexed)
            Pad both with -1, which allows nothing: no match ends at (0, 0).

    Returns:
        masked_emit: (Lx+1, Ly+1, ns) with match emissions at non-match positions set to NEG_INF
    """
    Lx1, Ly1, ns = emit.shape

    # Build boolean mask: True at grid positions (i+1, j+1) for each match
    # (grid is 1-indexed: position 0 is the boundary row/col)
    match_mask = jnp.zeros((Lx1, Ly1), dtype=bool)
    match_mask = match_mask.at[match_positions_i + 1, match_positions_j + 1].set(True)

    # For match states (state_types == M): set emission to NEG_INF where match_mask is False
    is_match_state = (state_types == M)  # (ns,)

    # Penalty: NEG_INF where (is_match_state AND NOT match_mask)
    penalty = jnp.where(
        is_match_state[None, None, :] & ~match_mask[:, :, None],
        NEG_INF,
        0.0
    )

    return emit + penalty


def mask_emissions_match_pinned(emit, state_types, match_positions_i, match_positions_j):
    """Mask a 2D emission table so every path is forced THROUGH each training
    match: the path must enter cell (i+1, j+1) by the diagonal (M) step for
    every match (i, j), and M states may fire nowhere else.

    ``mask_emissions_match_aligned`` only restricts where M may fire; a path
    may still skip a match cell with an insert + delete.  Here, in addition,
    every M/I/D emission is set to NEG_INF at any cell (i', j') with
    ``(i' < i+1) != (j' < j+1)`` for some match (i, j) — the cells a
    monotone path would have to visit to bypass the diagonal step
    (i, j) -> (i+1, j+1).  Matches must be monotone (as alignment columns
    are); padding slots holding -1 constrain nothing.

    Args:
        emit: (Lx+1, Ly+1, ns) log emission table (already computed)
        state_types: (ns,) state type array (S=0, M=1, I=2, D=3, E=4)
        match_positions_i: (n_matches,) int array of x positions (0-indexed; -1 = pad)
        match_positions_j: (n_matches,) int array of y positions (0-indexed; -1 = pad)

    Returns:
        masked_emit: (Lx+1, Ly+1, ns)
    """
    Lx1, Ly1, ns = emit.shape
    emit = mask_emissions_match_aligned(emit, state_types,
                                        match_positions_i, match_positions_j)
    mi1 = jnp.asarray(match_positions_i, dtype=jnp.int32) + 1  # (n,)
    mj1 = jnp.asarray(match_positions_j, dtype=jnp.int32) + 1
    rows = jnp.arange(Lx1, dtype=jnp.int32)[:, None]            # (Lx1, 1)
    passed = mi1[None, :] <= rows                               # (Lx1, n)
    # Row i' may only use columns j' with lo(i') <= j' < hi(i'):
    #   lo = max over matches already passed (mi1 <= i') of mj1  (pad -> 0)
    #   hi = min over matches not yet passed (mi1 > i') of mj1   (none -> Ly1)
    lo = jnp.max(jnp.where(passed, mj1[None, :], 0), axis=1)    # (Lx1,)
    hi = jnp.min(jnp.where(passed, Ly1, mj1[None, :]), axis=1)  # (Lx1,)
    cols = jnp.arange(Ly1, dtype=jnp.int32)[None, :]            # (1, Ly1)
    allowed = (cols >= lo[:, None]) & (cols < hi[:, None])      # (Lx1, Ly1)
    emitting = (state_types == M) | (state_types == I) | (state_types == D)
    penalty = jnp.where(emitting[None, None, :] & ~allowed[:, :, None],
                        NEG_INF, 0.0)
    return emit + penalty


# --- 2D: full Pair HMM ---

def _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table):
    """Emission table on the padded grid, NEG_INF outside the real lengths."""
    emit = (pair_hmm_emissions(state_types, pair.x, pair.y, sub_matrix, pi)
            if log_emit_table is None else log_emit_table)
    return mask_grid(emit, pair.Lx, pair.Ly)


def _pad_2d(x_seq, y_seq, log_emit_table, real_Lx=None, real_Ly=None):
    pair = pad_pair(x_seq, y_seq, real_Lx, real_Ly)
    if log_emit_table is not None:
        log_emit_table = pad_grid(log_emit_table, pair)
    return pair, log_emit_table


@partial(jax.jit, static_argnames=('traversal',))
def _forward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                       log_emit_table, window, traversal):
    emit = _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table)
    window = window or pk.full_window(emit.shape[0] - 1, emit.shape[1] - 1)
    F = pk.forward_table(log_trans, state_types, emit, window, traversal)
    end_cell = pk.cell_at(F, window, pair.Lx, pair.Ly)
    return pk.score_at_end(log_trans, state_types, end_cell), F


@partial(jax.jit, static_argnames=('traversal',))
def _forward_log_prob_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                                log_emit_table, window, traversal):
    emit = _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table)
    return pk.forward_score(log_trans, state_types, emit, pair.Lx, pair.Ly,
                            window, traversal)


@partial(jax.jit, static_argnames=('traversal',))
def _backward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                        log_emit_table, window, traversal):
    emit = _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table)
    return pk.backward_table(log_trans, state_types, emit, pair.Lx, pair.Ly,
                             window, traversal)


@partial(jax.jit, static_argnames=('traversal',))
def _forward_backward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                                log_emit_table, window, traversal):
    emit = _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table)
    window = window or pk.full_window(emit.shape[0] - 1, emit.shape[1] - 1)
    F = pk.forward_table(log_trans, state_types, emit, window, traversal)
    B = pk.backward_table(log_trans, state_types, emit, pair.Lx, pair.Ly,
                          window, traversal)
    log_prob = pk.score_at_end(
        log_trans, state_types, pk.cell_at(F, window, pair.Lx, pair.Ly))
    posteriors = jnp.exp(F + B - log_prob)
    counts = pk.expected_transitions(log_trans, state_types, emit, F, B,
                                     log_prob, pair.Lx, pair.Ly, window)
    return (log_prob, *pk.zero_if_no_mass(log_prob, posteriors, counts))


@partial(jax.jit, static_argnames=('traversal',))
def _viterbi_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                       log_emit_table, window, traversal):
    emit = _emissions_2d(state_types, pair, sub_matrix, pi, log_emit_table)
    return pk.viterbi_sources(log_trans, state_types, emit, pair.Lx, pair.Ly,
                              window, traversal)


def forward_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
               log_emit_table=None, traversal='auto'):
    """Forward algorithm for a Pair HMM.

    For log P(x, y) alone use ``forward_log_prob_2d``, which keeps no table.

    Args:
        log_trans: (n_states, n_states) log transition matrix
        state_types: (n_states,) state types (S/M/I/D/E)
        x_seq: (Lx,) ancestor sequence (integer indices)
        y_seq: (Ly,) descendant sequence (integer indices)
        sub_matrix: (A, A) substitution matrix P(t)
        pi: (A,) equilibrium frequencies
        log_emit_table: optional (Lx+1, Ly+1, n_states) log emissions, used
            instead of sub_matrix and pi
        traversal: see ``dp.pair_kernels``

    Returns:
        log_prob: total log probability P(x, y)
        F: (Lx+1, Ly+1, n_states) forward table
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table)
    log_prob, F = _forward_2d_kernel(log_trans, state_types, pair, sub_matrix,
                                     pi, table, None, traversal)
    return log_prob, crop(F, len(x_seq) + 1, len(y_seq) + 1)


def forward_log_prob_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                        log_emit_table=None, real_Lx=None, real_Ly=None,
                        traversal='auto'):
    """log P(x, y) under a Pair HMM, in memory linear in the lengths.

    Args: as ``forward_backward_2d``.
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table, real_Lx, real_Ly)
    return _forward_log_prob_2d_kernel(log_trans, state_types, pair, sub_matrix,
                                       pi, table, None, traversal)


def backward_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                log_emit_table=None, traversal='auto'):
    """Backward algorithm for a Pair HMM.

    Returns:
        B: (Lx+1, Ly+1, n_states) backward table
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table)
    B = _backward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi, table,
                            None, traversal)
    return crop(B, len(x_seq) + 1, len(y_seq) + 1)


def forward_backward_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                        log_emit_table=None, real_Lx=None, real_Ly=None,
                        forward_only=False, traversal='auto'):
    """Forward-Backward for a Pair HMM.

    Args:
        log_trans: (n_states, n_states) log transition matrix
        state_types: (n_states,) state types (S/M/I/D/E)
        x_seq: (Lx,) ancestor sequence (integer indices)
        y_seq: (Ly,) descendant sequence (integer indices)
        sub_matrix: (A, A) substitution matrix P(t)
        pi: (A,) equilibrium frequencies
        log_emit_table: optional (Lx+1, Ly+1, n_states) log emissions, used
            instead of sub_matrix and pi, e.g. for per-domain or per-class
            emissions. Only the shapes of x_seq and y_seq matter then.
        real_Lx, real_Ly: the real lengths, for a caller that has already padded
            the sequences, as under vmap. They may be traced.
        forward_only: return log_prob alone, in linear memory
        traversal: see ``dp.pair_kernels``

    Returns:
        log_prob: total log probability
        posteriors: (Lx_pad+1, Ly_pad+1, n_states) posterior state
            probabilities, 0 outside the real region
        expected_trans: (n_states, n_states) expected transition counts
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table, real_Lx, real_Ly)
    kernel = (_forward_log_prob_2d_kernel if forward_only
              else _forward_backward_2d_kernel)
    return kernel(log_trans, state_types, pair, sub_matrix, pi, table, None,
                  traversal)


def _follow_sources(state_types, sources, lo, last_state, Lx, Ly):
    """The best path, from the best predecessor of every cell and state."""
    types, sources, lo, state = jax.device_get(
        (state_types, sources, lo, last_state))
    i, j, k = Lx, Ly, int(state)
    path = []
    while i > 0 or j > 0:
        path.append((i, j, k))
        prev = int(sources[i, j - lo[i], k])
        if types[k] == M and i > 0 and j > 0:
            i, j, k = i - 1, j - 1, prev
        elif types[k] == I and j > 0:
            j, k = j - 1, prev
        elif types[k] == D and i > 0:
            i, k = i - 1, prev
        else:
            # Only a pair with no feasible path gets here.
            break
    path.append((0, 0, int(S)))
    path.reverse()
    return path


def viterbi_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
               log_emit_table=None, traversal='auto'):
    """Viterbi algorithm for a Pair HMM.

    The DP is jitted and the traceback runs on the host, so this cannot be
    called inside a jit; ``pair_kernels.viterbi_sources`` can. Ties go to the
    lowest state index.

    Returns:
        log_prob: log probability of best path
        traceback: list of (i, j, state) tuples
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table)
    log_prob, last_state, sources = _viterbi_2d_kernel(
        log_trans, state_types, pair, sub_matrix, pi, table, None, traversal)
    lo = np.zeros(pair.x.shape[0] + 1, np.int32)
    return log_prob, _follow_sources(state_types, sources, lo, last_state,
                                     len(x_seq), len(y_seq))


@jax.jit
def _sample_path_kernel(log_trans, state_types, F, Lx, Ly, rng_key):
    """Sample a state path from a forward table.

    Returns (i, j, k) for each step back from (Lx, Ly), and which steps are on
    the path. One uniform draw per step.
    """
    def draw(key, scores):
        probs = jnp.exp(scores - jax.nn.logsumexp(scores))
        return jax.random.choice(key, scores.shape[0], p=probs)

    rng_key, subkey = jax.random.split(rng_key)
    last = draw(subkey, F[Lx, Ly] + log_trans[:, _find_e_idx(state_types)])

    def step(carry, _):
        i, j, k, active, key = carry
        active = active & ((i > 0) | (j > 0))
        st = state_types[k]
        di = ((st == M) | (st == D)).astype(i.dtype)
        dj = ((st == M) | (st == I)).astype(j.dtype)
        feasible = (di + dj > 0) & (i >= di) & (j >= dj)
        key, subkey = jax.random.split(key)
        i2, j2 = jnp.maximum(i - di, 0), jnp.maximum(j - dj, 0)
        k2 = draw(subkey, F[i2, j2] + log_trans[:, k])
        return (i2, j2, k2, active & feasible, key), (i, j, k, active)

    n_steps = F.shape[0] + F.shape[1]
    _, steps = jax.lax.scan(
        step, (jnp.asarray(Lx), jnp.asarray(Ly), last, True, rng_key), None,
        length=n_steps)
    return steps


_sample_paths_kernel = jax.jit(
    jax.vmap(_sample_path_kernel, in_axes=(None, None, None, None, None, 0)))


def sample_paths(log_trans, state_types, F, Lx, Ly, rng_keys):
    """Sample one path per key from a forward table, padded or not.

    Returns:
        paths: a list of (i, j, state) tuples per key, from (0, 0, S)
    """
    F = pad_array(F, [pad_to_bin(n - 1) + 1 for n in F.shape[:2]], NEG_INF)
    i, j, k, active = jax.device_get(_sample_paths_kernel(
        log_trans, state_types, F, np.int32(Lx), np.int32(Ly), rng_keys))
    steps = np.stack([i, j, k], axis=-1)
    return [[(0, 0, int(S))] + [tuple(s) for s in path[on][::-1].tolist()]
            for path, on in zip(steps, active)]


def sample_path(log_trans, state_types, F, Lx, Ly, rng_key):
    """Sample one path from a forward table. See ``sample_paths``."""
    return sample_paths(log_trans, state_types, F, Lx, Ly, rng_key[None])[0]


def sample_traceback_2d(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                        rng_key, log_emit_table=None, traversal='auto'):
    """Stochastic Forward traceback: sample a path proportional to probability.

    Args:
        log_trans, state_types, x_seq, y_seq, sub_matrix, pi: as forward_2d
        rng_key: JAX random key

    Returns:
        log_prob: total forward log-probability
        path: sampled path as list of (i, j, state) tuples
    """
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table)
    log_prob, F = _forward_2d_kernel(log_trans, state_types, pair, sub_matrix,
                                     pi, table, None, traversal)
    return log_prob, sample_path(log_trans, state_types, F, len(x_seq),
                                 len(y_seq), rng_key)


# --- 2D, banded ---
#
# Row i keeps the columns within W = pad_to_bin(band_width) of band_center[i].
# Banded tables have shape (Lx_pad+1, 2W+1, n_states): entry (i, b) is the cell
# (i, band_center[i] - W + b).

def _pad_banded(x_seq, y_seq, log_emit_table, band_center, band_width):
    if is_traced(x_seq, y_seq, band_center):
        raise TypeError("banded DP lays out its band on the host, so it cannot "
                        "be called inside jit or vmap on traced sequences")
    pair, table = _pad_2d(x_seq, y_seq, log_emit_table)
    window = pk.band_window(band_center, pad_to_bin(band_width), len(x_seq),
                            len(y_seq), pair.x.shape[0], pair.y.shape[0])
    return pair, table, window


def forward_2d_banded(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                      band_center, band_width, log_emit_table=None,
                      traversal='auto'):
    """Banded forward algorithm for a Pair HMM.

    Args:
        log_trans, state_types, x_seq, y_seq, sub_matrix, pi, log_emit_table:
            as forward_2d
        band_center: (Lx+1,) array, for each i the expected j position
        band_width: int, half-width of band, rounded up to a bin W

    Returns:
        log_prob: total log probability of the paths inside the band
        F_bands: (Lx_pad+1, 2W+1, n_states) banded forward table
    """
    pair, table, window = _pad_banded(x_seq, y_seq, log_emit_table, band_center,
                                      band_width)
    return _forward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                              table, window, traversal)


def backward_2d_banded(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                       band_center, band_width, log_emit_table=None,
                       traversal='auto'):
    """Banded backward algorithm for a Pair HMM.

    Returns:
        B_bands: (Lx_pad+1, 2W+1, n_states) banded backward table
    """
    pair, table, window = _pad_banded(x_seq, y_seq, log_emit_table, band_center,
                                      band_width)
    return _backward_2d_kernel(log_trans, state_types, pair, sub_matrix, pi,
                               table, window, traversal)


def forward_backward_2d_banded(log_trans, state_types, x_seq, y_seq,
                               sub_matrix, pi, band_center, band_width,
                               log_emit_table=None, traversal='auto'):
    """Banded forward-backward for a Pair HMM.

    Returns:
        log_prob: total log probability
        posteriors_bands: (Lx_pad+1, 2W+1, n_states) posterior probabilities
        expected_trans: (n_states, n_states) expected transition counts
    """
    pair, table, window = _pad_banded(x_seq, y_seq, log_emit_table, band_center,
                                      band_width)
    return _forward_backward_2d_kernel(log_trans, state_types, pair, sub_matrix,
                                       pi, table, window, traversal)


def viterbi_2d_banded(log_trans, state_types, x_seq, y_seq, sub_matrix, pi,
                      band_center, band_width, log_emit_table=None,
                      traversal='auto'):
    """Best path that stays inside the band.

    Returns:
        log_prob: log probability of that path
        traceback: list of (i, j, state) tuples
    """
    pair, table, window = _pad_banded(x_seq, y_seq, log_emit_table, band_center,
                                      band_width)
    log_prob, last_state, sources = _viterbi_2d_kernel(
        log_trans, state_types, pair, sub_matrix, pi, table, window, traversal)
    return log_prob, _follow_sources(state_types, sources, window.lo, last_state,
                                     len(x_seq), len(y_seq))


def msa_to_band_center(msa_x_row, msa_y_row, Lx, gap_token=-1):
    """Convert MSA guide alignment to band center array for banded DP.

    Args:
        msa_x_row: (L_msa,) aligned row for x (gap_token for gaps)
        msa_y_row: (L_msa,) aligned row for y (gap_token for gaps)
        Lx: length of sequence x (ungapped)
        gap_token: gap character value (default -1)

    Returns:
        band_center: (Lx+1,) int array, for each i the expected j position
    """
    msa_x_row = np.asarray(msa_x_row)
    msa_y_row = np.asarray(msa_y_row)

    guide = [(0, 0)]
    xi, yj = 0, 0
    for col in range(len(msa_x_row)):
        if int(msa_x_row[col]) != gap_token:
            xi += 1
        if int(msa_y_row[col]) != gap_token:
            yj += 1
        guide.append((xi, yj))

    band_center = np.zeros(Lx + 1, dtype=np.int32)
    guide_idx = 0
    for i in range(Lx + 1):
        while guide_idx < len(guide) - 1 and guide[guide_idx][0] < i:
            guide_idx += 1
        band_center[i] = guide[guide_idx][1]

    return jnp.array(band_center)

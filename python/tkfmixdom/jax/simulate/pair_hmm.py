"""Generic pair HMM simulator via backward-guided forward sampling.

Works with any CompiledModel that provides a transition matrix and state types.
Correctly samples from P(y|x) for arbitrary pair HMMs (TKF91, TKF92, MixDom).

The algorithm:
1. Compute backward structural probabilities B(s, ai) — the probability of
   consuming all remaining ancestor characters and reaching E, starting from
   state s at ancestor position ai.
2. Forward sample: at each step, weight transitions by B to get exact
   conditional distribution P(next_state | current_state, remaining_ancestor).
"""

import numpy as np
import jax.random as jr

from ..core.params import S, M, I, D, E
from ..dp.hmm import NEG_INF, backward_1d
from ..util.precision import in_float64


@in_float64
def backward_structural_log(tau, state_types, ancestor, sub_pi):
    """Log backward structural probabilities for a generic pair HMM.

    log B(s, ai) = log probability of consuming ancestor[ai:] and reaching E,
    starting from state s at position ai, summed over descendants.

    An insert stays at ai, so B(., ai) = tau_I B(., ai) + rhs, where tau_I keeps
    only the transitions into insert states. Solving for B(., ai) leaves an
    ordinary 1D HMM over the ancestor with transitions (1 - tau_I)^-1 tau, which
    dp.hmm runs. In log space: the probabilities themselves underflow for
    ancestors longer than a few hundred residues.

    Args:
        tau: (N, N) transition matrix
        state_types: (N,) array of S/M/I/D/E codes
        ancestor: (L,) ancestor character indices
        sub_pi: (A,) equilibrium distribution (for marginalizing x emissions)

    Returns:
        log_B: (L+1, N), -inf where impossible
    """
    tau = np.array(tau, dtype=np.float64)
    types = np.asarray(state_types)
    ancestor = np.asarray(ancestor, dtype=int)
    N, L = len(tau), len(ancestor)
    e_idx = int(np.where(types == E)[0][0])
    tau[e_idx] = 0.0                                    # nothing follows End

    through_inserts = np.linalg.inv(np.eye(N) - tau * (types == I))
    consume = through_inserts @ (tau * ((types == M) | (types == D)))
    finish = through_inserts @ tau[:, e_idx]

    # State N stands for "ancestor consumed, End reached". Position 0 emits
    # nothing and position ai emits ancestor[ai-1].
    trans = np.zeros((N + 1, N + 1))
    trans[:N, :N] = consume
    trans[:N, N] = finish
    with np.errstate(divide='ignore'):
        log_trans = np.maximum(np.log(np.maximum(trans, 0.0)), NEG_INF)
        log_pi = np.maximum(np.log(np.asarray(sub_pi, np.float64)), NEG_INF)
    emit = np.repeat(np.append(0.0, log_pi[ancestor])[:, None], N + 1, axis=1)
    log_B = np.array(backward_1d(log_trans, emit, final_state=N))[:, :N]
    log_B[L, e_idx] = 0.0
    return np.where(log_B > 0.5 * NEG_INF, log_B, -np.inf)


def backward_structural(tau, state_types, ancestor, sub_pi):
    """``exp(backward_structural_log(...))``. Underflows for a long ancestor."""
    return np.exp(backward_structural_log(tau, state_types, ancestor, sub_pi))


def simulate_pair_hmm(rng, ancestor, tau, state_types, sub_matrix, sub_pi):
    """Simulate a descendant sequence from a generic pair HMM.

    Uses backward-guided forward sampling to sample from P(y|x).

    Args:
        rng: JAX PRNG key
        ancestor: (L,) integer array of ancestor characters
        tau: (N, N) transition matrix (rows sum to 1 for non-E states)
        state_types: (N,) array of S/M/I/D/E codes
        sub_matrix: (A, A) substitution probability matrix P(y|x)
        sub_pi: (A,) equilibrium distribution

    Returns:
        descendant: (L',) integer array
        alignment: list of (anc_idx_or_None, desc_idx_or_None) pairs
        state_path: list of state indices visited (excluding S and E)
    """
    tau_np = np.array(tau)
    sub_np = np.array(sub_matrix)
    pi_np = np.array(sub_pi)
    ancestor_np = np.array(ancestor, dtype=int)
    N = tau_np.shape[0]
    A = pi_np.shape[0]
    L = len(ancestor_np)

    log_B = backward_structural_log(tau_np, state_types, ancestor_np, sub_pi)
    with np.errstate(divide='ignore'):
        log_tau = np.log(tau_np)
    types = np.array(state_types)
    consuming = (types == M) | (types == D)
    s_idx, e_idx = (int(np.where(types == t)[0][0]) for t in (S, E))

    # Seed numpy RNG
    rng_np = int(jr.fold_in(rng, 0)[0])
    np_rng = np.random.RandomState(rng_np % (2**31))

    descendant = []
    alignment = []
    state_path = []
    ai = 0  # ancestor position
    state = s_idx

    while True:
        # Backward-guided transition weights. The ancestor residue's own
        # probability multiplies every consuming state, but no insert.
        log_weights = np.full(N, -np.inf)
        log_weights[types == I] = (log_tau[state] + log_B[ai])[types == I]
        if ai < L:
            log_weights[consuming] = (
                log_tau[state] + np.log(pi_np[ancestor_np[ai]])
                + log_B[ai + 1])[consuming]
        else:
            log_weights[e_idx] = log_tau[state, e_idx]

        best = log_weights.max()
        if best == -np.inf:
            raise ValueError(
                f"no path from state {state} consumes ancestor[{ai}:] "
                f"(length {L}) and reaches End")
        weights = np.exp(log_weights - best)
        next_state = np_rng.choice(N, p=weights / weights.sum())

        if next_state == e_idx:
            break

        st_type = int(types[next_state])
        state_path.append(next_state)

        if st_type == M:
            # Match: consume x, emit y
            old_char = ancestor_np[ai]
            new_char = np_rng.choice(A, p=sub_np[old_char])
            desc_idx = len(descendant)
            descendant.append(new_char)
            alignment.append((ai, desc_idx))
            ai += 1
        elif st_type == D:
            # Delete: consume x, no y
            alignment.append((ai, None))
            ai += 1
        elif st_type == I:
            # Insert: emit y, don't consume x
            new_char = np_rng.choice(A, p=pi_np)
            desc_idx = len(descendant)
            descendant.append(new_char)
            alignment.append((None, desc_idx))

        state = next_state

    import jax.numpy as jnp
    return jnp.array(descendant, dtype=jnp.int32), alignment, state_path


def simulate_pair_from_model(rng, model, params, max_len=1000):
    """Simulate an ancestor-descendant pair from a CompiledModel.

    1. Sample ancestor from stationary distribution (geometric length, chars from pi)
    2. Sample descendant via backward-guided forward sampling through pair HMM

    Args:
        rng: JAX PRNG key
        model: CompiledModel instance (has build_trans method)
        params: parameter dict for the model
        max_len: maximum ancestor length

    Returns:
        ancestor: (L,) integer array
        descendant: (L',) integer array
        alignment: list of (anc_idx_or_None, desc_idx_or_None) pairs
        state_path: list of state indices visited
    """
    import jax.numpy as jnp
    from ..core.ctmc import transition_matrix

    rng1, rng2 = jr.split(rng)

    # Get model matrices
    tau, state_types = model.build_trans(params)
    sub_matrix = transition_matrix(params['Q'], params['t'])
    pi = params['pi']

    # For stationary ancestor length, need κ = λ/μ
    # Use top-level rates (main_ins/main_del for MixDom, ins_rate/del_rate for TKF91/92)
    if 'main_ins' in params:
        ins_rate = params['main_ins']
        del_rate = params['main_del']
    else:
        ins_rate = params['ins_rate']
        del_rate = params['del_rate']

    from .simulate import simulate_stationary_sequence
    ancestor = simulate_stationary_sequence(rng1, ins_rate, del_rate, pi, max_len)

    # Simulate descendant
    descendant, alignment, state_path = simulate_pair_hmm(
        rng2, ancestor, tau, state_types, sub_matrix, pi)

    return ancestor, descendant, alignment, state_path

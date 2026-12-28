"""Validate MixDom distillation by comparing adjacency statistics.

Test 1: Simulation comparison
  - Simulate sequence pairs from full MixDom pair HMM
  - Simulate from order-1 HMM (distilled model)
  - Compare adjacency tuple counts

Test 2: Analytic check
  - Verify order-1 simulation matches analytic expected adjacencies
    from the normalized HMM transition probabilities
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from tkfmixdom.jax.models.mixdom import (
    build_nested_trans, state_types, n_states,
    MM, MI, MD, II, DD, SS_STATE, EE_STATE,
)
from tkfmixdom.jax.distill.maraschino import (
    distill_mixdom, normalize_freqs_hmm,
    bdi_params, tkf91_trans,
    build_rate_matrix, transition_probs, eigen_decompose,
    transition_probs_from_eigen,
    gamma_rates,
)
from tkfmixdom.jax.core.params import S, M, I, D, E

# State type names for adjacency reporting
STATE_NAMES = {M: 'M', I: 'I', D: 'D'}
ADJ_TYPES = ['MM', 'MI', 'MD', 'IM', 'II', 'ID', 'DM', 'DI', 'DD']


def make_small_params(n_dom=2, AA=4, seed=42):
    """Create small synthetic MixDom params for testing."""
    rng = np.random.RandomState(seed)

    # Rates
    lam0 = 0.3
    mu0 = 0.5
    lam = np.array([0.4, 0.6][:n_dom])
    mu = np.array([0.7, 0.9][:n_dom])

    # Domain weights
    v = np.array([0.4, 0.6][:n_dom])
    v = v / v.sum()

    # Extension rates
    r = np.array([0.3, 0.5][:n_dom])

    # Per-domain equilibrium distributions
    pi_raw = rng.dirichlet(np.ones(AA), size=n_dom)
    pi = pi_raw.astype(np.float64)

    # Exchangeability matrix (shared)
    S_raw = rng.exponential(1.0, size=(AA, AA))
    S_exch = (S_raw + S_raw.T) / 2
    np.fill_diagonal(S_exch, 0.0)

    return {
        'lam0': jnp.float64(lam0),
        'mu0': jnp.float64(mu0),
        'lam': jnp.array(lam, dtype=jnp.float64),
        'mu': jnp.array(mu, dtype=jnp.float64),
        'v': jnp.array(v, dtype=jnp.float64),
        'r': jnp.array(r, dtype=jnp.float64),
        'S_exch': jnp.array(S_exch, dtype=jnp.float64),
        'pi': jnp.array(pi, dtype=jnp.float64),
        'alpha_gamma': jnp.float64(2.0),
        'frag_weights': None,
        'r_frags': None,
        'site_weights': None,
        'pi_classes': None,
    }


def domain_of_state(state_idx, n_dom, n_frag):
    """Get domain index for a body state."""
    if state_idx < 2:
        return -1  # S or E
    body = state_idx - 2
    block_size = 5 * n_frag
    return body // block_size


def uv_of_state(state_idx, n_dom, n_frag):
    """Get compound state type (MM/MI/MD/II/DD) for a body state."""
    if state_idx < 2:
        return -1
    body = state_idx - 2
    block_size = 5 * n_frag
    within = body % block_size
    return within // n_frag


def emission_type_of_uv(uv):
    """Map compound state UV to emission type M/I/D."""
    return [M, I, D, I, D][uv]


def simulate_full_mixdom(rng, params, tau, n_classes, n_pairs, AA):
    """Simulate pairs from the full MixDom pair HMM and collect adjacency stats.

    Returns:
        adj_counts: dict mapping ('MM', 'MI', ...) to total count
        total_steps: total number of emitting steps
    """
    n_dom = params['lam'].shape[0]
    n_frag = 1  # nFrag=1 for simplicity

    # Build transition matrix
    frag_weights = jnp.ones((n_dom, n_frag)) / n_frag
    ext_rates = params['r'][:, None] * jnp.ones((n_dom, n_frag))

    chi, state_map = build_nested_trans(
        params['lam0'], params['mu0'], tau,
        params['lam'], params['mu'], params['v'],
        frag_weights, ext_rates)
    chi_np = np.array(chi, dtype=np.float64)

    stypes = state_types(n_dom, n_frag)
    stypes_np = np.array(stypes)

    N = chi_np.shape[0]

    # Build per-domain substitution matrices
    S_exch = params['S_exch']
    pis = params['pi']
    rate_mults = gamma_rates(params['alpha_gamma'], n_classes)

    P_domains = np.zeros((n_dom, AA, AA))
    for d in range(n_dom):
        Q = build_rate_matrix(S_exch, pis[d])
        eigvals, eigvecs, sqrt_pi = eigen_decompose(Q, pis[d])
        Ps = []
        for rho in np.array(rate_mults):
            P = transition_probs_from_eigen(eigvals, eigvecs, sqrt_pi, rho * tau)
            Ps.append(np.array(P))
        P_domains[d] = np.mean(Ps, axis=0)

    pis_np = np.array(pis, dtype=np.float64)

    # Initialize adjacency counts for the 9 transition types
    # We count transitions between emitting states
    adj_counts = {k: 0.0 for k in ADJ_TYPES}
    total_steps = 0

    np_rng = np.random.RandomState(int(rng[0]) % (2**31))

    for pair_idx in range(n_pairs):
        # Sample ancestor from stationary distribution
        kappa0 = float(params['lam0'] / params['mu0'])
        pi_mix = np.array(jnp.sum(params['v'][:, None] * pis, axis=0))

        # Geometric length
        u = np_rng.random()
        if kappa0 < 1e-10:
            anc_len = 0
        else:
            anc_len = int(np.floor(np.log(u) / np.log(kappa0)))
        anc_len = min(anc_len, 500)

        if anc_len == 0:
            continue

        # Sample ancestor characters
        ancestor = np_rng.choice(AA, size=anc_len, p=pi_mix)

        # Backward-guided forward sampling through full MixDom
        # Use the pair_hmm simulator approach
        from tkfmixdom.jax.simulate.pair_hmm import backward_structural

        B = backward_structural(chi_np, stypes_np, ancestor, pi_mix)

        # Forward sample
        state = 0  # SS
        ai = 0
        prev_emit_type = None  # S

        while True:
            weights = np.zeros(N)
            for s_next in range(N):
                if s_next == 0:  # can't go back to SS
                    continue
                st = stypes_np[s_next]
                if s_next == 1:  # EE
                    if ai == anc_len:
                        weights[s_next] = chi_np[state, s_next]
                elif st == M or st == D:  # consumes ancestor
                    if ai < anc_len:
                        px = pi_mix[ancestor[ai]]
                        weights[s_next] = chi_np[state, s_next] * px * B[ai + 1, s_next]
                elif st == I:  # insert
                    weights[s_next] = chi_np[state, s_next] * B[ai, s_next]

            w_sum = weights.sum()
            if w_sum < 1e-30:
                break
            probs = weights / w_sum
            next_state = np_rng.choice(N, p=probs)

            if next_state == 1:  # EE
                # Count S->E or prev->E transition
                break

            st = int(stypes_np[next_state])
            current_emit_type = st  # M, I, or D

            # Record adjacency
            if prev_emit_type is not None:
                key = STATE_NAMES[prev_emit_type] + STATE_NAMES[current_emit_type]
                adj_counts[key] += 1.0

            prev_emit_type = current_emit_type
            total_steps += 1

            if st == M or st == D:
                ai += 1

            state = next_state

    return adj_counts, total_steps


def simulate_order1(rng_seed, hmm_probs, params, tau, n_classes, n_pairs, AA):
    """Simulate pairs from the order-1 distilled HMM and collect adjacency stats.

    The order-1 model transitions are:
      From M(a,b): p_mm[a,b,a',b'], p_mi[a,b,b'], p_md[a,b,a'], p_me[a,b]
      From I(x,y): p_im[x,y,a',b'], p_ii[x,y,y'], p_id[x,y,a'], p_ie[x,y]
      From D(x,y): p_dm[x,y,a',b'], p_di[x,y,y'], p_dd[x,y,a'], p_de[x,y]
      From S:      p_sm[a',b'], p_si[x,y], p_sd[a',y'], p_se

    Returns:
        adj_counts: dict mapping transition type to count
    """
    pis = params['pi']
    pi_mix = np.array(jnp.sum(params['v'][:, None] * pis, axis=0))
    kappa0 = float(params['lam0'] / params['mu0'])

    # Extract HMM probs as numpy
    p = {k: np.array(v, dtype=np.float64) for k, v in hmm_probs.items()
         if isinstance(v, (jnp.ndarray, np.ndarray))}
    p_se = float(hmm_probs['p_se'])

    # Singlet model
    sing_trans = np.array(hmm_probs['singlet_trans'], dtype=np.float64)
    sing_start = np.array(hmm_probs['singlet_start'], dtype=np.float64)
    sing_end = np.array(hmm_probs['singlet_end'], dtype=np.float64)

    adj_counts = {k: 0.0 for k in ADJ_TYPES}
    np_rng = np.random.RandomState(rng_seed)

    for pair_idx in range(n_pairs):
        # Sample ancestor from singlet model
        # Start: sample first char from sing_start
        anc = []
        a = np_rng.choice(AA, p=sing_start)
        anc.append(a)
        while True:
            # Continue or end
            probs = np.concatenate([sing_trans[a], [sing_end[a]]])
            choice = np_rng.choice(AA + 1, p=probs)
            if choice == AA:
                break
            a = choice
            anc.append(a)
            if len(anc) > 500:
                break

        if len(anc) == 0:
            continue

        ancestor = np.array(anc)
        anc_len = len(ancestor)

        # Now simulate pair through order-1 HMM
        # Need backward pass first for ancestor-conditioned sampling
        # Actually, we need to be more careful. The order-1 HMM has
        # ancestor/descendant emissions built in. Let me simulate differently.
        #
        # The HMM generates an alignment path consuming the ancestor.
        # At M/D states, we consume an ancestor character.
        # At I states, we don't consume ancestor.
        #
        # For proper backward-guided sampling:
        # B(state, a_ctx, b_ctx, ai) = prob of consuming ancestor[ai:] and ending.
        # This is expensive. Instead, use direct forward sampling with
        # backward structural probabilities (marginalizing over emissions).

        # Build effective state-level transition matrix by marginalizing emissions
        # p(M|M) = sum_{a',b'} p_mm[a,b,a',b'] -- but this depends on context!
        # For backward structural, we need emission-marginalized transitions.
        # p(M->M | ai) = sum_{a',b'} p_mm[a,b, ancestor[ai], b'] where a,b are context
        # This is context-dependent, making exact backward hard.
        #
        # Instead, do direct forward sampling: at each step, given current
        # context (state, a, b) and remaining ancestor, choose next state.
        # For M/D transitions that consume ancestor, weight by pi(ancestor[ai]).
        # For I transitions, no weighting needed.
        #
        # Actually, the order-1 HMM already has the ancestor built into its
        # emission model. The correct approach is:
        # From state M with context (a, b), ancestor position ai:
        #   - To M(a', b'): prob = p_mm[a,b,a',b'] where a' = ancestor[ai]
        #     Then b' is sampled from p_mm[a,b,a',:] / sum_b' p_mm[a,b,a',:]
        #   - To I(b'): prob = sum_b' p_mi[a,b,b'] -- doesn't consume ancestor
        #   - To D(a'): prob = p_md[a,b,a'] where a' = ancestor[ai]
        #   - To E: prob = p_me[a,b]
        #
        # But we need backward-guided sampling to handle the constraint that
        # all ancestor chars are consumed. Let me use a simpler approach:
        # structural backward + emission-weighted forward.

        # Emission-marginalized structural backward probabilities
        # For this we need to know which states consume ancestor.
        # M and D consume, I does not.

        # Build backward table B[ai, state_type, a_ctx, b_ctx]
        # Too expensive for large AA. Instead, marginalize over context.
        #
        # Actually, let's do it properly but with small AA.
        # B[ai][s][a][b] = probability of generating ancestor[ai:] and reaching E
        # from state s with context (a, b).

        B = np.zeros((anc_len + 1, 3, AA, AA))  # state: 0=M, 1=I, 2=D
        # At ai=anc_len: must reach E
        for a_ctx in range(AA):
            for b_ctx in range(AA):
                B[anc_len, 0, a_ctx, b_ctx] = p['p_me'][a_ctx, b_ctx]
                B[anc_len, 1, a_ctx, b_ctx] = p['p_ie'][a_ctx, b_ctx]
                B[anc_len, 2, a_ctx, b_ctx] = p['p_de'][a_ctx, b_ctx]

                # I self-loops at end
                # From I: can go to I (no ancestor consumed) then E
                # Need to solve: B_I = p_ie + sum_y' p_ii[x,y,y'] * B_I[x,y']
                # But B_I depends on the new context... this is coupled.

        # This is getting complex. Let me use a simpler approach:
        # Just do unconstrained forward sampling from the order-1 model,
        # generating BOTH ancestor and descendant simultaneously.
        # The order-1 HMM is a generative model for (alignment, anc, desc).

        # From Start:
        #   To M(a',b'): sample (a',b') from p_sm, consuming one ancestor pos
        #   To I(x,y): sample (x,y) from p_si
        #   To D(a',y): sample (a',y) from p_sd
        #   To E: prob p_se

        # This generates an alignment path with characters.
        # The adjacency statistics should match the full MixDom regardless
        # of the specific ancestor sequence (they're marginal statistics).

        # Actually, we should generate from the JOINT model (both sequences),
        # not condition on ancestor. The adjacency frequencies are
        # joint frequencies over the alignment path including emissions.
        # Let me reconsider.
        pass

    # Rewrite: unconditional forward sampling from joint order-1 model
    adj_counts = {k: 0.0 for k in ADJ_TYPES}
    total_steps = 0

    for pair_idx in range(n_pairs):
        state = 'S'  # start
        a_ctx, b_ctx = 0, 0  # dummy initial context

        prev_state = None

        while True:
            if state == 'S':
                # Sample transition from Start
                # Flatten all options: M(a',b'), I(x,y), D(a',y), E
                probs_m = p['p_sm'].ravel()  # AA*AA
                probs_i = p['p_si'].ravel()  # AA*AA
                probs_d = p['p_sd'].ravel()  # AA*AA
                all_probs = np.concatenate([probs_m, probs_i, probs_d, [p_se]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)
                n_mid = AA * AA
                if choice < n_mid:
                    # M
                    a_new = choice // AA
                    b_new = choice % AA
                    state = 'M'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < 2 * n_mid:
                    # I
                    idx = choice - n_mid
                    a_new = idx // AA
                    b_new = idx % AA
                    state = 'I'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < 3 * n_mid:
                    # D
                    idx = choice - 2 * n_mid
                    a_new = idx // AA
                    b_new = idx % AA
                    state = 'D'
                    a_ctx, b_ctx = a_new, b_new
                else:
                    break  # End

                prev_state = state
                total_steps += 1

            elif state == 'M':
                a, b = a_ctx, b_ctx
                # M(a,b) -> M(a',b'), I(b'), D(a'), E
                probs_mm = p['p_mm'][a, b].ravel()
                probs_mi = p['p_mi'][a, b]  # (AA,)
                probs_md = p['p_md'][a, b]  # (AA,)
                p_end = p['p_me'][a, b]
                all_probs = np.concatenate([probs_mm, probs_mi, probs_md, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_mm = AA * AA
                if choice < n_mm:
                    a_new = choice // AA
                    b_new = choice % AA
                    new_state = 'M'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < n_mm + AA:
                    # I: context becomes (a_pass, b')
                    # For I state, ancestor passes through: a_ctx stays = a
                    b_new = choice - n_mm
                    new_state = 'I'
                    a_ctx, b_ctx = a, b_new
                elif choice < n_mm + 2 * AA:
                    # D: context becomes (a', b_pass)
                    a_new = choice - n_mm - AA
                    new_state = 'D'
                    a_ctx, b_ctx = a_new, b
                else:
                    # End
                    break

                if prev_state is not None:
                    key = prev_state[0] + new_state[0]
                    adj_counts[key] += 1.0

                prev_state = new_state
                state = new_state
                total_steps += 1

            elif state == 'I':
                a, b = a_ctx, b_ctx
                probs_im = p['p_im'][a, b].ravel()
                probs_ii = p['p_ii'][a, b]
                probs_id = p['p_id'][a, b]
                p_end = p['p_ie'][a, b]
                all_probs = np.concatenate([probs_im, probs_ii, probs_id, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_im = AA * AA
                if choice < n_im:
                    a_new = choice // AA
                    b_new = choice % AA
                    new_state = 'M'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < n_im + AA:
                    b_new = choice - n_im
                    new_state = 'I'
                    a_ctx, b_ctx = a, b_new
                elif choice < n_im + 2 * AA:
                    a_new = choice - n_im - AA
                    new_state = 'D'
                    a_ctx, b_ctx = a_new, b
                else:
                    break

                key = prev_state[0] + new_state[0]
                adj_counts[key] += 1.0
                prev_state = new_state
                state = new_state
                total_steps += 1

            elif state == 'D':
                a, b = a_ctx, b_ctx
                probs_dm = p['p_dm'][a, b].ravel()
                probs_di = p['p_di'][a, b]
                probs_dd = p['p_dd'][a, b]
                p_end = p['p_de'][a, b]
                all_probs = np.concatenate([probs_dm, probs_di, probs_dd, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_dm = AA * AA
                if choice < n_dm:
                    a_new = choice // AA
                    b_new = choice % AA
                    new_state = 'M'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < n_dm + AA:
                    b_new = choice - n_dm
                    new_state = 'I'
                    a_ctx, b_ctx = a, b_new
                elif choice < n_dm + 2 * AA:
                    a_new = choice - n_dm - AA
                    new_state = 'D'
                    a_ctx, b_ctx = a_new, b
                else:
                    break

                key = prev_state[0] + new_state[0]
                adj_counts[key] += 1.0
                prev_state = new_state
                state = new_state
                total_steps += 1

    return adj_counts, total_steps


def simulate_full_mixdom_unconditional(rng_seed, params, tau, n_classes, n_pairs, AA):
    """Simulate from full MixDom UNCONDITIONALLY (joint over anc+desc).

    Uses the chi transition matrix. At each step, sample next state from chi,
    then sample emissions based on the domain's substitution model.

    Returns adjacency counts by emission-level transition type (MM, MI, etc.)
    """
    n_dom = params['lam'].shape[0]
    n_frag = 1

    frag_weights = jnp.ones((n_dom, n_frag)) / n_frag
    ext_rates = params['r'][:, None] * jnp.ones((n_dom, n_frag))

    chi, state_map = build_nested_trans(
        params['lam0'], params['mu0'], tau,
        params['lam'], params['mu'], params['v'],
        frag_weights, ext_rates)
    chi_np = np.array(chi, dtype=np.float64)

    stypes = state_types(n_dom, n_frag)
    stypes_np = np.array(stypes)

    N = chi_np.shape[0]

    # Build per-domain substitution matrices
    S_exch = params['S_exch']
    pis = params['pi']
    rate_mults = gamma_rates(params['alpha_gamma'], n_classes)

    P_domains = np.zeros((n_dom, AA, AA))
    for d in range(n_dom):
        Q = build_rate_matrix(S_exch, pis[d])
        eigvals, eigvecs, sqrt_pi = eigen_decompose(Q, pis[d])
        Ps = []
        for rho in np.array(rate_mults):
            P = transition_probs_from_eigen(eigvals, eigvecs, sqrt_pi, rho * tau)
            Ps.append(np.array(P))
        P_domains[d] = np.mean(Ps, axis=0)

    pis_np = np.array(pis, dtype=np.float64)

    # Adjacency counts: (prev_emit_type, anc_char, desc_char, cur_emit_type, anc_char, desc_char)
    # But we want emission-level adjacency type counts (MM, MI, etc.)
    # and also the full character-resolved adjacency frequencies.

    # For comparison with distillation, we need:
    # f_XY = expected count of (state X, emission) -> (state Y, emission) transitions
    # summed over all pairs.

    # Character-level adjacency frequencies
    f_MM = np.zeros((AA, AA, AA, AA))
    f_MI = np.zeros((AA, AA, AA))  # M(a,b) -> I(b')
    f_MD = np.zeros((AA, AA, AA))  # M(a,b) -> D(a')
    f_IM = np.zeros((AA, AA, AA, AA))  # I(x,y) -> M(a',b')
    f_II = np.zeros((AA, AA, AA))  # I(x,y) -> I(y')
    f_ID = np.zeros((AA, AA, AA))  # I(x,y) -> D(a')
    f_DM = np.zeros((AA, AA, AA, AA))  # D(x,y) -> M(a',b')
    f_DI = np.zeros((AA, AA, AA))  # D(x,y) -> I(b')
    f_DD = np.zeros((AA, AA, AA))  # D(x,y) -> D(a')

    adj_counts = {k: 0.0 for k in ADJ_TYPES}

    np_rng = np.random.RandomState(rng_seed)

    for pair_idx in range(n_pairs):
        state = 0  # SS
        prev_emit_type = None
        prev_anc_char = -1
        prev_desc_char = -1
        # For tracking ancestor passthrough for I states
        last_anc_char = -1  # most recent ancestor char (for I passthrough)
        last_desc_char = -1  # most recent desc char (for D passthrough)

        while True:
            # Sample next state from chi[state, :]
            row = chi_np[state].copy()
            row = np.maximum(row, 0)
            s = row.sum()
            if s < 1e-30:
                break
            row /= s
            next_state = np_rng.choice(N, p=row)

            if next_state == 1:  # EE
                break

            st = int(stypes_np[next_state])
            dom = domain_of_state(next_state, n_dom, n_frag)

            # Sample emissions
            if st == M:
                # Match: sample (anc_char, desc_char) from pi[dom, a] * P[dom, a, b]
                emit_dist = (pis_np[dom, :, None] * P_domains[dom]).ravel()
                emit_dist = np.maximum(emit_dist, 0)
                emit_dist /= emit_dist.sum()
                idx = np_rng.choice(AA * AA, p=emit_dist)
                anc_char = idx // AA
                desc_char = idx % AA
                last_anc_char = anc_char
                last_desc_char = desc_char
            elif st == I:
                # Insert: sample desc_char from pi[dom]
                anc_char = last_anc_char  # passthrough
                desc_char = np_rng.choice(AA, p=pis_np[dom])
                last_desc_char = desc_char
            elif st == D:
                # Delete: sample anc_char from pi[dom]
                # Wait - D states consume ancestor but don't emit descendant.
                # The ancestor char is sampled from stationary.
                anc_char = np_rng.choice(AA, p=pis_np[dom])
                desc_char = last_desc_char  # passthrough
                last_anc_char = anc_char

            # Record adjacency
            if prev_emit_type is not None:
                key = STATE_NAMES[prev_emit_type] + STATE_NAMES[st]
                adj_counts[key] += 1.0

                # Character-level adjacency
                pa, pb = prev_anc_char, prev_desc_char
                if prev_emit_type == M:
                    if st == M:
                        f_MM[pa, pb, anc_char, desc_char] += 1
                    elif st == I:
                        f_MI[pa, pb, desc_char] += 1
                    elif st == D:
                        f_MD[pa, pb, anc_char] += 1
                elif prev_emit_type == I:
                    if st == M:
                        f_IM[pa, pb, anc_char, desc_char] += 1
                    elif st == I:
                        f_II[pa, pb, desc_char] += 1
                    elif st == D:
                        f_ID[pa, pb, anc_char] += 1
                elif prev_emit_type == D:
                    if st == M:
                        f_DM[pa, pb, anc_char, desc_char] += 1
                    elif st == I:
                        f_DI[pa, pb, desc_char] += 1
                    elif st == D:
                        f_DD[pa, pb, anc_char] += 1

            prev_emit_type = st
            prev_anc_char = anc_char
            prev_desc_char = desc_char
            state = next_state

    return {
        'adj_counts': adj_counts,
        'f_MM': f_MM, 'f_MI': f_MI, 'f_MD': f_MD,
        'f_IM': f_IM, 'f_II': f_II, 'f_ID': f_ID,
        'f_DM': f_DM, 'f_DI': f_DI, 'f_DD': f_DD,
    }


def simulate_order1_unconditional(rng_seed, hmm_probs, n_pairs, AA):
    """Simulate from the order-1 HMM unconditionally (joint over anc+desc).

    Returns character-level adjacency frequency arrays and type counts.
    """
    p = {k: np.array(v, dtype=np.float64) for k, v in hmm_probs.items()
         if isinstance(v, (jnp.ndarray, np.ndarray))}
    p_se = float(hmm_probs['p_se'])

    f_MM = np.zeros((AA, AA, AA, AA))
    f_MI = np.zeros((AA, AA, AA))
    f_MD = np.zeros((AA, AA, AA))
    f_IM = np.zeros((AA, AA, AA, AA))
    f_II = np.zeros((AA, AA, AA))
    f_ID = np.zeros((AA, AA, AA))
    f_DM = np.zeros((AA, AA, AA, AA))
    f_DI = np.zeros((AA, AA, AA))
    f_DD = np.zeros((AA, AA, AA))

    adj_counts = {k: 0.0 for k in ADJ_TYPES}
    np_rng = np.random.RandomState(rng_seed)

    for pair_idx in range(n_pairs):
        state = 'S'
        a_ctx, b_ctx = 0, 0
        prev_state = None

        while True:
            if state == 'S':
                probs_m = p['p_sm'].ravel()
                probs_i = p['p_si'].ravel()
                probs_d = p['p_sd'].ravel()
                all_probs = np.concatenate([probs_m, probs_i, probs_d, [p_se]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)
                n_mid = AA * AA
                if choice < n_mid:
                    a_new, b_new = choice // AA, choice % AA
                    state = 'M'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < 2 * n_mid:
                    idx = choice - n_mid
                    a_new, b_new = idx // AA, idx % AA
                    state = 'I'
                    a_ctx, b_ctx = a_new, b_new
                elif choice < 3 * n_mid:
                    idx = choice - 2 * n_mid
                    a_new, b_new = idx // AA, idx % AA
                    state = 'D'
                    a_ctx, b_ctx = a_new, b_new
                else:
                    break
                prev_state = state
                continue

            elif state == 'M':
                a, b = a_ctx, b_ctx
                probs_mm = p['p_mm'][a, b].ravel()
                probs_mi = p['p_mi'][a, b]
                probs_md = p['p_md'][a, b]
                p_end = p['p_me'][a, b]
                all_probs = np.concatenate([probs_mm, probs_mi, probs_md, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_mm = AA * AA
                if choice < n_mm:
                    a_new, b_new = choice // AA, choice % AA
                    new_state = 'M'
                    new_a, new_b = a_new, b_new
                elif choice < n_mm + AA:
                    b_new = choice - n_mm
                    new_state = 'I'
                    new_a, new_b = a, b_new  # ancestor passes through
                elif choice < n_mm + 2 * AA:
                    a_new = choice - n_mm - AA
                    new_state = 'D'
                    new_a, new_b = a_new, b  # descendant passes through
                else:
                    break

            elif state == 'I':
                a, b = a_ctx, b_ctx
                probs_im = p['p_im'][a, b].ravel()
                probs_ii = p['p_ii'][a, b]
                probs_id = p['p_id'][a, b]
                p_end = p['p_ie'][a, b]
                all_probs = np.concatenate([probs_im, probs_ii, probs_id, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_im = AA * AA
                if choice < n_im:
                    a_new, b_new = choice // AA, choice % AA
                    new_state = 'M'
                    new_a, new_b = a_new, b_new
                elif choice < n_im + AA:
                    b_new = choice - n_im
                    new_state = 'I'
                    new_a, new_b = a, b_new
                elif choice < n_im + 2 * AA:
                    a_new = choice - n_im - AA
                    new_state = 'D'
                    new_a, new_b = a_new, b
                else:
                    break

            elif state == 'D':
                a, b = a_ctx, b_ctx
                probs_dm = p['p_dm'][a, b].ravel()
                probs_di = p['p_di'][a, b]
                probs_dd = p['p_dd'][a, b]
                p_end = p['p_de'][a, b]
                all_probs = np.concatenate([probs_dm, probs_di, probs_dd, [p_end]])
                all_probs = np.maximum(all_probs, 0)
                s = all_probs.sum()
                if s < 1e-30:
                    break
                all_probs /= s
                choice = np_rng.choice(len(all_probs), p=all_probs)

                n_dm = AA * AA
                if choice < n_dm:
                    a_new, b_new = choice // AA, choice % AA
                    new_state = 'M'
                    new_a, new_b = a_new, b_new
                elif choice < n_dm + AA:
                    b_new = choice - n_dm
                    new_state = 'I'
                    new_a, new_b = a, b_new
                elif choice < n_dm + 2 * AA:
                    a_new = choice - n_dm - AA
                    new_state = 'D'
                    new_a, new_b = a_new, b
                else:
                    break

            # Record adjacency
            key = state[0] + new_state[0]
            adj_counts[key] += 1.0

            # Character-level
            if state == 'M':
                if new_state == 'M':
                    f_MM[a, b, new_a, new_b] += 1
                elif new_state == 'I':
                    f_MI[a, b, new_b] += 1
                elif new_state == 'D':
                    f_MD[a, b, new_a] += 1
            elif state == 'I':
                if new_state == 'M':
                    f_IM[a, b, new_a, new_b] += 1
                elif new_state == 'I':
                    f_II[a, b, new_b] += 1
                elif new_state == 'D':
                    f_ID[a, b, new_a] += 1
            elif state == 'D':
                if new_state == 'M':
                    f_DM[a, b, new_a, new_b] += 1
                elif new_state == 'I':
                    f_DI[a, b, new_b] += 1
                elif new_state == 'D':
                    f_DD[a, b, new_a] += 1

            prev_state = state
            state = new_state
            a_ctx, b_ctx = new_a, new_b

    return {
        'adj_counts': adj_counts,
        'f_MM': f_MM, 'f_MI': f_MI, 'f_MD': f_MD,
        'f_IM': f_IM, 'f_II': f_II, 'f_ID': f_ID,
        'f_DM': f_DM, 'f_DI': f_DI, 'f_DD': f_DD,
    }


class TestDistillationAdjacency:
    """Compare adjacency statistics between full MixDom and distilled order-1 model."""

    @pytest.fixture
    def small_setup(self):
        """Create small test setup with AA=4, n_dom=2."""
        AA = 4
        n_dom = 2
        n_classes = 2
        tau = 1.0

        params = make_small_params(n_dom=n_dom, AA=AA)

        # Distill
        dist = distill_mixdom(params, tau, n_classes)
        hmm_probs = normalize_freqs_hmm(dist)

        return params, tau, n_classes, hmm_probs, dist, AA

    def test_order1_simulation_vs_analytic(self, small_setup):
        """Test 2: Order-1 simulation matches analytic expected adjacencies."""
        params, tau, n_classes, hmm_probs, dist, AA = small_setup

        n_pairs = 50000
        sim_o1 = simulate_order1_unconditional(12345, hmm_probs, n_pairs, AA)

        # Analytic: the frequency tensors from distill_mixdom are the
        # expected adjacency frequencies per alignment. Normalize them to
        # get per-pair expected counts (they're already "per alignment").
        # The total weight of all frequencies = expected alignment length.

        # Compare normalized shapes
        sim_total = sum(sim_o1['adj_counts'].values())
        analytic_total = sum(float(dist[f'f_{k}'].sum()) for k in ADJ_TYPES)

        print(f"\n{'Type':<6} {'Sim O1':>12} {'Analytic':>12} {'Ratio':>8}")
        print("-" * 42)

        all_ok = True
        for key in ADJ_TYPES:
            sim_val = sim_o1['adj_counts'][key] / n_pairs
            ana_val = float(dist[f'f_{key}'].sum())
            ratio = sim_val / ana_val if ana_val > 1e-10 else float('nan')
            print(f"{key:<6} {sim_val:12.4f} {ana_val:12.4f} {ratio:8.4f}")
            if ana_val > 0.01:  # only check non-trivial
                rel_err = abs(ratio - 1.0)
                if rel_err > 0.05:
                    all_ok = False

        assert all_ok, "Order-1 simulation doesn't match analytic frequencies (>5% error)"

    def test_full_vs_order1_type_counts(self, small_setup):
        """Test 1: Full MixDom vs order-1 adjacency type counts match."""
        params, tau, n_classes, hmm_probs, dist, AA = small_setup

        n_pairs = 30000

        # Full MixDom simulation
        sim_full = simulate_full_mixdom_unconditional(
            42, params, tau, n_classes, n_pairs, AA)

        # Order-1 simulation
        sim_o1 = simulate_order1_unconditional(
            42, hmm_probs, n_pairs, AA)

        full_total = sum(sim_full['adj_counts'].values())
        o1_total = sum(sim_o1['adj_counts'].values())

        print(f"\n{'Type':<6} {'Full MixDom':>12} {'Order-1':>12} {'Ratio':>8}")
        print("-" * 42)

        all_ok = True
        for key in ADJ_TYPES:
            full_val = sim_full['adj_counts'][key] / n_pairs
            o1_val = sim_o1['adj_counts'][key] / n_pairs
            ratio = full_val / o1_val if o1_val > 1e-10 else float('nan')
            print(f"{key:<6} {full_val:12.4f} {o1_val:12.4f} {ratio:8.4f}")
            if o1_val > 0.01:
                rel_err = abs(ratio - 1.0)
                if rel_err > 0.10:
                    all_ok = False

        assert all_ok, "Full MixDom vs Order-1 adjacency counts differ by >10%"

    def test_full_vs_order1_character_freqs(self, small_setup):
        """Test 1b: Character-resolved adjacency frequencies match."""
        params, tau, n_classes, hmm_probs, dist, AA = small_setup

        n_pairs = 50000

        sim_full = simulate_full_mixdom_unconditional(
            123, params, tau, n_classes, n_pairs, AA)
        sim_o1 = simulate_order1_unconditional(
            123, hmm_probs, n_pairs, AA)

        # Compare character-level frequency tensors (normalized)
        freq_names = ['f_MM', 'f_MI', 'f_MD', 'f_IM', 'f_II', 'f_ID',
                      'f_DM', 'f_DI', 'f_DD']

        print(f"\n{'Freq':<8} {'Full sum':>10} {'O1 sum':>10} {'Analytic':>10} {'Full/O1':>8} {'Full/Ana':>8}")
        print("-" * 60)

        all_ok = True
        for name in freq_names:
            full_val = sim_full[name].sum() / n_pairs
            o1_val = sim_o1[name].sum() / n_pairs
            ana_val = float(dist[name].sum())

            r1 = full_val / o1_val if o1_val > 1e-10 else float('nan')
            r2 = full_val / ana_val if ana_val > 1e-10 else float('nan')
            print(f"{name:<8} {full_val:10.4f} {o1_val:10.4f} {ana_val:10.4f} {r1:8.4f} {r2:8.4f}")

            # Check cosine similarity of frequency tensors
            f1 = sim_full[name].ravel() / n_pairs
            f2 = sim_o1[name].ravel() / n_pairs
            f3 = np.array(dist[name]).ravel()

            if f1.sum() > 0.01 and f2.sum() > 0.01:
                cos_sim = np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2))
                print(f"  cosine(full, o1) = {cos_sim:.6f}")
                if cos_sim < 0.95:
                    all_ok = False

            if f1.sum() > 0.01 and f3.sum() > 0.01:
                cos_sim = np.dot(f1, f3) / (np.linalg.norm(f1) * np.linalg.norm(f3))
                print(f"  cosine(full, analytic) = {cos_sim:.6f}")

        assert all_ok, "Character-level frequency cosine similarity < 0.95"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])

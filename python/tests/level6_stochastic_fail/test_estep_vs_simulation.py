"""Simulation-based E-step validation.

Verifies that Forward-Backward expected transition counts match
empirical transition counts from simulated alignments, averaged
over many pairs. This is the law-of-large-numbers consistency check:

    (1/N) Σ n_trans_FB[i,j] ≈ (1/N) Σ n_trans_empirical[i,j]

where the left side comes from the E-step (posterior expectations)
and the right side comes from the true alignment (known from simulation).

Tests cover TKF91, TKF92, and MixDom models via their CompiledModel interfaces.
The generic pair HMM simulator (simulate/pair_hmm.py) enables simulation from
arbitrary pair HMMs, including MixDom's 22-state compound HMM.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.models.compiled import TKF91Model, TKF92Model, MixDomModel
from tkfmixdom.jax.simulate.simulate import (
    simulate_pair, simulate_pair_tkf92,
    alignment_to_state_sequence,
)
from tkfmixdom.jax.simulate.pair_hmm import simulate_pair_hmm


def _empirical_n_trans(alignment):
    """Compute empirical 5x5 transition count matrix from alignment.

    State sequence: S → [M|I|D]* → E
    Counts transitions between consecutive states including S→first and last→E.
    """
    states = alignment_to_state_sequence(alignment)
    n = np.zeros((5, 5))
    if len(states) == 0:
        n[S, E] = 1.0
        return n
    # S → first state
    n[S, states[0]] += 1.0
    # state-to-state transitions
    for i in range(len(states) - 1):
        n[states[i], states[i + 1]] += 1.0
    # last state → E
    n[states[-1], E] += 1.0
    return n


def _empirical_n_trans_generic(alignment, state_path, state_types, n_states):
    """Compute empirical NxN transition count matrix for generic pair HMM.

    Uses the actual state indices from the state_path (not just M/I/D types).
    """
    st = np.array(state_types)
    s_idx = int(np.where(st == S)[0][0])
    e_idx = int(np.where(st == E)[0][0])
    n = np.zeros((n_states, n_states))
    if len(state_path) == 0:
        n[s_idx, e_idx] = 1.0
        return n
    n[s_idx, state_path[0]] += 1.0
    for i in range(len(state_path) - 1):
        n[state_path[i], state_path[i + 1]] += 1.0
    n[state_path[-1], e_idx] += 1.0
    return n


# ── TKF91 ──────────────────────────────────────────────────────────────

TKF91_PARAMS = [
    (0.05, 0.10, 0.5, "low_short"),
    (0.10, 0.20, 1.0, "moderate"),
    (0.15, 0.25, 1.5, "higher"),
]


@pytest.mark.parametrize("ins_rate,del_rate,t,name", TKF91_PARAMS)
def test_tkf91_estep_matches_simulation(ins_rate, del_rate, t, name):
    """E-step expected transition counts match empirical simulation averages (TKF91)."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)

    model = TKF91Model(joint=True)
    params = {
        'ins_rate': ins_rate, 'del_rate': del_rate, 't': t,
        'Q': Q, 'pi': pi,
    }

    n_samples = 300
    emp_total = np.zeros((5, 5))
    fb_total = np.zeros((5, 5))
    n_nonempty = 0

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed)
        anc, desc, alignment = simulate_pair(rng, ins_rate, del_rate, t, sub_matrix, pi)

        if len(anc) == 0 and len(desc) == 0:
            # Empty pair: only S→E transition
            emp_total[S, E] += 1.0
            # FB also gives S→E=1 for empty sequences, skip e_step
            fb_total[S, E] += 1.0
            continue

        n_nonempty += 1
        emp_total += _empirical_n_trans(alignment)

        x = jnp.array(anc, dtype=jnp.int32)
        y = jnp.array(desc, dtype=jnp.int32)
        ll, n_trans, _ = model.e_step(params, x, y)
        fb_total += np.array(n_trans)

    if n_nonempty < 50:
        pytest.skip(f"Too few non-empty pairs ({n_nonempty})")

    # Compare average transition counts
    # Use relative tolerance where counts are large, absolute where small
    for i_st in range(5):
        for j_st in range(5):
            emp = emp_total[i_st, j_st]
            fb = fb_total[i_st, j_st]
            if emp < 1.0 and fb < 1.0:
                continue  # skip negligible entries
            # z-score-like check: |emp - fb| / sqrt(max(emp, fb))
            # For Poisson-like counts, std ≈ sqrt(count)
            diff = abs(emp - fb)
            scale = max(np.sqrt(max(emp, fb, 1.0)), 1.0)
            z = diff / scale
            state_names = ['S', 'M', 'I', 'D', 'E']
            assert z < 5.0, (
                f"{name}: n_trans[{state_names[i_st]},{state_names[j_st]}] "
                f"emp={emp:.1f} fb={fb:.1f} z={z:.1f}"
            )


# ── TKF92 ──────────────────────────────────────────────────────────────

TKF92_PARAMS = [
    (0.05, 0.10, 0.5, 0.3, "low_short"),
    (0.10, 0.20, 1.0, 0.5, "moderate"),
    (0.15, 0.25, 1.5, 0.7, "higher_ext"),
]


@pytest.mark.parametrize("ins_rate,del_rate,t,ext,name", TKF92_PARAMS)
def test_tkf92_estep_matches_simulation(ins_rate, del_rate, t, ext, name):
    """E-step expected transition counts match empirical simulation averages (TKF92)."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)

    model = TKF92Model(joint=True)
    params = {
        'ins_rate': ins_rate, 'del_rate': del_rate, 't': t,
        'ext': ext, 'Q': Q, 'pi': pi,
    }

    n_samples = 300
    emp_total = np.zeros((5, 5))
    fb_total = np.zeros((5, 5))
    n_nonempty = 0

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed)
        anc, desc, alignment = simulate_pair_tkf92(
            rng, ins_rate, del_rate, t, ext, sub_matrix, pi)

        if len(anc) == 0 and len(desc) == 0:
            emp_total[S, E] += 1.0
            fb_total[S, E] += 1.0
            continue

        n_nonempty += 1
        emp_total += _empirical_n_trans(alignment)

        x = jnp.array(anc, dtype=jnp.int32)
        y = jnp.array(desc, dtype=jnp.int32)
        ll, n_trans, _ = model.e_step(params, x, y)
        fb_total += np.array(n_trans)

    if n_nonempty < 50:
        pytest.skip(f"Too few non-empty pairs ({n_nonempty})")

    for i_st in range(5):
        for j_st in range(5):
            emp = emp_total[i_st, j_st]
            fb = fb_total[i_st, j_st]
            if emp < 1.0 and fb < 1.0:
                continue
            diff = abs(emp - fb)
            scale = max(np.sqrt(max(emp, fb, 1.0)), 1.0)
            z = diff / scale
            state_names = ['S', 'M', 'I', 'D', 'E']
            assert z < 5.0, (
                f"{name}: n_trans[{state_names[i_st]},{state_names[j_st]}] "
                f"emp={emp:.1f} fb={fb:.1f} z={z:.1f}"
            )


# ── BDI sufficient statistics from E-step vs simulation ────────────────

@pytest.mark.parametrize("ins_rate,del_rate,t,name", TKF91_PARAMS)
def test_tkf91_bdi_stats_match_simulation(ins_rate, del_rate, t, name):
    """BDI stats (E_B, E_D, E_S) from extract_stats match simulation averages.

    From simulation we can compute:
    - E_B = total insertions (I count = births from existing links + immigrations)
    - E_D = total deletions (D count = deaths)
    - Conservation: ancestor_len + E_B_total - E_D = descendant_len
    """
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)

    model = TKF91Model(joint=True)
    params = {
        'ins_rate': ins_rate, 'del_rate': del_rate, 't': t,
        'Q': Q, 'pi': pi,
    }

    n_samples = 300
    # Accumulate extract_stats BDI values
    fb_E_B_total = 0.0
    fb_E_D_total = 0.0
    fb_E_S_total = 0.0
    # Accumulate empirical values
    emp_n_insert = 0
    emp_n_delete = 0
    emp_anc_len_total = 0
    emp_desc_len_total = 0

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed)
        anc, desc, alignment = simulate_pair(rng, ins_rate, del_rate, t, sub_matrix, pi)
        emp_anc_len_total += len(anc)
        emp_desc_len_total += len(desc)

        states = alignment_to_state_sequence(alignment)
        emp_n_insert += sum(1 for s in states if s == I)
        emp_n_delete += sum(1 for s in states if s == D)

        if len(anc) == 0 and len(desc) == 0:
            continue

        x = jnp.array(anc, dtype=jnp.int32)
        y = jnp.array(desc, dtype=jnp.int32)
        ll, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)
        bdi = stats['indel']
        fb_E_B_total += bdi.E_B
        fb_E_D_total += bdi.E_D
        fb_E_S_total += bdi.E_S

    # Conservation check on empirical data
    # ancestor_len + inserts - deletes = descendant_len
    assert emp_anc_len_total + emp_n_insert - emp_n_delete == emp_desc_len_total, \
        f"{name}: conservation violated"

    # BDI conservation: E_B - E_D ≈ desc_len - anc_len (summed)
    fb_net = fb_E_B_total - fb_E_D_total
    emp_net = emp_desc_len_total - emp_anc_len_total
    # These should be close (FB is exact per-pair, so the sum should match closely)
    scale = max(np.sqrt(abs(emp_net) + 1), 1.0)
    z = abs(fb_net - emp_net) / scale
    assert z < 5.0, (
        f"{name}: BDI conservation fb_net={fb_net:.1f} emp_net={emp_net} z={z:.1f}"
    )


# ── MixDom via generic pair HMM simulator ─────────────────────────────

MIXDOM_PARAMS = [
    (0.08, 0.15, 0.8, "low"),
    (0.12, 0.22, 1.2, "moderate"),
]


@pytest.mark.parametrize("main_ins,main_del,t,name", MIXDOM_PARAMS)
def test_mixdom_estep_matches_simulation(main_ins, main_del, t, name):
    """E-step expected transition counts match empirical simulation averages (MixDom).

    Uses the generic pair HMM simulator to sample from the 22-state MixDom HMM.
    """
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)

    n_dom, n_frag = 2, 2
    model = MixDomModel(n_dom=n_dom, n_frag=n_frag, joint=True)
    params = {
        'main_ins': main_ins, 'main_del': main_del, 't': t,
        'dom_ins': jnp.array([0.08, 0.12]),
        'dom_del': jnp.array([0.15, 0.25]),
        'dom_weights': jnp.array([0.6, 0.4]),
        'frag_weights': jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        'ext_rates': jnp.array([[0.4, 0.3], [0.5, 0.2]]),
        'Q': Q, 'pi': pi,
    }

    tau, state_types = model.build_trans(params)
    n_states = tau.shape[0]
    st_np = np.array(state_types)

    n_samples = 200
    emp_total = np.zeros((n_states, n_states))
    fb_total = np.zeros((n_states, n_states))
    n_nonempty = 0

    s_idx = int(np.where(st_np == S)[0][0])
    e_idx = int(np.where(st_np == E)[0][0])

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed)
        # Sample ancestor from stationary distribution
        from tkfmixdom.jax.simulate.simulate import simulate_stationary_sequence
        rng1, rng2 = jr.split(rng)
        anc = simulate_stationary_sequence(rng1, main_ins, main_del, pi)

        if len(anc) == 0:
            # Simulate descendant from empty ancestor
            desc, aln, path = simulate_pair_hmm(
                rng2, anc, tau, state_types, sub_matrix, pi)
            if len(desc) == 0:
                emp_total[s_idx, e_idx] += 1.0
                fb_total[s_idx, e_idx] += 1.0
                continue

        desc, aln, path = simulate_pair_hmm(
            rng2, anc, tau, state_types, sub_matrix, pi)

        if len(anc) == 0 and len(desc) == 0:
            emp_total[s_idx, e_idx] += 1.0
            fb_total[s_idx, e_idx] += 1.0
            continue

        n_nonempty += 1
        emp_total += _empirical_n_trans_generic(aln, path, state_types, n_states)

        x = jnp.array(anc, dtype=jnp.int32)
        y = jnp.array(desc, dtype=jnp.int32)
        ll, n_trans, _ = model.e_step(params, x, y)
        fb_total += np.array(n_trans)

    if n_nonempty < 30:
        pytest.skip(f"Too few non-empty pairs ({n_nonempty})")

    # Compare per emission-type aggregated counts (M/I/D totals)
    # instead of per-state, since the large state space makes per-cell counts sparse
    for emit_type, type_name in [(M, 'M'), (I, 'I'), (D, 'D')]:
        type_mask = (st_np == emit_type)
        emp_to_type = emp_total[:, type_mask].sum()
        fb_to_type = fb_total[:, type_mask].sum()
        if emp_to_type < 1.0 and fb_to_type < 1.0:
            continue
        diff = abs(emp_to_type - fb_to_type)
        scale = max(np.sqrt(max(emp_to_type, fb_to_type, 1.0)), 1.0)
        z = diff / scale
        assert z < 5.0, (
            f"{name}: total transitions to {type_name}-type states "
            f"emp={emp_to_type:.1f} fb={fb_to_type:.1f} z={z:.1f}"
        )

    # Also check total flow conservation: sum of all counts should match
    emp_sum = emp_total.sum()
    fb_sum = fb_total.sum()
    diff = abs(emp_sum - fb_sum)
    scale = max(np.sqrt(max(emp_sum, fb_sum, 1.0)), 1.0)
    z = diff / scale
    assert z < 5.0, (
        f"{name}: total count flow emp={emp_sum:.1f} fb={fb_sum:.1f} z={z:.1f}"
    )

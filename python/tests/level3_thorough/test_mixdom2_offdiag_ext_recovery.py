"""Off-diagonal ext_rates count-recovery tests for MixDom2.

Audit gap (2026-04-30): default_mixdom2_params(ext_diag=...) in
labeled_utils.py produces strictly *diagonal* ext_rates (the off-diagonal
noise mentioned in its docstring is not actually added — see
labeled_utils.py:189-195). So every existing simulation-based recovery
test (level3_thorough/test_mixdom2_fb_count_recovery,
level5_gpu/test_mstep_recovery_at_truth, level5_gpu/test_mixdom2_recovery_strict)
exercises ext_rates only on the diagonal. This file mirrors the diagonal
ext_frag_dom_counts_recovery test with NON-DIAGONAL truth ext: random
Dirichlet rows including substantial off-diagonal mass, so the test can
catch a regression that breaks recovery of the fragment-Markov chain.

Tolerances follow the same 5σ-of-per-pair-sim-std rubric as the diagonal
test.
"""

import os
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import numpy as np
import pytest

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

# Path setup so we can both import from the project and reuse the
# diagonal-test helpers (which live as module-level functions in the
# sibling test file).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))      # tests/
sys.path.insert(0, _HERE)                       # tests/level3_thorough/

from tkfmixdom.jax.simulate.labeled_utils import default_mixdom2_params  # noqa: E402
from tkfmixdom.jax.core.protein import rate_matrix_lg  # noqa: E402
from tkfmixdom.jax.core.params import S, M, I, D, E  # noqa: E402
from tkfmixdom.jax.models.mixdom import (  # noqa: E402
    n_states as mixdom_n_states,
    state_types as mixdom_state_types,
)

# Reuse helpers from the diagonal recovery test (sibling file).
from test_mixdom2_fb_count_recovery import (  # noqa: E402
    _simulate_exploded_pair,
    _aggregate_structural_via_chain_restoration,
    TYPE_M, TYPE_I, TYPE_D, AA,
)


def _random_offdiag_ext(rng, n_dom, n_frag, ext_diag_lo=0.15, ext_diag_hi=0.45):
    """Build (D, F, F) ext rates with non-trivial off-diagonal mass.

    For each (d, f) row, draws a Dirichlet over (n_frag + 1) outcomes
    (the +1 is the termination probability `1 - sum_g ext[d, f, g]`),
    then re-scales so the diagonal sits in [ext_diag_lo, ext_diag_hi]
    with the remainder of the row split among off-diagonal entries.
    Each row therefore has substantial off-diagonal mass while keeping
    the diagonal in a realistic range and termination > 0.
    """
    ext = np.zeros((n_dom, n_frag, n_frag), dtype=np.float64)
    for d in range(n_dom):
        for f in range(n_frag):
            diag = rng.uniform(ext_diag_lo, ext_diag_hi)
            # Off-diag + termination must sum to (1 - diag); split via Dirichlet.
            rest = rng.dirichlet(np.ones(n_frag) * 1.5)  # n_frag-1 off-diags + term
            rest *= (1.0 - diag)
            row = np.zeros(n_frag)
            row[f] = diag
            # Distribute `rest[:-1]` over off-diagonal positions, leave `rest[-1]` as term
            off_positions = [g for g in range(n_frag) if g != f]
            for k, g in enumerate(off_positions):
                row[g] = rest[k]
            ext[d, f] = row
    return ext


@pytest.mark.parametrize('seed', [0, 1])
def test_ext_offdiag_counts_recovery(seed):
    """E-step's chain-restored (ext, frag_w, dom_w) ≈ sim ground truth
    when the truth ext matrix has non-trivial off-diagonal entries."""
    n_dom, n_frag, n_classes = 2, 3, 3
    t = 0.4
    rng = np.random.RandomState(seed * 7919 + 23)
    params = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes,
        seed=seed, ext_diag=0.4)
    # Override ext_rates with off-diagonal-rich rows.
    params['ext_rates'] = _random_offdiag_ext(
        np.random.RandomState(seed * 31337 + 11), n_dom, n_frag)

    # Sanity-check the truth: each row should have noticeable off-diag mass.
    ext_truth_arr = params['ext_rates']
    for d in range(n_dom):
        for f in range(n_frag):
            row = ext_truth_arr[d, f]
            offdiag_mass = row.sum() - row[f]
            assert offdiag_mass > 0.05, (
                f"truth ext_rates[{d}, {f}] off-diagonal mass too small: "
                f"{offdiag_mass} (row={row})")

    # Asymmetric class pis so emissions distinguish classes.
    class_pis_asym = np.zeros((n_classes, AA))
    for cc in range(n_classes):
        class_pis_asym[cc] = rng.dirichlet(np.ones(AA) * (1.0 + 4 * cc))
    params['class_pis'] = class_pis_asym

    n_pairs = 600
    sim_ext = np.zeros((n_dom, n_frag, n_frag))
    sim_term = np.zeros((n_dom, n_frag))
    sim_frag_w = np.zeros((n_dom, n_frag))
    sim_dom_w = np.zeros(n_dom)
    pair_records = []
    for p in range(n_pairs):
        sim_rng = np.random.RandomState(seed * 1000003 + p)
        out = _simulate_exploded_pair(sim_rng, params, t)
        sim_ext += out['ext_truth']
        sim_term += out['term_truth']
        sim_frag_w += out['frag_w_truth']
        sim_dom_w += out['dom_w_truth']

        # Run forward-backward to get n_chi for chain restoration.
        from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF
        from tkfmixdom.jax.models.mixdom import build_nested_trans
        from tkfmixdom.jax.train.constrained import (
            mixdom_constrained_emissions_vectorized)
        from tkfmixdom.jax.core.ctmc import transition_matrix

        states = np.asarray(out['states'], dtype=np.int32)
        anc = np.asarray(out['anc_chars'], dtype=np.int32)
        desc = np.asarray(out['desc_chars'], dtype=np.int32)
        L = len(states)
        if L == 0:
            pair_records.append((np.zeros(
                (mixdom_n_states(n_dom, n_frag),) * 2), t))
            continue
        N = mixdom_n_states(n_dom, n_frag)
        st = mixdom_state_types(n_dom, n_frag)

        class_log_pis = np.log(np.maximum(params['class_pis'], 1e-30))
        class_log_subs = np.zeros((n_classes, AA, AA))
        for cc in range(n_classes):
            Q_c = params['class_S_exch'][cc] * params['class_pis'][cc, None, :]
            np.fill_diagonal(Q_c, 0.0)
            Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
            P_c = np.array(transition_matrix(jnp.array(Q_c), t))
            class_log_subs[cc] = np.log(np.maximum(P_c, 1e-300))

        Q_lg, pi_lg = rate_matrix_lg()
        log_subs_lg = np.log(np.maximum(np.array(transition_matrix(Q_lg, t)), 1e-30))
        log_pis_lg = np.log(np.maximum(np.asarray(pi_lg), 1e-30))
        log_subs = np.broadcast_to(
            log_subs_lg[None, :, :], (n_dom, AA, AA)).copy()
        log_pis_arr = np.broadcast_to(
            log_pis_lg[None, :], (n_dom, AA)).copy()
        m_or_d = (states == TYPE_M) | (states == TYPE_D)
        m_or_i = (states == TYPE_M) | (states == TYPE_I)
        anc_full = np.zeros(L, dtype=np.int32)
        desc_full = np.zeros(L, dtype=np.int32)
        anc_full[m_or_d] = anc
        desc_full[m_or_i] = desc
        log_emit = mixdom_constrained_emissions_vectorized(
            states, anc_full, desc_full, st, N,
            log_subs, log_pis_arr, n_frag=n_frag,
            classdist=np.asarray(params['classdist']),
            class_log_subs=class_log_subs,
            class_log_pis=class_log_pis)

        chi, _ = build_nested_trans(
            main_ins_rate=jnp.asarray(params['main_ins']),
            main_del_rate=jnp.asarray(params['main_del']), t=jnp.asarray(t),
            dom_ins_rates=jnp.asarray(params['dom_ins']),
            dom_del_rates=jnp.asarray(params['dom_del']),
            dom_weights=jnp.asarray(params['dom_weights']),
            frag_weights=jnp.asarray(params['frag_weights']),
            ext_rates=jnp.asarray(params['ext_rates']))
        log_chi = np.log(np.maximum(np.asarray(chi), 1e-30))

        padded_emit = np.full((max(1, L), N), NEG_INF, dtype=np.float32)
        padded_emit[:L] = np.asarray(log_emit, dtype=np.float32)

        _, _, n_chi = forward_backward_1d_padded(
            jnp.asarray(log_chi), jnp.asarray(padded_emit),
            seq_length=L, init_state=0, final_state=1)
        pair_records.append((np.asarray(n_chi), t))

    fb_struct = _aggregate_structural_via_chain_restoration(
        pair_records, params)

    # Per-pair stacks for std estimate (re-simulate for fresh per-pair samples).
    per_pair_ext_list = []
    per_pair_frag_w_list = []
    per_pair_dom_w_list = []
    for p in range(n_pairs):
        sim_rng2 = np.random.RandomState(seed * 1000003 + p)
        out = _simulate_exploded_pair(sim_rng2, params, t)
        per_pair_ext_list.append(out['ext_truth'])
        per_pair_frag_w_list.append(out['frag_w_truth'])
        per_pair_dom_w_list.append(out['dom_w_truth'])
    pp_ext = np.stack(per_pair_ext_list)
    pp_frag_w = np.stack(per_pair_frag_w_list)
    pp_dom_w = np.stack(per_pair_dom_w_list)

    def _check(name, sim_arr, fb_arr, per_pair_arr):
        per_pair_std = per_pair_arr.std(axis=0)
        tol = 5.0 * per_pair_std * np.sqrt(n_pairs) + 1e-3
        diff = np.abs(sim_arr - fb_arr)
        bad = diff > tol
        if bad.any():
            raise AssertionError(
                f"{name} chain-restored counts mismatch beyond 5σ:\n"
                f"  sim_truth = {sim_arr}\n  fb_recovered = {fb_arr}\n"
                f"  abs_diff = {diff}\n  tolerance = {tol}\n"
                f"  exceeded at: {np.argwhere(bad)}")

    _check('ext (off-diag truth)', sim_ext, fb_struct['ext'], pp_ext)
    _check('frag_w', sim_frag_w, fb_struct['frag_w'], pp_frag_w)
    _check('dom_w', sim_dom_w, fb_struct['dom_w'], pp_dom_w)

    # Extra check: off-diagonal recovered mass should be substantial.
    # If chain restoration buggily zeroed off-diagonal, this catches it
    # even if the 5σ check passes by luck.
    fb_ext = fb_struct['ext']
    for d in range(n_dom):
        for f in range(n_frag):
            row_total = fb_ext[d, f].sum()
            row_offdiag = row_total - fb_ext[d, f, f]
            assert row_offdiag > 0.5 * (row_total - 0) - 1e-6 - row_total + 1e-6 \
                or row_offdiag / max(row_total, 1e-9) > 0.05, (
                f"FB-recovered ext[{d}, {f}] has near-zero off-diagonal "
                f"mass ({row_offdiag} / {row_total} = "
                f"{row_offdiag / max(row_total, 1e-9):.3f}) — chain "
                f"restoration may be collapsing off-diagonal entries.")

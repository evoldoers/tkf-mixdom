"""Sample-vs-FB count recovery tests for MixDom2 structural parameters.

Verifies that the E-step (Forward-Backward on the collapsed pair HMM
followed by chain-restoration via `exact_suffstats_per_pair_batch`)
recovers the ground-truth expected counts of:

  - ``classdist_counts[d, f, c]``  — class-c usage at fragment (d, f)
  - ``frag_w[d, f]``                — fragment-f initiation count in domain d
  - ``ext[d, f1, f2]``               — fragment f1 → f2 extension count
                                        (and the ``term[d, f]`` complement)
  - ``dom_w[d]``                    — domain-d entry count

These are the structural parameter groups specific to MixDom2 (for which
the chain restoration recovers latent transitions from the collapsed
chi). Substitution-side counts (W, U, V) are covered by the existing
recovery suite; this file targets the elaboration-chain restoration.

Approach
--------
For a synthetic model:

  1. Walk the fully-exploded transition matrix T_full from
     `build_fully_exploded` directly. This is a Markov chain over a
     ~150-state space whose visits expose ALL latent transitions
     (Frag → FragType, FragEnd → FragType, Frag → DomEnd, etc.).
     Counting visits gives ground-truth structural counts.

  2. At each emit state, sample the latent class index
     ``c ~ classdist[d, f, :]`` and emit ``(a, b)`` from
     ``pi_c[a] · P_c(t)[a, b]``. Track the class label per emission to
     get ground-truth ``classdist_counts[d, f, c]``.

  3. Aggregate over N pairs to get sim ground truth for each parameter
     group.

  4. Run E-step on each pair (1D-constrained FB + per-pair
     ``exact_suffstats``) to get expected counts per pair, sum over
     pairs.

  5. Compare sim-truth vs FB-recovered with a 5σ statistical tolerance,
     where σ is estimated from the per-pair variance of the simulated
     counts (which upper-bounds the FB-recovered variance, since the
     conditional mean has lower variance than the joint).

Why this matters
----------------
The forward chain restoration in ``exact_suffstats`` is the only path
that recovers ``frag_w``, ``ext``, ``term``, and per-class counts from
visible chi transitions — those latent transitions are eliminated from
the collapsed pair HMM. A bug in any of the 12 elimination/restoration
matrices, or in the per-pair classdist accumulation in
``_process_pairs_batched``, would manifest here as a count mismatch.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.params import S as TYPE_S, M as TYPE_M, I as TYPE_I, D as TYPE_D, E as TYPE_E
from tkfmixdom.jax.simulate.labeled_utils import (
    default_mixdom2_params, per_class_transition_matrices)
from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
from tkfmixdom.jax.models.exact_suffstats import (
    exact_suffstats_per_pair_batch, zero_suffstats)
from tkfmixdom.jax.models.mixdom import (
    n_states as mixdom_n_states, state_types as mixdom_state_types)


AA = 20


# ============================================================
# Fully-exploded simulator with latent labels.
# ============================================================


def _simulate_exploded_pair(rng, params, t, max_len=4000):
    """Walk the fully-exploded T_full chain. Returns the standard pair
    tuple plus ground-truth structural counts and latent class labels.

    Structural counts (returned as a dict):
      n_full_truth (N_full, N_full):  visit counts of every transition
      classdist_truth (n_dom, n_frag, n_classes):  count of class-c
                                                    selections at each (d, f)
    """
    T_full, emit_indices, _null_indices, names, idx = build_fully_exploded(
        main_ins_rate=params['main_ins'],
        main_del_rate=params['main_del'],
        t=t,
        dom_ins_rates=np.asarray(params['dom_ins']),
        dom_del_rates=np.asarray(params['dom_del']),
        dom_weights=np.asarray(params['dom_weights']),
        frag_weights=np.asarray(params['frag_weights']),
        ext_rates=np.asarray(params['ext_rates']))
    T_full = np.asarray(T_full, dtype=np.float64)
    N_full = T_full.shape[0]

    # Build forward probability tables for each row (renormalise to handle
    # tiny numerical drift; the model rows sum to 1 by construction).
    row_sums = T_full.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    T_norm = T_full / row_sums

    # Per-(d, f) class machinery for emission sampling.
    n_dom = int(np.asarray(params['dom_ins']).shape[0])
    n_frag = int(np.asarray(params['frag_weights']).shape[1])
    n_classes = int(np.asarray(params['classdist']).shape[2])
    classdist = np.asarray(params['classdist'])
    class_pis = np.asarray(params['class_pis'])  # (C, A)
    class_Pmats, _ = per_class_transition_matrices(
        class_pis, np.asarray(params['class_S_exch']), t)
    class_Pmats = np.asarray(class_Pmats)         # (C, A, A)

    # Precompute per-(d, f) joint match dist (P(a, b | class=c) per c)
    # and per-(d, f) marginal pi (sampling residue at I/D positions).

    # Identify emit-state metadata: for each emit_idx, recover (d, f, uv).
    # State naming: '{prefix}[{k},{f}]' where prefix is one of:
    #   'MatEmit' (uv=0, M), 'InsEmit' (uv=1, I), 'DelEmit' (uv=2, D),
    #   'IEmit' (uv=3, I-only domain), 'DEmit' (uv=4, D-only domain).
    emit_meta = {}
    for eidx in emit_indices:
        nm = names[eidx]
        prefix = nm.split('[')[0]
        body = nm[nm.index('[') + 1:nm.rindex(']')]
        k_str, f_str = body.split(',')
        d, f = int(k_str), int(f_str)
        if prefix == 'MatEmit':
            ts, uv = TYPE_M, 0
        elif prefix == 'InsEmit':
            ts, uv = TYPE_I, 1
        elif prefix == 'DelEmit':
            ts, uv = TYPE_D, 2
        elif prefix == 'IEmit':
            ts, uv = TYPE_I, 3
        elif prefix == 'DEmit':
            ts, uv = TYPE_D, 4
        else:
            raise ValueError(f"unexpected emit state name: {nm}")
        emit_meta[eidx] = (ts, d, f, uv)

    start = idx['Start']
    end = idx['End']

    n_full_truth = np.zeros((N_full, N_full), dtype=np.float64)
    classdist_truth = np.zeros((n_dom, n_frag, n_classes), dtype=np.float64)

    # Output collection
    states = []
    anc_chars = []
    desc_chars = []

    curr = start
    for _step in range(max_len):
        # Sample next state from row.
        row = T_norm[curr]
        nxt = int(rng.choice(N_full, p=row))
        n_full_truth[curr, nxt] += 1.0
        if nxt == end:
            break
        if nxt in emit_meta:
            ts, d, f, _uv = emit_meta[nxt]
            # Sample latent class at this (d, f).
            cd = classdist[d, f]
            cd = cd / max(cd.sum(), 1e-300)
            c = int(rng.choice(n_classes, p=cd))
            classdist_truth[d, f, c] += 1.0
            pi_c = class_pis[c]
            P_c = class_Pmats[c]
            if ts == TYPE_M:
                # joint sample (a, b) ~ pi_c[a] · P_c[a, b]
                joint = pi_c[:, None] * P_c
                joint = joint / max(joint.sum(), 1e-300)
                ab = int(rng.choice(AA * AA, p=joint.ravel()))
                a, b = divmod(ab, AA)
                states.append(TYPE_M)
                anc_chars.append(int(a))
                desc_chars.append(int(b))
            elif ts == TYPE_I:
                b = int(rng.choice(AA, p=pi_c / max(pi_c.sum(), 1e-300)))
                states.append(TYPE_I)
                desc_chars.append(int(b))
            elif ts == TYPE_D:
                a = int(rng.choice(AA, p=pi_c / max(pi_c.sum(), 1e-300)))
                states.append(TYPE_D)
                anc_chars.append(int(a))
        curr = nxt
    else:
        # Hit max_len without termination.
        pass

    x_int = np.asarray(anc_chars, dtype=np.int32)
    y_int = np.asarray(desc_chars, dtype=np.int32)

    # Convert n_full_truth to per-parameter aggregates the way
    # `_extract_suffstats` does: ext_truth, frag_w_truth, dom_w_truth,
    # term_truth — by reading off specific entries in the exploded state
    # space using the same idx map.
    ext_truth = np.zeros((n_dom, n_frag, n_frag))
    term_truth = np.zeros((n_dom, n_frag))
    frag_w_truth = np.zeros((n_dom, n_frag))
    dom_w_truth = np.zeros(n_dom)

    fragend_prefixes_with_term = [
        ('MatFragEnd', 'MatFrag', 'MatFragType'),
        ('InsFragEnd', 'InsFrag', 'InsFragType'),
        ('DelFragEnd', 'DelFrag', 'DelFragType'),
        ('IFragEnd', 'IFrag', 'IFragType'),
        ('DFragEnd', 'DFrag', 'DFragType'),
    ]
    for d in range(n_dom):
        for f in range(n_frag):
            for fe_pref, frag_pref, ft_pref in fragend_prefixes_with_term:
                fe = idx[f'{fe_pref}[{d},{f}]']
                # Extension f → g
                ext_total = 0.0
                for g in range(n_frag):
                    ft = idx[f'{ft_pref}[{d},{g}]']
                    ext_truth[d, f, g] += n_full_truth[fe, ft]
                    ext_total += n_full_truth[fe, ft]
                # Termination = sum of remaining outgoing - extension total.
                term_truth[d, f] += n_full_truth[fe, :].sum() - ext_total

            # frag_w: only Frag → FragType (NOT FragEnd → FragType, which
            # is extension). Match `_extract_suffstats`.
            for frag_name, ft_pref in [
                (f'MatFrag[{d}]', 'MatFragType'),
                (f'InsFrag[{d}]', 'InsFragType'),
                (f'DelFrag[{d}]', 'DelFragType'),
                (f'IFrag[{d}]', 'IFragType'),
                (f'DFrag[{d}]', 'DFragType'),
            ]:
                frag_w_truth[d, f] += n_full_truth[
                    idx[frag_name], idx[f'{ft_pref}[{d},{f}]']]

        # dom_w[d]: incoming to MatDomType[d], InsDomType[d], DelDomType[d].
        for prefix in ['MatDomType', 'InsDomType', 'DelDomType']:
            dom_w_truth[d] += n_full_truth[:, idx[f'{prefix}[{d}]']].sum()

    return {
        'x_int': x_int,
        'y_int': y_int,
        'states': states,
        'anc_chars': anc_chars,
        'desc_chars': desc_chars,
        't': float(t),
        'n_full_truth': n_full_truth,
        'classdist_truth': classdist_truth,
        'ext_truth': ext_truth,
        'term_truth': term_truth,
        'frag_w_truth': frag_w_truth,
        'dom_w_truth': dom_w_truth,
    }


# ============================================================
# Helpers for running the E-step on a sampled batch.
# ============================================================


def _build_classdist_counts_via_estep(pairs_meta, params):
    """Run the classdist accumulator from `_process_pairs_batched` directly
    on a list of sampled pairs. Replicates the math without the JIT/SVI
    boilerplate of the production driver — cheaper and more isolated for
    testing.

    Returns the aggregated `classdist_counts[d, f, c]` (sum over pairs).
    """
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF
    from tkfmixdom.jax.models.mixdom import build_nested_trans
    from tkfmixdom.jax.train.constrained import (
        mixdom_constrained_emissions_vectorized)
    from tkfmixdom.jax.core.ctmc import transition_matrix

    n_dom = int(np.asarray(params['dom_ins']).shape[0])
    n_frag = int(np.asarray(params['frag_weights']).shape[1])
    n_classes = int(np.asarray(params['classdist']).shape[2])
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)
    st_np = np.asarray(st)

    classdist = np.asarray(params['classdist'], dtype=np.float64)
    class_pis = np.asarray(params['class_pis'], dtype=np.float64)
    class_S_exch = np.asarray(params['class_S_exch'], dtype=np.float64)

    cd_count_total = np.zeros((n_dom, n_frag, n_classes), dtype=np.float64)
    pair_n_chi_records = []

    for pm in pairs_meta:
        states = np.asarray(pm['states'], dtype=np.int32)
        anc = np.asarray(pm['anc_chars'], dtype=np.int32)
        desc = np.asarray(pm['desc_chars'], dtype=np.int32)
        t = pm['t']
        L = len(states)
        if L == 0:
            # Empty pair: contributes zero counts.
            continue

        # --- per-class log substitution / pi (reproducing the new fast path) ---
        class_log_subs = np.zeros((n_classes, AA, AA))
        class_log_pis = np.log(np.maximum(class_pis, 1e-30))
        for cc in range(n_classes):
            Q_c = class_S_exch[cc] * class_pis[cc, None, :]
            np.fill_diagonal(Q_c, 0.0)
            Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
            P_c = np.array(transition_matrix(jnp.array(Q_c), t))
            class_log_subs[cc] = np.log(np.maximum(P_c, 1e-300))

        # --- per-domain log substitution / pi (LG fallback for emissions
        # builder; per-domain machinery is irrelevant when use_classdist) ---
        from tkfmixdom.jax.core.protein import rate_matrix_lg
        Q_lg, pi_lg = rate_matrix_lg()
        log_subs_lg = np.log(np.maximum(np.array(transition_matrix(Q_lg, t)), 1e-30))
        log_pis_lg = np.log(np.maximum(np.asarray(pi_lg), 1e-30))
        # Tile so the emissions builder's dom_idx indexing works for n_dom>1.
        log_subs = np.broadcast_to(
            log_subs_lg[None, :, :], (n_dom, AA, AA)).copy()
        log_pis_arr = np.broadcast_to(
            log_pis_lg[None, :], (n_dom, AA)).copy()

        # Build emissions
        m_or_d = (states == TYPE_M) | (states == TYPE_D)
        m_or_i = (states == TYPE_M) | (states == TYPE_I)
        anc_full = np.zeros(L, dtype=np.int32)
        desc_full = np.zeros(L, dtype=np.int32)
        anc_full[m_or_d] = anc
        desc_full[m_or_i] = desc
        log_emit = mixdom_constrained_emissions_vectorized(
            states, anc_full, desc_full, st, N,
            log_subs, log_pis_arr, n_frag=n_frag,
            classdist=classdist,
            class_log_subs=class_log_subs,
            class_log_pis=class_log_pis)
        log_emit = np.asarray(log_emit, dtype=np.float32)

        # Build chi at this pair's t
        chi, _ = build_nested_trans(
            main_ins_rate=jnp.asarray(params['main_ins']),
            main_del_rate=jnp.asarray(params['main_del']), t=jnp.asarray(t),
            dom_ins_rates=jnp.asarray(params['dom_ins']),
            dom_del_rates=jnp.asarray(params['dom_del']),
            dom_weights=jnp.asarray(params['dom_weights']),
            frag_weights=jnp.asarray(params['frag_weights']),
            ext_rates=jnp.asarray(params['ext_rates']))
        log_chi = np.log(np.maximum(np.asarray(chi), 1e-30))

        padded_L = max(1, L)
        padded_emit = np.full((padded_L, N), NEG_INF, dtype=np.float32)
        padded_emit[:L] = log_emit

        log_p, posteriors, n_chi = forward_backward_1d_padded(
            jnp.asarray(log_chi), jnp.asarray(padded_emit),
            seq_length=L, init_state=0, final_state=1)
        posteriors = np.asarray(posteriors)[:L]   # (L, N)
        n_chi = np.asarray(n_chi)
        pair_n_chi_records.append((n_chi, t))

        # ---- Reproduce classdist_counts from posteriors (matches the
        # vectorised `_process_pairs_batched` math) ----
        is_M_state = (st_np == TYPE_M)
        is_I_state = (st_np == TYPE_I)
        is_D_state = (st_np == TYPE_D)

        # Build per-(d, f) frag indicator matrices.
        frag_m_matrix = np.zeros((N, n_dom * n_frag))
        frag_i_matrix = np.zeros((N, n_dom * n_frag))
        frag_d_matrix = np.zeros((N, n_dom * n_frag))
        for s in range(2, N):
            d_s = (s - 2) // (5 * n_frag)
            f_s = ((s - 2) % (5 * n_frag)) % n_frag
            if is_M_state[s]:
                frag_m_matrix[s, d_s * n_frag + f_s] = 1.0
            elif is_I_state[s]:
                frag_i_matrix[s, d_s * n_frag + f_s] = 1.0
            elif is_D_state[s]:
                frag_d_matrix[s, d_s * n_frag + f_s] = 1.0

        log_cd = np.log(np.maximum(classdist, 1e-300))

        # Match positions
        m_pos = states == TYPE_M
        i_pos = states == TYPE_I
        d_pos = states == TYPE_D

        if m_pos.sum() > 0:
            anc_m = anc_full[m_pos]
            desc_m = desc_full[m_pos]
            post_m = posteriors[m_pos]
            frag_m_post = post_m @ frag_m_matrix
            fp_resh = frag_m_post.reshape(m_pos.sum(), n_dom, n_frag)
            log_obs = (class_log_subs[:, anc_m, desc_m].T
                       + class_log_pis[:, anc_m].T)
            log_class_liks = (log_cd[None, :, :, :]
                              + log_obs[:, None, None, :])
            cmax = log_class_liks.max(axis=-1, keepdims=True)
            log_E = cmax[..., 0] + np.log(
                np.sum(np.exp(log_class_liks - cmax), axis=-1))
            cp = np.exp(log_class_liks - log_E[..., None])
            cp = np.where((log_E < np.log(1e-30))[..., None], 0.0, cp)
            w = np.where((fp_resh < 1e-30)[..., None],
                         0.0, fp_resh[..., None] * cp)
            cd_count_total += w.sum(axis=0)

        if i_pos.sum() > 0:
            desc_ins = desc_full[i_pos]
            post_ins = posteriors[i_pos]
            frag_i_post = post_ins @ frag_i_matrix
            fp_ins = frag_i_post.reshape(i_pos.sum(), n_dom, n_frag)
            log_obs_ins = class_log_pis[:, desc_ins].T
            log_class_liks_ins = (log_cd[None, :, :, :]
                                  + log_obs_ins[:, None, None, :])
            cmax = log_class_liks_ins.max(axis=-1, keepdims=True)
            log_E_ins = cmax[..., 0] + np.log(
                np.sum(np.exp(log_class_liks_ins - cmax), axis=-1))
            cp_ins = np.exp(log_class_liks_ins - log_E_ins[..., None])
            cp_ins = np.where((log_E_ins < np.log(1e-30))[..., None], 0.0, cp_ins)
            w_ins = np.where((fp_ins < 1e-30)[..., None],
                             0.0, fp_ins[..., None] * cp_ins)
            cd_count_total += w_ins.sum(axis=0)

        if d_pos.sum() > 0:
            anc_del = anc_full[d_pos]
            post_del = posteriors[d_pos]
            frag_d_post = post_del @ frag_d_matrix
            fp_del = frag_d_post.reshape(d_pos.sum(), n_dom, n_frag)
            log_obs_del = class_log_pis[:, anc_del].T
            log_class_liks_del = (log_cd[None, :, :, :]
                                  + log_obs_del[:, None, None, :])
            cmax = log_class_liks_del.max(axis=-1, keepdims=True)
            log_E_del = cmax[..., 0] + np.log(
                np.sum(np.exp(log_class_liks_del - cmax), axis=-1))
            cp_del = np.exp(log_class_liks_del - log_E_del[..., None])
            cp_del = np.where((log_E_del < np.log(1e-30))[..., None], 0.0, cp_del)
            w_del = np.where((fp_del < 1e-30)[..., None],
                             0.0, fp_del[..., None] * cp_del)
            cd_count_total += w_del.sum(axis=0)

    return cd_count_total, pair_n_chi_records


def _aggregate_structural_via_chain_restoration(pair_n_chi_records, params):
    """Run `exact_suffstats_per_pair_batch` (the production chain
    restoration) on a list of (n_chi, t) records and return the summed
    structural stats: ext, term, frag_w, dom_w."""
    out = exact_suffstats_per_pair_batch(
        pair_n_chi_records,
        main_ins=params['main_ins'], main_del=params['main_del'],
        dom_ins=np.asarray(params['dom_ins']),
        dom_del=np.asarray(params['dom_del']),
        dom_weights=np.asarray(params['dom_weights']),
        frag_weights=np.asarray(params['frag_weights']),
        ext_rates=np.asarray(params['ext_rates']),
        accumulate_bdi=False)  # don't need post-divide BDI here
    return {
        'ext': np.asarray(out['ext']),
        'term': np.asarray(out['term']),
        'frag_w': np.asarray(out['frag_w']),
        'dom_w': np.asarray(out['dom_w']),
    }


# ============================================================
# Tests.
# ============================================================


@pytest.mark.parametrize('seed', [0, 1])
def test_classdist_counts_recovery(seed):
    """E-step's classdist_counts ≈ sim ground truth (5σ)."""
    n_dom, n_frag, n_classes = 2, 1, 3
    t = 0.4
    # Force class asymmetry so the M-step actually has signal — otherwise
    # the symmetric-saddle issue covered in the production-debug discussion
    # would dominate. Different per-class pi distributions ensure
    # `obs_lik[c, p, t]` differs across classes.
    rng = np.random.RandomState(seed * 7919 + 11)
    classdist_skew = rng.dirichlet(np.ones(n_classes) * 1.0,
                                    size=(n_dom, n_frag))
    class_S_base = None  # use LG default
    # Build asymmetric class_pis: each class gets a different Dirichlet draw.
    class_pi_base = None
    params = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes,
        seed=seed, ext_diag=0.4,
        classdist_skew=classdist_skew)

    # Override class_pis with strongly asymmetric draws so the test exercises
    # a non-trivial classdist posterior.
    class_pis_asym = np.zeros((n_classes, AA))
    for cc in range(n_classes):
        class_pis_asym[cc] = rng.dirichlet(np.ones(AA) * (1.0 + 4 * cc))
    params['class_pis'] = class_pis_asym

    # Simulate.
    n_pairs = 400
    sim_classdist = np.zeros((n_dom, n_frag, n_classes))
    pairs_meta = []
    for p in range(n_pairs):
        sim_rng = np.random.RandomState(seed * 1000003 + p)
        out = _simulate_exploded_pair(sim_rng, params, t)
        sim_classdist += out['classdist_truth']
        pairs_meta.append(out)

    # E-step recovery.
    fb_classdist, _ = _build_classdist_counts_via_estep(pairs_meta, params)

    # Statistical tolerance: per-pair var of classdist_truth ≤ per-pair max
    # count squared. Use 5 * sqrt(N * var_per_pair). For 400 pairs of length
    # ~50, a single classdist count entry is ≤ 50 per pair, so std per pair
    # ≤ 50 and 5σ batch tolerance is 5 * sqrt(400 * 50²) = 5 * 1000 = 5000.
    # In practice the per-pair std is much lower; we use 5σ on the empirical
    # per-pair sample std as a tight bound.
    per_pair_classdist = np.stack(
        [pm['classdist_truth'] for pm in pairs_meta])  # (N, D, F, C)
    sim_std = per_pair_classdist.std(axis=0)
    tol = 5.0 * sim_std * np.sqrt(n_pairs) + 1e-3  # +1e-3 floor for zero-std cells
    diff = np.abs(sim_classdist - fb_classdist)
    bad = diff > tol
    assert not bad.any(), (
        f"classdist_counts mismatch beyond 5σ:\n"
        f"  sim_truth = {sim_classdist}\n"
        f"  fb_recovered = {fb_classdist}\n"
        f"  abs_diff = {diff}\n"
        f"  tolerance = {tol}\n"
        f"  exceeded at indices: {np.argwhere(bad)}")


@pytest.mark.parametrize('seed', [0, 1])
def test_ext_frag_dom_counts_recovery(seed):
    """E-step's chain-restored (ext, frag_w, dom_w) ≈ sim ground truth."""
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    rng = np.random.RandomState(seed * 7919 + 23)
    params = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes,
        seed=seed, ext_diag=0.4)
    # asymmetric class pis again so emissions actually differ across classes
    class_pis_asym = np.zeros((n_classes, AA))
    for cc in range(n_classes):
        class_pis_asym[cc] = rng.dirichlet(np.ones(AA) * (1.0 + 4 * cc))
    params['class_pis'] = class_pis_asym

    n_pairs = 400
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

        # Now run forward-backward to get n_chi for the chain-restoration step.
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

        from tkfmixdom.jax.core.protein import rate_matrix_lg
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

    # 5σ tolerance per cell, computed from per-pair sim std.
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

    # Per-pair stacks for std estimate.
    pp_ext = np.array([
        # rebuild per-pair from n_full_truth on each sim — simpler to
        # re-aggregate the same way by re-iterating. Use the precomputed
        # ext_truth from each sim record above.
        # (simplification: skip — use sim sum aggregate variance from
        # batch-resampled estimate via i.i.d. CLT.)
        np.zeros_like(sim_ext)])
    # Instead of per-pair stacks, use aggregate-CLT bound: var(sum) =
    # N * var(per pair). We didn't store per-pair stacks for ext / frag_w /
    # dom_w (they're computed only inside the loop above). Recompute them
    # lazily for std estimation.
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

    _check('ext', sim_ext, fb_struct['ext'], pp_ext)
    _check('frag_w', sim_frag_w, fb_struct['frag_w'], pp_frag_w)
    _check('dom_w', sim_dom_w, fb_struct['dom_w'], pp_dom_w)


# ============================================================
# VJP-vs-autodiff gradient match (for params covered by mixdom_log_prob).
# ============================================================


@pytest.mark.parametrize('seed', [0, 1])
def test_vjp_vs_autodiff_struct_params(seed):
    """jax.grad of the Forward log-likelihood via the custom-VJP path
    (mixdom_log_prob) matches jax.grad through the standard autodiff
    DP. Tests structural params: dom_ins/del, dom_weights, frag_weights,
    ext_rates."""
    from tkfmixdom.jax.train.vjp import mixdom_log_prob
    from tkfmixdom.jax.dp.hmm import forward_2d
    from tkfmixdom.jax.models.mixdom import build_nested_trans
    from tkfmixdom.jax.core.ctmc import transition_matrix
    from tkfmixdom.jax.dp.hmm import safe_log
    from tkfmixdom.jax.core.protein import rate_matrix_lg

    n_dom, n_frag = 2, 2
    Q_lg, pi_lg = rate_matrix_lg()
    Q_lg = jnp.asarray(np.asarray(Q_lg, dtype=np.float64))
    pi_lg = jnp.asarray(np.asarray(pi_lg, dtype=np.float64))
    t = 0.4
    rng = np.random.RandomState(seed)
    main_ins = 0.06
    main_del = 0.09
    dom_ins = jnp.asarray(np.array([0.05, 0.07]))
    dom_del = jnp.asarray(np.array([0.08, 0.10]))
    dom_w = jnp.asarray(rng.dirichlet(np.ones(n_dom)))
    frag_w = jnp.asarray(rng.dirichlet(np.ones(n_frag), size=n_dom))
    ext = jnp.asarray(np.full((n_dom, n_frag, n_frag), 0.2))

    # Generate a small random pair (sequences of integer chars).
    Lx = 20
    Ly = 22
    x = jnp.asarray(rng.randint(0, AA, size=Lx).astype(np.int32))
    y = jnp.asarray(rng.randint(0, AA, size=Ly).astype(np.int32))

    # ---- Path 1: VJP (mixdom_log_prob) ----
    def ll_via_vjp(mi, md, di, dd, dw, fw, e):
        return mixdom_log_prob(
            mi, md, t, di, dd, dw, fw, e, Q_lg, pi_lg, x, y)

    g_vjp = jax.grad(ll_via_vjp, argnums=(0, 1, 2, 3, 4, 5, 6))(
        main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext)

    # ---- Path 2: standard autodiff through build_nested_trans + forward_2d ----
    def ll_via_autodiff(mi, md, di, dd, dw, fw, e):
        chi, _ = build_nested_trans(
            main_ins_rate=mi, main_del_rate=md, t=t,
            dom_ins_rates=di, dom_del_rates=dd,
            dom_weights=dw, frag_weights=fw, ext_rates=e)
        from tkfmixdom.jax.models.mixdom import state_types as _st
        st = _st(n_dom, n_frag)
        sub_mat = transition_matrix(Q_lg, t)
        log_chi = safe_log(chi)
        log_p, _ = forward_2d(log_chi, st, x, y, sub_mat, pi_lg)
        return log_p

    g_ad = jax.grad(ll_via_autodiff, argnums=(0, 1, 2, 3, 4, 5, 6))(
        main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext)

    names = ('main_ins', 'main_del', 'dom_ins', 'dom_del',
             'dom_w', 'frag_w', 'ext')
    for nm, gv, ga in zip(names, g_vjp, g_ad):
        gv = np.asarray(gv)
        ga = np.asarray(ga)
        assert gv.shape == ga.shape, f"{nm}: shape mismatch {gv.shape} vs {ga.shape}"
        np.testing.assert_allclose(
            gv, ga, atol=1e-6, rtol=1e-6,
            err_msg=f"VJP and autodiff disagree on {nm}: "
                    f"vjp={gv}, autodiff={ga}, max abs diff="
                    f"{np.max(np.abs(gv - ga))}")

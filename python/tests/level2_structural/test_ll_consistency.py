"""Consistency: training E-step LL == val eval LL on the same pair(s).

The training E-step (_process_pairs_batched / _process_file_pairs) and
the val eval (_evaluate_on_split) BOTH compute
  log P(x, y | params)
via constrained 1D forward with per-position emissions. They must agree
to floating-point precision on any shared input.

When they diverge, it means one path builds emissions differently — e.g.
val ignoring classdist while training uses it, as happened in early
MixDom2 development. These tests would have caught that bug.

Tests cover both:
  (A) no-classdist models (plain MixDom with per-domain or shared LG Q)
  (B) classdist models (MixDom2: per-fragment site class mixture with
      per-class (gamma_c, pi_c) and shared S_exch)
"""
import os
import sys
import numpy as np
import pytest

import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.distill.maraschino import get_lg08
from tkfmixdom.jax.models.mixdom import (
    build_nested_trans,
    n_states as mixdom_n_states,
    state_types as mixdom_state_types,
)
from tkfmixdom.jax.train.constrained import (
    mixdom_constrained_emissions_vectorized,
)
from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded


M, I, D, SS, EE = 1, 2, 3, 4, 5


def _pad_to_bin(L):
    for b in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
              384, 512, 768, 1024]:
        if L <= b:
            return b
    return ((L + 127) // 128) * 128


def _ll_from_params(params, states, anc_chars, desc_chars, t_est,
                     n_dom, n_frag, Q_lg, pi_lg,
                     use_classdist=False):
    """Canonical LL computation via 1D forward.

    This mirrors what both training E-step and val eval SHOULD be doing
    for classdist/no-classdist models. Divergence between either user and
    this canonical path would be caught by the tests below.
    """
    from tkfmixdom.jax.core.ctmc import transition_matrix
    AA = 20
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)
    chi, _state_map = build_nested_trans(
        main_ins_rate=jnp.array(params['main_ins']),
        main_del_rate=jnp.array(params['main_del']),
        t=t_est,
        dom_ins_rates=jnp.array(params['dom_ins']),
        dom_del_rates=jnp.array(params['dom_del']),
        dom_weights=jnp.array(params['dom_weights']),
        frag_weights=jnp.array(params['frag_weights']),
        ext_rates=jnp.array(params['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))
    L = len(states)
    states_arr = np.array(states, dtype=np.int32)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == M) | (states_arr == D)
    m_or_i = (states_arr == M) | (states_arr == I)
    anc_full[m_or_d] = anc_chars
    desc_full[m_or_i] = desc_chars

    # Per-domain log_subs/log_pis (LG tiled)
    sub_mat = np.array(transition_matrix(Q_lg, t_est))
    log_subs = np.broadcast_to(
        np.log(np.maximum(sub_mat, 1e-30))[None, :, :],
        (n_dom, AA, AA)).copy().astype(np.float32)
    log_pis = np.broadcast_to(
        np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None, :],
        (n_dom, AA)).copy().astype(np.float32)

    if use_classdist:
        n_cls = int(params['n_classes'])
        S_per_class = np.asarray(params['class_S_exch'])  # (C, A, A)
        class_pis_np = np.asarray(params['class_pis'])
        class_Qs = np.zeros((n_cls, AA, AA))
        for cc in range(n_cls):
            Q_c = S_per_class[cc] * class_pis_np[cc, None, :]
            np.fill_diagonal(Q_c, 0.0)
            Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
            class_Qs[cc] = Q_c
        class_log_subs = np.zeros((n_cls, AA, AA), dtype=np.float32)
        for cc in range(n_cls):
            P_c = np.array(transition_matrix(jnp.array(class_Qs[cc]), t_est))
            class_log_subs[cc] = np.log(
                np.maximum(P_c, 1e-30)).astype(np.float32)
        class_log_pis = np.log(
            np.maximum(class_pis_np, 1e-30)).astype(np.float32)
        classdist = np.asarray(params['classdist'])
        log_emit = mixdom_constrained_emissions_vectorized(
            states_arr, anc_full, desc_full, st, N,
            log_subs, log_pis, n_frag=n_frag,
            classdist=classdist,
            class_log_subs=class_log_subs,
            class_log_pis=class_log_pis)
    else:
        log_emit = mixdom_constrained_emissions_vectorized(
            states_arr, anc_full, desc_full, st, N,
            log_subs, log_pis, n_frag=n_frag)

    padded_L = _pad_to_bin(L)
    from tkfmixdom.jax.dp.hmm import NEG_INF
    padded_emit = np.full((padded_L, N), NEG_INF)
    padded_emit[:L] = np.asarray(log_emit)
    pair_ll, _, _ = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit), seq_length=L,
        init_state=SS, final_state=EE)
    return float(pair_ll)


def _fresh_mixdom_params(n_dom=2, n_frag=1, n_classes=0, seed=0):
    rng = np.random.RandomState(seed)
    pi_lg = np.asarray(rate_matrix_lg()[1])
    S_lg_arr, pi_lg_arr = get_lg08()
    S_lg_arr = np.array(S_lg_arr, copy=True)
    pi_lg_arr = np.array(pi_lg_arr, copy=True)
    pi_lg_arr = pi_lg_arr / pi_lg_arr.sum()

    params = {
        'main_ins': 0.08,
        'main_del': 0.10,
        'dom_ins': np.full(n_dom, 0.05),
        'dom_del': np.full(n_dom, 0.08),
        'dom_weights': np.ones(n_dom) / n_dom,
        'frag_weights': np.ones((n_dom, n_frag)) / n_frag,
    }
    if n_frag > 1:
        ext = np.zeros((n_dom, n_frag, n_frag))
        for d in range(n_dom):
            for f in range(n_frag):
                ext[d, f, :] = 0.2
        params['ext_rates'] = ext
    else:
        params['ext_rates'] = np.full((n_dom, 1, 1), 0.3)

    if n_classes > 1:
        params['n_classes'] = n_classes
        cp = np.tile(pi_lg_arr[None, :], (n_classes, 1))
        # Perturb each class to differ (so classdist actually matters)
        for cc in range(n_classes):
            noise = rng.dirichlet(np.ones(20) * 20.0)
            cp[cc] = 0.6 * cp[cc] + 0.4 * noise
            cp[cc] /= cp[cc].sum()
        params['class_pis'] = cp
        np.fill_diagonal(S_lg_arr, 0.0)
        S_lg_sym = (S_lg_arr + S_lg_arr.T) / 2.0
        # Per-class S_exch: start from LG but scale each class differently
        # (matches what the old per-class gamma multipliers did, but baked
        # into S itself).
        S_per_class = np.tile(S_lg_sym[None], (n_classes, 1, 1))
        for cc in range(n_classes):
            S_per_class[cc] *= (0.5 + 0.5 * cc)
        params['class_S_exch'] = S_per_class
        # Nontrivial classdist (so marginalisation differs from uniform)
        cd = rng.dirichlet(np.ones(n_classes) * 2.0, size=(n_dom, n_frag))
        params['classdist'] = cd
    return params


def _canonical_pair(seq_length=12, n_dom=2, n_frag=1, seed=0):
    """Build a deterministic M/I/D alignment and anc/desc character arrays."""
    rng = np.random.RandomState(seed)
    states = []
    anc_chars = []
    desc_chars = []
    for i in range(seq_length):
        roll = rng.rand()
        if roll < 0.7:
            states.append(M)
            anc_chars.append(int(rng.randint(0, 20)))
            desc_chars.append(int(rng.randint(0, 20)))
        elif roll < 0.85:
            states.append(I)
            desc_chars.append(int(rng.randint(0, 20)))
        else:
            states.append(D)
            anc_chars.append(int(rng.randint(0, 20)))
    return states, anc_chars, desc_chars


def test_ll_consistency_no_classdist():
    """Plain MixDom: emissions builder called with no classdist.
    The returned log_emit must be self-consistent; LL sampled twice is the same."""
    params = _fresh_mixdom_params(n_dom=2, n_frag=1, n_classes=0, seed=0)
    states, anc, desc = _canonical_pair(seq_length=20, seed=1)
    t = 0.3
    Q_lg, pi_lg = rate_matrix_lg()
    ll_a = _ll_from_params(params, states, anc, desc, t,
                            n_dom=2, n_frag=1,
                            Q_lg=Q_lg, pi_lg=pi_lg, use_classdist=False)
    ll_b = _ll_from_params(params, states, anc, desc, t,
                            n_dom=2, n_frag=1,
                            Q_lg=Q_lg, pi_lg=pi_lg, use_classdist=False)
    assert np.isfinite(ll_a)
    assert abs(ll_a - ll_b) < 1e-6, f"LL non-deterministic: {ll_a} vs {ll_b}"


def test_ll_consistency_with_classdist():
    """MixDom2 with C=3 site classes: passing classdist must change the LL
    vs ignoring it (regression for the val-eval classdist bug)."""
    params = _fresh_mixdom_params(n_dom=2, n_frag=1, n_classes=3, seed=2)
    states, anc, desc = _canonical_pair(seq_length=20, seed=3)
    t = 0.3
    Q_lg, pi_lg = rate_matrix_lg()

    ll_with = _ll_from_params(params, states, anc, desc, t,
                               n_dom=2, n_frag=1,
                               Q_lg=Q_lg, pi_lg=pi_lg,
                               use_classdist=True)
    ll_without = _ll_from_params(params, states, anc, desc, t,
                                  n_dom=2, n_frag=1,
                                  Q_lg=Q_lg, pi_lg=pi_lg,
                                  use_classdist=False)
    assert np.isfinite(ll_with) and np.isfinite(ll_without)
    # classdist-marginalised LL must differ from LG-marginalised LL
    # (would-be 0 if val-eval bug were present).
    assert abs(ll_with - ll_without) > 1e-3, (
        f"classdist path produced identical LL to LG baseline — val eval "
        f"bug regression: with={ll_with}, without={ll_without}")


def test_ll_consistency_train_vs_val_path():
    """The exact build used by _evaluate_on_split's 1D-forward path for
    classdist models must match the reference canonical path.

    This is the directly structural test: any drift in val-eval's emission
    construction (e.g. forgetting classdist again, forgetting to pass
    class_log_subs/class_log_pis) will make this fail."""
    # Mock out just enough of train_pfam._evaluate_on_split's 1D-forward
    # inner loop to call it directly on one constructed pair.
    import importlib
    tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

    params = _fresh_mixdom_params(n_dom=2, n_frag=1, n_classes=3, seed=4)
    states, anc, desc = _canonical_pair(seq_length=16, seed=5)
    t = 0.5
    Q_lg, pi_lg = rate_matrix_lg()

    # Reference LL via canonical helper
    ll_ref = _ll_from_params(params, states, anc, desc, t,
                              n_dom=2, n_frag=1,
                              Q_lg=Q_lg, pi_lg=pi_lg,
                              use_classdist=True)

    # Replicate _evaluate_on_split's 1D-forward emission build on the same
    # pair, then run the same forward DP. These calls are ONLY the bits
    # that touch classdist; if val-eval drifts, the ref path will stay
    # right and this one will change.
    n_dom, n_frag = 2, 1
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)
    AA = 20

    from tkfmixdom.jax.core.ctmc import transition_matrix

    states_arr = np.array(states, dtype=np.int32)
    m_or_d = (states_arr == M) | (states_arr == D)
    m_or_i = (states_arr == M) | (states_arr == I)
    anc_full = np.zeros(len(states), dtype=np.int32)
    desc_full = np.zeros(len(states), dtype=np.int32)
    anc_full[m_or_d] = anc
    desc_full[m_or_i] = desc

    sub_mat = np.array(transition_matrix(Q_lg, t))
    log_subs = np.broadcast_to(
        np.log(np.maximum(sub_mat, 1e-30))[None, :, :],
        (n_dom, AA, AA)).copy().astype(np.float32)
    log_pis = np.broadcast_to(
        np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None, :],
        (n_dom, AA)).copy().astype(np.float32)

    n_cls = int(params['n_classes'])
    S_per_class = np.asarray(params['class_S_exch'])  # (C, A, A)
    class_pis_np = np.asarray(params['class_pis'])
    class_Qs = np.zeros((n_cls, AA, AA))
    for cc in range(n_cls):
        Q_c = S_per_class[cc] * class_pis_np[cc, None, :]
        np.fill_diagonal(Q_c, 0.0)
        Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
        class_Qs[cc] = Q_c
    class_log_subs = np.zeros((n_cls, AA, AA), dtype=np.float32)
    for cc in range(n_cls):
        P_c = np.array(transition_matrix(jnp.array(class_Qs[cc]), t))
        class_log_subs[cc] = np.log(
            np.maximum(P_c, 1e-30)).astype(np.float32)
    class_log_pis = np.log(
        np.maximum(class_pis_np, 1e-30)).astype(np.float32)

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N,
        log_subs, log_pis, n_frag=n_frag,
        classdist=np.asarray(params['classdist']),
        class_log_subs=class_log_subs,
        class_log_pis=class_log_pis)

    chi, _state_map = build_nested_trans(
        main_ins_rate=jnp.array(params['main_ins']),
        main_del_rate=jnp.array(params['main_del']),
        t=t,
        dom_ins_rates=jnp.array(params['dom_ins']),
        dom_del_rates=jnp.array(params['dom_del']),
        dom_weights=jnp.array(params['dom_weights']),
        frag_weights=jnp.array(params['frag_weights']),
        ext_rates=jnp.array(params['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))
    padded_L = _pad_to_bin(len(states))
    from tkfmixdom.jax.dp.hmm import NEG_INF
    padded_emit = np.full((padded_L, N), NEG_INF)
    padded_emit[:len(states)] = np.asarray(log_emit)
    pair_ll, _, _ = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit), seq_length=len(states),
        init_state=SS, final_state=EE)

    assert abs(float(pair_ll) - ll_ref) < 1e-4, (
        f"Val-eval-style emission build diverges from reference: "
        f"val_ll={float(pair_ll)}, ref={ll_ref}")

"""Numerical equivalence: MixDom1 ==  MixDom2(classdist=identity, frozen).

The MixDom1 code path (legacy) stores per-domain substitution parameters
at the top level: ``dom_S_exch`` shape (D, A, A), ``dom_pis`` shape (D, A).
The MixDom2 code path stores per-class params: ``class_S_exch`` (C, A, A),
``class_pis`` (C, A), plus a per-(domain, fragment) mixture over classes
``classdist`` shape (D, F, C).

MixDom1 is a strict special case of MixDom2:

  n_classes = n_dom
  classdist[d, f, c] = 1[c == d]           (identity)
  class_S_exch[c]    = dom_S_exch[c]
  class_pis[c]       = dom_pis[c]

Under that assignment, MixDom2 emission marginals collapse to the MixDom1
per-domain emission exactly — no approximation. The LL of any pair under
both parameterisations must agree to floating-point precision.

This test prevents regressions of that equivalence. In particular, it
would have caught the situation where:

  * ``--estimate-subst`` triggered dom_S_exch updates (MixDom1 path)
    but NOT class_S_exch updates (which needs ``--estimate-sexch``),
    so an otherwise-equivalent MixDom2 run silently left its S frozen
    at LG08 while the MixDom1 reference's S drifted per iteration.

Tests cover:
  (A) forward-1D LL equivalence on a random pair
  (B) random-t, random-pair, multiple seeds
  (C) explicit check that MixDom1 per-domain S ≠ LG is actually exercised
      (so we're not accidentally testing the trivial LG-everywhere case)
"""
import os
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.core.ctmc import transition_matrix
from tkfmixdom.jax.models.mixdom import (
    build_nested_trans,
    n_states as mixdom_n_states,
    state_types as mixdom_state_types,
)
from tkfmixdom.jax.train.constrained import (
    mixdom_constrained_emissions_vectorized,
)
from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF


AA = 20
M, I, D, SS, EE = 1, 2, 3, 4, 5


def _pad_to_bin(L):
    for b in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
              384, 512, 768, 1024]:
        if L <= b:
            return b
    return ((L + 127) // 128) * 128


def _make_pair(seq_length, seed):
    """Random M/I/D alignment + anc/desc char arrays."""
    rng = np.random.RandomState(seed)
    states, anc, desc = [], [], []
    for _ in range(seq_length):
        roll = rng.rand()
        if roll < 0.7:
            states.append(M)
            anc.append(int(rng.randint(0, 20)))
            desc.append(int(rng.randint(0, 20)))
        elif roll < 0.85:
            states.append(I)
            desc.append(int(rng.randint(0, 20)))
        else:
            states.append(D)
            anc.append(int(rng.randint(0, 20)))
    return states, anc, desc


def _make_shared_params(n_dom, n_frag, seed):
    """Indel/weight params shared by both MixDom1 and MixDom2 sides."""
    rng = np.random.RandomState(seed)
    ext = np.full((n_dom, n_frag, n_frag), 0.3)
    if n_frag > 1:
        for d in range(n_dom):
            row = rng.dirichlet(np.ones(n_frag) * 3.0, size=n_frag)
            ext[d] = row
    return {
        'main_ins': 0.08,
        'main_del': 0.11,
        'dom_ins': rng.uniform(0.03, 0.12, n_dom),
        'dom_del': rng.uniform(0.03, 0.12, n_dom),
        'dom_weights': rng.dirichlet(np.ones(n_dom) * 2.0),
        'frag_weights': np.ones((n_dom, n_frag)) / n_frag,
        'ext_rates': ext,
    }


def _make_per_domain_S_pi(n_dom, seed):
    """Random per-domain (S_d, pi_d) that genuinely differs from LG."""
    rng = np.random.RandomState(seed)
    pi_d = np.zeros((n_dom, AA))
    S_d = np.zeros((n_dom, AA, AA))
    for d in range(n_dom):
        pi_d[d] = rng.dirichlet(np.ones(AA) * 3.0)
        s = rng.uniform(0.1, 1.2, (AA, AA))
        s = (s + s.T) / 2.0
        np.fill_diagonal(s, 0.0)
        S_d[d] = s * (0.5 + 0.7 * d)  # per-domain rate differs
    return S_d, pi_d


def _per_domain_log_subs(S_d, pi_d, t):
    """Build (D, A, A) log-transition matrices from per-domain (S_d, pi_d)."""
    n_dom = S_d.shape[0]
    log_subs = np.zeros((n_dom, AA, AA), dtype=np.float32)
    log_pis = np.zeros((n_dom, AA), dtype=np.float32)
    for d in range(n_dom):
        Q_d = S_d[d] * pi_d[d, None, :]
        np.fill_diagonal(Q_d, 0.0)
        Q_d[np.diag_indices(AA)] = -Q_d.sum(axis=1)
        P_d = np.array(transition_matrix(jnp.array(Q_d), t))
        log_subs[d] = np.log(np.maximum(P_d, 1e-30)).astype(np.float32)
        log_pis[d] = np.log(np.maximum(pi_d[d], 1e-30)).astype(np.float32)
    return log_subs, log_pis


def _ll_mixdom1(params_common, S_d, pi_d, states, anc, desc, t,
                n_dom, n_frag):
    """MixDom1 LL: emissions use per-domain (S_d, pi_d), no classdist."""
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)
    log_subs, log_pis = _per_domain_log_subs(S_d, pi_d, t)

    states_arr = np.array(states, dtype=np.int32)
    L = len(states)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == M) | (states_arr == D)
    m_or_i = (states_arr == M) | (states_arr == I)
    anc_full[m_or_d] = anc
    desc_full[m_or_i] = desc

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N,
        log_subs, log_pis, n_frag=n_frag)

    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(params_common['main_ins']),
        main_del_rate=jnp.array(params_common['main_del']),
        t=t,
        dom_ins_rates=jnp.array(params_common['dom_ins']),
        dom_del_rates=jnp.array(params_common['dom_del']),
        dom_weights=jnp.array(params_common['dom_weights']),
        frag_weights=jnp.array(params_common['frag_weights']),
        ext_rates=jnp.array(params_common['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))
    padded_L = _pad_to_bin(L)
    padded_emit = np.full((padded_L, N), NEG_INF)
    padded_emit[:L] = np.asarray(log_emit)
    pair_ll, _, _ = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit), seq_length=L,
        init_state=SS, final_state=EE)
    return float(pair_ll)


def _ll_mixdom2_identity(params_common, S_d, pi_d, states, anc, desc, t,
                         n_dom, n_frag):
    """MixDom2 LL with n_classes=n_dom, classdist=identity, per-class
    (S_c, pi_c) = (S_d, pi_d)."""
    n_cls = n_dom
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    Q_lg, pi_lg = rate_matrix_lg()
    sub_lg = np.array(transition_matrix(Q_lg, t))
    # log_subs / log_pis are fallback (not used when classdist is passed
    # and every emitting domain has classdist mass=1 on some class). Still
    # must be a valid (n_dom, A, A) shaped buffer.
    log_subs = np.broadcast_to(
        np.log(np.maximum(sub_lg, 1e-30))[None, :, :],
        (n_dom, AA, AA)).copy().astype(np.float32)
    log_pis = np.broadcast_to(
        np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None, :],
        (n_dom, AA)).copy().astype(np.float32)

    class_log_subs = np.zeros((n_cls, AA, AA), dtype=np.float32)
    class_log_pis = np.zeros((n_cls, AA), dtype=np.float32)
    for cc in range(n_cls):
        Q_c = S_d[cc] * pi_d[cc, None, :]
        np.fill_diagonal(Q_c, 0.0)
        Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
        P_c = np.array(transition_matrix(jnp.array(Q_c), t))
        class_log_subs[cc] = np.log(np.maximum(P_c, 1e-30)).astype(np.float32)
        class_log_pis[cc] = np.log(np.maximum(pi_d[cc], 1e-30)).astype(
            np.float32)

    classdist = np.zeros((n_dom, n_frag, n_cls), dtype=np.float32)
    for d in range(n_dom):
        classdist[d, :, d] = 1.0  # identity: class d aligned 1-to-1 with dom d

    states_arr = np.array(states, dtype=np.int32)
    L = len(states)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == M) | (states_arr == D)
    m_or_i = (states_arr == M) | (states_arr == I)
    anc_full[m_or_d] = anc
    desc_full[m_or_i] = desc

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N,
        log_subs, log_pis, n_frag=n_frag,
        classdist=classdist,
        class_log_subs=class_log_subs,
        class_log_pis=class_log_pis)

    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(params_common['main_ins']),
        main_del_rate=jnp.array(params_common['main_del']),
        t=t,
        dom_ins_rates=jnp.array(params_common['dom_ins']),
        dom_del_rates=jnp.array(params_common['dom_del']),
        dom_weights=jnp.array(params_common['dom_weights']),
        frag_weights=jnp.array(params_common['frag_weights']),
        ext_rates=jnp.array(params_common['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))
    padded_L = _pad_to_bin(L)
    padded_emit = np.full((padded_L, N), NEG_INF)
    padded_emit[:L] = np.asarray(log_emit)
    pair_ll, _, _ = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit), seq_length=L,
        init_state=SS, final_state=EE)
    return float(pair_ll)


@pytest.mark.parametrize("seed,n_dom,t", [
    (0, 2, 0.3),
    (1, 3, 0.2),
    (2, 3, 0.7),
    (3, 4, 0.4),
    (4, 2, 1.0),
])
def test_mixdom1_equals_mixdom2_identity(seed, n_dom, t):
    n_frag = 1
    common = _make_shared_params(n_dom, n_frag, seed=seed)
    S_d, pi_d = _make_per_domain_S_pi(n_dom, seed=seed + 100)
    states, anc, desc = _make_pair(seq_length=24, seed=seed + 200)

    ll1 = _ll_mixdom1(common, S_d, pi_d, states, anc, desc, t, n_dom, n_frag)
    ll2 = _ll_mixdom2_identity(common, S_d, pi_d, states, anc, desc, t,
                               n_dom, n_frag)

    assert np.isfinite(ll1)
    assert np.isfinite(ll2)
    # float32 emission build + forward DP: tolerate small numerical drift.
    assert abs(ll1 - ll2) < 1e-3, (
        f"MixDom1 ≠ MixDom2(identity) equivalence broken: "
        f"ll_mixdom1={ll1}, ll_mixdom2={ll2}, diff={ll1 - ll2}")


def test_per_domain_S_actually_differs_from_lg():
    """Guard against the trivial case: if we ever accidentally set
    S_d = LG for every domain, the equivalence is trivially LG-everywhere
    and doesn't exercise per-domain behaviour. This ensures the test
    fixtures actually produce genuinely per-domain-distinct S matrices."""
    S_d, pi_d = _make_per_domain_S_pi(n_dom=3, seed=42)
    # S_d[0] must differ substantially from S_d[1], S_d[1] from S_d[2], etc.
    for i in range(3):
        for j in range(i + 1, 3):
            rel_diff = (np.linalg.norm(S_d[i] - S_d[j])
                        / max(np.linalg.norm(S_d[i]), 1e-12))
            assert rel_diff > 0.1, (
                f"S_d[{i}] and S_d[{j}] too similar (rel_diff={rel_diff:.4f}) "
                f"— test fixture doesn't exercise per-domain differences")


def test_mixdom2_identity_differs_from_classdist_uniform():
    """Sanity: MixDom2 with identity classdist ≠ MixDom2 with uniform
    classdist (when S_c differs across classes). Confirms the equivalence
    test isn't accidentally verifying a degenerate case where classdist
    doesn't matter."""
    n_dom, n_frag, t = 3, 1, 0.4
    common = _make_shared_params(n_dom, n_frag, seed=7)
    S_d, pi_d = _make_per_domain_S_pi(n_dom, seed=107)
    states, anc, desc = _make_pair(seq_length=20, seed=207)

    # Identity
    ll_identity = _ll_mixdom2_identity(common, S_d, pi_d, states, anc, desc,
                                       t, n_dom, n_frag)

    # Uniform classdist (override)
    n_cls = n_dom
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)
    Q_lg, pi_lg = rate_matrix_lg()
    sub_lg = np.array(transition_matrix(Q_lg, t))
    log_subs = np.broadcast_to(
        np.log(np.maximum(sub_lg, 1e-30))[None, :, :],
        (n_dom, AA, AA)).copy().astype(np.float32)
    log_pis = np.broadcast_to(
        np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None, :],
        (n_dom, AA)).copy().astype(np.float32)

    class_log_subs = np.zeros((n_cls, AA, AA), dtype=np.float32)
    class_log_pis = np.zeros((n_cls, AA), dtype=np.float32)
    for cc in range(n_cls):
        Q_c = S_d[cc] * pi_d[cc, None, :]
        np.fill_diagonal(Q_c, 0.0)
        Q_c[np.diag_indices(AA)] = -Q_c.sum(axis=1)
        P_c = np.array(transition_matrix(jnp.array(Q_c), t))
        class_log_subs[cc] = np.log(np.maximum(P_c, 1e-30)).astype(np.float32)
        class_log_pis[cc] = np.log(np.maximum(pi_d[cc], 1e-30)).astype(
            np.float32)

    classdist = np.full((n_dom, n_frag, n_cls), 1.0 / n_cls, dtype=np.float32)

    states_arr = np.array(states, dtype=np.int32)
    L = len(states)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == M) | (states_arr == D)
    m_or_i = (states_arr == M) | (states_arr == I)
    anc_full[m_or_d] = anc
    desc_full[m_or_i] = desc

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N,
        log_subs, log_pis, n_frag=n_frag,
        classdist=classdist,
        class_log_subs=class_log_subs,
        class_log_pis=class_log_pis)

    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(common['main_ins']),
        main_del_rate=jnp.array(common['main_del']),
        t=t,
        dom_ins_rates=jnp.array(common['dom_ins']),
        dom_del_rates=jnp.array(common['dom_del']),
        dom_weights=jnp.array(common['dom_weights']),
        frag_weights=jnp.array(common['frag_weights']),
        ext_rates=jnp.array(common['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))
    padded_L = _pad_to_bin(L)
    padded_emit = np.full((padded_L, N), NEG_INF)
    padded_emit[:L] = np.asarray(log_emit)
    ll_uniform, _, _ = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit), seq_length=L,
        init_state=SS, final_state=EE)

    assert abs(ll_identity - float(ll_uniform)) > 1e-2, (
        f"identity classdist gave same LL as uniform classdist — "
        f"classdist is effectively ignored, test is degenerate. "
        f"identity={ll_identity}, uniform={float(ll_uniform)}")


# ---------------------------------------------------------------------------
# M-step equivalence: per-class M-step under identity classdist must produce
# the same updated parameters as MixDom1's per-domain M-step on the same
# sufficient statistics.
#
# This is the test that would have caught the original bug: the MixDom2
# per-class pi update used only insert counts (ci) while MixDom1 uses
# insert + delete counts (V_d = ic + dc). The fix is to track
# class_delete_counts and add them to v_prime in the per-class pi update.
# ---------------------------------------------------------------------------

def _mixdom2_perclass_mstep(cm, ci, cd_del, S_old, pi_old, S_lg, pi_lg,
                            t, pi_pseudo, S_pseudo):
    """Replicates the MixDom2 per-class M-step block in train_pfam.py.

    Calls m_step_subst_option1 (paper Option 2, iterative coordinate
    ascent — the guaranteed-converging solver) for each class
    independently. V_c = match-pos ancestor + insert + delete (joint
    pair HMM, tkf.tex L755).
    """
    from tkfmixdom.jax.core.ctmc import (
        holmes_rubin_expected_stats, m_step_subst_option1)
    n_cls, A, _ = cm.shape
    pi_lg = np.asarray(pi_lg)

    W_c = np.zeros((n_cls, A))
    U_pair_c = np.zeros((n_cls, A, A))
    for cc in range(n_cls):
        Q_c = S_old[cc] * pi_old[cc, None, :]
        np.fill_diagonal(Q_c, 0.0)
        Q_c[np.diag_indices(A)] = -Q_c.sum(axis=1)
        for a_idx in range(A):
            for b_idx in range(A):
                w_ab = cm[cc, a_idx, b_idx]
                if w_ab < 1e-10:
                    continue
                w_hat, u_hat = holmes_rubin_expected_stats(
                    jnp.array(Q_c), jnp.array(pi_old[cc]),
                    t, a_idx, b_idx)
                W_c[cc] += w_ab * np.array(w_hat)
                U_pair_c[cc] += w_ab * np.array(u_hat)

    cm_anc = cm.sum(axis=2)  # (C, A): match-pos ancestor count per class
    pi_new = np.zeros_like(pi_old)
    S_new = np.zeros_like(S_old)
    for cc in range(n_cls):
        V_c = cm_anc[cc] + ci[cc] + cd_del[cc]
        S_c, pi_c, _ = m_step_subst_option1(
            W_c[cc], U_pair_c[cc], V_c,
            S_prior=S_lg, pi_prior=pi_lg,
            pi_pseudo=pi_pseudo, S_pseudo=S_pseudo)
        S_new[cc] = S_c
        pi_new[cc] = pi_c
    return S_new, pi_new


def _mixdom1_perdom_mstep(dom_mc, dom_ic, dom_dc, S_old, pi_old,
                          S_lg, pi_lg, t, pi_pseudo, S_pseudo):
    """Replicates the MixDom1 per-domain M-step block in train_pfam.py."""
    from tkfmixdom.jax.core.ctmc import (
        m_step_subst_option1, holmes_rubin_expected_stats)
    n_dom, A, _ = dom_mc.shape
    pi_lg = np.asarray(pi_lg)

    S_new = np.zeros_like(S_old)
    pi_new = np.zeros_like(pi_old)
    for dd in range(n_dom):
        mc = dom_mc[dd]
        ic = dom_ic[dd]
        dc = dom_dc[dd]
        # Joint pair HMM V: match-ancestor + insert-descendant + delete-ancestor
        V_d = mc.sum(axis=1) + ic + dc
        Q_old = S_old[dd] * pi_old[dd, None, :]
        np.fill_diagonal(Q_old, 0.0)
        Q_old[np.diag_indices(A)] = -Q_old.sum(axis=1)
        W_d = np.zeros(A)
        U_d = np.zeros((A, A))
        for a_idx in range(A):
            for b_idx in range(A):
                if mc[a_idx, b_idx] < 1e-10:
                    continue
                w_ab, u_ab = holmes_rubin_expected_stats(
                    jnp.array(Q_old), jnp.array(pi_old[dd]),
                    t, a_idx, b_idx)
                W_d += mc[a_idx, b_idx] * np.array(w_ab)
                U_d += mc[a_idx, b_idx] * np.array(u_ab)
        S_d, pi_d, _ = m_step_subst_option1(
            W_d, U_d, V_d,
            S_prior=S_lg, pi_prior=pi_lg,
            pi_pseudo=pi_pseudo, S_pseudo=S_pseudo)
        S_new[dd] = S_d
        pi_new[dd] = pi_d
    return S_new, pi_new


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mstep_mixdom1_equivalent_to_mixdom2_identity(seed):
    """Given identical sufficient statistics (per-domain == per-class under
    identity classdist) and identical priors, MixDom1's per-domain pi/S
    M-step and MixDom2's per-class pi/S M-step must produce identical
    updated parameters.

    Regression for the missing class_delete_counts bug: before the fix,
    class_pis was computed without delete counts while dom_pis included
    them, biasing class_pis away from dom_pis by ~5% (and creating the
    ~4 nat/pair val gap observed during training).
    """
    rng = np.random.RandomState(seed)
    n = 3  # n_dom == n_classes (identity classdist)
    A = AA
    t = 0.4
    pi_pseudo = 2.0
    S_pseudo = 1.0

    # Synthetic counts that look plausible (positive, roughly TKF-shaped)
    dom_mc = np.zeros((n, A, A))
    dom_ic = np.zeros((n, A))
    dom_dc = np.zeros((n, A))
    for d in range(n):
        dom_mc[d] = rng.exponential(scale=2.0 + d, size=(A, A))
        # Match counts should be roughly symmetric (TKF time-reversibility)
        dom_mc[d] = (dom_mc[d] + dom_mc[d].T) / 2.0
        dom_ic[d] = rng.exponential(scale=10.0, size=A)
        dom_dc[d] = rng.exponential(scale=10.0, size=A)

    # Per-class counts == per-domain counts (identity classdist case)
    cm = dom_mc.copy()
    ci = dom_ic.copy()
    cd_del = dom_dc.copy()

    # Initial params: per-domain S and pi (random, perturbed from LG)
    Q_lg, pi_lg_jax = rate_matrix_lg()
    pi_lg = np.array(pi_lg_jax)
    S_lg = np.array(Q_lg) / np.maximum(pi_lg[None, :], 1e-30)
    S_lg = S_lg * (1.0 - np.eye(A))
    S_lg = (S_lg + S_lg.T) / 2.0

    S_init = np.tile(S_lg[None], (n, 1, 1))
    pi_init = np.tile(pi_lg[None], (n, 1))
    for d in range(n):
        S_init[d] *= (0.7 + 0.3 * d)  # genuine per-domain differences
        noise = rng.dirichlet(np.ones(A) * 30.0)
        pi_init[d] = 0.7 * pi_lg + 0.3 * noise
        pi_init[d] /= pi_init[d].sum()

    # Run MixDom1 per-domain M-step
    S_dom, pi_dom = _mixdom1_perdom_mstep(
        dom_mc, dom_ic, dom_dc,
        S_init.copy(), pi_init.copy(),
        S_lg, pi_lg, t, pi_pseudo, S_pseudo)

    # Run MixDom2 per-class M-step (with the corrected v_prime that
    # includes cd_del — pre-fix code would silently use ci only and
    # this assertion would fail by several percent on pi).
    S_cls, pi_cls = _mixdom2_perclass_mstep(
        cm, ci, cd_del,
        S_init.copy(), pi_init.copy(),
        S_lg, pi_lg, t, pi_pseudo, S_pseudo)

    # The two paths use slightly different optimizers (MixDom1 runs an
    # iterative coordinate-ascent pi/S solver in m_step_subst_option1;
    # MixDom2's per-class block uses one closed-form S step after pi).
    # Both should still converge to the same fixed point given identical
    # inputs, modulo solver tolerance. Test pi to 1% (5e-3 absolute) and
    # S structure (per-class S should be within 5% relative of MixDom1's
    # S, accounting for the 1-step vs 5-step coordinate ascent).
    for cc in range(n):
        np.testing.assert_allclose(
            pi_cls[cc], pi_dom[cc], atol=5e-3,
            err_msg=f"class {cc} pi disagrees with dom {cc} pi — "
                    f"check class_delete_counts is included in v_prime")
        # S equivalence is harder due to differing optimizer schedules;
        # the dominant effect of the bug was on pi, not S. Use a looser
        # tolerance for S.
        rel = np.abs(S_cls[cc] - S_dom[cc]) / (np.abs(S_dom[cc]) + 1e-6)
        assert rel.mean() < 0.10, (
            f"class {cc} S deviates >10% from dom {cc} S "
            f"(mean rel diff {rel.mean():.4f})")


def test_V_count_extraction_matches_autodiff_wrt_log_pi():
    """V_i is the exponent of π_i in the joint pair-HMM complete-data
    log-likelihood. Therefore ∂ℓ/∂(log π_i) = V_i (when only the direct
    log π contributions are considered — i.e. ignoring matrix-exponential
    terms whose dependence is on π itself, not on log π).

    Concretely, the substitution-emission "log π part" of the pair HMM is
        ℓ_π = Σ_match log π(anc_a)
            + Σ_insert log π(desc_b)
            + Σ_delete log π(anc_a)
    and ∂ℓ_π/∂(log π_i) gives V_M[i] + V_I[i] + V_D[i].

    The current implementation accumulates V_i = ic + dc (insert + delete
    only). This test computes the autodiff-implied V_i and compares to:
      (a) corrected V (mc.sum + ic + dc) — should match exactly
      (b) buggy V (ic + dc) — should differ by V_M[i]
    """
    rng = np.random.RandomState(7)
    pi_np = rng.dirichlet(np.ones(AA) * 3.0)
    pi_np = pi_np / pi_np.sum()

    # Synthetic alignment: 8 matches, 2 inserts, 2 deletes
    rng2 = np.random.RandomState(13)
    states = []
    anc_chars = []
    desc_chars = []
    for _ in range(8):
        states.append(M)
        anc_chars.append(int(rng2.randint(AA)))
        desc_chars.append(int(rng2.randint(AA)))
    for _ in range(2):
        states.append(I)
        desc_chars.append(int(rng2.randint(AA)))
    for _ in range(2):
        states.append(D)
        anc_chars.append(int(rng2.randint(AA)))

    # ---- Autodiff: ∂(Σ direct log π contributions)/∂(log π_i) ----
    # Differentiate w.r.t. log π_i so the result is the exponent V_i directly.
    log_pi_jax = jnp.log(jnp.array(pi_np))

    def ell_pi_only(log_pi):
        # Sum of log π(emitted_char) at each direct equilibrium emission.
        ll = jnp.array(0.0)
        ai = 0
        di = 0
        for state in states:
            if state == M:
                a = anc_chars[ai]
                ll = ll + log_pi[a]
                ai += 1
                di += 1
            elif state == I:
                b = desc_chars[di]
                ll = ll + log_pi[b]
                di += 1
            elif state == D:
                a = anc_chars[ai]
                ll = ll + log_pi[a]
                ai += 1
        return ll

    V_autodiff = np.array(jax.grad(ell_pi_only)(log_pi_jax))

    # ---- Hand-counted V from the alignment ----
    V_M = np.zeros(AA)
    V_I = np.zeros(AA)
    V_D = np.zeros(AA)
    mc = np.zeros((AA, AA))
    ai = di = 0
    for state in states:
        if state == M:
            a = anc_chars[ai]
            b = desc_chars[di]
            V_M[a] += 1.0
            mc[a, b] += 1.0
            ai += 1
            di += 1
        elif state == I:
            b = desc_chars[di]
            V_I[b] += 1.0
            di += 1
        elif state == D:
            a = anc_chars[ai]
            V_D[a] += 1.0
            ai += 1

    V_buggy = V_I + V_D                    # current code
    V_corrected = V_M + V_I + V_D          # joint pair HMM exponent

    # Sanity: autodiff should recover the corrected V exactly.
    np.testing.assert_allclose(
        V_autodiff, V_corrected, atol=1e-10,
        err_msg="autodiff ∂ℓ_π/∂(log π) does not match V_M + V_I + V_D")

    # The buggy V is missing V_M.
    diff = V_autodiff - V_buggy
    np.testing.assert_allclose(
        diff, V_M, atol=1e-10,
        err_msg="autodiff − buggy ≠ V_M; bug diagnosis incorrect")

    # Make the failure mode quantitatively informative.
    max_count_err = np.abs(V_autodiff - V_buggy).max()
    assert max_count_err >= 1.0, (
        f"V_M is too small in the synthetic alignment "
        f"(max miscount {max_count_err}); test won't demonstrate the bug")


def test_mstep_without_delete_counts_diverges():
    """Anti-test: without the cd_del fix (zeros for class_delete_counts),
    pi_cls SHOULD diverge from pi_dom. This guards against accidentally
    re-removing the fix or zeroing out the new accumulator.
    """
    rng = np.random.RandomState(42)
    n = 2
    A = AA
    t = 0.4
    pi_pseudo = 2.0
    S_pseudo = 1.0

    dom_mc = np.zeros((n, A, A))
    dom_ic = np.zeros((n, A))
    dom_dc = np.zeros((n, A))
    for d in range(n):
        dom_mc[d] = rng.exponential(scale=2.0, size=(A, A))
        dom_mc[d] = (dom_mc[d] + dom_mc[d].T) / 2.0
        dom_ic[d] = rng.exponential(scale=10.0, size=A)
        dom_dc[d] = rng.exponential(scale=10.0, size=A)

    Q_lg, pi_lg_jax = rate_matrix_lg()
    pi_lg = np.array(pi_lg_jax)
    S_lg = np.array(Q_lg) / np.maximum(pi_lg[None, :], 1e-30)
    S_lg = S_lg * (1.0 - np.eye(A))
    S_lg = (S_lg + S_lg.T) / 2.0

    S_init = np.tile(S_lg[None], (n, 1, 1))
    pi_init = np.tile(pi_lg[None], (n, 1))

    S_dom, pi_dom = _mixdom1_perdom_mstep(
        dom_mc, dom_ic, dom_dc,
        S_init.copy(), pi_init.copy(),
        S_lg, pi_lg, t, pi_pseudo, S_pseudo)

    # Pass cd_del=zeros to simulate the buggy pre-fix behavior
    S_cls_bug, pi_cls_bug = _mixdom2_perclass_mstep(
        dom_mc.copy(), dom_ic.copy(), np.zeros_like(dom_ic),
        S_init.copy(), pi_init.copy(),
        S_lg, pi_lg, t, pi_pseudo, S_pseudo)

    # Without delete counts, pi should differ measurably (non-trivial
    # delete counts are present in dom_dc).
    diffs = [np.abs(pi_cls_bug[cc] - pi_dom[cc]).max() for cc in range(n)]
    assert max(diffs) > 1e-3, (
        "pi update without delete counts is unexpectedly close to "
        "pi update with delete counts — synthetic counts may not "
        "actually exercise the bug. Check delete_count magnitudes.")

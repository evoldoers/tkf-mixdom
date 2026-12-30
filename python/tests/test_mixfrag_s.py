"""MixFrag-S (per-fragtype substitution matrices) unit tests: tied-matrix
reduction to the shared-matrix MixFrag E-step, residue-count conservation,
and a full-batch EM smoke test (LL non-decreasing, matrices diverge)."""
import json
import os

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.train.mixfrag_svi_bw import (
    estep_batch_mixfrag, estep_batch_mixfrag_s, bucket_pairs_lazy,
    stack_bucket_lazy, svi_bw_mixfrag_s, lg_prior_S_pi,
    m_step_subst_per_fragtype,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_GTR = os.path.join(_HERE, '..', 'pfam', 'gtr_refit_Qpi.npz')


def _gtr():
    if os.path.exists(_GTR):
        d = np.load(_GTR)
        return d['S'], d['pi'], d['Q']
    S_lg, pi_lg = lg_prior_S_pi()
    from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi
    return S_lg, pi_lg, np.asarray(build_Q_from_S_pi(jnp.asarray(S_lg), jnp.asarray(pi_lg)))


def _random_pairs(n, seed, lo=5, hi=24):
    rng = np.random.default_rng(seed)
    return [(rng.integers(0, 20, int(rng.integers(lo, hi))).astype(np.int32),
             rng.integers(0, 20, int(rng.integers(lo, hi))).astype(np.int32),
             float(rng.uniform(0.2, 1.5))) for _ in range(n)]


def test_mixfrag_s_tied_matrices_match_shared():
    S0, pi0, Q0 = _gtr()
    pairs = _random_pairs(12, 0)
    pairs[0][0][1] = 20   # a wildcard residue must not count and must not change log_p
    lam, mu = 0.046, 0.047
    exts, w = np.array([0.43, 0.86]), np.array([0.71, 0.29])
    for key, items in bucket_pairs_lazy(pairs).items():
        xs, ys, ts, Lx, Ly = stack_bucket_lazy(items, key)
        a = estep_batch_mixfrag(xs, ys, ts, Lx, Ly, lam, mu, exts, w, Q0, pi0)
        b = estep_batch_mixfrag_s(xs, ys, ts, Lx, Ly, lam, mu, exts, w,
                                  np.stack([Q0, Q0]), np.stack([pi0, pi0]))
        np.testing.assert_allclose(a['log_p'], b['log_p'], rtol=0, atol=1e-8)
        for k in ('B', 'D', 'S', 'F_f', 'E_f', 'L', 'M'):
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-8)
        mc, ins, de = (np.asarray(b[k]) for k in ('mc', 'ins', 'del'))
        n_wild_x = (xs >= 20).sum(axis=1)
        np.testing.assert_allclose(mc.sum((1, 2, 3)) + de.sum((1, 2)),
                                   Lx - n_wild_x, atol=1e-8)
        assert np.all(mc.sum((1, 2, 3)) + ins.sum((1, 2)) <= Ly + 1e-8)


def test_mixfrag_s_padded_chunk_entries_are_consistent():
    """A chunk padded by repeating its last pair gives the same per-pair
    statistics for the real entries."""
    S0, pi0, Q0 = _gtr()
    pairs = _random_pairs(3, 5, lo=10, hi=12)
    key, items = next(iter(bucket_pairs_lazy(pairs).items()))
    exts, w = np.array([0.5, 0.9]), np.array([0.6, 0.4])
    Qs, pis = np.stack([Q0, 1.3 * Q0]), np.stack([pi0, pi0])
    a = estep_batch_mixfrag_s(*stack_bucket_lazy(items, key), 0.05, 0.06, exts, w, Qs, pis)
    b = estep_batch_mixfrag_s(*stack_bucket_lazy(items, key, n_pad_to=8), 0.05, 0.06, exts, w, Qs, pis)
    n = len(items)
    for k in ('log_p', 'mc', 'ins', 'del', 'F_f', 'E_f'):
        np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k])[:n], atol=1e-10)


def test_mixfrag_s_full_batch_em_monotone_and_matrices_diverge():
    S0, pi0, _ = _gtr()
    pairs = _random_pairs(30, 11, lo=8, hi=30)
    out = svi_bw_mixfrag_s(pairs, n_total_pairs=len(pairs), n_fragtypes=2,
                           init_lam=0.046, init_mu=0.047,
                           init_exts=[0.43, 0.86], init_weights=[0.71, 0.29],
                           init_S=np.stack([S0, S0]), init_pi=np.stack([pi0, pi0]),
                           n_iter=4, full_batch=True, dp_mode='unaligned',
                           log_fn=lambda *a, **k: None, mem_bytes=2e8)
    lls = [h['mb_log_p_total'] for h in out['history']]
    assert np.all(np.diff(lls) >= -1e-6), lls
    assert np.abs(out['pi'][0] - out['pi'][1]).max() > 1e-8
    assert out['S'].shape == (2, 20, 20) and out['Q'].shape == (2, 20, 20)
    for f in range(2):
        np.testing.assert_allclose(out['Q'][f].sum(axis=1), 0.0, atol=1e-10)
        np.testing.assert_allclose(out['pi'][f].sum(), 1.0, atol=1e-10)
        np.testing.assert_allclose(out['S'][f], out['S'][f].T, atol=1e-12)


def test_m_step_subst_per_fragtype_prior_only_stays_near_prior():
    """With no data the pseudocount M-step returns a valid model close to
    the LG prior (not exactly: m_step_subst_option1 folds the S-prior's
    pseudo-transition column sums into V', so pi is pulled slightly)."""
    S_lg, pi_lg = lg_prior_S_pi()
    F, A = 2, 20
    S, pi, Q = m_step_subst_per_fragtype(np.zeros((F, A)), np.zeros((F, A, A)),
                                         np.zeros((F, A)), S_prior=S_lg,
                                         pi_prior=pi_lg, pi_pseudo=10., S_pseudo=5.)
    off = ~np.eye(A, dtype=bool)
    for f in range(F):
        np.testing.assert_allclose(pi[f].sum(), 1.0, atol=1e-10)
        assert np.all(pi[f] > 0)
        assert np.abs(pi[f] - pi_lg).max() < 0.03
        np.testing.assert_allclose(S[f], S[f].T, atol=1e-12)
        assert np.corrcoef(np.log(S[f][off]), np.log(S_lg[off]))[0, 1] > 0.9
        np.testing.assert_allclose(Q[f].sum(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(S[0], S[1])
    np.testing.assert_allclose(pi[0], pi[1])


# =========================================================================
# E-step modes: 'path' (1D alignment-conditioned), 'match_aligned', and the
# pair-format helpers.
# =========================================================================

import glob
import io

from tkfmixdom.jax.train.mixfrag_svi_bw import (
    estep_batch_mixfrag_s_path, estep_batch_mixfrag_s_match_aligned,
    bucket_pairs_lazy_path, stack_bucket_lazy_path,
    bucket_pairs_lazy_match_aligned, stack_bucket_lazy_match_aligned,
    as_mode_pairs, path_pair_from_decoded, xy_from_path_pair,
    match_positions_from_states,
    _mixfrag_s_log_emit_table, _mixfrag_chi_resolve_core,
    _mixfrag_s_residue_stats, _as_mfs_params,
)
from tkfmixdom.jax.train.tkf92_svi_bw import _bdi_stats_batch
from tkfmixdom.jax.core.params import (
    S as _S, M as _M, I as _I, D as _D, E as _E, mixfrag_trans)
from tkfmixdom.jax.core.ctmc import holmes_rubin_weighted_stats
from tkfmixdom.jax.dp.hmm import (
    NEG_INF, forward_backward_2d, mask_emissions_match_aligned)

_VAL_DIR = os.path.join(_HERE, '..', 'pfam', 'precompiled_v3_val')


def _random_alignment_pairs(n, seed, lo=5, hi=40):
    """Synthetic decoded tuples (x, y, states, anc, desc, t) with M/I/D runs."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi))
        states = rng.choice([1, 2, 3], L, p=[0.7, 0.15, 0.15]).astype(np.int32)
        x = rng.integers(0, 20, int((states != 2).sum())).astype(np.int32)
        y = rng.integers(0, 20, int((states != 3).sum())).astype(np.int32)
        anc = x.tolist()
        desc = y.tolist()
        out.append((x, y, states.tolist(), anc, desc, float(rng.uniform(0.2, 1.5))))
    return out


def _precompiled_pairs(n, seed, max_len=150, n_scan=4000):
    """n random decoded pairs from the first n_scan records of the v3 val
    corpus (max(Lx, Ly) <= max_len keeps the 2D reference affordable);
    synthetic fallback when the corpus is absent."""
    shards = sorted(glob.glob(os.path.join(_VAL_DIR, 'shard_*.jsonl.zst')))
    if not shards:
        return _random_alignment_pairs(n, seed)
    import zstandard
    from tkfmixdom.jax.util.pair_format import decode_pair
    recs = []
    dctx = zstandard.ZstdDecompressor()
    with open(shards[0], 'rb') as fh:
        for line in io.TextIOWrapper(dctx.stream_reader(fh), encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if max(len(r['x']), len(r['y'])) <= max_len and len(r['a']):
                recs.append(r)
            if len(recs) >= n_scan:
                break
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(recs), n, replace=False)
    return [decode_pair(recs[i])[:6] for i in ix]


def _extract_path_cells(states):
    """1-indexed grid cells visited by I and D states (scorer's helper)."""
    i = j = 0
    ii, ij, di, dj = [], [], [], []
    for s in states:
        if s == _M:
            i += 1; j += 1
        elif s == _I:
            j += 1; ii.append(i); ij.append(j)
        elif s == _D:
            i += 1; di.append(i); dj.append(j)
    return (np.array(ii, np.int32), np.array(ij, np.int32),
            np.array(di, np.int32), np.array(dj, np.int32))


def _mask_emissions_path(emit, state_types, ii, ij, di, dj):
    """The scorer's PATHCOND=1 mask: I states only at the path's insert
    cells, D states only at its delete cells (on top of the match mask)."""
    Lx1, Ly1, ns = emit.shape
    imask = jnp.zeros((Lx1, Ly1), dtype=bool).at[ii, ij].set(True)
    dmask = jnp.zeros((Lx1, Ly1), dtype=bool).at[di, dj].set(True)
    pen = (jnp.where((state_types == _I)[None, None, :] & ~imask[:, :, None], NEG_INF, 0.0)
           + jnp.where((state_types == _D)[None, None, :] & ~dmask[:, :, None], NEG_INF, 0.0))
    return emit + pen


def _estep_2d_pathmasked(x, y, states, t, lam, mu, exts, w, Qs, pis):
    """Reference: the 2D forward-backward with the scorer's PATHCOND=1
    masking of the per-fragtype table, producing the E-step statistics."""
    F = len(exts)
    A = pis.shape[-1]
    st = jnp.array([_S] + [_M] * F + [_I] * F + [_D] * F + [_E], dtype=jnp.int32)
    mi, mj = match_positions_from_states(states)
    ii, ij, di, dj = _extract_path_cells(states)
    lam_j, mu_j, exts_j, w_j, Qs_j, pis_j = _as_mfs_params(lam, mu, exts, w, Qs, pis)
    x_j, y_j, t_j = jnp.asarray(x, jnp.int32), jnp.asarray(y, jnp.int32), jnp.asarray(float(t))
    tau = mixfrag_trans(lam_j, mu_j, t_j, exts_j, w_j)
    log_trans = jnp.log(jnp.maximum(tau, 1e-30))
    table = _mixfrag_s_log_emit_table(st, x_j, y_j, t_j, Qs_j, pis_j)
    table = mask_emissions_match_aligned(table, st, jnp.asarray(mi), jnp.asarray(mj))
    table = _mask_emissions_path(table, st, ii, ij, di, dj)
    log_p, post, n_chi = forward_backward_2d(
        log_trans, st, x_j, y_j, None, None, log_emit_table=table,
        real_Lx=jnp.asarray(len(x), jnp.int32), real_Ly=jnp.asarray(len(y), jnp.int32))
    resolved5, F_f, E_f, L_coef, M_coef = _mixfrag_chi_resolve_core(
        n_chi, lam_j, mu_j, t_j, exts_j, w_j)
    Lx_pad, Ly_pad = post.shape[0] - 1, post.shape[1] - 1
    x_pad = jnp.zeros(Lx_pad, jnp.int32).at[:len(x)].set(x_j)
    y_pad = jnp.zeros(Ly_pad, jnp.int32).at[:len(y)].set(y_j)
    mc, wild, ins, dele = _mixfrag_s_residue_stats(
        post, x_pad, y_pad, jnp.asarray(len(x), jnp.int32),
        jnp.asarray(len(y), jnp.int32), F, A)
    W, U = jax.vmap(holmes_rubin_weighted_stats, in_axes=(0, 0, None, 0))(Qs_j, pis_j, t_j, mc)
    E_B, E_D, E_S = _bdi_stats_batch(resolved5[None], lam, mu, jnp.asarray([t]), jnp.asarray([t]))
    return {'log_p': log_p, 'B': E_B[0], 'D': E_D[0], 'S': E_S[0],
            'L': L_coef, 'M': M_coef, 'F_f': F_f, 'E_f': E_f,
            'mc': mc, 'wild': wild, 'ins': ins, 'del': dele, 'W': W, 'U': U}


def _run_path_estep(decoded, lam, mu, exts, w, Qs, pis):
    """Per-pair 'path' E-step dicts (list, in input order) through the
    bucketed / padded batched kernel."""
    pairs = as_mode_pairs(decoded, 'path')
    order = {id(p): i for i, p in enumerate(pairs)}
    out = [None] * len(pairs)
    for L_pad, items in bucket_pairs_lazy_path(pairs).items():
        st, an, de, Ls, ts = stack_bucket_lazy_path(items, L_pad)
        bd = estep_batch_mixfrag_s_path(st, an, de, Ls, ts, lam, mu, exts, w, Qs, pis)
        for k, p in enumerate(items):
            out[order[id(p)]] = {kk: np.asarray(v[k]) for kk, v in bd.items()}
    return out


def _two_models():
    S0, pi0, Q0 = _gtr()
    rng = np.random.default_rng(3)
    pi1 = pi0 * rng.uniform(0.5, 1.5, pi0.shape[0]); pi1 /= pi1.sum()
    from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi
    Q1 = np.asarray(build_Q_from_S_pi(jnp.asarray(S0 * 1.4), jnp.asarray(pi1)))
    return np.stack([Q0, Q1]), np.stack([pi0, pi1])


def test_path_1d_log_p_and_stats_match_2d_pathmasked():
    """(1) exactness: 1D path-conditioned log_p == 2D FB with the scorer's
    PATHCOND=1 mask to 1e-8, and the per-pair statistics agree to 1e-8."""
    decoded = _precompiled_pairs(20, seed=7)
    Qs, pis = _two_models()
    lam, mu = 0.046, 0.047
    exts, w = np.array([0.43, 0.86]), np.array([0.71, 0.29])
    got = _run_path_estep(decoded, lam, mu, exts, w, Qs, pis)
    for p, g in zip(decoded, got):
        x, y, states, _, _, t = p
        ref = _estep_2d_pathmasked(x, y, states, t, lam, mu, exts, w, Qs, pis)
        assert np.isfinite(g['log_p'])
        np.testing.assert_allclose(g['log_p'], ref['log_p'], rtol=0, atol=1e-8)
        for k in ('B', 'D', 'S', 'L', 'M', 'F_f', 'E_f', 'mc', 'ins', 'del'):
            np.testing.assert_allclose(g[k], np.asarray(ref[k]), rtol=0, atol=1e-8,
                                       err_msg=f'{k} Lx={len(x)} Ly={len(y)}')
        for k in ('W', 'U'):
            np.testing.assert_allclose(g[k], np.asarray(ref[k]), rtol=1e-8, atol=1e-8)


def test_path_1d_tied_matrices_shared_conventions():
    """(2) tied matrices: sum_f (anc_f + del_f) = Lx and
    sum_f (sum_b mc_f + ins_f) = Ly (the shared-matrix MixFrag residue
    conventions), each fragment ends once (sum_f E_f = #fragments >= 1),
    and a wildcard residue neither counts nor changes log_p."""
    S0, pi0, Q0 = _gtr()
    decoded = _precompiled_pairs(12, seed=11) + _random_alignment_pairs(8, 5)
    lam, mu = 0.046, 0.047
    exts, w = np.array([0.43, 0.86]), np.array([0.71, 0.29])
    Qs, pis = np.stack([Q0, Q0]), np.stack([pi0, pi0])
    got = _run_path_estep(decoded, lam, mu, exts, w, Qs, pis)
    for p, g in zip(decoded, got):
        x, y, states, _, _, t = p
        anc = g['mc'].sum(axis=2)
        np.testing.assert_allclose((anc + g['del']).sum(), len(x), atol=1e-8)
        np.testing.assert_allclose((g['mc'].sum(axis=1) + g['ins']).sum(), len(y), atol=1e-8)
        assert g['E_f'].sum() >= 1.0 - 1e-8
        assert g['F_f'].sum() <= len(states) - 1 + 1e-8
    # wildcard: residue index 20 at an M column drops out of mc and out of
    # the per-column emission (prob 1), identically for both fragtypes.
    x, y, states, anc, desc, t = decoded[0]
    sp = path_pair_from_decoded(x, y, states, anc, desc, t)
    st, an, de, Ls, ts = stack_bucket_lazy_path([sp], int(np.asarray(sp[0]).shape[0]))
    base = estep_batch_mixfrag_s_path(st, an, de, Ls, ts, lam, mu, exts, w, Qs, pis)
    m_col = int(np.flatnonzero(st[0] == 1)[0])
    an2 = an.copy(); an2[0, m_col] = 20
    wild = estep_batch_mixfrag_s_path(st, an2, de, Ls, ts, lam, mu, exts, w, Qs, pis)
    np.testing.assert_allclose(np.asarray(wild['mc']).sum(), np.asarray(base['mc']).sum() - 1, atol=1e-8)
    # log_p changes only by the dropped column's emission (pi[a] P[a,b]):
    a, b = int(an[0, m_col]), int(de[0, m_col])
    from tkfmixdom.jax.core.ctmc import transition_matrix
    P = np.asarray(transition_matrix(jnp.asarray(Q0), float(ts[0])))
    np.testing.assert_allclose(float(wild['log_p'][0]) - float(base['log_p'][0]),
                               -(np.log(pi0[a]) + np.log(P[a, b])), atol=1e-8)


def test_path_full_batch_em_monotone_200_pairs_8_iters():
    """(3) full-batch EM under the 1D objective: the total log-likelihood
    before each M-step is non-decreasing over 8 iterations on 200 pairs."""
    S0, pi0, _ = _gtr()
    decoded = _precompiled_pairs(200, seed=23, max_len=400, n_scan=6000)
    out = svi_bw_mixfrag_s(decoded, n_total_pairs=len(decoded), n_fragtypes=2,
                           init_lam=0.046, init_mu=0.047,
                           init_exts=[0.43, 0.86], init_weights=[0.71, 0.29],
                           init_S=np.stack([S0, S0]), init_pi=np.stack([pi0, pi0]),
                           n_iter=8, full_batch=True, dp_mode='path',
                           log_fn=lambda *a, **k: None)
    lls = [h['mb_log_p_total'] for h in out['history']]
    assert np.all(np.diff(lls) >= -1e-6), lls
    assert np.abs(out['pi'][0] - out['pi'][1]).max() > 1e-8
    for f in range(2):
        np.testing.assert_allclose(out['Q'][f].sum(axis=1), 0.0, atol=1e-10)
        np.testing.assert_allclose(out['pi'][f].sum(), 1.0, atol=1e-10)
    print('EM LLs:', lls)


def test_match_aligned_between_path_and_unaligned():
    """'match_aligned' sums a superset of the single path and a subset of all
    alignments: path <= match_aligned <= unaligned log_p; residue
    conservation holds; a pair with no matches is handled (mask padding)."""
    decoded = _precompiled_pairs(8, seed=31, max_len=80) + _random_alignment_pairs(4, 9, lo=4, hi=12)
    Qs, pis = _two_models()
    lam, mu = 0.046, 0.047
    exts, w = np.array([0.43, 0.86]), np.array([0.71, 0.29])
    got_path = _run_path_estep(decoded, lam, mu, exts, w, Qs, pis)
    ma_pairs = as_mode_pairs(decoded, 'match_aligned')
    un_pairs = as_mode_pairs(decoded, 'unaligned')
    for k, (pm, pu) in enumerate(zip(ma_pairs, un_pairs)):
        key = next(iter(bucket_pairs_lazy_match_aligned([pm])))
        xs, ys, ts, Lx, Ly, mis, mjs = stack_bucket_lazy_match_aligned([pm], key)
        ma = estep_batch_mixfrag_s_match_aligned(xs, ys, ts, Lx, Ly, mis, mjs,
                                                 lam, mu, exts, w, Qs, pis)
        un = estep_batch_mixfrag_s(*stack_bucket_lazy([pu], key), lam, mu, exts, w, Qs, pis)
        lp_p, lp_m, lp_u = float(got_path[k]['log_p']), float(ma['log_p'][0]), float(un['log_p'][0])
        assert lp_p <= lp_m + 1e-9 and lp_m <= lp_u + 1e-9, (lp_p, lp_m, lp_u)
        mc, ins, de = (np.asarray(ma[kk][0]) for kk in ('mc', 'ins', 'del'))
        np.testing.assert_allclose(mc.sum() + de.sum(), len(pm[0]), atol=1e-8)
        np.testing.assert_allclose(mc.sum() + ins.sum(), len(pm[1]), atol=1e-8)
        # every path is forced through each alignment match cell by an M
        # step (mask_emissions_match_pinned), so E[#matches] == n_match
        np.testing.assert_allclose(mc.sum(), len(pm[3]), atol=1e-8)
    # no-match pair: the -1 padding must not enable a spurious match cell
    x = np.array([1, 2, 3], np.int32); y = np.array([4, 5], np.int32)
    pm = (x, y, 0.7, np.zeros(0, np.int32), np.zeros(0, np.int32))
    key = next(iter(bucket_pairs_lazy_match_aligned([pm])))
    ma = estep_batch_mixfrag_s_match_aligned(*stack_bucket_lazy_match_aligned([pm], key),
                                             lam, mu, exts, w, Qs, pis)
    assert float(np.asarray(ma['mc']).sum()) < 1e-12 and np.isfinite(float(ma['log_p'][0]))


def test_as_mode_pairs_round_trip_and_format_errors():
    decoded = _random_alignment_pairs(5, 1)
    for x, y, states, anc, desc, t in decoded:
        sp = path_pair_from_decoded(x, y, states, anc, desc, t)
        x2, y2 = xy_from_path_pair(*sp[:3])
        np.testing.assert_array_equal(x2, x); np.testing.assert_array_equal(y2, y)
        mi, mj = match_positions_from_states(states)
        st = np.asarray(states)
        assert len(mi) == int((st == 1).sum())
        np.testing.assert_array_equal(x[mi], np.asarray(anc)[st[st != 2] == 1])
    p3 = as_mode_pairs(decoded, 'unaligned')
    assert all(len(p) == 3 for p in p3)
    assert all(len(p) == 5 for p in as_mode_pairs(decoded, 'match_aligned'))
    assert all(len(p) == 4 for p in as_mode_pairs(decoded, 'path'))
    with pytest.raises(ValueError):
        as_mode_pairs(p3, 'path')
    with pytest.raises(ValueError):
        svi_bw_mixfrag_s(p3, n_total_pairs=5, n_fragtypes=2, init_lam=0.05,
                         init_mu=0.05, init_exts=[0.4, 0.8], init_weights=[0.5, 0.5],
                         init_S=np.stack([_gtr()[0]] * 2), init_pi=np.stack([_gtr()[1]] * 2),
                         n_iter=1, full_batch=True, log_fn=lambda *a, **k: None)

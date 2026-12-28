"""Brute-force checks of the E-step quantities the basin2 drill relies on.

(1) 1D path-conditioned E-step (pc_estep.py / pc_fast.py route): for a tiny synthetic pair the
    batched FB kernel's log_prob, per-column posteriors and expected transition counts (incl. the
    S->first and last->E transitions) must equal an explicit enumeration over all state paths, the
    class-mixture emissions must equal an independent numpy/scipy formula, and
    log_prob == E_q[log emit] + E_q[log chi] + H(q) with H from the enumerated path distribution.
(2) 2D match-aligned E-step (os_estep.py route): forward_backward_2d(forward_only=False) with the
    match-aligned mask must equal an explicit enumeration over all monotone grid paths whose match
    steps lie on the given match cells (paths may skip matches: the mask is not a pin), with the
    same posterior / expected-count / entropy identities.

Runs on CPU (JAX_PLATFORMS=cpu) with the released d2f1 checkpoint's parameters.
"""
import itertools
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

PY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(PY, 'pfam', 'svibw_d2f1_nobali_1620.npz')
pytestmark = pytest.mark.skipif(not os.path.exists(CKPT), reason="released d2f1 checkpoint not present")


def _setup():
    import json, sys
    sys.path.insert(0, PY)
    _argv = sys.argv; sys.argv = ['x']
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from tkfmixdom.scripts import train_pfam
    from tkfmixdom.jax.models.mixdom import state_types as mixdom_state_types
    from tkfmixdom.jax.core.protein import rate_matrix_lg
    sys.argv = _argv
    (params, *_r) = train_pfam._load_checkpoint(CKPT)
    cfg = json.loads(str(np.load(CKPT, allow_pickle=True)['_config']))
    n_dom, n_frag = int(cfg['n_dom']), int(cfg['n_frag'])
    st = np.asarray(mixdom_state_types(n_dom, n_frag))
    cd = train_pfam._get_classdist_params(params)
    S_cls = np.asarray(cd['class_S_exch']); pis = np.asarray(cd['class_pis']); classdist = np.asarray(cd['classdist'])
    n_cls = pis.shape[0]; AA = 20
    class_Qs = np.zeros((n_cls, AA, AA))
    for c in range(n_cls):
        Qc = S_cls[c] * pis[c, None, :]; np.fill_diagonal(Qc, 0.0); Qc[np.diag_indices(AA)] = -Qc.sum(1); class_Qs[c] = Qc
    Q_lg, pi_lg = rate_matrix_lg()
    return dict(train_pfam=train_pfam, jnp=jnp, jax=jax, params=params, n_dom=n_dom, n_frag=n_frag, st=st, cd=cd,
                S_cls=S_cls, pis=pis, classdist=classdist, class_Qs=class_Qs, Q_lg=np.asarray(Q_lg), pi_lg=np.asarray(pi_lg))


def _logsumexp(a):
    a = np.asarray(a, float); m = a.max()
    return m + np.log(np.exp(a - m).sum())


def _dom_frag_of_state(s, n_frag):
    body = s - 2
    return body // (5 * n_frag), (body % (5 * n_frag)) % n_frag


def _numpy_class_emit(kind, a, b, t, ctx):
    """Independent class-mixture emission for a state in (domain d, frag f): returns (ns,) over body states."""
    from scipy.linalg import expm
    st = ctx['st']; ns = len(st); n_frag = ctx['n_frag']; cdist = ctx['classdist']; pis = ctx['pis']
    P = np.stack([expm(ctx['class_Qs'][c] * t) for c in range(pis.shape[0])])
    out = np.full(ns, -1e30)
    for s in range(2, ns):
        d, f = _dom_frag_of_state(s, n_frag)
        w = cdist[d, f]
        if kind == 1 and st[s] == 1:   # M
            out[s] = np.log(np.sum(w * pis[:, a] * P[:, a, b]))
        elif kind == 2 and st[s] == 2:  # I: emits desc b
            out[s] = np.log(np.sum(w * pis[:, b]))
        elif kind == 3 and st[s] == 3:  # D: emits anc a
            out[s] = np.log(np.sum(w * pis[:, a]))
    return out


def test_1d_pathcond_estep_bruteforce():
    ctx = _setup(); tp = ctx['train_pfam']; jnp = ctx['jnp']
    from tkfmixdom.jax.util.padding import pad_to_bin
    from tkfmixdom.jax.core.params import M, I, D
    from tkfmixdom.jax.dp.hmm import NEG_INF
    rng = np.random.RandomState(0)
    states = np.array([M, M, I, I, M, D, M], dtype=np.int32); L = len(states); t = 0.73
    anc = rng.randint(0, 20, size=L); desc = rng.randint(0, 20, size=L)
    anc_full = np.where((states == M) | (states == D), anc, 0).astype(np.int32)
    desc_full = np.where((states == M) | (states == I), desc, 0).astype(np.int32)
    st = ctx['st']; ns = len(st); n_dom, n_frag = ctx['n_dom'], ctx['n_frag']
    # --- the drivers' construction (same calls as pc_fast.py / train_pfam._process_pairs_batched) ---
    log_chi = np.asarray(tp._build_log_chi_stack(ctx['params'], jnp.array([t], dtype=jnp.float32)))[0]
    class_sub, _ = tp._build_per_pair_sub_matrices(np.array([t]), {'dom_Qs': ctx['class_Qs'], 'dom_pis': ctx['pis']}, ctx['Q_lg'], ctx['pi_lg'], ctx['pis'].shape[0])
    pl = pad_to_bin(L)
    sp = np.zeros(pl, np.int32); sp[:L] = states; ap = np.zeros(pl, np.int32); ap[:L] = anc_full; dp = np.zeros(pl, np.int32); dp[:L] = desc_full
    kern = tp._get_batched_emit_class_jit(n_dom, n_frag)
    subs_dummy = np.broadcast_to(ctx['Q_lg'][None], (n_dom, 20, 20)).copy(); pis_dummy = np.broadcast_to(ctx['pi_lg'][None], (n_dom, 20)).copy()
    em = np.asarray(kern(jnp.asarray(st), jnp.asarray(sp[None]), jnp.asarray(ap[None]), jnp.asarray(dp[None]), jnp.asarray(subs_dummy[None]),
                         jnp.asarray(pis_dummy), jnp.asarray(ctx['classdist']), jnp.asarray(class_sub), jnp.asarray(ctx['pis'])))[0]
    emit = np.full((pl, ns), NEG_INF); emit[:L] = em[:L]
    fb = tp._get_batched_fb_per_chi_jit('associative')
    lp, post, nchi = (np.asarray(z, float) for z in fb(jnp.asarray(log_chi[None]), jnp.asarray(emit[None]), jnp.array([L], dtype=jnp.int64)))
    lp, post, nchi = float(lp[0]), post[0], nchi[0]
    # --- independent emissions ---
    for k in range(L):
        ref = _numpy_class_emit(int(states[k]), int(anc_full[k]), int(desc_full[k]), t, ctx)
        ok = ref > -1e29
        assert np.allclose(emit[k][ok], ref[ok], atol=1e-6), (k, emit[k][ok] - ref[ok])
        assert np.all(emit[k][~ok] < -1e29)
    # --- brute-force enumeration over state paths ---
    allowed = [np.flatnonzero((st == states[k]) & (emit[k] > -1e29)) for k in range(L)]
    logw = []; paths = []
    for path in itertools.product(*allowed):
        w = log_chi[0, path[0]] + emit[0, path[0]]
        for k in range(1, L):
            w += log_chi[path[k - 1], path[k]] + emit[k, path[k]]
        w += log_chi[path[-1], 1]
        logw.append(w); paths.append(path)
    logw = np.array(logw); logZ = _logsumexp(logw); p = np.exp(logw - logZ)
    assert abs(lp - logZ) < 1e-8, (lp, logZ)
    post_bf = np.zeros((L, ns)); nchi_bf = np.zeros((ns, ns)); E_emit = 0.0
    for pi_, path in zip(p, paths):
        nchi_bf[0, path[0]] += pi_; nchi_bf[path[-1], 1] += pi_
        for k in range(L):
            post_bf[k, path[k]] += pi_; E_emit += pi_ * emit[k, path[k]]
            if k: nchi_bf[path[k - 1], path[k]] += pi_
    assert np.allclose(post[:L], post_bf, atol=1e-8) and np.all(post[L:] == 0)
    assert np.allclose(nchi, nchi_bf, atol=1e-8), np.abs(nchi - nchi_bf).max()
    H = -np.sum(p * np.log(np.maximum(p, 1e-300)))
    E_chi = np.sum(np.where(nchi > 0, nchi * log_chi, 0.0))
    E_emit_drv = np.sum(np.where(post[:L] > 0, post[:L] * np.where(emit[:L] > -1e29, emit[:L], 0.0), 0.0))
    assert abs(E_emit_drv - E_emit) < 1e-8
    assert abs(lp - (E_emit + E_chi + H)) < 1e-8, (lp, E_emit + E_chi + H)
    assert H > 0


def test_2d_match_aligned_estep_bruteforce():
    ctx = _setup(); tp = ctx['train_pfam']; jnp = ctx['jnp']; jax = ctx['jax']
    from tkfmixdom.jax.util.padding import pad_to_bin
    from tkfmixdom.jax.core.ctmc import transition_matrix
    from tkfmixdom.jax.dp.hmm import NEG_INF, mask_emissions_match_aligned, forward_backward_2d, pair_hmm_emissions_per_class
    st = ctx['st']; ns = len(st); n_dom, n_frag = ctx['n_dom'], ctx['n_frag']; t = 0.61
    rng = np.random.RandomState(1)
    x = rng.randint(0, 20, size=3).astype(np.int32); y = rng.randint(0, 20, size=4).astype(np.int32); Lx, Ly = len(x), len(y)
    mi = np.array([0, 2], np.int32); mj = np.array([1, 3], np.int32)      # x0~y1, x2~y3 (0-indexed)
    Lxp, Lyp = pad_to_bin(Lx), pad_to_bin(Ly)
    xp = np.zeros(Lxp, np.int32); xp[:Lx] = x; yp = np.zeros(Lyp, np.int32); yp[:Ly] = y
    LOG_FLOOR = float(np.log(1e-30))
    log_chi = np.maximum(np.asarray(tp._build_log_chi_stack(ctx['params'], jnp.array([t], dtype=jnp.float32)))[0], LOG_FLOOR)
    csub = np.asarray(jax.vmap(lambda Qc: transition_matrix(Qc, t))(jnp.asarray(ctx['class_Qs'])))
    st_j = jnp.asarray(st)
    et = pair_hmm_emissions_per_class(st_j, jnp.asarray(xp), jnp.asarray(yp), jnp.asarray(csub), jnp.asarray(ctx['pis']), jnp.asarray(ctx['classdist']), n_dom, n_frag)
    et = mask_emissions_match_aligned(et, st_j, jnp.asarray(mi), jnp.asarray(mj))
    lp, post, nchi = forward_backward_2d(jnp.asarray(log_chi), st_j, jnp.asarray(xp), jnp.asarray(yp), None, None, log_emit_table=et,
                                         real_Lx=jnp.int32(Lx), real_Ly=jnp.int32(Ly), forward_only=False)
    lpf = forward_backward_2d(jnp.asarray(log_chi), st_j, jnp.asarray(xp), jnp.asarray(yp), None, None, log_emit_table=et,
                              real_Lx=jnp.int32(Lx), real_Ly=jnp.int32(Ly), forward_only=True)
    lp = float(lp); lpf = float(lpf); post = np.asarray(post, float); nchi = np.asarray(nchi, float); et = np.asarray(et, float)
    assert abs(lp - lpf) < 1e-9
    # independent emission check on real cells (M only on match cells after the mask)
    match_cells = set(zip((mi + 1).tolist(), (mj + 1).tolist()))
    for i in range(1, Lx + 1):
        for j in range(1, Ly + 1):
            for kind, a, b in ((1, x[i - 1], y[j - 1]), (2, 0, y[j - 1]), (3, x[i - 1], 0)):
                ref = _numpy_class_emit(kind, int(a), int(b), t, ctx); ok = ref > -1e29
                if kind == 1 and (i, j) not in match_cells:
                    assert np.all(et[i, j][ok] < -1e29); continue
                assert np.allclose(et[i, j][ok], ref[ok], atol=1e-6), (i, j, kind)
    # brute force: all monotone paths (0,0)->(Lx,Ly); M steps only on match cells (mask, not pin)
    step = {1: (1, 1), 2: (0, 1), 3: (1, 0)}
    def walks(i, j):
        if (i, j) == (Lx, Ly): yield []; return
        for kind, (di, dj) in step.items():
            ni, nj = i + di, j + dj
            if ni > Lx or nj > Ly: continue
            if kind == 1 and (ni, nj) not in match_cells: continue
            for rest in walks(ni, nj): yield [(kind, ni, nj)] + rest
    logw = []; recs = []
    for walk in walks(0, 0):
        allowed = [np.flatnonzero((st == kind) & (et[i, j] > -1e29)) for kind, i, j in walk]
        for path in itertools.product(*allowed):
            w = log_chi[0, path[0]] + et[walk[0][1], walk[0][2], path[0]]
            for k in range(1, len(walk)):
                w += log_chi[path[k - 1], path[k]] + et[walk[k][1], walk[k][2], path[k]]
            w += log_chi[path[-1], 1]
            logw.append(w); recs.append((walk, path))
    logw = np.array(logw); logZ = _logsumexp(logw); p = np.exp(logw - logZ)
    assert len(recs) > 0 and abs(lp - logZ) < 1e-8, (lp, logZ)
    post_bf = np.zeros((Lx + 1, Ly + 1, ns)); nchi_bf = np.zeros((ns, ns)); E_emit = 0.0
    for pi_, (walk, path) in zip(p, recs):
        nchi_bf[0, path[0]] += pi_; nchi_bf[path[-1], 1] += pi_
        for k, (kind, i, j) in enumerate(walk):
            post_bf[i, j, path[k]] += pi_; E_emit += pi_ * et[i, j, path[k]]
            if k: nchi_bf[path[k - 1], path[k]] += pi_
    # forward_backward_2d reports the start state S with posterior 1 at cell (0,0) (and E nowhere); the
    # enumeration counts only emitting body states, so compare body states and check S/E separately.
    assert np.allclose(post[:Lx + 1, :Ly + 1, 2:], post_bf[:, :, 2:], atol=1e-8), np.abs(post[:Lx + 1, :Ly + 1, 2:] - post_bf[:, :, 2:]).max()
    assert post[0, 0, 0] == pytest.approx(1.0) and np.sum(post[:, :, 0]) == pytest.approx(1.0) and np.sum(post[:, :, 1]) == 0
    assert np.all(post[Lx + 1:, :, 2:] == 0) and np.all(post[:, Ly + 1:, 2:] == 0)
    assert np.allclose(nchi, nchi_bf, atol=1e-8), np.abs(nchi - nchi_bf).max()
    # os_estep.py's energy/entropy split
    et_m = np.where(et > -1e29, et, 0.0)
    E_emit_drv = float(np.sum(post[:et.shape[0], :et.shape[1]] * et_m))
    E_chi = float(np.sum(np.where(nchi > 0, nchi * log_chi, 0.0)))
    H = -np.sum(p * np.log(np.maximum(p, 1e-300)))
    assert abs(E_emit_drv - E_emit) < 1e-8
    assert abs(lp - (E_emit + E_chi + H)) < 1e-8, (lp, E_emit + E_chi + H)
    # the mask must admit paths that skip a match (no pinning): count walks with < 2 match steps
    n_skip = sum(1 for walk, _ in recs if sum(1 for kind, _, _ in walk if kind == 1) < 2)
    assert n_skip > 0

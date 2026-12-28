"""Reduction tests: each one proves one component of the pc / os scoring stack.

  (a) MixFrag F=1 == TKF92 == MixFrag-S F=1 on real validation pairs, through the
      os scorer's own composition (make_*_pair_hmm -> floored log_trans ->
      pair_hmm_emissions / pair_hmm_emissions_per_fragtype -> match-aligned mask
      [-> path mask] -> forward_backward_2d), for both the ordering-summed (os)
      and the path-conditioned (PATHCOND=1) values; the 2D path-masked pc is
      also cross-checked against the 1D path machinery (pairwise_log_likelihood
      for TKF92, estep_batch_mixfrag_s_path_forward_only for MixFrag-S).
  (b) Type-symmetric MixDom: a d2f1 checkpoint whose two domain types are copies
      of the d1f1 type (dom_weights 0.37 / 0.63) gives the same pc
      (train_pfam._process_pairs_batched, the score_pathcond_val machinery) and
      the same os (pair_hmm_emissions_per_class + mask + forward_backward_2d, the
      MODEL=d3f1 branch of score_matchaligned_val) as the d1f1 checkpoint.  Two
      d2f1 layouts: dom_* keys only (per-domain emission kernel) and the released
      d2f1 class-key layout (class_S_exch / class_pis / identity classdist).
      NOTE: this is the only legitimate MixDom reduction -- d1f1 does NOT reduce
      to TKF92 or MixFrag (top-level domain birth/death and empty domains remain).
  (c) MixFrag-S F=2 with identical matrices == MixFrag F=2: covered by
      tests/test_mixfrag_s.py (test_mixfrag_s_tied_matrices_match_shared,
      test_path_1d_tied_matrices_shared_conventions); not duplicated here.
  (d) The closed-form ordering-summed TKF92 gap-block probability of
      tkf/body-tkf92.tex ("Gap probabilities summed over indel orderings": the
      zig-zag count sum, written with Gauss 2F1) reproduces the os scorer's 2D
      forward on short synthetic pairs, both with the match set pinned
      (mask_emissions_match_pinned) and, summed over match subsets, with the os
      scorer's own mask (mask_emissions_match_aligned).
  (e) Forced-ordering sanity check: MixFrag-S F=2 whose fragtypes emit disjoint
      residue sets (A-only / R-only); pc of the block-respecting path vs os, the
      posterior mass os leaves on other paths, and the path-sum identity.

Run on CPU (keeps the GPUs free):

    cd ~/tkf-mixdom/python && JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=2 \
        .venv/bin/python -m pytest tests/test_model_reductions.py -s -v
"""
import itertools
import json
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import numpy as np
import pytest
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from scipy.special import logsumexp

PY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PY not in sys.path:
    sys.path.insert(0, PY)

# Reuse the model adapters / enumeration helpers of the path-sum identity test
# (module import only: pulling its test_* names in would re-collect them here).
from tests import test_path_sum_identity as psi  # noqa: E402

from tkfmixdom.scripts import train_pfam  # noqa: E402  (psi already neutralised argv for the import)
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf92_trans  # noqa: E402
from tkfmixdom.jax.core.protein import rate_matrix_lg  # noqa: E402
from tkfmixdom.jax.core.ctmc import transition_matrix  # noqa: E402
from tkfmixdom.jax.dp.hmm import (  # noqa: E402
    NEG_INF, forward_backward_2d, mask_emissions_match_aligned,
    mask_emissions_match_pinned, pair_hmm_emissions, pair_hmm_emissions_per_class,
    pair_hmm_emissions_per_fragtype)
from tkfmixdom.jax.models.left_regular import (  # noqa: E402
    make_mixfrag_pair_hmm, make_tkf92_pair_hmm)
from tkfmixdom.jax.models.mixdom import state_types as mixdom_state_types  # noqa: E402
from tkfmixdom.jax.simulate.msa import alignment_to_states, pairwise_log_likelihood  # noqa: E402
from tkfmixdom.jax.train import mixfrag_svi_bw as mfs  # noqa: E402
from tkfmixdom.jax.util.padding import pad_to_bin  # noqa: E402

AA = 20
LOG_FLOOR = float(np.log(1e-30))            # the os scorer's transition floor
VAL_DIR = os.path.join(PY, 'pfam', 'precompiled_v3_val')
CKPT_D1F1 = os.path.join(PY, 'pfam', 'svibw_d1f1_nobali_1620.npz')
N_VAL_PAIRS = int(os.environ.get('REDUCTION_N_PAIRS', '200'))
TKF92_P = dict(ins_rate=0.04428, del_rate=0.04521, ext=0.677)   # the os scorer's MODEL=tkf92 defaults

REPORT = []


def _rel(a, b):
    return np.abs(a - b) / np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))


# ---------------------------------------------------------------------------
# The os scorer's composition, factored so the emission-table shape (not the
# number of matches) decides JIT retracing.
# ---------------------------------------------------------------------------

def mask_emissions_path(emit, state_types, ii, ij, di, dj):
    """score_matchaligned_val.py PATHCOND=1: I-type states may fire only at the
    path's insert cells and D-type states only at its delete cells (1-indexed)."""
    Lx1, Ly1, ns = emit.shape
    imask = jnp.zeros((Lx1, Ly1), dtype=bool).at[ii, ij].set(True)
    dmask = jnp.zeros((Lx1, Ly1), dtype=bool).at[di, dj].set(True)
    pen = jnp.where((state_types == I)[None, None, :] & ~imask[:, :, None], NEG_INF, 0.0) \
        + jnp.where((state_types == D)[None, None, :] & ~dmask[:, :, None], NEG_INF, 0.0)
    return emit + pen


def path_cells(states):
    """(mi, mj) 0-indexed match positions and (ii, ij, di, dj) 1-indexed I / D cells."""
    i = j = 0
    mi, mj, ii, ij, di, dj = [], [], [], [], [], []
    for s in states:
        if s == M:
            mi.append(i); mj.append(j); i += 1; j += 1
        elif s == I:
            j += 1; ii.append(i); ij.append(j)
        else:
            i += 1; di.append(i); dj.append(j)
    f = lambda v: np.asarray(v, dtype=np.int32)
    return f(mi), f(mj), f(ii), f(ij), f(di), f(dj)


def forward_os(log_trans, st_j, emit, Lx, Ly):
    """forward_backward_2d exactly as the os scorer calls it (forward_only, real lengths)."""
    Lxp, Lyp = emit.shape[0] - 1, emit.shape[1] - 1
    return float(forward_backward_2d(
        log_trans, st_j, jnp.zeros(Lxp, jnp.int32), jnp.zeros(Lyp, jnp.int32), None, None,
        log_emit_table=emit, real_Lx=jnp.int32(Lx), real_Ly=jnp.int32(Ly), forward_only=True))


def os_and_pc_2d(log_trans, st_j, emit, Lx, Ly, cells):
    """(os, pc) of one pair from its padded emission table: the match-aligned
    mask alone (os) and with the path mask on top (PATHCOND=1)."""
    mi, mj, ii, ij, di, dj = cells
    e_os = mask_emissions_match_aligned(emit, st_j, jnp.asarray(mi), jnp.asarray(mj))
    os_ = forward_os(log_trans, st_j, e_os, Lx, Ly)
    e_pc = mask_emissions_path(e_os, st_j, jnp.asarray(ii if len(ii) else [0]), jnp.asarray(ij if len(ij) else [0]),
                               jnp.asarray(di if len(di) else [0]), jnp.asarray(dj if len(dj) else [0]))
    pc = forward_os(log_trans, st_j, e_pc, Lx, Ly)
    return os_, pc


def load_val_pairs(n):
    """The first n validation pairs in the scorers' order (manifest shard order)."""
    if not os.path.isdir(VAL_DIR):
        pytest.skip(f'{VAL_DIR} missing')
    src = train_pfam.PrecompiledPairSource(VAL_DIR)
    out = []
    for p in src._decode_all()[:n]:
        x, y, states, anc, desc, t = p[:6]
        out.append((np.asarray(x, np.int32), np.asarray(y, np.int32), list(states), list(anc), list(desc), float(t)))
    return out


# ---------------------------------------------------------------------------
# (a) MixFrag F=1 == TKF92 == MixFrag-S F=1
# ---------------------------------------------------------------------------

class _F1Model:
    """One of the three F=1 models with the os scorer's own HMM builder and
    emission builder."""

    def __init__(self, kind):
        self.kind = kind
        Q, pi = rate_matrix_lg()
        self.Q = np.asarray(Q); self.pi = np.asarray(pi)
        self.P = TKF92_P

    def setup(self, t):
        self.t = t
        if self.kind == 'tkf92':
            lt, st, sub, _ = make_tkf92_pair_hmm(self.P['ins_rate'], self.P['del_rate'], t, self.P['ext'],
                                                 jnp.asarray(self.Q), jnp.asarray(self.pi))
        else:
            lt, st, sub, _ = make_mixfrag_pair_hmm(self.P['ins_rate'], self.P['del_rate'], t,
                                                   jnp.asarray([self.P['ext']]), jnp.asarray([1.0]),
                                                   jnp.asarray(self.Q), jnp.asarray(self.pi))
        self.log_trans = jnp.maximum(lt, LOG_FLOOR)
        self.st = np.asarray(st); self.st_j = jnp.asarray(st); self.sub = sub

    def emit(self, xp, yp):
        if self.kind == 'mixfrag_s':
            return pair_hmm_emissions_per_fragtype(self.st_j, xp, yp, self.sub[None], jnp.asarray(self.pi)[None])
        return pair_hmm_emissions(self.st_j, xp, yp, self.sub, jnp.asarray(self.pi))

    def pc_1d(self, x, y, states, anc, desc):
        if self.kind == 'tkf92':
            return float(pairwise_log_likelihood(self.log_trans, self.st_j, list(states), list(anc), list(desc),
                                                 self.sub, jnp.asarray(self.pi)))
        if self.kind == 'mixfrag_s':
            s, a, d, _ = mfs.path_pair_from_decoded(x, y, list(states), anc, desc, self.t)
            L = len(states); Lp = pad_to_bin(L)
            sp = np.zeros((1, Lp), np.int32); ap = np.zeros((1, Lp), np.int32); dp = np.zeros((1, Lp), np.int32)
            sp[0, :L] = s; ap[0, :L] = a; dp[0, :L] = d
            lp = mfs.estep_batch_mixfrag_s_path_forward_only(
                sp, ap, dp, np.array([L], np.int32), np.array([self.t]), self.P['ins_rate'], self.P['del_rate'],
                np.array([self.P['ext']]), np.array([1.0]), self.Q[None], self.pi[None])
            return float(np.asarray(lp)[0])
        return None


@pytest.mark.slow
def test_a_mixfrag_F1_and_mixfrag_s_F1_equal_tkf92_on_val_pairs():
    pairs = load_val_pairs(N_VAL_PAIRS)
    models = {k: _F1Model(k) for k in ('tkf92', 'mixfrag', 'mixfrag_s')}
    res = {k: dict(os=np.zeros(len(pairs)), pc=np.zeros(len(pairs)), pc1d=np.full(len(pairs), np.nan)) for k in models}
    for n, (x, y, states, anc, desc, t) in enumerate(pairs):
        cells = path_cells(states)
        xp, yp = jnp.asarray(psi.pad_seq(x)), jnp.asarray(psi.pad_seq(y))
        for k, m in models.items():
            m.setup(t)
            os_, pc = os_and_pc_2d(m.log_trans, m.st_j, m.emit(xp, yp), len(x), len(y), cells)
            res[k]['os'][n] = os_; res[k]['pc'][n] = pc
            v = m.pc_1d(x, y, states, anc, desc)
            if v is not None:
                res[k]['pc1d'][n] = v
    ref = res['tkf92']
    worst = {}
    for k in ('mixfrag', 'mixfrag_s'):
        for what in ('os', 'pc'):
            worst[f'{k}_{what}_vs_tkf92'] = float(np.abs(res[k][what] - ref[what]).max())
    worst['tkf92_pc2d_vs_pc1d'] = float(np.abs(ref['pc'] - ref['pc1d']).max())
    worst['mixfrag_s_pc2d_vs_pc1d'] = float(np.abs(res['mixfrag_s']['pc'] - res['mixfrag_s']['pc1d']).max())
    worst['os_minus_pc_min'] = float((ref['os'] - ref['pc']).min())
    print(f"[a] n={len(pairs)} LL/pair tkf92: os={ref['os'].mean():.4f} pc={ref['pc'].mean():.4f}; "
          f"mixfrag F=1: os={res['mixfrag']['os'].mean():.4f} pc={res['mixfrag']['pc'].mean():.4f}; "
          f"mixfrag_s F=1: os={res['mixfrag_s']['os'].mean():.4f} pc={res['mixfrag_s']['pc'].mean():.4f}")
    print(f'[a] max abs discrepancies: {worst}')
    REPORT.append(('a', worst))
    for k, v in worst.items():
        if k == 'os_minus_pc_min':
            assert v >= -1e-9, worst
        elif k.endswith('pc1d'):
            assert v <= 1e-6 * max(1.0, np.abs(ref['pc']).max()), worst   # 2D path mask vs 1D forward: different sum order
        else:
            assert v <= 1e-9 * max(1.0, np.abs(ref['os']).max()), worst   # same 5-state HMM, same code path


# ---------------------------------------------------------------------------
# (b) type-symmetric d2f1 == d1f1 (both production scorers)
# ---------------------------------------------------------------------------

def make_symmetric_d2f1(d1_path, out_path, with_class_keys, w=(0.37, 0.63)):
    d1 = np.load(d1_path, allow_pickle=True)
    cfg = json.loads(str(d1['_config'])); assert int(cfg['n_dom']) == 1 and int(cfg['n_frag']) == 1
    cfg2 = dict(cfg); cfg2['n_dom'] = 2
    z = dict(main_ins=d1['main_ins'], main_del=d1['main_del'],
             dom_ins=np.tile(d1['dom_ins'], 2), dom_del=np.tile(d1['dom_del'], 2), dom_weights=np.asarray(w, float),
             frag_weights=np.tile(d1['frag_weights'], (2, 1)), ext_rates=np.tile(d1['ext_rates'], (2, 1, 1)),
             dom_Qs=np.tile(d1['dom_Qs'], (2, 1, 1)), dom_S_exch=np.tile(d1['dom_S_exch'], (2, 1, 1)),
             dom_pis=np.tile(d1['dom_pis'], (2, 1)), em_iter=d1['em_iter'], _config=json.dumps(cfg2))
    if with_class_keys:        # the released d2f1 layout: one class per domain type, identity classdist
        z.update(n_classes_frag=np.int32(2), class_S_exch=np.tile(d1['dom_S_exch'], (2, 1, 1)),
                 class_pis=np.tile(d1['dom_pis'], (2, 1)), classdist=np.eye(2)[:, None, :].copy())
    np.savez(out_path, **z)
    return out_path


class _MixDomScorer:
    """Both production scorers' machinery for a train_pfam checkpoint."""

    def __init__(self, ckpt):
        (self.params, *_r) = train_pfam._load_checkpoint(ckpt)
        cfg = json.loads(str(np.load(ckpt, allow_pickle=True)['_config']))
        self.n_dom, self.n_frag = int(cfg['n_dom']), int(cfg['n_frag'])
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        self.st_raw = mixdom_state_types(self.n_dom, self.n_frag); self.st_j = jnp.asarray(self.st_raw)
        self.N = int(np.asarray(self.st_raw).shape[0])
        self.cd = train_pfam._get_classdist_params(self.params) if int(self.params.get('n_classes', 1)) > 1 else None
        self.fb_mode = train_pfam._resolve_fb_scan_mode(type('ns', (), {'fb_scan_mode': 'auto'})(), self.N)
        # os scorer (MODEL=d3f1) set-up, including its MixDom1-style fallback
        p = dict(self.params)
        if 'n_classes' not in p or 'class_S_exch' not in p:
            p['class_S_exch'] = np.asarray(p['dom_S_exch']); p['class_pis'] = np.asarray(p['dom_pis'])
            p['classdist'] = np.broadcast_to(np.eye(self.n_dom)[:, None, :], (self.n_dom, self.n_frag, self.n_dom)).copy()
            p['n_classes'] = self.n_dom
        self.n_cls = int(p['n_classes'])
        S_c = np.asarray(p['class_S_exch']); self.class_pis = np.asarray(p['class_pis']); self.classdist = np.asarray(p['classdist'])
        self.class_Qs = np.zeros((self.n_cls, AA, AA))
        for c in range(self.n_cls):
            Qc = S_c[c] * self.class_pis[c, None, :]
            np.fill_diagonal(Qc, 0.0); Qc[np.diag_indices(AA)] = -Qc.sum(axis=1)
            self.class_Qs[c] = Qc
        self._csub = jax.jit(lambda tt: jax.vmap(lambda Qc: transition_matrix(Qc, tt))(jnp.asarray(self.class_Qs)))

    def pc(self, pairs):
        """score_pathcond_val.py: one batched _process_pairs_batched call; per-pair
        values by one-pair calls (pc_perpair.py), whose sum is cross-checked."""
        kw = dict(dom_Qs=self.params.get('dom_Qs'), dom_pis=self.params.get('dom_pis'), classdist_params=self.cd,
                  n_dom=self.n_dom, n_frag=self.n_frag, fb_scan_mode=self.fb_mode)
        per = np.array([float(train_pfam._process_pairs_batched([p], self.params, self.st_raw, self.Q_lg, self.pi_lg, self.N,
                                                                 alignment_to_states, **kw)['total_ll']) for p in pairs])
        tot = float(train_pfam._process_pairs_batched(pairs, self.params, self.st_raw, self.Q_lg, self.pi_lg, self.N,
                                                      alignment_to_states, **kw)['total_ll'])
        return per, tot

    def os(self, pairs):
        out = np.zeros(len(pairs))
        for n, (x, y, states, anc, desc, t) in enumerate(pairs):
            lc = np.asarray(train_pfam._build_log_chi_stack(self.params, jnp.asarray(np.array([t], np.float32))))[0]
            log_trans = jnp.asarray(np.maximum(lc, LOG_FLOOR))
            csub = self._csub(jnp.float64(t))
            xp, yp = jnp.asarray(psi.pad_seq(x)), jnp.asarray(psi.pad_seq(y))
            emit = pair_hmm_emissions_per_class(self.st_j, xp, yp, csub, jnp.asarray(self.class_pis),
                                                jnp.asarray(self.classdist), self.n_dom, self.n_frag)
            mi, mj = path_cells(states)[:2]
            emit = mask_emissions_match_aligned(emit, self.st_j, jnp.asarray(mi), jnp.asarray(mj))
            out[n] = forward_os(log_trans, self.st_j, emit, len(x), len(y))
        return out


@pytest.mark.slow
def test_b_type_symmetric_d2f1_equals_d1f1(tmp_path):
    if not os.path.exists(CKPT_D1F1):
        pytest.skip(f'{CKPT_D1F1} missing')
    pairs = load_val_pairs(N_VAL_PAIRS)
    ck = {'d1f1': CKPT_D1F1,
          'sym_dom': make_symmetric_d2f1(CKPT_D1F1, str(tmp_path / 'd2f1_sym_dom.npz'), False),
          'sym_class': make_symmetric_d2f1(CKPT_D1F1, str(tmp_path / 'd2f1_sym_class.npz'), True)}
    res = {}
    for tag, path in ck.items():
        m = _MixDomScorer(path)
        per, tot = m.pc(pairs)
        os_ = m.os(pairs)
        res[tag] = dict(pc=per, pc_total=tot, os=os_, N=m.N, n_cls=m.n_cls)
        print(f'[b] {tag}: N={m.N} n_cls={m.n_cls} pc LL/pair={per.mean():.5f} (batched total {tot:.4f} vs per-pair sum {per.sum():.4f}) '
              f'os LL/pair={os_.mean():.5f}')
    worst = {}
    for tag in ('sym_dom', 'sym_class'):
        worst[f'{tag}_pc_vs_d1f1'] = float(np.abs(res[tag]['pc'] - res['d1f1']['pc']).max())
        worst[f'{tag}_os_vs_d1f1'] = float(np.abs(res[tag]['os'] - res['d1f1']['os']).max())
    for tag in res:
        worst[f'{tag}_batched_vs_perpair_sum'] = float(abs(res[tag]['pc_total'] - res[tag]['pc'].sum()))
    worst['d1f1_os_minus_pc_min'] = float((res['d1f1']['os'] - res['d1f1']['pc']).min())
    print(f'[b] max abs discrepancies: {worst}')
    REPORT.append(('b', worst))
    scale = max(1.0, np.abs(res['d1f1']['pc']).max())
    for k, v in worst.items():
        if k.endswith('os_vs_d1f1'):
            assert v <= 1e-9 * scale, worst            # float64 throughout
        elif k.endswith('pc_vs_d1f1'):
            assert v <= 1e-5 * scale, worst            # pc scorer's float32 emission buffer (see test_path_sum_identity)
        elif k.endswith('perpair_sum'):
            assert v <= 1e-6 * scale * len(pairs), worst
        else:
            assert v >= -1e-5 * scale, worst


# ---------------------------------------------------------------------------
# (d) closed-form ordering-summed TKF92 (body-tkf92.tex, sec:tkf92-gapprob)
# ---------------------------------------------------------------------------

def gapprob_closed_form(tau, X, Y, i, j, use_hyp2f1=True):
    """Sum of path probabilities X -> (any ordering of i D's and j I's) -> Y for
    the 5-state pair HMM with transition matrix tau, per body-tkf92.tex
    (sec:tkf92-gapprob).  use_hyp2f1=True evaluates the 2F1 form with mpmath;
    False evaluates the explicit zig-zag (binomial) sums."""
    a, b, c = tau[X, Y], tau[X, I], tau[X, D]
    f, g, h = tau[I, Y], tau[I, I], tau[I, D]
    p, q, r = tau[D, Y], tau[D, I], tau[D, D]
    if i == 0 and j == 0:
        return a
    if j == 0:
        return c * r ** (i - 1) * p
    if i == 0:
        return b * g ** (j - 1) * f
    z = (h * q) / (g * r)
    if use_hyp2f1:
        import mpmath as mp
        mp.mp.dps = 30
        F = lambda aa, bb, cc: float(mp.hyp2f1(aa, bb, cc, z))
        bracket = (z * (j - 1) * b * r * f * F(1 - i, 2 - j, 2)
                   + z * (i - 1) * c * g * p * F(2 - i, 1 - j, 2)
                   + (b * h * p + c * q * f) * F(1 - i, 1 - j, 1))
    else:
        from scipy.special import comb
        bracket = 0.0
        for k in range(1, min(i, j) + 1):
            bracket += z ** k * (comb(i - 1, k - 1, exact=True) * comb(j - 1, k, exact=True) * b * r * f
                                 + comb(i - 1, k, exact=True) * comb(j - 1, k - 1, exact=True) * c * g * p)
        for k in range(0, min(i, j) + 1):
            bracket += z ** k * comb(i - 1, k, exact=True) * comb(j - 1, k, exact=True) * (b * h * p + c * q * f)
    return g ** (j - 1) * r ** (i - 1) * bracket


def tkf92_ordersummed_pinned_loglik(tau, logP, logpi, x, y, matches, use_hyp2f1=True):
    """log P(x, y, match set exactly `matches`) summed over all I/D orderings
    inside each gap block: product of gap-block sums times the (order-free)
    emissions."""
    ll = float(np.sum(logpi[x]) + np.sum(logpi[y]))       # every residue is emitted once with pi ...
    for (mi, mj) in matches:
        ll += logP[x[mi], y[mj]] - logpi[y[mj]]           # ... a match replaces pi[y_j] by P[x_i, y_j]
    anchors = [(0, 0, S)] + [(mi + 1, mj + 1, M) for (mi, mj) in matches] + [(len(x) + 1, len(y) + 1, E)]
    for (ai, aj, Xs), (bi, bj, Ys) in zip(anchors[:-1], anchors[1:]):
        n_del, n_ins = bi - ai - 1, bj - aj - 1
        ll += np.log(gapprob_closed_form(tau, Xs, Ys, n_del, n_ins, use_hyp2f1))
    return ll


def tkf92_ordersummed_subset_loglik(tau, logP, logpi, x, y, matches, use_hyp2f1=True):
    """The os scorer's quantity: match set a SUBSET of `matches` (a path may skip
    an observed match with an insert + delete)."""
    vals = []
    for k in range(len(matches) + 1):
        for sub in itertools.combinations(matches, k):
            vals.append(tkf92_ordersummed_pinned_loglik(tau, logP, logpi, x, y, list(sub), use_hyp2f1))
    return float(logsumexp(vals))


def _random_alignment(rng, Lx, Ly):
    """A random monotone path with #M+#D = Lx, #M+#I = Ly, and its match set."""
    i = j = 0; states = []
    while i < Lx or j < Ly:
        opts = []
        if i < Lx and j < Ly: opts += [M, M]
        if j < Ly: opts.append(I)
        if i < Lx: opts.append(D)
        s = opts[rng.randint(len(opts))]; states.append(s)
        if s == M: i += 1; j += 1
        elif s == I: j += 1
        else: i += 1
    return states


@pytest.mark.medium
def test_d_tkf92_closed_form_order_sum_matches_2d_forward():
    # The third comparison below (hyp2f1 vs binomial sum) evaluates the 2F1
    # form with mpmath, which is an optional dependency.
    pytest.importorskip('mpmath')
    rng = np.random.RandomState(2026)
    m = _F1Model('tkf92')
    Q, pi = rate_matrix_lg(); Q = np.asarray(Q); pi = np.asarray(pi)
    worst = dict(pinned=0.0, subset_os_scorer=0.0, hyp2f1_vs_binomial_sum=0.0)
    n_cases = 0
    for case in range(20):
        Lx, Ly = int(rng.randint(1, 7)), int(rng.randint(1, 7))
        x = rng.randint(0, AA, size=Lx).astype(np.int32); y = rng.randint(0, AA, size=Ly).astype(np.int32)
        t = float(rng.uniform(0.1, 2.5))
        states = _random_alignment(rng, Lx, Ly)
        matches = [(int(a), int(b)) for a, b in zip(*path_cells(states)[:2])]
        tau = np.asarray(tkf92_trans(TKF92_P['ins_rate'], TKF92_P['del_rate'], t, TKF92_P['ext']))
        m.setup(t)
        logP = np.log(np.asarray(m.sub)); logpi = np.log(pi)          # the scorer's own P(t)
        cf_pin = tkf92_ordersummed_pinned_loglik(tau, logP, logpi, x, y, matches)
        cf_pin_b = tkf92_ordersummed_pinned_loglik(tau, logP, logpi, x, y, matches, use_hyp2f1=False)
        cf_sub = tkf92_ordersummed_subset_loglik(tau, logP, logpi, x, y, matches)
        emit = m.emit(jnp.asarray(psi.pad_seq(x)), jnp.asarray(psi.pad_seq(y)))
        mi = jnp.asarray([a for a, _ in matches] or [-1], jnp.int32); mj = jnp.asarray([b for _, b in matches] or [-1], jnp.int32)
        os_pin = forward_os(m.log_trans, m.st_j, mask_emissions_match_pinned(emit, m.st_j, mi, mj), Lx, Ly)
        if matches:
            e_sub = mask_emissions_match_aligned(emit, m.st_j, mi, mj)
        else:
            e_sub = emit + jnp.where((m.st_j == M)[None, None, :], NEG_INF, 0.0)
        os_sub = forward_os(m.log_trans, m.st_j, e_sub, Lx, Ly)
        e1, e2, e3 = _rel(cf_pin, os_pin), _rel(cf_sub, os_sub), _rel(cf_pin, cf_pin_b)
        worst['pinned'] = max(worst['pinned'], e1); worst['subset_os_scorer'] = max(worst['subset_os_scorer'], e2)
        worst['hyp2f1_vs_binomial_sum'] = max(worst['hyp2f1_vs_binomial_sum'], e3)
        n_cases += 1
        print(f'[d] case {case}: Lx={Lx} Ly={Ly} t={t:.3f} n_match={len(matches)} closed-form pinned={cf_pin:.10f} 2D pinned={os_pin:.10f} '
              f'| subset closed={cf_sub:.10f} os-scorer={os_sub:.10f}')
        assert e1 <= 1e-8 and e2 <= 1e-8 and e3 <= 1e-10, (case, cf_pin, os_pin, cf_sub, os_sub, cf_pin_b)
    print(f'[d] {n_cases} cases; worst relative discrepancies: {worst}')
    REPORT.append(('d', worst))


# ---------------------------------------------------------------------------
# (e) forced-ordering MixFrag-S F=2 (disjoint residue sets)
# ---------------------------------------------------------------------------

A_IDX, R_IDX = 0, 14          # 'ACDEFGHIKLMNPQRSTVWY'


def _disjoint_mixfrag_s(eps=1e-12):
    """Fragtype 0 emits (essentially) only A, fragtype 1 only R: pi_f puts
    1 - eps on its residue, Q_f = S_LG * pi_f keeps it there (leaving rates
    ~ eps).  MixFrag parameters from the F=2 checkpoint if present."""
    S_lg, pi_lg = mfs.lg_prior_S_pi()
    S_lg = np.asarray(S_lg, float)
    pis = np.full((2, AA), eps / (AA - 1)); pis[0, A_IDX] = 1 - eps; pis[1, R_IDX] = 1 - eps
    Qs = np.zeros((2, AA, AA))
    for f in range(2):
        Qf = S_lg * pis[f][None, :]; np.fill_diagonal(Qf, 0.0); Qf[np.diag_indices(AA)] = -Qf.sum(1); Qs[f] = Qf
    ck = psi.CKPT_MIXFRAG_S
    if os.path.exists(ck):
        z = np.load(ck, allow_pickle=True)
        lam, mu = float(z['ins_rate']), float(z['del_rate'])
        exts, w = np.asarray(z['exts'], float), np.asarray(z['weights'], float)
    else:
        lam, mu, exts, w = 0.0521, 0.0535, np.array([0.481, 0.902]), np.array([0.777, 0.223])
    return psi.MixFragSModel('mixfrag_s_disjoint', lam, mu, exts, w, Qs, pis, shared=False)


def _blocks(spec):
    return np.array([A_IDX if ch == 'A' else R_IDX for ch in spec], np.int32)


E_CASES = [
    # (x, y, block-respecting path): A-block with A-block, R-block with R-block
    ('AAARRR', 'AARRRR', [M, M, D, M, M, M, I]),          # the gap columns sit in separate blocks: no ordering freedom
    ('AAARRR', 'AARRRR', [M, M, D, I, M, M, M]),          # one mixed gap block D(A) I(R): the I-D ordering is the competitor
    ('AARRRAA', 'AAARRAA', [M, M, I, M, M, D, M, M]),     # two single-column gaps in different blocks
    ('AARRAAA', 'AAARRRA', [M, M, I, M, M, I, D, M, D]),  # A-insert, then a mixed R-insert / A-delete block
]


@pytest.mark.medium
def test_e_forced_ordering_mixfrag_s_disjoint_fragtypes():
    m = _disjoint_mixfrag_s()
    t = 1.0
    m.setup(t)
    worst = dict(path_sum_identity=0.0)
    for spec_x, spec_y, path in E_CASES:
        x, y = _blocks(spec_x), _blocks(spec_y)
        paths = psi.column_paths(len(x), len(y))
        pc_all = m.pc(x, y, paths)
        k_obs = paths.index(tuple(path))
        _, _, mset, _ = psi.path_pieces(x, y, path)
        emit = m.os_emit(x, y)
        os_ = psi.os_kernel(m.log_trans, m.st_j, emit, len(x), len(y), 'subset', sorted(mset))
        sub_idx = [b for b, p in enumerate(paths) if psi.path_pieces(x, y, p)[2] <= mset]
        lse = float(logsumexp(pc_all[sub_idx]))
        err = psi._rel_err(lse, os_); worst['path_sum_identity'] = max(worst['path_sum_identity'], err)
        post = np.exp(pc_all[sub_idx] - os_)
        order = np.argsort(-post)
        mass_obs = float(np.exp(pc_all[k_obs] - os_))
        same_mset = [b for b in sub_idx if psi.path_pieces(x, y, paths[b])[2] == mset and b != k_obs]
        mass_same_mset = float(np.exp(pc_all[same_mset] - os_).sum()) if same_mset else 0.0
        names = {M: 'M', I: 'I', D: 'D'}
        top = [(''.join(names[s] for s in paths[sub_idx[o]]), float(post[o])) for o in order[:4]]
        print(f'[e] x={spec_x} y={spec_y} path={"".join(names[s] for s in path)}: pc={pc_all[k_obs]:.6f} os={os_:.6f} '
              f'posterior(path)={mass_obs:.6f} other paths={1 - mass_obs:.6f} (same match set, other I/D order: {mass_same_mset:.6f}; '
              f'match-skipping: {1 - mass_obs - mass_same_mset:.6f}); n_paths={len(paths)} n_subset={len(sub_idx)} '
              f'logsumexp(pc)={lse:.10f} vs os={os_:.10f}; top: {top}')
        assert err <= 1e-8, (spec_x, spec_y, lse, os_)
        assert pc_all[k_obs] <= os_ + 1e-9
    print(f'[e] worst path-sum identity rel err: {worst}')
    REPORT.append(('e', worst))


def teardown_module(module):
    if REPORT:
        print('\n=== model reductions: max discrepancies ===')
        for tag, w in REPORT:
            print(f'  ({tag}) {w}')

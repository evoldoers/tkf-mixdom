"""Brute-force identity between the path-conditioned (pc) and order-summed (os)
scorers on tiny sequence pairs.

Identity under test, per sequence pair (x, y) and branch length t:

    logsumexp_{paths pi in A}  pc(pi)  ==  os(A)

where pc(pi) is the path-conditioned log-likelihood of one alignment path pi
computed with the SAME 1D machinery the pc scorer uses, and os(A) is the
2D-forward log-likelihood the os scorer computes with its emission mask.  The
os scorer (experiments/ordsum_val/score_matchaligned_val.py) applies
``mask_emissions_match_aligned``: M states may fire only at the observed
alignment's match cells, I/D states are unconstrained, so the set A it sums
over is every path whose match set is a SUBSET of the observed one (a path
may skip an observed match with an insert + delete).  We check three sets:

    subset : match set of pi  (subset of)  observed match set   -> the os scorer
    pinned : match set of pi  ==           observed match set   -> ``mask_emissions_match_pinned``
                                                                   (MixFrag-S 'match_aligned' training mode)
    full   : every path                                         -> unmasked 2D forward
                                                                   (the trainers' 'unaligned' E-steps)

Every path is enumerated as a column-type sequence (every interleaving of
M / I / D columns), and the reference value of each path is an EXPLICIT
enumeration of every state sequence of the HMM spelling those column types
(e.g. both MixDom domains at every column), with the exact (floored) transition
matrix each scorer uses, so the HMM's own transition structure decides what a
path is worth -- no hand-made grammar.  Reference emissions are computed in
numpy from scipy.linalg.expm, independently of the scorers' emission builders.

Models: TKF92, MixFrag F=2 (random parameters), MixFrag-S F=2
(pfam/svibw_mixfrags_F2_nobali_1620.npz), MixDom d2f1 (the released
pfam/svibw_d2f1_nobali_1620.npz and pfam/svibw_d2f1_nobali_1620_seed1.npz).

Branch-length convention (identical in both scorers, reproduced here): t = float(record['t']);
substitution matrices P_c(t) are built at the float64 t, chi at float32(t) through
train_pfam._build_log_chi_stack and floored at 1e-30 (so is every transition matrix: the os scorer's
LOG_FLOOR).  The reference enumeration uses exactly those (floored) matrices, so the HMM's own
transition structure decides what each column path is worth.  NOTE (test_mixdom_log_chi_*): the
float32-t chi path is NOT float64-clean -- main_ins/main_del are weakly typed Python floats, so
part of build_nested_trans runs in float32; both scorers and the svi-BW E-step share that defect.

Run on CPU (tiny sequences; keeps the GPUs free):

    cd ~/tkf-mixdom/python && JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=2 \
        .venv/bin/python -m pytest tests/test_path_sum_identity.py -s -v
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
from scipy.linalg import expm
from scipy.special import logsumexp

PY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PY not in sys.path:
    sys.path.insert(0, PY)
_argv = sys.argv
sys.argv = ['x']
from tkfmixdom.scripts import train_pfam  # noqa: E402  (parses argv at import in some code paths)
sys.argv = _argv

from tkfmixdom.jax.core.params import S, M, I, D, E  # noqa: E402
from tkfmixdom.jax.core.protein import rate_matrix_lg  # noqa: E402
from tkfmixdom.jax.core.ctmc import transition_matrix  # noqa: E402
from tkfmixdom.jax.dp.hmm import (  # noqa: E402
    NEG_INF, forward_backward_2d, mask_emissions_match_aligned,
    mask_emissions_match_pinned, pair_hmm_emissions,
    pair_hmm_emissions_per_class, pair_hmm_emissions_per_fragtype)
from tkfmixdom.jax.models.left_regular import (  # noqa: E402
    make_mixfrag_pair_hmm, make_tkf92_pair_hmm)
from tkfmixdom.jax.models.mixdom import state_types as mixdom_state_types  # noqa: E402
from tkfmixdom.jax.simulate.msa import (  # noqa: E402
    alignment_to_states, pairwise_log_likelihood)
from tkfmixdom.jax.train import mixfrag_svi_bw as mfs  # noqa: E402
from tkfmixdom.jax.train.tkf92_svi_bw import estep_batch_tkf92_forward_only  # noqa: E402
from tkfmixdom.jax.util.padding import pad_to_bin  # noqa: E402

AA = 20
LOG_FLOOR = float(np.log(1e-30))          # the os scorer's transition floor
RTOL_64 = 1e-8                              # target: 1e-8 relative in log space
ATOL_PC32 = 2e-5                            # the pc scorer's float32 emission buffer (see test docs)

CKPT_RELEASED = os.path.join(PY, 'pfam', 'svibw_d2f1_nobali_1620.npz')
CKPT_SEED1 = os.path.join(PY, 'pfam', 'svibw_d2f1_nobali_1620_seed1.npz')
CKPT_MIXFRAG_S = os.path.join(PY, 'pfam', 'svibw_mixfrags_F2_nobali_1620.npz')
PERPAIR_JSON = os.environ.get(
    'PATH_SUM_PERPAIR_JSON',
    '/tmp/claude-1003/-home-yam-tkf-dp/a4dedf50-d66c-4e96-8e8f-21a198c62871/scratchpad/basin/perpair.json')

# (Lx, Ly) cases: all lengths 1-3 plus a couple of length-4 cases; t per the task.
LENGTH_CASES = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2), (3, 3), (4, 3), (4, 4)]
TIMES = [0.3, 1.0, 2.5]

# Collected worst discrepancies, printed at the end of the session (pytest -s).
REPORT = []


def _rel_err(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


def _record(model, what, err, extra=''):
    REPORT.append((model, what, float(err), extra))


# ---------------------------------------------------------------------------
# Enumeration helpers
# ---------------------------------------------------------------------------

def column_paths(Lx, Ly):
    """Every column-type sequence (M=1, I=2, D=3) with #M+#D = Lx and #M+#I = Ly,
    i.e. every monotone path from (0,0) to (Lx,Ly) in the alignment grid."""
    out = []

    def rec(i, j, prefix):
        if i == Lx and j == Ly:
            out.append(tuple(prefix))
            return
        if i < Lx and j < Ly:
            rec(i + 1, j + 1, prefix + [M])
        if j < Ly:
            rec(i, j + 1, prefix + [I])
        if i < Lx:
            rec(i + 1, j, prefix + [D])

    rec(0, 0, [])
    return out


def path_pieces(x, y, path):
    """(anc_chars, desc_chars, match set {(i,j)} 0-indexed, grid cells visited 1-indexed)."""
    anc, desc, matches, cells = [], [], [], []
    i = j = 0
    for s in path:
        if s == M:
            anc.append(int(x[i])); desc.append(int(y[j])); matches.append((i, j)); i += 1; j += 1
        elif s == I:
            desc.append(int(y[j])); j += 1
        else:
            anc.append(int(x[i])); i += 1
        cells.append((i, j))
    assert i == len(x) and j == len(y)
    return anc, desc, frozenset(matches), cells


def brute_force_path_logprob(log_trans, state_types, emit_table, path):
    """Explicit enumeration of every state sequence whose state types spell
    `path`: logsumexp over all of  chi[S,s_1] + sum_k emit[cell_k, s_k]
    + sum_k chi[s_k, s_{k+1}] + chi[s_L, E].  `log_trans` is the exact
    (floored) matrix the scorer uses, so forbidden transitions carry their
    floor weight exactly as in the DP; `emit_table[i, j, s]` is the numpy
    reference emission of state s at 1-indexed grid cell (i, j)."""
    st = np.asarray(state_types)
    s_idx = int(np.where(st == S)[0][0])
    e_idx = int(np.where(st == E)[0][0])
    cands = {M: np.where(st == M)[0], I: np.where(st == I)[0], D: np.where(st == D)[0]}
    i = j = 0
    cells = []
    for s in path:
        if s == M:
            i += 1; j += 1
        elif s == I:
            j += 1
        else:
            i += 1
        cells.append((i, j))
    C = [cands[s] for s in path]
    total = log_trans[s_idx, C[0]] + emit_table[cells[0][0], cells[0][1], C[0]]
    for k in range(1, len(path)):
        step = log_trans[np.ix_(C[k - 1], C[k])] + emit_table[cells[k][0], cells[k][1], C[k]][None, :]
        total = total[..., None] + step.reshape((1,) * (k - 1) + step.shape)
    total = total + log_trans[C[-1], e_idx]
    return float(logsumexp(total.ravel()))


def reference_sums(path_lls, paths, x, y):
    """For every path as the 'observed alignment': the subset / pinned sums of
    the per-path values; plus the full sum.  Returns (full, subset[dict], pinned[dict])."""
    msets = [path_pieces(x, y, p)[2] for p in paths]
    full = float(logsumexp(path_lls))
    subset, pinned = {}, {}
    for a, obs in enumerate(paths):
        sub = [path_lls[b] for b in range(len(paths)) if msets[b] <= msets[a]]
        pin = [path_lls[b] for b in range(len(paths)) if msets[b] == msets[a]]
        subset[obs] = float(logsumexp(sub))
        pinned[obs] = float(logsumexp(pin))
    return full, subset, pinned


def random_pair(Lx, Ly, seed):
    rng = np.random.RandomState(1000 * Lx + 10 * Ly + seed)
    return (rng.randint(0, AA, size=Lx).astype(np.int32),
            rng.randint(0, AA, size=Ly).astype(np.int32))


def emit_table_numpy(state_types, x, y, state_log_pi, state_log_sub):
    """Reference (Lx+1, Ly+1, ns) emission table from per-state log pi (ns, A)
    and per-state log substitution matrices (ns, A, A); M: log pi[x_i] +
    log P[x_i, y_j]; I: log pi[y_j]; D: log pi[x_i]; S/E: 0.  Row/col 0 of the
    grid is a boundary (never emitted into)."""
    st = np.asarray(state_types)
    ns = len(st)
    Lx, Ly = len(x), len(y)
    T = np.full((Lx + 1, Ly + 1, ns), np.nan)
    for s in range(ns):
        if st[s] == M:
            T[1:, 1:, s] = state_log_pi[s][x][:, None] + state_log_sub[s][np.ix_(x, y)]
        elif st[s] == I:
            T[:, 1:, s] = state_log_pi[s][y][None, :]
        elif st[s] == D:
            T[1:, :, s] = state_log_pi[s][x][:, None]
        else:
            T[:, :, s] = 0.0
    return T


def pad_seq(v):
    out = np.zeros(pad_to_bin(len(v)), dtype=np.int32)
    out[:len(v)] = v
    return out


def os_kernel(log_trans, st_j, emit, Lx, Ly, mask, matches):
    """The os scorer's forward composition: emission table -> mask -> 2D forward
    (forward_only) on bin-padded sequences with real lengths."""
    if mask == 'subset':
        if matches:
            mi = jnp.asarray([m[0] for m in matches], dtype=jnp.int32)
            mj = jnp.asarray([m[1] for m in matches], dtype=jnp.int32)
            emit = mask_emissions_match_aligned(emit, st_j, mi, mj)
        else:
            # No match in the observed alignment: M may fire nowhere (the
            # scorer's zero-filled padding would wrongly enable cell (1,1);
            # the val set has no zero-match pair, min 8 matches).
            emit = emit + jnp.where((st_j == M)[None, None, :], NEG_INF, 0.0)
    elif mask == 'pinned':
        mi = jnp.asarray([m[0] for m in matches] or [-1], dtype=jnp.int32)
        mj = jnp.asarray([m[1] for m in matches] or [-1], dtype=jnp.int32)
        emit = mask_emissions_match_pinned(emit, st_j, mi, mj)
    Lxp, Lyp = emit.shape[0] - 1, emit.shape[1] - 1
    return float(forward_backward_2d(
        log_trans, st_j, jnp.zeros(Lxp, jnp.int32), jnp.zeros(Lyp, jnp.int32), None, None,
        log_emit_table=emit, real_Lx=jnp.int32(Lx), real_Ly=jnp.int32(Ly), forward_only=True))


def padded_emit(builder, x, y):
    """Build the scorer's emission table on bin-padded sequences, as its vmapped
    kernel does, then mask outside the real region (forward_backward_2d does the
    masking itself from real_Lx/real_Ly; the padded residues are zeros)."""
    return builder(jnp.asarray(pad_seq(x)), jnp.asarray(pad_seq(y)))


# ---------------------------------------------------------------------------
# Model adapters: (log_trans, state_types, reference-emission inputs, pc function, os emission builder)
# ---------------------------------------------------------------------------

class TKF92Model:
    name = 'tkf92'
    P = dict(ins_rate=0.04428, del_rate=0.04521, ext=0.677)   # the os scorer's defaults

    def __init__(self):
        Q, pi = rate_matrix_lg()
        self.Q = np.asarray(Q); self.pi = np.asarray(pi)

    def setup(self, t):
        lt, st, sub, pi = make_tkf92_pair_hmm(self.P['ins_rate'], self.P['del_rate'], t, self.P['ext'],
                                              jnp.asarray(self.Q), jnp.asarray(self.pi))
        self.log_trans = jnp.maximum(lt, LOG_FLOOR)       # as the os scorer
        self.st = np.asarray(st); self.st_j = jnp.asarray(st); self.sub = sub; self.t = t
        ns = len(self.st)
        P = expm(self.Q * t)
        self.ref_log_pi = np.tile(np.log(self.pi)[None], (ns, 1))
        self.ref_log_sub = np.tile(np.log(P)[None], (ns, 1, 1))

    def pc(self, x, y, paths):
        out = []
        for p in paths:
            anc, desc, _, _ = path_pieces(x, y, p)
            out.append(pairwise_log_likelihood(self.log_trans, self.st_j, list(p), anc, desc, self.sub, jnp.asarray(self.pi)))
        return np.array(out)

    def os_emit(self, x, y):
        return padded_emit(lambda xp, yp: pair_hmm_emissions(self.st_j, xp, yp, self.sub, jnp.asarray(self.pi)), x, y)

    def trainer_full(self, x, y):
        lp = estep_batch_tkf92_forward_only(pad_seq(x)[None], pad_seq(y)[None], np.array([self.t]),
                                            np.array([len(x)]), np.array([len(y)]),
                                            self.P['ins_rate'], self.P['del_rate'], self.P['ext'], self.Q, self.pi)
        return float(lp[0])


class MixFragSModel:
    """MixFrag-S F fragtypes with per-fragtype (Q_f, pi_f); with identical
    matrices this is plain MixFrag (same transitions; emissions coincide)."""

    def __init__(self, name, lam, mu, exts, weights, Qs, pis, shared):
        self.name = name
        self.lam, self.mu = float(lam), float(mu)
        self.exts = np.asarray(exts, float); self.weights = np.asarray(weights, float)
        self.Qs = np.asarray(Qs, float); self.pis = np.asarray(pis, float)
        self.F = len(self.exts); self.shared = shared

    def setup(self, t):
        self.t = t
        lt, st, _, _ = make_mixfrag_pair_hmm(self.lam, self.mu, t, jnp.asarray(self.exts), jnp.asarray(self.weights),
                                             jnp.asarray(self.Qs[0]), jnp.asarray(self.pis[0]))
        self.log_trans = jnp.maximum(lt, LOG_FLOOR)
        self.st = np.asarray(st); self.st_j = jnp.asarray(st)
        ns = len(self.st)
        frag = np.array([0] + list(range(self.F)) * 3 + [0])
        Ps = np.stack([expm(self.Qs[f] * t) for f in range(self.F)])
        self.ref_log_pi = np.log(self.pis)[frag]
        self.ref_log_sub = np.log(Ps)[frag]
        self.fsub = jax.vmap(lambda Qf: transition_matrix(Qf, t))(jnp.asarray(self.Qs))
        assert ns == 3 * self.F + 2

    def pc(self, x, y, paths):
        """The 1D path E-step of mixfrag_svi_bw (forward-only), batched over paths."""
        L_pad = pad_to_bin(max(len(p) for p in paths))
        n = len(paths)
        st = np.zeros((n, L_pad), np.int32); an = np.zeros((n, L_pad), np.int32); de = np.zeros((n, L_pad), np.int32)
        Ls = np.zeros(n, np.int32)
        for k, p in enumerate(paths):
            anc, desc, _, _ = path_pieces(x, y, p)
            s, a, d, _ = mfs.path_pair_from_decoded(x, y, list(p), anc, desc, self.t)
            st[k, :len(p)] = s; an[k, :len(p)] = a; de[k, :len(p)] = d; Ls[k] = len(p)
        lp = mfs.estep_batch_mixfrag_s_path_forward_only(
            st, an, de, Ls, np.full(n, self.t), self.lam, self.mu, self.exts, self.weights, self.Qs, self.pis)
        return np.asarray(lp)

    def os_emit(self, x, y):
        if self.shared:   # MODEL=mixfrag in the os scorer: shared-matrix emissions
            return padded_emit(lambda xp, yp: pair_hmm_emissions(self.st_j, xp, yp, self.fsub[0], jnp.asarray(self.pis[0])), x, y)
        return padded_emit(lambda xp, yp: pair_hmm_emissions_per_fragtype(self.st_j, xp, yp, self.fsub, jnp.asarray(self.pis)), x, y)

    def trainer_full(self, x, y):
        if self.shared:
            lp = mfs.estep_batch_mixfrag_forward_only(pad_seq(x)[None], pad_seq(y)[None], np.array([self.t]),
                                                      np.array([len(x)]), np.array([len(y)]),
                                                      self.lam, self.mu, self.exts, self.weights, self.Qs[0], self.pis[0])
        else:
            lp = mfs.estep_batch_mixfrag_s_forward_only(pad_seq(x)[None], pad_seq(y)[None], np.array([self.t]),
                                                        np.array([len(x)]), np.array([len(y)]),
                                                        self.lam, self.mu, self.exts, self.weights, self.Qs, self.pis)
        return float(lp[0])

    def trainer_pinned(self, x, y, matches):
        """The 'match_aligned' MixFrag-S training E-step (pinned mask)."""
        mi = np.array([m[0] for m in matches] or [-1], np.int32)[None]
        mj = np.array([m[1] for m in matches] or [-1], np.int32)[None]
        lp = mfs.estep_batch_mixfrag_s_match_aligned_forward_only(
            pad_seq(x)[None], pad_seq(y)[None], np.array([self.t]), np.array([len(x)]), np.array([len(y)]),
            mi, mj, self.lam, self.mu, self.exts, self.weights, self.Qs, self.pis)
        return float(lp[0])


class MixDomModel:
    """MixDom d2f1 checkpoint, scored exactly as the two production scorers do."""

    def __init__(self, name, ckpt):
        self.name = name
        (self.params, *_rest) = train_pfam._load_checkpoint(ckpt)
        cfg = json.loads(str(np.load(ckpt, allow_pickle=True)['_config']))
        self.n_dom, self.n_frag = int(cfg['n_dom']), int(cfg['n_frag'])
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        self.st_raw = mixdom_state_types(self.n_dom, self.n_frag)
        self.st = np.asarray(self.st_raw); self.st_j = jnp.asarray(self.st)
        self.N = len(self.st)
        assert int(self.params.get('n_classes', 1)) > 1, 'd2f1 checkpoints carry 2 site classes'
        self.cd = train_pfam._get_classdist_params(self.params)
        self.fb_mode = train_pfam._resolve_fb_scan_mode(type('ns', (), {'fb_scan_mode': 'auto'})(), self.N)
        self.n_cls = int(np.asarray(self.cd['classdist']).shape[2])
        S_cls = np.asarray(self.cd['class_S_exch']); self.class_pis = np.asarray(self.cd['class_pis'])
        self.classdist = np.asarray(self.cd['classdist'])
        self.class_Qs = np.zeros((self.n_cls, AA, AA))
        for c in range(self.n_cls):          # as score_matchaligned_val.py builds them
            Qc = S_cls[c] * self.class_pis[c, None, :]
            np.fill_diagonal(Qc, 0.0); Qc[np.diag_indices(AA)] = -Qc.sum(axis=1)
            self.class_Qs[c] = Qc
        body = np.arange(self.N - 2)
        self.dom_idx = np.concatenate([[0, 0], body // (5 * self.n_frag)])
        self.frag_idx = np.concatenate([[0, 0], (body % (5 * self.n_frag)) % self.n_frag])

    def setup(self, t):
        self.t = t
        # Both scorers build chi at float32(t) and floor it at 1e-30.
        lc = np.asarray(train_pfam._build_log_chi_stack(self.params, jnp.asarray(np.array([t], np.float32))))[0]
        self.log_trans = jnp.asarray(np.maximum(lc, LOG_FLOOR))
        # Reference emissions: per-state log-mixture over the site classes, expm-based.
        Pc = np.stack([expm(self.class_Qs[c] * t) for c in range(self.n_cls)])      # (C, A, A)
        joint = self.class_pis[:, :, None] * Pc                                     # (C, A, A): pi_c(a) P_c(a,b)
        self.ref_log_pi = np.zeros((self.N, AA)); self.ref_log_sub = np.zeros((self.N, AA, AA))
        for s in range(self.N):
            w = self.classdist[self.dom_idx[s], self.frag_idx[s]]                   # (C,)
            pi_s = w @ self.class_pis                                               # sum_c w_c pi_c(a)
            joint_s = np.einsum('c,cab->ab', w, joint)                             # sum_c w_c pi_c(a) P_c(a,b)
            self.ref_log_pi[s] = np.log(pi_s)
            self.ref_log_sub[s] = np.log(joint_s) - np.log(pi_s)[:, None]
        self.csub = jax.vmap(lambda Qc: transition_matrix(Qc, t))(jnp.asarray(self.class_Qs))

    def _decoded(self, x, y, p):
        anc, desc, _, _ = path_pieces(x, y, p)
        return (np.asarray(x, np.int32), np.asarray(y, np.int32), list(p), anc, desc, float(self.t))

    def pc(self, x, y, paths):
        """score_pathcond_val.py's machinery: train_pfam._process_pairs_batched, one path per call."""
        out = []
        for p in paths:
            d = train_pfam._process_pairs_batched(
                [self._decoded(x, y, p)], self.params, self.st_raw, self.Q_lg, self.pi_lg, self.N,
                alignment_to_states, dom_Qs=self.params.get('dom_Qs'), dom_pis=self.params.get('dom_pis'),
                classdist_params=self.cd, n_dom=self.n_dom, n_frag=self.n_frag, fb_scan_mode=self.fb_mode)
            assert int(d['n_pairs']) == 1
            out.append(float(d['total_ll']))
        return np.array(out)

    def pc64(self, x, y, paths):
        """Same emission kernel + same 1D FB as _process_pairs_batched, but without
        its float32 emission buffer (diagnostic: isolates that cast)."""
        n = len(paths)
        L_pad = pad_to_bin(max(len(p) for p in paths))
        t_arr = np.full(n, self.t, np.float64)
        class_sub, _ = train_pfam._build_per_pair_sub_matrices(
            t_arr, {'dom_Qs': self.class_Qs, 'dom_pis': self.class_pis}, self.Q_lg, self.pi_lg, self.n_cls)
        dom_sub, dom_pis = train_pfam._build_per_pair_sub_matrices(
            t_arr, {'dom_Qs': self.params.get('dom_Qs'), 'dom_pis': self.params.get('dom_pis')},
            self.Q_lg, self.pi_lg, self.n_dom if self.params.get('dom_Qs') is not None else 1)
        if dom_sub.shape[1] != self.n_dom:
            dom_sub = np.broadcast_to(dom_sub[:, :1], (n, self.n_dom, AA, AA)).copy()
            dom_pis = np.broadcast_to(dom_pis[:1], (self.n_dom, AA)).copy()
        st = np.zeros((n, L_pad), np.int32); an = np.zeros((n, L_pad), np.int32); de = np.zeros((n, L_pad), np.int32)
        Ls = np.zeros(n, np.int64)
        for k, p in enumerate(paths):
            _, _, states, anc, desc, _ = self._decoded(x, y, p)
            s = np.asarray(states, np.int32); L = len(s)
            m_or_d = (s == M) | (s == D); m_or_i = (s == M) | (s == I)
            a = np.zeros(L, np.int32); d_ = np.zeros(L, np.int32); a[m_or_d] = anc; d_[m_or_i] = desc
            st[k, :L] = s; an[k, :L] = a; de[k, :L] = d_; Ls[k] = L
        kern = train_pfam._get_batched_emit_class_jit(self.n_dom, self.n_frag)
        emit = np.array(kern(self.st_j, jnp.asarray(st), jnp.asarray(an), jnp.asarray(de), jnp.asarray(dom_sub),
                               jnp.asarray(dom_pis), jnp.asarray(self.classdist), jnp.asarray(class_sub),
                               jnp.asarray(self.class_pis)))
        for k in range(n):
            emit[k, Ls[k]:] = NEG_INF
        # chi built once at B=1 and tiled: the production stack's float32-t path makes log chi
        # depend on the vmap batch size (test_mixdom_log_chi_float32_t_precision), and this
        # diagnostic isolates the emission buffer, so it must share the reference's (B=1) chi.
        log_chi = jnp.tile(train_pfam._build_log_chi_stack(self.params, jnp.asarray(np.array([self.t], np.float32))), (n, 1, 1))
        fb = train_pfam._get_batched_fb_per_chi_jit(scan_mode=self.fb_mode)
        lp, _, _ = fb(log_chi, jnp.asarray(emit), jnp.asarray(Ls))
        return np.asarray(lp)

    def os_emit(self, x, y):
        return padded_emit(lambda xp, yp: pair_hmm_emissions_per_class(
            self.st_j, xp, yp, self.csub, jnp.asarray(self.class_pis), jnp.asarray(self.classdist),
            self.n_dom, self.n_frag), x, y)


# ---------------------------------------------------------------------------
# The identity check for one model
# ---------------------------------------------------------------------------

def run_identity(model, length_cases=LENGTH_CASES, times=TIMES, pc_atol=None, with_pinned=True):
    """Returns dict of worst discrepancies.  Asserts:
      * pc(path) == reference(path)            (every path)
      * logsumexp over subset paths of pc == os-kernel with the scorer's mask (every observed path)
      * reference sums == os kernels (subset / pinned / full)                  at RTOL_64
      * trainer unaligned / pinned E-steps == full / pinned sums             at RTOL_64
    pc_atol: absolute tolerance on pc-vs-reference and on the pc-sum identity
    (None -> RTOL_64 relative)."""
    worst = dict(pc_vs_ref=0.0, pcsum_vs_os=0.0, ref_vs_os_subset=0.0, ref_vs_os_pinned=0.0,
                 ref_vs_os_full=0.0, trainer_full=0.0, trainer_pinned=0.0, pc64_vs_ref=0.0)
    n_paths_total = 0
    for (Lx, Ly) in length_cases:
        x, y = random_pair(Lx, Ly, seed=7)
        paths = column_paths(Lx, Ly)
        for t in times:
            model.setup(t)
            lt = np.asarray(model.log_trans)
            ref_table = emit_table_numpy(model.st, x, y, model.ref_log_pi, model.ref_log_sub)
            ref = np.array([brute_force_path_logprob(lt, model.st, ref_table, p) for p in paths])
            pc = model.pc(x, y, paths)
            n_paths_total += len(paths)
            for k, p in enumerate(paths):
                err = abs(pc[k] - ref[k]) if pc_atol is not None else _rel_err(pc[k], ref[k])
                worst['pc_vs_ref'] = max(worst['pc_vs_ref'], err)
                assert err <= (pc_atol if pc_atol is not None else RTOL_64), \
                    f'{model.name} pc(path) != reference: Lx={Lx} Ly={Ly} t={t} path={p} pc={pc[k]!r} ref={ref[k]!r}'
            if hasattr(model, 'pc64'):
                pc64 = model.pc64(x, y, paths)
                for k in range(len(paths)):
                    e = _rel_err(pc64[k], ref[k]); worst['pc64_vs_ref'] = max(worst['pc64_vs_ref'], e)
                    assert e <= RTOL_64, f'{model.name} pc64 != ref: Lx={Lx} Ly={Ly} t={t} path={paths[k]} {pc64[k]!r} {ref[k]!r}'
            ref_full, ref_subset, ref_pinned = reference_sums(ref, paths, x, y)
            _, pc_subset, _ = reference_sums(pc, paths, x, y)
            emit = model.os_emit(x, y)
            os_full = os_kernel(model.log_trans, model.st_j, emit, Lx, Ly, 'full', None)
            e = _rel_err(os_full, ref_full); worst['ref_vs_os_full'] = max(worst['ref_vs_os_full'], e)
            assert e <= RTOL_64, f'{model.name} full 2D forward != sum over all paths: Lx={Lx} Ly={Ly} t={t} {os_full!r} {ref_full!r}'
            if hasattr(model, 'trainer_full'):
                tf = model.trainer_full(x, y)
                e = _rel_err(tf, ref_full); worst['trainer_full'] = max(worst['trainer_full'], e)
                assert e <= RTOL_64, f'{model.name} trainer unaligned E-step != full sum: {tf!r} {ref_full!r}'
            # Every path in turn plays the observed alignment.
            seen = set()
            for a, obs in enumerate(paths):
                _, _, mset, _ = path_pieces(x, y, obs)
                if mset in seen:
                    continue           # the masks depend on the match set only
                seen.add(mset)
                matches = sorted(mset)
                os_sub = os_kernel(model.log_trans, model.st_j, emit, Lx, Ly, 'subset', matches)
                e = _rel_err(os_sub, ref_subset[obs]); worst['ref_vs_os_subset'] = max(worst['ref_vs_os_subset'], e)
                assert e <= RTOL_64, f'{model.name} os kernel (subset mask) != reference subset sum: Lx={Lx} Ly={Ly} t={t} obs={obs} {os_sub!r} {ref_subset[obs]!r}'
                err = abs(pc_subset[obs] - os_sub) if pc_atol is not None else _rel_err(pc_subset[obs], os_sub)
                worst['pcsum_vs_os'] = max(worst['pcsum_vs_os'], err)
                assert err <= (pc_atol if pc_atol is not None else RTOL_64), \
                    f'{model.name} logsumexp_paths pc != os: Lx={Lx} Ly={Ly} t={t} obs={obs} {pc_subset[obs]!r} {os_sub!r}'
                if with_pinned:
                    os_pin = os_kernel(model.log_trans, model.st_j, emit, Lx, Ly, 'pinned', matches)
                    e = _rel_err(os_pin, ref_pinned[obs]); worst['ref_vs_os_pinned'] = max(worst['ref_vs_os_pinned'], e)
                    assert e <= RTOL_64, f'{model.name} pinned kernel != reference pinned sum: Lx={Lx} Ly={Ly} t={t} obs={obs} {os_pin!r} {ref_pinned[obs]!r}'
                    if hasattr(model, 'trainer_pinned'):
                        tp = model.trainer_pinned(x, y, matches)
                        e = _rel_err(tp, ref_pinned[obs]); worst['trainer_pinned'] = max(worst['trainer_pinned'], e)
                        assert e <= RTOL_64, f'{model.name} trainer match_aligned E-step != pinned sum: {tp!r} {ref_pinned[obs]!r}'
    for k, v in worst.items():
        _record(model.name, k, v)
    _record(model.name, 'n_paths_scored', n_paths_total)
    return worst


def _print_transition_structure(model, t=1.0):
    model.setup(t)
    lt = np.asarray(model.log_trans)
    zero = lt <= LOG_FLOOR + 1e-9
    body = [s for s in range(len(model.st)) if model.st[s] in (M, I, D)]
    forbidden = [(a, b) for a in body for b in body if zero[a, b]]
    print(f'[{model.name}] ns={len(model.st)}; floored (p<=1e-30) emitting->emitting transitions: {len(forbidden)}'
          + (f' e.g. {forbidden[:6]}' if forbidden else ' (none: every interleaving of M/I/D is a live path)'))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _mixfrag_random():
    rng = np.random.RandomState(0)
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q); pi = np.asarray(pi)
    exts = rng.uniform(0.2, 0.9, size=2); w = rng.dirichlet([2.0, 2.0])
    return MixFragSModel('mixfrag_F2', 0.03 + 0.04 * rng.rand(), 0.03 + 0.04 * rng.rand(), exts, w,
                         np.stack([Q, Q]), np.stack([pi, pi]), shared=True)


def _mixfrag_s_ckpt():
    if not os.path.exists(CKPT_MIXFRAG_S):
        pytest.skip(f'{CKPT_MIXFRAG_S} missing')
    z = np.load(CKPT_MIXFRAG_S, allow_pickle=True)
    return MixFragSModel('mixfrag_s_F2_ckpt', float(z['ins_rate']), float(z['del_rate']),
                         np.asarray(z['exts'], float), np.asarray(z['weights'], float),
                         np.asarray(z['Q'], float), np.asarray(z['pi'], float), shared=False)


@pytest.mark.medium
def test_tkf92_path_sum_identity():
    m = TKF92Model(); _print_transition_structure(m)
    w = run_identity(m, with_pinned=True)
    print(f'[tkf92] worst: {w}')


@pytest.mark.medium
def test_mixfrag_F2_path_sum_identity():
    m = _mixfrag_random(); _print_transition_structure(m)
    print(f'[mixfrag_F2] lam={m.lam:.5f} mu={m.mu:.5f} exts={m.exts} weights={m.weights}')
    w = run_identity(m)
    print(f'[mixfrag_F2] worst: {w}')


@pytest.mark.medium
def test_mixfrag_s_F2_path_sum_identity():
    m = _mixfrag_s_ckpt(); _print_transition_structure(m)
    print(f'[mixfrag_s] lam={m.lam:.5f} mu={m.mu:.5f} exts={m.exts} weights={m.weights} max|Q0-Q1|={np.abs(m.Qs[0]-m.Qs[1]).max():.3g}')
    w = run_identity(m)
    print(f'[mixfrag_s] worst: {w}')


@pytest.mark.slow
@pytest.mark.parametrize('tag,ckpt', [('d2f1_released', CKPT_RELEASED), ('d2f1_seed1', CKPT_SEED1)])
def test_mixdom_d2f1_path_sum_identity(tag, ckpt):
    """The production pc scorer stores its 1D emission rows in a float32 buffer
    (train_pfam._process_pairs_batched, `padded_emit_np`), so pc(path) carries
    ~1e-7 relative emission rounding per column; it is checked at ATOL_PC32 and
    the same machinery with a float64 buffer (pc64) at RTOL_64."""
    if not os.path.exists(ckpt):
        pytest.skip(f'{ckpt} missing')
    m = MixDomModel(tag, ckpt); _print_transition_structure(m)
    print(f'[{tag}] dom_ins={np.asarray(m.params["dom_ins"])} dom_del={np.asarray(m.params["dom_del"])} '
          f'dom_weights={np.asarray(m.params["dom_weights"])} ext={np.asarray(m.params["ext_rates"]).ravel()} '
          f'classdist={m.classdist.ravel()}')
    # Length-4 cases cost ~300 _process_pairs_batched calls per t; keep one t for those.
    w = run_identity(m, length_cases=[c for c in LENGTH_CASES if max(c) <= 3], pc_atol=ATOL_PC32)
    w4 = run_identity(m, length_cases=[c for c in LENGTH_CASES if max(c) == 4], times=[1.0], pc_atol=ATOL_PC32)
    print(f'[{tag}] worst (L<=3, all t): {w}')
    print(f'[{tag}] worst (L=4, t=1.0): {w4}')


@pytest.mark.fast
def test_real_pairs_os_minus_pc_nonnegative():
    """Posterior-of-the-path reading on the previous team's per-pair values
    (validation subset, both d2f1 fits): os - pc >= 0 up to the pc scorer's
    float32 emission rounding."""
    if not os.path.exists(PERPAIR_JSON):
        pytest.skip(f'{PERPAIR_JSON} missing')
    d = json.load(open(PERPAIR_JSON))
    for tag in ('released', 'seed1'):
        os_ = np.array([r['os_' + tag] for r in d]); pc = np.array([r['pc_' + tag] for r in d])
        gap = os_ - pc
        k = int(np.argmin(gap))
        tol = 1e-7 * np.maximum(1.0, np.abs(pc))      # float32 rounding of ~L emissions
        n_neg = int((gap < 0).sum()); n_viol = int((gap < -tol).sum())
        gapless = np.array([r['n_gap_columns'] == 0 for r in d])
        print(f'[real pairs {tag}] n={len(d)} min(os-pc)={gap[k]:.3e} at idx {d[k]["idx"]} '
              f'(fam {d[k]["fam"]} Lx={d[k]["len_x"]} Ly={d[k]["len_y"]} gaps={d[k]["n_gap_columns"]} t={d[k]["t"]:.4f}); '
              f'{n_neg} negative, {n_viol} below -1e-7*|pc|; mean={gap.mean():.4f} median={np.median(gap):.4f}; '
              f'gapless pairs: n={gapless.sum()} max(os-pc)={gap[gapless].max():.4f}')
        _record(tag, 'real_pairs_min_os_minus_pc', gap[k], f'idx {d[k]["idx"]}')
        assert n_viol == 0


def _mixdom_log_chi_exact64(params, t):
    """log chi at branch length t from build_nested_trans with STRONGLY typed float64 scalars
    (np.float64) for main_ins / main_del, floored at 1e-30 as the production stack floors."""
    fn = train_pfam._get_log_chi_stack_jit()
    return np.asarray(fn(jnp.asarray(np.array([t], np.float64)),
                         jnp.asarray(np.float64(params['main_ins'])), jnp.asarray(np.float64(params['main_del'])),
                         jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']), jnp.asarray(params['dom_weights']),
                         jnp.asarray(params['frag_weights']), jnp.asarray(params['ext_rates'])))[0]


def _mixdom_log_chi_production(params, t, B=1):
    """log chi exactly as both production scorers and the svi-BW E-step build it: a float32 t
    array through train_pfam._build_log_chi_stack (vmap batch of B copies)."""
    return np.asarray(train_pfam._build_log_chi_stack(params, jnp.asarray(np.full(B, t, np.float32))))[0]


@pytest.mark.fast
@pytest.mark.xfail(strict=True, reason=(
    'KNOWN DEFECT: _load_checkpoint stores main_ins/main_del as Python floats, jnp.asarray makes them '
    'weakly typed, and _process_pairs_batched / score_matchaligned_val.py hand _build_log_chi_stack a '
    'float32 t, so the top-level TKF91 part of build_nested_trans runs in float32: log chi is off by up '
    'to ~3.5 nats on rare transitions (p~1e-5, t=0.01) and ~3e-3 on common ones, and depends on the vmap '
    'batch size. Flip this test when the scorers/E-step pass a float64 t (or strongly typed scalars).'))
@pytest.mark.parametrize('tag,ckpt', [('d2f1_released', CKPT_RELEASED), ('d2f1_seed1', CKPT_SEED1)])
def test_mixdom_log_chi_float32_t_precision(tag, ckpt):
    """The production chi stack (float32 t, weakly typed main_ins/main_del) must equal the exact
    float64 build at the float32-rounded t to 1e-8 in log space, for every entry with p >= 1e-30."""
    if not os.path.exists(ckpt):
        pytest.skip(f'{ckpt} missing')
    (params, *_rest) = train_pfam._load_checkpoint(ckpt)
    worst = 0.0
    for t in (0.01, 0.1, 0.3, 1.0, 2.5):
        t32 = float(np.float32(t))
        exact = _mixdom_log_chi_exact64(params, t32)
        for B in (1, 3):
            prod = _mixdom_log_chi_production(params, t, B=B)
            live = exact > LOG_FLOOR + 1.0
            d = np.where(live, np.abs(prod - exact), 0.0)
            i, j = np.unravel_index(int(d.argmax()), d.shape)
            print(f'[{tag}] t={t} B={B}: max|log chi(prod) - log chi(exact64)| = {d.max():.3e} at ({i},{j}) p={np.exp(exact[i, j]):.3e}; '
                  f'over entries with p>1e-2: {d[np.exp(exact) > 1e-2].max():.3e}')
            worst = max(worst, float(d.max()))
    _record(tag, 'log_chi_float32t_vs_exact', worst)
    assert worst <= RTOL_64, f'{tag}: production log chi deviates from the exact float64 build by {worst:.3e}'


@pytest.mark.fast
@pytest.mark.parametrize('tag,ckpt', [('d2f1_released', CKPT_RELEASED), ('d2f1_seed1', CKPT_SEED1)])
def test_mixdom_log_chi_strongly_typed_scalars_are_exact(tag, ckpt):
    """Root cause pin: the SAME jitted stack, fed the same float32 t but strongly typed float64
    main_ins / main_del, reproduces the exact float64 chi bit-for-bit (so the defect is the weak
    typing of the two Python-float rates, not the float32 rounding of t itself)."""
    if not os.path.exists(ckpt):
        pytest.skip(f'{ckpt} missing')
    (params, *_rest) = train_pfam._load_checkpoint(ckpt)
    fn = train_pfam._get_log_chi_stack_jit()
    worst = 0.0
    for t in (0.01, 0.3, 2.5):
        exact = _mixdom_log_chi_exact64(params, float(np.float32(t)))
        for B in (1, 3):
            strong = np.asarray(fn(jnp.asarray(np.full(B, t, np.float32)),
                                   jnp.asarray(np.float64(params['main_ins'])), jnp.asarray(np.float64(params['main_del'])),
                                   jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']), jnp.asarray(params['dom_weights']),
                                   jnp.asarray(params['frag_weights']), jnp.asarray(params['ext_rates'])))[0]
            worst = max(worst, float(np.abs(strong - exact).max()))
    print(f'[{tag}] strongly typed scalars + float32 t vs exact float64: max|dlog chi| = {worst:.3e}')
    _record(tag, 'log_chi_strong_vs_exact', worst)
    assert worst <= RTOL_64


def teardown_module(module):
    if REPORT:
        print('\n=== path-sum identity: worst discrepancies ===')
        for model, what, err, extra in REPORT:
            print(f'  {model:22s} {what:26s} {err:.3e} {extra}')

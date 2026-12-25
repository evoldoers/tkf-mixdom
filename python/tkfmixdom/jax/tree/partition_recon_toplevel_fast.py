"""Fast Dollo path for partition-conditioned reconstruction with top-level indels.

`partition_recon_toplevel.py` is the reference implementation of
``sec:toplevel-general`` and ``sec:toplevel-dollo``: every block is scored
from scratch, so the cost is O(L^3 |V|) elementary operations and
alignments of more than a hundred columns are out of reach. This module
computes the same quantities in mode ``'dollo'`` for alignments of
thousands of columns, by three changes that leave the model untouched.

Incremental profiles
    Under eq:dollo-sigma the profile of the block [k, j] is the Steiner
    tree of the nodes carrying a residue in those columns, so for fixed k
    it only ever grows as j increases, and it changes at most |V| times.
    The column at which each node first appears at or after k is
    precomputed once (`_next_occurrence`), which gives the breakpoints of
    sigma(k, .) in O(|V| log |V|) per start column.

Incremental block likelihoods
    Within a stretch of j on which sigma is constant the intra-block
    recursion of ``sec:intra-block-forward`` is run once from k to the
    end of the stretch, reading off log G(k, j, .) at every j on the way,
    rather than restarting it for each j.

Vectorised inner loops
    The within-domain transition charged at a column does not depend on
    the domain class, so one gather over the active edges serves all
    classes at once, and the fragment recursion is a few (N, F) array
    operations. The inter-block forward, backward and posterior passes
    are grouped by (start column, profile), on which the top-level weight
    and the updated carry are constant, so each stretch of block ends is
    one vector operation.

Block length is capped by `max_block`, which is what keeps the cost
O(L B) rather than O(L^2): MixDom domains are Pfam-sized, so a cap of a
few hundred columns gives up very little, and the cap is reported in the
result so it is never silently applied.

`toplevel_forward_backward_fast` returns the same `TopLevelResult` as the
reference, and `tests/level3_thorough/test_partition_recon_toplevel_fast.py`
holds the two to agreement at 1e-9 on small inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .partition_recon import (NEG_INF, PartitionReconInputs,
                              PartitionReconModel,
                              _build_log_trans_per_edge_tkf91,
                              _compute_branch_types, _compute_log_emission,
                              _logsumexp_np, _precompute_felsenstein,
                              _safe_log)
from .partition_recon_toplevel import (D, E, I, M, S, TopLevelResult, Topology,
                                       build_topology, empty_carry,
                                       node_presence_matrix, profile_root,
                                       sigma_edge_states, top_level_log_trans,
                                       leafless_probability)

__all__ = ['BlockTables', 'build_block_tables', 'fit_top_rates',
           'toplevel_forward_backward_fast', 'toplevel_passes']

# NEG_INF is a large negative number rather than -inf, so "is this term
# alive" is a threshold test, not np.isfinite.
_LIVE = NEG_INF / 2.0


# ---------------------------------------------------------------------------
# Incremental Dollo profiles
# ---------------------------------------------------------------------------

def _depths(topo: Topology) -> np.ndarray:
    """(n_nodes,) depth of each node below the root."""
    depth = np.zeros(topo.n_nodes, dtype=np.int32)
    order = sorted(range(topo.n_nodes),
                   key=lambda v: len(_ancestry(v, topo.parent)))
    for v in order:
        p = int(topo.parent[v])
        depth[v] = 0 if p < 0 else depth[p] + 1
    return depth


def _ancestry(v: int, parent: np.ndarray) -> List[int]:
    out = [v]
    while parent[out[-1]] >= 0:
        out.append(int(parent[out[-1]]))
    return out


def _next_occurrence(node_present: np.ndarray) -> np.ndarray:
    """(n_nodes, L+1) first column >= c at which each node carries a residue.

    L stands for "never again", which sorts after every real column.
    """
    n, L = node_present.shape
    nxt = np.full((n, L + 1), L, dtype=np.int32)
    for c in range(L - 1, -1, -1):
        nxt[:, c] = np.where(node_present[:, c], c, nxt[:, c + 1])
    return nxt


class _ProfileBuilder:
    """Grows the Steiner tree of a set of nodes one node at a time."""

    def __init__(self, topo: Topology, depth: np.ndarray):
        self.topo = topo
        self.depth = depth
        self.parent = topo.parent
        self.insig = np.zeros(topo.n_nodes, dtype=bool)
        self.root = -1

    def reset(self):
        self.insig[:] = False
        self.root = -1

    def _lca(self, u: int, v: int) -> int:
        d = self.depth
        p = self.parent
        while d[u] > d[v]:
            u = int(p[u])
        while d[v] > d[u]:
            v = int(p[v])
        while u != v:
            u = int(p[u])
            v = int(p[v])
        return u

    def add(self, v: int):
        """Add node `v`, extending the profile along the joining paths."""
        if self.root < 0:
            self.insig[v] = True
            self.root = v
            return
        if self.insig[v]:
            return
        w = self._lca(v, self.root)
        u = v
        while True:
            self.insig[u] = True
            if u == w:
                break
            u = int(self.parent[u])
        u = self.root
        while u != w:
            u = int(self.parent[u])
            self.insig[u] = True
        self.root = w

    def snapshot(self) -> np.ndarray:
        return self.insig.copy()


# ---------------------------------------------------------------------------
# Intra-block scan
# ---------------------------------------------------------------------------

class _BlockScanner:
    """Runs the intra-block forward recursion for one start column."""

    def __init__(self, topo: Topology, branch_types: np.ndarray,
                 node_present: np.ndarray, within: np.ndarray,
                 log_emission: np.ndarray, log_ext: np.ndarray,
                 log_frag_wts: np.ndarray, log_notext: np.ndarray):
        self.topo = topo
        self.branch_types = branch_types
        self.node_present = node_present
        self.within = within
        self.log_emission = log_emission
        self.log_ext = log_ext
        self.log_frag_wts = log_frag_wts
        self.log_notext = log_notext
        self.N = log_frag_wts.shape[0]
        self.F = log_frag_wts.shape[1]

    def scan(self, k: int, jmax: int, sigma: np.ndarray,
             out: np.ndarray, lo: int, hi: int):
        """log G(k, j, .) for j in [lo, hi], written into `out[j]`.

        The recursion is run from column k to column `hi` under the fixed
        profile `sigma`; `jmax` is unused beyond documenting the caller's
        window. Rows of `out` outside [lo, hi] are left alone.
        """
        topo = self.topo
        n_b = topo.n_edges
        N, F = self.N, self.F
        within = self.within
        bt = self.branch_types

        root_sig = profile_root(sigma, topo)
        if root_sig < 0:
            out[lo - k:hi - k + 1] = NEG_INF
            return

        active = np.zeros(n_b, dtype=bool)
        for bi in range(1, n_b):
            p, c = int(topo.edge_parent[bi]), int(topo.edge_child[bi])
            active[bi] = bool(sigma[p] and sigma[c])
        act = np.flatnonzero(active)

        # Column patterns: a fragment continues only where the pattern of
        # within-domain states, and the presence of the profile's root,
        # are unchanged.
        root_pres = self.node_present[root_sig, k:hi + 1]
        if act.size:
            pat = np.vstack([bt[act, k:hi + 1], root_pres[None, :].astype(bt.dtype)])
        else:
            pat = root_pres[None, :].astype(bt.dtype)
        same_as_prev = np.zeros(hi - k + 1, dtype=bool)
        if pat.shape[1] > 1:
            same_as_prev[1:] = (pat[:, 1:] == pat[:, :-1]).all(axis=0)

        last = np.full(n_b, S, dtype=np.int64)
        last0 = S

        Fv = np.zeros((N, F))
        for col in range(k, hi + 1):
            types = bt[:, col]
            if act.size:
                sel = act[types[act] >= 0]
            else:
                sel = act
            if sel.size:
                src = last[sel]
                dst = types[sel].astype(np.int64)
                inc = within[sel, :, src, dst].sum(axis=0)
                last[sel] = dst
            else:
                inc = np.zeros(N)
            if self.node_present[root_sig, col]:
                inc = inc + within[0, :, last0, I]
                last0 = I

            if col == k:
                Fv = self.log_frag_wts + inc[:, None] + self.log_emission[col]
            else:
                notext = _logsumexp_rows(Fv + self.log_notext)      # (N,)
                nxt = notext[:, None] + inc[:, None] + self.log_frag_wts
                if same_as_prev[col - k]:
                    ext = _logsumexp_axis1(Fv[:, :, None] + self.log_ext)
                    nxt = np.logaddexp(nxt, ext)
                Fv = nxt + self.log_emission[col]

            if col >= lo:
                term = _logsumexp_rows(Fv + self.log_notext)
                close = (within[act, :, last[act], E].sum(axis=0)
                         if act.size else np.zeros(N))
                out[col - k] = term + close + within[0, :, last0, E]


def _logsumexp_rows(a: np.ndarray) -> np.ndarray:
    """logsumexp over the last axis, -inf safe."""
    m = a.max(axis=-1)
    finite = m > _LIVE
    out = np.full(m.shape, NEG_INF)
    if finite.any():
        shifted = a[finite] - m[finite][..., None]
        out[finite] = m[finite] + np.log(np.exp(shifted).sum(axis=-1))
    return out


def _logsumexp_axis1(a: np.ndarray) -> np.ndarray:
    """logsumexp over axis 1 of an (N, F, G) array."""
    m = a.max(axis=1)
    finite = m > _LIVE
    out = np.full(m.shape, NEG_INF)
    if finite.any():
        shifted = a - m[:, None, :]
        s = np.log(np.where(finite[:, None, :], np.exp(shifted), 0.0)
                   .sum(axis=1))
        out[finite] = (m + s)[finite]
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class BlockTables:
    """Everything about an alignment that the top-level rates do not touch.

    The block likelihoods log G(k, j, n) and the Dollo profiles are the
    expensive part of the calculation and depend only on the alignment,
    the tree and the within-domain model. The top-level rates enter
    afterwards, through the inter-block passes alone, so one set of
    tables serves a whole search over lambda_0.

    Attributes:
        topo: Topology.
        L, N: columns and domain classes.
        max_block: the block-length cap actually used.
        runs: per start column, the list of (profile id, first end
            column, last end column) on which the profile is constant.
        W: per start column, logsumexp_n (log G + log w_n) over end
            columns.
        Gk: per start column, the (window, N) block log-likelihoods.
        sig_list: the distinct profiles, indexed by profile id.
        log_dom_w: log domain-class weights.
        seconds: wall-clock time spent building the tables.
    """
    topo: Topology
    L: int
    N: int
    max_block: int
    runs: List[List[Tuple[int, int, int]]]
    W: List[np.ndarray]
    Gk: List[np.ndarray]
    sig_list: List[np.ndarray]
    log_dom_w: np.ndarray
    seconds: float


def build_block_tables(inputs: PartitionReconInputs,
                       model: PartitionReconModel,
                       max_block: int = 300,
                       progress: bool = False) -> BlockTables:
    """Block likelihoods and Dollo profiles, for every admissible block.

    Args:
        inputs: tree, aligned leaf sequences and per-node presence.
        model: MixDom parameters.
        max_block: longest admissible domain, in alignment columns.
        progress: print per-stage timings to stdout.

    Returns:
        BlockTables, to be passed to `toplevel_passes`.
    """
    import time
    t0 = time.time()
    topo = build_topology(inputs)
    L = inputs.L
    N = model.n_dom
    node_present = node_presence_matrix(inputs, topo)
    branch_types = _compute_branch_types(topo.edges, inputs.presence, L)
    within = _build_log_trans_per_edge_tkf91(topo.edges, model)
    fels, _rlp, _rpr, class_ll, _cr = _precompute_felsenstein(inputs, model)
    log_emission = _compute_log_emission(model, fels, class_ll)
    scanner = _BlockScanner(topo, branch_types, node_present, within,
                            log_emission, _safe_log(model.get_ext_matrix()),
                            _safe_log(model.get_frag_weights()),
                            _safe_log(model.get_notext()))
    log_dom_w = np.log(np.asarray(model.dom_weights))
    depth = _depths(topo)
    nxt = _next_occurrence(node_present)
    B = min(max_block, L)
    if progress:
        print(f'[fast] setup {time.time() - t0:.1f}s  L={L} N={N} '
              f'nodes={topo.n_nodes} B={B}', flush=True)

    sig_ids: Dict[bytes, int] = {}
    sig_list: List[np.ndarray] = []
    runs: List[List[Tuple[int, int, int]]] = []
    W: List[np.ndarray] = []
    Gk: List[np.ndarray] = []
    builder = _ProfileBuilder(topo, depth)
    t1 = time.time()
    for k in range(L):
        jmax = min(L - 1, k + B - 1)
        arrival = nxt[:, k]
        order = np.argsort(arrival, kind='stable')
        builder.reset()
        stages: List[Tuple[int, np.ndarray]] = []   # (first column, sigma)
        pos = 0
        while pos < order.size:
            a = int(arrival[order[pos]])
            if a > jmax:
                break
            while pos < order.size and int(arrival[order[pos]]) == a:
                builder.add(int(order[pos]))
                pos += 1
            stages.append((a, builder.snapshot()))
        g = np.full((jmax - k + 1, N), NEG_INF)
        rk: List[Tuple[int, int, int]] = []
        for si, (a, sigma) in enumerate(stages):
            lo = a
            hi = jmax if si + 1 == len(stages) else stages[si + 1][0] - 1
            if hi < lo:
                continue
            key = sigma.tobytes()
            sid = sig_ids.get(key)
            if sid is None:
                sid = len(sig_list)
                sig_ids[key] = sid
                sig_list.append(sigma)
            rk.append((sid, lo, hi))
            scanner.scan(k, jmax, sigma, g, lo, hi)
        runs.append(rk)
        Gk.append(g)
        W.append(_logsumexp_rows(g + log_dom_w))
        if progress and (k + 1) % 200 == 0:
            print(f'[fast] blocks {k + 1}/{L}  {time.time() - t1:.1f}s',
                  flush=True)
    if progress:
        print(f'[fast] blocks done {time.time() - t1:.1f}s  '
              f'{len(sig_list)} distinct profiles', flush=True)
    return BlockTables(topo=topo, L=L, N=N, max_block=B, runs=runs, W=W,
                       Gk=Gk, sig_list=sig_list, log_dom_w=log_dom_w,
                       seconds=time.time() - t0)


def toplevel_passes(tab: BlockTables, ins_rate_top: float,
                    del_rate_top: float, use_carry: bool = True,
                    forward_only: bool = False,
                    progress: bool = False) -> TopLevelResult:
    """Inter-block forward, backward and posteriors at given top-level rates.

    Args:
        tab: output of `build_block_tables`.
        ins_rate_top, del_rate_top: lambda_0 and mu_0.
        use_carry: track the exact per-branch top-level wait state.
        forward_only: stop after log Z, leaving the posteriors empty.
            Used by `fit_top_rates`, where only the likelihood is needed.
        progress: print per-stage timings to stdout.

    Returns:
        TopLevelResult.
    """
    import time
    topo, L, N = tab.topo, tab.L, tab.N
    runs, W, Gk, log_dom_w = tab.runs, tab.W, tab.Gk, tab.log_dom_w
    top_trans = top_level_log_trans(topo, ins_rate_top, del_rate_top)

    carry_ids: Dict[Tuple[int, ...], int] = {empty_carry(topo): 0}
    carry_list: List[Tuple[int, ...]] = [empty_carry(topo)]
    sig_states = [sigma_edge_states(s, topo) for s in tab.sig_list]
    sig_root = [profile_root(s, topo) for s in tab.sig_list]
    trans_cache: Dict[Tuple[int, int], Tuple[float, int]] = {}

    def trans(sid: int, cid: int) -> Tuple[float, int]:
        key = (sid, cid)
        hit = trans_cache.get(key)
        if hit is not None:
            return hit
        states = sig_states[sid]
        carry = carry_list[cid]
        if sig_root[sid] < 0:
            logw = NEG_INF          # empty profile: the block is impossible
        else:
            # The root generator's kappa_0, charged only for a profile
            # holding the global root; see top_level_block_logweight.
            logw = top_trans[0][S, I] if states[0] == I else 0.0
        new_carry = list(carry)
        for bi in range(1, topo.n_edges):
            st = int(states[bi])
            if st < 0:
                continue
            src = D if (use_carry and carry[bi]) else M
            logw += top_trans[bi][src, st]
            new_carry[bi] = 1 if st == D else 0
        nc = tuple(new_carry)
        ncid = carry_ids.get(nc)
        if ncid is None:
            ncid = len(carry_list)
            carry_ids[nc] = ncid
            carry_list.append(nc)
        trans_cache[key] = (logw, ncid)
        return logw, ncid

    close_cache: Dict[int, float] = {}

    def close_w(cid: int) -> float:
        hit = close_cache.get(cid)
        if hit is not None:
            return hit
        carry = carry_list[cid]
        logw = top_trans[0][I, E]
        for bi in range(1, topo.n_edges):
            src = D if (use_carry and carry[bi]) else M
            logw += top_trans[bi][src, E]
        close_cache[cid] = logw
        return logw

    # --- forward over block ends l = j + 1.
    t2 = time.time()
    Fwd = _GrowableLogArray(L + 1)
    Fwd.set(0, 0, 0.0)
    for k in range(L):
        row = Fwd.row(k).copy()
        live = np.flatnonzero(row > _LIVE)
        if live.size == 0:
            continue
        for sid, lo, hi in runs[k]:
            w = W[k][lo - k:hi - k + 1]
            if not (w > _LIVE).any():
                continue
            for cid in live:
                tw, ncid = trans(sid, int(cid))
                if tw <= _LIVE:
                    continue
                Fwd.accumulate(lo + 1, hi + 2, ncid, row[cid] + tw + w)
    tail = Fwd.row(L)
    terms = [tail[c] + close_w(c) for c in range(Fwd.n_cols)
             if tail[c] > _LIVE]
    log_Z = float(_logsumexp_np(np.array(terms))) if terms else NEG_INF
    if progress:
        print(f'[fast] forward {time.time() - t2:.1f}s  logZ={log_Z:.3f}  '
              f'{Fwd.n_cols} carry states', flush=True)
    if forward_only:
        return TopLevelResult(log_Z=log_Z,
                              class_posterior=np.zeros((L, N)),
                              birth_posterior=np.zeros((L, topo.n_nodes)),
                              n_profiles=1, n_carry_states=Fwd.n_cols,
                              occupancy=np.zeros(L),
                              leafless=leafless_probability(
                                  topo, del_rate_top,
                                  ins_rate_top / del_rate_top))

    # --- backward.
    t3 = time.time()
    C = Fwd.n_cols
    Bwd = np.full((L + 1, C), NEG_INF)
    for c in range(C):
        if Fwd.row(L)[c] > _LIVE:
            Bwd[L, c] = close_w(c)
    for k in range(L - 1, -1, -1):
        fk = Fwd.row(k)
        live = np.flatnonzero(fk > _LIVE)
        if live.size == 0:
            continue
        for sid, lo, hi in runs[k]:
            w = W[k][lo - k:hi - k + 1]
            for cid in live:
                tw, ncid = trans(sid, int(cid))
                if tw <= _LIVE or ncid >= C:
                    continue
                vals = w + tw + Bwd[lo + 1:hi + 2, ncid]
                vals = vals[vals > _LIVE]
                if vals.size == 0:
                    continue
                Bwd[k, cid] = np.logaddexp(Bwd[k, cid], _logsumexp_np(vals))
    if progress:
        print(f'[fast] backward {time.time() - t3:.1f}s  '
              f'logZ check {Bwd[0, 0]:.3f}', flush=True)

    # --- posteriors, accumulated in linear space on a difference array,
    # since the block mass covering any column sums to one.
    t4 = time.time()
    dclass = np.zeros((L + 1, N))
    dbirth = np.zeros((L + 1, topo.n_nodes))
    docc = np.zeros(L + 1)
    sig_size = np.array([float(s.sum()) / topo.n_nodes for s in tab.sig_list])
    for k in range(L):
        fk = Fwd.row(k)
        live = np.flatnonzero(fk > _LIVE)
        if live.size == 0:
            continue
        for sid, lo, hi in runs[k]:
            gseg = Gk[k][lo - k:hi - k + 1]            # (len, N)
            if not (gseg > _LIVE).any():
                continue
            ctot = np.full(hi - lo + 1, NEG_INF)
            for cid in live:
                tw, ncid = trans(sid, int(cid))
                if tw <= _LIVE or ncid >= C:
                    continue
                ctot = np.logaddexp(ctot, fk[cid] + tw
                                    + Bwd[lo + 1:hi + 2, ncid])
            if not (ctot > _LIVE).any():
                continue
            ex = gseg + log_dom_w + ctot[:, None] - log_Z       # (len, N)
            p = np.where(ex > -700.0, np.exp(np.minimum(ex, 0.0)), 0.0)
            js = np.arange(lo, hi + 1)
            dclass[k] += p.sum(axis=0)
            np.subtract.at(dclass, js + 1, p)
            tot = p.sum(axis=1)
            docc[k] += tot.sum() * sig_size[sid]
            np.subtract.at(docc, js + 1, tot * sig_size[sid])
            rt = sig_root[sid]
            if rt >= 0:
                dbirth[k, rt] += tot.sum()
                np.subtract.at(dbirth[:, rt], js + 1, tot)
    class_post = np.cumsum(dclass, axis=0)[:L]
    birth_post = np.cumsum(dbirth, axis=0)[:L]
    occupancy = np.cumsum(docc)[:L]
    if progress:
        print(f'[fast] posteriors {time.time() - t4:.1f}s', flush=True)

    return TopLevelResult(log_Z=log_Z,
                          class_posterior=np.clip(class_post, 0.0, None),
                          birth_posterior=np.clip(birth_post, 0.0, None),
                          n_profiles=1, n_carry_states=Fwd.n_cols,
                          occupancy=np.clip(occupancy, 0.0, 1.0),
                          leafless=leafless_probability(
                              topo, del_rate_top,
                              ins_rate_top / del_rate_top))


def fit_top_rates(tab: BlockTables, kappa_top: float,
                  lo: float = 1e-7, hi: float = 1.0,
                  n_grid: int = 7, n_refine: int = 12,
                  use_carry: bool = True,
                  progress: bool = False) -> Tuple[float, float]:
    """Maximum-likelihood domain death rate mu_0, at fixed kappa_0.

    The released MixDom checkpoints are fit in the limit lambda_0, mu_0
    -> 0, so they pin only the ratio kappa_0 = lambda_0 / mu_0 and leave
    the scale free. Given the block tables, which do not depend on it,
    each trial value costs one inter-block forward pass, so the scale can
    be read off the alignment itself: a coarse logarithmic grid followed
    by a golden-section refinement on the bracketing interval.

    Args:
        tab: output of `build_block_tables`.
        kappa_top: lambda_0 / mu_0, from the checkpoint.
        lo, hi: search bounds on mu_0, per unit branch length. A fit
            that returns `lo` means the alignment prefers no top-level
            turnover at all, which is reported rather than hidden.
        n_grid: points in the initial logarithmic grid.
        n_refine: golden-section iterations.
        use_carry: track the exact per-branch top-level wait state.
        progress: print each trial value.

    Returns:
        (mu_0, log Z at the optimum).
    """
    import math
    cache: Dict[float, float] = {}

    def f(mu0: float) -> float:
        if mu0 not in cache:
            cache[mu0] = toplevel_passes(tab, kappa_top * mu0, mu0,
                                         use_carry=use_carry,
                                         forward_only=True).log_Z
            if progress:
                print(f'[fit] mu0={mu0:.3e}  logZ={cache[mu0]:.3f}',
                      flush=True)
        return cache[mu0]

    grid = np.exp(np.linspace(math.log(lo), math.log(hi), n_grid))
    grid[0], grid[-1] = lo, hi      # exp(log(x)) can fall outside [lo, hi]
    vals = [f(float(m)) for m in grid]
    b = int(np.argmax(vals))
    a_ = grid[max(0, b - 1)]
    c_ = grid[min(len(grid) - 1, b + 1)]
    if a_ == c_:
        return float(grid[b]), vals[b]
    # Golden section in log space.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    la, lc = math.log(a_), math.log(c_)
    x1, x2 = lc - phi * (lc - la), la + phi * (lc - la)
    f1, f2 = f(math.exp(x1)), f(math.exp(x2))
    for _ in range(n_refine):
        if f1 < f2:
            la, x1, f1 = x1, x2, f2
            x2 = la + phi * (lc - la)
            f2 = f(math.exp(x2))
        else:
            lc, x2, f2 = x2, x1, f1
            x1 = lc - phi * (lc - la)
            f1 = f(math.exp(x1))
    best = max(cache.items(), key=lambda kv: kv[1])
    return float(best[0]), float(best[1])


def toplevel_forward_backward_fast(inputs: PartitionReconInputs,
                                   model: PartitionReconModel,
                                   ins_rate_top: float,
                                   del_rate_top: float,
                                   use_carry: bool = True,
                                   max_block: int = 300,
                                   progress: bool = False,
                                   ) -> TopLevelResult:
    """Forward-backward over blocks with top-level indels, Dollo profiles.

    Same model and same output as
    ``partition_recon_toplevel.toplevel_forward_backward(..., mode='dollo')``,
    computed in O(L B) block scans instead of O(L^3).

    Args:
        inputs: tree, aligned leaf sequences and per-node presence.
        model: MixDom parameters; `model.kappa_top` is ignored.
        ins_rate_top, del_rate_top: lambda_0 and mu_0.
        use_carry: track the exact per-branch top-level wait state.
        max_block: longest admissible domain, in alignment columns.
        progress: print per-stage timings to stdout.

    Returns:
        TopLevelResult, with `n_profiles` = 1 as in the reference.
    """
    tab = build_block_tables(inputs, model, max_block=max_block,
                             progress=progress)
    return toplevel_passes(tab, ins_rate_top, del_rate_top,
                           use_carry=use_carry, progress=progress)


class _GrowableLogArray:
    """(rows, columns) log-space accumulator whose column count grows."""

    def __init__(self, n_rows: int, n_cols: int = 8):
        self.a = np.full((n_rows, n_cols), NEG_INF)
        self.n_rows = n_rows
        self.n_cols = 0

    def _ensure(self, col: int):
        if col < self.a.shape[1]:
            self.n_cols = max(self.n_cols, col + 1)
            return
        new = np.full((self.n_rows, max(col + 1, 2 * self.a.shape[1])),
                      NEG_INF)
        new[:, :self.a.shape[1]] = self.a
        self.a = new
        self.n_cols = col + 1

    def set(self, row: int, col: int, val: float):
        self._ensure(col)
        self.a[row, col] = val

    def row(self, r: int) -> np.ndarray:
        return self.a[r]

    def accumulate(self, r0: int, r1: int, col: int, vals: np.ndarray):
        self._ensure(col)
        cur = self.a[r0:r1, col]
        self.a[r0:r1, col] = np.logaddexp(cur, vals)

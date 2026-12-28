"""Partition-conditioned reconstruction with nonzero top-level indel rates.

Reference (plain NumPy) implementation of Sections
``sec:toplevel-general`` and ``sec:toplevel-dollo`` of
``tkf/partition-recon.tex``. The module in `partition_recon.py` takes the
limit lambda_0, mu_0 -> 0, in which every top-level domain is present at
every node and a single column partition is shared by the whole tree.
Here the top level is a genuine TKF91 process on the tree, so each block
of columns carries, in addition to its domain class, a **presence
profile**

    sigma subset of V,  connected,

the set of nodes at which that domain instance exists. Its root is the
birth node and its outgoing boundary branches are the top-level
deletions.

Two ways of handling sigma are provided:

``mode='dollo'``
    sigma is the minimal connected subtree spanning the nodes that carry
    a residue in the block (eq:dollo-sigma), which is a deterministic
    function of the block. One profile per block.

``mode='enumerate'``
    sigma ranges over the profiles reachable with at most ``n_events``
    top-level events: ``n_events=0`` gives sigma = V (and reproduces
    `partition_recon.py`), ``n_events=1`` gives the subtree below each
    node (born once, never deleted), and so on.

The inter-block carry
---------------------
A block that leaves a branch untouched (domain absent at both of its
endpoints) does not advance that branch's top-level machine, so the
source state of its next transition is the state left by the last block
that touched it. Because the S, M and I rows of the TKF91 matrix
coincide and only the D row differs, the carried state is one bit per
branch. ``carry=True`` tracks it exactly, with the reachable carry
vectors memoised in a dict; ``carry=False`` identifies the two wait
states, an O(lambda_0 + mu_0) relative error per block that makes the
inter-block pass carry-free.

Complexity
----------
This is a reference implementation written for clarity and for the
brute-force tests in ``tests/level3_thorough/test_partition_recon_toplevel.py``.
Block likelihoods are computed one block at a time, so the cost is
O(L^3) per profile rather than the O(L^2) of the incremental recursion in
`partition_recon.py`. Use it on short alignments, and
`partition_recon_toplevel_fast.py` on real ones: that module computes the
same quantities in mode 'dollo' for alignments of thousands of columns,
and is held to this one at 1e-9 by its tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .partition_recon import (NEG_INF, PartitionReconInputs,
                              PartitionReconModel, _build_log_trans_per_edge_tkf91,
                              _compute_branch_types, _compute_log_emission,
                              _enumerate_edges, _logsumexp_np,
                              _precompute_felsenstein, _safe_log,
                              _tkf92_singlet_log_trans)

# Pair HMM state indices, as in partition_recon.py.
S, M, I, D, E = 0, 1, 2, 3, 4

UNTOUCHED = -1


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

@dataclass
class Topology:
    """Node and edge indexing shared by every routine in this module.

    Attributes:
        names: node names, index 0 is the root.
        parent: (n_nodes,) parent index, -1 for the root.
        children: list of child index lists.
        edges: the `_enumerate_edges` list; entry 0 is the virtual edge
            above the root.
        edge_child: (n_b,) child node index of each edge; entry 0 is the
            root itself.
        edge_parent: (n_b,) parent node index, -1 for the virtual edge.
    """
    names: List[str]
    parent: np.ndarray
    children: List[List[int]]
    edges: list
    edge_child: np.ndarray
    edge_parent: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.names)

    @property
    def n_edges(self) -> int:
        return len(self.edges)


def build_topology(inputs: PartitionReconInputs) -> Topology:
    """Index the tree the same way `partition_recon` enumerates edges."""
    edges = _enumerate_edges(inputs.tree)
    names: List[str] = []
    index: Dict[str, int] = {}

    def add(name):
        if name not in index:
            index[name] = len(names)
            names.append(name)
        return index[name]

    # Edge 0 is (None, root, ...). Adding its child first makes the root 0.
    for e in edges:
        if e[0] is not None:
            add(e[0])
        add(e[1])
    # Guarantee root is index 0.
    root_name = edges[0][1]
    if names[0] != root_name:
        names.remove(root_name)
        names.insert(0, root_name)
        index = {n: i for i, n in enumerate(names)}

    n = len(names)
    parent = np.full(n, -1, dtype=np.int32)
    children: List[List[int]] = [[] for _ in range(n)]
    edge_child = np.zeros(len(edges), dtype=np.int32)
    edge_parent = np.full(len(edges), -1, dtype=np.int32)
    for bi, e in enumerate(edges):
        pname, cname = e[0], e[1]
        ci = index[cname]
        edge_child[bi] = ci
        if pname is None:
            continue
        pi = index[pname]
        edge_parent[bi] = pi
        parent[ci] = pi
        children[pi].append(ci)
    return Topology(names=names, parent=parent, children=children,
                    edges=edges, edge_child=edge_child,
                    edge_parent=edge_parent)


def node_presence_matrix(inputs: PartitionReconInputs,
                         topo: Topology) -> np.ndarray:
    """(n_nodes, L) bool: does this node carry a residue in this column."""
    L = inputs.L
    out = np.zeros((topo.n_nodes, L), dtype=bool)
    for i, name in enumerate(topo.names):
        out[i] = np.asarray(inputs.presence[name], dtype=bool)
    return out


# ---------------------------------------------------------------------------
# Presence profiles
# ---------------------------------------------------------------------------

def _path_to_root(v: int, parent: np.ndarray) -> List[int]:
    path = [v]
    while parent[path[-1]] >= 0:
        path.append(int(parent[path[-1]]))
    return path


def dollo_profile(has_res: np.ndarray, topo: Topology) -> np.ndarray:
    """Minimal connected subtree spanning the nodes with `has_res` set.

    This is eq:dollo-sigma: the domain is taken to be born at the most
    recent common ancestor of its residues and to persist exactly over
    the paths joining them.

    Args:
        has_res: (n_nodes,) bool, nodes carrying a residue of the block.
        topo: Topology.

    Returns:
        (n_nodes,) bool presence profile; all False if `has_res` is empty.
    """
    nodes = np.flatnonzero(has_res)
    sigma = np.zeros(topo.n_nodes, dtype=bool)
    if nodes.size == 0:
        return sigma
    paths = [_path_to_root(int(v), topo.parent) for v in nodes]
    common = set(paths[0])
    for p in paths[1:]:
        common &= set(p)
    # MRCA: the member of `common` furthest from the root, i.e. the one
    # whose path to the root is longest.
    mrca = max(common, key=lambda v: len(_path_to_root(v, topo.parent)))
    for p in paths:
        for v in p:
            sigma[v] = True
            if v == mrca:
                break
    return sigma


def subtree_mask(v: int, topo: Topology) -> np.ndarray:
    """(n_nodes,) bool for the subtree rooted at `v`."""
    out = np.zeros(topo.n_nodes, dtype=bool)
    stack = [v]
    while stack:
        u = stack.pop()
        out[u] = True
        stack.extend(topo.children[u])
    return out


def select_birth_nodes(topo: Topology, n_keep: Optional[int] = None,
                       min_length: Optional[float] = None) -> List[int]:
    """Candidate birth nodes, longest incoming branch first.

    Enumerating a profile for every node is wasteful when the tree is
    large: a domain is most likely to have been born, and its birth is
    most identifiable, on a long branch. The root is always included,
    since it carries the profile sigma = V.

    Args:
        topo: Topology.
        n_keep: keep this many nodes (the root plus the n_keep-1 nodes
            with the longest incoming branches). None keeps all.
        min_length: keep only nodes whose incoming branch is at least
            this long (the root aside).

    Returns:
        Sorted list of node indices.
    """
    length = np.zeros(topo.n_nodes)
    for bi in range(1, topo.n_edges):
        length[int(topo.edge_child[bi])] = float(topo.edges[bi][2] or 0.0)
    cand = [v for v in range(topo.n_nodes) if v != 0]
    if min_length is not None:
        cand = [v for v in cand if length[v] >= min_length]
    cand.sort(key=lambda v: -length[v])
    if n_keep is not None:
        cand = cand[:max(0, n_keep - 1)]
    return sorted([0] + cand)


def enumerate_profiles(topo: Topology, n_events: int,
                       birth_nodes: Optional[Sequence[int]] = None,
                       ) -> List[np.ndarray]:
    """Connected subtrees reachable with at most `n_events` top-level events.

    ``n_events=0`` is the whole tree, the limit taken in
    `partition_recon.py`. ``n_events=1`` adds every "born at v, never
    deleted" subtree. Each further event removes one more subtree
    (a deletion) from an already admissible profile.

    Args:
        topo: Topology.
        n_events: truncation level.
        birth_nodes: restrict births to these nodes, as returned by
            `select_birth_nodes`. Deletions are not restricted. The
            number of profiles is then O(|birth_nodes| |E|^(n_events-1))
            rather than O(|V| |E|^(n_events-1)).
    """
    whole = np.ones(topo.n_nodes, dtype=bool)
    if n_events <= 0:
        return [whole]
    profiles = {whole.tobytes(): whole}
    nodes = range(topo.n_nodes) if birth_nodes is None else birth_nodes
    births = [subtree_mask(int(v), topo) for v in nodes]
    for b in births:
        profiles.setdefault(b.tobytes(), b)
    frontier = list(profiles.values())
    for _ in range(n_events - 1):
        new = []
        for sig in frontier:
            for v in np.flatnonzero(sig):
                if v == 0 or not sig[topo.parent[v]]:
                    continue  # removing the profile's own root is a re-birth
                cand = sig & ~subtree_mask(int(v), topo)
                if not cand.any():
                    continue
                key = cand.tobytes()
                if key not in profiles:
                    profiles[key] = cand
                    new.append(cand)
        frontier = new
        if not frontier:
            break
    return list(profiles.values())


def profile_root(sigma: np.ndarray, topo: Topology) -> int:
    """Index of the root of a connected profile, or -1 if empty."""
    nodes = np.flatnonzero(sigma)
    if nodes.size == 0:
        return -1
    for v in nodes:
        p = topo.parent[v]
        if p < 0 or not sigma[p]:
            return int(v)
    return int(nodes[0])


def is_connected(sigma: np.ndarray, topo: Topology) -> bool:
    """True if the profile is a connected subtree."""
    nodes = np.flatnonzero(sigma)
    if nodes.size == 0:
        return True
    roots = [v for v in nodes if topo.parent[v] < 0 or not sigma[topo.parent[v]]]
    return len(roots) == 1


# ---------------------------------------------------------------------------
# Top-level transducer
# ---------------------------------------------------------------------------

def top_level_log_trans(topo: Topology, ins_rate_top: float,
                        del_rate_top: float) -> np.ndarray:
    """(n_b, 5, 5) log top-level transition matrices.

    Entry 0 is the singlet machine that generates the domain sequence at
    the birth node, with the geometric prior kappa_0 = lambda_0 / mu_0.
    Real edges carry the conditional TKF91 transducer, the same
    convention `partition_recon._build_log_trans_per_edge_tkf91` uses
    within a domain.
    """
    from ..core.params import tkf91_trans_cond
    n_b = topo.n_edges
    out = np.full((n_b, 5, 5), NEG_INF, dtype=np.float64)
    out[0] = _tkf92_singlet_log_trans(ins_rate_top, del_rate_top, 0.0)
    for bi in range(1, n_b):
        t = float(topo.edges[bi][2])
        if t <= 0.0:
            t = 1e-8
        out[bi] = _safe_log(np.asarray(tkf91_trans_cond(ins_rate_top,
                                                        del_rate_top, t)))
    return out


def sigma_edge_states(sigma: np.ndarray, topo: Topology) -> np.ndarray:
    """(n_b,) top-level state of each edge under a profile.

    M, I, D as in the Pair HMM, or UNTOUCHED when the domain is absent at
    both endpoints. The virtual edge 0 is I when the profile contains the
    root and UNTOUCHED otherwise, so its state says whether the root
    generator emits this domain; a profile rooted below the global root
    is born by the I transition on the branch into its root instead, and
    `top_level_block_logweight` charges it no kappa_0.
    """
    states = np.full(topo.n_edges, UNTOUCHED, dtype=np.int32)
    for bi in range(topo.n_edges):
        c = int(topo.edge_child[bi])
        p = int(topo.edge_parent[bi])
        if p < 0:
            states[bi] = I if sigma[c] else UNTOUCHED
            continue
        if sigma[p] and sigma[c]:
            states[bi] = M
        elif sigma[p] and not sigma[c]:
            states[bi] = D
        elif not sigma[p] and sigma[c]:
            states[bi] = I
    return states


def top_level_block_logweight(sigma: np.ndarray, carry: Tuple[int, ...],
                              topo: Topology, top_log_trans: np.ndarray,
                              use_carry: bool = True,
                              ) -> Tuple[float, Tuple[int, ...]]:
    """Weight of one block's top-level profile, and the updated carry.

    Implements T_0(c -> sigma) of ``sec:toplevel-general``,
    kappa_0^{[root in sigma]} times a product over the branches the
    profile touches, taken from each branch's carried wait state.

    The kappa_0 factor is the root generator's, so it is charged only for
    a profile that holds the global root. A domain born at some other
    node is paid for by the I transition on the branch into that node, in
    the product below; charging it kappa_0 as well would count its birth
    twice and leave the model a sub-probability. (Before December 2026
    this function charged kappa_0 for every block, which biased the
    birth-node posterior against births below the root.)

    Args:
        sigma: (n_nodes,) bool presence profile.
        carry: per-edge bit, 1 if the last block touching that edge
            deleted the domain there.
        topo: Topology.
        top_log_trans: output of `top_level_log_trans`.
        use_carry: if False, every source state is taken to be M, which
            identifies the two top-level wait states.

    Returns:
        (log weight, new carry).
    """
    states = sigma_edge_states(sigma, topo)
    logw = 0.0
    new_carry = list(carry)
    if states[0] == I:
        # The root generator emits one more domain at the global root.
        logw += top_log_trans[0][S, I]
    for bi in range(1, topo.n_edges):
        st = int(states[bi])
        if st == UNTOUCHED:
            continue
        src = D if (use_carry and carry[bi]) else M
        logw += top_log_trans[bi][src, st]
        new_carry[bi] = 1 if st == D else 0
    return logw, tuple(new_carry)


def top_level_close_logweight(carry: Tuple[int, ...], topo: Topology,
                              top_log_trans: np.ndarray,
                              use_carry: bool = True) -> float:
    """Final factor closing every top-level machine, eq:toplevel-total."""
    logw = top_log_trans[0][I, E]
    for bi in range(1, topo.n_edges):
        src = D if (use_carry and carry[bi]) else M
        logw += top_log_trans[bi][src, E]
    return logw


def empty_carry(topo: Topology) -> Tuple[int, ...]:
    """Initial carry: every branch starts in the S row, which equals M."""
    return tuple([0] * topo.n_edges)


# ---------------------------------------------------------------------------
# Block likelihood under a profile
# ---------------------------------------------------------------------------

def block_loglik_sigma(i: int, j: int, dom: int, sigma: np.ndarray,
                       topo: Topology, branch_types: np.ndarray,
                       node_present: np.ndarray,
                       within_log_trans: np.ndarray,
                       log_emission: np.ndarray,
                       log_ext: np.ndarray, log_frag_wts: np.ndarray,
                       log_notext: np.ndarray) -> float:
    """log G(i, j, dom, sigma): the within-domain likelihood of a block.

    The recurrences are those of ``sec:intra-block-forward`` with every
    per-branch product restricted to the edges having both endpoints in
    `sigma`, and the singlet machine attached at the profile's root
    rather than at the global root. Nodes of `sigma` that carry no
    residue in the block hold the domain empty: their machine runs S to E
    and is charged only the closing factor.

    Args:
        i, j: inclusive column range of the block.
        dom: domain class index.
        sigma: (n_nodes,) bool presence profile.
        branch_types: (n_b, L) from `_compute_branch_types`.
        node_present: (n_nodes, L) bool.
        within_log_trans: (n_b, N, 5, 5) within-domain log-transitions.
        log_emission: (L, N, F) log column emissions.
        log_ext, log_frag_wts, log_notext: fragment chain parameters.

    Returns:
        log G, or NEG_INF if the block is impossible under this profile.
    """
    n_b = topo.n_edges
    F = log_frag_wts.shape[1]
    root_sig = profile_root(sigma, topo)
    if root_sig < 0:
        return NEG_INF
    # A residue outside the profile is impossible.
    if node_present[~sigma, i:j + 1].any():
        return NEG_INF

    active = np.zeros(n_b, dtype=bool)
    for bi in range(1, n_b):
        p, c = int(topo.edge_parent[bi]), int(topo.edge_child[bi])
        active[bi] = bool(sigma[p] and sigma[c])

    # Per-column per-branch state, with the "last touched" carry.
    last = np.full(n_b, S, dtype=np.int32)
    # The singlet machine of the profile's root replaces edge 0.
    root_present_cols = node_present[root_sig, i:j + 1]

    def branch_increment(col: int) -> float:
        """Sum of log-transitions charged by the branches at this column."""
        tot = 0.0
        for bi in range(1, n_b):
            if not active[bi]:
                continue
            st = int(branch_types[bi, col])
            if st < 0:
                continue
            tot += within_log_trans[bi, dom, last[bi], st]
            last[bi] = st
        return tot

    def singlet_increment(col: int) -> float:
        if not root_present_cols[col - i]:
            return 0.0
        src = last[0]
        out = within_log_trans[0, dom, src, I]
        last[0] = I
        return out

    # Intra-block forward over fragment states. A fragment continues
    # across a column boundary only if the within-domain alignment
    # pattern is unchanged, so the comparison runs over the edges inside
    # the profile and the presence of the profile's root. Edges leaving
    # the profile carry top-level deletions, not within-domain ones, and
    # do not enter.
    act_idx = np.flatnonzero(active)
    Fv = np.full(F, NEG_INF)
    prev_profile = None
    for col in range(i, j + 1):
        inc = singlet_increment(col) + branch_increment(col)
        prof = (bool(node_present[root_sig, col]),
                tuple(branch_types[act_idx, col].tolist()))
        if col == i:
            Fv = log_frag_wts[dom] + inc + log_emission[col, dom, :]
        else:
            same = (prof == prev_profile)
            nxt = np.full(F, NEG_INF)
            for g in range(F):
                terms = []
                for f in range(F):
                    if Fv[f] <= NEG_INF:
                        continue
                    if same:
                        terms.append(Fv[f] + log_ext[dom, f, g])
                    terms.append(Fv[f] + log_notext[dom, f] + inc
                                 + log_frag_wts[dom, g])
                if terms:
                    nxt[g] = _logsumexp_np(np.array(terms))
            Fv = nxt + log_emission[col, dom, :]
        prev_profile = prof

    # Close: every branch of the profile, and the singlet, run to E.
    close = within_log_trans[0, dom, last[0], E]
    for bi in range(1, n_b):
        if active[bi]:
            close += within_log_trans[bi, dom, last[bi], E]
    terms = Fv + log_notext[dom]
    if np.all(terms <= NEG_INF):
        return NEG_INF
    return float(_logsumexp_np(terms) + close)


# ---------------------------------------------------------------------------
# Forward / backward over blocks
# ---------------------------------------------------------------------------

def leafless_probability(topo: Topology, del_rate_top: float,
                         kappa_top: Optional[float] = None):
    """Bound the mass of the leafless fates this module omits, eq:tc-leafless.

    A top-level instance that reaches no leaf occupies no column, so the
    enumeration here, which only visits blocks spanning at least one
    column, drops those histories rather than eliminating them by the
    closure of eq:tc-nullelim. The omission is bounded without performing
    the closure. Let q_v be the probability that an instance present at v
    has no residue at any leaf at or below v. Then q_v = 0 at a leaf and
    otherwise q_v = prod_u [(1 - alpha_vu) + alpha_vu q_u] over the
    children u, with alpha_vu = exp(-mu_0 t_vu) the survival probability
    across that edge. One postorder sweep, O(|V|).

    The quantity collapses as leaves are added, since an instance must die
    on every lineage below its birth node: on the 32-leaf protein trees of
    the MSA annotation it does not exceed 5e-6.

    Args:
        topo: the tree indexing.
        del_rate_top: mu_0, the top-level deletion rate.
        kappa_top: lambda_0 / mu_0. Given, the returned bound is scaled by
            the expected number of top-level instances,
            kappa / (1 - kappa) * (1 + mu_0 * sum_u t_u). The second factor
            counts the instances inserted on the branches alongside those
            present at the root: an edge of length t contributes
            lambda_0 t / (1 - kappa) births, and lambda_0 = kappa mu_0.
            (Before December 2026 only the root term was counted, which
            understated the bound by that factor.)

    Returns:
        dict with `q_root`, `q_max` and, when kappa_top is given, `bound`,
        the omitted mass relative to the total, and `n_instances`, the
        expected instance count the bound is scaled by.
    """
    n = topo.n_nodes
    q = np.zeros(n, dtype=np.float64)
    time_of_child = {}
    for bi in range(1, topo.n_edges):
        time_of_child[int(topo.edge_child[bi])] = max(
            float(topo.edges[bi][2]), 0.0)
    for v in range(n - 1, -1, -1):          # children have larger indices
        kids = topo.children[v]
        if not kids:
            q[v] = 0.0
            continue
        prod = 1.0
        for u in kids:
            a = float(np.exp(-del_rate_top * time_of_child.get(int(u), 0.0)))
            prod *= (1.0 - a) + a * q[int(u)]
        q[v] = prod
    out = {'q_root': float(q[0]), 'q_max': float(q.max())}
    if kappa_top is not None and kappa_top < 1.0:
        t_total = float(sum(max(float(topo.edges[bi][2]), 0.0)
                            for bi in range(1, topo.n_edges)))
        n_inst = (kappa_top / (1.0 - kappa_top)
                  * (1.0 + del_rate_top * t_total))
        out['n_instances'] = float(n_inst)
        out['bound'] = float(n_inst * q.max())
    return out


@dataclass
class TopLevelResult:
    """Output of `toplevel_forward_backward`.

    Attributes:
        log_Z: log P(MSA | tree, model).
        class_posterior: (L, N) per-column posterior over domain class.
        birth_posterior: (L, n_nodes) per-column posterior over the birth
            node of the domain covering that column.
        n_profiles: number of presence profiles considered per block.
        n_carry_states: number of carry vectors the forward pass reached.
        leafless: `leafless_probability` for this tree, the bound on the
            mass of the omitted leafless fates. None when the top-level
            deletion rate was not supplied.
        occupancy: (L,) posterior mean fraction of tree nodes at which the
            column's domain is present. One means the domain survives
            everywhere; less means it has been lost in some lineages. The
            reference implementation leaves this None.
    """
    log_Z: float
    class_posterior: np.ndarray
    birth_posterior: np.ndarray
    n_profiles: int
    n_carry_states: int
    occupancy: Optional[np.ndarray] = None
    leafless: Optional[dict] = None


def toplevel_forward_backward(inputs: PartitionReconInputs,
                              model: PartitionReconModel,
                              ins_rate_top: float,
                              del_rate_top: float,
                              mode: str = 'dollo',
                              n_events: int = 1,
                              use_carry: bool = True,
                              max_block: Optional[int] = None,
                              birth_nodes: Optional[Sequence[int]] = None,
                              ) -> TopLevelResult:
    """Forward-backward over blocks with top-level indels.

    Args:
        inputs: tree, aligned leaf sequences and per-node presence.
        model: MixDom parameters. `model.kappa_top` is ignored; the top
            level is driven by `ins_rate_top` and `del_rate_top`.
        ins_rate_top, del_rate_top: lambda_0 and mu_0.
        mode: 'dollo' (one profile per block, eq:dollo-sigma) or
            'enumerate' (profiles with at most `n_events` top-level
            events).
        n_events: truncation level for mode='enumerate'.
        use_carry: track the exact per-branch wait-state bit.
        max_block: if set, only blocks of at most this many columns are
            allowed.
        birth_nodes: for mode='enumerate', restrict domain births to
            these nodes (see `select_birth_nodes`).

    Returns:
        TopLevelResult.
    """
    topo = build_topology(inputs)
    L = inputs.L
    N = model.n_dom
    node_present = node_presence_matrix(inputs, topo)
    branch_types = _compute_branch_types(topo.edges, inputs.presence, L)
    within = _build_log_trans_per_edge_tkf91(topo.edges, model)
    fels, _root_lp, _root_pres, class_ll, _c_root = \
        _precompute_felsenstein(inputs, model)
    log_emission = _compute_log_emission(model, fels, class_ll)
    log_ext = _safe_log(model.get_ext_matrix())
    log_frag_wts = _safe_log(model.get_frag_weights())
    log_notext = _safe_log(model.get_notext())
    top_trans = top_level_log_trans(topo, ins_rate_top, del_rate_top)

    if mode == 'dollo':
        profiles_for = lambda i, j: [dollo_profile(
            node_present[:, i:j + 1].any(axis=1), topo)]
        n_profiles = 1
    elif mode == 'enumerate':
        all_profiles = enumerate_profiles(topo, n_events, birth_nodes)
        profiles_for = lambda i, j: all_profiles
        n_profiles = len(all_profiles)
    else:
        raise ValueError(f'unknown mode {mode!r}')

    # Block likelihoods, keyed by (i, j, dom, profile bytes).
    cache: Dict[Tuple[int, int, int, bytes], float] = {}
    profile_cache: Dict[Tuple[int, int], List[np.ndarray]] = {}

    def block_profiles(i, j):
        key = (i, j)
        if key not in profile_cache:
            profile_cache[key] = profiles_for(i, j)
        return profile_cache[key]

    def G(i, j, dom, sigma):
        key = (i, j, dom, sigma.tobytes())
        if key not in cache:
            cache[key] = block_loglik_sigma(
                i, j, dom, sigma, topo, branch_types, node_present,
                within, log_emission, log_ext, log_frag_wts, log_notext)
        return cache[key]

    # Forward: F[l] maps carry -> log weight of columns 0..l-1 ending at l.
    Fwd: List[Dict[Tuple[int, ...], float]] = [dict() for _ in range(L + 1)]
    Fwd[0][empty_carry(topo)] = 0.0
    for l in range(1, L + 1):
        acc = Fwd[l]
        kmin = 0 if max_block is None else max(0, l - max_block)
        for k in range(kmin, l):
            if not Fwd[k]:
                continue
            for sigma in block_profiles(k, l - 1):
                if not sigma.any():
                    continue
                for dom in range(N):
                    g = G(k, l - 1, dom, sigma)
                    if g <= NEG_INF:
                        continue
                    w = g + np.log(model.dom_weights[dom])
                    for c, fv in Fwd[k].items():
                        tw, nc = top_level_block_logweight(
                            sigma, c, topo, top_trans, use_carry)
                        if tw <= NEG_INF:
                            continue
                        tot = fv + tw + w
                        acc[nc] = tot if nc not in acc else \
                            float(np.logaddexp(acc[nc], tot))

    terms = [v + top_level_close_logweight(c, topo, top_trans, use_carry)
             for c, v in Fwd[L].items()]
    log_Z = float(_logsumexp_np(np.array(terms))) if terms else NEG_INF

    # Backward: Bwd[l] maps carry -> log weight of columns l..L-1.
    Bwd: List[Dict[Tuple[int, ...], float]] = [dict() for _ in range(L + 1)]
    carries_at = [set(Fwd[l].keys()) for l in range(L + 1)]
    for c in carries_at[L]:
        Bwd[L][c] = top_level_close_logweight(c, topo, top_trans, use_carry)
    for k in range(L - 1, -1, -1):
        for c in carries_at[k]:
            tot = NEG_INF
            lmax = L if max_block is None else min(L, k + max_block)
            for l in range(k + 1, lmax + 1):
                for sigma in block_profiles(k, l - 1):
                    if not sigma.any():
                        continue
                    tw, nc = top_level_block_logweight(
                        sigma, c, topo, top_trans, use_carry)
                    if tw <= NEG_INF or nc not in Bwd[l]:
                        continue
                    for dom in range(N):
                        g = G(k, l - 1, dom, sigma)
                        if g <= NEG_INF:
                            continue
                        tot = float(np.logaddexp(
                            tot, tw + g + np.log(model.dom_weights[dom])
                            + Bwd[l][nc]))
            if tot > NEG_INF:
                Bwd[k][c] = tot

    # Posteriors: accumulate each block's weight onto the columns it covers.
    class_post = np.full((L, N), NEG_INF)
    birth_post = np.full((L, topo.n_nodes), NEG_INF)
    for k in range(L):
        if not Fwd[k]:
            continue
        lmax = L if max_block is None else min(L, k + max_block)
        for l in range(k + 1, lmax + 1):
            for sigma in block_profiles(k, l - 1):
                if not sigma.any():
                    continue
                rt = profile_root(sigma, topo)
                for dom in range(N):
                    g = G(k, l - 1, dom, sigma)
                    if g <= NEG_INF:
                        continue
                    w = g + np.log(model.dom_weights[dom])
                    tot = NEG_INF
                    for c, fv in Fwd[k].items():
                        tw, nc = top_level_block_logweight(
                            sigma, c, topo, top_trans, use_carry)
                        if tw <= NEG_INF or nc not in Bwd[l]:
                            continue
                        tot = float(np.logaddexp(tot, fv + tw + w
                                                 + Bwd[l][nc]))
                    if tot <= NEG_INF:
                        continue
                    for col in range(k, l):
                        class_post[col, dom] = np.logaddexp(
                            class_post[col, dom], tot)
                        birth_post[col, rt] = np.logaddexp(
                            birth_post[col, rt], tot)

    class_post = np.exp(class_post - log_Z)
    birth_post = np.exp(birth_post - log_Z)
    n_carry = len(set().union(*[set(d) for d in Fwd if d])) if any(Fwd) else 0
    return TopLevelResult(log_Z=log_Z, class_posterior=class_post,
                          birth_posterior=birth_post,
                          n_profiles=n_profiles, n_carry_states=n_carry,
                          leafless=leafless_probability(
                              topo, del_rate_top,
                              np.exp(top_trans[0][S, I])))

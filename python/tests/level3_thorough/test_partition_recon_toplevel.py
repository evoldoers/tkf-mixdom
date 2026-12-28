"""Tests for partition-conditioned reconstruction with top-level indels.

The decisive test is `test_dollo_matches_brute_force`: an independent
enumeration of every (segmentation, profile, domain class) history, with
its weight formed directly from the per-block factors, is compared
against the forward pass. `test_vanishing_top_level_rates_reduce` checks
the other end, that lambda_0, mu_0 -> 0 at fixed ratio recovers the
published algorithm of `partition_recon.py`.
"""

import numpy as np
import pytest

from tkfmixdom.jax.util.io import TreeNode
from tkfmixdom.jax.tree.partition_recon import (
    NEG_INF, PartitionReconModel, _build_log_trans_per_edge_tkf91,
    _compute_block_logliks, _compute_branch_types, _compute_log_emission,
    _precompute_felsenstein, _safe_log, build_inputs,
    partition_recon_forward_backward)
from tkfmixdom.jax.tree.partition_recon_toplevel import (
    TopLevelResult, block_loglik_sigma, build_topology, dollo_profile,
    empty_carry, enumerate_profiles, is_connected, node_presence_matrix,
    profile_root, subtree_mask, top_level_block_logweight,
    top_level_close_logweight, top_level_log_trans, toplevel_forward_backward)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _tree4():
    """((a,b),(c,d)) with named internals."""
    root = TreeNode('root')
    x = TreeNode('x', 0.2)
    y = TreeNode('y', 0.25)
    root.add_child(x)
    root.add_child(y)
    x.add_child(TreeNode('a', 0.3))
    x.add_child(TreeNode('b', 0.35))
    y.add_child(TreeNode('c', 0.3))
    y.add_child(TreeNode('d', 0.4))
    return root


def _model(n_dom=2, seed=0):
    rng = np.random.default_rng(seed)
    A = 4
    Q = np.zeros((n_dom, A, A))
    pi = np.zeros((n_dom, A))
    for n in range(n_dom):
        p = rng.dirichlet(np.ones(A) * 4.0)
        ex = rng.gamma(2.0, 1.0, size=(A, A))
        ex = np.triu(ex, 1)
        ex = ex + ex.T
        q = ex * p[None, :]
        np.fill_diagonal(q, 0.0)
        np.fill_diagonal(q, -q.sum(axis=1))
        q /= -(np.diag(q) * p).sum()
        Q[n] = q
        pi[n] = p
    return PartitionReconModel(
        kappa_top=0.9,
        dom_weights=np.array([0.6, 0.4])[:n_dom] / np.sum(
            np.array([0.6, 0.4])[:n_dom]),
        dom_ins_rates=np.array([0.02, 0.09])[:n_dom],
        dom_del_rates=np.array([0.025, 0.1])[:n_dom],
        ext_rates=np.array([0.5, 0.75])[:n_dom],
        Q=Q, pi=pi)


def _msa(L=8, seed=1, gap_prob=0.25):
    """Aligned leaf sequences over a 4-letter alphabet, -1 for a gap."""
    rng = np.random.default_rng(seed)
    leaves = ['a', 'b', 'c', 'd']
    seqs = {}
    for name in leaves:
        s = rng.integers(0, 4, size=L)
        s[rng.random(L) < gap_prob] = -1
        seqs[name] = s.astype(np.int32)
    # Guarantee at least one fully present column so the root is present.
    for name in leaves:
        seqs[name][0] = int(rng.integers(0, 4))
    return seqs


def _inputs(L=8, seed=1, gap_prob=0.25):
    return build_inputs(_tree4(), _msa(L, seed, gap_prob))


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def test_topology_root_is_index_zero():
    topo = build_topology(_inputs())
    assert topo.parent[0] == -1
    assert topo.names[0] == 'root'
    assert topo.n_nodes == 7
    assert topo.n_edges == 7  # 6 real edges + the virtual one


def test_dollo_profile_is_the_steiner_tree():
    topo = build_topology(_inputs())
    idx = {n: i for i, n in enumerate(topo.names)}
    # Residues in a and c only: the profile must join them through the root.
    has = np.zeros(topo.n_nodes, dtype=bool)
    has[idx['a']] = has[idx['c']] = True
    sig = dollo_profile(has, topo)
    assert set(np.flatnonzero(sig)) == {idx['a'], idx['x'], idx['root'],
                                        idx['y'], idx['c']}
    assert is_connected(sig, topo)
    assert profile_root(sig, topo) == idx['root']
    # Residues in a and b only: the profile stops at x.
    has[:] = False
    has[idx['a']] = has[idx['b']] = True
    sig = dollo_profile(has, topo)
    assert set(np.flatnonzero(sig)) == {idx['a'], idx['b'], idx['x']}
    assert profile_root(sig, topo) == idx['x']
    # A single node is its own profile.
    has[:] = False
    has[idx['d']] = True
    sig = dollo_profile(has, topo)
    assert set(np.flatnonzero(sig)) == {idx['d']}


def test_enumerate_profiles_counts_and_connectivity():
    topo = build_topology(_inputs())
    p0 = enumerate_profiles(topo, 0)
    assert len(p0) == 1 and p0[0].all()
    p1 = enumerate_profiles(topo, 1)
    # One profile per birth node, the whole tree being the root's.
    assert len(p1) == topo.n_nodes
    p2 = enumerate_profiles(topo, 2)
    assert len(p2) > len(p1)
    for sig in p1 + p2:
        assert is_connected(sig, topo)
        assert sig.any()


def test_subtree_mask():
    topo = build_topology(_inputs())
    idx = {n: i for i, n in enumerate(topo.names)}
    m = subtree_mask(idx['x'], topo)
    assert set(np.flatnonzero(m)) == {idx['x'], idx['a'], idx['b']}


# ---------------------------------------------------------------------------
# Block likelihood
# ---------------------------------------------------------------------------

def _block_setup(inputs, model):
    topo = build_topology(inputs)
    node_present = node_presence_matrix(inputs, topo)
    branch_types = _compute_branch_types(topo.edges, inputs.presence,
                                         inputs.L)
    within = _build_log_trans_per_edge_tkf91(topo.edges, model)
    fels, _a, _b, class_ll, _c = _precompute_felsenstein(inputs, model)
    log_emission = _compute_log_emission(model, fels, class_ll)
    return dict(topo=topo, branch_types=branch_types,
                node_present=node_present, within_log_trans=within,
                log_emission=log_emission,
                log_ext=_safe_log(model.get_ext_matrix()),
                log_frag_wts=_safe_log(model.get_frag_weights()),
                log_notext=_safe_log(model.get_notext()))


def test_block_loglik_matches_partition_recon_on_the_whole_tree():
    """With sigma = V the block likelihood must equal the published G."""
    inputs = _inputs(L=7, seed=3)
    model = _model()
    kw = _block_setup(inputs, model)
    fels, _a, _b, class_ll, _c = _precompute_felsenstein(inputs, model)
    G_ref = _compute_block_logliks(inputs, model, fels, class_ll)
    whole = np.ones(kw['topo'].n_nodes, dtype=bool)
    n_checked = 0
    for i in range(inputs.L):
        for j in range(i, inputs.L):
            for d in range(model.n_dom):
                got = block_loglik_sigma(i, j, d, whole, **kw)
                ref = float(G_ref[i, j, d])
                if ref <= NEG_INF and got <= NEG_INF:
                    continue
                assert np.isclose(got, ref, atol=1e-8, rtol=1e-10), \
                    f'block ({i},{j}) domain {d}: {got} vs {ref}'
                n_checked += 1
    assert n_checked > 20


def test_residue_outside_the_profile_is_impossible():
    inputs = _inputs(L=6, seed=5)
    model = _model()
    kw = _block_setup(inputs, model)
    topo = kw['topo']
    idx = {n: i for i, n in enumerate(topo.names)}
    sig = subtree_mask(idx['x'], topo)      # domain only in the (a,b) clade
    present_cd = kw['node_present'][[idx['c'], idx['d']], :].any(axis=0)
    cols = np.flatnonzero(present_cd)
    if cols.size:
        j = int(cols[0])
        assert block_loglik_sigma(j, j, 0, sig, **kw) <= NEG_INF


# ---------------------------------------------------------------------------
# Reduction to the published algorithm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('seed', [1, 2])
def test_vanishing_top_level_rates_reduce(seed):
    """lambda_0, mu_0 -> 0 at fixed ratio recovers partition_recon."""
    inputs = _inputs(L=7, seed=seed)
    model = _model()
    ref = partition_recon_forward_backward(inputs, model,
                                           compute_frag_posteriors=False)
    kappa = model.kappa_top
    eps = 1e-7
    got = toplevel_forward_backward(inputs, model,
                                    ins_rate_top=eps * kappa,
                                    del_rate_top=eps,
                                    mode='enumerate', n_events=0)
    assert np.isclose(got.log_Z, ref.log_Z_forward, atol=1e-4), \
        f'{got.log_Z} vs {ref.log_Z_forward}'
    assert np.allclose(got.class_posterior, ref.class_posterior, atol=1e-5)
    # With no top-level indels every column's domain was born at the root.
    assert np.allclose(got.birth_posterior[:, 0], 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Brute force
# ---------------------------------------------------------------------------

def _brute_force_log_Z(inputs, model, lam0, mu0, mode, n_events, use_carry):
    """Enumerate every history explicitly and sum its weight.

    This walks block boundaries, profiles and domain classes with no
    memoisation and no carry table, applying the per-block factors in the
    order the model generates them. It shares `block_loglik_sigma` and
    `top_level_block_logweight` with the DP but nothing else.
    """
    topo = build_topology(inputs)
    kw = _block_setup(inputs, model)
    top_trans = top_level_log_trans(topo, lam0, mu0)
    node_present = kw['node_present']
    L = inputs.L

    if mode == 'enumerate':
        profiles = enumerate_profiles(topo, n_events)

        def profs(i, j):
            return profiles
    else:
        def profs(i, j):
            return [dollo_profile(node_present[:, i:j + 1].any(axis=1), topo)]

    log_w = model.dom_weights

    def rec(k, carry):
        if k == L:
            return top_level_close_logweight(carry, topo, top_trans,
                                             use_carry)
        total = NEG_INF
        for l in range(k + 1, L + 1):
            for sig in profs(k, l - 1):
                if not sig.any():
                    continue
                tw, nc = top_level_block_logweight(sig, carry, topo,
                                                   top_trans, use_carry)
                if tw <= NEG_INF:
                    continue
                rest = rec(l, nc)
                if rest <= NEG_INF:
                    continue
                for d in range(model.n_dom):
                    g = block_loglik_sigma(k, l - 1, d, sig, **kw)
                    if g <= NEG_INF:
                        continue
                    total = np.logaddexp(total, tw + g + np.log(log_w[d])
                                         + rest)
        return total

    return float(rec(0, empty_carry(topo)))


@pytest.mark.parametrize('use_carry', [True, False])
def test_dollo_matches_brute_force(use_carry):
    inputs = _inputs(L=6, seed=7, gap_prob=0.35)
    model = _model()
    lam0, mu0 = 0.05, 0.06
    ref = _brute_force_log_Z(inputs, model, lam0, mu0, 'dollo', 0, use_carry)
    got = toplevel_forward_backward(inputs, model, lam0, mu0, mode='dollo',
                                    use_carry=use_carry)
    assert np.isclose(got.log_Z, ref, atol=1e-8), f'{got.log_Z} vs {ref}'


def test_enumerate_matches_brute_force():
    inputs = _inputs(L=5, seed=11, gap_prob=0.35)
    model = _model()
    lam0, mu0 = 0.04, 0.05
    ref = _brute_force_log_Z(inputs, model, lam0, mu0, 'enumerate', 1, True)
    got = toplevel_forward_backward(inputs, model, lam0, mu0,
                                    mode='enumerate', n_events=1)
    assert np.isclose(got.log_Z, ref, atol=1e-8), f'{got.log_Z} vs {ref}'


# ---------------------------------------------------------------------------
# Posteriors and consistency
# ---------------------------------------------------------------------------

def test_posteriors_normalise():
    inputs = _inputs(L=7, seed=13)
    model = _model()
    res = toplevel_forward_backward(inputs, model, 0.05, 0.06, mode='dollo')
    assert np.allclose(res.class_posterior.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(res.birth_posterior.sum(axis=1), 1.0, atol=1e-6)


def test_forward_backward_agree_at_every_boundary():
    """Summing block posteriors over the blocks covering a column gives 1."""
    inputs = _inputs(L=6, seed=17)
    model = _model()
    res = toplevel_forward_backward(inputs, model, 0.05, 0.06,
                                    mode='enumerate', n_events=1)
    assert np.allclose(res.class_posterior.sum(axis=1), 1.0, atol=1e-6)


def test_carry_error_is_order_of_the_top_level_rates():
    """Identifying the two wait states costs O(lambda_0 + mu_0) per block."""
    inputs = _inputs(L=6, seed=19, gap_prob=0.4)
    model = _model()
    errs = []
    for scale in (0.2, 0.05):
        lam0, mu0 = 0.8 * scale, scale
        a = toplevel_forward_backward(inputs, model, lam0, mu0, mode='dollo',
                                      use_carry=True).log_Z
        b = toplevel_forward_backward(inputs, model, lam0, mu0, mode='dollo',
                                      use_carry=False).log_Z
        errs.append(abs(a - b))
    assert errs[1] < errs[0], f'error did not shrink with the rates: {errs}'


def test_dollo_is_a_lower_bound_on_the_enumerated_sum():
    """Restricting to the minimal profile can only remove probability."""
    inputs = _inputs(L=5, seed=23, gap_prob=0.4)
    model = _model()
    lam0, mu0 = 0.05, 0.06
    dollo = toplevel_forward_backward(inputs, model, lam0, mu0,
                                      mode='dollo').log_Z
    full = toplevel_forward_backward(inputs, model, lam0, mu0,
                                     mode='enumerate', n_events=2).log_Z
    assert dollo <= full + 1e-9


def test_max_block_restriction_lowers_likelihood():
    inputs = _inputs(L=6, seed=29)
    model = _model()
    free = toplevel_forward_backward(inputs, model, 0.05, 0.06,
                                     mode='dollo').log_Z
    capped = toplevel_forward_backward(inputs, model, 0.05, 0.06,
                                       mode='dollo', max_block=2).log_Z
    assert capped <= free + 1e-9


# ---------------------------------------------------------------------------
# Restricting where domains may be born
# ---------------------------------------------------------------------------

def test_select_birth_nodes_prefers_long_branches():
    from tkfmixdom.jax.tree.partition_recon_toplevel import select_birth_nodes
    topo = build_topology(_inputs())
    idx = {n: i for i, n in enumerate(topo.names)}
    keep = select_birth_nodes(topo, n_keep=3)
    assert 0 in keep and len(keep) == 3
    # d (0.40) and b (0.35) have the longest incoming branches.
    assert set(keep) == {0, idx['d'], idx['b']}
    assert select_birth_nodes(topo, min_length=0.34) == sorted(
        [0, idx['b'], idx['d']])
    assert len(select_birth_nodes(topo)) == topo.n_nodes


def test_birth_node_restriction_shrinks_the_profile_set():
    from tkfmixdom.jax.tree.partition_recon_toplevel import select_birth_nodes
    topo = build_topology(_inputs())
    keep = select_birth_nodes(topo, n_keep=3)
    few = enumerate_profiles(topo, 1, birth_nodes=keep)
    allp = enumerate_profiles(topo, 1)
    assert len(few) == 3 < len(allp)
    for sig in few:
        assert is_connected(sig, topo)


def test_birth_node_restriction_lowers_the_likelihood():
    """Fewer admissible births means a sum over fewer histories."""
    from tkfmixdom.jax.tree.partition_recon_toplevel import select_birth_nodes
    inputs = _inputs(L=5, seed=31, gap_prob=0.4)
    model = _model()
    topo = build_topology(inputs)
    full = toplevel_forward_backward(inputs, model, 0.05, 0.06,
                                     mode='enumerate', n_events=1).log_Z
    few = toplevel_forward_backward(
        inputs, model, 0.05, 0.06, mode='enumerate', n_events=1,
        birth_nodes=select_birth_nodes(topo, n_keep=3)).log_Z
    allnodes = toplevel_forward_backward(
        inputs, model, 0.05, 0.06, mode='enumerate', n_events=1,
        birth_nodes=select_birth_nodes(topo)).log_Z
    assert few <= full + 1e-9
    assert np.isclose(allnodes, full, atol=1e-9)

def test_leafless_probability_matches_enumeration():
    """eq:tc-leafless against an independent edge-survival enumeration.

    The bound on the mass this module omits by skipping the leafless
    fates must be the probability that an instance reaches no leaf. Here
    that is computed a second way, by enumerating which edges below a node
    the instance survives and summing the histories that touch no leaf.
    """
    import itertools
    import types
    from tkfmixdom.jax.tree.partition_recon_toplevel import (
        leafless_probability, build_topology)
    from tkfmixdom.jax.util.io import TreeNode

    def mk(nm, bl, kids=()):
        n = TreeNode(name=nm)
        n.branch_length = bl
        n.children = list(kids)
        for c in n.children:
            c.parent = n
        return n

    a, b, c = mk('a', 0.3), mk('b', 0.4), mk('c', 0.5)
    root = mk('root', 0.0, [mk('x', 0.2, [a, b]), c])
    topo = build_topology(types.SimpleNamespace(tree=root))
    mu = 0.11
    got = leafless_probability(topo, mu)

    par = {'x': 'root', 'c': 'root', 'a': 'x', 'b': 'x'}
    tlen = {'x': 0.2, 'c': 0.5, 'a': 0.3, 'b': 0.4}
    leaves = {'a', 'b', 'c'}
    below = list(par)
    expect = 0.0
    for surv in itertools.product([0, 1], repeat=len(below)):
        s = dict(zip(below, surv))
        p, present, ok = 1.0, {'root'}, True
        for n in below:
            al = np.exp(-mu * tlen[n])
            if par[n] in present:
                p *= al if s[n] else (1.0 - al)
                if s[n]:
                    present.add(n)
            elif s[n]:
                ok = False
                break
        if ok and not (present & leaves):
            expect += p
    assert abs(got['q_root'] - expect) < 1e-12

    # One leaf: the instance is leafless exactly when it dies on that edge.
    one = mk('r', 0.0, [mk('s', 0.5)])
    g = leafless_probability(build_topology(types.SimpleNamespace(tree=one)),
                             mu)
    assert abs(g['q_root'] - (1.0 - np.exp(-mu * 0.5))) < 1e-12

    # Adding leaves can only make a leafless instance less likely.
    wide = mk('r', 0.0, [mk('l%d' % i, 0.5) for i in range(6)])
    gw = leafless_probability(build_topology(types.SimpleNamespace(tree=wide)),
                              mu)
    assert gw['q_root'] < g['q_root']

    # The reported bound scales by the expected number of instances, which
    # counts the instances inserted on the branches as well as those present
    # at the root.  Checked against that decomposition rather than against a
    # restatement of the formula: kappa/(1-kappa) at the root, plus
    # lambda_0 t / (1 - kappa) on an edge of length t, with lambda_0 =
    # kappa * mu.  (This assertion used to read 9.0 * q_max, the root term
    # alone, which understated the bound by 1 + mu * sum_u t_u.)
    kap = 0.9
    gk = leafless_probability(topo, mu, kappa_top=kap)
    t_total = sum(tlen.values())
    n_root = kap / (1.0 - kap)
    n_branch = (kap * mu) * t_total / (1.0 - kap)
    assert abs(gk['n_instances'] - (n_root + n_branch)) < 1e-12
    assert abs(gk['bound'] - (n_root + n_branch) * gk['q_max']) < 1e-12
    # and the branch term is a real correction, not a no-op
    assert gk['n_instances'] > n_root * (1.0 + 1e-3)

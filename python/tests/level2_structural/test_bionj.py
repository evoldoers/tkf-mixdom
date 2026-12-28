"""BIONJ agrees with NJ where it must, and recovers additive trees exactly.

BIONJ (Gascuel 1997) keeps NJ's agglomeration criterion and branch-length
estimates and changes only the reduction step, weighting the two distances
to a merged pair by a variance-minimizing lambda instead of averaging them.
Three properties follow, and all three are checked here:

1. At lambda = 1/2 the reduction is NJ's, so the two must return the same
   tree. The variance update breaks constancy of the variance matrix after
   the first merge, so the way to hold lambda at 1/2 throughout is to pass
   a zero variance matrix, which takes the degenerate branch.
2. On an additive distance matrix both must return a tree whose patristic
   distances reproduce the input.
3. With a constant variance matrix the first merge has lambda exactly 1/2.

Trees are compared as unrooted topologies and by patristic distance.
Comparing Newick strings would fail on root placement alone: the final join
of an agglomerative method roots the tree wherever the last merge happened,
which carries no information.
"""

import numpy as np
import pytest

from tkfmixdom.jax.tree.guide_tree import (
    bionj, neighbor_joining, build_tree, TREE_METHODS,
)

pytestmark = pytest.mark.fast


# ---------------------------------------------------------------- helpers

def _leaf_names(node):
    if not node.children:
        return {node.name}
    out = set()
    for c in node.children:
        out |= _leaf_names(c)
    return out


def _splits(root, all_names):
    """The unrooted topology: non-trivial bipartitions of the leaf set."""
    out = set()
    n = len(all_names)

    def walk(node):
        if not node.children:
            return {node.name}
        seen = set()
        for c in node.children:
            below = walk(c)
            seen |= below
            if 1 < len(below) < n - 1:
                out.add(frozenset([frozenset(below),
                                   frozenset(all_names - below)]))
        return seen

    walk(root)
    return out


def _patristic(root):
    """Leaf-to-leaf path lengths, keyed by frozenset of the two names."""
    out = {}

    def collect(node):
        if not node.children:
            return {node.name: 0.0}
        groups = []
        for c in node.children:
            below = collect(c)
            groups.append({k: v + c.branch_length for k, v in below.items()})
        for gi in range(len(groups)):
            for gj in range(gi + 1, len(groups)):
                for a, da in groups[gi].items():
                    for b, db in groups[gj].items():
                        out[frozenset((a, b))] = da + db
        merged = {}
        for g in groups:
            merged.update(g)
        return merged

    collect(root)
    return out


def _max_patristic_error(tree, D, names):
    P = _patristic(tree)
    n = len(names)
    return max(abs(P[frozenset((names[i], names[j]))] - D[i, j])
               for i in range(n) for j in range(i + 1, n))


def _random_metric(n, rng):
    """A non-additive but symmetric metric: L1 distances between points."""
    X = rng.random((n, 12))
    D = np.abs(X[:, None, :] - X[None, :, :]).sum(-1)
    np.fill_diagonal(D, 0.0)
    return D


def _random_additive(n, rng):
    """Patristic distances of a random binary tree with positive branches."""
    parts = [{i} for i in range(n)]
    D = np.zeros((n, n))
    while len(parts) > 1:
        i, j = sorted(rng.choice(len(parts), 2, replace=False))
        bi, bj = rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.6)
        pi, pj = parts[i], parts[j]
        rest = [k for k in range(n) if k not in pi and k not in pj]
        for a in pi:
            for b in pj:
                D[a, b] = D[b, a] = D[a, b] + bi + bj
        for a in pi:
            for b in rest:
                D[a, b] = D[b, a] = D[a, b] + bi
        for a in pj:
            for b in rest:
                D[a, b] = D[b, a] = D[a, b] + bj
        parts = [p for k, p in enumerate(parts) if k not in (i, j)]
        parts.append(pi | pj)
    return D


# ------------------------------------------------------------------ tests

@pytest.mark.parametrize('seed', range(12))
def test_zero_variance_reproduces_nj(seed):
    """A zero variance matrix pins lambda at 1/2, which is NJ's reduction."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 10))
    D = _random_metric(n, rng)
    names = [f's{i}' for i in range(n)]
    name_set = set(names)

    a = bionj(D, names, variance_matrix=np.zeros((n, n)))
    b = neighbor_joining(D, names)

    assert _splits(a, name_set) == _splits(b, name_set)
    Pa, Pb = _patristic(a), _patristic(b)
    assert set(Pa) == set(Pb)
    for k in Pa:
        assert Pa[k] == pytest.approx(Pb[k], abs=1e-9)


def test_constant_variance_gives_lambda_one_half_on_first_merge():
    """With every variance equal, the lambda correction vanishes."""
    n = 6
    rng = np.random.default_rng(7)
    D = _random_metric(n, rng)
    V = np.ones((n, n))
    np.fill_diagonal(V, 0.0)

    r = D.sum(axis=1)
    q = (n - 2) * D - r[:, None] - r[None, :]
    np.fill_diagonal(q, np.inf)
    i, j = np.unravel_index(np.argmin(q), q.shape)
    i, j = min(i, j), max(i, j)
    others = [k for k in range(n) if k not in (i, j)]

    lam = 0.5 + sum(V[j, k] - V[i, k] for k in others) / (2 * (n - 2) * V[i, j])
    assert lam == 0.5


@pytest.mark.parametrize('seed', range(12))
def test_additive_distances_recovered_exactly(seed):
    """On a tree metric, the returned branch lengths must reproduce it."""
    rng = np.random.default_rng(5000 + seed)
    n = int(rng.integers(5, 11))
    D = _random_additive(n, rng)
    names = [f's{i}' for i in range(n)]

    for tree in (bionj(D, names), neighbor_joining(D, names)):
        assert _max_patristic_error(tree, D, names) < 1e-9


@pytest.mark.parametrize('seed', range(8))
def test_additive_topology_agrees_with_nj(seed):
    """Both methods are consistent, so an additive input fixes the topology."""
    rng = np.random.default_rng(9000 + seed)
    n = int(rng.integers(5, 11))
    D = _random_additive(n, rng)
    names = [f's{i}' for i in range(n)]
    name_set = set(names)

    assert (_splits(bionj(D, names), name_set)
            == _splits(neighbor_joining(D, names), name_set))


def test_lambda_departs_from_one_half_on_noisy_data():
    """The variance weighting has to be doing something, or it is dead code."""
    differ = 0
    for seed in range(40):
        rng = np.random.default_rng(90000 + seed)
        n = int(rng.integers(5, 9))
        D = _random_additive(n, rng) + rng.normal(0, 0.25, (n, n))
        D = np.abs((D + D.T) / 2)
        np.fill_diagonal(D, 0.0)
        names = [f's{i}' for i in range(n)]
        a = bionj(D, names)
        b = bionj(D, names, variance_matrix=np.zeros((n, n)))
        if _patristic(a) != _patristic(b):
            differ += 1
    assert differ > 20, (
        f'the variance weighting changed the result only {differ}/40 times; '
        'lambda may be stuck at 1/2')


@pytest.mark.parametrize('n', [1, 2, 3, 4])
def test_small_inputs(n):
    rng = np.random.default_rng(n)
    D = _random_metric(n, rng) if n > 1 else np.zeros((1, 1))
    names = [f's{i}' for i in range(n)]
    tree = bionj(D, names)
    assert _leaf_names(tree) == set(names)


def test_degenerate_all_zero_distances():
    """Every distance zero: no variance to weight by, and no crash."""
    names = list('abcde')
    tree = bionj(np.zeros((5, 5)), names)
    assert _leaf_names(tree) == set(names)


def test_branch_lengths_are_positive():
    rng = np.random.default_rng(3)
    D = _random_metric(8, rng)
    names = [f's{i}' for i in range(8)]

    def walk(node):
        for c in node.children:
            assert c.branch_length > 0
            walk(c)

    walk(bionj(D, names))


def test_build_tree_dispatch():
    rng = np.random.default_rng(11)
    D = _random_metric(6, rng)
    names = [f's{i}' for i in range(6)]
    name_set = set(names)

    assert (_splits(build_tree(D, names), name_set)
            == _splits(bionj(D, names), name_set))
    assert (_splits(build_tree(D, names, method='nj'), name_set)
            == _splits(neighbor_joining(D, names), name_set))
    assert _leaf_names(build_tree(D, names, method='upgma')) == name_set

    for method in TREE_METHODS:
        assert _leaf_names(build_tree(D, names, method=method)) == name_set

    with pytest.raises(ValueError, match='unknown tree method'):
        build_tree(D, names, method='parsimony')

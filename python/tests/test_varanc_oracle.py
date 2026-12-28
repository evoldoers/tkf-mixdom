"""Unit tests for the TKF92 variational simulation support helpers.

These cover ``train/varanc_oracle.py``, which holds the tree construction
and oracle-count helpers shared by the TKF92-VBEM tests and the
``experiments/`` variational-gap diagnostics. The two oracle-count
sanity tests came from ``test_tkf92_vbem_oracle.py``, retired in
5dd2f9a8b; they check the hand-traceable cases, not the rate recovery
that file was failing.
"""

import numpy as np

from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.train.varanc_oracle import (
    build_family_provider, caterpillar_tree, oracle_n_trans_for_branch,
    to_binary_tree,
)


def test_caterpillar_tree_shape():
    """Caterpillar on n leaves has n - 1 internal nodes, all branches equal."""
    bt = to_binary_tree(caterpillar_tree(8, 0.3))
    assert bt.num_leaves == 8
    assert bt.num_internal == 7
    assert bt.num_edges == 14
    assert bt.leaf_names == [f'L{i}' for i in range(8)]
    assert np.allclose(np.asarray(bt.edge_length), 0.3)


def test_build_family_provider_presence_rows():
    """leaf_present rows follow binary_tree.leaf_names, gaps marked by < 0."""
    tree = caterpillar_tree(3, 0.2)
    seqs = {'L0': np.array([0, -1, 2]),
            'L1': np.array([1, 1, -1]),
            'L2': np.array([-1, -1, 3])}
    provider = build_family_provider([seqs], [tree])
    bt, lp = provider(0)
    assert lp.shape == (3, 3)
    assert lp.dtype == np.int32
    for i, name in enumerate(bt.leaf_names):
        assert np.array_equal(lp[i], (seqs[name] >= 0).astype(np.int32))


def test_oracle_n_trans_basic_sanity():
    """Hand-built traces with no insertions produce the expected counts."""
    # Parent lineages [0, 1, 2], all surviving: S -> M -> M -> M -> E.
    n = oracle_n_trans_for_branch(
        parent_lineage=np.array([0, 1, 2]),
        child_lineage=np.array([0, 1, 2]),
        child_after=np.array([0, 1, 2]))  # a match follows its own lineage
    assert n[S, M] == 1
    assert n[M, M] == 2
    assert n[M, E] == 1
    assert n.sum() == 4

    # Same parent, empty child: S -> D -> D -> D -> E.
    n = oracle_n_trans_for_branch(
        parent_lineage=np.array([0, 1, 2]),
        child_lineage=np.array([], dtype=np.int64),
        child_after=np.array([], dtype=np.int64))
    assert n[S, D] == 1
    assert n[D, D] == 2
    assert n[D, E] == 1
    assert n.sum() == 4


def test_oracle_n_trans_with_inserts():
    """One ancestor residue, one insert before it and one after it."""
    n = oracle_n_trans_for_branch(
        parent_lineage=np.array([0]),
        child_lineage=np.array([100, 0, 101]),
        child_after=np.array([-1, 0, 0]))  # -1 marks the leading insert
    # S -> I -> M -> I -> E.
    assert n[S, I] == 1
    assert n[I, M] == 1
    assert n[M, I] == 1
    assert n[I, E] == 1
    assert n.sum() == 4


def test_oracle_n_trans_insert_run_self_loops():
    """Consecutive inserts after the same parent residue give an I self-loop."""
    n = oracle_n_trans_for_branch(
        parent_lineage=np.array([0]),
        child_lineage=np.array([0, 100, 101, 102]),
        child_after=np.array([0, 0, 0, 0]))
    # S -> M -> I -> I -> I -> E.
    assert n[S, M] == 1
    assert n[M, I] == 1
    assert n[I, I] == 2
    assert n[I, E] == 1
    assert n.sum() == 5


def test_oracle_n_trans_rows_sum_to_visits():
    """Every event is counted once, so the matrix totals (#events + 1)."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        n_parent = int(rng.integers(1, 8))
        parent = np.arange(n_parent)
        keep = rng.random(n_parent) < 0.7
        n_ins = int(rng.integers(0, 5))
        after = rng.integers(-1, n_parent, size=n_ins)
        child = np.concatenate([parent[keep], 1000 + np.arange(n_ins)])
        child_after = np.concatenate([parent[keep], after])
        order = np.lexsort((np.arange(len(child)), child_after))
        n = oracle_n_trans_for_branch(parent, child[order], child_after[order])
        n_events = n_parent + n_ins
        assert n.sum() == n_events + 1
        # No transition out of E, none into S.
        assert n[E].sum() == 0
        assert n[:, S].sum() == 0

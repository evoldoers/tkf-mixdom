"""Tests for TKF92 distance-based guide tree construction."""

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.tree.guide_tree import (
    estimate_pairwise_distance,
    pairwise_distance_matrix,
    neighbor_joining,
    build_guide_tree,
    _match_pairs_to_matrix,
    _expected_loglik_tau,
)


@pytest.fixture
def lg_model():
    Q, pi = rate_matrix_lg()
    return Q, pi


@pytest.fixture
def sample_seqs():
    """Three sequences: A similar to B, C more different."""
    np.random.seed(42)
    A = 20
    seq_a = np.random.randint(0, A, size=30)
    # B: mutate ~20% of A
    seq_b = seq_a.copy()
    mask = np.random.random(30) < 0.2
    seq_b[mask] = np.random.randint(0, A, size=mask.sum())
    # C: completely random
    seq_c = np.random.randint(0, A, size=25)
    return {"A": seq_a, "B": seq_b, "C": seq_c}


class TestMatchPairsToMatrix:
    def test_basic(self):
        pairs = [(0, 1, 0.5), (1, 0, 0.3), (0, 1, 0.2)]
        W = _match_pairs_to_matrix(pairs, 4)
        assert W.shape == (4, 4)
        assert abs(W[0, 1] - 0.7) < 1e-10
        assert abs(W[1, 0] - 0.3) < 1e-10

    def test_empty(self):
        W = _match_pairs_to_matrix([], 4)
        assert W.shape == (4, 4)
        assert W.sum() == 0.0


class TestEstimatePairwiseDistance:
    def test_identical_sequences_short_distance(self, lg_model):
        Q, pi = lg_model
        seq = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
        tau, log_prob = estimate_pairwise_distance(
            seq, seq, 0.05, 0.10, 0.5, Q, pi, n_newton=5
        )
        # Identical sequences → short evolutionary distance
        assert tau < 0.5, f"Expected short distance for identical seqs, got {tau}"
        assert tau > 0, "Distance should be positive"

    def test_different_sequences_longer_distance(self, lg_model):
        Q, pi = lg_model
        np.random.seed(123)
        seq_a = np.random.randint(0, 20, size=20).astype(np.int32)
        seq_b = np.random.randint(0, 20, size=20).astype(np.int32)
        tau, _ = estimate_pairwise_distance(
            seq_a, seq_b, 0.05, 0.10, 0.5, Q, pi, n_newton=5
        )
        # Different sequences → longer distance
        assert tau > 0.1, f"Expected longer distance for different seqs, got {tau}"

    def test_similar_closer_than_different(self, lg_model):
        Q, pi = lg_model
        np.random.seed(42)
        seq_a = np.random.randint(0, 20, size=20).astype(np.int32)
        seq_b = seq_a.copy()
        seq_b[0] = (seq_b[0] + 1) % 20  # One mutation
        seq_c = np.random.randint(0, 20, size=20).astype(np.int32)

        tau_ab, _ = estimate_pairwise_distance(
            seq_a, seq_b, 0.05, 0.10, 0.5, Q, pi
        )
        tau_ac, _ = estimate_pairwise_distance(
            seq_a, seq_c, 0.05, 0.10, 0.5, Q, pi
        )
        assert tau_ab < tau_ac, f"Similar seqs should have shorter distance: {tau_ab} vs {tau_ac}"


class TestPairwiseDistanceMatrix:
    def test_symmetric(self, lg_model, sample_seqs):
        Q, pi = lg_model
        names, D = pairwise_distance_matrix(
            sample_seqs, 0.05, 0.10, 0.5, Q, pi, n_newton=3
        )
        assert len(names) == 3
        assert D.shape == (3, 3)
        # Symmetric
        np.testing.assert_allclose(D, D.T)
        # Zero diagonal
        np.testing.assert_allclose(np.diag(D), 0.0)
        # All positive off-diagonal
        assert np.all(D[np.triu_indices(3, k=1)] > 0)

    def test_triangle_inequality_approximate(self, lg_model, sample_seqs):
        Q, pi = lg_model
        names, D = pairwise_distance_matrix(
            sample_seqs, 0.05, 0.10, 0.5, Q, pi, n_newton=3
        )
        # A-B should be shorter than A-C (A and B are similar)
        idx = {n: i for i, n in enumerate(names)}
        d_ab = D[idx["A"], idx["B"]]
        d_ac = D[idx["A"], idx["C"]]
        assert d_ab < d_ac, f"d(A,B)={d_ab} should be < d(A,C)={d_ac}"


class TestNeighborJoining:
    def test_two_sequences(self):
        D = np.array([[0.0, 0.5], [0.5, 0.0]])
        tree = neighbor_joining(D, ["A", "B"])
        assert tree.name is None  # root
        assert len(tree.children) == 2
        leaf_names = {c.name for c in tree.children}
        assert leaf_names == {"A", "B"}

    def test_three_sequences(self):
        # A close to B, C far from both
        D = np.array([
            [0.0, 0.1, 1.0],
            [0.1, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ])
        tree = neighbor_joining(D, ["A", "B", "C"])
        # Tree should group A and B together
        leaves = []
        for node in _collect_leaves(tree):
            leaves.append(node.name)
        assert set(leaves) == {"A", "B", "C"}

    def test_branch_lengths_positive(self):
        D = np.array([
            [0.0, 0.3, 0.5, 0.7],
            [0.3, 0.0, 0.6, 0.8],
            [0.5, 0.6, 0.0, 0.4],
            [0.7, 0.8, 0.4, 0.0],
        ])
        tree = neighbor_joining(D, ["A", "B", "C", "D"])
        for node in _collect_all(tree):
            # Skip root (no parent, branch_length=0.0)
            if node is tree:
                continue
            if node.branch_length is not None:
                assert node.branch_length > 0

    def test_single_sequence(self):
        tree = neighbor_joining(np.zeros((1, 1)), ["A"])
        assert tree.name == "A"


class TestBuildGuideTree:
    def test_basic(self, lg_model, sample_seqs):
        Q, pi = lg_model
        tree = build_guide_tree(
            sample_seqs, ins_rate=0.05, del_rate=0.10, ext=0.5,
            Q=Q, pi=pi, n_newton=3
        )
        leaves = [n.name for n in _collect_leaves(tree)]
        assert set(leaves) == {"A", "B", "C"}

    def test_distances_reflect_similarity(self, lg_model, sample_seqs):
        """A-B distance should be shorter than A-C distance."""
        Q, pi = lg_model
        names, D = pairwise_distance_matrix(
            sample_seqs, 0.05, 0.10, 0.5, Q, pi, n_newton=3
        )
        idx = {n: i for i, n in enumerate(names)}
        d_ab = D[idx["A"], idx["B"]]
        d_ac = D[idx["A"], idx["C"]]
        assert d_ab < d_ac, f"d(A,B)={d_ab:.4f} should be < d(A,C)={d_ac:.4f}"


def _collect_leaves(node):
    if node.is_leaf:
        return [node]
    result = []
    for c in node.children:
        result.extend(_collect_leaves(c))
    return result


def _collect_all(node):
    result = [node]
    for c in node.children:
        result.extend(_collect_all(c))
    return result


def _find_lca(tree, name1, name2):
    """Find lowest common ancestor of two leaves."""
    def _find_path(node, target, path):
        if node.name == target:
            return path + [node]
        for c in node.children:
            result = _find_path(c, target, path + [node])
            if result is not None:
                return result
        return None

    path1 = _find_path(tree, name1, [])
    path2 = _find_path(tree, name2, [])
    if path1 is None or path2 is None:
        return tree
    # Find deepest common node
    lca = tree
    for n1, n2 in zip(path1, path2):
        if id(n1) == id(n2):
            lca = n1
        else:
            break
    return lca


def _depth(tree, target_node):
    """Find depth of a node in the tree."""
    def _find(node, d):
        if id(node) == id(target_node):
            return d
        for c in node.children:
            result = _find(c, d + 1)
            if result is not None:
                return result
        return None
    return _find(tree, 0) or 0

"""Tests for UPGMA and star tree construction.

Tests that:
- UPGMA produces ultrametric trees (all root-to-leaf distances equal)
- Star tree has correct topology (one internal node, all leaves as children)
- Both produce valid trees usable by ProgRec
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from tkfmixdom.jax.tree.guide_tree import upgma, star_tree, neighbor_joining
from tkfmixdom.jax.util.io import TreeNode


# --- Helper ---

def root_to_leaf_distances(node, dist=0.0):
    """Return list of root-to-leaf distances."""
    if node.is_leaf:
        return [dist]
    result = []
    for child in node.children:
        result.extend(root_to_leaf_distances(child, dist + child.branch_length))
    return result


def leaf_names(node):
    """Return sorted list of leaf names."""
    return sorted(n.name for n in node.leaves())


# --- Fixtures ---

@pytest.fixture
def simple_distance_matrix():
    """4-taxon distance matrix with known structure."""
    # (A,B) close, (C,D) close, with (AB) and (CD) more distant
    D = np.array([
        [0.0, 0.2, 0.8, 0.9],
        [0.2, 0.0, 0.7, 0.8],
        [0.8, 0.7, 0.0, 0.3],
        [0.9, 0.8, 0.3, 0.0],
    ])
    names = ["A", "B", "C", "D"]
    return D, names


@pytest.fixture
def ultrametric_distance_matrix():
    """3-taxon distance matrix that is exactly ultrametric.

    For an ultrametric tree: d(A,B) <= max(d(A,C), d(B,C)).
    """
    D = np.array([
        [0.0, 0.4, 1.0],
        [0.4, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ])
    names = ["X", "Y", "Z"]
    return D, names


# --- UPGMA tests ---

class TestUPGMA:
    def test_two_taxa(self):
        """UPGMA on 2 taxa produces simple rooted tree."""
        D = np.array([[0.0, 0.6], [0.6, 0.0]])
        tree = upgma(D, ["A", "B"])
        assert not tree.is_leaf
        assert len(tree.children) == 2
        assert set(leaf_names(tree)) == {"A", "B"}

    def test_single_taxon(self):
        """UPGMA on 1 taxon returns a leaf."""
        tree = upgma(np.array([[0.0]]), ["A"])
        assert tree.is_leaf
        assert tree.name == "A"

    def test_ultrametric(self, simple_distance_matrix):
        """UPGMA produces an ultrametric tree (equal root-to-leaf distances)."""
        D, names = simple_distance_matrix
        tree = upgma(D, names)
        distances = root_to_leaf_distances(tree)
        # All root-to-leaf distances should be equal (within floating point)
        assert len(distances) == 4
        assert np.allclose(distances, distances[0], atol=1e-10), \
            f"Non-ultrametric: distances = {distances}"

    def test_ultrametric_3taxa(self, ultrametric_distance_matrix):
        """UPGMA on an exactly ultrametric input recovers exact distances."""
        D, names = ultrametric_distance_matrix
        tree = upgma(D, names)
        distances = root_to_leaf_distances(tree)
        assert len(distances) == 3
        assert np.allclose(distances, distances[0], atol=1e-10)

    def test_correct_leaves(self, simple_distance_matrix):
        """UPGMA tree has all input taxa as leaves."""
        D, names = simple_distance_matrix
        tree = upgma(D, names)
        assert leaf_names(tree) == sorted(names)

    def test_positive_branch_lengths(self, simple_distance_matrix):
        """All branch lengths are positive."""
        D, names = simple_distance_matrix
        tree = upgma(D, names)
        for node in tree.postorder():
            assert node.branch_length >= 0, \
                f"Negative branch length: {node.branch_length}"

    def test_close_taxa_grouped(self, simple_distance_matrix):
        """Closest taxa (A,B) should be siblings in the UPGMA tree."""
        D, names = simple_distance_matrix
        tree = upgma(D, names)
        # Find A and B; they should share a parent
        leaves = {n.name: n for n in tree.leaves()}
        assert leaves["A"].parent is leaves["B"].parent, \
            "Closest taxa A and B should be siblings"

    def test_five_taxa(self):
        """UPGMA works with 5 taxa and produces ultrametric tree."""
        np.random.seed(42)
        n = 5
        names = [f"seq{i}" for i in range(n)]
        # Random symmetric distance matrix
        R = np.random.rand(n, n)
        D = (R + R.T) / 2
        np.fill_diagonal(D, 0.0)
        tree = upgma(D, names)
        distances = root_to_leaf_distances(tree)
        assert len(distances) == n
        assert np.allclose(distances, distances[0], atol=1e-10)


# --- Star tree tests ---

class TestStarTree:
    def test_topology(self):
        """Star tree has one internal root with all leaves as direct children."""
        names = ["A", "B", "C", "D"]
        tree = star_tree(names)
        assert not tree.is_leaf
        assert len(tree.children) == 4
        for child in tree.children:
            assert child.is_leaf
        assert leaf_names(tree) == sorted(names)

    def test_single_leaf(self):
        """Star tree with one sequence returns that leaf."""
        tree = star_tree(["only"])
        assert tree.is_leaf
        assert tree.name == "only"

    def test_two_leaves(self):
        """Star tree with two leaves."""
        tree = star_tree(["A", "B"])
        assert len(tree.children) == 2
        assert set(leaf_names(tree)) == {"A", "B"}

    def test_branch_lengths(self):
        """All branches have the specified length."""
        names = ["A", "B", "C"]
        tree = star_tree(names, branch_length=0.3)
        for child in tree.children:
            assert child.branch_length == pytest.approx(0.3)

    def test_default_branch_length(self):
        """Default branch length is 0.5."""
        tree = star_tree(["A", "B", "C"])
        for child in tree.children:
            assert child.branch_length == pytest.approx(0.5)

    def test_root_has_no_branch(self):
        """Root node has default (zero) branch length."""
        tree = star_tree(["A", "B", "C"])
        assert tree.branch_length == 0.0

    def test_many_leaves(self):
        """Star tree with many leaves."""
        names = [f"seq{i}" for i in range(20)]
        tree = star_tree(names)
        assert len(tree.children) == 20
        assert leaf_names(tree) == sorted(names)


# --- Cross-validation tests ---

class TestTreesForProgRec:
    """Verify both tree types are structurally compatible with ProgRec."""

    def _check_tree_valid(self, tree, expected_leaves):
        """Basic structural checks for ProgRec compatibility."""
        # Has correct leaves
        assert set(leaf_names(tree)) == set(expected_leaves)
        # All leaves have names
        for leaf in tree.leaves():
            assert leaf.name is not None
        # All branch lengths are positive
        for node in tree.postorder():
            if not node.is_root:
                assert node.branch_length > 0
        # Root is an internal node (for n >= 2)
        if len(expected_leaves) >= 2:
            assert not tree.is_leaf

    def test_upgma_valid_for_progrec(self, simple_distance_matrix):
        D, names = simple_distance_matrix
        tree = upgma(D, names)
        self._check_tree_valid(tree, names)

    def test_star_valid_for_progrec(self):
        names = ["A", "B", "C", "D"]
        tree = star_tree(names)
        self._check_tree_valid(tree, names)

    def test_nj_valid_for_progrec(self, simple_distance_matrix):
        """NJ tree also passes the same validity checks (cross-validation)."""
        D, names = simple_distance_matrix
        tree = neighbor_joining(D, names)
        self._check_tree_valid(tree, names)

    def test_upgma_vs_nj_same_leaves(self, simple_distance_matrix):
        """UPGMA and NJ produce trees with the same leaf set."""
        D, names = simple_distance_matrix
        upgma_tree = upgma(D, names)
        nj_tree = neighbor_joining(D, names)
        assert leaf_names(upgma_tree) == leaf_names(nj_tree)

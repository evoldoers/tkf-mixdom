"""Tests for Felsenstein pruning rescaling on deep trees."""

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
from tkfmixdom.jax.core.protein import rate_matrix_wag
from tkfmixdom.jax.tree.felsenstein import felsenstein_pruning
from tkfmixdom.jax.tree.ancestor import marginal_ancestor_column
from tkfmixdom.jax.util.io import parse_newick


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


def _build_ladder_tree(n_taxa, branch_length=0.1):
    """Build a caterpillar/ladder tree with n_taxa leaves.

    Topology: ((...((A1:bl,A2:bl):bl,A3:bl):bl,...),An:bl)
    This is the worst case for underflow.
    """
    if n_taxa < 2:
        return f"(A1:{branch_length});"
    nwk = f"(A1:{branch_length},A2:{branch_length})"
    for i in range(3, n_taxa + 1):
        nwk = f"({nwk}:{branch_length},A{i}:{branch_length})"
    nwk += ";"
    return nwk


def test_deep_tree_does_not_underflow(jc69):
    """Felsenstein pruning on a deep ladder tree should not underflow."""
    Q, pi = jc69
    # 20-taxon ladder tree — would underflow without rescaling
    nwk = _build_ladder_tree(20, branch_length=0.5)
    tree = parse_newick(nwk)
    leaf_chars = {f"A{i}": 0 for i in range(1, 21)}
    lp = felsenstein_pruning(tree, leaf_chars, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0  # should be a negative log-likelihood


def test_very_deep_tree(jc69):
    """50-taxon ladder tree should still give finite result."""
    Q, pi = jc69
    nwk = _build_ladder_tree(50, branch_length=0.3)
    tree = parse_newick(nwk)
    leaf_chars = {f"A{i}": i % 4 for i in range(1, 51)}
    lp = felsenstein_pruning(tree, leaf_chars, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0


def test_deep_tree_wag():
    """Deep tree with WAG model (20 states) should not underflow."""
    Q, pi = rate_matrix_wag()
    nwk = _build_ladder_tree(15, branch_length=0.5)
    tree = parse_newick(nwk)
    leaf_chars = {f"A{i}": i % 20 for i in range(1, 16)}
    lp = felsenstein_pruning(tree, leaf_chars, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0


def test_marginal_deep_tree(jc69):
    """Marginal ancestor on deep tree should return valid posteriors."""
    Q, pi = jc69
    nwk = _build_ladder_tree(20, branch_length=0.5)
    tree = parse_newick(nwk)
    leaf_chars = {f"A{i}": 0 for i in range(1, 21)}
    post = marginal_ancestor_column(tree, leaf_chars, Q, pi)
    assert jnp.all(post >= 0)
    assert np.isclose(float(jnp.sum(post)), 1.0, atol=1e-4)
    # All leaves say 0, posterior should peak at 0
    assert jnp.argmax(post) == 0


def test_rescaling_matches_shallow():
    """Rescaled result should match non-rescaled for shallow tree (sanity check)."""
    Q, pi = rate_matrix_jc69(4)
    tree = parse_newick("(A:0.1,B:0.1);")
    leaf_chars = {"A": 0, "B": 0}
    lp = felsenstein_pruning(tree, leaf_chars, Q, pi)
    # Manually compute: P(A=0,B=0) = sum_r pi[r] * P(0|r,0.1) * P(0|r,0.1)
    from tkfmixdom.jax.core.ctmc import transition_matrix
    M = transition_matrix(Q, 0.1)
    expected = float(jnp.sum(pi * M[:, 0] * M[:, 0]))
    expected_lp = float(jnp.log(expected))
    assert np.isclose(lp, expected_lp, atol=1e-6)

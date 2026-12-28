"""Tests for tree operations."""

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.tree.felsenstein import (
    felsenstein_pruning, felsenstein_msa,
    tree_pairwise_logprob, tree_likelihood_pairwise,
)
from tkfmixdom.jax.core.protein import rate_matrix_wag


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


def test_felsenstein_two_leaves(jc69):
    Q, pi = jc69
    tree = parse_newick("(A:0.1,B:0.1);")
    # Both leaves have same character
    lp_same = felsenstein_pruning(tree, {"A": 0, "B": 0}, Q, pi)
    # Different characters
    lp_diff = felsenstein_pruning(tree, {"A": 0, "B": 1}, Q, pi)
    # Same should be more likely than different
    assert lp_same > lp_diff


def test_felsenstein_three_leaves(jc69):
    Q, pi = jc69
    tree = parse_newick("((A:0.1,B:0.1):0.1,C:0.2);")
    lp = felsenstein_pruning(tree, {"A": 0, "B": 0, "C": 0}, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0


def test_felsenstein_identity_at_zero(jc69):
    """At t=0, identical leaves should give log(pi)."""
    Q, pi = jc69
    tree = parse_newick("(A:0.001,B:0.001);")
    lp = felsenstein_pruning(tree, {"A": 0, "B": 0}, Q, pi)
    # Should be close to log(pi[0])
    assert abs(lp - float(jnp.log(pi[0]))) < 0.1


def test_felsenstein_msa(jc69):
    Q, pi = jc69
    tree = parse_newick("(A:0.1,B:0.1);")
    alignment = {"A": "ACGT", "B": "ACGT"}
    lp = felsenstein_msa(tree, alignment, Q, pi, alphabet="dna")
    assert np.isfinite(lp)
    assert lp < 0


def test_felsenstein_msa_gaps(jc69):
    """Gaps treated as missing data: column with gap should have higher likelihood."""
    Q, pi = jc69
    tree = parse_newick("(A:0.1,B:0.1);")
    # Column where both taxa have characters vs column where one is missing
    aln_full = {"A": "AC", "B": "AC"}
    aln_gap = {"A": "A-", "B": "AC"}
    lp_full = felsenstein_msa(tree, aln_full, Q, pi, alphabet="dna")
    lp_gap = felsenstein_msa(tree, aln_gap, Q, pi, alphabet="dna")
    assert np.isfinite(lp_full)
    assert np.isfinite(lp_gap)
    # Gap column has weaker constraint, so higher likelihood
    assert lp_gap > lp_full


def test_tree_pairwise_logprob(jc69):
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    lp = tree_pairwise_logprob(x, y, 0.1, 0.2, 1.0, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0


def test_tree_likelihood_pairwise(jc69):
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": jnp.array([0, 1, 2, 3]),
        "B": jnp.array([0, 1, 2, 3]),
    }
    total_lp, edge_lps = tree_likelihood_pairwise(
        tree, leaf_seqs, 0.1, 0.2, Q, pi
    )
    assert np.isfinite(total_lp)
    assert len(edge_lps) == 2  # root->A, root->B


def test_felsenstein_wag():
    """WAG model should work with Felsenstein pruning."""
    Q, pi = rate_matrix_wag()
    tree = parse_newick("(A:0.5,B:0.5);")
    # Alanine (A=0 in WAG order) at both leaves
    lp = felsenstein_pruning(tree, {"A": 0, "B": 0}, Q, pi)
    assert np.isfinite(lp)
    assert lp < 0

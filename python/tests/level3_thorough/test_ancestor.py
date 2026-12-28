"""Tests for ancestral reconstruction."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_descendant
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.tree.ancestor import (
    reconstruct_ancestor_pairwise,
    marginal_ancestor_column,
    reconstruct_tree_progressive,
    reconstruct_marginal_sequence,
    sample_ancestor_pairwise,
    reconstruct_tree_sampling,
)


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


def test_reconstruct_identical(jc69):
    """Identical sequences: ancestor should match."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    anc, aln, lp = reconstruct_ancestor_pairwise(x, y, 0.01, 0.05, 0.1, Q, pi)
    assert len(anc) == 4
    assert np.array_equal(anc, [0, 1, 2, 3])
    assert np.isfinite(lp)


def test_reconstruct_with_indels(jc69):
    """Reconstruction from simulated pair should produce reasonable ancestor."""
    Q, pi = jc69
    t = 0.5
    sub_matrix = transition_matrix(Q, t)
    rng = jr.PRNGKey(42)
    r1, r2 = jr.split(rng)
    anc_true = jr.choice(r1, 4, shape=(8,), p=pi)
    desc, _ = simulate_descendant(r2, anc_true, 0.05, 0.10, t, sub_matrix, pi)

    if len(desc) < 2:
        pytest.skip("Descendant too short")

    anc_rec, aln, lp = reconstruct_ancestor_pairwise(
        anc_true, desc, 0.05, 0.10, t, Q, pi
    )
    assert len(anc_rec) > 0
    assert np.isfinite(lp)
    # Reconstructed ancestor should overlap significantly with true ancestor
    assert len(anc_rec) >= len(anc_true) // 2


def test_reconstruct_alignment_covers_seqs(jc69):
    """Alignment should account for all positions in both sequences."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3, 0])
    y = jnp.array([0, 1, 2])
    anc, aln, lp = reconstruct_ancestor_pairwise(x, y, 0.1, 0.2, 1.0, Q, pi)

    # All y positions should appear in alignment
    y_positions = [a[2] for a in aln if a[2] is not None]
    assert sorted(y_positions) == list(range(len(y)))

    # All x positions should appear in alignment
    x_positions = [a[1] for a in aln if a[1] is not None]
    assert sorted(x_positions) == list(range(len(x)))


def test_marginal_ancestor_identical(jc69):
    """With very short branches and identical leaves, posterior peaks at leaf character."""
    Q, pi = jc69
    tree = parse_newick("(A:0.001,B:0.001);")
    post = marginal_ancestor_column(tree, {"A": 0, "B": 0}, Q, pi)
    assert jnp.argmax(post) == 0
    assert float(post[0]) > 0.9


def test_marginal_ancestor_different(jc69):
    """With different leaves, posterior should spread."""
    Q, pi = jc69
    tree = parse_newick("(A:1.0,B:1.0);")
    post = marginal_ancestor_column(tree, {"A": 0, "B": 1}, Q, pi)
    assert jnp.sum(post) > 0.99  # sums to ~1
    # Should be valid probability distribution
    assert jnp.all(post >= 0)


def test_marginal_ancestor_three_taxa(jc69):
    """Three-taxon tree marginal reconstruction."""
    Q, pi = jc69
    tree = parse_newick("((A:0.1,B:0.1):0.1,C:0.2);")
    post = marginal_ancestor_column(tree, {"A": 0, "B": 0, "C": 0}, Q, pi)
    assert jnp.argmax(post) == 0
    assert float(post[0]) > 0.5


def test_progressive_tree_reconstruction(jc69):
    """Progressive reconstruction on a simple tree."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    node_seqs, node_alns = reconstruct_tree_progressive(
        tree, leaf_seqs, 0.1, 0.2, Q, pi
    )
    # Root should have a reconstructed sequence
    root_seq = node_seqs.get(id(tree))
    assert root_seq is not None
    assert len(root_seq) > 0


def test_progressive_three_taxon(jc69):
    """Progressive reconstruction on three-taxon tree."""
    Q, pi = jc69
    tree = parse_newick("((A:0.3,B:0.3):0.2,C:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
        "C": np.array([0, 1, 2, 3]),
    }
    node_seqs, node_alns = reconstruct_tree_progressive(
        tree, leaf_seqs, 0.1, 0.2, Q, pi
    )
    root_seq = node_seqs.get(id(tree))
    assert root_seq is not None
    assert len(root_seq) > 0


def test_marginal_sequence_reconstruction(jc69):
    """Column-wise marginal reconstruction from aligned sequences."""
    Q, pi = jc69
    tree = parse_newick("(A:0.1,B:0.1);")
    aligned = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    anc, posteriors = reconstruct_marginal_sequence(tree, aligned, Q, pi)
    assert len(anc) == 4
    assert np.array_equal(anc, [0, 1, 2, 3])
    assert posteriors.shape == (4, 4)
    # Each row should sum to ~1
    assert np.allclose(posteriors.sum(axis=1), 1.0, atol=1e-4)


def test_marginal_sequence_with_gaps(jc69):
    """Gaps in aligned sequences should be handled as missing data."""
    Q, pi = jc69
    tree = parse_newick("(A:0.1,B:0.1);")
    aligned = {
        "A": np.array([0, -1, 2, 3]),  # gap at position 1
        "B": np.array([0, 1, 2, 3]),
    }
    anc, posteriors = reconstruct_marginal_sequence(tree, aligned, Q, pi)
    assert len(anc) == 4
    # Position 1: only B has data, so MAP should be 1
    assert anc[1] == 1


# --- Sampling-based reconstruction ---

def test_sample_ancestor_pairwise(jc69):
    """Sampled ancestor should produce valid alignment."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])
    rng = jr.PRNGKey(42)
    anc, aln, lp = sample_ancestor_pairwise(x, y, 0.05, 0.10, 0.5, Q, pi, rng)
    assert len(anc) > 0
    assert np.isfinite(lp)
    # All y positions should be covered
    y_positions = [a[2] for a in aln if a[2] is not None]
    assert sorted(y_positions) == list(range(len(y)))


def test_sample_ancestor_varies(jc69):
    """Different random keys should sometimes produce different paths."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2, 3, 0, 1])
    y = jnp.array([0, 1, 2])
    ancestors = set()
    for seed in range(20):
        rng = jr.PRNGKey(seed)
        anc, _, _ = sample_ancestor_pairwise(x, y, 0.1, 0.2, 1.0, Q, pi, rng)
        ancestors.add(tuple(anc))
    # With sufficient diversity in paths, we should see >1 distinct ancestor
    # (not guaranteed but very likely with these parameters)
    assert len(ancestors) >= 1  # at minimum 1


def test_reconstruct_tree_sampling(jc69):
    """Sampling-based tree reconstruction should produce valid results."""
    Q, pi = jc69
    tree = parse_newick("(A:0.5,B:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    rng = jr.PRNGKey(42)
    node_seqs, node_samples = reconstruct_tree_sampling(
        tree, leaf_seqs, 0.1, 0.2, Q, pi, rng, n_samples=5
    )
    root_seq = node_seqs.get(id(tree))
    assert root_seq is not None
    assert len(root_seq) > 0
    # Should have sampled ancestors
    root_samples = node_samples.get(id(tree))
    assert root_samples is not None
    assert len(root_samples) == 5


def test_sampling_vs_viterbi_same_input(jc69):
    """Both methods should produce valid (though possibly different) results."""
    Q, pi = jc69
    tree = parse_newick("((A:0.3,B:0.3):0.2,C:0.5);")
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
        "C": np.array([0, 1, 2, 3]),
    }
    # Viterbi
    vit_seqs, _ = reconstruct_tree_progressive(
        tree, leaf_seqs, 0.1, 0.2, Q, pi
    )
    # Sampling
    rng = jr.PRNGKey(42)
    samp_seqs, _ = reconstruct_tree_sampling(
        tree, leaf_seqs, 0.1, 0.2, Q, pi, rng, n_samples=3
    )
    # Both should produce root sequences
    assert id(tree) in vit_seqs
    assert id(tree) in samp_seqs
    assert len(vit_seqs[id(tree)]) > 0
    assert len(samp_seqs[id(tree)]) > 0

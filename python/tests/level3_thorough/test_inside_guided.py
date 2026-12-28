"""Tests for Inside-guided progressive reconstruction."""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.simulate.evolve import evolve_tkf91
from tkfmixdom.jax.util.io import TreeNode
from tkfmixdom.jax.tree.ancestor import (
    _posterior_ancestor,
    reconstruct_tree_inside_guided,
    reconstruct_tree_scfg_progressive,
    reconstruct_ancestor_pairwise,
    reconstruct_tree_progressive,
)


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- Posterior ancestor reconstruction ---

def test_posterior_ancestor_returns_valid_sequence(jc69):
    """Posterior ancestor should return a valid integer sequence."""
    Q, pi = jc69
    x = np.array([0, 1, 2])
    y = np.array([0, 2])

    ancestor, alignment, lp, posteriors = _posterior_ancestor(
        x, y, 0.05, 0.10, 0.5, Q, pi)

    assert len(ancestor) > 0
    assert all(0 <= c < 4 for c in ancestor)
    assert np.isfinite(lp)
    assert posteriors.shape == (len(x) + 1, len(y) + 1, 5)


def test_posterior_ancestor_matches_viterbi_for_identical(jc69):
    """For identical sequences, posterior and Viterbi should agree on ancestor."""
    Q, pi = jc69
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])

    anc_post, _, lp_post, _ = _posterior_ancestor(
        x, y, 0.05, 0.10, 0.5, Q, pi)
    anc_vit, _, lp_vit = reconstruct_ancestor_pairwise(
        x, y, 0.05, 0.10, 0.5, Q, pi)

    # Both should reconstruct [0, 1, 2] for identical sequences
    np.testing.assert_array_equal(anc_post, np.array([0, 1, 2]))
    np.testing.assert_array_equal(anc_vit, np.array([0, 1, 2]))


def test_posterior_ancestor_with_envelope(jc69):
    """Posterior ancestor with envelope constraint should work."""
    Q, pi = jc69
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])

    # Full envelope (should match no-envelope)
    envelope = np.ones((len(x) + 1, len(y) + 1), dtype=bool)

    anc, alignment, lp, posteriors = _posterior_ancestor(
        x, y, 0.05, 0.10, 0.5, Q, pi, envelope=envelope)

    assert len(anc) > 0
    assert np.isfinite(lp)


def test_posterior_ancestor_with_beam(jc69):
    """Posterior ancestor with beam pruning should give finite result."""
    Q, pi = jc69
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 3])

    anc, alignment, lp, posteriors = _posterior_ancestor(
        x, y, 0.05, 0.10, 0.5, Q, pi, beam_log_width=10.0)

    assert len(anc) > 0
    assert np.isfinite(lp)


# --- Evolved pair test ---

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_posterior_ancestor_on_evolved_pair(jc69, seed):
    """Posterior reconstruction on evolved pairs should produce finite results."""
    Q, pi = jc69
    rng = jr.PRNGKey(seed)
    ancestor = np.array([0, 1, 2, 3])
    desc, alignment, _ = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)

    if len(desc) == 0:
        return

    anc_recon, _, lp, _ = _posterior_ancestor(
        ancestor, np.asarray(desc), 0.05, 0.10, 0.5, Q, pi)

    assert np.isfinite(lp)
    assert len(anc_recon) > 0


# --- Tree reconstruction ---

def _make_simple_tree(leaf_seqs):
    """Create a simple 3-leaf tree: ((A,B),C)."""
    a = TreeNode(name="A", branch_length=0.3)
    b = TreeNode(name="B", branch_length=0.3)
    ab = TreeNode(name="AB", branch_length=0.2)
    ab.add_child(a)
    ab.add_child(b)
    c = TreeNode(name="C", branch_length=0.5)
    root = TreeNode(name="root", branch_length=0.0)
    root.add_child(ab)
    root.add_child(c)
    return root


def test_inside_guided_tree_reconstruction(jc69):
    """Inside-guided progressive reconstruction on a simple tree."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1, 2]),
        "C": np.array([0, 1, 2]),
    }

    root = _make_simple_tree(leaf_seqs)

    node_seqs, node_posteriors = reconstruct_tree_inside_guided(
        root, leaf_seqs, 0.05, 0.10, Q, pi)

    # Root should have a reconstructed sequence
    root_seq = node_seqs[id(root)]
    assert len(root_seq) > 0


def test_inside_guided_matches_progressive_for_identical(jc69):
    """For identical sequences, inside-guided and progressive should agree."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1, 2]),
        "C": np.array([0, 1, 2]),
    }

    root = _make_simple_tree(leaf_seqs)

    seqs_ig, _ = reconstruct_tree_inside_guided(
        root, leaf_seqs, 0.05, 0.10, Q, pi)
    seqs_prog, _ = reconstruct_tree_progressive(
        root, leaf_seqs, 0.05, 0.10, Q, pi)

    # Both should reconstruct [0, 1, 2] at the root
    root_ig = seqs_ig[id(root)]
    root_prog = seqs_prog[id(root)]
    np.testing.assert_array_equal(root_ig, np.array([0, 1, 2]))
    np.testing.assert_array_equal(root_prog, np.array([0, 1, 2]))


def test_inside_guided_with_msa_guide(jc69):
    """Inside-guided reconstruction with MSA guide envelope."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 2]),
        "C": np.array([0, 1, 2, 3]),
    }

    # Guide MSA (gaps as -1)
    guide_msa = {
        "A": np.array([0, 1, 2, -1]),
        "B": np.array([0, -1, 2, -1]),
        "C": np.array([0, 1, 2, 3]),
    }

    root = _make_simple_tree(leaf_seqs)

    node_seqs, node_posteriors = reconstruct_tree_inside_guided(
        root, leaf_seqs, 0.05, 0.10, Q, pi,
        guide_msa=guide_msa, band_width=3)

    root_seq = node_seqs[id(root)]
    assert len(root_seq) > 0


def test_inside_guided_with_beam(jc69):
    """Inside-guided reconstruction with beam pruning."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 3]),
        "C": np.array([0, 1, 2]),
    }

    root = _make_simple_tree(leaf_seqs)

    node_seqs, _ = reconstruct_tree_inside_guided(
        root, leaf_seqs, 0.05, 0.10, Q, pi,
        beam_log_width=10.0)

    root_seq = node_seqs[id(root)]
    assert len(root_seq) > 0


# --- SCFG-based progressive reconstruction ---

def test_scfg_progressive_reconstruction(jc69):
    """SCFG progressive reconstruction with context-dependent distillation."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1, 2]),
        "C": np.array([0, 1, 2]),
    }

    root = _make_simple_tree(leaf_seqs)

    node_seqs, node_info = reconstruct_tree_scfg_progressive(
        root, leaf_seqs, 0.05, 0.10, Q, pi)

    root_seq = node_seqs[id(root)]
    assert len(root_seq) > 0
    np.testing.assert_array_equal(root_seq, np.array([0, 1, 2]))


def test_scfg_progressive_has_both_logprobs(jc69):
    """SCFG reconstruction should report both HMM and SCFG log probs."""
    Q, pi = jc69
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 2]),
        "C": np.array([0, 1, 2]),
    }

    root = _make_simple_tree(leaf_seqs)

    node_seqs, node_info = reconstruct_tree_scfg_progressive(
        root, leaf_seqs, 0.05, 0.10, Q, pi)

    # Check that internal nodes have both log probs
    for nid, info in node_info.items():
        assert "log_prob_hmm" in info
        assert "log_prob_scfg" in info
        assert np.isfinite(info["log_prob_hmm"])
        assert np.isfinite(info["log_prob_scfg"])

"""Tests for vectorized Felsenstein (marginal_ancestor_all_columns_jax).

Verifies that the jax.vmap-vectorized version produces identical results
to the column-by-column loop version (reconstruct_marginal_sequence).
"""

import os
import numpy as np
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.util.io import parse_newick, AA_TO_INT
from tkfmixdom.jax.tree.ancestor import (
    reconstruct_marginal_sequence,
    marginal_ancestor_all_columns_jax,
)

BALIBASE_DIR = os.path.join(os.path.dirname(__file__), "data", "balibase")


def _parse_ref_alignment(path):
    """Parse BAliBASE .ref alignment file.

    Format: FASTA-like with dots for gaps, mixed case.
    Returns dict {name: list of int}, where gaps are -1.
    """
    seqs = {}
    current_name = None
    current_seq = []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if current_name is not None:
                    seqs[current_name] = current_seq
                current_name = line[1:].strip()
                current_seq = []
            else:
                for ch in line:
                    if ch in ".-":
                        current_seq.append(-1)
                    else:
                        aa = ch.upper()
                        if aa in AA_TO_INT:
                            current_seq.append(AA_TO_INT[aa])
                        else:
                            current_seq.append(-1)
    if current_name is not None:
        seqs[current_name] = current_seq
    # Convert to numpy arrays
    return {name: np.array(seq, dtype=np.int32) for name, seq in seqs.items()}


def _make_nj_tree(names, n_seqs):
    """Build a simple balanced binary tree for the given leaf names."""
    # Simple star tree with root
    root = parse_newick(
        "(" + ",".join(f"{name}:0.1" for name in names) + ")root:0.0;")
    return root


class TestVectorizedFelsensteinJC69:
    """Test vectorized Felsenstein against loop version on small JC69 examples."""

    @pytest.fixture
    def jc69(self):
        return rate_matrix_jc69(4)

    def test_identical_seqs(self, jc69):
        """All leaves have the same character at each column."""
        Q, pi = jc69
        tree = parse_newick("((A:0.1,B:0.1):0.05,C:0.15)root:0.0;")
        aligned = {
            "A": np.array([0, 1, 2, 3], dtype=np.int32),
            "B": np.array([0, 1, 2, 3], dtype=np.int32),
            "C": np.array([0, 1, 2, 3], dtype=np.int32),
        }

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10)

    def test_with_gaps(self, jc69):
        """Some positions are gaps (-1)."""
        Q, pi = jc69
        tree = parse_newick("((A:0.1,B:0.1):0.05,C:0.15)root:0.0;")
        aligned = {
            "A": np.array([0, -1, 2, 3], dtype=np.int32),
            "B": np.array([0,  1, -1, 3], dtype=np.int32),
            "C": np.array([-1, 1, 2, 3], dtype=np.int32),
        }

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10)

    def test_all_gap_column(self, jc69):
        """All-gap columns should produce -1 ancestor and uniform posterior."""
        Q, pi = jc69
        tree = parse_newick("(A:0.1,B:0.1)root:0.0;")
        aligned = {
            "A": np.array([0, -1, 2], dtype=np.int32),
            "B": np.array([0, -1, 2], dtype=np.int32),
        }

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10)
        assert anc_loop[1] == -1
        assert anc_vmap[1] == -1

    def test_unbalanced_tree(self, jc69):
        """Caterpillar tree."""
        Q, pi = jc69
        tree = parse_newick("(((A:0.1,B:0.2):0.05,C:0.3):0.02,D:0.35)root:0.0;")
        aligned = {
            "A": np.array([0, 1, 2, 3, 0], dtype=np.int32),
            "B": np.array([1, 1, 3, 3, 0], dtype=np.int32),
            "C": np.array([0, 2, 2, 0, 1], dtype=np.int32),
            "D": np.array([3, 1, 2, 3, 2], dtype=np.int32),
        }

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10)

    def test_long_alignment(self, jc69):
        """Longer random alignment to stress-test."""
        Q, pi = jc69
        rng = np.random.RandomState(42)
        tree = parse_newick("((A:0.1,B:0.2):0.1,(C:0.15,D:0.25):0.05)root:0.0;")
        L = 200
        aligned = {}
        for name in ["A", "B", "C", "D"]:
            seq = rng.randint(0, 4, size=L).astype(np.int32)
            # Sprinkle some gaps
            gap_mask = rng.random(L) < 0.1
            seq[gap_mask] = -1
            aligned[name] = seq

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        # Posteriors should match closely (argmax may differ at ties)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-6)
        # Where posteriors are not near-tied, ancestors should match
        max_post = np.max(post_vmap, axis=1)
        second_post = np.sort(post_vmap, axis=1)[:, -2]
        clear_winner = (max_post - second_post) > 1e-4
        np.testing.assert_array_equal(
            anc_loop[clear_winner], anc_vmap[clear_winner])


class TestVectorizedFelsensteinBaLiBASE:
    """Test on real BAliBASE reference alignments with LG model."""

    @pytest.fixture
    def lg(self):
        return rate_matrix_lg()

    @pytest.mark.parametrize("family", ["BB11001", "BB12003"])
    def test_matches_loop_version(self, lg, family):
        """Vectorized version matches loop version on BAliBASE data."""
        ref_path = os.path.join(BALIBASE_DIR, f"{family}.ref")
        if not os.path.exists(ref_path):
            pytest.skip(f"{ref_path} not found")

        Q, pi = lg
        aligned = _parse_ref_alignment(ref_path)

        # Build a simple star tree (branch lengths don't matter for correctness,
        # just need consistent results between loop and vmap versions)
        names = list(aligned.keys())
        tree = parse_newick(
            "(" + ",".join(f"{name}:0.2" for name in names) + ")root:0.0;")

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap,
            err_msg=f"Ancestor mismatch on {family}")
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10,
            err_msg=f"Posterior mismatch on {family}")

    @pytest.mark.parametrize("family", ["BB11001", "BB12003"])
    def test_with_nj_tree(self, lg, family):
        """Vectorized version matches loop with a more realistic tree structure."""
        ref_path = os.path.join(BALIBASE_DIR, f"{family}.ref")
        if not os.path.exists(ref_path):
            pytest.skip(f"{ref_path} not found")

        Q, pi = lg
        aligned = _parse_ref_alignment(ref_path)

        # Build a slightly more structured tree
        names = list(aligned.keys())
        if len(names) == 4:
            tree = parse_newick(
                f"(({names[0]}:0.1,{names[1]}:0.15):0.05,"
                f"({names[2]}:0.2,{names[3]}:0.12):0.08)root:0.0;")
        else:
            tree = parse_newick(
                "(" + ",".join(f"{name}:0.2" for name in names) + ")root:0.0;")

        anc_loop, post_loop = reconstruct_marginal_sequence(tree, aligned, Q, pi)
        anc_vmap, post_vmap = marginal_ancestor_all_columns_jax(tree, aligned, Q, pi)

        np.testing.assert_array_equal(anc_loop, anc_vmap)
        np.testing.assert_allclose(post_loop, post_vmap, atol=1e-10)

"""Tests for LG08+gap 21-state model."""

import numpy as np
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.protein_gap import (
    rate_matrix_lg_gap,
    felsenstein_pruning_gap,
    reconstruct_root_gap,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.util.io import parse_newick


def test_rate_matrix_shape():
    """Q21 and pi21 have correct shapes."""
    Q21, pi21 = rate_matrix_lg_gap()
    assert Q21.shape == (21, 21)
    assert pi21.shape == (21,)


def test_rate_matrix_row_sums():
    """Rate matrix rows should sum to ~0."""
    Q21, pi21 = rate_matrix_lg_gap()
    row_sums = np.asarray(Q21).sum(axis=1)
    assert np.allclose(row_sums, 0.0, atol=1e-10)


def test_rate_matrix_frequencies_sum_to_one():
    """Equilibrium frequencies should sum to 1."""
    Q21, pi21 = rate_matrix_lg_gap()
    assert abs(float(pi21.sum()) - 1.0) < 1e-10


def test_rate_matrix_reversibility():
    """Q21 should satisfy detailed balance: pi_i * Q_ij = pi_j * Q_ji."""
    Q21, pi21 = rate_matrix_lg_gap(r_gap=0.2, f_gap=0.05)
    Q = np.asarray(Q21)
    pi = np.asarray(pi21)
    for i in range(21):
        for j in range(i + 1, 21):
            lhs = pi[i] * Q[i, j]
            rhs = pi[j] * Q[j, i]
            assert abs(lhs - rhs) < 1e-10, \
                f"Detailed balance violated at ({i},{j}): {lhs:.6e} != {rhs:.6e}"


def test_rate_matrix_gap_frequency():
    """Gap frequency in pi21 should match f_gap."""
    Q21, pi21 = rate_matrix_lg_gap(f_gap=0.07)
    assert abs(float(pi21[20]) - 0.07) < 1e-10


def test_rate_matrix_aa_block_structure():
    """AA block should have same structure as LG08 (up to normalization)."""
    Q21, pi21 = rate_matrix_lg_gap(r_gap=0.001, f_gap=0.001)
    Q_lg, pi_lg = rate_matrix_lg()
    # With very low gap rate, the AA block should be close to LG08
    Q21_aa = np.asarray(Q21)[:20, :20]
    Q_lg_np = np.asarray(Q_lg)
    # Normalize both to same scale for comparison
    scale21 = -np.sum(np.asarray(pi21)[:20] * np.diag(Q21_aa))
    scale_lg = -np.sum(np.asarray(pi_lg) * np.diag(Q_lg_np))
    if scale21 > 0 and scale_lg > 0:
        ratio = scale21 / scale_lg
        assert 0.9 < ratio < 1.1, f"AA block scale ratio: {ratio}"


def test_felsenstein_gap_basic():
    """Felsenstein with gaps as 21st character should give finite result."""
    Q21, pi21 = rate_matrix_lg_gap()
    tree = parse_newick("(A:0.5,B:0.5);")
    msa = {
        "A": [0, 1, -1, 3],  # gap at position 2
        "B": [0, 1, 2, 3],
    }
    lp = felsenstein_pruning_gap(tree, msa, Q21, pi21)
    assert np.isfinite(lp)
    assert lp < 0


def test_felsenstein_gap_nogaps():
    """Without gaps, should give reasonable likelihood."""
    Q21, pi21 = rate_matrix_lg_gap()
    tree = parse_newick("(A:0.3,B:0.3);")
    msa = {
        "A": [0, 5, 10, 15],
        "B": [0, 5, 10, 15],
    }
    lp = felsenstein_pruning_gap(tree, msa, Q21, pi21)
    assert np.isfinite(lp)
    assert lp < 0


def test_felsenstein_gap_all_gaps():
    """All-gap column should still work."""
    Q21, pi21 = rate_matrix_lg_gap()
    tree = parse_newick("(A:0.5,B:0.5);")
    msa = {
        "A": [-1],
        "B": [-1],
    }
    lp = felsenstein_pruning_gap(tree, msa, Q21, pi21)
    assert np.isfinite(lp)


def test_reconstruct_root_gap():
    """Root reconstruction with gap model."""
    Q21, pi21 = rate_matrix_lg_gap()
    tree = parse_newick("(A:0.1,B:0.1);")
    msa = {
        "A": [0, 5, 10, 15],
        "B": [0, 5, 10, 15],
    }
    root_seq, posteriors = reconstruct_root_gap(tree, msa, Q21, pi21)
    assert len(root_seq) == 4
    assert posteriors.shape == (4, 21)
    # With short branches and identical sequences, root should match leaves
    assert root_seq == [0, 5, 10, 15]


def test_reconstruct_root_gap_with_gaps():
    """Root reconstruction where some positions are gaps."""
    Q21, pi21 = rate_matrix_lg_gap(r_gap=0.5, f_gap=0.1)
    tree = parse_newick("(A:0.5,B:0.5);")
    msa = {
        "A": [0, -1, -1, 3],
        "B": [-1, -1, 2, 3],
    }
    root_seq, posteriors = reconstruct_root_gap(tree, msa, Q21, pi21)
    assert len(root_seq) == 4
    # Position 3: both have character 3 -> root should be 3
    assert root_seq[3] == 3
    # Position 1: both have gaps -> root might be gap (20)
    # (depends on gap rate)


def test_gap_posterior_for_mixed_column():
    """When one leaf has a character and one is gap, posterior should be valid."""
    tree = parse_newick("(A:0.5,B:0.5);")
    msa = {
        "A": [5],    # amino acid
        "B": [-1],   # gap
    }
    Q21, pi21 = rate_matrix_lg_gap(r_gap=0.1, f_gap=0.05)
    root_seq, posteriors = reconstruct_root_gap(tree, msa, Q21, pi21)
    # Posterior should be a valid distribution
    assert posteriors.shape == (1, 21)
    assert abs(float(posteriors[0].sum()) - 1.0) < 1e-4
    # Gap and the observed AA should both have positive posterior
    assert float(posteriors[0, 5]) > 1e-10   # observed AA
    assert float(posteriors[0, 20]) > 1e-10  # gap

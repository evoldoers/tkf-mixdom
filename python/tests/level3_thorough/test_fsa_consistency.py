"""Tests for the ProbCons probabilistic-consistency transformation
(``consistency_transform``) used as an optional preprocessing step for the
FSA sequence annealer.

Covers:
- Shape / symmetry preservation and determinism.
- A small hand-computed 3-sequence example vs. the explicit ProbCons formula.
- Fast (jnp-matmul) path equals a plain triple-loop reference.
- Monotone "sharpening" of the correct alignment on a consensus case.
- End-to-end integration through ``sequence_annealing`` with consistency_iters.
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from tkfmixdom.jax.tree.fsa_anneal import (
    consistency_transform,
    sequence_annealing,
)


# ----------------------------------------------------------------------------
# Reference implementation: plain numpy triple loop, explicit ProbCons formula.
# ----------------------------------------------------------------------------
def _reference_consistency(pair_posteriors, n_iters=1, n_seqs=None):
    """Plain-numpy reference: P'^{xy} = (1/|S|)(2 P^{xy} + sum_{z!=x,y} P^xz P^zy).

    The direct term is counted TWICE, as in ProbCons: summing z over all of S
    with P^{xx} = I makes the z == x and z == y terms each contribute P^{xy}.

    Builds both orientations (transpose for missing), loops everything in
    Python/numpy, returns the input key convention.
    """
    input_keys = [k for k in pair_posteriors if k[0] != k[1]]
    dense = {(i, j): np.asarray(a, dtype=np.float64)
             for (i, j), a in pair_posteriors.items() if i != j}
    for (i, j) in list(dense.keys()):
        dense.setdefault((j, i), dense[(i, j)].T)
    seqs = sorted({k for key in dense for k in key})
    if n_seqs is None:
        n_seqs = max(seqs) + 1
    inv = 1.0 / float(n_seqs)
    for _ in range(n_iters):
        nd = {}
        for (x, y) in dense:
            acc = 2.0 * dense[(x, y)]      # z == x and z == y identity terms
            for z in seqs:
                if z == x or z == y:
                    continue
                if (x, z) in dense and (z, y) in dense:
                    acc = acc + dense[(x, z)] @ dense[(z, y)]
            nd[(x, y)] = acc * inv
        dense = nd
    return {k: dense[k] for k in input_keys}


def _make_random_posteriors(lengths, seed=0):
    """Random sub-stochastic posteriors for all i<j pairs."""
    rng = np.random.RandomState(seed)
    pp = {}
    n = len(lengths)
    for i in range(n):
        for j in range(i + 1, n):
            a = rng.rand(lengths[i], lengths[j]) * 0.5
            pp[(i, j)] = a
    return pp


class TestShapeSymmetryDeterminism:
    def test_shapes_preserved(self):
        lengths = [3, 4, 5]
        pp = _make_random_posteriors(lengths, seed=1)
        out = consistency_transform(pp, n_iters=1)
        assert set(out.keys()) == set(pp.keys())
        for (i, j), a in out.items():
            assert a.shape == (lengths[i], lengths[j])
            assert a.dtype == np.float64

    def test_symmetry_transpose(self):
        """P'^{yx} returned from the transposed input equals (P'^{xy})^T."""
        lengths = [3, 4, 5]
        pp = _make_random_posteriors(lengths, seed=2)
        out_ij = consistency_transform(pp, n_iters=1)
        # Feed transposed-key dict; result should be transposes.
        pp_t = {(j, i): a.T for (i, j), a in pp.items()}
        out_ji = consistency_transform(pp_t, n_iters=1)
        for (i, j) in pp:
            assert np.allclose(out_ij[(i, j)], out_ji[(j, i)].T, atol=1e-12)

    def test_deterministic(self):
        pp = _make_random_posteriors([3, 4, 5], seed=3)
        a = consistency_transform(pp, n_iters=2)
        b = consistency_transform(pp, n_iters=2)
        for k in a:
            assert np.array_equal(a[k], b[k])

    def test_keys_in_input_convention(self):
        """Input stores only (i,j) with i<j; output uses the same keys."""
        pp = _make_random_posteriors([2, 3], seed=4)
        out = consistency_transform(pp)
        assert list(out.keys()) == list(pp.keys())


class TestHandComputed3Seq:
    def test_explicit_formula_3seq(self):
        """3 sequences: P'^{01} = (2 P01 + P02 @ P21) / 3, etc."""
        P01 = np.array([[0.4, 0.1], [0.0, 0.5]])          # (2,2)
        P02 = np.array([[0.3, 0.2, 0.1], [0.1, 0.4, 0.0]])  # (2,3)
        P12 = np.array([[0.2, 0.1, 0.3], [0.0, 0.5, 0.2]])  # (2,3)
        pp = {(0, 1): P01, (0, 2): P02, (1, 2): P12}

        out = consistency_transform(pp, n_iters=1, n_seqs=3)

        # P'^{01} = (2 P01 + P02 @ P12^T) / 3   (P^{21} = (P12)^T); the direct
        # term is counted twice, from the z == 0 and z == 1 identity terms.
        expect01 = (2.0 * P01 + P02 @ P12.T) / 3.0
        assert np.allclose(out[(0, 1)], expect01, atol=1e-12)

        # P'^{02} = (2 P02 + P01 @ P12) / 3     (z=1: P^{01} @ P^{12})
        expect02 = (2.0 * P02 + P01 @ P12) / 3.0
        assert np.allclose(out[(0, 2)], expect02, atol=1e-12)

        # P'^{12} = (2 P12 + P10 @ P02) / 3     (z=0: P^{10} @ P^{02}; P^{10}=P01^T)
        expect12 = (2.0 * P12 + P01.T @ P02) / 3.0
        assert np.allclose(out[(1, 2)], expect12, atol=1e-12)


class TestFastEqualsReference:
    def test_matches_reference_1iter(self):
        pp = _make_random_posteriors([4, 5, 3, 6], seed=10)
        fast = consistency_transform(pp, n_iters=1)
        ref = _reference_consistency(pp, n_iters=1)
        for k in pp:
            assert np.allclose(fast[k], ref[k], atol=1e-12)

    def test_matches_reference_2iter(self):
        pp = _make_random_posteriors([4, 5, 3, 6], seed=11)
        fast = consistency_transform(pp, n_iters=2)
        ref = _reference_consistency(pp, n_iters=2)
        for k in pp:
            assert np.allclose(fast[k], ref[k], atol=1e-12)

    def test_matches_reference_5seq(self):
        pp = _make_random_posteriors([3, 4, 2, 5, 3], seed=12)
        fast = consistency_transform(pp, n_iters=1)
        ref = _reference_consistency(pp, n_iters=1)
        for k in pp:
            assert np.allclose(fast[k], ref[k], atol=1e-12)


class TestSharpening:
    def test_consensus_rescues_ambiguous_pair(self):
        """The canonical ProbCons win: one pair's RAW posterior is ambiguous
        (weak/flat diagonal), but the other sequences are confidently aligned
        (sharp diagonals). Routing the ambiguous pair through those witnesses
        REINFORCES the correct diagonal, so the diagonal's dominance over the
        competing off-diagonal cells (diag-to-offdiag ratio) increases for the
        ambiguous pair after the transform."""
        L = 4
        n = 5

        def sharp(rng):
            return 0.85 * np.eye(L) + 0.02 * rng.rand(L, L)

        def ambiguous(rng):
            # Barely-there diagonal preference, lots of flat noise.
            return 0.30 * np.eye(L) + 0.22 * rng.rand(L, L)

        rng = np.random.RandomState(20)
        pp = {}
        for i in range(n):
            for j in range(i + 1, n):
                # The (0,1) pair is the ambiguous one; all others are sharp.
                pp[(i, j)] = ambiguous(rng) if (i, j) == (0, 1) else sharp(rng)

        out = consistency_transform(pp, n_iters=1, n_seqs=n)

        def diag_to_off(m):
            diag = np.trace(m)
            off = m.sum() - diag
            return diag / off

        amb = (0, 1)
        raw_ratio = diag_to_off(pp[amb])
        new_ratio = diag_to_off(out[amb])
        assert new_ratio > raw_ratio, (raw_ratio, new_ratio)

    def test_no_renormalization(self):
        """Transform must NOT renormalize: output is a plain average, so a
        uniform-rows input does not become row-stochastic."""
        pp = _make_random_posteriors([3, 3, 3], seed=21)
        out = consistency_transform(pp, n_iters=1)
        # Generic random sub-stochastic input -> output rows should not all
        # sum to 1 (no normalization applied).
        any_nonunit = False
        for a in out.values():
            if not np.allclose(a.sum(axis=1), 1.0):
                any_nonunit = True
        assert any_nonunit


class TestIntegration:
    def test_sequence_annealing_with_consistency(self):
        """sequence_annealing with consistency_iters>0 runs end-to-end and
        returns a valid MSA (each residue assigned a distinct column)."""
        lengths = [3, 4, 3]
        pp = _make_random_posteriors(lengths, seed=30)
        # Add diagonal structure so there is something to align.
        for (i, j) in pp:
            m = pp[(i, j)]
            n = min(m.shape)
            m[np.arange(n), np.arange(n)] += 0.4

        col_off, ncols_off = sequence_annealing(
            3, lengths, pp, n_iterations=2, consistency_iters=0)
        col_on, ncols_on = sequence_annealing(
            3, lengths, pp, n_iterations=2, consistency_iters=1)

        # Both produce valid alignments.
        for col_assignments, ncols in [(col_off, ncols_off),
                                       (col_on, ncols_on)]:
            assert len(col_assignments) == 3
            for i in range(3):
                ca = col_assignments[i]
                assert len(ca) == lengths[i]
                # Each residue gets a distinct column within its sequence.
                assert len(set(int(c) for c in ca)) == lengths[i]
                for c in ca:
                    assert 0 <= int(c) < ncols

    def test_consistency_does_not_mutate_input(self):
        pp = _make_random_posteriors([3, 4], seed=31)
        before = {k: v.copy() for k, v in pp.items()}
        _ = consistency_transform(pp, n_iters=1)
        sequence_annealing(2, [3, 4], pp, n_iterations=1, consistency_iters=2)
        for k in pp:
            assert np.array_equal(pp[k], before[k])

    def test_empty_input(self):
        assert consistency_transform({}) == {}

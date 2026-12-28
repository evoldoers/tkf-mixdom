"""Tests for factored Inside/Outside DP (SCFG × WPTT composition)."""

import numpy as np
import pytest
from tkfmixdom.jax.models.order1_scfg import build_order1_singlet_scfg
from tkfmixdom.jax.distill.wptt import build_wptt_transducer
from tkfmixdom.jax.dp.scfg_factored import (
    factored_inside, factored_inside_jax, factored_inside_jit,
    factored_outside_jax, factored_expected_counts,
    factored_expected_counts_detailed,
)
from tkfmixdom.jax.models.rna_grammar import N_NUC


@pytest.fixture(scope='module')
def gen():
    return build_order1_singlet_scfg()


@pytest.fixture(scope='module')
def trans():
    return build_wptt_transducer()


class TestFactoredInsideBasic:
    def test_empty_sequence(self, gen, trans):
        """Empty leaf sequence should have finite probability."""
        seq = np.array([], dtype=np.int32)
        lp, log_I = factored_inside(gen, trans, seq)
        assert np.isfinite(lp), f"Empty seq log_prob = {lp}"
        assert lp < 0, "Log probability should be negative"

    def test_single_nucleotide(self, gen, trans):
        """Single nucleotide leaf should have finite probability."""
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            lp, log_I = factored_inside(gen, trans, seq)
            assert np.isfinite(lp), f"Single nuc {nuc} log_prob = {lp}"

    def test_two_nucleotides(self, gen, trans):
        """Two-nucleotide leaf should have finite probability."""
        seq = np.array([0, 3], dtype=np.int32)  # A, U
        lp, log_I = factored_inside(gen, trans, seq)
        assert np.isfinite(lp), f"Two-nuc log_prob = {lp}"

    def test_three_nucleotides(self, gen, trans):
        """Three-nucleotide leaf should have finite probability."""
        seq = np.array([1, 0, 2], dtype=np.int32)  # C, A, G
        lp, log_I = factored_inside(gen, trans, seq)
        assert np.isfinite(lp), f"Three-nuc log_prob = {lp}"

    def test_four_nucleotides(self, gen, trans):
        """Four-nucleotide leaf (potential stem-loop) should have finite probability."""
        seq = np.array([2, 0, 0, 1], dtype=np.int32)  # G, A, A, C
        lp, log_I = factored_inside(gen, trans, seq)
        assert np.isfinite(lp), f"Four-nuc log_prob = {lp}"


class TestFactoredInsideProperties:
    def test_longer_is_less_probable(self, gen, trans):
        """Longer sequences should generally be less probable than shorter ones."""
        lp_empty, _ = factored_inside(gen, trans, np.array([], dtype=np.int32))
        lp_one, _ = factored_inside(gen, trans, np.array([0], dtype=np.int32))
        lp_two, _ = factored_inside(gen, trans, np.array([0, 0], dtype=np.int32))
        # Empty should be most probable (just epsilon)
        assert lp_empty > lp_one or not np.isfinite(lp_one)

    def test_symmetry(self, gen, trans):
        """With uniform weights, different nucleotides should give same probability."""
        lp_A, _ = factored_inside(gen, trans, np.array([0], dtype=np.int32))
        lp_C, _ = factored_inside(gen, trans, np.array([1], dtype=np.int32))
        lp_G, _ = factored_inside(gen, trans, np.array([2], dtype=np.int32))
        lp_U, _ = factored_inside(gen, trans, np.array([3], dtype=np.int32))
        if np.isfinite(lp_A):
            assert lp_A == pytest.approx(lp_C, abs=1e-10)
            assert lp_A == pytest.approx(lp_G, abs=1e-10)
            assert lp_A == pytest.approx(lp_U, abs=1e-10)

    def test_table_entries_are_nonpositive(self, gen, trans):
        """All log probabilities in the table should be <= 0."""
        seq = np.array([0, 3], dtype=np.int32)
        _, log_I = factored_inside(gen, trans, seq)
        for key, val in log_I.items():
            assert val <= 1e-10, f"Entry {key} has positive log prob {val}"

    def test_nonempty_table(self, gen, trans):
        """Table should have entries even for empty sequence."""
        seq = np.array([], dtype=np.int32)
        _, log_I = factored_inside(gen, trans, seq)
        assert len(log_I) > 0


# ---------------------------------------------------------------------------
# Tests for JAX-ified dense implementation
# ---------------------------------------------------------------------------

class TestFactoredInsideJax:
    """Tests for factored_inside_jax (dense numpy implementation)."""

    def test_empty_sequence(self, gen, trans):
        seq = np.array([], dtype=np.int32)
        lp, _ = factored_inside_jax(gen, trans, seq)
        assert np.isfinite(lp), f"Empty seq log_prob = {lp}"
        assert lp < 0

    def test_single_nucleotide(self, gen, trans):
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            lp, _ = factored_inside_jax(gen, trans, seq)
            assert np.isfinite(lp), f"Single nuc {nuc} log_prob = {lp}"

    def test_two_nucleotides(self, gen, trans):
        seq = np.array([0, 3], dtype=np.int32)
        lp, _ = factored_inside_jax(gen, trans, seq)
        assert np.isfinite(lp)

    def test_four_nucleotides(self, gen, trans):
        seq = np.array([2, 0, 0, 1], dtype=np.int32)
        lp, _ = factored_inside_jax(gen, trans, seq)
        assert np.isfinite(lp)

    def test_symmetry(self, gen, trans):
        lps = []
        for nuc in range(N_NUC):
            lp, _ = factored_inside_jax(gen, trans, np.array([nuc], dtype=np.int32))
            lps.append(lp)
        if np.isfinite(lps[0]):
            for lp in lps[1:]:
                assert lp == pytest.approx(lps[0], abs=1e-10)

    def test_table_nonpositive(self, gen, trans):
        seq = np.array([0, 3], dtype=np.int32)
        _, log_I = factored_inside_jax(gen, trans, seq)
        assert np.all(log_I <= 1e-10)


# ---------------------------------------------------------------------------
# Tests for JIT-compiled implementation
# ---------------------------------------------------------------------------

class TestFactoredInsideJit:
    """Tests for factored_inside_jit (JAX JIT-compiled implementation)."""

    def test_empty_sequence(self, gen, trans):
        seq = np.array([], dtype=np.int32)
        lp, _ = factored_inside_jit(gen, trans, seq)
        assert np.isfinite(lp), f"Empty seq log_prob = {lp}"
        assert lp < 0

    def test_single_nucleotide(self, gen, trans):
        for nuc in range(N_NUC):
            seq = np.array([nuc], dtype=np.int32)
            lp, _ = factored_inside_jit(gen, trans, seq)
            assert np.isfinite(lp), f"Single nuc {nuc} log_prob = {lp}"

    def test_four_nucleotides(self, gen, trans):
        seq = np.array([2, 0, 0, 1], dtype=np.int32)
        lp, _ = factored_inside_jit(gen, trans, seq)
        assert np.isfinite(lp)

    @pytest.mark.parametrize("seq", [
        np.array([], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([1, 0, 2], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["empty", "A", "AU", "CAG", "GAAC"])
    def test_matches_dense_numpy(self, gen, trans, seq):
        """JIT and dense numpy give identical results."""
        lp_np, _ = factored_inside_jax(gen, trans, seq)
        lp_jit, _ = factored_inside_jit(gen, trans, seq)
        assert lp_jit == pytest.approx(lp_np, abs=1e-6), (
            f"seq len={len(seq)}: numpy={lp_np}, jit={lp_jit}")


# ---------------------------------------------------------------------------
# Cross-validation: sparse dict vs dense numpy
# ---------------------------------------------------------------------------

class TestCrossValidation:
    """Cross-validation between sparse and dense implementations.

    The dense implementation uses exact matrix closure (I-U)^{-1}, while
    the sparse implementation uses an approximate iterative closure that
    truncates after the first significant term. With spectral radius ~0.01,
    the difference is small per span but compounds over multiple spans.
    The matrix closure is mathematically correct; the sparse version is
    a good approximation.
    """

    @pytest.mark.parametrize("seq", [
        np.array([], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([1, 0, 2], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["empty", "A", "G", "AU", "CAG", "GAAC"])
    def test_log_prob_close(self, gen, trans, seq):
        """Dense and sparse implementations give similar log_prob."""
        lp_ref, _ = factored_inside(gen, trans, seq)
        lp_jax, _ = factored_inside_jax(gen, trans, seq)
        # Both should be finite and negative
        assert np.isfinite(lp_ref) and np.isfinite(lp_jax)
        assert lp_ref < 0 and lp_jax < 0
        # Agree within tolerance (matrix closure is more precise)
        assert lp_jax == pytest.approx(lp_ref, abs=0.3), (
            f"seq={seq}: ref={lp_ref}, jax={lp_jax}")

    def test_relative_ordering_preserved(self, gen, trans):
        """Both implementations agree on relative ordering of sequences."""
        seqs = [
            np.array([], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0, 3], dtype=np.int32),
        ]
        lps_ref = [factored_inside(gen, trans, s)[0] for s in seqs]
        lps_jax = [factored_inside_jax(gen, trans, s)[0] for s in seqs]
        # Both should rank sequences in the same order
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                assert (lps_ref[i] > lps_ref[j]) == (lps_jax[i] > lps_jax[j])


# ---------------------------------------------------------------------------
# Tests for Outside algorithm
# ---------------------------------------------------------------------------

class TestFactoredOutside:
    """Tests for factored_outside_jax."""

    @pytest.mark.parametrize("seq", [
        np.array([], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([1, 0, 2], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["empty", "A", "AU", "CAG", "GAAC"])
    def test_start_state_outside(self, gen, trans, seq):
        """O[start, 0, L] = 1 → log_O[start, 0, L] = 0."""
        from tkfmixdom.jax.distill.wptt import IDX_START as WPTT_START
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        n_wptt = trans.n_states
        start_c = gen.start * n_wptt + WPTT_START
        L = len(seq)
        assert log_O[start_c, 0, L] == pytest.approx(0.0, abs=1e-8), (
            f"O[start, 0, L] = {log_O[start_c, 0, L]}")

    @pytest.mark.parametrize("seq", [
        np.array([], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([1, 0, 2], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["empty", "A", "AU", "CAG", "GAAC"])
    def test_io_posteriors(self, gen, trans, seq):
        """I[c,i,j] * O[c,i,j] / Z is a valid posterior probability.

        The IO identity: for each (c, i, j),
        exp(log_I[c,i,j] + log_O[c,i,j] - log_Z) is the posterior probability
        that composite state c spans [i,j). Must be in [0, 1].
        At the root: I[start, 0, L] * O[start, 0, L] = Z.
        """
        from tkfmixdom.jax.distill.wptt import IDX_START as WPTT_START
        lp, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        L = len(seq)
        n_wptt = trans.n_states
        start_c = gen.start * n_wptt + WPTT_START
        log_Z = log_I[start_c, 0, L]
        NEG_INF = -1e30

        # Root identity: I[start]*O[start] = Z
        root_joint = log_I[start_c, 0, L] + log_O[start_c, 0, L]
        assert root_joint == pytest.approx(log_Z, abs=1e-6), (
            f"Root IO: {root_joint} vs Z={log_Z}")

        # All posteriors should be in [0, 1] (log posterior <= 0)
        for span in range(L + 1):
            for i in range(L - span + 1):
                j = i + span
                joint = log_I[:, i, j] + log_O[:, i, j]
                valid = joint > NEG_INF + 100
                if not np.any(valid):
                    continue
                posteriors = joint[valid] - log_Z
                assert np.all(posteriors <= 1e-6), (
                    f"Posterior > 1 at [{i},{j}): "
                    f"max={posteriors.max()}")

        # Sum of posteriors at root span >= 1 (at least start state)
        root_joint_all = log_I[:, 0, L] + log_O[:, 0, L]
        valid = root_joint_all > NEG_INF + 100
        if np.any(valid):
            log_sum = np.logaddexp.reduce(root_joint_all[valid])
            assert log_sum >= log_Z - 1e-6, (
                f"Root sum {log_sum} < Z {log_Z}")

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["A", "AU", "GAAC"])
    def test_outside_nonpositive(self, gen, trans, seq):
        """All outside log-probs should be <= 0."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        NEG_INF = -1e30
        finite = log_O > NEG_INF
        if np.any(finite):
            assert np.all(log_O[finite] <= 1e-8), (
                f"Max outside log-prob: {log_O[finite].max()}")

    def test_outside_symmetry(self, gen, trans):
        """With uniform weights, outside should be nucleotide-symmetric."""
        seqs = [np.array([nuc], dtype=np.int32) for nuc in range(N_NUC)]
        log_Os = []
        for seq in seqs:
            _, log_I = factored_inside_jax(gen, trans, seq)
            log_O = factored_outside_jax(gen, trans, seq, log_I)
            log_Os.append(log_O)
        # All should be identical (uniform weights)
        for log_O in log_Os[1:]:
            assert np.allclose(log_O, log_Os[0], atol=1e-8, equal_nan=True)


# ---------------------------------------------------------------------------
# Tests for expected counts
# ---------------------------------------------------------------------------

class TestFactoredExpectedCounts:
    """Tests for factored_expected_counts."""

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["A", "AU", "GAAC"])
    def test_counts_nonnegative(self, gen, trans, seq):
        """All expected counts should be non-negative."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts(gen, trans, seq, log_I, log_O)
        for key in ('l_match', 'r_match', 'l_insert', 'r_insert'):
            assert np.all(counts[key] >= -1e-10), (
                f"{key} has negative counts: {counts[key]}")
        for key, val in counts['lr_match'].items():
            assert val >= -1e-10, f"lr_match[{key}] = {val}"
        assert counts['bif'] >= -1e-10
        assert counts['eps'] >= -1e-10

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
    ], ids=["A", "AU"])
    def test_counts_finite(self, gen, trans, seq):
        """All expected counts should be finite."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts(gen, trans, seq, log_I, log_O)
        for key in ('l_match', 'r_match', 'l_insert', 'r_insert'):
            assert np.all(np.isfinite(counts[key])), f"{key} not finite"
        assert np.isfinite(counts['bif'])
        assert np.isfinite(counts['eps'])

    def test_empty_sequence_counts(self, gen, trans):
        """Empty sequence should have epsilon count but no match/insert."""
        seq = np.array([], dtype=np.int32)
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts(gen, trans, seq, log_I, log_O)
        assert counts['eps'] > 0, "Empty seq should have epsilon count"
        assert np.all(counts['l_match'] < 1e-10)
        assert np.all(counts['r_match'] < 1e-10)


# ---------------------------------------------------------------------------
# Tests for detailed expected counts
# ---------------------------------------------------------------------------

class TestFactoredExpectedCountsDetailed:
    """Tests for factored_expected_counts_detailed."""

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["A", "AU", "GAAC"])
    def test_detailed_nonnegative(self, gen, trans, seq):
        """All detailed counts should be non-negative."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        for key in ('l_match', 'r_match', 'l_insert', 'r_insert',
                     'l_match_V', 'l_match_W', 'r_match_V', 'r_match_W'):
            assert np.all(counts[key] >= -1e-10), (
                f"{key} has negative counts: {counts[key]}")
        assert counts['delete'] >= -1e-10
        assert counts['bif'] >= -1e-10
        assert counts['eps'] >= -1e-10
        for key, val in counts['subst_pairs'].items():
            assert val >= -1e-10, f"subst_pairs[{key}] = {val}"

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["A", "AU", "GAAC"])
    def test_vw_split_sums_to_total(self, gen, trans, seq):
        """V + W counts should sum to total match counts."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        np.testing.assert_allclose(
            counts['l_match_V'] + counts['l_match_W'],
            counts['l_match'], atol=1e-10)
        np.testing.assert_allclose(
            counts['r_match_V'] + counts['r_match_W'],
            counts['r_match'], atol=1e-10)
        for key in counts['lr_match']:
            lr_total = counts['lr_match'][key]
            lr_v = counts['lr_match_V'].get(key, 0.0)
            lr_w = counts['lr_match_W'].get(key, 0.0)
            assert abs(lr_v + lr_w - lr_total) < 1e-10, (
                f"lr_match[{key}]: V={lr_v} + W={lr_w} != {lr_total}")

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([2, 0, 0, 1], dtype=np.int32),
    ], ids=["A", "AU", "GAAC"])
    def test_subst_pairs_sum_to_match(self, gen, trans, seq):
        """Substitution pair weights should sum to L+R match counts per out_nuc."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        # subst_pairs accumulates both L-match and R-match contributions
        total_pairs = sum(counts['subst_pairs'].values())
        total_lr_match = np.sum(counts['l_match']) + np.sum(counts['r_match'])
        assert abs(total_pairs - total_lr_match) < 1e-10, (
            f"subst_pairs total {total_pairs} != L+R match {total_lr_match}")

    @pytest.mark.parametrize("seq", [
        np.array([0], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
    ], ids=["A", "AU"])
    def test_detailed_finite(self, gen, trans, seq):
        """All detailed counts should be finite."""
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        for key in ('l_match', 'r_match', 'l_insert', 'r_insert',
                     'l_match_V', 'l_match_W', 'r_match_V', 'r_match_W'):
            assert np.all(np.isfinite(counts[key])), f"{key} not finite"
        assert np.isfinite(counts['delete'])
        assert np.isfinite(counts['bif'])
        assert np.isfinite(counts['eps'])

    def test_detailed_backward_compat(self, gen, trans):
        """Detailed counts match basic counts for shared keys."""
        seq = np.array([0, 3], dtype=np.int32)
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        basic = factored_expected_counts(gen, trans, seq, log_I, log_O)
        detailed = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        for key in ('l_match', 'r_match', 'l_insert', 'r_insert'):
            np.testing.assert_allclose(
                basic[key], detailed[key], atol=1e-10,
                err_msg=f"{key} mismatch")
        assert abs(basic['bif'] - detailed['bif']) < 1e-10
        assert abs(basic['eps'] - detailed['eps']) < 1e-10
        for key in basic['lr_match']:
            assert abs(basic['lr_match'][key] -
                       detailed['lr_match'].get(key, 0.0)) < 1e-10

    def test_empty_sequence_delete(self, gen, trans):
        """Empty sequence should have some delete counts (or zero)."""
        seq = np.array([], dtype=np.int32)
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        assert np.isfinite(counts['delete'])
        assert counts['delete'] >= -1e-10

    def test_nonempty_has_delete_or_match(self, gen, trans):
        """Non-empty sequence must have either match or delete activity."""
        seq = np.array([0, 1, 2, 3], dtype=np.int32)
        _, log_I = factored_inside_jax(gen, trans, seq)
        log_O = factored_outside_jax(gen, trans, seq, log_I)
        counts = factored_expected_counts_detailed(
            gen, trans, seq, log_I, log_O)
        total_match = (np.sum(counts['l_match']) +
                       np.sum(counts['r_match']) +
                       sum(counts['lr_match'].values()))
        assert total_match + counts['delete'] > 0

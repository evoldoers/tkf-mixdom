"""Diagnostic and regression tests for FSA sequence annealing.

Tests cover the AMAP-style DAG column merging with cycle detection,
reinsertion DP, and end-to-end alignment quality on BAliBASE.

HISTORY:
========
The original implementation used a union-find column merging that did
not properly detect ordering cycles, producing non-monotonic column
assignments that scrambled residue order (SP=0.041 on BAliBASE).

FIX: Replaced with AMAP-style DAG merging using BFS cycle detection
(Pearce-Kelly) and topological sort for column ordering. Now achieves
SP=0.94 on BB11001.
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from tkfmixdom.jax.tree.fsa_anneal import (
    pairwise_posteriors_tkf92,
    sequence_annealing,
    fsa_align,
    _build_initial_alignment,
    _score_alignment,
    _remove_sequence,
    _reinsert_sequence,
    compute_pairwise_posteriors,
    select_pairs_full,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.core.params import S, M, I, D, E

AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
AA_CHARS = "ACDEFGHIKLMNPQRSTVWY"


def encode(seq_str):
    """Encode a protein sequence string to integer array."""
    return jnp.array([AA_MAP[c] for c in seq_str], dtype=jnp.int32)


def decode_msa_row(row):
    """Decode an MSA row (integer array with -1=gap) to string."""
    return ''.join(AA_CHARS[c] if 0 <= c < 20 else '-' for c in row)


def check_monotonicity(col_assignments, n_seqs):
    """Check that all column assignments are strictly increasing."""
    violations = []
    for i in range(n_seqs):
        ca = col_assignments[i]
        for k in range(1, len(ca)):
            if ca[k] <= ca[k - 1]:
                violations.append((i, k, ca[k - 1], ca[k]))
    return violations


# ============================================================
# Monotonicity: cycle detection prevents ordering violations
# ============================================================

class TestInitialAlignmentMonotonicity:
    """Tests that _build_initial_alignment always produces monotonic columns."""

    def test_crossed_posteriors_stay_monotonic(self):
        """Crossed posteriors: cycle detection should reject conflicting merges.

        seq 0: length 4
        seq 2: length 4
        Posteriors say seq0[0]~seq2[2] and seq0[2]~seq2[0] (crossed).
        The cycle detection must reject at least one of these, keeping
        all column assignments monotonic.
        """
        n_seqs = 3
        seq_lengths = [4, 4, 4]

        post_01 = np.eye(4) * 0.9
        post_02 = np.zeros((4, 4))
        post_02[0, 2] = 0.95  # seq0[0] aligns to seq2[2]
        post_02[1, 3] = 0.95  # seq0[1] aligns to seq2[3]
        post_02[2, 0] = 0.95  # seq0[2] aligns to seq2[0] -- CROSSES
        post_02[3, 1] = 0.95  # seq0[3] aligns to seq2[1] -- CROSSES

        pair_posteriors = {(0, 1): post_01, (0, 2): post_02}
        col_assignments = _build_initial_alignment(n_seqs, seq_lengths, pair_posteriors)

        violations = check_monotonicity(col_assignments, n_seqs)
        assert len(violations) == 0, \
            f"Crossed posteriors should not cause violations: {violations}"

    def test_diagonal_posteriors_are_monotonic(self):
        """Diagonal (non-crossed) posteriors should produce monotonic columns."""
        n_seqs = 3
        seq_lengths = [5, 5, 5]
        post = np.eye(5) * 0.9
        pair_posteriors = {(0, 1): post, (0, 2): post, (1, 2): post}

        col_assignments = _build_initial_alignment(n_seqs, seq_lengths, pair_posteriors)
        violations = check_monotonicity(col_assignments, n_seqs)
        assert len(violations) == 0, f"Unexpected violations: {violations}"

    def test_many_sequences_monotonic(self):
        """Monotonicity holds for 6 sequences with random shifted posteriors."""
        rng = np.random.RandomState(42)
        n_seqs = 6
        seq_lengths = [10] * n_seqs
        pair_posteriors = {}
        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                post = np.zeros((10, 10))
                shift = rng.randint(-2, 3)
                for k in range(10):
                    kk = k + shift
                    if 0 <= kk < 10:
                        post[k, kk] = 0.7 + rng.random() * 0.2
                pair_posteriors[(i, j)] = post
        col_assignments = _build_initial_alignment(n_seqs, seq_lengths, pair_posteriors)
        violations = check_monotonicity(col_assignments, n_seqs)
        assert len(violations) == 0, f"Violations: {violations}"


# ============================================================
# Regression: non-monotonic columns would scramble MSA output
# ============================================================

class TestMSAScrambling:
    """Regression: non-monotonic columns would scramble residue order."""

    def test_nonmonotonic_columns_scramble_residues(self):
        """Demonstrates why monotonic columns are essential.

        With non-monotonic col_assignments [2,3,0,1], fsa_align would
        produce "DEAC" instead of "ACDE". This is a regression test
        to ensure the failure mode is understood.
        """
        col_assignments_bad = np.array([2, 3, 0, 1])

        msa_length = 4
        seq = np.array([0, 1, 2, 3])  # "ACDE"
        row = np.full(msa_length, -1, dtype=np.int32)
        for k in range(len(seq)):
            row[col_assignments_bad[k]] = int(seq[k])

        expected_scrambled = np.array([2, 3, 0, 1])  # D, E, A, C
        np.testing.assert_array_equal(row, expected_scrambled,
            err_msg="Scrambling not as expected")


# ============================================================
# Pairwise posteriors quality (not buggy)
# ============================================================

class TestPairwisePosteriorQuality:
    """Verify that pairwise posteriors are correct (not the source of the bug)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q, self.pi = rate_matrix_lg()

    def test_identical_sequences_diagonal_dominance(self):
        """Identical sequences: diagonal posteriors should be near 1."""
        seq = encode("ACDEFGHIKLMNPQRSTVWY")
        mp, tau, lp = pairwise_posteriors_tkf92(
            seq, seq, 0.02, 0.05, 0.5, self.Q, self.pi, n_newton=5)
        diag = np.diag(mp)
        assert diag.mean() > 0.8, f"Diagonal mean too low: {diag.mean():.4f}"

    def test_one_deletion_posteriors(self):
        """Sequences differing by one deletion should align correctly."""
        seq1 = encode("ACDEF")
        seq2 = encode("ACEF")
        mp, tau, lp = pairwise_posteriors_tkf92(
            seq1, seq2, 0.02, 0.05, 0.5, self.Q, self.pi, n_newton=5)

        expected_pairs = [(0, 0), (1, 1), (3, 2), (4, 3)]
        for (ri, rj) in expected_pairs:
            assert mp[ri, rj] > 0.3, \
                f"Expected pair ({ri},{rj}) has low posterior: {mp[ri, rj]:.4f}"

    def test_posterior_row_sums(self):
        """Row sums of match posteriors should be close to 1 for identical seqs."""
        seq = encode("ACDEFGHIKLMNPQRSTVWY")
        mp, tau, lp = pairwise_posteriors_tkf92(
            seq, seq, 0.02, 0.05, 0.5, self.Q, self.pi, n_newton=5)
        row_sums = mp.sum(axis=1)
        assert row_sums.mean() > 0.7, \
            f"Row sum mean too low ({row_sums.mean():.4f})"


# ============================================================
# Reinsertion DP correctness
# ============================================================

class TestReinsertionDP:
    """Reinsertion DP works correctly on clean (monotonic) inputs."""

    def test_reinsert_into_perfect_alignment(self):
        """Remove seq from perfect alignment and reinsert: should restore it."""
        L = 5
        post = np.eye(L) * 0.95
        pair_posteriors = {(0, 1): post, (0, 2): post, (1, 2): post}

        col_assignments = [np.array([0, 1, 2, 3, 4]),
                           np.array([0, 1, 2, 3, 4]),
                           np.array([0, 1, 2, 3, 4])]

        removed, n_cols = _remove_sequence(col_assignments, 1, 3, [L, L, L])
        result, n_cols_new = _reinsert_sequence(
            list(removed), 1, 3, [L, L, L], pair_posteriors, n_cols)

        np.testing.assert_array_equal(result[0], result[1])

    def test_reinsert_shifted_sequence(self):
        """Reinserting a sequence with deletion picks the right columns."""
        post = np.zeros((5, 4))
        post[0, 0] = 0.9
        post[1, 1] = 0.9
        post[3, 2] = 0.9
        post[4, 3] = 0.9
        pair_posteriors = {(0, 1): post}

        col_assignments = [np.array([0, 1, 2, 3, 4]), None]
        n_cols = 5

        result, n_cols_new = _reinsert_sequence(
            list(col_assignments), 1, 2, [5, 4], pair_posteriors, n_cols)

        ca = result[1]
        for k in range(1, len(ca)):
            assert ca[k] > ca[k - 1], f"Ordering violated: {ca}"

    def test_reinsert_vs_brute_force(self):
        """Reinsertion DP should match brute-force optimal on small case."""
        from itertools import combinations

        n_seqs = 2
        seq_lengths = [5, 4]
        post = np.zeros((5, 4))
        post[0, 0] = 0.9
        post[1, 1] = 0.9
        post[3, 2] = 0.9
        post[4, 3] = 0.9
        pair_posteriors = {(0, 1): post}

        col_assignments = [np.array([0, 1, 2, 3, 4]), None]
        n_cols = 5

        # DP version
        result_dp, _ = _reinsert_sequence(
            [ca.copy() if ca is not None else None for ca in col_assignments],
            1, n_seqs, seq_lengths, pair_posteriors, n_cols)
        score_dp = _score_alignment(result_dp, seq_lengths, pair_posteriors)

        # Brute force: try all strictly increasing 4-element subsets of [0..8]
        best_score = -np.inf
        for combo in combinations(range(n_cols + 4), 4):
            test_ca = [np.array([0, 1, 2, 3, 4]), np.array(combo)]
            score = _score_alignment(test_ca, seq_lengths, pair_posteriors)
            if score > best_score:
                best_score = score

        assert score_dp >= best_score - 1e-6, \
            f"DP score ({score_dp}) < BF score ({best_score})"


# ============================================================
# End-to-end tests with clean (monotonic) data
# ============================================================

class TestEndToEndSimple:
    """End-to-end tests on cases where columns will be monotonic."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q, self.pi = rate_matrix_lg()

    def test_two_identical_sequences(self):
        """Two identical sequences should align perfectly."""
        seqs = {
            'a': np.array([AA_MAP[c] for c in 'ACDEFGHIK'], dtype=np.int32),
            'b': np.array([AA_MAP[c] for c in 'ACDEFGHIK'], dtype=np.int32),
        }
        msa, length = fsa_align(
            seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=3)

        assert length == 9, f"Expected length 9, got {length}"
        for name, row in msa.items():
            n_gaps = sum(1 for c in row if c < 0)
            assert n_gaps == 0, f"Unexpected gaps in {name}"

    def test_single_deletion(self):
        """Three seqs with one deletion: should produce 5 columns."""
        seqs = {
            'a': np.array([AA_MAP[c] for c in 'ACDEF'], dtype=np.int32),
            'b': np.array([AA_MAP[c] for c in 'ACEF'], dtype=np.int32),
            'c': np.array([AA_MAP[c] for c in 'ACDEF'], dtype=np.int32),
        }
        msa, length = fsa_align(
            seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=3)

        np.testing.assert_array_equal(msa['a'], msa['c'],
            err_msg="Identical sequences not aligned identically")


# ============================================================
# BB11001 real-world tests
# ============================================================

class TestBB11001:
    """Tests on real BAliBASE BB11001 family (4 seqs, ~85aa)."""

    BB11001_PATH = os.path.expanduser("~/bio-datasets/data/balibase/bali3/in/BB11001")

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q, self.pi = rate_matrix_lg()
        if not os.path.exists(self.BB11001_PATH):
            pytest.skip("BB11001 file not found")
        self.seqs = self._parse_fasta(self.BB11001_PATH)
        self.int_seqs = self._to_int_seqs(self.seqs)

    def _parse_fasta(self, path):
        seqs = {}
        name = None
        parts = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if name is not None:
                        seqs[name] = ''.join(parts)
                    name = line[1:].split()[0]
                    parts = []
                elif name is not None:
                    parts.append(line)
        if name is not None:
            seqs[name] = ''.join(parts)
        return seqs

    def _to_int_seqs(self, seqs):
        int_seqs = {}
        for name, seq in seqs.items():
            int_seq = [AA_MAP.get(c.upper(), 0) for c in seq if c.upper() in AA_MAP]
            int_seqs[name] = np.array(int_seq, dtype=np.int32)
        return int_seqs

    def test_posteriors_quality(self):
        """Pairwise posteriors on BB11001 should have substantial match signal."""
        names = list(self.int_seqs.keys())
        x = jnp.array(self.int_seqs[names[0]])
        y = jnp.array(self.int_seqs[names[1]])
        mp, tau, lp = pairwise_posteriors_tkf92(
            x, y, 0.02, 0.05, 0.5, self.Q, self.pi, n_newton=5)

        min_len = min(len(x), len(y))
        assert mp.sum() > min_len * 0.3, \
            f"Total match posterior ({mp.sum():.4f}) too low"

    def test_initial_alignment_is_monotonic(self):
        """BB11001 initial alignment should have monotonic column assignments."""
        names = list(self.int_seqs.keys())
        n_seqs = len(names)
        seq_lengths = [len(self.int_seqs[n]) for n in names]

        pairs_all = select_pairs_full(n_seqs)
        pair_posteriors, _ = compute_pairwise_posteriors(
            self.int_seqs, pairs_all, model='tkf92',
            ins_rate=0.02, del_rate=0.05, ext=0.5,
            Q=self.Q, pi=self.pi, n_newton=5)

        col_assignments = _build_initial_alignment(n_seqs, seq_lengths, pair_posteriors)
        violations = check_monotonicity(col_assignments, n_seqs)
        assert len(violations) == 0, \
            f"Ordering violations on BB11001: {violations[:5]}"

    def test_initial_alignment_sp_is_high(self):
        """The initial alignment SP should be high (~0.94)."""
        names = list(self.int_seqs.keys())
        n_seqs = len(names)
        seq_lengths = [len(self.int_seqs[n]) for n in names]

        pairs_all = select_pairs_full(n_seqs)
        pair_posteriors, _ = compute_pairwise_posteriors(
            self.int_seqs, pairs_all, model='tkf92',
            ins_rate=0.02, del_rate=0.05, ext=0.5,
            Q=self.Q, pi=self.pi, n_newton=5)

        col_assignments = _build_initial_alignment(n_seqs, seq_lengths, pair_posteriors)

        # Parse reference for SP computation
        ref_path = os.path.expanduser("~/bio-datasets/data/balibase/bali3pdb/ref/BB11001")
        if not os.path.exists(ref_path):
            pytest.skip("BB11001 reference not found")

        ref_seqs = self._parse_fasta(ref_path)
        ref_len = len(list(ref_seqs.values())[0])

        # Get core columns
        core_cols = []
        for col in range(ref_len):
            chars = [ref_seqs[name][col] for name in names]
            if all(c.isupper() for c in chars):
                core_cols.append(col)

        # Compute SP from column assignments
        total_ref = 0
        total_correct = 0
        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                # Reference pairs
                ri_ref, rj_ref = -1, -1
                ref_pairs = set()
                for col in range(ref_len):
                    if ref_seqs[names[i]][col] != '.':
                        ri_ref += 1
                    if ref_seqs[names[j]][col] != '.':
                        rj_ref += 1
                    if (ref_seqs[names[i]][col].isupper() and
                            ref_seqs[names[j]][col].isupper()):
                        ref_pairs.add((ri_ref, rj_ref))

                # Test pairs from col_assignments
                ca_i = col_assignments[i]
                ca_j = col_assignments[j]
                col_to_ri = {int(c): r for r, c in enumerate(ca_i)}
                col_to_rj = {int(c): r for r, c in enumerate(ca_j)}
                test_pairs = set()
                for col in set(col_to_ri.keys()) & set(col_to_rj.keys()):
                    test_pairs.add((col_to_ri[col], col_to_rj[col]))

                correct = len(ref_pairs & test_pairs)
                total_ref += len(ref_pairs)
                total_correct += correct

        sp = total_correct / max(total_ref, 1)
        assert sp > 0.8, \
            f"Initial alignment SP ({sp:.4f}) unexpectedly low"

    def test_end_to_end_sp(self):
        """Full FSA alignment on BB11001 should achieve SP > 0.5."""
        from tkfmixdom.jax.tree.fsa_anneal import fsa_align

        msa_dict, msa_len = fsa_align(
            self.int_seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=3)

        # Parse reference
        ref_path = os.path.expanduser("~/bio-datasets/data/balibase/bali3pdb/ref/BB11001")
        if not os.path.exists(ref_path):
            pytest.skip("BB11001 reference not found")

        ref_seqs = self._parse_fasta(ref_path)
        ref_len = len(list(ref_seqs.values())[0])
        names = list(self.int_seqs.keys())
        n_seqs = len(names)

        total_ref = 0
        total_correct = 0
        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                ri_ref, rj_ref = -1, -1
                ref_pairs = set()
                for col in range(ref_len):
                    if ref_seqs[names[i]][col] != '.' and ref_seqs[names[i]][col] != '-':
                        ri_ref += 1
                    if ref_seqs[names[j]][col] != '.' and ref_seqs[names[j]][col] != '-':
                        rj_ref += 1
                    if (ref_seqs[names[i]][col].isupper() and
                            ref_seqs[names[j]][col].isupper()):
                        ref_pairs.add((ri_ref, rj_ref))

                col_to_ri = {}
                ri = 0
                for col_idx, c in enumerate(msa_dict[names[i]]):
                    if c >= 0:
                        col_to_ri[col_idx] = ri
                        ri += 1
                col_to_rj = {}
                rj = 0
                for col_idx, c in enumerate(msa_dict[names[j]]):
                    if c >= 0:
                        col_to_rj[col_idx] = rj
                        rj += 1

                test_pairs = set()
                for col_idx in range(msa_len):
                    if col_idx in col_to_ri and col_idx in col_to_rj:
                        test_pairs.add((col_to_ri[col_idx], col_to_rj[col_idx]))

                correct = len(ref_pairs & test_pairs)
                total_ref += len(ref_pairs)
                total_correct += correct

        sp = total_correct / max(total_ref, 1)
        assert sp > 0.5, f"End-to-end SP ({sp:.4f}) too low (target > 0.5)"


# ============================================================
# OXBench regression tests for AMAP sequence annealing
# ============================================================

class TestOXBenchAMAPRegression:
    """Regression tests for the three OXBench families that previously failed.

    Before the AMAP port, these families got SP ~ 0.33-0.34 due to:
    1. Broken sequence annealing (remove/reinsert instead of AMAP merge)
    2. Non-standard amino acids being dropped (shifting position indices)

    After the fix, all three families score SP > 0.95.
    """

    OXBENCH_DIR = os.path.expanduser("~/bio-datasets/data/oxbench/ox")

    @pytest.fixture(autouse=True)
    def setup(self):
        if not os.path.exists(self.OXBENCH_DIR):
            pytest.skip("OXBench data not found")

        self.Q, self.pi = rate_matrix_lg()
        self.in_dir = os.path.join(self.OXBENCH_DIR, "in")
        self.ref_dir = os.path.join(self.OXBENCH_DIR, "ref")

    @staticmethod
    def _parse_fasta(path):
        seqs = {}
        name = None
        parts = []
        with open(path) as f:
            for line in f:
                line = line.rstrip('\n')
                if line.startswith('>'):
                    if name is not None:
                        seqs[name] = ''.join(parts)
                    name = line[1:].split()[0]
                    parts = []
                elif name is not None:
                    parts.append(line)
        if name is not None:
            seqs[name] = ''.join(parts)
        return seqs

    @staticmethod
    def _encode_seq(seq_str):
        """Encode keeping ALL non-gap characters, mapping unknowns to 0."""
        return jnp.array(
            [AA_MAP.get(c, 0) for c in seq_str.upper() if c not in '.-'],
            dtype=jnp.int32)

    def _run_family(self, family_name):
        """Align one OXBench family and compute SP score."""
        in_path = os.path.join(self.in_dir, family_name)
        ref_path = os.path.join(self.ref_dir, family_name)

        if not os.path.exists(in_path) or not os.path.exists(ref_path):
            pytest.skip(f"OXBench family {family_name} not found")

        raw_seqs = self._parse_fasta(in_path)
        int_seqs = {n: self._encode_seq(s) for n, s in raw_seqs.items()}
        names = list(int_seqs.keys())
        n_seqs = len(names)
        seq_lengths = [len(int_seqs[n]) for n in names]

        pairs = select_pairs_full(n_seqs)
        pair_posteriors = {}
        for i, j in pairs:
            x = jnp.asarray(int_seqs[names[i]])
            y = jnp.asarray(int_seqs[names[j]])
            mp, tau, lp = pairwise_posteriors_tkf92(
                x, y, 0.02, 0.05, 0.5, self.Q, self.pi)
            pair_posteriors[(i, j)] = mp

        col_assignments, msa_length = sequence_annealing(
            n_seqs, seq_lengths, pair_posteriors, n_iterations=3)

        # Build aligned strings preserving all characters
        aligned = {}
        for i, name in enumerate(names):
            row = ['-'] * msa_length
            seq_chars = [c for c in raw_seqs[name] if c not in '.-']
            for k in range(len(seq_chars)):
                row[col_assignments[i][k]] = seq_chars[k]
            aligned[name] = ''.join(row)

        # Compute SP score against reference
        ref_aln = self._parse_fasta(ref_path)
        return self._sp_score(aligned, ref_aln, names)

    @staticmethod
    def _sp_score(test_aln, ref_aln, names):
        """Compute SP score (fraction of correctly aligned core pairs)."""
        total_ref = 0
        total_correct = 0
        common = sorted(set(test_aln.keys()) & set(ref_aln.keys()))
        if len(common) < 2:
            return 0.0

        def pos_to_col(aligned_seq):
            mapping = {}
            pos = 0
            for col, c in enumerate(aligned_seq):
                if c not in '.-':
                    mapping[pos] = col
                    pos += 1
            return mapping

        for ii, na in enumerate(common):
            for nb in common[ii + 1:]:
                ref_col_a = pos_to_col(ref_aln[na])
                ref_col_b = pos_to_col(ref_aln[nb])
                test_col_a = pos_to_col(test_aln[na])
                test_col_b = pos_to_col(test_aln[nb])

                ref_cols_a_inv = {}
                for pos, col in ref_col_a.items():
                    c = ref_aln[na][col]
                    if c.isupper():
                        ref_cols_a_inv.setdefault(col, []).append(pos)

                ref_cols_b_inv = {}
                for pos, col in ref_col_b.items():
                    c = ref_aln[nb][col]
                    if c.isupper():
                        ref_cols_b_inv.setdefault(col, []).append(pos)

                for col in set(ref_cols_a_inv.keys()) & set(ref_cols_b_inv.keys()):
                    for pa in ref_cols_a_inv[col]:
                        for pb in ref_cols_b_inv[col]:
                            total_ref += 1
                            ta = test_col_a.get(pa)
                            tb = test_col_b.get(pb)
                            if ta is not None and tb is not None and ta == tb:
                                total_correct += 1

        return total_correct / max(total_ref, 1)

    def test_429s8(self):
        """_429s8: 3 seqs, 58 cols. Previously SP=0.35, should be > 0.95."""
        sp = self._run_family("_429s8")
        assert sp > 0.95, f"_429s8 SP={sp:.4f}, expected > 0.95"

    def test_249t2(self):
        """_249t2: 3 seqs, 253 cols. Previously SP=0.34, should be > 0.93."""
        sp = self._run_family("_249t2")
        assert sp > 0.93, f"_249t2 SP={sp:.4f}, expected > 0.93"

    def test_200t2(self):
        """_200t2: 3 seqs, 561 cols. Previously SP=0.33, should be > 0.95."""
        sp = self._run_family("_200t2")
        assert sp > 0.95, f"_200t2 SP={sp:.4f}, expected > 0.95"

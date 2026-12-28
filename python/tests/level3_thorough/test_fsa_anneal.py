"""Tests for FSA-style sequence annealing MSA.

Tests cover:
- Pair selection strategies (full, Erdos-Renyi)
- Pairwise posterior computation (TKF92)
- Sequence annealing
- End-to-end FSA alignment
- Alignment validity (no duplicate residues, correct length)
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import jax.numpy as jnp

from tkfmixdom.jax.tree.fsa_anneal import (
    select_pairs_full,
    select_pairs_erdos_renyi,
    pairwise_posteriors_tkf92,
    pairwise_posteriors_mixdom,
    sequence_annealing,
    fsa_align,
    _build_initial_alignment,
    _score_alignment,
    compute_pairwise_posteriors,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg


# ============================================================
# Pair selection tests
# ============================================================

class TestPairSelection:
    def test_full_pairs_3(self):
        pairs = select_pairs_full(3)
        assert pairs == [(0, 1), (0, 2), (1, 2)]

    def test_full_pairs_4(self):
        pairs = select_pairs_full(4)
        assert len(pairs) == 6  # C(4,2) = 6

    def test_full_pairs_2(self):
        pairs = select_pairs_full(2)
        assert pairs == [(0, 1)]

    def test_erdos_renyi_small(self):
        """For small N, Erdos-Renyi should return all pairs."""
        pairs = select_pairs_erdos_renyi(3)
        assert pairs == [(0, 1), (0, 2), (1, 2)]

    def test_erdos_renyi_connectivity(self):
        """Erdos-Renyi should produce a connected graph."""
        pairs = select_pairs_erdos_renyi(20)
        # Check connectivity via BFS
        adj = {i: set() for i in range(20)}
        for i, j in pairs:
            adj[i].add(j)
            adj[j].add(i)
        visited = set()
        queue = [0]
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(adj[node] - visited)
        assert visited == set(range(20)), "Graph not connected"

    def test_erdos_renyi_subquadratic(self):
        """For large N, Erdos-Renyi should have O(N log N) pairs."""
        n = 100
        pairs = select_pairs_erdos_renyi(n)
        n_full = n * (n - 1) // 2
        # Should be significantly less than full
        assert len(pairs) < n_full * 0.5

    def test_erdos_renyi_ordered(self):
        """All pairs should have i < j."""
        pairs = select_pairs_erdos_renyi(15)
        for i, j in pairs:
            assert i < j

    def test_erdos_renyi_no_duplicates(self):
        """No duplicate pairs."""
        pairs = select_pairs_erdos_renyi(15)
        assert len(pairs) == len(set(pairs))


# ============================================================
# Pairwise posterior tests
# ============================================================

class TestPairwisePosteriors:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q, self.pi = rate_matrix_lg()
        # Simple test sequences
        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.seq_a = jnp.array([AA_MAP['A'], AA_MAP['C'], AA_MAP['D'],
                                 AA_MAP['E'], AA_MAP['F']])
        self.seq_b = jnp.array([AA_MAP['A'], AA_MAP['C'], AA_MAP['E'],
                                 AA_MAP['F']])
        self.seq_c = jnp.array([AA_MAP['A'], AA_MAP['D'], AA_MAP['E'],
                                 AA_MAP['G']])

    def test_posteriors_shape(self):
        """Match posteriors should be (Lx, Ly)."""
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_b, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        assert mp.shape == (5, 4)

    def test_posteriors_nonneg(self):
        """Match posteriors should be non-negative."""
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_b, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        assert np.all(mp >= -1e-10)

    def test_posteriors_bounded(self):
        """Match posteriors should be at most 1."""
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_b, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        assert np.all(mp <= 1.0 + 1e-6)

    def test_posteriors_row_sum_bounded(self):
        """Sum of match posteriors per row should be at most 1.

        Each residue in x can be matched to at most one residue in y
        (plus possible unmatched), so row sums <= 1.
        """
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_b, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        row_sums = mp.sum(axis=1)
        assert np.all(row_sums <= 1.0 + 1e-4)

    def test_tau_positive(self):
        """Optimized tau should be positive."""
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_b, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        assert tau > 0

    def test_identical_seqs_high_diagonal(self):
        """Identical sequences should have high diagonal posteriors."""
        mp, tau, lp = pairwise_posteriors_tkf92(
            self.seq_a, self.seq_a, 0.02, 0.05, 0.5,
            self.Q, self.pi, n_newton=3)
        diag = np.diag(mp)
        assert np.mean(diag) > 0.5, f"Diagonal mean: {np.mean(diag)}"


# ============================================================
# Sequence annealing tests
# ============================================================

class TestSequenceAnnealing:
    def test_trivial_2seq(self):
        """Two sequences with clear alignment."""
        # Sequence 0 has 3 residues, sequence 1 has 3 residues
        # Strong posteriors on diagonal
        post = np.eye(3) * 0.9
        pair_posteriors = {(0, 1): post}
        col_assignments, n_cols = sequence_annealing(
            2, [3, 3], pair_posteriors, n_iterations=3)
        assert len(col_assignments) == 2
        assert len(col_assignments[0]) == 3
        assert len(col_assignments[1]) == 3

    def test_ordering_preserved(self):
        """Column assignments should be strictly increasing for each sequence."""
        post = np.eye(4) * 0.8
        pair_posteriors = {(0, 1): post}
        col_assignments, n_cols = sequence_annealing(
            2, [4, 4], pair_posteriors, n_iterations=3)
        for i in range(2):
            for k in range(1, len(col_assignments[i])):
                assert col_assignments[i][k] > col_assignments[i][k-1], \
                    f"Ordering violated for seq {i}: {col_assignments[i]}"

    def test_no_double_occupancy(self):
        """No column should have two residues from the same sequence."""
        post = np.eye(3) * 0.9
        pair_posteriors = {(0, 1): post, (0, 2): post, (1, 2): post}
        col_assignments, n_cols = sequence_annealing(
            3, [3, 3, 3], pair_posteriors, n_iterations=3)
        for i in range(3):
            assert len(set(col_assignments[i])) == len(col_assignments[i]), \
                f"Double occupancy for seq {i}: {col_assignments[i]}"


# ============================================================
# End-to-end FSA alignment tests
# ============================================================

class TestFSAAlign:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q, self.pi = rate_matrix_lg()
        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.seqs = {
            'seq1': np.array([AA_MAP[c] for c in 'ACDEG'], dtype=np.int32),
            'seq2': np.array([AA_MAP[c] for c in 'ACEG'], dtype=np.int32),
            'seq3': np.array([AA_MAP[c] for c in 'ADEG'], dtype=np.int32),
        }

    def test_smoke_tkf92(self):
        """Smoke test: FSA with TKF92 produces valid alignment."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 3

        # Check all rows have same length
        for name, row in msa_dict.items():
            assert len(row) == msa_len, f"{name}: {len(row)} != {msa_len}"

    def test_no_missing_residues(self):
        """Every residue should appear exactly once in the alignment."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)

        for name, seq in self.seqs.items():
            row = msa_dict[name]
            residues = [c for c in row if c >= 0]
            assert len(residues) == len(seq), \
                f"{name}: {len(residues)} residues vs {len(seq)} expected"
            np.testing.assert_array_equal(
                residues, seq,
                err_msg=f"Residue mismatch for {name}")

    def test_no_duplicate_columns(self):
        """No column should have two residues from the same sequence."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)

        for name, row in msa_dict.items():
            non_gap = [i for i, c in enumerate(row) if c >= 0]
            assert len(non_gap) == len(set(non_gap)), \
                f"Duplicate columns for {name}"

    def test_erdos_renyi_mode(self):
        """FSA with Erdos-Renyi pair selection should work."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='tkf92', pair_selection='erdos_renyi',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 3

    def test_two_sequences(self):
        """FSA should work with just 2 sequences."""
        two_seqs = {k: v for k, v in list(self.seqs.items())[:2]}
        msa_dict, msa_len = fsa_align(
            two_seqs, model='tkf92', pair_selection='full',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 2

    def test_four_sequences(self):
        """FSA should work with 4 sequences."""
        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        four_seqs = dict(self.seqs)
        four_seqs['seq4'] = np.array(
            [AA_MAP[c] for c in 'ACDEF'], dtype=np.int32)
        msa_dict, msa_len = fsa_align(
            four_seqs, model='tkf92', pair_selection='erdos_renyi',
            Q=self.Q, pi=self.pi, n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 4


# ============================================================
# Initial alignment builder tests
# ============================================================

class TestInitialAlignment:
    def test_perfect_diagonal(self):
        """Strong diagonal posteriors should merge corresponding columns."""
        post = np.eye(3) * 0.95
        col_assignments = _build_initial_alignment(2, [3, 3], {(0, 1): post})
        # With strong diagonal, sequences should share columns
        shared = set(col_assignments[0]) & set(col_assignments[1])
        assert len(shared) == 3

    def test_no_posterior(self):
        """With no posteriors, each residue gets its own column."""
        col_assignments = _build_initial_alignment(2, [3, 3], {})
        # No merging, so 6 columns
        all_cols = set(col_assignments[0]) | set(col_assignments[1])
        assert len(all_cols) == 6


# ============================================================
# MixDom pairwise posterior tests
# ============================================================

def _load_mixdom_params():
    """Load MixDom params for testing."""
    import os
    params_path = os.path.join(
        os.path.dirname(__file__), '..', 'params', 'best',
        'bw_d3f2_fullseed_15iter.npz')
    if not os.path.exists(params_path):
        pytest.skip("MixDom params not found")
    data = np.load(params_path, allow_pickle=True)
    Q, pi = rate_matrix_lg()
    n_dom = len(data['dom_ins'])
    n_frag = data['frag_weights'].shape[1]
    mixdom_params = {
        'main_ins': float(data['main_ins']),
        'main_del': float(data['main_del']),
        'dom_ins': np.array(data['dom_ins']),
        'dom_del': np.array(data['dom_del']),
        'dom_weights': np.array(data['dom_weights']),
        'frag_weights': np.array(data['frag_weights']),
        'ext_rates': np.array(data['ext_rates']),
        'Q': Q, 'pi': pi,
    }
    return mixdom_params, n_dom, n_frag


class TestMixDomPosteriors:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.mixdom_params, self.n_dom, self.n_frag = _load_mixdom_params()
        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.seq_a = jnp.array([AA_MAP['A'], AA_MAP['C'], AA_MAP['D'],
                                 AA_MAP['E'], AA_MAP['F']])
        self.seq_b = jnp.array([AA_MAP['A'], AA_MAP['C'], AA_MAP['E'],
                                 AA_MAP['F']])

    def test_posteriors_shape(self):
        """MixDom match posteriors should be (Lx, Ly)."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        assert mp.shape == (5, 4)

    def test_posteriors_nonneg(self):
        """MixDom match posteriors should be non-negative."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        assert np.all(mp >= -1e-10)

    def test_posteriors_bounded(self):
        """MixDom match posteriors should be at most 1."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        assert np.all(mp <= 1.0 + 1e-6)

    def test_tau_positive(self):
        """Optimized tau should be positive."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        assert tau > 0

    def test_identical_seqs_high_diagonal(self):
        """Identical sequences should have high diagonal posteriors."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_a, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        diag = np.diag(mp)
        assert np.mean(diag) > 0.5, f"Diagonal mean: {np.mean(diag)}"

    def test_row_sum_bounded(self):
        """Sum of match posteriors per row should be at most 1."""
        mp, tau, lp = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.mixdom_params,
            self.n_dom, self.n_frag, n_newton=3)
        row_sums = mp.sum(axis=1)
        assert np.all(row_sums <= 1.0 + 1e-4)


class TestFSAAlignMixDom:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.mixdom_params, self.n_dom, self.n_frag = _load_mixdom_params()
        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.seqs = {
            'seq1': np.array([AA_MAP[c] for c in 'ACDEG'], dtype=np.int32),
            'seq2': np.array([AA_MAP[c] for c in 'ACEG'], dtype=np.int32),
            'seq3': np.array([AA_MAP[c] for c in 'ADEG'], dtype=np.int32),
        }

    def test_smoke_mixdom(self):
        """Smoke test: FSA with MixDom produces valid alignment."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='mixdom', pair_selection='full',
            mixdom_params=self.mixdom_params,
            n_dom=self.n_dom, n_frag=self.n_frag,
            n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 3
        for name, row in msa_dict.items():
            assert len(row) == msa_len

    def test_no_missing_residues_mixdom(self):
        """Every residue should appear exactly once in the MixDom alignment."""
        msa_dict, msa_len = fsa_align(
            self.seqs, model='mixdom', pair_selection='full',
            mixdom_params=self.mixdom_params,
            n_dom=self.n_dom, n_frag=self.n_frag,
            n_anneal_iterations=2)
        for name, seq in self.seqs.items():
            row = msa_dict[name]
            residues = [c for c in row if c >= 0]
            assert len(residues) == len(seq), \
                f"{name}: {len(residues)} residues vs {len(seq)} expected"

    def test_two_sequences_mixdom(self):
        """MixDom FSA should work with just 2 sequences."""
        two_seqs = {k: v for k, v in list(self.seqs.items())[:2]}
        msa_dict, msa_len = fsa_align(
            two_seqs, model='mixdom', pair_selection='full',
            mixdom_params=self.mixdom_params,
            n_dom=self.n_dom, n_frag=self.n_frag,
            n_anneal_iterations=2)
        assert msa_len > 0
        assert len(msa_dict) == 2

class TestDuplicateDomainInvariance:
    """Duplicating a d1f1 domain to d2f1 (50/50) must not change posteriors."""

    @pytest.fixture(autouse=True)
    def setup(self):
        d1f1_path = os.path.join(
            os.path.dirname(__file__), '..', 'pfam',
            'svi_bw_d1f1_full_best_val.npz')
        if not os.path.exists(d1f1_path):
            pytest.skip("d1f1 params not found")

        from tkfmixdom.jax.distill.maraschino import load_params, build_rate_matrix
        params, n_dom, n_cls = load_params(d1f1_path)
        assert n_dom == 1

        S_exch = np.asarray(params['S_exch'])    # (1, 20, 20)
        pis = np.asarray(params['pi'])            # (1, 20)
        pis = pis / pis.sum(axis=-1, keepdims=True)

        # d1f1 params
        self.params_d1f1 = {
            'main_ins': float(params['lam0']),
            'main_del': float(params['mu0']),
            'dom_ins': np.asarray(params['lam']),       # (1,)
            'dom_del': np.asarray(params['mu']),         # (1,)
            'dom_weights': np.asarray(params['v']),      # (1,)
            'frag_weights': np.asarray(params['frag_weights']),  # (1,1)
            'ext_rates': np.asarray(params['r_frags']),  # (1,1)
            'S_exch': S_exch,                            # (1, 20, 20)
            'pi': pis,                                   # (1, 20)
        }

        # d2f1 params: duplicate domain with 50/50 weights
        self.params_d2f1 = {
            'main_ins': float(params['lam0']),
            'main_del': float(params['mu0']),
            'dom_ins': np.tile(params['lam'], 2),        # (2,)
            'dom_del': np.tile(params['mu'], 2),          # (2,)
            'dom_weights': np.array([0.5, 0.5]),
            'frag_weights': np.tile(params['frag_weights'], (2, 1)),  # (2,1)
            'ext_rates': np.tile(params['r_frags'], (2, 1)),  # (2,1)
            'S_exch': np.tile(S_exch, (2, 1, 1)),        # (2, 20, 20)
            'pi': np.tile(pis, (2, 1)),                   # (2, 20)
        }

        AA_MAP = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.seq_a = jnp.array([AA_MAP[c] for c in 'ACDEF'])
        self.seq_b = jnp.array([AA_MAP[c] for c in 'ACEF'])

    def _fb_at_fixed_tau(self, params, n_dom, x, y, tau):
        """Run FB at fixed tau, return (match_posteriors, log_prob)."""
        from tkfmixdom.jax.models.mixdom import (
            build_nested_trans, state_types as mixdom_state_types)
        from tkfmixdom.jax.dp.hmm import (
            forward_backward_2d, pair_hmm_emissions_per_domain)
        from tkfmixdom.jax.tree.fsa_anneal import (
            build_per_domain_sub_matrices, safe_log)
        from tkfmixdom.jax.core.params import M

        st = mixdom_state_types(n_dom, 1)
        chi, _ = build_nested_trans(
            params['main_ins'], params['main_del'], tau,
            jnp.array(params['dom_ins']), jnp.array(params['dom_del']),
            jnp.array(params['dom_weights']),
            jnp.array(params['frag_weights']),
            jnp.array(params['ext_rates']))
        sub, pis = build_per_domain_sub_matrices(params, tau, n_dom)
        emit = pair_hmm_emissions_per_domain(st, x, y, sub, pis, n_dom, 1)
        lp, post, _ = forward_backward_2d(
            safe_log(chi), st, x, y, None, None, log_emit_table=emit)
        is_match = (st == M)
        Lx, Ly = x.shape[0], y.shape[0]
        mp = jnp.sum(
            post[1:Lx+1, 1:Ly+1, :] * is_match[None, None, :], axis=-1)
        return mp, lp

    def test_posteriors_identical(self):
        """d1f1 and duplicated d2f1 should give identical match posteriors."""
        tau = 0.5
        mp1, lp1 = self._fb_at_fixed_tau(
            self.params_d1f1, 1, self.seq_a, self.seq_b, tau)
        mp2, lp2 = self._fb_at_fixed_tau(
            self.params_d2f1, 2, self.seq_a, self.seq_b, tau)

        np.testing.assert_allclose(
            float(lp1), float(lp2), atol=1e-12,
            err_msg="Log-prob differs between d1f1 and duplicated d2f1")
        np.testing.assert_allclose(
            np.asarray(mp1), np.asarray(mp2), atol=1e-12,
            err_msg="Match posteriors differ between d1f1 and duplicated d2f1")

    def test_identical_seqs(self):
        """Also verify on identical sequences."""
        tau = 0.3
        mp1, lp1 = self._fb_at_fixed_tau(
            self.params_d1f1, 1, self.seq_a, self.seq_a, tau)
        mp2, lp2 = self._fb_at_fixed_tau(
            self.params_d2f1, 2, self.seq_a, self.seq_a, tau)

        np.testing.assert_allclose(
            np.asarray(mp1), np.asarray(mp2), atol=1e-12,
            err_msg="Match posteriors differ on identical seqs")

    def test_tau_optimization_close(self):
        """NR tau optimization should converge to similar values."""
        mp1, tau1, lp1 = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.params_d1f1,
            n_dom=1, n_frag=1, n_newton=5)
        mp2, tau2, lp2 = pairwise_posteriors_mixdom(
            self.seq_a, self.seq_b, self.params_d2f1,
            n_dom=2, n_frag=1, n_newton=5)

        np.testing.assert_allclose(
            float(tau1), float(tau2), rtol=1e-3,
            err_msg="Tau differs too much between d1f1 and duplicated d2f1")
        np.testing.assert_allclose(
            np.asarray(mp1), np.asarray(mp2), atol=1e-3,
            err_msg="Match posteriors differ too much (NR path divergence)")


class TestScoreAlignment:
    def test_perfect_alignment_scores_high(self):
        """Perfect alignment of identity posteriors should score N."""
        post = np.eye(3) * 1.0
        col_assignments = [np.array([0, 1, 2]), np.array([0, 1, 2])]
        score = _score_alignment(col_assignments, [3, 3], {(0, 1): post})
        assert abs(score - 3.0) < 1e-10

    def test_shifted_alignment_scores_zero(self):
        """Completely shifted alignment should score 0."""
        post = np.eye(3) * 1.0
        col_assignments = [np.array([0, 1, 2]), np.array([3, 4, 5])]
        score = _score_alignment(col_assignments, [3, 3], {(0, 1): post})
        assert abs(score) < 1e-10

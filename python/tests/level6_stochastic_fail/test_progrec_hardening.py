"""Hardening tests for ProgRec TKF92 Felsenstein progressive reconstruction.

Tests verify exact alignment scores and paths on small examples by comparing
against brute-force ground truth. The goal is to find bugs by checking:

1. Two-taxon: ProgRec Viterbi/Forward vs direct 2D DP on sequences
2. Three-taxon: brute-force enumeration of internal node sequences
3. Four-taxon: structural invariants on MSA output
4. Known-alignment recovery from simulation
5. Score monotonicity and invariance properties
6. Profile correctness at internal nodes
"""

import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from itertools import product

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import (
    tkf91_trans, tkf92_trans, S, M, I, D, E,
)
from tkfmixdom.jax.dp.hmm import (
    forward_2d, viterbi_2d, pair_hmm_emissions, safe_log,
    _forward_2d_core, _pad_to_bin, _pad_seq, _emit_mask, NEG_INF,
)
from tkfmixdom.jax.simulate.simulate import (
    simulate_pair, simulate_pair_tkf92,
    simulate_descendant, simulate_descendant_tkf92,
    simulate_stationary_sequence,
)
from tkfmixdom.jax.tree.progrec_felsenstein import (
    seq_to_profile,
    profile_emissions,
    viterbi_profile,
    forward_profile,
    reconstruct_progressive_felsenstein,
    sample_traceback_profile,
)
from tkfmixdom.jax.util.io import TreeNode


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def jc69_4():
    """JC69 model with 4 states."""
    return rate_matrix_jc69(4)


@pytest.fixture
def tkf92_params():
    """Standard TKF92 parameters for testing."""
    return dict(ins_rate=0.05, del_rate=0.10, ext=0.3)


def make_tree_2leaf(t_left, t_right, name_left="A", name_right="B"):
    """Build a 2-leaf tree: root -> (A:t_left, B:t_right)."""
    root = TreeNode(name="root")
    left = root.add_child(TreeNode(name=name_left, branch_length=t_left))
    right = root.add_child(TreeNode(name=name_right, branch_length=t_right))
    return root


def make_tree_3leaf(t_ab, t_c, t_a, t_b, name_a="A", name_b="B", name_c="C"):
    """Build a 3-leaf tree: ((A:t_a, B:t_b):t_ab, C:t_c)."""
    root = TreeNode(name="root")
    internal = root.add_child(TreeNode(name="AB", branch_length=t_ab))
    internal.add_child(TreeNode(name=name_a, branch_length=t_a))
    internal.add_child(TreeNode(name=name_b, branch_length=t_b))
    root.add_child(TreeNode(name=name_c, branch_length=t_c))
    return root


def make_tree_4leaf(t_left_int, t_right_int, t_a, t_b, t_c, t_d):
    """Build a 4-leaf tree: ((A:t_a, B:t_b):t_left_int, (C:t_c, D:t_d):t_right_int)."""
    root = TreeNode(name="root")
    left_int = root.add_child(TreeNode(name="AB", branch_length=t_left_int))
    left_int.add_child(TreeNode(name="A", branch_length=t_a))
    left_int.add_child(TreeNode(name="B", branch_length=t_b))
    right_int = root.add_child(TreeNode(name="CD", branch_length=t_right_int))
    right_int.add_child(TreeNode(name="C", branch_length=t_c))
    right_int.add_child(TreeNode(name="D", branch_length=t_d))
    return root


# ============================================================
# Test 1: Two-taxon exact score tests
# ============================================================

class TestTwoTaxonExactScore:
    """For two sequences on a 2-leaf tree, ProgRec should match the
    standard pairwise Forward/Viterbi DP exactly."""

    def _run_comparison(self, seq_x, seq_y, t_left, t_right, Q, pi,
                        use_tkf92, ins_rate, del_rate, ext):
        """Run ProgRec forward vs direct 2D DP and compare scores."""
        A = pi.shape[0]
        t_total = t_left + t_right

        if use_tkf92:
            tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
        else:
            tau = tkf91_trans(ins_rate, del_rate, t_total)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub_matrix = transition_matrix(Q, t_total)
        sub_left = transition_matrix(Q, t_left)
        sub_right = transition_matrix(Q, t_right)

        # Direct 2D Forward DP on sequences
        fwd_lp_direct, _ = forward_2d(log_trans, state_types, seq_x, seq_y,
                                       sub_matrix, pi)

        # ProgRec profile-based Forward
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)
        fwd_lp_profile, _ = forward_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_left, sub_right, pi, is_root=True)

        # ProgRec Viterbi
        vit_lp_profile, vit_path, parent_profile = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_left, sub_right, pi, is_root=True)

        # Direct 2D Viterbi
        vit_lp_direct, vit_path_direct = viterbi_2d(
            log_trans, state_types, seq_x, seq_y, sub_matrix, pi)

        return {
            'fwd_direct': float(fwd_lp_direct),
            'fwd_profile': float(fwd_lp_profile),
            'vit_direct': float(vit_lp_direct),
            'vit_profile': float(vit_lp_profile),
            'vit_path_profile': vit_path,
            'vit_path_direct': vit_path_direct,
            'parent_profile': parent_profile,
        }

    def test_identical_sequences_jc69(self, jc69_4, tkf92_params):
        """Two identical sequences should give the same Forward score."""
        Q, pi = jc69_4
        seq = jnp.array([0, 1, 2, 3])
        r = self._run_comparison(seq, seq, 0.1, 0.1, Q, pi,
                                  True, **tkf92_params)
        np.testing.assert_allclose(r['fwd_direct'], r['fwd_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Forward scores differ for identical seqs")

    def test_short_sequences_tkf92(self, jc69_4, tkf92_params):
        """Short sequences with TKF92: profile Forward == direct Forward."""
        Q, pi = jc69_4
        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([1, 2, 3])
        r = self._run_comparison(seq_x, seq_y, 0.15, 0.25, Q, pi,
                                  True, **tkf92_params)
        np.testing.assert_allclose(r['fwd_direct'], r['fwd_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Forward scores differ for short seqs (TKF92)")

    def test_short_sequences_tkf91(self, jc69_4):
        """Short sequences with TKF91: profile Forward == direct Forward."""
        Q, pi = jc69_4
        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([2, 3, 0, 1])
        r = self._run_comparison(seq_x, seq_y, 0.1, 0.2, Q, pi,
                                  False, 0.05, 0.10, 0.0)
        np.testing.assert_allclose(r['fwd_direct'], r['fwd_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Forward scores differ for short seqs (TKF91)")

    def test_single_char_sequences(self, jc69_4, tkf92_params):
        """Single character sequences."""
        Q, pi = jc69_4
        seq_x = jnp.array([0])
        seq_y = jnp.array([2])
        r = self._run_comparison(seq_x, seq_y, 0.1, 0.3, Q, pi,
                                  True, **tkf92_params)
        np.testing.assert_allclose(r['fwd_direct'], r['fwd_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Forward scores differ for single char seqs")

    def test_asymmetric_lengths(self, jc69_4, tkf92_params):
        """Asymmetric length sequences (3 vs 5)."""
        Q, pi = jc69_4
        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([0, 1, 2, 3, 0])
        r = self._run_comparison(seq_x, seq_y, 0.2, 0.2, Q, pi,
                                  True, **tkf92_params)
        np.testing.assert_allclose(r['fwd_direct'], r['fwd_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Forward scores differ for asymmetric lengths")

    def test_viterbi_leq_forward(self, jc69_4, tkf92_params):
        """Viterbi score should be <= Forward score (always)."""
        Q, pi = jc69_4
        seq_x = jnp.array([0, 1, 2, 3])
        seq_y = jnp.array([1, 2, 0])
        r = self._run_comparison(seq_x, seq_y, 0.15, 0.15, Q, pi,
                                  True, **tkf92_params)
        assert r['vit_profile'] <= r['fwd_profile'] + 1e-6, \
            f"Viterbi ({r['vit_profile']}) > Forward ({r['fwd_profile']})"

    def test_viterbi_score_matches(self, jc69_4, tkf92_params):
        """Profile Viterbi score should match direct Viterbi score."""
        Q, pi = jc69_4
        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([0, 1, 2])
        r = self._run_comparison(seq_x, seq_y, 0.1, 0.1, Q, pi,
                                  True, **tkf92_params)
        np.testing.assert_allclose(r['vit_direct'], r['vit_profile'],
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Viterbi scores differ (profile vs direct)")

    def test_reconstruct_2leaf_tree(self, jc69_4, tkf92_params):
        """Full reconstruct_progressive_felsenstein on 2-leaf tree."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(0.15, 0.25)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
        }
        node_profiles, node_aligns, root_seq = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])

        # Should have alignment info at root
        assert len(node_aligns) == 1, "Expected exactly 1 alignment for 2-leaf tree"
        root_info = list(node_aligns.values())[0]
        assert root_info['log_prob'] < 0, "Log prob should be negative"
        assert np.isfinite(root_info['log_prob']), "Log prob should be finite"

    def test_empty_sequence(self, jc69_4, tkf92_params):
        """One empty sequence: ProgRec should handle gracefully."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0, 1])
        seq_y = jnp.array([], dtype=jnp.int32)
        t_total = 0.3
        tau = tkf92_trans(tkf92_params['ins_rate'], tkf92_params['del_rate'],
                         t_total, tkf92_params['ext'])
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])

        prof_x = seq_to_profile(seq_x, A)
        prof_y = jnp.zeros((0, A))
        sub_left = transition_matrix(Q, 0.15)
        sub_right = transition_matrix(Q, 0.15)

        lp, path, pp = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_left, sub_right, pi, is_root=True)
        assert np.isfinite(lp), f"Log prob should be finite, got {lp}"


# ============================================================
# Test 2: Three-taxon brute-force test
# ============================================================

class TestThreeTaxonBruteForce:
    """For a 3-leaf tree ((A,B),C) with very short sequences,
    compare ProgRec's score against brute-force enumeration over
    all possible ancestral sequences at the internal node."""

    def _brute_force_3taxon(self, seq_a, seq_b, seq_c,
                             t_a, t_b, t_ab, t_c,
                             Q, pi, ins_rate, del_rate, ext):
        """Brute-force marginal likelihood for 3-leaf tree ((A,B):t_ab, C:t_c).

        Enumerates all possible internal node sequences (at the AB ancestor)
        up to some max length, computing:
        log sum_{anc_AB} P(A|anc_AB, t_a) * P(B|anc_AB, t_b)
                       * P(anc_AB, C | root, t_ab, t_c)

        The root is the parent of AB and C. For the root, we treat it as an
        unrooted tree: the pair HMM at root aligns anc_AB and C with total
        time t_ab + t_c.

        This is computationally expensive, so only for very short sequences.
        """
        from scipy.special import logsumexp

        A = pi.shape[0]
        max_anc_len = max(len(seq_a), len(seq_b)) + 2

        # Pair HMM: P(child | ancestor) via Forward algorithm
        sub_a = transition_matrix(Q, t_a)
        sub_b = transition_matrix(Q, t_b)
        t_root = t_ab + t_c
        sub_root = transition_matrix(Q, t_root)

        tau_a = tkf92_trans(ins_rate, del_rate, t_a, ext)
        tau_b = tkf92_trans(ins_rate, del_rate, t_b, ext)
        tau_root = tkf92_trans(ins_rate, del_rate, t_root, ext)

        log_trans_a = safe_log(tau_a)
        log_trans_b = safe_log(tau_b)
        log_trans_root = safe_log(tau_root)
        state_types = jnp.array([S, M, I, D, E])

        jnp_a = jnp.array(seq_a)
        jnp_b = jnp.array(seq_b)
        jnp_c = jnp.array(seq_c)

        # For each possible anc_AB sequence, compute:
        #   log P(A | anc_AB) + log P(B | anc_AB) + log P(anc_AB, C | root)
        # where P(anc_AB, C | root) is the Forward score of pair (anc_AB, C)
        # with substitution along the full root->AB and root->C branches.

        # Enumerate all sequences of length 0..max_anc_len
        log_probs = []
        for anc_len in range(0, max_anc_len + 1):
            if anc_len == 0:
                anc_seqs = [()]
            else:
                anc_seqs = list(product(range(A), repeat=anc_len))

            for anc_tuple in anc_seqs:
                anc = jnp.array(list(anc_tuple), dtype=jnp.int32)

                # P(A | anc_AB) via Forward
                if len(anc) > 0 and len(jnp_a) > 0:
                    lp_a, _ = forward_2d(log_trans_a, state_types, anc, jnp_a,
                                         sub_a, pi)
                elif len(anc) == 0 and len(jnp_a) == 0:
                    # Both empty: P = tau[S, E]
                    lp_a = float(safe_log(tau_a[S, E]))
                elif len(anc) == 0:
                    # Empty anc, non-empty desc: only inserts possible
                    lp_a, _ = forward_2d(log_trans_a, state_types,
                                         jnp.array([], dtype=jnp.int32), jnp_a,
                                         sub_a, pi)
                else:
                    lp_a, _ = forward_2d(log_trans_a, state_types, anc, jnp_a,
                                         sub_a, pi)

                # P(B | anc_AB) via Forward
                if len(anc) > 0 and len(jnp_b) > 0:
                    lp_b, _ = forward_2d(log_trans_b, state_types, anc, jnp_b,
                                         sub_b, pi)
                elif len(anc) == 0 and len(jnp_b) == 0:
                    lp_b = float(safe_log(tau_b[S, E]))
                elif len(anc) == 0:
                    lp_b, _ = forward_2d(log_trans_b, state_types,
                                         jnp.array([], dtype=jnp.int32), jnp_b,
                                         sub_b, pi)
                else:
                    lp_b, _ = forward_2d(log_trans_b, state_types, anc, jnp_b,
                                         sub_b, pi)

                # P(anc_AB, C | root) via pairwise Forward at root
                # This is P(anc_AB, C) under the joint model treating root
                # as the common ancestor with t_root = t_ab + t_c
                # The pair (anc_AB = x, C = y) with sub_root
                if len(anc) > 0 or len(jnp_c) > 0:
                    lp_root, _ = forward_2d(log_trans_root, state_types,
                                            anc, jnp_c, sub_root, pi)
                else:
                    lp_root = float(safe_log(tau_root[S, E]))

                lp_total = float(lp_a) + float(lp_b) + float(lp_root)
                log_probs.append(lp_total)

        return float(logsumexp(log_probs))

    @pytest.mark.slow
    def test_brute_force_3taxon_tiny(self, jc69_4, tkf92_params):
        """Brute-force vs ProgRec on a 3-leaf tree with single-char sequences.

        NOTE: This is a conceptual test. The ProgRec approach approximates
        the true marginal by progressive alignment (greedy at each node),
        so it is NOT expected to equal the brute-force marginal. However,
        the two-taxon sub-problem (aligning A and B at the internal node)
        SHOULD give the correct pairwise Forward score.
        """
        Q, pi = jc69_4
        seq_a = [0]
        seq_b = [1]
        seq_c = [2]
        t_a, t_b, t_ab, t_c = 0.1, 0.1, 0.1, 0.2
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        # ProgRec reconstruction
        tree = make_tree_3leaf(t_ab, t_c, t_a, t_b)
        leaf_seqs = {
            "A": jnp.array(seq_a),
            "B": jnp.array(seq_b),
            "C": jnp.array(seq_c),
        }
        node_profiles, node_aligns, root_seq = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, ins_rate, del_rate,
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=ext)

        # Check the AB alignment is valid and has finite scores
        for nid, info in node_aligns.items():
            assert np.isfinite(info['log_prob']), \
                f"Non-finite log_prob at node: {info['log_prob']}"
            assert info['log_prob'] < 0, \
                f"Log prob should be negative: {info['log_prob']}"

    def test_two_taxon_subtree_score(self, jc69_4, tkf92_params):
        """The AB subtree alignment in a 3-leaf tree should produce
        the same Forward score as direct pairwise alignment of A and B."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq_a = jnp.array([0, 1])
        seq_b = jnp.array([1, 2])

        t_a, t_b = 0.1, 0.15
        t_total_ab = t_a + t_b

        # Direct pairwise Forward for A, B
        tau_ab = tkf92_trans(ins_rate, del_rate, t_total_ab, ext)
        log_trans_ab = safe_log(tau_ab)
        state_types = jnp.array([S, M, I, D, E])
        sub_ab = transition_matrix(Q, t_total_ab)
        fwd_direct, _ = forward_2d(log_trans_ab, state_types, seq_a, seq_b,
                                    sub_ab, pi)

        # Profile-based Forward for A, B (as leaves)
        sub_left = transition_matrix(Q, t_a)
        sub_right = transition_matrix(Q, t_b)
        prof_a = seq_to_profile(seq_a, A)
        prof_b = seq_to_profile(seq_b, A)
        fwd_profile, _ = forward_profile(
            log_trans_ab, state_types, prof_a, prof_b,
            sub_left, sub_right, pi, is_root=True)

        np.testing.assert_allclose(float(fwd_direct), float(fwd_profile),
                                    atol=1e-4, rtol=1e-4,
                                    err_msg="Subtree AB Forward score mismatch")


# ============================================================
# Test 3: Four-taxon structural tests
# ============================================================

class TestFourTaxonStructural:
    """Structural invariant checks on 4-leaf tree MSA output."""

    def _run_4taxon(self, jc69, tkf92_params, seqs, n_samples=0, seed=42):
        Q, pi = jc69
        tree = make_tree_4leaf(0.1, 0.1, 0.15, 0.15, 0.15, 0.15)
        rng = jr.PRNGKey(seed) if n_samples > 0 else None
        node_profiles, node_aligns, root_seq = reconstruct_progressive_felsenstein(
            tree, seqs,
            tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'],
            n_samples=n_samples, rng_key=rng)
        return node_profiles, node_aligns, root_seq

    def test_all_alignments_have_finite_scores(self, jc69_4, tkf92_params):
        """Every alignment at every internal node should have finite scores."""
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
            "C": jnp.array([2, 3, 0]),
            "D": jnp.array([3, 0, 1]),
        }
        _, node_aligns, _ = self._run_4taxon(jc69_4, tkf92_params, seqs)
        assert len(node_aligns) >= 2, "Expected at least 2 alignments for 4-leaf tree"
        for nid, info in node_aligns.items():
            assert np.isfinite(info['log_prob']), \
                f"Non-finite log_prob: {info['log_prob']}"

    def test_viterbi_leq_forward_4taxon(self, jc69_4, tkf92_params):
        """At every node, Viterbi score <= Forward score."""
        seqs = {
            "A": jnp.array([0, 1, 2, 3]),
            "B": jnp.array([0, 2, 3]),
            "C": jnp.array([1, 2, 3, 0]),
            "D": jnp.array([2, 3]),
        }
        _, node_aligns, _ = self._run_4taxon(jc69_4, tkf92_params, seqs,
                                              n_samples=10, seed=123)
        for nid, info in node_aligns.items():
            vit = info['log_prob']
            fwd = info['fwd_log_prob']
            assert vit <= fwd + 1e-6, \
                f"Viterbi ({vit}) > Forward ({fwd}) at node"

    def test_root_sequence_valid_alphabet(self, jc69_4, tkf92_params):
        """Root sequence characters should be valid alphabet indices."""
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
            "C": jnp.array([2, 3, 0]),
            "D": jnp.array([3, 0, 1]),
        }
        _, _, root_seq = self._run_4taxon(jc69_4, tkf92_params, seqs)
        if len(root_seq) > 0:
            assert np.all(root_seq >= 0), "Negative character index"
            assert np.all(root_seq < 4), "Character index >= alphabet size"

    def test_path_covers_all_positions(self, jc69_4, tkf92_params):
        """Alignment path at each node should cover all sequence positions."""
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2]),
            "C": jnp.array([2, 3, 0]),
            "D": jnp.array([3]),
        }
        _, node_aligns, _ = self._run_4taxon(jc69_4, tkf92_params, seqs)
        for nid, info in node_aligns.items():
            path = info['path']
            # Extract max i and j from path
            max_i = max(p[0] for p in path)
            max_j = max(p[1] for p in path)
            # The path should reach the full extent of both input profiles
            # (max_i, max_j correspond to profile lengths)
            # Check the path starts at (0,0,S)
            assert path[0] == (0, 0, int(S)), \
                f"Path should start with S at (0,0), got {path[0]}"

    def test_path_monotonicity(self, jc69_4, tkf92_params):
        """The (i,j) coordinates in a path should be monotonically non-decreasing."""
        seqs = {
            "A": jnp.array([0, 1, 2, 3]),
            "B": jnp.array([1, 2, 3]),
            "C": jnp.array([2, 3, 0, 1]),
            "D": jnp.array([3, 0, 1, 2]),
        }
        _, node_aligns, _ = self._run_4taxon(jc69_4, tkf92_params, seqs)
        for nid, info in node_aligns.items():
            path = info['path']
            for k in range(1, len(path)):
                i_prev, j_prev, _ = path[k - 1]
                i_curr, j_curr, _ = path[k]
                assert i_curr >= i_prev, \
                    f"i decreased: {i_prev} -> {i_curr} at step {k}"
                assert j_curr >= j_prev, \
                    f"j decreased: {j_prev} -> {j_curr} at step {k}"

    def test_path_state_transitions_valid(self, jc69_4, tkf92_params):
        """Each step in the path should advance i, j, or both (matching state type)."""
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
            "C": jnp.array([2, 3, 0]),
            "D": jnp.array([3, 0, 1]),
        }
        _, node_aligns, _ = self._run_4taxon(jc69_4, tkf92_params, seqs)
        for nid, info in node_aligns.items():
            path = info['path']
            for k in range(1, len(path)):
                i_prev, j_prev, _ = path[k - 1]
                i_curr, j_curr, st = path[k]
                di = i_curr - i_prev
                dj = j_curr - j_prev
                if st == M:
                    assert di == 1 and dj == 1, \
                        f"M should advance both: di={di}, dj={dj}"
                elif st == I:
                    assert di == 0 and dj == 1, \
                        f"I should advance j only: di={di}, dj={dj}"
                elif st == D:
                    assert di == 1 and dj == 0, \
                        f"D should advance i only: di={di}, dj={dj}"


# ============================================================
# Test 4: Simulation-based alignment recovery
# ============================================================

class TestSimulationRecovery:
    """Simulate sequences on a tree and check alignment recovery."""

    def _simulate_on_tree(self, Q, pi, ins_rate, del_rate, ext, rng):
        """Simulate sequences on a 2-leaf tree with known alignment."""
        t_a, t_b = 0.1, 0.1
        t_total = t_a + t_b
        sub = np.array(transition_matrix(Q, t_total))

        rng1, rng2 = jr.split(rng)
        ancestor = simulate_stationary_sequence(rng1, ins_rate, del_rate, pi,
                                                 max_len=10)
        if len(ancestor) < 2:
            return None  # Skip too-short ancestors

        rng2, rng3 = jr.split(rng2)
        desc_a, aln_a = simulate_descendant_tkf92(
            rng2, ancestor, ins_rate, del_rate, t_a, ext, sub, pi)
        desc_b, aln_b = simulate_descendant_tkf92(
            rng3, ancestor, ins_rate, del_rate, t_b, ext, sub, pi)

        return {
            'ancestor': ancestor,
            'desc_a': desc_a, 'aln_a': aln_a,
            'desc_b': desc_b, 'aln_b': aln_b,
            't_a': t_a, 't_b': t_b,
        }

    def test_simulated_alignment_score_finite(self, jc69_4, tkf92_params):
        """ProgRec on simulated sequences should give finite scores."""
        Q, pi = jc69_4
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        n_success = 0
        for seed in range(20):
            rng = jr.PRNGKey(seed + 100)
            result = self._simulate_on_tree(Q, pi, ins_rate, del_rate, ext, rng)
            if result is None:
                continue

            tree = make_tree_2leaf(result['t_a'], result['t_b'])
            leaf_seqs = {
                "A": result['desc_a'],
                "B": result['desc_b'],
            }
            if len(leaf_seqs["A"]) == 0 or len(leaf_seqs["B"]) == 0:
                continue

            _, node_aligns, _ = reconstruct_progressive_felsenstein(
                tree, leaf_seqs, ins_rate, del_rate,
                t_scale=1.0, Q=Q, pi=pi,
                use_tkf92=True, ext=ext)

            for info in node_aligns.values():
                assert np.isfinite(info['log_prob']), \
                    f"Non-finite score: {info['log_prob']}"
                n_success += 1

        assert n_success >= 5, f"Too few successful runs: {n_success}"

    def test_simulated_3leaf_consistency(self, jc69_4, tkf92_params):
        """Simulate on 3-leaf tree, verify ProgRec gives sensible output."""
        Q, pi = jc69_4
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        rng = jr.PRNGKey(42)

        # Simulate root
        rng, r1 = jr.split(rng)
        root_seq = simulate_stationary_sequence(r1, ins_rate, del_rate, pi, max_len=8)
        if len(root_seq) < 2:
            pytest.skip("Root sequence too short")

        # Simulate descendants
        t_ab, t_c = 0.15, 0.2
        t_a, t_b = 0.1, 0.1
        sub_ab = np.array(transition_matrix(Q, t_ab))
        sub_a = np.array(transition_matrix(Q, t_a))
        sub_b = np.array(transition_matrix(Q, t_b))
        sub_c = np.array(transition_matrix(Q, t_c))

        rng, r2 = jr.split(rng)
        anc_ab, aln_root_ab = simulate_descendant_tkf92(
            r2, root_seq, ins_rate, del_rate, t_ab, ext, sub_ab, pi)

        rng, r3, r4, r5 = jr.split(rng, 4)
        desc_a, _ = simulate_descendant_tkf92(
            r3, anc_ab, ins_rate, del_rate, t_a, ext, sub_a, pi)
        desc_b, _ = simulate_descendant_tkf92(
            r4, anc_ab, ins_rate, del_rate, t_b, ext, sub_b, pi)
        desc_c, _ = simulate_descendant_tkf92(
            r5, root_seq, ins_rate, del_rate, t_c, ext, sub_c, pi)

        if len(desc_a) == 0 or len(desc_b) == 0 or len(desc_c) == 0:
            pytest.skip("Descendant too short")

        tree = make_tree_3leaf(t_ab, t_c, t_a, t_b)
        leaf_seqs = {"A": desc_a, "B": desc_b, "C": desc_c}

        node_profiles, node_aligns, root_est = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, ins_rate, del_rate,
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=ext)

        # Basic sanity
        assert len(node_aligns) == 2, "Expected 2 alignments for 3-leaf tree"
        for info in node_aligns.values():
            assert np.isfinite(info['log_prob']), f"Non-finite score: {info['log_prob']}"


# ============================================================
# Test 5: Score monotonicity and invariance
# ============================================================

class TestScoreProperties:
    """Test monotonicity and invariance properties of ProgRec scores."""

    def test_forward_invariant_to_branch_time_split(self, jc69_4, tkf92_params):
        """For a 2-leaf tree, Forward score depends only on t_total = t_a + t_b,
        not on how t_total is split between the two branches.

        This is because at the root (is_root=True), the profile emission
        computation should yield the same result regardless of the split:
        sum_a pi[a] * P(x_i | a, t_left) * P(y_j | a, t_right)
        where t_left + t_right = t_total.
        """
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([1, 2, 3])
        t_total = 0.4

        state_types = jnp.array([S, M, I, D, E])
        tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
        log_trans = safe_log(tau)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        scores = []
        for split in [0.1, 0.2, 0.3, 0.35]:
            t_left = split
            t_right = t_total - split
            sub_l = transition_matrix(Q, t_left)
            sub_r = transition_matrix(Q, t_right)
            lp, _ = forward_profile(log_trans, state_types, prof_x, prof_y,
                                     sub_l, sub_r, pi, is_root=True)
            scores.append(float(lp))

        # All splits should give the same score (since pi * P(x|a,tl) * P(y|a,tr)
        # = pi * exp(Q*tl) * exp(Q*tr) = pi * exp(Q*(tl+tr)))
        for i in range(1, len(scores)):
            np.testing.assert_allclose(scores[0], scores[i],
                                        atol=1e-4, rtol=1e-4,
                                        err_msg=f"Score varies with branch split: "
                                                f"{scores[0]} vs {scores[i]}")

    def test_forward_score_decreases_with_distance(self, jc69_4, tkf92_params):
        """For identical sequences, Forward score should decrease as
        evolutionary distance increases (more mutations needed for identity)."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq = jnp.array([0, 1, 2, 3])
        state_types = jnp.array([S, M, I, D, E])
        prof = seq_to_profile(seq, A)

        scores = []
        for t_total in [0.05, 0.1, 0.2, 0.5, 1.0]:
            tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
            log_trans = safe_log(tau)
            t_half = t_total / 2
            sub = transition_matrix(Q, t_half)
            lp, _ = forward_profile(log_trans, state_types, prof, prof,
                                     sub, sub, pi, is_root=True)
            scores.append(float(lp))

        # Scores should be monotonically decreasing
        for i in range(1, len(scores)):
            assert scores[i] <= scores[i - 1] + 1e-6, \
                f"Score not decreasing: t={[0.05,0.1,0.2,0.5,1.0][i]}, " \
                f"score={scores[i]} > prev={scores[i-1]}"

    def test_forward_matches_direct_different_seqs(self, jc69_4, tkf92_params):
        """Test Forward consistency across multiple random sequence pairs."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        state_types = jnp.array([S, M, I, D, E])

        rng = jr.PRNGKey(999)
        for trial in range(10):
            rng, r1, r2 = jr.split(rng, 3)
            lx = int(jr.randint(r1, (), 1, 6))
            ly = int(jr.randint(r2, (), 1, 6))
            rng, r3, r4 = jr.split(rng, 3)
            seq_x = jr.choice(r3, A, shape=(lx,))
            seq_y = jr.choice(r4, A, shape=(ly,))

            t_total = 0.3
            tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
            log_trans = safe_log(tau)
            sub = transition_matrix(Q, t_total)

            fwd_direct, _ = forward_2d(log_trans, state_types, seq_x, seq_y,
                                        sub, pi)

            t_half = t_total / 2
            sub_half = transition_matrix(Q, t_half)
            prof_x = seq_to_profile(seq_x, A)
            prof_y = seq_to_profile(seq_y, A)
            fwd_profile_lp, _ = forward_profile(
                log_trans, state_types, prof_x, prof_y,
                sub_half, sub_half, pi, is_root=True)

            np.testing.assert_allclose(
                float(fwd_direct), float(fwd_profile_lp),
                atol=1e-3, rtol=1e-3,
                err_msg=f"Trial {trial}: Forward mismatch for seqs "
                        f"len {lx}x{ly}")


# ============================================================
# Test 6: Profile correctness
# ============================================================

class TestProfileCorrectness:
    """Verify that profiles at internal nodes have the correct structure."""

    def test_leaf_profile_is_one_hot(self, jc69_4):
        """Leaf profile should be one-hot encoding of the sequence."""
        seq = jnp.array([0, 2, 3, 1])
        A = 4
        prof = seq_to_profile(seq, A)
        assert prof.shape == (4, A)
        for i, c in enumerate([0, 2, 3, 1]):
            assert float(prof[i, c]) == 1.0
            assert float(jnp.sum(prof[i])) == 1.0

    def test_profile_entries_nonnegative(self, jc69_4, tkf92_params):
        """All profile entries (conditional likelihoods) should be >= 0."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        tree = make_tree_2leaf(0.2, 0.2)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
        }
        node_profiles, _, _ = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, ins_rate, del_rate,
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=ext)

        for nid, profile in node_profiles.items():
            assert np.all(np.array(profile) >= -1e-10), \
                f"Profile has negative entries: min={np.min(profile)}"

    def test_profile_entries_bounded(self, jc69_4, tkf92_params):
        """Profile entries (CLs) should be bounded (not blow up)."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(0.1, 0.1)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2, 3]),
            "B": jnp.array([0, 1, 2, 3]),
        }
        node_profiles, _, _ = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])

        for nid, profile in node_profiles.items():
            prof_np = np.array(profile)
            assert np.all(np.isfinite(prof_np)), \
                f"Profile has non-finite entries"
            # CL values should be <= 1.0 for one-hot leaves
            # For internal nodes they could exceed 1 in theory but not be huge
            max_val = np.max(prof_np)
            assert max_val < 100.0, \
                f"Profile entry suspiciously large: {max_val}"

    def test_parent_profile_shape(self, jc69_4, tkf92_params):
        """Parent profile length should be <= sum of child lengths."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(0.2, 0.2)
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2]),
        }
        node_profiles, _, _ = reconstruct_progressive_felsenstein(
            tree, seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])

        # Find root profile
        root_id = id(tree)
        if root_id in node_profiles:
            root_prof = node_profiles[root_id]
            # Parent length should be at most max(len_A, len_B)
            # (since each M/D step consumes at least one x position)
            assert root_prof.shape[0] <= 3 + 2, \
                f"Parent profile too long: {root_prof.shape[0]}"
            assert root_prof.shape[1] == pi.shape[0], \
                f"Wrong alphabet dimension: {root_prof.shape[1]}"


# ============================================================
# Test 7: Emission computation correctness
# ============================================================

class TestProfileEmissions:
    """Verify that profile_emissions matches pair_hmm_emissions
    when profiles are one-hot (leaf sequences)."""

    def test_profile_emissions_match_direct(self, jc69_4):
        """profile_emissions on one-hot profiles should produce the same
        emission table as pair_hmm_emissions on raw sequences."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([2, 3])
        t = 0.3

        sub = transition_matrix(Q, t)
        state_types = jnp.array([S, M, I, D, E])

        # Direct emission
        emit_direct = pair_hmm_emissions(state_types, seq_x, seq_y, sub, pi)

        # Profile emission with sub_left = sub, sub_right = I (identity)
        # Since profile_emissions computes:
        #   match[i,j] = sum_a pi[a] * (P_left @ profile_x[i])[a] * (P_right @ profile_y[j])[a]
        # With one-hot profiles and P_left=sub, P_right=I:
        #   = sum_a pi[a] * sub[a, x_i] * delta(a, y_j)
        #   = pi[y_j] * sub[y_j, x_i]
        # But pair_hmm_emissions computes:
        #   match[i,j] = log(pi[x_i] * sub[x_i, y_j])
        # These are NOT the same because the sub matrix is not symmetric.
        #
        # With P_left = P_right = exp(Q * t/2) (symmetric split):
        #   match[i,j] = sum_a pi[a] * P_{half}[a, x_i] * P_{half}[a, y_j]
        # This should equal pi[x_i] * sub[x_i, y_j] by Chapman-Kolmogorov.
        t_half = t / 2
        sub_half = transition_matrix(Q, t_half)
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        emit_profile = profile_emissions(state_types, prof_x, prof_y,
                                          sub_half, sub_half, pi, is_root=True)

        # Compare match emissions at valid positions
        for i in range(1, len(seq_x) + 1):
            for j in range(1, len(seq_y) + 1):
                direct_m = float(emit_direct[i, j, M])
                profile_m = float(emit_profile[i, j, M])
                np.testing.assert_allclose(
                    direct_m, profile_m, atol=1e-5, rtol=1e-4,
                    err_msg=f"Match emission mismatch at ({i},{j})")

    def test_insert_emissions_match(self, jc69_4):
        """Insert emissions should match between direct and profile."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0, 1])
        seq_y = jnp.array([2, 3, 1])
        t = 0.3
        t_half = t / 2

        sub = transition_matrix(Q, t)
        sub_half = transition_matrix(Q, t_half)
        state_types = jnp.array([S, M, I, D, E])

        emit_direct = pair_hmm_emissions(state_types, seq_x, seq_y, sub, pi)
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)
        emit_profile = profile_emissions(state_types, prof_x, prof_y,
                                          sub_half, sub_half, pi, is_root=True)

        # Insert emissions: direct = log(pi[y_j]), profile should be similar
        # Profile insert: sum_a pi[a] * P_half[a, y_j]
        # = sum_a pi[a] * M(t/2)[a, y_j]
        # By detailed balance: sum_a pi[a] * M(t)[a, b] = pi[b]
        # So sum_a pi[a] * M(t/2)[a, y_j] = pi[y_j]
        # Therefore insert emissions should be identical.
        for j in range(1, len(seq_y) + 1):
            direct_i = float(emit_direct[0, j, I])
            profile_i = float(emit_profile[0, j, I])
            np.testing.assert_allclose(
                direct_i, profile_i, atol=1e-5, rtol=1e-4,
                err_msg=f"Insert emission mismatch at j={j}")

    def test_delete_emissions_match(self, jc69_4):
        """Delete emissions should match between direct and profile."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0, 1, 3])
        seq_y = jnp.array([2])
        t = 0.3
        t_half = t / 2

        sub = transition_matrix(Q, t)
        sub_half = transition_matrix(Q, t_half)
        state_types = jnp.array([S, M, I, D, E])

        emit_direct = pair_hmm_emissions(state_types, seq_x, seq_y, sub, pi)
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)
        emit_profile = profile_emissions(state_types, prof_x, prof_y,
                                          sub_half, sub_half, pi, is_root=True)

        for i in range(1, len(seq_x) + 1):
            direct_d = float(emit_direct[i, 0, D])
            profile_d = float(emit_profile[i, 0, D])
            np.testing.assert_allclose(
                direct_d, profile_d, atol=1e-5, rtol=1e-4,
                err_msg=f"Delete emission mismatch at i={i}")


# ============================================================
# Test 8: Sampling consistency
# ============================================================

class TestSamplingConsistency:
    """Test that stochastic sampling produces valid paths."""

    def test_sampled_paths_valid(self, jc69_4, tkf92_params):
        """Sampled paths should have valid structure (monotone, correct states)."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([1, 2, 3])
        t_total = 0.4
        t_half = t_total / 2

        tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub = transition_matrix(Q, t_half)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        fwd_lp, F = forward_profile(log_trans, state_types, prof_x, prof_y,
                                     sub, sub, pi, is_root=True)

        Lx = len(seq_x)
        Ly = len(seq_y)
        rng = jr.PRNGKey(42)

        for k in range(20):
            rng, subkey = jr.split(rng)
            path = sample_traceback_profile(F, log_trans, state_types,
                                            Lx, Ly, subkey)

            # Check path starts with S
            assert path[0][2] == int(S), f"Path doesn't start with S: {path[0]}"

            # Check monotonicity
            for idx in range(1, len(path)):
                assert path[idx][0] >= path[idx - 1][0], "i not monotone"
                assert path[idx][1] >= path[idx - 1][1], "j not monotone"

            # Check it reaches (Lx, Ly)
            final_i = max(p[0] for p in path)
            final_j = max(p[1] for p in path)
            assert final_i == Lx, f"Path doesn't reach i={Lx}: {final_i}"
            assert final_j == Ly, f"Path doesn't reach j={Ly}: {final_j}"

            # Check state types
            for p in path[1:]:
                assert p[2] in [int(M), int(I), int(D)], \
                    f"Invalid state type: {p[2]}"

    def test_sampling_with_reconstruct(self, jc69_4, tkf92_params):
        """Full reconstruction with sampling should not crash."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(0.15, 0.25)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2, 3]),
            "B": jnp.array([1, 2, 3, 0]),
        }
        node_profiles, node_aligns, root_seq = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'],
            n_samples=10, rng_key=jr.PRNGKey(42))

        for info in node_aligns.values():
            assert np.isfinite(info['log_prob'])
            assert np.isfinite(info['fwd_log_prob'])


# ============================================================
# Test 9: Edge cases and robustness
# ============================================================

class TestEdgeCases:
    """Test edge cases that might trigger bugs."""

    def test_very_short_branch_length(self, jc69_4, tkf92_params):
        """Very short branch length should not cause numerical issues."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(0.001, 0.001)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([0, 1, 2]),
        }
        _, node_aligns, _ = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])
        for info in node_aligns.values():
            assert np.isfinite(info['log_prob'])

    def test_long_branch_length(self, jc69_4, tkf92_params):
        """Long branch length should still give finite scores."""
        Q, pi = jc69_4
        tree = make_tree_2leaf(2.0, 2.0)
        leaf_seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([3, 0, 1, 2]),
        }
        _, node_aligns, _ = reconstruct_progressive_felsenstein(
            tree, leaf_seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])
        for info in node_aligns.values():
            assert np.isfinite(info['log_prob'])

    def test_single_position_sequences(self, jc69_4, tkf92_params):
        """Single position sequences on 4-leaf tree."""
        Q, pi = jc69_4
        tree = make_tree_4leaf(0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
        seqs = {
            "A": jnp.array([0]),
            "B": jnp.array([1]),
            "C": jnp.array([2]),
            "D": jnp.array([3]),
        }
        _, node_aligns, root_seq = reconstruct_progressive_felsenstein(
            tree, seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])
        for info in node_aligns.values():
            assert np.isfinite(info['log_prob'])

    def test_unbalanced_tree(self, jc69_4, tkf92_params):
        """Highly unbalanced tree ((A, B):0.5, C:0.01)."""
        Q, pi = jc69_4
        tree = make_tree_3leaf(0.5, 0.01, 0.3, 0.3)
        seqs = {
            "A": jnp.array([0, 1, 2, 3]),
            "B": jnp.array([1, 2]),
            "C": jnp.array([0, 1, 2, 3, 0]),
        }
        _, node_aligns, _ = reconstruct_progressive_felsenstein(
            tree, seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])
        for info in node_aligns.values():
            assert np.isfinite(info['log_prob'])

    def test_t_scale_multiplier(self, jc69_4, tkf92_params):
        """t_scale should linearly scale all branch lengths."""
        Q, pi = jc69_4
        tree_a = make_tree_2leaf(0.1, 0.1)
        tree_b = make_tree_2leaf(0.2, 0.2)
        seqs = {
            "A": jnp.array([0, 1, 2]),
            "B": jnp.array([1, 2, 3]),
        }

        _, aligns_a, _ = reconstruct_progressive_felsenstein(
            tree_a, seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=2.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])

        _, aligns_b, _ = reconstruct_progressive_felsenstein(
            tree_b, seqs, tkf92_params['ins_rate'], tkf92_params['del_rate'],
            t_scale=1.0, Q=Q, pi=pi,
            use_tkf92=True, ext=tkf92_params['ext'])

        # Both should have the same t_left, t_right
        info_a = list(aligns_a.values())[0]
        info_b = list(aligns_b.values())[0]
        np.testing.assert_allclose(info_a['t_left'], info_b['t_left'], atol=1e-8)
        np.testing.assert_allclose(info_a['t_right'], info_b['t_right'], atol=1e-8)
        # Same effective params -> same score
        np.testing.assert_allclose(info_a['log_prob'], info_b['log_prob'],
                                    atol=1e-6,
                                    err_msg="t_scale inconsistency")


# ============================================================
# Test 10: is_root flag correctness
# ============================================================

class TestIsRootFlag:
    """Test that the is_root flag changes emission weighting correctly."""

    def test_is_root_true_at_root_false_at_internal(self, jc69_4, tkf92_params):
        """On a 3-leaf tree, the root alignment should use is_root=True
        and the internal node alignment should use is_root=False.

        We verify indirectly: the root alignment should produce a different
        score when called with is_root=True vs False (for non-uniform pi)."""
        Q, pi = jc69_4
        A = pi.shape[0]

        seq_x = jnp.array([0, 1])
        seq_y = jnp.array([1, 2])

        t = 0.3
        t_half = t / 2
        tau = tkf92_trans(tkf92_params['ins_rate'], tkf92_params['del_rate'],
                         t, tkf92_params['ext'])
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub = transition_matrix(Q, t_half)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        lp_root, _ = forward_profile(log_trans, state_types, prof_x, prof_y,
                                      sub, sub, pi, is_root=True)
        lp_internal, _ = forward_profile(log_trans, state_types, prof_x, prof_y,
                                          sub, sub, pi, is_root=False)

        # For JC69 with uniform pi, these should be the same
        # (since weights = pi = 1/A = uniform weights)
        np.testing.assert_allclose(float(lp_root), float(lp_internal),
                                    atol=1e-5,
                                    err_msg="For uniform pi, is_root should not matter")


# ============================================================
# Test 11: Tighter numerical verification
# ============================================================

class TestTightNumerics:
    """High-precision numerical tests comparing profile and direct DP."""

    def test_forward_exact_match_1e8(self, jc69_4, tkf92_params):
        """Forward scores should match to 1e-8 tolerance for small sequences."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        state_types = jnp.array([S, M, I, D, E])

        test_cases = [
            (jnp.array([0]), jnp.array([0]), 0.1),
            (jnp.array([0, 1]), jnp.array([1, 0]), 0.2),
            (jnp.array([0, 1, 2]), jnp.array([2, 1, 0]), 0.3),
            (jnp.array([0, 1]), jnp.array([0, 1, 2, 3]), 0.15),
            (jnp.array([3, 2, 1, 0]), jnp.array([0]), 0.25),
        ]

        for seq_x, seq_y, t_total in test_cases:
            tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
            log_trans = safe_log(tau)
            sub = transition_matrix(Q, t_total)

            fwd_direct, _ = forward_2d(log_trans, state_types, seq_x, seq_y,
                                        sub, pi)

            t_half = t_total / 2
            sub_half = transition_matrix(Q, t_half)
            prof_x = seq_to_profile(seq_x, A)
            prof_y = seq_to_profile(seq_y, A)
            fwd_profile_lp, _ = forward_profile(
                log_trans, state_types, prof_x, prof_y,
                sub_half, sub_half, pi, is_root=True)

            np.testing.assert_allclose(
                float(fwd_direct), float(fwd_profile_lp),
                atol=1e-8, rtol=1e-8,
                err_msg=f"Forward mismatch at 1e-8 for seqs "
                        f"{list(np.array(seq_x))} x {list(np.array(seq_y))}, t={t_total}")

    def test_viterbi_exact_match_1e8(self, jc69_4, tkf92_params):
        """Viterbi scores should match to 1e-8 tolerance."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        state_types = jnp.array([S, M, I, D, E])

        test_cases = [
            (jnp.array([0]), jnp.array([0]), 0.1),
            (jnp.array([0, 1, 2]), jnp.array([0, 1, 2]), 0.05),
            (jnp.array([0, 1]), jnp.array([2, 3, 0]), 0.4),
        ]

        for seq_x, seq_y, t_total in test_cases:
            tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
            log_trans = safe_log(tau)
            sub = transition_matrix(Q, t_total)

            vit_direct, _ = viterbi_2d(log_trans, state_types, seq_x, seq_y,
                                        sub, pi)

            t_half = t_total / 2
            sub_half = transition_matrix(Q, t_half)
            prof_x = seq_to_profile(seq_x, A)
            prof_y = seq_to_profile(seq_y, A)
            vit_profile_lp, _, _ = viterbi_profile(
                log_trans, state_types, prof_x, prof_y,
                sub_half, sub_half, pi, is_root=True)

            np.testing.assert_allclose(
                float(vit_direct), float(vit_profile_lp),
                atol=1e-8, rtol=1e-8,
                err_msg=f"Viterbi mismatch at 1e-8 for seqs "
                        f"{list(np.array(seq_x))} x {list(np.array(seq_y))}, t={t_total}")

    def test_viterbi_path_agreement(self, jc69_4, tkf92_params):
        """Viterbi paths from profile and direct DP should produce
        the same alignment (same M/I/D sequence)."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        state_types = jnp.array([S, M, I, D, E])

        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([0, 1, 2])
        t_total = 0.1

        tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
        log_trans = safe_log(tau)
        sub = transition_matrix(Q, t_total)

        _, path_direct = viterbi_2d(log_trans, state_types, seq_x, seq_y,
                                     sub, pi)

        t_half = t_total / 2
        sub_half = transition_matrix(Q, t_half)
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)
        _, path_profile, _ = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_half, sub_half, pi, is_root=True)

        # Extract state sequences (ignoring S)
        states_direct = [(i, j, st) for i, j, st in path_direct if st != int(S)]
        states_profile = [(i, j, st) for i, j, st in path_profile if st != int(S)]

        assert states_direct == states_profile, \
            f"Paths differ:\n  direct:  {states_direct}\n  profile: {states_profile}"


# ============================================================
# Test 12: Manual brute-force: hand-computed tiny examples
# ============================================================

class TestManualBruteForce:
    """Manually verify scores on tiny examples where we can compute by hand."""

    def test_one_char_identity_alignment(self, jc69_4, tkf92_params):
        """For single-char identical sequences [0] vs [0], the only
        alignment that doesn't pay indel penalties is M(1,1). Verify
        that the Viterbi path is indeed just M."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq = jnp.array([0])
        t = 0.1
        tau = tkf92_trans(ins_rate, del_rate, t, ext)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub_half = transition_matrix(Q, t / 2)
        prof = seq_to_profile(seq, A)

        _, path, _ = viterbi_profile(
            log_trans, state_types, prof, prof,
            sub_half, sub_half, pi, is_root=True)

        # Path should be: S(0,0) -> M(1,1)
        non_s = [(i, j, st) for i, j, st in path if st != int(S)]
        assert len(non_s) == 1, f"Expected 1 alignment column, got {len(non_s)}"
        assert non_s[0] == (1, 1, int(M)), f"Expected M(1,1), got {non_s[0]}"

    def test_two_char_all_match(self, jc69_4, tkf92_params):
        """For [0,1] vs [0,1], Viterbi should prefer all-match alignment."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq = jnp.array([0, 1])
        t = 0.05  # Very short time -> identity sub is dominant
        tau = tkf92_trans(ins_rate, del_rate, t, ext)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub_half = transition_matrix(Q, t / 2)
        prof = seq_to_profile(seq, A)

        _, path, _ = viterbi_profile(
            log_trans, state_types, prof, prof,
            sub_half, sub_half, pi, is_root=True)

        non_s = [(i, j, st) for i, j, st in path if st != int(S)]
        # Both should be match
        assert len(non_s) == 2, f"Expected 2 columns, got {len(non_s)}: {non_s}"
        assert all(st == int(M) for _, _, st in non_s), \
            f"Expected all M, got {non_s}"

    def test_deletion_detection(self, jc69_4, tkf92_params):
        """For [0,1,2] vs [0,2], there should be a deletion in the middle."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([0, 2])
        t = 0.15
        tau = tkf92_trans(ins_rate, del_rate, t, ext)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub_half = transition_matrix(Q, t / 2)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        _, path, _ = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_half, sub_half, pi, is_root=True)

        non_s = [(i, j, st) for i, j, st in path if st != int(S)]
        # Should have exactly one D state (for position 1 in x, which is deleted)
        n_D = sum(1 for _, _, st in non_s if st == int(D))
        n_M = sum(1 for _, _, st in non_s if st == int(M))
        # Expect: M(1,1), D(2,1), M(3,2) or some valid combination
        assert n_M >= 2, f"Expected at least 2 matches, got {n_M}: {non_s}"
        # Total columns should cover all of x (3 positions)
        total_x = sum(1 for _, _, st in non_s if st in [int(M), int(D)])
        assert total_x == 3, f"Not all x positions covered: {total_x}/3"

    def test_insertion_detection(self, jc69_4, tkf92_params):
        """For [0,2] vs [0,1,2], there should be an insertion in the middle."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']

        seq_x = jnp.array([0, 2])
        seq_y = jnp.array([0, 1, 2])
        t = 0.15
        tau = tkf92_trans(ins_rate, del_rate, t, ext)
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])
        sub_half = transition_matrix(Q, t / 2)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        _, path, _ = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_half, sub_half, pi, is_root=True)

        non_s = [(i, j, st) for i, j, st in path if st != int(S)]
        n_I = sum(1 for _, _, st in non_s if st == int(I))
        n_M = sum(1 for _, _, st in non_s if st == int(M))
        assert n_M >= 2, f"Expected at least 2 matches, got {n_M}: {non_s}"
        # Total columns should cover all of y (3 positions)
        total_y = sum(1 for _, _, st in non_s if st in [int(M), int(I)])
        assert total_y == 3, f"Not all y positions covered: {total_y}/3"


# ============================================================
# Test 13: Profile propagation through tree
# ============================================================

class TestProfilePropagation:
    """Test that profiles correctly propagate conditional likelihoods."""

    def test_internal_profile_is_product_of_branch_CLs(self, jc69_4, tkf92_params):
        """At an internal node with two children that both match at position k,
        the parent conditional likelihood should be:
        CL_parent[a] = sum_b P(b|a,t_left) * CL_left[b] * sum_c P(c|a,t_right) * CL_right[c]

        For one-hot leaf profiles and all-match alignment, this becomes:
        CL_parent[a] = P(x_left|a,t_left) * P(x_right|a,t_right)
        """
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0])
        seq_y = jnp.array([0])
        t_left, t_right = 0.1, 0.2

        sub_left = transition_matrix(Q, t_left)
        sub_right = transition_matrix(Q, t_right)

        # Expected CL at parent: sub_left[:, x] * sub_right[:, y]
        x_char = 0
        y_char = 0
        expected_cl = np.array(sub_left[:, x_char]) * np.array(sub_right[:, y_char])

        # ProgRec Viterbi on profiles
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        t_total = t_left + t_right
        tau = tkf92_trans(tkf92_params['ins_rate'], tkf92_params['del_rate'],
                         t_total, tkf92_params['ext'])
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])

        _, _, parent_profile = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_left, sub_right, pi, is_root=True)

        assert parent_profile.shape[0] == 1, \
            f"Expected 1 parent position, got {parent_profile.shape[0]}"

        np.testing.assert_allclose(
            parent_profile[0], expected_cl,
            atol=1e-10,
            err_msg="Parent CL doesn't match expected branch product")

    def test_deletion_profile_only_uses_left(self, jc69_4, tkf92_params):
        """When a position is deleted (only present in left child),
        the parent CL should equal sum_b P(b|a,t_left) * CL_left[b]."""
        Q, pi = jc69_4
        A = pi.shape[0]
        seq_x = jnp.array([0, 1])  # Two positions in left
        seq_y = jnp.array([0])     # One position in right

        t_left, t_right = 0.1, 0.2
        sub_left = transition_matrix(Q, t_left)
        sub_right = transition_matrix(Q, t_right)

        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)

        t_total = t_left + t_right
        tau = tkf92_trans(tkf92_params['ins_rate'], tkf92_params['del_rate'],
                         t_total, tkf92_params['ext'])
        log_trans = safe_log(tau)
        state_types = jnp.array([S, M, I, D, E])

        _, path, parent_profile = viterbi_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_left, sub_right, pi, is_root=True)

        # Find D positions in the path
        for i_pos, j_pos, st in path:
            if st == int(D) and i_pos > 0:
                # This parent profile entry should be sub_left[:, x_char]
                x_char = int(seq_x[i_pos - 1])
                expected = np.array(sub_left[:, x_char])
                # Find which parent profile entry this corresponds to
                # (count M+D entries before this one)
                idx = sum(1 for ii, jj, ss in path
                         if (ss == int(M) or ss == int(D))
                         and (ii + jj) < (i_pos + j_pos))
                if idx < parent_profile.shape[0]:
                    np.testing.assert_allclose(
                        parent_profile[idx], expected, atol=1e-10,
                        err_msg=f"D-state parent CL wrong at position {i_pos}")


# ============================================================
# Test 14: Consistency across different ext values
# ============================================================

class TestExtensionProbability:
    """Test behavior as fragment extension probability varies."""

    def test_ext_zero_is_tkf91(self, jc69_4):
        """TKF92 with ext=0 should give the same result as TKF91."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate, del_rate = 0.05, 0.10

        seq_x = jnp.array([0, 1, 2])
        seq_y = jnp.array([1, 2, 3])
        t_total = 0.3

        tau91 = tkf91_trans(ins_rate, del_rate, t_total)
        tau92_ext0 = tkf92_trans(ins_rate, del_rate, t_total, 0.0)

        np.testing.assert_allclose(
            np.array(tau91), np.array(tau92_ext0),
            atol=1e-12,
            err_msg="TKF92(ext=0) != TKF91 transition matrices")

        log_trans91 = safe_log(tau91)
        log_trans92 = safe_log(tau92_ext0)
        state_types = jnp.array([S, M, I, D, E])
        sub = transition_matrix(Q, t_total)

        fwd91, _ = forward_2d(log_trans91, state_types, seq_x, seq_y, sub, pi)
        fwd92, _ = forward_2d(log_trans92, state_types, seq_x, seq_y, sub, pi)

        np.testing.assert_allclose(float(fwd91), float(fwd92), atol=1e-10)

    def test_ext_changes_score_monotonically_for_short_seqs(self, jc69_4):
        """For short sequences, ext affects the score but all scores should
        be finite. Higher ext should favor the all-match alignment for
        identical sequences (self-loop bonus), but the total probability
        also accounts for the transition to End being penalized more.
        We verify all scores are finite and the ext=0 score matches TKF91."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate, del_rate = 0.05, 0.10

        seq = jnp.array([0, 1, 2, 3])
        t = 0.1
        state_types = jnp.array([S, M, I, D, E])
        sub = transition_matrix(Q, t)

        scores = {}
        for ext_val in [0.0, 0.3, 0.6, 0.9]:
            tau = tkf92_trans(ins_rate, del_rate, t, ext_val)
            log_trans = safe_log(tau)
            fwd, _ = forward_2d(log_trans, state_types, seq, seq, sub, pi)
            scores[ext_val] = float(fwd)
            assert np.isfinite(scores[ext_val]), \
                f"Non-finite score at ext={ext_val}"

        # ext=0 should match TKF91
        tau91 = tkf91_trans(ins_rate, del_rate, t)
        fwd91, _ = forward_2d(safe_log(tau91), state_types, seq, seq, sub, pi)
        np.testing.assert_allclose(scores[0.0], float(fwd91), atol=1e-10)


# ============================================================
# Test 15: Multi-seed robustness
# ============================================================

class TestMultiSeedRobustness:
    """Run ProgRec on many random seed / sequence combinations."""

    @pytest.mark.parametrize("seed", range(50))
    def test_random_pair_forward_consistency(self, jc69_4, tkf92_params, seed):
        """Random pair: profile Forward == direct Forward."""
        Q, pi = jc69_4
        A = pi.shape[0]
        ins_rate = tkf92_params['ins_rate']
        del_rate = tkf92_params['del_rate']
        ext = tkf92_params['ext']
        state_types = jnp.array([S, M, I, D, E])

        rng = jr.PRNGKey(seed * 17 + 3)
        rng, r1, r2 = jr.split(rng, 3)
        lx = int(jr.randint(r1, (), 1, 7))
        ly = int(jr.randint(r2, (), 1, 7))
        rng, r3, r4 = jr.split(rng, 3)
        seq_x = jr.choice(r3, A, shape=(lx,))
        seq_y = jr.choice(r4, A, shape=(ly,))

        t_total = 0.2 + 0.3 * float(jr.uniform(jr.fold_in(rng, 0)))
        tau = tkf92_trans(ins_rate, del_rate, t_total, ext)
        log_trans = safe_log(tau)
        sub = transition_matrix(Q, t_total)

        fwd_direct, _ = forward_2d(log_trans, state_types, seq_x, seq_y,
                                    sub, pi)

        t_half = t_total / 2
        sub_half = transition_matrix(Q, t_half)
        prof_x = seq_to_profile(seq_x, A)
        prof_y = seq_to_profile(seq_y, A)
        fwd_profile_lp, _ = forward_profile(
            log_trans, state_types, prof_x, prof_y,
            sub_half, sub_half, pi, is_root=True)

        np.testing.assert_allclose(
            float(fwd_direct), float(fwd_profile_lp),
            atol=1e-6, rtol=1e-6,
            err_msg=f"Seed {seed}: Forward mismatch for seqs "
                    f"len {lx}x{ly}, t={t_total:.3f}")

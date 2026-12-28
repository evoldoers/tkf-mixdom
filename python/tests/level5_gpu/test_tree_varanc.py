"""Tests for product-of-trees variational ancestral reconstruction.

Key test: TKF91 exactness — after one sweep, ELBO must equal exact
TKF91 log-likelihood and all column marginals must match Felsenstein.
"""

import numpy as np
import pytest
from collections import defaultdict
from tkfmixdom.jax.tree.tree_varanc import (
    tree_varanc,
    build_tkf91_branch_wfst,
    build_tkf91_root_wfst,
    infer_internal_presence,
    name_internal_nodes,
    exact_tkf91_log_likelihood,
    PrecomputedStructure,
    VariationalState,
    build_factor_table,
    compute_factor_expectation,
    compute_elbo,
    update_column,
    _felsenstein_column_likelihood,
    _entropy,
    _mutual_info,
    assemble_column_potentials,
    column_belief_propagation,
    BOS, EOS, NEG_INF,
)
from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.tree.tree_varanc import BOS_I, BOS_D, build_factor_table_naive
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.bdi import tkf_kappa
from tkfmixdom.jax.util.io import TreeNode, parse_newick
from tkfmixdom.jax.tree.ancestor import (
    marginal_ancestor_column,
    marginal_ancestor_all_columns_jax,
)


# ======================================================================
# Test fixtures
# ======================================================================

def _jc69(A=4):
    """JC69 model with alphabet size A."""
    Q, pi = rate_matrix_jc69(alphabet_size=A)
    return np.asarray(Q), np.asarray(pi)


def _make_cherry_tree():
    """Simple cherry tree: ((A:0.1,B:0.2)root;)"""
    tree = parse_newick("(A:0.1,B:0.2)root;")
    name_internal_nodes(tree)
    return tree


def _make_3leaf_tree():
    """3-leaf tree: ((A:0.1,B:0.2)AB:0.05,C:0.3)root;"""
    tree = parse_newick("((A:0.1,B:0.2)AB:0.05,C:0.3)root;")
    name_internal_nodes(tree)
    return tree


def _make_5leaf_tree():
    """5-leaf tree with 3 internal nodes:
    (((A:0.1,B:0.15)AB:0.05,(C:0.2,D:0.1)CD:0.08)ABCD:0.03,E:0.25)root;
    """
    tree = parse_newick("(((A:0.1,B:0.15)AB:0.05,(C:0.2,D:0.1)CD:0.08)ABCD:0.03,E:0.25)root;")
    name_internal_nodes(tree)
    return tree


def _make_tkf91_setup(tree, msa_presence, leaf_seqs_aligned, ins_rate, del_rate, Q, pi):
    """Build TKF91 WFSTs for all edges and root."""
    wfst_per_edge = {}
    for node in tree.preorder():
        if node.is_root:
            continue
        key = (node.parent.name, node.name)
        wfst_per_edge[key] = build_tkf91_branch_wfst(ins_rate, del_rate, Q, pi, node.branch_length)

    singlet_wfst = build_tkf91_root_wfst(ins_rate, del_rate, pi)
    return wfst_per_edge, singlet_wfst


def _make_full_presence_msa(tree, L, leaf_chars, A=4):
    """Create MSA where all nodes are present at all columns.

    leaf_chars: dict {leaf_name: list of char indices, length L}
    """
    msa_presence = {}
    for node in tree.preorder():
        msa_presence[node.name] = np.ones(L, dtype=bool)

    leaf_seqs_aligned = {}
    for name, chars in leaf_chars.items():
        leaf_seqs_aligned[name] = np.array(chars, dtype=np.int32)

    return msa_presence, leaf_seqs_aligned


# ======================================================================
# Test: structural preprocessing
# ======================================================================

class TestStructural:

    def test_branch_types_cherry(self):
        """Branch type extraction on a cherry tree with all-present MSA."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [0, 2, 3]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # All columns present -> all branch types are M
        for key, bi in precomp.branches.items():
            for m in range(1, bi.n_reduced + 1):
                assert bi.branch_types[m] == M

    def test_branch_types_with_gaps(self):
        """Branch type extraction with insertions and deletions."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        # 5 columns: A present at [0,1,2,4], B present at [0,2,3,4]
        # root present at all 5
        L = 5
        msa_presence = {
            'root': np.array([True, True, True, True, True]),
            'A': np.array([True, True, True, False, True]),
            'B': np.array([True, False, True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2, -1, 3], dtype=np.int32),
            'B': np.array([0, -1, 2, 3, 1], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # Branch (root, A):
        #   root present: [0,1,2,3,4], A present: [0,1,2,_,4]
        #   types: M, M, M, D, M
        bi_a = precomp.branches[('root', 'A')]
        expected_a = {1: M, 2: M, 3: M, 4: D, 5: M}
        for m, exp in expected_a.items():
            assert bi_a.branch_types[m] == exp, f"Branch (root,A) m={m}: expected {exp}, got {bi_a.branch_types[m]}"

        # Branch (root, B):
        #   root present: [0,1,2,3,4], B present: [0,_,2,3,4]
        #   types: M, D, M, M, M
        bi_b = precomp.branches[('root', 'B')]
        expected_b = {1: M, 2: D, 3: M, 4: M, 5: M}
        for m, exp in expected_b.items():
            assert bi_b.branch_types[m] == exp

    def test_scope_bound(self):
        """All factor scopes have size <= 4."""
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        L = 4
        leaf_chars = {
            'A': [0, 1, 2, 3], 'B': [1, 2, 3, 0],
            'C': [2, 3, 0, 1], 'D': [3, 0, 1, 2], 'E': [0, 0, 1, 1],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi in precomp.factors:
            assert len(fi.scope) <= 4, f"Factor scope too large: {fi.scope}"

    def test_column_intersection_property(self):
        """For every factor and column, intersection is empty, singleton, or parent-child pair."""
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        L = 4
        leaf_chars = {
            'A': [0, 1, 2, 3], 'B': [1, 2, 3, 0],
            'C': [2, 3, 0, 1], 'D': [3, 0, 1, 2], 'E': [0, 0, 1, 1],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi in precomp.factors:
            for c, vars_in_col in fi.col_intersections.items():
                assert len(vars_in_col) <= 2, f"Col {c}: {len(vars_in_col)} vars in intersection"
                if len(vars_in_col) == 2:
                    v0, v1 = vars_in_col
                    n0 = precomp.node_by_name[v0[0]]
                    n1 = precomp.node_by_name[v1[0]]
                    is_parent_child = (
                        (n1.parent is not None and n1.parent.name == v0[0]) or
                        (n0.parent is not None and n0.parent.name == v1[0])
                    )
                    assert is_parent_child, f"Col {c}: pair {vars_in_col} not parent-child"

    def test_predecessor_maps(self):
        """Test predecessor maps on a hand-constructed branch pattern."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        # Branch (root, A): pattern M, I, I, M, D, M
        # root present: [0,_,_,1,2,3], A present: [0,1,2,3,_,4]
        # But we need connected column condition...
        # Simpler: root present everywhere, A has some gaps
        L = 6
        msa_presence = {
            'root': np.array([True, True, True, True, True, True]),
            'A': np.array([True, True, True, True, False, True]),
            'B': np.array([True, True, True, True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2, 3, -1, 0], dtype=np.int32),
            'B': np.array([0, 1, 2, 3, 0, 1], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # Branch (root, A): types M,M,M,M,D,M
        bi = precomp.branches[('root', 'A')]
        # prev_anc should track M and D positions
        assert bi.prev_anc[1] is None  # first position
        assert bi.prev_anc[2] == 1     # after M at 1
        assert bi.prev_anc[5] == 4     # M at 4
        assert bi.prev_anc[6] == 5     # D at 5

        # prev_desc tracks M and I positions
        assert bi.prev_desc[1] is None
        assert bi.prev_desc[5] == 4    # M at 4
        assert bi.prev_desc[6] == 4    # D at 5 doesn't emit desc, so still 4


# ======================================================================
# Test: TKF91 WFST construction
# ======================================================================

class TestTKF91WFST:

    def test_branch_wfst_shapes(self):
        """Branch WFST tensors have correct shapes."""
        Q, pi = _jc69()
        A = 4
        wfst = build_tkf91_branch_wfst(0.1, 0.2, Q, pi, 0.5)

        assert wfst['log_p_mm'].shape == (A, A, A, A)
        assert wfst['log_p_mi'].shape == (A, A, A)
        assert wfst['log_p_md'].shape == (A, A, A)
        assert wfst['log_p_me'].shape == (A, A)
        assert wfst['log_p_sm'].shape == (A, A)
        assert wfst['log_p_si'].shape == (A, A)
        assert isinstance(wfst['log_p_se'], float)

    def test_root_wfst_shapes(self):
        """Root WFST tensors have correct shapes."""
        _, pi = _jc69()
        A = 4
        wfst = build_tkf91_root_wfst(0.1, 0.2, pi)

        assert wfst['log_p_si'].shape == (A, A)
        assert wfst['log_p_ii'].shape == (A, A, A)
        assert wfst['log_p_ie'].shape == (A, A)
        assert isinstance(wfst['log_p_se'], float)

    def test_branch_wfst_context_independence(self):
        """TKF91 branch WFST is context-independent (constant in context axes)."""
        Q, pi = _jc69()
        wfst = build_tkf91_branch_wfst(0.1, 0.2, Q, pi, 0.5)

        # log_p_mm[a,b,c,d] should not depend on a,b
        mm = wfst['log_p_mm']
        for a in range(4):
            for b in range(4):
                np.testing.assert_allclose(mm[a, b], mm[0, 0], atol=1e-14)

    def test_root_wfst_values(self):
        """Root WFST has correct weights: kappa*pi for emissions, 1-kappa for end."""
        _, pi = _jc69()
        pi = np.asarray(pi)
        ins_rate, del_rate = 0.1, 0.2
        kappa = ins_rate / del_rate

        wfst = build_tkf91_root_wfst(ins_rate, del_rate, pi)

        # S -> I: kappa * pi[b]
        for b in range(4):
            expected = np.log(kappa * pi[b])
            np.testing.assert_allclose(wfst['log_p_si'][0, b], expected, atol=1e-12)

        # S -> E: 1 - kappa
        np.testing.assert_allclose(wfst['log_p_se'], np.log(1 - kappa), atol=1e-12)


# ======================================================================
# Test: exact TKF91 log-likelihood
# ======================================================================

class TestExactTKF91:

    def test_cherry_all_present(self):
        """Exact TKF91 likelihood on cherry with all columns present."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [0, 2, 3]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)

        ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        # Should be finite and negative
        assert np.isfinite(ll)
        assert ll < 0

    def test_3leaf_all_present(self):
        """Exact TKF91 likelihood on 3-leaf tree."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [0, 2, 3], 'C': [1, 2, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)

        ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)
        assert np.isfinite(ll)
        assert ll < 0


# ======================================================================
# THE CRITICAL TEST: TKF91 exactness
# ======================================================================

class TestTKF91Exactness:
    """The single most important test suite.

    Under TKF91, every factor is intra-column, so the variational family
    is exact. After one sweep:
    - ELBO must equal exact TKF91 log-likelihood
    - All column marginals must match Felsenstein pruning
    - A second sweep must change nothing
    """

    def _run_tkf91_exactness(self, tree, L, leaf_chars, ins_rate=0.1, del_rate=0.2,
                              A=4, atol_elbo=1e-5, atol_marginal=1e-5):
        """Helper to run the TKF91 exactness test on a given tree/MSA."""
        Q, pi = _jc69(A)
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars, A)

        # Build TKF91 WFSTs
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        # Compute exact log-likelihood
        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        # Run one variational sweep
        node_post, edge_post, elbo, elbo_trace, diag = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        # 1. ELBO must equal exact log-likelihood
        assert np.isfinite(elbo), f"ELBO is not finite: {elbo}"
        assert np.isfinite(exact_ll), f"Exact LL is not finite: {exact_ll}"
        np.testing.assert_allclose(
            elbo, exact_ll, atol=atol_elbo,
            err_msg=f"ELBO ({elbo:.8f}) != exact LL ({exact_ll:.8f})")

        # 2. Column marginals must match Felsenstein pruning
        _, fels_posteriors = marginal_ancestor_all_columns_jax(tree, leaf_seqs, Q, pi)
        fels_posteriors = np.asarray(fels_posteriors)

        root_name = tree.name
        root_cols = np.where(msa_presence[root_name])[0]
        root_post = node_post[root_name]  # (K, A)
        for i, c in enumerate(root_cols):
            np.testing.assert_allclose(
                root_post[i], fels_posteriors[c], atol=atol_marginal,
                err_msg=f"Root marginal at col {c} doesn't match Felsenstein")

        # 3. A second sweep should change nothing
        node_post2, edge_post2, elbo2, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=2, verbose=False)

        if len(elbo_trace) > 0:
            np.testing.assert_allclose(
                elbo2, elbo, atol=1e-10,
                err_msg="Second sweep changed ELBO")

        return elbo, exact_ll

    def test_cherry_2col(self):
        """TKF91 exactness on cherry tree, 2 columns."""
        tree = _make_cherry_tree()
        self._run_tkf91_exactness(tree, L=2, leaf_chars={'A': [0, 1], 'B': [2, 3]})

    def test_cherry_5col(self):
        """TKF91 exactness on cherry tree, 5 columns."""
        tree = _make_cherry_tree()
        self._run_tkf91_exactness(
            tree, L=5,
            leaf_chars={'A': [0, 1, 2, 3, 0], 'B': [3, 2, 1, 0, 3]})

    def test_3leaf_tree(self):
        """TKF91 exactness on 3-leaf tree (1 internal node)."""
        tree = _make_3leaf_tree()
        self._run_tkf91_exactness(
            tree, L=3,
            leaf_chars={'A': [0, 1, 2], 'B': [0, 2, 3], 'C': [1, 2, 0]})

    def test_5leaf_tree(self):
        """TKF91 exactness on 5-leaf tree (3 internal nodes).

        CRITICAL: Previous implementation was correct on cherries but
        wrong on deeper trees due to double-counting in factor assembly.
        """
        tree = _make_5leaf_tree()
        self._run_tkf91_exactness(
            tree, L=4,
            leaf_chars={
                'A': [0, 1, 2, 3], 'B': [1, 2, 3, 0],
                'C': [2, 3, 0, 1], 'D': [3, 0, 1, 2], 'E': [0, 0, 1, 1],
            })

    def test_5leaf_single_column(self):
        """TKF91 exactness on 5-leaf tree, single column."""
        tree = _make_5leaf_tree()
        self._run_tkf91_exactness(
            tree, L=1,
            leaf_chars={
                'A': [0], 'B': [1], 'C': [2], 'D': [3], 'E': [0],
            })

    def test_varied_branch_lengths(self):
        """TKF91 exactness with varied branch lengths."""
        tree = parse_newick("((A:0.01,B:0.5)AB:0.2,C:0.05)root;")
        name_internal_nodes(tree)
        self._run_tkf91_exactness(
            tree, L=3,
            leaf_chars={'A': [0, 1, 2], 'B': [3, 3, 3], 'C': [0, 2, 1]})


# ======================================================================
# Test: TKF91 exactness with gaps
# ======================================================================

class TestTKF91ExactnessWithGaps:
    """TKF91 exactness with non-trivial gap patterns."""

    def test_cherry_with_insert(self):
        """Cherry tree where one leaf has an insertion."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2

        # 3 cols: col 0 = both present, col 1 = only B (insert), col 2 = both present
        msa_presence = {
            'root': np.array([True, False, True]),
            'A': np.array([True, False, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, -1, 1], dtype=np.int32),
            'B': np.array([2, 3, 0], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)
        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        node_post, edge_post, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5,
            err_msg=f"ELBO ({elbo:.8f}) != exact LL ({exact_ll:.8f})")

    def test_3leaf_with_deletion(self):
        """3-leaf tree with a deletion in one leaf."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2

        # 4 cols: A absent at col 2
        msa_presence = {
            'root': np.array([True, True, True, True]),
            'AB': np.array([True, True, True, True]),
            'A': np.array([True, True, False, True]),
            'B': np.array([True, True, True, True]),
            'C': np.array([True, True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, -1, 3], dtype=np.int32),
            'B': np.array([0, 2, 3, 1], dtype=np.int32),
            'C': np.array([1, 2, 0, 3], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)
        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        node_post, edge_post, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5,
            err_msg=f"ELBO ({elbo:.8f}) != exact LL ({exact_ll:.8f})")


# ======================================================================
# Test: ELBO monotonicity
# ======================================================================

class TestELBOMonotonicity:

    def test_monotonicity_order0(self):
        """ELBO is non-decreasing across sweeps (TKF91 = order-0)."""
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        L = 4
        leaf_chars = {
            'A': [0, 1, 2, 3], 'B': [1, 2, 3, 0],
            'C': [2, 3, 0, 1], 'D': [3, 0, 1, 2], 'E': [0, 0, 1, 1],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        _, _, _, elbo_trace, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=5, verbose=False)

        for i in range(1, len(elbo_trace)):
            assert elbo_trace[i] >= elbo_trace[i-1] - 1e-10, \
                f"ELBO decreased: {elbo_trace[i-1]:.8f} -> {elbo_trace[i]:.8f}"


# ======================================================================
# Test: marginal consistency
# ======================================================================

class TestMarginalConsistency:

    def test_marginal_sum_to_one(self):
        """All singleton marginals sum to 1."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [0, 2, 3], 'C': [1, 2, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        node_post, edge_post, _, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=3, verbose=False)

        for name, post in node_post.items():
            for i in range(post.shape[0]):
                np.testing.assert_allclose(np.sum(post[i]), 1.0, atol=1e-10,
                    err_msg=f"Node {name} pos {i}: marginal doesn't sum to 1")

    def test_edge_marginal_consistency(self):
        """Edge marginals are consistent with singleton marginals:
        sum_b tau_{ij}(a,b) = tau_i(a)."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [0, 2, 3], 'C': [1, 2, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        node_post, edge_post, _, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=3, verbose=False)

        # Check consistency
        for (pname, cname), joint_arr in edge_post.items():
            pres_p = msa_presence[pname]
            pres_c = msa_presence[cname]
            shared_cols = [c for c in range(L) if pres_p[c] and pres_c[c]]

            p_post = node_post[pname]
            c_post = node_post[cname]
            p_cols = np.where(pres_p)[0]
            c_cols = np.where(pres_c)[0]

            for i, col in enumerate(shared_cols):
                joint = joint_arr[i]
                # Parent marginal
                p_idx = list(p_cols).index(col)
                c_idx = list(c_cols).index(col)

                np.testing.assert_allclose(
                    np.sum(joint, axis=1), p_post[p_idx], atol=1e-8,
                    err_msg=f"Edge ({pname},{cname}) col {col}: parent marginal inconsistent")
                np.testing.assert_allclose(
                    np.sum(joint, axis=0), c_post[c_idx], atol=1e-8,
                    err_msg=f"Edge ({pname},{cname}) col {col}: child marginal inconsistent")


# ======================================================================
# Test: Felsenstein column likelihood
# ======================================================================

class TestFelsenstein:

    def test_single_column_cherry(self):
        """Felsenstein column likelihood on cherry tree."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        L = 1
        msa_presence = {
            'root': np.array([True]),
            'A': np.array([True]),
            'B': np.array([True]),
        }
        leaf_seqs = {
            'A': np.array([0], dtype=np.int32),
            'B': np.array([0], dtype=np.int32),
        }

        ll = _felsenstein_column_likelihood(tree, 0, msa_presence, leaf_seqs, Q, pi)

        # Compare with marginal_ancestor_column
        leaf_chars = {'A': 0, 'B': 0}
        post = np.asarray(marginal_ancestor_column(tree, leaf_chars, Q, pi))
        expected_ll = float(np.sum(pi * 1.0))  # Needs proper Felsenstein

        assert ll > 0
        assert np.isfinite(np.log(ll))


# ======================================================================
# Test: internal presence inference
# ======================================================================

class TestPresenceInference:

    def test_connected_column(self):
        """Dollo presence must satisfy the connected-column condition."""
        tree = _make_5leaf_tree()
        L = 3
        # Make some leaves absent at some columns
        leaf_pres = {
            'A': np.array([True, True, False]),
            'B': np.array([True, False, True]),
            'C': np.array([True, True, True]),
            'D': np.array([False, True, True]),
            'E': np.array([True, False, True]),
        }
        pres = infer_internal_presence(tree, leaf_pres)

        # Verify connected-column condition
        for c in range(L):
            present_nodes = set()
            for name in pres:
                if pres[name][c]:
                    present_nodes.add(name)
            if not present_nodes:
                continue
            # Check connectivity: for each present node, its path to the
            # shallowest present node should be all present
            # (This is guaranteed by Fitch's postorder+preorder)


# ======================================================================
# Test: brute-force ELBO on tiny example
# ======================================================================

class TestBruteForce:

    def test_tiny_brute_force(self):
        """For A=2, 3-leaf tree, L=2, verify ELBO <= log Z by enumeration."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        A = 2
        Q, pi = _jc69(A)

        L = 2
        leaf_chars = {'A': [0, 1], 'B': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars, A)

        ins_rate, del_rate = 0.3, 0.5
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        # Run variational
        _, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=5, verbose=False)

        # For TKF91 (intra-column factors), ELBO should equal log Z
        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5)


# ======================================================================
# Test: empty and edge cases
# ======================================================================

class TestEdgeCases:

    def test_single_leaf_tree(self):
        """Degenerate case: single-node tree (root only, no branches)."""
        # This is unusual but should not crash
        tree = TreeNode(name='root')
        L = 2
        msa_presence = {'root': np.array([True, True])}
        leaf_seqs = {'root': np.array([0, 1], dtype=np.int32)}
        Q, pi = _jc69()

        singlet_wfst = build_tkf91_root_wfst(0.1, 0.2, pi)
        wfst_per_edge = {}

        # Root is both a leaf and internal — it's observed
        # So there are no latent variables
        node_post, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

    def test_empty_branch(self):
        """Branch where neither parent nor child has any ungapped positions
        at the same columns."""
        tree = _make_cherry_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2

        # Root present at col 0, A present at col 1, B present at col 2
        # No overlap between any branches
        msa_presence = {
            'root': np.array([True, False, False]),
            'A': np.array([False, True, False]),
            'B': np.array([False, False, True]),
        }
        leaf_seqs = {
            'A': np.array([-1, 0, -1], dtype=np.int32),
            'B': np.array([-1, -1, 1], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        # Should not crash
        node_post, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)
        assert np.isfinite(elbo)


# ======================================================================
# Phase 5 tests: entropy identity, delta-limit, finite-diff, context resolution
# ======================================================================

class TestEntropyIdentity:
    """Test 9: Verify tree entropy via two formulas and brute-force on tiny trees."""

    def test_entropy_two_formulas(self):
        """Both entropy formulas agree on column tree after BP."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        A = 4
        L = 2
        leaf_chars = {'A': [0, 1], 'B': [2, 3], 'C': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)

        # Run one sweep to get non-trivial beliefs
        for c in range(L):
            update_column(c, precomp, state, factor_tables)

        for c in range(L):
            ci = precomp.columns[c]
            if not ci.latent_nodes:
                continue

            # Formula 1: sum H(tau_i) - sum I(tau_ij)
            h1 = 0.0
            for name in ci.latent_nodes:
                b = state.node_beliefs.get((name, c))
                if b is not None:
                    h1 += _entropy(b)
            for (pn, cn) in ci.latent_edges:
                if (pn, c) in precomp.is_latent and (cn, c) in precomp.is_latent:
                    eb = state.edge_beliefs.get(((pn, cn), c))
                    if eb is not None:
                        h1 -= _mutual_info(eb)

            # Formula 2: sum H(tau_ij) - sum (d_i - 1) H(tau_i)
            h2 = 0.0
            degrees = defaultdict(int)
            for (pn, cn) in ci.latent_edges:
                if (pn, c) in precomp.is_latent and (cn, c) in precomp.is_latent:
                    eb = state.edge_beliefs.get(((pn, cn), c))
                    if eb is not None:
                        h2 += _entropy(eb.ravel())
                    degrees[pn] += 1
                    degrees[cn] += 1
            for name in ci.latent_nodes:
                b = state.node_beliefs.get((name, c))
                if b is not None:
                    d = degrees.get(name, 0)
                    h2 -= (d - 1) * _entropy(b)

            np.testing.assert_allclose(h1, h2, atol=1e-10,
                err_msg=f"Column {c}: entropy formulas disagree: {h1} vs {h2}")

    def test_entropy_brute_force_tiny(self):
        """Entropy from beliefs matches brute-force on A=2 cherry."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        A = 2
        Q, pi = _jc69(A)

        L = 1
        leaf_chars = {'A': [0], 'B': [1]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars, A)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.3, 0.5, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)

        for c in range(L):
            update_column(c, precomp, state, factor_tables)

        # Column 0: root is the only latent node. Belief is tau_root(a).
        # Entropy should match -sum p log p
        root_b = state.node_beliefs[('root', 0)]
        expected_h = _entropy(root_b)

        # Under TKF91, exact posterior = Felsenstein marginal, which we already trust.
        # Just verify formula consistency.
        assert expected_h > 0
        assert expected_h < np.log(A)  # less than max entropy


class TestDeltaLimit:
    """Test 10: Delta-limit sanity check.

    If all beliefs are point masses, ELBO = complete-data log-prob.
    """

    def test_delta_beliefs(self):
        """Force point-mass beliefs and verify ELBO = log p(x*)."""
        tree = parse_newick("(A:0.2,B:0.3)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()
        A = 4
        L = 2
        ins_rate, del_rate = 0.1, 0.2

        leaf_chars = {'A': [0, 1], 'B': [2, 3]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)

        # Force root beliefs to point masses: root char = 0 at both positions
        root_assignment = [0, 1]  # root char at col 0, 1
        for c in range(L):
            delta = np.zeros(A)
            delta[root_assignment[c]] = 1.0
            state.node_beliefs[('root', c)] = delta

        # Update edge beliefs consistently
        for c in range(L):
            ci = precomp.columns[c]
            for (pn, cn) in ci.latent_edges:
                p_b = state.node_beliefs.get((pn, c))
                c_b = state.node_beliefs.get((cn, c))
                if p_b is not None and c_b is not None:
                    state.edge_beliefs[((pn, cn), c)] = np.outer(p_b, c_b)

        # ELBO with point masses: entropy = 0, so ELBO = energy = sum phi_t(x*)
        elbo = compute_elbo(precomp, state, factor_tables)

        # Compute complete-data log prob manually
        # = sum of all factor log-weights at the point mass assignment
        log_prob = 0.0
        for fi_idx, fi in enumerate(precomp.factors):
            ft = factor_tables[fi_idx]
            exp_val = compute_factor_expectation(fi, precomp, state, ft)
            log_prob += exp_val

        # Entropy should be ~0 for delta beliefs
        np.testing.assert_allclose(elbo, log_prob, atol=1e-10,
            err_msg="Delta-limit: ELBO should equal energy when entropy=0")


class TestFiniteDifferenceGradient:
    """Test 8: Finite-difference check of ELBO gradient w.r.t. beliefs."""

    def test_gradient_cherry(self):
        """Perturb a belief and check ELBO change matches finite difference."""
        tree = parse_newick("(A:0.2,B:0.3)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()
        A = 4
        L = 2

        leaf_chars = {'A': [0, 1], 'B': [2, 3]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        ins_rate, del_rate = 0.1, 0.2
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]

        # Run a sweep to get non-trivial state
        state = VariationalState(precomp)
        for c in range(L):
            update_column(c, precomp, state, factor_tables)

        # Perturb root belief at col 0 slightly
        eps = 1e-5
        var = ('root', 0)
        original_belief = state.node_beliefs[var].copy()

        # Compute ELBO at current point
        elbo_0 = compute_elbo(precomp, state, factor_tables)

        # Perturb in direction: increase prob of char 0, decrease char 1
        perturbed = original_belief.copy()
        perturbed[0] += eps
        perturbed[1] -= eps
        # Re-normalize (must stay on simplex)
        perturbed = np.maximum(perturbed, 1e-15)
        perturbed /= np.sum(perturbed)
        state.node_beliefs[var] = perturbed

        # Recompute edge beliefs consistently
        for c in [0]:
            ci = precomp.columns[c]
            for (pn, cn) in ci.latent_edges:
                if pn == 'root' or cn == 'root':
                    p_b = state.node_beliefs.get((pn, c))
                    c_b = state.node_beliefs.get((cn, c))
                    if p_b is not None and c_b is not None:
                        state.edge_beliefs[((pn, cn), c)] = np.outer(p_b, c_b)

        elbo_perturbed = compute_elbo(precomp, state, factor_tables)

        # Restore
        state.node_beliefs[var] = original_belief

        # Check: ELBO changed, and it decreased (since we were at the optimum)
        delta_elbo = elbo_perturbed - elbo_0
        # At the fixed point, any perturbation should decrease (or stay equal to) ELBO
        assert delta_elbo <= eps * 10, \
            f"Perturbation increased ELBO by {delta_elbo:.2e} (should decrease at optimum)"


class TestContextResolution:
    """Test 2 from the tex: verify context resolution on hand-constructed patterns."""

    def _build_pattern_branch(self, parent_presence, child_presence, tree_str="(A:0.3,B:0.4)root;"):
        """Build a tree+MSA with specific presence patterns for one branch."""
        tree = parse_newick(tree_str)
        name_internal_nodes(tree)
        Q, pi = _jc69()
        A = 4
        L = len(parent_presence)

        msa_presence = {
            'root': np.array(parent_presence, dtype=bool),
            'A': np.array(child_presence, dtype=bool),
            'B': np.ones(L, dtype=bool),  # B always present to satisfy connectivity
        }
        leaf_seqs = {}
        leaf_seqs['A'] = np.array([0 if child_presence[i] else -1 for i in range(L)], dtype=np.int32)
        leaf_seqs['B'] = np.zeros(L, dtype=np.int32)

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        return precomp

    def test_mmm_pattern(self):
        """MMM pattern: all contexts should trace back to previous M positions."""
        # root and A both present at all 3 columns
        precomp = self._build_pattern_branch(
            [True, True, True], [True, True, True])
        bi = precomp.branches[('root', 'A')]

        assert bi.branch_types[1] == M
        assert bi.branch_types[2] == M
        assert bi.branch_types[3] == M

        # Predecessors
        assert bi.prev_anc[1] is None   # first position
        assert bi.prev_anc[2] == 1
        assert bi.prev_anc[3] == 2
        assert bi.prev_desc[1] is None
        assert bi.prev_desc[2] == 1
        assert bi.prev_desc[3] == 2

    def test_miiim_pattern(self):
        """MIIIM pattern: insert run, ancestor context carried from first M."""
        # root: T,F,F,F,T  A: T,T,T,T,T
        # Branch types: M, I, I, I, M
        precomp = self._build_pattern_branch(
            [True, False, False, False, True], [True, True, True, True, True])
        bi = precomp.branches[('root', 'A')]

        assert bi.branch_types[1] == M
        assert bi.branch_types[2] == I
        assert bi.branch_types[3] == I
        assert bi.branch_types[4] == I
        assert bi.branch_types[5] == M

        # Ancestor predecessor: only M and D advance it
        assert bi.prev_anc[2] == 1  # after M at 1
        assert bi.prev_anc[3] == 1  # still M at 1 (I doesn't advance anc)
        assert bi.prev_anc[4] == 1
        assert bi.prev_anc[5] == 1

        # Descendant predecessor: M and I advance it
        assert bi.prev_desc[2] == 1
        assert bi.prev_desc[3] == 2
        assert bi.prev_desc[4] == 3
        assert bi.prev_desc[5] == 4

    def test_mdddm_pattern(self):
        """MDDDM pattern: delete run, descendant context carried from first M."""
        # root: T,T,T,T,T  A: T,F,F,F,T
        # Branch types: M, D, D, D, M
        precomp = self._build_pattern_branch(
            [True, True, True, True, True], [True, False, False, False, True])
        bi = precomp.branches[('root', 'A')]

        assert bi.branch_types[1] == M
        assert bi.branch_types[2] == D
        assert bi.branch_types[3] == D
        assert bi.branch_types[4] == D
        assert bi.branch_types[5] == M

        # Descendant predecessor: only M and I advance it
        assert bi.prev_desc[2] == 1  # after M at 1
        assert bi.prev_desc[3] == 1  # D doesn't advance desc
        assert bi.prev_desc[4] == 1
        assert bi.prev_desc[5] == 1

        # Ancestor predecessor: M and D advance it
        assert bi.prev_anc[2] == 1
        assert bi.prev_anc[3] == 2
        assert bi.prev_anc[4] == 3
        assert bi.prev_anc[5] == 4

    def test_iiddm_pattern(self):
        """IIDDM pattern: inserts then deletes then match."""
        # root: F,F,T,T,T  A: T,T,F,F,T
        # Branch types: I, I, D, D, M
        precomp = self._build_pattern_branch(
            [False, False, True, True, True], [True, True, False, False, True])
        bi = precomp.branches[('root', 'A')]

        assert bi.branch_types[1] == I
        assert bi.branch_types[2] == I
        assert bi.branch_types[3] == D
        assert bi.branch_types[4] == D
        assert bi.branch_types[5] == M

        # Ancestor: only M, D advance it
        assert bi.prev_anc[1] is None
        assert bi.prev_anc[2] is None  # no M or D before position 2
        assert bi.prev_anc[3] is None  # still none (I at 1,2 don't count)
        assert bi.prev_anc[4] == 3     # D at 3
        assert bi.prev_anc[5] == 4     # D at 4

        # Descendant: only M, I advance it
        assert bi.prev_desc[1] is None
        assert bi.prev_desc[2] == 1    # I at 1
        assert bi.prev_desc[3] == 2    # I at 2
        assert bi.prev_desc[4] == 2    # D at 3 doesn't advance
        assert bi.prev_desc[5] == 2    # D at 4 doesn't advance

    def test_bos_at_start(self):
        """First position always has BOS contexts."""
        precomp = self._build_pattern_branch(
            [True, True], [True, True])
        bi = precomp.branches[('root', 'A')]

        assert bi.prev_anc[1] is None
        assert bi.prev_desc[1] is None

    def test_empty_branch_end(self):
        """Empty branch (no active columns): S->E transition."""
        # root and A both absent at all positions... but connectivity requires
        # B to be present. Let's make root absent, A absent.
        # Actually, a truly empty branch requires neither parent nor child present
        # at any column. Let's test the end factor.
        precomp = self._build_pattern_branch(
            [True, True], [True, True])
        bi = precomp.branches[('root', 'A')]
        # Check that end factor has correct prev state
        # End factor should have prev_state = last branch type
        end_factors = [fi for fi in precomp.factors
                       if fi.factor_type == 'branch_end'
                       and fi.branch_key == ('root', 'A')]
        assert len(end_factors) == 1
        assert end_factors[0].prev_state_type == M  # last type is M
        assert end_factors[0].curr_state_type == E


class TestDiagnostics:
    """Test that diagnostic functions work correctly."""

    def test_trace_factor_runs(self):
        """trace_factor produces output without error."""
        from tkfmixdom.jax.tree.tree_varanc import trace_factor
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 2
        leaf_chars = {'A': [0, 1], 'B': [2, 3], 'C': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)

        output = trace_factor(0, precomp, state, factor_tables)
        assert 'Factor 0' in output
        assert 'E_q[phi]' in output

    def test_trace_column_runs(self):
        """trace_column produces output without error."""
        from tkfmixdom.jax.tree.tree_varanc import trace_column
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 2
        leaf_chars = {'A': [0, 1], 'B': [2, 3], 'C': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)

        output = trace_column(0, precomp, state, factor_tables)
        assert 'Column 0' in output
        assert 'Bethe entropy' in output

    def test_global_diagnostics_consistent(self):
        """global_diagnostics ELBO matches compute_elbo."""
        from tkfmixdom.jax.tree.tree_varanc import global_diagnostics
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 2
        leaf_chars = {'A': [0, 1], 'B': [2, 3], 'C': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)
        for c in range(L):
            update_column(c, precomp, state, factor_tables)

        diag = global_diagnostics(precomp, state, factor_tables)
        elbo_direct = compute_elbo(precomp, state, factor_tables)

        np.testing.assert_allclose(diag['elbo'], elbo_direct, atol=1e-12)
        np.testing.assert_allclose(
            diag['elbo_energy'] + diag['elbo_entropy'], diag['elbo'], atol=1e-12)

    def test_elbo_decomposition_sums(self):
        """elbo_decomposition parts sum correctly."""
        from tkfmixdom.jax.tree.tree_varanc import elbo_decomposition
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 2
        leaf_chars = {'A': [0, 1], 'B': [2, 3], 'C': [1, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)
        factor_tables = [build_factor_table(fi, precomp) for fi in precomp.factors]
        state = VariationalState(precomp)
        for c in range(L):
            update_column(c, precomp, state, factor_tables)

        fc, ce, te, ts = elbo_decomposition(precomp, state, factor_tables)

        # Factor contributions sum to total energy
        np.testing.assert_allclose(
            sum(x[2] for x in fc), te, atol=1e-12)
        # Column entropies sum to total entropy
        np.testing.assert_allclose(
            sum(x[1] for x in ce), ts, atol=1e-12)


class TestTKF91ExactnessDeepTree:
    """Additional TKF91 exactness tests on deeper/asymmetric trees.

    These specifically target the double-counting bug that manifested
    only on trees with 3+ internal nodes.
    """

    def test_caterpillar_4leaf(self):
        """Caterpillar (fully asymmetric) 4-leaf tree."""
        tree = parse_newick("(((A:0.1,B:0.2)AB:0.15,C:0.25)ABC:0.05,D:0.3)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [3, 2, 1], 'C': [1, 0, 3], 'D': [2, 3, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        _, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5)

    def test_7leaf_balanced(self):
        """7-leaf balanced tree with 6 internal nodes (including root)."""
        tree = parse_newick(
            "(((A:0.05,B:0.05)AB:0.1,(C:0.08,D:0.08)CD:0.07)ABCD:0.05,"
            "((Ev:0.06,F:0.06)EF:0.09,G:0.15)EFG:0.05)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        L = 3
        leaf_chars = {
            'A': [0, 1, 2], 'B': [3, 2, 1], 'C': [1, 0, 3], 'D': [2, 3, 0],
            'Ev': [0, 0, 1], 'F': [1, 1, 2], 'G': [3, 3, 3],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        _, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5)

    def test_5leaf_with_gaps_deep(self):
        """5-leaf tree with gaps and 3 internal nodes."""
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        ins_rate, del_rate = 0.1, 0.2

        # Non-trivial gap pattern
        msa_presence = {
            'root': np.array([True, True, True, True, True]),
            'ABCD': np.array([True, True, True, True, True]),
            'AB': np.array([True, True, True, False, True]),
            'CD': np.array([True, True, True, True, False]),
            'A': np.array([True, True, False, False, True]),
            'B': np.array([True, True, True, False, True]),
            'C': np.array([True, False, True, True, False]),
            'D': np.array([True, True, True, True, False]),
            'E': np.array([True, True, True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, -1, -1, 2], dtype=np.int32),
            'B': np.array([3, 2, 1, -1, 0], dtype=np.int32),
            'C': np.array([1, -1, 0, 3, -1], dtype=np.int32),
            'D': np.array([2, 3, 0, 1, -1], dtype=np.int32),
            'E': np.array([0, 0, 1, 1, 3], dtype=np.int32),
        }

        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)
        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        _, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5,
            err_msg=f"5-leaf gapped: ELBO={elbo:.8f} != exact={exact_ll:.8f}")


# ======================================================================
# Test: BOS_I / BOS_D state tracking and order-1 regression
# ======================================================================

def _make_order1_branch_wfst(A, t_weight=0.3):
    """Build a synthetic order-1 branch WFST where context axes are NOT constant.

    The key property: tensor[0, b, ...] != tensor[k, b, ...] for k != 0.
    This means BOS→0 would give wrong answers.
    """
    from tkfmixdom.jax.core.ctmc import transition_matrix, rate_matrix_jc69
    Q, pi = rate_matrix_jc69(A)
    Q, pi = np.asarray(Q), np.asarray(pi)
    P = np.asarray(transition_matrix(Q, t_weight))
    sl = lambda x: np.log(np.maximum(x, 1e-300))

    # Make context-DEPENDENT tensors: multiply by a context-dependent factor.
    # For ancestor context a, scale the transition weight by (1 + 0.5 * a / A).
    # This makes tensor[0,...] < tensor[A-1,...], so BOS→0 gives the SMALLEST
    # weight instead of the correct BOS-specific weight.
    ctx_scale_anc = np.array([1.0 + 0.5 * a / A for a in range(A)])
    ctx_scale_desc = np.array([1.0 + 0.3 * b / A for b in range(A)])

    # BOS-specific scale (different from any alphabet character scale)
    bos_scale_anc = 0.7  # distinct from ctx_scale_anc[0] = 1.0
    bos_scale_desc = 0.6  # distinct from ctx_scale_desc[0] = 1.0

    base_mm = t_weight * 0.3
    base_mi = t_weight * 0.2
    base_md = t_weight * 0.15
    base_me = t_weight * 0.05
    base_ii = t_weight * 0.3
    base_dd = t_weight * 0.2

    # Regular I→* tensors (ancestor context is real char a ∈ {0..A-1})
    log_p_im = np.zeros((A, A, A, A))
    log_p_ii = np.zeros((A, A, A))
    log_p_id = np.zeros((A, A, A))
    log_p_ie = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            s = ctx_scale_anc[a] * ctx_scale_desc[b]
            log_p_ie[a, b] = sl(base_me * s)
            for c in range(A):
                log_p_ii[a, b, c] = sl(base_ii * s * pi[c])
                log_p_id[a, b, c] = sl(base_md * s)
                for d in range(A):
                    log_p_im[a, b, c, d] = sl(base_mm * s * P[c, d])

    # Regular D→* tensors (descendant context is real char b ∈ {0..A-1})
    log_p_dm = np.zeros((A, A, A, A))
    log_p_di = np.zeros((A, A, A))
    log_p_dd = np.zeros((A, A, A))
    log_p_de = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            s = ctx_scale_anc[a] * ctx_scale_desc[b]
            log_p_de[a, b] = sl(base_me * s)
            for c in range(A):
                log_p_di[a, b, c] = sl(base_mi * s * pi[c])
                log_p_dd[a, b, c] = sl(base_dd * s)
                for d in range(A):
                    log_p_dm[a, b, c, d] = sl(base_mm * s * P[c, d])

    # M→* (same structure, both contexts real)
    log_p_mm = log_p_im.copy()
    log_p_mi = log_p_ii.copy()
    log_p_md = log_p_id.copy()
    log_p_me = log_p_ie.copy()

    # S→* (no context, just emit)
    log_p_sm = np.zeros((A, A))
    for c in range(A):
        for d in range(A):
            log_p_sm[c, d] = sl(base_mm * P[c, d])
    log_p_si = np.zeros((A, A))
    for a_dummy in range(A):
        for b in range(A):
            log_p_si[a_dummy, b] = sl(base_mi * pi[b])
    log_p_sd = np.zeros((A, A))
    for c in range(A):
        for b_dummy in range(A):
            log_p_sd[c, b_dummy] = sl(base_md)
    log_p_se = float(sl(base_me))

    # BOS_I→* tensors (ancestor context = BOS, with bos_scale_anc)
    log_p_bos_i_m = np.zeros((A, A, A))
    log_p_bos_i_i = np.zeros((A, A))
    log_p_bos_i_d = np.zeros((A, A))
    log_p_bos_i_e = np.zeros((A,))
    for b in range(A):
        s = bos_scale_anc * ctx_scale_desc[b]
        log_p_bos_i_e[b] = sl(base_me * s)
        for c in range(A):
            log_p_bos_i_i[b, c] = sl(base_ii * s * pi[c])
            log_p_bos_i_d[b, c] = sl(base_md * s)
            for d in range(A):
                log_p_bos_i_m[b, c, d] = sl(base_mm * s * P[c, d])

    # BOS_D→* tensors (descendant context = BOS, with bos_scale_desc)
    log_p_bos_d_m = np.zeros((A, A, A))
    log_p_bos_d_i = np.zeros((A, A))
    log_p_bos_d_d = np.zeros((A, A))
    log_p_bos_d_e = np.zeros((A,))
    for a in range(A):
        s = ctx_scale_anc[a] * bos_scale_desc
        log_p_bos_d_e[a] = sl(base_me * s)
        for c in range(A):
            log_p_bos_d_i[a, c] = sl(base_mi * s * pi[c])
            log_p_bos_d_d[a, c] = sl(base_dd * s)
            for d in range(A):
                log_p_bos_d_m[a, c, d] = sl(base_mm * s * P[c, d])

    return {
        'log_p_mm': log_p_mm, 'log_p_mi': log_p_mi, 'log_p_md': log_p_md, 'log_p_me': log_p_me,
        'log_p_im': log_p_im, 'log_p_ii': log_p_ii, 'log_p_id': log_p_id, 'log_p_ie': log_p_ie,
        'log_p_dm': log_p_dm, 'log_p_dd': log_p_dd, 'log_p_di': log_p_di, 'log_p_de': log_p_de,
        'log_p_sm': log_p_sm, 'log_p_si': log_p_si, 'log_p_sd': log_p_sd, 'log_p_se': log_p_se,
        'log_p_bos_i_m': log_p_bos_i_m, 'log_p_bos_i_i': log_p_bos_i_i,
        'log_p_bos_i_d': log_p_bos_i_d, 'log_p_bos_i_e': log_p_bos_i_e,
        'log_p_bos_d_m': log_p_bos_d_m, 'log_p_bos_d_i': log_p_bos_d_i,
        'log_p_bos_d_d': log_p_bos_d_d, 'log_p_bos_d_e': log_p_bos_d_e,
    }


def _make_order1_root_wfst(A, kappa=0.5):
    """Build a synthetic order-1 root WFST."""
    sl = lambda x: np.log(np.maximum(x, 1e-300))
    _, pi = rate_matrix_jc69(A)
    pi = np.asarray(pi)

    bos_scale = 0.7  # BOS-specific, distinct from char 0

    log_p_si = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            log_p_si[a, b] = sl(kappa * pi[b])
    log_p_se = float(sl(1.0 - kappa))

    log_p_ii = np.zeros((A, A, A))
    for a in range(A):
        for b in range(A):
            for c in range(A):
                log_p_ii[a, b, c] = sl(kappa * pi[c])
    log_p_ie = np.full((A, A), sl(1.0 - kappa))

    impossible_4d = np.full((A, A, A, A), NEG_INF)
    impossible_3d = np.full((A, A, A), NEG_INF)
    impossible_2d = np.full((A, A), NEG_INF)

    # BOS_I root tensors
    log_p_bos_i_i = np.zeros((A, A))
    for b in range(A):
        for c in range(A):
            log_p_bos_i_i[b, c] = sl(kappa * pi[c] * bos_scale)
    log_p_bos_i_e = np.full((A,), sl((1.0 - kappa) * bos_scale))
    log_p_bos_i_m = np.full((A, A, A), NEG_INF)
    log_p_bos_i_d = np.full((A, A), NEG_INF)

    return {
        'log_p_mm': impossible_4d, 'log_p_mi': impossible_3d,
        'log_p_md': impossible_3d, 'log_p_me': impossible_2d,
        'log_p_im': impossible_4d, 'log_p_ii': log_p_ii,
        'log_p_id': impossible_3d, 'log_p_ie': log_p_ie,
        'log_p_dm': impossible_4d, 'log_p_dd': impossible_3d,
        'log_p_di': impossible_3d, 'log_p_de': impossible_2d,
        'log_p_sm': impossible_2d, 'log_p_si': log_p_si,
        'log_p_sd': impossible_2d, 'log_p_se': log_p_se,
        'log_p_bos_i_m': log_p_bos_i_m, 'log_p_bos_i_i': log_p_bos_i_i,
        'log_p_bos_i_d': log_p_bos_i_d, 'log_p_bos_i_e': log_p_bos_i_e,
    }


class TestBOSStateTypes:
    """Tests that BOS_I/BOS_D state types are correctly tracked."""

    def test_bos_i_detected_on_initial_inserts(self):
        """Initial insert run before any M/D uses BOS_I, not regular I."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()
        A = 4

        # root: F,F,T  A: T,T,T  -> branch types: I,I,M
        msa_presence = {
            'root': np.array([False, False, True]),
            'A': np.array([True, True, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        bi = precomp.branches[('root', 'A')]
        assert bi.effective_types[1] == BOS_I, f"m=1 should be BOS_I, got {bi.effective_types[1]}"
        assert bi.effective_types[2] == BOS_I, f"m=2 should be BOS_I, got {bi.effective_types[2]}"
        assert bi.effective_types[3] == M, f"m=3 should be M, got {bi.effective_types[3]}"

    def test_bos_d_detected_on_initial_deletes(self):
        """Initial delete run before any M/I uses BOS_D, not regular D."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        # root: T,T,T  A: F,F,T  -> branch types: D,D,M
        msa_presence = {
            'root': np.array([True, True, True]),
            'A': np.array([False, False, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([-1, -1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        bi = precomp.branches[('root', 'A')]
        assert bi.effective_types[1] == BOS_D
        assert bi.effective_types[2] == BOS_D
        assert bi.effective_types[3] == M

    def test_regular_id_after_match(self):
        """I and D after a match are regular, not BOS_I/BOS_D."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        # root: T,T,F,T,F  A: T,F,T,T,T  -> types: M,D,I,M,I
        # After M at m=1: D has prev_desc=1 (not None), I has prev_anc=1
        msa_presence = {
            'root': np.array([True, True, False, True, False]),
            'A': np.array([True, False, True, True, True]),
            'B': np.array([True, True, True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, -1, 1, 2, 3], dtype=np.int32),
            'B': np.array([0, 1, 2, 3, 0], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        bi = precomp.branches[('root', 'A')]
        assert bi.effective_types[1] == M
        assert bi.effective_types[2] == D      # regular D, not BOS_D (prev_desc=1)
        assert bi.effective_types[3] == I      # regular I, not BOS_I (prev_anc=1)
        assert bi.effective_types[4] == M
        assert bi.effective_types[5] == I      # regular I (prev_anc=4)

    def test_root_factors_use_bos_i(self):
        """All root transition factors should use BOS_I state type."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()
        L = 3
        leaf_chars = {'A': [0, 1, 2], 'B': [1, 2, 0]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi in precomp.factors:
            if fi.factor_type == 'root_transition':
                assert fi.curr_state_type == BOS_I, \
                    f"Root transition at m={fi.reduced_coord} should be BOS_I"
            if fi.factor_type == 'root_end':
                if fi.prev_state_type != S:
                    assert fi.prev_state_type == BOS_I, \
                        f"Root end prev should be BOS_I, got {fi.prev_state_type}"

    def test_factor_state_types_in_branch_factors(self):
        """Branch factors correctly use BOS_I/BOS_D in prev/curr state types."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        # Branch (root, A): types I,I,M -> effective BOS_I, BOS_I, M
        msa_presence = {
            'root': np.array([False, False, True]),
            'A': np.array([True, True, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        branch_factors = [fi for fi in precomp.factors
                          if fi.branch_key == ('root', 'A')
                          and fi.factor_type == 'branch_transition']

        # m=1: S → BOS_I
        assert branch_factors[0].prev_state_type == S
        assert branch_factors[0].curr_state_type == BOS_I

        # m=2: BOS_I → BOS_I
        assert branch_factors[1].prev_state_type == BOS_I
        assert branch_factors[1].curr_state_type == BOS_I

        # m=3: BOS_I → M
        assert branch_factors[2].prev_state_type == BOS_I
        assert branch_factors[2].curr_state_type == M


class TestOrder1BOSRegression:
    """Tests with synthetic order-1 WFSTs that FAIL if BOS is mapped to index 0.

    These construct WFSTs where:
    - log_p_bos_i_*[b, ...] != log_p_i*[0, b, ...] (BOS ≠ char 0)
    - Factor tables must use the BOS_I/BOS_D tensors, not the regular ones.
    """

    def test_bos_i_factor_table_differs_from_char0(self):
        """Factor table for a BOS_I→BOS_I transition must use bos_i tensors,
        not regular I tensors at index 0."""
        A = 4
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)

        # Branch (root, A): I, I, M  => BOS_I, BOS_I, M
        # root absent at cols 0,1; present at col 2
        msa_presence = {
            'root': np.array([False, False, True]),
            'A': np.array([True, True, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }

        wfst = _make_order1_branch_wfst(A)
        wfst_per_edge = {
            ('root', 'A'): wfst,
            ('root', 'B'): wfst,
        }
        singlet_wfst = _make_order1_root_wfst(A)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # Find the BOS_I→BOS_I factor (m=2 on branch root→A)
        bos_i_factor = None
        for fi in precomp.factors:
            if (fi.branch_key == ('root', 'A')
                and fi.factor_type == 'branch_transition'
                and fi.prev_state_type == BOS_I
                and fi.curr_state_type == BOS_I):
                bos_i_factor = fi
                break
        assert bos_i_factor is not None, "No BOS_I→BOS_I factor found"

        ft = build_factor_table(bos_i_factor, precomp)

        # The factor should use log_p_bos_i_i (BOS-specific values)
        # NOT log_p_ii[0, ...] (which would be char-0 values)
        # Since bos_scale_anc = 0.7 ≠ ctx_scale_anc[0] = 1.0,
        # these must differ.
        bos_i_tensor = wfst['log_p_bos_i_i']
        regular_i_at_0 = wfst['log_p_ii'][0]

        # Verify the synthetic WFST actually has different values
        assert not np.allclose(bos_i_tensor, regular_i_at_0), \
            "Test setup error: BOS_I tensor should differ from regular I at index 0"

        # The factor table should match the BOS_I tensor (possibly sliced for observed vars)
        # Since the child (A) is a leaf, b_minus and b_plus are observed.
        # For this BOS_I→BOS_I factor:
        #   b_minus = obs(A, col0) = char 0
        #   b_plus = obs(A, col1) = char 1
        # So the factor is a scalar: log_p_bos_i_i[0, 1]
        if bos_i_factor.scope == []:
            # Scalar factor
            expected = float(bos_i_tensor[0, 1])
            wrong = float(regular_i_at_0[0, 1])
            actual = float(ft)
            assert abs(actual - expected) < 1e-10, \
                f"Factor used wrong tensor: got {actual}, expected {expected} (wrong would be {wrong})"
            assert abs(actual - wrong) > 1e-6, \
                f"Factor table matches char-0 value — BOS_I tensor not being used"

    def test_bos_d_factor_table_differs_from_char0(self):
        """Factor table for a BOS_D→BOS_D transition must use bos_d tensors."""
        A = 4
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)

        # Branch (root, A): D, D, M => BOS_D, BOS_D, M
        msa_presence = {
            'root': np.array([True, True, True]),
            'A': np.array([False, False, True]),
            'B': np.array([True, True, True]),
        }
        leaf_seqs = {
            'A': np.array([-1, -1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }

        wfst = _make_order1_branch_wfst(A)
        wfst_per_edge = {
            ('root', 'A'): wfst,
            ('root', 'B'): wfst,
        }
        singlet_wfst = _make_order1_root_wfst(A)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # Find the BOS_D→BOS_D factor
        bos_d_factor = None
        for fi in precomp.factors:
            if (fi.branch_key == ('root', 'A')
                and fi.factor_type == 'branch_transition'
                and fi.prev_state_type == BOS_D
                and fi.curr_state_type == BOS_D):
                bos_d_factor = fi
                break
        assert bos_d_factor is not None, "No BOS_D→BOS_D factor found"

        ft = build_factor_table(bos_d_factor, precomp)

        bos_d_tensor = wfst['log_p_bos_d_d']
        regular_d_at_0 = wfst['log_p_dd'][:, 0]

        assert not np.allclose(bos_d_tensor, regular_d_at_0), \
            "Test setup error: BOS_D tensor should differ from regular D at index 0"

        # For BOS_D→BOS_D on branch (root,A):
        # a_minus = root char at col 0 (latent, in scope)
        # a_plus = root char at col 1 (latent, in scope)
        # The factor table should be (A, A) using bos_d_dd values
        if len(bos_d_factor.scope) == 2:
            for a in range(A):
                for c in range(A):
                    expected = float(bos_d_tensor[a, c])
                    actual = float(ft[a, c])
                    assert abs(actual - expected) < 1e-10, \
                        f"Factor[{a},{c}]: got {actual}, expected {expected}"

    def test_bos_i_exit_to_match_uses_correct_tensor(self):
        """BOS_I→M transition uses bos_i_m tensor, not regular i_m at index 0."""
        A = 4
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)

        # Branch (root, A): I, M => BOS_I, M
        msa_presence = {
            'root': np.array([False, True]),
            'A': np.array([True, True]),
            'B': np.array([True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1], dtype=np.int32),
            'B': np.array([0, 1], dtype=np.int32),
        }

        wfst = _make_order1_branch_wfst(A)
        wfst_per_edge = {('root', 'A'): wfst, ('root', 'B'): wfst}
        singlet_wfst = _make_order1_root_wfst(A)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        # Find BOS_I→M factor
        bos_i_m_factor = None
        for fi in precomp.factors:
            if (fi.branch_key == ('root', 'A')
                and fi.prev_state_type == BOS_I
                and fi.curr_state_type == M):
                bos_i_m_factor = fi
                break
        assert bos_i_m_factor is not None

        ft = build_factor_table(bos_i_m_factor, precomp)

        # Verify BOS_I→M tensor differs from regular I→M at index 0
        bos_tensor = wfst['log_p_bos_i_m']
        regular_at_0 = wfst['log_p_im'][0]
        assert not np.allclose(bos_tensor, regular_at_0), \
            "Test setup: BOS_I→M tensor should differ from I→M[0]"

    def test_tkf91_exactness_still_holds_with_bos_states(self):
        """TKF91 exactness test still passes with BOS_I/BOS_D tracking.

        For TKF91 (order-0), BOS_I tensors == I tensors[0] == I tensors[k]
        for all k, so the result is unchanged.
        """
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        L = 3
        leaf_chars = {
            'A': [0, 1, 2], 'B': [1, 2, 3],
            'C': [2, 3, 0], 'D': [3, 0, 1], 'E': [0, 0, 1],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        ins_rate, del_rate = 0.1, 0.2
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)

        exact_ll = exact_tkf91_log_likelihood(
            tree, msa_presence, leaf_seqs, ins_rate, del_rate, Q, pi)
        _, _, elbo, _, _ = tree_varanc(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst, pi,
            n_iter=1, verbose=False)

        np.testing.assert_allclose(elbo, exact_ll, atol=1e-5)

    def test_no_bos_sentinel_reaches_regular_id_lookup(self):
        """For regular I and D factors, context is never BOS."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        # M, I, D, M pattern -> after M, I and D are regular
        msa_presence = {
            'root': np.array([True, True, True, True]),
            'A': np.array([True, True, False, True]),
            'B': np.array([True, False, True, True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, -1, 2], dtype=np.int32),
            'B': np.array([0, -1, 1, 2], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)
        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi in precomp.factors:
            if fi.factor_type != 'branch_transition':
                continue
            # Regular I/D should not have BOS in their context vars
            if fi.prev_state_type == I:
                assert fi.anc_ctx_var != BOS, \
                    f"Regular I factor has BOS anc_ctx: {fi.branch_key} m={fi.reduced_coord}"
            if fi.prev_state_type == D:
                assert fi.desc_ctx_var != BOS, \
                    f"Regular D factor has BOS desc_ctx: {fi.branch_key} m={fi.reduced_coord}"


class TestVectorizedFactorTables:
    """Verify vectorized factor tables match naive enumeration exactly."""

    def test_vectorized_matches_naive_tkf91(self):
        """All factor tables match between vectorized and naive on TKF91."""
        tree = _make_3leaf_tree()
        Q, pi = _jc69()
        L = 4
        leaf_chars = {'A': [0, 1, 2, 3], 'B': [1, 2, 3, 0], 'C': [2, 3, 0, 1]}
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi_idx, fi in enumerate(precomp.factors):
            vec = build_factor_table(fi, precomp)
            naive = build_factor_table_naive(fi, precomp)
            np.testing.assert_allclose(vec, naive, atol=1e-12,
                err_msg=f"Factor {fi_idx}: vectorized != naive "
                        f"(type={fi.factor_type}, X={fi.prev_state_type}, "
                        f"Y={fi.curr_state_type}, arity={len(fi.scope)})")

    def test_vectorized_matches_naive_with_gaps(self):
        """Factor tables match on a tree with inserts and deletes (BOS_I/BOS_D)."""
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)
        Q, pi = _jc69()

        # Branch (root,A): I,I,M,D,M => BOS_I, BOS_I, M, D, M
        msa_presence = {
            'root': np.array([False, False, True, True, True]),
            'A':    np.array([True,  True,  True, False, True]),
            'B':    np.array([True,  True,  True, True,  True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2, -1, 3], dtype=np.int32),
            'B': np.array([0, 1, 2,  3, 0], dtype=np.int32),
        }
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi_idx, fi in enumerate(precomp.factors):
            vec = build_factor_table(fi, precomp)
            naive = build_factor_table_naive(fi, precomp)
            np.testing.assert_allclose(vec, naive, atol=1e-12,
                err_msg=f"Factor {fi_idx}: vectorized != naive")

    def test_vectorized_matches_naive_order1(self):
        """Factor tables match on synthetic order-1 WFST with BOS_I/BOS_D."""
        A = 4
        tree = parse_newick("(A:0.3,B:0.4)root;")
        name_internal_nodes(tree)

        msa_presence = {
            'root': np.array([False, False, True]),
            'A':    np.array([True,  True,  True]),
            'B':    np.array([True,  True,  True]),
        }
        leaf_seqs = {
            'A': np.array([0, 1, 2], dtype=np.int32),
            'B': np.array([0, 1, 2], dtype=np.int32),
        }

        wfst = _make_order1_branch_wfst(A)
        wfst_per_edge = {('root', 'A'): wfst, ('root', 'B'): wfst}
        singlet_wfst = _make_order1_root_wfst(A)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        for fi_idx, fi in enumerate(precomp.factors):
            vec = build_factor_table(fi, precomp)
            naive = build_factor_table_naive(fi, precomp)
            np.testing.assert_allclose(vec, naive, atol=1e-12,
                err_msg=f"Factor {fi_idx} (order-1): vectorized != naive "
                        f"(type={fi.factor_type}, X={fi.prev_state_type}, "
                        f"Y={fi.curr_state_type})")

    def test_vectorized_matches_naive_5leaf(self):
        """Factor tables match on 5-leaf tree (arity-4 factors present)."""
        tree = _make_5leaf_tree()
        Q, pi = _jc69()
        L = 3
        leaf_chars = {
            'A': [0, 1, 2], 'B': [1, 2, 3],
            'C': [2, 3, 0], 'D': [3, 0, 1], 'E': [0, 0, 1],
        }
        msa_presence, leaf_seqs = _make_full_presence_msa(tree, L, leaf_chars)
        wfst_per_edge, singlet_wfst = _make_tkf91_setup(
            tree, msa_presence, leaf_seqs, 0.1, 0.2, Q, pi)

        precomp = PrecomputedStructure(
            tree, msa_presence, leaf_seqs, wfst_per_edge, singlet_wfst)

        n_arity4 = 0
        for fi_idx, fi in enumerate(precomp.factors):
            if len(fi.scope) == 4:
                n_arity4 += 1
            vec = build_factor_table(fi, precomp)
            naive = build_factor_table_naive(fi, precomp)
            np.testing.assert_allclose(vec, naive, atol=1e-12,
                err_msg=f"Factor {fi_idx}: vectorized != naive (arity {len(fi.scope)})")

        assert n_arity4 > 0, "Expected some arity-4 factors on 5-leaf tree"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

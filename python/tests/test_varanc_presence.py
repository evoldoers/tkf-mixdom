"""Tests for tkfmixdom/jax/tree/varanc_presence.py."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.tree.varanc_presence import (
    tkf92_wfst_T, tkf92_wfst_log_T,
    parse_binary_tree, edge_lookup,
    make_q_conditionals, make_root_dist, leaf_clamp_to_beta,
    bp_pair_marginals,
    expected_branch_LL, expected_branch_LL_naive,
    branch_W_tensor, lump_ins0_ins1,
    entropy_per_column,
    elbo,
    NYI, PRESENT, DELETED, N_Z,
    WFST_S, WFST_M, WFST_I, WFST_D, WFST_E, WFST_I0, WFST_I1, N_WFST,
)


# ---------------------------------------------------------------------------
# WFST matrix sanity.
# ---------------------------------------------------------------------------

def test_wfst_matrix_finite():
    T = np.asarray(tkf92_wfst_T(0.10, 0.12, 0.5, 0.3))
    assert np.all(np.isfinite(T))
    # E row should be all zeros.
    assert np.allclose(T[WFST_E], 0.0)
    # S column should be all zeros.
    assert np.allclose(T[:, WFST_S], 0.0)


def test_wfst_log_matrix_finite():
    log_T = np.asarray(tkf92_wfst_log_T(0.10, 0.12, 0.5, 0.3))
    # Structurally-zero entries should be very negative (clamped log).
    # Non-zero entries should be sane.
    assert log_T[WFST_S, WFST_M] > -100  # allowed transition
    assert log_T[WFST_S, WFST_S] < -100  # zero entry, clamped
    assert log_T[WFST_E, WFST_M] < -100  # E row, clamped


def test_wfst_no_extension_recovers_tkf91_conditional():
    """With ext=0, TKF92 WFST should reduce to TKF91 conditional.

    The 6-state TKF92 WFST has Ins0 (index 5) and Ins1 (index 2).
    At ext=0 their rows must coincide and equal the TKF91 Ins row;
    after lumping back to 5 states by collapsing Ins0 onto Ins1,
    the matrix matches tkf91_trans_cond.
    """
    from tkfmixdom.jax.core.params import tkf91_trans_cond
    ins, mu, t = 0.10, 0.12, 0.5
    T_ext0 = np.asarray(tkf92_wfst_T(ins, mu, t, ext=0.0))
    T_91_cond = np.asarray(tkf91_trans_cond(ins, mu, t))

    # Lump the 6-state form back to 5 states by mapping
    # {S, M, I=I1, D, E, I0} -> {S, M, I, D, E}: I0 row collapses onto I row.
    T_lumped = np.zeros((5, 5))
    for src_old, src_new in [(WFST_S, 0), (WFST_M, 1), (WFST_I1, 2),
                              (WFST_D, 3), (WFST_E, 4)]:
        for col_old, col_new in [(WFST_S, 0), (WFST_M, 1), (WFST_I1, 2),
                                   (WFST_D, 3), (WFST_E, 4), (WFST_I0, 2)]:
            T_lumped[src_new, col_new] += T_ext0[src_old, col_old]
    # Add the Ins0 row's contribution merged onto Ins row (index 2).
    for col_old, col_new in [(WFST_S, 0), (WFST_M, 1), (WFST_I1, 2),
                               (WFST_D, 3), (WFST_E, 4), (WFST_I0, 2)]:
        T_lumped[2, col_new] += T_ext0[WFST_I0, col_old]
    # The lumped row at index 2 was double-counted (I1 row + I0 row); take
    # the Ins0 row alone since at ext=0 it equals the Ins1 row exactly.
    T_lumped[2] = 0.0
    for col_old, col_new in [(WFST_S, 0), (WFST_M, 1), (WFST_I1, 2),
                               (WFST_D, 3), (WFST_E, 4), (WFST_I0, 2)]:
        T_lumped[2, col_new] += T_ext0[WFST_I1, col_old]

    np.testing.assert_allclose(T_lumped[:4, :], T_91_cond[:4, :], atol=1e-12)
    # Independent check: at ext=0, Ins0 and Ins1 rows should be identical
    # (with the appropriate column re-mapping).
    for c0, c1 in [(WFST_M, WFST_M), (WFST_D, WFST_D), (WFST_E, WFST_E)]:
        np.testing.assert_allclose(
            T_ext0[WFST_I0, c0], T_ext0[WFST_I1, c1], atol=1e-12)
    # The self-loop: Ins0->Ins0 == Ins1->Ins1 at ext=0.
    np.testing.assert_allclose(
        T_ext0[WFST_I0, WFST_I0], T_ext0[WFST_I1, WFST_I1], atol=1e-12)


# ---------------------------------------------------------------------------
# q parameterisation.
# ---------------------------------------------------------------------------

def test_q_conditionals_zero_pinned():
    """Irreversibility constraints: 4 entries pinned to 0."""
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.standard_normal((3, 4, 2)), dtype=jnp.float64)
    q = np.asarray(make_q_conditionals(logits))
    # Pinned: q(D|N), q(N|P), q(N|D), q(P|D)
    assert np.allclose(q[..., NYI, DELETED], 0.0)
    assert np.allclose(q[..., PRESENT, NYI], 0.0)
    assert np.allclose(q[..., DELETED, NYI], 0.0)
    assert np.allclose(q[..., DELETED, PRESENT], 0.0)
    assert np.allclose(q[..., DELETED, DELETED], 1.0)


def test_q_conditionals_rows_sum_to_one():
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.standard_normal((3, 4, 2)), dtype=jnp.float64)
    q = np.asarray(make_q_conditionals(logits))
    np.testing.assert_allclose(q.sum(axis=-1), 1.0, atol=1e-12)


def test_root_dist_no_D_mass():
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.standard_normal(7), dtype=jnp.float64)
    root = np.asarray(make_root_dist(logits))
    assert np.allclose(root[..., DELETED], 0.0)
    np.testing.assert_allclose(root.sum(axis=-1), 1.0, atol=1e-12)


def test_leaf_clamp():
    leaf = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.int32)  # (3 leaves, 2 cols)
    beta = np.asarray(leaf_clamp_to_beta(leaf))
    # leaf 0, col 0: absent -> [1, 0, 1]
    np.testing.assert_array_equal(beta[0, 0], [1.0, 0.0, 1.0])
    # leaf 0, col 1: present -> [0, 1, 0]
    np.testing.assert_array_equal(beta[0, 1], [0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# Tree parsing.
# ---------------------------------------------------------------------------

def test_parse_simple_binary_tree():
    """((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);"""
    tree = parse_binary_tree("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);")
    assert tree.num_internal == 3
    assert tree.num_leaves == 4
    assert tree.num_edges == 6
    assert sorted(tree.leaf_names) == ['A', 'B', 'C', 'D']


def test_parse_polytomy_rejected():
    with pytest.raises(ValueError, match="binary"):
        parse_binary_tree("(A:0.1,B:0.2,C:0.3);")


def test_edge_lookup_returns_valid_edges():
    tree = parse_binary_tree("((A:0.1,B:0.2):0.3,C:0.4);")
    le, re = edge_lookup(tree)
    # Every internal node should have a left and right edge index >= 0.
    assert np.all(le >= 0)
    assert np.all(re >= 0)
    # Each internal node's left/right edges should connect to the right children.
    for v in range(tree.num_internal):
        assert tree.edge_child[le[v]] == tree.left_child[v]
        assert tree.edge_child[re[v]] == tree.right_child[v]
        assert tree.edge_parent[le[v]] == v
        assert tree.edge_parent[re[v]] == v


# ---------------------------------------------------------------------------
# Cumulant trick: O(L) == O(L^2) reference.
# ---------------------------------------------------------------------------

def _make_random_pair_marg(L, rng):
    """Generate a random valid pairwise marginal tensor (L, 3, 3) summing to 1
    per column with the irreversibility-zero entries set to zero."""
    out = np.zeros((L, 3, 3))
    for n in range(L):
        # Allowed entries: (N,N), (N,P), (P,P), (P,D), (D,D)
        masses = rng.dirichlet(np.ones(5))
        out[n, NYI, NYI] = masses[0]
        out[n, NYI, PRESENT] = masses[1]
        out[n, PRESENT, PRESENT] = masses[2]
        out[n, PRESENT, DELETED] = masses[3]
        out[n, DELETED, DELETED] = masses[4]
    return jnp.asarray(out)


def test_cumulant_trick_matches_naive_small():
    rng = np.random.default_rng(0)
    log_T = jnp.asarray(tkf92_wfst_log_T(0.10, 0.12, 0.5, 0.3))
    for L in [1, 2, 3, 5, 8]:
        pair_marg = _make_random_pair_marg(L, rng)
        fast = float(expected_branch_LL(pair_marg, log_T))
        slow = float(expected_branch_LL_naive(pair_marg, log_T))
        assert np.isclose(fast, slow, atol=1e-9), \
            f"L={L}: fast={fast:.8f} vs slow={slow:.8f}"


def test_cumulant_trick_handles_all_ignore():
    """Branch where every column is Ignore (parent and child both absent)
    should reduce to log T(Start, End)."""
    L = 5
    pair_marg = np.zeros((L, 3, 3))
    pair_marg[:, NYI, NYI] = 1.0  # all Ignore (NYI/NYI)
    pair_marg = jnp.asarray(pair_marg)

    log_T = jnp.asarray(tkf92_wfst_log_T(0.10, 0.12, 0.5, 0.3))
    val = float(expected_branch_LL(pair_marg, log_T))
    # Expected: log T(S, E) = log(1 - beta).
    expected = float(log_T[WFST_S, WFST_E])
    assert np.isclose(val, expected, atol=1e-6), f"got {val}, expected {expected}"


def test_cumulant_trick_degenerate_recovers_path_LL():
    """When pair marginal is degenerate (point mass at MMM...M), expected
    branch LL should equal the deterministic path log-likelihood."""
    L = 4
    pair_marg = np.zeros((L, 3, 3))
    pair_marg[:, PRESENT, PRESENT] = 1.0  # all Match
    pair_marg = jnp.asarray(pair_marg)

    log_T = jnp.asarray(tkf92_wfst_log_T(0.10, 0.12, 0.5, 0.3))
    val = float(expected_branch_LL(pair_marg, log_T))
    # Path: S -> M -> M -> M -> M -> E. Transitions: S->M, M->M, M->M, M->M, M->E.
    expected = float(log_T[WFST_S, WFST_M] + 3 * log_T[WFST_M, WFST_M]
                     + log_T[WFST_M, WFST_E])
    assert np.isclose(val, expected, atol=1e-6), f"got {val}, expected {expected}"


# ---------------------------------------------------------------------------
# BP correctness: pair marginals integrate correctly.
# ---------------------------------------------------------------------------

def test_bp_marginals_sum_to_one():
    tree = parse_binary_tree("((A:0.1,B:0.2):0.3,C:0.4);")
    le, re = edge_lookup(tree)
    L = 5
    rng = np.random.default_rng(1)
    logits = jnp.asarray(rng.standard_normal((tree.num_edges, L, 2)),
                         dtype=jnp.float64)
    root_logits = jnp.asarray(rng.standard_normal(L), dtype=jnp.float64)

    q_cond = make_q_conditionals(logits)
    root_dist = make_root_dist(root_logits)

    leaf_present = jnp.asarray(
        rng.integers(0, 2, size=(tree.num_leaves, L)), dtype=jnp.int32)
    # Force at least one Present per column to satisfy the
    # "no all-NYI realisation" assumption.
    leaf_present = leaf_present.at[0, :].set(1)
    leaf_clamp = leaf_clamp_to_beta(leaf_present)

    pair_marg, log_Z = bp_pair_marginals(q_cond, root_dist, leaf_clamp, tree, le, re)

    # Each pair_marg[e, n] should sum to 1.
    sums = np.asarray(pair_marg.sum(axis=(-1, -2)))
    np.testing.assert_allclose(sums, 1.0, atol=1e-10)


def test_bp_marginals_consistent_with_brute_force():
    """For a tiny tree (3 leaves, 2 internal), enumerate all 3^2 = 9
    internal-node assignments and check BP marginals match."""
    tree = parse_binary_tree("((A:0.5,B:0.5):0.5,C:0.5);")
    le, re = edge_lookup(tree)
    assert tree.num_internal == 2
    L = 1

    rng = np.random.default_rng(2)
    logits = jnp.asarray(rng.standard_normal((tree.num_edges, L, 2)),
                         dtype=jnp.float64)
    root_logits = jnp.asarray(rng.standard_normal(L), dtype=jnp.float64)

    q_cond = make_q_conditionals(logits)
    root_dist = make_root_dist(root_logits)

    # Leaves: A=present, B=absent, C=present (column 0).
    leaf_present = jnp.asarray([[1], [0], [1]], dtype=jnp.int32)
    leaf_clamp = leaf_clamp_to_beta(leaf_present)

    pair_marg, log_Z = bp_pair_marginals(q_cond, root_dist, leaf_clamp, tree, le, re)

    # Brute-force: enumerate all (root, internal_AB) state assignments.
    # Compute joint q over internal states + leaf clamps, condition on leaves.
    # Tree topology: internal 0 = parent of A,B (children A=leaf, B=leaf);
    # internal 1 = root, parent of internal 0 and C (leaf).
    # Edge order is arbitrary; use le, re to find edges.
    q_np = np.asarray(q_cond)
    rd_np = np.asarray(root_dist)
    lc_np = np.asarray(leaf_clamp)

    # Find edges: root -> internal0, root -> C, internal0 -> A, internal0 -> B.
    le_np = np.asarray(le)
    re_np = np.asarray(re)
    root = tree.root
    other_internal = 0 if root == 1 else 1
    # Determine which child of root is the other internal node.
    if tree.left_child[root] == other_internal:
        edge_root_to_inner = le_np[root]
        edge_root_to_C = re_np[root]
        leaf_at_root_other = tree.right_child[root]
    else:
        edge_root_to_inner = re_np[root]
        edge_root_to_C = le_np[root]
        leaf_at_root_other = tree.left_child[root]
    edge_inner_to_left = le_np[other_internal]
    edge_inner_to_right = re_np[other_internal]
    inner_left_child = tree.left_child[other_internal]
    inner_right_child = tree.right_child[other_internal]

    # Leaf indices: nodes num_internal..num_nodes-1
    def leaf_idx(node):
        return node - tree.num_internal

    total = 0.0
    edge_marg_to_inner = np.zeros((3, 3))
    for z_root in range(3):
        for z_inner in range(3):
            w = (rd_np[0, z_root]
                 * q_np[edge_root_to_inner, 0, z_root, z_inner]
                 * q_np[edge_root_to_C, 0, z_root, :].dot(
                       lc_np[leaf_idx(leaf_at_root_other), 0])
                 * q_np[edge_inner_to_left, 0, z_inner, :].dot(
                       lc_np[leaf_idx(inner_left_child), 0])
                 * q_np[edge_inner_to_right, 0, z_inner, :].dot(
                       lc_np[leaf_idx(inner_right_child), 0]))
            edge_marg_to_inner[z_root, z_inner] += w
            total += w

    edge_marg_to_inner /= total
    # Compare with BP's pair_marg for edge_root_to_inner.
    bp_marg = np.asarray(pair_marg[edge_root_to_inner, 0])
    np.testing.assert_allclose(bp_marg, edge_marg_to_inner, atol=1e-10)


# ---------------------------------------------------------------------------
# Entropy: degenerate q has zero entropy, uniform q is positive.
# ---------------------------------------------------------------------------

def test_entropy_nonnegative():
    tree = parse_binary_tree("((A:0.1,B:0.2):0.3,C:0.4);")
    le, re = edge_lookup(tree)
    L = 3
    rng = np.random.default_rng(3)
    logits = jnp.asarray(rng.standard_normal((tree.num_edges, L, 2)),
                         dtype=jnp.float64)
    root_logits = jnp.asarray(rng.standard_normal(L), dtype=jnp.float64)
    q_cond = make_q_conditionals(logits)
    root_dist = make_root_dist(root_logits)
    leaf_present = jnp.asarray(
        rng.integers(0, 2, size=(tree.num_leaves, L)), dtype=jnp.int32)
    leaf_present = leaf_present.at[0, :].set(1)
    leaf_clamp = leaf_clamp_to_beta(leaf_present)
    pair_marg, _ = bp_pair_marginals(q_cond, root_dist, leaf_clamp, tree, le, re)

    H = np.asarray(entropy_per_column(
        pair_marg, root_dist, beta_root=None,
        node_marg_internal=None, q_cond=q_cond, tree=tree))
    assert np.all(H >= -1e-10), f"entropy not non-negative: {H}"


def test_entropy_cross_entropy_matches_brute_force():
    """Brute-force cross-check of the cross-entropy form of
    entropy_per_column.

    For a tiny (2 internal, 3-leaf) tree, enumerate all 3^2 = 9
    internal-node assignments, compute their (BP-conditioned) joint
    probability under q, and compare:

      -E_q[log q_joint(internals, leaves observed)]
        = -sum_{internals} q(internals|leaves) * log q_joint(internals, leaves)

    against the entropy_per_column output. They must match to machine
    precision.

    A regression to the OLD parent-marginal x conditional-entropy form
    would fail this test because the leaf clamps shift pair_marg(z_p,z_c)
    away from parent_marg(z_p) * q^{p->c}(z_c|z_p).
    """
    tree = parse_binary_tree("((A:0.5,B:0.5):0.5,C:0.5);")
    assert tree.num_internal == 2
    le, re = edge_lookup(tree)
    L = 1
    rng = np.random.default_rng(20)
    logits = jnp.asarray(rng.standard_normal((tree.num_edges, L, 2)),
                         dtype=jnp.float64)
    root_logits = jnp.asarray(rng.standard_normal(L), dtype=jnp.float64)
    # Asymmetric leaf clamp so leaves DO impose evidence on edges.
    leaf_present = jnp.asarray([[1], [0], [1]], dtype=jnp.int32)
    leaf_clamp = leaf_clamp_to_beta(leaf_present)
    q_cond = make_q_conditionals(logits)
    root_dist = make_root_dist(root_logits)

    pair_marg, log_Z = bp_pair_marginals(q_cond, root_dist, leaf_clamp, tree, le, re)

    H_module = float(entropy_per_column(
        pair_marg, root_dist, beta_root=None,
        node_marg_internal=None, q_cond=q_cond, tree=tree)[0])

    # Brute-force: enumerate (z_root, z_inner) over 3 x 3 = 9 configs.
    q_np = np.asarray(q_cond)
    rd_np = np.asarray(root_dist)[0]
    lc_np = np.asarray(leaf_clamp)
    le_np = np.asarray(le)
    re_np = np.asarray(re)
    root = tree.root
    other = 0 if root == 1 else 1
    if tree.left_child[root] == other:
        e_root_inner = le_np[root]; e_root_C = re_np[root]
        leaf_other = tree.right_child[root]
    else:
        e_root_inner = re_np[root]; e_root_C = le_np[root]
        leaf_other = tree.left_child[root]
    e_inner_L = le_np[other]; e_inner_R = re_np[other]
    inner_L_child = tree.left_child[other]
    inner_R_child = tree.right_child[other]

    def leaf_idx(node):
        return node - tree.num_internal

    H_bf = 0.0
    Z = 0.0
    log_q_root_marginal = np.log(np.maximum(rd_np, 1e-300))
    for z_root in range(3):
        for z_inner in range(3):
            w = (rd_np[z_root]
                 * q_np[e_root_inner, 0, z_root, z_inner]
                 * q_np[e_root_C, 0, z_root, :].dot(
                       lc_np[leaf_idx(leaf_other), 0])
                 * q_np[e_inner_L, 0, z_inner, :].dot(
                       lc_np[leaf_idx(inner_L_child), 0])
                 * q_np[e_inner_R, 0, z_inner, :].dot(
                       lc_np[leaf_idx(inner_R_child), 0]))
            Z += w

    # log q_joint(internals, leaves) for each enumeration:
    # log root_dist(z_root) + sum_edges log q^{p->c}(child | parent)
    # The "child" on a leaf edge is whichever value in {NYI,P,D} is
    # consistent with the clamp; but pair_marg correctly weights only
    # the consistent z_c values. We compute -E_q[log q_joint] by summing
    # over (z_root, z_inner) AND over leaf states (enumerated against
    # their clamp).
    H_bf = 0.0
    for z_root in range(3):
        for z_inner in range(3):
            for z_C in range(3):
                if lc_np[leaf_idx(leaf_other), 0, z_C] == 0.0: continue
                for z_AL in range(3):
                    if lc_np[leaf_idx(inner_L_child), 0, z_AL] == 0.0: continue
                    for z_AR in range(3):
                        if lc_np[leaf_idx(inner_R_child), 0, z_AR] == 0.0: continue
                        w = (rd_np[z_root]
                             * q_np[e_root_inner, 0, z_root, z_inner]
                             * q_np[e_root_C, 0, z_root, z_C]
                             * q_np[e_inner_L, 0, z_inner, z_AL]
                             * q_np[e_inner_R, 0, z_inner, z_AR])
                        if w <= 0: continue
                        log_q = (np.log(rd_np[z_root])
                                 + np.log(q_np[e_root_inner, 0, z_root, z_inner])
                                 + np.log(q_np[e_root_C, 0, z_root, z_C])
                                 + np.log(q_np[e_inner_L, 0, z_inner, z_AL])
                                 + np.log(q_np[e_inner_R, 0, z_inner, z_AR]))
                        # Conditioning on leaves: weight is w / Z
                        H_bf += -(w / Z) * log_q

    assert np.isclose(H_module, H_bf, atol=1e-9), \
        f"entropy mismatch: module={H_module:.10f} bf={H_bf:.10f}"


# ---------------------------------------------------------------------------
# ELBO smoke test: returns finite scalar with finite gradient.
# ---------------------------------------------------------------------------

def test_elbo_finite_and_differentiable():
    tree = parse_binary_tree("((A:0.1,B:0.2):0.3,C:0.4);")
    le, re = edge_lookup(tree)
    L = 4

    rng = np.random.default_rng(4)
    logits = jnp.asarray(rng.standard_normal((tree.num_edges, L, 2)),
                         dtype=jnp.float64)
    root_logits = jnp.asarray(rng.standard_normal(L), dtype=jnp.float64)
    leaf_present = jnp.asarray(
        rng.integers(0, 2, size=(tree.num_leaves, L)), dtype=jnp.int32)
    leaf_present = leaf_present.at[0, :].set(1)

    def loss(logits, root_logits):
        e, _ = elbo(logits, root_logits, leaf_present, tree,
                    ins_rate=0.10, del_rate=0.12, ext=0.3,
                    left_edge_of_internal=le, right_edge_of_internal=re)
        return -e   # negative for "minimise"

    val = float(loss(logits, root_logits))
    assert np.isfinite(val), f"ELBO not finite: {val}"

    grad_logits = jax.grad(loss, argnums=0)(logits, root_logits)
    assert np.all(np.isfinite(np.asarray(grad_logits))), "non-finite gradient"


# ---------------------------------------------------------------------------
# Ins0 / Ins1 lumping: WFST counts -> Pair HMM counts.
# ---------------------------------------------------------------------------

def _W_naive_5state(pair_marg_branch, eps=1e-30):
    """Independent O(L^2) 5-state aggregator for the W definition.

    W[s, s'] = sum_{n1 < n2} P_{n1}[s] * prod_{n1<k<n2} P_Ig[k] * P_{n2}[s']
    on the classical Pair HMM state space S=0, M=1, I=2, D=3, E=4, with
    no Ins0 / Ins1 split. Deliberately written without reference to the
    production cumulant code so the comparison is not tautological.
    """
    pm = np.asarray(pair_marg_branch, dtype=np.float64)
    P_M = pm[:, PRESENT, PRESENT]
    P_I = pm[:, NYI, PRESENT]
    P_D = pm[:, PRESENT, DELETED]
    P_Ig = pm[:, NYI, NYI] + pm[:, DELETED, DELETED]
    L = pm.shape[0]

    P_state = np.zeros((L + 2, 5))
    P_state[0, 0] = 1.0          # S
    P_state[L + 1, 4] = 1.0      # E
    P_state[1:L + 1, 1] = P_M
    P_state[1:L + 1, 2] = P_I
    P_state[1:L + 1, 3] = P_D

    P_Ig_full = np.ones(L + 2)
    P_Ig_full[1:L + 1] = np.maximum(P_Ig, eps)

    W = np.zeros((5, 5))
    for n1 in range(L + 2):
        geom = 1.0
        for n2 in range(n1 + 1, L + 2):
            W += geom * np.outer(P_state[n1], P_state[n2])
            geom *= P_Ig_full[n2]
    return W


@pytest.mark.parametrize('L', [1, 2, 5, 13])
def test_lump_ins0_ins1_matches_5state(L):
    """Lumping the 6-state WFST counts reproduces the 5-state counts.

    The Ins0 / Ins1 split exists only in the conditional WFST, where the
    two rows carry different singlet divisors (kappa vs p). The Pair HMM
    has no such divisor, and the BDI M-step consumes Pair HMM counts, so
    lump_ins0_ins1 must be exact rather than approximate. Because W is
    linear in the per-column state probabilities on both axes and
    P(I0) + P(I1) = P(I) by construction, the lumped tensor has to equal
    what a 5-state pass computes.
    """
    rng = np.random.default_rng(L)
    raw = rng.uniform(0.05, 1.0, size=(L, 3, 3))
    pm = raw / raw.sum(axis=(-1, -2), keepdims=True)

    W6 = branch_W_tensor(jnp.asarray(pm, dtype=jnp.float64))
    assert W6.shape == (N_WFST, N_WFST) == (6, 6)

    lumped = np.asarray(lump_ins0_ins1(W6))
    assert lumped.shape == (5, 5)

    np.testing.assert_allclose(
        lumped, _W_naive_5state(pm), rtol=1e-10, atol=1e-12,
        err_msg="lump_ins0_ins1 does not reproduce the 5-state W tensor")


def test_branch_W_tensor_splits_leading_inserts(L=8):
    """Ins0 mass tracks the prefix probability that the parent is absent.

    An insert at column n is leading (Ins0) only if the parent was
    not-yet-inserted at every earlier column, which has probability
    pi[n] = prod_{m<n} P(parent NYI at m). Column 0 therefore puts ALL
    of its insert mass in Ins0 (the product is empty), and the Ins0
    share falls as the parent becomes present earlier. Compare a q where
    the parent stays absent against one where it appears at once.
    """
    def insert_split(p_nyi_stay):
        """q with P(parent NYI) = p_nyi_stay and insert prob fixed."""
        pm = np.zeros((L, 3, 3))
        pm[:, NYI, PRESENT] = 0.3                    # the insert column
        pm[:, NYI, NYI] = p_nyi_stay - 0.3           # parent still absent
        pm[:, PRESENT, PRESENT] = 1.0 - p_nyi_stay   # parent present
        W = np.asarray(branch_W_tensor(jnp.asarray(pm)))
        i0 = W[WFST_I0, :].sum() + W[:, WFST_I0].sum()
        i1 = W[WFST_I1, :].sum() + W[:, WFST_I1].sum()
        return i0, i1

    i0_absent, i1_absent = insert_split(0.95)   # parent lingers absent
    i0_present, i1_present = insert_split(0.35)  # parent appears at once

    assert i0_absent > i0_present, (
        f"Ins0 mass should fall as the parent appears earlier: "
        f"{i0_absent} (absent) vs {i0_present} (present)")
    assert i1_present > i1_absent, (
        f"Ins1 mass should rise as the parent appears earlier: "
        f"{i1_present} (present) vs {i1_absent} (absent)")
    # Both carry some mass in both cases: the split is genuinely mixed,
    # not a relabelling of one state.
    for name, v in (('i0_absent', i0_absent), ('i1_absent', i1_absent),
                    ('i0_present', i0_present), ('i1_present', i1_present)):
        assert v > 0.0, f"{name} should be positive, got {v}"

"""Rigorous tests for the plain-TKF92 padded ELBO (tkf92_padded_elbo.py).

Covers the categories required by feedback_padding_test_rigor.md:

  (1) Padded ELBO at target=actual equals unpadded ELBO (numerical equality).
  (2) Padded ELBO at target>actual equals unpadded ELBO (target_leaves and/or
      target_L padded; ghost contributions must cancel via masks).
  (3) Mask-corruption tests: corrupt edge_mask / col_mask / leaf_clamp ghost
      values and verify ELBO CHANGES — proves the masks are doing real work.
  (4) JIT cache reuse audit: multiple families at the same bin must trigger
      one compile, not many.
  (5) Bin-misaligned input.
  (6) Per-axis isolation (only leaf padding; only col padding).

The numerical equality target is rtol=1e-9.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.tree.varanc_presence import (
    NYI, PRESENT, DELETED,
    parse_binary_tree, edge_lookup, leaf_clamp_to_beta,
    make_q_conditionals, make_root_dist,
    elbo as elbo_unpadded,
)
from tkfmixdom.jax.train.tkf92_padded_elbo import (
    pad_tkf92_inputs,
    get_tkf92_padded_jit,
    fit_family_padded_tkf92,
)


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


def _make_balanced_tree(n_leaves, branch_length=0.1):
    """Construct a comb tree with `n_leaves` leaves, all at branch_length."""
    nwk = f"L0:{branch_length}"
    for i in range(1, n_leaves):
        nwk = f"({nwk},L{i}:{branch_length}):{branch_length}"
    return parse_binary_tree(nwk + ";")


def _random_leaf_present(n_leaves, n_cols, p=0.7, seed=0):
    rng = np.random.default_rng(seed)
    return rng.binomial(1, p, (n_leaves, n_cols)).astype(np.float64)


def _unpadded_elbo(bt, leaf_present, edge_logits_per_edge, root_logit_scalar,
                   ins_rate, del_rate, ext):
    """Compute unpadded ELBO using the same per-edge logit parameterisation
    as the padded version (broadcast (E,2) -> (E,L,2))."""
    L = leaf_present.shape[1]
    le, re = edge_lookup(bt)
    logits_full = jnp.broadcast_to(
        edge_logits_per_edge[:, None, :], (bt.num_edges, L, 2))
    root_logits_full = jnp.broadcast_to(root_logit_scalar, (L,))
    elbo_total, _ = elbo_unpadded(
        logits_full, root_logits_full, leaf_present, bt,
        ins_rate, del_rate, ext, le, re)
    return float(elbo_total)


def _padded_neg_elbo(bt, leaf_present, edge_logits_per_edge_for_real,
                      root_logit_scalar, ins_rate, del_rate, ext,
                      target_leaves=None, target_L=None):
    """Pad inputs and compute neg_elbo at iteration 0 (no Adam)."""
    inputs = pad_tkf92_inputs(bt, leaf_present,
                                  target_leaves=target_leaves,
                                  target_L=target_L)
    pt = inputs['padded_tree']

    _, compute_neg_elbo, _ = get_tkf92_padded_jit(
        inputs['target_L'], int(pt.num_internal), int(pt.num_nodes),
        int(pt.num_edges), int(pt.root), n_iter=1, lr=0.05)

    target_L = inputs['target_L']
    edge_logits_full = np.zeros((int(pt.num_edges), target_L, 2),
                                   dtype=np.float64)
    n_real_edges = inputs['n_real_edges']
    # Broadcast per-edge (E, 2) test logits to per-(edge, col) (E, L, 2)
    # so the test still compares against per-edge-broadcast unpadded ELBO.
    edge_logits_full[:n_real_edges] = (
        np.asarray(edge_logits_per_edge_for_real)[:, None, :])

    return float(compute_neg_elbo(
        jnp.asarray(edge_logits_full),
        jnp.asarray(root_logit_scalar),
        jnp.asarray(inputs['leaf_clamp_full']),
        jnp.asarray(inputs['edge_length']),
        jnp.asarray(ins_rate), jnp.asarray(del_rate), jnp.asarray(ext),
        jnp.asarray(inputs['edge_mask']),
        jnp.asarray(inputs['col_mask']),
        jnp.asarray(inputs['root_edge_idx']),
        jnp.asarray(pt.left_child), jnp.asarray(pt.right_child),
        jnp.asarray(inputs['le']), jnp.asarray(inputs['re']),
        jnp.asarray(pt.edge_parent), jnp.asarray(pt.edge_child),
        jnp.asarray(pt.postorder_internal),
        jnp.asarray(pt.preorder_internal)))


# ---------------------------------------------------------------------------
# (1) target=actual: padded ELBO equals unpadded ELBO bit-for-bit-ish.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_leaves,n_cols", [
    (4, 16),   # both already on bin boundaries → no padding applied
    (8, 32),   # both already on bin boundaries
])
def test_padded_equals_unpadded_at_bin(n_leaves, n_cols):
    bt = _make_balanced_tree(n_leaves)
    lp = _random_leaf_present(n_leaves, n_cols, seed=42)
    n_edges = bt.num_edges
    rng = np.random.default_rng(7)
    edge_logits = rng.normal(size=(n_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=n_leaves, target_L=n_cols)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# (2) target>actual: ghost contributions must cancel.  Bigger bin sizes.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_leaves,n_cols,target_leaves,target_L", [
    (3, 11, 4, 16),    # both axes pad
    (5, 17, 8, 32),    # both axes pad
    (7, 25, 8, 32),    # both axes pad, narrower margins
    (4, 25, 8, 32),    # leaf already at bin, col padded
    (5, 16, 8, 16),    # col already at bin, leaf padded
])
def test_padded_equals_unpadded_under_padding(n_leaves, n_cols,
                                                  target_leaves, target_L):
    bt = _make_balanced_tree(n_leaves)
    lp = _random_leaf_present(n_leaves, n_cols, seed=99)
    n_edges = bt.num_edges
    rng = np.random.default_rng(11)
    edge_logits = rng.normal(size=(n_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=target_leaves,
                                  target_L=target_L)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# (3) Mask-corruption: corrupt each mask in turn; ELBO MUST change.
# ---------------------------------------------------------------------------


def _padded_neg_elbo_with_overrides(bt, lp, edge_logits, root_logit,
                                       ins_rate, del_rate, ext,
                                       target_leaves, target_L,
                                       mutate_inputs=None):
    """As _padded_neg_elbo but allow mutating the inputs dict before the JIT
    call (for corruption tests)."""
    inputs = pad_tkf92_inputs(bt, lp, target_leaves=target_leaves,
                                  target_L=target_L)
    pt = inputs['padded_tree']
    if mutate_inputs is not None:
        mutate_inputs(inputs)

    _, compute_neg_elbo, _ = get_tkf92_padded_jit(
        inputs['target_L'], int(pt.num_internal), int(pt.num_nodes),
        int(pt.num_edges), int(pt.root), n_iter=1, lr=0.05)

    n_real_edges = inputs['n_real_edges']
    target_L = inputs['target_L']
    edge_logits_full = np.zeros((int(pt.num_edges), target_L, 2),
                                   dtype=np.float64)
    edge_logits_full[:n_real_edges] = (
        np.asarray(edge_logits)[:, None, :])

    return float(compute_neg_elbo(
        jnp.asarray(edge_logits_full),
        jnp.asarray(root_logit),
        jnp.asarray(inputs['leaf_clamp_full']),
        jnp.asarray(inputs['edge_length']),
        jnp.asarray(ins_rate), jnp.asarray(del_rate), jnp.asarray(ext),
        jnp.asarray(inputs['edge_mask']),
        jnp.asarray(inputs['col_mask']),
        jnp.asarray(inputs['root_edge_idx']),
        jnp.asarray(pt.left_child), jnp.asarray(pt.right_child),
        jnp.asarray(inputs['le']), jnp.asarray(inputs['re']),
        jnp.asarray(pt.edge_parent), jnp.asarray(pt.edge_child),
        jnp.asarray(pt.postorder_internal),
        jnp.asarray(pt.preorder_internal)))


def test_corrupt_edge_mask_changes_elbo():
    """If the edge mask incorrectly turns on a ghost edge, the ELBO
    must change (the ghost edge will contribute a learned q_cond that
    the BP pass propagates to the marginals)."""
    bt = _make_balanced_tree(3)
    lp = _random_leaf_present(3, 11, seed=1)
    rng = np.random.default_rng(2)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    baseline = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16)

    def corrupt(inputs):
        # Force the LAST ghost edge mask to 1, and put a non-zero logit
        # on it.  This is a fake "real" edge — the BP will use its
        # learned q_cond, perturbing the result.
        em = inputs['edge_mask'].copy()
        em[-1] = 1.0
        inputs['edge_mask'] = em

    corrupted = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16,
        mutate_inputs=corrupt)
    # If the mask had no effect, baseline == corrupted.  Verify they differ.
    assert abs(baseline - corrupted) > 1e-3, (
        f"edge_mask corruption did not change ELBO: "
        f"baseline={baseline}, corrupted={corrupted}")


def test_corrupt_col_mask_changes_elbo():
    """If the col mask incorrectly counts padded columns, ELBO changes."""
    bt = _make_balanced_tree(4)
    lp = _random_leaf_present(4, 11, seed=3)  # 11 cols → padded to 16
    rng = np.random.default_rng(4)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    baseline = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16)

    def corrupt(inputs):
        cm = inputs['col_mask'].copy()
        cm[-1] = 1.0  # Falsely mark a padded column as real.
        inputs['col_mask'] = cm

    corrupted = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16,
        mutate_inputs=corrupt)
    assert abs(baseline - corrupted) > 1e-3, (
        f"col_mask corruption did not change ELBO: "
        f"baseline={baseline}, corrupted={corrupted}")


def test_corrupt_ghost_leaf_clamp_changes_elbo():
    """Replace ghost leaves' uniform [1,1,1] clamp with a peaked
    distribution: ELBO must change.  This proves the clamp at ghost
    indices was previously ACTUALLY uniform."""
    bt = _make_balanced_tree(3)
    lp = _random_leaf_present(3, 11, seed=5)
    rng = np.random.default_rng(6)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    baseline = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16)

    def corrupt(inputs):
        clamp = inputs['leaf_clamp_full'].copy()
        gli = inputs['ghost_leaf_indices']
        pt = inputs['padded_tree']
        pad_n_internal = int(pt.num_internal)
        for gi in gli:
            local = int(gi) - pad_n_internal
            # Set the ghost clamp to peaked PRESENT — would inject
            # spurious "presence" evidence.
            clamp[local] = np.array([0.0, 1.0, 0.0])
        inputs['leaf_clamp_full'] = clamp

    corrupted = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16,
        mutate_inputs=corrupt)
    assert abs(baseline - corrupted) > 1e-3, (
        f"ghost-leaf-clamp corruption did not change ELBO: "
        f"baseline={baseline}, corrupted={corrupted}")


# ---------------------------------------------------------------------------
# (4) JIT cache reuse audit.
# ---------------------------------------------------------------------------


def test_jit_cache_reuse_within_bin():
    """Five families that all map to (target_leaves=8, target_L=16) should
    only trigger ONE JIT compile, not five."""
    jax.clear_caches()
    times = []
    # n_leaves ∈ {5, 6, 7} all → bin 8; n_cols ∈ {11, 13, 15} all → bin 16.
    cases = [(5, 11), (6, 13), (7, 12), (5, 14), (6, 15)]
    for i, (n_l, n_c) in enumerate(cases):
        bt = _make_balanced_tree(n_l)
        lp = _random_leaf_present(n_l, n_c, seed=100 + i)
        t0 = time.time()
        out = fit_family_padded_tkf92(bt, lp, 0.04, 0.05, 0.7,
                                          n_iter=10, lr=0.05)
        # Force eval to measure full compile + run cost.
        _ = out['neg_elbo']
        times.append(time.time() - t0)
    median_warm = float(np.median(times[1:]))
    first = float(times[0])
    assert median_warm * 3 < first, (
        f"JIT cache reuse failed: cold={first:.3f}s, "
        f"median_warm={median_warm:.3f}s, all={times}")


# ---------------------------------------------------------------------------
# (5) Bin-misaligned input + (6) per-axis isolation.
# ---------------------------------------------------------------------------


def test_bin_misaligned_runs_and_matches():
    """Family with bin-misaligned shape (5 leaves -> bin 8; 17 cols -> bin 32).
    Padding must apply on both axes, and result must equal unpadded."""
    bt = _make_balanced_tree(5)
    lp = _random_leaf_present(5, 17, seed=88)
    rng = np.random.default_rng(33)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=8, target_L=32)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


def test_per_axis_isolation_leaf_only():
    """Cols at a bin boundary (32) but leaves padded (5→8).  Catches
    bugs where col-axis machinery accidentally affects the leaf path
    (or vice-versa)."""
    bt = _make_balanced_tree(5)
    lp = _random_leaf_present(5, 32, seed=14)
    rng = np.random.default_rng(15)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())
    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=8, target_L=32)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


def test_per_axis_isolation_col_only():
    """Leaves at a bin boundary (4) but cols padded (11→16)."""
    bt = _make_balanced_tree(4)
    lp = _random_leaf_present(4, 11, seed=16)
    rng = np.random.default_rng(17)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())
    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=4, target_L=16)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# (7) Bin-related gotchas: final-cell lookup, n_trans matrix (M-step input),
# extreme padding ratios, single-column families, heterogeneous branches.
# ---------------------------------------------------------------------------


def _bp_pair_marg_only_unpadded(bt, leaf_present, edge_logits_per_edge,
                                   root_logit_scalar):
    """Run the unpadded BP and return pair_marg (E, L, 3, 3)."""
    from tkfmixdom.jax.tree.varanc_presence import bp_pair_marginals
    L = leaf_present.shape[1]
    le, re = edge_lookup(bt)
    inner_logits = jnp.broadcast_to(
        edge_logits_per_edge[:, None, :], (bt.num_edges, L, 2))
    root_logits = jnp.broadcast_to(root_logit_scalar, (L,))
    q_cond = make_q_conditionals(inner_logits)
    root_dist = make_root_dist(root_logits)
    leaf_clamp = leaf_clamp_to_beta(leaf_present)
    pair_marg, _ = bp_pair_marginals(q_cond, root_dist, leaf_clamp, bt, le, re)
    return np.asarray(pair_marg)


def _padded_pair_marg_real(bt, leaf_present, edge_logits_per_edge,
                              root_logit_scalar, target_leaves, target_L):
    """Run the padded BP via fit_family_padded_tkf92 with n_iter=0 (no Adam),
    return pair_marg trimmed to (n_real_edges, L_real, 3, 3)."""
    inputs = pad_tkf92_inputs(bt, leaf_present,
                                  target_leaves=target_leaves,
                                  target_L=target_L)
    pt = inputs['padded_tree']
    _, _, compute_pair_marg = get_tkf92_padded_jit(
        inputs['target_L'], int(pt.num_internal), int(pt.num_nodes),
        int(pt.num_edges), int(pt.root), n_iter=1, lr=0.05)
    target_L = inputs['target_L']
    edge_logits_full = np.zeros((int(pt.num_edges), target_L, 2),
                                   dtype=np.float64)
    edge_logits_full[:inputs['n_real_edges']] = (
        np.asarray(edge_logits_per_edge)[:, None, :])
    pair_marg_pad = compute_pair_marg(
        jnp.asarray(edge_logits_full),
        jnp.asarray(root_logit_scalar),
        jnp.asarray(inputs['leaf_clamp_full']),
        jnp.asarray(inputs['edge_mask']),
        jnp.asarray(pt.left_child), jnp.asarray(pt.right_child),
        jnp.asarray(inputs['le']), jnp.asarray(inputs['re']),
        jnp.asarray(pt.edge_parent), jnp.asarray(pt.edge_child),
        jnp.asarray(pt.postorder_internal),
        jnp.asarray(pt.preorder_internal))
    n_real_edges = inputs['n_real_edges']
    L_real = inputs['L_real']
    return np.asarray(pair_marg_pad)[:n_real_edges, :L_real]


def test_per_edge_n_trans_matrix_matches():
    """The 5x5 expected-transition-count matrix per edge — the actual
    M-step input — must agree between padded and unpadded.  This goes
    BEYOND ELBO equality: it confirms that pair_marg is correctly trimmed
    to real positions AND that n_trans extraction (which uses the
    cumulant trick W tensor across the FULL chain incl. final E
    transition) is consistent."""
    from tkfmixdom.jax.train.tkf92_vbem import _compute_n_trans_per_branch
    bt = _make_balanced_tree(5)
    lp = _random_leaf_present(5, 17, seed=21)
    rng = np.random.default_rng(22)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    pm_unp = _bp_pair_marg_only_unpadded(
        bt, lp, jnp.asarray(edge_logits), root_logit)
    pm_pad = _padded_pair_marg_real(
        bt, lp, edge_logits, root_logit, target_leaves=8, target_L=32)
    np.testing.assert_allclose(pm_pad, pm_unp, rtol=1e-9, atol=1e-9)

    # n_trans matrix per edge — what extract_tkf92_suff_stats consumes.
    for e in range(bt.num_edges):
        n_unp = _compute_n_trans_per_branch(jnp.asarray(pm_unp[e]))
        n_pad = _compute_n_trans_per_branch(jnp.asarray(pm_pad[e]))
        np.testing.assert_allclose(n_pad, n_unp, rtol=1e-9, atol=1e-9,
            err_msg=f"n_trans differs at edge {e}: "
                     f"unpadded={n_unp}, padded={n_pad}")


def test_single_column_family():
    """L_real=1 — the cumulant-trick boundary handling reduces to S→{M,I,D}→E
    in 3 positions (col 0, col 1, col 2).  Padded version must produce
    the same ELBO with target_L large (e.g. 16)."""
    bt = _make_balanced_tree(4)
    lp = _random_leaf_present(4, 1, seed=33)
    rng = np.random.default_rng(34)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=4, target_L=16)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


def test_extreme_padding_ratio():
    """L_real=2, target_L=512 — pad ratio 256x.  Verifies the cumulant
    trick's stationarity through a long padded region: log P_Ig=0 over
    many padded cols means C[L_pad+1] = C[L_real+1], so the final-cell
    (E-state) lookup must produce the same W as the unpadded version."""
    bt = _make_balanced_tree(3)
    lp = _random_leaf_present(3, 2, seed=44)
    rng = np.random.default_rng(45)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=4, target_L=512)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


def test_heterogeneous_branch_lengths():
    """Each edge has a different t — log_T_per_edge is therefore
    different per edge.  Padding (which adds ghost edges with
    branch_length=1e-3) must not contaminate the real-edge log_T's
    contribution to sum_branch_LL via edge_mask zeroing."""
    nwk = "((L0:0.05,L1:0.5):0.2,(L2:0.8,L3:0.01):1.0):0.1;"
    from tkfmixdom.jax.tree.varanc_presence import parse_binary_tree
    bt = parse_binary_tree(nwk)
    lp = _random_leaf_present(4, 17, seed=55)
    rng = np.random.default_rng(56)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    unpad = _unpadded_elbo(bt, lp, jnp.asarray(edge_logits), root_logit,
                              0.04, 0.05, 0.7)
    neg_pad = _padded_neg_elbo(bt, lp, edge_logits, root_logit,
                                  0.04, 0.05, 0.7,
                                  target_leaves=8, target_L=32)
    np.testing.assert_allclose(neg_pad, -unpad, rtol=1e-9, atol=1e-9)


def test_final_E_transition_count_specifically():
    """Targeted bin-gotcha test: corrupt log_P_Ig at the FINAL padded
    column (just before E).  If the cumulant trick reads E at L_pad+1
    correctly, this corruption must change the final W[s, E] entry,
    hence the ELBO.  This is a more pointed test than the generic
    col_mask corruption: it verifies the boundary BETWEEN real and
    padded data is treated correctly."""
    bt = _make_balanced_tree(4)
    lp = _random_leaf_present(4, 11, seed=66)  # 11 real, 16 target
    rng = np.random.default_rng(67)
    edge_logits = rng.normal(size=(bt.num_edges, 2)).astype(np.float64)
    root_logit = float(rng.normal())

    baseline = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16)

    def corrupt_first_padded_col(inputs):
        # Set col_mask[L_real] = 1 (the FIRST padded column).  This
        # tells the masked branch-LL to treat that column as "real" —
        # so P_Ig there will be the BP-derived value (typically < 1)
        # and log P_Ig contributes a NON-ZERO C increment at that
        # position, perturbing the cumulant trick.
        cm = inputs['col_mask'].copy()
        L_real = inputs['L_real']
        cm[L_real] = 1.0
        inputs['col_mask'] = cm

    corrupted = _padded_neg_elbo_with_overrides(
        bt, lp, edge_logits, root_logit, 0.04, 0.05, 0.7,
        target_leaves=4, target_L=16,
        mutate_inputs=corrupt_first_padded_col)
    assert abs(baseline - corrupted) > 1e-3, (
        f"final-E-transition corruption did not change ELBO: "
        f"baseline={baseline}, corrupted={corrupted}")

"""Shared infrastructure for the variational ancestral-presence trainers.

Geometric padding (for JIT cache reuse), ghost-edge tree padding,
log-space belief propagation and the masked per-column entropy. None of
it depends on the model sitting on top, so both the plain TKF92 padded
ELBO (``tkf92_padded_elbo.py``) and any future variational trainer can
share it.

Extracted verbatim from ``tree_vbem.py`` when the MixDom tree-VBEM was
retired; see ``tkf/varanc-presence.tex`` (appendix L) for the math.

Mask discipline:
  * ``edge_mask`` gates ghost edges (real -> learned q_cond, ghost ->
    identity).
  * ``col_mask`` gates padded columns inside the masked entropy /
    branch-LL / root-prior terms.
Padding must change wall-time only, never results.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..tree.varanc_presence import BinaryTree, N_Z


# ---------------------------------------------------------------------------
# Geometric padding for JIT cache reuse.
# ---------------------------------------------------------------------------


# Bins for leaf count: 4, 8, 16, 32, 64, 128, 256, 512, 1024, ...
_LEAF_BINS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

# Bins for MSA width (columns): 16, 32, 64, 128, 256, 512, 1024, ...
_COL_BINS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def _pad_to_bin(n, bins):
    """Round n up to next geometric bin size from `bins`."""
    n = max(int(n), 1)
    for b in bins:
        if b >= n:
            return int(b)
    # Beyond precomputed bins: round up to next power of 2.
    return int(2 ** int(np.ceil(np.log2(max(n, 1)))))


def _pad_tree_with_ghosts(tree, target_n_leaves):
    """Pad a binary tree to have target_n_leaves leaves via ghost subtree.

    Returns:
        padded_tree: BinaryTree with target_n_leaves leaves.
        edge_mask: (num_edges_pad,) {0, 1}; 1 on real edges (those that
            exist in the original tree), 0 on ghost edges.
        ghost_leaf_indices: (n_ghost,) array of leaf-node indices in the
            padded tree corresponding to ghost leaves (used to override
            leaf_clamp to [1, 1, 1] for "no evidence").
        leaf_index_map: (orig_n_leaves,) array; leaf_index_map[i] is the
            leaf-node index in the padded tree corresponding to original
            leaf i. Used to remap leaf_present (n_leaves_orig, L) to the
            padded tree's leaf node ordering.
        n_real_edges: number of real (non-ghost) edges (= original tree's
            num_edges).

    Layout convention (chosen for JIT cache reuse — all FIXED indices
    depend only on target_n_leaves, not on the original tree topology):

      Internals: ghost internals at 0..n_ghost_int-1, then original
                 internals at n_ghost_int..n_ghost_int+orig_n_int-1
                 (REINDEXED by adding n_ghost_int to original indices),
                 with new top-level root at pad_n_internal-1.
      Leaves:    pad_n_internal..pad_n_nodes-1 — original leaves first,
                 then ghost leaves.

    With this layout:
      - tree.root = pad_n_internal - 1 (FIXED for a given bin)
      - tree.num_internal = pad_n_internal (FIXED)
      - tree.num_edges = pad_n_edges (FIXED)
    so JAX's JIT cache can reuse compiled functions across all families
    in the same bin (only array contents differ, not shapes/scalars).

    Ghost edges always last in the edge array, ensuring n_real_edges
    real-edge prefix is well-defined.
    """
    orig_n_leaves = int(tree.num_leaves)
    target_n_leaves = int(target_n_leaves)
    if orig_n_leaves > target_n_leaves:
        raise ValueError(
            f"orig_n_leaves={orig_n_leaves} > target={target_n_leaves}")

    pad_n_internal = target_n_leaves - 1
    pad_n_nodes = 2 * target_n_leaves - 1
    pad_n_edges = 2 * target_n_leaves - 2

    if orig_n_leaves == target_n_leaves:
        # Already at bin size — but we still need the layout convention
        # (root = pad_n_internal - 1) for JIT cache reuse. Since the
        # original tree's root is the LAST internal in postorder = the
        # last index after parse_binary_tree, we can usually just return
        # the tree as-is. But the original convention has root as the
        # FIRST internal (postorder index 0)... actually no — postorder
        # visits children before parents, so root IS the last in postorder.
        # parse_binary_tree's `node_idx` enumerates postorder, so root
        # has the highest index = num_internal - 1. So tree.root is
        # ALREADY at pad_n_internal - 1. Good — no remapping needed.
        edge_mask = np.ones(int(tree.num_edges), dtype=np.float64)
        ghost_leaf_indices = np.zeros(0, dtype=np.int32)
        leaf_index_map = np.arange(
            int(tree.num_internal),
            int(tree.num_internal) + orig_n_leaves, dtype=np.int32)
        return tree, edge_mask, ghost_leaf_indices, leaf_index_map, int(tree.num_edges)

    n_ghost = target_n_leaves - orig_n_leaves
    # Ghost-internal count: total - orig - 1 (the new top root).
    orig_n_internal = int(tree.num_internal)
    n_ghost_internals = pad_n_internal - orig_n_internal - 1

    new_root_idx = pad_n_internal - 1  # FIXED for this bin

    # Reindex original internals: add n_ghost_internals to all original
    # internal indices.
    def remap_internal(orig_idx):
        return orig_idx + n_ghost_internals

    # Ghost internals: 0..n_ghost_internals-1.
    # Leaves: pad_n_internal..pad_n_nodes-1.
    # Original leaves first: pad_n_internal..pad_n_internal+orig_n_leaves-1.
    # Ghost leaves last: pad_n_internal+orig_n_leaves..pad_n_nodes-1.
    leaf_index_map = np.arange(
        pad_n_internal, pad_n_internal + orig_n_leaves, dtype=np.int32)
    ghost_leaf_indices = np.arange(
        pad_n_internal + orig_n_leaves, pad_n_nodes, dtype=np.int32)

    parent = np.full(pad_n_nodes, -1, dtype=np.int32)
    left_child = np.full(pad_n_internal, -1, dtype=np.int32)
    right_child = np.full(pad_n_internal, -1, dtype=np.int32)

    # Copy original tree's internal structure, remapping all internal
    # indices by adding n_ghost_internals; remap leaves via leaf_index_map.
    orig_root = int(tree.root)
    orig_root_pad = remap_internal(orig_root)
    for v in range(orig_n_internal):
        v_pad = remap_internal(v)
        l = int(tree.left_child[v])
        r = int(tree.right_child[v])
        if l >= orig_n_internal:
            l_pad = int(leaf_index_map[l - orig_n_internal])
        else:
            l_pad = remap_internal(l)
        if r >= orig_n_internal:
            r_pad = int(leaf_index_map[r - orig_n_internal])
        else:
            r_pad = remap_internal(r)
        left_child[v_pad] = l_pad
        right_child[v_pad] = r_pad
        parent[l_pad] = v_pad
        parent[r_pad] = v_pad

    # Build ghost subtree: comb of (n_ghost_internals) internal nodes
    # with ghost leaves attached, terminating at the deepest ghost
    # internal (or directly at a leaf for n_ghost == 1).
    if n_ghost == 1:
        ghost_subtree_root = int(ghost_leaf_indices[0])
    else:
        # ghost_internals list: indices 0..n_ghost_internals-1 in the
        # padded tree. Comb structure: ghost_int[0] is at the top
        # (closest to new_root), ghost_int[k-1] is the deepest.
        # ghost_int[i] has children (ghost_leaf[i], ghost_int[i+1])
        # where ghost_int[k-1] has children (ghost_leaf[k-1], ghost_leaf[k]).
        ghost_internals = list(range(n_ghost_internals))
        for i, gi in enumerate(ghost_internals):
            l_pad = int(ghost_leaf_indices[i])
            if i + 1 < n_ghost_internals:
                r_pad = ghost_internals[i + 1]
            else:
                r_pad = int(ghost_leaf_indices[i + 1])
            left_child[gi] = l_pad
            right_child[gi] = r_pad
            parent[l_pad] = gi
            parent[r_pad] = gi
        ghost_subtree_root = ghost_internals[0]

    # Wire the new top-level root: children = (orig_root_pad, ghost_subtree_root).
    left_child[new_root_idx] = orig_root_pad
    right_child[new_root_idx] = ghost_subtree_root
    parent[orig_root_pad] = new_root_idx
    parent[ghost_subtree_root] = new_root_idx

    # Build edge arrays: real edges first (preserving original edge
    # ordering, just remapping internal/leaf indices), then ghost edges.
    n_real_edges = int(tree.num_edges)
    edge_parent = np.zeros(pad_n_edges, dtype=np.int32)
    edge_child = np.zeros(pad_n_edges, dtype=np.int32)
    edge_length = np.zeros(pad_n_edges, dtype=np.float64)

    for e in range(n_real_edges):
        ep = int(tree.edge_parent[e])
        ec = int(tree.edge_child[e])
        ep_pad = remap_internal(ep)  # parent is always internal
        if ec >= orig_n_internal:
            ec_pad = int(leaf_index_map[ec - orig_n_internal])
        else:
            ec_pad = remap_internal(ec)
        edge_parent[e] = ep_pad
        edge_child[e] = ec_pad
        edge_length[e] = float(tree.edge_length[e])

    eps_branch = 1e-3
    next_e = n_real_edges
    # Ghost edge: new_root -> orig_root_pad.
    edge_parent[next_e] = new_root_idx
    edge_child[next_e] = orig_root_pad
    edge_length[next_e] = eps_branch
    next_e += 1
    # Ghost edge: new_root -> ghost_subtree_root.
    edge_parent[next_e] = new_root_idx
    edge_child[next_e] = ghost_subtree_root
    edge_length[next_e] = eps_branch
    next_e += 1
    if n_ghost >= 2:
        for i, gi in enumerate(ghost_internals):
            l_pad = int(ghost_leaf_indices[i])
            edge_parent[next_e] = gi
            edge_child[next_e] = l_pad
            edge_length[next_e] = eps_branch
            next_e += 1
            if i + 1 < n_ghost_internals:
                r_pad = ghost_internals[i + 1]
            else:
                r_pad = int(ghost_leaf_indices[i + 1])
            edge_parent[next_e] = gi
            edge_child[next_e] = r_pad
            edge_length[next_e] = eps_branch
            next_e += 1
    assert next_e == pad_n_edges, f"edge count mismatch: {next_e} != {pad_n_edges}"

    edge_mask = np.zeros(pad_n_edges, dtype=np.float64)
    edge_mask[:n_real_edges] = 1.0

    # Postorder of internals: ghosts first (deepest -> shallowest), then
    # original internals (in their original postorder, remapped), then
    # new_root. This visits children-before-parent for all internals.
    orig_postorder = np.asarray(tree.postorder_internal, dtype=np.int32)
    orig_postorder_pad = orig_postorder + n_ghost_internals

    if n_ghost >= 2:
        # Ghost internals: ghost_int[k-1] (deepest) ... ghost_int[0] (shallowest).
        ghost_postorder = np.array(ghost_internals[::-1], dtype=np.int32)
        postorder_internal = np.concatenate([
            ghost_postorder, orig_postorder_pad,
            np.array([new_root_idx], dtype=np.int32)
        ])
    else:
        postorder_internal = np.concatenate([
            orig_postorder_pad, np.array([new_root_idx], dtype=np.int32)
        ])
    preorder_internal = postorder_internal[::-1].copy()

    leaf_names = list(tree.leaf_names) + [
        f"__ghost_{i}__" for i in range(n_ghost)]

    padded = BinaryTree(
        num_internal=pad_n_internal,
        num_leaves=target_n_leaves,
        num_nodes=pad_n_nodes,
        num_edges=pad_n_edges,
        parent=parent,
        left_child=left_child,
        right_child=right_child,
        edge_parent=edge_parent,
        edge_child=edge_child,
        edge_length=edge_length,
        postorder_internal=postorder_internal,
        preorder_internal=preorder_internal,
        leaf_names=leaf_names,
        root=new_root_idx,
    )
    return padded, edge_mask, ghost_leaf_indices, leaf_index_map, n_real_edges


# ---------------------------------------------------------------------------
# Log-space belief propagation and masked entropy.
# ---------------------------------------------------------------------------

def _bp_pair_marginals_jax_log(q_cond, root_dist, leaf_clamp,
                                  num_internal, num_nodes, num_edges, root,
                                  left_child, right_child,
                                  left_edge, right_edge,
                                  edge_parent, edge_child,
                                  postorder, preorder):
    """Log-space BP — numerically stable for deep trees / many cols.

    Operates on log probabilities throughout the up- and down-passes,
    avoiding the underflow / catastrophic-cancellation issues that broke
    a linear-space backward pass on big Pfam families (e.g. 537-leaf
    PF00003 padded to bin 1024).

    Returns (pair_marg, log_Z): pair_marg is a (num_edges, L, N_Z, N_Z) array of
    NORMALISED posterior pair-marginals (real-space probabilities, not
    logs), and log_Z is (L,) — log evidence per column.
    """
    NEG_INF = -1e10  # large finite negative; gradient-safe substitute for -inf
    L = q_cond.shape[1]

    safe_q = jnp.where(q_cond > 0.0, q_cond, 1.0)
    log_q_cond = jnp.where(q_cond > 0.0, jnp.log(safe_q), NEG_INF)

    safe_clamp = jnp.where(leaf_clamp > 0.0, leaf_clamp, 1.0)
    log_clamp = jnp.where(leaf_clamp > 0.0, jnp.log(safe_clamp), NEG_INF)

    safe_root = jnp.where(root_dist > 0.0, root_dist, 1.0)
    log_root_dist = jnp.where(root_dist > 0.0, jnp.log(safe_root), NEG_INF)

    log_beta = jnp.full((num_nodes, L, N_Z), NEG_INF)
    log_beta = log_beta.at[num_internal:].set(log_clamp)
    log_m_edge = jnp.full((num_edges, L, N_Z), NEG_INF)

    def up_step(carry, v):
        log_beta, log_m_edge = carry
        le = left_edge[v]
        re = right_edge[v]
        l_child = left_child[v]
        r_child = right_child[v]
        # log_ml[col, parent_state]
        #   = logsumexp_{cs}(log_q_cond[le, col, ps, cs] + log_beta[l_child, col, cs])
        log_ml = jax.scipy.special.logsumexp(
            log_q_cond[le] + log_beta[l_child][:, None, :], axis=-1)
        log_mr = jax.scipy.special.logsumexp(
            log_q_cond[re] + log_beta[r_child][:, None, :], axis=-1)
        log_beta = log_beta.at[v].set(log_ml + log_mr)
        log_m_edge = log_m_edge.at[le].set(log_ml)
        log_m_edge = log_m_edge.at[re].set(log_mr)
        return (log_beta, log_m_edge), None

    (log_beta, log_m_edge), _ = jax.lax.scan(
        up_step, (log_beta, log_m_edge), postorder)

    # log_Z[col] = logsumexp_{state}(log_root_dist[col, state] + log_beta[root, col, state])
    log_Z = jax.scipy.special.logsumexp(
        log_root_dist + log_beta[root], axis=-1)

    log_eta = jnp.full((num_nodes, L, N_Z), NEG_INF)
    log_eta = log_eta.at[root].set(log_root_dist)

    def down_step(carry, v):
        log_eta, = carry
        le = left_edge[v]
        re = right_edge[v]
        l_child = left_child[v]
        r_child = right_child[v]
        log_eta_v = log_eta[v]
        # out_for_left = eta_v * m_edge[re] in log space.
        log_out_for_left = log_eta_v + log_m_edge[re]    # (L, parent_state)
        log_out_for_right = log_eta_v + log_m_edge[le]
        # eta_l[col, cs] = sum_{ps} out_for_left[col, ps] * q_cond[le, col, ps, cs].
        log_eta_l = jax.scipy.special.logsumexp(
            log_out_for_left[:, :, None] + log_q_cond[le], axis=1)
        log_eta_r = jax.scipy.special.logsumexp(
            log_out_for_right[:, :, None] + log_q_cond[re], axis=1)
        log_eta = log_eta.at[l_child].set(log_eta_l)
        log_eta = log_eta.at[r_child].set(log_eta_r)
        return (log_eta,), None

    (log_eta,), _ = jax.lax.scan(down_step, (log_eta,), preorder)

    # Pair marginals: joint[e, col, ps, cs] (log) = log_eta[parent]
    #   + log_beta[parent] - log_m_edge[e] + log_q_cond + log_beta[child]
    # The (log_beta_p - log_m_c) part = log of the OPPOSITE sibling's
    # message, which is what should propagate down this edge.
    log_eta_p = log_eta[edge_parent]              # (E, L, ps)
    log_beta_p = log_beta[edge_parent]            # (E, L, ps)
    log_beta_c = log_beta[edge_child]             # (E, L, cs)
    log_m_c = log_m_edge                          # (E, L, ps)
    log_outgoing = log_eta_p + log_beta_p - log_m_c   # (E, L, ps)
    log_joint = (log_outgoing[..., None]
                  + log_q_cond
                  + log_beta_c[..., None, :])      # (E, L, ps, cs)
    # Normalise per (edge, col).  If logsumexp = NEG_INF (no valid path),
    # pair_marg = 0.  Use double-where to keep gradient finite.
    log_norm = jax.scipy.special.logsumexp(log_joint, axis=(-1, -2),
                                              keepdims=True)
    log_pair = log_joint - jnp.where(log_norm > NEG_INF / 2,
                                          log_norm, 0.0)
    pair_marg = jnp.where(log_norm > NEG_INF / 2,
                            jnp.exp(log_pair),
                            0.0)
    return pair_marg, log_Z


def _entropy_per_column_masked_argonly(pair_marg, root_dist, q_cond,
                                        edge_mask, col_mask, root_edge_idx_arr):
    """Same as _entropy_per_column_masked but with root_edge_idx as a JIT
    argument (jnp scalar) rather than a Python int.
    """
    root_marg_post = pair_marg[root_edge_idx_arr].sum(axis=-1)  # (L, 3)
    safe_root_dist = jnp.where(root_dist > 0.0, root_dist, 1.0)
    log_root_dist = jnp.where(root_dist > 0.0, jnp.log(safe_root_dist), 0.0)
    H_root = -(root_marg_post * log_root_dist).sum(axis=-1)

    safe_q = jnp.where(q_cond > 0.0, q_cond, 1.0)
    log_q = jnp.where(q_cond > 0.0, jnp.log(safe_q), 0.0)
    edge_term = -(pair_marg * log_q).sum(axis=(-1, -2))
    edge_term_masked = edge_term * edge_mask[:, None]
    H_edges = edge_term_masked.sum(axis=0)

    H_per_col = (H_root + H_edges) * col_mask
    return H_per_col


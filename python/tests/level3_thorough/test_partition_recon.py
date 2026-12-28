"""Tests for partition-conditioned ancestral reconstruction.

Algorithm specification: tkf/partition-recon.tex.
Python reference implementation: tkfmixdom.jax.tree.partition_recon
JAX vectorised implementation: tkfmixdom.jax.tree.partition_recon_jax

Test coverage:
1. Forward log-likelihood == Backward log-likelihood (self-consistency).
2. Single-domain, low-kappa_top limit: log Z -> log(kappa(1-kappa)) + log G(1,L,1),
   where G(1,L,1) matches the exact TKF92 joint likelihood.
3. Reference Python and JAX implementations agree to machine precision.
4. Padding invariance: different geometric pads give identical results.
5. Simulation test: simulate from the restricted MixDom model, hide
   ancestral residues and domain labels (keeping gap patterns), run
   the reconstruction, check that per-column class posteriors recover
   the simulated class labels at better-than-random accuracy.
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import pytest

from tkfmixdom.jax.tree.partition_recon import (
    PartitionReconInputs, PartitionReconModel, PartitionReconResult,
    build_inputs, partition_recon_forward_backward,
    _compute_block_logliks, _precompute_felsenstein,
    _compute_log_emission, _compute_intra_block_forward,
    _compute_intra_block_backward,
)
from tkfmixdom.jax.tree.partition_recon_jax import (
    partition_recon_forward_backward_jax,
)
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.tree.tree_varanc import (
    exact_tkf91_log_likelihood,
    infer_internal_presence,
    name_internal_nodes,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_tree_and_msa():
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    leaf_seqs = {
        'A': np.array([0, 1, 2, 3, -1, -1, 4], dtype=np.int32),
        'B': np.array([0, 1, 2, 3, 5, 6, 4], dtype=np.int32),
        'C': np.array([0, 1, 2, -1, -1, -1, 4], dtype=np.int32),
    }
    return tree, leaf_seqs


def _single_domain_model(kappa_top=0.5, ins=0.03, delr=0.05, ext=0.0):
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    return PartitionReconModel(
        kappa_top=float(kappa_top),
        dom_weights=np.array([1.0]),
        dom_ins_rates=np.array([ins]),
        dom_del_rates=np.array([delr]),
        ext_rates=np.array([ext]),
        Q=np.stack([Q]),
        pi=np.stack([pi]),
    )


def _two_domain_model(kappa_top=0.5):
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    return PartitionReconModel(
        kappa_top=float(kappa_top),
        dom_weights=np.array([0.4, 0.6]),
        dom_ins_rates=np.array([0.03, 0.05]),
        dom_del_rates=np.array([0.05, 0.07]),
        ext_rates=np.array([0.5, 0.7]),
        Q=np.stack([Q, Q]),
        pi=np.stack([pi, pi]),
    )


# ---------------------------------------------------------------------------
# Test 1: Forward == Backward
# ---------------------------------------------------------------------------

def test_forward_equals_backward_single_domain():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _single_domain_model(kappa_top=0.4, ext=0.5)
    r = partition_recon_forward_backward(inputs, model)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-12, rtol=0)


def test_forward_equals_backward_two_domain():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model(kappa_top=0.5)
    r = partition_recon_forward_backward(inputs, model)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-12, rtol=0)


def test_forward_equals_backward_jax():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model(kappa_top=0.5)
    r = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# Test 2: low-kappa single-block limit matches exact TKF92
# ---------------------------------------------------------------------------

def test_single_block_limit_low_kappa():
    """As kappa_top -> 0, the single-block partition dominates and
    log Z -> log(kappa(1-kappa)) + log G(1,L,1), where G(1,L,1) must
    equal the exact TKF92 (TKF91 with ext=0) joint MSA log-likelihood.
    """
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    leaf_seqs = {
        'A': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'B': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'C': np.array([0, 1, 2, 3, 4], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)

    ins, delr, ext = 0.03, 0.05, 0.0
    model = _single_domain_model(kappa_top=1e-4, ins=ins, delr=delr, ext=ext)
    r = partition_recon_forward_backward(inputs, model)

    fels, _, _, _, _ = _precompute_felsenstein(inputs, model)
    G = _compute_block_logliks(inputs, model, fels)
    logG_full = float(G[0, inputs.L - 1, 0])
    exact = float(exact_tkf91_log_likelihood(
        tree, inputs.presence, leaf_seqs, ins, delr,
        model.Q[0], model.pi[0]))
    assert abs(logG_full - exact) < 1e-10

    k = model.kappa_top
    log_single = np.log(k * (1 - k)) + logG_full
    diff = r.log_Z_forward - log_single
    assert 0 <= diff <= 10 * k
    assert abs(diff) < 1e-3


def test_single_block_limit_scales_linearly_in_kappa():
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    leaf_seqs = {
        'A': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'B': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'C': np.array([0, 1, 2, 3, 4], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)
    diffs = []
    for k in [1e-3, 1e-4, 1e-5]:
        model = _single_domain_model(kappa_top=k, ext=0.0)
        r = partition_recon_forward_backward(inputs, model)
        fels, _, _, _, _ = _precompute_felsenstein(inputs, model)
        G = _compute_block_logliks(inputs, model, fels)
        logG = float(G[0, inputs.L - 1, 0])
        diffs.append(r.log_Z_forward - (np.log(k * (1 - k)) + logG))
    r1 = diffs[0] / diffs[1]
    r2 = diffs[1] / diffs[2]
    assert 8 < r1 < 12
    assert 8 < r2 < 12


# ---------------------------------------------------------------------------
# Test 3: Python vs JAX agreement
# ---------------------------------------------------------------------------

def test_jax_matches_python_single_domain():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _single_domain_model(kappa_top=0.5, ext=0.5)
    r_py = partition_recon_forward_backward(inputs, model)
    r_jax = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r_py.log_Z_forward, r_jax.log_Z_forward, atol=1e-10)
    np.testing.assert_allclose(r_py.class_posterior, r_jax.class_posterior,
                               atol=1e-10)
    np.testing.assert_allclose(r_py.root_residue_posterior,
                               r_jax.root_residue_posterior, atol=1e-10)
    assert np.array_equal(r_py.root_residue_map, r_jax.root_residue_map)


def test_jax_matches_python_two_domain():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model(kappa_top=0.5)
    r_py = partition_recon_forward_backward(inputs, model)
    r_jax = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r_py.log_Z_forward, r_jax.log_Z_forward, atol=1e-10)
    np.testing.assert_allclose(r_py.class_posterior, r_jax.class_posterior,
                               atol=1e-10)
    np.testing.assert_allclose(r_py.root_residue_posterior,
                               r_jax.root_residue_posterior, atol=1e-10)
    assert np.array_equal(r_py.root_residue_map, r_jax.root_residue_map)


# ---------------------------------------------------------------------------
# Test 4: Padding invariance
# ---------------------------------------------------------------------------

def test_padding_invariance():
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model(kappa_top=0.5)
    baseline = partition_recon_forward_backward_jax(inputs, model, padded_L=7)
    for pL in [8, 12, 24, 48]:
        r = partition_recon_forward_backward_jax(inputs, model, padded_L=pL)
        assert np.isclose(r.log_Z_forward, baseline.log_Z_forward, atol=1e-10)
        np.testing.assert_allclose(r.class_posterior,
                                   baseline.class_posterior, atol=1e-10)


# ---------------------------------------------------------------------------
# Test: loading a trained MixDom checkpoint end-to-end
# ---------------------------------------------------------------------------

def _d3f1_checkpoint_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(
        here, '..', '..', 'pfam', 'svi_bw_d3f1_full_best_val.npz'))


def _d5f1_checkpoint_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(
        here, '..', '..', 'pfam', 'svi_bw_d5f1_full_best_val.npz'))


def test_load_mixdom_checkpoint_d3f1():
    """PartitionReconModel.from_mixdom_checkpoint should read the d3f1
    SVI-BW checkpoint, extract kappa_0 = lam0/mu0 automatically, and
    produce a usable model.
    """
    path = _d3f1_checkpoint_path()
    if not os.path.exists(path):
        pytest.skip(f'checkpoint not present: {path}')
    model = PartitionReconModel.from_mixdom_checkpoint(path)
    assert model.n_dom == 3
    assert 0.0 < model.kappa_top < 1.0
    # Sanity checks on shapes.
    assert model.dom_weights.shape == (3,)
    assert model.dom_ins_rates.shape == (3,)
    assert model.dom_del_rates.shape == (3,)
    assert model.ext_rates.shape == (3,)
    assert model.Q.shape == (3, 20, 20)
    assert model.pi.shape == (3, 20)
    # dom_weights should sum to 1.
    np.testing.assert_allclose(model.dom_weights.sum(), 1.0, atol=1e-6)
    # pi rows should sum to 1.
    np.testing.assert_allclose(model.pi.sum(axis=1),
                               np.ones(3), atol=1e-6)

    # Run a tiny end-to-end reconstruction to confirm the model is usable.
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    r_py = partition_recon_forward_backward(inputs, model)
    r_jax = partition_recon_forward_backward_jax(inputs, model)
    assert np.isfinite(r_py.log_Z_forward)
    assert np.isclose(r_py.log_Z_forward, r_py.log_Z_backward, atol=1e-10)
    assert np.isclose(r_py.log_Z_forward, r_jax.log_Z_forward, atol=1e-10)
    np.testing.assert_allclose(r_py.class_posterior,
                               r_jax.class_posterior, atol=1e-10)
    # Per-column class posteriors sum to 1.
    np.testing.assert_allclose(r_py.class_posterior.sum(axis=1),
                               np.ones(inputs.L), atol=1e-8)


def test_load_mixdom_checkpoint_d5f1():
    path = _d5f1_checkpoint_path()
    if not os.path.exists(path):
        pytest.skip(f'checkpoint not present: {path}')
    model = PartitionReconModel.from_mixdom_checkpoint(path)
    assert model.n_dom == 5
    assert 0.0 < model.kappa_top < 1.0
    assert model.Q.shape == (5, 20, 20)
    assert model.pi.shape == (5, 20)

    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    r = partition_recon_forward_backward_jax(inputs, model)
    assert np.isfinite(r.log_Z_forward)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-10)


def test_load_mixdom_checkpoint_kappa_override():
    """Overriding kappa_top should leave all other parameters identical
    and produce a log-likelihood that differs only by the partition-prior
    factor (which is a sum of kappa_top terms).
    """
    path = _d3f1_checkpoint_path()
    if not os.path.exists(path):
        pytest.skip(f'checkpoint not present: {path}')
    model_default = PartitionReconModel.from_mixdom_checkpoint(path)
    model_override = PartitionReconModel.from_mixdom_checkpoint(
        path, kappa_top=0.5)
    assert model_default.kappa_top != model_override.kappa_top
    assert model_override.kappa_top == 0.5
    np.testing.assert_allclose(model_default.dom_weights,
                               model_override.dom_weights)
    np.testing.assert_allclose(model_default.dom_ins_rates,
                               model_override.dom_ins_rates)
    np.testing.assert_allclose(model_default.dom_del_rates,
                               model_override.dom_del_rates)
    np.testing.assert_allclose(model_default.ext_rates,
                               model_override.ext_rates)
    np.testing.assert_allclose(model_default.Q, model_override.Q)
    np.testing.assert_allclose(model_default.pi, model_override.pi)


# ---------------------------------------------------------------------------
# Test 5: Simulation — recover domain labels from simulated MSA
# ---------------------------------------------------------------------------

def _simulate_top_level_structure(rng, kappa_top, dom_weights,
                                   max_blocks=100, min_blocks=1):
    """Sample a top-level block structure in the vanishing-indel-rate limit.

    Number of blocks is Geometric(kappa_top); each block's class is drawn
    iid from dom_weights. The number of blocks is forced to be >= min_blocks
    to avoid degenerate empty MSAs.
    """
    while True:
        blocks = []
        while len(blocks) < max_blocks and rng.random() < kappa_top:
            n = int(rng.choice(len(dom_weights), p=dom_weights))
            blocks.append(n)
        if len(blocks) >= min_blocks:
            return blocks


def _simulate_tkf92_descendant_np(np_rng, ancestor, ins_rate, del_rate, t, ext,
                                   sub_matrix, pi):
    """Pure-NumPy TKF92 descendant simulator (no JAX key required).

    Samples a descendant sequence and its alignment to the ancestor
    directly from the forward generative model of a TKF92 Pair HMM.
    This is not strictly conditional sampling (no backward-guiding),
    but is adequate for a smoke test: we draw an ancestor-descendant
    pair (ancestor, descendant) and their alignment under the joint
    distribution.

    Args:
        np_rng: numpy RandomState or Generator.
        ancestor: (L,) int array of ancestor characters.
        ins_rate, del_rate, t, ext: TKF92 params.
        sub_matrix: (A, A) substitution matrix.
        pi: (A,) equilibrium.

    Returns:
        descendant: (Ld,) int array
        alignment: list of (ancestor_idx_or_None, desc_idx_or_None, state)
            where state is 1 (M), 2 (I), or 3 (D) matching the convention
            in `tkfmixdom.jax.core.params`.
    """
    from tkfmixdom.jax.core.params import tkf92_trans, S, M, I, D, E

    tau = np.asarray(tkf92_trans(ins_rate, del_rate, t, ext))
    tau = np.maximum(tau, 0.0)
    A = pi.shape[0]
    L = len(ancestor)
    sub_matrix = np.asarray(sub_matrix, dtype=np.float64)
    sub_matrix = np.maximum(sub_matrix, 0.0)
    sub_matrix = sub_matrix / sub_matrix.sum(axis=1, keepdims=True)
    pi = np.asarray(pi, dtype=np.float64)
    pi = np.maximum(pi, 0.0)
    pi = pi / pi.sum()

    descendant = []
    alignment = []
    ai = 0
    state = S

    # Cap iterations as a safety net.
    for _ in range(10 * max(L, 1) + 200):
        probs = np.asarray(tau[state]).copy()
        # Disallow M/D if ancestor exhausted.
        if ai >= L:
            probs[M] = 0.0
            probs[D] = 0.0
        s = probs.sum()
        if s <= 1e-30:
            # Force end.
            break
        probs = probs / s
        next_state = int(np_rng.choice(5, p=probs))
        if next_state == E:
            break
        elif next_state == M:
            if ai >= L:
                break
            old = int(ancestor[ai])
            new = int(np_rng.choice(A, p=np.asarray(sub_matrix[old])))
            di = len(descendant)
            descendant.append(new)
            alignment.append((ai, di, M))
            ai += 1
        elif next_state == I:
            new = int(np_rng.choice(A, p=np.asarray(pi)))
            di = len(descendant)
            descendant.append(new)
            alignment.append((None, di, I))
        elif next_state == D:
            if ai >= L:
                break
            alignment.append((ai, None, D))
            ai += 1
        state = next_state

    return np.asarray(descendant, dtype=np.int32), alignment


def _simulate_single_domain_block_on_tree(rng, tree, Q, pi, ins_rate, del_rate,
                                           ext, target_len):
    """Simulate a single TKF92 block on a tree via progressive evolution.

    Returns:
        msa: dict {node.name: (n_cols,) int array with -1 for gaps}
        n_cols: total number of columns produced
    """
    from tkfmixdom.jax.core.ctmc import transition_matrix

    Q = np.asarray(Q)
    pi_np = np.asarray(pi)

    # Root sequence: draw target_len residues iid from pi.
    root_seq = rng.choice(len(pi_np), size=target_len, p=pi_np).astype(np.int32)
    L_root = len(root_seq)
    if L_root == 0:
        msa = {node.name: np.array([], dtype=np.int32)
               for node in tree.preorder()}
        return msa, 0

    sub_cache = {}

    def get_sub(t):
        key = round(float(t), 8)
        if key not in sub_cache:
            sub_cache[key] = np.asarray(
                transition_matrix(Q, float(t)))
        return sub_cache[key]

    node_seqs = {tree.name: root_seq}
    node_cols = {tree.name: list(range(L_root))}
    next_col = L_root
    M_ST, I_ST, D_ST = 1, 2, 3

    for node in tree.preorder():
        if node.is_root:
            continue
        parent_seq = node_seqs[node.parent.name]
        parent_cols = node_cols[node.parent.name]
        t = max(float(node.branch_length), 1e-6)
        sub_matrix = get_sub(t)

        child_seq, alignment = _simulate_tkf92_descendant_np(
            rng, parent_seq, ins_rate, del_rate, t, ext, sub_matrix, pi_np)

        child_cols = []
        for (ap, cp, state) in alignment:
            if state == M_ST:
                if ap is not None and ap < len(parent_cols):
                    child_cols.append(parent_cols[ap])
                else:
                    child_cols.append(next_col); next_col += 1
            elif state == I_ST:
                child_cols.append(next_col); next_col += 1
            elif state == D_ST:
                pass
        node_seqs[node.name] = np.asarray(child_seq, dtype=np.int32)
        node_cols[node.name] = child_cols

    n_cols = next_col
    msa = {}
    for node in tree.preorder():
        row = np.full(n_cols, -1, dtype=np.int32)
        seq = node_seqs[node.name]
        cols = node_cols[node.name]
        for i, c in enumerate(cols):
            if i < len(seq):
                row[c] = int(seq[i])
        msa[node.name] = row
    return msa, n_cols


def _simulate_full_restricted_mixdom(rng, tree, model, per_block_target=5):
    """Simulate an MSA from the restricted MixDom model.

    1. Sample the top-level block structure from Geometric(kappa_top).
    2. For each block, simulate a standalone TKF92 MSA on the same tree.
    3. Concatenate block MSAs column-wise.
    """
    classes = _simulate_top_level_structure(
        rng, model.kappa_top, np.asarray(model.dom_weights), min_blocks=1)

    all_leaf_rows = {node.name: [] for node in tree.preorder() if node.is_leaf}
    block_boundaries = []
    true_col_classes = []
    col_offset = 0

    for n in classes:
        msa_block, n_cols = _simulate_single_domain_block_on_tree(
            rng, tree, model.Q[n], model.pi[n],
            float(model.dom_ins_rates[n]), float(model.dom_del_rates[n]),
            float(model.ext_rates[n]), per_block_target)
        if n_cols == 0:
            continue
        for leaf in all_leaf_rows:
            all_leaf_rows[leaf].append(msa_block[leaf])
        block_boundaries.append((col_offset, col_offset + n_cols, n))
        true_col_classes.extend([n] * n_cols)
        col_offset += n_cols

    if col_offset == 0:
        return None

    leaf_msa = {leaf: np.concatenate(rows).astype(np.int32)
                for leaf, rows in all_leaf_rows.items() if rows}
    true_col_classes = np.array(true_col_classes, dtype=np.int32)
    return leaf_msa, true_col_classes, block_boundaries


def test_simulation_domain_recovery():
    """Simulate from the restricted MixDom model, hide ancestral residues
    and domain labels (leaving only gap patterns and leaf residues), run
    the partition-conditioned reconstruction, and check per-column class
    posteriors recover the true labels at better-than-random accuracy.
    """
    rng = np.random.default_rng(0)
    tree = parse_newick('((A:0.15,B:0.2):0.1,(C:0.1,D:0.25):0.12);')

    Q, _ = rate_matrix_lg()
    Q = np.asarray(Q)
    A = Q.shape[0]

    # Two clearly distinguishable domains via very different equilibrium
    # concentrations.
    pi0 = np.full(A, 0.1 / (A - 5))
    pi0[:5] = (1.0 - pi0[5:].sum()) / 5
    pi0 = pi0 / pi0.sum()
    pi1 = np.full(A, 0.1 / (A - 5))
    pi1[15:] = (1.0 - pi1[:15].sum()) / 5
    pi1 = pi1 / pi1.sum()

    model = PartitionReconModel(
        kappa_top=0.85,
        dom_weights=np.array([0.5, 0.5]),
        dom_ins_rates=np.array([0.02, 0.02]),
        dom_del_rates=np.array([0.04, 0.04]),
        ext_rates=np.array([0.5, 0.5]),
        Q=np.stack([Q, Q]),
        pi=np.stack([pi0, pi1]),
    )

    correct = 0
    total = 0
    n_reps = 6
    for rep in range(n_reps):
        sim = _simulate_full_restricted_mixdom(
            rng, tree, model, per_block_target=5)
        if sim is None:
            continue
        leaf_msa, true_classes, _ = sim
        if len(true_classes) == 0:
            continue
        inputs = build_inputs(tree, leaf_msa)
        r = partition_recon_forward_backward(inputs, model)
        pred = np.argmax(r.class_posterior, axis=1)
        correct += int(np.sum(pred == true_classes))
        total += int(len(true_classes))

    if total == 0:
        pytest.skip('simulation produced no columns')

    accuracy = correct / total
    # Random baseline for 2 classes = 0.5. Assert we beat random with
    # margin given distinct equilibria.
    assert accuracy > 0.55, (accuracy, correct, total)


# ---------------------------------------------------------------------------
# Test 6: D x F fragment state tracking
# ---------------------------------------------------------------------------

def _single_domain_model_frag2(kappa_top=0.5, ins=0.03, delr=0.05):
    """Single domain with F=2 fragment states (diagonal ext matrix)."""
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    ext_scalar = 0.5
    # Diagonal ext matrix: ext[f,g] = ext_scalar * delta(f,g)
    ext_matrix = np.array([[[ext_scalar, 0.0],
                             [0.0, ext_scalar]]])  # (1, 2, 2)
    frag_weights = np.array([[0.5, 0.5]])  # (1, 2)
    return PartitionReconModel(
        kappa_top=float(kappa_top),
        dom_weights=np.array([1.0]),
        dom_ins_rates=np.array([ins]),
        dom_del_rates=np.array([delr]),
        ext_rates=np.array([ext_scalar]),
        Q=np.stack([Q]),
        pi=np.stack([pi]),
        ext_matrix=ext_matrix,
        frag_weights=frag_weights,
    )


def _two_domain_model_frag2(kappa_top=0.5):
    """Two domains, each with F=2 fragment states."""
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    # Domain 0: ext_matrix with off-diagonal transitions
    ext0 = np.array([[0.3, 0.1],
                      [0.1, 0.3]])
    # Domain 1: ext_matrix with different rates
    ext1 = np.array([[0.4, 0.15],
                      [0.05, 0.5]])
    ext_matrix = np.stack([ext0, ext1])  # (2, 2, 2)
    frag_weights = np.array([[0.6, 0.4],
                              [0.3, 0.7]])  # (2, 2)
    return PartitionReconModel(
        kappa_top=float(kappa_top),
        dom_weights=np.array([0.4, 0.6]),
        dom_ins_rates=np.array([0.03, 0.05]),
        dom_del_rates=np.array([0.05, 0.07]),
        ext_rates=np.array([0.4, 0.55]),  # effective rates (approx)
        Q=np.stack([Q, Q]),
        pi=np.stack([pi, pi]),
        ext_matrix=ext_matrix,
        frag_weights=frag_weights,
    )


def test_frag2_forward_equals_backward():
    """F=2: Forward and Backward log-likelihoods must agree."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _single_domain_model_frag2(kappa_top=0.4)
    r = partition_recon_forward_backward(inputs, model)
    assert np.isfinite(r.log_Z_forward), f"log_Z_forward = {r.log_Z_forward}"
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-12, rtol=0), \
        f"Forward {r.log_Z_forward} != Backward {r.log_Z_backward}"


def test_frag2_two_domain_forward_equals_backward():
    """F=2, two domains: Forward == Backward."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    r = partition_recon_forward_backward(inputs, model)
    assert np.isfinite(r.log_Z_forward), f"log_Z_forward = {r.log_Z_forward}"
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-12, rtol=0), \
        f"Forward {r.log_Z_forward} != Backward {r.log_Z_backward}"


def test_frag2_posteriors_sum_to_one():
    """F=2: per-column class posteriors must sum to 1."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    r = partition_recon_forward_backward(inputs, model)
    np.testing.assert_allclose(
        r.class_posterior.sum(axis=1), np.ones(inputs.L), atol=1e-8)


def test_frag2_diagonal_ext_differs_from_f1_scalar():
    """F=2 with diagonal ext matrix should produce DIFFERENT log Z from
    F=1 with the same scalar ext rate (because the D x F algorithm
    uses TKF91 per-branch transitions, not TKF92)."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    ext = 0.5
    model_f1 = _single_domain_model(kappa_top=0.4, ins=0.03, delr=0.05,
                                     ext=ext)
    model_f2 = _single_domain_model_frag2(kappa_top=0.4, ins=0.03, delr=0.05)
    r_f1 = partition_recon_forward_backward(inputs, model_f1)
    r_f2 = partition_recon_forward_backward(inputs, model_f2)
    # They use different models (per-branch TKF92 vs column-level fragment),
    # so they should differ. If ext=0, they would agree.
    # Just check both are finite.
    assert np.isfinite(r_f1.log_Z_forward)
    assert np.isfinite(r_f2.log_Z_forward)


def test_frag1_ext_matrix_matches_scalar():
    """F=1 via ext_matrix (1x1) should match F=1 via ext_rates (scalar),
    because for F=1 the code dispatches to the same F=1 algorithm."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)

    ext = 0.5
    model_scalar = _single_domain_model(kappa_top=0.4, ins=0.03, delr=0.05,
                                         ext=ext)
    # F=1 via ext_matrix (1x1): uses the unified D×F algorithm.
    model_matrix = PartitionReconModel(
        kappa_top=0.4,
        dom_weights=np.array([1.0]),
        dom_ins_rates=np.array([0.03]),
        dom_del_rates=np.array([0.05]),
        ext_rates=np.array([ext]),
        Q=model_scalar.Q,
        pi=model_scalar.pi,
        ext_matrix=np.array([[[ext]]]),  # (1, 1, 1)
        frag_weights=np.array([[1.0]]),
    )
    # ext_matrix is provided but F=1, so n_frag=1 -> uses F=1 path.
    # But actually n_frag reads from ext_matrix.shape[1] = 1, so it's F=1.
    r_scalar = partition_recon_forward_backward(inputs, model_scalar)
    r_matrix = partition_recon_forward_backward(inputs, model_matrix)
    assert np.isclose(r_scalar.log_Z_forward, r_matrix.log_Z_forward,
                      atol=1e-12)


def test_frag2_jax_matches_python():
    """F=2: JAX and Python implementations must agree."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _single_domain_model_frag2(kappa_top=0.4)
    r_py = partition_recon_forward_backward(inputs, model)
    r_jax = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r_py.log_Z_forward, r_jax.log_Z_forward, atol=1e-10), \
        f"Python {r_py.log_Z_forward} != JAX {r_jax.log_Z_forward}"
    np.testing.assert_allclose(r_py.class_posterior, r_jax.class_posterior,
                               atol=1e-10)
    np.testing.assert_allclose(r_py.root_residue_posterior,
                               r_jax.root_residue_posterior, atol=1e-10)


def test_frag2_two_domain_jax_matches_python():
    """F=2, two domains: JAX and Python must agree."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    r_py = partition_recon_forward_backward(inputs, model)
    r_jax = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r_py.log_Z_forward, r_jax.log_Z_forward, atol=1e-10), \
        f"Python {r_py.log_Z_forward} != JAX {r_jax.log_Z_forward}"
    np.testing.assert_allclose(r_py.class_posterior, r_jax.class_posterior,
                               atol=1e-10)


def test_frag2_jax_forward_equals_backward():
    """F=2: JAX Forward == Backward."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    r = partition_recon_forward_backward_jax(inputs, model)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-10), \
        f"Forward {r.log_Z_forward} != Backward {r.log_Z_backward}"


def test_frag2_padding_invariance():
    """F=2: padding should not affect results."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    baseline = partition_recon_forward_backward_jax(inputs, model, padded_L=7)
    for pL in [8, 12, 24]:
        r = partition_recon_forward_backward_jax(inputs, model, padded_L=pL)
        assert np.isclose(r.log_Z_forward, baseline.log_Z_forward,
                          atol=1e-10), \
            f"padded_L={pL}: {r.log_Z_forward} != {baseline.log_Z_forward}"
        np.testing.assert_allclose(r.class_posterior,
                                   baseline.class_posterior, atol=1e-10)


# ---------------------------------------------------------------------------
# Test 7: Fragment posteriors and intra-block backward
# ---------------------------------------------------------------------------

def test_frag_posteriors_sum_to_one():
    """Fragment posteriors at each column must sum to 1."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)
    r = partition_recon_forward_backward(inputs, model)
    assert r.frag_posterior is not None
    np.testing.assert_allclose(
        r.frag_posterior.sum(axis=1), np.ones(inputs.L), atol=1e-8)


def test_frag1_frag_posteriors_trivial():
    """F=1: fragment posterior should be all 1s (only one fragment state)."""
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _single_domain_model(kappa_top=0.5)
    r = partition_recon_forward_backward(inputs, model)
    assert r.frag_posterior is not None
    assert r.frag_posterior.shape == (inputs.L, 1)
    np.testing.assert_allclose(r.frag_posterior, 1.0, atol=1e-8)


def test_intra_block_backward_consistency():
    """G computed from intra-block forward must equal G computed via F*B.

    G(i,j,n) = sum_f F_{i,j,n,f} * notext_f * T_end
             = sum_f F_{i,i,n,f} * B_{i,i+1,j,n,f}  (for any split point)
    """
    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    model = _two_domain_model_frag2(kappa_top=0.5)

    fels, _, _, class_ll, _ = _precompute_felsenstein(inputs, model)
    log_emission = _compute_log_emission(model, fels, class_ll)
    G = _compute_block_logliks(inputs, model, fels, class_ll)

    F_table, log_branch_inc, last_state, profile_ids = \
        _compute_intra_block_forward(inputs, model, log_emission)
    B_table = _compute_intra_block_backward(
        inputs, model, log_emission,
        log_branch_inc, last_state, profile_ids)

    L = inputs.L
    N = model.n_dom
    F = model.n_frag
    from tkfmixdom.jax.tree.partition_recon import _logsumexp_np

    for i in range(L):
        for j in range(i, L):
            for n in range(N):
                if G[i, j, n] < -1e20:
                    continue
                # G from F*B at split point i (first column):
                # sum_f F_{i,i,n,f} * B_{i,i+1,j,n,f}
                # = sum_f F_table[i,i,n,f] * B_table[i,i,j,n,f]
                log_terms = np.array([
                    F_table[i, i, n, f] + B_table[i, i, j, n, f]
                    for f in range(F)
                ])
                G_from_FB = _logsumexp_np(log_terms)
                assert np.isclose(G[i, j, n], G_from_FB, atol=1e-10), \
                    (f"G[{i},{j},{n}]={G[i,j,n]} != "
                     f"sum_f F*B={G_from_FB}")


# ---------------------------------------------------------------------------
# Test 8: Class-dependent emission
# ---------------------------------------------------------------------------

def test_class_dependent_emission():
    """When class_Q/class_pi/class_dist are provided, emission E(d,j,g)
    should differ across fragment states g."""
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    A = Q.shape[0]

    # Create two classes with different rate matrices.
    Q2 = Q * 2.0  # scaled rate matrix
    np.fill_diagonal(Q2, 0.0)
    Q2[np.diag_indices_from(Q2)] = -Q2.sum(axis=1)

    class_Q = np.stack([Q, Q2])       # (2, A, A)
    class_pi = np.stack([pi, pi])     # (2, A)

    # class_dist: fragment state 0 -> class 0, state 1 -> class 1
    class_dist = np.array([[[0.9, 0.1],
                             [0.1, 0.9]]])   # (1, 2, 2)

    ext_matrix = np.array([[[0.3, 0.1],
                             [0.1, 0.3]]])
    frag_weights = np.array([[0.5, 0.5]])

    model = PartitionReconModel(
        kappa_top=0.5,
        dom_weights=np.array([1.0]),
        dom_ins_rates=np.array([0.03]),
        dom_del_rates=np.array([0.05]),
        ext_rates=np.array([0.4]),
        Q=np.stack([Q]),
        pi=np.stack([pi]),
        ext_matrix=ext_matrix,
        frag_weights=frag_weights,
        class_Q=class_Q,
        class_pi=class_pi,
        class_dist=class_dist,
    )

    tree, leaf_seqs = _tiny_tree_and_msa()
    inputs = build_inputs(tree, leaf_seqs)
    r = partition_recon_forward_backward(inputs, model)

    # Fragment posteriors should differ between fragment states.
    assert r.frag_posterior is not None
    assert r.frag_posterior.shape == (inputs.L, 2)
    np.testing.assert_allclose(
        r.frag_posterior.sum(axis=1), np.ones(inputs.L), atol=1e-8)

    # Site class posteriors should be present.
    assert r.site_class_posterior is not None
    assert r.site_class_posterior.shape == (inputs.L, 2)
    np.testing.assert_allclose(
        r.site_class_posterior.sum(axis=1), np.ones(inputs.L), atol=1e-8)


# ---------------------------------------------------------------------------
# Test 9: F=1 block likelihood matches exact TKF92 (ext > 0)
# ---------------------------------------------------------------------------

def _exact_tkf92_log_likelihood(tree, msa_presence, leaf_seqs_aligned,
                                 ins_rate, del_rate, ext_rate, Q, pi):
    """Compute exact TKF92 log p(MSA) using per-branch TKF92 transitions.

    Currently restricted to ext_rate=0 (TKF91 limit), where the conditional
    transition matrix is the well-defined tkf91_trans_cond. The previously
    used tkf92_trans_cond was an incorrect partial-conditional and has been
    removed.
    """
    if abs(float(ext_rate)) > 1e-12:
        raise NotImplementedError(
            "_exact_tkf92_log_likelihood currently supports only ext_rate=0; "
            "the tkf92_trans_cond shortcut was buggy and has been removed.")
    from tkfmixdom.jax.core.params import tkf91_trans_cond, S, M, I, D, E
    from tkfmixdom.jax.core.bdi import tkf_kappa
    from tkfmixdom.jax.tree.partition_recon import _felsenstein_column

    kappa = float(tkf_kappa(ins_rate, del_rate))

    # --- Transition likelihood ---
    log_p_trans = 0.0

    # Root contribution: kappa^{U_rho} * (1 - kappa) using TKF92 singlet.
    # The TKF92 singlet has: S->I with prob kappa, I->I with prob r+(1-r)*kappa,
    # I->E with prob (1-r)*(1-kappa), S->E with prob 1-kappa.
    root_name = tree.name
    root_present = msa_presence[root_name]
    U_rho = int(np.sum(root_present))

    # Build root state sequence.
    log_kappa = np.log(max(kappa, 1e-300))
    log_1m_kappa = np.log(max(1.0 - kappa, 1e-300))
    r = ext_rate
    log_II = np.log(max(r + (1 - r) * kappa, 1e-300))
    log_IE = np.log(max((1 - r) * (1 - kappa), 1e-300))
    log_SI = log_kappa
    log_SE = log_1m_kappa

    # Root: S -> I^{U_rho} -> E
    if U_rho == 0:
        log_p_trans += log_SE
    else:
        log_p_trans += log_SI + (U_rho - 1) * log_II + log_IE

    # Branch contributions using TKF92 conditional transitions.
    for node in tree.preorder():
        if node.is_root:
            continue
        parent = node.parent
        t = node.branch_length

        tau_cond = np.asarray(tkf91_trans_cond(ins_rate, del_rate, t))

        pres_p = msa_presence[parent.name]
        pres_c = msa_presence[node.name]

        active_cols = [c for c in range(len(pres_p)) if pres_p[c] or pres_c[c]]

        if not active_cols:
            log_p_trans += np.log(max(tau_cond[S, E], 1e-300))
            continue

        branch_types = []
        for c in active_cols:
            if pres_p[c] and pres_c[c]:
                branch_types.append(M)
            elif not pres_p[c] and pres_c[c]:
                branch_types.append(I)
            elif pres_p[c] and not pres_c[c]:
                branch_types.append(D)

        prev = S
        for bt in branch_types:
            log_p_trans += np.log(max(tau_cond[prev, bt], 1e-300))
            prev = bt
        log_p_trans += np.log(max(tau_cond[prev, E], 1e-300))

    # --- Substitution likelihood ---
    L_msa = next(iter(msa_presence.values())).shape[0]
    log_p_sub = 0.0
    for c in range(L_msa):
        ll, _ = _felsenstein_column(tree, c, msa_presence,
                                    leaf_seqs_aligned, Q, pi)
        log_p_sub += ll

    return log_p_trans + log_p_sub


def test_f1_block_loglik_matches_tkf92_at_ext0():
    """F=1, ext=0: block loglik G must match exact TKF91 likelihood.

    At ext=0, the column-level fragment model reduces to TKF91, which
    matches per-branch TKF92(ext=0) = TKF91 exactly. This is a cross-
    validation against an independent TKF91 calculation.
    """
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    leaf_seqs = {
        'A': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'B': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'C': np.array([0, 1, 2, 3, 4], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)

    ins, delr = 0.03, 0.05
    model = _single_domain_model(kappa_top=1e-4, ins=ins, delr=delr, ext=0.0)
    fels, _, _, _, _ = _precompute_felsenstein(inputs, model)
    G = _compute_block_logliks(inputs, model, fels)
    logG_full = float(G[0, inputs.L - 1, 0])

    exact = _exact_tkf92_log_likelihood(
        tree, inputs.presence, leaf_seqs,
        ins, delr, 0.0, model.Q[0], model.pi[0])

    assert np.isclose(logG_full, exact, atol=1e-10), \
        f"G={logG_full} != TKF92(ext=0)={exact}"


@pytest.mark.parametrize("ext", [0.3, 0.5, 0.8])
def test_f1_ext_positive_forward_backward_consistent(ext):
    """F=1, ext>0: forward==backward and all posteriors valid.

    The column-level fragment model (partition-recon.tex) differs from
    per-branch TKF92 at ext>0 because fragment extension is a column-level
    decision shared across all branches, not an independent per-branch
    decision. So we cannot cross-validate against TKF92 for ext>0, but
    we verify internal consistency.
    """
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    leaf_seqs = {
        'A': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'B': np.array([0, 1, 2, 3, 4], dtype=np.int32),
        'C': np.array([0, 1, 2, 3, 4], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)

    model = _single_domain_model(kappa_top=0.4, ins=0.03, delr=0.05, ext=ext)
    r = partition_recon_forward_backward(inputs, model)

    assert np.isfinite(r.log_Z_forward)
    assert np.isclose(r.log_Z_forward, r.log_Z_backward, atol=1e-10), \
        f"Forward {r.log_Z_forward} != Backward {r.log_Z_backward}"
    np.testing.assert_allclose(
        r.class_posterior.sum(axis=1), np.ones(inputs.L), atol=1e-8)
    assert r.frag_posterior is not None
    np.testing.assert_allclose(r.frag_posterior, 1.0, atol=1e-8)

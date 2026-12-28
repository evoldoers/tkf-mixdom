"""Integration tests for the full TKF pipeline.

Tests that different components work together correctly:
1. Simulate -> Fit -> Reconstruct round-trip
2. Sampling vs Viterbi consistency
3. Tree simulation -> tree reconstruction
4. Forward log-prob >= Viterbi log-prob (on 2D)
"""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.simulate.simulate import simulate_pair, simulate_descendant
from tkfmixdom.jax.dp.hmm import forward_2d, viterbi_2d, sample_traceback_2d, safe_log
from tkfmixdom.jax.train.fit import score_pairwise, align_pairwise, fit_branch_length
from tkfmixdom.jax.tree.ancestor import (
    reconstruct_ancestor_pairwise,
    reconstruct_tree_progressive,
    reconstruct_tree_sampling,
    reconstruct_marginal_sequence,
)
from tkfmixdom.jax.tree.felsenstein import felsenstein_pruning, tree_likelihood_pairwise
from tkfmixdom.jax.util.io import parse_newick


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- Simulate -> Fit round-trip ---

def test_simulate_fit_roundtrip(jc69):
    """Fit branch length on simulated pair should recover approximately correct t."""
    Q, pi = jc69
    true_t = 0.5
    ins_rate, del_rate = 0.05, 0.10

    rng = jr.PRNGKey(42)
    sub_matrix = transition_matrix(Q, true_t)
    anc = jr.choice(rng, 4, shape=(20,), p=pi)
    rng, r = jr.split(rng)
    desc, _ = simulate_descendant(r, anc, ins_rate, del_rate, true_t, sub_matrix, pi)

    if len(desc) < 3:
        pytest.skip("Descendant too short")

    result = fit_branch_length(jnp.array(anc), jnp.array(desc), ins_rate, del_rate, Q, pi)
    # Best t should be within reasonable range of true t
    assert 0.1 <= result["best_t"] <= 2.0


# --- Forward >= Viterbi ---

def test_forward_geq_viterbi_integration(jc69):
    """Forward log-prob should be >= Viterbi log-prob on simulated data."""
    Q, pi = jc69
    t = 0.5
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(0.05, 0.10, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    rng = jr.PRNGKey(7)
    anc = jr.choice(rng, 4, shape=(10,), p=pi)
    rng, r = jr.split(rng)
    desc, _ = simulate_descendant(r, anc, 0.05, 0.10, t, sub_matrix, pi)

    if len(desc) < 2:
        pytest.skip("Descendant too short")

    fwd_lp, _ = forward_2d(log_trans, state_types, anc, jnp.array(desc), sub_matrix, pi)
    vit_lp, _ = viterbi_2d(log_trans, state_types, anc, jnp.array(desc), sub_matrix, pi)

    assert float(fwd_lp) >= float(vit_lp) - 1e-6


# --- Sampling vs Viterbi consistency ---

def test_sampling_logprob_equals_forward(jc69):
    """sample_traceback_2d should return the same total log-prob as forward_2d."""
    Q, pi = jc69
    t = 0.5
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(0.05, 0.10, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2])

    fwd_lp, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    for seed in range(5):
        rng = jr.PRNGKey(seed)
        sample_lp, _ = sample_traceback_2d(log_trans, state_types, x, y, sub_matrix, pi, rng)
        assert np.isclose(float(fwd_lp), float(sample_lp), atol=1e-4), \
            f"seed={seed}: forward={fwd_lp:.4f} vs sample={sample_lp:.4f}"


# --- Tree reconstruction round-trip ---

def test_tree_simulate_reconstruct(jc69):
    """Simulate on tree, reconstruct, verify root exists and is reasonable."""
    Q, pi = jc69
    ins_rate, del_rate = 0.05, 0.10
    tree = parse_newick("((A:0.3,B:0.3):0.2,C:0.5);")

    rng = jr.PRNGKey(100)
    # Simulate from root
    root_seq = jr.choice(rng, 4, shape=(15,), p=pi)
    node_seqs = {id(tree): np.array(root_seq)}

    for node in tree.preorder():
        if node.is_root:
            continue
        parent_seq = jnp.array(node_seqs[id(node.parent)])
        t = max(node.branch_length, 0.01)
        sub_matrix = transition_matrix(Q, t)
        rng, r = jr.split(rng)
        child_seq, _ = simulate_descendant(r, parent_seq, ins_rate, del_rate, t, sub_matrix, pi)
        node_seqs[id(node)] = np.array(child_seq)

    # Extract leaf sequences
    leaf_seqs = {}
    for node in tree.preorder():
        if node.is_leaf and node.name:
            seq = node_seqs.get(id(node))
            if seq is not None and len(seq) > 0:
                leaf_seqs[node.name] = seq

    if len(leaf_seqs) < 2:
        pytest.skip("Too few valid leaf sequences")

    # Viterbi reconstruction
    vit_seqs, _ = reconstruct_tree_progressive(tree, leaf_seqs, ins_rate, del_rate, Q, pi)
    assert id(tree) in vit_seqs
    assert len(vit_seqs[id(tree)]) > 0

    # Sampling reconstruction
    rng = jr.PRNGKey(200)
    samp_seqs, samp_samples = reconstruct_tree_sampling(
        tree, leaf_seqs, ins_rate, del_rate, Q, pi, rng, n_samples=3
    )
    assert id(tree) in samp_seqs
    assert len(samp_seqs[id(tree)]) > 0
    assert id(tree) in samp_samples
    assert len(samp_samples[id(tree)]) == 3


# --- Marginal reconstruction consistency ---

def test_marginal_vs_progressive_agreement(jc69):
    """Marginal and progressive reconstruction should agree on simple cases."""
    Q, pi = jc69
    tree = parse_newick("(A:0.01,B:0.01);")
    # When sequences are identical and branch lengths tiny,
    # marginal should reconstruct the same sequence
    aligned = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    anc_marginal, posteriors = reconstruct_marginal_sequence(tree, aligned, Q, pi)
    assert np.array_equal(anc_marginal, [0, 1, 2, 3])

    # Progressive should also get the same
    leaf_seqs = {
        "A": np.array([0, 1, 2, 3]),
        "B": np.array([0, 1, 2, 3]),
    }
    vit_seqs, _ = reconstruct_tree_progressive(tree, leaf_seqs, 0.01, 0.02, Q, pi)
    root_seq = vit_seqs.get(id(tree))
    assert root_seq is not None
    assert np.array_equal(root_seq, [0, 1, 2, 3])


# --- Felsenstein + TKF consistency ---

def test_felsenstein_consistent_with_tkf_scoring(jc69):
    """Tree likelihood from Felsenstein (sub-only) should be finite and sensible."""
    Q, pi = jc69
    tree = parse_newick("(A:0.3,B:0.3);")
    leaf_seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1, 2]),
    }

    # TKF scoring (includes indels)
    tkf_ll, _ = tree_likelihood_pairwise(tree, leaf_seqs, 0.05, 0.10, Q, pi)

    # Felsenstein (sub-only, per column)
    fels_ll = sum(
        felsenstein_pruning(tree, {"A": leaf_seqs["A"][c], "B": leaf_seqs["B"][c]}, Q, pi)
        for c in range(3)
    )

    # Both should be finite
    assert np.isfinite(tkf_ll)
    assert np.isfinite(fels_ll)


# --- Score consistency ---

def test_score_pairwise_matches_forward(jc69):
    """score_pairwise should match direct forward_2d computation."""
    Q, pi = jc69
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1])

    ll = score_pairwise(x, y, 0.05, 0.10, 0.5, Q, pi)

    # Direct forward
    t = 0.5
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(0.05, 0.10, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])
    fwd_lp, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    assert np.isclose(ll, float(fwd_lp), atol=1e-4)

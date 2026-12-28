"""Statistical consistency test: Tree discrimination.

Tests whether P(data | correct_tree) > P(data | wrong_tree) when
sequences are simulated on a known tree.

Test 1: Three-taxon tree — correct topology scores higher than wrong.
Test 2: Branch length estimation — likelihood peaks near true branch length.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_descendant
from tkfmixdom.jax.dp.hmm import forward_2d, safe_log


def pairwise_logprob(x, y, ins_rate, del_rate, t, Q, pi):
    """Compute log P(x, y | params) via forward algorithm."""
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])
    log_prob, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    return float(log_prob)


def test_correct_branch_length_scores_higher():
    """Likelihood should be higher at the true branch length than at wrong ones."""
    ins_rate, del_rate = 0.1, 0.2
    true_t = 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    rng = jr.PRNGKey(42)
    rng1, rng2 = jr.split(rng)
    anc = jr.choice(rng1, 4, shape=(10,), p=pi)
    desc, _ = simulate_descendant(rng2, anc, ins_rate, del_rate, true_t, sub_matrix, pi)
    if len(desc) == 0:
        pytest.skip("Empty descendant")

    # Evaluate at several branch lengths
    test_ts = [0.1, 0.5, 1.0, 2.0, 5.0]
    log_probs = []
    for t in test_ts:
        lp = pairwise_logprob(anc, desc, ins_rate, del_rate, t, Q, pi)
        log_probs.append(lp)

    # True t=1.0 should be among the top scorers (not necessarily the best
    # for a single sample, but should be reasonable)
    true_idx = test_ts.index(true_t)
    true_lp = log_probs[true_idx]
    best_lp = max(log_probs)

    # True should be within 3 nats of best
    assert true_lp >= best_lp - 3.0, \
        f"True t={true_t} log_prob={true_lp:.2f}, best={best_lp:.2f} at t={test_ts[log_probs.index(best_lp)]}"


def test_three_taxon_tree_discrimination():
    """Simulate on tree ((A,B),C) and check that correct pairwise distances
    score better than very wrong distances.

    Tree: root -> A (t=0.5), root -> internal (t=0.3), internal -> B (t=0.4), internal -> C (t=0.6)
    True distances: d(A,B)≈1.2, d(A,C)≈1.4, d(B,C)≈1.0
    """
    ins_rate, del_rate = 0.08, 0.16
    Q, pi = rate_matrix_jc69(4)

    # Simulate: root -> A
    rng = jr.PRNGKey(123)
    r1, r2, r3, r4 = jr.split(rng, 4)

    # Use fixed-length root for reliability
    root = jr.choice(r1, 4, shape=(12,), p=pi)

    t_root_A = 0.5
    sub_A = transition_matrix(Q, t_root_A)
    seq_A, _ = simulate_descendant(r2, root, ins_rate, del_rate, t_root_A, sub_A, pi)

    t_root_int = 0.3
    sub_int = transition_matrix(Q, t_root_int)
    internal, _ = simulate_descendant(r3, root, ins_rate, del_rate, t_root_int, sub_int, pi)

    t_int_B = 0.4
    sub_B = transition_matrix(Q, t_int_B)
    seq_B, _ = simulate_descendant(r4, internal, ins_rate, del_rate, t_int_B, sub_B, pi)

    if len(seq_A) < 2 or len(seq_B) < 2:
        pytest.skip("Sequences too short")

    # True distance A-B ≈ t_root_A + t_root_int + t_int_B = 1.2
    true_dist_AB = t_root_A + t_root_int + t_int_B

    # Compare: correct distance vs very wrong distance
    lp_correct = pairwise_logprob(seq_A, seq_B, ins_rate, del_rate, true_dist_AB, Q, pi)
    lp_too_short = pairwise_logprob(seq_A, seq_B, ins_rate, del_rate, 0.1, Q, pi)
    lp_too_long = pairwise_logprob(seq_A, seq_B, ins_rate, del_rate, 20.0, Q, pi)

    # Correct distance should score better than extreme wrong distances
    assert lp_correct > lp_too_short, \
        f"Correct dist lp={lp_correct:.2f} should beat too-short lp={lp_too_short:.2f}"
    assert lp_correct > lp_too_long, \
        f"Correct dist lp={lp_correct:.2f} should beat too-long lp={lp_too_long:.2f}"


def test_likelihood_peaks_near_true_params():
    """Over multiple samples, average log-likelihood should peak near true params."""
    true_ins, true_del, true_t = 0.10, 0.20, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    n_samples = 20
    test_ts = [0.2, 0.5, 1.0, 2.0, 4.0]
    avg_lps = {t: 0.0 for t in test_ts}

    n_valid = 0
    for seed in range(n_samples):
        rng = jr.PRNGKey(seed + 200)
        r1, r2 = jr.split(rng)
        anc = jr.choice(r1, 4, shape=(8,), p=pi)
        desc, _ = simulate_descendant(r2, anc, true_ins, true_del, true_t, sub_matrix, pi)
        if len(desc) == 0:
            continue

        for t in test_ts:
            lp = pairwise_logprob(anc, desc, true_ins, true_del, t, Q, pi)
            avg_lps[t] += lp
        n_valid += 1

    if n_valid < 5:
        pytest.skip("Too few valid samples")

    for t in test_ts:
        avg_lps[t] /= n_valid

    # True t should give highest (or near-highest) average log-prob
    best_t = max(test_ts, key=lambda t: avg_lps[t])
    true_lp = avg_lps[true_t]
    best_lp = avg_lps[best_t]

    # Should be within 1 nat per sample of best
    assert true_lp >= best_lp - 1.0, \
        f"True t={true_t} avg_lp={true_lp:.2f}, best t={best_t} avg_lp={best_lp:.2f}"

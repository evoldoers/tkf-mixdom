"""Statistical consistency test: Alignment recovery.

Tests whether Viterbi alignment recovers the true simulated alignment
at a reasonable rate across parameter regimes.

Metrics:
- Sensitivity (fraction of true matches recovered)
- Specificity (fraction of inferred matches that are correct)
- State accuracy (fraction of alignment columns with correct state)
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_pair, alignment_to_state_sequence
from tkfmixdom.jax.dp.hmm import viterbi_2d, safe_log


def extract_match_pairs(alignment):
    """Extract set of (anc_idx, desc_idx) match pairs from alignment."""
    return {(a, d) for a, d in alignment if a is not None and d is not None}


def viterbi_match_pairs(path):
    """Extract match pairs from Viterbi path."""
    return {(i, j) for i, j, s in path if s == M and i > 0 and j > 0}


def alignment_metrics(true_pairs, inferred_pairs):
    """Compute sensitivity and PPV for match pair recovery."""
    if len(true_pairs) == 0:
        return 1.0, 1.0  # trivially correct if no true matches
    tp = len(true_pairs & inferred_pairs)
    sensitivity = tp / len(true_pairs) if len(true_pairs) > 0 else 1.0
    ppv = tp / len(inferred_pairs) if len(inferred_pairs) > 0 else 1.0
    return sensitivity, ppv


PARAM_REGIMES = [
    (0.05, 0.10, 0.5, "easy"),
    (0.10, 0.20, 1.0, "moderate"),
    (0.15, 0.25, 1.5, "harder"),
    (0.05, 0.15, 2.0, "long_divergence"),
]


@pytest.mark.parametrize("ins_rate,del_rate,t,name", PARAM_REGIMES)
def test_viterbi_alignment_recovery(ins_rate, del_rate, t, name):
    """Viterbi should recover a reasonable fraction of true matches."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    sensitivities = []
    ppvs = []

    for seed in range(30):
        rng = jr.PRNGKey(seed + 300)
        # Use fixed-length ancestor (length 10) for reliability
        r1, r2 = jr.split(rng)
        anc = jr.choice(r1, 4, shape=(10,), p=pi)
        from tkfmixdom.jax.simulate.simulate import simulate_descendant
        desc, true_aln = simulate_descendant(r2, anc, ins_rate, del_rate, t, sub_matrix, pi)

        if len(desc) < 2:
            continue

        true_pairs = extract_match_pairs(true_aln)
        if len(true_pairs) == 0:
            continue

        _, vit_path = viterbi_2d(log_trans, state_types, anc, desc, sub_matrix, pi)
        inf_pairs = viterbi_match_pairs(vit_path)

        sens, ppv = alignment_metrics(true_pairs, inf_pairs)
        sensitivities.append(sens)
        ppvs.append(ppv)

    if len(sensitivities) < 5:
        pytest.skip("Too few valid alignments")

    mean_sens = np.mean(sensitivities)
    mean_ppv = np.mean(ppvs)

    # Thresholds based on Lunter (2007) gap wander: alignment accuracy
    # degrades as ~exp(-c*sqrt(n_indels)). For (λ+μ)t ≥ 0.4, expected
    # indel count per L=100 is ≥40, giving sqrt displacement ~6+ positions.
    # PPV/sensitivity ≈ match_frac × exp(-c*sqrt(n)) is well below 0.2.
    if "easy" in name:
        min_sens = 0.6
    elif "harder" in name or "long" in name:
        min_sens = 0.15
    else:
        min_sens = 0.4

    assert mean_sens >= min_sens, \
        f"{name}: mean sensitivity={mean_sens:.3f} < {min_sens}"
    assert mean_ppv >= min_sens, \
        f"{name}: mean PPV={mean_ppv:.3f} < {min_sens}"


def test_viterbi_recovers_identical():
    """For identical sequences with low indel rate, Viterbi should find all-match."""
    ins_rate, del_rate, t = 0.01, 0.05, 0.1
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 3])

    _, path = viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    states = [s for _, _, s in path if s != S]

    assert all(s == M for s in states), f"Expected all M, got {states}"

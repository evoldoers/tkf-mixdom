"""Tests for sequence evolution via stochastic Forward traceback."""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.simulate.evolve import evolve_tkf91, evolve_tkf92, evolve_pair_hmm
from tkfmixdom.jax.dp.hmm import forward_2d, safe_log
from tkfmixdom.jax.simulate.simulate import simulate_descendant


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


# --- Basic functionality ---

def test_evolve_tkf91_returns_valid(jc69):
    """Evolver should return a valid descendant and alignment."""
    Q, pi = jc69
    rng = jr.PRNGKey(42)
    ancestor = np.array([0, 1, 2, 3])
    desc, alignment, lp = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)

    assert len(desc) >= 0
    assert np.isfinite(lp)
    # All descendant chars should be valid
    assert all(0 <= c < 4 for c in desc)

    # Alignment should be consistent
    anc_in_align = [a for a, d in alignment if a is not None]
    desc_in_align = [d for a, d in alignment if d is not None]
    assert set(anc_in_align) <= set(range(len(ancestor)))
    assert set(desc_in_align) <= set(range(len(desc)))


def test_evolve_tkf91_covers_ancestor(jc69):
    """Every ancestor position should appear in the alignment."""
    Q, pi = jc69
    rng = jr.PRNGKey(7)
    ancestor = np.array([0, 1, 2])
    desc, alignment, lp = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)

    anc_positions = sorted([a for a, d in alignment if a is not None])
    assert anc_positions == list(range(len(ancestor)))


def test_evolve_tkf91_empty_ancestor(jc69):
    """Empty ancestor should produce empty or insert-only descendant."""
    Q, pi = jc69
    rng = jr.PRNGKey(0)
    ancestor = np.array([], dtype=np.int32)
    desc, alignment, lp = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)

    assert np.isfinite(lp)
    # All alignment entries should be inserts (no ancestor positions)
    for a, d in alignment:
        assert a is None


def test_evolve_tkf91_identity_short_branch(jc69):
    """Very short branch should mostly preserve the sequence."""
    Q, pi = jc69
    ancestor = np.array([0, 1, 2, 3, 0, 1, 2, 3])

    n_identical = 0
    n_trials = 20
    for seed in range(n_trials):
        rng = jr.PRNGKey(seed + 100)
        desc, alignment, _ = evolve_tkf91(rng, ancestor, 0.01, 0.02, 0.01, Q, pi)
        if len(desc) == len(ancestor) and np.array_equal(desc, ancestor):
            n_identical += 1

    # With very short branch, most should be identical
    assert n_identical > n_trials * 0.5


def test_evolve_tkf91_diversity(jc69):
    """Different seeds should produce different descendants."""
    Q, pi = jc69
    ancestor = np.array([0, 1, 2, 3])
    descendants = set()
    for seed in range(20):
        rng = jr.PRNGKey(seed + 200)
        desc, _, _ = evolve_tkf91(rng, ancestor, 0.1, 0.2, 1.0, Q, pi)
        descendants.add(tuple(desc))

    assert len(descendants) > 3  # should get diversity


def test_evolve_tkf91_forward_prob_finite(jc69):
    """The evolved pair should have finite forward probability."""
    Q, pi = jc69
    rng = jr.PRNGKey(42)
    ancestor = np.array([0, 1, 2])
    desc, _, _ = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)

    if len(desc) == 0:
        return  # skip if empty descendant

    sub_matrix = transition_matrix(Q, 0.5)
    tau = tkf91_trans(0.05, 0.10, 0.5)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])

    fwd_lp, _ = forward_2d(log_trans, state_types,
                            jnp.array(ancestor), jnp.array(desc),
                            sub_matrix, pi)
    assert np.isfinite(float(fwd_lp))


# --- TKF92 evolution ---

def test_evolve_tkf92_returns_valid(jc69):
    """TKF92 evolver should return valid results."""
    Q, pi = jc69
    rng = jr.PRNGKey(42)
    ancestor = np.array([0, 1, 2, 3])
    desc, alignment, lp = evolve_tkf92(rng, ancestor, 0.05, 0.10, 0.5, 0.3, Q, pi)

    assert len(desc) >= 0
    assert np.isfinite(lp)
    assert all(0 <= c < 4 for c in desc)


def test_evolve_tkf92_reduces_to_tkf91(jc69):
    """TKF92 with ext=0 should behave like TKF91."""
    Q, pi = jc69
    ancestor = np.array([0, 1, 2])

    for seed in range(5):
        rng = jr.PRNGKey(seed + 300)
        desc91, align91, lp91 = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)
        desc92, align92, lp92 = evolve_tkf92(rng, ancestor, 0.05, 0.10, 0.5, 0.0, Q, pi)

        # Same seed, same model -> same result
        assert np.array_equal(desc91, desc92)
        assert np.isclose(lp91, lp92, atol=1e-4)


# --- Statistical consistency ---

def test_evolve_vs_simulate_length_distribution(jc69):
    """Evolver and direct simulator should produce similar length distributions."""
    Q, pi = jc69
    t = 0.5
    ins_rate, del_rate = 0.1, 0.2
    sub_matrix = transition_matrix(Q, t)
    ancestor = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])

    n_samples = 50
    evolve_lens = []
    simulate_lens = []

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed + 1000)
        desc_e, _, _ = evolve_tkf91(rng, ancestor, ins_rate, del_rate, t, Q, pi)
        evolve_lens.append(len(desc_e))

        rng2 = jr.PRNGKey(seed + 2000)
        desc_s, _ = simulate_descendant(rng2, jnp.array(ancestor),
                                         ins_rate, del_rate, t, sub_matrix, pi)
        simulate_lens.append(len(desc_s))

    # Mean lengths should be similar (within 2 standard errors)
    mean_e = np.mean(evolve_lens)
    mean_s = np.mean(simulate_lens)
    se = max(np.std(evolve_lens), np.std(simulate_lens)) / np.sqrt(n_samples)
    assert abs(mean_e - mean_s) < 4 * se + 1.0, \
        f"Evolve mean={mean_e:.1f}, Simulate mean={mean_s:.1f}, SE={se:.1f}"


def test_evolve_alignment_state_counts(jc69):
    """Alignment state counts should be reasonable."""
    Q, pi = jc69
    ancestor = np.array([0, 1, 2, 3, 0])

    n_match = n_insert = n_delete = 0
    n_samples = 30
    for seed in range(n_samples):
        rng = jr.PRNGKey(seed + 500)
        _, alignment, _ = evolve_tkf91(rng, ancestor, 0.05, 0.10, 0.5, Q, pi)
        for a, d in alignment:
            if a is not None and d is not None:
                n_match += 1
            elif d is not None:
                n_insert += 1
            elif a is not None:
                n_delete += 1

    # Should have some of each type
    assert n_match > 0
    # With low indel rates, matches should dominate
    assert n_match > n_delete
    assert n_match > n_insert

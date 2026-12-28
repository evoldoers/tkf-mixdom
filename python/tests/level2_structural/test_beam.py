"""Tests for beam-pruned forward/backward algorithms."""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.dp.hmm import forward_2d
from tkfmixdom.jax.dp.hmm_beam import (
    beam_forward_2d, beam_forward_backward_2d,
    msa_to_envelope, iterative_beam_refinement,
    beam_viterbi_2d, beam_sample_traceback,
)
from tkfmixdom.jax.simulate.evolve import evolve_tkf91


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


@pytest.fixture
def hmm_params(jc69):
    Q, pi = jc69
    ins_rate, del_rate, t = 0.05, 0.10, 0.5
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = np.log(np.maximum(np.asarray(tau), 1e-30))
    state_types = np.array([S, M, I, D, E])
    return log_trans, state_types, sub_matrix, pi, ins_rate, del_rate, t


# --- Beam forward matches exact forward ---

def test_beam_forward_exact_matches_forward_2d(hmm_params):
    """Beam forward with inf width and no envelope matches exact forward_2d."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2])
    y = np.array([0, 2, 3])

    exact_lp, _ = forward_2d(
        jnp.array(log_trans), jnp.array(state_types),
        jnp.array(x), jnp.array(y), sub_matrix, pi)

    beam_lp, _, n_cells = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=np.inf, envelope=None)

    assert np.isclose(float(exact_lp), beam_lp, atol=1e-4), \
        f"exact: {float(exact_lp):.6f}, beam: {beam_lp:.6f}"


@pytest.mark.parametrize("beam_width", [5.0, 10.0, 20.0, 50.0])
def test_beam_forward_lower_bound(hmm_params, beam_width):
    """Beam forward should give a lower bound on exact forward."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 3])

    exact_lp, _ = forward_2d(
        jnp.array(log_trans), jnp.array(state_types),
        jnp.array(x), jnp.array(y), sub_matrix, pi)

    beam_lp, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=beam_width)

    # Beam should be <= exact (it's missing some paths)
    assert beam_lp <= float(exact_lp) + 0.01, \
        f"beam {beam_lp:.6f} > exact {float(exact_lp):.6f}"


def test_beam_forward_wider_beam_better(hmm_params):
    """Wider beam should give tighter (closer to exact) probability."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 2])

    lp_narrow, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=3.0)

    lp_wide, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=20.0)

    assert lp_narrow <= lp_wide + 0.01


# --- Envelope constraints ---

def test_envelope_reduces_cells(hmm_params):
    """Using an envelope should reduce the number of cells computed."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3, 0])
    y = np.array([0, 1, 2, 3, 0])

    _, _, n_full = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    # Create a tight diagonal envelope
    Lx, Ly = len(x), len(y)
    envelope = np.zeros((Lx + 1, Ly + 1), dtype=bool)
    for i in range(Lx + 1):
        for j in range(max(0, i - 1), min(Ly + 1, i + 2)):
            envelope[i, j] = True

    _, _, n_env = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi,
        envelope=envelope)

    assert n_env < n_full, f"envelope {n_env} >= full {n_full}"


def test_envelope_from_msa():
    """msa_to_envelope produces a valid envelope."""
    # MSA: seq1 = A-C, seq2 = ABC (x has gap at position 1)
    msa_x = np.array([0, -1, 2])  # A-C
    msa_y = np.array([0, 1, 2])   # ABC
    envelope = msa_to_envelope(2, 3, msa_x, msa_y, band_width=1)

    # Should include (0,0) and (2,3) endpoints
    assert envelope[0, 0]
    assert envelope[2, 3]
    # Should include cells near the guide alignment
    assert envelope[1, 1] or envelope[1, 2]  # near first match


def test_envelope_forward_finite(hmm_params):
    """Envelope-constrained forward should give finite probability for evolved pairs."""
    log_trans, state_types, sub_matrix, pi, ins_rate, del_rate, t = hmm_params
    Q, _ = rate_matrix_jc69(4)

    rng = jr.PRNGKey(42)
    ancestor = np.array([0, 1, 2, 3])
    desc, alignment, _ = evolve_tkf91(rng, ancestor, ins_rate, del_rate, t, Q, pi)

    if len(desc) == 0:
        return

    # Create envelope from true alignment
    Lx, Ly = len(ancestor), len(desc)
    envelope = np.ones((Lx + 1, Ly + 1), dtype=bool)  # full envelope

    lp, _, _ = beam_forward_2d(
        log_trans, state_types, ancestor, np.asarray(desc), sub_matrix, pi,
        envelope=envelope)

    assert np.isfinite(lp), f"log_prob not finite: {lp}"


# --- Forward-backward ---

def test_beam_forward_backward_posteriors_sum_to_one(hmm_params):
    """Forward-backward posteriors at each active cell should sum to ~1."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1])
    y = np.array([0, 1])

    lp, posteriors, F = beam_forward_backward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    Lx, Ly = len(x), len(y)
    # Check a few interior cells
    for i in range(1, Lx + 1):
        for j in range(1, Ly + 1):
            total = np.sum(posteriors[i, j, :])
            if total > 0.01:
                assert abs(total - 1.0) < 0.2, \
                    f"Posteriors at ({i},{j}) sum to {total:.4f}"


def test_beam_forward_backward_prob_matches(hmm_params):
    """Forward-backward log_prob should match beam forward."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2])
    y = np.array([0, 2])

    lp_fwd, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    lp_fb, _, _ = beam_forward_backward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    assert np.isclose(lp_fwd, lp_fb, atol=1e-4), \
        f"forward: {lp_fwd:.6f}, fb: {lp_fb:.6f}"


# --- Iterative refinement ---

def test_iterative_refinement_converges(hmm_params):
    """Iterative beam refinement should converge to a finite probability."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 2])

    lp, F, envelope = iterative_beam_refinement(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=10.0, initial_band=3, n_iterations=3)

    assert np.isfinite(lp), f"log_prob not finite: {lp}"


def test_iterative_refinement_matches_exact(hmm_params):
    """Iterative refinement with wide beam should match exact forward."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1])
    y = np.array([0, 1])

    exact_lp, _ = forward_2d(
        jnp.array(log_trans), jnp.array(state_types),
        jnp.array(x), jnp.array(y), sub_matrix, pi)

    refined_lp, _, _ = iterative_beam_refinement(
        log_trans, state_types, x, y, sub_matrix, pi,
        beam_log_width=50.0, initial_band=5, n_iterations=2)

    assert np.isclose(float(exact_lp), refined_lp, atol=0.1), \
        f"exact: {float(exact_lp):.6f}, refined: {refined_lp:.6f}"


# --- Edge cases ---

def test_beam_forward_single_char(hmm_params):
    """Beam forward with single-character sequences."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0])
    y = np.array([0])

    lp, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    assert np.isfinite(lp)


def test_beam_forward_length_mismatch(hmm_params):
    """Beam forward handles different-length sequences."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3, 0])
    y = np.array([0, 1])

    lp, _, _ = beam_forward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    assert np.isfinite(lp)


# --- Beam Viterbi ---

def test_beam_viterbi_matches_exact(hmm_params):
    """Beam viterbi without envelope should match dp.viterbi_2d."""
    from tkfmixdom.jax.dp.hmm import viterbi_2d
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2])
    y = np.array([0, 2, 3])

    lp_exact, path_exact = viterbi_2d(
        jnp.array(log_trans), jnp.array(state_types),
        jnp.array(x), jnp.array(y), sub_matrix, pi)

    lp_beam, path_beam = beam_viterbi_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    assert np.isclose(float(lp_exact), lp_beam, atol=1e-4)
    assert path_exact == path_beam


def test_beam_viterbi_with_envelope(hmm_params):
    """Beam viterbi with full envelope should match unbounded."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])
    env = np.ones((4, 4), dtype=bool)

    lp1, path1 = beam_viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    lp2, path2 = beam_viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi, envelope=env)

    assert np.isclose(lp1, lp2, atol=1e-4)
    assert path1 == path2


# --- Beam stochastic traceback ---

def test_beam_sample_traceback_valid_path(hmm_params):
    """Sampled traceback should produce a valid alignment path."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])

    lp, F, _ = beam_forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    rng = np.random.RandomState(42)
    path = beam_sample_traceback(log_trans, state_types, F, lp, x, y, sub_matrix, pi, rng)

    assert len(path) >= 2
    assert path[0] == (0, 0, int(S))
    last_emit = path[-1]
    assert last_emit[0] == len(x) and last_emit[1] == len(y)


def test_beam_sample_traceback_multiple_samples(hmm_params):
    """Multiple samples should produce varying paths."""
    log_trans, state_types, sub_matrix, pi, _, _, _ = hmm_params
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 2, 3, 1])

    lp, F, _ = beam_forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    paths = set()
    for seed in range(20):
        rng = np.random.RandomState(seed)
        path = beam_sample_traceback(log_trans, state_types, F, lp, x, y, sub_matrix, pi, rng)
        paths.add(tuple(path))

    assert len(paths) >= 2, f"All 20 samples produced the same path"

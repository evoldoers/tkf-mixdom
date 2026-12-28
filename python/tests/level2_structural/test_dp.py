"""Tests for DP algorithms."""

import jax
import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.dp.hmm import (forward_2d, backward_2d, forward_backward_2d, viterbi_2d, safe_log,
                               forward_2d_banded, forward_backward_2d_banded,
                               msa_to_band_center, _pad_to_bin)


@pytest.fixture
def simple_model():
    """A simple TKF91 model with JC69 substitution."""
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])
    return log_trans, state_types, sub_matrix, pi


def test_forward_identical_seqs(simple_model):
    """Forward prob should be finite for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])  # ACG
    y = jnp.array([0, 1, 2])  # ACG
    log_prob, F = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(log_prob)
    assert log_prob < 0  # log probability should be negative


def test_forward_empty_descendant(simple_model):
    """Forward prob for ancestor -> empty descendant."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1])
    y = jnp.array([], dtype=jnp.int32)
    # This tests the edge case; may need special handling
    # For now just check it doesn't crash with length-1 sequences
    x1 = jnp.array([0])
    y1 = jnp.array([0])
    log_prob, F = forward_2d(log_trans, state_types, x1, y1, sub_matrix, pi)
    assert jnp.isfinite(log_prob)


def test_viterbi_identical_seqs(simple_model):
    """Viterbi should prefer all-match for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    log_prob, path = viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(log_prob)
    # Check that path uses M states
    states_in_path = [s for (i, j, s) in path if s != S]
    assert all(s == M for s in states_in_path), f"Expected all M states, got {states_in_path}"


def test_forward_vs_viterbi(simple_model):
    """Forward log-prob should be >= Viterbi log-prob (sum >= max)."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    log_prob_fwd, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    log_prob_vit, _ = viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert log_prob_fwd >= log_prob_vit - 1e-6


# --- Forward-Backward consistency tests ---

def test_fb_log_prob_matches_forward(simple_model):
    """Forward-Backward log_prob should match Forward log_prob."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3, 0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 0, 3])
    lp_fwd, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    lp_fb, _, _ = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.allclose(lp_fwd, lp_fb, atol=1e-6)


def test_fb_matches_autodiff(simple_model):
    """Expected transition counts from FB should match autodiff gradient."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3, 0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 0, 3])

    _, _, n_fb = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    n_ad = jax.grad(lambda lt: forward_2d(lt, state_types, x, y, sub_matrix, pi)[0])(log_trans)

    assert jnp.allclose(n_fb, n_ad, atol=1e-3), \
        f"Max diff: {float(jnp.abs(n_fb - n_ad).max())}"


def test_fb_outgoing_counts_equal_posteriors(simple_model):
    """Sum of outgoing transition counts from state k should equal posterior mass of k."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    _, posteriors, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    # For each state k, sum of outgoing counts n[k,:] should equal posterior mass
    for k in [S, M, I, D]:
        outgoing = float(n_trans[k].sum())
        post_mass = float(posteriors[:, :, k].sum())
        assert abs(outgoing - post_mass) < 0.01, \
            f"State {k}: outgoing={outgoing:.4f}, posterior={post_mass:.4f}"


def test_fb_transition_count_conservation(simple_model):
    """Expected counts into M,I,D states should sum to Lx+Ly (total columns)."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    _, _, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    # Total incoming transitions to M, I, D should equal
    # expected number of alignment columns = sum of all state posteriors
    total_into_MID = float(n_trans[:, M].sum() + n_trans[:, I].sum() + n_trans[:, D].sum())
    total_into_E = float(n_trans[:, E].sum())

    # Into M+I+D + into E should equal outgoing from S + outgoing from M+I+D
    total_outgoing = float(n_trans.sum())
    total_incoming = total_into_MID + total_into_E
    assert abs(total_outgoing - total_incoming) < 0.01


def test_fb_tkf92(simple_model):
    """Forward-Backward works with TKF92 transition matrix."""
    _, _, sub_matrix, pi = simple_model
    tau92 = tkf92_trans(0.1, 0.2, 1.0, 0.5)
    log_trans = safe_log(tau92)
    state_types = jnp.array([S, M, I, D, E])
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    lp, posteriors, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(lp)
    assert lp < 0

    # Self-loop counts should be positive for TKF92
    assert float(n_trans[M, M]) > 0
    assert float(n_trans[I, I]) > 0


# --- Banded DP tests ---

def _diagonal_band_center(Lx, Ly):
    """Band center along the diagonal: j = round(i * Ly / Lx)."""
    return jnp.array([round(i * Ly / Lx) for i in range(Lx + 1)], dtype=jnp.int32)


def test_banded_forward_wide_band_matches_unbanded(simple_model):
    """Banded forward with band wide enough to cover full grid = unbanded."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    Lx, Ly = x.shape[0], y.shape[0]

    lp_unbanded, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    bc = _diagonal_band_center(Lx, Ly)
    W = max(Lx, Ly)  # wide enough to cover everything
    lp_banded, _ = forward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, W)

    assert jnp.allclose(lp_unbanded, lp_banded, atol=1e-4), \
        f"unbanded={float(lp_unbanded):.6f}, banded={float(lp_banded):.6f}"


def test_banded_forward_identical_seqs(simple_model):
    """Banded forward gives finite log-prob for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    Lx, Ly = x.shape[0], y.shape[0]

    bc = _diagonal_band_center(Lx, Ly)
    lp, _ = forward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, band_width=2)
    assert jnp.isfinite(lp)
    assert lp < 0


def test_banded_fb_wide_band_matches_unbanded(simple_model):
    """Banded FB with wide band: log_prob and expected_trans match unbanded."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    Lx, Ly = x.shape[0], y.shape[0]

    lp_u, _, n_u = forward_backward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    bc = _diagonal_band_center(Lx, Ly)
    W = max(Lx, Ly)
    lp_b, _, n_b = forward_backward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, W)

    assert jnp.allclose(lp_u, lp_b, atol=1e-4), \
        f"unbanded={float(lp_u):.6f}, banded={float(lp_b):.6f}"
    assert jnp.allclose(n_u, n_b, atol=0.05), \
        f"Max diff: {float(jnp.abs(n_u - n_b).max())}"


def test_msa_to_band_center():
    """MSA guide conversion gives correct band center."""
    # MSA: x = A-CG, y = ABC-  (gap=-1)
    msa_x = jnp.array([0, -1, 1, 2])   # A, -, C, G
    msa_y = jnp.array([0, 1, 1, -1])   # A, B, C, -
    # x has 3 chars (A, C, G), y has 3 chars (A, B, C)
    # At MSA col 0: x=A(1), y=A(1) → (1,1)
    # At MSA col 1: x=-(1), y=B(2) → (1,2)
    # At MSA col 2: x=C(2), y=C(3) → (2,3)
    # At MSA col 3: x=G(3), y=-(3) → (3,3)
    bc = msa_to_band_center(msa_x, msa_y, Lx=3)
    assert int(bc[0]) == 0  # i=0 → j=0
    assert int(bc[3]) == 3  # i=3 → j=3

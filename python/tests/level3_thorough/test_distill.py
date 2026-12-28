"""Tests for order-1 distillation."""

import jax.numpy as jnp
import numpy as np
import pytest
from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.distill.hmm import (
    distill_singlet_hmm, distill_pair_hmm, null_closure, effective_emit_trans,
    _compute_adjacency_frequencies,
)


@pytest.fixture
def tkf91_model():
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    state_types = jnp.array([S, M, I, D, E])
    return tau, state_types, sub_matrix, pi


def test_null_closure_identity():
    """With no null-null transitions, closure is identity."""
    trans = jnp.eye(5)
    closure = null_closure(trans, [])
    assert closure.shape == (0, 0)


def test_effective_emit_trans_no_nulls():
    """Without null states, effective = direct."""
    trans = jnp.eye(3) * 0.5
    T_eff = effective_emit_trans(trans, [0, 1, 2], [])
    assert jnp.allclose(T_eff, trans)


# --- distill_singlet_hmm tests ---

def test_distill_singlet_hmm_rows_sum_to_one(tkf91_model):
    """Order-1 HMM rows should sum to <= 1."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4

    emit_probs = jnp.zeros((5, A))
    emit_probs = emit_probs.at[M].set(pi)
    emit_probs = emit_probs.at[I].set(pi)
    emit_probs = emit_probs.at[D].set(pi)

    state_pi = jnp.zeros(5)
    state_pi = state_pi.at[S].set(1.0)

    order1 = distill_singlet_hmm(tau, emit_probs, state_pi, A)
    assert order1.shape == (A + 2, A + 2)

    # S row should sum to ~1
    assert jnp.isclose(order1[0].sum(), 1.0, atol=1e-4), (
        f"S row sums to {order1[0].sum()}")

    # Character rows should sum to <= 1
    for a in range(A):
        row_sum = order1[1 + a].sum()
        assert row_sum <= 1.0 + 1e-6, f"Row {a} sums to {row_sum}"
        assert row_sum > 0.5, f"Row {a} sums to {row_sum} (too low)"


def test_distill_singlet_hmm_nonnegative(tkf91_model):
    """All entries should be non-negative."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    emit_probs = jnp.zeros((5, A))
    emit_probs = emit_probs.at[M].set(pi)
    emit_probs = emit_probs.at[I].set(pi)
    emit_probs = emit_probs.at[D].set(pi)
    state_pi = jnp.zeros(5)
    state_pi = state_pi.at[S].set(1.0)

    order1 = distill_singlet_hmm(tau, emit_probs, state_pi, A)
    assert jnp.all(order1 >= -1e-10)


# --- Adjacency frequency tests ---

def test_adjacency_frequencies_nonneg(tkf91_model):
    """All adjacency frequencies should be non-negative."""
    tau, state_types, sub_matrix, pi = tkf91_model
    freqs = _compute_adjacency_frequencies(tau, state_types, sub_matrix, pi, 4)

    for name, f in freqs.items():
        if isinstance(f, (int, float)):
            assert f >= -1e-10, f"{name} is negative: {f}"
        else:
            assert jnp.all(f >= -1e-10), f"{name} has negative entries"


def test_adjacency_frequencies_finite(tkf91_model):
    """All adjacency frequencies should be finite."""
    tau, state_types, sub_matrix, pi = tkf91_model
    freqs = _compute_adjacency_frequencies(tau, state_types, sub_matrix, pi, 4)

    for name, f in freqs.items():
        if isinstance(f, (int, float)):
            assert np.isfinite(f), f"{name} is not finite"
        else:
            assert jnp.all(jnp.isfinite(f)), f"{name} has non-finite entries"


def test_adjacency_frequencies_shapes(tkf91_model):
    """Frequency tensors should have correct shapes."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    freqs = _compute_adjacency_frequencies(tau, state_types, sub_matrix, pi, A)

    assert freqs['f_SM'].shape == (A, A)
    assert freqs['f_SI'].shape == (A,)
    assert isinstance(freqs['f_SE'], float)
    assert freqs['f_MM'].shape == (A, A, A, A)
    assert freqs['f_MI'].shape == (A, A, A)
    assert freqs['f_MD'].shape == (A, A, A)
    assert freqs['f_ME'].shape == (A, A)
    assert freqs['f_IM'].shape == (A, A, A, A)
    assert freqs['f_II'].shape == (A, A, A)
    assert freqs['f_ID'].shape == (A, A, A)
    assert freqs['f_IE'].shape == (A, A)
    assert freqs['f_DM'].shape == (A, A, A, A)
    assert freqs['f_DD'].shape == (A, A, A)
    assert freqs['f_DI'].shape == (A, A, A)
    assert freqs['f_DE'].shape == (A, A)


# --- distill_pair_hmm tests ---

def test_distill_pair_hmm_returns_wfst_and_freqs(tkf91_model):
    """Should return (wfst, freqs) tuple."""
    tau, state_types, sub_matrix, pi = tkf91_model
    result = distill_pair_hmm(tau, state_types, sub_matrix, pi, 4)
    assert len(result) == 2
    wfst, freqs = result
    assert isinstance(wfst, dict)
    assert isinstance(freqs, dict)


def test_wfst_start_sums_to_one(tkf91_model):
    """Start transitions should sum to 1."""
    tau, state_types, sub_matrix, pi = tkf91_model
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, 4)

    total = wfst['p_S_waitm'] + float(wfst['p_S_ins'].sum()) + wfst['p_S_end']
    assert abs(total - 1.0) < 1e-10, f"Start transitions sum to {total}"


def test_wfst_wait_v_sums_to_one(tkf91_model):
    """Wait-after-match (V) transitions should sum to 1 per context."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    for x in range(A):
        for y in range(A):
            total = (wfst['p_V_mat'][x, y].sum() +
                     wfst['p_V_del'][x, y].sum())
            assert abs(total - 1.0) < 1e-10, (
                f"V({x},{y}) transitions sum to {total}")


def test_wfst_wait_w_sums_to_one(tkf91_model):
    """Wait-after-delete (W) transitions should sum to 1 per context."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    for x in range(A):
        for y in range(A):
            total = (wfst['p_W_mat'][x, y].sum() +
                     wfst['p_W_del'][x, y].sum())
            assert abs(total - 1.0) < 1e-10, (
                f"W({x},{y}) transitions sum to {total}")


def test_wfst_post_match_sums_to_one(tkf91_model):
    """Post-match transitions should sum to 1 per context."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    for x in range(A):
        for y in range(A):
            total = (wfst['p_mat_waitm'][x, y] +
                     wfst['p_mat_ins'][x, y].sum() +
                     wfst['p_mat_end'][x, y])
            assert abs(total - 1.0) < 1e-10, (
                f"mat({x},{y}) transitions sum to {total}")


def test_wfst_post_insert_sums_to_one(tkf91_model):
    """Post-insert transitions should sum to 1 per context."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    for x in range(A):
        for y in range(A):
            total = (wfst['p_ins_waitm'][x, y] +
                     wfst['p_ins_ins'][x, y].sum() +
                     wfst['p_ins_end'][x, y])
            assert abs(total - 1.0) < 1e-10, (
                f"ins({x},{y}) transitions sum to {total}")


def test_wfst_post_delete_sums_to_one(tkf91_model):
    """Post-delete transitions should sum to 1 per context."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    for x in range(A):
        for y in range(A):
            total = (wfst['p_del_waitd'][x, y] +
                     wfst['p_del_ins'][x, y].sum() +
                     wfst['p_del_end'][x, y])
            assert abs(total - 1.0) < 1e-10, (
                f"del({x},{y}) transitions sum to {total}")


def test_wfst_nonnegative(tkf91_model):
    """All WFST weights should be non-negative."""
    tau, state_types, sub_matrix, pi = tkf91_model
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, 4)

    for name, val in wfst.items():
        if isinstance(val, (int, float)):
            assert val >= -1e-10, f"{name} is negative: {val}"
        else:
            assert jnp.all(val >= -1e-10), f"{name} has negative entries"


def test_wfst_v_vs_w_post_state_different(tkf91_model):
    """Post-match and post-delete should have different insert probs for TKF91."""
    tau, state_types, sub_matrix, pi = tkf91_model
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, 4)

    # The V/W difference manifests in post-state transitions:
    # post-match uses tau[M,I] (beta) for insert, post-delete uses tau[D,I] (gamma)
    assert not jnp.allclose(wfst['p_mat_ins'], wfst['p_del_ins']), (
        "Post-match and post-delete insert probs should differ")


def test_wfst_context_independent_for_jc69(tkf91_model):
    """With JC69 (uniform), WFST weights should be context-independent."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    # Post-match weights should be the same for all contexts (X, Y)
    for x in range(A):
        for y in range(A):
            assert jnp.isclose(wfst['p_mat_waitm'][x, y],
                               wfst['p_mat_waitm'][0, 0], atol=1e-10)

    # Post-insert weights should also be context-independent
    for x in range(A):
        for y in range(A):
            assert jnp.isclose(wfst['p_ins_waitm'][x, y],
                               wfst['p_ins_waitm'][0, 0], atol=1e-10)


def test_wfst_match_includes_substitution(tkf91_model):
    """Match weights should reflect substitution: P(Y'|X') highest at Y'=X'."""
    tau, state_types, sub_matrix, pi = tkf91_model
    A = 4
    wfst, _ = distill_pair_hmm(tau, state_types, sub_matrix, pi, A)

    # For each input X', the match weight to Y'=X' should be highest
    # (substitution matrix diagonal > off-diagonal for JC69 at t=1)
    for xp in range(A):
        diag = float(wfst['p_V_mat'][0, 0, xp, xp])
        for yp in range(A):
            if yp != xp:
                offdiag = float(wfst['p_V_mat'][0, 0, xp, yp])
                assert diag > offdiag, (
                    f"sub diag P(Y'={xp}|X'={xp})={diag} should > "
                    f"off-diag P(Y'={yp}|X'={xp})={offdiag}")

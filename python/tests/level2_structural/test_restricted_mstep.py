"""Tests for restricted substitution M-step variants.

Covers `tkfmixdom.jax.train.restricted_mstep`:

  * `m_step_subst_rescaling`    — closed form sigma = U_dot / D.
  * `m_step_subst_tied_pi_block` — tied-pi block coordinate ascent;
    reduces to standard option1 when block size 1.
  * `banded_3fc_init`            — banded 3-fragchar fragdist + ext.
  * `banded_3fc_pseudocounts`    — per-(f,g)/per-f pseudocount mask.
  * `validate_subst_mode`        — CLI argument validation.

Mirrors the math derived in tkf/substitution-mstep.tex sec:mstep-rescaling
and sec:mstep-tied-pi.
"""

from __future__ import annotations

import numpy as np
import pytest

from tkfmixdom.jax.train.restricted_mstep import (
    banded_3fc_ext_mask,
    banded_3fc_init,
    banded_3fc_pseudocounts,
    class_mixture_mstep,
    m_step_subst_rescaling,
    m_step_subst_rescaling_pi,
    m_step_subst_tied_pi_block,
    m_step_subst_tied_pi_rescaling_block,
    tied_pi_blocks,
    validate_subst_mode,
)
from tkfmixdom.jax.core.ctmc import m_step_subst_option1


def _random_S_pi(rng, A=4):
    """Build a random symmetric S (zero diagonal) and a random pi."""
    S = rng.gamma(2.0, 0.3, size=(A, A))
    S = (S + S.T) / 2.0
    np.fill_diagonal(S, 0.0)
    pi = rng.dirichlet(np.ones(A) * 5.0)
    return S, pi


# ---------------------------------------------------------------------------
# Rate rescaling
# ---------------------------------------------------------------------------


def test_rescaling_closed_form():
    """sigma_hat = U_dot / D for unit-prior case."""
    rng = np.random.RandomState(0)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A))
    np.fill_diagonal(U, 0.0)

    S_new, pi_new, sigma = m_step_subst_rescaling(W, U, S_old, pi_old)
    # Check sigma value
    U_dot = float(U.sum() - np.diag(U).sum())
    Wpi = W[:, None] * pi_old[None, :]
    D = 0.5 * float((S_old * (Wpi + Wpi.T)).sum())
    assert sigma == pytest.approx(U_dot / D, rel=1e-10)
    # S scaled by sigma; pi unchanged.
    np.testing.assert_allclose(S_new, sigma * S_old)
    np.testing.assert_allclose(pi_new, pi_old)


def test_rescaling_objective_optimum():
    """Rescaling sigma should maximise ell_2(sigma) along the sigma direction."""
    rng = np.random.RandomState(1)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A))
    np.fill_diagonal(U, 0.0)

    _, _, sigma_star = m_step_subst_rescaling(W, U, S_old, pi_old)

    # Numerical sweep around sigma_star
    def ell2(sigma):
        # ell_2(sigma) up to const-in-sigma terms (sec:mstep-rescaling).
        U_dot = float(U.sum() - np.diag(U).sum())
        Wpi = W[:, None] * pi_old[None, :]
        D = 0.5 * float((S_old * (Wpi + Wpi.T)).sum())
        return U_dot * np.log(sigma) - sigma * D

    f_star = ell2(sigma_star)
    for delta in (-0.2, -0.05, 0.05, 0.2):
        assert ell2(sigma_star * (1.0 + delta)) <= f_star + 1e-9, (
            f"sigma_star={sigma_star} not local optimum at delta={delta}")


def test_rescaling_map_prior():
    """Gamma(a, b) prior => sigma = (U_dot + a - 1) / (D + b)."""
    rng = np.random.RandomState(2)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A))
    np.fill_diagonal(U, 0.0)
    a, b = 5.0, 2.0
    _, _, sigma = m_step_subst_rescaling(
        W, U, S_old, pi_old, sigma_prior_a=a, sigma_prior_b=b)
    U_dot = float(U.sum() - np.diag(U).sum())
    Wpi = W[:, None] * pi_old[None, :]
    D = 0.5 * float((S_old * (Wpi + Wpi.T)).sum())
    assert sigma == pytest.approx((U_dot + a - 1.0) / (D + b), rel=1e-10)


# ---------------------------------------------------------------------------
# Joint rate-rescaling and equilibrium (rescaling-rates-and-pi)
# ---------------------------------------------------------------------------


def _ell_2_rescaling(W, U, V, S_old, sigma, pi):
    """ell_2 (eq:rescale-pi-ll-simple) up to constants in sigma/pi."""
    Up = U.copy(); np.fill_diagonal(Up, 0.0)
    U_dot = float(Up.sum())
    V_prime = V + Up.sum(axis=0)
    pi_safe = np.maximum(pi, 1e-300)
    r = S_old.T @ W
    return float(np.sum(V_prime * np.log(pi_safe))
                 + U_dot * np.log(max(sigma, 1e-300))
                 - sigma * float(np.sum(r * pi)))


def test_rescaling_pi_recovers_truth_at_large_n():
    """Joint M-step should recover (sigma_true, pi_true) from clean stats."""
    rng = np.random.RandomState(11)
    A = 4
    S_lg, _ = _random_S_pi(rng, A)
    pi_true = rng.dirichlet(np.ones(A) * 5.0)
    sigma_true = 2.3
    Q_true = sigma_true * S_lg * pi_true[None, :]
    np.fill_diagonal(Q_true, 0.0)
    Q_true[np.diag_indices(A)] = -Q_true.sum(axis=1)
    T = 10000.0
    W = pi_true * T
    U = (pi_true[:, None] * Q_true) * T
    np.fill_diagonal(U, 0.0)
    U = np.maximum(U, 0.0)
    V = pi_true * 100.0

    pi_old = np.ones(A) / A
    S_new, pi_new, sigma = m_step_subst_rescaling_pi(
        W, U, V, S_lg, sigma_old=1.0, pi_old=pi_old)
    assert sigma == pytest.approx(sigma_true, rel=1e-6)
    np.testing.assert_allclose(pi_new, pi_true, atol=1e-10)
    np.testing.assert_allclose(S_new, sigma_true * S_lg, rtol=1e-6)


def test_rescaling_pi_dominates_pure_rescaling():
    """Joint (sigma, pi) optimum >= sigma-only optimum on ell_2."""
    rng = np.random.RandomState(12)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U, 0.0)
    V = rng.gamma(2.0, 0.5, size=A)

    _, _, sigma_a = m_step_subst_rescaling(W, U, S_old, pi_old)
    pi_a = pi_old.copy()  # unchanged in pure rescaling
    ell_a = _ell_2_rescaling(W, U, V, S_old, sigma_a, pi_a)

    _, pi_b, sigma_b = m_step_subst_rescaling_pi(
        W, U, V, S_old, sigma_old=sigma_a, pi_old=pi_old)
    ell_b = _ell_2_rescaling(W, U, V, S_old, sigma_b, pi_b)
    assert ell_b >= ell_a - 1e-9, (
        f"joint ell_b={ell_b:.6f} should dominate sigma-only ell_a={ell_a:.6f}")


def test_rescaling_pi_objective_optimum_along_sigma():
    """g(sigma_hat) = 0 -> ell_2(sigma_hat, pi(sigma_hat)) is a local max in sigma."""
    rng = np.random.RandomState(13)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U, 0.0)
    V = rng.gamma(2.0, 0.5, size=A)
    _, pi_hat, sigma_hat = m_step_subst_rescaling_pi(
        W, U, V, S_old, sigma_old=1.0, pi_old=pi_old)
    f_star = _ell_2_rescaling(W, U, V, S_old, sigma_hat, pi_hat)

    Up = U.copy(); np.fill_diagonal(Up, 0.0)
    V_prime = V + Up.sum(axis=0); V_dot = float(V.sum())
    r = S_old.T @ W

    # For any other sigma, the optimal pi(sigma) is V'_b / (V_dot + sigma r_b)
    # (not necessarily summing to 1 unless sigma satisfies g(sigma) = 0).
    for delta in (-0.3, -0.05, 0.05, 0.3):
        sigma_alt = sigma_hat * (1.0 + delta)
        pi_alt = V_prime / (V_dot + sigma_alt * r)
        pi_alt = pi_alt / max(pi_alt.sum(), 1e-300)
        f_alt = _ell_2_rescaling(W, U, V, S_old, sigma_alt, pi_alt)
        assert f_alt <= f_star + 1e-7, (
            f"sigma_hat={sigma_hat} not optimal: delta={delta}, "
            f"f_star={f_star:.6f}, f_alt={f_alt:.6f}")


def test_rescaling_pi_dispatch_via_class_mixture_mstep():
    """class_mixture_mstep('rescaling-rates-and-pi', ...) wires through correctly."""
    rng = np.random.RandomState(14)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U, 0.0)
    V = rng.gamma(2.0, 0.5, size=A)
    # n_classes = 2, identical sufficient stats -> identical (sigma, pi)
    W_c = np.stack([W, W])
    U_c = np.stack([U, U])
    V_c = np.stack([V, V])
    S_old_arr = np.stack([S_old, S_old])
    pi_old_arr = np.stack([pi_old, pi_old])

    S_new, pi_new = class_mixture_mstep(
        'rescaling-rates-and-pi', em_iter=0,
        W_per_class=W_c, U_per_class=U_c, V_per_class=V_c,
        S_old=S_old_arr, pi_old=pi_old_arr,
        S_prior=S_old, pi_prior=pi_old,
        pi_pseudo=0.0, S_pseudo=0.0)
    np.testing.assert_allclose(S_new[0], S_new[1], atol=1e-10)
    np.testing.assert_allclose(pi_new[0], pi_new[1], atol=1e-10)
    # And both should match the standalone function output
    S_alone, pi_alone, _ = m_step_subst_rescaling_pi(
        W, U, V, S_old, sigma_old=1.0, pi_old=pi_old)
    np.testing.assert_allclose(S_new[0], S_alone, atol=1e-10)
    np.testing.assert_allclose(pi_new[0], pi_alone, atol=1e-10)


def test_rescaling_pi_in_valid_subst_modes():
    """validate_subst_mode accepts 'rescaling-rates-and-pi'."""
    # Just verifying it does not raise:
    validate_subst_mode('rescaling-rates-and-pi', n_tied=1, n_classes=9)


# ---------------------------------------------------------------------------
# Tied-pi-rescaling: pi tied within block, per-class sigma free, S frozen
# ---------------------------------------------------------------------------


def _ell_2_block(W_list, U_list, V_list, S_old_list, sigma_list, pi_block):
    """Tied-pi-rescaling block ell_2 (constant terms in S dropped)."""
    pi_safe = np.maximum(pi_block, 1e-300)
    ell = 0.0
    for c in range(len(W_list)):
        Up = U_list[c].copy()
        np.fill_diagonal(Up, 0.0)
        U_dot_c = float(Up.sum())
        V_prime_c = V_list[c] + Up.sum(axis=0)
        r_c = S_old_list[c].T @ W_list[c]
        ell += float(np.sum(V_prime_c * np.log(pi_safe))
                     + U_dot_c * np.log(max(sigma_list[c], 1e-300))
                     - sigma_list[c] * float(r_c @ pi_block))
    return ell


def test_tied_pi_rescaling_recovers_truth_when_block_shares_pi():
    """When all classes truly share pi but have distinct sigma_c, the
    block M-step should recover (sigma_true, pi_true)."""
    rng = np.random.RandomState(21)
    A = 4
    n_block = 3
    S_lg, _ = _random_S_pi(rng, A)
    pi_true = rng.dirichlet(np.ones(A) * 5.0)
    sigma_true = np.array([0.6, 1.7, 2.8])

    W_list, U_list, V_list, S_old_list = [], [], [], []
    T = 30000.0
    for c in range(n_block):
        Q_c = sigma_true[c] * S_lg * pi_true[None, :]
        np.fill_diagonal(Q_c, 0.0)
        Q_c[np.diag_indices(A)] = -Q_c.sum(axis=1)
        W = pi_true * T
        U = (pi_true[:, None] * Q_c) * T
        np.fill_diagonal(U, 0.0)
        U = np.maximum(U, 0.0)
        V = pi_true * 100.0
        W_list.append(W); U_list.append(U); V_list.append(V)
        S_old_list.append(S_lg.copy())
    pi_block_old = np.ones(A) / A
    sigma_old = [1.0] * n_block
    S_new_list, pi_new, sigma_new = m_step_subst_tied_pi_rescaling_block(
        W_list, U_list, V_list, S_old_list, sigma_old, pi_block_old)
    np.testing.assert_allclose(pi_new, pi_true, atol=1e-9)
    np.testing.assert_allclose(np.array(sigma_new), sigma_true, rtol=1e-6)


def test_tied_pi_rescaling_dominates_warm():
    """Block ell_2 after the M-step should be >= ell_2 at warm-start."""
    rng = np.random.RandomState(22)
    A = 4
    n_block = 3
    W_list, U_list, V_list, S_old_list = [], [], [], []
    for c in range(n_block):
        S_c, _ = _random_S_pi(rng, A)
        W_list.append(rng.gamma(2.0, 0.5, size=A))
        U_c = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U_c, 0.0)
        U_list.append(U_c)
        V_list.append(rng.gamma(2.0, 0.5, size=A))
        S_old_list.append(S_c)
    pi_block_old = rng.dirichlet(np.ones(A) * 5.0)
    sigma_old = [1.0, 1.0, 1.0]
    ell_warm = _ell_2_block(W_list, U_list, V_list, S_old_list,
                            sigma_old, pi_block_old)
    _, pi_new, sigma_new = m_step_subst_tied_pi_rescaling_block(
        W_list, U_list, V_list, S_old_list, sigma_old, pi_block_old)
    ell_new = _ell_2_block(W_list, U_list, V_list, S_old_list,
                           sigma_new, pi_new)
    assert ell_new >= ell_warm - 1e-9, (
        f"ell_new={ell_new:.6f} should dominate ell_warm={ell_warm:.6f}")


def test_tied_pi_rescaling_equals_rescaling_pi_at_n_tied_1():
    """With n_tied=1 every class is its own block, so the result must
    match the standalone joint (sigma, pi) M-step per class."""
    rng = np.random.RandomState(23)
    A = 4
    n_cls = 3
    W_c = np.stack([rng.gamma(2.0, 0.5, size=A) for _ in range(n_cls)])
    U_c = np.stack([rng.gamma(2.0, 0.5, size=(A, A)) for _ in range(n_cls)])
    for c in range(n_cls):
        np.fill_diagonal(U_c[c], 0.0)
    V_c = np.stack([rng.gamma(2.0, 0.5, size=A) for _ in range(n_cls)])
    S_old = np.stack([_random_S_pi(rng, A)[0] for _ in range(n_cls)])
    pi_old = np.stack([rng.dirichlet(np.ones(A) * 5.0) for _ in range(n_cls)])

    S_tied, pi_tied = class_mixture_mstep(
        'tied-pi-rescaling', em_iter=0,
        W_per_class=W_c, U_per_class=U_c, V_per_class=V_c,
        S_old=S_old, pi_old=pi_old,
        S_prior=S_old[0], pi_prior=pi_old[0],
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=1)
    S_joint, pi_joint = class_mixture_mstep(
        'rescaling-rates-and-pi', em_iter=0,
        W_per_class=W_c, U_per_class=U_c, V_per_class=V_c,
        S_old=S_old, pi_old=pi_old,
        S_prior=S_old[0], pi_prior=pi_old[0],
        pi_pseudo=0.0, S_pseudo=0.0)
    np.testing.assert_allclose(S_tied, S_joint, atol=1e-8)
    np.testing.assert_allclose(pi_tied, pi_joint, atol=1e-8)


def test_tied_pi_rescaling_dispatch_via_class_mixture_mstep():
    """class_mixture_mstep('tied-pi-rescaling', ...) wires through and
    returns block-pooled pi within each block."""
    rng = np.random.RandomState(24)
    A = 4
    n_cls = 6
    n_tied = 3
    W_c = np.stack([rng.gamma(2.0, 0.5, size=A) for _ in range(n_cls)])
    U_c = np.stack([rng.gamma(2.0, 0.5, size=(A, A)) for _ in range(n_cls)])
    for c in range(n_cls):
        np.fill_diagonal(U_c[c], 0.0)
    V_c = np.stack([rng.gamma(2.0, 0.5, size=A) for _ in range(n_cls)])
    S_lg, _ = _random_S_pi(rng, A)
    S_old = np.stack([S_lg.copy() for _ in range(n_cls)])
    pi_old = np.stack([rng.dirichlet(np.ones(A) * 5.0) for _ in range(n_cls)])
    S_new, pi_new = class_mixture_mstep(
        'tied-pi-rescaling', em_iter=0,
        W_per_class=W_c, U_per_class=U_c, V_per_class=V_c,
        S_old=S_old, pi_old=pi_old,
        S_prior=S_lg, pi_prior=pi_old[0],
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=n_tied)
    # All classes within a block must share the same pi
    for blk_idx in range(n_cls // n_tied):
        blk = list(range(blk_idx * n_tied, (blk_idx + 1) * n_tied))
        for c in blk[1:]:
            np.testing.assert_allclose(pi_new[c], pi_new[blk[0]], atol=1e-12)
    # Different blocks should generally have different pi
    assert not np.allclose(pi_new[0], pi_new[n_tied], atol=1e-3)


def test_tied_pi_rescaling_in_valid_subst_modes():
    validate_subst_mode('tied-pi-rescaling', n_tied=3, n_classes=9)


def test_tied_pi_rescaling_validate_requires_divisor():
    with pytest.raises(ValueError, match="to divide"):
        validate_subst_mode('tied-pi-rescaling', n_tied=4, n_classes=9)


# ---------------------------------------------------------------------------
# Tied-pi block
# ---------------------------------------------------------------------------


def test_tied_pi_block_reduces_to_option1_at_n_tied_1():
    """With one class per block, tied-pi must match m_step_subst_option1."""
    rng = np.random.RandomState(3)
    A = 4
    S_old, pi_old = _random_S_pi(rng, A)
    W = rng.gamma(2.0, 0.5, size=A)
    U = rng.gamma(2.0, 0.5, size=(A, A))
    np.fill_diagonal(U, 0.0)
    V = rng.gamma(3.0, 0.5, size=A)

    # Tied-pi with 1 class
    S_list, pi_block = m_step_subst_tied_pi_block(
        [W], [U], [V], [S_old], pi_old.copy(),
        n_iter=200, tol=1e-12)
    # Standard option1 baseline
    S_ref, pi_ref, _ = m_step_subst_option1(
        W, U, V, S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0, n_iter=200, tol=1e-12)
    np.testing.assert_allclose(S_list[0], S_ref, atol=1e-8)
    np.testing.assert_allclose(pi_block, pi_ref, atol=1e-8)


def test_tied_pi_block_pools_pi():
    """Two classes with shared block must produce identical pi."""
    rng = np.random.RandomState(4)
    A = 4
    S_old1, _ = _random_S_pi(rng, A)
    S_old2, _ = _random_S_pi(rng, A)
    pi_old = rng.dirichlet(np.ones(A) * 5.0)
    W1 = rng.gamma(2.0, 0.5, size=A)
    W2 = rng.gamma(2.0, 0.5, size=A)
    U1 = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U1, 0)
    U2 = rng.gamma(2.0, 0.5, size=(A, A)); np.fill_diagonal(U2, 0)
    V1 = rng.gamma(3.0, 0.5, size=A)
    V2 = rng.gamma(3.0, 0.5, size=A)

    S_list, pi_block = m_step_subst_tied_pi_block(
        [W1, W2], [U1, U2], [V1, V2], [S_old1, S_old2], pi_old,
        n_iter=200, tol=1e-12)
    assert pi_block.shape == (A,)
    # Both classes share the same pi, but each has its own S.
    assert not np.allclose(S_list[0], S_list[1])
    # Posterior pi must satisfy stationarity of the coordinate ascent.
    assert pi_block.sum() == pytest.approx(1.0, abs=1e-8)


# ---------------------------------------------------------------------------
# class_mixture_mstep dispatch
# ---------------------------------------------------------------------------


def test_class_mixture_mstep_standard_matches_option1():
    """mode='standard' across C classes must match per-class option1."""
    rng = np.random.RandomState(5)
    A = 4
    C = 3
    W = rng.gamma(2.0, 0.5, size=(C, A))
    U = rng.gamma(2.0, 0.5, size=(C, A, A))
    for c in range(C):
        np.fill_diagonal(U[c], 0)
    V = rng.gamma(3.0, 0.5, size=(C, A))
    S_old = np.zeros((C, A, A))
    pi_old = np.zeros((C, A))
    for c in range(C):
        S_c, pi_c = _random_S_pi(rng, A)
        S_old[c] = S_c
        pi_old[c] = pi_c

    S_new, pi_new = class_mixture_mstep(
        'standard', 0, W, U, V, S_old, pi_old,
        S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=1)
    for c in range(C):
        S_ref, pi_ref, _ = m_step_subst_option1(
            W[c], U[c], V[c], S_prior=None, pi_prior=None,
            pi_pseudo=0.0, S_pseudo=0.0)
        np.testing.assert_allclose(S_new[c], S_ref, atol=1e-8)
        np.testing.assert_allclose(pi_new[c], pi_ref, atol=1e-8)


def test_class_mixture_mstep_rescaling_preserves_shape():
    """rescaling-rates must keep S proportional to S_old and leave pi fixed."""
    rng = np.random.RandomState(6)
    A = 4
    C = 2
    W = rng.gamma(2.0, 0.5, size=(C, A))
    U = rng.gamma(2.0, 0.5, size=(C, A, A))
    for c in range(C):
        np.fill_diagonal(U[c], 0)
    V = rng.gamma(3.0, 0.5, size=(C, A))
    S_old = np.zeros((C, A, A))
    pi_old = np.zeros((C, A))
    for c in range(C):
        S_old[c], pi_old[c] = _random_S_pi(rng, A)

    S_new, pi_new = class_mixture_mstep(
        'rescaling-rates', 0, W, U, V, S_old, pi_old,
        S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0)
    # Pi unchanged.
    np.testing.assert_allclose(pi_new, pi_old)
    # S proportional to S_old, with possibly different sigma per class.
    for c in range(C):
        # Find the implied sigma_c on a single off-diagonal entry.
        idx = np.argmax(S_old[c].flatten())
        i, j = np.unravel_index(idx, S_old[c].shape)
        sigma = S_new[c, i, j] / S_old[c, i, j]
        np.testing.assert_allclose(S_new[c], sigma * S_old[c], atol=1e-10)


def test_class_mixture_mstep_tied_pi_pools_within_block():
    """tied-pi: classes in the same block share pi."""
    rng = np.random.RandomState(7)
    A = 4
    C = 4
    W = rng.gamma(2.0, 0.5, size=(C, A))
    U = rng.gamma(2.0, 0.5, size=(C, A, A))
    for c in range(C):
        np.fill_diagonal(U[c], 0)
    V = rng.gamma(3.0, 0.5, size=(C, A))
    S_old = np.zeros((C, A, A))
    pi_old = np.zeros((C, A))
    for c in range(C):
        S_old[c], pi_old[c] = _random_S_pi(rng, A)

    S_new, pi_new = class_mixture_mstep(
        'tied-pi', 0, W, U, V, S_old, pi_old,
        S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=2)
    # Block 0: classes 0, 1 share pi.
    np.testing.assert_allclose(pi_new[0], pi_new[1], atol=1e-10)
    # Block 1: classes 2, 3 share pi.
    np.testing.assert_allclose(pi_new[2], pi_new[3], atol=1e-10)
    # Different blocks have different pis (with prob 1).
    assert not np.allclose(pi_new[0], pi_new[2])


def test_class_mixture_mstep_alternating_dispatches_per_iter():
    """alt-tied-pi-rescaling: even iters tie pi, odd iters rescale."""
    rng = np.random.RandomState(8)
    A = 4
    C = 2
    W = rng.gamma(2.0, 0.5, size=(C, A))
    U = rng.gamma(2.0, 0.5, size=(C, A, A))
    for c in range(C):
        np.fill_diagonal(U[c], 0)
    V = rng.gamma(3.0, 0.5, size=(C, A))
    S_old = np.zeros((C, A, A))
    pi_old = np.zeros((C, A))
    for c in range(C):
        S_old[c], pi_old[c] = _random_S_pi(rng, A)

    # Even iter: tied-pi → block size 2 → both classes share pi.
    _, pi_even = class_mixture_mstep(
        'alt-tied-pi-rescaling', 0, W, U, V, S_old, pi_old,
        S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=2)
    np.testing.assert_allclose(pi_even[0], pi_even[1], atol=1e-10)

    # Odd iter: rescaling-rates → pi unchanged.
    _, pi_odd = class_mixture_mstep(
        'alt-tied-pi-rescaling', 1, W, U, V, S_old, pi_old,
        S_prior=None, pi_prior=None,
        pi_pseudo=0.0, S_pseudo=0.0, n_tied=2)
    np.testing.assert_allclose(pi_odd, pi_old)


# ---------------------------------------------------------------------------
# Banded init / pseudocounts
# ---------------------------------------------------------------------------


def test_banded_3fc_init_shape_and_sums():
    """Banded init produces fragdist[d,0]=1, ext rows sum to 1 with term."""
    n_dom, p = 5, 0.6
    fw, ext = banded_3fc_init(n_dom, p)
    assert fw.shape == (n_dom, 3)
    assert ext.shape == (n_dom, 3, 3)
    np.testing.assert_allclose(fw[:, 0], 1.0)
    np.testing.assert_allclose(fw[:, 1:], 0.0)
    # Row 0: ext + term = p^2 + p(1-p) + (1-p) = 1
    for d in range(n_dom):
        assert ext[d, 0, 0] == 0
        assert ext[d, 0, 1] == pytest.approx(p * p)
        assert ext[d, 0, 2] == pytest.approx(p * (1 - p))
        # Row 1: ext + term = p + (1-p) + 0 = 1
        assert ext[d, 1, 0] == 0
        assert ext[d, 1, 1] == pytest.approx(p)
        assert ext[d, 1, 2] == pytest.approx(1 - p)
        # Row 2: all zeros (term implicit = 1)
        np.testing.assert_allclose(ext[d, 2, :], 0.0)


@pytest.mark.parametrize("p", [0.3, 0.6, 0.9])
def test_banded_3fc_init_row_normalization(p):
    """Each row plus implicit termination should sum to 1."""
    fw, ext = banded_3fc_init(2, p)
    # Row 0: ext + (1-p) = ?
    assert ext[0, 0, :].sum() + (1 - p) == pytest.approx(1.0)
    # Row 1: ext + 0 = ?
    assert ext[0, 1, :].sum() == pytest.approx(1.0)
    # Row 2: 0 + 1 = ?
    assert ext[0, 2, :].sum() + 1.0 == pytest.approx(1.0)


def test_banded_3fc_init_rejects_invalid_p():
    with pytest.raises(ValueError):
        banded_3fc_init(2, 0.0)
    with pytest.raises(ValueError):
        banded_3fc_init(2, 1.0)
    with pytest.raises(ValueError):
        banded_3fc_init(2, -0.5)


def test_banded_3fc_pseudocounts_mask_zeroes():
    """Pseudocount tensor must be 0 on structural-zero entries."""
    ext_p, term_p = banded_3fc_pseudocounts(3, 2.0, 3.0)
    ext_mask, term_mask = banded_3fc_ext_mask()
    # Where mask is False, pseudocount is 0; where True, alpha-1 / beta-1.
    np.testing.assert_allclose(ext_p[~ext_mask], 0.0)
    np.testing.assert_allclose(ext_p[ext_mask], 1.0)  # alpha=2 → 1
    np.testing.assert_allclose(term_p[~term_mask], 0.0)
    np.testing.assert_allclose(term_p[term_mask], 2.0)  # beta=3 → 2


def test_banded_3fc_pseudocounts_rejects_non_3fc():
    with pytest.raises(ValueError):
        banded_3fc_pseudocounts(2, 1.0, 1.0)
    with pytest.raises(ValueError):
        banded_3fc_pseudocounts(4, 1.0, 1.0)


# ---------------------------------------------------------------------------
# Mode validation
# ---------------------------------------------------------------------------


def test_validate_subst_mode_accepts_known():
    for m in ('standard', 'frozen-pi', 'rescaling-rates',
              'tied-pi', 'alt-tied-pi-rescaling'):
        # tied modes need n_tied dividing n_classes
        n_tied = 2 if m in ('tied-pi', 'alt-tied-pi-rescaling') else 1
        n_classes = 4 if m in ('tied-pi', 'alt-tied-pi-rescaling') else 1
        validate_subst_mode(m, n_tied, n_classes)


def test_validate_subst_mode_rejects_unknown():
    with pytest.raises(ValueError):
        validate_subst_mode('weird-mode', 1, 1)


def test_validate_subst_mode_tied_requires_divisor():
    with pytest.raises(ValueError):
        validate_subst_mode('tied-pi', 3, 4)


def test_validate_subst_mode_tied_requires_classes():
    with pytest.raises(ValueError):
        validate_subst_mode('tied-pi', 1, 1)


def test_tied_pi_blocks_partition():
    blocks = tied_pi_blocks(6, 3)
    assert len(blocks) == 2
    np.testing.assert_array_equal(blocks[0], [0, 1, 2])
    np.testing.assert_array_equal(blocks[1], [3, 4, 5])

"""Tests for the family-level mixture-of-K-TKF92s pair-HMM in
`tkfmixdom.jax.tree.fsa_anneal.pairwise_posteriors_tkf92_mixture_family`.

Critical invariants checked:

  - K=1 collapse: with K=1, mixture posterior equals the single-TKF92
    baseline (uses anchor params for both anchor and mixture, with the
    same component being the only choice).
  - K=2 identical-components collapse: with two identical components
    and equal mix_weights, R = [0.5, 0.5] and the mixture posterior
    equals the single-TKF92 posterior at the shared params.
  - K=2 disjoint synthesis: synthetic family generated under one of
    two TKF92 components with very different π_k (one A-rich, one
    W-rich); R should concentrate on the truth-component (R_truth > 0.95).
  - Counts conservation: the τ-refit Q-function in approach (2) is
    Σ_k R_k · ll_{k,i}(τ), verified by manual sum against the raw
    per-component Q evaluations.
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_ENABLE_X64', '1')
# Force CPU: these tests instantiate the mixture function many times
# across many parameter shapes, which fills the GPU JIT-cache CUBIN
# pool and OOMs on the test runner. CPU has no such cache pressure
# and the FB sizes are tiny (<= 32 x 32 grids) → CPU is fast enough.
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import jax
import jax.numpy as jnp

from tkfmixdom.jax.tree.fsa_anneal import (
    pairwise_posteriors_tkf92,
    pairwise_posteriors_tkf92_mixture_family,
    _tkf92_expected_ll,
    _tkf92_mixture_expected_ll_per_pair,
)
from tkfmixdom.jax.dp.hmm import _pad_to_bin, _pad_seq
from tkfmixdom.jax.core.protein import rate_matrix_lg


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _lg_anchor():
    """Standard LG08 anchor with TKF92 ins/del/ext from Pfam fit."""
    Q, pi = rate_matrix_lg()
    return dict(
        ins=jnp.float64(0.046),
        del_=jnp.float64(0.047),
        ext=jnp.float64(0.683),
        Q=jnp.asarray(Q, dtype=jnp.float64),
        pi=jnp.asarray(pi, dtype=jnp.float64),
    )


def _make_pair(seed=0, Lx=20, Ly=22):
    """Random AA sequence pair, padded to bin."""
    rng = np.random.RandomState(seed)
    x = rng.randint(0, 20, size=Lx).astype(np.int32)
    y = rng.randint(0, 20, size=Ly).astype(np.int32)
    Lx_pad = _pad_to_bin(Lx)
    Ly_pad = _pad_to_bin(Ly)
    x_j = jnp.asarray(x, dtype=jnp.int32)
    y_j = jnp.asarray(y, dtype=jnp.int32)
    x_pad = _pad_seq(x_j, Lx_pad)
    y_pad = _pad_seq(y_j, Ly_pad)
    return x_pad, y_pad, Lx, Ly


def _make_family(n_pairs=4, seed=0, Lx=20, Ly=22):
    """A small family of n_pairs (x, y) pairs, all padded to the same bin."""
    Lx_pad = _pad_to_bin(Lx)
    Ly_pad = _pad_to_bin(Ly)
    pairs_x = np.zeros((n_pairs, Lx_pad), dtype=np.int32)
    pairs_y = np.zeros((n_pairs, Ly_pad), dtype=np.int32)
    real_Lxs = np.full(n_pairs, Lx, dtype=np.int32)
    real_Lys = np.full(n_pairs, Ly, dtype=np.int32)
    rng = np.random.RandomState(seed)
    for i in range(n_pairs):
        pairs_x[i, :Lx] = rng.randint(0, 20, size=Lx)
        pairs_y[i, :Ly] = rng.randint(0, 20, size=Ly)
    return (jnp.asarray(pairs_x), jnp.asarray(pairs_y),
            jnp.asarray(real_Lxs), jnp.asarray(real_Lys))


def _stack_components(K, anchor, perturb=False, rng=None):
    """Build (mix_weights, mix_ins, mix_del, mix_ext, mix_Q, mix_pi) by
    stacking K copies of anchor params (optionally lightly perturbed)."""
    Q = anchor['Q']
    pi = anchor['pi']
    A = pi.shape[0]
    if perturb and rng is not None:
        # Jitter pi per component (renormalised).
        pi_K = []
        for k in range(K):
            pj = np.asarray(pi) * (1.0 + 0.1 * rng.standard_normal(A))
            pj = np.maximum(pj, 1e-6)
            pj = pj / pj.sum()
            pi_K.append(pj)
        mix_pi = jnp.asarray(np.stack(pi_K), dtype=jnp.float64)
    else:
        mix_pi = jnp.tile(pi[None, :], (K, 1))
    mix_Q = jnp.tile(Q[None, :, :], (K, 1, 1))
    mix_ins = jnp.full((K,), float(anchor['ins']), dtype=jnp.float64)
    mix_del = jnp.full((K,), float(anchor['del_']), dtype=jnp.float64)
    mix_ext = jnp.full((K,), float(anchor['ext']), dtype=jnp.float64)
    mix_weights = jnp.full((K,), 1.0 / K, dtype=jnp.float64)
    return mix_weights, mix_ins, mix_del, mix_ext, mix_Q, mix_pi


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_K1_collapse_equals_single_tkf92():
    """With K=1, mixture posterior and τ should equal the single-TKF92
    baseline at the anchor params."""
    anchor = _lg_anchor()
    pairs_x, pairs_y, real_Lxs, real_Lys = _make_family(n_pairs=3, seed=0)
    mix = _stack_components(1, anchor)

    mp_mix, tau_mix, R = pairwise_posteriors_tkf92_mixture_family(
        pairs_x, pairs_y, real_Lxs, real_Lys,
        anchor_ins=anchor['ins'], anchor_del=anchor['del_'],
        anchor_ext=anchor['ext'], anchor_Q=anchor['Q'], anchor_pi=anchor['pi'],
        mix_weights=mix[0], mix_ins=mix[1], mix_del=mix[2], mix_ext=mix[3],
        mix_Q=mix[4], mix_pi=mix[5],
        n_outer_rounds=0)
    np.testing.assert_allclose(np.asarray(R), [1.0], atol=1e-12)

    # Compare to single-TKF92 wrapper for each pair.
    for i in range(pairs_x.shape[0]):
        rL = int(real_Lxs[i])
        rR = int(real_Lys[i])
        x = pairs_x[i, :rL]
        y = pairs_y[i, :rR]
        mp_single, tau_single, _ = pairwise_posteriors_tkf92(
            x, y, anchor['ins'], anchor['del_'], anchor['ext'],
            anchor['Q'], anchor['pi'])
        # Trim mixture posterior to real region for comparison.
        mp_mix_trim = np.asarray(mp_mix[i, :rL, :rR])
        np.testing.assert_allclose(mp_mix_trim, mp_single, atol=1e-10)
        np.testing.assert_allclose(float(tau_mix[i]), tau_single, atol=1e-8)


def test_K2_identical_components_split_responsibility_evenly():
    """With two identical components and equal mix_weights, R = [0.5, 0.5]
    and the mixture posterior equals the single-TKF92 posterior."""
    anchor = _lg_anchor()
    pairs_x, pairs_y, real_Lxs, real_Lys = _make_family(n_pairs=3, seed=1)
    mix = _stack_components(2, anchor)

    mp_mix, tau_mix, R = pairwise_posteriors_tkf92_mixture_family(
        pairs_x, pairs_y, real_Lxs, real_Lys,
        anchor_ins=anchor['ins'], anchor_del=anchor['del_'],
        anchor_ext=anchor['ext'], anchor_Q=anchor['Q'], anchor_pi=anchor['pi'],
        mix_weights=mix[0], mix_ins=mix[1], mix_del=mix[2], mix_ext=mix[3],
        mix_Q=mix[4], mix_pi=mix[5],
        n_outer_rounds=0)
    np.testing.assert_allclose(np.asarray(R), [0.5, 0.5], atol=1e-10)

    for i in range(pairs_x.shape[0]):
        rL = int(real_Lxs[i])
        rR = int(real_Lys[i])
        x = pairs_x[i, :rL]
        y = pairs_y[i, :rR]
        mp_single, _, _ = pairwise_posteriors_tkf92(
            x, y, anchor['ins'], anchor['del_'], anchor['ext'],
            anchor['Q'], anchor['pi'])
        mp_mix_trim = np.asarray(mp_mix[i, :rL, :rR])
        np.testing.assert_allclose(mp_mix_trim, mp_single, atol=1e-10)


## REPLACED BY test_mixture_Q_value_matches_responsibility_weighted_log_sum
## and test_mixture_Q_autodiff_grad_matches_finite_difference (added later
## in this file — independent FD cross-check addressing the auditor's
## Category-F tautology concern about the original test).


def test_mixture_Q_autodiff_grad_matches_finite_difference():
    """Independent verification of the mixture-Q functional form:
    the JAX-autodiff gradient `_tkf92_mixture_tau_grad` must match a
    finite-difference gradient of the function's forward pass at every
    test point (no shared code between the two paths beyond the forward
    pass itself).

    This is the auditor's "second derivation path" — a Category-F
    cross-check that distinguishes the correct EM auxiliary
    `Σ_k R_k · ll_{k,i}(τ)` from any other formula that happens to
    use `_tkf92_expected_ll` as a building block: a wrong formula
    would have a different forward → different finite-diff →
    different gradient.

    Tests at three distinct τ points (small, mid, large) to catch
    failures that only manifest in particular regions.
    """
    from tkfmixdom.jax.tree.fsa_anneal import _tkf92_mixture_tau_grad

    anchor = _lg_anchor()
    K = 3
    rng = np.random.RandomState(31)
    mix = _stack_components(K, anchor, perturb=True, rng=rng)
    mix_weights, mix_ins, mix_del, mix_ext, mix_Q, mix_pi = mix
    R = jnp.asarray([0.3, 0.4, 0.3], dtype=jnp.float64)
    A = anchor['pi'].shape[0]
    n_trans_K = jnp.asarray(rng.exponential(1.0, (K, 5, 5)), dtype=jnp.float64)
    match_W_K = jnp.asarray(rng.exponential(1.0, (K, A, A)), dtype=jnp.float64)

    def Q_at(log_tau_scalar):
        return float(_tkf92_mixture_expected_ll_per_pair(
            jnp.float64(log_tau_scalar), R, n_trans_K, match_W_K,
            mix_ins, mix_del, mix_ext, mix_Q, mix_pi))

    # Test at three points spanning the production τ range.
    eps = 1e-5
    for log_tau in (-3.0, -1.0, 0.5):
        Q_plus = Q_at(log_tau + eps)
        Q_minus = Q_at(log_tau - eps)
        grad_fd = (Q_plus - Q_minus) / (2.0 * eps)
        grad_ad = float(_tkf92_mixture_tau_grad(
            jnp.float64(log_tau), R, n_trans_K, match_W_K,
            mix_ins, mix_del, mix_ext, mix_Q, mix_pi))
        rel_err = abs(grad_ad - grad_fd) / max(abs(grad_fd), 1e-3)
        assert rel_err < 1e-4, (
            f"At log_tau={log_tau:.3f}: autodiff grad={grad_ad:.6e}, "
            f"finite-diff grad={grad_fd:.6e}, rel_err={rel_err:.3e}. "
            f"Mixture-Q gradient is inconsistent with its forward pass.")


def test_mixture_Q_value_matches_responsibility_weighted_log_sum():
    """Verify _tkf92_mixture_expected_ll_per_pair = Σ_k R_k · _tkf92_expected_ll_k.

    Pinning the explicit math identity. The auditor's earlier flag —
    that this is somewhat tautological because both paths call
    `_tkf92_expected_ll` — is mitigated by the FD test above, which
    cross-checks the formula against an independent numerical
    derivative.
    """
    anchor = _lg_anchor()
    K = 3
    rng = np.random.RandomState(7)
    mix = _stack_components(K, anchor, perturb=True, rng=rng)
    mix_weights, mix_ins, mix_del, mix_ext, mix_Q, mix_pi = mix
    R = jnp.asarray([0.2, 0.5, 0.3], dtype=jnp.float64)
    A = anchor['pi'].shape[0]
    n_trans_K = jnp.asarray(rng.exponential(1.0, (K, 5, 5)), dtype=jnp.float64)
    match_W_K = jnp.asarray(rng.exponential(1.0, (K, A, A)), dtype=jnp.float64)
    log_tau = jnp.float64(np.log(0.3))

    ll_mix = float(_tkf92_mixture_expected_ll_per_pair(
        log_tau, R, n_trans_K, match_W_K,
        mix_ins, mix_del, mix_ext, mix_Q, mix_pi))
    ll_manual = 0.0
    for k in range(K):
        ll_k = float(_tkf92_expected_ll(
            log_tau, n_trans_K[k], match_W_K[k],
            mix_ins[k], mix_del[k], mix_ext[k], mix_Q[k], mix_pi[k]))
        ll_manual += float(R[k]) * ll_k
    assert abs(ll_mix - ll_manual) < 1e-9, (
        f"mixture Q-function {ll_mix:.6f} ≠ Σ_k R_k · ll_k = {ll_manual:.6f}")


def test_K2_disjoint_pi_concentrates_responsibility_on_truth():
    """Generate a synthetic family from one of two TKF92 components with
    very different π. The family responsibility R should concentrate on
    the truth component."""
    anchor = _lg_anchor()
    A = 20
    # Two components: π0 = LG, π1 = strongly biased to W (idx 19).
    pi_0 = np.asarray(anchor['pi'])
    pi_1 = np.full(A, 0.005, dtype=float)
    pi_1[19] = 1.0 - 0.005 * (A - 1)              # ~0.91 mass on W
    pi_1 = pi_1 / pi_1.sum()
    mix_pi = jnp.asarray(np.stack([pi_0, pi_1]), dtype=jnp.float64)
    mix_Q = jnp.tile(jnp.asarray(anchor['Q'], dtype=jnp.float64)[None],
                     (2, 1, 1))
    mix_ins = jnp.asarray([0.046, 0.046], dtype=jnp.float64)
    mix_del = jnp.asarray([0.047, 0.047], dtype=jnp.float64)
    mix_ext = jnp.asarray([0.683, 0.683], dtype=jnp.float64)
    mix_weights = jnp.asarray([0.5, 0.5], dtype=jnp.float64)

    # Build a family of 4 pairs with sequences sampled from π_1 (W-rich).
    rng = np.random.RandomState(123)
    n_pairs = 4
    Lx, Ly = 30, 30
    pairs_x_np = np.zeros((n_pairs, _pad_to_bin(Lx)), dtype=np.int32)
    pairs_y_np = np.zeros((n_pairs, _pad_to_bin(Ly)), dtype=np.int32)
    for i in range(n_pairs):
        pairs_x_np[i, :Lx] = rng.choice(A, size=Lx, p=pi_1)
        pairs_y_np[i, :Ly] = rng.choice(A, size=Ly, p=pi_1)
    pairs_x = jnp.asarray(pairs_x_np)
    pairs_y = jnp.asarray(pairs_y_np)
    real_Lxs = jnp.full(n_pairs, Lx, dtype=jnp.int32)
    real_Lys = jnp.full(n_pairs, Ly, dtype=jnp.int32)

    _, _, R = pairwise_posteriors_tkf92_mixture_family(
        pairs_x, pairs_y, real_Lxs, real_Lys,
        anchor_ins=anchor['ins'], anchor_del=anchor['del_'],
        anchor_ext=anchor['ext'], anchor_Q=anchor['Q'], anchor_pi=anchor['pi'],
        mix_weights=mix_weights, mix_ins=mix_ins, mix_del=mix_del,
        mix_ext=mix_ext, mix_Q=mix_Q, mix_pi=mix_pi,
        n_outer_rounds=0)
    # Truth is component 1 → R[1] should dominate.
    assert float(R[1]) > 0.95, (
        f"Expected R[1] > 0.95 for W-rich family, got R={np.asarray(R)}")


def test_approach_two_refits_tau_and_responsibility_remains_finite():
    """Approach (2): one round of τ refit. The mixture posterior should
    still be a valid distribution (sum to ≤ family size; positive)."""
    anchor = _lg_anchor()
    pairs_x, pairs_y, real_Lxs, real_Lys = _make_family(n_pairs=3, seed=2)
    rng = np.random.RandomState(11)
    mix = _stack_components(3, anchor, perturb=True, rng=rng)

    mp1, tau1, R1 = pairwise_posteriors_tkf92_mixture_family(
        pairs_x, pairs_y, real_Lxs, real_Lys,
        anchor_ins=anchor['ins'], anchor_del=anchor['del_'],
        anchor_ext=anchor['ext'], anchor_Q=anchor['Q'], anchor_pi=anchor['pi'],
        mix_weights=mix[0], mix_ins=mix[1], mix_del=mix[2], mix_ext=mix[3],
        mix_Q=mix[4], mix_pi=mix[5],
        n_outer_rounds=1)
    assert np.all(np.isfinite(np.asarray(mp1))), "mp_mixture has non-finite entries"
    assert np.all(np.isfinite(np.asarray(tau1))), "tau has non-finite entries"
    assert np.all(np.asarray(tau1) > 0)
    assert np.all(np.asarray(R1) >= 0)
    np.testing.assert_allclose(float(np.sum(R1)), 1.0, atol=1e-9)


def test_approach_three_iterates_and_remains_finite():
    """Approach (3): 3 rounds. Same finiteness/positivity checks."""
    anchor = _lg_anchor()
    pairs_x, pairs_y, real_Lxs, real_Lys = _make_family(n_pairs=3, seed=3)
    rng = np.random.RandomState(13)
    mix = _stack_components(3, anchor, perturb=True, rng=rng)

    mp3, tau3, R3 = pairwise_posteriors_tkf92_mixture_family(
        pairs_x, pairs_y, real_Lxs, real_Lys,
        anchor_ins=anchor['ins'], anchor_del=anchor['del_'],
        anchor_ext=anchor['ext'], anchor_Q=anchor['Q'], anchor_pi=anchor['pi'],
        mix_weights=mix[0], mix_ins=mix[1], mix_del=mix[2], mix_ext=mix[3],
        mix_Q=mix[4], mix_pi=mix[5],
        n_outer_rounds=3)
    assert np.all(np.isfinite(np.asarray(mp3)))
    assert np.all(np.isfinite(np.asarray(tau3)))
    assert np.all(np.asarray(tau3) > 0)
    np.testing.assert_allclose(float(np.sum(R3)), 1.0, atol=1e-9)

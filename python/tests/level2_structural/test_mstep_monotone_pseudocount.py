"""M-step monotonicity at fixed posterior pseudocounts α̃.

Verifies Claim 4 from the math-verifier review
(see 2026-04-21 refactor notes): at fixed α̃, the closed-form M-step
returns θ_new = argmax_θ J(θ | α̃), so J(θ_new | α̃) ≥ J(θ_old | α̃) for any
θ_old in the relevant parameter space.

This is a unit test of M-step correctness, independent of the SVB EMA
machinery. Failure here indicates a bug in ``m_step_indel_quadratic``
(BDI) or in the Dirichlet MAP formula — not an SVI variance issue.

Math reference: tkf/svb-convergence.tex eq:pseudocount-mstep and
tkf/tkf.tex eq:kappa-quadratic.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tkfmixdom.jax.core.bdi import m_step_indel_quadratic
from tkfmixdom.jax.train.pseudocounts import (
    log_J_dirichlet, log_J_gamma_pair,
)


# ---------------------------------------------------------------------------
# Dirichlet-multinomial M-step
# ---------------------------------------------------------------------------

def _dirichlet_map(alpha_tilde: np.ndarray) -> np.ndarray:
    """θ_i ∝ (α̃_i − 1)_+, matches SimplexSuffStats.to_params_from_pseudocount."""
    unnorm = np.maximum(alpha_tilde - 1.0, 0.0)
    s = unnorm.sum()
    K = alpha_tilde.shape[0]
    return unnorm / s if s > 1e-30 else np.ones(K) / K


@pytest.mark.parametrize("seed", range(10))
def test_dirichlet_mstep_argmax_at_fixed_pseudocount(seed):
    """For random valid α̃ > 1 (all entries, so the MAP is interior),
    the Dirichlet MAP beats any other simplex vector in J(θ|α̃)."""
    rng = np.random.default_rng(seed)
    K = rng.integers(3, 10)
    # Enforce α̃_i > 1 so the MAP is interior and unique
    alpha_tilde = rng.uniform(1.5, 20.0, size=K)
    theta_new = _dirichlet_map(alpha_tilde)

    # J at MAP:
    J_new = log_J_dirichlet(alpha_tilde, theta_new)
    # J at a bunch of random competitors:
    for _ in range(50):
        theta_old = rng.dirichlet(np.ones(K))
        J_old = log_J_dirichlet(alpha_tilde, theta_old)
        assert J_new >= J_old - 1e-10, (
            f"K={K}, α̃={alpha_tilde}: J(θ_new)={J_new} < J(θ_old)={J_old}")


@pytest.mark.parametrize("seed", range(5))
def test_dirichlet_mstep_strict_improvement_from_uniform(seed):
    """Dirichlet MAP strictly improves J over the uniform θ_0 = 1/K
    (when α̃ is not symmetric)."""
    rng = np.random.default_rng(seed + 100)
    K = rng.integers(3, 10)
    alpha_tilde = rng.uniform(1.5, 10.0, size=K)
    theta_map = _dirichlet_map(alpha_tilde)
    theta_unif = np.ones(K) / K
    J_map = log_J_dirichlet(alpha_tilde, theta_map)
    J_unif = log_J_dirichlet(alpha_tilde, theta_unif)
    # Gap should be > 0 unless α̃ happens to be symmetric
    if not np.allclose(alpha_tilde, alpha_tilde.mean()):
        assert J_map > J_unif + 1e-8, (
            f"K={K}, α̃={alpha_tilde}: J_map={J_map}, J_unif={J_unif}")


# ---------------------------------------------------------------------------
# BDI joint M-step (quadratic in κ)
# ---------------------------------------------------------------------------

def _bdi_map_from_pseudocount(alpha_B, alpha_D, alpha_S, L, M, T):
    """Call m_step_indel_quadratic with pseudocount inputs and zero
    auxiliary priors, so it returns the argmax of J(λ, μ | α̃)."""
    # m_step_indel_quadratic internally computes:
    #   B_aug = B_input + prior_alpha_lam - 1
    # If we want B_aug = α̃_B - 1 then B_input + prior_alpha_lam = α̃_B.
    # Passing (B_input=α̃_B − 1, prior_alpha_lam=1) satisfies this and also
    # keeps the internal arithmetic in the numerically well-behaved regime.
    return m_step_indel_quadratic(
        alpha_B - 1.0, alpha_D - 1.0, alpha_S,
        L=L, M=M, T=T,
        prior_alpha_lam=1.0, prior_alpha_mu=1.0, prior_beta=0.0)


@pytest.mark.parametrize("seed", range(20))
def test_bdi_mstep_argmax_at_fixed_pseudocount(seed):
    """The quadratic M-step in ``m_step_indel_quadratic`` returns
    argmax_{λ,μ} J(λ, μ | α̃) for interior α̃ with realistic magnitudes.

    Checked against a local-search adversary: perturb (λ_new, μ_new)
    and verify no perturbation yields higher J."""
    rng = np.random.default_rng(seed + 1000)
    # Sample a realistic α̃ roughly matching d3f1c10 per-domain scale
    alpha_B = float(rng.uniform(5e3, 5e6))
    alpha_D = float(rng.uniform(5e3, 5e6))
    alpha_S = float(rng.uniform(1e5, 1e8))
    L = float(rng.uniform(0, 5e6))
    M = float(rng.uniform(1, 1e5))
    T = float(rng.uniform(0.1, 10.0))

    lam_new, mu_new = _bdi_map_from_pseudocount(
        alpha_B, alpha_D, alpha_S, L, M, T)

    # λ < μ invariant
    assert 0 < lam_new < mu_new, (lam_new, mu_new)

    J_new = log_J_gamma_pair(alpha_B, alpha_D, alpha_S, L, M, T,
                             lam_new, mu_new)
    assert math.isfinite(J_new), f"J=NaN/Inf at seed {seed}"

    # Adversarial local perturbations:
    for _ in range(80):
        # Perturb on log-scale to stay positive
        d_log_lam = rng.normal(0, 0.2)
        d_log_mu = rng.normal(0, 0.2)
        lam_pert = lam_new * math.exp(d_log_lam)
        mu_pert = max(mu_new * math.exp(d_log_mu), lam_pert + 1e-12)
        J_pert = log_J_gamma_pair(alpha_B, alpha_D, alpha_S, L, M, T,
                                  lam_pert, mu_pert)
        assert J_new >= J_pert - 1e-6 * abs(J_new), (
            f"seed={seed}: perturbation (λ,μ)={(lam_pert, mu_pert)} → "
            f"J_pert={J_pert} > J_new={J_new} at MAP (λ,μ)={(lam_new, mu_new)}")


def test_bdi_mstep_recovers_decoupled_limit():
    """When L = M = 0 (no geometric length prior), the joint M-step
    reduces to the decoupled Gamma MAPs:
        λ̂ = (α̃_B − 1) / (α̃_S + T)
        μ̂ = (α̃_D − 1) / α̃_S
    (tkf/lhopital-limits.tex, eq:ES-formula comment)."""
    alpha_B, alpha_D, alpha_S = 100.0, 150.0, 1000.0
    L, M, T = 0.0, 0.0, 0.5
    lam_new, mu_new = _bdi_map_from_pseudocount(
        alpha_B, alpha_D, alpha_S, L, M, T)

    expected_lam = (alpha_B - 1.0) / (alpha_S + T)
    expected_mu = (alpha_D - 1.0) / alpha_S
    # m_step_indel_quadratic enforces μ > λ by bumping μ; since the
    # decoupled answer already has μ > λ here, no bump occurs.
    assert expected_mu > expected_lam
    # The quadratic branch takes the smaller root of the κ polynomial;
    # the decoupled limit has a specific sign structure that lets it
    # match to 3 sig figs.
    assert abs(lam_new - expected_lam) / expected_lam < 1e-3, (
        lam_new, expected_lam)
    assert abs(mu_new - expected_mu) / expected_mu < 1e-3, (
        mu_new, expected_mu)


def test_bdi_mstep_monotone_improvement_from_arbitrary_start():
    """From any positive (λ_0, μ_0) with λ_0 < μ_0, applying one M-step
    at fixed α̃ produces (λ_new, μ_new) with J_new ≥ J_0."""
    rng = np.random.default_rng(42)
    alpha_B, alpha_D, alpha_S = 1e5, 1.5e5, 1e6
    L, M, T = 5e4, 1e3, 1.0

    lam_new, mu_new = _bdi_map_from_pseudocount(
        alpha_B, alpha_D, alpha_S, L, M, T)
    J_new = log_J_gamma_pair(alpha_B, alpha_D, alpha_S, L, M, T,
                             lam_new, mu_new)

    # 20 random starting points
    for _ in range(20):
        lam_old = rng.uniform(1e-3, 0.5)
        mu_old = max(lam_old + rng.uniform(1e-3, 0.5), lam_old + 1e-10)
        J_old = log_J_gamma_pair(alpha_B, alpha_D, alpha_S, L, M, T,
                                 lam_old, mu_old)
        assert J_new >= J_old - 1e-6, (
            f"starting (λ,μ)={(lam_old,mu_old)}: J_old={J_old} > J_new={J_new}")

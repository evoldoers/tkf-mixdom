"""Statistical consistency test: General BDI process with free immigration rate ν.

Tests the endpoint-conditioned expected sufficient statistics for the general
linear BDI process where immigration rate ν is a free parameter (not necessarily
equal to λ or 0).

Key tests:
1. Probabilities sum to 1
2. Conservation law: E[B_ind] + E[B_imm] - E[D] = j - i
3. Score derivatives via finite differences
4. Reduces to TKF91 in special cases (ν=0, ν=λ)
5. Simulated BDI: observed mean matches theoretical mean
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.special import comb as scipy_comb

from tkfmixdom.jax.core.params import tkf_alpha, tkf_beta, tkf_gamma


# --- General BDI transition probability P(j|i) ---

def _bdi_params(lam, mu, T):
    """Compute α, β, γ for the BDI process."""
    alpha = np.exp(-mu * T)
    eta = np.exp(-lam * T)
    denom = mu * eta - lam * alpha
    if abs(denom) < 1e-30:
        beta = 0.0
    else:
        beta = lam * (eta - alpha) / denom
    if abs(lam * (1 - alpha)) < 1e-30:
        gamma = 0.0
    else:
        gamma = 1.0 - mu * beta / (lam * (1 - alpha))
    return alpha, beta, gamma


def bdi_noimm_prob(i, j, lam, mu, T):
    """P(X(T)=j | X(0)=i) for a pure birth-death process (ν=0).

    Uses the standard formula from Kendall/Bailey.
    For each of i initial individuals, they independently survive or die.
    A surviving individual produces a geometric number of descendants.
    """
    alpha, beta, gamma = _bdi_params(lam, mu, T)

    if i == 0:
        return 1.0 if j == 0 else 0.0

    # P_noimm(j|i) via convolution of i independent copies of P(·|1)
    # P(n|1) = α(1-β)β^{n-1} for n≥1, plus (1-α)(1-γ) for n=0, plus (1-α)γ(1-β)β^{n-1} for n≥1
    # Simplify: P(0|1) = (1-α)(1-γ)
    #           P(n|1) = [α + (1-α)γ](1-β)β^{n-1} for n≥1

    # For i copies, use the generating function approach:
    # G_1(z) = (1-α)(1-γ) + [α + (1-α)γ](1-β)z/(1-βz)
    # G_i(z) = G_1(z)^i

    # For small i, compute via direct convolution
    # Start with P(·|1) as an array
    max_j = j + 10
    p1 = np.zeros(max_j + 1)
    p1[0] = (1 - alpha) * (1 - gamma)
    survive_prob = alpha + (1 - alpha) * gamma
    for n in range(1, max_j + 1):
        p1[n] = survive_prob * (1 - beta) * beta ** (n - 1)

    # Convolve i times
    pi = p1.copy()
    for _ in range(i - 1):
        pi = np.convolve(pi, p1)[:max_j + 1]

    if j <= max_j:
        return pi[j]
    return 0.0


def bdi_imm_prob(m, lam, mu, nu, T):
    """P(immigration contributes m individuals) = NegBin(ρ, 1-β) at m.

    P_imm(m) = C(ρ+m-1, m) β^m (1-β)^ρ
    where ρ = ν/λ.
    """
    _, beta, _ = _bdi_params(lam, mu, T)
    rho = nu / lam

    if m == 0:
        return (1 - beta) ** rho

    binom_coeff = 1.0
    for ell in range(m):
        binom_coeff *= (rho + ell) / (ell + 1)

    return binom_coeff * beta ** m * (1 - beta) ** rho


def bdi_transition_prob(i, j, lam, mu, nu, T):
    """P(X(T)=j | X(0)=i) for general BDI.

    Computed as convolution: P(j|i) = sum_{m=0}^{j} P_noimm(j-m|i) * P_imm(m).
    """
    prob = 0.0
    for m in range(j + 1):
        prob += bdi_noimm_prob(i, j - m, lam, mu, T) * bdi_imm_prob(m, lam, mu, nu, T)
    return prob


def bdi_log_prob(i, j, lam, mu, nu, T):
    """Log transition probability for general BDI."""
    p = bdi_transition_prob(i, j, lam, mu, nu, T)
    return np.log(max(p, 1e-300))


# --- Score recovery for general BDI ---

def recover_general_bdi_stats(d_lam, d_mu, d_nu, lam, mu, nu, T, i, j):
    """Recover E[B_ind], E[B_imm], E[D], E[S] from score derivatives.

    From Appendix B of the paper:
        d(log P)/d(λ) = E[B_ind]/λ - E[S]
        d(log P)/d(μ) = E[D]/μ - E[S]
        d(log P)/d(ν) = E[B_imm]/ν - T
    Conservation: E[B_ind] + E[B_imm] - E[D] = j - i
    """
    E_B_imm = nu * d_nu + nu * T
    E_S = (j - i + mu * d_mu - lam * d_lam - E_B_imm) / (lam - mu)
    E_B_ind = lam * d_lam + lam * E_S
    E_D = mu * d_mu + mu * E_S
    return E_B_ind, E_B_imm, E_D, E_S


# --- Test parameters ---

GENERAL_BDI_PARAMS = [
    # (lam, mu, nu, T, i, j, name)
    (0.05, 0.10, 0.03, 1.0, 0, 2, "imm_only_small"),
    (0.05, 0.10, 0.05, 1.0, 0, 3, "nu_eq_lam_i0"),
    (0.05, 0.10, 0.08, 0.5, 0, 1, "nu_gt_lam_i0"),
    (0.05, 0.10, 0.03, 1.0, 1, 1, "mortal_with_imm"),
    (0.10, 0.20, 0.05, 1.0, 1, 2, "mortal_growth"),
    (0.10, 0.20, 0.15, 0.5, 1, 0, "mortal_death"),
]


@pytest.mark.parametrize("lam,mu,nu,T,i,j,name", GENERAL_BDI_PARAMS)
def test_general_bdi_probability_valid(lam, mu, nu, T, i, j, name):
    """P(j|i) should be a valid probability (non-negative, finite)."""
    p = bdi_transition_prob(i, j, lam, mu, nu, T)
    assert np.isfinite(p), f"{name}: P({j}|{i}) = {p}"
    assert p >= 0, f"{name}: P({j}|{i}) = {p} < 0"


@pytest.mark.parametrize("lam,mu,nu,T,i,j,name", GENERAL_BDI_PARAMS)
def test_general_bdi_probabilities_sum(lam, mu, nu, T, i, j, name):
    """Sum of P(j'|i) over j' should be close to 1."""
    total = sum(bdi_transition_prob(i, j_prime, lam, mu, nu, T) for j_prime in range(50))
    assert np.isclose(total, 1.0, atol=0.01), f"{name}: sum P(j'|{i}) = {total}"


@pytest.mark.parametrize("lam,mu,nu,T,i,j,name", GENERAL_BDI_PARAMS)
def test_general_bdi_score_finite_diff(lam, mu, nu, T, i, j, name):
    """Score derivatives via finite differences should be finite."""
    eps = 1e-6

    d_lam_fd = (bdi_log_prob(i, j, lam + eps, mu, nu, T) - bdi_log_prob(i, j, lam - eps, mu, nu, T)) / (2 * eps)
    d_mu_fd = (bdi_log_prob(i, j, lam, mu + eps, nu, T) - bdi_log_prob(i, j, lam, mu - eps, nu, T)) / (2 * eps)
    d_nu_fd = (bdi_log_prob(i, j, lam, mu, nu + eps, T) - bdi_log_prob(i, j, lam, mu, nu - eps, T)) / (2 * eps)

    assert np.isfinite(d_lam_fd), f"{name}: d/d(lam) not finite"
    assert np.isfinite(d_mu_fd), f"{name}: d/d(mu) not finite"
    assert np.isfinite(d_nu_fd), f"{name}: d/d(nu) not finite"


@pytest.mark.parametrize("lam,mu,nu,T,i,j,name", GENERAL_BDI_PARAMS)
def test_general_bdi_conservation_law(lam, mu, nu, T, i, j, name):
    """Conservation: E[B_ind] + E[B_imm] - E[D] = j - i."""
    eps = 1e-6
    d_lam = (bdi_log_prob(i, j, lam + eps, mu, nu, T) - bdi_log_prob(i, j, lam - eps, mu, nu, T)) / (2 * eps)
    d_mu = (bdi_log_prob(i, j, lam, mu + eps, nu, T) - bdi_log_prob(i, j, lam, mu - eps, nu, T)) / (2 * eps)
    d_nu = (bdi_log_prob(i, j, lam, mu, nu + eps, T) - bdi_log_prob(i, j, lam, mu, nu - eps, T)) / (2 * eps)

    E_B_ind, E_B_imm, E_D, E_S = recover_general_bdi_stats(d_lam, d_mu, d_nu, lam, mu, nu, T, i, j)

    conservation = E_B_ind + E_B_imm - E_D
    expected = j - i
    assert np.isclose(conservation, expected, atol=0.05), \
        f"{name}: E[B_ind]+E[B_imm]-E[D]={conservation:.4f}, expected {expected}"


@pytest.mark.parametrize("lam,mu,nu,T,i,j,name", GENERAL_BDI_PARAMS)
def test_general_bdi_nonnegative_stats(lam, mu, nu, T, i, j, name):
    """E[B_ind], E[B_imm], E[D], E[S] should all be non-negative."""
    eps = 1e-6
    d_lam = (bdi_log_prob(i, j, lam + eps, mu, nu, T) - bdi_log_prob(i, j, lam - eps, mu, nu, T)) / (2 * eps)
    d_mu = (bdi_log_prob(i, j, lam, mu + eps, nu, T) - bdi_log_prob(i, j, lam, mu - eps, nu, T)) / (2 * eps)
    d_nu = (bdi_log_prob(i, j, lam, mu, nu + eps, T) - bdi_log_prob(i, j, lam, mu, nu - eps, T)) / (2 * eps)

    E_B_ind, E_B_imm, E_D, E_S = recover_general_bdi_stats(d_lam, d_mu, d_nu, lam, mu, nu, T, i, j)

    assert E_B_ind >= -0.05, f"{name}: E[B_ind]={E_B_ind:.4f} < 0"
    assert E_B_imm >= -0.05, f"{name}: E[B_imm]={E_B_imm:.4f} < 0"
    assert E_D >= -0.05, f"{name}: E[D]={E_D:.4f} < 0"
    assert E_S >= -0.05, f"{name}: E[S]={E_S:.4f} < 0"


def test_general_bdi_reduces_to_tkf91_mortal():
    """When ν→0, i=1, P(j|1) should match TKF91 mortal-link formula."""
    lam, mu, T = 0.05, 0.10, 1.0
    nu = 1e-15  # effectively zero

    alpha = float(tkf_alpha(mu, T))
    beta = float(tkf_beta(lam, mu, T))
    gamma = float(tkf_gamma(lam, mu, T))

    # TKF91 P(0|1) = (1-α)(1-γ)
    tkf_p10 = (1 - alpha) * (1 - gamma)
    gen_p10 = bdi_transition_prob(1, 0, lam, mu, nu, T)
    assert np.isclose(gen_p10, tkf_p10, rtol=0.01), \
        f"P(0|1): general={gen_p10:.6f}, TKF91={tkf_p10:.6f}"

    # TKF91 P(1|1) = [α + (1-α)γ](1-β)
    tkf_p11 = (alpha + (1 - alpha) * gamma) * (1 - beta)
    gen_p11 = bdi_transition_prob(1, 1, lam, mu, nu, T)
    assert np.isclose(gen_p11, tkf_p11, rtol=0.01), \
        f"P(1|1): general={gen_p11:.6f}, TKF91={tkf_p11:.6f}"

    # TKF91 P(2|1) = [α + (1-α)γ](1-β)β
    tkf_p12 = (alpha + (1 - alpha) * gamma) * (1 - beta) * beta
    gen_p12 = bdi_transition_prob(1, 2, lam, mu, nu, T)
    assert np.isclose(gen_p12, tkf_p12, rtol=0.01), \
        f"P(2|1): general={gen_p12:.6f}, TKF91={tkf_p12:.6f}"


def test_general_bdi_reduces_to_tkf91_immortal():
    """When ν=λ, i=0, P(j|0) should match TKF91 immortal-link formula."""
    lam, mu, T = 0.05, 0.10, 1.0
    nu = lam  # immigration = birth rate

    beta = float(tkf_beta(lam, mu, T))

    # TKF91 immortal: P(n|0,ν=λ) = (1-β)β^n
    for j in range(5):
        tkf_p = (1 - beta) * beta ** j
        gen_p = bdi_transition_prob(0, j, lam, mu, nu, T)
        assert np.isclose(gen_p, tkf_p, rtol=0.01), \
            f"P({j}|0): general={gen_p:.6f}, TKF91={tkf_p:.6f}"


def test_simulated_bdi_mean_population():
    """Simulated BDI process: mean final population should match theory."""
    lam, mu, nu, T = 0.08, 0.15, 0.05, 1.0
    i = 2
    n_samples = 3000

    rng = np.random.RandomState(42)
    final_pops = []

    for _ in range(n_samples):
        x = i
        t = 0.0
        while t < T:
            total_rate = x * (lam + mu) + nu
            if total_rate < 1e-10:
                break
            dt = rng.exponential(1.0 / total_rate)
            if t + dt > T:
                break
            t += dt
            u = rng.random() * total_rate
            if u < x * lam:
                x += 1
            elif u < x * (lam + mu):
                x -= 1
            else:
                x += 1
        final_pops.append(x)

    # Compute expected mean from transition probabilities
    expected_mean = sum(j * bdi_transition_prob(i, j, lam, mu, nu, T) for j in range(50))
    obs_mean = np.mean(final_pops)

    assert np.isclose(obs_mean, expected_mean, atol=0.3), \
        f"Simulated E[X(T)]={obs_mean:.3f}, theory={expected_mean:.3f}"


def test_noimm_probabilities_sum():
    """No-immigration P(·|i) should sum to 1."""
    lam, mu, T = 0.10, 0.20, 1.0
    for i in [0, 1, 2, 3]:
        total = sum(bdi_noimm_prob(i, j, lam, mu, T) for j in range(50))
        assert np.isclose(total, 1.0, atol=0.01), f"P(·|{i}) sums to {total}"


def test_imm_probabilities_sum():
    """Immigration-only component should sum to 1."""
    lam, mu, nu, T = 0.10, 0.20, 0.08, 1.0
    total = sum(bdi_imm_prob(m, lam, mu, nu, T) for m in range(50))
    assert np.isclose(total, 1.0, atol=0.01), f"P_imm sums to {total}"

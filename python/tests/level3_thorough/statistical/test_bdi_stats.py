"""Statistical consistency test: BDI sufficient statistics.

Tests the conservation-law formulae for recovering E[B], E[D], E[S]
from the score function of the endpoint-conditioned linear BDI process.

Key identity: i + B - D = j (population conservation)

Test 1: Conservation law holds for recovered stats across parameter regimes.
Test 2: Score derivatives match finite differences (multiple regimes).
Test 3: Simulated TKF91 pairs have expected M/I/D counts matching theory.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.params import (
    tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
    tkf91_trans,
    S, M, I, D, E,
)
from tkfmixdom.jax.core.bdi import score_derivatives, bdi_stats_from_counts
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_pair, count_alignment_states


PARAM_REGIMES = [
    (0.05, 0.10, 0.5, "low_rate_short"),
    (0.10, 0.20, 1.0, "moderate"),
    (0.15, 0.25, 1.5, "higher_rate"),
    (0.05, 0.30, 2.0, "asymmetric_long"),
    (0.01, 0.05, 0.1, "very_low_short"),
    (0.20, 0.25, 1.0, "near_equal_rates"),
]


@pytest.mark.parametrize("ins_rate,del_rate,t,name", PARAM_REGIMES)
def test_conservation_law(ins_rate, del_rate, t, name):
    """E[B] - E[D] should equal j - i for a 1->1 alignment (S->M->E)."""
    # Build a transition count matrix for a single-position alignment: S->M->E
    # This represents i=1 ancestor, j=1 descendant (so j-i=0)
    n_trans = np.zeros((5, 5))
    n_trans[S, M] = 1.0   # start -> match
    n_trans[M, E] = 1.0   # match -> end

    T = t * 1.0  # one mortal link
    E_B, E_D, E_S = bdi_stats_from_counts(
        jnp.array(n_trans), ins_rate, del_rate, t, T=T)

    # Conservation: i + B - D = j => B - D = 0 (for i=j=1)
    assert jnp.isclose(E_B - E_D, 0.0, atol=1e-4), \
        f"{name}: E[B]-E[D]={E_B - E_D:.6f}, expected 0"
    assert E_S > 0, f"{name}: E[S]={E_S:.6f} should be positive"
    assert E_B >= 0, f"{name}: E[B]={E_B:.6f} should be non-negative"


@pytest.mark.parametrize("ins_rate,del_rate,t,name", PARAM_REGIMES)
def test_score_derivatives_finite_diff(ins_rate, del_rate, t, name):
    """Analytic score derivatives should match finite differences."""
    derivs = score_derivatives(ins_rate, del_rate, t)
    eps = 1e-6

    for param_name in ['log_beta', 'log_alpha', 'log_kappa']:
        dl_analytic, dm_analytic = derivs[param_name]

        # Finite diff for d/d(lambda)
        if param_name == 'log_beta':
            func = lambda lr, mr: jnp.log(tkf_beta(lr, mr, t))
        elif param_name == 'log_alpha':
            func = lambda lr, mr: jnp.log(tkf_alpha(mr, t))
        elif param_name == 'log_kappa':
            func = lambda lr, mr: jnp.log(tkf_kappa(lr, mr))

        dl_fd = (func(ins_rate + eps, del_rate) - func(ins_rate - eps, del_rate)) / (2 * eps)
        dm_fd = (func(ins_rate, del_rate + eps) - func(ins_rate, del_rate - eps)) / (2 * eps)

        assert jnp.isclose(dl_analytic, dl_fd, rtol=1e-3), \
            f"{name}: d(log {param_name})/d(lambda) analytic={dl_analytic:.6f} fd={dl_fd:.6f}"
        assert jnp.isclose(dm_analytic, dm_fd, rtol=1e-3), \
            f"{name}: d(log {param_name})/d(mu) analytic={dm_analytic:.6f} fd={dm_fd:.6f}"


@pytest.mark.parametrize("ins_rate,del_rate,t,name", PARAM_REGIMES[:4])
def test_simulated_mid_counts(ins_rate, del_rate, t, name):
    """Simulated M/I/D counts should converge to expected values.

    For a pair (ancestor of length L, descendant), the expected counts are:
    E[M] ≈ L * α (survival)
    E[I] ≈ L * β/(1-β) * (α + (1-α)γ) + β/(1-β) (from immortal link)
    E[D] = L - E[M] (since each ancestor position either matches or deletes)
    """
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)

    n_samples = 500
    total_m, total_i, total_d, total_anc_len = 0, 0, 0, 0

    for seed in range(n_samples):
        rng = jr.PRNGKey(seed)
        anc, desc, aln = simulate_pair(rng, ins_rate, del_rate, t, sub_matrix, pi)
        n_m, n_i, n_d = count_alignment_states(aln)
        total_m += n_m
        total_i += n_i
        total_d += n_d
        total_anc_len += len(anc)

    if total_anc_len == 0:
        pytest.skip("No ancestor positions generated")

    # Per-ancestor-position rates
    alpha = float(tkf_alpha(del_rate, t))
    obs_match_rate = total_m / total_anc_len
    exp_match_rate = alpha

    # Allow generous tolerance for Monte Carlo
    tol = 5.0 / np.sqrt(total_anc_len)
    assert abs(obs_match_rate - exp_match_rate) < max(tol, 0.05), \
        f"{name}: match rate obs={obs_match_rate:.4f} exp={exp_match_rate:.4f}"

    # Conservation: M + D = total ancestor positions (each anc position is M or D)
    assert total_m + total_d == total_anc_len, \
        f"{name}: M+D={total_m + total_d} != anc_len={total_anc_len}"

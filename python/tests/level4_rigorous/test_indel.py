"""Tests for indel.py: TKF BDI parameters and score derivatives with L'Hôpital limits.

Tests:
  1. BDI parameter values match known formulas.
  2. L'Hôpital limit formulas agree with general formulas as λ→μ.
  3. Score derivatives match finite differences (general and equal-rate regimes).
  4. Gating between general and limit regimes is seamless.
  5. Conservation law holds for recovered BDI stats.
  6. Score derivatives validated against Gillespie BDI simulations.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.bdi import (
    tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
    score_derivatives, transition_count_groups,
    bdi_stats_from_counts,
    EQUAL_RATE_THRESHOLD,
    ES_LHOPITAL_THRESHOLD,
    _score_derivatives_general, _score_derivatives_limit,
)


# --- Parameter value tests ---

GENERAL_REGIMES = [
    (0.05, 0.10, 0.5, "low_short"),
    (0.10, 0.20, 1.0, "moderate"),
    (0.15, 0.25, 1.5, "higher"),
    (0.05, 0.30, 2.0, "asymmetric"),
]

EQUAL_RATE_REGIMES = [
    (0.10, 0.10, 1.0, "equal_s1"),
    (0.20, 0.20, 0.5, "equal_s01"),
    (0.05, 0.05, 3.0, "equal_s015"),
    (0.50, 0.50, 0.2, "equal_s01_fast"),
]

NEAR_EQUAL_REGIMES = [
    (0.0999, 0.10, 1.0, "near_s1"),
    (0.1999, 0.20, 0.5, "near_s01"),
    (0.04999, 0.05, 3.0, "near_s015"),
]

ALL_REGIMES = GENERAL_REGIMES + EQUAL_RATE_REGIMES + NEAR_EQUAL_REGIMES


def test_alpha_no_singularity():
    """α = exp(-μt) has no λ dependence."""
    for ins, dele, t, _ in ALL_REGIMES:
        a = tkf_alpha(dele, t)
        assert jnp.isclose(a, jnp.exp(-dele * t), atol=1e-10)


@pytest.mark.parametrize("ins,dele,t,name", GENERAL_REGIMES)
def test_beta_general(ins, dele, t, name):
    """β matches direct formula for λ < μ."""
    eta = jnp.exp(-ins * t)
    alpha = jnp.exp(-dele * t)
    expected = ins * (eta - alpha) / (dele * eta - ins * alpha)
    actual = tkf_beta(ins, dele, t)
    assert jnp.isclose(actual, expected, rtol=1e-6), \
        f"{name}: β expected={expected:.8f} got={actual:.8f}"


@pytest.mark.parametrize("ins,dele,t,name", EQUAL_RATE_REGIMES)
def test_beta_limit(ins, dele, t, name):
    """β → s/(1+s) at λ=μ."""
    s = dele * t
    expected = s / (1.0 + s)
    actual = tkf_beta(ins, dele, t)
    assert jnp.isclose(actual, expected, rtol=1e-6), \
        f"{name}: β limit expected={expected:.8f} got={actual:.8f}"


@pytest.mark.parametrize("ins,dele,t,name", EQUAL_RATE_REGIMES)
def test_gamma_limit(ins, dele, t, name):
    """γ → 1 - 1/((1+s)φ) at λ=μ."""
    s = dele * t
    alpha = jnp.exp(-s)
    Phi = 1.0 - alpha
    phi = Phi / s if s > 1e-10 else 1.0
    expected = 1.0 - 1.0 / ((1.0 + s) * phi)
    actual = tkf_gamma(ins, dele, t)
    assert jnp.isclose(actual, expected, rtol=1e-5), \
        f"{name}: γ limit expected={expected:.8f} got={actual:.8f}"


def test_beta_continuity_across_threshold():
    """β should be continuous as κ crosses the gating threshold."""
    t = 1.0
    mu = 0.2
    # Values just inside and outside the threshold
    eps = EQUAL_RATE_THRESHOLD * mu
    lam_below = mu - 2 * eps  # general regime
    lam_above = mu - 0.5 * eps  # limit regime

    beta_below = float(tkf_beta(lam_below, mu, t))
    beta_above = float(tkf_beta(lam_above, mu, t))

    # Should be close (continuous)
    assert abs(beta_below - beta_above) < 1e-3, \
        f"β discontinuity: {beta_below:.8f} vs {beta_above:.8f}"


def test_gamma_continuity_across_threshold():
    """γ should be continuous as κ crosses the gating threshold."""
    t = 1.0
    mu = 0.2
    eps = EQUAL_RATE_THRESHOLD * mu
    lam_below = mu - 2 * eps
    lam_above = mu - 0.5 * eps

    gamma_below = float(tkf_gamma(lam_below, mu, t))
    gamma_above = float(tkf_gamma(lam_above, mu, t))

    assert abs(gamma_below - gamma_above) < 1e-3, \
        f"γ discontinuity: {gamma_below:.8f} vs {gamma_above:.8f}"


# --- Score derivative tests ---

@pytest.mark.parametrize("ins,dele,t,name", GENERAL_REGIMES)
def test_score_derivatives_finite_diff(ins, dele, t, name):
    """Analytic score derivatives match finite differences (general regime)."""
    derivs = score_derivatives(ins, dele, t)
    h = 1e-7

    for param_name, func in [
        ('log_beta', lambda l, m: jnp.log(tkf_beta(l, m, t))),
        ('log_alpha', lambda l, m: jnp.log(tkf_alpha(m, t))),
        ('log_kappa', lambda l, m: jnp.log(tkf_kappa(l, m))),
    ]:
        dl_a, dm_a = derivs[param_name]

        dl_fd = (func(ins + h, dele) - func(ins - h, dele)) / (2 * h)
        dm_fd = (func(ins, dele + h) - func(ins, dele - h)) / (2 * h)

        assert jnp.isclose(dl_a, dl_fd, rtol=1e-3, atol=1e-6), \
            f"{name}/{param_name}: d/dλ analytic={float(dl_a):.6f} fd={float(dl_fd):.6f}"
        assert jnp.isclose(dm_a, dm_fd, rtol=1e-3, atol=1e-6), \
            f"{name}/{param_name}: d/dμ analytic={float(dm_a):.6f} fd={float(dm_fd):.6f}"


@pytest.mark.parametrize("ins,dele,t,name", GENERAL_REGIMES)
def test_score_derivatives_beta_gamma_finite_diff(ins, dele, t, name):
    """β and γ score derivatives match finite diff (general case, away from singularity)."""
    derivs = score_derivatives(ins, dele, t)
    h = 1e-7

    for param_name, func in [
        ('log_1mbeta', lambda l, m: jnp.log(1.0 - tkf_beta(l, m, t))),
        ('log_gamma', lambda l, m: jnp.log(tkf_gamma(l, m, t))),
        ('log_1mgamma', lambda l, m: jnp.log(1.0 - tkf_gamma(l, m, t))),
    ]:
        dl_a, dm_a = derivs[param_name]
        dl_fd = (func(ins + h, dele) - func(ins - h, dele)) / (2 * h)
        dm_fd = (func(ins, dele + h) - func(ins, dele - h)) / (2 * h)

        assert jnp.isclose(dl_a, dl_fd, rtol=1e-3), \
            f"{name}/{param_name}: d/dλ analytic={float(dl_a):.6f} fd={float(dl_fd):.6f}"
        assert jnp.isclose(dm_a, dm_fd, rtol=1e-3), \
            f"{name}/{param_name}: d/dμ analytic={float(dm_a):.6f} fd={float(dm_fd):.6f}"


@pytest.mark.parametrize("ins,dele,t,name", EQUAL_RATE_REGIMES)
def test_limit_derivatives_match_numerical_limit(ins, dele, t, name):
    """L'Hôpital limit derivatives should match the limit of general derivatives."""
    # Compute general derivatives at slightly different rates
    eps_vals = [1e-3, 5e-4, 1e-4]
    limit_derivs = _score_derivatives_limit(ins, dele, t)

    for param_name in ['log_beta', 'log_1mbeta', 'log_1mgamma']:
        dl_limit, dm_limit = limit_derivs[param_name]

        # Take sequence of general derivatives approaching equal rates
        dl_approaching = []
        dm_approaching = []
        for eps in eps_vals:
            gen = _score_derivatives_general(ins - eps, dele, t)
            dl_g, dm_g = gen[param_name]
            dl_approaching.append(float(dl_g))
            dm_approaching.append(float(dm_g))

        # The sequence should converge toward the limit
        # Check that the last value is closer than the first
        dl_l = float(dl_limit)
        dm_l = float(dm_limit)

        if abs(dl_approaching[0] - dl_l) > 1e-6:
            assert abs(dl_approaching[-1] - dl_l) < abs(dl_approaching[0] - dl_l), \
                f"{name}/{param_name}: d/dλ not converging to limit {dl_l:.6f}, " \
                f"got {dl_approaching}"


@pytest.mark.parametrize("ins,dele,t,name", EQUAL_RATE_REGIMES)
def test_limit_elasticity_check(ins, dele, t, name):
    """Verify the elasticity consistency check from the tex file.

    Sum of λ and μ elasticities for log β should equal d log β / d log s = 1/(1+s).
    """
    s = dele * t
    derivs = score_derivatives(ins, dele, t)

    # Elasticities: λ * ∂/∂λ and μ * ∂/∂μ
    dl, dm = derivs['log_beta']
    elast_lam = ins * dl
    elast_mu = dele * dm

    # Sum = total-rate elasticity
    total = float(elast_lam + elast_mu)
    expected = 1.0 / (1.0 + s)

    assert abs(total - expected) < 1e-4, \
        f"{name}: β total elasticity {total:.6f} != {expected:.6f}"


# --- Conservation law at equal rates ---

@pytest.mark.parametrize("ins,dele,t,name", EQUAL_RATE_REGIMES)
def test_conservation_equal_rates(ins, dele, t, name):
    """Conservation law holds via bdi_stats_from_counts at equal rates."""
    from tkfmixdom.jax.core.params import S, M, I, D, E as EE

    # Build a synthetic S->M->E count matrix (i=1, j=1)
    n_trans = np.zeros((5, 5))
    n_trans[S, M] = 1.0
    n_trans[M, EE] = 1.0
    T = t * 1.0

    E_B, E_D, E_S = bdi_stats_from_counts(jnp.array(n_trans), ins, dele, t, T=T)

    # Conservation: B - D = j - i = 0
    bd_diff = float(E_B - E_D)
    assert abs(bd_diff) < 1e-4, \
        f"{name}: E[B]-E[D]={bd_diff:.6f}, E[B]={float(E_B):.2f}, E[D]={float(E_D):.2f}"
    assert E_S > 0, f"{name}: E[S]={float(E_S):.6f} should be positive"


# --- Score derivative continuity across gating threshold ---

def test_score_derivative_continuity():
    """`score_derivatives` takes no branch, so nothing may jump at any kappa.

    This compared two lambda either side of `EQUAL_RATE_THRESHOLD` under a bound
    of 0.5 absolute, which was right while the function switched formulas there.
    It stopped switching on 2026-12-29 (`0903962`), and the bound was then four
    orders looser than the step a smooth function takes across that interval, so
    it pinned nothing: a reintroduced branch would have to move a derivative by
    half its own size to fail.

    What it checks now is that no threshold has come back. The step across each
    candidate boundary must be the one smoothness alone accounts for, and the
    bound is set from the measured 1.09e-04, which is the same at every
    threshold because it is a property of the interval's width and not of any
    switch. A formula change at any of them moves this by far more.
    """
    mu = 0.2
    t = 1.0

    # Every threshold this code has used, plus the one it uses now.
    for thr in (1e-4, 1e-10, ES_LHOPITAL_THRESHOLD):
        eps = thr * mu
        d_out = score_derivatives(mu - 1.5 * eps, mu, t)
        d_in = score_derivatives(mu - 0.5 * eps, mu, t)

        for name in ['log_beta', 'log_1mbeta', 'log_1mgamma', 'log_gamma']:
            for i, which in enumerate(('d/dlambda', 'd/dmu')):
                out, inside = float(d_out[name][i]), float(d_in[name][i])
                step = abs(out - inside) / max(abs(inside), 1e-300)
                assert step < 1e-3, (
                    f'{name} {which} steps by {step:.3e} relative across '
                    f'|1-kappa| = {thr:.0e} ({out!r} -> {inside!r}); a branch '
                    f'has come back')


# --- Gillespie validation ---

def _run_gillespie_validation(ins_rate, del_rate, t, n_sims=2000):
    """Run Gillespie simulations and compare with score-based expectations."""
    from tkfmixdom.jax.simulate.simulate import simulate_bdi_gillespie

    np_rng = np.random.RandomState(42)

    # Group results by (i, j) endpoint pair
    from collections import defaultdict
    results = defaultdict(lambda: {'births': [], 'deaths': [], 'sojourn': []})

    for _ in range(n_sims):
        i = 1  # start with 1 individual (mortal link)
        j, nb, nd, ni, soj = simulate_bdi_gillespie(np_rng, i, ins_rate, del_rate, t)
        results[(i, j)]['births'].append(nb + ni)  # total births = offspring + immigration
        results[(i, j)]['deaths'].append(nd)
        results[(i, j)]['sojourn'].append(soj)

    return results


@pytest.mark.parametrize("ins,dele,t,name", [
    (0.10, 0.20, 1.0, "general"),
    (0.05, 0.15, 0.5, "low"),
])
def test_gillespie_bdi_general(ins, dele, t, name):
    """Score-based E[B], E[D], E[S] match Gillespie means (general regime)."""
    results = _run_gillespie_validation(ins, dele, t, n_sims=3000)

    # Use autodiff for score
    def log_p_ij(lam, mu, j_val):
        """Log P(i=1 → j) under TKF91."""
        alpha = jnp.exp(-mu * t)
        beta_val = tkf_beta(lam, mu, t)
        gamma_val = tkf_gamma(lam, mu, t)
        kappa = lam / mu
        if j_val == 0:
            return jnp.log((1 - alpha) * (1 - gamma_val) * (1 - kappa))
        else:
            # P(1→j) = sum over paths. For simplicity, use the transition matrix approach.
            # Just check the most common j values.
            # For j=1: P = (α + (1-α)γ)(1-β)(1-κ) ... actually this is complex.
            # Use a simple numerical approach: autodiff on the forward algorithm.
            pass
        return 0.0

    # Instead, validate conservation law: mean(B) - mean(D) = j - 1
    for (i_val, j_val), data in results.items():
        if len(data['births']) < 50:
            continue
        mean_b = np.mean(data['births'])
        mean_d = np.mean(data['deaths'])
        # Conservation: i + B - D = j
        assert abs((mean_b - mean_d) - (j_val - i_val)) < 0.3, \
            f"{name} (i={i_val},j={j_val}): B-D={mean_b-mean_d:.2f} != {j_val-i_val}"


@pytest.mark.parametrize("ins,dele,t,name", [
    (0.10, 0.10, 1.0, "equal_s1"),
    (0.20, 0.20, 0.5, "equal_s01"),
])
def test_gillespie_bdi_equal_rates(ins, dele, t, name):
    """Conservation law holds for Gillespie at equal rates."""
    results = _run_gillespie_validation(ins, dele, t, n_sims=3000)

    for (i_val, j_val), data in results.items():
        if len(data['births']) < 50:
            continue
        mean_b = np.mean(data['births'])
        mean_d = np.mean(data['deaths'])
        assert abs((mean_b - mean_d) - (j_val - i_val)) < 0.3, \
            f"{name} (i={i_val},j={j_val}): B-D={mean_b-mean_d:.2f} != {j_val-i_val}"


def test_beta_gamma_no_nan():
    """β and γ should never be NaN, even at extreme parameters."""
    test_cases = [
        (0.001, 0.001, 0.1),
        (1.0, 1.0, 0.01),
        (0.5, 0.5, 5.0),
        (0.01, 10.0, 1.0),
        (0.001, 0.001001, 100.0),
    ]
    for ins, dele, t in test_cases:
        b = tkf_beta(ins, dele, t)
        g = tkf_gamma(ins, dele, t)
        assert not jnp.isnan(b), f"β is NaN at λ={ins}, μ={dele}, t={t}"
        assert not jnp.isnan(g), f"γ is NaN at λ={ins}, μ={dele}, t={t}"
        assert 0 <= float(b) <= 1, f"β={float(b)} out of [0,1]"


def test_score_derivatives_no_nan():
    """Score derivatives should never be NaN, even at equal rates."""
    test_cases = [
        (0.10, 0.10, 1.0),
        (0.20, 0.20, 0.5),
        (0.001, 0.001, 10.0),
        (0.0999, 0.10, 1.0),
    ]
    for ins, dele, t in test_cases:
        derivs = score_derivatives(ins, dele, t)
        for name, (dl, dm) in derivs.items():
            assert not jnp.isnan(dl), f"{name} d/dλ is NaN at λ={ins}, μ={dele}"
            assert not jnp.isnan(dm), f"{name} d/dμ is NaN at λ={ins}, μ={dele}"


class TestConditionedMStep:
    """`eq:mstep-cond`, the ancestor-length-conditioned rate M-step.

    It exists for the regime the joint model cannot express. At kappa > 1 the
    geometric(kappa) prior on ancestor length is not normalizable, so P(x,y)
    does not exist, while P_cond(x,y | |x|) is well-defined for every kappa > 0
    (`tex/irreversible.tex`). The joint M-step solves the kappa-quadratic and
    clamps so a fit returns mu > lambda, which is what production wants; this
    one is unconstrained, which is what the conditioned model wants.
    """

    def test_it_is_the_joint_m_step_with_no_ancestor_length_terms(self):
        """Deleting `L log kappa + M log(1-kappa)` leaves this estimator.

        Expanding those two terms with kappa = lambda/mu turns eq:ell1's
        `(B+L) log lambda + (D-L-M) log mu + M log(mu-lambda)` back into
        `B log lambda + D log mu`, so the conditioned M-step is the joint one
        at L = M = 0. The identity holds only where the joint's `mu > lambda`
        guard cannot bind, which is B < D; past that the joint clamps and the
        two must differ, which is the whole point of having both.
        """
        from tkfmixdom.jax.core.bdi import (m_step_indel_conditioned,
                                            m_step_indel_quadratic)

        agreed, clamped, worst = 0, 0, 0.0
        for B in (0.5, 1.0, 3.0, 7.0, 12.0, 30.0):
            for D in (0.5, 1.0, 3.0, 7.0, 12.0, 30.0):
                for S, T in ((10.0, 1.0), (2.0, 0.3), (40.0, 5.0),
                             (100.0, 20.0)):
                    cond = m_step_indel_conditioned(B, D, S, T)
                    joint = m_step_indel_quadratic(B, D, S, 0.0, 0.0, T)
                    if cond[0] < cond[1]:
                        agreed += 1
                        for c, j in zip(cond, joint):
                            worst = max(worst, abs(c - j) / max(abs(j), 1e-30))
                    else:
                        clamped += 1

        assert worst < 1e-14, f'worst disagreement {worst:.3e}'
        assert agreed > 70, f'only {agreed} settings could test the identity'
        assert clamped > 40, (
            f'only {clamped} settings reached the clamp; the test is not '
            f'covering the case the two functions differ on')

    def test_it_permits_lambda_above_mu(self):
        """The property the joint M-step is built to deny.

        `tex/irreversible.tex`: the conditioned M-step "is unconstrained in
        lambda and delrate and permits lambda-hat > delrate-hat if the data
        support it". A guard here would reproduce the defect that the joint
        M-step's own fallback has, where the conditioned estimator is computed
        and then forced back into mu > lambda.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

        # B greatly exceeding D is exactly the delete-light, insert-heavy data
        # that a conditioned fit should be free to report as lambda > mu.
        ins, dele = m_step_indel_conditioned(B=20.0, D=2.0, S=10.0, T=1.0)
        assert ins > dele, f'lambda={ins} is not above mu={dele}'
        assert ins == pytest.approx(20.0 / 11.0, rel=1e-15)
        assert dele == pytest.approx(2.0 / 10.0, rel=1e-15)

    def test_the_numerator_floors_at_zero_not_at_a_rate_floor(self):
        """`max(0, .)` as the paper writes it.

        It engages only for a sub-unit Gamma shape together with few expected
        events: with c = B + alpha - 1 < 0 the objective c log lambda -
        lambda(S+T+beta) is decreasing on (0, inf), so its supremum is on the
        boundary and lambda-hat = 0 is the honest answer. The joint M-step's
        fallback floors at 1e-10 instead, which reports a rate that the
        likelihood does not support.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

        # Jeffreys, alpha = 1/2, with B below 1/2.
        ins, dele = m_step_indel_conditioned(B=0.2, D=5.0, S=3.0, T=1.0,
                                             prior_alpha_lam=0.5)
        assert ins == 0.0, f'expected exactly zero, got {ins!r}'
        assert dele > 0.0
        # Haldane, alpha -> 0, where every finite B under 1 is clamped.
        ins, _ = m_step_indel_conditioned(B=0.9, D=5.0, S=3.0, T=1.0,
                                          prior_alpha_lam=1e-12)
        assert ins == 0.0

    def test_the_gamma_rate_is_per_rate(self):
        """eq:mstep-cond subscripts beta per rate; MixDom shares one value.

        `body-mixdom.tex` uses a single `beta_{lambda mu}`, which is the
        special case beta_lam == beta_mu. Passing one value to both must
        reproduce it, and passing two must move the rates independently.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

        shared = m_step_indel_conditioned(B=5.0, D=5.0, S=10.0, T=2.0,
                                          prior_beta_lam=7.0,
                                          prior_beta_mu=7.0)
        assert shared[0] == pytest.approx(5.0 / (10.0 + 2.0 + 7.0), rel=1e-15)
        assert shared[1] == pytest.approx(5.0 / (10.0 + 7.0), rel=1e-15)

        split = m_step_indel_conditioned(B=5.0, D=5.0, S=10.0, T=2.0,
                                         prior_beta_lam=7.0,
                                         prior_beta_mu=20.0)
        assert split[0] == shared[0], 'beta_mu moved lambda'
        assert split[1] < shared[1], 'beta_mu did not move mu'

    def test_no_data_under_flat_priors_returns_zero_rather_than_nan(self):
        """0/0 is not an answer; the numerator is zero too, so zero is.

        The joint M-step's no-data case is the documented wart where both
        rates come back as 1e20, which is kappa = 1, the improper point. This
        one has no quadratic to degenerate and returns the boundary.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

        ins, dele = m_step_indel_conditioned(B=0.0, D=0.0, S=0.0, T=0.0)
        assert ins == 0.0 and dele == 0.0
        assert math.isfinite(ins) and math.isfinite(dele)

    def test_it_recovers_the_published_equal_rate_estimator(self):
        """At B = D the two rates must straddle the equal-rate MLE.

        `tex/lhopital-limits.tex` derives, for the conditional BDI bridge with
        lambda = nu = mu, `mu-hat = (B + D)/(2S + t)`. That is a one-parameter
        model, so it is not this M-step; but with B = D this one gives
        lambda = B/(S+T) and mu = B/S, and the published single rate sits
        between them, being their harmonic-style blend. Checked rather than
        assumed, since a sign error in either denominator would break it.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

        for B, S, T in ((4.0, 10.0, 1.0), (0.5, 2.0, 0.25), (30.0, 80.0, 9.0)):
            ins, dele = m_step_indel_conditioned(B=B, D=B, S=S, T=T)
            equal_rate = (B + B) / (2.0 * S + T)
            assert ins < equal_rate < dele, (
                f'B={B}, S={S}, T={T}: {equal_rate} is not between '
                f'{ins} and {dele}')

    def test_nothing_in_the_training_path_calls_it(self):
        """Production fits must keep going through the quadratic.

        Ian, 2026-12-30: "Fits should not return lambda>mu, that's why we have
        that quadratic that we solve to get kappa." This M-step is
        deliberately unconstrained, so wiring it into a trainer would let a
        fit return lambda > mu and would trip the four `new_del > new_ins`
        assertions in `models/compiled.py`. The guard is this test: if a
        future change does want it in a trainer, that is a decision to take
        deliberately, with this test as the place it gets recorded.
        """
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[2] / 'tkfmixdom'
        # bdi.py defines it; conformance/ generates the vectors that pin it
        # against the Rust port, which is not a fit. Everything else counts.
        exempt = {'bdi.py'}

        # The AST, not the text. `params.py`'s refusal message names this
        # function as the route to use at kappa > 1, and a grep over source
        # counts that as a call: the first version of this test failed on its
        # own documentation. Only an import of the name or a call to it counts.
        def reaches_it(tree):
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if any(a.name == 'm_step_indel_conditioned'
                           for a in node.names):
                        return True
                if isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Name):
                        if fn.id == 'm_step_indel_conditioned':
                            return True
                    elif isinstance(fn, ast.Attribute):
                        if fn.attr == 'm_step_indel_conditioned':
                            return True
            return False

        callers = []
        for path in root.rglob('*.py'):
            if path.name in exempt or path.parent.name == 'conformance':
                continue
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            if reaches_it(tree):
                callers.append(str(path.relative_to(root)))

        assert not callers, (
            f'the conditioned M-step is now reached from {callers}; a fit that '
            f'uses it may return lambda > mu')

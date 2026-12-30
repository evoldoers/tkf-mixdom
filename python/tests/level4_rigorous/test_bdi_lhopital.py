"""Tests for BDI E[S] L'Hopital limits at lambda = mu.

Verifies the analytic L'Hopital limit for E[S] when insertion rate equals
deletion rate (lhopital-limits.tex, eq:ES-limit).  The E[S] formula
E[S] = (numerator)/(lambda - mu) has a 0/0 singularity at lambda = mu.
The code resolves this via L'Hopital's rule, evaluating the closed-form
second derivatives of sec:second-derivatives. It used autodiff on a smooth
beta/gamma reparameterization until 2026-12-30; that route survives in the
file as a test-only second opinion, which is what the first test below
compares against.

Tests cover:
- E[S] at exact lambda=mu for various mu values
- E[S] at various t values
- Continuity: E[S](lambda) continuous as lambda -> mu
- Conservation: E[B] - E[D] = I_col_sum - D_col_sum
- Non-negativity: E[S] >= 0
- Comparison with autodiff of the smooth log-likelihood
- Realistic FB counts from actual sequence pairs
- Edge cases: very small/large rates, short/long times
"""

import math
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.bdi import (
    bdi_stats_from_counts,
    transition_count_groups,
    _logP_wfst_smooth,
    _es_limit_analytic,
    _wfst_scores_smooth,
    _WFST_GROUPS,
    ES_LHOPITAL_THRESHOLD,
    EQUAL_RATE_THRESHOLD,
)
from tkfmixdom.jax.core.params import (
    S, M, I, D, E,
    tkf91_trans, tkf91_trans_cond,
    tkf_alpha, tkf_beta, tkf_gamma,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fb_counts_cond(ins_rate, del_rate, t, x, y):
    """Get FB transition counts using the conditional (kappa-free) model."""
    from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
    from tkfmixdom.jax.dp.hmm import forward_backward_2d
    from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

    Q, pi = rate_matrix_jc69(4)
    lt, st, sm, _ = make_tkf91_pair_hmm(
        ins_rate, del_rate, t, Q, pi, condition_geometric=True)
    lp, _, n = forward_backward_2d(lt, st, x, y, sm, pi)
    return n, lp


def _fb_counts_joint(ins_rate, del_rate, t, x, y):
    """Get FB transition counts using the joint model."""
    from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
    from tkfmixdom.jax.dp.hmm import forward_backward_2d
    from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

    Q, pi = rate_matrix_jc69(4)
    lt, st, sm, _ = make_tkf91_pair_hmm(
        ins_rate, del_rate, t, Q, pi, condition_geometric=False)
    lp, _, n = forward_backward_2d(lt, st, x, y, sm, pi)
    return n, lp


# ---------------------------------------------------------------------------
# Test E[S] at lambda=mu for various mu values
# ---------------------------------------------------------------------------

class TestESAtEqualRates:
    """E[S] should be finite, positive, and consistent at lambda=mu."""

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])

    @pytest.mark.parametrize("mu", [0.001, 0.01, 0.1, 1.0, 10.0])
    def test_es_positive_at_equal_rates(self, mu):
        """E[S] >= 0 at exact lambda=mu for various mu values."""
        n, _ = _fb_counts_cond(mu, mu, 1.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
        assert not math.isnan(es), f"E[S] is NaN at mu={mu}"
        assert not math.isinf(es), f"E[S] is inf at mu={mu}"
        assert es >= -1e-6, f"E[S]={es:.6g} < 0 at mu={mu}"

    @pytest.mark.parametrize("mu", [0.001, 0.01, 0.1, 1.0, 10.0])
    def test_eb_ed_nonnegative(self, mu):
        """E[B] >= 0 and E[D] >= 0 at lambda=mu."""
        n, _ = _fb_counts_cond(mu, mu, 1.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
        assert eb >= -1e-6, f"E[B]={eb:.6g} at mu={mu}"
        assert ed >= -1e-6, f"E[D]={ed:.6g} at mu={mu}"

    @pytest.mark.parametrize("mu", [0.001, 0.01, 0.1, 1.0, 10.0])
    def test_conservation_at_equal_rates(self, mu):
        """E[B] - E[D] = I_col_sum - D_col_sum at lambda=mu."""
        n, _ = _fb_counts_cond(mu, mu, 1.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
        cons = float(jnp.sum(n[:, I]) - jnp.sum(n[:, D]))
        err = abs((eb - ed) - cons)
        scale = max(abs(eb), abs(ed), 1.0)
        assert err < 1e-3 * scale, (
            f"Conservation violated at mu={mu}: "
            f"|({eb:.6g}-{ed:.6g})-{cons:.6g}| = {err:.6g}")


# ---------------------------------------------------------------------------
# Test E[S] at various t values
# ---------------------------------------------------------------------------

class TestESAtVariousT:
    """E[S] at lambda=mu for various divergence times."""

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])

    @pytest.mark.parametrize("t", [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    def test_es_positive_various_t(self, t):
        """E[S] >= 0 at lambda=mu=0.1 for various t."""
        mu = 0.1
        n, _ = _fb_counts_cond(mu, mu, t, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, t)
        assert not math.isnan(es), f"E[S] is NaN at t={t}"
        assert es >= -1e-6, f"E[S]={es:.6g} < 0 at t={t}"

    @pytest.mark.parametrize("t", [0.01, 0.1, 0.5, 1.0, 2.0, 5.0])
    def test_conservation_various_t(self, t):
        """Conservation at lambda=mu=0.1 for various t."""
        mu = 0.1
        n, _ = _fb_counts_cond(mu, mu, t, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, t)
        cons = float(jnp.sum(n[:, I]) - jnp.sum(n[:, D]))
        err = abs((eb - ed) - cons)
        scale = max(abs(eb), abs(ed), 1.0)
        assert err < 1e-3 * scale, f"Conservation at t={t}: err={err:.6g}"


# ---------------------------------------------------------------------------
# Continuity: E[S](lambda) as lambda -> mu
# ---------------------------------------------------------------------------

class TestContinuity:
    """E[S] should be continuous as lambda -> mu from both sides."""

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])

    @pytest.mark.parametrize("mu,t", [
        (0.01, 1.0), (0.1, 1.0), (1.0, 1.0), (0.1, 0.5), (0.1, 5.0)
    ])
    def test_continuity_approaching_from_below(self, mu, t):
        """E[S] at lambda = mu - small_eps should be close to E[S] at lambda=mu."""
        # E[S] at exact equal rates
        n_eq, _ = _fb_counts_cond(mu, mu, t, self.x, self.y)
        _, _, es_eq = bdi_stats_from_counts(n_eq, mu, mu, t)

        # E[S] at lambda = 0.95*mu (within L'Hopital threshold)
        lam = 0.97 * mu
        n_near, _ = _fb_counts_cond(lam, mu, t, self.x, self.y)
        _, _, es_near = bdi_stats_from_counts(n_near, lam, mu, t)

        # Should be close (counts change smoothly with lambda)
        rel_err = abs(es_eq - es_near) / max(abs(es_eq), 1.0)
        assert rel_err < 0.05, (
            f"Discontinuity at mu={mu}, t={t}: "
            f"E[S](eq)={es_eq:.6f} vs E[S](0.97mu)={es_near:.6f}")

    @pytest.mark.parametrize("mu,t", [
        (0.01, 1.0), (0.1, 1.0), (1.0, 1.0)
    ])
    def test_continuity_across_threshold(self, mu, t):
        """E[S] should be continuous across the general/limit threshold."""
        # Just outside L'Hopital threshold
        kappa_out = 1.0 - 1.5 * ES_LHOPITAL_THRESHOLD
        ins_out = kappa_out * mu
        n_out, _ = _fb_counts_cond(ins_out, mu, t, self.x, self.y)
        _, _, es_out = bdi_stats_from_counts(n_out, ins_out, mu, t)

        # Just inside L'Hopital threshold
        kappa_in = 1.0 - 0.5 * ES_LHOPITAL_THRESHOLD
        ins_in = kappa_in * mu
        n_in, _ = _fb_counts_cond(ins_in, mu, t, self.x, self.y)
        _, _, es_in = bdi_stats_from_counts(n_in, ins_in, mu, t)

        # Should be close (both are computing the same quantity, just different paths)
        rel_err = abs(es_out - es_in) / max(abs(es_out), 1.0)
        assert rel_err < 0.05, (
            f"Threshold discontinuity at mu={mu}: "
            f"E[S](outside)={es_out:.6f} vs E[S](inside)={es_in:.6f}")

    def test_monotone_convergence(self):
        """E[S] should converge smoothly as kappa -> 1."""
        mu = 0.1
        t = 1.0

        es_values = []
        kappas = [0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0]
        for kappa in kappas:
            lam = kappa * mu
            n, _ = _fb_counts_cond(lam, mu, t, self.x, self.y)
            _, _, es = bdi_stats_from_counts(n, lam, mu, t)
            es_values.append(es)

        # Check no wild oscillations (max deviation from trend < 5%)
        es_arr = np.array(es_values)
        median_es = np.median(es_arr)
        max_dev = np.max(np.abs(es_arr - median_es)) / max(abs(median_es), 1.0)
        assert max_dev < 0.05, (
            f"E[S] not smooth: values={es_arr}, max_dev={max_dev:.4f}")


# ---------------------------------------------------------------------------
# Autodiff verification
# ---------------------------------------------------------------------------

class TestAutodiffComparison:
    """Compare BDI stats with JAX autodiff of the smooth log-likelihood."""

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])

    @pytest.mark.parametrize("mu", [0.01, 0.1, 1.0])
    def test_autodiff_es_at_equal_rates(self, mu):
        """E[S] from bdi_stats_from_counts should match autodiff on smooth logP.

        At lambda=mu, E[S] = f'(mu) where f(lam) = cons + mu*dlogP/dmu
        - lam*dlogP/dlam - lam*T.  We verify the autodiff gives the same
        result as the production code.
        """
        t = 1.0
        n, _ = _fb_counts_cond(mu, mu, t, self.x, self.y)
        groups = transition_count_groups(n)
        cons = float(jnp.sum(n[:, I]) - jnp.sum(n[:, D]))

        # Production code
        _, _, es_prod = bdi_stats_from_counts(n, mu, mu, t)

        # Direct autodiff
        es_autodiff = _es_limit_analytic(groups, cons, mu, t, t)

        assert abs(es_prod - es_autodiff) < 1e-4 * max(abs(es_prod), 1.0), (
            f"Production vs autodiff mismatch at mu={mu}: "
            f"{es_prod:.6f} vs {es_autodiff:.6f}")

    @pytest.mark.parametrize("kappa", [0.5, 0.8, 0.95, 0.99, 1.0])
    def test_smooth_scores_match_analytic(self, kappa):
        """Smooth WFST scores should match analytic score derivatives."""
        from tkfmixdom.jax.core.bdi import _wfst_scores

        mu = 0.2
        t = 1.0
        ins = kappa * mu
        n, _ = _fb_counts_cond(ins, mu, t, self.x, self.y)
        groups = transition_count_groups(n)

        # Smooth scores via autodiff
        ls_smooth, ms_smooth = _wfst_scores_smooth(groups, ins, mu, t)

        # Analytic scores (gated with L'Hopital limit)
        ls_analytic, ms_analytic = _wfst_scores(groups, ins, mu, t)

        # At kappa far from 1, both should agree closely
        if abs(1 - kappa) > 0.1:
            assert abs(ls_smooth - float(ls_analytic)) < 0.01 * max(abs(ls_smooth), 1), \
                f"lam_score mismatch at kappa={kappa}"
            assert abs(ms_smooth - float(ms_analytic)) < 0.01 * max(abs(ms_smooth), 1), \
                f"mu_score mismatch at kappa={kappa}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases: very small/large rates, short/long times."""

    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])

    @pytest.mark.parametrize("mu", [1e-5, 1e-4, 1e-3])
    def test_very_small_rates(self, mu):
        """E[S] should be finite at very small equal rates."""
        n, _ = _fb_counts_cond(mu, mu, 1.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
        assert not math.isnan(es), f"E[S] NaN at mu={mu}"
        assert not math.isinf(es), f"E[S] inf at mu={mu}"
        assert es >= -1e-6, f"E[S]={es:.6g} < 0 at mu={mu}"

    @pytest.mark.parametrize("mu", [1.0, 5.0, 10.0])
    def test_large_rates(self, mu):
        """E[S] should be finite at large equal rates."""
        n, _ = _fb_counts_cond(mu, mu, 1.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
        assert not math.isnan(es), f"E[S] NaN at mu={mu}"
        assert not math.isinf(es), f"E[S] inf at mu={mu}"
        assert es >= -1e-6, f"E[S]={es:.6g} < 0 at mu={mu}"

    def test_very_short_time(self):
        """E[S] at t=0.01 with equal rates."""
        mu = 0.1
        n, _ = _fb_counts_cond(mu, mu, 0.01, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 0.01)
        assert not math.isnan(es)
        assert es >= -1e-6

    def test_long_time(self):
        """E[S] at t=100 with equal rates."""
        mu = 0.1
        n, _ = _fb_counts_cond(mu, mu, 100.0, self.x, self.y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, 100.0)
        assert not math.isnan(es)
        assert es >= -1e-6

    def test_single_position_alignment(self):
        """E[S] for a trivial S->M->E alignment at equal rates."""
        n_trans = jnp.zeros((5, 5))
        n_trans = n_trans.at[S, M].set(1.0)
        n_trans = n_trans.at[M, E].set(1.0)

        mu = 0.1
        eb, ed, es = bdi_stats_from_counts(n_trans, mu, mu, 1.0)
        assert not math.isnan(es)
        assert es >= -1e-6
        # Conservation: B - D = I_col - D_col = 0 - 0 = 0
        assert abs(eb - ed) < 1e-3, f"Conservation: E[B]-E[D]={eb-ed:.6g}"

    def test_insertion_only(self):
        """Count matrix with only insertion transitions."""
        n_trans = jnp.zeros((5, 5))
        n_trans = n_trans.at[S, I].set(1.0)
        n_trans = n_trans.at[I, I].set(2.0)
        n_trans = n_trans.at[I, E].set(1.0)

        mu = 0.1
        eb, ed, es = bdi_stats_from_counts(n_trans, mu, mu, 1.0)
        assert not math.isnan(es)
        assert es >= -1e-6


# ---------------------------------------------------------------------------
# Realistic FB counts
# ---------------------------------------------------------------------------

class TestRealisticCounts:
    """Test with realistic FB counts from various sequence pairs."""

    @pytest.mark.parametrize("x_arr,y_arr", [
        ([0, 1, 2, 3], [0, 1, 3]),           # deletion
        ([0, 1, 2], [0, 1, 2, 3]),            # insertion
        ([0, 1, 2, 3], [0, 1, 2, 3]),         # same length
        ([0], [0, 1, 2]),                      # short->long
        ([0, 1, 2, 3, 0, 1], [0, 1]),         # long->short
        ([0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 0, 1, 2, 3]),  # long pair
    ])
    def test_realistic_fb_counts(self, x_arr, y_arr):
        """BDI stats from FB on real sequence pairs at equal rates."""
        x = jnp.array(x_arr)
        y = jnp.array(y_arr)
        mu = 0.1
        t = 1.0

        n, _ = _fb_counts_cond(mu, mu, t, x, y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, t)

        assert not math.isnan(es), "E[S] is NaN"
        assert not math.isinf(es), "E[S] is inf"
        assert es >= -1e-6, f"E[S]={es:.6g} < 0"
        assert eb >= -1e-6, f"E[B]={eb:.6g} < 0"
        assert ed >= -1e-6, f"E[D]={ed:.6g} < 0"

        # Conservation
        cons = float(jnp.sum(n[:, I]) - jnp.sum(n[:, D]))
        err = abs((eb - ed) - cons)
        scale = max(abs(eb), abs(ed), 1.0)
        assert err < 1e-3 * scale, f"Conservation: err={err:.6g}"

    @pytest.mark.parametrize("mu,t", [
        (0.01, 0.5), (0.1, 1.0), (0.2, 2.0), (0.5, 0.5), (1.0, 0.1),
    ])
    def test_various_rate_time_combos(self, mu, t):
        """BDI stats at equal rates for various (mu, t) combinations."""
        x = jnp.array([0, 1, 2, 3, 0])
        y = jnp.array([0, 1, 3])

        n, _ = _fb_counts_cond(mu, mu, t, x, y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, t)

        assert not math.isnan(es), f"E[S] NaN at mu={mu}, t={t}"
        assert es >= -1e-6, f"E[S]={es:.6g} at mu={mu}, t={t}"


# ---------------------------------------------------------------------------
# Regression test: the original failure modes
# ---------------------------------------------------------------------------

class TestRegressionOldBugs:
    """Tests for the specific failure modes that motivated this fix."""

    def test_no_catastrophic_cancellation_near_equal(self):
        """The old code gave E[S]=-776 at mu=0.003 with Richardson extrapolation.
        The new code should give a sensible positive value.
        """
        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])

        for mu in [0.003, 0.001]:
            n, _ = _fb_counts_cond(mu, mu, 1.0, x, y)
            eb, ed, es = bdi_stats_from_counts(n, mu, mu, 1.0)
            assert es > 0, f"E[S]={es:.6g} at mu={mu} (should be positive)"
            assert not math.isnan(es)

    def test_near_equal_rates_not_catastrophic(self):
        """At kappa=0.99 (near but not exactly equal), E[S] should be sane.
        The old code with EQUAL_RATE_THRESHOLD=1e-4 would use the general
        formula at kappa=0.99, which is numerically unstable in float32.
        """
        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])
        mu = 0.1
        t = 1.0

        for kappa in [0.97, 0.98, 0.99, 0.995]:
            ins = kappa * mu
            n, _ = _fb_counts_cond(ins, mu, t, x, y)
            _, _, es = bdi_stats_from_counts(n, ins, mu, t)
            # Should be a reasonable positive value, not wildly negative
            assert es > 0, f"E[S]={es:.6g} at kappa={kappa}"
            assert es < 100, f"E[S]={es:.6g} too large at kappa={kappa}"


# ---------------------------------------------------------------------------
# Score derivative limits (from lhopital-limits.tex)
# ---------------------------------------------------------------------------

class TestScoreDerivativeLimits:
    """Verify score derivative limits from the paper (sec:score-limits)."""

    @pytest.mark.parametrize("mu,t", [(0.1, 1.0), (0.5, 2.0), (1.0, 0.5)])
    def test_beta_elasticity_limit(self, mu, t):
        """d(log beta)/d(log lam) -> (s+2)/(2(1+s)) at lam=mu.
        d(log beta)/d(log mu) -> -s/(2(1+s)) at lam=mu.
        (eq:logbeta-elasticity-limit)
        """
        from tkfmixdom.jax.core.bdi import score_derivatives
        s = mu * t
        derivs = score_derivatives(mu, mu, t)
        dl, dm = derivs['log_beta']
        elast_l = float(mu * dl)  # lambda * d/dlambda = d/d(log lambda)
        elast_m = float(mu * dm)

        expected_l = (s + 2) / (2 * (1 + s))
        expected_m = -s / (2 * (1 + s))

        assert abs(elast_l - expected_l) < 1e-4, \
            f"d(log beta)/d(log lam): got {elast_l:.6f}, expected {expected_l:.6f}"
        assert abs(elast_m - expected_m) < 1e-4, \
            f"d(log beta)/d(log mu): got {elast_m:.6f}, expected {expected_m:.6f}"

    @pytest.mark.parametrize("mu,t", [(0.1, 1.0), (0.5, 2.0), (1.0, 0.5)])
    def test_1mbeta_elasticity_limit(self, mu, t):
        """d(log(1-beta))/d(log lam) -> -s(s+2)/(2(1+s))
        d(log(1-beta))/d(log mu) -> s^2/(2(1+s))
        (eq:log1mbeta-elasticity-limit)
        """
        from tkfmixdom.jax.core.bdi import score_derivatives
        s = mu * t
        derivs = score_derivatives(mu, mu, t)
        dl, dm = derivs['log_1mbeta']
        elast_l = float(mu * dl)
        elast_m = float(mu * dm)

        expected_l = -s * (s + 2) / (2 * (1 + s))
        expected_m = s**2 / (2 * (1 + s))

        assert abs(elast_l - expected_l) < 1e-4, \
            f"d(log(1-beta))/d(log lam): got {elast_l:.6f}, expected {expected_l:.6f}"
        assert abs(elast_m - expected_m) < 1e-4, \
            f"d(log(1-beta))/d(log mu): got {elast_m:.6f}, expected {expected_m:.6f}"

    @pytest.mark.parametrize("mu,t", [(0.1, 1.0), (0.5, 2.0)])
    def test_1mgamma_elasticity_limit(self, mu, t):
        """d(log(1-gamma))/d(log lam) -> -s/(2(1+s))
        d(log(1-gamma))/d(log mu) -> (s+2)/(2(1+s)) - s*alpha/Phi
        (eq:log1mgamma-elasticity-limit)
        """
        from tkfmixdom.jax.core.bdi import score_derivatives
        s = mu * t
        alpha = float(tkf_alpha(mu, t))
        Phi = 1.0 - alpha
        derivs = score_derivatives(mu, mu, t)
        dl, dm = derivs['log_1mgamma']
        elast_l = float(mu * dl)
        elast_m = float(mu * dm)

        expected_l = -s / (2 * (1 + s))
        expected_m = (s + 2) / (2 * (1 + s)) - s * alpha / Phi

        assert abs(elast_l - expected_l) < 1e-4, \
            f"d(log(1-gamma))/d(log lam): got {elast_l:.6f}, expected {expected_l:.6f}"
        assert abs(elast_m - expected_m) < 1e-4, \
            f"d(log(1-gamma))/d(log mu): got {elast_m:.6f}, expected {expected_m:.6f}"


# ---------------------------------------------------------------------------
# M-step at equal rates
# ---------------------------------------------------------------------------

class TestMStepAtEqualRates:
    """M-step should work correctly when initial rates are equal."""

    def test_mstep_from_equal_rates(self):
        """M-step from lambda=mu should produce valid rates."""
        from tkfmixdom.jax.core.bdi import m_step_indel_quadratic

        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])
        mu = 0.1
        t = 1.0

        n, _ = _fb_counts_cond(mu, mu, t, x, y)
        eb, ed, es = bdi_stats_from_counts(n, mu, mu, t)
        L = float(jnp.sum(n[:, M]) + jnp.sum(n[:, D]))
        M_val = float(jnp.sum(n[:, E]))

        lam_new, mu_new = m_step_indel_quadratic(eb, ed, es, L, M_val, t)
        assert 0 < lam_new, f"lam_new={lam_new}"
        assert 0 < mu_new, f"mu_new={mu_new}"
        assert not math.isnan(lam_new)
        assert not math.isnan(mu_new)

    def test_em_iteration_from_equal_rates(self):
        """Full EM iteration starting from lambda=mu should improve LL."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
        from tkfmixdom.jax.dp.hmm import forward_backward_2d
        from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm
        from tkfmixdom.jax.core.bdi import m_step_indel_quadratic

        Q, pi = rate_matrix_jc69(4)
        mu = 0.15
        t = 1.0
        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])

        # Start near equal rates
        ins = 0.98 * mu
        lt, st, sm, _ = make_tkf91_pair_hmm(ins, mu, t, Q, pi)
        lp_old, _, n = forward_backward_2d(lt, st, x, y, sm, pi)

        eb, ed, es = bdi_stats_from_counts(n, ins, mu, t)
        L = float(jnp.sum(n[:, M]) + jnp.sum(n[:, D]))
        M_val = float(jnp.sum(n[:, E]))

        lam_new, mu_new = m_step_indel_quadratic(eb, ed, es, L, M_val, t)

        lt2, st2, sm2, _ = make_tkf91_pair_hmm(lam_new, mu_new, t, Q, pi)
        lp_new, _, _ = forward_backward_2d(lt2, st2, x, y, sm2, pi)

        # M-step should not decrease LL (allowing small tolerance)
        assert float(lp_new) >= float(lp_old) - 0.1, (
            f"LL decreased: {float(lp_old):.6f} -> {float(lp_new):.6f}")


# ---------------------------------------------------------------------------
# The closed-form second derivatives at lambda == mu (sec:second-derivatives).
#
# These pin `_score_second_derivatives` itself. Until they were added the only
# Python check on it was `test_vectors_on_disk_match_the_reference`, which
# compares a regenerated reference against the committed JSON: a wrong constant
# committed together with regenerated vectors passed the entire suite. The
# equivalent Rust test is `the_second_derivatives_agree_with_finite_differences`
# in `rust/tkf-train/src/lib.rs`; this is its twin, so neither language relies
# on the other for the only safety net.
# ---------------------------------------------------------------------------

_SECOND_DERIV_SETTINGS = [
    (0.0317, 1.0, 'fitted-rate'),
    (1.0, 1.0, 'unit'),
    (0.1, 0.01, 'short-branch'),
    (2.0, 3.0, 'large-s'),
    (1.0, 1e-3, 'small-s'),
]


@pytest.mark.parametrize('mu,t,name', _SECOND_DERIV_SETTINGS)
def test_second_derivatives_match_nested_autodiff(mu, t, name):
    """The closed-form table agrees with nested autodiff on the same log P.

    `_logP_wfst_smooth` is the independent route: it builds beta and gamma
    from the smooth reparameterization and lets JAX differentiate the
    expression tree, where `_score_second_derivatives` evaluates limit
    formulas in s = mu*t alone. The two share no algebra, so a single wrong
    constant in either shows up here. A one-digit change to K_lm's bracket
    (2s+5 -> 2s+4) moves this by 5% to 20%, far outside the tolerance.
    """
    from tkfmixdom.jax.core.bdi import (_logP_wfst_smooth,
                                        _score_second_derivatives)

    closed = _score_second_derivatives(mu, t)

    # One group at a time, so a cancellation between groups cannot hide a
    # wrong term. log_gamma is carried explicitly: it is multiplied by zero in
    # every committed stats vector, so the conformance suites never reach it.
    for idx, group in enumerate(_WFST_GROUPS):
        counts = [0.0] * 6
        counts[idx] = 1.0

        def logp(lam, m):
            return _logP_wfst_smooth(lam, m, t, *counts)

        d2_ll = float(jax.grad(jax.grad(logp, argnums=0), argnums=0)(mu, mu))
        d2_lm = float(jax.grad(jax.grad(logp, argnums=0), argnums=1)(mu, mu))

        got_ll, got_lm = (float(v) for v in closed[group])
        for got, want, which in ((got_ll, d2_ll, 'd2/dlam2'),
                                 (got_lm, d2_lm, 'd2/dlam dmu')):
            # Relative where the answer is large, absolute where it is small,
            # and NOT max(|want|, 1.0): that floor made the comparison absolute
            # for every entry below 1, so a log_gamma second derivative of the
            # wrong sign and size passed as long as it stayed small.
            #
            # log_gamma's mixed entry still gets its own bound, but the reason
            # inverted on 2026-12-29 and the bound tightened by four orders.
            # It used to be 2e-6 because the closed form took log gamma as the
            # complement of log(1-gamma), carrying a factor (1-gamma)/gamma
            # ~ 2/s against a bracket that cancels to O(s): against 250-digit
            # arithmetic that was off by 1.16e-6 relative at s=1e-3, 3.51e-04 at
            # 1e-4, 7.22e-01 at 1e-5 and 4.68e+02 at 1e-6, the last an answer
            # wrong by a factor of 470.
            #
            # log gamma = log N - log D is now differentiated directly instead,
            # which has no such factor and holds to 3.2e-16 over s from 1e-6 to
            # 10. So the closed form is now the MORE accurate route and what
            # this bound has to accommodate is autodiff's own error: 3.14e-10
            # relative at mu=1, t=1e-3 and 2.13e-10 at mu=0.1, t=1e-2, both
            # measured against 80-digit arithmetic. 1e-8 clears that with two
            # orders to spare while still catching a wrong term, a one-digit
            # change to the bracket moving this entry by 5% or more.
            if group == 'log_gamma' and which == 'd2/dlam dmu':
                tol = 1e-8 * abs(want) + 1e-17
            else:
                tol = 1e-9 * abs(want) + 1e-17
            assert abs(got - want) < tol, (
                f'{group} {which} at mu={mu}, t={t} ({name}): '
                f'closed form {got!r} against autodiff {want!r}')


def test_underflowing_gamma_does_not_amplify_the_clamp():
    """A vanishing gamma must not turn the 1e-30 floor into a 1e30 gain.

    Regression test. The complement rule divides by 1-x, and for log gamma
    x is 1-gamma, so 1-x is gamma itself. Clamping gamma to 1e-30 and then
    dividing gave a derivative of 1e30 times the right size: at lambda=mu=1,
    t=1e-18 with a D->I transition this returned E[S] = 2.5e23 where the true
    value is 2.3e-18, with no warning, since the downstream guard only fires
    on a negative E[S].

    What this pins is the table, not E[S] end to end. At s = 1e-18 the result
    is still wrong, by a different and older route: `_score_derivatives_general`
    forms gamma by a quotient that cancels to exactly zero there, so the FIRST
    derivative of log gamma saturates `ratio_gam`'s 1e-30 guard and returns
    5e11. That is one of the two defects the module docstring lists as
    outstanding, and the repair was measured and rejected (see CLAUDE.md). The
    difference the guard here makes is that the failure is now loud: E[S] comes
    back negative and the conservation check fires, where 2.5e23 was positive
    and consistent-looking and tripped neither.
    """
    from tkfmixdom.jax.core.bdi import (_score_second_derivatives,
                                        tkf91_stats_from_counts)

    n = np.zeros((5, 5))
    for a, b in zip([S, D, I, M, E][:-1], [S, D, I, M, E][1:]):
        n[a][b] += 1.0
    for state in (M, I, D):  # the limit presumes a flow
        assert abs(n[:, state].sum() - n[state, :].sum()) < 1e-12

    # The table itself: every entry finite and of ordinary size, where the
    # clamped form gave -2.5e23 for log_gamma's d2/dlam2.
    table = _score_second_derivatives(1.0, 1e-18)
    for group, pair in table.items():
        for which, value in zip(('d2/dlam2', 'd2/dlam dmu'), pair):
            value = float(value)
            assert math.isfinite(value), f'{group} {which} is not finite'
            assert abs(value) < 1e6, (
                f'{group} {which} = {value}: the 1e-30 floor is amplifying '
                f'again (log_gamma read -2.5e23 before the guard went in)')

    # End to end. This used to need a warning: the gamma group's complement was
    # formed as 1 - (1 - gamma), which annihilates at gamma = 5e-19, so the
    # second derivative came back 0 where it is -1/lam^2, the 1/lam in
    # d log gamma/d lam had nothing to cancel against, and E[S] was -1.0 for a
    # count matrix that conserves flow. With the accurate gamma handed to
    # `_complement` the answer is of the right size, and no guard fires.
    #
    # It is not of the right sign. The true E[S] here is 2.33e-18, and reaching
    # an O(t) answer from O(1) terms at t = 1e-18 asks f64 for eighteen digits
    # of cancellation, which is its whole budget. That floor is conditioning,
    # not a defect, so the bound below is on magnitude alone.
    _, _, E_S = (float(v)
                 for v in tkf91_stats_from_counts(n, 1.0, 1.0, 1e-18))
    assert math.isfinite(E_S)
    assert abs(E_S) < 1e-15, (
        f'E_S = {E_S}: the gamma complement is cancelling again '
        f'(this read -1.0 before the accurate gamma went in, and 2.5e23 '
        f'before the clamp guard above it)')


def test_gamma_has_finite_gradients_over_the_whole_grid():
    """Every discarded branch of `tkf_gamma` must stay in range.

    Regression test, and the only kind that would have caught this: the value
    was right everywhere while the gradient was NaN over half the grid.
    `_G_diff` computes three exact forms and selects one with `jnp.where`, which
    evaluates both sides. Two of the three overflow outside their own region
    (`exp(u)` and `_expm1_ratio2(m)` past 709.78, the 35-term power of m past
    m ~ 1.1e9), and an `inf` that the forward pass discards still reaches the
    backward pass as a NaN. At lambda=0.99998, mu=1, t=800 gamma was correct to
    8e-17 with all three partials NaN; 550 of the 1001 cells below carried a
    non-finite gradient. `train/tkf92_adam_fb.py` differentiates this path, so
    that is a NaN in a training step with no value-level symptom.

    The grid is the one `tkf_beta`'s docstring already cites.
    """
    from tkfmixdom.jax.core.bdi import tkf_gamma

    grad = jax.grad(tkf_gamma, argnums=(0, 1, 2))
    bad = []
    for lam in np.logspace(-6, 6, 13):
        for mu in np.logspace(-6, 6, 13):
            if lam > mu:
                continue
            for t in np.logspace(-4, 6, 11):
                value = float(tkf_gamma(float(lam), float(mu), float(t)))
                assert 0.0 <= value <= 1.0, (
                    f'gamma = {value} at lambda={lam:g}, mu={mu:g}, t={t:g}')
                partials = [float(v) for v in grad(float(lam), float(mu),
                                                   float(t))]
                if not all(math.isfinite(v) for v in partials):
                    bad.append((lam, mu, t, partials))
    assert not bad, (
        f'{len(bad)} of the grid cells give a non-finite gamma gradient, '
        f'first at lambda={bad[0][0]:g}, mu={bad[0][1]:g}, t={bad[0][2]:g}: '
        f'{bad[0][3]}')

    # The point from the report, named so a future reader can find it.
    partials = [float(v) for v in grad(0.99998, 1.0, 800.0)]
    assert all(math.isfinite(v) for v in partials), partials


@pytest.mark.parametrize('mu', [0.0317, 1.0, 10.0])
def test_gamma_is_zero_at_zero_time(mu):
    """At t=0 the second-derivative table must use gamma=0, not gamma=1.

    `tkf_gamma` carries a |Phi| < 1e-30 -> 0 branch because 0 is the t -> 0
    limit. An inlined quotient returns 1 there instead, which is a sign
    inversion; the same inversion was a real bug in the Rust port once, and
    the `zero-time` case in `bdi_primitives` pins the primitive against it.
    This pins the second-derivative table's own copy.
    """
    from tkfmixdom.jax.core.bdi import _score_second_derivatives, tkf_gamma

    assert float(tkf_gamma(mu, mu, 0.0)) == 0.0

    table = _score_second_derivatives(mu, 0.0)
    for group, (d_ll, d_lm) in table.items():
        assert math.isfinite(float(d_ll)) and math.isfinite(float(d_lm)), (
            f'{group} is not finite at t=0: {(float(d_ll), float(d_lm))}')


def test_d2_log_gamma_survives_small_s():
    """The mixed log gamma entry holds its digits as s = mu*t goes to zero.

    This is the regression test for the complement route, which was replaced on
    2026-12-29. That route reached d2 log gamma/dlam dmu from log(1-gamma) by
    the chain rule, picking up a factor (1-gamma)/gamma ~ 2/s against a bracket
    that cancels to O(s); the error therefore grew as 1/s, reaching 7.22e-01 at
    s = 1e-5 and 4.68e+02 at 1e-6, an answer wrong by a factor of 470. Every
    test in this file passed throughout, because they compare the two
    implementations and the other route is autodiff, which loses its own digits
    in the same place.

    So this one does not compare implementations. It checks the RATE at which
    the code approaches the exact small-s limits, which is the signature a
    cancelling implementation cannot fake: the mixed entry approaches 17t^2/36
    from below as O(s), so the relative gap divided by s must hold steady as s
    falls, and the lambda^2 entry approaches -1/mu^2 as O(s^2). A route losing
    digits as 1/s produces a ratio that grows by a decade per decade instead.
    """
    from tkfmixdom.jax.core.bdi import _score_second_derivatives

    t = 1e-3
    limit_lm = 17.0 * t * t / 36.0

    ratios = []
    for mu in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        s = mu * t
        d2 = _score_second_derivatives(mu, t)
        got_ll, got_lm = (float(v) for v in d2['log_gamma'])

        rel_lm = abs(got_lm - limit_lm) / abs(limit_lm)
        ratios.append(rel_lm / s)

        # O(s^2) for this one, so it is tiny over the whole range.
        limit_ll = -1.0 / (mu * mu)
        rel_ll = abs(got_ll - limit_ll) / abs(limit_ll)
        assert rel_ll < 1e-8, (
            f'd2 log gamma/dlam2 at mu={mu}, t={t} (s={s:.0e}) is {got_ll!r} '
            f'against the limit -1/mu^2 = {limit_ll!r}: {rel_ll:.3e} relative, '
            f'where the limit is approached as O(s^2) and so should be exact '
            f'to about {s * s:.0e}')

    # Measured 1.396 at every one of the five decades. A constant ratio is the
    # whole point: bound it on both sides, since a ratio that COLLAPSES would
    # mean the limit is being substituted rather than approached, and one that
    # GROWS is the cancellation coming back.
    for mu_exp, ratio in zip(range(1, 6), ratios):
        assert 1.0 < ratio < 2.0, (
            f'the gap to 17t^2/36 is {ratio:.4f} times s at mu=1e-{mu_exp}, '
            f't={t}; it is 1.396 at every decade from s=1e-4 to 1e-8 when the '
            f'limit is approached at the right order. The full set was '
            f'{[round(r, 4) for r in ratios]}')
    assert max(ratios) - min(ratios) < 1e-3, (
        f'the ratio should be flat across decades, and is {ratios}')


def test_the_gamma_bracket_matches_exact_arithmetic():
    """`_gamma_d2_bracket` against 120-digit arithmetic, on both sides of its seam.

    B(s) = (1/2 - s/6) - e^-s (1/2 + s/3 + s^2/12) vanishes to fourth order, so
    the direct form keeps nothing at the small end: at s=1e-3 the answer is
    -6.9e-15 out of terms of size 1/2, which is every digit gone. These pin that
    the series is reached and that the two branches meet.

    The s=2 case is here because it caught a real inaccuracy. The table ran to
    twenty terms, which gives 2.66e-14 there against 2.70e-16 at twenty-four, and
    s=2 is an ordinary point (mu=2 at t=1). The twin of this test in
    `rust/tkf-train/src/scores.rs` found it in both implementations at once.
    """
    from tkfmixdom.jax.core.bdi import _gamma_d2_bracket

    for s, want in ((1e-3, -6.940279166336041e-15),
                    (0.5, -3.2316188576881206e-4),
                    (2.0, -3.6336258188252368e-2),
                    (5.0, -3.6196960807944656e-1)):
        got = float(_gamma_d2_bracket(s))
        rel = abs(got - want) / abs(want)
        assert rel < 1e-14, f'B({s}) = {got!r} against {want!r}, {rel:.3e} relative'


def test_the_gamma_bracket_branches_agree_where_they_meet():
    """The series and direct forms of B(s) agree at the seam.

    Both are evaluated AT the seam, not either side of it. Sampling
    `seam - 1e-12` against `seam + 1e-12` measures the function's own slope
    across that interval, which is 3e-12 relative here and swamps any step; the
    first version of the Rust twin did that and failed on correct code.
    """
    import math
    from tkfmixdom.jax.core.bdi import (_gamma_d2_bracket,
                                        _GAMMA_BRACKET_COEFFS,
                                        _GAMMA_BRACKET_SEAM)

    s = _GAMMA_BRACKET_SEAM
    series = _GAMMA_BRACKET_COEFFS[-1]
    for c in reversed(_GAMMA_BRACKET_COEFFS[:-1]):
        series = series * s + c
    from_series = s * s * s * s * series / 12.0

    alpha = math.exp(-s)
    from_direct = (0.5 - s / 6.0) - (0.5 * alpha + alpha * s / 3.0
                                     + (alpha * s) * (s / 12.0))

    rel = abs(from_series - from_direct) / abs(from_direct)
    assert rel < 1e-14, (
        f'the branches disagree by {rel:.3e} at s={s}: series {from_series!r} '
        f'against direct {from_direct!r}')
    # And the function itself takes the series side there.
    assert abs(float(_gamma_d2_bracket(s)) - from_series) < 1e-18


def test_the_second_derivatives_stay_finite_at_large_s():
    """N stays finite and accurate as s = mu*t grows.

    Regression test for a NaN this function briefly carried. N was taken only
    as s(Phi - s*R2), which cancels as s grows and reaches exactly zero from
    s = 7.19e15; dividing by N^2 then gave NaN for both log gamma entries. The
    answer is unharmed right up to that point, alpha = e^-s suppressing the
    terms N divides, so no value-level test on a sane grid catches it. A
    math-verifier review found it; N is now taken by complementary forms either
    side of s = 1.

    Past s = 1e100 the entries are genuinely unrepresentable, being O(t^2), so
    the sweep stops there.
    """
    import numpy as np
    from tkfmixdom.jax.core.bdi import _score_second_derivatives

    for e in (12, 15, 16, 17, 20, 50, 100):
        d2 = _score_second_derivatives(1.0, 10.0 ** e)
        for key in ('log_gamma', 'log_1mbeta', 'log_beta', 'log_1mgamma'):
            for i, which in enumerate(('d2/dlam2', 'd2/dlam dmu')):
                v = float(d2[key][i])
                assert np.isfinite(v), f'{key} {which} is {v!r} at s=1e{e}'


def test_the_two_numerator_forms_agree_where_they_meet():
    """The two forms of N agree at their crossover, s = 1.

    Both are 9.4e-17 there, so a disagreement means an arm is wrong rather than
    imprecise. Evaluated AT the crossover, for the reason the bracket's seam
    test gives.
    """
    import math
    from tkfmixdom.jax.core.bdi import _expm1_ratio2

    s = 1.0
    phi = -math.expm1(-s)
    small = s * (phi - s * float(_expm1_ratio2(-s)))
    large = phi - s * math.exp(-s)
    assert abs(small - large) / abs(large) < 1e-15, (
        f'the two forms of N differ at s={s}: {small!r} against {large!r}')
    # 1 - (1+s)e^-s at s = 1 is 1 - 2/e.
    assert abs(large - (1.0 - 2.0 / math.e)) / (1.0 - 2.0 / math.e) < 1e-15


def test_log_one_minus_beta_matches_exact_arithmetic():
    """log(1-beta)'s second derivatives, against 150-digit arithmetic.

    These are exactly minus the log D pair: with u = (mu-lambda)t, the identity
    u*r = expm1(u) gives 1-beta = e^u/(1+mu*t*r), so
    log(1-beta) = u + log Phi - log D, and u is linear in lambda while Phi has
    no lambda. The group took the complement chain rule until 2026-12-29 and
    lost digits the same way log gamma did, reaching 1.0 relative at s=1e-8.
    """
    from tkfmixdom.jax.core.bdi import _score_second_derivatives

    for mu, t, want_ll, want_lm in (
            (1.0, 1.0, -1.0416666666666667e-1, 2.2916666666666666e-1),
            (0.0317, 1.0, -1.000597385455454e-2, 4.797520307333424e-1),
            (1.0, 0.1, -2.8236914600550964e-4, 4.414600550964187e-3),
            (2.0, 1.0, -1.111111111111111e-1, 1.6666666666666666e-1),
            (1.0, 1e-3, -3.327508322513318e-10, 4.993342488347483e-7)):
        got = _score_second_derivatives(mu, t)['log_1mbeta']
        for g, want, which in ((float(got[0]), want_ll, 'd2/dlam2'),
                               (float(got[1]), want_lm, 'd2/dlam dmu')):
            rel = abs(g - want) / abs(want)
            assert rel < 1e-13, (
                f'log_1mbeta {which} at mu={mu}, t={t}: {g!r} against '
                f'{want!r}, {rel:.3e} relative')


def test_the_gamma_mu_derivative_matches_exact_arithmetic():
    """d log(1-gamma)/dmu and d log gamma/dmu, against 200-digit arithmetic.

    The textbook form 1/mu + dlog_beta_dm - t*alpha/Phi cancels its first and
    third terms as mu*t falls, Phi being about mu*t there, so the pair has to
    reach an O(t^2) answer out of two O(1/mu) terms. It is (Phi - mu*t*alpha)
    /(mu*Phi) exactly, whose numerator is m^2*(1 - (1+m)*R2(-m)) for m = mu*t,
    and that form carries no subtraction.

    This was the second of the two defects CLAUDE.md recorded as surviving. It
    was found by the delete-then-insert conformance case, the first vector in
    the suite to weight the gamma groups at all: at lambda=0.001, mu=0.002,
    t=0.1 this entry was wrong by 1.60e-08 while every other entry of the table
    sat at machine precision.
    """
    from mpmath import mp, mpf, expm1, exp, log
    from tkfmixdom.jax.core.bdi import score_derivatives

    mp.dps = 200

    def truth(lam, mu, t, key):
        L, T = mpf(lam), mpf(t)

        def f(m):
            Phi = -expm1(-m * T)
            u = (m - L) * T
            r = expm1(u) / u if u != 0 else mpf(1)
            mr = m * T * r
            gam = 1 - mr / ((1 + mr) * Phi)
            return log(1 - gam) if key == 'log_1mgamma' else log(gam)

        h = mpf(mu) * mpf('1e-60')
        M = mpf(mu)
        return (f(M + h) - f(M - h)) / (2 * h)

    # Spans the seam at m = mu*t = 1 and four decades either side of it.
    settings = [(0.001, 0.002, 0.1), (0.001, 0.002, 1e-3), (0.0311, 0.0317, 0.4),
                (0.05, 0.05, 1e-4), (0.9, 1.0, 1.0), (0.9, 1.0, 2.0),
                (1.0, 2.0, 1e-5)]
    # kappa is swept as well as mu and t. Without it the corner where the old
    # form failed by 2.37e+04 is never reached: it needs small mu*t AND small
    # kappa together, and every setting above has kappa of 0.5 or more.
    for m_exp in (-12, -10, -8, -4, -1):
        for mu in (1e-3, 1.0, 1e3):
            for kap in (1.0 - 1e-8, 0.5, 1e-3, 1e-8):
                settings.append((kap * mu, mu, (10.0 ** m_exp) / mu))
    worst = 0.0
    for lam, mu, t in settings:
        got = score_derivatives(lam, mu, t)
        for key in ('log_1mgamma', 'log_gamma'):
            want = truth(lam, mu, t, key)
            have = mpf(float(got[key][1]))
            rel = float(abs(have - want) / abs(want))
            worst = max(worst, rel)
            assert rel < 1e-14, (
                f'{key} d/dmu at lam={lam}, mu={mu}, t={t}: {float(have)!r} '
                f'against {float(want)!r}, {rel:.3e} relative')
    # Measured worst 3.9e-16 over 72 settings spanning mu*t from 1e-12 to 1,
    # mu over six decades and kappa down to 1e-8, so the bound has four orders
    # of room. It was 1e-9 for part of 2026-12-30, when this entry was still
    # `mu_pair + dlog_beta_dm`: that form is exact algebra whose two halves are
    # about +t/2 and -t/2, so it lost everything as mu*t fell, reaching
    # **2.37e+04 relative** at mu*t = 1e-12, kappa = 1e-8. A flat assertion
    # passed only because the settings here avoided that corner, which is the
    # argument for sweeping kappa and not just mu and t.
    assert worst < 1e-14, f'worst was {worst:.3e}'


def test_the_gamma_mu_pair_is_finite_in_value_and_gradient():
    """The seamed pair stays finite, both ways, over a wide grid.

    `jnp.where` evaluates both sides, and this file has a history of a correct
    value with a NaN gradient from the branch the forward pass discards
    (`_G_diff`, fixed 2026-12-29). The claim for this seam is that no clamp is
    needed, neither branch going out of range outside its own region: the
    direct one tends to 1/mu - 1/mu and the series one to a 1/m^2 ratio. That
    claim is only worth anything if the gradient is checked too.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from tkfmixdom.jax.core.bdi import score_derivatives

    def entry(mu, t, key, i):
        return score_derivatives(0.5 * mu, mu, t)[key][i]

    bad = []
    for mu in np.logspace(-8, 8, 17):
        for t in np.logspace(-8, 8, 17):
            for key in ('log_1mgamma', 'log_gamma'):
                g = float(jax.grad(entry, argnums=0)(float(mu), float(t), key, 1))
                v = float(entry(float(mu), float(t), key, 1))
                if not (np.isfinite(g) and np.isfinite(v)):
                    bad.append((float(mu), float(t), key, v, g))
    assert not bad, (
        f'{len(bad)} of 578 cells non-finite, first five: {bad[:5]}')


def test_the_gamma_mu_derivative_survives_kappa_above_one():
    """kappa > 1 must not reach the Bernoulli series.

    The series converges only for |x| < 2*pi, and 0 <= u <= m holds exactly
    when lambda <= mu. Past that u goes negative without bound while m stays
    under the seam, so a branch chosen on m alone sends kappa > 1 into a series
    outside its radius. With u clamped into range the result is not a visible
    divergence but a plausible wrong number: at lambda=5, mu=0.5, t=1 it
    returned 0.0801 against a true 0.4506, 82% wrong, and
    tkf91_stats_from_counts turned that into ordinary-looking B, D and S.

    The model forbids kappa > 1 and no conformance vector covers it: lambda > mu
    appears in none of the 332 cases of the three statistics suites. The public
    entry point accepts it anyway, so it is tested here. The lambda session
    found this.
    """
    from mpmath import mp, mpf, expm1, log
    from tkfmixdom.jax.core.bdi import score_derivatives

    mp.dps = 200

    def truth(lam, mu, t):
        L, T = mpf(lam), mpf(t)

        def f(m):
            Phi = -expm1(-m * T)
            u = (m - L) * T
            r = expm1(u) / u if u != 0 else mpf(1)
            mr = m * T * r
            return log(mr / ((1 + mr) * Phi))

        h = mpf(mu) * mpf('1e-60')
        M = mpf(mu)
        return (f(M + h) - f(M - h)) / (2 * h)

    # u = (mu - lam)*t ranges from -1e-6 to -99 here, spanning the series'
    # radius of convergence at |u| = 2*pi and well past it.
    # **The first version of this test sampled m = mu*t in [0.4, 1] only, and
    # so was blind to the defect the fix for it introduced.** Selecting the
    # series on `u >= 0` sent every kappa > 1 to the sum, which subtracts two
    # O(1/mu) terms and so loses as 1/(kappa*m^2): at lam=1.5e-3, mu=1e-3,
    # t=1e-6 that returned -5.74e-14 against a true 6.25e-16, 9284% wrong and
    # the wrong sign. All eight original settings passed at 6.6e-16 throughout.
    # The small-m rows below are the ones that matter; a review found them.
    for lam, mu, t in ((5.0, 0.5, 1.0), (1.0, 0.5, 1.0), (10.0, 0.5, 1.0),
                       (2.0, 1.0, 0.5), (0.5, 0.4, 1.0), (100.0, 1.0, 1.0),
                       (0.5, 0.499999, 1.0), (7.0, 1.0, 1.0),
                       # small m, where the sum is catastrophic
                       (1.5e-3, 1e-3, 1e-6), (1.5, 1.0, 1e-9),
                       (1.000001, 1.0, 1e-9), (2.0, 1.0, 1e-6),
                       (10.0, 1.0, 1e-6), (1.5, 1.0, 1e-3),
                       (1e6, 1.0, 1e-9),
                       # just above the old m seam, small kappa
                       (1e-8, 1.0, 2.0), (1e-16, 1.0, 2.0)):
        want = truth(lam, mu, t)
        got = mpf(float(score_derivatives(lam, mu, t)['log_1mgamma'][1]))
        rel = float(abs(got - want) / abs(want))
        assert rel < 1e-13, (
            f'kappa = {lam / mu:g} at lam={lam}, mu={mu}, t={t}: '
            f'{float(got)!r} against {float(want)!r}, {rel:.3e} relative')


def test_the_gamma_mu_derivative_over_a_seam_crossing_grid():
    """One dense grid that crosses every seam this entry has.

    Each of the three rounds this expression took failed outside the points its
    own test sampled: the first asserted 1e-9 on a grid with kappa >= 0.5 and
    passed on code losing four orders; the second measured kappa > 1 only at
    m in [0.4, 1] and passed on code wrong by 9284% at m = 1e-9. This grid
    crosses m = 2 and |u| = 2 (the branch seam), m = 1 (nothing now, but the
    old seam), kappa = 1 and kappa > 1, with m over twelve decades and kappa
    over eighteen. The lambda session asked for it.

    **Every figure below is the worst over THIS grid, not a bound on the
    function.** Reading such a number as a bound is what let rounds two and
    three ship: each quoted a worst case measured on the settings its own fix
    was developed against. A wider grid has twice moved one of them by orders.

    Three bounds, one per region, each set from a measurement rather than from
    a round number:

    - Inside `(m <= 2) & (|u| <= 2)` the series is checked RELATIVELY at
      1e-14, against a measured 7.81e-16 worst (m = 2, kappa = 1e-16).
    - `m <= 2` with `|u| > 2`, which is `kappa > 1 + 2/m`, is also checked
      relatively, at 1e-13 against a measured 8.27e-15. The sum is sound here;
      it just sits outside the series' radius.
    - `m > 2` is checked ABSOLUTELY, in units of t, at **3e-15** against a
      measured **7.84e-16** (3.5 ulp, at m-2 = 1.3e-11, kappa = 0.937,
      mu = 0.187). That figure stood here as 1.49e-16 until a review searched
      near the seam rather than on a log grid, which left the old 1e-15 bound
      1.28x from failing. The structural reason a few ulp of t is the right
      scale: `1 + mr = e^u + lam*t*r >= e^u`, so `e^u/(1+mr) <= 1`, and
      `T(x)` is in (0,1) for every real x, so both halves are bounded by t
      whatever m, kappa, mu and t do.

      **Its relative error is unbounded there and the test deliberately does
      not check it**, reaching 2.78e+06 at m = 20, kappa = 1e-16. The quantity
      is proportional to kappa in that region, so the absolute error stays at
      one ulp of t while the relative error is whatever kappa makes it. Two
      successive versions of CLAUDE.md understated this, as "1.3e-07 at m = 5,
      kappa = 1e-8" and before that as exponential smallness, both being what a
      grid stopping at kappa = 1e-8 sees. A cancellation-free third form
      exists; see the comment at the assembly for why it is not adopted.
    """
    import numpy as _np
    from mpmath import mp, mpf, expm1, log
    from tkfmixdom.jax.core.bdi import score_derivatives

    mp.dps = 120

    def truth(lam, mu, t):
        L, T = mpf(lam), mpf(t)

        def f(m):
            Phi = -expm1(-m * T)
            u = (m - L) * T
            r = expm1(u) / u if u != 0 else mpf(1)
            mr = m * T * r
            return log(mr / ((1 + mr) * Phi))

        h = mpf(mu) * mpf('1e-40')
        M = mpf(mu)
        return (f(M + h) - f(M - h)) / (2 * h)

    ms = [10.0 ** k for k in _np.arange(-12.0, 0.1, 1.5)]
    ms += [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 20.0]
    # **kappa must reach far past 100.** `|u| > 2` with `m <= 2` requires
    # kappa > 1 + 2/m, so a grid stopping at 100 structurally excludes every
    # m below 0.0202 from that region: its 24 live cells sat at seven (m, kappa)
    # pairs and the 1e-13 bound below could not fail. A review found the region
    # reaches 122% with the wrong sign at m = 1e-16, which needs kappa ~ 2e16.
    kappas = [1e-16, 1e-12, 1e-8, 1e-4, 0.5, 1.0, 1.0 + 1e-7, 1.5, 3.0, 100.0,
              1e6, 1e14, 2e16]

    # **mu has to span more than three decades.** It was {1e-3, 1, 1e3}, which
    # hid a floor on `del_rate` that corrupted selected values below 1e-150:
    # 180% wrong at mu=1e-151 and 2.44e+03 at mu=1e-200, the one error in this
    # entry that reached E[B], E[D] and E[S].
    worst_series, worst_sum, checked = 0.0, 0.0, 0
    n_series = n_wide_u = n_large_m = 0
    for mu in (1e-3, 1.0, 1e3, 1e-151, 1e-200):
        for m_t in ms:
            for kappa in kappas:
                t = m_t / mu
                lam = kappa * mu
                u = (mu - lam) * t
                want = truth(lam, mu, t)
                if want == 0 or not _np.isfinite(float(want)):
                    continue
                got = mpf(float(score_derivatives(lam, mu, t)['log_1mgamma'][1]))
                checked += 1
                if m_t <= 2.0:
                    rel = float(abs(got - want) / abs(want))
                    worst_series = max(worst_series, rel)
                    if abs(u) <= 2.0:
                        n_series += 1
                    else:
                        n_wide_u += 1
                    # Inside the radius the series runs; outside it the sum
                    # does, and both are sound relatively below m = 2.
                    bound = 1e-14 if abs(u) <= 2.0 else 1e-13
                    assert rel < bound, (
                        f'm={m_t:g}, kappa={kappa:g}, mu={mu:g}, '
                        f'|u|={abs(u):.3g}: {rel:.3e} relative')
                else:
                    n_large_m += 1
                    per_t = float(abs(got - want)) / t
                    worst_sum = max(worst_sum, per_t)
                    assert per_t < 3e-15, (
                        f'm={m_t:g}, kappa={kappa:g}, mu={mu:g}: '
                        f'{per_t:.3e} absolute per unit t')

    # Per-region counts, not one loose total: `checked > 250` on a 540-cell
    # grid tolerated 54% attrition, so half the grid could go dark unnoticed.
    assert n_series > 400, f'only {n_series} series-region points were live'
    assert n_wide_u > 60, f'only {n_wide_u} wide-|u| points were live'
    assert n_large_m > 300, f'only {n_large_m} large-m points were live'


def test_the_gamma_mu_derivative_has_finite_gradients_across_the_seams():
    """Value and gradient finite across the same seams.

    `jnp.where` evaluates both sides, so a correct value can carry a NaN
    gradient from the branch the forward pass throws away, which is this
    file's oldest lesson. Two such regions were found by review after a
    2070-cell grid of mine came back clean: `_expm1_ratio2`'s discarded Horner
    polynomial overflowing for kappa > 1 with |u| past 6.4e31, and the series
    branch's own prefactor overflowing for m past 1e94. Both are closed.

    **The exception predicate this test used to carry fired on none of its
    cells.** It excluded `|(mu-lam)*t| > 1e154`, said six cells were known to
    remain, and so documented an exception that could not trigger; a review
    measured zero exclusions out of 768. It also named the wrong quantity. The
    non-finite region is set by **t**, through the `t^2` in the mu-derivative
    of `t*alpha/Phi`, which overflows past t ~ 1.34e154 wherever alpha has not
    underflowed: at mu=2e-300, t=1e300, kappa=0.5 that product is 1.0 and the
    gradient is NaN, so a t-widened grid would have escaped the old predicate
    entirely.

    The grid is now stepped so that `m = mu*t` lands at 2, just above it, and
    at 1e4, which no earlier version reached: mu stepped by 1e20 and t by 1e10,
    so m only took powers of ten in steps of ten and the sum branch was never
    gradient-checked near its own seam.
    """
    import numpy as _np
    import jax
    from tkfmixdom.jax.core.bdi import score_derivatives

    def entry(lam, mu, t):
        return score_derivatives(lam, mu, t)['log_1mgamma'][1]

    grad = jax.jit(jax.grad(entry, argnums=(0, 1, 2)))

    # The exception is on t, which is what actually governs it: the
    # mu-derivative carries t^2 and overflows past t ~ 1.34e154. Stated as a
    # predicate so a failure anywhere else still fails the test.
    def known_bad(lam, mu, t):
        del lam, mu
        return t > 1e154

    bad, checked, excluded = [], 0, 0
    for mu in [10.0 ** k for k in range(-160, 61, 20)]:
        # t values chosen so m = mu*t lands on the sum branch's own seam and
        # just above it, as well as spanning the decades.
        ts = [10.0 ** k for k in range(-10, 61, 10)]
        ts += [2.0 / mu, 2.001 / mu, 10.0 / mu, 1e4 / mu]
        for t in ts:
            for kappa in (1e-100, 1e-8, 0.5, 1.0, 1.0 + 1e-8, 2.0, 1e10, 1e32):
                lam = kappa * mu
                if not _np.isfinite(lam) or not _np.isfinite(t):
                    continue
                if known_bad(lam, mu, t):
                    excluded += 1
                    continue
                checked += 1
                value = float(entry(lam, mu, t))
                grads = [float(g) for g in grad(lam, mu, t)]
                if not (_np.isfinite(value) and all(_np.isfinite(grads))):
                    bad.append((lam, mu, t))

    assert not bad, f'{len(bad)} of {checked} cells non-finite, e.g. {bad[:3]}'
    assert checked > 500, f'only {checked} cells were live'
    # The predicate must earn its place: if it excludes nothing it is documenting
    # an exception that cannot trigger, which is what the last version did.
    assert excluded > 0, 'the t exception excluded nothing; delete it or widen'

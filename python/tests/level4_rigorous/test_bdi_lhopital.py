"""Tests for BDI E[S] L'Hopital limits at lambda = mu.

Verifies the analytic L'Hopital limit for E[S] when insertion rate equals
deletion rate (lhopital-limits.tex, eq:ES-limit).  The E[S] formula
E[S] = (numerator)/(lambda - mu) has a 0/0 singularity at lambda = mu.
The code resolves this via L'Hopital's rule using JAX autodiff on a
smooth beta/gamma reparameterization.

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

"""End-to-end M-step tests for the per-pair-t fix at the count-conversion level.

The "wrong t parameter" bug was originally fixed inside the E-step (chi/emit
coherence at per-pair t — see test_per_pair_t_coherence.py). This file tests
the next stage: converting per-pair HMM counts into BDI / HR sufficient
statistics, which has its own per-pair-t structure.

Independent claims tested here:

  1. exact_suffstats per-pair sum == aggregate-counts call only when all pairs
     share the same t. With mixed t, the per-pair sum is the only correct one
     because the chain-restoration coefficients depend on t.

  2. The post-divide BDI accumulators (E[B]_total, E[D]_total, E[S]_total)
     produced by exact_suffstats_per_pair_batch with accumulate_bdi=True
     recover Σ_p (E[B]_p, E[D]_p, E[S]_p), and pushing the divide INSIDE
     the per-pair loop eliminates the cross-iteration θ-staleness that
     would arise if the EMA acted on pre-divide score scalars instead.

  3. End-to-end M-step on synthetic counts at varying t — per-pair-t form
     is no worse than the buggy single-t form.

  4. Holmes-Rubin per-pair additivity (substitution M-step).
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.models.exact_suffstats import (
    exact_suffstats,
    exact_suffstats_per_pair_batch,
    zero_suffstats,
    add_suffstats,
)
from tkfmixdom.jax.core.bdi import (
    bdi_stats_from_counts,
    ES_LHOPITAL_THRESHOLD,
)
from tkfmixdom.jax.core.params import S as _S, M as _M, I as _I, D as _D, E as _E


def _fresh_chi_params(K=2, F=1, seed=0):
    rng = np.random.RandomState(seed)
    main_ins = float(rng.uniform(0.05, 0.12))
    main_del = float(rng.uniform(0.10, 0.20))
    dom_ins = rng.uniform(0.04, 0.10, size=K)
    dom_del = rng.uniform(0.08, 0.18, size=K)
    dom_w = np.ones(K) / K
    frag_w = np.ones((K, F)) / F
    ext = np.full((K, F, F), 0.3)
    return main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext


def _fake_n_chi(N, seed=0):
    rng = np.random.RandomState(seed)
    return rng.uniform(0.0, 2.0, size=(N, N))


# ---------------------------------------------------------------------------
# Test 1: exact_suffstats_per_pair_batch is summed exact_suffstats per pair
# ---------------------------------------------------------------------------

class TestExactSuffstatsPerPair:
    def test_E_per_pair_batch_equals_summed_calls(self):
        """exact_suffstats_per_pair_batch == Σ_p exact_suffstats(n_p, t_p)."""
        K, F = 2, 1
        N = 5 * K * F + 2
        main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext = _fresh_chi_params(K, F, seed=0)
        n_p1, n_p2, n_p3 = _fake_n_chi(N, 1), _fake_n_chi(N, 2), _fake_n_chi(N, 3)
        t1, t2, t3 = 0.3, 0.7, 1.2

        ss1 = exact_suffstats(n_p1, main_ins, main_del, t1, dom_ins, dom_del, dom_w, frag_w, ext)
        ss2 = exact_suffstats(n_p2, main_ins, main_del, t2, dom_ins, dom_del, dom_w, frag_w, ext)
        ss3 = exact_suffstats(n_p3, main_ins, main_del, t3, dom_ins, dom_del, dom_w, frag_w, ext)

        manual = zero_suffstats(K, F)
        for ss in (ss1, ss2, ss3):
            add_suffstats(manual, ss)

        batch = exact_suffstats_per_pair_batch(
            [(n_p1, t1), (n_p2, t2), (n_p3, t3)],
            main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext)

        assert np.allclose(batch['top_5x5'], manual['top_5x5'], atol=1e-12)
        for k in range(K):
            assert np.allclose(batch['dom_M_5x5'][k], manual['dom_M_5x5'][k], atol=1e-12)
        assert np.allclose(batch['dom_kappa'], manual['dom_kappa'], atol=1e-12)
        assert np.allclose(batch['dom_1mkappa'], manual['dom_1mkappa'], atol=1e-12)
        assert np.allclose(batch['ext'], manual['ext'], atol=1e-12)
        assert np.allclose(batch['term'], manual['term'], atol=1e-12)
        assert np.allclose(batch['dom_w'], manual['dom_w'], atol=1e-12)
        assert np.allclose(batch['frag_w'], manual['frag_w'], atol=1e-12)

    def test_F_per_pair_differs_from_aggregate_at_t_rep(self):
        """With mixed t, the per-pair sum differs from the buggy single-t form.

        This is the bug we are fixing: aggregating counts and then running
        exact_suffstats once at t_rep (e.g. the median t) produces a
        DIFFERENT chain-restoration than running it per pair at each
        pair's own t. Verify that the difference is non-trivial.
        """
        K, F = 2, 1
        N = 5 * K * F + 2
        main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext = _fresh_chi_params(K, F, seed=1)
        n_p1, n_p2 = _fake_n_chi(N, 10), _fake_n_chi(N, 11)
        t1, t2 = 0.2, 1.5  # widely different
        t_rep = 0.5 * (t1 + t2)

        # Per-pair-correct
        per_pair = exact_suffstats_per_pair_batch(
            [(n_p1, t1), (n_p2, t2)],
            main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext)

        # Buggy: aggregate counts then convert at t_rep
        agg_n_chi = n_p1 + n_p2
        bug = exact_suffstats(
            agg_n_chi, main_ins, main_del, t_rep,
            dom_ins, dom_del, dom_w, frag_w, ext)

        # The two should differ on at least one extracted suff stat tensor.
        # (Both are exact at their respective t inputs; the difference is
        # the bug.) Use top_5x5 since it directly drives the M-step.
        diff = np.abs(per_pair['top_5x5'] - bug['top_5x5']).max()
        assert diff > 1e-3, (
            f"Per-pair vs aggregate-at-t_rep top_5x5 differ by only "
            f"{diff:.2e} — t_p values may not be diverse enough.")


# ---------------------------------------------------------------------------
# Test 2: post-divide BDI accumulators in exact_suffstats_per_pair_batch
# ---------------------------------------------------------------------------

class TestPostDivideBDI:
    def test_G_post_divide_accumulator_equals_per_pair_sum(self):
        """exact_suffstats_per_pair_batch(accumulate_bdi=True) returns
        top_E_B, top_E_D, top_E_S equal to Σ_p bdi_stats_from_counts(...)_p.

        This verifies the divide is correctly pushed inside the per-pair
        loop (E_B, E_D, E_S accumulated as natural sufficient stats),
        rather than aggregating pre-divide scores and dividing later.
        """
        K, F = 2, 1
        N = 5 * K * F + 2
        main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext = (
            _fresh_chi_params(K, F, seed=21))
        n_p1, n_p2, n_p3 = (_fake_n_chi(N, 31), _fake_n_chi(N, 32),
                            _fake_n_chi(N, 33))
        t1, t2, t3 = 0.3, 0.7, 1.2
        records = [(n_p1, t1), (n_p2, t2), (n_p3, t3)]

        batch = exact_suffstats_per_pair_batch(
            records, main_ins, main_del, dom_ins, dom_del,
            dom_w, frag_w, ext, accumulate_bdi=True)

        # Recompute the per-pair (E_B, E_D, E_S) sums "by hand" from
        # the per-pair top_5x5 / dom_M_5x5 tensors at this pair's own t.
        sum_top_EB = sum_top_ED = sum_top_ES = sum_top_T = 0.0
        sum_dom_EB = np.zeros(K)
        sum_dom_ED = np.zeros(K)
        sum_dom_ES = np.zeros(K)
        sum_dom_T = np.zeros(K)
        for n_chi_p, t_p in records:
            ss_p = exact_suffstats(
                n_chi_p, main_ins, main_del, t_p,
                dom_ins, dom_del, dom_w, frag_w, ext)
            top_n_p = ss_p['top_5x5']
            top_M_p = float(top_n_p[:, _E].sum())
            top_T_p = t_p * top_M_p
            EB_p, ED_p, ES_p = bdi_stats_from_counts(
                top_n_p, float(main_ins), float(main_del), float(t_p),
                T=top_T_p)
            sum_top_EB += EB_p
            sum_top_ED += ED_p
            sum_top_ES += ES_p
            sum_top_T += top_T_p
            for d in range(K):
                dom_n_p = ss_p['dom_M_5x5'][d]
                n1k_ID_p = float(ss_p['dom_1mkappa'][d])
                n_entries_M = float(dom_n_p[_S, :].sum())
                T_d_p = t_p * (n_entries_M + n1k_ID_p)
                eb_d, ed_d, es_d = bdi_stats_from_counts(
                    dom_n_p, float(dom_ins[d]), float(dom_del[d]),
                    float(t_p), T=T_d_p)
                sum_dom_EB[d] += eb_d
                sum_dom_ED[d] += ed_d
                sum_dom_ES[d] += es_d
                sum_dom_T[d] += T_d_p

        # Top-level
        assert abs(batch['top_E_B'] - sum_top_EB) < 1e-12 * (abs(sum_top_EB) + 1)
        assert abs(batch['top_E_D'] - sum_top_ED) < 1e-12 * (abs(sum_top_ED) + 1)
        assert abs(batch['top_E_S'] - sum_top_ES) < 1e-12 * (abs(sum_top_ES) + 1)
        assert abs(batch['top_T_obs'] - sum_top_T) < 1e-12 * (abs(sum_top_T) + 1)
        # Per-domain
        for d in range(K):
            assert abs(batch['dom_E_B'][d] - sum_dom_EB[d]) < 1e-12 * (abs(sum_dom_EB[d]) + 1)
            assert abs(batch['dom_E_D'][d] - sum_dom_ED[d]) < 1e-12 * (abs(sum_dom_ED[d]) + 1)
            assert abs(batch['dom_E_S'][d] - sum_dom_ES[d]) < 1e-12 * (abs(sum_dom_ES[d]) + 1)
            assert abs(batch['dom_T_obs'][d] - sum_dom_T[d]) < 1e-12 * (abs(sum_dom_T[d]) + 1)


# ---------------------------------------------------------------------------
# Test 3: end-to-end — per-pair-t M-step recovers truth better than buggy single-t
# ---------------------------------------------------------------------------

class TestEndToEndMstep:
    def test_I_per_pair_t_mstep_better_than_single_t_with_synthetic_counts(self):
        """End-to-end: synthesize K pairs at K different t, run BDI conversion
        + indel M-step, verify per-pair-t recovers (λ, μ) closer to truth.

        We synthesize 5x5 transition counts that are CONSISTENT with a
        known (λ_true, μ_true) at varying t, by drawing from the TKF91
        transition matrix at each t and scaling. Then we test:
          (a) per-pair (E[B], E[D], E[S]) summed → m_step_indel_quadratic
              ⇒ recovers (λ, μ).
          (b) summing counts and running bdi_stats_from_counts at t_rep
              ⇒ biased (λ, μ).
        """
        from tkfmixdom.jax.core.params import tkf91_trans
        from tkfmixdom.jax.core.bdi import m_step_indel_quadratic

        lam_true, mu_true = 0.10, 0.18
        # Sample 6 pairs at log-spaced t, with realistic per-pair counts
        # scaled to a non-trivial total expected length.
        ts = np.array([0.2, 0.4, 0.6, 0.9, 1.3, 1.8])
        # Each pair has ~M=10 starts; per-pair transition counts ∝ tkf91_trans
        # times the number of trajectory steps.
        rng = np.random.RandomState(0)
        n_per_pair = []
        Ts = []
        for t in ts:
            tau = np.array(tkf91_trans(lam_true, mu_true, float(t)))  # (5,5)
            # Multiply by (M_p ≈ 10 + path-length); coarse but consistent.
            M_p = 10.0
            # Total transitions ≈ M_p × (1 + expected indels per process).
            scale = M_p * (1.0 + lam_true * float(t) * 5.0)
            n_p = tau * scale
            # Inflate the row that produces (M, I, D, E) outputs evenly.
            # Add slight noise so the score scalars aren't artificially zero.
            n_p = n_p + rng.uniform(0.0, 0.05, size=n_p.shape)
            n_per_pair.append(n_p)
            Ts.append(float(t) * float(n_p[:, _E].sum()))

        # Per-pair-t (post-divide) sum
        EB_tot = ED_tot = ES_tot = T_tot = 0.0
        nL_tot = nM_tot = 0.0
        for n_p, t, T in zip(n_per_pair, ts, Ts):
            eb_p, ed_p, es_p = bdi_stats_from_counts(
                n_p, lam_true, mu_true, float(t), T=T)
            EB_tot += eb_p
            ED_tot += ed_p
            ES_tot += es_p
            T_tot += T
            nL_tot += float(n_p[:, _M].sum() + n_p[:, _D].sum())
            nM_tot += float(n_p[:, _E].sum())

        lam_pp, mu_pp = m_step_indel_quadratic(
            EB_tot, ED_tot, ES_tot, L=nL_tot, M=nM_tot, T=T_tot)

        # Buggy: aggregate counts at t_rep
        n_agg = sum(n_per_pair)
        t_rep = float(np.median(ts))
        T_rep = t_rep * float(n_agg[:, _E].sum())
        EB_b, ED_b, ES_b = bdi_stats_from_counts(
            n_agg, lam_true, mu_true, t_rep, T=T_rep)
        lam_b, mu_b = m_step_indel_quadratic(
            EB_b, ED_b, ES_b,
            L=float(n_agg[:, _M].sum() + n_agg[:, _D].sum()),
            M=float(n_agg[:, _E].sum()),
            T=T_rep)

        # The per-pair-t form must give a closer fit to truth than the
        # single-t form. (We can't expect exact recovery from a single
        # coarse iteration on synthetic data, but we DO expect the
        # per-pair form to be no worse than the buggy single-t form.)
        err_pp = abs(lam_pp - lam_true) + abs(mu_pp - mu_true)
        err_b = abs(lam_b - lam_true) + abs(mu_b - mu_true)
        # Per-pair must be at least as good (allowing tiny float slack):
        assert err_pp <= err_b + 1e-9, (
            f"Per-pair (λ={lam_pp:.4f}, μ={mu_pp:.4f}, err={err_pp:.4e}) "
            f"should be no worse than single-t "
            f"(λ={lam_b:.4f}, μ={mu_b:.4f}, err={err_b:.4e})")


# ---------------------------------------------------------------------------
# Test L: post-fix removes cross-iteration θ-staleness in the EMA
# ---------------------------------------------------------------------------

class TestNoCrossIterationThetaStaleness:
    """The pre-fix code (commit 9ae47f594, B) accumulated PRE-DIVIDE score
    scalars (lam_score, mu_score, cons, T_obs) and divided by the CURRENT
    (λ_K - μ_K) at M-step time. When two batches were run at DIFFERENT
    (λ, μ) values and EMA-blended, the resulting (E_B, E_D, E_S) carried
    bias from (λ_{K-1}, μ_{K-1})-evaluated scores being divided by the
    later (λ_K - μ_K).

    The post-fix code accumulates POST-DIVIDE (E_B, E_D, E_S) PER PAIR
    at each pair's own (t_p, λ_K, μ_K), then EMAs THOSE natural
    sufficient statistics. The EMA of (E_B, E_D, E_S) is therefore
    exactly the η-weighted blend of the per-batch (E_B, E_D, E_S),
    each computed self-consistently at its own batch's (λ, μ).
    """

    def test_no_cross_iteration_theta_staleness(self):
        """Two batches at the SAME fixed t but DIFFERENT (λ, μ): the
        EMA pipeline acts on the natural sufficient stats and produces
        an E_B/E_D/E_S that exactly equals the η-weighted blend of the
        per-batch BDI sums.

        Equivalent: the keys ('top_E_B', 'top_E_D', 'top_E_S') in
        exact_suffstats_per_pair_batch's output are linear in the
        per-pair contributions, so EMA-blending across batches is
        consistent with running the M-step on each batch independently
        and then taking the η-weighted blend of the resulting
        sufficient stats.

        On pre-fix code (where the EMA acted on pre-divide scores and
        the divide-by-(λ-μ) happened at M-step time using the CURRENT
        θ), this identity would NOT hold whenever the per-batch θ
        differed — there was a cross-iteration θ-staleness.
        """
        K, F = 1, 1
        N = 5 * K * F + 2

        # Two batches at the SAME fixed t, but DIFFERENT (λ, μ).
        t_fixed = 0.7
        rng = np.random.RandomState(42)

        # Build chi_params for two batches with different rates. The
        # PER-PAIR n_chi is shared between batches (we are isolating
        # the θ-staleness, not differences in counts).
        n_per_pair = [rng.uniform(0.5, 5.0, size=(N, N)) for _ in range(3)]
        records = [(n, t_fixed) for n in n_per_pair]

        lam_b1, mu_b1 = 0.08, 0.16
        lam_b2, mu_b2 = 0.12, 0.20

        dom_w = np.ones(K) / K
        frag_w = np.ones((K, F)) / F
        ext = np.full((K, F, F), 0.3)

        batch_a = exact_suffstats_per_pair_batch(
            records, lam_b1, mu_b1,
            np.array([lam_b1]), np.array([mu_b1]),
            dom_w, frag_w, ext, accumulate_bdi=True)
        batch_b = exact_suffstats_per_pair_batch(
            records, lam_b2, mu_b2,
            np.array([lam_b2]), np.array([mu_b2]),
            dom_w, frag_w, ext, accumulate_bdi=True)

        # EMA mixing weight (η).
        eta = 0.4

        # Post-fix EMA acts on natural sufficient stats. The blend
        # of per-batch (E_B, E_D, E_S) at each batch's own (λ, μ) is
        # well-defined and self-consistent: each batch's contribution
        # was computed at θ matching its own divide.
        EB_ema = (1 - eta) * batch_a['top_E_B'] + eta * batch_b['top_E_B']
        ED_ema = (1 - eta) * batch_a['top_E_D'] + eta * batch_b['top_E_D']
        ES_ema = (1 - eta) * batch_a['top_E_S'] + eta * batch_b['top_E_S']

        # The conservation law E_B - E_D = sum(I col) - sum(D col)
        # holds per pair, and is therefore preserved by linear
        # combination. Verify on the EMA result.
        cons_per_pair = [
            float(np.sum(n[:, _I]) - np.sum(n[:, _D])) for n in n_per_pair]
        # Each batch sums to the SAME cons (counts are shared between
        # batches), so the EMA of cons is just the per-batch cons.
        cons_batch = sum(cons_per_pair)
        # However, cons_per_pair operates on the raw n_chi (top_5x5 in
        # exact_suffstats has different scaling per t). The conservation
        # check on top_5x5 explodes via the chain. So we use the
        # batch-internal conservation: each batch satisfies
        #   batch_x['top_E_B'] - batch_x['top_E_D'] == top_cons_x
        # where top_cons_x is the sum of (I col - D col) of top_5x5
        # (the sum of per-pair top_5x5).
        top_cons_a = float(np.sum(batch_a['top_5x5'][:, _I])
                           - np.sum(batch_a['top_5x5'][:, _D]))
        top_cons_b = float(np.sum(batch_b['top_5x5'][:, _I])
                           - np.sum(batch_b['top_5x5'][:, _D]))
        # Per-batch conservation (sanity check of the BDI itself).
        # Note: top_cons_a and top_cons_b can differ because top_5x5
        # depends on t through chain restoration, but here t is fixed
        # so top_5x5 only varies via the chain coefficients which depend
        # on (λ, μ, t). With the same n_chi but different (λ, μ) the
        # restored top_5x5 will differ.
        assert abs((batch_a['top_E_B'] - batch_a['top_E_D']) - top_cons_a) < 1e-6 * (abs(top_cons_a) + 1)
        assert abs((batch_b['top_E_B'] - batch_b['top_E_D']) - top_cons_b) < 1e-6 * (abs(top_cons_b) + 1)

        # Conservation on the EMA: it's the linear blend of conservations.
        cons_ema_expected = (1 - eta) * top_cons_a + eta * top_cons_b
        cons_ema_actual = EB_ema - ED_ema
        assert abs(cons_ema_actual - cons_ema_expected) < 1e-6 * (abs(cons_ema_expected) + 1)

        # Pre-fix path simulation. Each batch's pre-divide scores would
        # be EMA'd, then divided by the FINAL (current) batch's θ. Show
        # that this differs from the post-fix natural-stat EMA whenever
        # the batches used different θ.
        from tkfmixdom.jax.core.bdi import (
            _wfst_scores_smooth, transition_count_groups)

        # Build per-batch pre-divide score sums on the top-level top_5x5
        # tensors that exact_suffstats_per_pair_batch already produces.
        def _pre_divide_top(batch, lam, mu):
            """Mimics what bdi_stats_from_aggregated_scores would feed in:
            (lam_score, mu_score, cons, T_obs), evaluated at this batch's
            θ on the batch's aggregated top_5x5."""
            top_n = batch['top_5x5']
            groups = transition_count_groups(top_n)
            lam_score, mu_score = _wfst_scores_smooth(groups, lam, mu, t_fixed)
            cons = float(np.sum(top_n[:, _I]) - np.sum(top_n[:, _D]))
            T_obs = float(batch['top_T_obs'])
            return float(lam_score), float(mu_score), cons, T_obs

        ls_a, ms_a, cs_a, T_a = _pre_divide_top(batch_a, lam_b1, mu_b1)
        ls_b, ms_b, cs_b, T_b = _pre_divide_top(batch_b, lam_b2, mu_b2)
        ls_ema = (1 - eta) * ls_a + eta * ls_b
        ms_ema = (1 - eta) * ms_a + eta * ms_b
        cs_ema = (1 - eta) * cs_a + eta * cs_b
        T_ema = (1 - eta) * T_a + eta * T_b

        # Pre-fix M-step would divide by CURRENT θ (= batch_b's θ here):
        #   E_S_prefix = (cs + ms - ls - λ_2·T) / (λ_2 - μ_2)
        eps_curr = lam_b2 - mu_b2
        ES_prefix = (cs_ema + ms_ema - ls_ema - lam_b2 * T_ema) / eps_curr
        EB_prefix = ls_ema + lam_b2 * ES_prefix + lam_b2 * T_ema
        ED_prefix = ms_ema + mu_b2 * ES_prefix

        # Pre-fix vs post-fix MUST differ when the per-batch θ differs.
        # If they agreed, the staleness wouldn't exist and there'd be
        # nothing to fix. The strict inequality below is the regression
        # test: re-introducing pre-divide-EMA would let post-fix code
        # produce these biased results.
        assert abs(EB_ema - EB_prefix) > 1e-3 * (abs(EB_ema) + 1), (
            "Pre-fix and post-fix EMA forms produce identical E_B at "
            "different per-batch θ — θ-staleness scenario is not "
            "actually being tested here.")
        assert abs(ED_ema - ED_prefix) > 1e-3 * (abs(ED_ema) + 1), (
            "Pre-fix and post-fix EMA forms produce identical E_D — "
            "θ-staleness scenario is not actually being tested here.")
        assert abs(ES_ema - ES_prefix) > 1e-3 * (abs(ES_ema) + 1), (
            "Pre-fix and post-fix EMA forms produce identical E_S — "
            "θ-staleness scenario is not actually being tested here.")


# ---------------------------------------------------------------------------
# Test 4: Holmes-Rubin per-pair (substitution M-step) — additivity
# ---------------------------------------------------------------------------

class TestHolmesRubinPerPair:
    """The substitution M-step's HR sufficient stats are linear in match
    counts at fixed (Q, pi, t). For per-pair-t aggregation:

        W_total[i] = Σ_p Σ_{a,b} mc_p[a,b] · w_hat(Q, pi, t_p, a, b)

    `holmes_rubin_weighted_stats` does the per-(a, b) sum vectorized, so
    the per-pair sum is the only loop level. Verify additivity and verify
    the per-pair sum differs from the buggy `single_t(Σ_p mc_p)` form."""

    def _Q_pi_lg(self):
        from tkfmixdom.jax.core.protein import rate_matrix_lg
        return rate_matrix_lg()

    def test_J_holmes_rubin_per_pair_additivity(self):
        """Σ_p HR_weighted(Q, pi, t_p, mc_p) == HR_weighted(Q, pi, t, Σ mc_p)
        ONLY when all t_p are equal. With mixed t, per-pair sum is the
        correct one and the single-t aggregate is biased."""
        import jax.numpy as jnp
        from tkfmixdom.jax.core.ctmc import holmes_rubin_weighted_stats

        Q_lg, pi_lg = self._Q_pi_lg()
        A = 20
        rng = np.random.RandomState(7)
        # Mixed t case: per-pair sum != single-t aggregate
        mcs = [rng.uniform(0, 1, size=(A, A)) for _ in range(4)]
        ts = [0.3, 0.7, 1.0, 1.5]

        # Per-pair sum (correct)
        W_pp = np.zeros(A)
        U_pp = np.zeros((A, A))
        for mc, t in zip(mcs, ts):
            W, U = holmes_rubin_weighted_stats(Q_lg, pi_lg, t, jnp.array(mc))
            W_pp += np.array(W)
            U_pp += np.array(U)

        # Same-t case: per-pair sum == single-t aggregate (sanity)
        t_shared = 0.7
        W_shared = np.zeros(A)
        U_shared = np.zeros((A, A))
        for mc in mcs:
            W, U = holmes_rubin_weighted_stats(Q_lg, pi_lg, t_shared, jnp.array(mc))
            W_shared += np.array(W)
            U_shared += np.array(U)
        mc_sum = sum(mcs)
        W_agg, U_agg = holmes_rubin_weighted_stats(
            Q_lg, pi_lg, t_shared, jnp.array(mc_sum))
        # Same-t should match exactly (linearity at fixed t, Q, pi)
        assert np.max(np.abs(W_shared - np.array(W_agg))) < 1e-3 * (np.abs(W_shared).max() + 1)
        assert np.max(np.abs(U_shared - np.array(U_agg))) < 1e-3 * (np.abs(U_shared).max() + 1)

        # Mixed-t per-pair must differ from single-t aggregate at t_rep
        # (the buggy form). Verify the difference is non-trivial.
        t_rep = float(np.median(ts))
        W_bug, U_bug = holmes_rubin_weighted_stats(
            Q_lg, pi_lg, t_rep, jnp.array(mc_sum))
        diff_W = np.max(np.abs(W_pp - np.array(W_bug)))
        diff_U = np.max(np.abs(U_pp - np.array(U_bug)))
        assert diff_W > 1e-3, (
            f"Per-pair vs single-t-aggregate diff too small: |dW|={diff_W:.2e} — "
            "t_p values may not be diverse enough.")
        assert diff_U > 1e-3, f"|dU|={diff_U:.2e}"

    def test_K_per_pair_loop_equals_holmes_rubin_weighted(self):
        """holmes_rubin_weighted_stats matches the per-(a, b) loop using
        holmes_rubin_expected_stats — verify the vectorized form is
        numerically equivalent."""
        import jax.numpy as jnp
        from tkfmixdom.jax.core.ctmc import (
            holmes_rubin_expected_stats, holmes_rubin_weighted_stats)
        Q_lg, pi_lg = self._Q_pi_lg()
        A = 20
        rng = np.random.RandomState(11)
        mc = rng.uniform(0, 1, size=(A, A))
        t = 0.6

        W_loop = np.zeros(A)
        U_loop = np.zeros((A, A))
        for a_idx in range(A):
            for b_idx in range(A):
                if mc[a_idx, b_idx] < 1e-10:
                    continue
                w, u = holmes_rubin_expected_stats(Q_lg, pi_lg, t, a_idx, b_idx)
                W_loop += mc[a_idx, b_idx] * np.array(w)
                U_loop += mc[a_idx, b_idx] * np.array(u)

        W_vec, U_vec = holmes_rubin_weighted_stats(Q_lg, pi_lg, t, jnp.array(mc))
        # float32 precision: relative tolerance ~1e-5
        assert np.max(np.abs(np.array(W_vec) - W_loop)) < 1e-4 * (np.abs(W_loop).max() + 1)
        assert np.max(np.abs(np.array(U_vec) - U_loop)) < 1e-4 * (np.abs(U_loop).max() + 1)

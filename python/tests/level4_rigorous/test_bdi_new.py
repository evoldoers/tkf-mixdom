"""Tests for bdi_stats_from_counts and m_step_indel_quadratic.

These implement the paper's direct FB-count approach (eqs {eq:exposure-tkf} through
{eq:deaths-tkf}) and the quadratic M-step (eqs {eq:kappa-quadratic}, {eq:kappa-root}).

Fast tests only — run on this machine after every change.
"""

import math
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.bdi import (
    bdi_stats_from_counts, m_step_indel_quadratic,
    tkf91_stats_from_counts, tkf92_stats_from_counts,
    transition_count_groups, EQUAL_RATE_THRESHOLD,
)
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf91_trans, tkf92_trans


# --- bdi_stats_from_counts ---

class TestBdiStatsFromCounts:
    """Tests for bdi_stats_from_counts (eq:exposure-tkf -- eq:deaths-tkf)."""

    def test_conservation_law(self):
        """E[B] - E[D] = (I col sum) - (D col sum)."""
        tau = np.array(tkf91_trans(0.15, 0.25, 1.0))
        tau[E, :] = 0
        eb, ed, es = bdi_stats_from_counts(jnp.array(tau), 0.15, 0.25, 1.0)
        cons = float(tau[:, I].sum() - tau[:, D].sum())
        assert abs((eb - ed) - cons) < 1e-10, f"Conservation: {eb-ed} != {cons}"

    def test_nonnegative_general(self):
        """E[B], E[D], E[S] >= 0 for general parameters."""
        tau = np.array(tkf91_trans(0.10, 0.20, 1.0))
        tau[E, :] = 0
        eb, ed, es = bdi_stats_from_counts(jnp.array(tau), 0.10, 0.20, 1.0)
        assert eb >= -1e-10, f"E[B] = {eb}"
        assert ed >= -1e-10, f"E[D] = {ed}"
        assert es >= -1e-10, f"E[S] = {es}"

    def test_nonnegative_high_kappa(self):
        """E[B], E[D], E[S] >= 0 near equal rates."""
        tau = np.array(tkf91_trans(0.19, 0.20, 1.0))
        tau[E, :] = 0
        eb, ed, es = bdi_stats_from_counts(jnp.array(tau), 0.19, 0.20, 1.0)
        assert eb >= -1e-10, f"E[B] = {eb}"
        assert ed >= -1e-10, f"E[D] = {ed}"
        assert es >= -1e-10, f"E[S] = {es}"

    def test_conservation_with_fb_counts(self):
        """Conservation with real FB counts from Forward-Backward."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
        from tkfmixdom.jax.dp.hmm import forward_backward_2d
        from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

        Q, pi = rate_matrix_jc69(4)
        ins, mu, t = 0.15, 0.25, 1.0
        log_trans, st, sub_mat, _ = make_tkf91_pair_hmm(ins, mu, t, Q, pi)
        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])
        _, _, n = forward_backward_2d(log_trans, st, x, y, sub_mat, pi)

        eb, ed, es = bdi_stats_from_counts(n, ins, mu, t)
        cons = float(n[:, I].sum() - n[:, D].sum())
        assert abs((eb - ed) - cons) < 1e-6, f"Conservation: {eb-ed} != {cons}"
        assert eb >= -1e-10
        assert ed >= -1e-10
        assert es >= -1e-10

    def test_lhopital_continuity(self):
        """L'Hôpital path is continuous with general case at the threshold."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
        from tkfmixdom.jax.dp.hmm import forward_backward_2d
        from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

        Q, pi = rate_matrix_jc69(4)
        t, mu = 1.0, 0.2
        x = jnp.array([0, 1, 2])
        y = jnp.array([0, 1, 2, 3])

        # Just outside threshold
        kappa_out = 1.0 - 1.5 * EQUAL_RATE_THRESHOLD
        ins_out = kappa_out * mu
        lt, st, sm, _ = make_tkf91_pair_hmm(ins_out, mu, t, Q, pi)
        _, _, n_out = forward_backward_2d(lt, st, x, y, sm, pi)
        _, _, es_out = bdi_stats_from_counts(n_out, ins_out, mu, t)

        # Just inside threshold
        kappa_in = 1.0 - 0.5 * EQUAL_RATE_THRESHOLD
        ins_in = kappa_in * mu
        lt2, st2, sm2, _ = make_tkf91_pair_hmm(ins_in, mu, t, Q, pi)
        _, _, n_in = forward_backward_2d(lt2, st2, x, y, sm2, pi)
        _, _, es_in = bdi_stats_from_counts(n_in, ins_in, mu, t)

        # Should be close (continuous)
        assert abs(es_out - es_in) < max(abs(es_out), 1) * 0.1, \
            f"Discontinuity at threshold: {es_out} vs {es_in}"

    def test_regression_nan_bug(self):
        """The exact count matrix that previously caused NaN (Finding 6)."""
        top_n = jnp.array([
            [0., 2.632621, 0.17865707, 0.18872254, 0.],
            [0., 10.2925205, 0.99957085, 1.027201, 2.5537505],
            [0., 0.9114948, 0.08407723, 0.09373546, 0.22044444],
            [0., 1.0364074, 0.04744681, 0.09498628, 0.22580495],
            [0., 0., 0., 0., 0.]])
        eb, ed, es = bdi_stats_from_counts(top_n, 0.0858, 0.1016, 1.0)
        assert eb > 0, f"E[B] = {eb}"
        assert ed > 0, f"E[D] = {ed}"
        assert es > 0, f"E[S] = {es}"

    def test_alias_backwards_compat(self):
        """`bdi_stats_from_counts` is an alias for `tkf91_stats_from_counts`."""
        assert bdi_stats_from_counts is tkf91_stats_from_counts


# --- tkf92_stats_from_counts (chi self-loop decomposition) ---

class TestTkf92StatsFromCounts:
    """Tests for tkf92_stats_from_counts.

    Verifies the decomposition factor ext_frac[s] = ext / chi[s, s] correctly
    splits raw TKF92 chi self-loops into (extension, TKF91-new-fragment)
    components before invoking the TKF91 BDI machinery.
    """

    @staticmethod
    def _toy_n_trans():
        """Plausible n_trans matrix with at least one entry per (M, I, D)
        self-loop."""
        n = np.zeros((5, 5))
        n[S, M] = 1.0
        n[M, M] = 5.0
        n[M, I] = 2.0
        n[I, I] = 1.5
        n[I, M] = 2.0
        n[M, D] = 1.0
        n[D, D] = 0.5
        n[D, M] = 1.0
        n[M, E] = 1.0
        return n

    def test_ext_zero_equiv_to_tkf91(self):
        """At ext=0, tkf92_stats_from_counts must produce the same E_B/E_D/E_S
        as tkf91_stats_from_counts (chi self-loops are 100% TKF91 events)."""
        n = self._toy_n_trans()
        ins, mu, t = 0.04, 0.05, 0.3
        e91 = tkf91_stats_from_counts(n.copy(), ins, mu, t, T=t * n.sum())
        r92 = tkf92_stats_from_counts(n.copy(), ins, mu, t, ext=0.0,
                                        T=t * n.sum())
        assert abs(e91[0] - r92['E_B']) < 1e-10, f"E_B {e91[0]} vs {r92['E_B']}"
        assert abs(e91[1] - r92['E_D']) < 1e-10, f"E_D {e91[1]} vs {r92['E_D']}"
        assert abs(e91[2] - r92['E_S']) < 1e-10, f"E_S {e91[2]} vs {r92['E_S']}"
        assert r92['ext_count'] == 0.0
        assert r92['notext_count'] > 0.0

    def test_ext_decomposition_matches_formula(self):
        """ext_count = sum_s ext_frac[s] * n_trans[s, s] where
        ext_frac[s] = ext / chi[s, s].
        """
        n = self._toy_n_trans()
        ins, mu, t, ext = 0.04, 0.05, 0.3, 0.4
        tau92 = np.array(tkf92_trans(ins, mu, t, ext))
        r = tkf92_stats_from_counts(n.copy(), ins, mu, t, ext=ext,
                                      T=t * n.sum())
        expected_ext = (
            float(n[M, M]) * float(ext / tau92[M, M]) +
            float(n[I, I]) * float(ext / tau92[I, I]) +
            float(n[D, D]) * float(ext / tau92[D, D])
        )
        assert abs(r['ext_count'] - expected_ext) < 1e-6, \
            f"ext_count {r['ext_count']} vs expected {expected_ext}"

    def test_ext_count_grows_with_ext(self):
        """Higher ext should attribute more self-loop mass to extensions."""
        n = self._toy_n_trans()
        ins, mu, t = 0.04, 0.05, 0.3
        r_low = tkf92_stats_from_counts(n.copy(), ins, mu, t, ext=0.1,
                                          T=t * n.sum())
        r_hi = tkf92_stats_from_counts(n.copy(), ins, mu, t, ext=0.6,
                                         T=t * n.sum())
        assert r_hi['ext_count'] > r_low['ext_count']

    def test_returns_dict_keys(self):
        """API contract: returns dict with 'E_B', 'E_D', 'E_S', 'ext_count',
        'notext_count' keys."""
        n = self._toy_n_trans()
        r = tkf92_stats_from_counts(n.copy(), 0.04, 0.05, 0.3, ext=0.3,
                                      T=0.3 * n.sum())
        for k in ('E_B', 'E_D', 'E_S', 'ext_count', 'notext_count'):
            assert k in r, f"missing key {k}"
            assert isinstance(r[k], float), f"{k} is not float: {type(r[k])}"


# --- m_step_indel_quadratic ---

class TestMStepIndelQuadratic:
    """Tests for m_step_indel_quadratic (eq:kappa-quadratic -- eq:insrate-root)."""

    def test_valid_output(self):
        """Output satisfies 0 < λ < μ."""
        lam, mu = m_step_indel_quadratic(
            B=1.0, D=2.0, S=5.0, L=3.0, M=1.0, T=1.0)
        assert 0 < lam < mu

    def test_valid_output_with_priors(self):
        """Output satisfies 0 < λ < μ with priors."""
        lam, mu = m_step_indel_quadratic(
            B=1.0, D=2.0, S=5.0, L=3.0, M=1.0, T=1.0,
            prior_alpha_lam=2.0, prior_alpha_mu=2.0, prior_beta=1.0)
        assert 0 < lam < mu

    def test_m_step_improves_ll(self):
        """M-step should improve observed log-likelihood."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
        from tkfmixdom.jax.dp.hmm import forward_backward_2d
        from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

        Q, pi = rate_matrix_jc69(4)
        ins, mu, t = 0.15, 0.25, 1.0
        x = jnp.array([0, 1, 2, 3])
        y = jnp.array([0, 1, 3])

        lt, st, sm, _ = make_tkf91_pair_hmm(ins, mu, t, Q, pi)
        lp_old, _, n = forward_backward_2d(lt, st, x, y, sm, pi)

        eb, ed, es = bdi_stats_from_counts(n, ins, mu, t)
        L = float(jnp.sum(n[:, M]) + jnp.sum(n[:, D]))
        M_val = float(jnp.sum(n[:, E]))

        lam_new, mu_new = m_step_indel_quadratic(eb, ed, es, L, M_val, t)

        lt2, st2, sm2, _ = make_tkf91_pair_hmm(lam_new, mu_new, t, Q, pi)
        lp_new, _, _ = forward_backward_2d(lt2, st2, x, y, sm2, pi)

        assert float(lp_new) >= float(lp_old) - 0.01, \
            f"LL decreased: {float(lp_old)} -> {float(lp_new)}"

    def test_regression_nan_bug_mstep(self):
        """M-step on the NaN bug count matrix produces valid rates."""
        top_n = jnp.array([
            [0., 2.632621, 0.17865707, 0.18872254, 0.],
            [0., 10.2925205, 0.99957085, 1.027201, 2.5537505],
            [0., 0.9114948, 0.08407723, 0.09373546, 0.22044444],
            [0., 1.0364074, 0.04744681, 0.09498628, 0.22580495],
            [0., 0., 0., 0., 0.]])

        eb, ed, es = bdi_stats_from_counts(top_n, 0.0858, 0.1016, 1.0)
        L = float(jnp.sum(top_n[:, M]) + jnp.sum(top_n[:, D]))
        M_val = float(jnp.sum(top_n[:, E]))

        lam, mu = m_step_indel_quadratic(eb, ed, es, L, M_val, 1.0)
        assert 0 < lam < mu
        assert not math.isnan(lam) and not math.isnan(mu)

    def test_degenerate_empty_data(self):
        """Degenerate: zero counts should not crash."""
        n = jnp.zeros((5, 5))
        eb, ed, es = bdi_stats_from_counts(n, 0.1, 0.2, 1.0)
        # Zero counts: E[B] = λT (immigration), E[D] = 0, E[S] = λT/(λ-μ) from formula
        # The key check: no NaN, no crash
        assert not math.isnan(eb) and not math.isnan(ed) and not math.isnan(es)


    # --- to the last digit (ported from frameup's kappa_quadratic) ---------
    #
    # The textbook forms lost the root as b = D-L-M -> 0 (a b of one rounding
    # unit returned lambda = 0), the textbook discriminant cancelled for b > 0,
    # and mu = (b + M/(1-kappa))/S cancelled near b = -L, where fits sit. The
    # completed-square discriminant used for b < 0 cancels too, at L ~ M,
    # S << T and small B, which is why that regime is drawn on purpose.

    @staticmethod
    def _exact(B, D, S, L, M, T):
        mpmath = pytest.importorskip('mpmath')
        with mpmath.workdps(80):
            B, D, S, L, M, T = (mpmath.mpf(float(v)) for v in (B, D, S, L, M, T))
            a, b = B + L, D - L - M
            A = (S + T) * b
            Bk = -(S * (a + b + 2 * M) + T * (b + M))
            C = S * a
            kap = -C / Bk if A == 0 else \
                (-Bk - mpmath.sqrt(Bk * Bk - 4 * A * C)) / (2 * A)
            mu = (b + M / (1 - kap)) / S
            return float(kap * mu), float(mu)

    @pytest.mark.parametrize("regime", [
        "b/L=+-1e-7", "b/L=+-1e-11", "b=0", "b/L order 1", "b/L near -1",
        "b/L near -1, L~M, S<<T"])
    def test_matches_high_precision(self, regime):
        import zlib
        rng = np.random.default_rng(zlib.crc32(regime.encode()))
        worst, n = 0.0, 0
        while n < 150:
            L, M = 10 ** rng.uniform(0, 4), 10 ** rng.uniform(-2, 1)
            S, T = 10 ** rng.uniform(0, 5), 10 ** rng.uniform(-1, 4)
            B = 10 ** rng.uniform(-1, 4)
            near = -1 + 1e-3 * rng.normal()
            bl = {"b/L=+-1e-7": rng.choice([-1, 1]) * 1e-7,
                  "b/L=+-1e-11": rng.choice([-1, 1]) * 1e-11,
                  "b=0": 0.0, "b/L order 1": rng.uniform(-0.9, 2.0),
                  "b/L near -1": near, "b/L near -1, L~M, S<<T": near}[regime]
            if regime.endswith("S<<T"):
                M = L * (1 + 0.05 * rng.normal())
                B = 10 ** rng.uniform(-2, 0)
                S = 10 ** rng.uniform(0, 2)
                T = S * 10 ** rng.uniform(2, 4)
            D = bl * L + L + M
            lam_e, mu_e = self._exact(B, D, S, L, M, T)
            if not 0 < lam_e < mu_e:
                continue            # not admissible: D < 0 is a negative count
            if mu_e - lam_e < 1e-8 or lam_e < 1e-8:
                # where the function's own clamps (lambda >= 1e-10,
                # mu >= lambda + 1e-10) act, it does not return the root, by
                # design; this test is of the root
                continue
            lam, mu = m_step_indel_quadratic(B, D, S, L, M, T)
            worst = max(worst, abs(lam / lam_e - 1), abs(mu / mu_e - 1))
            n += 1
        assert worst < 4e-15, (regime, worst)

    def test_root_at_zero_leading_coefficient(self):
        """b = D-L-M = 0 exactly makes the quadratic linear. Its root is
        -C/B; the old code sent this case to a different estimator."""
        B, L, M, S, T = 3.0, 7.0, 1.5, 40.0, 9.0
        D = L + M
        lam_e, mu_e = self._exact(B, D, S, L, M, T)
        lam, mu = m_step_indel_quadratic(B, D, S, L, M, T)
        assert abs(lam / lam_e - 1) < 1e-15 and abs(mu / mu_e - 1) < 1e-15


# --- Q_exploded monotonicity and gradient tests ---

def _make_mixdom_setup(params_dict, K=2, F=2, seed=42):
    """Helper: build model, run E-step, get n_full for Q_exploded tests."""
    from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
    from tkfmixdom.jax.models.compiled import MixDomModel
    from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types
    from tkfmixdom.jax.dp.hmm import forward_backward_2d, safe_log
    from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
    from tkfmixdom.jax.models.elimination_steps import _eliminate, _restore_counts_general

    Q, pi = rate_matrix_jc69()
    sub = transition_matrix(Q, params_dict['t'])
    rng = np.random.default_rng(seed)
    lens = rng.integers(4, 7, size=2)
    x = jnp.array(rng.integers(0, 4, size=lens[0]))
    y = jnp.array(rng.integers(0, 4, size=lens[1]))

    model = MixDomModel(n_dom=K, n_frag=F)
    params = {**params_dict, 'Q': Q, 'pi': pi}

    chi, _ = build_nested_trans(
        params['main_ins'], params['main_del'], params['t'],
        jnp.array(params['dom_ins']), jnp.array(params['dom_del']),
        jnp.array(params['dom_weights']), jnp.array(params['frag_weights']),
        jnp.array(params['ext_rates']))
    st = state_types(K, F)
    _, _, n_chi = forward_backward_2d(safe_log(chi), st, x, y, sub, pi)
    n_chi_np = np.asarray(n_chi)

    T_full, _, _, names, idx = build_fully_exploded(
        params['main_ins'], params['main_del'], params['t'],
        np.array(params['dom_ins']), np.array(params['dom_del']),
        np.array(params['dom_weights']), np.array(params['frag_weights']),
        np.array(params['ext_rates']))
    elim_groups = [
        [f'{pr}[{k},{f}]' for k in range(K) for f in range(F)
         for pr in ['MatFragType', 'InsFragType', 'DelFragType', 'IFragType', 'DFragType']],
        [f'{pr}[{k},{f}]' for k in range(K) for f in range(F)
         for pr in ['MatFragEnd', 'InsFragEnd', 'DelFragEnd', 'IFragEnd', 'DFragEnd']],
        [f'{pr}[{k}]' for k in range(K)
         for pr in ['MatFrag', 'InsFrag', 'DelFrag', 'IFrag', 'DFrag']],
        [f'{pr}[{k}]' for k in range(K)
         for pr in ['MatDomType', 'InsDomType', 'DelDomType']],
        ['MatDom', 'InsDom', 'DelDom'],
        ['MatDomEnd', 'InsDomEnd', 'DelDomEnd'],
    ]
    steps = []
    T = T_full; nm = names
    for eg in elim_groups:
        m2 = {n: i for i, n in enumerate(nm)}
        el = sorted([m2[n] for n in eg if n in m2])
        ke = sorted([i for i in range(T.shape[0]) if i not in el])
        Tr, C = _eliminate(T, ke, el)
        steps.append((ke, el, C, T))
        T = Tr; nm = [nm[i] for i in ke]
    n_current = n_chi_np.copy()
    for ke, el, C, Tpre in reversed(steps):
        n_current = _restore_counts_general(n_current, Tpre, ke, el, C)

    return model, params, n_chi_np, n_current, x, y, sub, K, F


# Parameter configurations designed to stress-test edge cases
def _diag_ext(ext_2d):
    """Convert (D, F) ext_rates to (D, F, F) diagonal for MixDom2."""
    ext_2d = np.asarray(ext_2d)
    D, F = ext_2d.shape
    ext_3d = np.zeros((D, F, F))
    for d in range(D):
        ext_3d[d] = np.diag(ext_2d[d])
    return ext_3d

PARAM_CONFIGS = {
    "default": dict(
        main_ins=0.05, main_del=0.20, t=1.0,
        dom_ins=np.array([0.1, 0.15]), dom_del=np.array([0.2, 0.3]),
        dom_weights=np.array([0.6, 0.4]),
        frag_weights=np.array([[0.6, 0.4], [0.5, 0.5]]),
        ext_rates=_diag_ext(np.array([[0.3, 0.4], [0.2, 0.5]])),
    ),
    "high_kappa": dict(  # κ near 1: long domains, tests L sensitivity
        main_ins=0.08, main_del=0.10, t=1.0,
        dom_ins=np.array([0.18, 0.19]), dom_del=np.array([0.20, 0.20]),
        dom_weights=np.array([0.5, 0.5]),
        frag_weights=np.array([[0.5, 0.5], [0.5, 0.5]]),
        ext_rates=_diag_ext(np.array([[0.5, 0.5], [0.5, 0.5]])),
    ),
    "low_kappa": dict(  # κ near 0: mostly empty domains
        main_ins=0.05, main_del=0.20, t=1.0,
        dom_ins=np.array([0.02, 0.03]), dom_del=np.array([0.20, 0.30]),
        dom_weights=np.array([0.7, 0.3]),
        frag_weights=np.array([[0.8, 0.2], [0.4, 0.6]]),
        ext_rates=_diag_ext(np.array([[0.1, 0.1], [0.1, 0.1]])),
    ),
    "asymmetric": dict(  # very different domain rates
        main_ins=0.05, main_del=0.15, t=0.5,
        dom_ins=np.array([0.02, 0.25]), dom_del=np.array([0.30, 0.30]),
        dom_weights=np.array([0.9, 0.1]),
        frag_weights=np.array([[0.3, 0.7], [0.6, 0.4]]),
        ext_rates=_diag_ext(np.array([[0.6, 0.2], [0.1, 0.8]])),
    ),
}


class TestQExplodedMonotonicity:
    """Tests that the M-step actually increases Q_exploded.

    These are the tests that would have caught the missing M-type κ in L.
    They use build_transnest (chi_free.py) for autograd-verified gradients.
    """

    @pytest.fixture(params=list(PARAM_CONFIGS.keys()))
    def mixdom_setup(self, request):
        return _make_mixdom_setup(PARAM_CONFIGS[request.param])

    def _Q_exploded(self, n_full, p, model, K, F):
        """Q_exploded + prior: the objective the M-step maximizes."""
        from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
        T, _, _, _, _ = build_fully_exploded(
            p['main_ins'], p['main_del'], p['t'],
            np.array(p['dom_ins']), np.array(p['dom_del']),
            np.array(p['dom_weights']), np.array(p['frag_weights']),
            np.array(p['ext_rates']))
        log_T = np.where(T > 1e-300, np.log(np.maximum(T, 1e-300)), -1e30)
        q = float(np.sum(n_full * log_T))
        # Add ALL prior terms (must match what the M-step uses)
        a_i, b_i = model.ins_prior; a_d, b_d = model.del_prior
        q += (a_i-1)*np.log(max(p['main_ins'],1e-30)) - b_i*p['main_ins']
        q += (a_d-1)*np.log(max(p['main_del'],1e-30)) - b_d*p['main_del']
        for d in range(model.n_dom):
            q += (a_i-1)*np.log(max(p['dom_ins'][d],1e-30)) - b_i*p['dom_ins'][d]
            q += (a_d-1)*np.log(max(p['dom_del'][d],1e-30)) - b_d*p['dom_del'][d]
        for d in range(model.n_dom):
            q += (model.dom_dirichlet-1)*np.log(max(p['dom_weights'][d],1e-30))
        for d in range(model.n_dom):
            for f in range(model.n_frag):
                q += (model.frag_dirichlet-1)*np.log(max(p['frag_weights'][d][f],1e-30))
        # Extension rates: MixDom2 Dirichlet on each row
        a_e, b_e = model.ext_prior
        ext = np.asarray(p['ext_rates'])
        if ext.ndim == 3:
            D, F_ext, _ = ext.shape
            for d in range(D):
                for f in range(F_ext):
                    row = ext[d, f, :]
                    notext = 1.0 - row.sum()
                    for g in range(F_ext):
                        q += (a_e-1)*np.log(max(float(row[g]),1e-30))
                    q += (b_e-1)*np.log(max(float(notext),1e-30))
        else:
            for r in ext.ravel():
                r = float(r)
                q += (a_e-1)*np.log(max(r,1e-30)) + (b_e-1)*np.log(max(1-r,1e-30))
        return q

    def test_domain_mstep_increases_Q_exploded(self, mixdom_setup):
        """Domain M-step must increase Q_exploded (the EM Q-function).

        This is the definitive test: Q_exploded is the correct EM Q-function
        for the exploded model. If the M-step decreases it, the sufficient
        statistics are wrong (e.g. missing κ events in L).
        """
        model, params, n_chi, n_full, x, y, sub, K, F = mixdom_setup

        Q_old = self._Q_exploded(n_full, params, model, K, F)

        stats = model.extract_stats(jnp.array(n_chi), params)
        params_new = model.m_step(stats, params)

        # Domain-only change
        p_dom = dict(params)
        p_dom['dom_ins'] = params_new['dom_ins']
        p_dom['dom_del'] = params_new['dom_del']
        Q_dom = self._Q_exploded(n_full, p_dom, model, K, F)

        assert Q_dom >= Q_old - 1e-6, (
            f"Domain M-step decreased Q_exploded: {Q_old:.8f} -> {Q_dom:.8f} "
            f"(delta={Q_dom-Q_old:+.8f}). Check that L includes ALL κ events.")

    def test_full_mstep_increases_Q_exploded(self, mixdom_setup):
        """Full M-step must increase Q_exploded."""
        model, params, n_chi, n_full, x, y, sub, K, F = mixdom_setup

        Q_old = self._Q_exploded(n_full, params, model, K, F)

        stats = model.extract_stats(jnp.array(n_chi), params)
        params_new = model.m_step(stats, params)

        Q_new = self._Q_exploded(n_full, params_new, model, K, F)

        assert Q_new >= Q_old - 1e-6, (
            f"Full M-step decreased Q_exploded: {Q_old:.8f} -> {Q_new:.8f}")

    def test_autograd_counts_match_exact_suffstats(self, mixdom_setup):
        """Autograd gradients of Q_collapsed w.r.t. free parameters must
        match the counts from exact_suffstats.

        This verifies eqs {eq:main-counts}--{eq:var-counts} for all parameter groups.
        """
        from tkfmixdom.jax.core.params import tkf91_trans as _tkf91
        from tkfmixdom.jax.models.chi_free import (
            build_transnest, q_collapsed,
            grad_q_kappa, grad_q_notkappa, grad_q_ext, grad_q_notext, grad_q_weight)
        from tkfmixdom.jax.models.exact_suffstats import exact_suffstats

        model, params, n_chi, n_full, x, y, sub, K, F = mixdom_setup

        ss = exact_suffstats(n_chi, params['main_ins'], params['main_del'],
                             params['t'], params['dom_ins'], params['dom_del'],
                             params['dom_weights'], params['frag_weights'],
                             params['ext_rates'])

        # Set up free params for build_transnest
        tau_0 = jnp.array(_tkf91(params['main_ins'], params['main_del'], params['t']))
        dom_taus = [jnp.array(_tkf91(params['dom_ins'][k], params['dom_del'][k], params['t']))
                    for k in range(K)]
        kappas = jnp.array(params['dom_ins'] / params['dom_del'])
        notkappas = 1.0 - kappas
        dw = jnp.array(params['dom_weights'])
        fw = jnp.array(params['frag_weights'])
        er = jnp.array(params['ext_rates'])
        # notext_rates: (D, F) = 1 - row_sum of ext_rates
        if er.ndim == 3:
            nr = 1.0 - er.sum(axis=-1)
        else:
            nr = 1.0 - er

        # Permute n_chi to match build_transnest ordering
        from tkfmixdom.jax.models.mixdom import build_nested_trans
        import re
        from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
        _, emit_idx, _, names, idx = build_fully_exploded(
            params['main_ins'], params['main_del'], params['t'],
            np.array(params['dom_ins']), np.array(params['dom_del']),
            np.array(params['dom_weights']), np.array(params['frag_weights']),
            np.array(params['ext_rates']))
        _, smap = build_nested_trans(
            params['main_ins'], params['main_del'], params['t'],
            jnp.array(params['dom_ins']), jnp.array(params['dom_del']),
            jnp.array(params['dom_weights']), jnp.array(params['frag_weights']),
            jnp.array(params['ext_rates']))

        kept = sorted([idx['Start'], idx['End']] + list(emit_idx))
        kept_names = [names[i] for i in kept]
        type_map = {'Mat': 0, 'Ins': 1, 'Del': 2, 'I': 3, 'D': 4}
        perm_exp_to_bnt = []
        perm_exp_to_free = []
        for name in kept_names:
            if name == 'Start':
                perm_exp_to_bnt.append(smap[(-1,-1,-1)])
                perm_exp_to_free.append(0)
            elif name == 'End':
                perm_exp_to_bnt.append(smap[(-2,-2,-2)])
                perm_exp_to_free.append(1)
            else:
                m = re.match(r'(\w+)Emit\[(\d+),(\d+)\]', name)
                uv = type_map[m.group(1)]
                k, f = int(m.group(2)), int(m.group(3))
                perm_exp_to_bnt.append(smap[(uv, k, f)])
                perm_exp_to_free.append(2 + 5*(k*F+f) + uv)
        bnt_to_free = np.array(perm_exp_to_free)[np.argsort(perm_exp_to_bnt)]
        n_chi_free = jnp.array(n_chi)[jnp.ix_(jnp.argsort(jnp.array(bnt_to_free)),
                                                jnp.argsort(jnp.array(bnt_to_free)))]

        # Check κ and 1-κ
        for d in range(K):
            ag_k = float(grad_q_kappa(n_chi_free, d, tau_0, dom_taus, kappas, notkappas, dw, fw, er, nr))
            ag_nk = float(grad_q_notkappa(n_chi_free, d, tau_0, dom_taus, kappas, notkappas, dw, fw, er, nr))
            n_k = float(kappas[d]) * ag_k
            n_nk = float(notkappas[d]) * ag_nk
            assert abs(n_k - ss['dom_kappa'][d]) < 1e-4, \
                f"κ[{d}] mismatch: autograd={n_k:.6f} vs SS={ss['dom_kappa'][d]:.6f}"
            assert abs(n_nk - ss['dom_1mkappa'][d]) < 1e-4, \
                f"1-κ[{d}] mismatch: autograd={n_nk:.6f} vs SS={ss['dom_1mkappa'][d]:.6f}"

        # Check ext counts (MixDom2: ext is (K,F,F), autograd per element)
        er_3d = jnp.array(er)
        if er_3d.ndim == 2:
            er_3d = jax.vmap(jnp.diag)(er_3d)
        for k in range(K):
            for f in range(F):
                for g in range(F):
                    ag_e = float(grad_q_ext(n_chi_free, k, f, tau_0, dom_taus, kappas, notkappas, dw, fw, er, nr, g=g))
                    n_e = float(er_3d[k,f,g]) * ag_e
                    assert abs(n_e - ss['ext'][k,f,g]) < 1e-4, \
                        f"ext[{k},{f},{g}] mismatch: autograd={n_e:.6f} vs SS={ss['ext'][k,f,g]:.6f}"

        # Check weights
        for d in range(K):
            ag_w = float(grad_q_weight(n_chi_free, d, tau_0, dom_taus, kappas, notkappas, dw, fw, er, nr))
            n_w = float(dw[d]) * ag_w
            assert abs(n_w - ss['dom_w'][d]) < 1e-4, \
                f"weight[{d}] mismatch: autograd={n_w:.6f} vs SS={ss['dom_w'][d]:.6f}"

    def test_per_param_group_Q_exploded(self, mixdom_setup):
        """Each M-step component individually must increase Q_exploded.

        Tests top-level rates, domain rates, weights, and ext separately.
        Pinpoints which parameter group has a bug if any.
        """
        model, params, n_chi, n_full, x, y, sub, K, F = mixdom_setup

        Q_old = self._Q_exploded(n_full, params, model, K, F)

        stats = model.extract_stats(jnp.array(n_chi), params)
        params_new = model.m_step(stats, params)

        groups = {
            'top_rates': {'main_ins': params_new['main_ins'], 'main_del': params_new['main_del']},
            'dom_rates': {'dom_ins': params_new['dom_ins'], 'dom_del': params_new['dom_del']},
            'weights': {'dom_weights': params_new['dom_weights'], 'frag_weights': params_new['frag_weights']},
            'ext': {'ext_rates': params_new['ext_rates']},
        }

        for group_name, updates in groups.items():
            p_test = dict(params)
            p_test.update(updates)
            Q_test = self._Q_exploded(n_full, p_test, model, K, F)
            assert Q_test >= Q_old - 1e-6, (
                f"{group_name} M-step decreased Q_exploded: "
                f"{Q_old:.8f} -> {Q_test:.8f} (delta={Q_test-Q_old:+.8f})")


class TestAggregateEM:
    """Tests for multi-pair aggregate EM (the em_loop path)."""

    def test_em_loop_Q_exploded_monotonic(self):
        """Multi-pair EM: Q_exploded must increase at each iteration."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
        from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types
        from tkfmixdom.jax.dp.hmm import forward_backward_2d, safe_log
        from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
        from tkfmixdom.jax.models.elimination_steps import _eliminate, _restore_counts_general
        from tkfmixdom.jax.models.exact_suffstats import exact_suffstats
        from tkfmixdom.jax.models.compiled import init_mixdom_params as _init_params
        from tkfmixdom.jax.models.mixdom import n_states as mixdom_n_states

        Q, pi = rate_matrix_jc69()
        sub = transition_matrix(Q, 1.0)
        K, F = 2, 2

        pairs = [
            (np.array([0, 1, 2, 3]), np.array([0, 1, 3])),
            (np.array([0, 1, 2]), np.array([0, 1, 2, 3])),
            (np.array([1, 2, 3, 0]), np.array([1, 2, 0])),
        ]

        main_ins, main_del, dom_ins, dom_del, dom_weights, frag_weights, ext_rates = \
            _init_params(0.10, 0.20, K, F, seed=42)

        N = mixdom_n_states(K, F)
        t = 1.0

        def get_n_full(agg_n_chi, mi, md, di, dd, dw, fw, er):
            T_full, _, _, names, idx = build_fully_exploded(
                mi, md, t, np.array(di), np.array(dd),
                np.array(dw), np.array(fw), np.array(er))
            elim_groups = [
                [f'{pr}[{k},{f}]' for k in range(K) for f in range(F)
                 for pr in ['MatFragType', 'InsFragType', 'DelFragType', 'IFragType', 'DFragType']],
                [f'{pr}[{k},{f}]' for k in range(K) for f in range(F)
                 for pr in ['MatFragEnd', 'InsFragEnd', 'DelFragEnd', 'IFragEnd', 'DFragEnd']],
                [f'{pr}[{k}]' for k in range(K)
                 for pr in ['MatFrag', 'InsFrag', 'DelFrag', 'IFrag', 'DFrag']],
                [f'{pr}[{k}]' for k in range(K)
                 for pr in ['MatDomType', 'InsDomType', 'DelDomType']],
                ['MatDom', 'InsDom', 'DelDom'],
                ['MatDomEnd', 'InsDomEnd', 'DelDomEnd'],
            ]
            steps = []
            T = T_full; nm = names
            for eg in elim_groups:
                m2 = {n: i for i, n in enumerate(nm)}
                el = sorted([m2[n] for n in eg if n in m2])
                ke = sorted([i for i in range(T.shape[0]) if i not in el])
                Tr, C = _eliminate(T, ke, el)
                steps.append((ke, el, C, T))
                T = Tr; nm = [nm[i] for i in ke]
            n_current = agg_n_chi.copy()
            for ke, el, C, Tpre in reversed(steps):
                n_current = _restore_counts_general(n_current, Tpre, ke, el, C)
            return n_current

        def Q_exp(n_full, mi, md, di, dd, dw, fw, er):
            T, _, _, _, _ = build_fully_exploded(
                mi, md, t, np.array(di), np.array(dd),
                np.array(dw), np.array(fw), np.array(er))
            log_T = np.where(T > 1e-300, np.log(np.maximum(T, 1e-300)), -1e30)
            return float(np.sum(n_full * log_T))

        from tkfmixdom.jax.core.bdi import bdi_stats_from_counts, m_step_indel_quadratic, transition_count_groups
        from tkfmixdom.jax.core.params import S as Si, M as Mi, I as Ii, D as Di, E as Ei

        for it in range(3):
            agg_n_chi = np.zeros((N, N))
            for x_seq, y_seq in pairs:
                chi, _ = build_nested_trans(main_ins, main_del, t,
                    jnp.array(dom_ins), jnp.array(dom_del),
                    jnp.array(dom_weights), jnp.array(frag_weights),
                    jnp.array(ext_rates))
                st = state_types(K, F)
                _, _, n_chi = forward_backward_2d(
                    safe_log(chi), st, jnp.asarray(x_seq), jnp.asarray(y_seq), sub, pi)
                agg_n_chi += np.asarray(n_chi)

            n_full = get_n_full(agg_n_chi, main_ins, main_del, dom_ins, dom_del,
                                dom_weights, frag_weights, ext_rates)
            Q_old = Q_exp(n_full, main_ins, main_del, dom_ins, dom_del,
                          dom_weights, frag_weights, ext_rates)

            # M-step (matching em_loop exact path)
            ss = exact_suffstats(agg_n_chi, main_ins, main_del, t,
                                 dom_ins, dom_del, dom_weights, frag_weights, ext_rates)

            top_n = jnp.array(ss['top_5x5'])
            eb, ed, es = bdi_stats_from_counts(top_n, main_ins, main_del, t)
            L_top = float(jnp.sum(top_n[:, Mi]) + jnp.sum(top_n[:, Di]))
            M_top = float(jnp.sum(top_n[:, Ei]))
            main_ins, main_del = m_step_indel_quadratic(eb, ed, es, L_top, M_top, t*M_top)
            main_ins = np.clip(main_ins, 1e-5, 5.0)
            main_del = np.clip(main_del, 1e-5, 7.0)

            for d in range(K):
                dom_n = jnp.array(ss['dom_M_5x5'][d])
                if float(dom_n.sum()) < 0.1: continue
                n1k = ss['dom_1mkappa'][d]
                n_entries = float(dom_n[Si].sum())
                T_d = t * (n_entries + n1k)
                ebd, edd, esd = bdi_stats_from_counts(dom_n, dom_ins[d], dom_del[d], t, T=T_d)
                grps = transition_count_groups(dom_n)
                L_d = float(grps['log_kappa']) + ss['dom_kappa'][d]
                M_d = float(grps['log_1mkappa']) + n1k
                di, dd = m_step_indel_quadratic(ebd, edd, esd, L_d, M_d, T_d)
                dom_ins[d] = np.clip(di, 1e-5, 7.0)
                dom_del[d] = np.clip(dd, 1e-5, 7.0)

            dw = ss['dom_w']
            dom_weights = dw / dw.sum()
            for d in range(K):
                fw = ss['frag_w'][d]
                frag_weights[d] = fw / fw.sum()
            for d in range(K):
                for f in range(F):
                    # MixDom2: row-normalize [ext[d,f,:], term[d,f]]
                    row_ext = ss['ext'][d, f, :]  # (F,) transition counts
                    term = ss['term'][d, f]       # scalar termination count
                    total = row_ext.sum() + term
                    if total > 1e-10:
                        ext_rates[d, f, :] = np.clip(row_ext / total, 0.01, 0.99)

            Q_new = Q_exp(n_full, main_ins, main_del, dom_ins, dom_del,
                          dom_weights, frag_weights, ext_rates)

            assert Q_new >= Q_old - 1e-6, (
                f"Aggregate EM iter {it+1}: Q_exploded decreased "
                f"{Q_old:.8f} -> {Q_new:.8f} (delta={Q_new-Q_old:+.8f})")

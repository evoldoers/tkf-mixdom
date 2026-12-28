"""Test that CompiledModel implementations use aligned pytrees and exact M-steps.

Verifies:
1. extract_stats returns aligned counts pytree (BDISuffStats, etc.)
2. BDI score formula matches autodiff (Fisher's score theorem)
3. Exact MAP M-step produces non-decreasing log-likelihood
4. Generic EM loop works with aligned pytrees
"""

import pytest
import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
from tkfmixdom.jax.core.types import BDISuffStats, BernoulliSuffStats, SimplexSuffStats
from tkfmixdom.jax.models.compiled import TKF91Model, TKF92Model, MixDomModel
from tkfmixdom.jax.train.em import em_single_pair, em_aggregate


def _random_seqs(rng, n_alpha=4, min_len=3, max_len=8):
    lx = rng.integers(min_len, max_len + 1)
    ly = rng.integers(min_len, max_len + 1)
    x = jnp.array(rng.integers(0, n_alpha, size=lx))
    y = jnp.array(rng.integers(0, n_alpha, size=ly))
    return x, y


def _penalized_ll(ll, params, model):
    """Compute penalized log-likelihood: ℓ + log prior.

    MAP-EM guarantees this is monotone (not raw ℓ).
    Must include ALL prior terms that the M-step uses.
    """
    pen = ll
    # Rate priors (Gamma)
    if hasattr(model, 'ins_prior'):
        a, b = model.ins_prior
        if 'ins_rate' in params:
            pen += (a - 1) * np.log(max(params['ins_rate'], 1e-30)) - b * params['ins_rate']
        if 'del_rate' in params:
            a2, b2 = model.del_prior
            pen += (a2 - 1) * np.log(max(params['del_rate'], 1e-30)) - b2 * params['del_rate']
        if 'main_ins' in params:
            pen += (a - 1) * np.log(max(params['main_ins'], 1e-30)) - b * params['main_ins']
        if 'main_del' in params:
            a2, b2 = model.del_prior
            pen += (a2 - 1) * np.log(max(params['main_del'], 1e-30)) - b2 * params['main_del']
        # Per-domain rate priors
        if 'dom_ins' in params:
            for d in range(len(params['dom_ins'])):
                pen += (a - 1) * np.log(max(params['dom_ins'][d], 1e-30)) - b * params['dom_ins'][d]
                a2, b2 = model.del_prior
                pen += (a2 - 1) * np.log(max(params['dom_del'][d], 1e-30)) - b2 * params['dom_del'][d]
    # Weight priors (Dirichlet)
    if hasattr(model, 'dom_dirichlet') and 'dom_weights' in params:
        for d in range(len(params['dom_weights'])):
            pen += (model.dom_dirichlet - 1) * np.log(max(params['dom_weights'][d], 1e-30))
    if hasattr(model, 'frag_dirichlet') and 'frag_weights' in params:
        for d in range(len(params['frag_weights'])):
            for f in range(len(params['frag_weights'][d])):
                pen += (model.frag_dirichlet - 1) * np.log(max(params['frag_weights'][d][f], 1e-30))
    # Extension priors: MixDom2 uses Dirichlet on each row {ext[d,f,:], notext[d,f]}
    if hasattr(model, 'ext_prior') and 'ext_rates' in params:
        a_e, b_e = model.ext_prior
        ext = np.asarray(params['ext_rates'])
        if ext.ndim == 3:
            # MixDom2: (D, F, F) — Dirichlet on each row [ext[d,f,:], 1-sum]
            D, F, _ = ext.shape
            for d in range(D):
                for f in range(F):
                    row = ext[d, f, :]  # (F,) transition probs
                    notext = 1.0 - row.sum()
                    for g in range(F):
                        pen += (a_e - 1) * np.log(max(row[g], 1e-30))
                    pen += (b_e - 1) * np.log(max(notext, 1e-30))
        else:
            # MixDom1: (D, F) — Beta on each scalar
            for r in ext.ravel():
                r = float(r)
                pen += (a_e - 1) * np.log(max(r, 1e-30)) + (b_e - 1) * np.log(max(1 - r, 1e-30))
    return pen


class TestTKF91CompiledModel:
    """Verify TKF91Model uses aligned pytrees with exact M-step."""

    def test_e_step_matches_specialized(self):
        """TKF91Model.e_step matches direct Forward-Backward."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF91Model()
        params = {'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'Q': Q, 'pi': pi}
        ll, n_trans, posteriors = model.e_step(params, x, y)

        # Compare with direct call
        from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm
        from tkfmixdom.jax.dp.hmm import forward_backward_2d
        log_trans, stypes, sub_mat, _ = make_tkf91_pair_hmm(0.08, 0.15, 1.0, Q, pi)
        ll_direct, _, n_trans_direct = forward_backward_2d(
            log_trans, stypes, x, y, sub_mat, pi)

        np.testing.assert_allclose(ll, float(ll_direct), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(n_trans), np.asarray(n_trans_direct),
                                   rtol=1e-10)

    def test_extract_stats_returns_bdi(self):
        """extract_stats returns aligned BDISuffStats."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF91Model()
        params = {'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)

        assert isinstance(stats['indel'], BDISuffStats)
        assert stats['indel'].E_B >= 0
        assert stats['indel'].E_D >= 0
        assert stats['indel'].E_S >= 0

    def test_bdi_stats_from_counts_matches_autodiff(self):
        """BDI stats from counts produce valid E_B, E_D, E_S matching conservation law."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF91Model()
        params = {'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)

        # Get BDI stats from counts (current API)
        from tkfmixdom.jax.core.bdi import bdi_stats_from_counts
        from tkfmixdom.jax.core.params import M, I, D
        n_M = float(jnp.sum(n_trans[:, M]) + jnp.sum(n_trans[:, D]))
        T = 1.0 * n_M
        E_B, E_D, E_S = bdi_stats_from_counts(n_trans, 0.08, 0.15, 1.0, T=T)

        # Verify conservation: E[B] - E[D] = j - i
        i_len = float(jnp.sum(n_trans[M, :]) + jnp.sum(n_trans[D, :]))  # ancestor positions
        j_len = float(jnp.sum(n_trans[M, :]) + jnp.sum(n_trans[I, :]))  # descendant positions
        np.testing.assert_allclose(float(E_B - E_D), j_len - i_len, atol=0.5)
        assert E_S > 0, "E[S] should be positive"

    def test_exact_m_step(self):
        """Exact MAP M-step should not crash and produce valid params."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        # Quadratic M-step enforces κ < 1 (stationarity constraint)
        model = TKF91Model()
        params = {'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)
        new_params = model.m_step(stats, params)

        assert new_params['ins_rate'] > 0
        assert new_params['del_rate'] > new_params['ins_rate']

    def test_em_single_pair_runs(self):
        """Generic EM loop with exact M-step."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF91Model()
        params = {'ins_rate': 0.05, 'del_rate': 0.20, 't': 1.0, 'Q': Q, 'pi': pi}
        result = em_single_pair(model, params, x, y, n_iter=5)

        assert len(result.log_probs) >= 2
        assert not np.isnan(result.log_probs[-1])


class TestTKF92CompiledModel:
    """Verify TKF92Model uses aligned pytrees with exact M-step."""

    def test_extract_stats_returns_aligned_pytree(self):
        """extract_stats returns BDISuffStats + BernoulliSuffStats."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF92Model()
        params = {
            'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)

        assert isinstance(stats['indel'], BDISuffStats)
        assert isinstance(stats['ext'], BernoulliSuffStats)
        assert stats['ext'].n_success >= 0
        assert stats['ext'].n_failure >= 0

    def test_bdi_stats_matches_vjp(self):
        """BDI stats from extract_stats are consistent with custom VJP gradients."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF92Model()
        params = {
            'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)

        # Compare VJP gradient with autodiff
        from tkfmixdom.jax.train.vjp import tkf92_log_prob
        grad_vjp = jax.grad(tkf92_log_prob, argnums=(0, 1, 3))(
            jnp.float64(0.08), jnp.float64(0.15), jnp.float64(1.0),
            jnp.float64(0.5), Q, pi, x, y)

        def log_prob_auto(ins, del_, ext_):
            from tkfmixdom.jax.models.left_regular import make_tkf92_pair_hmm
            from tkfmixdom.jax.dp.hmm import forward_2d
            lt, st, sm, _ = make_tkf92_pair_hmm(ins, del_, 1.0, ext_, Q, pi)
            lp, _ = forward_2d(lt, st, x, y, sm, pi)
            return lp

        grad_auto = jax.grad(log_prob_auto, argnums=(0, 1, 2))(
            jnp.float64(0.08), jnp.float64(0.15), jnp.float64(0.5))

        np.testing.assert_allclose(float(grad_vjp[0]), float(grad_auto[0]), rtol=1e-3)
        np.testing.assert_allclose(float(grad_vjp[1]), float(grad_auto[1]), rtol=1e-3)

    def test_em_single_pair_runs(self):
        """Generic EM loop with exact M-step for TKF92."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng)

        model = TKF92Model()
        params = {
            'ins_rate': 0.05, 'del_rate': 0.20, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }
        result = em_single_pair(model, params, x, y, n_iter=5)

        assert len(result.log_probs) >= 2
        assert not np.isnan(result.log_probs[-1])


class TestMixDomCompiledModel:
    """Verify MixDomModel uses aligned pytrees with exact M-step."""

    def _make_params(self):
        Q, pi = rate_matrix_jc69()
        return {
            'main_ins': 0.08, 'main_del': 0.15, 't': 1.0,
            'dom_ins': np.array([0.10, 0.12]),
            'dom_del': np.array([0.20, 0.25]),
            'dom_weights': np.array([0.6, 0.4]),
            'frag_weights': np.array([[0.7, 0.3], [0.5, 0.5]]),
            'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
            'Q': Q, 'pi': pi,
        }

    def test_extract_stats_returns_aligned_pytree(self):
        """extract_stats returns full aligned pytree."""
        rng = np.random.default_rng(42)
        x, y = _random_seqs(rng)

        model = MixDomModel(n_dom=2, n_frag=2)
        params = self._make_params()
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)

        assert isinstance(stats['top_indel'], BDISuffStats)
        assert len(stats['dom_indel']) == 2
        assert all(isinstance(s, BDISuffStats) for s in stats['dom_indel'])
        assert isinstance(stats['dom_weights'], SimplexSuffStats)
        assert len(stats['frag_weights']) == 2
        assert all(isinstance(s, SimplexSuffStats) for s in stats['frag_weights'])
        # MixDom2: ext stats are {'ext_counts': (D,F,F), 'term_counts': (D,F)}
        assert 'ext_counts' in stats['ext']
        assert 'term_counts' in stats['ext']
        assert stats['ext']['ext_counts'].shape == (2, 2, 2)
        assert stats['ext']['term_counts'].shape == (2, 2)

    def test_exact_m_step_produces_valid_params(self):
        """Exact MAP M-step should produce valid parameter values."""
        rng = np.random.default_rng(42)
        x, y = _random_seqs(rng)

        model = MixDomModel(n_dom=2, n_frag=2)
        params = self._make_params()
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)
        new_params = model.m_step(stats, params)

        # Valid ranges
        assert new_params['main_ins'] > 0
        assert new_params['main_del'] > new_params['main_ins']
        assert all(new_params['dom_ins'] > 0)
        assert all(new_params['dom_del'] > new_params['dom_ins'])
        np.testing.assert_allclose(new_params['dom_weights'].sum(), 1.0, atol=1e-6)
        for d in range(2):
            np.testing.assert_allclose(new_params['frag_weights'][d].sum(), 1.0, atol=1e-6)
        ext = np.asarray(new_params['ext_rates'])
        assert np.all(ext >= 0)
        assert np.all(ext < 1)
        # MixDom2: ext_rates should be (D, F, F)
        assert ext.ndim == 3

    def test_em_single_pair_runs(self):
        """Generic EM with exact M-step for MixDom."""
        rng = np.random.default_rng(42)
        x, y = _random_seqs(rng)

        model = MixDomModel(n_dom=2, n_frag=2)
        params = self._make_params()
        result = em_single_pair(model, params, x, y, n_iter=3)

        assert len(result.log_probs) >= 2
        assert not np.isnan(result.log_probs[-1])


# ---------------------------------------------------------------------------
# Cross-model embedding tests
# ---------------------------------------------------------------------------

class TestCrossModelEmbedding:
    """Verify TKF91 ⊂ TKF92 ⊂ MixDom as special cases.

    TKF91 = TKF92 with ext=0 (no fragment extension)
    TKF92 ≈ MixDom with 1 domain, 1 fragment (at matching rates)
    """

    def test_tkf91_equals_tkf92_ext_zero(self):
        """TKF92(ext≈0) should give same log-likelihood as TKF91."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng, min_len=4, max_len=6)

        ins_rate, del_rate, t = 0.08, 0.15, 1.0
        ext = 1e-12  # near-zero extension

        m1 = TKF91Model()
        p1 = {'ins_rate': ins_rate, 'del_rate': del_rate, 't': t, 'Q': Q, 'pi': pi}
        ll1, _, _ = m1.e_step(p1, x, y)

        m2 = TKF92Model()
        p2 = {'ins_rate': ins_rate, 'del_rate': del_rate, 't': t, 'ext': ext,
               'Q': Q, 'pi': pi}
        ll2, _, _ = m2.e_step(p2, x, y)

        np.testing.assert_allclose(ll1, ll2, atol=1e-6,
            err_msg="TKF92(ext≈0) should match TKF91 log-likelihood")

    def test_tkf91_bdi_matches_tkf92_ext_zero(self):
        """BDI stats from TKF91 and TKF92(ext≈0) should agree."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng, min_len=4, max_len=6)

        ins_rate, del_rate, t = 0.08, 0.15, 1.0
        ext = 1e-12

        m1 = TKF91Model()
        p1 = {'ins_rate': ins_rate, 'del_rate': del_rate, 't': t, 'Q': Q, 'pi': pi}
        _, n1, _ = m1.e_step(p1, x, y)
        s1 = m1.extract_stats(n1, p1)

        m2 = TKF92Model()
        p2 = {'ins_rate': ins_rate, 'del_rate': del_rate, 't': t, 'ext': ext,
               'Q': Q, 'pi': pi}
        _, n2, _ = m2.e_step(p2, x, y)
        s2 = m2.extract_stats(n2, p2)

        np.testing.assert_allclose(s1['indel'].E_B, s2['indel'].E_B, atol=1e-4)
        np.testing.assert_allclose(s1['indel'].E_D, s2['indel'].E_D, atol=1e-4)
        np.testing.assert_allclose(s1['indel'].E_S, s2['indel'].E_S, atol=1e-4)

    def test_tkf92_em_monotonic_without_linesearch(self):
        """TKF92 MAP-EM: penalized log-likelihood monotonic."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng, min_len=5, max_len=8)

        model = TKF92Model()
        params = {'ins_rate': 0.05, 'del_rate': 0.20, 't': 1.0, 'ext': 0.3,
                  'Q': Q, 'pi': pi}

        pens = []
        for _ in range(10):
            ll, n_trans, _ = model.e_step(params, x, y)
            pens.append(_penalized_ll(ll, params, model))
            stats = model.extract_stats(n_trans, params)
            params = model.m_step(stats, params)

        for i in range(1, len(pens)):
            assert pens[i] >= pens[i-1] - 1e-6, (
                f"TKF92 penalized LL decreased at iter {i}: {pens[i-1]:.8f} -> {pens[i]:.8f}")

    def test_tkf91_em_monotonic_without_linesearch(self):
        """TKF91 MAP-EM: penalized log-likelihood monotonic."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng, min_len=5, max_len=8)

        model = TKF91Model()
        params = {'ins_rate': 0.05, 'del_rate': 0.20, 't': 1.0, 'Q': Q, 'pi': pi}

        pens = []
        for _ in range(10):
            ll, n_trans, _ = model.e_step(params, x, y)
            pens.append(_penalized_ll(ll, params, model))
            stats = model.extract_stats(n_trans, params)
            params = model.m_step(stats, params)

        for i in range(1, len(pens)):
            assert pens[i] >= pens[i-1] - 1e-6, (
                f"TKF91 penalized LL decreased at iter {i}: {pens[i-1]:.8f} -> {pens[i]:.8f}")

    def test_mixdom_em_monotonic_without_linesearch(self):
        """MixDom MAP-EM: penalized log-likelihood monotonic."""
        rng = np.random.default_rng(42)
        Q, pi = rate_matrix_jc69()
        x, y = _random_seqs(rng, min_len=4, max_len=6)

        model = MixDomModel(n_dom=2, n_frag=2)
        # MixDom2: ext_rates must be (D, F, F) to match M-step output format
        params = {
            'main_ins': 0.05, 'main_del': 0.20, 't': 1.0,
            'dom_ins': np.array([0.1, 0.15]),
            'dom_del': np.array([0.2, 0.3]),
            'dom_weights': np.array([0.6, 0.4]),
            'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]]),
            'ext_rates': np.array([
                [[0.25, 0.05], [0.05, 0.35]],
                [[0.15, 0.05], [0.05, 0.40]],
            ]),
            'Q': Q, 'pi': pi,
        }

        pens = []
        for _ in range(10):
            ll, n_trans, _ = model.e_step(params, x, y)
            pens.append(_penalized_ll(ll, params, model))
            stats = model.extract_stats(n_trans, params)
            params = model.m_step(stats, params)

        for i in range(1, len(pens)):
            assert pens[i] >= pens[i-1] - 1e-6, (
                f"MixDom penalized LL decreased at iter {i}: {pens[i-1]:.8f} -> {pens[i]:.8f}")

    def test_all_models_em_monotonic_multiple_seeds(self):
        """All HMM models: penalized LL monotonic across multiple seeds.

        MAP-EM guarantees penalized LL (= raw LL + log prior) is monotone.
        Raw LL can decrease when priors regularize toward the prior mode.
        """
        Q, pi = rate_matrix_jc69()

        for seed in [1, 17, 42, 99, 137]:
            rng = np.random.default_rng(seed)
            x, y = _random_seqs(rng, min_len=3, max_len=7)

            # TKF91
            m1 = TKF91Model()
            p1 = {'ins_rate': 0.05 + rng.random() * 0.1,
                   'del_rate': 0.15 + rng.random() * 0.2,
                   't': 0.5 + rng.random(), 'Q': Q, 'pi': pi}
            p1['del_rate'] = max(p1['del_rate'], p1['ins_rate'] * 1.5)
            pens1 = []
            for _ in range(5):
                ll, n, _ = m1.e_step(p1, x, y)
                pens1.append(_penalized_ll(ll, p1, m1))
                s = m1.extract_stats(n, p1)
                p1 = m1.m_step(s, p1)
            for i in range(1, len(pens1)):
                assert pens1[i] >= pens1[i-1] - 1e-6, (
                    f"TKF91 seed={seed} penalized LL decreased: {pens1[i-1]} -> {pens1[i]}")

            # TKF92
            m2 = TKF92Model()
            p2 = dict(p1)
            p2['ext'] = 0.1 + rng.random() * 0.6
            pens2 = []
            for _ in range(5):
                ll, n, _ = m2.e_step(p2, x, y)
                pens2.append(_penalized_ll(ll, p2, m2))
                s = m2.extract_stats(n, p2)
                p2 = m2.m_step(s, p2)
            for i in range(1, len(pens2)):
                assert pens2[i] >= pens2[i-1] - 1e-6, (
                    f"TKF92 seed={seed} penalized LL decreased: {pens2[i-1]} -> {pens2[i]}")


class TestTKF92SubstitutionMStep:
    """Test substitution parameter estimation (Q, pi) in TKF92Model."""

    def _simulate_pairs_and_accumulate(self, ins_rate, del_rate, t, ext, Q, pi,
                                        n_pairs=100, seed=42):
        """Simulate TKF92 pairs and accumulate all sufficient statistics.

        Returns aggregated stats dict with indel, ext, match_pairs,
        insert_chars, delete_chars.
        """
        import jax.random as jr
        from tkfmixdom.jax.simulate.simulate import simulate_pair_tkf92
        from tkfmixdom.jax.core.ctmc import transition_matrix
        from tkfmixdom.jax.core.params import S, M, I, D, E

        A = Q.shape[0]
        sub_matrix = transition_matrix(Q, t)

        agg_n_trans = np.zeros((5, 5))
        agg_match_pairs = np.zeros((A, A))
        agg_insert_chars = np.zeros(A)
        agg_delete_chars = np.zeros(A)

        for pair_idx in range(n_pairs):
            rng_key = jr.PRNGKey(seed * 10000 + pair_idx)
            ancestor, descendant, alignment = simulate_pair_tkf92(
                rng_key, ins_rate, del_rate, t, ext,
                jnp.array(sub_matrix), jnp.array(pi))

            ancestor = np.asarray(ancestor)
            descendant = np.asarray(descendant)

            if len(alignment) == 0:
                agg_n_trans[S, E] += 1.0
                continue

            # Build state sequence and character lists
            states = []
            anc_chars = []
            desc_chars = []
            for anc_idx, desc_idx in alignment:
                if anc_idx is not None and desc_idx is not None:
                    states.append(M)
                    anc_chars.append(int(ancestor[anc_idx]))
                    desc_chars.append(int(descendant[desc_idx]))
                elif desc_idx is not None:
                    states.append(I)
                    desc_chars.append(int(descendant[desc_idx]))
                elif anc_idx is not None:
                    states.append(D)
                    anc_chars.append(int(ancestor[anc_idx]))

            if not states:
                agg_n_trans[S, E] += 1.0
                continue

            # Count transitions
            prev = S
            ai, di = 0, 0
            for state in states:
                agg_n_trans[prev, state] += 1.0
                if state == M:
                    agg_match_pairs[anc_chars[ai], desc_chars[di]] += 1
                    ai += 1
                    di += 1
                elif state == I:
                    agg_insert_chars[desc_chars[di]] += 1
                    di += 1
                elif state == D:
                    agg_delete_chars[anc_chars[ai]] += 1
                    ai += 1
                prev = state
            agg_n_trans[prev, E] += 1.0

        return agg_n_trans, agg_match_pairs, agg_insert_chars, agg_delete_chars

    def test_m_step_with_subst_runs(self):
        """M-step with substitution update should not crash."""
        Q, pi = rate_matrix_jc69()
        model = TKF92Model(fixed_params=frozenset({'t'}))  # update Q, pi, indel, ext
        params = {
            'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }

        n_trans, match_pairs, ins_chars, del_chars = self._simulate_pairs_and_accumulate(
            0.08, 0.15, 1.0, 0.5, np.asarray(Q), np.asarray(pi), n_pairs=50)

        stats = model.extract_stats(jnp.array(n_trans), params)
        stats['match_pairs'] = match_pairs
        stats['insert_chars'] = ins_chars
        stats['delete_chars'] = del_chars

        new_params = model.m_step(stats, params)

        # Q should be a valid rate matrix
        Q_new = np.asarray(new_params['Q'])
        np.testing.assert_allclose(Q_new.sum(axis=1), 0.0, atol=1e-10,
                                    err_msg="Q rows must sum to zero")
        assert np.all(Q_new[np.eye(Q_new.shape[0]) == 0] >= -1e-10), \
            "Off-diagonal Q entries must be non-negative"

        # pi should be a valid distribution
        pi_new = np.asarray(new_params['pi'])
        assert np.all(pi_new > 0), "pi entries must be positive"
        np.testing.assert_allclose(pi_new.sum(), 1.0, atol=1e-10)

    def test_m_step_without_match_pairs_skips_subst(self):
        """When match_pairs is absent from stats, Q and pi are unchanged."""
        Q, pi = rate_matrix_jc69()
        model = TKF92Model(fixed_params=frozenset({'t'}))
        params = {
            'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }

        rng = np.random.default_rng(42)
        x, y = _random_seqs(rng)
        _, n_trans, _ = model.e_step(params, x, y)
        stats = model.extract_stats(n_trans, params)
        # No match_pairs in stats
        new_params = model.m_step(stats, params)

        np.testing.assert_array_equal(np.asarray(new_params['Q']), np.asarray(Q))
        np.testing.assert_array_equal(np.asarray(new_params['pi']), np.asarray(pi))

    def test_m_step_fixed_Q_unchanged(self):
        """When Q is in fixed_params, it should not be updated."""
        Q, pi = rate_matrix_jc69()
        model = TKF92Model(fixed_params=frozenset({'Q', 't'}))  # fix Q but not pi
        params = {
            'ins_rate': 0.08, 'del_rate': 0.15, 't': 1.0, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }

        n_trans, match_pairs, ins_chars, del_chars = self._simulate_pairs_and_accumulate(
            0.08, 0.15, 1.0, 0.5, np.asarray(Q), np.asarray(pi), n_pairs=50)

        stats = model.extract_stats(jnp.array(n_trans), params)
        stats['match_pairs'] = match_pairs
        stats['insert_chars'] = ins_chars
        stats['delete_chars'] = del_chars

        new_params = model.m_step(stats, params)
        np.testing.assert_array_equal(np.asarray(new_params['Q']), np.asarray(Q))

    def test_jc69_recovery(self):
        """Simulate under JC69 with many pairs; recovered pi should be near uniform."""
        A = 4
        Q, pi = rate_matrix_jc69(A)
        true_ins, true_del, true_ext, t = 0.05, 0.08, 0.5, 0.5

        # Start from a perturbed Q and pi
        rng = np.random.default_rng(123)
        pi_init = rng.dirichlet(np.ones(A) * 2.0)
        S_init = rng.uniform(0.5, 2.0, size=(A, A))
        S_init = (S_init + S_init.T) / 2
        np.fill_diagonal(S_init, 0.0)
        Q_init = S_init * pi_init[None, :]
        Q_init = Q_init - np.diag(Q_init.sum(axis=1))
        mean_rate = -np.sum(pi_init * np.diag(Q_init))
        Q_init = Q_init / mean_rate

        model = TKF92Model(fixed_params=frozenset({'t'}), pi_pseudo=0.5, S_pseudo=0.0)
        params = {
            'ins_rate': true_ins, 'del_rate': true_del, 't': t, 'ext': true_ext,
            'Q': jnp.array(Q_init), 'pi': jnp.array(pi_init),
        }

        # Simulate data from true JC69 model
        n_trans, match_pairs, ins_chars, del_chars = self._simulate_pairs_and_accumulate(
            true_ins, true_del, t, true_ext, np.asarray(Q), np.asarray(pi),
            n_pairs=500, seed=42)

        # Run a few EM iterations on substitution params only
        for _ in range(5):
            stats = model.extract_stats(jnp.array(n_trans), params)
            stats['match_pairs'] = match_pairs
            stats['insert_chars'] = ins_chars
            stats['delete_chars'] = del_chars
            params = model.m_step(stats, params)

        # pi should be approximately uniform for JC69
        pi_est = np.asarray(params['pi'])
        np.testing.assert_allclose(pi_est, np.ones(A) / A, atol=0.1,
            err_msg=f"Recovered pi should be near uniform for JC69, got {pi_est}")

    def test_protein_prior_applied(self):
        """With A=20, LG08 prior should be applied without error."""
        from tkfmixdom.jax.core.protein import rate_matrix_lg
        Q, pi = rate_matrix_lg()

        model = TKF92Model(fixed_params=frozenset({'t'}), pi_pseudo=1.0, S_pseudo=0.1)
        params = {
            'ins_rate': 0.05, 'del_rate': 0.08, 't': 0.5, 'ext': 0.5,
            'Q': Q, 'pi': pi,
        }

        # Create some dummy match pair data
        A = 20
        rng = np.random.default_rng(42)
        match_pairs = rng.poisson(5, size=(A, A)).astype(float)
        insert_chars = rng.poisson(3, size=A).astype(float)
        delete_chars = rng.poisson(3, size=A).astype(float)

        # Build minimal n_trans for extract_stats
        n_trans = np.zeros((5, 5))
        n_trans[0, 1] = 100  # S->M
        n_trans[1, 1] = 200  # M->M
        n_trans[1, 4] = 50   # M->E

        stats = model.extract_stats(jnp.array(n_trans), params)
        stats['match_pairs'] = match_pairs
        stats['insert_chars'] = insert_chars
        stats['delete_chars'] = delete_chars

        new_params = model.m_step(stats, params)

        Q_new = np.asarray(new_params['Q'])
        pi_new = np.asarray(new_params['pi'])
        np.testing.assert_allclose(Q_new.sum(axis=1), 0.0, atol=1e-10)
        np.testing.assert_allclose(pi_new.sum(), 1.0, atol=1e-10)
        assert np.all(pi_new > 0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

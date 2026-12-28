"""Tests for the uniform likelihood API (train/likelihood.py).

Verifies observed_ll, expected_ll, e_step, and substitution_suffstats
for all supported models. Includes gradient tests for both structural
and substitution parameters.
"""

import pytest
import numpy as np
import jax
import jax.numpy as jnp

from tkfmixdom.jax.train.likelihood import (
    observed_ll, expected_ll, e_step, substitution_suffstats,
    chi_q_from_bdi, observation_counts_2d,
)
from tkfmixdom.jax.train.vjp import (
    tkf91_log_prob, tkf91_log_prob_cond, tkf92_log_prob, mixdom_log_prob,
)
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf91_trans, tkf92_trans
from tkfmixdom.jax.dp.hmm import forward_backward_2d, safe_log
from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types


@pytest.fixture
def jc69():
    Q, pi = rate_matrix_jc69(4)
    return Q, pi


@pytest.fixture
def seqs():
    return jnp.array([0, 1, 2, 0]), jnp.array([0, 1, 3])


# ================================================================
# E-step tests
# ================================================================

class TestEStep:
    def test_tkf91_returns_valid(self, jc69, seqs):
        Q, pi = jc69
        x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        lp, n_trans, ss = e_step('tkf91', params, x, y)
        match_pairs = ss['match_pairs']
        assert np.isfinite(lp)
        assert len(match_pairs) > 0
        assert all(w > 0 for _, _, w in match_pairs)

    def test_tkf92_returns_valid(self, jc69, seqs):
        Q, pi = jc69
        x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0,
                  'ext': 0.3, 'Q': Q, 'pi': pi}
        lp, n_trans, ss = e_step('tkf92', params, x, y)
        assert np.isfinite(lp)

    def test_mixdom_returns_valid(self, jc69, seqs):
        Q, pi = jc69
        x, y = seqs
        params = {
            'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
            'dom_ins': np.array([0.04]), 'dom_del': np.array([0.08]),
            'dom_weights': np.array([1.0]),
            'frag_weights': np.array([[1.0]]),
            'ext_rates': np.array([[0.3]]),
            'Q': Q, 'pi': pi,
        }
        lp, n_trans, ss = e_step('mixdom', params, x, y)
        assert np.isfinite(lp)


# ================================================================
# observed_ll tests
# ================================================================

class TestObservedLL:
    def test_tkf91_matches_vjp(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        ll = observed_ll('tkf91', params, x, y)
        ll_ref = tkf91_log_prob(0.05, 0.10, 1.0, Q, pi, x, y)
        np.testing.assert_allclose(float(ll), float(ll_ref), rtol=1e-10)

    def test_tkf91_cond_matches_vjp(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        np.testing.assert_allclose(
            float(observed_ll('tkf91_cond', params, x, y)),
            float(tkf91_log_prob_cond(0.05, 0.10, 1.0, Q, pi, x, y)), rtol=1e-10)

    def test_tkf92_matches_vjp(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'ext': 0.3, 'Q': Q, 'pi': pi}
        np.testing.assert_allclose(
            float(observed_ll('tkf92', params, x, y)),
            float(tkf92_log_prob(0.05, 0.10, 1.0, 0.3, Q, pi, x, y)), rtol=1e-10)

    def test_tkf91_gradient(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        grad = jax.grad(lambda p: observed_ll('tkf91', p, x, y))(params)
        grad_ref = jax.grad(tkf91_log_prob, argnums=(0, 1))(0.05, 0.10, 1.0, Q, pi, x, y)
        np.testing.assert_allclose(float(grad['ins_rate']), float(grad_ref[0]), rtol=1e-6)
        np.testing.assert_allclose(float(grad['del_rate']), float(grad_ref[1]), rtol=1e-6)

    def test_tkf92_gradient(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'ext': 0.3, 'Q': Q, 'pi': pi}
        grad = jax.grad(lambda p: observed_ll('tkf92', p, x, y))(params)
        grad_ref = jax.grad(tkf92_log_prob, argnums=(0, 1, 3))(0.05, 0.10, 1.0, 0.3, Q, pi, x, y)
        np.testing.assert_allclose(float(grad['ins_rate']), float(grad_ref[0]), rtol=1e-6)
        np.testing.assert_allclose(float(grad['ext']), float(grad_ref[2]), rtol=1e-6)

    def test_unknown_model_raises(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        with pytest.raises(ValueError):
            observed_ll('unknown', {'Q': Q, 'pi': pi, 't': 1.0}, x, y)


# ================================================================
# expected_ll (Q-function) tests — structural params
# ================================================================

class TestExpectedLLStructural:
    def test_tkf91_value(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, _ = e_step('tkf91', params, x, y)
        q = expected_ll('tkf91', params, n_trans)
        tau = tkf91_trans(0.05, 0.10, 1.0)
        np.testing.assert_allclose(float(q), float(jnp.sum(n_trans * safe_log(tau))), rtol=1e-10)

    def test_tkf91_gradient(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, _ = e_step('tkf91', params, x, y)
        grad = jax.grad(lambda p: expected_ll('tkf91', p, n_trans))(params)
        eps = 1e-7
        p_p = {**params, 'ins_rate': 0.05 + eps}
        p_m = {**params, 'ins_rate': 0.05 - eps}
        fd = (float(expected_ll('tkf91', p_p, n_trans)) -
              float(expected_ll('tkf91', p_m, n_trans))) / (2 * eps)
        np.testing.assert_allclose(float(grad['ins_rate']), fd, rtol=1e-5)

    def test_tkf92_ext_gradient(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'ext': 0.3, 'Q': Q, 'pi': pi}
        _, n_trans, _ = e_step('tkf92', params, x, y)
        grad = jax.grad(lambda p: expected_ll('tkf92', p, n_trans))(params)
        eps = 1e-7
        fd = (float(expected_ll('tkf92', {**params, 'ext': 0.3+eps}, n_trans)) -
              float(expected_ll('tkf92', {**params, 'ext': 0.3-eps}, n_trans))) / (2*eps)
        np.testing.assert_allclose(float(grad['ext']), fd, rtol=1e-5)


# ================================================================
# expected_ll — substitution params (Q-function w.r.t. rate matrix)
# ================================================================

class TestExpectedLLSubstitution:
    """Tests that d(Q_subst)/d(Q_ij) = u_ij/Q_ij (off-diagonal) and w_i (diagonal)."""

    def test_subst_q_function_value(self, jc69, seqs):
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, ss = e_step('tkf91', params, x, y)
        agg_u, agg_w = substitution_suffstats(Q, pi, 1.0, ss['match_pairs'])
        q = expected_ll('tkf91', params, n_trans, subst_suffstats=(agg_u, agg_w))
        assert jnp.isfinite(q)
        # Q_subst should be negative (log of probabilities)
        q_struct = expected_ll('tkf91', params, n_trans)
        q_subst = float(q) - float(q_struct)
        assert q_subst < 0, f"Q_subst should be negative, got {q_subst}"

    def test_subst_gradient_off_diagonal(self, jc69, seqs):
        """d(Q_subst)/d(Q_ij) = agg_u[i,j] / Q[i,j] for i≠j."""
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, ss = e_step('tkf91', params, x, y)
        agg_u, agg_w = substitution_suffstats(Q, pi, 1.0, ss['match_pairs'])

        grad_Q = jax.grad(lambda q: expected_ll('tkf91',
            {**params, 'Q': q}, n_trans, subst_suffstats=(agg_u, agg_w)))(Q)

        # Check off-diagonal: d/dQ[0,1] = u[0,1] / Q[0,1]
        for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
            closed_form = agg_u[i, j] / float(Q[i, j])
            np.testing.assert_allclose(
                float(grad_Q[i, j]), closed_form, rtol=1e-6,
                err_msg=f"d(Q_subst)/d(Q[{i},{j}]): auto={float(grad_Q[i,j])}, cf={closed_form}")

    def test_subst_gradient_diagonal(self, jc69, seqs):
        """d(Q_subst)/d(Q_ii) = agg_w[i]."""
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'Q': Q, 'pi': pi}
        _, n_trans, ss = e_step('tkf91', params, x, y)
        agg_u, agg_w = substitution_suffstats(Q, pi, 1.0, ss['match_pairs'])

        grad_Q = jax.grad(lambda q: expected_ll('tkf91',
            {**params, 'Q': q}, n_trans, subst_suffstats=(agg_u, agg_w)))(Q)

        for i in range(4):
            np.testing.assert_allclose(
                float(grad_Q[i, i]), agg_w[i], rtol=1e-6,
                err_msg=f"d(Q_subst)/d(Q[{i},{i}]): auto={float(grad_Q[i,i])}, cf={agg_w[i]}")

    def test_subst_gradient_tkf92(self, jc69, seqs):
        """Substitution gradient works for TKF92 too."""
        Q, pi = jc69; x, y = seqs
        params = {'ins_rate': 0.05, 'del_rate': 0.10, 't': 1.0, 'ext': 0.3, 'Q': Q, 'pi': pi}
        _, n_trans, ss = e_step('tkf92', params, x, y)
        agg_u, agg_w = substitution_suffstats(Q, pi, 1.0, ss['match_pairs'])

        grad_Q = jax.grad(lambda q: expected_ll('tkf92',
            {**params, 'Q': q}, n_trans, subst_suffstats=(agg_u, agg_w)))(Q)

        # Off-diagonal check
        closed_form = agg_u[0, 1] / float(Q[0, 1])
        np.testing.assert_allclose(float(grad_Q[0, 1]), closed_form, rtol=1e-6)

    def test_subst_gradient_mixdom(self, jc69, seqs):
        """Substitution gradient works for MixDom too."""
        Q, pi = jc69; x, y = seqs
        params = {
            'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
            'dom_ins': np.array([0.04]), 'dom_del': np.array([0.08]),
            'dom_weights': np.array([1.0]),
            'frag_weights': np.array([[1.0]]),
            'ext_rates': np.array([[0.3]]),
            'Q': Q, 'pi': pi,
        }
        _, n_trans, ss = e_step('mixdom', params, x, y)
        agg_u, agg_w = substitution_suffstats(Q, pi, 1.0, ss['match_pairs'])

        grad_Q = jax.grad(lambda q: expected_ll('mixdom',
            {**params, 'Q': q}, jnp.array(np.asarray(n_trans)),
            subst_suffstats=(agg_u, agg_w)))(Q)

        closed_form = agg_u[0, 1] / float(Q[0, 1])
        np.testing.assert_allclose(float(grad_Q[0, 1]), closed_form, rtol=1e-6)


# ================================================================
# expected_ll — MixDom2 (per-class HR + classdist + linear-π)
# ================================================================

class TestExpectedLLMixDom2:
    """Phase 2: expected_ll for the per-fragment site-class mixture model.

    The MixDom2 Q-function adds three terms beyond MixDom1's chi-related
    Q_struct:
      - per-class HR substitution: Σ_c [Σ_{a≠b} U_c·log Q_c + Σ_a W_c·Q_c[a,a]]
      - linear-π factor: Σ_c Σ_a V_c[c,a]·log π_c[a]
      - classdist: Σ_d Σ_f Σ_c classdist_counts[d,f,c]·log classdist[d,f,c]
    """

    def _toy_params(self, n_dom=2, n_frag=2, n_classes=3, A=4, seed=11):
        rng = np.random.RandomState(seed)
        # Per-class symmetric exchange + per-class equilibrium
        S = rng.gamma(2.0, 1.0, (n_classes, A, A))
        S = (S + np.transpose(S, (0, 2, 1))) / 2
        for c in range(n_classes):
            np.fill_diagonal(S[c], 0.0)
        pis = np.stack([rng.dirichlet(np.ones(A) * 2.0)
                         for _ in range(n_classes)])
        cd = np.stack(
            [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
             for _ in range(n_dom)])
        return {
            'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
            'dom_ins': np.array([0.06, 0.07]),
            'dom_del': np.array([0.11, 0.12]),
            'dom_weights': np.array([0.6, 0.4]),
            'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]]),
            'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
            'class_S_exch': S,
            'class_pis': pis,
            'classdist': cd,
        }

    def _toy_suffstats(self, n_dom=2, n_frag=2, n_classes=3, A=4, seed=23):
        """Synthetic per-class suff-stats with the right shapes.

        Real values come from `_process_pairs_batched` in production; here
        we synthesise positive count tensors so the gradient checks have
        non-trivial weights at every parameter axis.
        """
        rng = np.random.RandomState(seed)
        return {
            'class_W': rng.gamma(2.0, 1.0, (n_classes, A)),
            'class_U': np.where(np.eye(A)[None].astype(bool), 0.0,
                                 rng.gamma(2.0, 1.0, (n_classes, A, A))),
            'class_match_counts': rng.gamma(1.0, 1.0, (n_classes, A, A)),
            'class_insert_counts': rng.gamma(1.0, 1.0, (n_classes, A)),
            'class_delete_counts': rng.gamma(1.0, 1.0, (n_classes, A)),
            'classdist_counts': rng.gamma(1.0, 1.0, (n_dom, n_frag, n_classes)),
        }

    def test_mixdom2_q_function_finite(self):
        """expected_ll for MixDom2 returns a finite scalar."""
        n_dom, n_frag, n_cls, A = 2, 2, 3, 4
        params = self._toy_params(n_dom, n_frag, n_cls, A)
        ss = self._toy_suffstats(n_dom, n_frag, n_cls, A)

        ns = 2 + 5 * n_dom * n_frag
        n_trans = np.zeros((ns, ns))
        n_trans[0, 2] = 1.0  # SS → first body state
        n_trans[2, 1] = 1.0  # → EE

        q = expected_ll('mixdom2', params, n_trans, subst_suffstats=ss)
        assert jnp.isfinite(q), f"Q-function not finite: {q}"

    def test_mixdom2_classdist_gradient_closed_form(self):
        """∂Q/∂classdist[d, f, c] = classdist_counts[d, f, c] / classdist[d, f, c].

        This is the Dirichlet score-function identity for the per-(d, f)
        categorical class distribution.
        """
        n_dom, n_frag, n_cls, A = 2, 2, 3, 4
        params = self._toy_params(n_dom, n_frag, n_cls, A)
        ss = self._toy_suffstats(n_dom, n_frag, n_cls, A)

        ns = 2 + 5 * n_dom * n_frag
        n_trans = jnp.zeros((ns, ns)).at[0, 2].set(1.0).at[2, 1].set(1.0)

        def f(cd):
            p = {**params, 'classdist': cd}
            return expected_ll('mixdom2', p, n_trans, subst_suffstats=ss)

        grad_cd = jax.grad(f)(jnp.asarray(params['classdist']))
        expected = ss['classdist_counts'] / params['classdist']
        np.testing.assert_allclose(np.asarray(grad_cd), expected, rtol=1e-6)

    def test_mixdom2_class_pis_linear_gradient_closed_form(self):
        """∂Q/∂class_pis[c, a] from the LINEAR factor only.

        Total ∂Q/∂π_c[a] picks up contributions from both the linear-π
        factor (V_c[c, a] / π_c[a]) AND the HR Σ_{a≠b} U_c[a, b]·log Q_c[a, b]
        term (which has log π_c[b] inside, so contributes Σ_{a≠b} U_c[b, a] / π_c[a]
        to the gradient w.r.t. π_c[a]). This test isolates the linear-π
        contribution by setting U=0 first.
        """
        n_dom, n_frag, n_cls, A = 2, 2, 3, 4
        params = self._toy_params(n_dom, n_frag, n_cls, A)
        ss = self._toy_suffstats(n_dom, n_frag, n_cls, A)
        ss['class_U'] = np.zeros_like(ss['class_U'])  # zero U: isolate linear-π
        ss['class_W'] = np.zeros_like(ss['class_W'])  # also isolate from diag

        ns = 2 + 5 * n_dom * n_frag
        n_trans = jnp.zeros((ns, ns)).at[0, 2].set(1.0).at[2, 1].set(1.0)

        def f(pi_cls):
            p = {**params, 'class_pis': pi_cls}
            return expected_ll('mixdom2', p, n_trans, subst_suffstats=ss)

        grad_pi = jax.grad(f)(jnp.asarray(params['class_pis']))
        # Linear-only: V_c[c, a] / π_c[a]
        V_c = (ss['class_match_counts'].sum(axis=-1)
               + ss['class_insert_counts']
               + ss['class_delete_counts'])
        expected = V_c / params['class_pis']
        np.testing.assert_allclose(np.asarray(grad_pi), expected, rtol=1e-6)

    def test_mixdom2_class_S_exch_gradient_closed_form_offdiag(self):
        """∂Q/∂class_S_exch[c, a, b] (a ≠ b) = U_c[a, b] / class_S_exch[c, a, b].

        Q_c[a, b] = S_c[a, b] · π_c[b]; ∂log Q_c[a, b]/∂S_c[a, b] = 1/S_c[a, b].
        The diagonal Q_c[a, a] = -Σ_{b≠a} S_c[a, b] · π_c[b] also depends
        on S_c (via the row sum), so the W-term contributes W_c[a]·(-π_c[b])
        to ∂Q/∂S_c[a, b]. To isolate the off-diagonal U-term, we set W = 0.
        """
        n_dom, n_frag, n_cls, A = 2, 2, 3, 4
        params = self._toy_params(n_dom, n_frag, n_cls, A)
        ss = self._toy_suffstats(n_dom, n_frag, n_cls, A)
        ss['class_W'] = np.zeros_like(ss['class_W'])  # isolate U

        ns = 2 + 5 * n_dom * n_frag
        n_trans = jnp.zeros((ns, ns)).at[0, 2].set(1.0).at[2, 1].set(1.0)

        def f(S):
            p = {**params, 'class_S_exch': S}
            return expected_ll('mixdom2', p, n_trans, subst_suffstats=ss)

        grad_S = jax.grad(f)(jnp.asarray(params['class_S_exch']))
        # Off-diag: U_c[a, b] / S_c[a, b].
        # On the diagonal: ∂/∂S[a,a] doesn't appear in either term
        # because Q_off masks the diagonal — gradient should be 0 there.
        S = params['class_S_exch']
        expected = np.where(
            np.eye(4)[None].astype(bool),
            0.0,
            ss['class_U'] / np.where(np.eye(4)[None].astype(bool), 1.0, S))
        np.testing.assert_allclose(np.asarray(grad_S), expected, rtol=1e-6, atol=1e-10)


# ================================================================
# chi_q_from_bdi (BDI-form chi Q for Adam) — Phase 5
# ================================================================

class TestChiQFromBDI:
    """Pin the BDI-form chi Q-function gradient against the analytic
    score (tkf.tex eq line 795-796):

        ∂ℓ_1/∂λ = (B+L)/λ - M/(μ-λ) - S - T
        ∂ℓ_1/∂μ = (D-L-M)/μ + M/(μ-λ) - S

    Top-level rates only (per-domain analog has the same form).
    """

    def _toy_exact_ss(self, n_dom=2, n_frag=2, seed=42):
        rng = np.random.RandomState(seed)
        return {
            'top_5x5': rng.gamma(2.0, 1.0, (5, 5)),
            'top_E_B': float(rng.gamma(2.0, 100.0)),
            'top_E_D': float(rng.gamma(2.0, 100.0)),
            'top_E_S': float(rng.gamma(2.0, 1000.0)),
            'top_T_obs': float(rng.gamma(2.0, 100.0)),
            'dom_M_5x5': rng.gamma(2.0, 1.0, (n_dom, 5, 5)),
            'dom_E_B': rng.gamma(2.0, 100.0, n_dom),
            'dom_E_D': rng.gamma(2.0, 100.0, n_dom),
            'dom_E_S': rng.gamma(2.0, 1000.0, n_dom),
            'dom_T_obs': rng.gamma(2.0, 100.0, n_dom),
            'dom_kappa': rng.gamma(2.0, 5.0, n_dom),         # I/D-type κ events
            'dom_1mkappa': rng.gamma(2.0, 1.0, n_dom),       # I/D-type 1-κ events
            'dom_w': rng.gamma(2.0, 100.0, n_dom),
            'frag_w': rng.gamma(2.0, 100.0, (n_dom, n_frag)),
            'ext': rng.gamma(2.0, 100.0, (n_dom, n_frag, n_frag)),
            'term': rng.gamma(2.0, 100.0, (n_dom, n_frag)),
        }

    def _toy_params(self, n_dom=2, n_frag=2, seed=7):
        rng = np.random.RandomState(seed)
        ext = rng.dirichlet(np.ones(n_frag + 1), size=(n_dom, n_frag))[..., :n_frag]
        return {
            'main_ins': 0.04, 'main_del': 0.05,
            'dom_ins': np.array([0.03, 0.05]),
            'dom_del': np.array([0.04, 0.07]),
            'dom_weights': rng.dirichlet(np.ones(n_dom)),
            'frag_weights': np.stack(
                [rng.dirichlet(np.ones(n_frag)) for _ in range(n_dom)]),
            'ext_rates': ext,
        }

    def test_finite_value(self):
        params = self._toy_params()
        ss = self._toy_exact_ss()
        q = chi_q_from_bdi(params, ss)
        assert jnp.isfinite(q)

    def test_grad_lambda_main_matches_analytic(self):
        params = self._toy_params()
        ss = self._toy_exact_ss()

        def q_fn(p):
            return chi_q_from_bdi(p, ss)
        grad = jax.grad(q_fn)(params)

        lam = float(params['main_ins'])
        mu = float(params['main_del'])
        # L = n_kappa = col M sum + col D sum (every κ-event); per
        # bdi.py:369-372 and compiled.py:553. NOT the row-S sum.
        from tkfmixdom.jax.core.params import M as M_idx, D as D_idx, E as E_idx
        L = float(ss['top_5x5'][:, M_idx].sum() + ss['top_5x5'][:, D_idx].sum())
        M = float(ss['top_5x5'][:, E_idx].sum())
        B = ss['top_E_B']
        S_ = ss['top_E_S']
        T = ss['top_T_obs']
        expected = (B + L) / lam - M / (mu - lam) - S_ - T
        np.testing.assert_allclose(
            float(grad['main_ins']), expected, rtol=1e-7,
            err_msg=f"d Q_chi/d λ_main: auto={float(grad['main_ins'])}, analytic={expected}")

    def test_grad_mu_main_matches_analytic(self):
        params = self._toy_params()
        ss = self._toy_exact_ss()

        def q_fn(p):
            return chi_q_from_bdi(p, ss)
        grad = jax.grad(q_fn)(params)

        lam = float(params['main_ins'])
        mu = float(params['main_del'])
        from tkfmixdom.jax.core.params import M as M_idx, D as D_idx, E as E_idx
        L = float(ss['top_5x5'][:, M_idx].sum() + ss['top_5x5'][:, D_idx].sum())
        M = float(ss['top_5x5'][:, E_idx].sum())
        D = ss['top_E_D']
        S_ = ss['top_E_S']
        expected = (D - L - M) / mu + M / (mu - lam) - S_
        np.testing.assert_allclose(
            float(grad['main_del']), expected, rtol=1e-7,
            err_msg=f"d Q_chi/d μ_main: auto={float(grad['main_del'])}, analytic={expected}")

    def test_grad_dom_weights_matches_analytic(self):
        """∂(Σ_d dom_w[d] log dom_weights[d])/∂dom_weights[d] = dom_w[d]/dom_weights[d]."""
        params = self._toy_params()
        ss = self._toy_exact_ss()

        def q_fn(p):
            return chi_q_from_bdi(p, ss)
        grad = jax.grad(q_fn)(params)
        expected = ss['dom_w'] / params['dom_weights']
        np.testing.assert_allclose(
            np.asarray(grad['dom_weights']), expected, rtol=1e-7)

    def test_t_not_in_grad(self):
        """The BDI form is t-parameter-free. params with no 't' key works."""
        params = self._toy_params()
        ss = self._toy_exact_ss()
        # Verify no KeyError: chi_q_from_bdi must not read params['t'].
        assert 't' not in params
        q = chi_q_from_bdi(params, ss)
        assert jnp.isfinite(q)

    def test_grad_zero_at_m_step_solution(self):
        """Strong regression: at the closed-form M-step solution
        `m_step_indel_quadratic(B, D, S, L, M, T)`, the chi-axis
        gradient ∇Q_chi w.r.t. (λ_main, μ_main) must be zero (modulo
        floating-point noise).

        This pins:
          (1) L is the correct n_kappa (col M + col D sum),
          (2) the BDI Q-function form matches the M-step's first-order
              condition.
        Catches the row-S-sum L bug at machine precision — the M-step
        derivation in tkf.tex sec bw-tkf91 sets ∇ℓ_1 = 0 to derive
        eq:kappa-quadratic, so any L mismatch breaks this test.
        """
        from tkfmixdom.jax.core.bdi import m_step_indel_quadratic
        from tkfmixdom.jax.core.params import M as M_idx, D as D_idx, E as E_idx

        ss = self._toy_exact_ss()
        # Compute the M-step (λ*, μ*) from the suff stats.
        B = float(ss['top_E_B'])
        D_val = float(ss['top_E_D'])
        S_val = float(ss['top_E_S'])
        T_val = float(ss['top_T_obs'])
        L = float(ss['top_5x5'][:, M_idx].sum() + ss['top_5x5'][:, D_idx].sum())
        M = float(ss['top_5x5'][:, E_idx].sum())
        lam_star, mu_star = m_step_indel_quadratic(B, D_val, S_val,
                                                     L=L, M=M, T=T_val)
        # Build params at the M-step solution; gradient must vanish for
        # (main_ins, main_del).
        params = self._toy_params()
        params['main_ins'] = lam_star
        params['main_del'] = mu_star

        def q_fn(p):
            return chi_q_from_bdi(p, ss)
        grad = jax.grad(q_fn)(params)
        # Tolerance loose: m_step_indel_quadratic uses the smaller root
        # of the κ quadratic; we expect ∂Q/∂λ ≈ 0 to ~1e-7 absolute.
        np.testing.assert_allclose(
            float(grad['main_ins']), 0.0, atol=1e-6,
            err_msg=f"∇Q_chi/∇λ_main ≠ 0 at M-step solution: {float(grad['main_ins'])}")
        np.testing.assert_allclose(
            float(grad['main_del']), 0.0, atol=1e-6,
            err_msg=f"∇Q_chi/∇μ_main ≠ 0 at M-step solution: {float(grad['main_del'])}")


# ================================================================
# observation_counts_2d boundary-cells regression test.
#
# Caught 2026-04-30: Phase 4.5's slicing used [1:Lx+1, 1:Ly+1] for
# all three of M / I / D, dropping the i=0 row (insert before any x)
# and j=0 column (delete before any y). The fix uses per-state-type
# slicing matching `_pi_emission_gradient` in vjp.py:58-118.
#
# This test PINS the boundary contributions directly with a
# synthetic posterior. If a future refactor reverts to whole-grid
# slicing or otherwise drops the i=0 / j=0 boundary, this test
# fails immediately at unit level (no skip_keys hiding it).
# ================================================================

class TestObservationCountsBoundaryCells:
    """Regression for the per-state-type slicing in
    `observation_counts_2d`. Each test constructs a posterior with
    mass concentrated AT a specific boundary cell and asserts the
    returned count picks it up.
    """

    def _make_state_types(self):
        """5-state TKF91-style state types: S, M, I, D, E."""
        return jnp.array([0, 1, 2, 3, 4])  # S=0, M=1, I=2, D=3, E=4

    def test_insert_at_i_zero_is_counted(self):
        """An I-state at (i=0, j=1) emits y[0]. The post-fix code
        must include this boundary cell in `insert_count`."""
        Lx, Ly, A = 3, 2, 4
        st = self._make_state_types()
        ns = int(st.shape[0])
        # Posterior: zero everywhere except a unit at (i=0, j=1, I-state).
        post = jnp.zeros((Lx + 1, Ly + 1, ns), dtype=jnp.float64)
        post = post.at[0, 1, 2].set(1.0)  # I-state index = 2
        x_seq = jnp.array([0, 1, 2], dtype=jnp.int32)
        y_seq = jnp.array([3, 0], dtype=jnp.int32)
        out = observation_counts_2d(post, st, x_seq, y_seq, A)
        # Insert count: y[0] = 3, so insert_count[3] should be 1.0.
        np.testing.assert_allclose(np.asarray(out['insert_count']),
                                     [0.0, 0.0, 0.0, 1.0],
                                     atol=1e-12,
                                     err_msg=("I-state at (i=0, j=1) "
                                              "missed; boundary slicing bug"))
        # No M or D contribution.
        np.testing.assert_allclose(np.asarray(out['match_anc_count']),
                                     [0.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.asarray(out['delete_count']),
                                     [0.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_delete_at_j_zero_is_counted(self):
        """A D-state at (i=1, j=0) emits x[0]. The post-fix code
        must include this boundary cell in `delete_count`."""
        Lx, Ly, A = 3, 2, 4
        st = self._make_state_types()
        ns = int(st.shape[0])
        post = jnp.zeros((Lx + 1, Ly + 1, ns), dtype=jnp.float64)
        post = post.at[1, 0, 3].set(1.0)  # D-state index = 3
        x_seq = jnp.array([2, 1, 0], dtype=jnp.int32)
        y_seq = jnp.array([3, 0], dtype=jnp.int32)
        out = observation_counts_2d(post, st, x_seq, y_seq, A)
        np.testing.assert_allclose(np.asarray(out['delete_count']),
                                     [0.0, 0.0, 1.0, 0.0],
                                     atol=1e-12,
                                     err_msg=("D-state at (i=1, j=0) "
                                              "missed; boundary slicing bug"))
        np.testing.assert_allclose(np.asarray(out['match_anc_count']),
                                     [0.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.asarray(out['insert_count']),
                                     [0.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_v_sum_full_pair(self):
        """Full E-step on a real pair: V_sum should equal
        E[#matches] + E[#inserts] + E[#deletes] which can be
        bounded between max(Lx, Ly) and (Lx + Ly). Not a tight pin
        but it catches the buggy pre-fix V_sum (which was always
        too small by the boundary contributions)."""
        from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
        Q, pi = rate_matrix_jc69(4)
        x = jnp.array([0, 1, 2, 0, 3, 1, 2], dtype=jnp.int32)
        y = jnp.array([0, 1, 3, 0, 2], dtype=jnp.int32)
        params = {'ins_rate': 0.05, 'del_rate': 0.07, 't': 1.0,
                  'Q': Q, 'pi': pi}
        _, _, ss = e_step('tkf91', params, x, y)
        pi_obs = ss['pi_obs_counts']
        V = (np.asarray(pi_obs['match_anc_count'])
             + np.asarray(pi_obs['insert_count'])
             + np.asarray(pi_obs['delete_count']))
        Lx, Ly = len(x), len(y)
        # E[#M + #D] = Lx (every anc char emits at M or D).
        # E[#M + #I] = Ly (every desc char emits at M or I).
        # V_sum = E[#M] + E[#I] + E[#D] = Lx + E[#I] = Ly + E[#D]
        # So V_sum >= max(Lx, Ly) and V_sum <= Lx + Ly.
        v_sum = float(V.sum())
        assert v_sum >= max(Lx, Ly) - 1e-9, (
            f"V_sum = {v_sum} < max(Lx, Ly) = {max(Lx, Ly)} — boundary "
            "cells likely dropped (pre-fix bug)")
        assert v_sum <= Lx + Ly + 1e-9, (
            f"V_sum = {v_sum} > Lx + Ly = {Lx + Ly} — over-counting")

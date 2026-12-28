"""Phase 4 of the Adam/SVI-BW unification refactor: cross-check that
the existing custom_vjp wrappers (`tkf91_log_prob`, `tkf92_log_prob`,
`mixdom_log_prob`, `mixdom2_log_prob`) produce gradients identical to
`expected_ll`'s suff-stat-based gradient at machine precision.

Existing wrappers' custom_vjp _bwd already implements the EM/score
identity via inlined per-suff-stat formulas:
  - chi axis: `jax.grad(_chi_weighted_loglik)(...)` (score id over n_chi).
  - sub_matrix / pi: `_emission_gradient` and `_pi_emission_gradient`
    (per-(a, b, position) match counts).
  - MixDom2 per-class: `_mixdom2_emission_counts` (mc_c, V_c_linear,
    classdist_counts).

`expected_ll` implements the SAME math but factored explicitly through
`_chi_weighted_loglik` + `_subst_q_from_suffstats`/`_subst_q_from_class_suffstats`
+ `_class_pis_linear_q_term` + `_classdist_q_term`.

This test pins their equivalence at rtol=1e-5, atol=1e-5. If they
diverge, that's a real bug in one of the two paths.

After this test passes, Phase 4 is satisfied: the existing wrappers
ARE the suff-stat-based VJPs the user requested. Phase 5 (Adam loop
reuse) can directly use `(e_step, expected_ll)` without going through
the wrappers, with confidence that the math is identical.

Skipped axes are the same as Phase 3: Q and π for single-Q models
(symmetrize and sqrt(π) similarity confounders in
`transition_matrix`), class_S_exch and class_pis for MixDom2
(same issue via `_build_class_subs`'s inner `transition_matrix`),
and `t` (latent-measure issue). All resolved by Phase 5.5.

Phase 4.5 added the `Σ_a V[a] · log π[a]` observation term to
expected_ll for single-Q models — it's the correct free-Q π grad in
isolation (V/π), but the wrapper's autograd-through-`transition_matrix`
includes additional substitution-side π chain via the sqrt(π[a]/π[b])
similarity transform; that chain doesn't appear in expected_ll's
free-Q form. Pinning π requires the (S, π) parameterization migration
(Phase 5.5).
"""
import pytest
import numpy as np
import jax
import jax.numpy as jnp

from tkfmixdom.jax.train.likelihood import (
    e_step, expected_ll, substitution_suffstats,
)
from tkfmixdom.jax.train.vjp import (
    tkf91_log_prob, tkf92_log_prob, mixdom_log_prob, mixdom2_log_prob,
)


def _make_generic_Q_pi(seed=7, A=4):
    rng = np.random.RandomState(seed)
    pi = rng.dirichlet(np.ones(A) * 2.0)
    S = rng.gamma(2.0, 1.0, (A, A))
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    Q_np = S * pi[None, :]
    np.fill_diagonal(Q_np, 0.0)
    Q_np -= np.diag(Q_np.sum(axis=1))
    return jnp.asarray(Q_np), jnp.asarray(pi)


def _assert_grads_equiv(g_a, g_b, name, skip_keys=()):
    """g_a and g_b are dicts (params pytree). Assert per-key equality."""
    for k in g_a:
        if k in skip_keys:
            continue
        assert k in g_b, f"key {k} missing"
        a = np.asarray(g_a[k])
        b = np.asarray(g_b[k])
        np.testing.assert_allclose(
            a, b, rtol=1e-5, atol=1e-5,
            err_msg=(f"[{name}] wrapper-grad ≠ expected_ll-grad at param "
                     f"`{k}`: max |Δ| = {np.max(np.abs(a - b)):.3e}"))


@pytest.fixture
def seqs():
    return (jnp.array([0, 1, 2, 0, 3, 1, 2, 0]),
            jnp.array([0, 1, 3, 0, 2, 1, 0]))


# ----------------------------------------------------------------------
# TKF91
# ----------------------------------------------------------------------

def test_tkf91_wrapper_grad_matches_expected_ll(seqs):
    Q, pi = _make_generic_Q_pi()
    x, y = seqs
    params = {'ins_rate': 0.05, 'del_rate': 0.07, 't': 1.0,
              'Q': Q, 'pi': pi}

    # Wrapper gradient (uses custom_vjp _bwd).
    def wrapper_loss(p):
        return tkf91_log_prob(p['ins_rate'], p['del_rate'], p['t'],
                              p['Q'], p['pi'], x, y)
    g_wrapper = jax.grad(wrapper_loss)(params)

    # expected_ll gradient (e_step + suff stats + jax.grad(expected_ll)).
    _, n_trans, ss = e_step('tkf91', params, x, y)
    agg_u, agg_w = substitution_suffstats(Q, pi, params['t'], ss['match_pairs'])
    def el_loss(p):
        return expected_ll('tkf91', p, n_trans,
                            subst_suffstats=(agg_u, agg_w),
                            pi_obs_counts=ss['pi_obs_counts'])
    g_el = jax.grad(el_loss)(params)

    # 'Q', 'pi' skipped: symmetrize / sqrt(π[a]/π[b]) similarity confounder
    # in `transition_matrix` couples both Q and π through the eigh
    # path; expected_ll's free-Q HR analytic doesn't see that coupling.
    # Phase 4.5's V·log π term contributes V/π — correct for the
    # observation-side, but the wrapper's autograd-through-similarity adds
    # a substitution-side π chain that doesn't appear in expected_ll under
    # the free-Q parameterization. Phase 5.5 (S, π) lifts both. 't' skipped:
    # latent measure issue.
    _assert_grads_equiv(g_wrapper, g_el, name="TKF91",
                         skip_keys=('Q', 'pi', 't'))


# ----------------------------------------------------------------------
# TKF92
# ----------------------------------------------------------------------

def test_tkf92_wrapper_grad_matches_expected_ll(seqs):
    Q, pi = _make_generic_Q_pi()
    x, y = seqs
    params = {'ins_rate': 0.05, 'del_rate': 0.07, 'ext': 0.3, 't': 1.0,
              'Q': Q, 'pi': pi}

    def wrapper_loss(p):
        return tkf92_log_prob(p['ins_rate'], p['del_rate'], p['t'],
                              p['ext'], p['Q'], p['pi'], x, y)
    g_wrapper = jax.grad(wrapper_loss)(params)

    _, n_trans, ss = e_step('tkf92', params, x, y)
    agg_u, agg_w = substitution_suffstats(Q, pi, params['t'], ss['match_pairs'])
    def el_loss(p):
        return expected_ll('tkf92', p, n_trans,
                            subst_suffstats=(agg_u, agg_w),
                            pi_obs_counts=ss['pi_obs_counts'])
    g_el = jax.grad(el_loss)(params)

    _assert_grads_equiv(g_wrapper, g_el, name="TKF92",
                         skip_keys=('Q', 'pi', 't'))


# ----------------------------------------------------------------------
# MixDom1
# ----------------------------------------------------------------------

def test_mixdom1_wrapper_grad_matches_expected_ll(seqs):
    Q, pi = _make_generic_Q_pi()
    x, y = seqs
    params = {
        'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
        'dom_ins': np.array([0.04, 0.06]),
        'dom_del': np.array([0.08, 0.10]),
        'dom_weights': np.array([0.6, 0.4]),
        'frag_weights': np.array([[1.0], [1.0]]),
        'ext_rates': np.array([[0.3], [0.4]]),
        'Q': Q, 'pi': pi,
    }

    def wrapper_loss(p):
        return mixdom_log_prob(
            p['main_ins'], p['main_del'], p['t'],
            jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
            jnp.asarray(p['dom_weights']),
            jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
            p['Q'], p['pi'], x, y)
    g_wrapper = jax.grad(wrapper_loss)(params)

    _, n_trans, ss = e_step('mixdom', params, x, y)
    agg_u, agg_w = substitution_suffstats(Q, pi, params['t'], ss['match_pairs'])
    def el_loss(p):
        return expected_ll('mixdom', p, n_trans,
                            subst_suffstats=(agg_u, agg_w),
                            pi_obs_counts=ss['pi_obs_counts'])
    g_el = jax.grad(el_loss)(params)

    _assert_grads_equiv(g_wrapper, g_el, name="MixDom1",
                         skip_keys=('Q', 'pi', 't'))


# ----------------------------------------------------------------------
# MixDom2
# ----------------------------------------------------------------------

def test_mixdom2_wrapper_grad_matches_expected_ll(seqs):
    rng = np.random.RandomState(11)
    n_dom, n_frag, n_classes, A = 2, 2, 3, 4
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + S.transpose(0, 2, 1)) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    cd = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)])
    x, y = seqs
    params = {
        'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
        'dom_ins': np.array([0.06, 0.07]),
        'dom_del': np.array([0.11, 0.13]),
        'dom_weights': np.array([0.6, 0.4]),
        'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]]),
        'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
        'class_S_exch': S, 'class_pis': pis, 'classdist': cd,
    }

    def wrapper_loss(p):
        return mixdom2_log_prob(
            p['main_ins'], p['main_del'], p['t'],
            jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
            jnp.asarray(p['dom_weights']),
            jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
            jnp.asarray(p['class_pis']),
            jnp.asarray(p['class_S_exch']),
            jnp.asarray(p['classdist']),
            x, y)
    g_wrapper = jax.grad(wrapper_loss)(params)

    _, n_trans, ss = e_step('mixdom2', params, x, y)
    def el_loss(p):
        return expected_ll('mixdom2', p, n_trans, subst_suffstats=ss)
    g_el = jax.grad(el_loss)(params)

    _assert_grads_equiv(g_wrapper, g_el, name="MixDom2",
                         skip_keys=('class_S_exch', 'class_pis', 't'))

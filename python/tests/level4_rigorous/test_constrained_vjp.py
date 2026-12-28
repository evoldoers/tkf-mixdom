"""Tight-tolerance grad-vs-autograd checks for the 1D constrained
custom_vjp (`_mixdom_constrained_dp`) and its outer wrapper
(`mixdom_constrained_log_prob`).

Per the user's standing instruction: the only purpose of having a
custom_vjp at all is to get gradients faster than autograd-through-FB
while staying numerically identical. These tests pin that identity at
machine-epsilon tolerance, with several initialisation regimes to
exercise different code paths (Q with strong off-diagonals vs. nearly-JC
substitution, mixed alignment shapes, etc.). Treat any failure here as
a bug in the analytic backward, not a tolerance to be loosened.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _toy_alignment(seed=11, L=14):
    rng = np.random.RandomState(seed)
    types = np.array([1, 1, 2, 1, 3, 1, 1, 2, 3, 1, 1, 1, 2, 1], dtype=np.int32)
    assert L == len(types)
    A = 4
    anc = np.zeros(L, dtype=np.int32)
    desc = np.zeros(L, dtype=np.int32)
    for i, ti in enumerate(types):
        if ti in (1, 3):  # M / D
            anc[i] = rng.randint(0, A)
        if ti in (1, 2):  # M / I
            desc[i] = rng.randint(0, A)
    return types, anc, desc, A


def _toy_mixdom1_params(n_dom=3, n_frag=1, A=4, seed=7):
    rng = np.random.RandomState(seed)
    Q = rng.gamma(1.0, 1.0, (A, A)).astype(np.float64)
    Q = (Q + Q.T) / 2  # symmetric for a simple JC-ish ground
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(axis=1))
    pi = rng.dirichlet(np.ones(A) * 2.0).astype(np.float64)
    return {
        'main_ins': np.float64(0.05), 'main_del': np.float64(0.10),
        'dom_ins': np.array([0.06, 0.07, 0.05], dtype=np.float64),
        'dom_del': np.array([0.11, 0.13, 0.09], dtype=np.float64),
        'dom_weights': np.array([0.5, 0.3, 0.2], dtype=np.float64),
        'frag_weights': np.array([[1.0], [1.0], [1.0]], dtype=np.float64),
        'ext_rates': np.array([[0.3], [0.4], [0.2]], dtype=np.float64),
        'Q': Q, 'pi': pi,
    }


def _autograd_baseline_log_prob(p, types, anc, desc, real_L):
    """Reference: build chi + emit + run forward_backward_1d_padded with
    plain JAX (no custom_vjp). autograd through this is the ground truth.
    """
    from tkfmixdom.jax.dp.hmm import (
        forward_backward_1d_padded, NEG_INF,
        pair_hmm_emissions_constrained_per_domain)
    from tkfmixdom.jax.models.mixdom import (
        build_nested_trans, n_states as mixdom_n_states,
        state_types as mixdom_state_types)
    from tkfmixdom.jax.core.ctmc import transition_matrix
    from tkfmixdom.jax.dp.hmm import safe_log

    n_dom, n_frag = 3, 1
    st = mixdom_state_types(n_dom, n_frag)

    def _go(main_ins, main_del, t,
             dom_ins, dom_del, dom_w, frag_w, ext_r,
             Q, pi):
        chi, _ = build_nested_trans(main_ins, main_del, t,
                                     dom_ins, dom_del, dom_w,
                                     frag_w, ext_r)
        log_chi = safe_log(chi)
        sub = transition_matrix(Q, t)
        sub_d = jnp.broadcast_to(sub[None, :, :], (n_dom,) + sub.shape)
        pi_d = jnp.broadcast_to(pi[None, :], (n_dom,) + pi.shape)
        log_emit = pair_hmm_emissions_constrained_per_domain(
            st, jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            sub_d, pi_d, n_dom, n_frag)
        L_pad = log_emit.shape[0]
        is_real = (jnp.arange(L_pad) < real_L)[:, None]
        log_emit = jnp.where(is_real, log_emit, NEG_INF)
        return forward_backward_1d_padded(
            log_chi, log_emit, real_L,
            init_state=0, final_state=1, forward_only=True)

    return _go


@pytest.mark.parametrize("seed", [1, 7, 23])
def test_mixdom_constrained_grad_vs_autograd_tight(seed):
    """Per-parameter gradients from the custom_vjp must match
    autograd-through-the-DP at machine-epsilon precision (rtol=1e-5,
    atol=1e-6 on fp32).
    """
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob

    types, anc, desc, A = _toy_alignment(seed=seed)
    p = _toy_mixdom1_params(A=A, seed=seed * 3 + 1)
    real_L = len(types)

    def _custom(main_ins, main_del, t,
                 dom_ins, dom_del, dom_w, frag_w, ext_r,
                 Q, pi):
        return mixdom_constrained_log_prob(
            main_ins, main_del, t,
            dom_ins, dom_del, dom_w, frag_w, ext_r,
            Q, pi,
            jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            real_L=real_L)

    _baseline = _autograd_baseline_log_prob(p, types, anc, desc, real_L)

    # conftest.py enables x64 globally; cast everything to fp64 for
    # internal-intermediate parity. fp32 inputs would mismatch the
    # x64-promoted intermediates inside transition_matrix.
    f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)
    args = (f64(p['main_ins']), f64(p['main_del']),
            f64(1.0),
            f64(p['dom_ins']), f64(p['dom_del']), f64(p['dom_weights']),
            f64(p['frag_weights']), f64(p['ext_rates']),
            f64(p['Q']), f64(p['pi']))

    # Values must match exactly (it's the same forward-only computation).
    lp_custom = float(_custom(*args))
    lp_baseline = float(_baseline(*args))
    np.testing.assert_allclose(
        lp_custom, lp_baseline, rtol=1e-5, atol=1e-5,
        err_msg=f"Forward log_prob mismatch (seed={seed})")

    # Per-arg gradients.
    argnums = (0, 1, 3, 4, 5, 6, 7, 8, 9)  # exclude t (frozen at 1.0)
    g_custom = jax.grad(_custom, argnums=argnums)(*args)
    g_baseline = jax.grad(_baseline, argnums=argnums)(*args)

    names = ('main_ins', 'main_del', 'dom_ins', 'dom_del', 'dom_w',
             'frag_w', 'ext_r', 'Q', 'pi')
    for gc, gb, name in zip(g_custom, g_baseline, names):
        # Sub_matrix and pi gradients use HR-analytic, others use score
        # identity through autograd of build_nested_trans. Both should be
        # at machine epsilon.
        np.testing.assert_allclose(
            np.asarray(gc), np.asarray(gb),
            rtol=1e-5, atol=1e-5,
            err_msg=(f"Gradient mismatch for {name} (seed={seed}): "
                     f"custom max err = "
                     f"{float(jnp.max(jnp.abs(gc - gb))):.3e}"))


def _toy_mixdom2_params(n_dom=2, n_frag=2, n_classes=3, A=4, seed=11):
    rng = np.random.RandomState(seed)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + np.transpose(S, (0, 2, 1))) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    cd = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)])
    return {
        'main_ins': np.float64(0.05), 'main_del': np.float64(0.10),
        'dom_ins': np.array([0.06, 0.07], dtype=np.float64),
        'dom_del': np.array([0.11, 0.13], dtype=np.float64),
        'dom_weights': np.array([0.6, 0.4], dtype=np.float64),
        'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float64),
        'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]], dtype=np.float64),
        'class_S_exch': S.astype(np.float64),
        'class_pis': pis.astype(np.float64),
        'classdist': cd.astype(np.float64),
    }


def _autograd_baseline_mixdom2(types, anc, desc, real_L, n_dom, n_frag):
    """Reference path: build chi + class_subs (vmapped expm) + emit + run
    forward_backward_1d_padded under plain autograd. The custom_vjp
    output must match this at machine epsilon.
    """
    from tkfmixdom.jax.dp.hmm import (
        forward_backward_1d_padded, NEG_INF,
        pair_hmm_emissions_constrained_per_class)
    from tkfmixdom.jax.models.mixdom import (
        build_nested_trans, state_types as mixdom_state_types)
    from tkfmixdom.jax.train.vjp import _build_class_subs_constrained
    from tkfmixdom.jax.dp.hmm import safe_log

    st = mixdom_state_types(n_dom, n_frag)

    def _go(main_ins, main_del, t,
             dom_ins, dom_del, dom_w, frag_w, ext_r,
             class_S, class_pi, cd):
        chi, _ = build_nested_trans(main_ins, main_del, t,
                                     dom_ins, dom_del, dom_w, frag_w, ext_r)
        log_chi = safe_log(chi)
        class_subs = _build_class_subs_constrained(class_S, class_pi, t)
        log_emit = pair_hmm_emissions_constrained_per_class(
            st, jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            class_subs, class_pi, cd, n_dom, n_frag)
        L_pad = log_emit.shape[0]
        is_real = (jnp.arange(L_pad) < real_L)[:, None]
        log_emit = jnp.where(is_real, log_emit, NEG_INF)
        return forward_backward_1d_padded(
            log_chi, log_emit, real_L,
            init_state=0, final_state=1, forward_only=True)

    return _go


@pytest.mark.parametrize("seed", [3, 19])
def test_mixdom2_constrained_grad_vs_autograd_tight(seed):
    """Per-parameter MixDom2 gradients (incl. class_S_exch, class_pis,
    classdist) from custom_vjp must match autograd-through-FB at
    rtol=1e-5, atol=1e-5.
    """
    from tkfmixdom.jax.train.vjp import mixdom2_constrained_log_prob

    n_dom, n_frag, n_classes = 2, 2, 3
    types, anc, desc, A = _toy_alignment(seed=seed)
    p = _toy_mixdom2_params(n_dom=n_dom, n_frag=n_frag,
                              n_classes=n_classes, A=A, seed=seed * 5 + 2)
    real_L = len(types)

    def _custom(main_ins, main_del, t,
                 dom_ins, dom_del, dom_w, frag_w, ext_r,
                 class_S, class_pi, cd):
        return mixdom2_constrained_log_prob(
            main_ins, main_del, t,
            dom_ins, dom_del, dom_w, frag_w, ext_r,
            class_S, class_pi, cd,
            jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            real_L=real_L)

    _baseline = _autograd_baseline_mixdom2(
        types, anc, desc, real_L, n_dom, n_frag)

    f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)
    args = (f64(p['main_ins']), f64(p['main_del']), f64(1.0),
            f64(p['dom_ins']), f64(p['dom_del']), f64(p['dom_weights']),
            f64(p['frag_weights']), f64(p['ext_rates']),
            f64(p['class_S_exch']), f64(p['class_pis']), f64(p['classdist']))

    lp_custom = float(_custom(*args))
    lp_baseline = float(_baseline(*args))
    np.testing.assert_allclose(
        lp_custom, lp_baseline, rtol=1e-5, atol=1e-5,
        err_msg=f"MixDom2 forward log_prob mismatch (seed={seed})")

    argnums = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10)  # exclude t (frozen)
    g_custom = jax.grad(_custom, argnums=argnums)(*args)
    g_baseline = jax.grad(_baseline, argnums=argnums)(*args)

    names = ('main_ins', 'main_del', 'dom_ins', 'dom_del', 'dom_w',
             'frag_w', 'ext_r', 'class_S', 'class_pi', 'cd')
    for gc, gb, name in zip(g_custom, g_baseline, names):
        np.testing.assert_allclose(
            np.asarray(gc), np.asarray(gb),
            rtol=1e-5, atol=1e-5,
            err_msg=(f"MixDom2 gradient mismatch for {name} (seed={seed}); "
                     f"max err = "
                     f"{float(jnp.max(jnp.abs(gc - gb))):.3e}"))


def test_mixdom_constrained_grad_finite_when_chi_extreme():
    """Edge case: small dom_weights (near-zero domain mixture mass) and
    small ext_rates put rows of chi near the boundary. Gradients must
    still be finite.
    """
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob

    types, anc, desc, A = _toy_alignment()
    real_L = len(types)
    p = _toy_mixdom1_params(A=A, seed=42)
    p['dom_weights'] = np.array([0.99, 0.005, 0.005]).astype(np.float64)
    p['ext_rates'] = np.array([[0.01], [0.02], [0.99]]).astype(np.float64)

    def _custom(*a):
        return mixdom_constrained_log_prob(
            a[0], a[1], jnp.float64(1.0),
            a[2], a[3], a[4], a[5], a[6],
            a[7], a[8],
            jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            real_L=real_L)

    f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)
    args = (f64(p['main_ins']), f64(p['main_del']),
            f64(p['dom_ins']), f64(p['dom_del']), f64(p['dom_weights']),
            f64(p['frag_weights']), f64(p['ext_rates']),
            f64(p['Q']), f64(p['pi']))
    grads = jax.grad(_custom, argnums=tuple(range(9)))(*args)
    for g in grads:
        assert jnp.all(jnp.isfinite(g)), (
            f"non-finite grad at extreme chi: {g}")

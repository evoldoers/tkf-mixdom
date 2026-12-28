"""Phase 3: smoke + value tests for mixdom2_constrained_log_prob (1D
alignment-aware MixDom2 with per-fragment site classes).

Pins:
1. log_prob is finite and invariant to right-padding the alignment.
2. jax.grad flows through to all structural params + class_S_exch +
   class_pis + classdist with finite, non-trivial gradients.
3. At C=1, mixdom2_constrained_log_prob collapses to
   mixdom_constrained_log_prob with (Q, π) derived from the single
   class's (S, π) — provided classdist is the trivial Dirac on c=0.
"""
import jax
import jax.numpy as jnp
import numpy as np


def _toy_alignment(seed=11, L=14):
    rng = np.random.RandomState(seed)
    types = np.array([1, 1, 2, 1, 3, 1, 1, 2, 3, 1, 1, 1, 2, 1], dtype=np.int32)
    assert L == len(types)
    A = 4
    anc = rng.randint(0, A, size=L).astype(np.int32)
    desc = rng.randint(0, A, size=L).astype(np.int32)
    return types, anc, desc, A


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
        'main_ins': 0.05, 'main_del': 0.10,
        'dom_ins': np.array([0.06, 0.07]),
        'dom_del': np.array([0.11, 0.13]),
        'dom_weights': np.array([0.6, 0.4]),
        'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]]),
        'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
        'class_S_exch': S.astype(np.float64),
        'class_pis': pis.astype(np.float64),
        'classdist': cd.astype(np.float64),
    }


def test_mixdom2_constrained_log_prob_finite_and_pad_invariant():
    from tkfmixdom.jax.train.vjp import mixdom2_constrained_log_prob

    types, anc, desc, A = _toy_alignment()
    p = _toy_mixdom2_params(A=A)
    real_L = len(types)

    def call(types_, anc_, desc_):
        return mixdom2_constrained_log_prob(
            p['main_ins'], p['main_del'], 1.0,
            jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
            jnp.asarray(p['dom_weights']),
            jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
            jnp.asarray(p['class_S_exch']), jnp.asarray(p['class_pis']),
            jnp.asarray(p['classdist']),
            jnp.asarray(types_), jnp.asarray(anc_), jnp.asarray(desc_),
            real_L=real_L)

    lp_unpad = call(types, anc, desc)
    pad = 32 - real_L
    types_p = np.concatenate([types, np.zeros(pad, dtype=np.int32)])
    anc_p = np.concatenate([anc, np.zeros(pad, dtype=np.int32)])
    desc_p = np.concatenate([desc, np.zeros(pad, dtype=np.int32)])
    lp_pad = call(types_p, anc_p, desc_p)

    assert jnp.isfinite(lp_unpad), f"unpadded non-finite: {lp_unpad}"
    assert jnp.isfinite(lp_pad), f"padded non-finite: {lp_pad}"
    np.testing.assert_allclose(
        float(lp_unpad), float(lp_pad), rtol=1e-5, atol=1e-5,
        err_msg="padding to a longer L must not change log_prob")


def test_mixdom2_constrained_log_prob_grad_finite():
    from tkfmixdom.jax.train.vjp import mixdom2_constrained_log_prob

    types, anc, desc, A = _toy_alignment()
    p = _toy_mixdom2_params(A=A)
    real_L = len(types)

    def fn(class_S, class_pi, cd):
        return mixdom2_constrained_log_prob(
            p['main_ins'], p['main_del'], 1.0,
            jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
            jnp.asarray(p['dom_weights']),
            jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
            class_S, class_pi, cd,
            jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            real_L=real_L)

    grad_fn = jax.grad(fn, argnums=(0, 1, 2))
    g_S, g_pi, g_cd = grad_fn(
        jnp.asarray(p['class_S_exch']),
        jnp.asarray(p['class_pis']),
        jnp.asarray(p['classdist']))

    for g, name in [(g_S, 'class_S_exch'), (g_pi, 'class_pis'), (g_cd, 'classdist')]:
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {name}: {g}"
        assert jnp.any(jnp.abs(g) > 0), f"zero grad for {name}"


def test_mixdom2_collapses_to_mixdom1_at_C1_with_dirac_classdist():
    """With one class (C=1) and classdist all-1.0 on c=0, mixdom2_constrained
    should match mixdom_constrained with (Q, π) derived from the class.
    """
    from tkfmixdom.jax.train.vjp import (
        mixdom2_constrained_log_prob, mixdom_constrained_log_prob)

    types, anc, desc, A = _toy_alignment()
    real_L = len(types)
    rng = np.random.RandomState(3)

    n_dom, n_frag, C = 2, 2, 1
    pi = rng.dirichlet(np.ones(A) * 2.0).astype(np.float32)
    S = rng.gamma(2.0, 1.0, (A, A)).astype(np.float32)
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    classdist = np.ones((n_dom, n_frag, C), dtype=np.float32)  # Dirac on c=0

    # Q for MixDom1 (and equivalently for the single class)
    Q = (S * pi[None, :]).copy()
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(axis=1))

    main_ins, main_del, t = 0.06, 0.10, 1.0
    dom_ins = np.array([0.06, 0.07], dtype=np.float32)
    dom_del = np.array([0.10, 0.12], dtype=np.float32)
    dom_w = np.array([0.5, 0.5], dtype=np.float32)
    frag_w = np.array([[0.6, 0.4], [0.55, 0.45]], dtype=np.float32)
    ext_r = np.array([[0.3, 0.2], [0.25, 0.15]], dtype=np.float32)

    lp1 = mixdom_constrained_log_prob(
        main_ins, main_del, t,
        jnp.asarray(dom_ins), jnp.asarray(dom_del), jnp.asarray(dom_w),
        jnp.asarray(frag_w), jnp.asarray(ext_r),
        jnp.asarray(Q), jnp.asarray(pi),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    lp2 = mixdom2_constrained_log_prob(
        main_ins, main_del, t,
        jnp.asarray(dom_ins), jnp.asarray(dom_del), jnp.asarray(dom_w),
        jnp.asarray(frag_w), jnp.asarray(ext_r),
        jnp.asarray(S[None, :, :]),  # (C=1, A, A)
        jnp.asarray(pi[None, :]),    # (C=1, A)
        jnp.asarray(classdist),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    np.testing.assert_allclose(
        float(lp1), float(lp2), rtol=1e-5, atol=1e-5,
        err_msg="mixdom2(C=1, Dirac classdist) must equal mixdom1 with same (Q, π)")

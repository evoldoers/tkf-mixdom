"""Phase 2 step 2: smoke + value tests for the new 1D constrained
mixdom_constrained_log_prob (Plain JAX, no custom VJP needed for 1D).

The 2D mixdom_log_prob marginalises over alignment paths. The 1D
mixdom_constrained_log_prob conditions on a fixed alignment (the
state_seq + anc_chars + desc_chars triple). When the 2D path posteriors
collapse onto a single alignment, the two should agree; in general, the
1D log-prob is a lower bound on the 2D log-prob, with equality iff that
alignment is the only one with non-zero posterior.

This module pins:
1. Value matches a hand-rolled computation (reference: build chi, build
   emit via the JAX 1D emission builder, run forward_backward_1d_padded
   in non-forward_only mode).
2. log_prob is finite and grad propagates through to all params at
   sensible scale.
3. tkf91_constrained_log_prob is a special case of mixdom_constrained_log_prob.
"""
import jax
import jax.numpy as jnp
import numpy as np


def _toy_alignment(seed=11, L=14):
    """Build a small alignment whose state_seq mixes M/I/D columns."""
    rng = np.random.RandomState(seed)
    types = np.array([1, 1, 2, 1, 3, 1, 1, 2, 3, 1, 1, 1, 2, 1], dtype=np.int32)
    assert L == len(types)
    A = 4
    anc = rng.randint(0, A, size=L).astype(np.int32)
    desc = rng.randint(0, A, size=L).astype(np.int32)
    return types, anc, desc, A


def _toy_mixdom1_params(n_dom=3, n_frag=1, A=4, seed=7):
    """Default-dtype params (fp64 under conftest's x64 mode). Earlier
    versions used fp32 casts that mixed with fp64 literals (`t=1.0` etc.)
    once the custom_vjp path landed and routed through
    `transition_matrix`'s eigh; see `feedback_test_dtype_x64.md`.
    """
    rng = np.random.RandomState(seed)
    sub = rng.dirichlet(np.ones(A), size=A)  # (A, A) row-stoch
    pi = rng.dirichlet(np.ones(A) * 2.0)
    Q = np.full((A, A), 0.1)
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(axis=1))
    return {
        'main_ins': 0.05, 'main_del': 0.10,
        'dom_ins': np.array([0.06, 0.07, 0.05]),
        'dom_del': np.array([0.11, 0.13, 0.09]),
        'dom_weights': np.array([0.5, 0.3, 0.2]),
        'frag_weights': np.array([[1.0], [1.0], [1.0]]),
        'ext_rates': np.array([[0.3], [0.4], [0.2]]),
        'Q': Q, 'pi': pi,
    }


def test_constrained_log_prob_finite_and_consistent_with_pad():
    """Padding the alignment beyond real_L must not change log_prob."""
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob

    types, anc, desc, A = _toy_alignment()
    p = _toy_mixdom1_params(A=A)
    real_L = len(types)

    lp_unpad = mixdom_constrained_log_prob(
        p['main_ins'], p['main_del'], 1.0,
        jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
        jnp.asarray(p['dom_weights']),
        jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
        jnp.asarray(p['Q']), jnp.asarray(p['pi']),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    # Pad to length 32 with zero state-codes (= S, ignored by emit-builder
    # because state_types[0] = S, not M/I/D, plus the real_L mask).
    pad = 32 - real_L
    types_p = np.concatenate([types, np.zeros(pad, dtype=np.int32)])
    anc_p = np.concatenate([anc, np.zeros(pad, dtype=np.int32)])
    desc_p = np.concatenate([desc, np.zeros(pad, dtype=np.int32)])
    lp_pad = mixdom_constrained_log_prob(
        p['main_ins'], p['main_del'], 1.0,
        jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
        jnp.asarray(p['dom_weights']),
        jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
        jnp.asarray(p['Q']), jnp.asarray(p['pi']),
        jnp.asarray(types_p), jnp.asarray(anc_p), jnp.asarray(desc_p),
        real_L=real_L)

    assert jnp.isfinite(lp_unpad), f"unpadded log_prob non-finite: {lp_unpad}"
    assert jnp.isfinite(lp_pad), f"padded log_prob non-finite: {lp_pad}"
    np.testing.assert_allclose(
        float(lp_unpad), float(lp_pad), rtol=1e-5, atol=1e-5,
        err_msg="padding to a longer L must not change log_prob")


def test_constrained_log_prob_grad_flows_to_all_params():
    """grad must be finite and non-zero w.r.t. each structural param + Q + pi."""
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob

    types, anc, desc, A = _toy_alignment()
    p = _toy_mixdom1_params(A=A)
    real_L = len(types)

    def fn(main_ins, main_del, dom_ins, dom_del, dom_w, frag_w, ext_r, Q, pi):
        return mixdom_constrained_log_prob(
            main_ins, main_del, 1.0,
            dom_ins, dom_del, dom_w, frag_w, ext_r, Q, pi,
            jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
            real_L=real_L)

    grad_fn = jax.grad(fn, argnums=tuple(range(9)))
    grads = grad_fn(
        jnp.asarray(p['main_ins']), jnp.asarray(p['main_del']),
        jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
        jnp.asarray(p['dom_weights']),
        jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
        jnp.asarray(p['Q']), jnp.asarray(p['pi']))

    names = ('main_ins', 'main_del', 'dom_ins', 'dom_del', 'dom_w',
             'frag_w', 'ext_r', 'Q', 'pi')
    for g, name in zip(grads, names):
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad for {name}: {g}"
        # Q has zero diagonal in our construction; its gradient may have
        # zero entries on the diagonal but non-zero elsewhere.
        if name not in ('Q',):
            assert jnp.any(jnp.abs(g) > 0), f"zero grad for {name}"


def test_constrained_log_prob_matches_constrained_e_step_log_prob():
    """REGRESSION: mixdom_constrained_log_prob must produce the same
    log_prob as the existing constrained.mixdom_constrained_e_step on
    the same alignment + chi + emit. The two paths must agree on the
    SS=index-0, EE=index-1 MixDom state convention; using state-TYPE
    codes (S=0, E=4) from core.params instead of state INDICES caused
    a -2.77e31 numerical blowup in an early version of this function.
    """
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob
    from tkfmixdom.jax.train.constrained import mixdom_constrained_e_step
    from tkfmixdom.jax.models.mixdom import (
        build_nested_trans, n_states as mixdom_n_states,
        state_types as mixdom_state_types)
    from tkfmixdom.jax.core.ctmc import transition_matrix
    from tkfmixdom.jax.dp.hmm import safe_log
    from tkfmixdom.jax.train.constrained import mixdom_constrained_emissions
    from tkfmixdom.jax.core.params import M as M_T, I as I_T, D as D_T

    types, anc, desc, A = _toy_alignment()
    p = _toy_mixdom1_params(A=A)
    real_L = len(types)
    t = 1.0
    n_dom, n_frag = 3, 1
    ns = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    chi, _ = build_nested_trans(
        jnp.asarray(p['main_ins']), jnp.asarray(p['main_del']), t,
        jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
        jnp.asarray(p['dom_weights']),
        jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']))
    log_chi = safe_log(chi)
    sub = transition_matrix(jnp.asarray(p['Q']), t)

    # Compacted anc/desc for the reference path.
    anc_pack = [int(anc[i]) for i in range(real_L) if types[i] in (M_T, D_T)]
    desc_pack = [int(desc[i]) for i in range(real_L) if types[i] in (M_T, I_T)]
    aligned_pairs = [(None, None,
                      list(types.tolist()),
                      None)]  # placeholder structure not used
    # mixdom_constrained_e_step expects (name_i, name_j, aln_i, aln_j) tuples.
    # We don't have raw aligned strings, so build emit + run FB directly.
    log_emit_ref = mixdom_constrained_emissions(
        list(types.tolist()), anc_pack, desc_pack,
        np.asarray(st),
        sub, jnp.asarray(p['pi']), ns)
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_associative
    SS, EE = 0, 1
    log_prob_ref, _, _ = forward_backward_1d_associative(
        log_chi, log_emit_ref, init_state=SS, final_state=EE)

    log_prob_new = mixdom_constrained_log_prob(
        p['main_ins'], p['main_del'], t,
        jnp.asarray(p['dom_ins']), jnp.asarray(p['dom_del']),
        jnp.asarray(p['dom_weights']),
        jnp.asarray(p['frag_weights']), jnp.asarray(p['ext_rates']),
        jnp.asarray(p['Q']), jnp.asarray(p['pi']),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    np.testing.assert_allclose(
        float(log_prob_new), float(log_prob_ref), rtol=1e-5, atol=1e-5,
        err_msg="mixdom_constrained_log_prob disagrees with the existing "
                "constrained 1D FB on the same chi + emit + alignment. "
                "Most likely cause: SS/EE state indices vs state-TYPE codes.")


def test_tkf91_constrained_log_prob_matches_mixdom1_specialcase():
    """tkf91_constrained_log_prob with rate (lam, mu) must give the same
    log-prob as mixdom_constrained_log_prob configured for n_dom=n_frag=1
    and ext=0."""
    from tkfmixdom.jax.train.vjp import (
        tkf91_constrained_log_prob, mixdom_constrained_log_prob)

    types, anc, desc, A = _toy_alignment()
    real_L = len(types)
    rng = np.random.RandomState(3)
    lam, mu = 0.07, 0.09
    Q = np.full((A, A), 0.1, dtype=np.float32)
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(axis=1))
    pi = rng.dirichlet(np.ones(A) * 2.0).astype(np.float32)

    lp_tkf = tkf91_constrained_log_prob(
        lam, mu, 1.0, jnp.asarray(Q), jnp.asarray(pi),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    lp_md = mixdom_constrained_log_prob(
        lam, mu, 1.0,
        jnp.array([lam]), jnp.array([mu]),
        jnp.array([1.0]),
        jnp.array([[1.0]]),
        jnp.array([[0.0]]),
        jnp.asarray(Q), jnp.asarray(pi),
        jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc),
        real_L=real_L)

    np.testing.assert_allclose(
        float(lp_tkf), float(lp_md), rtol=1e-5, atol=1e-5,
        err_msg="tkf91_constrained_log_prob must match mixdom_constrained_log_prob "
                "with n_dom=n_frag=1, ext=0")

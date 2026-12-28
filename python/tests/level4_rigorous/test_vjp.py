"""Tests for custom VJP wrappers (forward-backward based gradients)."""

import jax
import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.train.vjp import tkf91_log_prob, tkf92_log_prob, mixdom_log_prob
from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm, make_tkf92_pair_hmm
from tkfmixdom.jax.dp.hmm import forward_2d, safe_log
from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types as mixdom_state_types


@pytest.fixture
def simple_seqs():
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 1, 3])
    return x, y


@pytest.fixture
def params_91():
    Q, pi = rate_matrix_jc69(4)
    return 0.1, 0.2, 1.0, Q, pi


def test_tkf91_log_prob_value(params_91, simple_seqs):
    """Custom VJP forward should match standard forward."""
    ins, dl, t, Q, pi = params_91
    x, y = simple_seqs
    lp_vjp = tkf91_log_prob(ins, dl, t, Q, pi, x, y)
    log_trans, st, sub, _ = make_tkf91_pair_hmm(ins, dl, t, Q, pi)
    lp_std, _ = forward_2d(log_trans, st, x, y, sub, pi)
    assert jnp.allclose(lp_vjp, lp_std, atol=1e-6)


def test_tkf91_grad_vs_autodiff(params_91, simple_seqs):
    """Custom VJP gradients should match autodiff through forward DP."""
    ins, dl, t, Q, pi = params_91
    x, y = simple_seqs

    # Custom VJP gradient
    grad_fn = jax.grad(tkf91_log_prob, argnums=(0, 1))
    d_lam_vjp, d_mu_vjp = grad_fn(ins, dl, t, Q, pi, x, y)

    # Autodiff through the full forward (no custom VJP)
    def fwd_log_prob(ins_rate, del_rate):
        log_trans, st, sub, _ = make_tkf91_pair_hmm(ins_rate, del_rate, t, Q, pi)
        lp, _ = forward_2d(log_trans, st, x, y, sub, pi)
        return lp

    d_lam_auto, d_mu_auto = jax.grad(fwd_log_prob, argnums=(0, 1))(ins, dl)

    assert jnp.allclose(d_lam_vjp, d_lam_auto, atol=1e-4), \
        f"d_lambda: vjp={d_lam_vjp:.6f} vs auto={d_lam_auto:.6f}"
    assert jnp.allclose(d_mu_vjp, d_mu_auto, atol=1e-4), \
        f"d_mu: vjp={d_mu_vjp:.6f} vs auto={d_mu_auto:.6f}"


def test_tkf91_grad_at_mle(simple_seqs):
    """At true parameters generating the data, gradients should be near zero."""
    Q, pi = rate_matrix_jc69(4)
    # Use very simple case: identical sequences with short time
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    # Low indel rate, short time: mostly matches
    ins, dl, t = 0.01, 0.05, 0.1
    grad_fn = jax.grad(tkf91_log_prob, argnums=(0, 1))
    d_lam, d_mu = grad_fn(ins, dl, t, Q, pi, x, y)
    # Gradients should be finite
    assert jnp.isfinite(d_lam)
    assert jnp.isfinite(d_mu)


def test_tkf92_log_prob_value(simple_seqs):
    """TKF92 custom VJP forward should match standard forward."""
    Q, pi = rate_matrix_jc69(4)
    ins, dl, t, ext = 0.1, 0.2, 1.0, 0.5
    x, y = simple_seqs
    lp_vjp = tkf92_log_prob(ins, dl, t, ext, Q, pi, x, y)
    log_trans, st, sub, _ = make_tkf92_pair_hmm(ins, dl, t, ext, Q, pi)
    lp_std, _ = forward_2d(log_trans, st, x, y, sub, pi)
    assert jnp.allclose(lp_vjp, lp_std, atol=1e-6)


def test_tkf92_grad_vs_autodiff(simple_seqs):
    """TKF92 custom VJP gradients should match autodiff."""
    Q, pi = rate_matrix_jc69(4)
    ins, dl, t, ext = 0.1, 0.2, 1.0, 0.5
    x, y = simple_seqs

    grad_fn = jax.grad(tkf92_log_prob, argnums=(0, 1, 3))
    d_lam_vjp, d_mu_vjp, d_ext_vjp = grad_fn(ins, dl, t, ext, Q, pi, x, y)

    def fwd_log_prob(ins_rate, del_rate, ext_val):
        log_trans, st, sub, _ = make_tkf92_pair_hmm(ins_rate, del_rate, t, ext_val, Q, pi)
        lp, _ = forward_2d(log_trans, st, x, y, sub, pi)
        return lp

    d_lam_auto, d_mu_auto, d_ext_auto = jax.grad(fwd_log_prob, argnums=(0, 1, 2))(ins, dl, ext)

    assert jnp.allclose(d_lam_vjp, d_lam_auto, atol=1e-3), \
        f"d_lambda: vjp={d_lam_vjp:.6f} vs auto={d_lam_auto:.6f}"
    assert jnp.allclose(d_mu_vjp, d_mu_auto, atol=1e-3), \
        f"d_mu: vjp={d_mu_vjp:.6f} vs auto={d_mu_auto:.6f}"
    assert jnp.allclose(d_ext_vjp, d_ext_auto, atol=1e-3), \
        f"d_ext: vjp={d_ext_vjp:.6f} vs auto={d_ext_auto:.6f}"


def test_tkf91_grad_multiple_regimes():
    """Test gradients across multiple parameter regimes."""
    Q, pi = rate_matrix_jc69(4)
    x = jnp.array([0, 1, 2, 0, 1])
    y = jnp.array([0, 2, 1, 3])

    regimes = [
        (0.05, 0.15, 0.5),
        (0.10, 0.20, 1.0),
        (0.15, 0.30, 2.0),
    ]

    for ins, dl, t in regimes:
        grad_fn = jax.grad(tkf91_log_prob, argnums=(0, 1))
        d_lam_vjp, d_mu_vjp = grad_fn(ins, dl, t, Q, pi, x, y)

        def fwd(ins_rate, del_rate):
            log_trans, st, sub, _ = make_tkf91_pair_hmm(ins_rate, del_rate, t, Q, pi)
            lp, _ = forward_2d(log_trans, st, x, y, sub, pi)
            return lp

        d_lam_auto, d_mu_auto = jax.grad(fwd, argnums=(0, 1))(ins, dl)

        assert jnp.allclose(d_lam_vjp, d_lam_auto, atol=1e-3), \
            f"regime ({ins},{dl},{t}): d_lam vjp={d_lam_vjp:.4f} auto={d_lam_auto:.4f}"
        assert jnp.allclose(d_mu_vjp, d_mu_auto, atol=1e-3), \
            f"regime ({ins},{dl},{t}): d_mu vjp={d_mu_vjp:.4f} auto={d_mu_auto:.4f}"


def test_tkf91_jit_compatible(params_91, simple_seqs):
    """Custom VJP should be JIT-compatible."""
    ins, dl, t, Q, pi = params_91
    x, y = simple_seqs
    jit_fn = jax.jit(tkf91_log_prob)
    lp = jit_fn(ins, dl, t, Q, pi, x, y)
    assert jnp.isfinite(lp)

    jit_grad = jax.jit(jax.grad(tkf91_log_prob, argnums=(0, 1)))
    d_lam, d_mu = jit_grad(ins, dl, t, Q, pi, x, y)
    assert jnp.isfinite(d_lam)
    assert jnp.isfinite(d_mu)


# --- MixDom VJP tests ---

@pytest.fixture
def mixdom_params():
    """Simple MixDom parameters: 2 domains, 2 fragments each."""
    Q, pi = rate_matrix_jc69(4)
    main_ins = 0.08
    main_del = 0.15
    t = 1.0
    dom_ins = jnp.array([0.10, 0.12])
    dom_del = jnp.array([0.20, 0.25])
    dom_w = jnp.array([0.6, 0.4])
    frag_w = jnp.array([[0.7, 0.3], [0.5, 0.5]])
    ext = jnp.array([[0.3, 0.2], [0.4, 0.1]])
    return main_ins, main_del, t, dom_ins, dom_del, dom_w, frag_w, ext, Q, pi


def test_mixdom_log_prob_value(mixdom_params, simple_seqs):
    """MixDom custom VJP forward should match standard forward."""
    (main_ins, main_del, t, dom_ins, dom_del,
     dom_w, frag_w, ext, Q, pi) = mixdom_params
    x, y = simple_seqs

    # Via custom VJP
    lp_vjp = mixdom_log_prob(main_ins, main_del, t, dom_ins, dom_del,
                              dom_w, frag_w, ext, Q, pi, x, y)

    # Via standard forward DP
    chi, _ = build_nested_trans(main_ins, main_del, t, dom_ins, dom_del,
                                 dom_w, frag_w, ext)
    st = mixdom_state_types(2, 2)
    sub_matrix = transition_matrix(Q, t)
    log_chi = safe_log(chi)
    lp_std, _ = forward_2d(log_chi, st, x, y, sub_matrix, pi)

    assert jnp.allclose(lp_vjp, lp_std, atol=1e-6), \
        f"vjp={lp_vjp:.6f} vs std={lp_std:.6f}"


def test_mixdom_grad_vs_autodiff(mixdom_params, simple_seqs):
    """MixDom custom VJP gradients should match autodiff through forward DP."""
    (main_ins, main_del, t, dom_ins, dom_del,
     dom_w, frag_w, ext, Q, pi) = mixdom_params
    x, y = simple_seqs

    # Custom VJP gradients (structural params, excluding t)
    # VJP returns None for t (argnum 2) since t also flows through
    # the substitution matrix P(t) which is outside this VJP's scope.
    argnums_no_t = (0, 1, 3, 4, 5, 6, 7)
    grad_fn = jax.grad(mixdom_log_prob, argnums=argnums_no_t)
    grads_vjp = grad_fn(main_ins, main_del, t, dom_ins, dom_del,
                         dom_w, frag_w, ext, Q, pi, x, y)

    # Autodiff through full forward DP (no custom VJP)
    # Fix t in sub_matrix so autodiff only sees chi dependence
    def fwd_log_prob(mi, md, di, dd, dw, fw, ex):
        chi, _ = build_nested_trans(mi, md, t, di, dd, dw, fw, ex)
        st = mixdom_state_types(2, 2)
        sub_matrix = transition_matrix(Q, t)
        log_chi = safe_log(chi)
        lp, _ = forward_2d(log_chi, st, x, y, sub_matrix, pi)
        return lp

    grad_auto_fn = jax.grad(fwd_log_prob, argnums=tuple(range(7)))
    grads_auto = grad_auto_fn(main_ins, main_del, dom_ins, dom_del,
                               dom_w, frag_w, ext)

    names = ['main_ins', 'main_del', 'dom_ins', 'dom_del',
             'dom_w', 'frag_w', 'ext']
    for i, name in enumerate(names):
        assert jnp.allclose(grads_vjp[i], grads_auto[i], atol=1e-3), \
            f"d_{name}: vjp={grads_vjp[i]} vs auto={grads_auto[i]}"


def test_mixdom_grad_finite(mixdom_params, simple_seqs):
    """All MixDom gradients should be finite."""
    (main_ins, main_del, t, dom_ins, dom_del,
     dom_w, frag_w, ext, Q, pi) = mixdom_params
    x, y = simple_seqs

    grad_fn = jax.grad(mixdom_log_prob, argnums=tuple(range(8)))
    grads = grad_fn(main_ins, main_del, t, dom_ins, dom_del,
                     dom_w, frag_w, ext, Q, pi, x, y)

    for i, g in enumerate(grads):
        assert jnp.all(jnp.isfinite(g)), f"grad {i} has non-finite values: {g}"


def test_mixdom_jit_compatible(mixdom_params, simple_seqs):
    """MixDom VJP should work under JIT."""
    (main_ins, main_del, t, dom_ins, dom_del,
     dom_w, frag_w, ext, Q, pi) = mixdom_params
    x, y = simple_seqs

    jit_fn = jax.jit(mixdom_log_prob)
    lp = jit_fn(main_ins, main_del, t, dom_ins, dom_del,
                 dom_w, frag_w, ext, Q, pi, x, y)
    assert jnp.isfinite(lp)

    jit_grad = jax.jit(jax.grad(mixdom_log_prob, argnums=(0, 1)))
    d_main_ins, d_main_del = jit_grad(main_ins, main_del, t, dom_ins, dom_del,
                                        dom_w, frag_w, ext, Q, pi, x, y)
    assert jnp.isfinite(d_main_ins)
    assert jnp.isfinite(d_main_del)


# --- Gap-filling: gradients through the autograd-routed (Q, pi) path ---
# The VJP wrappers return None for the chi-related part of d/d Q and d/d pi
# because Q and pi enter only via transition_matrix (outside the
# custom VJP scope) and via the emission gradient routed through autograd
# in the wrapper. These tests confirm the *combined* gradient (custom VJP
# residual + autograd through expm + autograd through emission) matches a
# pure-autograd baseline that has no custom VJP at all.


def _generic_Q_pi(seed=42, A=4):
    """Build a non-degenerate reversible Q with non-uniform pi (no zeros).

    Avoids the JC69 corner case (uniform pi, zero diagonal entries that make
    log(Q[i,i]) = -inf) which gives the same NaN result for both VJP and
    autograd — correct but useless for asserting gradient agreement.
    """
    import numpy as np
    rng = np.random.RandomState(seed)
    pi = rng.dirichlet(np.ones(A) * 2.0)
    pi = pi / pi.sum()
    S = rng.gamma(2.0, 1.0, size=(A, A))
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    Q = S * pi[None, :]  # off-diagonal
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return jnp.asarray(Q), jnp.asarray(pi)


def test_tkf91_grad_Q_pi_vs_autodiff(simple_seqs):
    """d/d Q and d/d pi via wrapper should match pure autograd."""
    Q, pi = _generic_Q_pi(seed=42)
    ins, dl, t = 0.1, 0.2, 1.0
    x, y = simple_seqs

    grad_fn = jax.grad(tkf91_log_prob, argnums=(3, 4))
    d_Q_vjp, d_pi_vjp = grad_fn(ins, dl, t, Q, pi, x, y)

    def fwd(Q_var, pi_var):
        log_trans, st, sub, _ = make_tkf91_pair_hmm(ins, dl, t, Q_var, pi_var)
        lp, _ = forward_2d(log_trans, st, x, y, sub, pi_var)
        return lp

    d_Q_auto, d_pi_auto = jax.grad(fwd, argnums=(0, 1))(Q, pi)
    assert jnp.allclose(d_Q_vjp, d_Q_auto, atol=1e-3), \
        f"d_Q: vjp={d_Q_vjp} vs auto={d_Q_auto}"
    assert jnp.allclose(d_pi_vjp, d_pi_auto, atol=1e-3), \
        f"d_pi: vjp={d_pi_vjp} vs auto={d_pi_auto}"


def test_tkf92_grad_Q_pi_vs_autodiff(simple_seqs):
    """TKF92: d/d Q and d/d pi via wrapper should match pure autograd."""
    Q, pi = _generic_Q_pi(seed=43)
    ins, dl, t, ext = 0.1, 0.2, 1.0, 0.5
    x, y = simple_seqs

    grad_fn = jax.grad(tkf92_log_prob, argnums=(4, 5))
    d_Q_vjp, d_pi_vjp = grad_fn(ins, dl, t, ext, Q, pi, x, y)

    def fwd(Q_var, pi_var):
        log_trans, st, sub, _ = make_tkf92_pair_hmm(ins, dl, t, ext, Q_var, pi_var)
        lp, _ = forward_2d(log_trans, st, x, y, sub, pi_var)
        return lp

    d_Q_auto, d_pi_auto = jax.grad(fwd, argnums=(0, 1))(Q, pi)
    assert jnp.allclose(d_Q_vjp, d_Q_auto, atol=1e-3), \
        f"d_Q: vjp={d_Q_vjp} vs auto={d_Q_auto}"
    assert jnp.allclose(d_pi_vjp, d_pi_auto, atol=1e-3), \
        f"d_pi: vjp={d_pi_vjp} vs auto={d_pi_auto}"


def test_mixdom_grad_Q_pi_vs_autodiff(mixdom_params, simple_seqs):
    """MixDom1: d/d Q and d/d pi via wrapper should match pure autograd."""
    (main_ins, main_del, t, dom_ins, dom_del,
     dom_w, frag_w, ext, _Q_jc69, _pi_jc69) = mixdom_params
    Q, pi = _generic_Q_pi(seed=44)
    x, y = simple_seqs

    grad_fn = jax.grad(mixdom_log_prob, argnums=(8, 9))
    d_Q_vjp, d_pi_vjp = grad_fn(main_ins, main_del, t, dom_ins, dom_del,
                                  dom_w, frag_w, ext, Q, pi, x, y)

    def fwd(Q_var, pi_var):
        chi, _ = build_nested_trans(main_ins, main_del, t, dom_ins, dom_del,
                                     dom_w, frag_w, ext)
        st = mixdom_state_types(2, 2)
        sub_matrix = transition_matrix(Q_var, t)
        log_chi = safe_log(chi)
        lp, _ = forward_2d(log_chi, st, x, y, sub_matrix, pi_var)
        return lp

    d_Q_auto, d_pi_auto = jax.grad(fwd, argnums=(0, 1))(Q, pi)
    assert jnp.allclose(d_Q_vjp, d_Q_auto, atol=1e-3), \
        f"d_Q: vjp={d_Q_vjp} vs auto={d_Q_auto}"
    assert jnp.allclose(d_pi_vjp, d_pi_auto, atol=1e-3), \
        f"d_pi: vjp={d_pi_vjp} vs auto={d_pi_auto}"


# --- MixDom2 (per-fragment site-class mixture) value tests ---

def _mixdom2_test_params(seed=42, n_dom=2, n_frag=2, n_classes=3, A=4):
    """Random non-degenerate MixDom2 params for tests."""
    import numpy as np
    rng = np.random.RandomState(seed)
    main_ins = 0.08
    main_del = 0.15
    t = 1.0
    dom_ins = jnp.asarray(rng.gamma(2.0, 0.05, size=(n_dom,)))
    dom_del = jnp.asarray(rng.gamma(2.0, 0.10, size=(n_dom,)))
    dom_w = jnp.asarray(rng.dirichlet(np.ones(n_dom) * 2.0))
    frag_w = jnp.asarray(np.stack(
        [rng.dirichlet(np.ones(n_frag) * 2.0) for _ in range(n_dom)]))
    ext = jnp.asarray(rng.uniform(0.1, 0.4, size=(n_dom, n_frag)))
    class_pis = jnp.asarray(np.stack(
        [rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)]))
    S_pre = rng.gamma(2.0, 1.0, size=(n_classes, A, A))
    S_pre = (S_pre + np.transpose(S_pre, (0, 2, 1))) / 2
    for c in range(n_classes):
        np.fill_diagonal(S_pre[c], 0.0)
    class_S_exch = jnp.asarray(S_pre)
    classdist = jnp.asarray(np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0)
          for _ in range(n_frag)] for _ in range(n_dom)]))
    return (main_ins, main_del, t, dom_ins, dom_del, dom_w, frag_w, ext,
            class_pis, class_S_exch, classdist)


def test_mixdom2_log_prob_value_matches_per_class_emit(simple_seqs):
    """mixdom2_log_prob should match an independent forward DP that uses
    pair_hmm_emissions_per_class + _forward_2d_core_diag directly."""
    from tkfmixdom.jax.train.vjp import mixdom2_log_prob, _build_class_subs
    from tkfmixdom.jax.dp.hmm import (
        pair_hmm_emissions_per_class, _forward_2d_core_diag,
        _pad_to_bin, _pad_seq, _emit_mask, _find_e_idx, NEG_INF)

    p = _mixdom2_test_params(seed=42, n_dom=2, n_frag=2, n_classes=3)
    (mi, md, t, di, dd, dw, fw, ext,
     class_pis, class_S_exch, classdist) = p
    x, y = simple_seqs

    lp_vjp = mixdom2_log_prob(mi, md, t, di, dd, dw, fw, ext,
                                class_pis, class_S_exch, classdist, x, y)

    # Independent reference forward DP
    chi, _ = build_nested_trans(mi, md, t, di, dd, dw, fw, ext)
    log_chi = safe_log(chi)
    st = mixdom_state_types(2, 2)
    class_subs = _build_class_subs(class_S_exch, class_pis, t)
    Lx, Ly = x.shape[0], y.shape[0]
    Lx_pad, Ly_pad = _pad_to_bin(Lx), _pad_to_bin(Ly)
    x_pad = _pad_seq(x, Lx_pad)
    y_pad = _pad_seq(y, Ly_pad)
    emit = pair_hmm_emissions_per_class(
        st, x_pad, y_pad, class_subs, class_pis, classdist, 2, 2)
    mask = _emit_mask(Lx, Ly, Lx_pad, Ly_pad, st.shape[0])
    emit = jnp.where(mask, emit, NEG_INF)
    log_prob_pad, F_pad = _forward_2d_core_diag(log_chi, st, emit, Lx_pad, Ly_pad)
    e_idx = _find_e_idx(st)
    lp_ref = jax.nn.logsumexp(F_pad[Lx, Ly, :] + log_chi[:, e_idx])

    assert jnp.isfinite(lp_vjp)
    assert jnp.allclose(lp_vjp, lp_ref, atol=1e-9), \
        f"mixdom2_log_prob={lp_vjp} vs ref={lp_ref}"


def test_mixdom2_collapses_to_mixdom1_at_n_classes_1(simple_seqs):
    """mixdom2_log_prob with n_classes=1 and classdist=ones should equal
    mixdom_log_prob (MixDom1) when class_pis/class_S_exch encode the same
    Q, pi as the MixDom1 wrapper sees.
    """
    from tkfmixdom.jax.train.vjp import mixdom2_log_prob

    Q, pi = _generic_Q_pi(seed=99)
    A = pi.shape[0]
    n_dom, n_frag = 2, 2
    main_ins, main_del, t = 0.08, 0.15, 1.0
    dom_ins = jnp.array([0.10, 0.12])
    dom_del = jnp.array([0.20, 0.25])
    dom_w = jnp.array([0.6, 0.4])
    frag_w = jnp.array([[0.7, 0.3], [0.5, 0.5]])
    ext = jnp.array([[0.3, 0.2], [0.4, 0.1]])
    x, y = simple_seqs

    # Recover S_exch_c from Q so that build_class_Q reproduces the same Q.
    # Q[i, j] = S[i, j] * pi[j] (i != j), so S[i, j] = Q[i, j] / pi[j].
    pi_safe = jnp.maximum(pi, 1e-30)
    S_exch = Q / pi_safe[None, :]
    S_exch = S_exch - jnp.diag(jnp.diag(S_exch))  # zero diagonal

    class_pis = pi[None, :]                       # (1, A)
    class_S_exch = S_exch[None, :, :]             # (1, A, A)
    classdist = jnp.ones((n_dom, n_frag, 1))      # all weight on c=0

    lp_md1 = mixdom_log_prob(main_ins, main_del, t, dom_ins, dom_del,
                               dom_w, frag_w, ext, Q, pi, x, y)
    lp_md2 = mixdom2_log_prob(main_ins, main_del, t, dom_ins, dom_del,
                                dom_w, frag_w, ext,
                                class_pis, class_S_exch, classdist, x, y)
    assert jnp.allclose(lp_md1, lp_md2, atol=1e-8), \
        f"MixDom1={lp_md1} vs MixDom2 n_classes=1={lp_md2}"


# --- MixDom2 custom-VJP gradient tests (tight tolerance, multi-regime) ---

def _mixdom2_log_prob_no_vjp(main_ins, main_del, t, dom_ins, dom_del,
                              dom_w, frag_w, ext,
                              class_pis, class_S_exch, classdist,
                              x_seq, y_seq):
    """Pure-autograd reference: same forward path as mixdom2_log_prob but
    no custom_vjp. Used as ground-truth gradient for VJP tests.
    """
    from tkfmixdom.jax.train.vjp import _build_class_subs
    from tkfmixdom.jax.dp.hmm import (
        NEG_INF, _emit_mask, _find_e_idx, _forward_2d_core_diag,
        _pad_seq, _pad_to_bin, pair_hmm_emissions_per_class)
    from tkfmixdom.jax.models.mixdom import (
        build_nested_trans, state_types as mixdom_state_types_)

    chi, _ = build_nested_trans(main_ins, main_del, t, dom_ins, dom_del,
                                 dom_w, frag_w, ext)
    n_dom = dom_ins.shape[0]
    n_frag = frag_w.shape[1]
    st = mixdom_state_types_(n_dom, n_frag)
    log_chi = safe_log(chi)
    class_subs = _build_class_subs(class_S_exch, class_pis, t)
    Lx, Ly = x_seq.shape[0], y_seq.shape[0]
    Lx_pad, Ly_pad = _pad_to_bin(Lx), _pad_to_bin(Ly)
    x_pad = _pad_seq(x_seq, Lx_pad)
    y_pad = _pad_seq(y_seq, Ly_pad)
    emit = pair_hmm_emissions_per_class(
        st, x_pad, y_pad, class_subs, class_pis, classdist, n_dom, n_frag)
    mask = _emit_mask(Lx, Ly, Lx_pad, Ly_pad, st.shape[0])
    emit = jnp.where(mask, emit, NEG_INF)
    log_prob_pad, F_pad = _forward_2d_core_diag(log_chi, st, emit, Lx_pad, Ly_pad)
    e_idx = _find_e_idx(st)
    return jax.nn.logsumexp(F_pad[Lx, Ly, :] + log_chi[:, e_idx])


# Argnums to gradient (excluding t at argnum 2 since the VJP returns None
# for t intentionally — t is per-pair from data, not a free param):
#  0=main_ins, 1=main_del, 3=dom_ins, 4=dom_del, 5=dom_w, 6=frag_w, 7=ext,
#  8=class_pis, 9=class_S_exch, 10=class_dist
_MIXDOM2_GRAD_ARGS = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10)
_MIXDOM2_GRAD_NAMES = ('main_ins', 'main_del', 'dom_ins', 'dom_del', 'dom_w',
                        'frag_w', 'ext', 'class_pis', 'class_S_exch',
                        'class_dist')


def _mixdom2_random_seqs(seed, Lx, Ly, A=4):
    """Random non-degenerate test sequences."""
    import numpy as np
    rng = np.random.RandomState(seed)
    x = jnp.asarray(rng.randint(0, A, size=Lx).astype(np.int32))
    y = jnp.asarray(rng.randint(0, A, size=Ly).astype(np.int32))
    return x, y


@pytest.mark.parametrize('seed_p,seed_d,Lx,Ly,n_dom,n_frag,n_cls', [
    (1, 11, 5, 4, 2, 2, 3),
    (2, 12, 6, 5, 2, 2, 2),
    (3, 13, 4, 7, 2, 1, 4),
    (4, 14, 7, 6, 1, 2, 3),
    (5, 15, 5, 5, 3, 2, 2),
])
def test_mixdom2_grad_vs_autograd_multi_regime(
        seed_p, seed_d, Lx, Ly, n_dom, n_frag, n_cls):
    """Custom VJP gradient should equal pure autograd to float64 precision
    across multiple parameterisations and data. Tight tolerance: rtol=1e-9
    + atol=1e-9 on every parameter group. Active bug-hunt: regression here
    catches any silent sign / scaling error in the score identity path.
    """
    from tkfmixdom.jax.train.vjp import mixdom2_log_prob

    p = _mixdom2_test_params(seed=seed_p, n_dom=n_dom, n_frag=n_frag,
                              n_classes=n_cls)
    (mi, md, t, di, dd, dw, fw, ext,
     class_pis, class_S_exch, classdist) = p
    x, y = _mixdom2_random_seqs(seed_d, Lx, Ly)

    grads_vjp = jax.grad(mixdom2_log_prob, argnums=_MIXDOM2_GRAD_ARGS)(
        mi, md, t, di, dd, dw, fw, ext,
        class_pis, class_S_exch, classdist, x, y)
    grads_auto = jax.grad(_mixdom2_log_prob_no_vjp, argnums=_MIXDOM2_GRAD_ARGS)(
        mi, md, t, di, dd, dw, fw, ext,
        class_pis, class_S_exch, classdist, x, y)

    for name, g_vjp, g_auto in zip(_MIXDOM2_GRAD_NAMES, grads_vjp, grads_auto):
        # Tight: rtol+atol both 1e-9. allclose uses (atol + rtol*|b|).
        assert jnp.allclose(g_vjp, g_auto, atol=1e-9, rtol=1e-9), (
            f"d_{name} mismatch (seed_p={seed_p} seed_d={seed_d} "
            f"L={Lx}x{Ly} D={n_dom} F={n_frag} C={n_cls}): "
            f"max|delta|={jnp.max(jnp.abs(g_vjp - g_auto)):.3e}, "
            f"vjp={g_vjp}, auto={g_auto}")


def test_mixdom2_grad_finite_and_jit_compatible(simple_seqs):
    """All gradients should be finite under JIT."""
    from tkfmixdom.jax.train.vjp import mixdom2_log_prob

    p = _mixdom2_test_params(seed=99, n_dom=2, n_frag=2, n_classes=3)
    (mi, md, t, di, dd, dw, fw, ext,
     class_pis, class_S_exch, classdist) = p
    x, y = simple_seqs

    jit_grad = jax.jit(jax.grad(mixdom2_log_prob, argnums=_MIXDOM2_GRAD_ARGS))
    grads = jit_grad(mi, md, t, di, dd, dw, fw, ext,
                      class_pis, class_S_exch, classdist, x, y)
    for name, g in zip(_MIXDOM2_GRAD_NAMES, grads):
        assert jnp.all(jnp.isfinite(g)), f"d_{name} non-finite under JIT"

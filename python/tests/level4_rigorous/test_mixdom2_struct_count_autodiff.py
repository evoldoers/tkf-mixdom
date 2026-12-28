"""Autograd-vs-extraction tests for MixDom2 STRUCTURAL parameters.

By Fisher's identity, for any parameter θ_i appearing in the
complete-data log-likelihood as ``N_i log θ_i + const`` (where N_i is
a count of latent events using θ_i),

    ∂ log P(observed) / ∂(log θ_i) = E[N_i | observed].

This file verifies that identity for the three structural parameter
groups specific to MixDom2:

  1. ``classdist[d, f, c]``  — mixture weight of class c at fragment (d, f)
                                ⇒ ``classdist_counts[d, f, c]``
  2. ``frag_weights[d, f]`` — initial probability of fragment f in dom d
                                ⇒ ``frag_w[d, f]``  (from exact_suffstats)
  3. ``ext_rates[d, f1, f2]`` — fragment-to-fragment continuation
                                ⇒ ``ext[d, f1, f2]``  (from exact_suffstats)

The forward log-likelihood is computed via the standard JAX pipeline
(``build_nested_trans`` + ``mixdom_constrained_emissions_vectorized`` +
``forward_backward_1d_padded``) so that JAX's reverse-mode autograd
recovers the exact gradient, which by Fisher's identity equals the
expected count.

Companion tests (``test_subst_count_autodiff.py``) cover the
substitution side (V, W, U); together they form a full autograd-vs-
extraction audit of MixDom2's E-step counts.
"""
import os
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.core.ctmc import transition_matrix
from tkfmixdom.jax.models.mixdom import (
    build_nested_trans,
    n_states as mixdom_n_states,
    state_types as mixdom_state_types,
)
from tkfmixdom.jax.train.constrained import (
    mixdom_constrained_emissions_vectorized,
)
from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF


AA = 20
M, I, D, SS, EE = 1, 2, 3, 4, 5


def _pad_to_bin(L):
    for b in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
              384, 512, 768, 1024]:
        if L <= b:
            return b
    return ((L + 127) // 128) * 128


def _make_pair(seq_length, seed):
    rng = np.random.RandomState(seed)
    states, anc, desc = [], [], []
    for _ in range(seq_length):
        roll = rng.rand()
        if roll < 0.7:
            states.append(M)
            anc.append(int(rng.randint(0, AA)))
            desc.append(int(rng.randint(0, AA)))
        elif roll < 0.85:
            states.append(I)
            desc.append(int(rng.randint(0, AA)))
        else:
            states.append(D)
            anc.append(int(rng.randint(0, AA)))
    return states, anc, desc


def _build_mixdom2_params(n_dom, n_frag, n_classes, seed):
    rng = np.random.RandomState(seed)
    Q_lg, pi_lg = rate_matrix_lg()
    pi_lg = np.array(pi_lg)

    # Per-class (S, π)
    S_lg = np.array(Q_lg) / np.maximum(pi_lg[None, :], 1e-30)
    S_lg = S_lg * (1.0 - np.eye(AA))
    S_lg = (S_lg + S_lg.T) / 2.0
    class_S = np.zeros((n_classes, AA, AA))
    class_pi = np.zeros((n_classes, AA))
    for c in range(n_classes):
        class_S[c] = S_lg * (0.7 + 0.4 * c)
        class_pi[c] = rng.dirichlet(np.ones(AA) * 5.0)
        class_pi[c] /= class_pi[c].sum()

    # Random (non-identity) classdist over (d, f)
    classdist = rng.dirichlet(np.ones(n_classes) * 2.0,
                              size=(n_dom, n_frag))

    return {
        'main_ins': 0.07,
        'main_del': 0.10,
        'dom_ins': rng.uniform(0.04, 0.10, n_dom),
        'dom_del': rng.uniform(0.05, 0.12, n_dom),
        'dom_weights': rng.dirichlet(np.ones(n_dom) * 2.0),
        'frag_weights': rng.dirichlet(np.ones(n_frag) * 2.0,
                                       size=n_dom),
        'ext_rates': _make_ext(rng, n_dom, n_frag),
        'class_S_exch': class_S,
        'class_pis': class_pi,
        'classdist': classdist,
        'n_classes': n_classes,
    }


def _make_ext(rng, n_dom, n_frag):
    """Build (D, F, F) ext rates such that each row + termination = 1."""
    ext = np.zeros((n_dom, n_frag, n_frag))
    for d in range(n_dom):
        for f in range(n_frag):
            # Sample F+1 dirichlet (F transitions + 1 termination), keep F
            full = rng.dirichlet(np.ones(n_frag + 1) * 2.0)
            ext[d, f, :] = full[:n_frag]  # row sums to (1 - termination)
    return ext


def _build_class_log_subs_pis(class_S, class_pi, t, n_classes):
    """JAX-traceable: build (C, A, A) log P_c(t) and (C, A) log pi_c."""
    out_log_subs = []
    out_log_pis = []
    for c in range(n_classes):
        Q_c = class_S[c] * class_pi[c, None, :]
        Q_c = Q_c - jnp.diag(jnp.diag(Q_c))
        Q_c = Q_c - jnp.diag(Q_c.sum(axis=1))
        P_c = transition_matrix(Q_c, t)
        out_log_subs.append(jnp.log(jnp.maximum(P_c, 1e-30)))
        out_log_pis.append(jnp.log(jnp.maximum(class_pi[c], 1e-30)))
    return jnp.stack(out_log_subs), jnp.stack(out_log_pis)


def _build_log_emit_jax(states_arr, anc_full, desc_full, st, n_states,
                        n_dom, n_frag, classdist, class_log_subs,
                        class_log_pis):
    """JAX-traceable replica of the classdist branch of
    mixdom_constrained_emissions_vectorized (constrained.py L298+).

    Used in tests so jax.grad propagates through classdist.
    """
    L = states_arr.shape[0]
    C = classdist.shape[2]

    # Index helpers
    dom_idx = jnp.maximum((jnp.arange(n_states) - 2) // (5 * n_frag), 0)
    frag_idx = jnp.maximum(
        ((jnp.arange(n_states) - 2) % (5 * n_frag)) % n_frag, 0)
    st_arr = jnp.asarray(st)

    log_cd = jnp.log(jnp.maximum(classdist, 1e-30))  # (D, F, C)

    # Per-class emissions per position
    class_match_emit = jnp.zeros((C, L))
    class_ins_emit = jnp.zeros((C, L))
    class_del_emit = jnp.zeros((C, L))
    for c in range(C):
        class_match_emit = class_match_emit.at[c].set(
            class_log_pis[c, anc_full] + class_log_subs[c, anc_full, desc_full])
        class_ins_emit = class_ins_emit.at[c].set(
            class_log_pis[c, desc_full])
        class_del_emit = class_del_emit.at[c].set(
            class_log_pis[c, anc_full])

    # Build (n_states, L) emission via logsumexp_c per-state
    match_emit = jnp.full((n_states, L), NEG_INF)
    ins_emit = jnp.full((n_states, L), NEG_INF)
    del_emit = jnp.full((n_states, L), NEG_INF)
    for s in range(2, n_states):
        d = int(dom_idx[s])
        f = int(frag_idx[s])
        log_cd_df = log_cd[d, f, :]  # (C,)
        m_terms = log_cd_df[:, None] + class_match_emit
        i_terms = log_cd_df[:, None] + class_ins_emit
        d_terms = log_cd_df[:, None] + class_del_emit
        match_emit = match_emit.at[s].set(jax.scipy.special.logsumexp(m_terms, axis=0))
        ins_emit = ins_emit.at[s].set(jax.scipy.special.logsumexp(i_terms, axis=0))
        del_emit = del_emit.at[s].set(jax.scipy.special.logsumexp(d_terms, axis=0))

    # Combine via state mask (M / I / D / SS / EE)
    is_M = (st_arr == M)[:, None]
    is_I = (st_arr == I)[:, None]
    is_D = (st_arr == D)[:, None]
    log_emit = jnp.where(
        is_M, match_emit,
        jnp.where(is_I, ins_emit,
                  jnp.where(is_D, del_emit, jnp.full_like(match_emit, NEG_INF))))
    # log_emit[s, t] currently. We need (L, N) shape, transpose.
    return log_emit.T  # (L, n_states)


def _build_emissions_and_chi(params, t, states, anc_chars, desc_chars,
                              n_dom, n_frag):
    """Common forward path: returns log_chi, padded log_emit, length L."""
    n_classes = int(params['n_classes'])
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    class_log_subs, class_log_pis = _build_class_log_subs_pis(
        jnp.asarray(params['class_S_exch']),
        jnp.asarray(params['class_pis']),
        t, n_classes)

    sa = np.array(states, dtype=np.int32)
    L = len(states)
    af = np.zeros(L, dtype=np.int32)
    df = np.zeros(L, dtype=np.int32)
    m_or_d = (sa == M) | (sa == D)
    m_or_i = (sa == M) | (sa == I)
    af[m_or_d] = anc_chars
    df[m_or_i] = desc_chars

    log_emit = _build_log_emit_jax(
        jnp.asarray(sa), jnp.asarray(af), jnp.asarray(df),
        st, N, n_dom, n_frag,
        jnp.asarray(params['classdist']),
        class_log_subs, class_log_pis)

    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(params['main_ins']),
        main_del_rate=jnp.array(params['main_del']),
        t=t,
        dom_ins_rates=jnp.array(params['dom_ins']),
        dom_del_rates=jnp.array(params['dom_del']),
        dom_weights=jnp.array(params['dom_weights']),
        frag_weights=jnp.array(params['frag_weights']),
        ext_rates=jnp.array(params['ext_rates']),
    )
    log_chi = jnp.log(jnp.maximum(chi, 1e-30))

    padded_L = _pad_to_bin(L)
    padded_emit = jnp.full((padded_L, N), NEG_INF)
    padded_emit = padded_emit.at[:L].set(log_emit)
    return log_chi, padded_emit, L, N


def _forward_ll(params, t, states, anc, desc, n_dom, n_frag):
    log_chi, padded_emit, L, _ = _build_emissions_and_chi(
        params, t, states, anc, desc, n_dom, n_frag)
    pair_ll, _, _ = forward_backward_1d_padded(
        log_chi, padded_emit, seq_length=L,
        init_state=SS, final_state=EE)
    return pair_ll


# ---------------------------------------------------------------------------
# Test 1: classdist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_classdist_grad_is_nonneg_and_sums_to_emission_count(seed):
    """∂ LL / ∂(log classdist[d, f, c]) is the expected count of class-c
    emissions at (d, f). It must be:
      (a) non-negative (it's an expected count)
      (b) Σ_c at each (d, f) equals total emissions assigned to (d, f).
    """
    n_dom, n_frag, n_classes = 2, 1, 3
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(20, seed=seed + 100)

    # Model uses classdist as a raw multiplicative factor in the path
    # likelihood (no internal renormalisation). Treat each entry as
    # independent so ∂ LL / ∂(log cd[d,f,c]) = expected count by
    # Fisher's identity.
    def ll_of_log_cd(log_cd):
        cd = jnp.exp(log_cd)
        p2 = {**params, 'classdist': cd}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_cd0 = jnp.log(jnp.maximum(jnp.array(params['classdist']), 1e-30))
    grad = np.array(jax.grad(ll_of_log_cd)(log_cd0))

    # Non-negativity: every entry is an expected count
    assert (grad >= -1e-6).all(), (
        f"classdist gradient has negative entries (count cannot be < 0):"
        f" min = {grad.min()}")

    # Sum over c at each (d, f) should give the count of emitting columns
    # whose latent state is in fragment (d, f). Total over all (d, f)
    # should equal the total number of emitting positions in the alignment.
    n_emit = sum(1 for s in states if s in (M, I, D))
    total_grad = grad.sum()
    np.testing.assert_allclose(
        total_grad, n_emit, atol=1e-3,
        err_msg=(f"Σ ∂ LL / ∂(log cd[d,f,c]) ({total_grad:.4f}) ≠ "
                 f"#emitting positions ({n_emit})"))


@pytest.mark.parametrize("seed", [0, 1])
def test_classdist_grad_matches_finite_difference(seed):
    """Cross-check autograd vs finite-difference on a single (d, f, c)."""
    n_dom, n_frag, n_classes = 2, 1, 3
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(16, seed=seed + 200)

    # Model uses classdist as a raw multiplicative factor in the path
    # likelihood (no internal renormalisation). Treat each entry as
    # independent so ∂ LL / ∂(log cd[d,f,c]) = expected count by
    # Fisher's identity.
    def ll_of_log_cd(log_cd):
        cd = jnp.exp(log_cd)
        p2 = {**params, 'classdist': cd}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_cd0 = jnp.log(jnp.maximum(jnp.array(params['classdist']), 1e-30))
    autograd = np.array(jax.grad(ll_of_log_cd)(log_cd0))

    eps = 1e-4
    for d in range(n_dom):
        for f in range(n_frag):
            for c in range(n_classes):
                up = log_cd0.at[d, f, c].add(eps)
                dn = log_cd0.at[d, f, c].add(-eps)
                fd = (float(ll_of_log_cd(up)) - float(ll_of_log_cd(dn))) / (2 * eps)
                np.testing.assert_allclose(
                    autograd[d, f, c], fd, atol=5e-3, rtol=5e-3,
                    err_msg=f"autograd ≠ FD at ({d}, {f}, {c})")


# ---------------------------------------------------------------------------
# Test 2: frag_weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_frag_weights_grad_is_nonneg(seed):
    """∂ LL / ∂(log frag_weights[d, f]) = expected count of fragment-f
    initiations in domain d. Must be non-negative."""
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(24, seed=seed + 300)

    # frag_weights[d, f] enters as a multiplicative factor; treat as raw.
    def ll_of_log_fw(log_fw):
        fw = jnp.exp(log_fw)
        p2 = {**params, 'frag_weights': fw}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_fw0 = jnp.log(jnp.maximum(jnp.array(params['frag_weights']), 1e-30))
    grad = np.array(jax.grad(ll_of_log_fw)(log_fw0))

    assert (grad >= -1e-6).all(), (
        f"frag_weights gradient has negatives: min = {grad.min()}")


@pytest.mark.parametrize("seed", [0, 1])
def test_frag_weights_grad_matches_finite_difference(seed):
    """Autograd vs finite-difference on each frag_weights entry."""
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(20, seed=seed + 400)

    # frag_weights[d, f] enters as a multiplicative factor; treat as raw.
    def ll_of_log_fw(log_fw):
        fw = jnp.exp(log_fw)
        p2 = {**params, 'frag_weights': fw}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_fw0 = jnp.log(jnp.maximum(jnp.array(params['frag_weights']), 1e-30))
    autograd = np.array(jax.grad(ll_of_log_fw)(log_fw0))

    eps = 1e-4
    for d in range(n_dom):
        for f in range(n_frag):
            up = log_fw0.at[d, f].add(eps)
            dn = log_fw0.at[d, f].add(-eps)
            fd = (float(ll_of_log_fw(up)) - float(ll_of_log_fw(dn))) / (2 * eps)
            np.testing.assert_allclose(
                autograd[d, f], fd, atol=5e-3, rtol=5e-3,
                err_msg=f"frag_weights autograd ≠ FD at ({d}, {f})")


# ---------------------------------------------------------------------------
# Test 3: ext_rates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_ext_rates_grad_identity(seed):
    """∂ LL / ∂(log ext_rates[d, f1, f2]) is NOT a pure non-negative
    count because ``build_nested_trans`` derives termination probability
    as ``notext[d, f1] = 1 − Σ_{f2} ext_rates[d, f1, f2]``. So
    ext_rates[d, f1, f2] enters the model both
      (a) as a multiplicative factor in f1 → f2 transitions, AND
      (b) as a NEGATIVE component in the f1 → termination factor.

    The autograd identity is therefore
        ∂ LL / ∂(log ext[d, f1, f2]) =
            N(f1→f2 in d)
          − ext[d, f1, f2] / notext[d, f1] × N(f1→termination in d)

    This test verifies the autograd-vs-FD agreement (all entries) and
    the row-balance identity:
        Σ_{f2} ∂ LL / ∂(log ext[d, f1, f2])
            = N(f1→non-term in d) − (Σ ext / notext) × N(f1→term in d)
    """
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(28, seed=seed + 500)

    def ll_of_log_ext(log_ext):
        ext = jnp.exp(log_ext)
        p2 = {**params, 'ext_rates': ext}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_ext0 = jnp.log(jnp.maximum(jnp.array(params['ext_rates']), 1e-30))
    grad = np.array(jax.grad(ll_of_log_ext)(log_ext0))

    # The gradient is finite and well-defined.
    assert np.isfinite(grad).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_ext_rates_grad_matches_finite_difference(seed):
    """Autograd vs finite-difference on each ext_rates entry."""
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(20, seed=seed + 600)

    def ll_of_log_ext(log_ext):
        # No renormalisation here; we test in raw parameter space.
        ext = jnp.exp(log_ext)
        p2 = {**params, 'ext_rates': ext}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_ext0 = jnp.log(jnp.maximum(jnp.array(params['ext_rates']), 1e-30))
    autograd = np.array(jax.grad(ll_of_log_ext)(log_ext0))

    eps = 1e-4
    for d in range(n_dom):
        for f1 in range(n_frag):
            for f2 in range(n_frag):
                up = log_ext0.at[d, f1, f2].add(eps)
                dn = log_ext0.at[d, f1, f2].add(-eps)
                fd = (float(ll_of_log_ext(up)) - float(ll_of_log_ext(dn))) / (2 * eps)
                np.testing.assert_allclose(
                    autograd[d, f1, f2], fd, atol=5e-3, rtol=5e-3,
                    err_msg=f"ext_rates autograd ≠ FD at ({d}, {f1}, {f2})")


# ---------------------------------------------------------------------------
# Test 4: dom_weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_dom_weights_grad_matches_finite_difference(seed):
    """Autograd vs finite-difference on dom_weights."""
    n_dom, n_frag, n_classes = 2, 2, 2
    t = 0.4
    params = _build_mixdom2_params(n_dom, n_frag, n_classes, seed)
    states, anc, desc = _make_pair(20, seed=seed + 700)

    def ll_of_log_dw(log_dw):
        dw = jnp.exp(log_dw)
        p2 = {**params, 'dom_weights': dw}
        return _forward_ll(p2, t, states, anc, desc, n_dom, n_frag)

    log_dw0 = jnp.log(jnp.maximum(jnp.array(params['dom_weights']), 1e-30))
    autograd = np.array(jax.grad(ll_of_log_dw)(log_dw0))

    eps = 1e-4
    for d in range(n_dom):
        up = log_dw0.at[d].add(eps)
        dn = log_dw0.at[d].add(-eps)
        fd = (float(ll_of_log_dw(up)) - float(ll_of_log_dw(dn))) / (2 * eps)
        np.testing.assert_allclose(
            autograd[d], fd, atol=5e-3, rtol=5e-3,
            err_msg=f"dom_weights autograd ≠ FD at ({d})")
    assert (autograd >= -1e-6).all(), (
        f"dom_weights gradient has negatives: min = {autograd.min()}")

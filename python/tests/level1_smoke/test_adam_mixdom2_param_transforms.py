"""Smoke + roundtrip tests for MixDom2 unconstrained ↔ constrained
parameter transforms in adam_train.py.

The transforms must:
  - Round-trip MixDom2 params (class_pis, class_S_exch, classdist) up
    to numerical precision.
  - Preserve the simplex constraints (Σ class_pis[c, :] = 1, Σ
    classdist[d, f, :] = 1).
  - Produce a symmetric, zero-diagonal class_S_exch.
  - Correctly fall through to MixDom1 when n_classes ≤ 1.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _mixdom2_init_params(n_dom=2, n_frag=2, n_classes=3, A=20, seed=7):
    rng = np.random.RandomState(seed)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + np.transpose(S, (0, 2, 1))) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    cd = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)])
    # Per-domain (S_exch, π) — required since Phase 5.6 Sub-phase B.
    dom_S = rng.gamma(2.0, 1.0, (n_dom, A, A))
    dom_S = (dom_S + np.transpose(dom_S, (0, 2, 1))) / 2
    for d in range(n_dom):
        np.fill_diagonal(dom_S[d], 0.0)
    dom_pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_dom)])
    return {
        'main_ins': 0.05, 'main_del': 0.10,
        'dom_ins': np.array([0.06, 0.07]),
        'dom_del': np.array([0.11, 0.12]),
        'dom_weights': np.array([0.6, 0.4]),
        'frag_weights': np.array([[0.55, 0.45], [0.5, 0.5]]),
        'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
        'n_classes': n_classes,
        'class_pis': pis,
        'class_S_exch': S,
        'classdist': cd,
        'dom_S_exch': dom_S,
        'dom_pis': dom_pis,
    }


def test_mixdom2_to_unconstrained_then_constrained_round_trips():
    from tkfmixdom.jax.train.adam_train import to_unconstrained, to_constrained
    p = _mixdom2_init_params()
    uc = to_unconstrained(p, n_dom=2, n_frag=2)
    out = to_constrained(uc, n_dom=2, n_frag=2)

    for k in ('class_pis', 'class_S_exch', 'classdist'):
        assert k in out, f"{k} missing from to_constrained output"

    # Simplex constraints
    assert jnp.allclose(out['class_pis'].sum(axis=-1), 1.0, atol=1e-8)
    assert jnp.allclose(out['classdist'].sum(axis=-1), 1.0, atol=1e-8)

    # class_S_exch must be symmetric with zero diagonal
    S = out['class_S_exch']
    assert jnp.allclose(S, S.swapaxes(-1, -2), atol=1e-12)
    assert jnp.allclose(jnp.diagonal(S, axis1=-2, axis2=-1), 0.0, atol=1e-12)

    # Round-trip on simplex-projected inputs (because softmax normalises
    # the input pis and classdist): values should match within 1e-9.
    p_pis_normed = jnp.asarray(p['class_pis']) / jnp.asarray(p['class_pis']).sum(axis=-1, keepdims=True)
    p_cd_normed = jnp.asarray(p['classdist']) / jnp.asarray(p['classdist']).sum(axis=-1, keepdims=True)
    assert jnp.allclose(out['class_pis'], p_pis_normed, atol=1e-9)
    assert jnp.allclose(out['classdist'], p_cd_normed, atol=1e-9)
    # class_S_exch off-diagonal entries should round-trip exactly
    assert jnp.allclose(out['class_S_exch'], jnp.asarray(p['class_S_exch']),
                         atol=1e-9)

    # ---- Phase 5.6 Sub-phase B: per-domain (S_exch, π) round-trip ----
    for k in ('dom_S_exch', 'dom_pis', 'dom_Qs'):
        assert k in out, f"per-domain key {k} missing from to_constrained"
    # dom_S_exch is symmetric with zero diagonal
    assert jnp.allclose(out['dom_S_exch'], out['dom_S_exch'].swapaxes(-1, -2),
                         atol=1e-12)
    assert jnp.allclose(jnp.diagonal(out['dom_S_exch'], axis1=-2, axis2=-1),
                         0.0, atol=1e-12)
    # dom_pis is simplex per domain
    assert jnp.allclose(out['dom_pis'].sum(axis=-1), 1.0, atol=1e-8)
    # dom_pis round-trips up to softmax normalization
    p_dom_pis_normed = (jnp.asarray(p['dom_pis'])
                        / jnp.asarray(p['dom_pis']).sum(axis=-1, keepdims=True))
    assert jnp.allclose(out['dom_pis'], p_dom_pis_normed, atol=1e-9)
    # dom_S_exch off-diag round-trips exactly
    assert jnp.allclose(out['dom_S_exch'], jnp.asarray(p['dom_S_exch']),
                         atol=1e-9)
    # dom_Qs is rate matrix: rows sum to zero, off-diag = S * pi
    assert jnp.allclose(out['dom_Qs'].sum(axis=-1), 0.0, atol=1e-8)


def test_mixdom1_fallback_when_no_class_keys():
    """When params has no class_pis (MixDom1), to_constrained should
    add per-domain keys (dom_S_exch, dom_pis, dom_Qs) but NOT
    per-class MixDom2 keys."""
    from tkfmixdom.jax.train.adam_train import to_unconstrained, to_constrained
    rng = np.random.RandomState(7)
    A = 20
    n_dom = 2
    dom_S = rng.gamma(2.0, 1.0, (n_dom, A, A))
    dom_S = (dom_S + np.transpose(dom_S, (0, 2, 1))) / 2
    for d in range(n_dom):
        np.fill_diagonal(dom_S[d], 0.0)
    dom_pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_dom)])
    p_mixdom1 = {
        'main_ins': 0.05, 'main_del': 0.10,
        'dom_ins': np.array([0.06, 0.07]),
        'dom_del': np.array([0.11, 0.12]),
        'dom_weights': np.array([0.6, 0.4]),
        'frag_weights': np.array([[0.55, 0.45], [0.5, 0.5]]),
        'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
        'dom_S_exch': dom_S,
        'dom_pis': dom_pis,
    }
    uc = to_unconstrained(p_mixdom1, n_dom=2, n_frag=2)
    out = to_constrained(uc, n_dom=2, n_frag=2)
    # MixDom2-only keys must be absent.
    for k in ('class_pis', 'class_S_exch', 'classdist'):
        assert k not in out, f"{k} unexpectedly present for MixDom1 input"
    assert 'log_class_pis_logits' not in uc
    # Per-domain keys must be present.
    for k in ('dom_S_exch', 'dom_pis', 'dom_Qs'):
        assert k in out, f"per-domain key {k} missing"

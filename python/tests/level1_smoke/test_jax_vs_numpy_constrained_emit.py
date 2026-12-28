"""Cross-check the JAX-native pair_hmm_emissions_constrained against the
NumPy reference mixdom_constrained_emissions_vectorized at the SVI-BW
call-site input shapes (per-domain and per-class). Both must produce
the same log_emit table to fp32 precision so that the migration in
train_pfam.py is bit-for-bit safe.

This is the contract for replacing the NumPy emit-builder inside the
SVI-BW E-step. If this test fails, the SVI-BW val LL would shift.
"""
import jax.numpy as jnp
import numpy as np


def _setup(n_dom=3, n_frag=2, A=20, L=18, n_classes=3, seed=11):
    rng = np.random.RandomState(seed)
    types = np.array([1, 1, 2, 1, 3, 1, 1, 2, 3, 1, 1, 1, 2, 1, 3, 1, 2, 1],
                     dtype=np.int32)
    assert L == len(types), L

    # Per-domain (linear) substitution matrices and equilibria.
    subs = np.stack([rng.dirichlet(np.ones(A), size=A) for _ in range(n_dom)])
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_dom)])

    # Filled-length anc/desc arrays (zero where not applicable).
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    for i, t in enumerate(types):
        if t in (1, 3):
            anc_full[i] = rng.randint(0, A)
        if t in (1, 2):
            desc_full[i] = rng.randint(0, A)

    # Compacted forms for the NumPy path.
    anc_pack = np.array([anc_full[i] for i, t in enumerate(types) if t in (1, 3)],
                        dtype=np.int32)
    desc_pack = np.array([desc_full[i] for i, t in enumerate(types) if t in (1, 2)],
                         dtype=np.int32)

    # Per-class (linear) for the per-class case.
    cls_pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    cls_subs = np.stack([rng.dirichlet(np.ones(A), size=A) for _ in range(n_classes)])
    classdist = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)]).astype(np.float32)

    return dict(
        types=types, anc_full=anc_full, desc_full=desc_full,
        anc_pack=anc_pack, desc_pack=desc_pack,
        subs=subs.astype(np.float32), pis=pis.astype(np.float32),
        cls_subs=cls_subs.astype(np.float32),
        cls_pis=cls_pis.astype(np.float32),
        classdist=classdist,
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes, A=A, L=L)


def test_per_domain_jax_matches_numpy():
    from tkfmixdom.jax.dp.hmm import pair_hmm_emissions_constrained
    from tkfmixdom.jax.train.constrained import (
        mixdom_constrained_emissions_vectorized)
    from tkfmixdom.jax.models.mixdom import (
        n_states as mixdom_n_states, state_types as mixdom_state_types)

    s = _setup()
    n_dom, n_frag = s['n_dom'], s['n_frag']
    ns = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    log_emit_jax = np.asarray(pair_hmm_emissions_constrained(
        jnp.asarray(st), jnp.asarray(s['types']),
        jnp.asarray(s['anc_full']), jnp.asarray(s['desc_full']),
        jnp.asarray(s['subs']), jnp.asarray(s['pis']),
        n_dom, n_frag))

    log_emit_np = np.asarray(mixdom_constrained_emissions_vectorized(
        s['types'], s['anc_full'], s['desc_full'],
        np.asarray(st), ns,
        np.log(np.maximum(s['subs'], 1e-30)),
        np.log(np.maximum(s['pis'], 1e-30)),
        n_frag=n_frag))

    real = np.maximum(log_emit_np, log_emit_jax) > -1e29
    np.testing.assert_allclose(
        log_emit_jax[real], log_emit_np[real],
        rtol=1e-5, atol=1e-5,
        err_msg="JAX per-domain emit must match NumPy reference")
    # NEG_INF positions: both should be ≤ -1e29 (machine-eps slack).
    assert np.all(log_emit_jax[~real] <= -1e29)
    assert np.all(log_emit_np[~real] <= -1e29)


def test_per_class_jax_matches_numpy():
    from tkfmixdom.jax.dp.hmm import pair_hmm_emissions_constrained
    from tkfmixdom.jax.train.constrained import (
        mixdom_constrained_emissions_vectorized)
    from tkfmixdom.jax.models.mixdom import (
        n_states as mixdom_n_states, state_types as mixdom_state_types)

    s = _setup()
    n_dom, n_frag, n_cls = s['n_dom'], s['n_frag'], s['n_classes']
    ns = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    log_emit_jax = np.asarray(pair_hmm_emissions_constrained(
        jnp.asarray(st), jnp.asarray(s['types']),
        jnp.asarray(s['anc_full']), jnp.asarray(s['desc_full']),
        jnp.asarray(s['subs']), jnp.asarray(s['pis']),
        n_dom, n_frag,
        classdist=jnp.asarray(s['classdist']),
        class_sub_matrices=jnp.asarray(s['cls_subs']),
        class_pis=jnp.asarray(s['cls_pis'])))

    log_emit_np = np.asarray(mixdom_constrained_emissions_vectorized(
        s['types'], s['anc_full'], s['desc_full'],
        np.asarray(st), ns,
        np.log(np.maximum(s['subs'], 1e-30)),
        np.log(np.maximum(s['pis'], 1e-30)),
        n_frag=n_frag,
        classdist=s['classdist'],
        class_log_subs=np.log(np.maximum(s['cls_subs'], 1e-30)),
        class_log_pis=np.log(np.maximum(s['cls_pis'], 1e-30))))

    real = np.maximum(log_emit_np, log_emit_jax) > -1e29
    np.testing.assert_allclose(
        log_emit_jax[real], log_emit_np[real],
        rtol=1e-5, atol=1e-5,
        err_msg="JAX per-class emit must match NumPy reference")
    assert np.all(log_emit_jax[~real] <= -1e29)
    assert np.all(log_emit_np[~real] <= -1e29)

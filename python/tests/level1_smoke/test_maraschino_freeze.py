"""Acceptance tests for the MixDom2 maraschino fit (--freeze-* flags).

For each of --freeze-fragdist, --freeze-classdist, --freeze-offdiag-ext,
the corresponding parameter group must be identical pre- and post-fit.

These tests use a tiny in-memory counts tensor (random Poisson noise) so
the LL gradient is non-trivial without needing the full Pfam dataset.
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import numpy as np
import pytest


@pytest.fixture(scope="module")
def _toy_counts():
    """Build a small synthetic cherry-counts tensor (Poisson noise)."""
    from tkfmixdom.jax.distill.maraschino_fit import COUNT_KEYS
    import jax.numpy as jnp

    rng = np.random.RandomState(0)
    n_tau = 4
    AA = 20
    shapes = {
        "MM": (AA, AA, AA, AA),
        "MI": (AA, AA, AA), "MD": (AA, AA, AA),
        "IM": (AA, AA, AA), "II": (AA, AA), "ID": (AA, AA),
        "DM": (AA, AA, AA), "DD": (AA, AA), "DI": (AA, AA),
        "SM": (AA, AA), "SI": (AA,), "SD": (AA,),
        "ME": (AA, AA), "IE": (AA,), "DE": (AA,),
        "SE": (),
    }
    counts = {}
    for k in COUNT_KEYS:
        shape = (n_tau,) + shapes[k]
        counts[f"C_{k}"] = jnp.asarray(rng.poisson(2.0, size=shape).astype(np.float32))
    counts["B"] = jnp.asarray(rng.poisson(2.0, size=(n_tau, 22, 22)).astype(np.float32))

    tau_centers = jnp.asarray(np.geomspace(0.05, 2.0, n_tau).astype(np.float32))
    return counts, tau_centers


def _init_args(**overrides):
    a = argparse.Namespace(
        init_ins=0.05, init_del=0.05, seed=42,
        estimate_subst=False,
        n_classes=0,
        class_pi_init="lg_noisy",
        pi_init_noise_frac=0.2,
        classdist_init="auto",
        class_pis_from_dom_pis=False,
        classdist_noise_frac=0.05,
    )
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def _run_fit(counts, tau_centers, n_dom, n_frag, n_classes, *,
             freeze_fragdist=False, freeze_classdist=False,
             freeze_offdiag_ext=False, n_steps=15, seed=42,
             classdist_init="auto"):
    """Mimic the body of `do_fit` without going through subprocess.

    Returns (init_linear, final_linear) for parameter comparison.
    """
    import jax
    import jax.numpy as jnp
    import optax

    from tkfmixdom.jax.core.protein import rate_matrix_lg
    from tkfmixdom.jax.distill.maraschino_fit import (
        cherry_log_likelihood, linear_to_raw, raw_to_linear)
    from tkfmixdom.jax.models.mixdom_init import init_mixdom2_params_from_args

    Q_lg, pi_lg = rate_matrix_lg()
    args = _init_args(seed=seed, classdist_init=classdist_init)
    args.n_classes = n_classes
    init_linear = init_mixdom2_params_from_args(
        args, n_dom, n_frag, Q_lg, pi_lg, log_fn=lambda *a, **k: None)

    freeze_init: dict = {}
    if freeze_fragdist:
        freeze_init["frag_weights"] = jnp.asarray(init_linear["frag_weights"],
                                                  dtype=jnp.float32)
    if freeze_classdist:
        freeze_init["classdist"] = jnp.asarray(init_linear["classdist"],
                                               dtype=jnp.float32)

    raw = linear_to_raw(init_linear, n_dom, n_frag, n_classes)

    ext_init_full = None
    if freeze_offdiag_ext and n_frag > 1:
        ext_init = jnp.asarray(init_linear["ext_rates"], dtype=jnp.float32)
        notext_init = 1.0 - ext_init.sum(axis=-1)
        ext_init_full = jnp.concatenate([ext_init, notext_init[:, :, None]], axis=-1)

    def materialise(raw_p):
        out = raw_to_linear(raw_p, n_dom, n_frag, n_classes,
                            freeze_init=freeze_init)
        if ext_init_full is not None:
            ext_full_live = jax.nn.softmax(raw_p["logit_ext_rates"], axis=-1)
            offdiag_mask = (1.0 - jnp.eye(n_frag))
            offdiag_mask_full = jnp.concatenate(
                [offdiag_mask, jnp.zeros((n_frag, 1))], axis=-1)
            offdiag_mask_full = jnp.broadcast_to(
                offdiag_mask_full[None, :, :], (n_dom, n_frag, n_frag + 1))
            ext_full = (offdiag_mask_full * ext_init_full
                        + (1.0 - offdiag_mask_full) * ext_full_live)
            ext_full = ext_full / jnp.maximum(ext_full.sum(axis=-1, keepdims=True),
                                              1e-30)
            out["ext_rates"] = ext_full[..., :n_frag]
        return out

    def loss_fn(raw_p):
        linp = materialise(raw_p)
        return -cherry_log_likelihood(linp, counts, tau_centers,
                                      n_dom, n_frag, n_classes)

    val_grad = jax.jit(jax.value_and_grad(loss_fn))
    opt = optax.adam(1e-2)
    state = opt.init(raw)
    for _ in range(n_steps):
        loss, grads = val_grad(raw)
        updates, state = opt.update(grads, state, raw)
        raw = optax.apply_updates(raw, updates)

    final_linear = materialise(raw)
    final_linear = {k: np.asarray(v) for k, v in final_linear.items()}
    init_np = {k: np.asarray(v) for k, v in init_linear.items()}
    return init_np, final_linear


def test_freeze_classdist_holds_classdist_at_init(_toy_counts):
    counts, tau = _toy_counts
    init, final = _run_fit(counts, tau, n_dom=3, n_frag=1, n_classes=3,
                           freeze_classdist=True, classdist_init="identity",
                           n_steps=15)
    # classdist must be identical (modulo float32 precision)
    delta_cd = np.max(np.abs(init["classdist"] - final["classdist"]))
    assert delta_cd < 1e-5, f"classdist drifted by {delta_cd:.3e} despite --freeze-classdist"


def test_freeze_classdist_baseline_does_drift(_toy_counts):
    """Sanity: without the freeze, classdist DOES drift."""
    counts, tau = _toy_counts
    init, final = _run_fit(counts, tau, n_dom=3, n_frag=1, n_classes=3,
                           freeze_classdist=False, classdist_init="identity",
                           n_steps=15)
    delta_cd = np.max(np.abs(init["classdist"] - final["classdist"]))
    # Without freeze, classdist should change measurably (>1e-3 at 15 Adam steps lr=1e-2)
    assert delta_cd > 1e-3, (
        f"classdist did not drift ({delta_cd:.3e}); freeze test would be vacuous")


def test_freeze_fragdist_holds_fragdist_at_init(_toy_counts):
    counts, tau = _toy_counts
    # Use n_frag=2 so frag_weights has actual freedom (n_frag=1 is trivially [1.0])
    init, final = _run_fit(counts, tau, n_dom=3, n_frag=2, n_classes=3,
                           freeze_fragdist=True, n_steps=15)
    delta_fw = np.max(np.abs(init["frag_weights"] - final["frag_weights"]))
    assert delta_fw < 1e-5, f"frag_weights drifted by {delta_fw:.3e} despite --freeze-fragdist"


def test_freeze_offdiag_ext_holds_offdiag_only(_toy_counts):
    counts, tau = _toy_counts
    init, final = _run_fit(counts, tau, n_dom=3, n_frag=2, n_classes=3,
                           freeze_offdiag_ext=True, n_steps=15)
    n_frag = 2
    # Off-diagonal mask
    offdiag_mask = (1.0 - np.eye(n_frag, dtype=np.float32)).astype(bool)
    delta_off = np.max(np.abs(init["ext_rates"][:, offdiag_mask]
                              - final["ext_rates"][:, offdiag_mask]))
    assert delta_off < 1e-5, (
        f"ext_rates off-diagonal drifted by {delta_off:.3e} "
        f"despite --freeze-offdiag-ext")


def test_seed_reproducible(_toy_counts):
    counts, tau = _toy_counts
    init1, final1 = _run_fit(counts, tau, n_dom=3, n_frag=1, n_classes=3,
                             n_steps=10, seed=42)
    init2, final2 = _run_fit(counts, tau, n_dom=3, n_frag=1, n_classes=3,
                             n_steps=10, seed=42)
    for k in ("main_ins", "dom_ins", "dom_weights", "ext_rates"):
        assert np.allclose(final1[k], final2[k], atol=1e-6), (
            f"{k} differs across two seed=42 fits")

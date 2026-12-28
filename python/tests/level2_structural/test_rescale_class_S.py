"""Tests for --freeze-class-S-shape / --rescale-class-S-only mode.

Covers the new rate-rescale parameterisation where class_S_exch shape
is held at init and only ``log_class_sigma`` (per class) is free, with
``class_S_exch[c] = exp(σ_c) · S_init[c]``. Mirrors the train_pfam
``--subst-mode rescaling-rates`` BW M-step at the gradient level.

Tests pin:
  * `raw_to_linear` reads `log_class_sigma` and produces correctly
    scaled S when `class_S_exch_shape` is supplied via `freeze_init`.
  * Adam optimization of `log_class_sigma` only (frozen S shape, frozen
    π) leaves S proportional to init across all steps.
  * Combination with banded mode: S stays at LG-shape, scaling varies.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from tkfmixdom.jax.distill.banded_mixture import (
    BandedFamily, _banded_mask_full, _materialise_banded,
    fit_banded_mixture, init_banded_component, inner_fit_component,
)
from tkfmixdom.jax.distill.maraschino_fit import (
    cherry_log_likelihood, COUNT_KEYS, linear_to_raw, raw_to_linear,
)
from tkfmixdom.jax.train.restricted_mstep import banded_3fc_ext_mask


AA = 20
N_FRAG = 3


def _dummy_counts(seed=0, n_tau=4, scale=0.1):
    rng = np.random.RandomState(seed)
    shapes = {
        'MM': (n_tau, AA, AA, AA, AA),
        'MI': (n_tau, AA, AA, AA), 'MD': (n_tau, AA, AA, AA),
        'IM': (n_tau, AA, AA, AA), 'II': (n_tau, AA, AA),
        'ID': (n_tau, AA, AA), 'DM': (n_tau, AA, AA, AA),
        'DD': (n_tau, AA, AA), 'DI': (n_tau, AA, AA),
        'SM': (n_tau, AA, AA), 'SI': (n_tau, AA),
        'SD': (n_tau, AA), 'ME': (n_tau, AA, AA),
        'IE': (n_tau, AA), 'DE': (n_tau, AA), 'SE': (n_tau,),
    }
    out = {f"C_{k}": jnp.asarray(scale + scale * rng.uniform(size=shapes[k]),
                                 dtype=jnp.float32)
           for k in COUNT_KEYS}
    out['B'] = jnp.asarray(0.5 * np.ones(n_tau, dtype=np.float32))
    return out


# ---------------------------------------------------------------------------
# raw_to_linear consumes log_class_sigma + class_S_exch_shape
# ---------------------------------------------------------------------------


def test_raw_to_linear_rescale_path_default_sigma_zero():
    """When log_class_sigma=0, the materialised S equals the init shape."""
    comp = init_banded_component(seed=0)
    raw = linear_to_raw(comp, n_dom=1, n_frag=N_FRAG, n_classes=3)
    raw['log_class_sigma'] = jnp.zeros(3, dtype=jnp.float32)
    freeze_init = {
        'class_S_exch_shape': jnp.asarray(comp['class_S_exch'],
                                           dtype=jnp.float32),
        'class_pis': jnp.asarray(comp['class_pis'], dtype=jnp.float32),
        'frag_weights': jnp.asarray(comp['frag_weights'],
                                    dtype=jnp.float32),
        'classdist': jnp.asarray(comp['classdist'], dtype=jnp.float32),
    }
    out = raw_to_linear(raw, n_dom=1, n_frag=N_FRAG, n_classes=3,
                       freeze_init=freeze_init)
    np.testing.assert_allclose(np.asarray(out['class_S_exch']),
                               np.asarray(comp['class_S_exch']),
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(out['class_pis']),
                               np.asarray(comp['class_pis']),
                               atol=1e-6)


def test_raw_to_linear_rescale_path_sigma_scales_S():
    """log_class_sigma_c=ln(2) ⇒ S_c = 2 · S_init_c."""
    comp = init_banded_component(seed=0)
    raw = linear_to_raw(comp, n_dom=1, n_frag=N_FRAG, n_classes=3)
    sigma_log = np.array([0.0, np.log(2.0), -np.log(2.0)], dtype=np.float32)
    raw['log_class_sigma'] = jnp.asarray(sigma_log)
    freeze_init = {
        'class_S_exch_shape': jnp.asarray(comp['class_S_exch'],
                                           dtype=jnp.float32),
        'class_pis': jnp.asarray(comp['class_pis'], dtype=jnp.float32),
        'frag_weights': jnp.asarray(comp['frag_weights'],
                                    dtype=jnp.float32),
        'classdist': jnp.asarray(comp['classdist'], dtype=jnp.float32),
    }
    out = raw_to_linear(raw, n_dom=1, n_frag=N_FRAG, n_classes=3,
                       freeze_init=freeze_init)
    S_init = np.asarray(comp['class_S_exch'])
    S_out = np.asarray(out['class_S_exch'])
    # Class 0: factor 1
    np.testing.assert_allclose(S_out[0], 1.0 * S_init[0], atol=1e-6)
    # Class 1: factor 2
    np.testing.assert_allclose(S_out[1], 2.0 * S_init[1], atol=1e-6)
    # Class 2: factor 0.5
    np.testing.assert_allclose(S_out[2], 0.5 * S_init[2], atol=1e-5)


# ---------------------------------------------------------------------------
# inner_fit_component preserves S shape under freeze_class_S_shape
# ---------------------------------------------------------------------------


def test_inner_fit_freeze_S_shape_preserves_proportionality():
    """After Adam steps with freeze_class_S_shape=True, every per-class S
    must remain proportional to its init."""
    comp = init_banded_component(seed=0)
    counts = _dummy_counts()
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)
    S_init = np.asarray(comp['class_S_exch'])

    final, _ll = inner_fit_component(
        counts, comp, tau_centers,
        n_steps=10, lr=1e-2,
        freeze_class_S_shape=True, freeze_class_pi=True,
        log_fn=None)
    S_final = np.asarray(final['class_S_exch'])
    # Per-class ratio S_final[c]/S_init[c] should be a single scalar per c
    # (modulo zero entries where division is ambiguous).
    for c in range(3):
        nonzero = S_init[c] > 1e-10
        ratios = S_final[c][nonzero] / S_init[c][nonzero]
        # All ratios for class c should match (= sigma_c).
        ratio_std = float(np.std(ratios))
        ratio_mean = float(np.mean(ratios))
        # Tight: ratios across all entries differ by < 1% × mean.
        assert ratio_std < 1e-4 * abs(ratio_mean) + 1e-7, (
            f"class {c}: S not proportional to init (std/mean={ratio_std:.2e}/"
            f"{ratio_mean:.2e}, mean ratio={ratio_mean:.4f})")
    # π preserved exactly when freeze_class_pi=True
    np.testing.assert_allclose(np.asarray(final['class_pis']),
                               np.asarray(comp['class_pis']), atol=1e-6)


def test_inner_fit_freeze_S_shape_pi_free():
    """With freeze_class_S_shape=True but freeze_class_pi=False, π must be
    free to change; S is still proportional to init."""
    comp = init_banded_component(seed=0)
    counts = _dummy_counts()
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)
    pi_init = np.asarray(comp['class_pis'])
    S_init = np.asarray(comp['class_S_exch'])

    final, _ll = inner_fit_component(
        counts, comp, tau_centers,
        n_steps=10, lr=1e-2,
        freeze_class_S_shape=True, freeze_class_pi=False,
        log_fn=None)
    pi_final = np.asarray(final['class_pis'])
    S_final = np.asarray(final['class_S_exch'])
    # π should drift (not equal to init) — at least one class moved.
    assert np.max(np.abs(pi_final - pi_init)) > 1e-6
    # S still proportional per class
    for c in range(3):
        nonzero = S_init[c] > 1e-10
        ratios = S_final[c][nonzero] / S_init[c][nonzero]
        ratio_std = float(np.std(ratios))
        ratio_mean = float(np.mean(ratios))
        assert ratio_std < 1e-4 * abs(ratio_mean) + 1e-7


# ---------------------------------------------------------------------------
# Banded mixture end-to-end with freeze_class_S_shape (matches user request)
# ---------------------------------------------------------------------------


def test_fit_banded_mixture_with_S_shape_frozen():
    """K=2 banded mixture with S frozen at LG init; π and σ free."""
    fams = [BandedFamily(family_id=f"FAM{i:03d}",
                          counts=_dummy_counts(seed=i),
                          n_pairs=100 + i)
            for i in range(4)]
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)
    components, mix, history = fit_banded_mixture(
        fams, tau_centers, K=2, seed=0,
        outer_n_iter=2, inner_n_steps=10,
        freeze_class_S_shape=True, freeze_class_pi=False,
        log_fn=lambda *_: None)
    # All components should have S still proportional to LG init.
    for k, comp in enumerate(components):
        S_final = np.asarray(comp['class_S_exch'])
        # Build LG init (matches what init_banded_component sets up).
        ref_comp = init_banded_component(seed=0)  # any seed → S=LG-tiled
        S_ref = np.asarray(ref_comp['class_S_exch'])
        for c in range(3):
            nonzero = S_ref[c] > 1e-10
            ratios = S_final[c][nonzero] / S_ref[c][nonzero]
            ratio_std = float(np.std(ratios))
            ratio_mean = float(np.mean(ratios))
            assert ratio_std < 1e-3 * abs(ratio_mean) + 1e-6, (
                f"k={k}, c={c}: S drifted off proportional shape "
                f"(σ_std={ratio_std:.2e}, σ_mean={ratio_mean:.4f})")
    assert np.isfinite(history[-1]['total_ll'])

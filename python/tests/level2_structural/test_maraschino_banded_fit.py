"""Smoke test for `maraschino fit --banded-frag-init`.

Runs a small Adam loop on synthetic Maraschino cherry counts in banded
mode and verifies the structural-zero entries of `ext_rates` remain
exactly zero across optimisation steps.

Mirrors the structural mask in `maraschino.py` `_materialise_linear`
under the `--banded-frag-init` umbrella flag.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.distill.maraschino_fit import (
    cherry_log_likelihood, linear_to_raw, raw_to_linear, COUNT_KEYS,
)
from tkfmixdom.jax.models.mixdom_init import init_mixdom2_params_from_args
from tkfmixdom.jax.train.restricted_mstep import banded_3fc_ext_mask


AA = 20


class _ArgsStub:
    """Minimal args namespace mirroring train_pfam / maraschino fit."""
    def __init__(self, **kw):
        self.init_ins = 0.01
        self.init_del = 0.01
        self.seed = 0
        self.estimate_subst = True
        self.n_classes = 3
        self.class_pi_init = 'lg_noisy'
        self.pi_init_noise_frac = 0.2
        self.classdist_init = 'fragchar'
        self.class_pis_from_dom_pis = False
        self.classdist_noise_frac = 0.0
        self.banded_frag_init = True
        self.p_ext = 0.6
        for k, v in kw.items():
            setattr(self, k, v)


def _build_dummy_counts(n_tau=4, AA=20, key=jax.random.PRNGKey(0)):
    """Generate small but well-formed Maraschino cherry-count tensors.

    Each tensor is positive (so log_lik is finite) but tiny so the
    JIT/Adam loop is cheap. Shapes follow `_init_counts` in
    `maraschino.py` for the no-gamma case.
    """
    keys = jax.random.split(key, 20)
    counts = {}
    shapes = {
        'MM': (n_tau, AA, AA, AA, AA),
        'MI': (n_tau, AA, AA, AA),
        'MD': (n_tau, AA, AA, AA),
        'IM': (n_tau, AA, AA, AA),
        'II': (n_tau, AA, AA),
        'ID': (n_tau, AA, AA),
        'DM': (n_tau, AA, AA, AA),
        'DD': (n_tau, AA, AA),
        'DI': (n_tau, AA, AA),
        'SM': (n_tau, AA, AA),
        'SI': (n_tau, AA),
        'SD': (n_tau, AA),
        'ME': (n_tau, AA, AA),
        'IE': (n_tau, AA),
        'DE': (n_tau, AA),
        'SE': (n_tau,),
    }
    for i, k in enumerate(COUNT_KEYS):
        counts[f"C_{k}"] = (
            0.1 + 0.1 * jax.random.uniform(keys[i], shapes[k])
        ).astype(jnp.float32)
    counts['B'] = jnp.array(0.5 * np.ones(n_tau, dtype=np.float32))
    return counts


def _make_banded_mask_full(n_dom: int, n_frag: int = 3):
    """Mirror the (n_dom, n_frag, n_frag+1) free-mask used in
    `maraschino.py` `_materialise_linear`."""
    ext_mask, term_mask = banded_3fc_ext_mask()
    free_2d = ext_mask.astype(jnp.float32)
    free_term = term_mask.astype(jnp.float32)[:, None]
    mask = jnp.concatenate([free_2d, free_term], axis=-1)
    return jnp.broadcast_to(mask[None, :, :], (n_dom, n_frag, n_frag + 1))


def _materialise_banded(raw_params, n_dom, n_frag, n_classes, mask_full,
                        freeze_init):
    """Stand-in for the in-CLI _materialise_linear closure."""
    out = raw_to_linear(raw_params, n_dom, n_frag, n_classes,
                        freeze_init=freeze_init)
    ext_full_live = jax.nn.softmax(raw_params['logit_ext_rates'], axis=-1)
    ext_full = ext_full_live * mask_full
    ext_full = ext_full / jnp.maximum(
        ext_full.sum(axis=-1, keepdims=True), 1e-30)
    out['ext_rates'] = ext_full[..., :n_frag]
    return out


def test_banded_init_matches_banded_3fc():
    """Initial ext_rates after passing through linear_to_raw + banded
    materialisation must match the analytic banded init."""
    n_dom, n_frag = 1, 3
    args = _ArgsStub()
    Q_lg = jnp.eye(AA) * -1 + (jnp.ones((AA, AA)) - jnp.eye(AA)) / (AA - 1)
    pi_lg = jnp.ones(AA) / AA
    linear_init = init_mixdom2_params_from_args(
        args, n_dom, n_frag, Q_lg, pi_lg, log_fn=lambda *_: None)
    raw = linear_to_raw(linear_init, n_dom, n_frag, args.n_classes)
    mask_full = _make_banded_mask_full(n_dom, n_frag)
    freeze_init = {'frag_weights': jnp.asarray(linear_init['frag_weights'],
                                               dtype=jnp.float32)}
    out = _materialise_banded(raw, n_dom, n_frag, args.n_classes,
                              mask_full, freeze_init)

    p = args.p_ext
    expected = jnp.array([
        [0.0, p * p, p * (1 - p)],
        [0.0, p,     1 - p     ],
        [0.0, 0.0,   0.0       ],
    ], dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(out['ext_rates'][0]), np.asarray(expected),
        atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(out['frag_weights'][0]), np.array([1.0, 0.0, 0.0]),
        atol=1e-6)


def test_banded_zeros_preserved_after_adam_steps():
    """After 5 Adam steps on synthetic counts, structural-zero entries
    of ext_rates must still be exactly zero."""
    n_dom, n_frag, n_classes = 1, 3, 3
    args = _ArgsStub()
    Q_lg = jnp.eye(AA) * -1 + (jnp.ones((AA, AA)) - jnp.eye(AA)) / (AA - 1)
    pi_lg = jnp.ones(AA) / AA
    linear_init = init_mixdom2_params_from_args(
        args, n_dom, n_frag, Q_lg, pi_lg, log_fn=lambda *_: None)
    raw = linear_to_raw(linear_init, n_dom, n_frag, n_classes)
    mask_full = _make_banded_mask_full(n_dom, n_frag)
    freeze_init = {'frag_weights': jnp.asarray(linear_init['frag_weights'],
                                               dtype=jnp.float32)}

    counts = _build_dummy_counts()
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)

    def loss_fn(raw_p):
        linp = _materialise_banded(raw_p, n_dom, n_frag, n_classes,
                                    mask_full, freeze_init)
        return -cherry_log_likelihood(linp, counts, tau_centers,
                                       n_dom, n_frag, n_classes)

    val_grad = jax.jit(jax.value_and_grad(loss_fn))

    import optax
    opt = optax.adam(1e-2)
    state = opt.init(raw)
    losses = []
    for _ in range(5):
        loss, grad = val_grad(raw)
        losses.append(float(loss))
        upd, state = opt.update(grad, state, raw)
        raw = optax.apply_updates(raw, upd)

    # Verify ext_rates structural zeros remain exactly zero (or far below
    # any reasonable nonzero threshold for the surviving entries).
    out = _materialise_banded(raw, n_dom, n_frag, n_classes,
                              mask_full, freeze_init)
    ext_final = np.asarray(out['ext_rates'])
    ext_mask, term_mask = banded_3fc_ext_mask()
    # Every (f, g) where ext_mask is False must be exactly 0.
    for f in range(n_frag):
        for g in range(n_frag):
            if not ext_mask[f, g]:
                assert ext_final[0, f, g] == 0.0, (
                    f"banded mode leaked nonzero into ext[0,{f},{g}] "
                    f"= {ext_final[0, f, g]!r}")
    # Surviving entries should sum to <= 1.0 each row (= 1 minus term).
    for f in range(n_frag):
        if term_mask[f]:
            # Row 0, 2: ext sum + term = 1 → ext sum < 1 strictly
            assert ext_final[0, f, :].sum() < 1.0
        else:
            # Row 1 (FragMid): no termination → ext sum == 1 exactly
            assert ext_final[0, f, :].sum() == pytest.approx(1.0, abs=1e-6)

    # Frag weights stayed pinned.
    fw = np.asarray(out['frag_weights'])
    np.testing.assert_allclose(fw[0], [1.0, 0.0, 0.0], atol=1e-6)

    # Adam should not have crashed (loss finite).
    assert all(np.isfinite(L) for L in losses)


def test_banded_fragmid_no_termination_is_strict():
    """FragMid (f=1) must have term_mask=False; if violated, the
    parameterisation has drifted from spec."""
    ext_mask, term_mask = banded_3fc_ext_mask()
    assert not term_mask[1], "FragMid must be non-terminal"
    assert term_mask[0] and term_mask[2], (
        "FragStart and FragEnd must allow termination")
    # Banded ext entries: only the "forward" direction (f -> g for g>=1)
    expected_ext_mask = np.array([
        [False, True, True],
        [False, True, True],
        [False, False, False],
    ])
    np.testing.assert_array_equal(ext_mask, expected_ext_mask)

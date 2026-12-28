"""Smoke + integration tests for fit_banded_mixdom2_mixture pipeline.

Covers:
  * `init_banded_component`: produces correct shapes and banded init values.
  * `family_log_likelihoods`: produces (N, K) finite LL matrix.
  * `aggregate_counts`: sums per-family tensors weighted by responsibilities.
  * `to_mixdom2_checkpoint`: stacks K components into K-domain × 3F × 3K-class
    layout with block-diagonal classdist.
  * `fit_banded_mixture`: runs end-to-end on a tiny synthetic problem and
    produces a checkpoint that loads via train_pfam's `_load_existing_checkpoint`.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.distill.banded_mixture import (
    BandedFamily, _banded_mask_full, _materialise_banded,
    aggregate_counts, family_log_likelihoods, fit_banded_mixture,
    init_banded_component, to_mixdom2_checkpoint,
)
from tkfmixdom.jax.distill.maraschino_fit import COUNT_KEYS
from tkfmixdom.jax.train.restricted_mstep import banded_3fc_ext_mask


AA = 20
N_FRAG = 3


def _dummy_counts(seed=0, n_tau=4, scale=0.1):
    """Generate small but well-formed cherry-count tensors."""
    rng = np.random.RandomState(seed)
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
    out = {f"C_{k}": jnp.asarray(scale + scale * rng.uniform(size=shapes[k]),
                                   dtype=jnp.float32)
           for k in COUNT_KEYS}
    out['B'] = jnp.asarray(0.5 * np.ones(n_tau, dtype=np.float32))
    return out


def _make_fams(N=4, n_tau=4):
    """Generate N synthetic banded-cherry families."""
    return [BandedFamily(family_id=f"FAM{i:03d}",
                         counts=_dummy_counts(seed=i, n_tau=n_tau),
                         n_pairs=100 + i)
            for i in range(N)]


# ---------------------------------------------------------------------------
# init_banded_component
# ---------------------------------------------------------------------------


def test_init_banded_component_shapes():
    comp = init_banded_component(seed=0, p_ext=0.6)
    assert comp['frag_weights'].shape == (1, N_FRAG)
    assert comp['ext_rates'].shape == (1, N_FRAG, N_FRAG)
    assert comp['class_pis'].shape == (3, AA)
    assert comp['class_S_exch'].shape == (3, AA, AA)
    assert comp['classdist'].shape == (1, N_FRAG, 3)


def test_init_banded_component_values():
    """Banded init shape: fragdist[d,0]=1, ext rows match the spec."""
    p = 0.6
    comp = init_banded_component(seed=0, p_ext=p)
    fw = np.asarray(comp['frag_weights'])
    ext = np.asarray(comp['ext_rates'])
    np.testing.assert_allclose(fw[0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(ext[0, 0], [0.0, p * p, p * (1 - p)], atol=1e-6)
    np.testing.assert_allclose(ext[0, 1], [0.0, p, 1 - p], atol=1e-6)
    np.testing.assert_allclose(ext[0, 2], [0.0, 0.0, 0.0], atol=1e-6)


def test_init_banded_component_classdist_fragchar():
    """classdist[d=0, f, c] should be identity-over-f for the fragchar tying."""
    comp = init_banded_component(seed=0)
    cd = np.asarray(comp['classdist'])
    expected = np.eye(N_FRAG)[None, :, :]   # (1, 3, 3) identity over (f, c)
    np.testing.assert_allclose(cd, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# family_log_likelihoods + responsibilities
# ---------------------------------------------------------------------------


def test_family_log_likelihoods_finite_and_shape():
    fams = _make_fams(N=3, n_tau=4)
    components = [init_banded_component(seed=i, p_ext=0.5 + 0.1 * i)
                  for i in range(2)]
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)
    ll = family_log_likelihoods(fams, components, tau_centers)
    assert ll.shape == (3, 2)
    assert np.all(np.isfinite(ll))


# ---------------------------------------------------------------------------
# aggregate_counts
# ---------------------------------------------------------------------------


def test_aggregate_counts_one_hot():
    """One-hot responsibilities should send each family to exactly one component."""
    fams = _make_fams(N=4, n_tau=4)
    resp = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    agg = aggregate_counts(fams, resp)
    assert len(agg) == 2
    # Component 0: families 0 and 2
    expected_mm_0 = np.asarray(fams[0].counts['C_MM']) + np.asarray(fams[2].counts['C_MM'])
    np.testing.assert_allclose(np.asarray(agg[0]['C_MM']), expected_mm_0,
                                rtol=1e-5, atol=1e-5)
    expected_mm_1 = np.asarray(fams[1].counts['C_MM']) + np.asarray(fams[3].counts['C_MM'])
    np.testing.assert_allclose(np.asarray(agg[1]['C_MM']), expected_mm_1,
                                rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Banded mask integrity end-to-end through _materialise_banded
# ---------------------------------------------------------------------------


def test_materialise_banded_preserves_zeros():
    """After roundtrip raw→linear with mask, structural zeros stay zero."""
    from tkfmixdom.jax.distill.maraschino_fit import linear_to_raw
    comp = init_banded_component(seed=0, p_ext=0.6)
    raw = linear_to_raw(comp, n_dom=1, n_frag=N_FRAG, n_classes=3)
    out = _materialise_banded(
        raw, n_dom=1, n_frag=N_FRAG, n_classes=3,
        mask_full=_banded_mask_full(1, N_FRAG),
        freeze_init={'frag_weights': comp['frag_weights'],
                     'classdist': comp['classdist']})
    ext_mask, _ = banded_3fc_ext_mask()
    ext = np.asarray(out['ext_rates'])
    for f in range(N_FRAG):
        for g in range(N_FRAG):
            if not ext_mask[f, g]:
                assert ext[0, f, g] == 0.0


# ---------------------------------------------------------------------------
# fit_banded_mixture: end-to-end smoke
# ---------------------------------------------------------------------------


def test_fit_banded_mixture_smoke():
    """End-to-end smoke test: K=2, N=4 families, 2 outer iters, 5 inner steps."""
    fams = _make_fams(N=4, n_tau=4)
    tau_centers = jnp.array([0.1, 0.3, 0.7, 1.5], dtype=jnp.float32)
    components, mix, history = fit_banded_mixture(
        fams, tau_centers, K=2, seed=0,
        outer_n_iter=2, inner_n_steps=5,
        log_fn=lambda *_: None)
    assert len(components) == 2
    assert mix.shape == (2,)
    assert mix.sum() == pytest.approx(1.0, abs=1e-6)
    assert len(history) >= 1
    # Final LL must be finite.
    assert np.isfinite(history[-1]['total_ll'])
    # Each component still has banded structure.
    ext_mask, _ = banded_3fc_ext_mask()
    for k, comp in enumerate(components):
        ext = np.asarray(comp['ext_rates'])[0]
        for f in range(N_FRAG):
            for g in range(N_FRAG):
                if not ext_mask[f, g]:
                    assert ext[f, g] == 0.0, (
                        f"component {k}: ext[{f},{g}]={ext[f,g]} not zero")


# ---------------------------------------------------------------------------
# to_mixdom2_checkpoint: shape + classdist block-diagonal
# ---------------------------------------------------------------------------


def test_to_mixdom2_checkpoint_shapes():
    comps = [init_banded_component(seed=i) for i in range(3)]
    mix = np.array([0.5, 0.3, 0.2])
    ckpt = to_mixdom2_checkpoint(comps, mix)
    assert ckpt['n_dom'] == 3
    assert ckpt['n_frag'] == 3
    assert ckpt['n_classes'] == 9
    assert ckpt['dom_weights'].shape == (3,)
    assert ckpt['frag_weights'].shape == (3, 3)
    assert ckpt['ext_rates'].shape == (3, 3, 3)
    assert ckpt['class_pis'].shape == (9, AA)
    assert ckpt['class_S_exch'].shape == (9, AA, AA)
    assert ckpt['classdist'].shape == (3, 3, 9)
    np.testing.assert_allclose(ckpt['dom_weights'], mix, atol=1e-6)


def test_to_mixdom2_checkpoint_classdist_block_diagonal():
    """classdist[k, f, c] = 1 iff c == 3k+f."""
    comps = [init_banded_component(seed=i) for i in range(2)]
    ckpt = to_mixdom2_checkpoint(comps, np.array([0.5, 0.5]))
    cd = ckpt['classdist']
    for k in range(2):
        for f in range(3):
            expected = np.zeros(6)
            expected[3 * k + f] = 1.0
            np.testing.assert_array_equal(cd[k, f], expected)


def test_to_mixdom2_checkpoint_banded_ext():
    """Output ext_rates per domain matches the per-component banded values."""
    comps = [init_banded_component(seed=0, p_ext=0.5),
             init_banded_component(seed=1, p_ext=0.7)]
    ckpt = to_mixdom2_checkpoint(comps, np.array([0.5, 0.5]))
    ext_mask, _ = banded_3fc_ext_mask()
    for k in range(2):
        ext_k = ckpt['ext_rates'][k]
        for f in range(3):
            for g in range(3):
                if not ext_mask[f, g]:
                    assert ext_k[f, g] == 0.0


# ---------------------------------------------------------------------------
# Output ckpt loads: structurally compatible with train_pfam
# ---------------------------------------------------------------------------


def test_output_ckpt_is_savable_and_loadable(tmp_path):
    """np.savez/load roundtrip preserves fields needed by train_pfam --init."""
    comps = [init_banded_component(seed=i) for i in range(2)]
    ckpt = to_mixdom2_checkpoint(comps, np.array([0.5, 0.5]),
                                  main_ins=0.014, main_del=0.015,
                                  config={'trainer': 'test'})
    out_path = tmp_path / 'banded_mix_test.npz'
    np.savez(out_path, **ckpt)
    loaded = np.load(out_path, allow_pickle=True)
    for key in ('main_ins', 'main_del', 'dom_ins', 'dom_del',
                'dom_weights', 'frag_weights', 'ext_rates',
                'class_pis', 'class_S_exch', 'classdist',
                'n_classes', 'n_dom', 'n_frag', 't_rep', 'em_iter'):
        assert key in loaded.files, f"missing field: {key}"
    assert int(loaded['n_dom']) == 2
    assert int(loaded['n_frag']) == 3
    assert int(loaded['n_classes']) == 6

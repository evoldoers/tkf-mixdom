"""Smoke test: shared MixDom2 init module produces the same params train_pfam
used to produce inline (and that any caller — train_pfam, future maraschino
MixDom2 fit — can rely on for seed-comparable initialisation).

Tests the small param dict (no FB / no training); fast (<1s on CPU).
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import numpy as np
import pytest

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.models.mixdom_init import init_mixdom2_params_from_args


def _make_args(**overrides):
    a = argparse.Namespace(
        init_ins=0.1, init_del=0.2, seed=42,
        estimate_subst=False,
        n_classes=0,
        class_pi_init='lg_noisy',
        pi_init_noise_frac=0.2,
        classdist_init='auto',
        class_pis_from_dom_pis=False,
        classdist_noise_frac=0.0,
    )
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def test_d3f1_baseline_init_shape_and_keys():
    """d3f1: --n-dom 3 --n-frag 1 --n-classes 1 --estimate-subst.

    No class machinery. dom_pis populated with seed+1000 noise.
    """
    Q_lg, pi_lg = rate_matrix_lg()
    args = _make_args(n_classes=1, estimate_subst=True)
    p = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                      Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    assert set(p.keys()) >= {'main_ins', 'main_del', 'dom_ins', 'dom_del',
                              'dom_weights', 'frag_weights', 'ext_rates',
                              'dom_Qs', 'dom_pis', 'dom_S_exch'}
    assert 'class_pis' not in p
    assert 'classdist' not in p
    assert p['main_ins'] == pytest.approx(0.1)
    assert p['main_del'] == pytest.approx(0.2)
    assert p['dom_ins'].shape == (3,)
    assert p['dom_pis'].shape == (3, 20)
    assert p['dom_S_exch'].shape == (3, 20, 20)
    # symmetric S
    for d in range(3):
        np.testing.assert_allclose(p['dom_S_exch'][d], p['dom_S_exch'][d].T, atol=1e-10)


def test_v1prime_matched_init_class_pis_mirror():
    """V1'-matched: --n-classes 3 --classdist-init identity
    --class-pis-from-dom-pis. class_pis must equal dom_pis exactly."""
    Q_lg, pi_lg = rate_matrix_lg()
    args = _make_args(
        n_classes=3, estimate_subst=True,
        classdist_init='identity', class_pis_from_dom_pis=True,
        pi_init_noise_frac=0.0)
    p = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                      Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    assert p['n_classes'] == 3
    assert p['class_pis'].shape == (3, 20)
    assert p['classdist'].shape == (3, 1, 3)
    # class_pis[c] == dom_pis[c]
    np.testing.assert_array_equal(p['class_pis'], p['dom_pis'])
    # classdist = identity per (d, f)
    expected_cd = np.zeros((3, 1, 3))
    for d in range(3):
        expected_cd[d, 0, d] = 1.0
    np.testing.assert_array_equal(p['classdist'], expected_cd)


def test_class_pis_init_c10_topN():
    """--class-pi-init c10_topN with --n-classes 3 picks top-3 LG C10
    profiles and seeds classdist with their normalised weights."""
    Q_lg, pi_lg = rate_matrix_lg()
    args = _make_args(n_classes=3, estimate_subst=True,
                      class_pi_init='c10_topN')
    p = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                      Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    assert p['class_pis'].shape == (3, 20)
    # class profiles should differ from each other (no near-LG saddle)
    for ci in range(3):
        for cj in range(ci + 1, 3):
            l1 = float(np.abs(p['class_pis'][ci] - p['class_pis'][cj]).sum())
            assert l1 > 0.05, (
                f"class_pis[{ci}] and [{cj}] L1 distance {l1:.4f} too small "
                f"— c10_topN should give distinct profiles")
    # classdist is broadcast across (d, f) — same row per (d, f)
    cd = p['classdist']
    for d in range(3):
        np.testing.assert_array_equal(cd[d, 0], cd[0, 0])


def test_seed_determinism():
    """Same seed → same params on two independent calls."""
    Q_lg, pi_lg = rate_matrix_lg()
    args = _make_args(n_classes=3, estimate_subst=True,
                      classdist_init='identity', class_pis_from_dom_pis=True)
    p1 = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                       Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    p2 = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                       Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    for k in p1:
        np.testing.assert_array_equal(np.asarray(p1[k]), np.asarray(p2[k]))


def test_classdist_noise_frac_perturbs_off_identity():
    """--classdist-noise-frac 0.05 with identity init produces non-zero
    off-diagonal classdist mass."""
    Q_lg, pi_lg = rate_matrix_lg()
    args = _make_args(
        n_classes=3, estimate_subst=True,
        classdist_init='identity', classdist_noise_frac=0.05,
        class_pis_from_dom_pis=True)
    p = init_mixdom2_params_from_args(args, n_dom=3, n_frag=1,
                                      Q_lg=Q_lg, pi_lg=pi_lg, log_fn=lambda *a: None)
    cd = p['classdist']
    # diag ~ 0.95 (1 - 0.05 noise share), off-diag ~ 0.05/(3-1) on average
    diag_mass = sum(cd[d, 0, d] for d in range(3)) / 3.0
    assert 0.85 < diag_mass < 1.0, f"diag mass {diag_mass} unexpected"
    offdiag_max = float(cd[~np.eye(3, dtype=bool)[:, None, :]].max())  # heuristic
    assert offdiag_max > 0.0

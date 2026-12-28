"""Regression test: _precompute_felsenstein_pt_cached == _precompute_felsenstein_np.

The Pt-cache optimisation in `partition_recon_jax._precompute_felsenstein_pt_cached`
should produce numerically identical (modulo float round-off) outputs to the
reference `_precompute_felsenstein_np`. The only intentional difference is
that the matrix exponentials are computed once per (model, edge) via batched
vmap rather than once per (col, n, child).

Tests cover:
  - Single-domain model (no class structure)
  - Multi-domain model
  - Multi-class model (per-class Q/pi populated)
  - Multiple presence patterns (some all-present cols, some sparse)
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import pytest

from tkfmixdom.jax.tree.partition_recon import (
    PartitionReconModel, build_inputs,
)
from tkfmixdom.jax.tree.partition_recon_jax import (
    _precompute_felsenstein_np, _precompute_felsenstein_pt_cached,
    _precompute_felsenstein_jax_vmap,
)
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.core.protein import rate_matrix_lg


def _make_inputs(seed: int, L: int = 12):
    """Small tree + MSA with mixed presence patterns."""
    tree = parse_newick('((A:0.13,B:0.27):0.18,(C:0.31,D:0.22):0.15);')
    rng = np.random.RandomState(seed)
    leaf_seqs = {}
    for name in ['A', 'B', 'C', 'D']:
        seq = rng.randint(0, 20, L)
        # Inject some gaps (presence varies per col)
        gap_mask = rng.rand(L) < 0.15
        seq[gap_mask] = -1
        leaf_seqs[name] = seq.astype(np.int32)
    return build_inputs(tree, leaf_seqs)


def _single_domain_model(seed: int):
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    rng = np.random.RandomState(seed + 100)
    return PartitionReconModel(
        kappa_top=0.4,
        dom_weights=np.array([1.0]),
        dom_ins_rates=np.array([0.03 + 0.01 * rng.rand()]),
        dom_del_rates=np.array([0.05 + 0.01 * rng.rand()]),
        ext_rates=np.array([0.5]),
        Q=np.stack([Q]),
        pi=np.stack([pi]),
    )


def _three_domain_model(seed: int):
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    rng = np.random.RandomState(seed + 200)
    return PartitionReconModel(
        kappa_top=0.5,
        dom_weights=np.array([0.3, 0.4, 0.3]),
        dom_ins_rates=np.array([0.02, 0.04, 0.06]) + 0.005 * rng.rand(3),
        dom_del_rates=np.array([0.03, 0.05, 0.08]) + 0.005 * rng.rand(3),
        ext_rates=np.array([0.5, 0.6, 0.7]),
        Q=np.stack([Q, Q, Q]),
        pi=np.stack([pi, pi, pi]),
    )


def _multi_class_model(seed: int, n_classes: int = 3):
    """Model with both per-domain and per-class Q/pi populated."""
    Q, pi = rate_matrix_lg()
    Q = np.asarray(Q)
    pi = np.asarray(pi)
    rng = np.random.RandomState(seed + 300)
    n_dom = 2
    # Per-class: small perturbation of LG
    class_pi = np.tile(pi[None], (n_classes, 1))
    for c in range(n_classes):
        noise = rng.dirichlet(np.ones(20) * 100.0)
        class_pi[c] = 0.95 * class_pi[c] + 0.05 * noise
        class_pi[c] /= class_pi[c].sum()
    class_Q = np.tile(Q[None], (n_classes, 1, 1))
    class_dist = np.full((n_dom, 1, n_classes), 1.0 / n_classes)
    return PartitionReconModel(
        kappa_top=0.5,
        dom_weights=np.array([0.4, 0.6]),
        dom_ins_rates=np.array([0.03, 0.05]),
        dom_del_rates=np.array([0.04, 0.06]),
        ext_rates=np.array([0.5, 0.7]),
        Q=np.stack([Q, Q]),
        pi=np.stack([pi, pi]),
        class_Q=class_Q,
        class_pi=class_pi,
        class_dist=class_dist,
    )


@pytest.mark.parametrize('seed', [0, 1, 7])
def test_pt_cache_matches_reference_single_dom(seed):
    inputs = _make_inputs(seed)
    model = _single_domain_model(seed)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_pt_cached(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    assert ca is None and cb is None
    assert cra is None and crb is None


@pytest.mark.parametrize('seed', [0, 3, 11])
def test_pt_cache_matches_reference_three_dom(seed):
    inputs = _make_inputs(seed, L=20)
    model = _three_domain_model(seed)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_pt_cached(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    assert ca is None and cb is None
    assert cra is None and crb is None


@pytest.mark.parametrize('seed,n_classes', [(0, 1), (5, 3), (9, 5)])
def test_pt_cache_matches_reference_multi_class(seed, n_classes):
    inputs = _make_inputs(seed, L=15)
    model = _multi_class_model(seed, n_classes=n_classes)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_pt_cached(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    np.testing.assert_allclose(ca, cb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(cra, crb, atol=1e-10, rtol=1e-10)


def test_pt_cache_all_present_columns():
    """Stress the case where every node is present at every column —
    ensures the peel is stable when no presence-masking branches are taken."""
    tree = parse_newick('((A:0.1,B:0.2):0.15,(C:0.3,D:0.4):0.2);')
    L = 8
    rng = np.random.RandomState(42)
    leaf_seqs = {
        name: rng.randint(0, 20, L).astype(np.int32)
        for name in ['A', 'B', 'C', 'D']
    }
    inputs = build_inputs(tree, leaf_seqs)
    model = _three_domain_model(seed=42)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_pt_cached(inputs, model)
    np.testing.assert_allclose(a[0], b[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(a[2], b[2])


def test_pt_cache_some_columns_all_absent():
    """Cols where every leaf is gap → log_col=0, log_root_post=None.
    Both implementations should produce identical results here too."""
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    L = 6
    leaf_seqs = {
        'A': np.array([0, -1, 1, -1, 2, -1], dtype=np.int32),
        'B': np.array([3, -1, 4, -1, 5, -1], dtype=np.int32),
        'C': np.array([0, -1, 1, -1, 2, -1], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)
    model = _three_domain_model(seed=42)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_pt_cached(inputs, model)
    np.testing.assert_allclose(a[0], b[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(a[2], b[2])


# ---------------------------------------------------------------------------
# Stage 2: JAX vmap regression tests (vs. reference)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('seed', [0, 1, 7])
def test_jax_vmap_matches_reference_single_dom(seed):
    inputs = _make_inputs(seed)
    model = _single_domain_model(seed)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_jax_vmap(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    # root_log_post: reference uses -log(A) for absent-root cols; vmap matches.
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    assert ca is None and cb is None
    assert cra is None and crb is None


@pytest.mark.parametrize('seed', [0, 3, 11])
def test_jax_vmap_matches_reference_three_dom(seed):
    inputs = _make_inputs(seed, L=20)
    model = _three_domain_model(seed)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_jax_vmap(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    assert ca is None and cb is None
    assert cra is None and crb is None


@pytest.mark.parametrize('seed,n_classes', [(0, 1), (5, 3), (9, 5)])
def test_jax_vmap_matches_reference_multi_class(seed, n_classes):
    inputs = _make_inputs(seed, L=15)
    model = _multi_class_model(seed, n_classes=n_classes)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_jax_vmap(inputs, model)
    fa, ra, pa, ca, cra = a
    fb, rb, pb, cb, crb = b
    np.testing.assert_allclose(fa, fb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ra, rb, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(pa, pb)
    np.testing.assert_allclose(ca, cb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(cra, crb, atol=1e-10, rtol=1e-10)


def test_jax_vmap_all_present_columns():
    tree = parse_newick('((A:0.1,B:0.2):0.15,(C:0.3,D:0.4):0.2);')
    L = 8
    rng = np.random.RandomState(42)
    leaf_seqs = {
        name: rng.randint(0, 20, L).astype(np.int32)
        for name in ['A', 'B', 'C', 'D']
    }
    inputs = build_inputs(tree, leaf_seqs)
    model = _three_domain_model(seed=42)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_jax_vmap(inputs, model)
    np.testing.assert_allclose(a[0], b[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(a[2], b[2])


def test_jax_vmap_some_columns_all_absent():
    tree = parse_newick('((A:0.1,B:0.2):0.15,C:0.3);')
    L = 6
    leaf_seqs = {
        'A': np.array([0, -1, 1, -1, 2, -1], dtype=np.int32),
        'B': np.array([3, -1, 4, -1, 5, -1], dtype=np.int32),
        'C': np.array([0, -1, 1, -1, 2, -1], dtype=np.int32),
    }
    inputs = build_inputs(tree, leaf_seqs)
    model = _three_domain_model(seed=42)
    a = _precompute_felsenstein_np(inputs, model)
    b = _precompute_felsenstein_jax_vmap(inputs, model)
    np.testing.assert_allclose(a[0], b[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(a[2], b[2])

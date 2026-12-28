"""End-to-end tests for MixDom2 per-class inference plumbing.

Verifies that per-fragment site-class data from MixDom2 (Annabel-style)
checkpoints flows from disk through ``load_params`` →
``PartitionReconModel.from_mixdom_params`` → composite-beam emission
tables, without any silent fallback to a class-marginal degraded model.

The key checkpoint file ``pfam/annabel_gtr3_imported.npz`` carries 108
per-fragment classes (D=3 domains, F=3 fragments, S=3 site classes,
R=4 rate multipliers in the Annabel hierarchy → 108 flat global
classes). When this checkpoint is loaded, we expect:

1. ``load_params`` to return ``n_classes = 108``.
2. ``PartitionReconModel.from_mixdom_params`` to populate ``class_Q``,
   ``class_pi``, ``class_dist`` with the right shapes.
3. The composite-beam class-aware emission table to differ from the
   class-marginal table (i.e. the 108 classes encode real structure
   that the marginalised version smears away).
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import numpy as np
import pytest

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from tkfmixdom.jax.distill.maraschino import load_params
from tkfmixdom.jax.tree.partition_recon import PartitionReconModel
from tkfmixdom.jax.tree.composite_beam import (
    _precompute_all_emit_rows,
)
from tkfmixdom.jax.tree.composite_beam_jax import (
    _precompute_all_emit_rows_jax,
    _precompute_all_emit_rows_jax_class,
)
from tkfmixdom.jax.dp.hmm import M, I, D, S, E


# Anchor the checkpoint path relative to the python/ root.
_PYTHON_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
_ANNABEL_PATH = os.path.join(_PYTHON_ROOT, 'pfam', 'annabel_gtr3_imported.npz')


def _annabel_available():
    return os.path.exists(_ANNABEL_PATH)


@pytest.mark.skipif(not _annabel_available(),
                    reason='annabel_gtr3_imported.npz not present')
def test_load_params_preserves_class_data():
    """load_params must surface the MixDom2 per-fragment class data."""
    params, n_dom, n_classes = load_params(_ANNABEL_PATH)

    # Annabel GTR_3dom_3frag_3site → 3 domains, 108 classes.
    assert n_dom == 3
    assert n_classes == 108, (
        f'expected n_classes=108 from Annabel hierarchy, got {n_classes} '
        '(class data was silently dropped by convert_bw_checkpoint)')

    # All three class arrays are present and have the expected shapes.
    for key in ('class_pi', 'class_S_exch', 'class_dist',
                'n_classes_per_frag'):
        assert key in params, f'load_params should expose {key}'

    class_pi = np.asarray(params['class_pi'])
    class_S = np.asarray(params['class_S_exch'])
    class_dist = np.asarray(params['class_dist'])

    assert class_pi.shape == (108, 20)
    assert class_S.shape == (108, 20, 20)
    assert class_dist.shape == (3, 3, 108)

    # class_pi normalised to sum 1 over the alphabet axis.
    np.testing.assert_allclose(class_pi.sum(axis=-1),
                               np.ones(108), atol=1e-10)
    # class_dist normalised to sum 1 over class axis.
    np.testing.assert_allclose(class_dist.sum(axis=-1),
                               np.ones((3, 3)), atol=1e-6)
    # class_S symmetric with zero diagonal.
    diag = np.einsum('caa->ca', class_S)
    np.testing.assert_allclose(diag, np.zeros((108, 20)), atol=1e-12)
    np.testing.assert_allclose(class_S, class_S.transpose(0, 2, 1),
                               atol=1e-12)


@pytest.mark.skipif(not _annabel_available(),
                    reason='annabel_gtr3_imported.npz not present')
def test_partition_recon_model_consumes_class_data():
    """PartitionReconModel.from_mixdom_params populates the class slots."""
    params, n_dom, n_classes = load_params(_ANNABEL_PATH)
    model = PartitionReconModel.from_mixdom_params(params)

    assert model.n_dom == 3
    assert model.n_frag == 3
    assert model.n_class == 108, (
        f'partition-recon model n_class={model.n_class}, expected 108. '
        'class_dist was not populated end-to-end.')
    assert model.A == 20

    assert model.class_Q is not None
    assert model.class_pi is not None
    assert model.class_dist is not None

    assert np.asarray(model.class_Q).shape == (108, 20, 20)
    assert np.asarray(model.class_pi).shape == (108, 20)
    assert np.asarray(model.class_dist).shape == (3, 3, 108)

    # Each per-class rate matrix has zero row sums (well-formed CTMC).
    cQ = np.asarray(model.class_Q)
    row_sums = cQ.sum(axis=-1)
    np.testing.assert_allclose(row_sums, np.zeros((108, 20)), atol=1e-10)

    # Each per-class equilibrium pi satisfies pi @ Q = 0.
    cpi = np.asarray(model.class_pi)
    for c in range(108):
        residual = cpi[c] @ cQ[c]
        np.testing.assert_allclose(residual, np.zeros(20), atol=1e-10)


def _build_synthetic_class_setup(seed=42):
    """Build a tiny MixDom2-shaped problem with arbitrary class data."""
    rng = np.random.default_rng(seed)
    A_size = 4
    n_dom, n_frag = 1, 2
    ns = 2 + 5 * n_dom * n_frag

    # MixDom2 state layout: state_types[2:] = tile(repeat([M,I,D,I,D], F), N).
    state_types = np.zeros(ns, dtype=np.int32)
    state_types[0] = S
    state_types[1] = E
    body_pattern = np.array([M, I, D, I, D], dtype=np.int32)
    body = np.tile(np.repeat(body_pattern, n_frag), n_dom)
    state_types[2:] = body

    C = 3
    class_pis = rng.dirichlet(np.ones(A_size), size=C)
    class_subs = np.stack([rng.dirichlet(np.ones(A_size), size=A_size)
                           for _ in range(C)])
    class_dist = rng.dirichlet(np.ones(C), size=(n_dom, n_frag))
    desc = np.array([0, 1, 2], dtype=np.int32)

    dom_idx = np.zeros(ns, dtype=np.int32)
    frag_idx = np.zeros(ns, dtype=np.int32)
    for s_idx in range(2, ns):
        body_i = s_idx - 2
        dom_idx[s_idx] = body_i // (5 * n_frag)
        frag_idx[s_idx] = (body_i % (5 * n_frag)) % n_frag

    return dict(
        A_size=A_size, n_dom=n_dom, n_frag=n_frag, ns=ns,
        state_types=state_types,
        class_pis=class_pis, class_subs=class_subs, class_dist=class_dist,
        desc=desc, dom_idx=dom_idx, frag_idx=frag_idx,
    )


def test_class_aware_jax_matches_numpy():
    """JAX class-aware emission table matches the numpy reference exactly."""
    setup = _build_synthetic_class_setup()
    A_size = setup['A_size']
    L_desc = len(setup['desc'])
    L_pad = L_desc

    class_log_subs = jnp.log(jnp.maximum(setup['class_subs'], 1e-300))
    class_log_pis = jnp.log(jnp.maximum(setup['class_pis'], 1e-300))
    class_log_dist = jnp.where(
        jnp.asarray(setup['class_dist']) > 0,
        jnp.log(jnp.maximum(jnp.asarray(setup['class_dist']), 1e-300)),
        -1e30,
    )

    emit_jax = _precompute_all_emit_rows_jax_class(
        jnp.asarray(setup['desc']), setup['state_types'],
        jnp.asarray(setup['dom_idx']), jnp.asarray(setup['frag_idx']),
        class_log_subs, class_log_pis, class_log_dist,
        L_desc, L_pad, A_size,
    )

    emit_np = _precompute_all_emit_rows(
        setup['desc'], setup['state_types'], setup['dom_idx'],
        np.zeros((1, A_size, A_size)), np.zeros((1, A_size)),
        L_desc, A_size,
        class_log_subs=np.asarray(class_log_subs),
        class_log_pis=np.asarray(class_log_pis),
        class_dist=setup['class_dist'],
        frag_idx=setup['frag_idx'],
    )

    diff = np.max(np.abs(np.asarray(emit_jax) - emit_np))
    assert diff < 1e-12, (
        f'JAX class-aware emit differs from numpy reference by {diff:.2e}')


def test_class_aware_emission_differs_from_class_marginal():
    """Per-class plumbing must change the emissions for non-trivial mixtures.

    If the class-aware table coincides with the class-marginal one, the
    plumbing is silently degenerate and the partition recon would be
    running an effective MixDom1.
    """
    setup = _build_synthetic_class_setup()
    A_size = setup['A_size']
    n_dom, n_frag = setup['n_dom'], setup['n_frag']
    L_desc = len(setup['desc'])

    class_log_subs = np.log(np.maximum(setup['class_subs'], 1e-300))
    class_log_pis = np.log(np.maximum(setup['class_pis'], 1e-300))

    emit_class = _precompute_all_emit_rows(
        setup['desc'], setup['state_types'], setup['dom_idx'],
        np.zeros((n_dom, A_size, A_size)), np.zeros((n_dom, A_size)),
        L_desc, A_size,
        class_log_subs=class_log_subs,
        class_log_pis=class_log_pis,
        class_dist=setup['class_dist'],
        frag_idx=setup['frag_idx'],
    )

    # Build per-domain class-marginal pi and sub.
    weights_total = np.einsum(
        'df,dfc->dc',
        np.ones((n_dom, n_frag)) / n_frag,
        setup['class_dist'],
    )
    pi_marg = np.einsum('dc,ca->da', weights_total, setup['class_pis'])
    sub_marg = np.einsum('dc,cab->dab', weights_total, setup['class_subs'])
    log_subs_marg = np.log(np.maximum(sub_marg, 1e-300))
    log_pis_marg = np.log(np.maximum(pi_marg, 1e-300))

    emit_marg = _precompute_all_emit_rows(
        setup['desc'], setup['state_types'], setup['dom_idx'],
        log_subs_marg, log_pis_marg, L_desc, A_size,
    )

    diff = np.max(np.abs(emit_class[:, 1:, :] - emit_marg[:, 1:, :]))
    assert diff > 0.01, (
        f'Class-aware emission collapses to class-marginal (max diff '
        f'{diff:.4f}); the per-class plumbing is silently degenerate. '
        'See feedback_no_compromises.md.')


def test_partial_class_inputs_raise():
    """composite_beam_reconstruct{,_jax} must reject partial class inputs."""
    from tkfmixdom.jax.tree.composite_beam import composite_beam_reconstruct
    from tkfmixdom.jax.tree.composite_beam_jax import (
        composite_beam_reconstruct_jax,
    )

    # Minimal dummy args; these never run because the validation comes first.
    A_size = 4
    desc = [np.array([0, 1], dtype=np.int32)]
    dist = [0.1]
    log_chi = [np.zeros((5, 5))]
    st = [np.array([S, E, M, I, D], dtype=np.int32)]
    sm = [np.zeros((1, A_size, A_size))]
    pl = [np.zeros((1, A_size))]
    s_t = np.zeros((A_size, A_size))
    s_p = np.zeros(A_size)
    s_e = np.zeros(A_size)

    for fn in (composite_beam_reconstruct, composite_beam_reconstruct_jax):
        with pytest.raises(ValueError, match='per-class plumbing'):
            fn(desc, dist, log_chi, st, sm, pl, 1, 1, s_t, s_p, s_e,
               class_dist=np.zeros((1, 1, 2)))  # class_pi/sub missing


@pytest.mark.skipif(not _annabel_available(),
                    reason='annabel_gtr3_imported.npz not present')
def test_partition_recon_class_aware_differs_from_marginal_on_pfam():
    """End-to-end: class-aware partition-recon log_Z differs from marginal.

    Builds a tiny synthetic 4-column MSA on a 3-leaf tree and runs the
    JAX partition-recon with and without the class data. The two
    log-likelihoods MUST differ — otherwise the class data is being
    silently ignored downstream of from_mixdom_params.
    """
    import dataclasses
    from tkfmixdom.jax.util.io import parse_newick
    from tkfmixdom.jax.tree.tree_varanc import name_internal_nodes
    from tkfmixdom.jax.tree.partition_recon import build_inputs
    from tkfmixdom.jax.tree.partition_recon_jax import (
        partition_recon_forward_backward_jax,
    )

    params, _, _ = load_params(_ANNABEL_PATH)
    model_class = PartitionReconModel.from_mixdom_params(params)
    model_marg = dataclasses.replace(
        model_class, class_dist=None, class_Q=None, class_pi=None)

    tree = parse_newick('((A:0.1,B:0.1):0.1,C:0.2);')
    name_internal_nodes(tree)
    msa = {
        'A': np.array([0, 1, 2, 3], dtype=np.int32),
        'B': np.array([0, 1, 2, 3], dtype=np.int32),
        'C': np.array([0, 1, 2, 3], dtype=np.int32),
    }
    inputs = build_inputs(tree, msa)

    res_class = partition_recon_forward_backward_jax(inputs, model_class)
    res_marg = partition_recon_forward_backward_jax(inputs, model_marg)

    diff = abs(res_class.log_Z_forward - res_marg.log_Z_forward)
    assert diff > 0.01, (
        f'class-aware partition-recon log_Z = {res_class.log_Z_forward:.4f} '
        f'matches class-marginal log_Z = {res_marg.log_Z_forward:.4f} '
        f'(diff {diff:.6f}). The MixDom2 class structure is not '
        'reaching the JAX partition-recon emission code.')

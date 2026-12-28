"""Tests for MixDom/WFST progressive alignment.

Tests that the algebraic distillation and domain-mixture emission model
work correctly in the progressive alignment pipeline.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import os

from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.distill.maraschino import (
    load_params,
    precompute_mixdom,
    distill_mixdom,
    normalize_freqs_hmm as normalize_freqs,
    effective_pair_hmm,
    domain_substitution_matrices,
    build_rate_matrix,
    transition_probs,
    AA,
)
from tkfmixdom.jax.tree.progrec_felsenstein import (
    seq_to_profile,
    profile_emissions,
    profile_emissions_mixdom,
    effective_sub_matrix,
    compute_wfst_log_tensors,
    viterbi_profile_wfst,
    forward_profile_wfst,
    viterbi_profile,
    forward_profile,
)
from tkfmixdom.jax.util.io import parse_newick


# Path to allseed params
PARAMS_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'params', 'allseed_params.npz')
HAVE_PARAMS = os.path.exists(PARAMS_PATH)

skip_no_params = pytest.mark.skipif(
    not HAVE_PARAMS,
    reason="params/allseed_params.npz not available"
)


@pytest.fixture
def mixdom_model():
    """Load MixDom model from allseed_params.npz."""
    params, n_domains, n_classes = load_params(PARAMS_PATH)
    precomp = precompute_mixdom(params, n_classes)
    return {
        'params': params,
        'n_classes': n_classes,
        'precomp': precomp,
        'n_domains': n_domains,
    }


# ============================================================
# Distillation module tests
# ============================================================

@skip_no_params
def test_load_params():
    """Load params and check shapes."""
    params, n_dom, n_cls = load_params(PARAMS_PATH)
    assert n_dom == 20
    assert n_cls == 4
    assert params['v'].shape == (20,)
    assert params['pi'].shape == (20, 20)
    assert params['lam'].shape == (20,)
    # Domain weights sum to 1
    np.testing.assert_allclose(float(params['v'].sum()), 1.0, atol=1e-5)
    # Each pi_n sums to 1
    np.testing.assert_allclose(
        np.asarray(params['pi'].sum(axis=1)), np.ones(20), atol=1e-5)


@skip_no_params
def test_distill_mixdom_shapes(mixdom_model):
    """Distillation produces correct output shapes."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    dist = distill_mixdom(params, 0.5, n_cls, precomp)
    # Full-context shapes: M context (AA,AA), I context (AA,AA), D context (AA,AA)
    assert dist['f_MM'].shape == (AA, AA, AA, AA)
    assert dist['f_MI'].shape == (AA, AA, AA)
    assert dist['f_MD'].shape == (AA, AA, AA)
    assert dist['f_ME'].shape == (AA, AA)
    # Insert source must carry full (anc_pass, desc) context
    assert dist['f_IM'].shape == (AA, AA, AA, AA), \
        f"f_IM must be (AA,AA,AA,AA) with full context, got {dist['f_IM'].shape}"
    assert dist['f_II'].shape == (AA, AA, AA)
    assert dist['f_ID'].shape == (AA, AA, AA)
    assert dist['f_IE'].shape == (AA, AA)
    # Delete source must carry full (anc, desc_pass) context
    assert dist['f_DM'].shape == (AA, AA, AA, AA), \
        f"f_DM must be (AA,AA,AA,AA) with full context, got {dist['f_DM'].shape}"
    assert dist['f_DD'].shape == (AA, AA, AA)
    assert dist['f_DI'].shape == (AA, AA, AA)
    assert dist['f_DE'].shape == (AA, AA)
    # Start
    assert dist['f_SM'].shape == (AA, AA)
    assert dist['f_SI'].shape == (AA, AA)
    assert dist['f_SD'].shape == (AA, AA)
    assert dist['f_SE'].shape == ()
    assert dist['f_singlet'].shape == (AA, AA)
    assert dist['P_domains'].shape == (20, AA, AA)


@skip_no_params
def test_distill_mixdom_frequencies_positive(mixdom_model):
    """All adjacency frequencies should be non-negative."""
    params = mixdom_model['params']
    dist = distill_mixdom(params, 0.5, mixdom_model['n_classes'],
                          mixdom_model['precomp'])
    for key in ['f_MM', 'f_MI', 'f_MD', 'f_IM', 'f_II', 'f_ID',
                'f_DM', 'f_DD', 'f_DI', 'f_SM', 'f_SI', 'f_SD',
                'f_ME', 'f_IE', 'f_DE']:
        assert float(dist[key].min()) >= -1e-10, f"{key} has negative values"


@skip_no_params
def test_normalize_freqs_rows_sum_to_one(mixdom_model):
    """Normalized transition probabilities should sum to ~1."""
    params = mixdom_model['params']
    dist = distill_mixdom(params, 0.5, mixdom_model['n_classes'],
                          mixdom_model['precomp'])
    probs = normalize_freqs(dist)

    # Post-match row sums: p_mm + p_mi + p_md + p_me should be ~1
    # for each context (a, b)
    row_sum = (probs['p_mm'].sum(axis=(2, 3)) + probs['p_mi'].sum(axis=2) +
               probs['p_md'].sum(axis=2) + probs['p_me'])
    np.testing.assert_allclose(np.asarray(row_sum), np.ones((AA, AA)),
                               atol=1e-5)

    # Post-insert row sums: now indexed by (x, y)
    row_sum_I = (probs['p_im'].sum(axis=(2, 3)) + probs['p_ii'].sum(axis=2) +
                 probs['p_id'].sum(axis=2) + probs['p_ie'])
    np.testing.assert_allclose(np.asarray(row_sum_I), np.ones((AA, AA)), atol=1e-5)

    # Post-delete row sums: now indexed by (x, y)
    row_sum_D = (probs['p_dm'].sum(axis=(2, 3)) + probs['p_dd'].sum(axis=2) +
                 probs['p_di'].sum(axis=2) + probs['p_de'])
    np.testing.assert_allclose(np.asarray(row_sum_D), np.ones((AA, AA)), atol=1e-5)


@skip_no_params
def test_effective_pair_hmm_valid_trans(mixdom_model):
    """Effective transition matrix rows should sum to 1 (except E row)."""
    params = mixdom_model['params']
    eph = effective_pair_hmm(params, mixdom_model['n_classes'], 0.5,
                             mixdom_model['precomp'])
    trans = np.exp(np.asarray(eph['log_trans']))
    # Rows S, M, I, D should sum to 1
    for i in range(4):
        np.testing.assert_allclose(trans[i].sum(), 1.0, atol=1e-5,
                                   err_msg=f"Row {i} doesn't sum to 1")
    # E row should be all zeros
    assert trans[4].sum() < 1e-10


@skip_no_params
def test_effective_sub_matrix_row_sums(mixdom_model):
    """Effective substitution matrix rows should sum to ~1."""
    params = mixdom_model['params']
    P_doms = domain_substitution_matrices(
        params, mixdom_model['n_classes'], 0.3, mixdom_model['precomp'])
    P_eff, pi_mix = effective_sub_matrix(P_doms, params['pi'], params['v'])
    # Each row should sum to ~1
    row_sums = np.asarray(P_eff.sum(axis=1))
    np.testing.assert_allclose(row_sums, np.ones(AA), atol=1e-4)
    # pi_mix should sum to 1
    np.testing.assert_allclose(float(pi_mix.sum()), 1.0, atol=1e-5)


@skip_no_params
def test_domain_sub_matrices_at_t0(mixdom_model):
    """At t=0, substitution matrices should be near-identity."""
    params = mixdom_model['params']
    P_doms = domain_substitution_matrices(
        params, mixdom_model['n_classes'], 0.001, mixdom_model['precomp'])
    # Each P_n should be close to identity at small t
    for n in range(min(3, P_doms.shape[0])):
        diag = np.asarray(jnp.diag(P_doms[n]))
        assert diag.min() > 0.95, f"Domain {n} not near-identity at t=0.001"


# ============================================================
# Domain-mixture emission tests
# ============================================================

@skip_no_params
def test_mixdom_emissions_match_single_domain(mixdom_model):
    """With 1 domain at weight=1, mixdom emissions should match standard."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    # Use domain 0's model as reference
    n = 3  # pick a domain with decent weight
    pi_n = params['pi'][n]
    P_n_left = domain_substitution_matrices(params, n_cls, 0.3, precomp)[n]
    P_n_right = domain_substitution_matrices(params, n_cls, 0.2, precomp)[n]

    # Standard emissions with single domain
    seq_x = jnp.array([0, 5, 10, 15])
    seq_y = jnp.array([0, 5, 10])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)
    state_types = jnp.array([S, M, I, D, E])

    emit_std = profile_emissions(state_types, prof_x, prof_y,
                                 P_n_left, P_n_right, pi_n)

    # MixDom emissions with only domain n
    P_left_doms = P_n_left[None]   # (1, AA, AA)
    P_right_doms = P_n_right[None] # (1, AA, AA)
    pis_1 = pi_n[None]             # (1, AA)
    weights_1 = jnp.array([1.0])   # (1,)

    emit_mix = profile_emissions_mixdom(state_types, prof_x, prof_y,
                                        P_left_doms, P_right_doms,
                                        pis_1, weights_1)

    # Should be identical
    np.testing.assert_allclose(np.asarray(emit_std[1:, 1:, :]),
                               np.asarray(emit_mix[1:, 1:, :]),
                               atol=1e-5)


@skip_no_params
def test_mixdom_emissions_positive(mixdom_model):
    """Domain-mixture emissions should be positive (log > -inf)."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    P_left = domain_substitution_matrices(params, n_cls, 0.3, precomp)
    P_right = domain_substitution_matrices(params, n_cls, 0.2, precomp)

    seq_x = jnp.array([0, 5, 10, 15, 3, 7])
    seq_y = jnp.array([0, 5, 10, 15])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)
    state_types = jnp.array([S, M, I, D, E])

    emit = profile_emissions_mixdom(state_types, prof_x, prof_y,
                                    P_left, P_right,
                                    params['pi'], params['v'])

    # Match emissions at valid positions should be finite
    for i in range(1, 5):
        for j in range(1, 4):
            assert np.isfinite(float(emit[i, j, 1])), f"Match emit at ({i},{j}) not finite"


# ============================================================
# Progressive alignment with MixDom
# ============================================================

@skip_no_params
def test_mixdom_viterbi_two_identical(mixdom_model):
    """Viterbi with order-1 WFST on identical sequences should give all-match."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq = jnp.array([0, 5, 10, 15, 3])
    prof_x = seq_to_profile(seq, AA)
    prof_y = seq_to_profile(seq, AA)

    t_left, t_right = 0.1, 0.1
    t_total = t_left + t_right

    P_left = domain_substitution_matrices(params, n_cls, t_left, precomp)
    P_right = domain_substitution_matrices(params, n_cls, t_right, precomp)
    sub_left, _ = effective_sub_matrix(P_left, params['pi'], params['v'])
    sub_right, _ = effective_sub_matrix(P_right, params['pi'], params['v'])

    wfst = compute_wfst_log_tensors(params, n_cls, t_total, precomp)

    log_prob, path, parent_profile = viterbi_profile_wfst(
        wfst, prof_x, prof_y, sub_left, sub_right)

    # All emitting states should be M (identical sequences)
    emitting = [(i, j, st) for i, j, st in path if st in (M, I, D)]
    for i, j, st in emitting:
        assert st == M, f"Expected M at ({i},{j}), got {st}"
    assert len(emitting) == len(seq)
    assert log_prob > -np.inf



@skip_no_params
def test_mixdom_forward_ge_viterbi(mixdom_model):
    """Order-1 WFST Forward log-prob should be >= Viterbi log-prob."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq_x = jnp.array([0, 5, 10, 15])
    seq_y = jnp.array([0, 5, 3])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)

    t_total = 0.5
    P_left = domain_substitution_matrices(params, n_cls, 0.25, precomp)
    P_right = domain_substitution_matrices(params, n_cls, 0.25, precomp)
    sub_left, _ = effective_sub_matrix(P_left, params['pi'], params['v'])
    sub_right, _ = effective_sub_matrix(P_right, params['pi'], params['v'])

    wfst = compute_wfst_log_tensors(params, n_cls, t_total, precomp)

    vit_lp, _, _ = viterbi_profile_wfst(
        wfst, prof_x, prof_y, sub_left, sub_right)

    fwd_lp, _, _, _ = forward_profile_wfst(wfst, prof_x, prof_y)

    assert fwd_lp >= vit_lp - 1e-5, \
        f"Forward {fwd_lp:.4f} < Viterbi {vit_lp:.4f}"



@skip_no_params
def test_mixdom_emissions_differ_from_single_model(mixdom_model):
    """MixDom emissions should differ from single-model (JC69) emissions."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq_x = jnp.array([0, 5, 10, 15])
    seq_y = jnp.array([0, 5, 10])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)
    state_types = jnp.array([S, M, I, D, E])

    t = 0.3
    # MixDom emissions
    P_left = domain_substitution_matrices(params, n_cls, t, precomp)
    P_right = domain_substitution_matrices(params, n_cls, t, precomp)
    emit_mix = profile_emissions_mixdom(state_types, prof_x, prof_y,
                                        P_left, P_right,
                                        params['pi'], params['v'])

    # Single-model emissions (use effective sub matrix)
    sub_eff, pi_mix = effective_sub_matrix(P_left, params['pi'], params['v'])
    emit_single = profile_emissions(state_types, prof_x, prof_y,
                                    sub_eff, sub_eff, pi_mix)

    # They should be different (domain mixture is not the same as effective average)
    match_mix = np.asarray(emit_mix[1:, 1:, 1])  # M state
    match_single = np.asarray(emit_single[1:, 1:, 1])
    # At least some entries should differ
    max_diff = np.max(np.abs(match_mix - match_single))
    assert max_diff > 1e-4, \
        f"MixDom and single-model emissions too similar (max diff {max_diff})"


@skip_no_params
def test_distill_at_different_taus(mixdom_model):
    """Distillation at different taus should give different WFST tensors."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    wfst1 = compute_wfst_log_tensors(params, n_cls, 0.1, precomp)
    wfst2 = compute_wfst_log_tensors(params, n_cls, 1.0, precomp)

    # Longer time should give more insertions/deletions
    # Compare post-match insert probability (marginalized over contexts)
    p_mi_1 = np.exp(wfst1['log_p_mi']).sum(axis=2).mean()  # avg over contexts
    p_mi_2 = np.exp(wfst2['log_p_mi']).sum(axis=2).mean()
    p_md_1 = np.exp(wfst1['log_p_md']).sum(axis=2).mean()
    p_md_2 = np.exp(wfst2['log_p_md']).sum(axis=2).mean()

    assert p_mi_2 > p_mi_1 or p_md_2 > p_md_1, \
        "Longer tau should increase indel probability"


# ============================================================
# Order-1 WFST DP tests
# ============================================================

@skip_no_params
def test_wfst_tensors_shapes(mixdom_model):
    """WFST log transition tensors should have correct shapes."""
    wfst = compute_wfst_log_tensors(
        mixdom_model['params'], mixdom_model['n_classes'], 0.5,
        mixdom_model['precomp'])

    assert wfst['log_p_mm'].shape == (AA, AA, AA, AA)
    assert wfst['log_p_mi'].shape == (AA, AA, AA)
    assert wfst['log_p_md'].shape == (AA, AA, AA)
    assert wfst['log_p_me'].shape == (AA, AA)
    assert wfst['log_p_im'].shape == (AA, AA, AA, AA)
    assert wfst['log_p_ii'].shape == (AA, AA, AA)
    assert wfst['log_p_id'].shape == (AA, AA, AA)
    assert wfst['log_p_ie'].shape == (AA, AA)
    assert wfst['log_p_dm'].shape == (AA, AA, AA, AA)
    assert wfst['log_p_dd'].shape == (AA, AA, AA)
    assert wfst['log_p_di'].shape == (AA, AA, AA)
    assert wfst['log_p_de'].shape == (AA, AA)
    assert wfst['log_p_sm'].shape == (AA, AA)
    assert wfst['log_p_si'].shape == (AA, AA)
    assert wfst['log_p_sd'].shape == (AA, AA)
    assert isinstance(wfst['log_p_se'], float)


@skip_no_params
def test_wfst_viterbi_single_match(mixdom_model):
    """Order-1 WFST Viterbi on length-1 sequences should give single match."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq_x = jnp.array([5])
    seq_y = jnp.array([5])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)

    wfst = compute_wfst_log_tensors(params, n_cls, 0.2, precomp)
    sub = np.eye(AA)

    log_prob, path, parent_profile = viterbi_profile_wfst(
        wfst, prof_x, prof_y, sub, sub)

    emitting = [(i, j, st) for i, j, st in path if st in (M, I, D)]
    assert len(emitting) == 1
    assert emitting[0] == (1, 1, M)
    assert log_prob > -1000
    assert parent_profile.shape[0] == 1


@skip_no_params
def test_wfst_context_dependence(mixdom_model):
    """Order-1 WFST should produce different scores than order-0 for same seqs."""
    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq_x = jnp.array([0, 5, 10, 15])
    seq_y = jnp.array([0, 5, 3])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)

    t_total = 0.5
    P_left = domain_substitution_matrices(params, n_cls, 0.25, precomp)
    P_right = domain_substitution_matrices(params, n_cls, 0.25, precomp)
    sub_left, _ = effective_sub_matrix(P_left, params['pi'], params['v'])
    sub_right, _ = effective_sub_matrix(P_right, params['pi'], params['v'])
    pi_mix = jnp.sum(params['v'][:, None] * params['pi'], axis=0)

    # Order-1 WFST
    wfst = compute_wfst_log_tensors(params, n_cls, t_total, precomp)
    wfst_lp, _, _ = viterbi_profile_wfst(
        wfst, prof_x, prof_y, sub_left, sub_right)

    # Order-0 (emission-marginalized)
    eph = effective_pair_hmm(params, n_cls, t_total, precomp)
    log_trans = eph['log_trans']
    state_types = jnp.array([S, M, I, D, E])
    emit = profile_emissions_mixdom(state_types, prof_x, prof_y,
                                    P_left, P_right,
                                    params['pi'], params['v'])
    o0_lp, _, _ = viterbi_profile(
        log_trans, state_types, prof_x, prof_y,
        sub_left, sub_right, pi_mix, emit_override=emit)

    # Both should give finite scores
    assert np.isfinite(wfst_lp), f"WFST score not finite: {wfst_lp}"
    assert np.isfinite(o0_lp), f"Order-0 score not finite: {o0_lp}"

    # Scores should differ (order-1 captures context that order-0 marginalizes)
    assert abs(wfst_lp - o0_lp) > 1e-6, \
        f"Order-1 and order-0 scores identical: {wfst_lp} vs {o0_lp}"


@skip_no_params
def test_wfst_forward_sampling_paths(mixdom_model):
    """WFST Forward + sampling should produce valid alignment paths."""
    import jax.random as jr

    params = mixdom_model['params']
    n_cls = mixdom_model['n_classes']
    precomp = mixdom_model['precomp']

    seq_x = jnp.array([0, 5, 10])
    seq_y = jnp.array([0, 5])
    prof_x = seq_to_profile(seq_x, AA)
    prof_y = seq_to_profile(seq_y, AA)

    wfst = compute_wfst_log_tensors(params, n_cls, 0.3, precomp)
    from tkfmixdom.jax.tree.progrec_felsenstein import (
        forward_profile_wfst, sample_traceback_profile_wfst)

    fwd_lp, F_M, F_I, F_D = forward_profile_wfst(wfst, prof_x, prof_y)
    assert np.isfinite(fwd_lp)

    rng = jr.PRNGKey(42)
    for k in range(5):
        rng, subkey = jr.split(rng)
        path = sample_traceback_profile_wfst(
            F_M, F_I, F_D, wfst, 3, 2, subkey)
        # Path should start at S and consume all positions
        assert path[0] == (0, 0, S)
        # Count consumed positions
        xi, yj = 0, 0
        for i, j, st in path:
            if st == M:
                xi = max(xi, i)
                yj = max(yj, j)
            elif st == I:
                yj = max(yj, j)
            elif st == D:
                xi = max(xi, i)
        assert xi == 3, f"Path doesn't consume all x positions: {xi}"
        assert yj == 2, f"Path doesn't consume all y positions: {yj}"

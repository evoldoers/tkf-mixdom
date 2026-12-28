"""Phase 6 smoke tests: --fb-scan-mode CLI flag + _resolve_fb_scan_mode
heuristic + cross-mode equivalence pin.

The 1D forward-backward has two implementations:
  - associative: jax.lax.associative_scan, O(log L) depth, O(L·n²) memory
  - sequential:  jax.lax.scan,             O(L) depth,   O(L·n + n²) memory

The user picks via `--fb-scan-mode {associative, sequential, auto}`,
and `_resolve_fb_scan_mode(args, n_states, padded_L_max)` decides for
`auto`. Production call sites
(`_process_pairs_batched`, val-eval, Adam E-step) pass the resolved
mode into `_get_batched_*_jit(scan_mode=...)`.

Cross-mode equivalence is the regression check: at any (params, pair),
both modes must produce identical (log_prob, posteriors,
expected_trans) up to fp64 rtol=1e-9.
"""
import types
import numpy as np
import jax
import jax.numpy as jnp
import pytest


def _make_args(fb_scan_mode='auto'):
    """Stand-in argparse Namespace for tests."""
    return types.SimpleNamespace(fb_scan_mode=fb_scan_mode)


def test_resolve_explicit_associative():
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('associative')
    # Even at huge n_states · L, explicit user choice wins.
    assert _resolve_fb_scan_mode(args, n_states=100, padded_L_max=10000) == 'associative'


def test_resolve_explicit_sequential():
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('sequential')
    # Even at tiny n_states · L, explicit user choice wins.
    assert _resolve_fb_scan_mode(args, n_states=5, padded_L_max=64) == 'sequential'


def test_resolve_auto_small_picks_associative():
    """TKF91-scale (ns=5, L=1024 → 5*1024 ≈ 5k < 16k threshold) →
    associative."""
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('auto')
    assert _resolve_fb_scan_mode(args, n_states=5, padded_L_max=1024) == 'associative'


def test_resolve_auto_large_picks_sequential():
    """d3f3-scale (ns=47, L=1024 → 47*1024 ≈ 48k ≥ 16k threshold) →
    sequential."""
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('auto')
    assert _resolve_fb_scan_mode(args, n_states=47, padded_L_max=1024) == 'sequential'


def test_resolve_auto_default_padded_L():
    """When padded_L_max is None, falls back to L=1024 default. Boundary
    check at ns=16: 16*1024 = 16384 → exactly at threshold (sequential).
    """
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('auto')
    assert _resolve_fb_scan_mode(args, n_states=16) == 'sequential'
    assert _resolve_fb_scan_mode(args, n_states=15) == 'associative'


def test_resolve_unknown_mode_errors():
    from tkfmixdom.scripts.train_pfam import _resolve_fb_scan_mode
    args = _make_args('quantum')
    with pytest.raises(ValueError, match='Unknown fb_scan_mode'):
        _resolve_fb_scan_mode(args, n_states=5)


def test_associative_and_sequential_FB_match():
    """Cross-mode equivalence pin: at any (chi, emit, real_L), both
    modes must produce identical (log_prob, posteriors,
    expected_trans). This is the regression check that protects
    against a future divergence between the two scan implementations.
    """
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF

    rng = np.random.RandomState(11)
    n_states = 5
    padded_L = 32
    real_L = 16
    log_chi = jnp.asarray(rng.standard_normal((n_states, n_states)) * 0.5)
    log_emit = jnp.asarray(rng.standard_normal((padded_L, n_states)) * 0.5)
    is_pad = jnp.arange(padded_L) >= real_L
    log_emit = jnp.where(is_pad[:, None], NEG_INF, log_emit)

    out_assoc = forward_backward_1d_padded(
        log_chi, log_emit, seq_length=real_L, scan_mode='associative')
    out_seq = forward_backward_1d_padded(
        log_chi, log_emit, seq_length=real_L, scan_mode='sequential')

    np.testing.assert_allclose(
        np.asarray(out_assoc[0]), np.asarray(out_seq[0]),
        rtol=1e-9, atol=1e-12,
        err_msg="log_prob diverges between associative and sequential")
    np.testing.assert_allclose(
        np.asarray(out_assoc[1]), np.asarray(out_seq[1]),
        rtol=1e-9, atol=1e-9,
        err_msg="posteriors diverge between associative and sequential")
    np.testing.assert_allclose(
        np.asarray(out_assoc[2]), np.asarray(out_seq[2]),
        rtol=1e-9, atol=1e-9,
        err_msg="expected_trans diverges between associative and sequential")

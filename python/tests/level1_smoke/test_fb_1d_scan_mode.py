"""Cross-check the new sequential-scan FB path
(`forward_backward_1d_padded(..., scan_mode='sequential')`) against the
default associative path. Both must produce numerically identical
log_prob, posteriors, and expected_trans on the same inputs — the
sequential path is purely a memory/depth trade-off, not a different
algorithm.

Without this test, the long-sequence GPU-budget escape hatch could
silently produce slightly different gradients than the associative
path, which would create a hard-to-diagnose drift between training
runs that opt-in to it and runs that don't.
"""
import jax
import jax.numpy as jnp
import numpy as np


def _make_fb_inputs(L=24, n_states=12, seed=11):
    rng = np.random.RandomState(seed)
    log_trans = rng.normal(size=(n_states, n_states)).astype(np.float64)
    # Ensure init_state=0 only emits to states ≥ 1 (not S/E loops); E is
    # final, so no outgoing.
    log_trans[1, 0] = -1e30
    log_emit = rng.normal(size=(L, n_states)).astype(np.float64)
    return jnp.asarray(log_trans), jnp.asarray(log_emit)


def _all_close(a, b, rtol=1e-11, atol=1e-12):
    """Tight tolerance: the two scan modes are algebraically equivalent;
    only fp64 reorder noise should distinguish them. If this assertion
    fails, do NOT loosen — it indicates a bug in one of the paths.

    The inputs are fp64 because fp32 cannot support a tolerance tight enough to
    be worth testing: exp(alpha + beta - log_prob) loses about 1e-5 at L=24.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    return np.allclose(a, b, rtol=rtol, atol=atol)


def test_scan_mode_sequential_matches_associative_full_pass():
    """log_prob, posteriors, expected_trans must agree across modes."""
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded

    L = 24
    n = 12
    log_trans, log_emit = _make_fb_inputs(L=L, n_states=n)

    seq_length = L
    lp_a, post_a, et_a = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=seq_length,
        init_state=0, final_state=1, scan_mode='associative')

    lp_s, post_s, et_s = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=seq_length,
        init_state=0, final_state=1, scan_mode='sequential')

    assert _all_close(lp_a, lp_s), \
        f"log_prob mismatch: assoc={float(lp_a)} seq={float(lp_s)}"
    assert _all_close(post_a, post_s), \
        "posteriors mismatch between modes"
    assert _all_close(et_a, et_s), \
        "expected_trans mismatch between modes"


def test_scan_mode_sequential_matches_associative_with_padding():
    """seq_length < padded_L: scan_mode flag must respect padding."""
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded, NEG_INF

    L_real = 14
    L_pad = 24
    n = 8
    log_trans, log_emit_full = _make_fb_inputs(L=L_pad, n_states=n)
    # Force padded-position emissions to NEG_INF (standard convention).
    log_emit = log_emit_full.at[L_real:].set(NEG_INF)

    lp_a, post_a, et_a = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=L_real,
        init_state=0, final_state=1, scan_mode='associative')

    lp_s, post_s, et_s = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=L_real,
        init_state=0, final_state=1, scan_mode='sequential')

    assert _all_close(lp_a, lp_s), \
        f"log_prob mismatch with padding: assoc={float(lp_a)} seq={float(lp_s)}"
    assert _all_close(post_a, post_s), \
        "posteriors mismatch with padding"
    assert _all_close(et_a, et_s), \
        "expected_trans mismatch with padding"


def test_scan_mode_sequential_forward_only():
    """forward_only=True under scan_mode='sequential' must return the
    same scalar log_prob as the associative forward_only path."""
    from tkfmixdom.jax.dp.hmm import forward_backward_1d_padded

    L = 16
    n = 10
    log_trans, log_emit = _make_fb_inputs(L=L, n_states=n)

    lp_a = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=L,
        init_state=0, final_state=1,
        forward_only=True, scan_mode='associative')

    lp_s = forward_backward_1d_padded(
        log_trans, log_emit, seq_length=L,
        init_state=0, final_state=1,
        forward_only=True, scan_mode='sequential')

    assert _all_close(lp_a, lp_s), \
        f"forward-only log_prob mismatch: assoc={float(lp_a)} seq={float(lp_s)}"

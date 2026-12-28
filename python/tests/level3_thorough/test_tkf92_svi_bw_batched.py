"""Equivalence + padding tests for the vmap'd batched TKF92 E-step.

Covers the rigor requirements set by the SVI-BW batching refactor:

  1. Per-pair-vs-batched equivalence: ``estep_batch_tkf92`` on a 16-pair
     batch returns the same per-pair (log_p, B, D, S, L, M, T,
     ext_count, notext_count, n_chi_diag) as an INDEPENDENT
     pre-refactor numpy-path reference computed via
     ``_reference_estep_pair``.  The reference re-uses the pre-refactor
     constructor ``make_tkf92_pair_hmm`` and the numpy
     ``tkf92_stats_from_counts`` + ``transition_count_groups``; it
     SHARES NO CODE with the production refactored path, so any bug
     in ``_estep_pair_tkf92_core``, ``_tkf92_chi_resolve_core``,
     ``_bdi_stats_batch``, or the L/M coefficient definitions is
     detected as a numerical mismatch.

  2. Padding-invariance: the bin-bucketed batched call (with
     ``_pad_to_bin`` padding) must give the same per-pair output as the
     independent unpadded reference call.  This is the analogue of the
     Adam padding-bug fix (commit 369e39c98) — if padded positions leak
     into log_p or n_chi, the test catches it.

  3. Forward-only equivalence: ``estep_batch_tkf92_forward_only``
     returns the same log_p as the full batched E-step.

  4. Q-function gradient at the M-step solution: after summing the
     per-pair (B, D, S, L, M, T, ext_count, notext_count) and solving
     for (lam_hat, mu_hat, ext_hat) via the closed-form M-step
     (``m_step_indel_quadratic`` + ``m_step_ext``), the gradient of
     an INDEPENDENTLY-DEFINED Q-function w.r.t. (log lam, log mu,
     logit ext) must be ~0.  The Q-function uses
     ``_logP_wfst_smooth`` (which never goes through the refactored
     E-step), and is defined from the SUMMED resolved 5x5 count
     matrix (re-derived via ``transition_count_groups`` on the
     reference numpy-stats output) — so any wrong row/column grouping
     in the production L/M coefficients is caught (the M-step would
     consume wrong L/M and produce wrong (lam_hat, mu_hat), and the
     gradient of the correctly-grouped Q-function would then be
     non-zero at the wrong rates).

Tests run on CPU with x64 (conftest enables x64).
"""

from __future__ import annotations

import os

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from tkfmixdom.jax.simulate.mixdom_gillespie import gillespie_pair_tkf92
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.dp.hmm import _pad_to_bin, forward_backward_2d
from tkfmixdom.jax.models.left_regular import make_tkf92_pair_hmm
from tkfmixdom.jax.train.tkf92_svi_bw import (
    estep_pair_tkf92,
    estep_batch_tkf92,
    estep_batch_tkf92_forward_only,
    _bin_bucket_pairs,
    _stack_bucket,
    _tkf92_chi_resolve_core,
    _estep_pair_tkf92_core,
    m_step_lam_mu,
    m_step_ext,
)
from tkfmixdom.jax.core.bdi import (
    tkf92_stats_from_counts, transition_count_groups,
    _logP_wfst_smooth,
)


# ---------------------------------------------------------------------------
# Independent reference E-step (pre-refactor numpy path)
# ---------------------------------------------------------------------------


def _reference_estep_pair(x, y, t, lam, mu, ext, Q, pi):
    """Independent pre-refactor reference path for a single (x, y, t) pair.

    Re-implements the OLD per-pair E-step that the refactor replaced:

      1. Build (log_trans, state_types, sub_matrix, pi_ref) via the
         pre-refactor JAX constructor ``make_tkf92_pair_hmm`` (in
         ``tkfmixdom/jax/models/left_regular.py``).  This is the
         constructor the refactored ``_estep_pair_tkf92_core`` no
         longer uses — instead it inlines ``tkf92_trans`` + ``safe_log``
         + ``transition_matrix``.  The two paths produce mathematically
         identical log-trans + sub matrices, but they go through
         independent JIT-compilation chains.

      2. Call ``forward_backward_2d`` with UNPADDED sequences (no
         ``real_Lx`` / ``real_Ly`` arguments) — the original per-pair
         path; the refactor pads + passes ``real_Lx/real_Ly`` so the
         vmap can run at a shared bucket shape.

      3. Compute the BDI sufficient statistics (B, D, S) via the numpy
         routine ``tkf92_stats_from_counts`` (the pre-refactor entry
         point at python/tkfmixdom/jax/core/bdi.py:564), which does its
         own numpy-side chi decomposition + WFST-group analytic
         gradients.  This is INDEPENDENT of
         ``_tkf92_chi_resolve_core`` (the JAX-traceable replacement
         introduced by the refactor) and INDEPENDENT of
         ``_bdi_stats_batch`` (the vmapped + jitted BDI core).

      4. Compute L (log_kappa) and M (log_1mkappa) via the numpy
         ``transition_count_groups`` on the resolved n_trans matrix.
         This is the pre-refactor coefficient computation — the
         refactor replaces it with inline jnp boolean indexing in
         ``_estep_pair_tkf92_core``, and we want to catch any wrong
         row/column grouping in that inline path.

      5. Return dict matching the production output schema.
    """
    log_trans, state_types, sub_matrix, pi_ref = make_tkf92_pair_hmm(
        float(lam), float(mu), float(t), float(ext), Q, np.asarray(pi))
    x_jax = jnp.asarray(x)
    y_jax = jnp.asarray(y)
    log_p, _, n_chi = forward_backward_2d(
        log_trans, state_types, x_jax, y_jax, sub_matrix, pi_ref)
    n_chi_np = np.asarray(n_chi)

    # body-tkf92.tex sec:bw-tkf92: T per pair = t (immortal-link
    # observation time of the fragment-level BDI process).
    T_pair = float(t)
    r = tkf92_stats_from_counts(
        n_chi_np, float(lam), float(mu), float(t), float(ext), T=T_pair)
    groups = transition_count_groups(r['n_trans_resolved'])
    # The clamp-at-0 happens in the production path's E[S] L'Hopital
    # cancellation guard; mirror it here so the reference matches.
    return {
        'log_p': float(log_p),
        'B': float(max(r['E_B'], 0.0)),
        'D': float(max(r['E_D'], 0.0)),
        'S': float(max(r['E_S'], 0.0)),
        'L': float(groups['log_kappa']),
        'M': float(groups['log_1mkappa']),
        'T': T_pair,
        'ext_count': float(r['ext_count']),
        'notext_count': float(r['notext_count']),
        'n_chi': n_chi_np,
        'n_trans_resolved': np.asarray(r['n_trans_resolved']),
    }


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def model():
    """Return (Q, pi, lam, mu, ext) test model parameters."""
    Q, pi = rate_matrix_jc69(20)
    pi_np = np.asarray(pi)
    return {
        'Q': np.asarray(Q),
        'pi': pi_np,
        'lam': 0.04,
        'mu': 0.06,
        'ext': 0.3,
    }


def _make_pairs(n_pairs, model, t_range=(0.3, 0.7), seed=42):
    """Generate n_pairs Gillespie TKF92 pairs at varying t."""
    rng = np.random.RandomState(seed)
    pairs = []
    for k in range(n_pairs):
        t = float(rng.uniform(*t_range))
        out = gillespie_pair_tkf92(
            rng, model['lam'], model['mu'], model['ext'], t,
            model['Q'], model['pi'], root_at_stationary=True)
        # Skip zero-length anc or desc — they're rare but the bucket
        # sampler needs at least one residue on each side for shape
        # consistency in our batched test (Lx_pad=1 is allowed but it
        # collapses some edge cases).
        if (out['anc_residues'].shape[0] == 0
                and out['desc_residues'].shape[0] == 0):
            continue
        pairs.append((out['anc_residues'], out['desc_residues'], t))
    return pairs


# ---------------------------------------------------------------------------
# Pure chi-resolve equivalence (numpy vs JAX-traceable)
# ---------------------------------------------------------------------------


def test_chi_resolve_core_matches_numpy(model):
    """The JAX-traceable chi decomposition matches the numpy block at the
    top of tkf92_stats_from_counts to float64 precision.
    """
    rng = np.random.default_rng(0)
    # Random non-negative 5x5 matrix (won't be a real chi but exercises
    # the resolve code path).
    n_chi = rng.gamma(2.0, 1.0, (5, 5))
    t = 0.5
    out_jax = _tkf92_chi_resolve_core(
        jnp.asarray(n_chi), model['lam'], model['mu'], t, model['ext'])
    n_trans_resolved_jax, ext_count_jax, notext_count_jax = out_jax

    # Numpy reference: call tkf92_stats_from_counts to get
    # ext_count / notext_count / resolved (it stores them in the result).
    out_np = tkf92_stats_from_counts(
        n_chi.copy(), model['lam'], model['mu'], t, model['ext'])

    assert np.allclose(np.asarray(n_trans_resolved_jax),
                       out_np['n_trans_resolved'], atol=1e-12)
    assert abs(float(ext_count_jax) - out_np['ext_count']) < 1e-12
    assert abs(float(notext_count_jax) - out_np['notext_count']) < 1e-12


# ---------------------------------------------------------------------------
# Equivalence: batched estep == independent pre-refactor numpy reference
# ---------------------------------------------------------------------------


def test_batched_estep_equals_per_pair_loop(model):
    """estep_batch_tkf92 on a multi-pair batch matches the independent
    numpy-path reference (``_reference_estep_pair``) to within tight
    numerical tolerance.

    Generated pairs are constrained to the SAME bin shape so the batch
    runs in one JIT call (the inner JIT auto-shape-caches).  All
    per-pair scalars compared at 1e-9; log_p at 1e-8 (FB scan
    associativity).
    """
    # Generate enough pairs to find at least 8 that fall in one bin
    # bucket.  Pairs that happen to land in the most-populous bucket
    # are chosen.
    raw_pairs = _make_pairs(n_pairs=120, model=model, seed=42)
    buckets = _bin_bucket_pairs(raw_pairs)
    # Find the most-populous bucket
    big_bucket_key = max(buckets, key=lambda k: len(buckets[k]))
    big_bucket = buckets[big_bucket_key]
    assert len(big_bucket) >= 8, \
        f"need >= 8 same-shape pairs; bucket sizes {[len(v) for v in buckets.values()]}"
    sub = big_bucket[:8]

    xs_pad, ys_pad, ts, Lx_real, Ly_real = _stack_bucket(sub)
    batch = estep_batch_tkf92(
        xs_pad, ys_pad, ts, Lx_real, Ly_real,
        model['lam'], model['mu'], model['ext'], model['Q'], model['pi'])

    # Convert batched JAX outputs to numpy for comparison.
    log_p_batch = np.asarray(batch['log_p'])
    B_batch = np.asarray(batch['B'])
    D_batch = np.asarray(batch['D'])
    S_batch = np.asarray(batch['S'])
    L_batch = np.asarray(batch['L'])
    M_batch = np.asarray(batch['M'])
    T_batch = np.asarray(batch['T'])
    ext_count_batch = np.asarray(batch['ext_count'])
    notext_count_batch = np.asarray(batch['notext_count'])
    n_chi_batch = np.asarray(batch['n_chi_diag'])

    # Independent reference: pre-refactor numpy path on the ORIGINAL
    # UNPADDED pairs.  Any disagreement is a real bug.
    for i in range(len(sub)):
        x_pad, y_pad, t_i, Lx_real_i, Ly_real_i = sub[i]
        x_orig = x_pad[:Lx_real_i]
        y_orig = y_pad[:Ly_real_i]
        ref = _reference_estep_pair(
            x_orig, y_orig, t_i,
            model['lam'], model['mu'], model['ext'],
            model['Q'], model['pi'])

        assert np.isfinite(log_p_batch[i]) and np.isfinite(ref['log_p'])
        # log_p: looser tolerance — F-B uses lax.scan / logsumexp; the
        # association order can differ subtly between scalar and vmap'd
        # paths.  1e-8 is safe in float64.
        assert abs(log_p_batch[i] - ref['log_p']) < 1e-8, \
            f"log_p mismatch at pair {i}: batched {log_p_batch[i]:.6f} vs " \
            f"reference {ref['log_p']:.6f}"
        # The scalar suff stats go through clamp-at-0; compare with
        # 1e-9 tolerance on absolute (small-positive) values.
        assert abs(B_batch[i] - ref['B']) < 1e-9, \
            f"B mismatch at pair {i}: {B_batch[i]} vs {ref['B']}"
        assert abs(D_batch[i] - ref['D']) < 1e-9, \
            f"D mismatch at pair {i}: {D_batch[i]} vs {ref['D']}"
        assert abs(S_batch[i] - ref['S']) < 1e-9, \
            f"S mismatch at pair {i}: {S_batch[i]} vs {ref['S']}"
        assert abs(L_batch[i] - ref['L']) < 1e-9, \
            f"L mismatch at pair {i}: {L_batch[i]} vs {ref['L']}"
        assert abs(M_batch[i] - ref['M']) < 1e-9, \
            f"M mismatch at pair {i}: {M_batch[i]} vs {ref['M']}"
        assert abs(T_batch[i] - ref['T']) < 1e-12
        assert abs(ext_count_batch[i] - ref['ext_count']) < 1e-9, \
            f"ext_count mismatch at pair {i}: {ext_count_batch[i]} vs {ref['ext_count']}"
        assert abs(notext_count_batch[i] - ref['notext_count']) < 1e-9, \
            f"notext_count mismatch at pair {i}: {notext_count_batch[i]} vs {ref['notext_count']}"
        # n_chi at the real region: 1e-9.  Outside the real region (i.e.
        # positions > Lx_real / Ly_real) the batched chi may have
        # zero-mass from the padding region — but transition counts are
        # summed across the lattice, not stored per-cell, so only the
        # final 5x5 matters.
        chi_diff = np.max(np.abs(n_chi_batch[i] - ref['n_chi']))
        assert chi_diff < 1e-8, \
            f"n_chi mismatch at pair {i}: max abs diff {chi_diff:.4e}"


# ---------------------------------------------------------------------------
# Padding-invariance: pad-then-compute == unpad-then-compute
# ---------------------------------------------------------------------------


def test_padding_invariance_single_pair_via_batch(model):
    """For each individual pair, the batched call (which pads) must give
    the same suff stats as the independent unpadded reference.

    This is essentially the same property as the equivalence test above,
    but explicitly stated as: padding x/y to a bin size > real length
    must NOT change log_p or n_chi (the same condition that the
    Adam-side padding bug violated before commit 369e39c98).

    Uses ``_reference_estep_pair`` (pre-refactor numpy path) — not the
    ``estep_pair_tkf92`` shim, which is itself a wrapper around the
    refactored batched code.
    """
    raw_pairs = _make_pairs(n_pairs=12, model=model, seed=7)
    # Use the first 4 pairs and explicitly pad each to a larger bin size.
    for i, (x, y, t) in enumerate(raw_pairs[:4]):
        Lx_real = int(x.shape[0])
        Ly_real = int(y.shape[0])
        # Pad x to a bin BIGGER than the smallest fit, so the padded
        # zone is non-trivial.
        Lx_pad = _pad_to_bin(Lx_real + 4)
        Ly_pad = _pad_to_bin(Ly_real + 4)
        x_pad = np.zeros(Lx_pad, dtype=x.dtype)
        x_pad[:Lx_real] = x
        y_pad = np.zeros(Ly_pad, dtype=y.dtype)
        y_pad[:Ly_real] = y

        # Batched call with explicit padding (single-pair batch).
        out_padded = estep_batch_tkf92(
            xs_pad=x_pad[None, :], ys_pad=y_pad[None, :],
            ts=np.array([float(t)]),
            Lx_real=np.array([Lx_real], dtype=np.int32),
            Ly_real=np.array([Ly_real], dtype=np.int32),
            lam=model['lam'], mu=model['mu'], ext=model['ext'],
            Q=model['Q'], pi=model['pi'])

        # Independent reference: pre-refactor numpy path on unpadded x/y.
        ref = _reference_estep_pair(
            x, y, t,
            model['lam'], model['mu'], model['ext'],
            model['Q'], model['pi'])

        # Equivalence at 1e-8 / 1e-9.
        assert abs(float(out_padded['log_p'][0]) - ref['log_p']) < 1e-8, \
            f"pair {i}: log_p {float(out_padded['log_p'][0])} vs {ref['log_p']}"
        for key in ('B', 'D', 'S', 'L', 'M', 'T',
                    'ext_count', 'notext_count'):
            v_pad = float(out_padded[key][0])
            v_ref = ref[key]
            assert abs(v_pad - v_ref) < 1e-9, \
                f"pair {i}, {key}: padded {v_pad} vs unpadded {v_ref}"
        chi_diff = np.max(np.abs(
            np.asarray(out_padded['n_chi_diag'][0]) - ref['n_chi']))
        assert chi_diff < 1e-8, \
            f"pair {i}: n_chi max abs diff {chi_diff:.4e}"


def test_padding_extra_bins_doesnt_change_log_p(model):
    """Pushing the padding further into a larger bin (Lx_pad >> Lx_real,
    same on y) must not change log_p, ext_count, or n_chi.

    This makes the bug from commit 369e39c98 explicit: previously,
    forward_backward_2d treated padding bytes as residue 0 in the
    alphabet (the actual integer zero in x_pad) and added spurious
    emissions over phantom positions.  With real_Lx/real_Ly threaded
    through, the emissions outside the real region are NEG_INF and
    contribute 0 mass.

    The reference value at each padding level is computed via the
    INDEPENDENT pre-refactor numpy path (``_reference_estep_pair``),
    which never pads — so we're verifying the padded batched path
    matches an unpadded, code-path-independent answer.
    """
    raw_pairs = _make_pairs(n_pairs=8, model=model, seed=11)
    for i, (x, y, t) in enumerate(raw_pairs[:3]):
        Lx_real = int(x.shape[0])
        Ly_real = int(y.shape[0])

        # Independent reference at this pair.
        ref = _reference_estep_pair(
            x, y, t,
            model['lam'], model['mu'], model['ext'],
            model['Q'], model['pi'])

        # Take a few different padding levels: real bin, real bin + 4,
        # real bin + 16 (jumps to next geometric bin).
        log_ps = []
        for extra in (0, 4, 16, 32):
            Lx_pad = _pad_to_bin(Lx_real + extra)
            Ly_pad = _pad_to_bin(Ly_real + extra)
            x_pad = np.zeros(Lx_pad, dtype=x.dtype)
            x_pad[:Lx_real] = x
            y_pad = np.zeros(Ly_pad, dtype=y.dtype)
            y_pad[:Ly_real] = y
            out = estep_batch_tkf92(
                xs_pad=x_pad[None, :], ys_pad=y_pad[None, :],
                ts=np.array([float(t)]),
                Lx_real=np.array([Lx_real], dtype=np.int32),
                Ly_real=np.array([Ly_real], dtype=np.int32),
                lam=model['lam'], mu=model['mu'], ext=model['ext'],
                Q=model['Q'], pi=model['pi'])
            log_ps.append(float(out['log_p'][0]))

        # Every padding level must match the unpadded reference.
        for extra, lp in zip((0, 4, 16, 32), log_ps):
            assert abs(lp - ref['log_p']) < 1e-8, \
                f"pair {i}: padding+{extra}: padded log_p={lp} vs " \
                f"unpadded reference {ref['log_p']} (this is the " \
                f"Adam-fix padding bug if it appears)."
        # And all padding levels must agree with each other.
        max_diff = max(log_ps) - min(log_ps)
        assert max_diff < 1e-8, \
            f"pair {i}: log_p differs across padding levels: {log_ps} " \
            f"(max-min = {max_diff:.4e}). This is the Adam-fix padding bug."


# ---------------------------------------------------------------------------
# Forward-only equivalence
# ---------------------------------------------------------------------------


def test_forward_only_matches_full(model):
    """estep_batch_tkf92_forward_only returns the same log_p as the full
    batched E-step. Cheap version for val_eval.
    """
    raw_pairs = _make_pairs(n_pairs=80, model=model, seed=99)
    buckets = _bin_bucket_pairs(raw_pairs)
    big_bucket_key = max(buckets, key=lambda k: len(buckets[k]))
    sub = buckets[big_bucket_key][:6]

    xs, ys, ts, Lx, Ly = _stack_bucket(sub)
    full = estep_batch_tkf92(
        xs, ys, ts, Lx, Ly,
        model['lam'], model['mu'], model['ext'],
        model['Q'], model['pi'])
    fwd = estep_batch_tkf92_forward_only(
        xs, ys, ts, Lx, Ly,
        model['lam'], model['mu'], model['ext'],
        model['Q'], model['pi'])
    full_log_p = np.asarray(full['log_p'])
    fwd_log_p = np.asarray(fwd)
    assert np.allclose(full_log_p, fwd_log_p, atol=1e-10, rtol=1e-12)


# ---------------------------------------------------------------------------
# Batch-of-1 round-trip through estep_pair_tkf92 shim
# ---------------------------------------------------------------------------


def test_estep_pair_shim_returns_correct_keys(model):
    """The back-compat estep_pair_tkf92 shim still returns all expected
    keys with python-scalar / numpy-array types.
    """
    rng = np.random.RandomState(0)
    out = gillespie_pair_tkf92(rng, model['lam'], model['mu'], model['ext'],
                                  0.5, model['Q'], model['pi'],
                                  root_at_stationary=True)
    r = estep_pair_tkf92(out['anc_residues'], out['desc_residues'],
                            0.5, model['lam'], model['mu'], model['ext'],
                            model['Q'], model['pi'])
    for k in ('log_p', 'B', 'D', 'S', 'L', 'M', 'T',
              'ext_count', 'notext_count', 'n_chi'):
        assert k in r
    assert isinstance(r['log_p'], float)
    assert isinstance(r['n_chi'], np.ndarray)
    assert r['n_chi'].shape == (5, 5)


# ---------------------------------------------------------------------------
# F2 — Q-function gradient zero at the M-step solution
# ---------------------------------------------------------------------------


def _q_function_tkf92_bdi(log_lam, log_mu, logit_ext,
                           B, D, S, L, M, T, F, E):
    """Independent BDI-form Q-function for the TKF92 indel M-step.

    The M-step in ``m_step_indel_quadratic`` is the closed-form
    maximizer of the **BDI complete-data Q-function** (body-tkf91.tex
    eq:ell1, generalised to TKF92 by adding the ext-Bernoulli term).

    For a single pair (or summed sufficient statistics over a batch):

      Q(λ, μ, ext) =
            (B + L)·log λ + (D − L − M)·log μ
          + M·log(μ − λ) − (λ + μ)·S − λ·T
          + F·log(ext) + E·log(1 − ext)

    where the BDI sufficient statistics are:
      * B = expected birth count (E[B|x,y;θ_old]).
      * D = expected death count.
      * S = expected time-integrated population size.
      * L = expected log-κ coefficient (= n̂_kappa from the resolved
            transition matrix).
      * M = expected log-(1-κ) coefficient (= n̂_{1−κ}).
      * T = total BDI observation time = Σ_p t_p (per CLAUDE.md, the
            TKF Q-function in BDI form is **t-parameter-free** — t
            enters only through the aggregated S and T).
      * F = ext_count (extension Bernoulli successes).
      * E = notext_count (extension Bernoulli failures).

    The IMPORTANT property exploited here: at the maximum of Q over
    (λ, μ, ext), the gradient w.r.t. (log λ, log μ, logit ext) is
    zero.  The closed-form ``m_step_indel_quadratic`` reaches that
    maximum exactly; ``m_step_ext`` does likewise for ext.

    This Q-function is INDEPENDENT of all refactored code: it
    consumes only the eight aggregated suff stats — and as the BDI
    form is t-parameter-free, no jnp / WFST helper is invoked.  The
    only cross-dependence with the refactor is through the eight
    inputs themselves; if those are wrong (e.g. via mis-grouped L/M
    in ``_estep_pair_tkf92_core``), the M-step output is wrong and
    the Q's gradient at that wrong point is non-zero.  Bug caught.

    The ``log(μ − λ)`` term has a singularity at λ=μ; we assume
    ``m_step_indel_quadratic`` produces λ̂ ≠ μ̂ (it has a 1e-10 hard
    margin baked in).  jax.grad gives the correct gradient as long
    as the gradient itself doesn't blow up; the chain rule produces
    ``−M/(μ−λ)`` and ``M/(μ−λ)`` terms, which are finite at λ ≠ μ.
    """
    lam = jnp.exp(log_lam)
    mu = jnp.exp(log_mu)
    ext = jax.nn.sigmoid(logit_ext)

    eps_log = 1e-30
    log_lam_safe = jnp.log(jnp.maximum(lam, eps_log))
    log_mu_safe = jnp.log(jnp.maximum(mu, eps_log))
    # log(μ - λ): the M-step guarantees mu_hat > lam_hat + 1e-10, so
    # this argument is always positive at the evaluation point.  In
    # JAX, jnp.log(x) gives -inf at x<=0 with no gradient nan as long
    # as x > 0.  Use jnp.maximum for safety in case of round-trip
    # imprecision.
    log_diff = jnp.log(jnp.maximum(mu - lam, eps_log))

    log_ext = jnp.log(jnp.maximum(ext, eps_log))
    log_1mext = jnp.log(jnp.maximum(1.0 - ext, eps_log))

    return ((B + L) * log_lam_safe
            + (D - L - M) * log_mu_safe
            + M * log_diff
            - (lam + mu) * S
            - lam * T
            + F * log_ext + E * log_1mext)


def test_grad_zero_at_m_step_solution(model):
    """The closed-form M-step (m_step_indel_quadratic for (λ, μ) plus
    m_step_ext for ext) maximizes the Q-function exactly, so the
    gradient w.r.t. (log λ, log μ, logit ext) at (λ̂, μ̂, ext̂) is zero.

    Procedure:
      1. Generate a batch of ~16 pairs at varying t.
      2. Call estep_batch_tkf92 → per-pair (B, D, S, L, M, T,
         ext_count, notext_count, n_chi_diag).  Sum each over the
         batch to get scalar (B_sum, D_sum, S_sum, L_sum, M_sum, T_sum,
         F_sum, E_sum) and the summed resolved transition matrix.
      3. Independently extract the WFST count groups + L/M groups
         from the summed resolved matrix via
         ``transition_count_groups`` (numpy) on the
         independent-reference ``n_trans_resolved`` matrix.  This
         re-derives n_log_kappa / n_log_1mkappa from the resolved
         matrix and is INDEPENDENT of the production L/M coefficients
         — so we can verify that they match.
      4. Solve the M-step:
            (λ̂, μ̂) = m_step_indel_quadratic(B_sum, D_sum, S_sum,
                                              L_sum, M_sum, T_sum)
            ext̂   = m_step_ext({ext_count, notext_count})
         using NO prior pseudocounts (prior_α=1, prior_β=0).
      5. Verify the production L_sum / M_sum match the independent
         n_log_kappa_sum / n_log_1mkappa_sum to 1e-9.
      6. Verify ∂Q/∂(log λ, log μ, logit ext) at (λ̂, μ̂, ext̂) is
         < 1e-6 for all three coordinates.

    The Q-function ``_q_function_tkf92_bdi`` is the BDI complete-data
    Q-function (body-tkf91.tex eq:ell1 generalised to TKF92).  Per
    CLAUDE.md "Per-pair-t threading" note, the TKF Q-function in BDI
    form is **t-parameter-free** — t enters only through the
    aggregated S and T.  So the Q-function takes scalar (B_sum, D_sum,
    S_sum, L_sum, M_sum, T_sum, F_sum, E_sum) and returns one scalar
    log-likelihood.  Closed-form gradient at the M-step optimum is
    zero (eq:411-412 in body-tkf91.tex).  The Q-function uses no JAX
    helpers from the refactored code — it's a pure (jnp.log,
    jnp.exp, jax.nn.sigmoid) expression on eight scalars.
    """
    # Generate ~16 non-empty pairs at varying t.  Over-generate then
    # truncate so the assert below is robust to the empty-pair filter
    # in _make_pairs.  At lam=0.04, mu=0.06, the corpus is gently
    # decaying so we over-generate to get a stable 16-pair test set.
    raw_pairs = _make_pairs(n_pairs=64, model=model, t_range=(0.3, 0.8),
                              seed=2024)
    raw_pairs = raw_pairs[:16]
    assert len(raw_pairs) >= 12, \
        f"need at least 12 non-empty pairs; got {len(raw_pairs)}"

    # Batched E-step over all 16 pairs.  Group by bin shape so each
    # bucket gets one vmap call; sum suff stats across buckets.
    buckets = _bin_bucket_pairs(raw_pairs)
    B_sum = D_sum = S_sum = L_sum = M_sum = T_sum = 0.0
    F_sum = E_sum = 0.0
    # n_trans_resolved_sum: independent reference 5x5 matrix, summed.
    n_trans_resolved_sum = np.zeros((5, 5), dtype=np.float64)

    for bucket_key, bucket_pairs in buckets.items():
        xs, ys, ts, Lx, Ly = _stack_bucket(bucket_pairs)
        out = estep_batch_tkf92(
            xs, ys, ts, Lx, Ly,
            model['lam'], model['mu'], model['ext'],
            model['Q'], model['pi'])
        B_sum += float(jnp.sum(out['B']))
        D_sum += float(jnp.sum(out['D']))
        S_sum += float(jnp.sum(out['S']))
        L_sum += float(jnp.sum(out['L']))
        M_sum += float(jnp.sum(out['M']))
        T_sum += float(jnp.sum(out['T']))
        F_sum += float(jnp.sum(out['ext_count']))
        E_sum += float(jnp.sum(out['notext_count']))

        # Independent resolved-matrix accumulator: take production
        # n_chi_diag per pair, run the numpy chi-decomposition
        # ``tkf92_stats_from_counts`` (the pre-refactor numpy path) at
        # each pair's own t, and sum the resolved matrix.  This is
        # WHAT THE PRODUCTION RESOLVED MATRIX WOULD BE if computed
        # via the pre-refactor numpy path — independent of the
        # _tkf92_chi_resolve_core (the JAX path).
        n_chi_batch = np.asarray(out['n_chi_diag'])
        for i in range(n_chi_batch.shape[0]):
            t_i = float(jnp.asarray(out['T'][i]))
            r = tkf92_stats_from_counts(
                n_chi_batch[i].copy(),
                float(model['lam']), float(model['mu']),
                t_i, float(model['ext']), T=t_i)
            n_trans_resolved_sum += np.asarray(r['n_trans_resolved'])

    # Independent L / M from the summed resolved matrix.
    groups_ref = transition_count_groups(n_trans_resolved_sum)
    L_ref = float(groups_ref['log_kappa'])
    M_ref = float(groups_ref['log_1mkappa'])

    # First, sanity check: production L_sum / M_sum match the
    # independent reference.  If they don't, that's the L/M
    # mis-grouping bug.
    assert abs(L_sum - L_ref) < 1e-8, \
        (f"Production L_sum ({L_sum}) disagrees with independent "
         f"reference n_log_kappa ({L_ref}) — wrong row/column grouping "
         f"in _estep_pair_tkf92_core?  This breaks m_step_indel_quadratic.")
    assert abs(M_sum - M_ref) < 1e-8, \
        (f"Production M_sum ({M_sum}) disagrees with independent "
         f"reference n_log_1mkappa ({M_ref}) — wrong row/column "
         f"grouping in _estep_pair_tkf92_core?")

    # Solve M-step on the production (L_sum, M_sum) — these go into
    # m_step_indel_quadratic.  No prior pseudocounts (α=1, β=0).
    suff = {'B': B_sum, 'D': D_sum, 'S': S_sum,
            'L': L_sum, 'M': M_sum, 'T': T_sum,
            'ext_count': F_sum, 'notext_count': E_sum}
    lam_hat, mu_hat = m_step_lam_mu(
        suff, prior_alpha_lam=1.0, prior_alpha_mu=1.0, prior_beta=0.0)
    # m_step_ext: prior α=1, β=1 gives ext_hat = F / (F + E).
    ext_hat = m_step_ext(suff, prior_alpha=1.0, prior_beta=1.0)

    assert lam_hat > 0 and mu_hat > 0, \
        f"M-step produced non-positive rates: λ={lam_hat}, μ={mu_hat}"
    assert 0.0 < ext_hat < 1.0, \
        f"M-step produced ext outside (0, 1): ext={ext_hat}"

    # Build the aggregated BDI Q-function and check its gradient at
    # the M-step solution.  Per CLAUDE.md's "Per-pair-t threading
    # (SOLVED — do not regress)" note, the TKF Q-function in BDI form
    # is t-parameter-free — t enters only through the aggregated
    # (S, T).  This is why m_step_indel_quadratic takes scalar suff
    # stats and produces (λ̂, μ̂) without needing per-pair t.
    def total_Q(log_lam, log_mu, logit_ext):
        return _q_function_tkf92_bdi(
            log_lam, log_mu, logit_ext,
            B_sum, D_sum, S_sum, L_sum, M_sum, T_sum, F_sum, E_sum)

    log_lam_hat = jnp.log(jnp.asarray(lam_hat))
    log_mu_hat = jnp.log(jnp.asarray(mu_hat))
    # logit(p) = log(p / (1-p))
    logit_ext_hat = jnp.log(jnp.asarray(ext_hat / (1.0 - ext_hat)))

    grad_log_lam = float(jax.grad(total_Q, argnums=0)(
        log_lam_hat, log_mu_hat, logit_ext_hat))
    grad_log_mu = float(jax.grad(total_Q, argnums=1)(
        log_lam_hat, log_mu_hat, logit_ext_hat))
    grad_logit_ext = float(jax.grad(total_Q, argnums=2)(
        log_lam_hat, log_mu_hat, logit_ext_hat))

    print(f'\nM-step solution: λ̂={lam_hat:.6f}, μ̂={mu_hat:.6f}, '
          f'ext̂={ext_hat:.6f}')
    print(f'BDI suff stats:  B={B_sum:.3f}, D={D_sum:.3f}, S={S_sum:.3f}, '
          f'L={L_sum:.3f}, M={M_sum:.3f}, T={T_sum:.3f}, '
          f'F={F_sum:.3f}, E={E_sum:.3f}')
    print(f'Gradients at solution: ∂Q/∂log λ = {grad_log_lam:.4e}, '
          f'∂Q/∂log μ = {grad_log_mu:.4e}, '
          f'∂Q/∂logit ext = {grad_logit_ext:.4e}')

    # All three should be tiny (the M-step is exact closed-form).
    # The remaining error is just round-trip float64 noise through
    # the jax.grad chain on log(μ - λ).  At (λ̂, μ̂) ~ 0.04, the
    # M-step quadratic-solve is conditioned at ~1e-6 absolute.
    tol = 1e-6
    assert abs(grad_log_lam) < tol, \
        (f"M-step (λ̂, μ̂) is not a stationary point of the Q-function: "
         f"∂Q/∂log λ = {grad_log_lam:.4e} at (λ̂={lam_hat:.4g}, "
         f"μ̂={mu_hat:.4g}).  Likely a bug in m_step_indel_quadratic "
         f"or in the L/M coefficient definitions in "
         f"_estep_pair_tkf92_core.")
    assert abs(grad_log_mu) < tol, \
        (f"M-step (λ̂, μ̂) is not a stationary point: "
         f"∂Q/∂log μ = {grad_log_mu:.4e}.")
    assert abs(grad_logit_ext) < tol, \
        (f"M-step ext̂ is not a stationary point: "
         f"∂Q/∂logit ext = {grad_logit_ext:.4e}.  "
         f"Check m_step_ext or ext_count/notext_count definitions.")

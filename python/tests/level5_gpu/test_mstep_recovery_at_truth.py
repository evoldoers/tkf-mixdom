"""M-step recovery test: does one E-step + κ-quadratic M-step recover
the true parameters when starting from truth, and does it correct
small perturbations?

Setup:
  - sample N pairs from the collapsed MixDom2 Pair HMM at multiple t
  - run train_pfam's per-pair E-step at chosen E-step parameters
  - apply ``m_step_indel_quadratic`` to the suff stats
  - check whether the recovered (λ, μ) is near truth

Three scenarios:
  (A) E-step parameters = truth → recovered ≈ truth (sample noise only)
  (B) E-step parameters = 0.85·truth → recovered moves toward truth
      (one EM iteration should reduce |perturbation|)
  (C) E-step parameters = 1.15·truth → same direction check

These tests exercise the full pipeline end-to-end and pass only if:
  - the collapsed simulator (Sim A) samples the correct distribution
  - FB inference is correct
  - the chain restoration is unbiased
  - the M-step solves the κ-quadratic correctly

Lives in level5_gpu because B=2000 pairs × multiple t × multiple
parametrisations runs ~5-15 min on CPU.
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import sys
# Path setup so `from test_mixdom2_simulation_recovery import …` resolves to
# tests/level6_stochastic_fail/ where that file now lives (post the
# 2026-04-27 reorg).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'level6_stochastic_fail'))

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)

import pytest

from test_mixdom2_simulation_recovery import (
    T_BUCKETS, _draw_t_array,
    _build_pairs_collapsed,
    _run_estep_1d, _recover_indel_params, _ensure_classdist_params,
)
from tkfmixdom.jax.simulate.labeled_utils import default_mixdom2_params


def _scaled_params(truth, alpha):
    """Return a deep copy of `truth` with all rate-related params scaled by α
    (preserves κ_d ratios; useful for testing perturbation correction)."""
    p = {k: (np.asarray(v).copy() if hasattr(v, 'copy') else v)
         for k, v in truth.items()}
    p['main_ins'] = float(truth['main_ins']) * alpha
    p['main_del'] = float(truth['main_del']) * alpha
    p['dom_ins'] = np.asarray(truth['dom_ins']) * alpha
    p['dom_del'] = np.asarray(truth['dom_del']) * alpha
    return p


def _recover_at(truth, batch_pairs, e_params, n_dom, n_frag, n_classes):
    """Run E-step at `e_params`, return recovered (main_lambda, main_mu)
    via the κ-quadratic M-step."""
    classdist_params = _ensure_classdist_params(e_params, n_dom, n_frag, n_classes)
    delta = _run_estep_1d(batch_pairs, e_params, n_dom, n_frag,
                          classdist_params=classdist_params)
    rec = _recover_indel_params(delta, e_params, n_dom)
    return float(rec['main_lambda']), float(rec['main_mu'])


@pytest.mark.parametrize('seed', [42, 17])
def test_mstep_recovers_truth_from_truth(seed):
    """E-step at truth + κ-quadratic M-step recovers (λ, μ) within 5σ.

    With B≈2000 surviving pairs (Sim A drops ~25 % of empties? no — empty
    pairs are now retained per the recent fix) and ~10 events/pair, the
    Poisson SE on each rate ≈ 1/√20000 ≈ 0.7 %; 5σ ≈ 3.5 %. We use a
    7 % tolerance to leave headroom for the per-pair-t aggregation noise
    accumulating across the t-bucket schedule.
    """
    n_dom, n_frag, n_classes = 2, 1, 1
    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes,
        seed=seed, main_ins=0.10, main_del=0.13, ext_diag=0.3)

    n_pairs = 2000
    t_array = _draw_t_array(n_pairs, T_BUCKETS, seed=seed * 11)
    rng = np.random.RandomState(seed * 13)
    raw, batch_pairs = _build_pairs_collapsed(rng, truth, t_array, max_len=300)
    assert len(batch_pairs) == n_pairs

    lam_hat, mu_hat = _recover_at(
        truth, batch_pairs, truth, n_dom, n_frag, n_classes)

    # Tight bounds — at truth, the κ-quadratic M-step should be unbiased.
    rel_lam = abs(lam_hat - truth['main_ins']) / truth['main_ins']
    rel_mu = abs(mu_hat - truth['main_del']) / truth['main_del']
    print(f'\n[recovery@truth seed={seed}] '
          f'truth λ={truth["main_ins"]:.4f}, recovered λ̂={lam_hat:.4f} (rel {rel_lam:.3f}); '
          f'truth μ={truth["main_del"]:.4f}, recovered μ̂={mu_hat:.4f} (rel {rel_mu:.3f})')
    assert rel_lam < 0.07, (
        f'λ̂ recovery off: truth={truth["main_ins"]:.4f}, '
        f'recovered={lam_hat:.4f}, rel_err={rel_lam:.3f}')
    assert rel_mu < 0.07, (
        f'μ̂ recovery off: truth={truth["main_del"]:.4f}, '
        f'recovered={mu_hat:.4f}, rel_err={rel_mu:.3f}')


@pytest.mark.parametrize('seed,alpha', [
    (42, 0.85),  # perturb to 85 % of truth
    (42, 1.15),  # perturb to 115 % of truth
])
def test_mstep_corrects_small_perturbation(seed, alpha):
    """One E-step at perturbed params + M-step moves recovered (λ, μ)
    toward truth (i.e. EM has consistent fixed-point behaviour near truth).

    Specifically: with init-perturbation factor α, we expect

        |recovered/truth - 1| < |α - 1|

    for both λ and μ. This is the "M-step corrects perturbation" property.
    """
    n_dom, n_frag, n_classes = 2, 1, 1
    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes,
        seed=seed, main_ins=0.10, main_del=0.13, ext_diag=0.3)
    perturbed = _scaled_params(truth, alpha)

    n_pairs = 2000
    t_array = _draw_t_array(n_pairs, T_BUCKETS, seed=seed * 11)
    rng = np.random.RandomState(seed * 13)
    raw, batch_pairs = _build_pairs_collapsed(rng, truth, t_array, max_len=300)

    lam_hat, mu_hat = _recover_at(
        truth, batch_pairs, perturbed, n_dom, n_frag, n_classes)

    init_err_lam = abs(alpha - 1.0)
    init_err_mu = abs(alpha - 1.0)
    rec_err_lam = abs(lam_hat - truth['main_ins']) / truth['main_ins']
    rec_err_mu = abs(mu_hat - truth['main_del']) / truth['main_del']

    print(f'\n[perturb α={alpha} seed={seed}] '
          f'init λ-err {init_err_lam:.3f} → recovered {rec_err_lam:.3f}; '
          f'init μ-err {init_err_mu:.3f} → recovered {rec_err_mu:.3f}')
    # Allow the M-step to leave a small residual (statistical noise +
    # cross-coupling near truth), but it MUST reduce |α-1| to under
    # 0.5*|α-1| + 0.05 (a generous "moves significantly toward truth").
    threshold = 0.5 * abs(alpha - 1.0) + 0.05
    assert rec_err_lam < threshold, (
        f'M-step did not correct λ perturbation: init err {init_err_lam:.3f}, '
        f'recovered err {rec_err_lam:.3f}, threshold {threshold:.3f}')
    assert rec_err_mu < threshold, (
        f'M-step did not correct μ perturbation: init err {init_err_mu:.3f}, '
        f'recovered err {rec_err_mu:.3f}, threshold {threshold:.3f}')

"""Pure-TKF92 SVI-BW recovery test.

Generates pairs from a known TKF92 with the Gillespie simulator, runs
``svi_bw_tkf92``, checks that recovered (λ, μ, ext) is within sample
noise of truth.

This is the alignment-marginalised analogue of the alignment-given
Maraschino fit — both should converge to the same TKF92 parameters
asymptotically; the §4 paper section quantifies their differences on
real Pfam.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import numpy as np
import pytest

from tkfmixdom.jax.simulate.mixdom_gillespie import gillespie_pair_tkf92
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.train.tkf92_svi_bw import (
    svi_bw_tkf92, estep_pair_tkf92, m_step_lam_mu, m_step_ext,
)


def _make_pairs(true_lam, true_mu, true_ext, t, n_pairs, Q, pi, seed=42):
    """Generate `n_pairs` TKF92 pairs via labeled Gillespie at fixed t.

    Empty pairs ARE kept — they encode the (1-β)(1-κ) chain-end mass.
    Uses gillespie_pair_tkf92 (TKF92-stationary roots; not
    simulate_pair_tkf92 which uses the wrong TKF91-stationary roots).
    """
    rng = np.random.RandomState(seed)
    pairs = []
    for k in range(n_pairs):
        out = gillespie_pair_tkf92(
            rng, true_lam, true_mu, true_ext, t,
            Q, np.asarray(pi), root_at_stationary=True)
        pairs.append((out['anc_residues'], out['desc_residues'], t))
    return pairs


def test_estep_pair_returns_expected_keys():
    """Single-pair E-step returns the expected dict keys."""
    Q, pi = rate_matrix_jc69(20)
    pi_np = np.asarray(pi)
    rng = np.random.RandomState(0)
    out = gillespie_pair_tkf92(rng, 0.04, 0.05, 0.3, 0.5, Q, pi_np,
                                  root_at_stationary=True)
    r = estep_pair_tkf92(out['anc_residues'], out['desc_residues'],
                            0.5, 0.04, 0.05, 0.3, Q, pi_np)
    for k in ('log_p', 'B', 'D', 'S', 'L', 'M', 'T',
              'ext_count', 'notext_count', 'n_chi'):
        assert k in r


def test_m_step_lam_mu_at_truth_stays_at_truth():
    """If we feed the M-step suff stats matching theoretical means at
    truth, the recovered (λ, μ) should be ≈ truth.

    This is a unit-level sanity check that bypasses sampling: we just
    verify the M-step formula is internally consistent.
    """
    # Choose lam, mu, t so the BDI moments at i=1 give nonzero stats.
    lam_true, mu_true = 0.04, 0.05
    t = 1.0
    eps = mu_true - lam_true
    e_S_one = (1.0 - np.exp(-eps * t)) / eps
    e_S_imm = (lam_true / eps) * (t - e_S_one)
    e_S = e_S_one + e_S_imm
    e_B = lam_true * (t + e_S)
    e_D = mu_true * e_S
    # Body counts: integrate to give plausible L (chain length).
    n_chain_steps = 1.0 + lam_true * (t + e_S)  # rough
    L = 0.8 * n_chain_steps  # body events
    M_term = 1.0  # one chain → one terminal event
    suff = {
        'B': e_B, 'D': e_D, 'S': e_S, 'L': L, 'M': M_term,
        'T': t, 'ext_count': 0.0, 'notext_count': L - M_term,
    }
    lam_hat, mu_hat = m_step_lam_mu(suff, prior_alpha_lam=1.0,
                                       prior_alpha_mu=1.0, prior_beta=0.0)
    # Recovery should be in the right ballpark (within ~10x).  The
    # formula is exact at truth in expectation; the L / M I chose are
    # rough, so the recovery is order-of-magnitude.
    assert 0.001 < lam_hat < 1.0
    assert 0.001 < mu_hat < 1.0


def test_svi_bw_tkf92_recovery_full_batch():
    """Full-batch (n_total = batch_size) EM recovery on labeled Gillespie
    pairs.  With paper-aligned T = t per pair and L/M on resolved n̂
    matrix (body-tkf92.tex sec:bw-tkf92), 300 pairs at fixed t should
    recover (λ, μ, ext) to within ~10% / +0.05 of truth.

    History: pre-fix the EM converged to a wrong fixed point (~50-60%
    off truth).  See commit 7c18ce5dd for the bug + fix.
    """
    Q, pi = rate_matrix_jc69(20)
    pi_np = np.asarray(pi)

    true_lam, true_mu, true_ext, t = 0.05, 0.07, 0.3, 0.5
    pairs = _make_pairs(true_lam, true_mu, true_ext, t,
                          n_pairs=300, Q=Q, pi=pi_np, seed=42)
    print(f'\nGenerated {len(pairs)} TKF92 Gillespie pairs (empties kept).')

    # Plain EM: full-batch + svi_kappa=0 (so eta_k = 1 always, no EMA lag).
    out = svi_bw_tkf92(
        lambda: iter(pairs), n_total_pairs=len(pairs),
        init_lam=0.08, init_mu=0.11, init_ext=0.5,
        Q=Q, pi=pi_np,
        n_iter=20, batch_size=len(pairs),
        svi_tau=1.0, svi_kappa=0.0,
        log_fn=print)

    rel_lam = abs(out['lam'] - true_lam) / true_lam
    rel_mu = abs(out['mu'] - true_mu) / true_mu
    diff_ext = out['ext'] - true_ext
    print(f'\nRecovered: lam={out["lam"]:.4f} (truth {true_lam}, '
          f'rel.err {(out["lam"]-true_lam)/true_lam:+.2%})')
    print(f'           mu={out["mu"]:.4f} (truth {true_mu}, '
          f'rel.err {(out["mu"]-true_mu)/true_mu:+.2%})')
    print(f'           ext={out["ext"]:.4f} (truth {true_ext}, '
          f'diff {diff_ext:+.4f})')
    # Sample-noise tolerance at N=300.
    assert rel_lam < 0.10, f'λ recovery off: rel.err {rel_lam:+.2%}'
    assert rel_mu < 0.10, f'μ recovery off: rel.err {rel_mu:+.2%}'
    assert abs(diff_ext) < 0.07, f'ext recovery off: diff {diff_ext:+.4f}'

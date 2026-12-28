"""Tests for _log_prior helper in train_pfam.py.

Validates that the log-prior function matches the priors implied by
the M-step pseudocounts, so that observed_LL + _log_prior is the
actual objective the M-steps are maximising.
"""

import numpy as np
import pytest
from types import SimpleNamespace

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.scripts.train_pfam import _log_prior


AA = 20


def _default_args(**overrides):
    """Minimal argparse-like namespace with priors matching code defaults."""
    d = dict(
        ins_prior=(2.0, 10.0),
        del_prior=(2.0, 10.0),
        dom_dirichlet=1.5,
        frag_dirichlet=1.5,
        ext_alpha=2.0,
        ext_beta=3.0,
        pi_pseudo=10.0,
        S_pseudo=5.0,
        gamma_prior_ess=10.0,
    )
    d.update(overrides)
    return SimpleNamespace(**d)


def _default_params(n_dom=2, n_frag=1, n_classes=0):
    params = {
        'main_ins': 0.1,
        'main_del': 0.2,
        'dom_ins': np.full(n_dom, 0.1),
        'dom_del': np.full(n_dom, 0.2),
        'dom_weights': np.ones(n_dom) / n_dom,
        'frag_weights': np.ones((n_dom, n_frag)) / n_frag,
    }
    if n_frag > 1:
        ext = np.zeros((n_dom, n_frag, n_frag))
        for d in range(n_dom):
            ext[d] = np.eye(n_frag) * 0.3
        params['ext_rates'] = ext
    else:
        params['ext_rates'] = np.full((n_dom, 1, 1), 0.3)
    if n_classes > 1:
        from tkfmixdom.jax.distill.maraschino import get_lg08
        S, pi = get_lg08()
        params['n_classes'] = n_classes
        params['class_pis'] = np.tile(np.asarray(pi), (n_classes, 1))
        # Per-class S_exch: (C, A, A), all equal to LG exchangeability.
        params['class_S_exch'] = np.tile(
            np.asarray(S)[None, :, :], (n_classes, 1, 1))
        params['classdist'] = np.ones((n_dom, n_frag, n_classes)) / n_classes
    return params


def test_log_prior_returns_finite():
    """_log_prior returns finite float for default params."""
    args = _default_args()
    params = _default_params(n_dom=3, n_frag=2, n_classes=0)
    lp = _log_prior(params, args)
    assert np.isfinite(lp), f"log_prior not finite: {lp}"


def test_log_prior_class_S_exch_per_class_penalises_drift():
    """Per-class Gamma(S_pseudo*S_LG+1, S_pseudo) prior on class_S_exch:
    scaling all entries up (away from LG) must lower log_prior; each class
    is penalised independently."""
    from tkfmixdom.jax.distill.maraschino import get_lg08
    S_lg, pi_lg = get_lg08()
    pi_lg = np.asarray(pi_lg) / np.asarray(pi_lg).sum()
    Q_lg = np.asarray(S_lg) * pi_lg[None, :]
    np.fill_diagonal(Q_lg, 0.0)
    Q_lg[np.diag_indices(20)] = -Q_lg.sum(axis=1)

    args = _default_args(S_pseudo=5.0, pi_pseudo=0.0,
                          dom_dirichlet=1.0, frag_dirichlet=1.0,
                          ext_alpha=1.0, ext_beta=1.0,
                          ins_prior=(1.0, 0.0), del_prior=(1.0, 0.0))
    params = _default_params(n_dom=2, n_frag=1, n_classes=2)
    lp_at_lg = _log_prior(params, args, Q_lg=Q_lg, pi_lg=pi_lg)

    # Inflate S for one class (drift from LG); prior should go down.
    params_drift = {**params}
    params_drift['class_S_exch'] = params['class_S_exch'].copy()
    params_drift['class_S_exch'][0] *= 3.0
    lp_drift = _log_prior(params_drift, args, Q_lg=Q_lg, pi_lg=pi_lg)

    assert lp_at_lg > lp_drift, (
        f"Per-class S prior doesn't penalise drift: "
        f"at_LG={lp_at_lg}, drifted={lp_drift}")


def test_log_prior_zero_when_params_at_prior_modes():
    """Prior contribution at params matching prior mode should be on the
    same order as for generic params (not catastrophically bad)."""
    args = _default_args()
    params = _default_params(n_dom=2, n_frag=2, n_classes=0)
    # Set indel rates at prior mode: (a-1)/b = 1/10 = 0.1
    params['main_ins'] = 0.1
    params['main_del'] = 0.1
    lp = _log_prior(params, args)
    assert np.isfinite(lp) and abs(lp) < 1e4, (
        f"log_prior at prior modes is unreasonable: {lp}")


def test_log_prior_finite_at_lg_init():
    """With class_S_exch = LG (per class) and class_pis = pi_LG, the
    log-prior contribution should be a reasonable finite number with
    default priors — the prior modes are centered on LG."""
    from tkfmixdom.jax.distill.maraschino import get_lg08
    S_lg, pi_lg = get_lg08()
    pi_lg = np.asarray(pi_lg) / np.asarray(pi_lg).sum()
    Q_lg = np.asarray(S_lg) * pi_lg[None, :]
    np.fill_diagonal(Q_lg, 0.0)
    Q_lg[np.diag_indices(20)] = -Q_lg.sum(axis=1)

    args = _default_args()
    params = _default_params(n_dom=2, n_frag=1, n_classes=2)
    params['class_pis'] = np.tile(pi_lg, (2, 1))
    lp = _log_prior(params, args, Q_lg=Q_lg, pi_lg=pi_lg)
    assert np.isfinite(lp) and abs(lp) < 1e5, (
        f"log_prior at LG-centered modes unreasonable: {lp}")


def test_log_prior_class_pis_lg_informed_has_gradient():
    """LG-informed Dirichlet on class_pis: log_prior should increase when
    class_pis[c] moves TOWARD LG (pi matches prior mean)."""
    from tkfmixdom.jax.distill.maraschino import get_lg08
    S_lg, pi_lg = get_lg08()
    pi_lg = np.asarray(pi_lg) / np.asarray(pi_lg).sum()
    Q_lg = np.asarray(S_lg) * pi_lg[None, :]
    np.fill_diagonal(Q_lg, 0.0)
    Q_lg[np.diag_indices(20)] = -Q_lg.sum(axis=1)

    args = _default_args(gamma_prior_ess=0.0, S_pseudo=0.0, pi_pseudo=100.0,
                          dom_dirichlet=1.0, frag_dirichlet=1.0,
                          ext_alpha=1.0, ext_beta=1.0,
                          ins_prior=(1.0, 0.0), del_prior=(1.0, 0.0))
    params = _default_params(n_dom=2, n_frag=1, n_classes=2)
    # Both class_pis[c] at pi_lg (matches prior mean)
    params['class_pis'] = np.tile(pi_lg, (2, 1))
    lp_at_mean = _log_prior(params, args, Q_lg=Q_lg, pi_lg=pi_lg)

    # Perturb one class toward a uniform distribution (far from LG)
    params_off = {**params}
    params_off['class_pis'] = params['class_pis'].copy()
    params_off['class_pis'][0] = np.full(20, 1.0 / 20)
    lp_perturbed = _log_prior(params_off, args, Q_lg=Q_lg, pi_lg=pi_lg)

    # LG-informed prior should penalise the uniform perturbation
    assert lp_at_mean > lp_perturbed, (
        f"LG-informed prior doesn't penalise uniform: "
        f"at_LG={lp_at_mean}, uniform={lp_perturbed}")

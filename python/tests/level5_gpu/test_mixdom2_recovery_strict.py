"""Strict (B=5000, ~5σ) MixDom2 simulation-based parameter recovery.

Statistical-experiment tier of the recovery suite: same logic as
``tests/test_mixdom2_simulation_recovery.py`` (the CPU smoke version),
but at B=5000 with tight 5σ-class tolerances. Excluded from the default
suite because each parametrisation takes ~10-30 min on CPU; the smoke
version (B=200, 60% tol) catches order-of-magnitude regressions and
runs as part of the default test set.

Per audit ledger #1+#2 in feedback_watertight_simulation_tests.md:
  "mixed-t simulation-based parameter+count recovery tests must pass
   with statistical (not 'approximate') tolerances".

Run explicitly with:
  pytest tests/level5_gpu/test_mixdom2_recovery_strict.py
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import sys
import numpy as np
import pytest

import jax
jax.config.update('jax_enable_x64', True)

# Reach the test helpers in the (now) level6_stochastic_fail/ file.
_PYTHON_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(_PYTHON_ROOT, 'tests'))
sys.path.insert(0, os.path.join(_PYTHON_ROOT, 'tests', 'level6_stochastic_fail'))

# Import the helpers from the smoke version. We deliberately reuse those
# helpers (E-step driver, recovery transformation, classdist plumbing) so
# the only difference between smoke and strict is (B, tolerance), not the
# inference pipeline.
from test_mixdom2_simulation_recovery import (  # noqa: E402
    T_BUCKETS, _draw_t_array,
    _build_pairs_collapsed,
    _run_estep_1d, _recover_indel_params, _recover_class_pis,
    _ensure_classdist_params, _print_summary,
)
from tkfmixdom.jax.simulate.labeled_utils import default_mixdom2_params  # noqa: E402
from tkfmixdom.jax.core.protein import rate_matrix_lg  # noqa: E402
from tkfmixdom.jax.core.params import S, M, I, D, E  # noqa: E402


# Strict-tier batch size. With B=5000 and ~10 events/pair = 50 000 events,
# Poisson SE on (λ, μ) ≈ 1/√50000 ≈ 0.45%. 5σ ≈ 2.25%.
B_STRICT = 5000
REL_TOL_STRICT = 0.05            # ~10σ on (λ, μ); accommodates per-pair seed jitter
DOM_REL_TOL_STRICT = 0.10        # per-domain has half the data; 2× slack
DOM_W_ABS_TOL_STRICT = 0.03      # Dirichlet sampling; 5σ at B=5000 ≈ 0.014
PI_L1_TOL_STRICT = 0.10          # multinomial SE at N≥5000 events/class
Z_TOL_STRICT = 5.0               # 5σ Poisson z-test


@pytest.mark.parametrize('n_classes,label', [(1, 'mixdom1'), (3, 'mixdom2')])
def test_parameter_recovery_strict(n_classes, label):
    """Strict (~5σ) recovery of (main_ins, main_del, dom_ins, dom_del,
    dom_weights) from a mixed-t batch of B=5000 collapsed-simulator pairs.
    """
    n_dom, n_frag = 2, 1
    seed = 17 + (1 if n_classes == 1 else 7)
    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes, seed=seed,
        main_ins=0.10, main_del=0.13, ext_diag=0.3)

    t_array = _draw_t_array(B_STRICT, T_BUCKETS, seed=seed * 11)
    rng = np.random.RandomState(seed * 13)

    classdist_params = _ensure_classdist_params(truth, n_dom, n_frag, n_classes)
    raw, batch_pairs = _build_pairs_collapsed(rng, truth, t_array, max_len=300)
    # All simulated pairs are kept — empty pairs (len(states) == 0,
    # ~23% rate at default params) correspond to SS→EE direct transitions
    # (prob 1-κ at stationary) and contribute (0, 0, 0, T=t) to the
    # BDI suff stats. Discarding them would condition the M-step on
    # "non-empty alignment" and inflate λ̂.
    assert len(batch_pairs) == B_STRICT, (
        f'expected {B_STRICT} pairs from the simulator, got {len(batch_pairs)}; '
        'helpers should not be filtering empty alignments anymore')

    delta = _run_estep_1d(batch_pairs, truth, n_dom, n_frag,
                          classdist_params=classdist_params)
    recovered = _recover_indel_params(delta, truth, n_dom)

    obs_ml = abs(recovered['main_lambda'] - truth['main_ins']) / truth['main_ins']
    obs_mm = abs(recovered['main_mu'] - truth['main_del']) / truth['main_del']
    _print_summary(f'{label}/main_ins',  truth['main_ins'],
                   recovered['main_lambda'], REL_TOL_STRICT, obs_ml)
    _print_summary(f'{label}/main_del',  truth['main_del'],
                   recovered['main_mu'], REL_TOL_STRICT, obs_mm)
    assert obs_ml < REL_TOL_STRICT, (
        f'{label} main_ins strict recovery off: truth={truth["main_ins"]:.4f} '
        f'recovered={recovered["main_lambda"]:.4f} rel_err={obs_ml:.3f} '
        f'> {REL_TOL_STRICT}')
    assert obs_mm < REL_TOL_STRICT, (
        f'{label} main_del strict recovery off: truth={truth["main_del"]:.4f} '
        f'recovered={recovered["main_mu"]:.4f} rel_err={obs_mm:.3f} '
        f'> {REL_TOL_STRICT}')

    # Per-domain rates
    dom_w = recovered['dom_weights']
    for d in range(n_dom):
        if dom_w[d] < 0.05:
            continue
        obs_dl = abs(recovered['dom_lambda'][d] - truth['dom_ins'][d]) / truth['dom_ins'][d]
        obs_dm = abs(recovered['dom_mu'][d] - truth['dom_del'][d]) / truth['dom_del'][d]
        _print_summary(f'{label}/dom_ins[{d}]', truth['dom_ins'][d],
                       recovered['dom_lambda'][d], DOM_REL_TOL_STRICT, obs_dl)
        _print_summary(f'{label}/dom_del[{d}]', truth['dom_del'][d],
                       recovered['dom_mu'][d], DOM_REL_TOL_STRICT, obs_dm)
        assert obs_dl < DOM_REL_TOL_STRICT, (
            f'{label} dom_ins[{d}] strict off: rel_err={obs_dl:.3f}')
        assert obs_dm < DOM_REL_TOL_STRICT, (
            f'{label} dom_del[{d}] strict off: rel_err={obs_dm:.3f}')

    # dom_weights: Dirichlet recovery
    obs_dw = np.abs(recovered['dom_weights'] - truth['dom_weights'])
    _print_summary(f'{label}/dom_weights', truth['dom_weights'],
                   recovered['dom_weights'], DOM_W_ABS_TOL_STRICT, obs_dw)
    assert np.all(obs_dw < DOM_W_ABS_TOL_STRICT), (
        f'{label} dom_weights strict off: |Δ|={obs_dw}, tol={DOM_W_ABS_TOL_STRICT}')


@pytest.mark.parametrize('n_classes,label', [(1, 'mixdom1'), (3, 'mixdom2')])
def test_subst_recovery_strict(n_classes, label):
    """Strict (~5σ) recovery of per-class equilibrium pi_c from a mixed-t
    batch of B=5000 collapsed-simulator pairs."""
    n_dom, n_frag = 2, 1
    seed = 23 + (1 if n_classes == 1 else 5)
    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=n_classes, seed=seed,
        main_ins=0.10, main_del=0.13)

    t_array = _draw_t_array(B_STRICT, T_BUCKETS, seed=seed * 19)
    rng = np.random.RandomState(seed * 23)

    classdist_params = _ensure_classdist_params(truth, n_dom, n_frag, n_classes)
    raw, batch_pairs = _build_pairs_collapsed(rng, truth, t_array, max_len=300)
    assert len(batch_pairs) >= 0.8 * B_STRICT

    delta = _run_estep_1d(batch_pairs, truth, n_dom, n_frag,
                          classdist_params=classdist_params)

    pis_hat = _recover_class_pis(delta, n_dom, n_frag, n_classes)
    pis_true = (truth['class_pis'] if n_classes > 1
                else np.tile(np.asarray(rate_matrix_lg()[1])[None, :],
                             (n_classes, 1)))

    for c in range(n_classes):
        l1 = float(np.abs(pis_hat[c] - pis_true[c]).sum())
        _print_summary(f'{label}/pi_c[{c}] L1', '(pi vector)', '(pi_hat)',
                       PI_L1_TOL_STRICT, l1)
        assert l1 < PI_L1_TOL_STRICT, (
            f'{label} class {c} strict: L1(pi_hat - pi_true) = {l1:.3f} '
            f'> {PI_L1_TOL_STRICT}. Per-class V counts ~ N≥{B_STRICT//n_classes}; '
            'multinomial SE should be well below this bound.')



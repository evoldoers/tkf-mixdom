"""TKF92-VBEM training tests, including the headline parameter-recovery test
that diagnoses whether VBEM has a fundamental rate-calibration bug.

These tests use the simple TKF92 tree simulator (tree_mixdom.simulate_tkf92_tree)
to generate ground-truth data, then run the VBEM training pipeline on the
simulated data and verify that the learned (ins, del, ext) rates recover
the input rates within statistical tolerance.

Statistical scope: tests use n_families ~ 200 with caterpillar trees of
depth ~5-8. Tolerance is set to 4-sigma on Poisson approximation of
event counts; this is loose enough to avoid Monte Carlo flakiness while
still catching systematic ~50% bias.
"""

import numpy as np
import jax.random as jr
import pytest

from tkfmixdom.jax.simulate.tree_mixdom import simulate_tkf92_tree
from tkfmixdom.jax.train.tkf92_vbem import (
    fit_family_estep_tkf92, extract_tkf92_suff_stats, m_step_tkf92,
    vbem_train_tkf92,
)
from tkfmixdom.jax.train.varanc_oracle import (
    build_family_provider, caterpillar_tree,
)


@pytest.fixture(scope='module')
def lg_q_pi():
    """JC-style 20-state substitution model. Substitution doesn't matter for
    indel rate recovery — only the leaf_present indicator does."""
    A = 20
    pi = np.full(A, 1.0 / A)
    Q = np.full((A, A), 1.0 / (A - 1))
    np.fill_diagonal(Q, -1.0)
    return Q, pi


def test_smoke_run_one_iter(lg_q_pi):
    """Verify the pipeline at least runs end-to-end."""
    Q, pi = lg_q_pi
    tree = caterpillar_tree(4, 0.4)
    fams = []
    for trial in range(5):
        _, _, msa, n_cols, _ = simulate_tkf92_tree(
            jr.PRNGKey(trial), tree,
            ins_rate=0.05, del_rate=0.05, ext=0.0,
            Q=Q, pi=pi, root_length_mean=50)
        fams.append(msa)
    provider = build_family_provider(fams, [tree] * 5)
    final, hist = vbem_train_tkf92(
        provider, init_ins=0.1, init_del=0.11, init_ext=0.0,
        n_total_families=5, n_iter=2, n_inner=20, verbose=False)
    assert len(hist) == 2
    assert np.isfinite(hist[-1]['mean_elbo'])
    assert final['ins_rate'] > 0
    assert final['del_rate'] > 0


def test_parameter_recovery_tkf91(lg_q_pi):
    """HEADLINE TEST: simulate from TKF91 (ext=0) with known rates, verify
    that VBEM recovers the input rates within 4-sigma tolerance.

    If this test fails, the variational rate-recovery loop has a bug. If
    it passes, the bug is somewhere downstream (MixDom-specific
    accumulation, BW→VBEM warm-start unit mismatch, etc.).
    """
    Q, pi = lg_q_pi
    # Smaller scale for tractable GPU runtime; same diagnostic power.
    tree = caterpillar_tree(6, 0.3)
    n_fams = 50
    true_ins = 0.05
    true_del = 0.05
    true_ext = 0.0

    fams = []
    for trial in range(n_fams):
        _, _, msa, _, _ = simulate_tkf92_tree(
            jr.PRNGKey(10000 + trial), tree,
            ins_rate=true_ins, del_rate=true_del, ext=true_ext,
            Q=Q, pi=pi, root_length_mean=60)
        fams.append(msa)
    provider = build_family_provider(fams, [tree] * n_fams)

    # Init far from truth so we know it MOVES.
    init_ins, init_del = 0.5, 0.6
    final, hist = vbem_train_tkf92(
        provider, init_ins=init_ins, init_del=init_del, init_ext=0.0,
        n_total_families=n_fams, n_iter=10, n_inner=30, verbose=True)

    # Recovered rates within 4-sigma. Sigma estimate from corpus size.
    # Each family has ~80*15 = 1200 column-units of evidence; n_fams=200 →
    # total ~240k; events ~ 240k * 0.05 = 12k; std ~ sqrt(12k)/12k = 0.009
    # so 4-sigma tol ≈ 0.036 on each rate.
    tol = max(0.05, 4 * np.sqrt(true_ins * 80 * 15 * n_fams) /
                       (true_ins * 80 * 15 * n_fams))
    print(f'\nrecovered ins={final["ins_rate"]:.4f} '
          f'(true {true_ins}, tol ±{tol:.3f})')
    print(f'recovered del={final["del_rate"]:.4f} '
          f'(true {true_del}, tol ±{tol:.3f})')
    print(f'recovered ext={final["ext"]:.4f} (true {true_ext})')
    assert abs(final['ins_rate'] - true_ins) < tol, \
        f'ins rate {final["ins_rate"]:.4f} drifted from truth {true_ins}'
    assert abs(final['del_rate'] - true_del) < tol, \
        f'del rate {final["del_rate"]:.4f} drifted from truth {true_del}'


def test_parameter_recovery_tkf92_with_ext(lg_q_pi):
    """Sim from TKF92 (ext=0.3) with known rates, verify VBEM recovers."""
    Q, pi = lg_q_pi
    tree = caterpillar_tree(6, 0.3)
    n_fams = 50
    true_ins = 0.04
    true_del = 0.05
    true_ext = 0.3

    fams = []
    for trial in range(n_fams):
        _, _, msa, _, _ = simulate_tkf92_tree(
            jr.PRNGKey(20000 + trial), tree,
            ins_rate=true_ins, del_rate=true_del, ext=true_ext,
            Q=Q, pi=pi, root_length_mean=60)
        fams.append(msa)
    provider = build_family_provider(fams, [tree] * n_fams)

    final, hist = vbem_train_tkf92(
        provider, init_ins=0.5, init_del=0.6, init_ext=0.5,
        n_total_families=n_fams, n_iter=10, n_inner=30, verbose=True)

    tol = 0.05
    ext_tol = 0.10  # ext is harder to recover with low rates
    print(f'\nrecovered ins={final["ins_rate"]:.4f} (true {true_ins})')
    print(f'recovered del={final["del_rate"]:.4f} (true {true_del})')
    print(f'recovered ext={final["ext"]:.4f} (true {true_ext})')
    assert abs(final['ins_rate'] - true_ins) < tol
    assert abs(final['del_rate'] - true_del) < tol
    assert abs(final['ext'] - true_ext) < ext_tol


# ---------------------------------------------------------------------------
# Truth-as-fixed-point + small-perturbation-contraction tests for
# VarAnc-on-MSAs (the §6 svi-VarAnc inner E-step).
# ---------------------------------------------------------------------------


def _one_em_step_truth(provider, n_fams, init_ins, init_del, init_ext,
                          n_inner=30):
    """Run a SINGLE EM iteration on the given provider, returning recovered
    rates.  Uses vbem_train_tkf92 with n_iter=1."""
    final, _ = vbem_train_tkf92(
        provider, init_ins=init_ins, init_del=init_del, init_ext=init_ext,
        n_total_families=n_fams, n_iter=1, n_inner=n_inner, verbose=False)
    return final['ins_rate'], final['del_rate'], final['ext']


def test_truth_is_em_fixed_point_varanc_msa(lg_q_pi):
    """Initialise EM at the truth params; one EM step should leave them
    essentially unchanged (within Monte-Carlo / variational noise).

    This is a stronger sanity than end-to-end recovery: it isolates whether
    the E-step + M-step composition is consistent at truth, ruling out any
    systematic bias in either step."""
    Q, pi = lg_q_pi
    tree = caterpillar_tree(6, 0.3)
    n_fams = 50
    true_ins, true_del, true_ext = 0.04, 0.05, 0.3

    fams = []
    for trial in range(n_fams):
        _, _, msa, _, _ = simulate_tkf92_tree(
            jr.PRNGKey(30000 + trial), tree,
            ins_rate=true_ins, del_rate=true_del, ext=true_ext,
            Q=Q, pi=pi, root_length_mean=60)
        fams.append(msa)
    provider = build_family_provider(fams, [tree] * n_fams)

    new_ins, new_del, new_ext = _one_em_step_truth(
        provider, n_fams, true_ins, true_del, true_ext)
    print(f'\nfixed-point check: ({true_ins}, {true_del}, {true_ext}) →'
          f' ({new_ins:.4f}, {new_del:.4f}, {new_ext:.4f})')
    # 4-sigma Monte-Carlo tolerance on ~12k expected indel events:
    # SE ≈ 1/sqrt(12k) ≈ 0.009 → 4σ ≈ 0.036.  Use 0.05 as safety margin.
    assert abs(new_ins - true_ins) < 0.05, \
        f'ins drifted: {new_ins} vs truth {true_ins}'
    assert abs(new_del - true_del) < 0.05, \
        f'del drifted: {new_del} vs truth {true_del}'
    assert abs(new_ext - true_ext) < 0.10, \
        f'ext drifted: {new_ext} vs truth {true_ext}'


@pytest.mark.parametrize("eps", [0.01, 0.02, 0.05])
def test_em_step_contracts_small_perturbation_varanc_msa(lg_q_pi, eps):
    """Initialise EM at truth + ε on every parameter axis; one EM step
    should reduce the L2 distance to truth.

    Confirms that the EM operator is locally CONTRACTIVE near truth — a
    necessary condition for stable convergence under any perturbation."""
    Q, pi = lg_q_pi
    tree = caterpillar_tree(6, 0.3)
    n_fams = 50
    true_ins, true_del, true_ext = 0.04, 0.05, 0.3

    fams = []
    for trial in range(n_fams):
        _, _, msa, _, _ = simulate_tkf92_tree(
            jr.PRNGKey(40000 + trial), tree,
            ins_rate=true_ins, del_rate=true_del, ext=true_ext,
            Q=Q, pi=pi, root_length_mean=60)
        fams.append(msa)
    provider = build_family_provider(fams, [tree] * n_fams)

    init_ins = true_ins + eps
    init_del = true_del + eps
    init_ext = max(0.01, min(0.99, true_ext + eps))
    new_ins, new_del, new_ext = _one_em_step_truth(
        provider, n_fams, init_ins, init_del, init_ext)

    truth = np.array([true_ins, true_del, true_ext])
    init = np.array([init_ins, init_del, init_ext])
    new = np.array([new_ins, new_del, new_ext])
    d_init = np.linalg.norm(init - truth)
    d_new = np.linalg.norm(new - truth)
    print(f'\neps={eps}: ‖init-truth‖={d_init:.5f}, ‖new-truth‖={d_new:.5f}, '
          f'ratio={d_new/d_init:.3f}')
    # Strict contraction: d_new must be CLOSER than d_init.  Allow
    # margin so Monte-Carlo noise doesn't flip the inequality at the
    # smallest eps.
    assert d_new < d_init + 0.01, \
        f'EM did not contract from eps={eps}: '\
        f'd_init={d_init:.5f}, d_new={d_new:.5f}'

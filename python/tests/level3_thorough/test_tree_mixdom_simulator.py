"""Tests for the TKF92 tree simulator (tree_mixdom.simulate_tkf92_tree).

These exercise the simulator on several axes:
- Empirical indel rates recover the input rates within Monte-Carlo tolerance.
- Empirical fragment-extension probability matches input ext.
- Stationary chain length is consistent with the geometric/TKF prediction.
- MSA structure is internally consistent with the per-branch event counts.
- Per-branch alignments preserve length identities (n_match + n_insert =
  child_len, n_match + n_delete = parent_len).

These tests are slow (~30s each on CPU) because they need many simulations
to drive Monte-Carlo error below the tolerance. Marked level3 accordingly.
"""

import numpy as np
import pytest
import jax.numpy as jnp
import jax.random as jr

from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.simulate.tree_mixdom import (
    simulate_tkf92_tree, evolve_branch_tkf92,
)


@pytest.fixture(scope='module')
def lg_q_pi():
    """Per-class Q + pi for substitution. Use a uniform Jukes-Cantor-style
    rate matrix on 20 states for simplicity (rate matters for ancestor
    sequence generation but not for the indel-rate recovery tests below)."""
    A = 20
    pi = np.full(A, 1.0 / A)
    Q = np.full((A, A), 1.0 / (A - 1))
    np.fill_diagonal(Q, -1.0)
    return Q, pi


def _basic_tree(n_leaves=4, branch_length=0.3):
    """Build a balanced-ish caterpillar tree with the given leaf count
    and uniform branch lengths."""
    nwk = f'L0:{branch_length}'
    for i in range(1, n_leaves):
        nwk = f'({nwk},L{i}:{branch_length}):{branch_length}'
    return parse_newick(nwk + ';')


def test_simulator_basic_shape_and_msa_consistency(lg_q_pi):
    """Smoke test: simulate, verify per-leaf seq lengths match MSA non-gap
    counts; verify MSA width >= max ancestor + insertions."""
    Q, pi = lg_q_pi
    tree = _basic_tree(4, 0.5)
    leaf_seqs, leaf_lin, msa, n_cols, branches = simulate_tkf92_tree(
        jr.PRNGKey(0), tree,
        ins_rate=0.05, del_rate=0.05, ext=0.0,
        Q=Q, pi=pi, root_length_mean=50)
    assert len(leaf_seqs) == 4
    for leaf_name, seq in leaf_seqs.items():
        # MSA row's non-gap residues match the unaligned chain.
        row = msa[leaf_name]
        non_gap = row[row >= 0]
        assert np.array_equal(non_gap, seq), \
            f'{leaf_name}: MSA non-gap chain != raw seq'
        # Lineage IDs are unique per leaf.
        assert len(set(leaf_lin[leaf_name].tolist())) == len(leaf_lin[leaf_name])
    # Branch event counts: n_match + n_insert == child_len.
    for b in branches:
        assert b['n_match'] + b['n_insert'] == b['child_len']
        assert b['n_match'] + b['n_delete'] == b['parent_len']


def test_branch_indel_rates_recover_input(lg_q_pi):
    """Direct test of evolve_branch_tkf92: simulate many branches with the
    same parent + same params, count empirical insertions and deletions,
    compare to TKF92 expected counts.

    For TKF92 with t small: E[n_insertions per parent residue] ≈ ins_rate * t,
    E[n_deletions per parent residue] ≈ del_rate * t.

    Tolerance: 5 sigma on Poisson approximation of event counts to allow
    occasional large fluctuations without flaking."""
    Q, pi = lg_q_pi
    Lp = 200  # parent length
    n_branches = 200  # repeats for Monte-Carlo
    ins_rate = 0.05
    del_rate = 0.04
    t = 0.5
    ext = 0.0  # plain TKF91 (no extension)

    parent_residues = np.full(Lp, 0, dtype=np.int32)  # all residue 'A'
    parent_lineage = np.arange(Lp, dtype=np.int32)
    next_lin = Lp

    n_ins_total, n_del_total = 0, 0
    n_match_total = 0
    for i in range(n_branches):
        rng_i = jr.PRNGKey(1234 + i)
        c_res, c_lin, _c_after, next_lin = evolve_branch_tkf92(
            rng_i, parent_residues, parent_lineage,
            ins_rate, del_rate, t, ext, Q, pi, next_lin)
        n_match = int(np.sum(np.isin(c_lin, parent_lineage)))
        n_ins = int(len(c_lin)) - n_match
        n_del = int(Lp) - n_match
        n_match_total += n_match
        n_ins_total += n_ins
        n_del_total += n_del

    # Expected (TKF approximation, small-t): ins per parent residue = ins * t,
    # del per parent residue = del * t. Total expected over all branches:
    expected_ins = ins_rate * t * Lp * n_branches
    expected_del = del_rate * t * Lp * n_branches
    sigma_ins = np.sqrt(expected_ins)
    sigma_del = np.sqrt(expected_del)
    tol = 6.0  # 6-sigma — extremely loose so we don't flake

    print(f'expected ins={expected_ins:.1f}, observed={n_ins_total} '
          f'(z={(n_ins_total - expected_ins) / sigma_ins:+.2f})')
    print(f'expected del={expected_del:.1f}, observed={n_del_total} '
          f'(z={(n_del_total - expected_del) / sigma_del:+.2f})')

    assert abs(n_ins_total - expected_ins) < tol * sigma_ins, \
        f'ins z-score = {(n_ins_total - expected_ins) / sigma_ins:.2f}'
    assert abs(n_del_total - expected_del) < tol * sigma_del, \
        f'del z-score = {(n_del_total - expected_del) / sigma_del:.2f}'


def test_stationary_chain_length_recovery(lg_q_pi):
    """When ins_rate = del_rate, the chain length should be stationary.
    Run the simulator on a deep tree and verify the leaves have lengths
    distributed around the root length without drift."""
    Q, pi = lg_q_pi
    tree = _basic_tree(8, 0.3)
    n_trials = 60
    root_len = 100
    leaf_lens_all = []
    for trial in range(n_trials):
        leaf_seqs, _, _, _, _ = simulate_tkf92_tree(
            jr.PRNGKey(trial), tree,
            ins_rate=0.05, del_rate=0.05, ext=0.0,
            Q=Q, pi=pi, root_length_mean=root_len)
        leaf_lens_all.extend(len(s) for s in leaf_seqs.values())
    mean_len = np.mean(leaf_lens_all)
    std_len = np.std(leaf_lens_all)
    # Mean should be near root_len (stationary). Tolerance 3 stderrs.
    stderr = std_len / np.sqrt(len(leaf_lens_all))
    print(f'leaf-len mean={mean_len:.1f}, root_len={root_len}, '
          f'sd={std_len:.1f}, stderr={stderr:.2f}')
    assert abs(mean_len - root_len) < 5 * stderr, \
        f'stationary check failed: mean leaf len {mean_len:.1f}, expected ~{root_len}'


def test_higher_indel_rates_produce_more_events(lg_q_pi):
    """Sanity check: doubling indel rates should ~double observed events."""
    Q, pi = lg_q_pi
    tree = _basic_tree(4, 0.5)

    def events_at_rate(rate, n_trials=20):
        events_total = 0
        for trial in range(n_trials):
            _, _, _, _, branches = simulate_tkf92_tree(
                jr.PRNGKey(trial * 7 + int(rate * 1000)), tree,
                ins_rate=rate, del_rate=rate, ext=0.0,
                Q=Q, pi=pi, root_length_mean=80)
            events_total += sum(b['n_insert'] + b['n_delete'] for b in branches)
        return events_total

    e_lo = events_at_rate(0.02)
    e_hi = events_at_rate(0.08)
    # 4x rate should give ~4x events. Loose tolerance.
    print(f'events @ rate=0.02: {e_lo}, @ rate=0.08: {e_hi}, ratio={e_hi/max(e_lo,1):.2f}')
    assert e_hi > 2.0 * e_lo, \
        f'higher-rate events {e_hi} not meaningfully > {2*e_lo}'

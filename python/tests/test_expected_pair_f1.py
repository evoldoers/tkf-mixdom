"""Tests for tkfmixdom.util.expected_pair_f1.

The module reports only the four sparse sufficient statistics
(``e_tp, total_mass, gold, n_cells``). All other quantities
(precision, recall, F1, E[FP], E[FN], E[TN]) are recovered via
identities documented in the module docstring.
"""

import numpy as np
import pytest

from tkfmixdom.util.expected_pair_f1 import (
    ref_to_pair_truth,
    expected_pair_f1,
    expected_family_f1,
    aggregate_corpus,
    _aggregate_micro,
)


# ----- ref_to_pair_truth --------------------------------------------------

def test_ref_to_pair_truth_identity():
    ref = {'a': 'ACGT', 'b': 'ACGT'}
    truth = ref_to_pair_truth(ref, 'a', 'b')
    assert truth == {(0, 0), (1, 1), (2, 2), (3, 3)}


def test_ref_to_pair_truth_with_gaps():
    ref = {'a': 'AC-GT', 'b': 'A-CGT'}
    truth = ref_to_pair_truth(ref, 'a', 'b')
    assert truth == {(0, 0), (2, 2), (3, 3)}


def test_ref_to_pair_truth_core_only_uppercase_filter():
    ref = {'a': 'AcGT', 'b': 'ACgT'}
    truth = ref_to_pair_truth(ref, 'a', 'b', core_only=True)
    assert truth == {(0, 0), (3, 3)}
    truth_all = ref_to_pair_truth(ref, 'a', 'b', core_only=False)
    assert truth_all == {(0, 0), (1, 1), (2, 2), (3, 3)}


def test_ref_to_pair_truth_residue_indices_advance_through_lowercase():
    ref = {'a': 'AcG', 'b': '-CG'}
    truth = ref_to_pair_truth(ref, 'a', 'b', core_only=True)
    assert truth == {(2, 1)}


def test_ref_to_pair_truth_length_mismatch_raises():
    ref = {'a': 'AC', 'b': 'ACG'}
    with pytest.raises(ValueError, match='length mismatch'):
        ref_to_pair_truth(ref, 'a', 'b')


# ----- expected_pair_f1: scalar sufficient stats --------------------------

def _f1(tp, mass, gold):
    return 2 * tp / (mass + gold) if (mass + gold) else 1.0


def test_expected_pair_f1_perfect_posterior():
    """Posterior = 1.0 on every true match -> presence F1 = 1.0."""
    truth = {(0, 0), (1, 1), (2, 2)}
    posterior = np.zeros((3, 3))
    for (ri, rj) in truth:
        posterior[ri, rj] = 1.0
    r = expected_pair_f1(posterior, truth)
    assert r['e_tp'] == pytest.approx(3.0)
    assert r['total_mass'] == pytest.approx(3.0)
    assert r['gold'] == 3
    assert r['n_cells'] == 9
    assert _f1(r['e_tp'], r['total_mass'], r['gold']) == pytest.approx(1.0)


def test_expected_pair_f1_all_mass_wrong():
    truth = {(0, 0), (1, 1)}
    posterior = np.zeros((2, 2))
    posterior[0, 1] = posterior[1, 0] = 1.0
    r = expected_pair_f1(posterior, truth)
    assert r['e_tp'] == pytest.approx(0.0)
    assert r['total_mass'] == pytest.approx(2.0)
    assert r['gold'] == 2
    # Identity: e_fp = total_mass - e_tp = 2.0, e_fn = gold - e_tp = 2.
    assert r['total_mass'] - r['e_tp'] == pytest.approx(2.0)
    assert r['gold'] - r['e_tp'] == pytest.approx(2.0)


def test_expected_pair_f1_half_mass_diag():
    truth = {(0, 0), (1, 1)}
    posterior = np.full((2, 2), 0.5)
    r = expected_pair_f1(posterior, truth)
    assert r['e_tp'] == pytest.approx(1.0)
    assert r['total_mass'] == pytest.approx(2.0)
    assert r['gold'] == 2
    assert r['n_cells'] == 4
    assert _f1(r['e_tp'], r['total_mass'], r['gold']) == pytest.approx(0.5)


def test_expected_pair_f1_tn_identity():
    """E[TN] = n_cells - total_mass - gold + e_tp."""
    truth = {(0, 0), (1, 1)}
    posterior = np.full((2, 2), 0.5)
    r = expected_pair_f1(posterior, truth)
    e_tn = r['n_cells'] - r['total_mass'] - r['gold'] + r['e_tp']
    # Manual: each non-truth cell contributes (1 - P) = 0.5; 2 non-truth cells.
    assert e_tn == pytest.approx(1.0)


def test_expected_pair_f1_empty_truth():
    posterior = np.full((2, 2), 0.25)
    r = expected_pair_f1(posterior, set())
    assert r['gold'] == 0
    assert r['total_mass'] == pytest.approx(1.0)
    assert r['e_tp'] == pytest.approx(0.0)


def test_expected_pair_f1_zero_mass():
    truth = {(0, 0)}
    posterior = np.zeros((2, 2))
    r = expected_pair_f1(posterior, truth)
    assert r['total_mass'] == pytest.approx(0.0)
    assert r['gold'] == 1
    assert r['e_tp'] == pytest.approx(0.0)


def test_expected_pair_f1_out_of_bounds_truth():
    """OOB truth indices count toward gold but not toward e_tp."""
    truth = {(0, 0), (5, 5)}
    posterior = np.zeros((2, 2))
    posterior[0, 0] = 1.0
    r = expected_pair_f1(posterior, truth)
    assert r['gold'] == 2
    assert r['e_tp'] == pytest.approx(1.0)


def test_expected_pair_f1_requires_2d():
    with pytest.raises(ValueError, match='must be 2D'):
        expected_pair_f1(np.zeros((2, 2, 2)), set())


def test_no_derived_or_per_type_fields_in_output():
    """The output is sparse: only the four presence/absence sufficient stats."""
    truth = {(0, 0), (1, 1)}
    posterior = np.eye(2)
    r = expected_pair_f1(posterior, truth)
    assert set(r.keys()) == {'e_tp', 'total_mass', 'gold', 'n_cells'}


# ----- expected_family_f1 -------------------------------------------------

def test_expected_family_f1_two_pairs_micro_sums():
    ref = {'a': 'ACG', 'b': 'ACG', 'c': 'ACG'}
    names = ['a', 'b', 'c']
    perfect = np.eye(3)
    half = np.eye(3) * 0.5
    pair_posteriors = {
        (0, 1): perfect,
        (0, 2): half,
    }
    fam = expected_family_f1(pair_posteriors, ref, names)
    assert fam['n_pairs'] == 2
    assert fam['n_pairs_skipped'] == 0
    micro = fam['micro']
    # Pair (a,b): e_tp=3, mass=3, gold=3; pair (a,c): e_tp=1.5, mass=1.5, gold=3.
    assert micro['e_tp'] == pytest.approx(4.5)
    assert micro['total_mass'] == pytest.approx(4.5)
    assert micro['gold'] == 6
    assert set(micro.keys()) == {'e_tp', 'total_mass', 'gold', 'n_cells'}


def test_expected_family_f1_skips_unknown_names():
    ref = {'a': 'A', 'b': 'A'}
    names = ['a', 'b', 'mystery']
    pair_posteriors = {
        (0, 1): np.array([[1.0]]),
        (0, 2): np.array([[1.0]]),
    }
    fam = expected_family_f1(pair_posteriors, ref, names)
    assert fam['n_pairs'] == 1
    assert fam['n_pairs_skipped'] == 1


def test_expected_family_f1_core_only_filter():
    ref = {'a': 'Ac', 'b': 'Ac'}
    names = ['a', 'b']
    pair_posteriors = {(0, 1): np.eye(2)}
    fam_core = expected_family_f1(pair_posteriors, ref, names, core_only=True)
    fam_all = expected_family_f1(pair_posteriors, ref, names, core_only=False)
    assert fam_core['micro']['gold'] == 1
    assert fam_core['micro']['e_tp'] == pytest.approx(1.0)
    assert fam_all['micro']['gold'] == 2
    assert fam_all['micro']['e_tp'] == pytest.approx(2.0)


# ----- aggregate_corpus --------------------------------------------------

def test_aggregate_corpus_pools_across_families():
    fam1 = expected_family_f1(
        {(0, 1): np.eye(2)},
        {'a': 'AC', 'b': 'AC'},
        ['a', 'b'])
    fam2 = expected_family_f1(
        {(0, 1): np.full((2, 2), 0.25)},
        {'x': 'AC', 'y': 'AC'},
        ['x', 'y'])
    corpus = aggregate_corpus([fam1, fam2])
    assert corpus['n_families'] == 2
    assert corpus['n_pairs_total'] == 2
    # Pool: e_tp = (1.0+1.0) + (2 * 0.25) = 2.5; mass = 2.0 + 1.0 = 3.0;
    # gold = 2 + 2 = 4.
    assert corpus['micro']['e_tp'] == pytest.approx(2.5)
    assert corpus['micro']['total_mass'] == pytest.approx(3.0)
    assert corpus['micro']['gold'] == 4


def test_aggregate_corpus_empty():
    corpus = aggregate_corpus([])
    assert corpus['n_families'] == 0
    assert corpus['n_pairs_total'] == 0
    assert corpus['micro']['e_tp'] == 0.0
    assert corpus['micro']['gold'] == 0


# ----- sufficient-stat additivity ----------------------------------------

def test_sufficient_stats_are_additive():
    """Concatenating per-pair stats reproduces pooled values."""
    rng = np.random.default_rng(42)
    per_pair_rows = []
    pooled_tp = 0.0
    pooled_mass = 0.0
    pooled_gold = 0
    for _ in range(5):
        Li, Lj = rng.integers(3, 8, size=2)
        p = rng.uniform(size=(int(Li), int(Lj)))
        truth = {(int(i), int(j))
                 for i in range(int(Li)) for j in range(int(Lj))
                 if rng.uniform() < 0.3}
        row = expected_pair_f1(p, truth)
        per_pair_rows.append(row)
        pooled_tp += row['e_tp']
        pooled_mass += row['total_mass']
        pooled_gold += row['gold']
    micro = _aggregate_micro(per_pair_rows)
    assert micro['e_tp'] == pytest.approx(pooled_tp)
    assert micro['total_mass'] == pytest.approx(pooled_mass)
    assert micro['gold'] == pooled_gold
    f1_pooled = 2 * pooled_tp / (pooled_mass + pooled_gold)
    assert _f1(micro['e_tp'], micro['total_mass'], micro['gold']) == \
        pytest.approx(f1_pooled)


# ----- recover any derivable quantity from the sparse stats --------------

def test_can_derive_presence_f1_from_pool():
    """Pool is enough to compute presence F1 by identity."""
    rng = np.random.default_rng(11)
    p = rng.uniform(size=(5, 7))
    truth = {(i, j) for i in range(5) for j in range(7)
             if rng.uniform() < 0.2}
    r = expected_pair_f1(p, truth)
    f1 = 2 * r['e_tp'] / (r['total_mass'] + r['gold'])
    assert 0.0 <= f1 <= 1.0


def test_can_derive_confusion_matrix_from_pool():
    """The four cells of the confusion matrix are all recoverable."""
    rng = np.random.default_rng(17)
    Li, Lj = 4, 6
    p = rng.uniform(size=(Li, Lj))
    truth = {(i, j) for i in range(Li) for j in range(Lj)
             if rng.uniform() < 0.2}
    r = expected_pair_f1(p, truth)
    # Identities:
    e_fp = r['total_mass'] - r['e_tp']
    e_fn = r['gold'] - r['e_tp']
    e_tn = r['n_cells'] - r['total_mass'] - r['gold'] + r['e_tp']
    # All four are non-negative (modulo float noise).
    assert e_fp >= -1e-9
    assert e_fn >= -1e-9
    assert e_tn >= -1e-9
    # And they sum to n_cells.
    assert r['e_tp'] + e_fp + e_fn + e_tn == pytest.approx(r['n_cells'])

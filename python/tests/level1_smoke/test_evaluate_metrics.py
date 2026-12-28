"""Tests for centralized evaluation metrics module."""

import numpy as np
import pytest
from tkfmixdom.jax.evaluate.metrics import (
    needleman_wunsch_identity, nw_metrics,
    root_accuracy, sp_score, tc_score,
    domain_accuracy, frag_accuracy, class_accuracy,
)


class TestNeedlemanWunsch:
    def test_identical_sequences(self):
        seq = [0, 1, 2, 3, 4]
        identity, aligned, matches = needleman_wunsch_identity(seq, seq)
        assert identity == 1.0
        assert matches == 5
        assert aligned == 5

    def test_empty_sequence(self):
        identity, aligned, matches = needleman_wunsch_identity([], [1, 2, 3])
        assert identity == 0.0
        assert matches == 0

    def test_completely_different(self):
        identity, aligned, matches = needleman_wunsch_identity(
            [0, 1, 2], [3, 4, 5])
        assert matches == 0

    def test_partial_match(self):
        identity, aligned, matches = needleman_wunsch_identity(
            [0, 1, 2, 3], [0, 1, 5, 3])
        assert matches == 3  # 0, 1, 3 match


class TestNWMetrics:
    def test_perfect_prediction(self):
        seq = [0, 1, 2, 3, 4]
        m = nw_metrics(seq, seq)
        assert m['nw_accuracy'] == 1.0
        assert m['nw_precision'] == 1.0
        assert m['nw_recall'] == 1.0
        assert m['nw_f1'] == 1.0
        assert m['nw_matches'] == 5

    def test_shorter_prediction(self):
        m = nw_metrics([0, 1, 2], [0, 1, 2, 3, 4])
        assert m['nw_recall'] < 1.0  # can't recall all 5 from 3
        assert m['nw_precision'] == 1.0  # all 3 predicted are correct

    def test_returns_dict(self):
        m = nw_metrics([0], [0])
        assert set(m.keys()) == {
            'nw_accuracy', 'nw_precision', 'nw_recall', 'nw_f1',
            'nw_matches', 'nw_aligned'}


class TestRootAccuracy:
    def test_perfect(self):
        pred = np.array([0, 1, 2, 3])
        true = np.array([0, 1, 2, 3])
        assert root_accuracy(pred, true) == 1.0

    def test_half_correct(self):
        pred = np.array([0, 1, 9, 9])
        true = np.array([0, 1, 2, 3])
        assert root_accuracy(pred, true) == 0.5

    def test_with_mask(self):
        pred = np.array([0, 1, 9, 9])
        true = np.array([0, 1, 2, 3])
        mask = np.array([True, True, False, False])
        assert root_accuracy(pred, true, mask) == 1.0

    def test_empty(self):
        assert root_accuracy(np.array([]), np.array([])) == 0.0


class TestSPScore:
    def test_identical_alignment(self):
        msa = {
            'A': np.array([0, 1, -1, 2]),
            'B': np.array([0, -1, 1, 2]),
        }
        assert sp_score(msa, msa) == 1.0

    def test_single_sequence(self):
        msa = {'A': np.array([0, 1, 2])}
        assert sp_score(msa, msa) == 0.0


class TestTCScore:
    def test_identical_alignment(self):
        msa = {
            'A': np.array([0, 1, 2]),
            'B': np.array([3, 4, 5]),
        }
        assert tc_score(msa, msa) == 1.0


class TestAnnotationAccuracy:
    def test_domain_accuracy(self):
        pred = np.array([0, 0, 1, 1, 2])
        true = np.array([0, 0, 1, 2, 2])
        assert domain_accuracy(pred, true) == pytest.approx(4 / 5)

    def test_frag_accuracy_perfect(self):
        arr = np.array([0, 0, 1, 1])
        assert frag_accuracy(arr, arr) == 1.0

    def test_class_accuracy_length_mismatch(self):
        assert class_accuracy(np.array([0, 1]), np.array([0])) == 0.0

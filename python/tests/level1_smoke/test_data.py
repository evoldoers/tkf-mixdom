"""Tests for data.py utility functions (offline only, no network)."""

import numpy as np
import os
import tempfile
import pytest

from tkfmixdom.jax.util.io import seq_to_int
from tkfmixdom.jax.util.data import prepare_sequence_pairs


def test_prepare_sequence_pairs_basic():
    """Prepare pairs from a simple dict."""
    seqs = {
        "A": np.array([0, 1, 2]),
        "B": np.array([0, 1]),
        "C": np.array([2, 3]),
    }
    pairs = prepare_sequence_pairs(seqs)
    assert len(pairs) == 3  # (A,B), (A,C), (B,C)
    names = [(p[0], p[1]) for p in pairs]
    assert ("A", "B") in names
    assert ("A", "C") in names
    assert ("B", "C") in names


def test_prepare_sequence_pairs_max():
    """max_pairs limits the number returned."""
    seqs = {f"s{i}": np.array([0, 1]) for i in range(10)}
    pairs = prepare_sequence_pairs(seqs, max_pairs=5)
    assert len(pairs) == 5


def test_prepare_sequence_pairs_empty():
    """Empty sequences are skipped."""
    seqs = {
        "A": np.array([0, 1]),
        "B": np.array([], dtype=np.int32),
        "C": np.array([2]),
    }
    pairs = prepare_sequence_pairs(seqs)
    # Only (A,C) — B is empty
    assert len(pairs) == 1
    assert pairs[0][0] == "A" and pairs[0][1] == "C"


def test_prepare_sequence_pairs_single():
    """Single sequence yields no pairs."""
    seqs = {"A": np.array([0, 1])}
    pairs = prepare_sequence_pairs(seqs)
    assert len(pairs) == 0

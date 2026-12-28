"""Tests for the coarse-grained RNA base pair context system."""

import numpy as np
import pytest
from tkfmixdom.jax.core.rna import (
    classify_basepair, is_canonical, context_name, pair_for_context,
    N_CONTEXT, CTX_AU, CTX_CG, CTX_GC, CTX_UA, CTX_GU, CTX_UG, CTX_NN,
    CONTEXT_NAMES, N_NUC,
)

A, C, G, U = 0, 1, 2, 3


class TestClassifyBasepair:
    def test_watson_crick_pairs(self):
        assert classify_basepair(A, U) == CTX_AU
        assert classify_basepair(U, A) == CTX_UA
        assert classify_basepair(C, G) == CTX_CG
        assert classify_basepair(G, C) == CTX_GC

    def test_wobble_pairs(self):
        assert classify_basepair(G, U) == CTX_GU
        assert classify_basepair(U, G) == CTX_UG

    def test_noncanonical_pairs(self):
        noncanonical = [(A, A), (A, C), (A, G), (C, A), (C, C), (C, U),
                        (G, A), (G, G), (U, C), (U, U)]
        for left, right in noncanonical:
            assert classify_basepair(left, right) == CTX_NN, \
                f"({left},{right}) should be NN"

    def test_out_of_range(self):
        assert classify_basepair(-1, 0) == CTX_NN
        assert classify_basepair(0, -1) == CTX_NN
        assert classify_basepair(4, 0) == CTX_NN

    def test_exactly_7_classes(self):
        assert N_CONTEXT == 7

    def test_exhaustive_classification(self):
        """All 16 dinucleotide pairs classified, exactly 6 are canonical."""
        canonical_count = 0
        for a in range(N_NUC):
            for b in range(N_NUC):
                ctx = classify_basepair(a, b)
                assert 0 <= ctx < N_CONTEXT
                if ctx != CTX_NN:
                    canonical_count += 1
        assert canonical_count == 6


class TestIsCanonical:
    def test_canonical(self):
        assert is_canonical(A, U)
        assert is_canonical(G, U)

    def test_noncanonical(self):
        assert not is_canonical(A, A)
        assert not is_canonical(C, U)


class TestContextHelpers:
    def test_context_names(self):
        assert len(CONTEXT_NAMES) == N_CONTEXT
        assert context_name(CTX_AU) == 'AU'
        assert context_name(CTX_NN) == 'NN'

    def test_pair_for_context_canonical(self):
        assert pair_for_context(CTX_AU) == (A, U)
        assert pair_for_context(CTX_GU) == (G, U)

    def test_pair_for_context_nn(self):
        assert pair_for_context(CTX_NN) is None

    def test_roundtrip(self):
        """classify(pair_for_context(ctx)) == ctx for all canonical contexts."""
        for ctx in range(N_CONTEXT - 1):  # skip NN
            pair = pair_for_context(ctx)
            assert classify_basepair(*pair) == ctx

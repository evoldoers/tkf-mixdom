"""MEA progressive alignment + refinement: DP optimality on a toy matrix, valid monotone column
assignments, and the refinement objective never decreasing."""
import numpy as np
from tkfmixdom.jax.tree.fsa_anneal import progressive_mea_align, _mea_dp, _score_alignment


def test_mea_dp_identity():
    sc, pairs = _mea_dp(np.eye(5) * 0.9)
    assert abs(sc - 4.5) < 1e-9 and pairs == [(i, i) for i in range(5)]


def _toy_family(seed=1, n=6, L=40):
    rng = np.random.default_rng(seed)
    cols = [np.sort(rng.choice(L, size=rng.integers(25, 35), replace=False)) for _ in range(n)]
    lens = [len(c) for c in cols]
    pp = {}
    for x in range(n):
        for y in range(x + 1, n):
            P = np.zeros((lens[x], lens[y]))
            for a, ca in enumerate(cols[x]):
                for b, cb in enumerate(cols[y]):
                    if ca == cb: P[a, b] = 0.8
                    elif abs(ca - cb) == 1: P[a, b] = 0.05
            pp[(x, y)] = P
    return n, lens, pp


def test_progressive_valid_and_refinement_monotone():
    n, lens, pp = _toy_family()
    ca0, _ = progressive_mea_align(n, lens, pp)
    for c in ca0:
        assert np.all(np.diff(c) > 0)
    s0 = _score_alignment(ca0, lens, pp)
    ca1, _ = progressive_mea_align(n, lens, pp, refine_iters=30)
    s1 = _score_alignment(ca1, lens, pp)
    assert s1 >= s0 - 1e-9
    for c in ca1:
        assert np.all(np.diff(c) > 0)

"""Annotation masks and banding, as the spec defines them."""
import numpy as np
from vgm import NSTATE, DELTA, F_STATES, G_STATES, ST_S, ST_E, M_, I_, D_

# label of each state as seen by the ancestor (states that consume an x symbol)
LABEL_X = {}
LABEL_Y = {}
LABEL_X[F_STATES[M_]] = 'F'; LABEL_X[F_STATES[D_]] = 'F'
LABEL_Y[F_STATES[M_]] = 'F'; LABEL_Y[F_STATES[I_]] = 'F'
for p in (1, 2, 3):
    LABEL_X[G_STATES[(M_, p)]] = ('G', p)
    LABEL_X[G_STATES[(D_, p)]] = ('G', p)
    LABEL_Y[G_STATES[(M_, p)]] = ('G', p)
    LABEL_Y[G_STATES[(I_, p)]] = ('G', p)
LABELS = ['F', ('G', 1), ('G', 2), ('G', 3)]


def annotation_mask(n, m, ann_x=None, ann_y=None, as_sets=False):
    """mask[state, i, j] in {0,1} implementing spec eq:annotmask.

    ann_x[i] (0-based over x positions) is the SET of labels permitted at that
    position, drawn from LABELS; None means unconstrained. A bare label is
    accepted as shorthand for the singleton. Likewise ann_y. The whole-label-set
    (or None) is unconstrained, which is how "coding, frame unknown" --
    {(G,1),(G,2),(G,3)} -- becomes expressible.

    as_sets is accepted for callers that want to be explicit; the behaviour is
    the same either way.
    """
    def _as_set(a):
        if a is None:
            return None
        # A LABEL IS ITSELF A TUPLE -- ('G', 1) -- so "is it a collection?" must
        # ask whether it is a known label FIRST, or ('G', 1) is read as the
        # two-element set {'G', 1}.
        if a in LABELS:
            s = {a}
        elif isinstance(a, (list, tuple, set, frozenset)):
            s = set(a)
        else:
            s = {a}
        unknown = s - set(LABELS)
        if unknown:
            raise ValueError(
                f"annotation {a!r} is not a label in {LABELS} nor a set of them"
                f" (unrecognised: {sorted(map(str, unknown))})")
        if not s:
            raise ValueError("empty annotation set: no label is permitted, so Z = 0")
        return s

    mask = np.ones((NSTATE, n + 1, m + 1))
    if ann_x is not None:
        for i in range(1, n + 1):
            a = _as_set(ann_x[i - 1])
            if a is None:
                continue
            for v in range(NSTATE):
                if DELTA[v][0] == 1 and LABEL_X.get(v) not in a:
                    mask[v, i, :] = 0.0
    if ann_y is not None:
        for j in range(1, m + 1):
            a = _as_set(ann_y[j - 1])
            if a is None:
                continue
            for v in range(NSTATE):
                if DELTA[v][1] == 1 and LABEL_Y.get(v) not in a:
                    mask[v, :, j] = 0.0
    return mask


def annotation_mask_from_string(n, m, sx=None, sy=None):
    """The annotation half of the encoded alphabet (spec sec:alphabet): build
    the eq:annotmask mask from annotation-encoded strings. The NUCLEOTIDE half
    (ambiguity) is NOT handled here -- see the warning in sec:alphabet."""
    import alphabet as _A
    f = lambda s: None if s is None else [
        (None if len(_A.label_set(c)) == 4 else _A.label_set(c)) for c in s]
    return annotation_mask(n, m, f(sx), f(sy))


def band_mask(n, m, path, B):
    """Cells within Chebyshev radius B of any cell of the guide path, as a
    per-row window [lo(i), hi(i)] made monotone NON-DECREASING in i:
    a backward min-scan on lo and a forward max-scan on hi (spec eq:band).
    Both scans only widen the band.  Asserts the overlap condition
    lo(i+1) <= hi(i) of spec eq:bandconnect."""
    INF = m + 1
    lo = np.full(n + 1, INF, dtype=int)
    hi = np.full(n + 1, -1, dtype=int)
    for (i, j) in path:
        for di in range(-B, B + 1):
            ii = i + di
            if 0 <= ii <= n:
                lo[ii] = min(lo[ii], max(0, j - B))
                hi[ii] = max(hi[ii], min(m, j + B))
    lo[0] = 0
    hi[n] = m
    for i in range(n - 1, -1, -1):          # lo non-decreasing: backward min
        lo[i] = min(lo[i], lo[i + 1])
    for i in range(1, n + 1):               # hi non-decreasing: forward max
        hi[i] = max(hi[i], hi[i - 1])
    for i in range(n + 1):
        assert lo[i] <= hi[i], (i, lo[i], hi[i])
        if i < n:
            # spec eq:bandconnect. Row i+1 is reachable from row i by a DELETE
            # (j -> j, needs j in both windows) or a MATCH (j -> j+1, needs
            # j+1 in row i+1's window), so the condition is lo(i+1) <= hi(i)+1,
            # NOT lo(i+1) <= hi(i): the latter wrongly rejects the B=0 band
            # along a guide that starts with a match.
            assert lo[i + 1] <= hi[i] + 1, ("band is disconnected", i, lo[i + 1], hi[i])
    # spec lem:wavefront -- with lo, hi non-decreasing, i + lo(i) and i + hi(i)
    # are STRICTLY increasing, so the rows active on each anti-diagonal k = i + j
    # form a contiguous interval. This is what lets the banded DP be swept as a
    # vectorised wavefront, and it is the cheapest guard against a
    # mis-monotonised band.
    a, b = lo + np.arange(n + 1), hi + np.arange(n + 1)
    assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0), "band not monotone"
    mask = np.zeros((NSTATE, n + 1, m + 1))
    for i in range(n + 1):
        mask[:, i, lo[i]:hi[i] + 1] = 1.0
    return mask, lo, hi


def wavefront(lo, hi, k):
    """The contiguous run of rows active on anti-diagonal k = i + j
    (spec lem:wavefront). Returns (i_min, i_max) inclusive, or None."""
    n = len(lo) - 1
    act = [i for i in range(n + 1) if lo[i] <= k - i <= hi[i]]
    if not act:
        return None
    assert act == list(range(act[0], act[-1] + 1)), ("wavefront not contiguous", k, act)
    return act[0], act[-1]


def diag_window(n, m, path, B):
    """The anti-diagonal form of the band (spec lem:bandequiv): for each
    k = i + j, the offsets delta = i - j within 2B of the guide's own offset
    delta_g(k) there. For a contiguous monotone guide this is the SAME SET as
    band_mask's row window; it is written out separately so the tests can
    assert that, and because it is the natural layout for the wavefront sweep.
    Returns {k: (delta_lo, delta_hi)}."""
    lo, hi = {}, {}
    for (i, j) in path:
        k, d = i + j, i - j
        lo[k] = min(lo.get(k, d), d)
        hi[k] = max(hi.get(k, d), d)
    ks = sorted(lo)
    for k in range(n + m + 1):          # a match move skips a diagonal
        if k in lo:
            continue
        a = max((q for q in ks if q < k), default=ks[0])
        b = min((q for q in ks if q > k), default=ks[-1])
        lo[k], hi[k] = min(lo[a], lo[b]), max(hi[a], hi[b])
    return {k: (lo[k] - 2 * B, hi[k] + 2 * B) for k in range(n + m + 1)}


def diag_window_cells(n, m, path, B):
    out = set()
    for k, (dlo, dhi) in diag_window(n, m, path, B).items():
        for d in range(dlo, dhi + 1):
            if (k - d) % 2:
                continue
            i, j = (k + d) // 2, (k - d) // 2
            if 0 <= i <= n and 0 <= j <= m:
                out.add((i, j))
    return out

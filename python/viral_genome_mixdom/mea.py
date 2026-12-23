"""Consistency transform and progressive MEA decoding, with the strict
frame-preserving variants of spec sec:frame / sec:framemachine.

Label-resolved pairwise posteriors are held as P[(x,y)] of shape (4, nx, ny),
the leading axis indexed by annot.LABELS = [F, (G,1), (G,2), (G,3)].
"""
import numpy as np
from annot import LABELS, LABEL_X, LABEL_Y
from vgm import NSTATE, F_STATES, G_STATES, M_
import validate

LAB_IX = {lab: i for i, lab in enumerate(LABELS)}
NEG = -np.inf


def label_posteriors(fbout, n, m):
    """Spec eq:labelpost: split the match posterior by label. A match state
    fixes ONE label for both residues, so this is just a refusal to sum."""
    post = fbout['post']
    P = np.zeros((len(LABELS), n, m))
    P[LAB_IX['F']] = post[F_STATES[M_], 1:, 1:]
    for p in (1, 2, 3):
        P[LAB_IX[('G', p)]] = post[G_STATES[(M_, p)], 1:, 1:]
    return P


# ------------------------------------------------------------- consistency
# There are TWO transforms, with DIFFERENT return types, and no flag joining
# them. eq:consistency is defined on the scalar match posterior and admits NO
# exact label-resolved lift: a cross term P^xz(l1) P^zy(l2) with l1 != l2 has
# no label to attribute its result to. An earlier version of this file computed
# the scalar product and then redistributed it across the label axis in
# proportion to the direct term. That is not eq:consistency: wherever the direct
# term is zero the share is zero, so the whole contribution was discarded --
# and those are exactly the cells the transform exists to populate (no direct
# support, support acquired through an intermediate). It agreed with
# eq:consistency only when every sequence was committed, or none was.


def consistency_blind(P, seqs, iters=2):
    """Spec eq:consistency, on the SCALAR match posterior. Returns (nx, ny).

    Accepts label-resolved (4, nx, ny) input and sums it first."""
    S = {k: (v.sum(0) if np.ndim(v) == 3 else v) for k, v in P.items()}

    def get(d, x, y):
        return d[(x, y)] if (x, y) in d else d[(y, x)].T

    ns = len(seqs)
    for _ in range(iters):
        new = {}
        for (x, y) in S:
            acc = 2.0 * get(S, x, y)
            for z in seqs:
                if z not in (x, y):
                    acc = acc + get(S, x, z) @ get(S, z, y)
            new[(x, y)] = acc / ns
        S = new
    return S


def consistency_frame(P, seqs, iters=2):
    """Spec eq:consistency-frame: the transform run WITHIN each label, so that
    x_i -> z_k -> y_j contributes only when all three share a label. Returns
    (4, nx, ny), which is what the frame decoder consumes."""
    def get(d, x, y):
        return d[(x, y)] if (x, y) in d else np.swapaxes(d[(y, x)], 1, 2)

    ns = len(seqs)
    for _ in range(iters):
        new = {}
        for (x, y) in P:
            acc = 2.0 * get(P, x, y)
            for z in seqs:
                if z not in (x, y):
                    A, B = get(P, x, z), get(P, z, y)
                    acc = acc + np.stack([A[l] @ B[l] for l in range(len(LABELS))])
            new[(x, y)] = acc / ns
        P = new
    return P


# ---------------------------------------------------------------- profiles
class Profile:
    """cols[c, s] is the residue index of sequence s in column c, or -1.
    labels[c] is the column's committed label."""

    def __init__(self, cols, labels, members):
        self.cols = np.asarray(cols, dtype=int)
        self.labels = list(labels)
        self.members = list(members)
        assert self.cols.shape[0] == len(self.labels)

    @staticmethod
    def leaf(s, labels, n_total):
        n = len(labels)
        cols = -np.ones((n, n_total), dtype=int)
        cols[np.arange(n), s] = np.arange(n)
        return Profile(cols, labels, [s])

    def __len__(self):
        return self.cols.shape[0]


def profile_score(A, B, P):
    """Spec eq:profscore, kept label-resolved: S[l, a, b]."""
    S = np.zeros((len(LABELS), len(A), len(B)))
    for x in A.members:
        ia = A.cols[:, x]
        for y in B.members:
            jb = B.cols[:, y]
            Pxy = P[(x, y)] if (x, y) in P else np.swapaxes(P[(y, x)], 1, 2)
            ok_a, ok_b = ia >= 0, jb >= 0
            sub = Pxy[:, ia[ok_a], :][:, :, jb[ok_b]]
            S[np.ix_(np.arange(len(LABELS)), np.flatnonzero(ok_a),
                     np.flatnonzero(ok_b))] += sub
    return S


def _merge(A, B, path, n_total):
    """path is a list of (a, b) with -1 for 'gapped in that profile'."""
    cols, labels = [], []
    for (a, b) in path:
        col = -np.ones(n_total, dtype=int)
        if a >= 0:
            col = np.where(A.cols[a] >= 0, A.cols[a], col)
            labels.append(A.labels[a])
        if b >= 0:
            col = np.where(B.cols[b] >= 0, B.cols[b], col)
            if a < 0:
                labels.append(B.labels[b])
        cols.append(col)
    return Profile(np.array(cols), labels, A.members + B.members)


# ------------------------------------------------------------- plain MEA DP
def mea_dp(Sigma):
    """Spec eq:meadp on the annotation-blind score Sigma[a, b]."""
    kA, kB = Sigma.shape
    F = np.zeros((kA + 1, kB + 1))
    for a in range(kA + 1):
        for b in range(kB + 1):
            if a == 0 and b == 0:
                continue
            best = NEG
            if a and b:
                best = max(best, F[a-1, b-1] + Sigma[a-1, b-1])
            if a:
                best = max(best, F[a-1, b])
            if b:
                best = max(best, F[a, b-1])
            F[a, b] = best
    a, b, path = kA, kB, []
    while a or b:
        if a and b and np.isclose(F[a, b], F[a-1, b-1] + Sigma[a-1, b-1]):
            path.append((a-1, b-1)); a -= 1; b -= 1
        elif a and np.isclose(F[a, b], F[a-1, b]):
            path.append((a-1, -1)); a -= 1
        else:
            path.append((-1, b-1)); b -= 1
    return F[kA, kB], path[::-1]


# -------------------------------------------- frame-preserving MEA: units
def frame_mea_units(A, B, S):
    """Spec sec:framemachine, unit form: the ordinary MEA DP run over UNITS
    (one F column, or a codon triple), matching only like with like."""
    ua, ub = validate.codon_units(A.labels), validate.codon_units(B.labels)

    def sc(i, j):                       # score of matching unit i of A to j of B
        ka, ia = ua[i]; kb, jb = ub[j]
        if ka != kb:
            return NEG
        if ka == 'F':
            return S[LAB_IX['F'], ia, jb]
        return sum(S[LAB_IX[('G', p)], ia + p - 1, jb + p - 1] for p in (1, 2, 3))

    nA, nB = len(ua), len(ub)
    F = np.full((nA + 1, nB + 1), NEG)
    F[0, 0] = 0.0
    for i in range(nA + 1):
        for j in range(nB + 1):
            if i == 0 and j == 0:
                continue
            best = NEG
            if i and j:
                s = sc(i-1, j-1)
                if s > NEG:
                    best = max(best, F[i-1, j-1] + s)
            if i:
                best = max(best, F[i-1, j])
            if j:
                best = max(best, F[i, j-1])
            F[i, j] = best
    # traceback, then expand units into columns
    i, j, moves = nA, nB, []
    while i or j:
        if i and j and sc(i-1, j-1) > NEG and \
                np.isclose(F[i, j], F[i-1, j-1] + sc(i-1, j-1)):
            moves.append((i-1, j-1)); i -= 1; j -= 1
        elif i and F[i-1, j] == F[i, j]:
            moves.append((i-1, -1)); i -= 1
        else:
            moves.append((-1, j-1)); j -= 1
    path = []
    for (i, j) in moves[::-1]:
        ka, ia = ua[i] if i >= 0 else (None, None)
        kb, jb = ub[j] if j >= 0 else (None, None)
        width = 3 if (ka == 'G' or kb == 'G') else 1
        for d in range(width):
            path.append((ia + d if i >= 0 else -1, jb + d if j >= 0 else -1))
    return F[nA, nB], path


# ------------------------------- frame-preserving MEA: automaton-augmented
def frame_mea_colauto(A, B, S):
    """*** INSUFFICIENT -- kept as a negative control. ***

    Carries sec:valid's column automaton through the MEA DP as a per-column
    phase state F[a, b, phi].  This enforces that the COLUMN LABEL STRING is
    valid, which is necessary but NOT sufficient for frame preservation: a
    profile's own codon may still be split across non-adjacent columns, with
    that profile gapped in between.  See check9 for the 3-vs-6 counterexample
    on which this scores 2.0 where the correct answer is 1.0."""
    def nxt(phi, lab):
        if lab == 'F':
            return 0 if phi == 0 else None
        p = lab[1]
        return (p % 3) if phi == p - 1 else None
    return _auto_dp(A, B, S, states=[(p,) for p in range(3)],
                    start=(0,), accept=(0,),
                    step=lambda st, lab, who: (lambda q: None if q is None else (q,))(
                        nxt(st[0], lab)))


def frame_mea_auto(A, B, S):
    """The frame machine stated as an automaton (spec eq:framemachine).

    The state is (phi, inA, inB): phi is the column phase, and inA / inB record
    whether that profile has started a codon and so MUST contribute to the next
    column.  Tracking phi alone is not enough (see frame_mea_colauto).  This is
    an independent construction of frame_mea_units, kept so the two can be
    checked against each other."""
    def step(st, lab, who):
        phi, inA, inB = st
        a_in, b_in = ('A' in who), ('B' in who)
        # a profile that is mid-codon must contribute to this column
        if (inA and not a_in) or (inB and not b_in):
            return None
        if lab == 'F':
            return (0, 0, 0) if phi == 0 else None
        p = lab[1]
        if phi != p - 1:
            return None
        cont = 1 if p < 3 else 0
        return (p % 3, cont if a_in else 0, cont if b_in else 0)
    return _auto_dp(A, B, S, states=None, start=(0, 0, 0), accept=(0, 0, 0),
                    step=step)


def _auto_dp(A, B, S, states, start, accept, step):
    """Generic automaton-augmented MEA DP; `step(state, label, who)` returns the
    successor state or None, with `who` the set of profiles contributing."""
    kA, kB = len(A), len(B)
    best = {(0, 0, start): 0.0}
    bt = {}
    order = sorted(((a, b) for a in range(kA + 1) for b in range(kB + 1)))
    for (a, b) in order:
        for key in [k for k in list(best) if k[0] == a and k[1] == b]:
            cur = best[key]; st = key[2]
            cands = []
            if a < kA and b < kB and A.labels[a] == B.labels[b]:
                cands.append((a + 1, b + 1, A.labels[a], 'AB',
                              S[LAB_IX[A.labels[a]], a, b], 'M'))
            if a < kA:
                cands.append((a + 1, b, A.labels[a], 'A', 0.0, 'D'))
            if b < kB:
                cands.append((a, b + 1, B.labels[b], 'B', 0.0, 'I'))
            for (na, nb, lab, who, sc, mv) in cands:
                q = step(st, lab, who)
                if q is None:
                    continue
                k2 = (na, nb, q)
                if best.get(k2, NEG) < cur + sc:
                    best[k2] = cur + sc
                    bt[k2] = (a, b, st, mv)
    final = (kA, kB, accept)
    if final not in best:
        return NEG, []
    path, cell = [], final
    while cell != (0, 0, start):
        a, b, st, mv = bt[cell]
        path.append((a if mv in 'MD' else -1, b if mv in 'MI' else -1))
        cell = (a, b, st)
    return best[final], path[::-1]


# -------------------------------------------------------------- progressive
def progressive(order, leaves, P, n_total, frame=False, method='units'):
    """Merge profiles in the given order (a placeholder for the BioNJ guide
    tree of spec sec:guidetree, which is NOT implemented here)."""
    prof = leaves[order[0]]
    for k in order[1:]:
        S = profile_score(prof, leaves[k], P)
        if frame:
            f = frame_mea_units if method == 'units' else frame_mea_auto
            _, path = f(prof, leaves[k], S)
        else:
            _, path = mea_dp(S.sum(0))
        prof = _merge(prof, leaves[k], path, n_total)
    return prof


def rows(prof, n_total):
    """The MSA as a list of per-sequence column->residue lists."""
    return [prof.cols[:, s] for s in range(n_total)]

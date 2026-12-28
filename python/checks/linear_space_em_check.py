#!/usr/bin/env python3
"""Checks for the two propositions of supplement section 'Linear-memory
Baum-Welch for the collapsed Pair HMM' (``tkf/linear-space-em.tex``).

Both results are about a pair HMM's alignment lattice and hold for any pair
HMM, so they are checked on small random machines where brute force is
available, and then on a TKF92 pair HMM at the committed Pfam training-split
fit, which is where the quoted figures come from.

1. Proposition (tangent recursion).  The auxiliary recursion that rides along
   with the forward pass returns ``d log P(x,y) / d log theta``, the expected
   number of uses of ``theta``.  Checked against exhaustive path enumeration
   and against a central finite difference.

2. Proposition (crossing bound) and its corollary.  For ``i0 < i < i1``,

       zeta(i,j) <= min( sum_{j'<=j} zeta(i0,j'),  sum_{j'>=j} zeta(i1,j') )

   where ``zeta(i,j)`` is the posterior that the state path visits lattice
   cell ``(i,j)``, summed over EVERY state including Start and End.  Checked
   on every interior cell of every block of every random machine, together
   with the claim that the surviving set is an interval in ``j``.

   Dropping Start from that sum makes the bound false at ``i0 = 0``; the run
   reports how many cells it fails on, since that is the one subtlety in the
   proof.

Run: ``python3 python/experiments/linear_space_em_check.py``
No JAX, no repo imports; numpy only, so it stands alone as a check on the
written mathematics rather than on the library.
"""
from __future__ import annotations

import numpy as np

S, M, I, D, E = 0, 1, 2, 3, 4
EMIT = (M, I, D)
ALL_STATES = (S, M, I, D, E)
STEP = {S: (0, 0), M: (1, 1), I: (0, 1), D: (1, 0), E: (0, 0)}


# --------------------------------------------------------------------------
# small random pair HMMs, with exact DP and brute force
# --------------------------------------------------------------------------

def random_model(rng, n_letter=3):
    """A random pair HMM on {S,M,I,D,E}; rows S,M,I,D are stochastic."""
    T = np.zeros((5, 5))
    for s in (S, M, I, D):
        w = rng.random(4) + 0.05
        T[s, M], T[s, I], T[s, D], T[s, E] = w / w.sum()
    T[E, E] = 1.0
    def norm(a):
        return a / a.sum()
    eM = norm(rng.random((n_letter, n_letter)) + 0.05)
    eI = norm(rng.random(n_letter) + 0.05)
    eD = norm(rng.random(n_letter) + 0.05)
    return T, eM, eI, eD


def emit(s, x, y, i, j, eM, eI, eD):
    """Emission weight for entering state s at lattice cell (i, j)."""
    if s == M:
        return eM[x[i - 1], y[j - 1]]
    if s == I:
        return eI[y[j - 1]]
    if s == D:
        return eD[x[i - 1]]
    return 1.0


def forward(T, eM, eI, eD, x, y):
    Lx, Ly = len(x), len(y)
    F = np.zeros((Lx + 1, Ly + 1, 5))
    F[0, 0, S] = 1.0
    for i in range(Lx + 1):
        for j in range(Ly + 1):
            for s in EMIT:
                di, dj = STEP[s]
                if i - di < 0 or j - dj < 0:
                    continue
                F[i, j, s] = emit(s, x, y, i, j, eM, eI, eD) * sum(
                    F[i - di, j - dj, u] * T[u, s] for u in (S, M, I, D))
    Z = sum(F[Lx, Ly, u] * T[u, E] for u in (S, M, I, D))
    return F, Z


def backward(T, eM, eI, eD, x, y):
    Lx, Ly = len(x), len(y)
    B = np.zeros((Lx + 1, Ly + 1, 5))
    for i in range(Lx, -1, -1):
        for j in range(Ly, -1, -1):
            for s in (S, M, I, D):
                tot = T[s, E] if (i == Lx and j == Ly) else 0.0
                for v in EMIT:
                    di, dj = STEP[v]
                    ni, nj = i + di, j + dj
                    if ni > Lx or nj > Ly:
                        continue
                    tot += (T[s, v] * emit(v, x, y, ni, nj, eM, eI, eD)
                            * B[ni, nj, v])
                B[i, j, s] = tot
    return B


def enumerate_paths(T, eM, eI, eD, x, y):
    """Every state path with its weight and its list of transitions."""
    Lx, Ly = len(x), len(y)
    out = []

    def rec(i, j, s, w, trans):
        if i == Lx and j == Ly:
            out.append((w * T[s, E], trans + [(s, E)]))
        for v in EMIT:
            di, dj = STEP[v]
            ni, nj = i + di, j + dj
            if ni > Lx or nj > Ly:
                continue
            rec(ni, nj, v,
                w * T[s, v] * emit(v, x, y, ni, nj, eM, eI, eD),
                trans + [(s, v)])

    rec(0, 0, S, 1.0, [])
    return out


def tangent_pass(T, eM, eI, eD, x, y, a, b):
    """The auxiliary recursion of the supplement, specialised to theta =
    T[a, b].  Returns (dP/dlog theta, P)."""
    Lx, Ly = len(x), len(y)
    F = np.zeros((Lx + 1, Ly + 1, 5))
    G = np.zeros((Lx + 1, Ly + 1, 5))
    F[0, 0, S] = 1.0
    for i in range(Lx + 1):
        for j in range(Ly + 1):
            for s in EMIT:
                di, dj = STEP[s]
                if i - di < 0 or j - dj < 0:
                    continue
                e = emit(s, x, y, i, j, eM, eI, eD)
                F[i, j, s] = e * sum(F[i - di, j - dj, u] * T[u, s]
                                     for u in (S, M, I, D))
                acc = sum(G[i - di, j - dj, u] * T[u, s] for u in (S, M, I, D))
                if s == b:                      # d T[a,b] / d log T[a,b]
                    acc += F[i - di, j - dj, a] * T[a, b]
                G[i, j, s] = e * acc
    P = sum(F[Lx, Ly, u] * T[u, E] for u in (S, M, I, D))
    dP = sum(G[Lx, Ly, u] * T[u, E] for u in (S, M, I, D))
    if b == E:
        dP += F[Lx, Ly, a] * T[a, E]
    return dP, P


def check_tangent(seed=20261227, trials=6):
    rng = np.random.default_rng(seed)
    worst_bf = worst_fd = 0.0
    for _ in range(trials):
        T, eM, eI, eD = random_model(rng)
        x = rng.integers(0, 3, size=int(rng.integers(2, 5)))
        y = rng.integers(0, 3, size=int(rng.integers(2, 5)))
        paths = enumerate_paths(T, eM, eI, eD, x, y)
        _, P = forward(T, eM, eI, eD, x, y)
        assert abs(sum(w for w, _ in paths) - P) < 1e-12 * max(1.0, P)
        for a in (S, M, I, D):
            for b in (M, I, D, E):
                if T[a, b] == 0.0:
                    continue
                n_bf = sum(w * sum(1 for t in tr if t == (a, b))
                           for w, tr in paths) / P
                dP, _ = tangent_pass(T, eM, eI, eD, x, y, a, b)
                n_tan = dP / P
                h = 1e-6
                Tp, Tm = T.copy(), T.copy()
                Tp[a, b] *= np.exp(h)
                Tm[a, b] *= np.exp(-h)
                n_fd = (np.log(forward(Tp, eM, eI, eD, x, y)[1])
                        - np.log(forward(Tm, eM, eI, eD, x, y)[1])) / (2 * h)
                worst_bf = max(worst_bf, abs(n_tan - n_bf))
                worst_fd = max(worst_fd, abs(n_tan - n_fd))
    print(f"  max |tangent - brute-force count|   = {worst_bf:.3e}")
    print(f"  max |tangent - finite difference|   = {worst_fd:.3e}")
    assert worst_bf < 1e-10 and worst_fd < 1e-6
    print("  PASS")


def check_crossing_bound(seed=20261227, trials=60):
    rng = np.random.default_rng(seed)
    viol = non_interval = checked = 0
    viol_no_start = 0
    for _ in range(trials):
        T, eM, eI, eD = random_model(rng, n_letter=4)
        Lx, Ly = int(rng.integers(4, 12)), int(rng.integers(4, 12))
        x, y = rng.integers(0, 4, size=Lx), rng.integers(0, 4, size=Ly)
        F, P = forward(T, eM, eI, eD, x, y)
        B = backward(T, eM, eI, eD, x, y)
        G = F * B / P
        occ = G[:, :, ALL_STATES].sum(axis=2)
        occ_emit = G[:, :, EMIT].sum(axis=2)       # the unsound variant
        assert occ.max() < 1.0 + 1e-9, occ.max()
        for i0 in range(Lx):
            for i1 in range(i0 + 2, Lx + 1):
                bound = np.minimum(np.cumsum(occ[i0]),
                                   np.cumsum(occ[i1][::-1])[::-1])
                bad = np.minimum(np.cumsum(occ_emit[i0]),
                                 np.cumsum(occ_emit[i1][::-1])[::-1])
                for i in range(i0 + 1, i1):
                    checked += Ly + 1
                    viol += int(np.sum(occ[i] > bound + 1e-12))
                    viol_no_start += int(np.sum(occ[i] > bad + 1e-12))
                for eps in (1e-2, 1e-4, 1e-8):
                    k = np.flatnonzero(bound >= eps)
                    if k.size and k.size != k[-1] - k[0] + 1:
                        non_interval += 1
    print(f"  interior cells checked              = {checked}")
    print(f"  bound violations                    = {viol}")
    print(f"  violations if Start is dropped      = {viol_no_start}"
          "   (why the sum runs over every state)")
    print(f"  survivor sets that are not intervals= {non_interval}")
    assert viol == 0 and non_interval == 0
    assert viol_no_start > 0, "the Start-state subtlety should be visible"
    print("  PASS")


# --------------------------------------------------------------------------
# TKF92 at the committed fit: the figures quoted in the supplement remark
# --------------------------------------------------------------------------

def tkf92_pairhmm(lam, mu, r, t):
    """TKF92 pair HMM on {S,M,I,D,E}: fragment self-loop r over the TKF91
    link transitions built from alpha, beta, gamma."""
    al = np.exp(-mu * t)
    be = lam * (1 - np.exp((lam - mu) * t)) / (mu - lam * np.exp((lam - mu) * t))
    ga = 1 - (mu * be) / (lam * (1 - al))
    kap = lam / mu
    nxt = {S: (1 - be) * np.array([al, be / (1 - be), 1 - al]),
           M: (1 - be) * np.array([al, be / (1 - be), 1 - al]),
           I: (1 - be) * np.array([al, be / (1 - be), 1 - al]),
           D: (1 - ga) * np.array([al, ga / (1 - ga), 1 - al])}
    T = np.zeros((5, 5))
    for s in (S, M, I, D):
        new = kap * nxt[s]
        if s == S:
            v = new
        else:
            loop = np.zeros(3)
            loop[{M: 0, I: 1, D: 2}[s]] = r
            v = loop + (1 - r) * new
        T[s, M], T[s, I], T[s, D] = v
        T[s, E] = 1.0 - v.sum()
    T[E, E] = 1.0
    assert np.all(T > -1e-12) and np.allclose(T[:4].sum(1), 1.0)
    return T


def subst_model(n_letter, t, seed):
    rng = np.random.default_rng(seed)
    pi = rng.random(n_letter) + 0.3
    pi /= pi.sum()
    Q = np.outer(np.ones(n_letter), pi) - np.eye(n_letter)
    w, V = np.linalg.eig(Q)
    P = np.clip((V @ np.diag(np.exp(w * t)) @ np.linalg.inv(V)).real, 1e-12, None)
    return pi, P / P.sum(1, keepdims=True)


def scaled_fb(T, eM, eI, eD, x, y):
    """Row-scaled forward and backward, so the measurement survives at a few
    hundred residues.  Returns the visit posterior zeta[i, j]."""
    Lx, Ly = len(x), len(y)
    F = np.zeros((Lx + 1, Ly + 1, 5))
    lsF = np.zeros(Lx + 1)
    F[0, 0, S] = 1.0
    for j in range(1, Ly + 1):
        F[0, j, I] = eI[y[j - 1]] * (F[0, j - 1] @ T[:, I])
    sc = F[0].max()
    F[0] /= sc
    lsF[0] = np.log(sc)
    for i in range(1, Lx + 1):
        prev = F[i - 1]
        F[i, 1:, M] = eM[x[i - 1], y] * (prev[:-1] @ T[:, M])
        F[i, :, D] = eD[x[i - 1]] * (prev @ T[:, D])
        for j in range(1, Ly + 1):
            F[i, j, I] = eI[y[j - 1]] * (F[i, j - 1] @ T[:, I])
        sc = F[i].max()
        F[i] /= sc
        lsF[i] = lsF[i - 1] + np.log(sc)

    B = np.zeros((Lx + 1, Ly + 1, 5))
    lsB = np.zeros(Lx + 1)
    B[Lx, Ly, :] = T[:, E]
    for j in range(Ly - 1, -1, -1):
        B[Lx, j] = T[:, I] * eI[y[j]] * B[Lx, j + 1, I]
    sc = B[Lx].max()
    B[Lx] /= sc
    lsB[Lx] = np.log(sc)
    for i in range(Lx - 1, -1, -1):
        nxt = B[i + 1]
        B[i, :-1] = np.outer(eM[x[i], y] * nxt[1:, M], T[:, M])
        B[i] += np.outer(eD[x[i]] * nxt[:, D], T[:, D])
        for j in range(Ly - 1, -1, -1):
            B[i, j] += T[:, I] * eI[y[j]] * B[i, j + 1, I]
        sc = B[i].max()
        B[i] /= sc
        lsB[i] = lsB[i + 1] + np.log(sc)

    log_p = lsB[0] + np.log(B[0, 0, S])
    occ = np.array([(F[i] * B[i]).sum(1) * np.exp(lsF[i] + lsB[i] - log_p)
                    for i in range(Lx + 1)])
    return occ, log_p


def measure_pruning(seed=11):
    """Reproduce the figures of the supplement's remark."""
    n_letter, t = 20, 0.4
    lam, mu, r = 0.0311, 0.0317, 0.674       # python/params/best, Pfam v1 train
    T = tkf92_pairhmm(lam, mu, r, t)
    pi, P = subst_model(n_letter, t, seed=5)
    eM, eI, eD = pi[:, None] * P, pi.copy(), pi.copy()

    rng = np.random.default_rng(seed)
    x = rng.choice(n_letter, size=300, p=pi)
    ys = []
    for a in x:
        if rng.random() < 0.05:
            continue
        ys.append(rng.choice(n_letter, p=P[a]))
        while rng.random() < 0.05:
            ys.append(rng.choice(n_letter, p=pi))
    y = np.array(ys)

    occ, log_p = scaled_fb(T, eM, eI, eD, x, y)
    Lx, Ly = len(x), len(y)
    assert occ.max() < 1.0 + 1e-6, occ.max()
    total = occ[1:Lx].sum()
    print(f"  |x|={Lx}  |y|={Ly}  log P={log_p:.2f}  "
          f"interior occupancy mass={total:.1f}")
    print("   w   eps      a_eps   recomputed   certificate   true discarded")
    print("  ---  -------  ------  -----------  ------------  --------------")
    for w in (16, 32):
        for eps in (1e-4, 1e-8):
            kept = area = 0.0
            cert = disc = 0.0
            excess = []
            for i0 in range(0, Lx, w):
                i1 = min(i0 + w, Lx)
                if i1 - i0 < 2:
                    continue
                bound = np.minimum(np.cumsum(occ[i0]),
                                   np.cumsum(occ[i1][::-1])[::-1])
                k = np.flatnonzero(bound >= eps)
                lo, hi = (k[0], k[-1]) if k.size else (0, -1)
                assert k.size, "Corollary says the interval is never empty"
                out = np.ones(Ly + 1, bool)
                out[lo:hi + 1] = False
                interior = occ[i0 + 1:i1]
                disc += interior[:, out].sum()
                cert += (i1 - i0 - 1) * bound[out].sum()
                width = hi - lo + 1
                excess.append(width - (i1 - i0))
                kept += width * (i1 - i0)
                area += (Ly + 1) * (i1 - i0)
            assert disc <= cert + 1e-12, "certificate must bound the loss"
            print(f"  {w:3d}  {eps:7g}  {int(np.median(excess)):6d}  "
                  f"{100 * kept / area:9.1f}%  {cert:12.2e}  {disc:14.2e}")


def main():
    print("1. tangent recursion == expected count == score")
    check_tangent()
    print()
    print("2. crossing bound and the interval corollary")
    check_crossing_bound()
    print()
    print("3. pruning measured on TKF92 at the committed Pfam fit")
    measure_pruning()


if __name__ == "__main__":
    main()

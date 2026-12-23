"""Independent brute-force path: the generative definition of the model.

P(x,y) = sum over N >= 0 of (1-k0) k0^N, sum over region types d_1..d_N,
         sum over partitions of x into N blocks and y into N blocks,
         product over regions of the TKF92 joint pair-HMM probability of the
         block pair under that region's own parameters (codon alphabet for G).

Nothing here uses the collapsed machine, the null-path factor, the context
factorisation, or the phase bookkeeping.  The geometric sum over empty regions
is done by power iteration, not by the closed form 1/(1 - k0 z).
"""
import numpy as np
from vgm import S_, M_, I_, D_, E_


def block_prob_F(mdl, u, v):
    """TKF92 joint pair-HMM probability of the F-region block pair (u, v)."""
    return _block5(mdl.taup['F'], mdl.JF, mdl.piF, mdl.piF, u, v)


def block_prob_G(mdl, u, v):
    """Same for a G region: u, v are CODON sequences."""
    return _block5(mdl.taup['G'], mdl.JG, mdl.piG, mdl.piG, u, v)


def _block5(taup, J, pix, piy, u, v):
    """Standard 5-state pair-HMM forward over one block (no shortcuts)."""
    n, m = len(u), len(v)
    f = np.zeros((5, n + 1, m + 1))
    f[S_, 0, 0] = 1.0
    for i in range(n + 1):
        for j in range(m + 1):
            for X in (M_, I_, D_):
                if X == M_:
                    if i == 0 or j == 0:
                        continue
                    e, pi_, pj_ = J[u[i - 1], v[j - 1]], i - 1, j - 1
                elif X == I_:
                    if j == 0:
                        continue
                    e, pi_, pj_ = piy[v[j - 1]], i, j - 1
                else:
                    if i == 0:
                        continue
                    e, pi_, pj_ = pix[u[i - 1]], i - 1, j
                f[X, i, j] = e * sum(f[W, pi_, pj_] * taup[W, X] for W in (S_, M_, I_, D_))
    return float(sum(f[W, n, m] * taup[W, E_] for W in (S_, M_, I_, D_)))


def codons(seq):
    """Codon index array of a nucleotide array whose length is a multiple of 3."""
    s = np.asarray(seq)
    return (s[0::3] << 4) | (s[1::3] << 2) | s[2::3]


def brute_prob(mdl, x, y, iters=400):
    """f(i,j) by power iteration: f_{k+1} = Phi(f_k), f_0 = 0."""
    n, m = len(x), len(y)
    k0 = mdl.kappa0
    # pre-tabulate block probabilities for every (i,i') x (j,j')
    BF = {}
    BG = {}
    for i in range(n + 1):
        for ip in range(i, n + 1):
            for j in range(m + 1):
                for jp in range(j, m + 1):
                    BF[(i, ip, j, jp)] = block_prob_F(mdl, x[i:ip], y[j:jp])
                    if (ip - i) % 3 == 0 and (jp - j) % 3 == 0:
                        BG[(i, ip, j, jp)] = block_prob_G(
                            mdl, codons(x[i:ip]), codons(y[j:jp]))
    f = np.zeros((n + 1, m + 1))
    for _ in range(iters):
        g = np.zeros((n + 1, m + 1))
        for i in range(n, -1, -1):
            for j in range(m, -1, -1):
                acc = (1 - k0) if (i == n and j == m) else 0.0
                for ip in range(i, n + 1):
                    for jp in range(j, m + 1):
                        fv = f[ip, jp]
                        if fv == 0.0:
                            continue
                        acc += k0 * mdl.vF * BF[(i, ip, j, jp)] * fv
                        if (i, ip, j, jp) in BG:
                            acc += k0 * mdl.vG * BG[(i, ip, j, jp)] * fv
                g[i, j] = acc
        if np.max(np.abs(g - f)) < 1e-15:
            f = g
            break
        f = g
    return float(f[0, 0])


def brute_region_counts(mdl, x, y, iters=400):
    """Posterior expected number of regions, by type, including EMPTY ones.

    Computed from the same power-iteration recursion by carrying a weighted
    "number of regions" accumulator alongside the probability (standard
    expectation semiring), so it shares nothing with the ghost-count formula.
    """
    n, m = len(x), len(y)
    k0 = mdl.kappa0
    BF, BG = {}, {}
    for i in range(n + 1):
        for ip in range(i, n + 1):
            for j in range(m + 1):
                for jp in range(j, m + 1):
                    BF[(i, ip, j, jp)] = block_prob_F(mdl, x[i:ip], y[j:jp])
                    if (ip - i) % 3 == 0 and (jp - j) % 3 == 0:
                        BG[(i, ip, j, jp)] = block_prob_G(mdl, codons(x[i:ip]), codons(y[j:jp]))
    f = np.zeros((n + 1, m + 1))
    # c[d] accumulates sum over histories of (probability x number of regions of type d)
    c = {'F': np.zeros((n + 1, m + 1)), 'G': np.zeros((n + 1, m + 1))}
    for _ in range(iters):
        g = np.zeros((n + 1, m + 1))
        gc = {'F': np.zeros((n + 1, m + 1)), 'G': np.zeros((n + 1, m + 1))}
        for i in range(n, -1, -1):
            for j in range(m, -1, -1):
                acc = (1 - k0) if (i == n and j == m) else 0.0
                accc = {'F': 0.0, 'G': 0.0}
                for ip in range(i, n + 1):
                    for jp in range(j, m + 1):
                        for d, B, vd in (('F', BF, mdl.vF), ('G', BG, mdl.vG)):
                            if (i, ip, j, jp) not in B:
                                continue
                            wgt = k0 * vd * B[(i, ip, j, jp)]
                            acc += wgt * f[ip, jp]
                            for e in 'FG':
                                accc[e] += wgt * (c[e][ip, jp] + (f[ip, jp] if e == d else 0.0))
                g[i, j] = acc
                for e in 'FG':
                    gc[e][i, j] = accc[e]
        f, c = g, gc
    return float(f[0, 0]), {d: float(c[d][0, 0]) / float(f[0, 0]) for d in 'FG'}

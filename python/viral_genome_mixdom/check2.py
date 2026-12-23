"""Check 2: every expected count the E-step produces is the matching score derivative.

For a complete-data log-likelihood that is linear in log-weights, the score
identity says  d log Z / d log(weight) = E[count of that weight].  We perturb
each weight of the spec's parameterisation one at a time and compare with the
count the resolution formulas produce.  This tests, jointly:
  * the fragment-extension resolution (r self-loops),
  * the ghost (empty-region) restoration through the renewal factor,
  * the factor-group tabulation of the TKF91 matrix,
  * the codon chain-rule factorisation and phase bookkeeping.
"""
import numpy as np
from vgm import *
from resolve import resolve, bdi_stats
from common import random_model, rand_seq


def Zof(mdl, x, y):
    return forward_backward(mdl, x, y, want_counts=False)['Z']


def fd_logZ(mdl, x, y, setter, h=1e-5):
    """Central difference of log Z under a multiplicative perturbation e^{+-h}."""
    setter(np.exp(h)); mdl._build(); zp = np.log(Zof(mdl, x, y))
    setter(np.exp(-h)); mdl._build(); zm = np.log(Zof(mdl, x, y))
    setter(1.0); mdl._build()
    return (zp - zm) / (2 * h)


def emission_counts(mdl, x, y, fb):
    """Expected emission counts: F match/insert/delete and G codon match/ins/del."""
    post = fb['post']
    n, m = len(x), len(y)
    eF = np.zeros((4, 4)); eFi = np.zeros(4); eFd = np.zeros(4)
    eG = np.zeros((64, 64)); eGi = np.zeros(64); eGd = np.zeros(64)
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j:
                eF[x[i - 1], y[j - 1]] += post[F_STATES[M_], i, j]
            if j:
                eFi[y[j - 1]] += post[F_STATES[I_], i, j]
            if i:
                eFd[x[i - 1]] += post[F_STATES[D_], i, j]
            if i >= 3 and j >= 3:
                A = (x[i - 3] << 4) | (x[i - 2] << 2) | x[i - 1]
                B = (y[j - 3] << 4) | (y[j - 2] << 2) | y[j - 1]
                eG[A, B] += post[G_STATES[(M_, 3)], i, j]
            if j >= 3:
                B = (y[j - 3] << 4) | (y[j - 2] << 2) | y[j - 1]
                eGi[B] += post[G_STATES[(I_, 3)], i, j]
            if i >= 3:
                A = (x[i - 3] << 4) | (x[i - 2] << 2) | x[i - 1]
                eGd[A] += post[G_STATES[(D_, 3)], i, j]
    return dict(eF=eF, eFi=eFi, eFd=eFd, eG=eG, eGi=eGi, eGd=eGd)


def run(seed, nx, ny, t, verbose=True, with_ghost=True):
    r = np.random.default_rng(seed)
    x, y = rand_seq(r, nx), rand_seq(r, ny)
    mdl = random_model(t=t, seed=seed)
    mdl.mult = {}
    fb = forward_backward(mdl, x, y)
    R = resolve(mdl, fb, with_ghost=with_ghost)
    ec = emission_counts(mdl, x, y, fb)
    worst = 0.0

    def cmp(name, pred, got):
        nonlocal worst
        d = abs(pred - got) / max(1.0, abs(pred), abs(got))
        worst = max(worst, d)
        if verbose and d > 1e-6:
            print(f"   !! {name}: resolved={pred:.10f} fd={got:.10f} rel={d:.2e}")
        return d

    # ---- per-domain TKF factor groups
    for d in 'FG':
        fc = factor_counts(R['n'][d])
        for f in FACTORS:
            def setter(c, d=d, f=f):
                mdl.mult = {d: {f: c}}
            cmp(f"n[{d}].{f}", fc[f], fd_logZ(mdl, x, y, setter))
    mdl.mult = {}
    # ---- kappa0, v_d, r_d
    k0 = mdl.kappa0

    def set_k0(c):
        mdl.kappa0 = k0 * c
    cmp("kappa0", R['Nreg_tot'] - k0 / (1 - k0), fd_logZ(mdl, x, y, set_k0))
    mdl.kappa0 = k0
    for d in 'FG':
        v0 = mdl.v[d]

        def set_v(c, d=d, v0=v0):
            mdl.v[d] = v0 * c
            mdl.vF, mdl.vG = mdl.v['F'], mdl.v['G']
        cmp(f"v[{d}]", R['Nreg'][d], fd_logZ(mdl, x, y, set_v))
        mdl.v[d] = v0; mdl.vF, mdl.vG = mdl.v['F'], mdl.v['G']
        r0 = mdl.r[d]

        def set_r(c, d=d, r0=r0):
            mdl.r[d] = r0 * c
        # d/dlog r of [F log r + E log(1-r)]
        cmp(f"r[{d}]", R['F'][d] - R['Efr'][d] * r0 / (1 - r0),
            fd_logZ(mdl, x, y, set_r))
        mdl.r[d] = r0
    # ---- emission weights
    for (a, b) in [(0, 0), (1, 2), (3, 1)]:
        def setJF(c, a=a, b=b):
            Mt = np.ones((4, 4)); Mt[a, b] = c; mdl.JF_mult = Mt
        cmp(f"JF[{a},{b}]", ec['eF'][a, b], fd_logZ(mdl, x, y, setJF))
        mdl.JF_mult = None
    # the codon-pair entries that ACTUALLY occur -- perturbing an entry with zero
    # expected count compares 0 against 0 and tests nothing.
    nz = np.argsort(ec['eG'], axis=None)[::-1][:4]
    pairs = [(int(k // 64), int(k % 64)) for k in nz if ec['eG'].flat[k] > 1e-12]
    assert pairs, "no codon match posterior mass: pick longer sequences"
    for (A, B) in pairs:
        def setJG(c, A=A, B=B):
            Mt = np.ones((64, 64)); Mt[A, B] = c; mdl.JG_mult = Mt
        cmp(f"JG[{A},{B}] (eG={ec['eG'][A, B]:.3e})", ec['eG'][A, B],
            fd_logZ(mdl, x, y, setJG))
        mdl.JG_mult = None
    # ... and one stop-codon pair, which must still be consistent even at eG=0
    for (A, B) in [(int(STOP[0]), int(STOP[1]))]:
        def setJG(c, A=A, B=B):
            Mt = np.ones((64, 64)); Mt[A, B] = c; mdl.JG_mult = Mt
        cmp(f"JG[stop {A},{B}]", ec['eG'][A, B], fd_logZ(mdl, x, y, setJG))
        mdl.JG_mult = None
    return worst, R, ec, mdl, x, y


if __name__ == '__main__':
    for (seed, nx, ny, t) in [(0, 9, 9, 0.3), (1, 10, 7, 0.9), (2, 9, 9, 0.1)]:
        w, R, ec, mdl, x, y = run(seed, nx, ny, t)
        print(f"seed={seed} |x|={nx} |y|={ny} t={t}: worst relative mismatch = {w:.3e}")
        print(f"   regions: visible={R['Nvis']} ghost={R['ghost']} total={R['Nreg_tot']:.4f}"
              f" gaps={R['gaps']:.4f}")
        assert w < 2e-6, w
    # ---- NEGATIVE CONTROL: without ghost restoration (spec eq:ghost) the same
    # identities MUST fail.  A battery in which this passes is not testing
    # the ghost term at all.
    print("\n== negative control: ghost restoration disabled (must FAIL) ==")
    worst_ng = 0.0
    for (seed, nx, ny, t) in [(0, 9, 9, 0.3), (1, 10, 7, 0.9), (2, 9, 9, 0.1)]:
        w, *_ = run(seed, nx, ny, t, verbose=False, with_ghost=False)
        print(f"   seed={seed}: worst relative mismatch = {w:.3e}")
        worst_ng = max(worst_ng, w)
    assert worst_ng > 1e-2, ("ghost term is not being exercised", worst_ng)
    print(f"   -> breaks by up to {100 * worst_ng:.1f}%, as it must")
    print("OK")

"""E-step count resolution, exactly as the spec states it."""
import numpy as np
from vgm import (S_, M_, I_, D_, E_, FACTORS, factor_counts, forward_backward,
                 G_STATES, F_STATES, NSTATE)

COND_FACTORS = ('alpha', 'one_m_alpha', 'beta', 'one_m_beta', 'gamma', 'one_m_gamma')


def resolve(mdl, fb, with_ghost=True):
    """Resolve collapsed-machine transition posteriors into complete-data counts.

    Returns a dict with, per domain type d:
      npr[d]   5x5 TKF92-level (fragment-unresolved) count matrix
      n[d]     5x5 link-level count matrix (fragment extensions removed)
      F[d],Efr[d]  fragment extension / fragment end counts
      Nreg[d]  expected number of regions of type d (visible + empty)
      ghost[d] expected number of EMPTY regions of type d
    plus Nvis, Nreg_tot, gaps.
    """
    c = fb['counts']
    npr = {d: np.zeros((5, 5)) for d in 'FG'}
    Nvis = {d: 0.0 for d in 'FG'}
    gaps = 0.0
    for tag, w in c.items():
        kind = tag[0]
        if kind == 'start':
            _, d, Y = tag
            npr[d][S_, Y] += w
            Nvis[d] += w
            gaps += w
        elif kind == 'startstop':
            gaps += w
        elif kind == 'intra':
            _, d, X, Y = tag
            npr[d][X, Y] += w
        elif kind == 'renew':
            _, d, X, d2, Y = tag
            npr[d][X, E_] += w
            npr[d2][S_, Y] += w
            Nvis[d2] += w
            gaps += w
        elif kind == 'stop':
            _, d, X = tag
            npr[d][X, E_] += w
            gaps += w
        elif kind == 'phase':
            pass
        else:
            raise ValueError(tag)
    # ---- ghost (empty) regions: each renewal gap holds Geom(kappa0 * zbar) of them
    ghost = {}
    for d in 'FG':
        ghost[d] = gaps * mdl.kappa0 * mdl.v[d] * mdl.z[d] * mdl.ren
        if with_ghost:
            npr[d][S_, E_] += ghost[d]   # spec eq:ghost
    # ---- TKF92 fragment resolution
    out = {'npr': npr, 'Nvis': Nvis, 'ghost': ghost, 'gaps': gaps}
    n, F, Efr, Nreg = {}, {}, {}, {}
    for d in 'FG':
        r, tau = mdl.r[d], mdl.tau[d]
        nn = npr[d].copy()
        Fd = 0.0
        for X in (M_, I_, D_):
            denom = r + (1 - r) * tau[X, X]
            fx = npr[d][X, X] * r / denom if denom > 0 else 0.0
            nn[X, X] -= fx
            Fd += fx
        emit_visits = sum(npr[d][X, :].sum() for X in (M_, I_, D_))
        F[d], Efr[d] = Fd, emit_visits - Fd
        n[d] = nn
        Nreg[d] = nn[S_, :].sum()          # every region begins with one S-row use
    out.update(n=n, F=F, Efr=Efr, Nreg=Nreg,
               Nreg_tot=sum(Nreg.values()))
    return out


def bdi_stats(n, lam, mu, t, Mcount):
    """(B, D, S, L, M, T) BDI sufficient statistics from a link-level count matrix.

    Uses the TKF91 score identities: E[S] from eq. (exposure), then B and D,
    with the closed-form stable score derivatives of scores.dlog.
    """
    from scores import dlog
    fc = factor_counts(n)
    d = dlog(lam, mu, t)
    # conditional (WFST) factors only: the kappa terms belong to the stationary
    # length prior and enter the M-step through L and M.
    dl = sum(fc[k] * d[k][0] for k in COND_FACTORS)
    dm = sum(fc[k] * d[k][1] for k in COND_FACTORS)
    L = n[:, M_].sum() + n[:, D_].sum()
    cons = n[:, I_].sum() - n[:, D_].sum()
    T = t * Mcount
    ES = (cons - dl + dm - lam * T) / (lam - mu)
    EB = dl + lam * ES + lam * T
    ED = dm + mu * ES
    return dict(B=EB, D=ED, S=ES, L=L, M=Mcount, T=T)

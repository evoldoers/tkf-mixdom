"""Closed-form M-steps, exactly as the spec states them."""
import numpy as np
from vgm import (S_, M_, I_, D_, E_, eig_rev, rate_matrix, trans_matrix,
                 GY_CLASS, CLS_SV, CLS_SS, CLS_NV, CLS_NS, is_transition, IS_STOP)


# ---------------------------------------------------------------- indel rates
def kappa_quadratic(B, D, L, M, S, T):
    """Solve for (kappa, mu, lam) maximising
       (B+L) log lam + (D-L-M) log mu + M log(mu-lam) - (lam+mu) S - lam T."""
    a = B + L
    b = D - L - M
    A = (S + T) * b
    Bc = -(S * (a + b + 2 * M) + T * (b + M))
    C = S * a
    if abs(A) < 1e-300:
        kap = -C / Bc
    else:
        disc = Bc * Bc - 4 * A * C
        kap = (-Bc - np.sqrt(max(disc, 0.0))) / (2 * A)
    mu = (b + M / (1 - kap)) / S
    return kap, kap * mu, mu


def dell1(lam, mu, B, D, L, M, S, T):
    """Gradient of ell_1 (for checking that the quadratic root is a stationary point)."""
    return (np.array([(B + L) / lam - M / (mu - lam) - S - T,
                      (D - L - M) / mu + M / (mu - lam) - S]))


# ---------------------------------------------------------------- bridge stats
_EIG_CACHE = {}


def _spectral(R, pi, t):
    key = (R.tobytes(), pi.tobytes(), float(t))
    if key not in _EIG_CACHE:
        xi, V = eig_rev(R, pi)
        Pt = trans_matrix(R, pi, t)
        dx = xi[:, None] - xi[None, :]
        Jkl = np.where(np.abs(dx) < 1e-10, t * np.exp(xi[:, None] * t),
                       (np.exp(xi[:, None] * t) - np.exp(xi[None, :] * t)) /
                       np.where(np.abs(dx) < 1e-10, 1.0, dx))
        if len(_EIG_CACHE) > 64:
            _EIG_CACHE.clear()
        _EIG_CACHE[key] = (xi, V, Pt, Jkl)
    return _EIG_CACHE[key]


def bridge_UW(R, pi, t, ehat):
    """Holmes-Rubin endpoint-conditioned expectations accumulated over the match
    emission counts ehat[a,b], via the O(A^3) eigenbasis contraction of the spec.

    Returns (U, W) with U[i,j] the expected i->j substitution count and W[i] the
    expected dwell time in i, summed over all matched pairs.
    """
    xi, V, Pt, Jkl = _spectral(R, pi, t)
    sq = np.sqrt(pi)
    with np.errstate(divide='ignore', invalid='ignore'):
        C = np.where(Pt > 0, ehat / np.where(Pt > 0, Pt, 1.0), 0.0)
    C = C * sq[None, :] / sq[:, None]                      # C_ab = ehat_ab/P_ab * sqrt(pi_b/pi_a)
    G = V.T @ C @ V
    X = V @ (Jkl * G) @ V.T
    U = R * (sq[:, None] / sq[None, :]) * X
    np.fill_diagonal(U, 0.0)
    W = np.diag(X).copy()
    return U, W


def bridge_UW_direct(R, pi, t, ehat):
    """Same quantity, computed the slow explicit way (independent check)."""
    xi, V = eig_rev(R, pi)
    Pt = trans_matrix(R, pi, t)
    A = len(pi)
    dx = xi[:, None] - xi[None, :]
    Jkl = np.where(np.abs(dx) < 1e-10, t * np.exp(xi[:, None] * t),
                   (np.exp(xi[:, None] * t) - np.exp(xi[None, :] * t)) /
                   np.where(np.abs(dx) < 1e-10, 1.0, dx))
    U = np.zeros((A, A)); W = np.zeros(A)
    for a in range(A):
        for b in range(A):
            if ehat[a, b] == 0:
                continue
            # I^{ab}_{ij}
            left = V[a] [None, :]                      # v^k_a
            I = np.zeros((A, A))
            for i in range(A):
                for j in range(A):
                    I[i, j] = np.sqrt(pi[i] * pi[b] / (pi[a] * pi[j])) * \
                        (V[a] * V[i]) @ Jkl @ (V[j] * V[b])
            wgt = ehat[a, b] / Pt[a, b]
            U += wgt * R * I
            W += wgt * np.diag(I)
    np.fill_diagonal(U, 0.0)
    return U, W


# ---------------------------------------------------------------- HKY85 / GY94
def hky_opportunities(W, pi):
    Ns = Nv = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            o = W[i] * pi[j] + W[j] * pi[i]
            if is_transition(i, j):
                Ns += o
            else:
                Nv += o
    return Ns, Nv


def hky_mstep(U, W, pi):
    """kappa_s and the overall scale for HKY85."""
    Us = sum(U[i, j] for i in range(4) for j in range(4)
             if i != j and is_transition(i, j))
    Uv = sum(U[i, j] for i in range(4) for j in range(4)
             if i != j and not is_transition(i, j))
    Ns, Nv = hky_opportunities(W, pi)
    cs, cv = Us / Ns, Uv / Nv
    return cs / cv, cv          # (kappa_s, sigma)


def gy_class_counts(U, W, pi):
    """Per-class substitution counts and dwell-weighted opportunities."""
    Uc = np.zeros(4); Nc = np.zeros(4)
    cls = GY_CLASS
    for A in range(64):
        for B in range(64):
            k = cls[A, B]
            if k < 0:
                continue
            Uc[k] += U[A, B]
            if A < B:
                Nc[k] += W[A] * pi[B] + W[B] * pi[A]
    return Uc, Nc


def gy_mstep(Uc, Nc):
    """Closed-form (sigma, kappa_s, omega) for the 4-class multiplicative family.

    Maximise sum_k [U_k log c_k - c_k N_k] subject to c_SV c_NS = c_SS c_NV.
    Lagrange gives c_k = (U_k + eta eps_k)/N_k with eps = (+1,-1,-1,+1); the
    constraint is a quadratic in eta with a unique root in the admissible window.
    """
    U1, U2, U3, U4 = Uc[CLS_SV], Uc[CLS_SS], Uc[CLS_NV], Uc[CLS_NS]
    N1, N2, N3, N4 = Nc[CLS_SV], Nc[CLS_SS], Nc[CLS_NV], Nc[CLS_NS]
    a = N2 * N3 - N1 * N4
    b = N2 * N3 * (U1 + U4) + N1 * N4 * (U2 + U3)
    c = N2 * N3 * U1 * U4 - N1 * N4 * U2 * U3
    lo, hi = -min(U1, U4), min(U2, U3)
    if abs(a) < 1e-300:
        eta = -c / b
    else:
        disc = np.sqrt(max(b * b - 4 * a * c, 0.0))
        r1, r2 = (-b + disc) / (2 * a), (-b - disc) / (2 * a)
        cand = [r for r in (r1, r2) if lo - 1e-12 < r < hi + 1e-12]
        eta = cand[0] if cand else np.clip(r1, lo, hi)
    eta = float(np.clip(eta, lo + 1e-15, hi - 1e-15)) if hi > lo else 0.0
    cSV = (U1 + eta) / N1
    cSS = (U2 - eta) / N2
    cNV = (U3 - eta) / N3
    cNS = (U4 + eta) / N4
    return cSV, cSS / cSV, cNV / cSV, (cSV, cSS, cNV, cNS)


def pi_mstep_exact(Vp, W, S, pi0, iters=200):
    """Exact equilibrium M-step (Bruno augmentation / secret destination):
       pi_a <- normalise( V'_a + pi_a * sum_i W_i (R_i - S_ia) ),  R_i = sum_j S_ij.
    """
    pi = pi0.copy()
    Ri = S.sum(1)
    base = float((W * Ri).sum())
    Ta = W @ S                      # T_a = sum_i W_i S_ia
    for _ in range(iters):
        new = Vp + pi * (base - Ta)
        new = np.maximum(new, 0.0)
        new = new / new.sum()
        if np.max(np.abs(new - pi)) < 1e-15:
            pi = new
            break
        pi = new
    return pi

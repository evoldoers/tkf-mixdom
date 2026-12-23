"""Check 4: the closed-form M-steps."""
import numpy as np
from scipy.optimize import minimize
from vgm import *
from mstep import *
from common import random_model

rng = np.random.default_rng(7)

print("== check 4a: O(A^3) bridge accumulation == explicit Holmes-Rubin ==")
m = random_model(t=0.6, seed=3)
eh = rng.random((4, 4)) * 3
U1, W1 = bridge_UW(m.RF, m.piF, m.t, eh)
U2, W2 = bridge_UW_direct(m.RF, m.piF, m.t, eh)
print(f"   HKY  max|dU|={np.max(np.abs(U1-U2)):.2e}  max|dW|={np.max(np.abs(W1-W2)):.2e}")
assert np.max(np.abs(U1 - U2)) < 1e-10 and np.max(np.abs(W1 - W2)) < 1e-10
ehG = np.zeros((64, 64))
for _ in range(12):
    a = int(rng.integers(64)); b = int(rng.integers(64))
    if m.PG[a, b] > 1e-9:
        ehG[a, b] += rng.random()
UG, WG = bridge_UW(m.RG, m.piG, m.t, ehG)
print(f"   GY   sum W = {WG.sum():.10f}   t * (matches) = {m.t*ehG.sum():.10f}")
assert abs(WG.sum() - m.t * ehG.sum()) / (m.t * ehG.sum()) < 1e-8
print(f"   HKY  sum W = {W1.sum():.10f}   t * (matches) = {m.t*eh.sum():.10f}")
assert abs(W1.sum() - m.t * eh.sum()) / (m.t * eh.sum()) < 1e-10

print("== check 4b: bridge expectations vs the score identity on log R_ij ==")
def fd_logP(R, pi, t, i, j, h=1e-5):
    out = []
    for sgn in (1, -1):
        R2 = R.copy()
        R2[i, j] *= np.exp(sgn * h)
        np.fill_diagonal(R2, 0.0)
        np.fill_diagonal(R2, -R2.sum(1))
        # the perturbed R is NOT reversible wrt pi, so use a general expm
        from scipy.linalg import expm
        out.append(np.log(expm(R2 * t)))
    return (out[0] - out[1]) / (2 * h)

worst = 0.0
for (i, j) in [(0, 1), (1, 3), (2, 0)]:
    pred = np.zeros((4, 4)); got = fd_logP(m.RF, m.piF, m.t, i, j)
    for a in range(4):
        for b in range(4):
            e = np.zeros((4, 4)); e[a, b] = 1.0
            Uab, Wab = bridge_UW(m.RF, m.piF, m.t, e)
            pred[a, b] = Uab[i, j] - Wab[i] * m.RF[i, j]
    d = np.max(np.abs(pred - got))
    worst = max(worst, d)
    print(f"   R[{i},{j}]: max |E[U_ij|ab] - E[W_i|ab] R_ij  -  dlogP_ab/dlogR_ij| = {d:.2e}")
assert worst < 1e-7

print("== check 4c: the kappa quadratic is the stationary point of ell_1 ==")
for trial in range(5):
    B = rng.random() * 10 + 1; D = B + rng.normal() * 0.5
    L = rng.random() * 8 + 1; M = rng.random() * 2 + 0.5
    S = rng.random() * 50 + 10; T = rng.random() * 30 + 5
    kap, lam, mu = kappa_quadratic(B, D, L, M, S, T)
    g = dell1(lam, mu, B, D, L, M, S, T)
    def negl(p):
        l, mm = np.exp(p)
        if mm <= l:
            return 1e9
        return -((B + L) * np.log(l) + (D - L - M) * np.log(mm) + M * np.log(mm - l)
                 - (l + mm) * S - l * T)
    r = minimize(negl, np.log([lam, mu]), method='Nelder-Mead',
                 options=dict(xatol=1e-12, fatol=1e-14, maxiter=20000))
    lo, mo = np.exp(r.x)
    print(f"   kappa={kap:.6f} lam={lam:.6f} mu={mu:.6f} |grad|={np.max(np.abs(g)):.2e}"
          f"  numeric lam={lo:.6f} mu={mo:.6f}")
    assert np.max(np.abs(g)) < 1e-6 * max(1, abs(B / lam))
    assert abs(np.log(lam / lo)) < 1e-4 and abs(np.log(mu / mo)) < 1e-4

print("== check 4d: HKY85 and GY94 exchangeability M-steps ==")
U, W = U1, W1
ks, sig = hky_mstep(U, W, m.piF)
def negl_hky(p):
    k, s = np.exp(p)
    S = hky85_exch(k) * s
    Us = sum(U[i, j] for i in range(4) for j in range(4) if i != j and is_transition(i, j))
    Uv = sum(U[i, j] for i in range(4) for j in range(4) if i != j and not is_transition(i, j))
    Ns, Nv = hky_opportunities(W, m.piF)
    return -(Us * np.log(s * k) + Uv * np.log(s) - s * k * Ns - s * Nv)
r = minimize(negl_hky, np.log([ks, sig]), method='Nelder-Mead',
             options=dict(xatol=1e-13, fatol=1e-15, maxiter=50000))
print(f"   HKY closed form kappa_s={ks:.8f} sigma={sig:.8f}; numeric {np.exp(r.x)}")
assert np.max(np.abs(np.log(np.exp(r.x) / np.array([ks, sig])))) < 1e-5

Uc, Nc = gy_class_counts(UG, WG, m.piG)
Uc = Uc + 0.7; Nc = Nc + 0.3      # keep every class non-degenerate for the test
sg, kg, og, cs = gy_mstep(Uc, Nc)
def negl_gy(p):
    s, k, o = np.exp(p)
    c = np.array([s, s * k, s * o, s * o * k])
    return -float((Uc * np.log(c) - c * Nc).sum())
r = minimize(negl_gy, np.log([sg, kg, og]), method='Nelder-Mead',
             options=dict(xatol=1e-13, fatol=1e-15, maxiter=50000))
print(f"   GY closed form sigma={sg:.8f} kappa_s={kg:.8f} omega={og:.8f}")
print(f"   GY numeric     sigma={np.exp(r.x)[0]:.8f} kappa_s={np.exp(r.x)[1]:.8f} omega={np.exp(r.x)[2]:.8f}")
print(f"   constraint c_SV c_NS - c_SS c_NV = {cs[0]*cs[3]-cs[1]*cs[2]:.3e}")
assert np.max(np.abs(np.log(np.exp(r.x) / np.array([sg, kg, og])))) < 1e-4
assert abs(negl_gy(np.log([sg, kg, og])) - r.fun) < 1e-9

print("== check 4e: exact equilibrium M-step hits the Lagrange stationarity point ==")
Vp = rng.random(4) * 5 + 1
S = hky85_exch(2.0)
pi = pi_mstep_exact(Vp, W, S, np.ones(4) / 4)
Ta = W @ S
res = Vp / pi - Ta
print(f"   pi = {pi},  V'_a/pi_a - T_a = {res} (should be constant)")
assert np.ptp(res) < 1e-8
def negl_pi(p):
    q = np.exp(p); q = q / q.sum()
    return -float((Vp * np.log(q)).sum() - (W * (S * q[None, :]).sum(1)).sum())
r = minimize(negl_pi, np.log(pi), method='Nelder-Mead',
             options=dict(xatol=1e-13, fatol=1e-15, maxiter=50000))
q = np.exp(r.x); q = q / q.sum()
print(f"   numeric pi = {q}")
assert np.max(np.abs(q - pi)) < 1e-6
print("OK")

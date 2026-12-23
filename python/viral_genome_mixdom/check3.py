"""Check 3: the closed-form time derivatives, Q(t), and Newton-Raphson on log t."""
import numpy as np
from vgm import *
from vgm import _U, _A, _dA
from resolve import resolve, COND_FACTORS
from hp import dlogs_hp
from common import random_model, rand_seq
from check2 import emission_counts


# ---------------------------------------------------------------- D and D^2
def dlog_factors(lam, mu, t):
    """First and second derivatives of log(alpha,1-alpha,beta,1-beta,gamma,1-gamma)
    with respect to u = log t, in closed form (spec Table: time derivatives)."""
    s, w = mu * t, (mu - lam) * t
    Uw, Us = _U(w), _U(s)
    ew = np.exp(-w)
    D2 = ew + s * Uw
    lw, ls = ell(w), ell(s)
    l2w, l2s = ell2(w), ell2(s)
    # D D2 and D^2 D2
    dD2 = -w * ew + s * Uw * (1 + lw)
    d2D2 = w * ew * (w - 1) + s * Uw * ((1 + lw) ** 2 + l2w)
    dlogD2 = dD2 / D2
    d2logD2 = d2D2 / D2 - dlogD2 ** 2
    d1, d2 = {}, {}
    d1['alpha'], d2['alpha'] = -s, -s
    d1['one_m_alpha'], d2['one_m_alpha'] = 1 + ls, l2s
    d1['beta'] = 1 + lw - dlogD2
    d2['beta'] = l2w - d2logD2
    d1['one_m_beta'], d2['one_m_beta'] = -dlogD2, -d2logD2
    d1['one_m_gamma'] = lw - dlogD2 - ls
    d2['one_m_gamma'] = l2w - d2logD2 - l2s
    # gamma: the well-conditioned route (the 1-(1-gamma) route is algebraically
    # identical but loses precision when gamma -> 0)
    sig = lam * t
    Usig, lsig, l2sig = _U(sig), ell(sig), ell2(sig)
    esig = np.exp(-sig)
    K = Usig - esig * Uw
    dK = Usig * lsig + esig * Uw * (sig - lw)
    d2K = Usig * (lsig ** 2 + l2sig) + esig * Uw * (sig - l2w - (sig - lw) ** 2)
    dlK, d2lK = dK / K, d2K / K - (dK / K) ** 2
    d1['gamma'] = -w + dlK - dlogD2 - ls
    d2['gamma'] = -w + d2lK - d2logD2 - l2s
    return d1, d2


def dlog_P(R, pi, t):
    """g = D log P, h2 = D^2 log P, elementwise (spec: substitution time derivatives)."""
    P = trans_matrix(R, pi, t)
    RP = R @ P
    R2P = R @ RP
    g = t * RP / P
    h = t * t * R2P / P
    return P, g, h + g - g * g


def check_derivs():
    print("== check 3a: closed-form D, D^2 of the TKF factors vs finite differences ==")
    worst = 0.0
    for (lam, mu, t) in [(0.07, 0.09, 0.3), (0.04, 0.05, 1.7), (0.0999, 0.1, 0.5),
                         (0.1 - 1e-9, 0.1, 2.0), (0.001, 0.9, 0.05), (0.3, 0.8, 12.0),
                         (1e-4, 1.0, 3.0), (0.5, 0.5 + 1e-7, 0.02), (0.02, 0.9, 40.0)]:
        d1, d2 = dlog_factors(lam, mu, t)
        for f in COND_FACTORS:
            r1, r2 = dlogs_hp(lam, mu, t, f)
            e1 = abs(d1[f] - float(r1)) / max(1.0, abs(float(r1)))
            e2 = abs(d2[f] - float(r2)) / max(1.0, abs(float(r2)))
            worst = max(worst, e1, e2)
            if max(e1, e2) > 1e-9:
                print(f"   !! lam={lam} mu={mu} t={t} {f}: D {d1[f]:.10f} vs {float(r1):.10f} ;"
                      f" D2 {d2[f]:.10f} vs {float(r2):.10f}")
    print(f"   worst relative error = {worst:.2e}")
    assert worst < 1e-9

    print("== check 3b: closed-form D, D^2 of log P(t) vs finite differences ==")
    m = random_model(t=0.4, seed=1)
    worst = 0.0
    for (R, pi, lbl) in [(m.RF, m.piF, 'HKY'), (m.RG, m.piG, 'GY')]:
        t = 0.4
        P, g, h2 = dlog_P(R, pi, t)
        # Richardson extrapolation over two step sizes removes the O(h^2)
        # truncation error, so what is left is pure round-off; without it the
        # GY second difference sits at ~6e-5 and looks like a discrepancy.
        def fd(d):
            Pp = trans_matrix(R, pi, t * np.exp(d))
            Pm = trans_matrix(R, pi, t * np.exp(-d))
            with np.errstate(divide='ignore', invalid='ignore'):
                return ((np.log(Pp) - np.log(Pm)) / (2 * d),
                        (np.log(Pp) - 2 * np.log(P) + np.log(Pm)) / d ** 2)
        a1, _ = fd(1e-2)
        b1, _ = fd(2e-2)
        fd1 = (4 * a1 - b1) / 3
        # For the SECOND derivative, differencing log P again is round-off
        # limited (~2e-6 on the 64x64 GY generator, where many P_ab are tiny).
        # Difference the closed-form FIRST derivative instead: g is computed
        # without cancellation, so this is a clean test of h given g, and g is
        # itself tested above.
        def gfd(d):
            return (dlog_P(R, pi, t * np.exp(d))[1]
                    - dlog_P(R, pi, t * np.exp(-d))[1]) / (2 * d)
        fd2 = (4 * gfd(1e-2) - gfd(2e-2)) / 3
        ok = P > 1e-6
        e1 = np.max(np.abs(g[ok] - fd1[ok]) / np.maximum(1, np.abs(fd1[ok])))
        e2 = np.max(np.abs(h2[ok] - fd2[ok]) / np.maximum(1, np.abs(fd2[ok])))
        print(f"   {lbl}: max rel err  D={e1:.2e}  D2={e2:.2e}")
        worst = max(worst, e1, e2)
    assert worst < 1e-7, worst


# ---------------------------------------------------------------- Q(t)
def Qfun(mdl, R, ec, t):
    """Expected complete-data log-likelihood as a function of t (E-step frozen)."""
    q = 0.0
    for d in 'FG':
        tau = tkf91_tau(mdl.lam[d], mdl.mu[d], t)
        n = R['n'][d]
        with np.errstate(divide='ignore', invalid='ignore'):
            lt = np.where(tau > 0, np.log(np.where(tau > 0, tau, 1.0)), 0.0)
        q += float((n * lt).sum())
    PF = trans_matrix(mdl.RF, mdl.piF, t)
    PG = trans_matrix(mdl.RG, mdl.piG, t)
    with np.errstate(divide='ignore', invalid='ignore'):
        q += float((ec['eF'] * np.log(np.where(PF > 0, PF, 1.0))).sum())
        lg = np.where(PG > 0, np.log(np.where(PG > 0, PG, 1.0)), 0.0)
        q += float((ec['eG'] * lg).sum())
    return q


def dQ(mdl, R, ec, t):
    """Q'(u), Q''(u) in closed form at u = log t."""
    q1 = q2 = 0.0
    for d in 'FG':
        d1, d2 = dlog_factors(mdl.lam[d], mdl.mu[d], t)
        fc = factor_counts(R['n'][d])
        for f in COND_FACTORS:
            q1 += fc[f] * d1[f]
            q2 += fc[f] * d2[f]
    for (Rm, pi, e) in [(mdl.RF, mdl.piF, ec['eF']), (mdl.RG, mdl.piG, ec['eG'])]:
        P, g, h2 = dlog_P(Rm, pi, t)
        ok = e > 0
        q1 += float((e[ok] * g[ok]).sum())
        q2 += float((e[ok] * h2[ok]).sum())
    return q1, q2


def check_gamma_value():
    from hp import factors_hp
    print("== check 3a': stable gamma value vs 60-digit reference ==")
    worst = 0.0
    for (lam, mu, t) in [(0.001, 0.9, 0.05), (1e-4, 1.0, 3.0), (0.07, 0.09, 0.3),
                         (0.5, 0.5 + 1e-9, 2.0), (0.3, 0.8, 12.0)]:
        s_, w, sig = mu * t, (mu - lam) * t, lam * t
        Uw, Us, Usig = _U(w), _U(s_), _U(sig)
        D2 = np.exp(-w) + s_ * Uw
        K = Usig - np.exp(-sig) * Uw
        gam = (sig / s_) * np.exp(-w) * K / (D2 * Us)
        omg = Uw / (D2 * Us)
        ref = float(factors_hp(lam, mu, t)['gamma'])
        e = abs(gam - ref) / ref
        # the production path (vgm.tkf_factors) must use the SAME stable form,
        # not 1 - (1 - gamma), which loses relative accuracy as gamma -> 0
        from vgm import tkf_factors
        e_vgm = abs(tkf_factors(lam, mu, t)['gamma'] - ref) / ref
        worst = max(worst, e, e_vgm, abs(gam + omg - 1.0))
        print(f"   lam={lam:<8g} mu={mu:<8g} t={t:<5g} gamma={gam:.8e} rel_err={e:.2e}"
              f"  (vgm {e_vgm:.2e})  |gamma+(1-gamma)-1|={abs(gam + omg - 1.0):.2e}")
    assert worst < 1e-13


def check_Q():
    print("== check 3c: Q'(u), Q''(u) closed form == finite differences of Q ==")
    worst = 0.0
    for (seed, nx, ny, t0) in [(0, 8, 8, 0.3), (1, 9, 6, 0.9)]:
        r = np.random.default_rng(seed)
        x, y = rand_seq(r, nx), rand_seq(r, ny)
        mdl = random_model(t=t0, seed=seed)
        fb = forward_backward(mdl, x, y)
        R = resolve(mdl, fb)
        ec = emission_counts(mdl, x, y, fb)
        h = 1e-3          # second differences need a larger step than first differences
        for t in [t0, 0.5 * t0, 2.3 * t0]:
            a1, a2 = dQ(mdl, R, ec, t)
            f1 = (Qfun(mdl, R, ec, t * np.exp(h)) - Qfun(mdl, R, ec, t * np.exp(-h))) / (2 * h)
            f2 = (Qfun(mdl, R, ec, t * np.exp(h)) - 2 * Qfun(mdl, R, ec, t)
                  + Qfun(mdl, R, ec, t * np.exp(-h))) / h ** 2
            e1 = abs(a1 - f1) / max(1, abs(f1)); e2 = abs(a2 - f2) / max(1, abs(f2))
            worst = max(worst, e1, e2)
            print(f"   seed={seed} t={t:.3f}: Q'={a1:+.6f} (fd {f1:+.6f})  "
                  f"Q''={a2:+.6f} (fd {f2:+.6f})")
        # score identity: Q'(u) at the E-step's own t equals d log Z / d log t
        h = 1e-5
        mdl.t = t0 * np.exp(h); mdl._build(); zp = np.log(forward_backward(mdl, x, y, want_counts=False)['Z'])
        mdl.t = t0 * np.exp(-h); mdl._build(); zm = np.log(forward_backward(mdl, x, y, want_counts=False)['Z'])
        mdl.t = t0; mdl._build()
        a1, _ = dQ(mdl, R, ec, t0)
        e = abs(a1 - (zp - zm) / (2 * h)) / max(1, abs(a1))
        print(f"   seed={seed}: Q'(u0)={a1:+.8f}  dlogZ/dlog t={(zp - zm) / (2 * h):+.8f}  rel={e:.2e}")
        worst = max(worst, e)
    assert worst < 1e-6, worst


def newton_t(mdl, R, ec, t0, iters=30, tlo=1e-3, thi=1e2):
    """Safeguarded Newton on u = log t."""
    u = np.log(t0)
    for _ in range(iters):
        g, h = dQ(mdl, R, ec, np.exp(u))
        if h < 0:
            du = -g / h
        else:                       # not locally concave: take a damped gradient step
            du = np.sign(g) * 0.5
        du = np.clip(du, -1.0, 1.0)
        u = np.clip(u + du, np.log(tlo), np.log(thi))
    return np.exp(u)


import fb as _fbmod


def check_newton():
    """Newton on log t, on a pair SIMULATED from the model at a known time."""
    from simulate import simulate_pair
    print("== check 3d: Newton on log t, and EM-in-t fixed point ==")
    for (seed, ttrue) in [(0, 0.35), (4, 0.9)]:
        mdl = random_model(t=ttrue, seed=seed)
        rng = np.random.default_rng(100 + seed)
        # one long related pair (concatenate a few draws so there is real signal)
        xs, ys = [], []
        while len(xs) < 90:
            x1, y1, _ = simulate_pair(mdl, rng)
            xs += list(x1); ys += list(y1)
        x, y = np.array(xs, dtype=int), np.array(ys, dtype=int)
        # one E-step at a deliberately wrong representative time
        t_rep = 0.1
        mdl.t = t_rep; mdl._build()
        fb = _fbmod.run(mdl, x, y)
        R = resolve(mdl, fb); ec = emission_counts(mdl, x, y, fb)
        that = newton_t(mdl, R, ec, t_rep)
        grid = np.exp(np.linspace(np.log(1e-3), np.log(50), 4000))
        qs = [Qfun(mdl, R, ec, tt) for tt in grid]
        tgrid = grid[int(np.argmax(qs))]
        print(f"   seed={seed}: one-pass Newton t={that:.6f}, grid argmax of Q={tgrid:.6f}"
              f"  (t_true={ttrue})")
        assert abs(np.log(that) - np.log(tgrid)) < 5e-3, (that, tgrid)
        # iterate E and M to convergence: the fixed point must zero d log Z / d log t
        t = t_rep
        for _ in range(60):
            mdl.t = t; mdl._build()
            fb = _fbmod.run(mdl, x, y)
            R = resolve(mdl, fb); ec = emission_counts(mdl, x, y, fb)
            t = newton_t(mdl, R, ec, t)
        h = 1e-5
        mdl.t = t * np.exp(h); mdl._build(); zp = np.log(_fbmod.run(mdl, x, y, counts=False)['Z'])
        mdl.t = t * np.exp(-h); mdl._build(); zm = np.log(_fbmod.run(mdl, x, y, counts=False)['Z'])
        grad = (zp - zm) / (2 * h)
        print(f"   seed={seed}: EM fixed point t={t:.6f} (true {ttrue}),"
              f"  dlogZ/dlog t = {grad:+.3e}")
        assert abs(grad) < 1e-3, grad
        assert 0.3 < t / ttrue < 3.0, (t, ttrue)

    # documented failure mode: UNRELATED sequences have no interior optimum, and
    # the iteration climbs to the cap with the gradient still positive.
    r = np.random.default_rng(1)
    x, y = rand_seq(r, 40), rand_seq(r, 40)
    mdl = random_model(t=0.5, seed=1)
    t = 0.2
    for _ in range(60):
        mdl.t = t; mdl._build()
        fb = _fbmod.run(mdl, x, y)
        R = resolve(mdl, fb); ec = emission_counts(mdl, x, y, fb)
        t = newton_t(mdl, R, ec, t)
    h = 1e-5
    mdl.t = t * np.exp(h); mdl._build(); zp = np.log(_fbmod.run(mdl, x, y, counts=False)['Z'])
    mdl.t = t * np.exp(-h); mdl._build(); zm = np.log(_fbmod.run(mdl, x, y, counts=False)['Z'])
    grad = (zp - zm) / (2 * h)
    print(f"   unrelated sequences: t runs to the cap {t:.3f} with dlogZ/dlog t = {grad:+.3e}"
          f" (still ascending -- see spec 'Failure modes')")
    assert grad > -1e-6 and t > 10


if __name__ == '__main__':
    check_derivs()
    check_gamma_value()
    check_Q()
    check_newton()
    print("OK")

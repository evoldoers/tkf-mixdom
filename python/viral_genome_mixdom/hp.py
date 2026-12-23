"""High-precision reference for the TKF factors and their log-derivatives in u=log t."""
from mpmath import mp, mpf, exp, log, diff
mp.dps = 60

def factors_hp(lam, mu, t):
    lam, mu, t = mpf(lam), mpf(mu), mpf(t)
    alpha = exp(-mu*t)
    eta = exp(-lam*t)
    beta = lam*(eta-alpha)/(mu*eta - lam*alpha)
    gamma = 1 - mu*beta/(lam*(1-alpha))
    return dict(alpha=alpha, one_m_alpha=1-alpha, beta=beta, one_m_beta=1-beta,
                gamma=gamma, one_m_gamma=1-gamma)

def dlogs_hp(lam, mu, t, name):
    f = lambda u: log(factors_hp(lam, mu, exp(u))[name])
    u0 = log(mpf(t))
    return diff(f, u0), diff(f, u0, 2)

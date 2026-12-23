"""Closed-form, numerically stable score derivatives of the six TKF factors
with respect to log lambda, log mu and log t.

Everything is written in the three scale variables
    sigma = lambda t,   w = (mu - lambda) t,   s = mu t   (so sigma + w = s),
in terms of U(x) = (1-e^{-x})/x and its derivative.  The operators are
    d/dlog lambda = sigma d_sigma - sigma d_w
    d/dlog mu     = s d_s + s d_w
    d/dlog t      = sigma d_sigma + w d_w + s d_s   (the sum, as it must be)
"""
import numpy as np
from vgm import _U, ell, ell2


def Up(x):
    """U'(x) = (e^{-x} - U(x))/x, with a series near 0."""
    x = float(x)
    if abs(x) < 1e-4:
        return -0.5 + x / 3 - x * x / 8 + x ** 3 / 30
    return (np.exp(-x) - _U(x)) / x


def parts(lam, mu, t):
    s, w, sig = mu * t, (mu - lam) * t, lam * t
    Us, Uw, Usig = _U(s), _U(w), _U(sig)
    D2 = np.exp(-w) + s * Uw
    dw_logD2 = (-np.exp(-w) + s * Up(w)) / D2
    ds_logD2 = Uw / D2                      # plain d/ds of log D2
    K = Usig - np.exp(-sig) * Uw
    return dict(s=s, w=w, sig=sig, Us=Us, Uw=Uw, Usig=Usig, D2=D2, K=K,
                dw_logD2=dw_logD2, ds_logD2=ds_logD2)


def dlog(lam, mu, t):
    """Returns {factor: (d/dlog lambda, d/dlog mu, d/dlog t)}."""
    p = parts(lam, mu, t)
    s, w, sig = p['s'], p['w'], p['sig']
    Us, Uw, Usig, D2, K = p['Us'], p['Uw'], p['Usig'], p['D2'], p['K']
    dwD, dsD = p['dw_logD2'], p['ds_logD2']
    e = np.exp(-sig)
    out = {}

    def op(f_sig, f_w, f_s):
        return (sig * f_sig - sig * f_w, s * f_s + s * f_w,
                sig * f_sig + w * f_w + s * f_s)

    out['alpha'] = op(0.0, 0.0, -1.0)
    out['one_m_alpha'] = op(0.0, 0.0, 1 / s + Up(s) / Us)
    fw_b = Up(w) / Uw - dwD
    out['beta'] = op(1 / sig, fw_b, -dsD)
    out['one_m_beta'] = op(0.0, -dwD, -dsD)
    out['one_m_gamma'] = op(0.0, fw_b, -dsD - Up(s) / Us)
    Ksig = Up(sig) + e * Uw
    Kw = -e * Up(w)
    out['gamma'] = op(1 / sig + Ksig / K, -1.0 + Kw / K - dwD,
                      -1 / s - Up(s) / Us - dsD)
    return out

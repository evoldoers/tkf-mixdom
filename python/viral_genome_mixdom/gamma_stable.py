"""Well-conditioned gamma and its log-derivatives in u = log t."""
import numpy as np
from vgm import _U, ell, ell2

def gamma_parts(lam, mu, t):
    s, w, sig = mu*t, (mu-lam)*t, lam*t
    Us, Uw, Usig = _U(s), _U(w), _U(sig)
    D2 = np.exp(-w) + s*Uw
    K = Usig - np.exp(-sig)*Uw
    gam = (sig/s)*np.exp(-w)*K/(D2*Us)
    return dict(s=s, w=w, sig=sig, Us=Us, Uw=Uw, Usig=Usig, D2=D2, K=K, gamma=gam,
                one_m_gamma=Uw/(D2*Us))

def dlog_gamma(lam, mu, t):
    p = gamma_parts(lam, mu, t)
    s, w, sig, Uw, Usig, D2, K = p['s'], p['w'], p['sig'], p['Uw'], p['Usig'], p['D2'], p['K']
    lw, ls, lsig = ell(w), ell(s), ell(sig)
    l2w, l2s, l2sig = ell2(w), ell2(s), ell2(sig)
    dD2 = -w*np.exp(-w) + s*Uw*(1+lw)
    d2D2 = w*np.exp(-w)*(w-1) + s*Uw*((1+lw)**2 + l2w)
    dlD2 = dD2/D2; d2lD2 = d2D2/D2 - dlD2**2
    e = np.exp(-sig)
    dK = Usig*lsig + e*Uw*(sig - lw)
    d2K = Usig*(lsig**2 + l2sig) + e*Uw*(sig - l2w - (sig-lw)**2)
    dlK = dK/K; d2lK = d2K/K - dlK**2
    d1 = -w + dlK - dlD2 - ls
    d2 = -w + d2lK - d2lD2 - l2s
    return d1, d2

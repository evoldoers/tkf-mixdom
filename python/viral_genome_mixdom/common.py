import numpy as np
from vgm import VGM

def random_model(t=0.3, seed=0, equal_rates=False, equal_rates_G_only=False):
    r = np.random.default_rng(seed)
    piF = r.dirichlet(np.ones(4) * 4)
    piG = r.dirichlet(np.ones(64) * 6)
    muF, muG = 0.09, 0.05
    lamF = muF if equal_rates else 0.07
    lamG = muG if (equal_rates or equal_rates_G_only) else 0.04
    return VGM(kappa0=0.55, vF=0.4,
               lamF=lamF, muF=muF, rF=0.45, piF=piF, kappa_sF=2.7,
               lamG=lamG, muG=muG, rG=0.6, piG=piG,
               sigmaG=1.3, kappa_sG=3.1, omegaG=0.25, t=t)

def rand_seq(r, n):
    return r.integers(0, 4, n)

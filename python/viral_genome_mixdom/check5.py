"""Check 5: EM on simulated data -- monotone likelihood and parameter recovery."""
import sys, time
import numpy as np
from vgm import VGM
from simulate import simulate_pair
from em import e_step, m_step

NPAIR = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NITER = int(sys.argv[2]) if len(sys.argv) > 2 else 12
# 3rd arg: 'pi' also fits the equilibrium distributions (exercises eq:pimstep
# inside EM, starting them deliberately wrong), which is otherwise untested.
FIT_PI = len(sys.argv) > 3 and sys.argv[3] == 'pi'
T = 0.45


def truth(seed=11):
    r = np.random.default_rng(seed)
    piF = r.dirichlet(np.ones(4) * 6)
    piG = r.dirichlet(np.ones(64) * 8)
    return VGM(kappa0=0.55, vF=0.45,
               lamF=0.0700, muF=0.0900, rF=0.45, piF=piF, kappa_sF=3.0, sigmaF=1.0,
               lamG=0.0400, muG=0.0500, rG=0.60, piG=piG,
               sigmaG=1.2, kappa_sG=2.5, omegaG=0.30, t=T)


th = truth()
rng = np.random.default_rng(99)
pairs = []
while len(pairs) < NPAIR:
    x, y, reg = simulate_pair(th, rng)
    if len(x) > 110 or len(y) > 110:
        continue
    pairs.append((x, y, T))
print(f"simulated {len(pairs)} pairs; mean |x|={np.mean([len(p[0]) for p in pairs]):.1f}"
      f" mean |y|={np.mean([len(p[1]) for p in pairs]):.1f}"
      f" max={max(max(len(p[0]), len(p[1])) for p in pairs)}")

# start well away from the truth
piF0 = np.array([0.4, 0.1, 0.1, 0.4]) if FIT_PI else th.piF
piG0 = np.full(64, 1 / 64) if FIT_PI else th.piG
FIT = ('indel', 'region', 'frag', 'subst') + (('pi',) if FIT_PI else ())
cur = VGM(kappa0=0.5, vF=0.5, lamF=0.03, muF=0.05, rF=0.3, piF=piF0, kappa_sF=1.0,
          sigmaF=1.0, lamG=0.08, muG=0.12, rG=0.3, piG=piG0, sigmaG=1.0,
          kappa_sG=1.0, omegaG=1.0, t=T)
prev = -np.inf
hist = []
for it in range(NITER):
    t0 = time.time()
    acc = e_step(cur, pairs)
    ll = acc['logZ']
    hist.append(ll)
    inc = ll - prev
    print(f"iter {it:2d}  logL={ll:14.6f}  delta={inc:+.6e}  ({time.time()-t0:.1f}s)"
          f"  kappa0={cur.kappa0:.4f} vF={cur.vF:.4f}"
          f"  F:(lam={cur.lam['F']:.5f},mu={cur.mu['F']:.5f},r={cur.r['F']:.4f})"
          f"  G:(lam={cur.lam['G']:.5f},mu={cur.mu['G']:.5f},r={cur.r['G']:.4f})"
          f"  ks_F={cur.kappa_sF:.3f} ks_G={cur.kappa_sG:.3f} om={cur.omegaG:.3f}"
          f" sg={cur.sigmaG:.3f} sf={cur.sigmaF:.3f}")
    if it and inc < -1e-8:
        print("   !! LIKELIHOOD DECREASED")
    prev = ll
    cur = m_step(cur, acc, fit=FIT)
acc = e_step(cur, pairs)
print(f"final logL={acc['logZ']:.6f}")
if FIT_PI:
    print(f" piF  truth {np.round(th.piF, 4)}\n      fitted {np.round(cur.piF, 4)}"
          f"\n      start  {np.round(piF0, 4)}   max|err|={np.abs(cur.piF-th.piF).max():.4f}")
    print(f" piG  max|err|={np.abs(cur.piG-th.piG).max():.4f}"
          f"  (uniform start had max|err|={np.abs(piG0-th.piG).max():.4f})")
print("\n parameter        truth        fitted")
for nm, a, b in [("kappa0", th.kappa0, cur.kappa0), ("vF", th.vF, cur.vF),
                 ("lam_F", th.lam['F'], cur.lam['F']), ("mu_F", th.mu['F'], cur.mu['F']),
                 ("r_F", th.r['F'], cur.r['F']),
                 ("lam_G", th.lam['G'], cur.lam['G']), ("mu_G", th.mu['G'], cur.mu['G']),
                 ("r_G", th.r['G'], cur.r['G']),
                 ("kappa_s F", th.kappa_sF, cur.kappa_sF), ("sigma F", th.sigmaF, cur.sigmaF),
                 ("kappa_s G", th.kappa_sG, cur.kappa_sG), ("omega G", th.omegaG, cur.omegaG),
                 ("sigma G", th.sigmaG, cur.sigmaG)]:
    print(f" {nm:12s} {a:12.5f} {b:12.5f}")
d = np.diff(hist)
print("\n monotone:", bool((d > -1e-8).all()), " min delta:", d.min())
th.t = T; th._build()
print(" logL at truth:", e_step(th, pairs)['logZ'])

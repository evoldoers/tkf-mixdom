"""Check 1: the collapsed nucleotide-level machine reproduces the generative model."""
import numpy as np
from vgm import *
from common import random_model, rand_seq
from brute import brute_prob, brute_region_counts, codons

rng = np.random.default_rng(0)


def _unused_random_model(t=0.3, seed=0, equal_rates=False):
    r = np.random.default_rng(seed)
    piF = r.dirichlet(np.ones(4) * 4)
    piG = r.dirichlet(np.ones(64) * 6)
    muF = 0.09
    muG = 0.05
    return VGM(kappa0=0.55, vF=0.4,
               lamF=muF if equal_rates else 0.07, muF=muF, rF=0.45, piF=piF, kappa_sF=2.7,
               lamG=muG if equal_rates else 0.04, muG=muG, rG=0.6, piG=piG,
               sigmaG=1.3, kappa_sG=3.1, omegaG=0.25, t=t)




print("== check 1a: factorisation of the codon joint emission telescopes to J ==")
m = random_model()
J = m.JG.reshape(4, 4, 4, 4, 4, 4)
err = 0.0
for A in range(64):
    for B in range(64):
        a0, a1, a2 = (A >> 4) & 3, (A >> 2) & 3, A & 3
        b0, b1, b2 = (B >> 4) & 3, (B >> 2) & 3, B & 3
        prod = m.m1[a0, b0] * m.m2[a0, a1, b0, b1] * m.m3[a0, a1, b0, b1, a2, b2]
        err = max(err, abs(prod - m.JG[A, B]))
print("   max |m1*m2*m3 - J_AB| =", err)
assert err < 1e-15

perr = 0.0
pi3 = m.piG.reshape(4, 4, 4)
for B in range(64):
    b0, b1, b2 = (B >> 4) & 3, (B >> 2) & 3, B & 3
    perr = max(perr, abs(m.p1[b0] * m.p2[b0, b1] * m.p3[b0, b1, b2] - m.piG[B]))
print("   max |p1*p2*p3 - pi_B|  =", perr)
assert perr < 1e-17

print("== check 1b: row sums of the collapsed machine ==")
T = build_transitions(m)
rows = np.zeros(NSTATE)
for (u, v, w, tag) in T:
    rows[u] += w
for u in range(NSTATE):
    if u == ST_E:
        continue
    print(f"   row {ST_NAMES[u]:6s} sum = {rows[u]:.15f}")
    assert abs(rows[u] - 1.0) < 1e-13

print("== check 1c: collapsed machine == brute-force generative model ==")
nonvac = 0
for seed in range(4):
    r = np.random.default_rng(100 + seed)
    for (n, mlen) in [(0, 0), (1, 0), (0, 3), (3, 3), (4, 2), (5, 6), (6, 3)]:
        x, y = rand_seq(r, n), rand_seq(r, mlen)
        # seed 3 is the DEFECTIVE case lam_G = mu_G (kappa_G = 1): the G type
        # never terminates, so its mass is lost, but Z stays positive because
        # paths confined to F survive -- the comparison is NOT vacuous.
        mdl = random_model(t=[0.15, 0.4, 1.0, 0.03][seed], seed=seed,
                           equal_rates_G_only=(seed == 3))
        fb = forward_backward(mdl, x, y, want_counts=False)
        bp = brute_prob(mdl, x, y)
        rel = abs(fb['Z'] - bp) / max(bp, 1e-300)
        print(f"   seed={seed} |x|={n} |y|={mlen}  Z={fb['Z']:.12e}  brute={bp:.12e}  rel={rel:.2e}")
        assert rel < 1e-11, (seed, n, mlen, rel)
        if seed == 3 and n and mlen:
            assert fb['Z'] > 0, "kappa_G=1 must leave the F-only paths intact"
        nonvac += int(fb['Z'] > 0)
print(f"   ({nonvac} of 28 comparisons have Z > 0)")
print("OK")

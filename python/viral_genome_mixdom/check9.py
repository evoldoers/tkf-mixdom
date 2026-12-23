"""Check 9: input validity (spec sec:valid) and the frame-preserving MEA
state machine (spec sec:framemachine)."""
import itertools, time
import numpy as np
import alphabet as A
import validate as V
import mea
import fb
from annot import annotation_mask, LABELS
from common import random_model

rng = np.random.default_rng(7)

# ------------------------------------------------- 9a regex == automaton
print("== check 9a: the regex and the linear-time automaton accept the same language ==")
chars = list(A.ALPHABET) + list(A.SYNONYM)
for _ in range(4000):
    s = ''.join(rng.choice(chars, int(rng.integers(0, 11))))
    assert V.is_valid_regex(s) == V.is_valid(s), s
red, tot = 'anA.@', 0
for n in range(7):
    for t in itertools.product(red, repeat=n):
        s = ''.join(t); tot += 1
        assert V.is_valid_regex(s) == V.is_valid(s), s
print(f"   4000 random strings over all 20 characters, and all {tot} strings of"
      f" length <= 6 over {red!r}: identical verdicts")

# --------------------------------------------- 9b the backtracking hazard
print("== check 9b: the regex takes exponential time to REJECT ==")
print("   'a'*n + '.AAAA.' -- a permissive run, then four codon-forced characters")
print("   pinned between codon-prohibited ones, which 3 cannot divide:")
prev = None
for n in (16, 20, 24, 28, 32, 34):
    s = 'a' * n + '.AAAA.'
    assert not V.is_valid(s)
    t0 = time.perf_counter(); V.is_valid_regex(s); dt = time.perf_counter() - t0
    t0 = time.perf_counter(); V.is_valid(s);       da = time.perf_counter() - t0
    g = f"{(dt/prev)**0.25:.3f}" if prev else "  -- "
    print(f"   n={n:>3}  regex {dt*1e3:10.3f} ms   automaton {da*1e3:7.3f} ms"
          f"   ratio {dt/da:7.1f}x   per-character growth {g}")
    prev = dt
print("   The tilings of n permissive characters by 1s and 3s grow like the")
print("   Padovan constant 1.4656^n, and a backtracking engine enumerates them")
print("   all before failing.  The measured growth matches.  Use the automaton:")
print("   a 30 kb genome is not n=34.")

# ------------------------------------------------------- 9c explain()
print("== check 9c: the failure report points at a real obstruction ==")
for s, why in [('..ACGT..', 'codon-prohibited character cuts a run of 4 short'),
               ('A', 'ends mid-codon'), ('ACGTA', 'ends mid-codon')]:
    pos, msg = V.explain(s)
    assert not V.is_valid(s)
    print(f"   {s!r:>12} -> position {pos}: {msg}   [{why}]")
assert V.explain('aaACGTaa') is None
print("   'aaACGTaa' is valid: permissive flanks absorb the frame (sec:alphabet)")

# ------------------------------- 9d the two frame formulations agree
print("== check 9d: unit DP == the (phi, inA, inB) automaton ==")

def random_labels(n, p=0.55, r=rng):
    out = []
    while len(out) < n:
        if n - len(out) >= 3 and r.random() < p:
            out += [('G', 1), ('G', 2), ('G', 3)]
        else:
            out += ['F']
    return out

mdl = random_model(t=0.5, seed=3)
NS = 4
lens = [int(rng.integers(6, 13)) for _ in range(NS)]
seqs = [list(rng.integers(0, 4, L)) for L in lens]
labs = [random_labels(L) for L in lens]
P = {}
for x, y in itertools.combinations(range(NS), 2):
    out = fb.run(mdl, seqs[x], seqs[y],
                 mask=annotation_mask(lens[x], lens[y], labs[x], labs[y]))
    assert out['Z'] > 0
    P[(x, y)] = mea.label_posteriors(out, lens[x], lens[y])
leaves = [mea.Profile.leaf(s, labs[s], NS) for s in range(NS)]

worst = 0.0
for x, y in itertools.combinations(range(NS), 2):
    S = mea.profile_score(leaves[x], leaves[y], P)
    su, _ = mea.frame_mea_units(leaves[x], leaves[y], S)
    sa, _ = mea.frame_mea_auto(leaves[x], leaves[y], S)
    assert np.isfinite(su) and np.isfinite(sa)
    worst = max(worst, abs(su - sa))
print(f"   agree on all {NS*(NS-1)//2} leaf pairs, worst |delta| = {worst:.2e}")
print("   (both are always feasible: emit all of A's units, then all of B's)")

# ---------------- 9e the column phase ALONE is not enough (negative control)
print("== check 9e: tracking the column phase alone is INSUFFICIENT ==")
lx = [('G', 1), ('G', 2), ('G', 3)]
ly = lx * 2
Q = np.zeros((4, 3, 6))
Q[mea.LAB_IX[('G', 1)], 0, 0] = 1.0       # x's phase 1 prefers y's FIRST codon
Q[mea.LAB_IX[('G', 3)], 2, 5] = 1.0       # x's phase 3 prefers y's SECOND
Ax, Bx = mea.Profile.leaf(0, lx, 2), mea.Profile.leaf(1, ly, 2)
Sx = mea.profile_score(Ax, Bx, {(0, 1): Q})
s_un, _ = mea.mea_dp(Sx.sum(0))
s_u, _ = mea.frame_mea_units(Ax, Bx, Sx)
s_a, _ = mea.frame_mea_auto(Ax, Bx, Sx)
s_c, p_c = mea.frame_mea_colauto(Ax, Bx, Sx)
print(f"   unconstrained {s_un:.3f} | units {s_u:.3f} | (phi,inA,inB) {s_a:.3f}"
      f" | column phase only {s_c:.3f}")
assert abs(s_u - s_a) < 1e-12 and s_c > s_u + 0.5
mv = [(a, b) for a, b in p_c if a >= 0 and b >= 0]
print(f"   the column-phase DP returns matches {mv}: x's codon is split across")
print("   columns with x gapped between them.  The column label string is still")
print("   valid, so phase alone cannot see the error -- the state must record")
print("   WHICH profile is mid-codon.  This is the trap documented in the spec.")

# ------------------------------------ 9f properties of the output MSA
def frame_report(prof):
    if not V.is_valid_labels([{l} for l in prof.labels]):
        return 'column label string is not valid'
    for kind, i in V.codon_units(prof.labels):
        if kind != 'G':
            continue
        blk = prof.cols[i:i+3] >= 0
        if not (blk.all(axis=0) | (~blk).all(axis=0)).all():
            return f'codon at column {i} is split by a gap'
    return None

print("== check 9f: the decoder keeps the frame; the plain one does not ==")
order = list(range(NS))
pf = {m: mea.progressive(order, leaves, P, NS, frame=True, method=m)
      for m in ('units', 'auto')}
for m, p in pf.items():
    assert frame_report(p) is None, (m, frame_report(p))
    print(f"   frame/{m:>5}: {len(p)} columns, frame-preserving")
broken = 0
for seed in range(40):
    o = list(np.random.default_rng(100 + seed).permutation(NS))
    if frame_report(mea.progressive(o, leaves, P, NS, frame=False)) is not None:
        broken += 1
pp = mea.progressive(order, leaves, P, NS, frame=False)
print(f"   plain      : {broken}/40 merge orders break the frame"
      f"   (e.g. {frame_report(pp)})")
assert broken > 0, "negative control vacuous"

print("== check 9g: the alignments still spell the input sequences ==")
for nm, p in (('plain', pp), ('frame', pf['units'])):
    for s in range(NS):
        col = p.cols[:, s]
        assert list(col[col >= 0]) == list(range(lens[s])), (nm, s)
    print(f"   {nm}: every row, gaps removed, is the original sequence")

print("== check 9h: what the constraint costs ==")
free = 0; tried = 0; worstgap = 0.0
for seed in range(200):
    r = np.random.default_rng(seed)
    m2 = random_model(t=float(r.uniform(0.2, 1.5)), seed=seed % 7)
    nx, ny = int(r.integers(6, 14)), int(r.integers(6, 14))
    xx, yy = list(r.integers(0, 4, nx)), list(r.integers(0, 4, ny))
    lxx = random_labels(nx, float(r.uniform(0.2, 0.9)), r)
    lyy = random_labels(ny, float(r.uniform(0.2, 0.9)), r)
    o = fb.run(m2, xx, yy, mask=annotation_mask(nx, ny, lxx, lyy))
    if o['Z'] <= 0:
        continue
    tried += 1
    Pp = {(0, 1): mea.label_posteriors(o, nx, ny)}
    Aa, Bb = mea.Profile.leaf(0, lxx, 2), mea.Profile.leaf(1, lyy, 2)
    Ss = mea.profile_score(Aa, Bb, Pp)
    a1, _ = mea.mea_dp(Ss.sum(0)); a2, _ = mea.frame_mea_units(Aa, Bb, Ss)
    assert a1 >= a2 - 1e-9
    worstgap = max(worstgap, a1 - a2)
    free += (a1 - a2) < 1e-9
print(f"   on {tried} random annotated pairs the constraint was FREE {free} times"
      f" (largest gap {worstgap:.2e})")
print(f"   but it is genuinely binding: the 9e pair costs {s_un - s_u:.1f}.")
print("   Where it bites in practice is the progressive merge (9f), not the pair.")

print("== check 9i: the two consistency transforms ==")

def eq_consistency_by_hand(P, seqs, iters=1):
    """eq:consistency written out directly, as the normative comparator."""
    S = {k: v.sum(0) for k, v in P.items()}
    g = lambda d, x, y: d[(x, y)] if (x, y) in d else d[(y, x)].T
    for _ in range(iters):
        out = {}
        for (x, y) in S:
            acc = 2.0 * g(S, x, y)
            for z in seqs:
                if z not in (x, y):
                    acc = acc + g(S, x, z) @ g(S, z, y)
            out[(x, y)] = acc / len(seqs)
        S = out
    return S

ALL = list(range(NS))

# (1) all residues labelled F: the frame transform, summed, is the blind one
flat = [['F'] * L for L in lens]
Pf = {}
for x, y in itertools.combinations(range(NS), 2):
    o = fb.run(mdl, seqs[x], seqs[y],
               mask=annotation_mask(lens[x], lens[y], flat[x], flat[y]))
    Pf[(x, y)] = mea.label_posteriors(o, lens[x], lens[y])
cf, cb = mea.consistency_frame(Pf, ALL, 2), mea.consistency_blind(Pf, ALL, 2)
d = max(np.abs(cf[k].sum(0) - cb[k]).max() for k in Pf)
print(f"   every residue labelled F: frame (summed) == blind ({d:.1e})")
assert d < 1e-12

# (2) committed but MIXED labels: still identical, and that is the real result
cf = mea.consistency_frame(P, ALL, 1); cb = mea.consistency_blind(P, ALL, 1)
d = max(np.abs(cf[k].sum(0) - cb[k]).max() for k in P)
print(f"   committed MIXED labels: still identical ({d:.1e}).  A cross term")
print("   A[l1] @ B[l2] with l1 != l2 needs the intermediate residue z_k to")
print("   carry two labels at once, which a committed annotation forbids.")
assert d < 1e-12

# (3) nothing committed: now they part company
Pu = {}
for x, y in itertools.combinations(range(NS), 2):
    Pu[(x, y)] = mea.label_posteriors(fb.run(mdl, seqs[x], seqs[y]), lens[x], lens[y])
cf = mea.consistency_frame(Pu, ALL, 1); cb = mea.consistency_blind(Pu, ALL, 1)
d = max(np.abs(cf[k].sum(0) - cb[k]).max() for k in Pu)
rel = d / max(cb[k].max() for k in Pu)
print(f"   UNANNOTATED: they differ by {d:.4f} ({rel:.0%} of the largest entry)")
assert rel > 0.01
print("   => eq:consistency-frame changes nothing unless labels are UNcommitted,")
print("      while the frame machine REQUIRES them committed: the two variants")
print("      address different regimes.")

# (4) REGRESSION: PARTIAL annotation -- some sequences committed, some not.
# A hybrid that computes the scalar product and then shares it out along the
# label axis in proportion to the direct term returns ZERO wherever the direct
# term is zero, which is exactly where the transform is supposed to act.
print("== check 9j: eq:consistency under PARTIAL annotation (regression) ==")
LP = 6
rp = np.random.default_rng(5)
mp = random_model(t=0.5, seed=2)
sp = [list(rp.integers(0, 4, LP)) for _ in range(3)]
lp = [['F'] * LP, [('G', 1), ('G', 2), ('G', 3)] * 2, None]   # F / coding / none
Pp = {}
for x, y in itertools.combinations(range(3), 2):
    o = fb.run(mp, sp[x], sp[y], mask=annotation_mask(LP, LP, lp[x], lp[y]))
    assert o['Z'] > 0
    Pp[(x, y)] = mea.label_posteriors(o, LP, LP)
ref = eq_consistency_by_hand(Pp, [0, 1, 2], iters=1)
got = mea.consistency_blind(Pp, [0, 1, 2], iters=1)
d = max(np.abs(got[k] - ref[k]).max() for k in ref)
print(f"   consistency_blind == eq:consistency written out by hand: {d:.2e}")
assert d < 1e-12

# and prove the test is not vacuous: the pair with NO direct support anywhere
direct = Pp[(0, 1)].sum(0)
gained = (direct <= 1e-15) & (ref[(0, 1)] > 1e-9)
print(f"   pair (0,1) -- all-F against all-coding -- has zero direct support in")
print(f"   {int((direct <= 1e-15).sum())}/{direct.size} cells, of which {int(gained.sum())}"
      f" acquire mass through the")
print(f"   unannotated intermediate (up to {ref[(0,1)].max():.3f}).  Those are the")
print("   cells a proportional-share rule discards, so this corpus is decisive.")
assert gained.sum() > 0
print("OK")

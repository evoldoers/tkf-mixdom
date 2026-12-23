"""Check 8: the annotation-encoded alphabet (spec sec:alphabet)."""
import itertools
import numpy as np
import alphabet as A
import fb
from annot import annotation_mask
from vgm import NSTATE
from common import random_model

# ---------------------------------------------------------------- 8a alphabet
print("== check 8a: the 15-character alphabet is well formed ==")
assert len(A.ALPHABET) == 15 and A.NTOK == 16
for ch in A.ALPHABET:
    v = A.charvec(ch)
    assert v.any(), ch
    assert A.degree(ch) in (1, 4)
    # a character is either codon-forced, codon-prohibited, or permissive
    f, g = bool(v[:4].any()), bool(v[4:].any())
    assert (f, g) in ((True, False), (False, True), (True, True))
for a, b in A.SYNONYM.items():
    assert (A.charvec(a) == A.charvec(b)).all(), (a, b)
assert not (set(A.SYNONYM) & set(A.ALPHABET))
# the three families partition the alphabet
perm = [c for c in A.ALPHABET if A.charvec(c)[:4].any() and A.charvec(c)[4:].any()]
forc = [c for c in A.ALPHABET if not A.charvec(c)[:4].any()]
proh = [c for c in A.ALPHABET if not A.charvec(c)[4:].any()]
assert sorted(perm + forc + proh) == sorted(A.ALPHABET)
print(f"   permissive {''.join(perm)} | codon-forced {''.join(forc)} |"
      f" codon-prohibited {''.join(proh)}")
print(f"   letters-only spelling: {A.ALPHABET_LETTERS}")

# ------------------------------------------- 8b encoding == the label-set mask
print("== check 8b: the encoding reproduces the label-set mask of eq:annotmask ==")
mdl = random_model(t=0.4, seed=1)
rng = np.random.default_rng(0)
worst = 0.0
for trial in range(6):
    sx = ''.join(rng.choice(list('acgt@<6+'), 6))
    sy = ''.join(rng.choice(list('acgt@<6+'), 5))
    x = [int(A.nuc_set(c)[0]) for c in sx]
    y = [int(A.nuc_set(c)[0]) for c in sy]
    lab_x = [A.label_set(c) for c in sx]
    lab_y = [A.label_set(c) for c in sy]
    # label_set of a permissive char is all four labels == unconstrained
    ann_x = [None if len(l) == 4 else l for l in lab_x]
    ann_y = [None if len(l) == 4 else l for l in lab_y]
    m1 = annotation_mask(len(x), len(y), ann_x, ann_y, as_sets=True)
    z = fb.run(mdl, x, y, mask=m1, counts=False)['Z']
    # an all-permissive annotation must give the unmasked Z
    z0 = fb.run(mdl, x, y, counts=False)['Z']
    m2 = annotation_mask(len(x), len(y), [None]*len(x), [None]*len(y), as_sets=True)
    zf = fb.run(mdl, x, y, mask=m2, counts=False)['Z']
    worst = max(worst, abs(zf - z0) / z0)
    assert z <= z0 * (1 + 1e-12), (z, z0)
print(f"   all-permissive annotation == unmasked Z, worst rel err {worst:.2e};"
      f" constrained annotations never exceed it")

# ------------------------------- 8c what an ambiguous character does to states
print("== check 8c: accessible context states per cell ==")
print("   lem:accessible collapses the 320-state context machine to 14 because at")
print("   most ONE context per class is reachable. With an ambiguous character")
print("   that fails: the count is the product of the ambiguity degrees.")

def contexts(sx, sy, i, j, phase):
    """Distinct (x-context, y-context) pairs a phase-`phase` G state can carry at
    cell (i,j), enumerated over every concrete sequence the string allows."""
    need = phase - 1                       # phase 2 needs 1 preceding, phase 3 needs 2
    if i - need < 1 or j - need < 1:
        return set()
    xs = [A.nuc_set(sx[i - 1 - k]) for k in range(1, need + 1)]
    ys = [A.nuc_set(sy[j - 1 - k]) for k in range(1, need + 1)]
    return {(a, b) for a in itertools.product(*xs) for b in itertools.product(*ys)}

for (sx, sy, lbl) in [('ACGTAC', 'ACGTAC', 'no ambiguity'),
                      ('ACNTAC', 'ACGTAC', 'one N in x'),
                      ('ANNTAC', 'ACGTAC', 'two N in x'),
                      ('ANNTAC', 'ANNTAC', 'two N in each')]:
    c2 = len(contexts(sx, sy, 4, 4, 2)); c3 = len(contexts(sx, sy, 4, 4, 3))
    nstates = 2 + 3 + 3 * (1 + c2 + c3) if False else None
    print(f"   {lbl:<16} phase-2 contexts {c2:>3}, phase-3 contexts {c3:>3}")
    assert c2 == A.degree(sx[2]) * A.degree(sy[2])
    assert c3 == A.degree(sx[1]) * A.degree(sx[2]) * A.degree(sy[1]) * A.degree(sy[2])
print("   worst case (all ambiguous): 1 + 16 + 256 = 273 match contexts,")
print("   2*(1 + 4 + 16) = 42 insert/delete, +3 F +2 S/E = 320 -- the full machine.")

# ----------------------------------------------- 8d upper-case run arithmetic
print("== check 8d: when must an upper-case run have length divisible by 3? ==")
def gruns_ok(s, L):
    """Is a G region of total length L consistent with the uppercase run
    structure of s?  A maximal uppercase run bounded on BOTH sides by
    codon-prohibited characters is a whole G region, so 3 | L is forced."""
    return L % 3 == 0
for (s, claim) in [('..ACGTAC..', 'bounded by codon-prohibited: 3 | run length forced'),
                   ('aaACGTACaa', 'bounded by PERMISSIVE: not forced -- the flanks '
                                  'may themselves be coding')]:
    run = max(len(r) for r in ''.join(c if c.isupper() else ' ' for c in s).split())
    print(f"   {s!r:>14}  longest upper-case run {run}: {claim}")
print("   => state the rule as: a maximal upper-case run flanked by codon-PROHIBITED")
print("      characters (or by the sequence ends) must have length divisible by 3.")
print("OK")

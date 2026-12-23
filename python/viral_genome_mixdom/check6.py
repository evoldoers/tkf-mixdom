"""Check 6: annotation masks partition the path space; bands are conservative."""
import itertools
import numpy as np
import fb
from annot import annotation_mask, band_mask, wavefront, diag_window_cells, LABELS
from common import random_model, rand_seq

r = np.random.default_rng(3)
mdl = random_model(t=0.5, seed=1)

print("== check 6a: summing over every ancestor annotation recovers Z ==")
for (n, m) in [(4, 4), (5, 3), (3, 6)]:
    x, y = rand_seq(r, n), rand_seq(r, m)
    Z = fb.run(mdl, x, y, counts=False)['Z']
    tot = 0.0
    for lab in itertools.product(LABELS, repeat=n):
        msk = annotation_mask(n, m, ann_x=list(lab))
        tot += fb.run(mdl, x, y, mask=msk, counts=False)['Z']
    print(f"   |x|={n} |y|={m}: sum over {len(LABELS)**n} annotations = {tot:.12e}, Z = {Z:.12e},"
          f" rel={abs(tot-Z)/Z:.2e}")
    assert abs(tot - Z) / Z < 1e-12

print("== check 6b: summing over every (ancestor, descendant) annotation recovers Z ==")
n, m = 3, 3
x, y = rand_seq(r, n), rand_seq(r, m)
Z = fb.run(mdl, x, y, counts=False)['Z']
tot = 0.0
for lx in itertools.product(LABELS, repeat=n):
    for ly in itertools.product(LABELS, repeat=m):
        msk = annotation_mask(n, m, ann_x=list(lx), ann_y=list(ly))
        tot += fb.run(mdl, x, y, mask=msk, counts=False)['Z']
print(f"   sum over {len(LABELS)**(n+m)} joint annotations = {tot:.12e}, Z = {Z:.12e},"
      f" rel={abs(tot-Z)/Z:.2e}")
assert abs(tot - Z) / Z < 1e-12

print("== check 6c: a band wide enough to cover the matrix reproduces Z exactly ==")
for (n, m) in [(6, 6), (8, 4)]:
    x, y = rand_seq(r, n), rand_seq(r, m)
    Z = fb.run(mdl, x, y, counts=False)['Z']
    path = [(i, i * m // max(n, 1)) for i in range(n + 1)]
    msk, lo, hi = band_mask(n, m, path, max(n, m))
    Zb = fb.run(mdl, x, y, mask=msk, counts=False)['Z']
    print(f"   |x|={n} |y|={m}: wide band Z={Zb:.12e} vs {Z:.12e} rel={abs(Zb-Z)/Z:.2e}")
    assert abs(Zb - Z) / Z < 1e-13
    msk2, lo2, hi2 = band_mask(n, m, path, 1)
    Zn = fb.run(mdl, x, y, mask=msk2, counts=False)['Z']
    print(f"      narrow band (B=1): Z={Zn:.6e}  ratio to full = {Zn/Z:.6f} (must be <= 1)")
    assert 0 < Zn <= Z * (1 + 1e-12)
# spec lem:wavefront: the band's active rows per anti-diagonal are contiguous
print("== check 6d: banded cell set is a contiguous wavefront (lem:wavefront) ==")
rr = np.random.default_rng(5)
for (n, m, B, seed) in [(20, 18, 2, 0), (30, 26, 3, 1), (40, 44, 4, 2)]:
    r2 = np.random.default_rng(seed); i = j = 0; path = [(0, 0)]
    while i < n or j < m:
        if i == n: j += 1
        elif j == m: i += 1
        else:
            c = r2.choice(3, p=[0.6, 0.2, 0.2]); i += (c != 1); j += (c != 2)
        path.append((i, j))
    _, lo, hi = band_mask(n, m, path, B)
    w = [wavefront(lo, hi, k) for k in range(n + m + 1)]   # asserts contiguity
    wid = [b - a + 1 for a, b in (x for x in w if x)]
    cells = sum(wid)
    print(f"   n={n} m={m} B={B}: wavefront width {min(wid)}-{max(wid)},"
          f" row window {int((hi-lo).min())}-{int((hi-lo).max())},"
          f" banded cells {cells}/{(n+1)*(m+1)} = {100*cells/((n+1)*(m+1)):.1f}%")
    assert cells == int(sum(hi - lo + 1))
# spec lem:bandsym: the envelope must not depend on which sequence is "x"
print("== check 6e: band(x,y) == band(y,x)^T  (lem:bandsym) ==")
def _cells(n, m, path, B):
    _, lo, hi = band_mask(n, m, path, B)
    return {(i, j) for i in range(n + 1) for j in range(lo[i], hi[i] + 1)}
rs = np.random.default_rng(11)
for (n, m, B, seed) in [(20, 18, 2, 0), (30, 12, 2, 3), (12, 30, 2, 4), (25, 25, 1, 5)]:
    r2 = np.random.default_rng(seed); i = j = 0; path = [(0, 0)]
    while i < n or j < m:
        if i == n: j += 1
        elif j == m: i += 1
        else:
            c = r2.choice(3, p=[0.5, 0.25, 0.25]); i += (c != 1); j += (c != 2)
        path.append((i, j))
    A = _cells(n, m, path, B)
    Bt = {(i, j) for (j, i) in _cells(m, n, [(b, a) for (a, b) in path], B)}
    print(f"   n={n} m={m} B={B}: |band|={len(A)}  symmetric={A == Bt}")
    assert A == Bt, sorted(A ^ Bt)[:8]
# spec lem:bandequiv: for a contiguous monotone guide the row window and the
# anti-diagonal window are the SAME SET -- including around long gaps, where
# one might expect a row window to spread over a rectangle of rows.
print("== check 6f: row window == anti-diagonal window (lem:bandequiv) ==")
def _rowcells(n, m, path, B):
    _, lo, hi = band_mask(n, m, path, B)
    return {(i, j) for i in range(n + 1) for j in range(lo[i], hi[i] + 1)}
cases = {
    "long horizontal gap (insert 10)":
        ([(0,0),(1,1),(2,2)] + [(2,j) for j in range(3,13)]
         + [(2+t,12+t) for t in range(1,7)]),
    "horizontal gap 13 then vertical gap 14":
        ([(0,0),(1,1),(2,2)] + [(2,j) for j in range(3,16)]
         + [(i,15) for i in range(3,17)] + [(16+t,15+t) for t in range(1,5)]),
}
r3 = np.random.default_rng(17)
for t in range(12):
    mv, i, j = [], 0, 0
    for _ in range(int(r3.integers(6, 20))):
        c3 = r3.choice(3, p=[0.55, 0.225, 0.225])
        mv += [['M','I','D'][c3]] * (1 if c3 == 0 else int(r3.integers(1, 12)))
    p = [(0,0)]
    for ch in mv:
        i += (ch != 'I'); j += (ch != 'D'); p.append((i, j))
    cases[f"random guide {t}"] = p
for lbl, path in cases.items():
    n, m = path[-1]
    for B in (0, 1, 2, 3, 5):
        A = _rowcells(n, m, path, B)
        D = diag_window_cells(n, m, path, B)
        assert A == D, (lbl, B, len(A), len(D), sorted(A ^ D)[:6])
    if not lbl.startswith("random"):
        print(f"   {lbl}: identical at B=0,1,2,3,5 (|band|={len(A)} at B=5)")
print(f"   ... and on 12 random monotone guides x 5 half-widths")
print("OK")

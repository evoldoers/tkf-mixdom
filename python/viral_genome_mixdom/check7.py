"""Check 7: the numerical scaling prescribed in spec sec:scaling.

Implements the anti-diagonal scaling of eq:scalefac / eq:scaledZ / eq:scaledxi
LITERALLY as written and checks logZ, the state posteriors and the transition
counts against the unscaled reference -- and demonstrates that the per-cell
('1-D habit') recipe, which the spec explicitly forbids, is catastrophically
wrong in 2-D.
"""
import numpy as np
import fb
from vgm import NSTATE, ST_S, ST_E, emission_tables
from common import random_model, rand_seq


def _diag_cells(k, n, m):
    for i in range(max(0, k - m), min(n, k) + 1):
        yield i, k - i


def scaled_fb(mdl, x, y):
    """Spec sec:scaling, anti-diagonal variant."""
    n, m = len(x), len(y)
    T, tags = fb.transition_matrix_dense(mdl)
    Em = emission_tables(mdl, x, y)
    TE = T[:, ST_E]
    K = n + m
    c = np.ones(K + 1)
    f = np.zeros((NSTATE, n + 1, m + 1))
    f[ST_S, 0, 0] = 1.0

    def chi(k, kp):                       # eq:scalefac
        return 1.0 / np.prod(c[k + 1:kp + 1])

    # ---- forward
    for k in range(K + 1):
        for (i, j) in _diag_cells(k, n, m):
            if i or j:
                acc = np.zeros(NSTATE)
                for (di, dj) in fb.CLASSES:
                    if i - di < 0 or j - dj < 0:
                        continue
                    V = fb.VSET[(di, dj)]
                    acc[V] += chi(k - di - dj, k) * (T[:, V].T @ f[:, i - di, j - dj])
                f[:, i, j] = acc * Em[:, i, j]
            f[ST_E, i, j] = float(TE @ f[:, i, j])
        ck = sum(f[:, i, j].sum() for (i, j) in _diag_cells(k, n, m))
        c[k] = max(ck, 1e-300)
        for (i, j) in _diag_cells(k, n, m):
            f[:, i, j] /= c[k]
    logZ = np.log(c[:K + 1]).sum() + np.log(f[ST_E, n, m])      # eq:scaledZ

    # ---- backward
    b = np.zeros((NSTATE, n + 1, m + 1))
    b[ST_E, n, m] = 1.0
    for k in range(K, -1, -1):
        for (i, j) in _diag_cells(k, n, m):
            acc = np.zeros(NSTATE)
            if i == n and j == m:
                acc += TE
            for (di, dj) in fb.CLASSES:
                if i + di > n or j + dj > m:
                    continue
                V = fb.VSET[(di, dj)]
                kp = k + di + dj
                acc += chi(k, kp) * (T[:, V] @ (Em[V, i + di, j + dj] * b[V, i + di, j + dj]))
            b[:, i, j] += acc

    # ---- posteriors (eq:scaledZ) and transition counts (eq:scaledxi)
    fE = f[ST_E, n, m]
    post = f * b / fE
    xi = np.zeros((NSTATE, NSTATE))
    for (di, dj) in fb.CLASSES:
        V = fb.VSET[(di, dj)]
        for i in range(di, n + 1):
            for j in range(dj, m + 1):
                k = i + j - di - dj
                xi[:, V] += chi(k, i + j) * np.outer(
                    f[:, i - di, j - dj], Em[V, i, j] * b[V, i, j])
    xi[:, ST_E] += f[:, n, m]
    xi = xi * T / fE
    return logZ, post, xi


def percell_logZ(mdl, x, y):
    """The FORBIDDEN 1-D recipe, implemented literally."""
    n, m = len(x), len(y)
    T, _ = fb.transition_matrix_dense(mdl)
    Em = emission_tables(mdl, x, y)
    TE = T[:, ST_E]
    f = np.zeros((NSTATE, n + 1, m + 1))
    f[ST_S, 0, 0] = 1.0
    acc_log = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i or j:
                a = np.zeros(NSTATE)
                for (di, dj) in fb.CLASSES:
                    if i - di < 0 or j - dj < 0:
                        continue
                    V = fb.VSET[(di, dj)]
                    a[V] += T[:, V].T @ f[:, i - di, j - dj]
                f[:, i, j] = a * Em[:, i, j]
            f[ST_E, i, j] = float(TE @ f[:, i, j])
            cij = f[:, i, j].sum()
            if cij > 0:
                f[:, i, j] /= cij
                acc_log += np.log(cij)
    return acc_log + np.log(f[ST_E, n, m])


if __name__ == '__main__':
    r = np.random.default_rng(7)
    mdl = random_model(t=0.5, seed=1)
    print("  n x m    true logZ     anti-diagonal (spec)       per-cell (forbidden)")
    worst_z = worst_p = worst_x = 0.0
    for (n, m) in [(2, 2), (4, 4), (6, 5), (8, 8), (12, 10), (16, 14)]:
        x, y = rand_seq(r, n), rand_seq(r, m)
        ref = fb.run(mdl, x, y)
        true = np.log(ref['Z'])
        lz, post, xi = scaled_fb(mdl, x, y)
        pc = percell_logZ(mdl, x, y)
        dz = abs(lz - true) / abs(true)
        dp = np.abs(post - ref['post']).max()
        dx = np.abs(xi - ref['xi']).max()
        worst_z, worst_p, worst_x = max(worst_z, dz), max(worst_p, dp), max(worst_x, dx)
        print(f"  {n:2d}x{m:<2d}  {true:11.6f}   {lz:11.6f} (rel {dz:.1e})"
              f"   {pc:11.4f}  [off by {pc - true:+.1f}]")
        assert dz < 1e-13 and dp < 1e-12 and dx < 1e-12, (dz, dp, dx)
    print(f"\n  anti-diagonal scaling: worst rel logZ err {worst_z:.2e},"
          f" posterior {worst_p:.2e}, transition counts {worst_x:.2e}")

    # it must also survive lengths where the unscaled DP underflows
    x, y = rand_seq(r, 90), rand_seq(r, 85)
    lz, _, _ = scaled_fb(mdl, x, y)
    un = fb.run(mdl, x, y, counts=False)['Z']
    print(f"  |x|=90 |y|=85: scaled logZ={lz:.4f}; unscaled Z={un:.3e}"
          f" ({'UNDERFLOWED' if un == 0.0 else 'ok, log=%.4f' % np.log(un)})")
    assert np.isfinite(lz)
    print("OK")

"""Vectorised forward-backward on the reduced machine (same algorithm as vgm.forward_backward,
written with per-cell matrix-vector products so that EM runs at a usable speed).

Also implements the band and the annotation masks of the spec.
"""
import numpy as np
from vgm import (NSTATE, ST_S, ST_E, DELTA, build_transitions, emission_tables,
                 F_STATES, G_STATES, M_, I_, D_)

# destination states grouped by their (di, dj) advance
CLASSES = [(1, 1), (0, 1), (1, 0)]
CLASS_OF = {}
for v in range(NSTATE):
    d = tuple(DELTA[v])
    if d != (0, 0):
        CLASS_OF.setdefault(d, []).append(v)
VSET = {c: np.array(CLASS_OF[c]) for c in CLASSES}


def transition_matrix_dense(mdl):
    T = np.zeros((NSTATE, NSTATE))
    tags = {}
    for (u, v, w, tag) in build_transitions(mdl):
        T[u, v] += w
        tags.setdefault((u, v), []).append((w, tag))
    return T, tags


def run(mdl, x, y, mask=None, counts=True):
    n, m = len(x), len(y)
    T, tags = transition_matrix_dense(mdl)
    Em = emission_tables(mdl, x, y)
    if mask is not None:
        Em = Em * mask
    fwd = np.zeros((NSTATE, n + 1, m + 1))
    fwd[ST_S, 0, 0] = 1.0
    TE = T[:, ST_E]
    for i in range(n + 1):
        for j in range(m + 1):
            if i or j:
                acc = np.zeros(NSTATE)
                for (di, dj) in CLASSES:
                    if i - di < 0 or j - dj < 0:
                        continue
                    V = VSET[(di, dj)]
                    acc[V] += T[:, V].T @ fwd[:, i - di, j - dj]
                fwd[:, i, j] = acc * Em[:, i, j]
            fwd[ST_E, i, j] = float(TE @ fwd[:, i, j])
    Z = fwd[ST_E, n, m]
    out = {'Z': Z, 'fwd': fwd, 'Em': Em, 'T': T, 'tags': tags}
    if not counts or Z <= 0.0:
        return out
    bwd = np.zeros((NSTATE, n + 1, m + 1))
    bwd[ST_E, n, m] = 1.0
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            b = np.zeros(NSTATE)
            if i == n and j == m:
                b += TE                      # transitions into the End state
            for (di, dj) in CLASSES:
                if i + di > n or j + dj > m:
                    continue
                V = VSET[(di, dj)]
                b += T[:, V] @ (Em[V, i + di, j + dj] * bwd[V, i + di, j + dj])
            bwd[:, i, j] += b
    G = bwd * Em                              # G[v, cell]
    Acc = np.zeros((NSTATE, NSTATE))
    for (di, dj) in CLASSES:
        V = VSET[(di, dj)]
        g = G[np.ix_(V, np.arange(di, n + 1), np.arange(dj, m + 1))].reshape(len(V), -1)
        f = fwd[:, :n + 1 - di, :m + 1 - dj].reshape(NSTATE, -1)
        Acc[:, V] = f @ g.T
    # End carries no emission and has zero backward weight except at (n, m)
    Acc[:, ST_E] = fwd[:, n, m]
    xi = Acc * T / Z
    # split the shared (u,v) weight back onto its tags
    counts_by_tag = {}
    for (u, v), lst in tags.items():
        tot = T[u, v]
        if tot <= 0 or xi[u, v] == 0:
            continue
        for (w, tag) in lst:
            counts_by_tag[tag] = counts_by_tag.get(tag, 0.0) + xi[u, v] * w / tot
    out.update(bwd=bwd, counts=counts_by_tag, post=(fwd * bwd) / Z, xi=xi)
    return out

"""Forward simulation straight from the generative definition (no machine involved)."""
import numpy as np
from vgm import S_, M_, I_, D_, E_


def _sample_block(rng, taup, pi, Pt):
    """Sample one region: walk the 5-state TKF92 pair HMM, emitting real symbols."""
    u, v = [], []
    st = S_
    while True:
        p = taup[st]
        nxt = int(rng.choice(5, p=p / p.sum()))
        if nxt == E_:
            break
        if nxt == M_:
            a = int(rng.choice(len(pi), p=pi))
            b = int(rng.choice(len(pi), p=Pt[a] / Pt[a].sum()))
            u.append(a); v.append(b)
        elif nxt == I_:
            v.append(int(rng.choice(len(pi), p=pi)))
        else:
            u.append(int(rng.choice(len(pi), p=pi)))
        st = nxt
    return u, v


def codon_to_nuc(c):
    return [(c >> 4) & 3, (c >> 2) & 3, c & 3]


def simulate_pair(mdl, rng):
    """Sample (x, y, regions) from the generative model."""
    x, y, regions = [], [], []
    while rng.random() < mdl.kappa0:
        if rng.random() < mdl.vF:
            u, v = _sample_block(rng, mdl.taup['F'], mdl.piF, mdl.PF)
            xs, ys, d = list(u), list(v), 'F'
        else:
            u, v = _sample_block(rng, mdl.taup['G'], mdl.piG, mdl.PG)
            xs = [z for c in u for z in codon_to_nuc(c)]
            ys = [z for c in v for z in codon_to_nuc(c)]
            d = 'G'
        regions.append((d, len(xs), len(ys)))
        x += xs; y += ys
    return np.array(x, dtype=int), np.array(y, dtype=int), regions

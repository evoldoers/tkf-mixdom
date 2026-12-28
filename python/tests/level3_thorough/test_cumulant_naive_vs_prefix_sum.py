"""Compare O(L^2) naive vs O(L) cumulant-trick for the W tensor, on
the same pair_marg input.

The W tensor's definition:
  W[s, s'] = sum_{n1=0..L} sum_{n2=n1+1..L+1} P_n1[s] * (prod_{k=n1+1..n2-1} P_Ig[k]) * P_n2[s']

If naive == cumulant, the cumulant trick code is right (correct
formulation matches what the cumulant code actually computes).
If they differ, there is a bug in the cumulant trick itself.
"""
import os, sys, warnings
warnings.simplefilter('ignore')
os.environ.setdefault('JAX_ENABLE_X64', '1')
sys.path.insert(0, '.')
import numpy as np
import jax.numpy as jnp

from tkfmixdom.jax.tree.varanc_presence import NYI, PRESENT, DELETED


def W_naive(pair_marg_branch, eps=1e-30):
    """O(L^2) naive aggregator implementing the W definition directly.

    pair_marg_branch: (L, 3, 3) — q_n(parent_state, child_state) per col.
    Returns (5, 5) n_trans.
    """
    P_M = pair_marg_branch[:, PRESENT, PRESENT]
    P_I = pair_marg_branch[:, NYI, PRESENT]
    P_D = pair_marg_branch[:, PRESENT, DELETED]
    P_Ig = pair_marg_branch[:, NYI, NYI] + pair_marg_branch[:, DELETED, DELETED]
    L = pair_marg_branch.shape[0]

    # WFST states: S=0, M=1, I=2, D=3, E=4.
    P_state = np.zeros((L + 2, 5))
    P_state[0, 0] = 1.0   # S
    P_state[L + 1, 4] = 1.0   # E
    P_state[1:L + 1, 1] = P_M
    P_state[1:L + 1, 2] = P_I
    P_state[1:L + 1, 3] = P_D
    P_Ig_full = np.ones(L + 2)
    P_Ig_full[1:L + 1] = np.maximum(P_Ig, eps)

    W = np.zeros((5, 5))
    for n1 in range(L + 2):
        for n2 in range(n1 + 1, L + 2):
            geom = 1.0
            for k in range(n1 + 1, n2):
                geom *= P_Ig_full[k]
            for s in range(5):
                for sp in range(5):
                    W[s, sp] += P_state[n1, s] * geom * P_state[n2, sp]
    return W


def W_cumulant(pair_marg_branch, eps=1e-30):
    """Production cumulant trick path (exactly what
    tkf92_vbem._compute_n_trans_per_branch calls): the 6-state WFST
    tensor, lumped back to 5-state Pair HMM space."""
    from tkfmixdom.jax.tree.varanc_presence import (
        branch_W_tensor, lump_ins0_ins1,
    )
    W6 = branch_W_tensor(jnp.asarray(pair_marg_branch), eps=eps)
    return np.asarray(lump_ins0_ins1(W6))


# Small synthetic pair_marg for testing.
np.random.seed(0)
L = 12
pair_marg = np.zeros((L, 3, 3))
# Random irreversible q at each col: diag of [a, b, 1] with a, b in (0,1).
for n in range(L):
    a = np.random.uniform(0.3, 0.95)
    b = np.random.uniform(0.3, 0.95)
    # P(parent=NYI) = 0.5 (uniform); times row distribution.
    p_NYI = 0.4; p_P = 0.4; p_D = 0.2
    pair_marg[n, 0, 0] = p_NYI * a              # NYI -> NYI
    pair_marg[n, 0, 1] = p_NYI * (1 - a)        # NYI -> P
    pair_marg[n, 1, 1] = p_P * b                # P -> P
    pair_marg[n, 1, 2] = p_P * (1 - b)          # P -> D
    pair_marg[n, 2, 2] = p_D * 1.0              # D -> D

W_n = W_naive(pair_marg)
W_c = W_cumulant(pair_marg)

print("W_naive (O(L^2)):")
print(W_n.round(4))
print("\\nW_cumulant (production O(L)):")
print(W_c.round(4))
print("\\nDifference (naive - cumulant):")
print((W_n - W_c).round(4))
print(f"\\nMax |diff| = {np.max(np.abs(W_n - W_c)):.6e}")
print(f"Sum naive = {W_n.sum():.4f}, Sum cumulant = {W_c.sum():.4f}")

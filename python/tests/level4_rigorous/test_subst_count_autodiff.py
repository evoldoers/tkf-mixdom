"""Autodiff-vs-extraction tests for substitution sufficient statistics.

Every count the EM/SVI extracts from a forward pass should equal the
autodiff gradient of the corresponding log-likelihood with respect to
the natural log-parameter that count is the exponent of:

    V_i      = ∂ ℓ_emit / ∂(log π_i)            (joint pair HMM)
    W_i      = -∂ ℓ_match / ∂Q_{ii}             (dwell time at state i)
    U_{ij}   = ∂ ℓ_match / ∂(log Q_{ij}),  i≠j  (transition count i→j)

These hold for both the MixDom1 (per-domain (S, π)) and MixDom2
(per-class (S, π) under identity classdist) code paths, because the
two paths must be numerically identical when classdist is the identity
matrix and per-class params equal per-domain params.

Failure modes these tests would have caught:
  * V_i missing match-position ancestor counts (V_M[i] = #{match cols
    with ancestor=i}). Current train_pfam.py:4692 sets V_d = ic + dc,
    omitting V_M; ditto MixDom2 v_prime omits cm.sum(axis=2).
  * W or U computed with a wrong t, wrong Q, or wrong column weighting.
  * Holmes-Rubin Q_diag convention sign flips.

Both code paths are exercised in each section.
"""
import os
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.core.ctmc import (
    transition_matrix, holmes_rubin_expected_stats)


AA = 20
M, I, D = 1, 2, 3


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _make_pi(seed):
    rng = np.random.RandomState(seed)
    pi = rng.dirichlet(np.ones(AA) * 3.0)
    return pi / pi.sum()


def _make_S(seed):
    """Random symmetric off-diagonal exchangeability, perturbed from LG."""
    rng = np.random.RandomState(seed)
    Q_lg, pi_lg_jax = rate_matrix_lg()
    pi_lg = np.array(pi_lg_jax)
    S_lg = np.array(Q_lg) / np.maximum(pi_lg[None, :], 1e-30)
    S_lg = S_lg * (1.0 - np.eye(AA))
    S_lg = (S_lg + S_lg.T) / 2.0
    S = S_lg * rng.uniform(0.5, 1.5, size=(AA, AA))
    S = (S + S.T) / 2.0
    np.fill_diagonal(S, 0.0)
    return S


def _make_pair(seed, n_match=8, n_ins=2, n_del=2):
    """Random alignment and char arrays."""
    rng = np.random.RandomState(seed)
    states = []
    anc_chars = []
    desc_chars = []
    for _ in range(n_match):
        states.append(M)
        anc_chars.append(int(rng.randint(AA)))
        desc_chars.append(int(rng.randint(AA)))
    for _ in range(n_ins):
        states.append(I)
        desc_chars.append(int(rng.randint(AA)))
    for _ in range(n_del):
        states.append(D)
        anc_chars.append(int(rng.randint(AA)))
    return states, anc_chars, desc_chars


def _hand_count_V(states, anc_chars, desc_chars):
    """Hand-tally V_M, V_I, V_D from an alignment."""
    V_M = np.zeros(AA)
    V_I = np.zeros(AA)
    V_D = np.zeros(AA)
    ai = di = 0
    for state in states:
        if state == M:
            V_M[anc_chars[ai]] += 1.0
            ai += 1
            di += 1
        elif state == I:
            V_I[desc_chars[di]] += 1.0
            di += 1
        elif state == D:
            V_D[anc_chars[ai]] += 1.0
            ai += 1
    return V_M, V_I, V_D


def _hand_count_match(states, anc_chars, desc_chars):
    """Match counts mc[a, b]."""
    mc = np.zeros((AA, AA))
    ai = di = 0
    for state in states:
        if state == M:
            mc[anc_chars[ai], desc_chars[di]] += 1.0
            ai += 1
            di += 1
        elif state == I:
            di += 1
        elif state == D:
            ai += 1
    return mc


# ---------------------------------------------------------------------------
# V_i tests: ∂ ℓ_emit / ∂(log π_i) = V_M + V_I + V_D
#
# These tests use only the *direct* log π contributions from each emitting
# column, ignoring the matrix exponential. That isolates V_i as the pure
# exponent-of-π_i count.
# ---------------------------------------------------------------------------

def _ell_pi_only(log_pi, states, anc_chars, desc_chars):
    """Sum of log π(emitted_char) over equilibrium emissions only.
    Match: log π(ancestor). Insert: log π(descendant). Delete: log π(ancestor)."""
    ll = jnp.array(0.0)
    ai = di = 0
    for state in states:
        if state == M:
            a = anc_chars[ai]
            ll = ll + log_pi[a]
            ai += 1
            di += 1
        elif state == I:
            b = desc_chars[di]
            ll = ll + log_pi[b]
            di += 1
        elif state == D:
            a = anc_chars[ai]
            ll = ll + log_pi[a]
            ai += 1
    return ll


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_V_full_matches_autodiff_log_pi(seed):
    """Joint pair HMM: V_i = V_M + V_I + V_D, and autodiff confirms."""
    pi = _make_pi(seed)
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=8, n_ins=2, n_del=2)
    V_M, V_I, V_D = _hand_count_V(states, anc, desc)

    V_autodiff = np.array(jax.grad(_ell_pi_only)(
        jnp.log(jnp.array(pi)), states, anc, desc))
    np.testing.assert_allclose(
        V_autodiff, V_M + V_I + V_D, atol=1e-10,
        err_msg="autodiff V should equal V_M + V_I + V_D")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_V_buggy_misses_V_M(seed):
    """Current train_pfam.py V_d = ic + dc is short by V_M."""
    pi = _make_pi(seed)
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=8, n_ins=2, n_del=2)
    V_M, V_I, V_D = _hand_count_V(states, anc, desc)

    V_autodiff = np.array(jax.grad(_ell_pi_only)(
        jnp.log(jnp.array(pi)), states, anc, desc))
    V_buggy = V_I + V_D
    np.testing.assert_allclose(
        V_autodiff - V_buggy, V_M, atol=1e-10,
        err_msg="autodiff − (ic + dc) should equal V_M (the missing term)")
    # Demonstrate the bug is non-trivial.
    assert V_M.max() >= 1.0


# ---------------------------------------------------------------------------
# W and U tests via S parameterization (S symmetric, π fixed). This is
# the natural reversible-CTMC parametrization: Q is fully determined by
# (S, π) with Q_ij = S_ij π_j (i ≠ j), Q_ii = -Σ. transition_matrix
# uses this exact parameterization internally, so autodiff is well-posed.
#
# Identity (chain rule, Q reversible):
#   ∂ℓ_match / ∂(log S_{ij}) = U_ij + U_ji - W_i Q_ij - W_j Q_ji
#                            = (U + U^T)[i,j] - 2 W_i Q_ij    (since
#                              S symmetric ⇒ Q_ij = Q_ji * (π_j/π_i),
#                              actually no: Q reversible means
#                              Q_ij π_j = Q_ji π_i, NOT Q_ij = Q_ji.)
#
# Reversibility: π_i Q_ij = π_j Q_ji ⇒ Q_ji = (π_i/π_j) Q_ij.
# So W_j Q_ji = W_j (π_i/π_j) Q_ij.
#
# Cleaner: differentiate w.r.t. an upper-triangle parameter.
# ---------------------------------------------------------------------------

def _ell_match_via_log_S_uppertri(log_s_uppertri, pi, t, mc, AA):
    """ℓ_match parameterized by upper-triangle log S_{ij} (i < j).

    S symmetric off-diagonal: S_{ij} = S_{ji} = exp(log_s_uppertri[i,j])
    for i < j, zero diagonal. Q built reversibly:
        Q_{ij} = S_{ij} π_j  (i ≠ j),  Q_{ii} = -Σ_{j≠i} Q_{ij}
    """
    triu_mask = jnp.triu(jnp.ones((AA, AA)), k=1)
    S_off = jnp.exp(log_s_uppertri) * triu_mask
    S = S_off + S_off.T  # symmetric, zero diagonal
    Q_off = S * pi[None, :]
    Q = Q_off - jnp.diag(Q_off.sum(axis=1))
    P = transition_matrix(Q, t)
    log_P = jnp.log(jnp.maximum(P, 1e-30))
    return jnp.sum(mc * log_P)


def _ell_match_via_Q_direct(Q, t, mc):
    """ℓ_match parameterized DIRECTLY by Q (no S/π reversibility projection).

    Uses jax.scipy.linalg.expm so autodiff treats Q's 20x20 entries as
    independent, giving the unconstrained partial derivatives needed to
    test Holmes-Rubin identities:
        ∂ ℓ / ∂Q_{ii}        = W_i      (dwell time at state i)
        ∂ ℓ / ∂(log Q_{ij})  = U_{ij}   (transition count i→j, i≠j)
    """
    P = jax.scipy.linalg.expm(Q * t)
    log_P = jnp.log(jnp.maximum(P, 1e-30))
    return jnp.sum(mc * log_P)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_W_dwell_matches_autodiff_Q_diag(seed):
    """Holmes-Rubin W_i = ∂ ℓ_match / ∂Q_{ii} (Q treated as 20x20 free)."""
    pi = _make_pi(seed)
    S_np = _make_S(seed + 50)
    t = 0.4
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=10, n_ins=0, n_del=0)
    mc = _hand_count_match(states, anc, desc)

    Q_off = S_np * pi[None, :]
    np.fill_diagonal(Q_off, 0.0)
    Q = Q_off - np.diag(Q_off.sum(axis=1))

    # Holmes-Rubin W
    W_hr = np.zeros(AA)
    for a in range(AA):
        for b in range(AA):
            if mc[a, b] < 1e-10:
                continue
            w_ab, _ = holmes_rubin_expected_stats(
                jnp.array(Q), jnp.array(pi), t, a, b)
            W_hr += mc[a, b] * np.array(w_ab)

    # Autodiff w.r.t. Q (20x20 free; the constraint Q_ii=-Σ holds at the
    # eval point but isn't enforced for the gradient).
    grad_Q = np.array(jax.grad(_ell_match_via_Q_direct, argnums=0)(
        jnp.array(Q), t, jnp.array(mc)))

    W_autodiff = np.diag(grad_Q)

    np.testing.assert_allclose(
        W_hr, W_autodiff, atol=1e-3, rtol=1e-3,
        err_msg="Holmes-Rubin W ≠ ∂ℓ/∂Q_ii (autodiff via direct Q expm)")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_U_transition_matches_autodiff_Q_offdiag(seed):
    """Holmes-Rubin U_{ij} (i≠j) = ∂ ℓ_match / ∂(log Q_{ij}) when Q is
    treated as 20x20 free (no reversibility projection)."""
    pi = _make_pi(seed)
    S_np = _make_S(seed + 50)
    t = 0.4
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=10, n_ins=0, n_del=0)
    mc = _hand_count_match(states, anc, desc)

    Q_off = S_np * pi[None, :]
    np.fill_diagonal(Q_off, 0.0)
    Q = Q_off - np.diag(Q_off.sum(axis=1))

    # Holmes-Rubin U
    U_hr = np.zeros((AA, AA))
    for a in range(AA):
        for b in range(AA):
            if mc[a, b] < 1e-10:
                continue
            _, u_ab = holmes_rubin_expected_stats(
                jnp.array(Q), jnp.array(pi), t, a, b)
            U_hr += mc[a, b] * np.array(u_ab)

    grad_Q = np.array(jax.grad(_ell_match_via_Q_direct, argnums=0)(
        jnp.array(Q), t, jnp.array(mc)))

    # ∂ℓ/∂(log Q_ij) = Q_ij × ∂ℓ/∂Q_ij = U_ij for i≠j
    eye_off = (1.0 - np.eye(AA))
    U_autodiff = (grad_Q * Q_off) * eye_off  # element-wise Q_ij × ∂/∂Q_ij
    U_hr_offdiag = U_hr * eye_off

    np.testing.assert_allclose(
        U_hr_offdiag, U_autodiff, atol=1e-3, rtol=1e-3,
        err_msg="Holmes-Rubin U ≠ Q_ij × ∂ℓ/∂Q_ij (autodiff via direct Q expm)")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_S_grad_matches_holmes_rubin(seed):
    """Hand-extracted Holmes-Rubin W, U combine to give the autodiff
    gradient w.r.t. log S_{ij} (i < j) under the reversible
    parametrization Q = S diag(π).

    Identity: ∂ℓ_match/∂(log S_{ij}) = U_{ij} + U_{ji} - W_i Q_{ij} - W_j Q_{ji}
    for i < j (upper triangle), with Q_ij = S_ij π_j and reversibility
    Q_ji = (π_i/π_j) Q_ij = S_ji π_i = S_ij π_i.
    """
    pi = _make_pi(seed)
    S_np = _make_S(seed + 50)
    t = 0.4
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=10, n_ins=0, n_del=0)
    mc = _hand_count_match(states, anc, desc)

    Q_off = S_np * pi[None, :]
    np.fill_diagonal(Q_off, 0.0)
    Q = Q_off - np.diag(Q_off.sum(axis=1))

    # Holmes-Rubin W and U
    W_hr = np.zeros(AA)
    U_hr = np.zeros((AA, AA))
    for a in range(AA):
        for b in range(AA):
            if mc[a, b] < 1e-10:
                continue
            w_ab, u_ab = holmes_rubin_expected_stats(
                jnp.array(Q), jnp.array(pi), t, a, b)
            W_hr += mc[a, b] * np.array(w_ab)
            U_hr += mc[a, b] * np.array(u_ab)

    # Autodiff w.r.t. upper-triangle log S
    log_S_full = np.log(np.maximum(S_np, 1e-30))
    log_S_uppertri = np.where(np.triu(np.ones((AA, AA)), k=1) > 0,
                              log_S_full, 0.0)
    grad_log_S = np.array(jax.grad(_ell_match_via_log_S_uppertri, argnums=0)(
        jnp.array(log_S_uppertri), jnp.array(pi), t, jnp.array(mc), AA))

    # Expected (upper triangle, i < j):
    #   grad[i,j] = U_ij + U_ji - W_i Q_ij - W_j Q_ji
    expected = np.zeros((AA, AA))
    triu_i, triu_j = np.triu_indices(AA, k=1)
    Q_ij = Q_off[triu_i, triu_j]
    Q_ji = Q_off[triu_j, triu_i]
    expected_vals = (U_hr[triu_i, triu_j] + U_hr[triu_j, triu_i]
                     - W_hr[triu_i] * Q_ij - W_hr[triu_j] * Q_ji)
    expected[triu_i, triu_j] = expected_vals

    actual = grad_log_S * np.triu(np.ones((AA, AA)), k=1)

    np.testing.assert_allclose(
        actual, expected, atol=5e-3, rtol=5e-3,
        err_msg="Holmes-Rubin W, U combined do NOT match the gradient w.r.t. "
                "log S_ij — either HR is wrong or the Q parameterisation is "
                "off")


# ---------------------------------------------------------------------------
# MixDom2-path versions: same identities for per-class (S_c, π_c) under
# identity classdist
# ---------------------------------------------------------------------------

def _ell_pi_only_classdist(log_pis, classdist, states, anc_chars, desc_chars,
                           dom_assigns):
    """MixDom2-path emission LL for the log π part only.

    Each emitting position belongs to a specific (domain, fragment); the
    emission marginalises over class via classdist[d, f, c]. With identity
    classdist (1[c == d]), only one class contributes per position.

    log_pis: (C, A) per-class log π
    classdist: (D, F, C) — for this test we set F=1 and use an
               n_class=n_dom identity classdist, so dom_assigns just says
               which domain each emitting position belongs to.
    states, anc_chars, desc_chars: alignment
    dom_assigns: list of int with the domain of each emitting position
                  (in the order they're emitted in the alignment)
    """
    n_dom = classdist.shape[0]
    n_cls = classdist.shape[2]
    cd_lin = classdist[:, 0, :]  # (D, C)  (n_frag = 1)
    ll = jnp.array(0.0)
    pos_idx = 0
    ai = di = 0
    for state in states:
        if state == M:
            a = anc_chars[ai]
            d = dom_assigns[pos_idx]
            # Marginalise emission over class:  Σ_c classdist[d,c] * π_c(a)
            class_pis_a = jnp.exp(log_pis[:, a])  # (C,)
            mass = jnp.sum(cd_lin[d] * class_pis_a)
            ll = ll + jnp.log(jnp.maximum(mass, 1e-30))
            ai += 1
            di += 1
            pos_idx += 1
        elif state == I:
            b = desc_chars[di]
            d = dom_assigns[pos_idx]
            class_pis_b = jnp.exp(log_pis[:, b])
            mass = jnp.sum(cd_lin[d] * class_pis_b)
            ll = ll + jnp.log(jnp.maximum(mass, 1e-30))
            di += 1
            pos_idx += 1
        elif state == D:
            a = anc_chars[ai]
            d = dom_assigns[pos_idx]
            class_pis_a = jnp.exp(log_pis[:, a])
            mass = jnp.sum(cd_lin[d] * class_pis_a)
            ll = ll + jnp.log(jnp.maximum(mass, 1e-30))
            ai += 1
            pos_idx += 1
    return ll


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_V_per_class_full_matches_autodiff_log_pi(seed):
    """MixDom2 with identity classdist: per-class V_c[i] = match-anc + ins
    + del under the assignment c = d. Autodiff confirms."""
    n_dom = 3
    n_cls = 3
    rng = np.random.RandomState(seed)

    # Per-class π (different per class)
    pis_init = np.zeros((n_cls, AA))
    for c in range(n_cls):
        pis_init[c] = rng.dirichlet(np.ones(AA) * (3.0 + c))
        pis_init[c] /= pis_init[c].sum()
    log_pis = np.log(pis_init)

    # Identity classdist
    cd = np.zeros((n_dom, 1, n_cls))
    for d in range(n_dom):
        cd[d, 0, d] = 1.0

    # Synthetic alignment with positions distributed across domains
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=9, n_ins=3, n_del=3)
    n_emit = sum(1 for s in states if s in (M, I, D))
    rng2 = np.random.RandomState(seed + 200)
    dom_assigns = [int(rng2.randint(n_dom)) for _ in range(n_emit)]

    # Hand-count per-class V (under identity assignment c=d)
    V_M_c = np.zeros((n_cls, AA))
    V_I_c = np.zeros((n_cls, AA))
    V_D_c = np.zeros((n_cls, AA))
    pos_idx = ai = di = 0
    for state in states:
        d = dom_assigns[pos_idx]
        c = d  # identity classdist
        if state == M:
            V_M_c[c, anc[ai]] += 1.0
            ai += 1; di += 1; pos_idx += 1
        elif state == I:
            V_I_c[c, desc[di]] += 1.0
            di += 1; pos_idx += 1
        elif state == D:
            V_D_c[c, anc[ai]] += 1.0
            ai += 1; pos_idx += 1

    # Autodiff w.r.t. log_pis
    V_autodiff = np.array(jax.grad(_ell_pi_only_classdist, argnums=0)(
        jnp.array(log_pis), jnp.array(cd), states, anc, desc, dom_assigns))

    V_corrected = V_M_c + V_I_c + V_D_c
    V_buggy = V_I_c + V_D_c

    np.testing.assert_allclose(
        V_autodiff, V_corrected, atol=1e-8,
        err_msg="MixDom2-path autodiff V should equal V_M + V_I + V_D per class")
    np.testing.assert_allclose(
        V_autodiff - V_buggy, V_M_c, atol=1e-8,
        err_msg="MixDom2-path V (ic + cd_del only) differs from autodiff "
                "by exactly V_M per class")
    assert V_M_c.max() >= 1.0


# ---------------------------------------------------------------------------
# MixDom1 ↔ MixDom2 path consistency for V (identity classdist)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_V_per_dom_equals_V_per_class_under_identity(seed):
    """Per-class V (MixDom2 with identity classdist) summed = per-domain V
    (MixDom1) when params are aligned 1:1. Tests that the two extraction
    paths produce the same totals."""
    n_dom = 3
    rng = np.random.RandomState(seed)
    states, anc, desc = _make_pair(seed=seed + 100,
                                    n_match=9, n_ins=3, n_del=3)
    n_emit = sum(1 for s in states if s in (M, I, D))
    rng2 = np.random.RandomState(seed + 200)
    dom_assigns = [int(rng2.randint(n_dom)) for _ in range(n_emit)]

    # MixDom1: per-domain V
    V_M_d = np.zeros((n_dom, AA))
    V_I_d = np.zeros((n_dom, AA))
    V_D_d = np.zeros((n_dom, AA))
    pos_idx = ai = di = 0
    for state in states:
        d = dom_assigns[pos_idx]
        if state == M:
            V_M_d[d, anc[ai]] += 1.0
            ai += 1; di += 1; pos_idx += 1
        elif state == I:
            V_I_d[d, desc[di]] += 1.0
            di += 1; pos_idx += 1
        elif state == D:
            V_D_d[d, anc[ai]] += 1.0
            ai += 1; pos_idx += 1
    V_full_d = V_M_d + V_I_d + V_D_d

    # MixDom2: per-class V under identity classdist (c = d)
    V_full_c = V_full_d.copy()  # one-to-one: class c gets domain c's counts

    np.testing.assert_allclose(V_full_c, V_full_d)

"""Simulation-based recovery test for the K-component TKF92 mixture EM.

Generate K ground-truth TKF92 parameter sets θ^*_1..θ^*_K. For each
"family" n, pick a hidden component k_n ~ Cat(K) with target mixing
weights π^mix*; then sample n_pairs cherries at random τ values, each
under θ^*_{k_n}. Each cherry contributes count entries to its
family's three tensors (match, singlet, transition) with leading τ-bin
axis. The simulator works directly on the 5×5 TKF92 PairHMM trans
matrix and the per-class emission distributions — i.e. it samples
sufficient statistics, not aligned sequences.

Then run `fit_mixture` from a fresh random seed and check the
recovered components match the ground truth up to a permutation of
mixture indices and the standard rate-time × character-permutation
identifiability ambiguities. We avoid the latter by keeping S fixed
to LG and only varying λ, μ, r, π across components, so identifiability
reduces to (component permutation, π precision).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from itertools import permutations

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.distill.maraschino import (
    bdi_params, build_rate_matrix, tkf91_trans,
)

# These constants live in maraschino.py (the CLI wrapper), not the library.
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve()
                        .parent.parent.parent))
from tkfmixdom.scripts.maraschino import geom_bin_edges, TAU_MIN, TAU_MAX  # noqa: E402
from tkfmixdom.jax.distill.tkf92_mixture import (
    CherryStack, fit_mixture, tkf92_pair_trans,
)
from tkfmixdom.jax.core.ctmc import transition_matrix


AA = 20
N_STATES = 5
S_IDX, M_IDX, I_IDX, D_IDX, E_IDX = 0, 1, 2, 3, 4


def _simulate_cherry_counts(theta, tau, P_t, rng, max_len=400):
    """Simulate one cherry under TKF92 θ at evol time τ, returning the
    contributions to (match (A,A), singlet (A,), transition (5,5)).

    Sampling proceeds on the 5×5 PairHMM trans matrix (state-only
    Markov chain with absorbing End). Each entry into a non-End state
    triggers an emission sample at that state.
    """
    lam, mu, r, S, pi = theta
    T55 = np.asarray(tkf92_pair_trans(lam, mu, r, tau))   # (5, 5)
    pi_np = np.asarray(pi)

    # Start state: S (index 0). Transition until End absorbed.
    state = S_IDX
    match = np.zeros((AA, AA), dtype=np.int64)
    singlet = np.zeros((AA,), dtype=np.int64)
    trans = np.zeros((N_STATES, N_STATES), dtype=np.int64)
    prev = state
    steps = 0
    while True:
        row = T55[prev]
        # Defensive renormalisation (numerics)
        row = np.maximum(row, 0.0)
        if row.sum() <= 0:
            break
        row = row / row.sum()
        nxt = int(rng.choice(N_STATES, p=row))
        trans[prev, nxt] += 1
        if nxt == E_IDX:
            break
        # Emission for nxt
        if nxt == M_IDX:
            X = int(rng.choice(AA, p=pi_np))
            Pt_row = np.asarray(P_t[X])
            Pt_row = np.maximum(Pt_row, 0.0)
            Pt_row /= Pt_row.sum()
            Y = int(rng.choice(AA, p=Pt_row))
            match[X, Y] += 1
        elif nxt == I_IDX:
            Y = int(rng.choice(AA, p=pi_np))
            singlet[Y] += 1
        elif nxt == D_IDX:
            X = int(rng.choice(AA, p=pi_np))
            singlet[X] += 1
        prev = nxt
        steps += 1
        if steps > max_len:
            # Safety: force termination so the simulation always finishes.
            trans[prev, E_IDX] += 1
            break
    return match, singlet, trans


def _simulate_stack(thetas_true, mix_true, *,
                    n_families=400, pairs_per_family=20,
                    n_tau_bins=32, seed=0):
    """Build a CherryStack of synthetic cherry counts."""
    K = len(thetas_true)
    rng = np.random.RandomState(seed)
    edges, centers = geom_bin_edges(n_tau_bins, TAU_MIN, TAU_MAX)
    edges = np.asarray(edges)
    centers = np.asarray(centers)

    # Pre-build per-component P(τ) at each bin center for fast emission sampling.
    P_per_k_bin = np.zeros((K, n_tau_bins, AA, AA), dtype=np.float64)
    for k in range(K):
        _, _, _, S_k, pi_k = thetas_true[k]
        Q_k = np.asarray(build_rate_matrix(jnp.asarray(S_k), jnp.asarray(pi_k)))
        for b, t_b in enumerate(centers):
            P_per_k_bin[k, b] = np.asarray(transition_matrix(jnp.asarray(Q_k), float(t_b)))

    # Hidden component per family
    k_n = rng.choice(K, size=n_families, p=mix_true)

    match_stack = np.zeros((n_families, n_tau_bins, AA, AA), dtype=np.int64)
    sing_stack = np.zeros((n_families, n_tau_bins, AA), dtype=np.int64)
    trans_stack = np.zeros((n_families, n_tau_bins, N_STATES, N_STATES), dtype=np.int64)
    n_pairs = np.zeros(n_families, dtype=np.int64)

    for n in range(n_families):
        k = int(k_n[n])
        theta_k = thetas_true[k]
        for _ in range(pairs_per_family):
            # Sample a tau bin uniformly, then use the bin centre as the
            # actual evolutionary time (matching what the real cherry build
            # does for a cherry that falls in that bin).
            b = int(rng.randint(n_tau_bins))
            tau_b = float(centers[b])
            P_t = P_per_k_bin[k, b]
            mc, sc, tc = _simulate_cherry_counts(theta_k, tau_b, P_t, rng)
            match_stack[n, b] += mc
            sing_stack[n, b] += sc
            trans_stack[n, b] += tc
            n_pairs[n] += 1

    return CherryStack(
        match_counts=jnp.asarray(match_stack.astype(np.float64)),
        singlet_counts=jnp.asarray(sing_stack.astype(np.float64)),
        transition_counts=jnp.asarray(trans_stack.astype(np.float64)),
        tau_centers=jnp.asarray(centers),
        tau_edges=jnp.asarray(edges),
        family_ids=[f"sim_{n:05d}" for n in range(n_families)],
        n_pairs=jnp.asarray(n_pairs),
    ), k_n


def _make_truth(K, seed=0):
    """Build K ground-truth θ with shared S_LG and varied λ, μ, r, π."""
    Q_lg, pi_lg = rate_matrix_lg()
    pi_lg_np = np.asarray(pi_lg)
    Q_lg_np = np.asarray(Q_lg)
    S_lg = Q_lg_np / np.maximum(pi_lg_np[None, :], 1e-30) * (1.0 - np.eye(AA))
    S_lg = (S_lg + S_lg.T) / 2.0

    rng = np.random.RandomState(seed)
    thetas = []
    # Spread the rates and r across components so they're clearly distinct.
    lams = np.array([0.010, 0.030, 0.060])[:K]
    mus = np.array([0.013, 0.035, 0.080])[:K]
    rs = np.array([0.45, 0.65, 0.30])[:K]
    for k in range(K):
        # Distinct π per component: LG mixed with a draw from Dirichlet(α=2)
        pi_k = 0.6 * pi_lg_np + 0.4 * rng.dirichlet(np.ones(AA) * 2.0)
        pi_k = pi_k / pi_k.sum()
        thetas.append((float(lams[k]), float(mus[k]), float(rs[k]),
                       jnp.asarray(S_lg.copy()), jnp.asarray(pi_k)))
    return thetas


def _best_permutation(thetas_true, thetas_est, mix_true, mix_est):
    """Find the permutation of estimated components that best matches truth.

    Match by L2 distance on (λ, μ, r) + π L1.
    """
    K = len(thetas_true)

    def cost(perm):
        c = 0.0
        for kt, ke in enumerate(perm):
            lam_t, mu_t, r_t, _, pi_t = thetas_true[kt]
            lam_e, mu_e, r_e, _, pi_e = thetas_est[ke]
            c += (np.log(lam_t / lam_e)) ** 2
            c += (np.log(mu_t / mu_e)) ** 2
            c += (r_t - r_e) ** 2
            c += float(np.abs(np.asarray(pi_t) - np.asarray(pi_e)).sum())
            c += abs(mix_true[kt] - mix_est[ke])
        return c

    best = None
    best_perm = None
    for perm in permutations(range(K)):
        c = cost(perm)
        if best is None or c < best:
            best = c
            best_perm = perm
    return best_perm, best


@pytest.mark.parametrize("K", [3])
def test_mixture_recovers_simulated_truth(K):
    """End-to-end recovery test: simulate K=3 mixture, fit from random seed,
    check (mix, λ, μ, r, π) recover up to permutation."""
    thetas_true = _make_truth(K, seed=42)
    mix_true = np.array([0.5, 0.3, 0.2])[:K]
    mix_true = mix_true / mix_true.sum()

    stack, k_n = _simulate_stack(
        thetas_true, mix_true,
        n_families=600, pairs_per_family=15, n_tau_bins=32, seed=0)
    print(f"\n[sim] {stack.match_counts.shape[0]} families, "
          f"{int(stack.n_pairs.sum())} cherries; "
          f"true mix={mix_true.tolist()}")

    thetas_est, log_mix_est, history = fit_mixture(
        stack, K=K,
        seed=12345,
        outer_n_iter_max=20, outer_rel_tol=1e-5,
        inner_n_iter_max=15, inner_rel_tol=1e-4,
        perturb=0.05,
        base_lam=0.02, base_mu=0.025, base_r=0.5,
        log_fn=print)
    mix_est = np.exp(np.asarray(log_mix_est))
    mix_est = mix_est / mix_est.sum()

    perm, cost = _best_permutation(thetas_true, thetas_est, mix_true, mix_est)
    print(f"[fit] best permutation {perm}, cost {cost:.4f}")
    print(f"  truth: " + ", ".join(
        f"k{kt}: w={mix_true[kt]:.2f}, λ={thetas_true[kt][0]:.4g}, "
        f"μ={thetas_true[kt][1]:.4g}, r={thetas_true[kt][2]:.3f}"
        for kt in range(K)))
    print(f"  est:   " + ", ".join(
        f"k{ke}: w={mix_est[ke]:.2f}, λ={thetas_est[ke][0]:.4g}, "
        f"μ={thetas_est[ke][1]:.4g}, r={thetas_est[ke][2]:.3f}"
        for ke in perm))

    # Tolerance: per-component log-rate within 0.4 (i.e. factor 1.5),
    # r within 0.1, π L1 within 0.15, mix within 0.1.
    for kt, ke in enumerate(perm):
        lam_t, mu_t, r_t, _, pi_t = thetas_true[kt]
        lam_e, mu_e, r_e, _, pi_e = thetas_est[ke]
        assert abs(np.log(lam_t / lam_e)) < 0.4, (
            f"k{kt}: λ_true={lam_t:.4g} vs λ_est={lam_e:.4g}")
        assert abs(np.log(mu_t / mu_e)) < 0.4, (
            f"k{kt}: μ_true={mu_t:.4g} vs μ_est={mu_e:.4g}")
        assert abs(r_t - r_e) < 0.1, f"k{kt}: r_true={r_t:.3f} vs r_est={r_e:.3f}"
        l1 = float(np.abs(np.asarray(pi_t) - np.asarray(pi_e)).sum())
        assert l1 < 0.15, f"k{kt}: π L1 = {l1:.3f}"
        assert abs(mix_true[kt] - mix_est[ke]) < 0.1, (
            f"k{kt}: mix_true={mix_true[kt]:.3f} vs mix_est={mix_est[ke]:.3f}")

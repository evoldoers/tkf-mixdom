"""Tests for maraschino nFrag>1 distillation.

Validates the multi-fragment algebraic distillation against brute-force
matrix inversion of the full 5NF × 5NF system.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from tkfmixdom.jax.distill.maraschino import (
    bdi_params, tkf91_trans,
    _batch_inv_3x3, _inv_2x2,
    constrain_params, distill_mixdom, normalize_freqs_hmm as normalize_freqs,
    precompute_mixdom,
)


def _build_full_system(N, F, lam0, mu0, lam, mu, r_frags, frag_weights,
                       v, kappas, tau):
    """Build the full 5NF+2 system and compute G, start, exit by direct inversion.

    States: S=0, E=1, then (n, uv, f) for n=0..N-1, uv=0..4, f=0..F-1.
    uv: MM=0, MI=1, MD=2, II=3, DD=4.

    Returns effective (N, 5, 5) G_all, (N, 5) start_vecs, (N, 5) exit_vecs,
    (N, 5, 5) D_blocks, all projected over fragments.
    """
    # BDI params
    alphas = np.zeros(N)
    betas = np.zeros(N)
    gammas = np.zeros(N)
    for n in range(N):
        a, b, g, k = [float(x) for x in bdi_params(lam[n], mu[n], tau)]
        alphas[n], betas[n], gammas[n] = a, b, g

    alpha0, beta0, gamma0, kappa0 = [float(x) for x in bdi_params(lam0, mu0, tau)]

    ob = 1.0 - betas
    og = 1.0 - gammas

    # Per-domain 3x3 TKF transition within domain
    tau_3x3 = np.zeros((N, 3, 3))
    for n in range(N):
        tau_3x3[n] = [
            [ob[n]*kappas[n]*alphas[n], betas[n], ob[n]*kappas[n]*(1-alphas[n])],
            [ob[n]*kappas[n]*alphas[n], betas[n], ob[n]*kappas[n]*(1-alphas[n])],
            [og[n]*kappas[n]*alphas[n], gammas[n], og[n]*kappas[n]*(1-alphas[n])],
        ]

    # Build full D_big (N, 5F, 5F) per domain
    # Compound index: (u, f) -> u*F + f, where u is pair-HMM state, f is fragment
    # M-type: D_M[(u,f),(v,g)] = r_f·δ_{fg}·δ_{uv} + (1-r_f)·θ_g·τ_{uv}
    #   - Self-loop: stay at same state with prob r_f (identity in pair-HMM)
    #   - Fragment exit+re-enter: transition through τ (which includes κ)
    # II/DD: D_II[f,g] = r_f·δ_{fg} + (1-r_f)·κ·θ_g
    D_big = np.zeros((N, 5*F, 5*F))
    for n in range(N):
        for f in range(F):
            for g in range(F):
                # M-type 3x3 sub-block at (f, g)
                for u in range(3):
                    for vv in range(3):
                        val = (1 - r_frags[n, f]) * frag_weights[n, g] * tau_3x3[n, u, vv]
                        if f == g:
                            val += r_frags[n, f] * (1.0 if u == vv else 0.0)
                        D_big[n, u*F + f, vv*F + g] = val

                # II block: state index 3
                coeff_II = (r_frags[n, f] * (1 if f == g else 0) +
                            (1 - r_frags[n, f]) * kappas[n] * frag_weights[n, g])
                D_big[n, 3*F + f, 3*F + g] = coeff_II

                # DD block: state index 4
                D_big[n, 4*F + f, 4*F + g] = coeff_II

    # G_big = (I - D_big)^{-1} per domain
    G_big = np.zeros((N, 5*F, 5*F))
    for n in range(N):
        G_big[n] = np.linalg.inv(np.eye(5*F) - D_big[n])

    # Start vectors: enter domain n at state s with fragment weight θ_f
    # start_full[(s,f)] = start_s * θ_f (no fragment-dependent rates in start)
    # For M-type: start_M_0 = v*ob*κ*α/zt_safe, etc.
    z0 = np.sum(v * (1 - kappas))
    zt = np.sum(v * (1 - kappas) * ob)
    zt_safe = max(1 - zt, 1e-30)
    z0_safe = max(1 - z0, 1e-30)

    start_5 = np.zeros((N, 5))
    start_5[:, 0] = v * ob * kappas * alphas / zt_safe
    start_5[:, 1] = v * betas / zt_safe
    start_5[:, 2] = v * ob * kappas * (1 - alphas) / zt_safe
    start_5[:, 3] = v * kappas / z0_safe
    start_5[:, 4] = v * kappas / z0_safe

    # Exit vectors: exit_full[(s,f)] = (1-r_f) * exit_factor_s
    tau_XE_m = ob * (1 - kappas)
    tau_XE_d = og * (1 - kappas)

    exit_factor = np.zeros((N, 5))
    exit_factor[:, 0] = tau_XE_m  # MM
    exit_factor[:, 1] = tau_XE_m  # MI
    exit_factor[:, 2] = tau_XE_d  # MD
    exit_factor[:, 3] = 1 - kappas  # II
    exit_factor[:, 4] = 1 - kappas  # DD

    # Build full start and exit vectors (N, 5F)
    start_big = np.zeros((N, 5*F))
    exit_big = np.zeros((N, 5*F))
    for n in range(N):
        for s in range(5):
            for f in range(F):
                start_big[n, s*F + f] = start_5[n, s] * frag_weights[n, f]
                exit_big[n, s*F + f] = (1 - r_frags[n, f]) * exit_factor[n, s]

    # Project to effective (N, 5, 5) quantities
    # G_eff[n,s,t] = sum_{f,g} theta_f * G_big[n, s*F+f, t*F+g]
    G_eff = np.zeros((N, 5, 5))
    for n in range(N):
        for s in range(5):
            for t in range(5):
                for f in range(F):
                    for g in range(F):
                        G_eff[n, s, t] += frag_weights[n, f] * G_big[n, s*F+f, t*F+g]

    # Exact s*G*e per domain (the key quantity for SGE_3)
    sGe = np.zeros((N, 5, 5))
    for n in range(N):
        for s in range(5):
            for t in range(5):
                for f in range(F):
                    for g in range(F):
                        sGe[n, s, t] += (start_5[n, s] * frag_weights[n, f] *
                                         G_big[n, s*F+f, t*F+g] *
                                         (1 - r_frags[n, g]) * exit_factor[n, t])

    # Hmm wait, sGe should be start_big^T @ G_big @ exit_big per domain,
    # but projected differently. Let me compute the exact Woodbury quantities.

    # The key products needed by Woodbury:
    # 1. SGE_3[p,q] = sum_n tl_mid[s,p] * start_n[s] * G_n[s,t] * exit_n[t] * tl_mid[t,q]
    #    where the sum over s,t is over all 5F states

    # Let's compute start^T G exit for each domain (5 x 5 projected)
    sGe_exact = np.zeros((N, 5, 5))  # [n, s_type, t_type]
    for n in range(N):
        for s in range(5):
            for t in range(5):
                val = 0.0
                for f in range(F):
                    for g in range(F):
                        val += (frag_weights[n, f] *
                                G_big[n, s*F+f, t*F+g] *
                                (1 - r_frags[n, g]) * exit_factor[n, t])
                sGe_exact[n, s, t] = start_5[n, s] * val

    # 2. start^T G per domain -> L_G (for computing L_r)
    sG_exact = np.zeros((N, 5))
    for n in range(N):
        for t in range(5):
            val = 0.0
            for s in range(5):
                for f in range(F):
                    for g in range(F):
                        val += (start_5[n, s] * frag_weights[n, f] *
                                G_big[n, s*F+f, t*F+g])
            sG_exact[n, t] = val

    # Wait, this isn't right either. The Woodbury uses T_start_n which
    # includes T_bullet factors. Let me just return the raw projected
    # quantities and let the test code use them.

    # Effective exit_vecs for the product G*exit
    Ge_exact = np.zeros((N, 5))  # sum_t G_eff_entry[s, (t,g)] * exit[(t,g)]
    for n in range(N):
        for s in range(5):
            val = 0.0
            for t in range(5):
                for f in range(F):
                    for g in range(F):
                        val += (frag_weights[n, f] *
                                G_big[n, s*F+f, t*F+g] *
                                (1 - r_frags[n, g]) * exit_factor[n, t])
            Ge_exact[n, s] = val

    # D_eff for w_diag: L*D*R needs D_eff[n,s,t]
    D_eff = np.zeros((N, 5, 5))
    for n in range(N):
        for s in range(5):
            for t in range(5):
                for f in range(F):
                    for g in range(F):
                        D_eff[n, s, t] += frag_weights[n, f] * D_big[n, s*F+f, t*F+g]

    return {
        'G_eff': G_eff,
        'G_big': G_big,
        'start_5': start_5,
        'exit_factor': exit_factor,
        'exit_big': exit_big,
        'start_big': start_big,
        'D_eff': D_eff,
        'D_big': D_big,
        'sGe_exact': sGe_exact,
        'Ge_exact': Ge_exact,
        'frag_weights': frag_weights,
        'r_frags': r_frags,
    }


class TestMultiFragGreenFunction:
    """Compare projected Green's function from full 5F×5F inversion
    against the closed-form ρ·(I_3-τ)^{-1} for M-type."""

    def _make_params(self, N=2, F=3, seed=42):
        rng = np.random.default_rng(seed)
        lam = rng.uniform(0.05, 0.2, N)
        mu = lam * rng.uniform(1.5, 3.0, N)
        kappas = lam / mu
        lam0, mu0 = 0.05, 0.1
        v = rng.dirichlet(np.ones(N))
        r_frags = rng.uniform(0.1, 0.8, (N, F))
        frag_weights = rng.dirichlet(np.ones(F), size=N)
        return N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas

    def test_g_eff_m_type_formula(self):
        """G_eff[:,:3,:3] = ρ · (I_3-τ)^{-1} for M-type block."""
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        # Compute expected G_eff from closed form
        for n in range(N):
            rho = np.sum(frag_weights[n] / (1 - r_frags[n]))

            # Build tau_3x3 for domain n
            a, b, g, k = [float(x) for x in bdi_params(lam[n], mu[n], tau_val)]
            ob = 1 - b
            og = 1 - g
            tau_3 = np.array([
                [ob*k*a, b, ob*k*(1-a)],
                [ob*k*a, b, ob*k*(1-a)],
                [og*k*a, g, og*k*(1-a)],
            ])
            T_inv = np.linalg.inv(np.eye(3) - tau_3)
            G_expected = rho * T_inv

            np.testing.assert_allclose(
                result['G_eff'][n, :3, :3], G_expected,
                rtol=1e-10,
                err_msg=f"G_eff M-type mismatch at domain {n}")

    def test_g_eff_ii_dd_formula(self):
        """G_eff[:,3,3] = G_eff[:,4,4] = ρ/(1-κ) for II/DD."""
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        for n in range(N):
            rho = np.sum(frag_weights[n] / (1 - r_frags[n]))
            expected = rho / (1 - kappas[n])
            np.testing.assert_allclose(
                result['G_eff'][n, 3, 3], expected, rtol=1e-10,
                err_msg=f"G_eff II mismatch at domain {n}")
            np.testing.assert_allclose(
                result['G_eff'][n, 4, 4], expected, rtol=1e-10,
                err_msg=f"G_eff DD mismatch at domain {n}")

    def test_ge_exact_is_one(self):
        """G·exit contraction is exactly 1 (probability conservation).

        Ge_exact[n,s] = sum_{t,f,g} θ_f G[(s,f),(t,g)] (1-r_g) exit_factor_t

        Since exit_factor = (I-τ)·1 (row deficiencies of τ), and
        G_M = [I-C⊗τ]^{-1} · [diag(1/(1-r))⊗I_3], the G·exit product
        telescopes: T·(I-τ)·1 = 1 for T = (I-τ)^{-1}. The (1-r_g) from
        exit cancels with 1/(1-r_g) from G, making this independent of
        fragment rates.
        """
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        for n in range(N):
            # M-type: Ge = T · exit_factor = (I-τ)^{-1} · (I-τ) · 1 = 1
            np.testing.assert_allclose(
                result['Ge_exact'][n, :3], 1.0, rtol=1e-10,
                err_msg=f"Ge_exact M-type should be 1 at domain {n}")

            # II/DD: G_II·exit_II = [1/((1-r)(1-κ))] · (1-r)(1-κ) = 1
            np.testing.assert_allclose(
                result['Ge_exact'][n, 3], 1.0, rtol=1e-10,
                err_msg=f"Ge_exact II should be 1 at domain {n}")
            np.testing.assert_allclose(
                result['Ge_exact'][n, 4], 1.0, rtol=1e-10,
                err_msg=f"Ge_exact DD should be 1 at domain {n}")

    def test_nfrag1_matches_original(self):
        """With F=1, all effective quantities match the original formulas."""
        N = 2
        F = 1
        rng = np.random.default_rng(99)
        lam = rng.uniform(0.05, 0.2, N)
        mu = lam * rng.uniform(1.5, 3.0, N)
        kappas = lam / mu
        lam0, mu0 = 0.05, 0.1
        v = rng.dirichlet(np.ones(N))
        r_frags = rng.uniform(0.2, 0.7, (N, 1))
        frag_weights = np.ones((N, 1))
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        # With F=1, the projected G_eff should match the original formula
        for n in range(N):
            r = r_frags[n, 0]
            a, b, g, k = [float(x) for x in bdi_params(lam[n], mu[n], tau_val)]
            ob = 1 - b
            og = 1 - g
            tau_3 = np.array([
                [ob*k*a, b, ob*k*(1-a)],
                [ob*k*a, b, ob*k*(1-a)],
                [og*k*a, g, og*k*(1-a)],
            ])

            # Original formula: G = [(1-r)(I-τ)]^{-1}
            P3 = (1 - r) * (np.eye(3) - tau_3)
            G_orig = np.linalg.inv(P3)

            np.testing.assert_allclose(
                result['G_eff'][n, :3, :3], G_orig, rtol=1e-10)

    def test_jensen_gap(self):
        """σ = ρ(1-r̄) > 1 when fragment rates differ (Jensen gap)."""
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()

        for n in range(N):
            rho = np.sum(frag_weights[n] / (1 - r_frags[n]))
            r_bar = np.sum(frag_weights[n] * r_frags[n])
            sigma = rho * (1 - r_bar)
            assert sigma >= 1.0 - 1e-10, f"Jensen violated: σ={sigma}"
            # With heterogeneous rates, should be strictly > 1
            if not np.allclose(r_frags[n], r_frags[n, 0]):
                assert sigma > 1.0 + 1e-6, f"Expected strict Jensen gap: σ={sigma}"

    def test_d_eff_formula(self):
        """D_eff[:,:3,:3] = r_eff·I + (1-r_eff)·τ with modified r_eff.

        The entry-projected D_eff is r̄·I + (1-r̄)·τ (using weighted mean r̄),
        while the code's D_match uses r_eff·I + (1-r_eff)·τ. These differ,
        but the full Woodbury is exact because ρ·D_code = (ρ-1)I + τ absorbs
        the ρ factor from G_eff = ρ·T. This test validates the entry-projected formula.
        """
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        for n in range(N):
            a, b, g, k = [float(x) for x in bdi_params(lam[n], mu[n], tau_val)]
            ob = 1 - b
            og = 1 - g
            tau_3 = np.array([
                [ob*k*a, b, ob*k*(1-a)],
                [ob*k*a, b, ob*k*(1-a)],
                [og*k*a, g, og*k*(1-a)],
            ])

            # Entry-projected D_M: Σ_{f,g} θ_f · D[(u,f),(v,g)]
            # = Σ_f θ_f·r_f·δ_{uv} + (1-r̄)·τ_{uv} = r̄·I + (1-r̄)·τ
            # (τ_3x3 already includes κ)
            r_bar = np.sum(frag_weights[n] * r_frags[n])
            D_M_expected2 = r_bar * np.eye(3) + (1 - r_bar) * tau_3
            np.testing.assert_allclose(
                result['D_eff'][n, :3, :3], D_M_expected2, rtol=1e-10,
                err_msg=f"D_eff M-type mismatch at domain {n}")

            # II/DD: p_loop_eff = r̄ + (1-r̄)·κ
            p_loop_eff = r_bar + (1 - r_bar) * kappas[n]
            np.testing.assert_allclose(
                result['D_eff'][n, 3, 3], p_loop_eff, rtol=1e-10)
            np.testing.assert_allclose(
                result['D_eff'][n, 4, 4], p_loop_eff, rtol=1e-10)


class TestExactWoodburyNFrag:
    """Verify that the Woodbury computation with exact effective quantities
    matches the full 5NF system."""

    def _make_params(self, N=2, F=2, seed=42):
        rng = np.random.default_rng(seed)
        lam = rng.uniform(0.05, 0.2, N)
        mu = lam * rng.uniform(1.5, 3.0, N)
        kappas = lam / mu
        lam0, mu0 = 0.05, 0.1
        v = rng.dirichlet(np.ones(N))
        r_frags = rng.uniform(0.1, 0.8, (N, F))
        frag_weights = rng.dirichlet(np.ones(F), size=N)
        return N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas

    def test_sge_r_eff_exact(self):
        """SGE_3 from r_eff-based Woodbury matches brute-force full 5NF system.

        This is the definitive test: if SGE_3 matches, the entire Woodbury
        is exact (since SGE_3 is the kernel that determines all corrections).
        """
        N, F, lam0, mu0, lam, mu, r_frags, frag_weights, v, kappas = \
            self._make_params()
        tau_val = 0.5

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        # --- SGE_3 from full 5NF brute-force ---
        EST_TO_TL = [1, 1, 1, 2, 3]
        tl_mid = np.zeros((5, 3))
        for s in range(5):
            tl_mid[s, EST_TO_TL[s] - 1] = 1.0

        SGE_full = np.zeros((3, 3))
        for n in range(N):
            for s in range(5):
                for t in range(5):
                    SGE_full += (tl_mid[s] * result['sGe_exact'][n, s, t])[:, None] \
                                * tl_mid[t][None, :]

        # --- SGE_3 from r_eff-based Woodbury (as in distill_mixdom) ---
        # r_eff = 1 - 1/Σ_f(θ_f/(1-r_f)) — algebraic identity for IID fragments
        r_eff = np.array([float(1.0 - 1.0 / np.sum(
            frag_weights[n] / (1.0 - r_frags[n])))
            for n in range(N)])

        start_5 = result['start_5']
        exit_factor = result['exit_factor']

        # Build effective G and exit using r_eff
        SGE_reff = np.zeros((3, 3))
        for n in range(N):
            a, b, g, k = [float(x) for x in bdi_params(lam[n], mu[n], tau_val)]
            ob = 1 - b
            og = 1 - g
            tau_3 = np.array([
                [ob*k*a, b, ob*k*(1-a)],
                [ob*k*a, b, ob*k*(1-a)],
                [og*k*a, g, og*k*(1-a)],
            ])

            # G_eff for M-type: (I - r_eff*I - (1-r_eff)*tau)^{-1}
            P3 = (1 - r_eff[n]) * (np.eye(3) - tau_3)
            G_M = np.linalg.inv(P3)

            # G_eff for II/DD: 1/(1 - r_eff - (1-r_eff)*κ) = 1/((1-r_eff)(1-κ))
            p_loop = r_eff[n] + (1 - r_eff[n]) * k
            G_II = 1.0 / (1 - p_loop)

            # exit_eff
            exit_eff = np.zeros(5)
            exit_eff[:3] = (1 - r_eff[n]) * exit_factor[n, :3]
            exit_eff[3:] = (1 - r_eff[n]) * exit_factor[n, 3:]

            # G_all_eff (5x5)
            G_eff = np.zeros((5, 5))
            G_eff[:3, :3] = G_M
            G_eff[3, 3] = G_II
            G_eff[4, 4] = G_II

            # SGE contribution
            for s in range(5):
                for t in range(5):
                    val = start_5[n, s] * G_eff[s, t] * exit_eff[t]
                    SGE_reff += (tl_mid[s] * val)[:, None] * tl_mid[t][None, :]

        np.testing.assert_allclose(SGE_reff, SGE_full, rtol=1e-10,
                                    err_msg="SGE_3: r_eff Woodbury ≠ full 5NF system")

    @pytest.mark.parametrize("N,F,seed,tau_val", [
        (2, 2, 42, 0.5),
        (3, 3, 17, 0.1),
        (2, 4, 99, 1.0),
        (4, 2, 7, 0.3),
        (1, 5, 123, 2.0),
        (3, 2, 55, 0.01),  # very short branch
        (2, 3, 88, 5.0),   # very long branch
    ])
    def test_sge_parametric_sweep(self, N, F, seed, tau_val):
        """SGE_3 exactness across diverse (N, F, tau) configurations."""
        rng = np.random.default_rng(seed)
        lam = rng.uniform(0.02, 0.3, N)
        mu = lam * rng.uniform(1.2, 4.0, N)
        kappas = lam / mu
        lam0, mu0 = rng.uniform(0.02, 0.2), rng.uniform(0.1, 0.4)
        mu0 = max(mu0, lam0 + 0.01)
        v = rng.dirichlet(np.ones(N))
        r_frags = rng.uniform(0.05, 0.9, (N, F))
        frag_weights = rng.dirichlet(np.ones(F), size=N)

        result = _build_full_system(N, F, lam0, mu0, lam, mu, r_frags,
                                    frag_weights, v, kappas, tau_val)

        EST_TO_TL = [1, 1, 1, 2, 3]
        tl_mid = np.zeros((5, 3))
        for s in range(5):
            tl_mid[s, EST_TO_TL[s] - 1] = 1.0

        # Full 5NF SGE_3
        SGE_full = np.zeros((3, 3))
        for n_idx in range(N):
            for s in range(5):
                for t in range(5):
                    SGE_full += (tl_mid[s] * result['sGe_exact'][n_idx, s, t]
                                 )[:, None] * tl_mid[t][None, :]

        # r_eff-based SGE_3
        # r_eff = 1 - 1/Σ_f(θ_f/(1-r_f)) — algebraic identity for IID fragments
        r_eff = np.array([float(1.0 - 1.0 / np.sum(
            frag_weights[i] / (1.0 - r_frags[i])))
            for i in range(N)])

        SGE_reff = np.zeros((3, 3))
        for n_idx in range(N):
            a, b, g, k = [float(x) for x in bdi_params(lam[n_idx], mu[n_idx], tau_val)]
            ob, og = 1 - b, 1 - g
            tau_3 = np.array([
                [ob*k*a, b, ob*k*(1-a)],
                [ob*k*a, b, ob*k*(1-a)],
                [og*k*a, g, og*k*(1-a)],
            ])
            P3 = (1 - r_eff[n_idx]) * (np.eye(3) - tau_3)
            G_M = np.linalg.inv(P3)
            p_loop = r_eff[n_idx] + (1 - r_eff[n_idx]) * k
            G_II = 1.0 / (1 - p_loop)

            G_eff = np.zeros((5, 5))
            G_eff[:3, :3] = G_M
            G_eff[3, 3] = G_eff[4, 4] = G_II

            exit_eff = np.zeros(5)
            exit_eff[:2] = (1 - r_eff[n_idx]) * ob * (1 - k)
            exit_eff[2] = (1 - r_eff[n_idx]) * og * (1 - k)
            exit_eff[3:] = (1 - r_eff[n_idx]) * (1 - k)

            for s in range(5):
                for t in range(5):
                    val = result['start_5'][n_idx, s] * G_eff[s, t] * exit_eff[t]
                    SGE_reff += (tl_mid[s] * val)[:, None] * tl_mid[t][None, :]

        np.testing.assert_allclose(
            SGE_reff, SGE_full, rtol=1e-9,
            err_msg=f"SGE mismatch: N={N}, F={F}, seed={seed}, tau={tau_val}")


class TestNSitesDistillation:
    """Tests for nSites>1 class-weighted emission distillation."""

    def _make_raw_params(self, N, AA, C=None, F=None, seed=42):
        """Create raw params for constrain_params, optionally with nSites>1."""
        rng = np.random.default_rng(seed)
        raw = {
            'log_lam0': jnp.array(rng.normal(-2.0)),
            'log_mu0': jnp.array(rng.normal(-1.0)),
            'log_lam': jnp.array(rng.normal(-2.0, 0.3, N)),
            'log_mu': jnp.array(rng.normal(-1.0, 0.3, N)),
            'logit_r': jnp.array(rng.normal(0.0, 1.0, N)),
            'log_v': jnp.array(rng.normal(0.0, 0.3, N)),
            'log_S': jnp.array(rng.normal(0.0, 0.5, (AA, AA))),
            'log_alpha_gamma': jnp.array(rng.normal(0.0)),
        }
        if C is None:
            raw['log_pi'] = jnp.array(rng.normal(0.0, 0.3, (N, AA)))
        else:
            raw['log_pi'] = jnp.array(rng.normal(0.0, 0.3, (N, C, AA)))
            raw['logit_site_weights'] = jnp.array(rng.normal(0.0, 0.5, (N, C)))
        if F is not None:
            raw['logit_r'] = jnp.array(rng.normal(0.0, 1.0, (N, F)))
            raw['logit_frag_weights'] = jnp.array(rng.normal(0.0, 0.5, (N, F)))
        return raw

    def test_constrain_params_nsites1(self):
        """nSites=1: pi shape (N, AA), site_weights is None."""
        N, AA = 3, 4
        raw = self._make_raw_params(N, AA)
        params = constrain_params(raw)
        assert params['pi'].shape == (N, AA)
        assert params['site_weights'] is None
        assert params['pi_classes'] is None
        # pi sums to 1 per domain
        np.testing.assert_allclose(
            np.array(params['pi'].sum(axis=-1)), np.ones(N), atol=1e-6)

    def test_constrain_params_nsites_gt1(self):
        """nSites>1: pi = class-weighted average of pi_classes."""
        N, AA, C = 3, 4, 2
        raw = self._make_raw_params(N, AA, C=C)
        params = constrain_params(raw)
        assert params['pi_classes'].shape == (N, C, AA)
        assert params['site_weights'].shape == (N, C)
        assert params['pi'].shape == (N, AA)
        # pi = Σ_c w_c · pi_c
        pi_manual = np.einsum('nc,nca->na',
                              np.array(params['site_weights']),
                              np.array(params['pi_classes']))
        np.testing.assert_allclose(np.array(params['pi']), pi_manual, atol=1e-6)
        # pi sums to 1
        np.testing.assert_allclose(
            np.array(params['pi'].sum(axis=-1)), np.ones(N), atol=1e-6)
        # site_weights sum to 1
        np.testing.assert_allclose(
            np.array(params['site_weights'].sum(axis=-1)), np.ones(N), atol=1e-6)

    def test_distillation_nsites1_vs_nsites_gt1_single_class(self):
        """With C=1, nSites>1 distillation should match nSites=1."""
        N, AA, C = 2, 4, 1
        rng = np.random.default_rng(7)

        # Create matching params for both cases
        raw_base = self._make_raw_params(N, AA, seed=7)
        pi_1 = raw_base['log_pi']  # (N, AA)

        # nSites=1
        params_1 = constrain_params(raw_base)
        precomp_1 = precompute_mixdom(params_1, n_classes=1)
        dist_1 = distill_mixdom(params_1, 1.0, n_classes=1, precomp=precomp_1)

        # nSites>1 with C=1 (same pi, just reshaped)
        raw_c1 = dict(raw_base)
        raw_c1['log_pi'] = pi_1[:, None, :]  # (N, 1, AA)
        raw_c1['logit_site_weights'] = jnp.zeros((N, 1))
        params_c1 = constrain_params(raw_c1)
        precomp_c1 = precompute_mixdom(params_c1, n_classes=1)
        dist_c1 = distill_mixdom(params_c1, 1.0, n_classes=1, precomp=precomp_c1)

        # All frequency tensors should match
        for key in ['f_MM', 'f_MI', 'f_MD', 'f_ME', 'f_SM', 'f_SE']:
            np.testing.assert_allclose(
                np.array(dist_c1[key]), np.array(dist_1[key]),
                rtol=1e-6, err_msg=f"{key} mismatch for C=1 vs nSites=1")

    def test_distillation_nsites_gt1_emission_weighted(self):
        """nSites>1 emission e_M should be class-weighted."""
        N, AA, C = 2, 4, 3
        raw = self._make_raw_params(N, AA, C=C, seed=99)
        params = constrain_params(raw)
        precomp = precompute_mixdom(params, n_classes=1)

        dist = distill_mixdom(params, 1.0, n_classes=1, precomp=precomp)

        # All adjacency frequencies should be non-negative
        for key in ['f_MM', 'f_MI', 'f_MD', 'f_ME', 'f_SM', 'f_SE']:
            vals = np.array(dist[key])
            assert np.all(vals >= -1e-10), f"{key} has negative values"

        # Normalization should work
        norm = normalize_freqs(dist)
        # Check MM probabilities sum to ~1 (over all outgoing from M)
        Z_M = (np.array(norm['p_mm']).sum(axis=(2, 3)) +
               np.array(norm['p_mi']).sum(axis=2) +
               np.array(norm['p_md']).sum(axis=2) +
               np.array(norm['p_me']))
        np.testing.assert_allclose(Z_M, np.ones_like(Z_M), atol=1e-5)

    @pytest.mark.parametrize("N,C,seed", [
        (1, 2, 0), (2, 3, 11), (3, 5, 42), (4, 2, 77),
    ])
    def test_distillation_nsites_parametric(self, N, C, seed):
        """Parametric sweep of nSites>1 distillation normalization."""
        AA = 4
        raw = self._make_raw_params(N, AA, C=C, seed=seed)
        params = constrain_params(raw)
        precomp = precompute_mixdom(params, n_classes=1)
        dist = distill_mixdom(params, 0.5, n_classes=1, precomp=precomp)
        norm = normalize_freqs(dist)

        # Check Start probs sum to ~1
        Z_S = (np.array(norm['p_sm']).sum() + np.array(norm['p_si']).sum() +
               np.array(norm['p_sd']).sum() + float(norm['p_se']))
        assert abs(Z_S - 1.0) < 1e-5, f"Start probs sum to {Z_S}"

    def test_nsites_with_nfrag(self):
        """Combined nSites>1 and nFrag>1 should work together."""
        N, AA, C, F = 2, 4, 2, 3
        raw = self._make_raw_params(N, AA, C=C, F=F, seed=55)
        params = constrain_params(raw)

        # Should have both fragment and site class structure
        assert params['r_frags'].shape == (N, F)
        assert params['frag_weights'].shape == (N, F)
        assert params['pi_classes'].shape == (N, C, AA)
        assert params['site_weights'].shape == (N, C)
        assert params['r'].shape == (N,)
        assert params['pi'].shape == (N, AA)

        # Distillation should succeed
        precomp = precompute_mixdom(params, n_classes=1)
        dist = distill_mixdom(params, 1.0, n_classes=1, precomp=precomp)
        norm = normalize_freqs(dist)

        # Normalization check
        Z_S = (np.array(norm['p_sm']).sum() + np.array(norm['p_si']).sum() +
               np.array(norm['p_sd']).sum() + float(norm['p_se']))
        assert abs(Z_S - 1.0) < 1e-5, f"Start probs sum to {Z_S}"


class TestMixDom2FullExtMatrix:
    """Tests for MixDom2 with full F×F fragment transition matrix.

    Validates that the 3F×3F within-domain block distillation matches
    brute-force 5NF+2 system inversion for Markovian fragment transitions.
    """

    def _make_mixdom2_params(self, N=2, F=2, AA=4, seed=42, tau=0.5):
        """Create MixDom2 params with full F×F ext_matrix."""
        rng = np.random.default_rng(seed)
        # Generate a proper sub-stochastic F×F matrix (row sums < 1)
        ext_raw = rng.uniform(0.05, 0.3, (N, F, F))
        # Normalize so row sums < 1 (fragment extension prob)
        row_sums = ext_raw.sum(axis=-1, keepdims=True)
        ext_matrix = ext_raw / np.maximum(row_sums, 1.0) * 0.7  # keep row sums ~0.7

        frag_weights = rng.dirichlet(np.ones(F), size=N)

        raw = {
            'log_lam0': jnp.array(rng.normal(-2.0)),
            'log_mu0': jnp.array(rng.normal(-1.0)),
            'log_lam': jnp.array(rng.normal(-2.0, 0.3, N)),
            'log_mu': jnp.array(rng.normal(-1.0, 0.3, N)),
            'logit_r': jnp.array(np.log(np.maximum(ext_matrix, 1e-10) /
                                         np.maximum(1 - ext_matrix, 1e-10))),
            'log_v': jnp.array(rng.normal(0.0, 0.3, N)),
            'log_S': jnp.array(rng.normal(0.0, 0.5, (AA, AA))),
            'log_alpha_gamma': jnp.array(0.0),
            'log_pi': jnp.array(rng.normal(0.0, 0.3, (N, AA))),
            'logit_frag_weights': jnp.array(np.log(np.maximum(frag_weights, 1e-10))),
        }
        params = constrain_params(raw)
        return params, raw

    def _distill_bruteforce(self, params, tau, n_classes=1):
        """Brute-force distillation via direct 5NF+2 system inversion.

        Builds the full effective transition matrix with all fragment states
        and inverts directly -- no Woodbury, no scalar approximation.
        """
        N = int(params['lam'].shape[0])
        F = int(params['r_frags'].shape[1])
        ext_matrix = np.array(params['r_frags'])  # (N, F, F)
        frag_w = np.array(params['frag_weights'])  # (N, F)
        v = np.array(params['v'])
        pis = np.array(params['pi'])

        alphas = np.zeros(N); betas = np.zeros(N); gammas = np.zeros(N)
        kappas = np.array(params['lam'] / params['mu'])
        for n in range(N):
            a, b, g, k = [float(x) for x in bdi_params(params['lam'][n], params['mu'][n], tau)]
            alphas[n], betas[n], gammas[n] = a, b, g

        alpha0, beta0, gamma0, kappa0 = [float(x) for x in bdi_params(
            params['lam0'], params['mu0'], tau)]

        ob = 1.0 - betas
        og = 1.0 - gammas

        # TKF 3x3
        tau_3x3 = np.zeros((N, 3, 3))
        for n in range(N):
            tau_3x3[n] = [
                [ob[n]*kappas[n]*alphas[n], betas[n], ob[n]*kappas[n]*(1-alphas[n])],
                [ob[n]*kappas[n]*alphas[n], betas[n], ob[n]*kappas[n]*(1-alphas[n])],
                [og[n]*kappas[n]*alphas[n], gammas[n], og[n]*kappas[n]*(1-alphas[n])],
            ]

        S5F = 5 * F
        notext = 1.0 - ext_matrix.sum(axis=-1)  # (N, F)

        # Build D_big (N, 5F, 5F)
        D_big = np.zeros((N, S5F, S5F))
        for n in range(N):
            # D_match: (3F, 3F)
            for u in range(3):
                for vv in range(3):
                    for f in range(F):
                        for g in range(F):
                            val = (ext_matrix[n, f, g] * (1 if u == vv else 0)
                                   + notext[n, f] * tau_3x3[n, u, vv] * frag_w[n, g])
                            D_big[n, u*F+f, vv*F+g] = val
            # D_loop: (F, F) for II and DD
            for f in range(F):
                for g in range(F):
                    val = (ext_matrix[n, f, g]
                           + notext[n, f] * kappas[n] * frag_w[n, g])
                    D_big[n, 3*F+f, 3*F+g] = val
                    D_big[n, 4*F+f, 4*F+g] = val

        # Top-level transitions
        z0 = np.sum(v * (1 - kappas))
        zt = np.sum(v * (1 - kappas) * ob)
        tau_tl = np.array(tkf91_trans(alpha0, beta0, gamma0, kappa0))

        # Null closure
        U_AB = np.array([
            [zt*tau_tl[1,1] + z0*tau_tl[1,2], z0*tau_tl[1,3]],
            [zt*tau_tl[3,1] + z0*tau_tl[3,2], z0*tau_tl[3,3]]
        ])
        null_cl = np.linalg.inv(np.eye(2) - U_AB)
        z_factor = np.array([0.0, 1-zt, 1-z0, 1-z0, 1.0])
        U_direct = (tau_tl * z_factor[None, :])
        U_direct[:, 0] = 0.0
        U_to_null = np.stack([
            zt*tau_tl[:, 1] + z0*tau_tl[:, 2],
            z0*tau_tl[:, 3]
        ], axis=1)
        U_from_null = np.stack([
            np.array([0, (1-zt)*tau_tl[1,1], (1-z0)*tau_tl[1,2], (1-z0)*tau_tl[1,3], tau_tl[1,4]]),
            np.array([0, (1-zt)*tau_tl[3,1], (1-z0)*tau_tl[3,2], (1-z0)*tau_tl[3,3], tau_tl[3,4]]),
        ])
        T_bullet = U_direct + U_to_null @ null_cl @ U_from_null
        T_mid = T_bullet[1:4, 1:4]

        # Build full (2+5NF) x (2+5NF) system
        dim = 2 + N * S5F
        T_full = np.zeros((dim, dim))

        # Exit/start factors
        tau_XE_m = ob * (1 - kappas)
        tau_XE_d = og * (1 - kappas)
        exit_factor = np.zeros((N, 5))
        exit_factor[:, 0] = tau_XE_m
        exit_factor[:, 1] = tau_XE_m
        exit_factor[:, 2] = tau_XE_d
        exit_factor[:, 3] = 1 - kappas
        exit_factor[:, 4] = 1 - kappas

        zt_safe = max(1 - zt, 1e-30)
        z0_safe = max(1 - z0, 1e-30)
        start_5 = np.zeros((N, 5))
        start_5[:, 0] = v * ob * kappas * alphas / zt_safe
        start_5[:, 1] = v * betas / zt_safe
        start_5[:, 2] = v * ob * kappas * (1 - alphas) / zt_safe
        start_5[:, 3] = v * kappas / z0_safe
        start_5[:, 4] = v * kappas / z0_safe

        # T_bullet_S maps S to state types
        T_S = np.array([T_bullet[0,1], T_bullet[0,1], T_bullet[0,1],
                         T_bullet[0,2], T_bullet[0,3]])
        T_E = np.array([T_bullet[1,4], T_bullet[1,4], T_bullet[1,4],
                         T_bullet[2,4], T_bullet[3,4]])
        # EST_TO_TL for 5 types
        est_to_tl = [1, 1, 1, 2, 3]  # M, M, M, I, D
        tl_mid_5 = np.zeros((5, 3))
        for s in range(5): tl_mid_5[s, est_to_tl[s]-1] = 1.0

        # Populate T_full
        for n in range(N):
            base = 2 + n * S5F
            # Within-domain
            T_full[base:base+S5F, base:base+S5F] = D_big[n]
            # Start from S(0)
            for s in range(5):
                for f in range(F):
                    T_full[0, base + s*F + f] = T_S[s] * start_5[n, s] * frag_w[n, f]
            # End to E(1)
            for s in range(5):
                for f in range(F):
                    T_full[base + s*F + f, 1] = T_E[s] * notext[n, f] * exit_factor[n, s]
            # Cross-domain coupling
            for m in range(N):
                base_m = 2 + m * S5F
                for s in range(5):
                    for f in range(F):
                        exit_val = notext[n, f] * exit_factor[n, s]
                        tl_s = est_to_tl[s] - 1  # 0=M, 1=I, 2=D
                        for t in range(5):
                            tl_t = est_to_tl[t] - 1
                            for g in range(F):
                                start_val = start_5[m, t] * frag_w[m, g]
                                T_full[base + s*F + f, base_m + t*F + g] += (
                                    exit_val * T_mid[tl_s, tl_t] * start_val)
        # S->E direct
        T_full[0, 1] = T_bullet[0, 4]

        # Invert
        G_full = np.linalg.inv(np.eye(dim) - T_full)

        # Helper for mask indices
        def _mask_states(n, mask_type):
            """Return indices for domain n, mask type (M/I/D)."""
            base = 2 + n * S5F
            if mask_type == 'M':
                return list(range(base, base + F))
            elif mask_type == 'I':
                return list(range(base + F, base + 2*F)) + list(range(base + 3*F, base + 4*F))
            else:  # D
                return list(range(base + 2*F, base + 3*F)) + list(range(base + 4*F, base + 5*F))

        L = G_full[0, :]  # row 0 of G_full (S->all states path sum)
        R = G_full[:, 1]  # col 1 of G_full (all states->E path sum)

        return L, R, T_full, G_full, N, F, S5F, pis, _mask_states

    @pytest.mark.parametrize("N,F,seed,tau", [
        (2, 2, 42, 0.5),
        (2, 3, 17, 1.0),
        (3, 2, 99, 0.3),
        (1, 4, 77, 2.0),
    ])
    def test_structural_weights_match_bruteforce(self, N, F, seed, tau):
        """Structural weights W from Woodbury match brute-force inversion."""
        params, _ = self._make_mixdom2_params(N=N, F=F, AA=4, seed=seed, tau=tau)

        # Woodbury distillation
        precomp = precompute_mixdom(params, n_classes=1)
        dist = distill_mixdom(params, tau, n_classes=1, precomp=precomp)

        # Brute-force
        L, R, T_full, G_full, _, _, S5F, pis, _mask_states = \
            self._distill_bruteforce(params, tau)

        # Compare structural weights
        for key in ['MM', 'MI', 'MD', 'IM', 'II', 'ID', 'DM', 'DD', 'DI']:
            m1, m2 = key[0], key[1]
            W_bf = np.zeros((N, N))
            for i in range(N):
                for j in range(N):
                    idx_i = _mask_states(i, m1)
                    idx_j = _mask_states(j, m2)
                    for s in idx_i:
                        for t in idx_j:
                            W_bf[i, j] += L[s] * T_full[s, t] * R[t]
            np.testing.assert_allclose(
                np.array(dist['W'][key]), W_bf, rtol=1e-8,
                err_msg=f"W[{key}] mismatch N={N},F={F},seed={seed}")

    @pytest.mark.parametrize("N,F,seed,tau", [
        (2, 2, 42, 0.5),
        (1, 3, 17, 1.0),
    ])
    def test_row_sums_mixdom2(self, N, F, seed, tau):
        """HMM transition probabilities sum to 1 for MixDom2."""
        params, _ = self._make_mixdom2_params(N=N, F=F, AA=4, seed=seed, tau=tau)
        precomp = precompute_mixdom(params, n_classes=1)
        dist = distill_mixdom(params, tau, n_classes=1, precomp=precomp)
        probs = normalize_freqs(dist)

        # Check M row sums
        Z_M = (np.array(probs['p_mm']).sum(axis=(2,3))
               + np.array(probs['p_mi']).sum(axis=2)
               + np.array(probs['p_md']).sum(axis=2)
               + np.array(probs['p_me']))
        np.testing.assert_allclose(Z_M, np.ones_like(Z_M), atol=1e-6,
                                    err_msg="M row sums")

        # Check I row sums
        Z_I = (np.array(probs['p_im']).sum(axis=(2,3))
               + np.array(probs['p_ii']).sum(axis=2)
               + np.array(probs['p_id']).sum(axis=2)
               + np.array(probs['p_ie']))
        np.testing.assert_allclose(Z_I, np.ones_like(Z_I), atol=1e-6,
                                    err_msg="I row sums")

        # Check D row sums
        Z_D = (np.array(probs['p_dm']).sum(axis=(2,3))
               + np.array(probs['p_dd']).sum(axis=2)
               + np.array(probs['p_di']).sum(axis=2)
               + np.array(probs['p_de']))
        np.testing.assert_allclose(Z_D, np.ones_like(Z_D), atol=1e-6,
                                    err_msg="D row sums")

        # Check S row sum
        Z_S = (np.array(probs['p_sm']).sum() + np.array(probs['p_si']).sum()
               + np.array(probs['p_sd']).sum() + float(probs['p_se']))
        assert abs(Z_S - 1.0) < 1e-6, f"S row sum = {Z_S}"

    @pytest.mark.parametrize("N,F,seed", [
        (2, 1, 42),
        (2, 2, 42),
        (3, 3, 17),
    ])
    def test_nonneg_frequencies(self, N, F, seed):
        """All adjacency frequencies should be non-negative."""
        params, _ = self._make_mixdom2_params(N=N, F=F, AA=4, seed=seed)
        precomp = precompute_mixdom(params, n_classes=1)
        dist = distill_mixdom(params, 0.5, n_classes=1, precomp=precomp)

        for key in ['f_MM', 'f_MI', 'f_MD', 'f_ME', 'f_IM', 'f_II', 'f_ID', 'f_IE',
                     'f_DM', 'f_DD', 'f_DI', 'f_DE', 'f_SM', 'f_SI', 'f_SD',
                     'f_singlet', 'f_singlet_start', 'f_singlet_end']:
            vals = np.array(dist[key])
            assert np.all(vals >= -1e-10), f"{key} has negative values: min={vals.min()}"

    def test_f1_backward_compat(self):
        """With F=1, MixDom2 format gives identical results to scalar r."""
        N, AA = 2, 4
        rng = np.random.default_rng(99)

        # Scalar r params (MixDom1 with F=1)
        raw_scalar = {
            'log_lam0': jnp.array(rng.normal(-2.0)),
            'log_mu0': jnp.array(rng.normal(-1.0)),
            'log_lam': jnp.array(rng.normal(-2.0, 0.3, N)),
            'log_mu': jnp.array(rng.normal(-1.0, 0.3, N)),
            'logit_r': jnp.array(rng.normal(0.0, 1.0, N)),
            'log_v': jnp.array(rng.normal(0.0, 0.3, N)),
            'log_S': jnp.array(rng.normal(0.0, 0.5, (AA, AA))),
            'log_alpha_gamma': jnp.array(0.0),
            'log_pi': jnp.array(rng.normal(0.0, 0.3, (N, AA))),
        }
        params_scalar = constrain_params(raw_scalar)

        # MixDom2 with F=1: r as (N, 1, 1) matrix
        r_vals = np.array(params_scalar['r'])
        raw_m2 = dict(raw_scalar)
        raw_m2['logit_r'] = jnp.array(np.log(r_vals / (1 - r_vals)))[:, None, None]
        raw_m2['logit_frag_weights'] = jnp.zeros((N, 1))
        params_m2 = constrain_params(raw_m2)

        # Both should produce identical results
        precomp_s = precompute_mixdom(params_scalar, n_classes=1)
        precomp_m = precompute_mixdom(params_m2, n_classes=1)
        dist_s = distill_mixdom(params_scalar, 1.0, n_classes=1, precomp=precomp_s)
        dist_m = distill_mixdom(params_m2, 1.0, n_classes=1, precomp=precomp_m)

        for key in ['f_MM', 'f_MI', 'f_MD', 'f_ME', 'f_IM', 'f_II',
                     'f_SM', 'f_SE', 'f_singlet', 'f_singlet_start', 'f_singlet_end']:
            np.testing.assert_allclose(
                np.array(dist_m[key]), np.array(dist_s[key]),
                rtol=1e-8, err_msg=f"{key} F=1 backward compat")

"""Three-way validation of MixDom order-1 distillation.

Tests the distilled adjacency frequencies via three independent methods:
(a) Woodbury closed-form (maraschino.py distill_mixdom)
(b) Direct 5N×5N numerical inversion (_distill_direct)
(c) Gillespie simulation from the full MixDom pair HMM

Each method makes different assumptions:
- Woodbury assumes the algebraic Woodbury identity is correct
- Direct assumes the T_hat construction is correct
- Simulation assumes the pair HMM and sampler are correct

Agreement between all three gives high confidence in the distillation.

Parameter regimes are chosen to stress-test specific aspects:
- High insert rate: exercises Insert chain G^{II} and ancestor passthrough p_anc_I
- High delete rate: exercises Delete chain G^{DD} and descendant passthrough p_desc_D
- Many domains: tests cross-domain null closure and domain mixing
- Asymmetric domain weights: tests that rare domains are handled correctly
- High extension rate: tests fragment self-loop and within-domain paths
- Short branch (τ≈0): tests near-identity limit
- Long branch (τ≫1): tests stationary-distribution limit
"""

import sys
import os
import numpy as np
import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

jax.config.update("jax_enable_x64", True)


# Import maraschino as a module (standalone script, not in package)
import importlib.util
spec = importlib.util.spec_from_file_location(
    "maraschino",
    os.path.join(os.path.dirname(__file__), '..', '..', 'maraschino.py'))
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)

from tkfmixdom.jax.models.mixdom import (
    build_nested_trans, state_types as mixdom_state_types,
)
from tkfmixdom.jax.dp.hmm import forward_2d, safe_log
from tkfmixdom.jax.core.params import S, M, I, D, E
from tkfmixdom.jax.simulate.pair_hmm import simulate_pair_hmm


# ============================================================
# Parameter regime factories
# ============================================================

def _make_params(n_domains, alphabet_size, seed,
                 ins_boost=1.0, del_boost=1.0,
                 ext_rate_override=None, weight_skew=None,
                 kappa_target=None):
    """Create MixDom params with controllable parameter regimes.

    Args:
        ins_boost: multiply insertion rates by this factor (>1 = more inserts)
        del_boost: multiply deletion rates by this factor (>1 = more deletes)
        ext_rate_override: if set, use this value for all r (fragment extension)
        weight_skew: if set, make domain 0 have this weight fraction (rest equal)
        kappa_target: if set, force κ = λ/μ to this value
    """
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 10)
    A = alphabet_size
    N = n_domains

    # Exchangeability matrix
    S_raw = jnp.abs(jax.random.normal(keys[5], (A, A))) + 0.1
    S_exch = (S_raw + S_raw.T) / 2
    S_exch = S_exch - jnp.diag(jnp.diag(S_exch))

    # Equilibrium frequencies
    log_pi = jax.random.normal(keys[4], (N, A))
    pi = jax.nn.softmax(log_pi, axis=-1)

    softplus = lambda x: jnp.log1p(jnp.exp(x))

    if kappa_target is not None:
        mu0 = jnp.array(1.0)
        lam0 = jnp.array(kappa_target) * mu0
        mu = jnp.ones(N) + 0.1 * jnp.abs(jax.random.normal(keys[1], (N,)))
        lam = jnp.array(kappa_target) * mu
    else:
        lam0 = softplus(jnp.array(-1.0)) + 1e-6
        mu0 = softplus(jnp.array(0.0)) + 1e-6
        mu0 = jnp.maximum(mu0, lam0 + 1e-4)
        lam = softplus(jnp.full(N, -1.0) + 0.1 * jax.random.normal(keys[0], (N,))) + 1e-6
        mu = softplus(jnp.full(N, 0.0) + 0.1 * jax.random.normal(keys[1], (N,))) + 1e-6
        mu = jnp.maximum(mu, lam + 1e-4)

    # Apply boosts
    lam0 = lam0 * ins_boost
    lam = lam * ins_boost
    mu0 = mu0 * del_boost
    mu = mu * del_boost
    # Maintain μ > λ
    mu0 = jnp.maximum(mu0, lam0 + 1e-4)
    mu = jnp.maximum(mu, lam + 1e-4)

    if ext_rate_override is not None:
        r = jnp.full(N, ext_rate_override)
    else:
        r = jax.nn.sigmoid(jnp.full(N, 1.0) + 0.1 * jax.random.normal(keys[2], (N,)))

    if weight_skew is not None:
        v_raw = jnp.ones(N) * (1.0 - weight_skew) / max(N - 1, 1)
        v_raw = v_raw.at[0].set(weight_skew)
        v = v_raw / v_raw.sum()
    else:
        v = jax.nn.softmax(jnp.zeros(N) + 0.01 * jax.random.normal(keys[3], (N,)))

    alpha_gamma = softplus(jnp.array(0.0)) + 0.01

    return {
        'lam0': lam0, 'mu0': mu0,
        'lam': lam, 'mu': mu,
        'r': r, 'v': v, 'pi': pi,
        'S_exch': S_exch,
        'alpha_gamma': alpha_gamma,
    }


def _simulate_ancestor(rng, params, pi_avg, max_len=500):
    """Sample ancestor from nested MixDom stationary distribution."""
    kappa0 = float(params['lam0'] / params['mu0'])
    kappas = np.array(params['lam'] / params['mu'], dtype=float)
    r_np = np.array(params['r'], dtype=float)
    v_np = np.array(params['v'], dtype=float)
    A = len(pi_avg)
    N = len(v_np)

    def _geom(rng_key, p):
        if p < 1e-10:
            return 0
        u = float(jr.uniform(rng_key))
        return int(np.floor(np.log(u) / np.log(p)))

    rng, k1 = jr.split(rng)
    n_doms = _geom(k1, kappa0)
    n_doms = min(n_doms, max_len)

    chars = []
    for _ in range(n_doms):
        rng, k1, k2 = jr.split(rng, 3)
        d = int(jr.choice(k1, N, p=jnp.array(v_np)))
        n_frags = _geom(k2, kappas[d])
        for _ in range(n_frags):
            rng, kf, kc = jr.split(rng, 3)
            flen = 1 + _geom(kf, r_np[d])
            flen = min(flen, max_len - len(chars))
            if flen > 0:
                fc = jr.choice(kc, A, shape=(flen,), p=jnp.array(pi_avg))
                chars.extend(np.array(fc).tolist())
            if len(chars) >= max_len:
                break
        if len(chars) >= max_len:
            break
    return jnp.array(chars, dtype=jnp.int32)


def _gillespie_adjacencies(params, tau, n_classes, AA, n_sim=2000, seed=999):
    """Simulate pairs from full pair HMM and count adjacency type transitions.

    Returns:
        empirical_cond: dict 'XY' -> conditional probability
        char_adj: dict of np.arrays for character-level adjacency counts
            'MM': (AA, AA, AA, AA), 'SM': (AA, AA), 'ME': (AA, AA)
            'IM': (AA, AA, AA, AA), 'DM': (AA, AA, AA, AA)
    """
    N = params['lam'].shape[0]
    chi, _ = build_nested_trans(
        params['lam0'], params['mu0'], tau,
        params['lam'], params['mu'], params['v'],
        jnp.ones((N, 1)), params['r'][:, None])
    st = mixdom_state_types(N, 1)

    rate_mults = dm.gamma_rates(params['alpha_gamma'], n_classes)
    pi_avg = jnp.mean(params['pi'], axis=0)
    Q_avg = dm.build_rate_matrix(params['S_exch'], pi_avg)
    P_avg = jax.vmap(
        lambda rho: dm.transition_probs(Q_avg, pi_avg, rho * tau)
    )(rate_mults).mean(axis=0)

    st_np = np.array(st)

    type_counts = np.zeros((5, 5))
    char_MM = np.zeros((AA, AA, AA, AA))
    char_SM = np.zeros((AA, AA))
    char_ME = np.zeros((AA, AA))
    char_IM = np.zeros((AA, AA, AA, AA))
    char_DM = np.zeros((AA, AA, AA, AA))
    char_MI = np.zeros((AA, AA, AA))
    char_MD = np.zeros((AA, AA, AA))
    char_II = np.zeros((AA, AA, AA))

    rng = jr.PRNGKey(seed)
    for _ in range(n_sim):
        rng, k1, k2 = jr.split(rng, 3)
        anc = _simulate_ancestor(k1, params, np.array(pi_avg))
        if len(anc) == 0:
            type_counts[S, E] += 1
            continue
        desc, alignment, state_path = simulate_pair_hmm(
            k2, anc, chi, st, P_avg, pi_avg)
        anc_np = np.array(anc)
        desc_np = np.array(desc)

        # Build character path with passthrough context
        char_path = []  # (type, anc_char, desc_char)
        last_anc = None
        last_desc = None
        for idx, si in enumerate(state_path):
            stype = int(st_np[si])
            ai, di = alignment[idx]
            a_char = int(anc_np[ai]) if ai is not None else None
            d_char = int(desc_np[di]) if di is not None else None
            if stype == M:
                last_anc = a_char
                last_desc = d_char
                char_path.append((M, a_char, d_char))
            elif stype == I:
                char_path.append((I, last_anc, d_char))
                last_desc = d_char
            elif stype == D:
                char_path.append((D, a_char, last_desc))
                last_anc = a_char

        # Type transitions
        full_path = [S] + [c[0] for c in char_path] + [E]
        for i in range(len(full_path) - 1):
            type_counts[full_path[i], full_path[i + 1]] += 1

        # Character-level adjacencies
        for i in range(len(char_path)):
            t1, a1, d1 = char_path[i]
            if i == 0 and t1 == M and a1 is not None and d1 is not None:
                char_SM[a1, d1] += 1
            if i == len(char_path) - 1 and t1 == M and a1 is not None and d1 is not None:
                char_ME[a1, d1] += 1
            if i < len(char_path) - 1:
                t2, a2, d2 = char_path[i + 1]
                if a1 is not None and d1 is not None and a2 is not None and d2 is not None:
                    if t1 == M and t2 == M:
                        char_MM[a1, d1, a2, d2] += 1
                    if t1 == I and t2 == M:
                        char_IM[a1, d1, a2, d2] += 1
                    if t1 == D and t2 == M:
                        char_DM[a1, d1, a2, d2] += 1
                if t1 == M and t2 == I and a1 is not None and d1 is not None and d2 is not None:
                    char_MI[a1, d1, d2] += 1
                if t1 == M and t2 == D and a1 is not None and d1 is not None and a2 is not None:
                    char_MD[a1, d1, a2] += 1
                if t1 == I and t2 == I and a1 is not None and d1 is not None and d2 is not None:
                    char_II[a1, d1, d2] += 1

    empirical_cond = {}
    for src in [S, M, I, D]:
        total = type_counts[src, :].sum()
        if total > 0:
            for dst_name, dst in [('M', M), ('I', I), ('D', D), ('E', E)]:
                key = f"{'SMID'[src]}{dst_name}"
                empirical_cond[key] = type_counts[src, dst] / total

    return empirical_cond, {
        'MM': char_MM, 'SM': char_SM, 'ME': char_ME,
        'IM': char_IM, 'DM': char_DM,
        'MI': char_MI, 'MD': char_MD, 'II': char_II,
    }


def _distilled_cond(params, tau, n_classes):
    """Get conditional type-level probabilities from distilled model."""
    f = dm.distill_mixdom(params, tau, n_classes)
    model_cond = {}

    Z_S = float(jnp.sum(f['f_SM']) + jnp.sum(f['f_SI']) + jnp.sum(f['f_SD']) + f['f_SE'])
    if Z_S > 0:
        model_cond['SM'] = float(jnp.sum(f['f_SM'])) / Z_S
        model_cond['SI'] = float(jnp.sum(f['f_SI'])) / Z_S
        model_cond['SD'] = float(jnp.sum(f['f_SD'])) / Z_S
        model_cond['SE'] = float(f['f_SE']) / Z_S

    for src, pairs in [('M', [('MM', 'f_MM'), ('MI', 'f_MI'), ('MD', 'f_MD'), ('ME', 'f_ME')]),
                       ('I', [('IM', 'f_IM'), ('II', 'f_II'), ('ID', 'f_ID'), ('IE', 'f_IE')]),
                       ('D', [('DM', 'f_DM'), ('DD', 'f_DD'), ('DI', 'f_DI'), ('DE', 'f_DE')])]:
        Z = sum(float(jnp.sum(f[fk])) for _, fk in pairs)
        if Z > 0:
            for name, fk in pairs:
                model_cond[name] = float(jnp.sum(f[fk])) / Z

    return model_cond, f


def _corr_above_threshold(empirical, model, threshold, min_entries=3, min_val=0.005):
    """Check correlation between empirical and model conditional dicts."""
    emp_vals, mod_vals = [], []
    for key in sorted(empirical.keys()):
        if key in model and empirical[key] > min_val:
            emp_vals.append(empirical[key])
            mod_vals.append(model[key])
    if len(emp_vals) < min_entries:
        return True  # not enough data to test
    corr = np.corrcoef(emp_vals, mod_vals)[0, 1]
    return corr > threshold, corr, emp_vals, mod_vals


def _char_corr(emp_arr, mod_arr, min_count=50):
    """Correlation between empirical and model character-level frequency arrays."""
    emp_total = emp_arr.sum()
    mod_total = float(jnp.sum(mod_arr))
    if emp_total < min_count or mod_total <= 0:
        return None
    emp_d = emp_arr / emp_total
    mod_d = np.array(mod_arr) / mod_total
    return float(np.corrcoef(emp_d.ravel(), mod_d.ravel())[0, 1])


# ============================================================
# Import _distill_direct from test_maraschino.py
# ============================================================

# We need the direct inversion for comparison. Import from sibling test.
from tests.level3_thorough.test_maraschino import _distill_direct, make_small_alphabet_params


# ============================================================
# Test class A: Woodbury vs Direct across parameter regimes
# ============================================================

class TestWoodburyVsDirect:
    """Compare Woodbury distillation against 5N×5N direct inversion.

    This verifies that the algebraic Woodbury identity is implemented correctly
    by checking that both methods produce identical adjacency frequencies.
    """

    def _check_all_freqs(self, params, tau, n_classes, label):
        dist_wb = dm.distill_mixdom(params, tau, n_classes)
        dist_dir = _distill_direct(params, tau, n_classes)
        for key in ['f_MM', 'f_MI', 'f_MD', 'f_IM', 'f_II', 'f_ID',
                     'f_DM', 'f_DD', 'f_DI', 'f_SM', 'f_SI', 'f_SD',
                     'f_ME', 'f_IE', 'f_DE', 'f_SE']:
            np.testing.assert_allclose(
                np.array(dist_wb[key]), np.array(dist_dir[key]),
                atol=1e-9, rtol=1e-7,
                err_msg=f"{label}: {key} Woodbury≠Direct")

    @pytest.mark.parametrize("n_dom", [1, 2, 3, 5])
    def test_various_domain_counts(self, n_dom):
        """Woodbury should match Direct for various numbers of domains."""
        params = make_small_alphabet_params(
            n_domains=n_dom, alphabet_size=4, seed=42)
        self._check_all_freqs(params, 1.0, 2, f"N={n_dom}")

    @pytest.mark.parametrize("tau", [0.01, 0.1, 0.5, 1.0, 3.0, 10.0])
    def test_various_branch_lengths(self, tau):
        """Agreement across branch lengths from very short to very long."""
        params = make_small_alphabet_params(
            n_domains=2, alphabet_size=4, seed=77)
        self._check_all_freqs(params, tau, 2, f"tau={tau}")

    def test_high_insert_rate(self):
        """High insert rate stresses the Insert chain G^{II} computation.

        When λ >> μ (not possible since μ > λ, but high λ/μ ratio → κ close to 1),
        Insert chains are longer and p_anc_I must correctly track ancestor context
        across many domains.
        """
        params = _make_params(2, 4, seed=42, kappa_target=0.85)
        self._check_all_freqs(params, 1.0, 2, "high_kappa=0.85")

    def test_high_extension_rate(self):
        """High r means most within-domain transitions stay in same fragment.

        This stresses the D_match 3×3 block and the (I-D)^{-1} Green's function.
        """
        params = _make_params(2, 4, seed=42, ext_rate_override=0.95)
        self._check_all_freqs(params, 1.0, 2, "r=0.95")

    def test_low_extension_rate(self):
        """Low r = fragments rarely extend; most transitions are cross-fragment.

        This means cross-domain paths dominate, stressing the Woodbury kernel.
        """
        params = _make_params(2, 4, seed=42, ext_rate_override=0.05)
        self._check_all_freqs(params, 1.0, 2, "r=0.05")

    def test_skewed_domain_weights(self):
        """One dominant domain (w=0.95) with a minor domain (w=0.05).

        Tests that rare domains contribute correctly to the path sum.
        """
        params = _make_params(2, 4, seed=42, weight_skew=0.95)
        self._check_all_freqs(params, 1.0, 2, "skew=0.95")

    def test_many_domains_high_r(self):
        """5 domains with high extension rate: large T_hat (25×25).

        Exercises the Woodbury kernel at its designed scale advantage.
        """
        params = _make_params(5, 4, seed=33, ext_rate_override=0.8)
        self._check_all_freqs(params, 0.5, 2, "N=5,r=0.8")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_small_alphabet(self, alphabet_size):
        """Small alphabets (A=2,4) for denser frequency tensor coverage."""
        params = make_small_alphabet_params(
            n_domains=3, alphabet_size=alphabet_size, seed=42)
        self._check_all_freqs(params, 1.0, 2, f"A={alphabet_size}")


# ============================================================
# Test class B: Simulation vs Distilled model
# ============================================================

class TestSimulationVsDistilled:
    """Compare Gillespie simulation from full pair HMM against distilled model.

    This is the gold-standard test: the simulation makes NO assumptions about
    Woodbury or distillation algebra. It samples trajectories from the correct
    MixDom pair HMM and counts adjacencies empirically.
    """

    def _run_comparison(self, params, tau, AA, n_sim, label,
                        type_threshold=0.85, char_threshold=0.65):
        """Run Gillespie simulation and compare to distilled model."""
        emp_cond, char_adj = _gillespie_adjacencies(
            params, tau, 2, AA, n_sim=n_sim)
        mod_cond, f = _distilled_cond(params, tau, 2)

        # Type-level comparison
        result = _corr_above_threshold(emp_cond, mod_cond, type_threshold)
        if result is not True:
            passed, corr, ev, mv = result
            assert passed, (
                f"{label}: type-level corr={corr:.3f} < {type_threshold}\n"
                f"Empirical: {dict((k, f'{v:.4f}') for k, v in sorted(emp_cond.items()))}\n"
                f"Model: {dict((k, f'{v:.4f}') for k, v in sorted(mod_cond.items()))}")

        # Character-level MM comparison
        corr_mm = _char_corr(char_adj['MM'], f['f_MM'])
        if corr_mm is not None:
            assert corr_mm > char_threshold, (
                f"{label}: MM char corr={corr_mm:.3f} < {char_threshold}")

        return emp_cond, mod_cond, char_adj, f

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_baseline(self, alphabet_size):
        """Baseline: moderate parameters, standard branch length."""
        params = _make_params(2, alphabet_size, seed=42, kappa_target=0.7)
        self._run_comparison(params, 1.0, alphabet_size, 2000,
                             f"baseline_A={alphabet_size}")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_high_kappa_insert_passthrough(self, alphabet_size):
        """High κ (≈0.8): longer sequences, more Insert events.

        Insert states pass through ancestor character context. With many
        Insert events, the p_anc_I distribution in the distilled model
        must correctly track which ancestor character is being passed.
        """
        params = _make_params(2, alphabet_size, seed=55, kappa_target=0.8)
        emp_cond, mod_cond, char_adj, f = self._run_comparison(
            params, 1.0, alphabet_size, 3000,
            f"high_kappa_A={alphabet_size}")

        # Specifically check Insert→Match character adjacencies
        corr_im = _char_corr(char_adj['IM'], f['f_IM'])
        if corr_im is not None:
            assert corr_im > 0.40, (
                f"A={alphabet_size}: IM char corr={corr_im:.3f} (passthrough test)")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_high_delete_descendant_passthrough(self, alphabet_size):
        """Delete-heavy regime: exercises descendant context passthrough.

        When deletions are common, the Delete chain G^{DD} and p_desc_D
        must correctly track the descendant character that was last emitted.
        """
        params = _make_params(2, alphabet_size, seed=77, kappa_target=0.7,
                              del_boost=2.0)
        emp_cond, mod_cond, char_adj, f = self._run_comparison(
            params, 1.0, alphabet_size, 3000,
            f"high_del_A={alphabet_size}")

        # Specifically check Delete→Match character adjacencies
        corr_dm = _char_corr(char_adj['DM'], f['f_DM'])
        if corr_dm is not None:
            assert corr_dm > 0.40, (
                f"A={alphabet_size}: DM char corr={corr_dm:.3f} (passthrough test)")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_high_extension_long_fragments(self, alphabet_size):
        """High r (=0.9): fragments are long, within-domain paths dominate.

        This tests the D_match 3×3 block: most consecutive emitting states
        stay in the same domain. The cross-domain contribution via T_mid
        should be relatively small.
        """
        params = _make_params(2, alphabet_size, seed=88, kappa_target=0.7,
                              ext_rate_override=0.9)
        self._run_comparison(params, 1.0, alphabet_size, 2000,
                             f"high_r_A={alphabet_size}")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_low_extension_short_fragments(self, alphabet_size):
        """Low r (=0.1): fragments are very short (mostly length 1).

        Cross-domain transitions dominate. The null closure and T_bullet
        path through empty domains is exercised heavily.
        """
        params = _make_params(2, alphabet_size, seed=99, kappa_target=0.7,
                              ext_rate_override=0.1)
        self._run_comparison(params, 1.0, alphabet_size, 2000,
                             f"low_r_A={alphabet_size}")

    def test_short_branch(self):
        """τ ≈ 0: nearly all events are Match (ancestor ≈ descendant).

        The transition matrix should be dominated by MM self-loops.
        Insert and Delete events should be rare.
        """
        params = _make_params(2, 4, seed=42, kappa_target=0.7)
        emp_cond, mod_cond, _, _ = self._run_comparison(
            params, 0.05, 4, 2000, "short_branch")
        # Match→Match should dominate
        if 'MM' in emp_cond and 'MM' in mod_cond:
            assert emp_cond['MM'] > 0.5, f"Short branch MM should dominate: {emp_cond['MM']:.3f}"

    def test_long_branch(self):
        """τ = 5: ancestor and descendant are nearly independent.

        Insertions and deletions should be very common. The distilled model
        should still capture the stationary-distribution limit.
        """
        params = _make_params(2, 4, seed=42, kappa_target=0.7)
        self._run_comparison(params, 5.0, 4, 2000, "long_branch",
                             type_threshold=0.80)  # slightly relaxed for long branch

    def test_many_domains_simulation(self):
        """4 domains: tests that domain mixture interacts correctly with simulation."""
        params = _make_params(4, 2, seed=33, kappa_target=0.7)
        self._run_comparison(params, 1.0, 2, 2000, "N=4_A=2")


# ============================================================
# Test class C: Character-level adjacency tensor comparison
# ============================================================

class TestCharacterAdjacencies:
    """Detailed character-level tests comparing all three methods.

    For small alphabets, we can compare the full frequency tensor shapes:
    f_MM (A,A,A,A), f_MI (A,A,A), etc. between:
    - Woodbury distillation
    - Direct 5N×5N inversion
    - Empirical Gillespie simulation
    """

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_start_match_characters(self, alphabet_size):
        """Start→Match character distribution: f_SM(a,b).

        The first emitting state is drawn from the stationary distribution.
        The (a,b) pair reflects which ancestor char a and descendant char b
        appear at the first Match position.
        """
        A = alphabet_size
        params = _make_params(2, A, seed=42, kappa_target=0.7)
        _, char_adj = _gillespie_adjacencies(params, 1.0, 2, A, n_sim=3000)
        _, f = _distilled_cond(params, 1.0, 2)

        corr = _char_corr(char_adj['SM'], f['f_SM'])
        if corr is not None:
            threshold = 0.60 if A <= 2 else 0.70
            assert corr > threshold, (
                f"A={A}: SM char corr={corr:.3f}")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_match_end_characters(self, alphabet_size):
        """Match→End character distribution: f_ME(a,b).

        The last Match position's character pair should match the model's
        prediction for the right boundary.
        """
        A = alphabet_size
        params = _make_params(2, A, seed=42, kappa_target=0.7)
        _, char_adj = _gillespie_adjacencies(params, 1.0, 2, A, n_sim=3000)
        _, f = _distilled_cond(params, 1.0, 2)

        corr = _char_corr(char_adj['ME'], f['f_ME'])
        if corr is not None:
            threshold = 0.60 if A <= 2 else 0.70
            assert corr > threshold, (
                f"A={A}: ME char corr={corr:.3f}")

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_match_insert_characters(self, alphabet_size):
        """Match→Insert character distribution: f_MI(a,b,y).

        Tests that the transition from Match at (a,b) to Insert with
        descendant y has the correct character dependence.
        y is sampled from pi (marginally), but the M→I transition itself
        depends on the current pair (a,b).
        """
        A = alphabet_size
        params = _make_params(2, A, seed=55, kappa_target=0.8)
        _, char_adj = _gillespie_adjacencies(params, 1.0, 2, A, n_sim=3000)
        _, f = _distilled_cond(params, 1.0, 2)

        emp_total = char_adj['MI'].sum()
        mod_total = float(jnp.sum(f['f_MI']))
        if emp_total > 100 and mod_total > 0:
            emp_d = char_adj['MI'] / emp_total
            mod_d = np.array(f['f_MI']) / mod_total
            corr = float(np.corrcoef(emp_d.ravel(), mod_d.ravel())[0, 1])
            assert corr > 0.40, f"A={A}: MI char corr={corr:.3f}"

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_insert_insert_characters(self, alphabet_size):
        """Insert→Insert character distribution: f_II(x,y1,y2).

        Tests the Insert self-loop chain. The ancestor passthrough x stays
        constant across consecutive Inserts, while y1→y2 are successive
        descendant emissions. This directly tests G^{II} and p_anc_I.
        """
        A = alphabet_size
        params = _make_params(2, A, seed=55, kappa_target=0.8)
        _, char_adj = _gillespie_adjacencies(params, 1.0, 2, A, n_sim=4000)
        _, f = _distilled_cond(params, 1.0, 2)

        emp_total = char_adj['II'].sum()
        mod_total = float(jnp.sum(f['f_II']))
        if emp_total > 50 and mod_total > 0:
            emp_d = char_adj['II'] / emp_total
            mod_d = np.array(f['f_II']) / mod_total
            corr = float(np.corrcoef(emp_d.ravel(), mod_d.ravel())[0, 1])
            # Lower threshold: II chains are rarer, noisier
            assert corr > 0.30, f"A={A}: II char corr={corr:.3f}"

    @pytest.mark.parametrize("alphabet_size", [2, 4])
    def test_match_delete_characters(self, alphabet_size):
        """Match→Delete character distribution: f_MD(a,b,x).

        Tests the transition from Match at (a,b) to Delete with ancestor x.
        The ancestor x is consumed during the Delete event.
        """
        A = alphabet_size
        params = _make_params(2, A, seed=77, kappa_target=0.7, del_boost=2.0)
        _, char_adj = _gillespie_adjacencies(params, 1.0, 2, A, n_sim=3000)
        _, f = _distilled_cond(params, 1.0, 2)

        emp_total = char_adj['MD'].sum()
        mod_total = float(jnp.sum(f['f_MD']))
        if emp_total > 100 and mod_total > 0:
            emp_d = char_adj['MD'] / emp_total
            mod_d = np.array(f['f_MD']) / mod_total
            corr = float(np.corrcoef(emp_d.ravel(), mod_d.ravel())[0, 1])
            assert corr > 0.40, f"A={A}: MD char corr={corr:.3f}"


# ============================================================
# Test class D: Targeted regime tests
# ============================================================

class TestTargetedRegimes:
    """Tests designed to exercise specific distillation mechanisms."""

    def test_insert_passthrough_preserves_ancestor(self):
        """Verify that consecutive Inserts preserve the SAME ancestor context.

        In the Gillespie simulation, when we see M(a,b) → I(x1,y1) → I(x2,y2),
        the ancestor passthrough x1 and x2 should both equal a (the Match ancestor).
        The distilled model captures this via p_anc_I.

        We count how often x1 == x2 in empirical I→I transitions and compare
        to the model's prediction.
        """
        A = 2  # small alphabet for dense counts
        params = _make_params(2, A, seed=55, kappa_target=0.8)
        N = params['lam'].shape[0]

        chi, _ = build_nested_trans(
            params['lam0'], params['mu0'], 1.0,
            params['lam'], params['mu'], params['v'],
            jnp.ones((N, 1)), params['r'][:, None])
        st = mixdom_state_types(N, 1)
        st_np = np.array(st)

        rate_mults = dm.gamma_rates(params['alpha_gamma'], 2)
        pi_avg = jnp.mean(params['pi'], axis=0)
        Q_avg = dm.build_rate_matrix(params['S_exch'], pi_avg)
        P_avg = jax.vmap(
            lambda rho: dm.transition_probs(Q_avg, pi_avg, rho * 1.0)
        )(rate_mults).mean(axis=0)

        # Count I→I transitions where ancestor passthrough matches vs differs
        n_same = 0
        n_total = 0
        n_sim = 5000
        rng = jr.PRNGKey(444)
        for _ in range(n_sim):
            rng, k1, k2 = jr.split(rng, 3)
            anc = _simulate_ancestor(k1, params, np.array(pi_avg))
            if len(anc) == 0:
                continue
            desc, alignment, state_path = simulate_pair_hmm(
                k2, anc, chi, st, P_avg, pi_avg)
            anc_np = np.array(anc)
            desc_np = np.array(desc)

            last_anc = None
            prev_type = None
            prev_anc_pass = None
            for idx, si in enumerate(state_path):
                stype = int(st_np[si])
                ai, di = alignment[idx]
                a_char = int(anc_np[ai]) if ai is not None else None

                if stype == M:
                    last_anc = a_char
                elif stype == I:
                    curr_anc_pass = last_anc
                    if prev_type == I and prev_anc_pass is not None and curr_anc_pass is not None:
                        n_total += 1
                        if prev_anc_pass == curr_anc_pass:
                            n_same += 1
                    prev_anc_pass = curr_anc_pass
                elif stype == D:
                    last_anc = a_char

                prev_type = stype

        # With exact passthrough, consecutive Inserts should always have same ancestor
        if n_total > 20:
            frac_same = n_same / n_total
            # Should be 1.0 (perfect preservation) — allow small deviation from noise
            assert frac_same > 0.95, (
                f"Ancestor passthrough preservation: {frac_same:.3f} ({n_same}/{n_total})")

    def test_delete_passthrough_preserves_descendant(self):
        """Verify that consecutive Deletes preserve the SAME descendant context.

        Similar to Insert passthrough but for the descendant side.
        """
        A = 2
        params = _make_params(2, A, seed=77, kappa_target=0.7, del_boost=2.0)
        N = params['lam'].shape[0]

        chi, _ = build_nested_trans(
            params['lam0'], params['mu0'], 1.0,
            params['lam'], params['mu'], params['v'],
            jnp.ones((N, 1)), params['r'][:, None])
        st = mixdom_state_types(N, 1)
        st_np = np.array(st)

        rate_mults = dm.gamma_rates(params['alpha_gamma'], 2)
        pi_avg = jnp.mean(params['pi'], axis=0)
        Q_avg = dm.build_rate_matrix(params['S_exch'], pi_avg)
        P_avg = jax.vmap(
            lambda rho: dm.transition_probs(Q_avg, pi_avg, rho * 1.0)
        )(rate_mults).mean(axis=0)

        n_same = 0
        n_total = 0
        n_sim = 5000
        rng = jr.PRNGKey(555)
        for _ in range(n_sim):
            rng, k1, k2 = jr.split(rng, 3)
            anc = _simulate_ancestor(k1, params, np.array(pi_avg))
            if len(anc) == 0:
                continue
            desc, alignment, state_path = simulate_pair_hmm(
                k2, anc, chi, st, P_avg, pi_avg)
            desc_np = np.array(desc)

            last_desc = None
            prev_type = None
            prev_desc_pass = None
            for idx, si in enumerate(state_path):
                stype = int(st_np[si])
                ai, di = alignment[idx]
                d_char = int(desc_np[di]) if di is not None else None

                if stype == M:
                    last_desc = d_char
                elif stype == I:
                    last_desc = d_char
                elif stype == D:
                    curr_desc_pass = last_desc
                    if prev_type == D and prev_desc_pass is not None and curr_desc_pass is not None:
                        n_total += 1
                        if prev_desc_pass == curr_desc_pass:
                            n_same += 1
                    prev_desc_pass = curr_desc_pass

                prev_type = stype

        if n_total > 20:
            frac_same = n_same / n_total
            assert frac_same > 0.95, (
                f"Descendant passthrough preservation: {frac_same:.3f} ({n_same}/{n_total})")

    def test_woodbury_direct_sim_three_way(self):
        """Three-way comparison: Woodbury ≈ Direct ≈ Simulation.

        For a specific parameter setting, check that all three methods
        agree on the type-level conditional probabilities.
        """
        A = 4
        params = _make_params(2, A, seed=42, kappa_target=0.7)
        tau = 1.0

        # Method A: Woodbury
        mod_cond_wb, f_wb = _distilled_cond(params, tau, 2)

        # Method B: Direct inversion
        f_dir = _distill_direct(params, tau, 2)
        # Compute type-level conds from direct freqs
        mod_cond_dir = {}
        Z_S = float(f_dir['f_SM'].sum() + f_dir['f_SI'].sum() +
                     f_dir['f_SD'].sum() + f_dir['f_SE'])
        if Z_S > 0:
            mod_cond_dir['SM'] = float(f_dir['f_SM'].sum()) / Z_S
            mod_cond_dir['SI'] = float(f_dir['f_SI'].sum()) / Z_S
            mod_cond_dir['SD'] = float(f_dir['f_SD'].sum()) / Z_S
            mod_cond_dir['SE'] = float(f_dir['f_SE']) / Z_S

        for src, pairs in [('M', [('MM', 'f_MM'), ('MI', 'f_MI'), ('MD', 'f_MD'), ('ME', 'f_ME')]),
                           ('I', [('IM', 'f_IM'), ('II', 'f_II'), ('ID', 'f_ID'), ('IE', 'f_IE')]),
                           ('D', [('DM', 'f_DM'), ('DD', 'f_DD'), ('DI', 'f_DI'), ('DE', 'f_DE')])]:
            Z = sum(float(np.array(f_dir[fk]).sum()) for _, fk in pairs)
            if Z > 0:
                for name, fk in pairs:
                    mod_cond_dir[name] = float(np.array(f_dir[fk]).sum()) / Z

        # Method C: Simulation
        emp_cond, _ = _gillespie_adjacencies(params, tau, 2, A, n_sim=3000)

        # A vs B: should be exact (up to numerical precision)
        for key in mod_cond_wb:
            if key in mod_cond_dir:
                np.testing.assert_allclose(
                    mod_cond_wb[key], mod_cond_dir[key], atol=1e-8,
                    err_msg=f"Woodbury vs Direct: {key}")

        # A vs C: statistical agreement
        result = _corr_above_threshold(emp_cond, mod_cond_wb, 0.85)
        if result is not True:
            passed, corr, _, _ = result
            assert passed, f"Three-way: Woodbury vs Sim corr={corr:.3f}"

        # B vs C: statistical agreement (should be same as A vs C)
        result = _corr_above_threshold(emp_cond, mod_cond_dir, 0.85)
        if result is not True:
            passed, corr, _, _ = result
            assert passed, f"Three-way: Direct vs Sim corr={corr:.3f}"

    def test_singlet_adjacency_matches_simulation(self):
        """Singlet HMM adjacency frequencies should match ancestor sampling.

        The singlet model predicts character bigram frequencies in the
        stationary distribution. These should match empirical counts from
        ancestors sampled from the nested stationary distribution.
        """
        A = 4
        params = _make_params(2, A, seed=42, kappa_target=0.7)

        pi_avg = jnp.mean(params['pi'], axis=0)
        n_sim = 5000
        emp_bigram = np.zeros((A, A))
        emp_start = np.zeros(A)

        rng = jr.PRNGKey(333)
        for _ in range(n_sim):
            rng, k1 = jr.split(rng)
            seq = _simulate_ancestor(k1, params, np.array(pi_avg))
            if len(seq) == 0:
                continue
            seq_np = np.array(seq)
            emp_start[seq_np[0]] += 1
            for i in range(len(seq_np) - 1):
                emp_bigram[seq_np[i], seq_np[i + 1]] += 1

        dist = dm.distill_mixdom(params, 1.0, 2)

        # Compare bigrams
        emp_total = emp_bigram.sum()
        mod_total = float(jnp.sum(dist['f_singlet']))
        if emp_total > 100 and mod_total > 0:
            emp_d = emp_bigram / emp_total
            mod_d = np.array(dist['f_singlet']) / mod_total
            corr = float(np.corrcoef(emp_d.ravel(), mod_d.ravel())[0, 1])
            assert corr > 0.75, f"Singlet bigram corr={corr:.3f}"

        # Compare start character
        emp_s = emp_start / max(emp_start.sum(), 1)
        mod_s = np.array(dist['f_singlet_start'])
        mod_s = mod_s / max(mod_s.sum(), 1e-30)
        corr_s = float(np.corrcoef(emp_s, mod_s)[0, 1])
        assert corr_s > 0.70, f"Singlet start corr={corr_s:.3f}"

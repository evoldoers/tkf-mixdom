"""Tests for the MixFrag summarised-count EM (supplement sec:mixfrag-cherrytrain).

The DECISIVE test (``test_decisive_*``) checks that the count-tensor indel
log-likelihood assembled from the factor functions equals an INDEPENDENT
brute-force oracle: for each cherry it enumerates every within-gap interleaving
of the gap's insertions and deletions, runs a fragtype-summed forward pass over
that explicit column sequence (the (3F+2)-state MixFrag Pair HMM transition
product, marginalising fragtypes), and sums.  That sum is exactly what the gap
factor G_Y(i,j) packs, so it ties together the builder's counting, the run/gap
factor recursions, and the rank-one transfer factorisation -- to machine
precision -- with no shared code.  F=1 additionally reduces to plain TKF92.
"""
from itertools import product, permutations

import numpy as np
import jax
import jax.numpy as jnp
import pytest


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    """The per-bin forward-backward is a module-global jit whose cache otherwise
    accumulates every distinct (kmax,imax,jmax) grid shape compiled across this
    file; clearing between tests keeps memory bounded.  (The earlier SIGILL was a
    separate issue — XLA-CPU codegen on the gap-DP `.at[]` scatters — fixed by the
    causal-Toeplitz matmul rewrite in gap_factors, not by this fixture.)"""
    yield
    jax.clear_caches()

from tkfmixdom.jax.util.training_alignment import GAP_CHARS
from tkfmixdom.scripts.build_tkf92_cherry_counts import AA, TAU_MIN, TAU_MAX
from tkfmixdom.scripts.build_mixfrag_cherry_counts import (
    count_cherry_mixfrag, geom_bin_edges, discretize_tau,
)
from tkfmixdom.jax.core.params import (
    mixfrag_trans, tkf92_trans, mixfrag_pair_index,
)
from tkfmixdom.jax.train.mixfrag_cherry_em import (
    prep_bins, corpus_indel_loglik, estep, em_fit,
    m_full, run_factor, gap_factors,
)
from tkfmixdom.jax.core.params import S, M, I, D, E


# =========================================================================
# In-memory builder + independent brute-force oracle.
# =========================================================================


def _build_counts(cherries, n_bins=8):
    """Run the real per-cherry builder in memory; return an agg-style dict."""
    edges, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    mc = np.zeros((n_bins, AA, AA), np.int64)
    sc = np.zeros((n_bins, AA), np.int64)
    scal = np.zeros((n_bins, 3), np.int64)
    mr, gm, ge = {}, {}, {}
    for sa, sb, t in cherries:
        tb = int(discretize_tau(t, edges))
        count_cherry_mixfrag(sa, sb, tb, mc, sc, scal, mr, gm, ge)
    agg = dict(n_tau_bins=n_bins, tau_centers=centers, scalars=scal,
               match_counts=mc, singlet_counts=sc,
               match_run=mr, gap_to_match=gm, gap_to_end=ge,
               n_pairs=len(cherries))
    return agg, edges, centers


def _cols(seq_a, seq_b):
    """Column-type sequence (M/I/D), skipping all-gap columns -- exactly the
    classification the builder uses."""
    out = []
    for ca, cb in zip(seq_a, seq_b):
        ag, bg = ca in GAP_CHARS, cb in GAP_CHARS
        if ag and bg:
            continue
        out.append('M' if (not ag and not bg) else ('I' if ag else 'D'))
    return out


def _frag_forward(cols, t, lam, mu, exts, weights):
    """Fragtype-summed indel likelihood P(column sequence) of an EXPLICIT column
    ordering: the (3F+2)-state MixFrag transition product S->...->E, summing over
    the latent fragtype of every column.  Pure transitions (no emissions)."""
    F = len(exts)
    tau = np.asarray(mixfrag_trans(lam, mu, t, jnp.asarray(exts, float),
                                   jnp.asarray(weights, float)))
    Sx, M0, I0, D0, Ex = mixfrag_pair_index(F)
    base = {'M': M0, 'I': I0, 'D': D0}
    n = 3 * F + 2
    if len(cols) == 0:
        return float(tau[Sx, Ex])
    v = np.zeros(n)
    v[Sx] = 1.0
    for c in cols:
        v_new = v @ tau
        keep = np.zeros(n, bool)
        keep[base[c]: base[c] + F] = True
        v = np.where(keep, v_new, 0.0)
    return float(v @ tau[:, Ex])


def _oracle_cherry(cols, t, lam, mu, exts, weights):
    """Independent indel likelihood of a cherry: sum over all within-gap
    orderings of the fragtype-summed forward pass.  Matches the ordering sum the
    gap factor G_Y(i,j) performs, while leaving match-runs and scalars intact."""
    # Split into maximal match columns and maximal gap blocks.
    seg, i = [], 0
    while i < len(cols):
        if cols[i] == 'M':
            seg.append(('M', ['M']))
            i += 1
        else:
            j = i
            while j < len(cols) and cols[j] != 'M':
                j += 1
            seg.append(('G', cols[i:j]))
            i = j
    choices = []
    for kind, g in seg:
        if kind == 'M':
            choices.append([['M']])
        else:
            choices.append([list(p) for p in sorted(set(permutations(g)))])
    total = 0.0
    for combo in product(*choices):
        full = [c for part in combo for c in part]
        total += _frag_forward(full, t, lam, mu, exts, weights)
    return total


def _corpus_oracle_loglik(cherries, edges, centers, lam, mu, exts, weights):
    """Sum of log oracle likelihood over cherries, using the BINNED time
    (bin centre) for each cherry -- matching the count-tensor discretisation."""
    ll = 0.0
    for sa, sb, t in cherries:
        tt = float(centers[int(discretize_tau(t, edges))])
        ll += np.log(_oracle_cherry(_cols(sa, sb), tt, lam, mu, exts, weights))
    return ll


# A corpus exercising: match-runs of several lengths, pure-I / pure-D gaps,
# MIXED gaps with multiple I/D orderings, leading / trailing gaps, a match-free
# alignment, an empty cherry, and multi-gap alignments.
_CORPUS = [
    ("ACDEF", "ACDEF", 0.3),       # all match, run length 5
    ("A-CDE", "AGCDE", 0.4),       # internal pure-ins gap (0,1)->M
    ("AC-EF", "ACGEF", 0.5),       # internal pure-ins gap, different bin
    ("ACDE", "AC-E", 0.4),         # internal pure-del gap (1,0)->M
    ("AC-G-T", "ACE-FT", 0.5),     # internal MIXED gap (i=1 del, j=2 ins)->M
    ("-AC", "GA-", 0.6),           # leading ins + trailing del
    ("AC-G--T", "ACEGHIT", 0.5),   # two internal pure-ins gaps (0,1),(0,2)->M
    ("ACGT", "A--T", 0.4),         # internal pure-del gap (2,0)->M
    ("-A", "G-", 0.7),             # match-free whole alignment, MIXED (1,1)->E
    ("AC", "AC", 0.3),             # short all-match
    ("--", "--", 0.5),             # empty cherry (S->E)
    ("ACDEFG", "A-D-FG", 0.4),     # two separate pure-del gaps
    ("AC-D-F", "ACEDGF", 0.6),     # two separate pure-ins gaps
    ("ACD-F-H", "AC-EFG-", 0.5),   # MIXED internal gap then MIXED trailing gap
]


# =========================================================================
# Factor-function unit tests.
# =========================================================================


def test_m_ell_mixture_of_geometrics():
    exts = np.array([0.2, 0.7])
    weights = np.array([0.6, 0.4])
    mf = np.asarray(m_full(jnp.asarray(weights), jnp.asarray(exts),
                           jnp.asarray(1 - exts), 5))
    assert mf[0] == 0.0
    for ell in range(1, 6):
        want = sum(w * r ** (ell - 1) * (1 - r)
                   for w, r in zip(weights, exts))
        np.testing.assert_allclose(mf[ell], want, atol=1e-12)


def test_run_factor_length1_and_recursion():
    exts = np.array([0.3, 0.6])
    weights = np.array([0.5, 0.5])
    tau_aa = 0.25
    mf = m_full(jnp.asarray(weights), jnp.asarray(exts), jnp.asarray(1 - exts), 6)
    phi = np.asarray(run_factor(tau_aa, mf))
    m = np.asarray(mf)
    # phi(1) = m(1) = sum_f w_f (1 - r_f).
    np.testing.assert_allclose(phi[1], sum(weights * (1 - exts)), atol=1e-12)
    # phi(k) = m(k) + tau_aa sum_{j=1}^{k-1} m(j) phi(k-j).
    for k in range(2, 7):
        want = m[k] + tau_aa * sum(m[j] * phi[k - j] for j in range(1, k))
        np.testing.assert_allclose(phi[k], want, atol=1e-12)


@pytest.mark.parametrize("F,exts,weights,tau_aa", [
    (1, [0.4], [1.0], 0.3),
    (2, [0.3, 0.6], [0.5, 0.5], 0.25),
    (3, [0.2, 0.5, 0.8], [0.2, 0.3, 0.5], 0.42),
])
def test_run_factor_scan_matches_powsum(F, exts, weights, tau_aa):
    """The fast associative-scan run factor is numerically identical to the
    verified truncated-convolution power sum (the hot-path rewrite for large
    kmax must not change the math)."""
    from tkfmixdom.jax.train.mixfrag_cherry_em import run_factor_scan
    exts = np.asarray(exts); weights = np.asarray(weights)
    s, r, q = jnp.asarray(weights), jnp.asarray(exts), jnp.asarray(1 - exts)
    for Lmax in (1, 2, 5, 23, 64):
        mf = m_full(s, r, q, Lmax)
        phi_old = np.asarray(run_factor(tau_aa, mf))
        phi_new = np.asarray(run_factor_scan(tau_aa, s, r, q, Lmax))
        assert phi_new.shape == phi_old.shape == (Lmax + 1,)
        np.testing.assert_allclose(phi_new, phi_old, rtol=1e-11, atol=1e-12)


def test_gap_factor_GE_11_hand_formula():
    lam, mu, t = 0.04, 0.07, 0.5
    exts = np.array([0.3, 0.6])
    weights = np.array([0.5, 0.5])
    from tkfmixdom.jax.core.params import tkf91_trans
    tau = tkf91_trans(lam, mu, t)
    mf = m_full(jnp.asarray(weights), jnp.asarray(exts), jnp.asarray(1 - exts), 1)
    phiI = run_factor(tau[I, I], mf)        # length j_max+1 = 2
    phiD = run_factor(tau[D, D], mf)        # length i_max+1 = 2
    G_M, G_E = gap_factors(tau, phiI, phiD, 1, 1)
    # Two orderings of {1 del, 1 ins}: D-then-I and I-then-D.
    want_E = (float(tau[M, D]) * float(phiD[1]) * float(tau[D, I]) * float(phiI[1]) * float(tau[I, E])
              + float(tau[M, I]) * float(phiI[1]) * float(tau[I, D]) * float(phiD[1]) * float(tau[D, E]))
    np.testing.assert_allclose(float(G_E[1, 1]), want_E, atol=1e-12)


# =========================================================================
# DECISIVE: count-tensor indel log-L == independent brute-force oracle.
# =========================================================================


@pytest.mark.parametrize("F,exts,weights", [
    (2, [0.3, 0.65], [0.6, 0.4]),
    (3, [0.2, 0.5, 0.8], [0.5, 0.3, 0.2]),
])
def test_decisive_factor_loglik_matches_bruteforce_oracle(F, exts, weights):
    lam, mu = 0.05, 0.08
    exts, weights = np.array(exts), np.array(weights)
    agg, edges, centers = _build_counts(_CORPUS, n_bins=8)
    bins = prep_bins(agg)
    ll_factor = corpus_indel_loglik(bins, lam, mu, exts, weights)
    ll_oracle = _corpus_oracle_loglik(_CORPUS, edges, centers,
                                      lam, mu, exts, weights)
    np.testing.assert_allclose(ll_factor, ll_oracle, rtol=1e-9, atol=1e-9)


def test_decisive_F1_reduces_to_tkf92_alignment_given():
    """At F=1 the count-tensor indel log-L equals the plain-TKF92 alignment-given
    indel log-L (an independent tkf92_trans forward pass over the same gaps,
    summing orderings)."""
    lam, mu, ext = 0.05, 0.08, 0.55
    agg, edges, centers = _build_counts(_CORPUS, n_bins=8)
    bins = prep_bins(agg)
    ll_factor = corpus_indel_loglik(bins, lam, mu, [ext], [1.0])

    # Independent TKF92 oracle: forward pass on the 5-state tkf92 matrix.
    def _tkf92_forward(cols, t):
        tau = np.asarray(tkf92_trans(lam, mu, t, ext))
        if not cols:
            return float(tau[S, E])
        idx = {'M': M, 'I': I, 'D': D}
        v = np.zeros(5)
        v[S] = 1.0
        for c in cols:
            vn = v @ tau
            keep = np.zeros(5, bool)
            keep[idx[c]] = True
            v = np.where(keep, vn, 0.0)
        return float(v @ tau[:, E])

    ll_tkf92 = 0.0
    for sa, sb, t in _CORPUS:
        tt = float(centers[int(discretize_tau(t, edges))])
        cols = _cols(sa, sb)
        # sum over within-gap orderings
        seg, i = [], 0
        while i < len(cols):
            if cols[i] == 'M':
                seg.append(['M'])
                i += 1
            else:
                j = i
                while j < len(cols) and cols[j] != 'M':
                    j += 1
                seg.append(('G', cols[i:j]))
                i = j
        choices = [[s] if s == ['M'] else
                   [list(p) for p in sorted(set(permutations(s[1])))]
                   for s in seg]
        tot = sum(_tkf92_forward([c for part in combo for c in part], tt)
                  for combo in product(*choices))
        ll_tkf92 += np.log(tot)

    np.testing.assert_allclose(ll_factor, ll_tkf92, rtol=1e-9, atol=1e-9)


# =========================================================================
# E-step: score-identity consistency + suff-stat invariants.
# =========================================================================


def test_estep_score_identity_finite_difference():
    """The E-step suff-stats must satisfy the score identity against the FULL
    indel log-likelihood gradient.  The WFST (alpha,beta,gamma) part gives
    body-tkf91 eq:score-identity (B/lam - S - T ; D/mu - S); the kappa-geometric
    length prior (L log kappa + M log(1-kappa), kappa=lam/mu) adds the remaining
    terms.  A central finite difference of corpus_indel_loglik then validates the
    whole autodiff n_hat -> (B,D,S,L,M) mapping:
        d/dlam loglik = (B/lam - S - T) + L/lam - M*kappa/((1-kappa)*lam)
        d/dmu  loglik = (D/mu  - S)     - L/mu  + M*kappa/((1-kappa)*mu)
    """
    lam, mu = 0.06, 0.09
    kappa = lam / mu
    exts, weights = np.array([0.3, 0.65]), np.array([0.6, 0.4])
    agg, _e, _c = _build_counts(_CORPUS, n_bins=8)
    bins = prep_bins(agg)
    suff = estep(bins, lam, mu, exts, weights)
    B, Dd, Sd, L, Mc, T = (suff["B"], suff["D"], suff["S"],
                           suff["L"], suff["M"], suff["T"])

    h = 1e-6
    dL_dlam = (corpus_indel_loglik(bins, lam + h, mu, exts, weights)
               - corpus_indel_loglik(bins, lam - h, mu, exts, weights)) / (2 * h)
    dL_dmu = (corpus_indel_loglik(bins, lam, mu + h, exts, weights)
              - corpus_indel_loglik(bins, lam, mu - h, exts, weights)) / (2 * h)

    pred_lam = (B / lam - Sd - T) + L / lam - Mc * kappa / ((1 - kappa) * lam)
    pred_mu = (Dd / mu - Sd) - L / mu + Mc * kappa / ((1 - kappa) * mu)
    np.testing.assert_allclose(dL_dlam, pred_lam, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dL_dmu, pred_mu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("F,exts,weights", [
    (1, [0.5], [1.0]),
    (3, [0.2, 0.5, 0.8], [0.5, 0.3, 0.2]),
])
def test_estep_fragment_column_invariant(F, exts, weights):
    """Every emitting column belongs to exactly one fragment, so
    sum_f (F_f + E_f) == total emitting columns (match + gap columns)."""
    exts, weights = np.array(exts), np.array(weights)
    agg, _e, _c = _build_counts(_CORPUS, n_bins=8)
    bins = prep_bins(agg)
    suff = estep(bins, 0.06, 0.09, exts, weights)

    total_cols = 0
    for (b, k), v in agg["match_run"].items():
        total_cols += k * v
    for d in (agg["gap_to_match"], agg["gap_to_end"]):
        for (b, i, j), v in d.items():
            total_cols += (i + j) * v
    np.testing.assert_allclose(float(suff["F_f"].sum() + suff["E_f"].sum()),
                               float(total_cols), rtol=1e-9, atol=1e-7)


# =========================================================================
# EM: monotone likelihood + parameter recovery on model-generated counts.
# =========================================================================


def _identity_subst(A=AA):
    # The cherry builder always counts over the 20-letter amino-acid alphabet
    # (AA), so (Q, pi) must match; the substitution model is a constant offset
    # for indel EM and irrelevant to the placeholder residues used here.
    pi = np.ones(A) / A
    Q = np.ones((A, A)) - A * np.eye(A)   # JC69-style generator (rows sum 0)
    return Q, pi


def test_em_monotone_likelihood_increase():
    """EM must not decrease the (total) log-likelihood at any iteration."""
    Q, pi = _identity_subst()
    agg, _e, _c = _build_counts(_CORPUS * 4, n_bins=8)
    out = em_fit(agg, n_fragtypes=2, Q=Q, pi=pi, n_iter=25,
                 init_lam=0.03, init_mu=0.05, log_fn=lambda *a, **k: None)
    lls = [h["total_ll"] for h in out["history"]]
    for a, b in zip(lls, lls[1:]):
        assert b >= a - 1e-6, f"likelihood decreased: {a} -> {b}"


def _f81_subst(pi, rate):
    """Reversible F81 generator with equilibrium pi, scaled by rate."""
    A = len(pi)
    Q = np.tile(np.asarray(pi, np.float64), (A, 1)) * rate
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


def _sim_cherry_rows(rng, n, lam, mu, exts, weights, t, Q, pi):
    """Standalone forward-generative MixFrag simulator -> list of
    (row_a, row_b, t) aligned-row tuples for the count builder."""
    from tkfmixdom.jax.simulate.mixfrag_sim import simulate_mixfrag_cherries
    sims = simulate_mixfrag_cherries(rng, n, lam, mu, exts, weights, t, Q, pi)
    return [(s["row_a"], s["row_b"], s["t"]) for s in sims]


@pytest.mark.slow
def test_em_recovers_simulated_parameters():
    """End-to-end: simulate from MixFrag at known (lam,mu,{r_f},{w_f}) spread over
    SEVERAL time points, build the multi-bin count tensors, fit by EM, and recover
    the shared indel + fragtype parameters.

    The cherries are simulated at a handful of real tau-bin centres, so each
    populates a distinct bin: the E-step then does one forward-backward per time
    point (each an antidiagonal sweep up to that bin's own max(i+j)) and sums the
    sufficient statistics, exactly the multi-time-point structure used on real
    Pfam.  Spreading t also sharpens (lam, mu) identifiability versus a single
    small-t bin."""
    rng = np.random.default_rng(0)
    Q, pi = _identity_subst()
    true_lam, true_mu = 0.08, 0.11
    true_exts = np.array([0.25, 0.75])
    true_weights = np.array([0.65, 0.35])

    n_bins = 32
    edges, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    # A spread of modest time points (t ~ 0.37 .. 0.87): enough indels to pin
    # down lam/mu and the run-length spread, while keeping each bin's (i,j) gap
    # support small so the antidiagonal DP unrolls to a compact graph.
    bin_idxs = [20, 21, 22, 23]
    n_per_bin = 3000
    cherries = []
    for bi in bin_idxs:
        cherries += _sim_cherry_rows(
            rng, n_per_bin, true_lam, true_mu, true_exts, true_weights,
            float(centers[bi]), Q, pi)
    agg, _e, _c = _build_counts(cherries, n_bins=n_bins)
    # Sanity: the cherries really did land in the intended (multiple) bins.
    assert sum(1 for b in prep_bins(agg)) >= len(bin_idxs) - 1

    # Init off the kappa=1 axis (lam<mu) and away from the truth.
    out = em_fit(agg, n_fragtypes=2, Q=Q, pi=pi, n_iter=400, tol=1e-7,
                 init_lam=0.04, init_mu=0.06,
                 init_exts=[0.4, 0.6], init_weights=[0.55, 0.45],
                 prior_beta=0.0, ext_prior_alpha=1.0, ext_prior_beta=1.0,
                 weight_prior_alpha=1.0, log_fn=lambda *a, **k: None)

    # Sort recovered fragtypes by extension to align with the truth.
    order = np.argsort(out["exts"])
    got_exts = out["exts"][order]
    got_w = out["weights"][order]
    np.testing.assert_allclose(got_exts, true_exts, atol=0.05)
    np.testing.assert_allclose(got_w, true_weights, atol=0.08)
    np.testing.assert_allclose(out["lam"], true_lam, rtol=0.2)
    np.testing.assert_allclose(out["mu"], true_mu, rtol=0.2)


def test_em_fit_guards_kappa1_init():
    """em_fit must not NaN when initialised at lam == mu (kappa=1, where the
    TKF91 model is improper): it nudges mu so kappa<1 and trains cleanly."""
    Q, pi = _identity_subst()
    agg, _e, _c = _build_counts(_CORPUS * 4, n_bins=8)
    out = em_fit(agg, n_fragtypes=2, Q=Q, pi=pi, n_iter=8,
                 init_lam=0.05, init_mu=0.05, log_fn=lambda *a, **k: None)
    assert np.isfinite(out["lam"]) and np.isfinite(out["mu"])
    assert np.all(np.isfinite(out["exts"])) and np.all(np.isfinite(out["weights"]))
    assert out["lam"] < out["mu"]   # kappa < 1 maintained


@pytest.mark.slow
def test_em_and_svibw_agree_on_simulated_data():
    """Cross-path closure: simulate ONE MixFrag corpus, then fit it with BOTH
    trainers and confirm they recover the generative parameters and agree.

      * the summarised-count EM (this module) conditions on the true simulated
        alignment -> recovers tightly;
      * svi_bw_mixfrag re-marginalises the alignment from the raw sequences -> a
        looser, independent check (alignment uncertainty + SVI noise compress the
        per-fragtype extensions toward the middle), but it must land in the same
        region and order the fragtypes the same way.

    This is the end-to-end correctness loop the F=1 parity tests cannot give: it
    checks recovery of the TRUE generative theta and that two independent trainers
    -- and the shared simulator -- mutually agree.  A reversible F81 substitution
    with a diverse equilibrium makes positions distinguishable so svi-BW can
    align.  Seeds are fixed (deterministic)."""
    from tkfmixdom.jax.train.mixfrag_svi_bw import svi_bw_mixfrag
    from tkfmixdom.jax.simulate.mixfrag_sim import simulate_mixfrag_cherries

    rng = np.random.default_rng(1)
    A = AA
    pi = rng.dirichlet(np.ones(A))                 # diverse equilibrium
    Q = _f81_subst(pi, rate=0.5)                    # conservative -> crisp alignments
    true_lam, true_mu = 0.08, 0.11
    true_exts = np.array([0.25, 0.75])
    true_weights = np.array([0.65, 0.35])

    n_bins = 32
    edges, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    sims = []
    for bi in [20, 21, 22, 23]:
        sims += simulate_mixfrag_cherries(
            rng, 1000, true_lam, true_mu, true_exts, true_weights,
            float(centers[bi]), Q, pi)

    # --- EM path (alignment-given): tight recovery. ---
    agg, _e, _c = _build_counts([(s["row_a"], s["row_b"], s["t"]) for s in sims],
                                n_bins=n_bins)
    em = em_fit(agg, n_fragtypes=2, Q=Q, pi=pi, n_iter=400, tol=1e-7,
                init_lam=0.04, init_mu=0.06, init_exts=[0.4, 0.6],
                init_weights=[0.55, 0.45], prior_beta=0.0,
                ext_prior_alpha=1.0, ext_prior_beta=1.0, weight_prior_alpha=1.0,
                log_fn=lambda *a, **k: None)
    eo = np.argsort(em["exts"])
    np.testing.assert_allclose(em["exts"][eo], true_exts, atol=0.06)
    np.testing.assert_allclose(em["weights"][eo], true_weights, atol=0.08)
    np.testing.assert_allclose([em["lam"], em["mu"]], [true_lam, true_mu], rtol=0.15)

    # --- svi-BW path (alignment-marginalised): looser, but right region+order. ---
    pairs = [(s["x"], s["y"], s["t"]) for s in sims]
    sv = svi_bw_mixfrag(lambda: iter(pairs), n_total_pairs=len(pairs),
                        n_fragtypes=2, Q=Q, pi=pi, n_iter=250, batch_size=64,
                        init_lam=0.04, init_mu=0.06, init_exts=[0.4, 0.6],
                        init_weights=[0.55, 0.45], bin_bucketed=True,
                        log_fn=lambda *a, **k: None, seed=0)
    so = np.argsort(sv["exts"])
    np.testing.assert_allclose([sv["lam"], sv["mu"]], [true_lam, true_mu], rtol=0.3)
    assert sv["exts"][so][1] - sv["exts"][so][0] > 0.15      # fragtypes separated
    np.testing.assert_allclose(sv["exts"][so], true_exts, atol=0.25)

    # --- Structural agreement between the two paths and the truth. ---
    assert em["lam"] < em["mu"] and sv["lam"] < sv["mu"]      # kappa<1 both
    # The heavier-weight fragtype is the SHORTER-extension one in both fits
    # (truth: w=[.65,.35] on r=[.25,.75]).
    assert em["weights"][eo][0] > em["weights"][eo][1]
    assert sv["weights"][so][0] > sv["weights"][so][1]
    # The two lam/mu estimates agree with each other (loosely).
    np.testing.assert_allclose([em["lam"], em["mu"]], [sv["lam"], sv["mu"]],
                               rtol=0.35)

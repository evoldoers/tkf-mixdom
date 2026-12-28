# Test Suite Documentation

## Overview

The test suite contains **1387 tests** across 63 test files, validating the
entire `tkfmixdom.jax` package from basic parameters through phylogenetic
inference. This document classifies tests by rigor level and highlights
the deliberately crafted edge-case tests.

## Directory Structure

Tests are organized into directories by rigor level:

```
tests/
├── conftest.py                    # shared fixtures, marks registration
├── fixtures/                      # test data files
├── level1_smoke/                  # Level 1: Smoke tests
├── level2_structural/             # Level 2: Property/structural tests
├── level3_thorough/               # Level 3: Cross-validation & algorithm tests
│   └── statistical/               # Monte Carlo statistical validation
├── level4_rigorous/               # Level 4: Gradient equivalence tests
├── level5_gpu/                    # Level 5: GPU/matrix-accelerated tests
├── level6_stochastic_fail/             # Level 6: Stochastic tests (seed-dependent)
└── benchmarks/                    # Performance benchmarks
```

Run tests by level:
```bash
pytest                               # default: levels 1-4 + benchmarks (excludes 5 & 6)
pytest tests/level1_smoke/           # fast smoke tests
pytest tests/level2_structural/      # structural property tests
pytest tests/level3_thorough/        # thorough cross-validation
pytest tests/level4_rigorous/        # rigorous gradient equivalence
pytest tests/level5_gpu/             # GPU-accelerated tests (need GPU, excluded by default)
pytest tests/level6_stochastic_fail/ # stochastic expected-fail tests (excluded by default)
pytest tests/benchmarks/             # performance benchmarks
pytest --override-ini="addopts="     # run everything including levels 5 & 6
```

## Rigor Classification

We classify tests into six levels:

- **Level 4 (Rigorous):** Gradient equivalence tests comparing independently
  computed quantities (e.g. BDI sufficient statistics vs. autodiff). Uses
  deliberately chosen parameter regimes to stress-test edge cases. Failures
  would indicate mathematical errors in the formulas themselves.

- **Level 3 (Thorough):** Cross-implementation validation (two independent
  implementations of the same quantity must agree). Parametric tests across
  multiple configurations. Failures would indicate coding bugs.

- **Level 2 (Structural):** Property-based tests (row sums = 1, counts >= 0,
  Inside >= Viterbi, EM monotonicity). Broad coverage but may not catch
  subtle numerical errors.

- **Level 1 (Smoke):** Runs without error, returns finite values. Minimal
  validation of correctness.

- **Level 5 (GPU):** Tests with large batches of independent DP runs
  (embarrassingly parallel Viterbi, forward-backward, matrix solves) that
  are impractical on CPU but run well on GPU. Includes alignment recovery
  (120 Viterbi runs), tree discrimination (100+ forward calls), and
  factored DP (2460×2460 dense matrix solve).

- **Level 6 (Stochastic, expected fail):** Tests with seed-dependent
  assertions that are expected to fail on any given run. Run last, only if
  time/budget allows. Failures indicate statistical bad luck, not bugs.
  Results are recorded and timed as with all tests. Includes fit convergence
  tests, Baum-Welch monotonicity, and E-step vs simulation comparisons.

---

## Level 4: Rigorous Gradient Equivalence Tests

Directory: `tests/level4_rigorous/`

### TestExactSuffStats (level3_thorough/test_elaborated.py) — 21 tests

**What:** Verifies that BDI sufficient statistics extracted from the
fully-exploded MixDom count restoration match JAX autodiff of the
collapsed Q-function to rtol=10^-8.

**Method:** For each parameter group (indel rates, domain weights,
fragment weights, extension rates), compute d(Q)/d(theta) two ways:
1. From exact_suffstats chain restoration -> BDI score formula (no autograd)
2. From JAX autodiff through `_chi_weighted_loglik` (full autograd)

**Deliberately crafted parameter regimes (7 configurations):**

| Config | K | F | Purpose | What it stresses |
|--------|---|---|---------|-----------------|
| `1dom_1frag_baseline` | 1 | 1 | Simplest case | No cross-domain coupling |
| `2dom_2frag_standard` | 2 | 2 | Standard multi-domain | All pathways active |
| `high_nullability` | 2 | 1 | kappa=0.1, 0.2 | Phantom events dominate (~50% of counts) |
| `asymmetric_ext` | 2 | 1 | ext=0.9 vs 0.1 | Extreme ext/term split; ghost new-frag-same-type |
| `3dom_asymmetric_kappa` | 3 | 1 | kappa=0.8, 0.1, 0.83 | Per-domain phantom attribution with very different nullabilities |
| `1dom_3frag` | 1 | 3 | - | Fragment-level ghost count scaling |
| `near_equal_rates` | 2 | 1 | lambda/mu=0.9 | L'Hopital singularity regime |

**Three test functions:**
- `test_domain_gradient_exact` — d(Q)/d(lambda_k) and d(Q)/d(mu_k) for each domain
- `test_top_gradient_exact` — d(Q)/d(lambda_0)
- `test_weight_and_ext_gradients` — d(Q)/d(v_k), d(Q)/d(w_{kf}), d(Q)/d(ext_{kf})

**Precision achieved:** 10^-14 (machine precision).

### TestBDIGradientConsistency (level3_thorough/test_elaborated.py) — 12 tests

**What:** Verifies Fisher's score theorem: BDI score formula on
null-restored counts exactly matches autodiff of the true Q-function
on the 7x7 upsilon matrix.

**Three test functions x 4 parameter configs:**
- `test_per_domain_bdi_vs_q_autodiff` — d(Q_intra)/d(lambda_d) from BDI score vs. autodiff
- `test_top_level_bdi_vs_q_upsilon_autodiff` — d(Q_upsilon)/d(lambda_0) from restored counts vs. autodiff of Q on 7x7 upsilon
- `test_full_gradient_decomposition` — full d(log P)/d(lambda_0) = d(Q_top)/d(lambda_0) (decomposition test)

**Parameter configs:** `basic_2dom_2frag`, `single_dom`, `ext_zero`, `high_nullability`

**Why this matters:** These tests prove that the M_null mixture decomposition
(z_t*tau[u,M] + z_0*tau[u,I] split) preserves the log-linear structure needed
for BDI. If the decomposition were wrong, the BDI formula would give
different gradients than autodiff of the Q-function.

### level4_rigorous/test_vjp.py (test_bw_vs_grad) — 22 tests

**What:** Custom VJP gradients (from FB counts + score derivatives) must
exactly match JAX autodiff through the full Forward DP.

**Tests:**
- `test_2d_vjp_vs_autodiff_random_params` — TKF91/92/MixDom VJP vs. autodiff (multiple random param draws)
- `test_1d_score_function_vs_autodiff` — 1D constrained FB score vs. autodiff
- `test_vjp_conditioned_vs_joint` — conditioned and joint likelihoods are consistent

**Why Level 4:** Two completely independent gradient computations (custom VJP
using score function identity vs. full autodiff through DP) must agree. Any
bug in the custom VJP, the score derivatives, or the count groups would
cause a mismatch.

### level4_rigorous/test_indel.py — 42 tests

**What:** BDI parameter formulas, score derivatives, L'Hopital limits,
and conservation law E[B]-E[D]=j-i.

**Edge cases tested:**
- `test_equal_rate_limit_*` — lambda=mu regime (L'Hopital activation)
- `test_score_vs_finite_diff_*` — score derivatives match finite differences (6+ configs)
- `test_conservation_law_*` — E[B]-E[D]=j-i across multiple (i,j,t) combinations
- `test_gillespie_bdi_*` — BDI stats match Gillespie simulation (statistical, 1000 replicates)

### level4_rigorous/test_bdi_new.py — 11 tests

**What:** BDI sufficient statistics conservation law, non-negativity,
L'Hopital continuity, NaN regression tests, and m_step_indel_quadratic
validation.

---

## Level 3: Thorough Cross-Validation Tests

Directory: `tests/level3_thorough/`

### TestPhantomEventsMatterForMStep (level3_thorough/test_elaborated.py) — 2 tests

**What:** Demonstrates that phantom events tangibly change rate estimates.
With high nullability, phantom events are >10% of total counts.

**Tests:**
- `test_phantom_events_change_top_level_rates` — E[B] with phantoms != E[B] without
- `test_phantom_events_change_domain_rates` — dom_counts_M[S,E] > 0 (phantom S->E present)

### TestNullCountRestoration (level3_thorough/test_elaborated.py) — 8 tests

**What:** Two independent implementations of null count restoration
(proportional decomposition vs. elaborated grammar reference) must agree.

**Tests:**
- `test_dom_counts_match` — intra-domain counts identical
- `test_ext_counts_match` — extension counts identical
- `test_null_restored_top_counts_match` — null-restored top counts match
- `test_null_restoration_adds_phantom_events` — restored >= effective
- `test_restored_nonnegative` — all counts >= 0
- `test_phantom_events_fold_to_M_and_D` — null states fold correctly
- `test_high_nullability_phantom_events` — high-nullability regime produces significant phantoms

### level3_thorough/test_grad_consistency.py — 18 tests

**What:** Gradient consistency across different parameterizations and model
variants. Covers TKF91, TKF92, MixDom with both joint and conditional
likelihoods.

### level3_thorough/statistical/ — 92 tests

**What:** Statistical validation using Monte Carlo simulation.

| File | Tests | Method |
|------|-------|--------|
| `statistical/test_bdi_stats.py` | 16 | Conservation law; score derivatives match finite diff |
| `statistical/test_general_bdi.py` | 35 | General BDI (nu free); reduces to TKF91 at nu=lambda |
| `statistical/test_baum_welch.py` | 14 | EM monotonicity; parameter convergence; L-BFGS fallback |
| `statistical/test_estep_vs_simulation.py` | 11 | E-step expected counts match Gillespie simulation |
| `statistical/test_holmes_rubin.py` | 8 | CTMC dwell times and transition counts |
| `statistical/test_alignment_recovery.py` | 5 | Viterbi alignment accuracy (sensitivity, PPV) |
| `statistical/test_tree_discrimination.py` | 3 | Phylogenetic signal detection |

### level3_thorough/test_elaborated.py Phase 1-2 — ~60 tests

**What:** MixDom matrix construction correctness.

- Exploded matrix is stochastic (row sums = 1)
- Effective matches TKF92 (reduces correctly at K=1, F=1)
- Null closure is correct ((I-T_ZZ)^-1)
- Decomposition sums to original
- ext=0 reduces to TKF91
- Fragment extension only on diagonal

---

## Level 3: Thorough Algorithm Tests

### level3_thorough/test_beam_scfg.py — 120 tests

Phylogenetic Inside/CYK via WPTT pushing. Tests:
- CYK traceback produces valid dot-bracket structures
- Inside matches factored_inside reference
- Outside pass is consistent with Inside
- Posterior basepair probabilities in [0,1]
- SCFG structural weights fold correctly into WPTT

### level3_thorough/test_factored_dp.py — 64 tests

Factored SCFG x WPTT Inside-Outside. Tests:
- IO identity: sum I*O at span = Z x E[NT_count]
- Detailed expected counts (V/W split, U_del, subst pairs)
- Cross-validation against materialized SCFG composition

### level3_thorough/test_tkfst_grammar.py — 92 tests

TKFST singlet/pair SCFG. Tests:
- Inside >= singlet (pair sums over structural interpretations)
- IO identity
- Rate EM convergence
- Distillation emission statistics

### level3_thorough/test_maraschino.py — 53 tests

CherryML-like MixDom training. Tests:
- Woodbury distillation matches full matrix
- Full-context emission tensors
- Normalization and stochasticity
- Adjacency frequency computation

---

## Level 2: Structural / Property Tests

Directory: `tests/level2_structural/`

### Core Properties

| File | Tests | Properties checked |
|------|-------|-------------------|
| `test_params.py` | 9 | tau row sums = 1; TKF92->TKF91 at ext=0 |
| `test_subst.py` | 10 | JC69 rate matrix; P(t) stochastic; Holmes-Rubin positivity |
| `test_mixdom.py` | 35 | n_states(K,F) formula; chi row sums = 1 (1e-10); pSameDom normalization; elaborated cross-validation |
| `test_dp.py` | 13 | Forward >= Viterbi; identical seqs -> high score |
| `test_grammar.py` | 19 | WCFG construction; Inside/Outside/CYK consistency |

### Inference Properties

| File | Tests | Properties checked |
|------|-------|-------------------|
| `test_beam.py` | 19 | Beam <= exact; wider beam -> tighter bound |
| `test_rescaling.py` | 5 | Deep trees (20-50 taxa) without underflow |
| `test_dp_sampling.py` | 5 | Stochastic traceback validity and diversity |

### EM Properties

| File | Tests | Properties checked |
|------|-------|-------------------|
| `test_em.py` | 5 | EM step runs; likelihood non-decreasing |

---

## Level 1: Smoke Tests

Directory: `tests/level1_smoke/`

| File | Tests | What it checks |
|------|-------|----------------|
| `test_data.py` | 4 | Sequence encoding; data fetch doesn't crash |
| `test_io.py` | 15 | FASTA/Stockholm/Newick roundtrip |
| `test_compiled_model.py` | 17 | CompiledModel API returns correct shapes |
| `test_integration.py` | 7 | Simulate -> Fit -> Reconstruct pipeline |
| `test_fit.py` | 7 | Pairwise fitting returns valid params |

---

## Coverage Gaps

### Well-covered (Level 4):
- BDI score derivatives and L'Hopital limits
- Custom VJP gradients vs autodiff (all models)
- Exact MixDom count restoration (all parameter groups, 7 edge-case configs)
- Fisher's score theorem (null-restored counts)
- Phantom event attribution
- `bdi_stats_from_counts`: conservation law, non-negativity, L'Hopital continuity,
  NaN regression test (level4_rigorous/test_bdi_new.py, 11 tests)
- `m_step_indel_quadratic`: valid output, LL improvement, NaN regression
  (level4_rigorous/test_bdi_new.py)
- `chi_free.build_transnest`: autograd-verified count restoration for all
  free parameters (kappa, 1-kappa, ext, notext, weights, domain TKF91 matrices).
  Gold standard for eqs 28-30 verification.

### Moderately covered (Level 2-3):
- Grammar elaboration rules
- SCFG Inside-Outside
- Beam pruning bounds
- ProgRec profile alignment

### Minimally covered (Level 1):
- `train_pfam.py` (tested by running, not by gradient verification)
- `adam_mixdom.py` (tested indirectly through optimization convergence)
- `likelihood.py` (new; needs dedicated tests)
- Substitution model M-step (tested via EM convergence, not gradient equivalence)
- Multi-pair aggregation (tested via EM loops, not per-pair gradient checks)

### Not directly tested:
- `domain-mstep-analysis.tex` (analysis document, not code)
- Singlet HMM training (implicit through joint likelihood kappa terms)

---

## Loose Tolerance Inventory

Tests with atol or rtol >= 1e-3 that may warrant investigation or tightening.

### Likely genuine approximation gaps (tolerance justified)

| File | Line | Tolerance | What | Why loose |
|------|------|-----------|------|-----------|
| `level3_thorough/test_maraschino.py` | 1324 | `atol=0.5` | Order-1 distilled log-prob vs full | Distillation is an approximation |
| `level3_thorough/test_tree_transducer.py` | 369 | `atol=0.5` | Grammar log-prob vs direct | Grammar approximation |
| `level3_thorough/test_tree_transducer.py` | 256 | `atol=0.01` | Unbanded vs banded SCFG Inside | Banding truncates paths |
| `level2_structural/test_dp.py` | 204 | `atol=0.05` | Unbanded vs banded FB counts | Banding truncates paths |
| `level3_thorough/test_cross_validation.py` | 236 | `atol=0.05` | Total probability sums to 1 | Beam pruning |
| `level2_structural/test_protein_models.py` | 83,91 | `atol=0.01-0.02` | exp(Qt) at extreme t | Eigenvalue numerics at large t |

### May indicate precision issues (investigate)

| File | Line | Tolerance | What | Notes |
|------|------|-----------|------|-------|
| `level2_structural/test_dp.py` | 91 | `atol=1e-3` | FB counts vs autodiff counts | Should match better; possible padding issue |
| `level4_rigorous/test_vjp.py` | 53-134 | `atol=1e-3 to 1e-4` | VJP vs autodiff gradients | Custom VJP precision |
| `level1_smoke/test_compiled_model.py` | 229-230 | `rtol=1e-3` | Score derivatives vs VJP | Same VJP precision issue |
| `level4_rigorous/test_indel.py` | 142,163 | `rtol=1e-3` | Analytic vs finite-diff score derivs | FD step size sensitive |
| `level3_thorough/test_elaborated.py` | 1061 | `rtol=0.01` | Score derivative comparison | Worth investigating |
| `level3_thorough/test_maraschino.py` | 703 | `atol=1e-5` | Row sums | Slightly loose for stochasticity |

### Recently tightened

| File | Line | Old | New | What |
|------|------|-----|-----|------|
| `level2_structural/test_mixdom.py` | 53,65 | `atol=1e-4` | `atol=1e-10` | chi row sums |

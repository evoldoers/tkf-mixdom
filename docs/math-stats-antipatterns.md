# Recurring math/stats anti-patterns

This is the categorized list of math/stats errors found on this project,
referenced by `rigor-auditor.md`. The user considers ALL of these to
be errors, not "known limitations" or "acceptable approximations".

## Category A: Marginalizing/averaging over latent variables

Collapsing a structured (per-domain, per-fragment, per-class) quantity
to a scalar or lower-dimensional approximation.

- `effective_ext_rate`: collapsed F×F ext matrix to scalar.
- Emission ignoring classdist: used `fels(j, d)` instead of
  `Σ_c classdist_{d, g, c} · U(j, c)`.
- Root reconstruction using domain posteriors instead of per-class
  posteriors.
- Class posterior without per-fragment emission normalization (E
  differs across fragment states).

## Category B: Using approximate/distilled models where exact is needed

- Simulating from distilled WFSTs instead of the exact generative
  model.
- Using `effective_pair_hmm` (emission-marginalized) where full order-1
  context is needed.

## Category C: Double-counting or conflating independent processes

- Fragment count: `geometric(κ_d)` AND extension matrix termination
  applied simultaneously.
- Domain frequency test: counting positions (which conflates domain
  type with fragment length) instead of domains.

## Category D: Biasing distributions via rejection or conditioning

- Rejection sampling in `simulate_root_mixdom2`: distorts the geometric
  length distribution.
- Conditioning simulation on `target_length` when not necessary.

## Category E: Using wrong level of hierarchy

- Per-branch fragment extension when it should be per-column
  (column-level vs per-branch TKF92).
- Using halved pairwise distance instead of actual tree distance.

## Category F: Tautological tests — pinning autograd against the same broken formula

A test that verifies a numeric output by RECOMPUTING the same formula
(or a slightly different but equivalently broken one) cannot detect
errors in the production code. Caught 2026-04-29 in the Phase 5
`chi_q_from_bdi` audit: production used `top_5x5[S_idx, :].sum()` for
the BDI `L` stat (wrong); the test "expected" used the same
`ss['top_5x5'][S_idx, :].sum()` formula, so autograd matched the
analytic and the test passed despite both being wrong.

The right pattern: tests should cross **two independent derivation
paths**. For the chi Q-function, the canonical second path is the
closed-form M-step (`m_step_indel_quadratic`), which is derived by
setting `∇Q = 0`. So the regression test
`test_grad_zero_at_m_step_solution` computes `(B, D, S, L, M, T)` from
the suff stats, calls the M-step solver to get `(λ*, μ*)`, and verifies
`∇Q(λ*, μ*) ≈ 0` to ~1e-6. This breaks the tautology because the M-step
solver is independent code.

When auditing tests near math-heavy functions:
- Check whether the test's `expected` value is derived from the same
  ingredients as the production code, or from an INDEPENDENT path
  (closed-form solver, FB autograd reference, alternative algorithm).
- If only one derivation path exists, the test pins consistency, not
  correctness.

## How to apply

When reviewing new code, check EVERY computation for these patterns.
The user considers ALL of these to be errors, not "known limitations"
or "acceptable approximations".

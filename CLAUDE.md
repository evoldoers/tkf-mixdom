# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repository.

## What this repository is

The TKF-MixDom library: JAX, Rust and (eventually) WebGPU implementations of
the TKF family of sequence-evolution models, with the white paper that
specifies them.

- **`tex/tkf-mixdom-whitepaper.tex`** — **The TKF-MixDom White Paper**, the
  technical reference, built by `tex/build.sh` (216 pages, clean: no undefined
  refs, no duplicate labels, no undefined citations). Every fragment in `tex/`
  belongs to it. When anything here says "the white paper", it means this.
  There is one document in `tex/` and one name for it.

Experiments, benchmark drivers, result files and the manuscripts live in a
separate private repository and are not here. The library and its tests do not
need them: the dependency runs one way, from the experiments to the library,
and nothing in `python/tkfmixdom/` imports anything outside it. Two tests that
did need the experiment tree moved there with it.

## Build

```
# The TKF-MixDom White Paper
cd tex && ./build.sh

# Nothing else in tex/ is buildable on its own: the fragments there open at
# \section level with no preamble, and the white paper is what inputs them.

# Python tests
cd python && python -m pytest tests/

# Rust
cd rust && cargo test --all && cargo clippy --all-targets -- -D warnings
```

## Structure

- `python/tkfmixdom/` — the library; see the module map below
- `python/tests/` — six levels; `tests/TESTING.md` explains them
- `python/tutorials/` — two runnable worked examples, executed by
  `tests/level3_thorough/test_tutorials.py`
- `python/checks/` — numpy-only checks of white-paper propositions, with no
  repo imports. `linear_space_em_check.py` is cited by name in
  `tex/linear-space-em.tex`, so it has to stay reachable at that path
- `python/params/best/` — the two reference indel fits, quoted in the README
- `rust/` — the Rust port; `rust/README.md` has the detail
- `docs/` — engineering notes the code cites by path. Read
  `docs/math-stats-antipatterns.md` and `docs/per-pair-t-recidivism.md`
  before touching any sufficient-statistic or likelihood code
- `tex/` — the white paper and its fragments; `tex/README.md` says what it
  covers. `tex/preamble-shared.tex` is the shared preamble, which the white
  paper replicates inline rather than inputting; keep the two in step
- `tex/holmes2005/` — a self-contained proof note with its sympy checks

## Trained indel parameters (Pfam v1 train split)

Reference TKF92 and MixFrag(F=2) indel parameters, fit by the summarised-count
cherry EM (`python/tkfmixdom/scripts/train_mixfrag_cherry_em.py`) on the Pfam
v1 train split (19,660 usable families, 361,930 cherries; LG08 substitution
held fixed, indel and fragtype parameters fit). Committed under
`python/params/best/` as `.npz` plus a sibling `.json` with the EM history:

- `cem_tkf92_pfamTrain.npz` — **TKF92** (MixFrag F=1): λ=0.0311, μ=0.0317
  (κ=0.980), r=0.674.
- `cem_mixfrag_F2_pfamTrain.npz` — **MixFrag F=2**: λ=0.0339, μ=0.0347
  (κ=0.978), exts=[0.414, 0.860], weights=[0.701, 0.299]. TKF92's single
  fragment extension splits into a short-fragment type (r≈0.41, 70%) and a
  long-fragment type (r≈0.86, 30%).

Because F=1 reduces **exactly** to TKF92, both are fit by the identical EM and
priors on identical count tensors, so the comparison is matched. F=2 improves
held-out validation log-likelihood (2,161 families) by ≈ +9,900 (−23.051M
against −23.061M for TKF92), well beyond the two-extra-parameter penalty, so
the fragment mixture is justified.

## Which MixDom fit to use: alignment vs visualization

Two different goals, two different models, and the trade-offs do not
coincide.

- **Alignment: `mixdom_d2f1.npz`.** This is what paper 1 releases and
  recommends. Accuracy plateaus at two domain types, and among the
  configurations on that plateau d2f1 is the cheapest and is best or
  tied on every benchmark, so a tie goes to the cheapest model
  (`mbe_paper1.tex`, Results; `rel/mixdom/README.md`). More domain
  types raise held-out likelihood but not alignment accuracy.
- **Visualization: `mixdom_d5f1.npz`.** For colouring structures and
  alignments by imputed rate, the richest model is the one to use: it
  has the best held-out likelihood of the dNf1 series and the widest
  range of within-domain rates (0.0012 to 0.3015 against d2f1's 0.0058
  to 0.1767, summing each domain type's insertion and deletion rate), so
  the posterior resolves more than two regimes. Nothing about alignment
  accuracy applies to this use. Across the series the ranges are 0.0058
  to 0.1767 (d2f1), 0.0015 to 0.2128 (d3f1), 0.0021 to 0.1642 (d4f1) and
  0.0012 to 0.3015 (d5f1): the span is not monotone in the number of
  domain types, and d4f1's is narrower than d2f1's at the top end.

Do not carry the d2f1 recommendation into visualization work, or the
d5f1 choice into alignment benchmarks.

**Four of the series ship inside the package** as inference-only cards
(`tkfmixdom/models/{d2f1,d3f1,d4f1,d5f1}.npz`, 70 KB in all), so
`tkf models list` and `--model d3f1` need no download. Their held-out
log-likelihoods per sequence pair, path-conditioned, transcribed from the
`results/paper1-mixdom-2026-12-23` release table into
`tkfmixdom/cli/models.py` and pinned by a test: val/test are -719.84 /
-727.34 (d2f1), -718.02 / -726.42 (d3f1), -716.64 / -725.57 (d4f1),
-716.52 / -725.57 (d5f1). Monotone in N on both splits; d4f1 and d5f1 tie
on test. **The `best_val_ll` field inside these checkpoints is `-inf` with
zero pairs** (val tracking was never populated in those runs), so it is not
the source for any held-out claim: the release table is.

The rate ranges above were corrected on 2026-12-28. They previously read
0.0012 to 0.2792 and 0.0058 to 0.1690, which do not reproduce from the
released checkpoints: the minima matched but both maxima were low. The
figures now quoted are computed from the committed cards by summing each
domain type's insertion and deletion rate, which is the reading the minima
already agreed with.
- `distill/` — distillation: `hmm.py` (HMM→order-1), `scfg.py` (SCFG→order-1), `wptt.py`
- `tree/` — phylogenetic algorithms: composition, intersection, progressive alignment, ancestral reconstruction
- `simulate/` — plain TKF91/TKF92 sequence simulation and MSA generation (`evolve.py`, `pair_hmm.py`, `msa.py`, `simulate.py`). The old MixDom branch-evolution simulator (`mixdom_sim.py`, `tree_sim.py`, `wfst_sim.py`) was removed in April 2026: its spec (inter-fragment Markov) diverged from the corrected MixDom2 spec (intra-fragment fragchar Markov). A fully-labeled MixDom2 simulator matching the corrected spec can be rebuilt; do not resurrect the old files.
- `util/` — I/O, data loading, timing, MSA-benchmark scoring (`msa_benchmark.py: parse_fasta, sp_tc_score`)
  - `training_alignment.py` is the one place that says how a training reader takes an alignment: a lower-case letter is a residue, `-` and `.` are gaps, and a row holding anything else is refused: before pairs are chosen, or, in the two builders that take their cherries from a tree, together with its cherry. `train_pfam.py`, `precompile_pairs.py`, `maraschino.py` and the two cherry-count builders all use it; do not give a script its own letter table again. Until 30 December 2026 the first three read lower case as a gap, so the released MixDom models, and any fit to shards older than that, were trained without the insert columns of about 1,020 of the 20,900 training families. The two builders always kept lower case but used to skip a wildcard's column and keep the cherry, so rebuilding the counts behind the reference indel fits now gives slightly fewer cherries than the 361,930 quoted. Shards, count files and checkpoints record the rule as `residue_rule`, and a script stops rather than add to one made under another.

Outside `jax/`, three directories carry the `tkf` CLI and what it dispatches to:

- `tkfmixdom/cli/` — the `tkf` command. `main.py` parses and dispatches; `DELEGATES` maps each `train`/`prep` subcommand to the module it hands its arguments to, and `--print-command` prints that call. `commands.py` implements `align`, `tree` and `models`; `models.py` loads the cards. Nothing imports JAX at import time, so `tkf --help` works in a base install.
- `tkfmixdom/scripts/` — **the eight former top-level scripts of `python/`**, moved here so an installed wheel carries them: `train_pfam.py`, `train_mixfrag_cherry_em.py`, `maraschino.py`, `build_mixfrag_cherry_counts.py`, `build_tkf92_cherry_counts.py`, `precompile_pairs.py`, `build_train_trees_subset.py`, `check_marcounts_integrity.py`, plus `make_model_card.py`. Import them as `from tkfmixdom.scripts.train_pfam import ...`; run them as `python -m tkfmixdom.scripts.train_pfam` or through `tkf`. **Do not re-create them at `python/` top level.**
- `tkfmixdom/models/` — the four inference-only cards `d2f1.npz`, `d3f1.npz`, `d4f1.npz` and `d5f1.npz` (this line named two until 2026-12-29, contradicting the four named above), built from the release checkpoints by `make_model_card.py`, which drops training state and `dom_Qs` (exactly `dom_S_exch * dom_pis`, verified before it is dropped). `tests/level2_structural/test_model_card.py` fails if the committed cards stop matching the stripper's `KEEP` list.

`python/tutorials/` holds two runnable worked examples, executed by `tests/level3_thorough/test_tutorials.py`.

### Python module structure (`python/tkfmixdom/jax/`)

- `core/` — types, BDI params, CTMC, protein/RNA alphabets
- `grammar/` — SCFG rules, SCFG DP, null removal/restoration (`compile.py`)
- `models/` — model definitions: `left_regular.py` (TKF91/92 HMMs), `mixdom.py`, `context_free.py` (TKFST), `compiled.py` (CompiledModel implementations)
- `dp/` — DP algorithms: `pair_kernels.py` (the pair-HMM recursion), `hmm.py` (public 1D and 2D DPs), `hmm_beam.py`, `wfst.py` (order-1 WFST), `singlet_forward.py`, `scfg_beam.py`, `scfg_factored.py`
- `train/` — training: `em.py` (generic EM via TrainableModel), `vjp.py` (custom VJPs), `constrained.py` (MSA-guided 1D E-step), `likelihood.py`, `fit.py`, `optimizer.py`
  - The svi-Baum–Welch entrypoint is `tkf train pair`, which is `python/tkfmixdom/scripts/train_pfam.py --svi-bw`; its 1D E-step builds per-pair emissions with a **batched, JIT'd per-length-bucket kernel** (`_get_batched_emit_*_jit`), ~10× faster than the old per-pair dispatch. Per-domain substitution matrices are trained with `--n-classes N --classdist-init identity --freeze-classdist`.

### Conformance vectors and the Rust port (stage 3, started December 2026)

- `tkfmixdom/conformance/` — generates JSON vectors from the JAX reference (`python -m tkfmixdom.conformance.generate`): 646 cases in thirteen suites, with per-suite and per-field tolerances, plus a per-(suite, field) cross-build floor that `--check` alone applies. This line read "275 cases in five suites", which it has not been for some time: re-count rather than edit the number by hand. **The vectors are generated, never hand-edited**; `tests/level4_rigorous/test_conformance_vectors.py` regenerates and diffs them, so a numerics change surfaces as a changed vector file.
- `rust/` — the Rust workspace. `tkf-core` (BDI primitives, TKF91/TKF92 transition matrices) and `tkf-align` (emissions, banded anti-diagonal forward-backward, posteriors, expected transition counts) are done and conformant, both compile for the wasm32 target, and both read the vectors directly at `cargo test` time with no Python involved. `tkf-align` now has conformant Viterbi decoding (43 cases, score and exact path, including a `tied-match-states` case built to pin the lowest-index tie rule, since the TKF cases produce no ties) conformant MEA (16 cases: the pairwise DP, UPGMA, and the progressive merge end to end, with refinement) and the conformant consistency transform (9 cases). All four decoders of `fsa_anneal.py`'s progressive path are therefore ported; a checkpointed memory policy is not. **Compiling for wasm32 is not the same as producing a loadable module**: `tkf-core` and `tkf-align` declare no `[lib] crate-type`, so for them the wasm32 build emits `.rlib` files and no `.wasm` at all, and the `cargo build --target wasm32` step in CI checks only that the code holds no assumption that target breaks. **`tkf-wasm` is what emits the module** (added 2026-12-29): it declares `cdylib`, and `wasm-pack build` writes a 146 KB `.wasm` with a JavaScript loader and generated TypeScript. `tkf-gpu` has a batched `f32` forward-backward in WGSL and no decoders; its scale is a power of two per state, for a reason `rust/README.md` gives, and its device tests take turns because NVIDIA's driver can hang when one thread destroys a device another is working beside. `tkf-cli` is not started. `rust/README.md` has the detail.
  - **`tkf-train` holds the BDI sufficient statistics** (added 2026-12-29):
    `E[B]`, `E[D]`, `E[S]` from TKF91 counts and the same plus the
    fragment-extension counts `F`/`E` from raw TKF92 chi counts, conformant
    over the `tkf91_stats` (66) and `tkf92_stats` (132) suites, which existed
    as vectors from the start and which no Rust test had read until now. The
    M-steps themselves are not started. **There is no autodiff in Rust**, so
    `scores.rs` evaluates the closed-form derivative tables directly, as the
    reference now does, and that is the route the statistics take: first
    derivatives from `score_derivatives`, and the two the equal-rate limit
    needs from `score_second_derivatives`. **No `Jet` is built outside the
    tests.** `jet.rs` is `#[cfg(test)]` and exists as an independent check on
    those formulas, propagating partials through the expression tree of beta
    and gamma where `scores.rs` evaluates limit formulas in `s = mu t` alone;
    the two share no algebra, which is what makes the comparison in
    `the_second_derivatives_agree_with_finite_differences` worth running. An
    earlier version of this entry said "Do not replace it with hand-derived
    formulas"; the hand-derived formulas are the paper's whole point, and that
    instruction was wrong. A later version said `tkf91_stats_from_counts`
    builds a `Jet` inside the equal-rate branch and that the closed forms
    "would retire the rest"; both stopped being true on 2026-12-30. **The
    closed-form M-steps are
    there too** (`mstep.rs`): the kappa-quadratic on the rates and the Beta
    posterior on the fragment extension, pinned by two new suites,
    `m_step_indel` (170) and `m_step_ext` (14), generated on 2026-12-29, plus
    `m_step_cond` (339), added on 2026-12-30 for `eq:mstep-cond`. (This line
    said 134 for `m_step_indel`, which it has not been; count from
    `vectors/manifest.json`.) The
    rule against gradient ascent and line search applies here as everywhere.
    - **With no data and a flat prior the rate M-step returns
      `lambda == mu == 1e20`**, which is `kappa = 1`, the improper point. Both
      rates come out as `RATE_FLOOR / DENOM_FLOOR`, and the guard meant to
      hold `mu` above `lambda` does nothing because `1e20 + 1e-10` is `1e20`.
      The reference does the same and `degenerate-no-data` pins it; the Rust
      matches rather than repairs, deliberately.
    - **`m_step_indel` recomputes its statistics; `MSTEP_STATS` is gone.**
      It was a frozen literal table until 2026-12-29, because `--check`
      regenerates every suite and recomputing `B`, `D`, `S` would have put
      `jax.grad` back in the path. That objection died with 669b8dc, which
      moved the statistics onto the closed forms, so `tkf91_stats_from_counts`
      is pure jnp and recomputing reintroduces no autodiff. Freezing had
      already failed in its own terms: the table came from the autodiff route,
      669b8dc changed how the same quantity is computed, and the two drifted by
      up to 3.7e-4 relative with nothing able to notice, the suite reading the
      table rather than the code. The live function is `_mstep_stats`, and the
      cross-build fragility that motivated freezing is handled by
      `CROSS_BUILD_FLOORS` on this suite's `B`, `D`, `S` inputs instead. **This
      entry described the frozen table as current until 2026-12-30**; re-read
      `generate.py` rather than trust a description of it.
    - **`jax_enable_x64` is turned on by `generate_all()`, not by importing
      the module.** A script that imports the reference directly and forgets
      it gets float32 gradients and no warning at all. The first version of
      the stats table was built that way and had `E_B` wrong in the fifth
      significant digit, 0.0002966451644897533 against 0.00029655958863746.
      The symptom is a plausible number, so assert the flag rather than
      assume it.
    - **Jet division forms its value as `a / b`, never `a * (1/b)`**, and the
      Taylor branch of `expm1_ratio` **divides by its constants and associates
      left to right**, both to match the reference. Neither is cosmetic: that
      branch is reached exactly when the rates are close, where the exposure
      numerator cancels five digits. The two together took the crate from
      3.1e-9 to 5.9e-10 of summed scaled error against 60-digit arithmetic,
      against the reference's own 5.4e-10.
    - **The equal-rate limit needs counts that conserve flow.** It presumes
      the exposure numerator vanishes, and it vanishes only for a flow.
      Forward-backward always produces one, so this is a precondition and not
      a defect, but it fails silently: hand-made counts give a finite,
      plausible, wrong `E[S]` at `lambda == mu`, conserving to 1.6e-2 where a
      genuine path conserves to 1e-16. Away from the equal-rate point
      conservation is an identity whatever the counts.
    - **The committed `E[S]` vectors near `lambda == mu` are accurate to about
      5e-10**, and away from it to 5e-13. The suite declares 1e-10, so the
      near-equal cases are compared under a tolerance tighter than the numbers
      themselves; `tkf-train` meets it everywhere else, and those cases get
      `NEAR_EQUAL_ES_TOL`, which is **5e-10**.

      **It was 1e-9 for part of 2026-12-30 and should not have been.** The
      `delete-then-insert` cases needed it when they went in, first by raising
      the shared constant, which loosened every other near-equal case to buy
      one, then by a named exception for the three of them. Both were removed
      the same day: the cause was `d log(1-gamma)/d mu` losing its answer as
      mu*t fell, and taking that entry in one piece moved the reference's
      `near-equal-delete-then-insert` from 1.95e-10 off 300-digit truth to
      7.62e-11, inside the suite's own tolerance, with `tkf-train` following, so
      the tests pass at 5e-10 with no exception at all. **A tolerance that has
      to be widened for one case is first a question about that case.**

      Two things from that episode are worth keeping. **Quote absolute and
      relative figures in one unit or not at all**: the first version of this
      entry gave the mutual gap as absolute (6.6613e-10) and the two distances
      from truth as relative (5.2005e-10 and 1.9543e-10), so its three numbers
      did not add up, and the lambda session caught the arithmetic rather than
      the reasoning. And a tolerance comparing two implementations cannot be
      tighter than the sum of their distances from truth, which is why storing
      the exact value in the vector and holding each side to it would be better
      than any mutual bound; deferred, not rejected.
      `python/checks/near_equal_es_check.py` is the standard-library oracle
      that measures this, and CI runs it as a guard.

      This entry read "accurate only to about 3e-10, and not only near
      `lambda == mu`", citing `slow-delete-only` at `|1 - kappa| = 0.5` as off
      by 2.3e-10 and concluding that delete-heavy cases head the error list
      whatever their rates. That was measured before the closed forms went in
      and no longer holds: the 42 cases away from equal rates now sit at
      5.202e-13 worst, so the error is confined to the approach to equal rates.
      It also said those cases "get 3e-9", contradicting this same file further
      down; the constant has been 5e-10 since 669b8dc. Re-run the check before
      quoting either figure again.
  - **`tkf-core` now carries the GTR substitution model** (`subst.rs`), so a browser needs no matrix exponential in JavaScript. `GtrFactor` diagonalizes `D^{1/2} Q D^{-1/2}` by cyclic Jacobi once and serves every branch length from the factorization; `expm` is a degree-13 Padé scaling-and-squaring for any matrix, reversible or not, which is the method the JAX reference uses and therefore the one the vectors were generated by. The `gtr_subst` suite (7 cases, tolerance 1e-12) pins the generator, the spectrum, the mean rate and `exp(Qt)` at eight times. LG08 is embedded, checked entry by entry against the reference's copy. **Never reach `exp(Qt)` by diagonalizing `Q` with a general eigensolver**: for a Jukes-Cantor exchangeability the generator is exactly `c(1 pi^T - I)`, so an eigenvalue has multiplicity `A-1` for every `pi`, and discarding the imaginary part of a conjugate pair leaves two bit-identical columns that `inv` turns into NaN without complaint. A non-symmetric `S` and a non-positive `pi` are **refused, not repaired**, for reasons measured in the module header.
  - **`tkf-wasm` is in two layers, and the reason is not style.** `JsError::new` panics off the wasm32 target, so a function that builds one cannot be reached by `cargo test` on the host. Every fallible operation is a plain Rust function returning `Result<T, String>` with a one-line `#[wasm_bindgen]` wrapper that converts; the host tests reach the rejections through the inner layer and `tests/node.mjs` reaches the glue through a real built module. `wasm-bindgen` is that crate's dependency alone, so the two libraries stay dependency-free. One thing there is deliberately not faithful to the reference and is documented rather than approximated: **iterative refinement takes its bipartitions from the caller**, the reference drawing them from a seeded NumPy generator that would have to be reimplemented rather than ported.
  - **`tkf-align`'s DP is scaled, not logarithmic**: each anti-diagonal is divided by its largest entry and the logs accumulate, so no `exp`/`ln` sits in the inner loop. Per-cell scaling does not work, because a Match reads diagonal `k-2` while an Insert and a Delete read `k-1`, so one cell's predecessors carry different accumulated factors. This is the one place the two implementations differ in method; worst disagreement across the 42 DP cases is 2.0e-14 against a 1e-10 tolerance, measured and pinned by `the_dp_agrees_with_room_to_spare`.
  - `band.rs` is adapted from `~/frameup/legacy/rust-vgm/src/band.rs`, which is model-independent window and wavefront arithmetic. Nothing else came from there: the codon model, the frameshift slips, the annotation phase machinery and the genetic code stayed put. That crate's `transitions.rs` reaches β and γ by a different algebraic route and agrees with `tkf-core` to 1e-16 against 60-digit arithmetic, so it is a useful second opinion, independent of the JAX vectors.

**λ=μ is an improper point for the TKF pair HMM, not only for MixFrag's cherry EM.** The transition-to-End column is (1−β)(1−κ), which vanishes identically at κ=1, so the chain never terminates and P(x,y)=0 for every finite pair: the sequence-length process is null recurrent. The reference returns its −1e30 sentinel and a plain-log implementation returns −inf, both being log 0. The `pair_hmm_dp` vectors therefore stop at κ = 1 − 2e-5; the transition matrices at λ=μ are pinned separately, where they are finite.

**`ES_LHOPITAL_THRESHOLD` is 1e-6, not the 1e-10 it was until 2026-12-29.**
The two E[S] routes fail in opposite directions, so the setting is a minimax:
the exposure quotient loses digits as eps shrinks and the limit's
O(|1-kappa|) error shrinks with it. Against 120-digit arithmetic over five
flow-conserving paths, six (mu, t) and ten |1-kappa|, the worst relative error
is 1.67e-03 at 1e-10, 1.38e-04 at 1e-9, 2.75e-05 at 1e-8, 3.37e-06 at 1e-7,
**3.32e-07 at 1e-6** and 3.76e-07 at 1e-5, so 1e-6 is the optimum and 1e-10 was
the worst of the six by about 5000x. The worst case is an I/D alternating path
at mu=1, t=0.01, which a single-path grid misses: measured on one path this
analysis puts the optimum at 1e-7 instead. The Rust constant must match.
The `just-inside-limit` rate case (|1-kappa| = 1e-7) exists so that some vector
lies inside the window; `near-equal` is at 2e-5 and is outside both settings, so
before it was added nothing pinned the branch anywhere in the window.

**`tkf_gamma`'s `_G_diff` must hold its arguments in range where its answer is
discarded** (fixed 2026-12-29). `jnp.where` evaluates both sides, and an `inf`
the forward pass throws away still reaches the backward pass as a NaN. Two of
`_G_diff`'s three exact forms overflow outside their own region, so the value
was right everywhere while **550 of the 1001 cells with kappa <= 1 returned a
non-finite gradient**: at lambda=0.99998, mu=1, t=800 gamma is right to 8e-17
and all three partials were NaN. `train/tkf92_adam_fb.py` differentiates this
path, so that is a silent NaN in a training step.
`test_gamma_has_finite_gradients_over_the_whole_grid` is the regression test,
and it is the only kind that catches this: every value-level test passed
throughout. Clamping changes no selected value, the G-difference form never
being reached past mu*t = 100 or lambda*t = 1.

**The two `bdi.py` accuracy findings are fixed** (2026-12-28, with
math-verifier review, which the project's rule on this file requires).

1. Public `tkf_beta`/`tkf_gamma` substituted the exact λ=μ limit throughout
   `|1-κ| < 1e-4`, returning the limit rather than the value at the given κ:
   at κ=0.99998 that was wrong by **6.6e-7** against 50-digit arithmetic. Both
   now use β = λtr/(μtr+1) with r = expm1(εt)/(εt), ε = μ-λ, everywhere. This
   is the textbook quotient rearranged, not an approximation: η-α = α·εt·r and
   μη-λα = α·ε(1+μtr), and at ε=0 it is still defined, with r=1 giving the
   limit. Error at that point is now **6.9e-18**. `_tkf_beta_smooth` and
   `_tkf_gamma_smooth`, which the gradient path used, are aliases of the public
   functions, so the likelihood and its E-step gradient agree exactly for the
   first time.
2. `tkf_gamma` divided by `1 - alpha` formed as `1.0 - exp(-mu*t)`, which
   cancels for small μt; it is now `-expm1(-mu*t)`. The gap had reached
   **2.2e-12** at μt=5e-6.

Two things the review turned up, both verified independently before acting:

- The old general branch divided by μη-λα, which **underflowed below its
  1e-30 guard and returned 0 in place of an O(1) answer** whenever
  min(λt, μt) exceeded about 69: 2,943 of 13,520 cells on a log-grid over
  λ, μ ∈ [1e-6, 1e6], t ∈ [1e-4, 1e6], silently. The new form has no such
  region.
- The new form overflows for εt past 709.78, and the product tr overflows
  below that, so **εt is capped at 300** in both implementations. β is λ/μ
  to 2.0e-28 at εt=40 and exactly from εt≈100 upward, so the cap does not change a value. (This read "to within 1e-130 from εt≈40", which attaches the bound to the wrong threshold.) Without
  it β is NaN in 3,438 cells of that grid; capping at 700 still leaves 192.

**`score_derivatives` is branch-free too** (2026-12-29, with math-verifier
review). It had kept its own `EQUAL_RATE_THRESHOLD` switch, carrying an
O(|1-κ|) ≤ 1e-4 relative error inside the window while the general formulas it
switched away from were already wrong by 5.7e-9 there. Writing ε = μ-λ, u = εt,
r = expm1(u)/u and h = (e^u-1-u)/u², the two identities the value path already
uses put the β numerators at exactly α²u²(h-r) and -α²e^u·u²h, so the 1/ε poles
cancel symbolically:

    ∂log β/∂λ = 1/λ + t(h-r)/(r(1+μtr))    ∂log β/∂μ = -t·e^u·h/(r(1+μtr))

Both are regular at ε=0, where h(0)=1/2 and r(0)=1 return the published limits.
Accurate to 2.52e-15 (∂/∂λ) and 3.06e-15 (∂/∂μ) over twelve decades each of μ
and t and sixteen of |1-κ|, worst at μ=1e-5, t=1e6, |1-κ|=0.01. (This read
1.8e-15, measured off a grid that missed `_expm1_ratio2`'s seam at x = ±0.1
exactly, where the helper's own error is 2.34e-15 and not the 4.5e-16 its
docstring claimed.) It
repairs t=0, which used to give 1/λ + 1/(μ-λ). `_expm1_ratio2` is the new
helper; its series/quotient seam at |u| = 0.1 is the worst case, so do not
quote a figure measured only inside the series.

**This did not make the function accurate, and its docstring now says so.**
Four groups carried defects unrelated to λ=μ, all pre-existing. **Two of the
four were repaired on 2026-12-29** (math-verifier reviewed, two lenses, both
returning sound-with-nits): Φ is now `-expm1(-μt)` rather than 1-α, and
β/(1-β) is now `λt·_expm1_ratio(-u)` rather than a quotient formed from β. Over
a 927-case grid no group came out worse and three improved, ∂log(1-α)/∂μ by
twelve orders (4.8e-2 to 5.2e-14).

**Every one of these is lost precision in f64, never a wrong term.** Each
expression was transcribed unchanged into 60-to-400-digit arithmetic and
reproduced the true derivative, in one case to 1e-194 over 4,000 random draws.
Catastrophic cancellation is the whole story, and the formulas are right. Say
"precision" and not "bug" when describing them.

**One of the two remaining was repaired on 2026-12-30**, in two passes, and
the first pass was not enough. ∂log(1-γ)/∂μ and ∂log γ/∂μ cancelled 1/μ against
tα/Φ to reach an O(t²) answer. The pair is `(Φ - μtα)/(μΦ)` exactly, numerator
`m²(1 - (1+m)R₂(-m))` for `R₂(x) = (e^x-1-x)/x²`, which took the pair itself
from 2.30e-06 worst to 1.22e-15. **But the entry is the pair plus
`dlog_beta_dm`, and those are about +t/2 and -t/2 where their sum is O(t²), so
a second cancellation survived the first pass.** How badly was not visible on a
grid that sweeps only μ and t: against 250-digit arithmetic with **κ swept down
to 1e-8** the entry was wrong by **2.37e+04 relative** at μt = 1e-12, μ = 1e3,
κ = 1e-8, and by 1.00e+00 at four more settings. The corner needs small μt and
small κ together, and every setting in the first regression test had κ ≥ 0.5,
so a 1e-9 assertion passed on code losing four orders.

**The entry is now taken in one piece.** Writing T(x) = 1/x - 1/(e^x - 1),
three identities collapse it: `1/μ - tα/Φ = t·T(m)`, `h/r = T(u)` and
`1 + mr - e^u = λtr`. Splitting the numerator on the last gives

    ∂log(1-γ)/∂μ = λt²(r·T(m) + e^u·(T(m) - T(u))/(m - u)) / (1 + mr),

verified identically in sympy with all three. The bracket's terms are about
+1/2 and -1/12, so nothing cancels, and the explicit λt² makes the entry vanish
at λ = 0 as it must, γ being identically zero with no insertions; the leading
order falls out as (5/12)λt². Below m = 1 both T and the divided difference
come from the Bernoulli series `c_n = -B_(2n)/(2n)!`, where every term carries
one sign: the divided difference is `Σ_n c_n Σ_j m^j u^(2n-2-j)`, the complete
homogeneous polynomial, accumulated by `h_k = m·h_(k-1) + u^k` in 34
multiply-adds rather than 324. **0 ≤ u ≤ m holds whenever λ ≤ μ**, so the
series' domain is exactly where it is selected and nothing can overflow.

**The branch is chosen on |u| and m, as `(m ≤ 2) & (|u| ≤ 2)`, and each half
was learned by being wrong.** Selecting on m alone sent κ > 1 into a series
outside its radius of convergence, since 0 ≤ u ≤ m holds only for λ ≤ μ: with u
clipped that returned a plausible wrong number rather than a divergence, **82%
off** at λ=5, μ=0.5, t=1. Adding `u ≥ 0` fixed that and **opened a worse hole**,
sending the whole small-|u| part of κ > 1 to the sum, which subtracts two
O(1/μ) terms and so loses as 1/(κm²): at λ=1.5e-3, μ=1e-3, t=1e-6 it returned
-5.74e-14 against a true 6.25e-16, **9284% wrong and the wrong sign**, where
the m-alone predicate had been right to 1e-9. **The sign of u says nothing
about which form to use, only its size.** Against 200-digit arithmetic the
series holds to 1e-16 out to |u| = 2 and degrades past it, 3e-14 at 3 and
5e-10 at 4.

Widening m from 1 to 2 also repairs the small-κ band just above the old seam,
where the sum is wrong by 4.4e-08 at m = 2, κ = 1e-8 and by **249%** at
κ = 1e-16. **The claim that m > 1 is safe because the quantity is
exponentially small there was false**: at m = 2 the truth is 3.18e-9 with
e^-m = 0.135, so the smallness is the factor κ, not the exponential, and the
two regions overlap only past m ≈ 20. What holds instead is the absolute
argument, the sum keeping about one ulp of t, which is the scale the whole
derivative table shares.

**What is left, measured over one dense seam-crossing grid rather than
guessed.** Three regions, three different answers:

- Inside `(m ≤ 2) & (|u| ≤ 2)` the series holds to **7.81e-16** relative.
- `m ≤ 2` with `|u| > 2`, which is `κ > 1 + 2/m`, is the sum and holds to
  **2.82e-16** relative. **It was 122% wrong with the wrong sign until
  2026-12-30**, at λ=2.0000001, μ=1e-16, t=1 returning -0.08885 against a true
  +0.41115: that region takes the pair, and the pair's two O(1/μ) terms cancel
  to an O(t/2) answer whatever u does, so excluding it from the series on |u|
  alone left the m-dependent half of the cancellation in place. The pair **is**
  `t·T(m)` exactly, so `_bernoulli_T` replaces it wherever m ≤ 2, which is
  precisely where the cancellation lives. The claim that the sum was "sound
  here, just outside the series' radius" was measured on a grid whose κ stopped
  at 100, which structurally excludes every m below 0.0202 from this region.
- `m > 2` is the sum and keeps **7.84e-16 of absolute error per unit t**, 3.5
  ulp on the scale the derivative table shares, while its **relative error is
  unbounded, reaching 1.27e+235** at m = 1e4, κ = 1e-16, μ = 1e-12. The
  absolute figure read 1.49e-16 until a review searched near the seam rather
  than on a log grid. The structural reason a few ulp of t is the right scale:
  `1 + mr = e^u + λtr ≥ e^u`, so `e^u/(1+mr) ≤ 1`, and T(x) ∈ (0,1) for every
  real x, so both halves are bounded by t whatever m, κ, μ and t do. The quantity is
  proportional to κ there, so the two statements are consistent. **Two earlier
  versions of this entry understated this region**, first as exponential
  smallness and then as "1.3e-07 at m = 5, κ = 1e-8"; both are what a grid
  stopping at κ = 1e-8 sees. Quote the absolute figure, or say which κ the
  relative one was measured at.

**What reaches the statistics is one thing and one only.** The m > 2 region's
unbounded relative error does not, and the reason is not that its weight
vanishes: `n_log_1mgamma = n[D,M] + n[D,D] + n[D,E]` is largest exactly when κ
is small and paths are delete-heavy. The entry enters `mu_score` as
`n·μ·entry`, and the dominant error is `ulp(1/μ) = 1.1e-16/μ`, so **the μ weight
cancels the 1/μ**: the absolute contribution is about `n·1e-16` whatever μ, t
and m are, and E[S]'s division by (λ−μ) then gives a relative error of about
`1e-16/|u|`, which is the near-equal conditioning already recorded above and
nothing new. Measured over six flow-conserving count matrices, the worst
`dE_S/|E_S|` traceable to this entry is 1.59e-16 even where the entry itself is
3.12e+198 relative. **The rule, worth keeping: an error proportional to
ulp(1/μ) is invisible downstream; an error proportional to 1/μ is not.** That
is why the floor below was the one error here that did propagate.

A floor of 1e-150 on `del_rate` was added on 2026-12-30 to stop `1/μ`'s
derivative overflowing in the branch `jnp.where` discards, and **a floor
changes the selected value too**: 180% wrong at μ=1e-151 with m=1e3, 2.44e+03
at μ=1e-200, carrying 1.25e-03 to 4.37e-03 into all three statistics, and it
was the only place the Rust mirror disagreed, Rust having no floor and being
right. `jnp.where(m_mu > 2.0, del_rate, 1.0)` does the gradient's job without
touching a value. **Neutralize a discarded branch; do not clamp a live one.**

A handful of cells still give a non-finite gradient past t ~ 1.34e154, where
the μ-derivative's own t² overflows;
`test_the_gamma_mu_derivative_has_finite_gradients_across_the_seams` excludes
them by a predicate **on t**, and asserts that the predicate excludes something,
because the version before it excluded zero of its 768 cells while claiming to
name six. **No vector covers λ > μ at
all**, in none of the 332 cases of the three statistics suites, which is why
none of this moved a vector. κ > 1 is also unreachable through the trainers,
the lambda session having checked that `adam_train.py` holds μ ≥ λ + 1e-6,
`tkf92_adam_fb.py` takes κ through a sigmoid and the M-steps clamp it, so a
direct call is the only route in.

**Do not read the negative Pair HMM entries as a reason to refuse κ > 1.** This
file said so on 2026-12-30 and Ian rejected the argument. `tkf91_trans` at
λ=0.05, μ=0.03, t=1 does carry a −0.6346 into End, every row still summing to
1, so the joint model is a signed measure rather than a distribution there. But
α, β and γ are each in [0,1] for κ up to 100, checked, so the process
conditioned on the ancestor stays a probability model; what fails is the
ancestor's own equilibrium length distribution, which is where the (1−κ) factor
comes from. The two facts live on opposite sides of a line, and **the
statistics' formula is on the well-defined side**: `_wfst_scores` sums the six
α/β/γ groups alone, and κ enters `tkf91_stats_from_counts` only as
`near_equal = abs(1 - kappa) < ES_LHOPITAL_THRESHOLD`, a branch selector. The
`log_kappa` and `log_1mkappa` entries of `score_derivatives` do carry the
equilibrium factor and do blow up (`log_1mkappa` is −3.3e+31 at κ=1.667), and
nothing in the statistics path reads them.

So **what is unsound at κ > 1 is the provenance of the counts, not the
arithmetic done to them**: a hand-built count matrix, as every conformance
vector is, gives meaningful statistics, while counts from a forward-backward
pass over `tkf91_trans` come from a signed measure. Whether to refuse κ > 1 is
therefore a question about the DP and the likelihood, not about `bdi.py`, and
it is open with Ian.

Two reviews and the lambda session each found one piece of this; none of the
three found all of it.

Worst in the series region is **7.8e-16** over the settings above, measured to
200 digits; the conformance case goes from 8.73e-13 to **1.65e-16**. An earlier
version of this entry quoted 3.45e-16, measured on a grid a review could not
reproduce as a worst case; it reads 6.3e-16 to 7.1e-16 on wider grids, which is
about 3 ulp and does not change the conclusion.

**It also removed a tolerance.** `NEAR_EQUAL_ES_TOL` had been raised to 1e-9
for the new cases, then narrowed to a named exception; the repair moved the
reference's `near-equal-delete-then-insert` from 1.95e-10 off 300-digit truth
to 7.62e-11, inside the suite's own 1e-10, and the exception was deleted. **A
tolerance that has to be widened for one case is first a question about that
case**: twice the argument was about what figure to write, and twice the answer
was that the expression could be fixed.

**The claim that this `where` needed no clamp was wrong**, and the review
refuted it. `_expm1_ratio2`'s own discarded Horner polynomial overflows past
|x| ~ 1e28, so a `-m_mu` of 1e30 to 1e50 gave a NaN gradient from the branch
the forward pass throws away, and `pair_direct`'s 1/μ has derivative -1/μ²,
which overflows below μ ~ 1e-154. Both were far outside any physical rate times
time, so they were latent, but this file's whole `_G_diff` lesson is that a
discarded branch still reaches the backward pass. Every argument is now held in
range, and 2070 cells over μ from 1e-160 to 1e60 and t from 1e-10 to 1e60 come
back finite in value and gradient.

Still remaining: γ underflows to 0 once (μ-λ)t is large, so `ratio_gam`
saturates its guard. Rewriting it as `m·r/N` with
`N = -m·u·R₂(u) + m²(r - (1+mr)R₂(-m))` is exact and cancellation-free at small
μt (7.49e-08 to 3.04e-16 at μt = 2e-8) and catastrophic at large u (λ=0.9, μ=1,
t=346 goes 9.41e+13 to 9.76e-01), because N's two pieces there are 3.67e18 and
3.66e18 cancelling to O(1). **The two bad regions cannot overlap**, since
0 ≤ u ≤ m for λ ≤ μ, so seaming the two N forms at the same m = 1 and taking
`ratio_gam = m·r/N` would fix both ends and remove γ from the derivative path
entirely. Not implemented: the t = 0 guard changes shape rather than
disappearing (`m·r/N` is 0/0 there, and `0 × 0` must annihilate as `0 × 1e30`
does), and the recommendation rests on one worked point rather than a sweep.

**Neither remaining repair is free, and both were tried and rejected on
measurements.** Regrouping ∂log(1-γ)/∂μ as log r - log(1+μtr) - log φ fixes the
small-μt end and reintroduces cancellation at large u; the large-u regrouping
`(1/μ + t r'/r)/(1+μtr)` costs four orders *inside* the fitted range
(2.1e-8 against 6.4e-12 at t=1) to buy accuracy at t ≥ 1e5. Rewriting
(1-γ)/γ as `A/(1 - α(1+A))` cures a 9.4e+13 error at λ=0.9, μ=1, t=346 but
returns inf below μt ≈ 1e-10 and NaN at t=0, and the clamp it removes is
load-bearing: n[D,I] is zero on a zero-length branch, where 0 × 1e30
annihilates and 0 × inf does not. Large u needs t ≈ 3e4 at the fitted rates;
t = 0 is an ordinary zero-length branch with a conformance case. Do not adopt
either without re-measuring both ends.

**This paragraph described the code as it stood before 669b8dc and is kept for
the history alone.** It said the production statistics path takes its scores by
autodiff (`_wfst_scores_smooth`), so `_score_derivatives_general` reached
production through `vjp.py`'s three backward passes alone, and that the Φ repair
therefore did not reach the statistics. Both stopped being true on 2026-12-29:
`tkf91_stats_from_counts` calls `_wfst_scores`, the closed-form route, and
nothing in production reaches `_wfst_scores_smooth` at all. Read the sections
above for the current arrangement, not this one. `_es_numerator` still has no
callers, and `train_pfam.py`'s only call still sits inside an `if E_S < 0:`
logging block. `_score_derivatives_limit` still forms 1-α by subtraction, and
stays that way deliberately, being the independent transcription of the
published equal-rate table that one test reads as a second opinion.

One test went vacuous and was left in place deliberately; the other was repaired:
`test_score_derivative_continuity` was repaired instead on 2026-12-29: its
0.5 absolute bound was four orders looser than the step smoothness alone takes
across that interval, so a reintroduced branch would have had to move a
derivative by half its own size to fail it. It now sweeps every threshold the
code has used and bounds the relative step at 1e-3 against a measured 1.09e-04.
Meanwhile `test_limit_derivatives_match_numerical_limit` now checks the limit
transcription against an exact general path rather than the reverse.

The vectors still carry both `beta`/`beta_smooth` and `gamma`/`gamma_smooth`,
now equal everywhere; `the_two_forms_are_identical` in
`rust/tkf-core/tests/conformance.rs` fails if a threshold switch comes back.
Every suite holds to 1e-13 with no per-field loosening left.

**`generate --check` loosens its comparison for named fields only,
`CROSS_BUILD_FLOORS`, and compares everything else under the suite's own
tolerance.** The two comparisons are not the same guarantee. The Rust tests read
the committed vectors on one machine, so they hold to the suite's own tolerance;
`--check` regenerates the reference, and in CI that happens under jax 0.12 and
numpy 2.6 against vectors generated here under 0.4 and 2.4. E[S] near
lambda = mu is what needs the room, being a L'Hopital limit in the second
derivatives of log P and so the least well conditioned quantity in the suites:
CI measured gaps of 3.19e-10, 4.44e-10 and 5.69e-10 on values from 0.70 to 5.93,
past the 1e-10 suite tolerance. The floored fields are `E_S` in the two stats
suites and the `B`, `D`, `S` inputs of `m_step_indel`, which are the same
statistics.

**This was a single blanket `CROSS_BUILD_FLOOR = 1e-8` until 2026-12-29, and
that was a defect.** The loosest suite tolerance in the set is 1e-10, so
`max(tolerance, 1e-8)` returned 1e-8 for every field of every suite and the
declared tolerances stopped reaching the gate at all: a four-to-five order
loosening on the seven suites declaring 1e-13 or 1e-12. It was loose enough to
pass a defect this repository has shipped and fixed, restoring
`1 - exp(-mu*t)` in place of `-expm1(-mu*t)` moving the `equal-short-time`
gamma vector by 2.178e-12, and `--check` is the only comparison between the live
reference and the committed vectors. The comment then claimed the floor stays
"far below any real change, since a changed Viterbi state is a gap of 1", which
is true of a changed Viterbi state and false of everything else: a precision
defect appears at exactly the scale a floor hides. `_compare_suite` also
compared only `name`, `notes`, `inputs` and `expected`, so the case-level
`in_place_gap` and `kind` keys that the Rust tests read went unchecked and could
be set to anything; it now walks every key.

`--check` compared the serialized JSON byte for byte until 2026-12-28, which
failed on nine of ten suites for this reason and had nothing to do with the
numerics. Two degenerate
cases live in `bdi_primitives` alone, since a DP at t=0 scores no indel
history: `zero-time` and `overflow-regime`. Each caught a real bug in the
Rust port on the day it was added, γ=1 instead of 0 and β=NaN respectively.

## Implementation Targets

1. **JAX** (primary, reference): differentiable, parallel. Maximize use of `jax.lax.scan` and `jax.vmap`. Implement first; use as reference for all others.
2. **WebGPU** (secondary): for browser-based inference.
3. **Rust → WASM** (fallback): when WebGPU unavailable. Rust also available natively on CPU.

All implementations should have uniform API/functionality, cross-validated tests (including edge cases), architecture-tagged benchmarks with tables and plots (as in machineboss and subby), and thorough documentation. When a bug is caught in one implementation, add a test for it in all implementations.

## Model Training & Inference Pipeline

The workflow for any model (TKF91, TKF92, MixDom, TKFST, TKFBS) follows these stages:

1. **Single SCFG training** — Train on single sequences to get stationary distribution statistics. May be skippable since the Pair SCFG training also yields stationary parameters.

2. **Pair SCFG training** — Train on sequence pairs. For RNA models, constrain DP to bands around pairwise guide alignments (e.g. from a pretrained TKF92 model, or from existing alignments such as RFAM). This also yields Single SCFG stationary parameters.

3. **Distillation** — The Single and Pair SCFGs generally have too much latent state for direct use on trees (state space blowup, undesirable branch interactions). Distill to order-1 HMMs/SCFGs/WFSTs/WPTTs that capture correlations without latent state.

4. **Tree algorithms** — Use distilled models for beam search, progressive alignment, and profiling on phylogenetic trees.

**Key distinction**: The WPTT pipeline (`wptt.py`, `beam_scfg.py`) exists for phylogenetic tree compositions (stage 4). It is NOT the mechanism for constructing Pair SCFGs from Single SCFGs (stage 2 uses grammar elaboration rules from the paper).

### Band constraints for Pair SCFG training

The alignment band can come from multiple sources depending on context:
- Existing alignment (e.g. RFAM training data) — use directly
- MSA envelope (natural for beam SCFG applications)
- Pairwise alignment via TKF92 (for when only two sequences are supplied; not yet implemented)

### Rate EM for Pair SCFGs

Rate EM should:
- Compute Inside-Outside transition and emission counts
- Use these to weight Holmes-Rubin and BDI statistics for expected endpoint-conditioned substitution counts, dwell times, births, deaths, and time-integrated lengths
- M-step applies to model parameters (not SCFG rule probabilities, which are derived from model params)

### TKFBS design notes

- The TKFBS uses latent boundaries to partition sequences into independently evolving zones (like MixDom). When marginalized over latent state, apparent sequential correlations emerge; distillation to order-1 models captures these as composable order-1 dependencies.
- The stacked-pair CTMC (6x6 canonical basepairs) does NOT interact with the singlet substitution model for unpaired positions.
- Unpaired positions should use a general REV substitution model (not JC69).

### JIT cache reuse via geometric padding

Every DP pads its input to geometric bin sizes, so that JAX compiles once per bin instead of once per sequence length. **`jax/util/padding.py` is the only place that defines bins, pads, masks and crops.** Do not add a second bin list or a local pad. The pattern:
- `pad_pair(x, y)` (or `pad_rows` for a 1D table) **outside** the jit: the cache is keyed on the shape at the call, so a function that pads its own arguments still compiles per length
- `mask_grid` sets padded positions to NEG_INF in the emission table
- run the kernel at the padded size with the real lengths `Lx, Ly` traced, then `crop` the result
- pad and crop concrete arrays with numpy and `jax.device_put`; `jnp.pad`, a jnp slice and `jnp.asarray` each compile per shape
- `batch_pairs` and `batch_rows` group inputs by bin for a `jit(vmap)`; `stride=2` takes every other bin for kernels that are slow to compile
- `train_pfam.py` batches at `TRAINING_BINS`, a separate and coarser list in the same file, because training runs are tuned to fit in memory at those sizes
- a jitted lookup **clamps** a bad index instead of raising, so pad every emission table with a 0 for the wildcard (index A), or check the residues first
- an `(A, A)` match table has no place for a residue matched to a wildcard descendant, yet that residue is a draw from pi: the E-steps return it as `dom_match_wild_counts` and `class_match_wild_counts` (`wild` in MixFrag-S), and every `V` must add it
- module-level constants are numpy arrays: a jnp one leaks a tracer if the module is first imported inside a jit

**`jax/dp/pair_kernels.py` holds the one pair-HMM recursion**, with three
independent choices: semiring (sum, max), window (full, band) and traversal
(`diagonal`, the default; `associative`; `nested`). `dp/hmm.py` is the public
API over it, and the beam, banded and profile DPs call the same kernels. The
order-1 WFST has its own, in `dp/wfst.py`. `dp/singlet_forward.py` is NumPy on
purpose: a base install has no JAX.

`tests/level2_structural/test_dp_kernels.py` checks every combination against
a triple loop, and that a second length in a bin compiles nothing.
`test_wildcards_and_precision.py` covers what a suite that runs with x64 on and
residues 0 to 19 cannot see; `util/precision.py` is for functions that promise
float64 whatever the caller's setting.

The bins are `GEOM_BINS`: every integer to 8, then a factor of
`BIN_MULTIPLIER = 1.2` from `BIN_BASE = 4`, giving 44 entries that end at
4899, above which `pad_to_bin` falls back to the next power of two:

```
0 1 2 3 4 5 6 7 8 10 12 14 17 21 25 30 36 43 51 62 74 89 106 128 153 184
221 265 318 382 458 549 659 791 950 1139 1367 1641 1969 2363 2835 3402 4083 4899
```

This section read `1,2,3,4,6,8,12,16,24,32,...` until 2026-12-28, which is
neither the list nor its multiplier, and said the code was in `dp.py`, which
is not a file. Both were corrected against the list itself.

Two more facts a port needs, neither of them obvious. **`NEG_INF` is -1e30,
not `-inf`** (in `jax/util/padding.py`), chosen so padded cells block probability
flow while staying differentiable and NaN-free; two of them sum to -2e30
rather than saturating, and only `compose_affine` clamps back
to the floor. **`pad_seq` appends residue index 0**, a real alphabet
symbol rather than the wildcard, so padded cells carry nonzero emission
probabilities and correctness rests entirely on the NEG_INF mask.

**Both were audited on 2026-12-28 and both stay as they are.** Do not
"fix" either; the reasons are measured, not stylistic.

- **`-inf` is not an option.** Under it the degenerate cases below give
  NaN instead of a sentinel, and it also makes `d(log_prob)/d(lambda)` NaN,
  because logsumexp over a fully masked cell set does not have a finite
  derivative.
  The sentinel is what keeps the gradient finite, which is the whole reason
  it was chosen. Sentinel drift reached about 131x NEG_INF in the row-scan
  cores that `pair_kernels.py` replaced on 2026-12-29 (not remeasured since);
  it is harmless, since drift only moves downward, a sentinel plus
  a finite number is the sentinel exactly, and overflow would need ~3.4e8
  additions in f32. **That drift does not reach `log_prob`**, which is built
  from the forward chart and comes out as exactly NEG_INF on every zero-mass
  case the tests reach, so do not cite the 131x figure as the reason
  `zero_if_no_mass` compares against half the sentinel; the margin is a
  margin.
- **The fill stays at residue 0.** Two `pad_seq` call sites have no
  mask beside them (`train/likelihood.py:129`, `:249`), which is what a grep
  flags, but both build index vectors into a posterior that
  `forward_backward_2d` has already masked, rather than an emission table. Padding invariance is bit-identical on every masked path.
  A wildcard fill would be worse: the wildcard index is the alphabet size,
  which is 4 for the JC69 tests and 21 for `core/protein_gap.py`, so no
  constant is right for both, and JAX hides an out-of-bounds gather by
  clamping where numpy raises.

**A real defect lived next door and is fixed** (2026-12-28).
`forward_backward_2d` normalizes every output by subtracting `log_prob`, so
on a chart with no probability mass it subtracted the sentinel from itself:
the cancellation gave `exp(0) = 1` and the DP returned a posterior of
exactly 1.0 plus a full set of expected transition counts, for a pair of
zero probability. The counts are finite and in range, so nothing
downstream can tell them from real sufficient statistics, and the
closed-form M-steps would consume them as such. Measured: 25 expected
transitions at `ext=1.0` and 127 at `t=0`. Both are ordinary parameter
boundaries, not synthetic: `t=0` is a zero-length branch, and `ext -> 1` is
the fragment-never-ends boundary that `r <- F/(F+E)` hits exactly whenever
`E` is zero. The fix zeroes both outputs when `log_prob` is at the
sentinel, leaving the healthy path bit-identical in value and gradient.

**It went into `forward_backward_2d` alone, and every sibling had the identical
defect.** The guard is now `zero_if_no_mass` in `jax/dp/pair_kernels.py`, which
is the one place a chart is normalized by subtracting `log_prob`; `dp/hmm.py`
(1D and 2D), `dp/hmm_beam.py` and `dp/wfst.py` all reach it from there.
`test_every_forward_backward_guards_its_outputs` scans those four modules for
any function that subtracts `log_prob` without calling it, so a new one cannot
appear unguarded.

The count grew twice as people looked. It was five functions in `hmm.py` when
the guard was first generalized there, and the `dp-kernels` rewrite then found
the 1D path and `wfst.sequence_posteriors` still unguarded: a 9x5 table with
End blocked gave 27 units of posterior and 78 counts at `log_prob = -1e30`.
With the guard disabled, 17 of `TestZeroMassChart`'s 22 tests fail. **When a
guard like this goes in, check every sibling, and check again after any
refactor that moves the normalization.**

Regression tests: `TestZeroMassChart` in
`tests/level2_structural/test_dp.py`, and
`an_impossible_machine_yields_no_counts` plus
`a_fragment_that_never_ends_yields_no_counts` in `rust/tkf-align/src/dp.rs`,
where the scaled DP reaches the same condition and refuses outright.
`test_the_gradient_stays_finite` is parametrized over the zero-mass settings as
well as a healthy chart; it ran on a healthy chart alone until 2026-12-29 and so
pinned nothing about the guard, `jnp.where` being exactly the construct that can
turn a finite gradient into a NaN.

### Exact MixDom Baum-Welch via chain restoration

The MixDom M-step is EXACT and closed-form at every level (top-level, per-domain, fragment extension, weights). This is achieved by restoring FB counts from the collapsed 5NK+2 model to the fully exploded model (all null states explicit), then extracting per-parameter BDI sufficient statistics.

The approach (`exact_suffstats.py`):
1. Build fully exploded model (`fully_exploded.py`) with all null states
2. Forward chain: 6 elimination steps collapse to the standard model
3. Reverse chain: 6 restoration steps (ghost-usage formula) recover exploded counts
4. Sum exploded counts by parameter group → exact BDI suff stats

Steps 1-5 have T_ZZ=0 (trivial). Step 6 has a 3×3 analytic DomEnd null closure.
Verified against autodiff to 1e-14 precision for all parameter groups.

Key files:
- `models/fully_exploded.py` — builds the full exploded model
- `models/elimination_steps.py` — step-by-step elimination with general restoration
- `models/exact_suffstats.py` — production-ready exact suff stat computation
- `tex/elimination-chain.tex` — specification of the 6-step chain, inputted by the white paper
- `tex/exploded-mixdom.tex` — LaTeX spec of the exploded model
- `tex/ghost-usage.tex` — general theory of null count restoration, inputted by the white paper

Do NOT use `m_step_top_level` (L-BFGS through effective_trans) or line-search safeguards. Do NOT claim the domain-level M-step is approximate — it is exact via chain restoration.

### MixFrag (TKF92 with fragment mixtures)

MixFrag is TKF92 with the fragment-extension parameter promoted to a
per-fragment categorical latent variable: each mortal link's fragment
independently draws a fragtype `f ∈ {1..𝓕}` with weight `w_f`
(`\fragdist`), then has geometric length with fragtype-specific extension
`r_f` (`\ext`). Substitution model AND the BDI/links indel process are
shared across fragtypes; the only new parameters are `{r_f}` and `{w_f}`.
At `𝓕=1` (`w_1=1`) it reduces exactly to TKF92. It is the single-domain,
shared-substitution precursor to MixDom (no null states, so no
collapse/elimination step).

**Paper (done).** `tex/mixfrag.tex` is the spec: model opening, the
Singlet HMM (`2+𝓕` states `{S, I_f, E}`) and Pair HMM (`2+3𝓕` states
`{S, M_f, I_f, D_f, E}`) transition matrices, and the Baum-Welch
algorithm. The white paper inputs it. Construction (systematic from TKF91, as for TKF92):
out of an emitting state × `(1-r_f)`; into an emitting state × `w_g`;
plus a self-loop `r_f·δ_{fg}` (same state, same fragtype). Baum-Welch
accumulates per-fragtype fragment-extension/end counts `F_f, E_f`
(self-loop resolution denominator is `r_f + (1-r_f)·τ_{aa}·w_f` — the
new-link branch re-draws the same fragtype, hence the `w_f`); M-step
`r_f ← F_f/(F_f+E_f)`, `w_f ← E_f/Σ E_{f'}`.

**Code (implemented, untrained).** The JAX implementation is in place and
F=1-parity-tested against TKF92:
- `core/params.py`: `mixfrag_trans` (3F+2-state Pair HMM),
  `mixfrag_singlet_trans` (F+2-state Singlet HMM), `mixfrag_pair_index`.
- `models/left_regular.py`: `make_mixfrag_pair_hmm`,
  `make_mixfrag_singlet_hmm` (state_types map M_f→M, I_f→I, D_f→D so the
  generic Pair-HMM emission/DP code applies unchanged).
- `train/mixfrag_svi_bw.py`: `svi_bw_mixfrag` + `estep_batch_mixfrag`. The
  2D FB E-step on the chi matrix yields per-fragtype `F_f, E_f` (self-loop
  resolution denominator `r_f + (1-r_f)·τ_aa·w_f`); BDI stats on the
  fragtype-summed 5×5 counts; M-steps κ-quadratic (λ,μ shared), Beta
  (ext_f), Dirichlet (w_f). Reuses `tkf92_svi_bw`'s bucketing + BDI.
- `tests/test_mixfrag.py` (12 tests): F=1 reduction to TKF92 at the
  transition matrix, FB log_p, and full E-step suff-stat level
  (`F_f`↔`ext_count`, `E_f`↔`notext_count`); row-stochasticity; svi-BW smoke.

Two training paths exist, both implemented. (1) **svi-BW**
(`train/mixfrag_svi_bw.py`, above): fragtypes are latent, so `F_f, E_f` are not
functions of the alignment alone — the plain TKF92 transition-count memoization
does not apply, hence the per-pair FB E-step. (2) **Summarised-count EM**
(supplement **B.6**, `tex/mixfrag-cherrytrain.tex`;
`train/mixfrag_cherry_em.py` + data-prep `scripts/build_mixfrag_cherry_counts.py`): the
fragtype-augmented transfer matrices have a rank-one off-diagonal, so each cherry
alignment summarises, per discretised time bin, into count tensors — match-run
lengths `N_match(k)`, gap `(i,j)` totals, plus boundary/empty counts — on which
**exact** EM runs in time independent of corpus size (the Maraschino approach,
recovered for MixFrag despite latent fragtypes). It does **one forward-backward
per time bin** over the aggregated counts (not per cherry): the run factor
`φ_a(k)` (generating function `M(z)/(1−τ_aa·M(z))`, a polynomial power-sum) and
the gap factor `G_Y(i,j)` (the `P_I/P_D` prefix recursion, solved as an
**antidiagonal fixed-point sweep up to that bin's max(i+j)** via causal-Toeplitz
matmuls — *no `.at[]` scatter*, which otherwise SIGILLs the XLA-CPU LLVM JIT on
repeated compiles). The §B.6 score-identity E-step is JAX autodiff of the per-bin
log-partition: `n̂_ab = ∂logZ/∂log τ_ab` (resolved 5×5), `F_f = ∂/∂log r_f`,
`E_f = ∂/∂log s_f` (split fragtype atoms `s=w, r, q=1−r`); it feeds
`tkf91_stats_from_counts_batch` → `(B,D,S)` and the `sec:bw-mixfrag` closed-form
M-step (κ-quadratic, Beta, Dirichlet — never gradient ascent). The per-bin
value_and_grad is jitted (cached per grid shape) and the BDI is batched across
bins. **κ=1 (λ=μ) is an improper point** (every `τ[·,E]=(1−β)(1−κ)=0` → −∞
likelihood); `em_fit` nudges the init to keep κ<1. (Q,π) are held fixed, as in
svi-BW. Tests: `tests/test_mixfrag_cherry_em.py` (13) — the DECISIVE one matches
the factor log-L against an independent brute-force oracle that enumerates
within-gap I/D orderings and runs a fragtype-summed forward pass (1e-9), plus
F=1→TKF92, score-identity FD, the `Σ(F_f+E_f)=#columns` invariant, monotone
likelihood, multi-bin parameter recovery (via `simulate/mixfrag_sim.py`), the
κ=1-init guard, and the cross-path agreement test (see below).

**Simulator + cross-path closure (done).** `simulate/mixfrag_sim.py`
(`simulate_mixfrag_cherries`) is a forward-generative MixFrag sampler: walk the
(3𝓕+2)-state Pair HMM, emit real residues under the shared `(S,π)` (match a~π,
b~exp(Qt)[a]; insert b~π; delete a~π), returning both the unaligned int sequences
AND the true alignment. The cross-path test
(`test_em_and_svibw_agree_on_simulated_data`) simulates one corpus and fits it
with **both** `em_fit` (alignment-given → tight recovery) and `svi_bw_mixfrag`
(alignment-marginalised → looser, but recovers λ/μ and orders the fragtypes the
same way), confirming the two trainers + the simulator mutually agree on the true
generative θ.

**Training entrypoint (done).** `scripts/train_mixfrag_cherry_em.py` is the *fit* half of
the build→fit pipeline: it aggregates the chosen families' per-family count
`.npz` (from `build_mixfrag_cherry_counts`), loads a fixed substitution model
(`core/protein.rate_matrix_lg`/`_wag` — already in the alphabetical AA order the
count tensors use), runs `em_fit`, optionally reports a held-out `--val-split`
log-likelihood, and saves the fit (`.npz` + `.json`). Core is the importable
`train_mixfrag(counts_paths, …)`. Tests: `tests/test_train_mixfrag_cherry_em.py`
(3 — multi-file aggregate+fit+val, save round-trip, split resolution).

**The module map is generated** (2026-12-29): `docs/module-map.md`, written
by `python -m tkfmixdom.scripts.make_module_map` and checked by CI, which
fails if the committed file is stale. It replaces the hand-maintained
inventory that drifted: `tests/TESTING.md` still says "1387 tests across 63
test files" against 140 files and 1858 test definitions. Modules are **parsed,
never imported**, so it runs with no JAX and lives in the cheapest CI job;
test counts are definitions, so a parametrized test counts once and the
numbers are deliberately not comparable with a pytest summary.

### NEVER use autodiff for the BDI sufficient statistics

**The closed-form sufficient statistics are the paper's central claim, and the
code exists to demonstrate them.** `tex/body-tkf91.tex` shows that closed forms
for the birth-death indel statistics E[B], E[D] and E[S] exist as functions of
Pair HMM / WFST transition counts, and that they feed mostly-closed-form
M-steps. The paper closes by acknowledging that autodiff gives the same numbers.
That acknowledgement is not a licence for the implementation: the point of the
code is to show that EM and the custom VJPs can run on the closed forms. An
implementation that reaches the statistics with `jax.grad` demonstrates nothing
the paper claims and leaves the closed forms as dead code that then rots.

**This has been reverted by agents repeatedly.** Ian, 2026-12-29: "I had to keep
fighting former agents on this. And they kept putting it back in."

This rule is separate from the M-step rule below. That one is about how an
argmax is found; this one is about how a derivative's VALUE is obtained.
Autodiff is exact differentiation rather than a numerical approximation, so the
M-step rule does not literally forbid it, and that reading is how it kept
getting back in. Both rules hold.

**Portability is the other half of the reason.** Everything except JAX lacks
autodiff. `rust/tkf-train/src/jet.rs` is 443 lines of hand-rolled forward-mode
second-order dual numbers that exist for exactly one reason: the reference
obtains the statistics by differentiating, so the port had to reproduce
differentiation instead of evaluating a formula. With closed-form statistics in
the reference, `Jet` would not need to exist, and a WebGPU or C++ port would not
face the same tax. An earlier version of this file told future agents "Do not
replace it with hand-derived formulas"; that instruction was wrong on the
merits and is withdrawn.

When an analytic score derivative is unstable, **fix the expression**, do not
route around it. Removing a 0/0 is nearly always possible by rewriting the
quotient: for the beta terms, with `u = (mu-lam)t`, `r = expm1(u)/u` and
`h = (e^u-1-u)/u^2`, the poles cancel symbolically and the result is good to
2.5e-15. If you believe a closed form genuinely cannot be stabilised, say so and
ask rather than substituting autodiff.

Audited 2026-12-29. The forward-backward E-steps are clean: of 52 E-step
functions, none computes statistics by autodiff. The indel M-steps are clean
closed forms. The problem was confined to the conversion of transition counts
into BDI statistics, where **all four routes in `bdi.py` used `jax.grad`**:
`_wfst_scores_smooth`, `_bdi_general_core`, `_bdi_limit_core` and
`_es_limit_analytic`. The last is misnamed: it cites `eq:ES-formula`'s limit and
then takes it with a nested `jax.grad` rather than with the closed form in
`tex/lhopital-limits.tex`. `bdi_stats_from_counts` is an alias for
`tkf91_stats_from_counts` and is the live entry point, with 29 production call
sites. The closed-form route (`_es_numerator`, `_wfst_scores_general`) was the
DEAD code, which is how `_score_derivatives_general` kept 1/eps poles and a
gated L'Hopital switch until they were removed on 2026-12-29. All four of those
routes were taken off `jax.grad` over 2026-12-29 and 2026-12-30; this paragraph
describes what was found, not what the file does now.

**Both general routes now take the closed forms** (2026-12-29).
`tkf91_stats_from_counts` and the vmapped `_bdi_general_core` both call
`_wfst_scores`, and `score_derivatives` is pure jnp so the batch path still
vmaps. The two routes agreed to 3e-15 before the switch, and the closed form
is about 38x cheaper per scalar call, since it traces nothing.

**The equal-rate branch followed on 2026-12-30, so no BDI statistic is now
reached by autodiff in either implementation.** `_score_second_derivatives`
carries the two second derivatives `eq:ES-limit` needs, `_es_limit_core`
assembles E[S] from them, and `_es_limit_analytic` and `_bdi_limit_core` both
call it. The Rust twin is `scores::score_second_derivatives`.

**The log gamma entry of that table no longer takes the complement route**
(fixed 2026-12-29, math-verifier reviewed). It had been reached from
`log(1-gamma)` by the chain rule, which carries a factor
`(1-gamma)/gamma ~ 2/s` against a bracket that cancels to O(s), so the loss
went as 1/s: against 250-digit arithmetic, 1.16e-6 relative at s = mu*t = 1e-3,
3.51e-4 at 1e-4, 7.22e-01 at 1e-5 and **4.68e+02 at 1e-6**, an answer wrong by a
factor of 470. The `dlambda^2` entry was unaffected at 1.9e-15, the cancellation
living in the mixed one.

`log gamma = log N - log D` is differentiated directly instead, which has no
such factor. Writing s = mu*t, alpha = e^-s, Phi = -expm1(-s), and using
`1 - gamma = m*r/D` exactly (because `Phi + alpha = 1`):

    N = Phi - s*alpha       N_l = N_m = s*alpha*t/2
                            N_ll = -s*alpha*t^2/3
                            N_lm = alpha*t^2*(1/2 - s/6)
    D = (1+s)*Phi           d2 log D/dl^2  =  t^2*s*(4+s)/(12*(1+s)^2)
                            d2 log D/dl dm = -t^2*(6+4s+s^2)/(12*(1+s)^2)

so `(N_ll*N - N_l^2)/N^2` and `(N_lm*N - N_l*N_m)/N^2` give the two entries. N
is `gam_num`, which the function already formed cancellation-free. The mixed
numerator needs the bracket
`B(s) = (1/2 - s/6) - alpha*(1/2 + s/3 + s^2/12)`, which vanishes to **fourth**
order, and `_gamma_d2_bracket` takes it by series below s = 2 and directly
above. Accuracy is now 2.2e-15 (dl^2) and 2.2e-16 (dl dm) over s from 1e-6 to
10, so the closed form beats the autodiff it replaced (3.14e-10 at s=1e-3) by
about 1e7 as well. The small-s limits are -1/mu^2 and 17t^2/36.

**No conformance vector reaches this entry**, which is why the defect survived
a conformant port: `log_gamma` is multiplied by zero in every committed stats
case, and regenerating after the fix moved nothing (worst gap 0.00e+00). It is
pinned instead by
`test_the_log_gamma_second_derivatives_match_exact_arithmetic` and
`the_log_gamma_limits_are_approached_at_the_right_order` in both
implementations. The limit tests assert the ORDER of approach, O(s) for the
mixed entry and O(s^2) for the other, which is the signature a cancelling
implementation cannot fake; a magnitude bound alone would have passed the old
route at s = 1e-3.

**Twenty series terms were not enough and twenty-four are.** At s = 2 the
truncation is 2.66e-14 against 2.70e-16, and s = 2 is an ordinary point,
mu = 2 at t = 1. Both implementations shipped twenty for about an hour;
`the_bracket_matches_exact_arithmetic` caught it in both at once, which is the
argument for pinning a helper against exact arithmetic rather than only
pinning what calls it. A seam test that samples either SIDE of the seam
measures the function's own slope, 3e-12 relative across 2e-12 of s, and fails
on correct code: compare the two branches AT the seam.

Two earlier versions of this paragraph quoted worst-case figures that do not
reproduce: "2.0e-13 against 2.6e-12" from seven paths at three (mu, t), then
"1.2e-14 for s = mu t >= 0.01" with autodiff "marginally ahead, 1.2e-4 against
1.9e-4 at s = 1e-6". Neither grid was wide enough, and the second is off by
about sixty-fold at the project's own rates. **Measure over several
flow-conserving paths and several (mu, t) before quoting a worst case here**;
one path at one (mu, t) has given a wrong answer, and a wrong direction, twice.
Only
`_wfst_scores_smooth` still calls
`jax.grad`, and nothing in production reaches it; the tests keep it as a second
opinion. The write-up is `sec:second-derivatives` in
`tex/lhopital-limits.tex`.

**`jet.rs` is now test-only and gated behind `cfg(test)`.** CLAUDE.md used to
say it should be deleted once the reference stopped differentiating. It was
kept instead, because its role changed: it no longer reproduces autodiff, it
independently checks the closed forms, propagating partials through the
expression tree of beta and gamma where `scores.rs` evaluates limit formulas in
`s = mu t` alone. The two share no algebra, and
`the_second_derivatives_agree_with_finite_differences` compares them at 1e-9.
Deleting it remains a one-line change if that second opinion stops earning its
keep.

**Two autodiff uses survive, and neither is a BDI sufficient statistic.**
Recorded so nobody has to rediscover them. (1) `_wfst_scores_smooth` in
`bdi.py` still calls `jax.grad`; nothing in production reaches it and the tests
keep it as a second opinion against the closed forms. (2)
`train/mixfrag_cherry_em.py` takes `jax.value_and_grad` of `_bin_indel_logZ`
at lines 457 and 507, which is the supplement B.6 **score identity**: the
E-step reads `n_ab = dlogZ/dlog tau_ab`, `F_f = d/dlog r_f`, `E_f = d/dlog s_f`
off a per-bin log-partition. That is differentiating a partition function to
get expected counts, not converting counts into B, D and S, so the rule above
does not reach it; the statistics it feeds then go through
`tkf91_stats_from_counts`, which is closed-form. **It is still a place a
non-JAX port would need autodiff**, so if MixFrag is ever ported, this is the
piece with no closed form behind it. Raised rather than changed: deciding
whether B.6 should acquire one is a modelling question, not a cleanup.

**Only two derivatives are needed and nothing purely in mu.** `eq:ES-limit`
reads `d2/dlambda dmu` and `d2/dlambda^2`, so the tables carry two entries per
group. `log alpha` and `log(1-alpha)` do not depend on lambda, so all four of
theirs vanish; `log beta` and `log(1-gamma)` share a regular part with
`K_ll = -t^2(2s-1)/(12(1+s)^2)` and `K_lm = t^2(2s+5)/(12(1+s)^2)`, `log beta`
adding `-1/lambda^2` to the first; the complements follow by one chain rule.
**`K_lm` carries an extra +1/2 in its bracket** because `D = r(1+sr)` depends on
mu explicitly as well as through u, which is the term most worth re-checking if
these are ever touched.

**The equal-rate limit presumes the counts conserve flow**, which the general
branch does not. The exposure numerator vanishes at lambda == mu only for a
flow, and forward-backward always produces one, so this is a precondition
rather than a defect. It fails silently: a hand-made count matrix gives a
finite, plausible, wrong E[S]. Build test counts from actual state paths and
assert inflow equals outflow at M, I and D. Two measurement traps cost real time
here and are worth knowing: `checks/bdi_stats_oracle_check.py` sets
`getcontext().prec = 60` **at import**, so setting precision beforehand is
silently undone, and its `stats()` uses a fixed finite-difference step of
1e-25, which straddles the singularity once eps is smaller and returns garbage.
For truth at lambda == mu, scale the step to eps and Richardson-extrapolate the
general identity from two eps a decade apart.

**The statistics vectors were re-baselined on the closed forms**, which moved
`tkf91_stats` and `tkf92_stats` and no other suite. Measured against 60-digit
truth over the 144 non-equal-rate comparisons, the closed form is better in
121, worse in 21 and tied in 2. The wins are large and in the realistic
regimes: `slow-delete-only` E[S] from 2.27e-10 to 2.78e-14, `pfam-tkf92-
insert-only` from 8.04e-11 to 2.76e-13. **Every case where autodiff wins is a
`near-equal-*` one** at |1-kappa| = 2e-5, where the exposure identity's own
cancellation is the limit and neither route is reliable; there the worst E[S]
goes the other way, 3.02e-10 to 3.40e-10. Do not read the worst-case figure as
a regression in the method: it is the identity's floor, already recorded below
as the reason those cases sit under a tolerance tighter than the numbers
themselves.

**`tkf-train` now evaluates the same closed forms** (`rust/tkf-train/src/scores.rs`),
so the port no longer reproduces differentiation. That cut the worst
Rust-against-reference disagreement about thirtyfold and let
`NEAR_EQUAL_ES_TOL` fall from 3e-9 to 5e-10, where it remains; the
`delete-then-insert` cases get a named 1e-9 exception instead (above). `Jet` survives for the
equal-rate second derivatives alone, and `tkf91_stats_from_counts` builds one
only inside that branch.

### The two rate M-steps: joint and ancestor-length-conditioned

There are two, and which one is right is a question about the model, not about
numerics.

- **`m_step_indel_quadratic` is the production fit.** It solves the
  kappa-quadratic, clamps kappa below 1 and returns mu > lambda;
  `models/compiled.py` asserts that of its output in four places, and
  `types.py` documents it as "Returns (lambda, mu) with lambda < mu
  guaranteed". Ian, 2026-12-30: "Fits should not return lambda>mu, that's why
  we have that quadratic that we solve to get kappa." Nothing here changes.
- **`m_step_indel_conditioned` is `eq:mstep-cond`** (added 2026-12-30),
  `lambda = max(0, B + alpha_l - 1)/(S + T + beta_l)` and
  `mu = max(0, D + alpha_m - 1)/(S + beta_m)`, the maximizer of the conditioned
  Q-function. **It is deliberately unconstrained**, the paper having it
  "unconstrained in lambda and delrate and permits lambda-hat > delrate-hat if
  the data support it", and 136 of its 339 conformance cases do return
  lambda > mu. **Nothing in the training path calls it**, and
  `test_nothing_in_the_training_path_calls_it` fails if that changes, because a
  trainer using it would trip those four assertions.

Deleting `L log kappa + M log(1-kappa)` from the joint objective returns
`B log lambda + D log mu`, so the conditioned M-step **is** the joint one at
L = M = 0 wherever the joint's guard cannot bind, which is B < D; the two agree
to 2.6e-16 over 84 settings and must differ over the 60 where it binds. That
identity is the cheapest check on either one.

The conditioned estimator was already in both implementations, inline, as the
fallback under the joint M-step's degeneracy test, with a comment calling it
"conditioned MLE (no geometric prior)". It differs from `eq:mstep-cond` in
three ways and the third is the one that matters: it floors the numerators at
1e-10 rather than 0, it folds beta_lambda and beta_mu into one shared
`prior_beta`, and **it forces `del >= ins + 1e-10`**. So the piece that existed
was precisely the piece that cannot express the regime it is needed for.

**The joint Pair HMM refuses lambda > mu** (2026-12-30). Measured at
lambda=0.05, mu=0.03, t=1, the four joint builders carry negative entries into
End: `tkf91_trans` -0.6507, `tkf92_trans` -0.6346, `mixfrag_trans` -0.6346,
`mixfrag_singlet_trans` -0.6667, every row still summing to 1, so nothing
downstream can tell the result from a distribution. All four now raise.
`tkf91_trans_cond` has no kappa at all and does not, Ian having put the line
there: "only for the pair hmm, not for the WFST". **Do not read those negative
entries as a reason to refuse kappa > 1 in the statistics**: alpha, beta and
gamma are each in [0,1] for kappa up to 100, so the conditioned process is a
probability model, and what fails is the ancestor's own equilibrium.

**lambda == mu is allowed, and the predicate is a strict `>` with no epsilon.**
Ian, 2026-12-30: "lambda=mu shouldn't refuse, only lambda>mu." At kappa = 1 the
factor is exactly zero rather than negative: the End column vanishes, the chain
never terminates, and the DP returns log 0, which the reference reports as its
-1e30 sentinel. That is an honest answer to an improper model, and the
conformance vectors and every equal-rate test depend on getting it rather than
an exception. The line is drawn where the entries actually go negative, so a
tolerance band would refuse admissible models to spare a boundary that is
already well-defined.

**The Python check is concrete-only and cannot be otherwise.** `tkf92_trans`
runs under `vmap` and `jit` in `train/tkf92_svi_bw.py`, where the rates are
tracers: `float()` on one raises `ConcretizationTypeError` and a Python `if`
decides nothing. A traced call therefore builds the matrix whatever the rates
are, and `test_a_traced_rate_passes_through_unchecked` pins that hole open
rather than leaving it to be mistaken for coverage. Every caller reaching these
builders with concrete rates is covered, which is every caller that can be.

**Rust panics where `tkf-core` is reached and returns `Err` where JavaScript
is.** `refuse_lambda_above_mu` in `tkf-core/src/lib.rs` asserts, which is the
opposite of `subst::GtrFactor::new`, and the difference is the source of the
input: `S` and `pi` are read from data, while the rates come from an M-step
that guarantees `mu > lambda`, so reaching the assert is a programming error.
`tkf-wasm` is the one place rates arrive from outside, and `web/index.html`
gives both inputs a `min` and **no `max`**, so an insertion rate above the
deletion rate is one keystroke away. **A panic on the wasm32 target aborts the
module**, which would leave the page with a dead instance rather than an error,
so `PairModel::tkf91` and `::tkf92` became fallible and check first;
`web/app.js` already wraps both construction sites in try/catch, so the user
sees the message and the module stays usable. `tests/node.mjs` proves that
against a real built module, which `cargo test` cannot reach.

**No conformance vector covers lambda > mu**, in none of the 12 rate cases, so
the refusal moved nothing: `--check` is clean at 985 cases over 14 suites. The
behavior is pinned by native tests on both sides instead, which is the only
option, a vector being a recorded value and the reference now declining to
produce one.

**Two trainers default to kappa exactly 1 and are untouched by this.**
`tkf92_svi_bw.py:529` and `mixfrag_svi_bw.py:304` both default to
`init_lam=0.05, init_mu=0.05`, build the joint matrix and floor the log at
1e-30, so a caller who omits the inits gets a finite but meaningless first
E-step. That is the equal-rate case, which is permitted, so refusing
lambda > mu does not catch it. The one production caller passes fitted rates
(`scripts/train_mixfrag_s.py:235`, `:382`), so it stays latent. Raised, not
changed.

### NEVER revert to gradient ascent or line search M-steps

All TKF-based models (TKF91, TKF92, MixDom) have exact closed-form M-steps.
Do NOT revert to gradient ascent, L-BFGS, or line-search safeguards when
a test fails. If the closed-form M-step produces wrong results, the
implementation has a bug — fix the bug, don't abandon the approach.
The count decomposition for TKF92 (fragEnd→new-fragment split) and
MixDom (6-step chain restoration) are solved problems.

### Per-pair-t threading (SOLVED — do not regress)

Per-pair-t correctness is enforced via
`exact_suffstats_per_pair_batch` in `tkfmixdom/jax/models/exact_suffstats.py`,
which produces the BDI sufficient statistics
(B, D, L, M, S, T computed PER PAIR at that pair's own t_p, then summed)
in `delta['exact_ss']`. The TKF Q-function in BDI form (`tex/body-tkf91.tex`, eq
lines 783-786) is **t-parameter-free** — `t` enters only through the
aggregated `S` and `T`. The SVI-BW M-step
(`m_step_indel_quadratic` + `scripts/train_pfam.py` per-pair-t branch around
the `exact_suffstats_per_pair_batch` call sites — search the file for
that function name) consumes this correctly.

**TRAP**: `delta['agg_n_chi']` (a sum of per-pair `n_chi` tensors) is
produced by `_process_pairs_batched(_2d)` for **diagnostic logging
only**. It is NOT a sufficient statistic. Do not consume it in any
likelihood / gradient / M-step path. Doing so re-introduces the t_rep
approximation that was previously fixed. The chi-axis Q has no `t`
parameter; if a proposed loss has `params['t'] = t_rep` and reads
`delta['agg_n_chi']`, that is a regression — see
`docs/per-pair-t-recidivism.md` for the full
backstory and WRONG/RIGHT code snippets.

### Math/stats antipatterns reference

`docs/math-stats-antipatterns.md` lists Categories A-F of
recurring math/stats errors caught on this project (averaging across
latent variables, distilled-where-exact, double-counting, biased
sampling, wrong hierarchy level, tautological tests). The
`rigor-auditor` agent walks these in addition to its six failure-mode
categories. Read both files before introducing any new sufficient-stat
or likelihood code.

### BDI stats at equal rates (λ=μ)

The E[S] formula (eq:ES-formula in tex/lhopital-limits.tex) has a 0/0 singularity at λ=μ, but this is a RESOLVABLE L'Hôpital limit (eq:ES-limit), requiring second derivatives of log P. The code should implement this proper limit, not an epsilon-clamp fallback.

## Key Notation

The paper defines extensive custom LaTeX macros for mathematical notation. Key ones:
- `\insrate`/`\delrate` — insertion/deletion rates (λ/μ)
- `\dom`/`\frag`/`\class` — domain, fragment, and substitution class indices
- `\tkftrans` — TKF91 Pair HMM transition matrix (τ)
- `\exptrans` — exploded 7×7 transition matrix with null states (υ)
- `\nonemptytrans` — effective 5×5 matrix with nulls summed out (T)
- `\transnest` — final nested Pair HMM transition matrix (χ)

## FSA decoding: progressive MEA, iterative refinement, consistency (where to look)

All in `python/tkfmixdom/jax/tree/fsa_anneal.py`:

- `consistency_transform(pair_posteriors, n_iters, n_seqs)` — ProbCons probabilistic-consistency
  transformation of the pairwise match posteriors (direct term counted twice, as in ProbCons; `n_iters`
  rounds, MUSCLE/ProbCons default 2). **Rounds are synchronous**: the function reads `dense` and writes
  `new_dense`, so round k+1 is a function of round k alone. An in-place variant is a different operator
  and differs by up to 3e4 after five rounds, measured and recorded per case as `in_place_gap` in the
  `consistency` conformance vectors. The difference shows up *within* a single round too, since a pair
  transformed later would read an earlier pair's new value. The reverse orientation is stored as the
  transpose rather than recomputed, so the output is exactly symmetric.
- `progressive_mea_align(n_seqs, seq_lengths, pair_posteriors, consistency_iters=0, refine_iters=0, seed=42)`
  — progressive maximum-expected-accuracy alignment: optional consistency rounds, UPGMA guide tree on
  1 - expected accuracy (`_upgma_order`), profile-profile MEA DP at each merge (`_mea_dp`,
  `_profile_score_matrix`, `_merge_groups`, anti-diagonal vectorised), then `refine_iters` rounds of
  random-bipartition iterative refinement (split the sequences in two, realign the two profiles by the same
  MEA DP; **every round is accepted unconditionally**, there being no keep-or-reject test in the code,
  since the monotonicity is a property of the construction rather than something checked: `_score_alignment`
  is called only under `if verbose`, to print). Returns column assignments like
  `sequence_annealing`. This is the reference decoding of MBE paper 1's models table.
- `sequence_annealing(...)` — AMAP sequence annealing with a gap factor (the alternative decoder, row A of
  the paper's decoding table); `_refine_one_sequence` is its own leave-one-out polish, unrelated to the
  random-bipartition refinement above.
- `compute_pairwise_posteriors(...)`, `fsa_align(...)` — posteriors and the end-to-end wrapper.

The benchmark drivers that call these live with the experiments, in the
private repository, not here. The Rust port of all four decoders is in
`rust/tkf-align/`, pinned against generated conformance vectors.

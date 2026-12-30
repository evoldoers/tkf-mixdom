# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repository.

## What this repository is

The TKF-MixDom library: JAX, Rust and (eventually) WebGPU implementations of
the TKF family of sequence-evolution models, with the white paper that
specifies them.

- **`tex/tkf-mixdom-whitepaper.tex`** — **The TKF-MixDom White Paper**, the
  technical reference, built by `tex/build.sh` (213 pages, clean: no undefined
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
- `tkfmixdom/models/` — the inference-only cards `d2f1.npz` and `d5f1.npz`, built from the release checkpoints by `make_model_card.py`, which drops training state and `dom_Qs` (exactly `dom_S_exch * dom_pis`, verified before it is dropped). `tests/level2_structural/test_model_card.py` fails if the committed cards stop matching the stripper's `KEEP` list.

`python/tutorials/` holds two runnable worked examples, executed by `tests/level3_thorough/test_tutorials.py`.

### Python module structure (`python/tkfmixdom/jax/`)

- `core/` — types, BDI params, CTMC, protein/RNA alphabets
- `grammar/` — SCFG rules, SCFG DP, null removal/restoration (`compile.py`)
- `models/` — model definitions: `left_regular.py` (TKF91/92 HMMs), `mixdom.py`, `context_free.py` (TKFST), `compiled.py` (CompiledModel implementations)
- `dp/` — DP algorithms: `pair_kernels.py` (the pair-HMM recursion), `hmm.py` (public 1D and 2D DPs), `hmm_beam.py`, `wfst.py` (order-1 WFST), `singlet_forward.py`, `scfg_beam.py`, `scfg_factored.py`
- `train/` — training: `em.py` (generic EM via TrainableModel), `vjp.py` (custom VJPs), `constrained.py` (MSA-guided 1D E-step), `likelihood.py`, `fit.py`, `optimizer.py`
  - The svi-Baum–Welch entrypoint is `tkf train pair`, which is `python/tkfmixdom/scripts/train_pfam.py --svi-bw`; its 1D E-step builds per-pair emissions with a **batched, JIT'd per-length-bucket kernel** (`_get_batched_emit_*_jit`), ~10× faster than the old per-pair dispatch. Per-domain substitution matrices are trained with `--n-classes N --classdist-init identity --freeze-classdist`.

### Conformance vectors and the Rust port (stage 3, started December 2026)

- `tkfmixdom/conformance/` — generates JSON vectors from the JAX reference (`python -m tkfmixdom.conformance.generate`): 275 cases in five suites, with per-suite and per-field tolerances. **The vectors are generated, never hand-edited**; `tests/level4_rigorous/test_conformance_vectors.py` regenerates and diffs them, so a numerics change surfaces as a changed vector file.
- `rust/` — the Rust workspace. `tkf-core` (BDI primitives, TKF91/TKF92 transition matrices) and `tkf-align` (emissions, banded anti-diagonal forward-backward, posteriors, expected transition counts) are done and conformant, both compile for the wasm32 target, and both read the vectors directly at `cargo test` time with no Python involved. `tkf-align` now has conformant Viterbi decoding (43 cases, score and exact path, including a `tied-match-states` case built to pin the lowest-index tie rule, since the TKF cases produce no ties) conformant MEA (16 cases: the pairwise DP, UPGMA, and the progressive merge end to end, with refinement) and the conformant consistency transform (9 cases). All four decoders of `fsa_anneal.py`'s progressive path are therefore ported; a checkpointed memory policy is not. **Compiling for wasm32 is not the same as producing a loadable module**: `tkf-core` and `tkf-align` declare no `[lib] crate-type`, so for them the wasm32 build emits `.rlib` files and no `.wasm` at all, and the `cargo build --target wasm32` step in CI checks only that the code holds no assumption that target breaks. **`tkf-wasm` is what emits the module** (added 2026-12-29): it declares `cdylib`, and `wasm-pack build` writes a 153 KB `.wasm` with a JavaScript loader and generated TypeScript. `tkf-gpu` has a batched `f32` forward-backward in WGSL and no decoders; its scale is a power of two per state, for a reason `rust/README.md` gives, and its device tests take turns because NVIDIA's driver can hang when one thread destroys a device another is working beside. `tkf-cli` is not started. `rust/README.md` has the detail.
  - **`tkf-train` holds the BDI sufficient statistics** (added 2026-12-29):
    `E[B]`, `E[D]`, `E[S]` from TKF91 counts and the same plus the
    fragment-extension counts `F`/`E` from raw TKF92 chi counts, conformant
    over the `tkf91_stats` (66) and `tkf92_stats` (132) suites, which existed
    as vectors from the start and which no Rust test had read until now. The
    M-steps themselves are not started. **There is no autodiff in Rust**, so
    `scores.rs` evaluates the closed-form derivative table directly, as the
    reference now does, and that is the route the statistics take. `jet.rs`
    carries value and first and second partials in the two rates through the
    same expressions, and **has been reduced to the equal-rate limit alone**,
    where `E[S]` needs second derivatives of log P that `scores.rs` does not
    carry; `tkf91_stats_from_counts` builds a `Jet` only inside that branch.
    It existed because the reference differentiated rather than evaluating the
    closed forms, and most of that reason is gone (see the rule against
    autodiff in the BDI statistics); `tex/lhopital-limits.tex`
    `sec:second-derivatives` now carries the closed forms that would retire the
    rest. An earlier version of this entry said "Do not replace it with
    hand-derived formulas"; the hand-derived formulas are the paper's whole
    point, and that instruction was wrong. While `Jet` stands, its second
    derivatives are read only at `lambda == mu`, so a wrong term there moves 54
    cases and nothing else. **The closed-form M-steps are
    there too** (`mstep.rs`): the kappa-quadratic on the rates and the Beta
    posterior on the fragment extension, pinned by two new suites,
    `m_step_indel` (134) and `m_step_ext` (14), generated on 2026-12-29. The
    rule against gradient ascent and line search applies here as everywhere.
    - **With no data and a flat prior the rate M-step returns
      `lambda == mu == 1e20`**, which is `kappa = 1`, the improper point. Both
      rates come out as `RATE_FLOOR / DENOM_FLOOR`, and the guard meant to
      hold `mu` above `lambda` does nothing because `1e20 + 1e-10` is `1e20`.
      The reference does the same and `degenerate-no-data` pins it; the Rust
      matches rather than repairs, deliberately.
    - **`m_step_indel` reads frozen statistics, not recomputed ones.**
      `MSTEP_STATS` in `generate.py` is a literal table, because `--check`
      regenerates every suite and recomputing `B`, `D`, `S` would put
      `jax.grad` back in the path: two JAX builds agree on `E[S]` to about
      1e-9 absolute, which is poor relative agreement where `E[S]` is small,
      and the M-step divides by it. That failed CI across builds by up to
      1.3e-6 while the M-step itself was innocent, perturbing its inputs by
      one ulp moving its output 3.8e-13 at worst over all 132 cases. The
      stats suites pin counts to statistics and this one pins statistics to
      parameters; no vector needs to pin both.
    - **`jax_enable_x64` is turned on by `generate_all()`, not by importing
      the module.** A script that imports the reference directly and forgets
      it gets float32 gradients and no warning at all. The first version of
      `MSTEP_STATS` was built that way and had `E_B` wrong in the fifth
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
    - **The committed `E[S]` vectors are themselves accurate only to about
      3e-10**, and not only near `lambda == mu`: `slow-delete-only` is at
      `|1 - kappa| = 0.5` and is off by 2.3e-10, delete-heavy cases heading
      the error list whatever their rates, which points at gamma being a
      difference of two nearly equal quantities. The suite declares 1e-10, so
      several cases are compared under a tolerance tighter than the numbers
      themselves. `tkf-train` still meets it everywhere but the 18 near-equal
      `E[S]`, which get 3e-9. `python/checks/near_equal_es_check.py` is the
      standard-library oracle that measured this and CI runs it as a guard.
  - **`tkf-core` now carries the GTR substitution model** (`subst.rs`), so a browser needs no matrix exponential in JavaScript. `GtrFactor` diagonalizes `D^{1/2} Q D^{-1/2}` by cyclic Jacobi once and serves every branch length from the factorization; `expm` is a degree-13 Padé scaling-and-squaring for any matrix, reversible or not, which is the method the JAX reference uses and therefore the one the vectors were generated by. The `gtr_subst` suite (7 cases, tolerance 1e-12) pins the generator, the spectrum, the mean rate and `exp(Qt)` at eight times. LG08 is embedded, checked entry by entry against the reference's copy. **Never reach `exp(Qt)` by diagonalizing `Q` with a general eigensolver**: for a Jukes-Cantor exchangeability the generator is exactly `c(1 pi^T - I)`, so an eigenvalue has multiplicity `A-1` for every `pi`, and discarding the imaginary part of a conjugate pair leaves two bit-identical columns that `inv` turns into NaN without complaint. A non-symmetric `S` and a non-positive `pi` are **refused, not repaired**, for reasons measured in the module header.
  - **`tkf-wasm` is in two layers, and the reason is not style.** `JsError::new` panics off the wasm32 target, so a function that builds one cannot be reached by `cargo test` on the host. Every fallible operation is a plain Rust function returning `Result<T, String>` with a one-line `#[wasm_bindgen]` wrapper that converts; the host tests reach the rejections through the inner layer and `tests/node.mjs` reaches the glue through a real built module. `wasm-bindgen` is that crate's dependency alone, so the two libraries stay dependency-free. One thing there is deliberately not faithful to the reference and is documented rather than approximated: **iterative refinement takes its bipartitions from the caller**, the reference drawing them from a seeded NumPy generator that would have to be reimplemented rather than ported.
  - **`tkf-align`'s DP is scaled, not logarithmic**: each anti-diagonal is divided by its largest entry and the logs accumulate, so no `exp`/`ln` sits in the inner loop. Per-cell scaling does not work, because a Match reads diagonal `k-2` while an Insert and a Delete read `k-1`, so one cell's predecessors carry different accumulated factors. This is the one place the two implementations differ in method; worst disagreement across the 42 DP cases is 2.0e-14 against a 1e-10 tolerance, measured and pinned by `the_dp_agrees_with_room_to_spare`.
  - `band.rs` is adapted from `~/frameup/legacy/rust-vgm/src/band.rs`, which is model-independent window and wavefront arithmetic. Nothing else came from there: the codon model, the frameshift slips, the annotation phase machinery and the genetic code stayed put. That crate's `transitions.rs` reaches β and γ by a different algebraic route and agrees with `tkf-core` to 1e-16 against 60-digit arithmetic, so it is a useful second opinion, independent of the JAX vectors.

**λ=μ is an improper point for the TKF pair HMM, not only for MixFrag's cherry EM.** The transition-to-End column is (1−β)(1−κ), which vanishes identically at κ=1, so the chain never terminates and P(x,y)=0 for every finite pair: the sequence-length process is null recurrent. The reference returns its −1e30 sentinel and a plain-log implementation returns −inf, both being log 0. The `pair_hmm_dp` vectors therefore stop at κ = 1 − 2e-5; the transition matrices at λ=μ are pinned separately, where they are finite.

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
  to within 1e-130 from εt≈40 upward, so the cap does not change a value. Without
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
Accurate to 1.8e-15 over twelve decades of μ and t and sixteen of |1-κ|, and it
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

Two remain. ∂log(1-γ)/∂μ and ∂log γ/∂μ cancel 1/μ against tα/Φ to reach an
O(t²) answer; the Φ repair removed one factor of 1/μt from the loss, so it now
goes as (μt)^-2 rather than (μt)^-3 (fitted p = 1.98 against 3.25) and the error
first passes 100% at μt ≈ 3e-8 where it used to at 3e-6. And γ underflows to 0
once (μ-λ)t is large, so `ratio_gam` saturates its guard.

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

The blast radius is small, and smaller than the review first supposed: the
production statistics path takes its scores by autodiff
(`_wfst_scores_smooth`), `_es_numerator` has no callers at all, and
`train_pfam.py`'s only call sits inside an `if E_S < 0:` logging block, so
`_score_derivatives_general` reaches production through `vjp.py`'s three
backward passes alone. For the same reason **the Φ repair does not yet reach
the statistics**: `_logP_wfst_smooth` still forms 1-α by subtraction and
`jax.grad` differentiates that. `_score_derivatives_limit` also still forms it
by subtraction, and stays that way deliberately, being the independent
transcription of the published equal-rate table that one test reads as a second
opinion.

Two tests went vacuous and were left in place deliberately:
`test_score_derivative_continuity` now measures a jump that is identically
zero, and `test_limit_derivatives_match_numerical_limit` now checks the limit
transcription against an exact general path rather than the reverse.

The vectors still carry both `beta`/`beta_smooth` and `gamma`/`gamma_smooth`,
now equal everywhere; `the_two_forms_are_identical` in
`rust/tkf-core/tests/conformance.rs` fails if a threshold switch comes back.
Every suite holds to 1e-13 with no per-field loosening left.

**`generate --check` compares under its own floor, `CROSS_BUILD_FLOOR = 1e-8`,
and not the suite tolerances.** The two comparisons are not the same guarantee.
The Rust tests read the committed vectors on one machine, so they hold to the
suite's own tolerance; `--check` regenerates the reference, and in CI that
happens under jax 0.12 and numpy 2.6 against vectors generated here under 0.4
and 2.4. E[S] near lambda = mu sets the floor, being a L'Hopital limit in the
second derivatives of log P and so the least well conditioned quantity in the
suites: CI measured gaps of 3.19e-10, 4.44e-10 and 5.69e-10 on values from 0.70
to 5.93, past the 1e-10 suite tolerance. The floor is two orders above that and
still far below any real change, since a changed Viterbi state is a gap of 1.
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
  additions in f32.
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
Regression tests: `TestZeroMassChart` in
`tests/level2_structural/test_dp.py`, and
`an_impossible_machine_yields_no_counts` plus
`a_fragment_that_never_ends_yields_no_counts` in `rust/tkf-align/src/dp.rs`,
where the scaled DP reaches the same condition and refuses outright.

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
1.8e-15. If you believe a closed form genuinely cannot be stabilised, say so and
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
gated L'Hopital switch until they were removed on 2026-12-29.

**Both general routes now take the closed forms** (2026-12-29).
`tkf91_stats_from_counts` and the vmapped `_bdi_general_core` both call
`_wfst_scores`, and `score_derivatives` is pure jnp so the batch path still
vmaps. The two routes agreed to 3e-15 before the switch, and the closed form
is about 38x cheaper per scalar call, since it traces nothing. **What remains
on `jax.grad` is the equal-rate limit alone**: `_es_limit_analytic` and
`_bdi_limit_core`, which need the second derivatives of log P.
`ES_LHOPITAL_THRESHOLD` is 1e-10, so that branch is reached only within
|1-kappa| < 1e-10. `tex/lhopital-limits.tex` now carries the closed forms that
would retire it, under `sec:second-derivatives`.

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
`NEAR_EQUAL_ES_TOL` fall from 3e-9 to 5e-10. `Jet` survives for the
equal-rate second derivatives alone, and `tkf91_stats_from_counts` builds one
only inside that branch.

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

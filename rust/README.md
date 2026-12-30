# Rust implementation

In progress. The JAX implementation in
`python/` stays the reference; this is a port, and it is checked against
the reference rather than against itself.

```bash
cd rust
cargo test --all                                # unit tests and conformance
cargo clippy --all-targets -- -D warnings
cargo build --all --target wasm32-unknown-unknown --release

# The loadable module, and the boundary tests that need it
cd tkf-wasm
wasm-pack build --target web --release                      # for a page
wasm-pack build --target nodejs --release --out-dir pkg-node
node tests/node.mjs
```

## What exists

| Crate | What it holds | State |
|---|---|---|
| `tkf-core` | BDI primitives, TKF91 and TKF92 transition matrices, the GTR substitution model | done, conformant |
| `tkf-align` | emissions, banded forward-backward, posteriors, Viterbi, MEA, consistency | all four decoders done and conformant; the memory policy is still unchecked |
| `tkf-wasm` | the WebAssembly surface over the two above | done; emits a 146 KB module with generated TypeScript |
| `tkf-train` | BDI sufficient statistics and the closed-form M-steps | done and conformant over 346 cases: the statistics, the kappa-quadratic on the rates, and the Beta posterior on the fragment extension |
| `tkf-gpu` | batched forward-backward through `wgpu`, native and WebGPU from one shader | started: log-likelihoods, posteriors and expected transition counts, checked on Vulkan and, as a wasm module, on Dawn, the WebGPU in Chrome, though not yet in a browser. No decoders yet |
| `tkf-cli` | the `tkf` command | not started |

### The M-steps are closed form, and stay that way

Nothing in `tkf-train::mstep` iterates, searches a line, or calls an
optimizer, and a failing test is never a reason to add one. The rates come out
together from the root in `(0, 1)` of a quadratic in `kappa`; the fragment
extension is a Beta posterior mean. Both are transcribed from the reference
including its rearrangements, which are not cosmetic either: the textbook forms
lose the root as `b` approaches zero, where a `b` of one rounding unit returns
`lambda = 0`, and lose digits near `b = -L`, which is where fits sit. Worst
disagreement across the 134 rate cases is 3.4e-16, and across the 14 extension
cases exactly zero.

One boundary is matched rather than repaired, and is documented where a caller
will see it. With no data at all and a flat prior, every augmented statistic is
zero, both rates come out as `RATE_FLOOR / DENOM_FLOOR = 1e20`, and the guard
meant to keep `mu` above `lambda` does nothing, because `1e20 + 1e-10` is
`1e20` in f64. The result is `kappa == 1` exactly, the improper point. The
reference does the same arithmetic in the same order and the
`degenerate-no-data` vector pins it. A port that quietly disagreed with the
reference on a boundary would be worse than one that agrees and says so;
reaching it takes no data whatsoever.

### Derivatives without autodiff

The statistics `tkf-train` produces are score functions: `E[S]` is a quotient
of `dlogP/dlambda` and `dlogP/dmu`, and at `lambda == mu` that quotient is 0/0
and its limit needs `d2logP/dlambda2` and `d2logP/dlambda dmu` as well.

The first two come from `tkf-train::scores`, which evaluates the closed-form
derivative table directly. That is the whole point of the port. The reference's
claim is that these statistics have closed forms as functions of the transition
counts, and a language without autodiff is where the claim has to pay off; the
reference evaluates the same expressions, so the two agree without either
having to differentiate anything. No branch on `lambda == mu` appears there and
none is needed: over a common denominator the `1/eps` poles cancel
symbolically, and `r = expm1(u)/u` and `h = (e^u - 1 - u)/u^2` take their
values 1 and 1/2 at `u = 0`.

The second derivatives come from `score_second_derivatives` in the same module.
Only two are needed, `d2/dlambda dmu` and `d2/dlambda^2`, and nothing purely in
`mu`, so the table carries two entries per group. `tex/lhopital-limits.tex`
`sec:second-derivatives` is the derivation.

`tkf-train::jet` is what they replaced, and it was kept rather than deleted. A
`Jet` holds a value and its first and second partials in the two rates, every
operation propagates them by the chain and product rules, and beta and gamma
are written once over that type. That made it a faithful stand-in for the
reference's autodiff while the reference still differentiated; now that neither
does, it is an independent oracle instead, propagating partials through the
expression tree where `scores` evaluates limit formulas in `s = mu t` alone.
The two share no algebra, which is the point:
`the_second_derivatives_agree_with_finite_differences` compares them at 1e-9,
and differentiating beta and gamma by hand through the `expm1`
reparameterization, twice, is exactly the kind of algebra that is wrong in one
term and passes most of the suite anyway. It is gated behind `cfg(test)`, so
nothing in production reaches it.

Two details there are not stylistic, and both were measured against 60-digit
decimal arithmetic rather than argued:

- **Jet division forms its value as a true `a / b`**, not as `a * (1/b)`.
  Gamma is `1 - mu beta / (lambda Phi)`, so a small gamma cancels two digits
  off the leading one and multiplies beta's last-bit error by about a hundred.
  The reciprocal form alone put gamma 1.5e-14 off `tkf-core`'s own value.
- **The Taylor branch of `expm1_ratio` divides by its constants** rather than
  multiplying by their reciprocals, and associates left to right, because the
  reference does. One sixth is not a binary fraction, and this branch is
  reached exactly when the rates are close, which is where the exposure
  numerator cancels five digits. Horner, or `* (1.0/6.0)`, measured six times
  worse.

Together those took the crate from 3.1e-9 to 5.9e-10 of summed scaled error
against 60-digit arithmetic on the near-equal cases, against the reference's
own 5.4e-10. On two of the six it is the more accurate of the two.

`python/checks/near_equal_es_check.py` is the oracle: standard library only,
no package imports, and it forms beta as the textbook quotient rather than the
rearrangement, so it shares no algebra with what it judges. It reports that the
committed `E[S]` vectors on the approach to equal rates are off by up to
5.4e-10, and that away from it they hold to 5.2e-13, so the error is confined
to small `|1 - kappa|`. CI runs it as a guard.

This paragraph said the opposite until 2026-12-29, citing `slow-delete-only` at
`|1 - kappa| = 0.5` as off by 2.3e-10 and concluding that delete-heavy cases
head the list whatever their rates. That was measured before the closed forms
replaced autodiff in the reference, and re-running the check does not reproduce
it. Run it rather than quoting this.

`tkf-core` and `tkf-align` depend on nothing outside `core` and `std`'s
float math, which is the discipline `machineboss/rust/fused-plan7` sets and
the reason the wasm build needs no shim. `serde_json` is a dev-dependency
only, for reading the vectors.

Compiling for `wasm32-unknown-unknown` is not the same as producing a module
a browser can load, and for a long time this workspace did only the first.
Neither library declares a `[lib] crate-type`, so the wasm32 build emits
`libtkf_core.rlib` and `libtkf_align.rlib` and no `.wasm` at all; read the
`cargo build --target wasm32` step in CI as checking that the code holds no
assumption that target breaks, which is all it ever did.

**`tkf-wasm` is what emits the module.** It declares `cdylib`, so
`wasm-pack build` writes a 146 KB `.wasm` with a JavaScript loader and
generated TypeScript declarations. It is also where `wasm-bindgen` lives,
and the only place: the two libraries stay dependency-free and know nothing
of a browser, so they remain usable from a native binary, from Python
through ctypes, and from a plain `cargo build`. Everything in `tkf-wasm` is
conversion between their Rust types and what JavaScript can hold; no
algorithm is implemented there.

That crate is in two layers for a reason worth knowing before editing it.
**`JsError::new` panics on a non-wasm target**, so a function that builds one
cannot be reached by `cargo test` on the host. Every fallible operation is
therefore a plain Rust function returning `Result<T, String>`, with a
one-line `#[wasm_bindgen]` wrapper that converts. The host tests exercise the
rejections through the inner layer; `tests/node.mjs` exercises the generated
glue against a real built module, which is the only way to check that a
rejection arrives in JavaScript as a thrown exception and that a
`Float64Array` comes back the length it should.

One thing in `tkf-wasm` is deliberately not faithful to the reference, and is
called out rather than approximated: **iterative refinement needs its
bipartitions supplied by the caller**. The reference draws them from a seeded
NumPy generator, and reproducing that stream from Rust would mean
reimplementing the generator rather than the algorithm under test.
`progressiveMea` therefore performs the progressive pass alone, which is
exact and needs no randomness, and `refine` takes the bipartitions as an
argument.

`tkf-align` is one level up in generality from `tkf-core`, deliberately.
`tkf-core` deals in `[[f64; 5]; 5]`, because TKF91 and TKF92 have exactly
five states; everything in `tkf-align` is runtime-sized, because MixDom has
`5NK+2`, which is 12 for the `d2f1` model this repository ships and 27 for
`d5f1`.

### The DP is scaled, not logarithmic

Each anti-diagonal is divided by its own largest entry and the logs of the
divisors accumulate, so there is no `exp` or `ln` in the inner loop, only
one correction per advance class per diagonal. Per-**cell** scaling does not
work here: a Match at `(i, j)` reads diagonal `k-2` while an Insert and a
Delete read `k-1`, so one cell's predecessors carry different accumulated
factors. Per-diagonal scaling keeps that difference to a single known ratio.

The reference works in logs, so this is the one place the two
implementations differ in method rather than in arithmetic. Across all 42
conformance cases, comparing the log partition function, every posterior and
every expected transition count, the worst disagreement is **2.0e-14**
against a tolerance of 1e-10. `the_dp_agrees_with_room_to_spare` measures
that and fails if it ever comes within a factor of ten of the bound, so the
tolerance is held to a measurement rather than to taste.

### On a GPU the scale belongs to the state

WGSL has no `f64`, so `tkf-gpu` works in `f32`, and there the scaling above
loses the answer. Dividing a diagonal by its largest entry leaves the others to
fit in what range remains, 87 nats. Put a 100-residue domain at the end of a
500-residue sequence and the cells of the right alignment, ones with posteriors
above 0.01, lie up to 89.5 nats below the largest entry of their diagonal. They
would become zero, and the sweep would report some other alignment without
complaint.

So in `tkf-gpu` every state of every cell carries its own power of two. The
section above says per-cell scaling does not work, and for a real-valued factor
it does not: the predecessors of a cell would each need a different correction,
and each correction would round. A power of two is exact whatever its size, so
here the correction is a subtraction of integers. It also needs no maximum over
the diagonal, which on a GPU would be a second pass per step.

One exponent per cell is not enough, though it was the first version. The
states of a cell can drift apart without limit when the machine is a mixture
whose parts cannot reach each other. With a slow and a fast TKF92 side by side,
and 100 conserved residues followed by 400 diverged ones, the slow part led by
so much that the fast one, which wins in the end, had been rounded to zero: the
log-likelihood came back 169 nats wrong. `a_state_may_fall_far_behind_and_win`
pins that case.

What remains is `f32` rounding. The worst disagreements, on the 42 reference
cases and on pairs of up to 600 residues against `tkf-align`:

| | reference cases | long pairs | allowed |
|---|---|---|---|
| log-likelihood | 7.3e-7 | 1.5e-5 | 1e-4 |
| posterior | 3.6e-7 | 5.6e-6 | 2e-5 |
| expected transition count | 7.7e-7 | 8.5e-4 | 2e-3 |

It grows with length, and past a few thousand residues it exceeds what the
tests allow: for 6000 residues against 1, the log-likelihood is off by 2.1e-4
and a count of 6000 by 0.01; for 3 against 20000, a posterior by 3e-5 and a
count of 20000 by 0.03.

`cargo run --release -p tkf-gpu --example throughput` times it: 64 pairs of 300
residues take 74 ms on an RTX 2080 Ti, posteriors read back included, against
3.7 s for `tkf-align` on one core.

The device tests skip themselves where there is no GPU. Set
`TKF_GPU_REQUIRED=1` to make that a failure, as CI does.

Make one `Gpu`, share it by reference, and drop it before the process exits.
NVIDIA's driver (seen with 545.23) has three faults at teardown, and each needs
something different: unloading it crashes the threads that used it, so the crate
keeps one `wgpu::Instance` for the life of the process; dropping a device while
another thread uses the driver can hang, so the tests take turns; and a device
still alive at exit can crash it, so a `Gpu` does not belong in a `static`.

### Viterbi is max-plus, so it stays in logs

Decoding takes the maximum over paths rather than the sum, and a maximum of
terms needs no scaling to stay in range: the logs simply add. So `viterbi.rs`
shares the band, the emissions and the state typing with the
forward-backward, and none of the per-diagonal scaling. It stores one number
per cell, the winning predecessor state, because the predecessor cell follows
from the destination state's type.

Two conventions decide whether a port agrees, and both are pinned by
vectors. **Ties go to the lowest state index**, because the reference picks
its winner with `argmax`, which takes the first maximal entry, where Rust's
`Iterator::max_by` takes the last; the loops here compare with a strict `>`.
**The maximum runs over every predecessor state**, Start and End included,
which is what lets the cells next to the origin work: the Start row alone
holds zero while the rest hold the sentinel.

The 42 TKF cases do not in fact produce any ties, which was established by
flipping the rule and watching every one of them keep passing. The suite
therefore carries a 43rd case, `tied-match-states`, which splits TKF91's
Match state into two exactly interchangeable copies so that every match cell
ties. With the rule flipped that case fails and the others do not, so the
convention is pinned rather than merely documented.

### MEA charges nothing for a gap

Maximum expected accuracy maximizes the summed posterior of the residue pairs
it commits to, and there is no gap penalty, no open-and-extend and no gap
factor. One consequence reverses an expectation and is worth stating before
anyone reads the code: with an all-zero score matrix the DP returns a **full
diagonal matching** rather than an empty one, because a diagonal step scores
the same as a skip and ties go to the diagonal. The gap factor that appears
elsewhere in the reference belongs to sequence annealing, a different decoder,
and must not be carried over.

A profile-profile score is an unweighted sum over cross-group sequence pairs
with no denominator, so entries exceed one freely. Nothing clamps or
renormalizes them, and a port that stores them in a probability type is wrong.
A sequence pair with no posterior contributes zero in silence, which is the
common case rather than the exceptional one.

Two orderings decide most of the output, and both are pinned by vectors that
fail when they are flipped. **The DP's ties go diagonal, then up, then left**;
flipping that order fails the `all-zero` case. **UPGMA takes the least
distance, and on a tie the pair inserted first**, which is what Python's `min`
over a dict gives; the insertion order starts lexicographic and then gains
each merge's new cluster at the end, which is why the live distances are a
`Vec` here rather than a map. Flipping that fails both the pure-tie matrix and
one of the end-to-end cases.

### What is an argument here rather than a draw

The reference draws its refinement bipartitions from numpy's MT19937, and
agreeing with it bit for bit would mean porting that generator. So
`progressive_mea` takes the bipartitions as an argument, and the vectors carry
the reference's own draws, made by the same numpy calls with the same seed. A
caller in production supplies whatever it likes. The guide tree is handled the
same way: `upgma_order` is available and `progressive_mea` takes the merge
list, so the tree and the merge are checked apart.

Every refinement round is accepted. There is no keep-or-reject test, because
the previous alignment is itself feasible for the DP, so the objective cannot
fall.

### The consistency transform, and what a port gets wrong

Each pair's posterior is re-estimated from what every other sequence says about
it. Four parts are easy to get wrong and each is pinned.

The direct term is counted **twice**, standing for the two witnesses `z = x`
and `z = y` whose products are the identity times the pair. Counting it once
halves the weight of the direct evidence against ProbCons and MUSCLE 5, which
is what the reference did until 2026-11-07. Flipping it fails `two-seq` with
0.425 against 0.85, exactly half.

Rounds are **synchronous**: round `k+1` reads only round `k`'s matrices. The
difference from an in-place variant appears *within* a single round, not only
across rounds, because a pair transformed later in a round would read an
earlier pair's new value. Five of the nine cases measure a gap large enough to
catch it, from 8e-2 up to 3e4 at five rounds, and each case carries its
measured `in_place_gap` so a reader can tell which ones settle the question.
The four reporting zero have no witness product at all, so they cannot.

Witnesses are the sequences **present in the supplied pairs**, ascending, not
`0..n`, and one connected to only a single side contributes nothing.

The divisor is the **full sequence count**, not the contributing witnesses and
not `n - 2`, and nothing is renormalized afterwards. Total mass falls from
round to round, which is the operator as defined rather than drift to correct.
The transform is deterministic but not idempotent.

One further point is a definition rather than an optimization: the reverse
orientation is stored as the transpose of the forward one, never recomputed.
Recomputing agrees only to about 1e-16, because `(AB)^T` and `B^T A^T` sum in
different orders, and callers rely on exact symmetry.

### lambda = mu is improper, and no DP case covers it

The transition-to-End column is `(1 - beta)(1 - kappa)`, which vanishes
identically at `kappa = 1`. The chain then never terminates and `P(x, y)` is
zero for every finite pair: the sequence-length process is null recurrent.
The reference reports its `-1e30` sentinel there and this crate reports
`-inf`, and since both are log 0, pinning the point would pin one sentinel
against another. The vectors go as close as `kappa = 1 - 2e-5` instead. The
transition matrices at `lambda = mu` are pinned, by `tkf-core`, where they
are finite and meaningful.

## How agreement with the reference is checked

`python/tkfmixdom/conformance/` generates JSON vectors from the JAX
implementation: inputs, expected outputs, and the tolerance each suite
holds to. `tkf-core/tests/conformance.rs` reads them directly. No Python
runs at `cargo test` time, and no JAX, so the check works in a Rust CI job
with no scientific stack installed.

275 cases across five suites today. Regenerate them with

```bash
cd python && python -m tkfmixdom.conformance.generate
```

and the reference's own test, `test_conformance_vectors.py`, fails if the
committed vectors stop matching the code they came from. A change in the
numerics therefore shows up as a changed vector file in the diff.

## Two places this crate used to differ from the reference

Both are closed: the reference adopted this crate's form in each case, so
the two now agree to the last bit at every case in the vectors. The history
is kept because it is the reason the vectors carry two fields for the same
quantity, and because a port that silently disagrees with its reference is
indistinguishable from a broken one.

**The equal-rate window, closed.** The reference's public `tkf_beta` and
`tkf_gamma` used to switch to the exact `lambda == mu` limit whenever
`|1 - kappa| < 1e-4`, so inside that window they returned the limit rather
than the value at the `kappa` they were given, which at `kappa = 0.99998`
cost 6.6e-7. This crate instead used

```text
beta = lambda t r / (mu t r + 1),   r = expm1(eps t) / (eps t),  eps = mu - lambda
```

which is not an approximation: it is the textbook quotient rearranged,
since `eta - alpha = alpha eps t r` and `mu eta - lambda alpha =
alpha eps (1 + mu t r)`. It is also defined at `eps = 0`, where `r = 1`
gives the limit, so one expression covers both regimes. 50-digit arithmetic
puts it within 7e-18 of the truth at that point against the window's
6.6e-7.

The reference adopted this form on 2026-12-28, so the two implementations
now agree to the last bit and the vectors' `beta` and `beta_smooth` are
equal everywhere. `the_two_forms_are_identical` is the guard: it fails if a
threshold switch ever comes back.

**`1 - alpha`, also closed.** `gamma` divides by it, and the reference
formed it as `1.0 - exp(-mu t)`, which cancels for small `mu t`; this crate
forms it as `-expm1(-mu t)`. At `mu t = 5e-6` the two differed by 2.2e-12,
enough that `gamma` and the D row of each transition matrix carried their
own looser tolerance. The reference now forms it the same way, the override
is gone, and every suite holds to 1e-13 with nothing loosened anywhere.

**What the agreement cost.** Two bugs in this crate, both found by adding
the case that would catch them rather than by reading the code. `zero-time`
caught `tkf_gamma` returning 1 at `t = 0`, the far end of the interval from
the limit, because it clamped the vanishing denominator instead of
returning the limit. `overflow-regime` caught `tkf_beta` returning NaN once
`(mu - lambda) t` passes 709.78 and `exp_m1` overflows; both sides now cap
the argument at 300, where `beta` is already `lambda/mu` to within
1e-130.

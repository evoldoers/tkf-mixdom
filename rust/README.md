# Rust implementation

Stage 3 of `RELEASE_PLAN.md`, in progress. The JAX implementation in
`python/` stays the reference; this is a port, and it is checked against
the reference rather than against itself.

```bash
cd rust
cargo test                                      # unit tests and conformance
cargo build --target wasm32-unknown-unknown --release
```

## What exists

| Crate | What it holds | State |
|---|---|---|
| `tkf-core` | BDI primitives, TKF91 and TKF92 transition matrices | done, conformant |
| `tkf-align` | pair HMM, forward-backward, MEA | not started |
| `tkf-train` | sufficient statistics and M-steps | not started |
| `tkf-gpu` | `wgpu` backend, native and WebGPU from one shader set | not started |
| `tkf-cli` | the `tkf` command | not started |

`tkf-core` compiles for `wasm32-unknown-unknown` today. It depends on
nothing outside `core` and `std`'s float math, which is the discipline
`machineboss/rust/fused-plan7` sets and the reason the wasm build needs no
shim. `serde_json` is a dev-dependency only, for reading the vectors.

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

## Two places this crate deliberately differs from the reference

Both are documented in the vectors themselves, and both make this crate
the more accurate of the two. They are recorded here because a port that
silently disagrees with its reference is indistinguishable from a broken
one.

**The equal-rate window.** The reference's public `tkf_beta` and
`tkf_gamma` switch to the exact `lambda == mu` limit whenever
`|1 - kappa| < 1e-4`, so inside that window they return the limit rather
than the value at the `kappa` they were given. At `kappa = 0.99998` that
costs 6.6e-7, which 50-digit arithmetic confirms. This crate uses the
reparameterization

```text
beta = lambda t r / (mu t r + 1),   r = expm1(eps t) / (eps t),  eps = mu - lambda
```

which is exact at `lambda == mu` and accurate either side of it, with no
window at all. The reference has that form too, as `_tkf_beta_smooth`, and
uses it on its gradient path; the vectors carry both values, and this
crate is checked against the accurate one. Outside the window the two
agree and the crate is checked against both.

**`1 - alpha`.** `gamma` divides by it, and the reference forms it as
`1.0 - exp(-mu t)`, which cancels for small `mu t`. This crate forms it as
`-expm1(-mu t)`. At `mu t = 5e-6` the two differ by 2.2e-12, and the
accurate one is nearer the truth, so `gamma` and the D row of each
transition matrix carry their own looser tolerance in the vectors rather
than the whole suite being loosened to cover a difference that affects one
quantity.

Neither is fixed in the reference here: `bdi.py` is not changed without
review, by the project's own rule.

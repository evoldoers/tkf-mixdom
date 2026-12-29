# Conformance vectors

Generated. Do not edit by hand.

```bash
cd python && python -m tkfmixdom.conformance.generate
```

Each file holds one suite: the inputs, the answers the JAX reference gives,
and the tolerance an implementation has to meet. `manifest.json` lists the
suites with their case counts and tolerances.

`tests/level4_rigorous/test_conformance_vectors.py` regenerates these and
fails if they no longer match the reference, so a change in the numerics
appears as a changed file in the diff rather than as a silently passing
test in another language. That test also checks a few cases against closed
forms worked out by hand, so a wrong reference cannot be frozen in and
declared correct by agreeing with itself.

`rust/tkf-core/tests/conformance.rs` reads these files directly. Nothing
runs Python at `cargo test` time.

## Fields that need reading carefully

`bdi_primitives` emits `beta` and `gamma`, which are what the reference's
public API returns, and `beta_smooth` and `gamma_smooth`, which come from
the reparameterization with no equal-rate branch. They are now the same
function and so the four fields agree to the last bit; both are kept so
that a port can check the agreement, and `rust/tkf-core` fails if they ever
part again. Until 2026-12-28 the public pair switched to the `lambda == mu`
limit throughout `|1 - kappa| < 1e-4` and the two differed by 6.6e-7 there.

Two cases are degenerate and are in this suite alone, since a DP at `t = 0`
has no indel history to score. `zero-time` pins `gamma = 0`, the limit of a
0/0 whose other end is 1; `overflow-regime` pins `beta = lambda/mu` where
`(mu - lambda) t` is past the overflow point of `exp`. Each caught a
genuine error in the Rust port when it was added.

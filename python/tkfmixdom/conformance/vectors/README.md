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
public API returns, and `beta_smooth` and `gamma_smooth`, which come from a
reparameterization with no equal-rate branch. The two disagree by about
7e-7 inside `|1 - kappa| < 1e-4`, where the public API substitutes the
`lambda == mu` limit. **Port the smooth form** and check against
`beta_smooth`. See `rust/README.md`.

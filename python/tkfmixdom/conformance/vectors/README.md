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

`gtr_subst` is the only suite whose two sides take **different routes to the
same matrix**, and reading its tolerance as a bound on the port's accuracy gets
it backwards. The reference exponentiates the generator by Pade
scaling-and-squaring; a port serving a phylogenetic tree diagonalizes the
symmetric similarity `D^{1/2} Q D^{-1/2}` once and then scales the eigenvalues,
because the factorization is what gets reused across branch lengths. The suite
therefore pins the matrix and not the method, at 1e-12 rather than the 1e-13 of
the closed forms.

The whole of that looseness is the reference's. The worst gap across the suite
is 5.013e-13, at `jc69-a2` and `t = 5`. Against the exact Jukes-Cantor closed
form, which neither method uses, the reference's Pade is off by 5.013e-13 there
and `rust/tkf-core`'s symmetric route by 1.1e-16. Scaling-and-squaring is at its
weakest exactly at that point: `exp(Qt)` is approaching a singular matrix, one
squaring is required, and the Pade denominator is poorly conditioned on the way.

The suite pins eigen*values* and never eigen*vectors*. A degenerate eigenvalue
has no unique eigenbasis, so an implementation can be exactly right and still
disagree about the basis; what is checkable is the spectrum, the generator the
factorization reassembles, and the kernel itself, and all three are pinned. The
eigenvalues are also the one field here the JAX reference does not compute, the
reference having no eigendecomposition at all: they come from
`numpy.linalg.eigvalsh` applied to the symmetric similarity, which is an
independent implementation of a uniquely defined quantity.

The three `jc69` cases carry the suite. With every off-diagonal entry of `S`
equal, the generator is exactly `c (1 pi^T - I)`, so an eigenvalue has
multiplicity `A - 1` **for every `pi`**: the degeneracy is structural, not an
artifact of a chosen alphabet or frequency vector. An implementation that
reaches `exp(Qt)` by diagonalizing `Q` itself with a general eigensolver fails
these and passes nearly everything else. That was a live defect in the sibling
project until 2026-12-29, where at twenty letters it produced rows of `exp(Qt)`
summing to 25 and entries of -8, silently. `lg08` is the amino-acid model the
Pfam fits actually hold fixed, so a port that passes the synthetic cases and
fails that one passes nothing that matters.

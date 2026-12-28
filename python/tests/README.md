# Tests

**2532 tests** across 6 levels + benchmarks, of which 1782 run by default. See [TESTING.md](TESTING.md) for full documentation.

## Quick Start

```bash
cd python
pytest                               # levels 1-4 + benchmarks (default)
pytest tests/level1_smoke/           # fast smoke tests
pytest tests/level2_structural/      # structural property tests
pytest tests/level3_thorough/        # thorough cross-validation
pytest tests/level4_rigorous/        # rigorous gradient equivalence
pytest tests/benchmarks/             # performance benchmarks
pytest --override-ini="addopts="     # run everything including levels 5 & 6
pytest -m glacial                    # the 391 tests in slow files, deselected by default
```

## Directory Structure

| Directory | Level | Tests | Description |
|-----------|-------|-------|-------------|
| `level1_smoke/` | 1 | 198 | Runs without error, returns finite values |
| `level2_structural/` | 2 | 492 | Property-based (row sums, monotonicity, bounds) |
| `level3_thorough/` | 3 | 1020 | Cross-validation, algorithm correctness, statistical |
| `level4_rigorous/` | 4 | 302 | Gradient equivalence (autodiff vs analytic) |
| `level5_gpu/` | 5 | 141 | GPU/matrix-accelerated (large batches, excluded by default) |
| `level6_stochastic_fail/` | 6 | 218 | Stochastic/seed-dependent (failures expected, excluded by default) |
| `benchmarks/` | - | 24 | Performance benchmarks |
| `tests/` (top level) | - | 137 | Model reductions, path-sum identities, MixFrag EM |

## Speed tiers

Each test gets one of `fast`, `medium`, `slow`, `glacial` from a table of
file *basenames* in `tests/conftest.py`, and the default run deselects
`glacial`. Two things to know before adding a test file:

- A file in none of the lists is marked `fast`. A heavy new file is
  therefore mislabeled by default, with nothing to catch it:
  `test_tkf92_vbem.py` was marked fast while running over two hours, which
  is how it came to stall the whole suite.
- The table is keyed by basename, not path, so moving a file between level
  directories keeps its tier, and two files sharing a name share a tier.

When adding a file that takes more than a few seconds, put its basename in
the matching list. To check one against its budget without a plugin:

```bash
time timeout 300 pytest tests/level3_thorough/test_foo.py -q
```

## Levels 5 & 6: Not in Standard Suite

**Level 5 (GPU):** Tests with large batches of independent DP runs
(alignment recovery, tree discrimination, factored DP dense solves)
that are impractical on CPU. These may hang or timeout without GPU hardware.

**Level 6 (Stochastic, expected fail):** Tests with seed-dependent
assertions — Baum-Welch convergence, E-step vs Gillespie simulation,
fit pipeline. Failures indicate statistical bad luck, not bugs. These
include tests that were formerly in `level3_thorough/statistical/` but
proved too flaky for CI.

Both are excluded from the default `pytest` run via `conftest.py` `--ignore` addopts.
Run explicitly with `pytest tests/level5_gpu/` or `pytest tests/level6_stochastic_fail/`.

# Slow tests: resolved by speed markers, not by a level7 directory

This file proposed moving tests over 20 minutes into `tests/level7_slow/`.
That proposal predates the per-test speed markers, which now do the same job
without a fourth exclusion directory, so it was closed in favour of them.

## What was actually done

Every test carries one of `fast`, `medium`, `slow`, `glacial` (see
`pyproject.toml`), and the default run deselects `glacial`:

```toml
addopts = "--ignore=tests/level5_gpu --ignore=tests/level6_stochastic_fail -m 'not glacial'"
```

The markers were already declared, and `glacial` was already documented as
"nightly only", but nothing enforced it: a plain `pytest tests/` ran all 22
glacial tests and took over an hour. It now collects 2232 of 2254 and
deselects those 22. They are still reachable:

```bash
pytest -m glacial            # the 22 deselected tests
pytest -m "glacial or slow"  # 188 tests
```

A command-line `-m` overrides the one in `addopts`, so no other invocation
is affected.

## Where the glacial tests live

| Test file | Glacial tests |
|-----------|---------------|
| `tests/benchmarks/test_benchmark.py` | 15 |
| `tests/level3_thorough/test_scfg_compose.py` | 7 |

The two other files this proposal named, `test_distillation_threeway.py` and
`test_maraschino_nfrag.py`, are in `level6_stochastic_fail/` and were already
excluded.

## Collection error fixed alongside

`level6_stochastic_fail/test_distillation_threeway.py` loaded `maraschino.py`
through `os.path.join(dirname(__file__), '..', 'maraschino.py')`. It needs
two levels up, as its level3 sibling has. Being in an excluded directory, the
error surfaced only when collecting with `--override-ini="addopts="`. Its 44
tests now collect, taking the full suite to 2613.

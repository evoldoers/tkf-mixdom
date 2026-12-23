# Reference implementation + conformance battery for `misc/viral-genome-mixdom.tex`

**This is the normative comparator for implementers of the spec.** It is a
standalone numpy/scipy transcription, written to mirror the LaTeX equation by
equation, so that the checks test the **spec**, not some other construction. It
is deliberately not part of the `tkfmixdom` package and is not imported by it.

It is a *correctness* oracle, not a performance model: there is no wavefront
layout, no context tables and no batching (spec §12), so do not use its timings
to size anything. A new implementation should reproduce the numbers in spec
§14, and should read §14.1 for what the battery does **not** cover.

| file | contents |
|---|---|
| `vgm.py` | genetic code, HKY85 / modified GY94 exchangeabilities, block matrix exponential, stable TKF factors, the collapsed region machine, the 14-state reduced machine, emission tables, a reference (scalar) forward-backward |
| `fb.py` | vectorised forward-backward with band / annotation masks (the production path) |
| `annot.py` | annotation and band mask construction (spec §7.4, §7.5) |
| `alphabet.py` | the packed annotation + ambiguity character encoding (spec §7.6): the 16-token alphabet, the 15 characters, synonyms, IUPAC rejection |
| `validate.py` | input validity (spec §7.8): the regex, the linear-time reachable-set automaton that should be run instead, and the unit decomposition |
| `mea.py` | the two consistency transforms (`consistency_blind` on the scalar posterior, `consistency_frame` within each label -- different return types, deliberately not one flagged function), profile MEA DP, and the frame-preserving decoder (spec §11.6–11.7) in both the unit and automaton forms, plus the insufficient column-phase form kept as a negative control |
| `resolve.py` | E-step count resolution: ghost restoration, TKF92 fragment resolution, BDI sufficient statistics (spec §8.2–§8.4) |
| `scores.py` | closed-form stable d/dlog(lambda, mu, t) of the six TKF factors (spec App. A.1) |
| `mstep.py` | kappa-quadratic, Holmes-Rubin O(A^3) bridges, HKY / GY eta-quadratic / pi M-steps (spec §9) |
| `em.py` | one EM iteration (per-pair-t correct) |
| `simulate.py` | forward sampler from the generative definition (spec §2.1) |
| `brute.py` | **independent** generative path: region-decomposition enumeration with power iteration instead of the closed-form renewal factor |
| `hp.py`, `gamma_stable.py` | 50-60 digit mpmath references for the factor derivatives |
| `common.py` | random models / sequences for the checks |
| `check1.py` … `check8.py`, `check_fb.py` | the conformance battery tabulated in spec §14 |

Run (needs numpy, scipy, mpmath):

```
python check1.py      # chain rule, row stochasticity, Z vs brute force
python check2.py      # every resolved count == its score derivative,
                      #   plus the negative control with ghost restoration off
python check3.py      # factor derivatives, Q(t), Newton on log t
python check4.py      # bridges, kappa-quadratic, HKY/GY/pi M-steps
python check6.py      # annotation masks partition the path space; bands
python check8.py      # the encoded alphabet; accessible contexts under ambiguity
python check9.py      # validity regex vs automaton; the frame-preserving MEA
python check7.py      # anti-diagonal scaling (spec sec:scaling) vs unscaled FB
python check_fb.py    # vectorised FB == reference FB
python check5.py 300 30   # simulate-and-recover EM (slow: ~10 s/iteration)
python check5.py 60 12 pi # ... with pi fitted too, from a deliberately wrong start
```

Deliberate properties of the battery, do not "simplify" them away:

* `check2.py` ends with a **negative control** that disables ghost restoration
  (spec eq:ghost); it asserts the score identities *break*. A battery where
  that passes is not testing the ghost term.
* `check2.py` perturbs the `J^G` entries with the **largest** expected counts.
  Perturbing an arbitrary codon pair compares 0 against 0.
* `check1.py` parameter set 3 has `lam_G = mu_G` (`kappa_G = 1`): the G type is
  dead but `Z > 0`, so the comparison is not vacuous. Setting *both* types
  degenerate would make `Z = 0` on both sides.
* `check6.py` asserts the narrow-band `Z` is strictly **less** than the full
  `Z`. A band-construction bug that widens the band to the whole matrix gives
  exactly 1.0 and otherwise looks like a pass.
* `check3.py` differences the closed-form *first* derivative to test the
  second; differencing `log P` twice is round-off limited at ~1e-5 on the
  64x64 GY generator.

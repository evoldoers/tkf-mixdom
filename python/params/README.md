# Reference indel parameters

Two fits, both by the summarised-count cherry EM
(`tkfmixdom/scripts/train_mixfrag_cherry_em.py`) on the Pfam v1 train split:
19,660 usable families, 361,930 cherries, with LG08 substitution held fixed
and the indel and fragtype parameters fit.

| File | Model | λ | μ | Fragment extension |
|---|---|---|---|---|
| `best/cem_tkf92_pfamTrain.npz` | TKF92 | 0.0311 | 0.0317 | r = 0.674 |
| `best/cem_mixfrag_F2_pfamTrain.npz` | MixFrag, F=2 | 0.0339 | 0.0347 | r = 0.414 (70%), 0.860 (30%) |

Each `.npz` has a sibling `.json` carrying the EM history, and the F=2 fit has
a `_MANIFEST.md` recording how it was produced.

At F=1 MixFrag reduces **exactly** to TKF92, so both were fit by the identical
EM and priors on identical count tensors and the comparison is matched. F=2
improves held-out validation log-likelihood on 2,161 families by about 9,900
nats, well beyond the two-extra-parameter penalty.

Training-run checkpoints and sweep outputs are not here and are not in git.

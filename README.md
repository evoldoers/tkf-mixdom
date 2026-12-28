# tkf-mixdom

Closed-form Baum-Welch for TKF-family models of sequence evolution, in
JAX.

The TKF91 and TKF92 models combine a linear birth-death-immigration
process for insertions and deletions with a finite-state substitution
process. Expectation-Maximization is the usual way to fit the
substitution part; this library implements it in closed form for the
indel part too. Given a pair HMM's expected transition counts, the
maximum-likelihood insertion rate, deletion rate and fragment-extension
probability are functions of a few sufficient statistics, with no
gradient ascent and no line search anywhere in the M-step.

It also implements two extensions with extra latent structure.
**MixFrag** is TKF92 with a mixture over geometric fragment lengths.
**MixDom** generalizes it to multiple domain types, each with its own
substitution matrix and indel rates, and aligns protein sequences more
accurately than TKF92 on three structure-based benchmarks.

| | |
|---|---|
| **Documentation** | [The TKF-MixDom White Paper](tex/), the technical reference for every model and algorithm here |
| **Install** | `cd python && uv pip install -e '.[jax]'` |
| **Tests** | `cd python && uv run pytest tests/` |
| **License** | MIT |

## Install

The base install is numpy and scipy, so the model definitions, the BIONJ
tree builder and the I/O are importable without a deep-learning stack.
Anything that runs a dynamic program or a training loop needs the JAX
extra.

```bash
cd python
uv pip install -e '.[jax]'     # CPU
uv pip install -e '.[cuda]'    # NVIDIA GPU, for training
uv pip install -e '.[all]'     # plus plotting and sharded-data support
```

`tkfmixdom.have_jax()` reports whether JAX is importable without
importing it, and `require_jax(feature)` raises an `ImportError` naming
the extra to install. A test enforces the boundary by importing each
JAX-free module in a subprocess with `jax`, `jaxlib` and `optax` masked.

## Quick start

Fit TKF92 and MixFrag to a corpus of cherry alignments by the
summarized-count EM:

```bash
cd python
python build_mixfrag_cherry_counts.py --split-file SPLITS.json --split train
python train_mixfrag_cherry_em.py --split train --val-split val --n-fragtypes 2
```

Build a tree and align with a fitted model:

```python
from tkfmixdom.jax.tree.guide_tree import build_tree          # BIONJ by default
from tkfmixdom.jax.tree.fsa_anneal import progressive_mea_align

tree = build_tree(distances, names, method='bionj')
columns = progressive_mea_align(n_seqs, seq_lengths, pair_posteriors,
                                consistency_iters=2, refine_iters=100)
```

## Which fitted model to use

Two goals, two models, and the trade-offs do not coincide.

- **Aligning sequences: `mixdom_d2f1.npz`.** Accuracy plateaus at two
  domain types, and among the configurations on that plateau d2f1 is the
  cheapest and is best or tied on every benchmark. More domain types
  raise held-out likelihood but not alignment accuracy.
- **Visualizing rates: `mixdom_d5f1.npz`.** For coloring structures or
  alignments by imputed rate, the richest model is the one to use. It has
  the best held-out likelihood of the series and the widest range of
  within-domain rates (0.0012 to 0.2792 against d2f1's 0.0058 to 0.1690),
  so the posterior resolves more than two regimes.

Do not carry the d2f1 recommendation into visualization work, or the
d5f1 choice into alignment benchmarks. Both are attached to the
`results/paper1-mixdom-2026-12-23` release, with checksums and loading
code.

### Reference indel parameters

Fit by the summarized-count cherry EM on the Pfam v1 train split (19,660
families, 361,930 cherries, substitution held fixed), committed under
`python/params/best/`:

| Model | λ | μ | Fragment extension |
|---|---|---|---|
| TKF92 | 0.0311 | 0.0317 | r = 0.674 |
| MixFrag, F=2 | 0.0339 | 0.0347 | r = 0.414 (70%), 0.860 (30%) |

At F=1 MixFrag reduces exactly to TKF92, so both are fit by the identical
EM on identical count tensors and the comparison is matched. F=2 improves
held-out likelihood on 2,161 validation families by about 9,900 nats,
well beyond the two-parameter penalty.

## Layout

```
tex/            The TKF-MixDom White Paper and its fragments; ./build.sh
python/
  tkfmixdom/    the library
    core/         types, BDI parameters, CTMC, alphabets
    models/       TKF91/92 and MixFrag pair HMMs, MixDom, TKFST,
                  the exploded model and its exact sufficient statistics
    dp/           forward-backward, beam variants
    train/        EM, svi-Baum-Welch, cherry EM, custom VJPs
    distill/      HMM and SCFG distillation to order-1 models
    tree/         tree building, composition, progressive alignment,
                  ancestral reconstruction
    grammar/      SCFG rules, null removal and restoration
    simulate/     TKF91/92 and MixFrag simulation
    util/         I/O, data loading, MSA-benchmark scoring
  checks/       numpy-only checks of white-paper propositions
  tests/        six levels; see tests/TESTING.md
  params/best/  the committed reference fits
```

Top-level scripts in `python/` are the training and data-preparation
entry points: `train_pfam.py` (svi-Baum-Welch), `train_mixfrag_cherry_em.py`
and `maraschino.py` (summarized-count EM), and the `build_*_counts.py`
preparation scripts. Each takes `--help`.

## Reproducing the published numbers

The benchmark drivers, specifications and result files are not in this
repository. They are 400 MB, nearly all of it a predicted sequence stored
per benchmark entry, and ship as a release asset:

```bash
gh release download <tag> --repo evoldoers/tkf-mixdom \
   -p 'tkf-mixdom-experiments.tar.gz'
tar -xzf tkf-mixdom-experiments.tar.gz -C python/
```

The library and its tests do not need it. Datasets are fetched by the
scripts in the companion `bio-datasets` repository; none is committed
here.

## Related

- [tkfdp.net](https://tkfdp.net) publishes this white paper and the
  TKF-DP supplement. The `tkf-dp` repository pins this one as a submodule
  for its code; since December 2026 it shares no LaTeX with it.
- [subby](https://github.com/ihh/subby) and
  [machineboss](https://github.com/ihh/machineboss) hold related work by
  the same authors: phylogenetic substitution models in JAX, and a
  finite-state transducer toolkit with differentiable dynamic
  programming.

## Citing

See `CITATION.cff`. Releases are archived to Zenodo; cite the concept DOI
so the citation resolves to the current version.

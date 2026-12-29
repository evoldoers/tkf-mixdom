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
| **Demo** | [Run it in a browser](https://evoldoers.github.io/tkf-mixdom/): alignment, the substitution kernel and the progressive decoder, all computed in the page |
| **Documentation** | [The TKF-MixDom White Paper](tex/), the technical reference for every model and algorithm here |
| **Tutorials** | [`python/tutorials/`](python/tutorials/), two worked examples that run as they stand |
| **Install** | `cd python && uv pip install -e '.[jax]'` |
| **Command** | `tkf --help` |
| **Tests** | `cd python && uv run pytest tests/` |
| **License** | MIT |
| **Archive** | [10.5281/zenodo.25728507](https://doi.org/10.5281/zenodo.25728507) |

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

Installing puts a `tkf` command on the path. Two fitted models are built
into the wheel, so aligning needs no download:

```bash
tkf models list                      # d2f1 and d5f1, and what each is for
tkf align seqs.fa -o aligned.fa      # progressive MEA under d2f1
tkf align seqs.fa --model d5f1 --consistency-iters 2 --refine-iters 100
tkf tree distances.phy --method bionj > guide.nwk
```

Fitting. Every training and data-preparation command passes its options
straight to the module that does the work, so nothing is hidden behind the
curated interface, and `--print-command` shows the equivalent call:

```bash
tkf prep counts -- --split-file SPLITS.json --split train
tkf train cherry -- --split train --val-split val --n-fragtypes 2
tkf train pair --print-command -- --n-dom 2
# python -m tkfmixdom.scripts.train_pfam --svi-bw --n-dom 2
```

From Python, the same two steps:

```python
from tkfmixdom.jax.tree.guide_tree import build_tree          # BIONJ by default
from tkfmixdom.jax.tree.fsa_anneal import progressive_mea_align

tree = build_tree(distances, names, method='bionj')
columns, n_cols = progressive_mea_align(n_seqs, seq_lengths, pair_posteriors,
                                        consistency_iters=2, refine_iters=100)
```

`columns[k][r]` is the column that residue `r` of sequence `k` occupies.

Two worked examples live in [`python/tutorials/`](python/tutorials/): one
reads posterior match probabilities off a five-sequence alignment, the
other fits indel parameters and chooses the number of fragment types. Both
run as they stand, and both are executed by the test suite.

## Which fitted model to use

The dNf1 series differs only in how many domain types it has. Four of them
are built into the package, so `tkf models list` and `--model dNf1` work
with nothing to download:

| Model | Domain types | Validation | Test |
|---|---|---|---|
| d2f1 | 2 | -719.84 | -727.34 |
| d3f1 | 3 | -718.02 | -726.42 |
| d4f1 | 4 | -716.64 | -725.57 |
| d5f1 | 5 | -716.52 | -725.57 |

Log-likelihood per sequence pair, conditioned on the alignment path, on the
validation split (116,640 pairs) and the clan-disjoint test split (213,930
pairs). Held-out fit improves all the way along the series. Alignment
accuracy does not, which is why two goals pick different ends of it:

- **Aligning sequences: `d2f1`.** Accuracy plateaus at two domain types,
  and among the configurations on that plateau d2f1 is the cheapest and is
  best or tied on every benchmark. More domain types raise held-out
  likelihood but not alignment accuracy.
- **Visualizing rates: `d5f1`.** For coloring structures or alignments by
  imputed rate, the richest model is the one to use. It has the best
  held-out likelihood of the series and the widest range of within-domain
  rates, so the posterior resolves more than two regimes.

Do not carry the d2f1 recommendation into visualization work, or the d5f1
choice into alignment benchmarks. `d3f1` and `d4f1` sit between the two.

The cards in the package hold what inference reads and nothing else. Full
checkpoints, training state included, and the other eight configurations
are attached to the `results/paper1-mixdom-2026-12-23` release with
checksums; pass one to `--model` by path.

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
    cli/          the `tkf` command
    scripts/      the training and data-preparation entry points
    models/       the four built-in fitted model cards
  checks/       numpy-only checks of white-paper propositions
  tests/        six levels; see tests/TESTING.md
  params/best/  the committed reference fits
```

`tkfmixdom/scripts/` holds the entry points: `train_pfam.py`
(svi-Baum-Welch), `train_mixfrag_cherry_em.py` and `maraschino.py`
(summarized-count EM), and the `build_*_counts.py` preparation scripts.
Each takes `--help`, and each is reachable both as `tkf train ...` or `tkf
prep ...` and as `python -m tkfmixdom.scripts.<name>`.

## Reproducing the published numbers

The benchmark drivers, the figure and table scripts, the fitted parameters and
the result files are in a repository of their own,
[evoldoers/tkf-mixdom-paper](https://github.com/evoldoers/tkf-mixdom-paper),
where they are developed directly and every result file the papers quote is
committed:

```bash
git clone https://github.com/evoldoers/tkf-mixdom-paper.git
python tkf-mixdom-paper/python/experiments/figs/paper_tables.py
```

The library and its tests do not need any of it. Datasets are fetched by the
scripts in the companion `bio-datasets` repository; none is committed here.

## Related

- [evoldoers/tkf-mixdom-paper](https://github.com/evoldoers/tkf-mixdom-paper)
  holds the experiments, the figure and table scripts, the fitted parameters
  and the result files for the papers that use this library.
- [evoldoers/tkf-dp](https://github.com/evoldoers/tkf-dp) is the companion
  TKF-DP library, which depends on this one as an ordinary package, and
  [evoldoers/tkf-dp-paper](https://github.com/evoldoers/tkf-dp-paper) holds its
  experiments. `tkf-dp` pinned this repository as a git submodule until
  December 2026, when the dependency became a package and the submodule went
  away; the two share no LaTeX either.
- [tkfdp.net](https://tkfdp.net) publishes this white paper and the TKF-DP
  supplement.
- [subby](https://github.com/ihh/subby) and
  [machineboss](https://github.com/ihh/machineboss) hold related work by
  the same authors: phylogenetic substitution models in JAX, and a
  finite-state transducer toolkit with differentiable dynamic
  programming.

## Citing

See `CITATION.cff`. Releases are archived to Zenodo; cite the concept DOI
so the citation resolves to the current version.

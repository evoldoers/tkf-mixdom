# Tutorials

Two worked examples, each a script you can read top to bottom and run as
it stands. Neither downloads anything: the fitted model comes from the
card inside the package, and the second simulates its own corpus.

```bash
cd python
python tutorials/01_align_and_read_posteriors.py
python tutorials/02_fit_indel_parameters.py
```

Each takes about forty seconds, nearly all of it JAX compiling the dynamic
programs. Both are executed by `tests/level3_thorough/test_tutorials.py`,
which also checks the figures they quote, so a tutorial cannot go stale
without a test failing.

## 1. Align five sequences, and read off the posterior match probabilities

`01_align_and_read_posteriors.py`

The decoded alignment is one path through the model. The posterior that
residue *i* of one sequence is homologous to residue *j* of another is the
marginal over every path, and it tells you which columns are confident.
The script computes the pairwise posteriors under the released d2f1 model,
decodes them by progressive maximum-expected-accuracy alignment, prints
the alignment, and then lists the columns whose least-confident residue
pair is least confident. On the example sequences the answer is the column
where two C-terminal extensions of different lengths meet, which is the
one place a reader would also hesitate.

## 2. Fit indel parameters, and choose the number of fragment types

`02_fit_indel_parameters.py`

Summarize a corpus of pairwise alignments into count tensors, fit TKF92 on
them, fit two fragment types on the same tensors, and compare. Because one
fragment type reduces exactly to TKF92, the two fits use identical priors
on identical counts, so their likelihoods are comparable without
correction. The script recovers the parameters its simulated corpus was
drawn from, then prints where the same procedure landed on the Pfam train
split, held-out comparison included.

## Still to write

Two more were planned and are not here yet:

- annotating an alignment with imputed indel rate and plotting it along
  the sequence, which needs `msa_indel_posterior.py` promoted out of
  `experiments/` into the package;
- reproducing a row of the paper's models table, which needs the release
  assets and so cannot run offline.

"""Align five sequences, and read off the posterior match probabilities.

The alignment the decoder returns is one path. What the model actually
gives you is a distribution over paths, and the posterior probability that
residue i of one sequence is homologous to residue j of another is often
more useful than the single path: it says which columns are confident and
which are guesswork.

Run it:
    python -m tutorials.01_align_and_read_posteriors
or, from the repository's python/ directory:
    python tutorials/01_align_and_read_posteriors.py

Nothing is downloaded: the fitted model is the d2f1 card inside the wheel.
"""

import jax
jax.config.update("jax_enable_x64", True)        # before any DP is traced

import numpy as np

from tkfmixdom.cli.models import load_model
from tkfmixdom.jax.util.io import seq_to_int
from tkfmixdom.jax.tree.fsa_anneal import (compute_pairwise_posteriors,
                                           progressive_mea_align)

# Five sequences sharing an N-terminal block, diverging after it. Two of
# them carry a substitution in the shared block, and three carry C-terminal
# extensions of different lengths.
SEQUENCES = {
    "alpha":   "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "beta":    "MKTAYIAKQRQISFVKSHFSRQDEERLGLIEVQAPILSRVGDGTQDNLSG",
    "gamma":   "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG",
    "delta":   "MKTAYIAKQRQVSFVKSHFSRQLEERLGLIEVQAPIL",
    "epsilon": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEV",
}


def main():
    names = list(SEQUENCES)
    seqs = {name: seq_to_int(s) for name, s in SEQUENCES.items()}
    lengths = [len(seqs[name]) for name in names]

    # The released alignment model. `tkf models show d2f1` prints its
    # parameters; two domain types, one fragment type each.
    model = load_model("d2f1")
    print(f"model {model.name}: {model.n_dom} domain types, "
          f"insertion {model.ins_rate:.4f}, deletion {model.del_rate:.4f}\n")

    # Every pair, since five sequences is ten pairs. On a large family the
    # pair set is usually sparser than this.
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]

    posteriors, taus = compute_pairwise_posteriors(
        seqs, pairs, model="mixdom",
        Q=model.Q, pi=model.pi,
        mixdom_params=model.mixdom_params,
        n_dom=model.n_dom, n_frag=model.n_frag)

    # posteriors[(i, j)] is an (Li, Lj) array: entry [a, b] is the
    # probability that residue a of sequence i and residue b of sequence j
    # are in the same column, marginalized over every alignment.
    print("Pairwise branch lengths and alignment confidence\n")
    print(f"  {'pair':22s} {'tau':>7s} {'mean max posterior':>19s}")
    for (i, j), post in sorted(posteriors.items()):
        post = np.asarray(post)
        # For each residue of the shorter sequence, how much posterior mass
        # its best partner holds. Near 1 means the column is unambiguous.
        confidence = post.max(axis=1).mean() if post.shape[0] <= post.shape[1] \
            else post.max(axis=0).mean()
        print(f"  {names[i] + ' / ' + names[j]:22s} {float(taus[(i, j)]):>7.3f}"
              f" {confidence:>19.3f}")

    # The decoding the paper uses: consistency, a guide tree, profile-profile
    # MEA at each merge, then random-bipartition refinement.
    columns, n_cols = progressive_mea_align(
        len(names), lengths, posteriors,
        consistency_iters=2, refine_iters=50, seed=42)

    print(f"\nAlignment, {n_cols} columns\n")
    width = max(len(n) for n in names)
    rows = {}
    for k, name in enumerate(names):
        row = ["-"] * n_cols
        for residue, col in enumerate(columns[k]):
            row[int(col)] = SEQUENCES[name][residue]
        rows[name] = "".join(row)
        print(f"  {name:{width}s}  {rows[name]}")

    # Where the alignment is least certain. For each column, the lowest
    # pairwise posterior among the residue pairs it puts together.
    print("\nColumns holding the least confident pair\n")
    worst = []
    for col in range(n_cols):
        occupants = [(k, r) for k in range(len(names))
                     for r, c in enumerate(columns[k]) if int(c) == col]
        if len(occupants) < 2:
            continue
        for a in range(len(occupants)):
            for b in range(a + 1, len(occupants)):
                (ka, ra), (kb, rb) = occupants[a], occupants[b]
                key = (ka, kb) if (ka, kb) in posteriors else (kb, ka)
                if key not in posteriors:
                    continue
                p = np.asarray(posteriors[key])
                value = float(p[ra, rb] if key == (ka, kb) else p[rb, ra])
                worst.append((value, col, names[ka], names[kb]))
    worst.sort()
    for value, col, a, b in worst[:5]:
        print(f"  column {col:3d}  {a} / {b}: {value:.3f}")

    return rows


if __name__ == "__main__":
    main()

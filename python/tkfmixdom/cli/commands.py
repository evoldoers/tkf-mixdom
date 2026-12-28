"""Implementations of the ``tkf`` subcommands that are not delegations.

Every JAX import here is inside a function, so importing this module in a
base install succeeds and the failure, when it comes, names the extra to
install.
"""

from __future__ import annotations

import sys

from .models import load_model, builtin_names, describe


def _out(path):
    """Open *path* for writing, or hand back stdout for ``-``."""
    if path in (None, "-"):
        return sys.stdout, False
    return open(path, "w"), True


# ---------------------------------------------------------------- tree ----

def _read_phylip_square(path):
    """Read a square PHYLIP distance matrix.

    The format is a count on the first line, then one row per taxon: a
    name, then that taxon's distance to every taxon including itself.
    """
    import numpy as np
    with open(path) as fh:
        lines = [l.rstrip("\n") for l in fh if l.strip()]
    if not lines:
        raise SystemExit(f"{path}: empty")
    try:
        n = int(lines[0].split()[0])
    except (ValueError, IndexError):
        raise SystemExit(f"{path}: first line should be the number of taxa")
    if len(lines) < n + 1:
        raise SystemExit(f"{path}: header says {n} taxa, found {len(lines) - 1} rows")
    names, rows = [], []
    for line in lines[1:n + 1]:
        parts = line.split()
        if len(parts) < n + 1:
            raise SystemExit(
                f"{path}: row {parts[0] if parts else '?'} has {len(parts) - 1} "
                f"distances, expected {n}")
        names.append(parts[0])
        rows.append([float(x) for x in parts[1:n + 1]])
    return np.asarray(rows, dtype=float), names


def tree(args):
    from .._jaxdep import require_jax
    # The three agglomeration methods are numpy, but guide_tree sits beside
    # the distance estimation, which is not, and its imports are
    # module-level. Fail with the install line rather than a traceback.
    require_jax("tkf tree")

    D, names = _read_phylip_square(args.input)
    from ..jax.tree.guide_tree import build_tree
    from ..jax.util.io import write_newick

    root = build_tree(D, names, method=args.method)
    fh, close = _out(args.out)
    try:
        fh.write(write_newick(root) + "\n")
    finally:
        if close:
            fh.close()
    return 0


# --------------------------------------------------------------- align ----

def align(args):
    from .._jaxdep import require_jax
    require_jax("tkf align")

    # The DP runs in double precision and the fitted parameters are float64,
    # so x64 has to be on before any of it is traced. Setting it is the
    # entry point's job, as in the training scripts.
    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    from ..jax.util.io import read_fasta, write_fasta, seq_to_int, int_to_seq
    from ..jax.tree.fsa_anneal import (compute_pairwise_posteriors,
                                       progressive_mea_align)

    records = read_fasta(args.input)      # list of (name, sequence)
    if len(records) < 2:
        raise SystemExit(f"{args.input}: need at least two sequences, found {len(records)}")
    names = [name for name, _ in records]
    if len(set(names)) != len(names):
        raise SystemExit(f"{args.input}: sequence names are not unique")
    seqs = {name: seq_to_int(seq) for name, seq in records}
    lengths = [len(seqs[name]) for name in names]

    model = load_model(args.model)
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]

    post, _taus = compute_pairwise_posteriors(
        seqs, pairs,
        model=model.kind,
        ins_rate=model.ins_rate, del_rate=model.del_rate, ext=model.ext,
        Q=model.Q, pi=model.pi,
        mixdom_params=model.mixdom_params,
        n_dom=model.n_dom, n_frag=model.n_frag,
        verbose=False)

    columns, width = progressive_mea_align(
        len(names), lengths, post,
        consistency_iters=args.consistency_iters,
        refine_iters=args.refine_iters,
        linkage=args.linkage,
        seed=args.seed)

    # columns[k][r] is the column that residue r of sequence k occupies.
    aligned = {}
    for k, name in enumerate(names):
        row = ["-"] * width
        letters = int_to_seq(np.asarray(seqs[name]))
        for residue, col in enumerate(columns[k]):
            row[int(col)] = letters[residue]
        aligned[name] = "".join(row)

    text = write_fasta([(name, aligned[name]) for name in names])
    fh, close = _out(args.out)
    try:
        fh.write(text)
    finally:
        if close:
            fh.close()
    return 0


# -------------------------------------------------------------- models ----

def models_list(args):
    from .models import BUILTIN
    names = builtin_names()
    if not names:
        print("No models are built in to this install.")
        return 0
    print("Built-in fitted models. The log-likelihoods are per sequence pair,")
    print("conditioned on the alignment path.\n")
    print(f"  {'model':6s} {'val':>9s} {'test':>9s}")
    for name in names:
        _blurb, val, test = BUILTIN[name]
        print(f"  {name:6s} {val:>9.2f} {test:>9.2f}")
    print()
    for name, blurb in names.items():
        print(f"  {name:6s} {blurb}")
    print("\nPass any of these to --model, or a path to an .npz checkpoint.")
    return 0


def models_show(args):
    print(describe(load_model(args.name)))
    return 0

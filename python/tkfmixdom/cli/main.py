"""Argument parsing and dispatch for the ``tkf`` command."""

from __future__ import annotations

import argparse
import shlex
import sys

from .. import __version__

# Each entry: subcommand path -> the module it delegates to, and the extra
# that module needs. Kept as data so `tkf --help` and the delegation agree,
# and so the mapping can be tested without running anything.
DELEGATES = {
    ("train", "pair"): ("tkfmixdom.scripts.train_pfam", "jax"),
    ("train", "unaligned"): ("tkfmixdom.scripts.train_pfam", "jax"),
    ("train", "cherry"): ("tkfmixdom.scripts.train_mixfrag_cherry_em", "jax"),
    ("train", "maraschino"): ("tkfmixdom.scripts.maraschino", "jax"),
    ("prep", "counts"): ("tkfmixdom.scripts.build_mixfrag_cherry_counts", None),
    ("prep", "pairs"): ("tkfmixdom.scripts.precompile_pairs", "jax"),
    ("prep", "trees"): ("tkfmixdom.scripts.build_train_trees_subset", None),
    ("prep", "check"): ("tkfmixdom.scripts.check_marcounts_integrity", None),
}

# Flags the CLI adds to the delegated call, beyond what the user passes.
FIXED_ARGS = {
    ("train", "pair"): ["--svi-bw"],
    ("train", "unaligned"): ["--svi-bw", "--unaligned"],
}


def _delegate(path, argv, print_command=False):
    """Run the module registered for *path* with *argv*.

    The module's own argparse does the parsing, so every option it accepts
    keeps working and this layer never has to track its flag surface.
    """
    module, extra = DELEGATES[path]
    argv = FIXED_ARGS.get(path, []) + list(argv)

    if print_command:
        print("python -m {} {}".format(module, " ".join(shlex.quote(a) for a in argv)))
        return 0

    if extra == "jax":
        from .._jaxdep import require_jax
        require_jax("tkf " + " ".join(path))

    import importlib
    mod = importlib.import_module(module)
    if not hasattr(mod, "main"):
        raise SystemExit(f"{module} has no main(); cannot delegate to it")

    saved = sys.argv
    sys.argv = [module.rsplit(".", 1)[-1]] + argv
    try:
        return mod.main() or 0
    finally:
        sys.argv = saved


def _add_passthrough(parser, path):
    """Give a delegating subcommand its two universal options."""
    parser.add_argument(
        "--print-command", action="store_true",
        help="print the equivalent module invocation and exit, running nothing")
    parser.add_argument(
        "args", nargs=argparse.REMAINDER,
        help="options for the underlying module; pass --help to see them all")
    parser.set_defaults(_path=path)


def build_parser():
    p = argparse.ArgumentParser(
        prog="tkf",
        description="Closed-form Baum-Welch for TKF-family models of sequence evolution.",
        epilog="Run `tkf <command> --help` for a command, or `tkf <command> -- --help` "
               "to see every option the underlying module accepts.")
    p.add_argument("--version", action="version", version=f"tkf {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    # ---- align ------------------------------------------------------------
    al = sub.add_parser(
        "align", help="align sequences under a fitted model",
        description="Progressive maximum-expected-accuracy alignment, the "
                    "reference decoding: consistency rounds, a BIONJ guide "
                    "tree, profile-profile MEA at each merge, then "
                    "random-bipartition refinement.")
    al.add_argument("input", help="input sequences, FASTA")
    al.add_argument("-o", "--out", default="-", help="output alignment, FASTA (default stdout)")
    al.add_argument("--model", default="d2f1",
                    help="fitted model: a built-in name or a path to an .npz (default d2f1)")
    al.add_argument("--consistency-iters", type=int, default=2,
                    help="probabilistic-consistency rounds (default 2)")
    al.add_argument("--refine-iters", type=int, default=100,
                    help="random-bipartition refinement rounds (default 100)")
    al.add_argument("--linkage", default="upgma", choices=["upgma", "single", "nj"],
                    help="how the guide tree clusters the expected-accuracy "
                         "distances (default upgma)")
    al.add_argument("--seed", type=int, default=42)
    al.set_defaults(_run="align")

    # ---- tree -------------------------------------------------------------
    tr = sub.add_parser(
        "tree", help="build a tree from a distance matrix",
        description="Build a tree by BIONJ, neighbor joining or UPGMA. The "
                    "three methods are pure numpy, but they live in the "
                    "package's jax subtree, so this needs the jax extra "
                    "like everything else.")
    tr.add_argument("input", help="distance matrix, PHYLIP square format")
    tr.add_argument("-o", "--out", default="-", help="output tree, Newick (default stdout)")
    tr.add_argument("--method", default="bionj", choices=["bionj", "nj", "upgma"],
                    help="(default bionj)")
    tr.set_defaults(_run="tree")

    # ---- models -----------------------------------------------------------
    mo = sub.add_parser("models", help="list and inspect the built-in fitted models")
    mosub = mo.add_subparsers(dest="models_command", metavar="<subcommand>")
    mosub.add_parser("list", help="list the built-in models").set_defaults(_run="models_list")
    sh = mosub.add_parser("show", help="print a model's parameters")
    sh.add_argument("name", help="a built-in name, or a path to an .npz")
    sh.set_defaults(_run="models_show")
    mo.set_defaults(_run="models_list")

    # ---- train ------------------------------------------------------------
    tn = sub.add_parser(
        "train", help="fit a model",
        description="Fit TKF92, MixFrag or MixDom. Each subcommand delegates "
                    "to the module named in its help, which does its own "
                    "argument parsing, so every option it accepts works here.")
    tnsub = tn.add_subparsers(dest="train_command", metavar="<subcommand>", required=True)
    _add_passthrough(tnsub.add_parser(
        "pair", help="svi-Baum-Welch on 1D pairwise alignments "
                     "(tkfmixdom.scripts.train_pfam --svi-bw)"), ("train", "pair"))
    _add_passthrough(tnsub.add_parser(
        "unaligned", help="svi-Baum-Welch on 2D unaligned sequences "
                          "(train_pfam --svi-bw --unaligned)"), ("train", "unaligned"))
    _add_passthrough(tnsub.add_parser(
        "cherry", help="summarized-count EM on cherry alignments "
                       "(tkfmixdom.scripts.train_mixfrag_cherry_em)"), ("train", "cherry"))
    _add_passthrough(tnsub.add_parser(
        "maraschino", help="the Maraschino distillation and its fit "
                           "(tkfmixdom.scripts.maraschino)"), ("train", "maraschino"))

    # ---- prep -------------------------------------------------------------
    pr = sub.add_parser("prep", help="prepare and shard training data")
    prsub = pr.add_subparsers(dest="prep_command", metavar="<subcommand>", required=True)
    _add_passthrough(prsub.add_parser(
        "counts", help="summarize alignments into cherry count tensors "
                       "(tkfmixdom.scripts.build_mixfrag_cherry_counts)"), ("prep", "counts"))
    _add_passthrough(prsub.add_parser(
        "pairs", help="precompile and shard sequence pairs "
                      "(tkfmixdom.scripts.precompile_pairs)"), ("prep", "pairs"))
    _add_passthrough(prsub.add_parser(
        "trees", help="build per-family trees for a split "
                      "(tkfmixdom.scripts.build_train_trees_subset)"), ("prep", "trees"))
    _add_passthrough(prsub.add_parser(
        "check", help="check count-file integrity "
                      "(tkfmixdom.scripts.check_marcounts_integrity)"), ("prep", "check"))

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) is None:
        parser.print_help()
        return 0

    run = getattr(args, "_run", None)
    if run is None:                      # a delegating subcommand
        path = getattr(args, "_path", None)
        if path is None:
            parser.print_help()
            return 0
        rest = list(args.args)
        if rest and rest[0] == "--":     # argparse.REMAINDER keeps the separator
            rest = rest[1:]
        return _delegate(path, rest, print_command=args.print_command)

    from . import commands
    return getattr(commands, run)(args)


if __name__ == "__main__":
    raise SystemExit(main())

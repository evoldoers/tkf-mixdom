"""Strip a training checkpoint down to what inference needs.

A checkpoint carries the EM trace, the last E-step's sufficient statistics
and the sampler state, all of which exist to resume a fit and none of which
is read when the model is used. Dropping them, and the one array that is
exactly derivable from two others, leaves a card small enough to ship
inside the wheel.

``dom_Qs`` is the derivable one: off the diagonal
``Q[i][j] = dom_S_exch[i][j] * dom_pis[j]``, and the diagonal is the
negated row sum, with no rescaling. This script checks that identity on
every domain before it drops the array, and refuses to write a card if it
does not hold.

Usage:
    python -m tkfmixdom.scripts.make_model_card CHECKPOINT.npz -o CARD.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# What inference reads. Anything outside this list is training state.
KEEP = (
    "_config",
    "main_ins", "main_del",
    "dom_ins", "dom_del", "dom_weights",
    "dom_S_exch", "dom_pis",
    "class_S_exch", "class_pis", "classdist",
    "ext_rates", "frag_weights",
    "n_classes_frag",
)

TOLERANCE = 1e-12


def reconstruct_Q(S_exch, pis):
    """Rebuild the generators from the exchangeabilities and equilibria."""
    Q = np.empty_like(S_exch)
    for k in range(S_exch.shape[0]):
        R = S_exch[k] * pis[k][None, :]
        np.fill_diagonal(R, 0.0)
        np.fill_diagonal(R, -R.sum(axis=1))
        Q[k] = R
    return Q


def check_derivable(d):
    """Confirm dom_Qs is recoverable before dropping it. Returns the error."""
    if "dom_Qs" not in d.files:
        return 0.0
    return float(np.abs(reconstruct_Q(d["dom_S_exch"], d["dom_pis"]) - d["dom_Qs"]).max())


def strip(path, out, quiet=False):
    d = np.load(path, allow_pickle=True)

    missing = [k for k in KEEP if k not in d.files]
    if missing:
        raise SystemExit(f"{path}: not a MixDom checkpoint; missing {missing}")

    err = check_derivable(d)
    if err > TOLERANCE:
        raise SystemExit(
            f"{path}: dom_Qs does not match dom_S_exch * dom_pis "
            f"(max error {err:.3e} > {TOLERANCE:.0e}). Refusing to drop it; "
            f"the card would not reproduce this model.")

    np.savez_compressed(out, **{k: d[k] for k in KEEP})

    if not quiet:
        before, after = os.path.getsize(path), os.path.getsize(out)
        dropped = sorted(set(d.files) - set(KEEP))
        print(f"  {os.path.basename(path)} -> {os.path.basename(out)}")
        print(f"    {before:,} B -> {after:,} B ({100 * after / before:.0f}%)")
        print(f"    kept {len(KEEP)} arrays, dropped {len(dropped)}")
        print(f"    dom_Qs reconstruction error {err:.1e}, so dropping it is lossless")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="+", help="training checkpoint .npz")
    p.add_argument("-o", "--out", help="output path (one input only)")
    p.add_argument("--out-dir", help="output directory (any number of inputs)")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args()

    if a.out and len(a.checkpoint) > 1:
        raise SystemExit("--out takes a single input; use --out-dir for several")
    if not a.out and not a.out_dir:
        raise SystemExit("give --out or --out-dir")

    for path in a.checkpoint:
        if a.out:
            out = a.out
        else:
            os.makedirs(a.out_dir, exist_ok=True)
            base = os.path.basename(path).replace("mixdom_", "").replace(".npz", "")
            out = os.path.join(a.out_dir, f"{base}.npz")
        strip(path, out, quiet=a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

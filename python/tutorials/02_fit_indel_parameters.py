"""Fit indel parameters to your own alignments, and decide how many
fragment types the data supports.

The summarized-count EM reduces a corpus of pairwise alignments to count
tensors, one set per discretized branch length, and then runs exact EM on
those counts. The cost of an iteration does not depend on how many
alignments went in, only on how many distinct count entries came out, so
the same code fits five hundred simulated pairs here and three hundred
thousand Pfam cherries in the published run.

What this shows:
  1. summarizing alignments into count tensors,
  2. fitting TKF92, which is the one-fragment-type case,
  3. fitting two fragment types, and comparing the two by likelihood,
  4. where the published fit of the same procedure landed.

Run it:
    python tutorials/02_fit_indel_parameters.py

It simulates its own data, so it needs no corpus and no download.
"""

import os

import jax
jax.config.update("jax_enable_x64", True)

import numpy as np

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.simulate.mixfrag_sim import simulate_mixfrag_cherries
from tkfmixdom.jax.train.mixfrag_cherry_em import em_fit
from tkfmixdom.scripts.build_mixfrag_cherry_counts import counts_from_cherries

# The parameters the simulated corpus is drawn from. Two fragment types: a
# short one carrying most of the weight and a long one, which is the shape
# the Pfam fit finds.
TRUE = dict(lam=0.08, mu=0.11,
            exts=np.array([0.25, 0.75]),
            weights=np.array([0.65, 0.35]))

N_BINS = 32
N_PER_BIN = 400
BINS = [20, 21, 22, 23]           # four branch lengths, geometrically spaced

QUIET = lambda *a, **k: None      # noqa: E731


def simulate(seed=1):
    """A corpus of cherry alignments under known parameters."""
    from tkfmixdom.scripts.build_mixfrag_cherry_counts import geom_bin_edges, TAU_MIN, TAU_MAX
    rng = np.random.default_rng(seed)
    Q, pi = rate_matrix_lg()
    _edges, centers = geom_bin_edges(N_BINS, TAU_MIN, TAU_MAX)

    cherries = []
    for b in BINS:
        for s in simulate_mixfrag_cherries(
                rng, N_PER_BIN, TRUE["lam"], TRUE["mu"],
                TRUE["exts"], TRUE["weights"], float(centers[b]),
                np.asarray(Q), np.asarray(pi)):
            cherries.append((s["row_a"], s["row_b"], s["t"]))
    return cherries, np.asarray(Q), np.asarray(pi)


def main():
    cherries, Q, pi = simulate()
    print(f"simulated {len(cherries)} cherry alignments at "
          f"{len(BINS)} branch lengths\n")

    # 1. Summarize. This is what `tkf prep counts` writes to disk for a real
    #    corpus; here it stays in memory.
    agg, _edges, _centers = counts_from_cherries(cherries, n_tau_bins=N_BINS)
    occupied = int((agg["scalars"].sum(axis=1) > 0).sum())
    print(f"count tensors: {occupied} occupied time bins, "
          f"{int(agg['match_counts'].sum()):,} matched residue pairs, "
          f"{len(agg['match_run'])} distinct match-run lengths")
    print("The EM below is exact on these counts, and its cost per iteration "
          "no longer depends on\nthe number of alignments.\n")

    # 2 and 3. Fit one fragment type, then two. Identical priors and
    #    identical counts, so the likelihoods are directly comparable: at
    #    F=1 the model reduces exactly to TKF92.
    fits = {}
    for F in (1, 2):
        fits[F] = em_fit(
            agg, n_fragtypes=F, Q=Q, pi=pi, n_iter=400, tol=1e-7,
            init_lam=0.04, init_mu=0.06,
            init_exts=[0.4, 0.6][:F] or None,
            init_weights=[0.55, 0.45][:F] or None,
            prior_beta=0.0, ext_prior_alpha=1.0, ext_prior_beta=1.0,
            weight_prior_alpha=1.0, log_fn=QUIET)

    print("Fitted parameters\n")
    print(f"  {'':16s} {'lambda':>9s} {'mu':>9s} {'kappa':>8s}   extensions (weights)")
    print(f"  {'true':16s} {TRUE['lam']:>9.4f} {TRUE['mu']:>9.4f}"
          f" {TRUE['lam'] / TRUE['mu']:>8.3f}   "
          + ", ".join(f"{r:.3f} ({w:.2f})"
                      for r, w in zip(TRUE["exts"], TRUE["weights"])))
    for F, fit in fits.items():
        order = np.argsort(fit["exts"])
        label = "TKF92 (F=1)" if F == 1 else f"MixFrag (F={F})"
        print(f"  {label:16s} {fit['lam']:>9.4f} {fit['mu']:>9.4f}"
              f" {fit['lam'] / fit['mu']:>8.3f}   "
              + ", ".join(f"{fit['exts'][i]:.3f} ({fit['weights'][i]:.2f})"
                          for i in order))

    # Model comparison. Two extra parameters buy an extension and a weight,
    # so the likelihood has to rise by more than that to be worth it.
    gain = fits[2]["history"][-1]["total_ll"] - fits[1]["history"][-1]["total_ll"]
    print(f"\nLog-likelihood gain from the second fragment type: {gain:+,.1f} nats "
          f"for 2 parameters")
    print("  (two fragment types are justified here, as they are on Pfam; the "
          "simulated corpus\n   was drawn from two, so this is a recovery "
          "check as much as a comparison)")

    # 4. The same procedure, on the real corpus. The committed fit is in the
    #    repository; the held-out comparison is the one that decides.
    reference = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "params", "best")
    tkf92 = os.path.join(reference, "cem_tkf92_pfamTrain.npz")
    mixfrag = os.path.join(reference, "cem_mixfrag_F2_pfamTrain.npz")
    if os.path.exists(tkf92) and os.path.exists(mixfrag):
        a = np.load(tkf92, allow_pickle=True)
        b = np.load(mixfrag, allow_pickle=True)
        print(f"\nThe published fit of this procedure, on {int(a['n_cherries']):,} "
              f"Pfam cherries from {int(a['n_families']):,} families\n")
        print(f"  {'':16s} {'lambda':>9s} {'mu':>9s}   extensions (weights)")
        for label, d in (("TKF92 (F=1)", a), ("MixFrag (F=2)", b)):
            order = np.argsort(np.atleast_1d(d["exts"]))
            print(f"  {label:16s} {float(d['lam']):>9.4f} {float(d['mu']):>9.4f}   "
                  + ", ".join(f"{np.atleast_1d(d['exts'])[i]:.3f} "
                              f"({np.atleast_1d(d['weights'])[i]:.2f})"
                              for i in order))
        held_out = float(b["val_ll"]) - float(a["val_ll"])
        print(f"\n  Held-out log-likelihood on {int(a['val_n_families']):,} "
              f"validation families: {held_out:+,.0f} nats")
        print("  TKF92's single extension splits into a short-fragment type and a "
              "long one.")

    return fits


if __name__ == "__main__":
    main()

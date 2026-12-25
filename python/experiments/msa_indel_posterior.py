"""Per-residue indel-rate posteriors for one sequence, from an MSA and a tree.

Given a protein MSA and a trained MixDom checkpoint, this runs the
partition-conditioned forward-backward of `tkf/partition-recon.tex`
(`tkfmixdom.jax.tree.partition_recon_jax`) and reports, for every column,
the posterior over domain classes and the posterior-mean within-domain
indel rate

    rate(j) = sum_n P(domain class n | MSA, tree) * (lambda_n + mu_n).

The same quantity restricted to the columns where a chosen query sequence
has a residue is the per-residue track used to colour structures.

This uses the whole alignment and the whole tree, not a single pair: the
domain assignment at a column is informed by every sequence and by the
neighbouring columns through the block structure.

Usage
-----
    python experiments/msa_indel_posterior.py \
        --msa aln.fa --params params/best/mixdom_d2f1.npz \
        --query QUERY --out track.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault('JAX_ENABLE_X64', '1')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.util.io import AMINO_ACIDS, TreeNode  # noqa: E402
from tkfmixdom.jax.tree.guide_tree import neighbor_joining  # noqa: E402
from tkfmixdom.jax.tree.partition_recon import (  # noqa: E402
    PartitionReconModel, build_inputs)


def read_aligned_fasta(path):
    """Read an aligned FASTA into an ordered dict {name: aligned string}."""
    seqs, name = {}, None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip('\n')
            if line.startswith('>'):
                name = line[1:].split()[0]
                seqs[name] = []
            elif name is not None:
                seqs[name].append(line.strip())
    out = {k: ''.join(v) for k, v in seqs.items()}
    lens = {len(v) for v in out.values()}
    if len(lens) != 1:
        raise ValueError(f'ragged alignment: column counts {sorted(lens)}')
    return out


def encode(aln):
    """Aligned strings to (L,) int arrays, -1 for a gap or unknown residue."""
    idx = {a: i for i, a in enumerate(AMINO_ACIDS)}
    return {k: np.array([idx.get(c.upper(), -1) for c in v], dtype=np.int32)
            for k, v in aln.items()}


def kimura_distance_matrix(enc):
    """Pairwise Kimura-corrected protein distances from the alignment.

    d = -log(1 - p - 0.2 p^2) on the columns where both sequences have a
    residue, with p the fraction of those columns that differ.
    """
    names = list(enc)
    n = len(names)
    X = np.stack([enc[k] for k in names])
    present = X >= 0
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            both = present[i] & present[j]
            m = int(both.sum())
            if m == 0:
                d = 2.0
            else:
                p = float((X[i][both] != X[j][both]).mean())
                arg = 1.0 - p - 0.2 * p * p
                d = 2.0 if arg <= 1e-6 else -np.log(arg)
            D[i, j] = D[j, i] = min(max(d, 1e-3), 2.5)
    return D, names


def _total_branch_length(node):
    return node.branch_length + sum(_total_branch_length(c)
                                    for c in node.children)


def trim_columns(enc, query, min_present=2):
    """Drop columns held by fewer than `min_present` sequences.

    Columns where the query has a residue are always kept, so the
    per-residue track is unaffected in length. Singleton insertion
    columns in other sequences carry almost no information about the
    domain structure and cost O(L^2) each.
    """
    X = np.stack([enc[k] for k in enc])
    n_present = (X >= 0).sum(axis=0)
    keep = (n_present >= min_present) | (enc[query] >= 0)
    return {k: v[keep] for k, v in enc.items()}, int(keep.sum()), int((~keep).sum())


def _node_depths(topo):
    """(n_nodes,) root-to-node distance, in substitutions per site."""
    depth = np.full(topo.n_nodes, -1.0)
    depth[0] = 0.0
    pending = True
    while pending:
        pending = False
        for bi in range(1, topo.n_edges):
            c, p = int(topo.edge_child[bi]), int(topo.edge_parent[bi])
            if depth[p] >= 0 and depth[c] < 0:
                depth[c] = depth[p] + float(topo.edges[bi][2] or 0.0)
                pending = True
    return np.where(depth < 0, 0.0, depth)


def msa_indel_posterior(msa_path, params_path, query=None, kappa_top=None,
                        max_cols=None, scale=None, backend='jax',
                        min_present=1, max_seqs=None, verbose=True,
                        toplevel=False, max_block=300, mu0=None,
                        fit_mu0=False):
    """Run the partition-conditioned forward-backward on one MSA.

    Args:
        msa_path: aligned FASTA.
        params_path: MixDom checkpoint (.npz).
        query: name of the sequence whose residues the track is reported
            for. Defaults to the first sequence.
        kappa_top: override the checkpoint's top-level rate ratio.
        max_cols: truncate the alignment to this many columns (debugging).
        scale: multiply every branch length by this factor.
        backend: 'jax' (default) or 'numpy' (the slow reference).
        toplevel: allow top-level domain insertions and deletions, with
            Dollo presence profiles (`sec:toplevel-dollo`), instead of
            taking the limit lambda_0, mu_0 -> 0.
        max_block: longest admissible domain in columns, for `toplevel`.
        mu0: fixed top-level death rate; None fits it.
        fit_mu0: retained for backward compatibility and ignored. The
            top-level rates come from the checkpoint.

    Returns:
        dict with per-column and per-residue tracks and diagnostics.
    """
    aln = read_aligned_fasta(msa_path)
    if max_cols is not None:
        aln = {k: v[:max_cols] for k, v in aln.items()}
    enc = encode(aln)
    names = list(enc)
    if query is None:
        query = names[0]
    if query not in enc:
        raise KeyError(f'query {query!r} not in {msa_path}')
    if max_seqs is not None and len(enc) > max_seqs:
        keep = [query] + [k for k in enc if k != query][:max_seqs - 1]
        enc = {k: enc[k] for k in keep}
        names = list(enc)
    if min_present > 1:
        enc, n_kept, n_dropped = trim_columns(enc, query, min_present)
        if verbose:
            print(f'[trim] kept {n_kept} columns, dropped {n_dropped} '
                  f'held by fewer than {min_present} sequences', flush=True)

    t0 = time.time()
    D, order = kimura_distance_matrix(enc)
    tree = neighbor_joining(D, order)
    if scale is not None:
        def _scale(nd):
            nd.branch_length *= scale
            for c in nd.children:
                _scale(c)
        _scale(tree)
    if verbose:
        print(f'[tree] {len(order)} leaves, total branch length '
              f'{_total_branch_length(tree):.2f}, {time.time()-t0:.1f}s',
              flush=True)

    model = PartitionReconModel.from_mixdom_checkpoint(params_path,
                                                       kappa_top=kappa_top)
    inputs = build_inputs(tree, enc)
    L = inputs.L
    if verbose:
        print(f'[model] {model.n_dom} domains, {model.n_frag} fragment types, '
              f'kappa_top={model.kappa_top:.4f}; L={L}', flush=True)
        print('[model] per-domain lambda+mu: '
              + ', '.join(f'{a + b:.4f}' for a, b in
                          zip(model.dom_ins_rates, model.dom_del_rates)),
              flush=True)

    t0 = time.time()
    extra = {}
    if toplevel:
        from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
            build_block_tables, toplevel_passes)
        tab = build_block_tables(inputs, model, max_block=max_block,
                                 progress=verbose)
        # Top-level rates are taken from the checkpoint as they stand. This
        # tool annotates an alignment; it does not fit parameters to one.
        kappa0 = float(model.kappa_top)
        if mu0 is None:
            mu0 = float(model.del_rate_top)
        tl = toplevel_passes(tab, kappa0 * mu0, mu0, progress=verbose)
        log_Z = log_Zb = tl.log_Z
        post = np.asarray(tl.class_posterior)
        # Domain age: where in the tree each column's domain was born.
        # depth(v) is the root-to-v distance in substitutions per site, so
        # a domain born at the root has depth 0 and age 1, and one born at
        # the deepest node has age 0.
        depth = _node_depths(tab.topo)
        bpost = np.asarray(tl.birth_posterior)              # (L, n_nodes)
        col_depth = bpost @ depth
        dmax = float(depth.max()) or 1.0
        col_age = 1.0 - col_depth / dmax
        col_root = bpost[:, 0]
        extra = {'toplevel': True, 'max_block': int(tab.max_block),
                 'tree_max_depth': dmax,
                 'column_birth_depth': col_depth.tolist(),
                 'column_age': col_age.tolist(),
                 'column_root_prob': col_root.tolist(),
                 'column_occupancy': np.asarray(tl.occupancy).tolist(),
                 'mu0': float(mu0), 'lambda0': float(kappa0 * mu0),
                 'n_carry_states': int(tl.n_carry_states),
                 # eq:tc-leafless. The recursion omits the fates that
                 # reach no leaf, since those occupy no column; this is
                 # the bound on the mass omitted, for THIS tree, rather
                 # than an assumption that it is small.
                 'leafless': tl.leafless,
                 'birth_root_fraction': float(
                     np.asarray(tl.birth_posterior)[:, 0].mean()),
                 'mean_occupancy': float(np.asarray(tl.occupancy).mean()),
                 'table_seconds': float(tab.seconds)}
        if verbose:
            print(f'[fb] logZ={log_Z:.3f}, {time.time()-t0:.1f}s, '
                  f'{tl.n_carry_states} carry states, '
                  f"birth at root {extra['birth_root_fraction']:.3f}, "
                  f"leafless mass <= "
                  f"{(tl.leafless or {}).get('bound', float('nan')):.2e}",
                  flush=True)
    else:
        if backend == 'jax':
            from tkfmixdom.jax.tree.partition_recon_jax import (
                partition_recon_forward_backward_jax as run)
        else:
            from tkfmixdom.jax.tree.partition_recon import (
                partition_recon_forward_backward as run)
        res = run(inputs, model, compute_frag_posteriors=False)
        log_Z = float(res.log_Z_forward)
        log_Zb = float(res.log_Z_backward)
        post = np.asarray(res.class_posterior)      # (L, N)
        extra = {'toplevel': False}
        if verbose:
            print(f'[fb] logZ={log_Z:.3f} (backward {log_Zb:.3f}), '
                  f'{time.time()-t0:.1f}s', flush=True)

    rates = np.asarray(model.dom_ins_rates) + np.asarray(model.dom_del_rates)
    col_rate = post @ rates                          # (L,)

    qmask = enc[query] >= 0
    track = col_rate[qmask]
    for key, src in (('age', 'column_age'), ('root_prob', 'column_root_prob'),
                     ('birth_depth', 'column_birth_depth'),
                     ('occupancy', 'column_occupancy')):
        if src in extra:
            extra[key] = np.asarray(extra[src])[qmask].tolist()
    return {
        'msa': os.path.abspath(msa_path),
        'params': os.path.abspath(params_path),
        'query': query,
        'n_seqs': len(order),
        'n_cols': int(L),
        'n_query_residues': int(qmask.sum()),
        'log_Z': float(log_Z),
        'log_Z_backward': float(log_Zb),
        'kappa_top': float(model.kappa_top),
        'domain_rates': rates.tolist(),
        'column_rate': col_rate.tolist(),
        'column_posterior': post.tolist(),
        'query_columns': np.flatnonzero(qmask).tolist(),
        'indel': track.tolist(),
        **extra,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--msa', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--query', default=None)
    ap.add_argument('--kappa-top', type=float, default=None)
    ap.add_argument('--max-cols', type=int, default=None)
    ap.add_argument('--scale', type=float, default=None,
                    help='multiply all branch lengths by this factor')
    ap.add_argument('--backend', default='jax', choices=['jax', 'numpy'])
    ap.add_argument('--min-present', type=int, default=1,
                    help='drop columns held by fewer than this many sequences '
                         '(columns where the query has a residue are kept)')
    ap.add_argument('--max-seqs', type=int, default=None)
    ap.add_argument('--toplevel', action='store_true',
                    help='allow top-level domain indels (Dollo profiles)')
    ap.add_argument('--max-block', type=int, default=300,
                    help='longest admissible domain, in columns')
    ap.add_argument('--mu0', type=float, default=None,
                    help='fix the top-level death rate instead of fitting it')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    out = msa_indel_posterior(a.msa, a.params, query=a.query,
                              kappa_top=a.kappa_top, max_cols=a.max_cols,
                              scale=a.scale, backend=a.backend,
                              min_present=a.min_present, max_seqs=a.max_seqs,
                              toplevel=a.toplevel, max_block=a.max_block,
                              mu0=a.mu0)
    r = np.array(out['indel'])
    print(f"[track] {len(r)} residues, indel rate "
          f"{r.min():.4f}-{r.max():.4f}, mean {r.mean():.4f}")
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh)
        print('wrote', a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

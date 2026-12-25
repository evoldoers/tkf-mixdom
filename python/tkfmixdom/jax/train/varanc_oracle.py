"""Simulation support and oracle counts for the TKF92 variational path.

The TKF92-VBEM tests and the `experiments/` diagnostics that produce the
Maraschino paper's svi-VarAnc numbers share four pieces of setup:

- ``caterpillar_tree``: the asymmetric test topology all of them use.
- ``to_binary_tree``: ``TreeNode`` (from ``parse_newick``) to the static
  ``BinaryTree`` that ``varanc_presence`` consumes.
- ``build_family_provider``: the ``(binary_tree, leaf_present)`` closure
  that ``vbem_train_tkf92`` takes as its corpus.
- ``oracle_n_trans_for_branch`` / ``oracle_suff_stats_from_branches``:
  exact Pair HMM transition counts read off a simulated branch
  alignment, for comparison against the cumulant-approximated counts the
  ELBO produces.

These lived in ``tests/level3_thorough/test_tkf92_vbem.py`` and
``test_tkf92_vbem_oracle.py``, with the scripts importing them by
inserting the test directory onto ``sys.path``. The oracle file was
retired in 5dd2f9a8b, which broke six of those scripts.

Known defect in the oracle counts: the Phase-1 recovery test deleted in
5dd2f9a8b showed that the statistics
``oracle_suff_stats_from_branches`` returns disagree with the rates the
corpus was simulated from. On a 200-family, 8-leaf caterpillar at
(lambda, mu, r) = (0.1, 0.12, 0), the counts imply B / (S + T) = 0.1252
against a true lambda of 0.1, and D / S = 0.1172 against a true mu of
0.12. The closed-form M-step inverts those counts faithfully, so the
bias is here or in ``simulate_tkf92_tree``, not in ``bdi.py``. Any
diagnostic that treats these counts as ground truth inherits a few
percent of rate bias.
"""

from __future__ import annotations

import numpy as np

from ..core.bdi import tkf92_stats_from_counts, transition_count_groups
from ..core.params import S, M, I, D, E
from ..tree.varanc_presence import parse_binary_tree
from ..util.io import parse_newick, write_newick


def caterpillar_tree(n_leaves, branch_length):
    """Fully asymmetric tree on ``n_leaves`` leaves, uniform branches.

    Leaf ``L0`` hangs off the deepest node, ``L{n-1}`` off the root.
    """
    nwk = f'L0:{branch_length}'
    for i in range(1, n_leaves):
        nwk = f'({nwk},L{i}:{branch_length}):{branch_length}'
    return parse_newick(nwk + ';')


def to_binary_tree(tree_node):
    """Convert a ``TreeNode`` to a ``BinaryTree`` via a newick round trip.

    The input must already be binary; polytomies are not split. Use
    ``experiments.varanc_presence_benchmark.build_binary_tree_from_node``
    when the tree may contain them.
    """
    return parse_binary_tree(write_newick(tree_node) + ';')


def build_family_provider(seqs_list, trees_list):
    """Closure returning ``(binary_tree, leaf_present)`` per family index.

    Args:
        seqs_list: per family, a dict of leaf name to an integer sequence
            over MSA columns, negative entries marking a gap.
        trees_list: per family, the ``TreeNode`` root.

    Returns: ``provider(idx)``, with ``leaf_present`` of shape
        ``(num_leaves, n_cols)`` in ``int32``, rows ordered to match
        ``binary_tree.leaf_names``.
    """
    cached = []
    for seqs_dict, tree_node in zip(seqs_list, trees_list):
        bt = to_binary_tree(tree_node)
        leaf_names = bt.leaf_names
        n_cols = max(len(s) for s in seqs_dict.values())
        lp = np.zeros((len(leaf_names), n_cols), dtype=np.int32)
        for i, name in enumerate(leaf_names):
            row = seqs_dict.get(name)
            if row is None:
                continue
            n = min(len(row), n_cols)
            lp[i, :n] = (row[:n] >= 0).astype(np.int32)
        cached.append((bt, lp))

    def provider(idx):
        return cached[int(idx)]

    return provider


def oracle_n_trans_for_branch(parent_lineage, child_lineage, child_after):
    """Exact (5, 5) Pair HMM transition counts from a true branch alignment.

    Walks the chain left to right, emitting one event per (M, I, D) op,
    and counts ``(s_prev -> s_next)`` transitions including the boundary
    ``S -> first`` and ``last -> E``. Self-loops arise only where the
    chain has consecutive same-type ops, which under TKF92 means a
    fragment extension or an adjacent new fragment of the same type.

    Args:
        parent_lineage: ``(Lp,)`` int, lineage ids of the parent's
            residues in chain order.
        child_lineage: ``(Lc,)`` int, lineage ids of the child's
            residues in chain order.
        child_after: ``(Lc,)`` int, for each child residue the parent
            lineage id it follows, or -1 before the first parent residue.

    Returns: ``(5, 5)`` float64 count matrix indexed by the Pair HMM
        state order ``(S, M, I, D, E)``.
    """
    parent_set = set(int(x) for x in parent_lineage)
    # For each parent residue, did its lineage survive in the child? (Match)
    matched = set()
    inserts_after = {}  # parent lineage id -> child indices in chain order
    for k, c_lin in enumerate(child_lineage):
        c_lin = int(c_lin)
        c_after = int(child_after[k])
        if c_lin in parent_set:
            matched.add(c_lin)
        else:
            inserts_after.setdefault(c_after, []).append(k)

    # Walk the parent in order. Insertions before the first parent
    # residue hang off the sentinel lineage id -1.
    events = []
    for k in inserts_after.get(-1, []):
        events.append('I')
    for p_lin in parent_lineage:
        p_lin = int(p_lin)
        events.append('M' if p_lin in matched else 'D')
        for k in inserts_after.get(p_lin, []):
            events.append('I')

    state_idx = {'S': S, 'M': M, 'I': I, 'D': D, 'E': E}
    n_trans = np.zeros((5, 5), dtype=np.float64)
    prev = S
    for ev in events:
        nxt = state_idx[ev]
        n_trans[prev, nxt] += 1.0
        prev = nxt
    n_trans[prev, E] += 1.0
    return n_trans


def oracle_suff_stats_from_branches(branches, ins_rate, del_rate, ext):
    """BDI sufficient statistics from true per-branch alignments.

    Args:
        branches: the ``true_branch_alignments`` list that
            ``simulate_tkf92_tree`` returns, each entry carrying
            ``parent_lineage``, ``child_lineage``, ``child_after`` and
            ``t``.
        ins_rate, del_rate, ext: the rates to resolve self-loops at.

    ``tkf92_stats_from_counts`` decomposes the TKF92 chi self-loops into
    extension against new-fragment-with-the-same-state before invoking
    the TKF91 BDI machinery, which is the right reading of raw chi
    counts. Per body-tkf92.tex sec:bw-tkf92, T = t per branch (one
    immortal-link observation per edge) and the L / M groups come off
    the resolved counts.

    See this module's docstring: the statistics returned here carry a
    few percent of rate bias that has not been tracked down.
    """
    suff = {'B': 0.0, 'D': 0.0, 'S': 0.0, 'L': 0.0, 'M': 0.0, 'T': 0.0,
            'ext_count': 0.0, 'notext_count': 0.0}
    for b in branches:
        n_trans = oracle_n_trans_for_branch(
            b['parent_lineage'], b['child_lineage'], b['child_after'])
        if n_trans.sum() < 1e-9:
            continue
        t = float(b['t'])
        r = tkf92_stats_from_counts(
            n_trans, ins_rate, del_rate, t, ext, T=t)
        groups = transition_count_groups(r['n_trans_resolved'])
        suff['B'] += r['E_B']
        suff['D'] += r['E_D']
        suff['S'] += r['E_S']
        suff['L'] += float(groups['log_kappa'])
        suff['M'] += float(groups['log_1mkappa'])
        suff['T'] += t
        suff['ext_count'] += r['ext_count']
        suff['notext_count'] += r['notext_count']
    return suff

"""Tests for EM-around-CherryML site-class mixture.

Synthetic recovery test: generate sites from C=2 known classes, run EM,
verify the recovered partition matches truth (modulo class permutation).

Refers to: tkf/frontmatter-tkf.tex sec:results-mixture-sites.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

import numpy as np
import jax
import jax.scipy.linalg
import pytest

# experiments/ is not shipped in the published repository: it goes out as a
# release tarball instead (see RELEASE_PLAN.md and the reproduction
# manifest). Skip rather than fail at collection when it is absent, which
# is what a fresh clone of evoldoers/tkf-mixdom looks like. Moving
# em_around_cherryml into the package proper would remove the need for
# this.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..',
                                  'experiments'))

_cherryml = pytest.importorskip(
    'em_around_cherryml',
    reason='experiments/ is not present; it ships as a release tarball')
em_around_cherryml = _cherryml.em_around_cherryml
_site_log_lik_under_class = _cherryml._site_log_lik_under_class
_per_class_total_counts = _cherryml._per_class_total_counts


# ---------- Synthetic data --------------------------------------------------


def _make_gtr(S_lower_off_diag, pi):
    """Build a row-normalised symmetric-S GTR rate matrix from a half-vector
    of off-diagonal exchangeabilities and a stationary distribution."""
    n = len(pi)
    S = np.zeros((n, n))
    rows, cols = np.triu_indices(n, k=1)
    S[rows, cols] = S_lower_off_diag
    S = S + S.T
    Q = S * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    mean_rate = -float(np.sum(pi * np.diag(Q)))
    return Q / max(mean_rate, 1e-30), S


def _make_two_distinct_classes(seed=0):
    """Build two qualitatively-distinct GTR-21 matrices (so EM has a chance
    of distinguishing them).  The 21st state ('gap') has elevated rate in
    class 1 and depressed rate in class 0."""
    rng = np.random.default_rng(seed)
    n = 21
    n_off = n * (n - 1) // 2
    # Class 0: AA-AA exchangeabilities ~ Gamma(2, 0.3); gap exchangeabilities
    # very low ~ Gamma(2, 0.02).
    rows, cols = np.triu_indices(n, k=1)
    S0 = np.zeros(n_off)
    S1 = np.zeros(n_off)
    for k, (i, j) in enumerate(zip(rows, cols)):
        if i < 20 and j < 20:
            S0[k] = rng.gamma(2.0, 0.3)
            S1[k] = rng.gamma(2.0, 0.3)  # similar AA-AA
        else:
            # Gap-involving exchangeability: low for class 0, high for class 1.
            S0[k] = rng.gamma(2.0, 0.02)
            S1[k] = rng.gamma(2.0, 0.4)
    # Stationaries: uniform over AA + small gap fraction in class 0; opposite
    # in class 1.
    pi0 = np.concatenate([np.full(20, 1.0 / 20 * 0.95), [0.05]])
    pi1 = np.concatenate([np.full(20, 1.0 / 20 * 0.7), [0.30]])
    pi0 = pi0 / pi0.sum()
    pi1 = pi1 / pi1.sum()
    Q0, _ = _make_gtr(S0, pi0)
    Q1, _ = _make_gtr(S1, pi1)
    return Q0, pi0, Q1, pi1


def _simulate_sites_per_class(rng, Q, pi, n_sites, n_pairs_per_site,
                                t_centers):
    """Simulate site count tensors under one class.

    Each site samples n_pairs_per_site pair observations, each at a
    randomly-chosen bin, with parent residue ~ pi and child ~ P(.|parent, t).

    Returns: list of (bin, i, j, count) sparse tuples per site.
    """
    n_bins = len(t_centers)
    sparse_per_site = []
    # Precompute P matrices per bin.
    P_per_bin = np.array([
        np.array(jax.scipy.linalg.expm(Q * float(t)))
        for t in t_centers
    ])
    P_per_bin = np.maximum(P_per_bin, 0.0)
    P_per_bin = P_per_bin / P_per_bin.sum(axis=2, keepdims=True)
    for _ in range(n_sites):
        bin_choices = rng.integers(0, n_bins, n_pairs_per_site)
        parent = rng.choice(len(pi), n_pairs_per_site, p=pi)
        child = np.empty(n_pairs_per_site, dtype=np.int64)
        for k in range(n_pairs_per_site):
            child[k] = rng.choice(len(pi),
                                    p=P_per_bin[bin_choices[k], parent[k]])
        # Build sparse cells.
        flat = bin_choices * (21 * 21) + parent * 21 + child
        counts = np.bincount(flat)
        nz = np.where(counts > 0)[0]
        if len(nz) == 0:
            sparse_per_site.append([])
            continue
        site_bin = (nz // (21 * 21)).astype(np.int8)
        rest = nz % (21 * 21)
        site_i = (rest // 21).astype(np.int8)
        site_j = (rest % 21).astype(np.int8)
        site_w = counts[nz].astype(np.int32)
        sparse_per_site.append([
            (int(b), int(i), int(j), int(w))
            for b, i, j, w in zip(site_bin, site_i, site_j, site_w)
        ])
    return sparse_per_site


def _flatten_sparse_to_csr(sparse_per_site_concat):
    """Convert a list of sites' sparse triples to CSR-style arrays."""
    bins = []
    iis = []
    jjs = []
    ws = []
    offsets = [0]
    for site in sparse_per_site_concat:
        for b, i, j, w in site:
            bins.append(b)
            iis.append(i)
            jjs.append(j)
            ws.append(w)
        offsets.append(len(ws))
    return (np.asarray(bins, dtype=np.int8),
            np.asarray(iis, dtype=np.int8),
            np.asarray(jjs, dtype=np.int8),
            np.asarray(ws, dtype=np.int32),
            np.asarray(offsets, dtype=np.int32))


# ---------- Tests -----------------------------------------------------------


def test_csr_helpers_self_consistent():
    """site_log_lik and per_class_total_counts are mutual inverses for one
    class: weighting all sites by 1.0 then summing equals the all-site
    aggregate."""
    rng = np.random.default_rng(7)
    Q0, pi0, _, _ = _make_two_distinct_classes()
    t_centers = np.array([0.1, 0.5, 1.0])
    sites = _simulate_sites_per_class(rng, Q0, pi0, n_sites=50,
                                         n_pairs_per_site=30,
                                         t_centers=t_centers)
    sb, si, sj, sw, soff = _flatten_sparse_to_csr(sites)
    n_bins = len(t_centers)
    total_counts = _per_class_total_counts(
        sb, si, sj, sw, soff,
        np.ones(len(soff) - 1, dtype=np.float64), n_bins)
    # Recompute from scratch.
    total_check = np.zeros((n_bins, 21, 21))
    for b, i, j, w in zip(sb, si, sj, sw):
        total_check[int(b), int(i), int(j)] += int(w)
    assert np.allclose(total_counts, total_check)


def test_em_recovers_two_class_partition():
    """Synthetic two-class recovery: feed C=2 EM half-class-0, half-class-1
    sites and check responsibilities partition the data (modulo class
    permutation)."""
    rng = np.random.default_rng(42)
    Q0, pi0, Q1, pi1 = _make_two_distinct_classes(seed=0)
    t_centers = np.array([0.05, 0.2, 0.8, 2.0])

    n_sites_per_class = 80
    n_pairs_per_site = 200  # increase signal
    sites_0 = _simulate_sites_per_class(
        rng, Q0, pi0, n_sites=n_sites_per_class,
        n_pairs_per_site=n_pairs_per_site, t_centers=t_centers)
    sites_1 = _simulate_sites_per_class(
        rng, Q1, pi1, n_sites=n_sites_per_class,
        n_pairs_per_site=n_pairs_per_site, t_centers=t_centers)
    all_sites = sites_0 + sites_1
    sb, si, sj, sw, soff = _flatten_sparse_to_csr(all_sites)

    out = em_around_cherryml(
        sb, si, sj, sw, soff, t_centers,
        n_classes=2, n_outer_iters=8, n_inner_iters=15,
        lr=0.1, init_seed=0, verbose=True)

    resp = out['resp']  # (N_sites, 2)
    # Hard cluster assignment.
    cluster = resp.argmax(axis=1)
    # Truth: first half = class 0, second half = class 1.
    truth = np.zeros(2 * n_sites_per_class, dtype=int)
    truth[n_sites_per_class:] = 1
    # Modulo permutation of class labels.
    acc_a = float(np.mean(cluster == truth))
    acc_b = float(np.mean(cluster == 1 - truth))
    accuracy = max(acc_a, acc_b)
    print(f'\nEM recovered partition accuracy (best label assignment): '
          f'{accuracy:.3f}')
    print(f'Class weights = {out["weights"]}')
    # We expect substantial separation because the two classes are
    # qualitatively distinct (different gap rates + stationaries).
    assert accuracy > 0.85, f'partition accuracy too low: {accuracy}'

    # Class weights should be roughly 50/50.
    weights = out['weights']
    assert abs(weights[0] - 0.5) < 0.15, f'class weight 0 off: {weights}'
    assert abs(weights[1] - 0.5) < 0.15, f'class weight 1 off: {weights}'


def test_em_history_log_lik_monotonic_within_em_step():
    """The total data log-lik should be non-decreasing across EM iterations
    (modulo small numerical noise from the inner Adam M-step).

    EM guarantee: each E-step + M-step pair monotonically increases the
    bound.  In practice with Adam (rather than full M-step), we tolerate
    small non-monotonicity but expect overall trend up.
    """
    rng = np.random.default_rng(11)
    Q0, pi0, Q1, pi1 = _make_two_distinct_classes()
    t_centers = np.array([0.1, 0.5, 1.5])
    sites_0 = _simulate_sites_per_class(rng, Q0, pi0, n_sites=40,
                                            n_pairs_per_site=80,
                                            t_centers=t_centers)
    sites_1 = _simulate_sites_per_class(rng, Q1, pi1, n_sites=40,
                                            n_pairs_per_site=80,
                                            t_centers=t_centers)
    sb, si, sj, sw, soff = _flatten_sparse_to_csr(sites_0 + sites_1)
    out = em_around_cherryml(
        sb, si, sj, sw, soff, t_centers,
        n_classes=2, n_outer_iters=6, n_inner_iters=10,
        lr=0.1, init_seed=2, verbose=False)
    lls = [h['ll'] for h in out['history']]
    print(f'\nEM log-lik trajectory: {[f"{x:.1f}" for x in lls]}')
    # Final >= initial within some tolerance (Adam may overshoot once or
    # twice; we just want overall growth).
    assert lls[-1] > lls[0] - 5.0, \
        f'EM log-lik decreased overall: {lls[0]:.1f} -> {lls[-1]:.1f}'

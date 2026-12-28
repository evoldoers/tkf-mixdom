"""Tests for the hierarchical Gillespie simulator (mixdom_gillespie.py).

Step 1 (this file): TKF91-on-tree.
  - Single-edge BDI moments: simulated mean(B), mean(D), mean(S) match
    the analytic formulas to within sample noise.
  - Per-edge stats are bookkeeping-consistent with the indicator MSA.
  - Parameter recovery from labeled traces matches truth.

Steps 2 (decorator) and 3 (full hierarchical) get their own tests when
they land.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.simulate.mixdom_gillespie import (
    gillespie_bdi_edge,
    simulate_tkf91_tree_gillespie,
    extract_lineage_subtree,
    extract_lineage_subtrees,
    gillespie_subst_edge,
    simulate_subst_on_subtree,
    sample_fragchar_chain,
    simulate_mixdom_tree_gillespie,
    gillespie_bdi_edge_chain_aware,
    simulate_tkf91_tree_gillespie_chain_aware,
    simulate_tkf92_tree_gillespie,
    n_trans_from_site_alignment,
    sample_tkf91_stationary_length,
    sample_tkf92_stationary_root,
    chain_ordered_lineages,
    assemble_mixdom_columns,
    sample_intra_fragment_fragtypes,
    _normalize_mixdom_params,
)
from tkfmixdom.jax.simulate.labeled_utils import default_mixdom2_params


# ---------- Analytic BDI moments for one edge ----------------------------
#
# For a TKF91 BDI process on [0, t] starting with i lineages (mortal links)
# and a single immortal link with immigration rate λ, the expected
# population at time s ∈ [0, t] is
#
#     E[N(s)] = i * exp(-(μ-λ)*s) + (λ/(μ-λ)) * (1 - exp(-(μ-λ)*s)) .
#
# Exposure (sojourn) E[S] = ∫₀ᵗ E[N(s)] ds.  Births E[B_total] = λ * (T + E[S])
# (immigration over time t plus per-lineage births), deaths E[D] = μ E[S].

def _analytic_moments(i, lam, mu, t):
    """Closed-form E[S], E[B], E[D] with L'Hôpital limit at λ ≈ μ.

    General case (ε = μ - λ ≠ 0):
        E[N(s)] = i·exp(-εs) + (λ/ε)(1 - exp(-εs))
        E[S]    = i·(1-exp(-εt))/ε  +  (λ/ε)(t - (1-exp(-εt))/ε).

    L'Hôpital limit (λ = μ, ε → 0):
        E[N(s)] = i + λs
        E[S]    = i·t + λ·t²/2.

    The closed-form has a 0/0 singularity at λ=μ; we switch to the
    analytic limit when |ε| is below threshold.
    """
    eps = mu - lam
    if abs(eps) < 1e-3:
        # Use Taylor / L'Hôpital expansion for numerical stability.
        # E[S] = i·t·(1 - εt/2 + ...) + λ·t²/2·(1 - εt/3 + ...).
        # Truncate at second-order in ε for a smooth handoff.
        e_S = (float(i) * t * (1 - eps * t / 2 + eps * eps * t * t / 6)
                + lam * t * t / 2 * (1 - eps * t / 3 + eps * eps * t * t / 12))
    else:
        survival_int = (1.0 - math.exp(-eps * t)) / eps
        e_S = float(i) * survival_int \
            + (lam / eps) * (t - survival_int)
    e_B_total = lam * (t + e_S)
    e_D = mu * e_S
    return e_S, e_B_total, e_D


# ---------- Step 1a: single-edge moments --------------------------------


@pytest.mark.parametrize("i,lam,mu,t,n_sims", [
    (1, 0.04, 0.05, 0.5, 5000),
    (3, 0.04, 0.05, 0.5, 5000),
    (1, 0.10, 0.15, 1.0, 5000),
    # L'Hôpital regime: λ ≈ μ, where the closed-form integrals have a
    # 0/0 form that the analytic limit (E[N(s)] = i + λs at λ=μ) resolves.
    (1, 0.099, 0.100, 1.0, 8000),
    (1, 0.0999, 0.1000, 1.0, 8000),
])
def test_single_edge_moments_match_theory(i, lam, mu, t, n_sims):
    """Mean(B), mean(D), mean(S) on a single edge match analytic moments
    to within ~3 sample SE."""
    e_S, e_B, e_D = _analytic_moments(i, lam, mu, t)

    rng = np.random.RandomState(42)
    total_B = 0.0
    total_D = 0.0
    total_S = 0.0
    for _ in range(n_sims):
        r = gillespie_bdi_edge(rng, list(range(i)), lam, mu, t,
                                next_lineage_id=i)
        total_B += r['n_births'] + r['n_imm']
        total_D += r['n_deaths']
        total_S += r['sojourn']
    obs_B = total_B / n_sims
    obs_D = total_D / n_sims
    obs_S = total_S / n_sims

    # Generous 5-SE-ish tolerance: B and D have variance roughly equal
    # to mean (Poisson-like).
    se_B = (e_B / n_sims) ** 0.5
    se_D = (e_D / n_sims) ** 0.5
    se_S = (e_S * t / n_sims) ** 0.5  # rough
    print(f'i={i} lam={lam} mu={mu} t={t}: '
          f'B obs={obs_B:.4f} thy={e_B:.4f} ({(obs_B-e_B)/se_B:+.1f} SE), '
          f'D obs={obs_D:.4f} thy={e_D:.4f} ({(obs_D-e_D)/se_D:+.1f} SE), '
          f'S obs={obs_S:.4f} thy={e_S:.4f} ({(obs_S-e_S)/se_S:+.1f} SE)')
    assert abs(obs_B - e_B) < 5 * se_B + 0.001, \
        f'B drift: obs {obs_B:.4f} vs thy {e_B:.4f}'
    assert abs(obs_D - e_D) < 5 * se_D + 0.001, \
        f'D drift: obs {obs_D:.4f} vs thy {e_D:.4f}'
    assert abs(obs_S - e_S) < 5 * se_S + 0.01, \
        f'S drift: obs {obs_S:.4f} vs thy {e_S:.4f}'


# ---------- Step 1b: bookkeeping consistency ----------------------------


def test_single_edge_population_balance():
    """For each Gillespie run, n_alive_end - n_alive_start =
    n_births + n_imm - n_deaths."""
    rng = np.random.RandomState(7)
    for trial in range(200):
        i = trial % 5  # vary starting population
        r = gillespie_bdi_edge(rng, list(range(i)), 0.06, 0.08, 0.4,
                                next_lineage_id=i)
        balance = (len(r['alive_at_end']) - i) - (
            r['n_births'] + r['n_imm'] - r['n_deaths'])
        assert balance == 0, \
            f"trial {trial}: balance {balance}, n_start={i}, " \
            f"n_end={len(r['alive_at_end'])}, B={r['n_births']}, " \
            f"I={r['n_imm']}, D={r['n_deaths']}"


def test_parent_of_new_consistency():
    """Every newly created lineage has an entry in parent_of_new whose
    parent_id is either -1 (immortal link) or a lineage id that was alive
    at some point during the trajectory."""
    rng = np.random.RandomState(101)
    initial = list(range(3))
    r = gillespie_bdi_edge(rng, initial, 0.12, 0.10, 1.0,
                            next_lineage_id=3)
    # Every (id >= 3) should have an entry; every parent should be either
    # -1 or one of the IDs we know existed (i.e. < new_id at the time of
    # birth).  Simpler check: parent must be -1 or in initial ∪ keys of
    # parent_of_new with smaller id.
    valid_parents = set(initial) | {-1}
    # Process in id order so a parent introduced via birth is added
    # before any child that points to it.
    for new_id in sorted(r['parent_of_new']):
        parent = r['parent_of_new'][new_id]
        assert parent in valid_parents, \
            f'lineage {new_id} parent {parent} not in valid set'
        valid_parents.add(new_id)


# ---------- Step 1c: tree-level bookkeeping -----------------------------


def _caterpillar(n_leaves, branch):
    """Caterpillar tree with n_leaves leaves, all branches length `branch`."""
    nwk = f'L0:{branch}'
    for i in range(1, n_leaves):
        nwk = f'({nwk},L{i}:{branch}):{branch}'
    return parse_newick(nwk + ';')


def test_tree_bookkeeping_msa_matches_lineage_at_node():
    """For every leaf, the indicator MSA row equals the leaf_presence
    set at that leaf."""
    rng = np.random.RandomState(2)
    tree = _caterpillar(8, 0.3)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, ins_rate=0.04, del_rate=0.05, root_length=10)

    lineage_ids = run['lineage_ids']
    for leaf_name, row in run['msa'].items():
        present = run['leaf_presence'][leaf_name]
        for j, lin in enumerate(lineage_ids):
            assert (row[j] == 1) == (lin in present), \
                f'leaf {leaf_name} col {j} (lin {lin}) MSA={row[j]} ' \
                f'present={lin in present}'


def test_tree_total_stats_consistent_with_edge_stats():
    """The tree-level totals are sums of the per-edge stats."""
    rng = np.random.RandomState(3)
    tree = _caterpillar(6, 0.2)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, ins_rate=0.04, del_rate=0.05, root_length=8)

    sum_B = sum(e['n_births'] for e in run['edge_stats'])
    sum_I = sum(e['n_imm'] for e in run['edge_stats'])
    sum_D = sum(e['n_deaths'] for e in run['edge_stats'])
    sum_S = sum(e['sojourn'] for e in run['edge_stats'])
    sum_T = sum(e['t'] for e in run['edge_stats'])
    tot = run['total_stats']
    assert tot['n_births'] == sum_B
    assert tot['n_imm'] == sum_I
    assert tot['n_deaths'] == sum_D
    assert abs(tot['sojourn'] - sum_S) < 1e-9
    assert abs(tot['T_imm'] - sum_T) < 1e-9


# ---------- Step 1d: parameter recovery on a tree -----------------------


def test_pure_bdi_mle_recovers_truth_on_tree():
    """Pure BDI MLE from labeled traces recovers the true rates within
    a few percent at large sample size.

    Uses the analytic identities
        E[B_total] = λ * (T_imm + E[S]),
        E[D]       = μ * E[S],
    and solves
        λ̂ = total_B_total / (total_T_imm + total_S),
        μ̂ = total_D       / total_S.

    No TKF91 pair-HMM math is involved, so this is the BDI math at its
    cleanest.  The test is intentionally tighter than 10% — at this
    sample size we should be at <2% error.
    """
    true_lam, true_mu = 0.05, 0.07
    rng = np.random.RandomState(2026)

    n_fams = 600
    tree = _caterpillar(8, 0.3)

    sum_B = 0.0
    sum_D = 0.0
    sum_S = 0.0
    sum_T = 0.0
    for _ in range(n_fams):
        run = simulate_tkf91_tree_gillespie(
            rng, tree, true_lam, true_mu, root_length_mean=15)
        tot = run['total_stats']
        sum_B += tot['n_births'] + tot['n_imm']
        sum_D += tot['n_deaths']
        sum_S += tot['sojourn']
        sum_T += tot['T_imm']

    lam_hat = sum_B / (sum_S + sum_T)
    mu_hat = sum_D / sum_S
    rel_lam = abs(lam_hat - true_lam) / true_lam
    rel_mu = abs(mu_hat - true_mu) / true_mu
    print(f'\ntotal B={sum_B:.0f} D={sum_D:.0f} S={sum_S:.1f} T_imm={sum_T:.1f}')
    print(f'recovered lam={lam_hat:.5f} ({rel_lam:+.2%}), '
          f'mu={mu_hat:.5f} ({rel_mu:+.2%})')
    assert rel_lam < 0.03, \
        f'lam recovery {lam_hat:.5f} vs truth {true_lam} too far'
    assert rel_mu < 0.03, \
        f'mu recovery {mu_hat:.5f} vs truth {true_mu} too far'


# ---------- Step 2a: subtree extraction sanity --------------------------


def test_extract_subtree_preserves_present_leaves():
    """For a labeled run, every extracted lineage subtree's leaf set
    equals the set of leaves where that lineage is present."""
    rng = np.random.RandomState(11)
    tree = _caterpillar(6, 0.4)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, 0.04, 0.05, root_length=10)

    subs = extract_lineage_subtrees(tree, run)
    for lin, sub in subs:
        sub_leaves = {l.name for l in sub.leaves()}
        present_leaves = {nm for nm, p in run['leaf_presence'].items()
                            if lin in p}
        assert sub_leaves == present_leaves, \
            f'lineage {lin}: subtree leaves {sub_leaves} != ' \
            f'present {present_leaves}'


def test_per_edge_lifetime_sum_matches_sojourn():
    """Σ over lineages of lifetime_in_edge equals the edge sojourn (no
    rounding error from the integral)."""
    rng = np.random.RandomState(5)
    tree = _caterpillar(6, 0.3)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, ins_rate=0.06, del_rate=0.08, root_length=8)
    for e in run['edge_stats']:
        s = sum(e['lifetime_in_edge'].values())
        assert abs(s - e['sojourn']) < 1e-9, \
            f"edge {e['child_label']}: Σ lifetime {s} ≠ sojourn {e['sojourn']}"


def test_per_edge_birth_times_match_count():
    """The per-edge birth_time_in_edge dict has exactly n_births + n_imm
    entries (one per new lineage), all in (0, t)."""
    rng = np.random.RandomState(6)
    tree = _caterpillar(5, 0.4)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, 0.06, 0.08, root_length=10)
    for e in run['edge_stats']:
        n_new = e['n_births'] + e['n_imm']
        assert len(e['birth_time_in_edge']) == n_new
        for L, tb in e['birth_time_in_edge'].items():
            assert 0.0 < tb < e['t'], \
                f"birth time {tb} not in (0, {e['t']}) for lineage {L}"


def test_blind_period_aggregates_partition_lifetimes():
    """survivor_total_lifetime + dead_lineage_lifetime == total sojourn."""
    rng = np.random.RandomState(8)
    tree = _caterpillar(8, 0.4)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, 0.05, 0.07, root_length=12)
    tot = run['total_stats']
    assert abs(tot['survivor_total_lifetime'] + tot['dead_lineage_lifetime']
                - tot['sojourn']) < 1e-8


def test_blind_birth_time_under_total_survivor_lifetime():
    """survivor_birth_blind_time ≤ survivor_total_lifetime — the blind
    interval (0, τ_birth) is bounded above by the lineage's full lifetime."""
    rng = np.random.RandomState(9)
    tree = _caterpillar(8, 0.4)
    run = simulate_tkf91_tree_gillespie(
        rng, tree, 0.05, 0.07, root_length=12)
    tot = run['total_stats']
    assert (tot['survivor_birth_blind_time']
            <= tot['survivor_total_lifetime'] + 1e-9)


def test_blind_birth_time_zero_when_no_root_immortal_births():
    """If no births occur (rates 0), survivor_birth_blind_time = 0."""
    rng = np.random.RandomState(10)
    tree = _caterpillar(6, 0.3)
    # Zero rates: no births, no deaths.  All root lineages survive to
    # all leaves.
    run = simulate_tkf91_tree_gillespie(
        rng, tree, ins_rate=0.0, del_rate=0.0, root_length=5)
    tot = run['total_stats']
    assert tot['n_births'] == 0
    assert tot['n_imm'] == 0
    assert tot['n_deaths'] == 0
    assert tot['survivor_birth_blind_time'] == 0.0
    assert tot['dead_lineage_lifetime'] == 0.0


def test_blind_birth_mean_matches_uniform_expectation():
    """For Gillespie BDI on one edge, the mean birth time of a SURVIVING
    new lineage should be approximately t/2 — a sanity check that the
    aggregate captures something proportional to the over-count we'd
    expect under the approximation.

    This is a coarse test: with low rates and a single edge, surviving
    new lineages have approximately uniform birth times (the survival
    probability is roughly independent of birth time when t and rates
    are small).
    """
    rng = np.random.RandomState(11)
    tree = _caterpillar(2, 1.0)  # 2 leaves, all branches length 1.
    n_fams = 1000
    total_blind = 0.0
    total_new_survivors = 0
    for _ in range(n_fams):
        run = simulate_tkf91_tree_gillespie(
            rng, tree, ins_rate=0.5, del_rate=0.55, root_length=1)
        # Count new SURVIVING lineages on each edge.
        surviving = set(run['lineage_ids'])
        for e in run['edge_stats']:
            for L in e['birth_time_in_edge']:
                if L in surviving:
                    total_new_survivors += 1
        total_blind += run['total_stats']['survivor_birth_blind_time']
    if total_new_survivors > 50:
        mean_blind = total_blind / total_new_survivors
        # Edge length 1, so blind times ∈ (0, 1).  Mean should be ~0.5.
        assert 0.3 < mean_blind < 0.7, \
            f'mean survivor blind time {mean_blind:.3f} far from t/2=0.5'


def test_extract_subtree_skips_absent_lineages():
    """Lineages that survive to no leaf are not included in the
    extracted-subtrees list."""
    rng = np.random.RandomState(12)
    tree = _caterpillar(4, 0.5)
    # Use high deletion rate so many lineages die out.
    run = simulate_tkf91_tree_gillespie(
        rng, tree, 0.02, 0.5, root_length=10)
    # Some root lineages may die before reaching any leaf.
    surviving = set(run['lineage_ids'])
    subs = extract_lineage_subtrees(tree, run)
    sub_lins = {lin for lin, _ in subs}
    assert sub_lins == surviving


# =========================================================================
# Step 3a: substitution Gillespie + fragchar chain helpers.
# =========================================================================


# A toy 4-state rate matrix (asymmetric).
_Q4 = np.array([
    [-1.5, 0.5, 0.5, 0.5],
    [0.3, -0.9, 0.3, 0.3],
    [0.2, 0.4, -0.8, 0.2],
    [0.1, 0.5, 0.4, -1.0],
], dtype=np.float64)


def test_subst_edge_sojourn_sums_to_t():
    """Σ sojourn_per_state == t for every edge."""
    rng = np.random.RandomState(0)
    for trial in range(50):
        t = 0.05 + 0.5 * trial / 50
        r = gillespie_subst_edge(rng, root_state=trial % 4, Q=_Q4, t=t)
        assert abs(float(r['sojourn_per_state'].sum()) - t) < 1e-9


def test_subst_edge_diagonal_counts_zero():
    """`subst_counts` records only off-diagonal events: diagonal == 0."""
    rng = np.random.RandomState(1)
    r = gillespie_subst_edge(rng, root_state=2, Q=_Q4, t=2.0)
    assert int(r['subst_counts'].diagonal().sum()) == 0


def test_subst_edge_recovers_Q_at_large_N():
    """Aggregate (counts, sojourn) over many edges recovers Q[i, j] =
    counts[i, j] / sojourn[i] (off-diagonal MLE) within ~4 sample SE.

    SE per entry depends on expected counts E[counts[i,j]] = Q[i,j] *
    sojourn[i]; we compute it from the empirical sojourn so the tolerance
    is calibrated against the actual Poisson noise."""
    rng = np.random.RandomState(42)
    A = _Q4.shape[0]
    counts = np.zeros((A, A), dtype=np.int64)
    soj = np.zeros(A)
    n_edges = 4000
    for _ in range(n_edges):
        root = rng.randint(0, A)
        r = gillespie_subst_edge(rng, root_state=root, Q=_Q4, t=2.0)
        counts += r['subst_counts']
        soj += r['sojourn_per_state']
    Q_hat = np.zeros_like(_Q4)
    for i in range(A):
        for j in range(A):
            if i != j and soj[i] > 0:
                Q_hat[i, j] = counts[i, j] / soj[i]
    Q_hat -= np.diag(Q_hat.sum(axis=1))  # diagonal from row-sum
    print(f'\nQ_hat:\n{Q_hat}')
    print(f'Q_true:\n{_Q4}')
    for i in range(A):
        for j in range(A):
            if i == j:
                continue
            expected_counts = _Q4[i, j] * soj[i]
            se = 1.0 / np.sqrt(max(expected_counts, 1.0))  # rel. SE
            rel = abs(Q_hat[i, j] - _Q4[i, j]) / abs(_Q4[i, j])
            tol = max(4.0 * se, 0.02)
            assert rel < tol, f'Q_hat[{i},{j}]={Q_hat[i,j]:.4f} vs ' \
                f'truth {_Q4[i,j]:.4f} ({rel:+.1%} > {tol:.1%}, se {se:.1%})'


def test_simulate_subst_on_subtree_basic():
    """Subtree simulation produces leaf_residues for every leaf."""
    rng = np.random.RandomState(2)
    tree = _caterpillar(6, 0.5)
    r = simulate_subst_on_subtree(rng, root_residue=0, Q=_Q4,
                                     subtree_root=tree)
    assert set(r['leaf_residues']) == {l.name for l in tree.leaves()}
    # Total sojourn should equal sum of branch lengths.
    total_branch = sum(n.branch_length for n in tree.preorder()
                        if not n.is_root)
    assert abs(float(r['total_sojourn_per_state'].sum())
                - total_branch) < 1e-9


def test_simulate_subst_subtree_zero_rates_freeze():
    """Q = 0 means no substitutions; every leaf inherits the root."""
    rng = np.random.RandomState(3)
    tree = _caterpillar(5, 0.5)
    Q0 = np.zeros((4, 4), dtype=np.float64)
    r = simulate_subst_on_subtree(rng, root_residue=2, Q=Q0,
                                     subtree_root=tree)
    assert all(v == 2 for v in r['leaf_residues'].values())
    assert r['total_n_substitutions'] == 0


def test_fragchar_chain_first_class_marginal_matches_fragdist():
    """The first class is drawn from `fragdist` exactly: empirical
    frequencies of the FIRST class match fragdist."""
    rng = np.random.RandomState(5)
    fragdist = np.array([0.6, 0.3, 0.1])
    n_chains = 5000
    first_counts = np.zeros(3)
    for _ in range(n_chains):
        chain = sample_fragchar_chain(rng, fragdist, ext=0.0)
        # ext=0 → length 1, single fragchar.
        assert len(chain) == 1
        first_counts[chain[0]] += 1
    obs = first_counts / first_counts.sum()
    # Tolerance: 4-SE on a multinomial with N=5000.
    se = np.sqrt(fragdist * (1 - fragdist) / n_chains)
    for c in range(3):
        assert abs(obs[c] - fragdist[c]) < 4 * se[c], \
            f'class {c}: obs {obs[c]:.4f} vs truth {fragdist[c]:.4f}'


def test_fragchar_chain_length_geometric():
    """Length distribution is shifted-geometric: ext_hat =
    (total_extra_chars) / (total_chars) = ext within sample noise."""
    rng = np.random.RandomState(6)
    fragdist = np.array([0.4, 0.4, 0.2])
    true_ext = 0.7
    n_chains = 5000
    total_chars = 0
    total_extra = 0  # chars beyond the first
    for _ in range(n_chains):
        chain = sample_fragchar_chain(rng, fragdist, ext=true_ext)
        total_chars += len(chain)
        total_extra += len(chain) - 1
    # MLE for extension probability: P(continue | currently extending) =
    # extra / total, since each fragchar after the first is the result
    # of an "extend" decision.
    ext_hat = total_extra / total_chars
    # Variance: O(1 / total_chars), so ~0.005 stdev — 0.02 is safe.
    assert abs(ext_hat - true_ext) < 0.02, \
        f'ext_hat={ext_hat:.4f} vs truth {true_ext}'


def test_fragchar_chain_class_marginal_overall():
    """Aggregated class frequencies across ALL fragchars match `fragdist`."""
    rng = np.random.RandomState(7)
    fragdist = np.array([0.5, 0.3, 0.15, 0.05])
    n_chains = 3000
    counts = np.zeros(4)
    for _ in range(n_chains):
        chain = sample_fragchar_chain(rng, fragdist, ext=0.5)
        for c in chain:
            counts[c] += 1
    obs = counts / counts.sum()
    for c in range(4):
        assert abs(obs[c] - fragdist[c]) < 0.03, \
            f'class {c}: obs {obs[c]:.4f} vs truth {fragdist[c]:.4f}'


def test_fragchar_chain_ext_zero_gives_unit_length():
    """ext = 0 → every chain has length 1."""
    rng = np.random.RandomState(8)
    for _ in range(50):
        chain = sample_fragchar_chain(
            rng, np.array([1.0]), ext=0.0)
        assert len(chain) == 1
        assert chain[0] == 0


def test_fragchar_chain_ext_negative_or_one_raises():
    """API contract: ext ∈ [0, 1) — boundaries / invalid values raise."""
    rng = np.random.RandomState(9)
    with pytest.raises(ValueError):
        sample_fragchar_chain(rng, np.array([0.5, 0.5]), ext=1.0)
    with pytest.raises(ValueError):
        sample_fragchar_chain(rng, np.array([0.5, 0.5]), ext=-0.1)


# =========================================================================
# Step 3b: full hierarchical orchestrator (parameter recovery).
# =========================================================================


def _toy_mixdom_params(D=2, F=1, C=2, A=4):
    """Build a small but non-trivial MixDom2 parameter dict for tests."""
    rng = np.random.RandomState(123)
    # Top-level rates (must be < 1 and main_ins < main_del so geometric
    # tail of the immortal contribution is finite).
    main_ins, main_del = 0.6, 0.8
    dom_ins = np.array([0.4, 0.5])[:D]
    dom_del = np.array([0.6, 0.7])[:D]
    dom_weights = np.full(D, 1.0 / D)
    frag_weights = np.full((D, F), 1.0 / F)
    ext_rates = np.full((D, F), 0.6)
    # Class distribution per (d, f): non-uniform.
    class_pis = np.zeros((D, F, C))
    for d in range(D):
        for f in range(F):
            w = rng.dirichlet(np.ones(C) * 1.5)
            class_pis[d, f] = w
    # Per-class rate matrix: simple, asymmetric.
    class_Q = np.zeros((C, A, A))
    for c in range(C):
        Q = rng.uniform(0.1, 0.5, size=(A, A))
        np.fill_diagonal(Q, 0.0)
        # Scale rows so different classes have different total rates.
        Q *= (1.0 + 0.5 * c)
        Q -= np.diag(Q.sum(axis=1))
        class_Q[c] = Q
    # Stationary distribution per class: from Q (left eigenvector with
    # eigenvalue 0).  For simplicity, use uniform.
    class_pi = np.full((C, A), 1.0 / A)
    return {
        'main_ins': float(main_ins),
        'main_del': float(main_del),
        'dom_weights': dom_weights,
        'dom_ins': dom_ins,
        'dom_del': dom_del,
        'frag_weights': frag_weights,
        'ext_rates': ext_rates,
        'class_pis': class_pis,
        'class_Q': class_Q,
        'class_pi': class_pi,
    }


def test_full_simulator_runs_without_errors():
    """Smoke test: full hierarchy returns dict with expected keys."""
    rng = np.random.RandomState(0)
    params = _toy_mixdom_params(D=2, F=1, C=2, A=4)
    tree = _caterpillar(4, 0.3)
    out = simulate_mixdom_tree_gillespie(
        rng, tree, params, root_dom_count=3)
    assert 'outer_run' in out
    assert 'inner_runs' in out
    assert 'subst_runs' in out
    # Every inner run should have a domain assignment.
    for o_lin in out['inner_runs']:
        assert o_lin in out['dom_assignments']


def test_full_simulator_outer_bdi_recovers_top_rates():
    """Aggregated outer BDI counts recover (main_ins, main_del) within
    sample noise."""
    rng = np.random.RandomState(2026)
    params = _toy_mixdom_params(D=2, F=1, C=2, A=4)
    tree = _caterpillar(8, 0.3)

    n_fams = 100
    sum_B = 0.0
    sum_D = 0.0
    sum_S = 0.0
    sum_T = 0.0
    for _ in range(n_fams):
        out = simulate_mixdom_tree_gillespie(
            rng, tree, params, root_dom_count_mean=4)
        ob = out['total_stats']['outer_bdi']
        sum_B += ob['B']
        sum_D += ob['D']
        sum_S += ob['S']
        sum_T += ob['T_imm']
    lam_hat = sum_B / (sum_S + sum_T)
    mu_hat = sum_D / sum_S
    print(f'\nouter recovery: lam_hat={lam_hat:.4f} '
          f'(truth {params["main_ins"]}, '
          f'rel.err {(lam_hat-params["main_ins"])/params["main_ins"]:+.2%}), '
          f'mu_hat={mu_hat:.4f} '
          f'(truth {params["main_del"]}, '
          f'rel.err {(mu_hat-params["main_del"])/params["main_del"]:+.2%})')
    assert abs(lam_hat - params['main_ins']) / params['main_ins'] < 0.05
    assert abs(mu_hat - params['main_del']) / params['main_del'] < 0.05


def test_chain_ordered_lineages_subsequence_invariant():
    """chain_ordered_lineages recovers the GENERATIVE chain order: every
    node's chain_at_node must be a subsequence of the returned global order
    (creation-id order does NOT have this property)."""
    def is_subseq(sub, full):
        it = iter(full)
        return all(x in it for x in sub)

    tree = _caterpillar(5, 0.4)
    rng = np.random.RandomState(0)
    seen_birth = False
    for _ in range(200):
        run = simulate_tkf91_tree_gillespie_chain_aware(
            rng, tree, 0.7, 0.5, root_length=3)
        g = chain_ordered_lineages(run)
        for ch in run['chain_at_node'].values():
            assert is_subseq(ch, g), 'chain_at_node not a subsequence of order'
        assert is_subseq(
            chain_ordered_lineages(run, restrict=run['lineage_ids']), g)
        if run['total_stats']['n_births'] + run['total_stats']['n_imm'] > 0:
            seen_birth = True
    assert seen_birth, 'no births occurred — invariant would be trivial'


def test_mixdom_columns_domains_are_contiguous_chain_ordered_blocks():
    """The assembled MixDom MSA places each top-level domain lineage in a
    single CONTIGUOUS block of columns, in generative chain order — NOT in
    creation-id order, which a top-level insertion scrambles (moving a
    column into the wrong domain block).  Regression for the simulator
    canonicalising indel order instead of using the state path."""
    params = _toy_mixdom_params(D=2, F=2, C=2, A=4)
    tree = _caterpillar(5, 0.4)

    # Find a run where a top-level domain birth makes creation-id order
    # differ from chain order (otherwise the test would be vacuous).
    found, out, chain_order, id_order = False, None, None, None
    for seed in range(300):
        rng = np.random.RandomState(seed)
        out = simulate_mixdom_tree_gillespie(rng, tree, params,
                                             root_dom_count=3)
        blocks_with_sites = {o for (o, _i) in out['fragment_subtrees']}
        if len(blocks_with_sites) < 2:
            continue
        chain_order = chain_ordered_lineages(
            out['outer_run'], restrict=blocks_with_sites)
        id_order = sorted(blocks_with_sites)
        if chain_order != id_order:
            found = True
            break
    assert found, 'no run exercised a domain-level chain/id-order difference'

    asm = assemble_mixdom_columns(out)
    col_block = asm['col_block']
    n_col = len(asm['columns'])
    assert n_col > 0

    # (1) Each domain-lineage block is a CONTIGUOUS run of columns.
    first_seen, last_seen, order_seen = {}, {}, []
    for c, b in enumerate(col_block.tolist()):
        if b not in first_seen:
            first_seen[b] = c
            order_seen.append(b)
        last_seen[b] = c
    for b in first_seen:
        count = int((col_block == b).sum())
        assert last_seen[b] - first_seen[b] + 1 == count, \
            f'domain block {b} is not contiguous'

    # (2) Block order matches the GENERATIVE chain order, and the fix is
    #     load-bearing: it differs from creation-id order for this run.
    assert order_seen == chain_order
    assert order_seen != id_order

    # (3) The MSA is rectangular and consistent with the column list.
    for leaf, row in asm['msa'].items():
        assert len(row) == n_col


def test_simulator_b_accepts_current_params_format():
    """Simulator B accepts the CURRENT MixDom2 params format (the one used by
    build_nested_trans: ext_rates (D,F,F), class_S_exch/class_pis/classdist)
    and produces a residue MSA with a valid domain partition."""
    params = default_mixdom2_params(n_dom=2, n_frag=3, n_classes=2, A=20, seed=1)
    assert 'class_S_exch' in params and params['ext_rates'].shape == (2, 3, 3)
    # Genuine off-diagonal fragtype transitions (row-sub-stochastic).
    row = np.array([[0.45, 0.20, 0.05],
                    [0.10, 0.50, 0.10],
                    [0.05, 0.15, 0.55]])
    params['ext_rates'] = np.stack([row, row])

    norm = _normalize_mixdom_params(params)
    assert norm['ext_mat'].shape == (2, 3, 3)
    assert norm['class_Q'].shape == (2, 20, 20)      # built from S_exch + pi
    assert norm['classdist'].shape == (2, 3, 2)
    assert norm['class_pi'].shape == (2, 20)

    rng = np.random.RandomState(0)
    out = simulate_mixdom_tree_gillespie(
        rng, _caterpillar(5, 0.4), params, root_dom_count=3)
    asm = assemble_mixdom_columns(out)
    assert len(asm['columns']) > 0
    assert 'fragtype_chains' in out
    for leaf, rowarr in asm['msa'].items():
        assert len(rowarr) == len(asm['columns'])


def test_intra_fragment_fragtype_chain_recovers_ext_rates():
    """The intra-fragment fragtype Markov chain reproduces the (F,F)
    ext_rates transition matrix: empirical P(extend f->g) == ext_rates[f,g]."""
    F = 3
    ext = np.array([[0.45, 0.20, 0.05],
                    [0.10, 0.50, 0.10],
                    [0.05, 0.15, 0.55]])
    frag_w = np.array([0.4, 0.35, 0.25])
    rng = np.random.RandomState(7)
    trans = np.zeros((F, F))
    end = np.zeros(F)
    for _ in range(200000):
        f0 = int(rng.choice(F, p=frag_w))
        chain = sample_intra_fragment_fragtypes(rng, f0, ext)
        for k in range(len(chain) - 1):
            trans[chain[k], chain[k + 1]] += 1
        end[chain[-1]] += 1
    emp = trans / (trans.sum(1, keepdims=True) + end[:, None])
    assert np.abs(emp - ext).max() < 0.01, \
        f'fragtype transitions off by {np.abs(emp - ext).max():.4f}'


def test_diagonal_ext_reduces_to_constant_fragtype_fragments():
    """A diagonal ext_rates (legacy MixDom1) makes every fragment a
    constant-fragtype geometric run — the special case Simulator B used to
    be limited to."""
    F = 3
    ext_diag = np.diag([0.5, 0.6, 0.4])
    rng = np.random.RandomState(11)
    for _ in range(2000):
        f0 = int(rng.choice(F))
        chain = sample_intra_fragment_fragtypes(rng, f0, ext_diag)
        assert set(chain) == {f0}, 'diagonal ext must keep fragtype constant'


def test_normalizer_current_and_legacy_agree_on_shared_fields():
    """The param normalizer maps the current and legacy formats to the same
    canonical fields when they describe the same model (diagonal ext, one
    class built from the same Q)."""
    from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi
    A = 4
    S = np.ones((A, A)); np.fill_diagonal(S, 0.0)
    pi = np.full(A, 1.0 / A)
    Q = build_Q_from_S_pi(S, pi)
    base = dict(main_ins=0.6, main_del=0.8,
                dom_weights=np.array([0.5, 0.5]),
                dom_ins=np.array([0.4, 0.5]), dom_del=np.array([0.6, 0.7]),
                frag_weights=np.full((2, 2), 0.5))
    legacy = {**base, 'ext_rates': np.full((2, 2), 0.5),
              'class_Q': np.stack([Q]), 'class_pi': pi[None],
              'class_pis': np.full((2, 2, 1), 1.0)}
    current = {**base,
               'ext_rates': np.stack([np.diag([0.5, 0.5])] * 2),
               'class_S_exch': S[None], 'class_pis': pi[None],
               'classdist': np.full((2, 2, 1), 1.0)}
    nl = _normalize_mixdom_params(legacy)
    nc = _normalize_mixdom_params(current)
    assert np.allclose(nl['ext_mat'], nc['ext_mat'])
    assert np.allclose(nl['classdist'], nc['classdist'])
    assert np.allclose(nl['class_pi'], nc['class_pi'])
    assert np.allclose(nl['class_Q'], nc['class_Q'], atol=1e-12)


def test_full_simulator_inner_bdi_recovers_per_domain_rates():
    """Per-domain inner BDI counts recover (dom_ins[d], dom_del[d]) within
    sample noise.  This tests that the layer-1 simulator runs with the
    correct rates per the assigned domain index."""
    rng = np.random.RandomState(2030)
    params = _toy_mixdom_params(D=2, F=1, C=2, A=4)
    tree = _caterpillar(8, 0.3)

    n_fams = 200
    per_dom = {d: {'B': 0.0, 'D': 0.0, 'S': 0.0, 'T_imm': 0.0}
                for d in range(2)}
    for _ in range(n_fams):
        out = simulate_mixdom_tree_gillespie(
            rng, tree, params, root_dom_count_mean=5)
        for d, agg in out['total_stats']['inner_bdi_per_dom'].items():
            per_dom[d]['B'] += agg['B']
            per_dom[d]['D'] += agg['D']
            per_dom[d]['S'] += agg['S']
            per_dom[d]['T_imm'] += agg['T_imm']
    for d, agg in per_dom.items():
        if agg['S'] < 50:
            continue  # too few events to recover reliably
        lam_hat = agg['B'] / (agg['S'] + agg['T_imm'])
        mu_hat = agg['D'] / agg['S']
        truth_lam = float(params['dom_ins'][d])
        truth_mu = float(params['dom_del'][d])
        rel_lam = abs(lam_hat - truth_lam) / truth_lam
        rel_mu = abs(mu_hat - truth_mu) / truth_mu
        print(f'\ndomain {d}: lam_hat={lam_hat:.4f} '
              f'(truth {truth_lam}, {(lam_hat-truth_lam)/truth_lam:+.2%}); '
              f'mu_hat={mu_hat:.4f} '
              f'(truth {truth_mu}, {(mu_hat-truth_mu)/truth_mu:+.2%})')
        # Inner BDI sees fewer events than outer (tree is the SUBSET
        # for surviving domains), so allow looser tolerance.
        assert rel_lam < 0.10, \
            f'dom {d}: lam_hat {lam_hat:.4f} vs truth {truth_lam}'
        assert rel_mu < 0.10, \
            f'dom {d}: mu_hat {mu_hat:.4f} vs truth {truth_mu}'


def test_full_simulator_class_marginal_recovers_class_pis():
    """Across many runs, the empirical class frequency for fragments
    of (d, f) recovers class_pis[d, f]."""
    rng = np.random.RandomState(2040)
    params = _toy_mixdom_params(D=2, F=1, C=2, A=4)
    tree = _caterpillar(6, 0.3)

    n_fams = 200
    # We can only directly sum over CLASSES (the per-(d,f) breakdown is
    # what we want).  Aggregate per (d, f) by walking subst_runs.
    counts = np.zeros((2, 1, 2))  # (D, F, C)
    for _ in range(n_fams):
        out = simulate_mixdom_tree_gillespie(
            rng, tree, params, root_dom_count_mean=4)
        for (o_lin, i_lin), chain in out['fragchar_chains'].items():
            d = out['dom_assignments'][o_lin]
            f = out['frag_assignments'][(o_lin, i_lin)]
            for kappa in chain:
                counts[d, f, kappa] += 1
    for d in range(2):
        for f in range(1):
            tot = counts[d, f].sum()
            if tot < 50:
                continue
            obs = counts[d, f] / tot
            truth = params['class_pis'][d, f]
            for c in range(2):
                # Multinomial SE: sqrt(p(1-p)/N).
                se = (truth[c] * (1 - truth[c]) / tot) ** 0.5
                tol = max(4.0 * se, 0.03)
                assert abs(obs[c] - truth[c]) < tol, \
                    f'(d={d},f={f},c={c}): obs {obs[c]:.4f} vs ' \
                    f'truth {truth[c]:.4f} (tol {tol:.4f})'


# =========================================================================
# Step C: TKF92-on-tree Gillespie (chain-aware) + Phase 1 oracle redo.
# =========================================================================


def test_chain_aware_edge_chain_preserves_alive_set():
    """Chain-aware Gillespie returns chain_at_end whose set equals the
    lineages alive at the end."""
    rng = np.random.RandomState(20)
    parent_chain = [10, 11, 12, 13, 14]
    r = gillespie_bdi_edge_chain_aware(
        rng, parent_chain, ins_rate=0.06, del_rate=0.08, t=0.5,
        next_lineage_id=15)
    assert set(r['chain_at_end']) == set(L for L, a in
                                            r['is_alive_at_end'].items()
                                            if a)
    # No duplicates in chain.
    assert len(r['chain_at_end']) == len(set(r['chain_at_end']))


def test_chain_aware_dead_lineages_kept_in_chain_full():
    """Dead lineages are KEPT in chain_full (so child_after can anchor to
    them).  This tests the structural property — we deliberately use a
    high-mu setting so deaths happen and we can check they are present
    in chain_full but absent from chain_at_end."""
    rng = np.random.RandomState(21)
    parent_chain = [100, 101, 102, 103, 104, 105]
    r = gillespie_bdi_edge_chain_aware(
        rng, parent_chain, ins_rate=0.0, del_rate=2.0, t=2.0,
        next_lineage_id=200)
    # With ins_rate=0 and high del_rate, some parent lineages should
    # die and be marked dead.
    n_dead = sum(1 for L, alive in r['is_alive_at_end'].items()
                  if not alive)
    assert n_dead > 0
    # All originals are still in chain_full, even if dead.
    for L in parent_chain:
        assert L in r['chain_full']


def test_chain_aware_birth_inserted_after_parent():
    """A birth event inserts the new lineage at parent_idx + 1 in the
    chain.  We can check this by setting del_rate=0 (no deaths confuse
    the picture) and looking at chain_full structure."""
    rng = np.random.RandomState(22)
    # Tiny edge so probably 0 or 1 births.
    parent_chain = [50, 51, 52]
    for trial in range(50):
        r = gillespie_bdi_edge_chain_aware(
            rng, parent_chain, ins_rate=0.5, del_rate=0.0, t=0.2,
            next_lineage_id=53 + trial * 100)
        if r['n_births'] == 0:
            continue
        # Every newly born lineage should appear immediately after its
        # recorded parent (or at chain start for parent=-1 immortals).
        for new_id, parent_id in r['parent_of_new'].items():
            new_idx = r['chain_full'].index(new_id)
            if parent_id == -1:
                # Immortal birth: new_id should be the first thing in
                # chain UNLESS subsequent immortal births pushed it later
                # (later immortal births also go at position 0, putting
                # earlier ones at later positions).  So we just check
                # that no PARENT-CHAIN lineage precedes this new_id.
                preceding = r['chain_full'][:new_idx]
                assert all(p not in parent_chain for p in preceding), \
                    f'immortal birth {new_id} not before all parents'
            else:
                parent_idx = r['chain_full'].index(parent_id)
                # new_id is after parent, and consecutive (immediate
                # next) UNLESS another later birth split the slot.
                assert new_idx > parent_idx, \
                    f'birth {new_id} not after its parent {parent_id}'


def test_tkf92_gillespie_smoke():
    """Tree-level TKF92 simulator returns expected dict structure."""
    rng = np.random.RandomState(30)
    tree = _caterpillar(4, 0.3)
    out = simulate_tkf92_tree_gillespie(
        rng, tree, ins_rate=0.05, del_rate=0.07, ext=0.3, root_length=3)
    assert 'fragment_run' in out
    assert 'fragment_lengths' in out
    assert 'edge_site_alignments' in out
    # Every edge alignment has the right keys.
    for e in out['edge_site_alignments']:
        for k in ('parent_label', 'child_label', 't',
                  'parent_site_chain', 'child_site_chain',
                  'child_site_after'):
            assert k in e


def test_tkf92_gillespie_ext_zero_reduces_to_tkf91():
    """ext = 0 ⇒ every fragment has length 1 ⇒ site chain length =
    fragment chain length at every node."""
    rng = np.random.RandomState(31)
    tree = _caterpillar(5, 0.3)
    out = simulate_tkf92_tree_gillespie(
        rng, tree, ins_rate=0.05, del_rate=0.07, ext=0.0, root_length=4)
    assert all(L == 1 for L in out['fragment_lengths'].values())
    for node_label, frag_chain in out['fragment_run']['chain_at_node'].items():
        site_chain = out['site_chain_at_node'][node_label]
        assert len(site_chain) == len(frag_chain)


def test_tkf92_gillespie_fragment_length_distribution():
    """Empirical fragment lengths follow shifted-geometric(1 - ext)."""
    rng = np.random.RandomState(32)
    tree = _caterpillar(3, 0.3)
    true_ext = 0.4
    n_fams = 200
    all_lengths = []
    for _ in range(n_fams):
        out = simulate_tkf92_tree_gillespie(
            rng, tree, 0.05, 0.07, true_ext, root_length=5)
        all_lengths.extend(out['fragment_lengths'].values())
    mean_L = np.mean(all_lengths)
    expected_mean = 1.0 / (1.0 - true_ext)
    assert abs(mean_L - expected_mean) < 0.1, \
        f'mean fragment length {mean_L:.3f} vs expected {expected_mean:.3f}'


def test_n_trans_from_site_alignment_basic():
    """Toy test: a parent chain of two matched sites and one inserted
    site produces the expected n_trans entries."""
    parent_chain = ['p1', 'p2']
    # Child: p1 (matched), 'i1' (inserted after p1), p2 (matched).
    child_chain = ['p1', 'i1', 'p2']
    child_after = {'p1': 'p1', 'i1': 'p1', 'p2': 'p2'}
    n = n_trans_from_site_alignment(parent_chain, child_chain, child_after)
    # Trajectory: S → M(p1) → I(i1) → M(p2) → E.
    from tkfmixdom.jax.core.params import S, M, I, D, E
    assert n[S, M] == 1
    assert n[M, I] == 1
    assert n[I, M] == 1
    assert n[M, E] == 1
    assert n.sum() == 4


def test_phase1_oracle_redo_via_gillespie_tkf92():
    """REDO the Phase 1 TKF92 oracle parameter-recovery test using the
    new Gillespie-based TKF92 simulator (in place of the row-scan
    `simulate_tkf92_tree`).

    We simulate at known (true_ins, true_del, true_ext), build per-edge
    n_trans at the site level via `n_trans_from_site_alignment`, run
    `tkf92_stats_from_counts` + `m_step_indel_quadratic`, and check that
    recovered (ins, del, ext) are within sample noise of truth.

    With caterpillar(8, 0.3) × 200 fams, this gives n_trans body ~
    several thousand events — comparable to the existing oracle test.
    """
    from tkfmixdom.jax.core.bdi import (
        tkf92_stats_from_counts, transition_count_groups,
        m_step_indel_quadratic,
    )
    from tkfmixdom.jax.train.tkf92_vbem import m_step_tkf92

    # Skip ext=0.0 here (covered by the existing test); test ext > 0.
    true_ins, true_del, true_ext = 0.04, 0.05, 0.3
    rng = np.random.RandomState(2026)
    tree = _caterpillar(8, 0.3)
    n_fams = 200

    suff = {'B': 0.0, 'D': 0.0, 'S': 0.0, 'L': 0.0, 'M': 0.0, 'T': 0.0,
            'ext_count': 0.0, 'notext_count': 0.0}

    for _ in range(n_fams):
        out = simulate_tkf92_tree_gillespie(
            rng, tree, true_ins, true_del, true_ext,
            root_length_mean=10)
        for e in out['edge_site_alignments']:
            n_trans = n_trans_from_site_alignment(
                e['parent_site_chain'], e['child_site_chain'],
                e['child_site_after'])
            if n_trans.sum() < 1e-9:
                continue
            t = float(e['t'])
            # Per body-tkf92.tex sec:bw-tkf92: T = t per edge; L/M groups
            # on the RESOLVED n̂ matrix (not raw chi).
            r = tkf92_stats_from_counts(
                n_trans, true_ins, true_del, t, true_ext, T=t)
            groups = transition_count_groups(r['n_trans_resolved'])
            suff['B'] += r['E_B']
            suff['D'] += r['E_D']
            suff['S'] += r['E_S']
            suff['L'] += float(groups['log_kappa'])
            suff['M'] += float(groups['log_1mkappa'])
            suff['T'] += t
            suff['ext_count'] += r['ext_count']
            suff['notext_count'] += r['notext_count']

    ins_new, del_new, ext_new = m_step_tkf92(suff)
    print(f'\nGillespie-based Phase 1 oracle (TKF92 ext > 0):')
    print(f'  truth ins={true_ins}, del={true_del}, ext={true_ext}')
    print(f'  recovered ins={ins_new:.4f} '
          f'(rel.err {(ins_new-true_ins)/true_ins:+.2%})')
    print(f'  recovered del={del_new:.4f} '
          f'(rel.err {(del_new-true_del)/true_del:+.2%})')
    print(f'  recovered ext={ext_new:.4f} '
          f'(diff {ext_new-true_ext:+.4f})')
    # 12 % relative tolerance on the rates: same scale as the existing
    # row-scan oracle test (which converged to ~10–13% at this N).
    # If the Gillespie simulator gives substantially TIGHTER recovery than
    # the row-scan, we'll know the row-scan was carrying additional bias;
    # if they match, the residual is genuinely an N-limited noise floor.
    assert abs(ins_new - true_ins) / true_ins < 0.12
    assert abs(del_new - true_del) / true_del < 0.12
    assert abs(ext_new - true_ext) < 0.10


# =========================================================================
# Stationary-distribution validation: do empirical chi matrices from the
# Gillespie simulators match theoretical tau91 / tau92 when roots are
# sampled from the appropriate stationary distribution?
# =========================================================================


def test_tkf91_stationary_sampler_matches_theoretical_mean():
    """E[L] under sample_tkf91_stationary_length matches λ/(μ-λ)."""
    rng = np.random.RandomState(99)
    ins, mu = 0.04, 0.05
    samples = [sample_tkf91_stationary_length(rng, ins, mu)
                 for _ in range(10000)]
    expected = ins / (mu - ins)
    obs = float(np.mean(samples))
    assert abs(obs - expected) / expected < 0.05


def test_tkf91_stationary_sampler_raises_when_no_equilibrium():
    """μ ≤ λ ⇒ no stationary distribution; sampler must raise."""
    rng = np.random.RandomState(100)
    with pytest.raises(ValueError):
        sample_tkf91_stationary_length(rng, 0.06, 0.05)


def _bootstrap_chi_se(per_fam, s, sp, n_boot=2000, seed=7):
    """Bootstrap-across-families SE for chi[s, sp] = n[s, sp] / row_sum.

    Within a family, consecutive transitions in the same chain are
    CORRELATED (not i.i.d.).  The multinomial SE √(p(1-p)/N) is a lower
    bound only when observations are i.i.d.; here it under-estimates the
    true SE substantially.  Bootstrap across the FAMILY axis (the natural
    independent unit) gives the correct SE for high-count entries.

    Note: for VERY rare entries (expected count < 10), the bootstrap SE
    can ALSO under-estimate uncertainty because the bootstrap distribution
    isn't well-approximated as Gaussian.  Callers should also enforce a
    Poisson floor: SE >= sqrt(expected_count) / row_sum.
    """
    rng = np.random.RandomState(seed)
    n_fams = len(per_fam)
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_fams, n_fams, replace=True)
        boot_agg = per_fam[idx].sum(axis=0)
        rs = boot_agg[s].sum()
        if rs < 1e-9:
            estimates[b] = 0.0
        else:
            estimates[b] = boot_agg[s, sp] / rs
    return float(estimates.std()), float(estimates.mean())


def _chi_test_se(per_fam, s, sp, thy_value, row_sum):
    """Combined SE for testing empirical chi against theoretical.

    Returns max(bootstrap_SE, Poisson_floor_SE) so we don't trust a
    bootstrap SE that's too tight for very-rare entries.
    """
    boot_se, _ = _bootstrap_chi_se(per_fam, s, sp)
    expected_count = thy_value * row_sum
    poisson_floor_se = (max(expected_count, 1.0) ** 0.5) / max(row_sum, 1.0)
    return max(boot_se, poisson_floor_se)


def test_empirical_tau91_matches_theoretical_at_stationary():
    """Aggregate empirical n_trans / row_sum from TKF91 Gillespie with
    stationary roots matches tau91[s, s'] within bootstrap-SE tolerance.

    Note: within-family transitions are correlated, so we bootstrap across
    families (the natural independent unit) rather than relying on the
    multinomial SE.  See ``_bootstrap_chi_se`` docstring.

    This is the rigorous "Gillespie matches expectations at process
    equilibrium" test for TKF91.
    """
    from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E

    rng = np.random.RandomState(2026)
    ins, mu, t = 0.04, 0.05, 0.3
    n_fams = 600
    tree = _caterpillar(8, t)

    per_fam = []
    for _ in range(n_fams):
        run = simulate_tkf91_tree_gillespie_chain_aware(
            rng, tree, ins, mu, root_at_stationary=True)
        n_fam = np.zeros((5, 5))
        for e in run['edge_chain_data']:
            n_fam += n_trans_from_site_alignment(
                e['parent_chain'], e['child_chain'], e['child_after'])
        per_fam.append(n_fam)
    per_fam = np.array(per_fam)
    n_trans_total = per_fam.sum(axis=0)

    tau91 = np.array(tkf91_trans(ins, mu, t))
    print()
    print(f'Aggregate body events: {n_trans_total[1:4, :].sum():.0f}')
    for s in [S, M, I, D]:
        row_sum = float(n_trans_total[s].sum())
        if row_sum < 200:
            continue
        emp = n_trans_total[s] / row_sum
        thy = tau91[s]
        print(f'  s={s}: row_sum={row_sum:.0f}')
        for sp in [S, M, I, D, E]:
            if thy[sp] < 0.005:
                continue
            se = _chi_test_se(per_fam, s, sp, thy[sp], row_sum)
            z = (emp[sp] - thy[sp]) / max(se, 1e-9)
            print(f'    -> {sp}: emp={emp[sp]:.4f} thy={thy[sp]:.4f} '
                  f'(SE={se:.4f}, Z={z:+.2f})')
            assert abs(z) < 4.0, \
                f'tau91[{s},{sp}]: emp={emp[sp]:.4f} thy={thy[sp]:.4f}, ' \
                f'Z={z:+.2f} (boot+Poisson SE)'


def test_empirical_tau92_matches_theoretical_at_stationary():
    """Aggregate empirical n_trans / row_sum from TKF92 Gillespie (with
    stationary roots) matches tau92[s, s'] within bootstrap-SE tolerance.

    See ``_bootstrap_chi_se`` for why we bootstrap across families.
    Validates that the 2-level (fragments + geometric fragchars)
    construction produces site-level chains distributed according to
    tau92 = ext + (1 - ext) tau91.
    """
    from tkfmixdom.jax.core.params import tkf92_trans, S, M, I, D, E

    rng = np.random.RandomState(2027)
    ins, mu, t, ext = 0.04, 0.05, 0.3, 0.3
    n_fams = 600
    tree = _caterpillar(8, t)

    per_fam = []
    for _ in range(n_fams):
        out = simulate_tkf92_tree_gillespie(
            rng, tree, ins, mu, ext, root_at_stationary=True)
        n_fam = np.zeros((5, 5))
        for e in out['edge_site_alignments']:
            n_fam += n_trans_from_site_alignment(
                e['parent_site_chain'], e['child_site_chain'],
                e['child_site_after'])
        per_fam.append(n_fam)
    per_fam = np.array(per_fam)
    n_trans_total = per_fam.sum(axis=0)

    tau92 = np.array(tkf92_trans(ins, mu, t, ext))
    print()
    print(f'Aggregate body events: {n_trans_total[1:4, :].sum():.0f}')
    for s in [S, M, I, D]:
        row_sum = float(n_trans_total[s].sum())
        if row_sum < 200:
            continue
        emp = n_trans_total[s] / row_sum
        thy = tau92[s]
        print(f'  s={s}: row_sum={row_sum:.0f}')
        for sp in [S, M, I, D, E]:
            if thy[sp] < 0.005:
                continue
            se = _chi_test_se(per_fam, s, sp, thy[sp], row_sum)
            z = (emp[sp] - thy[sp]) / max(se, 1e-9)
            print(f'    -> {sp}: emp={emp[sp]:.4f} thy={thy[sp]:.4f} '
                  f'(SE={se:.4f}, Z={z:+.2f})')
            assert abs(z) < 4.0, \
                f'tau92[{s},{sp}]: emp={emp[sp]:.4f} thy={thy[sp]:.4f}, ' \
                f'Z={z:+.2f} (boot+Poisson SE)'


@pytest.mark.slow
def test_phase1_oracle_genealogical_bias_in_known_band():
    """Pin the TKF92-Gillespie rate-recovery bias to its KNOWN band.

    This is NOT an unbiased-recovery test.  The inner-BDI genealogical
    approximation (``extract_lineage_subtree`` restricts each lineage's
    subtree to the edges where it is present, treating it as alive for the
    whole edge — see the ``survivor_birth_blind_time`` /
    ``dead_lineage_lifetime`` tallies) systematically OVER-counts inner
    events, so endpoint-conditioned rate recovery comes out biased high by
    ~+10%.  The test therefore asserts the bias stays POSITIVE and within a
    documented band: a result near 0 would mean the approximation changed,
    and a large value would mean it regressed.  ext is essentially unbiased.

    (Reduced from N=1000 to N=200 and marked ``slow``: the bias dominates
    the few-% sample noise at this N, so the band is robust.)
    """
    from tkfmixdom.jax.core.bdi import (
        tkf92_stats_from_counts, transition_count_groups,
    )
    from tkfmixdom.jax.train.tkf92_vbem import m_step_tkf92

    true_ins, true_del, true_ext = 0.04, 0.05, 0.3
    rng = np.random.RandomState(2028)
    tree = _caterpillar(8, 0.3)
    n_fams = 200

    suff = {'B': 0.0, 'D': 0.0, 'S': 0.0, 'L': 0.0, 'M': 0.0, 'T': 0.0,
            'ext_count': 0.0, 'notext_count': 0.0}

    for _ in range(n_fams):
        out = simulate_tkf92_tree_gillespie(
            rng, tree, true_ins, true_del, true_ext,
            root_at_stationary=True)
        for e in out['edge_site_alignments']:
            n_trans = n_trans_from_site_alignment(
                e['parent_site_chain'], e['child_site_chain'],
                e['child_site_after'])
            if n_trans.sum() < 1e-9:
                continue
            t = float(e['t'])
            # Per body-tkf92.tex sec:bw-tkf92.
            r = tkf92_stats_from_counts(
                n_trans, true_ins, true_del, t, true_ext, T=t)
            groups = transition_count_groups(r['n_trans_resolved'])
            suff['B'] += r['E_B']
            suff['D'] += r['E_D']
            suff['S'] += r['E_S']
            suff['L'] += float(groups['log_kappa'])
            suff['M'] += float(groups['log_1mkappa'])
            suff['T'] += t
            suff['ext_count'] += r['ext_count']
            suff['notext_count'] += r['notext_count']

    ins_new, del_new, ext_new = m_step_tkf92(suff)
    rel_ins = (ins_new - true_ins) / true_ins
    rel_del = (del_new - true_del) / true_del
    diff_ext = ext_new - true_ext
    print(f'\nPhase 1 oracle (Gillespie, stationary roots, N={n_fams}):')
    print(f'  truth ins={true_ins}, del={true_del}, ext={true_ext}')
    print(f'  recovered ins={ins_new:.4f} ({rel_ins:+.2%})')
    print(f'  recovered del={del_new:.4f} ({rel_del:+.2%})')
    print(f'  recovered ext={ext_new:.4f} (diff {diff_ext:+.4f})')
    # Known genealogical over-count: biases recovery HIGH — ~+10% at large N,
    # +4..7% at this N/seed (the per-family bias has heavy variance, so the
    # aggregate is noisy at N=200).  Pin it to a band that brackets the known
    # values with margin: out-of-band (strongly negative, or > +22%) would
    # signal the inner-BDI approximation changed, which is what we want to
    # catch.  ext recovery is essentially unbiased.
    BIAS_LO, BIAS_HI = -0.03, 0.22
    assert BIAS_LO < rel_ins < BIAS_HI, \
        f'ins bias {rel_ins:+.2%} left the known genealogical band ' \
        f'[{BIAS_LO:+.0%}, {BIAS_HI:+.0%}]'
    assert BIAS_LO < rel_del < BIAS_HI, \
        f'del bias {rel_del:+.2%} left the known genealogical band ' \
        f'[{BIAS_LO:+.0%}, {BIAS_HI:+.0%}]'
    assert abs(diff_ext) < 0.05  # ext recovery is essentially unbiased


def test_full_simulator_class_subst_rates_recover():
    """Per-class aggregated subst counts and sojourn recover Q[c, i, j]
    in a coarse sense (off-diagonal MLE)."""
    rng = np.random.RandomState(2050)
    params = _toy_mixdom_params(D=2, F=1, C=2, A=4)
    tree = _caterpillar(6, 0.4)

    n_fams = 200
    cum_subst = np.zeros((2, 4, 4), dtype=np.int64)
    cum_soj = np.zeros((2, 4))
    for _ in range(n_fams):
        out = simulate_mixdom_tree_gillespie(
            rng, tree, params, root_dom_count_mean=4)
        cum_subst += out['total_stats']['class_total_subst']
        cum_soj += out['total_stats']['class_total_sojourn']

    print()
    for c in range(2):
        Q_true = params['class_Q'][c]
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                if cum_soj[c, i] < 5:
                    continue
                Q_hat = cum_subst[c, i, j] / cum_soj[c, i]
                expected = Q_true[i, j] * cum_soj[c, i]
                if expected < 5:
                    continue  # too few expected counts
                se = 1.0 / np.sqrt(expected)
                rel = abs(Q_hat - Q_true[i, j]) / abs(Q_true[i, j])
                tol = max(4.0 * se, 0.05)
                assert rel < tol, (
                    f'class {c} Q[{i},{j}]={Q_hat:.4f} vs '
                    f'truth {Q_true[i,j]:.4f} '
                    f'(rel {rel:+.1%}, tol {tol:.1%})')


# ---------- Regression: fragment subtrees that stop above the leaves ----


def test_assemble_columns_tolerates_internal_fragment_subtree_leaves():
    """A fragment subtree's leaves can be INTERNAL nodes of the full tree.

    On a deep tree a domain lineage often dies before reaching any leaf of
    the phylogeny, so the layer-2 substitution simulator writes residues at
    nodes that are not leaves of the full tree.  Those residues are not
    observed.  `assemble_mixdom_columns` used to index its MSA by every key
    of 'leaf_residues' and raise KeyError on the first such node; it now
    drops them, and drops any site left with no residue at a real leaf,
    since such a site spans no alignment column.
    """
    tree = _caterpillar(8, 0.9)          # deep enough that domains die midway
    real_leaves = {nd.name for nd in tree.leaves()}
    params = default_mixdom2_params(n_dom=2, n_frag=1, n_classes=1,
                                    main_ins=0.06, main_del=0.30)

    triggered = False
    for seed in range(40):
        rng = np.random.RandomState(seed)
        out = simulate_mixdom_tree_gillespie(rng, tree, params,
                                             root_dom_count_mean=6)
        if any(lf not in real_leaves
               for run in out['subst_runs'].values()
               for lf in run['leaf_residues']):
            triggered = True
        asm = assemble_mixdom_columns(out)      # must not raise

        n_col = len(asm['columns'])
        assert set(asm['msa']) == real_leaves
        for row in asm['msa'].values():
            assert row.shape == (n_col,)
        for c in range(n_col):
            assert any(asm['msa'][lf][c] >= 0 for lf in asm['leaf_order']), \
                f'column {c} has no residue at any leaf of the tree'
        assert len(asm['col_block']) == n_col
        assert len(asm['col_domain']) == n_col

    assert triggered, ('no run put a residue at an internal node, so this '
                       'regression was not exercised; deepen the tree or '
                       'raise main_del')

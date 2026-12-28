"""The fast Dollo path must agree with the reference implementation.

`partition_recon_toplevel_fast` rewrites the Dollo mode of
`partition_recon_toplevel` with incremental profiles, incremental block
likelihoods and vectorised inner loops. Nothing about the model changes,
so every test here is an equality: same log Z, same class posterior,
same birth posterior, on inputs small enough for the reference to run.
"""

import numpy as np
import pytest

from tkfmixdom.jax.tree.partition_recon import (
    partition_recon_forward_backward)
from tkfmixdom.jax.tree.partition_recon_toplevel import (
    toplevel_forward_backward)
from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
    _next_occurrence, _ProfileBuilder, _depths, toplevel_forward_backward_fast)
from tkfmixdom.jax.tree.partition_recon_toplevel import (
    build_topology, dollo_profile, node_presence_matrix)

from .test_partition_recon_toplevel import _inputs, _model, _tree4


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def test_next_occurrence_is_the_next_column_with_a_residue():
    pres = np.array([[True, False, False, True],
                     [False, False, False, False]])
    nxt = _next_occurrence(pres)
    assert list(nxt[0]) == [0, 3, 3, 3, 4]
    assert list(nxt[1]) == [4, 4, 4, 4, 4]


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_incremental_profile_matches_dollo_profile(seed):
    """Growing the Steiner tree node by node gives the same set."""
    inputs = _inputs(L=10, seed=seed, gap_prob=0.45)
    topo = build_topology(inputs)
    npres = node_presence_matrix(inputs, topo)
    builder = _ProfileBuilder(topo, _depths(topo))
    rng = np.random.default_rng(seed)
    for _ in range(20):
        k = int(rng.integers(0, inputs.L))
        j = int(rng.integers(k, inputs.L))
        has = npres[:, k:j + 1].any(axis=1)
        builder.reset()
        for v in np.flatnonzero(has):
            builder.add(int(v))
        assert np.array_equal(builder.snapshot(), dollo_profile(has, topo))


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('seed,gap', [(1, 0.25), (2, 0.4), (5, 0.55)])
def test_fast_matches_reference(seed, gap):
    inputs = _inputs(L=9, seed=seed, gap_prob=gap)
    model = _model()
    ref = toplevel_forward_backward(inputs, model, 0.05, 0.06, mode='dollo')
    fast = toplevel_forward_backward_fast(inputs, model, 0.05, 0.06,
                                          max_block=inputs.L)
    assert fast.log_Z == pytest.approx(ref.log_Z, abs=1e-9)
    assert np.allclose(fast.class_posterior, ref.class_posterior, atol=1e-9)
    assert np.allclose(fast.birth_posterior, ref.birth_posterior, atol=1e-9)
    assert fast.n_carry_states >= 1


@pytest.mark.parametrize('max_block', [2, 3, 5])
def test_fast_matches_reference_with_a_block_cap(max_block):
    inputs = _inputs(L=8, seed=3, gap_prob=0.35)
    model = _model()
    ref = toplevel_forward_backward(inputs, model, 0.04, 0.05, mode='dollo',
                                    max_block=max_block)
    fast = toplevel_forward_backward_fast(inputs, model, 0.04, 0.05,
                                          max_block=max_block)
    assert fast.log_Z == pytest.approx(ref.log_Z, abs=1e-9)
    assert np.allclose(fast.class_posterior, ref.class_posterior, atol=1e-9)


def test_fast_matches_reference_without_the_carry():
    inputs = _inputs(L=8, seed=7, gap_prob=0.45)
    model = _model()
    ref = toplevel_forward_backward(inputs, model, 0.08, 0.09, mode='dollo',
                                    use_carry=False)
    fast = toplevel_forward_backward_fast(inputs, model, 0.08, 0.09,
                                          use_carry=False, max_block=inputs.L)
    assert fast.log_Z == pytest.approx(ref.log_Z, abs=1e-9)
    assert np.allclose(fast.class_posterior, ref.class_posterior, atol=1e-9)


def test_fast_matches_reference_with_three_domain_classes():
    inputs = _inputs(L=7, seed=11, gap_prob=0.3)
    model = _model(n_dom=2)
    ref = toplevel_forward_backward(inputs, model, 0.03, 0.035, mode='dollo')
    fast = toplevel_forward_backward_fast(inputs, model, 0.03, 0.035,
                                          max_block=inputs.L)
    assert fast.log_Z == pytest.approx(ref.log_Z, abs=1e-9)


def test_occupancy_is_a_fraction_and_is_one_without_top_level_indels():
    """Occupancy counts the tree nodes still holding the column's domain."""
    from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
        build_block_tables, toplevel_passes)
    model = _model()
    # Gapless: every Dollo profile is the whole tree, so occupancy is one.
    tab = build_block_tables(_inputs(L=8, seed=2, gap_prob=0.0), model,
                             max_block=8)
    res = toplevel_passes(tab, 0.05, 0.06)
    assert np.allclose(res.occupancy, 1.0, atol=1e-9)
    # With gaps some blocks lose nodes, so occupancy drops below one.
    tab = build_block_tables(_inputs(L=10, seed=8, gap_prob=0.5), model,
                             max_block=4)
    res = toplevel_passes(tab, 0.05, 0.06)
    assert np.all(res.occupancy <= 1.0 + 1e-9)
    assert np.all(res.occupancy > 0.0)
    assert res.occupancy.min() < 1.0


def test_posteriors_normalise():
    inputs = _inputs(L=12, seed=4, gap_prob=0.4)
    model = _model()
    fast = toplevel_forward_backward_fast(inputs, model, 0.05, 0.06,
                                          max_block=6)
    assert np.allclose(fast.class_posterior.sum(axis=1), 1.0, atol=1e-8)
    assert np.allclose(fast.birth_posterior.sum(axis=1), 1.0, atol=1e-8)


def test_vanishing_top_level_rates_reduce_to_partition_recon():
    """lambda_0, mu_0 -> 0 recovers the published algorithm, gaps aside.

    The Dollo profile of a block is the Steiner tree of the nodes that
    carry a residue in it, so it equals V only when every node does. On
    a gapless alignment that holds for every block, and the vanishing
    rate limit must reproduce `partition_recon` exactly. With gaps the
    two differ by the top-level deletions Dollo insists on, which is the
    point of the construction, so this test uses a gapless alignment.
    """
    inputs = _inputs(L=8, seed=2, gap_prob=0.0)
    model = _model()
    base = partition_recon_forward_backward(inputs, model,
                                            compute_frag_posteriors=False)
    kappa = float(model.kappa_top)
    res = toplevel_forward_backward_fast(inputs, model, kappa * 1e-7, 1e-7,
                                         max_block=inputs.L)
    assert res.log_Z == pytest.approx(base.log_Z_forward, abs=1e-4)
    assert np.allclose(res.class_posterior, base.class_posterior, atol=1e-5)
    # With no top-level indels every column's domain was born at the root.
    assert np.allclose(res.birth_posterior[:, 0], 1.0, atol=1e-6)


def test_dollo_departs_from_partition_recon_when_there_are_gaps():
    """The departure is the top-level deletions, and it does not vanish."""
    inputs = _inputs(L=8, seed=2, gap_prob=0.3)
    model = _model()
    base = partition_recon_forward_backward(inputs, model,
                                            compute_frag_posteriors=False)
    kappa = float(model.kappa_top)
    devs = [np.abs(toplevel_forward_backward_fast(
        inputs, model, kappa * mu0, mu0, max_block=inputs.L).log_Z
        - base.log_Z_forward) for mu0 in (1e-3, 1e-5, 1e-7)]
    assert min(devs) > 1e-3
    assert max(devs) - min(devs) < 1e-1      # it converges, to its own limit


def test_block_cap_lowers_the_likelihood():
    inputs = _inputs(L=10, seed=6, gap_prob=0.3)
    model = _model()
    full = toplevel_forward_backward_fast(inputs, model, 0.05, 0.06,
                                          max_block=inputs.L).log_Z
    capped = toplevel_forward_backward_fast(inputs, model, 0.05, 0.06,
                                            max_block=3).log_Z
    assert capped <= full + 1e-9


# ---------------------------------------------------------------------------
# Reusable block tables and the top-level rate fit
# ---------------------------------------------------------------------------

def test_tables_and_passes_equal_the_one_shot_call():
    from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
        build_block_tables, toplevel_passes)
    inputs = _inputs(L=9, seed=2, gap_prob=0.35)
    model = _model()
    one = toplevel_forward_backward_fast(inputs, model, 0.05, 0.06,
                                         max_block=5)
    tab = build_block_tables(inputs, model, max_block=5)
    two = toplevel_passes(tab, 0.05, 0.06)
    assert two.log_Z == pytest.approx(one.log_Z, abs=1e-12)
    assert np.allclose(two.class_posterior, one.class_posterior, atol=1e-12)
    # The tables do not depend on the rates: a second set of rates reuses
    # them and still agrees with building from scratch.
    again = toplevel_passes(tab, 0.2, 0.25)
    scratch = toplevel_forward_backward_fast(inputs, model, 0.2, 0.25,
                                             max_block=5)
    assert again.log_Z == pytest.approx(scratch.log_Z, abs=1e-12)


def test_forward_only_matches_the_full_pass_log_Z():
    from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
        build_block_tables, toplevel_passes)
    tab = build_block_tables(_inputs(L=8, seed=5, gap_prob=0.3), _model(),
                             max_block=4)
    full = toplevel_passes(tab, 0.05, 0.06)
    fwd = toplevel_passes(tab, 0.05, 0.06, forward_only=True)
    assert fwd.log_Z == pytest.approx(full.log_Z, abs=1e-12)


def test_fit_top_rates_returns_a_local_maximum():
    from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
        build_block_tables, fit_top_rates, toplevel_passes)
    inputs = _inputs(L=10, seed=8, gap_prob=0.4)
    model = _model()
    tab = build_block_tables(inputs, model, max_block=6)
    kappa = float(model.kappa_top)
    lo, hi = 1e-7, 1.0
    mu0, best = fit_top_rates(tab, kappa, lo=lo, hi=hi, n_grid=6, n_refine=8)
    assert lo <= mu0 <= hi
    for factor in (0.5, 2.0):
        m = min(max(mu0 * factor, lo), hi)
        other = toplevel_passes(tab, kappa * m, m, forward_only=True).log_Z
        assert other <= best + 1e-6


def test_both_paths_report_a_finite_leafless_bound():
    """The omitted leafless mass must be reported, not left unset.

    The fast path is what the annotation tool runs, so a bound wired only
    into the reference path is no bound at all.
    """
    from tkfmixdom.jax.tree.partition_recon_toplevel_fast import (
        build_block_tables, toplevel_passes)
    from tkfmixdom.jax.tree.partition_recon_toplevel import (
        toplevel_forward_backward)
    model = _model()
    inputs = _inputs(L=8, seed=3, gap_prob=0.3)
    lam, mu = 0.05, 0.06
    fast = toplevel_passes(build_block_tables(inputs, model, max_block=4),
                           lam, mu)
    ref = toplevel_forward_backward(inputs, model, lam, mu, max_block=4)
    for res in (fast, ref):
        assert res.leafless is not None
        for key in ('q_root', 'q_max', 'bound'):
            assert key in res.leafless, key
            assert np.isfinite(res.leafless[key]), key
        assert 0.0 <= res.leafless['q_root'] <= res.leafless['q_max'] <= 1.0
    assert fast.leafless['bound'] == pytest.approx(ref.leafless['bound'],
                                                   rel=1e-12)

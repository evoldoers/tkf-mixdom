"""Tests for the alignment-conditioned indel-history sampler (Algorithm 1 of
the MBE paper), tkfmixdom/util/history_traceback.py.

Three independent checks:
1. The closed-form coefficients a_m, d_n match numerical coefficient
   extraction from the generating functions, reproduce TKF91's
   (1-beta) beta^n, and satisfy the Inside recursion (which is what makes
   each traceback step correctly normalized).
2. For single alignment blocks, sampled histories match forward simulation
   of the TKF91 branching process conditioned by rejection.
3. For whole alignments, the sampler's mean births, deaths and exposure
   match the closed-form E-step (score-function identity on the path
   likelihood plus the conservation law).
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2_contingency, ks_2samp

from tkfmixdom.util.history_traceback import (
    HistorySampler, Link, blocks_from_path, expected_stats_from_path,
    link_coeffs, summarize, tkf91_beta, window_coeffs,
)

RATES = [(0.7, 1.1), (1.3, 0.6), (0.9, 0.9)]   # lam < mu, lam > mu, equal


# ---------------------------------------------------------------- helpers

def _pgf(s, z, lam, mu):
    """f_s(z, w=1): linear birth-death PGF from one individual."""
    if abs(lam - mu) < 1e-12:
        return (lam * s * (1 - z) + z) / (lam * s * (1 - z) + 1)
    zp, zm = max(1.0, mu / lam), min(1.0, mu / lam)
    r = (z - zp) / (z - zm) * np.exp(abs(lam - mu) * s)
    return (zp - r * zm) / (1 - r)


def _coef(F, n, radius=0.5, K=128):
    """[z^n] F(z) by the trapezoid rule on a circle (Cauchy integral)."""
    th = 2 * np.pi * np.arange(K) / K
    v = np.array([F(z) for z in radius * np.exp(1j * th)])
    return (np.mean(v * np.exp(-1j * n * th)) / radius ** n).real


def _sim_link(lam, mu, s, tau, rng, immortal=False, force=None):
    """Forward-simulate one link (born at tau, s time units remaining) and
    its descendants. force='A'/'D' rejects unless the link survives/dies."""
    ell = np.inf if immortal else rng.exponential(1 / mu)
    if force == 'A' and ell < s:
        return None
    if force == 'D' and ell >= s:
        return None
    life = min(ell, s)
    us = np.sort(rng.uniform(0, life, rng.poisson(lam * life)))[::-1]
    node = Link(birth=tau, death=(tau + ell if ell < s else None),
                ancestral=(force is not None or immortal), immortal=immortal)
    node.children = [_sim_link(lam, mu, s - u, tau + u, rng) for u in us]
    return node


def _n_alive_desc(node):
    return sum(x.alive for x in node.descendants_in_order()) - int(node.alive)


def _features(node, t):
    s = summarize([node], t)

    def leftmost_alive_depth(n, d):
        for c in n.children:
            if c.alive:
                return d + 1
            r = leftmost_alive_depth(c, d + 1)
            if r:
                return r
        return 0

    return dict(
        births=s.births, root_children=len(node.children),
        depth=leftmost_alive_depth(node, 0), exposure=s.exposure,
        root_death=(node.death if node.death is not None else -1.0),
        first_birth=(node.children[-1].birth if node.children else -1.0),
    )


# ------------------------------------------------- 1. closed-form coefficients

@pytest.mark.parametrize("lam,mu", RATES)
def test_coefficients_match_generating_functions(lam, mu):
    t, T = 1.2, 0.7

    def I_D(z):
        re = quad(lambda s: (_pgf(s, z, lam, mu) - 1).real, t - T, t)[0]
        im = quad(lambda s: (_pgf(s, z, lam, mu) - 1).imag, t - T, t)[0]
        return np.exp(lam * (re + 1j * im))

    d = window_coeffs(lam, mu, t, T, 4)
    a = link_coeffs(lam, mu, t, 4)
    np.testing.assert_allclose(d, [_coef(I_D, n) for n in range(5)], atol=1e-10)
    np.testing.assert_allclose(
        a, [_coef(lambda z: _pgf(t, z, lam, mu), n) for n in range(5)], atol=1e-10)


@pytest.mark.parametrize("lam,mu", RATES)
def test_full_window_is_tkf91_geometric(lam, mu):
    t = 1.3
    b = float(tkf91_beta(lam, mu, t))
    np.testing.assert_allclose(window_coeffs(lam, mu, t, t, 6),
                               (1 - b) * b ** np.arange(7), atol=1e-14)


@pytest.mark.parametrize("lam,mu", RATES)
def test_inside_recursion(lam, mu):
    t, T = 1.2, 0.7
    for m in range(4):
        rhs = quad(lambda l: mu * np.exp(-mu * l)
                   * window_coeffs(lam, mu, t, l, m)[m], 0, t)[0]
        if m >= 1:
            rhs += np.exp(-mu * t) * window_coeffs(lam, mu, t, t, m - 1)[m - 1]
        assert link_coeffs(lam, mu, t, m)[m] == pytest.approx(rhs, abs=1e-10)
    for n in range(4):
        rhs = np.exp(-lam * T) * (n == 0) + sum(
            quad(lambda u: lam * np.exp(-lam * (T - u))
                 * link_coeffs(lam, mu, t - u, n)[m]
                 * window_coeffs(lam, mu, t, u, n)[n - m], 0, T)[0]
            for m in range(n + 1))
        assert window_coeffs(lam, mu, t, T, n)[n] == pytest.approx(rhs, abs=1e-10)


def test_blocks_from_path():
    assert blocks_from_path("IMMIIDI") == [('I', 1), ('M', 0), ('M', 2), ('D', 1)]
    assert blocks_from_path("MD") == [('I', 0), ('M', 0), ('D', 0)]


def test_sampled_history_respects_alignment():
    hs = HistorySampler(0.9, 1.2, np.random.default_rng(0))
    path = "IMMIIDIMD"
    blocks = blocks_from_path(path)
    for _ in range(50):
        h = hs.sample_branch(blocks, 1.0)
        assert len(h) == len(blocks)
        for root, (kind, n) in zip(h, blocks):
            assert _n_alive_desc(root) == n
            assert root.alive == (kind in 'IM')
            for x in root.descendants_in_order():
                assert 0.0 <= x.birth <= 1.0
                if x.death is not None:
                    assert x.birth < x.death < 1.0
                for c in x.children:
                    assert c.birth > x.birth
                    if x.death is not None:
                        assert c.birth < x.death
                # children are listed latest-born first
                births = [c.birth for c in x.children]
                assert births == sorted(births, reverse=True)


# ----------------------------------------- 2. single blocks vs forward simulation

@pytest.mark.parametrize("kind,n", [('I', 2), ('M', 1), ('D', 2), ('D', 0)])
def test_block_matches_rejection_sampling(kind, n):
    lam, mu, t, N = 1.5, 2.0, 1.0, 3000
    rng = np.random.default_rng(11)
    force = None if kind == 'I' else ('A' if kind == 'M' else 'D')
    ref = []
    while len(ref) < N:
        node = _sim_link(lam, mu, t, 0.0, rng, immortal=(kind == 'I'), force=force)
        if node is not None and _n_alive_desc(node) == n:
            ref.append(_features(node, t))
    hs = HistorySampler(lam, mu, np.random.default_rng(12), grid=1025)
    blocks = [('I', n)] if kind == 'I' else [('I', 0), (kind, n)]
    alg = [_features(hs.sample_branch(blocks, t)[0 if kind == 'I' else 1], t)
           for _ in range(N)]

    for key in ('births', 'root_children', 'depth'):
        a = np.array([r[key] for r in ref])
        b = np.array([r[key] for r in alg])
        vals = sorted(set(a) | set(b))
        tab = np.array([[np.sum(a == v) for v in vals], [np.sum(b == v) for v in vals]])
        tab = tab[:, tab.sum(0) >= 5]
        if tab.shape[1] > 1:
            assert chi2_contingency(tab)[1] > 1e-3, key
    for key in ('exposure', 'root_death', 'first_birth'):
        a = np.array([r[key] for r in ref])
        b = np.array([r[key] for r in alg])
        assert ks_2samp(a, b).pvalue > 1e-3, key


# ------------------------------- 3. whole branch vs closed-form E-step

@pytest.mark.parametrize("lam,mu,t,path", [
    (0.7, 1.1, 1.0, "IMMIDDMIIMDM"),
    (1.2, 0.6, 1.5, "IIMDMIMIIDM"),
])
def test_branch_means_match_closed_form_estep(lam, mu, t, path):
    EB, ED, ES = expected_stats_from_path(path, lam, mu, t)
    hs = HistorySampler(lam, mu, np.random.default_rng(5), grid=1025)
    K = 1500
    xs = np.array([[s.births, s.deaths, s.exposure] for s in
                   (summarize(hs.sample_branch(blocks_from_path(path), t), t)
                    for _ in range(K))])
    mean, se = xs.mean(0), xs.std(0) / np.sqrt(K)
    z = (mean - np.array([EB, ED, ES])) / se
    assert np.all(np.abs(z) < 4), z

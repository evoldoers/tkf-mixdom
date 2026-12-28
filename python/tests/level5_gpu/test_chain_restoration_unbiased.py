"""Unbiasedness test for the MixDom chain restoration.

Sample N trajectories by walking the fully-exploded MixDom2 transition
matrix T (top-level TKF91 over domains -> per-domain TKF92 over fragments
-> per-fragment fragchar Markov), accumulating both the full-exploded
transition count tensor `n_full_direct` AND the collapsed visible-state
transition count `n_chi` (skipping nulls).

Apply the chain restoration (`exact_suffstats`'s 6-step null-elimination
inverse) to the summed `n_chi`. The resulting `n_full_restored` should
match the directly-counted `n_full_direct` IN EXPECTATION (sample
noise ~ sqrt(N) per entry).

If they don't match for some (u, v) entry beyond sample noise, the
chain restoration is biased on that transition class.

Test runs at N=20000 trajectories with default test parameters
(n_dom=2, n_frag=1). Asserts every nonzero entry passes a Poisson
z-test at 5σ. Lives in level5_gpu because B=20k trajectories takes
several seconds and isn't part of the default suite.
"""

import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)

import pytest

from tkfmixdom.jax.models.fully_exploded import build_fully_exploded
from tkfmixdom.jax.models.exact_suffstats import _restore_counts_general
from tkfmixdom.jax.models.elimination_steps import _eliminate
from tkfmixdom.jax.simulate.labeled_utils import default_mixdom2_params


def _do_elim_local(T, names, elim_names):
    """Replicate exact_suffstats._do_elim: returns (Tr, kept_names, ke, el, C, Tpre)."""
    name_to_idx = {n: i for i, n in enumerate(names)}
    el = sorted([name_to_idx[n] for n in elim_names if n in name_to_idx])
    ke = sorted([i for i in range(T.shape[0]) if i not in el])
    Tr, C = _eliminate(T, ke, el)
    return Tr, [names[i] for i in ke], ke, el, C, T


def _build_elim_groups(K, F):
    """Same elim_groups order as exact_suffstats."""
    return [
        [f'{p}[{k},{f}]' for k in range(K) for f in range(F)
         for p in ['MatFragType', 'InsFragType', 'DelFragType', 'IFragType', 'DFragType']],
        [f'{p}[{k},{f}]' for k in range(K) for f in range(F)
         for p in ['MatFragEnd', 'InsFragEnd', 'DelFragEnd', 'IFragEnd', 'DFragEnd']],
        [f'{p}[{k}]' for k in range(K)
         for p in ['MatFrag', 'InsFrag', 'DelFrag', 'IFrag', 'DFrag']],
        [f'{p}[{k}]' for k in range(K)
         for p in ['MatDomType', 'InsDomType', 'DelDomType']],
        ['MatDom', 'InsDom', 'DelDom'],
        ['MatDomEnd', 'InsDomEnd', 'DelDomEnd'],
    ]


def _restore_to_n_full(n_chi, T_full, names_full, idx_full, K, F):
    """Replicate the n_full reconstruction from exact_suffstats."""
    elim_groups = _build_elim_groups(K, F)
    steps = []
    T = T_full.copy()
    nm = list(names_full)
    for eg in elim_groups:
        T, nm, ke, el, C, Tpre = _do_elim_local(T, nm, eg)
        steps.append((ke, el, C, Tpre))
    n_current = np.asarray(n_chi).copy()
    for ke, el, C, Tpre in reversed(steps):
        n_current = _restore_counts_general(n_current, Tpre, ke, el, C)
    return n_current


def _sample_path(rng, T, start_idx, end_idx, max_steps=200000):
    """Walk T row-by-row, sampling next state from the row distribution."""
    path = [start_idx]
    while path[-1] != end_idx and len(path) < max_steps:
        row = T[path[-1]]
        s = float(row.sum())
        if s <= 0:
            raise RuntimeError(f"dead-end at state {path[-1]} (row sum {s})")
        nxt = int(rng.choice(len(row), p=row / s))
        path.append(nxt)
    return path


@pytest.mark.parametrize('n_dom,n_frag,seed', [(2, 1, 42), (1, 1, 17)])
def test_chain_restoration_unbiased(n_dom, n_frag, seed):
    """Restored n_full from chain restoration matches direct path-walk count.

    Walks the exploded MixDom2 T matrix N=20000 times, accumulating both
    n_full_direct (direct count of every transition) and n_chi (visible-
    only collapsed count). Applies the production chain restoration to
    n_chi and verifies that every entry of the resulting n_full_restored
    is within 5σ Poisson noise of n_full_direct.
    """
    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=1,
        seed=seed, main_ins=0.10, main_del=0.13, ext_diag=0.3)
    t = 1.0
    N = 20000

    T, emit_idx, null_idx, names, idx = build_fully_exploded(
        truth['main_ins'], truth['main_del'], t,
        truth['dom_ins'], truth['dom_del'], truth['dom_weights'],
        truth['frag_weights'], truth['ext_rates'])

    keep_set = {0, 1} | set(emit_idx)
    keep_sorted = sorted(keep_set)
    keep_to_local = {g: i for i, g in enumerate(keep_sorted)}

    rng = np.random.RandomState(2026 + seed)
    Nfull = T.shape[0]
    Nkeep = len(keep_sorted)
    n_full_direct = np.zeros((Nfull, Nfull))
    n_chi_direct = np.zeros((Nkeep, Nkeep))

    for _ in range(N):
        path = _sample_path(rng, T, idx['Start'], idx['End'])
        for u, v in zip(path[:-1], path[1:]):
            n_full_direct[u, v] += 1.0
        keep_path = [s for s in path if s in keep_set]
        for u, v in zip(keep_path[:-1], keep_path[1:]):
            n_chi_direct[keep_to_local[u], keep_to_local[v]] += 1.0

    n_full_restored = _restore_to_n_full(
        n_chi_direct, T, names, idx, K=n_dom, F=n_frag)

    # Per-entry Poisson z-test. Use 5σ tolerance.
    failures = []
    for u in range(Nfull):
        for v in range(Nfull):
            d = n_full_direct[u, v]
            r = n_full_restored[u, v]
            # Skip entries with negligible mass on both sides.
            if abs(d) + abs(r) < 1.0:
                continue
            se = np.sqrt(max(d, 1.0))
            z = abs(d - r) / se
            if z > 5.0:
                failures.append((z, u, v, names[u], names[v], d, r))

    failures.sort(reverse=True)
    if failures:
        msg = f"{len(failures)} entries fail 5σ z-test:\n"
        for z, u, v, sn, dn, d, r in failures[:10]:
            msg += (f"  z={z:.2f} {sn} -> {dn}: "
                    f"direct={d:.2f}, restored={r:.2f}\n")
        pytest.fail(msg)


@pytest.mark.parametrize('n_dom,n_frag,seed', [(2, 1, 42)])
def test_chain_restoration_top_5x5_unbiased(n_dom, n_frag, seed):
    """Aggregated top-level 5x5 transition counts are unbiased.

    Same trajectory-walk setup, but compares the aggregated top-level
    5x5 (S/M/I/D/E) transition matrix that ``_extract_suffstats`` would
    produce, with 5σ tolerance.
    """
    from tkfmixdom.jax.core.params import S, M, I, D, E

    truth = default_mixdom2_params(
        n_dom=n_dom, n_frag=n_frag, n_classes=1,
        seed=seed, main_ins=0.10, main_del=0.13, ext_diag=0.3)
    t = 1.0
    N = 20000

    T, emit_idx, null_idx, names, idx = build_fully_exploded(
        truth['main_ins'], truth['main_del'], t,
        truth['dom_ins'], truth['dom_del'], truth['dom_weights'],
        truth['frag_weights'], truth['ext_rates'])

    keep_set = {0, 1} | set(emit_idx)
    keep_sorted = sorted(keep_set)
    keep_to_local = {g: i for i, g in enumerate(keep_sorted)}

    rng = np.random.RandomState(seed * 11)
    Nfull = T.shape[0]
    n_full_direct = np.zeros((Nfull, Nfull))
    n_chi_direct = np.zeros((len(keep_sorted), len(keep_sorted)))

    for _ in range(N):
        path = _sample_path(rng, T, idx['Start'], idx['End'])
        for u, v in zip(path[:-1], path[1:]):
            n_full_direct[u, v] += 1.0
        keep_path = [s for s in path if s in keep_set]
        for u, v in zip(keep_path[:-1], keep_path[1:]):
            n_chi_direct[keep_to_local[u], keep_to_local[v]] += 1.0

    n_full_restored = _restore_to_n_full(
        n_chi_direct, T, names, idx, K=n_dom, F=n_frag)

    de_map = {'MatDomEnd': M, 'InsDomEnd': I, 'DelDomEnd': D}
    dom_map = {'MatDom': M, 'InsDom': I, 'DelDom': D}
    top_direct = np.zeros((5, 5))
    top_restored = np.zeros((5, 5))
    for v_name, V in dom_map.items():
        top_direct[S, V] += n_full_direct[idx['Start'], idx[v_name]]
        top_restored[S, V] += n_full_restored[idx['Start'], idx[v_name]]
    top_direct[S, E] += n_full_direct[idx['Start'], idx['End']]
    top_restored[S, E] += n_full_restored[idx['Start'], idx['End']]
    for u_name, U in de_map.items():
        for v_name, V in dom_map.items():
            top_direct[U, V] += n_full_direct[idx[u_name], idx[v_name]]
            top_restored[U, V] += n_full_restored[idx[u_name], idx[v_name]]
        top_direct[U, E] += n_full_direct[idx[u_name], idx['End']]
        top_restored[U, E] += n_full_restored[idx[u_name], idx['End']]

    failures = []
    for i in range(5):
        for j in range(5):
            d = top_direct[i, j]
            r = top_restored[i, j]
            if d + r < 1.0:
                continue
            se = np.sqrt(max(d, 1.0))
            z = abs(d - r) / se
            if z > 5.0:
                failures.append((i, j, d, r, z))
    if failures:
        labels = ['S', 'M', 'I', 'D', 'E']
        msg = "top_5x5 entries failing 5σ:\n"
        for i, j, d, r, z in failures:
            msg += (f"  [{labels[i]}, {labels[j]}]: direct={d:.1f} "
                    f"restored={r:.1f} z={z:.2f}\n")
        pytest.fail(msg)

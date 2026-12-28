"""Tests for the MixFrag (TKF92 with fragment mixtures) model builders.

MixFrag is TKF92 with the fragment-extension parameter promoted to a
per-fragment categorical latent variable (fragtype f ~ Cat(weights), then
geometric extension r_f).  The defining correctness property is that at F=1,
weights=[1] it reduces exactly to TKF92.  See tkf/mixfrag.tex.
"""
import numpy as np
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.core.params import (
    tkf92_trans, mixfrag_trans, mixfrag_singlet_trans, tkf_kappa,
)
from tkfmixdom.jax.models.left_regular import (
    make_tkf92_pair_hmm, make_mixfrag_pair_hmm, make_mixfrag_singlet_hmm,
)
from tkfmixdom.jax.dp.hmm import forward_backward_2d


def _normalised_weights(rng, F):
    w = rng.uniform(0.1, 1.0, size=F)
    return w / w.sum()


# --------------------------------------------------------------------------
# F=1 reduction to TKF92 (the defining property).
# --------------------------------------------------------------------------

def test_mixfrag_trans_reduces_to_tkf92_at_F1():
    lam, mu, t, ext = 0.03, 0.05, 0.4, 0.6
    a = np.asarray(tkf92_trans(lam, mu, t, ext))
    b = np.asarray(mixfrag_trans(lam, mu, t, jnp.array([ext]), jnp.array([1.0])))
    assert a.shape == b.shape == (5, 5)
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)


def test_mixfrag_fb_logp_matches_tkf92_at_F1():
    """End-to-end: forward-backward log P(x, y) must match TKF92 at F=1."""
    lam, mu, t, ext = 0.03, 0.05, 0.5, 0.6
    A = 4
    pi = jnp.asarray(np.ones(A) / A)
    Q = jnp.asarray(np.ones((A, A)) - A * np.eye(A))  # JC69 generator (rows sum 0)
    x = jnp.asarray(np.array([0, 1, 2, 3, 0], dtype=np.int32))
    y = jnp.asarray(np.array([0, 2, 1, 3], dtype=np.int32))

    lt92, st92, sub92, pi92 = make_tkf92_pair_hmm(lam, mu, t, ext, Q, pi)
    ltm, stm, subm, pim = make_mixfrag_pair_hmm(
        lam, mu, t, jnp.array([ext]), jnp.array([1.0]), Q, pi)

    lp92 = forward_backward_2d(lt92, st92, x, y, sub92, pi92, forward_only=True)
    lpm = forward_backward_2d(ltm, stm, x, y, subm, pim, forward_only=True)
    np.testing.assert_allclose(float(lp92), float(lpm), atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------
# Row-stochasticity (each emitting row + S row sums to 1; E absorbing).
# --------------------------------------------------------------------------

@pytest.mark.parametrize("F", [2, 3, 4])
def test_mixfrag_pair_row_stochastic(F):
    lam, mu, t = 0.04, 0.07, 0.6
    rng = np.random.default_rng(F)
    exts = jnp.asarray(rng.uniform(0.1, 0.9, size=F))
    weights = jnp.asarray(_normalised_weights(rng, F))
    tau = np.asarray(mixfrag_trans(lam, mu, t, exts, weights))
    n = 3 * F + 2
    assert tau.shape == (n, n)
    rs = tau.sum(axis=1)
    np.testing.assert_allclose(rs[:-1], 1.0, atol=1e-5)   # S + 3F emitting rows
    np.testing.assert_allclose(rs[-1], 0.0, atol=1e-7)    # E absorbing
    assert (tau >= -1e-9).all()


@pytest.mark.parametrize("F", [1, 2, 3])
def test_mixfrag_singlet_row_stochastic(F):
    lam, mu = 0.04, 0.07
    rng = np.random.default_rng(100 + F)
    exts = jnp.asarray(rng.uniform(0.1, 0.9, size=F))
    weights = jnp.asarray(_normalised_weights(rng, F))
    tau = np.asarray(mixfrag_singlet_trans(lam, mu, exts, weights))
    n = F + 2
    assert tau.shape == (n, n)
    rs = tau.sum(axis=1)
    np.testing.assert_allclose(rs[:-1], 1.0, atol=1e-5)
    np.testing.assert_allclose(rs[-1], 0.0, atol=1e-7)
    assert (tau >= -1e-9).all()


def test_mixfrag_singlet_F1_form():
    """Closed-form check of the F=1 singlet entries (states S=0, I=1, E=2)."""
    lam, mu, ext = 0.04, 0.07, 0.5
    kappa = float(tkf_kappa(lam, mu))
    tau = np.asarray(mixfrag_singlet_trans(lam, mu, jnp.array([ext]), jnp.array([1.0])))
    np.testing.assert_allclose(tau[0, 1], kappa, atol=1e-6)                  # S->I
    np.testing.assert_allclose(tau[0, 2], 1 - kappa, atol=1e-6)              # S->E
    np.testing.assert_allclose(tau[1, 1], ext + (1 - ext) * kappa, atol=1e-6)  # I->I
    np.testing.assert_allclose(tau[1, 2], (1 - ext) * (1 - kappa), atol=1e-6)  # I->E


# --------------------------------------------------------------------------
# Self-loop / fragtype structure sanity.
# --------------------------------------------------------------------------

def test_mixfrag_selfloop_only_same_state_same_fragtype():
    """The added ext_f self-loop appears ONLY on M_f->M_f / I_f->I_f / D_f->D_f
    (same state, same fragtype); cross-fragtype same-state entries carry no
    ext term."""
    lam, mu, t = 0.04, 0.07, 0.6
    F = 3
    exts = jnp.asarray([0.2, 0.5, 0.8])
    weights = jnp.asarray([0.5, 0.3, 0.2])
    tau = np.asarray(mixfrag_trans(lam, mu, t, exts, weights))
    tau91 = np.asarray(tkf92_trans(lam, mu, t, 0.0))  # TKF92 with ext=0 == TKF91
    M0, I0, D0 = 1, 1 + F, 1 + 2 * F
    for (base, ty91) in ((M0, 1), (I0, 2), (D0, 3)):
        for f in range(F):
            for g in range(F):
                got = tau[base + f, base + g]
                exp = (1.0 - float(exts[f])) * float(weights[g]) * tau91[ty91, ty91]
                if f == g:
                    exp += float(exts[f])
                np.testing.assert_allclose(got, exp, atol=1e-6)


# --------------------------------------------------------------------------
# Baum-Welch E-step: F=1 reduces to TKF92's sufficient statistics.
# --------------------------------------------------------------------------

def test_mixfrag_estep_reduces_to_tkf92_at_F1():
    from tkfmixdom.jax.dp.hmm import _pad_to_bin
    from tkfmixdom.jax.train.tkf92_svi_bw import estep_batch_tkf92
    from tkfmixdom.jax.train.mixfrag_svi_bw import estep_batch_mixfrag

    lam, mu, ext, t = 0.04, 0.07, 0.55, 0.5
    A = 4
    pi = np.ones(A) / A
    Q = np.ones((A, A)) - A * np.eye(A)
    x = np.array([0, 1, 2, 3, 0, 2], np.int32)
    y = np.array([0, 2, 1, 3, 1], np.int32)
    Lxr, Lyr = len(x), len(y)
    Lxp, Lyp = _pad_to_bin(Lxr), _pad_to_bin(Lyr)
    xp = np.zeros(Lxp, np.int32); xp[:Lxr] = x
    yp = np.zeros(Lyp, np.int32); yp[:Lyr] = y
    common = dict(xs_pad=xp[None], ys_pad=yp[None], ts=np.array([t]),
                  Lx_real=np.array([Lxr], np.int32),
                  Ly_real=np.array([Lyr], np.int32), Q=Q, pi=pi)

    o92 = estep_batch_tkf92(**common, lam=lam, mu=mu, ext=ext)
    omf = estep_batch_mixfrag(**common, lam=lam, mu=mu,
                              exts=np.array([ext]), weights=np.array([1.0]))

    for key in ['log_p', 'B', 'D', 'S', 'L', 'M']:
        np.testing.assert_allclose(np.asarray(omf[key]), np.asarray(o92[key]),
                                   atol=1e-5, rtol=1e-5, err_msg=key)
    # F_f[0] == TKF92 ext_count; E_f[0] == TKF92 notext_count.
    np.testing.assert_allclose(float(omf['F_f'][0, 0]),
                               float(o92['ext_count'][0]), atol=1e-5)
    np.testing.assert_allclose(float(omf['E_f'][0, 0]),
                               float(o92['notext_count'][0]), atol=1e-5)


# --------------------------------------------------------------------------
# svi-BW end-to-end smoke test (runs, returns sane shapes/params).
# --------------------------------------------------------------------------

def test_mixfrag_svi_bw_smoke():
    from tkfmixdom.jax.train.mixfrag_svi_bw import svi_bw_mixfrag
    rng = np.random.default_rng(0)
    A = 4
    pi = np.ones(A) / A
    Q = np.ones((A, A)) - A * np.eye(A)
    pairs = []
    for _ in range(40):
        Lx = int(rng.integers(3, 8)); Ly = int(rng.integers(3, 8))
        pairs.append((rng.integers(0, A, Lx).astype(np.int32),
                      rng.integers(0, A, Ly).astype(np.int32),
                      float(rng.uniform(0.2, 0.8))))
    out = svi_bw_mixfrag(lambda: iter(pairs), n_total_pairs=len(pairs),
                         n_fragtypes=3, Q=Q, pi=pi, n_iter=5, batch_size=10,
                         log_fn=lambda *a, **k: None, seed=1)
    assert out['exts'].shape == (3,)
    assert out['weights'].shape == (3,)
    assert abs(float(out['weights'].sum()) - 1.0) < 1e-6
    assert np.all(out['exts'] >= 0) and np.all(out['exts'] <= 1)
    assert out['lam'] > 0 and out['mu'] > 0


def test_mixfrag_fsa_posteriors_reduce_to_tkf92_at_F1():
    """FSA pairwise posteriors (incl. the per-pair tau Newton-Raphson) must
    reduce EXACTLY to the TKF92 path at F=1, weights=[1]."""
    from tkfmixdom.jax.tree.fsa_anneal import (
        pairwise_posteriors_tkf92, pairwise_posteriors_mixfrag)
    A = 4
    pi = np.ones(A) / A
    Q = np.ones((A, A)) - A * np.eye(A)
    rng = np.random.default_rng(1)
    x = rng.integers(0, A, size=13)
    y = rng.integers(0, A, size=10)
    ins, del_, ext = 0.03, 0.05, 0.6
    mp_t, tau_t, lp_t = pairwise_posteriors_tkf92(x, y, ins, del_, ext, Q, pi)
    mp_m, tau_m, lp_m = pairwise_posteriors_mixfrag(
        x, y, ins, del_, np.array([ext]), np.array([1.0]), Q, pi)
    np.testing.assert_allclose(mp_m, mp_t, atol=1e-12)
    assert abs(tau_m - tau_t) < 1e-10
    assert abs(lp_m - lp_t) < 1e-9

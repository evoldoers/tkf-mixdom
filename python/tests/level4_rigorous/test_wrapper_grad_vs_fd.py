"""Phase 5.6 Sub-phase A: comprehensive wrapper-level FD-vs-autograd grid.

For every public-API wrapper × representative entry per parameter
category, FD-perturb that entry and check that `jax.grad` agrees with
the central-difference at fp64 `rtol=1e-4, atol=1e-7`.

Wrappers (9 total):
  - tkf91_log_prob (2D)
  - tkf91_log_prob_cond (2D)
  - tkf91_constrained_log_prob (1D)
  - tkf92_log_prob (2D)
  - tkf92_constrained_log_prob (1D)
  - mixdom_log_prob (2D)
  - mixdom_constrained_log_prob (1D)
  - mixdom2_log_prob (2D)
  - mixdom2_constrained_log_prob (1D)

Categories (one representative per wrapper that has them):
  - ins_rate (λ): TKF, MixDom main_ins, MixDom dom_ins[0]
  - del_rate (μ): TKF, MixDom main_del, MixDom dom_del[0]   ← user-requested
  - t (branch length)
  - S exch off-diag (a representative off-diagonal entry)
  - π entry
  - ext (TKF92 κ; MixDom ext_rates[0,0])
  - dom_weight (MixDom dom_weights[0])
  - frag_weight (MixDom frag_weights[0,0])
  - classdist (MixDom2 classdist[0,0,0])

Distinct λ and μ pins per the BDI form
  ℓ_1 = (B+L) log λ + (D-L-M) log μ + M log(μ-λ) - (λ+μ) S - λT
where M log(μ-λ) and -λT make μ structurally distinct from λ — sign /
coupling errors that escape a λ pin can be caught by the μ pin.

The pre-Padé eigh chain symmetrised the tangent of asymmetric Q, so
TKF91 / TKF92 / MixDom1 Q-derived gradients (∂λ via Q? no — ∂S, ∂π)
were silently wrong. After Padé, all axes match FD.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest


# ----------------------------------------------------------------------
# Fixtures: small alphabet, short sequences/alignments.
# ----------------------------------------------------------------------

A = 4   # nucleotide-sized alphabet keeps FD eps stable
SEED = 11


def _toy_2d_seqs(seed=SEED):
    rng = np.random.RandomState(seed)
    x = rng.randint(0, A, 8).astype(np.int32)
    y = rng.randint(0, A, 9).astype(np.int32)
    return jnp.asarray(x), jnp.asarray(y)


def _toy_alignment(seed=SEED):
    """state_seq with codes 1=M, 2=I, 3=D."""
    rng = np.random.RandomState(seed)
    types = np.array([1, 1, 2, 1, 3, 1, 1, 2, 3, 1], dtype=np.int32)
    L = len(types)
    anc = rng.randint(0, A, L).astype(np.int32)
    desc = rng.randint(0, A, L).astype(np.int32)
    return jnp.asarray(types), jnp.asarray(anc), jnp.asarray(desc), L


def _toy_Q_pi(seed=SEED):
    """Asymmetric (non-reversible) Q for stress-testing the Padé VJP."""
    rng = np.random.RandomState(seed)
    Q = rng.gamma(1.0, 1.0, (A, A))
    np.fill_diagonal(Q, 0.0)
    Q -= np.diag(Q.sum(axis=1))
    pi = rng.dirichlet(np.ones(A) * 2.0)
    return jnp.asarray(Q), jnp.asarray(pi)


def _toy_mixdom_params(n_dom=2, n_frag=1, seed=SEED):
    rng = np.random.RandomState(seed)
    Q, pi = _toy_Q_pi(seed=seed)
    return {
        'main_ins': jnp.asarray(0.05),
        'main_del': jnp.asarray(0.10),
        't': jnp.asarray(1.0),
        'dom_ins': jnp.asarray(rng.uniform(0.04, 0.08, n_dom)),
        'dom_del': jnp.asarray(rng.uniform(0.08, 0.14, n_dom)),
        'dom_weights': jnp.asarray(rng.dirichlet(np.ones(n_dom) * 2.0)),
        'frag_weights': jnp.asarray(np.array(
            [rng.dirichlet(np.ones(n_frag) * 2.0) for _ in range(n_dom)])),
        'ext_rates': jnp.asarray(rng.uniform(0.2, 0.5, (n_dom, n_frag))),
        'Q': Q, 'pi': pi,
    }


def _toy_mixdom2_params(n_dom=2, n_frag=1, n_classes=3, seed=SEED):
    rng = np.random.RandomState(seed)
    p = _toy_mixdom_params(n_dom=n_dom, n_frag=n_frag, seed=seed)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    S = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S = (S + np.transpose(S, (0, 2, 1))) / 2
    for c in range(n_classes):
        np.fill_diagonal(S[c], 0.0)
    cd = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)])
    p['class_S_exch'] = jnp.asarray(S)
    p['class_pis'] = jnp.asarray(pis)
    p['classdist'] = jnp.asarray(cd)
    return p


# ----------------------------------------------------------------------
# Per-wrapper call helpers + autograd / FD utilities.
# ----------------------------------------------------------------------

def _scalar_perturb(arr, idx, eps):
    """Return arr with arr[idx] perturbed by +eps (idx may be tuple)."""
    arr_np = np.asarray(arr).copy()
    arr_np[idx] += eps
    return jnp.asarray(arr_np)


def _grad_at_entry(call_fn, params, key, idx):
    """Autograd of call_fn w.r.t. params[key], indexed at idx."""
    def fn(x):
        p = dict(params)
        p[key] = x
        return call_fn(p)
    g = np.asarray(jax.grad(fn)(params[key]))
    return g[idx] if isinstance(idx, tuple) else g.flat[idx]


def _fd_at_entry(call_fn, params, key, idx, eps):
    """Central-difference FD of call_fn w.r.t. params[key][idx]."""
    arr = params[key]
    # Materialise idx for scalar case.
    if isinstance(idx, tuple):
        idx_t = idx
    else:
        idx_t = ()  # scalar key
    p_plus = dict(params); p_plus[key] = _scalar_perturb(arr, idx_t, eps)
    p_minus = dict(params); p_minus[key] = _scalar_perturb(arr, idx_t, -eps)
    return (float(call_fn(p_plus)) - float(call_fn(p_minus))) / (2 * eps)


def _check(call_fn, params, key, idx, eps, name=""):
    g_auto = _grad_at_entry(call_fn, params, key, idx)
    g_fd = _fd_at_entry(call_fn, params, key, idx, eps)
    np.testing.assert_allclose(
        g_auto, g_fd, rtol=1e-4, atol=1e-7,
        err_msg=f"{name}: autograd {g_auto:.6g} vs FD {g_fd:.6g}")


# ----------------------------------------------------------------------
# TKF91 (2D + cond + 1D-constrained)
# ----------------------------------------------------------------------

def _tkf91_2d(p, x, y, cond=False):
    from tkfmixdom.jax.train.vjp import tkf91_log_prob, tkf91_log_prob_cond
    fn = tkf91_log_prob_cond if cond else tkf91_log_prob
    return fn(p['main_ins'], p['main_del'], p['t'],
              p['Q'], p['pi'], x, y)


def _tkf91_constrained(p, types, anc, desc, real_L):
    from tkfmixdom.jax.train.vjp import tkf91_constrained_log_prob
    return tkf91_constrained_log_prob(
        p['main_ins'], p['main_del'], p['t'],
        p['Q'], p['pi'], types, anc, desc, real_L=real_L)


# ----------------------------------------------------------------------
# TKF92 (2D + 1D-constrained)
# ----------------------------------------------------------------------

def _tkf92_2d(p, x, y):
    from tkfmixdom.jax.train.vjp import tkf92_log_prob
    return tkf92_log_prob(p['main_ins'], p['main_del'], p['t'],
                           p['ext'], p['Q'], p['pi'], x, y)


def _tkf92_constrained(p, types, anc, desc, real_L):
    from tkfmixdom.jax.train.vjp import tkf92_constrained_log_prob
    return tkf92_constrained_log_prob(
        p['main_ins'], p['main_del'], p['t'], p['ext'],
        p['Q'], p['pi'], types, anc, desc, real_L=real_L)


# ----------------------------------------------------------------------
# MixDom1 (2D + 1D-constrained)
# ----------------------------------------------------------------------

def _mixdom_2d(p, x, y):
    from tkfmixdom.jax.train.vjp import mixdom_log_prob
    return mixdom_log_prob(
        p['main_ins'], p['main_del'], p['t'],
        p['dom_ins'], p['dom_del'], p['dom_weights'],
        p['frag_weights'], p['ext_rates'],
        p['Q'], p['pi'], x, y)


def _mixdom_constrained(p, types, anc, desc, real_L):
    from tkfmixdom.jax.train.vjp import mixdom_constrained_log_prob
    return mixdom_constrained_log_prob(
        p['main_ins'], p['main_del'], p['t'],
        p['dom_ins'], p['dom_del'], p['dom_weights'],
        p['frag_weights'], p['ext_rates'],
        p['Q'], p['pi'], types, anc, desc, real_L=real_L)


# ----------------------------------------------------------------------
# MixDom2 (2D + 1D-constrained)
# ----------------------------------------------------------------------

def _mixdom2_2d(p, x, y):
    from tkfmixdom.jax.train.vjp import mixdom2_log_prob
    return mixdom2_log_prob(
        p['main_ins'], p['main_del'], p['t'],
        p['dom_ins'], p['dom_del'], p['dom_weights'],
        p['frag_weights'], p['ext_rates'],
        p['class_pis'], p['class_S_exch'], p['classdist'],
        x, y)


def _mixdom2_constrained(p, types, anc, desc, real_L):
    from tkfmixdom.jax.train.vjp import mixdom2_constrained_log_prob
    return mixdom2_constrained_log_prob(
        p['main_ins'], p['main_del'], p['t'],
        p['dom_ins'], p['dom_del'], p['dom_weights'],
        p['frag_weights'], p['ext_rates'],
        p['class_S_exch'], p['class_pis'], p['classdist'],
        types, anc, desc, real_L=real_L)


# ======================================================================
# TKF91 (2D)
# ======================================================================

@pytest.fixture(scope="module")
def tkf91_2d_setup():
    p = {
        'main_ins': jnp.asarray(0.05),
        'main_del': jnp.asarray(0.10),
        't': jnp.asarray(1.0),
    }
    Q, pi = _toy_Q_pi()
    p['Q'] = Q; p['pi'] = pi
    x, y = _toy_2d_seqs()
    return p, x, y


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda', 'main_ins', (), 1e-6),
    ('mu', 'main_del', (), 1e-6),
    ('t', 't', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
])
def test_tkf91_grad_vs_fd(tkf91_2d_setup, category, key, idx, eps):
    p, x, y = tkf91_2d_setup
    _check(lambda pp: _tkf91_2d(pp, x, y), p, key, idx, eps,
            name=f"TKF91[{category}]")


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda', 'main_ins', (), 1e-6),
    ('mu', 'main_del', (), 1e-6),
    ('t', 't', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
])
def test_tkf91_cond_grad_vs_fd(tkf91_2d_setup, category, key, idx, eps):
    p, x, y = tkf91_2d_setup
    _check(lambda pp: _tkf91_2d(pp, x, y, cond=True), p, key, idx, eps,
            name=f"TKF91-cond[{category}]")


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda', 'main_ins', (), 1e-6),
    ('mu', 'main_del', (), 1e-6),
    ('t', 't', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
])
def test_tkf91_constrained_grad_vs_fd(category, key, idx, eps):
    p = {
        'main_ins': jnp.asarray(0.05),
        'main_del': jnp.asarray(0.10),
        't': jnp.asarray(1.0),
    }
    Q, pi = _toy_Q_pi()
    p['Q'] = Q; p['pi'] = pi
    types, anc, desc, real_L = _toy_alignment()
    _check(lambda pp: _tkf91_constrained(pp, types, anc, desc, real_L),
            p, key, idx, eps, name=f"TKF91-constr[{category}]")


# ======================================================================
# TKF92 (2D + constrained)
# ======================================================================

def _tkf92_setup():
    p = {
        'main_ins': jnp.asarray(0.05),
        'main_del': jnp.asarray(0.10),
        't': jnp.asarray(1.0),
        'ext': jnp.asarray(0.3),
    }
    Q, pi = _toy_Q_pi()
    p['Q'] = Q; p['pi'] = pi
    return p


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda', 'main_ins', (), 1e-6),
    ('mu', 'main_del', (), 1e-6),
    ('t', 't', (), 1e-6),
    ('ext', 'ext', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
])
def test_tkf92_grad_vs_fd(category, key, idx, eps):
    p = _tkf92_setup()
    x, y = _toy_2d_seqs()
    _check(lambda pp: _tkf92_2d(pp, x, y), p, key, idx, eps,
            name=f"TKF92[{category}]")


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda', 'main_ins', (), 1e-6),
    ('mu', 'main_del', (), 1e-6),
    ('t', 't', (), 1e-6),
    ('ext', 'ext', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
])
def test_tkf92_constrained_grad_vs_fd(category, key, idx, eps):
    p = _tkf92_setup()
    types, anc, desc, real_L = _toy_alignment()
    _check(lambda pp: _tkf92_constrained(pp, types, anc, desc, real_L),
            p, key, idx, eps, name=f"TKF92-constr[{category}]")


# ======================================================================
# MixDom1 (2D + constrained)
# ======================================================================

@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda_main', 'main_ins', (), 1e-6),
    ('mu_main', 'main_del', (), 1e-6),
    ('lambda_dom', 'dom_ins', (0,), 1e-6),
    ('mu_dom', 'dom_del', (0,), 1e-6),
    ('t', 't', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
    ('dom_weight', 'dom_weights', (0,), 1e-5),
    ('frag_weight', 'frag_weights', (0, 0), 1e-5),
    ('ext_rate', 'ext_rates', (0, 0), 1e-5),
])
def test_mixdom_grad_vs_fd(category, key, idx, eps):
    p = _toy_mixdom_params()
    x, y = _toy_2d_seqs()
    _check(lambda pp: _mixdom_2d(pp, x, y), p, key, idx, eps,
            name=f"MixDom1[{category}]")


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda_main', 'main_ins', (), 1e-6),
    ('mu_main', 'main_del', (), 1e-6),
    ('lambda_dom', 'dom_ins', (0,), 1e-6),
    ('mu_dom', 'dom_del', (0,), 1e-6),
    ('t', 't', (), 1e-6),
    ('Q_off_diag', 'Q', (0, 1), 1e-5),
    ('pi', 'pi', (0,), 1e-5),
    ('dom_weight', 'dom_weights', (0,), 1e-5),
    ('frag_weight', 'frag_weights', (0, 0), 1e-5),
    ('ext_rate', 'ext_rates', (0, 0), 1e-5),
])
def test_mixdom_constrained_grad_vs_fd(category, key, idx, eps):
    p = _toy_mixdom_params()
    types, anc, desc, real_L = _toy_alignment()
    _check(lambda pp: _mixdom_constrained(pp, types, anc, desc, real_L),
            p, key, idx, eps, name=f"MixDom1-constr[{category}]")


# ======================================================================
# MixDom2 (2D + constrained)
# ======================================================================

@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda_main', 'main_ins', (), 1e-6),
    ('mu_main', 'main_del', (), 1e-6),
    ('lambda_dom', 'dom_ins', (0,), 1e-6),
    ('mu_dom', 'dom_del', (0,), 1e-6),
    ('t', 't', (), 1e-6),
    ('class_S_off_diag', 'class_S_exch', (0, 0, 1), 1e-5),
    ('class_pis', 'class_pis', (0, 0), 1e-5),
    ('classdist', 'classdist', (0, 0, 0), 1e-5),
    ('dom_weight', 'dom_weights', (0,), 1e-5),
    ('frag_weight', 'frag_weights', (0, 0), 1e-5),
    ('ext_rate', 'ext_rates', (0, 0), 1e-5),
])
def test_mixdom2_grad_vs_fd(category, key, idx, eps):
    p = _toy_mixdom2_params()
    x, y = _toy_2d_seqs()
    _check(lambda pp: _mixdom2_2d(pp, x, y), p, key, idx, eps,
            name=f"MixDom2[{category}]")


@pytest.mark.parametrize("category,key,idx,eps", [
    ('lambda_main', 'main_ins', (), 1e-6),
    ('mu_main', 'main_del', (), 1e-6),
    ('lambda_dom', 'dom_ins', (0,), 1e-6),
    ('mu_dom', 'dom_del', (0,), 1e-6),
    ('t', 't', (), 1e-6),
    ('class_S_off_diag', 'class_S_exch', (0, 0, 1), 1e-5),
    ('class_pis', 'class_pis', (0, 0), 1e-5),
    ('classdist', 'classdist', (0, 0, 0), 1e-5),
    ('dom_weight', 'dom_weights', (0,), 1e-5),
    ('frag_weight', 'frag_weights', (0, 0), 1e-5),
    ('ext_rate', 'ext_rates', (0, 0), 1e-5),
])
def test_mixdom2_constrained_grad_vs_fd(category, key, idx, eps):
    p = _toy_mixdom2_params()
    types, anc, desc, real_L = _toy_alignment()
    _check(lambda pp: _mixdom2_constrained(pp, types, anc, desc, real_L),
            p, key, idx, eps, name=f"MixDom2-constr[{category}]")

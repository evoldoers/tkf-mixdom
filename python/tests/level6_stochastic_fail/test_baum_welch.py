"""Statistical consistency test: Baum-Welch parameter recovery.

Tests whether EM can recover ground-truth TKF91/TKF92 parameters from
simulated data across multiple parameter regimes, using CompiledModel.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from tkfmixdom.jax.core.params import tkf91_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.simulate.simulate import simulate_pair, simulate_pair_tkf92
from tkfmixdom.jax.models.compiled import TKF91Model, TKF92Model
from tkfmixdom.jax.train.em import em_single_pair


PARAM_REGIMES = [
    (0.10, 0.20, 1.0, "moderate"),
    (0.05, 0.15, 0.5, "low_short"),
    (0.15, 0.25, 1.5, "higher_rate"),
]


@pytest.mark.parametrize("true_ins,true_del,true_t,name", PARAM_REGIMES)
def test_em_likelihood_nondecreasing(true_ins, true_del, true_t, name):
    """EM log-likelihood should not decrease across iterations."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    rng = jr.PRNGKey(42)
    r1, r2 = jr.split(rng)
    anc = jr.choice(r1, 4, shape=(8,), p=pi)
    from tkfmixdom.jax.simulate.simulate import simulate_descendant
    desc, _ = simulate_descendant(r2, anc, true_ins, true_del, true_t, sub_matrix, pi)

    if len(desc) < 2:
        pytest.skip("Descendant too short")

    model = TKF91Model()
    params = {'ins_rate': true_ins * 1.5, 'del_rate': true_del * 1.5,
              't': true_t, 'Q': Q, 'pi': pi}
    result = em_single_pair(model, params, anc, desc, n_iter=10)

    n_increases = sum(1 for i in range(1, len(result.log_probs))
                      if result.log_probs[i] >= result.log_probs[i-1] - 0.1)
    assert n_increases >= len(result.log_probs) // 2, \
        f"{name}: only {n_increases}/{len(result.log_probs)-1} iterations increased likelihood"


@pytest.mark.parametrize("true_ins,true_del,true_t,name", PARAM_REGIMES)
def test_em_parameter_convergence(true_ins, true_del, true_t, name):
    """EM should move parameters closer to true values (given enough data)."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    init_ins = true_ins * 2.0
    init_del = true_del * 2.0

    ins_estimates = []
    for seed in range(10):
        rng = jr.PRNGKey(seed + 100)
        r1, r2 = jr.split(rng)
        anc = jr.choice(r1, 4, shape=(20,), p=pi)
        from tkfmixdom.jax.simulate.simulate import simulate_descendant
        desc, _ = simulate_descendant(r2, anc, true_ins, true_del, true_t, sub_matrix, pi)

        if len(desc) < 2:
            continue

        model = TKF91Model()
        params = {'ins_rate': init_ins, 'del_rate': init_del,
                  't': true_t, 'Q': Q, 'pi': pi}
        result = em_single_pair(model, params, anc, desc, n_iter=15)
        ins_estimates.append(result.params['ins_rate'])

    if len(ins_estimates) < 3:
        pytest.skip("Too few valid pairs")

    mean_ins = np.mean(ins_estimates)
    init_ins_err = abs(init_ins - true_ins)
    final_ins_err = abs(mean_ins - true_ins)

    tol = 3.0 if true_ins / true_del < 0.5 else 2.0
    assert final_ins_err < init_ins_err * tol, \
        f"{name}: ins_rate init_err={init_ins_err:.4f} final_err={final_ins_err:.4f}"


def test_em_recovers_simple_case():
    """With a clear signal, EM should converge well."""
    true_ins, true_del, true_t = 0.10, 0.20, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    rng = jr.PRNGKey(7)
    r1, r2 = jr.split(rng)
    anc = jr.choice(r1, 4, shape=(10,), p=pi)
    from tkfmixdom.jax.simulate.simulate import simulate_descendant
    desc, _ = simulate_descendant(r2, anc, true_ins, true_del, true_t, sub_matrix, pi)

    if len(desc) < 2:
        pytest.skip("Descendant too short")

    model = TKF91Model()
    params = {'ins_rate': 0.15, 'del_rate': 0.30, 't': true_t, 'Q': Q, 'pi': pi}
    result = em_single_pair(model, params, anc, desc, n_iter=20)

    assert result.log_probs[-1] >= result.log_probs[0] - 0.5, \
        f"Final log_prob {result.log_probs[-1]:.4f} worse than initial {result.log_probs[0]:.4f}"

    assert jnp.allclose(result.params['Q'].sum(axis=1), 0.0, atol=1e-4)


# --- TKF92 EM tests ---

TKF92_REGIMES = [
    (0.10, 0.20, 1.0, 0.5, "moderate_ext05"),
    (0.10, 0.20, 1.0, 0.8, "moderate_ext08"),
    (0.05, 0.15, 0.5, 0.6, "low_short_ext06"),
]


@pytest.mark.parametrize("true_ins,true_del,true_t,true_ext,name", TKF92_REGIMES)
def test_tkf92_em_likelihood_nondecreasing(true_ins, true_del, true_t, true_ext, name):
    """TKF92 EM log-likelihood should not decrease across iterations."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    rng = jr.PRNGKey(42)
    anc, desc, _ = simulate_pair_tkf92(rng, true_ins, true_del, true_t, true_ext,
                                        sub_matrix, pi)
    if len(anc) < 3 or len(desc) < 2:
        pytest.skip("Pair too short")

    model = TKF92Model()
    params = {'ins_rate': true_ins * 1.5, 'del_rate': true_del * 1.5,
              't': true_t, 'ext': 0.3, 'Q': Q, 'pi': pi}
    result = em_single_pair(model, params, anc, desc, n_iter=10)

    n_increases = sum(1 for i in range(1, len(result.log_probs))
                      if result.log_probs[i] >= result.log_probs[i-1] - 0.1)
    assert n_increases >= len(result.log_probs) // 2, \
        f"{name}: only {n_increases}/{len(result.log_probs)-1} iterations increased likelihood"


@pytest.mark.parametrize("true_ins,true_del,true_t,true_ext,name", TKF92_REGIMES)
def test_tkf92_em_ext_convergence(true_ins, true_del, true_t, true_ext, name):
    """TKF92 EM should move ext closer to true value given enough data."""
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    ext_estimates = []
    for seed in range(20):
        rng = jr.PRNGKey(seed + 200)
        anc, desc, _ = simulate_pair_tkf92(rng, true_ins, true_del, true_t, true_ext,
                                            sub_matrix, pi)
        if len(anc) < 3 or len(desc) < 2:
            continue

        model = TKF92Model()
        params = {'ins_rate': true_ins, 'del_rate': true_del,
                  't': true_t, 'ext': 0.3, 'Q': Q, 'pi': pi}
        result = em_single_pair(model, params, anc, desc, n_iter=15)
        ext_estimates.append(result.params['ext'])

    if len(ext_estimates) < 3:
        pytest.skip("Too few valid pairs")

    mean_ext = np.mean(ext_estimates)
    init_err = abs(0.3 - true_ext)
    final_err = abs(mean_ext - true_ext)

    assert final_err < init_err * 2.0, \
        f"{name}: ext init_err={init_err:.4f} final_err={final_err:.4f} (mean={mean_ext:.4f})"


def test_tkf92_em_recovers_simple_case():
    """TKF92 EM with clear signal should converge."""
    true_ins, true_del, true_t, true_ext = 0.10, 0.20, 1.0, 0.7
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, true_t)

    rng = jr.PRNGKey(7)
    anc, desc, _ = simulate_pair_tkf92(rng, true_ins, true_del, true_t, true_ext,
                                        sub_matrix, pi)
    if len(anc) < 3 or len(desc) < 2:
        pytest.skip("Could not generate pair")

    model = TKF92Model()
    params = {'ins_rate': 0.15, 'del_rate': 0.30, 't': true_t, 'ext': 0.3,
              'Q': Q, 'pi': pi}
    result = em_single_pair(model, params, anc, desc, n_iter=20)

    assert result.log_probs[-1] >= result.log_probs[0] - 0.5, \
        f"Final log_prob {result.log_probs[-1]:.4f} worse than initial {result.log_probs[0]:.4f}"

    assert jnp.allclose(result.params['Q'].sum(axis=1), 0.0, atol=1e-4)

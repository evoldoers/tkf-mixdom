"""Phase 5 smoke tests: adam_loss_from_delta + make_adam_step.

Verifies the new (e_step, expected_ll)-split Adam loss path:
  - synthesise a δ dict matching the SVI-BW E-step's contract,
  - compute `adam_loss_from_delta` and verify it's finite,
  - take a Adam step and verify uc / opt_state evolve, loss is finite.

No FB call here — we use synthetic δ. Integration tests with real FB
(via `_process_pairs_batched`) live elsewhere; this test pins the
loss-and-step layer in isolation.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

from tkfmixdom.jax.train.adam_train import (
    to_unconstrained, to_constrained, log_prior,
    adam_loss_from_delta, make_adam_step,
)


def _toy_delta_mixdom1(n_dom=2, n_frag=2, A=4, n_pairs=10, seed=0):
    rng = np.random.RandomState(seed)
    return {
        'n_pairs': n_pairs,
        'agg_n_chi': rng.gamma(2.0, 1.0, (2 + 5 * n_dom * n_frag,
                                            2 + 5 * n_dom * n_frag)),
        'dom_W': rng.gamma(2.0, 100.0, (n_dom, A)),
        'dom_U': rng.gamma(2.0, 50.0, (n_dom, A, A)),
        'dom_match_counts': rng.gamma(2.0, 50.0, (n_dom, A, A)),
        'dom_insert_counts': rng.gamma(2.0, 50.0, (n_dom, A)),
        'dom_delete_counts': rng.gamma(2.0, 50.0, (n_dom, A)),
        'exact_ss': {
            'top_5x5': rng.gamma(2.0, 1.0, (5, 5)),
            'top_E_B': float(rng.gamma(2.0, 100.0)),
            'top_E_D': float(rng.gamma(2.0, 100.0)),
            'top_E_S': float(rng.gamma(2.0, 1000.0)),
            'top_T_obs': float(rng.gamma(2.0, 100.0)),
            'dom_M_5x5': rng.gamma(2.0, 1.0, (n_dom, 5, 5)),
            'dom_E_B': rng.gamma(2.0, 100.0, n_dom),
            'dom_E_D': rng.gamma(2.0, 100.0, n_dom),
            'dom_E_S': rng.gamma(2.0, 1000.0, n_dom),
            'dom_T_obs': rng.gamma(2.0, 100.0, n_dom),
            'dom_kappa': rng.gamma(2.0, 5.0, n_dom),
            'dom_1mkappa': rng.gamma(2.0, 1.0, n_dom),
            'dom_w': rng.gamma(2.0, 100.0, n_dom),
            'frag_w': rng.gamma(2.0, 100.0, (n_dom, n_frag)),
            'ext': rng.gamma(2.0, 100.0, (n_dom, n_frag, n_frag)),
            'term': rng.gamma(2.0, 100.0, (n_dom, n_frag)),
        },
    }


def _toy_delta_mixdom2(n_dom=2, n_frag=2, n_cls=3, A=4, n_pairs=10, seed=0):
    base = _toy_delta_mixdom1(n_dom, n_frag, A, n_pairs, seed)
    rng = np.random.RandomState(seed + 1)
    base.update({
        'class_W': rng.gamma(2.0, 100.0, (n_cls, A)),
        'class_U': rng.gamma(2.0, 50.0, (n_cls, A, A)),
        'class_match_counts': rng.gamma(2.0, 50.0, (n_cls, A, A)),
        'class_insert_counts': rng.gamma(2.0, 50.0, (n_cls, A)),
        'class_delete_counts': rng.gamma(2.0, 50.0, (n_cls, A)),
        'classdist_counts': rng.gamma(2.0, 50.0, (n_dom, n_frag, n_cls)),
    })
    return base


def _mixdom1_init_params(n_dom=2, n_frag=2, A=4, seed=7):
    """Phase 5.6 Sub-phase B: per-domain (dom_S_exch, dom_pis) instead
    of a shared Q. Vanilla shared-Q-across-domains MixDom1 is gone."""
    rng = np.random.RandomState(seed)
    ext = rng.dirichlet(np.ones(n_frag + 1), size=(n_dom, n_frag))[..., :n_frag]
    # Per-domain symmetric S_exch + per-domain π. Each domain seeded
    # independently to break symmetry.
    dom_S = rng.gamma(2.0, 1.0, (n_dom, A, A))
    dom_S = (dom_S + np.transpose(dom_S, (0, 2, 1))) / 2
    for d in range(n_dom):
        np.fill_diagonal(dom_S[d], 0.0)
    dom_pis = np.stack([rng.dirichlet(np.ones(A)) for _ in range(n_dom)])
    return {
        'main_ins': 0.04, 'main_del': 0.05,
        'dom_ins': np.array([0.03, 0.05]),
        'dom_del': np.array([0.04, 0.07]),
        'dom_weights': rng.dirichlet(np.ones(n_dom)),
        'frag_weights': np.stack(
            [rng.dirichlet(np.ones(n_frag)) for _ in range(n_dom)]),
        'ext_rates': ext,
        'dom_S_exch': jnp.asarray(dom_S),
        'dom_pis': jnp.asarray(dom_pis),
    }


def _mixdom2_init_params(n_dom=2, n_frag=2, n_cls=3, A=4, seed=7):
    p = _mixdom1_init_params(n_dom, n_frag, A, seed)
    rng = np.random.RandomState(seed + 2)
    S = rng.gamma(2.0, 1.0, (n_cls, A, A))
    S = (S + np.transpose(S, (0, 2, 1))) / 2
    for c in range(n_cls):
        np.fill_diagonal(S[c], 0.0)
    p['class_S_exch'] = jnp.asarray(S)
    p['class_pis'] = jnp.asarray(np.stack(
        [rng.dirichlet(np.ones(A)) for _ in range(n_cls)]))
    p['classdist'] = jnp.asarray(np.stack(
        [[rng.dirichlet(np.ones(n_cls)) for _ in range(n_frag)]
         for _ in range(n_dom)]))
    p['n_classes'] = n_cls
    return p


# ----------------------------------------------------------------------
# adam_loss_from_delta — value
# ----------------------------------------------------------------------

def test_loss_finite_mixdom1():
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)
    loss = adam_loss_from_delta(uc, delta, n_dom, n_frag)
    assert jnp.isfinite(loss)
    assert loss.shape == ()


def test_loss_finite_mixdom2():
    n_dom, n_frag, n_cls = 2, 2, 3
    params = _mixdom2_init_params(n_dom, n_frag, n_cls)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom2(n_dom, n_frag, n_cls)
    loss = adam_loss_from_delta(uc, delta, n_dom, n_frag)
    assert jnp.isfinite(loss)
    assert loss.shape == ()


# ----------------------------------------------------------------------
# adam_loss_from_delta — gradient is finite & shape-compatible with uc
# ----------------------------------------------------------------------

def test_grad_finite_mixdom1():
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)

    grads = jax.grad(adam_loss_from_delta)(uc, delta, n_dom, n_frag)
    for k, v in uc.items():
        assert k in grads, f"missing grad key {k}"
        g = jnp.asarray(grads[k])
        assert g.shape == jnp.asarray(v).shape, (
            f"grad shape mismatch at {k}: grad={g.shape} vs uc={jnp.asarray(v).shape}")
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad at {k}"


def test_grad_finite_mixdom2():
    n_dom, n_frag, n_cls = 2, 2, 3
    params = _mixdom2_init_params(n_dom, n_frag, n_cls)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom2(n_dom, n_frag, n_cls)

    grads = jax.grad(adam_loss_from_delta)(uc, delta, n_dom, n_frag)
    for k, v in uc.items():
        assert k in grads
        g = jnp.asarray(grads[k])
        assert g.shape == jnp.asarray(v).shape
        assert jnp.all(jnp.isfinite(g)), f"non-finite grad at {k}"


# ----------------------------------------------------------------------
# make_adam_step — full step works, uc + opt_state evolve
# ----------------------------------------------------------------------

def test_step_evolves_mixdom1():
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc0 = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)

    optimizer = optax.adam(1e-3)
    opt_state0 = optimizer.init(uc0)
    step_fn = make_adam_step(optimizer, n_dom, n_frag)

    uc1, opt_state1, loss = step_fn(uc0, opt_state0, delta)
    assert jnp.isfinite(loss)
    # At least one parameter changes.
    any_changed = any(
        not jnp.allclose(jnp.asarray(uc0[k]), jnp.asarray(uc1[k]))
        for k in uc0)
    assert any_changed, "no params updated by Adam step"


def test_step_evolves_dom_S_and_dom_pi_mixdom1():
    """Phase 5.6 Sub-phase B regression pin: the substitution-model
    parameters (log_dom_S_upper, log_dom_pi_logits) must change under
    an Adam step. Pre-Phase-5.6, Adam took (Q, pi) as fixed external
    constants for MixDom1 — so they were silently frozen at the LG
    seed for the entire training run. This pins that the substitution
    model is differentiated and updated.
    """
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc0 = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)

    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(uc0)
    step_fn = make_adam_step(optimizer, n_dom, n_frag)

    uc = uc0
    for _ in range(3):
        uc, opt_state, _ = step_fn(uc, opt_state, delta)

    for key in ('log_dom_S_upper', 'log_dom_pi_logits'):
        diff = float(jnp.max(jnp.abs(jnp.asarray(uc[key])
                                     - jnp.asarray(uc0[key]))))
        assert diff > 1e-6, (
            f"{key} did not change after 3 Adam steps "
            f"(max |Δ|={diff:.2e}); the substitution-model "
            f"frozen-Q regression is back")


def test_step_decreases_loss_mixdom1():
    """5 Adam steps should not increase loss (synthetic δ is fixed —
    optimization on the upper-bound Q is monotone)."""
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(uc)
    step_fn = make_adam_step(optimizer, n_dom, n_frag)

    losses = []
    for _ in range(5):
        uc, opt_state, loss = step_fn(uc, opt_state, delta)
        losses.append(float(loss))
    # Adam may oscillate slightly; require monotone over the 5-step
    # average rather than every adjacent pair.
    assert losses[-1] <= losses[0] + 1e-3, (
        f"loss did not decrease over 5 Adam steps: {losses}")


def test_step_evolves_mixdom2():
    n_dom, n_frag, n_cls = 2, 2, 3
    params = _mixdom2_init_params(n_dom, n_frag, n_cls)
    uc0 = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom2(n_dom, n_frag, n_cls)

    optimizer = optax.adam(1e-3)
    opt_state0 = optimizer.init(uc0)
    step_fn = make_adam_step(optimizer, n_dom, n_frag)

    uc1, opt_state1, loss = step_fn(uc0, opt_state0, delta)
    assert jnp.isfinite(loss)
    any_changed = any(
        not jnp.allclose(jnp.asarray(uc0[k]), jnp.asarray(uc1[k]))
        for k in uc0)
    assert any_changed


# ----------------------------------------------------------------------
# Per-pair-t correctness witness:
#   adam_loss_from_delta does NOT consume delta['agg_n_chi'].
#   This pins that the t_rep regression cannot creep back in.
# ----------------------------------------------------------------------

def test_loss_independent_of_agg_n_chi():
    """Mutating delta['agg_n_chi'] arbitrarily must not change the loss.

    chi_q_from_bdi consumes delta['exact_ss'] (per-pair-t correct, BDI
    form), NOT the diagnostic delta['agg_n_chi']. If a future refactor
    accidentally fed agg_n_chi back into the loss, this test fails.
    See `.claude/examples/per_pair_t_chi_axis_recidivism.md`.
    """
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)

    loss_a = float(adam_loss_from_delta(uc, delta, n_dom, n_frag))
    delta_b = dict(delta)
    delta_b['agg_n_chi'] = delta['agg_n_chi'] * 100.0  # arbitrary change
    loss_b = float(adam_loss_from_delta(uc, delta_b, n_dom, n_frag))
    np.testing.assert_allclose(
        loss_a, loss_b, rtol=1e-12, atol=1e-12,
        err_msg=("adam_loss_from_delta consumed delta['agg_n_chi'] — "
                 "this would be the t_rep regression"))


def test_loss_finite_mixdom1_lg():
    """Smoke test with LG-tiled per-domain (S, π). Catches shape
    regressions that the random-gamma test scaffolding might mask.

    Phase 5.6 Sub-phase B: LG enters as a per-domain seed (tiled to
    `n_dom` copies) — never as a fixed external constant.
    """
    from tkfmixdom.jax.core.protein import rate_matrix_lg
    Q_lg, pi_lg = rate_matrix_lg()
    A = int(jnp.asarray(pi_lg).shape[0])
    n_dom, n_frag = 2, 2
    rng = np.random.RandomState(7)
    ext = rng.dirichlet(np.ones(n_frag + 1), size=(n_dom, n_frag))[..., :n_frag]
    Q_lg_np = np.asarray(Q_lg)
    pi_lg_np = np.asarray(pi_lg)
    S_lg = Q_lg_np / np.maximum(pi_lg_np[None, :], 1e-30) * (1.0 - np.eye(A))
    S_lg = (S_lg + S_lg.T) / 2
    params = {
        'main_ins': 0.04, 'main_del': 0.05,
        'dom_ins': np.array([0.03, 0.05]),
        'dom_del': np.array([0.04, 0.07]),
        'dom_weights': rng.dirichlet(np.ones(n_dom)),
        'frag_weights': np.stack(
            [rng.dirichlet(np.ones(n_frag)) for _ in range(n_dom)]),
        'ext_rates': ext,
        'dom_S_exch': jnp.asarray(np.tile(S_lg[None], (n_dom, 1, 1))),
        'dom_pis': jnp.asarray(np.tile(pi_lg_np[None], (n_dom, 1))),
    }
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag, A=A)
    loss = adam_loss_from_delta(uc, delta, n_dom, n_frag)
    assert jnp.isfinite(loss)


def test_loss_uses_exact_ss():
    """Mutating delta['exact_ss']['top_E_B'] DOES change the loss.

    Sanity: confirms exact_ss IS the load-bearing chi-side input
    (so the agg_n_chi independence above is meaningful, not a vacuous
    pass from chi being skipped entirely).
    """
    n_dom, n_frag = 2, 2
    params = _mixdom1_init_params(n_dom, n_frag)
    uc = to_unconstrained(params, n_dom, n_frag)
    delta = _toy_delta_mixdom1(n_dom, n_frag)

    loss_a = float(adam_loss_from_delta(uc, delta, n_dom, n_frag))
    delta_b = {**delta, 'exact_ss': {**delta['exact_ss']}}
    delta_b['exact_ss']['top_E_B'] = delta['exact_ss']['top_E_B'] * 2.0
    loss_b = float(adam_loss_from_delta(uc, delta_b, n_dom, n_frag))
    assert abs(loss_a - loss_b) > 1e-6, (
        "loss did not respond to a change in exact_ss['top_E_B'] — "
        "chi_q_from_bdi may be missing the BDI term")
